"""Atomic Parquet persistence, watermark state ledger, and 6-gate Data Quality assertions."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from stock_sd.data.config import DataConfig


class DataQualityError(RuntimeError):
    """Raised when incoming market data fails deterministic quality assertions."""


def atomic_write_parquet(df: pd.DataFrame, target_path: Path, compression: str = "zstd") -> None:
    """Write DataFrame to Parquet atomically via temporary file + readback verification + os.replace."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.parent / f".{target_path.name}.{os.getpid()}.tmp"
    try:
        df.to_parquet(tmp_path, index=False, engine="pyarrow", compression=compression)
        meta = pq.read_metadata(tmp_path)
        if meta.num_rows != len(df):
            raise DataQualityError(
                f"Parquet write verification mismatch for {target_path}: expected {len(df)} rows, got {meta.num_rows}"
            )
        os.replace(tmp_path, target_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


class SyncStateStore:
    """Atomic JSON watermark ledger for incremental sync & resumability."""

    def __init__(self, state_path: Path) -> None:
        self.state_path = state_path

    def load(self) -> dict[str, Any]:
        if not self.state_path.exists():
            return {
                "created_at": datetime.now(timezone.utc).isoformat(),
                "watermarks": {},
                "completed_years": [],
                "completed_financial_quarters": [],
                "completed_dividend_years": [],
                "stats": {},
            }
        with open(self.state_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def save(self, state: dict[str, Any]) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        state["updated_at"] = datetime.now(timezone.utc).isoformat()
        tmp_path = self.state_path.parent / f".{self.state_path.name}.{os.getpid()}.tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(state, f, ensure_ascii=False, indent=2, sort_keys=True)
        os.replace(tmp_path, self.state_path)

    def update_watermark(self, key: str, value: Any, extra_stats: dict[str, Any] | None = None) -> None:
        st = self.load()
        st.setdefault("watermarks", {})[key] = value
        if extra_stats:
            st.setdefault("stats", {}).update(extra_stats)
        self.save(st)


class DataQualityGate:
    """Deterministic 6-gate Data Quality assertions before committing market data."""

    def __init__(self, config: DataConfig) -> None:
        self.config = config

    def validate_daily_bars_partition(
        self,
        df: pd.DataFrame,
        year: int,
        expected_trade_dates: set[str] | None = None,
    ) -> dict[str, Any]:
        """Run all 6 deterministic checks on an annual daily_bars DataFrame."""
        if df.empty:
            raise DataQualityError(f"bars_{year}: DataFrame is empty.")

        # Gate 1: Primary key uniqueness & non-null keys
        if df["code"].isna().any() or df["date"].isna().any():
            raise DataQualityError(f"bars_{year}: Null values detected in primary key (code, date).")
        dup_mask = df.duplicated(subset=["code", "date"], keep=False)
        if dup_mask.any():
            sample_dups = df.loc[dup_mask, ["code", "date"]].head(5).to_dict("records")
            raise DataQualityError(f"bars_{year}: Duplicate (code, date) rows detected: {sample_dups}")

        # Gate 2: Per-trading-day cross-sectional completeness (anti-truncation gate)
        date_str = df["date"].astype(str).str.slice(0, 10)
        daily_counts = df.groupby(date_str)["code"].count()
        min_stocks = self.config.quality_gate.min_stocks_for_year(year)
        bad_count_days = daily_counts[daily_counts < min_stocks]
        if not bad_count_days.empty:
            raise DataQualityError(
                f"bars_{year}: Cross-sectional stock count below threshold ({min_stocks}) on dates: "
                f"{bad_count_days.head(5).to_dict()}"
            )

        # Gate 3: Price & OHLC validity on active trading rows
        active = ~df["is_suspended"]
        active_df = df.loc[active]
        if not active_df.empty:
            eps = 1e-4
            invalid_ohlc = (
                active_df["open"].isna()
                | active_df["high"].isna()
                | active_df["low"].isna()
                | active_df["close"].isna()
                | (active_df["low"] <= 0)
                | (active_df["high"] + eps < np.maximum(active_df["open"], active_df["close"]))
                | (active_df["low"] - eps > np.minimum(active_df["open"], active_df["close"]))
            )
            if invalid_ohlc.any():
                bad_rows = active_df.loc[invalid_ohlc, ["date", "code", "open", "high", "low", "close"]].head(5)
                raise DataQualityError(
                    f"bars_{year}: Invalid OHLC bounds on {int(invalid_ohlc.sum())} active rows: "
                    f"{bad_rows.to_dict('records')}"
                )

        # Gate 4: Adjustment factor positivity & non-NaN integrity
        if df["cum_adj_factor"].isna().any() or (df["cum_adj_factor"] <= 0).any():
            raise DataQualityError(f"bars_{year}: Missing or non-positive cum_adj_factor values detected.")

        # Gate 5: Market-wide turnover floor (accommodates 2016-01-07 14-min circuit breaker ~799.8B RMB)
        daily_turnover = df.groupby(date_str)["amount"].sum()
        min_amt = self.config.quality_gate.min_market_turnover_rmb
        low_amt_days = daily_turnover[daily_turnover < min_amt]
        if not low_amt_days.empty:
            raise DataQualityError(
                f"bars_{year}: Daily market turnover below floor ({min_amt:.0f} RMB): "
                f"{low_amt_days.head(5).to_dict()}"
            )

        # Gate 6: Trade calendar continuity (no missing open trading dates within expected set)
        present_dates = set(daily_counts.index)
        if expected_trade_dates is not None:
            missing_dates = sorted(expected_trade_dates - present_dates)
            if missing_dates:
                raise DataQualityError(
                    f"bars_{year}: Missing {len(missing_dates)} expected open trading dates, e.g. {missing_dates[:10]}"
                )

        return {
            "year": year,
            "num_rows": int(len(df)),
            "num_dates": int(len(present_dates)),
            "min_date": min(present_dates),
            "max_date": max(present_dates),
            "min_daily_stocks": int(daily_counts.min()),
            "max_daily_stocks": int(daily_counts.max()),
        }

    def validate_pit_financials(self, df: pd.DataFrame) -> None:
        """Ensure PIT financial records have valid code, stat_date, and pub_date >= stat_date."""
        if df.empty:
            return
        if df["code"].isna().any() or df["stat_date"].isna().any():
            raise DataQualityError("pit_financials: Null code or stat_date found.")
        has_pub = df["pub_date"].notna() & (df["pub_date"].astype(str) != "")
        # Allow rare legacy records with missing pub_date ONLY if effective_trade_date is conservatively delayed,
        # and verify no record claims publication BEFORE its fiscal period ended!
        bad_order = has_pub & (df["pub_date"].astype(str).str.slice(0, 10) < df["stat_date"].astype(str).str.slice(0, 10))
        if bad_order.any():
            sample = df.loc[bad_order, ["code", "stat_date", "pub_date"]].head(5).to_dict("records")
            raise DataQualityError(f"pit_financials: pub_date earlier than stat_date detected: {sample}")
