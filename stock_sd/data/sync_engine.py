"""Core Baostock synchronization engine: cold-start bootstrap (2016+) & daily incremental updates."""

from __future__ import annotations

import logging
import multiprocessing as mp
import re
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import duckdb
import numpy as np
import pandas as pd

from stock_sd.data.baostock_workers import (
    DAILY_ASTOCK_FIELDS,
    QUARTERLY_TABLE_SPECS,
    init_bs_worker,
    logout_bs_worker,
    query_bs_with_retry,
    worker_fetch_corp_and_reports_chunk,
    worker_fetch_daily_astock_date,
    worker_fetch_daily_etf_date,
    worker_fetch_dividend_year_chunk,
    worker_fetch_indices_chunk,
    worker_fetch_quarterly_fin_chunk,
)
from stock_sd.data.config import DataConfig
from stock_sd.data.microstructure import (
    classify_security_board,
    enrich_annual_bars,
    normalize_symbol,
)
from stock_sd.data.quality_gate import (
    DataQualityGate,
    SyncStateStore,
    atomic_write_parquet,
)

logger = logging.getLogger("stock_sd.data.sync")
CN_TZ = ZoneInfo("Asia/Shanghai")

RAW_BAR_EXTRACT_COLS = [
    "date", "code", "open", "high", "low", "close", "preclose",
    "volume", "amount", "turn", "tradestatus", "pct_chg",
    "pe_ttm", "pb_mrq", "ps_ttm", "pcf_ncf_ttm", "is_st",
]


def _chunk_list(items: list[str], chunk_size: int) -> list[list[str]]:
    return [items[i : i + chunk_size] for i in range(0, len(items), chunk_size)]


def _parse_csrc_industry(raw_ind: str) -> tuple[str, str, str]:
    """Split 'C37铁路、船舶、航空航天和其他运输设备制造业' -> ('C', 'C37', '铁路...')."""
    if not raw_ind:
        return ("", "", "")
    m = re.match(r"^([A-Z])(\d+)?(.*)$", raw_ind.strip())
    if not m:
        return ("", "", raw_ind.strip())
    cat = m.group(1) or ""
    sub = f"{cat}{m.group(2)}" if m.group(2) else cat
    name = (m.group(3) or "").strip()
    return (cat, sub, name)


class BaostockSyncEngine:
    """End-to-end Baostock data foundation & daily incremental update operator (DataSyncOp)."""

    def __init__(self, config: DataConfig | None = None) -> None:
        self.config = config or DataConfig.from_yaml()
        self.root = self.config.storage.data_root
        self.staging = self.config.storage.staging_root
        self.qa = DataQualityGate(self.config)
        self.state_store = SyncStateStore(self.root / "meta" / "sync_state.json")

    def _init_main_session(self) -> None:
        init_bs_worker(
            self.config.baostock.max_retries,
            self.config.baostock.retry_backoff_sec,
            self.config.baostock.request_interval_sec,
        )

    def _run_tasks(self, worker_fn: Any, tasks: list[Any], num_workers: int):
        """Execute tasks sequentially in-process when num_workers <= 1 (1 single TCP session),
        or release main session first before opening a bounded multiprocessing pool.
        """
        if not tasks:
            return
        if num_workers <= 1 or len(tasks) == 1:
            self._init_main_session()
            for t in tasks:
                yield worker_fn(t)
        else:
            # Close parent TCP session first so total concurrent IP connections <= num_workers
            logout_bs_worker()
            ctx = mp.get_context("spawn")
            with ctx.Pool(
                processes=num_workers,
                initializer=init_bs_worker,
                initargs=(
                    self.config.baostock.max_retries,
                    self.config.baostock.retry_backoff_sec,
                    self.config.baostock.request_interval_sec,
                ),
            ) as pool:
                for res in pool.imap_unordered(worker_fn, tasks):
                    yield res

    # ------------------------------------------------------------------
    # Directory paths
    # ------------------------------------------------------------------
    @property
    def calendar_path(self) -> Path:
        return self.root / "meta" / "trade_calendar.parquet"

    @property
    def securities_path(self) -> Path:
        return self.root / "meta" / "securities_master.parquet"

    @property
    def pit_industry_path(self) -> Path:
        return self.root / "meta" / "pit_industry.parquet"

    @property
    def pit_index_members_path(self) -> Path:
        return self.root / "meta" / "pit_index_members.parquet"

    @property
    def adjust_factors_path(self) -> Path:
        return self.root / "corporate_actions" / "adjust_factors.parquet"

    @property
    def dividends_path(self) -> Path:
        return self.root / "corporate_actions" / "dividends.parquet"

    @property
    def express_reports_path(self) -> Path:
        return self.root / "financials" / "pit_express_reports.parquet"

    @property
    def forecast_reports_path(self) -> Path:
        return self.root / "financials" / "pit_forecast_reports.parquet"

    @property
    def pit_financials_path(self) -> Path:
        return self.root / "financials" / "pit_financials.parquet"

    @property
    def indices_daily_path(self) -> Path:
        return self.root / "indices" / "indices_daily.parquet"

    @property
    def market_breadth_path(self) -> Path:
        return self.root / "indices" / "market_breadth_daily.parquet"

    def bars_year_path(self, year: int) -> Path:
        return self.root / "bars" / f"bars_{year}.parquet"

    # ------------------------------------------------------------------
    # Helpers: calendar & latest published trading day detection
    # ------------------------------------------------------------------
    def sync_calendar_and_securities(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Sync authoritative exchange calendar (2015..2027) and full securities master (incl. delisted)."""
        self._init_main_session()

        logger.info("Syncing trade calendar (%s .. %s)...",
                    self.config.history_range.calendar_start_date,
                    self.config.history_range.calendar_end_date)
        c_fields, c_rows = query_bs_with_retry(
            "query_trade_dates",
            start_date=self.config.history_range.calendar_start_date,
            end_date=self.config.history_range.calendar_end_date,
        )
        cal = pd.DataFrame(c_rows, columns=c_fields)
        cal["calendar_date"] = pd.to_datetime(cal["calendar_date"])
        cal["is_trading_day"] = cal["is_trading_day"].astype(str) == "1"
        cal = cal.sort_values("calendar_date").reset_index(drop=True)

        open_days = cal.loc[cal["is_trading_day"], "calendar_date"].reset_index(drop=True)
        prev_map = dict(zip(open_days.iloc[1:], open_days.iloc[:-1]))
        next_map = dict(zip(open_days.iloc[:-1], open_days.iloc[1:]))

        cal["prev_trade_date"] = cal["calendar_date"].map(prev_map)
        # For non-trading days, map prev_trade_date via backward fill of last open trade date
        last_open = cal["calendar_date"].where(cal["is_trading_day"]).ffill()
        next_open = cal["calendar_date"].where(cal["is_trading_day"]).bfill()
        cal["prev_trade_date"] = np.where(
            cal["is_trading_day"],
            cal["prev_trade_date"],
            last_open,
        )
        cal["next_trade_date"] = np.where(
            cal["is_trading_day"],
            cal["calendar_date"].map(next_map),
            next_open,
        )

        # Period-end trading day markers
        open_df = cal.loc[cal["is_trading_day"], ["calendar_date"]].copy()
        open_df["ym"] = open_df["calendar_date"].dt.to_period("M")
        open_df["yq"] = open_df["calendar_date"].dt.to_period("Q")
        open_df["yw"] = open_df["calendar_date"].dt.isocalendar().year * 100 + open_df["calendar_date"].dt.isocalendar().week
        month_ends = set(open_df.groupby("ym")["calendar_date"].max())
        quarter_ends = set(open_df.groupby("yq")["calendar_date"].max())
        week_ends = set(open_df.groupby("yw")["calendar_date"].max())

        cal["is_week_end_trade_day"] = cal["calendar_date"].isin(week_ends)
        cal["is_month_end_trade_day"] = cal["calendar_date"].isin(month_ends)
        cal["is_quarter_end_trade_day"] = cal["calendar_date"].isin(quarter_ends)

        for dcol in ["calendar_date", "prev_trade_date", "next_trade_date"]:
            cal[dcol] = pd.to_datetime(cal[dcol]).dt.date
        atomic_write_parquet(cal, self.calendar_path)

        logger.info("Syncing full securities master (all active + delisted stocks, indices, ETFs)...")
        s_fields, s_rows = query_bs_with_retry("query_stock_basic")
        sec = pd.DataFrame(s_rows, columns=s_fields)
        sec = sec.rename(columns={"ipoDate": "ipo_date", "outDate": "out_date", "type": "security_type"})
        sec["symbol"] = sec["code"].map(normalize_symbol)
        sec["exchange"] = sec["code"].str.slice(0, 2).str.upper()
        sec["board"] = [
            classify_security_board(c, t) for c, t in zip(sec["code"], sec["security_type"])
        ]
        sec["is_active"] = sec["status"].astype(str) == "1"
        sec["ipo_date"] = pd.to_datetime(sec["ipo_date"].replace("", np.nan), errors="coerce").dt.date
        sec["out_date"] = pd.to_datetime(sec["out_date"].replace("", np.nan), errors="coerce").dt.date
        sec = sec.sort_values("code").reset_index(drop=True)
        atomic_write_parquet(sec, self.securities_path)

        a_shares = sec[sec["security_type"] == "1"]
        delisted_cnt = int((~a_shares["is_active"]).sum())
        logger.info(
            "Securities master saved: total=%d, A-shares=%d (active=%d, delisted=%d), indices=%d",
            len(sec), len(a_shares), int(a_shares["is_active"].sum()), delisted_cnt,
            int((sec["security_type"] == "2").sum()),
        )
        return cal, sec

    def detect_latest_published_trade_date(self, cal: pd.DataFrame) -> str:
        """Probe Baostock to find the latest open trading day whose daily A-share cross-section is published."""
        self._init_main_session()
        today_cn = datetime.now(CN_TZ).date()
        open_dates = sorted(
            str(d) for d in cal.loc[cal["is_trading_day"] & (cal["calendar_date"] <= today_cn), "calendar_date"]
        )
        # Check last 5 open trading days backward until Baostock returns a populated cross-section
        for candidate in reversed(open_dates[-5:]):
            year = int(candidate[:4])
            shard = self.staging / "daily_bars" / str(year) / f"{candidate}.parquet"
            _, n_rows, _ = worker_fetch_daily_astock_date((candidate, str(shard)))
            if n_rows >= self.config.quality_gate.min_stocks_for_year(year):
                logger.info("Latest published Baostock trading day confirmed: %s (%d stocks)", candidate, n_rows)
                return candidate
            # Remove empty/incomplete probe shard if any
            shard.unlink(missing_ok=True)
            logger.info("Trading day %s not yet published on Baostock (rows=%d); checking previous...", candidate, n_rows)
        raise RuntimeError("Could not locate any recently published trading day on Baostock.")

    # ------------------------------------------------------------------
    # Macro & PIT Industry / Index Members
    # ------------------------------------------------------------------
    def sync_macro_and_pit_classifications(self, cal: pd.DataFrame, latest_trade_date: str) -> None:
        """Sync China macro liquidity series + quarterly Point-in-Time industry & index constituents."""
        self._init_main_session()
        macro_dir = self.root / "macro"
        start_ym = "2015-01"
        end_ym = latest_trade_date[:7]

        logger.info("Syncing China macro liquidity & benchmark rate tables...")
        for fname, method, kw in [
            ("money_supply_monthly.parquet", "query_money_supply_data_month", {"start_date": start_ym, "end_date": end_ym}),
            ("rrr_adjustments.parquet", "query_required_reserve_ratio_data", {"start_date": "2015-01-01", "end_date": latest_trade_date}),
            ("deposit_rates.parquet", "query_deposit_rate_data", {"start_date": "2015-01-01", "end_date": latest_trade_date}),
            ("loan_rates.parquet", "query_loan_rate_data", {"start_date": "2015-01-01", "end_date": latest_trade_date}),
        ]:
            fields, rows = query_bs_with_retry(method, **kw)
            if fields:
                atomic_write_parquet(pd.DataFrame(rows, columns=fields), macro_dir / fname)

        # Target PIT snapshot dates: every quarter-end trade date in [2015-12-01 .. latest_trade_date] + latest_trade_date
        q_dates = sorted(
            str(d)
            for d in cal.loc[
                cal["is_quarter_end_trade_day"]
                & (cal["calendar_date"].astype(str) >= "2015-12-01")
                & (cal["calendar_date"].astype(str) <= latest_trade_date),
                "calendar_date",
            ]
        )
        if latest_trade_date not in q_dates:
            q_dates.append(latest_trade_date)

        # 1. PIT Industry snapshots
        existing_ind = pd.read_parquet(self.pit_industry_path) if self.pit_industry_path.exists() else pd.DataFrame()
        done_ind_dates = set(existing_ind["snapshot_date"].astype(str).str.slice(0, 10)) if not existing_ind.empty else set()
        todo_ind_dates = [d for d in q_dates if d not in done_ind_dates]

        if todo_ind_dates:
            logger.info("Syncing %d Point-in-Time industry classification snapshots...", len(todo_ind_dates))
            new_frames: list[pd.DataFrame] = []
            for d in todo_ind_dates:
                f, rows = query_bs_with_retry("query_stock_industry", date=d)
                if rows:
                    sub = pd.DataFrame(rows, columns=f)
                    sub["snapshot_date"] = d
                    parsed = sub["industry"].fillna("").map(_parse_csrc_industry)
                    sub["industry_category"] = [p[0] for p in parsed]
                    sub["industry_code"] = [p[1] for p in parsed]
                    sub["industry_name"] = [p[2] for p in parsed]
                    sub = sub.rename(columns={"updateDate": "update_date", "industryClassification": "classification"})
                    new_frames.append(sub)
            if new_frames:
                combined_ind = pd.concat([existing_ind, *new_frames], ignore_index=True) if not existing_ind.empty else pd.concat(new_frames, ignore_index=True)
                combined_ind = combined_ind.drop_duplicates(subset=["snapshot_date", "code"], keep="last")
                combined_ind = combined_ind.sort_values(["snapshot_date", "code"]).reset_index(drop=True)
                atomic_write_parquet(combined_ind, self.pit_industry_path)

        # 2. PIT Index Constituents (SZ50, HS300, ZZ500)
        existing_mem = pd.read_parquet(self.pit_index_members_path) if self.pit_index_members_path.exists() else pd.DataFrame()
        done_mem_keys = (
            set(zip(existing_mem["index_code"].astype(str), existing_mem["snapshot_date"].astype(str).str.slice(0, 10)))
            if not existing_mem.empty
            else set()
        )
        idx_specs = [
            ("sh.000016", "query_sz50_stocks"),
            ("sh.000300", "query_hs300_stocks"),
            ("sh.000905", "query_zz500_stocks"),
        ]
        mem_frames: list[pd.DataFrame] = []
        for idx_code, method_name in idx_specs:
            todo = [d for d in q_dates if (idx_code, d) not in done_mem_keys]
            if todo:
                logger.info("Syncing %d PIT constituent snapshots for %s...", len(todo), idx_code)
                for d in todo:
                    f, rows = query_bs_with_retry(method_name, date=d)
                    if rows:
                        sub = pd.DataFrame(rows, columns=f).rename(columns={"updateDate": "update_date"})
                        sub["index_code"] = idx_code
                        sub["snapshot_date"] = d
                        mem_frames.append(sub)
        if mem_frames:
            combined_mem = pd.concat([existing_mem, *mem_frames], ignore_index=True) if not existing_mem.empty else pd.concat(mem_frames, ignore_index=True)
            combined_mem = combined_mem.drop_duplicates(subset=["index_code", "snapshot_date", "code"], keep="last")
            combined_mem = combined_mem.sort_values(["index_code", "snapshot_date", "code"]).reset_index(drop=True)
            atomic_write_parquet(combined_mem, self.pit_index_members_path)

    # ------------------------------------------------------------------
    # Corporate Actions (Adjust Factors) + Express & Forecast Reports
    # ------------------------------------------------------------------
    def bootstrap_corp_actions_and_reports(self, sec: pd.DataFrame, latest_trade_date: str) -> pd.DataFrame:
        """Full sync of 1990..present adjust factors + 2015..present express & forecast reports for all A-shares."""
        stocks = sec[
            (sec["security_type"] == "1")
            & (sec["out_date"].isna() | (sec["out_date"].astype(str) >= "2015-01-01"))
        ]["code"].tolist()

        chunks = _chunk_list(stocks, 80)
        staging_dir = self.staging / "corp_reports"
        report_start = f"{self.config.history_range.financial_start_year}-01-01"
        tasks = [
            (idx, chunk, report_start, latest_trade_date, str(staging_dir))
            for idx, chunk in enumerate(chunks)
        ]

        logger.info(
            "Syncing adjust_factors + express_reports + forecast_reports across %d A-shares (%d chunks, %d workers)...",
            len(stocks), len(tasks), self.config.baostock.rpc_workers,
        )
        for done_idx, (_, n_af, n_ex, n_fc) in enumerate(
            self._run_tasks(worker_fetch_corp_and_reports_chunk, tasks, self.config.baostock.rpc_workers), start=1
        ):
            if done_idx % 10 == 0 or done_idx == len(tasks):
                logger.info("  corp/reports progress: %d/%d chunks completed", done_idx, len(tasks))

        # Consolidate adjust_factors
        af_df = pd.concat([pd.read_parquet(staging_dir / f"af_{i:04d}.parquet") for i in range(len(tasks))], ignore_index=True)
        af_df = self._clean_adjust_factors(af_df)
        atomic_write_parquet(af_df, self.adjust_factors_path)

        # Consolidate express reports
        ex_df = pd.concat([pd.read_parquet(staging_dir / f"ex_{i:04d}.parquet") for i in range(len(tasks))], ignore_index=True)
        ex_df = self._clean_express_reports(ex_df)
        atomic_write_parquet(ex_df, self.express_reports_path)

        # Consolidate forecast reports
        fc_df = pd.concat([pd.read_parquet(staging_dir / f"fc_{i:04d}.parquet") for i in range(len(tasks))], ignore_index=True)
        fc_df = self._clean_forecast_reports(fc_df)
        atomic_write_parquet(fc_df, self.forecast_reports_path)

        self.state_store.update_watermark(
            "adjust_factors_last_date",
            latest_trade_date,
            {
                "adjust_factor_rows": len(af_df),
                "express_report_rows": len(ex_df),
                "forecast_report_rows": len(fc_df),
            },
        )
        logger.info(
            "Corporate actions & fast reports consolidated: adjust_factors=%d, express=%d, forecast=%d",
            len(af_df), len(ex_df), len(fc_df),
        )
        return af_df

    def incremental_update_adjust_factors(self, new_dates: list[str], latest_trade_date: str) -> tuple[pd.DataFrame, set[str]]:
        """Incrementally update adjust_factors using query_daily_adjust_factor(date) in O(days) calls.

        Returns:
            (updated_adjust_factors_df, affected_stock_codes)
        """
        self._init_main_session()
        existing = pd.read_parquet(self.adjust_factors_path) if self.adjust_factors_path.exists() else pd.DataFrame()
        affected_codes: set[str] = set()
        for d in new_dates:
            _, rows = query_bs_with_retry("query_daily_adjust_factor", date=d)
            for r in rows:
                if r:
                    affected_codes.add(r[0])

        if affected_codes:
            logger.info("Detected corporate actions on %s affecting %d stocks; refreshing their factor chains...",
                        new_dates, len(affected_codes))
            refreshed_rows: list[list[str]] = []
            fields = ["code", "dividOperateDate", "foreAdjustFactor", "backAdjustFactor", "adjustFactor"]
            for code in sorted(affected_codes):
                f, r = query_bs_with_retry("query_adjust_factor", code=code, start_date="1990-01-01", end_date=latest_trade_date)
                if f:
                    fields = f
                refreshed_rows.extend(r)
            ref_df = self._clean_adjust_factors(pd.DataFrame(refreshed_rows, columns=fields))
            kept = existing[~existing["code"].isin(affected_codes)] if not existing.empty else pd.DataFrame()
            updated = pd.concat([kept, ref_df], ignore_index=True)
            updated = updated.sort_values(["code", "divid_operate_date"]).reset_index(drop=True)
            atomic_write_parquet(updated, self.adjust_factors_path)
            existing = updated

        self.state_store.update_watermark("adjust_factors_last_date", latest_trade_date)
        return existing, affected_codes

    @staticmethod
    def _clean_adjust_factors(df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            return pd.DataFrame(columns=["code", "divid_operate_date", "fore_adjust_factor", "back_adjust_factor", "adjust_factor"])
        out = df.rename(
            columns={
                "dividOperateDate": "divid_operate_date",
                "foreAdjustFactor": "fore_adjust_factor",
                "backAdjustFactor": "back_adjust_factor",
                "adjustFactor": "adjust_factor",
            }
        ).copy()
        out["divid_operate_date"] = pd.to_datetime(out["divid_operate_date"], errors="coerce").dt.date
        for col in ["fore_adjust_factor", "back_adjust_factor", "adjust_factor"]:
            out[col] = pd.to_numeric(out[col], errors="coerce")
        out = out.dropna(subset=["code", "divid_operate_date", "back_adjust_factor"])
        out = out.drop_duplicates(subset=["code", "divid_operate_date"], keep="last")
        return out.sort_values(["code", "divid_operate_date"]).reset_index(drop=True)

    @staticmethod
    def _clean_express_reports(df: pd.DataFrame) -> pd.DataFrame:
        rename_map = {
            "performanceExpPubDate": "pub_date",
            "performanceExpStatDate": "stat_date",
            "performanceExpUpdateDate": "update_date",
            "performanceExpressTotalAsset": "total_asset",
            "performanceExpressNetAsset": "net_asset",
            "performanceExpressEPSChgPct": "eps_chg_pct",
            "performanceExpressROEWa": "roe_wa",
            "performanceExpressEPSDiluted": "eps_diluted",
            "performanceExpressGRYOY": "revenue_yoy",
            "performanceExpressOPYOY": "op_profit_yoy",
        }
        if df.empty:
            return pd.DataFrame(columns=["code", *rename_map.values()])
        out = df.rename(columns=rename_map).copy()
        for dcol in ["pub_date", "stat_date", "update_date"]:
            out[dcol] = pd.to_datetime(out[dcol], errors="coerce").dt.date
        for ncol in ["total_asset", "net_asset", "eps_chg_pct", "roe_wa", "eps_diluted", "revenue_yoy", "op_profit_yoy"]:
            out[ncol] = pd.to_numeric(out[ncol], errors="coerce")
        out = out.dropna(subset=["code", "pub_date", "stat_date"])
        out = out.drop_duplicates(subset=["code", "stat_date", "pub_date"], keep="last")
        return out.sort_values(["code", "pub_date", "stat_date"]).reset_index(drop=True)

    @staticmethod
    def _clean_forecast_reports(df: pd.DataFrame) -> pd.DataFrame:
        rename_map = {
            "profitForcastExpPubDate": "pub_date",
            "profitForcastExpStatDate": "stat_date",
            "profitForcastType": "forecast_type",
            "profitForcastAbstract": "abstract",
            "profitForcastChgPctUp": "chg_pct_up",
            "profitForcastChgPctDwn": "chg_pct_down",
        }
        if df.empty:
            return pd.DataFrame(columns=["code", *rename_map.values(), "chg_pct_mid"])
        out = df.rename(columns=rename_map).copy()
        for dcol in ["pub_date", "stat_date"]:
            out[dcol] = pd.to_datetime(out[dcol], errors="coerce").dt.date
        for ncol in ["chg_pct_up", "chg_pct_down"]:
            out[ncol] = pd.to_numeric(out[ncol], errors="coerce")
        out["chg_pct_mid"] = np.where(
            out["chg_pct_up"].notna() & out["chg_pct_down"].notna(),
            0.5 * (out["chg_pct_up"] + out["chg_pct_down"]),
            out["chg_pct_up"].fillna(out["chg_pct_down"]),
        )
        out = out.dropna(subset=["code", "pub_date", "stat_date"])
        out = out.drop_duplicates(subset=["code", "stat_date", "pub_date"], keep="last")
        return out.sort_values(["code", "pub_date", "stat_date"]).reset_index(drop=True)

    # ------------------------------------------------------------------
    # Indices Daily K-lines
    # ------------------------------------------------------------------
    def sync_indices_daily(self, sec: pd.DataFrame, latest_trade_date: str) -> None:
        """Sync daily bars for core indices + (optionally) all active indices in Baostock."""
        if self.config.baostock.sync_all_indices:
            idx_codes = sorted(
                set(self.config.core_indices)
                | set(sec[(sec["security_type"] == "2") & sec["is_active"]]["code"].tolist())
            )
        else:
            idx_codes = list(self.config.core_indices)

        existing = pd.read_parquet(self.indices_daily_path) if self.indices_daily_path.exists() else pd.DataFrame()
        if not existing.empty:
            last_idx_date = str(existing["date"].max())[:10]
            if last_idx_date >= latest_trade_date:
                logger.info("Indices daily already up to date at %s (%d rows).", last_idx_date, len(existing))
                return
            start_dt = (pd.to_datetime(last_idx_date) + timedelta(days=1)).strftime("%Y-%m-%d")
            is_incremental = True
        else:
            start_dt = self.config.history_range.warmup_start_date
            is_incremental = False

        logger.info("Syncing %d indices daily bars (%s .. %s)...", len(idx_codes), start_dt, latest_trade_date)
        chunks = _chunk_list(idx_codes, 15)
        tag = f"{start_dt}_{latest_trade_date}"
        staging_dir = self.staging / "indices" / tag
        tasks = [
            (i, ch, start_dt, latest_trade_date, str(staging_dir / f"idx_{i:04d}.parquet"))
            for i, ch in enumerate(chunks)
        ]

        for done_i, _ in enumerate(
            self._run_tasks(worker_fetch_indices_chunk, tasks, self.config.baostock.daily_k_workers), start=1
        ):
            if done_i % 10 == 0 or done_i == len(tasks):
                logger.info("  indices progress: %d/%d batches completed", done_i, len(tasks))

        new_df = pd.concat([pd.read_parquet(staging_dir / f"idx_{i:04d}.parquet") for i in range(len(tasks))], ignore_index=True)
        if not new_df.empty:
            new_df["date"] = pd.to_datetime(new_df["date"], errors="coerce").dt.date
            new_df = new_df.rename(columns={"pctChg": "pct_chg"})
            for col in ["open", "high", "low", "close", "preclose", "volume", "amount", "pct_chg"]:
                new_df[col] = pd.to_numeric(new_df[col], errors="coerce")
            combined = pd.concat([existing, new_df], ignore_index=True) if is_incremental else new_df
            combined = combined.drop_duplicates(subset=["code", "date"], keep="last")
            combined = combined.sort_values(["code", "date"]).reset_index(drop=True)

            # Verify core indices exist on latest_trade_date
            latest_codes = set(combined.loc[combined["date"].astype(str).str.slice(0, 10) == latest_trade_date, "code"])
            missing_core = [c for c in self.config.core_indices if c not in latest_codes]
            if missing_core:
                logger.warning("Core indices missing on %s: %s", latest_trade_date, missing_core)

            atomic_write_parquet(combined, self.indices_daily_path)
            self.state_store.update_watermark("indices_last_date", latest_trade_date, {"indices_rows": len(combined)})
            logger.info("Indices daily saved: %d total rows across %d indices.", len(combined), combined["code"].nunique())

    # ------------------------------------------------------------------
    # Full-Market A-Share Daily Bars (2015-07 warm-up + 2016..present)
    # ------------------------------------------------------------------
    def sync_daily_bars(
        self,
        cal: pd.DataFrame,
        sec: pd.DataFrame,
        adjust_factors: pd.DataFrame,
        latest_trade_date: str,
        force_rebuild_years: set[int] | None = None,
    ) -> None:
        """Sync & enrich annual daily bar partitions (bars_YYYY.parquet) + aggregate market_breadth_daily."""
        start_date = self.config.history_range.warmup_start_date
        open_dates = sorted(
            str(d)
            for d in cal.loc[
                cal["is_trading_day"]
                & (cal["calendar_date"].astype(str) >= start_date)
                & (cal["calendar_date"].astype(str) <= latest_trade_date),
                "calendar_date",
            ]
        )

        dates_by_year: dict[int, list[str]] = {}
        for d in open_dates:
            dates_by_year.setdefault(int(d[:4]), []).append(d)

        prev_tail_shares: pd.Series | None = None
        force_years = force_rebuild_years or set()

        for year in sorted(dates_by_year.keys()):
            year_dates = dates_by_year[year]
            expected_set = set(year_dates)
            target_file = self.bars_year_path(year)

            existing_df = pd.DataFrame()
            existing_dates: set[str] = set()
            if target_file.exists() and year not in force_years:
                existing_df = pd.read_parquet(target_file)
                existing_dates = set(existing_df["date"].astype(str).str.slice(0, 10))

            missing_dates = sorted(expected_set - existing_dates)
            if not missing_dates and year not in force_years:
                logger.info("Year %d already complete & verified (%d trading days, %d rows).",
                            year, len(existing_dates), len(existing_df))
                prev_tail_shares = (
                    existing_df.dropna(subset=["est_float_shares"])
                    .sort_values(["code", "date"])
                    .groupby("code", sort=False)["est_float_shares"]
                    .last()
                )
                continue

            # Fetch only missing dates for this year via 4-worker persistent pool
            shard_dir = self.staging / "daily_bars" / str(year)
            fetch_dates = year_dates if (existing_df.empty or year in force_years) else missing_dates
            tasks = [(d, str(shard_dir / f"{d}.parquet")) for d in fetch_dates]

            logger.info("Year %d: fetching %d trading days (total expected=%d)...",
                        year, len(tasks), len(year_dates))
            t_yr = time.time()
            fetched_cnt = 0
            for idx_done, (td, nrows, was_cached) in enumerate(
                self._run_tasks(worker_fetch_daily_astock_date, tasks, self.config.baostock.daily_k_workers), start=1
            ):
                if not was_cached:
                    fetched_cnt += 1
                if idx_done % 25 == 0 or idx_done == len(tasks):
                    logger.info(
                        "  bars_%d fetch progress: %d/%d days (newly downloaded=%d, elapsed=%.1fs)",
                        year, idx_done, len(tasks), fetched_cnt, time.time() - t_yr,
                    )

            # Assemble raw frame for enrichment
            new_shards = [
                pd.read_parquet(shard_dir / f"{d}.parquet")
                for d in fetch_dates
                if (shard_dir / f"{d}.parquet").exists()
            ]
            new_raw = pd.concat(new_shards, ignore_index=True) if new_shards else pd.DataFrame(columns=DAILY_ASTOCK_FIELDS)

            if not existing_df.empty and year not in force_years:
                # Reconstruct raw-compatible columns from existing partition so /tmp cleanup never breaks daily incremental sync!
                kept_existing = existing_df[~existing_df["date"].astype(str).str.slice(0, 10).isin(set(fetch_dates))][RAW_BAR_EXTRACT_COLS].copy()
                kept_existing = kept_existing.rename(
                    columns={
                        "pct_chg": "pctChg",
                        "pe_ttm": "peTTM",
                        "pb_mrq": "pbMRQ",
                        "ps_ttm": "psTTM",
                        "pcf_ncf_ttm": "pcfNcfTTM",
                    }
                )
                kept_existing["isST"] = kept_existing["is_st"].astype(np.int8)
                kept_existing = kept_existing.drop(columns=["is_st"])
                year_raw = pd.concat([kept_existing, new_raw], ignore_index=True)
            else:
                year_raw = new_raw

            enriched_df, prev_tail_shares = enrich_annual_bars(
                raw_bars=year_raw,
                securities_master=sec,
                adjust_factors=adjust_factors,
                prev_year_tail_shares=prev_tail_shares,
                min_ipo_days_for_trading=self.config.min_ipo_days_for_trading,
            )

            # Mandatory 6-Gate Data Quality validation before atomic commit
            stats = self.qa.validate_daily_bars_partition(enriched_df, year=year, expected_trade_dates=expected_set)
            atomic_write_parquet(enriched_df, target_file)
            logger.info(
                "Committed bars_%d.parquet: %d rows, %d days [%s .. %s], stocks/day=%d..%d",
                year, stats["num_rows"], stats["num_dates"],
                stats["min_date"], stats["max_date"],
                stats["min_daily_stocks"], stats["max_daily_stocks"],
            )

            st = self.state_store.load()
            comp_years = set(st.get("completed_years", []))
            comp_years.add(year)
            st["completed_years"] = sorted(comp_years)
            st.setdefault("watermarks", {})["daily_bars_last_date"] = stats["max_date"]
            self.state_store.save(st)

        # Rebuild full-market daily breadth & regime sentiment table in <0.5s via DuckDB
        self.rebuild_market_breadth_daily()

    def rebuild_market_breadth_daily(self) -> pd.DataFrame:
        """Aggregate full-market & per-board daily turnover, breadth, limit-up/down & failed-limit-up ledger."""
        bars_glob = str(self.root / "bars" / "bars_*.parquet")
        con = duckdb.connect(":memory:")
        breadth_df = con.execute(
            f"""
            SELECT
                date,
                COUNT(*) AS total_listed_count,
                SUM(CASE WHEN NOT is_suspended THEN 1 ELSE 0 END) AS active_trading_count,
                SUM(CASE WHEN is_suspended THEN 1 ELSE 0 END) AS suspended_count,
                SUM(CASE WHEN is_st THEN 1 ELSE 0 END) AS st_count,
                SUM(CASE WHEN is_tradable_universe THEN 1 ELSE 0 END) AS tradable_pool_count,
                SUM(COALESCE(amount, 0)) AS total_amount,
                SUM(CASE WHEN board = 'MAIN' THEN COALESCE(amount, 0) ELSE 0 END) AS main_amount,
                SUM(CASE WHEN board = 'CHINEXT' THEN COALESCE(amount, 0) ELSE 0 END) AS chinext_amount,
                SUM(CASE WHEN board = 'STAR' THEN COALESCE(amount, 0) ELSE 0 END) AS star_amount,
                SUM(CASE WHEN NOT is_suspended AND pct_chg > 0 THEN 1 ELSE 0 END) AS adv_count,
                SUM(CASE WHEN NOT is_suspended AND pct_chg < 0 THEN 1 ELSE 0 END) AS dec_count,
                SUM(CASE WHEN NOT is_suspended AND pct_chg = 0 THEN 1 ELSE 0 END) AS flat_count,
                MEDIAN(CASE WHEN NOT is_suspended THEN pct_chg ELSE NULL END) AS median_pct_chg,
                SUM(CASE WHEN is_limit_up_close AND NOT is_st THEN 1 ELSE 0 END) AS limit_up_non_st_count,
                SUM(CASE WHEN is_one_word_limit_up AND NOT is_st THEN 1 ELSE 0 END) AS one_word_up_non_st_count,
                SUM(CASE WHEN is_limit_down_close AND NOT is_st THEN 1 ELSE 0 END) AS limit_down_non_st_count,
                SUM(CASE WHEN is_one_word_limit_down AND NOT is_st THEN 1 ELSE 0 END) AS one_word_down_non_st_count,
                SUM(CASE WHEN is_failed_limit_up AND NOT is_st THEN 1 ELSE 0 END) AS failed_limit_up_non_st_count,
                CASE
                    WHEN SUM(CASE WHEN (is_limit_up_close OR is_failed_limit_up) AND NOT is_st THEN 1 ELSE 0 END) > 0
                    THEN CAST(SUM(CASE WHEN is_failed_limit_up AND NOT is_st THEN 1 ELSE 0 END) AS DOUBLE)
                         / SUM(CASE WHEN (is_limit_up_close OR is_failed_limit_up) AND NOT is_st THEN 1 ELSE 0 END)
                    ELSE 0.0
                END AS failed_limit_up_rate
            FROM read_parquet('{bars_glob}')
            GROUP BY date
            ORDER BY date
            """
        ).df()
        con.close()
        breadth_df["date"] = pd.to_datetime(breadth_df["date"]).dt.date
        atomic_write_parquet(breadth_df, self.market_breadth_path)
        logger.info("Rebuilt market_breadth_daily.parquet (%d trading days).", len(breadth_df))
        return breadth_df

    # ------------------------------------------------------------------
    # Quarterly PIT 6-Table Fundamentals & Dividends
    # ------------------------------------------------------------------
    def sync_quarterly_financials(
        self,
        cal: pd.DataFrame,
        sec: pd.DataFrame,
        start_year: int | None = None,
        end_year: int | None = None,
        tables: tuple[str, ...] = ("profit", "growth", "balance", "cash_flow", "operation", "dupont"),
        refresh_recent_quarters: int = 0,
    ) -> None:
        """Sync PIT quarterly financial tables (2015Q1..present), checkpointed per quarter, newest-first."""
        s_year = start_year or self.config.history_range.financial_start_year
        today_cn = datetime.now(CN_TZ).date()
        e_year = end_year or today_cn.year

        # Determine valid reportable quarters whose statDate has already passed
        quarter_ends = {1: "03-31", 2: "06-30", 3: "09-30", 4: "12-31"}
        quarters_to_check: list[tuple[int, int, str]] = []
        for y in range(s_year, e_year + 1):
            for q in (1, 2, 3, 4):
                q_end_str = f"{y}-{quarter_ends[q]}"
                if q_end_str < str(today_cn):
                    quarters_to_check.append((y, q, q_end_str))

        q_out_dir = self.root / "financials" / "quarterly_pit"
        q_out_dir.mkdir(parents=True, exist_ok=True)

        recent_set = set(quarters_to_check[-refresh_recent_quarters:]) if refresh_recent_quarters > 0 else set()
        a_shares = sec[sec["security_type"] == "1"].copy()

        # Process newest quarters first so recent fundamental data lands immediately
        for y, q, q_end_str in reversed(quarters_to_check):
            q_tag = f"{y}Q{q}"
            q_file = q_out_dir / f"fin_{q_tag}.parquet"
            q_start_str = f"{y}-{ {1:'01-01', 2:'04-01', 3:'07-01', 4:'10-01'}[q] }"

            # Filter stocks alive or within 1 year of IPO during this quarter
            eligible_mask = (
                (a_shares["ipo_date"].isna() | (a_shares["ipo_date"].astype(str) <= f"{y + 1}-{quarter_ends[q]}"))
                & (a_shares["out_date"].isna() | (a_shares["out_date"].astype(str) >= q_start_str))
            )
            eligible_codes = a_shares.loc[eligible_mask, "code"].tolist()

            existing_q = pd.DataFrame()
            if q_file.exists():
                if (y, q, q_end_str) not in recent_set:
                    continue
                existing_q = pd.read_parquet(q_file)
                already_reported = set(existing_q["code"].astype(str))
                eligible_codes = [c for c in eligible_codes if c not in already_reported]
                if not eligible_codes:
                    continue

            chunks = _chunk_list(eligible_codes, 50)
            q_stage = self.staging / "quarterly_fin" / f"{q_tag}_{len(eligible_codes)}"
            tasks = [
                (idx, ch, y, q, tables, str(q_stage / f"part_{idx:04d}.parquet"))
                for idx, ch in enumerate(chunks)
            ]
            logger.info("Syncing PIT quarterly fundamentals %s for %d stocks (%d tables)...",
                        q_tag, len(eligible_codes), len(tables))
            t0 = time.time()
            for done_i, _ in enumerate(
                self._run_tasks(worker_fetch_quarterly_fin_chunk, tasks, self.config.baostock.rpc_workers), start=1
            ):
                if done_i % 20 == 0 or done_i == len(tasks):
                    logger.info("  fin_%s progress: %d/%d chunks (%.1fs)", q_tag, done_i, len(tasks), time.time() - t0)

            parts = [pd.read_parquet(q_stage / f"part_{i:04d}.parquet") for i in range(len(tasks))]
            q_df = pd.concat([existing_q, *parts], ignore_index=True) if not existing_q.empty else pd.concat(parts, ignore_index=True)
            q_df = self._clean_quarterly_financials(q_df, cal)
            self.qa.validate_pit_financials(q_df)
            atomic_write_parquet(q_df, q_file)
            logger.info("Saved fin_%s.parquet: %d reported rows.", q_tag, len(q_df))

        self.consolidate_pit_financials()

    def consolidate_pit_financials(self) -> None:
        """Merge all available quarterly_pit/fin_YYYYQ.parquet into financials/pit_financials.parquet."""
        q_files = sorted((self.root / "financials" / "quarterly_pit").glob("fin_*.parquet"))
        if not q_files:
            return
        full_df = pd.concat([pd.read_parquet(f) for f in q_files], ignore_index=True)
        full_df = full_df.drop_duplicates(subset=["code", "stat_date"], keep="last")
        full_df = full_df.sort_values(["code", "effective_trade_date", "stat_date"]).reset_index(drop=True)
        self.qa.validate_pit_financials(full_df)
        atomic_write_parquet(full_df, self.pit_financials_path)
        self.state_store.update_watermark(
            "financials_quarters_count",
            len(q_files),
            {"pit_financials_rows": len(full_df), "financial_quarters": [f.stem.replace("fin_", "") for f in q_files]},
        )
        logger.info("Consolidated pit_financials.parquet: %d rows across %d quarters.", len(full_df), len(q_files))

    @staticmethod
    def _clean_quarterly_financials(df: pd.DataFrame, cal: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            return df
        out = df.rename(columns={"pubDate": "pub_date", "statDate": "stat_date"}).copy()
        for col in out.columns:
            if col not in ("code", "pub_date", "stat_date", "effective_trade_date"):
                out[col] = pd.to_numeric(out[col], errors="coerce")

        out["stat_date"] = pd.to_datetime(out["stat_date"], errors="coerce").dt.date
        raw_pub = pd.to_datetime(out["pub_date"].replace("", np.nan), errors="coerce")
        # Conservative fallback for rare missing pubDate in legacy filings: stat_date + 120 days (statutory max deadline)
        fallback_pub = pd.to_datetime(out["stat_date"]) + pd.Timedelta(days=120)
        eff_dt = raw_pub.fillna(fallback_pub)

        # Map effective_trade_date to the on-or-next open trading date so weekend disclosures become visible on Monday post-close
        cal_lookup = cal[["calendar_date", "is_trading_day", "next_trade_date"]].copy()
        cal_lookup["cal_dt"] = pd.to_datetime(cal_lookup["calendar_date"])
        cal_lookup["eff_open_date"] = np.where(
            cal_lookup["is_trading_day"],
            cal_lookup["calendar_date"],
            cal_lookup["next_trade_date"],
        )
        date_map = dict(zip(cal_lookup["cal_dt"].dt.date, cal_lookup["eff_open_date"]))

        out["pub_date"] = raw_pub.dt.date
        eff_dates = eff_dt.dt.date
        out["effective_trade_date"] = [date_map.get(d, d) for d in eff_dates]
        out = out.dropna(subset=["code", "stat_date"])
        return out.drop_duplicates(subset=["code", "stat_date"], keep="last").reset_index(drop=True)

    def sync_dividends(self, sec: pd.DataFrame, start_year: int = 2015, refresh_current_year: bool = False) -> None:
        """Sync full 14-column dividend announcement & execution records (2015..present)."""
        today_cn = datetime.now(CN_TZ).date()
        stocks = sec[
            (sec["security_type"] == "1")
            & (sec["out_date"].isna() | (sec["out_date"].astype(str) >= f"{start_year}-01-01"))
        ]["code"].tolist()

        div_dir = self.root / "corporate_actions" / "dividends_by_year"
        div_dir.mkdir(parents=True, exist_ok=True)

        for yr in range(start_year, today_cn.year + 1):
            yr_file = div_dir / f"div_{yr}.parquet"
            if yr_file.exists() and not (refresh_current_year and yr == today_cn.year):
                continue
            chunks = _chunk_list(stocks, 100)
            stage_dir = self.staging / "dividends" / f"{yr}_{int(time.time()) if refresh_current_year and yr == today_cn.year else 'init'}"
            tasks = [(i, ch, yr, str(stage_dir / f"part_{i:04d}.parquet")) for i, ch in enumerate(chunks)]
            logger.info("Syncing dividend records for year %d across %d stocks...", yr, len(stocks))
            list(self._run_tasks(worker_fetch_dividend_year_chunk, tasks, self.config.baostock.rpc_workers))
            yr_df = pd.concat([pd.read_parquet(stage_dir / f"part_{i:04d}.parquet") for i in range(len(tasks))], ignore_index=True)
            atomic_write_parquet(yr_df, yr_file)
            logger.info("Saved div_%d.parquet (%d dividend events).", yr, len(yr_df))

        all_div_files = sorted(div_dir.glob("div_*.parquet"))
        if all_div_files:
            full_div = pd.concat([pd.read_parquet(f) for f in all_div_files], ignore_index=True)
            full_div = full_div.drop_duplicates().reset_index(drop=True)
            atomic_write_parquet(full_div, self.dividends_path)
            self.state_store.update_watermark("dividends_last_year", today_cn.year, {"dividend_rows": len(full_div)})

    # ------------------------------------------------------------------
    # High-level Workflows: Bootstrap vs Daily Incremental Sync
    # ------------------------------------------------------------------
    def run_bootstrap(
        self,
        include_quarterly_financials: bool = True,
        include_dividends: bool = True,
        financial_tables: tuple[str, ...] = ("profit", "growth", "balance", "cash_flow", "operation", "dupont"),
    ) -> dict[str, Any]:
        """Execute full cold-start data foundation sync (2015-07 warm-up + 2016..present)."""
        t0 = time.time()
        try:
            cal, sec = self.sync_calendar_and_securities()
            latest_date = self.detect_latest_published_trade_date(cal)

            self.sync_macro_and_pit_classifications(cal, latest_date)

            if self.adjust_factors_path.exists() and self.express_reports_path.exists() and self.forecast_reports_path.exists():
                logger.info("Adjust factors & express/forecast reports already initialized; checking incremental delta...")
                st = self.state_store.load()
                last_af = st.get("watermarks", {}).get("adjust_factors_last_date", latest_date)
                gap_dates = sorted(
                    str(d)
                    for d in cal.loc[
                        cal["is_trading_day"]
                        & (cal["calendar_date"].astype(str) > last_af)
                        & (cal["calendar_date"].astype(str) <= latest_date),
                        "calendar_date",
                    ]
                )
                af_df, _ = self.incremental_update_adjust_factors(gap_dates, latest_date) if gap_dates else (pd.read_parquet(self.adjust_factors_path), set())
            else:
                af_df = self.bootstrap_corp_actions_and_reports(sec, latest_date)

            self.sync_indices_daily(sec, latest_date)
            self.sync_daily_bars(cal, sec, af_df, latest_date)

            if include_dividends:
                self.sync_dividends(sec, start_year=self.config.history_range.financial_start_year)
            if include_quarterly_financials:
                self.sync_quarterly_financials(cal, sec, tables=financial_tables)

            elapsed = round(time.time() - t0, 1)
            self.state_store.update_watermark("last_full_sync_date", latest_date, {"last_bootstrap_elapsed_sec": elapsed})
            logger.info("Bootstrap complete up to %s in %.1fs.", latest_date, elapsed)
            return self.state_store.load()
        finally:
            logout_bs_worker()

    def run_daily_update(self, sync_recent_financials: bool = False) -> dict[str, Any]:
        """Routine daily incremental sync (~15s on normal trading evenings; completely idempotent)."""
        t0 = time.time()
        try:
            cal, sec = self.sync_calendar_and_securities()
            latest_date = self.detect_latest_published_trade_date(cal)

            st = self.state_store.load()
            last_bars_date = st.get("watermarks", {}).get("daily_bars_last_date")
            if not last_bars_date or not self.adjust_factors_path.exists():
                raise RuntimeError(
                    "Data foundation is not initialized yet. Run `bootstrap` first before `sync-daily`."
                )

            new_dates = sorted(
                str(d)
                for d in cal.loc[
                    cal["is_trading_day"]
                    & (cal["calendar_date"].astype(str) > last_bars_date)
                    & (cal["calendar_date"].astype(str) <= latest_date),
                    "calendar_date",
                ]
            )

            if not new_dates:
                logger.info(
                    "Daily data is already up to date at latest published Baostock trading day: %s.",
                    latest_date,
                )
                return {
                    "status": "up_to_date",
                    "latest_published_date": latest_date,
                    "new_dates_synced": [],
                    "elapsed_sec": round(time.time() - t0, 2),
                }

            logger.info("Incremental daily sync: updating %d new trading date(s): %s", len(new_dates), new_dates)

            af_df, affected_codes = self.incremental_update_adjust_factors(new_dates, latest_date)

            force_years: set[int] = set()
            if affected_codes:
                for d in new_dates:
                    force_years.add(int(d[:4]))

            self.sync_daily_bars(cal, sec, af_df, latest_date, force_rebuild_years=force_years)
            self.sync_indices_daily(sec, latest_date)
            self.sync_macro_and_pit_classifications(cal, latest_date)

            if sync_recent_financials:
                self.sync_quarterly_financials(cal, sec, refresh_recent_quarters=2)

            elapsed = round(time.time() - t0, 2)
            self.state_store.update_watermark("last_daily_update_date", latest_date, {"last_daily_elapsed_sec": elapsed})
            logger.info("Daily incremental update succeeded: synced %s in %.2fs.", new_dates, elapsed)
            return {
                "status": "updated",
                "latest_published_date": latest_date,
                "new_dates_synced": new_dates,
                "corporate_actions_detected": len(affected_codes),
                "elapsed_sec": elapsed,
            }
        finally:
            logout_bs_worker()
