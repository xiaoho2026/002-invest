"""Factor Lifecycle & Health Audit (Slow Metabolism Layer): FactorHealthRecord, FactorHealthStore, FactorHealthAuditOp."""

from __future__ import annotations

import json
import logging
import os
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from stock_sd.data.config import DataConfig
from stock_sd.factors.registry import FactorRegistry, compute_spearman_orthogonality_report
from stock_sd.mvp.objects import ObserverModeConfig
from stock_sd.mvp.observer import DEFAULT_TREND_10D_CONFIG, RiseObserverOp, filter_rising_mask

logger = logging.getLogger(__name__)

VALID_FACTOR_STATUSES = frozenset({"PROPOSED", "INCUBATING", "ACTIVE", "DORMANT", "DEPRECATED"})


@dataclass
class FactorHealthRecord:
    """Persistent slow-metabolism health ledger for one registered factor (formula is immutable & versioned)."""

    factor: str
    layer: str
    corr_cluster: str
    version: str = "v1"
    lifecycle_status: str = "ACTIVE"  # PROPOSED | INCUBATING | ACTIVE | DORMANT | DEPRECATED
    declared_direction: str = "positive"
    empirical_direction: str = "HIGH"  # "HIGH" | "LOW" inside rising-stock coarse pool
    sample_n: int = 0
    oos_spread_10d: float = 0.0  # Mean 10d return(Top 25%) - Mean 10d return(Bottom 25%) along empirical_direction
    oos_spread_20d: float = 0.0
    oos_win_spread_10d: float = 0.0
    consecutive_weak_audits: int = 0
    last_audit_date: str = ""
    audit_window: str = ""
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> FactorHealthRecord:
        known = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in raw.items() if k in known})


@dataclass
class FactorHealthSnapshot:
    """Full factor health snapshot including cluster drift alerts."""

    updated_at: str = ""
    as_of_date: str = ""
    audit_window: str = ""
    status_counts: dict[str, int] = field(default_factory=dict)
    records: dict[str, FactorHealthRecord] = field(default_factory=dict)
    cluster_drift_alerts: list[dict[str, Any]] = field(default_factory=list)


class FactorHealthStore:
    """Atomic JSON store for FactorHealthRecord lifecycle states (`data_store/mvp/factor_health_ledger.json`)."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def load(self) -> FactorHealthSnapshot:
        if not self.path.exists():
            return FactorHealthSnapshot()
        with open(self.path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        recs = {
            str(k): FactorHealthRecord.from_dict(v)
            for k, v in (raw.get("records") or {}).items()
        }
        return FactorHealthSnapshot(
            updated_at=str(raw.get("updated_at", "")),
            as_of_date=str(raw.get("as_of_date", "")),
            audit_window=str(raw.get("audit_window", "")),
            status_counts=dict(raw.get("status_counts", {})),
            records=recs,
            cluster_drift_alerts=list(raw.get("cluster_drift_alerts", [])),
        )

    def save(self, snapshot: FactorHealthSnapshot) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        counts: dict[str, int] = {}
        for rec in snapshot.records.values():
            counts[rec.lifecycle_status] = counts.get(rec.lifecycle_status, 0) + 1
        snapshot.status_counts = counts
        snapshot.updated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        payload = {
            "updated_at": snapshot.updated_at,
            "as_of_date": snapshot.as_of_date,
            "audit_window": snapshot.audit_window,
            "status_counts": snapshot.status_counts,
            "cluster_drift_alerts": snapshot.cluster_drift_alerts,
            "records": {k: v.to_dict() for k, v in sorted(snapshot.records.items())},
        }
        tmp = self.path.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        os.replace(tmp, self.path)

    def active_factors(self, fallback_factors: list[str] | None = None) -> set[str]:
        snap = self.load()
        if not snap.records:
            return set(fallback_factors or [])
        return {k for k, r in snap.records.items() if r.lifecycle_status == "ACTIVE"}

    def dormant_or_deprecated_factors(self) -> set[str]:
        snap = self.load()
        return {k for k, r in snap.records.items() if r.lifecycle_status in ("DORMANT", "DEPRECATED")}


class FactorHealthAuditOp:
    """Semi-annual / rolling causal factor health auditor inside the coarse rising pool (zero future leakage)."""

    def __init__(
        self,
        data_cfg: DataConfig,
        registry: FactorRegistry | None = None,
        weak_spread_threshold: float = 0.003,
        revive_spread_threshold: float = 0.007,
        dormant_after_weak_audits: int = 2,
    ) -> None:
        self.data_cfg = data_cfg
        self.registry = registry or FactorRegistry.from_yaml()
        self.observer = RiseObserverOp(data_cfg)
        self.data_root = data_cfg.storage.data_root
        self.weak_spread_threshold = weak_spread_threshold
        self.revive_spread_threshold = revive_spread_threshold
        self.dormant_after_weak_audits = dormant_after_weak_audits

    def run_audit(
        self,
        start_date: str,
        as_of_date: str,
        store: FactorHealthStore | None = None,
        mode_cfg: ObserverModeConfig = DEFAULT_TREND_10D_CONFIG,
    ) -> dict[str, Any]:
        """Strictly causal factor health audit using ONLY bars & factors <= as_of_date.

        Forward 10d/20d returns are computed strictly inside `<= as_of_date`, so rows whose forward
        settlement date would exceed `as_of_date` have NaN forward returns and are naturally excluded.
        """
        if start_date >= as_of_date:
            raise ValueError(f"start_date ({start_date}) must be < as_of_date ({as_of_date})")

        bars_all = self.observer._load_bars_with_obs_returns(start_date, as_of_date)
        bars_all = bars_all.loc[bars_all["date"] <= as_of_date].sort_values(["code", "date"]).reset_index(drop=True)
        if bars_all.empty:
            raise ValueError(f"No bar data found in [{start_date} .. {as_of_date}]")

        # Causal forward returns strictly bounded inside [start_date .. as_of_date]
        adj_open = bars_all["open"].to_numpy(dtype=np.float64) * bars_all["cum_adj_factor"].to_numpy(dtype=np.float64)
        adj_close = bars_all["close"].to_numpy(dtype=np.float64) * bars_all["cum_adj_factor"].to_numpy(dtype=np.float64)
        bars_all["_adj_open"] = adj_open
        bars_all["_adj_close"] = adj_close

        g = bars_all.groupby("code", sort=False)
        entry_px = g["_adj_open"].shift(-1)  # Strict T+1 open entry
        close_10 = g["_adj_close"].shift(-11)  # 10 trading days after T+1
        close_20 = g["_adj_close"].shift(-21)  # 20 trading days after T+1
        next_unbuyable = g["is_open_limit_up"].shift(-1).fillna(False).astype(bool) | g["is_suspended"].shift(-1).fillna(False).astype(bool)

        bars_all["fwd_ret_10d"] = np.where((~next_unbuyable) & (entry_px > 0), close_10 / entry_px - 1.0 - 0.003, np.nan)
        bars_all["fwd_ret_20d"] = np.where((~next_unbuyable) & (entry_px > 0), close_20 / entry_px - 1.0 - 0.003, np.nan)
        bars_win = bars_all.loc[bars_all["date"] >= start_date].copy()
        del bars_all

        fac_files = self.observer._factor_files_for_range(start_date, as_of_date)
        con = duckdb.connect(":memory:")
        fac_df = con.execute(
            f"""
            SELECT * FROM read_parquet({fac_files})
            WHERE CAST(date AS DATE) >= DATE '{start_date}'
              AND CAST(date AS DATE) <= DATE '{as_of_date}'
            """
        ).df()
        con.close()
        fac_df["date"] = pd.to_datetime(fac_df["date"]).dt.strftime("%Y-%m-%d")

        panel = fac_df.merge(
            bars_win[["code", "date", "ret_5d", "ret_10d", "fwd_ret_10d", "fwd_ret_20d"]],
            on=["code", "date"],
            how="inner",
        )
        del fac_df, bars_win

        rising_mask = filter_rising_mask(panel, mode_cfg)
        rising_df = panel.loc[rising_mask].copy()
        valid_df = rising_df.loc[rising_df["fwd_ret_10d"].notna()].reset_index(drop=True)
        if valid_df.empty:
            raise ValueError(f"No valid causal rising-pool samples in [{start_date} .. {as_of_date}]")

        prev_snap = store.load() if store is not None else FactorHealthSnapshot()
        new_records: dict[str, FactorHealthRecord] = {}
        stock_factor_cols: list[str] = []

        for fname, spec in self.registry.specs.items():
            if spec.table != "stock_factors" or fname not in valid_df.columns:
                continue
            stock_factor_cols.append(fname)
            prev = prev_snap.records.get(fname)

            vals = valid_df[fname].to_numpy(dtype=np.float64)
            r10 = valid_df["fwd_ret_10d"].to_numpy(dtype=np.float64)
            r20 = valid_df["fwd_ret_20d"].to_numpy(dtype=np.float64)
            ok = np.isfinite(vals) & np.isfinite(r10)
            n_ok = int(np.sum(ok))

            if n_ok < 200:
                status = prev.lifecycle_status if prev else "ACTIVE"
                new_records[fname] = FactorHealthRecord(
                    factor=fname,
                    layer=spec.layer,
                    corr_cluster=spec.corr_cluster,
                    version=prev.version if prev else "v1",
                    lifecycle_status=status,
                    declared_direction=spec.direction,
                    empirical_direction=prev.empirical_direction if prev else ("LOW" if spec.direction == "negative" else "HIGH"),
                    sample_n=n_ok,
                    last_audit_date=as_of_date,
                    audit_window=f"{start_date} .. {as_of_date}",
                    note="insufficient_samples",
                )
                continue

            v_ok = vals[ok]
            r10_ok = r10[ok]
            r20_ok = r20[ok]
            q25, q75 = np.nanpercentile(v_ok, [25.0, 75.0])
            hi_m = v_ok >= q75
            lo_m = v_ok <= q25
            if int(np.sum(hi_m)) < 30 or int(np.sum(lo_m)) < 30:
                hi_r10, lo_r10 = 0.0, 0.0
                hi_r20, lo_r20 = 0.0, 0.0
                hi_w10, lo_w10 = 0.0, 0.0
            else:
                hi_r10 = float(np.mean(r10_ok[hi_m]))
                lo_r10 = float(np.mean(r10_ok[lo_m]))
                hi_w10 = float(np.mean(r10_ok[hi_m] > 0.0))
                lo_w10 = float(np.mean(r10_ok[lo_m] > 0.0))
                hi_r20_arr = r20_ok[hi_m & np.isfinite(r20_ok)]
                lo_r20_arr = r20_ok[lo_m & np.isfinite(r20_ok)]
                hi_r20 = float(np.mean(hi_r20_arr)) if len(hi_r20_arr) else 0.0
                lo_r20 = float(np.mean(lo_r20_arr)) if len(lo_r20_arr) else 0.0

            raw_diff_10 = hi_r10 - lo_r10
            raw_diff_20 = hi_r20 - lo_r20
            combined_signal = 0.6 * raw_diff_10 + 0.4 * raw_diff_20
            emp_dir = "HIGH" if combined_signal >= 0.0 else "LOW"
            dir_spread_10 = raw_diff_10 if emp_dir == "HIGH" else -raw_diff_10
            dir_spread_20 = raw_diff_20 if emp_dir == "HIGH" else -raw_diff_20
            dir_win_spread_10 = (hi_w10 - lo_w10) if emp_dir == "HIGH" else (lo_w10 - hi_w10)
            eff_spread = max(dir_spread_10, dir_spread_20 * 0.7)

            prev_status = prev.lifecycle_status if prev else "ACTIVE"
            prev_weak = prev.consecutive_weak_audits if prev else 0
            note = ""

            if prev_status == "DEPRECATED":
                new_status = "DEPRECATED"
                weak_cnt = prev_weak
                note = "deprecated_readonly"
            elif prev_status == "DORMANT":
                if eff_spread >= self.revive_spread_threshold:
                    new_status = "ACTIVE"
                    weak_cnt = 0
                    note = f"revived_spread={eff_spread*100:+.2f}%"
                else:
                    new_status = "DORMANT"
                    weak_cnt = prev_weak + 1
                    note = f"still_dormant_spread={eff_spread*100:+.2f}%"
            elif prev_status == "INCUBATING":
                if eff_spread >= self.revive_spread_threshold:
                    new_status = "ACTIVE"
                    weak_cnt = 0
                    note = "graduated_from_incubating"
                else:
                    new_status = "INCUBATING"
                    weak_cnt = prev_weak + (1 if eff_spread < self.weak_spread_threshold else 0)
                    note = "incubating_observing"
            else:
                # ACTIVE
                if eff_spread < self.weak_spread_threshold:
                    weak_cnt = prev_weak + 1
                    if weak_cnt >= self.dormant_after_weak_audits:
                        new_status = "DORMANT"
                        note = f"weak_for_{weak_cnt}_audits"
                    else:
                        new_status = "ACTIVE"
                        note = f"warning_weak_audit_{weak_cnt}"
                else:
                    weak_cnt = 0
                    new_status = "ACTIVE"
                    note = "healthy"

            new_records[fname] = FactorHealthRecord(
                factor=fname,
                layer=spec.layer,
                corr_cluster=spec.corr_cluster,
                version=prev.version if prev else "v1",
                lifecycle_status=new_status,
                declared_direction=spec.direction,
                empirical_direction=emp_dir,
                sample_n=n_ok,
                oos_spread_10d=round(dir_spread_10, 5),
                oos_spread_20d=round(dir_spread_20, 5),
                oos_win_spread_10d=round(dir_win_spread_10, 4),
                consecutive_weak_audits=weak_cnt,
                last_audit_date=as_of_date,
                audit_window=f"{start_date} .. {as_of_date}",
                note=note,
            )

        # Spearman cluster drift check among ACTIVE stock factors inside the rising pool
        active_cols = [f for f in stock_factor_cols if new_records[f].lifecycle_status == "ACTIVE"]
        orth = compute_spearman_orthogonality_report(valid_df, active_cols, threshold=self.registry.spearman_prune_threshold, max_sample_rows=120_000)
        drift_alerts: list[dict[str, Any]] = []
        for pair in orth.get("high_corr_pairs", []):
            fa, fb = pair["factor_a"], pair["factor_b"]
            ca = self.registry.specs[fa].corr_cluster
            cb = self.registry.specs[fb].corr_cluster
            if ca != cb:
                drift_alerts.append(
                    {
                        "factor_a": fa,
                        "cluster_a": ca,
                        "factor_b": fb,
                        "cluster_b": cb,
                        "spearman_rho": pair["spearman_rho"],
                    }
                )

        snap = FactorHealthSnapshot(
            as_of_date=as_of_date,
            audit_window=f"{start_date} .. {as_of_date}",
            records=new_records,
            cluster_drift_alerts=drift_alerts,
        )
        if store is not None:
            store.save(snap)

        top_ranked = sorted(new_records.values(), key=lambda r: r.oos_spread_20d, reverse=True)
        return {
            "as_of_date": as_of_date,
            "audit_window": snap.audit_window,
            "rising_pool_samples": len(valid_df),
            "status_counts": snap.status_counts,
            "cluster_drift_alerts": drift_alerts,
            "top_10_factors": [r.to_dict() for r in top_ranked[:10]],
            "dormant_factors": [r.factor for r in new_records.values() if r.lifecycle_status == "DORMANT"],
        }
