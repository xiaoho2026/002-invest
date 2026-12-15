"""StrongStockAttributionOp: End-to-end 2016-2022 strong-stock attribution & candidate strategy miner."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from stock_sd.attribution.labeling import (
    DEFAULT_GENTLE_TRACK,
    DEFAULT_SHORT_TRACK,
    TrackLabelConfig,
    compute_panel_track_labels,
    select_ignition_waves,
)
from stock_sd.attribution.miner import (
    CONTEXT_ANCHOR_FACTORS,
    KLINE_DEMAND_FACTORS,
    KLINE_SUPPLY_FACTORS,
    compute_regime_affinity_profile,
    run_constrained_beam_search,
    scan_single_factor_lift,
)
from stock_sd.attribution.stats import kmeans_plus_plus
from stock_sd.data.config import DataConfig
from stock_sd.factors.registry import FactorRegistry

logger = logging.getLogger(__name__)


@dataclass
class AttributionConfig:
    """Configuration for StrongStockAttributionOp (strictly sealed to 2016-2022)."""

    start_date: str = "2016-01-01"
    end_date: str = "2022-12-30"
    exclude_fin_risk: bool = True
    n_archetypes: int = 5
    beam_width: int = 24
    max_depth: int = 4
    prior_m: float = 30.0
    gentle_min_waves: int = 180
    short_min_waves: int = 200
    max_raw_trigger_rate: float = 0.08
    max_rules_per_track: int = 7
    tracks: list[TrackLabelConfig] = field(
        default_factory=lambda: [DEFAULT_GENTLE_TRACK, DEFAULT_SHORT_TRACK]
    )


# Clean orthogonal feature basis for Stage 2 reverse causal archetype clustering
CLUSTER_FEATURES_BY_TRACK: dict[str, list[str]] = {
    "gentle_mid_long": [
        "trapped_chip_ratio_60d",
        "atr_contraction_10_60",
        "ma_struct_20_60",
        "up_down_vol_ratio_10d",
        "vol_accel_3_20",
        "money_flow_persist_5d",
        "rps_20d",
        "ind_rank_pct_20d",
        "profit_yoy_pit",
        "pb_pct_3y",
        "circ_mcap_log",
    ],
    "short_capital": [
        "trapped_chip_ratio_60d",
        "turn_shrink_3_15",
        "upper_shadow_pressure",
        "price_impact_eff_3d",
        "bar_close_pos",
        "money_flow_persist_5d",
        "stock_vs_ind_5d",
        "ind_rank_pct_5d",
        "ind_amt_ratio_3_20",
        "turn_level_5d",
        "circ_mcap_log",
    ],
}


def _describe_archetype(center_z: dict[str, float], track: str) -> str:
    """Generate a concise, domain-grounded Chinese label from standardized cluster centroids."""
    tags: list[str] = []
    if center_z.get("trapped_chip_ratio_60d", 0.0) <= -0.35:
        tags.append("轻套牢无阻力")
    elif center_z.get("trapped_chip_ratio_60d", 0.0) >= 0.45:
        tags.append("深跌套牢区反攻")

    if center_z.get("atr_contraction_10_60", 0.0) <= -0.35:
        tags.append("平台缩幅蓄势")
    if center_z.get("ma_struct_20_60", 0.0) >= 0.45:
        tags.append("中期多头主升")
    if center_z.get("turn_shrink_3_15", 0.0) <= -0.35:
        tags.append("缩量洗盘回踩")

    if center_z.get("vol_accel_3_20", 0.0) >= 0.45 or center_z.get("turn_level_5d", 0.0) >= 0.45:
        tags.append("资金放量脉冲")
    if center_z.get("up_down_vol_ratio_10d", 0.0) >= 0.35:
        tags.append("涨放跌缩温和吸筹")
    if center_z.get("money_flow_persist_5d", 0.0) >= 0.40 or center_z.get("bar_close_pos", 0.0) >= 0.35:
        tags.append("主动买力强承接")
    if center_z.get("price_impact_eff_3d", 0.0) >= 0.40:
        tags.append("锁仓高效推升")

    if center_z.get("ind_rank_pct_20d", 0.0) >= 0.40 or center_z.get("ind_rank_pct_5d", 0.0) >= 0.40:
        tags.append("强势行业共振")
    if center_z.get("stock_vs_ind_5d", 0.0) >= 0.45 or center_z.get("rps_20d", 0.0) >= 0.45:
        tags.append("领涨先锋")
    if center_z.get("profit_yoy_pit", 0.0) >= 0.35:
        tags.append("高业绩增速锚")
    if center_z.get("pb_pct_3y", 0.0) <= -0.35:
        tags.append("低估值修复")
    if center_z.get("circ_mcap_log", 0.0) >= 0.45:
        tags.append("中大盘趋势")
    elif center_z.get("circ_mcap_log", 0.0) <= -0.45:
        tags.append("中小盘高弹性")

    if not tags:
        return "均衡供需启动型" if track == "gentle_mid_long" else "综合量价异动型"
    return " + ".join(tags[:4])


def _cluster_strong_archetypes(
    df: pd.DataFrame,
    track_cfg: TrackLabelConfig,
    n_clusters: int = 5,
    cases_per_cluster: int = 5,
) -> dict[str, Any]:
    """Cluster de-overlapped strong-stock T0 ignition events and extract real 2016-2022 case cards."""
    y_col = f"y_{track_cfg.track}"
    ret_col = f"net_ret_{track_cfg.track}"
    hd_col = f"hold_days_{track_cfg.track}"

    pos_idx = np.flatnonzero(df[y_col].to_numpy(dtype=np.int8) == 1)
    if len(pos_idx) < n_clusters * 10:
        return {"n_ignition_waves": int(len(pos_idx)), "archetypes": []}

    ign_idx = select_ignition_waves(
        pos_indices=pos_idx,
        stock_ids=df["stock_id"].to_numpy(dtype=np.int32),
        stock_seq=df["stock_seq"].to_numpy(dtype=np.int32),
        hold_days=df[hd_col].to_numpy(dtype=np.int16),
        ret_5d_atr=df["ret_5d_atr"].to_numpy(dtype=np.float64),
        vol_ratio_20d=df["vol_ratio_20d"].to_numpy(dtype=np.float64),
        bar_close_pos=df["bar_close_pos"].to_numpy(dtype=np.float64),
        cooldown=track_cfg.cooldown_days,
        max_ret_5d_atr=track_cfg.max_ret_5d_atr,
    )

    feat_cols = [c for c in CLUSTER_FEATURES_BY_TRACK[track_cfg.track] if c in df.columns]
    sub = df.iloc[ign_idx].reset_index(drop=True)

    # Winsorize + robust z-score on ignition events
    X = np.zeros((len(sub), len(feat_cols)), dtype=np.float64)
    col_means: dict[str, float] = {}
    col_stds: dict[str, float] = {}
    for j, c in enumerate(feat_cols):
        v = sub[c].to_numpy(dtype=np.float64)
        fin = np.isfinite(v)
        if fin.any():
            lo, hi = np.nanquantile(v[fin], [0.02, 0.98])
            vc = np.clip(v, lo, hi)
            med = float(np.nanmedian(vc))
            vc = np.where(np.isfinite(vc), vc, med)
            mu = float(np.mean(vc))
            sd = float(np.std(vc))
            if sd < 1e-8:
                sd = 1.0
            X[:, j] = (vc - mu) / sd
            col_means[c] = mu
            col_stds[c] = sd

    labels, centers, _inertia = kmeans_plus_plus(X, k=n_clusters, n_init=8, max_iter=80, seed=42)

    archetypes: list[dict[str, Any]] = []
    for cid in range(n_clusters):
        members = np.flatnonzero(labels == cid)
        if len(members) == 0:
            continue
        sub_c = sub.iloc[members]
        center_z = {feat_cols[j]: round(float(centers[cid, j]), 2) for j in range(len(feat_cols))}
        name = _describe_archetype(center_z, track_cfg.track)

        # Compute 4-layer median portrait (always include core K-line & valuation anchors)
        portrait_cols = feat_cols + [
            "trapped_chip_ratio_60d",
            "dist_high_60d",
            "vwap_dev_20d",
            "vol_accel_3_20",
            "vol_ratio_20d",
            "up_down_vol_ratio_10d",
            "money_flow_persist_5d",
            "rps_20d",
            "pb_pct_3y",
            "ret_5d_atr",
            "mkt_vol_ratio_60",
            "m1_m2_chg_3m",
            "us10y_yield",
        ]
        portrait: dict[str, float] = {}
        for col in dict.fromkeys(portrait_cols):
            if col in sub_c.columns:
                vals = sub_c[col].to_numpy(dtype=np.float64)
                if np.isfinite(vals).any():
                    portrait[col] = round(float(np.nanmedian(vals)), 3)

        reg_dist = {}
        if "regime_state" in sub_c.columns:
            vc = sub_c["regime_state"].value_counts(normalize=True)
            reg_dist = {str(k): round(float(v), 3) for k, v in vc.items()}

        # Pick diverse representative real stock cases (closest to cluster center, max 1 per stock & spread across years)
        dists = np.sum((X[members] - centers[cid]) ** 2, axis=1)
        ranked = members[np.argsort(dists)]
        cases: list[dict[str, Any]] = []
        used_codes: set[str] = set()
        used_years: dict[int, int] = {}
        for r_idx in ranked:
            row = sub.iloc[int(r_idx)]
            code = str(row["code"])
            yr = int(row["year"])
            if code in used_codes:
                continue
            if used_years.get(yr, 0) >= 2 and len(ranked) > 30:
                continue
            used_codes.add(code)
            used_years[yr] = used_years.get(yr, 0) + 1
            cases.append(
                {
                    "date": str(row["date"])[:10],
                    "code": code,
                    "name": str(row.get("code_name", code)),
                    "board": str(row["board"]),
                    "industry": str(row.get("industry_name", "")),
                    "net_ret": round(float(row[ret_col]), 4),
                    "hold_days": int(row[hd_col]),
                    "regime_state": str(row.get("regime_state", "")),
                    "trapped_chip_60d": round(float(row["trapped_chip_ratio_60d"]), 3) if pd.notna(row["trapped_chip_ratio_60d"]) else None,
                    "vol_accel_3_20": round(float(row["vol_accel_3_20"]), 2) if pd.notna(row["vol_accel_3_20"]) else None,
                    "up_down_vol_10d": round(float(row["up_down_vol_ratio_10d"]), 2) if pd.notna(row["up_down_vol_ratio_10d"]) else None,
                    "money_flow_5d": round(float(row["money_flow_persist_5d"]), 2) if pd.notna(row["money_flow_persist_5d"]) else None,
                    "rps_20d": round(float(row["rps_20d"]), 2) if pd.notna(row["rps_20d"]) else None,
                }
            )
            if len(cases) >= cases_per_cluster:
                break

        archetypes.append(
            {
                "archetype_id": f"{track_cfg.track.upper()}_A{cid + 1}",
                "label": name,
                "n_waves": int(len(members)),
                "share": round(len(members) / len(sub), 4),
                "median_hold_days": round(float(sub_c[hd_col].median()), 1),
                "mean_net_ret": round(float(sub_c[ret_col].mean()), 4),
                "regime_mix": reg_dist,
                "centroid_z": center_z,
                "median_portrait": portrait,
                "real_cases": cases,
            }
        )

    return {
        "n_ignition_waves": int(len(sub)),
        "archetypes": archetypes,
    }


def _extract_rule_examples(
    df: pd.DataFrame,
    wave_idx: np.ndarray,
    track_cfg: TrackLabelConfig,
    n_winners: int = 3,
    n_failures: int = 2,
) -> dict[str, list[dict[str, Any]]]:
    """Pull real 2016-2022 winner & failure examples for a candidate strategy."""
    y_col = f"y_{track_cfg.track}"
    ret_col = f"net_ret_{track_cfg.track}"
    hd_col = f"hold_days_{track_cfg.track}"

    sub = df.iloc[wave_idx]
    winners_df = sub[sub[y_col] == 1]
    failures_df = sub[sub[y_col] == 0]

    def _pick(frame: pd.DataFrame, k: int, ascending: bool) -> list[dict[str, Any]]:
        if frame.empty:
            return []
        ordered = frame.sort_values(ret_col, ascending=ascending)
        picked: list[dict[str, Any]] = []
        used_codes: set[str] = set()
        used_years: set[int] = set()
        # First pass: prefer distinct years & stocks
        for _, row in ordered.iterrows():
            code = str(row["code"])
            yr = int(row["year"])
            if code in used_codes or yr in used_years:
                continue
            used_codes.add(code)
            used_years.add(yr)
            picked.append(
                {
                    "date": str(row["date"])[:10],
                    "code": code,
                    "name": str(row.get("code_name", code)),
                    "industry": str(row.get("industry_name", "")),
                    "net_ret": round(float(row[ret_col]), 4),
                    "hold_days": int(row[hd_col]),
                    "regime_state": str(row.get("regime_state", "")),
                }
            )
            if len(picked) >= k:
                return picked
        # Second pass if fewer distinct years
        for _, row in ordered.iterrows():
            code = str(row["code"])
            if code in used_codes:
                continue
            used_codes.add(code)
            picked.append(
                {
                    "date": str(row["date"])[:10],
                    "code": code,
                    "name": str(row.get("code_name", code)),
                    "industry": str(row.get("industry_name", "")),
                    "net_ret": round(float(row[ret_col]), 4),
                    "hold_days": int(row[hd_col]),
                    "regime_state": str(row.get("regime_state", "")),
                }
            )
            if len(picked) >= k:
                break
        return picked

    # Pick solid representative winners (around 70th-90th pct return, not freak anomalies) and stop-loss failures
    if len(winners_df) > 10:
        q75 = float(winners_df[ret_col].quantile(0.75))
        winners_df = winners_df.assign(_dist=(winners_df[ret_col] - q75).abs()).sort_values("_dist")
        win_cases = _pick(winners_df, n_winners, ascending=False)
    else:
        win_cases = _pick(winners_df, n_winners, ascending=False)
    fail_cases = _pick(failures_df, n_failures, ascending=True)
    return {"winners": win_cases, "failures": fail_cases}


def _synthesize_rule_title(rule: dict[str, Any]) -> str:
    """Create a readable Chinese strategy title from its K-line supply, demand, and context factors."""
    fac_zh = {
        "trapped_chip_ratio_60d": "低套牢筹码",
        "dist_high_60d": "近60日前高",
        "atr_contraction_10_60": "振幅收敛蓄势",
        "turn_shrink_3_15": "缩量洗盘惜售",
        "ma_struct_20_60": "中期多头排列",
        "vwap_dev_20d": "贴近20日成本线",
        "ret_5d_atr": "短期未过热",
        "upper_shadow_pressure": "低上影抛压",
        "vol_accel_3_20": "3日放量加速",
        "vol_ratio_20d": "单日点火放量",
        "money_flow_persist_5d": "5日净主动买力",
        "up_down_vol_ratio_10d": "涨放跌缩吸筹",
        "price_impact_eff_3d": "锁仓高效推升",
        "bar_close_pos": "收盘强承接",
        "rps_20d": "20日资金强势",
        "stock_vs_ind_5d": "板块领涨先锋",
        "turn_level_5d": "活跃换手承接",
        "ind_profit_yoy_med": "高景气行业",
        "ind_rank_pct_20d": "20日主线行业",
        "ind_rank_pct_5d": "5日资金主线",
        "ind_amt_ratio_3_20": "行业增量资金",
        "profit_yoy_pit": "高业绩增速",
        "roe_pit": "高ROE质量",
        "pb_pct_3y": "低估值分位",
        "recent_catalyst_30d": "业绩预告催化",
        "circ_mcap_log": "适中流通盘",
    }
    parts = [fac_zh.get(c["factor"], c["factor"]) for c in rule["conditions"]]
    return " × ".join(parts)


class StrongStockAttributionOp:
    """Operator 3: 2016-2022 dual-track strong-stock attribution & orthogonal sparse candidate generator."""

    def __init__(
        self,
        data_cfg: DataConfig,
        attr_cfg: AttributionConfig | None = None,
        registry: FactorRegistry | None = None,
    ) -> None:
        self.data_cfg = data_cfg
        self.attr_cfg = attr_cfg or AttributionConfig()
        self.registry = registry or FactorRegistry.from_yaml()
        self.data_root = data_cfg.storage.data_root
        self.repo_root = Path(__file__).resolve().parents[2]

    def _load_sealed_training_panel(self) -> tuple[pd.DataFrame, dict[str, Any]]:
        """Load 2016-2022 bars + 4-layer factors strictly capped at end_date (2023+ untouched)."""
        start_d = self.attr_cfg.start_date
        end_d = self.attr_cfg.end_date
        start_yr = int(start_d[:4])
        end_yr = int(end_d[:4])
        if end_yr >= 2023:
            raise ValueError(
                f"OOS Leakage Guard: StrongStockAttributionOp end_date ({end_d}) must be <= 2022-12-31 "
                "to keep 2023-2026 strictly sealed for BayesianConfidenceOp."
            )

        bar_files = [
            str(self.data_root / "bars" / f"bars_{yr}.parquet")
            for yr in range(start_yr, end_yr + 1)
            if (self.data_root / "bars" / f"bars_{yr}.parquet").exists()
        ]
        fac_files = [
            str(self.data_root / "factors" / f"factors_{yr}.parquet")
            for yr in range(start_yr, end_yr + 1)
            if (self.data_root / "factors" / f"factors_{yr}.parquet").exists()
        ]
        if not bar_files or not fac_files:
            raise FileNotFoundError("Missing 2016-2022 bars or factors parquet files.")

        logger.info(
            "Loading strictly sealed training window [%s .. %s] (%d bar files, %d factor files)...",
            start_d,
            end_d,
            len(bar_files),
            len(fac_files),
        )
        con = duckdb.connect(":memory:")

        bars_sql = f"""
            SELECT
                CAST(date AS DATE) AS date,
                code,
                open, high, low, close, cum_adj_factor,
                is_suspended, is_open_limit_up, is_one_word_limit_up,
                is_open_limit_down, is_one_word_limit_down,
                is_tradable_universe AS bar_tradable
            FROM read_parquet({bar_files})
            WHERE CAST(date AS DATE) >= DATE '{start_d}'
              AND CAST(date AS DATE) <= DATE '{end_d}'
        """
        bars_df = con.execute(bars_sql).df()
        bars_df["date"] = pd.to_datetime(bars_df["date"]).dt.strftime("%Y-%m-%d")

        # Verify strict temporal ceiling
        max_bar_date = str(bars_df["date"].max())
        assert max_bar_date <= end_d, f"Temporal leakage detected: max_bar_date={max_bar_date} > {end_d}"

        logger.info("Computing path-aware Triple-Barrier labels on %d bar rows...", len(bars_df))
        labels_df = compute_panel_track_labels(bars_df, self.attr_cfg.tracks)
        del bars_df

        fac_sql = f"""
            SELECT *
            FROM read_parquet({fac_files})
            WHERE CAST(date AS DATE) >= DATE '{start_d}'
              AND CAST(date AS DATE) <= DATE '{end_d}'
        """
        fac_df = con.execute(fac_sql).df()
        fac_df["date"] = pd.to_datetime(fac_df["date"]).dt.strftime("%Y-%m-%d")

        # Load Layer 1 (Macro), Layer 2 (Market Regime), and security names
        macro_path = self.data_root / "factors" / "macro_regime_daily.parquet"
        mkt_path = self.data_root / "factors" / "market_regime_daily.parquet"
        sec_path = self.data_root / "meta" / "securities_master.parquet"

        macro_df = con.execute(
            f"""
            SELECT CAST(date AS DATE) AS date,
                   m1_m2_spread, m1_m2_chg_3m, pmi_mfg, ppi_cpi_spread,
                   cn10y_yield, us10y_yield, us2y_yield, cn_us_10y_spread,
                   usd_cny_chg_20d, equity_risk_premium, all_a_profit_cycle_yoy
            FROM read_parquet('{macro_path}')
            WHERE CAST(date AS DATE) >= DATE '{start_d}' AND CAST(date AS DATE) <= DATE '{end_d}'
            """
        ).df()
        macro_df["date"] = pd.to_datetime(macro_df["date"]).dt.strftime("%Y-%m-%d")

        mkt_df = con.execute(
            f"""
            SELECT CAST(date AS DATE) AS date,
                   regime_state, mkt_vol_ratio_60, mkt_amt_ratio_5_20,
                   mkt_above_ma20_pct, size_style_spread_20d,
                   prev_lu_next_ret_ma3, failed_lu_rate_ma5, bse_siphon_zscore
            FROM read_parquet('{mkt_path}')
            WHERE CAST(date AS DATE) >= DATE '{start_d}' AND CAST(date AS DATE) <= DATE '{end_d}'
            """
        ).df()
        mkt_df["date"] = pd.to_datetime(mkt_df["date"]).dt.strftime("%Y-%m-%d")

        sec_df = con.execute(
            f"SELECT code, code_name FROM read_parquet('{sec_path}')"
        ).df().drop_duplicates(subset=["code"])
        con.close()

        # Merge labels + factors on (code, date)
        panel = fac_df.merge(labels_df, on=["code", "date"], how="inner")
        del fac_df, labels_df

        raw_total = len(panel)
        tradable_mask = panel["is_tradable_universe"].fillna(False).to_numpy(dtype=bool)
        fin_risk_mask = panel["fin_risk_flag"].fillna(False).to_numpy(dtype=bool)
        next_open_lu = panel["next_open_limit_up"].fillna(False).to_numpy(dtype=bool)
        next_ow_lu = panel["next_one_word_limit_up"].fillna(False).to_numpy(dtype=bool)

        audit: dict[str, Any] = {
            "window": f"{start_d} .. {end_d}",
            "oos_sealed_note": "2023-01-01 onwards strictly untouched (zero bars/factors loaded)",
            "max_date_loaded": max_bar_date,
            "total_panel_rows": int(raw_total),
            "non_tradable_excluded": int((~tradable_mask).sum()),
            "tradable_rows": int(tradable_mask.sum()),
            "fin_risk_in_tradable": int((tradable_mask & fin_risk_mask).sum()),
            "fin_risk_in_tradable_pct": round(float((tradable_mask & fin_risk_mask).sum() / max(1, tradable_mask.sum())), 4),
            "next_open_limit_up_in_tradable": int((tradable_mask & next_open_lu).sum()),
            "next_one_word_limit_up_in_tradable": int((tradable_mask & next_ow_lu).sum()),
            "exclude_fin_risk_applied": self.attr_cfg.exclude_fin_risk,
        }

        keep = tradable_mask.copy()
        if self.attr_cfg.exclude_fin_risk:
            keep &= ~fin_risk_mask

        panel = panel.loc[keep].copy()
        panel = panel.merge(macro_df, on="date", how="left")
        panel = panel.merge(mkt_df, on="date", how="left")
        panel = panel.merge(sec_df, on="code", how="left")
        panel["year"] = panel["date"].str.slice(0, 4).astype(np.int32)

        # Sort once by (code, date) and assign dense stock_id & stock_seq for O(1) wave deduplication
        panel = panel.sort_values(["code", "date"], kind="mergesort").reset_index(drop=True)
        panel["stock_id"] = pd.factorize(panel["code"])[0].astype(np.int32)
        panel["stock_seq"] = panel.groupby("stock_id", sort=False).cumcount().astype(np.int32)

        # Downcast float64 factor columns to float32 to keep memory footprint lean
        for c in panel.select_dtypes(include=["float64"]).columns:
            panel[c] = panel[c].astype(np.float32)

        audit["filtered_clean_rows"] = int(len(panel))
        audit["unique_stocks_covered"] = int(panel["code"].nunique())
        return panel, audit

    def run(
        self,
        write_outputs: bool = True,
        report_path: Path | None = None,
        draft_json_path: Path | None = None,
    ) -> dict[str, Any]:
        """Execute full 4-stage StrongStockAttributionOp on 2016-2022 and persist artifacts."""
        panel, data_audit = self._load_sealed_training_panel()

        stock_factor_cols = [
            name
            for name, spec in self.registry.specs.items()
            if spec.table == "stock_factors" and name in panel.columns
        ]

        track_reports: dict[str, Any] = {}
        all_draft_strategies: list[dict[str, Any]] = []

        for t_cfg in self.attr_cfg.tracks:
            track = t_cfg.track
            y_col = f"y_{track}"
            out_col = f"outcome_{track}"
            ret_col = f"net_ret_{track}"
            hd_col = f"hold_days_{track}"

            valid_mask = panel[y_col].to_numpy(dtype=np.int8) >= 0
            sub_df = panel.loc[valid_mask].reset_index(drop=True)
            # Re-index stock_seq cleanly on sub_df? No! Keep original stock_seq so trading-bar gaps stay exact!

            n_valid = len(sub_df)
            n_censored = int(len(panel) - n_valid)
            y_arr = sub_df[y_col].to_numpy(dtype=np.int8)
            out_arr = sub_df[out_col].to_numpy(dtype=np.int8)
            ret_arr = sub_df[ret_col].to_numpy(dtype=np.float64)

            base_rate = float(np.mean(y_arr == 1)) if n_valid > 0 else 0.0
            yearly_base: dict[str, dict[str, Any]] = {}
            for yr in sorted(sub_df["year"].unique().tolist()):
                my = sub_df["year"].to_numpy() == yr
                yearly_base[str(yr)] = {
                    "n_rows": int(my.sum()),
                    "base_rate": round(float(np.mean(y_arr[my] == 1)), 4),
                    "mean_net_ret": round(float(np.nanmean(ret_arr[my])), 4),
                }

            logger.info(
                "[%s] Valid rows=%d (censored/unbuyable=%d), base_rate=%.2f%%, mean_net_ret=%.2f%%",
                track,
                n_valid,
                n_censored,
                base_rate * 100.0,
                float(np.nanmean(ret_arr)) * 100.0,
            )

            # Stage 1: Single-factor forward Lift scan across all 26 stock/sector factors
            logger.info("[%s] Stage 1: Single-factor forward Lift scan...", track)
            single_lift = scan_single_factor_lift(
                df=sub_df,
                y_col=y_col,
                ret_col=ret_col,
                factor_cols=stock_factor_cols,
                registry=self.registry,
                n_bins=5,
                prior_m=self.attr_cfg.prior_m,
            )

            # Stage 2: Strong-stock launch archetype clustering + real historical case cards
            logger.info("[%s] Stage 2: Strong-stock launch archetype clustering...", track)
            archetypes_info = _cluster_strong_archetypes(
                df=sub_df,
                track_cfg=t_cfg,
                n_clusters=self.attr_cfg.n_archetypes,
                cases_per_cluster=5,
            )

            # Stage 3: Constrained orthogonal K-line supply-demand Beam Search
            logger.info("[%s] Stage 3: Constrained orthogonal K-line supply-demand Beam Search...", track)
            min_w = self.attr_cfg.gentle_min_waves if track == "gentle_mid_long" else self.attr_cfg.short_min_waves
            # Allow track-aligned + shared factors (keeping all K-line supply/demand available for cross-discovery)
            track_factors = [
                f
                for f in stock_factor_cols
                if (
                    self.registry.specs[f].track in (track, "shared")
                    or f in KLINE_SUPPLY_FACTORS
                    or f in KLINE_DEMAND_FACTORS
                )
            ]
            raw_rules = run_constrained_beam_search(
                df=sub_df,
                track_cfg=t_cfg,
                factor_cols=track_factors,
                registry=self.registry,
                beam_width=self.attr_cfg.beam_width,
                max_depth=self.attr_cfg.max_depth,
                min_waves=min_w,
                max_raw_rate=self.attr_cfg.max_raw_trigger_rate,
                max_output_rules=self.attr_cfg.max_rules_per_track,
                prior_m=self.attr_cfg.prior_m,
                min_mean_net_ret=0.008 if track == "gentle_mid_long" else 0.0035,
                min_pos_lift_years=5 if track == "gentle_mid_long" else 4,
                max_factor_reuse=2,
            )

            # Stage 4: Attach Regime Affinity Profile & real hit examples
            enriched_rules: list[dict[str, Any]] = []
            prefix = "GENTLE" if track == "gentle_mid_long" else "SHORT"
            for r_i, rule in enumerate(raw_rules, start=1):
                wave_idx = rule.pop("_wave_idx")
                affinity = compute_regime_affinity_profile(sub_df, wave_idx, t_cfg, prior_m=20.0)
                examples = _extract_rule_examples(sub_df, wave_idx, t_cfg, n_winners=3, n_failures=2)
                strategy_id = f"SD_{prefix}_{r_i:02d}"
                title = _synthesize_rule_title(rule)

                enriched = {
                    "strategy_id": strategy_id,
                    "version": "draft_1.0",
                    "lifecycle_status": "CANDIDATE_DRAFT",
                    "track": track,
                    "title": title,
                    "label_spec": {
                        "horizon_days": t_cfg.horizon_days,
                        "target_gain": t_cfg.target_gain,
                        "stop_loss": t_cfg.stop_loss,
                        "cooldown_days": t_cfg.cooldown_days,
                        "round_trip_cost": t_cfg.round_trip_cost,
                    },
                    "conditions": rule["conditions"],
                    "condition_labels": rule["condition_labels"],
                    "kline_supply_factors": rule["kline_supply_factors"],
                    "kline_demand_factors": rule["kline_demand_factors"],
                    "context_anchor_factors": rule["context_anchor_factors"],
                    "anti_tail_guard": rule["anti_tail_guard"],
                    "beam_score": rule["beam_score"],
                    "in_sample_2016_2022": rule["stats"],
                    "regime_affinity_2016_2022": affinity,
                    "examples_2016_2022": examples,
                }
                enriched_rules.append(enriched)
                all_draft_strategies.append(enriched)

            track_reports[track] = {
                "label_spec": {
                    "horizon_days": t_cfg.horizon_days,
                    "target_gain": t_cfg.target_gain,
                    "stop_loss": t_cfg.stop_loss,
                    "cooldown_days": t_cfg.cooldown_days,
                    "round_trip_cost": t_cfg.round_trip_cost,
                    "anti_tail_guard": {
                        "max_ret_5d_atr": t_cfg.max_ret_5d_atr,
                        "max_turn_level_5d": t_cfg.max_turn_level_5d,
                    },
                },
                "pool_summary": {
                    "n_valid_rows": int(n_valid),
                    "n_censored_or_unbuyable": int(n_censored),
                    "base_rate": round(base_rate, 4),
                    "tp_rate": round(float(np.mean(out_arr == 1)), 4),
                    "sl_rate": round(float(np.mean(out_arr == 0)), 4),
                    "time_exp_rate": round(float(np.mean(out_arr == 2)), 4),
                    "mean_net_ret": round(float(np.nanmean(ret_arr)), 4),
                    "yearly_base": yearly_base,
                },
                "single_factor_lift": single_lift,
                "archetypes": archetypes_info,
                "candidate_strategies": enriched_rules,
            }

        payload: dict[str, Any] = {
            "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "data_audit": data_audit,
            "hard_constraints": {
                "training_window": f"{self.attr_cfg.start_date} .. {self.attr_cfg.end_date}",
                "oos_sealed_window": "2023-01-01 .. present (untouched)",
                "orthogonal_clusters_enforced": True,
                "mandatory_kline_supply_and_demand": True,
                "kline_supply_pool": sorted(KLINE_SUPPLY_FACTORS),
                "kline_demand_pool": sorted(KLINE_DEMAND_FACTORS),
                "context_anchor_pool": sorted(CONTEXT_ANCHOR_FACTORS),
            },
            "tracks": track_reports,
            "candidates_draft": all_draft_strategies,
        }

        if write_outputs:
            out_json = draft_json_path or (self.data_root / "strategies" / "candidates_draft.json")
            out_json.parent.mkdir(parents=True, exist_ok=True)
            with open(out_json, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
            logger.info("Saved candidate draft JSON to %s", out_json)

            out_md = report_path or (self.repo_root / "docs" / "STRONG_STOCK_ATTRIBUTION_2016_2022.md")
            out_md.parent.mkdir(parents=True, exist_ok=True)
            md_text = render_attribution_markdown(payload)
            with open(out_md, "w", encoding="utf-8") as f:
                f.write(md_text)
            logger.info("Saved empirical attribution report to %s", out_md)

        return payload


def _fmt_pct(v: float | None) -> str:
    if v is None or not np.isfinite(v):
        return "-"
    return f"{v * 100:.2f}%"


def render_attribution_markdown(payload: dict[str, Any]) -> str:
    """Render a clean, human-readable empirical attribution report for collaborative strategy selection."""
    audit = payload["data_audit"]
    lines: list[str] = [
        "# A 股强势股实证归因与正交稀疏候选策略报告（2016–2022 样本内）",
        "",
        f"> **生成时间**：`{payload['generated_at']}`  ",
        f"> **严格样本窗**：`{audit['window']}`（`2023–2026` 完全封存未触碰，留作算子 5 样本外贝叶斯考场）  ",
        "> **核心硬约束**：① 跨簇正交（零同簇共线因子）；② 每条策略强制包含 **K线供需/筹码结构因子** + **K线资金/买力因子**；③ 严格 `T+1` 开盘买入、剔除开盘涨停买不进、保守止损优先、跌停顺延、`0.30%` 双边摩擦成本。",
        "",
        "---",
        "",
        "## 一、数据边界、防作弊审计与 20% 尾部噪声剔除",
        "",
        "| 审计项 | 实测数值 | 说明 |",
        "| :--- | ---: | :--- |",
        f"| 样本内最晚日期 | `{audit['max_date_loaded']}` | 严格 `<= 2022-12-30`，零未来穿越 |",
        f"| 原始股日行数 | `{audit['total_panel_rows']:,}` | `2016-2022` 全量面板（含退市股） |",
        f"| 非可交易池剔除 | `{audit['non_tradable_excluded']:,}` | 北交所、停牌、次新 `<60` 日、ST/退市警示 |",
        f"| 财务高风险排除 (`fin_risk_flag`) | `{audit['fin_risk_in_tradable']:,}` ({_fmt_pct(audit['fin_risk_in_tradable_pct'])}) | 个人小资金排雷硬过滤 |",
        f"| 次日开盘即涨停买不进（含一字板） | `{audit['next_open_limit_up_in_tradable']:,}` (一字 `{audit['next_one_word_limit_up_in_tradable']:,}`) | 标记为不可买入并剔除 |",
        f"| 清洗后有效研究池 | `{audit['filtered_clean_rows']:,}` 行 / `{audit['unique_stocks_covered']:,}` 只股 | 双赛道共用基准池 |",
        "",
    ]

    track_titles = {
        "gentle_mid_long": "温和/中长期主赛道（60日内先达 +25% / 不破 -10%，冷却期 20 日）",
        "short_capital": "短期资金供需辅赛道（15日内先达 +15% / 不破 -6%，冷却期 10 日）",
    }

    for track_key, t_data in payload["tracks"].items():
        ps = t_data["pool_summary"]
        lines.extend(
            [
                "---",
                "",
                f"## {track_titles.get(track_key, track_key)}",
                "",
                "### 1. 基准分布（随机买入基准先验 $p_0$）",
                "",
                f"- **有效股日**：`{ps['n_valid_rows']:,}`（末尾截断/不可买入 `{ps['n_censored_or_unbuyable']:,}`）",
                f"- **无条件达标基准先验 $p_0$**：**{_fmt_pct(ps['base_rate'])}**（止盈 {_fmt_pct(ps['tp_rate'])} / 止损 {_fmt_pct(ps['sl_rate'])} / 到期平仓 {_fmt_pct(ps['time_exp_rate'])}）",
                f"- **无条件扣费平均净收益**：`{_fmt_pct(ps['mean_net_ret'])}`",
                "",
                "| 年份 | 有效股日 | 当年基准胜率 $p_0$ | 当年平均扣费净收益 |",
                "| :--- | ---: | ---: | ---: |",
            ]
        )
        for yr, ys in sorted(ps["yearly_base"].items()):
            lines.append(
                f"| `{yr}` | {ys['n_rows']:,} | {_fmt_pct(ys['base_rate'])} | {_fmt_pct(ys['mean_net_ret'])} |"
            )

        # Single-factor forward Lift top table
        lines.extend(
            [
                "",
                "### 2. 单因子全样本正向 Lift 排行榜（Top 14，验证真规律 vs 伪规律）",
                "",
                "| 排名 | 因子 | 角色 | 相关簇 | 最优分箱 | 正向胜率 | Lift | 扣费净收益 | 跨年有效 (Lift>1.03) |",
                "| ---: | :--- | :--- | :--- | :--- | ---: | ---: | ---: | :---: |",
            ]
        )
        role_zh = {
            "kline_supply": "K线供需/筹码",
            "kline_demand": "K线资金/买力",
            "context_anchor": "行业/基本面/市值",
        }
        for idx_f, f_row in enumerate(t_data["single_factor_lift"][:14], start=1):
            lines.append(
                f"| {idx_f} | `{f_row['factor']}` | {role_zh.get(f_row['role'], f_row['role'])} | "
                f"`{f_row['corr_cluster']}` | `{f_row['best_bin']}` | {_fmt_pct(f_row['best_hit_rate'])} | "
                f"**{f_row['best_lift']:.2f}x** | {_fmt_pct(f_row['best_mean_net_ret'])} | "
                f"{f_row['best_positive_years']}/{f_row['total_years']} |"
            )

        # Archetype clustering + real historical stock cases
        arch_info = t_data["archetypes"]
        lines.extend(
            [
                "",
                f"### 3. 强势股启动点 ($T_0$) 上涨原因原型聚类（共 `{arch_info['n_ignition_waves']:,}` 次去重独立强势波段）",
                "",
            ]
        )
        for arch in arch_info["archetypes"]:
            mix_str = " / ".join(f"{k}:{v*100:.0f}%" for k, v in arch["regime_mix"].items())
            p = arch["median_portrait"]
            lines.extend(
                [
                    f"#### `{arch['archetype_id']}`：{arch['label']}（占比 `{arch['share']*100:.1f}%`，`{arch['n_waves']:,}` 波）",
                    f"- **波段特征**：中位达标耗时 `{arch['median_hold_days']}` 交易日，平均扣费净收益 `{_fmt_pct(arch['mean_net_ret'])}`，行情分布 `{mix_str}`",
                    (
                        f"- **中位 K线供需/资金画像**：套牢筹码 `{p.get('trapped_chip_ratio_60d', '-')}` | "
                        f"3日放量加速 `{p.get('vol_accel_3_20', '-')}` | 涨放跌缩比 `{p.get('up_down_vol_ratio_10d', '-')}` | "
                        f"5日净买力 `{p.get('money_flow_persist_5d', '-')}` | RPS20 `{p.get('rps_20d', '-')}` | "
                        f"PB3年分位 `{p.get('pb_pct_3y', '-')}`"
                    ),
                    "",
                    "| 启动日 $T_0$ | 股票 | 行业 | 板块 | 扣费净收益 | 耗时(日) | 市场状态 | 套牢筹码 | 放量加速 | 净买力5D | RPS20 |",
                    "| :--- | :--- | :--- | :--- | ---: | ---: | :--- | ---: | ---: | ---: | ---: |",
                ]
            )
            for c in arch["real_cases"]:
                lines.append(
                    f"| `{c['date']}` | `{c['code']}` {c['name']} | {c['industry']} | {c['board']} | "
                    f"**{_fmt_pct(c['net_ret'])}** | {c['hold_days']} | {c['regime_state']} | "
                    f"{c['trapped_chip_60d']} | {c['vol_accel_3_20']} | {c['money_flow_5d']} | {c['rps_20d']} |"
                )
            lines.append("")

        # Candidate sparse strategies
        lines.extend(
            [
                "### 4. 正交约束稀疏候选策略草案（强制含 K线供需 + K线资金，经独立波段去重与 Beta-二项收缩）",
                "",
            ]
        )
        if not t_data["candidate_strategies"]:
            lines.append("> 本赛道在当前严格门槛下未检出满足条件的组合，建议放宽 `min_waves` 或检查因子阈值。")
            lines.append("")
        else:
            lines.extend(
                [
                    "| 策略ID | 逻辑摘要 | 独立波段数 | 原始胜率 | 后验均值 | 95%后验下界 | 下界Lift | 扣费净收益 | 跨年正Lift |",
                    "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
                ]
            )
            for st in t_data["candidate_strategies"]:
                s = st["in_sample_2016_2022"]
                lines.append(
                    f"| `{st['strategy_id']}` | {st['title']} | {s['n_waves']:,} | {_fmt_pct(s['raw_rate'])} | "
                    f"{_fmt_pct(s['posterior_mean'])} | **{_fmt_pct(s['posterior_lower'])}** | **{s['lower_lift']:.2f}x** | "
                    f"**{_fmt_pct(s['mean_net_ret'])}** | {s['pos_lift_years']}/{s['total_years']} |"
                )
            lines.append("")

            for st in t_data["candidate_strategies"]:
                s = st["in_sample_2016_2022"]
                aff = st["regime_affinity_2016_2022"]
                lines.extend(
                    [
                        f"#### `{st['strategy_id']}` — {st['title']}",
                        f"- **稀疏条件**：`{'  AND  '.join(st['condition_labels'])}`",
                        f"- **K线供需**：`{', '.join(st['kline_supply_factors'])}` ｜ **K线资金**：`{', '.join(st['kline_demand_factors'])}` ｜ **背景锚**：`{', '.join(st['context_anchor_factors']) or '纯K线量价'}`",
                        f"- **防鱼尾护栏**：`ret_5d_atr <= {st['anti_tail_guard']['max_ret_5d_atr']}` 且 `turn_level_5d <= {st['anti_tail_guard']['max_turn_level_5d']}`",
                        f"- **总体表现（2016-2022）**：`{s['n_waves']}` 次独立波段，胜率 `{_fmt_pct(s['raw_rate'])}`（后验下界 `{_fmt_pct(s['posterior_lower'])}`，下界 Lift `{s['lower_lift']:.2f}x`），扣费平均净收益 `{_fmt_pct(s['mean_net_ret'])}`，止损率 `{_fmt_pct(s['sl_rate'])}`，平均持有 `{s['avg_hold_days']}` 日",
                    ]
                )
                # Yearly stability inline summary
                yr_parts = [
                    f"`{yr}`:{v['n']}波/{_fmt_pct(v['hit_rate'])}({v['lift_vs_yr']:.2f}x)"
                    for yr, v in sorted(s["yearly"].items())
                ]
                lines.append(f"- **分年稳健性**：{' · '.join(yr_parts)}")

                # Regime & Board affinity highlights
                board_aff = aff.get("board", {})
                reg_aff = aff.get("market_regime_state", {})
                liq_aff = aff.get("cn_liquidity_delta", {})
                fx_aff = aff.get("external_fx_backdrop", {})
                b_str = " ｜ ".join(
                    f"{k}:{v['n_waves']}波/{_fmt_pct(v['hit_rate'])}({v['lift_vs_slice']:.2f}x)"
                    for k, v in board_aff.items()
                )
                r_str = " ｜ ".join(
                    f"{k}:{v['n_waves']}波/{_fmt_pct(v['hit_rate'])}({v['lift_vs_slice']:.2f}x)"
                    for k, v in reg_aff.items()
                )
                m_str = " ｜ ".join(
                    f"{k}:{v['n_waves']}波/{_fmt_pct(v['hit_rate'])}({v['lift_vs_slice']:.2f}x)"
                    for k, v in {**liq_aff, **fx_aff}.items()
                )
                lines.append(f"- **板块拆分**：{b_str}")
                lines.append(f"- **第2层市场环境亲和度**：{r_str}")
                lines.append(f"- **第1层中美宏观亲和度**：{m_str}")

                # Concrete examples (both winners and stop-loss failures!)
                ex = st["examples_2016_2022"]
                win_str = "；".join(
                    f"`{c['date']}` {c['code']} {c['name']}({c['industry']}, **{_fmt_pct(c['net_ret'])}**, {c['hold_days']}日)"
                    for c in ex["winners"]
                )
                fail_str = "；".join(
                    f"`{c['date']}` {c['code']} {c['name']}({c['industry']}, {_fmt_pct(c['net_ret'])}, {c['hold_days']}日)"
                    for c in ex["failures"]
                )
                lines.append(f"- **典型成功案例**：{win_str or '无'}")
                lines.append(f"- **典型证伪失败案例**：{fail_str or '无'}")
                lines.append("")

    return "\n".join(lines) + "\n"
