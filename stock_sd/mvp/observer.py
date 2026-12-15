"""RiseObserverOp: Unified quantitative rising-stock observer for both historical rolling learning and live EOD scans."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from stock_sd.attribution.labeling import TrackLabelConfig, compute_panel_track_labels
from stock_sd.data.config import DataConfig
from stock_sd.mvp.objects import ObserverModeConfig, RisingEvent

logger = logging.getLogger(__name__)


DEFAULT_PULLBACK_UP_CONFIG = ObserverModeConfig(
    mode_id="pullback_up",
    track="gentle_mid_long",
    obs_window_days=20,
    ret_col="ret_20d",
    main_ret_min=0.03,
    main_ret_max=0.18,
    growth_ret_min=0.03,
    growth_ret_max=0.22,
    ret_5d_atr_min=-1.50,
    ret_5d_atr_max=1.60,
    vwap_dev_min=-0.01,
    vwap_dev_max=0.05,
    turn_5d_min=0.8,
    turn_5d_max=14.0,
    min_bar_close_pos=0.35,
    exclude_fin_risk=True,
    min_circ_mcap_yi=20.0,
    min_amt_ma10_yi=1.0,
    max_one_word_20d=1,
    require_above_ma20=True,
    require_ma20_rising=True,
    ret_5d_min=-0.03,
    ret_5d_max=0.04,
    require_capital_active=False,
    horizon_days=45,
    target_gain=0.20,
    stop_loss=0.09,
    cooldown_days=20,
    round_trip_cost=0.003,
)

DEFAULT_TREND_10D_CONFIG = ObserverModeConfig(
    mode_id="trend_10d",
    track="gentle_mid_long",
    obs_window_days=10,
    ret_col="ret_10d",
    main_ret_min=0.05,
    main_ret_max=0.22,
    growth_ret_min=0.06,
    growth_ret_max=0.30,
    ret_5d_atr_min=-0.20,
    ret_5d_atr_max=2.50,
    vwap_dev_min=-0.01,
    turn_5d_min=0.8,
    turn_5d_max=14.0,
    min_bar_close_pos=0.45,
    exclude_fin_risk=True,
    min_circ_mcap_yi=20.0,
    min_amt_ma10_yi=1.0,
    max_one_word_20d=1,
    horizon_days=45,
    target_gain=0.20,
    stop_loss=0.08,
    cooldown_days=20,
    round_trip_cost=0.003,
)

DEFAULT_EARLY_5D_CONFIG = ObserverModeConfig(
    mode_id="early_5d",
    track="short_capital",
    obs_window_days=5,
    ret_col="ret_5d",
    main_ret_min=0.02,
    main_ret_max=0.12,
    growth_ret_min=0.03,
    growth_ret_max=0.16,
    ret_5d_atr_min=0.50,
    ret_5d_atr_max=2.20,
    vwap_dev_min=-0.02,
    turn_5d_min=0.8,
    turn_5d_max=12.0,
    min_bar_close_pos=0.45,
    exclude_fin_risk=True,
    min_circ_mcap_yi=20.0,
    min_amt_ma10_yi=1.0,
    max_one_word_20d=1,
    horizon_days=12,
    target_gain=0.12,
    stop_loss=0.05,
    cooldown_days=10,
    round_trip_cost=0.003,
)

OBSERVER_PRESETS: dict[str, ObserverModeConfig] = {
    "pullback_up": DEFAULT_PULLBACK_UP_CONFIG,
    "trend_10d": DEFAULT_TREND_10D_CONFIG,
    "early_5d": DEFAULT_EARLY_5D_CONFIG,
}


def filter_rising_mask(df: pd.DataFrame, cfg: ObserverModeConfig) -> np.ndarray:
    """Single source of truth for Gate 2 (Anti-Manipulation Pre-Filter + Right-Side Start) across live & historical."""
    if df.empty:
        return np.zeros(0, dtype=bool)

    n = len(df)
    is_main = (df["board"].astype(str) == "MAIN").to_numpy()
    ret_obs = df[cfg.ret_col].to_numpy(dtype=np.float64)
    ret_lo = np.where(is_main, cfg.main_ret_min, cfg.growth_ret_min)
    ret_hi = np.where(is_main, cfg.main_ret_max, cfg.growth_ret_max)

    r5_atr = df["ret_5d_atr"].to_numpy(dtype=np.float64)
    vwap_dev = df["vwap_dev_20d"].to_numpy(dtype=np.float64)
    bcp = df["bar_close_pos"].to_numpy(dtype=np.float64)
    pct_chg = df["pct_chg"].to_numpy(dtype=np.float64) if "pct_chg" in df.columns else np.zeros(n)
    t5 = df["turn_level_5d"].to_numpy(dtype=np.float64)

    tradable = df["is_tradable_universe"].fillna(False).to_numpy(dtype=bool)
    fin_ok = ~df["fin_risk_flag"].fillna(False).to_numpy(dtype=bool) if cfg.exclude_fin_risk else np.ones(n, dtype=bool)
    not_ow_lu = ~df["is_one_word_limit_up"].fillna(False).to_numpy(dtype=bool) if "is_one_word_limit_up" in df.columns else np.ones(n, dtype=bool)
    not_ld_close = ~df["is_limit_down_close"].fillna(False).to_numpy(dtype=bool) if "is_limit_down_close" in df.columns else np.ones(n, dtype=bool)

    # Anti-manipulation & liquidity hard pre-filter (enforced whenever columns are present)
    anti_manip = np.ones(n, dtype=bool)
    if cfg.min_circ_mcap_yi > 0 and "circ_mcap_log" in df.columns:
        cm = df["circ_mcap_log"].to_numpy(dtype=np.float64)
        anti_manip &= np.isfinite(cm) & (cm >= float(np.log10(cfg.min_circ_mcap_yi)))
    if cfg.min_amt_ma10_yi > 0 and "amt_ma10" in df.columns:
        am10 = df["amt_ma10"].to_numpy(dtype=np.float64)
        anti_manip &= np.isfinite(am10) & (am10 >= cfg.min_amt_ma10_yi * 1e8)
    if cfg.max_one_word_20d >= 0 and "one_word_cnt_20d" in df.columns:
        ow20 = df["one_word_cnt_20d"].to_numpy(dtype=np.float64)
        anti_manip &= np.isfinite(ow20) & (ow20 <= cfg.max_one_word_20d)

    # Optional Z3 right-side trend structure constraints
    struct_ok = np.ones(n, dtype=bool)
    if cfg.require_above_ma20 and "above_ma20" in df.columns:
        struct_ok &= df["above_ma20"].fillna(False).to_numpy(dtype=bool)
    if cfg.require_ma20_rising and "ma20_rising" in df.columns:
        struct_ok &= df["ma20_rising"].fillna(False).to_numpy(dtype=bool)
    if cfg.vwap_dev_max is not None:
        struct_ok &= np.isfinite(vwap_dev) & (vwap_dev <= cfg.vwap_dev_max)
    if (cfg.ret_5d_min is not None or cfg.ret_5d_max is not None) and "ret_5d" in df.columns:
        r5 = df["ret_5d"].to_numpy(dtype=np.float64)
        struct_ok &= np.isfinite(r5)
        if cfg.ret_5d_min is not None:
            struct_ok &= r5 >= cfg.ret_5d_min
        if cfg.ret_5d_max is not None:
            struct_ok &= r5 <= cfg.ret_5d_max

    if cfg.require_capital_active:
        va = df["vol_accel_3_20"].to_numpy(dtype=np.float64)
        vr = df["vol_ratio_20d"].to_numpy(dtype=np.float64)
        mfp = df["money_flow_persist_5d"].to_numpy(dtype=np.float64)
        pie = df["price_impact_eff_3d"].to_numpy(dtype=np.float64)
        close_ok = (np.nan_to_num(bcp, nan=0.0) >= cfg.min_bar_close_pos) | (np.nan_to_num(pct_chg, nan=-9.0) > 0.0)
        capital_active = (
            (np.nan_to_num(va, nan=0.0) >= 1.0)
            | (np.nan_to_num(vr, nan=0.0) >= 1.15)
            | (np.nan_to_num(mfp, nan=-9.0) > 0.05)
            | (np.nan_to_num(pie, nan=-9.0) >= 0.30)
        )
    else:
        close_ok = np.ones(n, dtype=bool)
        capital_active = np.ones(n, dtype=bool)

    return (
        tradable
        & fin_ok
        & not_ow_lu
        & not_ld_close
        & anti_manip
        & struct_ok
        & np.isfinite(ret_obs)
        & (ret_obs >= ret_lo)
        & (ret_obs <= ret_hi)
        & np.isfinite(r5_atr)
        & (r5_atr >= cfg.ret_5d_atr_min)
        & (r5_atr <= cfg.ret_5d_atr_max)
        & np.isfinite(vwap_dev)
        & (vwap_dev >= cfg.vwap_dev_min)
        & np.isfinite(t5)
        & (t5 >= cfg.turn_5d_min)
        & (t5 <= cfg.turn_5d_max)
        & close_ok
        & capital_active
    )


class RiseObserverOp:
    """Operator 1 (Unified): Scans live or historical RisingEvents with zero train/serve skew."""

    def __init__(self, data_cfg: DataConfig) -> None:
        self.data_cfg = data_cfg
        self.data_root = data_cfg.storage.data_root

    def _bar_files_for_range(self, start_date: str, end_date: str) -> list[str]:
        y0 = int(start_date[:4])
        y1 = int(end_date[:4])
        files = [
            str(self.data_root / "bars" / f"bars_{yr}.parquet")
            for yr in range(y0, y1 + 1)
            if (self.data_root / "bars" / f"bars_{yr}.parquet").exists()
        ]
        if not files:
            raise FileNotFoundError(f"No bars parquet files found for [{start_date} .. {end_date}]")
        return files

    def _factor_files_for_range(self, start_date: str, end_date: str) -> list[str]:
        y0 = int(start_date[:4])
        y1 = int(end_date[:4])
        files = [
            str(self.data_root / "factors" / f"factors_{yr}.parquet")
            for yr in range(y0, y1 + 1)
            if (self.data_root / "factors" / f"factors_{yr}.parquet").exists()
        ]
        if not files:
            raise FileNotFoundError(f"No factors parquet files found for [{start_date} .. {end_date}]")
        return files

    def _load_bars_with_obs_returns(self, start_date: str, end_date: str) -> pd.DataFrame:
        """Load bars strictly <= end_date with a 30-day warm-up pad before start_date for exact ret_5d / ret_10d."""
        pad_start = (datetime.strptime(start_date, "%Y-%m-%d") - timedelta(days=30)).strftime("%Y-%m-%d")
        bar_files = self._bar_files_for_range(pad_start, end_date)
        con = duckdb.connect(":memory:")
        bars_df = con.execute(
            f"""
            SELECT
                CAST(date AS DATE) AS date,
                code, open, high, low, close, turn, pct_chg, cum_adj_factor,
                is_suspended, is_open_limit_up, is_one_word_limit_up,
                is_open_limit_down, is_one_word_limit_down, is_limit_down_close,
                is_failed_limit_up
            FROM read_parquet({bar_files})
            WHERE CAST(date AS DATE) >= DATE '{pad_start}'
              AND CAST(date AS DATE) <= DATE '{end_date}'
            ORDER BY code, date
            """
        ).df()
        con.close()
        bars_df["date"] = pd.to_datetime(bars_df["date"]).dt.strftime("%Y-%m-%d")
        if bars_df.empty:
            return bars_df

        # Strict temporal ceiling assertion
        max_d = str(bars_df["date"].max())
        assert max_d <= end_date, f"Look-ahead violation: loaded bar date {max_d} > {end_date}"

        adj_close = bars_df["close"].to_numpy(dtype=np.float64) * bars_df["cum_adj_factor"].to_numpy(dtype=np.float64)
        bars_df["_adj_c"] = adj_close
        g = bars_df.groupby("code", sort=False)["_adj_c"]
        bars_df["ret_5d"] = (bars_df["_adj_c"] / g.shift(5) - 1.0).astype(np.float32)
        bars_df["ret_10d"] = (bars_df["_adj_c"] / g.shift(10) - 1.0).astype(np.float32)
        bars_df.drop(columns=["_adj_c"], inplace=True)
        return bars_df

    def _load_context_tables(self, start_date: str, end_date: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        macro_path = self.data_root / "factors" / "macro_regime_daily.parquet"
        mkt_path = self.data_root / "factors" / "market_regime_daily.parquet"
        sec_path = self.data_root / "meta" / "securities_master.parquet"

        con = duckdb.connect(":memory:")
        macro_df = con.execute(
            f"""
            SELECT CAST(date AS DATE) AS date,
                   m1_m2_spread, m1_m2_chg_3m, pmi_mfg, cn10y_yield, us10y_yield, us2y_yield,
                   credit_bond_mom_60d, usd_cny_chg_20d, equity_risk_premium, all_a_profit_cycle_yoy
            FROM read_parquet('{macro_path}')
            WHERE CAST(date AS DATE) >= DATE '{start_date}' AND CAST(date AS DATE) <= DATE '{end_date}'
            """
        ).df()
        macro_df["date"] = pd.to_datetime(macro_df["date"]).dt.strftime("%Y-%m-%d")

        mkt_df = con.execute(
            f"""
            SELECT CAST(date AS DATE) AS date,
                   regime_state, mkt_vol_ratio_60, mkt_amt_ratio_5_20,
                   mkt_above_ma20_pct, size_style_spread_20d, hs300_ma20_dev,
                   prev_lu_next_ret_ma3, failed_lu_rate_ma5, bse_siphon_zscore
            FROM read_parquet('{mkt_path}')
            WHERE CAST(date AS DATE) >= DATE '{start_date}' AND CAST(date AS DATE) <= DATE '{end_date}'
            """
        ).df()
        mkt_df["date"] = pd.to_datetime(mkt_df["date"]).dt.strftime("%Y-%m-%d")

        sec_df = con.execute(f"SELECT code, code_name FROM read_parquet('{sec_path}')").df().drop_duplicates(subset=["code"])
        con.close()
        return macro_df, mkt_df, sec_df

    def scan_live(
        self,
        trade_date: str,
        mode_cfg: ObserverModeConfig = DEFAULT_TREND_10D_CONFIG,
    ) -> tuple[list[RisingEvent], pd.DataFrame]:
        """Fast post-close scan for RisingEvents on `trade_date` strictly using data <= trade_date."""
        bars_df = self._load_bars_with_obs_returns(trade_date, trade_date)
        bars_day = bars_df.loc[bars_df["date"] == trade_date].copy()
        if bars_day.empty:
            return [], pd.DataFrame()

        fac_files = self._factor_files_for_range(trade_date, trade_date)
        con = duckdb.connect(":memory:")
        fac_day = con.execute(
            f"SELECT * FROM read_parquet({fac_files}) WHERE CAST(date AS DATE) = DATE '{trade_date}'"
        ).df()
        con.close()
        fac_day["date"] = pd.to_datetime(fac_day["date"]).dt.strftime("%Y-%m-%d")
        if fac_day.empty:
            return [], pd.DataFrame()

        macro_df, mkt_df, sec_df = self._load_context_tables(trade_date, trade_date)
        bar_cols = ["code", "date", "open", "high", "low", "close", "pct_chg", "cum_adj_factor", "ret_5d", "ret_10d", "is_one_word_limit_up", "is_limit_down_close"]
        panel = fac_day.merge(bars_day[bar_cols], on=["code", "date"], how="inner")
        panel = panel.merge(macro_df, on="date", how="left").merge(mkt_df, on="date", how="left").merge(sec_df, on="code", how="left")

        mask = filter_rising_mask(panel, mode_cfg)
        rising_df = panel.loc[mask].sort_values(mode_cfg.ret_col, ascending=False).reset_index(drop=True)

        events: list[RisingEvent] = []
        for _, r in rising_df.iterrows():
            events.append(
                RisingEvent(
                    date=str(r["date"])[:10],
                    code=str(r["code"]),
                    code_name=str(r.get("code_name", r["code"])),
                    board=str(r["board"]),
                    industry_name=str(r.get("industry_name", "")),
                    observer_mode=mode_cfg.mode_id,
                    ret_obs=round(float(r[mode_cfg.ret_col]), 4),
                    ret_5d_atr=round(float(r["ret_5d_atr"]), 3),
                    turn_5d=round(float(r["turn_level_5d"]), 2),
                    vol_accel_3_20=round(float(r["vol_accel_3_20"]), 2) if pd.notna(r["vol_accel_3_20"]) else 0.0,
                    vwap_dev_20d=round(float(r["vwap_dev_20d"]), 4),
                    bar_close_pos=round(float(r["bar_close_pos"]), 3),
                    regime_state=str(r.get("regime_state", "")),
                )
            )
        return events, rising_df

    def scan_historical_with_outcomes(
        self,
        start_date: str,
        end_date: str,
        mode_cfg: ObserverModeConfig = DEFAULT_TREND_10D_CONFIG,
    ) -> tuple[pd.DataFrame, dict[str, Any]]:
        """Scan historical RisingEvents in [start_date .. end_date] with exact T+1 remaining fish-body labels.

        Strictly loads bars <= end_date (trailing horizon bars near end_date are censored as y=-1, zero look-ahead).
        """
        bars_df = self._load_bars_with_obs_returns(start_date, end_date)
        if bars_df.empty:
            return pd.DataFrame(), {"n_rising_rows": 0}

        # Compute path-aware remaining fish-body labels strictly within <= end_date
        t_cfg = TrackLabelConfig(
            track=mode_cfg.track,
            horizon_days=mode_cfg.horizon_days,
            target_gain=mode_cfg.target_gain,
            stop_loss=mode_cfg.stop_loss,
            cooldown_days=mode_cfg.cooldown_days,
            round_trip_cost=mode_cfg.round_trip_cost,
        )
        labels_df = compute_panel_track_labels(bars_df, [t_cfg])
        for c in ["ret_5d", "ret_10d", "pct_chg", "is_one_word_limit_up", "is_limit_down_close"]:
            labels_df[c] = bars_df[c].to_numpy()
        labels_df = labels_df.loc[labels_df["date"] >= start_date].copy()
        del bars_df

        fac_files = self._factor_files_for_range(start_date, end_date)
        con = duckdb.connect(":memory:")
        fac_df = con.execute(
            f"""
            SELECT * FROM read_parquet({fac_files})
            WHERE CAST(date AS DATE) >= DATE '{start_date}'
              AND CAST(date AS DATE) <= DATE '{end_date}'
            """
        ).df()
        con.close()
        fac_df["date"] = pd.to_datetime(fac_df["date"]).dt.strftime("%Y-%m-%d")

        panel = fac_df.merge(labels_df, on=["code", "date"], how="inner")
        del fac_df, labels_df

        mask = filter_rising_mask(panel, mode_cfg)
        y_col = f"y_{mode_cfg.track}"
        out_col = f"outcome_{mode_cfg.track}"
        ret_col = f"net_ret_{mode_cfg.track}"

        n_observed_all = int(mask.sum())
        valid_mask = mask & (panel[y_col].to_numpy(dtype=np.int8) >= 0)
        rising_df = panel.loc[valid_mask].copy()
        del panel

        macro_df, mkt_df, sec_df = self._load_context_tables(start_date, end_date)
        rising_df = rising_df.merge(macro_df, on="date", how="left").merge(mkt_df, on="date", how="left").merge(sec_df, on="code", how="left")
        rising_df["year"] = rising_df["date"].str.slice(0, 4).astype(np.int32)
        rising_df = rising_df.sort_values(["code", "date"], kind="mergesort").reset_index(drop=True)
        rising_df["stock_id"] = pd.factorize(rising_df["code"])[0].astype(np.int32)
        # Note: assign exact global trading-day index so cooldown reflects real trading days even across gaps!
        uniq_dates = sorted(rising_df["date"].unique().tolist())
        date_to_ord = {d: i for i, d in enumerate(uniq_dates)}
        rising_df["stock_seq"] = rising_df["date"].map(date_to_ord).astype(np.int32)

        for c in rising_df.select_dtypes(include=["float64"]).columns:
            rising_df[c] = rising_df[c].astype(np.float32)

        y_arr = rising_df[y_col].to_numpy(dtype=np.int8)
        out_arr = rising_df[out_col].to_numpy(dtype=np.int8)
        ret_arr = rising_df[ret_col].to_numpy(dtype=np.float64)

        audit = {
            "observer_mode": mode_cfg.mode_id,
            "track": mode_cfg.track,
            "window": f"{start_date} .. {end_date}",
            "n_observed_before_censor": n_observed_all,
            "n_valid_rising_rows": int(len(rising_df)),
            "n_censored_or_unbuyable": int(n_observed_all - len(rising_df)),
            "unique_stocks": int(rising_df["code"].nunique()) if not rising_df.empty else 0,
            "trading_days_with_obs": int(len(uniq_dates)),
            "median_rising_per_day": int(rising_df.groupby("date").size().median()) if not rising_df.empty else 0,
            "base_rate": round(float(np.mean(y_arr == 1)), 4) if len(y_arr) else 0.0,
            "sl_rate": round(float(np.mean(out_arr == 0)), 4) if len(out_arr) else 0.0,
            "sideways_rate": round(float(np.mean(out_arr == 2)), 4) if len(out_arr) else 0.0,
            "mean_net_ret": round(float(np.nanmean(ret_arr)), 4) if len(ret_arr) else 0.0,
        }
        return rising_df, audit
