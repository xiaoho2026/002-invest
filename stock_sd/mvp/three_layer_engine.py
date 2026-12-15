"""Unified 3-Layer Scoring & Portfolio Engine (v1.0 — B7 Default, M2D Archival Optional).

Architecture locked after 7-year development (2016-2022) + 4-year blind exam (2023-2026):
  TotalScore(i, t) = S_macro(t) [0..30] + S_meso(ind_i, t) [0..22] + S_micro(i, t) [0..48]  (0..100)

  - Layer 1: S_macro(t) [0..30] — Mid/Long-term Trend (15) + Market Funding Abundance (10) + Macro Liquidity (5).
      Serves simultaneously as:
        (a) Pre-selection gate modulator (WIDE_BULL >= 20 | STANDARD_ROTATION 11..20 | BEAR_STRONG_SECTOR < 11)
        (b) Base score of every stock's unified 0..100 recommendation score
        (c) Target slot controller (0..5 slots x 20% NAV, passive trim, combined with real-loss brake)
  - Layer 2: S_meso(ind, t) [0..22] — Industry Prosperity (ind_profit_yoy_med, 15) + Industry Breadth (ind_above_ma20_pct, 7).
  - Layer 3: S_micro(i, t) [0..48] — 70/30 Offensive Spear (27: pos_250d 12, profit_yoy_pit 10, pb_pct_3y 5)
      + Supply-Demand Shield (21: turn_level_5d 6, ivol_20d 5, turn_cv_20d 3.5, vol_price_corr_20d 3.5, stock_vs_ind_5d 3).

Execution & Ranking Discipline:
  - Default incumbent bonus: `B7_FIXED_5` (uniform +5.0 pts, emotionless counterweight to human endowment effect).
  - Optional archival alternative: `M2D_PERF_AWARE` (+10 winner >=+5%, +4 neutral, 0 loser <=-3% or 10d stagnant <+3%).
  - Daily unified ranking (Holdings + Bonus vs ReadyBuy >= 68), max 1 stock per SW industry.
  - Hysteresis exit if holding score drops < 56; intraday Black-Swan 4xATR crash stop; strict T+1 open + 0.30% cost.
  - Daily new-buy pacing (e.g., <=40%/day) is intentionally NOT hard-coded here — kept as human execution discipline.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from stock_sd.data.config import DataConfig
from stock_sd.mvp.objects import (
    DecisionCard,
    HoldingPosition,
    HoldingReview,
    PoolAuditRecord,
    PortfolioState,
    ReadyBuyItem,
    WatchlistItem,
)
from stock_sd.mvp.observer import RiseObserverOp
from stock_sd.mvp.pool_history import PoolHistoryStore
from stock_sd.mvp.trajectory_op import TrajectoryLawOp

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ThreeLayerConfig:
    """Frozen parameters for the Unified 3-Layer Scoring & B7 Ranking Engine."""

    # Core bonus & rotation mode
    bonus_mode: str = "B7_FIXED_5"  # "B7_FIXED_5" (default) | "M2D_PERF_AWARE" (optional archival)
    b7_fixed_bonus: float = 5.0

    # Unified 0..100 score thresholds
    buy_floor: float = 68.0
    hold_floor: float = 56.0

    # Portfolio capacity & diversification
    initial_capital: float = 100_000.0
    max_slots: int = 5
    slot_weight: float = 0.20
    max_per_industry: int = 1
    ready_buy_target_min: int = 4
    ready_buy_target_max: int = 7
    watch_pool_max: int = 20

    # Anti-manipulation hard pre-filter (locked)
    min_circ_mcap_yi: float = 20.0
    min_amt_ma10_yi: float = 1.0
    min_turn_5d: float = 0.8
    max_turn_5d: float = 14.0
    max_one_word_20d: int = 1

    # Entry safety guardrails applied strictly in passes_gate (preserves cross-section rank denominator)
    max_turn_1d: float = 18.0
    max_ret_20d: float = 0.50
    min_close_price: float = 2.0

    # Execution guardrails & friction
    one_side_cost: float = 0.0015  # 0.30% round-trip
    max_open_gap_main: float = 0.05
    max_open_gap_growth: float = 0.07
    min_open_gap: float = -0.035

    # Real-loss brake (passive sizing protection)
    enable_loss_brake: bool = True
    real_loss_threshold: float = -0.03
    real_win_threshold: float = 0.02
    loss_brake_streak: int = 2
    loss_brake_recover_days: int = 10


@dataclass(frozen=True)
class MacroBaseEvaluation:
    """Layer 1 daily evaluation: 0..30 Macro & Market Funding Base Score."""

    trade_date: str
    s_macro: float  # 0..30 total
    trend_pts: float  # 0..15
    funding_pts: float  # 0..10
    macro_liq_pts: float  # 0..5
    env_slots: int  # 0..5 raw slot cap from S_macro
    target_slots: int  # 0..5 after real-loss brake
    target_exposure_pct: float  # 0.0 .. 1.0
    gate_mode: str  # "WIDE_BULL" | "STANDARD_ROTATION" | "BEAR_STRONG_SECTOR"
    env_label: str  # "OFFENSIVE_HIGH" | "ROTATION_NORMAL" | "CAUTIOUS_LIGHT" | "DEFENSIVE_CASH"
    regime_state: str
    reasons: list[str] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _fv(dct: dict[str, Any], key: str, default: float = np.nan) -> float:
    v = dct.get(key, default)
    if v is None:
        return default
    try:
        fv = float(v)
        return fv if np.isfinite(fv) else default
    except (TypeError, ValueError):
        return default


def _lin(val: float, lo: float, hi: float, max_pts: float) -> float:
    if not np.isfinite(val):
        return max_pts * 0.5
    return float(np.clip((val - lo) / max(hi - lo, 1e-9), 0.0, 1.0) * max_pts)


def _pct_rank(s: pd.Series, ascending: bool = True) -> np.ndarray:
    return pd.to_numeric(s, errors="coerce").rank(pct=True, ascending=ascending).fillna(0.5).to_numpy(dtype=np.float64)


def _shift_cal_days(date_str: str, days: int) -> str:
    return (datetime.strptime(date_str, "%Y-%m-%d") + timedelta(days=days)).strftime("%Y-%m-%d")


class ThreeLayerScoringOp:
    """Stateless, strictly causal 3-Layer scoring & B7/M2D ranking operator."""

    @staticmethod
    def compute_incumbent_bonus(
        bonus_mode: str,
        hold_days: int,
        cur_ret: float,
        cfg: ThreeLayerConfig | None = None,
    ) -> float:
        """Compute incumbent holding protection bonus.

        - `B7_FIXED_5` (default): uniform +5.0 pts regardless of PnL/hold_days (anti-endowment counterweight).
        - `M2D_PERF_AWARE` (optional archival): +10 winner (>=+5%), 0 loser (<=-3%) or 10d stagnant (<+3%), +4 neutral.
        """
        c = cfg or ThreeLayerConfig()
        mode = str(bonus_mode or c.bonus_mode).upper()
        if mode in ("B7", "B7_FIXED_5", "FIXED_5"):
            return float(c.b7_fixed_bonus)
        if mode in ("M2D", "M2D_PERF_AWARE", "PERF_AWARE"):
            if cur_ret >= 0.05:
                return 10.0
            if cur_ret <= -0.03 or (hold_days >= 10 and cur_ret < 0.03):
                return 0.0
            return 4.0
        raise ValueError(f"Unsupported bonus_mode: {bonus_mode}")

    @staticmethod
    def evaluate_macro_base(
        trade_date: str,
        *,
        zz500_close: float | None,
        zz500_ma20: float | None,
        zz500_ma60: float | None,
        hs300_close: float | None,
        hs300_ma60: float | None,
        mkt_row: dict[str, Any] | None,
        macro_row: dict[str, Any] | None,
        brake_slots: int = 5,
        cfg: ThreeLayerConfig | None = None,
    ) -> MacroBaseEvaluation:
        """Compute Layer 1 S_macro (0..30), gate mode, and target slot cap strictly causally."""
        c = cfg or ThreeLayerConfig()
        mr = mkt_row or {}
        mac = macro_row or {}
        reasons: list[str] = []

        # 1a. Mid/Long-term Market Trend (0..15)
        trend_pts = 0.0
        if zz500_close is not None and zz500_ma60 is not None and np.isfinite(zz500_close) and np.isfinite(zz500_ma60):
            if zz500_close > zz500_ma60:
                trend_pts += 5.0
                reasons.append("中证500>MA60(+5)")
        if hs300_close is not None and hs300_ma60 is not None and np.isfinite(hs300_close) and np.isfinite(hs300_ma60):
            if hs300_close > hs300_ma60:
                trend_pts += 4.0
                reasons.append("沪深300>MA60(+4)")
        if zz500_close is not None and zz500_ma20 is not None and np.isfinite(zz500_close) and np.isfinite(zz500_ma20):
            if zz500_close > zz500_ma20:
                trend_pts += 3.0
                reasons.append("中证500>MA20(+3)")
        b10 = _fv(mr, "breadth_ma10", _fv(mr, "mkt_above_ma20_pct", 0.45))
        b_pts = _lin(b10, 0.25, 0.65, 3.0)
        trend_pts += b_pts

        # 1b. Market Funding Abundance (0..10)
        v10 = _fv(mr, "vol60_ma10", _fv(mr, "mkt_vol_ratio_60", 1.0))
        a5 = _fv(mr, "amt520_ma5", _fv(mr, "mkt_amt_ratio_5_20", 1.0))
        funding_pts = _lin(v10, 0.78, 1.22, 6.0) + _lin(a5, 0.85, 1.15, 4.0)
        reasons.append(f"场内资金{funding_pts:.1f}/10(量比10/60={v10:.2f})")

        # 1c. Macro Liquidity Background (0..5, smooth non-veto)
        cb = _fv(mac, "credit_bond_mom_60d", 0.008)
        m1m2 = _fv(mac, "m1_m2_chg_3m", 0.0)
        us2y_chg = _fv(mac, "us2y_chg_60d", 0.0)
        fx20 = _fv(mac, "usd_cny_chg_20d", 0.0)
        mac_sc = 0
        if np.isfinite(cb):
            mac_sc += 1 if cb >= 0.008 else (-1 if cb <= 0.0 else 0)
        if np.isfinite(m1m2):
            mac_sc += 1 if m1m2 >= 0.5 else (-1 if m1m2 <= -1.5 else 0)
        if np.isfinite(us2y_chg):
            mac_sc += -1 if us2y_chg >= 0.50 else (1 if us2y_chg <= -0.20 else 0)
        if np.isfinite(fx20):
            mac_sc += -1 if fx20 >= 0.015 else (1 if fx20 <= -0.010 else 0)
        macro_liq_pts = float(np.clip((mac_sc + 2.0) / 4.0, 0.0, 1.0) * 5.0)
        reasons.append(f"宏观流动性{macro_liq_pts:.1f}/5")

        s_macro = round(float(trend_pts + funding_pts + macro_liq_pts), 2)

        if s_macro >= 21.0:
            env_slots = c.max_slots
            env_label = "OFFENSIVE_HIGH"
        elif s_macro >= 15.5:
            env_slots = min(c.max_slots, 4)
            env_label = "ROTATION_NORMAL"
        elif s_macro >= 11.0:
            env_slots = min(c.max_slots, 3)
            env_label = "ROTATION_NORMAL"
        elif s_macro >= 7.0:
            env_slots = min(c.max_slots, 2)
            env_label = "CAUTIOUS_LIGHT"
        elif s_macro >= 4.0:
            env_slots = min(c.max_slots, 1)
            env_label = "CAUTIOUS_LIGHT"
        else:
            env_slots = 0
            env_label = "DEFENSIVE_CASH"

        if s_macro >= 20.0:
            gate_mode = "WIDE_BULL"
        elif s_macro >= 11.0:
            gate_mode = "STANDARD_ROTATION"
        else:
            gate_mode = "BEAR_STRONG_SECTOR"

        eff_slots = max(0, min(env_slots, brake_slots)) if c.enable_loss_brake else env_slots
        if eff_slots < env_slots:
            reasons.append(f"连亏刹车限槽({env_slots}→{eff_slots}槽)")

        regime_state = str(mr.get("regime_state") or ("OFFENSIVE" if s_macro >= 20.0 else ("ROTATION" if s_macro >= 11.0 else "DEFENSIVE")))
        return MacroBaseEvaluation(
            trade_date=trade_date,
            s_macro=s_macro,
            trend_pts=round(float(trend_pts), 2),
            funding_pts=round(float(funding_pts), 2),
            macro_liq_pts=round(float(macro_liq_pts), 2),
            env_slots=int(env_slots),
            target_slots=int(eff_slots),
            target_exposure_pct=round(float(eff_slots * c.slot_weight), 2),
            gate_mode=gate_mode,
            env_label=env_label,
            regime_state=regime_state,
            reasons=reasons,
            metrics={
                "s_macro": s_macro,
                "trend_pts": round(float(trend_pts), 2),
                "funding_pts": round(float(funding_pts), 2),
                "macro_liq_pts": round(float(macro_liq_pts), 2),
                "breadth_ma10": round(float(b10), 4) if np.isfinite(b10) else None,
                "vol60_ma10": round(float(v10), 3) if np.isfinite(v10) else None,
                "amt520_ma5": round(float(a5), 3) if np.isfinite(a5) else None,
                "credit_bond_mom_60d": round(float(cb), 4) if np.isfinite(cb) else None,
                "us2y_chg_60d": round(float(us2y_chg), 3) if np.isfinite(us2y_chg) else None,
                "usd_cny_chg_20d": round(float(fx20), 4) if np.isfinite(fx20) else None,
            },
        )

    @staticmethod
    def score_cross_section(
        panel_df: pd.DataFrame,
        macro_eval: MacroBaseEvaluation,
        cfg: ThreeLayerConfig | None = None,
    ) -> pd.DataFrame:
        """Apply locked anti-manipulation hard pre-filter, compute 3-Layer scores, and apply macro-modulated gate.

        Returns a DataFrame of pre-filtered stocks containing:
          `s_macro`, `s_meso`, `s_micro`, `s_spear`, `s_shield`, `total_score`, `passes_gate`
        """
        c = cfg or ThreeLayerConfig()
        if panel_df.empty:
            return pd.DataFrame()

        hard_mask = (
            panel_df["is_tradable_universe"].fillna(False).to_numpy(dtype=bool)
            & (~panel_df["fin_risk_flag"].fillna(True).to_numpy(dtype=bool))
            & (panel_df["circ_mcap_log"].fillna(0.0).to_numpy(dtype=np.float64) >= float(np.log10(c.min_circ_mcap_yi)))
            & (panel_df["amt_ma10"].fillna(0.0).to_numpy(dtype=np.float64) >= c.min_amt_ma10_yi * 1e8)
            & (panel_df["turn_level_5d"].fillna(0.0).to_numpy(dtype=np.float64) >= c.min_turn_5d)
            & (panel_df["turn_level_5d"].fillna(99.0).to_numpy(dtype=np.float64) <= c.max_turn_5d)
            & (panel_df["one_word_cnt_20d"].fillna(99.0).to_numpy(dtype=np.float64) <= float(c.max_one_word_20d))
        )
        ref = panel_df.loc[hard_mask].copy().reset_index(drop=True)
        if ref.empty:
            return ref

        # Layer 2: S_meso (0..22)
        s_meso = (
            15.0 * _pct_rank(ref["ind_profit_yoy_med"], True)
            + 7.0 * _pct_rank(ref["ind_above_ma20_pct"], True)
        )

        # Layer 3: S_micro (0..48) = Spear(27) + Shield(21)
        r_turn_p = _pct_rank(ref["turn_level_5d"], True)
        r_ivol_p = _pct_rank(ref["ivol_20d"], True)
        s_spear = (
            12.0 * _pct_rank(ref["pos_250d"], True)
            + 10.0 * _pct_rank(ref["profit_yoy_pit"], True)
            + 5.0 * _pct_rank(ref["pb_pct_3y"], True)
        )
        s_shield = (
            6.0 * (1.0 - r_turn_p)
            + 5.0 * (1.0 - r_ivol_p)
            + 3.5 * _pct_rank(ref["turn_cv_20d"], False)
            + 3.5 * _pct_rank(ref["vol_price_corr_20d"], False)
            + 3.0 * _pct_rank(ref["stock_vs_ind_5d"], False)
        )
        s_micro = s_spear + s_shield
        s_macro_val = float(macro_eval.s_macro)
        total_score = s_macro_val + s_meso + s_micro

        ret5 = pd.to_numeric(ref["ret_5d"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        above_ma20 = ref["above_ma20"].fillna(False).to_numpy(dtype=bool)
        ma20_up = ref["ma20_rising"].fillna(False).to_numpy(dtype=bool)
        pos250_raw = pd.to_numeric(ref["pos_250d"], errors="coerce").fillna(0.5).to_numpy(dtype=np.float64)
        ma_struct = pd.to_numeric(ref["ma_struct_20_60"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)

        base_trend = (above_ma20 & (ma20_up | (ret5 >= 0.0))) | ((pos250_raw >= 0.60) & (ma_struct >= -0.02))
        if s_macro_val >= 20.0:
            passes_gate = base_trend & (r_turn_p <= 0.85) & (r_ivol_p <= 0.85) & (ret5 <= 0.20) & (ret5 >= -0.08)
        elif s_macro_val >= 11.0:
            passes_gate = base_trend & (r_turn_p <= 0.80) & (r_ivol_p <= 0.80) & (ret5 <= 0.15) & (ret5 >= -0.08)
        else:
            passes_gate = (
                base_trend
                & (s_meso >= 14.0)
                & (r_turn_p <= 0.72)
                & (r_ivol_p <= 0.72)
                & (ret5 <= 0.12)
                & (ret5 >= -0.06)
            )

        # Entry safety guardrails strictly in passes_gate (zero perturbation to cross-section percentile rank N)
        if "turn" in ref.columns:
            turn_1d = pd.to_numeric(ref["turn"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
            passes_gate &= turn_1d <= c.max_turn_1d
        if "ret_20d" in ref.columns:
            ret20 = pd.to_numeric(ref["ret_20d"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
            passes_gate &= ret20 <= c.max_ret_20d
        if "close" in ref.columns:
            close_px = pd.to_numeric(ref["close"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
            passes_gate &= close_px >= c.min_close_price
        if "is_suspended" in ref.columns:
            passes_gate &= ~ref["is_suspended"].fillna(False).to_numpy(dtype=bool)
        if "is_limit_down_close" in ref.columns:
            passes_gate &= ~ref["is_limit_down_close"].fillna(False).to_numpy(dtype=bool)
        if "is_failed_limit_up" in ref.columns:
            passes_gate &= ~ref["is_failed_limit_up"].fillna(False).to_numpy(dtype=bool)

        ref["s_macro"] = round(s_macro_val, 2)
        ref["s_meso"] = np.round(s_meso, 2)
        ref["s_micro"] = np.round(s_micro, 2)
        ref["s_spear"] = np.round(s_spear, 2)
        ref["s_shield"] = np.round(s_shield, 2)
        ref["total_score"] = np.round(total_score, 2)
        ref["passes_gate"] = passes_gate
        return ref

    @staticmethod
    def build_daily_decision(
        trade_date: str,
        scored_df: pd.DataFrame,
        macro_eval: MacroBaseEvaluation,
        holdings: list[HoldingPosition],
        cur_close_ret: dict[str, float],
        pending_exits: dict[str, str],
        name_map: dict[str, str],
        cfg: ThreeLayerConfig | None = None,
    ) -> dict[str, Any]:
        """Produce unified daily ranking, ReadyBuyPool (4-7), WatchPool (<=20), HoldingReviews, and next-open orders."""
        c = cfg or ThreeLayerConfig()
        held_codes = {h.code for h in holdings}
        ev_map: dict[str, dict[str, Any]] = {}
        if not scored_df.empty:
            for _, row in scored_df.iterrows():
                cd = str(row["code"])
                ev_map[cd] = {
                    "score": float(row["total_score"]),
                    "s_macro": float(row["s_macro"]),
                    "s_meso": float(row["s_meso"]),
                    "s_micro": float(row["s_micro"]),
                    "s_spear": float(row["s_spear"]),
                    "s_shield": float(row["s_shield"]),
                    "ind": str(row.get("industry_name") or "UNKNOWN"),
                    "board": str(row.get("board") or "MAIN"),
                    "close": float(row.get("close", 0.0)),
                    "low": float(row.get("low", 0.0)),
                    "adj": float(row.get("cum_adj_factor", 1.0)),
                    "passes_gate": bool(row.get("passes_gate", False)),
                }

        # 1. Floor exits (< hold_floor = 56)
        floor_exit_codes: dict[str, str] = {}
        for h in holdings:
            if h.entry_date < trade_date and h.code not in pending_exits:
                sc = ev_map.get(h.code, {}).get("score", 0.0)
                if sc < c.hold_floor:
                    floor_exit_codes[h.code] = "SCORE_FLOOR_EXIT"

        # 2. Gather industry-dispersed gated candidates (max 1 per SW industry)
        gated_rows: list[dict[str, Any]] = []
        if not scored_df.empty:
            sub = scored_df.loc[scored_df["passes_gate"]].sort_values("total_score", ascending=False)
            for _, row in sub.iterrows():
                cd = str(row["code"])
                if cd in held_codes:
                    continue
                gated_rows.append(
                    {
                        "code": cd,
                        "code_name": name_map.get(cd, cd),
                        "board": str(row.get("board") or "MAIN"),
                        "ind": str(row.get("industry_name") or "UNKNOWN"),
                        "score": float(row["total_score"]),
                        "s_macro": float(row["s_macro"]),
                        "s_meso": float(row["s_meso"]),
                        "s_micro": float(row["s_micro"]),
                        "s_spear": float(row["s_spear"]),
                        "s_shield": float(row["s_shield"]),
                        "trigger_close_adj": float(row["close"]) * float(row["cum_adj_factor"]),
                        "trigger_low_adj": float(row["low"]) * float(row["cum_adj_factor"]),
                        "trigger_low_raw": float(row["low"]),
                    }
                )

        # Actionable candidates (>= buy_floor = 68, max 1 per industry)
        buy_eligible: list[dict[str, Any]] = []
        ind_seen_buy: dict[str, int] = {}
        for r in gated_rows:
            if r["score"] < c.buy_floor:
                continue
            if c.max_per_industry > 0 and ind_seen_buy.get(r["ind"], 0) >= c.max_per_industry:
                continue
            buy_eligible.append(r)
            ind_seen_buy[r["ind"]] = ind_seen_buy.get(r["ind"], 0) + 1
            if len(buy_eligible) >= c.ready_buy_target_max:
                break

        # Display ReadyBuyPool (4-7 industry-dispersed benchmark picks even on bear days, clearly tagged BUY_PASS vs BELOW_FLOOR)
        display_ready_raw: list[dict[str, Any]] = list(buy_eligible)
        seen_disp_codes = {r["code"] for r in display_ready_raw}
        ind_seen_disp = dict(ind_seen_buy)
        if len(display_ready_raw) < c.ready_buy_target_min:
            for r in gated_rows:
                if r["code"] in seen_disp_codes:
                    continue
                if c.max_per_industry > 0 and ind_seen_disp.get(r["ind"], 0) >= c.max_per_industry:
                    continue
                display_ready_raw.append(r)
                seen_disp_codes.add(r["code"])
                ind_seen_disp[r["ind"]] = ind_seen_disp.get(r["ind"], 0) + 1
                if len(display_ready_raw) >= c.ready_buy_target_min:
                    break

        # WatchPool (next <= 20 backup candidates)
        watch_raw: list[dict[str, Any]] = []
        for r in gated_rows:
            if r["code"] in seen_disp_codes:
                continue
            watch_raw.append(r)
            if len(watch_raw) >= c.watch_pool_max:
                break

        # 3. Unified Ranking (Holdings + Bonus vs Actionable Buy-Eligible Candidates)
        ranked: list[dict[str, Any]] = []
        holding_bonus_map: dict[str, float] = {}
        for h in holdings:
            if h.code in pending_exits or h.code in floor_exit_codes:
                continue
            h_info = ev_map.get(h.code, {})
            h_score = float(h_info.get("score", 45.0))
            h_ind = str(h_info.get("ind") or "UNKNOWN")
            bon = ThreeLayerScoringOp.compute_incumbent_bonus(
                c.bonus_mode,
                h.hold_days,
                float(cur_close_ret.get(h.code, 0.0)),
                cfg=c,
            )
            holding_bonus_map[h.code] = bon
            ranked.append(
                {
                    "code": h.code,
                    "ind": h_ind,
                    "is_h": True,
                    "can_sell": h.entry_date < trade_date,
                    "raw_score": h_score,
                    "bonus": bon,
                    "rank_sc": h_score + bon,
                }
            )
        for cd in buy_eligible:
            ranked.append(
                {
                    "code": cd["code"],
                    "ind": cd["ind"],
                    "is_h": False,
                    "can_sell": False,
                    "raw_score": cd["score"],
                    "bonus": 0.0,
                    "rank_sc": cd["score"],
                    "order": cd,
                }
            )
        ranked.sort(key=lambda x: x["rank_sc"], reverse=True)

        active_h = sum(1 for x in ranked if x["is_h"])
        keep_cut = max(macro_eval.target_slots, active_h)  # Passive Trim!
        kept_codes: set[str] = set()
        kept_ind: dict[str, int] = {}
        kept_orders: list[dict[str, Any]] = []
        for item in ranked:
            if len(kept_codes) >= keep_cut:
                break
            ind = item["ind"]
            if c.max_per_industry > 0 and kept_ind.get(ind, 0) >= c.max_per_industry:
                continue
            kept_codes.add(item["code"])
            kept_ind[ind] = kept_ind.get(ind, 0) + 1
            if not item["is_h"]:
                kept_orders.append(item["order"])

        rotate_out_codes: dict[str, str] = {}
        for item in ranked:
            if item["is_h"] and item["can_sell"] and item["code"] not in kept_codes:
                rotate_out_codes[item["code"]] = "SCORE_ROT"

        seen_b = {o["code"] for o in kept_orders}
        ordered_buys = kept_orders + [cd for cd in buy_eligible if cd["code"] not in seen_b]

        # 4. Build UI/Storage objects: ReadyBuyItem, WatchlistItem, HoldingReview
        strategy_tag = f"THREE_LAYER_{c.bonus_mode}"
        ready_items: list[ReadyBuyItem] = []
        for idx, r in enumerate(display_ready_raw):
            max_g = c.max_open_gap_main if r["board"] == "MAIN" else c.max_open_gap_growth
            passed_buy = r["score"] >= c.buy_floor
            ready_items.append(
                ReadyBuyItem(
                    code=r["code"],
                    code_name=r["code_name"],
                    board=r["board"],
                    industry_name=r["ind"],
                    primary_hypothesis_id=strategy_tag,
                    primary_title="三层统一评分(30宏观+22板块+48个股70/30)",
                    track="unified_3layer",
                    observer_mode=macro_eval.gate_mode.lower(),
                    matched_hypotheses=[strategy_tag],
                    resonance_count=1,
                    trigger_date=trade_date,
                    source="NEW_SIGNAL",
                    trigger_close_adj=round(r["trigger_close_adj"], 4),
                    trigger_low_adj=round(r["trigger_low_adj"], 4),
                    trigger_low_raw=round(r["trigger_low_raw"], 4),
                    score=round(r["score"], 2),
                    confidence_lower=round(r["score"] / 100.0, 3),
                    expected_net_ret=0.0,
                    min_open_gap=c.min_open_gap,
                    max_open_gap=max_g,
                    primary_tier="TIER_A" if passed_buy else "TIER_B",
                    pick_role="PRIMARY" if (passed_buy and idx < 5) else "BACKUP",
                    score_breakdown={
                        "engine": "three_layer_v1",
                        "bonus_mode": c.bonus_mode,
                        "s_macro": r["s_macro"],
                        "s_meso": r["s_meso"],
                        "s_micro": r["s_micro"],
                        "s_spear": r["s_spear"],
                        "s_shield": r["s_shield"],
                        "passes_buy_floor": passed_buy,
                        "buy_floor": c.buy_floor,
                        "stock_ev_score": round(r["s_meso"] + r["s_micro"], 1),
                    },
                )
            )

        watch_items: list[WatchlistItem] = [
            WatchlistItem(
                code=r["code"],
                code_name=r["code_name"],
                board=r["board"],
                industry_name=r["ind"],
                hypothesis_id=strategy_tag,
                primary_title="三层统一评分备选",
                track="unified_3layer",
                observer_mode=macro_eval.gate_mode.lower(),
                matched_hypotheses=[strategy_tag],
                resonance_count=1,
                first_seen_date=trade_date,
                last_seen_date=trade_date,
                trigger_close_adj=round(r["trigger_close_adj"], 4),
                trigger_low_adj=round(r["trigger_low_adj"], 4),
                trigger_low_raw=round(r["trigger_low_raw"], 4),
                score=round(r["score"], 2),
                confidence_lower=round(r["score"] / 100.0, 3),
                expected_net_ret=0.0,
                days_watched=1,
                primary_tier="TIER_B",
                score_breakdown={
                    "s_macro": r["s_macro"],
                    "s_meso": r["s_meso"],
                    "s_micro": r["s_micro"],
                },
            )
            for r in watch_raw
        ]

        top_ready = buy_eligible[0] if buy_eligible else (display_ready_raw[0] if display_ready_raw else None)
        top_code = top_ready["code"] if top_ready else ""
        top_name = top_ready["code_name"] if top_ready else ""
        top_score = float(top_ready["score"]) if top_ready else 0.0

        reviews: list[HoldingReview] = []
        for h in holdings:
            h_info = ev_map.get(h.code, {})
            h_score = float(h_info.get("score", 0.0))
            bon = holding_bonus_map.get(h.code, c.b7_fixed_bonus)
            rank_sc = h_score + bon
            cr = float(cur_close_ret.get(h.code, 0.0))
            pk_r = (h.peak_price_adj / h.entry_price_adj - 1.0) if h.entry_price_adj > 0 else 0.0
            gap = top_score - rank_sc if top_ready else 0.0
            bd_str = (
                f"宏{h_info.get('s_macro', macro_eval.s_macro):.0f}+板{h_info.get('s_meso', 0.0):.0f}+股{h_info.get('s_micro', 0.0):.0f}={h_score:.1f}(加分+{bon:.0f}→{rank_sc:.1f})"
                if h_info
                else f"未过硬过滤/总分={h_score:.1f}"
            )
            if h.code in pending_exits or h.code in floor_exit_codes:
                reason_code = pending_exits.get(h.code) or floor_exit_codes.get(h.code, "HARD_EXIT")
                reason_cn = {
                    "SCORE_FLOOR_EXIT": "跌破56分清退",
                    "HARD_STOP_INTRADAY": "触发黑天鹅熔断",
                    "SCORE_ROT": "评分换强",
                }.get(reason_code, "清仓退出")
                st = "HARD_EXIT"
                reason = f"{reason_cn}：{bd_str}"
                action = "次日09:25清仓退出"
            elif h.code in rotate_out_codes:
                st = "SUGGEST_SWITCH"
                reason = f"排名落后待买: {bd_str} < {top_code}({top_score:.1f})"
                action = f"建议次日换入 {top_code} {top_name}"
            elif h_score < c.hold_floor + 4.0:
                st = "WARN_WEAK"
                reason = f"接近留存底线: {bd_str}"
                action = "重点观察，跌破56分即清退"
            else:
                st = "HOLD_STRONG"
                reason = f"排名前列继续持有: {bd_str}"
                action = "继续持有"

            reviews.append(
                HoldingReview(
                    trade_date=trade_date,
                    code=h.code,
                    code_name=h.code_name,
                    hypothesis_id=h.hypothesis_id,
                    hold_days=h.hold_days,
                    cur_ret=round(cr, 4),
                    peak_ret=round(pk_r, 4),
                    holding_score=round(h_score, 2),
                    top_ready_code=top_code,
                    top_ready_name=top_name,
                    top_ready_score=round(top_score, 2),
                    score_gap=round(gap, 2),
                    status=st,
                    reason=reason,
                    suggested_action=action,
                )
            )

        return {
            "ready_items": ready_items,
            "watch_items": watch_items,
            "reviews": reviews,
            "floor_exit_codes": floor_exit_codes,
            "rotate_out_codes": rotate_out_codes,
            "ordered_buys": ordered_buys,
            "buy_eligible_count": len(buy_eligible),
        }


class ThreeLayerPortfolioEngine:
    """Production walk-forward & daily post-close runner for Unified 3-Layer + B7/M2D."""

    def __init__(
        self,
        data_cfg: DataConfig,
        cfg: ThreeLayerConfig | None = None,
    ) -> None:
        self.data_cfg = data_cfg
        self.cfg = cfg or ThreeLayerConfig()
        self.data_root = data_cfg.storage.data_root
        self.observer = RiseObserverOp(data_cfg)
        self.repo_root = Path(__file__).resolve().parents[2]

    def _load_name_map(self) -> dict[str, str]:
        sec_path = self.data_root / "meta" / "securities_master.parquet"
        if not sec_path.exists():
            return {}
        df = pd.read_parquet(sec_path, columns=["code", "code_name"])
        return {str(c): str(n) for c, n in zip(df["code"].to_numpy(), df["code_name"].fillna("").to_numpy())}

    def _load_macro_context_maps(
        self,
        start_date: str,
        end_date: str,
    ) -> tuple[
        pd.Series,
        pd.Series,
        pd.Series,
        pd.Series,
        pd.Series,
        dict[str, dict[str, Any]],
        dict[str, dict[str, Any]],
    ]:
        warm_start = _shift_cal_days(start_date, -210)
        idx_path = self.data_root / "indices" / "indices_daily.parquet"
        con = duckdb.connect(":memory:")
        idx_df = con.execute(
            f"SELECT code, CAST(date AS DATE) AS date, close FROM read_parquet('{idx_path}') "
            f"WHERE code IN ('sh.000300', 'sh.000905') AND CAST(date AS DATE) >= DATE '{warm_start}' "
            f"AND CAST(date AS DATE) <= DATE '{end_date}' ORDER BY code, date"
        ).df()
        con.close()
        idx_df["date"] = pd.to_datetime(idx_df["date"]).dt.strftime("%Y-%m-%d")
        idx_piv = idx_df.pivot(index="date", columns="code", values="close").sort_index()
        hs_s = idx_piv["sh.000300"] if "sh.000300" in idx_piv.columns else pd.Series(dtype=float)
        zz_s = idx_piv["sh.000905"] if "sh.000905" in idx_piv.columns else pd.Series(dtype=float)
        hs_ma60 = hs_s.rolling(60, min_periods=20).mean()
        zz_ma20 = zz_s.rolling(20, min_periods=10).mean()
        zz_ma60 = zz_s.rolling(60, min_periods=20).mean()

        macro_df, mkt_df, _ = self.observer._load_context_tables(warm_start, end_date)
        macro_df = macro_df.sort_values("date").reset_index(drop=True)
        if not macro_df.empty and "us2y_yield" in macro_df.columns:
            macro_df["us2y_chg_60d"] = macro_df["us2y_yield"] - macro_df["us2y_yield"].shift(60)
        macro_map = {str(r["date"]): r.to_dict() for _, r in macro_df.iterrows()}

        mkt_df = mkt_df.sort_values("date").reset_index(drop=True)
        if not mkt_df.empty:
            if "mkt_above_ma20_pct" in mkt_df.columns:
                mkt_df["breadth_ma10"] = mkt_df["mkt_above_ma20_pct"].rolling(10, min_periods=3).mean()
            if "mkt_vol_ratio_60" in mkt_df.columns:
                mkt_df["vol60_ma10"] = mkt_df["mkt_vol_ratio_60"].rolling(10, min_periods=3).mean()
            if "mkt_amt_ratio_5_20" in mkt_df.columns:
                mkt_df["amt520_ma5"] = mkt_df["mkt_amt_ratio_5_20"].rolling(5, min_periods=2).mean()
        mkt_map = {str(r["date"]): r.to_dict() for _, r in mkt_df.iterrows()}

        return hs_s, hs_ma60, zz_s, zz_ma20, zz_ma60, mkt_map, macro_map

    def run_daily_cockpit(
        self,
        trade_date: str | None = None,
        persist_state: bool = True,
    ) -> dict[str, Any]:
        """Post-close (15:10) daily scan for Unified 3-Layer + B7/M2D, updating Pool 1-3 & PoolHistoryStore."""
        mvp_dir = self.data_root / "mvp"
        p_path = mvp_dir / "portfolio_state.json"
        hist_path = mvp_dir / "pool_history_ledger.parquet"

        if trade_date is None:
            fac_files = sorted((self.data_root / "factors").glob("factors_*.parquet"))
            if not fac_files:
                raise RuntimeError("No factors_*.parquet found; run build-factors first.")
            con = duckdb.connect(":memory:")
            trade_date = str(con.execute(f"SELECT MAX(CAST(date AS DATE)) FROM read_parquet('{fac_files[-1]}')").fetchone()[0])[:10]
            con.close()

        state = (
            PortfolioState.from_dict(json.loads(p_path.read_text(encoding="utf-8")))
            if p_path.exists()
            else PortfolioState(as_of_date=trade_date, max_slots=self.cfg.max_slots, cash=self.cfg.initial_capital, nav=self.cfg.initial_capital)
        )
        pool_history = PoolHistoryStore(hist_path)
        pool_history.load()
        name_map = self._load_name_map()

        hs_s, hs_ma60, zz_s, zz_ma20, zz_ma60, mkt_map, macro_map = self._load_macro_context_maps(trade_date, trade_date)
        macro_eval = ThreeLayerScoringOp.evaluate_macro_base(
            trade_date,
            zz500_close=float(zz_s.loc[trade_date]) if (trade_date in zz_s.index and pd.notna(zz_s.loc[trade_date])) else None,
            zz500_ma20=float(zz_ma20.loc[trade_date]) if (trade_date in zz_ma20.index and pd.notna(zz_ma20.loc[trade_date])) else None,
            zz500_ma60=float(zz_ma60.loc[trade_date]) if (trade_date in zz_ma60.index and pd.notna(zz_ma60.loc[trade_date])) else None,
            hs300_close=float(hs_s.loc[trade_date]) if (trade_date in hs_s.index and pd.notna(hs_s.loc[trade_date])) else None,
            hs300_ma60=float(hs_ma60.loc[trade_date]) if (trade_date in hs_ma60.index and pd.notna(hs_ma60.loc[trade_date])) else None,
            mkt_row=mkt_map.get(trade_date),
            macro_row=macro_map.get(trade_date),
            brake_slots=self.cfg.max_slots,
            cfg=self.cfg,
        )

        # Load single-day bars & factors
        bars_all = self.observer._load_bars_with_obs_returns(trade_date, trade_date)
        bars_day = bars_all.loc[bars_all["date"] == trade_date].copy()
        fac_files = self.observer._factor_files_for_range(trade_date, trade_date)
        con = duckdb.connect(":memory:")
        fac_day = con.execute(
            f"SELECT * FROM read_parquet({fac_files}) WHERE CAST(date AS DATE) = DATE '{trade_date}'"
        ).df()
        con.close()
        fac_day["date"] = pd.to_datetime(fac_day["date"]).dt.strftime("%Y-%m-%d")

        bar_merge_cols = [
            col
            for col in (
                "code",
                "date",
                "open",
                "high",
                "low",
                "close",
                "turn",
                "cum_adj_factor",
                "ret_5d",
                "is_suspended",
                "is_limit_down_close",
                "is_failed_limit_up",
            )
            if col in bars_day.columns
        ]
        panel = fac_day.merge(
            bars_day[bar_merge_cols],
            on=["code", "date"],
            how="inner",
        )
        scored = ThreeLayerScoringOp.score_cross_section(panel, macro_eval, cfg=self.cfg)

        # Mark-to-market existing holdings & update PoolHistoryStore
        adj_bars: dict[str, tuple[float, float, float, float, bool, bool, bool, bool, bool]] = {}
        for _, br in bars_day.iterrows():
            af = float(br["cum_adj_factor"])
            adj_bars[str(br["code"])] = (
                float(br["open"]) * af,
                float(br["high"]) * af,
                float(br["low"]) * af,
                float(br["close"]) * af,
                bool(br.get("is_suspended", False)),
                bool(br.get("is_open_limit_up", False)),
                bool(br.get("is_one_word_limit_up", False)),
                bool(br.get("is_open_limit_down", False)),
                bool(br.get("is_one_word_limit_down", False)),
            )

        pool_history.advance_verification(trade_date, adj_bars)

        cur_close_ret: dict[str, float] = {}
        pending_exits: dict[str, str] = {}
        h_val = 0.0
        for h in state.holdings:
            b = adj_bars.get(h.code)
            px = b[3] if (b is not None and b[3] > 0) else h.entry_price_adj
            h_val += h.shares * px
            cur_close_ret[h.code] = (px / h.entry_price_adj - 1.0) if h.entry_price_adj > 0 else 0.0
            if h.pending_exit:
                pending_exits[h.code] = h.pending_exit_reason or "PENDING_EXIT"

        dec = ThreeLayerScoringOp.build_daily_decision(
            trade_date=trade_date,
            scored_df=scored,
            macro_eval=macro_eval,
            holdings=state.holdings,
            cur_close_ret=cur_close_ret,
            pending_exits=pending_exits,
            name_map=name_map,
            cfg=self.cfg,
        )

        # Record today's ReadyBuy & Watch pools in append-only PoolHistoryStore
        pool_history.record_ready_buy(trade_date, dec["ready_items"], macro_eval.regime_state)
        for r in dec["ready_items"]:
            if r.score < self.cfg.buy_floor:
                pool_history.update_action("READY_BUY", trade_date, r.code, "BELOW_FLOOR")
        for w in dec["watch_items"]:
            pool_history.record_watch_new(trade_date, w, macro_eval.regime_state)

        exit_cards: list[DecisionCard] = []
        all_exits = {**dec["floor_exit_codes"], **dec["rotate_out_codes"]}
        for h in state.holdings:
            if h.code in all_exits:
                h.pending_exit = True
                h.pending_exit_reason = all_exits[h.code]
                exit_cards.append(
                    DecisionCard(
                        trade_date=trade_date,
                        action="EXIT_NEXT_OPEN",
                        code=h.code,
                        code_name=h.code_name,
                        hypothesis_id=h.hypothesis_id,
                        track=h.track,
                        reason=all_exits[h.code],
                    )
                )

        state.as_of_date = trade_date
        state.max_slots = self.cfg.max_slots
        if state.holdings:
            state.nav = round(state.cash + h_val, 2)
        state.ready_buy_pool = dec["ready_items"]
        state.watchlist = dec["watch_items"]
        state.holding_reviews = dec["reviews"]
        state.macro_gate = macro_eval.to_dict()

        if persist_state:
            pool_history.save()
            p_path.parent.mkdir(parents=True, exist_ok=True)
            with open(p_path, "w", encoding="utf-8") as f:
                json.dump(state.to_dict(), f, ensure_ascii=False, indent=2)

        return {
            "engine": "three_layer_v1",
            "bonus_mode": self.cfg.bonus_mode,
            "trade_date": trade_date,
            "macro_gate": macro_eval.to_dict(),
            "buy_eligible_count": dec["buy_eligible_count"],
            "pool_1_holdings": {
                "current": len(state.holdings),
                "target_slots": macro_eval.target_slots,
                "max_slots": self.cfg.max_slots,
                "exit_next_open": [c.to_dict() for c in exit_cards],
                "holding_reviews": [r.to_dict() for r in dec["reviews"]],
            },
            "pool_2_ready_buy": [r.to_dict() for r in dec["ready_items"]],
            "pool_3_watch_pool": [w.to_dict() for w in dec["watch_items"]],
        }

    def run_walkforward(
        self,
        start_date: str,
        end_date: str,
        write_outputs: bool = True,
        reset_pool_history: bool = True,
    ) -> dict[str, Any]:
        """Full causal walk-forward simulation for Unified 3-Layer + B7/M2D, writing standard Cockpit outputs."""
        mvp_dir = self.data_root / "mvp"
        mvp_dir.mkdir(parents=True, exist_ok=True)
        hist_path = mvp_dir / "pool_history_ledger.parquet"
        pool_history = PoolHistoryStore(hist_path)
        if reset_pool_history:
            pool_history.clear()

        name_map = self._load_name_map()
        hs_s, hs_ma60, zz_s, zz_ma20, zz_ma60, mkt_map, macro_map = self._load_macro_context_maps(start_date, end_date)

        bars_all = self.observer._load_bars_with_obs_returns(start_date, end_date)
        bars_win = bars_all.loc[(bars_all["date"] >= start_date) & (bars_all["date"] <= end_date)].copy()
        del bars_all

        fac_files = self.observer._factor_files_for_range(start_date, end_date)
        con = duckdb.connect(":memory:")
        fac_df = con.execute(
            f"SELECT * FROM read_parquet({fac_files}) WHERE CAST(date AS DATE) >= DATE '{start_date}' AND CAST(date AS DATE) <= DATE '{end_date}'"
        ).df()
        con.close()
        fac_df["date"] = pd.to_datetime(fac_df["date"]).dt.strftime("%Y-%m-%d")

        bar_merge_cols = [
            col
            for col in (
                "code",
                "date",
                "open",
                "high",
                "low",
                "close",
                "turn",
                "cum_adj_factor",
                "ret_5d",
                "is_suspended",
                "is_limit_down_close",
                "is_failed_limit_up",
            )
            if col in bars_win.columns
        ]
        panel = fac_df.merge(
            bars_win[bar_merge_cols],
            on=["code", "date"],
            how="inner",
        )
        del fac_df

        adj = bars_win["cum_adj_factor"].to_numpy(dtype=np.float64)
        bars_win["_ao"] = bars_win["open"].to_numpy(dtype=np.float64) * adj
        bars_win["_ah"] = bars_win["high"].to_numpy(dtype=np.float64) * adj
        bars_win["_al"] = bars_win["low"].to_numpy(dtype=np.float64) * adj
        bars_win["_ac"] = bars_win["close"].to_numpy(dtype=np.float64) * adj

        bars_by_date: dict[str, dict[str, tuple[float, float, float, float, bool, bool, bool, bool, bool]]] = {}
        for d, b_df in bars_win.groupby("date", sort=True):
            bars_by_date[d] = {
                str(c): (float(ao), float(ah), float(al), float(ac), bool(su), bool(olu), bool(owlu), bool(old), bool(owld))
                for c, ao, ah, al, ac, su, olu, owlu, old, owld in zip(
                    b_df["code"].to_numpy(), b_df["_ao"].to_numpy(), b_df["_ah"].to_numpy(), b_df["_al"].to_numpy(), b_df["_ac"].to_numpy(),
                    b_df["is_suspended"].fillna(False).to_numpy(dtype=bool),
                    b_df["is_open_limit_up"].fillna(False).to_numpy(dtype=bool),
                    b_df["is_one_word_limit_up"].fillna(False).to_numpy(dtype=bool),
                    b_df["is_open_limit_down"].fillna(False).to_numpy(dtype=bool),
                    b_df["is_one_word_limit_down"].fillna(False).to_numpy(dtype=bool),
                )
            }
        del bars_win
        panel_by_date = {d: g for d, g in panel.groupby("date", sort=True)}
        trading_dates = sorted(bars_by_date.keys())
        if not trading_dates:
            raise RuntimeError(f"No trading dates in {start_date}..{end_date}")

        hs_base = next((float(hs_s.loc[d]) for d in trading_dates if d in hs_s.index and pd.notna(hs_s.loc[d])), 1.0)
        law = TrajectoryLawOp.default_law("gentle_mid_long", start_date)

        cash = float(self.cfg.initial_capital)
        holdings: dict[str, HoldingPosition] = {}
        holding_inds: dict[str, str] = {}
        pending_sells: dict[str, str] = {}
        pending_buys: list[dict[str, Any]] = []
        last_close: dict[str, float] = {}

        real_loss_streak = 0
        days_since_loss = 0
        brake_slots = self.cfg.max_slots
        target_slots = self.cfg.max_slots

        eq_rows: list[dict[str, Any]] = []
        trades: list[dict[str, Any]] = []
        last_dec: dict[str, Any] = {}
        last_macro: MacroBaseEvaluation | None = None

        def _on_close(net_r: float) -> None:
            nonlocal real_loss_streak, days_since_loss, brake_slots
            if not self.cfg.enable_loss_brake:
                return
            if net_r <= self.cfg.real_loss_threshold:
                real_loss_streak += 1
                days_since_loss = 0
                if real_loss_streak >= self.cfg.loss_brake_streak:
                    brake_slots = max(0, brake_slots - 1)
            elif net_r >= self.cfg.real_win_threshold:
                real_loss_streak = 0
                brake_slots = min(self.cfg.max_slots, brake_slots + 1)

        for d in trading_dates:
            bars_today = bars_by_date[d]
            for c, tup in bars_today.items():
                if tup[3] > 0:
                    last_close[c] = tup[3]

            # A1. 09:25 Open sells (unrestricted)
            for code in list(pending_sells.keys()):
                pos = holdings.get(code)
                if pos is None:
                    pending_sells.pop(code, None)
                    continue
                bar = bars_today.get(code)
                if bar is None or bar[4] or bar[0] <= 0:
                    continue
                ao, _ah, _al, ac, _su, _olu, _owlu, is_old, is_owld = bar
                if is_owld:
                    continue
                sell_px = ac if is_old else ao
                proceeds = pos.shares * sell_px * (1.0 - self.cfg.one_side_cost)
                cash += proceeds
                net_r = proceeds / pos.cost_basis - 1.0
                reason = pending_sells.pop(code)
                trades.append(
                    {
                        "entry_date": pos.entry_date,
                        "exit_date": d,
                        "code": code,
                        "code_name": pos.code_name,
                        "hypothesis_id": pos.hypothesis_id,
                        "resonance_count": 1,
                        "hold_days": pos.hold_days,
                        "net_ret": round(net_r, 6),
                        "pnl": round(proceeds - pos.cost_basis, 2),
                        "exit_reason": reason,
                    }
                )
                holdings.pop(code)
                holding_inds.pop(code, None)
                _on_close(net_r)

            # A2. Intraday Black-Swan 4xATR crash stop
            for code in list(holdings.keys()):
                pos = holdings[code]
                if pos.entry_date >= d:
                    continue
                bar = bars_today.get(code)
                if bar is None or bar[4] or bar[0] <= 0:
                    continue
                ao, _ah, al, _ac, _su, _olu, _owlu, _old, is_owld = bar
                _eod_sl, crash_sl = TrajectoryLawOp.resolve_stop_thresholds(law, atr20_pct=pos.entry_atr20_pct)
                stop_px = pos.entry_price_adj * (1.0 - crash_sl)
                if al <= stop_px:
                    if is_owld:
                        pending_sells[code] = "HARD_STOP_INTRADAY"
                        continue
                    sell_px = min(ao, stop_px)
                    proceeds = pos.shares * sell_px * (1.0 - self.cfg.one_side_cost)
                    cash += proceeds
                    net_r = proceeds / pos.cost_basis - 1.0
                    trades.append(
                        {
                            "entry_date": pos.entry_date,
                            "exit_date": d,
                            "code": code,
                            "code_name": pos.code_name,
                            "hypothesis_id": pos.hypothesis_id,
                            "resonance_count": 1,
                            "hold_days": pos.hold_days + 1,
                            "net_ret": round(net_r, 6),
                            "pnl": round(proceeds - pos.cost_basis, 2),
                            "exit_reason": "HARD_STOP_INTRADAY",
                        }
                    )
                    holdings.pop(code)
                    holding_inds.pop(code, None)
                    _on_close(net_r)

            cur_h_val = sum(
                p.shares * (bars_today[c][0] if (c in bars_today and bars_today[c][0] > 0) else last_close.get(c, p.entry_price_adj))
                for c, p in holdings.items()
            )
            cur_nav_open = cash + cur_h_val

            ind_counts: dict[str, int] = {}
            for c in holdings:
                ind_k = holding_inds.get(c, "UNKNOWN")
                ind_counts[ind_k] = ind_counts.get(ind_k, 0) + 1

            # A3. 09:25 Open buys (up to target_slots, max 1 per industry; NO hard daily 40% cap in engine!)
            p_df = panel_by_date.get(d, pd.DataFrame())
            atr_today = (
                {
                    str(c): float(a)
                    for c, a in zip(p_df["code"].to_numpy(), p_df["atr20_pct"].to_numpy())
                    if pd.notna(a) and np.isfinite(a)
                }
                if not p_df.empty
                else {}
            )

            for order in pending_buys:
                c = order["code"]
                t_d = order["trigger_date"]
                if len(holdings) >= target_slots:
                    pool_history.update_action("READY_BUY", t_d, c, "UNSELECTED")
                    continue
                if c in holdings:
                    continue
                ind = order["ind"]
                if self.cfg.max_per_industry > 0 and ind_counts.get(ind, 0) >= self.cfg.max_per_industry:
                    pool_history.update_action("READY_BUY", t_d, c, "UNSELECTED")
                    continue
                bar = bars_today.get(c)
                if bar is None:
                    pool_history.update_action("READY_BUY", t_d, c, "UNBUYABLE")
                    continue
                ao, ah, _al, _ac, is_susp, is_olu, is_owlu, _old, _owld = bar
                if is_susp or is_olu or is_owlu or ao <= 0:
                    pool_history.update_action("READY_BUY", t_d, c, "UNBUYABLE")
                    continue
                ogap = (ao / order["trigger_close_adj"] - 1.0) if order["trigger_close_adj"] > 0 else 0.0
                max_g = self.cfg.max_open_gap_main if order["board"] == "MAIN" else self.cfg.max_open_gap_growth
                if ogap > max_g:
                    pool_history.update_action("READY_BUY", t_d, c, "GUARD_REJECTED_HIGH")
                    continue
                if ogap < self.cfg.min_open_gap:
                    pool_history.update_action("READY_BUY", t_d, c, "GUARD_REJECTED_LOW")
                    continue
                target_amt = cur_nav_open * self.cfg.slot_weight
                budget = (
                    min(cash, target_amt * 1.03)
                    if (target_slots == self.cfg.max_slots and len(holdings) == self.cfg.max_slots - 1)
                    else min(cash, target_amt)
                )
                if budget < cur_nav_open * 0.08:
                    pool_history.update_action("READY_BUY", t_d, c, "UNSELECTED")
                    continue
                shares = budget / (ao * (1.0 + self.cfg.one_side_cost))
                cash -= budget
                atr = atr_today.get(c, 0.032)
                _eod_sl, crash_sl = TrajectoryLawOp.resolve_stop_thresholds(law, atr20_pct=atr)
                holdings[c] = HoldingPosition(
                    code=c,
                    code_name=name_map.get(c, c),
                    hypothesis_id=f"THREE_LAYER_{self.cfg.bonus_mode}",
                    track="unified_3layer",
                    trigger_date=t_d,
                    entry_date=d,
                    entry_price_adj=ao,
                    shares=shares,
                    cost_basis=budget,
                    trigger_low_adj=order["trigger_low_adj"],
                    peak_price_adj=max(ao, ah),
                    matched_hypotheses=[f"THREE_LAYER_{self.cfg.bonus_mode}"],
                    hold_days=0,
                    current_stop_ret=-crash_sl,
                    entry_atr20_pct=atr,
                )
                holding_inds[c] = ind
                ind_counts[ind] = ind_counts.get(ind, 0) + 1
                pool_history.update_action("READY_BUY", t_d, c, "BOUGHT")
            pending_buys = []

            # B. 15:10 Close mark-to-market & PoolHistoryStore causal advance
            pool_history.advance_verification(d, bars_today)

            h_val_close = 0.0
            cur_close_ret: dict[str, float] = {}
            for c, pos in holdings.items():
                bar = bars_today.get(c)
                px = bar[3] if (bar is not None and bar[3] > 0) else last_close.get(c, pos.entry_price_adj)
                h_val_close += pos.shares * px
                cur_close_ret[c] = px / pos.entry_price_adj - 1.0
                if pos.entry_date < d and bar is not None and not bar[4]:
                    pos.hold_days += 1
                    pos.peak_price_adj = max(pos.peak_price_adj, bar[1])

            nav_close = cash + h_val_close
            days_since_loss += 1
            if self.cfg.enable_loss_brake and days_since_loss >= self.cfg.loss_brake_recover_days and brake_slots < self.cfg.max_slots:
                brake_slots = min(self.cfg.max_slots, brake_slots + 1)
                days_since_loss = 0

            # C. Unified 3-Layer Evaluation & Next-Day Decision
            macro_eval = ThreeLayerScoringOp.evaluate_macro_base(
                d,
                zz500_close=float(zz_s.loc[d]) if (d in zz_s.index and pd.notna(zz_s.loc[d])) else None,
                zz500_ma20=float(zz_ma20.loc[d]) if (d in zz_ma20.index and pd.notna(zz_ma20.loc[d])) else None,
                zz500_ma60=float(zz_ma60.loc[d]) if (d in zz_ma60.index and pd.notna(zz_ma60.loc[d])) else None,
                hs300_close=float(hs_s.loc[d]) if (d in hs_s.index and pd.notna(hs_s.loc[d])) else None,
                hs300_ma60=float(hs_ma60.loc[d]) if (d in hs_ma60.index and pd.notna(hs_ma60.loc[d])) else None,
                mkt_row=mkt_map.get(d),
                macro_row=macro_map.get(d),
                brake_slots=brake_slots,
                cfg=self.cfg,
            )
            target_slots = macro_eval.target_slots
            last_macro = macro_eval

            hs_val = float(hs_s.loc[d]) if (d in hs_s.index and pd.notna(hs_s.loc[d])) else None
            eq_rows.append(
                {
                    "date": d,
                    "nav": round(nav_close, 2),
                    "cash": round(cash, 2),
                    "exposure_pct": round(h_val_close / nav_close, 4) if nav_close > 0 else 0.0,
                    "n_holdings": len(holdings),
                    "target_slots": target_slots,
                    "s_macro": macro_eval.s_macro,
                    "regime_state": macro_eval.regime_state,
                    "hs300_nav": round(self.cfg.initial_capital * (hs_val / hs_base), 2) if hs_val is not None else np.nan,
                }
            )

            scored = ThreeLayerScoringOp.score_cross_section(p_df, macro_eval, cfg=self.cfg)
            dec = ThreeLayerScoringOp.build_daily_decision(
                trade_date=d,
                scored_df=scored,
                macro_eval=macro_eval,
                holdings=list(holdings.values()),
                cur_close_ret=cur_close_ret,
                pending_exits=pending_sells,
                name_map=name_map,
                cfg=self.cfg,
            )
            last_dec = dec

            for c, reason in {**dec["floor_exit_codes"], **dec["rotate_out_codes"]}.items():
                pending_sells[c] = reason

            pending_buys = [{**o, "trigger_date": d} for o in dec["ordered_buys"]]
            pass_ready = [r for r in dec["ready_items"] if r.score >= self.cfg.buy_floor]
            if pass_ready:
                pool_history.record_ready_buy(d, pass_ready, macro_eval.regime_state)

        eq_df = pd.DataFrame(eq_rows)
        trades_df = pd.DataFrame(trades)
        metrics = self._compute_metrics(eq_df, trades_df, start_date, end_date)
        metrics["pool_history_review"] = {
            "READY_BUY": pool_history.summarize_review("READY_BUY"),
            "WATCH": pool_history.summarize_review("WATCH"),
        }

        if write_outputs:
            eq_df.to_parquet(mvp_dir / "portfolio_equity_curve.parquet", index=False)
            trades_df.to_parquet(mvp_dir / "portfolio_trades.parquet", index=False)
            with open(mvp_dir / "walkforward_report_latest.json", "w", encoding="utf-8") as f:
                json.dump(metrics, f, ensure_ascii=False, indent=2)
            pool_history.save()

            final_state = PortfolioState(
                as_of_date=trading_dates[-1],
                max_slots=self.cfg.max_slots,
                cash=round(cash, 2),
                nav=round(float(eq_df["nav"].iloc[-1]), 2),
                holdings=list(holdings.values()),
                ready_buy_pool=last_dec.get("ready_items", []),
                watchlist=last_dec.get("watch_items", []),
                holding_reviews=last_dec.get("reviews", []),
                macro_gate=last_macro.to_dict() if last_macro else {},
            )
            with open(mvp_dir / "portfolio_state.json", "w", encoding="utf-8") as f:
                json.dump(final_state.to_dict(), f, ensure_ascii=False, indent=2)

        return metrics

    def _compute_metrics(
        self,
        eq_df: pd.DataFrame,
        trades_df: pd.DataFrame,
        start_date: str,
        end_date: str,
    ) -> dict[str, Any]:
        nav = eq_df["nav"].to_numpy(dtype=np.float64)
        init_nav, final_nav = float(nav[0]), float(nav[-1])
        total_ret = final_nav / init_nav - 1.0
        n_days = len(nav)
        cagr = (final_nav / init_nav) ** (242.0 / max(n_days, 1)) - 1.0
        dret = np.diff(nav) / np.maximum(nav[:-1], 1e-9)
        vol_ann = float(np.std(dret) * np.sqrt(242.0)) if len(dret) > 1 else 0.0
        sharpe = (float(np.mean(dret)) * 242.0 / vol_ann) if vol_ann > 1e-9 else 0.0
        max_dd = float(np.min(nav / np.maximum.accumulate(nav) - 1.0))
        calmar = cagr / max(abs(max_dd), 1e-6)

        hs = eq_df["hs300_nav"].dropna().to_numpy(dtype=np.float64)
        hs_ret = float(hs[-1] / hs[0] - 1.0) if len(hs) >= 2 else 0.0
        hs_mdd = float(np.min(hs / np.maximum.accumulate(hs) - 1.0)) if len(hs) >= 2 else 0.0

        eq_c = eq_df.copy()
        eq_c["year"] = eq_c["date"].str.slice(0, 4)
        yearly: dict[str, dict[str, Any]] = {}
        prev_end, prev_hs = init_nav, float(hs[0]) if len(hs) else 1.0
        for yr, g in eq_c.groupby("year", sort=True):
            yn = g["nav"].to_numpy(dtype=np.float64)
            yr_ret = float(yn[-1] / prev_end - 1.0)
            yr_dd = float(np.min(yn / np.maximum.accumulate(yn) - 1.0))
            yhs = g["hs300_nav"].dropna().to_numpy(dtype=np.float64)
            yhs_ret = float(yhs[-1] / prev_hs - 1.0) if len(yhs) else 0.0
            yr_trd = len(trades_df[trades_df["entry_date"].str.startswith(yr)]) if not trades_df.empty else 0
            yearly[str(yr)] = {
                "strategy_ret": round(yr_ret, 4),
                "hs300_ret": round(yhs_ret, 4),
                "excess_ret": round(yr_ret - yhs_ret, 4),
                "max_dd": round(yr_dd, 4),
                "avg_exposure": round(float(g["exposure_pct"].mean()), 4),
                "trades_entered": int(yr_trd),
            }
            prev_end = float(yn[-1])
            if len(yhs):
                prev_hs = float(yhs[-1])

        trade_stats: dict[str, Any] = {"total_closed_trades": 0}
        if not trades_df.empty:
            r = trades_df["net_ret"].to_numpy(dtype=np.float64)
            wins, losses = r[r > 0], r[r <= 0]
            gw = float(trades_df.loc[trades_df["pnl"] > 0, "pnl"].sum())
            gl = abs(float(trades_df.loc[trades_df["pnl"] <= 0, "pnl"].sum()))
            pf = (gw / gl) if gl > 1e-6 else (99.0 if gw > 0 else 0.0)
            exit_bd = {
                str(k): {
                    "count": int(len(g)),
                    "mean_net_ret": round(float(g["net_ret"].mean()), 4),
                    "avg_hold_days": round(float(g["hold_days"].mean()), 1),
                }
                for k, g in trades_df.groupby("exit_reason")
            }
            trade_stats = {
                "total_closed_trades": int(len(trades_df)),
                "win_rate": round(float(np.mean(r > 0)), 4),
                "mean_net_ret": round(float(np.mean(r)), 4),
                "median_net_ret": round(float(np.median(r)), 4),
                "avg_win": round(float(np.mean(wins)), 4) if len(wins) else 0.0,
                "avg_loss": round(float(np.mean(losses)), 4) if len(losses) else 0.0,
                "payoff_ratio": round(float(np.mean(wins) / abs(np.mean(losses))), 2) if (len(wins) and len(losses) and abs(np.mean(losses)) > 1e-6) else 0.0,
                "profit_factor": round(float(pf), 2),
                "avg_hold_days": round(float(trades_df["hold_days"].mean()), 1),
                "max_single_win": round(float(np.max(r)), 4),
                "max_single_loss": round(float(np.min(r)), 4),
                "exit_reason_breakdown": exit_bd,
            }

        return {
            "version": "v1.0_three_layer",
            "bonus_mode": self.cfg.bonus_mode,
            "window": f"{start_date} .. {end_date}",
            "trading_days": int(n_days),
            "initial_nav": round(init_nav, 2),
            "final_nav": round(final_nav, 2),
            "total_return": round(total_ret, 4),
            "cagr": round(cagr, 4),
            "max_drawdown": round(max_dd, 4),
            "sharpe": round(sharpe, 2),
            "calmar": round(calmar, 2),
            "avg_exposure_pct": round(float(eq_df["exposure_pct"].mean()), 4),
            "cash_only_days_pct": round(float((eq_df["n_holdings"] == 0).mean()), 4),
            "benchmark_hs300_return": round(hs_ret, 4),
            "benchmark_hs300_max_dd": round(hs_mdd, 4),
            "excess_vs_hs300": round(total_ret - hs_ret, 4),
            "yearly_breakdown": yearly,
            "trade_stats": trade_stats,
        }
