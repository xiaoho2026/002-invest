"""Unit tests for the Unified 3-Layer Scoring & B7/M2D Portfolio Engine (v1.0)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from stock_sd.mvp.objects import HoldingPosition
from stock_sd.mvp.three_layer_engine import (
    ThreeLayerConfig,
    ThreeLayerScoringOp,
)


def _sample_panel(n: int = 30) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    industries = ["半导体", "电力设备", "煤炭", "医药生物", "银行", "军工"]
    rows = []
    for i in range(n):
        rows.append(
            {
                "date": "2026-12-11",
                "code": f"sz.000{i+1:03d}",
                "board": "MAIN",
                "industry_name": industries[i % len(industries)],
                "is_tradable_universe": True,
                "fin_risk_flag": False,
                "circ_mcap_log": float(np.log10(35.0 + i * 5.0)),
                "amt_ma10": float(1.5e8 + i * 1e7),
                "turn_level_5d": float(1.2 + (i % 10) * 0.6),
                "one_word_cnt_20d": 0.0,
                "ind_profit_yoy_med": float(0.05 + (i % 6) * 0.08),
                "ind_above_ma20_pct": float(0.30 + (i % 6) * 0.12),
                "pos_250d": float(0.25 + (i / max(n - 1, 1)) * 0.70),
                "profit_yoy_pit": float(-0.10 + (i / max(n - 1, 1)) * 0.80),
                "pb_pct_3y": float(0.20 + (i / max(n - 1, 1)) * 0.70),
                "ivol_20d": float(0.015 + (i % 8) * 0.004),
                "turn_cv_20d": float(0.20 + (i % 7) * 0.08),
                "vol_price_corr_20d": float(-0.30 + (i % 9) * 0.10),
                "stock_vs_ind_5d": float(-0.04 + (i % 7) * 0.015),
                "ret_5d": float(0.01 + (i % 5) * 0.015),
                "above_ma20": True,
                "ma20_rising": True,
                "ma_struct_20_60": 0.03,
                "close": float(10.0 + i * 0.5),
                "low": float(9.5 + i * 0.5),
                "cum_adj_factor": 1.0,
                "atr20_pct": 0.03,
            }
        )
    # Add 2 stocks that MUST fail anti-manipulation hard pre-filter (small mcap & illiquid)
    rows.append({**rows[0], "code": "sz.009901", "circ_mcap_log": float(np.log10(15.0))})
    rows.append({**rows[0], "code": "sz.009902", "amt_ma10": 5e7})
    rows.append({**rows[0], "code": "sz.009903", "one_word_cnt_20d": 2.0})
    return pd.DataFrame(rows)


def test_macro_base_bull_and_bear_slots() -> None:
    cfg = ThreeLayerConfig()
    bull = ThreeLayerScoringOp.evaluate_macro_base(
        "2025-06-01",
        zz500_close=6000.0, zz500_ma20=5800.0, zz500_ma60=5500.0,
        hs300_close=4000.0, hs300_ma60=3800.0,
        mkt_row={"breadth_ma10": 0.70, "vol60_ma10": 1.25, "amt520_ma5": 1.15},
        macro_row={"credit_bond_mom_60d": 0.012, "m1_m2_chg_3m": 1.0, "us2y_chg_60d": -0.30, "usd_cny_chg_20d": -0.015},
        brake_slots=5,
        cfg=cfg,
    )
    assert bull.s_macro == 30.0
    assert bull.env_slots == 5
    assert bull.target_slots == 5
    assert bull.gate_mode == "WIDE_BULL"
    assert bull.env_label == "OFFENSIVE_HIGH"

    bear = ThreeLayerScoringOp.evaluate_macro_base(
        "2022-04-20",
        zz500_close=5200.0, zz500_ma20=5600.0, zz500_ma60=6000.0,
        hs300_close=3900.0, hs300_ma60=4400.0,
        mkt_row={"breadth_ma10": 0.20, "vol60_ma10": 0.75, "amt520_ma5": 0.80},
        macro_row={"credit_bond_mom_60d": -0.01, "m1_m2_chg_3m": -2.0, "us2y_chg_60d": 0.80, "usd_cny_chg_20d": 0.025},
        brake_slots=5,
        cfg=cfg,
    )
    assert bear.s_macro == 0.0
    assert bear.env_slots == 0
    assert bear.target_slots == 0
    assert bear.gate_mode == "BEAR_STRONG_SECTOR"
    assert bear.env_label == "DEFENSIVE_CASH"

    # Real-loss brake caps slots cleanly
    braked = ThreeLayerScoringOp.evaluate_macro_base(
        "2025-06-01",
        zz500_close=6000.0, zz500_ma20=5800.0, zz500_ma60=5500.0,
        hs300_close=4000.0, hs300_ma60=3800.0,
        mkt_row={"breadth_ma10": 0.70, "vol60_ma10": 1.25, "amt520_ma5": 1.15},
        macro_row={"credit_bond_mom_60d": 0.012, "m1_m2_chg_3m": 1.0, "us2y_chg_60d": -0.30, "usd_cny_chg_20d": -0.015},
        brake_slots=3,
        cfg=cfg,
    )
    assert braked.env_slots == 5
    assert braked.target_slots == 3


def test_bonus_b7_vs_m2d() -> None:
    cfg = ThreeLayerConfig()
    # B7_FIXED_5: strictly uniform +5 regardless of PnL or duration (anti-endowment counterweight)
    assert ThreeLayerScoringOp.compute_incumbent_bonus("B7_FIXED_5", hold_days=2, cur_ret=0.15, cfg=cfg) == 5.0
    assert ThreeLayerScoringOp.compute_incumbent_bonus("B7_FIXED_5", hold_days=15, cur_ret=-0.05, cfg=cfg) == 5.0
    # M2D_PERF_AWARE: winner +10, neutral +4, loser/stagnant 0
    assert ThreeLayerScoringOp.compute_incumbent_bonus("M2D_PERF_AWARE", hold_days=5, cur_ret=0.08, cfg=cfg) == 10.0
    assert ThreeLayerScoringOp.compute_incumbent_bonus("M2D_PERF_AWARE", hold_days=4, cur_ret=0.01, cfg=cfg) == 4.0
    assert ThreeLayerScoringOp.compute_incumbent_bonus("M2D_PERF_AWARE", hold_days=12, cur_ret=0.01, cfg=cfg) == 0.0
    assert ThreeLayerScoringOp.compute_incumbent_bonus("M2D_PERF_AWARE", hold_days=3, cur_ret=-0.04, cfg=cfg) == 0.0


def test_cross_section_hard_filter_and_daily_decision_b7() -> None:
    cfg = ThreeLayerConfig(bonus_mode="B7_FIXED_5", buy_floor=68.0, hold_floor=56.0, max_per_industry=1)
    macro_eval = ThreeLayerScoringOp.evaluate_macro_base(
        "2026-12-11",
        zz500_close=6000.0, zz500_ma20=5800.0, zz500_ma60=5500.0,
        hs300_close=4000.0, hs300_ma60=3800.0,
        mkt_row={"breadth_ma10": 0.65, "vol60_ma10": 1.15, "amt520_ma5": 1.10},
        macro_row={"credit_bond_mom_60d": 0.01, "m1_m2_chg_3m": 0.6, "us2y_chg_60d": 0.0, "usd_cny_chg_20d": 0.0},
        brake_slots=5,
        cfg=cfg,
    )
    panel = _sample_panel(30)
    scored = ThreeLayerScoringOp.score_cross_section(panel, macro_eval, cfg=cfg)

    # Anti-manipulation hard pre-filter MUST reject small-cap, illiquid, and 2x one-word stocks
    codes_out = set(scored["code"].tolist())
    assert "sz.009901" not in codes_out
    assert "sz.009902" not in codes_out
    assert "sz.009903" not in codes_out
    assert len(scored) == 30
    assert (scored["total_score"] >= 0.0).all() and (scored["total_score"] <= 100.0).all()

    # Construct 1 weak holding (< hold_floor) and 1 mid holding that should get rotated out by stronger candidates
    sorted_codes = scored.sort_values("total_score")["code"].astype(str).tolist()
    weak_code, mid_code = sorted_codes[0], sorted_codes[1]
    scored.loc[scored["code"] == weak_code, "total_score"] = 50.0  # Force below hold_floor=56
    scored.loc[scored["code"] == mid_code, "total_score"] = 60.0  # 60 + 5 = 65 < top candidates

    holdings = [
        HoldingPosition(
            code=weak_code, code_name="弱股", hypothesis_id="THREE_LAYER_B7_FIXED_5",
            track="unified_3layer", trigger_date="2026-12-01", entry_date="2026-12-02",
            entry_price_adj=10.0, shares=1000.0, cost_basis=10_000.0,
            trigger_low_adj=9.5, peak_price_adj=10.5, hold_days=6,
        ),
        HoldingPosition(
            code=mid_code, code_name="中股", hypothesis_id="THREE_LAYER_B7_FIXED_5",
            track="unified_3layer", trigger_date="2026-12-01", entry_date="2026-12-02",
            entry_price_adj=10.0, shares=1000.0, cost_basis=10_000.0,
            trigger_low_adj=9.5, peak_price_adj=10.5, hold_days=6,
        ),
    ]
    dec = ThreeLayerScoringOp.build_daily_decision(
        trade_date="2026-12-11",
        scored_df=scored,
        macro_eval=macro_eval,
        holdings=holdings,
        cur_close_ret={weak_code: -0.05, mid_code: 0.01},
        pending_exits={},
        name_map={weak_code: "弱股", mid_code: "中股"},
        cfg=cfg,
    )

    assert weak_code in dec["floor_exit_codes"]
    # Max 1 stock per SW industry in ReadyBuyPool!
    ready_inds = [r.industry_name for r in dec["ready_items"]]
    assert len(ready_inds) == len(set(ready_inds))
    assert 4 <= len(dec["ready_items"]) <= 7
    assert all("s_macro" in r.score_breakdown and "s_meso" in r.score_breakdown and "s_micro" in r.score_breakdown for r in dec["ready_items"])


def test_plan_b_safety_guards_in_passes_gate_without_rank_perturbation() -> None:
    cfg = ThreeLayerConfig()
    macro_eval = ThreeLayerScoringOp.evaluate_macro_base(
        "2026-12-11",
        zz500_close=6000.0, zz500_ma20=5800.0, zz500_ma60=5500.0,
        hs300_close=4000.0, hs300_ma60=3800.0,
        mkt_row={"breadth_ma10": 0.65, "vol60_ma10": 1.15, "amt520_ma5": 1.10},
        macro_row={"credit_bond_mom_60d": 0.01, "m1_m2_chg_3m": 0.6, "us2y_chg_60d": 0.0, "usd_cny_chg_20d": 0.0},
        brake_slots=5,
        cfg=cfg,
    )
    base_panel = _sample_panel(30)
    scored_base = ThreeLayerScoringOp.score_cross_section(base_panel, macro_eval, cfg=cfg)
    passing_codes = scored_base.loc[scored_base["passes_gate"], "code"].astype(str).tolist()
    assert len(passing_codes) >= 6

    # Attach Plan B microstructure columns & inject violations on 6 previously-passing stocks
    mod = base_panel.copy()
    mod["turn"] = 3.5
    mod["ret_20d"] = 0.12
    mod["is_suspended"] = False
    mod["is_limit_down_close"] = False
    mod["is_failed_limit_up"] = False

    c_turn, c_ret20, c_lowpx, c_susp, c_ld, c_flu = passing_codes[:6]
    mod.loc[mod["code"] == c_turn, "turn"] = 21.5          # > 18% blow-off single-day turnover
    mod.loc[mod["code"] == c_ret20, "ret_20d"] = 0.62      # > 50% fishtail 20d surge
    mod.loc[mod["code"] == c_lowpx, "close"] = 1.65        # < 2.0 penny/delisting risk
    mod.loc[mod["code"] == c_susp, "is_suspended"] = True
    mod.loc[mod["code"] == c_ld, "is_limit_down_close"] = True
    mod.loc[mod["code"] == c_flu, "is_failed_limit_up"] = True

    scored_mod = ThreeLayerScoringOp.score_cross_section(mod, macro_eval, cfg=cfg)

    # 1) Cross-section universe size & exact total_score MUST be 100% unperturbed (hard_mask untouched!)
    assert len(scored_mod) == len(scored_base)
    np.testing.assert_allclose(
        scored_mod["total_score"].to_numpy(),
        scored_base["total_score"].to_numpy(),
        atol=1e-9,
    )

    # 2) All 6 Plan B violation stocks MUST be blocked strictly in passes_gate
    gate_map = dict(zip(scored_mod["code"].astype(str), scored_mod["passes_gate"].astype(bool)))
    for bad_code in (c_turn, c_ret20, c_lowpx, c_susp, c_ld, c_flu):
        assert gate_map[bad_code] is False, f"{bad_code} should be blocked by Plan B gate"

