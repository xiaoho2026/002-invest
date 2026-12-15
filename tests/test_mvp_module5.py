"""Unit tests for Module 5 v0.2 (Unified TrajectoryLaw, PoolHistoryStore, Multi-Strategy Resonance, PoolViewer)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from stock_sd.data.config import DataConfig
from stock_sd.factors.lifecycle import FactorHealthRecord, FactorHealthSnapshot, FactorHealthStore
from stock_sd.mvp.bayesian_op import SurvivalConfig
from stock_sd.mvp.holding_review import HoldingReviewOp
from stock_sd.mvp.macro_gate import MacroPositionGateOp
from stock_sd.mvp.objects import (
    BayesianLedger,
    HoldingPosition,
    PredicateSpec,
    ReadyBuyItem,
    ShadowRecord,
    StrategyHypothesis,
)
from stock_sd.mvp.pool_history import PoolHistoryStore
from stock_sd.mvp.pool_viewer import PoolViewer
from stock_sd.mvp.ranker import ExpectancyRankerOp
from stock_sd.mvp.trajectory_op import TrajectoryLawOp


def _sample_holding(entry: float = 10.0, trig_low: float = 9.8) -> HoldingPosition:
    return HoldingPosition(
        code="sh.600001",
        code_name="示例股",
        hypothesis_id="HYP_1",
        track="gentle_mid_long",
        trigger_date="2020-01-02",
        entry_date="2020-01-03",
        entry_price_adj=entry,
        shares=2500.0,
        cost_basis=25_000.0,
        trigger_low_adj=trig_low,
        peak_price_adj=entry,
        hold_days=0,
        current_stop_ret=-0.08,
    )


def test_trajectory_law_v02_avoids_premature_shakeout_and_keeps_time_stop_and_exhaustion() -> None:
    law = TrajectoryLawOp.default_law("gentle_mid_long", "2020-01-02")

    # 1) Normal pullback at +11% peak back to +4% does NOT shake out prematurely (breakeven activates at +15%!)
    p1 = _sample_holding(entry=10.0, trig_low=9.7)
    ex1a, _ = TrajectoryLawOp.evaluate_holding_eod(
        p1, adj_high=11.1, adj_close=10.4, upper_shadow_pressure=0.2, vol_ratio_20d=1.0, bar_close_pos=0.5, turn_level_5d=3.0, law=law, hyp_status="ACTIVE"
    )
    assert not ex1a
    assert abs(p1.current_stop_ret - (-0.096)) < 1e-6  # 3x ATR20 (0.032) calibrated EOD stop!

    # 2) Sideways zombie on Day 15 stuck at +1% (< +2%) -> TIME_STOP_SIDEWAYS
    p2 = _sample_holding(entry=10.0, trig_low=9.5)
    p2.hold_days = 14
    ex2, reason2 = TrajectoryLawOp.evaluate_holding_eod(
        p2, adj_high=10.3, adj_close=10.1, upper_shadow_pressure=0.1, vol_ratio_20d=0.9, bar_close_pos=0.5, turn_level_5d=2.0, law=law, hyp_status="ACTIVE"
    )
    assert ex2 and reason2 == "TIME_STOP_SIDEWAYS"

    # 3) Breakout to +25% -> breakeven (+2%) locked, stays uncapped, exits on high-vol upper-shadow exhaustion
    p3 = _sample_holding(entry=10.0, trig_low=9.5)
    ex3a, _ = TrajectoryLawOp.evaluate_holding_eod(
        p3, adj_high=12.5, adj_close=12.4, upper_shadow_pressure=0.1, vol_ratio_20d=1.3, bar_close_pos=0.9, turn_level_5d=5.0, law=law, hyp_status="ACTIVE"
    )
    assert not ex3a and p3.current_stop_ret >= 0.02

    ex3b, reason3b = TrajectoryLawOp.evaluate_holding_eod(
        p3, adj_high=13.5, adj_close=12.8, upper_shadow_pressure=1.6, vol_ratio_20d=2.5, bar_close_pos=0.25, turn_level_5d=8.0, law=law, hyp_status="ACTIVE"
    )
    assert ex3b and reason3b == "EXHAUSTION_UPPER_SHADOW"


def test_pool_history_verifies_unbought_ready_buy_stocks_causally(tmp_path: Path) -> None:
    store = PoolHistoryStore(tmp_path / "pool_history_ledger.parquet")
    item = ReadyBuyItem(
        code="sz.300059",
        code_name="东方财富",
        board="CHINEXT",
        industry_name="证券Ⅱ",
        primary_hypothesis_id="HYP_1",
        primary_title="测试策略",
        track="gentle_mid_long",
        observer_mode="trend_10d",
        matched_hypotheses=["HYP_1", "HYP_2"],
        resonance_count=2,
        trigger_date="2020-01-02",
        source="NEW_SIGNAL",
        trigger_close_adj=10.0,
        trigger_low_adj=9.7,
        trigger_low_raw=9.7,
        score=1.45,
        confidence_lower=0.31,
        expected_net_ret=0.025,
    )
    store.record_ready_buy("2020-01-02", [item], "OFFENSIVE")
    store.update_action("READY_BUY", "2020-01-02", "sz.300059", "UNSELECTED")

    # Day 1 (T+1 open = 10.0): initializes sim_entry_px_adj even though UNSELECTED!
    store.advance_verification("2020-01-03", {"sz.300059": (10.0, 10.5, 9.9, 10.3, False, False, False, False, False)})
    assert store.records[0].verify_status == "TRACKING" and store.records[0].sim_entry_px_adj == 10.0

    # Days 2..6 (5 tracked days): price climbs smoothly to 11.2 (+12%)
    for i, d in enumerate(["2020-01-06", "2020-01-07", "2020-01-08", "2020-01-09", "2020-01-10"], start=1):
        px = 10.2 + i * 0.2
        store.advance_verification(d, {"sz.300059": (px, px + 0.1, px - 0.1, px, False, False, False, False, False)})

    rec = store.records[0]
    assert rec.action_taken == "UNSELECTED"
    assert rec.ret_5d is not None and abs(rec.ret_5d - 0.12) < 1e-4
    assert rec.max_gain_20d is not None and rec.max_gain_20d >= 0.13

    # Save & reload round-trip
    store.save()
    store2 = PoolHistoryStore(tmp_path / "pool_history_ledger.parquet")
    store2.load()
    assert len(store2.records) == 1 and store2.records[0].resonance_count == 2


def test_expectancy_ranker_factor_health_and_pool_viewer_smoke(tmp_path: Path) -> None:
    surv_cfg = SurvivalConfig()
    ranker = ExpectancyRankerOp(dormant_factors={"turn_cv_20d"})
    assert all(f != "turn_cv_20d" for f, _, _, _ in ranker.active_specs)
    assert abs(sum(w for _, _, w, _ in ranker.active_specs) - 1.0) < 1e-6

    h_tier_a = StrategyHypothesis(
        hypothesis_id="HYP_A",
        observer_mode="early_5d",
        track="short_capital",
        niche="ALL",
        title="短线测试",
        conditions=[PredicateSpec("trapped_chip_ratio_60d", "<=", 0.2, "supply_position_cluster", "kline_supply")],
        lifecycle_status="TIER_A",
        bayesian_ledger=BayesianLedger(
            prior_p0=0.20,
            oos_n=100,
            oos_k=32,
            posterior_lower=0.25,
            decay_posterior_mean=0.30,
            decay_posterior_lower=0.22,
            oos_mean_net_ret=0.022,
            decay_mean_net_ret=0.018,
            short_term_mean_ret=0.015,
            regime_stats={
                "OFFENSIVE": {"n": 60, "k": 22, "mean_net_ret": 0.025, "posterior_mean": 0.34, "posterior_lower": 0.25},
                "DEFENSIVE": {"n": 15, "k": 2, "mean_net_ret": -0.025, "posterior_mean": 0.16, "posterior_lower": 0.08},
            },
        ),
    )

    ok_off, sc_off, _ = ranker.evaluate_strategy_gate(h_tier_a, "OFFENSIVE", surv_cfg)
    ok_def, _, rc_def = ranker.evaluate_strategy_gate(h_tier_a, "DEFENSIVE", surv_cfg)
    assert ok_off and sc_off >= 70.0 and not ok_def and rc_def["regime_muted"] is True

    # Cross-sectional Stock Expectancy Ranker prefers low-turnover lockup + tight ATR coil + low PB + high ind prosperity
    pool_df = pd.DataFrame(
        {
            "code": ["sh.600001", "sh.600002"],
            "turn_level_5d": [1.8, 12.5],
            "atr_contraction_10_60": [0.55, 1.45],
            "pb_pct_3y": [0.15, 0.90],
            "ind_profit_yoy_med": [0.35, -0.10],
            "price_impact_eff_3d": [1.20, -0.20],
            "circ_mcap_log": [1.80, 2.90],
        }
    )
    cs = ranker.compute_cross_sectional_scores(pool_df)
    assert cs["sh.600001"][0] > cs["sh.600002"][0] + 40.0

    # FactorHealthStore round-trip
    fstore = FactorHealthStore(tmp_path / "factor_health_ledger.json")
    fstore.save(
        FactorHealthSnapshot(
            as_of_date="2019-12-31",
            audit_window="2016-01-01 .. 2019-12-31",
            records={
                "turn_level_5d": FactorHealthRecord("turn_level_5d", "L4", "liquidity", lifecycle_status="ACTIVE", oos_spread_20d=0.025),
                "stale_fac": FactorHealthRecord("stale_fac", "L4", "other", lifecycle_status="DORMANT", oos_spread_20d=0.001),
            },
        )
    )
    assert fstore.dormant_or_deprecated_factors() == {"stale_fac"}

    # PoolViewer smoke check on empty dir
    viewer = PoolViewer(DataConfig.from_yaml(), mvp_dir=tmp_path)
    assert "MVP 四池总览仪表盘" in viewer.render_overview()
    assert "当前空仓" in viewer.render_holdings()
    assert "待买池为空" in viewer.render_ready_buy()


def test_macro_gate_dispersed_4_to_7_ready_buy_and_holding_review() -> None:
    # 1) Gate 1: Macro bear tightening -> DEFENSIVE_CASH (0% target); Macro loose + inflow -> OFFENSIVE_HIGH (100%)
    g_bear = MacroPositionGateOp.evaluate(
        "2022-04-25",
        {
            "regime_state": "DEFENSIVE",
            "equity_risk_premium": -0.6,
            "credit_bond_mom_60d": -0.01,
            "us2y_yield": 3.5,
            "usd_cny_chg_20d": 0.025,
            "mkt_amt_ratio_5_20": 0.82,
            "mkt_above_ma20_pct": 0.18,
            "hs300_ma20_dev": -0.05,
        },
        max_slots=4,
    )
    assert g_bear.env_label == "DEFENSIVE_CASH" and g_bear.target_exposure_pct == 0.0 and not g_bear.allow_new_auto_entries

    g_bull = MacroPositionGateOp.evaluate(
        "2020-07-06",
        {
            "regime_state": "OFFENSIVE",
            "equity_risk_premium": 1.4,
            "credit_bond_mom_60d": 0.02,
            "us2y_yield": 0.2,
            "usd_cny_chg_20d": -0.015,
            "mkt_amt_ratio_5_20": 1.35,
            "mkt_above_ma20_pct": 0.72,
            "hs300_ma20_dev": 0.05,
        },
        max_slots=4,
    )
    assert g_bull.env_label == "OFFENSIVE_HIGH" and g_bull.target_exposure_pct == 1.0 and g_bull.max_auto_slots == 4

    # 2) Rule 2 & 3: Strategy-dispersed ReadyBuyPool (4-7 stocks, Tier A Primary+Backup <= 2x mean of others)
    h_a1 = StrategyHypothesis("A1", "pullback_up", "gentle_mid_long", "ALL", "A1", [], lifecycle_status="TIER_A")
    h_a2 = StrategyHypothesis("A2", "pullback_up", "gentle_mid_long", "ALL", "A2", [], lifecycle_status="TIER_A")
    h_b1 = StrategyHypothesis("B1", "trend_10d", "gentle_mid_long", "ALL", "B1", [], lifecycle_status="TIER_B")
    h_b2 = StrategyHypothesis("B2", "trend_10d", "gentle_mid_long", "ALL", "B2", [], lifecycle_status="TIER_B")

    cands = [
        # A1 tries to monopolize top 5 scores, but dispersion MUST cap it at 2 (1 PRIMARY + 1 BACKUP)!
        {"code": "sh.600001", "final_score": 95.0, "primary_hyp": h_a1},
        {"code": "sh.600002", "final_score": 94.0, "primary_hyp": h_a1},
        {"code": "sh.600003", "final_score": 93.0, "primary_hyp": h_a1},
        {"code": "sh.600004", "final_score": 92.0, "primary_hyp": h_a1},
        {"code": "sh.600011", "final_score": 88.0, "primary_hyp": h_a2},
        {"code": "sh.600012", "final_score": 85.0, "primary_hyp": h_a2},
        {"code": "sh.600021", "final_score": 82.0, "primary_hyp": h_b1},
        {"code": "sh.600022", "final_score": 78.0, "primary_hyp": h_b1},
        {"code": "sh.600031", "final_score": 80.0, "primary_hyp": h_b2},
    ]
    ranker = ExpectancyRankerOp()
    picked = ranker.select_dispersed_ready_buy(cands, target_min=4, target_max=7)
    assert 4 <= len(picked) <= 7
    cnt_by_s: dict[str, int] = {}
    for p in picked:
        hid = p["primary_hyp"].hypothesis_id
        cnt_by_s[hid] = cnt_by_s.get(hid, 0) + 1
    assert cnt_by_s["A1"] == 2 and cnt_by_s["A2"] == 2 and cnt_by_s["B1"] == 1 and cnt_by_s["B2"] == 1
    assert any(p["pick_role"] == "PRIMARY" for p in picked if p["primary_hyp"].hypothesis_id == "A1")
    assert any(p["pick_role"] == "BACKUP" for p in picked if p["primary_hyp"].hypothesis_id == "A1")

    # 3) Rule 1: HoldingReviewOp flags SUGGEST_SWITCH even when holding is slightly profitable (+2%)!
    pos = _sample_holding(entry=10.0)
    pos.hold_days = 5
    top_ready = ReadyBuyItem(
        code="sz.300750", code_name="宁德时代", board="CHINEXT", industry_name="电池",
        primary_hypothesis_id="A1", primary_title="A1", track="gentle_mid_long", observer_mode="pullback_up",
        matched_hypotheses=["A1"], resonance_count=1, trigger_date="2020-01-10", source="NEW_SIGNAL",
        trigger_close_adj=100.0, trigger_low_adj=97.0, trigger_low_raw=97.0,
        score=86.0, confidence_lower=0.35, expected_net_ret=0.02,
    )
    rev_op = HoldingReviewOp()
    reviews = rev_op.review_holdings(
        trade_date="2020-01-10",
        holdings=[pos],
        bars_today={"sh.600001": (10.1, 10.3, 10.0, 10.2, False, False, False, False, False)},
        day_panel=pd.DataFrame([{"code": "sh.600001", "stock_vs_ind_5d": -0.03, "bar_close_pos": 0.4, "upper_shadow_pressure": 0.2, "vol_ratio_20d": 1.0, "above_ma20": True}]),
        holding_scores={"sh.600001": 45.0},
        ready_buy_pool=[top_ready],
    )
    assert len(reviews) == 1 and reviews[0].status == "SUGGEST_SWITCH" and reviews[0].score_gap == 41.0
