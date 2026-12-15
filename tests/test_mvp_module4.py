"""Unit tests for Module 4 v0.2 (Unified TrajectoryLaw ShadowLedgerStore & Hysteresis BayesianSurvivalOp)."""

from __future__ import annotations

from pathlib import Path

from stock_sd.mvp.bayesian_op import (
    SurvivalConfig,
    compute_current_regime_confidence,
    evaluate_lifecycle_transition,
    update_ledger_with_closed_record,
)
from stock_sd.mvp.objects import BayesianLedger, PredicateSpec, ShadowRecord, StrategyHypothesis
from stock_sd.mvp.observer import DEFAULT_EARLY_5D_CONFIG, DEFAULT_TREND_10D_CONFIG
from stock_sd.mvp.shadow_ledger import ShadowLedgerStore


def test_shadow_ledger_unified_trajectory_law_t1_lock_and_limit_down_defer(tmp_path: Path) -> None:
    store = ShadowLedgerStore(tmp_path / "shadow.parquet")
    mode_cfgs = {"early_5d": DEFAULT_EARLY_5D_CONFIG, "trend_10d": DEFAULT_TREND_10D_CONFIG}

    store.register_signal("HYP_1", "early_5d", "sh.600001", "2020-01-02", "OFFENSIVE", cooldown_days=10)
    store.register_signal("HYP_1", "early_5d", "sh.600002", "2020-01-02", "OFFENSIVE", cooldown_days=10)
    store.register_signal("HYP_1", "early_5d", "sh.600003", "2020-01-02", "OFFENSIVE", cooldown_days=10)

    # Day 1: sh.600001 & sh.600003 fill at 10.0 open; sh.600002 open-limit-up cancels
    # Strict T+1 lock: even though sh.600001 swings intraday 8.5..12.5, it MUST NOT close on Day 1!
    bars_d1 = {
        "sh.600001": (10.0, 12.5, 8.5, 10.2, False, False, False, False, False),
        "sh.600002": (11.0, 11.0, 11.0, 11.0, False, True, True, False, False),
        "sh.600003": (10.0, 10.2, 9.9, 10.0, False, False, False, False, False),
    }
    closed_d1, stats_d1 = store.advance_day("2020-01-03", bars_d1, mode_cfgs)
    assert len(closed_d1) == 0
    assert stats_d1["filled"] == 2 and stats_d1["cancelled_unbuyable"] == 1

    # Duplicate trigger on Day 1 does NOT create a new wave
    is_new_dup, rec_dup = store.register_signal("HYP_1", "early_5d", "sh.600001", "2020-01-03", "OFFENSIVE", cooldown_days=10)
    assert not is_new_dup and rec_dup.last_confirm_date == "2020-01-03"

    # Day 2:
    # - sh.600001 surges to 12.2 (+22% > 14% trailing activate) and closes strong at 12.1 (stays OPEN uncapped!)
    # - sh.600003 gaps down to 9.0 (-10% <= -6% hard stop) on one-word limit-down -> MUST defer exit!
    bars_d2 = {
        "sh.600001": (10.5, 12.2, 10.4, 12.1, False, False, False, False, False),
        "sh.600003": (9.0, 9.0, 9.0, 9.0, False, False, False, True, True),
    }
    closed_d2, _ = store.advance_day("2020-01-06", bars_d2, mode_cfgs)
    assert len(closed_d2) == 0  # sh.600001 uncapped runner stays open; sh.600003 deferred by limit-down!

    # Day 3:
    # - sh.600003 opens at 8.4 (not limit-down) -> deferred HARD_STOP_INTRADAY settles at 8.4!
    # - sh.600001 pulls back > 7% from peak 12.2 (close=11.2, dd=-8.2%) -> EOD schedules TRAILING_PROFIT_EXIT for Day 4 open!
    bars_d3 = {
        "sh.600001": (12.0, 12.1, 11.1, 11.2, False, False, False, False, False),
        "sh.600003": (8.4, 8.7, 8.2, 8.5, False, False, False, False, False),
    }
    closed_d3, _ = store.advance_day("2020-01-07", bars_d3, mode_cfgs)
    assert len(closed_d3) == 1 and closed_d3[0].code == "sh.600003"
    assert abs(float(closed_d3[0].net_ret) - (8.4 / 10.0 - 1.0 - 0.003)) < 1e-4

    # Day 4: sh.600001 scheduled TRAILING_PROFIT_EXIT fills at Day 4 open 11.3 (+13% - 0.3% -> is_win=1!)
    bars_d4 = {"sh.600001": (11.3, 11.5, 11.0, 11.4, False, False, False, False, False)}
    closed_d4, _ = store.advance_day("2020-01-08", bars_d4, mode_cfgs)
    assert len(closed_d4) == 1 and closed_d4[0].code == "sh.600001"
    assert closed_d4[0].exit_reason == "TRAILING_PROFIT_EXIT"
    assert closed_d4[0].is_win == 1
    assert abs(float(closed_d4[0].net_ret) - (11.3 / 10.0 - 1.0 - 0.003)) < 1e-4

    # Persistence round-trip preserves all 3 records (zero deletion!)
    store.save()
    store2 = ShadowLedgerStore(tmp_path / "shadow.parquet")
    store2.load()
    assert len(store2.records) == 3


def test_bayesian_lifecycle_tiered_metabolism_weekly_damping_and_emergency_breaker() -> None:
    cfg = SurvivalConfig()

    def _make_hyp(hid: str, p0: float = 0.22) -> StrategyHypothesis:
        return StrategyHypothesis(
            hypothesis_id=hid,
            observer_mode="trend_10d",
            track="gentle_mid_long",
            niche="ALL",
            title="测试",
            conditions=[
                PredicateSpec("trapped_chip_ratio_60d", "<=", 0.2, "supply_position_cluster", "kline_supply"),
                PredicateSpec("vol_accel_3_20", ">=", 1.2, "volume_expansion_cluster", "kline_demand"),
            ],
            lifecycle_status="TIER_C",
            bayesian_ledger=BayesianLedger(prior_p0=p0, prior_m=30.0),
        )

    # 1) 28 strong OOS trades -> NOT promoted on Wednesday (is_weekly_eval=False), promoted TIER_C -> TIER_B on Friday!
    h_good = _make_hyp("HYP_GOOD", p0=0.22)
    for i in range(28):
        win = 1 if i % 2 == 0 else 0
        rec = ShadowRecord(
            record_id=f"g{i}",
            hypothesis_id="HYP_GOOD",
            observer_mode="trend_10d",
            code=f"sh.600{i:03d}",
            trigger_date="2020-02-01",
            last_confirm_date="2020-02-01",
            regime_at_trigger="OFFENSIVE" if win else "DEFENSIVE",
            status="CLOSED",
            exit_date="2020-03-01",
            net_ret=0.14 if win else -0.06,
            is_win=win,
        )
        update_ledger_with_closed_record(h_good.bayesian_ledger, rec, cfg, track="gentle_mid_long")
    assert evaluate_lifecycle_transition(h_good, "2020-05-27", cfg, is_weekly_eval=False) is None
    tr_b = evaluate_lifecycle_transition(h_good, "2020-05-29", cfg, is_weekly_eval=True)
    assert tr_b is not None and tr_b["to"] == "TIER_B"

    # 2) More strong waves (total 45) after 14-day cooldown -> Friday promotes TIER_B -> TIER_A!
    for i in range(28, 45):
        win = 1 if i % 2 == 0 else 0
        rec = ShadowRecord(
            record_id=f"g{i}",
            hypothesis_id="HYP_GOOD",
            observer_mode="trend_10d",
            code=f"sh.600{i:03d}",
            trigger_date="2020-06-01",
            last_confirm_date="2020-06-01",
            regime_at_trigger="OFFENSIVE" if win else "ROTATION",
            status="CLOSED",
            exit_date="2020-06-15",
            net_ret=0.14 if win else -0.05,
            is_win=win,
        )
        update_ledger_with_closed_record(h_good.bayesian_ledger, rec, cfg, track="gentle_mid_long")
    tr_a = evaluate_lifecycle_transition(h_good, "2020-06-19", cfg, is_weekly_eval=True)
    assert tr_a is not None and tr_a["to"] == "TIER_A"

    off_conf = compute_current_regime_confidence(h_good, "OFFENSIVE", cfg)
    def_conf = compute_current_regime_confidence(h_good, "DEFENSIVE", cfg)
    assert off_conf["regime_ev_shrunk"] > def_conf["regime_ev_shrunk"]
    assert def_conf["regime_muted"] is True

    # 3) Mild losses 5 days after promotion -> hysteresis cooldown prevents instant chatter flip!
    for i in range(5):
        rec = ShadowRecord(
            record_id=f"m{i}",
            hypothesis_id="HYP_GOOD",
            observer_mode="trend_10d",
            code=f"sh.601{i:03d}",
            trigger_date="2020-06-20",
            last_confirm_date="2020-06-20",
            regime_at_trigger="ROTATION",
            status="CLOSED",
            exit_date="2020-06-24",
            net_ret=-0.02,
            is_win=0,
        )
        update_ledger_with_closed_record(h_good.bayesian_ledger, rec, cfg, track="gentle_mid_long")
    assert evaluate_lifecycle_transition(h_good, "2020-06-26", cfg, is_weekly_eval=True) is None
    assert h_good.lifecycle_status == "TIER_A"

    # 4) Extreme bleeding mid-week (is_weekly_eval=False) -> Emergency Circuit-Breaker jumps straight TIER_A -> TIER_C!
    for i in range(20):
        rec = ShadowRecord(
            record_id=f"l{i}",
            hypothesis_id="HYP_GOOD",
            observer_mode="trend_10d",
            code=f"sh.602{i:03d}",
            trigger_date="2020-07-01",
            last_confirm_date="2020-07-01",
            regime_at_trigger="DEFENSIVE",
            status="CLOSED",
            exit_date="2020-07-15",
            net_ret=-0.07,
            is_win=0,
        )
        update_ledger_with_closed_record(h_good.bayesian_ledger, rec, cfg, track="gentle_mid_long")
    tr_em = evaluate_lifecycle_transition(h_good, "2020-07-15", cfg, is_weekly_eval=False)
    assert tr_em is not None and tr_em["to"] == "TIER_C" and tr_em["trigger"] == "EMERGENCY_CIRCUIT_BREAKER"

    # 5) Persistent loser in TIER_C (60 bad trades) -> RETIRED with 365-day anti-pattern ban!
    h_bad = _make_hyp("HYP_BAD", p0=0.22)
    for i in range(60):
        rec = ShadowRecord(
            record_id=f"b{i}",
            hypothesis_id="HYP_BAD",
            observer_mode="trend_10d",
            code=f"sz.000{i:03d}",
            trigger_date="2020-02-01",
            last_confirm_date="2020-02-01",
            regime_at_trigger="ROTATION",
            status="CLOSED",
            exit_date="2020-06-01",
            net_ret=-0.03,
            is_win=0,
        )
        update_ledger_with_closed_record(h_bad.bayesian_ledger, rec, cfg, track="gentle_mid_long")
    tr_ret = evaluate_lifecycle_transition(h_bad, "2020-06-05", cfg, is_weekly_eval=True)
    assert tr_ret is not None and tr_ret["to"] == "RETIRED"
    assert h_bad.retired_until == "2021-06-05"
