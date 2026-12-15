"""Unit tests for refactored Module 3 (MVP Objects, RiseObserverOp, HypothesisRepository, HypothesisMinerOp)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from stock_sd.mvp.objects import (
    BayesianLedger,
    PredicateSpec,
    StrategyHypothesis,
    TrajectoryLaw,
)
from stock_sd.mvp.observer import (
    DEFAULT_EARLY_5D_CONFIG,
    DEFAULT_TREND_10D_CONFIG,
    filter_rising_mask,
)
from stock_sd.mvp.repository import HypothesisRepository


def test_predicate_and_hypothesis_serialization_and_matching() -> None:
    df = pd.DataFrame(
        {
            "ind_amt_ratio_3_20": [1.20, 0.95, 1.30, np.nan],
            "trapped_chip_ratio_60d": [0.15, 0.10, 0.50, 0.10],
            "turn_level_5d": [4.0, 4.0, 4.0, 4.0],
        }
    )
    niche_pred = PredicateSpec("ind_amt_ratio_3_20", ">=", 1.10, "ind_capital_inflow", "context_anchor")
    conds = [
        PredicateSpec("trapped_chip_ratio_60d", "<=", 0.25, "supply_position_cluster", "kline_supply"),
        PredicateSpec("turn_level_5d", "between", [2.0, 12.0], "liquidity_activity", "kline_demand"),
    ]
    hyp = StrategyHypothesis(
        hypothesis_id="HYP_T10_IND_ABC123",
        observer_mode="trend_10d",
        track="gentle_mid_long",
        niche="STRONG_INDUSTRY",
        title="测试假设",
        conditions=conds,
        niche_conditions=[niche_pred],
        kline_supply_factors=["trapped_chip_ratio_60d"],
        kline_demand_factors=["turn_level_5d"],
        context_anchor_factors=["ind_amt_ratio_3_20"],
        discovered_as_of="2019-12-31",
        discovery_window="2016-01-01 .. 2019-12-31",
        lifecycle_status="CANDIDATE",
        bayesian_ledger=BayesianLedger(prior_p0=0.26, prior_m=30.0, oos_n=0, oos_k=0),
        trajectory_law=TrajectoryLaw(fitted_as_of="2019-12-31", sample_waves=120),
    )

    # Round-trip JSON dict serialization
    restored = StrategyHypothesis.from_dict(hyp.to_dict())
    assert restored.canonical_signature() == hyp.canonical_signature()
    assert restored.trajectory_law is not None and restored.trajectory_law.sample_waves == 120

    # Only row 0 satisfies all 3 predicates (row 1 fails niche, row 2 fails supply, row 3 has NaN)
    mask = restored.match_mask(df)
    assert mask.tolist() == [True, False, False, False]


def test_filter_rising_mask_enforces_fishtail_fin_risk_and_board_bounds() -> None:
    df = pd.DataFrame(
        {
            "board": ["MAIN", "CHINEXT", "MAIN", "MAIN", "MAIN", "MAIN"],
            "is_tradable_universe": [True, True, True, True, True, True],
            "fin_risk_flag": [False, False, True, False, False, False],
            "is_one_word_limit_up": [False, False, False, True, False, False],
            "is_limit_down_close": [False, False, False, False, False, False],
            "ret_10d": [0.10, 0.26, 0.10, 0.10, 0.10, 0.02],  # row1 ok for CHINEXT (<=0.30); row5 too flat
            "ret_5d": [0.05, 0.10, 0.05, 0.05, 0.05, 0.01],
            "ret_5d_atr": [1.2, 1.5, 1.2, 1.2, 3.8, 1.2],  # row4 fishtail (>2.5)
            "vwap_dev_20d": [0.02, 0.04, 0.02, 0.02, 0.02, 0.02],
            "bar_close_pos": [0.7, 0.8, 0.7, 0.7, 0.7, 0.7],
            "pct_chg": [2.0, 4.0, 2.0, 2.0, 2.0, 1.0],
            "turn_level_5d": [3.5, 5.0, 3.5, 3.5, 3.5, 3.5],
            "vol_accel_3_20": [1.2, 1.3, 1.2, 1.2, 1.2, 1.2],
            "vol_ratio_20d": [1.3, 1.4, 1.3, 1.3, 1.3, 1.3],
            "money_flow_persist_5d": [0.1, 0.2, 0.1, 0.1, 0.1, 0.1],
            "price_impact_eff_3d": [0.5, 0.6, 0.5, 0.5, 0.5, 0.5],
        }
    )
    m_trend = filter_rising_mask(df, DEFAULT_TREND_10D_CONFIG)
    # Row 0 (MAIN valid) and Row 1 (CHINEXT 26% valid) pass; Row 2 fin_risk, Row 3 one-word, Row 4 fishtail, Row 5 too flat fail
    assert m_trend.tolist() == [True, True, False, False, False, False]

    m_early = filter_rising_mask(df, DEFAULT_EARLY_5D_CONFIG)
    assert m_early.tolist() == [True, True, False, False, False, False]


def test_hypothesis_repository_preserves_active_ledger_on_rolling_merge(tmp_path: Path) -> None:
    repo = HypothesisRepository(tmp_path / "hypotheses_pool.json")

    h1 = StrategyHypothesis(
        hypothesis_id="HYP_T10_ALL_111111",
        observer_mode="trend_10d",
        track="gentle_mid_long",
        niche="ALL",
        title="旧活跃假设",
        conditions=[
            PredicateSpec("atr_contraction_10_60", "<=", 0.9, "supply_contraction_mid", "kline_supply"),
            PredicateSpec("price_impact_eff_3d", ">=", 0.5, "demand_efficiency", "kline_demand"),
        ],
        lifecycle_status="ACTIVE",
        bayesian_ledger=BayesianLedger(prior_p0=0.25, oos_n=80, oos_k=32, posterior_lower=0.31),
    )
    repo.save([h1])

    # Rolling re-mine produces a duplicate of h1 (as CANDIDATE with oos_n=0) plus one brand new h2
    h1_dup = StrategyHypothesis.from_dict(h1.to_dict())
    h1_dup.lifecycle_status = "CANDIDATE"
    h1_dup.bayesian_ledger = BayesianLedger(prior_p0=0.25, oos_n=0, oos_k=0)

    h2 = StrategyHypothesis(
        hypothesis_id="HYP_E05_IND_222222",
        observer_mode="early_5d",
        track="short_capital",
        niche="STRONG_INDUSTRY",
        title="新候选假设",
        conditions=[
            PredicateSpec("trapped_chip_ratio_60d", "<=", 0.3, "supply_position_cluster", "kline_supply"),
            PredicateSpec("turn_level_5d", "between", [2.5, 12.0], "liquidity_activity", "kline_demand"),
        ],
        lifecycle_status="CANDIDATE",
    )

    stats = repo.merge_new_candidates([h1_dup, h2], as_of_date="2020-01-01")
    assert stats == {"added": 1, "skipped_duplicates": 1, "blocked_anti_patterns": 0, "total_pool_size": 2}

    loaded = {h.hypothesis_id: h for h in repo.load()}
    assert loaded["HYP_T10_ALL_111111"].lifecycle_status == "TIER_A"
    assert loaded["HYP_T10_ALL_111111"].bayesian_ledger.oos_n == 80
    assert loaded["HYP_E05_IND_222222"].lifecycle_status == "TIER_C"

    # Anti-Pattern Archive blocking: RETIRED signature is blocked until retired_until expires
    h_ret = loaded["HYP_E05_IND_222222"]
    h_ret.lifecycle_status = "RETIRED"
    h_ret.retired_until = "2021-06-01"
    repo.save(list(loaded.values()))

    h2_retry = StrategyHypothesis.from_dict(h2.to_dict())
    st_blk = repo.merge_new_candidates([h2_retry], as_of_date="2020-12-01")
    assert st_blk["blocked_anti_patterns"] == 1 and st_blk["added"] == 0

    # After ban expires, same signature can re-enter TIER_C fresh
    st_exp = repo.merge_new_candidates([h2_retry], as_of_date="2021-07-01")
    assert st_exp["blocked_anti_patterns"] == 0 and st_exp["added"] == 1
    reloaded = {h.hypothesis_id: h for h in repo.load()}
    assert reloaded["HYP_E05_IND_222222"].lifecycle_status == "TIER_C"

    # Human prototype enters cleanly in TIER_C
    hum = repo.add_human_prototype(
        title="人工缩量锁仓原型",
        observer_mode="trend_10d",
        conditions=[
            PredicateSpec("atr_contraction_10_60", "<=", 0.80, "supply_contraction_mid", "kline_supply"),
            PredicateSpec("price_impact_eff_3d", ">=", 0.40, "demand_efficiency", "kline_demand"),
        ],
        as_of_date="2021-07-02",
    )
    assert hum.lifecycle_status == "TIER_C" and hum.source_type == "HUMAN_PROTOTYPE"
