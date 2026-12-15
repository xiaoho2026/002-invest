"""Anti-cheat and domain invariant unit tests for StrongStockAttributionOp."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from stock_sd.attribution.labeling import (
    TrackLabelConfig,
    deduplicate_waves_fast,
    label_single_stock_track,
)
from stock_sd.attribution.miner import is_valid_kline_sd_combination
from stock_sd.attribution.stats import beta_binomial_posterior, beta_ppf, kmeans_plus_plus
from stock_sd.attribution.strong_stock_op import AttributionConfig, StrongStockAttributionOp
from stock_sd.data.config import DataConfig
from stock_sd.factors.registry import FactorRegistry


def test_exact_beta_ppf_and_posterior_shrinkage() -> None:
    # Analytical closed forms: Beta(1,1) = Uniform(0,1); Beta(2,1) CDF = x^2 -> ppf(q)=sqrt(q)
    assert abs(beta_ppf(0.05, 1.0, 1.0) - 0.05) < 1e-6
    assert abs(beta_ppf(0.25, 2.0, 1.0) - 0.5) < 1e-6
    assert abs(beta_ppf(0.50, 5.0, 5.0) - 0.5) < 1e-6

    # Small sample 5/5=100% must shrink sharply under prior_p0=0.20, M=30
    small = beta_binomial_posterior(k=5, n=5, prior_p0=0.20, prior_m=30.0)
    assert small["raw_rate"] == 1.0
    assert abs(small["posterior_mean"] - (5 + 6) / 35.0) < 1e-3
    assert small["posterior_lower"] < small["posterior_mean"]

    # Large sample dominates prior
    large = beta_binomial_posterior(k=200, n=500, prior_p0=0.20, prior_m=30.0)
    assert large["posterior_lower"] > 0.34


def test_triple_barrier_t_plus_1_gap_down_and_limit_down_deferral() -> None:
    cfg = TrackLabelConfig(
        track="short_capital",
        horizon_days=6,
        target_gain=0.15,
        stop_loss=0.06,
        cooldown_days=5,
        round_trip_cost=0.003,
    )
    # 12 trading days: index 0 is T0, index 1 is T0+1 entry (open=10.0)
    dates = pd.date_range("2020-01-02", periods=12, freq="B").to_numpy(dtype="datetime64[ns]")
    n = len(dates)
    adj_open = np.full(n, 10.0)
    adj_high = np.full(n, 10.2)
    adj_low = np.full(n, 9.8)
    adj_close = np.full(n, 10.0)
    is_susp = np.zeros(n, dtype=bool)
    is_open_lu = np.zeros(n, dtype=bool)
    is_ow_lu = np.zeros(n, dtype=bool)
    is_open_ld = np.zeros(n, dtype=bool)
    is_ow_ld = np.zeros(n, dtype=bool)

    # Case 1 (T0=0, entry at idx 1 open=10.0):
    # On entry day idx 1 itself, intraday spikes to +20% (12.0) and dips to -10% (9.0).
    # Strict T+1 lock MUST ignore idx 1 intraday exit and evaluate starting idx 2!
    adj_high[1] = 12.0
    adj_low[1] = 9.0
    # On idx 3, hits +15% (11.5) cleanly -> TP wins!
    adj_high[3] = 11.6

    # Case 2 (T0=2, entry at idx 3 open=10.0):
    # On idx 4, BOTH low <= 9.4 (-6%) AND high >= 11.5 (+15%) occur on same bar -> conservative SL wins!
    adj_open[3] = 10.0
    adj_low[4] = 9.3
    adj_high[4] = 11.8

    # Case 3 (T0=3, entry at idx 4 open=10.0):
    # On idx 5, gap down open at 8.8 (-12%) AND one-word limit-down -> MUST defer to idx 6 open=8.2!
    adj_open[4] = 10.0
    adj_open[5] = 8.8
    adj_high[5] = 8.8
    adj_low[5] = 8.8
    adj_close[5] = 8.8
    is_ow_ld[5] = True
    is_open_ld[5] = True
    adj_open[6] = 8.2
    adj_close[6] = 8.3

    # Case 4 (T0=4, entry at idx 5 is open limit-up -> unbuyable!)
    # (Wait idx 5 is limit-down above; test T0=5 where entry idx 6 is open_limit_up)
    is_open_lu[6] = True

    y, out, net_ret, hd = label_single_stock_track(
        dates, adj_open, adj_high, adj_low, adj_close, is_susp, is_open_lu, is_ow_lu, is_open_ld, is_ow_ld, cfg
    )

    # Verify Case 1: T+1 ignored day 1 spike/plunge, took profit on day 3 (hold_days = 3 - 1 = 2)
    assert y[0] == 1 and out[0] == 1
    assert abs(float(net_ret[0]) - (0.15 - 0.003)) < 1e-4
    assert hd[0] == 2

    # Verify Case 2: Same-bar dual touch -> conservative SL wins
    assert y[2] == 0 and out[2] == 0
    assert abs(float(net_ret[2]) - (-0.06 - 0.003)) < 1e-4

    # Verify Case 3: One-word limit-down deferred from idx 5 to idx 6 open=8.2 (-18% - 0.3%)
    assert y[3] == 0 and out[3] == 0
    assert abs(float(net_ret[3]) - (8.2 / 10.0 - 1.0 - 0.003)) < 1e-4

    # Verify Case 4: T0=5 entry at idx 6 open_limit_up -> unbuyable (-1)
    assert y[5] == -1 and out[5] == -1

    # Verify trailing censoring: indices >= n - horizon (= 6..11) MUST be -1 (zero peeking past end_date)
    assert np.all(y[n - cfg.horizon_days :] == -1)


def test_wave_deduplication_cooldown() -> None:
    # Stock 0 hits at seq [1, 3, 5, 22, 25]; Stock 1 hits at seq [2, 4]
    stock_ids = np.array([0, 0, 0, 0, 0, 1, 1], dtype=np.int32)
    stock_seq = np.array([1, 3, 5, 22, 25, 2, 4], dtype=np.int32)
    hits = np.arange(len(stock_ids), dtype=np.int64)
    kept = deduplicate_waves_fast(hits, stock_ids, stock_seq, cooldown=20)
    # Stock 0 keeps idx 0 (seq=1) and idx 3 (seq=22); Stock 1 keeps idx 5 (seq=2)
    assert kept.tolist() == [0, 3, 5]


def test_kline_supply_demand_and_orthogonality_hard_gate() -> None:
    reg = FactorRegistry.from_yaml()
    # Pure fundamental/valuation -> REJECTED (missing K-line supply & demand)
    assert not is_valid_kline_sd_combination(["profit_yoy_pit", "pb_pct_3y"], reg)
    # K-line supply only -> REJECTED (missing K-line capital/demand)
    assert not is_valid_kline_sd_combination(["trapped_chip_ratio_60d", "atr_contraction_10_60"], reg)
    # K-line demand only -> REJECTED (missing K-line supply/structure)
    assert not is_valid_kline_sd_combination(["vol_accel_3_20", "money_flow_persist_5d"], reg)
    # Collinear same-cluster supply pair -> REJECTED
    assert not is_valid_kline_sd_combination(["trapped_chip_ratio_60d", "dist_high_60d", "vol_accel_3_20"], reg)
    # Valid 2-factor K-line Supply x K-line Demand -> ACCEPTED
    assert is_valid_kline_sd_combination(["trapped_chip_ratio_60d", "up_down_vol_ratio_10d"], reg)
    # Valid 3-factor K-line Supply x K-line Demand x Valuation -> ACCEPTED
    assert is_valid_kline_sd_combination(["trapped_chip_ratio_60d", "up_down_vol_ratio_10d", "pb_pct_3y"], reg)


def test_oos_2023_leakage_guard_and_kmeans_determinism() -> None:
    cfg = DataConfig.from_yaml()
    op = StrongStockAttributionOp(cfg, attr_cfg=AttributionConfig(end_date="2023-06-30"))
    with pytest.raises(ValueError, match="OOS Leakage Guard"):
        op._load_sealed_training_panel()

    rng = np.random.default_rng(7)
    X = np.vstack([rng.normal(0, 0.3, (30, 3)), rng.normal(4, 0.3, (20, 3))])
    l1, c1, _ = kmeans_plus_plus(X, k=2, seed=42)
    l2, c2, _ = kmeans_plus_plus(X, k=2, seed=42)
    assert np.array_equal(l1, l2)
    assert np.allclose(c1, c2)
    assert int((l1 == 0).sum()) == 30 and int((l1 == 1).sum()) == 20
