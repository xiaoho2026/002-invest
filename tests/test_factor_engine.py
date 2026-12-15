"""Anti-lookahead causal invariance, split invariance, chip physics, and orthogonality tests for FactorEngineOp."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from stock_sd.factors.engine import compute_single_stock_timeseries_factors
from stock_sd.factors.registry import FactorRegistry, compute_spearman_orthogonality_report


def _make_synthetic_stock(n: int = 120, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2022-01-04", periods=n)
    rets = rng.normal(0.001, 0.02, size=n)
    close = 10.0 * np.cumprod(1.0 + rets)
    preclose = np.concatenate([[10.0], close[:-1]])
    open_p = preclose * (1.0 + rng.normal(0.0, 0.005, size=n))
    high_p = np.maximum(open_p, close) * (1.0 + rng.uniform(0.001, 0.02, size=n))
    low_p = np.minimum(open_p, close) * (1.0 - rng.uniform(0.001, 0.02, size=n))
    vol = rng.integers(1_000_000, 10_000_000, size=n).astype(np.float64)
    amt = vol * close
    turn = vol / 200_000_000.0 * 100.0

    return pd.DataFrame(
        {
            "date": dates.date,
            "code": "sh.600000",
            "board": "MAIN",
            "open": open_p,
            "high": high_p,
            "low": low_p,
            "close": close,
            "preclose": preclose,
            "volume": vol,
            "amount": amt,
            "turn": turn,
            "pct_chg": (close / preclose - 1.0) * 100.0,
            "cum_adj_factor": np.ones(n, dtype=np.float64),
            "circ_mcap": close * 200_000_000.0,
            "pb_mrq": close / 5.0,
            "is_st": False,
            "is_limit_up_close": False,
            "is_tradable_universe": True,
        }
    )


def test_strict_causal_invariance_zero_future_leakage() -> None:
    """Perturbing all rows strictly after day t=90 MUST NOT change ANY factor on days 0..90."""
    df_base = _make_synthetic_stock(120)
    f_base = compute_single_stock_timeseries_factors(df_base)

    df_shock = df_base.copy()
    # Massive future explosion after day 90
    for col in ["open", "high", "low", "close", "preclose", "pb_mrq", "circ_mcap"]:
        df_shock.loc[91:, col] *= 15.0
    df_shock.loc[91:, "amount"] *= 500.0
    df_shock.loc[91:, "turn"] *= 20.0
    f_shock = compute_single_stock_timeseries_factors(df_shock)

    num_cols = [c for c in f_base.columns if pd.api.types.is_numeric_dtype(f_base[c])]
    for col in num_cols:
        a = f_base.loc[:90, col].to_numpy(dtype=np.float64)
        b = f_shock.loc[:90, col].to_numpy(dtype=np.float64)
        np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-12, equal_nan=True, err_msg=f"Future leak in {col}!")


def test_split_invariance_on_scale_invariant_factors() -> None:
    """A 2-for-1 stock split on day 95 (raw prices / 2, cum_adj_factor * 2) must leave scale-invariant factors unchanged."""
    df_plain = _make_synthetic_stock(110)
    df_split = df_plain.copy()
    for col in ["open", "high", "low", "close", "preclose"]:
        df_split.loc[95:, col] /= 2.0
    df_split.loc[95:, "volume"] *= 2.0
    df_split.loc[95:, "cum_adj_factor"] *= 2.0

    f_plain = compute_single_stock_timeseries_factors(df_plain)
    f_split = compute_single_stock_timeseries_factors(df_split)

    invariant_cols = [
        "trapped_chip_ratio_60d", "dist_high_60d", "atr_contraction_10_60",
        "atr_contraction_5_20", "ma_struct_20_60", "ma60_slope_10d",
        "vwap_dev_20d", "bias_atr_20d", "ret_5d_atr",
        "vol_accel_3_20", "vol_ratio_20d", "money_flow_persist_5d",
        "up_down_vol_ratio_10d", "price_impact_eff_3d", "bar_close_pos",
        "upper_shadow_pressure",
    ]
    for col in invariant_cols:
        np.testing.assert_allclose(
            f_plain[col].to_numpy(dtype=np.float64),
            f_split[col].to_numpy(dtype=np.float64),
            rtol=1e-9,
            atol=1e-9,
            equal_nan=True,
            err_msg=f"Split distortion in {col}!",
        )


def test_trapped_chip_ratio_physical_extremes() -> None:
    df = _make_synthetic_stock(70)
    # Force flat base at 10.0 for days 0..60, then clean breakout to 12.0 on day 61 -> trapped == 0.0
    for col in ["open", "high", "low", "close", "preclose"]:
        df.loc[:60, col] = 10.0
    df.loc[:60, "amount"] = df.loc[:60, "volume"] * 10.0
    df.loc[61, ["open", "high", "low", "close"]] = 12.0
    df.loc[61, "amount"] = df.loc[61, "volume"] * 12.0
    # Then crash to 8.0 on day 62 -> all 60 prior chips (at 10.0 and 12.0) are overhead -> trapped == 1.0
    df.loc[62, ["open", "high", "low", "close"]] = 8.0
    df.loc[62, "amount"] = df.loc[62, "volume"] * 8.0

    res = compute_single_stock_timeseries_factors(df)
    assert res.loc[61, "trapped_chip_ratio_60d"] == pytest.approx(0.0)
    assert res.loc[62, "trapped_chip_ratio_60d"] == pytest.approx(1.0)


def test_factor_registry_and_spearman_orthogonality_detector() -> None:
    reg = FactorRegistry.from_yaml()
    assert reg.is_orthogonal_combination(["trapped_chip_ratio_60d", "dist_high_60d"]) is False
    assert reg.is_orthogonal_combination(["trapped_chip_ratio_60d", "money_flow_persist_5d", "pb_pct_3y", "m1_m2_spread"]) is True

    rng = np.random.default_rng(7)
    x = rng.normal(size=500)
    df = pd.DataFrame({"f1": x, "f2": x * 2.0 + rng.normal(0, 0.1, size=500), "f3": rng.normal(size=500)})
    rep = compute_spearman_orthogonality_report(df, ["f1", "f2", "f3"], threshold=0.70)
    assert len(rep["high_corr_pairs"]) == 1
    assert {rep["high_corr_pairs"][0]["factor_a"], rep["high_corr_pairs"][0]["factor_b"]} == {"f1", "f2"}
