"""Unit tests for Tongdaxin binary .day parser, xdxr ex-right calculator, and TDX+AkShare compatibility."""

from __future__ import annotations

import struct

import numpy as np
import pandas as pd
import pytest

from stock_sd.data.tdx_utils import (
    compute_adjust_factors_and_shares_from_xdxr,
    is_tdx_a_share_code,
    is_tdx_index_code,
    parse_tdx_day_bytes,
)


def test_tdx_code_filters_cover_main_chinext_star_bse_and_indices() -> None:
    assert is_tdx_a_share_code("sh", "600000") is True
    assert is_tdx_a_share_code("sh", "688981") is True
    assert is_tdx_a_share_code("sz", "000001") is True
    assert is_tdx_a_share_code("sz", "302132") is True
    assert is_tdx_a_share_code("bj", "430047") is True
    assert is_tdx_a_share_code("bj", "920001") is True
    assert is_tdx_a_share_code("sh", "000300") is False
    assert is_tdx_index_code("sh", "000300") is True
    assert is_tdx_index_code("sz", "399006") is True
    assert is_tdx_index_code("bj", "899050") is True


def test_parse_tdx_day_bytes_auto_calibrates_volume_and_sanitizes_ohlc() -> None:
    # Pack 2 synthetic 32-byte records where vol is stored in shares (10_000_000 shares @ 10.00 = 1e8 RMB)
    rec1 = struct.pack("<IIIIIfII", 20261210, 1000, 1020, 990, 1010, 101_000_000.0, 10_000_000, 0)
    rec2 = struct.pack("<IIIIIfII", 20261211, 1010, 1050, 1000, 1040, 156_000_000.0, 15_000_000, 0)
    df = parse_tdx_day_bytes(rec1 + rec2, code="sh.600000", min_date_int=20260101, is_index=False)
    assert len(df) == 2
    assert df.iloc[0]["date"] == "2026-12-10"
    assert df.iloc[0]["close"] == pytest.approx(10.10)
    assert df.iloc[0]["volume"] == 10_000_000

    # Pack 2 synthetic records where vol is stored in 100-share lots (100_000 lots -> auto-scaled to 10_000_000 shares!)
    rec_lot = struct.pack("<IIIIIfII", 20261210, 1000, 1020, 990, 1010, 101_000_000.0, 100_000, 0)
    df_lot = parse_tdx_day_bytes(rec_lot, code="sh.600000", min_date_int=20260101, is_index=False)
    assert df_lot.iloc[0]["volume"] == 10_000_000


def test_xdxr_ex_right_math_matches_real_sz000001_ground_truth() -> None:
    # Real ground truth verified against Baostock on sz.000001 ex-dividend 2026-09-24:
    # 2026-09-23 close = 11.60; 2026-09-24 fenhong = 2.49 (per 10 shares = 0.249/share)
    # -> exact exchange preclose = round_half_up(11.60 - 0.249, 2) = 11.35!
    # -> step_factor = 11.60 / 11.35 ~= 1.0220264
    bars = pd.DataFrame(
        {
            "date": ["2026-09-23", "2026-09-24"],
            "code": ["sz.000001", "sz.000001"],
            "open": [11.70, 11.35],
            "high": [11.75, 11.40],
            "low": [11.55, 11.25],
            "close": [11.60, 11.30],
            "volume": [100_000_000, 120_000_000],
            "amount": [1_160_000_000.0, 1_356_000_000.0],
        }
    )
    raw_xdxr = pd.DataFrame(
        [
            {
                "code": "sz.000001", "year": 2026, "month": 6, "day": 30, "category": 5,
                "fenhong": np.nan, "peigujia": np.nan, "songzhuangu": np.nan, "peigu": np.nan,
                "suogu": np.nan, "panhouliutong": 1_940_568.5, "houzongguben": 1_940_591.875,
            },
            {
                "code": "sz.000001", "year": 2026, "month": 9, "day": 24, "category": 1,
                "fenhong": 2.49, "peigujia": 0.0, "songzhuangu": 0.0, "peigu": 0.0,
                "suogu": np.nan, "panhouliutong": np.nan, "houzongguben": np.nan,
            },
        ]
    )
    out_bars, af_df, div_df = compute_adjust_factors_and_shares_from_xdxr(bars, raw_xdxr)

    assert out_bars.iloc[1]["preclose"] == pytest.approx(11.35)
    assert out_bars.iloc[1]["pct_chg"] == pytest.approx((11.30 / 11.35 - 1.0) * 100.0, rel=1e-5)
    assert out_bars.iloc[1]["float_shares_pit"] == pytest.approx(19_405_685_000.0)
    assert out_bars.iloc[1]["turn"] == pytest.approx(120_000_000 / 19_405_685_000.0 * 100.0, rel=1e-5)

    assert len(af_df) == 2
    assert af_df.iloc[1]["back_adjust_factor"] == pytest.approx(11.60 / 11.35, rel=1e-6)
    assert len(div_df) == 1
