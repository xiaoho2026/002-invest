"""Unit tests for A-share microstructure rules, 6-gate QA, and zero-lookahead PitDataReader."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from stock_sd.data.config import DataConfig, QualityGateConfig, StorageConfig
from stock_sd.data.microstructure import (
    classify_security_board,
    compute_price_limits_vectorized,
    enrich_annual_bars,
)
from stock_sd.data.quality_gate import DataQualityError, DataQualityGate, atomic_write_parquet
from stock_sd.data.reader import PitDataReader


def test_board_classification_covers_302_and_688() -> None:
    assert classify_security_board("sh.600000", "1") == "MAIN"
    assert classify_security_board("sz.000001", "1") == "MAIN"
    assert classify_security_board("sz.002594", "1") == "MAIN"
    assert classify_security_board("sz.300750", "1") == "CHINEXT"
    assert classify_security_board("sz.301234", "1") == "CHINEXT"
    assert classify_security_board("sz.302132", "1") == "CHINEXT"
    assert classify_security_board("sh.688981", "1") == "STAR"
    assert classify_security_board("sh.000300", "2") == "INDEX"
    assert classify_security_board("sh.510300", "5") == "ETF"


def test_price_limits_half_up_rounding_and_regime_transitions() -> None:
    # Test banker's rounding trap: 11.35 * 1.10 = 12.485 -> must be 12.49 (HALF_UP), NOT 12.48!
    # Also test ChiNext pre/post 2020-08-24 and ChiNext ST post-reform (still 20%) vs Main Board ST (5%)
    df = pd.DataFrame(
        {
            "date_str": [
                "2024-05-10",  # Main normal: 11.35 * 1.10 = 12.485 -> 12.49
                "2024-05-10",  # Main ST: 10.10 * 1.05 = 10.605 -> 10.61
                "2020-08-21",  # ChiNext pre-reform normal: 10%
                "2020-08-21",  # ChiNext pre-reform ST: 5%
                "2020-08-24",  # ChiNext post-reform normal: 20%
                "2024-05-10",  # ChiNext post-reform ST: STILL 20%!
                "2024-05-10",  # STAR ST: 20%
                "2024-05-10",  # Registration IPO day 2 (no regular limit)
            ],
            "board": ["MAIN", "MAIN", "CHINEXT", "CHINEXT", "CHINEXT", "CHINEXT", "STAR", "MAIN"],
            "preclose": [11.35, 10.10, 20.00, 20.00, 20.00, 20.00, 50.00, 30.00],
            "is_st": [False, True, False, True, False, True, True, False],
            "ipo_date_str": [
                "2010-01-01",
                "2010-01-01",
                "2015-01-01",
                "2015-01-01",
                "2015-01-01",
                "2015-01-01",
                "2020-01-01",
                "2024-05-08",
            ],
            "days_since_ipo": [5000, 5000, 2000, 2000, 2003, 3400, 1500, 2],
        }
    )
    pct, up, dn = compute_price_limits_vectorized(df)

    assert pct[0] == pytest.approx(0.10)
    assert up[0] == pytest.approx(12.49)
    assert dn[0] == pytest.approx(10.22)  # 11.35 * 0.90 = 10.215 -> 10.22

    assert pct[1] == pytest.approx(0.05)
    assert up[1] == pytest.approx(10.61)  # 10.10 * 1.05 = 10.605 -> 10.61

    assert pct[2] == pytest.approx(0.10)
    assert pct[3] == pytest.approx(0.05)
    assert pct[4] == pytest.approx(0.20)
    assert pct[5] == pytest.approx(0.20)
    assert pct[6] == pytest.approx(0.20)
    assert np.isnan(pct[7]) and np.isnan(up[7]) and np.isnan(dn[7])


def test_pit_reader_zero_future_dividend_and_financial_leakage(tmp_path: Path) -> None:
    cfg = DataConfig(
        project_root=tmp_path,
        storage=StorageConfig(data_root=tmp_path / "data_store", staging_root=tmp_path / "staging"),
        quality_gate=QualityGateConfig(
            min_daily_stocks_2015_2018=1,
            min_daily_stocks_2019_2021=1,
            min_daily_stocks_2022_plus=1,
            min_market_turnover_rmb=1000.0,
        ),
    )
    root = cfg.storage.data_root

    sec = pd.DataFrame(
        {
            "code": ["sh.600000"],
            "board": ["MAIN"],
            "ipo_date": [pd.to_datetime("1999-11-10").date()],
            "out_date": [None],
            "security_type": ["1"],
            "status": ["1"],
        }
    )
    # 2-for-1 split on 2024-06-11: back_adjust_factor doubles from 2.0 -> 4.0
    af = pd.DataFrame(
        {
            "code": ["sh.600000", "sh.600000"],
            "divid_operate_date": [pd.to_datetime("1999-11-10").date(), pd.to_datetime("2024-06-11").date()],
            "fore_adjust_factor": [0.5, 1.0],
            "back_adjust_factor": [2.0, 4.0],
            "adjust_factor": [2.0, 2.0],
        }
    )

    raw_bars = pd.DataFrame(
        {
            "date": ["2024-06-07", "2024-06-11"],
            "code": ["sh.600000", "sh.600000"],
            "open": ["19.80", "10.10"],
            "high": ["22.00", "11.00"],  # 2024-06-11 limit_up = 10.00 * 1.10 = 11.00; touch high=11.00, close=10.50 -> failed limit up!
            "low": ["19.50", "10.00"],
            "close": ["20.00", "10.50"],
            "preclose": ["19.80", "10.00"],
            "volume": ["10000000", "25000000"],
            "amount": ["200000000", "260000000"],
            "turn": ["1.0000", "1.2500"],
            "tradestatus": ["1", "1"],
            "pctChg": ["1.0101", "5.0000"],
            "peTTM": ["6.5", "6.8"],
            "pbMRQ": ["0.5", "0.52"],
            "psTTM": ["1.8", "1.9"],
            "pcfNcfTTM": ["4.0", "4.2"],
            "isST": ["0", "0"],
        }
    )
    enriched, _ = enrich_annual_bars(raw_bars, sec, af)
    qa = DataQualityGate(cfg)
    qa.validate_daily_bars_partition(enriched, year=2024, expected_trade_dates={"2024-06-07", "2024-06-11"})
    atomic_write_parquet(enriched, root / "bars" / "bars_2024.parquet")

    # Verify failed_limit_up ("炸板") detection on 2024-06-11
    row_0611 = enriched.loc[enriched["date"].astype(str) == "2024-06-11"].iloc[0]
    assert bool(row_0611["is_failed_limit_up"]) is True
    assert bool(row_0611["is_limit_up_close"]) is False

    reader = PitDataReader(cfg)

    # 1. Query BEFORE split (as_of_date = 2024-06-07): MUST NOT know about 2024-06-11 split!
    before_split = reader.get_daily_bars("2024-06-01", as_of_date="2024-06-07", adjust="qfq_as_of")
    assert len(before_split) == 1
    assert before_split.iloc[0]["close_adj"] == pytest.approx(20.00)

    # 2. Query ON split day (as_of_date = 2024-06-11): 2024-06-07 dynamically adjusts to 10.00, 2024-06-11 is 10.50 (+5%)
    on_split = reader.get_daily_bars("2024-06-01", as_of_date="2024-06-11", adjust="qfq_as_of")
    assert len(on_split) == 2
    assert on_split.iloc[0]["close_adj"] == pytest.approx(10.00)
    assert on_split.iloc[1]["close_adj"] == pytest.approx(10.50)

    # 3. PIT Financials anti-lookahead check: Q3 stat_date=2024-09-30 published on 2024-10-30
    fin = pd.DataFrame(
        {
            "code": ["sh.600000", "sh.600000"],
            "stat_date": [pd.to_datetime("2024-06-30").date(), pd.to_datetime("2024-09-30").date()],
            "pub_date": [pd.to_datetime("2024-08-28").date(), pd.to_datetime("2024-10-30").date()],
            "effective_trade_date": [pd.to_datetime("2024-08-28").date(), pd.to_datetime("2024-10-30").date()],
            "YOYPNI": [0.12, 0.26],
        }
    )
    atomic_write_parquet(fin, root / "financials" / "pit_financials.parquet")

    fin_oct15 = reader.get_pit_financials(as_of_date="2024-10-15")
    assert len(fin_oct15) == 1
    assert str(fin_oct15.iloc[0]["stat_date"])[:10] == "2024-06-30"
    assert fin_oct15.iloc[0]["YOYPNI"] == pytest.approx(0.12)

    fin_oct30 = reader.get_pit_financials(as_of_date="2024-10-30")
    assert len(fin_oct30) == 1
    assert str(fin_oct30.iloc[0]["stat_date"])[:10] == "2024-09-30"
    assert fin_oct30.iloc[0]["YOYPNI"] == pytest.approx(0.26)


def test_quality_gate_rejects_truncated_cross_section(tmp_path: Path) -> None:
    cfg = DataConfig(
        project_root=tmp_path,
        storage=StorageConfig(data_root=tmp_path / "ds", staging_root=tmp_path / "st"),
    )
    qa = DataQualityGate(cfg)
    tiny_df = pd.DataFrame(
        {
            "date": [pd.to_datetime("2024-06-07").date()],
            "code": ["sh.600000"],
            "open": [10.0],
            "high": [10.5],
            "low": [9.9],
            "close": [10.2],
            "amount": [500_000_000_000.0],
            "cum_adj_factor": [1.0],
            "is_suspended": [False],
        }
    )
    with pytest.raises(DataQualityError, match="Cross-sectional stock count below threshold"):
        qa.validate_daily_bars_partition(tiny_df, year=2024)


def test_fast_fail_on_10001011_blacklist_without_retry_hammering(monkeypatch: pytest.MonkeyPatch) -> None:
    import stock_sd.data.baostock_workers as bw

    calls = 0

    class DummyLoginResp:
        error_code = "10001011"
        error_msg = "黑名单用户，请与管理员联系"

    def fake_login():
        nonlocal calls
        calls += 1
        return DummyLoginResp()

    monkeypatch.setattr(bw, "_WORKER_LOGGED_IN", False)
    monkeypatch.setattr(bw.bs, "login", fake_login)

    with pytest.raises(bw.BaostockRateLimitBlockError, match="10001011"):
        bw.init_bs_worker(max_retries=4, backoff_sec=0.01, request_interval_sec=0.0)

    # Must circuit-break on the very first 10001011 response without hammering retries!
    assert calls == 1


def test_full_bootstrap_and_daily_incremental_update_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import stock_sd.data.baostock_workers as bw
    import stock_sd.data.sync_engine as se
    from stock_sd.data.config import BaostockConfig, HistoryRangeConfig
    from stock_sd.data.sync_engine import BaostockSyncEngine

    published_max_date = "2026-12-10"

    def fake_init(*_args, **_kwargs) -> None:
        return None

    def fake_logout() -> None:
        return None

    def fake_query(method_name: str, **kwargs):
        if method_name == "query_trade_dates":
            return (
                ["calendar_date", "is_trading_day"],
                [
                    ["2026-12-09", "1"],
                    ["2026-12-10", "1"],
                    ["2026-12-11", "1"],
                    ["2026-12-12", "0"],
                    ["2026-12-13", "0"],
                ],
            )
        if method_name == "query_stock_basic":
            return (
                ["code", "code_name", "ipoDate", "outDate", "type", "status"],
                [
                    ["sh.600000", "浦发银行", "1999-11-10", "", "1", "1"],
                    ["sz.302132", "中航成飞", "2010-08-27", "", "1", "1"],
                    ["sh.600069", "退市银鸽", "1997-04-30", "2020-08-27", "1", "0"],
                    ["sh.000001", "上证综合指数", "1991-07-15", "", "2", "1"],
                ],
            )
        if method_name == "query_daily_history_k_AStock":
            d = kwargs["date"]
            if d > published_max_date:
                return (bw.DAILY_ASTOCK_FIELDS, [])
            if d == "2026-12-11":
                # Simulate 2-for-1 split on sh.600000 on 2026-12-11 (preclose=5.00 vs prev close=10.00)
                return (
                    bw.DAILY_ASTOCK_FIELDS,
                    [
                        ["2026-12-11", "sh.600000", "5.05", "5.50", "5.00", "5.50", "5.00", "40000000", "215000000", "3", "2.0000", "1", "10.0000", "6.8", "0.5", "1.9", "4.5", "0"],
                        ["2026-12-11", "sz.302132", "51.00", "53.00", "50.50", "52.00", "50.00", "10000000", "515000000", "3", "1.5000", "1", "4.0000", "50.0", "5.0", "3.0", "12.0", "0"],
                    ],
                )
            return (
                bw.DAILY_ASTOCK_FIELDS,
                [
                    [d, "sh.600000", "9.90", "10.10", "9.85", "10.00", "9.90", "20000000", "200000000", "3", "2.0000", "1", "1.0101", "6.5", "0.48", "1.8", "4.2", "0"],
                    [d, "sz.302132", "49.50", "50.50", "49.00", "50.00", "49.50", "10000000", "500000000", "3", "1.5000", "1", "1.0101", "48.0", "4.8", "2.9", "11.5", "0"],
                ],
            )
        if method_name == "query_daily_adjust_factor":
            if kwargs["date"] == "2026-12-11":
                return (
                    ["code", "dividOperateDate", "foreAdjustFactor", "backAdjustFactor", "adjustFactor"],
                    [["sh.600000", "2026-12-11", "1.0", "4.0", "2.0"]],
                )
            return (["code", "dividOperateDate", "foreAdjustFactor", "backAdjustFactor", "adjustFactor"], [])
        if method_name == "query_adjust_factor":
            code = kwargs["code"]
            if code == "sh.600000":
                rows = [["sh.600000", "1999-11-10", "0.5", "2.0", "2.0"]]
                if published_max_date >= "2026-12-11":
                    rows.append(["sh.600000", "2026-12-11", "1.0", "4.0", "2.0"])
                return (["code", "dividOperateDate", "foreAdjustFactor", "backAdjustFactor", "adjustFactor"], rows)
            return (["code", "dividOperateDate", "foreAdjustFactor", "backAdjustFactor", "adjustFactor"], [[code, "2010-08-27", "1.0", "1.0", "1.0"]])
        if method_name == "query_performance_express_report":
            return (
                ["code", "performanceExpPubDate", "performanceExpStatDate", "performanceExpUpdateDate",
                 "performanceExpressTotalAsset", "performanceExpressNetAsset", "performanceExpressEPSChgPct",
                 "performanceExpressROEWa", "performanceExpressEPSDiluted", "performanceExpressGRYOY", "performanceExpressOPYOY"],
                [["sh.600000", "2026-01-25", "2025-12-31", "2026-01-25", "9000000000", "700000000", "0.15", "11.2", "1.6", "0.10", "0.14"]],
            )
        if method_name == "query_forecast_report":
            return (
                ["code", "profitForcastExpPubDate", "profitForcastExpStatDate", "profitForcastType",
                 "profitForcastAbstract", "profitForcastChgPctUp", "profitForcastChgPctDwn"],
                [["sz.302132", "2026-10-15", "2026-09-30", "预增", "业绩大幅增长", "60.0", "40.0"]],
            )
        if method_name == "query_history_k_data_plus":
            sd, ed = kwargs["start_date"], kwargs["end_date"]
            all_d = [d for d in ["2026-12-09", "2026-12-10", "2026-12-11"] if sd <= d <= ed and d <= published_max_date]
            return (
                ["date", "code", "open", "high", "low", "close", "preclose", "volume", "amount", "pctChg"],
                [[d, kwargs["code"], "3400.0", "3420.0", "3390.0", "3410.0", "3395.0", "300000000", "400000000000", "0.44"] for d in all_d],
            )
        if method_name == "query_stock_industry":
            return (
                ["updateDate", "code", "code_name", "industry", "industryClassification"],
                [
                    ["2026-12-07", "sh.600000", "浦发银行", "J66货币金融服务", "证监会行业分类"],
                    ["2026-12-07", "sz.302132", "中航成飞", "C37铁路、船舶、航空航天和其他运输设备制造业", "证监会行业分类"],
                ],
            )
        if method_name in ("query_sz50_stocks", "query_hs300_stocks", "query_zz500_stocks"):
            return (["updateDate", "code", "code_name"], [["2026-12-01", "sh.600000", "浦发银行"]])
        if method_name.startswith("query_money_supply") or method_name.endswith("_rate_data") or "reserve_ratio" in method_name:
            return (["statDate", "val"], [["2026-11", "8.5"]])
        if method_name == "query_dividend_data":
            return (
                ["code", "dividPreNoticeDate", "dividAgmPumDate", "dividPlanAnnounceDate",
                 "dividPlanDate", "dividRegistDate", "dividOperateDate", "dividPayDate",
                 "dividStockMarketDate", "dividCashPsBeforeTax", "dividCashPsAfterTax",
                 "dividStocksPs", "dividCashStock", "dividReserveToStockPs"],
                [],
            )
        if method_name in ("query_profit_data", "query_growth_data"):
            spec_cols = bw.QUARTERLY_TABLE_SPECS["profit" if "profit" in method_name else "growth"][1]
            vals = [kwargs["code"], "2026-10-28", "2026-09-30"] + ["0.18"] * (len(spec_cols) - 3)
            return (spec_cols, [vals])
        return ([], [])

    monkeypatch.setattr(bw, "init_bs_worker", fake_init)
    monkeypatch.setattr(bw, "logout_bs_worker", fake_logout)
    monkeypatch.setattr(bw, "query_bs_with_retry", fake_query)
    monkeypatch.setattr(se, "init_bs_worker", fake_init)
    monkeypatch.setattr(se, "logout_bs_worker", fake_logout)
    monkeypatch.setattr(se, "query_bs_with_retry", fake_query)

    cfg = DataConfig(
        project_root=tmp_path,
        storage=StorageConfig(data_root=tmp_path / "data_store", staging_root=tmp_path / "staging"),
        history_range=HistoryRangeConfig(
            warmup_start_date="2026-12-09",
            official_start_date="2026-12-09",
            financial_start_year=2026,
            financial_start_quarter=3,
            calendar_start_date="2026-12-01",
            calendar_end_date="2026-12-31",
        ),
        baostock=BaostockConfig(daily_k_workers=1, rpc_workers=1, request_interval_sec=0.0, sync_all_indices=False),
        core_indices=("sh.000001",),
        quality_gate=QualityGateConfig(
            min_daily_stocks_2015_2018=2,
            min_daily_stocks_2019_2021=2,
            min_daily_stocks_2022_plus=2,
            min_market_turnover_rmb=1_000_000.0,
        ),
    )

    eng = BaostockSyncEngine(cfg)
    state = eng.run_bootstrap(
        include_quarterly_financials=True,
        include_dividends=True,
        financial_tables=("profit", "growth"),
    )
    assert state["watermarks"]["daily_bars_last_date"] == "2026-12-10"

    # Simulate next trading evening: 2026-12-11 published with 2-for-1 split + limit-up on sh.600000
    published_max_date = "2026-12-11"
    upd1 = eng.run_daily_update(sync_recent_financials=True)
    assert upd1["status"] == "updated"
    assert upd1["new_dates_synced"] == ["2026-12-11"]
    assert upd1["corporate_actions_detected"] == 1

    # Second run on same evening must be idempotent no-op
    upd2 = eng.run_daily_update(sync_recent_financials=False)
    assert upd2["status"] == "up_to_date"

    reader = PitDataReader(cfg)
    # Verify PIT forward-adjustment across newly arrived 2026-12-11 split
    bars_as_of_10 = reader.get_daily_bars("2026-12-09", "2026-12-10", codes=["sh.600000"], adjust="qfq_as_of")
    assert bars_as_of_10.iloc[-1]["close_adj"] == pytest.approx(10.00)

    bars_as_of_11 = reader.get_daily_bars("2026-12-09", "2026-12-11", codes=["sh.600000"], adjust="qfq_as_of")
    assert bars_as_of_11.iloc[0]["close_adj"] == pytest.approx(5.00)   # 10.00 * (2.0 / 4.0)
    assert bars_as_of_11.iloc[-1]["close_adj"] == pytest.approx(5.50)  # +10% limit up!
    assert bool(bars_as_of_11.iloc[-1]["is_limit_up_close"]) is True

    breadth, idx = reader.get_market_regime("2026-12-09", "2026-12-11")
    assert len(breadth) == 3
    assert int(breadth.iloc[-1]["limit_up_non_st_count"]) == 1
    assert len(idx) == 3
