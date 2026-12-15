"""Multiprocessing-safe Baostock worker functions with persistent per-process TCP sessions & auto-retry."""

from __future__ import annotations

import atexit
import os
import time
from pathlib import Path
from typing import Any

import baostock as bs
import pandas as pd

_WORKER_LOGGED_IN = False
_MAX_RETRIES = 3
_BACKOFF_SEC = 2.0
_REQUEST_INTERVAL_SEC = 0.20
_LAST_REQ_TS = 0.0
_ATEXIT_REGISTERED = False


class BaostockRateLimitBlockError(RuntimeError):
    """Raised immediately (no retry hammering) when Baostock returns 10001011 IP blacklist."""

DAILY_ASTOCK_FIELDS = [
    "date", "code", "open", "high", "low", "close", "preclose",
    "volume", "amount", "adjustflag", "turn", "tradestatus",
    "pctChg", "peTTM", "pbMRQ", "psTTM", "pcfNcfTTM", "isST",
]

INDEX_DAILY_FIELDS = "date,code,open,high,low,close,preclose,volume,amount,pctChg"


def logout_bs_worker() -> None:
    """Cleanly close Baostock TCP session on process shutdown so server session slots are freed."""
    global _WORKER_LOGGED_IN
    if _WORKER_LOGGED_IN:
        try:
            bs.logout()
        except Exception:
            pass
        _WORKER_LOGGED_IN = False


def init_bs_worker(
    max_retries: int = 3,
    backoff_sec: float = 2.0,
    request_interval_sec: float = 0.20,
) -> None:
    """Establish persistent Baostock session per process with automatic atexit logout."""
    global _MAX_RETRIES, _BACKOFF_SEC, _REQUEST_INTERVAL_SEC, _ATEXIT_REGISTERED
    _MAX_RETRIES = max_retries
    _BACKOFF_SEC = backoff_sec
    _REQUEST_INTERVAL_SEC = max(0.0, float(request_interval_sec))
    if not _ATEXIT_REGISTERED:
        atexit.register(logout_bs_worker)
        _ATEXIT_REGISTERED = True
    _ensure_bs_login(force=False)


def _ensure_bs_login(force: bool = False) -> None:
    global _WORKER_LOGGED_IN
    if _WORKER_LOGGED_IN and not force:
        return
    last_err = ""
    for attempt in range(1, _MAX_RETRIES + 1):
        try:
            if force and _WORKER_LOGGED_IN:
                logout_bs_worker()
            lg = bs.login()
            if lg.error_code == "0":
                _WORKER_LOGGED_IN = True
                return
            if lg.error_code == "10001011":
                raise BaostockRateLimitBlockError(
                    f"Baostock 10001011 ({lg.error_msg}): 当前外网 IP 触发频控黑名单，已立即熔断停止重试。"
                    "请暂停请求等待自然解封（通常数小时或次日），或发邮件至 baostock@163.com 申请解封后直接重跑（断点自动续传）。"
                )
            last_err = f"{lg.error_code}: {lg.error_msg}"
        except BaostockRateLimitBlockError:
            raise
        except Exception as exc:
            last_err = repr(exc)
        time.sleep(_BACKOFF_SEC * attempt)
    raise RuntimeError(
        f"Worker PID {os.getpid()} failed to login to Baostock after {_MAX_RETRIES} attempts. Last error: {last_err}"
    )


def _throttle_request() -> None:
    global _LAST_REQ_TS
    if _REQUEST_INTERVAL_SEC > 0:
        elapsed = time.monotonic() - _LAST_REQ_TS
        if elapsed < _REQUEST_INTERVAL_SEC:
            time.sleep(_REQUEST_INTERVAL_SEC - elapsed)
    _LAST_REQ_TS = time.monotonic()


def query_bs_with_retry(method_name: str, **kwargs: Any) -> tuple[list[str], list[list[str]]]:
    """Call a Baostock query function with polite pacing, auto-reconnect & fast-fail on 10001011."""
    _ensure_bs_login(force=False)
    last_err = ""
    for attempt in range(1, _MAX_RETRIES + 1):
        try:
            _throttle_request()
            fn = getattr(bs, method_name)
            rs = fn(**kwargs)
            if rs.error_code == "0":
                rows: list[list[str]] = []
                while rs.next():
                    rows.append(rs.get_row_data())
                return list(rs.fields), rows
            if rs.error_code == "10001011":
                raise BaostockRateLimitBlockError(
                    f"Baostock 10001011 ({rs.error_msg}) during {method_name}: 当前 IP 触发频控黑名单，已立即熔断保护。"
                )
            last_err = f"{rs.error_code}: {rs.error_msg}"
        except BaostockRateLimitBlockError:
            raise
        except Exception as exc:
            last_err = repr(exc)

        time.sleep(_BACKOFF_SEC * attempt)
        _ensure_bs_login(force=True)

    raise RuntimeError(f"Baostock {method_name}({kwargs}) failed after {_MAX_RETRIES} retries. Last error: {last_err}")


def worker_fetch_daily_astock_date(task: tuple[str, str]) -> tuple[str, int, bool]:
    """Fetch full-market A-share daily cross-section for one trade_date and cache shard to staging.

    Args:
        task: (trade_date, shard_path_str)
    Returns:
        (trade_date, row_count, was_cached)
    """
    trade_date, shard_path_str = task
    shard_path = Path(shard_path_str)
    if shard_path.exists() and shard_path.stat().st_size > 1024:
        try:
            import pyarrow.parquet as pq
            n = pq.read_metadata(shard_path).num_rows
            if n >= 2000:
                return (trade_date, n, True)
        except Exception:
            shard_path.unlink(missing_ok=True)

    fields, rows = query_bs_with_retry("query_daily_history_k_AStock", date=trade_date)
    if not rows:
        return (trade_date, 0, False)

    df = pd.DataFrame(rows, columns=fields if fields else DAILY_ASTOCK_FIELDS)
    shard_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = shard_path.parent / f".{shard_path.name}.{os.getpid()}.tmp"
    df.to_parquet(tmp_path, index=False, engine="pyarrow", compression="zstd")
    os.replace(tmp_path, shard_path)
    return (trade_date, len(df), False)


def worker_fetch_daily_etf_date(task: tuple[str, str]) -> tuple[str, int, bool]:
    """Fetch full-market ETF daily cross-section for one trade_date and cache shard to staging."""
    trade_date, shard_path_str = task
    shard_path = Path(shard_path_str)
    if shard_path.exists() and shard_path.stat().st_size > 512:
        try:
            import pyarrow.parquet as pq
            n = pq.read_metadata(shard_path).num_rows
            if n > 0:
                return (trade_date, n, True)
        except Exception:
            shard_path.unlink(missing_ok=True)

    fields, rows = query_bs_with_retry("query_daily_history_k_ETF", date=trade_date)
    if not rows:
        return (trade_date, 0, False)

    df = pd.DataFrame(rows, columns=fields if fields else DAILY_ASTOCK_FIELDS)
    shard_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = shard_path.parent / f".{shard_path.name}.{os.getpid()}.tmp"
    df.to_parquet(tmp_path, index=False, engine="pyarrow", compression="zstd")
    os.replace(tmp_path, shard_path)
    return (trade_date, len(df), False)


def worker_fetch_corp_and_reports_chunk(
    task: tuple[int, list[str], str, str, str],
) -> tuple[int, int, int, int]:
    """Fetch adjust_factors (1990..end) + express_reports + forecast_reports for a chunk of stock codes."""
    chunk_id, codes, report_start_date, end_date, out_dir_str = task
    out_dir = Path(out_dir_str)
    af_file = out_dir / f"af_{chunk_id:04d}.parquet"
    ex_file = out_dir / f"ex_{chunk_id:04d}.parquet"
    fc_file = out_dir / f"fc_{chunk_id:04d}.parquet"

    if af_file.exists() and ex_file.exists() and fc_file.exists():
        import pyarrow.parquet as pq
        return (
            chunk_id,
            pq.read_metadata(af_file).num_rows,
            pq.read_metadata(ex_file).num_rows,
            pq.read_metadata(fc_file).num_rows,
        )

    af_rows: list[list[str]] = []
    ex_rows: list[list[str]] = []
    fc_rows: list[list[str]] = []
    af_fields = ["code", "dividOperateDate", "foreAdjustFactor", "backAdjustFactor", "adjustFactor"]
    ex_fields = [
        "code", "performanceExpPubDate", "performanceExpStatDate", "performanceExpUpdateDate",
        "performanceExpressTotalAsset", "performanceExpressNetAsset", "performanceExpressEPSChgPct",
        "performanceExpressROEWa", "performanceExpressEPSDiluted", "performanceExpressGRYOY",
        "performanceExpressOPYOY",
    ]
    fc_fields = [
        "code", "profitForcastExpPubDate", "profitForcastExpStatDate",
        "profitForcastType", "profitForcastAbstract",
        "profitForcastChgPctUp", "profitForcastChgPctDwn",
    ]

    for code in codes:
        f1, r1 = query_bs_with_retry("query_adjust_factor", code=code, start_date="1990-01-01", end_date=end_date)
        if f1:
            af_fields = f1
        af_rows.extend(r1)

        f2, r2 = query_bs_with_retry(
            "query_performance_express_report", code=code, start_date=report_start_date, end_date=end_date
        )
        if f2:
            ex_fields = f2
        ex_rows.extend(r2)

        f3, r3 = query_bs_with_retry(
            "query_forecast_report", code=code, start_date=report_start_date, end_date=end_date
        )
        if f3:
            fc_fields = f3
        fc_rows.extend(r3)

    out_dir.mkdir(parents=True, exist_ok=True)
    for target, rows, cols in [(af_file, af_rows, af_fields), (ex_file, ex_rows, ex_fields), (fc_file, fc_rows, fc_fields)]:
        df = pd.DataFrame(rows, columns=cols)
        tmp = target.parent / f".{target.name}.{os.getpid()}.tmp"
        df.to_parquet(tmp, index=False, engine="pyarrow", compression="zstd")
        os.replace(tmp, target)

    return (chunk_id, len(af_rows), len(ex_rows), len(fc_rows))


def worker_fetch_indices_chunk(
    task: tuple[int, list[str], str, str, str],
) -> tuple[int, int]:
    """Fetch daily K-lines for a batch of index codes."""
    chunk_id, codes, start_date, end_date, shard_path_str = task
    shard_path = Path(shard_path_str)
    if shard_path.exists() and shard_path.stat().st_size > 256:
        import pyarrow.parquet as pq
        return (chunk_id, pq.read_metadata(shard_path).num_rows)

    all_rows: list[list[str]] = []
    cols = INDEX_DAILY_FIELDS.split(",")
    for code in codes:
        f, rows = query_bs_with_retry(
            "query_history_k_data_plus",
            code=code,
            fields=INDEX_DAILY_FIELDS,
            start_date=start_date,
            end_date=end_date,
            frequency="d",
            adjustflag="3",
        )
        if f:
            cols = f
        all_rows.extend(rows)

    df = pd.DataFrame(all_rows, columns=cols)
    shard_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = shard_path.parent / f".{shard_path.name}.{os.getpid()}.tmp"
    df.to_parquet(tmp, index=False, engine="pyarrow", compression="zstd")
    os.replace(tmp, shard_path)
    return (chunk_id, len(df))


QUARTERLY_TABLE_SPECS: dict[str, tuple[str, list[str]]] = {
    "profit": (
        "query_profit_data",
        ["code", "pubDate", "statDate", "roeAvg", "npMargin", "gpMargin", "netProfit", "epsTTM", "MBRevenue", "totalShare", "liqaShare"],
    ),
    "growth": (
        "query_growth_data",
        ["code", "pubDate", "statDate", "YOYEquity", "YOYAsset", "YOYNI", "YOYEPSBasic", "YOYPNI"],
    ),
    "balance": (
        "query_balance_data",
        ["code", "pubDate", "statDate", "currentRatio", "quickRatio", "cashRatio", "YOYLiability", "liabilityToAsset", "assetToEquity"],
    ),
    "cash_flow": (
        "query_cash_flow_data",
        ["code", "pubDate", "statDate", "CAToAsset", "NCAToAsset", "tangibleAssetToAsset", "ebitToInterest", "CFOToOR", "CFOToNP", "CFOToGr"],
    ),
    "operation": (
        "query_operation_data",
        ["code", "pubDate", "statDate", "NRTurnRatio", "NRTurnDays", "INVTurnRatio", "INVTurnDays", "CATurnRatio", "AssetTurnRatio"],
    ),
    "dupont": (
        "query_dupont_data",
        ["code", "pubDate", "statDate", "dupontROE", "dupontAssetStoEquity", "dupontAssetTurn", "dupontPnitoni", "dupontNitogr", "dupontTaxBurden", "dupontIntburden", "dupontEbittogr"],
    ),
}


def worker_fetch_quarterly_fin_chunk(
    task: tuple[int, list[str], int, int, tuple[str, ...], str],
) -> tuple[int, int]:
    """Fetch selected quarterly PIT fundamental tables for a batch of stock codes in one (year, quarter)."""
    chunk_id, codes, year, quarter, table_names, shard_path_str = task
    shard_path = Path(shard_path_str)
    if shard_path.exists() and shard_path.stat().st_size > 256:
        import pyarrow.parquet as pq
        return (chunk_id, pq.read_metadata(shard_path).num_rows)

    merged_records: dict[tuple[str, str], dict[str, str]] = {}
    for code in codes:
        for tname in table_names:
            method_name, default_fields = QUARTERLY_TABLE_SPECS[tname]
            fields, rows = query_bs_with_retry(method_name, code=code, year=year, quarter=quarter)
            col_names = fields if fields else default_fields
            for r in rows:
                row_dict = dict(zip(col_names, r))
                c = row_dict.get("code", code)
                sd = row_dict.get("statDate", "")
                key = (c, sd)
                rec = merged_records.setdefault(key, {"code": c, "statDate": sd, "pubDate": ""})
                pd_val = row_dict.get("pubDate", "")
                if pd_val and (not rec["pubDate"] or pd_val > rec["pubDate"]):
                    rec["pubDate"] = pd_val
                for k, v in row_dict.items():
                    if k not in ("code", "statDate", "pubDate"):
                        rec[k] = v

    all_cols = ["code", "pubDate", "statDate"]
    for tname in table_names:
        for col in QUARTERLY_TABLE_SPECS[tname][1][3:]:
            if col not in all_cols:
                all_cols.append(col)

    df = pd.DataFrame(list(merged_records.values()), columns=all_cols) if merged_records else pd.DataFrame(columns=all_cols)
    shard_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = shard_path.parent / f".{shard_path.name}.{os.getpid()}.tmp"
    df.to_parquet(tmp, index=False, engine="pyarrow", compression="zstd")
    os.replace(tmp, shard_path)
    return (chunk_id, len(df))


def worker_fetch_dividend_year_chunk(
    task: tuple[int, list[str], int, str],
) -> tuple[int, int]:
    """Fetch dividend execution records for a batch of stock codes in a given year."""
    chunk_id, codes, year, shard_path_str = task
    shard_path = Path(shard_path_str)
    if shard_path.exists() and shard_path.stat().st_size > 256:
        import pyarrow.parquet as pq
        return (chunk_id, pq.read_metadata(shard_path).num_rows)

    div_fields = [
        "code", "dividPreNoticeDate", "dividAgmPumDate", "dividPlanAnnounceDate",
        "dividPlanDate", "dividRegistDate", "dividOperateDate", "dividPayDate",
        "dividStockMarketDate", "dividCashPsBeforeTax", "dividCashPsAfterTax",
        "dividStocksPs", "dividCashStock", "dividReserveToStockPs",
    ]
    all_rows: list[list[str]] = []
    for code in codes:
        f, rows = query_bs_with_retry("query_dividend_data", code=code, year=str(year), yearType="operate")
        if f:
            div_fields = f
        all_rows.extend(rows)

    df = pd.DataFrame(all_rows, columns=div_fields)
    shard_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = shard_path.parent / f".{shard_path.name}.{os.getpid()}.tmp"
    df.to_parquet(tmp, index=False, engine="pyarrow", compression="zstd")
    os.replace(tmp, shard_path)
    return (chunk_id, len(df))
