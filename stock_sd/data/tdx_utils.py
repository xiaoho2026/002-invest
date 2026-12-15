"""Tongdaxin (TDX) binary .day parser, multi-host pytdx xdxr/finance pool, and exact ex-right calculator."""

from __future__ import annotations

import logging
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from decimal import Decimal, ROUND_HALF_UP
from typing import Any

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=SyntaxWarning, module="pytdx.*")
from pytdx.config.hosts import hq_hosts  # noqa: E402
from pytdx.hq import TdxHq_API  # noqa: E402

logger = logging.getLogger("stock_sd.data.tdx")

TDX_DAY_DTYPE = np.dtype(
    [
        ("date_int", "<u4"),
        ("open_int", "<u4"),
        ("high_int", "<u4"),
        ("low_int", "<u4"),
        ("close_int", "<u4"),
        ("amount", "<f4"),
        ("vol_raw", "<u4"),
        ("reserved", "<u4"),
    ]
)

TDX_VIPDOC_URLS = {
    "sh": "https://www.tdx.com.cn/products/data/data/vipdoc/shlday.zip",
    "sz": "https://www.tdx.com.cn/products/data/data/vipdoc/szlday.zip",
    "bj": "https://www.tdx.com.cn/products/data/data/vipdoc/bjlday.zip",
}

EXTRA_TDX_HOSTS: list[tuple[str, str, int]] = [
    ("杭州电信主站J1", "60.191.117.167", 7709),
    ("华林主站1", "220.178.55.71", 7709),
    ("华林主站2", "220.178.55.86", 7709),
    ("广发主站1", "119.29.19.242", 7709),
    ("安信主站1", "59.36.5.11", 7709),
    ("国泰君安1", "117.34.114.17", 7709),
    ("国泰君安2", "117.34.114.15", 7709),
    ("国泰君安3", "117.34.114.14", 7709),
    ("通达信深圳1", "119.147.212.81", 7709),
    ("通达信上海1", "180.153.18.170", 7709),
    ("通达信杭州1", "218.75.126.9", 7709),
]


def is_tdx_a_share_code(prefix: str, num: str) -> bool:
    """Determine if (prefix, 6-digit code) is an A-share equity (MAIN / CHINEXT / STAR / BSE)."""
    p = prefix.lower()
    if len(num) != 6 or not num.isdigit():
        return False
    if p == "sh":
        return num.startswith(("600", "601", "603", "605", "688", "689"))
    if p == "sz":
        return num.startswith(("000", "001", "002", "003", "004", "300", "301", "302"))
    if p == "bj":
        return num.startswith(("43", "83", "87", "92"))
    return False


def is_tdx_index_code(prefix: str, num: str) -> bool:
    """Determine if (prefix, 6-digit code) is an exchange / CSI / BSE index in TDX .day archives."""
    p = prefix.lower()
    if len(num) != 6 or not num.isdigit():
        return False
    if p == "sh":
        return num.startswith(("000", "999"))
    if p == "sz":
        return num.startswith("399")
    if p == "bj":
        return num.startswith("899")
    return False


def parse_tdx_day_bytes(
    buf: bytes,
    code: str,
    min_date_int: int = 20150701,
    is_index: bool = False,
) -> pd.DataFrame:
    """Parse raw 32-byte Tongdaxin .day binary records into standard unadjusted daily bar DataFrame.

    Auto-detects volume unit (shares vs 100-share lots) via VWAP ratio `amount / (vol_raw * close)`
    so stock `volume` is strictly normalized to SHARES (股), matching Baostock 1:1.
    """
    n_rec = len(buf) // 32
    if n_rec == 0:
        return pd.DataFrame()
    valid_bytes = buf[: n_rec * 32]
    arr = np.frombuffer(valid_bytes, dtype=TDX_DAY_DTYPE)
    mask = (arr["date_int"] >= min_date_int) & (arr["date_int"] <= 20991231)
    arr = arr[mask]
    if len(arr) == 0:
        return pd.DataFrame()

    # TDX stores stock & index prices in integer cents (1/100)
    open_p = arr["open_int"].astype(np.float64) / 100.0
    high_p = arr["high_int"].astype(np.float64) / 100.0
    low_p = arr["low_int"].astype(np.float64) / 100.0
    close_p = arr["close_int"].astype(np.float64) / 100.0
    amount = arr["amount"].astype(np.float64)
    vol_raw = arr["vol_raw"].astype(np.float64)

    # Filter out corrupted zero-price rows and sanitize rare vendor 1-tick OHLC inversions
    valid_price = (close_p > 0) & (low_p > 0)
    if not np.all(valid_price):
        arr = arr[valid_price]
        if len(arr) == 0:
            return pd.DataFrame()
        open_p = open_p[valid_price]
        high_p = high_p[valid_price]
        low_p = low_p[valid_price]
        close_p = close_p[valid_price]
        amount = amount[valid_price]
        vol_raw = vol_raw[valid_price]

    open_p = np.where(open_p > 0, open_p, close_p)
    high_p = np.maximum(high_p, np.maximum(open_p, close_p))
    low_p = np.minimum(low_p, np.minimum(open_p, close_p))

    if not is_index:
        # Auto-calibrate volume unit (shares vs 100-share lots) using empirical amount / (vol * close)
        pos = (vol_raw > 0) & (close_p > 0) & (amount > 0)
        if np.any(pos):
            ratio = float(np.median(amount[pos] / (vol_raw[pos] * close_p[pos])))
            # If vol_raw is in 100-share lots, ratio ~= 100.0; if already in shares, ratio ~= 1.0
            vol_mult = 100.0 if 30.0 <= ratio <= 300.0 else 1.0
        else:
            vol_mult = 1.0
        volume = np.rint(vol_raw * vol_mult).astype(np.int64)
    else:
        volume = np.rint(vol_raw * 100.0).astype(np.int64)

    d_int = arr["date_int"]
    dates_str = [f"{d // 10000:04d}-{(d // 100) % 100:02d}-{d % 100:02d}" for d in d_int.tolist()]

    return pd.DataFrame(
        {
            "date": dates_str,
            "code": code,
            "open": open_p,
            "high": high_p,
            "low": low_p,
            "close": close_p,
            "volume": volume,
            "amount": amount,
        }
    )


def discover_live_tdx_hosts(max_hosts: int = 8, timeout: float = 1.8) -> list[tuple[str, str, int]]:
    """Probe public TDX servers concurrently and verify both market 0 & market 1 + xdxr work."""
    seen: set[tuple[str, int]] = set()
    candidates: list[tuple[str, str, int]] = []
    for name, ip, port in EXTRA_TDX_HOSTS + list(hq_hosts):
        if (ip, port) not in seen:
            seen.add((ip, port))
            candidates.append((name, ip, port))

    def _check(h: tuple[str, str, int]) -> tuple[float, str, str, int] | None:
        name, ip, port = h
        t0 = time.time()
        api = TdxHq_API()
        try:
            if api.connect(ip, port, time_out=timeout):
                c0 = api.get_security_count(0)
                c1 = api.get_security_count(1)
                xd = api.get_xdxr_info(0, "000001")
                api.disconnect()
                if c0 and c0 > 1000 and c1 and c1 > 1000 and xd:
                    return (time.time() - t0, name, ip, port)
        except Exception:
            pass
        return None

    with ThreadPoolExecutor(max_workers=24) as pool:
        ok = sorted(r for r in pool.map(_check, candidates) if r is not None)

    if not ok:
        raise RuntimeError("No reachable Tongdaxin public quote servers responded to xdxr probe.")
    selected = [(r[1], r[2], r[3]) for r in ok[:max_hosts]]
    logger.info(
        "Selected %d live TDX master servers (fastest: %s %s:%d @ %.0fms)",
        len(selected), ok[0][1], ok[0][2], ok[0][3], ok[0][0] * 1000.0,
    )
    return selected


def fetch_tdx_security_directory(hosts: list[tuple[str, str, int]]) -> pd.DataFrame:
    """Fetch complete SH & SZ security name/code directory from live TDX server."""
    last_err = ""
    for name, ip, port in hosts:
        api = TdxHq_API()
        try:
            if not api.connect(ip, port, time_out=3.0):
                continue
            records: list[dict[str, Any]] = []
            for mkt, prefix in ((0, "sz"), (1, "sh")):
                total = api.get_security_count(mkt) or 0
                for start in range(0, total, 1000):
                    batch = api.get_security_list(mkt, start) or []
                    for item in batch:
                        num = str(item.get("code", "")).strip()
                        records.append(
                            {
                                "code": f"{prefix}.{num}",
                                "market": mkt,
                                "raw_code": num,
                                "code_name": str(item.get("name", "")).strip(),
                                "volunit": int(item.get("volunit", 100)),
                                "decimal_point": int(item.get("decimal_point", 2)),
                                "tdx_pre_close": float(item.get("pre_close", 0.0)),
                            }
                        )
            api.disconnect()
            if records:
                return pd.DataFrame(records).drop_duplicates(subset=["code"], keep="first")
        except Exception as exc:
            last_err = repr(exc)
            try:
                api.disconnect()
            except Exception:
                pass
    raise RuntimeError(f"Failed to fetch TDX security directory. Last error: {last_err}")


def fetch_tdx_xdxr_and_finance_batch(
    stock_items: list[tuple[int, str, str]],
    hosts: list[tuple[str, str, int]],
    max_workers: int = 6,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fetch complete historical xdxr (dividends/splits/share-changes) & finance_info across multiple TDX servers.

    Args:
        stock_items: list of (tdx_market: 0|1, raw_6digit_code, full_code: 'sz.000001')
        hosts: verified live TDX servers (each worker binds to a distinct server IP with failover)
    Returns:
        (raw_xdxr_df, finance_meta_df)
    """
    if not stock_items:
        return pd.DataFrame(), pd.DataFrame()

    n_workers = min(max_workers, len(hosts), max(1, len(stock_items) // 50 + 1))
    # Partition stocks evenly across workers
    shards: list[list[tuple[int, str, str]]] = [[] for _ in range(n_workers)]
    for idx, item in enumerate(stock_items):
        shards[idx % n_workers].append(item)

    def _worker_run(worker_idx: int, items: list[tuple[int, str, str]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        host_order = hosts[worker_idx:] + hosts[:worker_idx]
        api = TdxHq_API()
        connected = False

        def _connect_any() -> bool:
            nonlocal api, connected
            for _, ip, port in host_order:
                try:
                    api = TdxHq_API()
                    if api.connect(ip, port, time_out=2.5):
                        connected = True
                        return True
                except Exception:
                    pass
            connected = False
            return False

        _connect_any()
        xdxr_out: list[dict[str, Any]] = []
        fin_out: list[dict[str, Any]] = []

        for mkt, num, full_code in items:
            for attempt in range(3):
                if not connected and not _connect_any():
                    time.sleep(0.3 * (attempt + 1))
                    continue
                try:
                    xd_list = api.get_xdxr_info(mkt, num)
                    fin_info = api.get_finance_info(mkt, num)
                    if xd_list:
                        for row in xd_list:
                            r = dict(row)
                            r["code"] = full_code
                            xdxr_out.append(r)
                    if fin_info and isinstance(fin_info, dict):
                        ipo_int = int(fin_info.get("ipo_date", 0) or 0)
                        ipo_str = (
                            f"{ipo_int // 10000:04d}-{(ipo_int // 100) % 100:02d}-{ipo_int % 100:02d}"
                            if ipo_int > 19800101
                            else ""
                        )
                        fin_out.append(
                            {
                                "code": full_code,
                                "ipo_date_tdx": ipo_str,
                                "float_shares_latest": float(fin_info.get("liutongguben", 0.0) or 0.0),
                                "total_shares_latest": float(fin_info.get("zongguben", 0.0) or 0.0),
                                "net_assets_tdx": float(fin_info.get("jingzichan", 0.0) or 0.0),
                                "net_profit_tdx": float(fin_info.get("jinglirun", 0.0) or 0.0),
                                "holder_count_tdx": float(fin_info.get("gudongrenshu", 0.0) or 0.0),
                            }
                        )
                    break
                except Exception:
                    try:
                        api.disconnect()
                    except Exception:
                        pass
                    connected = False
                    # Rotate host preference on socket reset
                    host_order = host_order[1:] + host_order[:1]

        if connected:
            try:
                api.disconnect()
            except Exception:
                pass
        return xdxr_out, fin_out

    all_xdxr: list[dict[str, Any]] = []
    all_fin: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        futures = {pool.submit(_worker_run, i, shards[i]): i for i in range(n_workers)}
        for fut in as_completed(futures):
            xd_part, fin_part = fut.result()
            all_xdxr.extend(xd_part)
            all_fin.extend(fin_part)

    return pd.DataFrame(all_xdxr), pd.DataFrame(all_fin)


def _safe_float(val: Any) -> float:
    if val is None or pd.isna(val):
        return 0.0
    return float(val)


def compute_adjust_factors_and_shares_from_xdxr(
    bars_df: pd.DataFrame,
    raw_xdxr_df: pd.DataFrame,
    fin_meta_df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Reconstruct exact exchange `preclose`, `cum_adj_factor`, historical PIT `float_shares` & `total_shares`,
    plus Baostock-compatible `adjust_factors_df` and `dividends_df` from TDX daily bars + raw xdxr events.

    Mathematical principle (SSE/SZSE Official Ex-Right Reference Price):
        P_ex_ref = round_0.01( (P_prev_close - fenhong/10 + peigu/10 * peigujia) / (1 + songzhuangu/10 + peigu/10) )
        step_factor = P_prev_close / P_ex_ref
        cum_adj_factor(t) = cum_adj_factor(t-1) * step_factor
    """
    if bars_df.empty:
        return bars_df, pd.DataFrame(), pd.DataFrame()

    bars = bars_df.sort_values(["code", "date"], kind="mergesort").reset_index(drop=True).copy()
    bars["date_str"] = bars["date"].astype(str).str.slice(0, 10)

    # Default preclose = previous trading bar's close for the same stock
    bars["prev_bar_close"] = bars.groupby("code", sort=False)["close"].shift(1)
    bars["preclose"] = bars["prev_bar_close"].fillna(bars["open"])

    # Prepare dividend events (category == 1 or 11) & share-change events (panhouliutong / houzongguben > 0)
    af_records: list[dict[str, Any]] = []
    div_records: list[dict[str, Any]] = []

    xd_by_code: dict[str, list[dict[str, Any]]] = {}
    share_frames: list[pd.DataFrame] = []

    if raw_xdxr_df is not None and not raw_xdxr_df.empty:
        xd = raw_xdxr_df.copy()
        xd["event_date"] = [
            f"{int(y):04d}-{int(m):02d}-{int(d):02d}"
            for y, m, d in zip(xd["year"], xd["month"], xd["day"])
        ]
        xd = xd.sort_values(["code", "event_date"]).reset_index(drop=True)

        # 1. Extract historical PIT share structure table (panhouliutong & houzongguben in 万股 -> * 10000 = 股)
        sh_mask = xd["panhouliutong"].notna() & (pd.to_numeric(xd["panhouliutong"], errors="coerce") > 0)
        if sh_mask.any():
            sh_sub = xd.loc[sh_mask, ["code", "event_date", "panhouliutong", "houzongguben"]].copy()
            sh_sub["float_shares_pit"] = pd.to_numeric(sh_sub["panhouliutong"], errors="coerce") * 10000.0
            sh_sub["total_shares_pit"] = pd.to_numeric(sh_sub["houzongguben"], errors="coerce") * 10000.0
            sh_sub = sh_sub.drop_duplicates(subset=["code", "event_date"], keep="last")
            share_frames.append(sh_sub[["code", "event_date", "float_shares_pit", "total_shares_pit"]])

        # 2. Extract corporate action price-adjustment events (category == 1: 除权除息, category == 11: 扩缩股)
        div_sub = xd[xd["category"].isin([1, 11])].copy()
        for r in div_sub.to_dict("records"):
            c = str(r["code"])
            xd_by_code.setdefault(c, []).append(r)
            if int(r["category"]) == 1:
                fh = _safe_float(r.get("fenhong"))
                sz = _safe_float(r.get("songzhuangu"))
                pg = _safe_float(r.get("peigu"))
                pgj = _safe_float(r.get("peigujia"))
                div_records.append(
                    {
                        "code": c,
                        "dividOperateDate": r["event_date"],
                        "dividCashPsBeforeTax": round(fh / 10.0, 6),
                        "dividStocksPs": round(sz / 10.0, 6),
                        "peiguPs": round(pg / 10.0, 6),
                        "peiguPrice": pgj,
                        "dividCashStock": f"10派{fh:.3f}送转{sz:.3f}配{pg:.3f}",
                    }
                )

    # Walk each stock with corporate actions to compute exact exchange preclose & cumulative back_adjust_factor
    # Note: Only stocks with category 1/11 events need loop adjustment; stocks with 0 dividends stay cum_adj_factor = 1.0!
    bars["step_adj"] = 1.0
    if xd_by_code:
        # Group indices for fast numpy slicing
        grouped_indices = bars.groupby("code", sort=False).indices
        date_arr = bars["date_str"].to_numpy()
        close_arr = bars["close"].to_numpy(dtype=np.float64, copy=True)
        preclose_arr = bars["preclose"].to_numpy(dtype=np.float64, copy=True)
        step_arr = np.ones(len(bars), dtype=np.float64)

        for code, idx_arr in grouped_indices.items():
            # Always emit initial IPO anchor row = 1.0
            first_dt = str(date_arr[idx_arr[0]])
            cum_f = 1.0
            af_records.append(
                {
                    "code": code,
                    "divid_operate_date": first_dt,
                    "fore_adjust_factor": 1.0,
                    "back_adjust_factor": 1.0,
                    "adjust_factor": 1.0,
                }
            )
            events = xd_by_code.get(code)
            if not events:
                continue

            stock_dates = date_arr[idx_arr]
            # Aggregate multiple same-day events if any
            by_date: dict[str, dict[str, float]] = {}
            for ev in events:
                ed = ev["event_date"]
                agg = by_date.setdefault(ed, {"fh": 0.0, "sz": 0.0, "pg": 0.0, "pg_cost": 0.0, "suogu": 1.0})
                if int(ev["category"]) == 1:
                    fh = _safe_float(ev.get("fenhong"))
                    sz = _safe_float(ev.get("songzhuangu"))
                    pg = _safe_float(ev.get("peigu"))
                    pgj = _safe_float(ev.get("peigujia"))
                    agg["fh"] += fh
                    agg["sz"] += sz
                    agg["pg"] += pg
                    agg["pg_cost"] += (pg / 10.0) * pgj
                elif int(ev["category"]) == 11:
                    sg = _safe_float(ev.get("suogu"))
                    if sg > 0:
                        agg["suogu"] *= sg

            for ed in sorted(by_date.keys()):
                # Locate first trading bar on or after ex-dividend date `ed`
                pos = int(np.searchsorted(stock_dates, ed, side="left"))
                if pos <= 0 or pos >= len(idx_arr):
                    continue
                global_i = int(idx_arr[pos])
                prev_close = float(close_arr[int(idx_arr[pos - 1])])
                if prev_close <= 0:
                    continue

                agg = by_date[ed]
                denom = (1.0 + agg["sz"] / 10.0 + agg["pg"] / 10.0) * agg["suogu"]
                numer = prev_close - (agg["fh"] / 10.0) + agg["pg_cost"]
                if denom <= 0 or numer <= 0:
                    continue

                # Exchange ex-right reference price rounded half-up to 0.01 RMB
                ex_ref = float(
                    Decimal(f"{numer / denom:.6f}").quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
                )
                if ex_ref <= 0:
                    continue

                preclose_arr[global_i] = ex_ref
                step = prev_close / ex_ref
                step_arr[global_i] *= step
                cum_f *= step
                af_records.append(
                    {
                        "code": code,
                        "divid_operate_date": str(stock_dates[pos]),
                        "fore_adjust_factor": 1.0,  # Updated below once final cum_f is known
                        "back_adjust_factor": cum_f,
                        "adjust_factor": step,
                    }
                )

        bars["preclose"] = preclose_arr
        bars["step_adj"] = step_arr

    bars["pct_chg"] = np.where(
        bars["preclose"] > 0,
        (bars["close"] / bars["preclose"] - 1.0) * 100.0,
        0.0,
    )

    # Merge PIT circulating & total shares via ASOF join on (code, date >= event_date)
    bars["date_dt"] = pd.to_datetime(bars["date_str"]).astype("datetime64[ns]")
    if share_frames:
        sh_df = pd.concat(share_frames, ignore_index=True)
        sh_df["code"] = sh_df["code"].astype(str)
        sh_df["event_dt"] = pd.to_datetime(sh_df["event_date"], errors="coerce").astype("datetime64[ns]")
        sh_df = sh_df.dropna(subset=["event_dt"]).sort_values(["event_dt", "code"], kind="mergesort").reset_index(drop=True)

        bars_sorted_dt = bars.sort_values(["date_dt", "code"], kind="mergesort").reset_index(drop=True)
        merged_sh = pd.merge_asof(
            bars_sorted_dt,
            sh_df[["code", "event_dt", "float_shares_pit", "total_shares_pit"]],
            left_on="date_dt",
            right_on="event_dt",
            by="code",
            direction="backward",
        )
        bars = merged_sh.sort_values(["code", "date_dt"], kind="mergesort").reset_index(drop=True)
        bars["float_shares_pit"] = bars.groupby("code", sort=False)["float_shares_pit"].bfill()
        bars["total_shares_pit"] = bars.groupby("code", sort=False)["total_shares_pit"].bfill()
    else:
        bars["float_shares_pit"] = np.nan
        bars["total_shares_pit"] = np.nan

    if fin_meta_df is not None and not fin_meta_df.empty:
        fmap_float = dict(zip(fin_meta_df["code"], fin_meta_df["float_shares_latest"]))
        fmap_total = dict(zip(fin_meta_df["code"], fin_meta_df["total_shares_latest"]))
        bars["float_shares_pit"] = bars["float_shares_pit"].fillna(bars["code"].map(fmap_float))
        bars["total_shares_pit"] = bars["total_shares_pit"].fillna(bars["code"].map(fmap_total))

    bars["turn"] = np.where(
        (bars["float_shares_pit"] > 0) & (bars["volume"] > 0),
        (bars["volume"] / bars["float_shares_pit"]) * 100.0,
        0.0,
    )

    # Finalize adjust_factors DataFrame with normalized fore_adjust_factor = back / final_back
    af_df = pd.DataFrame(af_records)
    if not af_df.empty:
        max_back = af_df.groupby("code")["back_adjust_factor"].transform("max")
        af_df["fore_adjust_factor"] = np.where(max_back > 0, af_df["back_adjust_factor"] / max_back, 1.0)
        af_df["divid_operate_date"] = pd.to_datetime(af_df["divid_operate_date"]).dt.date
        af_df = af_df.drop_duplicates(subset=["code", "divid_operate_date"], keep="last")
        af_df = af_df.sort_values(["code", "divid_operate_date"]).reset_index(drop=True)

    div_df = pd.DataFrame(div_records)
    bars = bars.drop(columns=["date_str", "prev_bar_close", "step_adj", "date_dt"], errors="ignore")
    return bars, af_df, div_df
