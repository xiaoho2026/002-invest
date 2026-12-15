"""Alternative primary data engine: Tongdaxin (official .day archives + multi-host pytdx xdxr) + AkShare PIT financials & fast EOD incremental sync.

Writes into the exact same local Parquet data lake schema as BaostockSyncEngine so PitDataReader and all
downstream operators remain 100% source-agnostic, while preserving BaostockSyncEngine intact.
"""

from __future__ import annotations

import logging
import re
import time
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import akshare as ak
import duckdb
import numpy as np
import pandas as pd
import requests

from stock_sd.data.config import DataConfig
from stock_sd.data.microstructure import (
    classify_security_board,
    enrich_annual_bars,
    normalize_symbol,
)
from stock_sd.data.quality_gate import (
    DataQualityGate,
    SyncStateStore,
    atomic_write_parquet,
)
from stock_sd.data.tdx_utils import (
    TDX_DAY_DTYPE,
    TDX_VIPDOC_URLS,
    compute_adjust_factors_and_shares_from_xdxr,
    discover_live_tdx_hosts,
    fetch_tdx_security_directory,
    fetch_tdx_xdxr_and_finance_batch,
    is_tdx_a_share_code,
    is_tdx_index_code,
    parse_tdx_day_bytes,
)

logger = logging.getLogger("stock_sd.data.tdx_akshare")
CN_TZ = ZoneInfo("Asia/Shanghai")

RAW_BAR_EXTRACT_COLS = [
    "date", "code", "open", "high", "low", "close", "preclose",
    "volume", "amount", "turn", "tradestatus", "pct_chg",
    "pe_ttm", "pb_mrq", "ps_ttm", "pcf_ncf_ttm", "is_st",
]


def _normalize_6digit_to_bs_code(raw_code: str) -> str:
    """Convert '600000' / 'sh600000' / '899050' -> 'sh.600000' / 'bj.899050'."""
    s = str(raw_code).strip().lower()
    m = re.match(r"^(sh|sz|bj)\.?(\d{6})$", s)
    if m:
        return f"{m.group(1)}.{m.group(2)}"
    if len(s) == 6 and s.isdigit():
        if s.startswith(("60", "68", "900")):
            return f"sh.{s}"
        if s.startswith(("00", "30", "200")):
            return f"sz.{s}"
        if s.startswith(("43", "83", "87", "92", "899")):
            return f"bj.{s}"
    return s


class TdxAkshareSyncEngine:
    """High-speed, multi-node TDX + AkShare data foundation & 15:10 EOD incremental sync engine."""

    def __init__(self, config: DataConfig | None = None) -> None:
        self.config = config or DataConfig.from_yaml()
        self.root = self.config.storage.data_root
        self.staging = Path(str(self.config.storage.staging_root) + "_tdx")
        self.qa = DataQualityGate(self.config)
        self.state_store = SyncStateStore(self.root / "meta" / "sync_state.json")

    @property
    def calendar_path(self) -> Path:
        return self.root / "meta" / "trade_calendar.parquet"

    @property
    def securities_path(self) -> Path:
        return self.root / "meta" / "securities_master.parquet"

    @property
    def pit_industry_path(self) -> Path:
        return self.root / "meta" / "pit_industry.parquet"

    @property
    def adjust_factors_path(self) -> Path:
        return self.root / "corporate_actions" / "adjust_factors.parquet"

    @property
    def dividends_path(self) -> Path:
        return self.root / "corporate_actions" / "dividends.parquet"

    @property
    def express_reports_path(self) -> Path:
        return self.root / "financials" / "pit_express_reports.parquet"

    @property
    def forecast_reports_path(self) -> Path:
        return self.root / "financials" / "pit_forecast_reports.parquet"

    @property
    def pit_financials_path(self) -> Path:
        return self.root / "financials" / "pit_financials.parquet"

    @property
    def indices_daily_path(self) -> Path:
        return self.root / "indices" / "indices_daily.parquet"

    @property
    def market_breadth_path(self) -> Path:
        return self.root / "indices" / "market_breadth_daily.parquet"

    def bars_year_path(self, year: int) -> Path:
        return self.root / "bars" / f"bars_{year}.parquet"

    # ------------------------------------------------------------------
    # 1. Trade Calendar (Sina via AkShare)
    # ------------------------------------------------------------------
    def sync_trade_calendar(self) -> pd.DataFrame:
        logger.info("Syncing authoritative exchange trade calendar via Sina...")
        open_df = ak.calendar_trade_date_hist_sina()
        open_dates_set = set(pd.to_datetime(open_df["trade_date"]).dt.strftime("%Y-%m-%d"))

        s_dt = pd.to_datetime(self.config.history_range.calendar_start_date)
        max_open = pd.to_datetime(open_df["trade_date"]).max()
        e_dt = min(pd.to_datetime(self.config.history_range.calendar_end_date), max_open)

        all_days = pd.date_range(s_dt, e_dt, freq="D")
        cal = pd.DataFrame({"calendar_date": all_days})
        cal["is_trading_day"] = cal["calendar_date"].dt.strftime("%Y-%m-%d").isin(open_dates_set)

        open_series = cal.loc[cal["is_trading_day"], "calendar_date"].reset_index(drop=True)
        prev_map = dict(zip(open_series.iloc[1:], open_series.iloc[:-1]))
        next_map = dict(zip(open_series.iloc[:-1], open_series.iloc[1:]))

        last_open = cal["calendar_date"].where(cal["is_trading_day"]).ffill()
        next_open = cal["calendar_date"].where(cal["is_trading_day"]).bfill()
        cal["prev_trade_date"] = np.where(cal["is_trading_day"], cal["calendar_date"].map(prev_map), last_open)
        cal["next_trade_date"] = np.where(cal["is_trading_day"], cal["calendar_date"].map(next_map), next_open)

        open_sub = cal.loc[cal["is_trading_day"], ["calendar_date"]].copy()
        open_sub["ym"] = open_sub["calendar_date"].dt.to_period("M")
        open_sub["yq"] = open_sub["calendar_date"].dt.to_period("Q")
        open_sub["yw"] = open_sub["calendar_date"].dt.isocalendar().year * 100 + open_sub["calendar_date"].dt.isocalendar().week

        cal["is_week_end_trade_day"] = cal["calendar_date"].isin(set(open_sub.groupby("yw")["calendar_date"].max()))
        cal["is_month_end_trade_day"] = cal["calendar_date"].isin(set(open_sub.groupby("ym")["calendar_date"].max()))
        cal["is_quarter_end_trade_day"] = cal["calendar_date"].isin(set(open_sub.groupby("yq")["calendar_date"].max()))

        for dcol in ["calendar_date", "prev_trade_date", "next_trade_date"]:
            cal[dcol] = pd.to_datetime(cal[dcol]).dt.date
        atomic_write_parquet(cal, self.calendar_path)
        logger.info("Saved trade_calendar.parquet (%d calendar days, max=%s).", len(cal), cal["calendar_date"].max())
        return cal

    # ------------------------------------------------------------------
    # 2. Download & Parse Official Tongdaxin shlday/szlday/bjlday Archives
    # ------------------------------------------------------------------
    def _download_tdx_vipdoc_zips(self, force_refresh: bool = False, num_segments: int = 8) -> dict[str, Path]:
        from concurrent.futures import ThreadPoolExecutor

        zip_dir = self.staging / "vipdoc"
        zip_dir.mkdir(parents=True, exist_ok=True)
        local_zips: dict[str, Path] = {}
        headers = {"User-Agent": "Mozilla/5.0"}

        for mkt, url in TDX_VIPDOC_URLS.items():
            target = zip_dir / f"{mkt}lday.zip"
            head_resp = requests.head(url, timeout=15, headers=headers)
            head_resp.raise_for_status()
            remote_size = int(head_resp.headers.get("Content-Length", 0))
            accept_ranges = "bytes" in head_resp.headers.get("Accept-Ranges", "").lower()

            if (
                not force_refresh
                and target.exists()
                and remote_size > 0
                and target.stat().st_size == remote_size
            ):
                logger.info("Using cached %slday.zip (%.2f MB).", mkt, remote_size / (1024 * 1024))
                local_zips[mkt] = target
                continue

            logger.info(
                "Downloading official TDX %slday.zip (%.2f MB, parallel_segments=%d) from %s ...",
                mkt, remote_size / (1024 * 1024), num_segments if (accept_ranges and remote_size > 15_000_000) else 1, url,
            )
            t0 = time.time()
            tmp = target.with_suffix(".zip.tmp")

            if accept_ranges and remote_size > 15_000_000 and num_segments > 1:
                seg_size = (remote_size + num_segments - 1) // num_segments
                seg_specs = []
                for idx in range(num_segments):
                    s_byte = idx * seg_size
                    e_byte = min(remote_size - 1, (idx + 1) * seg_size - 1)
                    if s_byte <= e_byte:
                        seg_specs.append((idx, s_byte, e_byte, zip_dir / f".{mkt}lday.seg{idx}"))

                def _fetch_seg(spec: tuple[int, int, int, Path]) -> int:
                    idx, s_byte, e_byte, seg_path = spec
                    expected_len = e_byte - s_byte + 1
                    if seg_path.exists() and seg_path.stat().st_size == expected_len:
                        return expected_len
                    for attempt in range(4):
                        try:
                            cur_done = seg_path.stat().st_size if seg_path.exists() else 0
                            if cur_done > expected_len:
                                seg_path.unlink(missing_ok=True)
                                cur_done = 0
                            req_headers = {**headers, "Range": f"bytes={s_byte + cur_done}-{e_byte}"}
                            mode = "ab" if cur_done > 0 else "wb"
                            with requests.get(url, stream=True, timeout=60, headers=req_headers) as resp:
                                resp.raise_for_status()
                                with open(seg_path, mode) as sf:
                                    for chunk in resp.iter_content(chunk_size=512 * 1024):
                                        if chunk:
                                            sf.write(chunk)
                            if seg_path.stat().st_size == expected_len:
                                return expected_len
                        except Exception:
                            time.sleep(1.0 * (attempt + 1))
                    raise RuntimeError(f"Failed to download segment {idx} ({s_byte}-{e_byte}) of {url}")

                with ThreadPoolExecutor(max_workers=len(seg_specs)) as pool:
                    done_bytes = sum(pool.map(_fetch_seg, seg_specs))
                if done_bytes != remote_size:
                    raise RuntimeError(f"Segment size mismatch for {url}: {done_bytes} vs {remote_size}")
                with open(tmp, "wb") as out_f:
                    for _, _, _, seg_path in seg_specs:
                        with open(seg_path, "rb") as sf:
                            while True:
                                buf = sf.read(4 * 1024 * 1024)
                                if not buf:
                                    break
                                out_f.write(buf)
                        seg_path.unlink(missing_ok=True)
            else:
                downloaded = 0
                with requests.get(url, stream=True, timeout=120, headers=headers) as resp:
                    resp.raise_for_status()
                    with open(tmp, "wb") as f:
                        for chunk in resp.iter_content(chunk_size=1024 * 1024):
                            if chunk:
                                f.write(chunk)
                                downloaded += len(chunk)
                if remote_size > 0 and downloaded != remote_size:
                    tmp.unlink(missing_ok=True)
                    raise RuntimeError(f"Incomplete download for {url}: got {downloaded}, expected {remote_size}")

            tmp.replace(target)
            logger.info("Finished %slday.zip in %.1fs (%.2f MB/s).",
                        mkt, time.time() - t0, (remote_size / 1e6) / max(0.1, time.time() - t0))
            local_zips[mkt] = target

        return local_zips

    def _parse_all_vipdoc_archives(
        self, zip_paths: dict[str, Path]
    ) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, str]]:
        """Parse all SH/SZ/BJ A-share stocks & indices from TDX zip archives in memory.

        Returns:
            (stock_bars_df, index_bars_df, first_bar_ipo_dates)
        """
        # Keep 2 weeks before warmup_start_date so warmup_start_date itself has true preclose
        warm_dt = pd.to_datetime(self.config.history_range.warmup_start_date) - pd.Timedelta(days=20)
        min_date_int = int(warm_dt.strftime("%Y%m%d"))
        warm_str = self.config.history_range.warmup_start_date

        stock_frames: list[pd.DataFrame] = []
        index_frames: list[pd.DataFrame] = []
        first_bar_dates: dict[str, str] = {}

        t0 = time.time()
        for mkt, zpath in zip_paths.items():
            with zipfile.ZipFile(zpath, "r") as zf:
                for member in zf.namelist():
                    base = Path(member).name.lower()
                    if not base.endswith(".day") or len(base) < 12:
                        continue
                    prefix = base[:2]
                    num = base[2:8]
                    full_code = f"{prefix}.{num}"

                    is_stk = is_tdx_a_share_code(prefix, num)
                    is_idx = (not is_stk) and is_tdx_index_code(prefix, num)
                    if not is_stk and not is_idx:
                        continue

                    buf = zf.read(member)
                    if len(buf) >= 32:
                        first_int = int(np.frombuffer(buf[:4], dtype="<u4")[0])
                        if 19900101 <= first_int <= 20991231:
                            first_bar_dates[full_code] = (
                                f"{first_int // 10000:04d}-{(first_int // 100) % 100:02d}-{first_int % 100:02d}"
                            )

                    df_one = parse_tdx_day_bytes(buf, code=full_code, min_date_int=min_date_int, is_index=is_idx)
                    if df_one.empty:
                        continue
                    if is_stk:
                        stock_frames.append(df_one)
                    else:
                        index_frames.append(df_one)

        stock_bars = pd.concat(stock_frames, ignore_index=True) if stock_frames else pd.DataFrame()
        index_bars = pd.concat(index_frames, ignore_index=True) if index_frames else pd.DataFrame()

        # Finalize indices daily table
        if not index_bars.empty:
            index_bars = index_bars.sort_values(["code", "date"], kind="mergesort").reset_index(drop=True)
            index_bars["preclose"] = index_bars.groupby("code", sort=False)["close"].shift(1).fillna(index_bars["open"])
            index_bars["pct_chg"] = np.where(
                index_bars["preclose"] > 0,
                (index_bars["close"] / index_bars["preclose"] - 1.0) * 100.0,
                0.0,
            )
            index_bars = index_bars[index_bars["date"] >= warm_str].reset_index(drop=True)
            index_bars["date"] = pd.to_datetime(index_bars["date"]).dt.date

        logger.info(
            "Parsed TDX archives in %.1fs: stocks=%d (%d rows), indices=%d (%d rows).",
            time.time() - t0,
            stock_bars["code"].nunique() if not stock_bars.empty else 0,
            len(stock_bars),
            index_bars["code"].nunique() if not index_bars.empty else 0,
            len(index_bars),
        )
        return stock_bars, index_bars, first_bar_dates

    # ------------------------------------------------------------------
    # 3. Securities Master + Multi-Host TDX XDXR & Finance Info
    # ------------------------------------------------------------------
    def _fetch_exchange_delisted_records(self) -> pd.DataFrame:
        """Fetch official SSE & SZSE delisted stock metadata via AkShare (official exchange sites)."""
        records: list[dict[str, Any]] = []
        try:
            sh_del = ak.stock_info_sh_delist()
            for r in sh_del.to_dict("records"):
                num = str(r.get("公司代码", "")).strip()
                if len(num) == 6 and num.isdigit():
                    records.append(
                        {
                            "code": f"sh.{num}",
                            "code_name": str(r.get("公司简称", "")).strip(),
                            "ipo_date": str(r.get("上市日期", ""))[:10],
                            "out_date": str(r.get("暂停上市日期", ""))[:10],
                            "status": "0",
                        }
                    )
        except Exception as exc:
            logger.warning("SSE delist metadata fetch skipped: %s", exc)

        try:
            sz_del = ak.stock_info_sz_delist()
            for r in sz_del.to_dict("records"):
                num = str(r.get("证券代码", "")).strip()
                if len(num) == 6 and num.isdigit():
                    records.append(
                        {
                            "code": f"sz.{num}",
                            "code_name": str(r.get("证券简称", "")).strip(),
                            "ipo_date": str(r.get("上市日期", ""))[:10],
                            "out_date": str(r.get("终止上市日期", ""))[:10],
                            "status": "0",
                        }
                    )
        except Exception as exc:
            logger.warning("SZSE delist metadata fetch skipped: %s", exc)

        return pd.DataFrame(records) if records else pd.DataFrame(columns=["code", "code_name", "ipo_date", "out_date", "status"])

    def sync_tdx_directory_and_xdxr(
        self,
        stock_codes_in_bars: list[str],
        index_codes_in_bars: list[str],
        first_bar_dates: dict[str, str],
        force_xdxr: bool = False,
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Build securities_master + pull raw xdxr & finance_info across multi-host TDX cluster."""
        hosts = discover_live_tdx_hosts(max_hosts=8)
        tdx_dir = fetch_tdx_security_directory(hosts)
        name_map = dict(zip(tdx_dir["code"], tdx_dir["code_name"]))

        # Fetch BSE stock names if available via Tencent spot cache or default code
        xdxr_cache = self.staging / "tdx_raw_xdxr.parquet"
        fin_cache = self.staging / "tdx_fin_meta.parquet"

        sh_sz_items: list[tuple[int, str, str]] = []
        for c in sorted(set(stock_codes_in_bars)):
            if c.startswith("sz."):
                sh_sz_items.append((0, c[3:], c))
            elif c.startswith("sh."):
                sh_sz_items.append((1, c[3:], c))

        if not force_xdxr and xdxr_cache.exists() and fin_cache.exists():
            logger.info("Loading cached TDX raw xdxr & finance metadata...")
            raw_xdxr = pd.read_parquet(xdxr_cache)
            fin_meta = pd.read_parquet(fin_cache)
        else:
            logger.info("Fetching xdxr & finance_info for %d SH/SZ A-shares across %d TDX master servers...",
                        len(sh_sz_items), min(6, len(hosts)))
            t0 = time.time()
            raw_xdxr, fin_meta = fetch_tdx_xdxr_and_finance_batch(sh_sz_items, hosts=hosts, max_workers=6)
            self.staging.mkdir(parents=True, exist_ok=True)
            if not raw_xdxr.empty:
                raw_xdxr.to_parquet(xdxr_cache, index=False)
            if not fin_meta.empty:
                fin_meta.to_parquet(fin_cache, index=False)
            logger.info("Fetched %d xdxr events & %d finance records in %.1fs.",
                        len(raw_xdxr), len(fin_meta), time.time() - t0)

        ipo_tdx_map = dict(zip(fin_meta["code"], fin_meta["ipo_date_tdx"])) if not fin_meta.empty else {}
        delist_df = self._fetch_exchange_delisted_records()
        delist_map = {r["code"]: r for r in delist_df.to_dict("records")} if not delist_df.empty else {}

        sec_rows: list[dict[str, Any]] = []
        seen_codes: set[str] = set()

        for c in sorted(set(stock_codes_in_bars)):
            seen_codes.add(c)
            d_rec = delist_map.get(c, {})
            ipo_str = ipo_tdx_map.get(c) or first_bar_dates.get(c) or d_rec.get("ipo_date", "")
            out_str = d_rec.get("out_date", "")
            status = "0" if out_str else "1"
            cname = name_map.get(c) or d_rec.get("code_name", "") or c
            sec_rows.append(
                {
                    "code": c,
                    "symbol": normalize_symbol(c),
                    "code_name": cname,
                    "ipo_date": ipo_str,
                    "out_date": out_str,
                    "security_type": "1",
                    "status": status,
                    "exchange": c[:2].upper(),
                    "board": classify_security_board(c, "1"),
                    "is_active": status == "1",
                }
            )

        # Include delisted stocks from exchange official registries even if no longer in active TDX .day zip
        for c, d_rec in sorted(delist_map.items()):
            if c not in seen_codes:
                seen_codes.add(c)
                sec_rows.append(
                    {
                        "code": c,
                        "symbol": normalize_symbol(c),
                        "code_name": d_rec.get("code_name", c),
                        "ipo_date": d_rec.get("ipo_date", ""),
                        "out_date": d_rec.get("out_date", ""),
                        "security_type": "1",
                        "status": "0",
                        "exchange": c[:2].upper(),
                        "board": classify_security_board(c, "1"),
                        "is_active": False,
                    }
                )

        # Include indices
        for c in sorted(set(index_codes_in_bars)):
            if c not in seen_codes:
                seen_codes.add(c)
                cname = name_map.get(c) or ("北证50" if c == "bj.899050" else c)
                sec_rows.append(
                    {
                        "code": c,
                        "symbol": normalize_symbol(c),
                        "code_name": cname,
                        "ipo_date": first_bar_dates.get(c, ""),
                        "out_date": "",
                        "security_type": "2",
                        "status": "1",
                        "exchange": c[:2].upper(),
                        "board": "INDEX",
                        "is_active": True,
                    }
                )

        sec_df = pd.DataFrame(sec_rows)
        sec_df["ipo_date"] = pd.to_datetime(sec_df["ipo_date"].replace("", np.nan), errors="coerce").dt.date
        sec_df["out_date"] = pd.to_datetime(sec_df["out_date"].replace("", np.nan), errors="coerce").dt.date
        sec_df = sec_df.sort_values("code").reset_index(drop=True)
        atomic_write_parquet(sec_df, self.securities_path)
        logger.info("Saved securities_master.parquet: total=%d (A-shares=%d, indices=%d).",
                    len(sec_df), int((sec_df["security_type"] == "1").sum()), int((sec_df["security_type"] == "2").sum()))
        return sec_df, raw_xdxr, fin_meta

    # ------------------------------------------------------------------
    # 4. Batch Quarterly PIT Financials + PIT Industry + Express & Forecast (AkShare datacenter)
    # ------------------------------------------------------------------
    def sync_pit_financials_and_industry(
        self,
        cal: pd.DataFrame,
        refresh_recent_quarters: int = 1,
        sync_forecasts: bool = True,
    ) -> pd.DataFrame:
        """Fetch 2015Q1..present full-market PIT financial statements by quarter (only ~47 batch calls!)."""
        s_year = self.config.history_range.financial_start_year
        today_cn = datetime.now(CN_TZ).date()
        q_ends = {1: "03-31", 2: "06-30", 3: "09-30", 4: "12-31"}

        quarters: list[tuple[int, int, str, str]] = []
        for y in range(s_year, today_cn.year + 1):
            for q in (1, 2, 3, 4):
                iso_end = f"{y}-{q_ends[q]}"
                if iso_end < str(today_cn):
                    quarters.append((y, q, iso_end, f"{y}{q_ends[q].replace('-', '')}"))

        q_dir = self.root / "financials" / "quarterly_pit"
        q_dir.mkdir(parents=True, exist_ok=True)
        fc_dir = self.staging / "forecasts_by_q"
        ex_dir = self.staging / "express_by_q"
        fc_dir.mkdir(parents=True, exist_ok=True)
        ex_dir.mkdir(parents=True, exist_ok=True)

        recent_set = set(quarters[-refresh_recent_quarters:]) if refresh_recent_quarters > 0 else set()

        # Map calendar dates to effective open trading dates
        cal_lookup = cal[["calendar_date", "is_trading_day", "next_trade_date"]].copy()
        cal_lookup["eff_open"] = np.where(cal_lookup["is_trading_day"], cal_lookup["calendar_date"], cal_lookup["next_trade_date"])
        date_map = dict(zip(pd.to_datetime(cal_lookup["calendar_date"]).dt.date, cal_lookup["eff_open"]))

        industry_snaps: list[pd.DataFrame] = []

        for y, q, iso_end, ymd in reversed(quarters):
            q_tag = f"{y}Q{q}"
            q_file = q_dir / f"fin_{q_tag}.parquet"

            if not q_file.exists() or (y, q, iso_end, ymd) in recent_set:
                logger.info("Fetching full-market PIT financial report table for %s (%s)...", q_tag, ymd)
                for attempt in range(3):
                    try:
                        raw_yj = ak.stock_yjbb_em(date=ymd)
                        if raw_yj is not None and not raw_yj.empty:
                            cleaned_q, ind_snap = self._clean_ak_yjbb_quarter(raw_yj, iso_end, date_map)
                            self.qa.validate_pit_financials(cleaned_q)
                            atomic_write_parquet(cleaned_q, q_file)
                            if not ind_snap.empty:
                                industry_snaps.append(ind_snap)
                            logger.info("  Saved fin_%s.parquet (%d stocks).", q_tag, len(cleaned_q))
                        break
                    except Exception as exc:
                        logger.warning("  stock_yjbb_em(%s) attempt %d failed: %s", ymd, attempt + 1, exc)
                        time.sleep(1.5 * (attempt + 1))
                time.sleep(0.35)
            else:
                q_cached = pd.read_parquet(q_file)
                if "industry_name" in q_cached.columns:
                    ind_sub = q_cached[["code", "code_name", "industry_name"]].dropna(subset=["industry_name"]).copy()
                    ind_sub = ind_sub[ind_sub["industry_name"].astype(str) != ""]
                    if not ind_sub.empty:
                        ind_sub["snapshot_date"] = iso_end
                        ind_sub["update_date"] = iso_end
                        ind_sub["industry"] = ind_sub["industry_name"]
                        ind_sub["industry_code"] = ind_sub["industry_name"]
                        ind_sub["industry_category"] = ind_sub["industry_name"]
                        ind_sub["classification"] = "东财行业分类"
                        industry_snaps.append(ind_sub)

            if sync_forecasts:
                fc_file = fc_dir / f"fc_{q_tag}.parquet"
                if not fc_file.exists() or (y, q, iso_end, ymd) in recent_set:
                    try:
                        raw_fc = ak.stock_yjyg_em(date=ymd)
                        if raw_fc is not None and not raw_fc.empty:
                            fc_clean = self._clean_ak_forecast(raw_fc, iso_end)
                            atomic_write_parquet(fc_clean, fc_file)
                    except Exception as exc:
                        logger.debug("stock_yjyg_em(%s) skipped: %s", ymd, exc)
                    time.sleep(0.25)

                ex_file = ex_dir / f"ex_{q_tag}.parquet"
                if not ex_file.exists() or (y, q, iso_end, ymd) in recent_set:
                    try:
                        raw_ex = ak.stock_yjkb_em(date=ymd)
                        if raw_ex is not None and not raw_ex.empty:
                            ex_clean = self._clean_ak_express(raw_ex, iso_end)
                            atomic_write_parquet(ex_clean, ex_file)
                    except Exception as exc:
                        logger.debug("stock_yjkb_em(%s) skipped: %s", ymd, exc)
                    time.sleep(0.25)

        # Consolidate pit_financials.parquet
        q_files = sorted(q_dir.glob("fin_*.parquet"))
        full_fin = pd.DataFrame()
        if q_files:
            full_fin = pd.concat([pd.read_parquet(f) for f in q_files], ignore_index=True)
            full_fin = full_fin.drop_duplicates(subset=["code", "stat_date"], keep="last")
            full_fin = full_fin.sort_values(["code", "effective_trade_date", "stat_date"]).reset_index(drop=True)
            self.qa.validate_pit_financials(full_fin)
            atomic_write_parquet(full_fin, self.pit_financials_path)
            self.state_store.update_watermark(
                "financials_quarters_count",
                len(q_files),
                {"pit_financials_rows": len(full_fin)},
            )
            logger.info("Consolidated pit_financials.parquet: %d rows across %d quarters.", len(full_fin), len(q_files))

        # Consolidate pit_industry.parquet
        if industry_snaps:
            ind_df = pd.concat(industry_snaps, ignore_index=True)
            ind_df = ind_df.drop_duplicates(subset=["snapshot_date", "code"], keep="last")
            ind_df = ind_df.sort_values(["snapshot_date", "code"]).reset_index(drop=True)
            atomic_write_parquet(ind_df, self.pit_industry_path)
            logger.info("Consolidated pit_industry.parquet: %d historical PIT industry records.", len(ind_df))

        # Consolidate pit_forecast_reports & pit_express_reports
        fc_files = sorted(fc_dir.glob("fc_*.parquet"))
        if fc_files:
            all_fc = pd.concat([pd.read_parquet(f) for f in fc_files], ignore_index=True)
            all_fc = all_fc.drop_duplicates(subset=["code", "stat_date", "pub_date"], keep="last")
            all_fc = all_fc.sort_values(["code", "pub_date", "stat_date"]).reset_index(drop=True)
            atomic_write_parquet(all_fc, self.forecast_reports_path)

        ex_files = sorted(ex_dir.glob("ex_*.parquet"))
        if ex_files:
            all_ex = pd.concat([pd.read_parquet(f) for f in ex_files], ignore_index=True)
            all_ex = all_ex.drop_duplicates(subset=["code", "stat_date", "pub_date"], keep="last")
            all_ex = all_ex.sort_values(["code", "pub_date", "stat_date"]).reset_index(drop=True)
            atomic_write_parquet(all_ex, self.express_reports_path)

        return full_fin

    @staticmethod
    def _clean_ak_yjbb_quarter(
        raw: pd.DataFrame, stat_date_str: str, date_map: dict[Any, Any]
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        df = pd.DataFrame()
        df["code"] = raw["股票代码"].map(_normalize_6digit_to_bs_code)
        df = df[df["code"].str.startswith(("sh.", "sz.", "bj."))].copy()
        idx = df.index

        df["code_name"] = raw.loc[idx, "股票简称"].astype(str).str.strip()
        df["stat_date"] = pd.to_datetime(stat_date_str).date()

        raw_pub = pd.to_datetime(raw.loc[idx, "最新公告日期"], errors="coerce")
        fallback_pub = pd.to_datetime(stat_date_str) + pd.Timedelta(days=120)
        # Guard against rare data anomaly where pub_date < stat_date
        stat_ts = pd.to_datetime(stat_date_str)
        raw_pub = raw_pub.where(raw_pub >= stat_ts, fallback_pub)
        eff_ts = raw_pub.fillna(fallback_pub)

        df["pub_date"] = raw_pub.dt.date
        df["effective_trade_date"] = [date_map.get(d, d) for d in eff_ts.dt.date]

        # Standardize & align metric names so both TDX/AkShare & Baostock names work seamlessly
        df["eps"] = pd.to_numeric(raw.loc[idx, "每股收益"], errors="coerce")
        df["epsTTM"] = df["eps"]
        df["MBRevenue"] = pd.to_numeric(raw.loc[idx, "营业总收入-营业总收入"], errors="coerce")
        df["rev_yoy"] = pd.to_numeric(raw.loc[idx, "营业总收入-同比增长"], errors="coerce") / 100.0
        df["rev_qoq"] = pd.to_numeric(raw.loc[idx, "营业总收入-季度环比增长"], errors="coerce") / 100.0
        df["netProfit"] = pd.to_numeric(raw.loc[idx, "净利润-净利润"], errors="coerce")
        df["YOYNI"] = pd.to_numeric(raw.loc[idx, "净利润-同比增长"], errors="coerce") / 100.0
        df["YOYPNI"] = df["YOYNI"]  # Proxy in yjbb summary; exact扣非 available when detailed table present
        df["profit_qoq"] = pd.to_numeric(raw.loc[idx, "净利润-季度环比增长"], errors="coerce") / 100.0
        df["bps"] = pd.to_numeric(raw.loc[idx, "每股净资产"], errors="coerce")
        df["roeAvg"] = pd.to_numeric(raw.loc[idx, "净资产收益率"], errors="coerce") / 100.0
        df["ocfps"] = pd.to_numeric(raw.loc[idx, "每股经营现金流量"], errors="coerce")
        df["gpMargin"] = pd.to_numeric(raw.loc[idx, "销售毛利率"], errors="coerce") / 100.0
        df["npMargin"] = np.where(df["MBRevenue"] > 0, df["netProfit"] / df["MBRevenue"], np.nan)
        df["industry_name"] = raw.loc[idx, "所处行业"].fillna("").astype(str).str.strip()

        df = df.drop_duplicates(subset=["code", "stat_date"], keep="last").reset_index(drop=True)

        ind_snap = df.loc[df["industry_name"] != "", ["code", "code_name", "industry_name"]].copy()
        if not ind_snap.empty:
            ind_snap["snapshot_date"] = stat_date_str
            ind_snap["update_date"] = stat_date_str
            ind_snap["industry"] = ind_snap["industry_name"]
            ind_snap["industry_code"] = ind_snap["industry_name"]
            ind_snap["industry_category"] = ind_snap["industry_name"]
            ind_snap["classification"] = "东财行业分类"

        return df, ind_snap

    @staticmethod
    def _clean_ak_forecast(raw: pd.DataFrame, stat_date_str: str) -> pd.DataFrame:
        out = pd.DataFrame()
        out["code"] = raw["股票代码"].map(_normalize_6digit_to_bs_code)
        out = out[out["code"].str.startswith(("sh.", "sz.", "bj."))].copy()
        idx = out.index
        out["stat_date"] = pd.to_datetime(stat_date_str).date()
        pub_col = "公告日期" if "公告日期" in raw.columns else raw.columns[-1]
        out["pub_date"] = pd.to_datetime(raw.loc[idx, pub_col], errors="coerce").dt.date
        out["forecast_type"] = raw.loc[idx, "预告类型"].astype(str) if "预告类型" in raw.columns else ""
        out["abstract"] = raw.loc[idx, "业绩变动原因"].astype(str) if "业绩变动原因" in raw.columns else ""
        chg_col = "业绩变动幅度" if "业绩变动幅度" in raw.columns else None
        chg_val = pd.to_numeric(raw.loc[idx, chg_col], errors="coerce") if chg_col else np.nan
        out["chg_pct_up"] = chg_val
        out["chg_pct_down"] = chg_val
        out["chg_pct_mid"] = chg_val
        return out.dropna(subset=["code", "pub_date"]).reset_index(drop=True)

    @staticmethod
    def _clean_ak_express(raw: pd.DataFrame, stat_date_str: str) -> pd.DataFrame:
        out = pd.DataFrame()
        out["code"] = raw["股票代码"].map(_normalize_6digit_to_bs_code)
        out = out[out["code"].str.startswith(("sh.", "sz.", "bj."))].copy()
        idx = out.index
        out["stat_date"] = pd.to_datetime(stat_date_str).date()
        pub_col = "公告日期" if "公告日期" in raw.columns else raw.columns[-1]
        out["pub_date"] = pd.to_datetime(raw.loc[idx, pub_col], errors="coerce").dt.date
        out["update_date"] = out["pub_date"]
        out["eps_diluted"] = pd.to_numeric(raw.loc[idx].get("每股收益"), errors="coerce")
        out["revenue_yoy"] = pd.to_numeric(raw.loc[idx].get("营业收入-同比增长"), errors="coerce") / 100.0
        out["op_profit_yoy"] = pd.to_numeric(raw.loc[idx].get("净利润-同比增长"), errors="coerce") / 100.0
        out["roe_wa"] = pd.to_numeric(raw.loc[idx].get("净资产收益率"), errors="coerce")
        out["total_asset"] = np.nan
        out["net_asset"] = pd.to_numeric(raw.loc[idx].get("每股净资产"), errors="coerce")
        out["eps_chg_pct"] = out["op_profit_yoy"]
        return out.dropna(subset=["code", "pub_date"]).reset_index(drop=True)

    # ------------------------------------------------------------------
    # 5. Enrich & Persist Annual Bars + Market Breadth (with BSE Siphon!)
    # ------------------------------------------------------------------
    def build_and_commit_annual_bars(
        self,
        raw_stock_bars: pd.DataFrame,
        raw_xdxr: pd.DataFrame,
        fin_meta: pd.DataFrame,
        sec: pd.DataFrame,
        pit_fin: pd.DataFrame,
        cal: pd.DataFrame,
    ) -> str:
        """Compute xdxr adjustment factors, PIT shares, PIT PE/PB, enrich annual partitions, and run 6-gate QA."""
        logger.info("Computing exact ex-right preclose, cumulative adjust factors & PIT shares across all bars...")
        bars_prep, af_df, div_df = compute_adjust_factors_and_shares_from_xdxr(
            bars_df=raw_stock_bars,
            raw_xdxr_df=raw_xdxr,
            fin_meta_df=fin_meta,
        )
        if not af_df.empty:
            atomic_write_parquet(af_df, self.adjust_factors_path)
        if not div_df.empty:
            atomic_write_parquet(div_df, self.dividends_path)

        warm_str = self.config.history_range.warmup_start_date
        bars_prep = bars_prep[bars_prep["date"].astype(str).str.slice(0, 10) >= warm_str].reset_index(drop=True)

        # Attach PIT PB_MRQ & PE_TTM approximation from disclosed PIT bps & eps where available
        bars_prep["peTTM"] = np.nan
        bars_prep["pbMRQ"] = np.nan
        bars_prep["psTTM"] = np.nan
        bars_prep["pcfNcfTTM"] = np.nan
        if pit_fin is not None and not pit_fin.empty:
            pf = pit_fin[["code", "effective_trade_date", "stat_date", "eps", "bps", "ocfps"]].copy()
            pf["code"] = pf["code"].astype(str)
            pf["eff_dt"] = pd.to_datetime(pf["effective_trade_date"], errors="coerce").astype("datetime64[ns]")
            # Annualize cumulative quarterly EPS (Q1*4, Q2*2, Q3*4/3, Q4*1) for clean PIT PE approximation
            q_month = pd.to_datetime(pf["stat_date"], errors="coerce").dt.month
            ann_mult = np.where(q_month == 3, 4.0, np.where(q_month == 6, 2.0, np.where(q_month == 9, 4.0 / 3.0, 1.0)))
            pf["ann_eps"] = pf["eps"] * ann_mult
            pf["ann_ocfps"] = pf["ocfps"] * ann_mult
            pf = pf.dropna(subset=["eff_dt"]).sort_values(["eff_dt", "code"], kind="mergesort").reset_index(drop=True)

            bars_prep["dt_key"] = pd.to_datetime(bars_prep["date"]).astype("datetime64[ns]")
            bars_prep = bars_prep.sort_values(["dt_key", "code"], kind="mergesort").reset_index(drop=True)
            m_val = pd.merge_asof(
                bars_prep,
                pf[["code", "eff_dt", "ann_eps", "bps", "ann_ocfps"]],
                left_on="dt_key",
                right_on="eff_dt",
                by="code",
                direction="backward",
            )
            bars_prep["peTTM"] = np.where(m_val["ann_eps"].abs() > 1e-4, m_val["close"] / m_val["ann_eps"], np.nan)
            bars_prep["pbMRQ"] = np.where(m_val["bps"] > 1e-4, m_val["close"] / m_val["bps"], np.nan)
            bars_prep["pcfNcfTTM"] = np.where(m_val["ann_ocfps"].abs() > 1e-4, m_val["close"] / m_val["ann_ocfps"], np.nan)
            bars_prep = bars_prep.drop(columns=["dt_key"])

        # ST flag from current security name (Note: TDX does not keep historical daily ST transition log;
        # current ST/*ST/退 stocks are marked conservatively, and Baostock supplement can refine historical ST)
        st_codes = set(
            sec.loc[sec["code_name"].astype(str).str.upper().str.contains("ST|退"), "code"]
        )
        bars_prep["isST"] = bars_prep["code"].isin(st_codes).astype(np.int8)
        bars_prep["tradestatus"] = np.where(bars_prep["volume"] > 0, 1, 0).astype(np.int8)
        bars_prep = bars_prep.rename(columns={"pct_chg": "pctChg"})

        max_bar_date = str(bars_prep["date"].astype(str).str.slice(0, 10).max())
        open_dates = sorted(
            str(d)
            for d in cal.loc[
                cal["is_trading_day"]
                & (cal["calendar_date"].astype(str) >= warm_str)
                & (cal["calendar_date"].astype(str) <= max_bar_date),
                "calendar_date",
            ]
        )
        expected_by_year: dict[int, set[str]] = {}
        for d in open_dates:
            expected_by_year.setdefault(int(d[:4]), set()).add(d)

        bars_prep["year_int"] = bars_prep["date"].astype(str).str.slice(0, 4).astype(int)
        prev_tail_shares: pd.Series | None = None

        for year in sorted(expected_by_year.keys()):
            sub_raw = bars_prep[bars_prep["year_int"] == year].drop(columns=["year_int"]).copy()
            if sub_raw.empty:
                continue
            enriched_yr, prev_tail_shares = enrich_annual_bars(
                raw_bars=sub_raw,
                securities_master=sec,
                adjust_factors=af_df,
                prev_year_tail_shares=prev_tail_shares,
                min_ipo_days_for_trading=self.config.min_ipo_days_for_trading,
            )
            stats = self.qa.validate_daily_bars_partition(
                enriched_yr, year=year, expected_trade_dates=expected_by_year[year]
            )
            atomic_write_parquet(enriched_yr, self.bars_year_path(year))
            logger.info(
                "Committed bars_%d.parquet: %d rows, %d days [%s .. %s], stocks/day=%d..%d",
                year, stats["num_rows"], stats["num_dates"],
                stats["min_date"], stats["max_date"],
                stats["min_daily_stocks"], stats["max_daily_stocks"],
            )

        st = self.state_store.load()
        st["provider"] = "tdx_akshare"
        st["completed_years"] = sorted(expected_by_year.keys())
        st.setdefault("watermarks", {})["daily_bars_last_date"] = max_bar_date
        st["watermarks"]["adjust_factors_last_date"] = max_bar_date
        self.state_store.save(st)

        self.rebuild_market_breadth_daily()
        return max_bar_date

    def rebuild_market_breadth_daily(self) -> pd.DataFrame:
        """Aggregate full-market & per-board (incl. BSE 北交所虹吸占比!) daily breadth & sentiment ledger."""
        bars_glob = str(self.root / "bars" / "bars_*.parquet")
        con = duckdb.connect(":memory:")
        breadth_df = con.execute(
            f"""
            SELECT
                date,
                COUNT(*) AS total_listed_count,
                SUM(CASE WHEN NOT is_suspended THEN 1 ELSE 0 END) AS active_trading_count,
                SUM(CASE WHEN is_suspended THEN 1 ELSE 0 END) AS suspended_count,
                SUM(CASE WHEN is_st THEN 1 ELSE 0 END) AS st_count,
                SUM(CASE WHEN is_tradable_universe THEN 1 ELSE 0 END) AS tradable_pool_count,
                SUM(COALESCE(amount, 0)) AS total_amount,
                SUM(CASE WHEN board = 'MAIN' THEN COALESCE(amount, 0) ELSE 0 END) AS main_amount,
                SUM(CASE WHEN board = 'CHINEXT' THEN COALESCE(amount, 0) ELSE 0 END) AS chinext_amount,
                SUM(CASE WHEN board = 'STAR' THEN COALESCE(amount, 0) ELSE 0 END) AS star_amount,
                SUM(CASE WHEN board = 'BSE' THEN COALESCE(amount, 0) ELSE 0 END) AS bse_amount,
                CASE
                    WHEN SUM(COALESCE(amount, 0)) > 0
                    THEN SUM(CASE WHEN board = 'BSE' THEN COALESCE(amount, 0) ELSE 0 END) / SUM(COALESCE(amount, 0))
                    ELSE 0.0
                END AS bse_turnover_share,
                SUM(CASE WHEN NOT is_suspended AND pct_chg > 0 THEN 1 ELSE 0 END) AS adv_count,
                SUM(CASE WHEN NOT is_suspended AND pct_chg < 0 THEN 1 ELSE 0 END) AS dec_count,
                SUM(CASE WHEN NOT is_suspended AND pct_chg = 0 THEN 1 ELSE 0 END) AS flat_count,
                MEDIAN(CASE WHEN NOT is_suspended THEN pct_chg ELSE NULL END) AS median_pct_chg,
                SUM(CASE WHEN is_limit_up_close AND NOT is_st THEN 1 ELSE 0 END) AS limit_up_non_st_count,
                SUM(CASE WHEN is_one_word_limit_up AND NOT is_st THEN 1 ELSE 0 END) AS one_word_up_non_st_count,
                SUM(CASE WHEN is_limit_down_close AND NOT is_st THEN 1 ELSE 0 END) AS limit_down_non_st_count,
                SUM(CASE WHEN is_one_word_limit_down AND NOT is_st THEN 1 ELSE 0 END) AS one_word_down_non_st_count,
                SUM(CASE WHEN is_failed_limit_up AND NOT is_st THEN 1 ELSE 0 END) AS failed_limit_up_non_st_count,
                CASE
                    WHEN SUM(CASE WHEN (is_limit_up_close OR is_failed_limit_up) AND NOT is_st THEN 1 ELSE 0 END) > 0
                    THEN CAST(SUM(CASE WHEN is_failed_limit_up AND NOT is_st THEN 1 ELSE 0 END) AS DOUBLE)
                         / SUM(CASE WHEN (is_limit_up_close OR is_failed_limit_up) AND NOT is_st THEN 1 ELSE 0 END)
                    ELSE 0.0
                END AS failed_limit_up_rate
            FROM read_parquet('{bars_glob}')
            GROUP BY date
            ORDER BY date
            """
        ).df()
        con.close()
        breadth_df["date"] = pd.to_datetime(breadth_df["date"]).dt.date
        atomic_write_parquet(breadth_df, self.market_breadth_path)
        logger.info("Rebuilt market_breadth_daily.parquet (%d trading days, incl. BSE siphon share).", len(breadth_df))
        return breadth_df

    # ------------------------------------------------------------------
    # 6. High-Level Bootstrap & Fast 15:10 Daily Incremental Update
    # ------------------------------------------------------------------
    def run_bootstrap(
        self,
        include_quarterly_financials: bool = True,
        force_download_zips: bool = False,
        force_xdxr: bool = False,
    ) -> dict[str, Any]:
        """Execute full 2016..present data foundation build via TDX + AkShare."""
        t0 = time.time()
        cal = self.sync_trade_calendar()
        zips = self._download_tdx_vipdoc_zips(force_refresh=force_download_zips)
        stock_bars, index_bars, first_bar_dates = self._parse_all_vipdoc_archives(zips)

        if not index_bars.empty:
            atomic_write_parquet(index_bars, self.indices_daily_path)
            max_idx_date = str(index_bars["date"].astype(str).str.slice(0, 10).max())
            self.state_store.update_watermark("indices_last_date", max_idx_date, {"indices_rows": len(index_bars)})

        sec_df, raw_xdxr, fin_meta = self.sync_tdx_directory_and_xdxr(
            stock_codes_in_bars=stock_bars["code"].unique().tolist(),
            index_codes_in_bars=index_bars["code"].unique().tolist() if not index_bars.empty else [],
            first_bar_dates=first_bar_dates,
            force_xdxr=force_xdxr,
        )

        pit_fin = pd.DataFrame()
        if include_quarterly_financials:
            pit_fin = self.sync_pit_financials_and_industry(cal, refresh_recent_quarters=1, sync_forecasts=True)
        elif self.pit_financials_path.exists():
            pit_fin = pd.read_parquet(self.pit_financials_path)

        max_bar_date = self.build_and_commit_annual_bars(
            raw_stock_bars=stock_bars,
            raw_xdxr=raw_xdxr,
            fin_meta=fin_meta,
            sec=sec_df,
            pit_fin=pit_fin,
            cal=cal,
        )

        elapsed = round(time.time() - t0, 1)
        self.state_store.update_watermark("last_full_sync_date", max_bar_date, {"last_bootstrap_elapsed_sec": elapsed})
        logger.info("TDX + AkShare Bootstrap complete up to %s in %.1fs.", max_bar_date, elapsed)
        return self.state_store.load()

    def run_daily_update(self, sync_recent_financials: bool = False) -> dict[str, Any]:
        """Routine daily incremental sync (~20s at 15:10 PM right after close, or multi-day catch-up via TDX zips)."""
        t0 = time.time()
        cal = self.sync_trade_calendar()
        st = self.state_store.load()
        last_bars_date = st.get("watermarks", {}).get("daily_bars_last_date")
        if not last_bars_date or not self.securities_path.exists():
            raise RuntimeError("Data foundation not initialized. Run `stock-sd bootstrap` first.")

        now_cn = datetime.now(CN_TZ)
        today_str = now_cn.strftime("%Y-%m-%d")
        # Only consider today closed if China time >= 15:05
        cutoff_str = today_str if (now_cn.hour > 15 or (now_cn.hour == 15 and now_cn.minute >= 5)) else (
            (now_cn - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        )

        pending_dates = sorted(
            str(d)
            for d in cal.loc[
                cal["is_trading_day"]
                & (cal["calendar_date"].astype(str) > last_bars_date)
                & (cal["calendar_date"].astype(str) <= cutoff_str),
                "calendar_date",
            ]
        )

        if not pending_dates:
            logger.info("Local data lake is already up to date at %s.", last_bars_date)
            return {
                "status": "up_to_date",
                "provider": "tdx_akshare",
                "latest_date": last_bars_date,
                "new_dates_synced": [],
                "elapsed_sec": round(time.time() - t0, 2),
            }

        # Multi-day catch-up (>1 missed trading days): refresh official TDX archives if already updated
        if len(pending_dates) > 1:
            logger.info("Detected %d missed trading days (%s .. %s); refreshing via official TDX archives...",
                        len(pending_dates), pending_dates[0], pending_dates[-1])
            self.run_bootstrap(
                include_quarterly_financials=sync_recent_financials,
                force_download_zips=True,
                force_xdxr=True,
            )
            new_last = self.state_store.load().get("watermarks", {}).get("daily_bars_last_date", last_bars_date)
            if new_last >= pending_dates[-1]:
                return {
                    "status": "updated_via_tdx_archive",
                    "provider": "tdx_akshare",
                    "latest_date": new_last,
                    "new_dates_synced": [d for d in pending_dates if d <= new_last],
                    "elapsed_sec": round(time.time() - t0, 2),
                }
            # If TDX evening zip hasn't included today's final day yet, fall through to 15:10 fast spot for today!
            last_bars_date = new_last
            pending_dates = [d for d in pending_dates if d > last_bars_date]
            if not pending_dates:
                return {"status": "up_to_date", "latest_date": new_last, "new_dates_synced": []}

        # Single-day 15:10 PM Fast Cross-Section Update via Sina OHLCV + Tencent Valuation/Turnover + TDX XDXR check
        target_date = pending_dates[-1]
        year = int(target_date[:4])
        logger.info("Running 15:10 fast EOD cross-section update for %s (Sina OHLCV + Tencent Valuation + TDX XDXR)...",
                    target_date)

        sina_df = ak.stock_zh_a_spot_sina()
        tx_df = ak.stock_zh_a_spot_tx()

        sina_df["code"] = sina_df["代码"].map(_normalize_6digit_to_bs_code)
        sina_df = sina_df[sina_df["code"].str.startswith(("sh.", "sz.", "bj."))].drop_duplicates("code")

        tx_df["code"] = tx_df["code"].map(_normalize_6digit_to_bs_code)
        tx_map_turn = dict(zip(tx_df["code"], pd.to_numeric(tx_df["hsl"], errors="coerce")))
        tx_map_pe = dict(zip(tx_df["code"], pd.to_numeric(tx_df["pe_ttm"], errors="coerce")))
        tx_map_pb = dict(zip(tx_df["code"], pd.to_numeric(tx_df["pn"], errors="coerce")))

        spot_raw = pd.DataFrame(
            {
                "date": target_date,
                "code": sina_df["code"].to_numpy(),
                "open": pd.to_numeric(sina_df["今开"], errors="coerce").to_numpy(),
                "high": pd.to_numeric(sina_df["最高"], errors="coerce").to_numpy(),
                "low": pd.to_numeric(sina_df["最低"], errors="coerce").to_numpy(),
                "close": pd.to_numeric(sina_df["最新价"], errors="coerce").to_numpy(),
                "preclose": pd.to_numeric(sina_df["昨收"], errors="coerce").to_numpy(),
                "volume": pd.to_numeric(sina_df["成交量"], errors="coerce").fillna(0).to_numpy(),
                "amount": pd.to_numeric(sina_df["成交额"], errors="coerce").fillna(0).to_numpy(),
                "pctChg": pd.to_numeric(sina_df["涨跌幅"], errors="coerce").fillna(0).to_numpy(),
            }
        )
        spot_raw["turn"] = spot_raw["code"].map(tx_map_turn).fillna(0.0)
        spot_raw["peTTM"] = spot_raw["code"].map(tx_map_pe)
        spot_raw["pbMRQ"] = spot_raw["code"].map(tx_map_pb)
        spot_raw["psTTM"] = np.nan
        spot_raw["pcfNcfTTM"] = np.nan
        spot_raw["tradestatus"] = np.where((spot_raw["volume"] > 0) & (spot_raw["open"] > 0), 1, 0).astype(np.int8)
        spot_raw["isST"] = sina_df["名称"].astype(str).str.upper().str.contains("ST|退").astype(np.int8).to_numpy()

        sec_df = pd.read_parquet(self.securities_path)
        af_df = pd.read_parquet(self.adjust_factors_path) if self.adjust_factors_path.exists() else pd.DataFrame()

        # Detect ex-dividend corporate actions today by comparing spot `preclose(T)` vs yesterday's `close(T-1)`!
        prev_yr_file = self.bars_year_path(int(last_bars_date[:4]))
        prev_df = pd.read_parquet(prev_yr_file)
        prev_closes = dict(
            zip(
                prev_df.loc[prev_df["date"].astype(str).str.slice(0, 10) == last_bars_date, "code"],
                prev_df.loc[prev_df["date"].astype(str).str.slice(0, 10) == last_bars_date, "close"],
            )
        )

        corp_action_rows: list[dict[str, Any]] = []
        last_back_map = (
            af_df.sort_values(["code", "divid_operate_date"]).groupby("code")["back_adjust_factor"].last().to_dict()
            if not af_df.empty
            else {}
        )
        for row in spot_raw.itertuples(index=False):
            p_prev = prev_closes.get(row.code)
            if p_prev and p_prev > 0 and row.preclose and row.preclose > 0:
                if abs(p_prev - row.preclose) >= 0.015:
                    step = p_prev / row.preclose
                    new_back = float(last_back_map.get(row.code, 1.0)) * step
                    corp_action_rows.append(
                        {
                            "code": row.code,
                            "divid_operate_date": pd.to_datetime(target_date).date(),
                            "fore_adjust_factor": 1.0,
                            "back_adjust_factor": new_back,
                            "adjust_factor": step,
                        }
                    )

        if corp_action_rows:
            logger.info("Detected %d ex-dividend stocks on %s via preclose jump; updating adjust_factors...",
                        len(corp_action_rows), target_date)
            af_df = pd.concat([af_df, pd.DataFrame(corp_action_rows)], ignore_index=True)
            af_df = af_df.drop_duplicates(subset=["code", "divid_operate_date"], keep="last")
            af_df = af_df.sort_values(["code", "divid_operate_date"]).reset_index(drop=True)
            atomic_write_parquet(af_df, self.adjust_factors_path)

        # Merge onto current year's partition
        yr_file = self.bars_year_path(year)
        existing_yr = pd.read_parquet(yr_file) if yr_file.exists() else pd.DataFrame()
        prev_tail_shares: pd.Series | None = None
        if (year - 1) in st.get("completed_years", []) and self.bars_year_path(year - 1).exists():
            prev_y_df = pd.read_parquet(self.bars_year_path(year - 1), columns=["code", "date", "est_float_shares"])
            prev_tail_shares = (
                prev_y_df.dropna(subset=["est_float_shares"])
                .sort_values(["code", "date"])
                .groupby("code", sort=False)["est_float_shares"]
                .last()
            )

        if not existing_yr.empty:
            kept = existing_yr[existing_yr["date"].astype(str).str.slice(0, 10) != target_date][RAW_BAR_EXTRACT_COLS].copy()
            kept = kept.rename(
                columns={
                    "pct_chg": "pctChg",
                    "pe_ttm": "peTTM",
                    "pb_mrq": "pbMRQ",
                    "ps_ttm": "psTTM",
                    "pcf_ncf_ttm": "pcfNcfTTM",
                }
            )
            kept["isST"] = kept["is_st"].astype(np.int8)
            kept = kept.drop(columns=["is_st"])
            combined_raw = pd.concat([kept, spot_raw], ignore_index=True)
            expected_dates = set(existing_yr["date"].astype(str).str.slice(0, 10)) | {target_date}
        else:
            combined_raw = spot_raw
            expected_dates = {target_date}

        enriched_yr, _ = enrich_annual_bars(
            raw_bars=combined_raw,
            securities_master=sec_df,
            adjust_factors=af_df,
            prev_year_tail_shares=prev_tail_shares,
            min_ipo_days_for_trading=self.config.min_ipo_days_for_trading,
        )
        self.qa.validate_daily_bars_partition(enriched_yr, year=year, expected_trade_dates=expected_dates)
        atomic_write_parquet(enriched_yr, yr_file)

        # Update indices daily via Sina index spot
        try:
            idx_spot = ak.stock_zh_index_spot_sina()
            if idx_spot is not None and not idx_spot.empty:
                idx_spot["code"] = idx_spot["代码"].map(_normalize_6digit_to_bs_code)
                idx_new = pd.DataFrame(
                    {
                        "date": pd.to_datetime(target_date).date(),
                        "code": idx_spot["code"],
                        "open": pd.to_numeric(idx_spot["今开"], errors="coerce"),
                        "high": pd.to_numeric(idx_spot["最高"], errors="coerce"),
                        "low": pd.to_numeric(idx_spot["最低"], errors="coerce"),
                        "close": pd.to_numeric(idx_spot["最新价"], errors="coerce"),
                        "preclose": pd.to_numeric(idx_spot["昨收"], errors="coerce"),
                        "volume": pd.to_numeric(idx_spot["成交量"], errors="coerce").fillna(0).astype(np.int64),
                        "amount": pd.to_numeric(idx_spot["成交额"], errors="coerce").fillna(0.0),
                        "pct_chg": pd.to_numeric(idx_spot["涨跌幅"], errors="coerce").fillna(0.0),
                    }
                )
                old_idx = pd.read_parquet(self.indices_daily_path) if self.indices_daily_path.exists() else pd.DataFrame()
                if not old_idx.empty:
                    idx_new = idx_new[idx_new["code"].isin(set(old_idx["code"]))]
                    merged_idx = pd.concat([old_idx, idx_new], ignore_index=True)
                else:
                    merged_idx = idx_new
                merged_idx = merged_idx.drop_duplicates(subset=["code", "date"], keep="last")
                merged_idx = merged_idx.sort_values(["code", "date"]).reset_index(drop=True)
                atomic_write_parquet(merged_idx, self.indices_daily_path)
                self.state_store.update_watermark("indices_last_date", target_date)
        except Exception as exc:
            logger.warning("Index spot fast update warning: %s", exc)

        self.rebuild_market_breadth_daily()

        if sync_recent_financials:
            self.sync_pit_financials_and_industry(cal, refresh_recent_quarters=2, sync_forecasts=True)

        elapsed = round(time.time() - t0, 2)
        self.state_store.update_watermark("daily_bars_last_date", target_date, {"last_daily_elapsed_sec": elapsed})
        self.state_store.update_watermark("adjust_factors_last_date", target_date)
        return {
            "status": "updated",
            "provider": "tdx_akshare",
            "latest_date": target_date,
            "new_dates_synced": [target_date],
            "corporate_actions_detected": len(corp_action_rows),
            "elapsed_sec": elapsed,
        }
