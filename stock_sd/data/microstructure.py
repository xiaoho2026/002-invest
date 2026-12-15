"""Deterministic A-share microstructure, board classification, price limits, and bar enrichment."""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP
import numpy as np
import pandas as pd

# Registration-based reform effective dates for price limits:
CHINEXT_20PCT_START_DATE = "2020-08-24"
STAR_START_DATE = "2019-07-22"
MAIN_REG_IPO_5D_START_DATE = "2023-04-10"


def classify_security_board(code: str, security_type: str = "1") -> str:
    """Classify Baostock code ('sh.600000', 'sz.302132', etc.) into A-share board."""
    if security_type == "2":
        return "INDEX"
    if security_type == "5":
        return "ETF"
    if security_type != "1":
        return "OTHER"

    c = code.lower().strip()
    if c.startswith("sh."):
        num = c[3:]
        if num.startswith(("688", "689")):
            return "STAR"
        if num.startswith("60"):
            return "MAIN"
    elif c.startswith("sz."):
        num = c[3:]
        # ChiNext covers 300xxx, 301xxx, 302xxx+
        if num.startswith("30"):
            return "CHINEXT"
        if num.startswith("00"):
            return "MAIN"
    elif c.startswith("bj."):
        return "BSE"
    return "OTHER"


def normalize_symbol(code: str) -> str:
    """Convert 'sh.600000' -> '600000.SH'."""
    parts = code.strip().split(".")
    if len(parts) == 2:
        return f"{parts[1]}.{parts[0].upper()}"
    return code.upper()


def round_half_up_2(val: float) -> float:
    """Exact A-share tick rounding (0.01 RMB, ROUND_HALF_UP)."""
    if np.isnan(val) or val <= 0:
        return np.nan
    return float(Decimal(f"{val:.6f}").quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def compute_price_limits_vectorized(
    df: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute (limit_pct, limit_up_price, limit_down_price) accurately across A-share regime changes.

    Expects columns: ['date_str', 'board', 'preclose', 'is_st', 'ipo_date_str', 'days_since_ipo']
    Note:
    - IPO first 5 calendar/trading window under registration reform has no standard daily price limit
      (limit_pct = NaN); before registration reform IPO day 1 had +44%/-36% (also marked NaN for regular limit).
    - STAR (688/689): +-20% for both normal and ST.
    - CHINEXT (30x): >= 2020-08-24 +-20% for both normal and ST; < 2020-08-24 +-10% (ST +-5%).
    - MAIN (60x / 00x): +-10% normal, +-5% ST.
    - Exact ROUND_HALF_UP to 0.01 RMB: floor(preclose * (1 +- pct) * 100 + 0.5 + 1e-9) / 100.
    """
    n = len(df)
    if n == 0:
        empty = np.array([], dtype=np.float64)
        return empty, empty, empty

    board = df["board"].to_numpy()
    date_str = df["date_str"].to_numpy()
    is_st = df["is_st"].to_numpy(dtype=bool)
    preclose = df["preclose"].to_numpy(dtype=np.float64)
    ipo_date_str = df["ipo_date_str"].to_numpy()
    days_since_ipo = df["days_since_ipo"].to_numpy(dtype=np.float64)

    limit_pct = np.full(n, 0.10, dtype=np.float64)

    # Main board ST -> 5%
    is_main = board == "MAIN"
    limit_pct[is_main & is_st] = 0.05

    # STAR -> always 20% (including ST)
    is_star = board == "STAR"
    limit_pct[is_star] = 0.20

    # ChiNext -> before 2020-08-24: 10% (ST 5%); on/after 2020-08-24: 20% (including ST)
    is_cyb = board == "CHINEXT"
    cyb_reg = is_cyb & (date_str >= CHINEXT_20PCT_START_DATE)
    cyb_old_st = is_cyb & (date_str < CHINEXT_20PCT_START_DATE) & is_st
    limit_pct[cyb_reg] = 0.20
    limit_pct[cyb_old_st] = 0.05

    # BSE -> 30%
    limit_pct[board == "BSE"] = 0.30

    # Non-standard IPO window:
    # 1. Exact IPO day for all boards
    no_regular_limit = (date_str == ipo_date_str)
    # 2. First 7 calendar days (~5 trading days) for registration-based IPOs
    reg_ipo = (
        is_star
        | (is_cyb & (ipo_date_str >= CHINEXT_20PCT_START_DATE))
        | (is_main & (ipo_date_str >= MAIN_REG_IPO_5D_START_DATE))
    ) & (days_since_ipo >= 0) & (days_since_ipo <= 6)
    no_regular_limit = no_regular_limit | reg_ipo | np.isnan(preclose) | (preclose <= 0)

    limit_pct[no_regular_limit] = np.nan

    # Exact decimal half-up rounding in integer cents (preclose in A-shares has 2 decimal places):
    # preclose_cents = round(preclose * 100)
    # e.g., preclose_cents * (100 + pct_int) / 100 -> exact half-up at 0.5 cent!
    preclose_cents = np.rint(preclose * 100.0)
    pct_int = np.rint(limit_pct * 100.0)  # 5, 10, 20, 30

    up_cents = np.floor((preclose_cents * (100.0 + pct_int)) / 100.0 + 0.5 + 1e-8)
    dn_cents = np.floor((preclose_cents * (100.0 - pct_int)) / 100.0 + 0.5 + 1e-8)

    limit_up = np.where(np.isnan(limit_pct), np.nan, up_cents / 100.0)
    limit_dn = np.where(np.isnan(limit_pct), np.nan, dn_cents / 100.0)
    return limit_pct, limit_up, limit_dn


def enrich_annual_bars(
    raw_bars: pd.DataFrame,
    securities_master: pd.DataFrame,
    adjust_factors: pd.DataFrame,
    prev_year_tail_shares: pd.Series | None = None,
    min_ipo_days_for_trading: int = 60,
) -> tuple[pd.DataFrame, pd.Series]:
    """Enrich raw Baostock daily bars for one year with cumulative adjust factors,
    circulating market cap, exact price limits, tradability flags, and return (enriched_df, last_float_shares).
    """
    if raw_bars.empty:
        return raw_bars, pd.Series(dtype=np.float64)

    df = raw_bars.copy()
    df["code"] = df["code"].astype(str)
    df["date_str"] = df["date"].astype(str).str.slice(0, 10)
    df["date"] = pd.to_datetime(df["date_str"]).astype("datetime64[ns]")

    num_cols = [
        "open", "high", "low", "close", "preclose",
        "volume", "amount", "turn", "pctChg",
        "peTTM", "pbMRQ", "psTTM", "pcfNcfTTM",
    ]
    for col in num_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df["tradestatus"] = pd.to_numeric(df["tradestatus"], errors="coerce").fillna(0).astype(np.int8)
    df["is_st"] = pd.to_numeric(df["isST"], errors="coerce").fillna(0).astype(np.int8) == 1
    df = df.rename(
        columns={
            "pctChg": "pct_chg",
            "peTTM": "pe_ttm",
            "pbMRQ": "pb_mrq",
            "psTTM": "ps_ttm",
            "pcfNcfTTM": "pcf_ncf_ttm",
        }
    )
    if "isST" in df.columns:
        df = df.drop(columns=["isST"])
    if "adjustflag" in df.columns:
        df = df.drop(columns=["adjustflag"])

    # Join securities master metadata (board, ipo_date, out_date)
    meta_cols = securities_master[["code", "board", "ipo_date", "out_date"]].drop_duplicates("code").copy()
    meta_cols["code"] = meta_cols["code"].astype(str)
    meta_cols["ipo_date_str"] = meta_cols["ipo_date"].astype(str).replace({"NaT": "", "None": ""}).str.slice(0, 10)
    meta_cols["ipo_dt"] = pd.to_datetime(meta_cols["ipo_date"], errors="coerce").astype("datetime64[ns]")
    meta_cols["out_dt"] = pd.to_datetime(meta_cols["out_date"], errors="coerce").astype("datetime64[ns]")

    df = df.merge(meta_cols[["code", "board", "ipo_date_str", "ipo_dt", "out_dt"]], on="code", how="left")
    missing_board = df["board"].isna()
    if missing_board.any():
        df.loc[missing_board, "board"] = df.loc[missing_board, "code"].map(lambda c: classify_security_board(c, "1"))
    df["ipo_date_str"] = df["ipo_date_str"].fillna("")

    df["days_since_ipo"] = (df["date"] - df["ipo_dt"]).dt.days.astype("float64")

    # Sort strictly by (date, code) for merge_asof (pandas merge_asof requires left/right sorted by on-key!)
    df = df.sort_values(["date", "code"], kind="mergesort").reset_index(drop=True)

    # Merge cumulative backward adjust factor via ASOF on (code, date >= divid_operate_date)
    if not adjust_factors.empty:
        af = adjust_factors[["code", "divid_operate_date", "back_adjust_factor"]].copy()
        af["code"] = af["code"].astype(str)
        af["divid_operate_date"] = pd.to_datetime(af["divid_operate_date"], errors="coerce").astype("datetime64[ns]")
        af["back_adjust_factor"] = pd.to_numeric(af["back_adjust_factor"], errors="coerce")
        af = af.dropna(subset=["divid_operate_date", "back_adjust_factor"])
        af = af.sort_values(["divid_operate_date", "code"], kind="mergesort").reset_index(drop=True)
        merged = pd.merge_asof(
            df,
            af,
            left_on="date",
            right_on="divid_operate_date",
            by="code",
            direction="backward",
        )
        df["cum_adj_factor"] = merged["back_adjust_factor"].fillna(1.0).astype(np.float64)
    else:
        df["cum_adj_factor"] = 1.0

    # Sort by (code, date) for per-stock time-series share estimation & forward fill
    df = df.sort_values(["code", "date"], kind="mergesort").reset_index(drop=True)

    # Derive circulating shares: volume (shares) / (turn / 100.0) when turn > 0.001% and volume > 0
    valid_turn = (df["turn"] > 0.001) & (df["volume"] > 0)
    raw_shares = np.where(valid_turn, df["volume"] / (df["turn"] / 100.0), np.nan)
    df["est_float_shares"] = raw_shares

    # Seed first missing row per stock from previous year's tail if suspended at start of year
    if prev_year_tail_shares is not None and not prev_year_tail_shares.empty:
        first_idx = df.groupby("code", sort=False).head(1).index
        first_codes = df.loc[first_idx, "code"]
        need_seed = df.loc[first_idx, "est_float_shares"].isna()
        seed_indices = first_idx[need_seed.to_numpy()]
        if len(seed_indices) > 0:
            df.loc[seed_indices, "est_float_shares"] = df.loc[seed_indices, "code"].map(prev_year_tail_shares).to_numpy()

    df["est_float_shares"] = df.groupby("code", sort=False)["est_float_shares"].ffill()
    df["est_float_shares"] = df.groupby("code", sort=False)["est_float_shares"].bfill()
    df["circ_mcap"] = df["close"] * df["est_float_shares"]

    last_shares = (
        df.dropna(subset=["est_float_shares"])
        .groupby("code", sort=False)["est_float_shares"]
        .last()
    )

    # Exact A-share price limits & microstructure flags
    limit_pct, limit_up, limit_dn = compute_price_limits_vectorized(df)
    df["limit_pct"] = limit_pct
    df["limit_up_price"] = limit_up
    df["limit_down_price"] = limit_dn

    eps = 1e-4
    has_limit = ~np.isnan(limit_up)
    is_susp = (df["tradestatus"] == 0) | (df["volume"].isna()) | (df["volume"] <= 0)
    df["is_suspended"] = is_susp

    active = ~is_susp & has_limit
    df["is_limit_up_close"] = active & (df["close"] >= df["limit_up_price"] - eps)
    df["is_limit_down_close"] = active & (df["close"] <= df["limit_down_price"] + eps)
    df["is_open_limit_up"] = active & (df["open"] >= df["limit_up_price"] - eps)
    df["is_open_limit_down"] = active & (df["open"] <= df["limit_down_price"] + eps)
    df["is_one_word_limit_up"] = (
        active
        & (df["low"] >= df["limit_up_price"] - eps)
        & (df["open"] == df["close"])
    )
    df["is_one_word_limit_down"] = (
        active
        & (df["high"] <= df["limit_down_price"] + eps)
        & (df["open"] == df["close"])
    )
    df["is_failed_limit_up"] = (
        active
        & (df["high"] >= df["limit_up_price"] - eps)
        & (df["close"] < df["limit_up_price"] - eps)
    )

    # Tradable universe flag: MAIN/CHINEXT/STAR, not suspended, not ST, IPO >= min_ipo_days, not in final delisting month
    in_target_boards = df["board"].isin(["MAIN", "CHINEXT", "STAR"])
    mature_ipo = df["days_since_ipo"].isna() | (df["days_since_ipo"] >= min_ipo_days_for_trading)
    not_delisting_tail = df["out_dt"].isna() | ((df["out_dt"] - df["date"]).dt.days > 30)
    df["is_tradable_universe"] = in_target_boards & (~is_susp) & (~df["is_st"]) & mature_ipo & not_delisting_tail

    # Clean up helper columns and enforce stable column order
    df["date"] = df["date"].dt.date
    df["days_since_ipo"] = df["days_since_ipo"].fillna(-1).astype(np.int32)

    ordered_cols = [
        "date", "code", "board",
        "open", "high", "low", "close", "preclose",
        "volume", "amount", "turn", "pct_chg",
        "pe_ttm", "pb_mrq", "ps_ttm", "pcf_ncf_ttm",
        "cum_adj_factor", "est_float_shares", "circ_mcap",
        "tradestatus", "is_suspended", "is_st", "days_since_ipo",
        "limit_pct", "limit_up_price", "limit_down_price",
        "is_limit_up_close", "is_limit_down_close",
        "is_open_limit_up", "is_open_limit_down",
        "is_one_word_limit_up", "is_one_word_limit_down",
        "is_failed_limit_up", "is_tradable_universe",
    ]
    return df[ordered_cols], last_shares
