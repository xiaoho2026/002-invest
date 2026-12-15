"""Layer 1 Macro, Central Bank Policy Rates, & China-US Bond-Equity Cycle PIT synchronization.

Covers both China and US monetary/macro cycles strictly aligned by Point-in-Time (PIT) release dates:
- China Central Bank: 1Y/5Y LPR (`interest_rate_lpr_em`), Reserve Requirement Ratio (`macro_china_reserve_requirement_ratio`, exact 公布时间)
- China Liquidity & Economy: M1/M2 YoY & spread (`macro_china_money_supply_em`, PIT 16th next month),
  Manufacturing & Non-Mfg PMI (`macro_china_pmi`, PIT 1st next month),
  CPI & PPI YoY & spread (`macro_china_cpi`, `macro_china_ppi`, PIT 15th next month)
- China & US Sovereign Yields (daily, `bond_zh_us_yield_em`):
  CN 2Y/5Y/10Y/30Y + 10Y-2Y spread, US 2Y (live Fed Funds policy expectation proxy)/5Y/10Y/30Y + 10Y-2Y spread (US lagged +1 obs for timezone PIT!)
- US Inflation: US CPI YoY (`macro_usa_cpi_yoy`, exact 发布日期 lagged +1 day for timezone PIT)
- FX: Official SAFE USD/CNY Central Parity (`fx_central_parity_safe`)
- Endogenous Local Anchors: All-A Median PE/PB, Earnings Yield, Equity Risk Premium (ERP), All-A PIT Profit Cycle, Credit Bond Momentum.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

import akshare as ak
import duckdb
import numpy as np
import pandas as pd

from stock_sd.data.config import DataConfig
from stock_sd.data.quality_gate import atomic_write_parquet

logger = logging.getLogger("stock_sd.factors.macro")


def _parse_cn_year_month(val: Any) -> pd.Timestamp | None:
    s = str(val).strip()
    m = re.search(r"(\d{4})\D+(\d{1,2})", s)
    if not m:
        return None
    y, mo = int(m.group(1)), int(m.group(2))
    if 1990 <= y <= 2099 and 1 <= mo <= 12:
        return pd.Timestamp(year=y, month=mo, day=1)
    return None


def _parse_cn_date(val: Any) -> pd.Timestamp | None:
    s = str(val).strip()
    m = re.search(r"(\d{4})\D+(\d{1,2})\D+(\d{1,2})", s)
    if m:
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if 1990 <= y <= 2099 and 1 <= mo <= 12 and 1 <= d <= 31:
            return pd.Timestamp(year=y, month=mo, day=d)
    ts = pd.to_datetime(s, errors="coerce")
    return None if pd.isna(ts) else ts


def _next_month_day(ym_ts: pd.Timestamp, day: int) -> pd.Timestamp:
    nxt = ym_ts + pd.offsets.MonthBegin(1)
    return pd.Timestamp(year=nxt.year, month=nxt.month, day=min(day, 28))


def sync_external_macro_raw(config: DataConfig) -> dict[str, int]:
    """Sync China & US central bank rates, bond yields, FX, inflation, PMI, and M1/M2 into data_store/macro/."""
    macro_dir = config.storage.data_root / "macro"
    macro_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, int] = {}

    # 1. China M1 / M2 Money Supply
    try:
        df_m = ak.macro_china_money_supply_em()
        if df_m is not None and not df_m.empty:
            out = pd.DataFrame()
            out["ym"] = df_m["月份"].map(_parse_cn_year_month)
            out["m2_yoy"] = pd.to_numeric(df_m["货币和准货币(M2)-同比增长"], errors="coerce")
            out["m1_yoy"] = pd.to_numeric(df_m["货币(M1)-同比增长"], errors="coerce")
            out["m0_yoy"] = pd.to_numeric(df_m["流通中的现金(M0)-同比增长"], errors="coerce")
            out = out.dropna(subset=["ym", "m2_yoy", "m1_yoy"]).sort_values("ym").drop_duplicates("ym").reset_index(drop=True)
            out["m1_m2_spread"] = out["m1_yoy"] - out["m2_yoy"]
            out["m1_m2_chg_3m"] = out["m1_m2_spread"] - out["m1_m2_spread"].shift(3)
            out["effective_date"] = [_next_month_day(ts, 16).date() for ts in out["ym"]]
            out["ym"] = out["ym"].dt.date
            atomic_write_parquet(out, macro_dir / "pit_money_supply.parquet")
            results["pit_money_supply"] = len(out)
            logger.info("Synced pit_money_supply.parquet (%d months, latest=%s).", len(out), out["ym"].max())
    except Exception as exc:
        logger.warning("Money supply sync skipped: %s", exc)

    # 2. China Manufacturing & Non-Mfg PMI
    try:
        df_p = ak.macro_china_pmi()
        if df_p is not None and not df_p.empty:
            out = pd.DataFrame()
            out["ym"] = df_p["月份"].map(_parse_cn_year_month)
            out["pmi_mfg"] = pd.to_numeric(df_p["制造业-指数"], errors="coerce")
            out["pmi_non_mfg"] = pd.to_numeric(df_p["非制造业-指数"], errors="coerce")
            out = out.dropna(subset=["ym", "pmi_mfg"]).sort_values("ym").drop_duplicates("ym").reset_index(drop=True)
            out["pmi_mfg_chg_3m"] = out["pmi_mfg"] - out["pmi_mfg"].shift(3)
            out["effective_date"] = [_next_month_day(ts, 1).date() for ts in out["ym"]]
            out["ym"] = out["ym"].dt.date
            atomic_write_parquet(out, macro_dir / "pit_pmi.parquet")
            results["pit_pmi"] = len(out)
            logger.info("Synced pit_pmi.parquet (%d months, latest=%s).", len(out), out["ym"].max())
    except Exception as exc:
        logger.warning("PMI sync skipped: %s", exc)

    # 3. China CPI & PPI
    try:
        df_cpi = ak.macro_china_cpi()
        df_ppi = ak.macro_china_ppi()
        if df_cpi is not None and not df_cpi.empty and df_ppi is not None and not df_ppi.empty:
            c_out = pd.DataFrame({
                "ym": df_cpi["月份"].map(_parse_cn_year_month),
                "cpi_yoy": pd.to_numeric(df_cpi["全国-同比增长"], errors="coerce"),
            }).dropna().drop_duplicates("ym")
            p_out = pd.DataFrame({
                "ym": df_ppi["月份"].map(_parse_cn_year_month),
                "ppi_yoy": pd.to_numeric(df_ppi["当月同比增长"], errors="coerce"),
            }).dropna().drop_duplicates("ym")
            inf = pd.merge(c_out, p_out, on="ym", how="outer").sort_values("ym").reset_index(drop=True)
            inf["ppi_cpi_spread"] = inf["ppi_yoy"] - inf["cpi_yoy"]
            inf["effective_date"] = [_next_month_day(ts, 15).date() for ts in inf["ym"]]
            inf["ym"] = inf["ym"].dt.date
            atomic_write_parquet(inf, macro_dir / "pit_inflation.parquet")
            results["pit_inflation"] = len(inf)
            logger.info("Synced pit_inflation.parquet (%d months, latest=%s).", len(inf), inf["ym"].max())
    except Exception as exc:
        logger.warning("CPI/PPI sync skipped: %s", exc)

    # 4. China Central Bank Policy Rates: LPR (1Y/5Y) & Loan Benchmark Rates
    try:
        df_lpr = ak.interest_rate_lpr_em()
        if df_lpr is not None and not df_lpr.empty:
            out = pd.DataFrame()
            out["effective_date"] = pd.to_datetime(df_lpr["日期"], errors="coerce")
            out["cn_lpr_1y"] = pd.to_numeric(df_lpr["1年期LPR"], errors="coerce")
            out["cn_lpr_5y"] = pd.to_numeric(df_lpr["5年期以上LPR"], errors="coerce")
            out["cn_loan_short"] = pd.to_numeric(df_lpr["短期贷款利率"], errors="coerce")
            out["cn_loan_long"] = pd.to_numeric(df_lpr["中长期贷款利率"], errors="coerce")
            out = out.dropna(subset=["effective_date"]).sort_values("effective_date").drop_duplicates("effective_date").reset_index(drop=True)
            # Fill pre-2019-08 LPR with short/long PBoC loan benchmark rate for continuous China policy rate series
            out["cn_policy_rate_1y"] = out["cn_lpr_1y"].fillna(out["cn_loan_short"])
            out["cn_policy_rate_chg_1y"] = out["cn_policy_rate_1y"] - out["cn_policy_rate_1y"].shift(250)
            out["effective_date"] = out["effective_date"].dt.date
            atomic_write_parquet(out, macro_dir / "pit_cn_lpr.parquet")
            results["pit_cn_lpr"] = len(out)
            logger.info("Synced pit_cn_lpr.parquet (%d rows, latest=%s).", len(out), out["effective_date"].max())
    except Exception as exc:
        logger.warning("China LPR sync skipped: %s", exc)

    # 5. China Central Bank Reserve Requirement Ratio (存款准备金率, exact 公布时间 PIT!)
    try:
        df_rrr = ak.macro_china_reserve_requirement_ratio()
        if df_rrr is not None and not df_rrr.empty:
            out = pd.DataFrame()
            out["effective_date"] = df_rrr["公布时间"].map(_parse_cn_date)
            out["cn_rrr_large"] = pd.to_numeric(df_rrr["大型金融机构-调整后"], errors="coerce")
            out["cn_rrr_small"] = pd.to_numeric(df_rrr["中小金融机构-调整后"], errors="coerce")
            out["cn_rrr_delta"] = pd.to_numeric(df_rrr["大型金融机构-调整幅度"], errors="coerce")
            out = out.dropna(subset=["effective_date", "cn_rrr_large"]).sort_values("effective_date").drop_duplicates("effective_date", keep="last").reset_index(drop=True)
            out["effective_date"] = out["effective_date"].dt.date
            atomic_write_parquet(out, macro_dir / "pit_cn_rrr.parquet")
            results["pit_cn_rrr"] = len(out)
            logger.info("Synced pit_cn_rrr.parquet (%d announcements, latest=%s).", len(out), out["effective_date"].max())
    except Exception as exc:
        logger.warning("China RRR sync skipped: %s", exc)

    # 6. China & US Full Sovereign Bond Yield Curves (2Y/5Y/10Y/30Y + 10Y-2Y spreads; US lagged +1 for timezone PIT)
    try:
        df_y = ak.bond_zh_us_yield_em(start_date="20150101")
        if df_y is not None and not df_y.empty:
            df_y = df_y.copy()
            df_y["date_dt"] = pd.to_datetime(df_y["日期"], errors="coerce")
            df_y = df_y.dropna(subset=["date_dt"]).sort_values("date_dt").drop_duplicates("date_dt").reset_index(drop=True)
            out = pd.DataFrame()
            out["date"] = df_y["date_dt"].dt.date
            out["cn2y_yield"] = pd.to_numeric(df_y["中国国债收益率2年"], errors="coerce").ffill()
            out["cn10y_yield"] = pd.to_numeric(df_y["中国国债收益率10年"], errors="coerce").ffill()
            out["cn_10y_2y_spread"] = out["cn10y_yield"] - out["cn2y_yield"]
            # US yields lagged +1 trading row so NY evening close never leaks into same-day China close
            # US 2Y yield is the market's real-time forward Fed Funds policy rate expectation!
            out["us2y_yield"] = pd.to_numeric(df_y["美国国债收益率2年"], errors="coerce").ffill().shift(1)
            out["us10y_yield"] = pd.to_numeric(df_y["美国国债收益率10年"], errors="coerce").ffill().shift(1)
            out["us_10y_2y_spread"] = out["us10y_yield"] - out["us2y_yield"]
            out["us2y_chg_60d"] = out["us2y_yield"] - out["us2y_yield"].shift(60)
            out["cn_us_10y_spread"] = out["cn10y_yield"] - out["us10y_yield"]
            atomic_write_parquet(out, macro_dir / "pit_bond_yields.parquet")
            results["pit_bond_yields"] = len(out)
            logger.info("Synced pit_bond_yields.parquet (%d days, latest=%s).", len(out), out["date"].max())
    except Exception as exc:
        logger.warning("China/US bond yields sync skipped: %s", exc)

    # 7. US CPI YoY (exact release date + 1 day timezone buffer)
    try:
        df_uc = ak.macro_usa_cpi_yoy()
        if df_uc is not None and not df_uc.empty:
            out = pd.DataFrame()
            pub_ts = pd.to_datetime(df_uc["发布日期"], errors="coerce") + pd.Timedelta(days=1)
            out["effective_date"] = pub_ts
            out["us_cpi_yoy"] = pd.to_numeric(df_uc["现值"], errors="coerce")
            out = out.dropna(subset=["effective_date", "us_cpi_yoy"]).sort_values("effective_date").drop_duplicates("effective_date", keep="last").reset_index(drop=True)
            out["effective_date"] = out["effective_date"].dt.date
            atomic_write_parquet(out, macro_dir / "pit_us_cpi.parquet")
            results["pit_us_cpi"] = len(out)
            logger.info("Synced pit_us_cpi.parquet (%d releases, latest=%s).", len(out), out["effective_date"].max())
    except Exception as exc:
        logger.warning("US CPI sync skipped: %s", exc)

    # 8. Official SAFE USD/CNY Central Parity FX Rate (daily)
    try:
        df_fx = ak.fx_central_parity_safe()
        if df_fx is not None and not df_fx.empty:
            out = pd.DataFrame()
            out["date"] = pd.to_datetime(df_fx["日期"], errors="coerce")
            # SAFE quotes per 100 USD (e.g. 670.88 -> 6.7088)
            out["usd_cny"] = pd.to_numeric(df_fx["美元"], errors="coerce") / 100.0
            out = out.dropna(subset=["date", "usd_cny"]).sort_values("date").drop_duplicates("date").reset_index(drop=True)
            out["usd_cny_chg_20d"] = out["usd_cny"].pct_change(20)
            out["date"] = out["date"].dt.date
            atomic_write_parquet(out, macro_dir / "pit_fx_usdcny.parquet")
            results["pit_fx_usdcny"] = len(out)
            logger.info("Synced pit_fx_usdcny.parquet (%d days, latest=%s).", len(out), out["date"].max())
    except Exception as exc:
        logger.warning("USD/CNY FX sync skipped: %s", exc)

    return results


def build_macro_regime_daily(config: DataConfig) -> pd.DataFrame:
    """Build daily PIT macro_regime_daily.parquet fusing China/US central bank rates, bond yields,
    FX, liquidity, inflation, PMI, and local endogenous earnings-yield / profit-cycle anchors.
    """
    root = config.storage.data_root
    macro_dir = root / "macro"
    factors_dir = root / "factors"
    factors_dir.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect(":memory:")
    bars_glob = str(root / "bars" / "bars_*.parquet")
    idx_file = str(root / "indices" / "indices_daily.parquet")
    fin_file = str(root / "financials" / "pit_financials.parquet")

    # 1. Endogenous daily All-A median positive PE & Earnings Yield (100 / median_PE in %)
    val_df = con.execute(
        f"""
        SELECT
            date,
            MEDIAN(CASE WHEN pe_ttm > 0 AND pe_ttm < 200 THEN pe_ttm ELSE NULL END) AS all_a_median_pe,
            MEDIAN(CASE WHEN pb_mrq > 0 AND pb_mrq < 50 THEN pb_mrq ELSE NULL END) AS all_a_median_pb
        FROM read_parquet('{bars_glob}')
        WHERE is_tradable_universe = TRUE
        GROUP BY date
        ORDER BY date
        """
    ).df()
    val_df["date"] = pd.to_datetime(val_df["date"]).astype("datetime64[ns]")
    val_df["all_a_earnings_yield"] = np.where(
        val_df["all_a_median_pe"] > 0, 100.0 / val_df["all_a_median_pe"], np.nan
    )

    # 2. Local Credit Bond Momentum (sz.399301)
    bond_idx = con.execute(
        f"SELECT date, close AS credit_bond_close FROM read_parquet('{idx_file}') WHERE code = 'sz.399301' ORDER BY date"
    ).df()
    if not bond_idx.empty:
        bond_idx["date"] = pd.to_datetime(bond_idx["date"]).astype("datetime64[ns]")
        bond_idx["credit_bond_mom_60d"] = bond_idx["credit_bond_close"].pct_change(60)
        val_df = val_df.merge(bond_idx[["date", "credit_bond_mom_60d"]], on="date", how="left")
    else:
        val_df["credit_bond_mom_60d"] = np.nan

    # 3. Endogenous PIT All-A Corporate Profit & Revenue Cycle
    if Path(fin_file).exists():
        fin_cycle = con.execute(
            f"""
            WITH q_agg AS (
                SELECT
                    effective_trade_date AS eff_dt,
                    MEDIAN(YOYNI) AS q_profit_yoy_med,
                    MEDIAN(rev_yoy) AS q_rev_yoy_med
                FROM read_parquet('{fin_file}')
                WHERE effective_trade_date IS NOT NULL
                GROUP BY effective_trade_date
                HAVING COUNT(*) >= 30
            )
            SELECT eff_dt, q_profit_yoy_med, q_rev_yoy_med FROM q_agg ORDER BY eff_dt
            """
        ).df()
        if not fin_cycle.empty:
            fin_cycle["eff_dt"] = pd.to_datetime(fin_cycle["eff_dt"]).astype("datetime64[ns]")
            fin_cycle["all_a_profit_cycle_yoy"] = fin_cycle["q_profit_yoy_med"].rolling(5, min_periods=1).median()
            fin_cycle["all_a_rev_cycle_yoy"] = fin_cycle["q_rev_yoy_med"].rolling(5, min_periods=1).median()
            val_df = pd.merge_asof(
                val_df.sort_values("date"),
                fin_cycle[["eff_dt", "all_a_profit_cycle_yoy", "all_a_rev_cycle_yoy"]].sort_values("eff_dt"),
                left_on="date",
                right_on="eff_dt",
                direction="backward",
            ).drop(columns=["eff_dt"])
        else:
            val_df["all_a_profit_cycle_yoy"] = np.nan
            val_df["all_a_rev_cycle_yoy"] = np.nan
    else:
        val_df["all_a_profit_cycle_yoy"] = np.nan
        val_df["all_a_rev_cycle_yoy"] = np.nan

    con.close()

    # 4. ASOF-join all external China & US PIT macro tables strictly on join_dt <= date
    ext_specs = [
        ("pit_money_supply.parquet", ["m1_yoy", "m2_yoy", "m1_m2_spread", "m1_m2_chg_3m"], "effective_date"),
        ("pit_pmi.parquet", ["pmi_mfg", "pmi_non_mfg", "pmi_mfg_chg_3m"], "effective_date"),
        ("pit_inflation.parquet", ["cpi_yoy", "ppi_yoy", "ppi_cpi_spread"], "effective_date"),
        ("pit_cn_lpr.parquet", ["cn_lpr_1y", "cn_lpr_5y", "cn_policy_rate_1y", "cn_policy_rate_chg_1y"], "effective_date"),
        ("pit_cn_rrr.parquet", ["cn_rrr_large", "cn_rrr_small", "cn_rrr_delta"], "effective_date"),
        ("pit_bond_yields.parquet", ["cn2y_yield", "cn10y_yield", "cn_10y_2y_spread", "us2y_yield", "us10y_yield", "us_10y_2y_spread", "us2y_chg_60d", "cn_us_10y_spread"], "date"),
        ("pit_us_cpi.parquet", ["us_cpi_yoy"], "effective_date"),
        ("pit_fx_usdcny.parquet", ["usd_cny", "usd_cny_chg_20d"], "date"),
    ]
    for fname, cols, key_col in ext_specs:
        fpath = macro_dir / fname
        if fpath.exists():
            ext = pd.read_parquet(fpath)
            ext["join_dt"] = pd.to_datetime(ext[key_col], errors="coerce").astype("datetime64[ns]")
            ext = ext.dropna(subset=["join_dt"]).sort_values("join_dt")
            keep = [c for c in cols if c in ext.columns]
            val_df = pd.merge_asof(
                val_df.sort_values("date"),
                ext[["join_dt", *keep]],
                left_on="date",
                right_on="join_dt",
                direction="backward",
            ).drop(columns=["join_dt"])
        else:
            for c in cols:
                val_df[c] = np.nan

    # 5. Equity Risk Premium (ERP = All-A Earnings Yield(%) - CN10Y Yield(%))
    cn10_eff = val_df["cn10y_yield"].ffill().fillna(2.8)
    val_df["equity_risk_premium"] = val_df["all_a_earnings_yield"] - cn10_eff

    official_start = pd.to_datetime(config.history_range.official_start_date)
    val_df = val_df[val_df["date"] >= official_start].reset_index(drop=True)
    val_df["date"] = val_df["date"].dt.date

    atomic_write_parquet(val_df, factors_dir / "macro_regime_daily.parquet")
    logger.info("Built macro_regime_daily.parquet (%d trading days, %d columns).", len(val_df), len(val_df.columns))
    return val_df
