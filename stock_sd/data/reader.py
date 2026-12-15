"""Zero-Lookahead Point-in-Time (PIT) DuckDB reader interface for downstream factor & strategy operators."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import duckdb
import pandas as pd

from stock_sd.data.config import DataConfig

AdjustMode = Literal["qfq_as_of", "hfq", "raw"]


class PitDataReader:
    """Read-only Point-in-Time query layer over local Parquet lake.

    Every query method requires an explicit `as_of_date` upper bound so future market bars,
    future dividend adjustments, future industry reclassifications, and unannounced financial
    statements cannot leak into historical evaluations.
    """

    def __init__(self, config: DataConfig | None = None) -> None:
        self.config = config or DataConfig.from_yaml()
        self.root = self.config.storage.data_root

    def _bars_files_for_range(self, start_date: str, as_of_date: str) -> list[str]:
        s_yr = int(str(start_date)[:4])
        e_yr = int(str(as_of_date)[:4])
        files = [
            str(self.root / "bars" / f"bars_{y}.parquet")
            for y in range(s_yr, e_yr + 1)
            if (self.root / "bars" / f"bars_{y}.parquet").exists()
        ]
        if not files:
            raise FileNotFoundError(f"No daily bar Parquet partitions found in {self.root / 'bars'} for {s_yr}..{e_yr}")
        return files

    def get_trade_dates(self, start_date: str, as_of_date: str) -> list[str]:
        cal_file = self.root / "meta" / "trade_calendar.parquet"
        con = duckdb.connect(":memory:")
        rows = con.execute(
            """
            SELECT CAST(calendar_date AS VARCHAR) AS d
            FROM read_parquet(?)
            WHERE is_trading_day
              AND calendar_date >= CAST(? AS DATE)
              AND calendar_date <= CAST(? AS DATE)
            ORDER BY calendar_date
            """,
            [str(cal_file), str(start_date), str(as_of_date)],
        ).fetchall()
        con.close()
        return [r[0] for r in rows]

    def get_securities_master(self, as_of_date: str | None = None, only_a_shares: bool = True) -> pd.DataFrame:
        sec_file = self.root / "meta" / "securities_master.parquet"
        con = duckdb.connect(":memory:")
        clauses = ["1=1"]
        params: list[str] = [str(sec_file)]
        if only_a_shares:
            clauses.append("security_type = '1'")
        if as_of_date is not None:
            clauses.append("(ipo_date IS NULL OR ipo_date <= CAST(? AS DATE))")
            clauses.append("(out_date IS NULL OR out_date >= CAST(? AS DATE))")
            params.extend([str(as_of_date), str(as_of_date)])
        where_sql = " AND ".join(clauses)
        df = con.execute(
            f"SELECT * FROM read_parquet(?) WHERE {where_sql} ORDER BY code",
            params,
        ).df()
        con.close()
        return df

    def get_daily_bars(
        self,
        start_date: str,
        as_of_date: str,
        codes: list[str] | None = None,
        adjust: AdjustMode = "qfq_as_of",
        tradable_only: bool = False,
    ) -> pd.DataFrame:
        """Query daily bars strictly within [start_date, as_of_date] with dynamic PIT adjustment.

        - `qfq_as_of`: Forward-adjusted anchored strictly at each stock's latest bar <= `as_of_date`
          (zero future dividend leakage; on `as_of_date` itself adjusted price == raw price).
        - `hfq`: Cumulative backward-adjusted price anchored at IPO = 1.0.
        - `raw`: Raw unadjusted exchange prices.
        """
        if str(start_date) > str(as_of_date):
            raise ValueError(f"start_date ({start_date}) cannot exceed as_of_date ({as_of_date}).")

        files = self._bars_files_for_range(start_date, as_of_date)
        con = duckdb.connect(":memory:")

        filters = [
            "date >= CAST(? AS DATE)",
            "date <= CAST(? AS DATE)",
        ]
        params: list[object] = [files, str(start_date), str(as_of_date)]

        if tradable_only:
            filters.append("is_tradable_universe = TRUE")
        if codes:
            placeholders = ",".join(["?"] * len(codes))
            filters.append(f"code IN ({placeholders})")
            params.extend(codes)

        where_clause = " AND ".join(filters)

        if adjust == "qfq_as_of":
            sql = f"""
            WITH base AS (
                SELECT
                    *,
                    LAST_VALUE(cum_adj_factor) OVER (
                        PARTITION BY code
                        ORDER BY date
                        ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING
                    ) AS anchor_adj_factor
                FROM read_parquet(?)
                WHERE {where_clause}
            )
            SELECT
                date, code, board,
                open * (cum_adj_factor / anchor_adj_factor) AS open_adj,
                high * (cum_adj_factor / anchor_adj_factor) AS high_adj,
                low * (cum_adj_factor / anchor_adj_factor) AS low_adj,
                close * (cum_adj_factor / anchor_adj_factor) AS close_adj,
                open, high, low, close, preclose,
                volume, amount, turn, pct_chg,
                pe_ttm, pb_mrq, ps_ttm, pcf_ncf_ttm,
                cum_adj_factor, est_float_shares, circ_mcap,
                tradestatus, is_suspended, is_st, days_since_ipo,
                limit_pct, limit_up_price, limit_down_price,
                is_limit_up_close, is_limit_down_close,
                is_open_limit_up, is_open_limit_down,
                is_one_word_limit_up, is_one_word_limit_down,
                is_failed_limit_up, is_tradable_universe
            FROM base
            ORDER BY code, date
            """
        elif adjust == "hfq":
            sql = f"""
            SELECT
                date, code, board,
                open * cum_adj_factor AS open_adj,
                high * cum_adj_factor AS high_adj,
                low * cum_adj_factor AS low_adj,
                close * cum_adj_factor AS close_adj,
                open, high, low, close, preclose,
                volume, amount, turn, pct_chg,
                pe_ttm, pb_mrq, ps_ttm, pcf_ncf_ttm,
                cum_adj_factor, est_float_shares, circ_mcap,
                tradestatus, is_suspended, is_st, days_since_ipo,
                limit_pct, limit_up_price, limit_down_price,
                is_limit_up_close, is_limit_down_close,
                is_open_limit_up, is_open_limit_down,
                is_one_word_limit_up, is_one_word_limit_down,
                is_failed_limit_up, is_tradable_universe
            FROM read_parquet(?)
            WHERE {where_clause}
            ORDER BY code, date
            """
        else:
            sql = f"""
            SELECT
                date, code, board,
                open AS open_adj, high AS high_adj, low AS low_adj, close AS close_adj,
                open, high, low, close, preclose,
                volume, amount, turn, pct_chg,
                pe_ttm, pb_mrq, ps_ttm, pcf_ncf_ttm,
                cum_adj_factor, est_float_shares, circ_mcap,
                tradestatus, is_suspended, is_st, days_since_ipo,
                limit_pct, limit_up_price, limit_down_price,
                is_limit_up_close, is_limit_down_close,
                is_open_limit_up, is_open_limit_down,
                is_one_word_limit_up, is_one_word_limit_down,
                is_failed_limit_up, is_tradable_universe
            FROM read_parquet(?)
            WHERE {where_clause}
            ORDER BY code, date
            """

        df = con.execute(sql, params).df()
        con.close()
        return df

    def get_pit_financials(
        self,
        as_of_date: str,
        codes: list[str] | None = None,
        latest_only: bool = True,
    ) -> pd.DataFrame:
        """Return quarterly financial statements strictly disclosed on or before `as_of_date`."""
        fin_path = self.root / "financials" / "pit_financials.parquet"
        if not fin_path.exists():
            return pd.DataFrame()

        con = duckdb.connect(":memory:")
        params: list[object] = [str(fin_path), str(as_of_date)]
        code_filter = ""
        if codes:
            placeholders = ",".join(["?"] * len(codes))
            code_filter = f" AND code IN ({placeholders})"
            params.extend(codes)

        if latest_only:
            sql = f"""
            SELECT *
            FROM read_parquet(?)
            WHERE effective_trade_date <= CAST(? AS DATE){code_filter}
            QUALIFY ROW_NUMBER() OVER (PARTITION BY code ORDER BY stat_date DESC, effective_trade_date DESC) = 1
            ORDER BY code
            """
        else:
            sql = f"""
            SELECT *
            FROM read_parquet(?)
            WHERE effective_trade_date <= CAST(? AS DATE){code_filter}
            ORDER BY code, stat_date
            """
        df = con.execute(sql, params).df()
        con.close()
        return df

    def get_pit_express_and_forecast(
        self,
        as_of_date: str,
        lookback_days: int = 180,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Return performance express reports and earnings forecasts announced within [as_of_date - lookback, as_of_date]."""
        con = duckdb.connect(":memory:")
        ex_path = self.root / "financials" / "pit_express_reports.parquet"
        fc_path = self.root / "financials" / "pit_forecast_reports.parquet"

        min_pub_date = (pd.to_datetime(as_of_date) - pd.Timedelta(days=int(lookback_days))).strftime("%Y-%m-%d")

        ex_df = pd.DataFrame()
        if ex_path.exists():
            ex_df = con.execute(
                """
                SELECT *
                FROM read_parquet(?)
                WHERE pub_date <= CAST(? AS DATE)
                  AND pub_date >= CAST(? AS DATE)
                QUALIFY ROW_NUMBER() OVER (PARTITION BY code ORDER BY stat_date DESC, pub_date DESC) = 1
                ORDER BY code
                """,
                [str(ex_path), str(as_of_date), min_pub_date],
            ).df()

        fc_df = pd.DataFrame()
        if fc_path.exists():
            fc_df = con.execute(
                """
                SELECT *
                FROM read_parquet(?)
                WHERE pub_date <= CAST(? AS DATE)
                  AND pub_date >= CAST(? AS DATE)
                QUALIFY ROW_NUMBER() OVER (PARTITION BY code ORDER BY stat_date DESC, pub_date DESC) = 1
                ORDER BY code
                """,
                [str(fc_path), str(as_of_date), min_pub_date],
            ).df()

        con.close()
        return ex_df, fc_df

    def get_pit_industry(self, as_of_date: str) -> pd.DataFrame:
        """Return industry classification snapshot strictly on or before `as_of_date`."""
        ind_path = self.root / "meta" / "pit_industry.parquet"
        if not ind_path.exists():
            return pd.DataFrame()
        con = duckdb.connect(":memory:")
        df = con.execute(
            """
            SELECT *
            FROM read_parquet(?)
            WHERE CAST(snapshot_date AS DATE) <= CAST(? AS DATE)
            QUALIFY ROW_NUMBER() OVER (PARTITION BY code ORDER BY CAST(snapshot_date AS DATE) DESC) = 1
            ORDER BY code
            """,
            [str(ind_path), str(as_of_date)],
        ).df()
        con.close()
        return df

    def get_pit_index_members(self, index_code: str, as_of_date: str) -> pd.DataFrame:
        """Return constituent stocks of `index_code` ('sh.000016', 'sh.000300', 'sh.000905') as of `as_of_date`."""
        mem_path = self.root / "meta" / "pit_index_members.parquet"
        if not mem_path.exists():
            return pd.DataFrame()
        con = duckdb.connect(":memory:")
        df = con.execute(
            """
            WITH latest_snap AS (
                SELECT MAX(CAST(snapshot_date AS DATE)) AS snap_dt
                FROM read_parquet(?)
                WHERE index_code = ? AND CAST(snapshot_date AS DATE) <= CAST(? AS DATE)
            )
            SELECT m.*
            FROM read_parquet(?) m
            JOIN latest_snap s ON CAST(m.snapshot_date AS DATE) = s.snap_dt
            WHERE m.index_code = ?
            ORDER BY m.code
            """,
            [str(mem_path), index_code, str(as_of_date), str(mem_path), index_code],
        ).df()
        con.close()
        return df

    def get_market_regime(
        self,
        start_date: str,
        as_of_date: str,
        index_codes: list[str] | None = None,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Return (market_breadth_daily, indices_daily) strictly within [start_date, as_of_date]."""
        con = duckdb.connect(":memory:")
        breadth_path = self.root / "indices" / "market_breadth_daily.parquet"
        idx_path = self.root / "indices" / "indices_daily.parquet"

        breadth_df = pd.DataFrame()
        if breadth_path.exists():
            breadth_df = con.execute(
                """
                SELECT *
                FROM read_parquet(?)
                WHERE date >= CAST(? AS DATE) AND date <= CAST(? AS DATE)
                ORDER BY date
                """,
                [str(breadth_path), str(start_date), str(as_of_date)],
            ).df()

        idx_df = pd.DataFrame()
        if idx_path.exists():
            target_codes = index_codes if index_codes is not None else list(self.config.core_indices)
            if target_codes:
                ph = ",".join(["?"] * len(target_codes))
                idx_df = con.execute(
                    f"""
                    SELECT *
                    FROM read_parquet(?)
                    WHERE date >= CAST(? AS DATE) AND date <= CAST(? AS DATE)
                      AND code IN ({ph})
                    ORDER BY code, date
                    """,
                    [str(idx_path), str(start_date), str(as_of_date), *target_codes],
                ).df()
            else:
                idx_df = con.execute(
                    """
                    SELECT *
                    FROM read_parquet(?)
                    WHERE date >= CAST(? AS DATE) AND date <= CAST(? AS DATE)
                    ORDER BY code, date
                    """,
                    [str(idx_path), str(start_date), str(as_of_date)],
                ).df()

        con.close()
        return breadth_df, idx_df
