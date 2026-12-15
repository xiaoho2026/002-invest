"""ShadowLedgerStore: Pool 4 append-only shadow tracker using unified TrajectoryLawOp exit rules (never deleted)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from stock_sd.mvp.objects import ObserverModeConfig, ShadowRecord
from stock_sd.mvp.trajectory_op import TrajectoryLawOp


SHADOW_COLUMNS = [
    "record_id",
    "hypothesis_id",
    "observer_mode",
    "code",
    "trigger_date",
    "last_confirm_date",
    "entry_date",
    "entry_price_adj",
    "trigger_low_adj",
    "peak_price_adj",
    "current_stop_ret",
    "regime_at_trigger",
    "status",
    "pending_exit_reason",
    "exit_date",
    "exit_reason",
    "net_ret",
    "is_win",
    "hold_days",
    "traded_in_portfolio",
]


class ShadowLedgerStore:
    """In-memory + Parquet-backed append-only Pool 4 shadow ledger aligned 1:1 with Pool 1 TrajectoryLaw."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.records: list[ShadowRecord] = []
        self._latest_idx: dict[tuple[str, str], int] = {}
        self._active_indices: set[int] = set()
        self._date_ord: dict[str, int] = {}
        self._next_ord: int = 0

    def _ord_of(self, date_str: str) -> int:
        if date_str not in self._date_ord:
            self._date_ord[date_str] = self._next_ord
            self._next_ord += 1
        return self._date_ord[date_str]

    def load(self) -> None:
        self.records.clear()
        self._latest_idx.clear()
        self._active_indices.clear()
        if not self.path.exists():
            return
        df = pd.read_parquet(self.path)
        if df.empty:
            return
        dates_seen = sorted(
            set(df["trigger_date"].dropna().astype(str).tolist())
            | set(df["entry_date"].dropna().astype(str).tolist())
            | set(df["exit_date"].dropna().astype(str).tolist())
        )
        for d in dates_seen:
            if d:
                self._ord_of(d)

        for _, row in df.iterrows():
            rec = ShadowRecord(
                record_id=str(row["record_id"]),
                hypothesis_id=str(row["hypothesis_id"]),
                observer_mode=str(row["observer_mode"]),
                code=str(row["code"]),
                trigger_date=str(row["trigger_date"]),
                last_confirm_date=str(row["last_confirm_date"]),
                entry_date=str(row["entry_date"]) if pd.notna(row.get("entry_date")) else "",
                entry_price_adj=float(row["entry_price_adj"]) if pd.notna(row.get("entry_price_adj")) else 0.0,
                trigger_low_adj=float(row["trigger_low_adj"]) if "trigger_low_adj" in row and pd.notna(row["trigger_low_adj"]) else 0.0,
                peak_price_adj=float(row["peak_price_adj"]) if "peak_price_adj" in row and pd.notna(row["peak_price_adj"]) else 0.0,
                current_stop_ret=float(row["current_stop_ret"]) if "current_stop_ret" in row and pd.notna(row["current_stop_ret"]) else -0.08,
                regime_at_trigger=str(row["regime_at_trigger"]) if pd.notna(row.get("regime_at_trigger")) else "",
                status=str(row["status"]),
                pending_exit_reason=str(row["pending_exit_reason"]) if "pending_exit_reason" in row and pd.notna(row["pending_exit_reason"]) else "",
                exit_date=str(row["exit_date"]) if pd.notna(row.get("exit_date")) else "",
                exit_reason=str(row["exit_reason"]) if pd.notna(row.get("exit_reason")) else "",
                net_ret=float(row["net_ret"]) if pd.notna(row.get("net_ret")) else None,
                is_win=int(row["is_win"]) if pd.notna(row.get("is_win")) else None,
                hold_days=int(row["hold_days"]) if pd.notna(row.get("hold_days")) else 0,
                traded_in_portfolio=bool(row["traded_in_portfolio"]) if pd.notna(row.get("traded_in_portfolio")) else False,
            )
            self.records.append(rec)
            r_i = len(self.records) - 1
            self._latest_idx[(rec.hypothesis_id, rec.code)] = r_i
            if rec.status in ("PENDING_ENTRY", "OPEN"):
                self._active_indices.add(r_i)

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.records:
            df = pd.DataFrame(columns=SHADOW_COLUMNS)
        else:
            df = pd.DataFrame([r.to_dict() for r in self.records], columns=SHADOW_COLUMNS)
        tmp = self.path.with_suffix(".tmp.parquet")
        df.to_parquet(tmp, index=False)
        os.replace(tmp, self.path)

    def register_signal(
        self,
        hypothesis_id: str,
        observer_mode: str,
        code: str,
        trigger_date: str,
        regime_at_trigger: str,
        cooldown_days: int,
        trigger_low_adj: float = 0.0,
    ) -> tuple[bool, ShadowRecord]:
        """Register a hypothesis hit with per-(hypothesis, stock) trading-day wave cooldown deduplication."""
        cur_ord = self._ord_of(trigger_date)
        key = (hypothesis_id, code)
        prev_idx = self._latest_idx.get(key)
        if prev_idx is not None:
            prev = self.records[prev_idx]
            prev_ord = self._ord_of(prev.trigger_date)
            if prev.status in ("PENDING_ENTRY", "OPEN") or (cur_ord - prev_ord) < cooldown_days:
                prev.last_confirm_date = trigger_date
                return False, prev

        rec = ShadowRecord(
            record_id=f"{hypothesis_id}::{trigger_date}::{code}",
            hypothesis_id=hypothesis_id,
            observer_mode=observer_mode,
            code=code,
            trigger_date=trigger_date,
            last_confirm_date=trigger_date,
            trigger_low_adj=float(trigger_low_adj),
            regime_at_trigger=regime_at_trigger,
            status="PENDING_ENTRY",
        )
        self.records.append(rec)
        new_idx = len(self.records) - 1
        self._latest_idx[key] = new_idx
        self._active_indices.add(new_idx)
        return True, rec

    def advance_day(
        self,
        trade_date: str,
        bars_today: dict[str, tuple[float, float, float, float, bool, bool, bool, bool, bool]],
        mode_cfgs: dict[str, ObserverModeConfig],
        fac_today: dict[str, tuple[float, float, float, float]] | None = None,
    ) -> tuple[list[ShadowRecord], dict[str, int]]:
        """Advance Pool 4 shadow records on `trade_date` under unified TrajectoryLawOp & strict T+1 lock.

        `bars_today[code]`: (adj_o, adj_h, adj_l, adj_c, is_susp, is_open_lu, is_ow_lu, is_open_ld, is_ow_ld)
        `fac_today[code]`:  (upper_shadow_pressure, vol_ratio_20d, bar_close_pos, turn_level_5d)

        Strict chronological execution on `trade_date`:
          1. Execute previously scheduled EOD exits at `trade_date` open (unless one-word limit-down).
          2. Check intraday hard stop-loss on OPEN positions entered < `trade_date`.
          3. Run EOD TrajectoryLawOp on remaining OPEN positions entered < `trade_date` (schedules T+1 open exit).
          4. Fill PENDING_ENTRY positions (triggered < `trade_date`) at `trade_date` open -> strict T+1 lock!
        """
        self._ord_of(trade_date)
        newly_closed: list[ShadowRecord] = []
        stats = {"filled": 0, "cancelled_unbuyable": 0, "closed_win": 0, "closed_loss": 0}
        to_deactivate: list[int] = []
        fac_map = fac_today or {}

        # Cache default laws per observer mode so shadow matches HoldingPool 1:1
        laws_by_mode = {
            mid: TrajectoryLawOp.default_law(cfg.track, trade_date)
            for mid, cfg in mode_cfgs.items()
        }

        # Pass 1: OPEN positions (entered strictly < trade_date -> enforces T+1 sell lock)
        for idx in list(self._active_indices):
            rec = self.records[idx]
            if rec.status != "OPEN":
                continue
            bar = bars_today.get(rec.code)
            if bar is None:
                continue
            adj_o, adj_h, adj_l, adj_c, is_susp, _open_lu, _ow_lu, is_open_ld, is_ow_ld = bar
            if is_susp or adj_o <= 0.0 or rec.entry_price_adj <= 0.0:
                continue

            cfg = mode_cfgs[rec.observer_mode]
            law = laws_by_mode[rec.observer_mode]

            # 1a. Scheduled EOD exit from prior close (or deferred limit-down) -> settle at today's open!
            if rec.pending_exit_reason:
                if is_ow_ld:
                    continue  # Deferred until first non-one-word-limit-down day
                exit_px = adj_c if is_open_ld else adj_o
                net_ret = exit_px / rec.entry_price_adj - 1.0 - cfg.round_trip_cost
                rec.status = "CLOSED"
                rec.exit_date = trade_date
                rec.exit_reason = rec.pending_exit_reason
                rec.net_ret = round(float(net_ret), 5)
                rec.is_win = 1 if net_ret >= law.win_ret_threshold else 0
                newly_closed.append(rec)
                to_deactivate.append(idx)
                if rec.is_win:
                    stats["closed_win"] += 1
                else:
                    stats["closed_loss"] += 1
                continue

            # 1b. Intraday crash stop-loss protection (mirrors HoldingPool calibrated crash stop!)
            _eod_sl, crash_sl = TrajectoryLawOp.resolve_stop_thresholds(law)
            hard_stop_px = rec.entry_price_adj * (1.0 - crash_sl)
            if adj_l <= hard_stop_px:
                rec.hold_days += 1
                if is_ow_ld:
                    rec.pending_exit_reason = "HARD_STOP_INTRADAY"
                    continue
                sell_px = min(adj_o, hard_stop_px)
                net_ret = sell_px / rec.entry_price_adj - 1.0 - cfg.round_trip_cost
                rec.status = "CLOSED"
                rec.exit_date = trade_date
                rec.exit_reason = "HARD_STOP_INTRADAY"
                rec.net_ret = round(float(net_ret), 5)
                rec.is_win = 0
                newly_closed.append(rec)
                to_deactivate.append(idx)
                stats["closed_loss"] += 1
                continue

            # 1c. 15:10 EOD unified TrajectoryLawOp check (schedules T+1 open exit)
            rec.hold_days += 1
            usp, vr20, bcp, t5 = fac_map.get(rec.code, (np.nan, np.nan, np.nan, np.nan))
            should_exit, reason, new_peak, new_stop = TrajectoryLawOp.evaluate_eod_state(
                entry_price_adj=rec.entry_price_adj,
                trigger_low_adj=rec.trigger_low_adj,
                peak_price_adj=rec.peak_price_adj,
                hold_days=rec.hold_days,
                current_stop_ret=rec.current_stop_ret,
                adj_high=adj_h,
                adj_close=adj_c,
                upper_shadow_pressure=usp,
                vol_ratio_20d=vr20,
                bar_close_pos=bcp,
                turn_level_5d=t5,
                law=law,
                hyp_status="ACTIVE",
            )
            rec.peak_price_adj = new_peak
            rec.current_stop_ret = new_stop
            if should_exit:
                rec.pending_exit_reason = reason

        # Pass 2: PENDING_ENTRY positions (triggered strictly before trade_date)
        for idx in list(self._active_indices):
            rec = self.records[idx]
            if rec.status != "PENDING_ENTRY":
                continue
            if rec.trigger_date >= trade_date:
                continue
            bar = bars_today.get(rec.code)
            if bar is None:
                rec.status = "CANCELLED_UNBUYABLE"
                rec.exit_date = trade_date
                rec.exit_reason = "SUSPENDED_OR_MISSING"
                to_deactivate.append(idx)
                stats["cancelled_unbuyable"] += 1
                continue
            adj_o, adj_h, _adj_l, _adj_c, is_susp, is_open_lu, is_ow_lu, _open_ld, _ow_ld = bar
            if is_susp or is_open_lu or is_ow_lu or adj_o <= 0.0:
                rec.status = "CANCELLED_UNBUYABLE"
                rec.exit_date = trade_date
                rec.exit_reason = "OPEN_LIMIT_UP_OR_SUSPENDED"
                to_deactivate.append(idx)
                stats["cancelled_unbuyable"] += 1
                continue

            law = laws_by_mode[rec.observer_mode]
            rec.entry_date = trade_date
            rec.entry_price_adj = float(adj_o)
            rec.peak_price_adj = float(max(adj_o, adj_h))
            rec.current_stop_ret = -law.hard_stop_loss
            rec.status = "OPEN"
            rec.hold_days = 0
            stats["filled"] += 1

        for idx in to_deactivate:
            self._active_indices.discard(idx)

        return newly_closed, stats

    def summary_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {"total": len(self.records)}
        for r in self.records:
            counts[r.status] = counts.get(r.status, 0) + 1
        return counts
