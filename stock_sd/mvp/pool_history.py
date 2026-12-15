"""PoolHistoryStore: Append-only historical audit & automatic post-entry verification for Pool 2 (READY_BUY) & Pool 3 (WATCH)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from stock_sd.mvp.objects import PoolAuditRecord, ReadyBuyItem, WatchlistItem
from stock_sd.mvp.trajectory_op import TrajectoryLawOp


POOL_AUDIT_COLUMNS = [
    "audit_id",
    "pool_type",
    "enter_date",
    "code",
    "code_name",
    "board",
    "industry_name",
    "primary_hypothesis_id",
    "track",
    "matched_hypotheses",
    "resonance_count",
    "score",
    "regime_at_enter",
    "enter_close_adj",
    "trigger_low_adj",
    "action_taken",
    "sim_entry_date",
    "sim_entry_px_adj",
    "days_tracked",
    "ret_5d",
    "ret_10d",
    "ret_20d",
    "max_gain_20d",
    "max_dd_20d",
    "sim_peak_px_adj",
    "sim_stop_ret",
    "sim_law_closed",
    "sim_law_pending_exit",
    "sim_law_exit_date",
    "sim_law_exit_reason",
    "sim_law_net_ret",
    "verify_status",
]


class PoolHistoryStore:
    """Permanently logs every stock entering ReadyBuyPool or WatchPool and tracks its post-entry reality even if unbought."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.records: list[PoolAuditRecord] = []
        self._id_to_idx: dict[str, int] = {}
        self._active_indices: set[int] = set()

    def clear(self) -> None:
        self.records.clear()
        self._id_to_idx.clear()
        self._active_indices.clear()

    def load(self) -> None:
        self.clear()
        if not self.path.exists():
            return
        df = pd.read_parquet(self.path)
        if df.empty:
            return
        for _, row in df.iterrows():
            rec = PoolAuditRecord(
                audit_id=str(row["audit_id"]),
                pool_type=str(row["pool_type"]),
                enter_date=str(row["enter_date"]),
                code=str(row["code"]),
                code_name=str(row["code_name"]),
                board=str(row["board"]),
                industry_name=str(row["industry_name"]) if pd.notna(row.get("industry_name")) else "",
                primary_hypothesis_id=str(row["primary_hypothesis_id"]),
                track=str(row["track"]),
                matched_hypotheses=str(row["matched_hypotheses"]) if pd.notna(row.get("matched_hypotheses")) else "",
                resonance_count=int(row["resonance_count"]),
                score=float(row["score"]),
                regime_at_enter=str(row["regime_at_enter"]) if pd.notna(row.get("regime_at_enter")) else "",
                enter_close_adj=float(row["enter_close_adj"]),
                trigger_low_adj=float(row["trigger_low_adj"]),
                action_taken=str(row["action_taken"]),
                sim_entry_date=str(row["sim_entry_date"]) if pd.notna(row.get("sim_entry_date")) else "",
                sim_entry_px_adj=float(row["sim_entry_px_adj"]) if pd.notna(row.get("sim_entry_px_adj")) else 0.0,
                days_tracked=int(row["days_tracked"]) if pd.notna(row.get("days_tracked")) else 0,
                ret_5d=float(row["ret_5d"]) if pd.notna(row.get("ret_5d")) else None,
                ret_10d=float(row["ret_10d"]) if pd.notna(row.get("ret_10d")) else None,
                ret_20d=float(row["ret_20d"]) if pd.notna(row.get("ret_20d")) else None,
                max_gain_20d=float(row["max_gain_20d"]) if pd.notna(row.get("max_gain_20d")) else None,
                max_dd_20d=float(row["max_dd_20d"]) if pd.notna(row.get("max_dd_20d")) else None,
                sim_peak_px_adj=float(row["sim_peak_px_adj"]) if pd.notna(row.get("sim_peak_px_adj")) else 0.0,
                sim_stop_ret=float(row["sim_stop_ret"]) if pd.notna(row.get("sim_stop_ret")) else -0.08,
                sim_law_closed=bool(row["sim_law_closed"]) if pd.notna(row.get("sim_law_closed")) else False,
                sim_law_pending_exit=str(row["sim_law_pending_exit"]) if pd.notna(row.get("sim_law_pending_exit")) else "",
                sim_law_exit_date=str(row["sim_law_exit_date"]) if pd.notna(row.get("sim_law_exit_date")) else "",
                sim_law_exit_reason=str(row["sim_law_exit_reason"]) if pd.notna(row.get("sim_law_exit_reason")) else "",
                sim_law_net_ret=float(row["sim_law_net_ret"]) if pd.notna(row.get("sim_law_net_ret")) else None,
                verify_status=str(row["verify_status"]),
            )
            self.records.append(rec)
            idx = len(self.records) - 1
            self._id_to_idx[rec.audit_id] = idx
            if rec.verify_status in ("PENDING_ENTRY", "TRACKING"):
                self._active_indices.add(idx)

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.records:
            df = pd.DataFrame(columns=POOL_AUDIT_COLUMNS)
        else:
            df = pd.DataFrame([r.to_dict() for r in self.records], columns=POOL_AUDIT_COLUMNS)
        tmp = self.path.with_suffix(".tmp.parquet")
        df.to_parquet(tmp, index=False)
        os.replace(tmp, self.path)

    def record_ready_buy(self, enter_date: str, items: list[ReadyBuyItem], regime_state: str) -> None:
        for it in items:
            aid = f"READY_BUY::{enter_date}::{it.code}"
            if aid in self._id_to_idx:
                continue
            law = TrajectoryLawOp.default_law(it.track, enter_date)
            rec = PoolAuditRecord(
                audit_id=aid,
                pool_type="READY_BUY",
                enter_date=enter_date,
                code=it.code,
                code_name=it.code_name,
                board=it.board,
                industry_name=it.industry_name,
                primary_hypothesis_id=it.primary_hypothesis_id,
                track=it.track,
                matched_hypotheses=",".join(it.matched_hypotheses),
                resonance_count=it.resonance_count,
                score=it.score,
                regime_at_enter=regime_state,
                enter_close_adj=it.trigger_close_adj,
                trigger_low_adj=it.trigger_low_adj,
                action_taken="PENDING",
                sim_stop_ret=-law.hard_stop_loss,
            )
            self.records.append(rec)
            idx = len(self.records) - 1
            self._id_to_idx[aid] = idx
            self._active_indices.add(idx)

    def record_watch_new(self, enter_date: str, item: WatchlistItem, regime_state: str) -> None:
        aid = f"WATCH::{enter_date}::{item.code}"
        if aid in self._id_to_idx:
            return
        law = TrajectoryLawOp.default_law(item.track, enter_date)
        rec = PoolAuditRecord(
            audit_id=aid,
            pool_type="WATCH",
            enter_date=enter_date,
            code=item.code,
            code_name=item.code_name,
            board=item.board,
            industry_name=item.industry_name,
            primary_hypothesis_id=item.hypothesis_id,
            track=item.track,
            matched_hypotheses=",".join(item.matched_hypotheses),
            resonance_count=item.resonance_count,
            score=item.score,
            regime_at_enter=regime_state,
            enter_close_adj=item.trigger_close_adj,
            trigger_low_adj=item.trigger_low_adj,
            action_taken="WATCHING",
            sim_stop_ret=-law.hard_stop_loss,
        )
        self.records.append(rec)
        idx = len(self.records) - 1
        self._id_to_idx[aid] = idx
        self._active_indices.add(idx)

    def update_action(self, pool_type: str, enter_date: str, code: str, action: str) -> None:
        aid = f"{pool_type}::{enter_date}::{code}"
        idx = self._id_to_idx.get(aid)
        if idx is not None:
            self.records[idx].action_taken = action

    def advance_verification(
        self,
        trade_date: str,
        bars_today: dict[str, tuple[float, float, float, float, bool, bool, bool, bool, bool]],
        fac_today: dict[str, tuple[float, float, float, float]] | None = None,
        round_trip_cost: float = 0.003,
    ) -> None:
        """Strictly causal daily verification of historical READY_BUY & WATCH entries (even if never bought!)."""
        fac_map = fac_today or {}
        to_deactivate: list[int] = []

        # Pass 1: Track already-entered records (strict T+1)
        for idx in list(self._active_indices):
            rec = self.records[idx]
            if rec.verify_status != "TRACKING":
                continue
            bar = bars_today.get(rec.code)
            if bar is None:
                continue
            ao, ah, al, ac, is_susp, _olu, _owlu, is_old, is_owld = bar
            if is_susp or ao <= 0.0 or rec.sim_entry_px_adj <= 0.0:
                continue

            rec.days_tracked += 1
            ep = rec.sim_entry_px_adj
            close_ret = ac / ep - 1.0
            high_ret = ah / ep - 1.0
            low_ret = al / ep - 1.0

            if rec.days_tracked <= 20:
                rec.max_gain_20d = round(max(rec.max_gain_20d if rec.max_gain_20d is not None else high_ret, high_ret), 5)
                rec.max_dd_20d = round(min(rec.max_dd_20d if rec.max_dd_20d is not None else low_ret, low_ret), 5)
            if rec.days_tracked == 5:
                rec.ret_5d = round(float(close_ret), 5)
            elif rec.days_tracked == 10:
                rec.ret_10d = round(float(close_ret), 5)
            elif rec.days_tracked == 20:
                rec.ret_20d = round(float(close_ret), 5)

            # Virtual TrajectoryLaw simulation (identical exit law as HoldingPool!)
            if not rec.sim_law_closed:
                law = TrajectoryLawOp.default_law(rec.track, trade_date)
                if rec.sim_law_pending_exit:
                    if not is_owld:
                        exit_px = ac if is_old else ao
                        rec.sim_law_net_ret = round(float(exit_px / ep - 1.0 - round_trip_cost), 5)
                        rec.sim_law_exit_date = trade_date
                        rec.sim_law_exit_reason = rec.sim_law_pending_exit
                        rec.sim_law_closed = True
                elif al <= ep * (1.0 - law.hard_stop_loss):
                    if is_owld:
                        rec.sim_law_pending_exit = "HARD_STOP_INTRADAY"
                    else:
                        sell_px = min(ao, ep * (1.0 - law.hard_stop_loss))
                        rec.sim_law_net_ret = round(float(sell_px / ep - 1.0 - round_trip_cost), 5)
                        rec.sim_law_exit_date = trade_date
                        rec.sim_law_exit_reason = "HARD_STOP_INTRADAY"
                        rec.sim_law_closed = True
                else:
                    usp, vr20, bcp, t5 = fac_map.get(rec.code, (np.nan, np.nan, np.nan, np.nan))
                    should_exit, reason, new_peak, new_stop = TrajectoryLawOp.evaluate_eod_state(
                        entry_price_adj=ep,
                        trigger_low_adj=rec.trigger_low_adj,
                        peak_price_adj=rec.sim_peak_px_adj,
                        hold_days=rec.days_tracked,
                        current_stop_ret=rec.sim_stop_ret,
                        adj_high=ah,
                        adj_close=ac,
                        upper_shadow_pressure=usp,
                        vol_ratio_20d=vr20,
                        bar_close_pos=bcp,
                        turn_level_5d=t5,
                        law=law,
                        hyp_status="ACTIVE",
                    )
                    rec.sim_peak_px_adj = new_peak
                    rec.sim_stop_ret = new_stop
                    if should_exit:
                        rec.sim_law_pending_exit = reason

            if rec.days_tracked >= 20 and rec.sim_law_closed:
                rec.verify_status = "VERIFIED"
                to_deactivate.append(idx)

        # Pass 2: Initialize T+1 open benchmark price for newly entered records (enter_date < trade_date)
        for idx in list(self._active_indices):
            rec = self.records[idx]
            if rec.verify_status != "PENDING_ENTRY" or rec.enter_date >= trade_date:
                continue
            bar = bars_today.get(rec.code)
            if bar is None:
                rec.verify_status = "UNBUYABLE"
                to_deactivate.append(idx)
                continue
            ao, ah, _al, _ac, is_susp, is_olu, is_owlu, _old, _owld = bar
            if is_susp or is_olu or is_owlu or ao <= 0.0:
                rec.verify_status = "UNBUYABLE"
                to_deactivate.append(idx)
                continue
            rec.sim_entry_date = trade_date
            rec.sim_entry_px_adj = float(ao)
            rec.sim_peak_px_adj = float(max(ao, ah))
            rec.verify_status = "TRACKING"

        for idx in to_deactivate:
            self._active_indices.discard(idx)

    def summarize_review(self, pool_type: str) -> dict[str, Any]:
        """Compute post-entry review stats grouped by action_taken (BOUGHT vs UNSELECTED vs GUARD_REJECTED etc.)."""
        sub = [r for r in self.records if r.pool_type == pool_type]
        if not sub:
            return {"pool_type": pool_type, "total_records": 0, "by_action": {}}
        df = pd.DataFrame([r.to_dict() for r in sub])
        by_action: dict[str, Any] = {}
        for act, g in df.groupby("action_taken"):
            v10 = g["ret_10d"].dropna()
            v20 = g["ret_20d"].dropna()
            vlaw = g["sim_law_net_ret"].dropna()
            by_action[str(act)] = {
                "count": int(len(g)),
                "verified_law_cnt": int(len(vlaw)),
                "mean_ret_10d": round(float(v10.mean()), 4) if len(v10) else None,
                "mean_ret_20d": round(float(v20.mean()), 4) if len(v20) else None,
                "mean_max_gain_20d": round(float(g["max_gain_20d"].dropna().mean()), 4) if g["max_gain_20d"].notna().any() else None,
                "sim_law_mean_ret": round(float(vlaw.mean()), 4) if len(vlaw) else None,
                "sim_law_win_rate": round(float((vlaw > 0).mean()), 4) if len(vlaw) else None,
            }
        return {
            "pool_type": pool_type,
            "total_records": int(len(df)),
            "by_action": by_action,
        }
