"""TrajectoryLawOp: Unified stock dynamics shared by BOTH Pool 4 (ShadowLedger) and Pool 1 (HoldingPool)."""

from __future__ import annotations

import numpy as np

from stock_sd.mvp.objects import HoldingPosition, ShadowRecord, StrategyHypothesis, TrajectoryLaw


class TrajectoryLawOp:
    """Single source of truth for exit dynamics: hard stop, time-stop, breakeven escalation, and uncapped exhaustion."""

    @staticmethod
    def default_law(track: str, as_of_date: str, sample_waves: int = 0) -> TrajectoryLaw:
        if track == "short_capital":
            return TrajectoryLaw(
                fitted_as_of=as_of_date,
                sample_waves=sample_waves,
                hard_stop_loss=0.06,
                early_falsify_days=0,
                early_falsify_ret=-0.05,
                time_stop_days=7,
                time_stop_min_ret=0.02,
                breakeven_trigger_ret=0.10,
                breakeven_floor_ret=0.01,
                trailing_activate_ret=0.14,
                trailing_drawdown_pct=0.07,
                win_ret_threshold=0.05,
                median_win_days=6.0,
                p80_win_pullback=-0.04,
                max_hold_days=15,
            )
        return TrajectoryLaw(
            fitted_as_of=as_of_date,
            sample_waves=sample_waves,
            hard_stop_loss=0.08,
            early_falsify_days=0,
            early_falsify_ret=-0.06,
            time_stop_days=15,
            time_stop_min_ret=0.02,
            breakeven_trigger_ret=0.15,
            breakeven_floor_ret=0.02,
            trailing_activate_ret=0.20,
            trailing_drawdown_pct=0.09,
            win_ret_threshold=0.08,
            median_win_days=14.0,
            p80_win_pullback=-0.05,
            max_hold_days=45,
        )

    @classmethod
    def fit_law(
        cls,
        hyp: StrategyHypothesis,
        settled_records: list[ShadowRecord],
        as_of_date: str,
    ) -> TrajectoryLaw:
        """Fit TrajectoryLaw strictly using closed shadow records with exit_date <= as_of_date."""
        hist = [
            r
            for r in settled_records
            if r.hypothesis_id == hyp.hypothesis_id
            and r.status == "CLOSED"
            and r.exit_date
            and r.exit_date <= as_of_date
        ]
        law = cls.default_law(hyp.track, as_of_date, sample_waves=len(hist))
        if len(hist) < 20:
            return law

        win_days = [r.hold_days for r in hist if r.is_win == 1 and r.hold_days > 0]
        if len(win_days) >= 10:
            med_w = float(np.median(win_days))
            law.median_win_days = round(med_w, 1)
            if hyp.track == "short_capital":
                law.time_stop_days = int(np.clip(round(med_w * 1.25), 6, 9))
            else:
                law.time_stop_days = int(np.clip(round(med_w * 1.15), 12, 18))
        return law

    @staticmethod
    def resolve_stop_thresholds(law: TrajectoryLaw, atr20_pct: float | None = None) -> tuple[float, float]:
        """Return (eod_stop_loss, intraday_crash_stop) calibrated via E_ATR_3X_EOD when enabled."""
        if law.use_atr_eod_stop and atr20_pct is not None and np.isfinite(atr20_pct) and atr20_pct > 0.0:
            eod_sl = float(np.clip(law.atr_eod_mult * atr20_pct, law.atr_eod_min, law.atr_eod_max))
            crash_sl = float(np.clip(law.atr_crash_mult * atr20_pct, law.atr_crash_min, law.atr_crash_max))
            return eod_sl, crash_sl
        if law.use_atr_eod_stop:
            return float(law.hard_stop_loss), max(float(law.hard_stop_loss) + 0.04, float(law.atr_crash_min))
        return float(law.hard_stop_loss), float(law.hard_stop_loss)

    @staticmethod
    def evaluate_eod_state(
        entry_price_adj: float,
        trigger_low_adj: float,
        peak_price_adj: float,
        hold_days: int,
        current_stop_ret: float,
        adj_high: float,
        adj_close: float,
        upper_shadow_pressure: float,
        vol_ratio_20d: float,
        bar_close_pos: float,
        turn_level_5d: float,
        law: TrajectoryLaw,
        hyp_status: str = "TIER_A",
        atr20_pct: float | None = None,
    ) -> tuple[bool, str, float, float]:
        """Pure stateless EOD exit evaluator shared identically by Pool 1 (Holding), Pool 4 (Shadow), and PoolHistory!

        Returns: (should_exit_next_open, exit_reason, new_peak_price_adj, new_current_stop_ret)
        """
        new_peak = float(max(peak_price_adj, adj_high))
        if entry_price_adj <= 0.0:
            return True, "INVALID_ENTRY_PRICE", new_peak, current_stop_ret

        close_ret = adj_close / entry_price_adj - 1.0
        peak_ret = new_peak / entry_price_adj - 1.0
        dd_from_peak = adj_close / new_peak - 1.0 if new_peak > 0 else 0.0

        eod_sl, _crash_sl = TrajectoryLawOp.resolve_stop_thresholds(law, atr20_pct=atr20_pct)

        # Dynamic stop escalation (independent holding contract: TIER_B/C demotion does NOT panic-sell open positions)
        if atr20_pct is not None and current_stop_ret < 0.0:
            new_stop = -eod_sl
        else:
            new_stop = max(current_stop_ret, -eod_sl)
        if peak_ret >= law.breakeven_trigger_ret:
            new_stop = max(new_stop, law.breakeven_floor_ret)
        if hyp_status == "RETIRED" and close_ret >= 0.12:
            new_stop = max(new_stop, close_ret - 0.06)

        # 1. Hard stop or escalated breakeven stop
        if close_ret <= new_stop:
            tag = "BREAKEVEN_STOP" if new_stop >= 0.0 else "HARD_STOP_EOD"
            return True, tag, new_peak, new_stop

        # 2. Optional early falsification (only when explicitly enabled > 0)
        if (
            law.early_falsify_days > 0
            and hold_days <= law.early_falsify_days
            and trigger_low_adj > 0.0
            and adj_close < trigger_low_adj
            and close_ret <= law.early_falsify_ret
        ):
            return True, "EARLY_FALSIFY", new_peak, new_stop

        # 3. Time-stop velocity filter (free slots from sideways zombies)
        if (
            hold_days >= law.time_stop_days
            and close_ret < law.time_stop_min_ret
            and peak_ret < law.breakeven_trigger_ret
        ):
            return True, "TIME_STOP_SIDEWAYS", new_peak, new_stop

        # 4. Uncapped fish-body trailing & K-line supply-demand exhaustion exit
        if peak_ret >= law.trailing_activate_ret:
            if dd_from_peak <= -law.trailing_drawdown_pct:
                return True, "TRAILING_PROFIT_EXIT", new_peak, new_stop
            if (
                np.isfinite(upper_shadow_pressure)
                and np.isfinite(vol_ratio_20d)
                and np.isfinite(bar_close_pos)
                and upper_shadow_pressure >= 1.3
                and vol_ratio_20d >= 2.2
                and bar_close_pos <= 0.30
            ):
                return True, "EXHAUSTION_UPPER_SHADOW", new_peak, new_stop
            if (
                np.isfinite(turn_level_5d)
                and np.isfinite(bar_close_pos)
                and turn_level_5d >= 22.0
                and bar_close_pos <= 0.25
            ):
                return True, "EXHAUSTION_CLIMAX_TURN", new_peak, new_stop

        # 5. Maximum hold expiry
        if hold_days >= law.max_hold_days:
            return True, "MAX_HOLD_EXPIRY", new_peak, new_stop

        return False, "", new_peak, new_stop

    @classmethod
    def evaluate_holding_eod(
        cls,
        pos: HoldingPosition,
        adj_high: float,
        adj_close: float,
        upper_shadow_pressure: float,
        vol_ratio_20d: float,
        bar_close_pos: float,
        turn_level_5d: float,
        law: TrajectoryLaw,
        hyp_status: str,
    ) -> tuple[bool, str]:
        """In-place wrapper around stateless evaluate_eod_state for Pool 1 HoldingPosition."""
        pos.hold_days += 1
        should_exit, reason, new_peak, new_stop = cls.evaluate_eod_state(
            entry_price_adj=pos.entry_price_adj,
            trigger_low_adj=pos.trigger_low_adj,
            peak_price_adj=pos.peak_price_adj,
            hold_days=pos.hold_days,
            current_stop_ret=pos.current_stop_ret,
            adj_high=adj_high,
            adj_close=adj_close,
            upper_shadow_pressure=upper_shadow_pressure,
            vol_ratio_20d=vol_ratio_20d,
            bar_close_pos=bar_close_pos,
            turn_level_5d=turn_level_5d,
            law=law,
            hyp_status=hyp_status,
            atr20_pct=pos.entry_atr20_pct,
        )
        pos.peak_price_adj = new_peak
        pos.current_stop_ret = new_stop
        return should_exit, reason
