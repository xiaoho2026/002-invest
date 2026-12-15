"""BayesianSurvivalOp (MVP v0.3): Tiered Metabolism (TIER_A/B/C/RETIRED), Expected-Return Bayesian Ledger & Emergency Circuit-Breaker."""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from stock_sd.attribution.stats import beta_ppf
from stock_sd.data.config import DataConfig
from stock_sd.mvp.objects import (
    BayesianLedger,
    ObserverModeConfig,
    ShadowRecord,
    StrategyHypothesis,
    normalize_lifecycle_status,
)
from stock_sd.mvp.observer import (
    DEFAULT_EARLY_5D_CONFIG,
    DEFAULT_TREND_10D_CONFIG,
    RiseObserverOp,
    filter_rising_mask,
)
from stock_sd.mvp.repository import HypothesisRepository
from stock_sd.mvp.shadow_ledger import ShadowLedgerStore

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SurvivalConfig:
    """Expected-Net-Return Tiered Metabolism gates (TIER_C <-> TIER_B <-> TIER_A -> RETIRED) with hysteresis."""

    prior_m: float = 30.0
    decay_lambda: float = 0.96
    decay_prior_m: float = 18.0
    regime_prior_m: float = 12.0
    lower_q: float = 0.05
    recent_window_size: int = 25

    # Same-scale rising-pool benchmark net return under unified TrajectoryLaw (empirical baseline ~ -0.18%)
    baseline_ev_gentle: float = -0.0018
    baseline_ev_short: float = -0.0020

    # Promotion TIER_C -> TIER_B (Satellite / Buffer Layer)
    min_promote_b_oos_n: int = 25
    promote_b_min_ev_gentle: float = 0.007
    promote_b_min_ev_short: float = 0.004
    promote_b_min_decay_ev: float = 0.004
    promote_b_min_short_term_ret: float = 0.000

    # Promotion TIER_B -> TIER_A (Core Flagship Layer)
    min_promote_a_oos_n: int = 40
    promote_a_min_ev_gentle: float = 0.014
    promote_a_min_ev_short: float = 0.009
    promote_a_min_decay_ev: float = 0.009
    promote_a_min_short_term_ret: float = 0.004
    promote_a_min_win_rate_pos: float = 0.35

    # Anti-chatter hysteresis cooldown (calendar days between routine weekly flips)
    hysteresis_cooldown_cal_days: int = 14

    # Smooth damped demotion TIER_A -> TIER_B (Friday routine)
    demote_a_to_b_min_decay_ev: float = 0.002
    demote_a_to_b_min_st_ret: float = -0.005
    demote_a_to_b_min_oos_ev: float = 0.005

    # Demotion TIER_B -> TIER_C (revoke live recommendation privilege, return to shadow arena)
    demote_b_to_c_min_decay_ev: float = -0.003
    demote_b_to_c_min_st_ret: float = -0.012
    demote_b_to_c_min_oos_ev: float = -0.001

    # Mid-week Emergency Circuit-Breaker (bypasses Friday schedule & hysteresis if recent waves bleed heavily)
    emergency_min_recent_n: int = 12
    emergency_short_term_ret: float = -0.025

    # Permanent retirement TIER_C -> RETIRED (Anti-Pattern Archive with 365-day re-mine lock)
    retire_min_oos_n: int = 55
    retire_max_oos_ev: float = -0.008
    retire_max_decay_ev: float = -0.005
    anti_pattern_ban_days: int = 365


def _cal_days_between(d1: str, d2: str) -> int:
    if not d1 or not d2:
        return 9999
    return abs((datetime.strptime(d2, "%Y-%m-%d") - datetime.strptime(d1, "%Y-%m-%d")).days)


def _add_cal_days(d: str, days: int) -> str:
    return (datetime.strptime(d, "%Y-%m-%d") + timedelta(days=days)).strftime("%Y-%m-%d")


def is_friday_date(trade_date: str) -> bool:
    return datetime.strptime(trade_date, "%Y-%m-%d").weekday() == 4


def compute_weekly_eval_dates(trading_dates: list[str]) -> set[str]:
    """Identify the last trading day of each ISO week (Friday or pre-holiday Thursday) for routine Tier metabolism."""
    last_of_week: dict[tuple[int, int], str] = {}
    for d in trading_dates:
        dt = datetime.strptime(d, "%Y-%m-%d")
        iso = dt.isocalendar()
        last_of_week[(iso.year, iso.week)] = d
    return set(last_of_week.values())


def update_ledger_with_closed_record(
    ledger: BayesianLedger,
    rec: ShadowRecord,
    cfg: SurvivalConfig,
    track: str = "gentle_mid_long",
) -> None:
    """Incrementally update Expected-Return & BayesianLedger with one newly settled OOS ShadowRecord."""
    if rec.is_win is None or rec.net_ret is None:
        return
    win = int(rec.is_win)
    net_r = float(rec.net_ret)
    is_pos = 1 if net_r > 0.0 else 0

    # 1. Cumulative OOS Expected Net Return & Win/Loss Payoff Decomposition
    old_n = ledger.oos_n
    ledger.oos_n = old_n + 1
    ledger.oos_k = ledger.oos_k + win
    ledger.oos_n_pos = ledger.oos_n_pos + is_pos
    ledger.oos_win_rate_pos = round(float(ledger.oos_n_pos / ledger.oos_n), 4)
    if net_r > 0.0:
        ledger.oos_sum_win_ret = round(ledger.oos_sum_win_ret + net_r, 6)
    else:
        ledger.oos_sum_loss_ret = round(ledger.oos_sum_loss_ret + net_r, 6)
    n_loss = ledger.oos_n - ledger.oos_n_pos
    ledger.oos_avg_win = round(float(ledger.oos_sum_win_ret / ledger.oos_n_pos), 5) if ledger.oos_n_pos > 0 else 0.0
    ledger.oos_avg_loss = round(float(ledger.oos_sum_loss_ret / n_loss), 5) if n_loss > 0 else 0.0

    ledger.oos_mean_net_ret = round(((ledger.oos_mean_net_ret * old_n) + net_r) / ledger.oos_n, 5)
    base_ev = cfg.baseline_ev_gentle if track == "gentle_mid_long" else cfg.baseline_ev_short
    ledger.oos_excess_ev = round(ledger.oos_mean_net_ret - base_ev, 5)

    # Beta-Binomial posterior (kept for diagnostic calibration alongside primary EV metric)
    p0 = float(np.clip(ledger.prior_p0, 1e-4, 1.0 - 1e-4))
    m = float(ledger.prior_m if ledger.prior_m > 0 else cfg.prior_m)
    a_post = m * p0 + ledger.oos_k
    b_post = m * (1.0 - p0) + (ledger.oos_n - ledger.oos_k)
    ledger.posterior_mean = round(float(a_post / (a_post + b_post)), 4)
    ledger.posterior_lower = round(float(beta_ppf(cfg.lower_q, a_post, b_post)), 4)

    # 2. Exponential time-decayed Expected Net Return & decayed win posterior
    lam = float(cfg.decay_lambda)
    ledger.decay_lambda = lam
    ledger.decay_eff_n = round(lam * ledger.decay_eff_n + 1.0, 4)
    ledger.decay_eff_k = round(lam * ledger.decay_eff_k + float(win), 4)
    ledger.decay_eff_ret_sum = round(lam * ledger.decay_eff_ret_sum + net_r, 6)
    # Shrink decayed EV gently toward baseline_ev with pseudo-count 6 to prevent 1-trade spikes
    shrink_m = 6.0
    ledger.decay_mean_net_ret = round(
        float((ledger.decay_eff_ret_sum + shrink_m * base_ev) / (ledger.decay_eff_n + shrink_m)),
        5,
    )

    dm = float(cfg.decay_prior_m)
    da = dm * p0 + ledger.decay_eff_k
    db = dm * (1.0 - p0) + max(0.0, ledger.decay_eff_n - ledger.decay_eff_k)
    ledger.decay_posterior_mean = round(float(da / (da + db)), 4)
    ledger.decay_posterior_lower = round(float(beta_ppf(cfg.lower_q, da, db)), 4)

    # 3. Rolling short-term stability window (last N closed shadow trades)
    ledger.recent_rets.append(round(net_r, 5))
    if len(ledger.recent_rets) > cfg.recent_window_size:
        ledger.recent_rets = ledger.recent_rets[-cfg.recent_window_size :]
    ledger.short_term_mean_ret = round(float(np.mean(ledger.recent_rets)), 5)
    ledger.short_term_win_rate = round(float(np.mean([1.0 if r > 0 else 0.0 for r in ledger.recent_rets])), 4)

    # 4. Regime-conditioned OOS statistics (OFFENSIVE / ROTATION / DEFENSIVE)
    reg = rec.regime_at_trigger or "UNKNOWN"
    r_st = ledger.regime_stats.get(
        reg,
        {
            "n": 0,
            "k": 0,
            "n_pos": 0,
            "mean_net_ret": 0.0,
            "win_rate_pos": 0.0,
            "posterior_mean": round(p0, 4),
            "posterior_lower": round(p0 * 0.7, 4),
        },
    )
    rn_old = int(r_st["n"])
    rn_new = rn_old + 1
    rk_new = int(r_st["k"]) + win
    rpos_new = int(r_st.get("n_pos", 0)) + is_pos
    rmean_ret = ((float(r_st["mean_net_ret"]) * rn_old) + net_r) / rn_new
    rm = float(cfg.regime_prior_m)
    ra = rm * p0 + rk_new
    rb = rm * (1.0 - p0) + (rn_new - rk_new)
    ledger.regime_stats[reg] = {
        "n": rn_new,
        "k": rk_new,
        "n_pos": rpos_new,
        "win_rate_pos": round(float(rpos_new / rn_new), 4),
        "mean_net_ret": round(float(rmean_ret), 5),
        "posterior_mean": round(float(ra / (ra + rb)), 4),
        "posterior_lower": round(float(beta_ppf(cfg.lower_q, ra, rb)), 4),
    }

    ledger.last_updated_date = rec.exit_date or rec.trigger_date


def evaluate_lifecycle_transition(
    hyp: StrategyHypothesis,
    trade_date: str,
    cfg: SurvivalConfig,
    is_weekly_eval: bool = True,
) -> dict[str, Any] | None:
    """Apply Tiered Metabolism (`TIER_C <-> TIER_B <-> TIER_A -> RETIRED`) with weekly damping & mid-week circuit-breaker."""
    cur = normalize_lifecycle_status(hyp.lifecycle_status)
    hyp.lifecycle_status = cur
    if cur == "RETIRED":
        return None

    led = hyp.bayesian_ledger
    is_gentle = hyp.track == "gentle_mid_long"
    days_since_flip = _cal_days_between(led.last_status_change_date, trade_date)

    # -------------------------------------------------------------------------
    # 0. Mid-Week Emergency Circuit-Breaker (runs EVERY trading day for TIER_A / TIER_B)
    # -------------------------------------------------------------------------
    if cur in ("TIER_A", "TIER_B"):
        if len(led.recent_rets) >= cfg.emergency_min_recent_n and led.short_term_mean_ret <= cfg.emergency_short_term_ret:
            hyp.lifecycle_status = "TIER_C"
            led.last_status_change_date = trade_date
            return {
                "date": trade_date,
                "hypothesis_id": hyp.hypothesis_id,
                "from": cur,
                "to": "TIER_C",
                "trigger": "EMERGENCY_CIRCUIT_BREAKER",
                "reason": f"recent_{len(led.recent_rets)}_ret={led.short_term_mean_ret*100:+.2f}% <= {cfg.emergency_short_term_ret*100:+.2f}%",
            }

    # All routine promotions, damped demotions, and retirements happen ONLY on Weekly Eval (Friday)
    if not is_weekly_eval:
        return None

    # -------------------------------------------------------------------------
    # 1. Anti-Pattern Retirement: TIER_C -> RETIRED
    # -------------------------------------------------------------------------
    if (
        cur == "TIER_C"
        and led.oos_n >= cfg.retire_min_oos_n
        and led.oos_mean_net_ret <= cfg.retire_max_oos_ev
        and led.decay_mean_net_ret <= cfg.retire_max_decay_ev
    ):
        hyp.lifecycle_status = "RETIRED"
        hyp.retired_until = _add_cal_days(trade_date, cfg.anti_pattern_ban_days)
        led.last_status_change_date = trade_date
        led.retire_reason = (
            f"oos_n={led.oos_n}, oos_ev={led.oos_mean_net_ret*100:+.2f}%, decay_ev={led.decay_mean_net_ret*100:+.2f}%"
        )
        return {
            "date": trade_date,
            "hypothesis_id": hyp.hypothesis_id,
            "from": "TIER_C",
            "to": "RETIRED",
            "trigger": "WEEKLY_RETIRE",
            "reason": f"{led.retire_reason}; anti-pattern ban until {hyp.retired_until}",
        }

    # -------------------------------------------------------------------------
    # 2. Promotion TIER_C -> TIER_B (Shadow Arena -> Satellite Buffer)
    # -------------------------------------------------------------------------
    if cur == "TIER_C":
        if days_since_flip < cfg.hysteresis_cooldown_cal_days:
            return None
        min_ev_b = cfg.promote_b_min_ev_gentle if is_gentle else cfg.promote_b_min_ev_short
        short_ok = len(led.recent_rets) >= 10 and led.short_term_mean_ret >= cfg.promote_b_min_short_term_ret
        if (
            led.oos_n >= cfg.min_promote_b_oos_n
            and led.oos_mean_net_ret >= min_ev_b
            and led.decay_mean_net_ret >= cfg.promote_b_min_decay_ev
            and short_ok
        ):
            hyp.lifecycle_status = "TIER_B"
            led.last_status_change_date = trade_date
            return {
                "date": trade_date,
                "hypothesis_id": hyp.hypothesis_id,
                "from": "TIER_C",
                "to": "TIER_B",
                "trigger": "WEEKLY_PROMOTE",
                "reason": (
                    f"oos_n={led.oos_n}, oos_ev={led.oos_mean_net_ret*100:+.2f}%, "
                    f"decay_ev={led.decay_mean_net_ret*100:+.2f}%, st_ret={led.short_term_mean_ret*100:+.2f}%"
                ),
            }
        return None

    # -------------------------------------------------------------------------
    # 3. TIER_B: Either Promote -> TIER_A or Demote -> TIER_C (with hysteresis)
    # -------------------------------------------------------------------------
    if cur == "TIER_B":
        if days_since_flip < cfg.hysteresis_cooldown_cal_days:
            return None
        min_ev_a = cfg.promote_a_min_ev_gentle if is_gentle else cfg.promote_a_min_ev_short
        if (
            led.oos_n >= cfg.min_promote_a_oos_n
            and led.oos_mean_net_ret >= min_ev_a
            and led.decay_mean_net_ret >= cfg.promote_a_min_decay_ev
            and led.short_term_mean_ret >= cfg.promote_a_min_short_term_ret
            and led.oos_win_rate_pos >= cfg.promote_a_min_win_rate_pos
        ):
            hyp.lifecycle_status = "TIER_A"
            led.last_status_change_date = trade_date
            return {
                "date": trade_date,
                "hypothesis_id": hyp.hypothesis_id,
                "from": "TIER_B",
                "to": "TIER_A",
                "trigger": "WEEKLY_PROMOTE",
                "reason": (
                    f"oos_n={led.oos_n}, oos_ev={led.oos_mean_net_ret*100:+.2f}%, "
                    f"decay_ev={led.decay_mean_net_ret*100:+.2f}%, win_pos={led.oos_win_rate_pos*100:.1f}%"
                ),
            }

        if (
            led.decay_mean_net_ret < cfg.demote_b_to_c_min_decay_ev
            or (len(led.recent_rets) >= 12 and led.short_term_mean_ret < cfg.demote_b_to_c_min_st_ret)
            or led.oos_mean_net_ret < cfg.demote_b_to_c_min_oos_ev
        ):
            hyp.lifecycle_status = "TIER_C"
            led.last_status_change_date = trade_date
            return {
                "date": trade_date,
                "hypothesis_id": hyp.hypothesis_id,
                "from": "TIER_B",
                "to": "TIER_C",
                "trigger": "WEEKLY_DEMOTE",
                "reason": (
                    f"oos_ev={led.oos_mean_net_ret*100:+.2f}%, "
                    f"decay_ev={led.decay_mean_net_ret*100:+.2f}%, st_ret={led.short_term_mean_ret*100:+.2f}%"
                ),
            }
        return None

    # -------------------------------------------------------------------------
    # 4. TIER_A: Smooth Damped Demotion -> TIER_B (never straight to RETIRED on mild noise)
    # -------------------------------------------------------------------------
    if cur == "TIER_A":
        if days_since_flip < cfg.hysteresis_cooldown_cal_days:
            return None
        if (
            led.decay_mean_net_ret < cfg.demote_a_to_b_min_decay_ev
            or (len(led.recent_rets) >= 12 and led.short_term_mean_ret < cfg.demote_a_to_b_min_st_ret)
            or led.oos_mean_net_ret < cfg.demote_a_to_b_min_oos_ev
        ):
            hyp.lifecycle_status = "TIER_B"
            led.last_status_change_date = trade_date
            return {
                "date": trade_date,
                "hypothesis_id": hyp.hypothesis_id,
                "from": "TIER_A",
                "to": "TIER_B",
                "trigger": "WEEKLY_DAMPED_DEMOTE",
                "reason": (
                    f"oos_ev={led.oos_mean_net_ret*100:+.2f}%, "
                    f"decay_ev={led.decay_mean_net_ret*100:+.2f}%, st_ret={led.short_term_mean_ret*100:+.2f}%"
                ),
            }
    return None


def compute_current_regime_confidence(
    hyp: StrategyHypothesis,
    cur_regime: str,
    cfg: SurvivalConfig | None = None,
) -> dict[str, Any]:
    """Hierarchical Bayesian shrinkage of regime-specific OOS Expected Net Return & Regime-Muting check."""
    scfg = cfg or SurvivalConfig()
    led = hyp.bayesian_ledger
    base_ev = float(led.decay_mean_net_ret if led.decay_eff_n >= 5.0 else led.oos_mean_net_ret)
    base_mean = float(np.clip(led.decay_posterior_mean, 1e-4, 1.0 - 1e-4))
    reg_st = led.regime_stats.get(cur_regime)

    if not reg_st or int(reg_st.get("n", 0)) == 0:
        # Unknown performance in DEFENSIVE -> mute unless strategy is an elite TIER_A
        muted = cur_regime == "DEFENSIVE" and not (
            hyp.lifecycle_status == "TIER_A" and led.oos_mean_net_ret >= 0.020 and led.short_term_mean_ret >= 0.005
        )
        return {
            "regime_n": 0,
            "regime_mean_net_ret": round(base_ev, 5),
            "regime_ev_shrunk": round(base_ev, 5),
            "regime_posterior_mean": round(base_mean, 4),
            "regime_posterior_lower": round(float(led.decay_posterior_lower), 4),
            "regime_lift": round(base_mean / max(led.prior_p0, 1e-4), 4),
            "regime_muted": muted,
        }

    rn = int(reg_st["n"])
    rk = int(reg_st["k"])
    r_ev = float(reg_st.get("mean_net_ret", 0.0))
    m = float(scfg.regime_prior_m)
    shrunk_ev = (m * base_ev + rn * r_ev) / (m + rn)

    a = m * base_mean + rk
    b = m * (1.0 - base_mean) + (rn - rk)
    mean_r = a / (a + b)
    lower_r = beta_ppf(scfg.lower_q, a, b)

    # Regime-Muting gate (Scenario 3)
    muted = False
    if cur_regime == "DEFENSIVE":
        if rn >= 6 and r_ev < 0.002:
            muted = True
        elif rn < 6 and not (hyp.lifecycle_status == "TIER_A" and led.oos_mean_net_ret >= 0.020 and r_ev >= 0.0):
            muted = True
    elif rn >= 10 and r_ev < -0.010:
        muted = True

    return {
        "regime_n": rn,
        "regime_mean_net_ret": round(r_ev, 5),
        "regime_ev_shrunk": round(float(shrunk_ev), 5),
        "regime_posterior_mean": round(float(mean_r), 4),
        "regime_posterior_lower": round(float(lower_r), 4),
        "regime_lift": round(float(mean_r / max(led.prior_p0, 1e-4)), 4),
        "regime_muted": muted,
    }


class BayesianSurvivalOp:
    """Module 4 Operator (v0.3): Drives Pool 4 ShadowLedger + Expected-Return Ledger + Weekly Tier A/B/C Metabolism."""

    def __init__(
        self,
        data_cfg: DataConfig,
        survival_cfg: SurvivalConfig | None = None,
    ) -> None:
        self.data_cfg = data_cfg
        self.cfg = survival_cfg or SurvivalConfig()
        self.observer = RiseObserverOp(data_cfg)
        self.data_root = data_cfg.storage.data_root

    def step_single_day(
        self,
        trade_date: str,
        bars_today: dict[str, tuple[float, float, float, float, bool, bool, bool, bool, bool]],
        day_panel: pd.DataFrame,
        hypotheses: list[StrategyHypothesis],
        shadow_store: ShadowLedgerStore,
        mode_cfgs: dict[str, ObserverModeConfig],
        fac_today: dict[str, tuple[float, float, float, float]] | None = None,
        is_weekly_eval: bool | None = None,
    ) -> dict[str, Any]:
        """Execute one strict chronological trading day (T): settle -> fill T+1 -> update ledgers -> metabolism -> register T hits."""
        if is_weekly_eval is None:
            is_weekly_eval = is_friday_date(trade_date)

        if fac_today is None and not day_panel.empty:
            fac_today = {
                str(c): (
                    float(u) if pd.notna(u) else np.nan,
                    float(v) if pd.notna(v) else np.nan,
                    float(b) if pd.notna(b) else np.nan,
                    float(t) if pd.notna(t) else np.nan,
                )
                for c, u, v, b, t in zip(
                    day_panel["code"].to_numpy(),
                    day_panel["upper_shadow_pressure"].to_numpy(),
                    day_panel["vol_ratio_20d"].to_numpy(),
                    day_panel["bar_close_pos"].to_numpy(),
                    day_panel["turn_level_5d"].to_numpy(),
                )
            }

        newly_closed, exec_stats = shadow_store.advance_day(trade_date, bars_today, mode_cfgs, fac_today=fac_today)

        hyp_map = {h.hypothesis_id: h for h in hypotheses}
        touched_ids: set[str] = set()
        for rec in newly_closed:
            h = hyp_map.get(rec.hypothesis_id)
            if h is not None:
                update_ledger_with_closed_record(h.bayesian_ledger, rec, self.cfg, track=h.track)
                touched_ids.add(h.hypothesis_id)

        # On weekly eval day (Friday), evaluate ALL non-retired strategies; mid-week only check touched for emergency circuit-breaker
        eval_ids = (
            sorted(h.hypothesis_id for h in hypotheses if h.lifecycle_status != "RETIRED")
            if is_weekly_eval
            else sorted(touched_ids)
        )
        transitions: list[dict[str, Any]] = []
        for hid in eval_ids:
            tr = evaluate_lifecycle_transition(hyp_map[hid], trade_date, self.cfg, is_weekly_eval=is_weekly_eval)
            if tr is not None:
                transitions.append(tr)

        new_signals = 0
        dedup_confirms = 0
        rising_counts: dict[str, int] = {}
        rising_rows_to_log: list[dict[str, Any]] = []

        if not day_panel.empty:
            cur_regime = str(day_panel["regime_state"].iloc[0]) if "regime_state" in day_panel.columns else ""
            for mode_id, mcfg in mode_cfgs.items():
                mask = filter_rising_mask(day_panel, mcfg)
                r_df = day_panel.loc[mask].reset_index(drop=True)
                rising_counts[mode_id] = len(r_df)
                if r_df.empty:
                    continue

                for _, r_row in r_df[["date", "code", "board", mcfg.ret_col, "ret_5d_atr", "turn_level_5d"]].iterrows():
                    rising_rows_to_log.append(
                        {
                            "date": str(r_row["date"])[:10],
                            "code": str(r_row["code"]),
                            "board": str(r_row["board"]),
                            "observer_mode": mode_id,
                            "ret_obs": round(float(r_row[mcfg.ret_col]), 4),
                            "ret_5d_atr": round(float(r_row["ret_5d_atr"]), 3),
                            "turn_5d": round(float(r_row["turn_level_5d"]), 2),
                            "regime_state": cur_regime,
                        }
                    )

                mode_hyps = [h for h in hypotheses if h.observer_mode == mode_id and h.lifecycle_status != "RETIRED"]
                codes_arr = r_df["code"].astype(str).to_numpy()
                low_adj_arr = (
                    (r_df["low"].to_numpy(dtype=np.float64) * r_df["cum_adj_factor"].to_numpy(dtype=np.float64))
                    if ("low" in r_df.columns and "cum_adj_factor" in r_df.columns)
                    else np.zeros(len(r_df), dtype=np.float64)
                )
                for h in mode_hyps:
                    hit_mask = h.match_mask(r_df)
                    if not np.any(hit_mask):
                        continue
                    for idx_h in np.flatnonzero(hit_mask):
                        is_new, _rec = shadow_store.register_signal(
                            hypothesis_id=h.hypothesis_id,
                            observer_mode=mode_id,
                            code=str(codes_arr[idx_h]),
                            trigger_date=trade_date,
                            regime_at_trigger=cur_regime,
                            cooldown_days=mcfg.cooldown_days,
                            trigger_low_adj=float(low_adj_arr[idx_h]),
                        )
                        if is_new:
                            new_signals += 1
                        else:
                            dedup_confirms += 1

        return {
            "date": trade_date,
            "is_weekly_eval": is_weekly_eval,
            "exec_stats": exec_stats,
            "newly_closed": len(newly_closed),
            "transitions": transitions,
            "rising_counts": rising_counts,
            "new_shadow_waves": new_signals,
            "dedup_confirms": dedup_confirms,
            "rising_rows_to_log": rising_rows_to_log,
        }

    def run_replay(
        self,
        start_date: str,
        end_date: str,
        repository: HypothesisRepository,
        shadow_store: ShadowLedgerStore,
        modes: list[ObserverModeConfig] | None = None,
        rising_log_path: Path | None = None,
        reset_shadow_and_ledgers: bool = False,
    ) -> dict[str, Any]:
        """Chronologically replay [start_date .. end_date] day-by-day with zero future leakage."""
        mode_list = modes or [DEFAULT_TREND_10D_CONFIG, DEFAULT_EARLY_5D_CONFIG]
        mode_cfgs = {m.mode_id: m for m in mode_list}

        hypotheses = repository.load()
        if not hypotheses:
            raise ValueError(f"Empty HypothesisRepository at {repository.path}; run `stock-sd mvp-mine` first.")

        if reset_shadow_and_ledgers:
            shadow_store.records.clear()
            shadow_store._latest_idx.clear()
            shadow_store._active_indices.clear()
            shadow_store._date_ord.clear()
            shadow_store._next_ord = 0
            for h in hypotheses:
                p0 = h.bayesian_ledger.prior_p0
                pm = h.bayesian_ledger.prior_m
                h.lifecycle_status = "TIER_C"
                h.retired_until = ""
                h.bayesian_ledger = BayesianLedger(
                    prior_p0=p0,
                    prior_m=pm,
                    posterior_mean=p0,
                    posterior_lower=round(max(0.05, p0 * 0.70), 4),
                    decay_posterior_mean=p0,
                    decay_posterior_lower=round(max(0.05, p0 * 0.70), 4),
                )
        else:
            shadow_store.load()

        bars_all = self.observer._load_bars_with_obs_returns(start_date, end_date)
        bars_win = bars_all.loc[bars_all["date"] >= start_date].copy()
        del bars_all
        assert str(bars_win["date"].max()) <= end_date

        fac_files = self.observer._factor_files_for_range(start_date, end_date)
        con = duckdb.connect(":memory:")
        fac_df = con.execute(
            f"""
            SELECT * FROM read_parquet({fac_files})
            WHERE CAST(date AS DATE) >= DATE '{start_date}'
              AND CAST(date AS DATE) <= DATE '{end_date}'
            """
        ).df()
        con.close()
        fac_df["date"] = pd.to_datetime(fac_df["date"]).dt.strftime("%Y-%m-%d")

        _macro_df, mkt_df, _sec_df = self.observer._load_context_tables(start_date, end_date)
        bar_join_cols = ["code", "date", "low", "cum_adj_factor", "pct_chg", "ret_5d", "ret_10d", "is_one_word_limit_up", "is_limit_down_close"]
        panel = fac_df.merge(bars_win[bar_join_cols], on=["code", "date"], how="inner").merge(mkt_df, on="date", how="left")
        del fac_df

        adj = bars_win["cum_adj_factor"].to_numpy(dtype=np.float64)
        bars_win["_ao"] = bars_win["open"].to_numpy(dtype=np.float64) * adj
        bars_win["_ah"] = bars_win["high"].to_numpy(dtype=np.float64) * adj
        bars_win["_al"] = bars_win["low"].to_numpy(dtype=np.float64) * adj
        bars_win["_ac"] = bars_win["close"].to_numpy(dtype=np.float64) * adj

        bars_by_date = {d: g for d, g in bars_win.groupby("date", sort=True)}
        panel_by_date = {d: g for d, g in panel.groupby("date", sort=True)}
        trading_dates = sorted(bars_by_date.keys())
        weekly_eval_dates = compute_weekly_eval_dates(trading_dates)

        all_transitions: list[dict[str, Any]] = []
        all_rising_logs: list[dict[str, Any]] = []
        total_closed = 0
        total_new_waves = 0
        total_dedup = 0

        for d in trading_dates:
            b_df = bars_by_date[d]
            bars_today = {
                str(c): (float(ao), float(ah), float(al), float(ac), bool(su), bool(olu), bool(owlu), bool(old), bool(owld))
                for c, ao, ah, al, ac, su, olu, owlu, old, owld in zip(
                    b_df["code"].to_numpy(),
                    b_df["_ao"].to_numpy(),
                    b_df["_ah"].to_numpy(),
                    b_df["_al"].to_numpy(),
                    b_df["_ac"].to_numpy(),
                    b_df["is_suspended"].fillna(False).to_numpy(dtype=bool),
                    b_df["is_open_limit_up"].fillna(False).to_numpy(dtype=bool),
                    b_df["is_one_word_limit_up"].fillna(False).to_numpy(dtype=bool),
                    b_df["is_open_limit_down"].fillna(False).to_numpy(dtype=bool),
                    b_df["is_one_word_limit_down"].fillna(False).to_numpy(dtype=bool),
                )
            }
            p_df = panel_by_date.get(d, pd.DataFrame())
            step_res = self.step_single_day(
                d,
                bars_today,
                p_df,
                hypotheses,
                shadow_store,
                mode_cfgs,
                is_weekly_eval=(d in weekly_eval_dates),
            )
            total_closed += step_res["newly_closed"]
            total_new_waves += step_res["new_shadow_waves"]
            total_dedup += step_res["dedup_confirms"]
            all_transitions.extend(step_res["transitions"])
            all_rising_logs.extend(step_res["rising_rows_to_log"])

        repository.save(hypotheses, meta={"last_survival_replay": f"{start_date} .. {end_date}", "version": "v0.3"})
        shadow_store.save()

        rlog_path = rising_log_path or (self.data_root / "mvp" / "rising_events_log.parquet")
        rlog_path.parent.mkdir(parents=True, exist_ok=True)
        new_rlog_df = pd.DataFrame(all_rising_logs)
        if not reset_shadow_and_ledgers and rlog_path.exists() and not new_rlog_df.empty:
            old_rlog = pd.read_parquet(rlog_path)
            combined_rlog = pd.concat([old_rlog, new_rlog_df], ignore_index=True).drop_duplicates(
                subset=["date", "code", "observer_mode"], keep="last"
            )
        else:
            combined_rlog = new_rlog_df
        tmp_r = rlog_path.with_suffix(".tmp.parquet")
        combined_rlog.to_parquet(tmp_r, index=False)
        os.replace(tmp_r, rlog_path)

        status_counts = HypothesisRepository._count_statuses(hypotheses)
        ranked = sorted(
            hypotheses,
            key=lambda h: (
                {"TIER_A": 3, "TIER_B": 2, "TIER_C": 1, "RETIRED": 0}.get(h.lifecycle_status, 0),
                h.bayesian_ledger.oos_mean_net_ret,
                h.bayesian_ledger.decay_mean_net_ret,
            ),
            reverse=True,
        )
        report = {
            "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "version": "v0.3",
            "replay_window": f"{start_date} .. {end_date}",
            "trading_days": len(trading_dates),
            "shadow_summary": shadow_store.summary_counts(),
            "new_shadow_waves": total_new_waves,
            "dedup_confirms": total_dedup,
            "settled_closed_waves": total_closed,
            "rising_events_logged": int(len(combined_rlog)),
            "status_counts": status_counts,
            "n_lifecycle_transitions": len(all_transitions),
            "transitions": all_transitions,
            "leaderboard": [
                {
                    "hypothesis_id": h.hypothesis_id,
                    "status": h.lifecycle_status,
                    "mode": h.observer_mode,
                    "niche": h.niche,
                    "title": h.title,
                    "oos_n": h.bayesian_ledger.oos_n,
                    "oos_win_rate_pos": h.bayesian_ledger.oos_win_rate_pos,
                    "oos_avg_win": h.bayesian_ledger.oos_avg_win,
                    "oos_avg_loss": h.bayesian_ledger.oos_avg_loss,
                    "oos_mean_net_ret": h.bayesian_ledger.oos_mean_net_ret,
                    "decay_mean_net_ret": h.bayesian_ledger.decay_mean_net_ret,
                    "short_term_mean_ret": h.bayesian_ledger.short_term_mean_ret,
                    "regime_stats": h.bayesian_ledger.regime_stats,
                }
                for h in ranked
            ],
        }
        with open(self.data_root / "mvp" / "survival_audit_latest.json", "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        return report
