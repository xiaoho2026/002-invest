"""ExpectancyRankerOp (MVP v0.4): Bedrock v1.0 Cross-Sectional Expectancy Ranker + 4-7 Strategy-Dispersed Quota Selector."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from stock_sd.mvp.bayesian_op import SurvivalConfig, compute_current_regime_confidence
from stock_sd.mvp.objects import StrategyHypothesis, normalize_lifecycle_status

# Locked Bedrock Factor Library v1.0 (10 orthogonal long-term stable factors verified 2016-2022, max |rho| = 0.59)
# (factor_col, preferred_direction, base_weight, short_label)
DEFAULT_EXPECTANCY_FACTORS: tuple[tuple[str, str, float, str], ...] = (
    ("turn_level_5d", "LOW", 0.20, "低分歧换手"),
    ("ivol_20d", "LOW", 0.16, "低特质波动"),
    ("atr_contraction_10_60", "LOW", 0.13, "波动收敛"),
    ("ma_struct_20_60", "LOW", 0.11, "中期低位"),
    ("stock_vs_ind_5d", "LOW", 0.10, "板块未透支"),
    ("pos_250d", "LOW", 0.08, "长期低位"),
    ("ind_profit_yoy_med", "HIGH", 0.08, "行业景气"),
    ("ind_amt_ratio_3_20", "HIGH", 0.06, "行业增量资金"),
    ("price_impact_eff_3d", "HIGH", 0.05, "轻阻力推升"),
    ("turn_cv_20d", "LOW", 0.03, "换手平稳"),
)


@dataclass(frozen=True)
class RankerConfig:
    """Weights, regime floors, and 4-7 strategy dispersion quotas for ExpectancyRankerOp."""

    tier_a_base: float = 70.0
    tier_b_base: float = 55.0
    strategy_weight: float = 0.30
    stock_ev_weight: float = 0.70
    resonance_step_bonus: float = 2.0  # Mild cap prevents correlated strategies from distorting #1 rank
    resonance_max_bonus: float = 4.0
    min_ready_score_normal: float = 48.0
    min_ready_score_defensive: float = 52.0  # Decoupled: still recommend 4-7 benchmarks even in defensive regimes!

    # Rule 2 & 3: Strategy-dispersed ReadyBuyPool (4-7 picks; Tier A gets Primary + Backup)
    ready_target_min: int = 4
    ready_target_max: int = 7
    tier_a_default_cap: int = 2  # Primary + Backup
    tier_b_default_cap: int = 1  # Primary (2nd backup only if pool < 4 and <= 2x mean holds)
    watch_tier_a_cap: int = 6
    watch_tier_b_cap: int = 4


class ExpectancyRankerOp:
    """Computes strictly cross-sectional (zero-leakage) Bedrock v1.0 scores & strategy-dispersed 4-7 ReadyBuy selection."""

    def __init__(
        self,
        cfg: RankerConfig | None = None,
        dormant_factors: set[str] | None = None,
    ) -> None:
        self.cfg = cfg or RankerConfig()
        self.dormant_factors = set(dormant_factors or set())
        self.active_specs = self._resolve_active_specs()

    def _resolve_active_specs(self) -> list[tuple[str, str, float, str]]:
        kept = [spec for spec in DEFAULT_EXPECTANCY_FACTORS if spec[0] not in self.dormant_factors]
        if not kept:
            kept = list(DEFAULT_EXPECTANCY_FACTORS)
        total_w = sum(s[2] for s in kept)
        return [(f, d, w / total_w, lbl) for f, d, w, lbl in kept]

    def evaluate_strategy_gate(
        self,
        hyp: StrategyHypothesis,
        cur_regime: str,
        surv_cfg: SurvivalConfig,
    ) -> tuple[bool, float, dict[str, Any]]:
        """Check whether a strategy is eligible (TIER_A/B & not Regime-Muted) and compute its 0..100 Strategy Score."""
        st = normalize_lifecycle_status(hyp.lifecycle_status)
        if st not in ("TIER_A", "TIER_B"):
            return False, 0.0, {"regime_muted": True, "reason": f"tier={st}"}

        rc = compute_current_regime_confidence(hyp, cur_regime, surv_cfg)
        if rc.get("regime_muted", False):
            return False, 0.0, rc

        led = hyp.bayesian_ledger
        base = self.cfg.tier_a_base if st == "TIER_A" else self.cfg.tier_b_base
        ev_boost = float(np.clip(led.oos_mean_net_ret * 900.0, -10.0, 22.0))
        reg_boost = float(np.clip(float(rc.get("regime_ev_shrunk", 0.0)) * 600.0, -10.0, 14.0))
        strat_score = float(np.clip(base + ev_boost + reg_boost, 20.0, 100.0))
        rc["tier"] = st
        rc["strat_score"] = round(strat_score, 2)
        return True, round(strat_score, 2), rc

    def compute_cross_sectional_scores(
        self,
        pool_df: pd.DataFrame,
    ) -> dict[str, tuple[float, dict[str, float]]]:
        """Compute 0..100 cross-sectional Bedrock stock expectancy score strictly within today's `pool_df`."""
        if pool_df.empty or "code" not in pool_df.columns:
            return {}

        n = len(pool_df)
        codes = pool_df["code"].astype(str).to_numpy()
        comp_score = np.zeros(n, dtype=np.float64)
        comp_weight = np.zeros(n, dtype=np.float64)
        per_factor_pcts: dict[str, np.ndarray] = {}

        for fcol, direction, weight, _lbl in self.active_specs:
            if fcol not in pool_df.columns:
                continue
            s = pd.to_numeric(pool_df[fcol], errors="coerce")
            valid = s.notna().to_numpy(dtype=bool)
            if not np.any(valid):
                continue
            if n == 1:
                pct = np.where(valid, 50.0, np.nan)
            else:
                pct = (s.rank(pct=True, method="average").to_numpy(dtype=np.float64)) * 100.0
                if direction == "LOW":
                    pct = 100.0 - pct
            per_factor_pcts[fcol] = pct
            comp_score = np.where(valid, comp_score + pct * weight, comp_score)
            comp_weight = np.where(valid, comp_weight + weight, comp_weight)

        final_stock_scores = np.where(comp_weight > 1e-6, comp_score / np.maximum(comp_weight, 1e-6), 50.0)

        out: dict[str, tuple[float, dict[str, float]]] = {}
        for i, code in enumerate(codes):
            bd: dict[str, float] = {}
            for fcol, _dir, _w, _lbl in self.active_specs:
                arr = per_factor_pcts.get(fcol)
                if arr is not None and np.isfinite(arr[i]):
                    bd[fcol] = round(float(arr[i]), 1)
            out[code] = (round(float(final_stock_scores[i]), 2), bd)
        return out

    def combine_scores(
        self,
        strat_score: float,
        stock_ev_score: float,
        resonance_count: int,
        primary_tier: str,
        factor_breakdown: dict[str, float],
        oos_ev: float,
        regime_ev: float,
    ) -> tuple[float, dict[str, Any]]:
        """Blend strategy EV score + Bedrock stock expectancy score + mild orthogonal resonance bonus."""
        res_bonus = min(self.cfg.resonance_max_bonus, self.cfg.resonance_step_bonus * max(0, resonance_count - 1))
        total = self.cfg.strategy_weight * strat_score + self.cfg.stock_ev_weight * stock_ev_score + res_bonus
        total = float(np.clip(total, 0.0, 100.0))
        breakdown = {
            "primary_tier": primary_tier,
            "strat_score": round(float(strat_score), 1),
            "stock_ev_score": round(float(stock_ev_score), 1),
            "resonance_bonus": round(float(res_bonus), 1),
            "oos_ev_pct": round(float(oos_ev) * 100.0, 2),
            "regime_ev_pct": round(float(regime_ev) * 100.0, 2),
            "factors_pct": dict(factor_breakdown),
        }
        return round(total, 2), breakdown

    def select_dispersed_ready_buy(
        self,
        candidates: list[dict[str, Any]],
        target_min: int | None = None,
        target_max: int | None = None,
    ) -> list[dict[str, Any]]:
        """Two-round quota dispersion selector for Pool 2 ReadyBuyPool (target 4-7 picks):
          - Round 1: Each distinct strategy gets 1 PRIMARY pick (ordered by Tier A -> Tier B -> top score).
          - Round 2: Each Tier A strategy gets 1 BACKUP pick (up to target_max, respecting <= 2x mean of other strategies).
          - Round 3 (fallback if < target_min): Allow Tier B backup (or Tier A 3rd only if <= 2x mean still holds).
        Each candidate dict must have keys: 'code', 'final_score', 'primary_hyp' (with hypothesis_id & lifecycle_status).
        """
        t_min = target_min if target_min is not None else self.cfg.ready_target_min
        t_max = target_max if target_max is not None else self.cfg.ready_target_max
        if not candidates or t_max <= 0:
            return []

        # Group candidates by primary strategy ID, sorted descending by final_score within each strategy
        by_strat: dict[str, list[dict[str, Any]]] = {}
        strat_tier: dict[str, str] = {}
        for c in sorted(candidates, key=lambda x: x["final_score"], reverse=True):
            hyp = c["primary_hyp"]
            hid = hyp.hypothesis_id
            by_strat.setdefault(hid, []).append(c)
            strat_tier[hid] = normalize_lifecycle_status(hyp.lifecycle_status)

        # Single-strategy fallback (e.g. bedrock_direct or only 1 active strategy today)
        if len(by_strat) == 1:
            only_hid = next(iter(by_strat))
            chosen: list[dict[str, Any]] = []
            cap = t_max if only_hid == "BEDROCK_DIRECT" else min(t_max, max(3, self.cfg.tier_a_default_cap + 1))
            for idx, item in enumerate(by_strat[only_hid][:cap]):
                item_copy = dict(item)
                item_copy["pick_role"] = "PRIMARY" if idx == 0 else "BACKUP"
                chosen.append(item_copy)
            return chosen

        # Sort strategies: TIER_A first, then by highest candidate final_score
        ordered_strats = sorted(
            by_strat.keys(),
            key=lambda hid: (1 if strat_tier[hid] == "TIER_A" else 0, by_strat[hid][0]["final_score"]),
            reverse=True,
        )

        selected: list[dict[str, Any]] = []
        used_codes: set[str] = set()
        picked_counts: dict[str, int] = {hid: 0 for hid in ordered_strats}

        def _within_2x_rule(hid: str) -> bool:
            other_counts = [cnt for k, cnt in picked_counts.items() if k != hid and cnt > 0]
            if not other_counts:
                return True
            other_mean = sum(other_counts) / len(other_counts)
            return (picked_counts[hid] + 1) <= max(2.0, 2.0 * other_mean + 1e-9)

        def _pop_next(hid: str, role: str) -> bool:
            for cand in by_strat[hid]:
                if cand["code"] not in used_codes:
                    c_copy = dict(cand)
                    c_copy["pick_role"] = role
                    selected.append(c_copy)
                    used_codes.add(cand["code"])
                    picked_counts[hid] += 1
                    return True
            return False

        # Round 1: 1 PRIMARY pick per strategy (guarantees dispersion!)
        for hid in ordered_strats:
            if len(selected) >= t_max:
                break
            _pop_next(hid, "PRIMARY")

        # Round 2: 1 BACKUP pick per TIER_A strategy (subject to cap & <= 2x mean rule)
        for hid in ordered_strats:
            if len(selected) >= t_max:
                break
            if strat_tier[hid] == "TIER_A" and picked_counts[hid] < self.cfg.tier_a_default_cap and _within_2x_rule(hid):
                _pop_next(hid, "BACKUP")

        # Round 3: If still below target_min (4), allow TIER_B backup (up to 2) or TIER_A extra if <= 2x mean holds
        if len(selected) < t_min:
            for hid in ordered_strats:
                if len(selected) >= t_min:
                    break
                if picked_counts[hid] < 2 and _within_2x_rule(hid):
                    _pop_next(hid, "BACKUP")

        # Keep final display sorted by final_score descending (while preserving pick_role tag)
        selected.sort(key=lambda x: (x["pick_role"] == "PRIMARY", x["final_score"]), reverse=True)
        return selected[:t_max]
