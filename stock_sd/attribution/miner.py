"""Single-factor forward Lift scan, constrained orthogonal K-line supply-demand Beam Search, and regime affinity."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from stock_sd.attribution.labeling import TrackLabelConfig, deduplicate_waves_fast
from stock_sd.attribution.stats import beta_binomial_posterior
from stock_sd.factors.registry import FactorRegistry

# Explicit K-line price-volume supply/chip vs capital/demand partition
# (Honors hard user constraint: every sparse strategy must contain K-line supply/demand & capital factors.)
KLINE_SUPPLY_FACTORS: frozenset[str] = frozenset(
    {
        "trapped_chip_ratio_60d",
        "dist_high_60d",
        "atr_contraction_10_60",
        "turn_shrink_3_15",
        "ma_struct_20_60",
        "vwap_dev_20d",
        "ret_5d_atr",
        "upper_shadow_pressure",
        "ivol_20d",
        "pos_250d",
    }
)

KLINE_DEMAND_FACTORS: frozenset[str] = frozenset(
    {
        "vol_accel_3_20",
        "vol_ratio_20d",
        "money_flow_persist_5d",
        "up_down_vol_ratio_10d",
        "price_impact_eff_3d",
        "bar_close_pos",
        "rps_20d",
        "stock_vs_ind_5d",
        "turn_level_5d",
        "turn_cv_20d",
        "vol_price_corr_20d",
    }
)

CONTEXT_ANCHOR_FACTORS: frozenset[str] = frozenset(
    {
        "ind_profit_yoy_med",
        "ind_rank_pct_20d",
        "ind_rank_pct_5d",
        "ind_amt_ratio_3_20",
        "profit_yoy_pit",
        "roe_pit",
        "pb_pct_3y",
        "recent_catalyst_30d",
        "circ_mcap_log",
    }
)


@dataclass(frozen=True)
class Predicate:
    """Single interpretable threshold condition on one continuous factor."""

    factor: str
    op: str  # ">=", "<=", "between"
    threshold: float | tuple[float, float]
    corr_cluster: str
    role: str  # "kline_supply" | "kline_demand" | "context_anchor"
    label: str

    def to_dict(self) -> dict[str, Any]:
        if isinstance(self.threshold, tuple):
            th: Any = [round(float(self.threshold[0]), 4), round(float(self.threshold[1]), 4)]
        else:
            th = round(float(self.threshold), 4)
        return {
            "factor": self.factor,
            "op": self.op,
            "threshold": th,
            "corr_cluster": self.corr_cluster,
            "role": self.role,
        }


def factor_role(factor: str) -> str:
    if factor in KLINE_SUPPLY_FACTORS:
        return "kline_supply"
    if factor in KLINE_DEMAND_FACTORS:
        return "kline_demand"
    return "context_anchor"


def is_valid_kline_sd_combination(factors: list[str], registry: FactorRegistry) -> bool:
    """Enforce BOTH cross-cluster orthogonality AND K-line supply + K-line capital/demand presence."""
    if not (2 <= len(factors) <= 4):
        return False
    if not registry.is_orthogonal_combination(factors):
        return False
    has_supply = any(f in KLINE_SUPPLY_FACTORS for f in factors)
    has_demand = any(f in KLINE_DEMAND_FACTORS for f in factors)
    return has_supply and has_demand


def _snap_threshold(val: float) -> float:
    """Round quantile threshold to clean, human-readable precision to prevent decimal overfitting."""
    av = abs(val)
    if av >= 20.0:
        return round(val, 0)
    if av >= 2.0:
        return round(val, 1)
    return round(val, 2)


def scan_single_factor_lift(
    df: pd.DataFrame,
    y_col: str,
    ret_col: str,
    factor_cols: list[str],
    registry: FactorRegistry,
    n_bins: int = 5,
    prior_m: float = 30.0,
) -> list[dict[str, Any]]:
    """Compute full-sample forward quantile Lift & 7-year consistency for each stock/sector factor."""
    y = df[y_col].to_numpy(dtype=np.int8)
    ret = df[ret_col].to_numpy(dtype=np.float64)
    years = df["year"].to_numpy(dtype=np.int32)
    uniq_years = sorted(np.unique(years).tolist())

    base_rate = float(np.mean(y == 1))
    yr_base = {yr: float(np.mean(y[years == yr] == 1)) for yr in uniq_years}

    results: list[dict[str, Any]] = []
    for fac in factor_cols:
        if fac not in df.columns:
            continue
        vals = df[fac].to_numpy(dtype=np.float64)
        valid = np.isfinite(vals)
        if valid.sum() < 1000:
            continue

        spec = registry.specs.get(fac)
        direction = spec.direction if spec else "higher_better"
        cluster = spec.corr_cluster if spec else fac
        layer = spec.layer if spec else "unknown"

        # Handle zero-inflated catalyst specially (stored as decimal: 0.30 = +30%)
        if fac == "recent_catalyst_30d":
            bins_spec = [
                ("无公告 (<=0)", valid & (vals <= 0.0)),
                ("正催化 (0~30%)", valid & (vals > 0.0) & (vals < 0.30)),
                ("强催化 (>=30%)", valid & (vals >= 0.30)),
            ]
        else:
            qs = np.linspace(0.0, 1.0, n_bins + 1)
            edges = np.unique(np.nanquantile(vals[valid], qs))
            if len(edges) < 3:
                continue
            bins_spec = []
            for b_i in range(len(edges) - 1):
                lo, hi = float(edges[b_i]), float(edges[b_i + 1])
                if b_i == len(edges) - 2:
                    m = valid & (vals >= lo) & (vals <= hi)
                else:
                    m = valid & (vals >= lo) & (vals < hi)
                bins_spec.append((f"Q{b_i + 1} [{_snap_threshold(lo)}, {_snap_threshold(hi)}]", m))

        bin_rows: list[dict[str, Any]] = []
        for b_label, m in bins_spec:
            cnt = int(m.sum())
            if cnt == 0:
                continue
            wins = int((y[m] == 1).sum())
            post = beta_binomial_posterior(wins, cnt, base_rate, prior_m=prior_m)
            mean_r = float(np.nanmean(ret[m])) if cnt > 0 else 0.0
            # Yearly consistency of Lift > 1.03
            pos_yr = 0
            for yr in uniq_years:
                my = m & (years == yr)
                if my.sum() >= 30 and yr_base[yr] > 0:
                    yr_rate = float(np.mean(y[my] == 1))
                    if yr_rate / yr_base[yr] > 1.03:
                        pos_yr += 1
            bin_rows.append(
                {
                    "bin": b_label,
                    "n": cnt,
                    "hit_rate": post["raw_rate"],
                    "lift": post["lift"],
                    "mean_net_ret": round(mean_r, 4),
                    "positive_years": pos_yr,
                    "total_years": len(uniq_years),
                }
            )

        if not bin_rows:
            continue
        best_bin = max(bin_rows, key=lambda r: r["lift"])
        worst_bin = min(bin_rows, key=lambda r: r["lift"])
        spread = round(best_bin["lift"] - worst_bin["lift"], 4)

        results.append(
            {
                "factor": fac,
                "layer": layer,
                "role": factor_role(fac),
                "corr_cluster": cluster,
                "direction": direction,
                "best_bin": best_bin["bin"],
                "best_lift": best_bin["lift"],
                "best_hit_rate": best_bin["hit_rate"],
                "best_mean_net_ret": best_bin["mean_net_ret"],
                "best_positive_years": best_bin["positive_years"],
                "total_years": len(uniq_years),
                "worst_lift": worst_bin["lift"],
                "lift_spread": spread,
                "bins": bin_rows,
            }
        )

    results.sort(key=lambda r: (r["best_lift"], r["best_positive_years"]), reverse=True)
    return results


def build_candidate_predicates(
    df: pd.DataFrame,
    factor_cols: list[str],
    registry: FactorRegistry,
) -> tuple[list[Predicate], list[np.ndarray]]:
    """Build clean, physically-aligned candidate predicates and their boolean masks."""
    preds: list[Predicate] = []
    masks: list[np.ndarray] = []

    def _add(fac: str, op: str, th: float | tuple[float, float], mask: np.ndarray) -> None:
        rate = float(mask.mean())
        # Ignore ultra-rare (<1%) or trivial (>75%) single predicates
        if rate < 0.01 or rate > 0.75:
            return
        spec = registry.specs.get(fac)
        cluster = spec.corr_cluster if spec else fac
        role = factor_role(fac)
        if op == "between" and isinstance(th, tuple):
            lbl = f"{th[0]} <= {fac} <= {th[1]}"
        else:
            lbl = f"{fac} {op} {th}"
        preds.append(Predicate(factor=fac, op=op, threshold=th, corr_cluster=cluster, role=role, label=lbl))
        masks.append(mask)

    for fac in factor_cols:
        if fac not in df.columns:
            continue
        vals = df[fac].to_numpy(dtype=np.float64)
        valid = np.isfinite(vals)
        if valid.sum() < 1000:
            continue
        spec = registry.specs.get(fac)
        direction = spec.direction if spec else "higher_better"

        # Domain-specific clean sweet spots for range/catalyst/fundamental factors
        if fac == "vwap_dev_20d":
            for lo, hi in [(-0.02, 0.06), (0.0, 0.08), (0.0, 0.12)]:
                _add(fac, "between", (lo, hi), valid & (vals >= lo) & (vals <= hi))
            continue
        if fac == "turn_level_5d":
            for lo, hi in [(0.8, 3.0), (0.8, 5.0), (1.0, 7.0), (1.5, 10.0)]:
                _add(fac, "between", (lo, hi), valid & (vals >= lo) & (vals <= hi))
            continue
        if fac == "circ_mcap_log":
            for th in [1.5, 1.8, 2.1]:
                _add(fac, ">=", th, valid & (vals >= th))
            continue
        if fac == "ret_5d_atr":
            for lo, hi in [(-0.5, 1.2), (0.0, 1.8), (0.3, 2.5)]:
                _add(fac, "between", (lo, hi), valid & (vals >= lo) & (vals <= hi))
            continue
        if fac == "recent_catalyst_30d":
            for th in [0.15, 0.30, 0.50]:
                _add(fac, ">=", th, valid & (vals >= th))
            continue
        if fac == "profit_yoy_pit":
            for th in [0.15, 0.35, 0.70]:
                _add(fac, ">=", th, valid & (vals >= th))
            continue
        if fac == "roe_pit":
            for th in [0.05, 0.08, 0.12]:
                _add(fac, ">=", th, valid & (vals >= th))
            continue
        if fac == "pb_pct_3y":
            for th in [0.30, 0.45, 0.60]:
                _add(fac, "<=", th, valid & (vals <= th))
            continue

        # Standard monotone quantile-derived clean thresholds
        if direction == "higher_better":
            q_vals = [_snap_threshold(float(np.nanquantile(vals[valid], q))) for q in (0.55, 0.70, 0.82)]
            for th in sorted(set(q_vals)):
                _add(fac, ">=", th, valid & (vals >= th))
        elif direction == "lower_better":
            q_vals = [_snap_threshold(float(np.nanquantile(vals[valid], q))) for q in (0.18, 0.30, 0.45)]
            for th in sorted(set(q_vals)):
                _add(fac, "<=", th, valid & (vals <= th))
        else:
            q_lo = _snap_threshold(float(np.nanquantile(vals[valid], 0.25)))
            q_hi = _snap_threshold(float(np.nanquantile(vals[valid], 0.75)))
            _add(fac, "between", (q_lo, q_hi), valid & (vals >= q_lo) & (vals <= q_hi))

    return preds, masks


def evaluate_rule_mask(
    mask: np.ndarray,
    stock_ids: np.ndarray,
    stock_seq: np.ndarray,
    y: np.ndarray,
    outcome: np.ndarray,
    net_ret: np.ndarray,
    hold_days: np.ndarray,
    years: np.ndarray,
    uniq_years: list[int],
    base_rate: float,
    yr_base: dict[int, float],
    cooldown: int,
    prior_m: float = 30.0,
) -> dict[str, Any]:
    """Evaluate a boolean trigger mask using per-stock wave deduplication & Beta-Binomial shrinkage."""
    raw_idx = np.flatnonzero(mask)
    if len(raw_idx) == 0:
        return {"n_raw": 0, "n_waves": 0}

    wave_idx = deduplicate_waves_fast(raw_idx, stock_ids, stock_seq, cooldown)
    n_waves = len(wave_idx)
    if n_waves == 0:
        return {"n_raw": int(len(raw_idx)), "n_waves": 0}

    y_w = y[wave_idx]
    out_w = outcome[wave_idx]
    r_w = net_ret[wave_idx]
    hd_w = hold_days[wave_idx]
    yr_w = years[wave_idx]

    k_wins = int((y_w == 1).sum())
    post = beta_binomial_posterior(k_wins, n_waves, base_rate, prior_m=prior_m, lower_q=0.05)

    mean_ret = float(np.nanmean(r_w))
    med_ret = float(np.nanmedian(r_w))
    sl_rate = float(np.mean(out_w == 0))
    tp_rate = float(np.mean(out_w == 1))
    exp_rate = float(np.mean(out_w == 2))
    avg_hold = float(np.mean(hd_w[hd_w > 0])) if np.any(hd_w > 0) else 0.0

    yearly: dict[str, dict[str, Any]] = {}
    pos_lift_years = 0
    max_yr_share = 0.0
    for yr in uniq_years:
        my = yr_w == yr
        ny = int(my.sum())
        max_yr_share = max(max_yr_share, ny / n_waves)
        if ny > 0:
            ky = int((y_w[my] == 1).sum())
            rate_y = ky / ny
            yb = yr_base.get(yr, base_rate)
            lift_y = (rate_y / yb) if yb > 0 else 0.0
            if ny >= 10 and lift_y >= 1.05:
                pos_lift_years += 1
            yearly[str(yr)] = {
                "n": ny,
                "k": ky,
                "hit_rate": round(rate_y, 4),
                "yr_base_rate": round(yb, 4),
                "lift_vs_yr": round(lift_y, 4),
                "mean_net_ret": round(float(np.nanmean(r_w[my])), 4),
            }
        else:
            yearly[str(yr)] = {"n": 0, "k": 0, "hit_rate": 0.0, "yr_base_rate": round(yr_base.get(yr, 0.0), 4), "lift_vs_yr": 0.0, "mean_net_ret": 0.0}

    return {
        "n_raw": int(len(raw_idx)),
        "n_waves": n_waves,
        "k_wins": k_wins,
        "raw_rate": post["raw_rate"],
        "posterior_mean": post["posterior_mean"],
        "posterior_lower": post["posterior_lower"],
        "lift": post["lift"],
        "lower_lift": post["lower_lift"],
        "mean_net_ret": round(mean_ret, 4),
        "median_net_ret": round(med_ret, 4),
        "tp_rate": round(tp_rate, 4),
        "sl_rate": round(sl_rate, 4),
        "time_exp_rate": round(exp_rate, 4),
        "avg_hold_days": round(avg_hold, 1),
        "pos_lift_years": pos_lift_years,
        "total_years": len(uniq_years),
        "max_yr_share": round(max_yr_share, 4),
        "yearly": yearly,
        "_wave_idx": wave_idx,
    }


def run_constrained_beam_search(
    df: pd.DataFrame,
    track_cfg: TrackLabelConfig,
    factor_cols: list[str],
    registry: FactorRegistry,
    beam_width: int = 24,
    max_depth: int = 4,
    min_waves: int = 180,
    max_raw_rate: float = 0.08,
    max_output_rules: int = 8,
    prior_m: float = 30.0,
    min_mean_net_ret: float = 0.008,
    min_pos_lift_years: int = 5,
    max_factor_reuse: int = 3,
) -> list[dict[str, Any]]:
    """Constrained Beam Search enforcing cross-cluster orthogonality and K-line supply + capital presence."""
    y_col = f"y_{track_cfg.track}"
    out_col = f"outcome_{track_cfg.track}"
    ret_col = f"net_ret_{track_cfg.track}"
    hd_col = f"hold_days_{track_cfg.track}"

    stock_ids = df["stock_id"].to_numpy(dtype=np.int32)
    stock_seq = df["stock_seq"].to_numpy(dtype=np.int32)
    y = df[y_col].to_numpy(dtype=np.int8)
    outcome = df[out_col].to_numpy(dtype=np.int8)
    net_ret = df[ret_col].to_numpy(dtype=np.float64)
    hold_days = df[hd_col].to_numpy(dtype=np.int16)
    years = df["year"].to_numpy(dtype=np.int32)
    uniq_years = sorted(np.unique(years).tolist())

    # Anti-fish-tail guard mask applied uniformly to every rule
    r5 = df["ret_5d_atr"].to_numpy(dtype=np.float64)
    t5 = df["turn_level_5d"].to_numpy(dtype=np.float64)
    anti_tail_mask = (
        (np.isnan(r5) | (r5 <= track_cfg.max_ret_5d_atr))
        & (np.isnan(t5) | (t5 <= track_cfg.max_turn_level_5d))
    )

    n_total = len(df)
    base_rate = float(np.mean(y[anti_tail_mask] == 1))
    yr_base = {
        yr: float(np.mean(y[anti_tail_mask & (years == yr)] == 1))
        for yr in uniq_years
        if np.any(anti_tail_mask & (years == yr))
    }

    preds, pred_masks = build_candidate_predicates(df, factor_cols, registry)
    if not preds:
        return []

    def _score(stats: dict[str, Any]) -> float:
        if stats["n_waves"] < min_waves:
            return -1e9
        lower_lift = stats["lower_lift"]
        ret_bonus = float(np.clip(stats["mean_net_ret"] * 4.5, -0.5, 1.5))
        yr_factor = 0.5 + 0.5 * (stats["pos_lift_years"] / max(1, stats["total_years"]))
        # Mild penalty if one single calendar year dominates > 38% of waves
        conc_penalty = 0.85 if stats["max_yr_share"] > 0.38 else 1.0
        return lower_lift * (1.0 + ret_bonus) * yr_factor * conc_penalty

    # Depth 1 seeds
    beam: list[tuple[tuple[int, ...], np.ndarray, dict[str, Any], float]] = []
    for p_idx, pm in enumerate(pred_masks):
        m = anti_tail_mask & pm
        st = evaluate_rule_mask(
            m, stock_ids, stock_seq, y, outcome, net_ret, hold_days, years, uniq_years, base_rate, yr_base, track_cfg.cooldown_days, prior_m
        )
        if st["n_waves"] < min_waves:
            continue
        sc = _score(st)
        beam.append(((p_idx,), m, st, sc))

    # Keep diverse depth-1 seeds: top K-line supply, top K-line demand, and top context anchors
    beam.sort(key=lambda x: x[3], reverse=True)
    seeded: list[tuple[tuple[int, ...], np.ndarray, dict[str, Any], float]] = []
    for role_name, quota in [("kline_supply", 8), ("kline_demand", 8), ("context_anchor", 6)]:
        added_clusters: set[str] = set()
        for item in beam:
            pr = preds[item[0][0]]
            if pr.role != role_name:
                continue
            if pr.corr_cluster in added_clusters and len(added_clusters) >= 4:
                continue
            seeded.append(item)
            added_clusters.add(pr.corr_cluster)
            if len([s for s in seeded if preds[s[0][0]].role == role_name]) >= quota:
                break
    beam = seeded

    # Pre-rank top single predicates per role for fast orthogonal expansion
    pred_rank_order = sorted(
        range(len(preds)),
        key=lambda i: next((b[3] for b in beam if b[0] == (i,)), -1.0),
        reverse=True,
    )
    # Also include all predicates that had decent individual stats even if outside top seeded beam
    expand_pool = list(range(len(preds)))
    expand_pool.sort(key=lambda i: pred_rank_order.index(i))
    expand_pool = expand_pool[: min(45, len(expand_pool))]

    valid_candidates: list[tuple[tuple[int, ...], np.ndarray, dict[str, Any], float]] = []
    seen_tuples: set[tuple[int, ...]] = set()

    for depth in range(2, max_depth + 1):
        next_level: list[tuple[tuple[int, ...], np.ndarray, dict[str, Any], float]] = []
        for idx_tuple, cur_mask, cur_st, _cur_sc in beam:
            used_factors = {preds[i].factor for i in idx_tuple}
            used_clusters = {preds[i].corr_cluster for i in idx_tuple}

            for p_idx in expand_pool:
                pr = preds[p_idx]
                if pr.factor in used_factors or pr.corr_cluster in used_clusters:
                    continue
                new_tuple = tuple(sorted(idx_tuple + (p_idx,)))
                if new_tuple in seen_tuples:
                    continue
                seen_tuples.add(new_tuple)

                # If at final depth, prune immediately unless K-line supply + demand constraint will hold
                new_factors = [preds[i].factor for i in new_tuple]
                if depth == max_depth and not is_valid_kline_sd_combination(new_factors, registry):
                    continue
                # At depth 3 (when max_depth=4), require at least 1 K-line factor so depth 4 can complete pair
                if depth == max_depth - 1:
                    if not any(f in KLINE_SUPPLY_FACTORS or f in KLINE_DEMAND_FACTORS for f in new_factors):
                        continue

                new_mask = cur_mask & pred_masks[p_idx]
                raw_cnt = int(new_mask.sum())
                if raw_cnt < min_waves:
                    continue

                st = evaluate_rule_mask(
                    new_mask,
                    stock_ids,
                    stock_seq,
                    y,
                    outcome,
                    net_ret,
                    hold_days,
                    years,
                    uniq_years,
                    base_rate,
                    yr_base,
                    track_cfg.cooldown_days,
                    prior_m,
                )
                if st["n_waves"] < min_waves:
                    continue

                # Require genuine marginal lift improvement over parent to prevent useless bloat
                if st["lower_lift"] < cur_st["lower_lift"] + 0.02 and st["mean_net_ret"] < cur_st["mean_net_ret"] + 0.005:
                    continue

                sc = _score(st)
                item = (new_tuple, new_mask, st, sc)
                next_level.append(item)

                # Check full validity for final candidate pool
                if (
                    is_valid_kline_sd_combination(new_factors, registry)
                    and (raw_cnt / n_total) <= max_raw_rate
                    and st["lower_lift"] >= 1.08
                    and st["mean_net_ret"] >= min_mean_net_ret
                    and st["pos_lift_years"] >= min(min_pos_lift_years, len(uniq_years))
                ):
                    valid_candidates.append(item)

        if not next_level:
            break
        # Keep top diverse nodes for next beam expansion (prevent any single factor from monopolizing the beam)
        next_level.sort(key=lambda x: x[3], reverse=True)
        pruned_beam: list[tuple[tuple[int, ...], np.ndarray, dict[str, Any], float]] = []
        sig_cnt: dict[tuple[str, ...], int] = {}
        fac_beam_cnt: dict[str, int] = {}
        max_fac_in_beam = max(5, beam_width // 3)
        for item in next_level:
            sig = tuple(sorted(preds[i].corr_cluster for i in item[0]))
            item_facs = [preds[i].factor for i in item[0]]
            if sig_cnt.get(sig, 0) >= 2:
                continue
            if any(fac_beam_cnt.get(f, 0) >= max_fac_in_beam for f in item_facs):
                continue
            pruned_beam.append(item)
            sig_cnt[sig] = sig_cnt.get(sig, 0) + 1
            for f in item_facs:
                fac_beam_cnt[f] = fac_beam_cnt.get(f, 0) + 1
            if len(pruned_beam) >= beam_width:
                break
        beam = pruned_beam

    # Diversity-aware selection of final draft candidate rules
    valid_candidates.sort(key=lambda x: x[3], reverse=True)
    selected: list[dict[str, Any]] = []
    selected_masks: list[np.ndarray] = []
    selected_sigs: set[tuple[str, ...]] = set()
    selected_fac_cnt: dict[str, int] = {}

    for idx_tuple, mask, st, sc in valid_candidates:
        sig = tuple(sorted(preds[i].corr_cluster for i in idx_tuple))
        item_facs = [preds[i].factor for i in idx_tuple]
        if sig in selected_sigs:
            continue
        if any(selected_fac_cnt.get(f, 0) >= max_factor_reuse for f in item_facs):
            continue

        # Jaccard overlap check against already selected rules
        redundant = False
        for prev_m in selected_masks:
            inter = int((mask & prev_m).sum())
            union = int((mask | prev_m).sum())
            if union > 0 and (inter / union) > 0.40:
                redundant = True
                break
        if redundant:
            continue

        rule_preds = [preds[i] for i in idx_tuple]
        selected_sigs.add(sig)
        selected_masks.append(mask)
        for f in item_facs:
            selected_fac_cnt[f] = selected_fac_cnt.get(f, 0) + 1
        selected.append(
            {
                "track": track_cfg.track,
                "conditions": [p.to_dict() for p in rule_preds],
                "condition_labels": [p.label for p in rule_preds],
                "kline_supply_factors": [p.factor for p in rule_preds if p.role == "kline_supply"],
                "kline_demand_factors": [p.factor for p in rule_preds if p.role == "kline_demand"],
                "context_anchor_factors": [p.factor for p in rule_preds if p.role == "context_anchor"],
                "anti_tail_guard": {
                    "max_ret_5d_atr": track_cfg.max_ret_5d_atr,
                    "max_turn_level_5d": track_cfg.max_turn_level_5d,
                },
                "beam_score": round(float(sc), 4),
                "stats": {k: v for k, v in st.items() if k != "_wave_idx"},
                "_wave_idx": st["_wave_idx"],
            }
        )
        if len(selected) >= max_output_rules:
            break

    return selected


def compute_regime_affinity_profile(
    df: pd.DataFrame,
    wave_idx: np.ndarray,
    track_cfg: TrackLabelConfig,
    prior_m: float = 20.0,
) -> dict[str, Any]:
    """Compute Layer 1 (China/US Macro) + Layer 2 (Market Regime) + Board conditional performance profile."""
    y_col = f"y_{track_cfg.track}"
    ret_col = f"net_ret_{track_cfg.track}"
    y_all = df[y_col].to_numpy(dtype=np.int8)
    y_w = y_all[wave_idx]
    r_w = df[ret_col].to_numpy(dtype=np.float64)[wave_idx]

    def _slice_stats(all_slice_mask: np.ndarray, wave_slice_mask: np.ndarray) -> dict[str, Any]:
        nw = int(wave_slice_mask.sum())
        base_s = float(np.mean(y_all[all_slice_mask] == 1)) if np.any(all_slice_mask) else 0.0
        if nw == 0:
            return {"n_waves": 0, "hit_rate": 0.0, "slice_base_rate": round(base_s, 4), "lift_vs_slice": 0.0, "mean_net_ret": 0.0}
        kw = int((y_w[wave_slice_mask] == 1).sum())
        post = beta_binomial_posterior(kw, nw, max(base_s, 1e-4), prior_m=prior_m)
        return {
            "n_waves": nw,
            "k_wins": kw,
            "hit_rate": post["raw_rate"],
            "posterior_mean": post["posterior_mean"],
            "posterior_lower": post["posterior_lower"],
            "slice_base_rate": round(base_s, 4),
            "lift_vs_slice": post["lift"],
            "mean_net_ret": round(float(np.nanmean(r_w[wave_slice_mask])), 4),
        }

    profile: dict[str, Any] = {}

    # 1. Board split: MAIN vs CHINEXT/STAR
    boards_all = df["board"].astype(str).to_numpy()
    boards_w = boards_all[wave_idx]
    profile["board"] = {
        "MAIN": _slice_stats(boards_all == "MAIN", boards_w == "MAIN"),
        "CHINEXT_STAR": _slice_stats(np.isin(boards_all, ["CHINEXT", "STAR"]), np.isin(boards_w, ["CHINEXT", "STAR"])),
    }

    # 2. Layer 2 Market Regime State
    if "regime_state" in df.columns:
        reg_all = df["regime_state"].astype(str).to_numpy()
        reg_w = reg_all[wave_idx]
        profile["market_regime_state"] = {
            st: _slice_stats(reg_all == st, reg_w == st) for st in ["OFFENSIVE", "ROTATION", "DEFENSIVE"]
        }

    # 3. Layer 2 Market Volume Level
    if "mkt_vol_ratio_60" in df.columns:
        mv_all = df["mkt_vol_ratio_60"].to_numpy(dtype=np.float64)
        mv_w = mv_all[wave_idx]
        profile["market_turnover_level"] = {
            "EXPANDING (>=1.05)": _slice_stats(mv_all >= 1.05, mv_w >= 1.05),
            "NEUTRAL (0.90~1.05)": _slice_stats((mv_all >= 0.90) & (mv_all < 1.05), (mv_w >= 0.90) & (mv_w < 1.05)),
            "SHRINKING (<0.90)": _slice_stats(mv_all < 0.90, mv_w < 0.90),
        }

    # 4. Layer 2 Size Style Spread (CSI1000 - HS300)
    if "size_style_spread_20d" in df.columns:
        sz_all = df["size_style_spread_20d"].to_numpy(dtype=np.float64)
        sz_w = sz_all[wave_idx]
        profile["size_style"] = {
            "SMALL_CAP_FAVORED (>0.01)": _slice_stats(sz_all > 0.01, sz_w > 0.01),
            "BALANCED": _slice_stats((sz_all >= -0.01) & (sz_all <= 0.01), (sz_w >= -0.01) & (sz_w <= 0.01)),
            "LARGE_CAP_FAVORED (<-0.01)": _slice_stats(sz_all < -0.01, sz_w < -0.01),
        }

    # 5. Layer 1 Domestic Liquidity Inflection (M1-M2 3m change)
    if "m1_m2_chg_3m" in df.columns:
        liq_all = df["m1_m2_chg_3m"].to_numpy(dtype=np.float64)
        liq_w = liq_all[wave_idx]
        profile["cn_liquidity_delta"] = {
            "IMPROVING (>0)": _slice_stats(liq_all > 0.0, liq_w > 0.0),
            "TIGHTENING (<=0)": _slice_stats(liq_all <= 0.0, liq_w <= 0.0),
        }

    # 6. Layer 1 External FX / US Rate Pressure (USD/CNY 20d change)
    if "usd_cny_chg_20d" in df.columns:
        fx_all = df["usd_cny_chg_20d"].to_numpy(dtype=np.float64)
        fx_w = fx_all[wave_idx]
        profile["external_fx_backdrop"] = {
            "RMB_APPRECIATING (<0)": _slice_stats(fx_all < 0.0, fx_w < 0.0),
            "RMB_DEPRECIATING (>=0)": _slice_stats(fx_all >= 0.0, fx_w >= 0.0),
        }

    return profile
