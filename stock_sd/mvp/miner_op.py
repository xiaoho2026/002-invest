"""HypothesisMinerOp: Rolling & niche-aware sparse K-line supply-demand hypothesis factory (Module 3)."""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from stock_sd.attribution.labeling import TrackLabelConfig
from stock_sd.attribution.miner import (
    KLINE_DEMAND_FACTORS,
    KLINE_SUPPLY_FACTORS,
    compute_regime_affinity_profile,
    run_constrained_beam_search,
)
from stock_sd.attribution.strong_stock_op import _synthesize_rule_title
from stock_sd.data.config import DataConfig
from stock_sd.factors.lifecycle import FactorHealthStore
from stock_sd.factors.registry import FactorRegistry
from stock_sd.mvp.objects import (
    BayesianLedger,
    ObserverModeConfig,
    PredicateSpec,
    StrategyHypothesis,
)
from stock_sd.mvp.observer import (
    DEFAULT_EARLY_5D_CONFIG,
    DEFAULT_PULLBACK_UP_CONFIG,
    DEFAULT_TREND_10D_CONFIG,
    RiseObserverOp,
)
from stock_sd.mvp.repository import HypothesisRepository

logger = logging.getLogger(__name__)


NICHE_PREDICATES: dict[str, list[PredicateSpec]] = {
    "ALL": [],
    "STRONG_INDUSTRY": [
        PredicateSpec(
            factor="ind_amt_ratio_3_20",
            op=">=",
            threshold=1.10,
            corr_cluster="ind_capital_inflow",
            role="context_anchor",
        )
    ],
    "SMALL_MID_ELASTIC": [
        PredicateSpec(
            factor="circ_mcap_log",
            op="<=",
            threshold=2.15,
            corr_cluster="size_weight",
            role="context_anchor",
        )
    ],
    "LOW_VALUATION": [
        PredicateSpec(
            factor="pb_pct_3y",
            op="<=",
            threshold=0.50,
            corr_cluster="stock_valuation",
            role="context_anchor",
        )
    ],
}


@dataclass
class HypothesisMinerConfig:
    """Configuration for rolling HypothesisMinerOp (produces TIER_C hypotheses strictly from CORE_BEDROCK factors)."""

    modes: list[ObserverModeConfig] = field(
        default_factory=lambda: [DEFAULT_PULLBACK_UP_CONFIG, DEFAULT_TREND_10D_CONFIG]
    )
    niches: list[str] = field(
        default_factory=lambda: ["ALL", "STRONG_INDUSTRY", "LOW_VALUATION"]
    )
    beam_width: int = 20
    max_depth: int = 3  # 2-3 orthogonal conditions on top of niche => total 2-4 conditions
    max_rules_per_niche: int = 3
    prior_m: float = 30.0
    max_raw_trigger_rate: float = 0.30
    min_waves_all_per_year: int = 18
    min_waves_niche_per_year: int = 10
    bedrock_only: bool = True


def _make_hypothesis_id(mode_id: str, niche: str, sig: str) -> str:
    tag = {"pullback_up": "P20", "trend_10d": "T10", "early_5d": "E05"}.get(mode_id, mode_id[:3].upper())
    n_tag = {
        "ALL": "ALL",
        "STRONG_INDUSTRY": "IND",
        "SMALL_MID_ELASTIC": "SMC",
        "LOW_VALUATION": "VAL",
    }.get(niche, niche[:3].upper())
    short_hash = hashlib.sha1(sig.encode("utf-8")).hexdigest()[:6].upper()
    return f"HYP_{tag}_{n_tag}_{short_hash}"


class HypothesisMinerOp:
    """Module 3 Refactored: Rolling niche-aware candidate hypothesis generator over RiseObserverOp events."""

    def __init__(
        self,
        data_cfg: DataConfig,
        miner_cfg: HypothesisMinerConfig | None = None,
        registry: FactorRegistry | None = None,
    ) -> None:
        self.data_cfg = data_cfg
        self.miner_cfg = miner_cfg or HypothesisMinerConfig()
        self.registry = registry or FactorRegistry.from_yaml()
        self.observer = RiseObserverOp(data_cfg)
        self.data_root = data_cfg.storage.data_root

    def mine_window(
        self,
        start_date: str,
        as_of_date: str,
        repository: HypothesisRepository | None = None,
        factor_health_store: FactorHealthStore | None = None,
    ) -> dict[str, Any]:
        """Mine TIER_C sparse K-line supply-demand hypotheses strictly using data in [start_date .. as_of_date]."""
        if start_date >= as_of_date:
            raise ValueError(f"start_date ({start_date}) must be < as_of_date ({as_of_date})")

        dormant_factors: set[str] = set()
        if factor_health_store is not None:
            dormant_factors = factor_health_store.dormant_or_deprecated_factors()
            if dormant_factors:
                logger.info("FactorHealthStore active filter: skipping %d DORMANT/DEPRECATED factors", len(dormant_factors))

        all_mined: list[StrategyHypothesis] = []
        mode_audits: dict[str, Any] = {}

        for mode_cfg in self.miner_cfg.modes:
            logger.info(
                "[%s] Scanning historical RisingEvents strictly in [%s .. %s]...",
                mode_cfg.mode_id,
                start_date,
                as_of_date,
            )
            rising_df, obs_audit = self.observer.scan_historical_with_outcomes(
                start_date=start_date,
                end_date=as_of_date,
                mode_cfg=mode_cfg,
            )
            if rising_df.empty:
                mode_audits[mode_cfg.mode_id] = {"observer_audit": obs_audit, "mined_count": 0}
                continue

            uniq_years = sorted(rising_df["year"].unique().tolist())
            n_years = max(1, len(uniq_years))
            stock_factors = [
                name
                for name, spec in self.registry.specs.items()
                if spec.table == "stock_factors"
                and name in rising_df.columns
                and ((not self.miner_cfg.bedrock_only) or spec.tier == "CORE_BEDROCK")
            ]

            t_cfg = TrackLabelConfig(
                track=mode_cfg.track,
                horizon_days=mode_cfg.horizon_days,
                target_gain=mode_cfg.target_gain,
                stop_loss=mode_cfg.stop_loss,
                cooldown_days=mode_cfg.cooldown_days,
                round_trip_cost=mode_cfg.round_trip_cost,
                max_ret_5d_atr=mode_cfg.ret_5d_atr_max,
                max_turn_level_5d=mode_cfg.turn_5d_max,
            )

            mode_hypotheses: list[StrategyHypothesis] = []
            niche_counts: dict[str, int] = {}

            for niche in self.miner_cfg.niches:
                niche_preds = NICHE_PREDICATES.get(niche, [])
                niche_mask = np.ones(len(rising_df), dtype=bool)
                for npred in niche_preds:
                    niche_mask &= npred.evaluate(rising_df)

                niche_df = rising_df.loc[niche_mask].reset_index(drop=True)
                min_w = max(
                    35,
                    (self.miner_cfg.min_waves_all_per_year if niche == "ALL" else self.miner_cfg.min_waves_niche_per_year)
                    * n_years,
                )
                if len(niche_df) < min_w * 2:
                    niche_counts[niche] = 0
                    continue

                # Exclude niche's own corr_clusters and DORMANT/DEPRECATED factors (keep safety floor for K-line supply/demand)
                used_niche_clusters = {p.corr_cluster for p in niche_preds}
                base_avail = [
                    f
                    for f in stock_factors
                    if self.registry.specs[f].corr_cluster not in used_niche_clusters
                    and (
                        self.registry.specs[f].track in (mode_cfg.track, "shared")
                        or f in KLINE_SUPPLY_FACTORS
                        or f in KLINE_DEMAND_FACTORS
                    )
                ]
                filtered_avail = [f for f in base_avail if f not in dormant_factors]
                has_sup = any(f in KLINE_SUPPLY_FACTORS for f in filtered_avail)
                has_dem = any(f in KLINE_DEMAND_FACTORS for f in filtered_avail)
                avail_factors = filtered_avail if (has_sup and has_dem) else base_avail

                # Scale multi-year requirement cleanly to rolling window length
                min_pos_yrs = max(1, int(np.ceil(n_years * (0.65 if mode_cfg.track == "gentle_mid_long" else 0.55))))
                min_ret = 0.008 if mode_cfg.track == "gentle_mid_long" else 0.003

                raw_rules = run_constrained_beam_search(
                    df=niche_df,
                    track_cfg=t_cfg,
                    factor_cols=avail_factors,
                    registry=self.registry,
                    beam_width=self.miner_cfg.beam_width,
                    max_depth=self.miner_cfg.max_depth if niche != "ALL" else min(4, self.miner_cfg.max_depth + 1),
                    min_waves=min_w,
                    max_raw_rate=self.miner_cfg.max_raw_trigger_rate,
                    max_output_rules=self.miner_cfg.max_rules_per_niche,
                    prior_m=self.miner_cfg.prior_m,
                    min_mean_net_ret=min_ret,
                    min_pos_lift_years=min_pos_yrs,
                    max_factor_reuse=2,
                )

                y_col = f"y_{mode_cfg.track}"
                niche_base_rate = float(np.mean(niche_df[y_col].to_numpy(dtype=np.int8) == 1))

                created_in_niche = 0
                for r in raw_rules:
                    wave_idx = r.pop("_wave_idx")
                    affinity = compute_regime_affinity_profile(niche_df, wave_idx, t_cfg, prior_m=20.0)
                    conds = [PredicateSpec.from_dict(c) for c in r["conditions"]]

                    # Double-check hard orthogonality across niche + inner conditions
                    all_facs = [p.factor for p in niche_preds] + [p.factor for p in conds]
                    if not self.registry.is_orthogonal_combination(all_facs):
                        continue

                    title = _synthesize_rule_title({"conditions": [p.to_dict() for p in niche_preds + conds]})
                    hyp_tmp = StrategyHypothesis(
                        hypothesis_id="TMP",
                        observer_mode=mode_cfg.mode_id,
                        track=mode_cfg.track,
                        niche=niche,
                        title=title,
                        conditions=conds,
                        niche_conditions=list(niche_preds),
                        kline_supply_factors=list(r["kline_supply_factors"]),
                        kline_demand_factors=list(r["kline_demand_factors"]),
                        context_anchor_factors=[p.factor for p in niche_preds] + list(r["context_anchor_factors"]),
                        source_type="MINED",
                        discovered_as_of=as_of_date,
                        discovery_window=f"{start_date} .. {as_of_date}",
                        lifecycle_status="TIER_C",  # Strictly born in TIER_C shadow arena (zero privilege!)
                        in_sample_discovery_meta={
                            "trust_level": "IN_SAMPLE_DISCOVERY_ONLY_UNTRUSTED",
                            "niche_base_rate": round(niche_base_rate, 4),
                            "n_waves": r["stats"]["n_waves"],
                            "raw_rate": r["stats"]["raw_rate"],
                            "posterior_lower": r["stats"]["posterior_lower"],
                            "lower_lift": r["stats"]["lower_lift"],
                            "mean_net_ret": r["stats"]["mean_net_ret"],
                            "sl_rate": r["stats"]["sl_rate"],
                            "pos_lift_years": r["stats"]["pos_lift_years"],
                            "total_years": r["stats"]["total_years"],
                            "regime_affinity_in_sample": affinity.get("market_regime_state", {}),
                        },
                        bayesian_ledger=BayesianLedger(
                            prior_p0=round(niche_base_rate, 4),
                            prior_m=self.miner_cfg.prior_m,
                            oos_n=0,
                            oos_k=0,
                            posterior_mean=round(niche_base_rate, 4),
                            posterior_lower=round(max(0.05, niche_base_rate * 0.70), 4),
                            oos_mean_net_ret=0.0,
                            decay_posterior_mean=round(niche_base_rate, 4),
                            decay_posterior_lower=round(max(0.05, niche_base_rate * 0.70), 4),
                            last_updated_date=as_of_date,
                        ),
                    )
                    hyp_tmp.hypothesis_id = _make_hypothesis_id(mode_cfg.mode_id, niche, hyp_tmp.canonical_signature())
                    mode_hypotheses.append(hyp_tmp)
                    created_in_niche += 1

                niche_counts[niche] = created_in_niche
                logger.info(
                    "[%s | %s] rows=%d, base=%.2f%% -> mined %d CANDIDATE hypotheses",
                    mode_cfg.mode_id,
                    niche,
                    len(niche_df),
                    niche_base_rate * 100.0,
                    created_in_niche,
                )

            all_mined.extend(mode_hypotheses)
            mode_audits[mode_cfg.mode_id] = {
                "observer_audit": obs_audit,
                "niche_mined_counts": niche_counts,
                "mined_count": len(mode_hypotheses),
            }

        repo_summary: dict[str, Any] = {}
        if repository is not None:
            repo_summary = repository.merge_new_candidates(
                all_mined,
                meta={
                    "last_mine_window": f"{start_date} .. {as_of_date}",
                    "modes": [m.mode_id for m in self.miner_cfg.modes],
                    "dormant_factors_skipped": sorted(dormant_factors),
                },
                as_of_date=as_of_date,
            )
            logger.info("Merged into HypothesisRepository (%s): %s", repository.path, repo_summary)

        return {
            "window": f"{start_date} .. {as_of_date}",
            "total_mined_this_run": len(all_mined),
            "mode_audits": mode_audits,
            "repository_summary": repo_summary,
            "hypotheses": all_mined,
        }

    def diagnose_live_date(
        self,
        trade_date: str,
        repository: HypothesisRepository,
        mode_cfg: ObserverModeConfig = DEFAULT_TREND_10D_CONFIG,
        codes: list[str] | None = None,
    ) -> dict[str, Any]:
        """Match live RisingEvents on `trade_date` against all hypotheses in repository for instant attribution."""
        events, rising_df = self.observer.scan_live(trade_date, mode_cfg)
        if rising_df.empty:
            return {"date": trade_date, "observer_mode": mode_cfg.mode_id, "n_rising": 0, "matches": []}

        if codes:
            code_set = set(codes)
            rising_df = rising_df[rising_df["code"].isin(code_set)].reset_index(drop=True)

        hyps = [h for h in repository.load() if h.observer_mode == mode_cfg.mode_id]
        matches: list[dict[str, Any]] = []
        for idx, row in rising_df.iterrows():
            single_df = rising_df.iloc[[idx]]
            hit_hyps = []
            for h in hyps:
                if bool(h.match_mask(single_df)[0]):
                    hit_hyps.append(
                        {
                            "hypothesis_id": h.hypothesis_id,
                            "status": h.lifecycle_status,
                            "niche": h.niche,
                            "title": h.title,
                            "oos_n": h.bayesian_ledger.oos_n,
                            "posterior_lower": h.bayesian_ledger.posterior_lower,
                        }
                    )
            if hit_hyps or codes:
                matches.append(
                    {
                        "date": str(row["date"])[:10],
                        "code": str(row["code"]),
                        "name": str(row.get("code_name", row["code"])),
                        "industry": str(row.get("industry_name", "")),
                        "ret_obs": round(float(row[mode_cfg.ret_col]), 4),
                        "ret_5d_atr": round(float(row["ret_5d_atr"]), 2),
                        "turn_5d": round(float(row["turn_level_5d"]), 2),
                        "regime_state": str(row.get("regime_state", "")),
                        "matched_hypotheses": hit_hyps,
                    }
                )

        matches.sort(key=lambda m: len(m["matched_hypotheses"]), reverse=True)
        return {
            "date": trade_date,
            "observer_mode": mode_cfg.mode_id,
            "n_rising_total": len(events),
            "n_matched_stocks": len([m for m in matches if m["matched_hypotheses"]]),
            "matches": matches[:30],
        }
