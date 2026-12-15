"""HypothesisRepository: Persistent JSON pool with Tiered Metabolism statuses & Anti-Pattern archive blocking."""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any

from stock_sd.mvp.objects import (
    BayesianLedger,
    PredicateSpec,
    StrategyHypothesis,
    TIER_STATUSES,
    normalize_lifecycle_status,
)

VALID_LIFECYCLE_STATUSES = frozenset(TIER_STATUSES)


class HypothesisRepository:
    """Manages persistent StrategyHypothesis pool across rolling mining, human prototypes, and Tiered Metabolism."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def load(self) -> list[StrategyHypothesis]:
        if not self.path.exists():
            return []
        with open(self.path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        return [StrategyHypothesis.from_dict(item) for item in raw.get("hypotheses", [])]

    def save(self, hypotheses: list[StrategyHypothesis], meta: dict[str, Any] | None = None) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        for h in hypotheses:
            h.lifecycle_status = normalize_lifecycle_status(h.lifecycle_status)
        payload = {
            "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "count": len(hypotheses),
            "status_counts": self._count_statuses(hypotheses),
            "meta": meta or {},
            "hypotheses": [h.to_dict() for h in hypotheses],
        }
        tmp = self.path.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        os.replace(tmp, self.path)

    def merge_new_candidates(
        self,
        new_candidates: list[StrategyHypothesis],
        meta: dict[str, Any] | None = None,
        as_of_date: str = "",
    ) -> dict[str, int]:
        """Merge newly mined TIER_C hypotheses without clobbering existing ledgers and blocking active Anti-Patterns."""
        existing = self.load()
        sig_to_existing = {h.canonical_signature(): h for h in existing}

        added = 0
        skipped_dup = 0
        blocked_anti = 0
        for cand in new_candidates:
            cand.lifecycle_status = normalize_lifecycle_status(cand.lifecycle_status)
            if cand.lifecycle_status not in VALID_LIFECYCLE_STATUSES:
                raise ValueError(f"Invalid lifecycle_status={cand.lifecycle_status!r}")
            sig = cand.canonical_signature()
            prev = sig_to_existing.get(sig)
            if prev is not None:
                if prev.lifecycle_status == "RETIRED":
                    if not prev.retired_until or not as_of_date or as_of_date <= prev.retired_until:
                        blocked_anti += 1
                        continue
                    # Anti-pattern ban expired: allow re-entering TIER_C with fresh ledger
                    prev.lifecycle_status = "TIER_C"
                    prev.retired_until = ""
                    prev.discovered_as_of = as_of_date or cand.discovered_as_of
                    prev.bayesian_ledger = BayesianLedger(prior_p0=prev.bayesian_ledger.prior_p0, prior_m=prev.bayesian_ledger.prior_m)
                    added += 1
                    continue
                skipped_dup += 1
                continue
            existing.append(cand)
            sig_to_existing[sig] = cand
            added += 1

        self.save(existing, meta=meta)
        return {
            "added": added,
            "skipped_duplicates": skipped_dup,
            "blocked_anti_patterns": blocked_anti,
            "total_pool_size": len(existing),
        }

    def add_human_prototype(
        self,
        title: str,
        observer_mode: str,
        conditions: list[PredicateSpec],
        niche: str = "ALL",
        niche_conditions: list[PredicateSpec] | None = None,
        as_of_date: str = "",
    ) -> StrategyHypothesis:
        """Inject a human-crafted supply-demand hypothesis directly into TIER_C shadow arena (zero privilege)."""
        track = "gentle_mid_long" if observer_mode == "trend_10d" else "short_capital"
        k_sup = [c.factor for c in conditions if c.role == "kline_supply"]
        k_dem = [c.factor for c in conditions if c.role == "kline_demand"]
        ctx = [c.factor for c in (niche_conditions or [])] + [c.factor for c in conditions if c.role == "context_anchor"]
        if not k_sup or not k_dem:
            raise ValueError("Human prototype must include at least one kline_supply AND one kline_demand predicate.")

        hyp = StrategyHypothesis(
            hypothesis_id="TMP",
            observer_mode=observer_mode,
            track=track,
            niche=niche,
            title=title,
            source_type="HUMAN_PROTOTYPE",
            conditions=list(conditions),
            niche_conditions=list(niche_conditions or []),
            kline_supply_factors=k_sup,
            kline_demand_factors=k_dem,
            context_anchor_factors=ctx,
            discovered_as_of=as_of_date or datetime.now().strftime("%Y-%m-%d"),
            discovery_window="HUMAN_PROTOTYPE",
            lifecycle_status="TIER_C",
            bayesian_ledger=BayesianLedger(prior_p0=0.25, prior_m=30.0),
        )
        short_hash = hashlib.sha1(hyp.canonical_signature().encode("utf-8")).hexdigest()[:6].upper()
        hyp.hypothesis_id = f"HYP_HUM_{short_hash}"
        self.merge_new_candidates([hyp], as_of_date=hyp.discovered_as_of)
        return hyp

    def list_by_status(self, statuses: set[str] | tuple[str, ...]) -> list[StrategyHypothesis]:
        norm = {normalize_lifecycle_status(s) for s in statuses}
        return [h for h in self.load() if h.lifecycle_status in norm]

    @staticmethod
    def _count_statuses(hypotheses: list[StrategyHypothesis]) -> dict[str, int]:
        counts: dict[str, int] = {s: 0 for s in TIER_STATUSES}
        for h in hypotheses:
            st = normalize_lifecycle_status(h.lifecycle_status)
            counts[st] = counts.get(st, 0) + 1
        return counts
