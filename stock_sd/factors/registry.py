"""Factor registry loader and Spearman orthogonality audit utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml


@dataclass(frozen=True)
class FactorSpec:
    name: str
    layer: str
    table: str
    track: str
    corr_cluster: str
    direction: str
    description: str
    tier: str = "EXTENDED_ARCHIVE"  # CORE_BEDROCK | GUARD_ONLY | EXTENDED_ARCHIVE


class FactorRegistry:
    """Loads config/factor_registry.yaml and enforces cross-cluster orthogonality constraints."""

    def __init__(self, specs: dict[str, FactorSpec], spearman_prune_threshold: float = 0.70) -> None:
        self.specs = specs
        self.spearman_prune_threshold = spearman_prune_threshold

    @classmethod
    def from_yaml(cls, path: str | Path | None = None) -> FactorRegistry:
        root = Path(__file__).resolve().parents[2]
        cfg_path = Path(path) if path else root / "config" / "factor_registry.yaml"
        with open(cfg_path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}

        thresh = float(raw.get("orthogonality", {}).get("spearman_prune_threshold", 0.70))
        specs: dict[str, FactorSpec] = {}
        for name, item in (raw.get("factors") or {}).items():
            specs[name] = FactorSpec(
                name=name,
                layer=str(item["layer"]),
                table=str(item["table"]),
                track=str(item["track"]),
                corr_cluster=str(item["corr_cluster"]),
                direction=str(item["direction"]),
                description=str(item.get("description", "")),
                tier=str(item.get("tier", "EXTENDED_ARCHIVE")),
            )
        return cls(specs=specs, spearman_prune_threshold=thresh)

    def factors_for_track(self, track: str) -> list[str]:
        return [name for name, s in self.specs.items() if s.track in (track, "shared")]

    def core_bedrock_factors(self, table: str | None = None) -> list[str]:
        return [
            name
            for name, s in self.specs.items()
            if s.tier == "CORE_BEDROCK" and (table is None or s.table == table)
        ]

    def factors_by_layer(self, layer: str) -> list[str]:
        return [name for name, s in self.specs.items() if s.layer == layer]

    def is_orthogonal_combination(self, factor_names: list[str]) -> bool:
        """Return True iff no two factors in the combination share the same high-correlation cluster."""
        clusters = [self.specs[f].corr_cluster for f in factor_names if f in self.specs]
        return len(clusters) == len(set(clusters))


def compute_spearman_orthogonality_report(
    df: pd.DataFrame,
    factor_cols: list[str],
    threshold: float = 0.70,
    max_sample_rows: int = 250_000,
) -> dict[str, Any]:
    """Compute Spearman rank correlation matrix and flag redundant pairs with |rho| >= threshold."""
    present = [c for c in factor_cols if c in df.columns]
    if len(present) < 2 or df.empty:
        return {"factors": present, "high_corr_pairs": [], "corr_matrix": {}}

    sub = df[present]
    if len(sub) > max_sample_rows:
        # Deterministic evenly spaced subsample across full time range for exact reproducibility
        idx = np.linspace(0, len(sub) - 1, max_sample_rows, dtype=int)
        sub = sub.iloc[idx]

    corr = sub.corr(method="spearman")
    high_pairs: list[dict[str, Any]] = []
    for i in range(len(present)):
        for j in range(i + 1, len(present)):
            val = corr.iloc[i, j]
            if pd.notna(val) and abs(float(val)) >= threshold:
                high_pairs.append(
                    {
                        "factor_a": present[i],
                        "factor_b": present[j],
                        "spearman_rho": round(float(val), 4),
                    }
                )
    high_pairs.sort(key=lambda x: abs(x["spearman_rho"]), reverse=True)

    # Summary stats: median & max |rho| across off-diagonal entries
    mat = corr.to_numpy(dtype=np.float64)
    triu_vals = np.abs(mat[np.triu_indices(len(present), k=1)])
    triu_vals = triu_vals[~np.isnan(triu_vals)]

    return {
        "n_factors": len(present),
        "sample_rows": int(len(sub)),
        "threshold": threshold,
        "median_abs_rho": round(float(np.median(triu_vals)), 4) if len(triu_vals) else 0.0,
        "p90_abs_rho": round(float(np.percentile(triu_vals, 90)), 4) if len(triu_vals) else 0.0,
        "max_abs_rho": round(float(np.max(triu_vals)), 4) if len(triu_vals) else 0.0,
        "high_corr_pairs": high_pairs,
        "corr_matrix": {
            r: {c: (round(float(corr.loc[r, c]), 4) if pd.notna(corr.loc[r, c]) else None) for c in present}
            for r in present
        },
    }
