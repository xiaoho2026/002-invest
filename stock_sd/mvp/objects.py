"""Canonical data objects (Objects) shared across all decoupled MVP v0.3 4-pool & Strategy Module operators."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd

TIER_STATUSES = ("TIER_A", "TIER_B", "TIER_C", "RETIRED")
_LEGACY_STATUS_MAP = {
    "ACTIVE": "TIER_A",
    "DEGRADED": "TIER_B",
    "CANDIDATE": "TIER_C",
    "TIER_A": "TIER_A",
    "TIER_B": "TIER_B",
    "TIER_C": "TIER_C",
    "RETIRED": "RETIRED",
}


def normalize_lifecycle_status(status: str) -> str:
    """Map v0.2 legacy status names seamlessly onto v0.3 Tiered Metabolism statuses."""
    s = str(status or "TIER_C").upper().strip()
    if s not in _LEGACY_STATUS_MAP:
        raise ValueError(f"Unsupported lifecycle_status={status!r}")
    return _LEGACY_STATUS_MAP[s]


# =============================================================================
# 1. Step 1 Objects: RiseObserverOp
# =============================================================================


@dataclass(frozen=True)
class ObserverModeConfig:
    """Quantitative definition of 'observed rising stock' + remaining fish-body label spec."""

    mode_id: str  # "trend_10d" | "early_5d"
    track: str  # "gentle_mid_long" | "short_capital"
    obs_window_days: int  # 10 or 5
    ret_col: str  # "ret_10d" or "ret_5d"
    main_ret_min: float
    main_ret_max: float
    growth_ret_min: float  # CHINEXT / STAR
    growth_ret_max: float
    ret_5d_atr_min: float
    ret_5d_atr_max: float
    vwap_dev_min: float
    turn_5d_min: float
    turn_5d_max: float
    min_bar_close_pos: float = 0.45
    exclude_fin_risk: bool = True

    # Anti-manipulation & liquidity hard pre-filter (ALL required when columns present)
    min_circ_mcap_yi: float = 20.0
    min_amt_ma10_yi: float = 1.0
    max_one_word_20d: int = 1
    require_above_ma20: bool = False
    require_ma20_rising: bool = False
    ret_5d_min: float | None = None
    ret_5d_max: float | None = None
    vwap_dev_max: float | None = None
    require_capital_active: bool = True

    # Remaining fish-body forward label specification (used strictly on <= as_of_date history)
    horizon_days: int = 45
    target_gain: float = 0.20
    stop_loss: float = 0.08
    cooldown_days: int = 20
    round_trip_cost: float = 0.003

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> ObserverModeConfig:
        return cls(**raw)


@dataclass(frozen=True)
class RisingEvent:
    """Single observed rising stock event on trade date T (zero future fields in live mode)."""

    date: str
    code: str
    code_name: str
    board: str
    industry_name: str
    observer_mode: str
    ret_obs: float
    ret_5d_atr: float
    turn_5d: float
    vol_accel_3_20: float
    vwap_dev_20d: float
    bar_close_pos: float
    regime_state: str = ""
    # Historical-only outcome fields (strictly None in live observation)
    remaining_y: int | None = None
    remaining_outcome: int | None = None
    remaining_net_ret: float | None = None
    hold_days: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# =============================================================================
# 2. Pool 4 Objects: StrategyTestPool (Hypothesis, BayesianLedger, TrajectoryLaw, ShadowRecord)
# =============================================================================


@dataclass(frozen=True)
class PredicateSpec:
    """Single interpretable threshold predicate on one continuous factor."""

    factor: str
    op: str  # ">=", "<=", "between"
    threshold: float | list[float]
    corr_cluster: str
    role: str  # "kline_supply" | "kline_demand" | "context_anchor"

    def evaluate(self, df: pd.DataFrame) -> np.ndarray:
        """Vectorized deterministic evaluation of this predicate on a factor DataFrame."""
        if self.factor not in df.columns:
            return np.zeros(len(df), dtype=bool)
        vals = df[self.factor].to_numpy(dtype=np.float64)
        valid = np.isfinite(vals)
        if self.op == ">=":
            return valid & (vals >= float(self.threshold))
        if self.op == "<=":
            return valid & (vals <= float(self.threshold))
        if self.op == "between" and isinstance(self.threshold, (list, tuple)) and len(self.threshold) == 2:
            lo, hi = float(self.threshold[0]), float(self.threshold[1])
            return valid & (vals >= lo) & (vals <= hi)
        raise ValueError(f"Unsupported predicate op={self.op!r}, threshold={self.threshold!r}")

    def label(self) -> str:
        if self.op == "between" and isinstance(self.threshold, (list, tuple)):
            return f"{self.threshold[0]} <= {self.factor} <= {self.threshold[1]}"
        return f"{self.factor} {self.op} {self.threshold}"

    def canonical_key(self) -> tuple[str, str, str]:
        if isinstance(self.threshold, (list, tuple)):
            th_s = f"{round(float(self.threshold[0]), 4)}:{round(float(self.threshold[1]), 4)}"
        else:
            th_s = f"{round(float(self.threshold), 4)}"
        return (self.factor, self.op, th_s)

    def to_dict(self) -> dict[str, Any]:
        th: Any
        if isinstance(self.threshold, (list, tuple)):
            th = [round(float(self.threshold[0]), 4), round(float(self.threshold[1]), 4)]
        else:
            th = round(float(self.threshold), 4)
        return {
            "factor": self.factor,
            "op": self.op,
            "threshold": th,
            "corr_cluster": self.corr_cluster,
            "role": self.role,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> PredicateSpec:
        return cls(
            factor=str(raw["factor"]),
            op=str(raw["op"]),
            threshold=raw["threshold"],
            corr_cluster=str(raw["corr_cluster"]),
            role=str(raw["role"]),
        )


@dataclass
class BayesianLedger:
    """Out-of-sample & shadow-tracked Expected-Return + Bayesian health ledger with Tiered Metabolism metrics."""

    prior_p0: float = 0.25
    prior_m: float = 30.0
    oos_n: int = 0
    oos_k: int = 0  # Waves hitting TrajectoryLaw win_ret_threshold
    oos_n_pos: int = 0  # Waves with net_ret > 0
    oos_win_rate_pos: float = 0.0  # Fraction of settled waves with net_ret > 0
    oos_sum_win_ret: float = 0.0
    oos_sum_loss_ret: float = 0.0
    oos_avg_win: float = 0.0
    oos_avg_loss: float = 0.0
    posterior_mean: float = 0.25
    posterior_lower: float = 0.15
    oos_mean_net_ret: float = 0.0  # Primary EV metric: E[R_net] across closed OOS waves
    oos_excess_ev: float = 0.0  # E[R_net] - baseline_ev
    decay_lambda: float = 0.96
    decay_eff_n: float = 0.0
    decay_eff_k: float = 0.0
    decay_eff_ret_sum: float = 0.0
    decay_mean_net_ret: float = 0.0  # Time-decayed OOS Expected Net Return (matches scale of oos_mean_net_ret!)
    decay_posterior_mean: float = 0.25
    decay_posterior_lower: float = 0.15
    recent_rets: list[float] = field(default_factory=list)  # Rolling last 25 closed shadow returns for short-term stability
    short_term_mean_ret: float = 0.0
    short_term_win_rate: float = 0.0
    last_status_change_date: str = ""
    retire_reason: str = ""
    regime_stats: dict[str, dict[str, Any]] = field(default_factory=dict)
    last_updated_date: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> BayesianLedger:
        known = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in raw.items() if k in known}
        return cls(**filtered)


@dataclass
class TrajectoryLaw:
    """Unified stock dynamics shared by BOTH Pool 4 (ShadowLedger) and Pool 1 (HoldingPool)."""

    fitted_as_of: str
    sample_waves: int
    hard_stop_loss: float = 0.08
    use_atr_eod_stop: bool = True  # E_ATR_3X_EOD calibrated stop: EOD close 3xATR20 in [-6%, -12%], intraday crash 4xATR20
    atr_eod_mult: float = 3.0
    atr_eod_min: float = 0.06
    atr_eod_max: float = 0.12
    atr_crash_mult: float = 4.0
    atr_crash_min: float = 0.09
    atr_crash_max: float = 0.15
    early_falsify_days: int = 0  # 0 = disabled unless explicitly configured
    early_falsify_ret: float = -0.06
    time_stop_days: int = 15
    time_stop_min_ret: float = 0.02
    breakeven_trigger_ret: float = 0.15
    breakeven_floor_ret: float = 0.02
    trailing_activate_ret: float = 0.20
    trailing_drawdown_pct: float = 0.09
    win_ret_threshold: float = 0.08  # Threshold defining is_win=1 in shadow Bayesian ledger
    median_win_days: float = 13.0
    p80_win_pullback: float = -0.05
    max_hold_days: int = 45

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> TrajectoryLaw:
        known = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in raw.items() if k in known}
        return cls(**filtered)


@dataclass
class StrategyHypothesis:
    """First-class hypothesis object: born strictly as TIER_C (shadow arena), evolves via Tiered Metabolism."""

    hypothesis_id: str
    observer_mode: str  # "trend_10d" | "early_5d"
    track: str  # "gentle_mid_long" | "short_capital"
    niche: str  # "ALL" | "STRONG_INDUSTRY" | "SMALL_MID_ELASTIC" | "LOW_VALUATION"
    title: str
    conditions: list[PredicateSpec]
    niche_conditions: list[PredicateSpec] = field(default_factory=list)
    kline_supply_factors: list[str] = field(default_factory=list)
    kline_demand_factors: list[str] = field(default_factory=list)
    context_anchor_factors: list[str] = field(default_factory=list)
    source_type: str = "MINED"  # "MINED" | "HUMAN_PROTOTYPE"
    discovered_as_of: str = ""
    discovery_window: str = ""
    lifecycle_status: str = "TIER_C"  # TIER_A | TIER_B | TIER_C | RETIRED
    retired_until: str = ""  # Anti-pattern ban expiry date (YYYY-MM-DD)
    in_sample_discovery_meta: dict[str, Any] = field(default_factory=dict)
    bayesian_ledger: BayesianLedger = field(default_factory=BayesianLedger)
    trajectory_law: TrajectoryLaw | None = None

    def __post_init__(self) -> None:
        self.lifecycle_status = normalize_lifecycle_status(self.lifecycle_status)

    def all_predicates(self) -> list[PredicateSpec]:
        return list(self.niche_conditions) + list(self.conditions)

    def match_mask(self, df: pd.DataFrame) -> np.ndarray:
        if df.empty:
            return np.zeros(0, dtype=bool)
        mask = np.ones(len(df), dtype=bool)
        for pred in self.all_predicates():
            mask &= pred.evaluate(df)
        return mask

    def canonical_signature(self) -> str:
        parts = sorted(p.canonical_key() for p in self.conditions)
        body = "|".join(f"{f}{op}{th}" for f, op, th in parts)
        return f"{self.observer_mode}::{self.niche}::{body}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "hypothesis_id": self.hypothesis_id,
            "observer_mode": self.observer_mode,
            "track": self.track,
            "niche": self.niche,
            "title": self.title,
            "source_type": self.source_type,
            "conditions": [c.to_dict() for c in self.conditions],
            "niche_conditions": [c.to_dict() for c in self.niche_conditions],
            "condition_labels": [c.label() for c in self.all_predicates()],
            "kline_supply_factors": list(self.kline_supply_factors),
            "kline_demand_factors": list(self.kline_demand_factors),
            "context_anchor_factors": list(self.context_anchor_factors),
            "discovered_as_of": self.discovered_as_of,
            "discovery_window": self.discovery_window,
            "lifecycle_status": self.lifecycle_status,
            "retired_until": self.retired_until,
            "in_sample_discovery_meta": self.in_sample_discovery_meta,
            "bayesian_ledger": self.bayesian_ledger.to_dict(),
            "trajectory_law": self.trajectory_law.to_dict() if self.trajectory_law else None,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> StrategyHypothesis:
        return cls(
            hypothesis_id=str(raw["hypothesis_id"]),
            observer_mode=str(raw["observer_mode"]),
            track=str(raw["track"]),
            niche=str(raw["niche"]),
            title=str(raw["title"]),
            source_type=str(raw.get("source_type", "MINED")),
            conditions=[PredicateSpec.from_dict(c) for c in raw.get("conditions", [])],
            niche_conditions=[PredicateSpec.from_dict(c) for c in raw.get("niche_conditions", [])],
            kline_supply_factors=list(raw.get("kline_supply_factors", [])),
            kline_demand_factors=list(raw.get("kline_demand_factors", [])),
            context_anchor_factors=list(raw.get("context_anchor_factors", [])),
            discovered_as_of=str(raw.get("discovered_as_of", "")),
            discovery_window=str(raw.get("discovery_window", "")),
            lifecycle_status=normalize_lifecycle_status(str(raw.get("lifecycle_status", "TIER_C"))),
            retired_until=str(raw.get("retired_until", "")),
            in_sample_discovery_meta=dict(raw.get("in_sample_discovery_meta", {})),
            bayesian_ledger=BayesianLedger.from_dict(raw.get("bayesian_ledger", {})),
            trajectory_law=TrajectoryLaw.from_dict(raw["trajectory_law"]) if raw.get("trajectory_law") else None,
        )


@dataclass
class ShadowRecord:
    """Append-only shadow-tracking record for every wave hit by any hypothesis (Pool 4, never deleted)."""

    record_id: str  # "{hypothesis_id}::{trigger_date}::{code}"
    hypothesis_id: str
    observer_mode: str
    code: str
    trigger_date: str
    last_confirm_date: str
    entry_date: str = ""
    entry_price_adj: float = 0.0
    trigger_low_adj: float = 0.0
    peak_price_adj: float = 0.0
    current_stop_ret: float = -0.08
    regime_at_trigger: str = ""
    status: str = "PENDING_ENTRY"  # PENDING_ENTRY | OPEN | CLOSED | CANCELLED_UNBUYABLE
    pending_exit_reason: str = ""
    exit_date: str = ""
    exit_reason: str = ""
    net_ret: float | None = None
    is_win: int | None = None
    hold_days: int = 0
    traded_in_portfolio: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# =============================================================================
# 3. Foreground 3 Pools (Pool 1: Holdings, Pool 2: ReadyBuy, Pool 3: Watch) + Audit History
# =============================================================================


@dataclass
class HoldingPosition:
    """Pool 1: Active portfolio holding (2-5 concurrent slots, unique by code)."""

    code: str
    code_name: str
    hypothesis_id: str  # Primary strategy owning TrajectoryLaw
    track: str
    trigger_date: str
    entry_date: str
    entry_price_adj: float
    shares: float
    cost_basis: float
    trigger_low_adj: float
    peak_price_adj: float
    matched_hypotheses: list[str] = field(default_factory=list)
    reinforce_count: int = 0
    hold_days: int = 0
    current_stop_ret: float = -0.08
    entry_atr20_pct: float = 0.032  # Entry-day ATR20/Close for adaptive 3xATR EOD stop
    pending_exit: bool = False
    pending_exit_reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> HoldingPosition:
        known = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in raw.items() if k in known})


@dataclass
class ReadyBuyItem:
    """Pool 2: Daily refreshed ready-to-buy candidate (0-5 stocks, cleared after next 09:25 open)."""

    code: str
    code_name: str
    board: str
    industry_name: str
    primary_hypothesis_id: str
    primary_title: str
    track: str
    observer_mode: str
    matched_hypotheses: list[str]
    resonance_count: int
    trigger_date: str
    source: str  # "NEW_SIGNAL" | "WATCH_PROMOTED"
    trigger_close_adj: float
    trigger_low_adj: float
    trigger_low_raw: float
    score: float
    confidence_lower: float
    expected_net_ret: float
    min_open_gap: float = -0.035
    max_open_gap: float = 0.05
    primary_tier: str = "TIER_A"
    pick_role: str = "PRIMARY"  # "PRIMARY" (主选) | "BACKUP" (备选)
    score_breakdown: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> ReadyBuyItem:
        known = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in raw.items() if k in known})


@dataclass
class WatchlistItem:
    """Pool 3: Short-term watch candidate (<= 20 stocks, TTL <= 4 days, competes daily for ReadyBuyPool)."""

    code: str
    code_name: str
    board: str = "MAIN"
    industry_name: str = ""
    hypothesis_id: str = ""  # Primary strategy
    primary_title: str = ""
    track: str = "gentle_mid_long"
    observer_mode: str = "trend_10d"
    matched_hypotheses: list[str] = field(default_factory=list)
    resonance_count: int = 1
    first_seen_date: str = ""
    last_seen_date: str = ""
    trigger_close_adj: float = 0.0
    trigger_low_adj: float = 0.0
    trigger_low_raw: float = 0.0
    score: float = 0.0
    confidence_lower: float = 0.0
    expected_net_ret: float = 0.0
    days_watched: int = 1
    primary_tier: str = "TIER_A"
    score_breakdown: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> WatchlistItem:
        known = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in raw.items() if k in known})


@dataclass
class PoolAuditRecord:
    """Append-only review record for Pool 2 (READY_BUY) & Pool 3 (WATCH) — verified even if never bought."""

    audit_id: str  # "{pool_type}::{enter_date}::{code}"
    pool_type: str  # "READY_BUY" | "WATCH"
    enter_date: str
    code: str
    code_name: str
    board: str
    industry_name: str
    primary_hypothesis_id: str
    track: str
    matched_hypotheses: str  # comma-joined
    resonance_count: int
    score: float
    regime_at_enter: str
    enter_close_adj: float
    trigger_low_adj: float
    action_taken: str = "PENDING"  # BOUGHT | GUARD_REJECTED_HIGH | GUARD_REJECTED_LOW | UNBUYABLE | UNSELECTED | PROMOTED_TO_READY | BROKEN | RUNAWAY | EXPIRED
    # Post-entry automatic verification (filled causally as T+1 .. T+20 unfold)
    sim_entry_date: str = ""
    sim_entry_px_adj: float = 0.0
    days_tracked: int = 0
    ret_5d: float | None = None
    ret_10d: float | None = None
    ret_20d: float | None = None
    max_gain_20d: float | None = None
    max_dd_20d: float | None = None
    sim_peak_px_adj: float = 0.0
    sim_stop_ret: float = -0.08
    sim_law_closed: bool = False
    sim_law_pending_exit: str = ""
    sim_law_exit_date: str = ""
    sim_law_exit_reason: str = ""
    sim_law_net_ret: float | None = None
    verify_status: str = "PENDING_ENTRY"  # PENDING_ENTRY | TRACKING | VERIFIED | UNBUYABLE

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DecisionCard:
    """Actionable post-close decision card for human review or simulator."""

    trade_date: str
    action: str  # "ENTER_NEXT_OPEN" | "EXIT_NEXT_OPEN" | "WATCH" | "SKIP"
    code: str
    code_name: str
    hypothesis_id: str
    track: str
    reason: str
    resonance_count: int = 1
    confidence_lower: float = 0.0
    expected_net_ret: float = 0.0
    open_guard: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class HoldingReview:
    """Daily post-close dynamic holding diagnosis & opportunity-cost switch card (Rule 1)."""

    trade_date: str
    code: str
    code_name: str
    hypothesis_id: str
    hold_days: int
    cur_ret: float
    peak_ret: float
    holding_score: float
    top_ready_code: str = ""
    top_ready_name: str = ""
    top_ready_score: float = 0.0
    score_gap: float = 0.0
    status: str = "HOLD_STRONG"  # HOLD_STRONG | WARN_WEAK | SUGGEST_SWITCH | HARD_EXIT
    reason: str = ""
    suggested_action: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> HoldingReview:
        known = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in raw.items() if k in known})


@dataclass
class PortfolioState:
    """Persistent state of the foreground 3 pools (Pool 1 Holdings, Pool 2 ReadyBuy 4-7, Pool 3 Watch <=20)."""

    as_of_date: str
    max_slots: int = 4
    cash: float = 100_000.0
    nav: float = 100_000.0
    holdings: list[HoldingPosition] = field(default_factory=list)
    ready_buy_pool: list[ReadyBuyItem] = field(default_factory=list)
    watchlist: list[WatchlistItem] = field(default_factory=list)
    cooldown_until: dict[str, str] = field(default_factory=dict)
    holding_reviews: list[HoldingReview] = field(default_factory=list)
    macro_gate: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "as_of_date": self.as_of_date,
            "max_slots": self.max_slots,
            "cash": round(float(self.cash), 2),
            "nav": round(float(self.nav), 2),
            "holdings": [h.to_dict() for h in self.holdings],
            "ready_buy_pool": [r.to_dict() for r in self.ready_buy_pool],
            "watchlist": [w.to_dict() for w in self.watchlist],
            "cooldown_until": dict(self.cooldown_until),
            "holding_reviews": [hr.to_dict() for hr in self.holding_reviews],
            "macro_gate": dict(self.macro_gate),
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> PortfolioState:
        return cls(
            as_of_date=str(raw.get("as_of_date", "")),
            max_slots=int(raw.get("max_slots", 4)),
            cash=float(raw.get("cash", 100_000.0)),
            nav=float(raw.get("nav", 100_000.0)),
            holdings=[HoldingPosition.from_dict(h) for h in raw.get("holdings", [])],
            ready_buy_pool=[ReadyBuyItem.from_dict(r) for r in raw.get("ready_buy_pool", [])],
            watchlist=[WatchlistItem.from_dict(w) for w in raw.get("watchlist", [])],
            cooldown_until=dict(raw.get("cooldown_until", {})),
            holding_reviews=[HoldingReview.from_dict(hr) for hr in raw.get("holding_reviews", [])],
            macro_gate=dict(raw.get("macro_gate", {})),
        )
