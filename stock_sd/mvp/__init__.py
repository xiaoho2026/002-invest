"""Modular MVP core: strict Object + Operation contracts for RiseObserver, HypothesisMiner, BayesianSurvival, TrajectoryLaw, and PortfolioDecision."""

from stock_sd.mvp.objects import (
    BayesianLedger,
    DecisionCard,
    HoldingPosition,
    ObserverModeConfig,
    PortfolioState,
    PredicateSpec,
    RisingEvent,
    ShadowRecord,
    StrategyHypothesis,
    TrajectoryLaw,
    WatchlistItem,
)

__all__ = [
    "ObserverModeConfig",
    "RisingEvent",
    "PredicateSpec",
    "BayesianLedger",
    "TrajectoryLaw",
    "StrategyHypothesis",
    "ShadowRecord",
    "HoldingPosition",
    "WatchlistItem",
    "DecisionCard",
    "PortfolioState",
]
