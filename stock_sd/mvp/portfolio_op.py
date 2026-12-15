"""PortfolioDecisionOp (MVP v0.3): 4-Pool engine + Tier A/B/C Metabolism + Two-Stage ExpectancyRankerOp + PoolHistoryStore."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from stock_sd.data.config import DataConfig
from stock_sd.factors.lifecycle import FactorHealthStore
from stock_sd.mvp.bayesian_op import (
    BayesianSurvivalOp,
    SurvivalConfig,
    compute_weekly_eval_dates,
)
from stock_sd.mvp.holding_review import HoldingReviewConfig, HoldingReviewOp
from stock_sd.mvp.macro_gate import MacroPositionGateOp
from stock_sd.mvp.miner_op import HypothesisMinerConfig, HypothesisMinerOp
from stock_sd.mvp.objects import (
    BayesianLedger,
    DecisionCard,
    HoldingPosition,
    HoldingReview,
    ObserverModeConfig,
    PortfolioState,
    ReadyBuyItem,
    StrategyHypothesis,
    WatchlistItem,
)
from stock_sd.mvp.observer import (
    DEFAULT_EARLY_5D_CONFIG,
    DEFAULT_PULLBACK_UP_CONFIG,
    DEFAULT_TREND_10D_CONFIG,
    RiseObserverOp,
    filter_rising_mask,
)
from stock_sd.mvp.pool_history import PoolHistoryStore
from stock_sd.mvp.ranker import ExpectancyRankerOp, RankerConfig
from stock_sd.mvp.repository import HypothesisRepository
from stock_sd.mvp.shadow_ledger import ShadowLedgerStore
from stock_sd.mvp.trajectory_op import TrajectoryLawOp

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PortfolioConfig:
    """4-Pool capacity, Gate 1 macro cap, 09:25 execution guardrails, and 4-7 strategy-dispersed ReadyBuyPool."""

    initial_capital: float = 100_000.0
    max_slots: int = 4  # Pool 1: HoldingPool (2-5 slots)
    max_new_entries_per_day: int = 2
    ready_buy_min_size: int = 4  # Pool 2: ReadyBuyPool target 4-7 stocks (decoupled from holding slots!)
    ready_buy_max_size: int = 7
    watchlist_max_size: int = 20  # Pool 3: WatchPool / Backup Pool (<= 20 stocks)
    watchlist_ttl_days: int = 4
    watchlist_runaway_gain: float = 0.18
    watchlist_runaway_atr: float = 3.5
    cooldown_calendar_days: int = 15
    one_side_cost: float = 0.0015  # 0.30% conservative round-trip friction

    # 09:25 Open auction anti-chase / anti-breakdown gates
    max_open_gap_main: float = 0.05
    max_open_gap_growth: float = 0.07
    min_open_gap: float = -0.035

    # v0.4 Controls: Gate 1 Macro Target Exposure, Rule 1 Auto-Switch, & A/B Selection Mode
    enable_macro_gate: bool = True
    enable_auto_switch: bool = False
    selection_mode: str = "strategy_tiered"  # "strategy_tiered" | "bedrock_direct"


def _add_cal_days(date_str: str, days: int) -> str:
    return (datetime.strptime(date_str, "%Y-%m-%d") + timedelta(days=days)).strftime("%Y-%m-%d")


class PortfolioDecisionOp:
    """Module 5 (v0.4): 4-Pool + Macro Gate 1 + Z3 Pullback Start + 3xATR Stop + HoldingReviewOp + 4-7 Dispersed ReadyBuy."""

    def __init__(
        self,
        data_cfg: DataConfig,
        port_cfg: PortfolioConfig | None = None,
        surv_cfg: SurvivalConfig | None = None,
        ranker_cfg: RankerConfig | None = None,
        review_cfg: HoldingReviewConfig | None = None,
    ) -> None:
        self.data_cfg = data_cfg
        self.port_cfg = port_cfg or PortfolioConfig()
        self.surv_cfg = surv_cfg or SurvivalConfig()
        self.ranker_cfg = ranker_cfg or RankerConfig(
            ready_target_min=self.port_cfg.ready_buy_min_size,
            ready_target_max=self.port_cfg.ready_buy_max_size,
        )
        self.review_op = HoldingReviewOp(review_cfg)
        self.observer = RiseObserverOp(data_cfg)
        self.survival_op = BayesianSurvivalOp(data_cfg, survival_cfg=self.surv_cfg)
        self.data_root = data_cfg.storage.data_root
        self.repo_root = Path(__file__).resolve().parents[2]
        self.factor_health_store = FactorHealthStore(self.data_root / "mvp" / "factor_health_ledger.json")

    def _load_hs300_series(self, start_date: str, end_date: str) -> dict[str, float]:
        idx_path = self.data_root / "indices" / "indices_daily.parquet"
        if not idx_path.exists():
            return {}
        con = duckdb.connect(":memory:")
        df = con.execute(
            f"""
            SELECT CAST(date AS DATE) AS date, close
            FROM read_parquet('{idx_path}')
            WHERE code = 'sh.000300'
              AND CAST(date AS DATE) >= DATE '{start_date}'
              AND CAST(date AS DATE) <= DATE '{end_date}'
            ORDER BY date
            """
        ).df()
        con.close()
        if df.empty:
            return {}
        df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
        return {str(d): float(c) for d, c in zip(df["date"], df["close"])}

    def _build_next_day_pools(
        self,
        trade_date: str,
        p_df: pd.DataFrame,
        bars_today: dict[str, tuple[float, float, float, float, bool, bool, bool, bool, bool]],
        state: PortfolioState,
        hypotheses: list[StrategyHypothesis],
        mode_cfgs: dict[str, ObserverModeConfig],
        name_map: dict[str, str],
        pool_history: PoolHistoryStore,
        ranker: ExpectancyRankerOp | None = None,
    ) -> tuple[list[ReadyBuyItem], list[WatchlistItem], dict[str, int], dict[str, float]]:
        """Two-stage decoupled EOD pool refresh (v0.4):
          1. Audit existing WatchPool (Backup Pool).
          2. Compute strictly cross-sectional Bedrock v1.0 scores across today's Gate 2 pool + Watch + Holdings.
          3. Gather candidates via `strategy_tiered` (Tier A/B + Regime Gate) OR `bedrock_direct` (Baseline A).
          4. Select 4-7 strategy-dispersed ReadyBuyPool picks (completely independent of HoldingPool slots!),
             tagging Tier A primary/backup picks and enforcing <= 2x mean dispersion.
          5. Populate dispersed WatchPool (<= 20 backup picks) and return unified `holding_scores` for HoldingReviewOp!
        """
        cur_regime = str(p_df["regime_state"].iloc[0]) if (not p_df.empty and "regime_state" in p_df.columns) else "UNKNOWN"
        ranker_op = ranker or ExpectancyRankerOp(
            cfg=self.ranker_cfg,
            dormant_factors=self.factor_health_store.dormant_or_deprecated_factors(),
        )
        hyp_map = {h.hypothesis_id: h for h in hypotheses}
        held_map = {p.code: p for p in state.holdings}
        watch_stats = {
            "kept": 0,
            "dropped_broken": 0,
            "dropped_runaway": 0,
            "dropped_expired": 0,
            "promoted": 0,
            "regime_muted_strategies": 0,
        }

        bedrock_virtual_hyp = StrategyHypothesis(
            hypothesis_id="BEDROCK_DIRECT",
            observer_mode=next(iter(mode_cfgs.keys()), "pullback_up"),
            track="gentle_mid_long",
            niche="ALL",
            title="基本因子库v1.0直接精排基线",
            conditions=[],
            lifecycle_status="TIER_A",
            bayesian_ledger=BayesianLedger(oos_mean_net_ret=0.010, decay_mean_net_ret=0.010, posterior_lower=0.35),
        )

        # Pre-evaluate strategy regime gates once for today
        eligible_hyps: list[StrategyHypothesis] = []
        strat_gate_cache: dict[str, tuple[float, dict[str, Any]]] = {}
        if self.port_cfg.selection_mode == "strategy_tiered":
            for h in hypotheses:
                if h.lifecycle_status not in ("TIER_A", "TIER_B"):
                    continue
                ok_g, s_sc, rc_g = ranker_op.evaluate_strategy_gate(h, cur_regime, self.surv_cfg)
                if ok_g:
                    eligible_hyps.append(h)
                    strat_gate_cache[h.hypothesis_id] = (s_sc, rc_g)
                else:
                    watch_stats["regime_muted_strategies"] += 1

        # Step 1: Audit existing Pool 3 (WatchPool / Backup Pool)
        healthy_watch: dict[str, WatchlistItem] = {}
        r5_lookup: dict[str, float] = {}
        bcp_lookup: dict[str, float] = {}
        if not p_df.empty:
            for c, r5a, bcp in zip(p_df["code"].to_numpy(), p_df["ret_5d_atr"].to_numpy(), p_df["bar_close_pos"].to_numpy()):
                r5_lookup[str(c)] = float(r5a) if pd.notna(r5a) else 0.0
                bcp_lookup[str(c)] = float(bcp) if pd.notna(bcp) else 0.5

        for wl in state.watchlist:
            if wl.code in held_map:
                continue
            wl.days_watched += 1
            h_obj = bedrock_virtual_hyp if wl.hypothesis_id == "BEDROCK_DIRECT" else hyp_map.get(wl.hypothesis_id)
            bar = bars_today.get(wl.code)

            if h_obj is None or (wl.hypothesis_id != "BEDROCK_DIRECT" and h_obj.lifecycle_status not in ("TIER_A", "TIER_B")):
                pool_history.update_action("WATCH", wl.first_seen_date, wl.code, "BROKEN")
                watch_stats["dropped_broken"] += 1
                continue
            if wl.days_watched > self.port_cfg.watchlist_ttl_days:
                pool_history.update_action("WATCH", wl.first_seen_date, wl.code, "EXPIRED")
                watch_stats["dropped_expired"] += 1
                continue
            if bar is not None and bar[3] > 0:
                cur_c = bar[3]
                if wl.trigger_low_adj > 0 and cur_c < wl.trigger_low_adj:
                    pool_history.update_action("WATCH", wl.first_seen_date, wl.code, "BROKEN")
                    watch_stats["dropped_broken"] += 1
                    continue
                gain_since_trig = (cur_c / wl.trigger_close_adj - 1.0) if wl.trigger_close_adj > 0 else 0.0
                if gain_since_trig > self.port_cfg.watchlist_runaway_gain or r5_lookup.get(wl.code, 0.0) > self.port_cfg.watchlist_runaway_atr:
                    pool_history.update_action("WATCH", wl.first_seen_date, wl.code, "RUNAWAY")
                    watch_stats["dropped_runaway"] += 1
                    continue

            healthy_watch[wl.code] = wl
            watch_stats["kept"] += 1

        # Step 2: Unified cross-sectional Bedrock Stock Expectancy Scores (Gate 2 pool + Watch + Holdings!)
        stock_ev_map: dict[str, tuple[float, dict[str, float]]] = {}
        holding_scores: dict[str, float] = {}
        agg_new: dict[str, dict[str, Any]] = {}
        if not p_df.empty:
            union_rising_mask = np.zeros(len(p_df), dtype=bool)
            mode_rising_dfs: dict[str, pd.DataFrame] = {}
            for mode_id, mcfg in mode_cfgs.items():
                r_mask = filter_rising_mask(p_df, mcfg)
                union_rising_mask |= r_mask
                mode_rising_dfs[mode_id] = p_df.loc[r_mask].reset_index(drop=True)

            extra_codes = set(healthy_watch.keys()) | set(held_map.keys())
            if extra_codes:
                union_rising_mask |= p_df["code"].isin(extra_codes).to_numpy(dtype=bool)
            ref_pool_df = p_df.loc[union_rising_mask].reset_index(drop=True)
            stock_ev_map = ranker_op.compute_cross_sectional_scores(ref_pool_df)
            for h_code in held_map:
                if h_code in stock_ev_map:
                    holding_scores[h_code] = stock_ev_map[h_code][0]

            if self.port_cfg.selection_mode == "bedrock_direct":
                # Baseline A: Direct Bedrock Factor ranking on Gate 2 pool (zero mined rule layer!)
                for mode_id, r_df in mode_rising_dfs.items():
                    if r_df.empty:
                        continue
                    for r_i in range(len(r_df)):
                        row = r_df.iloc[r_i]
                        code = str(row["code"])
                        if code in held_map or code in agg_new:
                            continue
                        cd_until = state.cooldown_until.get(code, "")
                        if cd_until and trade_date <= cd_until:
                            continue
                        adj_f = float(row["cum_adj_factor"])
                        agg_new[code] = {
                            "code": code,
                            "code_name": name_map.get(code, code),
                            "board": str(row["board"]),
                            "industry_name": str(row.get("industry_name", "")),
                            "primary_hyp": bedrock_virtual_hyp,
                            "best_strat_score": 75.0,
                            "best_rc": {"regime_posterior_lower": 0.35, "regime_ev_shrunk": 0.010},
                            "matched_hyps": {"BEDROCK_DIRECT"},
                            "trigger_close_adj": float(row["close"]) * adj_f,
                            "trigger_low_adj": float(row["low"]) * adj_f,
                            "trigger_low_raw": round(float(row["low"]), 2),
                            "source": "NEW_SIGNAL",
                            "first_seen_date": trade_date,
                            "days_watched": 1,
                        }
            elif eligible_hyps:
                for mode_id in mode_cfgs:
                    mode_active = [h for h in eligible_hyps if h.observer_mode == mode_id]
                    r_df = mode_rising_dfs.get(mode_id, pd.DataFrame())
                    if not mode_active or r_df.empty:
                        continue

                    for h in mode_active:
                        hm = h.match_mask(r_df)
                        if not np.any(hm):
                            continue
                        strat_sc, rc = strat_gate_cache[h.hypothesis_id]
                        for r_i in np.flatnonzero(hm):
                            row = r_df.iloc[int(r_i)]
                            code = str(row["code"])
                            if code in held_map:
                                held_map[code].reinforce_count += 1
                                if h.hypothesis_id not in held_map[code].matched_hypotheses:
                                    held_map[code].matched_hypotheses.append(h.hypothesis_id)
                                continue
                            cd_until = state.cooldown_until.get(code, "")
                            if cd_until and trade_date <= cd_until:
                                continue

                            adj_f = float(row["cum_adj_factor"])
                            trig_close_adj = float(row["close"]) * adj_f
                            trig_low_adj = float(row["low"]) * adj_f
                            trig_low_raw = round(float(row["low"]), 2)

                            entry = agg_new.get(code)
                            if entry is None:
                                agg_new[code] = {
                                    "code": code,
                                    "code_name": name_map.get(code, code),
                                    "board": str(row["board"]),
                                    "industry_name": str(row.get("industry_name", "")),
                                    "primary_hyp": h,
                                    "best_strat_score": strat_sc,
                                    "best_rc": rc,
                                    "matched_hyps": {h.hypothesis_id},
                                    "trigger_close_adj": trig_close_adj,
                                    "trigger_low_adj": trig_low_adj,
                                    "trigger_low_raw": trig_low_raw,
                                    "source": "NEW_SIGNAL",
                                    "first_seen_date": trade_date,
                                    "days_watched": 1,
                                }
                            else:
                                entry["matched_hyps"].add(h.hypothesis_id)
                                if strat_sc > entry["best_strat_score"]:
                                    entry["primary_hyp"] = h
                                    entry["best_strat_score"] = strat_sc
                                    entry["best_rc"] = rc

        # Step 3: Merge healthy WatchPool items & compute ExpectancyRankerOp scores
        unified_pool: dict[str, dict[str, Any]] = {}
        for code, info in agg_new.items():
            if code in healthy_watch:
                old_wl = healthy_watch[code]
                info["matched_hyps"].update(old_wl.matched_hypotheses)
                info["first_seen_date"] = old_wl.first_seen_date
                info["days_watched"] = old_wl.days_watched
            h_p: StrategyHypothesis = info["primary_hyp"]
            stock_sc, fac_bd = stock_ev_map.get(code, (50.0, {}))
            if self.port_cfg.selection_mode == "bedrock_direct":
                final_sc = round(float(stock_sc), 2)
                full_bd = {
                    "primary_tier": "TIER_A",
                    "strat_score": 75.0,
                    "stock_ev_score": round(float(stock_sc), 1),
                    "resonance_bonus": 0.0,
                    "oos_ev_pct": 1.0,
                    "regime_ev_pct": 1.0,
                    "factors_pct": dict(fac_bd),
                }
            else:
                final_sc, full_bd = ranker_op.combine_scores(
                    strat_score=info["best_strat_score"],
                    stock_ev_score=stock_sc,
                    resonance_count=len(info["matched_hyps"]),
                    primary_tier=h_p.lifecycle_status,
                    factor_breakdown=fac_bd,
                    oos_ev=h_p.bayesian_ledger.oos_mean_net_ret,
                    regime_ev=float(info["best_rc"].get("regime_ev_shrunk", h_p.bayesian_ledger.decay_mean_net_ret)),
                )
            info["final_score"] = final_sc
            info["score_breakdown"] = full_bd
            unified_pool[code] = info

        for code, wl in healthy_watch.items():
            if code in unified_pool:
                continue
            cd_until = state.cooldown_until.get(code, "")
            if cd_until and trade_date <= cd_until:
                continue
            if self.port_cfg.selection_mode == "bedrock_direct":
                h_obj = bedrock_virtual_hyp
                strat_sc_now, rc_now = 75.0, {"regime_posterior_lower": 0.35, "regime_ev_shrunk": 0.010}
            else:
                gate_entry = strat_gate_cache.get(wl.hypothesis_id)
                if gate_entry is None:
                    continue
                strat_sc_now, rc_now = gate_entry
                h_obj = hyp_map[wl.hypothesis_id]

            bar = bars_today.get(code)
            cur_c = bar[3] if (bar is not None and bar[3] > 0) else wl.trigger_close_adj
            stock_sc, fac_bd = stock_ev_map.get(code, (50.0, {}))
            if self.port_cfg.selection_mode == "bedrock_direct":
                final_sc = round(float(stock_sc), 2)
                full_bd = {"primary_tier": "TIER_A", "strat_score": 75.0, "stock_ev_score": round(float(stock_sc), 1), "factors_pct": dict(fac_bd)}
            else:
                final_sc, full_bd = ranker_op.combine_scores(
                    strat_score=strat_sc_now,
                    stock_ev_score=stock_sc,
                    resonance_count=max(1, len(wl.matched_hypotheses)),
                    primary_tier=h_obj.lifecycle_status,
                    factor_breakdown=fac_bd,
                    oos_ev=h_obj.bayesian_ledger.oos_mean_net_ret,
                    regime_ev=float(rc_now.get("regime_ev_shrunk", h_obj.bayesian_ledger.decay_mean_net_ret)),
                )

            strong_continuation = (
                wl.trigger_close_adj > 0
                and cur_c >= wl.trigger_close_adj * 0.995
                and bcp_lookup.get(code, 0.0) >= 0.55
            )
            unified_pool[code] = {
                "code": code,
                "code_name": wl.code_name,
                "board": wl.board,
                "industry_name": wl.industry_name,
                "primary_hyp": h_obj,
                "best_strat_score": strat_sc_now,
                "best_rc": rc_now,
                "matched_hyps": set(wl.matched_hypotheses or [wl.hypothesis_id]),
                "trigger_close_adj": cur_c,
                "trigger_low_adj": wl.trigger_low_adj,
                "trigger_low_raw": wl.trigger_low_raw,
                "source": "WATCH_PROMOTED" if strong_continuation else "WATCH_HOLD_ONLY",
                "first_seen_date": wl.first_seen_date,
                "days_watched": wl.days_watched,
                "final_score": final_sc if strong_continuation else round(final_sc * 0.90, 2),
                "score_breakdown": full_bd,
            }

        # Step 4: Strategy-Dispersed 4-7 ReadyBuyPool (COMPLETELY decoupled from HoldingPool slots!)
        min_ready_sc = (
            self.ranker_cfg.min_ready_score_defensive
            if cur_regime == "DEFENSIVE"
            else self.ranker_cfg.min_ready_score_normal
        )
        ready_eligible = [
            v
            for v in unified_pool.values()
            if v["source"] != "WATCH_HOLD_ONLY" and v["final_score"] >= min_ready_sc
        ]
        chosen_ready_infos = ranker_op.select_dispersed_ready_buy(
            ready_eligible,
            target_min=self.port_cfg.ready_buy_min_size,
            target_max=self.port_cfg.ready_buy_max_size,
        )
        chosen_ready_codes = {x["code"] for x in chosen_ready_infos}

        new_ready_pool: list[ReadyBuyItem] = []
        for info in chosen_ready_infos:
            h: StrategyHypothesis = info["primary_hyp"]
            max_gap = self.port_cfg.max_open_gap_main if info["board"] == "MAIN" else self.port_cfg.max_open_gap_growth
            item = ReadyBuyItem(
                code=info["code"],
                code_name=info["code_name"],
                board=info["board"],
                industry_name=info["industry_name"],
                primary_hypothesis_id=h.hypothesis_id,
                primary_title=h.title,
                track=h.track,
                observer_mode=h.observer_mode,
                matched_hypotheses=sorted(info["matched_hyps"]),
                resonance_count=len(info["matched_hyps"]),
                trigger_date=trade_date,
                source=info["source"],
                trigger_close_adj=round(float(info["trigger_close_adj"]), 5),
                trigger_low_adj=round(float(info["trigger_low_adj"]), 5),
                trigger_low_raw=round(float(info["trigger_low_raw"]), 2),
                score=info["final_score"],
                confidence_lower=float(info["best_rc"].get("regime_posterior_lower", h.bayesian_ledger.posterior_lower)),
                expected_net_ret=h.bayesian_ledger.oos_mean_net_ret,
                min_open_gap=self.port_cfg.min_open_gap,
                max_open_gap=max_gap,
                primary_tier=h.lifecycle_status,
                pick_role=str(info.get("pick_role", "PRIMARY")),
                score_breakdown=info.get("score_breakdown", {}),
            )
            new_ready_pool.append(item)
            if info["source"] == "WATCH_PROMOTED":
                pool_history.update_action("WATCH", info["first_seen_date"], info["code"], "PROMOTED_TO_READY")
                watch_stats["promoted"] += 1

        # Remaining items compete for Pool 3 (WatchPool / Backup Pool <= 20) with per-strategy dispersion cap!
        watch_candidates = [v for v in unified_pool.values() if v["code"] not in chosen_ready_codes]
        watch_candidates.sort(key=lambda x: x["final_score"], reverse=True)
        new_watch_pool: list[WatchlistItem] = []
        watch_strat_cnt: dict[str, int] = {}
        selected_watch_codes: set[str] = set()
        for info in watch_candidates:
            if len(new_watch_pool) >= self.port_cfg.watchlist_max_size:
                break
            h = info["primary_hyp"]
            if self.port_cfg.selection_mode == "strategy_tiered":
                cap = self.ranker_cfg.watch_tier_a_cap if h.lifecycle_status == "TIER_A" else self.ranker_cfg.watch_tier_b_cap
                if watch_strat_cnt.get(h.hypothesis_id, 0) >= cap:
                    continue
            watch_strat_cnt[h.hypothesis_id] = watch_strat_cnt.get(h.hypothesis_id, 0) + 1
            selected_watch_codes.add(info["code"])
            w_item = WatchlistItem(
                code=info["code"],
                code_name=info["code_name"],
                board=info["board"],
                industry_name=info["industry_name"],
                hypothesis_id=h.hypothesis_id,
                primary_title=h.title,
                track=h.track,
                observer_mode=h.observer_mode,
                matched_hypotheses=sorted(info["matched_hyps"]),
                resonance_count=len(info["matched_hyps"]),
                first_seen_date=info["first_seen_date"],
                last_seen_date=trade_date,
                trigger_close_adj=round(float(info["trigger_close_adj"]), 5),
                trigger_low_adj=round(float(info["trigger_low_adj"]), 5),
                trigger_low_raw=round(float(info["trigger_low_raw"]), 2),
                score=info["final_score"],
                confidence_lower=float(info["best_rc"].get("regime_posterior_lower", h.bayesian_ledger.posterior_lower)),
                expected_net_ret=h.bayesian_ledger.oos_mean_net_ret,
                days_watched=info["days_watched"],
                primary_tier=h.lifecycle_status,
                score_breakdown=info.get("score_breakdown", {}),
            )
            new_watch_pool.append(w_item)
            if info["first_seen_date"] == trade_date:
                pool_history.record_watch_new(trade_date, w_item, cur_regime)

        for evicted in watch_candidates:
            if evicted["code"] in healthy_watch and evicted["code"] not in selected_watch_codes:
                pool_history.update_action("WATCH", evicted["first_seen_date"], evicted["code"], "EVICTED")

        pool_history.record_ready_buy(trade_date, new_ready_pool, cur_regime)
        return new_ready_pool, new_watch_pool, watch_stats, holding_scores

    def run_walkforward(
        self,
        start_date: str,
        end_date: str,
        repository: HypothesisRepository,
        shadow_store: ShadowLedgerStore,
        modes: list[ObserverModeConfig] | None = None,
        remine_months: int = 0,
        remine_lookback_years: int = 3,
        reset_before_run: bool = True,
        write_outputs: bool = True,
    ) -> dict[str, Any]:
        """End-to-end chronological MVP v0.4 walk-forward with Gate 1 Macro Cap + 4-7 ReadyBuy + HoldingReviewOp."""
        mode_list = modes or [DEFAULT_PULLBACK_UP_CONFIG, DEFAULT_TREND_10D_CONFIG]
        mode_cfgs = {m.mode_id: m for m in mode_list}

        hypotheses = repository.load()
        if not hypotheses and self.port_cfg.selection_mode == "strategy_tiered":
            raise ValueError(f"Empty HypothesisRepository at {repository.path}; run `stock-sd mvp-mine` first.")

        pool_history = PoolHistoryStore(self.data_root / "mvp" / "pool_history_ledger.parquet")
        if reset_before_run:
            shadow_store.records.clear()
            shadow_store._latest_idx.clear()
            shadow_store._active_indices.clear()
            shadow_store._date_ord.clear()
            shadow_store._next_ord = 0
            pool_history.clear()
            for h in hypotheses:
                p0 = h.bayesian_ledger.prior_p0
                pm = h.bayesian_ledger.prior_m
                h.lifecycle_status = "TIER_C"
                h.retired_until = ""
                h.trajectory_law = None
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
            pool_history.load()

        logger.info("Loading walk-forward panel strictly in [%s .. %s]...", start_date, end_date)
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

        macro_df, mkt_df, sec_df = self.observer._load_context_tables(start_date, end_date)
        name_map = {str(c): str(n) for c, n in zip(sec_df["code"], sec_df["code_name"])}
        bar_join_cols = ["code", "date", "open", "high", "low", "close", "cum_adj_factor", "pct_chg", "ret_5d", "ret_10d", "is_one_word_limit_up", "is_limit_down_close"]
        panel = (
            fac_df.merge(bars_win[bar_join_cols], on=["code", "date"], how="inner")
            .merge(mkt_df, on="date", how="left")
            .merge(macro_df, on="date", how="left")
        )
        del fac_df
        ctx_by_date: dict[str, dict[str, Any]] = {}
        ctx_df = mkt_df.merge(macro_df, on="date", how="left")
        for _, crow in ctx_df.iterrows():
            ctx_by_date[str(crow["date"])] = crow.to_dict()

        adj = bars_win["cum_adj_factor"].to_numpy(dtype=np.float64)
        bars_win["_ao"] = bars_win["open"].to_numpy(dtype=np.float64) * adj
        bars_win["_ah"] = bars_win["high"].to_numpy(dtype=np.float64) * adj
        bars_win["_al"] = bars_win["low"].to_numpy(dtype=np.float64) * adj
        bars_win["_ac"] = bars_win["close"].to_numpy(dtype=np.float64) * adj

        bars_by_date = {d: g for d, g in bars_win.groupby("date", sort=True)}
        panel_by_date = {d: g for d, g in panel.groupby("date", sort=True)}
        trading_dates = sorted(bars_by_date.keys())
        weekly_eval_dates = compute_weekly_eval_dates(trading_dates)
        ranker_op = ExpectancyRankerOp(
            cfg=self.ranker_cfg,
            dormant_factors=self.factor_health_store.dormant_or_deprecated_factors(),
        )
        all_transitions: list[dict[str, Any]] = []
        hs300_map = self._load_hs300_series(start_date, end_date)
        hs300_base = next((hs300_map[d] for d in trading_dates if d in hs300_map and hs300_map[d] > 0), 1.0)

        state = PortfolioState(
            as_of_date=trading_dates[0],
            max_slots=self.port_cfg.max_slots,
            cash=self.port_cfg.initial_capital,
            nav=self.port_cfg.initial_capital,
        )
        last_close_adj: dict[str, float] = {}
        closed_trades: list[dict[str, Any]] = []
        equity_rows: list[dict[str, Any]] = []
        skipped_entries = {"open_gap_too_high": 0, "open_gap_breakdown": 0, "unbuyable": 0, "unselected_slot_full": 0}
        remine_events: list[dict[str, Any]] = []
        watch_promotions_total = 0
        last_remine_ym = start_date[:7]

        miner = HypothesisMinerOp(
            self.data_cfg,
            miner_cfg=HypothesisMinerConfig(modes=mode_list, max_rules_per_niche=3),
        )

        logger.info(
            "Running MVP v0.2 4-pool walk-forward across %d trading days (slots=%d, ready=%d, watch=%d, remine=%dm)...",
            len(trading_dates),
            self.port_cfg.max_slots,
            self.port_cfg.ready_buy_max_size,
            self.port_cfg.watchlist_max_size,
            remine_months,
        )

        for d in trading_dates:
            state.as_of_date = d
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
            for c, tup in bars_today.items():
                if tup[3] > 0.0:
                    last_close_adj[c] = tup[3]

            p_df = panel_by_date.get(d, pd.DataFrame())
            fac_today: dict[str, tuple[float, float, float, float]] = {}
            if not p_df.empty:
                for c, u, v, bcp, t5 in zip(
                    p_df["code"].to_numpy(),
                    p_df["upper_shadow_pressure"].to_numpy(),
                    p_df["vol_ratio_20d"].to_numpy(),
                    p_df["bar_close_pos"].to_numpy(),
                    p_df["turn_level_5d"].to_numpy(),
                ):
                    fac_today[str(c)] = (
                        float(u) if pd.notna(u) else np.nan,
                        float(v) if pd.notna(v) else np.nan,
                        float(bcp) if pd.notna(bcp) else np.nan,
                        float(t5) if pd.notna(t5) else np.nan,
                    )

            hyp_map = {h.hypothesis_id: h for h in hypotheses}

            # =================================================================
            # PHASE A (09:25 Open): Pool 1 Sells -> Intraday Hard Stop -> Pool 2 ReadyBuy Execution (then clear!)
            # =================================================================
            remaining_holdings: list[HoldingPosition] = []
            for pos in state.holdings:
                bar = bars_today.get(pos.code)
                if bar is None:
                    remaining_holdings.append(pos)
                    continue
                ao, ah, al, ac, is_susp, _olu, _owlu, is_old, is_owld = bar
                if is_susp or ao <= 0.0:
                    remaining_holdings.append(pos)
                    continue

                if pos.pending_exit:
                    if is_owld:
                        remaining_holdings.append(pos)
                        continue
                    sell_px = ac if is_old else ao
                    proceeds = pos.shares * sell_px * (1.0 - self.port_cfg.one_side_cost)
                    state.cash += proceeds
                    net_r = proceeds / pos.cost_basis - 1.0
                    closed_trades.append(
                        {
                            "code": pos.code,
                            "code_name": pos.code_name,
                            "hypothesis_id": pos.hypothesis_id,
                            "track": pos.track,
                            "resonance_count": max(1, len(pos.matched_hypotheses)),
                            "trigger_date": pos.trigger_date,
                            "entry_date": pos.entry_date,
                            "exit_date": d,
                            "hold_days": pos.hold_days,
                            "net_ret": round(float(net_r), 5),
                            "pnl": round(float(proceeds - pos.cost_basis), 2),
                            "exit_reason": pos.pending_exit_reason,
                        }
                    )
                    state.cooldown_until[pos.code] = _add_cal_days(d, self.port_cfg.cooldown_calendar_days)
                    continue

                # Intraday crash stop-loss protection (calibrated 4xATR20 crash stop; normal 3xATR20 confirmed at EOD!)
                h_obj = hyp_map.get(pos.hypothesis_id)
                law = h_obj.trajectory_law if (h_obj and h_obj.trajectory_law) else TrajectoryLawOp.default_law(pos.track, d)
                _eod_sl, crash_sl = TrajectoryLawOp.resolve_stop_thresholds(law, atr20_pct=pos.entry_atr20_pct)
                hard_stop_px = pos.entry_price_adj * (1.0 - crash_sl)
                if pos.entry_date < d and al <= hard_stop_px:
                    if is_owld:
                        pos.pending_exit = True
                        pos.pending_exit_reason = "HARD_STOP_INTRADAY"
                        remaining_holdings.append(pos)
                        continue
                    sell_px = min(ao, hard_stop_px)
                    proceeds = pos.shares * sell_px * (1.0 - self.port_cfg.one_side_cost)
                    state.cash += proceeds
                    net_r = proceeds / pos.cost_basis - 1.0
                    closed_trades.append(
                        {
                            "code": pos.code,
                            "code_name": pos.code_name,
                            "hypothesis_id": pos.hypothesis_id,
                            "track": pos.track,
                            "resonance_count": max(1, len(pos.matched_hypotheses)),
                            "trigger_date": pos.trigger_date,
                            "entry_date": pos.entry_date,
                            "exit_date": d,
                            "hold_days": pos.hold_days + 1,
                            "net_ret": round(float(net_r), 5),
                            "pnl": round(float(proceeds - pos.cost_basis), 2),
                            "exit_reason": "HARD_STOP_INTRADAY",
                        }
                    )
                    state.cooldown_until[pos.code] = _add_cal_days(d, self.port_cfg.cooldown_calendar_days)
                    continue

                remaining_holdings.append(pos)
            state.holdings = remaining_holdings

            # Execute Pool 2 (ReadyBuyPool 4-7 stocks) sequentially obeying Gate 1 Macro Target Slots -> then CLEAR Pool 2!
            held_codes = {p.code for p in state.holdings}
            prev_gate_slots = (
                int(state.macro_gate.get("max_auto_slots", self.port_cfg.max_slots))
                if (self.port_cfg.enable_macro_gate and state.macro_gate)
                else self.port_cfg.max_slots
            )
            prev_gate_allow = (
                bool(state.macro_gate.get("allow_new_auto_entries", True))
                if (self.port_cfg.enable_macro_gate and state.macro_gate)
                else True
            )
            atr_today_map: dict[str, float] = {}
            if not p_df.empty and "atr20_pct" in p_df.columns:
                for c, av in zip(p_df["code"].to_numpy(), p_df["atr20_pct"].to_numpy()):
                    if pd.notna(av) and np.isfinite(av):
                        atr_today_map[str(c)] = float(av)

            bought_today = 0
            for order in state.ready_buy_pool:
                if (not prev_gate_allow) or len(state.holdings) >= prev_gate_slots or bought_today >= self.port_cfg.max_new_entries_per_day:
                    pool_history.update_action("READY_BUY", order.trigger_date, order.code, "UNSELECTED")
                    skipped_entries["unselected_slot_full"] += 1
                    continue
                if order.code in held_codes:
                    pool_history.update_action("READY_BUY", order.trigger_date, order.code, "UNSELECTED")
                    continue
                bar = bars_today.get(order.code)
                if bar is None:
                    pool_history.update_action("READY_BUY", order.trigger_date, order.code, "UNBUYABLE")
                    skipped_entries["unbuyable"] += 1
                    continue
                ao, ah, _al, _ac, is_susp, is_olu, is_owlu, _old, _owld = bar
                if is_susp or is_olu or is_owlu or ao <= 0.0:
                    pool_history.update_action("READY_BUY", order.trigger_date, order.code, "UNBUYABLE")
                    skipped_entries["unbuyable"] += 1
                    continue

                open_gap = (ao / order.trigger_close_adj - 1.0) if order.trigger_close_adj > 0 else 0.0
                if open_gap > order.max_open_gap:
                    pool_history.update_action("READY_BUY", order.trigger_date, order.code, "GUARD_REJECTED_HIGH")
                    skipped_entries["open_gap_too_high"] += 1
                    continue
                if open_gap < order.min_open_gap or (order.trigger_low_adj > 0 and ao < order.trigger_low_adj):
                    pool_history.update_action("READY_BUY", order.trigger_date, order.code, "GUARD_REJECTED_LOW")
                    skipped_entries["open_gap_breakdown"] += 1
                    continue

                slot_target = state.nav / self.port_cfg.max_slots
                budget = min(state.cash, slot_target)
                if budget < self.port_cfg.initial_capital * 0.05:
                    pool_history.update_action("READY_BUY", order.trigger_date, order.code, "UNSELECTED")
                    skipped_entries["unselected_slot_full"] += 1
                    continue

                eff_buy_px = ao * (1.0 + self.port_cfg.one_side_cost)
                shares = budget / eff_buy_px
                state.cash -= budget
                h_obj = hyp_map.get(order.primary_hypothesis_id)
                law = h_obj.trajectory_law if (h_obj and h_obj.trajectory_law) else TrajectoryLawOp.default_law(order.track, d)
                entry_atr = atr_today_map.get(order.code, 0.032)
                eod_sl_init, _ = TrajectoryLawOp.resolve_stop_thresholds(law, atr20_pct=entry_atr)
                state.holdings.append(
                    HoldingPosition(
                        code=order.code,
                        code_name=order.code_name,
                        hypothesis_id=order.primary_hypothesis_id,
                        track=order.track,
                        trigger_date=order.trigger_date,
                        entry_date=d,
                        entry_price_adj=float(ao),
                        shares=float(shares),
                        cost_basis=float(budget),
                        trigger_low_adj=float(order.trigger_low_adj),
                        peak_price_adj=float(max(ao, ah)),
                        matched_hypotheses=list(order.matched_hypotheses),
                        hold_days=0,
                        current_stop_ret=-eod_sl_init,
                        entry_atr20_pct=entry_atr,
                    )
                )
                held_codes.add(order.code)
                bought_today += 1
                pool_history.update_action("READY_BUY", order.trigger_date, order.code, "BOUGHT")
                key = (order.primary_hypothesis_id, order.code)
                s_idx = shadow_store._latest_idx.get(key)
                if s_idx is not None:
                    shadow_store.records[s_idx].traded_in_portfolio = True

            # Pool 2 is strictly cleared after 09:25 execution
            state.ready_buy_pool = []

            # =================================================================
            # PHASE B (15:10 Close): Pool 4 StrategyTestPool + Weekly Tier Metabolism + PoolHistoryStore Verification
            # =================================================================
            step_b = self.survival_op.step_single_day(
                d,
                bars_today,
                p_df,
                hypotheses,
                shadow_store,
                mode_cfgs,
                fac_today=fac_today,
                is_weekly_eval=(d in weekly_eval_dates),
            )
            all_transitions.extend(step_b["transitions"])
            pool_history.advance_verification(d, bars_today, fac_today=fac_today)

            # Dual-window periodic rolling re-mining (3y base + 9m recent short-term window, strictly <= d!)
            if remine_months > 0:
                cur_ym = d[:7]
                months_diff = (int(cur_ym[:4]) - int(last_remine_ym[:4])) * 12 + (int(cur_ym[5:7]) - int(last_remine_ym[5:7]))
                if months_diff >= remine_months:
                    sig_map = {h.canonical_signature(): h for h in hypotheses}
                    added_now = 0
                    blocked_anti = 0
                    for _label, days_back in [("base_3y", 365 * remine_lookback_years), ("short_9m", 275)]:
                        win_start = max("2016-01-01", (datetime.strptime(d, "%Y-%m-%d") - timedelta(days=days_back)).strftime("%Y-%m-%d"))
                        mine_res = miner.mine_window(
                            start_date=win_start,
                            as_of_date=d,
                            repository=None,
                            factor_health_store=self.factor_health_store,
                        )
                        for nh in mine_res["hypotheses"]:
                            sig = nh.canonical_signature()
                            prev = sig_map.get(sig)
                            if prev is not None:
                                if prev.lifecycle_status == "RETIRED" and (not prev.retired_until or d <= prev.retired_until):
                                    blocked_anti += 1
                                continue
                            hypotheses.append(nh)
                            sig_map[sig] = nh
                            added_now += 1
                    remine_events.append({"date": d, "added_candidates": added_now, "blocked_anti_patterns": blocked_anti})
                    last_remine_ym = cur_ym

            hyp_map = {h.hypothesis_id: h for h in hypotheses}

            # =================================================================
            # PHASE C (15:10 Close): Pool 1 EOD Holding Check + Pool 2/3 Refresh
            # =================================================================
            holdings_val = 0.0
            for pos in state.holdings:
                bar = bars_today.get(pos.code)
                cur_px = bar[3] if (bar is not None and bar[3] > 0.0) else last_close_adj.get(pos.code, pos.entry_price_adj)
                holdings_val += pos.shares * cur_px

                if pos.entry_date < d and not pos.pending_exit and bar is not None and not bar[4]:
                    h_obj = hyp_map.get(pos.hypothesis_id)
                    h_status = h_obj.lifecycle_status if h_obj else "TIER_C"
                    law = h_obj.trajectory_law if (h_obj and h_obj.trajectory_law) else TrajectoryLawOp.default_law(pos.track, d)
                    usp, vr20, bcp, t5 = fac_today.get(pos.code, (np.nan, np.nan, np.nan, np.nan))
                    should_exit, reason = TrajectoryLawOp.evaluate_holding_eod(
                        pos=pos,
                        adj_high=bar[1],
                        adj_close=bar[3],
                        upper_shadow_pressure=usp,
                        vol_ratio_20d=vr20,
                        bar_close_pos=bcp,
                        turn_level_5d=t5,
                        law=law,
                        hyp_status=h_status,
                    )
                    if should_exit:
                        pos.pending_exit = True
                        pos.pending_exit_reason = reason

            state.nav = state.cash + holdings_val
            exposure = holdings_val / state.nav if state.nav > 0 else 0.0
            cur_regime = str(p_df["regime_state"].iloc[0]) if (not p_df.empty and "regime_state" in p_df.columns) else ""
            active_hyps = [h for h in hypotheses if h.lifecycle_status in ("TIER_A", "TIER_B")]

            for ah in active_hyps:
                if ah.trajectory_law is None or ah.trajectory_law.sample_waves + 20 <= ah.bayesian_ledger.oos_n:
                    ah.trajectory_law = TrajectoryLawOp.fit_law(ah, shadow_store.records, as_of_date=d)

            hs300_val = hs300_map.get(d, np.nan)
            equity_rows.append(
                {
                    "date": d,
                    "nav": round(float(state.nav), 2),
                    "cash": round(float(state.cash), 2),
                    "holdings_val": round(float(holdings_val), 2),
                    "n_holdings": len(state.holdings),
                    "exposure_pct": round(float(exposure), 4),
                    "regime_state": cur_regime,
                    "active_hyp_count": len(active_hyps),
                    "hs300_nav": round(float(self.port_cfg.initial_capital * (hs300_val / hs300_base)), 2) if np.isfinite(hs300_val) else np.nan,
                }
            )

            # Gate 1: Evaluate L1 Macro + L2 Market Target Exposure (decoupled from ReadyBuyPool!)
            gate_dec = MacroPositionGateOp.evaluate(d, ctx_by_date.get(d), max_slots=self.port_cfg.max_slots)
            state.macro_gate = gate_dec.to_dict()

            # Refresh Pool 2 (4-7 Dispersed ReadyBuyPool) & Pool 3 (WatchPool <= 20)
            new_ready, new_watch, w_st, holding_scores = self._build_next_day_pools(
                trade_date=d,
                p_df=p_df,
                bars_today=bars_today,
                state=state,
                hypotheses=hypotheses,
                mode_cfgs=mode_cfgs,
                name_map=name_map,
                pool_history=pool_history,
                ranker=ranker_op,
            )
            state.ready_buy_pool = new_ready
            state.watchlist = new_watch
            watch_promotions_total += w_st["promoted"]

            # Rule 1: Dynamic HoldingReviewOp (expectation drift & opportunity-cost switch vs ReadyBuy #1!)
            reviews = self.review_op.review_holdings(
                trade_date=d,
                holdings=state.holdings,
                bars_today=bars_today,
                day_panel=p_df,
                holding_scores=holding_scores,
                ready_buy_pool=new_ready,
            )
            state.holding_reviews = reviews
            if self.port_cfg.enable_auto_switch:
                rev_map = {rv.code: rv for rv in reviews}
                for pos in state.holdings:
                    rv = rev_map.get(pos.code)
                    if (
                        rv is not None
                        and not pos.pending_exit
                        and rv.status == "SUGGEST_SWITCH"
                        and rv.holding_score <= self.review_op.cfg.auto_switch_holding_max_score
                        and rv.score_gap >= self.review_op.cfg.auto_switch_gap_min
                    ):
                        pos.pending_exit = True
                        pos.pending_exit_reason = "OPPORTUNITY_SWITCH"

        eq_df = pd.DataFrame(equity_rows)
        trades_df = pd.DataFrame(closed_trades)
        metrics = self._compute_performance_metrics(eq_df, trades_df, start_date, end_date)
        metrics["skipped_entry_guards"] = skipped_entries
        metrics["watch_promotions_total"] = watch_promotions_total
        metrics["remine_events"] = remine_events
        metrics["final_pool_counts"] = {
            "holdings": len(state.holdings),
            "ready_buy_pool": len(state.ready_buy_pool),
            "watch_pool": len(state.watchlist),
        }
        metrics["shadow_ledger_summary"] = shadow_store.summary_counts()
        metrics["hypothesis_status_counts"] = HypothesisRepository._count_statuses(hypotheses)
        metrics["tier_transitions_count"] = len(all_transitions)
        metrics["recent_tier_transitions"] = all_transitions[-25:]
        metrics["pool_history_review"] = {
            "READY_BUY": pool_history.summarize_review("READY_BUY"),
            "WATCH": pool_history.summarize_review("WATCH"),
        }

        if write_outputs:
            mvp_dir = self.data_root / "mvp"
            mvp_dir.mkdir(parents=True, exist_ok=True)
            repository.save(hypotheses, meta={"last_walkforward": f"{start_date} .. {end_date}", "version": "v0.4"})
            shadow_store.save()
            pool_history.save()
            eq_df.to_parquet(mvp_dir / "portfolio_equity_curve.parquet", index=False)
            trades_df.to_parquet(mvp_dir / "portfolio_trades.parquet", index=False)
            with open(mvp_dir / "portfolio_state.json", "w", encoding="utf-8") as f:
                json.dump(state.to_dict(), f, ensure_ascii=False, indent=2)
            with open(mvp_dir / "walkforward_report_latest.json", "w", encoding="utf-8") as f:
                json.dump(metrics, f, ensure_ascii=False, indent=2)

            report_md = self._render_walkforward_markdown(metrics, trades_df, hypotheses)
            md_path = self.repo_root / "docs" / f"MVP_WALKFORWARD_{start_date[:4]}_{end_date[:4]}.md"
            with open(md_path, "w", encoding="utf-8") as f:
                f.write(report_md)
            logger.info("Saved MVP v0.2 walk-forward report to %s", md_path)

        return metrics

    def run_daily_cockpit(
        self,
        trade_date: str,
        repository: HypothesisRepository,
        shadow_store: ShadowLedgerStore,
        portfolio_state_path: Path | None = None,
        modes: list[ObserverModeConfig] | None = None,
        persist_state: bool = True,
    ) -> dict[str, Any]:
        """Fast 15:10 post-close 4-pool daily cockpit strictly using <= trade_date data."""
        mode_list = modes or [DEFAULT_PULLBACK_UP_CONFIG, DEFAULT_TREND_10D_CONFIG]
        mode_cfgs = {m.mode_id: m for m in mode_list}

        hypotheses = repository.load()
        shadow_store.load()
        pool_history = PoolHistoryStore(self.data_root / "mvp" / "pool_history_ledger.parquet")
        pool_history.load()

        p_path = portfolio_state_path or (self.data_root / "mvp" / "portfolio_state.json")
        if p_path.exists():
            with open(p_path, "r", encoding="utf-8") as f:
                state = PortfolioState.from_dict(json.load(f))
        else:
            state = PortfolioState(as_of_date=trade_date, max_slots=self.port_cfg.max_slots, cash=self.port_cfg.initial_capital, nav=self.port_cfg.initial_capital)

        bars_all = self.observer._load_bars_with_obs_returns(trade_date, trade_date)
        bars_day = bars_all.loc[bars_all["date"] == trade_date].copy()
        if bars_day.empty:
            raise ValueError(f"No trading bar data found for trade_date={trade_date}")

        fac_files = self.observer._factor_files_for_range(trade_date, trade_date)
        con = duckdb.connect(":memory:")
        fac_day = con.execute(
            f"SELECT * FROM read_parquet({fac_files}) WHERE CAST(date AS DATE) = DATE '{trade_date}'"
        ).df()
        con.close()
        fac_day["date"] = pd.to_datetime(fac_day["date"]).dt.strftime("%Y-%m-%d")

        macro_df, mkt_df, sec_df = self.observer._load_context_tables(trade_date, trade_date)
        name_map = {str(c): str(n) for c, n in zip(sec_df["code"], sec_df["code_name"])}
        bar_cols = ["code", "date", "open", "high", "low", "close", "cum_adj_factor", "pct_chg", "ret_5d", "ret_10d", "is_one_word_limit_up", "is_limit_down_close"]
        day_panel = (
            fac_day.merge(bars_day[bar_cols], on=["code", "date"], how="inner")
            .merge(mkt_df, on="date", how="left")
            .merge(macro_df, on="date", how="left")
        )
        ctx_row = mkt_df.merge(macro_df, on="date", how="left").iloc[0].to_dict() if not mkt_df.empty else {}
        gate_dec = MacroPositionGateOp.evaluate(trade_date, ctx_row, max_slots=state.max_slots)
        state.macro_gate = gate_dec.to_dict()

        adj = bars_day["cum_adj_factor"].to_numpy(dtype=np.float64)
        bars_today = {
            str(c): (
                float(o * a), float(h * a), float(l * a), float(cl * a),
                bool(su), bool(olu), bool(owlu), bool(old), bool(owld),
            )
            for c, o, h, l, cl, a, su, olu, owlu, old, owld in zip(
                bars_day["code"].to_numpy(),
                bars_day["open"].to_numpy(),
                bars_day["high"].to_numpy(),
                bars_day["low"].to_numpy(),
                bars_day["close"].to_numpy(),
                adj,
                bars_day["is_suspended"].fillna(False).to_numpy(dtype=bool),
                bars_day["is_open_limit_up"].fillna(False).to_numpy(dtype=bool),
                bars_day["is_one_word_limit_up"].fillna(False).to_numpy(dtype=bool),
                bars_day["is_open_limit_down"].fillna(False).to_numpy(dtype=bool),
                bars_day["is_one_word_limit_down"].fillna(False).to_numpy(dtype=bool),
            )
        }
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

        step_info = self.survival_op.step_single_day(trade_date, bars_today, day_panel, hypotheses, shadow_store, mode_cfgs, fac_today=fac_today)
        pool_history.advance_verification(trade_date, bars_today, fac_today=fac_today)

        cur_regime = str(day_panel["regime_state"].iloc[0]) if (not day_panel.empty and "regime_state" in day_panel.columns) else "UNKNOWN"
        hyp_map = {h.hypothesis_id: h for h in hypotheses}
        active_hyps = [h for h in hypotheses if h.lifecycle_status in ("TIER_A", "TIER_B")]

        # Pool 1: Exit cards for existing holdings
        exit_cards: list[DecisionCard] = []
        for pos in state.holdings:
            bar = bars_today.get(pos.code)
            if bar is None or bar[4] or pos.entry_date >= trade_date:
                continue
            h_obj = hyp_map.get(pos.hypothesis_id)
            law = h_obj.trajectory_law if (h_obj and h_obj.trajectory_law) else TrajectoryLawOp.default_law(pos.track, trade_date)
            usp, vr20, bcp, t5 = fac_today.get(pos.code, (np.nan, np.nan, np.nan, np.nan))
            should_exit, reason = TrajectoryLawOp.evaluate_holding_eod(
                pos=pos,
                adj_high=bar[1],
                adj_close=bar[3],
                upper_shadow_pressure=usp,
                vol_ratio_20d=vr20,
                bar_close_pos=bcp,
                turn_level_5d=t5,
                law=law,
                hyp_status=h_obj.lifecycle_status if h_obj else "TIER_C",
            )
            if should_exit:
                pos.pending_exit = True
                pos.pending_exit_reason = reason
                exit_cards.append(
                    DecisionCard(
                        trade_date=trade_date,
                        action="EXIT_NEXT_OPEN",
                        code=pos.code,
                        code_name=pos.code_name,
                        hypothesis_id=pos.hypothesis_id,
                        track=pos.track,
                        reason=f"{reason} (hold={pos.hold_days}d, ret={(bar[3]/pos.entry_price_adj - 1)*100:+.2f}%)",
                    )
                )

        # Refresh Pool 2 (4-7 Dispersed ReadyBuy) & Pool 3 (Watch <=20) + Rule 1 HoldingReviewOp
        new_ready, new_watch, w_st, holding_scores = self._build_next_day_pools(
            trade_date=trade_date,
            p_df=day_panel,
            bars_today=bars_today,
            state=state,
            hypotheses=hypotheses,
            mode_cfgs=mode_cfgs,
            name_map=name_map,
            pool_history=pool_history,
        )
        state.ready_buy_pool = new_ready
        state.watchlist = new_watch
        reviews = self.review_op.review_holdings(
            trade_date=trade_date,
            holdings=state.holdings,
            bars_today=bars_today,
            day_panel=day_panel,
            holding_scores=holding_scores,
            ready_buy_pool=new_ready,
        )
        state.holding_reviews = reviews

        if persist_state:
            repository.save(hypotheses, meta={"last_daily_cockpit": trade_date, "version": "v0.4"})
            shadow_store.save()
            pool_history.save()
            state.as_of_date = trade_date
            p_path.parent.mkdir(parents=True, exist_ok=True)
            with open(p_path, "w", encoding="utf-8") as f:
                json.dump(state.to_dict(), f, ensure_ascii=False, indent=2)

        free_slots = max(0, state.max_slots - (len(state.holdings) - len(exit_cards)))
        return {
            "trade_date": trade_date,
            "market_regime": cur_regime,
            "macro_gate": gate_dec.to_dict(),
            "active_hypotheses_count": len(active_hyps),
            "rising_observed_counts": step_info["rising_counts"],
            "shadow_new_waves": step_info["new_shadow_waves"],
            "shadow_newly_closed": step_info["newly_closed"],
            "lifecycle_transitions_today": step_info["transitions"],
            "watch_pool_audit": w_st,
            "pool_1_holdings": {
                "current": len(state.holdings),
                "max_slots": state.max_slots,
                "free_slots": free_slots,
                "exit_next_open": [c.to_dict() for c in exit_cards],
                "holding_reviews": [r.to_dict() for r in reviews],
            },
            "pool_2_ready_buy_4_to_7": [r.to_dict() for r in new_ready],
            "pool_3_watch_pool_le_20": [w.to_dict() for w in new_watch],
        }

    @staticmethod
    def _compute_performance_metrics(
        eq_df: pd.DataFrame,
        trades_df: pd.DataFrame,
        start_date: str,
        end_date: str,
    ) -> dict[str, Any]:
        if eq_df.empty:
            return {"window": f"{start_date} .. {end_date}", "error": "empty_equity_curve"}

        nav = eq_df["nav"].to_numpy(dtype=np.float64)
        init_nav = float(nav[0])
        final_nav = float(nav[-1])
        total_ret = final_nav / init_nav - 1.0
        n_days = len(nav)
        years = max(n_days / 242.0, 1e-3)
        cagr = (final_nav / init_nav) ** (1.0 / years) - 1.0

        daily_ret = np.diff(nav) / np.maximum(nav[:-1], 1e-9)
        vol_ann = float(np.std(daily_ret) * np.sqrt(242.0)) if len(daily_ret) > 1 else 0.0
        sharpe = (float(np.mean(daily_ret)) * 242.0 / vol_ann) if vol_ann > 1e-9 else 0.0

        running_max = np.maximum.accumulate(nav)
        dd = nav / running_max - 1.0
        max_dd = float(np.min(dd))
        calmar = (cagr / abs(max_dd)) if abs(max_dd) > 1e-6 else 0.0

        hs = eq_df["hs300_nav"].dropna().to_numpy(dtype=np.float64)
        hs_ret = float(hs[-1] / hs[0] - 1.0) if len(hs) >= 2 else 0.0
        hs_max_dd = float(np.min(hs / np.maximum.accumulate(hs) - 1.0)) if len(hs) >= 2 else 0.0

        eq_df = eq_df.copy()
        eq_df["year"] = eq_df["date"].str.slice(0, 4)
        yearly: dict[str, dict[str, Any]] = {}
        prev_yr_end = init_nav
        prev_hs_end = float(hs[0]) if len(hs) else 1.0
        for yr, g in eq_df.groupby("year", sort=True):
            yr_nav = g["nav"].to_numpy(dtype=np.float64)
            yr_ret = float(yr_nav[-1] / prev_yr_end - 1.0)
            yr_dd = float(np.min(yr_nav / np.maximum.accumulate(yr_nav) - 1.0))
            yr_hs = g["hs300_nav"].dropna().to_numpy(dtype=np.float64)
            yr_hs_ret = float(yr_hs[-1] / prev_hs_end - 1.0) if len(yr_hs) else 0.0
            yr_trades = len(trades_df[trades_df["entry_date"].str.startswith(yr)]) if not trades_df.empty else 0
            yearly[str(yr)] = {
                "strategy_ret": round(yr_ret, 4),
                "hs300_ret": round(yr_hs_ret, 4),
                "excess_ret": round(yr_ret - yr_hs_ret, 4),
                "max_dd": round(yr_dd, 4),
                "avg_exposure": round(float(g["exposure_pct"].mean()), 4),
                "trades_entered": int(yr_trades),
            }
            prev_yr_end = float(yr_nav[-1])
            if len(yr_hs):
                prev_hs_end = float(yr_hs[-1])

        trade_stats: dict[str, Any] = {"total_closed_trades": 0}
        if not trades_df.empty:
            r = trades_df["net_ret"].to_numpy(dtype=np.float64)
            wins = r[r > 0]
            losses = r[r <= 0]
            gross_win = float(trades_df.loc[trades_df["pnl"] > 0, "pnl"].sum())
            gross_loss = abs(float(trades_df.loc[trades_df["pnl"] <= 0, "pnl"].sum()))
            pf = (gross_win / gross_loss) if gross_loss > 1e-6 else (99.0 if gross_win > 0 else 0.0)
            exit_breakdown = {
                str(k): {
                    "count": int(len(g)),
                    "mean_net_ret": round(float(g["net_ret"].mean()), 4),
                    "avg_hold_days": round(float(g["hold_days"].mean()), 1),
                }
                for k, g in trades_df.groupby("exit_reason")
            }
            trade_stats = {
                "total_closed_trades": int(len(trades_df)),
                "win_rate": round(float(np.mean(r > 0)), 4),
                "mean_net_ret": round(float(np.mean(r)), 4),
                "median_net_ret": round(float(np.median(r)), 4),
                "avg_win": round(float(np.mean(wins)), 4) if len(wins) else 0.0,
                "avg_loss": round(float(np.mean(losses)), 4) if len(losses) else 0.0,
                "payoff_ratio": round(float(np.mean(wins) / abs(np.mean(losses))), 2) if (len(wins) and len(losses) and abs(np.mean(losses)) > 1e-6) else 0.0,
                "profit_factor": round(float(pf), 2),
                "avg_hold_days": round(float(trades_df["hold_days"].mean()), 1),
                "max_single_win": round(float(np.max(r)), 4),
                "max_single_loss": round(float(np.min(r)), 4),
                "exit_reason_breakdown": exit_breakdown,
            }

        return {
            "version": "v0.4",
            "window": f"{start_date} .. {end_date}",
            "trading_days": int(n_days),
            "initial_nav": round(init_nav, 2),
            "final_nav": round(final_nav, 2),
            "total_return": round(total_ret, 4),
            "cagr": round(cagr, 4),
            "max_drawdown": round(max_dd, 4),
            "sharpe": round(sharpe, 2),
            "calmar": round(calmar, 2),
            "avg_exposure_pct": round(float(eq_df["exposure_pct"].mean()), 4),
            "cash_only_days_pct": round(float((eq_df["n_holdings"] == 0).mean()), 4),
            "benchmark_hs300_return": round(hs_ret, 4),
            "benchmark_hs300_max_dd": round(hs_max_dd, 4),
            "excess_vs_hs300": round(total_ret - hs_ret, 4),
            "yearly_breakdown": yearly,
            "trade_stats": trade_stats,
        }

    @staticmethod
    def _render_walkforward_markdown(
        metrics: dict[str, Any],
        trades_df: pd.DataFrame,
        hypotheses: list[StrategyHypothesis],
    ) -> str:
        def _p(v: float | None) -> str:
            if v is None or not np.isfinite(v):
                return "-"
            return f"{v * 100:+.2f}%"

        ts = metrics["trade_stats"]
        lines = [
            f"# MVP v0.4 四池 + 基本因子库 v1.0 + 分级代谢滚动 Walk-Forward 报告（{metrics['window']}）",
            "",
            "> **严格防作弊与统一口径**：基本因子库 v1.0（11背景+10全正交L4）+ `20亿/1亿/0.8%/一字板≤1` 反操控硬初筛 + 第1关宏观水位仓位总闸 + `Z3` 右侧回调再启 + `3×ATR20` 收盘自适应止损 + `TIER_A/B/C/RETIRED` 周度分级代谢 + 满仓照推 `4~7` 只策略分散待买池 + 动态持仓体检换仓；严格 `T+1` 开盘买卖 + `0.30%` 摩擦成本。",
            "",
            "## 一、核心账户绩效 vs 沪深 300 基准",
            "",
            "| 指标 | MVP v0.4 账户 | 沪深 300 基准 | 说明 |",
            "| :--- | ---: | ---: | :--- |",
            f"| 累计净值收益 | **{_p(metrics['total_return'])}** | {_p(metrics['benchmark_hs300_return'])} | 超额 **{_p(metrics['excess_vs_hs300'])}** |",
            f"| 年化收益率 (CAGR) | **{_p(metrics['cagr'])}** | — | 区间 `{metrics['trading_days']}` 交易日 |",
            f"| 最大回撤 (MaxDD) | **{_p(metrics['max_drawdown'])}** | {_p(metrics['benchmark_hs300_max_dd'])} | Calmar `{metrics['calmar']:.2f}` / Sharpe `{metrics['sharpe']:.2f}` |",
            f"| 平均仓位占用 | `{metrics['avg_exposure_pct']*100:.1f}%` | 100.0% | 空仓观望日占比 `{metrics['cash_only_days_pct']*100:.1f}%` |",
            "",
            "## 二、分年度表现",
            "",
            "| 年份 | 策略收益 | 沪深 300 | 超额收益 | 最大回撤 | 平均仓位 | 进场笔数 |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for yr, ys in sorted(metrics["yearly_breakdown"].items()):
            lines.append(
                f"| `{yr}` | **{_p(ys['strategy_ret'])}** | {_p(ys['hs300_ret'])} | {_p(ys['excess_ret'])} | "
                f"{_p(ys['max_dd'])} | {ys['avg_exposure']*100:.1f}% | {ys['trades_entered']} |"
            )

        lines.extend(
            [
                "",
                "## 三、交易质量与退出归因",
                "",
                f"- **已平仓笔数**：`{ts.get('total_closed_trades', 0)}` 笔 ｜ **胜率**：`{ts.get('win_rate', 0)*100:.1f}%` ｜ **盈亏比**：`{ts.get('payoff_ratio', 0):.2f}` ｜ **盈利因子**：`{ts.get('profit_factor', 0):.2f}`",
                f"- **单笔平均净收益**：`{_p(ts.get('mean_net_ret', 0))}`（均盈 `{_p(ts.get('avg_win', 0))}` / 均亏 `{_p(ts.get('avg_loss', 0))}` / 单笔最高 `{_p(ts.get('max_single_win', 0))}` / 平均持有 `{ts.get('avg_hold_days', 0)}` 日）",
                "",
                "| 退出原因 | 笔数 | 平均扣费净收益 | 平均持有天数 |",
                "| :--- | ---: | ---: | ---: |",
            ]
        )
        for reason, rv in sorted(ts.get("exit_reason_breakdown", {}).items(), key=lambda x: x[1]["count"], reverse=True):
            lines.append(f"| `{reason}` | {rv['count']} | {_p(rv['mean_net_ret'])} | {rv['avg_hold_days']} |")

        # Pool 2 & Pool 3 Post-Entry Review Summary (even unbought stocks!)
        lines.extend(["", "## 四、待买池 & 观察池历史留痕自动复盘（含未买/拦截股检验）", ""])
        for ptype in ("READY_BUY", "WATCH"):
            rev = metrics.get("pool_history_review", {}).get(ptype, {})
            lines.append(f"### `{ptype}` 历史总记录：`{rev.get('total_records', 0)}` 条")
            lines.append("")
            lines.append("| 前台动作 (`action_taken`) | 笔数 | 10日均收益 | 20日均收益 | 20日最大均涨幅 | 统一规律模拟均收益 | 模拟胜率 |")
            lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
            for act, av in sorted(rev.get("by_action", {}).items(), key=lambda x: x[1]["count"], reverse=True):
                wr = f"{av['sim_law_win_rate']*100:.1f}%" if av.get("sim_law_win_rate") is not None else "-"
                lines.append(
                    f"| `{act}` | {av['count']} | {_p(av.get('mean_ret_10d'))} | {_p(av.get('mean_ret_20d'))} | "
                    f"{_p(av.get('mean_max_gain_20d'))} | **{_p(av.get('sim_law_mean_ret'))}** | {wr} |"
                )
            lines.append("")

        if not trades_df.empty:
            top_wins = trades_df.sort_values("net_ret", ascending=False).head(8)
            lines.extend(
                [
                    "## 五、代表性主升鱼身交易案例",
                    "",
                    "| 买入日 | 卖出日 | 股票 | 策略ID | 共振 | 持有(日) | 扣费净收益 | 退出原因 |",
                    "| :--- | :--- | :--- | :--- | :---: | ---: | ---: | :--- |",
                ]
            )
            for _, r in top_wins.iterrows():
                lines.append(
                    f"| `{r['entry_date']}` | `{r['exit_date']}` | `{r['code']}` {r['code_name']} | "
                    f"`{r['hypothesis_id']}` | {int(r.get('resonance_count', 1))} | {int(r['hold_days'])} | "
                    f"**{_p(float(r['net_ret']))}** | `{r['exit_reason']}` |"
                )

        return "\n".join(lines) + "\n"
