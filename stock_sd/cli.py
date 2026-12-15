"""Command-line interface for DataSyncOp: supports both TDX+AkShare (default) and Baostock providers."""

from __future__ import annotations

import argparse
import json
import logging
import sys

import duckdb

from stock_sd.attribution.strong_stock_op import AttributionConfig, StrongStockAttributionOp
from stock_sd.data.config import DataConfig
from stock_sd.data.sync_engine import BaostockSyncEngine
from stock_sd.data.tdx_akshare_engine import TdxAkshareSyncEngine
from stock_sd.factors.engine import FactorEngineOp
from stock_sd.factors.lifecycle import FactorHealthAuditOp, FactorHealthStore
from stock_sd.factors.macro_sync import build_macro_regime_daily, sync_external_macro_raw
from stock_sd.mvp.bayesian_op import BayesianSurvivalOp
from stock_sd.mvp.miner_op import HypothesisMinerConfig, HypothesisMinerOp
from stock_sd.mvp.observer import OBSERVER_PRESETS, RiseObserverOp
from stock_sd.mvp.pool_viewer import PoolViewer
from stock_sd.mvp.portfolio_op import PortfolioConfig, PortfolioDecisionOp
from stock_sd.mvp.repository import HypothesisRepository
from stock_sd.mvp.shadow_ledger import ShadowLedgerStore
from stock_sd.mvp.three_layer_engine import ThreeLayerConfig, ThreeLayerPortfolioEngine
from stock_sd.web.server import run_server


def _setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        stream=sys.stdout,
    )


def cmd_bootstrap(args: argparse.Namespace, cfg: DataConfig) -> int:
    if args.provider == "tdx":
        engine = TdxAkshareSyncEngine(cfg)
        state = engine.run_bootstrap(
            include_quarterly_financials=not args.skip_quarterly_financials,
            force_download_zips=args.force_download,
            force_xdxr=args.force_xdxr,
        )
    else:
        engine = BaostockSyncEngine(cfg)
        tables = tuple(t.strip() for t in args.financial_tables.split(",") if t.strip())
        state = engine.run_bootstrap(
            include_quarterly_financials=not args.skip_quarterly_financials,
            include_dividends=not args.skip_dividends,
            financial_tables=tables,
        )
    print(json.dumps(state, ensure_ascii=False, indent=2))
    return 0


def cmd_sync_daily(args: argparse.Namespace, cfg: DataConfig) -> int:
    if args.provider == "tdx":
        engine = TdxAkshareSyncEngine(cfg)
        res = engine.run_daily_update(sync_recent_financials=args.with_financials)
    else:
        engine = BaostockSyncEngine(cfg)
        res = engine.run_daily_update(sync_recent_financials=args.with_financials)
    if args.with_factors:
        fac_op = FactorEngineOp(cfg)
        res["factors_update"] = fac_op.update_incremental(sync_macro=args.with_macro)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


def cmd_sync_financials(args: argparse.Namespace, cfg: DataConfig) -> int:
    if args.provider == "tdx":
        engine = TdxAkshareSyncEngine(cfg)
        cal = engine.sync_trade_calendar()
        engine.sync_pit_financials_and_industry(
            cal=cal,
            refresh_recent_quarters=args.refresh_recent,
            sync_forecasts=not args.skip_forecasts,
        )
    else:
        engine = BaostockSyncEngine(cfg)
        cal, sec = engine.sync_calendar_and_securities()
        tables = tuple(t.strip() for t in args.tables.split(",") if t.strip())
        if args.dividends:
            engine.sync_dividends(
                sec,
                start_year=args.start_year or cfg.history_range.financial_start_year,
                refresh_current_year=True,
            )
        engine.sync_quarterly_financials(
            cal=cal,
            sec=sec,
            start_year=args.start_year,
            end_year=args.end_year,
            tables=tables,
            refresh_recent_quarters=args.refresh_recent,
        )
    return 0


def cmd_sync_macro(_args: argparse.Namespace, cfg: DataConfig) -> int:
    stats = sync_external_macro_raw(cfg)
    macro_df = build_macro_regime_daily(cfg)
    print(json.dumps({"external_synced": stats, "macro_regime_days": len(macro_df)}, ensure_ascii=False, indent=2))
    return 0


def cmd_build_factors(args: argparse.Namespace, cfg: DataConfig) -> int:
    op = FactorEngineOp(cfg)
    report = op.build_all(sync_macro=not args.skip_macro_sync)
    brief = {k: v for k, v in report.items() if k != "full_corr_matrix"}
    print(json.dumps(brief, ensure_ascii=False, indent=2))
    return 0


def cmd_update_factors(args: argparse.Namespace, cfg: DataConfig) -> int:
    op = FactorEngineOp(cfg)
    dates = [d.strip() for d in args.dates.split(",") if d.strip()] if args.dates else None
    res = op.update_incremental(sync_macro=args.sync_macro, target_dates=dates)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


def cmd_audit_factors(_args: argparse.Namespace, cfg: DataConfig) -> int:
    op = FactorEngineOp(cfg)
    report = op.run_orthogonality_audit()
    brief = {k: v for k, v in report.items() if k != "full_corr_matrix"}
    print(json.dumps(brief, ensure_ascii=False, indent=2))
    return 0


def cmd_run_attribution(args: argparse.Namespace, cfg: DataConfig) -> int:
    attr_cfg = AttributionConfig(
        start_date=args.start_date,
        end_date=args.end_date,
        exclude_fin_risk=not args.include_fin_risk,
        max_rules_per_track=args.max_rules,
    )
    op = StrongStockAttributionOp(cfg, attr_cfg=attr_cfg)
    payload = op.run(write_outputs=True)
    summary = {
        "generated_at": payload["generated_at"],
        "data_audit": payload["data_audit"],
        "tracks_summary": {
            tk: {
                "base_rate": td["pool_summary"]["base_rate"],
                "n_valid_rows": td["pool_summary"]["n_valid_rows"],
                "n_ignition_waves": td["archetypes"]["n_ignition_waves"],
                "n_candidate_strategies": len(td["candidate_strategies"]),
            }
            for tk, td in payload["tracks"].items()
        },
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def cmd_mvp_observe(args: argparse.Namespace, cfg: DataConfig) -> int:
    mode_cfg = OBSERVER_PRESETS[args.mode]
    obs = RiseObserverOp(cfg)
    events, _df = obs.scan_live(args.date, mode_cfg)
    out = {
        "date": args.date,
        "observer_mode": mode_cfg.mode_id,
        "n_rising": len(events),
        "sample_top_10": [e.to_dict() for e in events[:10]],
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


def cmd_mvp_mine(args: argparse.Namespace, cfg: DataConfig) -> int:
    mode_keys = [m.strip() for m in args.modes.split(",") if m.strip()]
    modes = [OBSERVER_PRESETS[k] for k in mode_keys]
    miner_cfg = HypothesisMinerConfig(modes=modes, max_rules_per_niche=args.max_per_niche)
    miner = HypothesisMinerOp(cfg, miner_cfg=miner_cfg)
    repo_path = args.pool_path or str(cfg.storage.data_root / "mvp" / "hypotheses_pool.json")
    repo = HypothesisRepository(repo_path)
    fh_store = FactorHealthStore(cfg.storage.data_root / "mvp" / "factor_health_ledger.json")
    res = miner.mine_window(
        start_date=args.start_date,
        as_of_date=args.as_of_date,
        repository=repo,
        factor_health_store=fh_store,
    )
    brief = {k: v for k, v in res.items() if k != "hypotheses"}
    brief["sample_hypotheses"] = [
        {
            "id": h.hypothesis_id,
            "mode": h.observer_mode,
            "niche": h.niche,
            "status": h.lifecycle_status,
            "title": h.title,
            "in_sample_waves": h.in_sample_discovery_meta.get("n_waves"),
            "in_sample_lower_lift": h.in_sample_discovery_meta.get("lower_lift"),
            "in_sample_net_ret": h.in_sample_discovery_meta.get("mean_net_ret"),
        }
        for h in res["hypotheses"][:12]
    ]
    print(json.dumps(brief, ensure_ascii=False, indent=2))
    return 0


def cmd_mvp_factor_health(args: argparse.Namespace, cfg: DataConfig) -> int:
    store = FactorHealthStore(cfg.storage.data_root / "mvp" / "factor_health_ledger.json")
    op = FactorHealthAuditOp(cfg)
    res = op.run_audit(start_date=args.start_date, as_of_date=args.as_of_date, store=store)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


def cmd_mvp_survive(args: argparse.Namespace, cfg: DataConfig) -> int:
    repo_path = args.pool_path or str(cfg.storage.data_root / "mvp" / "hypotheses_pool.json")
    shadow_path = args.shadow_path or str(cfg.storage.data_root / "mvp" / "strategy_shadow_ledger.parquet")
    repo = HypothesisRepository(repo_path)
    shadow = ShadowLedgerStore(shadow_path)
    op = BayesianSurvivalOp(cfg)
    mode_keys = [m.strip() for m in args.modes.split(",") if m.strip()]
    modes = [OBSERVER_PRESETS[k] for k in mode_keys]
    report = op.run_replay(
        start_date=args.start_date,
        end_date=args.end_date,
        repository=repo,
        shadow_store=shadow,
        modes=modes,
        reset_shadow_and_ledgers=args.reset,
    )
    brief = {k: v for k, v in report.items() if k not in ("transitions", "leaderboard")}
    brief["top_15_leaderboard"] = report["leaderboard"][:15]
    brief["recent_transitions"] = report["transitions"][-15:]
    print(json.dumps(brief, ensure_ascii=False, indent=2))
    return 0


def cmd_mvp_pool_status(args: argparse.Namespace, cfg: DataConfig) -> int:
    repo_path = args.pool_path or str(cfg.storage.data_root / "mvp" / "hypotheses_pool.json")
    shadow_path = args.shadow_path or str(cfg.storage.data_root / "mvp" / "strategy_shadow_ledger.parquet")
    repo = HypothesisRepository(repo_path)
    hyps = repo.load()
    shadow = ShadowLedgerStore(shadow_path)
    shadow.load()
    counts: dict[str, int] = {}
    for h in hyps:
        counts[h.lifecycle_status] = counts.get(h.lifecycle_status, 0) + 1
    out = {
        "pool_path": repo_path,
        "total_hypotheses": len(hyps),
        "status_counts": counts,
        "shadow_ledger": shadow.summary_counts(),
        "active_strategies": [
            {
                "id": h.hypothesis_id,
                "tier": h.lifecycle_status,
                "mode": h.observer_mode,
                "niche": h.niche,
                "title": h.title,
                "oos_n": h.bayesian_ledger.oos_n,
                "oos_win_rate_pos": h.bayesian_ledger.oos_win_rate_pos,
                "oos_mean_net_ret": h.bayesian_ledger.oos_mean_net_ret,
                "decay_mean_net_ret": h.bayesian_ledger.decay_mean_net_ret,
                "short_term_mean_ret": h.bayesian_ledger.short_term_mean_ret,
            }
            for h in hyps
            if h.lifecycle_status in ("TIER_A", "TIER_B")
        ],
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


def cmd_mvp_walkforward(args: argparse.Namespace, cfg: DataConfig) -> int:
    if args.selection_mode in ("three_layer_b7", "three_layer_m2d"):
        bonus_mode = "B7_FIXED_5" if args.selection_mode == "three_layer_b7" else "M2D_PERF_AWARE"
        engine = ThreeLayerPortfolioEngine(
            cfg,
            cfg=ThreeLayerConfig(
                bonus_mode=bonus_mode,
                max_slots=args.max_slots,
                initial_capital=args.initial_capital,
            ),
        )
        metrics = engine.run_walkforward(
            start_date=args.start_date,
            end_date=args.end_date,
            write_outputs=True,
            reset_pool_history=not args.no_reset,
        )
        print(json.dumps(metrics, ensure_ascii=False, indent=2))
        return 0

    repo_path = args.pool_path or str(cfg.storage.data_root / "mvp" / "hypotheses_pool.json")
    shadow_path = args.shadow_path or str(cfg.storage.data_root / "mvp" / "strategy_shadow_ledger.parquet")
    repo = HypothesisRepository(repo_path)
    shadow = ShadowLedgerStore(shadow_path)
    port_cfg = PortfolioConfig(
        max_slots=args.max_slots,
        initial_capital=args.initial_capital,
        enable_macro_gate=not args.no_macro_gate,
        enable_auto_switch=args.auto_switch,
        selection_mode=args.selection_mode,
    )
    op = PortfolioDecisionOp(cfg, port_cfg=port_cfg)
    mode_keys = [m.strip() for m in args.modes.split(",") if m.strip()]
    modes = [OBSERVER_PRESETS[k] for k in mode_keys]
    metrics = op.run_walkforward(
        start_date=args.start_date,
        end_date=args.end_date,
        repository=repo,
        shadow_store=shadow,
        modes=modes,
        remine_months=args.remine_months,
        reset_before_run=not args.no_reset,
        write_outputs=True,
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    return 0


def cmd_mvp_daily(args: argparse.Namespace, cfg: DataConfig) -> int:
    if args.engine in ("three_layer_b7", "three_layer_m2d"):
        bonus_mode = "B7_FIXED_5" if args.engine == "three_layer_b7" else "M2D_PERF_AWARE"
        engine = ThreeLayerPortfolioEngine(
            cfg,
            cfg=ThreeLayerConfig(bonus_mode=bonus_mode, max_slots=args.max_slots),
        )
        res = engine.run_daily_cockpit(trade_date=args.date, persist_state=not args.dry_run)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    repo_path = args.pool_path or str(cfg.storage.data_root / "mvp" / "hypotheses_pool.json")
    shadow_path = args.shadow_path or str(cfg.storage.data_root / "mvp" / "strategy_shadow_ledger.parquet")
    repo = HypothesisRepository(repo_path)
    shadow = ShadowLedgerStore(shadow_path)
    op = PortfolioDecisionOp(cfg, port_cfg=PortfolioConfig(max_slots=args.max_slots))
    res = op.run_daily_cockpit(
        trade_date=args.date,
        repository=repo,
        shadow_store=shadow,
        persist_state=not args.dry_run,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


def cmd_mvp_pools(args: argparse.Namespace, cfg: DataConfig) -> int:
    viewer = PoolViewer(cfg)
    if args.code:
        print(viewer.render_stock_timeline(args.code))
        return 0
    if args.pool == "overview":
        print(viewer.render_overview())
    elif args.pool == "holdings":
        print(viewer.render_holdings(limit=args.limit))
    elif args.pool == "ready":
        print(viewer.render_ready_buy(history=args.history, limit=args.limit))
    elif args.pool == "watch":
        print(viewer.render_watch(history=args.history, limit=args.limit))
    elif args.pool == "strategy":
        print(viewer.render_strategy_pool(status_filter=args.status, limit=args.limit))
    return 0


def cmd_ui(args: argparse.Namespace, cfg: DataConfig) -> int:
    run_server(cfg, host=args.host, port=args.port, open_browser=not args.no_browser)
    return 0


def cmd_status(_args: argparse.Namespace, cfg: DataConfig) -> int:
    engine = BaostockSyncEngine(cfg)
    root = cfg.storage.data_root
    state = engine.state_store.load()
    summary: dict[str, object] = {"data_root": str(root), "sync_state": state, "datasets": {}}

    con = duckdb.connect(":memory:")
    for label, rel_glob in [
        ("trade_calendar", "meta/trade_calendar.parquet"),
        ("securities_master", "meta/securities_master.parquet"),
        ("pit_industry", "meta/pit_industry.parquet"),
        ("pit_index_members", "meta/pit_index_members.parquet"),
        ("adjust_factors", "corporate_actions/adjust_factors.parquet"),
        ("dividends", "corporate_actions/dividends.parquet"),
        ("daily_bars_all", "bars/bars_*.parquet"),
        ("indices_daily", "indices/indices_daily.parquet"),
        ("market_breadth_daily", "indices/market_breadth_daily.parquet"),
        ("pit_express_reports", "financials/pit_express_reports.parquet"),
        ("pit_forecast_reports", "financials/pit_forecast_reports.parquet"),
        ("pit_financials", "financials/pit_financials.parquet"),
        ("macro_regime_daily", "factors/macro_regime_daily.parquet"),
        ("market_regime_daily", "factors/market_regime_daily.parquet"),
        ("industry_resonance_daily", "factors/industry_resonance_daily.parquet"),
        ("stock_factors_all", "factors/factors_*.parquet"),
    ]:
        matches = list(root.glob(rel_glob))
        if matches:
            total_mb = round(sum(p.stat().st_size for p in matches) / (1024 * 1024), 2)
            glob_str = str(root / rel_glob)
            row_cnt = con.execute(f"SELECT COUNT(*) FROM read_parquet('{glob_str}')").fetchone()[0]
            summary["datasets"][label] = {
                "files": len(matches),
                "rows": row_cnt,
                "size_mb": total_mb,
            }
    con.close()
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Stock SD DataSyncOp CLI (2016+ Dual-Provider Data Foundation)")
    parser.add_argument("--config", type=str, default=None, help="Path to data_config.yaml")
    sub = parser.add_subparsers(dest="command", required=True)

    p_boot = sub.add_parser("bootstrap", help="Initialize 2016..present full data foundation")
    p_boot.add_argument("--provider", choices=["tdx", "baostock"], default="tdx", help="Data acquisition provider")
    p_boot.add_argument("--skip-quarterly-financials", action="store_true", help="Defer quarterly financials to separate pass")
    p_boot.add_argument("--skip-dividends", action="store_true", help="[baostock] Defer yearly dividend details")
    p_boot.add_argument("--force-download", action="store_true", help="[tdx] Force re-download of vipdoc zip archives")
    p_boot.add_argument("--force-xdxr", action="store_true", help="[tdx] Force re-fetch of multi-host xdxr metadata")
    p_boot.add_argument(
        "--financial-tables",
        type=str,
        default="profit,growth,balance,cash_flow,operation,dupont",
        help="[baostock] Comma-separated quarterly tables to sync",
    )

    p_daily = sub.add_parser("sync-daily", help="Incremental daily market & corporate action update")
    p_daily.add_argument("--provider", choices=["tdx", "baostock"], default="tdx", help="Data acquisition provider")
    p_daily.add_argument("--with-financials", action="store_true", help="Also poll latest 2 quarters for newly disclosed filings")
    p_daily.add_argument("--with-factors", action="store_true", help="Also incrementally update 4-layer daily factor tables")
    p_daily.add_argument("--with-macro", action="store_true", help="Refresh external China/US macro tables when updating factors")

    p_fin = sub.add_parser("sync-financials", help="Sync or resume PIT quarterly fundamentals & forecasts")
    p_fin.add_argument("--provider", choices=["tdx", "baostock"], default="tdx", help="Data acquisition provider")
    p_fin.add_argument("--start-year", type=int, default=None)
    p_fin.add_argument("--end-year", type=int, default=None)
    p_fin.add_argument("--refresh-recent", type=int, default=1, help="Refresh latest N quarters")
    p_fin.add_argument("--skip-forecasts", action="store_true", help="[tdx] Skip forecast & express report tables")
    p_fin.add_argument("--tables", type=str, default="profit,growth,balance,cash_flow,operation,dupont")
    p_fin.add_argument("--dividends", action="store_true", help="[baostock] Also sync yearly dividend details")

    sub.add_parser("sync-macro", help="Sync PIT official macro & China/US 10Y bond yields and rebuild macro_regime_daily")

    p_fac = sub.add_parser("build-factors", help="Run 4-layer FactorEngineOp (2016..present) and Spearman orthogonality audit")
    p_fac.add_argument("--skip-macro-sync", action="store_true", help="Skip online macro fetch and use cached/local macro anchors")

    p_ufac = sub.add_parser("update-factors", help="Incrementally update 4-layer factors for newly synced trading date(s)")
    p_ufac.add_argument("--sync-macro", action="store_true", help="Also sync external China/US macro & bond yields")
    p_ufac.add_argument("--dates", type=str, default=None, help="Optional comma-separated dates to recompute (e.g. 2026-12-11)")

    sub.add_parser("audit-factors", help="Run full 4-layer Spearman orthogonality audit including China/US macro columns")

    p_attr = sub.add_parser("run-attribution", help="Run 2016-2022 StrongStockAttributionOp (dual-track attribution & candidate rules)")
    p_attr.add_argument("--start-date", type=str, default="2016-01-01")
    p_attr.add_argument("--end-date", type=str, default="2022-12-30")
    p_attr.add_argument("--include-fin-risk", action="store_true", help="Do not hard-exclude fin_risk_flag stocks")
    p_attr.add_argument("--max-rules", type=int, default=7, help="Max diverse candidate rules per track")

    p_obs = sub.add_parser("mvp-observe", help="[MVP Step 1] Run live RiseObserverOp on a trading date")
    p_obs.add_argument("--date", type=str, required=True, help="Trading date YYYY-MM-DD")
    p_obs.add_argument("--mode", choices=["pullback_up", "trend_10d", "early_5d"], default="pullback_up")

    p_mine = sub.add_parser("mvp-mine", help="[MVP Module 3] Run rolling niche-aware HypothesisMinerOp strictly <= as-of-date")
    p_mine.add_argument("--start-date", type=str, default="2016-01-01")
    p_mine.add_argument("--as-of-date", type=str, default="2019-12-31")
    p_mine.add_argument("--modes", type=str, default="pullback_up,trend_10d")
    p_mine.add_argument("--max-per-niche", type=int, default=3)
    p_mine.add_argument("--pool-path", type=str, default=None)

    p_surv = sub.add_parser("mvp-survive", help="[MVP Module 4] Chronological shadow ledger + Bayesian Darwinian survival replay")
    p_surv.add_argument("--start-date", type=str, default="2020-01-02")
    p_surv.add_argument("--end-date", type=str, default="2022-12-30")
    p_surv.add_argument("--modes", type=str, default="pullback_up,trend_10d")
    p_surv.add_argument("--pool-path", type=str, default=None)
    p_surv.add_argument("--shadow-path", type=str, default=None)
    p_surv.add_argument("--reset", action="store_true", help="Reset shadow ledger & OOS ledgers before replay")

    p_pstat = sub.add_parser("mvp-pool-status", help="[MVP Module 4] Inspect hypothesis pool lifecycle & shadow ledger counts")
    p_pstat.add_argument("--pool-path", type=str, default=None)
    p_pstat.add_argument("--shadow-path", type=str, default=None)

    p_wf = sub.add_parser("mvp-walkforward", help="[MVP Module 5] End-to-end chronological walk-forward simulation (default: Unified 3-Layer B7)")
    p_wf.add_argument("--start-date", type=str, default="2016-01-04")
    p_wf.add_argument("--end-date", type=str, default="2026-12-11")
    p_wf.add_argument("--modes", type=str, default="pullback_up,trend_10d")
    p_wf.add_argument("--max-slots", type=int, default=5)
    p_wf.add_argument("--initial-capital", type=float, default=100_000.0)
    p_wf.add_argument("--remine-months", type=int, default=0, help="Periodic rolling re-mine interval in months (legacy tiered mode)")
    p_wf.add_argument(
        "--selection-mode",
        choices=["three_layer_b7", "three_layer_m2d", "strategy_tiered", "bedrock_direct"],
        default="three_layer_b7",
        help="Default: three_layer_b7 (Unified 3-Layer + Fixed +5); optional: three_layer_m2d (Perf-Aware)",
    )
    p_wf.add_argument("--no-macro-gate", action="store_true", help="[legacy] Disable Gate 1 macro target exposure cap")
    p_wf.add_argument("--auto-switch", action="store_true", help="[legacy] Enable automated opportunity-cost holding switch")
    p_wf.add_argument("--no-reset", action="store_true", help="Continue from existing pool history instead of resetting")
    p_wf.add_argument("--pool-path", type=str, default=None)
    p_wf.add_argument("--shadow-path", type=str, default=None)

    p_day = sub.add_parser("mvp-daily", help="[MVP Module 5] Post-close 15:10 daily cockpit (default: Unified 3-Layer B7)")
    p_day.add_argument("--date", type=str, required=True, help="Trading date YYYY-MM-DD")
    p_day.add_argument(
        "--engine",
        choices=["three_layer_b7", "three_layer_m2d", "legacy_tiered"],
        default="three_layer_b7",
        help="Default: three_layer_b7 (B7 +5); optional: three_layer_m2d (archival) or legacy_tiered",
    )
    p_day.add_argument("--max-slots", type=int, default=5)
    p_day.add_argument("--dry-run", action="store_true", help="Do not persist state/ledger updates")
    p_day.add_argument("--pool-path", type=str, default=None)
    p_day.add_argument("--shadow-path", type=str, default=None)

    p_fh = sub.add_parser("mvp-factor-health", help="[MVP Factor Lifecycle] Run causal semi-annual FactorHealthAuditOp")
    p_fh.add_argument("--start-date", type=str, default="2016-01-01")
    p_fh.add_argument("--as-of-date", type=str, default="2019-12-31")

    p_pools = sub.add_parser("mvp-pools", help="[MVP Viewer] Inspect all 4 pools (holdings/ready/watch/strategy), history review, or single-stock timeline")
    p_pools.add_argument("--pool", choices=["overview", "holdings", "ready", "watch", "strategy"], default="overview")
    p_pools.add_argument("--history", action="store_true", help="Show historical audit & post-entry verification for ready/watch pools")
    p_pools.add_argument("--status", type=str, default=None, help="Filter strategy pool tier (TIER_A/TIER_B/TIER_C/RETIRED)")
    p_pools.add_argument("--code", type=str, default=None, help="Inspect full lifecycle timeline for one stock code (e.g. sz.300059)")
    p_pools.add_argument("--limit", type=int, default=20)

    p_ui = sub.add_parser("ui", help="Launch local web cockpit UI for the 4-pool MVP system")
    p_ui.add_argument("--host", type=str, default="127.0.0.1")
    p_ui.add_argument("--port", type=int, default=8765)
    p_ui.add_argument("--no-browser", action="store_true", help="Do not auto-open browser tab")

    sub.add_parser("status", help="Inspect local Parquet lake row counts, sizes, and watermarks")
    return parser


def main(argv: list[str] | None = None) -> int:
    _setup_logging()
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = DataConfig.from_yaml(args.config)

    if args.command == "bootstrap":
        return cmd_bootstrap(args, cfg)
    if args.command == "sync-daily":
        return cmd_sync_daily(args, cfg)
    if args.command == "sync-financials":
        return cmd_sync_financials(args, cfg)
    if args.command == "sync-macro":
        return cmd_sync_macro(args, cfg)
    if args.command == "build-factors":
        return cmd_build_factors(args, cfg)
    if args.command == "update-factors":
        return cmd_update_factors(args, cfg)
    if args.command == "audit-factors":
        return cmd_audit_factors(args, cfg)
    if args.command == "run-attribution":
        return cmd_run_attribution(args, cfg)
    if args.command == "mvp-observe":
        return cmd_mvp_observe(args, cfg)
    if args.command == "mvp-mine":
        return cmd_mvp_mine(args, cfg)
    if args.command == "mvp-survive":
        return cmd_mvp_survive(args, cfg)
    if args.command == "mvp-pool-status":
        return cmd_mvp_pool_status(args, cfg)
    if args.command == "mvp-walkforward":
        return cmd_mvp_walkforward(args, cfg)
    if args.command == "mvp-daily":
        return cmd_mvp_daily(args, cfg)
    if args.command == "mvp-factor-health":
        return cmd_mvp_factor_health(args, cfg)
    if args.command == "mvp-pools":
        return cmd_mvp_pools(args, cfg)
    if args.command == "ui":
        return cmd_ui(args, cfg)
    if args.command == "status":
        return cmd_status(args, cfg)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
