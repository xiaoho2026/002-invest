"""PoolViewer: Human-readable CLI inspection entrypoint for all 4 MVP pools, historical review, and single-stock timelines."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from stock_sd.data.config import DataConfig
from stock_sd.mvp.objects import PortfolioState
from stock_sd.mvp.pool_history import PoolHistoryStore
from stock_sd.mvp.repository import HypothesisRepository
from stock_sd.mvp.shadow_ledger import ShadowLedgerStore


def _pct(v: float | None) -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "-"
    return f"{v * 100:+.2f}%"


class PoolViewer:
    """Renders clean terminal/Markdown tables for Pool 1-4, history review, and single-stock timelines."""

    def __init__(self, data_cfg: DataConfig, mvp_dir: Path | None = None) -> None:
        self.mvp_dir = mvp_dir or (data_cfg.storage.data_root / "mvp")
        self.repo = HypothesisRepository(self.mvp_dir / "hypotheses_pool.json")
        self.shadow = ShadowLedgerStore(self.mvp_dir / "strategy_shadow_ledger.parquet")
        self.pool_hist = PoolHistoryStore(self.mvp_dir / "pool_history_ledger.parquet")
        self.state_path = self.mvp_dir / "portfolio_state.json"
        self.trades_path = self.mvp_dir / "portfolio_trades.parquet"
        self.rising_path = self.mvp_dir / "rising_events_log.parquet"

    def _load_state(self) -> PortfolioState:
        if not self.state_path.exists():
            return PortfolioState(as_of_date="N/A")
        with open(self.state_path, "r", encoding="utf-8") as f:
            return PortfolioState.from_dict(json.load(f))

    def render_overview(self) -> str:
        state = self._load_state()
        hyps = self.repo.load()
        self.shadow.load()
        self.pool_hist.load()
        st_cnt = HypothesisRepository._count_statuses(hyps)
        sh_cnt = self.shadow.summary_counts()

        trades_cnt = len(pd.read_parquet(self.trades_path)) if self.trades_path.exists() else 0
        rb_hist_cnt = sum(1 for r in self.pool_hist.records if r.pool_type == "READY_BUY")
        w_hist_cnt = sum(1 for r in self.pool_hist.records if r.pool_type == "WATCH")

        mg = state.macro_gate or {}
        mg_txt = f"{mg.get('env_label', 'N/A')} (建议仓位≤{mg.get('target_exposure_pct', 0)*100:.0f}%)" if mg else "N/A"
        lines = [
            f"=== MVP 四池总览仪表盘（截至 `{state.as_of_date}`）===",
            f"账户净值: {state.nav:,.2f}  |  现金: {state.cash:,.2f}  |  槽位: {len(state.holdings)}/{state.max_slots}  |  大环境: {mg_txt}",
            "",
            "| 池子 | 当前活跃数量 | 历史永久留档数量 | 查看命令 |",
            "| :--- | ---: | ---: | :--- |",
            f"| 1. 持仓池 (`HoldingPool`) | {len(state.holdings)} / {state.max_slots} | {trades_cnt} 笔交割单 | `stock-sd mvp-pools --pool holdings` |",
            f"| 2. 待买池 (`ReadyBuyPool`) | {len(state.ready_buy_pool)} / 4-7 | {rb_hist_cnt} 条入池检验 | `stock-sd mvp-pools --pool ready [--history]` |",
            f"| 3. 观察池/备选 (`WatchPool`) | {len(state.watchlist)} / 20 | {w_hist_cnt} 条入池检验 | `stock-sd mvp-pools --pool watch [--history]` |",
            f"| 4. 策略测 (`StrategyTestPool`) | A:{st_cnt.get('TIER_A',0)} / B:{st_cnt.get('TIER_B',0)} / C:{st_cnt.get('TIER_C',0)} / RET:{st_cnt.get('RETIRED',0)} | {sh_cnt.get('total',0)} 条影子波段 | `stock-sd mvp-pools --pool strategy` |",
        ]
        return "\n".join(lines)

    def render_holdings(self, limit: int = 15) -> str:
        state = self._load_state()
        lines = [f"=== 1. 持仓池（截至 `{state.as_of_date}`，当前 {len(state.holdings)}/{state.max_slots} 槽位）===", ""]
        if not state.holdings:
            lines.append("当前空仓（0 只持仓）。")
        else:
            lines.append("| 代码 | 名称 | 主策略 | 共振 | 买入日 | 持有(日) | 止损线 | 待卖状态 |")
            lines.append("| :--- | :--- | :--- | :---: | :--- | ---: | ---: | :--- |")
            for h in state.holdings:
                lines.append(
                    f"| `{h.code}` | {h.code_name} | `{h.hypothesis_id}` | {max(1, len(h.matched_hypotheses))} | "
                    f"`{h.entry_date}` | {h.hold_days} | {_pct(h.current_stop_ret)} | "
                    f"{h.pending_exit_reason if h.pending_exit else 'HOLDING'} |"
                )

        if self.trades_path.exists():
            tdf = pd.read_parquet(self.trades_path)
            if not tdf.empty:
                lines.extend(["", f"--- 最近 {min(limit, len(tdf))} 笔历史平仓交割单（共 {len(tdf)} 笔）---", ""])
                lines.append("| 买入日 | 卖出日 | 代码 | 名称 | 主策略 | 持有(日) | 扣费净收益 | 退出原因 |")
                lines.append("| :--- | :--- | :--- | :--- | :--- | ---: | ---: | :--- |")
                for _, r in tdf.tail(limit).iloc[::-1].iterrows():
                    lines.append(
                        f"| `{r['entry_date']}` | `{r['exit_date']}` | `{r['code']}` | {r['code_name']} | "
                        f"`{r['hypothesis_id']}` | {int(r['hold_days'])} | {_pct(float(r['net_ret']))} | `{r['exit_reason']}` |"
                    )
        return "\n".join(lines)

    def render_ready_buy(self, history: bool = False, limit: int = 20) -> str:
        state = self._load_state()
        if not history:
            lines = [f"=== 2. 待买池（每日刷新，截至 `{state.as_of_date}`，共 {len(state.ready_buy_pool)} 只）===", ""]
            if not state.ready_buy_pool:
                lines.append("当前待买池为空（宁缺毋滥 / 市场退潮或无满足高确信度门槛标的）。")
                return "\n".join(lines)
            lines.append("| 排名 | 角色 | 代码 | 名称 | 行业 | 主策略(层级) | 期望综合分 | 策略均收益 | 09:25 竞价安检区间 | 启动低点 |")
            lines.append("| ---: | :---: | :--- | :--- | :--- | :--- | ---: | ---: | :--- | ---: |")
            for idx, it in enumerate(state.ready_buy_pool, start=1):
                guard = f"[{it.min_open_gap*100:+.1f}%, {it.max_open_gap*100:+.1f}%]"
                role_zh = "主选" if it.pick_role == "PRIMARY" else "备选"
                lines.append(
                    f"| {idx} | {role_zh} | `{it.code}` | {it.code_name} | {it.industry_name} | "
                    f"`{it.primary_hypothesis_id}` ({it.primary_tier}) | {it.score:.1f} | "
                    f"{_pct(it.expected_net_ret)} | `{guard}` | {it.trigger_low_raw:.2f} |"
                )
            return "\n".join(lines)

        self.pool_hist.load()
        rev = self.pool_hist.summarize_review("READY_BUY")
        lines = [f"=== 2. 待买池历史留痕复盘（总计 {rev['total_records']} 条，含未买/拦截自动检验）===", ""]
        if rev["total_records"] == 0:
            lines.append("暂无历史待买池记录。")
            return "\n".join(lines)
        lines.append("| 前台动作 | 笔数 | 10日均收益 | 20日均收益 | 20日最大均涨幅 | 统一规律模拟均收益 | 模拟胜率 |")
        lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for act, av in sorted(rev["by_action"].items(), key=lambda x: x[1]["count"], reverse=True):
            wr = f"{av['sim_law_win_rate']*100:.1f}%" if av.get("sim_law_win_rate") is not None else "-"
            lines.append(
                f"| `{act}` | {av['count']} | {_pct(av.get('mean_ret_10d'))} | {_pct(av.get('mean_ret_20d'))} | "
                f"{_pct(av.get('mean_max_gain_20d'))} | {_pct(av.get('sim_law_mean_ret'))} | {wr} |"
            )

        recs = [r for r in self.pool_hist.records if r.pool_type == "READY_BUY"][-limit:][::-1]
        lines.extend(["", f"--- 最近 {len(recs)} 条待买池明细分项 ---", ""])
        lines.append("| 入池日 | 代码 | 名称 | 主策略 | 共振 | 前台动作 | 5日 | 10日 | 20日 | 20日最高 | 规律模拟收益 |")
        lines.append("| :--- | :--- | :--- | :--- | :---: | :--- | ---: | ---: | ---: | ---: | ---: |")
        for r in recs:
            lines.append(
                f"| `{r.enter_date}` | `{r.code}` | {r.code_name} | `{r.primary_hypothesis_id}` | {r.resonance_count} | "
                f"`{r.action_taken}` | {_pct(r.ret_5d)} | {_pct(r.ret_10d)} | {_pct(r.ret_20d)} | "
                f"{_pct(r.max_gain_20d)} | {_pct(r.sim_law_net_ret)} |"
            )
        return "\n".join(lines)

    def render_watch(self, history: bool = False, limit: int = 20) -> str:
        state = self._load_state()
        if not history:
            lines = [f"=== 3. 观察池（截至 `{state.as_of_date}`，当前 {len(state.watchlist)}/20 只，TTL≤4日）===", ""]
            if not state.watchlist:
                lines.append("当前观察池为空。")
                return "\n".join(lines)
            lines.append("| 代码 | 名称 | 行业 | 主策略 | 共振 | 首入日 | 观察(日) | 综合分 | 启动低点 |")
            lines.append("| :--- | :--- | :--- | :--- | :---: | :--- | ---: | ---: | ---: |")
            for w in state.watchlist[:limit]:
                lines.append(
                    f"| `{w.code}` | {w.code_name} | {w.industry_name} | `{w.hypothesis_id}` | {w.resonance_count} | "
                    f"`{w.first_seen_date}` | {w.days_watched} | {w.score:.3f} | {w.trigger_low_raw:.2f} |"
                )
            return "\n".join(lines)

        self.pool_hist.load()
        rev = self.pool_hist.summarize_review("WATCH")
        lines = [f"=== 3. 观察池历史留痕复盘（总计 {rev['total_records']} 条，含未晋升自动检验）===", ""]
        if rev["total_records"] == 0:
            lines.append("暂无历史观察池记录。")
            return "\n".join(lines)
        lines.append("| 前台动作 | 笔数 | 10日均收益 | 20日均收益 | 20日最大均涨幅 | 统一规律模拟均收益 | 模拟胜率 |")
        lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for act, av in sorted(rev["by_action"].items(), key=lambda x: x[1]["count"], reverse=True):
            wr = f"{av['sim_law_win_rate']*100:.1f}%" if av.get("sim_law_win_rate") is not None else "-"
            lines.append(
                f"| `{act}` | {av['count']} | {_pct(av.get('mean_ret_10d'))} | {_pct(av.get('mean_ret_20d'))} | "
                f"{_pct(av.get('mean_max_gain_20d'))} | {_pct(av.get('sim_law_mean_ret'))} | {wr} |"
            )

        recs = [r for r in self.pool_hist.records if r.pool_type == "WATCH"][-limit:][::-1]
        lines.extend(["", f"--- 最近 {len(recs)} 条观察池明细分项 ---", ""])
        lines.append("| 入池日 | 代码 | 名称 | 主策略 | 共振 | 前台动作 | 5日 | 10日 | 20日 | 20日最高 | 规律模拟收益 |")
        lines.append("| :--- | :--- | :--- | :--- | :---: | :--- | ---: | ---: | ---: | ---: | ---: |")
        for r in recs:
            lines.append(
                f"| `{r.enter_date}` | `{r.code}` | {r.code_name} | `{r.primary_hypothesis_id}` | {r.resonance_count} | "
                f"`{r.action_taken}` | {_pct(r.ret_5d)} | {_pct(r.ret_10d)} | {_pct(r.ret_20d)} | "
                f"{_pct(r.max_gain_20d)} | {_pct(r.sim_law_net_ret)} |"
            )
        return "\n".join(lines)

    def render_strategy_pool(self, status_filter: str | None = None, limit: int = 25) -> str:
        hyps = self.repo.load()
        if status_filter:
            from stock_sd.mvp.objects import normalize_lifecycle_status

            sf = normalize_lifecycle_status(status_filter)
            hyps = [h for h in hyps if h.lifecycle_status == sf]
        hyps.sort(
            key=lambda h: (
                {"TIER_A": 3, "TIER_B": 2, "TIER_C": 1, "RETIRED": 0}.get(h.lifecycle_status, 0),
                h.bayesian_ledger.oos_mean_net_ret,
                h.bayesian_ledger.decay_mean_net_ret,
            ),
            reverse=True,
        )
        lines = [f"=== 4. 策略测池（共 {len(hyps)} 条，筛选={status_filter or 'ALL'}）===", ""]
        lines.append("| 策略ID | 层级 | 模式 | 生态位 | OOS波段 | 正收益胜率 | 衰减期望 | 近25波均收益 | 累计均收益 | 逻辑摘要 |")
        lines.append("| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |")
        for h in hyps[:limit]:
            led = h.bayesian_ledger
            lines.append(
                f"| `{h.hypothesis_id}` | `{h.lifecycle_status}` | {h.observer_mode} | {h.niche} | {led.oos_n} | "
                f"{led.oos_win_rate_pos*100:.1f}% | {_pct(led.decay_mean_net_ret)} | {_pct(led.short_term_mean_ret)} | "
                f"{_pct(led.oos_mean_net_ret)} | {h.title} |"
            )
        return "\n".join(lines)

    def render_stock_timeline(self, code: str) -> str:
        self.pool_hist.load()
        self.shadow.load()
        lines = [f"=== 单股全生命周期轨迹：`{code}` ===", ""]

        # Pool 2 & 3 history
        p_recs = [r for r in self.pool_hist.records if r.code == code]
        lines.append(f"--- 待买池 / 观察池记录 ({len(p_recs)} 条) ---")
        for r in p_recs:
            lines.append(
                f"  [{r.enter_date}] {r.pool_type:9s} | {r.primary_hypothesis_id} (共振{r.resonance_count}) | "
                f"动作={r.action_taken} | 5d={_pct(r.ret_5d)} 10d={_pct(r.ret_10d)} 20d={_pct(r.ret_20d)} "
                f"max20d={_pct(r.max_gain_20d)} | 规律模拟={_pct(r.sim_law_net_ret)} ({r.sim_law_exit_reason})"
            )

        # Pool 1 trades
        if self.trades_path.exists():
            tdf = pd.read_parquet(self.trades_path)
            sub_t = tdf[tdf["code"] == code]
            lines.append(f"\n--- 持仓池实盘交割记录 ({len(sub_t)} 笔) ---")
            for _, r in sub_t.iterrows():
                lines.append(
                    f"  [{r['entry_date']} -> {r['exit_date']}] {r['hypothesis_id']} | "
                    f"持有{int(r['hold_days'])}日 | 净收益={_pct(float(r['net_ret']))} | {r['exit_reason']}"
                )

        # Pool 4 shadow
        s_recs = [r for r in self.shadow.records if r.code == code][-15:]
        lines.append(f"\n--- 策略测影子跟踪记录（最近 {len(s_recs)} 条）---")
        for r in s_recs:
            lines.append(
                f"  [{r.trigger_date} -> {r.exit_date or 'OPEN'}] {r.hypothesis_id} | {r.status} | "
                f"净收益={_pct(r.net_ret)} | {r.exit_reason}"
            )
        return "\n".join(lines)
