"""Zero-dependency local HTTP API & static file server for the Stock SD 4-pool cockpit."""

from __future__ import annotations

import io
import json
import logging
import mimetypes
import subprocess
import sys
import threading
import time
import urllib.parse
import webbrowser
from datetime import datetime, timedelta
from collections.abc import Callable
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from stock_sd.data.config import DataConfig
from stock_sd.factors.lifecycle import FactorHealthStore
from stock_sd.mvp.objects import HoldingPosition, PortfolioState, normalize_lifecycle_status
from stock_sd.mvp.observer import OBSERVER_PRESETS, RiseObserverOp
from stock_sd.mvp.pool_history import PoolHistoryStore
from stock_sd.mvp.repository import HypothesisRepository
from stock_sd.mvp.shadow_ledger import ShadowLedgerStore
from stock_sd.mvp.three_layer_engine import MacroBaseEvaluation, ThreeLayerConfig, ThreeLayerScoringOp

logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).resolve().parent / "static"


def _json_safe(obj: Any) -> Any:
    """Recursively convert NaN/Inf/numpy scalars into valid JSON primitives."""
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if (not np.isfinite(v)) else v
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


class BackgroundJobManager:
    """Thread-safe background task runner for whitelisted CLI actions (sync-daily, mvp-daily, mvp-walkforward, mvp-mine)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.jobs: list[dict[str, Any]] = []
        self._python_exe = sys.executable

    def start_job(self, name: str, cli_args: list[str]) -> dict[str, Any]:
        return self.start_pipeline(name, [(name, cli_args)])

    def start_pipeline(self, name: str, steps: list[tuple[str, list[str] | Callable[[], list[str]]]]) -> dict[str, Any]:
        with self._lock:
            for j in self.jobs:
                if j["status"] == "RUNNING":
                    return {"error": f"已有后台任务正在运行: {j['name']} (id={j['id']})"}
            job_id = f"job_{len(self.jobs) + 1}_{int(time.time())}"
            first_cmd = (
                "stock-sd " + " ".join(steps[0][1])
                if steps and isinstance(steps[0][1], list)
                else name
            )
            job: dict[str, Any] = {
                "id": job_id,
                "name": name,
                "cmd": first_cmd,
                "status": "RUNNING",
                "step_index": 1,
                "step_total": max(1, len(steps)),
                "step_label": steps[0][0] if steps else name,
                "started_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "finished_at": "",
                "exit_code": None,
                "output_tail": "",
            }
            self.jobs.append(job)

        def _worker() -> None:
            buf: list[str] = []
            try:
                rc = 0
                for idx, (step_label, step_spec) in enumerate(steps, start=1):
                    cli_args = step_spec() if callable(step_spec) else list(step_spec)
                    if not cli_args:
                        raise RuntimeError(f"步骤「{step_label}」缺少执行参数")
                    with self._lock:
                        job["step_index"] = idx
                        job["step_label"] = step_label
                        job["cmd"] = "stock-sd " + " ".join(cli_args)
                    if len(steps) > 1:
                        buf.append(f"=== [{idx}/{len(steps)}] {step_label} ===")
                        with self._lock:
                            job["output_tail"] = "\n".join(buf[-60:])
                    full_cmd = [self._python_exe, "-m", "stock_sd.cli", *cli_args]
                    proc = subprocess.Popen(
                        full_cmd,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True,
                        bufsize=1,
                    )
                    assert proc.stdout is not None
                    for line in proc.stdout:
                        buf.append(line.rstrip("\n"))
                        if len(buf) > 140:
                            buf = buf[-140:]
                        with self._lock:
                            job["output_tail"] = "\n".join(buf[-60:])
                    rc = proc.wait()
                    if rc != 0:
                        break
                with self._lock:
                    job["exit_code"] = rc
                    job["status"] = "DONE" if rc == 0 else "FAILED"
                    job["finished_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            except Exception as exc:  # noqa: BLE001
                with self._lock:
                    job["status"] = "FAILED"
                    job["output_tail"] = (job["output_tail"] + f"\n[ERROR] {exc}").strip()
                    job["finished_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        t = threading.Thread(target=_worker, daemon=True)
        t.start()
        return dict(job)

    def list_jobs(self) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(j) for j in reversed(self.jobs[-15:])]


class CockpitService:
    """Data service layer bridging local Parquet/JSON MVP stores to HTTP JSON endpoints."""

    def __init__(self, data_cfg: DataConfig, mvp_dir: Path | None = None) -> None:
        self.cfg = data_cfg
        self.data_root = data_cfg.storage.data_root
        self.mvp_dir = mvp_dir or (self.data_root / "mvp")
        self.jobs = BackgroundJobManager()
        self._score_panel_cache: dict[str, tuple[pd.DataFrame, pd.DataFrame]] = {}

    def _load_state(self) -> PortfolioState:
        p = self.mvp_dir / "portfolio_state.json"
        if not p.exists():
            return PortfolioState(as_of_date="")
        with open(p, "r", encoding="utf-8") as f:
            return PortfolioState.from_dict(json.load(f))

    def _save_state(self, state: PortfolioState) -> None:
        p = self.mvp_dir / "portfolio_state.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            json.dump(state.to_dict(), f, ensure_ascii=False, indent=2)

    def _load_account_profile(self) -> dict[str, Any]:
        p = self.mvp_dir / "account_profile.json"
        default = {
            "base_capital": 100000.0,
            "default_trade_amount": 20000.0,
            "flexible_max_capital": 200000.0,
            "allow_flexible_overweight": True,
            "total_capital_injected": 100000.0,
            "updated_at": "",
        }
        if not p.exists():
            return default
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
            merged = {**default, **{k: v for k, v in raw.items() if v is not None}}
            return merged
        except Exception:  # noqa: BLE001
            return default

    def _save_account_profile(self, profile: dict[str, Any]) -> None:
        p = self.mvp_dir / "account_profile.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        out = dict(profile)
        out["updated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M")
        p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    def update_account_profile(self, body: dict[str, Any]) -> dict[str, Any]:
        prof = self._load_account_profile()
        for key in ("base_capital", "default_trade_amount", "flexible_max_capital"):
            if key in body and body[key] is not None:
                val = float(body[key])
                if val <= 0:
                    return {"error": f"{key} 必须大于 0"}
                prof[key] = round(val, 2)
        if "allow_flexible_overweight" in body:
            prof["allow_flexible_overweight"] = bool(body["allow_flexible_overweight"])
        # If currently flat (no holdings) and base_capital changed, align live state cash/nav cleanly
        state = self._load_state()
        if not state.holdings and body.get("sync_cash_when_flat", True):
            state.cash = float(prof["base_capital"])
            state.nav = float(prof["base_capital"])
            prof["total_capital_injected"] = float(prof["base_capital"])
            self._save_state(state)
        self._save_account_profile(prof)
        return _json_safe({"ok": True, "profile": prof, "message": f"资金配置已更新：基础 ¥{prof['base_capital']:,.0f} · 单笔 ¥{prof['default_trade_amount']:,.0f} · 弹性上限 ¥{prof['flexible_max_capital']:,.0f}"})

    def _load_ledger_meta(self) -> dict[str, dict[str, Any]]:
        p = self.mvp_dir / "live_ledger_meta.json"
        if not p.exists():
            return {}
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            return {}

    def _save_ledger_meta(self, meta: dict[str, dict[str, Any]]) -> None:
        p = self.mvp_dir / "live_ledger_meta.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    def _load_manual_ready(self) -> list[dict[str, Any]]:
        p = self.mvp_dir / "manual_ready_pool.json"
        if not p.exists():
            return []
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
        except Exception:  # noqa: BLE001
            return []

    def _save_manual_ready(self, items: list[dict[str, Any]]) -> None:
        p = self.mvp_dir / "manual_ready_pool.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")

    def _canonical_code(self, raw_code: str) -> str:
        c = str(raw_code or "").strip()
        if not c:
            return ""
        low = c.lower()
        if low.startswith(("sh.", "sz.", "bj.")):
            return low
        if c.isdigit() and len(c) == 6:
            if c.startswith(("6", "9")):
                return f"sh.{c}"
            if c.startswith(("0", "3", "2")):
                return f"sz.{c}"
            return f"bj.{c}"
        r_code, _, _ = self._resolve_stock_identity(c)
        return r_code or c

    def _resolve_stock_identity(self, query: str) -> tuple[str, str, str]:
        q = query.strip()
        if not q:
            return "", "", ""
        matches = self.search_stocks(q, limit=1).get("items") or []
        if matches:
            m = matches[0]
            return str(m["code"]), str(m["code_name"]), str(m.get("board") or "")
        return q, q, ""

    def _get_scored_day_panels(
        self,
        trade_date: str,
        macro_gate: dict[str, Any] | None,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Load & cache the single-day full factor panel and ThreeLayerScoringOp scored reference."""
        mg = macro_gate or {}
        s_macro = float(mg.get("s_macro") if mg.get("s_macro") is not None else 12.0)
        cache_key = f"{trade_date}:{s_macro:.2f}"
        if cache_key in self._score_panel_cache:
            return self._score_panel_cache[cache_key]

        year = int(trade_date[:4])
        fac_p = self.data_root / "factors" / f"factors_{year}.parquet"
        bar_files = [
            str(self.data_root / "bars" / f"bars_{y}.parquet")
            for y in (year - 1, year)
            if (self.data_root / "bars" / f"bars_{y}.parquet").exists()
        ]
        if not fac_p.exists() or not bar_files:
            return pd.DataFrame(), pd.DataFrame()

        dt_end = datetime.strptime(trade_date[:10], "%Y-%m-%d")
        d_start = (dt_end - timedelta(days=18)).strftime("%Y-%m-%d")
        con = duckdb.connect(":memory:")
        try:
            fac_day = con.execute(
                f"SELECT * FROM read_parquet('{fac_p}') WHERE CAST(date AS DATE) = DATE '{trade_date[:10]}'"
            ).df()
            if fac_day.empty:
                return pd.DataFrame(), pd.DataFrame()
            fac_day["date"] = pd.to_datetime(fac_day["date"]).dt.strftime("%Y-%m-%d")
            bars_win = con.execute(
                f"""
                SELECT code, CAST(date AS DATE) AS date, open, high, low, close, turn, cum_adj_factor,
                       is_suspended, is_limit_down_close, is_failed_limit_up
                FROM read_parquet({bar_files})
                WHERE CAST(date AS DATE) >= DATE '{d_start}' AND CAST(date AS DATE) <= DATE '{trade_date[:10]}'
                ORDER BY code, date
                """
            ).df()
        finally:
            con.close()

        if bars_win.empty:
            return pd.DataFrame(), pd.DataFrame()
        bars_win["date"] = pd.to_datetime(bars_win["date"]).dt.strftime("%Y-%m-%d")
        bars_win["close_adj"] = bars_win["close"].astype(float) * bars_win["cum_adj_factor"].astype(float)
        bars_win["ret_5d"] = bars_win.groupby("code")["close_adj"].pct_change(5)
        bars_day = bars_win.loc[
            bars_win["date"] == trade_date[:10],
            [
                "code",
                "date",
                "open",
                "high",
                "low",
                "close",
                "turn",
                "cum_adj_factor",
                "ret_5d",
                "is_suspended",
                "is_limit_down_close",
                "is_failed_limit_up",
            ],
        ]
        panel = fac_day.merge(bars_day, on=["code", "date"], how="inner")

        macro_eval = MacroBaseEvaluation(
            trade_date=trade_date[:10],
            s_macro=s_macro,
            trend_pts=float(mg.get("trend_pts") or 0.0),
            funding_pts=float(mg.get("funding_pts") or 0.0),
            macro_liq_pts=float(mg.get("macro_liq_pts") or 0.0),
            env_slots=int(mg.get("env_slots") or 3),
            target_slots=int(mg.get("target_slots") or 3),
            target_exposure_pct=float(mg.get("target_exposure_pct") or 0.6),
            gate_mode=str(mg.get("gate_mode") or "STANDARD_ROTATION"),
            env_label=str(mg.get("env_label") or "ROTATION_NORMAL"),
            regime_state=str(mg.get("regime_state") or "ROTATION"),
            reasons=list(mg.get("reasons") or []),
            metrics=dict(mg.get("metrics") or {}),
        )
        scored_ref = ThreeLayerScoringOp.score_cross_section(panel, macro_eval, cfg=ThreeLayerConfig())
        # Keep cache bounded to 2 latest keys
        if len(self._score_panel_cache) >= 2:
            self._score_panel_cache.clear()
        self._score_panel_cache[cache_key] = (panel, scored_ref)
        return panel, scored_ref

    def score_stocks_objectively(
        self,
        codes: list[str],
        trade_date: str | None = None,
        macro_gate: dict[str, Any] | None = None,
    ) -> dict[str, dict[str, Any]]:
        """Score any list of stock codes using the EXACT same ThreeLayerScoringOp ruler & produce objective risk warnings."""
        canon_map = {c.strip(): self._canonical_code(c) for c in codes if c and c.strip()}
        uniq = sorted({v for v in canon_map.values() if v})
        if not uniq:
            return {}
        ref_date = (trade_date or self._data_watermarks().get("latest_factor_date") or "").strip()[:10]
        if not ref_date:
            return {}
        panel, scored_ref = self._get_scored_day_panels(ref_date, macro_gate)
        if panel.empty or scored_ref.empty:
            return {}

        c = ThreeLayerConfig()
        s_macro_val = float((macro_gate or {}).get("s_macro") if (macro_gate or {}).get("s_macro") is not None else 12.0)
        scored_by_code = {str(r["code"]): r for _, r in scored_ref.iterrows()}
        raw_by_code = {str(r["code"]): r for _, r in panel.loc[panel["code"].isin(uniq)].iterrows()}

        def _emp_rank(col: str, val: Any, higher_better: bool) -> float:
            if val is None or pd.isna(val):
                return 0.5
            s = pd.to_numeric(scored_ref[col], errors="coerce").dropna().to_numpy(dtype=np.float64)
            if len(s) == 0:
                return 0.5
            v = float(val)
            pct = float(np.mean(s <= v))
            return pct if higher_better else (1.0 - pct)

        results: dict[str, dict[str, Any]] = {}
        for code in uniq:
            raw = raw_by_code.get(code)
            if raw is None:
                continue
            sr = scored_by_code.get(code)
            passes_hard = sr is not None
            risks: list[str] = []

            if sr is not None:
                s_meso = float(sr["s_meso"])
                s_micro = float(sr["s_micro"])
                s_spear = float(sr["s_spear"])
                s_shield = float(sr["s_shield"])
                total = float(sr["total_score"])
                passes_gate = bool(sr["passes_gate"])
            else:
                # Score objectively against the exact same cross-section distribution
                s_meso = round(
                    15.0 * _emp_rank("ind_profit_yoy_med", raw.get("ind_profit_yoy_med"), True)
                    + 7.0 * _emp_rank("ind_above_ma20_pct", raw.get("ind_above_ma20_pct"), True),
                    2,
                )
                r_turn_p = _emp_rank("turn_level_5d", raw.get("turn_level_5d"), True)
                r_ivol_p = _emp_rank("ivol_20d", raw.get("ivol_20d"), True)
                s_spear = round(
                    12.0 * _emp_rank("pos_250d", raw.get("pos_250d"), True)
                    + 10.0 * _emp_rank("profit_yoy_pit", raw.get("profit_yoy_pit"), True)
                    + 5.0 * _emp_rank("pb_pct_3y", raw.get("pb_pct_3y"), True),
                    2,
                )
                s_shield = round(
                    6.0 * (1.0 - r_turn_p)
                    + 5.0 * (1.0 - r_ivol_p)
                    + 3.5 * _emp_rank("turn_cv_20d", raw.get("turn_cv_20d"), False)
                    + 3.5 * _emp_rank("vol_price_corr_20d", raw.get("vol_price_corr_20d"), False)
                    + 3.0 * _emp_rank("stock_vs_ind_5d", raw.get("stock_vs_ind_5d"), False),
                    2,
                )
                s_micro = round(s_spear + s_shield, 2)
                total = round(s_macro_val + s_meso + s_micro, 2)
                passes_gate = False

                # Collect human-readable objective risk reasons (no internal variable names)
                if not bool(raw.get("is_tradable_universe", False)):
                    risks.append("非正常交易标的（如ST/次新/停牌）")
                if bool(raw.get("fin_risk_flag", False)):
                    risks.append("存在财务风险提示")
                mcap_log = float(raw.get("circ_mcap_log") or 0.0)
                if mcap_log < float(np.log10(c.min_circ_mcap_yi)):
                    risks.append("流通市值偏小，波动风险较大")
                amt10 = float(raw.get("amt_ma10") or 0.0)
                if amt10 < c.min_amt_ma10_yi * 1e8:
                    risks.append("近期成交额偏低，流动性不足")
                t5 = float(raw.get("turn_level_5d") or 0.0)
                if t5 > c.max_turn_5d:
                    risks.append("近期换手过高，注意过热回落")
                elif t5 < c.min_turn_5d:
                    if amt10 >= 5e8:
                        risks.append("大市值低换手蓝筹（未入活跃波段池，波段弹性偏慢）")
                    else:
                        risks.append("换手偏低，资金关注度不足")
                if float(raw.get("one_word_cnt_20d") or 0.0) > float(c.max_one_word_20d):
                    risks.append("近期出现多次一字板，追高风险大")

            # Plan B microstructure & overheating risk checks (applied objectively to ALL stocks, incl. holdings)
            turn_1d = float(raw.get("turn") or 0.0) if pd.notna(raw.get("turn")) else 0.0
            ret_20d_val = float(raw.get("ret_20d") or 0.0) if pd.notna(raw.get("ret_20d")) else 0.0
            close_raw = float(raw.get("close") or 0.0) if pd.notna(raw.get("close")) else 0.0
            if turn_1d >= 20.0:
                risks.append(f"单日换手率超20%（{turn_1d:.1f}%），放量过热/见顶风险高")
            elif turn_1d > c.max_turn_1d:
                risks.append(f"单日换手偏高（{turn_1d:.1f}% > 18%），不宜追高")
            if ret_20d_val > c.max_ret_20d:
                risks.append(f"近20日涨幅超50%（+{ret_20d_val * 100:.0f}%），警惕鱼尾追高")
            if bool(raw.get("is_failed_limit_up", False)):
                risks.append("当日炸板回落，注意次日抛压")
            if bool(raw.get("is_limit_down_close", False)):
                risks.append("当日跌停，注意流动性与补跌风险")
            if bool(raw.get("is_suspended", False)) and not any("停牌" in r for r in risks):
                risks.append("当日停牌，无法交易")
            if 0.0 < close_raw < c.min_close_price:
                risks.append(f"低价股（<{c.min_close_price:.0f}元），注意面值退市风险")

            if not bool(raw.get("above_ma20", True)):
                risks.append("股价在20日均线下方，短期趋势偏弱")
            if total < c.hold_floor:
                risks.append("综合评分偏低（低于56分警戒线）")
            elif total < c.buy_floor:
                risks.append("综合评分未达68分常规买入线")
            elif passes_hard and not passes_gate:
                risks.append("短期波动、换手或节奏未满足常规买点")

            if passes_hard and passes_gate and total >= c.buy_floor:
                advice = "综合评分达标，可按参考开盘区间与建议仓位执行"
            elif passes_hard and total >= c.hold_floor:
                advice = "评分中等，若决定参与建议轻仓试探并严守止损"
            else:
                advice = "当前评分偏弱或存在风险项；尊重你的判断，但建议控制仓位、设好止损，若走势未转强宜逢高减仓"

            atr20 = float(raw.get("atr20_pct") or 0.03)
            stop_ret = -min(0.18, max(0.08, 4.0 * atr20))
            est_stop_px = round(close_raw * (1.0 + stop_ret), 2) if close_raw > 0 else None

            def _opt_f(key: str) -> float | None:
                v = raw.get(key)
                if v is None or pd.isna(v):
                    return None
                fv = float(v)
                return fv if np.isfinite(fv) else None

            core_factors = {
                "ind_profit_yoy_med": _opt_f("ind_profit_yoy_med"),
                "ind_above_ma20_pct": _opt_f("ind_above_ma20_pct"),
                "pos_250d": _opt_f("pos_250d"),
                "profit_yoy_pit": _opt_f("profit_yoy_pit"),
                "pb_pct_3y": _opt_f("pb_pct_3y"),
                "turn_level_5d": _opt_f("turn_level_5d"),
                "ivol_20d": _opt_f("ivol_20d"),
                "turn_cv_20d": _opt_f("turn_cv_20d"),
                "vol_price_corr_20d": _opt_f("vol_price_corr_20d"),
                "stock_vs_ind_5d": _opt_f("stock_vs_ind_5d"),
                "turn_1d": _opt_f("turn"),
                "ret_20d": _opt_f("ret_20d"),
                "ret_5d": _opt_f("ret_5d"),
                "amt_ma10": _opt_f("amt_ma10"),
            }

            results[code] = {
                "code": code,
                "trade_date": ref_date,
                "industry_name": str(raw.get("industry_name") or ""),
                "score": round(total, 2),
                "passes_hard_filter": passes_hard,
                "passes_gate": passes_gate,
                "passes_buy_floor": total >= c.buy_floor and passes_hard and passes_gate,
                "score_breakdown": {
                    "s_macro": round(s_macro_val, 2),
                    "s_meso": round(s_meso, 2),
                    "s_micro": round(s_micro, 2),
                    "s_spear": round(s_spear, 2),
                    "s_shield": round(s_shield, 2),
                    "passes_buy_floor": total >= c.buy_floor and passes_hard and passes_gate,
                },
                "core_factors": core_factors,
                "close_raw": round(close_raw, 2) if close_raw > 0 else None,
                "est_stop_price_raw": est_stop_px,
                "est_stop_ret": round(stop_ret, 4),
                "risk_warnings": risks,
                "advice": advice,
            }
        # Map back to both canonical code and any raw input alias (e.g. '300573' -> same score dict)
        for raw_c, can_c in canon_map.items():
            if can_c in results and raw_c not in results:
                results[raw_c] = results[can_c]
        return results

    def get_stock_score(self, query: str) -> dict[str, Any]:
        code, code_name, board = self._resolve_stock_identity(query)
        if not code:
            return {"error": "未找到该股票"}
        state = self._load_state()
        ref_date = state.as_of_date or self._data_watermarks().get("latest_factor_date") or ""
        scored = self.score_stocks_objectively([code], ref_date, state.macro_gate).get(code)
        quotes = self._load_latest_quotes_and_industries([code], ref_date).get(code, {})
        close_raw = (scored or {}).get("close_raw") or quotes.get("close_raw")
        open_low = round(close_raw * 0.965, 2) if close_raw else None
        open_high = round(close_raw * 1.05, 2) if close_raw else None
        manual_ready = self._load_manual_ready()
        return _json_safe(
            {
                "code": code,
                "code_name": code_name,
                "board": board,
                "trade_date": ref_date,
                "industry_name": (scored or {}).get("industry_name") or quotes.get("industry_name") or "",
                "latest_close_raw": close_raw,
                "open_guard_low_raw": open_low,
                "open_guard_high_raw": open_high,
                "score": (scored or {}).get("score"),
                "score_breakdown": (scored or {}).get("score_breakdown") or {},
                "core_factors": (scored or {}).get("core_factors") or {},
                "passes_buy_floor": bool((scored or {}).get("passes_buy_floor")),
                "passes_hard_filter": bool((scored or {}).get("passes_hard_filter")),
                "passes_gate": bool((scored or {}).get("passes_gate")),
                "risk_warnings": (scored or {}).get("risk_warnings") or [],
                "advice": (scored or {}).get("advice") or "暂无当日评分数据",
                "est_stop_price_raw": (scored or {}).get("est_stop_price_raw"),
                "is_held": any(h.code == code for h in state.holdings),
                "is_in_ready": any(r.code == code for r in state.ready_buy_pool) or any(m["code"] == code for m in manual_ready),
            }
        )

    def manage_manual_ready(self, body: dict[str, Any]) -> dict[str, Any]:
        action = str(body.get("action", "ADD")).upper()
        raw_q = str(body.get("code", "")).strip()
        if not raw_q:
            return {"error": "请填写股票代码或名称"}
        code, code_name, board = self._resolve_stock_identity(raw_q)
        items = self._load_manual_ready()

        if action == "REMOVE":
            new_items = [x for x in items if x.get("code") != code]
            self._save_manual_ready(new_items)
            return _json_safe({"ok": True, "message": f"已从待买池移出 {code_name} ({code})"})

        if action == "ADD":
            now_ts = datetime.now().strftime("%Y-%m-%d %H:%M")
            today_d = self._load_state().as_of_date or datetime.now().strftime("%Y-%m-%d")
            note = str(body.get("note", "")).strip()
            existing = next((x for x in items if x.get("code") == code), None)
            if existing:
                if note:
                    existing["note"] = note
                existing["updated_at"] = now_ts
            else:
                items.append(
                    {
                        "code": code,
                        "code_name": str(body.get("code_name") or code_name or code),
                        "board": board,
                        "added_at": now_ts,
                        "added_date": today_d,
                        "note": note,
                    }
                )
            self._save_manual_ready(items)
            sc = self.get_stock_score(code)
            sc_txt = f"（客观评分 {sc['score']:.1f} 分）" if sc.get("score") is not None else ""
            return _json_safe({"ok": True, "message": f"已手动加入待买池：{code_name} ({code}){sc_txt}", "score_info": sc})

        return {"error": f"不支持的操作: {action}"}

    def _compute_nav_sizing(
        self,
        state: PortfolioState,
        profile: dict[str, Any],
        enriched_holdings: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Compute NAV-adjusted slot recommendation anchored strictly to base_capital + live realized/unrealized PnL."""
        base_cap = float(profile.get("base_capital") or 100000.0)
        max_slots = max(1, int(state.max_slots or 5))
        realized_pnl = 0.0
        t_path = self.mvp_dir / "portfolio_trades.parquet"
        if t_path.exists():
            try:
                tdf = pd.read_parquet(t_path)
                if not tdf.empty and "pnl" in tdf.columns:
                    realized_pnl = float(tdf["pnl"].fillna(0.0).sum())
            except Exception:  # noqa: BLE001
                realized_pnl = 0.0
        unrealized_pnl = sum(float(h.get("est_pnl") or 0.0) for h in enriched_holdings)
        invested_cost = sum(float(h.get("cost_basis") or 0.0) for h in enriched_holdings)
        invested_mv = sum(float(h.get("est_market_value") or h.get("cost_basis") or 0.0) for h in enriched_holdings)

        # Benchmark NAV always anchors to base_capital + live P&L (unaffected by temporary manual overweight)
        strategy_nav = round(max(1000.0, base_cap + realized_pnl + unrealized_pnl), 2)
        recommended_slot_budget = round(strategy_nav / max_slots, 0)
        nav_ret = (strategy_nav / base_cap - 1.0) if base_cap > 0 else 0.0
        return {
            "base_capital": round(base_cap, 2),
            "strategy_nav": strategy_nav,
            "nav_return_pct": round(nav_ret, 4),
            "realized_pnl": round(realized_pnl, 2),
            "unrealized_pnl": round(unrealized_pnl, 2),
            "recommended_slot_budget": recommended_slot_budget,
            "invested_cost": round(invested_cost, 2),
            "invested_mv": round(invested_mv, 2),
            "actual_exposure_vs_nav": round(invested_mv / max(1.0, strategy_nav), 4),
        }

    @staticmethod
    def _fmt_file_mtime(path: Path) -> str:
        if not path.exists():
            return ""
        return datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d %H:%M")

    @staticmethod
    def _fmt_iso_local(iso_str: str) -> str:
        if not iso_str:
            return ""
        try:
            dt = datetime.fromisoformat(iso_str.replace("Z", "+00:00"))
            return dt.astimezone().strftime("%Y-%m-%d %H:%M")
        except Exception:  # noqa: BLE001
            return iso_str[:16].replace("T", " ")

    def _build_system_status(self) -> dict[str, Any]:
        con = duckdb.connect(":memory:")
        bars_info: dict[str, Any] = {"start_date": "", "end_date": "", "trading_days": 0}
        fac_info: dict[str, Any] = {"start_date": "", "end_date": "", "trading_days": 0}
        macro_info: dict[str, Any] = {"start_date": "", "end_date": ""}
        fin_info: dict[str, Any] = {"latest_pub_date": "", "latest_stat_date": "", "quarter_label": ""}
        try:
            if list((self.data_root / "bars").glob("bars_*.parquet")):
                bar_glob = str(self.data_root / "bars" / "bars_*.parquet")
                r = con.execute(
                    f"SELECT MIN(CAST(date AS DATE)), MAX(CAST(date AS DATE)), COUNT(DISTINCT CAST(date AS DATE)) "
                    f"FROM read_parquet('{bar_glob}')"
                ).fetchone()
                if r and r[0]:
                    bars_info = {"start_date": str(r[0])[:10], "end_date": str(r[1])[:10], "trading_days": int(r[2] or 0)}
            if list((self.data_root / "factors").glob("factors_*.parquet")):
                fac_glob = str(self.data_root / "factors" / "factors_*.parquet")
                r = con.execute(
                    f"SELECT MIN(CAST(date AS DATE)), MAX(CAST(date AS DATE)), COUNT(DISTINCT CAST(date AS DATE)) "
                    f"FROM read_parquet('{fac_glob}')"
                ).fetchone()
                if r and r[0]:
                    fac_info = {"start_date": str(r[0])[:10], "end_date": str(r[1])[:10], "trading_days": int(r[2] or 0)}
            mac_p = self.data_root / "factors" / "macro_regime_daily.parquet"
            if mac_p.exists():
                r = con.execute(f"SELECT MIN(CAST(date AS DATE)), MAX(CAST(date AS DATE)) FROM read_parquet('{mac_p}')").fetchone()
                if r and r[0]:
                    macro_info = {"start_date": str(r[0])[:10], "end_date": str(r[1])[:10]}
            fin_p = self.data_root / "financials" / "pit_financials.parquet"
            if fin_p.exists():
                r = con.execute(f"SELECT MAX(CAST(pub_date AS DATE)), MAX(CAST(stat_date AS DATE)) FROM read_parquet('{fin_p}')").fetchone()
                if r and r[0]:
                    pub_s = str(r[0])[:10]
                    stat_s = str(r[1])[:10] if r[1] else ""
                    q_lbl = ""
                    if len(stat_s) >= 7:
                        mo = int(stat_s[5:7])
                        q_lbl = f"{stat_s[:4]}Q{(mo - 1) // 3 + 1}"
                    fin_info = {"latest_pub_date": pub_s, "latest_stat_date": stat_s, "quarter_label": q_lbl}
        finally:
            con.close()

        sync_at = ""
        sync_provider = ""
        sync_p = self.data_root / "meta" / "sync_state.json"
        if sync_p.exists():
            try:
                ss = json.loads(sync_p.read_text(encoding="utf-8"))
                sync_at = self._fmt_iso_local(str(ss.get("updated_at") or ""))
                sync_provider = str(ss.get("provider") or "")
            except Exception:  # noqa: BLE001
                sync_at = self._fmt_file_mtime(sync_p)

        wf_path = self.mvp_dir / "walkforward_report_latest.json"
        wf_window = ""
        if wf_path.exists():
            try:
                wf_window = str(json.loads(wf_path.read_text(encoding="utf-8")).get("window") or "")
            except Exception:  # noqa: BLE001
                wf_window = ""

        state_p = self.mvp_dir / "portfolio_state.json"
        return {
            "bars": bars_info,
            "factors": fac_info,
            "macro": macro_info,
            "financials": fin_info,
            "last_sync_at": sync_at,
            "sync_provider": sync_provider,
            "state_refreshed_at": self._fmt_file_mtime(state_p),
            "strategy": {
                "id": "SINGLE_S01_B7",
                "name": "三层统一景气强趋势 70/30",
                "version": "v1.0（已定案锁定）",
                "locked_at": "2026-12-15",
                "dev_window": "2016–2022",
                "blind_window": "2023–2026",
                "backtest_window": wf_window,
                "backtest_updated_at": self._fmt_file_mtime(wf_path),
            },
        }

    def _load_pool_entry_times(self, codes: list[str], as_of_date: str | None) -> dict[str, dict[str, Any]]:
        """Lookup when each candidate stock recently entered Ready Buy / Watch pools."""
        uniq = sorted({c.strip() for c in codes if c and c.strip()})
        if not uniq or not as_of_date:
            return {}
        ph_path = self.mvp_dir / "pool_history_ledger.parquet"
        if not ph_path.exists():
            return {}
        try:
            dt_end = datetime.strptime(as_of_date[:10], "%Y-%m-%d")
            d_cut = (dt_end - timedelta(days=20)).strftime("%Y-%m-%d")
            con = duckdb.connect(":memory:")
            placeholders = ", ".join(["?"] * len(uniq))
            df = con.execute(
                f"""
                SELECT code, pool_type, CAST(enter_date AS VARCHAR) AS enter_date
                FROM read_parquet('{ph_path}')
                WHERE code IN ({placeholders})
                  AND CAST(enter_date AS VARCHAR) >= ?
                  AND CAST(enter_date AS VARCHAR) <= ?
                ORDER BY enter_date ASC
                """,
                [*uniq, d_cut, as_of_date[:10]],
            ).df()
            con.close()
        except Exception:  # noqa: BLE001
            return {}
        out: dict[str, dict[str, Any]] = {}
        if df.empty:
            return out
        for code, grp in df.groupby("code"):
            all_dates = sorted({str(x)[:10] for x in grp["enter_date"]})
            ready_dates = sorted({str(x)[:10] for x in grp.loc[grp["pool_type"] == "READY_BUY", "enter_date"]})
            watch_dates = sorted({str(x)[:10] for x in grp.loc[grp["pool_type"] == "WATCH", "enter_date"]})
            out[str(code)] = {
                "first_seen_recent_date": all_dates[0] if all_dates else "",
                "first_ready_recent_date": ready_dates[0] if ready_dates else "",
                "first_watch_recent_date": watch_dates[0] if watch_dates else "",
                "recent_days_in_pool": len(all_dates),
                "recent_ready_days": len(ready_dates),
            }
        return out

    def _data_watermarks(self) -> dict[str, Any]:
        con = duckdb.connect(":memory:")
        out: dict[str, Any] = {"latest_bar_date": "", "latest_factor_date": "", "latest_regime": ""}
        bar_glob = str(self.data_root / "bars" / "bars_*.parquet")
        if list((self.data_root / "bars").glob("bars_*.parquet")):
            d = con.execute(f"SELECT MAX(CAST(date AS DATE)) FROM read_parquet('{bar_glob}')").fetchone()[0]
            out["latest_bar_date"] = str(d)[:10] if d else ""
        fac_glob = str(self.data_root / "factors" / "factors_*.parquet")
        if list((self.data_root / "factors").glob("factors_*.parquet")):
            d = con.execute(f"SELECT MAX(CAST(date AS DATE)) FROM read_parquet('{fac_glob}')").fetchone()[0]
            out["latest_factor_date"] = str(d)[:10] if d else ""
        mkt_p = self.data_root / "factors" / "market_regime_daily.parquet"
        if mkt_p.exists():
            row = con.execute(
                f"SELECT CAST(date AS DATE), regime_state, mkt_vol_ratio_60, mkt_above_ma20_pct "
                f"FROM read_parquet('{mkt_p}') ORDER BY date DESC LIMIT 1"
            ).fetchone()
            if row:
                out["latest_regime_date"] = str(row[0])[:10]
                out["latest_regime"] = str(row[1])
                out["mkt_vol_ratio_60"] = round(float(row[2]), 2) if row[2] is not None else None
                out["mkt_above_ma20_pct"] = round(float(row[3]), 3) if row[3] is not None else None
        con.close()
        return out

    def get_overview(self) -> dict[str, Any]:
        state = self._load_state()
        repo = HypothesisRepository(self.mvp_dir / "hypotheses_pool.json")
        hyps = repo.load()
        status_counts = HypothesisRepository._count_statuses(hyps)

        shadow = ShadowLedgerStore(self.mvp_dir / "strategy_shadow_ledger.parquet")
        shadow.load()
        pool_hist = PoolHistoryStore(self.mvp_dir / "pool_history_ledger.parquet")
        pool_hist.load()

        wf_path = self.mvp_dir / "walkforward_report_latest.json"
        wf_metrics = json.load(open(wf_path, "r", encoding="utf-8")) if wf_path.exists() else {}

        eq_path = self.mvp_dir / "portfolio_equity_curve.parquet"
        equity_curve: list[dict[str, Any]] = []
        if eq_path.exists():
            eq_df = pd.read_parquet(eq_path)
            if not eq_df.empty:
                # Downsample gently only if > 800 points for crisp Canvas rendering
                if len(eq_df) > 800:
                    idx = np.linspace(0, len(eq_df) - 1, 800, dtype=int)
                    eq_df = eq_df.iloc[idx]
                equity_curve = eq_df[["date", "nav", "hs300_nav", "exposure_pct", "regime_state", "n_holdings"]].to_dict(orient="records")

        trades_path = self.mvp_dir / "portfolio_trades.parquet"
        n_trades = len(pd.read_parquet(trades_path)) if trades_path.exists() else 0

        return _json_safe(
            {
                "watermarks": self._data_watermarks(),
                "system_status": self._build_system_status(),
                "account_profile": self._load_account_profile(),
                "data_origin": "HISTORICAL_BACKTEST",
                "portfolio_state": state.to_dict(),
                "pool_counts": {
                    "holdings_active": len(state.holdings),
                    "holdings_max": state.max_slots,
                    "holdings_closed_trades": n_trades,
                    "ready_buy_active": len(state.ready_buy_pool),
                    "ready_buy_history": sum(1 for r in pool_hist.records if r.pool_type == "READY_BUY"),
                    "watch_active": len(state.watchlist),
                    "watch_history": sum(1 for r in pool_hist.records if r.pool_type == "WATCH"),
                    "strategy_status": status_counts,
                    "shadow_summary": shadow.summary_counts(),
                },
                "walkforward_metrics": wf_metrics,
                "equity_curve": equity_curve,
                "jobs": self.jobs.list_jobs(),
            }
        )

    def _load_latest_quotes_and_industries(
        self,
        codes: list[str],
        as_of_date: str | None = None,
    ) -> dict[str, dict[str, Any]]:
        """Read-only fast DuckDB lookup for real unadjusted RMB close, adj factor & industry."""
        canon_map = {c.strip(): self._canonical_code(c) for c in codes if c and c.strip()}
        uniq = sorted({v for v in canon_map.values() if v})
        if not uniq:
            return {}
        ref_date = (as_of_date or self._data_watermarks().get("latest_bar_date") or "").strip()[:10]
        if not ref_date:
            return {}
        try:
            year = int(ref_date[:4])
        except ValueError:
            return {}

        bar_files = [
            str(self.data_root / "bars" / f"bars_{y}.parquet")
            for y in (year - 1, year)
            if (self.data_root / "bars" / f"bars_{y}.parquet").exists()
        ]
        fac_files = [
            str(self.data_root / "factors" / f"factors_{y}.parquet")
            for y in (year - 1, year)
            if (self.data_root / "factors" / f"factors_{y}.parquet").exists()
        ]
        out: dict[str, dict[str, Any]] = {}
        con = duckdb.connect(":memory:")
        try:
            placeholders = ", ".join(["?"] * len(uniq))
            if bar_files:
                bdf = con.execute(
                    f"""
                    SELECT code, CAST(date AS DATE) AS bar_date, close, pct_chg, turn, amount,
                           cum_adj_factor, circ_mcap
                    FROM (
                        SELECT *, ROW_NUMBER() OVER (PARTITION BY code ORDER BY date DESC) AS rn
                        FROM read_parquet({bar_files})
                        WHERE code IN ({placeholders}) AND CAST(date AS DATE) <= DATE '{ref_date}'
                    ) t
                    WHERE rn = 1
                    """,
                    uniq,
                ).df()
                for _, r in bdf.iterrows():
                    c = str(r["code"])
                    out[c] = {
                        "bar_date": str(r["bar_date"])[:10],
                        "close_raw": round(float(r["close"]), 2) if pd.notna(r["close"]) else None,
                        "pct_chg": round(float(r["pct_chg"]), 2) if pd.notna(r["pct_chg"]) else None,
                        "turn": round(float(r["turn"]), 2) if pd.notna(r["turn"]) else None,
                        "amount": float(r["amount"]) if pd.notna(r["amount"]) else None,
                        "cum_adj_factor": float(r["cum_adj_factor"]) if pd.notna(r["cum_adj_factor"]) else 1.0,
                        "circ_mcap": float(r["circ_mcap"]) if pd.notna(r["circ_mcap"]) else None,
                    }
            if fac_files:
                fdf = con.execute(
                    f"""
                    SELECT code, industry_name, atr20_pct
                    FROM (
                        SELECT code, industry_name, atr20_pct,
                               ROW_NUMBER() OVER (PARTITION BY code ORDER BY date DESC) AS rn
                        FROM read_parquet({fac_files})
                        WHERE code IN ({placeholders}) AND CAST(date AS DATE) <= DATE '{ref_date}'
                    ) t
                    WHERE rn = 1
                    """,
                    uniq,
                ).df()
                for _, r in fdf.iterrows():
                    c = str(r["code"])
                    rec = out.setdefault(c, {})
                    if pd.notna(r["industry_name"]) and str(r["industry_name"]).strip():
                        rec["industry_name"] = str(r["industry_name"])
                    if pd.notna(r["atr20_pct"]):
                        rec["atr20_pct"] = float(r["atr20_pct"])
        finally:
            con.close()
        for raw_c, can_c in canon_map.items():
            if can_c in out and raw_c not in out:
                out[raw_c] = out[can_c]
        return out

    def _enrich_holding(
        self,
        h_dict: dict[str, Any],
        rev: dict[str, Any],
        q: dict[str, Any],
        meta: dict[str, Any] | None = None,
        obj_score: dict[str, Any] | None = None,
        recommended_slot_budget: float = 20000.0,
    ) -> dict[str, Any]:
        item = dict(h_dict)
        af = float(q.get("cum_adj_factor") or 1.0)
        close_raw = q.get("close_raw")
        entry_adj = float(item.get("entry_price_adj") or 0.0)
        entry_raw = round(entry_adj / af, 2) if (entry_adj > 0 and af > 0) else None
        # Guard against legacy manual entries that were recorded without adj scaling
        if close_raw and entry_raw and (entry_raw < close_raw * 0.25 or entry_raw > close_raw * 4.0):
            entry_raw = round(entry_adj, 2)
        stop_ret = float(item.get("current_stop_ret") or -0.10)
        if obj_score and obj_score.get("est_stop_ret"):
            stop_ret = float(obj_score["est_stop_ret"])
        stop_price_raw = round(entry_raw * (1.0 + stop_ret), 2) if entry_raw else (obj_score.get("est_stop_price_raw") if obj_score else None)
        cur_ret = rev.get("cur_ret")
        if cur_ret is None and close_raw and entry_raw and entry_raw > 0:
            cur_ret = round(close_raw / entry_raw - 1.0, 4)
        cost_basis = float(item.get("cost_basis") or 0.0)
        est_mv = round(cost_basis * (1.0 + float(cur_ret)), 2) if cur_ret is not None else round(cost_basis, 2)

        # Real A-share shares estimate
        raw_shares = round(float(item.get("shares") or 0.0) * af)
        if entry_raw and entry_raw > 0 and cost_basis > 0:
            est_real_shares = round(cost_basis / entry_raw)
            if raw_shares <= 0 or abs(raw_shares - est_real_shares) > max(200, est_real_shares * 0.25):
                raw_shares = est_real_shares

        m = meta or {}
        src_hint = str(m.get("source") or "")
        origin = str(
            m.get("origin")
            or ("MANUAL" if ("手动" in src_hint or str(item.get("hypothesis_id") or "") == "MANUAL") else "SYSTEM")
        ).upper()
        if origin not in ("SYSTEM", "MANUAL"):
            origin = "MANUAL"

        # Objective score & risk/advice (always identical ruler!)
        rv_merged = dict(rev or {})
        live_score = rv_merged.get("holding_score")
        if (live_score is None or float(live_score) <= 0.0) and obj_score and obj_score.get("score") is not None:
            live_score = float(obj_score["score"])
            rv_merged["holding_score"] = live_score
        risks = list((obj_score or {}).get("risk_warnings") or [])
        if recommended_slot_budget > 0 and cost_basis > recommended_slot_budget * 1.45:
            risks.append(f"单票投入 ¥{cost_basis:,.0f} 高于当前单笔建议（¥{recommended_slot_budget:,.0f}），注意仓位集中")

        advice = ""
        if rv_merged.get("status") == "HARD_EXIT":
            advice = "综合评分已跌破离场线，建议次日开盘卖出"
        elif rv_merged.get("status") == "SUGGEST_SWITCH":
            advice = f"综合评分落后于待买前列，建议择机换仓（可参考 {rv_merged.get('top_ready_name') or '待买前列'}）"
        elif rv_merged.get("status") == "WARN_WEAK":
            advice = "评分临近警戒线，建议密切关注，跌破参考止损价果断风控"
        elif obj_score and obj_score.get("advice"):
            advice = str(obj_score["advice"])
        else:
            advice = "评分正常，继续持有并关注参考止损价"

        item["industry_name"] = q.get("industry_name") or (obj_score or {}).get("industry_name") or item.get("industry_name") or ""
        item["latest_close_raw"] = close_raw
        item["latest_pct_chg"] = q.get("pct_chg")
        item["cum_adj_factor"] = af
        item["entry_price_raw"] = entry_raw
        item["real_shares"] = int(raw_shares)
        item["stop_price_raw"] = stop_price_raw
        item["cur_ret"] = cur_ret
        item["est_market_value"] = est_mv
        item["est_pnl"] = round(est_mv - cost_basis, 2)
        item["origin"] = origin
        item["origin_label"] = "手动" if origin == "MANUAL" else "系统"
        item["holding_added_at"] = m.get("added_at") or item.get("entry_date") or ""
        item["holding_source"] = m.get("source") or ("手动录入" if origin == "MANUAL" else "系统入选")
        item["add_count"] = int(m.get("add_count") or 1)
        item["objective_score"] = live_score
        item["risk_warnings"] = risks
        item["advice"] = advice
        item["review"] = rv_merged
        return item

    def _enrich_ready_item(
        self,
        r_dict: dict[str, Any],
        q: dict[str, Any],
        kept_industries: dict[str, str],
        slot_budget: float,
        pool_time: dict[str, Any] | None = None,
        refreshed_at: str = "",
        origin: str = "SYSTEM",
        obj_score: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        item = dict(r_dict)
        close_raw = q.get("close_raw") or (obj_score or {}).get("close_raw")
        if close_raw is None and item.get("trigger_low_raw"):
            close_raw = float(item["trigger_low_raw"])
        min_gap = float(item.get("min_open_gap", -0.035))
        max_gap = float(item.get("max_open_gap", 0.05))
        open_low = round(close_raw * (1.0 + min_gap), 2) if close_raw else None
        open_high = round(close_raw * (1.0 + max_gap), 2) if close_raw else None

        ind = item.get("industry_name") or (obj_score or {}).get("industry_name") or q.get("industry_name") or ""
        item["industry_name"] = ind
        item["latest_close_raw"] = close_raw
        item["latest_pct_chg"] = q.get("pct_chg")
        item["cum_adj_factor"] = float(q.get("cum_adj_factor") or 1.0)
        item["open_guard_low_raw"] = open_low
        item["open_guard_high_raw"] = open_high

        if obj_score and obj_score.get("score") is not None:
            item["score"] = float(obj_score["score"])
            item["score_breakdown"] = obj_score.get("score_breakdown") or item.get("score_breakdown") or {}

        bd = item.get("score_breakdown") or {}
        score_val = float(item.get("score") or 0.0)
        passes_hard = True if obj_score is None else bool(obj_score.get("passes_hard_filter", True))
        passes_floor = bool(bd.get("passes_buy_floor", score_val >= 68.0)) and passes_hard
        conflict_holder = kept_industries.get(ind) if ind else None

        risks = list((obj_score or {}).get("risk_warnings") or [])
        if not passes_floor and not any("68" in r or "56" in r for r in risks):
            risks.append("评分未达 68 分参考线")
        if conflict_holder:
            risks.append(f"与持仓「{conflict_holder}」同属{ind}，注意行业集中")

        block_reason = ""
        if not passes_floor:
            block_reason = "评分未达 68 分参考线"
        elif conflict_holder:
            block_reason = f"与持仓「{conflict_holder}」同属{ind}"

        advice = (obj_score or {}).get("advice") or (
            "评分达标，开盘价落入参考区间可按建议仓位执行"
            if (passes_floor and not conflict_holder)
            else "当前仅建议观察；若决定手动参与请控制仓位并设好止损"
        )

        item["origin"] = origin
        item["origin_label"] = "手动" if origin == "MANUAL" else "系统"
        item["passes_buy_floor"] = passes_floor
        item["industry_conflict"] = bool(conflict_holder)
        item["industry_conflict_with"] = conflict_holder or ""
        item["can_buy_now"] = passes_floor and (not conflict_holder)
        item["block_reason"] = block_reason
        item["risk_warnings"] = risks
        item["advice"] = advice
        item["suggested_budget"] = round(slot_budget, 0)
        if close_raw and close_raw > 0 and slot_budget > 0:
            est_lots = max(1, int(round(slot_budget / (close_raw * 100.0))))
            item["est_shares_lot"] = est_lots * 100
            item["est_lot_amount"] = round(est_lots * 100 * close_raw, 0)
        else:
            item["est_shares_lot"] = None
            item["est_lot_amount"] = None

        pt = pool_time or {}
        trig = str(item.get("trigger_date") or item.get("added_date") or "")
        first_seen = pt.get("first_seen_recent_date") or trig
        first_watch = pt.get("first_watch_recent_date") or ""
        ready_days = int(pt.get("recent_ready_days") or 1)
        src_raw = str(item.get("source") or "NEW_SIGNAL")
        if origin == "MANUAL":
            src_lbl = f"手动加入（{item.get('added_at') or trig}）"
        elif src_raw == "WATCH_PROMOTE" or (first_watch and first_watch < trig):
            src_lbl = f"观察池晋升（首见 {first_watch or first_seen}）"
        elif ready_days > 1:
            src_lbl = f"近期第 {ready_days} 次入选（首见 {first_seen}）"
        else:
            src_lbl = "今日新入选"
        item["pool_entered_date"] = trig
        item["first_seen_recent_date"] = first_seen
        item["pool_source_label"] = src_lbl
        item["pool_refreshed_at"] = refreshed_at
        return item

    def search_stocks(self, query: str, limit: int = 10) -> dict[str, Any]:
        q = query.strip()
        if not q:
            return {"items": []}
        sec_path = self.data_root / "meta" / "securities_master.parquet"
        if not sec_path.exists():
            return {"items": []}
        con = duckdb.connect(":memory:")
        try:
            df = con.execute(
                f"""
                SELECT code, symbol, code_name, board,
                       CASE
                         WHEN lower(code) = lower(?) OR symbol = ? OR code_name = ? THEN 0
                         WHEN lower(code) LIKE lower(?) OR symbol LIKE ? OR code_name LIKE ? THEN 1
                         ELSE 2
                       END AS rk
                FROM read_parquet('{sec_path}')
                WHERE lower(code) LIKE lower(?) OR symbol LIKE ? OR code_name LIKE ?
                ORDER BY rk ASC, code ASC
                LIMIT ?
                """,
                [q, q, q, f"{q}%", f"{q}%", f"{q}%", f"%{q}%", f"%{q}%", f"%{q}%", limit],
            ).df()
            items = df[["code", "symbol", "code_name", "board"]].to_dict(orient="records") if not df.empty else []
        finally:
            con.close()
        return _json_safe({"items": items})

    def get_today_plan(self) -> dict[str, Any]:
        """Human-centered daily action cockpit payload: NAV-scaled 100k sizing + unified objective scoring for system & manual stocks."""
        state = self._load_state()
        wm = self._data_watermarks()
        sys_status = self._build_system_status()
        profile = self._load_account_profile()
        ledger_meta = self._load_ledger_meta()
        manual_ready = self._load_manual_ready()
        rev_map = {r.code: r.to_dict() for r in state.holding_reviews}
        ref_date = state.as_of_date or wm.get("latest_bar_date") or ""

        sys_ready_codes = {r.code for r in state.ready_buy_pool}
        extra_manual_ready = [m for m in manual_ready if m.get("code") and m["code"] not in sys_ready_codes]

        all_codes = (
            [h.code for h in state.holdings]
            + [r.code for r in state.ready_buy_pool]
            + [m["code"] for m in extra_manual_ready]
            + [w.code for w in state.watchlist[:8]]
        )
        quotes = self._load_latest_quotes_and_industries(all_codes, ref_date)
        pool_times = self._load_pool_entry_times(
            [r.code for r in state.ready_buy_pool] + [w.code for w in state.watchlist[:8]],
            ref_date,
        )
        # Objectively score all holdings + all manual ready-buy additions using identical ThreeLayerScoringOp ruler
        codes_to_score = [h.code for h in state.holdings] + [m["code"] for m in extra_manual_ready] + [r.code for r in state.ready_buy_pool]
        obj_scores = self.score_stocks_objectively(codes_to_score, ref_date, state.macro_gate) if codes_to_score else {}
        refreshed_at = sys_status.get("state_refreshed_at") or ""

        # First pass enrich holdings to compute live NAV & NAV-scaled slot budget
        pre_holdings = [
            self._enrich_holding(h.to_dict(), rev_map.get(h.code, {}), quotes.get(h.code, {}), ledger_meta.get(h.code), obj_scores.get(h.code))
            for h in state.holdings
        ]
        nav_sizing = self._compute_nav_sizing(state, profile, pre_holdings)
        slot_budget = float(nav_sizing["recommended_slot_budget"])

        # Re-enrich with accurate recommended_slot_budget & industry concentration check
        sell_actions: list[dict[str, Any]] = []
        hold_items: list[dict[str, Any]] = []
        kept_industries: dict[str, str] = {}
        projected_sell_cash = 0.0
        must_sell_count = 0
        switch_count = 0
        warn_count = 0

        for h in state.holdings:
            hd = h.to_dict()
            rv = rev_map.get(h.code, {})
            os_item = obj_scores.get(h.code)
            enriched = self._enrich_holding(hd, rv, quotes.get(h.code, {}), ledger_meta.get(h.code), os_item, recommended_slot_budget=slot_budget)
            sc_val = enriched.get("objective_score")
            if rv.get("status"):
                st = str(rv["status"]).upper()
            elif h.pending_exit:
                st = "HARD_EXIT"
            elif sc_val is not None and float(sc_val) < 56.0:
                st = "WARN_WEAK"
            else:
                st = "HOLD_STRONG"
            enriched["action_status"] = st
            if st in ("HARD_EXIT", "SUGGEST_SWITCH") or h.pending_exit:
                if st == "SUGGEST_SWITCH":
                    switch_count += 1
                else:
                    must_sell_count += 1
                projected_sell_cash += float(enriched.get("est_market_value") or 0.0)
                sell_actions.append(enriched)
            else:
                if st == "WARN_WEAK":
                    warn_count += 1
                ind = enriched.get("industry_name") or ""
                if ind:
                    if ind in kept_industries:
                        enriched["risk_warnings"].append(f"与持仓「{kept_industries[ind]}」同属{ind}，注意行业集中")
                    else:
                        kept_industries[ind] = enriched["code_name"]
                hold_items.append(enriched)

        sell_actions.sort(key=lambda x: (0 if x["action_status"] == "HARD_EXIT" else 1, x.get("objective_score") or 999))
        hold_items.sort(key=lambda x: (0 if x["action_status"] == "WARN_WEAK" else 1, x.get("objective_score") or 999))

        mg = dict(state.macro_gate or {})
        max_slots = max(1, int(state.max_slots or 5))
        target_slots = int(mg["target_slots"]) if mg.get("target_slots") is not None else max_slots
        kept_count = len(hold_items)
        available_buy_slots = max(0, target_slots - kept_count)
        human_daily_cap_slots = min(available_buy_slots, 2)
        projected_cash_after_sells = round(float(state.cash or 0.0) + projected_sell_cash, 2)

        buy_candidates: list[dict[str, Any]] = [
            self._enrich_ready_item(
                r.to_dict(),
                quotes.get(r.code, {}),
                kept_industries,
                slot_budget,
                pool_times.get(r.code),
                refreshed_at=refreshed_at,
                origin="SYSTEM",
                obj_score=obj_scores.get(r.code),
            )
            for r in state.ready_buy_pool
        ]
        # Merge manual ready-buy additions, scored on exact same objective ruler
        for m in extra_manual_ready:
            mc = m["code"]
            stub = {
                "code": mc,
                "code_name": m.get("code_name") or mc,
                "board": m.get("board") or "",
                "trigger_date": m.get("added_date") or ref_date,
                "added_at": m.get("added_at") or "",
                "added_date": m.get("added_date") or ref_date,
                "note": m.get("note") or "",
                "min_open_gap": -0.035,
                "max_open_gap": 0.05,
                "score": 0.0,
            }
            buy_candidates.append(
                self._enrich_ready_item(
                    stub,
                    quotes.get(mc, {}),
                    kept_industries,
                    slot_budget,
                    pool_times.get(mc),
                    refreshed_at=refreshed_at,
                    origin="MANUAL",
                    obj_score=obj_scores.get(mc),
                )
            )
        buy_candidates.sort(key=lambda x: float(x.get("score") or 0.0), reverse=True)
        eligible_buy_count = sum(1 for b in buy_candidates if b["can_buy_now"])

        watch_preview: list[dict[str, Any]] = []
        for w in state.watchlist[:6]:
            wd = w.to_dict()
            wq = quotes.get(w.code, {})
            wt = pool_times.get(w.code, {})
            wd["latest_close_raw"] = wq.get("close_raw")
            wd["latest_pct_chg"] = wq.get("pct_chg")
            wd["first_seen_recent_date"] = wt.get("first_seen_recent_date") or wd.get("first_seen_date") or ""
            wd["recent_days_in_pool"] = int(wt.get("recent_days_in_pool") or wd.get("days_watched") or 1)
            watch_preview.append(wd)

        latest_bar = wm.get("latest_bar_date") or ""
        latest_fac = wm.get("latest_factor_date") or ""
        as_of = state.as_of_date or ""
        if not as_of:
            fresh_state = "EMPTY"
            fresh_text = "尚未生成选股数据，请点击「更新数据」"
        elif latest_bar and as_of < latest_bar:
            fresh_state = "NEED_SCAN"
            fresh_text = f"行情已至 {latest_bar}，选股池停留在 {as_of}，请刷新"
        elif latest_fac and as_of < latest_fac:
            fresh_state = "NEED_SCAN"
            fresh_text = f"数据已至 {latest_fac}，选股池停留在 {as_of}，请刷新"
        else:
            fresh_state = "UP_TO_DATE"
            fresh_text = f"已更新至 {as_of}"

        # Clean external morning execution checklist (no internal jargon)
        lines = [
            f"【Stock SD 明日执行清单｜{as_of or '-'}】",
            f"建议仓位：{target_slots}/{max_slots} 仓（{int(round((mg.get('target_exposure_pct') or 0) * 100))}%）｜基准净值 ¥{nav_sizing['strategy_nav']:,.0f} · 单笔建议 ¥{slot_budget:,.0f}",
        ]
        if sell_actions:
            lines.append("")
            lines.append(f"一、待卖出（{len(sell_actions)} 只）：")
            for s in sell_actions:
                px_txt = f"昨收 ¥{s['latest_close_raw']:.2f}" if s.get("latest_close_raw") else ""
                lines.append(f"  - [{s['origin_label']}] {s['code_name']} ({s['code']}) {px_txt}｜{s.get('advice') or '建议卖出'}")
        else:
            lines.append("")
            lines.append("一、待卖出：无。")

        lines.append("")
        if buy_candidates:
            lines.append(f"二、待买清单（当前建议可买 {available_buy_slots} 笔，单笔参考 ¥{slot_budget:,.0f}）：")
            for idx_b, b in enumerate(buy_candidates[:6], start=1):
                rng = (
                    f"¥{b['open_guard_low_raw']:.2f}~¥{b['open_guard_high_raw']:.2f}"
                    if (b.get("open_guard_low_raw") and b.get("open_guard_high_raw"))
                    else "-"
                )
                lot_txt = f"约{b['est_shares_lot']}股" if b.get("est_shares_lot") else ""
                tag_b = "可买" if b["can_buy_now"] else "观察"
                lines.append(f"  - #{idx_b} [{b['origin_label']}·{tag_b}] {b['code_name']} ({b['code']}) 评分 {b['score']:.1f}｜参考开盘 {rng}｜{lot_txt}")
        else:
            lines.append("二、待买清单：无。")

        if hold_items:
            lines.append("")
            lines.append(f"三、继续持有（{len(hold_items)} 只）：")
            for h in hold_items:
                st_px = f"参考止损 ¥{h['stop_price_raw']:.2f}" if h.get("stop_price_raw") else ""
                sc = h.get("objective_score")
                sc_txt = f"评分 {sc:.1f}" if sc is not None else ""
                lines.append(f"  - [{h['origin_label']}] {h['code_name']} ({h['code']}) {sc_txt}｜{st_px}")

        return _json_safe(
            {
                "as_of_date": as_of,
                "watermarks": wm,
                "system_status": sys_status,
                "account_profile": profile,
                "freshness": {
                    "state": fresh_state,
                    "text": fresh_text,
                    "latest_bar_date": latest_bar,
                    "latest_factor_date": latest_fac,
                    "state_as_of_date": as_of,
                },
                "macro_summary": {
                    "s_macro": mg.get("s_macro"),
                    "trend_pts": mg.get("trend_pts"),
                    "funding_pts": mg.get("funding_pts"),
                    "macro_liq_pts": mg.get("macro_liq_pts"),
                    "env_label": mg.get("env_label") or wm.get("latest_regime") or "UNKNOWN",
                    "gate_mode": mg.get("gate_mode") or "",
                    "target_slots": target_slots,
                    "target_exposure_pct": mg.get("target_exposure_pct"),
                    "max_slots": max_slots,
                    "reasons": mg.get("reasons") or [],
                },
                "slot_plan": {
                    "current_holdings": len(state.holdings),
                    "max_slots": max_slots,
                    "target_slots": target_slots,
                    "must_sell_count": must_sell_count,
                    "switch_count": switch_count,
                    "warn_count": warn_count,
                    "kept_count": kept_count,
                    "available_buy_slots": available_buy_slots,
                    "human_daily_cap_slots": human_daily_cap_slots,
                    "eligible_buy_count": eligible_buy_count,
                    "suggested_slot_budget": slot_budget,
                    "base_capital": nav_sizing["base_capital"],
                    "strategy_nav": nav_sizing["strategy_nav"],
                    "nav_return_pct": nav_sizing["nav_return_pct"],
                    "realized_pnl": nav_sizing["realized_pnl"],
                    "unrealized_pnl": nav_sizing["unrealized_pnl"],
                    "default_trade_amount": slot_budget,
                    "flexible_max_capital": float(profile.get("flexible_max_capital") or 200000.0),
                    "invested_cost": nav_sizing["invested_cost"],
                    "invested_mv": nav_sizing["invested_mv"],
                    "actual_exposure_vs_nav": nav_sizing["actual_exposure_vs_nav"],
                    "remaining_base_budget": round(max(0.0, nav_sizing["base_capital"] - nav_sizing["invested_cost"]), 2),
                    "is_overweight_base": nav_sizing["invested_cost"] > nav_sizing["base_capital"] + 1e-6,
                    "cash": round(float(state.cash or 0.0), 2),
                    "nav": nav_sizing["strategy_nav"],
                    "projected_cash_after_sells": projected_cash_after_sells,
                },
                "sell_actions": sell_actions,
                "hold_items": hold_items,
                "buy_candidates": buy_candidates,
                "watch_preview": watch_preview,
                "clipboard_plan_text": "\n".join(lines),
                "jobs": self.jobs.list_jobs(),
            }
        )

    def get_holdings(self, limit: int = 100) -> dict[str, Any]:
        state = self._load_state()
        profile = self._load_account_profile()
        ledger_meta = self._load_ledger_meta()
        rev_map = {r.code: r.to_dict() for r in state.holding_reviews}
        ref_date = state.as_of_date or self._data_watermarks().get("latest_bar_date") or ""
        quotes = self._load_latest_quotes_and_industries([h.code for h in state.holdings], ref_date)
        obj_scores = self.score_stocks_objectively([h.code for h in state.holdings], ref_date, state.macro_gate) if state.holdings else {}
        trades_path = self.mvp_dir / "portfolio_trades.parquet"
        trades: list[dict[str, Any]] = []
        if trades_path.exists():
            tdf = pd.read_parquet(trades_path)
            if not tdf.empty:
                trades = tdf.tail(limit).iloc[::-1].to_dict(orient="records")
        pre = [
            self._enrich_holding(h.to_dict(), rev_map.get(h.code, {}), quotes.get(h.code, {}), ledger_meta.get(h.code), obj_scores.get(h.code))
            for h in state.holdings
        ]
        nav_sizing = self._compute_nav_sizing(state, profile, pre)
        rec_budget = float(nav_sizing["recommended_slot_budget"])
        enriched_holdings = [
            self._enrich_holding(h.to_dict(), rev_map.get(h.code, {}), quotes.get(h.code, {}), ledger_meta.get(h.code), obj_scores.get(h.code), recommended_slot_budget=rec_budget)
            for h in state.holdings
        ]
        return _json_safe(
            {
                "as_of_date": state.as_of_date,
                "state_refreshed_at": self._fmt_file_mtime(self.mvp_dir / "portfolio_state.json"),
                "account_profile": profile,
                "nav_sizing": nav_sizing,
                "max_slots": state.max_slots,
                "cash": state.cash,
                "nav": nav_sizing["strategy_nav"],
                "macro_gate": state.macro_gate,
                "holdings": enriched_holdings,
                "holding_reviews": [hr.to_dict() for hr in state.holding_reviews],
                "cooldown_until": state.cooldown_until,
                "closed_trades": trades,
            }
        )

    def get_ready_buy(self, limit: int = 120) -> dict[str, Any]:
        state = self._load_state()
        profile = self._load_account_profile()
        ledger_meta = self._load_ledger_meta()
        manual_ready = self._load_manual_ready()
        ph = PoolHistoryStore(self.mvp_dir / "pool_history_ledger.parquet")
        ph.load()
        review = ph.summarize_review("READY_BUY")
        recs = [r.to_dict() for r in ph.records if r.pool_type == "READY_BUY"][-limit:][::-1]
        rev_map = {r.code: r.to_dict() for r in state.holding_reviews}
        ref_date = state.as_of_date or self._data_watermarks().get("latest_bar_date") or ""
        sys_ready_codes = {r.code for r in state.ready_buy_pool}
        extra_manual = [m for m in manual_ready if m.get("code") and m["code"] not in sys_ready_codes]

        codes = [h.code for h in state.holdings] + [r.code for r in state.ready_buy_pool] + [m["code"] for m in extra_manual]
        quotes = self._load_latest_quotes_and_industries(codes, ref_date)
        pool_times = self._load_pool_entry_times([r.code for r in state.ready_buy_pool], ref_date)
        obj_scores = self.score_stocks_objectively(codes, ref_date, state.macro_gate) if codes else {}
        refreshed_at = self._fmt_file_mtime(self.mvp_dir / "portfolio_state.json")

        pre_holdings = [
            self._enrich_holding(h.to_dict(), rev_map.get(h.code, {}), quotes.get(h.code, {}), ledger_meta.get(h.code), obj_scores.get(h.code))
            for h in state.holdings
        ]
        nav_sizing = self._compute_nav_sizing(state, profile, pre_holdings)
        slot_budget = float(nav_sizing["recommended_slot_budget"])

        kept_industries: dict[str, str] = {}
        for h in state.holdings:
            st = str(rev_map.get(h.code, {}).get("status") or ("HARD_EXIT" if h.pending_exit else "HOLD_STRONG")).upper()
            if st not in ("HARD_EXIT", "SUGGEST_SWITCH") and not h.pending_exit:
                ind = quotes.get(h.code, {}).get("industry_name") or ""
                if ind:
                    kept_industries[ind] = h.code_name

        active: list[dict[str, Any]] = [
            self._enrich_ready_item(
                r.to_dict(),
                quotes.get(r.code, {}),
                kept_industries,
                slot_budget,
                pool_times.get(r.code),
                refreshed_at,
                origin="SYSTEM",
                obj_score=obj_scores.get(r.code),
            )
            for r in state.ready_buy_pool
        ]
        for m in extra_manual:
            mc = m["code"]
            stub = {
                "code": mc,
                "code_name": m.get("code_name") or mc,
                "board": m.get("board") or "",
                "trigger_date": m.get("added_date") or ref_date,
                "added_at": m.get("added_at") or "",
                "added_date": m.get("added_date") or ref_date,
                "note": m.get("note") or "",
                "min_open_gap": -0.035,
                "max_open_gap": 0.05,
                "score": 0.0,
            }
            active.append(
                self._enrich_ready_item(
                    stub,
                    quotes.get(mc, {}),
                    kept_industries,
                    slot_budget,
                    pool_times.get(mc),
                    refreshed_at,
                    origin="MANUAL",
                    obj_score=obj_scores.get(mc),
                )
            )
        active.sort(key=lambda x: float(x.get("score") or 0.0), reverse=True)

        return _json_safe(
            {
                "as_of_date": state.as_of_date,
                "state_refreshed_at": refreshed_at,
                "nav_sizing": nav_sizing,
                "active": active,
                "review_summary": review,
                "history": recs,
            }
        )

    def get_watch_pool(self, limit: int = 120) -> dict[str, Any]:
        state = self._load_state()
        ph = PoolHistoryStore(self.mvp_dir / "pool_history_ledger.parquet")
        ph.load()
        review = ph.summarize_review("WATCH")
        recs = [r.to_dict() for r in ph.records if r.pool_type == "WATCH"][-limit:][::-1]
        quotes = self._load_latest_quotes_and_industries([w.code for w in state.watchlist], state.as_of_date)
        pool_times = self._load_pool_entry_times([w.code for w in state.watchlist], state.as_of_date)
        refreshed_at = self._fmt_file_mtime(self.mvp_dir / "portfolio_state.json")
        active_items: list[dict[str, Any]] = []
        for w in state.watchlist:
            wd = w.to_dict()
            q = quotes.get(w.code, {})
            wt = pool_times.get(w.code, {})
            wd["latest_close_raw"] = q.get("close_raw")
            wd["latest_pct_chg"] = q.get("pct_chg")
            wd["first_seen_recent_date"] = wt.get("first_seen_recent_date") or wd.get("first_seen_date") or ""
            wd["recent_days_in_pool"] = int(wt.get("recent_days_in_pool") or wd.get("days_watched") or 1)
            wd["pool_refreshed_at"] = refreshed_at
            active_items.append(wd)
        return _json_safe(
            {
                "as_of_date": state.as_of_date,
                "state_refreshed_at": refreshed_at,
                "active": active_items,
                "review_summary": review,
                "history": recs,
            }
        )

    def export_pools_excel(self, scope: str = "all") -> tuple[bytes, str]:
        """Export current Ready-Buy pool and/or Watch pool to a styled .xlsx workbook."""
        from openpyxl import Workbook
        from openpyxl.styles import Alignment, Font, PatternFill
        from openpyxl.utils import get_column_letter

        sc = str(scope or "all").strip().lower()
        if sc not in ("all", "ready", "watch"):
            sc = "all"

        state = self._load_state()
        ref_date = state.as_of_date or self._data_watermarks().get("latest_bar_date") or datetime.now().strftime("%Y-%m-%d")

        ready_items = self.get_ready_buy(limit=10).get("active") or [] if sc in ("all", "ready") else []
        watch_items = self.get_watch_pool(limit=10).get("active") or [] if sc in ("all", "watch") else []
        watch_scores = (
            self.score_stocks_objectively([w["code"] for w in watch_items if w.get("code")], ref_date, state.macro_gate)
            if watch_items
            else {}
        )

        def _pure_code(code_str: Any) -> str:
            s = str(code_str or "").strip()
            return s.split(".")[-1] if "." in s else s

        def _ready_status(it: dict[str, Any]) -> str:
            if it.get("can_buy_now"):
                return "可买"
            if it.get("industry_conflict"):
                return "同行业"
            if float(it.get("score") or 0.0) < 56.0:
                return "偏弱"
            return "观察"

        wb = Workbook()
        # Remove default empty sheet cleanly after creating needed sheets
        default_ws = wb.active

        header_fill = PatternFill(start_color="1E3A5F", end_color="1E3A5F", fill_type="solid")
        header_font = Font(name="PingFang SC", size=11, bold=True, color="FFFFFF")
        body_font = Font(name="PingFang SC", size=10.5)
        center_align = Alignment(horizontal="center", vertical="center")
        left_align = Alignment(horizontal="left", vertical="center")
        right_align = Alignment(horizontal="right", vertical="center")

        def _display_width(val: Any) -> int:
            s = str(val or "")
            w = 0
            for ch in s:
                w += 2 if ord(ch) > 127 else 1
            return w

        def _write_sheet(title: str, headers: list[str], rows: list[list[Any]], text_cols: set[int], num_fmts: dict[int, str]) -> None:
            ws = wb.create_sheet(title=title)
            ws.freeze_panes = "A2"
            ws.append(headers)
            for col_idx in range(1, len(headers) + 1):
                cell = ws.cell(row=1, column=col_idx)
                cell.fill = header_fill
                cell.font = header_font
                cell.alignment = center_align
            ws.row_dimensions[1].height = 24

            for r_idx, row in enumerate(rows, start=2):
                ws.append(row)
                ws.row_dimensions[r_idx].height = 20
                for col_idx, val in enumerate(row, start=1):
                    cell = ws.cell(row=r_idx, column=col_idx)
                    cell.font = body_font
                    if col_idx in text_cols:
                        cell.number_format = "@"
                        cell.alignment = center_align
                    elif col_idx in num_fmts:
                        if val is not None:
                            cell.number_format = num_fmts[col_idx]
                        cell.alignment = right_align
                    else:
                        cell.alignment = left_align

            if rows:
                ws.auto_filter.ref = f"A1:{get_column_letter(len(headers))}{len(rows) + 1}"

            for col_idx, h in enumerate(headers, start=1):
                max_w = _display_width(h) + 2
                for row in rows:
                    v = row[col_idx - 1]
                    if v is not None:
                        max_w = max(max_w, min(42, _display_width(v) + 2))
                ws.column_dimensions[get_column_letter(col_idx)].width = max(10, min(44, max_w + 2))

        if sc in ("all", "ready"):
            r_headers = [
                "序号", "纯代码", "标准代码", "股票名称", "来源", "状态", "行业",
                "综合评分", "宏观(/30)", "行业(/22)", "进攻(/27)", "防守(/21)",
                "最新收盘价", "最新涨跌幅(%)", "参考开盘下限", "参考开盘上限",
                "20%参考股数", "20%参考金额", "入待买池日期", "入池说明", "风险提示", "操作建议",
            ]
            r_rows: list[list[Any]] = []
            for idx, it in enumerate(ready_items, start=1):
                bd = it.get("score_breakdown") or {}
                r_rows.append(
                    [
                        idx,
                        _pure_code(it.get("code")),
                        str(it.get("code") or ""),
                        str(it.get("code_name") or ""),
                        "手动" if it.get("origin") == "MANUAL" else "系统",
                        _ready_status(it),
                        str(it.get("industry_name") or ""),
                        it.get("score"),
                        bd.get("s_macro"),
                        bd.get("s_meso"),
                        bd.get("s_spear"),
                        bd.get("s_shield"),
                        it.get("latest_close_raw"),
                        it.get("latest_pct_chg"),
                        it.get("open_guard_low_raw"),
                        it.get("open_guard_high_raw"),
                        it.get("est_shares_lot"),
                        it.get("est_lot_amount"),
                        str(it.get("pool_entered_date") or it.get("trigger_date") or ""),
                        str(it.get("pool_source_label") or ""),
                        "；".join(it.get("risk_warnings") or []),
                        str(it.get("advice") or ""),
                    ]
                )
            _write_sheet(
                "待买池",
                r_headers,
                r_rows,
                text_cols={2, 3, 5, 6, 19},
                num_fmts={
                    1: "0", 8: "0.00", 9: "0.00", 10: "0.00", 11: "0.00", 12: "0.00",
                    13: "0.00", 14: "0.00", 15: "0.00", 16: "0.00", 17: "#,##0", 18: "#,##0",
                },
            )

        if sc in ("all", "watch"):
            w_headers = [
                "序号", "纯代码", "标准代码", "股票名称", "行业",
                "综合评分", "宏观(/30)", "行业(/22)", "进攻(/27)", "防守(/21)",
                "最新收盘价", "最新涨跌幅(%)", "首入观察池", "最近确认", "在池天数", "风险提示", "操作建议",
            ]
            w_rows: list[list[Any]] = []
            for idx, w in enumerate(watch_items, start=1):
                os_info = watch_scores.get(str(w.get("code") or "")) or {}
                bd = os_info.get("score_breakdown") or {}
                w_rows.append(
                    [
                        idx,
                        _pure_code(w.get("code")),
                        str(w.get("code") or ""),
                        str(w.get("code_name") or ""),
                        str(w.get("industry_name") or os_info.get("industry_name") or ""),
                        os_info.get("score") if os_info.get("score") is not None else w.get("score"),
                        bd.get("s_macro"),
                        bd.get("s_meso"),
                        bd.get("s_spear"),
                        bd.get("s_shield"),
                        w.get("latest_close_raw"),
                        w.get("latest_pct_chg"),
                        str(w.get("first_seen_recent_date") or w.get("first_seen_date") or ""),
                        str(w.get("last_seen_date") or ref_date),
                        int(w.get("recent_days_in_pool") or w.get("days_watched") or 1),
                        "；".join(os_info.get("risk_warnings") or []),
                        str(os_info.get("advice") or ""),
                    ]
                )
            _write_sheet(
                "观察池",
                w_headers,
                w_rows,
                text_cols={2, 3, 13, 14},
                num_fmts={
                    1: "0", 6: "0.00", 7: "0.00", 8: "0.00", 9: "0.00", 10: "0.00",
                    11: "0.00", 12: "0.00", 15: "0",
                },
            )

        wb.remove(default_ws)
        buf = io.BytesIO()
        wb.save(buf)
        scope_tag = {"all": "待买与观察池", "ready": "待买池", "watch": "观察池"}[sc]
        filename = f"StockSD_{scope_tag}_{ref_date}.xlsx"
        return buf.getvalue(), filename

    def _build_production_core_spec(self) -> dict[str, Any]:
        """Authoritative live specification of the locked v1.0 SINGLE_S01_B7 production engine."""
        cfg = ThreeLayerConfig()
        state = self._load_state()
        wf_path = self.mvp_dir / "walkforward_report_latest.json"
        wf = json.load(open(wf_path, "r", encoding="utf-8")) if wf_path.exists() else {}

        # Attach latest factor health statuses if audited
        fh_store = FactorHealthStore(self.mvp_dir / "factor_health_ledger.json")
        fh_snap = fh_store.load()
        fh_map = fh_snap.records or {}

        def _f_health(key: str) -> dict[str, Any] | None:
            rec = fh_map.get(key)
            if rec is None:
                return None
            return {
                "status": rec.lifecycle_status,
                "spread_20d": rec.oos_spread_20d,
                "spread_10d": rec.oos_spread_10d,
            }

        core_factors = [
            # Layer 2: Meso (22 pts)
            {"layer": "中观行业景气", "role": "行业主引擎", "key": "ind_profit_yoy_med", "name": "行业业绩增速中位数", "weight": 15.0, "direction": "越高越强", "note": "全市场最强正因子，熊市亦保持正期望"},
            {"layer": "中观行业景气", "role": "行业趋势宽度", "key": "ind_above_ma20_pct", "name": "行业站上20日线比例", "weight": 7.0, "direction": "越高越强", "note": "捕捉强势主线板块右侧共振"},
            # Layer 3a: Offensive Spear (27 pts)
            {"layer": "个股进攻矛", "role": "年度相对位置", "key": "pos_250d", "name": "一年价格位置", "weight": 12.0, "direction": "越高越强", "note": "牛市与轮动市核心突破矛，拒绝抄底阴跌股"},
            {"layer": "个股进攻矛", "role": "基本面支撑", "key": "profit_yoy_pit", "name": "单季业绩增速", "weight": 10.0, "direction": "越高越强", "note": "防纯题材炒作，提供业绩底气"},
            {"layer": "个股进攻矛", "role": "景气估值弹性", "key": "pb_pct_3y", "name": "三年市净率分位", "weight": 5.0, "direction": "越高越强", "note": "刻画成长景气扩张期的戴维斯双击弹性"},
            # Layer 3b: Supply-Demand Shield (21 pts)
            {"layer": "个股供需盾", "role": "防过热接盘", "key": "turn_level_5d", "name": "5日换手水平", "weight": 6.0, "direction": "越低越稳", "note": "剔除超高换手见顶毒药，避免接最后一棒"},
            {"layer": "个股供需盾", "role": "防无序剧震", "key": "ivol_20d", "name": "20日特质波动", "weight": 5.0, "direction": "越低越稳", "note": "过滤游资乱拉与情绪极度失控标的"},
            {"layer": "个股供需盾", "role": "筹码稳定性", "key": "turn_cv_20d", "name": "换手稳定性", "weight": 3.5, "direction": "越低越稳", "note": "偏好资金持续温和流入，而非脉冲放量"},
            {"layer": "个股供需盾", "role": "量价背离防卫", "key": "vol_price_corr_20d", "name": "量价相关性", "weight": 3.5, "direction": "越低越稳", "note": "防巨量滞涨与冲高派发"},
            {"layer": "个股供需盾", "role": "短期不追高", "key": "stock_vs_ind_5d", "name": "5日相对行业强弱", "weight": 3.0, "direction": "越低越稳", "note": "同景气板块内优选短期未暴涨的良性起点"},
        ]
        for cf in core_factors:
            cf["health"] = _f_health(cf["key"])

        macro_components = [
            {"name": "中长期大盘趋势", "weight": 15.0, "detail": "中证500>MA60(+5) · 沪深300>MA60(+4) · 中证500>MA20(+3) · 10日平滑站上MA20占比(0~3)"},
            {"name": "场内资金充裕度", "weight": 10.0, "detail": "10日平滑量比60(0~6) · 5日平滑成交额比5/20(0~4)"},
            {"name": "中美宏观流动性背景", "weight": 5.0, "detail": "信用债60日动量 · M1-M2剪刀差3M变化 · 美债2Y 60日变化 · 离岸汇率20日变化（平滑非一票否决）"},
        ]

        return {
            "strategy_id": "SINGLE_S01_B7",
            "display_name": "三层统一景气强趋势 70/30",
            "version": "v1.0（已定案锁定）",
            "status": "ACTIVE",
            "lifecycle_mode": "单核稳态运行 · 因子健康监控 · 人工确认迭代",
            "lifecycle_note": (
                "经 2016–2022 开发集与 2023–2026 盲测集（924 分界）完整验证，已正式锁定唯一生产主核，"
                "不启用自动周度/月度换帅（避免追高杀低与换尺错杀）。日常靠宏观底分自动控仓位与初筛门、"
                "中观板块自动切换景气主线、个股 B7 日频优胜劣汰；战略层面通过待买/观察池复盘与因子健康体检，由人工决策大版本迭代。"
            ),
            "formula_summary": "总分(100) = 宏观底风(30) + 中观行业景气(22) + 个股攻防70/30(48 = 进攻矛27 + 供需盾21)",
            "layers": [
                {"name": "第一层 · 宏观与场内资金底风", "weight": 30.0, "role": "同步控制：初筛松紧 + 总分底座 + 目标槽位(0~5)"},
                {"name": "第二层 · 中观行业景气与宽度", "weight": 22.0, "role": "捕捉全市场最强景气主线（熊市亦找牛板块）"},
                {"name": "第三层 · 个股进攻矛", "weight": 27.0, "role": "右侧强趋势 + 业绩增速 + 景气估值弹性"},
                {"name": "第三层 · 个股供需防御盾", "weight": 21.0, "role": "过滤高换手/高特质波见顶毒药，不追短期暴涨"},
            ],
            "macro_components": macro_components,
            "core_factors": core_factors,
            "core_factor_keys": [cf["key"] for cf in core_factors],
            "execution_rules": {
                "bonus_mode": cfg.bonus_mode,
                "b7_fixed_bonus": cfg.b7_fixed_bonus,
                "buy_floor": cfg.buy_floor,
                "hold_floor": cfg.hold_floor,
                "max_slots": cfg.max_slots,
                "slot_weight": cfg.slot_weight,
                "max_per_industry": cfg.max_per_industry,
                "ready_buy_range": f"{cfg.ready_buy_target_min}~{cfg.ready_buy_target_max} 只（满仓照推）",
                "watch_pool_max": cfg.watch_pool_max,
                "hard_prefilter": (
                    f"非ST · 无财报风险 · 流通市值≥{cfg.min_circ_mcap_yi:.0f}亿 · "
                    f"10日均额≥{cfg.min_amt_ma10_yi:.0f}亿 · 5日换手 {cfg.min_turn_5d:.1f}%~{cfg.max_turn_5d:.1f}% · "
                    f"20日一字板≤{cfg.max_one_word_20d}次"
                ),
                "entry_safety_guards": (
                    f"入场安全门（不扰动横截面排名）：单日换手≤{cfg.max_turn_1d:.0f}% · "
                    f"20日涨幅≤{cfg.max_ret_20d*100:.0f}% · 股价≥{cfg.min_close_price:.0f}元 · "
                    f"过滤停牌 / 跌停 / 当日炸板"
                ),
                "stop_policy": "盘中仅设 4×ATR20 黑天鹅熔断线（不设紧止损防洗盘），日常靠跌破 56 分清退与 B7(+5) 评分换强",
                "loss_brake": f"连续 ≥{cfg.loss_brake_streak} 笔真实平仓亏损 ≤{cfg.real_loss_threshold*100:.0f}% 时逐槽降仓；盈单 ≥+{cfg.real_win_threshold*100:.0f}% 或 {cfg.loss_brake_recover_days} 日无亏恢复",
                "human_discipline": "单日新买节奏（如 ≤40%）保留为人工执行原则，不写死在引擎中",
            },
            "live_macro_gate": state.macro_gate or {},
            "performance_summary": {
                "window": wf.get("window") or f"{wf.get('start_date', '-')} ~ {wf.get('end_date', '-')}",
                "total_return": wf.get("total_return"),
                "cagr": wf.get("cagr"),
                "max_drawdown": wf.get("max_drawdown"),
                "sharpe": wf.get("sharpe"),
                "calmar": wf.get("calmar"),
                "hs300_return": wf.get("benchmark_hs300_return"),
                "avg_exposure_pct": wf.get("avg_exposure_pct"),
                "trade_stats": wf.get("trade_stats") or {},
            },
            "empirical_decisions": [
                {
                    "topic": "核心内核与行业分散",
                    "winner": "单核 S01 + 单行业≤1股",
                    "dev_result": "2016–2022: +103.5% · 回撤 -36.2% · 夏普 0.58",
                    "blind_result": "2023–2026: +90.9% · 924前 -1.1% / 924后 +93.1% · 回撤 -21.3% · 夏普 0.87",
                    "reason": "盲测全指标夺冠；无行业限制出现5股全押1行业，盲测骤降至 +54.6%",
                },
                {
                    "topic": "持仓轮换加分机制",
                    "winner": "B7 固定 +5 分（默认）",
                    "dev_result": "2016–2022: +106.1% · 年均约64笔 · 均持9.7天",
                    "blind_result": "2023–2026: +84.1%~+90.9%（优于 M2D +70.3%）",
                    "reason": "反人性禀赋效应，避免对盈利/亏损持仓产生情绪偏袒",
                },
                {
                    "topic": "入场风控补漏（方案B vs 方案A）",
                    "winner": "方案 B（仅在入场门叠加单日换手≤18% + 防鱼尾/微结构过滤）",
                    "dev_result": "2016–2022: +122.3% · 回撤 -41.2% · 夏普 0.64（基准 +74.1%）",
                    "blind_result": "2023–2026: +79.1% · 回撤 -20.6% · 夏普 0.80（优于方案A +51.6%）",
                    "reason": "保持横截面排名分母不动，严防20%+爆量接盘与鱼尾追高，同时避免低波大蓝筹挤占5个波段槽位",
                },
                {
                    "topic": "多策略动态将棋 / 8-2 混排",
                    "winner": "已否决（不入实盘主链）",
                    "dev_result": "周度 -11.8%~+80% · 月度刀锋 -38.7%/+93.5%/+49.4% · 跨尺混排 +35%~+66%",
                    "blind_result": "不消耗盲测集，彻底淘汰",
                    "reason": "60/120日赛马滞后追高风格顶部，且不同打分尺子混排导致跨尺错杀",
                },
            ],
        }

    def get_strategies(self, status: str | None = None, mode: str | None = None) -> dict[str, Any]:
        repo = HypothesisRepository(self.mvp_dir / "hypotheses_pool.json")
        hyps = repo.load()
        status_counts = HypothesisRepository._count_statuses(hyps)
        if status and status != "ALL":
            norm_st = normalize_lifecycle_status(status)
            hyps = [h for h in hyps if h.lifecycle_status == norm_st]
        if mode and mode != "ALL":
            hyps = [h for h in hyps if h.observer_mode == mode]
        hyps.sort(
            key=lambda h: (
                {"TIER_A": 3, "TIER_B": 2, "TIER_C": 1, "RETIRED": 0}.get(h.lifecycle_status, 0),
                h.bayesian_ledger.oos_mean_net_ret,
                h.bayesian_ledger.decay_mean_net_ret,
            ),
            reverse=True,
        )
        return _json_safe(
            {
                "production_core": self._build_production_core_spec(),
                "total": len(hyps),
                "status_counts": status_counts,
                "hypotheses": [h.to_dict() for h in hyps],
            }
        )

    def get_factor_health(self) -> dict[str, Any]:
        store = FactorHealthStore(self.mvp_dir / "factor_health_ledger.json")
        snap = store.load()
        recs = sorted(snap.records.values(), key=lambda r: r.oos_spread_20d, reverse=True)
        return _json_safe(
            {
                "updated_at": snap.updated_at,
                "as_of_date": snap.as_of_date,
                "audit_window": snap.audit_window,
                "status_counts": snap.status_counts,
                "cluster_drift_alerts": snap.cluster_drift_alerts,
                "records": [r.to_dict() for r in recs],
            }
        )

    def get_stock_detail(self, query: str, anchor_date: str | None = None) -> dict[str, Any]:
        """Resolve stock by code or Chinese name, return 90-day OHLCV candles, factors, and 4-pool timeline."""
        sec_path = self.data_root / "meta" / "securities_master.parquet"
        con = duckdb.connect(":memory:")
        q_clean = query.strip()
        q_canon = self._canonical_code(q_clean)
        code = q_canon
        code_name = q_clean
        board = ""
        if sec_path.exists():
            row = con.execute(
                f"""
                SELECT code, code_name, board FROM read_parquet('{sec_path}')
                WHERE lower(code) = lower(?) OR lower(code) = lower(?) OR symbol = ? OR code_name = ? OR code_name LIKE ?
                LIMIT 1
                """,
                [q_canon, q_clean, q_clean, q_clean, f"%{q_clean}%"],
            ).fetchone()
            if row:
                code, code_name, board = str(row[0]), str(row[1]), str(row[2])

        # Load pool timeline first so we can auto-anchor chart around latest pool event if anchor_date not specified
        ph = PoolHistoryStore(self.mvp_dir / "pool_history_ledger.parquet")
        ph.load()
        pool_recs = [r.to_dict() for r in ph.records if r.code == code]

        trades_path = self.mvp_dir / "portfolio_trades.parquet"
        trades: list[dict[str, Any]] = []
        if trades_path.exists():
            tdf = pd.read_parquet(trades_path)
            if not tdf.empty:
                trades = tdf[tdf["code"] == code].to_dict(orient="records")

        shadow = ShadowLedgerStore(self.mvp_dir / "strategy_shadow_ledger.parquet")
        shadow.load()
        shadow_recs = [r.to_dict() for r in shadow.records if r.code == code][-25:]

        # Pick date window for K-line chart (60 trading days before anchor + 35 trading days after anchor)
        if not anchor_date:
            if trades:
                anchor_date = str(trades[-1]["entry_date"])
            elif pool_recs:
                anchor_date = str(pool_recs[-1]["enter_date"])
            else:
                anchor_date = self._data_watermarks().get("latest_bar_date") or "2022-12-30"

        dt_anchor = datetime.strptime(anchor_date[:10], "%Y-%m-%d")
        d_start = (dt_anchor - timedelta(days=110)).strftime("%Y-%m-%d")
        d_end = (dt_anchor + timedelta(days=65)).strftime("%Y-%m-%d")

        bar_files = [
            str(self.data_root / "bars" / f"bars_{y}.parquet")
            for y in range(int(d_start[:4]), int(d_end[:4]) + 1)
            if (self.data_root / "bars" / f"bars_{y}.parquet").exists()
        ]
        candles: list[dict[str, Any]] = []
        if bar_files:
            bdf = con.execute(
                f"""
                SELECT CAST(date AS DATE) AS date, open, high, low, close, volume, amount, turn, pct_chg, cum_adj_factor
                FROM read_parquet({bar_files})
                WHERE code = ?
                  AND CAST(date AS DATE) >= DATE '{d_start}'
                  AND CAST(date AS DATE) <= DATE '{d_end}'
                ORDER BY date
                """,
                [code],
            ).df()
            if not bdf.empty:
                bdf["date"] = pd.to_datetime(bdf["date"]).dt.strftime("%Y-%m-%d")
                # Forward-adjust relative to latest bar in window for smooth continuous candlesticks
                last_adj = float(bdf["cum_adj_factor"].iloc[-1]) or 1.0
                scale = bdf["cum_adj_factor"].to_numpy(dtype=np.float64) / last_adj
                bdf["o"] = np.round(bdf["open"].to_numpy(dtype=np.float64) * scale, 2)
                bdf["h"] = np.round(bdf["high"].to_numpy(dtype=np.float64) * scale, 2)
                bdf["l"] = np.round(bdf["low"].to_numpy(dtype=np.float64) * scale, 2)
                bdf["c"] = np.round(bdf["close"].to_numpy(dtype=np.float64) * scale, 2)
                bdf["ma20"] = pd.Series(bdf["c"]).rolling(20, min_periods=5).mean().round(2)
                candles = bdf[["date", "o", "h", "l", "c", "ma20", "amount", "turn", "pct_chg"]].to_dict(orient="records")

        # Latest core v1.0 + supply-demand factor snapshot at anchor_date
        fac_snap: dict[str, Any] = {}
        fac_p = self.data_root / "factors" / f"factors_{anchor_date[:4]}.parquet"
        if fac_p.exists():
            fdf = con.execute(
                f"""
                SELECT CAST(date AS DATE) AS date, industry_name,
                       ind_profit_yoy_med, ind_above_ma20_pct,
                       pos_250d, profit_yoy_pit, pb_pct_3y,
                       turn_level_5d, ivol_20d, turn_cv_20d, vol_price_corr_20d, stock_vs_ind_5d,
                       trapped_chip_ratio_60d, dist_high_60d, rps_20d, atr20_pct, amt_ma10
                FROM read_parquet('{fac_p}')
                WHERE code = ? AND CAST(date AS DATE) <= DATE '{anchor_date[:10]}'
                ORDER BY date DESC LIMIT 1
                """,
                [code],
            ).df()
            if not fdf.empty:
                fdf["date"] = pd.to_datetime(fdf["date"]).dt.strftime("%Y-%m-%d")
                fac_snap = fdf.iloc[0].to_dict()
        con.close()

        # Check live portfolio context & attach objective individual stock score breakdown
        state = self._load_state()
        held_obj = next((h for h in state.holdings if h.code == code), None)
        ready_obj = next((r for r in state.ready_buy_pool if r.code == code), None)
        ref_date = state.as_of_date or self._data_watermarks().get("latest_factor_date") or anchor_date[:10]
        score_info = self.score_stocks_objectively([code], ref_date, state.macro_gate).get(code)
        latest_close_raw = candles[-1]["c"] if candles else None
        latest_bar_date = candles[-1]["date"] if candles else ""

        return _json_safe(
            {
                "code": code,
                "code_name": code_name,
                "board": board,
                "anchor_date": anchor_date[:10],
                "latest_close_raw": latest_close_raw,
                "latest_bar_date": latest_bar_date,
                "is_held": held_obj is not None,
                "is_ready": ready_obj is not None,
                "score_info": score_info,
                "macro_gate": state.macro_gate or {},
                "candles": candles,
                "factor_snapshot": fac_snap,
                "pool_records": pool_recs,
                "trades": trades,
                "shadow_records": shadow_recs,
            }
        )

    def get_live_observe(self, trade_date: str, mode: str = "trend_10d") -> dict[str, Any]:
        mode_cfg = OBSERVER_PRESETS.get(mode, OBSERVER_PRESETS["trend_10d"])
        obs = RiseObserverOp(self.cfg)
        events, _df = obs.scan_live(trade_date, mode_cfg)
        return _json_safe(
            {
                "date": trade_date,
                "mode": mode_cfg.mode_id,
                "n_rising": len(events),
                "events": [e.to_dict() for e in events[:80]],
            }
        )

    def manual_record_trade(self, body: dict[str, Any]) -> dict[str, Any]:
        """Allow human trader to record an actual buy or sell into Pool 1 (HoldingPool) directly from the UI."""
        action = str(body.get("action", "")).upper()
        code = str(body.get("code", "")).strip()
        if not code:
            return {"error": "缺少股票代码 code"}
        state = self._load_state()
        today_str = str(body.get("date") or state.as_of_date or datetime.now().strftime("%Y-%m-%d"))
        price_mode = str(body.get("price_mode", "adj")).lower()

        def _to_adj_price(raw_or_adj_px: float) -> tuple[float, float]:
            if price_mode != "raw":
                return raw_or_adj_px, 1.0
            q = self._load_latest_quotes_and_industries([code], today_str).get(code, {})
            af = float(q.get("cum_adj_factor") or 1.0)
            return raw_or_adj_px * af, af

        if action == "BUY":
            profile = self._load_account_profile()
            flexible = (price_mode == "raw") or bool(body.get("allow_overweight", False))
            # Resolve Chinese name or partial symbol into canonical code if user typed name/6-digit code
            if flexible and not (code.startswith("sh.") or code.startswith("sz.") or code.startswith("bj.")):
                r_code, r_name, _ = self._resolve_stock_identity(code)
                if r_code:
                    code = r_code
                    if not body.get("code_name"):
                        body = {**body, "code_name": r_name}

            canon_in = self._canonical_code(code)
            existing = next((h for h in state.holdings if h.code == code or self._canonical_code(h.code) == canon_in), None)
            if existing is not None and not flexible:
                return {"error": f"{code} 已在持仓池中"}
            if existing is None and (not flexible) and len(state.holdings) >= state.max_slots:
                return {"error": f"持仓池已满 ({len(state.holdings)}/{state.max_slots})"}
            input_px = float(body.get("price", 0.0))
            if input_px <= 0:
                return {"error": "买入价格必须 > 0"}
            px, af = _to_adj_price(input_px)

            # Support recording exact real shares (A-share lots/hundreds) OR fallback RMB budget
            raw_shares_in = float(body.get("shares") or 0.0)
            if raw_shares_in > 0:
                budget = round(raw_shares_in * input_px, 2)
                shares = raw_shares_in / max(1e-9, af)
            else:
                default_b = float(profile.get("default_trade_amount") or 20000.0) if flexible else min(state.cash, state.nav / max(1, state.max_slots))
                budget = float(body.get("budget") or default_b)
                if budget <= 0:
                    return {"error": "买入金额或股数必须 > 0"}
                shares = budget / (px * 1.0015)

            extra_injected = 0.0
            if budget > state.cash + 1e-6:
                if not flexible:
                    return {"error": f"可用现金不足 (cash={state.cash:.2f})"}
                extra_injected = round(budget - max(0.0, float(state.cash)), 2)
                state.cash = 0.0
                profile["total_capital_injected"] = round(float(profile.get("total_capital_injected") or profile.get("base_capital") or 100000.0) + extra_injected, 2)
                self._save_account_profile(profile)
            else:
                state.cash = round(float(state.cash) - budget, 2)

            was_in_sys_ready = any(r.code == code for r in state.ready_buy_pool)
            ready_match = next((r for r in state.ready_buy_pool if r.code == code), None)
            explicit_origin = str(body.get("origin") or "").upper()
            origin = explicit_origin if explicit_origin in ("SYSTEM", "MANUAL") else ("SYSTEM" if was_in_sys_ready else "MANUAL")
            code_name = str(body.get("code_name") or (ready_match.code_name if ready_match else "") or "").strip()
            if not code_name:
                matches = self.search_stocks(code, limit=1).get("items") or []
                code_name = matches[0]["code_name"] if matches else code

            ledger_meta = self._load_ledger_meta()
            now_ts = datetime.now().strftime("%Y-%m-%d %H:%M")

            if existing is not None:
                total_cost = existing.cost_basis + budget
                total_shares = existing.shares + shares
                existing.entry_price_adj = (existing.entry_price_adj * existing.shares + px * shares) / max(1e-9, total_shares)
                existing.shares = total_shares
                existing.cost_basis = total_cost
                existing.peak_price_adj = max(existing.peak_price_adj, px)
                m = ledger_meta.get(code, {})
                m["add_count"] = int(m.get("add_count") or 1) + 1
                m["last_added_at"] = now_ts
                m.setdefault("origin", origin)
                m.setdefault("added_at", existing.entry_date)
                m.setdefault("source", "系统入选" if origin == "SYSTEM" else "手动录入")
                ledger_meta[code] = m
            else:
                trig_date = str(body.get("trigger_date") or (ready_match.trigger_date if ready_match else today_str))
                state.holdings.append(
                    HoldingPosition(
                        code=code,
                        code_name=code_name,
                        hypothesis_id="THREE_LAYER_B7_FIXED_5" if origin == "SYSTEM" else "MANUAL",
                        track="unified_3layer" if origin == "SYSTEM" else "manual_pick",
                        trigger_date=trig_date,
                        entry_date=today_str,
                        entry_price_adj=px,
                        shares=shares,
                        cost_basis=budget,
                        trigger_low_adj=float(body.get("trigger_low", input_px * 0.95)) * af,
                        peak_price_adj=px,
                        matched_hypotheses=["THREE_LAYER_B7_FIXED_5" if origin == "SYSTEM" else "MANUAL"],
                        hold_days=0,
                        current_stop_ret=-0.12,
                    )
                )
                ledger_meta[code] = {
                    "origin": origin,
                    "added_at": now_ts,
                    "entry_date": today_str,
                    "trigger_date": trig_date,
                    "source": "系统入选" if origin == "SYSTEM" else "手动录入",
                    "add_count": 1,
                }

            state.ready_buy_pool = [r for r in state.ready_buy_pool if r.code != code]
            # Also remove from manual ready-buy pool once bought
            mr = self._load_manual_ready()
            if any(x.get("code") == code for x in mr):
                self._save_manual_ready([x for x in mr if x.get("code") != code])

            state.nav = round(float(state.cash) + sum(float(h.cost_basis) for h in state.holdings), 2)
            self._save_state(state)
            self._save_ledger_meta(ledger_meta)
            verb = "加仓" if existing is not None else "买入"
            origin_cn = "手动" if origin == "MANUAL" else "系统"
            return {"ok": True, "message": f"已记录[{origin_cn}]{verb} {code_name}({code}) @ ¥{input_px:.2f}（投入 ¥{budget:,.0f}）", "state": state.to_dict()}

        if action == "SELL":
            canon_in = self._canonical_code(code)
            target = next((h for h in state.holdings if h.code == code or self._canonical_code(h.code) == canon_in), None)
            if target is None:
                return {"error": f"{code} 不在持仓池中"}
            code = target.code
            input_px = float(body.get("price", target.entry_price_adj))
            if input_px <= 0:
                return {"error": "卖出价格必须 > 0"}
            px, _af = _to_adj_price(input_px)
            proceeds = target.shares * px * (1.0 - 0.0015)
            state.cash = round(float(state.cash) + proceeds, 2)
            net_r = proceeds / target.cost_basis - 1.0
            state.holdings = [h for h in state.holdings if h.code != code]
            state.holding_reviews = [hr for hr in state.holding_reviews if hr.code != code]
            state.cooldown_until[code] = (datetime.strptime(today_str, "%Y-%m-%d") + timedelta(days=15)).strftime("%Y-%m-%d")
            state.nav = round(float(state.cash) + sum(float(h.cost_basis) for h in state.holdings), 2)
            self._save_state(state)

            ledger_meta = self._load_ledger_meta()
            if code in ledger_meta:
                ledger_meta.pop(code, None)
                self._save_ledger_meta(ledger_meta)

            # Append closed trade permanently
            t_path = self.mvp_dir / "portfolio_trades.parquet"
            new_row = pd.DataFrame(
                [
                    {
                        "code": target.code,
                        "code_name": target.code_name,
                        "hypothesis_id": target.hypothesis_id,
                        "track": target.track,
                        "resonance_count": max(1, len(target.matched_hypotheses)),
                        "trigger_date": target.trigger_date,
                        "entry_date": target.entry_date,
                        "exit_date": today_str,
                        "hold_days": target.hold_days,
                        "net_ret": round(float(net_r), 5),
                        "pnl": round(float(proceeds - target.cost_basis), 2),
                        "exit_reason": str(body.get("reason", "MANUAL_SELL")),
                    }
                ]
            )
            if t_path.exists():
                old_df = pd.read_parquet(t_path)
                pd.concat([old_df, new_row], ignore_index=True).to_parquet(t_path, index=False)
            else:
                new_row.to_parquet(t_path, index=False)
            return {"ok": True, "message": f"已记录卖出 {target.code_name}({code}) @ ¥{input_px:.2f} (净收益 {net_r*100:+.2f}%)", "state": state.to_dict()}

        return {"error": f"不支持的动作: {action}"}

    def manage_holding(self, body: dict[str, Any]) -> dict[str, Any]:
        """Allow human trader to correct/edit or delete a mistakenly recorded holding without polluting closed trades."""
        action = str(body.get("action", "UPDATE")).upper()
        raw_code = str(body.get("code", "")).strip()
        if not raw_code:
            return {"error": "缺少股票代码 code"}

        state = self._load_state()
        canon_in = self._canonical_code(raw_code)
        target = next((h for h in state.holdings if h.code == raw_code or self._canonical_code(h.code) == canon_in), None)
        if target is None:
            return {"error": f"持仓池中未找到 {raw_code}"}

        old_code = target.code
        ledger_meta = self._load_ledger_meta()

        if action == "DELETE":
            refund = float(target.cost_basis or 0.0)
            state.holdings = [h for h in state.holdings if h.code != old_code]
            state.holding_reviews = [hr for hr in state.holding_reviews if hr.code != old_code]
            state.cash = round(float(state.cash or 0.0) + refund, 2)
            state.nav = round(float(state.cash) + sum(float(h.cost_basis) for h in state.holdings), 2)
            self._save_state(state)
            if old_code in ledger_meta or canon_in in ledger_meta:
                ledger_meta.pop(old_code, None)
                ledger_meta.pop(canon_in, None)
                self._save_ledger_meta(ledger_meta)
            return _json_safe({"ok": True, "message": f"已删除持仓 {target.code_name} ({old_code})（未计入平仓盈亏）", "state": state.to_dict()})

        if action == "UPDATE":
            input_px = float(body.get("price") or 0.0)
            raw_shares = float(body.get("shares") or 0.0)
            if input_px <= 0:
                return {"error": "成本价必须 > 0"}
            if raw_shares <= 0:
                return {"error": "持股数必须 > 0"}

            entry_date = str(body.get("entry_date") or target.entry_date or state.as_of_date or datetime.now().strftime("%Y-%m-%d")).strip()[:10]
            ref_date = state.as_of_date or entry_date
            q = self._load_latest_quotes_and_industries([canon_in], ref_date).get(canon_in, {})
            af = float(q.get("cum_adj_factor") or 1.0)

            old_cost = float(target.cost_basis or 0.0)
            explicit_cost = body.get("cost_basis")
            new_cost = round(float(explicit_cost), 2) if (explicit_cost is not None and float(explicit_cost) > 0) else round(raw_shares * input_px, 2)

            # Canonicalize legacy bare 6-digit codes cleanly while preserving name
            new_code = canon_in if (canon_in.startswith(("sh.", "sz.", "bj."))) else old_code
            target.code = new_code
            if body.get("code_name"):
                target.code_name = str(body["code_name"]).strip()
            target.entry_date = entry_date
            target.entry_price_adj = round(input_px * af, 6)
            target.shares = raw_shares / max(1e-9, af)
            target.cost_basis = new_cost
            target.peak_price_adj = max(float(target.peak_price_adj or 0.0), target.entry_price_adj)

            origin_in = str(body.get("origin") or "").upper()
            if origin_in in ("SYSTEM", "MANUAL"):
                target.hypothesis_id = "THREE_LAYER_B7_FIXED_5" if origin_in == "SYSTEM" else "MANUAL"
                target.track = "unified_3layer" if origin_in == "SYSTEM" else "manual_pick"
                target.matched_hypotheses = [target.hypothesis_id]

            # Update cash & nav cleanly for cost delta
            state.cash = round(max(0.0, float(state.cash or 0.0) + (old_cost - new_cost)), 2)
            state.nav = round(float(state.cash) + sum(float(h.cost_basis) for h in state.holdings), 2)

            # Sync holding review code & cur_ret if present
            close_raw = q.get("close_raw")
            for hr in state.holding_reviews:
                if hr.code == old_code or self._canonical_code(hr.code) == canon_in:
                    hr.code = new_code
                    if close_raw and input_px > 0:
                        hr.cur_ret = round(float(close_raw) / input_px - 1.0, 4)

            # Sync ledger_meta
            m = dict(ledger_meta.pop(old_code, None) or ledger_meta.get(new_code) or {})
            if origin_in in ("SYSTEM", "MANUAL"):
                m["origin"] = origin_in
                m["source"] = "系统入选" if origin_in == "SYSTEM" else "手动录入"
            m["entry_date"] = entry_date
            m["added_at"] = entry_date if not m.get("added_at") or str(m.get("added_at"))[:10] != entry_date else m["added_at"]
            m["updated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M")
            ledger_meta[new_code] = m

            self._save_state(state)
            self._save_ledger_meta(ledger_meta)
            return _json_safe(
                {
                    "ok": True,
                    "message": f"已修改持仓 {target.code_name} ({new_code})：{int(round(raw_shares))}股 @ ¥{input_px:.2f}（投入 ¥{new_cost:,.0f}）",
                    "state": state.to_dict(),
                }
            )

        return {"error": f"不支持的持仓操作: {action}"}

    def trigger_job(self, body: dict[str, Any]) -> dict[str, Any]:
        action = str(body.get("action", "")).strip()
        if action == "daily_refresh":
            sync_args = ["sync-daily", "--with-factors"]
            if body.get("with_macro"):
                sync_args.append("--with-macro")
            if body.get("with_financials"):
                sync_args.append("--with-financials")

            def _resolve_daily_args() -> list[str]:
                d = str(body.get("date") or self._data_watermarks().get("latest_factor_date") or "")
                if not d:
                    return []
                return ["mvp-daily", "--date", d]

            return self.jobs.start_pipeline(
                "一键盘后更新（同步数据+刷新今日决策）",
                [
                    ("第 1/2 步：同步行情与增量因子", sync_args),
                    ("第 2/2 步：三层评分扫描并刷新今日决策", _resolve_daily_args),
                ],
            )

        if action == "sync_daily":
            args = ["sync-daily", "--with-factors"]
            if body.get("with_macro"):
                args.append("--with-macro")
            if body.get("with_financials"):
                args.append("--with-financials")
            return self.jobs.start_job("盘后同步数据+因子", args)

        if action == "mvp_daily":
            d = str(body.get("date") or self._data_watermarks().get("latest_factor_date") or "")
            if not d:
                return {"error": "请指定交易日 date (YYYY-MM-DD)"}
            args = ["mvp-daily", "--date", d]
            if body.get("dry_run"):
                args.append("--dry-run")
            return self.jobs.start_job(f"盘后四池扫描 ({d})", args)

        if action == "mvp_mine":
            s = str(body.get("start_date", "2016-01-01"))
            e = str(body.get("as_of_date", "2019-12-31"))
            return self.jobs.start_job(f"滚动挖掘假设 ({s}..{e})", ["mvp-mine", "--start-date", s, "--as-of-date", e])

        if action == "factor_health":
            s = str(body.get("start_date", "2016-01-01"))
            e = str(body.get("as_of_date", "2019-12-31"))
            return self.jobs.start_job(f"因子健康体检 ({s}..{e})", ["mvp-factor-health", "--start-date", s, "--as-of-date", e])

        if action == "mvp_walkforward":
            s = str(body.get("start_date", "2016-01-04"))
            e = str(body.get("end_date", "2026-12-11"))
            slots = str(int(body.get("max_slots", 5)))
            sel = str(body.get("selection_mode", "three_layer_b7"))
            return self.jobs.start_job(
                f"三层统一评分滚动模拟 ({s}..{e})",
                ["mvp-walkforward", "--start-date", s, "--end-date", e, "--max-slots", slots, "--selection-mode", sel],
            )

        return {"error": f"未知任务类型: {action}"}


def build_handler_class(service: CockpitService) -> type[BaseHTTPRequestHandler]:
    class CockpitHTTPHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            logger.debug("%s - %s", self.address_string(), fmt % args)

        def _send_json(self, payload: Any, status: int = HTTPStatus.OK) -> None:
            raw = json.dumps(_json_safe(payload), ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _send_static(self, rel_path: str) -> None:
            safe_rel = rel_path.lstrip("/") or "index.html"
            target = (STATIC_DIR / safe_rel).resolve()
            if not str(target).startswith(str(STATIC_DIR.resolve())) or not target.is_file():
                self.send_error(HTTPStatus.NOT_FOUND, "Not Found")
                return
            ctype, _ = mimetypes.guess_type(str(target))
            data = target.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", f"{ctype or 'application/octet-stream'}; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            qs = urllib.parse.parse_qs(parsed.query)

            try:
                if path == "/api/today":
                    self._send_json(service.get_today_plan())
                elif path == "/api/overview":
                    self._send_json(service.get_overview())
                elif path == "/api/holdings":
                    limit = int(qs.get("limit", ["100"])[0])
                    self._send_json(service.get_holdings(limit=limit))
                elif path == "/api/ready":
                    limit = int(qs.get("limit", ["150"])[0])
                    self._send_json(service.get_ready_buy(limit=limit))
                elif path == "/api/watch":
                    limit = int(qs.get("limit", ["150"])[0])
                    self._send_json(service.get_watch_pool(limit=limit))
                elif path == "/api/strategies":
                    st = qs.get("status", ["ALL"])[0]
                    md = qs.get("mode", ["ALL"])[0]
                    self._send_json(service.get_strategies(status=st, mode=md))
                elif path == "/api/factors/health":
                    self._send_json(service.get_factor_health())
                elif path == "/api/stock/search":
                    q = qs.get("q", [""])[0]
                    limit = int(qs.get("limit", ["10"])[0])
                    self._send_json(service.search_stocks(q, limit=limit))
                elif path == "/api/stock/score":
                    q = qs.get("code", [""])[0]
                    if not q:
                        self._send_json({"error": "Missing query param: code"}, status=HTTPStatus.BAD_REQUEST)
                        return
                    self._send_json(service.get_stock_score(q))
                elif path == "/api/stock":
                    q = qs.get("code", [""])[0]
                    ad = qs.get("anchor_date", [None])[0]
                    if not q:
                        self._send_json({"error": "Missing query param: code"}, status=HTTPStatus.BAD_REQUEST)
                        return
                    self._send_json(service.get_stock_detail(q, anchor_date=ad))
                elif path == "/api/observe":
                    d = qs.get("date", [service._data_watermarks().get("latest_factor_date", "2022-12-30")])[0]
                    m = qs.get("mode", ["trend_10d"])[0]
                    self._send_json(service.get_live_observe(d, mode=m))
                elif path == "/api/account/profile":
                    self._send_json(service._load_account_profile())
                elif path == "/api/export/pools.xlsx":
                    scope = qs.get("scope", ["all"])[0]
                    data, fname = service.export_pools_excel(scope=scope)
                    encoded = urllib.parse.quote(fname)
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
                    self.send_header("Content-Disposition", f"attachment; filename=\"stock_sd_pools.xlsx\"; filename*=UTF-8''{encoded}")
                    self.send_header("Content-Length", str(len(data)))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(data)
                elif path == "/api/jobs":
                    self._send_json({"jobs": service.jobs.list_jobs()})
                elif path == "/" or path.startswith("/static/"):
                    rel = "index.html" if path == "/" else path.removeprefix("/static/")
                    self._send_static(rel)
                else:
                    self._send_static(path)
            except Exception as exc:  # noqa: BLE001
                logger.exception("GET %s failed", path)
                self._send_json({"error": str(exc)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)

        def do_POST(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length) if length > 0 else b"{}"
            try:
                body = json.loads(raw_body.decode("utf-8"))
            except Exception:  # noqa: BLE001
                self._send_json({"error": "Invalid JSON body"}, status=HTTPStatus.BAD_REQUEST)
                return

            try:
                if path == "/api/jobs/run":
                    res = service.trigger_job(body)
                    code = HTTPStatus.BAD_REQUEST if "error" in res else HTTPStatus.OK
                    self._send_json(res, status=code)
                elif path == "/api/portfolio/trade":
                    res = service.manual_record_trade(body)
                    code = HTTPStatus.BAD_REQUEST if "error" in res else HTTPStatus.OK
                    self._send_json(res, status=code)
                elif path == "/api/portfolio/holding":
                    res = service.manage_holding(body)
                    code = HTTPStatus.BAD_REQUEST if "error" in res else HTTPStatus.OK
                    self._send_json(res, status=code)
                elif path == "/api/ready/manual":
                    res = service.manage_manual_ready(body)
                    code = HTTPStatus.BAD_REQUEST if "error" in res else HTTPStatus.OK
                    self._send_json(res, status=code)
                elif path == "/api/account/profile":
                    res = service.update_account_profile(body)
                    code = HTTPStatus.BAD_REQUEST if "error" in res else HTTPStatus.OK
                    self._send_json(res, status=code)
                else:
                    self._send_json({"error": "Not Found"}, status=HTTPStatus.NOT_FOUND)
            except Exception as exc:  # noqa: BLE001
                logger.exception("POST %s failed", path)
                self._send_json({"error": str(exc)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)

    return CockpitHTTPHandler


def run_server(
    data_cfg: DataConfig,
    host: str = "127.0.0.1",
    port: int = 8765,
    open_browser: bool = True,
) -> None:
    service = CockpitService(data_cfg)
    handler_cls = build_handler_class(service)
    server = ThreadingHTTPServer((host, port), handler_cls)
    url = f"http://{host}:{port}"
    logger.info("Stock SD 4-Pool Cockpit UI running at %s (Ctrl+C to stop)", url)
    if open_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logger.info("Shutting down Stock SD UI server...")
    finally:
        server.server_close()
