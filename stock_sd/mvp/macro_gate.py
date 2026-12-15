"""MacroPositionGateOp (Gate 1): Decoupled L1 Macro + L2 Market Water-Level Target Exposure Controller.

Uses strictly causal L1+L2 Bedrock factors (equity_risk_premium, credit_bond_mom_60d, us2y_yield,
usd_cny_chg_20d, mkt_amt_ratio_5_20, mkt_above_ma20_pct, hs300_ma20_dev) to suggest target portfolio
exposure (0%..100%) without blocking daily ReadyBuyPool (4-7) benchmark recommendations!
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class MacroGateDecision:
    """Daily post-close market environment & target exposure recommendation (Gate 1)."""

    trade_date: str
    regime_state: str
    env_label: str  # "OFFENSIVE_HIGH" | "ROTATION_NORMAL" | "CAUTIOUS_LIGHT" | "DEFENSIVE_CASH"
    env_score: float  # Continuous score roughly in [-4, +4]
    target_exposure_pct: float  # Suggested max portfolio exposure (0.0 .. 1.0)
    max_auto_slots: int  # Max concurrent slots in automated walk-forward simulator
    allow_new_auto_entries: bool
    reasons: list[str] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _fval(row: pd.Series | dict[str, Any], key: str) -> float | None:
    v = row.get(key)
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return None
    try:
        fv = float(v)
        return fv if np.isfinite(fv) else None
    except (TypeError, ValueError):
        return None


class MacroPositionGateOp:
    """Evaluates Gate 1 (L1 Macro + L2 Market Water Level) strictly causally as of trade_date T."""

    @staticmethod
    def evaluate(
        trade_date: str,
        context_row: pd.Series | dict[str, Any] | None,
        max_slots: int = 4,
    ) -> MacroGateDecision:
        if context_row is None or (isinstance(context_row, pd.Series) and context_row.empty):
            return MacroGateDecision(
                trade_date=trade_date,
                regime_state="ROTATION",
                env_label="ROTATION_NORMAL",
                env_score=0.0,
                target_exposure_pct=0.75,
                max_auto_slots=max(1, max_slots - 1),
                allow_new_auto_entries=True,
                reasons=["缺少宏观上下文，默认轮动中性仓位"],
            )

        regime = str(context_row.get("regime_state", "ROTATION") or "ROTATION")
        erp = _fval(context_row, "equity_risk_premium")
        cb_mom = _fval(context_row, "credit_bond_mom_60d")
        us2y = _fval(context_row, "us2y_yield")
        fx20 = _fval(context_row, "usd_cny_chg_20d")
        amt520 = _fval(context_row, "mkt_amt_ratio_5_20")
        ma20_pct = _fval(context_row, "mkt_above_ma20_pct")
        hs300_dev = _fval(context_row, "hs300_ma20_dev")

        score = 0.0
        reasons: list[str] = []

        # L1 Macro Cycle (slow anchors)
        if erp is not None:
            if erp >= 0.8:
                score += 1.0
                reasons.append(f"股债性价比ERP较高({erp:+.2f},+)")
            elif erp <= -0.5:
                score -= 1.0
                reasons.append(f"股债性价比ERP偏低({erp:+.2f},-)")

        if cb_mom is not None:
            if cb_mom >= 0.01:
                score += 0.7
                reasons.append(f"国内信用债宽松({cb_mom*100:+.1f}%,+)")
            elif cb_mom <= -0.005:
                score -= 0.8
                reasons.append(f"国内信用债偏紧({cb_mom*100:+.1f}%,-)")

        if us2y is not None:
            if us2y >= 3.0:
                score -= 0.9
                reasons.append(f"美债2Y高位紧缩压制({us2y:.2f}%,-)")
            elif us2y <= 1.5:
                score += 0.5
                reasons.append(f"美债2Y低位友好({us2y:.2f}%,+)")

        if fx20 is not None:
            if fx20 >= 0.015:
                score -= 0.7
                reasons.append(f"人民币快速贬值外资承压({fx20*100:+.1f}%,-)")
            elif fx20 <= -0.01:
                score += 0.5
                reasons.append(f"人民币升值外资友好({fx20*100:+.1f}%,+)")

        # L2 Market Water Level & Trend (fast context)
        if amt520 is not None:
            if amt520 >= 1.08:
                score += 0.9
                reasons.append(f"全A 5/20日放量增量({amt520:.2f},+)")
            elif amt520 <= 0.88:
                score -= 0.9
                reasons.append(f"全A 5/20日缩量退潮({amt520:.2f},-)")

        if ma20_pct is not None:
            if ma20_pct >= 0.55:
                score += 0.6
            elif ma20_pct < 0.30:
                score -= 1.1
                reasons.append(f"全A站上MA20占比极低({ma20_pct*100:.0f}%,-)")

        if hs300_dev is not None and hs300_dev <= -0.035:
            score -= 0.8
            reasons.append(f"沪深300显著破20日线({hs300_dev*100:+.1f}%,-)")

        # Hard bear-market drawdown protection (e.g., 2022 tightening + trend breakdown)
        severe_bear = (
            (regime == "DEFENSIVE" and score <= -1.2)
            or (ma20_pct is not None and ma20_pct < 0.25 and (hs300_dev is not None and hs300_dev < -0.03))
            or score <= -2.0
        )

        if severe_bear:
            env_label = "DEFENSIVE_CASH"
            target_exp = 0.0
            auto_slots = 0
            allow_new = False
        elif score <= -0.7 or regime == "DEFENSIVE":
            env_label = "CAUTIOUS_LIGHT"
            target_exp = 0.25
            auto_slots = max(1, max_slots // 4)
            allow_new = True
        elif score >= 1.2 and regime != "DEFENSIVE":
            env_label = "OFFENSIVE_HIGH"
            target_exp = 1.00
            auto_slots = max_slots
            allow_new = True
        else:
            env_label = "ROTATION_NORMAL"
            target_exp = 0.75
            auto_slots = max(1, min(max_slots, max_slots - 1))
            allow_new = True

        return MacroGateDecision(
            trade_date=trade_date,
            regime_state=regime,
            env_label=env_label,
            env_score=round(float(score), 2),
            target_exposure_pct=target_exp,
            max_auto_slots=auto_slots,
            allow_new_auto_entries=allow_new,
            reasons=reasons or ["宏观与市场水位中性"],
            metrics={
                "equity_risk_premium": erp,
                "credit_bond_mom_60d": cb_mom,
                "us2y_yield": us2y,
                "usd_cny_chg_20d": fx20,
                "mkt_amt_ratio_5_20": amt520,
                "mkt_above_ma20_pct": ma20_pct,
                "hs300_ma20_dev": hs300_dev,
            },
        )
