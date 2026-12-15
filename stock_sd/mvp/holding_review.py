"""HoldingReviewOp (Rule 1): Dynamic holding health diagnosis, expectation-drift alert & opportunity-cost switch evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from stock_sd.mvp.objects import HoldingPosition, HoldingReview, ReadyBuyItem


@dataclass(frozen=True)
class HoldingReviewConfig:
    """Thresholds for expectation-drift alerts and holding-vs-ready opportunity-cost switches."""

    min_hold_days_for_switch: int = 3
    protect_strong_rally_ret: float = 0.12  # Do not interrupt an accelerating +12%+ main wave for marginal switches
    switch_score_gap_min: float = 22.0  # ReadyBuy #1 must beat holding continuation score by >= 22 pts (covers friction)
    auto_switch_holding_max_score: float = 48.0  # In automated sim, only auto-rotate clearly lagging holdings
    auto_switch_gap_min: float = 26.0
    weak_early_min_days: int = 3
    weak_early_max_days: int = 6
    weak_mid_days: int = 7
    weak_mid_min_ret: float = 0.05


class HoldingReviewOp:
    """Evaluates every active holding daily against BOTH expected trajectory AND fresh ReadyBuyPool opportunity cost."""

    def __init__(self, cfg: HoldingReviewConfig | None = None) -> None:
        self.cfg = cfg or HoldingReviewConfig()

    def review_holdings(
        self,
        trade_date: str,
        holdings: list[HoldingPosition],
        bars_today: dict[str, tuple[float, float, float, float, bool, bool, bool, bool, bool]],
        day_panel: pd.DataFrame,
        holding_scores: dict[str, float],
        ready_buy_pool: list[ReadyBuyItem],
    ) -> list[HoldingReview]:
        """Generate one actionable HoldingReview card per holding position on trade_date."""
        if not holdings:
            return []

        top_ready = ready_buy_pool[0] if ready_buy_pool else None
        top_code = top_ready.code if top_ready else ""
        top_name = top_ready.code_name if top_ready else ""
        top_score = float(top_ready.score) if top_ready else 0.0

        # Quick factor lookup for current holdings
        fac_lookup: dict[str, dict[str, Any]] = {}
        if not day_panel.empty:
            h_codes = {h.code for h in holdings}
            sub = day_panel[day_panel["code"].isin(h_codes)]
            for _, row in sub.iterrows():
                fac_lookup[str(row["code"])] = row.to_dict()

        reviews: list[HoldingReview] = []
        for pos in holdings:
            bar = bars_today.get(pos.code)
            cur_c = bar[3] if (bar is not None and bar[3] > 0.0) else pos.entry_price_adj
            cur_ret = (cur_c / pos.entry_price_adj - 1.0) if pos.entry_price_adj > 0 else 0.0
            peak_ret = (pos.peak_price_adj / pos.entry_price_adj - 1.0) if pos.entry_price_adj > 0 else 0.0
            h_score = float(holding_scores.get(pos.code, 50.0))
            gap = round(top_score - h_score, 1) if top_ready else 0.0

            f_row = fac_lookup.get(pos.code, {})
            svi5 = float(f_row.get("stock_vs_ind_5d", 0.0)) if pd.notna(f_row.get("stock_vs_ind_5d", np.nan)) else 0.0
            bcp = float(f_row.get("bar_close_pos", 0.5)) if pd.notna(f_row.get("bar_close_pos", np.nan)) else 0.5
            usp = float(f_row.get("upper_shadow_pressure", 0.0)) if pd.notna(f_row.get("upper_shadow_pressure", np.nan)) else 0.0
            vr20 = float(f_row.get("vol_ratio_20d", 1.0)) if pd.notna(f_row.get("vol_ratio_20d", np.nan)) else 1.0
            above_ma20 = bool(f_row.get("above_ma20", True)) if pd.notna(f_row.get("above_ma20", True)) else True

            # 1. Hard/Trajectory exit already scheduled
            if pos.pending_exit:
                reviews.append(
                    HoldingReview(
                        trade_date=trade_date,
                        code=pos.code,
                        code_name=pos.code_name,
                        hypothesis_id=pos.hypothesis_id,
                        hold_days=pos.hold_days,
                        cur_ret=round(cur_ret, 4),
                        peak_ret=round(peak_ret, 4),
                        holding_score=round(h_score, 1),
                        top_ready_code=top_code,
                        top_ready_name=top_name,
                        top_ready_score=round(top_score, 1),
                        score_gap=gap,
                        status="HARD_EXIT",
                        reason=f"已触发退出契约 `{pos.pending_exit_reason}`",
                        suggested_action="明日 09:25 开盘卖出",
                    )
                )
                continue

            # 2. Expectation-drift checks (even when slightly profitable!)
            weak_reasons: list[str] = []
            if self.cfg.weak_early_min_days <= pos.hold_days <= self.cfg.weak_early_max_days:
                if cur_ret < 0.015 and svi5 < -0.025 and bcp < 0.45:
                    weak_reasons.append(f"持有初期({pos.hold_days}日)跑输行业({svi5*100:+.1f}%)且收盘偏弱")
            if pos.hold_days >= self.cfg.weak_mid_days and cur_ret < self.cfg.weak_mid_min_ret and peak_ret < 0.12:
                if h_score < 50.0 or not above_ma20:
                    weak_reasons.append(
                        f"持有{pos.hold_days}日涨幅滞后({cur_ret*100:+.1f}%)且{'跌破MA20' if not above_ma20 else f'续涨分偏低({h_score:.0f})'}"
                    )
            if 0.03 <= cur_ret < 0.20 and usp >= 1.3 and vr20 >= 2.0 and bcp <= 0.30:
                weak_reasons.append(f"浮盈({cur_ret*100:+.1f}%)阶段出现放量上影抛压墙(usp={usp:.1f})")

            # 3. Opportunity-cost switch check against today's ReadyBuyPool #1
            switch_triggered = (
                top_ready is not None
                and pos.hold_days >= self.cfg.min_hold_days_for_switch
                and cur_ret < self.cfg.protect_strong_rally_ret
                and gap >= self.cfg.switch_score_gap_min
            )

            if switch_triggered:
                base_note = "；".join(weak_reasons) + "；" if weak_reasons else ""
                reviews.append(
                    HoldingReview(
                        trade_date=trade_date,
                        code=pos.code,
                        code_name=pos.code_name,
                        hypothesis_id=pos.hypothesis_id,
                        hold_days=pos.hold_days,
                        cur_ret=round(cur_ret, 4),
                        peak_ret=round(peak_ret, 4),
                        holding_score=round(h_score, 1),
                        top_ready_code=top_code,
                        top_ready_name=top_name,
                        top_ready_score=round(top_score, 1),
                        score_gap=gap,
                        status="SUGGEST_SWITCH",
                        reason=f"{base_note}续涨分({h_score:.0f})显著逊于待买#1 {top_name}({top_score:.0f}, 差+{gap:.0f})",
                        suggested_action=f"建议兑现调出，换入 {top_code} {top_name}",
                    )
                )
            elif weak_reasons:
                reviews.append(
                    HoldingReview(
                        trade_date=trade_date,
                        code=pos.code,
                        code_name=pos.code_name,
                        hypothesis_id=pos.hypothesis_id,
                        hold_days=pos.hold_days,
                        cur_ret=round(cur_ret, 4),
                        peak_ret=round(peak_ret, 4),
                        holding_score=round(h_score, 1),
                        top_ready_code=top_code,
                        top_ready_name=top_name,
                        top_ready_score=round(top_score, 1),
                        score_gap=gap,
                        status="WARN_WEAK",
                        reason="；".join(weak_reasons),
                        suggested_action="走势弱于预期，重点关注/逢高止盈或减仓",
                    )
                )
            else:
                reviews.append(
                    HoldingReview(
                        trade_date=trade_date,
                        code=pos.code,
                        code_name=pos.code_name,
                        hypothesis_id=pos.hypothesis_id,
                        hold_days=pos.hold_days,
                        cur_ret=round(cur_ret, 4),
                        peak_ret=round(peak_ret, 4),
                        holding_score=round(h_score, 1),
                        top_ready_code=top_code,
                        top_ready_name=top_name,
                        top_ready_score=round(top_score, 1),
                        score_gap=gap,
                        status="HOLD_STRONG",
                        reason=f"走势符合预期(续涨分 {h_score:.0f}，浮盈 {cur_ret*100:+.1f}%)",
                        suggested_action="继续持有跟踪鱼身",
                    )
                )
        return reviews
