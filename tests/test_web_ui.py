"""Unit tests for the local Stock SD Web UI API server & manual trade recording."""

from __future__ import annotations

import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

from stock_sd.data.config import DataConfig
from stock_sd.web.server import CockpitService, build_handler_class


def test_web_ui_endpoints_and_manual_trade_lifecycle(tmp_path: Path) -> None:
    cfg = DataConfig.from_yaml()
    service = CockpitService(cfg, mvp_dir=tmp_path)
    handler_cls = build_handler_class(service)
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()

    try:
        base = f"http://127.0.0.1:{port}"
        # 1) HTML page served cleanly (incl. deep strategy/factor subtabs & score breakdown container)
        html = urllib.request.urlopen(f"{base}/").read().decode("utf-8")
        assert "Stock SD" in html and "1. 持仓池" in html
        assert "tools-strategy" in html and "tools-factors" in html and "smScoreBreakdown" in html
        assert "editHoldingModal" in html and "tmSizingRef" in html

        # 2) Core GET JSON endpoints (including new /api/today & /api/stock/search)
        for ep in ["/api/today", "/api/overview", "/api/holdings", "/api/ready", "/api/watch", "/api/strategies", "/api/factors/health", "/api/jobs"]:
            payload = json.loads(urllib.request.urlopen(f"{base}{ep}").read().decode("utf-8"))
            assert isinstance(payload, dict)

        today_res = json.loads(urllib.request.urlopen(f"{base}/api/today").read().decode("utf-8"))
        assert "freshness" in today_res and "slot_plan" in today_res and "clipboard_plan_text" in today_res
        assert "system_status" in today_res and today_res["system_status"]["bars"]["end_date"]
        assert today_res["account_profile"]["base_capital"] == 100000.0
        assert today_res["account_profile"]["default_trade_amount"] == 20000.0
        assert today_res["account_profile"]["flexible_max_capital"] == 200000.0

        # Account profile update endpoint
        prof_req = urllib.request.Request(
            f"{base}/api/account/profile",
            data=json.dumps({"base_capital": 100000, "default_trade_amount": 20000, "flexible_max_capital": 200000}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        prof_res = json.loads(urllib.request.urlopen(prof_req).read().decode("utf-8"))
        assert prof_res["ok"] is True

        search_res = json.loads(urllib.request.urlopen(f"{base}/api/stock/search?q=688711").read().decode("utf-8"))
        assert any(it["code"] == "sh.688711" for it in search_res["items"])

        strat_res = json.loads(urllib.request.urlopen(f"{base}/api/strategies").read().decode("utf-8"))
        core = strat_res["production_core"]
        assert core["strategy_id"] == "SINGLE_S01_B7"
        assert core["execution_rules"]["max_per_industry"] == 1
        assert core["execution_rules"]["b7_fixed_bonus"] == 5.0
        assert round(sum(layer["weight"] for layer in core["layers"]), 1) == 100.0
        assert len(core["core_factors"]) == 10

        # 3) Manual BUY & SELL round-trip through /api/portfolio/trade (legacy adj mode)
        buy_req = urllib.request.Request(
            f"{base}/api/portfolio/trade",
            data=json.dumps({"action": "BUY", "code": "sh.688711", "code_name": "宏微科技", "price": 50.0, "budget": 25000.0, "date": "2022-11-09"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        buy_res = json.loads(urllib.request.urlopen(buy_req).read().decode("utf-8"))
        assert buy_res["ok"] is True and len(buy_res["state"]["holdings"]) == 1

        sell_req = urllib.request.Request(
            f"{base}/api/portfolio/trade",
            data=json.dumps({"action": "SELL", "code": "sh.688711", "price": 60.0, "date": "2022-11-25"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        sell_res = json.loads(urllib.request.urlopen(sell_req).read().decode("utf-8"))
        assert sell_res["ok"] is True and len(sell_res["state"]["holdings"]) == 0
        assert (tmp_path / "portfolio_trades.parquet").exists()

        # 3b) Raw broker-price BUY, flexible add-on overweight (>100k cash -> up to 200k allowed!), & SELL round-trip
        buy_raw = urllib.request.Request(
            f"{base}/api/portfolio/trade",
            data=json.dumps({"action": "BUY", "code": "sh.600177", "price": 9.31, "price_mode": "raw", "budget": 20000.0, "date": "2026-12-11"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        buy_raw_res = json.loads(urllib.request.urlopen(buy_raw).read().decode("utf-8"))
        assert buy_raw_res["ok"] is True and len(buy_raw_res["state"]["holdings"]) == 1
        assert buy_raw_res["state"]["holdings"][0]["code_name"] == "雅戈尔"
        assert buy_raw_res["state"]["holdings"][0]["entry_price_adj"] > 20.0

        # Flexible overweight add-on (buying an extra 120,000 > remaining cash -> allowed cleanly!)
        buy_addon = urllib.request.Request(
            f"{base}/api/portfolio/trade",
            data=json.dumps({"action": "BUY", "code": "sh.600177", "price": 9.50, "price_mode": "raw", "budget": 120000.0, "date": "2026-12-11"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        buy_addon_res = json.loads(urllib.request.urlopen(buy_addon).read().decode("utf-8"))
        assert buy_addon_res["ok"] is True and len(buy_addon_res["state"]["holdings"]) == 1
        assert buy_addon_res["state"]["holdings"][0]["cost_basis"] == 140000.0

        sell_raw = urllib.request.Request(
            f"{base}/api/portfolio/trade",
            data=json.dumps({"action": "SELL", "code": "sh.600177", "price": 10.24, "price_mode": "raw", "date": "2026-12-11"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        sell_raw_res = json.loads(urllib.request.urlopen(sell_raw).read().decode("utf-8"))
        assert sell_raw_res["ok"] is True and len(sell_raw_res["state"]["holdings"]) == 0

        # 3c) Non-system stock objective scoring + manual ready-buy + exact shares buy (>20k) + NAV-anchored sizing
        sc_res = json.loads(urllib.request.urlopen(f"{base}/api/stock/score?code=sh.600519").read().decode("utf-8"))
        assert sc_res["code"] == "sh.600519" and sc_res["score"] is not None
        assert "s_macro" in sc_res["score_breakdown"] and "s_spear" in sc_res["score_breakdown"]
        assert "pos_250d" in sc_res["core_factors"]
        assert isinstance(sc_res["risk_warnings"], list) and sc_res["advice"]
        # Mega-cap blue chip (Moutai) must get accurate blue-chip explanation instead of "资金关注度不足"
        assert not any("资金关注度不足" in w for w in sc_res["risk_warnings"])

        add_mr = urllib.request.Request(
            f"{base}/api/ready/manual",
            data=json.dumps({"action": "ADD", "code": "sh.600519", "note": "人工观察"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        add_mr_res = json.loads(urllib.request.urlopen(add_mr).read().decode("utf-8"))
        assert add_mr_res["ok"] is True

        ready_after = json.loads(urllib.request.urlopen(f"{base}/api/ready").read().decode("utf-8"))
        m_item = next((x for x in ready_after["active"] if x["code"] == "sh.600519"), None)
        assert m_item is not None and m_item["origin"] == "MANUAL" and m_item["score"] > 0

        # Buy 1 lot (100 shares @ 1525 -> exact 152,500 RMB > 20k!) & verify actual recorded + origin=MANUAL + NAV stays anchored
        buy_shares_req = urllib.request.Request(
            f"{base}/api/portfolio/trade",
            data=json.dumps({"action": "BUY", "code": "sh.600519", "price": 1525.0, "shares": 100, "price_mode": "raw", "date": "2026-12-15"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        buy_shares_res = json.loads(urllib.request.urlopen(buy_shares_req).read().decode("utf-8"))
        assert buy_shares_res["ok"] is True
        h_after = json.loads(urllib.request.urlopen(f"{base}/api/holdings").read().decode("utf-8"))
        mt_h = next((x for x in h_after["holdings"] if x["code"] == "sh.600519"), None)
        assert mt_h is not None and mt_h["origin"] == "MANUAL" and mt_h["cost_basis"] == 152500.0
        assert mt_h["real_shares"] == 100
        assert mt_h["objective_score"] is not None and len(mt_h["risk_warnings"]) >= 1
        assert h_after["nav_sizing"]["base_capital"] == 100000.0

        # 3d) Edit existing holding (fix mistyped price / shares / date / origin) & delete mistaken holding without polluting trades
        trades_before = len(h_after["closed_trades"])
        edit_req = urllib.request.Request(
            f"{base}/api/portfolio/holding",
            data=json.dumps({
                "action": "UPDATE",
                "code": "600519",
                "price": 1500.0,
                "shares": 200,
                "entry_date": "2026-12-12",
                "origin": "SYSTEM",
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        edit_res = json.loads(urllib.request.urlopen(edit_req).read().decode("utf-8"))
        assert edit_res["ok"] is True
        h_edited = json.loads(urllib.request.urlopen(f"{base}/api/holdings").read().decode("utf-8"))
        mt_e = next((x for x in h_edited["holdings"] if x["code"] == "sh.600519"), None)
        assert mt_e is not None and mt_e["cost_basis"] == 300000.0 and mt_e["real_shares"] == 200
        assert mt_e["entry_date"] == "2026-12-12" and mt_e["origin"] == "SYSTEM"

        del_req = urllib.request.Request(
            f"{base}/api/portfolio/holding",
            data=json.dumps({"action": "DELETE", "code": "sh.600519"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        del_res = json.loads(urllib.request.urlopen(del_req).read().decode("utf-8"))
        assert del_res["ok"] is True
        h_deleted = json.loads(urllib.request.urlopen(f"{base}/api/holdings").read().decode("utf-8"))
        assert len(h_deleted["holdings"]) == 0 and len(h_deleted["closed_trades"]) == trades_before

        # 4) Export Ready-Buy & Watch pools to Excel (.xlsx)
        import io
        from openpyxl import load_workbook

        xlsx_bytes = urllib.request.urlopen(f"{base}/api/export/pools.xlsx?scope=all").read()
        wb = load_workbook(io.BytesIO(xlsx_bytes))
        assert wb.sheetnames == ["待买池", "观察池"]
        assert wb["待买池"].cell(1, 2).value == "纯代码"
        assert wb["观察池"].cell(1, 2).value == "纯代码"
        # Single-sheet scope exports cleanly
        wb_r = load_workbook(io.BytesIO(urllib.request.urlopen(f"{base}/api/export/pools.xlsx?scope=ready").read()))
        assert wb_r.sheetnames == ["待买池"]
        wb_w = load_workbook(io.BytesIO(urllib.request.urlopen(f"{base}/api/export/pools.xlsx?scope=watch").read()))
        assert wb_w.sheetnames == ["观察池"]

        # 5) Stock K-line + timeline + v1.0 core 10 factors endpoint on real local Parquet data
        stock_res = json.loads(urllib.request.urlopen(f"{base}/api/stock?code=sh.688711&anchor_date=2022-11-08").read().decode("utf-8"))
        assert stock_res["code"] == "sh.688711"
        assert len(stock_res["candles"]) > 20
        assert len(stock_res["trades"]) == 1
        snap = stock_res["factor_snapshot"]
        assert "pos_250d" in snap and "ind_profit_yoy_med" in snap and "ivol_20d" in snap
        assert stock_res.get("score_info") is not None and "score_breakdown" in stock_res["score_info"]
    finally:
        server.shutdown()
        server.server_close()
