/* =========================================================================
   Stock SD · External-Focused Trading Workbench
   ========================================================================= */

const STATE = {
  today: null,
  overview: null,
  holdings: null,
  ready: null,
  watch: null,
  strategies: null,
  factorHealth: null,
  jobTimer: null,
  dismissedJobId: null,
  searchTimer: null,
  searchActiveIdx: -1,
  searchItems: [],
  tmSearchTimer: null,
  tmSearchItems: [],
  tmSelectedCode: "",
  tmSelectedName: "",
  tmScoreInfo: null,
  equityData: [],
  klineState: null,
};

const fmtPct = (v, digits = 2) => {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return "-";
  const num = Number(v) * 100;
  return `${num >= 0 ? "+" : ""}${num.toFixed(digits)}%`;
};
const fmtPctRaw = (v, digits = 2) => {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return "-";
  const num = Number(v);
  return `${num >= 0 ? "+" : ""}${num.toFixed(digits)}%`;
};
const fmtNum = (v, digits = 2) => (v === null || v === undefined || Number.isNaN(Number(v)) ? "-" : Number(v).toFixed(digits));
const fmtMoney = (v) => (v === null || v === undefined || Number.isNaN(Number(v)) ? "-" : `¥${Number(v).toLocaleString("zh-CN", { maximumFractionDigits: 0 })}`);
const clsRet = (v) => (v === null || v === undefined || Number.isNaN(Number(v)) ? "muted" : Number(v) > 0 ? "up" : Number(v) < 0 ? "down" : "muted");
const escHtml = (s) => String(s ?? "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");

function showToast(msg, ms = 3200) {
  const el = document.getElementById("toast");
  el.textContent = msg;
  el.classList.remove("hidden");
  clearTimeout(el._t);
  el._t = setTimeout(() => el.classList.add("hidden"), ms);
}

async function apiGet(url) {
  const res = await fetch(url);
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
  return data;
}

async function apiPost(url, body) {
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
  return data;
}

function codeLink(code, anchorDate = "") {
  return `<span class="code-link" onclick="openStockModal('${escHtml(code)}','${escHtml(anchorDate)}')">${escHtml(code)}</span>`;
}

// =========================================================================
// EXTERNAL HUMAN LABELS (NO INTERNAL JARGON)
// =========================================================================
const LABEL_ENV = {
  OFFENSIVE_HIGH: "偏强",
  ROTATION_NORMAL: "震荡",
  CAUTIOUS_LIGHT: "偏弱",
  DEFENSIVE_CASH: "弱势防守",
  OFFENSIVE: "偏强",
  ROTATION: "震荡",
  DEFENSIVE: "弱势",
};

const LABEL_STATUS = {
  HOLD_STRONG: "持有",
  WARN_WEAK: "关注",
  SUGGEST_SWITCH: "建议换仓",
  HARD_EXIT: "建议卖出",
  BOUGHT: "已买入",
  UNSELECTED: "未买入",
  GUARD_REJECTED_HIGH: "高开放弃",
  GUARD_REJECTED_LOW: "低开放弃",
  BELOW_FLOOR: "未达线",
  WATCHING: "观察中",
  PROMOTED_TO_READY: "进入待买",
  BROKEN: "走弱移出",
  RUNAWAY: "涨高移出",
  EXPIRED: "到期移出",
  EVICTED: "淘汰",
  DONE: "已完成",
  RUNNING: "运行中",
  FAILED: "失败",
  READY_BUY: "待买池",
  WATCH: "观察池",
};

const LABEL_EXIT = {
  SCORE_ROT: "换仓卖出",
  SCORE_FLOOR_EXIT: "评分转弱卖出",
  HARD_STOP_INTRADAY: "触及止损",
  HARD_STOP_EOD: "收盘止损",
  TRAILING_PROFIT_EXIT: "止盈卖出",
  BREAKEVEN_STOP: "保本卖出",
  TIME_STOP_WEAK: "走弱卖出",
  EARLY_FALSIFY: "转弱卖出",
  MANUAL_SELL: "手动卖出",
  OPEN: "持仓中",
};

const LABEL_BOARD = {
  MAIN: "主板",
  CHINEXT: "创业板",
  STAR: "科创板",
  BSE: "北交所",
};

const humanExit = (code) => {
  const s = String(code || "");
  return escHtml(LABEL_EXIT[s] || LABEL_STATUS[s] || s || "-");
};

function originBadge(origin) {
  const isManual = String(origin || "").toUpperCase() === "MANUAL";
  return isManual
    ? `<span class="origin-badge origin-manual">手动</span>`
    : `<span class="origin-badge origin-sys">系统</span>`;
}

function statusBadge(st, customLabel = "") {
  const s = String(st || "").toUpperCase();
  let cls = "badge-neutral";
  if (["HARD_EXIT", "FAILED", "GUARD_REJECTED_HIGH", "GUARD_REJECTED_LOW", "BROKEN", "DEFENSIVE_CASH", "DEFENSIVE"].includes(s)) {
    cls = "badge-danger";
  } else if (["SUGGEST_SWITCH", "WARN_WEAK", "ROTATION", "ROTATION_NORMAL", "CAUTIOUS_LIGHT", "RUNNING", "BELOW_FLOOR"].includes(s)) {
    cls = "badge-warn";
  } else if (["HOLD_STRONG", "DONE", "BOUGHT", "PROMOTED_TO_READY", "RUNAWAY"].includes(s)) {
    cls = "badge-ok";
  } else if (["PRIMARY", "OFFENSIVE", "OFFENSIVE_HIGH"].includes(s)) {
    cls = "badge-primary";
  }
  const txt = customLabel || LABEL_STATUS[s] || LABEL_ENV[s] || s || "-";
  return `<span class="badge ${cls}">${escHtml(txt)}</span>`;
}

function renderRiskAdviceBlock(risks, advice, score) {
  const rList = (risks || []).filter(Boolean);
  if (!rList.length && !advice) return "";
  const isHigh = (score !== null && score !== undefined && Number(score) < 56) || rList.length >= 2;
  return `
    <div class="risk-block ${isHigh ? "risk-high" : ""}">
      ${rList.length ? `<div class="risk-tags">${rList.map((r) => `<span class="risk-tag">⚠ ${escHtml(r)}</span>`).join("")}</div>` : ""}
      ${advice ? `<div class="risk-advice">建议：${escHtml(advice)}</div>` : ""}
    </div>`;
}

// =========================================================================
// THEME (DARK / LIGHT)
// =========================================================================
function initTheme() {
  applyTheme(localStorage.getItem("stock_sd_theme") || "dark");
}

function applyTheme(theme) {
  document.documentElement.setAttribute("data-theme", theme === "light" ? "light" : "dark");
  localStorage.setItem("stock_sd_theme", theme);
  const btn = document.getElementById("themeToggleBtn");
  if (btn) btn.textContent = theme === "light" ? "☾" : "☀";
  if (STATE.equityData && STATE.equityData.length) drawEquityCurve(STATE.equityData, -1);
  if (STATE.klineState) drawKlineChart(STATE.klineState.candles, STATE.klineState.poolRecs, STATE.klineState.trades, -1);
}

function toggleTheme() {
  const cur = document.documentElement.getAttribute("data-theme") || "dark";
  applyTheme(cur === "light" ? "dark" : "light");
}

// =========================================================================
// COMPACT 4-CELL SYSTEM STATUS BAR
// =========================================================================
function renderSystemStatus(d) {
  const box = document.getElementById("systemStatusBox");
  if (!box) return;
  const sys = d.system_status || {};
  const bars = sys.bars || {};
  const fin = sys.financials || {};
  const strat = sys.strategy || {};
  const sp = d.slot_plan || {};
  const mg = d.macro_summary || {};

  const envCn = LABEL_ENV[mg.env_label] || "震荡";
  const expPct = mg.target_exposure_pct != null ? `${Math.round(mg.target_exposure_pct * 100)}%` : "-";
  const navRet = sp.nav_return_pct || 0;

  box.innerHTML = `
    <div class="status-grid">
      <div class="status-cell">
        <div class="status-cell-k"><span>行情数据</span><span>${bars.trading_days || 0} 交易日</span></div>
        <div class="status-cell-v">${escHtml(bars.start_date || "-")} ~ ${escHtml(bars.end_date || "-")}</div>
        <div class="status-cell-s">同步：${escHtml(sys.last_sync_at || "-")} · 财报 ${escHtml(fin.quarter_label || "-")}</div>
      </div>
      <div class="status-cell">
        <div class="status-cell-k"><span>选股与策略状态</span></div>
        <div class="status-cell-v">选股池更新：${escHtml(d.as_of_date || "-")}</div>
        <div class="status-cell-s">刷新 ${escHtml(sys.state_refreshed_at || "-")} · 策略定案 ${escHtml(strat.locked_at || "2026-12-15")}</div>
      </div>
      <div class="status-cell">
        <div class="status-cell-k">
          <span>资金基准与净值</span>
          <button class="btn btn-ghost btn-xs" style="padding:1px 7px;font-size:11px" onclick="openProfileModal()">改基准</button>
        </div>
        <div class="status-cell-v">净值 ${fmtMoney(sp.strategy_nav)} <span class="${clsRet(navRet)}" style="font-size:12px">(${fmtPct(navRet)})</span></div>
        <div class="status-cell-s">基准 ${fmtMoney(sp.base_capital)} · 20%参考 ${fmtMoney(sp.suggested_slot_budget)}</div>
      </div>
      <div class="status-cell">
        <div class="status-cell-k"><span>市场建议仓位</span>${statusBadge(mg.env_label, envCn)}</div>
        <div class="status-cell-v">建议 ${sp.target_slots}/${sp.max_slots} 仓（${expPct}）</div>
        <div class="status-cell-s">当前持仓 ${sp.current_holdings} 只 · 实际投入 ${fmtMoney(sp.invested_cost)}</div>
      </div>
    </div>`;
}

// =========================================================================
// TAB 1: TODAY OPERATIONS
// =========================================================================
async function loadToday() {
  const d = await apiGet("/api/today");
  STATE.today = d;

  const wm = d.watermarks || {};
  const fr = d.freshness || {};
  const sp = d.slot_plan || {};

  renderSystemStatus(d);

  // Topbar status line
  document.getElementById("watermarkText").textContent =
    `行情至 ${wm.latest_bar_date || "-"} · 选股截日 ${d.as_of_date || "-"}`;

  const defDate = wm.latest_factor_date || d.as_of_date || "";
  const opD = document.getElementById("opDailyDate");
  if (opD && !opD.value && defDate) opD.value = defDate;

  // Tab pills
  const sells = d.sell_actions || [];
  const buys = d.buy_candidates || [];
  const holds = d.hold_items || [];
  const nSell = sells.length;
  const nBuyable = sp.eligible_buy_count || 0;
  const pillToday = document.getElementById("pillToday");
  if (nSell > 0 || nBuyable > 0) {
    const parts = [];
    if (nSell > 0) parts.push(`${nSell}卖`);
    if (nBuyable > 0) parts.push(`${nBuyable}可买`);
    pillToday.textContent = parts.join(" · ");
    pillToday.className = `tab-pill ${nSell > 0 ? "pill-alert" : "pill-ok"}`;
  } else {
    pillToday.textContent = "观察";
    pillToday.className = "tab-pill";
  }
  document.getElementById("pillHoldings").textContent = `${sp.current_holdings || 0}`;
  document.getElementById("pillPools").textContent = `${buys.length}`;

  // Freshness Alert Bar (only when behind)
  const alertEl = document.getElementById("freshnessAlert");
  if (fr.state === "NEED_SCAN") {
    const canFast = fr.latest_factor_date && (!fr.state_as_of_date || fr.latest_factor_date > fr.state_as_of_date);
    alertEl.classList.remove("hidden");
    alertEl.innerHTML = `
      <div>${escHtml(fr.text)}</div>
      <div class="alert-bar-actions">
        ${canFast ? `<button class="btn btn-primary btn-xs" onclick="runBgJob('mvp_daily', {date:'${escHtml(fr.latest_factor_date)}', dry_run:false})">刷新选股</button>` : ""}
        <button class="btn btn-ghost btn-xs" onclick="runBgJob('daily_refresh', {})">同步并刷新</button>
      </div>`;
  } else if (fr.state === "EMPTY") {
    alertEl.classList.remove("hidden");
    alertEl.innerHTML = `
      <div>尚未生成选股数据</div>
      <div class="alert-bar-actions"><button class="btn btn-primary btn-xs" onclick="runBgJob('daily_refresh', {})">更新数据</button></div>`;
  } else {
    alertEl.classList.add("hidden");
  }

  // Concise one-line toolbar summary
  const summaryEl = document.getElementById("todaySummaryLine");
  if (nSell > 0) {
    summaryEl.innerHTML = `待卖出 <b class="up">${nSell} 只</b> · 建议可用 <b>${sp.available_buy_slots} 槽</b> · 单笔20%参考 <b>${fmtMoney(sp.suggested_slot_budget)}</b>`;
  } else if (nBuyable > 0 && sp.available_buy_slots > 0) {
    summaryEl.innerHTML = `今日可买 <b>${nBuyable} 只</b> · 建议可用 <b>${sp.available_buy_slots} 槽</b> · 单笔20%参考 <b>${fmtMoney(sp.suggested_slot_budget)}</b>`;
  } else {
    summaryEl.innerHTML = `单笔20%参考 <b>${fmtMoney(sp.suggested_slot_budget)}</b> · 实际投入 <b>${fmtMoney(sp.invested_cost)}</b>（按实际手数灵活记录）`;
  }

  // SELL SECTION
  const sellBlock = document.getElementById("sellSectionBlock");
  const sellBox = document.getElementById("todaySellBox");
  if (!sells.length) {
    sellBlock.style.marginBottom = "16px";
    document.getElementById("sellSectionHint").textContent = "";
    sellBox.innerHTML = `<div class="calm-banner" style="padding:10px 14px">当前无待卖出持仓</div>`;
  } else {
    sellBlock.style.marginBottom = "24px";
    document.getElementById("sellSectionHint").textContent = `${sells.length} 只`;
    sellBox.innerHTML = `<div class="action-cards-grid">${sells.map((s) => {
      const isHard = s.action_status === "HARD_EXIT";
      const sellReason = isHard ? "SCORE_FLOOR_EXIT" : "SCORE_ROT";
      return `
        <div class="action-card ${isHard ? "card-urgent" : "card-switch"}">
          <div class="ac-head">
            <div>
              <div class="ac-stock">
                ${statusBadge(s.action_status)}
                ${originBadge(s.origin)}
                <span class="ac-name" onclick="openStockModal('${escHtml(s.code)}','${escHtml(s.entry_date)}')">${escHtml(s.code_name)}</span>
                <span class="code-link" onclick="openStockModal('${escHtml(s.code)}','${escHtml(s.entry_date)}')">${escHtml(s.code)}</span>
              </div>
              <div class="ac-meta">
                <span>${escHtml(s.industry_name || "-")}</span>
                <span class="timeline-pill">入持仓 ${escHtml(s.holding_added_at || s.entry_date)}</span>
                <span class="timeline-pill">已持 ${s.hold_days} 天</span>
              </div>
            </div>
            <div class="ac-score-box score-clickable" title="点击查看打分拆解" onclick="openStockModal('${escHtml(s.code)}','${escHtml(s.entry_date)}')">
              <div class="ac-score-num ${clsRet(s.cur_ret)}">${fmtPct(s.cur_ret)}</div>
              <div class="ac-score-lbl">评分 ${s.objective_score != null ? fmtNum(s.objective_score, 1) : "-"} ▸</div>
            </div>
          </div>

          <div class="exec-box">
            <div>
              <div class="exec-kv-lbl">最新价 / 成本价</div>
              <div class="exec-kv-val">${s.latest_close_raw != null ? `¥${fmtNum(s.latest_close_raw)}` : "-"} <span class="muted" style="font-size:12px">/ ¥${fmtNum(s.entry_price_raw)}</span></div>
            </div>
            <div>
              <div class="exec-kv-lbl">投入 / 市值</div>
              <div class="exec-kv-val">${fmtMoney(s.cost_basis)} <span class="muted" style="font-size:12px">(${s.real_shares || "-"}股)</span></div>
            </div>
          </div>

          ${renderRiskAdviceBlock(s.risk_warnings, s.advice, s.objective_score)}

          <div class="ac-foot">
            <button class="btn btn-ghost btn-sm" onclick="openStockModal('${escHtml(s.code)}','${escHtml(s.entry_date)}')">K线</button>
            <div style="display:flex;gap:6px">
              <button class="btn btn-ghost btn-sm" onclick="openEditHoldingModal('${escHtml(s.code)}')">修改</button>
              <button class="btn btn-danger btn-sm" onclick="openTradeModal({action:'SELL', code:'${escHtml(s.code)}', name:'${escHtml(s.code_name)}', price:${s.latest_close_raw || s.entry_price_raw || 0}, reason:'${sellReason}'})">记卖出</button>
            </div>
          </div>
        </div>`;
    }).join("")}</div>`;
  }

  // BUY SECTION
  renderTodayBuyCards();

  // CURRENT HOLDINGS SECTION
  const holdBox = document.getElementById("todayHoldBox");
  document.getElementById("holdSectionHint").textContent = holds.length ? `${holds.length} 只` : "空仓";
  if (!holds.length) {
    holdBox.innerHTML = `<div class="calm-banner" style="padding:10px 14px">当前无持仓</div>`;
  } else {
    holdBox.innerHTML = `<div class="action-cards-grid">${holds.map((h) => {
      const sc = h.objective_score;
      const isWarn = h.action_status === "WARN_WEAK" || (sc != null && sc < 56);
      return `
        <div class="action-card ${isWarn ? "card-warn" : "card-safe"}">
          <div class="ac-head">
            <div>
              <div class="ac-stock">
                ${statusBadge(h.action_status)}
                ${originBadge(h.origin)}
                <span class="ac-name" onclick="openStockModal('${escHtml(h.code)}','${escHtml(h.entry_date)}')">${escHtml(h.code_name)}</span>
                <span class="code-link" onclick="openStockModal('${escHtml(h.code)}','${escHtml(h.entry_date)}')">${escHtml(h.code)}</span>
              </div>
              <div class="ac-meta">
                <span>${escHtml(h.industry_name || "-")}</span>
                <span class="timeline-pill">入持仓 ${escHtml(h.holding_added_at || h.entry_date)}</span>
                <span class="timeline-pill">已持 ${h.hold_days} 天${h.add_count > 1 ? ` · 加仓${h.add_count}次` : ""}</span>
              </div>
            </div>
            <div class="ac-score-box score-clickable" title="点击查看打分拆解" onclick="openStockModal('${escHtml(h.code)}','${escHtml(h.entry_date)}')">
              <div class="ac-score-num ${clsRet(h.cur_ret)}">${fmtPct(h.cur_ret)}</div>
              <div class="ac-score-lbl">评分 ${sc != null ? fmtNum(sc, 1) : "-"} ▸</div>
            </div>
          </div>

          <div class="exec-box">
            <div>
              <div class="exec-kv-lbl">最新价 / 成本价</div>
              <div class="exec-kv-val">${h.latest_close_raw != null ? `¥${fmtNum(h.latest_close_raw)}` : "-"} <span class="muted" style="font-size:12px">/ ¥${fmtNum(h.entry_price_raw)}</span></div>
              <div class="exec-kv-sub">实际投入 ${fmtMoney(h.cost_basis)} · 约 ${h.real_shares || "-"} 股</div>
            </div>
            <div>
              <div class="exec-kv-lbl">参考止损价</div>
              <div class="exec-kv-val">${h.stop_price_raw != null ? `¥${fmtNum(h.stop_price_raw)}` : "-"}</div>
              <div class="exec-kv-sub">浮动盈亏 <span class="${clsRet(h.est_pnl)}">${h.est_pnl != null ? (h.est_pnl >= 0 ? "+" : "") + Math.round(h.est_pnl) + "元" : "-"}</span></div>
            </div>
          </div>

          ${(h.risk_warnings && h.risk_warnings.length) ? renderRiskAdviceBlock(h.risk_warnings, h.advice, sc) : ""}

          <div class="ac-foot">
            <button class="btn btn-ghost btn-xs" onclick="openStockModal('${escHtml(h.code)}','${escHtml(h.entry_date)}')">K线</button>
            <div style="display:flex;gap:6px">
              <button class="btn btn-ghost btn-xs" onclick="openEditHoldingModal('${escHtml(h.code)}')">修改</button>
              <button class="btn btn-ghost btn-xs" onclick="openTradeModal({action:'BUY', code:'${escHtml(h.code)}', name:'${escHtml(h.code_name)}', price:${h.latest_close_raw || h.entry_price_raw || 0}})">加仓</button>
              <button class="btn btn-ghost btn-xs" onclick="openTradeModal({action:'SELL', code:'${escHtml(h.code)}', name:'${escHtml(h.code_name)}', price:${h.latest_close_raw || h.entry_price_raw || 0}, reason:'MANUAL_SELL'})">记卖出</button>
            </div>
          </div>
        </div>`;
    }).join("")}</div>`;
  }

  // WATCH PREVIEW
  const wPrev = d.watch_preview || [];
  const wBox = document.getElementById("todayWatchPreviewBox");
  if (!wPrev.length) {
    wBox.innerHTML = `<div class="empty" style="padding:10px">暂无观察标的</div>`;
  } else {
    wBox.innerHTML = `<div class="watch-chips-grid">${wPrev.map((w) => `
      <div class="watch-chip-card" onclick="openStockModal('${escHtml(w.code)}','${escHtml(w.first_seen_date)}')">
        <div style="display:flex;justify-content:space-between;align-items:baseline;gap:6px">
          <b style="color:var(--text-strong)">${escHtml(w.code_name)}</b>
          <b style="font-variant-numeric:tabular-nums">${fmtNum(w.score, 1)} 分</b>
        </div>
        <div class="muted" style="font-size:11.5px;margin-top:3px;display:flex;justify-content:space-between">
          <span>${escHtml(w.industry_name || "-")}</span>
          <span>${w.latest_close_raw != null ? `¥${fmtNum(w.latest_close_raw)}` : ""}</span>
        </div>
        <div class="muted" style="font-size:11px;margin-top:3px">入观察池 ${escHtml(w.first_seen_recent_date || w.first_seen_date || "-")} · 第${w.recent_days_in_pool || w.days_watched}天</div>
      </div>`).join("")}</div>`;
  }

  updateGlobalJobBanner(d.jobs || []);
}

function renderTodayBuyCards() {
  const d = STATE.today;
  if (!d) return;
  const sp = d.slot_plan || {};
  const onlyEligible = document.getElementById("onlyEligibleBuyChk")?.checked;
  const allBuys = d.buy_candidates || [];
  const shown = onlyEligible ? allBuys.filter((b) => b.can_buy_now) : allBuys;

  document.getElementById("buySectionHint").textContent =
    `共 ${allBuys.length} 只（含手动） · 单笔建议 ${fmtMoney(sp.suggested_slot_budget)}`;

  const buyBox = document.getElementById("todayBuyBox");
  if (!shown.length) {
    buyBox.innerHTML = `<div class="calm-banner" style="padding:10px 14px">暂无${onlyEligible ? "达到可买条件的" : ""}待买标的</div>`;
    return;
  }

  buyBox.innerHTML = `<div class="action-cards-grid">${shown.map((b, idx) => {
    const canBuy = !!b.can_buy_now;
    const isManual = b.origin === "MANUAL";
    const rangeTxt = (b.open_guard_low_raw != null && b.open_guard_high_raw != null)
      ? `¥${fmtNum(b.open_guard_low_raw)} ~ ¥${fmtNum(b.open_guard_high_raw)}`
      : "-";
    const lotsCount = b.est_shares_lot ? Math.round(b.est_shares_lot / 100) : null;
    const lotsTxt = b.est_shares_lot
      ? `${lotsCount} 手 (${b.est_shares_lot.toLocaleString()}股)`
      : "按实际手数";
    const lotAmtTxt = b.est_lot_amount ? `约 ${fmtMoney(b.est_lot_amount)}` : fmtMoney(b.suggested_budget);

    const statusTag = canBuy
      ? `<span class="badge badge-primary">可买</span>`
      : b.industry_conflict
        ? `<span class="badge badge-danger">同行业</span>`
        : Number(b.score || 0) < 56
          ? `<span class="badge badge-danger">偏弱</span>`
          : `<span class="badge badge-neutral">观察</span>`;

    return `
      <div class="action-card ${canBuy ? "card-buyable" : (isManual ? "card-warn" : "card-blocked")}">
        <div class="ac-head">
          <div>
            <div class="ac-stock">
              <span class="ac-rank">#${idx + 1}</span>
              <span class="ac-name" onclick="openStockModal('${escHtml(b.code)}','${escHtml(b.trigger_date)}')">${escHtml(b.code_name)}</span>
              <span class="code-link" onclick="openStockModal('${escHtml(b.code)}','${escHtml(b.trigger_date)}')">${escHtml(b.code)}</span>
              ${originBadge(b.origin)}
              ${statusTag}
            </div>
            <div class="ac-meta">
              <span>${escHtml(b.industry_name || "-")}</span>
              <span>·</span>
              <span>昨收 ${b.latest_close_raw != null ? `¥${fmtNum(b.latest_close_raw)}` : "-"} <span class="${clsRet(b.latest_pct_chg)}">${fmtPctRaw(b.latest_pct_chg)}</span></span>
            </div>
            <div class="ac-meta" style="margin-top:4px">
              <span class="timeline-pill">入待买池 ${escHtml(b.pool_entered_date || b.trigger_date || "-")}</span>
              <span class="timeline-pill">${escHtml(b.pool_source_label || "")}</span>
            </div>
          </div>
          <div class="ac-score-box score-clickable" title="点击查看打分拆解" onclick="openStockModal('${escHtml(b.code)}','${escHtml(b.trigger_date)}')">
            <div class="ac-score-num">${fmtNum(b.score, 1)}</div>
            <div class="ac-score-lbl">客观评分 ▸</div>
          </div>
        </div>

        <div class="exec-box">
          <div>
            <div class="exec-kv-lbl">参考开盘区间</div>
            <div class="exec-kv-val">${rangeTxt}</div>
          </div>
          <div>
            <div class="exec-kv-lbl">20% 仓位参考</div>
            <div class="exec-kv-val">${lotsTxt} <span class="muted" style="font-size:12px">${lotAmtTxt}</span></div>
          </div>
        </div>

        ${(b.risk_warnings && b.risk_warnings.length) ? renderRiskAdviceBlock(b.risk_warnings, b.advice, b.score) : ""}

        <div class="ac-foot">
          <div style="display:flex;gap:6px">
            <button class="btn btn-ghost btn-sm" onclick="openStockModal('${escHtml(b.code)}','${escHtml(b.trigger_date)}')">K线</button>
            ${isManual ? `<button class="btn btn-ghost btn-sm" onclick="removeManualReady('${escHtml(b.code)}')">移出</button>` : ""}
          </div>
          <button class="btn ${canBuy ? "btn-primary" : "btn-ghost"} btn-sm" onclick="openTradeModal({action:'BUY', code:'${escHtml(b.code)}', name:'${escHtml(b.code_name)}', price:${b.latest_close_raw || b.trigger_low_raw || 0}, origin:'${escHtml(b.origin)}'})">记买入</button>
        </div>
      </div>`;
  }).join("")}</div>`;
}

async function removeManualReady(code) {
  try {
    const res = await apiPost("/api/ready/manual", { action: "REMOVE", code });
    showToast(res.message || "已移出");
    await Promise.all([loadToday(), loadPools()]);
  } catch (err) {
    showToast(`操作失败：${err.message}`);
  }
}

function exportPoolsExcel(scope = "all") {
  const url = `/api/export/pools.xlsx?scope=${encodeURIComponent(scope)}`;
  const a = document.createElement("a");
  a.href = url;
  a.download = "";
  document.body.appendChild(a);
  a.click();
  a.remove();
  const label = scope === "ready" ? "待买池" : scope === "watch" ? "观察池" : "待买+观察池";
  showToast(`正在导出 ${label} Excel...`);
}

async function copyMorningPlan() {
  const txt = STATE.today && STATE.today.clipboard_plan_text;
  if (!txt) { showToast("暂无可复制清单"); return; }
  try {
    await navigator.clipboard.writeText(txt);
    showToast("已复制执行清单");
  } catch {
    const ta = document.createElement("textarea");
    ta.value = txt;
    document.body.appendChild(ta);
    ta.select();
    document.execCommand("copy");
    ta.remove();
    showToast("已复制执行清单");
  }
}

// =========================================================================
// TAB 2: 1. 持仓池
// =========================================================================
async function loadHoldings() {
  const d = await apiGet("/api/holdings?limit=200");
  STATE.holdings = d;
  const ns = d.nav_sizing || {};
  document.getElementById("pillHoldings").textContent = `${d.holdings.length}`;

  document.getElementById("holdingsSummaryKpis").innerHTML = `
    <div class="kpi-card">
      <div class="kpi-label">基准净值（基准 ${fmtMoney(ns.base_capital || 100000)}）</div>
      <div class="kpi-value">${fmtMoney(ns.strategy_nav || d.nav)}</div>
      <div class="kpi-sub">累计盈亏 <span class="${clsRet(ns.nav_return_pct)}">${fmtPct(ns.nav_return_pct)}</span> · 单笔建议 ${fmtMoney(ns.recommended_slot_budget || 20000)}</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">当前实际持仓投入</div>
      <div class="kpi-value">${fmtMoney(ns.invested_cost || 0)}</div>
      <div class="kpi-sub">当前估算市值 ${fmtMoney(ns.invested_mv || 0)}</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">持仓数量</div>
      <div class="kpi-value">${d.holdings.length} <span class="muted" style="font-size:14px">只</span></div>
      <div class="kpi-sub">更新于 ${escHtml(d.state_refreshed_at || d.as_of_date || "-")}</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">已平仓交割</div>
      <div class="kpi-value">${(d.closed_trades || []).length} <span class="muted" style="font-size:14px">笔</span></div>
      <div class="kpi-sub">已实现盈亏 <span class="${clsRet(ns.realized_pnl)}">${ns.realized_pnl != null ? (ns.realized_pnl >= 0 ? "+" : "") + Math.round(ns.realized_pnl) + "元" : "-"}</span></div>
    </div>`;

  const hBox = document.getElementById("holdingsActiveBox");
  if (!d.holdings.length) {
    hBox.innerHTML = `<div class="empty">当前空仓</div>`;
  } else {
    hBox.innerHTML = `
      <table>
        <thead>
          <tr>
            <th>标的</th><th>来源</th><th>行业</th><th>加入持仓池</th>
            <th class="num">最新价 / 成本</th><th class="num">投入 / 股数</th>
            <th class="num">浮盈</th><th class="num">止损参考</th>
            <th class="num">评分</th><th>状态与建议</th><th>操作</th>
          </tr>
        </thead>
        <tbody>
          ${d.holdings.map((h) => {
            const rv = h.review || {};
            const st = rv.status || (h.pending_exit ? "HARD_EXIT" : (h.objective_score != null && h.objective_score < 56 ? "WARN_WEAK" : "HOLD_STRONG"));
            const riskTxt = (h.risk_warnings && h.risk_warnings.length) ? `⚠ ${h.risk_warnings[0]}` : (h.advice || "");
            return `
            <tr>
              <td><div><b>${escHtml(h.code_name)}</b></div><div style="font-size:11.5px">${codeLink(h.code, h.entry_date)}</div></td>
              <td>${originBadge(h.origin)}</td>
              <td class="muted">${escHtml(h.industry_name || "-")}</td>
              <td><div>${escHtml(h.holding_added_at || h.entry_date)}</div><div class="muted" style="font-size:11.5px">已持 ${h.hold_days} 天${h.add_count > 1 ? ` · 加仓${h.add_count}次` : ""}</div></td>
              <td class="num"><div>${h.latest_close_raw != null ? `<b>¥${fmtNum(h.latest_close_raw)}</b>` : "-"}</div><div class="muted" style="font-size:11.5px">本 ¥${fmtNum(h.entry_price_raw)}</div></td>
              <td class="num"><div>${fmtMoney(h.cost_basis)}</div><div class="muted" style="font-size:11.5px">${h.real_shares || "-"}股</div></td>
              <td class="num ${clsRet(h.cur_ret)}">${fmtPct(h.cur_ret)}</td>
              <td class="num">${h.stop_price_raw != null ? `¥${fmtNum(h.stop_price_raw)}` : "-"}</td>
              <td class="num"><span class="score-clickable" title="点击查看打分拆解" onclick="openStockModal('${escHtml(h.code)}','${escHtml(h.entry_date)}')"><b>${h.objective_score != null ? fmtNum(h.objective_score, 1) : "-"}</b></span></td>
              <td style="white-space:normal;min-width:175px">${statusBadge(st)} <span class="muted" style="font-size:12px">${escHtml(riskTxt)}</span></td>
              <td>
                <div style="display:flex;gap:4px">
                  <button class="btn btn-ghost btn-xs" onclick="openEditHoldingModal('${escHtml(h.code)}')">修改</button>
                  <button class="btn btn-ghost btn-xs" onclick="openTradeModal({action:'BUY', code:'${escHtml(h.code)}', name:'${escHtml(h.code_name)}', price:${h.latest_close_raw || h.entry_price_raw || 0}})">加仓</button>
                  <button class="btn btn-ghost btn-xs" onclick="openTradeModal({action:'SELL', code:'${escHtml(h.code)}', name:'${escHtml(h.code_name)}', price:${h.latest_close_raw || h.entry_price_raw || 0}})">卖出</button>
                </div>
              </td>
            </tr>`;
          }).join("")}
        </tbody>
      </table>`;
  }
  renderTradesTable();
}

function renderTradesTable() {
  const box = document.getElementById("holdingsTradesBox");
  const q = (document.getElementById("tradesFilterInput")?.value || "").trim().toLowerCase();
  const rows = ((STATE.holdings && STATE.holdings.closed_trades) || []).filter((r) => {
    if (!q) return true;
    const exitCn = LABEL_EXIT[r.exit_reason] || "";
    return `${r.code} ${r.code_name} ${r.exit_reason} ${exitCn}`.toLowerCase().includes(q);
  });
  if (!rows.length) {
    box.innerHTML = `<div class="empty">暂无平仓记录</div>`;
    return;
  }
  box.innerHTML = `
    <table>
      <thead><tr><th>买入日</th><th>卖出日</th><th>来源</th><th>标的</th><th class="num">持有(日)</th><th class="num">净收益</th><th class="num">盈亏(元)</th><th>原因</th></tr></thead>
      <tbody>
        ${rows.map((r) => `
          <tr>
            <td>${escHtml(r.entry_date)}</td>
            <td>${escHtml(r.exit_date)}</td>
            <td>${originBadge(r.hypothesis_id === "MANUAL" ? "MANUAL" : "SYSTEM")}</td>
            <td><b>${escHtml(r.code_name)}</b> <span style="font-size:11.5px">${codeLink(r.code, r.entry_date)}</span></td>
            <td class="num">${r.hold_days}</td>
            <td class="num ${clsRet(r.net_ret)}">${fmtPct(r.net_ret)}</td>
            <td class="num ${clsRet(r.pnl)}">${Number(r.pnl).toFixed(0)}</td>
            <td>${humanExit(r.exit_reason)}</td>
          </tr>`).join("")}
      </tbody>
    </table>`;
}

// =========================================================================
// TAB 3: 2. 选股池
// =========================================================================
function openPoolsSubtab(subId) {
  switchMainTab("pools");
  const panel = document.getElementById("tab-pools");
  panel.querySelectorAll(".subtab").forEach((b) => b.classList.toggle("active", b.dataset.sub === subId));
  panel.querySelectorAll(".subpanel").forEach((p) => p.classList.toggle("active", p.id === subId));
}

function renderPoolReviewSummary(rev) {
  const entries = Object.entries((rev && rev.by_action) || {}).sort((a, b) => b[1].count - a[1].count);
  if (!entries.length) return `<div class="empty">暂无历史统计</div>`;
  return `
    <table>
      <thead><tr><th>状态</th><th class="num">笔数</th><th class="num">10日均收益</th><th class="num">20日均收益</th><th class="num">20日最大涨</th><th class="num">模拟胜率</th></tr></thead>
      <tbody>
        ${entries.map(([act, v]) => `
          <tr>
            <td>${statusBadge(act)}</td>
            <td class="num">${v.count}</td>
            <td class="num ${clsRet(v.mean_ret_10d)}">${fmtPct(v.mean_ret_10d)}</td>
            <td class="num ${clsRet(v.mean_ret_20d)}">${fmtPct(v.mean_ret_20d)}</td>
            <td class="num up">${fmtPct(v.mean_max_gain_20d)}</td>
            <td class="num">${v.sim_law_win_rate != null ? (v.sim_law_win_rate * 100).toFixed(1) + "%" : "-"}</td>
          </tr>`).join("")}
      </tbody>
    </table>`;
}

function renderPoolHistoryRows(recs, actionFilter) {
  const filtered = actionFilter === "ALL" ? recs : recs.filter((r) => r.action_taken === actionFilter);
  if (!filtered.length) return `<div class="empty">无记录</div>`;
  return `
    <table>
      <thead><tr><th>入池日</th><th>标的</th><th>行业</th><th>结果</th><th class="num">5日</th><th class="num">10日</th><th class="num">20日</th><th class="num">20日最高</th></tr></thead>
      <tbody>
        ${filtered.map((r) => `
          <tr>
            <td>${escHtml(r.enter_date)}</td>
            <td><b>${escHtml(r.code_name)}</b> <span style="font-size:11.5px">${codeLink(r.code, r.enter_date)}</span></td>
            <td class="muted">${escHtml(r.industry_name || "-")}</td>
            <td>${statusBadge(r.action_taken)}</td>
            <td class="num ${clsRet(r.ret_5d)}">${fmtPct(r.ret_5d)}</td>
            <td class="num ${clsRet(r.ret_10d)}">${fmtPct(r.ret_10d)}</td>
            <td class="num ${clsRet(r.ret_20d)}">${fmtPct(r.ret_20d)}</td>
            <td class="num up">${fmtPct(r.max_gain_20d)}</td>
          </tr>`).join("")}
      </tbody>
    </table>`;
}

async function loadPools() {
  const [readyData, watchData] = await Promise.all([
    apiGet("/api/ready?limit=200"),
    apiGet("/api/watch?limit=200"),
  ]);
  STATE.ready = readyData;
  STATE.watch = watchData;

  document.getElementById("cntReadySub").textContent = String((readyData.active || []).length);
  document.getElementById("cntWatchSub").textContent = String((watchData.active || []).length);
  document.getElementById("pillPools").textContent = String((readyData.active || []).length);

  // Ready active table
  const aBox = document.getElementById("readyActiveBox");
  if (!(readyData.active || []).length) {
    aBox.innerHTML = `<div class="empty">当前待买池为空</div>`;
  } else {
    aBox.innerHTML = `
      <table>
        <thead>
          <tr>
            <th>#</th><th>来源</th><th>状态</th><th>标的</th><th>行业</th><th>入待买池</th>
            <th class="num">评分</th><th class="num">昨收</th><th>参考开盘区间</th><th>风险提示</th><th>操作</th>
          </tr>
        </thead>
        <tbody>
          ${readyData.active.map((it, i) => {
            const isManual = it.origin === "MANUAL";
            const tag = it.can_buy_now
              ? `<span class="badge badge-primary">可买</span>`
              : it.industry_conflict
                ? `<span class="badge badge-danger">同行业</span>`
                : Number(it.score || 0) < 56
                  ? `<span class="badge badge-danger">偏弱</span>`
                  : `<span class="badge badge-neutral">观察</span>`;
            const rng = (it.open_guard_low_raw != null && it.open_guard_high_raw != null)
              ? `¥${fmtNum(it.open_guard_low_raw)} ~ ¥${fmtNum(it.open_guard_high_raw)}`
              : "-";
            const riskSummary = (it.risk_warnings && it.risk_warnings.length) ? it.risk_warnings[0] : "-";
            return `
            <tr>
              <td>#${i + 1}</td>
              <td>${originBadge(it.origin)}</td>
              <td>${tag}</td>
              <td><div><b>${escHtml(it.code_name)}</b></div><div style="font-size:11.5px">${codeLink(it.code, it.trigger_date)}</div></td>
              <td class="muted">${escHtml(it.industry_name || "-")}</td>
              <td><div>${escHtml(it.pool_entered_date || it.trigger_date || "-")}</div><div class="muted" style="font-size:11.5px">${escHtml(it.pool_source_label || "")}</div></td>
              <td class="num"><span class="score-clickable" title="点击查看打分拆解" onclick="openStockModal('${escHtml(it.code)}','${escHtml(it.trigger_date)}')"><b>${fmtNum(it.score, 1)}</b></span></td>
              <td class="num">${it.latest_close_raw != null ? `¥${fmtNum(it.latest_close_raw)}` : "-"}</td>
              <td>${rng}</td>
              <td class="muted" style="white-space:normal;max-width:210px;font-size:12px">${escHtml(riskSummary)}</td>
              <td>
                <div style="display:flex;gap:4px">
                  <button class="btn ${it.can_buy_now ? "btn-primary" : "btn-ghost"} btn-xs" onclick="openTradeModal({action:'BUY', code:'${escHtml(it.code)}', name:'${escHtml(it.code_name)}', price:${it.latest_close_raw || it.trigger_low_raw || 0}, origin:'${escHtml(it.origin)}'})">买入</button>
                  ${isManual ? `<button class="btn btn-ghost btn-xs" onclick="removeManualReady('${escHtml(it.code)}')">移出</button>` : ""}
                </div>
              </td>
            </tr>`;
          }).join("")}
        </tbody>
      </table>`;
  }

  // Watch active table
  const wBox = document.getElementById("watchActiveBox");
  if (!(watchData.active || []).length) {
    wBox.innerHTML = `<div class="empty">当前观察池为空</div>`;
  } else {
    wBox.innerHTML = `
      <table>
        <thead><tr><th>标的</th><th>行业</th><th>首入观察池</th><th>最近确认</th><th class="num">在池天数</th><th class="num">评分</th><th class="num">昨收</th><th>操作</th></tr></thead>
        <tbody>
          ${watchData.active.map((w) => `
            <tr>
              <td><b>${escHtml(w.code_name)}</b> <span style="font-size:11.5px">${codeLink(w.code, w.first_seen_date)}</span></td>
              <td class="muted">${escHtml(w.industry_name || "-")}</td>
              <td>${escHtml(w.first_seen_recent_date || w.first_seen_date || "-")}</td>
              <td class="muted">${escHtml(w.last_seen_date || watchData.as_of_date || "-")}</td>
              <td class="num">${w.recent_days_in_pool || w.days_watched} 天</td>
              <td class="num"><span class="score-clickable" title="点击查看打分拆解" onclick="openStockModal('${escHtml(w.code)}','${escHtml(w.first_seen_date)}')"><b>${fmtNum(w.score, 1)}</b></span></td>
              <td class="num">${w.latest_close_raw != null ? `¥${fmtNum(w.latest_close_raw)}` : "-"}</td>
              <td><button class="btn btn-ghost btn-xs" onclick="addManualReadyDirect('${escHtml(w.code)}','${escHtml(w.code_name)}')">加待买</button></td>
            </tr>`).join("")}
        </tbody>
      </table>`;
  }

  document.getElementById("readySummaryBox").innerHTML = renderPoolReviewSummary(readyData.review_summary);
  document.getElementById("watchSummaryBox").innerHTML = renderPoolReviewSummary(watchData.review_summary);
  syncAuditActionOptions();
  renderAuditHistory();
}

function syncAuditActionOptions() {
  const poolType = document.getElementById("auditPoolTypeSelect").value;
  const sel = document.getElementById("auditActionFilter");
  const opts = poolType === "READY"
    ? [["ALL", "全部"], ["BOUGHT", "已买入"], ["UNSELECTED", "未买入"], ["GUARD_REJECTED_HIGH", "高开放弃"], ["GUARD_REJECTED_LOW", "低开放弃"]]
    : [["ALL", "全部"], ["PROMOTED_TO_READY", "进入待买"], ["RUNAWAY", "涨高移出"], ["BROKEN", "走弱移出"], ["EXPIRED", "到期移出"]];
  sel.innerHTML = opts.map(([v, t]) => `<option value="${v}">${t}</option>`).join("");
}

function renderAuditHistory() {
  const poolType = document.getElementById("auditPoolTypeSelect").value;
  const act = document.getElementById("auditActionFilter").value;
  const recs = poolType === "READY"
    ? ((STATE.ready && STATE.ready.history) || [])
    : ((STATE.watch && STATE.watch.history) || []);
  document.getElementById("auditHistoryBox").innerHTML = renderPoolHistoryRows(recs, act);
}

// =========================================================================
// TAB 4: 3. 绩效与工具
// =========================================================================
async function loadOverview() {
  const d = await apiGet("/api/overview");
  STATE.overview = d;
  STATE.equityData = d.equity_curve || [];

  const wf = d.walkforward_metrics || {};
  const ts = wf.trade_stats || {};

  document.getElementById("overviewKpis").innerHTML = `
    <div class="kpi-card">
      <div class="kpi-label">历史累计收益（${escHtml(wf.window || "-")}）</div>
      <div class="kpi-value ${clsRet(wf.total_return)}">${fmtPct(wf.total_return)}</div>
      <div class="kpi-sub">年化 ${fmtPct(wf.cagr)} · 沪深300 ${fmtPct(wf.benchmark_hs300_return)}</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">最大回撤</div>
      <div class="kpi-value down">${fmtPct(wf.max_drawdown)}</div>
      <div class="kpi-sub">夏普 ${fmtNum(wf.sharpe, 2)} · 均仓 ${fmtPct(wf.avg_exposure_pct, 1).replace("+", "")}</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">胜率 / 盈亏比</div>
      <div class="kpi-value">${fmtPct(ts.win_rate, 1).replace("+", "")} <span class="muted" style="font-size:14px">/ ${fmtNum(ts.payoff_ratio, 2)}</span></div>
      <div class="kpi-sub">总笔数 ${ts.total_closed_trades || 0} · 均盈 ${fmtPct(ts.avg_win)} / 均亏 ${fmtPct(ts.avg_loss)}</div>
    </div>`;

  drawEquityCurve(STATE.equityData, -1);
  renderExitBreakdown(ts);
  renderYearlyTable(wf.yearly_breakdown || {});
}

function getCanvasColors() {
  const isLight = document.documentElement.getAttribute("data-theme") === "light";
  return {
    grid: isLight ? "rgba(148, 163, 184, 0.35)" : "rgba(42, 52, 68, 0.7)",
    text: isLight ? "#64748b" : "#8b9bb4",
    crosshair: isLight ? "rgba(37, 99, 235, 0.55)" : "rgba(147, 197, 253, 0.55)",
    nav: isLight ? "#2563eb" : "#3b82f6",
    hs: "#94a3b8",
    up: isLight ? "#dc2626" : "#f43f5e",
    down: isLight ? "#059669" : "#10b981",
  };
}

function setupHiDpiCanvas(canvas, logicalW, logicalH) {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  if (canvas.width !== logicalW * dpr || canvas.height !== logicalH * dpr) {
    canvas.width = logicalW * dpr;
    canvas.height = logicalH * dpr;
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, logicalW, logicalH);
  return { ctx, W: logicalW, H: logicalH };
}

function drawEquityCurve(rows, hoverIdx = -1) {
  const canvas = document.getElementById("equityCanvas");
  if (!canvas) return;
  const { ctx, W, H } = setupHiDpiCanvas(canvas, 900, 330);
  const C = getCanvasColors();

  if (!rows || !rows.length) {
    ctx.fillStyle = C.text;
    ctx.font = "13px sans-serif";
    ctx.fillText("暂无净值曲线", 30, H / 2);
    return;
  }

  const pad = { l: 58, r: 22, t: 22, b: 30 };
  const pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;
  const navs = rows.map((r) => r.nav);
  const hs = rows.map((r) => r.hs300_nav).filter((v) => v != null);
  const allY = navs.concat(hs);
  const minY = Math.min(...allY) * 0.96, maxY = Math.max(...allY) * 1.04;
  const xAt = (i) => pad.l + (i / Math.max(1, rows.length - 1)) * pw;
  const yAt = (v) => pad.t + ph - ((v - minY) / Math.max(1e-6, maxY - minY)) * ph;

  ctx.fillStyle = "rgba(245, 158, 11, 0.14)";
  const barW = Math.max(1.2, pw / rows.length);
  rows.forEach((r, i) => {
    const expH = (r.exposure_pct || 0) * (ph * 0.25);
    ctx.fillRect(xAt(i), pad.t + ph - expH, barW, expH);
  });

  ctx.strokeStyle = C.grid; ctx.lineWidth = 1; ctx.fillStyle = C.text; ctx.font = "11px ui-monospace, monospace";
  for (let k = 0; k <= 4; k++) {
    const val = minY + (k / 4) * (maxY - minY);
    const y = yAt(val);
    ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(W - pad.r, y); ctx.stroke();
    ctx.fillText((val / 1000).toFixed(0) + "k", 8, y + 4);
  }

  ctx.strokeStyle = C.hs; ctx.lineWidth = 1.5; ctx.setLineDash([4, 3]); ctx.beginPath();
  let started = false;
  rows.forEach((r, i) => {
    if (r.hs300_nav == null) return;
    if (!started) { ctx.moveTo(xAt(i), yAt(r.hs300_nav)); started = true; }
    else ctx.lineTo(xAt(i), yAt(r.hs300_nav));
  });
  ctx.stroke(); ctx.setLineDash([]);

  ctx.strokeStyle = C.nav; ctx.lineWidth = 2.2; ctx.beginPath();
  rows.forEach((r, i) => {
    if (i === 0) ctx.moveTo(xAt(i), yAt(r.nav));
    else ctx.lineTo(xAt(i), yAt(r.nav));
  });
  ctx.stroke();

  ctx.fillStyle = C.text;
  const ticks = [0, Math.floor(rows.length / 3), Math.floor((2 * rows.length) / 3), rows.length - 1];
  ticks.forEach((ti, idx) => {
    if (!rows[ti]) return;
    const isLast = idx === ticks.length - 1;
    ctx.textAlign = idx === 0 ? "left" : isLast ? "right" : "center";
    const tx = idx === 0 ? pad.l : isLast ? (W - pad.r) : xAt(ti);
    ctx.fillText(rows[ti].date, tx, H - 8);
  });
  ctx.textAlign = "left";

  const readout = document.getElementById("equityHoverReadout");
  if (hoverIdx >= 0 && hoverIdx < rows.length) {
    const r = rows[hoverIdx];
    const hx = xAt(hoverIdx), hy = yAt(r.nav);
    ctx.strokeStyle = C.crosshair; ctx.lineWidth = 1; ctx.setLineDash([3, 3]);
    ctx.beginPath(); ctx.moveTo(hx, pad.t); ctx.lineTo(hx, pad.t + ph); ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = C.nav; ctx.beginPath(); ctx.arc(hx, hy, 4.5, 0, Math.PI * 2); ctx.fill();

    const nav0 = rows[0].nav || 1;
    const hs0 = rows[0].hs300_nav || nav0;
    const stratRet = r.nav / nav0 - 1;
    const hsRet = r.hs300_nav != null ? (r.hs300_nav / hs0 - 1) : null;
    if (readout) {
      readout.innerHTML = `<b>${r.date}</b> · 策略 <span class="${clsRet(stratRet)}">${fmtPct(stratRet)}</span> · 沪深300 <span class="${clsRet(hsRet)}">${fmtPct(hsRet)}</span> · 仓位 <b>${((r.exposure_pct || 0) * 100).toFixed(0)}%</b>`;
    }
  } else if (readout) {
    readout.textContent = "悬停查看每日数值";
  }
}

function bindEquityHover() {
  const canvas = document.getElementById("equityCanvas");
  if (!canvas) return;
  canvas.addEventListener("mousemove", (e) => {
    const rows = STATE.equityData;
    if (!rows || !rows.length) return;
    const rect = canvas.getBoundingClientRect();
    const relX = ((e.clientX - rect.left) / rect.width) * 900;
    const frac = Math.max(0, Math.min(1, (relX - 58) / (900 - 58 - 22)));
    drawEquityCurve(rows, Math.round(frac * (rows.length - 1)));
  });
  canvas.addEventListener("mouseleave", () => {
    if (STATE.equityData && STATE.equityData.length) drawEquityCurve(STATE.equityData, -1);
  });
}

function renderExitBreakdown(ts) {
  const box = document.getElementById("exitBreakdownBox");
  const eb = ts.exit_reason_breakdown || {};
  const entries = Object.entries(eb).sort((a, b) => b[1].count - a[1].count);
  if (!entries.length) { box.innerHTML = `<div class="empty">暂无数据</div>`; return; }
  box.innerHTML = `
    <table>
      <thead><tr><th>退出类型</th><th class="num">笔数</th><th class="num">均收益</th><th class="num">均持有</th></tr></thead>
      <tbody>
        ${entries.map(([k, v]) => `
          <tr>
            <td>${humanExit(k)}</td>
            <td class="num">${v.count}</td>
            <td class="num ${clsRet(v.mean_net_ret)}">${fmtPct(v.mean_net_ret)}</td>
            <td class="num">${v.avg_hold_days}日</td>
          </tr>`).join("")}
      </tbody>
    </table>`;
}

function renderYearlyTable(yearly) {
  const box = document.getElementById("yearlyTableBox");
  const rows = Object.entries(yearly).sort((a, b) => a[0].localeCompare(b[0]));
  if (!rows.length) { box.innerHTML = `<div class="empty">暂无数据</div>`; return; }
  box.innerHTML = `
    <table>
      <thead><tr><th>年份</th><th class="num">策略收益</th><th class="num">沪深300</th><th class="num">超额</th><th class="num">最大回撤</th><th class="num">均仓</th><th class="num">笔数</th></tr></thead>
      <tbody>
        ${rows.map(([yr, v]) => `
          <tr>
            <td><b>${yr}</b></td>
            <td class="num ${clsRet(v.strategy_ret)}">${fmtPct(v.strategy_ret)}</td>
            <td class="num ${clsRet(v.hs300_ret)}">${fmtPct(v.hs300_ret)}</td>
            <td class="num ${clsRet(v.excess_ret)}">${fmtPct(v.excess_ret)}</td>
            <td class="num down">${fmtPct(v.max_dd)}</td>
            <td class="num">${(v.avg_exposure * 100).toFixed(1)}%</td>
            <td class="num">${v.trades_entered}</td>
          </tr>`).join("")}
      </tbody>
    </table>`;
}

// =========================================================================
// TAB 4 DEEP SUBTABS: 策略与打分规则 + 因子体检
// =========================================================================
const LABEL_FH_STATUS = {
  HEALTHY: "健康",
  TIER_A: "核心",
  WATCH: "观察",
  DRIFT_WARN: "衰减警示",
  DECAYING: "走弱",
  RETIRED: "停用",
};

function fhStatusBadge(st) {
  const s = String(st || "").toUpperCase();
  const lbl = LABEL_FH_STATUS[s] || s || "-";
  const cls = (s === "HEALTHY" || s === "TIER_A") ? "badge-ok"
    : (s === "WATCH") ? "badge-warn"
    : (s === "DRIFT_WARN" || s === "DECAYING" || s === "RETIRED") ? "badge-danger"
    : "badge-neutral";
  return `<span class="badge ${cls}">${escHtml(lbl)}</span>`;
}

async function loadStrategies() {
  const coreBox = document.getElementById("strategyCoreBox");
  const facBox = document.getElementById("strategyFactorsBox");
  const rulesBox = document.getElementById("strategyRulesBox");
  const decBox = document.getElementById("strategyDecisionsBox");
  if (!coreBox) return;
  try {
    const d = await apiGet("/api/strategies");
    STATE.strategies = d;
    const pc = d.production_core || {};
    const er = pc.execution_rules || {};
    const mg = pc.live_macro_gate || {};

    coreBox.innerHTML = `
      <div class="card-header" style="margin-bottom:8px">
        <div>
          <h3>${escHtml(pc.display_name || "三层统一评分策略")} <span class="badge badge-ok" style="margin-left:6px">${escHtml(pc.version || "v1.0")}</span></h3>
          <div class="card-sub-desc">${escHtml(pc.formula_summary || "")}</div>
        </div>
        <div class="muted" style="font-size:12px">当前宏观底分：<b>${mg.s_macro != null ? fmtNum(mg.s_macro, 1) : "-"}/30</b> · 目标槽位 <b>${mg.target_slots ?? "-"}/5</b></div>
      </div>
      <div class="info-strip">${escHtml(pc.lifecycle_note || "")}</div>
      <div class="layer-grid">
        ${(pc.layers || []).map((ly) => `
          <div class="layer-card">
            <div class="lc-top"><b>${escHtml(ly.name)}</b><span class="lc-w">${fmtNum(ly.weight, 0)}分</span></div>
            <div class="lc-desc">${escHtml(ly.role)}</div>
          </div>`).join("")}
      </div>`;

    const cfs = pc.core_factors || [];
    facBox.innerHTML = !cfs.length ? `<div class="empty">暂无因子配置</div>` : `
      <table>
        <thead>
          <tr><th>所属层级</th><th>因子名称</th><th class="num">满分权重</th><th>打分方向</th><th>健康状态</th><th class="num">20日多空差</th><th>设计作用</th></tr>
        </thead>
        <tbody>
          ${cfs.map((cf) => `
            <tr>
              <td><span class="badge badge-neutral">${escHtml(cf.layer)}</span></td>
              <td><b>${escHtml(cf.name)}</b> <span class="muted" style="font-size:11px">${escHtml(cf.role || "")}</span></td>
              <td class="num"><b>${fmtNum(cf.weight, 1)}</b></td>
              <td>${escHtml(cf.direction)}</td>
              <td>${cf.health ? fhStatusBadge(cf.health.status) : `<span class="muted">待体检</span>`}</td>
              <td class="num ${cf.health ? clsRet(cf.health.spread_20d) : "muted"}">${cf.health && cf.health.spread_20d != null ? fmtPct(cf.health.spread_20d) : "-"}</td>
              <td class="muted" style="white-space:normal;min-width:220px;font-size:12px">${escHtml(cf.note)}</td>
            </tr>`).join("")}
        </tbody>
      </table>`;

    const ruleRows = [
      ["买入 / 离场线", `常规买入 ≥ ${er.buy_floor ?? 68} 分 · 持仓跌破 ${er.hold_floor ?? 56} 分离场 · 持仓固定保护加分 +${er.b7_fixed_bonus ?? 5} 分`],
      ["仓位与分散", `满仓 ${er.max_slots ?? 5} 槽（每槽 ${((er.slot_weight || 0.2) * 100).toFixed(0)}% 净值）· 单一申万行业最多 ${er.max_per_industry ?? 1} 只`],
      ["硬前置过滤", er.hard_prefilter || "-"],
      ["入场安全防线", er.entry_safety_guards || "单日换手≤18% · 20日涨幅≤50% · 股价≥2元 · 过滤停牌/跌停/炸板"],
      ["止损纪律", er.stop_policy || "-"],
      ["连亏降仓保护", er.loss_brake || "-"],
      ["人工执行边界", er.human_discipline || "-"],
    ];
    rulesBox.innerHTML = `<div class="rule-kv-grid">${ruleRows.map(([k, v]) => `
      <div class="rule-kv-row"><div class="rk">${escHtml(k)}</div><div class="rv">${escHtml(v)}</div></div>`).join("")}</div>`;

    const decs = pc.empirical_decisions || [];
    decBox.innerHTML = !decs.length ? `<div class="empty">暂无记录</div>` : `
      <table>
        <thead><tr><th>议题</th><th>定案结论</th><th>开发/盲测实证</th></tr></thead>
        <tbody>
          ${decs.map((row) => `
            <tr>
              <td style="white-space:normal;min-width:110px"><b>${escHtml(row.topic)}</b></td>
              <td style="white-space:normal;min-width:140px">${escHtml(row.winner)}</td>
              <td class="muted" style="white-space:normal;min-width:220px;font-size:12px">
                <div>${escHtml(row.dev_result)}</div>
                <div>${escHtml(row.blind_result)}</div>
                <div style="margin-top:2px;color:var(--text)">${escHtml(row.reason)}</div>
              </td>
            </tr>`).join("")}
        </tbody>
      </table>`;
  } catch (err) {
    coreBox.innerHTML = `<div class="empty">加载策略规则失败：${escHtml(err.message)}</div>`;
  }
}

async function loadFactorHealth() {
  const metaEl = document.getElementById("factorHealthMeta");
  const alertEl = document.getElementById("factorHealthAlerts");
  const cntEl = document.getElementById("factorHealthCounts");
  const tblEl = document.getElementById("factorHealthTableBox");
  if (!tblEl) return;
  try {
    const d = await apiGet("/api/factors/health");
    STATE.factorHealth = d;
    metaEl.textContent = d.as_of_date
      ? `最近体检截止 ${d.as_of_date} · 窗口 ${d.audit_window || "-"} · 更新于 ${d.updated_at || "-"}`
      : "尚未运行因子体检，点击右侧「运行体检」生成报告";

    const alerts = d.cluster_drift_alerts || [];
    alertEl.innerHTML = alerts.length
      ? `<div class="alert-bar" style="margin-bottom:10px"><span>⚠ 因子漂移预警：${alerts.map((a) => escHtml(typeof a === "string" ? a : (a.message || JSON.stringify(a)))).join("；")}</span></div>`
      : "";

    const sc = d.status_counts || {};
    cntEl.innerHTML = Object.entries(sc).map(([k, v]) =>
      `<span class="mini-pill">${fhStatusBadge(k)} <b>${v}</b></span>`
    ).join("");

    const recs = d.records || [];
    if (!recs.length) {
      tblEl.innerHTML = `<div class="empty">暂无因子体检记录，可点击右上角「运行体检」</div>`;
      return;
    }
    tblEl.innerHTML = `
      <table>
        <thead>
          <tr><th>因子</th><th>类别</th><th>状态</th><th class="num">20日多空差</th><th class="num">10日多空差</th><th class="num">近期20日差</th><th class="num">样本数</th><th>说明</th></tr>
        </thead>
        <tbody>
          ${recs.map((r) => `
            <tr>
              <td><b>${escHtml(r.display_name || r.factor_name || r.key)}</b></td>
              <td class="muted">${escHtml(r.cluster || r.category || "-")}</td>
              <td>${fhStatusBadge(r.lifecycle_status)}</td>
              <td class="num ${clsRet(r.oos_spread_20d)}">${fmtPct(r.oos_spread_20d)}</td>
              <td class="num ${clsRet(r.oos_spread_10d)}">${fmtPct(r.oos_spread_10d)}</td>
              <td class="num ${clsRet(r.recent_spread_20d)}">${r.recent_spread_20d != null ? fmtPct(r.recent_spread_20d) : "-"}</td>
              <td class="num">${r.sample_count ?? r.n_samples ?? "-"}</td>
              <td class="muted" style="white-space:normal;max-width:240px;font-size:12px">${escHtml(r.note || r.diagnosis || "-")}</td>
            </tr>`).join("")}
        </tbody>
      </table>`;
  } catch (err) {
    tblEl.innerHTML = `<div class="empty">加载因子体检失败：${escHtml(err.message)}</div>`;
  }
}

function triggerFactorHealthJob() {
  const start_date = (document.getElementById("fhStartDate")?.value || "2016-01-01").trim();
  const as_of_date = (document.getElementById("fhEndDate")?.value || "2026-12-15").trim();
  runBgJob("factor_health", { start_date, as_of_date });
}

// =========================================================================
// BACKGROUND JOBS
// =========================================================================
async function runBgJob(action, extra) {
  try {
    const res = await apiPost("/api/jobs/run", { action, ...extra });
    STATE.dismissedJobId = null;
    showToast(`已启动：${res.name}`);
    await loadJobs();
  } catch (err) {
    showToast(`启动失败：${err.message}`);
  }
}

function triggerSyncOnlyJob() {
  runBgJob("sync_daily", {
    with_financials: !!document.getElementById("opSyncFin")?.checked,
    with_macro: !!document.getElementById("opSyncMacro")?.checked,
  });
}

function triggerDailyJob() {
  const date = (document.getElementById("opDailyDate")?.value || "").trim();
  runBgJob("mvp_daily", { date, dry_run: false });
}

function triggerWalkforwardJob() {
  runBgJob("mvp_walkforward", {
    start_date: document.getElementById("opWfStart").value.trim(),
    end_date: document.getElementById("opWfEnd").value.trim(),
    max_slots: Number(document.getElementById("opWfSlots").value || 5),
  });
}

async function loadJobs() {
  const d = await apiGet("/api/jobs");
  const jobs = d.jobs || [];
  renderJobsList(jobs);
  updateGlobalJobBanner(jobs);
}

function updateGlobalJobBanner(jobs) {
  const bar = document.getElementById("globalJobBar");
  const spinner = document.getElementById("jobBannerSpinner");
  const titleEl = document.getElementById("jobBannerTitle");
  const stepEl = document.getElementById("jobBannerStep");
  const logEl = document.getElementById("jobBannerLog");
  const dismissBtn = document.getElementById("jobBannerDismissBtn");

  const running = jobs.find((j) => j.status === "RUNNING");
  const latest = running || jobs[0];

  if (!latest || (!running && STATE.dismissedJobId === latest.id)) {
    bar.classList.add("hidden");
    return;
  }

  bar.classList.remove("hidden");
  if (running) {
    spinner.classList.remove("hidden");
    dismissBtn.classList.add("hidden");
    titleEl.textContent = running.name;
    stepEl.textContent = running.step_total > 1 ? `${running.step_index}/${running.step_total}` : `开始于 ${running.started_at}`;
    logEl.textContent = running.output_tail || "运行中...";
    startJobPolling();
  } else {
    spinner.classList.add("hidden");
    dismissBtn.classList.remove("hidden");
    titleEl.textContent = `${latest.status === "DONE" ? "✓ 已完成：" : "✕ 失败："}${latest.name}`;
    stepEl.textContent = latest.finished_at || latest.started_at;
    logEl.textContent = latest.output_tail || "";
  }
}

function startJobPolling() {
  if (STATE.jobTimer) return;
  STATE.jobTimer = setInterval(async () => {
    try {
      const res = await apiGet("/api/jobs");
      const jobs = res.jobs || [];
      renderJobsList(jobs);
      updateGlobalJobBanner(jobs);
      if (!jobs.some((j) => j.status === "RUNNING")) {
        clearInterval(STATE.jobTimer);
        STATE.jobTimer = null;
        await refreshAll(true);
      }
    } catch { /* quiet */ }
  }, 2200);
}

function renderJobsList(jobs) {
  const box = document.getElementById("jobsListBox");
  if (!box) return;
  if (!jobs.length) { box.innerHTML = `<div class="empty">暂无记录</div>`; return; }
  box.innerHTML = jobs.slice(0, 6).map((j) => `
    <div class="job-box">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap">
        <b>${escHtml(j.name)}</b>
        <span>${statusBadge(j.status)} <span class="muted" style="font-size:12px">${escHtml(j.started_at)}</span></span>
      </div>
      ${j.output_tail ? `<pre class="job-log">${escHtml(j.output_tail)}</pre>` : ""}
    </div>`).join("");
}

// =========================================================================
// UNIFIED 3-MODE ENTRY MODAL (BUY / MANUAL READY / SELL)
// =========================================================================
let _tmAction = "BUY";
let _tmExplicitOrigin = "";

function openTradeModal(opts = {}) {
  const modal = document.getElementById("tradeModal");
  modal.classList.remove("hidden");

  _tmAction = (opts.action || "BUY").toUpperCase();
  _tmExplicitOrigin = opts.origin || "";
  STATE.tmSelectedCode = opts.code || "";
  STATE.tmSelectedName = opts.name || "";
  STATE.tmScoreInfo = null;

  const defDate = (STATE.today && STATE.today.as_of_date) || (STATE.holdings && STATE.holdings.as_of_date) || new Date().toISOString().slice(0, 10);
  const recBudget = Number((STATE.today && STATE.today.slot_plan && STATE.today.slot_plan.suggested_slot_budget) || 20000);

  document.getElementById("tmCode").value = opts.code ? (opts.name ? `${opts.name} (${opts.code})` : opts.code) : "";
  document.getElementById("tmPrice").value = opts.price && Number(opts.price) > 0 ? Number(opts.price).toFixed(2) : "";
  document.getElementById("tmDate").value = opts.date || defDate;
  document.getElementById("tmNote").value = "";
  document.getElementById("tmShares").value = opts.shares && Number(opts.shares) > 0 ? Math.round(Number(opts.shares)) : "";
  document.getElementById("tmBudget").value = "";
  if (opts.reason) document.getElementById("tmReason").value = opts.reason;
  document.getElementById("tmSearchDropdown").classList.add("hidden");
  document.getElementById("tmScoreCard").classList.add("hidden");

  if (opts.price && Number(opts.price) > 0 && _tmAction === "BUY") {
    if (opts.shares && Number(opts.shares) > 0) {
      syncBudgetFromShares();
    } else {
      suggestLotsForPrice(opts.budget && Number(opts.budget) > 0 ? Number(opts.budget) : recBudget);
    }
  }

  setTradeModalAction(_tmAction);
  renderTradeBudgetPresets();
  updateTradePreview();

  if (opts.code) {
    fetchModalStockScore(opts.code, !opts.price);
  }
}

function closeTradeModal() {
  document.getElementById("tradeModal").classList.add("hidden");
  document.getElementById("tmSearchDropdown").classList.add("hidden");
}

function setTradeModalAction(act) {
  _tmAction = act;
  document.querySelectorAll("#tmActionSeg .seg-btn").forEach((b) => b.classList.toggle("active", b.dataset.act === act));
  document.getElementById("tmTradeFields").classList.toggle("hidden", act === "READY");
  document.getElementById("tmBuyExtra").classList.toggle("hidden", act !== "BUY");
  document.getElementById("tmReadyExtra").classList.toggle("hidden", act !== "READY");
  document.getElementById("tmSellExtra").classList.toggle("hidden", act !== "SELL");

  const btn = document.getElementById("tmSubmitBtn");
  if (act === "BUY") { btn.textContent = "确认记买入"; btn.className = "btn btn-primary"; }
  else if (act === "READY") { btn.textContent = "加入待买池"; btn.className = "btn btn-primary"; }
  else { btn.textContent = "确认记卖出"; btn.className = "btn btn-danger"; }
  updateTradePreview();
}

function extractModalCode() {
  const raw = document.getElementById("tmCode").value.trim();
  if (!raw) return "";
  const m = raw.match(/\(([^)]+)\)$/);
  if (m) return m[1].trim();
  if (STATE.tmSelectedCode && raw.includes(STATE.tmSelectedCode)) return STATE.tmSelectedCode;
  return raw;
}

async function fetchModalStockScore(codeOrQuery, autoFillPrice = true) {
  const card = document.getElementById("tmScoreCard");
  if (!codeOrQuery) { card.classList.add("hidden"); return; }
  try {
    const info = await apiGet(`/api/stock/score?code=${encodeURIComponent(codeOrQuery)}`);
    STATE.tmScoreInfo = info;
    STATE.tmSelectedCode = info.code;
    STATE.tmSelectedName = info.code_name;
    if (autoFillPrice && info.latest_close_raw && !document.getElementById("tmPrice").value) {
      document.getElementById("tmPrice").value = Number(info.latest_close_raw).toFixed(2);
      if (_tmAction === "BUY") {
        if (Number(document.getElementById("tmShares").value || 0) > 0) syncBudgetFromShares();
        else suggestLotsForPrice();
      }
    }
    renderTradeBudgetPresets();
    const sc = info.score;
    const scCls = sc == null ? "badge-neutral" : sc >= 68 ? "badge-primary" : sc >= 56 ? "badge-warn" : "badge-danger";
    const risks = info.risk_warnings || [];
    const bd = info.score_breakdown || {};
    const bdPills = (bd.s_macro != null)
      ? `<div class="mini-pills-row">
          <span class="mini-pill">宏观 ${fmtNum(bd.s_macro, 1)}/30</span>
          <span class="mini-pill">行业 ${fmtNum(bd.s_meso, 1)}/22</span>
          <span class="mini-pill">进攻 ${fmtNum(bd.s_spear, 1)}/27</span>
          <span class="mini-pill">防守 ${fmtNum(bd.s_shield, 1)}/21</span>
        </div>`
      : "";
    card.classList.remove("hidden");
    card.innerHTML = `
      <div class="score-assess-head">
        <div><b>${escHtml(info.code_name)}</b> <span class="muted">${escHtml(info.code)} · ${escHtml(info.industry_name || "-")}</span></div>
        <span class="badge ${scCls}">客观评分 ${sc != null ? fmtNum(sc, 1) : "-"} 分</span>
      </div>
      ${bdPills}
      ${risks.length ? `<div class="risk-tags">${risks.map((r) => `<span class="risk-tag">⚠ ${escHtml(r)}</span>`).join("")}</div>` : ""}
      <div class="muted" style="font-size:12px">${escHtml(info.advice || "")}${info.est_stop_price_raw ? `（止损参考 ¥${fmtNum(info.est_stop_price_raw)}）` : ""}</div>`;
    updateTradePreview();
  } catch {
    card.classList.add("hidden");
  }
}

function getRecSlotBudget() {
  const sp = (STATE.today && STATE.today.slot_plan) || {};
  return Math.round(Number(sp.suggested_slot_budget || 20000));
}

function suggestLotsForPrice(targetBudget = null) {
  const px = Number(document.getElementById("tmPrice").value || 0);
  const rec = targetBudget != null ? Number(targetBudget) : getRecSlotBudget();
  if (px > 0 && rec > 0) {
    const lots = Math.max(1, Math.round(rec / (px * 100)));
    document.getElementById("tmShares").value = lots * 100;
    document.getElementById("tmBudget").value = Math.round(lots * 100 * px);
  }
}

function stepTradeShares(delta) {
  const cur = Number(document.getElementById("tmShares").value || 0);
  const next = Math.max(100, Math.round((cur + delta) / 100) * 100);
  document.getElementById("tmShares").value = next;
  syncBudgetFromShares();
  updateTradePreview();
}

function renderTradeBudgetPresets() {
  const rec = getRecSlotBudget();
  const px = Number(document.getElementById("tmPrice").value || 0);
  const refBar = document.getElementById("tmSizingRef");

  let chips = [];
  if (px > 0) {
    const recLots = Math.max(1, Math.round(rec / (px * 100)));
    const recAmt = Math.round(recLots * 100 * px);
    if (refBar) {
      refBar.innerHTML = `20% 资金参考约 <b>${fmtMoney(rec)}</b> → 最接近 <b>${recLots} 手（${(recLots * 100).toLocaleString()}股，${fmtMoney(recAmt)}）</b>；可自由修改手数`;
    }
    chips.push({ sh: recLots * 100, lbl: `按20% (${recLots}手)` });
    const baseLots = recLots >= 15 ? [5, 10, 20, 30, 50] : recLots >= 6 ? [2, 3, 5, 10, 20] : [1, 2, 3, 5, 10];
    baseLots.forEach((lt) => {
      if (lt !== recLots) chips.push({ sh: lt * 100, lbl: `${lt}手 (${lt * 100}股)` });
    });
  } else {
    if (refBar) {
      refBar.innerHTML = `单笔默认按净值 20% 参考（约 <b>${fmtMoney(rec)}</b>），填价格后自动换算手数，按实际手数照实记录`;
    }
    [1, 2, 3, 5, 10].forEach((lt) => chips.push({ sh: lt * 100, lbl: `${lt}手 (${lt * 100}股)` }));
  }

  document.getElementById("tmBudgetPresets").innerHTML = chips.slice(0, 6).map((c) =>
    `<button type="button" class="preset-chip" onclick="applyPresetShares(${c.sh})">${c.lbl}</button>`
  ).join("");
}

function applyPresetShares(sh) {
  document.getElementById("tmShares").value = sh;
  syncBudgetFromShares();
  updateTradePreview();
}

function syncSharesFromBudget() {
  const px = Number(document.getElementById("tmPrice").value || 0);
  const b = Number(document.getElementById("tmBudget").value || 0);
  if (px > 0 && b > 0) {
    const lots = Math.max(1, Math.round(b / (px * 100)));
    document.getElementById("tmShares").value = lots * 100;
  }
}

function syncBudgetFromShares() {
  const px = Number(document.getElementById("tmPrice").value || 0);
  const sh = Number(document.getElementById("tmShares").value || 0);
  if (px > 0 && sh > 0) {
    document.getElementById("tmBudget").value = Math.round(sh * px);
  }
}

function findCurrentHolding(code) {
  const c = (code || "").trim().toLowerCase();
  if (!c) return null;
  const list = (STATE.holdings && STATE.holdings.holdings)
    || [...((STATE.today && STATE.today.sell_actions) || []), ...((STATE.today && STATE.today.hold_items) || [])];
  return list.find((h) => String(h.code || "").toLowerCase() === c) || null;
}

function updateTradePreview() {
  const box = document.getElementById("tmPreviewBox");
  const code = extractModalCode();
  const px = Number(document.getElementById("tmPrice").value || 0);

  if (_tmAction === "READY") {
    const info = STATE.tmScoreInfo;
    if (!code) { box.textContent = "输入股票后加入待买池，系统将按统一标准客观打分"; return; }
    box.innerHTML = info
      ? `将 <b>${escHtml(info.code_name)}</b> 标记为 <b>手动</b> 加入待买池 · 客观评分 <b>${info.score != null ? fmtNum(info.score, 1) : "-"} 分</b>`
      : `将 <b>${escHtml(code)}</b> 标记为 <b>手动</b> 加入待买池`;
    return;
  }

  if (_tmAction === "BUY") {
    const sh = Number(document.getElementById("tmShares").value || 0);
    const b = Number(document.getElementById("tmBudget").value || 0);
    const lotsHint = document.getElementById("tmLotsHint");
    if (lotsHint) lotsHint.textContent = sh > 0 ? `(${(sh / 100).toFixed(sh % 100 === 0 ? 0 : 1)} 手)` : "";
    if (px <= 0 || (sh <= 0 && b <= 0)) {
      box.textContent = "填写成交价和股数（手数），按实际成交照实记录";
      return;
    }
    const effShares = sh > 0 ? sh : Math.max(100, Math.round(b / (px * 100)) * 100);
    const effBudget = sh > 0 ? Math.round(sh * px) : Math.round(effShares * px);
    const effLots = (effShares / 100).toFixed(effShares % 100 === 0 ? 0 : 1);
    const existing = findCurrentHolding(code);
    const sp = (STATE.today && STATE.today.slot_plan) || {};
    const nav = Number(sp.strategy_nav || 100000);
    const pctNav = nav > 0 ? ((effBudget / nav) * 100).toFixed(1) : "-";
    const addNote = existing ? `<div style="color:var(--primary-text);font-size:12px">已持有该股，本次自动合并加仓</div>` : "";
    box.innerHTML = `${addNote}实记买入 <b>${effLots} 手（${effShares.toLocaleString()} 股）</b> @ ¥${fmtNum(px)} · 实际金额 <b>${fmtMoney(effBudget)}</b> <span class="muted">（约占净值 ${pctNav}%）</span>`;
    return;
  }

  // SELL
  const h = findCurrentHolding(code);
  if (!h) {
    box.textContent = code ? `持仓池未找到 ${code}` : "填写要卖出的持仓股票和成交价";
    return;
  }
  if (px <= 0) {
    box.textContent = `当前持有 ${h.code_name}（投入 ${fmtMoney(h.cost_basis)}），填入卖出价预览盈亏`;
    return;
  }
  const af = Number(h.cum_adj_factor || 1.0);
  const proceeds = Number(h.shares) * (px * af) * (1 - 0.0015);
  const pnl = proceeds - Number(h.cost_basis);
  const netR = pnl / Math.max(1e-6, Number(h.cost_basis));
  box.innerHTML = `卖出 <b>${escHtml(h.code_name)}</b> @ ¥${fmtNum(px)} · 回笼 <b>${fmtMoney(proceeds)}</b> · 净盈亏 <span class="${clsRet(netR)}">${fmtPct(netR)} (${pnl >= 0 ? "+" : ""}${Math.round(pnl)}元)</span>`;
}

async function submitTradeModal() {
  const code = extractModalCode();
  if (!code) { showToast("请填写股票代码或简称"); return; }

  if (_tmAction === "READY") {
    try {
      const res = await apiPost("/api/ready/manual", {
        action: "ADD",
        code,
        code_name: STATE.tmSelectedName || undefined,
        note: document.getElementById("tmNote").value.trim(),
      });
      showToast(res.message || "已加入待买池");
      closeTradeModal();
      await Promise.all([loadToday(), loadPools()]);
    } catch (err) {
      showToast(`添加失败：${err.message}`);
    }
    return;
  }

  const price = Number(document.getElementById("tmPrice").value || 0);
  if (price <= 0) { showToast("请填写大于 0 的成交价"); return; }

  const body = {
    action: _tmAction,
    code,
    code_name: STATE.tmSelectedName || undefined,
    price,
    price_mode: "raw",
    date: document.getElementById("tmDate").value.trim() || undefined,
  };
  if (_tmAction === "BUY") {
    const sh = Number(document.getElementById("tmShares").value || 0);
    const bVal = Number(document.getElementById("tmBudget").value || 0);
    if (sh > 0) body.shares = sh;
    else if (bVal > 0) body.budget = bVal;
    if (_tmExplicitOrigin) body.origin = _tmExplicitOrigin;
  } else {
    body.reason = document.getElementById("tmReason").value;
  }

  try {
    const res = await apiPost("/api/portfolio/trade", body);
    showToast(res.message || "已记录");
    closeTradeModal();
    await refreshAll(true);
  } catch (err) {
    showToast(`记账失败：${err.message}`);
  }
}

async function addManualReadyDirect(code, name) {
  try {
    const res = await apiPost("/api/ready/manual", { action: "ADD", code, code_name: name });
    showToast(res.message || "已加入待买池");
    await Promise.all([loadToday(), loadPools()]);
  } catch (err) {
    showToast(`操作失败：${err.message}`);
  }
}

// =========================================================================
// STOCK K-LINE & OBJECTIVE ASSESSMENT MODAL
// =========================================================================
function renderStockScoreBreakdown(sc, facSnap) {
  const box = document.getElementById("smScoreBreakdown");
  if (!box) return;
  const bd = (sc && sc.score_breakdown) || {};
  const cf = Object.assign({}, facSnap || {}, (sc && sc.core_factors) || {});
  const hasBd = bd.s_macro != null;
  if (!hasBd && !Object.keys(cf).length) {
    box.classList.add("hidden");
    return;
  }

  const bar = (label, val, max, fillCls) => {
    const num = Number(val || 0);
    const pct = Math.max(0, Math.min(100, (num / max) * 100));
    return `
      <div class="score-bar-item">
        <div class="score-bar-head"><span>${label}</span><b>${fmtNum(num, 1)} <span class="muted" style="font-weight:400">/ ${max}</span></b></div>
        <div class="score-bar-track"><div class="score-bar-fill ${fillCls}" style="width:${pct.toFixed(1)}%"></div></div>
      </div>`;
  };

  const fPct = (v) => (v == null || Number.isNaN(Number(v)) ? "-" : `${(Number(v) * 100).toFixed(1)}%`);
  const fPctSign = (v) => (v == null || Number.isNaN(Number(v)) ? "-" : fmtPct(v, 1));
  const fRawPct = (v) => (v == null || Number.isNaN(Number(v)) ? "-" : `${Number(v).toFixed(2)}%`);
  const fAmt = (v) => (v == null || Number.isNaN(Number(v)) ? "-" : `${(Number(v) / 1e8).toFixed(2)}亿`);

  const chips = [
    ["行业业绩增速", "15分·高优", fPctSign(cf.ind_profit_yoy_med)],
    ["行业站MA20", "7分·高优", fPct(cf.ind_above_ma20_pct)],
    ["一年价格位置", "12分·高优", fPct(cf.pos_250d)],
    ["单季业绩增速", "10分·高优", fPctSign(cf.profit_yoy_pit)],
    ["三年PB分位", "5分·高优", fPct(cf.pb_pct_3y)],
    ["5日均换手", "6分·低稳", fRawPct(cf.turn_level_5d)],
    ["20日特质波", "5分·低稳", fPct(cf.ivol_20d)],
    ["换手稳定性", "3.5分·低稳", fmtNum(cf.turn_cv_20d, 2)],
    ["量价相关性", "3.5分·低稳", fmtNum(cf.vol_price_corr_20d, 2)],
    ["5日相对行业", "3分·低稳", fPctSign(cf.stock_vs_ind_5d)],
    ["当日换手(≤18%)", "防线", fRawPct(cf.turn_1d)],
    ["20日涨幅(≤50%)", "防线", fPctSign(cf.ret_20d)],
    ["10日均成交", "流动性", fAmt(cf.amt_ma10)],
  ];

  box.classList.remove("hidden");
  box.innerHTML = `
    <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap">
      <div class="mini-section-title" style="margin:0">个股打分拆解（100 分制 · 买入线 ≥68 / 离场线 &lt;56）</div>
      <div class="muted" style="font-size:11.5px">${sc && sc.trade_date ? `评分日 ${escHtml(sc.trade_date)}` : ""}</div>
    </div>
    ${hasBd ? `<div class="score-bars-grid">
      ${bar("宏观底风", bd.s_macro, 30, "")}
      ${bar("行业景气", bd.s_meso, 22, "fill-meso")}
      ${bar("个股进攻", bd.s_spear, 27, "fill-spear")}
      ${bar("个股防守", bd.s_shield, 21, "fill-shield")}
    </div>` : ""}
    <div>
      <div class="mini-section-title">核心打分因子实测值与入场防线</div>
      <div class="factor-strip">
        ${chips.map(([name, w, val]) => `
          <div class="fac-chip">
            <div class="fk"><span>${name}</span><span>${w}</span></div>
            <div class="fv">${val}</div>
          </div>`).join("")}
      </div>
    </div>`;
}

async function openStockModal(code, anchorDate = "") {
  const modal = document.getElementById("stockModal");
  modal.classList.remove("hidden");
  document.getElementById("smTitle").textContent = `加载 ${code} 中...`;
  document.getElementById("smSubtitle").textContent = "";
  document.getElementById("smQuickActionSlot").innerHTML = "";
  document.getElementById("smAssessBanner").classList.add("hidden");
  document.getElementById("smScoreBreakdown").classList.add("hidden");
  document.getElementById("klineHoverReadout").textContent = "加载中...";

  try {
    const url = `/api/stock?code=${encodeURIComponent(code)}${anchorDate ? `&anchor_date=${encodeURIComponent(anchorDate)}` : ""}`;
    const [d, sc] = await Promise.all([
      apiGet(url),
      apiGet(`/api/stock/score?code=${encodeURIComponent(code)}`).catch(() => null),
    ]);
    const effScore = (sc && sc.score != null) ? sc : (d.score_info || null);
    document.getElementById("smTitle").textContent = `${d.code_name} · ${d.code} (${LABEL_BOARD[d.board] || d.board || "-"})`;
    document.getElementById("smSubtitle").textContent = `行业：${(d.factor_snapshot || {}).industry_name || (effScore && effScore.industry_name) || "-"} · 最新收：${d.latest_close_raw != null ? `¥${fmtNum(d.latest_close_raw)}` : "-"}`;

    // Contextual header actions
    const actSlot = document.getElementById("smQuickActionSlot");
    const readyBtn = !(sc && sc.is_in_ready)
      ? `<button class="btn btn-ghost btn-xs" onclick="addManualReadyDirect('${escHtml(d.code)}','${escHtml(d.code_name)}')">+ 加待买</button>`
      : "";
    const tradeBtn = d.is_held
      ? `<button class="btn btn-danger btn-xs" onclick="closeStockModal();openTradeModal({action:'SELL',code:'${escHtml(d.code)}',name:'${escHtml(d.code_name)}',price:${d.latest_close_raw || 0}})">记卖出</button>`
      : `<button class="btn btn-primary btn-xs" onclick="closeStockModal();openTradeModal({action:'BUY',code:'${escHtml(d.code)}',name:'${escHtml(d.code_name)}',price:${d.latest_close_raw || 0}})">+ 记买入</button>`;
    actSlot.innerHTML = `${readyBtn} ${tradeBtn}`;

    // Objective score & risk banner
    if (effScore && effScore.score != null) {
      const bEl = document.getElementById("smAssessBanner");
      bEl.classList.remove("hidden");
      const scCls = effScore.score >= 68 ? "badge-primary" : effScore.score >= 56 ? "badge-warn" : "badge-danger";
      bEl.innerHTML = `
        <div class="score-assess-head">
          <div><span class="badge ${scCls}">客观评分 ${fmtNum(effScore.score, 1)} 分</span> ${effScore.open_guard_low_raw ? `<span class="muted" style="margin-left:8px">参考开盘 ¥${fmtNum(effScore.open_guard_low_raw)}~¥${fmtNum(effScore.open_guard_high_raw)}</span>` : ""} ${effScore.est_stop_price_raw ? `<span class="muted" style="margin-left:8px">止损参考 ¥${fmtNum(effScore.est_stop_price_raw)}</span>` : ""}</div>
        </div>
        ${(effScore.risk_warnings || []).length ? `<div class="risk-tags">${effScore.risk_warnings.map((r) => `<span class="risk-tag">⚠ ${escHtml(r)}</span>`).join("")}</div>` : ""}
        <div class="muted" style="font-size:12px">建议：${escHtml(effScore.advice || "")}</div>`;
    }
    renderStockScoreBreakdown(effScore, d.factor_snapshot);

    STATE.klineState = { candles: d.candles || [], poolRecs: d.pool_records || [], trades: d.trades || [] };
    drawKlineChart(STATE.klineState.candles, STATE.klineState.poolRecs, STATE.klineState.trades, -1);

    const pBox = document.getElementById("smPoolTable");
    pBox.innerHTML = !(d.pool_records || []).length
      ? `<div class="empty">无记录</div>`
      : `<table><thead><tr><th>日期</th><th>池</th><th>状态</th><th class="num">10日</th><th class="num">20日</th></tr></thead><tbody>
          ${d.pool_records.slice(-15).reverse().map((r) => `<tr><td>${escHtml(r.enter_date)}</td><td>${LABEL_STATUS[r.pool_type] || r.pool_type}</td><td>${statusBadge(r.action_taken)}</td>
            <td class="num ${clsRet(r.ret_10d)}">${fmtPct(r.ret_10d)}</td><td class="num ${clsRet(r.ret_20d)}">${fmtPct(r.ret_20d)}</td></tr>`).join("")}
        </tbody></table>`;

    const tBox = document.getElementById("smTradeShadowTable");
    const trHtml = (d.trades || []).map((t) =>
      `<tr><td>${escHtml(t.entry_date)}→${escHtml(t.exit_date)}</td><td class="num ${clsRet(t.net_ret)}">${fmtPct(t.net_ret)}</td><td>${humanExit(t.exit_reason)}</td></tr>`
    ).join("");
    tBox.innerHTML = !trHtml
      ? `<div class="empty">暂无实盘交割</div>`
      : `<table><thead><tr><th>区间</th><th class="num">净收益</th><th>原因</th></tr></thead><tbody>${trHtml}</tbody></table>`;
  } catch (err) {
    document.getElementById("smTitle").textContent = `加载失败: ${err.message}`;
  }
}

function closeStockModal() {
  document.getElementById("stockModal").classList.add("hidden");
}

function drawKlineChart(candles, poolRecs, trades, hoverIdx = -1) {
  const canvas = document.getElementById("klineCanvas");
  if (!canvas) return;
  const { ctx, W, H } = setupHiDpiCanvas(canvas, 900, 320);
  const C = getCanvasColors();

  if (!candles || !candles.length) {
    ctx.fillStyle = C.text; ctx.font = "13px sans-serif";
    ctx.fillText("暂无日线数据", 24, H / 2);
    return;
  }

  const pad = { l: 54, r: 18, t: 26, b: 26 };
  const priceH = (H - pad.t - pad.b) * 0.76;
  const volTop = pad.t + priceH + 10;
  const volH = H - pad.b - volTop;
  const pw = W - pad.l - pad.r;

  const lows = candles.map((c) => c.l), highs = candles.map((c) => c.h);
  const minP = Math.min(...lows) * 0.97, maxP = Math.max(...highs) * 1.03;
  const maxAmt = Math.max(...candles.map((c) => c.amount || 0), 1);
  const stepX = pw / candles.length;
  const xAt = (i) => pad.l + (i + 0.5) * stepX;
  const yAt = (p) => pad.t + priceH - ((p - minP) / Math.max(1e-6, maxP - minP)) * priceH;

  const markers = {};
  poolRecs.forEach((r) => { markers[r.enter_date] = r.pool_type === "READY_BUY" ? { lbl: "待买", col: "#f59e0b" } : { lbl: "观察", col: "#60a5fa" }; });
  trades.forEach((t) => {
    markers[t.entry_date] = { lbl: "买", col: C.up };
    markers[t.exit_date] = { lbl: "卖", col: C.down };
  });

  ctx.strokeStyle = C.grid; ctx.fillStyle = C.text; ctx.font = "11px ui-monospace, monospace";
  for (let k = 0; k <= 3; k++) {
    const pv = minP + (k / 3) * (maxP - minP);
    const y = yAt(pv);
    ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(W - pad.r, y); ctx.stroke();
    ctx.fillText(pv.toFixed(2), 6, y + 4);
  }

  const cw = Math.max(2.2, stepX * 0.64);
  let lastMarkerX = -999;
  let markerRowToggle = 0;
  candles.forEach((c, i) => {
    const x = xAt(i);
    const col = c.c >= c.o ? C.up : C.down;
    ctx.strokeStyle = col; ctx.fillStyle = col; ctx.lineWidth = 1.2;
    ctx.beginPath(); ctx.moveTo(x, yAt(c.h)); ctx.lineTo(x, yAt(c.l)); ctx.stroke();
    const y1 = yAt(Math.max(c.o, c.c)), y2 = yAt(Math.min(c.o, c.c));
    ctx.fillRect(x - cw / 2, y1, cw, Math.max(1.2, y2 - y1));

    const vh = ((c.amount || 0) / maxAmt) * volH;
    ctx.globalAlpha = 0.5;
    ctx.fillRect(x - cw / 2, volTop + volH - vh, cw, vh);
    ctx.globalAlpha = 1.0;

    if (markers[c.date]) {
      const m = markers[c.date];
      ctx.strokeStyle = m.col; ctx.setLineDash([3, 3]);
      ctx.beginPath(); ctx.moveTo(x, pad.t); ctx.lineTo(x, pad.t + priceH); ctx.stroke();
      ctx.setLineDash([]);
      if (x - lastMarkerX < 34) markerRowToggle = 1 - markerRowToggle;
      else markerRowToggle = 0;
      lastMarkerX = x;
      const lblY = markerRowToggle === 0 ? (pad.t - 8) : (pad.t + 11);
      ctx.fillStyle = m.col; ctx.font = "bold 11px sans-serif";
      ctx.textAlign = "center";
      ctx.fillText(m.lbl, Math.min(W - pad.r - 14, Math.max(pad.l + 14, x)), lblY);
      ctx.textAlign = "left";
    }
  });

  ctx.strokeStyle = "#f59e0b"; ctx.lineWidth = 1.5; ctx.beginPath();
  let maStarted = false;
  candles.forEach((c, i) => {
    if (c.ma20 == null) return;
    if (!maStarted) { ctx.moveTo(xAt(i), yAt(c.ma20)); maStarted = true; }
    else ctx.lineTo(xAt(i), yAt(c.ma20));
  });
  ctx.stroke();

  ctx.fillStyle = C.text; ctx.font = "10.5px ui-monospace, monospace";
  const kTicks = [0, Math.floor(candles.length / 2), candles.length - 1];
  kTicks.forEach((ti, idx) => {
    if (!candles[ti]) return;
    ctx.textAlign = idx === 0 ? "left" : idx === kTicks.length - 1 ? "right" : "center";
    const tx = idx === 0 ? pad.l : idx === kTicks.length - 1 ? (W - pad.r) : xAt(ti);
    ctx.fillText(candles[ti].date, tx, H - 6);
  });
  ctx.textAlign = "left";

  const readout = document.getElementById("klineHoverReadout");
  const idx = hoverIdx >= 0 && hoverIdx < candles.length ? hoverIdx : candles.length - 1;
  const cur = candles[idx];
  if (hoverIdx >= 0 && hoverIdx < candles.length) {
    const hx = xAt(hoverIdx), hy = yAt(cur.c);
    ctx.strokeStyle = C.crosshair; ctx.lineWidth = 1; ctx.setLineDash([3, 3]);
    ctx.beginPath(); ctx.moveTo(hx, pad.t); ctx.lineTo(hx, H - pad.b); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(pad.l, hy); ctx.lineTo(W - pad.r, hy); ctx.stroke();
    ctx.setLineDash([]);
  }
  if (readout && cur) {
    const amtYi = cur.amount != null ? `${(cur.amount / 1e8).toFixed(2)}亿` : "-";
    readout.innerHTML = `<b>${cur.date}</b> · 开 ${fmtNum(cur.o)} · 高 ${fmtNum(cur.h)} · 低 ${fmtNum(cur.l)} · 收 <b>${fmtNum(cur.c)}</b> (<span class="${clsRet(cur.pct_chg)}">${fmtPctRaw(cur.pct_chg)}</span>) · MA20 ${fmtNum(cur.ma20)} · 换手 ${fmtNum(cur.turn)}% · 成交 ${amtYi}`;
  }
}

function bindKlineHover() {
  const canvas = document.getElementById("klineCanvas");
  if (!canvas) return;
  canvas.addEventListener("mousemove", (e) => {
    const ks = STATE.klineState;
    if (!ks || !ks.candles.length) return;
    const rect = canvas.getBoundingClientRect();
    const relX = ((e.clientX - rect.left) / rect.width) * 900;
    const idx = Math.max(0, Math.min(ks.candles.length - 1, Math.floor(((relX - 54) / (900 - 54 - 18)) * ks.candles.length)));
    drawKlineChart(ks.candles, ks.poolRecs, ks.trades, idx);
  });
  canvas.addEventListener("mouseleave", () => {
    const ks = STATE.klineState;
    if (ks && ks.candles.length) drawKlineChart(ks.candles, ks.poolRecs, ks.trades, -1);
  });
}

// =========================================================================
// SEARCH AUTOCOMPLETE (TOPBAR + TRADE MODAL)
// =========================================================================
function hideSearchDropdown() {
  document.getElementById("searchDropdown").classList.add("hidden");
  STATE.searchActiveIdx = -1;
}

function renderSearchDropdown(items) {
  const dd = document.getElementById("searchDropdown");
  STATE.searchItems = items || [];
  STATE.searchActiveIdx = -1;
  if (!STATE.searchItems.length) { dd.classList.add("hidden"); return; }
  dd.innerHTML = STATE.searchItems.map((it, idx) => `
    <div class="search-item" data-idx="${idx}" onclick="selectSearchItem(${idx})">
      <div><b>${escHtml(it.code_name)}</b> <span class="muted" style="font-size:11.5px;margin-left:6px">${LABEL_BOARD[it.board] || ""}</span></div>
      <span class="search-item-code">${escHtml(it.code)}</span>
    </div>`).join("");
  dd.classList.remove("hidden");
}

function selectSearchItem(idx) {
  const it = STATE.searchItems[idx];
  if (!it) return;
  document.getElementById("stockSearchInput").value = `${it.code_name} (${it.code})`;
  hideSearchDropdown();
  openStockModal(it.code);
}

function selectModalSearchItem(idx) {
  const it = STATE.tmSearchItems[idx];
  if (!it) return;
  STATE.tmSelectedCode = it.code;
  STATE.tmSelectedName = it.code_name;
  document.getElementById("tmCode").value = `${it.code_name} (${it.code})`;
  document.getElementById("tmSearchDropdown").classList.add("hidden");
  document.getElementById("tmPrice").value = "";
  document.getElementById("tmShares").value = "";
  document.getElementById("tmBudget").value = "";
  fetchModalStockScore(it.code, true);
}

// =========================================================================
// BASE CAPITAL MODAL & NAVIGATION
// =========================================================================
function openProfileModal() {
  const prof = (STATE.today && STATE.today.account_profile) || { base_capital: 100000 };
  document.getElementById("pfBaseCap").value = Math.round(Number(prof.base_capital || 100000));
  document.getElementById("profileModal").classList.remove("hidden");
}

function closeProfileModal() {
  document.getElementById("profileModal").classList.add("hidden");
}

// =========================================================================
// EDIT EXISTING HOLDING MODAL (CORRECTION & MISTAKEN-ENTRY DELETE)
// =========================================================================
let _ehHolding = null;

function openEditHoldingModal(code) {
  const h = findCurrentHolding(code);
  if (!h) { showToast(`未找到持仓 ${code}`); return; }
  _ehHolding = h;
  document.getElementById("ehHeading").textContent = `修改持仓 · ${h.code_name || h.code}`;
  document.getElementById("ehSub").textContent = `${h.code} · ${h.industry_name || "-"} · 最新价 ${h.latest_close_raw != null ? `¥${fmtNum(h.latest_close_raw)}` : "-"}`;
  const initPx = h.entry_price_raw != null ? Number(h.entry_price_raw) : 0;
  const initSh = Number(h.real_shares || 0) > 0 ? Math.round(Number(h.real_shares)) : (initPx > 0 ? Math.max(100, Math.round(Number(h.cost_basis || 0) / initPx / 100) * 100) : 100);
  const initCost = Number(h.cost_basis || 0) > 0 ? Number(h.cost_basis) : Math.round(initPx * initSh);
  document.getElementById("ehPrice").value = initPx > 0 ? initPx.toFixed(2) : "";
  document.getElementById("ehShares").value = initSh > 0 ? String(initSh) : "";
  document.getElementById("ehCost").value = initCost > 0 ? initCost.toFixed(2).replace(/\.00$/, "") : "";
  document.getElementById("ehDate").value = h.entry_date || "";
  document.getElementById("ehOrigin").value = (h.origin === "SYSTEM" ? "SYSTEM" : "MANUAL");
  document.getElementById("editHoldingModal").classList.remove("hidden");
  updateEditHoldingPreview();
}

function closeEditHoldingModal() {
  document.getElementById("editHoldingModal").classList.add("hidden");
  _ehHolding = null;
}

function stepEditHoldingShares(delta) {
  const cur = Number(document.getElementById("ehShares").value || 0);
  const next = Math.max(100, Math.round((cur + delta) / 100) * 100);
  document.getElementById("ehShares").value = String(next);
  syncEditHoldingCost();
  updateEditHoldingPreview();
}

function syncEditHoldingCost() {
  const px = Number(document.getElementById("ehPrice").value || 0);
  const sh = Number(document.getElementById("ehShares").value || 0);
  if (px > 0 && sh > 0) {
    document.getElementById("ehCost").value = String(Math.round(px * sh * 100) / 100);
  }
}

function updateEditHoldingPreview() {
  const box = document.getElementById("ehPreviewBox");
  const px = Number(document.getElementById("ehPrice").value || 0);
  const sh = Number(document.getElementById("ehShares").value || 0);
  const cost = Number(document.getElementById("ehCost").value || 0) || (px * sh);
  const hint = document.getElementById("ehLotsHint");
  if (hint) hint.textContent = sh > 0 ? `(${(sh / 100).toFixed(sh % 100 === 0 ? 0 : 1)} 手)` : "";
  if (px <= 0 || sh <= 0) {
    box.textContent = "请填写大于 0 的成本价与持股数";
    return;
  }
  const latest = _ehHolding && _ehHolding.latest_close_raw ? Number(_ehHolding.latest_close_raw) : null;
  let pnlHtml = "";
  if (latest && latest > 0) {
    const mv = latest * sh;
    const pnl = mv - cost;
    const ret = pnl / Math.max(1e-6, cost);
    pnlHtml = ` · 按最新价估算浮盈 <span class="${clsRet(ret)}">${fmtPct(ret)} (${pnl >= 0 ? "+" : ""}${Math.round(pnl)}元)</span>`;
  }
  box.innerHTML = `修正为 <b>${sh.toLocaleString()} 股（${(sh / 100).toFixed(sh % 100 === 0 ? 0 : 1)} 手）</b> @ ¥${fmtNum(px)} · 投入 <b>${fmtMoney(cost)}</b>${pnlHtml}`;
}

async function saveEditHoldingModal() {
  if (!_ehHolding) return;
  const price = Number(document.getElementById("ehPrice").value || 0);
  const shares = Number(document.getElementById("ehShares").value || 0);
  const cost_basis = Number(document.getElementById("ehCost").value || 0);
  const entry_date = document.getElementById("ehDate").value.trim();
  const origin = document.getElementById("ehOrigin").value;
  if (price <= 0 || shares <= 0) { showToast("成本价和持股数必须大于 0"); return; }
  try {
    const res = await apiPost("/api/portfolio/holding", {
      action: "UPDATE",
      code: _ehHolding.code,
      code_name: _ehHolding.code_name,
      price,
      shares,
      cost_basis: cost_basis > 0 ? cost_basis : undefined,
      entry_date: entry_date || undefined,
      origin,
    });
    showToast(res.message || "持仓已修改");
    closeEditHoldingModal();
    await refreshAll(true);
  } catch (err) {
    showToast(`修改失败：${err.message}`);
  }
}

async function deleteEditHoldingModal() {
  if (!_ehHolding) return;
  const name = _ehHolding.code_name || _ehHolding.code;
  if (!window.confirm(`确认删除误录持仓「${name}」？\n删除后不会计入已平仓交割单与历史盈亏。`)) return;
  try {
    const res = await apiPost("/api/portfolio/holding", {
      action: "DELETE",
      code: _ehHolding.code,
    });
    showToast(res.message || "已删除持仓");
    closeEditHoldingModal();
    await refreshAll(true);
  } catch (err) {
    showToast(`删除失败：${err.message}`);
  }
}

async function saveProfileModal() {
  const base_capital = Number(document.getElementById("pfBaseCap").value || 0);
  if (base_capital <= 0) { showToast("基准仓位必须大于 0"); return; }
  try {
    const res = await apiPost("/api/account/profile", {
      base_capital,
      default_trade_amount: Math.round(base_capital / 5),
    });
    showToast(res.message || "基准已更新");
    closeProfileModal();
    await refreshAll(true);
  } catch (err) {
    showToast(`保存失败：${err.message}`);
  }
}

function switchMainTab(tabId) {
  document.querySelectorAll(".tab").forEach((b) => b.classList.toggle("active", b.dataset.tab === tabId));
  document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${tabId}`));
  if (tabId === "today") loadToday();
  else if (tabId === "holdings") loadHoldings();
  else if (tabId === "pools") loadPools();
  else if (tabId === "tools") { loadOverview(); loadJobs(); }
}

async function refreshAll(silent = false) {
  await Promise.all([loadToday(), loadHoldings(), loadPools(), loadOverview()]);
  if (!silent) showToast("数据已刷新");
}

// =========================================================================
// INIT
// =========================================================================
document.addEventListener("DOMContentLoaded", () => {
  initTheme();

  document.getElementById("tabBar").addEventListener("click", (e) => {
    const btn = e.target.closest(".tab");
    if (btn) switchMainTab(btn.dataset.tab);
  });

  document.querySelectorAll(".subtab").forEach((btn) => {
    btn.addEventListener("click", () => {
      const parent = btn.closest(".tab-panel");
      parent.querySelectorAll(".subtab").forEach((b) => b.classList.toggle("active", b === btn));
      parent.querySelectorAll(".subpanel").forEach((p) => p.classList.toggle("active", p.id === btn.dataset.sub));
      if (btn.dataset.sub === "tools-ops") loadJobs();
      if (btn.dataset.sub === "tools-perf") loadOverview();
      if (btn.dataset.sub === "tools-strategy") loadStrategies();
      if (btn.dataset.sub === "tools-factors") loadFactorHealth();
    });
  });

  document.getElementById("oneClickRefreshBtn").addEventListener("click", () => runBgJob("daily_refresh", {}));
  document.getElementById("quickTradeTopBtn").addEventListener("click", () => openTradeModal({ action: "BUY" }));
  document.getElementById("themeToggleBtn").addEventListener("click", toggleTheme);

  document.getElementById("jobLogToggleBtn").addEventListener("click", () => {
    const log = document.getElementById("jobBannerLog");
    const isHidden = log.classList.toggle("hidden");
    document.getElementById("jobLogToggleBtn").textContent = isHidden ? "日志" : "收起";
  });
  document.getElementById("jobBannerDismissBtn").addEventListener("click", async () => {
    const d = await apiGet("/api/jobs");
    if (d.jobs && d.jobs[0]) STATE.dismissedJobId = d.jobs[0].id;
    document.getElementById("globalJobBar").classList.add("hidden");
  });

  document.getElementById("onlyEligibleBuyChk").addEventListener("change", renderTodayBuyCards);

  // Topbar search
  const sInput = document.getElementById("stockSearchInput");
  sInput.addEventListener("input", () => {
    clearTimeout(STATE.searchTimer);
    const q = sInput.value.trim();
    if (!q) { hideSearchDropdown(); return; }
    STATE.searchTimer = setTimeout(async () => {
      try {
        const res = await apiGet(`/api/stock/search?q=${encodeURIComponent(q)}&limit=8`);
        if (sInput.value.trim() !== q) return;
        renderSearchDropdown(res.items || []);
      } catch { hideSearchDropdown(); }
    }, 180);
  });
  sInput.addEventListener("keydown", (e) => {
    const dd = document.getElementById("searchDropdown");
    const open = !dd.classList.contains("hidden") && STATE.searchItems.length > 0;
    if (e.key === "ArrowDown" && open) {
      e.preventDefault();
      STATE.searchActiveIdx = (STATE.searchActiveIdx + 1) % STATE.searchItems.length;
      dd.querySelectorAll(".search-item").forEach((el, i) => el.classList.toggle("active", i === STATE.searchActiveIdx));
    } else if (e.key === "ArrowUp" && open) {
      e.preventDefault();
      STATE.searchActiveIdx = (STATE.searchActiveIdx - 1 + STATE.searchItems.length) % STATE.searchItems.length;
      dd.querySelectorAll(".search-item").forEach((el, i) => el.classList.toggle("active", i === STATE.searchActiveIdx));
    } else if (e.key === "Enter") {
      if (open && STATE.searchActiveIdx >= 0) selectSearchItem(STATE.searchActiveIdx);
      else {
        const q = sInput.value.trim();
        if (q) { hideSearchDropdown(); openStockModal(q.replace(/.*\(([^)]+)\)$/, "$1")); }
      }
    } else if (e.key === "Escape") hideSearchDropdown();
  });
  document.getElementById("stockSearchBtn").addEventListener("click", () => {
    const q = sInput.value.trim();
    if (q) { hideSearchDropdown(); openStockModal(q.replace(/.*\(([^)]+)\)$/, "$1")); }
  });

  // Modal stock search autocomplete + live score
  const tmCodeInput = document.getElementById("tmCode");
  tmCodeInput.addEventListener("input", () => {
    clearTimeout(STATE.tmSearchTimer);
    const q = tmCodeInput.value.trim();
    const dd = document.getElementById("tmSearchDropdown");
    if (!q) { dd.classList.add("hidden"); document.getElementById("tmScoreCard").classList.add("hidden"); return; }
    STATE.tmSearchTimer = setTimeout(async () => {
      try {
        const res = await apiGet(`/api/stock/search?q=${encodeURIComponent(q)}&limit=6`);
        if (tmCodeInput.value.trim() !== q) return;
        STATE.tmSearchItems = res.items || [];
        if (!STATE.tmSearchItems.length) { dd.classList.add("hidden"); return; }
        dd.innerHTML = STATE.tmSearchItems.map((it, i) => `
          <div class="search-item" onclick="selectModalSearchItem(${i})">
            <div><b>${escHtml(it.code_name)}</b> <span class="muted" style="font-size:11px">${LABEL_BOARD[it.board] || ""}</span></div>
            <span class="search-item-code">${escHtml(it.code)}</span>
          </div>`).join("");
        dd.classList.remove("hidden");
      } catch { dd.classList.add("hidden"); }
    }, 180);
  });

  document.addEventListener("click", (e) => {
    if (!e.target.closest(".search-wrap")) hideSearchDropdown();
    if (!e.target.closest("#tmCode") && !e.target.closest("#tmSearchDropdown")) {
      document.getElementById("tmSearchDropdown").classList.add("hidden");
    }
  });

  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      closeStockModal();
      closeTradeModal();
      closeProfileModal();
      closeEditHoldingModal();
      hideSearchDropdown();
    } else if (e.key === "/" && !["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement.tagName)) {
      e.preventDefault();
      sInput.focus();
      sInput.select();
    }
  });

  document.getElementById("tradesFilterInput").addEventListener("input", renderTradesTable);
  document.getElementById("auditPoolTypeSelect").addEventListener("change", () => {
    syncAuditActionOptions();
    renderAuditHistory();
  });
  document.getElementById("auditActionFilter").addEventListener("change", renderAuditHistory);
  document.getElementById("pfSaveBtn").addEventListener("click", saveProfileModal);

  // Trade modal 3-mode + two-way shares <-> budget sync
  document.querySelectorAll("#tmActionSeg .seg-btn").forEach((b) => {
    b.addEventListener("click", () => setTradeModalAction(b.dataset.act));
  });
  document.getElementById("tmPrice").addEventListener("input", () => {
    if (_tmAction === "BUY") {
      if (Number(document.getElementById("tmShares").value || 0) > 0) syncBudgetFromShares();
      else suggestLotsForPrice();
      renderTradeBudgetPresets();
    }
    updateTradePreview();
  });
  document.getElementById("tmShares").addEventListener("input", () => {
    syncBudgetFromShares();
    updateTradePreview();
  });
  document.getElementById("tmBudget").addEventListener("input", () => {
    syncSharesFromBudget();
    updateTradePreview();
  });
  document.getElementById("tmSubmitBtn").addEventListener("click", submitTradeModal);

  document.getElementById("ehPrice").addEventListener("input", () => {
    syncEditHoldingCost();
    updateEditHoldingPreview();
  });
  document.getElementById("ehShares").addEventListener("input", () => {
    syncEditHoldingCost();
    updateEditHoldingPreview();
  });
  document.getElementById("ehCost").addEventListener("input", updateEditHoldingPreview);
  document.getElementById("ehSaveBtn").addEventListener("click", saveEditHoldingModal);
  document.getElementById("ehDeleteBtn").addEventListener("click", deleteEditHoldingModal);

  bindEquityHover();
  bindKlineHover();

  loadToday();
});
