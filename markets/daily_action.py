"""Today's action for a holding (PROJECT_PLAN Q.13, 2026-10-31): the three layers in one line.

Layer 1 says whether there is a tested edge (the earnings pulse on report nights; the advisor's
plans only when they pass its significance gate), layer 2 (risk_rules) what the portfolio can take,
layer 3 the limits. Most days the answer is Hold: an action appears only when a rule or a tested
signal calls for one, and each says which.

  earnings  the stock reports tonight or before tomorrow's open: the pulse watch runs, no buys
  trim      the holding is above the symbol cap (or chosen by the risk plan for cluster/cash/budget):
            sell the excess into a rebound, in two limits at +1.5 and +2 x ATR above the price,
            good for up to 15 sessions (truncated before any imminent earnings report). How often such
            limits were reached after a recent drop of >= 2 x ATR depends on its cause (REBOUND):
            39% / 28% after an earnings drop of >= 4 x ATR, 65% / 54% after a drop with no report.
  add       a buy every rule of the gate allows (cash, caps, spacing, stabilised, non-panic)
  hold      nothing to do; what blocks a buy is listed

By default covers all followed holdings (or DAILY_ACTION_SYMBOLS env override). Each answer is kept
(daily_actions) so it can be scored against doing nothing via scorecard().
"""

import inspect
import json
import math
import os
import re
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional
from zoneinfo import ZoneInfo

from . import analysts, lot_advisor, optimizer, risk_budget, risk_rules
from . import portfolio as pf
from .config import DB_PATH

DROP_CAUSES_FILE = Path(os.getenv("ADVICE_FILE", "/Volumes/Data4T/daily_advice/latest.json"))

NY = ZoneInfo("America/New_York")
_RAW_ENV_SYMBOLS = os.getenv("DAILY_ACTION_SYMBOLS", "").strip()
SYMBOLS = [s.strip().upper() for s in _RAW_ENV_SYMBOLS.split(",") if s.strip()]
TRIM_STEPS_ATR = (1.5, 2.0)
# % of >= 2 x ATR drops whose high reached +1.5 / +2 x ATR within 15 sessions, by what caused the drop,
# and the close 15 sessions later against the next open when +1.5 was not reached (102 stocks,
# 2016-2026, 2,455 drops; quant_data research/models/drop_rebound.py, 2026-11-02).
REBOUND = {
    "earnings_big": {"label": "an earnings drop of >= 4 x ATR", "label_zh": "≥ 4 倍 ATR 的财报下跌", "n": 193, 1.5: 39, 2.0: 28, "unfilled": -4.6},
    "earnings": {"label": "an earnings drop", "label_zh": "财报下跌", "n": 509, 1.5: 50, 2.0: 36, "unfilled": -4.3},
    "other": {"label": "a drop without an earnings report", "label_zh": "非财报下跌", "n": 1753, 1.5: 65, 2.0: 54, "unfilled": -6.3},
}
VALID_SESSIONS = 15


def drop_cause(drop: Optional[Dict[str, Any]]) -> Optional[str]:
    if not drop or drop.get("earnings") is None:      # no recent large drop, or no calendar to tell its cause
        return None
    if drop.get("earnings"):
        return "earnings_big" if (drop.get("drop_atr") or 0) >= 4 else "earnings"
    return "other"


CACHE_SECONDS = 600
_cache: Dict[str, Any] = {"at": 0.0, "out": None}


def invalidate_cache() -> None:
    """Clear the cached daily-action response immediately after a portfolio/cash/settings change."""
    _cache.update(at=0.0, out=None)


EVIDENCE_ZH = {
    "rule (symbol cap)": "规则（单只上限）",
    "reach rates by drop cause": "按下跌原因的成交率",
    "risk plan": "风险计划",
    "loss budget (report night)": "风险预算（财报夜）",
    "rule (report night)": "规则（财报夜）",
    "rule": "规则",
    "default": "默认",
}

ACTION_LABELS = {
    "hold": {"en": "Hold", "zh": "持有"},
    "trim": {"en": "Trim", "zh": "减仓"},
    "add": {"en": "Add", "zh": "加仓"},
    "earnings": {"en": "Earnings", "zh": "财报"},
    "watch": {"en": "Watch", "zh": "观察"},
}
LABELS = {
    "blocked": {"en": "Buying is blocked", "zh": "买入被拦截"},
    "basis": {"en": "Basis", "zh": "依据"},
    "more": {"en": "More", "zh": "更多细节"},
    "less": {"en": "Less", "zh": "收起"},
    "analysts": {"en": "Wall Street (7d)", "zh": "华尔街评级（近 7 天）"},
}


def _evidence_zh(en: str) -> str:
    return " + ".join(EVIDENCE_ZH.get(p.strip(), p.strip()) for p in en.split(" + "))


def _target_symbols(st: Dict[str, Any]) -> List[str]:
    if SYMBOLS:
        return list(SYMBOLS)
    return [h["symbol"] for h in pf.followed(st)]


def decide(
    sym: str,
    holding: Dict[str, Any],
    ex: Dict[str, Any],
    advice: Dict[str, Any],
    plan: Optional[Dict[str, Any]] = None,
    market: Optional[Dict[str, Any]] = None,
    implied_fn: Optional[Callable] = None,
    settings: Optional[Dict[str, Any]] = None,
    path: Optional[Path] = None,
    analyst_alerts: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """One holding's action from its position, the portfolio's exposure and the Q.10 analysis."""
    stats = advice.get("stats") or {}
    price = float((holding.get("quote") or {}).get("price") or 0.0) or None
    atr = float(stats.get("atr14") or 0.0) or None
    qty = float(holding.get("quantity") or 0.0)
    cats = advice.get("catalysts_7d") or []
    events = [c for c in cats if c.get("impact") == "high"]
    reports = [c for c in cats if c.get("bucket") == "direct" and c.get("category") == "earnings" and c.get("days_away", 9) <= 1]
    weight = ex["weights"].get(sym, 0.0)

    sym_cap = float(ex.get("max_symbol_pct", (settings or {}).get("max_symbol_pct", risk_rules.MAX_SYMBOL_PCT)))
    cls_cap = float(ex.get("max_cluster_pct", (settings or {}).get("max_cluster_pct", risk_rules.MAX_CLUSTER_PCT)))
    min_cash = float(ex.get("min_cash_pct", (settings or {}).get("min_cash_pct", risk_rules.MIN_CASH_PCT)))
    budget_pct = float((settings or {}).get("budget_pct", (plan or {}).get("budget_pct", risk_budget.BUDGET_PCT)))

    out: Dict[str, Any] = {
        "symbol": sym, "price": price, "atr": atr, "weight_pct": weight, "cluster_pct": ex["cluster_pct"],
        "orders": [], "notes": [], "evidence": "", "blocks": [], "blocks_zh": [],
    }

    def note(en: str, zh: str, key: bool = True, section: Optional[str] = None) -> None:
        entry: Dict[str, Any] = {"en": en, "zh": zh, "key": key}
        if section:
            entry["section"] = section
        out["notes"].append(entry)

    panic = bool((market or {}).get("tighten_buys"))
    panic_en = ((market or {}).get("title") or {}).get("en") or (market or {}).get("label") or ""
    panic_zh = ((market or {}).get("title") or {}).get("zh") or (market or {}).get("label_zh") or ""

    # What a buy would meet, listed whatever the action (the user asks "can I average down?").
    if price:
        lowest = (advice.get("dip_guardrail") or {}).get("anchor_cost")
        probe = risk_rules.gate(
            {"symbol": sym, "side": "buy", "shares": 1, "limit": price},
            ex,
            held=qty,
            atr=atr,
            lowest_lot=lowest,
            stabilized=stats.get("stabilized"),
            event_7d=bool(events),
            market_panic=panic,
            panic_reason=panic_en,
            panic_reason_zh=panic_zh,
            settings=settings,
        )
        out["blocks"], out["blocks_zh"] = probe["notes"], probe.get("notes_zh") or probe["notes"]
        out["buy_allowed"] = probe["allowed"]

    budget = budget_pct / 100 * ex["total"]
    value = ex["mv"].get(sym, 0.0)
    upcoming = sorted((c for c in cats if c.get("bucket") == "direct" and c.get("category") == "earnings"),
                      key=lambda c: c.get("days_away", 9))
    night = None
    if upcoming and price:
        move = risk_budget.report_move(
            sym, _day(upcoming[0].get("date")), price, (atr / price * 100) if atr else None, implied_fn, path=path
        )
        npct = risk_budget.night_loss_pct(move["typical_pct"])
        if npct:
            night = {
                **move, "days_away": upcoming[0].get("days_away"), "loss_pct": npct,
                "loss_usd": round(value * npct / 100, 2), "keep_usd": round(budget / (npct / 100), 2),
            }
    out["event"] = night

    def finish(o):
        _context(sym, note, ex, plan, market, night, budget, budget_pct, cats)
        if analyst_alerts:
            o["analyst_alerts"] = analyst_alerts
            if analyst_alerts.get("summary_en"):
                note(
                    analyst_alerts["summary_en"],
                    analyst_alerts.get("summary_zh") or analyst_alerts["summary_en"],
                    key=True,
                    section="analysts",
                )
            if o.get("action") == "add" and analyst_alerts.get("caution_buy"):
                note(
                    "Caution on add: Tier-1 downgrade or multiple deep target cuts in the last 7 days",
                    "加仓谨慎提示：近 7 天出现一线大行降级或多家机构大幅下调目标价",
                    key=True,
                    section="analysts",
                )
        o["reasons"] = [n["en"] for n in o["notes"]]               # the English lines, as stored before 2026-11-02
        o["action_label"] = ACTION_LABELS.get(o.get("action", ""), {"en": o.get("action", ""), "zh": o.get("action", "")})
        o["labels"] = LABELS
        o["evidence_zh"] = _evidence_zh(o["evidence"])
        for od in o["orders"]:
            reach = od.get("hit_pct")
            od["text"] = {
                "en": f"Sell {od['shares']} @ ${od['limit']:.2f}"
                + (f" · reached {reach}% of the time" if reach is not None else "")
                + (" · before the report" if od.get("before_report") else "")
                + (f" · valid {od['valid_sessions']}d (cancel before earnings)" if od.get("cancel_before_report") else ""),
                "zh": f"卖 {od['shares']} 股 @ ${od['limit']:.2f}"
                + (f" · 历史成交率 {reach}%" if reach is not None else "")
                + (" · 财报前" if od.get("before_report") else "")
                + (f" · 有效期 {od['valid_sessions']} 日（财报前撤单）" if od.get("cancel_before_report") else ""),
            }
        return o

    if reports:
        out.update(action="earnings", headline="Reports tonight: no new buys",
                   headline_zh="今晚发财报：不新买", evidence="rule (report night)")
        if night and price and night["loss_usd"] > budget:
            n = min(int(math.floor(qty)), int(math.ceil((value - night["keep_usd"]) / price)))
            o = risk_rules.gate({"symbol": sym, "side": "sell", "shares": n, "limit": round(price, 2)}, ex, held=qty, settings=settings)
            if o["allowed"] and o["shares"] > 0:
                out["orders"] = [{**o, "atr_multiple": 0.0, "hit_pct": None, "valid_sessions": 1, "before_report": True}]
                out["headline"] = (f"Reports tonight: a bad night could lose ${night['loss_usd']:,.0f}, over the "
                                   f"${budget:,.0f} budget. Sell {o['shares']} at ${price:.2f} before the report")
                out["headline_zh"] = (f"今晚发财报：坏的一晚可能亏 ${night['loss_usd']:,.0f}，超出 ${budget:,.0f} 预算。"
                                      f"财报前以 ${price:.2f} 卖 {o['shares']} 股")
                out["evidence"] = "loss budget (report night) + rule (report night)"
        return finish(out)

    n_cap = risk_rules.trim_shares(qty, ex["mv"].get(sym, 0.0), ex["total"], cap_pct=sym_cap)
    planned = ((plan or {}).get("sell") or {}).get(sym) or {}
    n = max(n_cap, min(int(math.floor(qty)), planned.get("shares") or 0))   # the risk plan may sell more (cluster, cash, budget)
    if n > 0 and price and atr:
        cause = drop_cause(stats.get("big_drop"))
        rates = REBOUND.get(cause or "", {})
        steps = [math.ceil(n / 2), n // 2] if n > 1 else [n]

        cancel_before_report = bool(night and 1 <= (night.get("days_away") or 0) <= VALID_SESSIONS)
        eff_valid = max(1, int(night["days_away"]) - 1) if cancel_before_report else VALID_SESSIONS

        orders = []
        for k, sh in zip(TRIM_STEPS_ATR, steps):
            if sh <= 0:
                continue
            o = risk_rules.gate(
                {"symbol": sym, "side": "sell", "shares": sh, "limit": round(price + k * atr, 2)},
                ex, held=qty, settings=settings,
            )
            if o["allowed"]:
                orders.append({
                    **o,
                    "atr_multiple": k,
                    "hit_pct": rates.get(k),
                    "valid_sessions": eff_valid,
                    "cancel_before_report": cancel_before_report,
                })
        total_sh = sum(o["shares"] for o in orders)
        base_ev = "rule (symbol cap)" if n_cap > 0 else "risk plan"
        out.update(
            action="trim",
            orders=orders,
            drop_cause=cause,
            headline=f"Trim {total_sh} shares into a rebound: " + ", ".join(f"{o['shares']} @ ${o['limit']:.2f}" for o in orders),
            headline_zh=f"等反弹减仓 {total_sh} 股：" + "、".join(f"{o['shares']} 股 @ ${o['limit']:.2f}" for o in orders),
            evidence=f"{base_ev} + reach rates by drop cause" if cause else base_ev,
        )
        if n_cap > 0:
            note(f"{sym} is {weight:.1f}% of the portfolio, cap {sym_cap:g}% ({n_cap} shares over)",
                 f"{sym} 占组合 {weight:.1f}%，上限 {sym_cap:g}%（超出 {n_cap} 股）")
        else:
            note(
                f"{sym} is within the {sym_cap:g}% single-stock cap ({weight:.1f}%), selected by the risk plan to meet cluster/cash/loss-budget limits",
                f"{sym} 未超过单股 {sym_cap:g}% 上限（当前 {weight:.1f}%），因集群/现金/单日亏损预算限制由风控优化器选中减仓",
            )
        if cancel_before_report:
            note(
                f"{sym} reports in {night['days_away']} day(s): trim limits stay open for {eff_valid} session(s) and must be cancelled before the report",
                f"{sym} 将于 {night['days_away']} 天后发财报：减仓挂单有效期已截断为 {eff_valid} 个交易日，财报前未成交应撤单",
            )
        if planned.get("suggested_lots"):
            out["suggested_lots"] = planned["suggested_lots"]
            lot_str = ", ".join(
                f"#{l['buy_id']} (@${l['unit_cost']:.2f}×{l['open_qty']:g})" for l in planned["suggested_lots"][:3]
            )
            note(
                f"Suggested F23 profitable lots to harvest first: {lot_str}",
                f"建议优先平掉已盈利批次（F23）：{lot_str}",
                key=False,
            )
        if plan and plan.get("sell"):
            items = sorted(plan["sell"].items(), key=lambda kv: -kv[1]["usd"])
            parts = ", ".join(f"{s} ${r['usd']:,.0f}" for s, r in items)
            parts_zh = "、".join(f"{s} ${r['usd']:,.0f}" for s, r in items)
            vol = plan.get("vol_before_pct") is not None
            note(
                f"Risk plan: sell ${plan['total_usd']:,.0f} ({parts}) so chips stay under {cls_cap:g}%, cash over "
                f"{min_cash:g}% and a bad day within the budget"
                + (f"; volatility {plan['vol_before_pct']}% -> {plan['vol_after_pct']}% a year" if vol else ""),
                f"风险计划：共卖 ${plan['total_usd']:,.0f}（{parts_zh}），让芯片类低于 {cls_cap:g}%、"
                f"现金高于 {min_cash:g}%、坏日子亏损在预算内"
                + (f"；年化波动 {plan['vol_before_pct']}% → {plan['vol_after_pct']}%" if vol else ""),
            )
            note(
                "Beyond each stock's own excess, every dollar comes from the holding whose sale lowers the risk most "
                "(6-month covariance). No return forecast is used",
                "超出上限的部分之外，每一美元都从'卖掉后风险下降最多'的那只里出（近 6 个月协方差），不使用涨跌预测",
                key=False,
            )
            if "risk plan" not in out["evidence"]:
                out["evidence"] += " + risk plan"
        if cause:
            note(
                f"Limits at +1.5 / +2 x ATR: after {rates['label']} they were reached within {VALID_SESSIONS} sessions "
                f"{rates[1.5]}% / {rates[2.0]}% of the time",
                f"挂单在 +1.5 / +2 倍 ATR：历史上 {rates['label_zh']}之后，{VALID_SESSIONS} 天内成交率 {rates[1.5]}% / {rates[2.0]}%",
            )
            note(
                f"Unfilled, the close {VALID_SESSIONS} sessions later averaged {rates['unfilled']}% against selling at the next open "
                f"({rates['n']} cases, 102 stocks, 2016-2026)",
                f"没成交时，{VALID_SESSIONS} 天后的收盘价平均比次日开盘卖出低 {abs(rates['unfilled'])}%（{rates['n']} 例，102 只股票，2016–2026）",
                key=False,
            )
        elif stats.get("big_drop"):
            note("Limits at +1.5 / +2 x ATR. The calendar could not tell whether the last large drop was a report: no reach rate quoted",
                 "挂单在 +1.5 / +2 倍 ATR。无法判断最近的大跌是否由财报引起，不给成交率", key=False)
        else:
            note("Limits at +1.5 / +2 x ATR. No drop of >= 2 x ATR in the last 5 sessions: no measured reach rate applies",
                 "挂单在 +1.5 / +2 倍 ATR。最近 5 天没有 ≥ 2 倍 ATR 的下跌，没有可用的成交率", key=False)
        out["after"] = after = _after_sales(sym, orders, ex, price)
        extra = after["cluster_excess"] > 0
        note(
            f"If both fill: cash {after['cash_pct']:.1f}%, chips {after['cluster_pct']:.1f}%"
            + (f"; ${after['cluster_excess']:,.0f} more of chip names to sell for the cap" if extra else ""),
            f"两笔都成交后：现金 {after['cash_pct']:.1f}%，芯片类 {after['cluster_pct']:.1f}%"
            + (f"；还要再卖 ${after['cluster_excess']:,.0f} 芯片股才到上限" if extra else ""),
            key=False,
        )
        return finish(out)

    if out.get("buy_allowed"):
        caution = bool(analyst_alerts and analyst_alerts.get("caution_buy"))
        out.update(
            action="add",
            headline="A buy fits every rule; no tested signal sizes it"
            + ("; caution: major Wall Street downgrade/PT cuts in last 7d" if caution else ""),
            headline_zh="规则允许买入，但没有经过检验的信号来定数量"
            + ("；注意：近 7 天一线大行降级或密集下调目标价" if caution else ""),
            evidence="rule",
        )
        return finish(out)
    out.update(action="hold", headline="Hold: no rule or tested signal calls for an order",
               headline_zh="持有：没有规则或经过检验的信号要求下单", evidence="default")
    return finish(out)


def _day(s: Optional[str]) -> date:
    try:
        return date.fromisoformat(str(s)[:10])
    except ValueError:
        return datetime.now(NY).date()


def _context(
    sym: str,
    note: Callable,
    ex: Dict[str, Any],
    plan: Optional[Dict[str, Any]],
    market: Optional[Dict[str, Any]],
    night: Optional[Dict[str, Any]],
    budget: float,
    budget_pct: float,
    cats: List[Dict[str, Any]],
) -> None:
    """The loss budget, the next report and the market, under every action."""
    if plan and plan.get("bad_day_loss_before") is not None:
        b = plan["bad_day_loss_before"]
        over = b > budget and plan.get("bad_day_loss_after") is not None
        after_exec = plan.get("exec_bad_day_loss_after")
        exec_note = (
            f"（整股实盘执行约 ${after_exec:,.0f}）"
            if (over and after_exec is not None and abs(after_exec - plan["bad_day_loss_after"]) >= 1.0)
            else ""
        )
        exec_en = (
            f" (whole-share exec ~${after_exec:,.0f})"
            if (over and after_exec is not None and abs(after_exec - plan["bad_day_loss_after"]) >= 1.0)
            else ""
        )
        note(
            f"Loss budget {budget_pct:g}% (${budget:,.0f}): a 1-in-20 bad day would lose ${b:,.0f} ({b / ex['total'] * 100:.1f}%)"
            + (f"; after the plan's sales ${plan['bad_day_loss_after']:,.0f}{exec_en}" if over else ""),
            f"风险预算 {budget_pct:g}%（${budget:,.0f}）：坏的一天（20 天一遇）会亏 ${b:,.0f}（{b / ex['total'] * 100:.1f}%）"
            + (f"，按计划卖出后 ${plan['bad_day_loss_after']:,.0f}{exec_note}" if over else ""),
        )
        note("Checked on 2017-2026: 5.0% of days lost more than this estimate",
             "2017–2026 年检验：只有 5.0% 的日子亏得比这个估计多", key=False)
    if night:
        days = night.get("days_away") or 0
        when, when_zh = ("tonight", "今晚") if days <= 0 else (f"in {days} day(s)", f"{days} 天后")
        src = f"options ±{night['straddle_pct']}%" if night["source"] == "options" else "estimated from the ATR"
        src_zh = f"期权 ±{night['straddle_pct']}%" if night["source"] == "options" else "按 ATR 估计"
        note(
            f"{sym} reports {when}: a bad night is -{night['loss_pct']}% ({src}), ${night['loss_usd']:,.0f}; "
            f"the budget allows ${night['keep_usd']:,.0f}",
            f"{sym} {when_zh}发财报：坏的一晚 −{night['loss_pct']}%（{src_zh}），约 ${night['loss_usd']:,.0f}；"
            f"预算内最多持有 ${night['keep_usd']:,.0f}",
        )
    if market:
        vix = f"VIX {market['vix']}" if market.get("vix") is not None else "VIX unknown"
        spy = f", SPY {market['spy_5d_pct']:+.2f}% in 5 days" if market.get("spy_5d_pct") is not None else ""
        spy_zh = f"，SPY 5 天 {market['spy_5d_pct']:+.2f}%" if market.get("spy_5d_pct") is not None else ""
        note(f"Market: {market['label']} ({vix}{spy})", f"市场：{market.get('label_zh', market['label'])}（{vix}{spy_zh}）")
        note(
            f"After {market['n']} such weeks (2016-2026) SPY was up 5 days later {market['up5']}% of the time, mean "
            f"{market['mean5']:+.2f}%, worst tenth {market['p10_5']}%. Context, not a forecast",
            f"历史上 {market['n']} 个类似的周（2016–2026）：5 天后上涨 {market['up5']}%，平均 {market['mean5']:+.2f}%，"
            f"最差 10% 为 {market['p10_5']}%。仅供参考，不是预测",
            key=False,
        )
    macro = [c for c in cats if c.get("bucket") == "macro" and c.get("impact") == "high" and c.get("days_away", 9) <= 1]
    if macro:
        names = [re.sub(r"^[\U0001F1E6-\U0001F1FF]+\s*", "", c.get("title", "")) for c in macro]
        en = "; ".join(dict.fromkeys([t for t in names if t.isascii()] or names))
        zh = "；".join(dict.fromkeys([t for t in names if not t.isascii()] or names))
        election = any("lection" in t or "选举" in t for t in names)
        note(f"Within a day: {en}", f"一天内的市场事件：{zh}")
        if election:
            note(risk_budget.ELECTIONS, risk_budget.ELECTIONS_ZH, key=False)


def reported_into(sym: str, drop: Dict[str, Any], path: Optional[Path] = None) -> Optional[bool]:
    """Whether the drop session carried an earnings report: after the previous close or before its
    open (Nasdaq's calendar; a report with no time given counts on either day). None if unknown."""
    from . import events
    try:
        before = {r["symbol"]: r["when"] for r in events.earnings_on(date.fromisoformat(drop["prev_date"]), path)}
        same = {r["symbol"]: r["when"] for r in events.earnings_on(date.fromisoformat(drop["date"]), path)}
    except Exception:  # noqa: BLE001 - no calendar: the cause stays unknown
        return None
    return before.get(sym, "before the open") != "before the open" or same.get(sym, "after the close") != "after the close"


def _after_sales(sym: str, orders: List[Dict[str, Any]], ex: Dict[str, Any], price: float) -> Dict[str, Any]:
    """The portfolio once the trim limits fill, at today's prices (shares become cash; the total stays)."""
    cluster_set = set(ex.get("cluster_symbols") if ex.get("cluster_symbols") is not None else lot_advisor.SEMI_MEMORY_CLUSTER)
    cls_cap = float(ex.get("max_cluster_pct", risk_rules.MAX_CLUSTER_PCT))
    sold = sum(o["shares"] for o in orders) * price
    total, cash = ex["total"], ex["cash"] + sold
    cluster = ex["cluster_mv"] - (sold if sym in cluster_set else 0.0)
    pct = lambda v: round(v / total * 100, 1) if total > 0 else 0.0
    return {"cash_pct": pct(cash), "cluster_pct": pct(cluster),
            "cluster_excess": round(max(0.0, cluster - cls_cap / 100 * total), 2)}


def _load_drop_causes(advice_path: Path = DROP_CAUSES_FILE) -> Dict[str, Any]:
    try:
        return json.loads(advice_path.read_text())
    except (OSError, ValueError):
        return {}


_DRIVER_TAGS = {
    "company_specific": ("[Company] ", "【公司事件】"),
    "peer_spillover": ("[Peer spillover] ", "【同行传导】"),
    "sector_macro": ("[Sector/Macro] ", "【板块共振】"),
}


def _attach_drop_causes(action_out: Dict[str, Any], drops_by_sym: Dict[str, Any]) -> None:
    sym = action_out.get("symbol")
    events = ((drops_by_sym.get(sym) or {}).get("events") or []) if sym else []
    for e in reversed(events):
        en_tag, zh_tag = _DRIVER_TAGS.get(e.get("driver_type"), ("", ""))
        en = f"{e['date'][5:]} {e['ret_pct']:+.1f}%: {en_tag}{e['cause_en']}"
        zh = f"{e['date'][5:]} {e['ret_pct']:+.1f}%：{zh_tag}{e['cause_zh']}"
        action_out.setdefault("notes", []).append({"section": "why", "en": en, "zh": zh, "key": False})
        action_out.setdefault("reasons", []).append(en)


def _call_analyze(analyze: Callable, sym: str, path: Optional[Path], st: Dict[str, Any], market: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    try:
        sig = inspect.signature(analyze)
        if "market" in sig.parameters:
            return analyze(sym, path=path, state=st, market=market)
    except (TypeError, ValueError):
        pass
    return analyze(sym, path=path, state=st)


def compute(
    path: Optional[Path] = None,
    state: Optional[Dict[str, Any]] = None,
    analyze: Callable[..., Dict[str, Any]] = lot_advisor.analyze_symbol,
    plan_fn: Optional[Callable[..., Dict[str, Any]]] = None,
    market_fn: Optional[Callable[..., Dict[str, Any]]] = None,
    drops_fn: Optional[Callable[[], Dict[str, Any]]] = None,
    analysts_fn: Optional[Callable[[List[str], Optional[Path]], Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    plan_fn = plan_fn or optimizer.build
    market_fn = market_fn or risk_budget.market_state
    drops_data = (drops_fn or _load_drop_causes)() or {}
    drops_by_sym = drops_data.get("symbols") or {}
    settings = risk_rules.get_settings(path)
    budget_pct = float(settings.get("budget_pct", risk_budget.BUDGET_PCT))

    st = state if state is not None else pf.get_state(path=path, cached_quotes=True)
    ex = risk_rules.exposure(st, settings=settings)
    try:
        plan = plan_fn(st, ex, path=path)
    except Exception:  # noqa: BLE001 - without a plan the symbol cap alone sizes the trim
        plan = None
    try:
        market = market_fn(path)
    except Exception:  # noqa: BLE001
        market = None

    targets = _target_symbols(st)
    try:
        alerts_by_sym = (analysts_fn or analysts.recent_alerts)(targets, path) or {}
    except Exception:  # noqa: BLE001
        alerts_by_sym = {}

    def _eval_one(sym: str) -> Dict[str, Any]:
        h = next((x for x in st.get("holdings") or [] if x["symbol"] == sym), None)
        if h is None:
            return {"symbol": sym, "action": "watch", "headline": "Not held", "evidence": "default", "orders": [], "reasons": []}
        try:
            advice = _call_analyze(analyze, sym, path, st, market)
        except Exception as e:  # noqa: BLE001 - one stock's missing bars do not hide the others
            return {
                "symbol": sym, "action": "hold",
                "headline": f"No analysis: {type(e).__name__}: {e}",
                "evidence": "default", "orders": [], "reasons": [],
            }
        drop = (advice.get("stats") or {}).get("big_drop")
        if drop and "earnings" not in drop:
            drop["earnings"] = reported_into(sym, drop, path)
        rule = decide(
            sym, h, ex, advice, plan, market,
            settings=settings, path=path, analyst_alerts=alerts_by_sym.get(sym),
        )
        _attach_drop_causes(rule, drops_by_sym)
        return rule

    if len(targets) > 1:
        with ThreadPoolExecutor(max_workers=min(6, len(targets))) as pool:
            actions = list(pool.map(_eval_one, targets))
    else:
        actions = [_eval_one(sym) for sym in targets]

    nights = {a["symbol"]: a["event"] for a in actions if a.get("event")}
    week = week_reports(nights, actions, budget_pct / 100 * ex["total"], ex["total"])
    out = {
        "generated_at": datetime.now(NY).isoformat(timespec="seconds"),
        "symbols": targets,
        "actions": actions,
        "portfolio": {
            "total": round(ex["total"], 2),
            "cash": ex["cash"],
            "cash_pct": ex["cash_pct"],
            "cluster_pct": ex["cluster_pct"],
            "max_symbol_pct": ex["max_symbol_pct"],
            "max_cluster_pct": ex["max_cluster_pct"],
            "min_cash_pct": ex["min_cash_pct"],
            "breaches": risk_rules.summary(ex),
            "breaches_zh": risk_rules.summary_zh(ex),
            "bad_day_loss": plan.get("bad_day_loss_before") if plan else None,
            "exec_bad_day_loss_after": plan.get("exec_bad_day_loss_after") if plan else None,
            "proxy_symbols": (plan or {}).get("proxy_symbols") or [],
            "loss_budget_usd": round(budget_pct / 100 * ex["total"], 2),
            "plan": plan,
            "market": market,
            "loss_budget_pct": budget_pct,
            "settings": settings,
            "week_reports": week,
        },
    }
    _keep(out, path)
    return out


WEEK_DAYS = 7          # calendar days: report nights within a week count together


def week_reports(nights: Dict[str, Dict[str, Any]], actions: List[Dict[str, Any]], budget: float, total: float) -> Optional[Dict[str, Any]]:
    """Holdings reporting within a week, their bad nights summed against the loss budget (Q.17 round 4,
    2026-11-18)."""
    rows = [(s, e) for s, e in nights.items() if e.get("loss_usd") is not None and (e.get("days_away") or 0) <= WEEK_DAYS]
    if len(rows) < 2:
        return None
    rows.sort(key=lambda r: r[1].get("days_away") or 0)
    s = round(sum(e["loss_usd"] for _, e in rows), 2)
    out: Dict[str, Any] = {
        "symbols": [r[0] for r in rows],
        "loss_usd": s,
        "budget_usd": round(budget, 2),
        "over": s > budget,
        "loss_pct": round(s / total * 100, 1) if total else None,
        "each": {sym: {"days_away": e.get("days_away"), "loss_usd": e["loss_usd"], "source": e.get("source")} for sym, e in rows},
    }
    if not out["over"]:
        return out

    # Prioritize cutting holdings with highest loss_pct per dollar first until excess over budget is covered
    rem_excess = round(s - budget, 2)
    priority_rows = sorted(
        rows,
        key=lambda r: (float(r[1].get("loss_pct") or 0.0), float(r[1].get("loss_usd") or 0.0)),
        reverse=True,
    )
    trim_priority: List[Dict[str, Any]] = []
    for sym, e in priority_rows:
        if rem_excess <= 0:
            break
        loss_u = float(e.get("loss_usd") or 0.0)
        lpct = float(e.get("loss_pct") or 0.0)
        cut_loss = min(rem_excess, loss_u)
        if cut_loss <= 0:
            continue
        trim_priority.append({
            "symbol": sym,
            "days_away": e.get("days_away"),
            "loss_usd": round(loss_u, 2),
            "loss_pct": round(lpct, 1),
            "suggested_trim_usd": round(cut_loss, 2),
            "suggested_sell_usd": round(cut_loss / (lpct / 100), 2) if lpct > 0 else None,
        })
        rem_excess = round(rem_excess - cut_loss, 2)
    out["trim_priority"] = trim_priority

    names = ", ".join(f"{sym} ({'tonight' if (e.get('days_away') or 0) <= 0 else str(e['days_away']) + 'd'}, ${e['loss_usd']:,.0f})" for sym, e in rows)
    names_zh = "、".join(f"{sym}（{'今晚' if (e.get('days_away') or 0) <= 0 else str(e['days_away']) + ' 天后'}，${e['loss_usd']:,.0f}）" for sym, e in rows)
    prio_en = ", ".join(f"{p['symbol']} (-${p['suggested_trim_usd']:,.0f} risk)" for p in trim_priority)
    prio_zh = "、".join(f"{p['symbol']}（降险 ${p['suggested_trim_usd']:,.0f}）" for p in trim_priority)
    en = (f"{len(rows)} holdings report within a week: {names}. A bad night for each, together ${s:,.0f} ({out['loss_pct']}% of the "
          f"portfolio), is over the ${budget:,.0f} loss budget. Bad report nights come together (2018-2026: after one, 11% "
          f"against 4%), so count them as one exposure" + (f". Trim priority: {prio_en}" if prio_en else ""))
    zh = (f"{len(rows)} 只持仓一周内发财报：{names_zh}。每只都遇到坏的一夜，合计约 ${s:,.0f}（组合的 {out['loss_pct']}%），"
          f"超过 ${budget:,.0f} 的风险预算。坏的财报夜往往扎堆（2018–2026：上一次突破后再突破的概率 11%，平时 4%），要合起来看"
          + (f"。优先减险顺序：{prio_zh}" if prio_zh else ""))
    out["text"] = {"en": en, "zh": zh}
    for a in actions:
        if a["symbol"] in out["symbols"]:
            a.setdefault("notes", []).insert(0, {"en": en, "zh": zh, "key": True, "section": "week_reports"})
            a.setdefault("reasons", []).insert(0, en)
    return out


def get(path: Optional[Path] = None, force: bool = False) -> Dict[str, Any]:
    if not force and _cache["out"] and time.time() - _cache["at"] < CACHE_SECONDS and path is None:
        return _cache["out"]
    out = compute(path)
    if path is None:
        _cache.update(at=time.time(), out=out)
    return out


def _keep(out: Dict[str, Any], path: Optional[Path]) -> None:
    """The day's latest answer per symbol, deduplicated if unchanged within the day."""
    from .config import connect_db
    conn = connect_db(
        path,
        immediate=True,
        schema_tag="daily_actions",
        schema_fn=lambda c: c.execute(
            "CREATE TABLE IF NOT EXISTS daily_actions (day TEXT, symbol TEXT, action TEXT, payload TEXT, "
            "created_at TEXT, PRIMARY KEY (day, symbol))"
        ),
    )
    try:
        day = datetime.now(NY).date().isoformat()
        existing = {
            r["symbol"]: (r["action"], r["payload"])
            for r in conn.execute("SELECT symbol, action, payload FROM daily_actions WHERE day = ?", (day,)).fetchall()
        }
        rows_to_write = []
        for a in out["actions"]:
            serialized = json.dumps(a, default=str, sort_keys=True)
            prev = existing.get(a["symbol"])
            if prev and prev[0] == a["action"] and prev[1] == serialized:
                continue
            rows_to_write.append((day, a["symbol"], a["action"], serialized, out["generated_at"]))
        if rows_to_write:
            conn.executemany("INSERT OR REPLACE INTO daily_actions VALUES (?, ?, ?, ?, ?)", rows_to_write)
            conn.execute("COMMIT")
        else:
            conn.execute("ROLLBACK")
    except BaseException:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        raise
    finally:
        conn.close()


def scorecard(path: Optional[Path] = None, chart_fn: Optional[Callable] = None, recent: int = 30) -> Dict[str, Any]:
    """Post-hoc verification of past daily_actions entries against realized market bars."""
    from .config import connect_db
    db_path = Path(path) if path is not None else DB_PATH
    if str(db_path) != ":memory:" and not db_path.exists():
        return {"total_logged": 0, "scored": 0, "by_action": {}, "recent": []}

    conn = connect_db(
        path,
        schema_tag="daily_actions",
        schema_fn=lambda c: c.execute(
            "CREATE TABLE IF NOT EXISTS daily_actions (day TEXT, symbol TEXT, action TEXT, payload TEXT, "
            "created_at TEXT, PRIMARY KEY (day, symbol))"
        ),
    )
    try:
        rows = conn.execute(
            "SELECT day, symbol, action, payload FROM daily_actions ORDER BY day DESC, symbol ASC"
        ).fetchall()
    finally:
        conn.close()

    today_iso = datetime.now(NY).date().isoformat()
    c_fn = chart_fn or pf.get_chart
    candles_by_sym: Dict[str, List[Dict[str, Any]]] = {}

    def _candles(sym: str) -> List[Dict[str, Any]]:
        if sym not in candles_by_sym:
            try:
                raw = (c_fn(sym, "6m", path) or {}).get("candles") or []
                candles_by_sym[sym] = sorted(
                    [c for c in raw if not c.get("partial") and c.get("close") and c.get("time")],
                    key=lambda x: str(x["time"]),
                )
            except Exception:  # noqa: BLE001
                candles_by_sym[sym] = []
        return candles_by_sym[sym]

    by_action: Dict[str, Dict[str, Any]] = {}
    scored_rows: List[Dict[str, Any]] = []
    scored_count = 0

    for r in rows:
        day, sym, act = r["day"], r["symbol"], r["action"]
        try:
            payload = json.loads(r["payload"])
        except ValueError:
            continue
        bucket = by_action.setdefault(
            act,
            {
                "count": 0, "scored": 0, "filled": 0, "fill_rate_pct": None,
                "_gains_vs_open": [], "_avoided": [], "_ret_5d": [], "_ret_15d": [],
            },
        )
        bucket["count"] += 1
        if day >= today_iso:
            continue

        bars = _candles(sym)
        future = [b for b in bars if str(b["time"]) > day]
        base_px = payload.get("price")
        if not base_px:
            same = [b for b in bars if str(b["time"]) == day]
            base_px = float(same[-1]["close"]) if same else None
        if not future:
            continue

        entry: Dict[str, Any] = {
            "day": day, "symbol": sym, "action": act,
            "price": round(float(base_px), 2) if base_px else None,
            "headline": payload.get("headline"),
        }
        did_score = False
        if act == "trim" and payload.get("orders"):
            orders = payload["orders"]
            eff_valid = max(int(o.get("valid_sessions") or VALID_SESSIONS) for o in orders)
            win = future[:eff_valid]
            limits = [float(o["limit"]) for o in orders if o.get("limit")]
            if win and limits and win[0].get("open"):
                min_lim = min(limits)
                open0 = float(win[0]["open"])
                max_high = max(float(b.get("high") or b["close"]) for b in win)
                filled = max_high >= min_lim
                end_px = float(win[-1]["close"])
                gain_vs_open = ((min_lim if filled else end_px) / open0 - 1.0) * 100.0
                bucket["scored"] += 1
                if filled:
                    bucket["filled"] += 1
                bucket["_gains_vs_open"].append(gain_vs_open)
                entry.update({"fill_hit": filled, "gain_vs_open_pct": round(gain_vs_open, 2)})
                did_score = True
        elif act == "earnings" and payload.get("orders") and base_px:
            next_close = float(future[0]["close"])
            ret_1d = (next_close / float(base_px) - 1.0) * 100.0
            avoided = -ret_1d
            bucket["scored"] += 1
            bucket["_avoided"].append(avoided)
            entry.update({"drawdown_avoided_pct": round(avoided, 2), "ret_1d_pct": round(ret_1d, 2)})
            did_score = True
        elif base_px:
            if len(future) >= 5:
                ret5 = (float(future[4]["close"]) / float(base_px) - 1.0) * 100.0
                bucket["_ret_5d"].append(ret5)
                entry["ret_5d_pct"] = round(ret5, 2)
                did_score = True
            if len(future) >= 15:
                ret15 = (float(future[14]["close"]) / float(base_px) - 1.0) * 100.0
                bucket["_ret_15d"].append(ret15)
                entry["ret_15d_pct"] = round(ret15, 2)
                did_score = True
            if did_score:
                bucket["scored"] += 1

        if did_score:
            scored_count += 1
            if len(scored_rows) < recent:
                scored_rows.append(entry)

    clean_by_action: Dict[str, Dict[str, Any]] = {}
    for act, b in by_action.items():
        avg = lambda xs: round(sum(xs) / len(xs), 2) if xs else None
        clean_by_action[act] = {
            "count": b["count"],
            "scored": b["scored"],
            "fill_rate_pct": round(b["filled"] / b["scored"] * 100.0, 1) if (act == "trim" and b["scored"] > 0) else None,
            "mean_gain_vs_open_pct": avg(b["_gains_vs_open"]),
            "mean_drawdown_avoided_pct": avg(b["_avoided"]),
            "mean_ret_5d_pct": avg(b["_ret_5d"]),
            "mean_ret_15d_pct": avg(b["_ret_15d"]),
        }

    return {
        "total_logged": len(rows),
        "scored": scored_count,
        "by_action": clean_by_action,
        "recent": scored_rows,
    }
