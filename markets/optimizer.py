"""Which holdings to sell to meet the portfolio caps, by risk (PROJECT_PLAN Q.13 / Q.14, 2026-11-02).

The risk gate says how far the portfolio is over its caps (one stock 30%, the chip / memory cluster
70%, cash at least 10%) but not which names to sell beyond each stock's own excess. No return
forecast has earned a say: the factor score ranked the user's holdings no better than chance
(quant_data research/backtest/factor_lab.py, Q.14 item 2), so the choice is made on risk alone,
as a desk's optimiser does with a zero alpha:

  1. each stock's excess over the single-stock cap is sold (the rule, as before);
  2. what the cluster is still over its cap, and what cash is still short of its floor, is sold in
     steps of STEP_USD, each step from the holding whose sale lowers the portfolio's variance most
     (largest marginal contribution, 2 * Sigma w, per dollar), within the cluster for the cluster.

The covariance is that of the last ~6 months' daily returns, shrunk 20% toward its diagonal.
Selling the least needed is fixed by the caps; the optimiser only decides where it comes from.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from . import risk_budget, risk_rules
from .lot_advisor import SEMI_MEMORY_CLUSTER
from .risk_rules import MAX_CLUSTER_PCT, MAX_SYMBOL_PCT, MIN_CASH_PCT

STEP_USD = 50.0
SHRINK = 0.2
MIN_BARS = 60


def covariance_detail(
    symbols: List[str],
    chart_fn: Optional[Callable] = None,
    path=None,
    cluster_symbols: Optional[set] = None,
) -> tuple[Optional[np.ndarray], List[str]]:
    """Annualised covariance of daily returns over common dates (with SOXX/SPY proxy for short histories)."""
    rets, proxies = risk_budget.aligned_returns_with_proxy(
        symbols, min_bars=MIN_BARS, chart_fn=chart_fn, path=path, cluster_symbols=cluster_symbols
    )
    if rets is None or len(rets) < 2:
        return None, []
    cov = np.cov(rets, rowvar=False) * 252
    cov = np.atleast_2d(cov)
    return (1 - SHRINK) * cov + SHRINK * np.diag(np.diag(cov)), proxies


def covariance(symbols: List[str], chart_fn: Optional[Callable] = None, path=None) -> Optional[np.ndarray]:
    """Annualised covariance of daily returns over the dates every symbol has, or None if too few."""
    cov, _ = covariance_detail(symbols, chart_fn=chart_fn, path=path)
    return cov


def _profitable_lots(holding: Optional[Dict[str, Any]], px: float, limit: int = 3) -> List[Dict[str, Any]]:
    if not holding or px <= 0:
        return []
    out: List[Dict[str, Any]] = []
    for b in holding.get("buy_orders") or []:
        if b.get("status") == "closed":
            continue
        oq = float(b.get("open_qty") or 0.0)
        uc = float(b.get("unit_cost") or 0.0)
        if oq > 1e-8 and px > uc + 1e-6:
            out.append({
                "buy_id": int(b["id"]),
                "trade_date": b["trade_date"],
                "unit_cost": round(uc, 4),
                "open_qty": round(oq, 6),
                "pnl_per_share": round(px - uc, 2),
            })
    out.sort(key=lambda item: (-item["pnl_per_share"], item["unit_cost"], item["buy_id"]))
    return out[:limit]


def plan(
    ex: Dict[str, Any],
    prices: Dict[str, float],
    cov: Optional[np.ndarray],
    day_cov: Optional[np.ndarray] = None,
    budget_usd: Optional[float] = None,
    holdings_by_sym: Optional[Dict[str, Dict[str, Any]]] = None,
    proxy_symbols: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Dollars (and whole shares) to sell per holding so every cap holds, chosen by risk; then, with a
    daily covariance and a budget, until a 1-in-20 bad day loses no more than the budget."""
    max_sym = float(ex.get("max_symbol_pct", MAX_SYMBOL_PCT))
    max_cls = float(ex.get("max_cluster_pct", MAX_CLUSTER_PCT))
    min_cash = float(ex.get("min_cash_pct", MIN_CASH_PCT))
    cluster_set = set(ex.get("cluster_symbols") if ex.get("cluster_symbols") is not None else SEMI_MEMORY_CLUSTER)

    syms = list(ex["mv"])
    v = np.array([ex["mv"][s] for s in syms], float)
    total, cash = float(ex["total"]), float(ex["cash"])
    sell = np.zeros(len(syms))
    in_cluster = np.array([s in cluster_set for s in syms], dtype=bool)
    sym_cap = max_sym / 100 * total
    sell += np.maximum(v - sym_cap, 0.0)                                       # 1. each stock's own excess

    def variance(held):
        return float(held @ cov @ held) if cov is not None else 0.0

    def step_from(mask):
        """The holding (within mask, with something left) whose next STEP_USD sold cuts variance most."""
        held = v - sell
        left = mask & (held > 1e-6)
        if not left.any():
            return None
        if cov is None:                                                          # no covariance: the largest first
            return int(np.argmax(np.where(left, held, -1)))
        grad = 2 * cov @ held
        return int(np.argmax(np.where(left, grad, -np.inf)))

    def need_cluster():
        return max(0.0, float(((v - sell) * in_cluster).sum()) - max_cls / 100 * total)

    def need_cash():
        return max(0.0, min_cash / 100 * total - cash - float(sell.sum()))

    for need, mask in ((need_cluster, in_cluster), (need_cash, np.ones(len(syms), bool))):
        while need() > 1e-6:
            i = step_from(mask)
            if i is None:
                break
            sell[i] += min(STEP_USD, need(), v[i] - sell[i])
    loss_before = risk_budget.day_loss(v, day_cov)
    if day_cov is not None and budget_usd:
        # 3. the loss budget: each step from the holding whose sale cuts the bad-day loss most
        while (risk_budget.day_loss(v - sell, day_cov) or 0.0) > budget_usd:
            held = v - sell
            left = held > 1e-6
            if not left.any():
                break
            i = int(np.argmax(np.where(left, day_cov @ held, -np.inf)))
            sell[i] += min(STEP_USD, held[i])

    held_after = v - sell
    exec_sell = np.zeros(len(syms))
    vol = lambda h: math.sqrt(variance(h)) / total * 100 if cov is not None and total > 0 else None
    rows: Dict[str, Dict[str, Any]] = {}
    for i, s in enumerate(syms):
        if sell[i] > 0.5:
            px = prices.get(s) or 0.0
            whole = sell[i] >= v[i] - 1.0                      # the whole holding: its exact (fractional) quantity
            shares = (round(v[i] / px, 4) if whole else min(int(math.ceil(sell[i] / px)), int(math.floor(v[i] / px + 1e-9)))) if px > 0 else None
            exec_usd = min(v[i], float(shares) * px) if (shares is not None and px > 0) else float(sell[i])
            exec_sell[i] = exec_usd
            row_obj: Dict[str, Any] = {
                "usd": round(float(sell[i]), 2),
                "exec_usd": round(float(exec_usd), 2),
                "shares": shares,
                "all": bool(whole),
                "weight_before": round(v[i] / total * 100, 1),
                "weight_after": round(held_after[i] / total * 100, 1),
            }
            if holdings_by_sym is not None:
                lots = _profitable_lots(holdings_by_sym.get(s), px)
                if lots:
                    row_obj["suggested_lots"] = lots
            rows[s] = row_obj

    exec_held_after = np.maximum(0.0, v - exec_sell)
    contrib = {}
    if cov is not None and variance(v) > 0:
        rc = v * (cov @ v) / variance(v) * 100
        contrib = {s: round(float(rc[i]), 1) for i, s in enumerate(syms)}
    loss_after = risk_budget.day_loss(held_after, day_cov)
    exec_loss_after = risk_budget.day_loss(exec_held_after, day_cov)
    return {
        "sell": rows,
        "total_usd": round(float(sell.sum()), 2),
        "exec_total_usd": round(float(exec_sell.sum()), 2),
        "risk_model": cov is not None,
        "proxy_symbols": list(proxy_symbols or []),
        "budget_usd": None if not budget_usd else round(budget_usd, 2),
        "bad_day_loss_before": None if loss_before is None else round(loss_before, 2),
        "bad_day_loss_after": None if loss_after is None else round(loss_after, 2),
        "exec_bad_day_loss_after": None if exec_loss_after is None else round(exec_loss_after, 2),
        "vol_before_pct": None if vol(v) is None else round(vol(v), 1),
        "vol_after_pct": None if vol(held_after) is None else round(vol(held_after), 1),
        "risk_share_before": contrib,
        "cluster_after_pct": round(float((held_after * in_cluster).sum()) / total * 100, 1) if total > 0 else 0.0,
        "cash_after_pct": round((cash + float(sell.sum())) / total * 100, 1) if total > 0 else 0.0,
        "exec_cluster_after_pct": round(float((exec_held_after * in_cluster).sum()) / total * 100, 1) if total > 0 else 0.0,
        "exec_cash_after_pct": round((cash + float(exec_sell.sum())) / total * 100, 1) if total > 0 else 0.0,
    }


def build(state: Dict[str, Any], ex: Dict[str, Any], chart_fn: Optional[Callable] = None, path=None) -> Dict[str, Any]:
    prices = {h["symbol"]: float((h.get("quote") or {}).get("price") or 0.0) for h in state.get("holdings") or []}
    holdings_by_sym = {h["symbol"]: h for h in state.get("holdings") or []}
    syms = [s for s in ex["mv"] if ex["mv"][s] > 0]
    cluster_set = set(ex.get("cluster_symbols") if ex.get("cluster_symbols") is not None else SEMI_MEMORY_CLUSTER)
    settings = risk_rules.get_settings(path)
    budget_pct = float(settings.get("budget_pct", risk_budget.BUDGET_PCT))
    cov_proxies: List[str] = []
    day_proxies: List[str] = []
    try:
        if syms:
            cov, cov_proxies = covariance_detail(syms, chart_fn, path, cluster_symbols=cluster_set)
            day_cov, day_proxies = risk_budget.ewma_cov_detail(syms, chart_fn, path, cluster_symbols=cluster_set)
        else:
            cov = day_cov = None
    except Exception:  # noqa: BLE001 - no bars: the plan falls back to selling the largest first
        cov = day_cov = None
    sub = {**ex, "mv": {s: ex["mv"][s] for s in syms}}
    proxy_union = sorted(set(cov_proxies) | set(day_proxies))
    res = plan(sub, prices, cov, day_cov, budget_pct / 100 * ex["total"], holdings_by_sym=holdings_by_sym, proxy_symbols=proxy_union)
    res["budget_pct"] = budget_pct
    return res
