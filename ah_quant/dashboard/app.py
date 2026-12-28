"""
FastAPI Backend for A+H Quantitative Strategy & Institutional Paper Trading Terminal.

Endpoints:
- GET  /                    -> High-Craft Quant Terminal Web UI
- GET  /api/overview        -> Live LongPort / Walk-Forward / Local Paper Account Overview, Allocation Blueprint & Drawdown Curve
- GET  /api/kline/{symbol}  -> 120-Bar Daily Candlestick + MA20/MA50 + ATR Chandelier Stop + RSI14 for Interactive Charting
- GET  /api/signals         -> Multi-Factor Rankings (22 A+H Assets), Breadth Thermometer & Next Rebalance Plan
- GET  /api/research        -> 3-Year (2024-2026) Multi-Strategy Empirical Discovery & Out-of-Sample Report
- GET  /api/brokers         -> Official Broker Gateways Health & Configuration Diagnostics (LongPort / Futu)
- POST /api/sync            -> Trigger immediate daemon quote & broker synchronization
- GET  /api/replay/status   -> Current Weekend Replay Sandbox State
- POST /api/replay/reset    -> Reset Weekend Replay Sandbox
- POST /api/replay/step     -> Step 1..N Trading Days in Weekend Replay Sandbox
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Dict, List

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse

from ah_quant.backtest.engine import run_full_empirical_suite
from ah_quant.broker.futu_adapter import FutuPaperBroker
from ah_quant.broker.local_paper import LocalPaperBroker
from ah_quant.broker.longport_adapter import (
    ALL_LP_SYMBOL_META,
    HF_LP_SYMBOL_META,
    LP_CASH_ANCHOR_SYMBOL,
    LP_EXTRA_STAMP_FRICTION,
    LP_SYMBOL_META,
    LP_TO_CANONICAL_SYMBOL,
    LongPortHFT0PaperBroker,
    LongPortPaperBroker,
    compute_hk_proxy_chandelier_stops,
    get_longport_coop_combined_view,
    make_longport_coop_sleeve_brokers,
)
from ah_quant.data.market_data import MarketDataProvider
from ah_quant.io_guard import read_json_safe
from ah_quant.notify.feishu import get_notifier
from ah_quant.risk.guardian import RiskLimits, compute_portfolio_risk_report
from ah_quant.runner.paper_daemon import (
    InteractiveReplaySession,
    PaperTradingDaemon,
    RUNTIME_DIR,
    build_strategy_config,
    load_app_config,
)
from ah_quant.strategy.intraday_hf_t0 import (
    AHIntradayMacroT0Strategy,
    HF_AXIS_OF,
    HF_BEAR_SYMBOLS,
    HF_REPORT_PATH,
    compute_cooperative_excluded_hf_symbols,
    load_hf_hourly_bars,
    run_hf_dual_engine_empirical_suite,
)
from ah_quant.strategy.factors import calc_cmf, calc_rsi
from ah_quant.strategy.structural_alpha import AHStructuralAlphaStrategy, StrategyConfig
from ah_quant.universe import ASSET_BY_SYMBOL, HF_T0_UNIVERSE, UNIVERSE

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
STATIC_DIR = Path(__file__).resolve().parent / "static"
REPORT_FILE = PROJECT_ROOT / "data" / "reports" / "empirical_3yr_report.json"
HEARTBEAT_FILE = PROJECT_ROOT / "data" / "runtime" / "daemon_heartbeat.json"

app = FastAPI(title="AH-Quant-Alpha Institutional Terminal", version="2.0.0")
_provider = MarketDataProvider()
_replay = InteractiveReplaySession()

# Exact 1-to-1 reverse lookup from LongPort HKEx proxy ticker back to canonical universe symbol
_HK_PROXY_TO_CANONICAL: Dict[str, str] = dict(LP_TO_CANONICAL_SYMBOL)


def _enrich_nav_with_drawdown(nav_rows: List[dict]) -> List[dict]:
    peak = -1e18
    out = []
    for r in nav_rows:
        eq = float(r.get("total_equity_cny", 0.0))
        if eq > peak:
            peak = eq
        dd_pct = ((eq / peak) - 1.0) * 100.0 if peak > 0 else 0.0
        bm = float(r.get("benchmark_return_pct", 0.0))
        ret = float(r.get("total_return_pct", 0.0))
        item = dict(r)
        item["drawdown_pct"] = round(dd_pct, 2)
        item["alpha_pct"] = round(ret - bm, 2)
        out.append(item)
    return out


def _compute_live_chandelier_stops() -> Dict[str, float]:
    """Compute latest trailing Chandelier ATR-14 stop price for every universe symbol."""
    stops: Dict[str, float] = {}
    for spec in UNIVERSE:
        df = _provider.load_daily_history(spec, start_date="2025-06-01", refresh=False)
        if len(df) < 55:
            continue
        c = df["close"]
        h = df["high"]
        lo = df["low"]
        prev_c = c.shift(1)
        tr = pd.concat([h - lo, (h - prev_c).abs(), (lo - prev_c).abs()], axis=1).max(axis=1)
        atr14 = tr.ewm(alpha=1.0 / 14.0, adjust=False).mean().iloc[-1]
        rh15 = h.rolling(15).max().iloc[-1]
        ma50 = c.rolling(50).mean().iloc[-1]
        stops[spec.symbol] = round(float(max(rh15 - 3.0 * atr14, ma50 * 0.975)), 4)
    return stops


def _build_allocation_blueprint(
    positions: List[dict], orders: List[dict], total_equity_cny: float, cash_cny: float
) -> List[dict]:
    """Compute visual portfolio allocation breakdown (held positions + queued BUY orders + cash buffer == 100%)."""
    alloc: List[dict] = []
    pending_buys = [o for o in orders if o.get("status") == "PENDING_OPEN" and o.get("side") == "BUY"]
    pos_sum_cny = sum(max(0.0, float(p.get("market_value_cny", 0.0))) for p in positions)
    ord_sum_cny = sum(
        max(
            0.0,
            float(o.get("remaining_notional_cny", 0.0))
            if float(o.get("remaining_notional_cny", 0.0) or 0.0) > 0
            else abs(float(o.get("net_cash_delta_cny", 0.0))),
        )
        for o in pending_buys
    )
    denom = max(float(total_equity_cny), pos_sum_cny + ord_sum_cny, 1.0)

    for p in positions:
        sym = p["symbol"]
        lp_meta = ALL_LP_SYMBOL_META.get(sym)
        canon = _HK_PROXY_TO_CANONICAL.get(sym, sym)
        spec = ASSET_BY_SYMBOL.get(canon)
        cat = lp_meta.category if lp_meta else (spec.category if spec else "EQUITY")
        val_cny = max(0.0, float(p.get("market_value_cny", 0.0)))
        alloc.append(
            {
                "symbol": sym,
                "chart_symbol": canon,
                "name": p["name"],
                "category": cat,
                "market": p["market"],
                "value_cny": round(val_cny, 2),
                "weight_pct": round((val_cny / denom) * 100.0, 2),
                "status": "HELD",
                "pnl_pct": round(float(p.get("unrealized_pnl_pct", 0.0)), 2),
            }
        )

    held_syms = {p["symbol"] for p in positions}
    for o in pending_buys:
        sym = o["symbol"]
        lp_meta = ALL_LP_SYMBOL_META.get(sym)
        canon = _HK_PROXY_TO_CANONICAL.get(sym, sym)
        spec = ASSET_BY_SYMBOL.get(canon)
        cat = lp_meta.category if lp_meta else (spec.category if spec else "EQUITY")
        rem_val = float(o.get("remaining_notional_cny", 0.0) or 0.0)
        val_cny = rem_val if rem_val > 0 else abs(float(o.get("net_cash_delta_cny", 0.0)))
        if val_cny <= 0:
            continue
        alloc.append(
            {
                "symbol": sym,
                "chart_symbol": canon,
                "name": o["name"] + (" (待补仓)" if sym in held_syms else ""),
                "category": cat,
                "market": o["market"],
                "value_cny": round(val_cny, 2),
                "weight_pct": round((val_cny / denom) * 100.0, 2),
                "status": "QUEUED_OPEN",
                "pnl_pct": 0.0,
            }
        )

    uncommitted_cash_cny = max(0.0, float(total_equity_cny) - pos_sum_cny - ord_sum_cny)
    cash_w = round((uncommitted_cash_cny / denom) * 100.0, 2)
    if alloc and cash_w >= 0.5:
        alloc.append(
            {
                "symbol": "CASH",
                "chart_symbol": "511010.SH",
                "name": "可用现金缓冲",
                "category": "CASH",
                "market": "CN",
                "value_cny": round(uncommitted_cash_cny, 2),
                "weight_pct": cash_w,
                "status": "HELD" if positions else "QUEUED_OPEN",
                "pnl_pct": 0.0,
            }
        )
    alloc.sort(key=lambda x: (x["symbol"] == "CASH", -x["weight_pct"]))
    return alloc


@app.get("/")
def serve_index():
    return FileResponse(STATIC_DIR / "index.html")


ACCOUNT_QUERY_PATTERN = "^(longport_coop_paper|dual_combined|longport_paper|longport_hf_paper|hf_walkforward_90d|walkforward_90d|live_paper)$"


def _merge_dual_nav_histories(
    nav_a: List[dict],
    nav_b: List[dict],
    init_total_cny: float,
    init_a_cny: float = 200_000.0,
    init_b_cny: float = 200_000.0,
) -> List[dict]:
    if not nav_a and not nav_b:
        return []
    map_a = {r["trade_date"]: r for r in nav_a}
    map_b = {r["trade_date"]: r for r in nav_b}
    all_d = sorted(set(map_a.keys()) | set(map_b.keys()))
    last_a = {
        "cash_cny": init_a_cny,
        "positions_value_cny": 0.0,
        "total_equity_cny": init_a_cny,
        "benchmark_return_pct": 0.0,
    }
    last_b = {
        "cash_cny": init_b_cny,
        "positions_value_cny": 0.0,
        "total_equity_cny": init_b_cny,
        "benchmark_return_pct": 0.0,
    }
    merged = []
    for d in all_d:
        if d in map_a:
            last_a = map_a[d]
        if d in map_b:
            last_b = map_b[d]
        eq_tot = round(float(last_a.get("total_equity_cny", init_a_cny)) + float(last_b.get("total_equity_cny", init_b_cny)), 2)
        cash_tot = round(float(last_a.get("cash_cny", 0.0)) + float(last_b.get("cash_cny", 0.0)), 2)
        pos_tot = round(float(last_a.get("positions_value_cny", 0.0)) + float(last_b.get("positions_value_cny", 0.0)), 2)
        ret_tot = round((eq_tot / max(init_total_cny, 1.0) - 1.0) * 100.0, 2)
        bm_pct = float(last_a.get("benchmark_return_pct", last_b.get("benchmark_return_pct", 0.0)))
        merged.append(
            {
                "trade_date": d,
                "cash_cny": cash_tot,
                "positions_value_cny": pos_tot,
                "total_equity_cny": eq_tot,
                "total_return_pct": ret_tot,
                "benchmark_return_pct": bm_pct,
            }
        )
    return _enrich_nav_with_drawdown(merged)


def _compute_combined_max_drawdown_pct(init_total_cny: float, merged_nav: List[dict], current_total_eq_cny: float) -> float:
    peak = max(float(init_total_cny), 1.0)
    mdd = 0.0
    series = [float(init_total_cny)] + [float(r.get("total_equity_cny", init_total_cny)) for r in merged_nav] + [float(current_total_eq_cny)]
    for eq in series:
        if eq > peak:
            peak = eq
        if peak > 0:
            mdd = min(mdd, (eq / peak - 1.0) * 100.0)
    return round(mdd, 2)


@app.get("/api/overview")
def api_overview(
    account_id: str = Query("longport_paper", pattern=ACCOUNT_QUERY_PATTERN)
):
    if not isinstance(account_id, str):
        account_id = "longport_paper"
    fx = _provider.fetch_fx_hkdcny()
    quotes = _provider.fetch_live_quotes()
    live_prices = {s: q.price for s, q in quotes.items() if q.price > 0}

    lp = LongPortPaperBroker()
    lp_hf = LongPortHFT0PaperBroker()
    is_new_inception = False
    using_longport = False
    lp_gateway_err = ""

    if account_id == "longport_coop_paper" and lp.is_configured():
        try:
            lp_coop_a, lp_coop_hf = make_longport_coop_sleeve_brokers()
            coop_view = get_longport_coop_combined_view(lp_coop_a, lp_coop_hf, live_prices, fx)
            summary_dict = coop_view["summary"]
            positions = coop_view["positions"]
            orders = coop_view["orders"]
            raw_coop_nav = coop_view["nav_history"]
            if not raw_coop_nav and not positions:
                wf_nav = LocalPaperBroker(account_id="walkforward_90d").get_nav_history()
                if wf_nav:
                    is_new_inception = True
                    nav_history = _enrich_nav_with_drawdown(wf_nav)
                else:
                    nav_history = []
            else:
                nav_history = _enrich_nav_with_drawdown(
                    raw_coop_nav
                    or [
                        {
                            "trade_date": dt.date.today().isoformat(),
                            "cash_cny": summary_dict["cash_cny"],
                            "positions_value_cny": summary_dict["positions_value_cny"],
                            "total_equity_cny": summary_dict["total_equity_cny"],
                            "total_return_pct": summary_dict["total_return_pct"],
                            "benchmark_return_pct": 0.0,
                        }
                    ]
                )
            using_longport = True
        except Exception as exc:
            lp_gateway_err = str(exc)

    elif account_id == "dual_combined" and lp.is_configured():
        try:
            s_a = lp.get_account_summary(live_prices, fx)
            s_b = lp_hf.get_account_summary(live_prices, fx)
            pos_a = [p.to_dict() for p in lp.get_positions(live_prices, fx, sleeve_equity_cny=s_a.total_equity_cny)]
            pos_b = [p.to_dict() for p in lp_hf.get_positions(live_prices, fx, sleeve_equity_cny=s_b.total_equity_cny)]
            ord_a = lp.get_orders(fx_hkdcny=fx)
            ord_b = lp_hf.get_orders(fx_hkdcny=fx)
            tot_init = round(s_a.initial_capital_cny + s_b.initial_capital_cny, 2)
            tot_eq = round(s_a.total_equity_cny + s_b.total_equity_cny, 2)
            positions = pos_a + pos_b
            for p in positions:
                p["weight_pct"] = round((float(p["market_value_cny"]) / max(tot_eq, 1.0)) * 100.0, 2)
            orders = ord_a + ord_b

            live_nav_a = lp.get_nav_history()
            live_nav_b = lp_hf.get_nav_history()
            live_merged_nav = _merge_dual_nav_histories(
                live_nav_a, live_nav_b, tot_init, init_a_cny=s_a.initial_capital_cny, init_b_cny=s_b.initial_capital_cny
            )
            if not live_nav_a and not live_nav_b and not positions:
                wf_nav_a = LocalPaperBroker(account_id="walkforward_90d").get_nav_history()
                wf_nav_b = LocalPaperBroker(account_id="hf_walkforward_90d").get_nav_history()
                if wf_nav_a or wf_nav_b:
                    is_new_inception = True
                    nav_history = _merge_dual_nav_histories(
                        wf_nav_a, wf_nav_b, tot_init, init_a_cny=s_a.initial_capital_cny, init_b_cny=s_b.initial_capital_cny
                    )
                else:
                    nav_history = []
            else:
                nav_history = live_merged_nav or [
                    {
                        "trade_date": dt.date.today().isoformat(),
                        "cash_cny": round(s_a.cash_cny + s_b.cash_cny, 2),
                        "positions_value_cny": round(s_a.positions_value_cny + s_b.positions_value_cny, 2),
                        "total_equity_cny": tot_eq,
                        "total_return_pct": round((tot_eq / max(tot_init, 1.0) - 1.0) * 100.0, 2),
                        "benchmark_return_pct": 0.0,
                        "drawdown_pct": round(min(0.0, (tot_eq / max(tot_init, 1.0) - 1.0) * 100.0), 2),
                        "alpha_pct": round((tot_eq / max(tot_init, 1.0) - 1.0) * 100.0, 2),
                    }
                ]

            combined_daily_pnl = round(s_a.daily_pnl_cny + s_b.daily_pnl_cny, 2)
            prev_tot_eq = max(tot_eq - combined_daily_pnl, 1.0)
            combined_mdd = _compute_combined_max_drawdown_pct(tot_init, live_merged_nav, tot_eq)
            summary_dict = {
                "account_id": "dual_combined",
                "broker_name": "长桥官方模拟盘 · 双专户并行总账 (20万中低频A + 20万高频B = 40万合计)",
                "as_of_time": s_a.as_of_time,
                "initial_capital_cny": tot_init,
                "cash_cny": round(s_a.cash_cny + s_b.cash_cny, 2),
                "positions_value_cny": round(s_a.positions_value_cny + s_b.positions_value_cny, 2),
                "total_equity_cny": tot_eq,
                "total_pnl_cny": round(s_a.total_pnl_cny + s_b.total_pnl_cny, 2),
                "total_return_pct": round((tot_eq / max(tot_init, 1.0) - 1.0) * 100.0, 2),
                "daily_pnl_cny": combined_daily_pnl,
                "daily_return_pct": round((combined_daily_pnl / prev_tot_eq) * 100.0, 2),
                "max_drawdown_pct": combined_mdd,
                "cumulative_fees_cny": round(s_a.cumulative_fees_cny + s_b.cumulative_fees_cny, 2),
                "fx_hkdcny": fx,
                "position_count": len(positions),
                "pending_order_count": s_a.pending_order_count + s_b.pending_order_count,
            }
            using_longport = True
        except Exception as exc:
            lp_gateway_err = str(exc)

    elif account_id in ("longport_paper", "longport_hf_paper") and lp.is_configured():
        target_brk = lp_hf if account_id == "longport_hf_paper" else lp
        shadow_wf_id = "hf_walkforward_90d" if account_id == "longport_hf_paper" else "walkforward_90d"
        try:
            summary = target_brk.get_account_summary(live_prices, fx)
            positions = [
                p.to_dict() for p in target_brk.get_positions(live_prices, fx, sleeve_equity_cny=summary.total_equity_cny)
            ]
            orders = target_brk.get_orders(fx_hkdcny=fx)
            wf_nav = LocalPaperBroker(account_id=shadow_wf_id).get_nav_history()
            lp_nav = target_brk.get_nav_history()
            if len(positions) == 0 and len(lp_nav) == 0 and len(wf_nav) > 0:
                is_new_inception = True
                nav_history = _enrich_nav_with_drawdown(wf_nav)
            else:
                raw_lp_nav = lp_nav or [
                    {
                        "trade_date": dt.date.today().isoformat(),
                        "total_equity_cny": summary.total_equity_cny,
                        "total_return_pct": summary.total_return_pct,
                        "benchmark_return_pct": 0.0,
                    }
                ]
                nav_history = _enrich_nav_with_drawdown(raw_lp_nav)
            summary_dict = summary.to_dict()
            using_longport = True
        except Exception as exc:
            lp_gateway_err = str(exc)

    if not using_longport:
        if account_id == "dual_combined":
            hf_px = {
                r["symbol"]: float(r["price_hkd"])
                for r in AHIntradayMacroT0Strategy().build_live_hf_plan(provider=_provider, allow_live_topup=False).rankings
            }
            live_prices = {**live_prices, **hf_px}
            brk_a = LocalPaperBroker(account_id="walkforward_90d")
            brk_b = LocalPaperBroker(account_id="hf_walkforward_90d")
            s_a = brk_a.get_account_summary(live_prices, fx)
            s_b = brk_b.get_account_summary(live_prices, fx)
            pos_a = [p.to_dict() for p in brk_a.get_positions(live_prices, fx)]
            if pos_a:
                live_stops = _compute_live_chandelier_stops()
                for p in pos_a:
                    if p["symbol"] in live_stops:
                        p["stop_price"] = live_stops[p["symbol"]]
            pos_b = [p.to_dict() for p in brk_b.get_positions(live_prices, fx)]
            tot_init = round(s_a.initial_capital_cny + s_b.initial_capital_cny, 2)
            tot_eq = round(s_a.total_equity_cny + s_b.total_equity_cny, 2)
            positions = pos_a + pos_b
            for p in positions:
                p["weight_pct"] = round((float(p["market_value_cny"]) / max(tot_eq, 1.0)) * 100.0, 2)
            orders = brk_a.get_orders(limit=35) + brk_b.get_orders(limit=35)
            orders.sort(key=lambda r: (0 if r.get("status") == "PENDING_OPEN" else 1, str(r.get("created_at", ""))), reverse=False)
            nav_history = _merge_dual_nav_histories(
                brk_a.get_nav_history(),
                brk_b.get_nav_history(),
                tot_init,
                init_a_cny=s_a.initial_capital_cny,
                init_b_cny=s_b.initial_capital_cny,
            )
            combined_daily_pnl = round(s_a.daily_pnl_cny + s_b.daily_pnl_cny, 2)
            prev_tot_eq = max(tot_eq - combined_daily_pnl, 1.0)
            combined_mdd = _compute_combined_max_drawdown_pct(tot_init, nav_history, tot_eq)
            summary_dict = {
                "account_id": "dual_combined",
                "broker_name": "本地双引擎联合走步仿真总账 (Engine A 中低频 + Engine B 高频T+0)",
                "as_of_time": s_a.as_of_time,
                "initial_capital_cny": tot_init,
                "cash_cny": round(s_a.cash_cny + s_b.cash_cny, 2),
                "positions_value_cny": round(s_a.positions_value_cny + s_b.positions_value_cny, 2),
                "total_equity_cny": tot_eq,
                "total_pnl_cny": round(s_a.total_pnl_cny + s_b.total_pnl_cny, 2),
                "total_return_pct": round((tot_eq / max(tot_init, 1.0) - 1.0) * 100.0, 2),
                "daily_pnl_cny": combined_daily_pnl,
                "daily_return_pct": round((combined_daily_pnl / prev_tot_eq) * 100.0, 2),
                "max_drawdown_pct": combined_mdd,
                "cumulative_fees_cny": round(s_a.cumulative_fees_cny + s_b.cumulative_fees_cny, 2),
                "fx_hkdcny": fx,
                "position_count": len(positions),
                "pending_order_count": s_a.pending_order_count + s_b.pending_order_count,
            }
        else:
            if account_id == "longport_hf_paper":
                fallback_id = "hf_walkforward_90d"
            elif account_id in ("longport_paper", "longport_coop_paper"):
                fallback_id = "walkforward_90d"
            else:
                fallback_id = account_id
            broker = LocalPaperBroker(account_id=fallback_id)
            if fallback_id == "hf_walkforward_90d":
                hf_px = {
                    r["symbol"]: float(r["price_hkd"])
                    for r in AHIntradayMacroT0Strategy().build_live_hf_plan(provider=_provider, allow_live_topup=False).rankings
                }
                live_prices = {**live_prices, **hf_px}
            summary = broker.get_account_summary(live_prices, fx)
            positions = [p.to_dict() for p in broker.get_positions(live_prices, fx)]
            orders = broker.get_orders(limit=60)
            raw_local_nav = broker.get_nav_history()
            nav_history = _enrich_nav_with_drawdown(raw_local_nav)
            if fallback_id not in ("walkforward_90d", "hf_walkforward_90d") and len(positions) == 0 and len(raw_local_nav) == 0:
                wf_nav = LocalPaperBroker(account_id="walkforward_90d").get_nav_history()
                if wf_nav:
                    is_new_inception = True
                    nav_history = _enrich_nav_with_drawdown(wf_nav)
            if positions and fallback_id != "hf_walkforward_90d":
                live_stops = _compute_live_chandelier_stops()
                for p in positions:
                    if p["symbol"] in live_stops:
                        p["stop_price"] = live_stops[p["symbol"]]
            summary_dict = summary.to_dict()

    heartbeat = read_json_safe(HEARTBEAT_FILE, dict)
    if lp_gateway_err and isinstance(heartbeat, dict):
        heartbeat = {**heartbeat, "longport_Transient_error": lp_gateway_err}

    allocation = _build_allocation_blueprint(
        positions, orders, summary_dict["total_equity_cny"], summary_dict["cash_cny"]
    )
    _o, _h, _l, close_df, _v, _t = _provider.load_universe_panels("2025-06-01")
    if allocation:
        close_df = close_df.copy()
        for item in allocation:
            lp_sym = str(item.get("symbol") or "")
            lp_m = ALL_LP_SYMBOL_META.get(lp_sym)
            if lp_m and lp_sym not in close_df.columns:
                if lp_sym in HF_LP_SYMBOL_META:
                    h60 = load_hf_hourly_bars(lp_sym, provider=_provider, allow_live_topup=False)
                    if not h60.empty:
                        d_s = h60["close"].resample("1D").last().dropna()
                        close_df[lp_sym] = d_s.reindex(close_df.index).ffill()
                        continue
                p_df = _provider.load_proxy_daily_history(
                    lp_m.tencent_code, lp_sym, start_date="2025-06-01", refresh=False
                )
                if not p_df.empty and "close" in p_df.columns:
                    close_df[lp_sym] = p_df["close"].reindex(close_df.index).ffill()
    risk_limits = (
        RiskLimits(max_single_weight=0.60, max_sector_weight=0.65, min_cash_reserve_ratio=0.02)
        if account_id in ("longport_hf_paper", "hf_walkforward_90d")
        else (
            RiskLimits(max_single_weight=0.45, max_sector_weight=0.65, min_cash_reserve_ratio=0.02)
            if account_id == "longport_coop_paper"
            else None
        )
    )
    risk_report = compute_portfolio_risk_report(
        close_df=close_df,
        allocation=allocation,
        total_equity_cny=summary_dict["total_equity_cny"],
        daily_return_pct=summary_dict["daily_return_pct"],
        max_drawdown_pct=summary_dict["max_drawdown_pct"],
        free_cash_cny=summary_dict["cash_cny"],
        broker_channel_verified=True,
        limits=risk_limits,
    )
    now_dt = dt.datetime.now()
    return JSONResponse(
        {
            "server_time": now_dt.isoformat(timespec="seconds"),
            "cn_market_open": _provider.is_market_open("CN", now_dt),
            "hk_market_open": _provider.is_market_open("HK", now_dt),
            "next_market_open_iso": _provider.next_market_open_iso("HK", now_dt),
            "fx_hkdcny": fx,
            "is_pre_inception_curve": is_new_inception,
            "heartbeat": heartbeat,
            "feishu": get_notifier().check_health(),
            "summary": summary_dict,
            "allocation": allocation,
            "risk": risk_report,
            "positions": positions,
            "orders": orders,
            "nav_history": nav_history,
            "quotes": [q.to_dict() for q in quotes.values()],
        }
    )


@app.get("/api/kline/{symbol}")
def api_kline(symbol: str, bars: int = Query(120, ge=40, le=360)):
    if not isinstance(bars, int):
        bars = 120
    import math

    norm_lp_sym = symbol
    if symbol.upper().endswith(".HK") and symbol.split(".")[0].isdigit():
        norm_lp_sym = f"{int(symbol.split('.')[0])}.HK"

    canon = _HK_PROXY_TO_CANONICAL.get(symbol) or _HK_PROXY_TO_CANONICAL.get(norm_lp_sym, symbol)
    spec = ASSET_BY_SYMBOL.get(canon)
    lp_meta = ALL_LP_SYMBOL_META.get(symbol) or ALL_LP_SYMBOL_META.get(norm_lp_sym)
    if not spec and not lp_meta:
        raise HTTPException(status_code=404, detail=f"Unknown symbol: {symbol}")

    is_hf_symbol = bool(lp_meta and lp_meta.lp_symbol in HF_LP_SYMBOL_META)
    hf_feat_map = None

    # If user clicked a LongPort HKEx proxy ticker or HF T+0 ticker (e.g. 7266.HK / 7552.HK / 3110.HK), render its actual HKEx K-line!
    if lp_meta and symbol not in ASSET_BY_SYMBOL:
        if is_hf_symbol:
            h60 = load_hf_hourly_bars(lp_meta.lp_symbol, provider=_provider, allow_live_topup=False)
            if not h60.empty:
                hf_feat_map = AHIntradayMacroT0Strategy().compute_symbol_features(
                    h60, is_bear=(lp_meta.lp_symbol in HF_BEAR_SYMBOLS)
                )
                df = (
                    h60.resample("1D")
                    .agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
                    .dropna(subset=["open", "close"])
                )
                df = df[df["volume"] > 0]
            else:
                df = _provider.load_proxy_daily_history(lp_meta.tencent_code, lp_meta.lp_symbol, start_date="2023-01-01", refresh=False)
        else:
            df = _provider.load_proxy_daily_history(lp_meta.tencent_code, lp_meta.lp_symbol, start_date="2023-01-01", refresh=False)
        meta_dict = {
            "code": lp_meta.tencent_code,
            "symbol": lp_meta.lp_symbol,
            "name": lp_meta.name,
            "market": "HK",
            "currency": "HKD",
            "asset_type": lp_meta.asset_type,
            "category": lp_meta.category,
            "lot_size": lp_meta.lot_size,
            "t_plus_one": False,
            "price_limit_pct": None,
        }
        is_hk_stock_fric = lp_meta.asset_type == "STOCK"
        cat_name = lp_meta.category
    else:
        df = _provider.load_daily_history(spec, start_date="2023-01-01", refresh=False)
        meta_dict = spec.to_dict()
        is_hk_stock_fric = (spec.market == "HK" and spec.asset_type == "STOCK")
        cat_name = spec.category

    if df.empty:
        raise HTTPException(status_code=404, detail=f"No price data for {symbol}")

    close_s = df["close"]
    high_s = df["high"]
    low_s = df["low"]
    vol_s = df["volume"]
    rets = close_s.pct_change()
    vol20_s = (rets.rolling(20).std() * math.sqrt(250.0)).clip(lower=0.09)
    vol60_s = (rets.rolling(60).std() * math.sqrt(250.0)).clip(lower=0.09)
    mom5_s = close_s.pct_change(5)
    mom10_s = close_s.pct_change(10)
    mom20_s = close_s.pct_change(20)
    mom60_s = close_s.pct_change(60)
    ma20 = close_s.rolling(20).mean()
    ma50 = close_s.rolling(50).mean()
    abs_path20 = close_s.diff().abs().rolling(20).sum()
    eff20_s = ((close_s - close_s.shift(20)).abs() / abs_path20.replace(0.0, float("nan"))).fillna(0.3)
    cmf20_s = calc_cmf(df[["high"]], df[["low"]], df[["close"]], df[["volume"]], 20).iloc[:, 0]

    prev_c = close_s.shift(1)
    tr = pd.concat([high_s - low_s, (high_s - prev_c).abs(), (low_s - prev_c).abs()], axis=1).max(axis=1)
    atr14_s = tr.ewm(alpha=1.0 / 14.0, adjust=False).mean()
    rh15 = high_s.rolling(15).max()
    if is_hf_symbol and hf_feat_map is not None:
        hf_daily_stop = hf_feat_map["stop"].resample("1D").last().reindex(df.index).ffill()
        chand = hf_daily_stop.fillna(pd.concat([rh15 - 3.0 * atr14_s, ma50 * 0.975], axis=1).max(axis=1))
    else:
        chand = pd.concat([rh15 - 3.0 * atr14_s, ma50 * 0.975], axis=1).max(axis=1)
    rsi14_s = calc_rsi(df[["close"]], 14)["close"]

    tail = df.iloc[-bars:]
    start_dt_str = str(tail.index[0].date())
    candles = []
    for dt_idx, row in tail.iterrows():
        d_str = str(dt_idx.date())
        candles.append(
            {
                "date": d_str,
                "open": round(float(row["open"]), 4),
                "high": round(float(row["high"]), 4),
                "low": round(float(row["low"]), 4),
                "close": round(float(row["close"]), 4),
                "volume": round(float(row["volume"]), 2),
                "ma20": round(float(ma20.at[dt_idx]), 4) if pd.notna(ma20.at[dt_idx]) else None,
                "ma50": round(float(ma50.at[dt_idx]), 4) if pd.notna(ma50.at[dt_idx]) else None,
                "stop": round(float(chand.at[dt_idx]), 4) if pd.notna(chand.at[dt_idx]) else None,
                "rsi14": round(float(rsi14_s.at[dt_idx]), 1) if pd.notna(rsi14_s.at[dt_idx]) else 50.0,
            }
        )

    # Collect real strategy BUY/SELL trade execution markers within the visible window
    marker_by_date: Dict[str, dict] = {}
    if is_hf_symbol and lp_meta is not None:
        hf_sym = lp_meta.lp_symbol
        hf_rep = read_json_safe(HF_REPORT_PATH, dict)
        if isinstance(hf_rep, dict):
            for t in hf_rep.get("recent_hf_trades", []):
                d_t = str(t.get("date", ""))[:10]
                if t.get("symbol") == hf_sym and d_t >= start_dt_str:
                    marker_by_date[f"{d_t}_{t['side']}"] = {
                        "date": d_t,
                        "side": t["side"],
                        "price": round(float(t.get("price_hkd", t.get("fill_price", 0.0))), 4),
                        "qty": int(t.get("qty", 0)),
                        "source": "高频T+0信号成交",
                    }
        hf_wf_orders = LocalPaperBroker(account_id="hf_walkforward_90d").get_orders(limit=300, status="FILLED")
        for o in hf_wf_orders:
            d_o = str(o.get("trade_date", ""))[:10]
            if o.get("symbol") == hf_sym and d_o >= start_dt_str:
                marker_by_date[f"{d_o}_{o['side']}"] = {
                    "date": d_o,
                    "side": o["side"],
                    "price": round(float(o.get("fill_price", 0.0)), 4),
                    "qty": int(o.get("qty", 0)),
                    "source": "高频90日走步成交",
                }
    elif cat_name != "BOND" and (symbol in ASSET_BY_SYMBOL or (canon in ASSET_BY_SYMBOL and canon.endswith(".HK"))):
        wf_orders = LocalPaperBroker(account_id="walkforward_90d").get_orders(limit=300, status="FILLED")
        rep = read_json_safe(REPORT_FILE, dict)
        if isinstance(rep, dict):
            for t in rep.get("alpha_recent_backtest_trades", []):
                if t.get("symbol") == canon and t.get("date", "") >= start_dt_str:
                    marker_by_date[f"{t['date']}_{t['side']}"] = {
                        "date": t["date"],
                        "side": t["side"],
                        "price": round(float(t.get("fill_price", 0.0)), 4),
                        "qty": int(t.get("qty", 0)),
                        "source": "策略信号成交",
                    }
        for o in wf_orders:
            if o.get("symbol") == canon and o.get("trade_date", "") >= start_dt_str:
                marker_by_date[f"{o['trade_date']}_{o['side']}"] = {
                    "date": o["trade_date"],
                    "side": o["side"],
                    "price": round(float(o.get("fill_price", 0.0)), 4),
                    "qty": int(o.get("qty", 0)),
                    "source": "走步模拟盘成交",
                }

    if is_hf_symbol and hf_feat_map is not None and lp_meta is not None:
        hf_sym = lp_meta.lp_symbol
        is_bear = hf_sym in HF_BEAR_SYMBOLS
        hf_cfg = AHIntradayMacroT0Strategy().cfg
        c_last = float(hf_feat_map["close"].iloc[-1])
        av_last = max(float(hf_feat_map["ann_vol"].iloc[-1]), 0.14)
        mf_last = float(hf_feat_map["mom_fast"].iloc[-1])
        mm_last = float(hf_feat_map["mom_mid"].iloc[-1])
        ms_last = float(hf_feat_map["mom_slow"].iloc[-1])
        em_last = float(hf_feat_map["ema_mid"].iloc[-1])
        es_last = float(hf_feat_map["ema_slow"].iloc[-1])
        er_last = float(hf_feat_map["er"].iloc[-1])
        cmf_last = float(hf_feat_map["cmf"].iloc[-1])
        rsi_last = float(hf_feat_map["rsi"].iloc[-1])
        stop_last = float(hf_feat_map["stop"].iloc[-1])
        sc_last = round(float(hf_feat_map["score"].iloc[-1]), 3)

        er_mult = 0.55 + 0.45 * er_last
        c_mf = round(0.30 * (mf_last / av_last) * er_mult, 3)
        c_mm = round(0.40 * (mm_last / av_last) * er_mult, 3)
        c_ms = round(0.30 * (ms_last / av_last) * er_mult, 3)
        c_cmf = round(0.10 * cmf_last, 3)
        c_blow = round(-max(0.0, (mf_last - 0.28) / av_last) * 0.40, 3)

        g_ema = bool(c_last > em_last and c_last > es_last)
        g_stop = bool(c_last >= stop_last)
        mm_thr = 0.02 if is_bear else 0.0
        er_thr = 0.18 if is_bear else 0.12
        sc_thr = 0.08 if is_bear else 0.03
        g_mom = bool(mm_last > mm_thr and sc_last > sc_thr)
        g_er_rsi = bool(er_last >= er_thr and rsi_last <= hf_cfg.max_entry_rsi)
        cap_w = hf_cfg.max_bear_weight if is_bear else hf_cfg.max_bull_weight
        sug_w = min(cap_w, 0.50 * min(1.30, hf_cfg.target_annual_vol / max(av_last, 0.14)))
        stop_cushion_pct = ((c_last / stop_last) - 1.0) * 100.0 if stop_last > 0 else 0.0

        attribution = {
            "engine": "HF_T0",
            "title": "高频 T+0 小时涡轮评分",
            "axis": HF_AXIS_OF.get(hf_sym, "MACRO"),
            "direction": "BEAR_2X" if is_bear else "BULL_2X",
            "composite_score": sc_last,
            "is_bond_anchor": False,
            "trend_qualified": bool(g_ema and g_stop and g_mom and g_er_rsi),
            "vol20_pct": round(av_last * 100.0, 1),
            "rsi14": round(rsi_last, 1),
            "cmf20": round(cmf_last, 2),
            "stop_price": round(stop_last, 4),
            "stop_cushion_pct": round(stop_cushion_pct, 2),
            "suggested_weight_pct": round(sug_w * 100.0, 1),
            "components": [
                {"label": "36h 快线脉冲 (30%·ER)", "value": c_mf},
                {"label": "90h 中枢趋势 (40%·ER)", "value": c_mm},
                {"label": "180h 宏观底仓 (30%·ER)", "value": c_ms},
                {"label": "CMF-60h 资金流 (10%)", "value": c_cmf},
                {"label": "急涨过热修正 (-Blowoff)", "value": c_blow},
            ],
            "gates": [
                {"label": "均线 Close > EMA90/180", "passed": g_ema},
                {"label": "吊灯 Close ≥ T+0 Stop", "passed": g_stop},
                {"label": f"90h动量 > {int(mm_thr*100)}% & 分>{sc_thr}", "passed": g_mom},
                {"label": f"ER90≥{er_thr:.2f} & RSI≤82", "passed": g_er_rsi},
            ],
        }
        universe_nav = [{"symbol": s.symbol, "name": s.name, "market": s.market} for s in HF_T0_UNIVERSE]
    else:
        # Exact Sub-Factor Attribution Breakdown at Latest Close (v2 with CMF-20 & Blow-Off Guard)
        c_last = float(close_s.iloc[-1])
        m20_last = float(ma20.iloc[-1]) if pd.notna(ma20.iloc[-1]) else c_last
        m50_last = float(ma50.iloc[-1]) if pd.notna(ma50.iloc[-1]) else c_last
        r5_last = float(mom5_s.iloc[-1]) if pd.notna(mom5_s.iloc[-1]) else 0.0
        r10_last = float(mom10_s.iloc[-1]) if pd.notna(mom10_s.iloc[-1]) else 0.0
        r20_last = float(mom20_s.iloc[-1]) if pd.notna(mom20_s.iloc[-1]) else 0.0
        r60_last = float(mom60_s.iloc[-1]) if pd.notna(mom60_s.iloc[-1]) else 0.0
        v20_last = float(vol20_s.iloc[-1]) if pd.notna(vol20_s.iloc[-1]) else 0.15
        v60_last = float(vol60_s.iloc[-1]) if pd.notna(vol60_s.iloc[-1]) else 0.15
        eff_last = float(eff20_s.iloc[-1]) if pd.notna(eff20_s.iloc[-1]) else 0.3
        cmf_last = float(cmf20_s.iloc[-1]) if pd.notna(cmf20_s.iloc[-1]) else 0.0
        rsi_last = float(rsi14_s.iloc[-1]) if pd.notna(rsi14_s.iloc[-1]) else 50.0
        stop_last = float(chand.iloc[-1]) if pd.notna(chand.iloc[-1]) else c_last * 0.92

        c_mom20 = round(0.45 * (r20_last / max(v20_last, 0.09)), 3)
        c_mom60 = round(0.35 * (r60_last / max(v60_last, 0.09)), 3)
        c_mom10 = round(0.20 * (r10_last / max(v20_last, 0.09)), 3)
        c_eff = round(0.25 * eff_last, 3)
        c_cmf_blow = round(
            0.10 * cmf_last - 2.0 * max(0.0, r5_last - 0.11) - 1.5 * max(0.0, c_last / max(m20_last, 1e-6) - 1.13)
            + (-0.10 if is_hk_stock_fric else 0.0),
            3,
        )
        total_score = round(c_mom20 + c_mom60 + c_mom10 + c_eff + c_cmf_blow, 3)

        gate_ma50 = bool(c_last >= m50_last and c_last >= stop_last)
        gate_ma20 = bool(c_last >= m20_last * 0.985)
        gate_drift = bool((0.6 * r20_last + 0.4 * r60_last) > 0.0)
        gate_rsi = bool(rsi_last <= 78.0 and cmf_last >= -0.25)
        vol_target_w = min(0.30, 0.25 * min(1.25, 0.18 / max(v20_last, 0.10)))
        stop_cushion_pct = ((c_last / stop_last) - 1.0) * 100.0 if stop_last > 0 else 0.0

        attribution = {
            "engine": "STRUCTURAL_ALPHA",
            "title": "五维综合 Alpha 评分",
            "composite_score": 0.0 if cat_name == "BOND" else total_score,
            "is_bond_anchor": cat_name == "BOND",
            "trend_qualified": bool(cat_name != "BOND" and gate_ma50 and gate_ma20 and gate_drift and gate_rsi and total_score > 0.10),
            "vol20_pct": round(v20_last * 100.0, 1),
            "rsi14": round(rsi_last, 1),
            "cmf20": round(cmf_last, 2),
            "stop_price": round(stop_last, 4),
            "stop_cushion_pct": round(stop_cushion_pct, 2),
            "suggested_weight_pct": round(vol_target_w * 100.0, 1),
            "components": [
                {"label": "20日夏普动量 (45%)", "value": c_mom20},
                {"label": "60日中期趋势 (35%)", "value": c_mom60},
                {"label": "10日动量脉冲 (20%)", "value": c_mom10},
                {"label": "路径效率 ER", "value": c_eff},
                {"label": "CMF量价与过热/税修正", "value": c_cmf_blow},
            ],
            "gates": [
                {"label": "趋势与吊灯 Close ≥ MA50/Stop", "passed": gate_ma50},
                {"label": "短期支撑 Close ≥ 0.985·MA20", "passed": gate_ma20},
                {"label": "复合动量漂移 > 0", "passed": gate_drift},
                {"label": "防追高 RSI≤78 & CMF≥-0.25", "passed": gate_rsi},
            ],
        }
        universe_nav = [{"symbol": s.symbol, "name": s.name, "market": s.market} for s in UNIVERSE]

    return JSONResponse(
        {
            "requested_symbol": symbol,
            "canonical_symbol": canon,
            "meta": meta_dict,
            "candles": candles,
            "trade_markers": sorted(marker_by_date.values(), key=lambda x: x["date"]),
            "attribution": attribution,
            "universe_nav": universe_nav,
        }
    )


def _build_hf_signal_payload(account_id: str, fx: float, d_state: dict) -> dict:
    now_dt = dt.datetime.now()
    now_iso_s = now_dt.isoformat(timespec="seconds")
    active_hf_cd: set[str] = set()
    for sym, exp_ts in (d_state.get("hf_stop_cooldown") or {}).items():
        raw = str(exp_ts or "").strip()
        if not raw:
            continue
        try:
            parsed = dt.datetime.fromisoformat(raw.replace("Z", "+00:00"))
            ref = now_dt if parsed.tzinfo is None else dt.datetime.now(parsed.tzinfo)
            if parsed >= ref:
                active_hf_cd.add(sym)
        except Exception:
            if raw >= now_iso_s:
                active_hf_cd.add(sym)

    hf_px: Dict[str, float] = {}
    cur_pos: Dict[str, int] = {}
    eq_cny = 200_000.0
    mdd = 0.0
    used_lp_hf = False
    excluded_syms: set[str] = set()
    if account_id == "longport_coop_paper":
        hb_d = read_json_safe(HEARTBEAT_FILE, dict)
        if isinstance(hb_d, dict) and hb_d.get("coop_excluded_hf_symbols") is not None:
            excluded_syms = set(hb_d.get("coop_excluded_hf_symbols") or [])
        lp_ca, lp_cb = make_longport_coop_sleeve_brokers()
        if lp_cb.is_configured():
            try:
                hf_px = lp_cb.fetch_hk_prices(list(HF_LP_SYMBOL_META.keys()))
                s_cb = lp_cb.get_account_summary(hf_px, fx)
                quota_hb = float((hb_d if isinstance(hb_d, dict) else {}).get("coop_hf_quota_cny", 0.0) or 0.0)
                eq_cny = quota_hb if quota_hb > 0 else max(0.0, s_cb.total_equity_cny * 0.45)
                mdd = s_cb.max_drawdown_pct
                cur_pos = {p.symbol: p.total_qty for p in lp_cb.get_positions(hf_px, fx, sleeve_equity_cny=max(eq_cny, 1.0))}
                if not excluded_syms:
                    plan_a_tmp = _build_engine_a_signal_payload("longport_coop_paper", fx, d_state)
                    excluded_syms = compute_cooperative_excluded_hf_symbols(plan_a_tmp.get("target_weights") or {})
                used_lp_hf = True
            except Exception:
                used_lp_hf = False
    elif account_id == "longport_hf_paper":
        lp_hf = LongPortHFT0PaperBroker()
        if lp_hf.is_configured():
            try:
                hf_px = lp_hf.fetch_hk_prices(list(HF_LP_SYMBOL_META.keys()))
                s = lp_hf.get_account_summary(hf_px, fx)
                eq_cny = s.total_equity_cny
                mdd = s.max_drawdown_pct
                cur_pos = {p.symbol: p.total_qty for p in lp_hf.get_positions(hf_px, fx, sleeve_equity_cny=eq_cny)}
                used_lp_hf = True
            except Exception:
                used_lp_hf = False

    if not used_lp_hf:
        brk_hf = LocalPaperBroker(account_id="hf_walkforward_90d")
        seed_plan = AHIntradayMacroT0Strategy().build_live_hf_plan(provider=_provider, allow_live_topup=False)
        hf_px = {r["symbol"]: float(r["price_hkd"]) for r in seed_plan.rankings}
        s_loc = brk_hf.get_account_summary(hf_px, fx)
        eq_cny = s_loc.total_equity_cny
        mdd = s_loc.max_drawdown_pct
        cur_pos = {p.symbol: p.total_qty for p in brk_hf.get_positions(hf_px, fx)}

    plan = AHIntradayMacroT0Strategy().build_live_hf_plan(
        live_prices_hkd=hf_px,
        current_positions=cur_pos,
        portfolio_equity_cny=eq_cny,
        fx_hkdcny=fx,
        cooldown_symbols=active_hf_cd if account_id in ("longport_hf_paper", "longport_coop_paper") else set(),
        current_drawdown_pct=mdd,
        provider=_provider,
        allow_live_topup=False,
        excluded_symbols=excluded_syms or None,
    )
    payload = plan.to_dict()
    payload["engine"] = "HF_T0"
    payload["account_id"] = account_id
    payload["signal_date"] = str(plan.signal_bar_time)[:10]
    return payload


def _build_engine_a_signal_payload(account_id: str, fx: float, d_state: dict) -> dict:
    quotes = _provider.fetch_live_quotes()
    live_prices = {s: q.price for s, q in quotes.items() if q.price > 0}
    open_df, high_df, low_df, close_df, vol_df, _t = _provider.load_universe_panels("2023-01-01")
    for s in close_df.columns:
        if s not in live_prices:
            live_prices[s] = float(close_df.iloc[-1][s])

    strat = AHStructuralAlphaStrategy(build_strategy_config(load_app_config()))
    today_s = dt.date.today().isoformat()
    lp = make_longport_coop_sleeve_brokers()[0] if account_id == "longport_coop_paper" else LongPortPaperBroker()
    used_lp = False
    if account_id in ("longport_paper", "longport_coop_paper") and lp.is_configured():
        try:
            summary = lp.get_account_summary(live_prices, fx)
            lp_pos = lp.get_positions(live_prices, fx, sleeve_equity_cny=summary.total_equity_cny)
            cur_pos = {
                LP_TO_CANONICAL_SYMBOL[p.symbol]: p.total_qty
                for p in lp_pos
                if p.symbol != LP_CASH_ANCHOR_SYMBOL and p.symbol in LP_TO_CANONICAL_SYMBOL
            }
            active_lp_cd = {
                LP_TO_CANONICAL_SYMBOL[s]
                for s, exp_dt in (d_state.get("lp_stop_cooldown") or {}).items()
                if str(exp_dt) >= today_s and s in LP_TO_CANONICAL_SYMBOL
            }
            hk_stops_map = compute_hk_proxy_chandelier_stops(_provider)
            hk_px_map = lp.fetch_hk_prices([s for s in LP_SYMBOL_META if s != LP_CASH_ANCHOR_SYMBOL])
            canon_hk_stop_blocked = {
                c_sym
                for lp_s, c_sym in LP_TO_CANONICAL_SYMBOL.items()
                if lp_s != LP_CASH_ANCHOR_SYMBOL
                and hk_px_map.get(lp_s, 0.0) > 0
                and hk_stops_map.get(lp_s, 0.0) > 0
                and hk_px_map[lp_s] < hk_stops_map[lp_s]
            }
            plan = strat.build_live_rebalance_plan(
                high_df,
                low_df,
                close_df,
                live_prices=live_prices,
                current_positions=cur_pos,
                available_sellable_qty=dict(cur_pos),
                portfolio_equity_cny=summary.total_equity_cny,
                fx_hkdcny=fx,
                ignore_cn_lot_cap=True,
                vol_df=vol_df,
                cooldown_symbols=active_lp_cd | canon_hk_stop_blocked,
                extra_friction_by_symbol=LP_EXTRA_STAMP_FRICTION,
                open_df=open_df,
            )
            used_lp = True
        except Exception:
            used_lp = False

    if not used_lp:
        target_acc = "walkforward_90d" if account_id not in ("walkforward_90d", "live_paper") else account_id
        if account_id == "longport_paper":
            target_acc = "live_paper"
        broker = LocalPaperBroker(account_id=target_acc)
        positions = broker.get_positions(live_prices, fx)
        summary = broker.get_account_summary(live_prices, fx)
        cur_pos = {p.symbol: p.total_qty for p in positions if p.symbol in ASSET_BY_SYMBOL}
        sellable = {p.symbol: p.total_qty for p in positions if p.symbol in ASSET_BY_SYMBOL}
        active_loc_cd = {
            s for s, exp_dt in (d_state.get("local_stop_cooldown") or {}).items() if str(exp_dt) >= today_s
        }
        plan = strat.build_live_rebalance_plan(
            high_df,
            low_df,
            close_df,
            live_prices=live_prices,
            current_positions=cur_pos,
            available_sellable_qty=sellable,
            portfolio_equity_cny=summary.total_equity_cny,
            fx_hkdcny=fx,
            vol_df=vol_df,
            cooldown_symbols=active_loc_cd,
            open_df=open_df,
        )
    out = plan.to_dict()
    out["engine"] = "STRUCTURAL_ALPHA"
    out["account_id"] = account_id
    return out


@app.get("/api/signals")
def api_signals(account_id: str = Query("live_paper", pattern=ACCOUNT_QUERY_PATTERN)):
    if not isinstance(account_id, str):
        account_id = "live_paper"
    fx = _provider.fetch_fx_hkdcny()
    d_state = read_json_safe(RUNTIME_DIR / "daemon_state.json", dict)
    if not isinstance(d_state, dict):
        d_state = {}

    if account_id in ("longport_hf_paper", "hf_walkforward_90d"):
        return JSONResponse(_build_hf_signal_payload(account_id, fx, d_state))

    if account_id in ("dual_combined", "longport_coop_paper"):
        lp_cfg = LongPortPaperBroker().is_configured()
        a_id = account_id if (account_id == "longport_coop_paper" and lp_cfg) else ("longport_paper" if lp_cfg else "walkforward_90d")
        b_id = account_id if (account_id == "longport_coop_paper" and lp_cfg) else ("longport_hf_paper" if lp_cfg else "hf_walkforward_90d")
        plan_a = _build_engine_a_signal_payload(a_id, fx, d_state)
        plan_b = _build_hf_signal_payload(b_id, fx, d_state)
        combined = dict(plan_a)
        combined["engine"] = "COOP_20W" if account_id == "longport_coop_paper" else "DUAL_COMBINED"
        combined["account_id"] = account_id
        combined["hf_market_regime"] = plan_b.get("market_regime")
        combined["engine_a"] = plan_a
        combined["engine_b"] = plan_b
        combined["hf_plan"] = plan_b
        return JSONResponse(combined)

    return JSONResponse(_build_engine_a_signal_payload(account_id, fx, d_state))


@app.get("/api/research")
def api_research():
    data = read_json_safe(REPORT_FILE, dict)
    if not data or "strategies" not in data:
        data = run_full_empirical_suite()

    # Enrich primary strategy curve with underwater drawdown series
    alpha_curve = data.get("equity_curves", {}).get("AH_Structural_Alpha", [])
    peak = 0.0
    dd_list = []
    for v in alpha_curve:
        fv = float(v)
        if fv > peak:
            peak = fv
        dd_list.append(round(((fv / peak) - 1.0) * 100.0, 2) if peak > 0 else 0.0)
    data["alpha_drawdown_pct"] = dd_list
    return JSONResponse(data)


@app.get("/api/brokers")
def api_brokers():
    futu_health = FutuPaperBroker().check_gateway_health()
    lp_health = LongPortPaperBroker().check_gateway_health()
    feishu_health = get_notifier().check_health()
    return JSONResponse(
        {
            "active_mode": "longport" if lp_health.get("ready") else "local_paper",
            "local_engine": {
                "broker": "本地机构级 A+H 仿真撮合引擎 (SQLite WAL 持久化)",
                "ready": True,
                "features": [
                    "A股 T+1 交割锁定 (当日买入冻结 t1_frozen_qty，次一交易日自动解冻)",
                    "港股 T+0 回转交易与实时港元/人民币 (whHKDCNY) 汇率折算",
                    "精确交易成本: A股万1.5佣金(最低5元)+卖出万5印花税; 港股万3佣金(最低15港元)+双边千1印花税; 场内ETF免印花税",
                    "对手价可成交限价单 (Marketable Limit Order) + 港交所 Part A/B 最小报价单位量化校验",
                ],
            },
            "futu": futu_health,
            "longport": lp_health,
            "feishu": feishu_health,
        }
    )


@app.post("/api/notify/test")
def api_notify_test():
    lp = LongPortPaperBroker()
    fx = _provider.fetch_fx_hkdcny()
    pending_cnt = 0
    eq_cny = lp.budget_cny
    if lp.is_configured():
        try:
            s = lp.get_account_summary({}, fx)
            pending_cnt = s.pending_order_count
            eq_cny = s.total_equity_cny
        except Exception:
            pass
    res = get_notifier().send_card(
        title="AH-Quant-Alpha 终端手动推送自检",
        subtitle="长桥官方模拟盘 (lb_papertrading) + 飞书实时监控在线",
        markdown_body=(
            f"- **账户净值**：`¥{eq_cny:,.2f}` (实时汇率 `1 HKD = {fx:.4f} CNY`)\n"
            f"- **在途预埋/挂单**：`{pending_cnt}` 笔 · 下次开盘 `{_provider.next_market_open_iso('HK')}`\n"
            "- **算法护航**：对手买一/卖一可成交限价单 + 60秒未成交自动改单追单 + 盘中ATR止损秒推"
        ),
        level="INFO",
    )
    return JSONResponse(res)


@app.post("/api/sync")
def api_force_sync():
    daemon = PaperTradingDaemon()
    status = daemon.sync_live_paper_account()
    return JSONResponse(status)


@app.get("/api/hf_signals")
def api_hf_signals(
    account_id: str = Query("longport_hf_paper", pattern="^(longport_coop_paper|longport_hf_paper|hf_walkforward_90d)$")
):
    if not isinstance(account_id, str):
        account_id = "longport_hf_paper"
    fx = _provider.fetch_fx_hkdcny()
    d_state = read_json_safe(RUNTIME_DIR / "daemon_state.json", dict)
    if not isinstance(d_state, dict):
        d_state = {}
    return JSONResponse(_build_hf_signal_payload(account_id, fx, d_state))


@app.get("/api/hf_research")
def api_hf_research():
    data = read_json_safe(HF_REPORT_PATH, dict)
    if not data or "models" not in data:
        data = run_hf_dual_engine_empirical_suite()
    return JSONResponse(data)


@app.get("/api/export/tearsheet")
def api_export_tearsheet(
    account_id: str = Query("longport_paper", pattern=ACCOUNT_QUERY_PATTERN)
):
    if not isinstance(account_id, str):
        account_id = "longport_paper"
    ov_resp = api_overview(account_id=account_id)
    ov_data = json.loads(ov_resp.body.decode("utf-8"))
    res_data = read_json_safe(REPORT_FILE, dict)
    hf_res_data = read_json_safe(HF_REPORT_PATH, dict)
    is_hf_or_dual = account_id in ("longport_coop_paper", "longport_hf_paper", "hf_walkforward_90d", "dual_combined")
    bench_comp = (
        hf_res_data.get("models", [])
        if (is_hf_or_dual and hf_res_data.get("models"))
        else res_data.get("strategies", [])
    )
    tearsheet = {
        "exported_at": dt.datetime.now().isoformat(timespec="seconds"),
        "system": "AH-Quant-Alpha Industrial Multi-Factor Desk",
        "account_id": account_id,
        "engine_mode": (
            "COOP_20W_ORTHOGONAL"
            if account_id == "longport_coop_paper"
            else (
                "DUAL_COMBINED"
                if account_id == "dual_combined"
                else ("HF_T0" if account_id in ("longport_hf_paper", "hf_walkforward_90d") else "STRUCTURAL_ALPHA")
            )
        ),
        "account_summary": ov_data.get("summary"),
        "pre_trade_and_portfolio_risk": ov_data.get("risk"),
        "target_allocation": ov_data.get("allocation"),
        "active_positions": ov_data.get("positions"),
        "execution_orders": ov_data.get("orders", [])[:30],
        "empirical_3yr_benchmark_comparison": bench_comp,
        "hf_dual_engine_empirical_comparison": hf_res_data.get("models", []),
    }
    return JSONResponse(
        tearsheet,
        headers={
            "Content-Disposition": f'attachment; filename="ah_quant_tearsheet_{account_id}_{dt.date.today().isoformat()}.json"'
        },
    )


@app.get("/api/replay/status")
def api_replay_status():
    res = _replay.get_status()
    res["nav_history"] = _enrich_nav_with_drawdown(res.get("nav_history", []))
    return JSONResponse(res)


@app.post("/api/replay/reset")
def api_replay_reset(lookback_days: int = Query(120, ge=30, le=500)):
    res = _replay.reset(lookback_days=lookback_days)
    res["nav_history"] = _enrich_nav_with_drawdown(res.get("nav_history", []))
    return JSONResponse(res)


@app.post("/api/replay/step")
def api_replay_step(days: int = Query(1, ge=1, le=30)):
    res = _replay.step(n_days=days)
    res["nav_history"] = _enrich_nav_with_drawdown(res.get("nav_history", []))
    return JSONResponse(res)
