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
)
from ah_quant.data.market_data import MarketDataProvider
from ah_quant.io_guard import read_json_safe
from ah_quant.notify.feishu import get_notifier
from ah_quant.risk.guardian import compute_portfolio_risk_report
from ah_quant.runner.paper_daemon import (
    InteractiveReplaySession,
    PaperTradingDaemon,
    RUNTIME_DIR,
    build_strategy_config,
    load_app_config,
)
from ah_quant.strategy.intraday_hf_t0 import (
    AHIntradayMacroT0Strategy,
    HF_REPORT_PATH,
    load_hf_hourly_bars,
    run_hf_dual_engine_empirical_suite,
)
from ah_quant.strategy.factors import calc_cmf, calc_rsi
from ah_quant.strategy.structural_alpha import AHStructuralAlphaStrategy, StrategyConfig
from ah_quant.universe import ASSET_BY_SYMBOL, UNIVERSE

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
    """Compute visual portfolio allocation breakdown (including cash buffer so ring sums to 100%)."""
    alloc: List[dict] = []
    if positions:
        for p in positions:
            sym = p["symbol"]
            lp_meta = LP_SYMBOL_META.get(sym)
            canon = _HK_PROXY_TO_CANONICAL.get(sym, sym)
            spec = ASSET_BY_SYMBOL.get(canon)
            cat = lp_meta.category if lp_meta else (spec.category if spec else "EQUITY")
            alloc.append(
                {
                    "symbol": sym,
                    "chart_symbol": canon,
                    "name": p["name"],
                    "category": cat,
                    "market": p["market"],
                    "value_cny": round(float(p["market_value_cny"]), 2),
                    "weight_pct": round(float(p["weight_pct"]), 2),
                    "status": "HELD",
                    "pnl_pct": round(float(p.get("unrealized_pnl_pct", 0.0)), 2),
                }
            )
        cash_w = round((max(0.0, cash_cny) / max(total_equity_cny, 1.0)) * 100.0, 2)
        if cash_w >= 0.5:
            alloc.append(
                {
                    "symbol": "CASH",
                    "chart_symbol": "511010.SH",
                    "name": "可用现金缓冲",
                    "category": "CASH",
                    "market": "CN",
                    "value_cny": round(max(0.0, cash_cny), 2),
                    "weight_pct": cash_w,
                    "status": "HELD",
                    "pnl_pct": 0.0,
                }
            )
    else:
        pending_buys = [o for o in orders if o.get("status") == "PENDING_OPEN" and o.get("side") == "BUY"]
        denom = max(total_equity_cny, sum(abs(float(o.get("net_cash_delta_cny", 0.0))) for o in pending_buys), 1.0)
        for o in pending_buys:
            sym = o["symbol"]
            lp_meta = ALL_LP_SYMBOL_META.get(sym)
            canon = _HK_PROXY_TO_CANONICAL.get(sym, sym)
            spec = ASSET_BY_SYMBOL.get(canon)
            cat = lp_meta.category if lp_meta else (spec.category if spec else "EQUITY")
            val_cny = abs(float(o.get("net_cash_delta_cny", 0.0)))
            alloc.append(
                {
                    "symbol": sym,
                    "chart_symbol": canon,
                    "name": o["name"],
                    "category": cat,
                    "market": o["market"],
                    "value_cny": round(val_cny, 2),
                    "weight_pct": round((val_cny / denom) * 100.0, 2),
                    "status": "QUEUED_OPEN",
                    "pnl_pct": 0.0,
                }
            )
    alloc.sort(key=lambda x: (x["symbol"] == "CASH", -x["weight_pct"]))
    return alloc


@app.get("/")
def serve_index():
    return FileResponse(STATIC_DIR / "index.html")


ACCOUNT_QUERY_PATTERN = "^(dual_combined|longport_paper|longport_hf_paper|hf_walkforward_90d|walkforward_90d|live_paper)$"


def _merge_dual_nav_histories(nav_a: List[dict], nav_b: List[dict], init_total_cny: float) -> List[dict]:
    if not nav_a and not nav_b:
        return []
    if not nav_b:
        return _enrich_nav_with_drawdown(nav_a)
    if not nav_a:
        return _enrich_nav_with_drawdown(nav_b)
    map_a = {r["trade_date"]: r for r in nav_a}
    map_b = {r["trade_date"]: r for r in nav_b}
    all_d = sorted(set(map_a.keys()) | set(map_b.keys()))
    last_a = nav_a[0]
    last_b = nav_b[0]
    merged = []
    for d in all_d:
        if d in map_a:
            last_a = map_a[d]
        if d in map_b:
            last_b = map_b[d]
        eq_tot = round(float(last_a.get("total_equity_cny", 200000.0)) + float(last_b.get("total_equity_cny", 200000.0)), 2)
        cash_tot = round(float(last_a.get("cash_cny", 0.0)) + float(last_b.get("cash_cny", 0.0)), 2)
        pos_tot = round(float(last_a.get("positions_value_cny", 0.0)) + float(last_b.get("positions_value_cny", 0.0)), 2)
        ret_tot = round((eq_tot / max(init_total_cny, 1.0) - 1.0) * 100.0, 2)
        merged.append(
            {
                "trade_date": d,
                "cash_cny": cash_tot,
                "positions_value_cny": pos_tot,
                "total_equity_cny": eq_tot,
                "total_return_pct": ret_tot,
                "benchmark_return_pct": float(last_a.get("benchmark_return_pct", 0.0)),
            }
        )
    return _enrich_nav_with_drawdown(merged)


@app.get("/api/overview")
def api_overview(
    account_id: str = Query("longport_paper", pattern=ACCOUNT_QUERY_PATTERN)
):
    fx = _provider.fetch_fx_hkdcny()
    quotes = _provider.fetch_live_quotes()
    live_prices = {s: q.price for s, q in quotes.items() if q.price > 0}

    lp = LongPortPaperBroker()
    lp_hf = LongPortHFT0PaperBroker()
    is_new_inception = False
    using_longport = False
    lp_gateway_err = ""

    if account_id == "dual_combined" and lp.is_configured():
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
            nav_a = lp.get_nav_history() or LocalPaperBroker(account_id="walkforward_90d").get_nav_history()
            nav_b = lp_hf.get_nav_history() or LocalPaperBroker(account_id="hf_walkforward_90d").get_nav_history()
            if not lp.get_nav_history() and not lp_hf.get_nav_history():
                is_new_inception = True
            nav_history = _merge_dual_nav_histories(nav_a, nav_b, tot_init)
            summary_dict = {
                "account_id": "dual_combined",
                "broker_name": "长桥官方模拟盘 · 双引擎联合总账 (Engine A 中低频 + Engine B 高频T+0)",
                "as_of_time": s_a.as_of_time,
                "initial_capital_cny": tot_init,
                "cash_cny": round(s_a.cash_cny + s_b.cash_cny, 2),
                "positions_value_cny": round(s_a.positions_value_cny + s_b.positions_value_cny, 2),
                "total_equity_cny": tot_eq,
                "total_pnl_cny": round(s_a.total_pnl_cny + s_b.total_pnl_cny, 2),
                "total_return_pct": round((tot_eq / max(tot_init, 1.0) - 1.0) * 100.0, 2),
                "daily_pnl_cny": round(s_a.daily_pnl_cny + s_b.daily_pnl_cny, 2),
                "daily_return_pct": round((s_a.daily_pnl_cny + s_b.daily_pnl_cny) / max(tot_init, 1.0) * 100.0, 2),
                "max_drawdown_pct": round(min(s_a.max_drawdown_pct, s_b.max_drawdown_pct), 2),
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
        if account_id == "longport_hf_paper":
            fallback_id = "hf_walkforward_90d"
        elif account_id in ("longport_paper", "dual_combined"):
            fallback_id = "walkforward_90d"
        else:
            fallback_id = account_id
        broker = LocalPaperBroker(account_id=fallback_id)
        if fallback_id == "hf_walkforward_90d":
            hf_px = {r["symbol"]: float(r["price_hkd"]) for r in AHIntradayMacroT0Strategy().build_live_hf_plan(provider=_provider, allow_live_topup=False).rankings}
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
    risk_report = compute_portfolio_risk_report(
        close_df=close_df,
        allocation=allocation,
        total_equity_cny=summary_dict["total_equity_cny"],
        daily_return_pct=summary_dict["daily_return_pct"],
        max_drawdown_pct=summary_dict["max_drawdown_pct"],
        free_cash_cny=summary_dict["cash_cny"],
        broker_channel_verified=True,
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
    import math

    norm_lp_sym = symbol
    if symbol.upper().endswith(".HK") and symbol.split(".")[0].isdigit():
        norm_lp_sym = f"{int(symbol.split('.')[0])}.HK"

    canon = _HK_PROXY_TO_CANONICAL.get(symbol) or _HK_PROXY_TO_CANONICAL.get(norm_lp_sym, symbol)
    spec = ASSET_BY_SYMBOL.get(canon)
    lp_meta = ALL_LP_SYMBOL_META.get(symbol) or ALL_LP_SYMBOL_META.get(norm_lp_sym)
    if not spec and not lp_meta:
        raise HTTPException(status_code=404, detail=f"Unknown symbol: {symbol}")

    # If user clicked a LongPort HKEx proxy ticker or HF T+0 ticker (e.g. 7266.HK / 7552.HK / 3110.HK), render its actual HKEx K-line!
    if lp_meta and symbol not in ASSET_BY_SYMBOL:
        if lp_meta.lp_symbol in HF_LP_SYMBOL_META:
            h60 = load_hf_hourly_bars(lp_meta.lp_symbol, provider=_provider, allow_live_topup=False)
            if not h60.empty:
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
    # (Skip cash-parking bond buffer 511010.SH micro-sweeps so candlestick pins highlight alpha entries/exits cleanly)
    marker_by_date: Dict[str, dict] = {}
    if cat_name != "BOND" and symbol in ASSET_BY_SYMBOL:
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

    return JSONResponse(
        {
            "requested_symbol": symbol,
            "canonical_symbol": canon,
            "meta": meta_dict,
            "candles": candles,
            "trade_markers": sorted(marker_by_date.values(), key=lambda x: x["date"]),
            "attribution": attribution,
            "universe_nav": [{"symbol": s.symbol, "name": s.name, "market": s.market} for s in UNIVERSE],
        }
    )


@app.get("/api/signals")
def api_signals(account_id: str = Query("live_paper", pattern=ACCOUNT_QUERY_PATTERN)):
    fx = _provider.fetch_fx_hkdcny()
    quotes = _provider.fetch_live_quotes()
    live_prices = {s: q.price for s, q in quotes.items() if q.price > 0}
    open_df, high_df, low_df, close_df, vol_df, _t = _provider.load_universe_panels("2023-01-01")
    for s in close_df.columns:
        if s not in live_prices:
            live_prices[s] = float(close_df.iloc[-1][s])

    strat = AHStructuralAlphaStrategy(build_strategy_config(load_app_config()))
    today_s = dt.date.today().isoformat()
    d_state = read_json_safe(RUNTIME_DIR / "daemon_state.json", dict)
    lp = LongPortPaperBroker()
    used_lp = False
    if account_id == "longport_paper" and lp.is_configured():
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
                cooldown_symbols=active_lp_cd,
                extra_friction_by_symbol=LP_EXTRA_STAMP_FRICTION,
                open_df=open_df,
            )
            used_lp = True
        except Exception:
            used_lp = False

    if not used_lp:
        target_acc = "live_paper" if account_id == "longport_paper" else account_id
        broker = LocalPaperBroker(account_id=target_acc)
        positions = broker.get_positions(live_prices, fx)
        summary = broker.get_account_summary(live_prices, fx)
        cur_pos = {p.symbol: p.total_qty for p in positions}
        sellable = {p.symbol: p.total_qty for p in positions}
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
    return JSONResponse(plan.to_dict())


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
def api_hf_signals():
    fx = _provider.fetch_fx_hkdcny()
    lp_hf = LongPortHFT0PaperBroker()
    hf_px = {}
    cur_pos = {}
    eq_cny = 200_000.0
    mdd = 0.0
    if lp_hf.is_configured():
        try:
            hf_px = lp_hf.fetch_hk_prices(list(HF_LP_SYMBOL_META.keys()))
            s = lp_hf.get_account_summary(hf_px, fx)
            eq_cny = s.total_equity_cny
            mdd = s.max_drawdown_pct
            cur_pos = {p.symbol: p.total_qty for p in lp_hf.get_positions(hf_px, fx, sleeve_equity_cny=eq_cny)}
        except Exception:
            pass
    plan = AHIntradayMacroT0Strategy().build_live_hf_plan(
        live_prices_hkd=hf_px,
        current_positions=cur_pos,
        portfolio_equity_cny=eq_cny,
        fx_hkdcny=fx,
        current_drawdown_pct=mdd,
        provider=_provider,
        allow_live_topup=False,
    )
    return JSONResponse(plan.to_dict())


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
    ov_resp = api_overview(account_id=account_id)
    ov_data = json.loads(ov_resp.body.decode("utf-8"))
    res_data = read_json_safe(REPORT_FILE, dict)
    tearsheet = {
        "exported_at": dt.datetime.now().isoformat(timespec="seconds"),
        "system": "AH-Quant-Alpha Industrial Multi-Factor Desk",
        "account_id": account_id,
        "account_summary": ov_data.get("summary"),
        "pre_trade_and_portfolio_risk": ov_data.get("risk"),
        "target_allocation": ov_data.get("allocation"),
        "active_positions": ov_data.get("positions"),
        "execution_orders": ov_data.get("orders", [])[:30],
        "empirical_3yr_benchmark_comparison": res_data.get("strategies", []),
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
