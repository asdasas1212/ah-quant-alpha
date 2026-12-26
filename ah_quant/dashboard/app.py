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
from ah_quant.broker.longport_adapter import CN_TO_HK_PROXY, LongPortPaperBroker
from ah_quant.data.market_data import MarketDataProvider
from ah_quant.runner.paper_daemon import InteractiveReplaySession, PaperTradingDaemon
from ah_quant.strategy.factors import calc_atr, calc_rsi
from ah_quant.strategy.structural_alpha import AHStructuralAlphaStrategy, StrategyConfig
from ah_quant.universe import ASSET_BY_SYMBOL, UNIVERSE

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
STATIC_DIR = Path(__file__).resolve().parent / "static"
REPORT_FILE = PROJECT_ROOT / "data" / "reports" / "empirical_3yr_report.json"
HEARTBEAT_FILE = PROJECT_ROOT / "data" / "runtime" / "daemon_heartbeat.json"

app = FastAPI(title="AH-Quant-Alpha Institutional Terminal", version="2.0.0")
_provider = MarketDataProvider()
_replay = InteractiveReplaySession()

# Reverse lookup from LongPort HKEx proxy ticker (e.g. "3968.HK") back to canonical universe symbol ("600036.SH")
_HK_PROXY_TO_CANONICAL: Dict[str, str] = {}
for _cn_sym, _proxy in CN_TO_HK_PROXY.items():
    _HK_PROXY_TO_CANONICAL.setdefault(_proxy.lp_symbol, _cn_sym)
for _spec in UNIVERSE:
    if _spec.market == "HK":
        _code, _exch = _spec.symbol.split(".")
        _HK_PROXY_TO_CANONICAL[f"{int(_code)}.HK"] = _spec.symbol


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
            canon = _HK_PROXY_TO_CANONICAL.get(sym, sym)
            spec = ASSET_BY_SYMBOL.get(canon)
            alloc.append(
                {
                    "symbol": sym,
                    "chart_symbol": canon,
                    "name": p["name"],
                    "category": spec.category if spec else "EQUITY",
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
            canon = _HK_PROXY_TO_CANONICAL.get(sym, sym)
            spec = ASSET_BY_SYMBOL.get(canon)
            val_cny = abs(float(o.get("net_cash_delta_cny", 0.0)))
            alloc.append(
                {
                    "symbol": sym,
                    "chart_symbol": canon,
                    "name": o["name"],
                    "category": spec.category if spec else "EQUITY",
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


@app.get("/api/overview")
def api_overview(
    account_id: str = Query("longport_paper", pattern="^(longport_paper|walkforward_90d|live_paper)$")
):
    fx = _provider.fetch_fx_hkdcny()
    quotes = _provider.fetch_live_quotes()
    live_prices = {s: q.price for s, q in quotes.items() if q.price > 0}

    lp = LongPortPaperBroker()
    is_new_inception = False
    if account_id == "longport_paper" and lp.is_configured():
        summary = lp.get_account_summary(live_prices, fx)
        positions = [p.to_dict() for p in lp.get_positions(live_prices, fx)]
        orders = lp.get_orders(fx_hkdcny=fx)
        # Provide walk-forward 90d curve as pre-inception strategy trajectory when official account is on Day 0
        wf_nav = LocalPaperBroker(account_id="walkforward_90d").get_nav_history()
        if len(positions) == 0:
            is_new_inception = True
            nav_history = _enrich_nav_with_drawdown(wf_nav)
        else:
            nav_history = _enrich_nav_with_drawdown(
                [
                    {
                        "trade_date": dt.date.today().isoformat(),
                        "total_equity_cny": summary.total_equity_cny,
                        "total_return_pct": summary.total_return_pct,
                        "benchmark_return_pct": 0.0,
                    }
                ]
            )
    else:
        fallback_id = "walkforward_90d" if account_id == "longport_paper" else account_id
        broker = LocalPaperBroker(account_id=fallback_id)
        summary = broker.get_account_summary(live_prices, fx)
        positions = [p.to_dict() for p in broker.get_positions(live_prices, fx)]
        orders = broker.get_orders(limit=60)
        nav_history = _enrich_nav_with_drawdown(broker.get_nav_history())
        if len(nav_history) <= 1:
            is_new_inception = True
            nav_history = _enrich_nav_with_drawdown(LocalPaperBroker(account_id="walkforward_90d").get_nav_history())

    heartbeat = {}
    if HEARTBEAT_FILE.exists():
        try:
            heartbeat = json.loads(HEARTBEAT_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass

    live_stops = _compute_live_chandelier_stops()
    for p in positions:
        canon = _HK_PROXY_TO_CANONICAL.get(p["symbol"], p["symbol"])
        if canon in live_stops:
            p["stop_price"] = live_stops[canon]

    summary_dict = summary.to_dict()
    allocation = _build_allocation_blueprint(
        positions, orders, summary_dict["total_equity_cny"], summary_dict["cash_cny"]
    )
    now_dt = dt.datetime.now()
    return JSONResponse(
        {
            "server_time": now_dt.isoformat(timespec="seconds"),
            "cn_market_open": _provider.is_market_open("CN", now_dt),
            "hk_market_open": _provider.is_market_open("HK", now_dt),
            "fx_hkdcny": fx,
            "is_pre_inception_curve": is_new_inception,
            "heartbeat": heartbeat,
            "summary": summary_dict,
            "allocation": allocation,
            "positions": positions,
            "orders": orders,
            "nav_history": nav_history,
            "quotes": [q.to_dict() for q in quotes.values()],
        }
    )


@app.get("/api/kline/{symbol}")
def api_kline(symbol: str, bars: int = Query(120, ge=40, le=360)):
    canon = _HK_PROXY_TO_CANONICAL.get(symbol, symbol)
    spec = ASSET_BY_SYMBOL.get(canon)
    if not spec:
        raise HTTPException(status_code=404, detail=f"Unknown symbol: {symbol}")

    df = _provider.load_daily_history(spec, start_date="2023-01-01", refresh=False)
    if df.empty:
        raise HTTPException(status_code=404, detail=f"No price data for {canon}")

    close_s = df["close"]
    high_s = df["high"]
    low_s = df["low"]
    ma20 = close_s.rolling(20).mean()
    ma50 = close_s.rolling(50).mean()
    atr14 = calc_atr(df[["high"]], df[["low"]], df[["close"]], 14)["high"]
    # Recompute exact ATR14 series on single symbol
    prev_c = close_s.shift(1)
    tr = pd.concat([high_s - low_s, (high_s - prev_c).abs(), (low_s - prev_c).abs()], axis=1).max(axis=1)
    atr14_s = tr.ewm(alpha=1.0 / 14.0, adjust=False).mean()
    rh15 = high_s.rolling(15).max()
    chand = pd.concat([rh15 - 3.0 * atr14_s, ma50 * 0.975], axis=1).max(axis=1)
    rsi14_s = calc_rsi(df[["close"]], 14)["close"]

    tail = df.iloc[-bars:]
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

    return JSONResponse(
        {
            "requested_symbol": symbol,
            "canonical_symbol": canon,
            "meta": spec.to_dict(),
            "candles": candles,
        }
    )


@app.get("/api/signals")
def api_signals(account_id: str = Query("live_paper", pattern="^(longport_paper|walkforward_90d|live_paper)$")):
    fx = _provider.fetch_fx_hkdcny()
    quotes = _provider.fetch_live_quotes()
    live_prices = {s: q.price for s, q in quotes.items() if q.price > 0}
    _o, high_df, low_df, close_df, _v, _t = _provider.load_universe_panels("2023-01-01")
    for s in close_df.columns:
        if s not in live_prices:
            live_prices[s] = float(close_df.iloc[-1][s])

    target_acc = "live_paper" if account_id == "longport_paper" else account_id
    broker = LocalPaperBroker(account_id=target_acc)
    positions = broker.get_positions(live_prices, fx)
    summary = broker.get_account_summary(live_prices, fx)
    cur_pos = {p.symbol: p.total_qty for p in positions}
    sellable = {p.symbol: p.total_qty for p in positions}

    strat = AHStructuralAlphaStrategy(StrategyConfig())
    plan = strat.build_live_rebalance_plan(
        high_df,
        low_df,
        close_df,
        live_prices=live_prices,
        current_positions=cur_pos,
        available_sellable_qty=sellable,
        portfolio_equity_cny=summary.total_equity_cny,
        fx_hkdcny=fx,
    )
    return JSONResponse(plan.to_dict())


@app.get("/api/research")
def api_research():
    if REPORT_FILE.exists():
        data = json.loads(REPORT_FILE.read_text(encoding="utf-8"))
    else:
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
    return JSONResponse(
        {
            "active_mode": "longport" if lp_health.get("ready") else "local_paper",
            "local_engine": {
                "broker": "本地机构级 A+H 仿真撮合引擎 (SQLite 持久化)",
                "ready": True,
                "features": [
                    "A股 T+1 交割锁定 (当日买入冻结 t1_frozen_qty，次一交易日自动解冻)",
                    "港股 T+0 回转交易与实时港元/人民币 (whHKDCNY) 汇率折算",
                    "精确交易成本: A股万1.5佣金(最低5元)+卖出万5印花税; 港股万3佣金(最低15港元)+双边千1印花税; 场内ETF免印花税",
                    "A股 10%/20% 涨跌停封板拒单校验与各市场最小整手 (100/200/500/1000股) 约束",
                ],
            },
            "futu": futu_health,
            "longport": lp_health,
        }
    )


@app.post("/api/sync")
def api_force_sync():
    daemon = PaperTradingDaemon()
    status = daemon.sync_live_paper_account()
    return JSONResponse(status)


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
