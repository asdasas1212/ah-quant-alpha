"""
FastAPI Backend for A+H Quantitative Strategy & Paper Trading Terminal.

Endpoints:
- GET  /                   -> Interactive Quant Terminal Web UI
- GET  /api/overview       -> Live / Walk-Forward Paper Account Summary, Positions, Orders, NAV, Daemon Heartbeat
- GET  /api/signals        -> Multi-Factor Rankings (22 A+H Assets), Breadth Thermometer & Next Rebalance Plan
- GET  /api/research       -> 3-Year (2024-2026) Multi-Strategy Empirical Discovery & Out-of-Sample Report
- GET  /api/brokers        -> Official Broker Gateways Health & Configuration Diagnostics (Futu / LongPort)
- GET  /api/replay/status  -> Current Weekend Replay Sandbox State
- POST /api/replay/reset   -> Reset Weekend Replay Sandbox
- POST /api/replay/step    -> Step 1..N Trading Days in Weekend Replay Sandbox
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

from fastapi import FastAPI, Query
from fastapi.responses import FileResponse, JSONResponse

from ah_quant.backtest.engine import run_full_empirical_suite
from ah_quant.broker.futu_adapter import FutuPaperBroker
from ah_quant.broker.local_paper import LocalPaperBroker
from ah_quant.broker.longport_adapter import LongPortPaperBroker
from ah_quant.data.market_data import MarketDataProvider
from ah_quant.runner.paper_daemon import InteractiveReplaySession, PaperTradingDaemon
from ah_quant.strategy.structural_alpha import AHStructuralAlphaStrategy, StrategyConfig

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
STATIC_DIR = Path(__file__).resolve().parent / "static"
REPORT_FILE = PROJECT_ROOT / "data" / "reports" / "empirical_3yr_report.json"
HEARTBEAT_FILE = PROJECT_ROOT / "data" / "runtime" / "daemon_heartbeat.json"

app = FastAPI(title="A+H Structural Multi-Factor Quant & Paper Trading Terminal", version="1.0.0")
_provider = MarketDataProvider()
_replay = InteractiveReplaySession()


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
    if account_id == "longport_paper" and lp.is_configured():
        summary = lp.get_account_summary(live_prices, fx)
        positions = lp.get_positions(live_prices, fx)
        orders = lp.get_orders(fx_hkdcny=fx)
        nav_history = [
            {
                "trade_date": dt.date.today().isoformat(),
                "total_equity_cny": summary.total_equity_cny,
                "total_return_pct": summary.total_return_pct,
                "benchmark_return_pct": 0.0,
            }
        ]
    else:
        fallback_id = "walkforward_90d" if account_id == "longport_paper" else account_id
        broker = LocalPaperBroker(account_id=fallback_id)
        summary = broker.get_account_summary(live_prices, fx)
        positions = broker.get_positions(live_prices, fx)
        orders = broker.get_orders(limit=60)
        nav_history = broker.get_nav_history()

    heartbeat = {}
    if HEARTBEAT_FILE.exists():
        try:
            heartbeat = json.loads(HEARTBEAT_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass

    now_dt = dt.datetime.now()
    return JSONResponse(
        {
            "server_time": now_dt.isoformat(timespec="seconds"),
            "cn_market_open": _provider.is_market_open("CN", now_dt),
            "hk_market_open": _provider.is_market_open("HK", now_dt),
            "fx_hkdcny": fx,
            "heartbeat": heartbeat,
            "summary": summary.to_dict(),
            "positions": [p.to_dict() for p in positions],
            "orders": orders,
            "nav_history": nav_history,
            "quotes": [q.to_dict() for q in quotes.values()],
        }
    )


@app.get("/api/signals")
def api_signals(account_id: str = Query("live_paper", pattern="^(walkforward_90d|live_paper)$")):
    fx = _provider.fetch_fx_hkdcny()
    quotes = _provider.fetch_live_quotes()
    live_prices = {s: q.price for s, q in quotes.items() if q.price > 0}
    _o, high_df, low_df, close_df, _v, _t = _provider.load_universe_panels("2023-01-01")
    for s in close_df.columns:
        if s not in live_prices:
            live_prices[s] = float(close_df.iloc[-1][s])

    broker = LocalPaperBroker(account_id=account_id)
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
        return JSONResponse(data)
    report = run_full_empirical_suite()
    return JSONResponse(report)


@app.get("/api/brokers")
def api_brokers():
    futu_health = FutuPaperBroker().check_gateway_health()
    lp_health = LongPortPaperBroker().check_gateway_health()
    return JSONResponse(
        {
            "active_mode": "longport" if lp_health.get("ready") else "local_paper",
            "local_engine": {
                "broker": "本地机构级 A+H 高仿真模拟撮合引擎 (SQLite 持久化)",
                "ready": True,
                "features": [
                    "A股 T+1 交割冻结 (当日买入锁定 t1_frozen_qty，次一交易日自动解冻)",
                    "港股 T+0 日内回转 + 实时港元/人民币 (whHKDCNY) 汇率折算",
                    "精确交易摩擦: A股万1.5佣金(最低5元)+卖出万5印花税; 港股万3佣金(最低15港元)+双边千1印花税(向上取整至1港元); 场内ETF免印花税",
                    "A股 10%/20% 涨跌停封板拒单检验 + 各交易所最小整手 (100/200/500/1000股) 校验",
                    "非交易时段自动生成下个开盘日 PENDING_OPEN 预埋委托单，周一 09:30 自动扫单成交",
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
    return JSONResponse(_replay.get_status())


@app.post("/api/replay/reset")
def api_replay_reset(lookback_days: int = Query(120, ge=30, le=500)):
    return JSONResponse(_replay.reset(lookback_days=lookback_days))


@app.post("/api/replay/step")
def api_replay_step(days: int = Query(1, ge=1, le=30)):
    return JSONResponse(_replay.step(n_days=days))
