"""
Official LongPort OpenAPI (`longport >= 5.0`) Paper Trading Gateway Adapter.

Connects directly to LongPort's cloud-hosted Paper Account (`lb_papertrading`):
- Enforces an ironclad safety guard verifying `paper` account channel before any trade.
- Maps HK signals 1:1 (`00700.HK -> 700.HK`) and maps A-share signals to their exact
  HKEx-listed A-share ETF / H-share dual-listed counterparts (`CN_TO_HK_PROXY`) since
  LongPort's `lb_papertrading` matching engine executes on HKEx (`code=603305` on China Connect).
- Executes via HKEx Part A / Part B tick-quantized Marketable Limit Orders (`ask1` / `bid1`
  with slippage guard) + 60-second unfilled order chase (`replace_order` / cancel-and-replace).
- Tracks exact double-entry sleeve equity (realized + unrealized PnL + fees) in
  `data/runtime/longport_sleeve_state.json`.
"""
from __future__ import annotations

import datetime as dt
import json
import os
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
import requests
from dotenv import load_dotenv

from ah_quant.broker.base import AccountSummary, BasePaperBroker, OrderRecord, PositionRecord
from ah_quant.data.market_data import LiveQuote, MarketDataProvider
from ah_quant.execution.algo import (
    CHASEABLE_LP_STATUSES,
    OrderChaseTracker,
    compute_marketable_limit_price,
)
from ah_quant.notify.feishu import get_notifier
from ah_quant.risk.guardian import PreTradeRiskGuardian, append_audit_event
from ah_quant.universe import ASSET_BY_SYMBOL, UNIVERSE

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_SLEEVE_STATE_PATH = PROJECT_ROOT / "data" / "runtime" / "longport_sleeve_state.json"


@dataclass(frozen=True)
class HKProxySpec:
    lp_symbol: str       # LongPort HKEx ticker, e.g. "3968.HK"
    tencent_code: str    # Tencent quote code, e.g. "hk03968"
    name: str
    lot_size: int
    asset_type: str = "ETF"  # "ETF" (HKEx Part B spread table) or "STOCK" (HKEx Part A spread table)


# Institutional HKEx Cross-Market Execution Proxy Map for LongPort Paper Account (`lb_papertrading`)
CN_TO_HK_PROXY: Dict[str, HKProxySpec] = {
    "510300.SH": HKProxySpec("3188.HK", "hk03188", "华夏沪深三百", 200, "ETF"),
    "510500.SH": HKProxySpec("3188.HK", "hk03188", "华夏沪深三百", 200, "ETF"),
    "159915.SZ": HKProxySpec("3147.HK", "hk03147", "南方创业板", 200, "ETF"),
    "588000.SH": HKProxySpec("2832.HK", "hk02832", "博时科创50", 100, "ETF"),
    "512480.SH": HKProxySpec("3191.HK", "hk03191", "GX中国半导", 25, "ETF"),
    "512880.SH": HKProxySpec("6030.HK", "hk06030", "中信证券", 500, "STOCK"),
    "512890.SH": HKProxySpec("3110.HK", "hk03110", "GX恒生股息", 50, "ETF"),
    "518880.SH": HKProxySpec("3081.HK", "hk03081", "价值黄金", 100, "ETF"),
    "511010.SH": HKProxySpec("3053.HK", "hk03053", "A南方港元货币", 1, "ETF"),
    "600519.SH": HKProxySpec("2822.HK", "hk02822", "南方A50(茅台核心权重)", 200, "ETF"),
    "300750.SZ": HKProxySpec("1211.HK", "hk01211", "比亚迪股份", 100, "STOCK"),
    "600036.SH": HKProxySpec("3968.HK", "hk03968", "招商银行H股", 500, "STOCK"),
    "601899.SH": HKProxySpec("2899.HK", "hk02899", "紫金矿业H股", 500, "STOCK"),
    "600900.SH": HKProxySpec("3110.HK", "hk03110", "GX恒生股息(红利公用代理)", 50, "ETF"),
}

# Master metadata lookup by LongPort HKEx ticker (e.g. "3968.HK" -> HKProxySpec)
LP_SYMBOL_META: Dict[str, HKProxySpec] = {v.lp_symbol: v for v in CN_TO_HK_PROXY.values()}
for _spec in UNIVERSE:
    if _spec.market == "HK":
        _c, _ = _spec.symbol.split(".")
        _lp_s = f"{int(_c)}.HK"
        LP_SYMBOL_META[_lp_s] = HKProxySpec(
            lp_symbol=_lp_s,
            tencent_code=_spec.code,
            name=_spec.name,
            lot_size=_spec.lot_size,
            asset_type=_spec.asset_type,
        )

LP_SYMBOL_CN_NAMES: Dict[str, str] = {k: v.name.split("(")[0] for k, v in LP_SYMBOL_META.items()}
LP_CASH_ANCHOR_SYMBOL = "3053.HK"

ACTIVE_LP_ORDER_STATUSES = {
    "NotReported",
    "ReplacedNotReported",
    "ProtectedNotReported",
    "VarietiesNotReported",
    "WaitToNew",
    "New",
    "WaitToReplace",
    "PendingReplace",
    "Replaced",
    "PartialFilled",
}


def resolve_lp_instrument(strategy_symbol: str) -> HKProxySpec:
    """Resolve any strategy universe symbol (CN or HK) into a LongPort HKEx executable spec."""
    if strategy_symbol in CN_TO_HK_PROXY:
        return CN_TO_HK_PROXY[strategy_symbol]
    if strategy_symbol in LP_SYMBOL_META:
        return LP_SYMBOL_META[strategy_symbol]
    spec = ASSET_BY_SYMBOL.get(strategy_symbol)
    if "." in strategy_symbol:
        code, exch = strategy_symbol.split(".", 1)
    else:
        code, exch = strategy_symbol, "HK"
    lp_sym = f"{int(code)}.HK" if (exch == "HK" and code.isdigit()) else strategy_symbol
    if lp_sym in LP_SYMBOL_META:
        return LP_SYMBOL_META[lp_sym]
    t_code = f"hk{code.zfill(5)}" if exch == "HK" else (spec.code if spec else strategy_symbol.lower())
    return HKProxySpec(
        lp_symbol=lp_sym,
        tencent_code=t_code,
        name=spec.name if spec else lp_sym,
        lot_size=spec.lot_size if spec else 100,
        asset_type=spec.asset_type if spec else "STOCK",
    )


def compute_hk_proxy_chandelier_stops(provider: Optional[MarketDataProvider] = None, atr_mult: float = 3.0) -> Dict[str, float]:
    """
    Compute native HKD Chandelier ATR-14 trailing stop prices directly on each HKEx ticker's
    own HKD daily OHLC history (avoiding any CNY-vs-HKD currency mismatch on proxy ETFs).
    """
    prov = provider or MarketDataProvider()
    stops: Dict[str, float] = {}
    for lp_sym, meta in LP_SYMBOL_META.items():
        if lp_sym == LP_CASH_ANCHOR_SYMBOL:
            stops[lp_sym] = 0.0
            continue
        df = prov.load_proxy_daily_history(meta.tencent_code, lp_sym, start_date="2025-06-01", refresh=False)
        if len(df) < 55:
            continue
        c = df["close"]
        h = df["high"]
        lo = df["low"]
        prev_c = c.shift(1)
        tr = pd.concat([h - lo, (h - prev_c).abs(), (lo - prev_c).abs()], axis=1).max(axis=1)
        atr14 = float(tr.ewm(alpha=1.0 / 14.0, adjust=False).mean().iloc[-1])
        rh15 = float(h.rolling(15).max().iloc[-1])
        ma50 = float(c.rolling(50).mean().iloc[-1])
        stops[lp_sym] = round(max(rh15 - atr_mult * atr14, ma50 * 0.975), 4)
    return stops


class LongPortPaperBroker(BasePaperBroker):
    _shared_ctx = None
    _shared_token = ""

    def __init__(
        self,
        budget_cny: Optional[float] = None,
        sleeve_state_path: Optional[Path] = None,
        chase_state_path: Optional[Path] = None,
    ):
        if budget_cny is None:
            cfg_p = PROJECT_ROOT / "config" / "default_config.json"
            if cfg_p.exists():
                cfg_d = json.loads(cfg_p.read_text(encoding="utf-8"))
                budget_cny = float(cfg_d.get("longport_budget_cny", cfg_d.get("initial_capital_cny", 200_000.0)))
            else:
                budget_cny = 200_000.0
        self.budget_cny = float(budget_cny)
        self.budget_hkd = round(self.budget_cny / 0.852, 2)
        self.sleeve_state_path = Path(sleeve_state_path) if sleeve_state_path else DEFAULT_SLEEVE_STATE_PATH
        self.sleeve_state_path.parent.mkdir(parents=True, exist_ok=True)
        self.chase_tracker = OrderChaseTracker(state_path=chase_state_path)
        self._provider = MarketDataProvider()

    def _load_env(self) -> tuple[str, str, str]:
        load_dotenv(PROJECT_ROOT / ".env", override=True)
        if not os.getenv("HTTPS_PROXY"):
            import socket
            proxy_url = os.getenv("LONGPORT_HTTP_PROXY", "http://127.0.0.1:7897")
            try:
                with socket.create_connection(("127.0.0.1", 7897), timeout=0.2):
                    os.environ["HTTPS_PROXY"] = proxy_url
                    os.environ["HTTP_PROXY"] = proxy_url
            except OSError:
                pass
        ak = os.getenv("LONGPORT_APP_KEY", "").strip()
        sk = os.getenv("LONGPORT_APP_SECRET", "").strip()
        tk = os.getenv("LONGPORT_ACCESS_TOKEN", "").strip()
        return ak, sk, tk

    def is_configured(self) -> bool:
        ak, sk, tk = self._load_env()
        return bool(ak and sk and tk)

    def _make_config(self):
        import longport.openapi as lp
        ak, sk, tk = self._load_env()
        if not (ak and sk and tk):
            raise RuntimeError("Missing LONGPORT_APP_KEY, LONGPORT_APP_SECRET, or LONGPORT_ACCESS_TOKEN in .env")
        return lp.Config.from_apikey(
            ak,
            sk,
            tk,
            http_url="https://openapi.longportapp.com",
            quote_ws_url="wss://openapi-quote.longportapp.com/v2",
            trade_ws_url="wss://openapi-trade.longportapp.com/v2",
            quote_transport=lp.QuoteTransport.Http,
        )

    def _trade_ctx(self):
        from longport.openapi import TradeContext
        _ak, _sk, tk = self._load_env()
        if LongPortPaperBroker._shared_ctx is None or LongPortPaperBroker._shared_token != tk:
            LongPortPaperBroker._shared_ctx = TradeContext(self._make_config())
            LongPortPaperBroker._shared_token = tk
        return LongPortPaperBroker._shared_ctx

    def check_gateway_health(self) -> dict:
        pkg_installed = False
        try:
            import longport  # noqa: F401
            pkg_installed = True
        except ImportError:
            pass
        ak, sk, tk = self._load_env()
        has_keys = bool(ak and sk and tk)
        connected = False
        channel = ""
        hkd_cash = 0.0
        err_msg = ""
        hkd_frozen = 0.0
        if pkg_installed and has_keys:
            try:
                ctx = self._trade_ctx()
                pos_resp = ctx.stock_positions()
                channel = ",".join(str(c.account_channel) for c in pos_resp.channels) or "lb_papertrading"
                for b in ctx.account_balance():
                    for ci in b.cash_infos:
                        if str(ci.currency).upper() == "HKD":
                            hkd_cash = float(ci.available_cash)
                            hkd_frozen = float(ci.frozen_cash)
                connected = True
            except Exception as exc:
                err_msg = str(exc)

        hkd_equity = max(0.0, hkd_cash + hkd_frozen)
        return {
            "broker": "长桥证券官方模拟盘 (LongPort OpenAPI · lb_papertrading)",
            "longport_sdk_installed": pkg_installed,
            "api_credentials_configured": has_keys,
            "connected": connected,
            "account_channel": channel,
            "hkd_available_cash": hkd_cash,
            "hkd_equity_cash": hkd_equity,
            "error": err_msg,
            "ready": bool(pkg_installed and has_keys and connected),
            "setup_guide": [
                f"通道状态: {'已直连官方模拟账户 (' + channel + ') · 策略配置本金 ¥' + f'{self.budget_cny:,.0f}' if connected else '待配置 Access Token'}",
                "执行算法: 港交所 Part A/B 最小报价单位量化 · 对手买一/卖一可成交限价单 + 60秒未成交自动改单追单",
                "实盘隔离锁: 强制校验 account_channel 含 'paper' 模拟标识方可提交委托，严防误触实盘资金",
            ],
        }

    def fetch_hk_quotes(self, lp_symbols: List[str]) -> Dict[str, LiveQuote]:
        return self._provider.fetch_hk_l1_quotes(lp_symbols)

    def fetch_hk_prices(self, lp_symbols: List[str]) -> Dict[str, float]:
        """Fast batch HKD price lookup via Tencent quote endpoint."""
        quotes = self.fetch_hk_quotes(lp_symbols)
        return {sym: q.price for sym, q in quotes.items() if q.price > 0}

    def _assert_paper_channel(self, ctx) -> str:
        pos_resp = ctx.stock_positions()
        channels = [str(c.account_channel) for c in pos_resp.channels]
        for ch_name in channels:
            if ch_name and "paper" not in ch_name.lower():
                raise RuntimeError(f"Safety guard blocked order on non-paper channel: {ch_name}")
        return channels[0] if channels else "lb_papertrading"

    def _load_sleeve_state(self) -> dict:
        if self.sleeve_state_path.exists():
            try:
                return json.loads(self.sleeve_state_path.read_text(encoding="utf-8"))
            except Exception:
                pass
        return {}

    def _save_sleeve_state(self, state: dict) -> None:
        self.sleeve_state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")

    def reconcile_sleeve_equity(
        self,
        account_total_hkd: float,
        positions_mv_hkd: float,
        pending_buy_hkd: float,
        has_any_fills_or_positions: bool,
        fx_hkdcny: float,
        trade_date: Optional[str] = None,
    ) -> dict:
        """
        Double-entry sleeve accounting for LongPort's shared HK$1,000,000 paper cash pool:
        Anchors `inception_account_total_hkd` before fills occur so all subsequent realized PnL,
        unrealized PnL, partial fills, and LongPort brokerage/stamp-duty fees are captured
        accurately without FX drift on uninvested non-sleeve cash.
        """
        d_str = trade_date or dt.date.today().isoformat()
        state = self._load_sleeve_state()
        init_cny = round(self.budget_cny, 2)

        need_reanchor = (
            not state
            or (not has_any_fills_or_positions and not state.get("active_trading_started", False))
            or (not has_any_fills_or_positions and abs(float(state.get("budget_cny", 0.0)) - init_cny) > 1.0)
        )
        if need_reanchor:
            state = {
                "budget_cny": init_cny,
                "inception_account_total_hkd": round(float(account_total_hkd), 2),
                "active_trading_started": bool(has_any_fills_or_positions),
                "created_at": dt.datetime.now().isoformat(timespec="seconds"),
                "nav_history": {},
            }

        if has_any_fills_or_positions:
            state["active_trading_started"] = True

        inception_hkd = float(state.get("inception_account_total_hkd", account_total_hkd))
        if state.get("active_trading_started", False):
            sleeve_pnl_hkd = float(account_total_hkd) - inception_hkd
        else:
            sleeve_pnl_hkd = 0.0

        tot_eq_cny = round(init_cny + sleeve_pnl_hkd * fx_hkdcny, 2)
        pos_val_cny = round(positions_mv_hkd * fx_hkdcny, 2)
        pending_buy_cny = round(pending_buy_hkd * fx_hkdcny, 2)
        free_cash_cny = round(max(0.0, tot_eq_cny - pos_val_cny - pending_buy_cny), 2)
        tot_ret_pct = round((tot_eq_cny / init_cny - 1.0) * 100.0, 2) if init_cny > 0 else 0.0

        nav_map: Dict[str, dict] = state.setdefault("nav_history", {})
        if state.get("active_trading_started", False):
            nav_map[d_str] = {
                "trade_date": d_str,
                "cash_cny": free_cash_cny,
                "positions_value_cny": pos_val_cny,
                "total_equity_cny": tot_eq_cny,
                "total_return_pct": tot_ret_pct,
                "benchmark_return_pct": 0.0,
            }

        sorted_dates = sorted(nav_map.keys())
        eq_series = [init_cny] + [float(nav_map[k]["total_equity_cny"]) for k in sorted_dates] + [tot_eq_cny]
        peak = init_cny
        mdd = 0.0
        for v in eq_series:
            peak = max(peak, v)
            if peak > 0:
                mdd = min(mdd, (v / peak - 1.0) * 100.0)

        prev_dates = [k for k in sorted_dates if k < d_str]
        prev_eq = float(nav_map[prev_dates[-1]]["total_equity_cny"]) if prev_dates else init_cny
        daily_pnl_cny = round(tot_eq_cny - prev_eq, 2)
        daily_ret_pct = round((tot_eq_cny / prev_eq - 1.0) * 100.0, 2) if prev_eq > 0 else 0.0

        self._save_sleeve_state(state)
        return {
            "initial_capital_cny": init_cny,
            "cash_cny": free_cash_cny,
            "positions_value_cny": pos_val_cny,
            "total_equity_cny": tot_eq_cny,
            "total_pnl_cny": round(tot_eq_cny - init_cny, 2),
            "total_return_pct": tot_ret_pct,
            "daily_pnl_cny": daily_pnl_cny,
            "daily_return_pct": daily_ret_pct,
            "max_drawdown_pct": round(mdd, 2),
            "nav_history": [nav_map[k] for k in sorted_dates],
            "active_trading_started": bool(state.get("active_trading_started", False)),
        }

    def get_nav_history(self) -> List[dict]:
        state = self._load_sleeve_state()
        nav_map = state.get("nav_history", {})
        return [nav_map[k] for k in sorted(nav_map.keys())]

    def get_positions(self, live_prices: Dict[str, float], fx_hkdcny: float) -> List[PositionRecord]:
        ctx = self._trade_ctx()
        resp = ctx.stock_positions()
        raw_items = []
        for ch in resp.channels:
            for p in ch.positions:
                qty = int(float(p.quantity))
                if qty > 0:
                    raw_items.append(p)

        hk_prices = self.fetch_hk_prices([str(p.symbol) for p in raw_items])
        hk_stops = compute_hk_proxy_chandelier_stops(self._provider) if raw_items else {}
        out: List[PositionRecord] = []
        tot_mv_cny = 0.0
        staged = []
        for p in raw_items:
            sym = str(p.symbol)
            qty = int(float(p.quantity))
            avail = int(float(p.available_quantity))
            avg_c = float(p.cost_price)
            px = hk_prices.get(sym, live_prices.get(sym, avg_c))
            mv_cny = qty * px * fx_hkdcny
            pnl_cny = qty * (px - avg_c) * fx_hkdcny
            pnl_pct = ((px / avg_c) - 1.0) * 100.0 if avg_c > 0 else 0.0
            tot_mv_cny += mv_cny
            cn_name = LP_SYMBOL_CN_NAMES.get(sym) or str(p.symbol_name)
            staged.append((sym, cn_name, qty, avail, avg_c, px, mv_cny, pnl_cny, pnl_pct))

        base_cny = max(self.budget_cny, tot_mv_cny)
        for sym, s_name, qty, avail, avg_c, px, mv_cny, pnl_cny, pnl_pct in staged:
            out.append(
                PositionRecord(
                    symbol=sym,
                    name=s_name,
                    market="HK",
                    currency="HKD",
                    total_qty=qty,
                    sellable_qty=avail,
                    t1_frozen_qty=max(0, qty - avail),
                    avg_cost=round(avg_c, 4),
                    market_price=round(px, 4),
                    fx_rate=round(fx_hkdcny, 4),
                    market_value_cny=round(mv_cny, 2),
                    unrealized_pnl_cny=round(pnl_cny, 2),
                    unrealized_pnl_pct=round(pnl_pct, 2),
                    weight_pct=round((mv_cny / base_cny) * 100.0, 2) if base_cny > 0 else 0.0,
                    stop_price=hk_stops.get(sym, 0.0),
                    last_buy_date="",
                )
            )
        out.sort(key=lambda x: x.market_value_cny, reverse=True)
        return out

    def get_orders(self, fx_hkdcny: float = 0.852) -> List[dict]:
        ctx = self._trade_ctx()
        today_list = ctx.today_orders()
        out: List[dict] = []
        for o in today_list:
            status_raw = str(o.status).split(".")[-1]
            ui_status = "PENDING_OPEN" if status_raw in ACTIVE_LP_ORDER_STATUSES else status_raw.upper()
            side_s = "BUY" if "Buy" in str(o.side) else "SELL"
            qty = int(float(o.quantity))
            exec_qty = int(float(getattr(o, "executed_quantity", 0) or 0))
            px = float(o.executed_price or o.price or 0.0)
            notional_cny = round(qty * px * fx_hkdcny, 2)
            sub_at = str(o.submitted_at)[:19] if getattr(o, "submitted_at", None) else dt.datetime.now().isoformat(timespec="seconds")
            lp_sym_str = str(o.symbol)
            cn_name = LP_SYMBOL_CN_NAMES.get(lp_sym_str) or str(getattr(o, "stock_name", lp_sym_str))
            raw_remark = str(getattr(o, "remark", "") or "").strip()
            out.append(
                {
                    "order_id": str(o.order_id),
                    "account_id": "longport_paper",
                    "trade_date": sub_at[:10],
                    "created_at": sub_at,
                    "symbol": lp_sym_str,
                    "name": cn_name,
                    "market": "HK",
                    "currency": str(getattr(o, "currency", "HKD")),
                    "side": side_s,
                    "qty": qty,
                    "executed_qty": exec_qty,
                    "ref_price": float(o.price or px),
                    "fill_price": px,
                    "commission": 0.0,
                    "stamp_duty": 0.0,
                    "exchange_levy": 0.0,
                    "total_fee_cny": 0.0,
                    "fx_rate": fx_hkdcny,
                    "net_cash_delta_cny": -notional_cny if side_s == "BUY" else notional_cny,
                    "status": ui_status,
                    "raw_status": status_raw,
                    "reason": f"官方单号 #{o.order_id} · {status_raw}" + (f" · {raw_remark}" if raw_remark else ""),
                }
            )
        out.sort(
            key=lambda r: (
                0 if r["status"] == "PENDING_OPEN" else (1 if r["status"] == "FILLED" else 2),
                r["created_at"],
            )
        )
        return out

    def get_account_summary(self, live_prices: Dict[str, float], fx_hkdcny: float) -> AccountSummary:
        ctx = self._trade_ctx()
        balances = ctx.account_balance()
        hkd_avail = self.budget_hkd
        hkd_frozen = 0.0
        if balances:
            for ci in balances[0].cash_infos:
                if str(ci.currency).upper() == "HKD":
                    hkd_avail = float(ci.available_cash)
                    hkd_frozen = float(ci.frozen_cash)
                    break

        positions = self.get_positions(live_prices, fx_hkdcny)
        orders = self.get_orders(fx_hkdcny)
        pending_cnt = sum(1 for o in orders if o["status"] == "PENDING_OPEN")
        has_fills = any(o["status"] == "FILLED" or int(o.get("executed_qty", 0)) > 0 for o in orders)
        pending_buy_hkd = sum(
            float(o["qty"] - int(o.get("executed_qty", 0))) * float(o["ref_price"])
            for o in orders
            if o["status"] == "PENDING_OPEN" and o["side"] == "BUY"
        )
        positions_mv_hkd = sum(p.total_qty * p.market_price for p in positions)
        account_total_hkd = hkd_avail + hkd_frozen + positions_mv_hkd

        self.budget_hkd = round(self.budget_cny / max(fx_hkdcny, 0.5), 2)
        ledger = self.reconcile_sleeve_equity(
            account_total_hkd=account_total_hkd,
            positions_mv_hkd=positions_mv_hkd,
            pending_buy_hkd=pending_buy_hkd,
            has_any_fills_or_positions=bool(positions or has_fills),
            fx_hkdcny=fx_hkdcny,
        )

        return AccountSummary(
            account_id="longport_paper",
            broker_name="长桥证券官方模拟盘 (LongPort OpenAPI · lb_papertrading)",
            as_of_time=dt.datetime.now().isoformat(timespec="seconds"),
            initial_capital_cny=ledger["initial_capital_cny"],
            cash_cny=ledger["cash_cny"],
            positions_value_cny=ledger["positions_value_cny"],
            total_equity_cny=ledger["total_equity_cny"],
            total_pnl_cny=ledger["total_pnl_cny"],
            total_return_pct=ledger["total_return_pct"],
            daily_pnl_cny=ledger["daily_pnl_cny"],
            daily_return_pct=ledger["daily_return_pct"],
            max_drawdown_pct=ledger["max_drawdown_pct"],
            cumulative_fees_cny=0.0,
            fx_hkdcny=round(fx_hkdcny, 4),
            position_count=len(positions),
            pending_order_count=pending_cnt,
        )

    def place_order(
        self,
        symbol: str,
        side: str,
        qty: int,
        market_price: float,
        fx_hkdcny: float,
        trade_date: str,
        prev_close: Optional[float] = None,
        stop_price: float = 0.0,
        reason: str = "",
        queue_if_closed: bool = False,
        is_market_open: Optional[bool] = None,
        bid1: float = 0.0,
        ask1: float = 0.0,
        is_urgent_stop: bool = False,
        chase_attempt: int = 0,
    ) -> OrderRecord:
        from longport.openapi import OrderSide, OrderType, TimeInForceType

        proxy = resolve_lp_instrument(symbol)
        ctx = self._trade_ctx()
        self._assert_paper_channel(ctx)

        mkt_open = self._provider.is_market_open("HK") if is_market_open is None else bool(is_market_open)
        mlo = compute_marketable_limit_price(
            side=side.upper(),
            market="HK",
            asset_type=proxy.asset_type,
            last_price=market_price,
            bid1=bid1,
            ask1=ask1,
            ref_price=market_price,
            is_market_open=mkt_open,
            is_urgent_stop=is_urgent_stop,
            chase_attempt=chase_attempt,
        )
        sub_px = mlo.limit_price

        lp_side = OrderSide.Buy if side.upper() == "BUY" else OrderSide.Sell
        tag_prefix = "AHStop" if is_urgent_stop else "AHAlpha"
        safe_remark = f"{tag_prefix} {proxy.lp_symbol} {side.upper()}"[:48]
        resp = ctx.submit_order(
            symbol=proxy.lp_symbol,
            order_type=OrderType.LO,
            side=lp_side,
            submitted_quantity=Decimal(str(int(qty))),
            time_in_force=TimeInForceType.Day,
            submitted_price=Decimal(f"{sub_px:.4f}".rstrip("0").rstrip(".") if "." in f"{sub_px:.4f}" else str(sub_px)),
            remark=safe_remark,
        )
        oid_s = str(resp.order_id)
        self.chase_tracker.register_order(
            order_id=oid_s,
            symbol=proxy.lp_symbol,
            side=side.upper(),
            asset_type=proxy.asset_type,
            ref_price=market_price,
            submitted_price=sub_px,
            is_urgent_stop=is_urgent_stop,
            attempts=chase_attempt,
        )
        return OrderRecord(
            order_id=oid_s,
            account_id="longport_paper",
            trade_date=trade_date,
            created_at=dt.datetime.now().isoformat(timespec="seconds"),
            symbol=proxy.lp_symbol,
            name=proxy.name,
            market="HK",
            currency="HKD",
            side=side.upper(),
            qty=qty,
            ref_price=round(market_price, 4),
            fill_price=sub_px,
            commission=0.0,
            stamp_duty=0.0,
            exchange_levy=0.0,
            total_fee_cny=0.0,
            fx_rate=fx_hkdcny,
            net_cash_delta_cny=round((-1 if side.upper() == "BUY" else 1) * qty * sub_px * fx_hkdcny, 2),
            status="PENDING_OPEN",
            reason=reason,
        )

    def chase_stale_orders(
        self,
        timeout_seconds: float = 60.0,
        max_attempts: int = 3,
        now_ts: Optional[float] = None,
        force_market_open: bool = False,
    ) -> List[dict]:
        """
        Inspect live resting LongPort orders during HKEx continuous auction:
        If any order remains unfilled for >= `timeout_seconds` (60s), automatically step
        to the latest L1 counter-party touch (`ask1` / `bid1`) via `replace_order`
        (falling back to `cancel_order` + `submit_order` if exchange requires fresh order ID).
        Never modifies pre-open `NotReported` orders while market is closed.
        """
        from longport.openapi import OrderSide, OrderType, TimeInForceType

        if not force_market_open and not self._provider.is_market_open("HK"):
            return []

        ctx = self._trade_ctx()
        self._assert_paper_channel(ctx)
        raw_orders = ctx.today_orders()
        candidates = [
            o for o in raw_orders
            if str(o.status).split(".")[-1] in CHASEABLE_LP_STATUSES
        ]
        if not candidates:
            return []

        quotes = self.fetch_hk_quotes([str(o.symbol) for o in candidates])
        chased_events: List[dict] = []

        for o in candidates:
            oid = str(o.order_id)
            lp_sym = str(o.symbol)
            status_raw = str(o.status).split(".")[-1]
            side_u = "BUY" if "Buy" in str(o.side) else "SELL"
            tot_qty = int(float(o.quantity))
            exec_qty = int(float(getattr(o, "executed_quantity", 0) or 0))
            rem_qty = max(0, tot_qty - exec_qty)
            if rem_qty <= 0:
                continue

            old_px = float(o.price or 0.0)
            meta = resolve_lp_instrument(lp_sym)
            remark_s = str(getattr(o, "remark", "") or "")
            is_stop = ("AHStop" in remark_s) or ("止损" in remark_s)
            sub_at_s = str(o.submitted_at)[:19] if getattr(o, "submitted_at", None) else ""

            entry = self.chase_tracker.get_entry(
                order_id=oid,
                symbol=lp_sym,
                side=side_u,
                asset_type=meta.asset_type,
                current_price=old_px,
                submitted_at_str=sub_at_s,
                is_urgent_stop=is_stop,
                now_ts=now_ts,
            )
            if not self.chase_tracker.should_chase(
                entry,
                raw_status=status_raw,
                now_ts=now_ts,
                timeout_seconds=timeout_seconds,
                max_attempts=max_attempts,
            ):
                continue

            q = quotes.get(lp_sym)
            last_px = q.price if (q and q.price > 0) else old_px
            bid1 = q.bid1 if (q and q.bid1 > 0) else last_px
            ask1 = q.ask1 if (q and q.ask1 > 0) else last_px
            next_attempt = int(entry.get("attempts", 0)) + 1

            mlo = compute_marketable_limit_price(
                side=side_u,
                market="HK",
                asset_type=meta.asset_type,
                last_price=last_px,
                bid1=bid1,
                ask1=ask1,
                ref_price=float(entry.get("ref_price", old_px)),
                is_market_open=True,
                is_urgent_stop=bool(entry.get("is_urgent_stop", is_stop)),
                chase_attempt=next_attempt,
            )
            new_px = mlo.limit_price
            dec_px_str = f"{new_px:.4f}".rstrip("0").rstrip(".") if "." in f"{new_px:.4f}" else str(new_px)

            # If price unchanged (already at slippage guard ceiling/floor), advance timestamp without wasting an API call
            if abs(new_px - old_px) < 1e-6:
                self.chase_tracker.record_chase_replacement(oid, oid, new_px, now_ts=now_ts)
                continue

            new_oid = oid
            try:
                ctx.replace_order(
                    order_id=oid,
                    quantity=Decimal(str(tot_qty)),
                    price=Decimal(dec_px_str),
                )
            except Exception:
                # Fallback: cancel remaining order and immediately submit marketable replacement for unfilled shares
                ctx.cancel_order(oid)
                lp_side = OrderSide.Buy if side_u == "BUY" else OrderSide.Sell
                tag_p = "AHStop" if entry.get("is_urgent_stop") else "AHChase"
                rep = ctx.submit_order(
                    symbol=lp_sym,
                    order_type=OrderType.LO,
                    side=lp_side,
                    submitted_quantity=Decimal(str(rem_qty)),
                    time_in_force=TimeInForceType.Day,
                    submitted_price=Decimal(dec_px_str),
                    remark=f"{tag_p}#{next_attempt} {lp_sym}"[:48],
                )
                new_oid = str(rep.order_id)

            self.chase_tracker.record_chase_replacement(oid, new_oid, new_px, now_ts=now_ts)
            ev = {
                "symbol": lp_sym,
                "name": meta.name,
                "side": side_u,
                "qty": rem_qty,
                "old_price": old_px,
                "new_price": new_px,
                "attempt": next_attempt,
                "old_order_id": oid,
                "new_order_id": new_oid,
                "is_urgent_stop": bool(entry.get("is_urgent_stop", is_stop)),
            }
            append_audit_event("ORDER_CHASE_REPLACED", ev)
            get_notifier().notify_order_chased(**ev)
            chased_events.append(ev)

        return chased_events

    def check_intraday_stops(self, fx_hkdcny: float, trade_date: str) -> List[OrderRecord]:
        """
        Monitor held LongPort HKEx positions during live trading hours against native HKD
        Chandelier ATR-14 trailing stops and submit immediate Marketable Limit SELLs on breach.
        """
        if not self._provider.is_market_open("HK"):
            return []

        ctx = self._trade_ctx()
        self._assert_paper_channel(ctx)
        pos_resp = ctx.stock_positions()
        held_items = []
        for ch in pos_resp.channels:
            for p in ch.positions:
                avail = int(float(p.available_quantity))
                if avail > 0 and str(p.symbol) != LP_CASH_ANCHOR_SYMBOL:
                    held_items.append((str(p.symbol), avail))
        if not held_items:
            return []

        open_sell_syms = {
            str(o.symbol)
            for o in ctx.today_orders()
            if str(o.status).split(".")[-1] in ACTIVE_LP_ORDER_STATUSES and "Sell" in str(o.side)
        }
        hk_quotes = self.fetch_hk_quotes([s for s, _ in held_items])
        hk_stops = compute_hk_proxy_chandelier_stops(self._provider)
        triggered: List[OrderRecord] = []

        for lp_sym, avail_q in held_items:
            if lp_sym in open_sell_syms:
                continue
            stop_px = hk_stops.get(lp_sym, 0.0)
            q = hk_quotes.get(lp_sym)
            if not q or q.price <= 0 or stop_px <= 0:
                continue
            if q.price < stop_px:
                meta = resolve_lp_instrument(lp_sym)
                sell_q = (avail_q // meta.lot_size) * meta.lot_size
                if sell_q < meta.lot_size:
                    continue
                rec = self.place_order(
                    symbol=lp_sym,
                    side="SELL",
                    qty=sell_q,
                    market_price=q.price,
                    fx_hkdcny=fx_hkdcny,
                    trade_date=trade_date,
                    stop_price=stop_px,
                    reason=f"盘中触发ATR吊灯止损 (现价 HK${q.price:.3f} < 止损线 HK${stop_px:.3f})",
                    is_market_open=True,
                    bid1=q.bid1,
                    ask1=q.ask1,
                    is_urgent_stop=True,
                )
                append_audit_event(
                    "LONGPORT_INTRADAY_STOP_LOSS",
                    {
                        "order_id": rec.order_id,
                        "symbol": lp_sym,
                        "qty": sell_q,
                        "trigger_price": q.price,
                        "stop_line": stop_px,
                        "limit_price": rec.fill_price,
                    },
                )
                get_notifier().notify_stop_loss(
                    symbol=lp_sym,
                    name=meta.name,
                    qty=sell_q,
                    trigger_price=q.price,
                    stop_line=stop_px,
                    limit_price=rec.fill_price,
                    account_label="长桥官方模拟盘 (lb_papertrading)",
                )
                triggered.append(rec)

        return triggered

    def sync_target_weights(
        self,
        target_weights: Dict[str, float],
        fx_hkdcny: float,
        trade_date: str,
        cooldown_lp_symbols: Optional[set[str]] = None,
    ) -> List[OrderRecord]:
        """
        Translate strategy target weights into exact HKEx board-lot Marketable Limit Orders on
        LongPort's official `lb_papertrading` account, with full idempotency check against open orders.
        """
        ctx = self._trade_ctx()
        self._assert_paper_channel(ctx)
        blocked_syms = cooldown_lp_symbols or set()
        mkt_open = self._provider.is_market_open("HK")

        # Aggregate target weights by mapped LongPort HKEx ticker (in case two CN signals share an ETF proxy)
        agg_weights: Dict[str, float] = {}
        proxy_meta: Dict[str, HKProxySpec] = {}
        source_map: Dict[str, List[str]] = {}
        for strat_sym, w in target_weights.items():
            if w <= 0.005:
                continue
            p = resolve_lp_instrument(strat_sym)
            if p.lp_symbol in blocked_syms and p.lp_symbol != LP_CASH_ANCHOR_SYMBOL:
                continue
            agg_weights[p.lp_symbol] = agg_weights.get(p.lp_symbol, 0.0) + float(w)
            proxy_meta[p.lp_symbol] = p
            source_map.setdefault(p.lp_symbol, []).append(strat_sym)

        # Current positions & open active orders on LongPort Paper Account
        pos_resp = ctx.stock_positions()
        cur_qty: Dict[str, int] = {}
        avail_qty: Dict[str, int] = {}
        for ch in pos_resp.channels:
            for pos in ch.positions:
                s = str(pos.symbol)
                q_i = int(float(pos.quantity))
                if q_i > 0:
                    cur_qty[s] = q_i
                    avail_qty[s] = int(float(pos.available_quantity))

        self.budget_hkd = round(self.budget_cny / max(fx_hkdcny, 0.5), 2)
        open_order_syms: set[str] = set()
        active_orders = []
        for o in ctx.today_orders():
            st = str(o.status).split(".")[-1]
            if st in ACTIVE_LP_ORDER_STATUSES:
                open_order_syms.add(str(o.symbol))
                active_orders.append(o)

        # Pre-trade budget reconciliation: if open pending buy orders exceed current budget_hkd * 1.02
        # (e.g. after user changes configured principal from 100w to 20w), cancel stale orders cleanly to resize!
        pending_buy_hkd = sum(
            float(int(float(o.quantity)) - int(float(getattr(o, "executed_quantity", 0) or 0))) * float(o.price or 0.0)
            for o in active_orders
            if "Buy" in str(o.side)
        )
        has_oversized_leg = any(
            "Buy" in str(o.side) and float(o.quantity) * float(o.price or 0.0) > self.budget_hkd * 0.45
            for o in active_orders
        )
        if not cur_qty and (pending_buy_hkd > self.budget_hkd * 1.02 or has_oversized_leg):
            for o in list(active_orders):
                if "Buy" in str(o.side):
                    ctx.cancel_order(str(o.order_id))
                    open_order_syms.discard(str(o.symbol))
                    append_audit_event(
                        "BUDGET_RESIZE_CANCEL",
                        {"order_id": str(o.order_id), "symbol": str(o.symbol), "new_budget_hkd": self.budget_hkd},
                    )
            pending_buy_hkd = 0.0

        all_lp_syms = sorted(set(agg_weights.keys()) | set(cur_qty.keys()))
        hk_quotes = self.fetch_hk_quotes(all_lp_syms)
        hk_prices = {s: q.price for s, q in hk_quotes.items() if q.price > 0}

        # Use live sleeve equity (budget + realized/unrealized PnL) so sizing compounds accurately
        balances = ctx.account_balance()
        hkd_avail, hkd_frozen = self.budget_hkd, 0.0
        if balances:
            for ci in balances[0].cash_infos:
                if str(ci.currency).upper() == "HKD":
                    hkd_avail = float(ci.available_cash)
                    hkd_frozen = float(ci.frozen_cash)
                    break
        invested_hkd = sum(cur_qty.get(s, 0) * hk_prices.get(s, 0.0) for s in cur_qty)
        ledger = self.reconcile_sleeve_equity(
            account_total_hkd=hkd_avail + hkd_frozen + invested_hkd,
            positions_mv_hkd=invested_hkd,
            pending_buy_hkd=pending_buy_hkd,
            has_any_fills_or_positions=bool(cur_qty),
            fx_hkdcny=fx_hkdcny,
            trade_date=trade_date,
        )
        effective_sleeve_hkd = round(ledger["total_equity_cny"] / max(fx_hkdcny, 0.5), 2)

        submitted: List[OrderRecord] = []
        est_freed_sell_hkd = 0.0
        # 1. Process SELLs first
        for lp_sym in all_lp_syms:
            if lp_sym in open_order_syms:
                continue
            held = cur_qty.get(lp_sym, 0)
            if held <= 0:
                continue
            q_obj = hk_quotes.get(lp_sym)
            px = q_obj.price if q_obj else 0.0
            if px <= 0:
                continue
            meta = proxy_meta.get(lp_sym) or resolve_lp_instrument(lp_sym)
            lot = meta.lot_size
            tw = agg_weights.get(lp_sym, 0.0)
            tgt_lots = int((effective_sleeve_hkd * 0.985 * tw) // (px * lot)) if tw > 0 else 0
            tgt_q = tgt_lots * lot
            cur_w = (held * px) / max(effective_sleeve_hkd, 1.0)
            if tw > 0 and abs(tw - cur_w) < 0.04:
                continue
            if held - tgt_q >= lot:
                sell_q = min(avail_qty.get(lp_sym, held), ((held - tgt_q) // lot) * lot)
                if sell_q >= lot:
                    rec = self.place_order(
                        symbol=lp_sym,
                        side="SELL",
                        qty=sell_q,
                        market_price=px,
                        fx_hkdcny=fx_hkdcny,
                        trade_date=trade_date,
                        reason="AH-Quant-Alpha 组合轮动调仓卖出",
                        is_market_open=mkt_open,
                        bid1=q_obj.bid1 if q_obj else px,
                        ask1=q_obj.ask1 if q_obj else px,
                    )
                    est_freed_sell_hkd += sell_q * rec.fill_price * 0.996
                    submitted.append(rec)

        # 2. Process BUYs through Independent Pre-Trade Risk Guardian (Zero-Margin Sequential Cash Cap)
        remaining_sleeve_hkd = max(0.0, effective_sleeve_hkd - invested_hkd - pending_buy_hkd + est_freed_sell_hkd)

        proposed_buys = []
        for lp_sym, tw in sorted(agg_weights.items(), key=lambda x: -x[1]):
            if lp_sym in open_order_syms:
                continue
            p = proxy_meta[lp_sym]
            q_obj = hk_quotes.get(lp_sym)
            px = q_obj.price if q_obj else 0.0
            if px <= 0:
                continue
            held = cur_qty.get(lp_sym, 0)
            cur_w = (held * px) / max(effective_sleeve_hkd, 1.0)
            if held > 0 and abs(tw - cur_w) < 0.04:
                continue
            # Size lots using marketable limit order price so cash reservation never overflows!
            mlo_est = compute_marketable_limit_price(
                side="BUY",
                market="HK",
                asset_type=p.asset_type,
                last_price=px,
                bid1=q_obj.bid1 if q_obj else px,
                ask1=q_obj.ask1 if q_obj else px,
                ref_price=px,
                is_market_open=mkt_open,
            )
            order_px = mlo_est.limit_price
            budget_for_sym = effective_sleeve_hkd * 0.985 * tw
            tgt_lots = int(budget_for_sym // (order_px * p.lot_size))
            tgt_q = tgt_lots * p.lot_size
            delta_q = ((tgt_q - held) // p.lot_size) * p.lot_size
            if delta_q >= p.lot_size:
                proposed_buys.append(
                    {
                        "lp_symbol": lp_sym,
                        "price": order_px,
                        "raw_last": px,
                        "bid1": q_obj.bid1 if q_obj else px,
                        "ask1": q_obj.ask1 if q_obj else px,
                        "lot_size": p.lot_size,
                        "qty": delta_q,
                        "tw": tw,
                        "is_cash_anchor": lp_sym == LP_CASH_ANCHOR_SYMBOL,
                        "sources": source_map.get(lp_sym, [lp_sym]),
                    }
                )

        guardian = PreTradeRiskGuardian()
        approved_buys = guardian.enforce_sequential_cash_cap(
            proposed_buys, available_cash=remaining_sleeve_hkd, total_equity=effective_sleeve_hkd
        )

        for item in approved_buys:
            lp_sym = item["lp_symbol"]
            srcs_list = item["sources"]
            srcs = "+".join(srcs_list)
            order_sym = srcs_list[0] if (srcs_list[0] in CN_TO_HK_PROXY and len(srcs_list) == 1) else lp_sym
            rec = self.place_order(
                symbol=order_sym,
                side="BUY",
                qty=int(item["qty"]),
                market_price=float(item["raw_last"]),
                fx_hkdcny=fx_hkdcny,
                trade_date=trade_date,
                reason=f"AH-Alpha信号({srcs}->{lp_sym}, 目标权重{item['tw']*100:.1f}%)",
                is_market_open=mkt_open,
                bid1=float(item["bid1"]),
                ask1=float(item["ask1"]),
            )
            append_audit_event(
                "LONGPORT_ORDER_SUBMITTED",
                {
                    "order_id": rec.order_id,
                    "symbol": lp_sym,
                    "qty": item["qty"],
                    "ref_price_hkd": item["raw_last"],
                    "limit_price_hkd": rec.fill_price,
                    "risk_adjusted": item.get("risk_adjusted", False),
                },
            )
            submitted.append(rec)

        if submitted:
            get_notifier().notify_orders_submitted(
                [r.to_dict() for r in submitted],
                account_label="长桥官方模拟盘 (lb_papertrading)",
                fx_hkdcny=fx_hkdcny,
            )
        return submitted
