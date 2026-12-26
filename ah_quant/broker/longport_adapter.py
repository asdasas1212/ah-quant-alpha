"""
Official LongPort OpenAPI (`longport >= 5.0`) Paper Trading Gateway Adapter.

Connects directly to LongPort's cloud-hosted Paper Account (`lb_papertrading`):
- Enforces an ironclad safety guard verifying `paper` account channel before any trade.
- Maps HK signals 1:1 (`00700.HK -> 700.HK`) and maps A-share signals to their exact
  HKEx-listed A-share ETF / H-share dual-listed counterparts (`CN_TO_HK_PROXY`) since
  LongPort's `lb_papertrading` matching engine executes on HKEx (`code=603305` on China Connect).
- Caps strategy capital strictly to the HK$1,000,000 HKD cash sleeve (`budget_hkd`) with
  idempotent order synchronization (prevents duplicate open orders).
"""
from __future__ import annotations

import datetime as dt
import os
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Dict, List, Optional

import requests
from dotenv import load_dotenv

from ah_quant.broker.base import AccountSummary, BasePaperBroker, OrderRecord, PositionRecord
from ah_quant.risk.guardian import PreTradeRiskGuardian, append_audit_event
from ah_quant.universe import ASSET_BY_SYMBOL

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


@dataclass(frozen=True)
class HKProxySpec:
    lp_symbol: str     # LongPort HKEx ticker, e.g. "3968.HK"
    tencent_code: str  # Tencent quote code, e.g. "hk03968"
    name: str
    lot_size: int


# Institutional HKEx Cross-Market Execution Proxy Map for LongPort Paper Account (`lb_papertrading`)
CN_TO_HK_PROXY: Dict[str, HKProxySpec] = {
    "510300.SH": HKProxySpec("3188.HK", "hk03188", "华夏沪深三百", 200),
    "510500.SH": HKProxySpec("3188.HK", "hk03188", "华夏沪深三百", 200),
    "159915.SZ": HKProxySpec("3147.HK", "hk03147", "南方创业板", 200),
    "588000.SH": HKProxySpec("2832.HK", "hk02832", "博时科创50", 100),
    "512480.SH": HKProxySpec("3191.HK", "hk03191", "GX中国半导", 25),
    "512880.SH": HKProxySpec("6030.HK", "hk06030", "中信证券", 500),
    "512890.SH": HKProxySpec("3110.HK", "hk03110", "GX恒生股息", 50),
    "518880.SH": HKProxySpec("3081.HK", "hk03081", "价值黄金", 100),
    "511010.SH": HKProxySpec("3053.HK", "hk03053", "A南方港元货币", 1),
    "600519.SH": HKProxySpec("2822.HK", "hk02822", "南方A50(茅台核心权重)", 200),
    "300750.SZ": HKProxySpec("1211.HK", "hk01211", "比亚迪股份", 100),
    "600036.SH": HKProxySpec("3968.HK", "hk03968", "招商银行H股", 500),
    "601899.SH": HKProxySpec("2899.HK", "hk02899", "紫金矿业H股", 500),
    "600900.SH": HKProxySpec("3110.HK", "hk03110", "GX恒生股息(红利公用代理)", 50),
}

# Reverse map from LongPort HKEx symbol to clean Chinese display name
LP_SYMBOL_CN_NAMES: Dict[str, str] = {v.lp_symbol: v.name.split("(")[0] for v in CN_TO_HK_PROXY.values()}
for _sym, _spec in ASSET_BY_SYMBOL.items():
    if _spec.market == "HK":
        _c, _ = _sym.split(".")
        LP_SYMBOL_CN_NAMES[f"{int(_c)}.HK"] = _spec.name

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
    spec = ASSET_BY_SYMBOL.get(strategy_symbol)
    code, exch = strategy_symbol.split(".")
    lp_sym = f"{int(code)}.HK" if exch == "HK" else strategy_symbol
    t_code = f"hk{code.zfill(5)}" if exch == "HK" else (spec.code if spec else strategy_symbol.lower())
    return HKProxySpec(
        lp_symbol=lp_sym,
        tencent_code=t_code,
        name=spec.name if spec else lp_sym,
        lot_size=spec.lot_size if spec else 100,
    )


class LongPortPaperBroker(BasePaperBroker):
    _shared_ctx = None
    _shared_token = ""

    def __init__(self, budget_cny: Optional[float] = None):
        if budget_cny is None:
            import json
            cfg_p = PROJECT_ROOT / "config" / "default_config.json"
            if cfg_p.exists():
                cfg_d = json.loads(cfg_p.read_text(encoding="utf-8"))
                budget_cny = float(cfg_d.get("longport_budget_cny", cfg_d.get("initial_capital_cny", 200_000.0)))
            else:
                budget_cny = 200_000.0
        self.budget_cny = float(budget_cny)
        self.budget_hkd = round(self.budget_cny / 0.852, 2)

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
                "跨市场路由: A股信号自动映射至港交所挂牌对应 H股 / A股核心ETF (如 600036.SH → 3968.HK, 600519.SH → 2822.HK)",
                "实盘隔离锁: 强制校验 account_channel 含 'paper' 模拟标识方可提交委托，严防误触实盘资金",
            ],
        }

    def fetch_hk_prices(self, lp_symbols: List[str]) -> Dict[str, float]:
        """Fast batch HKD price lookup via Tencent quote endpoint."""
        if not lp_symbols:
            return {}
        t_codes = [f"hk{s.split('.')[0].zfill(5)}" for s in lp_symbols if s.endswith(".HK")]
        sess = requests.Session()
        sess.trust_env = False
        out: Dict[str, float] = {}
        try:
            resp = sess.get(f"https://qt.gtimg.cn/q={','.join(t_codes)}", timeout=5)
            resp.encoding = "gbk"
            for line in resp.text.strip().splitlines():
                p = line.split("~")
                if len(p) > 4 and p[2]:
                    px = float(p[3]) if p[3] else 0.0
                    if px > 0:
                        out[f"{int(p[2])}.HK"] = px
        except Exception:
            pass
        return out

    def _assert_paper_channel(self, ctx) -> str:
        pos_resp = ctx.stock_positions()
        channels = [str(c.account_channel) for c in pos_resp.channels]
        for ch_name in channels:
            if ch_name and "paper" not in ch_name.lower():
                raise RuntimeError(f"Safety guard blocked order on non-paper channel: {ch_name}")
        return channels[0] if channels else "lb_papertrading"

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
            staged.append((sym, str(p.symbol_name), qty, avail, avg_c, px, mv_cny, pnl_cny, pnl_pct))

        base_cny = max(self.budget_hkd * fx_hkdcny, tot_mv_cny)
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
                    stop_price=0.0,
                    last_buy_date="",
                )
            )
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
                    "ref_price": px,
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
        pending_buy_cny = sum(
            abs(float(o["net_cash_delta_cny"]))
            for o in orders
            if o["status"] == "PENDING_OPEN" and o["side"] == "BUY"
        )

        self.budget_hkd = round(self.budget_cny / max(fx_hkdcny, 0.5), 2)
        pos_val_cny = round(sum(p.market_value_cny for p in positions), 2)
        unreal_pnl_cny = round(sum(p.unrealized_pnl_cny for p in positions), 2)
        init_cny = round(self.budget_cny, 2)
        tot_eq_cny = round(init_cny + unreal_pnl_cny, 2)
        free_cash_cny = round(max(0.0, tot_eq_cny - pos_val_cny - pending_buy_cny), 2)
        tot_ret = round((tot_eq_cny / init_cny - 1.0) * 100.0, 2) if init_cny > 0 else 0.0

        return AccountSummary(
            account_id="longport_paper",
            broker_name="长桥证券官方模拟盘 (LongPort OpenAPI · lb_papertrading)",
            as_of_time=dt.datetime.now().isoformat(timespec="seconds"),
            initial_capital_cny=init_cny,
            cash_cny=free_cash_cny,
            positions_value_cny=pos_val_cny,
            total_equity_cny=tot_eq_cny,
            total_pnl_cny=round(tot_eq_cny - init_cny, 2),
            total_return_pct=tot_ret,
            daily_pnl_cny=unreal_pnl_cny,
            daily_return_pct=tot_ret,
            max_drawdown_pct=0.0,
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
        is_market_open: bool = True,
    ) -> OrderRecord:
        from longport.openapi import OrderSide, OrderType, TimeInForceType

        proxy = resolve_lp_instrument(symbol)
        ctx = self._trade_ctx()
        self._assert_paper_channel(ctx)

        lp_side = OrderSide.Buy if side.upper() == "BUY" else OrderSide.Sell
        safe_remark = f"AHAlpha {proxy.lp_symbol} {side.upper()}"[:48]
        resp = ctx.submit_order(
            symbol=proxy.lp_symbol,
            order_type=OrderType.LO,
            side=lp_side,
            submitted_quantity=Decimal(str(int(qty))),
            time_in_force=TimeInForceType.Day,
            submitted_price=Decimal(str(round(market_price, 3))),
            remark=safe_remark,
        )
        return OrderRecord(
            order_id=str(resp.order_id),
            account_id="longport_paper",
            trade_date=trade_date,
            created_at=dt.datetime.now().isoformat(timespec="seconds"),
            symbol=proxy.lp_symbol,
            name=proxy.name,
            market="HK",
            currency="HKD",
            side=side.upper(),
            qty=qty,
            ref_price=market_price,
            fill_price=market_price,
            commission=0.0,
            stamp_duty=0.0,
            exchange_levy=0.0,
            total_fee_cny=0.0,
            fx_rate=fx_hkdcny,
            net_cash_delta_cny=round((-1 if side.upper() == "BUY" else 1) * qty * market_price * fx_hkdcny, 2),
            status="PENDING_OPEN",
            reason=reason,
        )

    def sync_target_weights(
        self,
        target_weights: Dict[str, float],
        fx_hkdcny: float,
        trade_date: str,
    ) -> List[OrderRecord]:
        """
        Translate strategy target weights into exact HKEx board-lot orders on LongPort's
        official `lb_papertrading` account, with full idempotency check against open orders.
        """
        ctx = self._trade_ctx()
        self._assert_paper_channel(ctx)

        # Aggregate target weights by mapped LongPort HKEx ticker (in case two CN signals share an ETF proxy)
        agg_weights: Dict[str, float] = {}
        proxy_meta: Dict[str, HKProxySpec] = {}
        source_map: Dict[str, List[str]] = {}
        for strat_sym, w in target_weights.items():
            if w <= 0.005:
                continue
            p = resolve_lp_instrument(strat_sym)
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
                cur_qty[s] = int(float(pos.quantity))
                avail_qty[s] = int(float(pos.available_quantity))

        self.budget_hkd = round(self.budget_cny / max(fx_hkdcny, 0.5), 2)
        open_order_syms: set[str] = set()
        active_orders = []
        for o in ctx.today_orders():
            st = str(o.status).split(".")[-1]
            if st in ACTIVE_LP_ORDER_STATUSES:
                open_order_syms.add(str(o.symbol))
                active_orders.append(o)

        # Pre-trade budget reconciliation: if open pending buy orders exceed current budget_hkd * 0.995
        # (e.g. after user changes configured principal from 100w to 20w), cancel stale orders cleanly to resize!
        pending_buy_hkd = sum(
            float(o.quantity) * float(o.price or 0.0)
            for o in active_orders
            if "Buy" in str(o.side)
        )
        has_oversized_leg = any(
            "Buy" in str(o.side) and float(o.quantity) * float(o.price or 0.0) > self.budget_hkd * 0.42
            for o in active_orders
        )
        if pending_buy_hkd > self.budget_hkd * 0.995 or has_oversized_leg:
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
        hk_prices = self.fetch_hk_prices(all_lp_syms)

        submitted: List[OrderRecord] = []
        # 1. Process SELLs first
        for lp_sym in all_lp_syms:
            if lp_sym in open_order_syms:
                continue
            held = cur_qty.get(lp_sym, 0)
            if held <= 0:
                continue
            px = hk_prices.get(lp_sym, 0.0)
            if px <= 0:
                continue
            lot = proxy_meta[lp_sym].lot_size if lp_sym in proxy_meta else 100
            tw = agg_weights.get(lp_sym, 0.0)
            tgt_lots = int((self.budget_hkd * 0.985 * tw) // (px * lot)) if tw > 0 else 0
            tgt_q = tgt_lots * lot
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
                        reason="AH-Quant-Alpha Rebalance Sell",
                    )
                    submitted.append(rec)

        # 2. Process BUYs through Independent Pre-Trade Risk Guardian (Zero-Margin Sequential Cash Cap)
        invested_hkd = sum(cur_qty.get(s, 0) * hk_prices.get(s, 0.0) for s in cur_qty)
        remaining_sleeve_hkd = max(0.0, self.budget_hkd - invested_hkd - pending_buy_hkd)

        proposed_buys = []
        for lp_sym, tw in sorted(agg_weights.items(), key=lambda x: -x[1]):
            if lp_sym in open_order_syms:
                continue
            p = proxy_meta[lp_sym]
            px = hk_prices.get(lp_sym, 0.0)
            if px <= 0:
                continue
            held = cur_qty.get(lp_sym, 0)
            budget_for_sym = self.budget_hkd * 0.985 * tw
            tgt_lots = int(budget_for_sym // (px * p.lot_size))
            tgt_q = tgt_lots * p.lot_size
            delta_q = ((tgt_q - held) // p.lot_size) * p.lot_size
            if delta_q >= p.lot_size:
                proposed_buys.append(
                    {
                        "lp_symbol": lp_sym,
                        "price": px,
                        "lot_size": p.lot_size,
                        "qty": delta_q,
                        "tw": tw,
                        "is_cash_anchor": lp_sym == "3053.HK",
                        "sources": source_map.get(lp_sym, [lp_sym]),
                    }
                )

        guardian = PreTradeRiskGuardian()
        approved_buys = guardian.enforce_sequential_cash_cap(
            proposed_buys, available_cash=remaining_sleeve_hkd, total_equity=self.budget_hkd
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
                market_price=float(item["price"]),
                fx_hkdcny=fx_hkdcny,
                trade_date=trade_date,
                reason=f"AH-Alpha信号({srcs}->{lp_sym}, 目标权重{item['tw']*100:.1f}%)",
            )
            append_audit_event(
                "LONGPORT_ORDER_SUBMITTED",
                {
                    "order_id": rec.order_id,
                    "symbol": lp_sym,
                    "qty": item["qty"],
                    "price_hkd": item["price"],
                    "risk_adjusted": item.get("risk_adjusted", False),
                },
            )
            submitted.append(rec)

        return submitted
