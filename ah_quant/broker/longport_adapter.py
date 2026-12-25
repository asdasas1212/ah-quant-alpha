"""
Official LongPort OpenAPI (`longport`) Paper Trading Gateway Adapter.

Supports cloud-hosted official Paper Trading accounts (HK & A-Share Connect)
without running a local desktop daemon — requires LongPort Paper API credentials
obtained after phone SMS login at https://open.longportapp.com.
"""
from __future__ import annotations

import datetime as dt
import os
from typing import Dict, List, Optional

from ah_quant.broker.base import AccountSummary, BasePaperBroker, OrderRecord, PositionRecord
from ah_quant.universe import ASSET_BY_SYMBOL


class LongPortPaperBroker(BasePaperBroker):
    def check_gateway_health(self) -> dict:
        pkg_installed = False
        try:
            import longport  # noqa: F401
            pkg_installed = True
        except ImportError:
            pass
        has_keys = all(
            bool(os.getenv(k))
            for k in ("LONGPORT_APP_KEY", "LONGPORT_APP_SECRET", "LONGPORT_ACCESS_TOKEN")
        )
        return {
            "broker": "长桥证券官方模拟盘 (LongPort OpenAPI Paper Account)",
            "longport_sdk_installed": pkg_installed,
            "api_credentials_configured": has_keys,
            "ready": bool(pkg_installed and has_keys),
            "setup_guide": [
                "1. 使用手机号登录长桥开放平台 https://open.longportapp.com 切换至「模拟账户 (Paper Trading)」复制 App Key / Secret / Access Token",
                "2. 安装官方 SDK: .venv/bin/pip install longport，并在项目根目录 .env 填入上述三个环境变量",
                "3. 将 config/default_config.json 中 broker_mode 改为 'longport' 即可免本地客户端直连云端官方模拟盘",
            ],
        }

    def _trade_ctx(self):
        from longport.openapi import Config, TradeContext
        return TradeContext(Config.from_env())

    def get_account_summary(self, live_prices: Dict[str, float], fx_hkdcny: float) -> AccountSummary:
        ctx = self._trade_ctx()
        balances = ctx.account_balance()
        b = balances[0]
        tot_cny = float(b.net_assets) * (fx_hkdcny if b.currency == "HKD" else 1.0)
        cash_cny = float(b.total_cash) * (fx_hkdcny if b.currency == "HKD" else 1.0)
        return AccountSummary(
            account_id="longport_paper",
            broker_name="LongPort OpenAPI Official Paper",
            as_of_time=dt.datetime.now().isoformat(timespec="seconds"),
            initial_capital_cny=1_000_000.0,
            cash_cny=round(cash_cny, 2),
            positions_value_cny=round(tot_cny - cash_cny, 2),
            total_equity_cny=round(tot_cny, 2),
            total_pnl_cny=round(tot_cny - 1_000_000.0, 2),
            total_return_pct=round((tot_cny / 1_000_000.0 - 1.0) * 100.0, 2),
            daily_pnl_cny=0.0,
            daily_return_pct=0.0,
            max_drawdown_pct=0.0,
            cumulative_fees_cny=0.0,
            fx_hkdcny=fx_hkdcny,
            position_count=0,
            pending_order_count=0,
        )

    def get_positions(self, live_prices: Dict[str, float], fx_hkdcny: float) -> List[PositionRecord]:
        ctx = self._trade_ctx()
        resp = ctx.stock_positions()
        out: List[PositionRecord] = []
        for ch in resp.channels:
            for p in ch.positions:
                sym = str(p.symbol)
                spec = ASSET_BY_SYMBOL.get(sym)
                mkt = spec.market if spec else ("HK" if sym.endswith(".HK") else "CN")
                qty = int(p.quantity)
                avail = int(p.available_quantity)
                avg_c = float(p.cost_price)
                px = float(live_prices.get(sym, avg_c))
                fx = fx_hkdcny if mkt == "HK" else 1.0
                out.append(
                    PositionRecord(
                        symbol=sym,
                        name=spec.name if spec else str(p.symbol_name),
                        market=mkt,
                        currency="HKD" if mkt == "HK" else "CNY",
                        total_qty=qty,
                        sellable_qty=avail,
                        t1_frozen_qty=max(0, qty - avail),
                        avg_cost=avg_c,
                        market_price=px,
                        fx_rate=fx,
                        market_value_cny=round(qty * px * fx, 2),
                        unrealized_pnl_cny=round(qty * (px - avg_c) * fx, 2),
                        unrealized_pnl_pct=round((px / avg_c - 1.0) * 100.0, 2) if avg_c > 0 else 0.0,
                        weight_pct=0.0,
                        stop_price=0.0,
                        last_buy_date="",
                    )
                )
        return out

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
        from decimal import Decimal
        from longport.openapi import OrderSide, OrderType, TimeInForceType
        spec = ASSET_BY_SYMBOL[symbol]
        ctx = self._trade_ctx()
        lp_side = OrderSide.Buy if side.upper() == "BUY" else OrderSide.Sell
        resp = ctx.submit_order(
            symbol=symbol,
            order_type=OrderType.LO,
            side=lp_side,
            submitted_quantity=qty,
            time_in_force=TimeInForceType.Day,
            submitted_price=Decimal(str(round(market_price, 3))),
            remark=reason[:60],
        )
        fx = fx_hkdcny if spec.currency == "HKD" else 1.0
        return OrderRecord(
            order_id=str(resp.order_id),
            account_id="longport_paper",
            trade_date=trade_date,
            created_at=dt.datetime.now().isoformat(timespec="seconds"),
            symbol=symbol,
            name=spec.name,
            market=spec.market,
            currency=spec.currency,
            side=side.upper(),
            qty=qty,
            ref_price=market_price,
            fill_price=market_price,
            commission=0.0,
            stamp_duty=0.0,
            exchange_levy=0.0,
            total_fee_cny=0.0,
            fx_rate=fx,
            net_cash_delta_cny=0.0,
            status="SUBMITTED_LONGPORT_PAPER",
            reason=reason,
        )
