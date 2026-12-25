"""
Official Futu OpenD (`futu-api`) Paper Trading Gateway Adapter (`TrdEnv.SIMULATE`).

Supports both A-Share Connect (CN / Northbound) and Hong Kong (HK) official Futu
paper trading accounts via a local FutuOpenD gateway (`127.0.0.1:11111`).

Setup Steps:
1. Download & log into FutuOpenD with your Futu/moomoo account (phone SMS login).
2. `pip install futu-api`
3. Set `"broker_mode": "futu"` in `config/default_config.json`.
"""
from __future__ import annotations

import datetime as dt
import socket
from typing import Dict, List, Optional

from ah_quant.broker.base import AccountSummary, BasePaperBroker, OrderRecord, PositionRecord
from ah_quant.universe import ASSET_BY_SYMBOL


class FutuPaperBroker(BasePaperBroker):
    def __init__(self, host: str = "127.0.0.1", port: int = 11111):
        self.host = host
        self.port = port

    def check_gateway_health(self) -> dict:
        """Non-blocking probe checking if `futu-api` is installed and FutuOpenD is listening."""
        pkg_installed = False
        try:
            import futu  # noqa: F401
            pkg_installed = True
        except ImportError:
            pass

        port_open = False
        try:
            with socket.create_connection((self.host, self.port), timeout=0.6):
                port_open = True
        except OSError:
            pass

        return {
            "broker": "富途牛牛官方模拟盘 (Futu OpenD TrdEnv.SIMULATE)",
            "futu_sdk_installed": pkg_installed,
            "opend_gateway_reachable": port_open,
            "endpoint": f"{self.host}:{self.port}",
            "ready": bool(pkg_installed and port_open),
            "setup_guide": [
                "1. 下载并启动富途官方网关 FutuOpenD，使用手机号+短信验证码登录富途账号（自动开通港股与A股通百万模拟账户）",
                "2. 安装官方 SDK: .venv/bin/pip install futu-api",
                "3. 将 config/default_config.json 中 broker_mode 改为 'futu' 后重启守护进程即可直连官方模拟盘撮合",
            ],
        }

    @staticmethod
    def _to_futu_code(symbol: str) -> str:
        # e.g. "510300.SH" -> "SH.510300", "00700.HK" -> "HK.00700"
        code, exch = symbol.split(".")
        return f"{exch}.{code}"

    def _get_ctx(self, market: str):
        import futu as ft
        if market == "HK":
            return ft.OpenSecTradeContext(filter_trdmarket=ft.TrdMarket.HK, host=self.host, port=self.port)
        return ft.OpenSecTradeContext(filter_trdmarket=ft.TrdMarket.CN, host=self.host, port=self.port)

    def get_account_summary(self, live_prices: Dict[str, float], fx_hkdcny: float) -> AccountSummary:
        import futu as ft
        ctx = self._get_ctx("HK")
        try:
            ret, data = ctx.accinfo_query(trd_env=ft.TrdEnv.SIMULATE)
            if ret != ft.RET_OK or data.empty:
                raise RuntimeError(f"Futu accinfo_query failed: {data}")
            row = data.iloc[0]
            tot_hkd = float(row["total_assets"])
            cash_hkd = float(row["cash"])
            mv_hkd = float(row["market_val"])
            tot_cny = round(tot_hkd * fx_hkdcny, 2)
            return AccountSummary(
                account_id="futu_simulate",
                broker_name="Futu OpenD Official Simulate",
                as_of_time=dt.datetime.now().isoformat(timespec="seconds"),
                initial_capital_cny=1_000_000.0,
                cash_cny=round(cash_hkd * fx_hkdcny, 2),
                positions_value_cny=round(mv_hkd * fx_hkdcny, 2),
                total_equity_cny=tot_cny,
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
        finally:
            ctx.close()

    def get_positions(self, live_prices: Dict[str, float], fx_hkdcny: float) -> List[PositionRecord]:
        import futu as ft
        out: List[PositionRecord] = []
        for mkt in ("HK", "CN"):
            ctx = self._get_ctx(mkt)
            try:
                ret, df = ctx.position_list_query(trd_env=ft.TrdEnv.SIMULATE)
                if ret != ft.RET_OK or df.empty:
                    continue
                for _, r in df.iterrows():
                    exch, num = str(r["code"]).split(".")
                    sym = f"{num}.{exch}"
                    spec = ASSET_BY_SYMBOL.get(sym)
                    qty = int(r["qty"])
                    can_sell = int(r.get("can_sell_qty", qty))
                    avg_c = float(r["cost_price"])
                    px = float(r["nominal_price"])
                    fx = fx_hkdcny if mkt == "HK" else 1.0
                    mv_cny = qty * px * fx
                    out.append(
                        PositionRecord(
                            symbol=sym,
                            name=spec.name if spec else str(r["stock_name"]),
                            market=mkt,
                            currency="HKD" if mkt == "HK" else "CNY",
                            total_qty=qty,
                            sellable_qty=can_sell,
                            t1_frozen_qty=max(0, qty - can_sell),
                            avg_cost=avg_c,
                            market_price=px,
                            fx_rate=fx,
                            market_value_cny=round(mv_cny, 2),
                            unrealized_pnl_cny=round(float(r.get("pl_val", 0.0)) * fx, 2),
                            unrealized_pnl_pct=round(float(r.get("pl_ratio", 0.0)), 2),
                            weight_pct=0.0,
                            stop_price=0.0,
                            last_buy_date="",
                        )
                    )
            finally:
                ctx.close()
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
        import futu as ft
        spec = ASSET_BY_SYMBOL[symbol]
        ctx = self._get_ctx(spec.market)
        try:
            trd_side = ft.TrdSide.BUY if side.upper() == "BUY" else ft.TrdSide.SELL
            ret, data = ctx.place_order(
                price=market_price,
                qty=qty,
                code=self._to_futu_code(symbol),
                trd_side=trd_side,
                order_type=ft.OrderType.NORMAL,
                trd_env=ft.TrdEnv.SIMULATE,
            )
            if ret != ft.RET_OK:
                raise RuntimeError(str(data))
            oid = str(data.iloc[0]["order_id"])
            fx = fx_hkdcny if spec.currency == "HKD" else 1.0
            return OrderRecord(
                order_id=oid,
                account_id="futu_simulate",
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
                status="SUBMITTED_FUTU_SIM",
                reason=reason,
            )
        finally:
            ctx.close()
