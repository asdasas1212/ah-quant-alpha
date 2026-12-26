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
import math
import socket
from typing import Dict, List, Optional

from ah_quant.broker.base import AccountSummary, BasePaperBroker, OrderRecord, PositionRecord
from ah_quant.broker.longport_adapter import LP_SYMBOL_META, resolve_lp_instrument
from ah_quant.universe import ASSET_BY_SYMBOL


def _clean_float(val: object, default: float = 0.0) -> float:
    try:
        fv = float(val)
        return fv if math.isfinite(fv) else default
    except (TypeError, ValueError):
        return default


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
        # e.g. "510300.SH" -> "SH.510300", "00700.HK" / "700.HK" -> "HK.00700"
        if "." not in symbol:
            raise ValueError(f"Invalid symbol format for Futu: {symbol}")
        code, exch = symbol.strip().upper().split(".", 1)
        if exch == "HK" and code.isdigit():
            code = code.zfill(5)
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
            safe_fx = max(_clean_float(fx_hkdcny, 0.852), 0.5)
            tot_hkd = _clean_float(row.get("total_assets"), 0.0)
            cash_hkd = _clean_float(row.get("cash"), 0.0)
            mv_hkd = _clean_float(row.get("market_val"), 0.0)
            tot_cny = round(tot_hkd * safe_fx, 2)
            init_cny = round(1_000_000.0 * safe_fx, 2)
            positions = self.get_positions(live_prices, safe_fx)
            return AccountSummary(
                account_id="futu_simulate",
                broker_name="Futu OpenD Official Simulate",
                as_of_time=dt.datetime.now().isoformat(timespec="seconds"),
                initial_capital_cny=init_cny,
                cash_cny=round(cash_hkd * safe_fx, 2),
                positions_value_cny=round(mv_hkd * safe_fx, 2),
                total_equity_cny=tot_cny,
                total_pnl_cny=round(tot_cny - init_cny, 2),
                total_return_pct=round((tot_cny / init_cny - 1.0) * 100.0, 2) if init_cny > 0 else 0.0,
                daily_pnl_cny=0.0,
                daily_return_pct=0.0,
                max_drawdown_pct=0.0,
                cumulative_fees_cny=0.0,
                fx_hkdcny=safe_fx,
                position_count=len(positions),
                pending_order_count=0,
            )
        finally:
            ctx.close()

    def get_positions(self, live_prices: Dict[str, float], fx_hkdcny: float) -> List[PositionRecord]:
        import futu as ft
        staged = []
        tot_mv_cny = 0.0
        for mkt in ("HK", "CN"):
            ctx = self._get_ctx(mkt)
            try:
                ret, df = ctx.position_list_query(trd_env=ft.TrdEnv.SIMULATE)
                if ret != ft.RET_OK or df.empty:
                    continue
                for _, r in df.iterrows():
                    raw_code = str(r.get("code", ""))
                    if "." not in raw_code:
                        continue
                    exch, num = raw_code.split(".", 1)
                    sym = f"{num}.{exch}"
                    lp_sym = f"{int(num)}.HK" if (exch == "HK" and num.isdigit()) else sym
                    spec = ASSET_BY_SYMBOL.get(sym)
                    lp_meta = LP_SYMBOL_META.get(lp_sym)
                    qty = int(round(_clean_float(r.get("qty"), 0.0)))
                    if qty <= 0:
                        continue
                    can_sell = int(round(_clean_float(r.get("can_sell_qty"), float(qty))))
                    avg_c = _clean_float(r.get("cost_price"), 0.0)
                    px = _clean_float(r.get("nominal_price"), live_prices.get(sym, avg_c))
                    fx = fx_hkdcny if mkt == "HK" else 1.0
                    mv_cny = qty * px * fx
                    tot_mv_cny += mv_cny
                    name_s = spec.name if spec else (lp_meta.name if lp_meta else str(r.get("stock_name") or sym))
                    pnl_cny = round(_clean_float(r.get("pl_val"), qty * (px - avg_c)) * fx, 2)
                    pnl_pct = round(_clean_float(r.get("pl_ratio"), ((px / avg_c - 1.0) * 100.0) if avg_c > 0 else 0.0), 2)
                    staged.append((sym, name_s, mkt, qty, can_sell, avg_c, px, fx, mv_cny, pnl_cny, pnl_pct))
            finally:
                ctx.close()

        denom_cny = max(tot_mv_cny, 1.0)
        out: List[PositionRecord] = []
        for sym, name_s, mkt, qty, can_sell, avg_c, px, fx, mv_cny, pnl_cny, pnl_pct in staged:
            out.append(
                PositionRecord(
                    symbol=sym,
                    name=name_s,
                    market=mkt,
                    currency="HKD" if mkt == "HK" else "CNY",
                    total_qty=qty,
                    sellable_qty=max(0, can_sell),
                    t1_frozen_qty=max(0, qty - max(0, can_sell)),
                    avg_cost=round(avg_c, 4),
                    market_price=round(px, 4),
                    fx_rate=round(fx, 4),
                    market_value_cny=round(mv_cny, 2),
                    unrealized_pnl_cny=pnl_cny,
                    unrealized_pnl_pct=pnl_pct,
                    weight_pct=round((mv_cny / denom_cny) * 100.0, 2),
                    stop_price=0.0,
                    last_buy_date="",
                )
            )
        out.sort(key=lambda x: x.market_value_cny, reverse=True)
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
        spec = ASSET_BY_SYMBOL.get(symbol)
        if spec is not None:
            mkt = spec.market
            ccy = spec.currency
            name_s = spec.name
        else:
            proxy = resolve_lp_instrument(symbol)
            mkt = "HK" if symbol.upper().endswith(".HK") else "CN"
            ccy = "HKD" if mkt == "HK" else "CNY"
            name_s = proxy.name
        ctx = self._get_ctx(mkt)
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
            fx = fx_hkdcny if ccy == "HKD" else 1.0
            delta_cny = round((-1 if side.upper() == "BUY" else 1) * qty * market_price * fx, 2)
            return OrderRecord(
                order_id=oid,
                account_id="futu_simulate",
                trade_date=trade_date,
                created_at=dt.datetime.now().isoformat(timespec="seconds"),
                symbol=symbol,
                name=name_s,
                market=mkt,
                currency=ccy,
                side=side.upper(),
                qty=qty,
                ref_price=market_price,
                fill_price=market_price,
                commission=0.0,
                stamp_duty=0.0,
                exchange_levy=0.0,
                total_fee_cny=0.0,
                fx_rate=fx,
                net_cash_delta_cny=delta_cny,
                status="SUBMITTED_FUTU_SIM",
                reason=reason,
            )
        finally:
            ctx.close()
