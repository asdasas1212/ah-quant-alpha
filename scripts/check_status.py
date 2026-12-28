#!/usr/bin/env python3
"""
CLI Morning Report & Live Paper-Trading Inspector.
Run `python scripts/check_status.py` anytime to inspect strategy performance,
holdings, T+1 status, fees, and pending next-open orders in the terminal.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ah_quant.broker.local_paper import LocalPaperBroker
from ah_quant.broker.longport_adapter import (
    HF_LP_SYMBOL_META,
    LongPortHFT0PaperBroker,
    LongPortPaperBroker,
    get_longport_coop_combined_view,
    make_longport_coop_sleeve_brokers,
)
from ah_quant.data.market_data import MarketDataProvider
from ah_quant.strategy.intraday_hf_t0 import AHIntradayMacroT0Strategy


def print_account_report(account_id: str, title: str, live_prices: dict, fx: float) -> None:
    broker = LocalPaperBroker(account_id=account_id)
    s = broker.get_account_summary(live_prices, fx)
    positions = broker.get_positions(live_prices, fx)
    pending = broker.get_orders(limit=20, status="PENDING_OPEN")
    filled = broker.get_orders(limit=10, status="FILLED")

    print("=" * 88)
    print(f"📊 {title} ({account_id})")
    print("=" * 88)
    print(
        f"总权益: ¥{s.total_equity_cny:,.2f} | 初始本金: ¥{s.initial_capital_cny:,.2f} | "
        f"累计盈亏: ¥{s.total_pnl_cny:+,.2f} ({s.total_return_pct:+.2f}%)"
    )
    print(
        f"持仓市值: ¥{s.positions_value_cny:,.2f} | 可用现金: ¥{s.cash_cny:,.2f} | "
        f"最大回撤: {s.max_drawdown_pct:.2f}% | 累计佣金+印花税: ¥{s.cumulative_fees_cny:,.2f}"
    )

    if positions:
        print("\n[当前持仓明细]")
        print(f"  {'代码':10s} {'名称':10s} {'市场':4s} {'持仓股数':>8s} {'可卖/冻结':>11s} {'成本价':>9s} {'最新价':>9s} {'市值(CNY)':>12s} {'盈亏%':>8s} {'止损线':>9s}")
        for p in positions:
            print(
                f"  {p.symbol:10s} {p.name:10s} {p.market:4s} {p.total_qty:8d} "
                f"{p.sellable_qty:5d}/{p.t1_frozen_qty:<5d} {p.avg_cost:9.3f} {p.market_price:9.3f} "
                f"¥{p.market_value_cny:11,.2f} {p.unrealized_pnl_pct:+7.2f}% {p.stop_price:9.3f}"
            )
    else:
        print("\n[当前持仓明细] 暂无已成交持仓（100% 现金待下个开盘日自动建仓）")

    if pending:
        print(f"\n[下个开盘自动执行预埋委托单 ({len(pending)} 笔)]")
        for o in pending:
            print(
                f"  • [{o['trade_date']} 开盘] {o['side']:4s} {o['symbol']:10s} ({o['name']}) "
                f"{o['qty']:6d}股 @ 参考价 {o['ref_price']:.3f} {o['currency']} | 预估金额 ¥{abs(o['net_cash_delta_cny']):,.2f} | {o['reason']}"
            )

    if filled:
        print(f"\n[最近已成交记录 (近 {len(filled)} 笔)]")
        for o in filled[:6]:
            print(
                f"  • [{o['trade_date']}] {o['side']:4s} {o['symbol']:10s} ({o['name']}) "
                f"{o['qty']:6d}股 @ {o['fill_price']:.3f} {o['currency']} | 税费 ¥{o['total_fee_cny']:.2f} | {o['reason']}"
            )
    print()


def main() -> None:
    provider = MarketDataProvider()
    fx = provider.fetch_fx_hkdcny()
    quotes = provider.fetch_live_quotes()
    live_prices = {s: q.price for s, q in quotes.items() if q.price > 0}
    try:
        hf_plan = AHIntradayMacroT0Strategy().build_live_hf_plan(provider=provider, allow_live_topup=False)
        for rk in hf_plan.rankings:
            if float(rk.get("price_hkd", 0.0)) > 0:
                live_prices.setdefault(rk["symbol"], float(rk["price_hkd"]))
        hf_live_q = provider.fetch_hk_l1_quotes(list(HF_LP_SYMBOL_META.keys()))
        for sym_hk, q_hk in hf_live_q.items():
            if q_hk.price > 0:
                live_prices[sym_hk] = q_hk.price
    except Exception:
        pass
    print(f"实时汇率 HKDCNY = {fx:.4f} | Web 可视化终端: http://127.0.0.1:8688\n")

    lp = LongPortPaperBroker()
    lp_hf = LongPortHFT0PaperBroker()
    if lp.is_configured():
        print("=" * 88)
        try:
            lp_ca, lp_cb = make_longport_coop_sleeve_brokers()
            coop_v = get_longport_coop_combined_view(lp_ca, lp_cb, live_prices, fx)
            cs = coop_v["summary"]
            c_pos = coop_v["positions"]
            c_ord = coop_v["orders"]
            c_pend = [o for o in c_ord if o.get("status") == "PENDING_OPEN"]
            c_fill = [
                o
                for o in c_ord
                if o.get("status") == "FILLED"
                or (o.get("status") == "PARTIALWITHDRAWAL" and int(o.get("executed_qty", 0)) > 0)
            ]
            c_eq_hkd = float(cs["total_equity_cny"]) / max(fx, 0.5)
            print(f"🏛️  [Sleeve C · 单20万跨频正交协同专户] {cs['broker_name']}")
            print("=" * 88)
            print(
                f"专户总权益: ¥{cs['total_equity_cny']:,.2f} (HK${c_eq_hkd:,.2f}) | 初始本金: ¥{cs['initial_capital_cny']:,.2f} | "
                f"累计盈亏: ¥{cs['total_pnl_cny']:+,.2f} ({cs['total_return_pct']:+.2f}%)"
            )
            print(
                f"持仓市值: ¥{cs['positions_value_cny']:,.2f} | 可用现金(含闲置正交T+0预留): ¥{cs['cash_cny']:,.2f} | "
                f"最大回撤: {cs['max_drawdown_pct']:.2f}% | 当前持仓: {len(c_pos)} 只 | 在途/待报单: {len(c_pend)} 笔"
            )
            if c_pos:
                print("\n[持仓明细]")
                print(
                    f"  {'代码':10s} {'名称':12s} {'持仓股数':>8s} {'可卖股数':>8s} {'成本(HKD)':>10s} "
                    f"{'现价(HKD)':>10s} {'市值(CNY)':>12s} {'权重%':>7s} {'盈亏%':>8s} {'止损(HKD)':>10s}"
                )
                for p in c_pos:
                    st_v = float(p.get("stop_price", 0.0) or 0.0)
                    stop_s = f"{st_v:10.3f}" if st_v > 0 else f"{'--':>10s}"
                    print(
                        f"  {p['symbol']:10s} {str(p['name'])[:12]:12s} {int(p['total_qty']):8d} {int(p['sellable_qty']):8d} "
                        f"{float(p['avg_cost']):10.3f} {float(p['market_price']):10.3f} ¥{float(p['market_value_cny']):11,.2f} "
                        f"{float(p['weight_pct']):6.1f}% {float(p['unrealized_pnl_pct']):+7.2f}% {stop_s}"
                    )
            else:
                print("\n[持仓明细] 暂无已成交持仓")
            if c_pend:
                print(f"\n[长桥官方在途/预埋委托单 ({len(c_pend)} 笔)]")
                for o in c_pend:
                    px_d = float(o.get("ref_price") or o.get("fill_price") or 0.0)
                    print(f"  • {o['side']:4s} {o['symbol']:8s} ({o['name']}) {int(o['qty']):6d}股 @ {px_d:.3f} HKD | {o['reason']}")
            if c_fill:
                print(f"\n[长桥最近已成交记录 (近 {min(6, len(c_fill))} 笔)]")
                for o in c_fill[:6]:
                    px_d = float(o.get("fill_price") or o.get("ref_price") or 0.0)
                    fq = int(o.get("executed_qty") or o.get("qty") or 0)
                    print(f"  • [{o['trade_date']}] {o['side']:4s} {o['symbol']:8s} ({o['name']}) {fq:6d}股 @ {px_d:.3f} HKD | {o['reason']}")
        except Exception as exc_c:
            print(f"🏛️  [Sleeve C · 单20万跨频正交协同专户] 网关暂不可达: {exc_c}")
        print()

        for idx_e, (brk, label_tag) in enumerate(
            [
                (lp, "Engine A · 中低频结构化多因子主专户"),
                (lp_hf, "Engine B · 港股免税多空双向高频T+0专户"),
            ]
        ):
            print("=" * 88)
            try:
                s = brk.get_account_summary(live_prices, fx)
                lp_positions = brk.get_positions(live_prices, fx, sleeve_equity_cny=s.total_equity_cny)
                orders = brk.get_orders(fx_hkdcny=fx)
                pending_lp = [o for o in orders if o.get("status") == "PENDING_OPEN"]
                filled_lp = [
                    o
                    for o in orders
                    if o.get("status") == "FILLED"
                    or (o.get("status") == "PARTIALWITHDRAWAL" and int(o.get("executed_qty", 0)) > 0)
                ]
                eq_hkd = s.total_equity_cny / max(fx, 0.5)
                print(f"🏛️  [{label_tag}] {s.broker_name}")
                print("=" * 88)
                print(
                    f"专户总权益: ¥{s.total_equity_cny:,.2f} (HK${eq_hkd:,.2f}) | 初始本金: ¥{s.initial_capital_cny:,.2f} | "
                    f"累计盈亏: ¥{s.total_pnl_cny:+,.2f} ({s.total_return_pct:+.2f}%)"
                )
                print(
                    f"持仓市值: ¥{s.positions_value_cny:,.2f} | 可用现金: ¥{s.cash_cny:,.2f} | "
                    f"最大回撤: {s.max_drawdown_pct:.2f}% | 当前持仓: {len(lp_positions)} 只 | 在途/待报单: {len(pending_lp)} 笔"
                )
                if lp_positions:
                    print("\n[持仓明细]")
                    print(
                        f"  {'代码':10s} {'名称':12s} {'持仓股数':>8s} {'可卖股数':>8s} {'成本(HKD)':>10s} "
                        f"{'现价(HKD)':>10s} {'市值(CNY)':>12s} {'权重%':>7s} {'盈亏%':>8s} {'止损(HKD)':>10s}"
                    )
                    for p in lp_positions:
                        stop_s = f"{p.stop_price:10.3f}" if p.stop_price > 0 else f"{'--':>10s}"
                        print(
                            f"  {p.symbol:10s} {p.name[:12]:12s} {p.total_qty:8d} {p.sellable_qty:8d} "
                            f"{p.avg_cost:10.3f} {p.market_price:10.3f} ¥{p.market_value_cny:11,.2f} "
                            f"{p.weight_pct:6.1f}% {p.unrealized_pnl_pct:+7.2f}% {stop_s}"
                        )
                else:
                    print("\n[持仓明细] 暂无已成交持仓")

                if pending_lp:
                    print(f"\n[长桥官方在途/预埋委托单 ({len(pending_lp)} 笔)]")
                    for o in pending_lp:
                        px_disp = float(o.get("ref_price") or o.get("fill_price") or 0.0)
                        rem_q = int(o.get("remaining_qty", o["qty"]))
                        tot_q = int(o["qty"])
                        qty_lbl = f"{rem_q:6d}股(总{tot_q})" if rem_q != tot_q else f"{tot_q:6d}股"
                        print(
                            f"  • {o['side']:4s} {o['symbol']:8s} ({o['name']}) "
                            f"{qty_lbl} @ {px_disp:.3f} {o.get('currency', 'HKD')} | {o['reason']}"
                        )

                if filled_lp:
                    print(f"\n[长桥最近已成交记录 (近 {min(6, len(filled_lp))} 笔)]")
                    for o in filled_lp[:6]:
                        px_disp = float(o.get("fill_price") or o.get("ref_price") or 0.0)
                        fill_q = int(o.get("executed_qty") or o.get("qty") or 0)
                        print(
                            f"  • [{o['trade_date']}] {o['side']:4s} {o['symbol']:8s} ({o['name']}) "
                            f"{fill_q:6d}股 @ {px_disp:.3f} {o.get('currency', 'HKD')} | {o['reason']}"
                        )
            except Exception as exc:
                print(f"🏛️  [{label_tag}] 网关暂不可达或网络离线: {exc}")
            print()

    print_account_report("walkforward_90d", "中低频主引擎近90日走步模拟账本 (20万本金)", live_prices, fx)
    print_account_report("hf_walkforward_90d", "高频多空T+0引擎近90日小时级走步账本 (20万本金)", live_prices, fx)
    print_account_report("live_paper", "本地全新20万对比模拟账户", live_prices, fx)


if __name__ == "__main__":
    main()
