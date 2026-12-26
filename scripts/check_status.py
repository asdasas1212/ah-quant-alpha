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
from ah_quant.broker.longport_adapter import LongPortPaperBroker
from ah_quant.data.market_data import MarketDataProvider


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
    print(f"实时汇率 HKDCNY = {fx:.4f} | Web 可视化终端: http://127.0.0.1:8688\n")

    lp = LongPortPaperBroker()
    if lp.is_configured():
        s = lp.get_account_summary(live_prices, fx)
        orders = lp.get_orders(fx_hkdcny=fx)
        print("=" * 88)
        print(f"🏛️  {s.broker_name}")
        print("=" * 88)
        print(
            f"策略分配额度(折合CNY): ¥{s.total_equity_cny:,.2f} (HK${lp.budget_hkd:,.2f}) | "
            f"当前持仓数: {s.position_count} | 官方在途/预埋委托单: {len(orders)} 笔"
        )
        for o in orders:
            print(
                f"  • [官方单号 #{o['order_id']}] {o['side']:4s} {o['symbol']:8s} ({o['name']}) "
                f"{o['qty']:6d}股 @ {o['ref_price']:.3f} HKD | 状态: {o.get('raw_status', o['status'])} | {o['reason']}"
            )
        print()

    print_account_report("walkforward_90d", "近90交易日实盘级走步模拟账本 (20万本金)", live_prices, fx)
    print_account_report("live_paper", "本地全新20万对比模拟账户", live_prices, fx)


if __name__ == "__main__":
    main()
