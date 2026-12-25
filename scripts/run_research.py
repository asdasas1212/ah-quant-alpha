#!/usr/bin/env python3
"""
Run full 3-year (2024-2026) A+H Empirical Market Discovery & Multi-Strategy Comparison,
and initialize both the 90-day Walk-Forward Shadow Account and the fresh Live Paper Account.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ah_quant.backtest.engine import run_full_empirical_suite
from ah_quant.runner.paper_daemon import PaperTradingDaemon


def main() -> None:
    print("=== [1/3] Running 3-Year (2024-2026) A+H Multi-Strategy Empirical Suite ===")
    report = run_full_empirical_suite()
    print(f"As of Date: {report['as_of_date']} | Live HKDCNY: {report['fx_hkdcny']:.4f}\n")
    for st in report["strategies"]:
        f = st["full_3yr"]
        oos = st["out_of_sample_25H2_26"]
        print(
            f"  • {st['name']:44s} | 3Yr: {f['total_return_pct']:+6.2f}% "
            f"(CAGR {f['cagr_pct']:+5.2f}%, Sharpe {f['sharpe']:.3f}, MDD {f['max_drawdown_pct']:6.2f}%) "
            f"| OOS Sharpe: {oos['sharpe']:.3f} | 2026: {st['year_2026_pct']:+6.2f}%"
        )

    daemon = PaperTradingDaemon()
    print("\n=== [2/3] Bootstrapping 90-Session Walk-Forward Paper Account (walkforward_90d) ===")
    wf_summary = daemon.bootstrap_walkforward_account(lookback_sessions=90, force=True)
    print(
        f"  Walk-Forward Equity: ¥{wf_summary['total_equity_cny']:,.2f} "
        f"({wf_summary['total_return_pct']:+.2f}%, MDD {wf_summary['max_drawdown_pct']:.2f}%, "
        f"Fees ¥{wf_summary['cumulative_fees_cny']:,.2f}, Pending Orders: {wf_summary['pending_order_count']})"
    )

    print("\n=== [3/3] Syncing Fresh Live Paper Account & Queuing Next-Open Orders (live_paper) ===")
    live_status = daemon.sync_live_paper_account()
    print(f"  Live Daemon Status: {live_status}")


if __name__ == "__main__":
    main()
