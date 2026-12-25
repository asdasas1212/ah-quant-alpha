"""Unit tests for Institutional Local A+H Paper Trading Broker (T+1, T+0, Fees, Lots, Limits)."""
from __future__ import annotations

from pathlib import Path

from ah_quant.broker.local_paper import LocalPaperBroker
from ah_quant.universe import ASSET_BY_SYMBOL, compute_execution_fees


def test_cn_t_plus_one_settlement_lock_and_next_day_unfreeze(tmp_path: Path):
    db = tmp_path / "test_paper.db"
    broker = LocalPaperBroker(account_id="t1_test", initial_capital_cny=500_000.0, db_path=db)

    # Day 1: Buy 1000 shares of 600036.SH (招商银行, CN T+1 Stock)
    buy_rec = broker.place_order(
        symbol="600036.SH",
        side="BUY",
        qty=1000,
        market_price=40.0,
        fx_hkdcny=0.88,
        trade_date="2026-12-24",
        prev_close=39.5,
        stop_price=37.0,
        reason="unit test buy",
    )
    assert buy_rec.status == "FILLED"

    # Attempt same-day SELL on 2026-12-24 -> MUST BE REJECTED by A-share T+1 rule!
    same_day_sell = broker.place_order(
        symbol="600036.SH",
        side="SELL",
        qty=500,
        market_price=40.8,
        fx_hkdcny=0.88,
        trade_date="2026-12-24",
        prev_close=39.5,
    )
    assert same_day_sell.status == "REJECTED"
    assert "T+1" in same_day_sell.reason

    # Next trading day (2026-12-25): shares automatically unfreeze and SELL succeeds!
    next_day_sell = broker.place_order(
        symbol="600036.SH",
        side="SELL",
        qty=500,
        market_price=41.0,
        fx_hkdcny=0.88,
        trade_date="2026-12-25",
        prev_close=40.0,
    )
    assert next_day_sell.status == "FILLED"
    assert next_day_sell.stamp_duty > 0  # CN stock sell pays 5bps stamp duty

    pos = broker.get_positions({"600036.SH": 41.0}, 0.88, as_of_date="2026-12-25")
    assert len(pos) == 1
    assert pos[0].total_qty == 500
    assert pos[0].sellable_qty == 500
    assert pos[0].t1_frozen_qty == 0


def test_hk_t_plus_zero_intraday_turnaround_and_stamp_duty(tmp_path: Path):
    db = tmp_path / "test_hk.db"
    broker = LocalPaperBroker(account_id="hk_test", initial_capital_cny=500_000.0, db_path=db)

    # Buy 200 shares (2 lots) of 00700.HK (腾讯控股, HK T+0 Stock)
    buy_rec = broker.place_order(
        symbol="00700.HK",
        side="BUY",
        qty=200,
        market_price=360.0,
        fx_hkdcny=0.86,
        trade_date="2026-12-24",
    )
    assert buy_rec.status == "FILLED"
    assert buy_rec.stamp_duty >= 72.0  # HK both-side 0.10% stamp duty rounded up to HK$1

    # Same-day intraday SELL on HK market -> ALLOWED (T+0)!
    sell_rec = broker.place_order(
        symbol="00700.HK",
        side="SELL",
        qty=200,
        market_price=365.0,
        fx_hkdcny=0.86,
        trade_date="2026-12-24",
    )
    assert sell_rec.status == "FILLED"
    assert broker.get_positions({"00700.HK": 365.0}, 0.86) == []


def test_board_lot_and_limit_up_guards(tmp_path: Path):
    db = tmp_path / "test_guards.db"
    broker = LocalPaperBroker(account_id="guard_test", initial_capital_cny=500_000.0, db_path=db)

    # Odd lot (150 shares on 100-lot stock) rejected
    odd = broker.place_order("510300.SH", "BUY", 150, 4.0, 0.88, "2026-12-25")
    assert odd.status == "REJECTED"

    # Limit-up (+10%) buy rejected on CN 10%-limit stock
    lim = broker.place_order("600036.SH", "BUY", 100, 44.0, 0.88, "2026-12-25", prev_close=40.0)
    assert lim.status == "REJECTED"
    assert "涨停" in lim.reason


def test_etf_stamp_duty_exemption():
    cn_etf_fee = compute_execution_fees(ASSET_BY_SYMBOL["510300.SH"], "SELL", 4.0, 10000)
    hk_etf_fee = compute_execution_fees(ASSET_BY_SYMBOL["02800.HK"], "BUY", 22.8, 5000)
    assert cn_etf_fee.stamp_duty == 0.0
    assert hk_etf_fee.stamp_duty == 0.0
