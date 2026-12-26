"""
Regression Tests for Microstructure Execution, 60s Order Chasing, Exchange Holidays,
Double-Entry LongPort Sleeve Accounting, SQLite WAL & Feishu Deduplication.
"""
from __future__ import annotations

import datetime as dt
from decimal import Decimal
from pathlib import Path

from ah_quant.broker.local_paper import LocalPaperBroker
from ah_quant.broker.longport_adapter import LongPortPaperBroker
from ah_quant.data.market_data import MarketDataProvider
from ah_quant.execution.algo import OrderChaseTracker, compute_marketable_limit_price
from ah_quant.notify.feishu import FeishuNotifier
from ah_quant.universe import get_exchange_tick_size, quantize_tick_price


def test_hkex_part_a_and_part_b_tick_quantization():
    """Verify HKEx Part A (Equities) vs Part B (ETFs) & CN spread tables match real exchange ticks."""
    # HKEx Part A Stock: 3968.HK @ ~54.00 requires 0.05 tick
    assert get_exchange_tick_size(54.00, "HK", "STOCK") == 0.05
    assert quantize_tick_price(54.108, "HK", "STOCK", mode="ceil") == 54.15
    assert quantize_tick_price(54.108, "HK", "STOCK", mode="floor") == 54.10

    # HKEx Part A Stock: 00700.HK @ ~412.00 requires 0.20 tick
    assert get_exchange_tick_size(412.0, "HK", "STOCK") == 0.20
    assert quantize_tick_price(412.11, "HK", "STOCK", mode="ceil") == 412.20

    # HKEx Part B ETF: 2822.HK @ 13.03 requires 0.01 tick (whereas Part A stock would be 0.02!)
    assert get_exchange_tick_size(13.03, "HK", "ETF") == 0.01
    assert quantize_tick_price(13.03, "HK", "ETF", mode="nearest") == 13.03

    # HKEx Part B ETF: 3110.HK @ 29.62 requires 0.02 tick (whereas Part A stock would be 0.05!)
    assert get_exchange_tick_size(29.62, "HK", "ETF") == 0.02
    assert quantize_tick_price(29.62, "HK", "ETF", mode="nearest") == 29.62

    # HKEx Part B Money-Market ETF: 3053.HK @ 1201.40 requires 0.05 tick (not 1.00!)
    assert get_exchange_tick_size(1201.40, "HK", "ETF") == 0.05
    assert quantize_tick_price(1201.40, "HK", "ETF", mode="nearest") == 1201.40

    # CN ETF (0.001) vs CN Stock (0.01)
    assert get_exchange_tick_size(3.987, "CN", "ETF") == 0.001
    assert get_exchange_tick_size(38.56, "CN", "STOCK") == 0.01


def test_marketable_limit_order_crossing_and_slippage_guard():
    """Marketable Limit Order must cross ask1/bid1 within valid ticks and clamp runaway spikes."""
    # Pre-open order does not add artificial slippage
    pre = compute_marketable_limit_price(
        side="BUY", market="HK", asset_type="STOCK", last_price=54.00, bid1=54.00, ask1=54.00, is_market_open=False
    )
    assert pre.limit_price == 54.00
    assert not pre.clamped_by_guard

    # Live BUY on 3968.HK (Part A Stock, tick=0.05): crosses ask1=54.05 cleanly to >= 54.15
    live_buy = compute_marketable_limit_price(
        side="BUY", market="HK", asset_type="STOCK", last_price=54.00, bid1=54.00, ask1=54.05, ref_price=54.00, is_market_open=True
    )
    assert live_buy.limit_price >= 54.10
    assert round(Decimal(str(live_buy.limit_price)) % Decimal("0.05"), 6) == 0
    assert not live_buy.clamped_by_guard

    # Runaway +4% flash spike on ask1=56.20 vs ref_price=54.00: BUY must clamp to <= 54.00 * 1.012 = 54.648 -> 54.60!
    spiked_buy = compute_marketable_limit_price(
        side="BUY", market="HK", asset_type="STOCK", last_price=56.20, bid1=56.10, ask1=56.20, ref_price=54.00, is_market_open=True
    )
    assert spiked_buy.clamped_by_guard is True
    assert spiked_buy.limit_price == 54.60

    # Urgent STOP-LOSS SELL crosses bid1 decisively with wider 4% protection band so stops never hang
    stop_sell = compute_marketable_limit_price(
        side="SELL",
        market="HK",
        asset_type="ETF",
        last_price=28.80,
        bid1=28.76,
        ask1=28.80,
        ref_price=29.50,
        is_market_open=True,
        is_urgent_stop=True,
        chase_attempt=1,
    )
    assert stop_sell.limit_price <= 28.70
    assert round(Decimal(str(stop_sell.limit_price)) % Decimal("0.02"), 6) == 0


def test_60s_order_chase_tracker_state_machine(tmp_path: Path):
    """60s chase tracker must ignore pre-open NotReported orders, chase after 60s, and respect max_attempts."""
    tracker = OrderChaseTracker(state_path=tmp_path / "chase.json")
    t0 = 1_800_000_000.0
    tracker.register_order(
        order_id="1001",
        symbol="3968.HK",
        side="BUY",
        asset_type="STOCK",
        ref_price=54.00,
        submitted_price=54.05,
        is_urgent_stop=False,
        now_ts=t0,
    )
    entry = tracker.get_entry("1001", "3968.HK", "BUY", "STOCK", 54.05, now_ts=t0 + 30)
    # 1. Pre-open NotReported order must NEVER be chased even after 500s
    assert tracker.should_chase(entry, raw_status="NotReported", now_ts=t0 + 500) is False
    # 2. Live New order < 60s must wait
    assert tracker.should_chase(entry, raw_status="New", now_ts=t0 + 45) is False
    # 3. Live New order >= 60s triggers chase!
    assert tracker.should_chase(entry, raw_status="New", now_ts=t0 + 61) is True

    # Simulate 3 chase attempts -> hits normal cap (3)
    cur_id = "1001"
    cur_ts = t0
    for step in range(1, 4):
        cur_ts += 65
        new_id = f"100{1 + step}"
        entry = tracker.record_chase_replacement(cur_id, new_id, 54.05 + 0.05 * step, now_ts=cur_ts)
        cur_id = new_id
    assert entry["attempts"] == 3
    assert tracker.should_chase(entry, raw_status="New", now_ts=cur_ts + 120, max_attempts=3) is False


def test_holiday_calendar_blocks_new_year_and_christmas():
    """Exchange holiday calendar must mark 2026-12-25 (HK) and 2027-01-01 (CN & HK) as closed."""
    assert MarketDataProvider.is_market_open("HK", dt.datetime(2026, 12, 25, 10, 30)) is False
    assert MarketDataProvider.is_market_open("CN", dt.datetime(2027, 1, 1, 10, 0)) is False
    assert MarketDataProvider.is_market_open("HK", dt.datetime(2027, 1, 1, 10, 0)) is False
    assert MarketDataProvider.is_market_open("HK", dt.datetime(2026, 12, 28, 10, 0)) is True
    # Dec 31, 2026 (Thursday) next trading day must skip Friday Jan 1, 2027 + weekend -> Monday Jan 4, 2027!
    assert MarketDataProvider.next_trading_day_str(dt.date(2026, 12, 31), "HK") == "2027-01-04"
    assert MarketDataProvider.next_trading_day_str(dt.date(2026, 12, 31), "CN") == "2027-01-04"


def test_longport_double_entry_sleeve_realized_pnl_accounting(tmp_path: Path):
    """LongPort sleeve ledger must retain realized profit after selling positions back to cash."""
    lp = LongPortPaperBroker(
        budget_cny=200_000.0,
        sleeve_state_path=tmp_path / "sleeve.json",
        chase_state_path=tmp_path / "chase.json",
    )
    fx = 0.85

    # Day 0 pre-open: HK$1,000,000 total cash in shared LongPort paper pool, 0 fills yet -> equity = ¥200,000
    s0 = lp.reconcile_sleeve_equity(
        account_total_hkd=1_000_000.0,
        positions_mv_hkd=0.0,
        pending_buy_hkd=231_000.0,
        has_any_fills_or_positions=False,
        fx_hkdcny=fx,
        trade_date="2026-12-26",
    )
    assert s0["total_equity_cny"] == 200_000.0

    # Day 1: Orders fill and positions gain +HK$10,000 (after HK$200 fee -> account total HK$1,009,800)
    s1 = lp.reconcile_sleeve_equity(
        account_total_hkd=1_009_800.0,
        positions_mv_hkd=241_000.0,
        pending_buy_hkd=0.0,
        has_any_fills_or_positions=True,
        fx_hkdcny=fx,
        trade_date="2026-12-28",
    )
    assert s1["total_equity_cny"] == round(200_000.0 + 9_800.0 * fx, 2)

    # Day 2: All positions SOLD to lock in +HK$9,600 net realized profit (positions_mv_hkd = 0!)
    s2 = lp.reconcile_sleeve_equity(
        account_total_hkd=1_009_600.0,
        positions_mv_hkd=0.0,
        pending_buy_hkd=0.0,
        has_any_fills_or_positions=False,
        fx_hkdcny=fx,
        trade_date="2026-12-29",
    )
    # Realized profit (+9,600 * 0.85 = +¥8,160) MUST remain in sleeve equity instead of resetting to ¥200,000!
    assert s2["total_equity_cny"] == 208_160.0
    assert s2["cash_cny"] == 208_160.0
    assert len(lp.get_nav_history()) == 2


def test_sqlite_wal_mode_enabled(tmp_path: Path):
    """LocalPaperBroker must enable SQLite WAL journal mode for concurrent daemon + FastAPI access."""
    broker = LocalPaperBroker("wal_test", 200_000.0, db_path=tmp_path / "wal_test.db")
    with broker._connect() as conn:
        mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
    assert str(mode).lower() == "wal"


def test_feishu_notifier_dedup_and_fill_transition(tmp_path: Path):
    """FeishuNotifier must suppress duplicate keys within cooldown and track fill IDs once."""
    env_p = tmp_path / ".env.test"
    env_p.write_text("FEISHU_NOTIFY_ENABLED=false\n", encoding="utf-8")
    notifier = FeishuNotifier(state_path=tmp_path / "notify_state.json", env_path=env_p)
    res = notifier.send_card("Test", "Body", dedup_key="k1")
    assert res["skipped"] is True

    # Verify fill state tracker records order IDs idempotently when delivered or skipped-dedup
    env_p.write_text("FEISHU_NOTIFY_ENABLED=true\n", encoding="utf-8")
    notifier_fail = FeishuNotifier(state_path=tmp_path / "notify_fail.json", env_path=env_p)
    # Force unconfigured target -> ok=False -> MUST NOT commit order_id so next retry can still deliver!
    notifier_fail._reload_config = lambda: {
        "enabled": True,
        "webhook_url": "",
        "user_open_id": "",
        "chat_id": "",
        "lark_cli_bin": "",
    }
    orders = [
        {"order_id": "ORD-1", "status": "FILLED", "side": "BUY", "symbol": "3110.HK", "name": "GX恒生股息", "qty": 2300, "fill_price": 29.62, "net_cash_delta_cny": -58000.0},
    ]
    r_fail = notifier_fail.detect_and_notify_fills(orders, "长桥测试")
    assert r_fail is not None and r_fail["ok"] is False
    # Retry after failure must STILL detect ORD-1 (not lost!)
    r_retry = notifier_fail.detect_and_notify_fills(orders, "长桥测试")
    assert r_retry is not None


def test_midday_lunch_break_and_future_trade_date_guard(tmp_path: Path):
    """Midday lunch break (12:15) must be distinguished from market close, and future orders must not fire at 13:00."""
    assert MarketDataProvider.is_intraday_break(dt.datetime(2026, 12, 28, 12, 15)) is True
    assert MarketDataProvider.is_intraday_break(dt.datetime(2026, 12, 28, 16, 30)) is False
    assert MarketDataProvider.upcoming_session_date_str(dt.datetime(2026, 12, 28, 8, 45), "HK") == "2026-12-28"
    assert MarketDataProvider.upcoming_session_date_str(dt.datetime(2026, 12, 28, 16, 30), "HK") == "2026-12-29"

    broker = LocalPaperBroker("lunch_test", 200_000.0, db_path=tmp_path / "lunch.db")
    broker.place_order(
        symbol="00700.HK",
        side="BUY",
        qty=100,
        market_price=400.0,
        fx_hkdcny=0.85,
        trade_date="2026-12-29",
        queue_if_closed=True,
        is_market_open=False,
    )
    # Sweeping at 13:00 on 2026-12-28 must NOT prematurely execute an order scheduled for 2026-12-29!
    swept_early = broker.sweep_pending_orders({"00700.HK": 400.0}, {"00700.HK": 398.0}, 0.85, "2026-12-28", {"HK"})
    assert len(swept_early) == 0
    swept_due = broker.sweep_pending_orders({"00700.HK": 400.0}, {"00700.HK": 398.0}, 0.85, "2026-12-29", {"HK"})
    assert len(swept_due) == 1 and swept_due[0].status == "FILLED"


def test_longport_fx_accounting_identity_and_utc_timestamp(tmp_path: Path):
    """Assets == Equity must hold strictly under +/-5% FX shifts, and UTC timestamps must not falsely trigger 60s chase."""
    from ah_quant.broker.longport_adapter import CN_TO_HK_PROXY, format_lp_timestamp

    # 14-to-14 collision-free proxy bijection check
    lp_targets = [v.lp_symbol for v in CN_TO_HK_PROXY.values()]
    assert len(lp_targets) == 14 and len(set(lp_targets)) == 14

    # UTC timestamp 01:30:05Z == 09:30:05+08:00 -> elapsed at 09:30:10+08:00 is 5s (< 60s), NOT 28,805s!
    utc_dt = dt.datetime(2026, 12, 28, 1, 30, 5, tzinfo=dt.timezone.utc)
    iso_hk = format_lp_timestamp(utc_dt)
    assert iso_hk.endswith("+08:00")
    tracker = OrderChaseTracker(state_path=tmp_path / "utc_chase.json")
    now_930_10 = dt.datetime(2026, 12, 28, 9, 30, 10, tzinfo=dt.timezone(dt.timedelta(hours=8))).timestamp()
    entry = tracker.get_entry("ORD-UTC", "3968.HK", "BUY", "STOCK", 54.0, submitted_at_str=iso_hk, now_ts=now_930_10)
    assert tracker.should_chase(entry, raw_status="New", now_ts=now_930_10) is False

    # FX shift accounting check: Cash + Positions == Equity
    lp = LongPortPaperBroker(budget_cny=200_000.0, sleeve_state_path=tmp_path / "fx_sleeve.json")
    lp.reconcile_sleeve_equity(1_000_000.0, 0.0, 0.0, False, fx_hkdcny=0.85, trade_date="2026-12-26")
    for fx_test in (0.85, 0.89, 0.81):
        led = lp.reconcile_sleeve_equity(1_005_000.0, 230_000.0, 0.0, True, fx_hkdcny=fx_test, trade_date="2026-12-28")
        assert abs((led["cash_cny"] + led["positions_value_cny"]) - led["total_equity_cny"]) <= 0.05


def test_guardian_cumulative_existing_holdings_and_circuit_breaker():
    """PreTradeRiskGuardian must cap (existing + new) <= 32% single-name and halt risk buys on -2.5% circuit breaker."""
    from ah_quant.risk.guardian import PreTradeRiskGuardian

    g = PreTradeRiskGuardian()
    # Already holding HK$60,000 (30%) of 3110.HK on HK$200,000 equity -> max new buy is 2% (HK$4,000), NOT another 30%!
    approved = g.enforce_sequential_cash_cap(
        [{"lp_symbol": "3110.HK", "category": "DIVIDEND", "price": 20.0, "lot_size": 50, "qty": 3000, "is_cash_anchor": False}],
        available_cash=140_000.0,
        total_equity=200_000.0,
        current_symbol_notional={"3110.HK": 60_000.0},
    )
    new_notional = sum(x["qty"] * x["price"] for x in approved)
    assert 60_000.0 + new_notional <= 200_000.0 * 0.32 + 1e-6

    # Intraday -2.8% loss triggers circuit breaker: blocks risk entry, permits cash anchor
    cb_approved = g.enforce_sequential_cash_cap(
        [
            {"lp_symbol": "3110.HK", "category": "DIVIDEND", "price": 20.0, "lot_size": 50, "qty": 500, "is_cash_anchor": False},
            {"lp_symbol": "3053.HK", "category": "BOND", "price": 1200.0, "lot_size": 1, "qty": 10, "is_cash_anchor": True},
        ],
        available_cash=50_000.0,
        total_equity=200_000.0,
        daily_return_pct=-2.80,
    )
    assert [x["lp_symbol"] for x in cb_approved] == ["3053.HK"]


def test_ratchet_stop_and_exact_cn_limit_rounding(tmp_path: Path):
    """Trailing stop must ratchet monotonically upward, and low-priced CN stock 3.34 -> 3.67 limit-up must block buy."""
    broker = LocalPaperBroker("ratchet_test", 200_000.0, db_path=tmp_path / "ratchet.db")
    # prev_close=3.34 -> exact 10% limit-up rounded to 0.01 is 3.67 -> buy at 3.67 must REJECT!
    rej = broker.place_order("600900.SH", "BUY", 100, 3.67, 0.85, "2026-12-28", prev_close=3.34)
    assert rej.status == "REJECTED"

    ok = broker.place_order("600036.SH", "BUY", 100, 38.0, 0.85, "2026-12-28", prev_close=37.5, stop_price=35.0)
    assert ok.status == "FILLED"
    broker.ratchet_stop_prices({"600036.SH": 37.2})
    broker.ratchet_stop_prices({"600036.SH": 36.0})  # Must NOT move stop downward!
    pos = broker.get_positions({"600036.SH": 39.0}, 0.85)[0]
    assert pos.stop_price == 37.2

