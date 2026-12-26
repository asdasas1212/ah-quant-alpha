"""
Round-2 Red-Team Regression Suite:
1. Cross-process `fcntl.flock` mutual exclusion & atomic `os.replace` JSON persistence (zero `JSONDecodeError`, zero double-order race between `PaperTradingDaemon` and FastAPI `POST /api/sync`).
2. Week-2+ LongPort `sync_target_weights` rotation:
   - Exact `3053.HK` cash-release sizing even when `target_weights["511010.SH"] == 0`.
   - Zero sell-then-buy wash trade on `3053.HK` when new candidates are blocked by HKD Chandelier stop (`px_hk < st_hk`) or circuit breaker.
   - Asynchronous `SELL` fill verification: defers `BUY` orders while `SELL` is still `New`/`NotReported` (never breaches `budget_hkd` into shared HK$1M pool and never triggers buying-power rejection), then completes Phase-2 `BUY`s automatically once `SELL` fills.
3. Dashboard, `compute_portfolio_risk_report`, `check_status.py`, `FutuPaperBroker`, and `OrderChaseTracker` edge cases (empty account, single-day NAV, newly listed proxy ETFs, partial-trim stop cancel race, UTC timezone parsing, XSS sanitization).
"""
from __future__ import annotations

import concurrent.futures
import datetime as dt
import json
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from ah_quant.broker.futu_adapter import FutuPaperBroker
from ah_quant.broker.local_paper import LocalPaperBroker
from ah_quant.broker.longport_adapter import (
    LP_CASH_ANCHOR_SYMBOL,
    LongPortPaperBroker,
    compute_hk_proxy_chandelier_stops,
)
from ah_quant.dashboard.app import app
from ah_quant.data.market_data import LiveQuote, MarketDataProvider
from ah_quant.execution.algo import OrderChaseTracker
from ah_quant.io_guard import FileLock, atomic_write_json
from ah_quant.risk.guardian import compute_portfolio_risk_report
from ah_quant.runner.paper_daemon import PaperTradingDaemon


# ==================== Mock LongPort SDK Structures ====================
@dataclass
class _MockCashInfo:
    currency: str
    available_cash: float
    frozen_cash: float = 0.0


@dataclass
class _MockBalance:
    cash_infos: List[_MockCashInfo]
    frozen_transaction_fees: float = 0.0


@dataclass
class _MockPos:
    symbol: str
    symbol_name: str
    quantity: int
    available_quantity: int
    cost_price: float


@dataclass
class _MockChannel:
    account_channel: str
    positions: List[_MockPos]


@dataclass
class _MockPosResp:
    channels: List[_MockChannel]


@dataclass
class _MockOrder:
    order_id: str
    symbol: str
    side: str
    quantity: int
    executed_quantity: int
    price: float
    executed_price: float
    status: str
    submitted_at: dt.datetime
    currency: str = "HKD"
    remark: str = ""
    stock_name: str = ""


@dataclass
class _MockSubmitResp:
    order_id: str


class _StatefulMockLongPortCtx:
    """Thread-safe simulated LongPort TradeContext supporting both instant-fill and async-resting SELL modes."""

    def __init__(
        self,
        positions: Dict[str, _MockPos],
        hkd_avail: float,
        instant_fill_sells: bool = True,
        lag_today_orders: bool = False,
        api_delay_sec: float = 0.0,
    ):
        self._lock = threading.Lock()
        self.positions = dict(positions)
        self.hkd_avail = float(hkd_avail)
        self.hkd_frozen = 0.0
        self.instant_fill_sells = instant_fill_sells
        self.lag_today_orders = lag_today_orders
        self.api_delay_sec = api_delay_sec
        self.orders: List[_MockOrder] = []
        self._seq = 1000

    def stock_positions(self) -> _MockPosResp:
        if self.api_delay_sec > 0:
            time.sleep(self.api_delay_sec)
        with self._lock:
            pos_list = [
                _MockPos(p.symbol, p.symbol_name, p.quantity, p.available_quantity, p.cost_price)
                for p in self.positions.values()
                if p.quantity > 0
            ]
        return _MockPosResp(channels=[_MockChannel("lb_papertrading", pos_list)])

    def account_balance(self) -> List[_MockBalance]:
        with self._lock:
            return [_MockBalance(cash_infos=[_MockCashInfo("HKD", self.hkd_avail, self.hkd_frozen)])]

    def today_orders(self, order_id=None, **kwargs) -> List[_MockOrder]:
        if self.api_delay_sec > 0:
            time.sleep(self.api_delay_sec)
        if self.lag_today_orders:
            return []
        with self._lock:
            if order_id is not None:
                return [o for o in self.orders if str(o.order_id) == str(order_id)]
            return list(self.orders)

    def history_orders(self, **kwargs) -> List[_MockOrder]:
        return []

    def cancel_order(self, order_id: str) -> None:
        with self._lock:
            for o in self.orders:
                if o.order_id == str(order_id) and o.status not in ("Filled", "Canceled"):
                    o.status = "Canceled"

    def submit_order(
        self,
        symbol: str,
        order_type,
        side,
        submitted_quantity,
        time_in_force,
        submitted_price,
        remark: str = "",
    ) -> _MockSubmitResp:
        if self.api_delay_sec > 0:
            time.sleep(self.api_delay_sec)
        with self._lock:
            self._seq += 1
            oid = f"900000000000{self._seq}"
            qty = int(submitted_quantity)
            px = float(submitted_price)
            is_buy = "Buy" in str(side)
            now_utc = dt.datetime.now(dt.timezone.utc)

            if not is_buy and self.instant_fill_sells:
                pos = self.positions.get(symbol)
                if pos:
                    pos.quantity = max(0, pos.quantity - qty)
                    pos.available_quantity = max(0, pos.available_quantity - qty)
                self.hkd_avail += qty * px * 0.9997
                ord_obj = _MockOrder(
                    order_id=oid,
                    symbol=symbol,
                    side="OrderSide.Sell",
                    quantity=qty,
                    executed_quantity=qty,
                    price=px,
                    executed_price=px,
                    status="Filled",
                    submitted_at=now_utc,
                    remark=remark,
                )
            else:
                if is_buy:
                    self.hkd_avail -= qty * px
                    self.hkd_frozen += qty * px
                else:
                    pos = self.positions.get(symbol)
                    if pos:
                        pos.available_quantity = max(0, pos.available_quantity - qty)
                ord_obj = _MockOrder(
                    order_id=oid,
                    symbol=symbol,
                    side="OrderSide.Buy" if is_buy else "OrderSide.Sell",
                    quantity=qty,
                    executed_quantity=0,
                    price=px,
                    executed_price=0.0,
                    status="New",
                    submitted_at=now_utc,
                    remark=remark,
                )
            self.orders.append(ord_obj)
            return _MockSubmitResp(order_id=oid)

    def fill_all_open_sells(self) -> None:
        with self._lock:
            for o in self.orders:
                if "Sell" in o.side and o.status != "Filled":
                    rem = o.quantity - o.executed_quantity
                    o.executed_quantity = o.quantity
                    o.executed_price = o.price
                    o.status = "Filled"
                    pos = self.positions.get(o.symbol)
                    if pos:
                        pos.quantity = max(0, pos.quantity - rem)
                    self.hkd_avail += rem * o.price * 0.9997


def _make_quote(sym: str, px: float) -> LiveQuote:
    return LiveQuote(
        symbol=sym,
        name=sym,
        market="HK",
        currency="HKD",
        price=px,
        prev_close=px,
        open=px,
        high=px,
        low=px,
        volume=1_000_000.0,
        bid1=px,
        ask1=px,
        change_pct=0.0,
        timestamp="2026-12-28 10:00:00",
    )


# ==================== 1. Concurrency & Atomic Persistence Tests ====================
def test_atomic_json_no_torn_reads_under_heavy_concurrency(tmp_path: Path):
    """Concurrent readers must NEVER observe empty/half-written JSON (`JSONDecodeError`) during atomic writes."""
    target = tmp_path / "state.json"
    atomic_write_json(target, {"step": 0, "items": list(range(50))})
    stop_flag = threading.Event()
    errors: List[Exception] = []

    def writer_loop(tid: int):
        for i in range(60):
            atomic_write_json(target, {"writer": tid, "step": i, "payload": [f"val_{tid}_{k}" for k in range(80)]})
        stop_flag.set()

    def reader_loop():
        while not stop_flag.is_set():
            try:
                raw = target.read_text(encoding="utf-8")
                parsed = json.loads(raw)
                assert "step" in parsed
            except Exception as exc:
                errors.append(exc)
                break

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        futs = [pool.submit(writer_loop, 1), pool.submit(writer_loop, 2)]
        futs.extend(pool.submit(reader_loop) for _ in range(4))
        for f in futs:
            f.result()

    assert errors == [], f"Torn JSON read detected: {errors}"


def test_cross_process_file_lock_exclusivity(tmp_path: Path):
    """Kernel `fcntl.flock` must serialize critical sections across independent OS child processes."""
    lock_file = tmp_path / "cross_proc.lock"
    log_file = tmp_path / "intervals.jsonl"

    worker_code = (
        "import json, os, sys, time\n"
        "from pathlib import Path\n"
        "from ah_quant.io_guard import FileLock\n"
        "lock_p, log_p = Path(sys.argv[1]), Path(sys.argv[2])\n"
        "with FileLock(lock_p, timeout=15.0):\n"
        "    with FileLock(lock_p, timeout=5.0):\n"  # Also verify re-entrancy in same thread!
        "        t_in = time.monotonic()\n"
        "        time.sleep(0.12)\n"
        "        t_out = time.monotonic()\n"
        "        with open(log_p, 'a', encoding='utf-8') as f:\n"
        "            f.write(json.dumps({'pid': os.getpid(), 'in': t_in, 'out': t_out}) + '\\n')\n"
    )
    procs = [
        subprocess.Popen([sys.executable, "-c", worker_code, str(lock_file), str(log_file)])
        for _ in range(3)
    ]
    for p in procs:
        assert p.wait(timeout=15) == 0

    records = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(records) == 3
    records.sort(key=lambda r: r["in"])
    for idx in range(1, len(records)):
        assert records[idx]["in"] >= records[idx - 1]["out"] - 1e-4, f"Overlapping lock intervals: {records}"


def test_daemon_vs_api_sync_no_double_order_race(tmp_path: Path, monkeypatch):
    """
    When `PaperTradingDaemon` and FastAPI `POST /api/sync` invoke `sync_live_paper_account()`
    simultaneously, `FileLock` + in-flight order tracking must prevent duplicate order submission!
    """
    mock_ctx = _StatefulMockLongPortCtx(
        positions={},
        hkd_avail=1_000_000.0,
        instant_fill_sells=False,
        lag_today_orders=True,  # Simulate worst-case LongPort REST indexing lag where today_orders() still returns []!
        api_delay_sec=0.03,
    )

    quotes_map = {
        "3110.HK": _make_quote("3110.HK", 29.60),
        "3070.HK": _make_quote("3070.HK", 21.00),
        "3188.HK": _make_quote("3188.HK", 42.00),
        "2800.HK": _make_quote("2800.HK", 20.50),
        "3968.HK": _make_quote("3968.HK", 40.00),
        "2823.HK": _make_quote("2823.HK", 14.00),
        "2840.HK": _make_quote("2840.HK", 2000.00),
        "2899.HK": _make_quote("2899.HK", 16.00),
        "3053.HK": _make_quote("3053.HK", 1201.40),
    }

    def build_test_daemon() -> PaperTradingDaemon:
        d = PaperTradingDaemon(db_path=tmp_path / "race.db", runtime_dir=tmp_path / "runtime")
        d.app_cfg["broker_mode"] = "longport"
        d.notifier._reload_config = lambda: {
            "enabled": False,
            "webhook_url": "",
            "user_open_id": "",
            "chat_id": "",
            "lark_cli_bin": "",
        }
        d.provider.is_market_open = lambda mkt, now=None: True
        d.provider.is_intraday_break = lambda now=None: False
        d.provider.fetch_fx_hkdcny = lambda: 0.852
        d.lp_broker.is_configured = lambda: True
        d.lp_broker._trade_ctx = lambda: mock_ctx
        d.lp_broker.fetch_hk_quotes = lambda syms: {s: quotes_map.get(s, _make_quote(s, 25.0)) for s in syms}
        d.lp_broker._provider.is_market_open = lambda mkt, now=None: True
        return d

    monkeypatch.setattr(
        "ah_quant.broker.longport_adapter.compute_hk_proxy_chandelier_stops",
        lambda prov=None, atr_mult=3.0: {s: 1.0 for s in quotes_map},
    )

    daemons = [build_test_daemon() for _ in range(4)]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda dm: dm.sync_live_paper_account(), daemons))

    assert len(results) == 4
    # Exactly ONE daemon instance should have placed the bootstrap orders; the other 3 must submit 0!
    new_order_counts = sorted(r["longport_new_orders"] for r in results)
    assert new_order_counts[:3] == [0, 0, 0]
    assert new_order_counts[3] >= 1
    assert len(mock_ctx.orders) == new_order_counts[3]
    # Every symbol submitted at most once (zero duplicate orders!)
    submitted_syms = [o.symbol for o in mock_ctx.orders]
    assert len(submitted_syms) == len(set(submitted_syms))


# ==================== 2. Week-2+ Rotation, 3053.HK Cash Release & Async SELL Tests ====================
def _build_week2_broker_and_ctx(tmp_path: Path, instant_fill_sells: bool, monkeypatch, hk_stops: Dict[str, float]):
    """
    Construct realistic Week-2 account state:
    - Sleeve budget: ¥200,000 @ fx=0.852 -> HK$234,741.78
    - Held:
      * 3110.HK: 2,000 shares @ HK$29.60 = HK$59,200 (25.2%)
      * 3070.HK: 3,000 shares @ HK$21.00 = HK$63,000 (26.8%)
      * 3053.HK:    90 shares @ HK$1,201.40 = HK$108,126 (46.1%)
      Total invested = HK$230,326.00 (98.1%), free sleeve cash = HK$4,415.78 (1.9%).
    - Shared LongPort paper pool total assets = HK$1,000,000 (so hkd_avail = HK$769,674.00).
    """
    fx = 0.852
    positions = {
        "3110.HK": _MockPos("3110.HK", "GX恒生高股息", 2000, 2000, 29.50),
        "3070.HK": _MockPos("3070.HK", "平安香港高息", 3000, 3000, 20.90),
        "3053.HK": _MockPos("3053.HK", "A南方港元货币", 90, 90, 1201.20),
    }
    ctx = _StatefulMockLongPortCtx(
        positions=positions,
        hkd_avail=769_674.00,
        instant_fill_sells=instant_fill_sells,
    )
    quotes = {
        "3110.HK": _make_quote("3110.HK", 29.60),
        "3070.HK": _make_quote("3070.HK", 21.00),
        "3188.HK": _make_quote("3188.HK", 42.00),   # 200 lot -> HK$8,400/lot
        "2800.HK": _make_quote("2800.HK", 20.50),   # 500 lot -> HK$10,250/lot
        "3053.HK": _make_quote("3053.HK", 1201.40), #   1 lot -> HK$1,201.40/lot
    }

    lp = LongPortPaperBroker(
        budget_cny=200_000.0,
        sleeve_state_path=tmp_path / "sleeve.json",
        chase_state_path=tmp_path / "chase.json",
        sell_fill_wait_seconds=0.05,
    )
    lp._trade_ctx = lambda: ctx
    lp._provider.is_market_open = lambda mkt, now=None: True
    lp.fetch_hk_quotes = lambda syms: {s: quotes[s] for s in syms if s in quotes}
    monkeypatch.setattr(
        "ah_quant.broker.longport_adapter.compute_hk_proxy_chandelier_stops",
        lambda prov=None, atr_mult=3.0: hk_stops,
    )
    monkeypatch.setattr(
        "ah_quant.notify.feishu.get_notifier",
        lambda: type("_DummyNotifier", (), {"notify_orders_submitted": lambda *a, **k: None})(),
    )
    monkeypatch.setattr(
        "ah_quant.broker.longport_adapter.get_notifier",
        lambda: type("_DummyNotifier", (), {"notify_orders_submitted": lambda *a, **k: None})(),
    )
    # Anchor inception sleeve at HK$1,000,000 total account equity
    lp.reconcile_sleeve_equity(
        account_total_hkd=1_000_000.0,
        positions_mv_hkd=230_326.0,
        pending_buy_hkd=0.0,
        has_any_fills_or_positions=True,
        fx_hkdcny=fx,
        trade_date="2026-12-21",
    )
    return lp, ctx, fx


def test_week2_3053_cash_release_when_511010_weight_is_zero(tmp_path: Path, monkeypatch):
    """
    When 511010.SH target weight is 0 (full 4-stock offensive allocation), `sync_target_weights`
    must release exact `3053.HK` cash needed for the 2 new offensive stocks without round-trip buyback.
    """
    lp, ctx, fx = _build_week2_broker_and_ctx(
        tmp_path,
        instant_fill_sells=True,
        monkeypatch=monkeypatch,
        hk_stops={"3110.HK": 27.0, "3070.HK": 19.0, "3188.HK": 39.0, "2800.HK": 18.5, "3053.HK": 0.0},
    )
    # 4 offensive stocks summing to 1.00 (511010.SH omitted / 0.0!)
    target_weights = {
        "600900.SH": 0.25,  # -> 3110.HK (already ~25.2%, within 4% band)
        "512890.SH": 0.26,  # -> 3070.HK (already ~26.8%, within 4% band)
        "510300.SH": 0.25,  # -> 3188.HK (NEW offensive entry!)
        "02800.HK": 0.24,   # -> 2800.HK (NEW offensive entry!)
    }

    recs = lp.sync_target_weights(target_weights, fx_hkdcny=fx, trade_date="2026-12-28")
    sell_recs = [r for r in recs if r.side == "SELL"]
    buy_recs = [r for r in recs if r.side == "BUY"]

    # 1. Must sell exact required shares of 3053.HK (NOT 0, and NEVER simultaneously BUY 3053.HK!)
    assert len(sell_recs) == 1 and sell_recs[0].symbol == LP_CASH_ANCHOR_SYMBOL
    assert 70 <= sell_recs[0].qty <= 90
    assert all(r.symbol != LP_CASH_ANCHOR_SYMBOL for r in buy_recs), "Must never sell and buy 3053.HK in same cycle!"

    # 2. Both new offensive stocks (3188.HK and 2800.HK) are bought cleanly
    bought_syms = {r.symbol for r in buy_recs}
    assert bought_syms == {"3188.HK", "2800.HK"}
    assert lp.last_sync_has_deferred_buys is False


def test_hk_stop_gate_rejection_prevents_3053_sell_then_buy_wash_trade(tmp_path: Path, monkeypatch):
    """
    If new offensive stocks are rejected by `px_hk < st_hk` (HKD Chandelier stop gate),
    `sync_target_weights` must NOT sell 3053.HK and buy 3053.HK back (zero wash trade!).
    """
    lp, ctx, fx = _build_week2_broker_and_ctx(
        tmp_path,
        instant_fill_sells=True,
        monkeypatch=monkeypatch,
        # Set 3188.HK stop (45.0 > 42.0) and 2800.HK stop (22.0 > 20.5) so both new entries are blocked!
        hk_stops={"3110.HK": 27.0, "3070.HK": 19.0, "3188.HK": 45.0, "2800.HK": 22.0, "3053.HK": 0.0},
    )
    target_weights = {
        "600900.SH": 0.25,
        "512890.SH": 0.26,
        "510300.SH": 0.25,  # Blocked by 42.00 < 45.00 HKD stop!
        "02800.HK": 0.24,   # Blocked by 20.50 < 22.00 HKD stop!
    }

    recs = lp.sync_target_weights(target_weights, fx_hkdcny=fx, trade_date="2026-12-28")
    mm_sells = [r for r in recs if r.symbol == LP_CASH_ANCHOR_SYMBOL and r.side == "SELL"]
    mm_buys = [r for r in recs if r.symbol == LP_CASH_ANCHOR_SYMBOL and r.side == "BUY"]
    assert mm_sells == [], f"Bug: falsely liquidated 3053.HK when new entries were stop-gated: {mm_sells}"
    assert mm_buys == []
    assert ctx.positions["3053.HK"].quantity == 90


def test_async_unfilled_sell_defers_buys_and_never_breaches_sleeve_budget(tmp_path: Path, monkeypatch):
    """
    When `submit_order(SELL 3053.HK)` is asynchronous (`status = New`, not yet filled):
    - Cycle 1 must ONLY submit `SELL 3053.HK` and DEFER `BUY 3188.HK / 2800.HK` so the sleeve never
      crosses `budget_hkd` into the shared HK$1,000,000 paper pool (or gets rejected on tight cash).
    - Cycle 2 (once `SELL 3053.HK` fills) must automatically submit `BUY 3188.HK` and `BUY 2800.HK`.
    """
    lp, ctx, fx = _build_week2_broker_and_ctx(
        tmp_path,
        instant_fill_sells=False,  # Asynchronous resting SELL order (`status = "New"`)!
        monkeypatch=monkeypatch,
        hk_stops={"3110.HK": 27.0, "3070.HK": 19.0, "3188.HK": 39.0, "2800.HK": 18.5, "3053.HK": 0.0},
    )
    target_weights = {
        "600900.SH": 0.25,
        "512890.SH": 0.26,
        "510300.SH": 0.25,
        "02800.HK": 0.24,
    }

    # Cycle 1: SELL 3053.HK is submitted asynchronously (unfilled -> 0 HKD released yet!)
    recs_c1 = lp.sync_target_weights(target_weights, fx_hkdcny=fx, trade_date="2026-12-28")
    assert [r.side for r in recs_c1] == ["SELL"]
    assert recs_c1[0].symbol == LP_CASH_ANCHOR_SYMBOL
    assert lp.last_sync_has_deferred_buys is True

    # Verify gross exposure (held positions + open BUY orders) does NOT exceed sleeve budget HK$234,741.78!
    held_mv_hkd = (
        ctx.positions["3110.HK"].quantity * 29.60
        + ctx.positions["3070.HK"].quantity * 21.00
        + ctx.positions["3053.HK"].quantity * 1201.40
    )
    open_buy_hkd = sum(o.quantity * o.price for o in ctx.orders if "Buy" in o.side)
    assert held_mv_hkd + open_buy_hkd <= 234_741.78 + 1.0

    # Exchange matches SELL 3053.HK -> cash is genuinely released!
    ctx.fill_all_open_sells()

    # Cycle 2: Follow-up sync immediately deploys confirmed cash into 3188.HK and 2800.HK!
    recs_c2 = lp.sync_target_weights(target_weights, fx_hkdcny=fx, trade_date="2026-12-28")
    assert {r.symbol for r in recs_c2 if r.side == "BUY"} == {"3188.HK", "2800.HK"}
    assert all(r.side == "BUY" for r in recs_c2)
    assert lp.last_sync_has_deferred_buys is False


# ==================== 3. Stop-Cancel Race, UTC Timezone, Dashboard & Adapter Edge Cases ====================
def test_check_intraday_stops_partial_trim_already_filled_race(tmp_path: Path, monkeypatch):
    """If an existing partial trim SELL already filled during cancel race, stop-loss must NOT oversell `tot_q`."""
    positions = {"3110.HK": _MockPos("3110.HK", "GX恒生高股息", 2000, 1000, 29.50)}
    ctx = _StatefulMockLongPortCtx(positions=positions, hkd_avail=100_000.0, instant_fill_sells=False)
    # Existing non-stop trim SELL of 1000 shares that actually transitions to Filled before cancel completes
    trim_ord = _MockOrder(
        order_id="TRIM-1",
        symbol="3110.HK",
        side="OrderSide.Sell",
        quantity=1000,
        executed_quantity=1000,
        price=28.50,
        executed_price=28.50,
        status="New",
        submitted_at=dt.datetime.now(dt.timezone.utc),
        remark="AHAlpha 3110.HK SELL",
    )
    ctx.orders.append(trim_ord)

    def _race_fill_on_cancel(order_id: str):
        # Simulate race: exchange already filled TRIM-1 right as cancel arrived!
        trim_ord.status = "Filled"

    ctx.cancel_order = _race_fill_on_cancel

    lp = LongPortPaperBroker(
        budget_cny=200_000.0,
        sleeve_state_path=tmp_path / "stop_sleeve.json",
        chase_state_path=tmp_path / "stop_chase.json",
    )
    lp._trade_ctx = lambda: ctx
    lp._provider.is_market_open = lambda mkt, now=None: True
    lp.fetch_hk_quotes = lambda syms: {"3110.HK": _make_quote("3110.HK", 26.00)}
    monkeypatch.setattr(
        "ah_quant.broker.longport_adapter.compute_hk_proxy_chandelier_stops",
        lambda prov=None, atr_mult=3.0: {"3110.HK": 27.50},
    )
    monkeypatch.setattr(
        "ah_quant.broker.longport_adapter.get_notifier",
        lambda: type("_DummyNotifier", (), {"notify_stop_loss": lambda *a, **k: None})(),
    )

    triggered = lp.check_intraday_stops(fx_hkdcny=0.852, trade_date="2026-12-28")
    assert len(triggered) == 1
    # Must sell only the remaining 1000 available shares, NOT 2000!
    assert triggered[0].qty == 1000


def test_order_chase_tracker_preserves_explicit_timezone_offset(tmp_path: Path):
    """`OrderChaseTracker.get_entry` must honor explicit `+08:00` / `Z` offsets instead of slicing `[:19]`."""
    tracker = OrderChaseTracker(state_path=tmp_path / "tz_chase.json")
    expected_epoch = dt.datetime(2026, 12, 28, 1, 30, 5, tzinfo=dt.timezone.utc).timestamp()
    entry = tracker.get_entry(
        order_id="TZ-1",
        symbol="3110.HK",
        side="BUY",
        asset_type="ETF",
        current_price=29.60,
        submitted_at_str="2026-12-28T09:30:05+08:00",
        now_ts=expected_epoch + 65.0,
    )
    assert abs(entry["first_seen_ts"] - expected_epoch) < 1e-3
    assert tracker.should_chase(entry, raw_status="New", now_ts=expected_epoch + 65.0) is True


def test_risk_report_empty_single_day_and_new_proxy_etf_resilience(tmp_path: Path):
    """
    `compute_portfolio_risk_report` must never raise `IndexError` or emit `NaN` on:
    - Empty account / empty `close_df` / 1-row single-day `close_df`
    - Newly listed HKEx proxy ETF with leading NaNs or constant money-market prices (`3053.HK`)
    - Must preserve true HKEx proxy display names (`GX恒生高股息`, `A南方港元货币`) instead of A-share names.
    """
    alloc = [
        {"symbol": "3110.HK", "chart_symbol": "600900.SH", "name": "GX恒生高股息", "category": "DIVIDEND", "weight_pct": 52.0},
        {"symbol": "3053.HK", "chart_symbol": "511010.SH", "name": "A南方港元货币", "category": "BOND", "weight_pct": 46.0},
    ]

    # 1. Empty DataFrame & Single-Row DataFrame -> strict JSON-compliant finite numbers (zero IndexError / NaN!)
    for n_rows in (0, 1, 2):
        dates_short = pd.bdate_range("2026-12-24", periods=n_rows)
        df_short = pd.DataFrame(
            {"600900.SH": [28.0] * n_rows, "511010.SH": [105.0] * n_rows, "510300.SH": [4.0] * n_rows, "02800.HK": [20.0] * n_rows},
            index=dates_short,
        )
        rep_short = compute_portfolio_risk_report(df_short, alloc, 200_000.0, 0.0, 0.0, 4_000.0)
        encoded = json.dumps(rep_short, allow_nan=False)  # Raises ValueError if ANY NaN/Inf exists!
        assert encoded

    # 2. Enriched `close_df` with newly listed proxy ETF (first 50 bars NaN, last 15 bars valid) + flat 3053.HK
    rng = np.random.default_rng(99)
    dates = pd.bdate_range("2026-09-01", periods=65)
    df_proxy = pd.DataFrame(
        {
            "600900.SH": 28.0 * np.cumprod(1.0 + rng.normal(0.0003, 0.012, size=65)),
            "511010.SH": 105.0 * np.cumprod(1.0 + rng.normal(0.0001, 0.002, size=65)),
            "510300.SH": 4.0 * np.cumprod(1.0 + rng.normal(0.0002, 0.013, size=65)),
            "02800.HK": 20.0 * np.cumprod(1.0 + rng.normal(0.0002, 0.014, size=65)),
            "3110.HK": [np.nan] * 50 + list(29.0 * np.cumprod(1.0 + rng.normal(0.0004, 0.009, size=15))),
            "3053.HK": [1201.40] * 65,  # Zero-variance flat money-market series
        },
        index=dates,
    )
    rep_proxy = compute_portfolio_risk_report(df_proxy, alloc, 200_000.0, 0.15, -1.2, 4_000.0)
    json.dumps(rep_proxy, allow_nan=False)
    assert rep_proxy["ex_ante_vol_pct"] > 0.0
    assert rep_proxy["correlation_matrix"]["labels"] == ["3110.HK", "3053.HK"]
    assert rep_proxy["correlation_matrix"]["display_names"] == ["GX恒生高股息", "A南方港元货币"]
    assert rep_proxy["correlation_matrix"]["matrix"][0][0] == 1.0
    assert rep_proxy["correlation_matrix"]["matrix"][1][1] == 1.0

    # 3. Short-history newly listed proxy ETF stop calculation (< 55 bars)
    prov = MarketDataProvider(cache_dir=tmp_path / "proxy_cache")
    short_csv = prov.cache_dir / "proxy_3191_HK_daily.csv"
    d20 = pd.bdate_range("2026-11-20", periods=20)
    pd.DataFrame(
        {"date": d20, "open": 40.0, "close": 41.0, "high": 41.5, "low": 39.8, "volume": 50000.0}
    ).to_csv(short_csv, index=False)
    # Seed normal caches for other proxies or test load_proxy_daily_history directly
    loaded_short = prov.load_proxy_daily_history("hk03191", "3191.HK", start_date="2026-01-01", refresh=False)
    assert len(loaded_short) == 20
    stops = compute_hk_proxy_chandelier_stops(provider=prov)
    assert stops.get("3191.HK", 0.0) > 0.0


def test_dashboard_endpoints_xss_guards_and_futu_adapter_fixes(tmp_path: Path, monkeypatch):
    """Verify FastAPI kline proxy normalization, HTML XSS escaping, and Futu adapter HK code/FX/zero-qty fixes."""
    # 1. Static HTML XSS escaping & status chip verification
    html_path = Path(__file__).resolve().parent.parent / "ah_quant" / "dashboard" / "static" / "index.html"
    html_src = html_path.read_text(encoding="utf-8")
    assert "function escHtml(" in html_src
    assert "stU === 'EXPIRED'" in html_src
    assert "stU === 'PARTIALWITHDRAWAL'" in html_src

    # 2. Futu code formatting & short-code zero-padding
    assert FutuPaperBroker._to_futu_code("510300.SH") == "SH.510300"
    assert FutuPaperBroker._to_futu_code("700.HK") == "HK.00700"
    assert FutuPaperBroker._to_futu_code("3110.HK") == "HK.03110"

    # 3. FastAPI `/api/kline/03110.HK` & `/api/kline/3110.HK` both resolve cleanly without 404
    from ah_quant.dashboard.app import api_kline, serve_index
    assert Path(serve_index().path).exists()
    for sym_q in ("3110.HK", "03110.HK"):
        rk = api_kline(sym_q, bars=60)
        assert rk.status_code == 200
        body = json.loads(rk.body.decode("utf-8"))
        assert body["meta"]["symbol"] == "3110.HK"
        assert len(body["candles"]) > 0
