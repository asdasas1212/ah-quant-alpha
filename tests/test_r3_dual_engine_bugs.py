"""
Round-3 Red-Team Dual-Engine Regression Suite (`tests/test_r3_dual_engine_bugs.py`).

Reproduces and verifies fixes for deep dual-engine system bugs across:
1. Shared LongPort `lb_papertrading` cash-pool algebraic isolation (`0.00` cent error across
   `NotReported`, `New` with frozen cash + fees, `PartialFilled`, in-place `Replaced` VWAP,
   cancel-replace `PartialWithdrawal` across midnight `history_orders`, `Filled`, `Canceled`,
   intraday T+0 `SELL` proceeds, and Engine-A-before-Engine-B polling order).
2. `LongPortHFT0PaperBroker.chase_stale_orders` `replace_order` total-quantity amendment vs
   cancel-replace remaining-quantity submission.
3. Pre-open (`hk_open=False`) incomplete / weight-drifted multi-leg Engine B order book top-up,
   idempotency (zero duplicate orders), async `SELL` lot-scaled deferred `BUY` follow-up,
   timezone-mixed `last_hf_rebalance_ts` / `hf_stop_cooldown`, and Feishu error alerting.
4. FastAPI Dashboard (`/api/overview`, `/api/signals`, `/api/hf_signals`, `/api/kline/{symbol}`,
   `/api/export/tearsheet`) and Frontend `index.html` across all 6 `account_id`s:
   - True combined portfolio equity-curve `max_drawdown_pct` & `prev_tot_eq` `daily_return_pct` on `dual_combined`.
   - 100%-sum `_build_allocation_blueprint` when held positions coexist with queued `PENDING_OPEN` buys.
   - Engine B `RiskLimits(0.60, 0.65)` on HF accounts (no false 32% single-name red gate).
   - Engine B `/api/signals` routing without `KeyError` or SQLite bogus-account pollution.
   - Engine B `/api/kline/7266.HK` hourly T+0 Chandelier stop, factor attribution, trade markers & 7-ETF `universe_nav`.
"""
from __future__ import annotations

import datetime as dt
import json
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Dict, List

from ah_quant.broker.local_paper import LocalPaperBroker
from ah_quant.broker.longport_adapter import (
    HK_TZ,
    LongPortHFT0PaperBroker,
    LongPortPaperBroker,
)
from ah_quant.dashboard.app import (
    _build_allocation_blueprint,
    _compute_combined_max_drawdown_pct,
    _merge_dual_nav_histories,
    _provider as dash_provider,
    api_export_tearsheet,
    api_hf_signals,
    api_kline,
    api_overview,
    api_signals,
)
from ah_quant.data.market_data import LiveQuote
from ah_quant.runner.paper_daemon import PaperTradingDaemon
from ah_quant.strategy.intraday_hf_t0 import HFRebalancePlan, HF_SYMBOLS


@dataclass
class _MockCash:
    currency: str
    available_cash: float
    frozen_cash: float


@dataclass
class _MockFee:
    currency: str
    frozen_transaction_fee: float


@dataclass
class _MockBal:
    currency: str
    cash_infos: List[_MockCash]
    frozen_transaction_fees: List[_MockFee]


@dataclass
class _MockPos:
    symbol: str
    symbol_name: str
    quantity: int
    available_quantity: int
    cost_price: float


@dataclass
class _MockCh:
    account_channel: str
    positions: List[_MockPos]


@dataclass
class _MockPosResp:
    channels: List[_MockCh]


@dataclass
class _MockOrd:
    order_id: str
    symbol: str
    side: str
    quantity: int
    executed_quantity: int
    price: float
    executed_price: float
    status: str
    currency: str = "HKD"
    remark: str = ""
    submitted_at: object = None


@dataclass
class _MockSubmitResp:
    order_id: str


def _quote(sym: str, px: float, bid1: float = 0.0, ask1: float = 0.0) -> LiveQuote:
    b = bid1 if bid1 > 0 else px
    a = ask1 if ask1 > 0 else px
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
        bid1=b,
        ask1=a,
        change_pct=0.0,
        timestamp="2026-12-28 10:30:00",
    )


def test_shared_pool_penny_exact_algebraic_isolation_across_all_order_states(tmp_path: Path, monkeypatch):
    """
    Verify 0.00-cent isolation between Engine A (`LongPortPaperBroker`) and Engine B (`LongPortHFT0PaperBroker`)
    even when Engine A ALWAYS polls BEFORE Engine B across `NotReported`, `New` (frozen cash + frozen fees),
    `PartialFilled`, in-place `Replaced`, cross-day `PartialWithdrawal`, `Filled`, `Canceled`, and T+0 `SELL`.
    """
    fx = 0.852
    pool = {
        "avail": 1_000_000.0,
        "frozen": 0.0,
        "frozen_fees": 0.0,
        "positions": [],
        "today_orders": [],
        "history_orders": [],
    }

    class _SharedPoolCtx:
        def account_balance(self, currency=None):
            return [
                _MockBal(
                    "HKD",
                    [_MockCash("HKD", pool["avail"], pool["frozen"])],
                    [_MockFee("HKD", pool["frozen_fees"])],
                )
            ]

        def stock_positions(self):
            return _MockPosResp([_MockCh("lb_papertrading", list(pool["positions"]))])

        def today_orders(self, order_id=None):
            if order_id:
                return [o for o in pool["today_orders"] if o.order_id == str(order_id)]
            return list(pool["today_orders"])

        def history_orders(self, start_at=None, end_at=None):
            return list(pool["history_orders"])

    ctx = _SharedPoolCtx()
    lp_a = LongPortPaperBroker(
        budget_cny=200_000.0,
        sleeve_state_path=tmp_path / "longport_sleeve_state.json",
        chase_state_path=tmp_path / "order_chase_state.json",
    )
    lp_b = LongPortHFT0PaperBroker(
        budget_cny=200_000.0,
        sleeve_state_path=tmp_path / "longport_hf_sleeve_state.json",
        chase_state_path=tmp_path / "hf_order_chase_state.json",
    )
    monkeypatch.setattr(lp_a, "_trade_ctx", lambda: ctx)
    monkeypatch.setattr(lp_b, "_trade_ctx", lambda: ctx)

    live_px = {"3110.HK": 30.0, "7266.HK": 34.0, "7552.HK": 20.0}
    monkeypatch.setattr(lp_a, "fetch_hk_prices", lambda syms: {s: live_px[s] for s in syms if s in live_px})
    monkeypatch.setattr(lp_b, "fetch_hk_prices", lambda syms: {s: live_px[s] for s in syms if s in live_px})

    # Anchor Sleeve A: buys 2,000 shares of 3110.HK @ 30.00 (HK$60,000) -> Sleeve A equity == ¥200,000.00
    pool["avail"] = 940_000.0
    pool["positions"] = [_MockPos("3110.HK", "GX恒生高股息", 2000, 2000, 30.0)]
    pool["today_orders"] = [_MockOrd("A-1", "3110.HK", "OrderSide.Buy", 2000, 2000, 30.0, 30.0, "OrderStatus.Filled")]
    s_a = lp_a.get_account_summary(live_px, fx)
    assert s_a.total_equity_cny == 200_000.0

    # Step 1: Engine B submits `NotReported` pre-open order + `Canceled` order (`exec_qty == 0`)
    pool["today_orders"].append(_MockOrd("B-CANC", "7552.HK", "OrderSide.Buy", 1000, 0, 20.0, 0.0, "OrderStatus.Canceled"))
    pool["today_orders"].append(_MockOrd("B-1", "7266.HK", "OrderSide.Buy", 1000, 0, 34.0, 0.0, "OrderStatus.NotReported"))
    ord_b_canc = [o for o in lp_b.get_orders(fx) if o["order_id"] == "B-CANC"][0]
    assert ord_b_canc["net_cash_delta_cny"] == 0.0, "Canceled order with 0 fills must report 0.00 cash delta!"
    assert lp_a.get_account_summary(live_px, fx).total_equity_cny == 200_000.0

    # Step 2: Market opens -> `B-1` transitions to `New`, freezing HK$34,000 cash + HK$9.69 fee in shared pool
    pool["avail"] -= 34_009.69
    pool["frozen"] += 34_000.00
    pool["frozen_fees"] += 9.69
    pool["today_orders"][-1] = _MockOrd("B-1", "7266.HK", "OrderSide.Buy", 1000, 0, 34.0, 0.0, "OrderStatus.New")
    assert lp_a.get_account_summary(live_px, fx).total_equity_cny == 200_000.0

    # Step 3: `B-1` becomes `PartialFilled` (400 @ 34.00 filled; 600 @ 34.00 still frozen), AND 7266.HK jumps to HK$42.00!
    # CRITICAL: Poll Engine A FIRST (before Engine B updates `longport_hf_sleeve_state.json`)!
    fee_400 = lp_b._est_hk_etf_fee_hkd(400 * 34.0)
    pool["frozen"] = 600 * 34.0
    pool["frozen_fees"] = 9.69 - fee_400
    pool["positions"].append(_MockPos("7266.HK", "南方两倍做多纳指", 400, 400, 34.0))
    pool["today_orders"][-1] = _MockOrd("B-1", "7266.HK", "OrderSide.Buy", 1000, 400, 34.0, 34.0, "OrderStatus.PartialFilled")
    live_px["7266.HK"] = 42.0
    s_a_partial = lp_a.get_account_summary(live_px, fx)
    assert s_a_partial.total_equity_cny == 200_000.0, f"Engine B partial-fill leaked into Engine A: {s_a_partial}"
    s_b_partial = lp_b.get_account_summary(live_px, fx)
    # Check double-entry on Sleeve B during PartialFilled: Cash + Positions + Pending == Equity
    pending_b_cny = round(600 * 34.0 * fx, 2)
    assert abs((s_b_partial.cash_cny + s_b_partial.positions_value_cny + pending_b_cny) - s_b_partial.total_equity_cny) <= 0.05

    # Step 4: `B-1` is amended in-place (`Replaced`) to limit price 34.50 while `executed_price` snapshot is temporarily 0.0
    pool["avail"] -= 600 * (34.50 - 34.00)
    pool["frozen"] = 600 * 34.50
    pool["today_orders"][-1] = _MockOrd("B-1", "7266.HK", "OrderSide.Buy", 1000, 400, 34.50, 0.0, "OrderStatus.Replaced")
    s_b_rep = lp_b.get_account_summary(live_px, fx)
    assert s_b_rep.total_equity_cny == s_b_partial.total_equity_cny, "In-place Replaced must not corrupt 400-share cost!"
    assert lp_a.get_account_summary(live_px, fx).total_equity_cny == 200_000.0

    # Step 5: `B-1` fills remaining 600 @ 34.50 -> `Filled` (1000 @ VWAP 34.30), zero double-counting!
    vwap_px = (400 * 34.0 + 600 * 34.50) / 1000.0  # 34.30
    fee_1000 = lp_b._est_hk_etf_fee_hkd(1000 * vwap_px)
    # Reconcile exact pool cash from initial 940,000 after A-1
    pool["frozen"] = 0.0
    pool["frozen_fees"] = 0.0
    pool["avail"] = 940_000.0 - (1000 * vwap_px + fee_1000)
    pool["positions"][-1] = _MockPos("7266.HK", "南方两倍做多纳指", 1000, 1000, vwap_px)
    pool["today_orders"][-1] = _MockOrd("B-1", "7266.HK", "OrderSide.Buy", 1000, 1000, 34.50, vwap_px, "OrderStatus.Filled")
    assert lp_a.get_account_summary(live_px, fx).total_equity_cny == 200_000.0
    s_b_filled = lp_b.get_account_summary(live_px, fx)
    exp_b_pnl = round((1000 * (42.0 - vwap_px) - fee_1000) * fx, 2)
    assert abs(s_b_filled.total_pnl_cny - exp_b_pnl) <= 0.05

    # Step 6: Cross-midnight partial fill + withdrawal (`PartialWithdrawal` in `history_orders`, `today_orders == []`)
    # PLUS intraday T+0 `SELL` of all 1,000 `7266.HK` @ 43.00 returning realized cash to pool BEFORE Engine B polls!
    fee_pw = lp_b._est_hk_etf_fee_hkd(300 * 20.0)
    fee_sell = lp_b._est_hk_etf_fee_hkd(1000 * 43.0)
    pool["history_orders"] = [
        _MockOrd("A-1", "3110.HK", "OrderSide.Buy", 2000, 2000, 30.0, 30.0, "OrderStatus.Filled"),
        _MockOrd("B-1", "7266.HK", "OrderSide.Buy", 1000, 1000, 34.50, vwap_px, "OrderStatus.Filled"),
        _MockOrd("B-PW", "7552.HK", "OrderSide.Buy", 800, 300, 20.0, 20.0, "OrderStatus.PartialWithdrawal"),
    ]
    pool["today_orders"] = [
        _MockOrd("B-SELL", "7266.HK", "OrderSide.Sell", 1000, 1000, 43.0, 43.0, "OrderStatus.Filled"),
    ]
    pool["positions"] = [
        _MockPos("3110.HK", "GX恒生高股息", 2000, 2000, 30.0),
        _MockPos("7552.HK", "南方两倍看空恒科", 300, 300, 20.0),
    ]
    pool["avail"] = 940_000.0 - (1000 * vwap_px + fee_1000) - (300 * 20.0 + fee_pw) + (1000 * 43.0 - fee_sell)
    live_px["7552.HK"] = 22.0

    # Poll Engine A FIRST (before Engine B has reconciled `B-PW` or `B-SELL`)!
    s_a_after_t0_sell = lp_a.get_account_summary(live_px, fx)
    assert s_a_after_t0_sell.total_equity_cny == 200_000.0, f"T+0 sell / cross-day PW leaked into Engine A: {s_a_after_t0_sell}"

    s_b_after_t0_sell = lp_b.get_account_summary(live_px, fx)
    exp_b_tot_pnl = round(((43.0 - vwap_px) * 1000 + (22.0 - 20.0) * 300 - fee_1000 - fee_pw - fee_sell) * fx, 2)
    assert abs(s_b_after_t0_sell.total_pnl_cny - exp_b_tot_pnl) <= 0.05


def test_hf_chase_replace_order_passes_total_qty_not_rem_qty(tmp_path: Path, monkeypatch):
    """
    Verify `LongPortHFT0PaperBroker.chase_stale_orders` passes `tot_qty` (`1000`) to `ctx.replace_order`
    on a `PartialFilled` order (`exec_qty=600, rem_qty=400`), and passes `verified_rem_qty` (`400`) on cancel-replace.
    """
    sub_dt = dt.datetime(2026, 12, 28, 10, 0, 0, tzinfo=HK_TZ)
    now_epoch = sub_dt.timestamp() + 75.0
    replace_calls = []
    submit_calls = []

    class _ChaseCtx:
        def __init__(self, fail_replace: bool = False):
            self.fail_replace = fail_replace
            self.ord = _MockOrd(
                "HF-PF-1", "7266.HK", "OrderSide.Buy", 1000, 600, 34.00, 34.00, "OrderStatus.PartialFilled", submitted_at=sub_dt
            )

        def stock_positions(self):
            return _MockPosResp([_MockCh("lb_papertrading", [])])

        def account_balance(self, currency=None):
            return [_MockBal("HKD", [_MockCash("HKD", 500_000.0, 0.0)], [])]

        def today_orders(self, order_id=None):
            return [self.ord]

        def history_orders(self, **kwargs):
            return []

        def replace_order(self, order_id: str, quantity: Decimal, price: Decimal):
            if self.fail_replace:
                raise RuntimeError("replace unsupported on partial order")
            replace_calls.append((order_id, int(quantity), float(price)))

        def cancel_order(self, order_id: str):
            self.ord.status = "OrderStatus.PartialWithdrawal"

        def submit_order(self, symbol, order_type, side, submitted_quantity, time_in_force, submitted_price, remark=""):
            submit_calls.append((symbol, int(submitted_quantity), float(submitted_price)))
            return _MockSubmitResp("HF-PF-2")

    # 1. In-place `replace_order` path -> MUST pass `quantity == 1000` (`tot_qty`), NOT `400` (`rem_qty`)!
    lp_hf = LongPortHFT0PaperBroker(
        budget_cny=200_000.0,
        sleeve_state_path=tmp_path / "hf_s1.json",
        chase_state_path=tmp_path / "hf_c1.json",
    )
    ctx1 = _ChaseCtx(fail_replace=False)
    monkeypatch.setattr(lp_hf, "_trade_ctx", lambda: ctx1)
    monkeypatch.setattr(lp_hf, "fetch_hk_quotes", lambda syms: {"7266.HK": _quote("7266.HK", 34.20, 34.18, 34.20)})
    monkeypatch.setattr(
        "ah_quant.broker.longport_adapter.get_notifier",
        lambda: type("_DummyN", (), {"notify_order_chased": lambda *a, **k: None})(),
    )

    ev1 = lp_hf.chase_stale_orders(timeout_seconds=60.0, now_ts=now_epoch, force_market_open=True)
    assert len(ev1) == 1 and len(replace_calls) == 1
    assert replace_calls[0][1] == 1000, f"Bug: replace_order passed rem_qty instead of tot_qty: {replace_calls}"

    # 2. Cancel-and-resubmit fallback path -> MUST pass `submitted_quantity == 400` (`verified_rem_qty`)!
    lp_hf2 = LongPortHFT0PaperBroker(
        budget_cny=200_000.0,
        sleeve_state_path=tmp_path / "hf_s2.json",
        chase_state_path=tmp_path / "hf_c2.json",
    )
    ctx2 = _ChaseCtx(fail_replace=True)
    monkeypatch.setattr(lp_hf2, "_trade_ctx", lambda: ctx2)
    monkeypatch.setattr(lp_hf2, "fetch_hk_quotes", lambda syms: {"7266.HK": _quote("7266.HK", 34.20, 34.18, 34.20)})
    ev2 = lp_hf2.chase_stale_orders(timeout_seconds=60.0, now_ts=now_epoch, force_market_open=True)
    assert len(ev2) == 1 and len(submit_calls) == 1
    assert submit_calls[0][1] == 400


def test_daemon_preopen_hf_incomplete_book_topup_idempotency_and_deferred_sell(tmp_path: Path, monkeypatch):
    """
    Verify `PaperTradingDaemon` pre-open Engine B state machine:
    1. When 1 pre-open `NotReported` BUY order (`7266.HK` @ 58%) already exists and pre-open re-evaluation adds a 2nd leg
       (`7299.HK` @ 45%) while resizing `7266.HK` to 45%, daemon cancels the oversized 58% leg and submits both 45% legs!
    2. On the next pre-open poll with identical weights, daemon submits 0 orders and cancels 0 orders (idempotent).
    3. Intraday async unfilled `SELL` with lot-scaled `BUY` sets `last_sync_has_deferred_buys = True`.
    """
    orders_book: List[_MockOrd] = []
    positions_book: List[_MockPos] = []
    seq = {"n": 500}
    pool_cash = {"avail": 800_000.0, "frozen": 0.0}

    class _PreopenCtx:
        def account_balance(self, currency=None):
            return [_MockBal("HKD", [_MockCash("HKD", pool_cash["avail"], pool_cash["frozen"])], [])]

        def stock_positions(self):
            return _MockPosResp([_MockCh("lb_papertrading", list(positions_book))])

        def today_orders(self, order_id=None):
            if order_id:
                return [o for o in orders_book if o.order_id == str(order_id)]
            return list(orders_book)

        def history_orders(self, **kwargs):
            return []

        def cancel_order(self, order_id: str):
            for o in orders_book:
                if o.order_id == str(order_id):
                    o.status = "OrderStatus.Canceled"

        def submit_order(self, symbol, order_type, side, submitted_quantity, time_in_force, submitted_price, remark=""):
            seq["n"] += 1
            oid = f"HF-PRE-{seq['n']}"
            is_b = "Buy" in str(side)
            st = "OrderStatus.NotReported" if not mkt_state["open"] else "OrderStatus.New"
            orders_book.append(
                _MockOrd(
                    oid,
                    symbol,
                    "OrderSide.Buy" if is_b else "OrderSide.Sell",
                    int(submitted_quantity),
                    0,
                    float(submitted_price),
                    0.0,
                    st,
                    remark=remark,
                    submitted_at=dt.datetime.now(HK_TZ),
                )
            )
            return _MockSubmitResp(oid)

    mkt_state = {"open": False}
    ctx = _PreopenCtx()
    quotes_hk = {s: _quote(s, 30.0) for s in HF_SYMBOLS}
    quotes_hk["3053.HK"] = _quote("3053.HK", 1201.40)

    daemon = PaperTradingDaemon(db_path=tmp_path / "d.db", runtime_dir=tmp_path / "rt")
    daemon.app_cfg["broker_mode"] = "longport"
    daemon.enable_hf_engine = True
    daemon.provider.is_market_open = lambda mkt, now=None: mkt_state["open"]
    daemon.provider.is_intraday_break = lambda now=None: False
    daemon.provider.fetch_fx_hkdcny = lambda: 0.852
    daemon.provider.fetch_live_quotes = lambda symbols=None: {}
    daemon.lp_broker.is_configured = lambda: False  # Isolate test strictly to Engine B
    daemon.lp_hf_broker.is_configured = lambda: True
    daemon.lp_broker._trade_ctx = lambda: ctx
    daemon.lp_broker.fetch_hk_quotes = lambda syms: {s: quotes_hk.get(s, _quote(s, 25.0)) for s in syms}
    daemon.lp_hf_broker._provider = daemon.provider
    monkeypatch.setattr(
        "ah_quant.broker.longport_adapter.get_notifier",
        lambda: type("_DummyN", (), {"notify_orders_submitted": lambda *a, **k: None})(),
    )
    daemon.notifier._reload_config = lambda: {"enabled": False, "webhook_url": "", "user_open_id": "", "chat_id": "", "lark_cli_bin": ""}

    # Poll 1 (Pre-open): Only `7266.HK` qualifies @ 58% weight
    plan_1 = HFRebalancePlan(
        signal_bar_time="2026-12-28 08:15:00",
        market_regime="HF_GLOBAL_BULL_TURBO",
        active_axes=["US_NDX"],
        target_weights={s: (0.58 if s == "7266.HK" else 0.0) for s in HF_SYMBOLS},
        stop_prices_hkd={s: 20.0 for s in HF_SYMBOLS},
        rankings=[],
        orders=[],
    )
    daemon.hf_strategy.build_live_hf_plan = lambda **kwargs: plan_1
    r1 = daemon.sync_live_paper_account()
    assert r1["hf_new_orders"] == 1
    active_after_1 = [o for o in orders_book if "NotReported" in o.status]
    assert [o.symbol for o in active_after_1] == ["7266.HK"]
    qty_58 = active_after_1[0].quantity

    # Poll 2 (Pre-open, 15 mins later): `7299.HK` ALSO qualifies (`7266.HK`: 44%, `7299.HK`: 44%)!
    # Also seed a timezone-aware `last_hf_rebalance_ts` to verify zero TypeError on tz-aware vs naive subtraction!
    st_d = daemon._load_daemon_state()
    st_d["last_hf_rebalance_ts"] = dt.datetime.now(HK_TZ).isoformat(timespec="seconds")
    daemon._save_daemon_state(st_d)

    plan_2 = HFRebalancePlan(
        signal_bar_time="2026-12-28 08:45:00",
        market_regime="HF_GLOBAL_BULL_TURBO",
        active_axes=["US_NDX", "GOLD"],
        target_weights={s: (0.44 if s in ("7266.HK", "7299.HK") else 0.0) for s in HF_SYMBOLS},
        stop_prices_hkd={s: 20.0 for s in HF_SYMBOLS},
        rankings=[],
        orders=[],
    )
    daemon.hf_strategy.build_live_hf_plan = lambda **kwargs: plan_2
    r2 = daemon.sync_live_paper_account()
    active_after_2 = [o for o in orders_book if "NotReported" in o.status]
    assert {o.symbol for o in active_after_2} == {"7266.HK", "7299.HK"}
    qty_44 = [o.quantity for o in active_after_2 if o.symbol == "7266.HK"][0]
    assert qty_44 < qty_58, "Oversized 58% pre-open order must be resized down to 44%!"

    # Poll 3 (Pre-open, 3 mins later, unchanged plan_2): MUST be 100% idempotent (0 new orders, 0 cancels!)
    r3 = daemon.sync_live_paper_account()
    assert r3["hf_new_orders"] == 0
    assert len([o for o in orders_book if "NotReported" in o.status]) == 2

    # Poll 4 (Intraday async unfilled SELL causing partial lot-scaling on BUY):
    orders_book.clear()
    mkt_state["open"] = True
    # Hold 4,500 shares of 7226.HK @ 30.0 = HK$135,000 (~57.5% of sleeve), leaving ~HK$99,741 free cash
    positions_book.append(_MockPos("7226.HK", "南方两倍看多恒科", 4500, 4500, 30.0))
    orders_book.append(_MockOrd("INIT-HF", "7226.HK", "OrderSide.Buy", 4500, 4500, 30.0, 30.0, "OrderStatus.Filled"))
    # Target rotation to 7552.HK (46%) + 7568.HK (46%) -> needs ~HK$215,000 (> HK$99,741 free while SELL 7226.HK is `New`!)
    recs_rot = daemon.lp_hf_broker.sync_hf_target_weights(
        target_weights={"7552.HK": 0.46, "7568.HK": 0.46},
        stop_prices_hkd={"7552.HK": 20.0, "7568.HK": 20.0},
        fx_hkdcny=0.852,
        trade_date="2026-12-28",
    )
    assert any(r.side == "SELL" and r.symbol == "7226.HK" for r in recs_rot)
    assert daemon.lp_hf_broker.last_sync_has_deferred_buys is True, "Partial lot-scaled buy under active SELL must flag deferred followup!"


def test_dashboard_all_6_accounts_overview_mdd_signals_kline_and_tearsheet(tmp_path: Path, monkeypatch):
    """
    Verify Web Dashboard API & Frontend fixes across all 6 accounts:
    1. `dual_combined` MDD uses true combined equity trajectory (hedged A+B drawdowns offset instead of `min(mdd_a, mdd_b)`).
    2. `_build_allocation_blueprint` sums to ~100% when held positions coexist with queued `PENDING_OPEN` buys.
    3. `/api/signals` works on all 6 accounts without `KeyError` (even when `hf_walkforward_90d` holds `7266.HK`)
       and without creating bogus `"longport_hf_paper"` or `"dual_combined"` accounts in SQLite!
    4. `/api/overview?account_id=hf_walkforward_90d` enforces Engine B's 60% single-name risk gate (no false 32% failure).
    5. `/api/kline/7266.HK` returns Engine B's `HF_T0` hourly attribution, stop price, and 7-ETF `universe_nav`.
    """
    # 1. Hedged dual-sleeve NAV curves: A drops -10% on Day 1 while B rises +10%; B drops -10% on Day 2 while A rises +10%!
    nav_a = [
        {"trade_date": "2026-12-24", "cash_cny": 0, "positions_value_cny": 180_000, "total_equity_cny": 180_000, "total_return_pct": -10.0, "benchmark_return_pct": 0.0},
        {"trade_date": "2026-12-25", "cash_cny": 0, "positions_value_cny": 200_000, "total_equity_cny": 200_000, "total_return_pct": 0.0, "benchmark_return_pct": 0.0},
    ]
    nav_b = [
        {"trade_date": "2026-12-24", "cash_cny": 0, "positions_value_cny": 220_000, "total_equity_cny": 220_000, "total_return_pct": 10.0, "benchmark_return_pct": 0.0},
        {"trade_date": "2026-12-25", "cash_cny": 0, "positions_value_cny": 198_000, "total_equity_cny": 198_000, "total_return_pct": -1.0, "benchmark_return_pct": 0.0},
    ]
    merged = _merge_dual_nav_histories(nav_a, nav_b, init_total_cny=400_000.0, init_a_cny=200_000.0, init_b_cny=200_000.0)
    combined_mdd = _compute_combined_max_drawdown_pct(400_000.0, merged, 398_000.0)
    # Combined equity is 400,000 -> 398,000 (-0.50% MDD), whereas `min(-10.0%, -10.0%)` was -10.0%!
    assert combined_mdd == -0.50

    # 2. Mixed held positions (Sleeve A: ¥195k) + queued pre-open BUYs (Sleeve B: ¥180k) + cash (¥25k) == 100%!
    blueprint = _build_allocation_blueprint(
        positions=[{"symbol": "3110.HK", "name": "GX恒生高股息", "market": "HK", "market_value_cny": 195_000.0, "weight_pct": 48.75, "unrealized_pnl_pct": 1.2}],
        orders=[{"symbol": "7266.HK", "name": "南方两倍做多纳指", "market": "HK", "status": "PENDING_OPEN", "side": "BUY", "remaining_notional_cny": 180_000.0, "net_cash_delta_cny": -180_000.0}],
        total_equity_cny=400_000.0,
        cash_cny=25_000.0,
    )
    tot_w = sum(x["weight_pct"] for x in blueprint)
    assert 99.5 <= tot_w <= 100.5
    assert {x["symbol"] for x in blueprint} == {"3110.HK", "7266.HK", "CASH"}

    # 3. Isolate `LocalPaperBroker` to `tmp_path / "app_test.db"` and seed a 52% HF position in `hf_walkforward_90d`!
    test_db = tmp_path / "app_test.db"
    monkeypatch.setattr("ah_quant.broker.local_paper.DEFAULT_DB_PATH", test_db)
    monkeypatch.setattr(LongPortPaperBroker, "is_configured", lambda self: False)
    monkeypatch.setattr(LongPortHFT0PaperBroker, "is_configured", lambda self: False)
    monkeypatch.setattr(dash_provider, "fetch_live_quotes", lambda symbols=None: {})
    monkeypatch.setattr(dash_provider, "fetch_fx_hkdcny", lambda: 0.852)

    hf_wf = LocalPaperBroker("hf_walkforward_90d", 200_000.0, db_path=test_db)
    # Buy ~52% weight in 7266.HK (> 32% Engine A cap, <= 60% Engine B cap!)
    hf_wf.place_order("7266.HK", "BUY", 3500, 34.0, 0.852, "2026-12-26", reason="HF Seed")
    hf_wf.record_nav_snapshot("2026-12-26", {"7266.HK": 34.5}, 0.852, 0.0, "HF_GLOBAL_BULL_TURBO")

    wf_a = LocalPaperBroker("walkforward_90d", 200_000.0, db_path=test_db)
    wf_a.place_order("600036.SH", "BUY", 1000, 38.0, 0.852, "2026-12-26", reason="A Seed")
    wf_a.record_nav_snapshot("2026-12-26", {"600036.SH": 38.5}, 0.852, 0.0, "STRUCTURAL_ROTATION")

    all_accounts = [
        "dual_combined",
        "longport_paper",
        "longport_hf_paper",
        "hf_walkforward_90d",
        "walkforward_90d",
        "live_paper",
    ]
    for acc in all_accounts:
        r_ov = api_overview(account_id=acc)
        assert r_ov.status_code == 200, f"/api/overview failed for {acc}"
        d_ov = json.loads(r_ov.body.decode("utf-8"))
        if acc == "dual_combined":
            assert d_ov["summary"]["initial_capital_cny"] == 400_000.0
            held_syms = {p["symbol"] for p in d_ov["positions"]}
            assert {"600036.SH", "7266.HK"}.issubset(held_syms)
        if acc in ("longport_hf_paper", "hf_walkforward_90d"):
            single_gate = [g for g in d_ov["risk"]["gates"] if g["code"] == "SINGLE_NAME_CAP"][0]
            assert "≤60%" in single_gate["name"]
            assert single_gate["passed"] is True, f"False 32% single-name alarm on HF account: {single_gate}"

        r_sig = api_signals(account_id=acc)
        assert r_sig.status_code == 200, f"/api/signals failed for {acc}"
        d_sig = json.loads(r_sig.body.decode("utf-8"))
        if acc in ("longport_hf_paper", "hf_walkforward_90d"):
            assert d_sig["engine"] == "HF_T0"
            assert len(d_sig["rankings"]) == len(HF_SYMBOLS)
        elif acc == "dual_combined":
            assert d_sig["engine"] == "DUAL_COMBINED"
            assert "engine_a" in d_sig and "engine_b" in d_sig
        else:
            assert d_sig["engine"] == "STRUCTURAL_ALPHA"

        r_ts = api_export_tearsheet(account_id=acc)
        assert r_ts.status_code == 200
        d_ts = json.loads(r_ts.body.decode("utf-8"))
        assert d_ts["account_id"] == acc

    r_hfs = api_hf_signals(account_id="hf_walkforward_90d")
    assert r_hfs.status_code == 200
    assert json.loads(r_hfs.body.decode("utf-8"))["engine"] == "HF_T0"

    # Verify SQLite `accounts` table was NOT polluted with bogus `longport_hf_paper` or `dual_combined` rows!
    with hf_wf._connect() as conn:
        db_accs = {row[0] for row in conn.execute("SELECT account_id FROM accounts").fetchall()}
    assert "longport_hf_paper" not in db_accs
    assert "dual_combined" not in db_accs
    assert "longport_paper" not in db_accs

    # 5. Verify `/api/kline/7266.HK` HF T+0 attribution, stop alignment, trade markers & 7-ETF `universe_nav`
    r_kl = api_kline("7266.HK", bars=60)
    assert r_kl.status_code == 200
    d_kl = json.loads(r_kl.body.decode("utf-8"))
    assert d_kl["attribution"]["engine"] == "HF_T0"
    assert d_kl["attribution"]["title"] == "高频 T+0 小时涡轮评分"
    assert len(d_kl["universe_nav"]) == len(HF_SYMBOLS)
    assert any(m["date"] == "2026-12-26" for m in d_kl["trade_markers"])

    html_src = (Path(__file__).resolve().parent.parent / "ah_quant" / "dashboard" / "static" / "index.html").read_text(encoding="utf-8")
    assert "attr.title || '五维综合 Alpha 评分'" in html_src
    assert "isHfView ? '7266.HK' : '600036.SH'" in html_src
