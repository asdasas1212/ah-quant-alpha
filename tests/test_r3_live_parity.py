"""
Round-3 Paper-vs-Live Gap Elimination & HKEx Microstructure Hardening Regression Suite:
1. Dual-Key Live Trading Safety Gate (`broker_env == "live"` + `AH_LIVE_TRADING_ARMED=YES_I_CONFIRM_LIVE`)
   across LongPort, Futu OpenD, and `PreTradeRiskGuardian`, with immutable JSONL audit logging.
2. Unified Margin Account Negative-Cash & Phantom-Cash Trap Hardening:
   - Blocks 6.8% HKD margin overdrafts when `available_cash <= 0` even if `buy_power > 0`.
   - Eliminates missing-HKD `budget_hkd` fallback on USD/CNY-funded margin accounts.
   - Blocks cross-currency margin borrowing (`total_cash < 0`) and upward `BUY` order chasing into margin debt.
3. Live External Cash Flow Calibration (`external_cash_adjustment_hkd` / `record_external_cash_flow`):
   - Neutralizes bank withdrawals, deposits, and external/pending cash dividends so live withdrawals
     never trigger false drawdown circuit breakers (`-2.5%` / `-8%` / `-12%`).
4. Live Book Microstructure Guards in `compute_marketable_limit_price` & `OrderChaseTracker`:
   - Wide Bid-Ask Spread Guard (`> 1.2%` normal / `> 0.6%` during `09:30:00-09:30:15` opening buffer)
     reverts to passive midpoint limit pricing instead of crossing `1.5%~2.0%+` liquidity vacuums.
   - Stale Quote Guard (`quote_age_seconds > 90s`) disables aggressive crossing and halts stale-quote chasing.
5. HKEx POS (`09:00-09:30`) / CAS (`16:00-16:10`) Auction Session Rules & Real `HK$15` Platform Fee Economics:
   - Fixes `16:00:00-16:00:59` CAS classification (`is_market_open("HK") == False`), enforces `09:15-09:30` /
     `16:06-16:10` no-cancel windows, defers unsupported `OrderType.LO` orders during CAS/POS freeze,
     and enforces CAS `+-5%` reference price collars.
   - Models fixed `HK$15.00` HK platform fee + CCASS min `HK$2.00` settlement fee and skips uneconomical
     micro-orders (`< HK$5,000` or `fee/notional > 50 bps`) across `sync_target_weights` & `sync_hf_target_weights`.
"""
from __future__ import annotations

import datetime as dt
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
import pytest

from ah_quant.broker.futu_adapter import FutuPaperBroker
from ah_quant.broker.longport_adapter import (
    HK_TZ,
    LP_CASH_ANCHOR_SYMBOL,
    LongPortHFT0PaperBroker,
    LongPortPaperBroker,
)
from ah_quant.data.market_data import LiveQuote, MarketDataProvider, parse_quote_timestamp
from ah_quant.execution.algo import compute_marketable_limit_price
from ah_quant.risk.guardian import (
    LIVE_TRADING_ARM_ENV_VAR,
    LIVE_TRADING_ARM_TOKEN,
    PreTradeRiskGuardian,
)
from ah_quant.universe import (
    ASSET_BY_SYMBOL,
    compute_execution_fees,
    compute_hk_live_fee_hkd,
    is_economical_hk_order,
)


# ==================== Offline Mock Broker Structures ====================
@dataclass
class _MockCashInfo:
    currency: str
    available_cash: float
    frozen_cash: float = 0.0


@dataclass
class _MockBalance:
    cash_infos: List[_MockCashInfo]
    frozen_transaction_fees: float = 0.0
    buy_power: float = 500_000.0
    total_cash: Optional[float] = None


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


class _MockLiveMarginCtx:
    def __init__(
        self,
        channel: str = "lb_papertrading",
        cash_infos: Optional[List[_MockCashInfo]] = None,
        buy_power: float = 600_000.0,
        total_cash: Optional[float] = None,
        positions: Optional[List[_MockPos]] = None,
        orders: Optional[List[_MockOrder]] = None,
    ):
        self.channel = channel
        self.cash_infos = list(cash_infos) if cash_infos is not None else [_MockCashInfo("HKD", 300_000.0, 0.0)]
        self.buy_power = buy_power
        self.total_cash = total_cash
        self.positions = list(positions or [])
        self.orders = list(orders or [])
        self.canceled_ids: List[str] = []
        self.replaced_calls: List[tuple] = []
        self._seq = 5000

    def stock_positions(self) -> _MockPosResp:
        return _MockPosResp(channels=[_MockChannel(self.channel, list(self.positions))])

    def account_balance(self) -> List[_MockBalance]:
        return [
            _MockBalance(
                cash_infos=list(self.cash_infos),
                buy_power=self.buy_power,
                total_cash=self.total_cash,
            )
        ]

    def today_orders(self, order_id=None, **kwargs) -> List[_MockOrder]:
        if order_id is not None:
            return [o for o in self.orders if str(o.order_id) == str(order_id)]
        return list(self.orders)

    def history_orders(self, **kwargs) -> List[_MockOrder]:
        return []

    def cancel_order(self, order_id: str) -> None:
        self.canceled_ids.append(str(order_id))
        for o in self.orders:
            if str(o.order_id) == str(order_id):
                o.status = "Canceled"

    def replace_order(self, order_id: str, quantity, price) -> None:
        self.replaced_calls.append((str(order_id), int(quantity), float(price)))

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
        self._seq += 1
        oid = f"LP-R3-{self._seq}"
        qty = int(submitted_quantity)
        px = float(submitted_price)
        is_buy = "Buy" in str(side)
        if is_buy:
            for ci in self.cash_infos:
                if ci.currency.upper() == "HKD":
                    ci.available_cash -= qty * px
                    ci.frozen_cash += qty * px
        self.orders.append(
            _MockOrder(
                order_id=oid,
                symbol=symbol,
                side="OrderSide.Buy" if is_buy else "OrderSide.Sell",
                quantity=qty,
                executed_quantity=0,
                price=px,
                executed_price=0.0,
                status="New",
                submitted_at=dt.datetime.now(dt.timezone.utc),
                remark=remark,
            )
        )
        return _MockSubmitResp(order_id=oid)


def _read_audit_events(audit_path: Path) -> List[dict]:
    if not audit_path.exists():
        return []
    return [json.loads(line) for line in audit_path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _quote(
    sym: str,
    px: float,
    bid1: Optional[float] = None,
    ask1: Optional[float] = None,
    ts: str = "2026-12-28 10:15:00",
) -> LiveQuote:
    b = px if bid1 is None else bid1
    a = px if ask1 is None else ask1
    return LiveQuote(
        symbol=sym,
        name=sym,
        market="HK",
        currency="HKD",
        price=px,
        prev_close=px,
        open=px,
        high=max(px, a),
        low=min(px, b),
        volume=1_000_000.0,
        bid1=b,
        ask1=a,
        change_pct=0.0,
        timestamp=ts,
    )


# ==================== 1. Dual-Key Live Safety Gate Tests ====================
def test_dual_key_live_trading_gate_longport_futu_and_guardian(tmp_path: Path, monkeypatch):
    """
    Verify Dual-Key Live Gate across LongPort, Futu, and RiskGuardian:
    - Default `paper` blocks live channel even when `AH_LIVE_TRADING_ARMED` is set.
    - `broker_env='live'` blocks without `AH_LIVE_TRADING_ARMED=YES_I_CONFIRM_LIVE`.
    - `broker_env='live'` + armed env blocks accidental `lb_papertrading` channel mismatch.
    - `broker_env='live'` + armed env + genuine live channel (`lb_hk_margin_live`) succeeds & audits.
    """
    audit_p = tmp_path / "audit.jsonl"
    live_ctx = _MockLiveMarginCtx(channel="lb_hk_margin_live")
    paper_ctx = _MockLiveMarginCtx(channel="lb_papertrading")

    # Case 1: Default paper mode MUST block live channel even if env var IS armed!
    monkeypatch.setenv(LIVE_TRADING_ARM_ENV_VAR, LIVE_TRADING_ARM_TOKEN)
    lp_paper = LongPortPaperBroker(
        budget_cny=200_000.0,
        sleeve_state_path=tmp_path / "s_paper.json",
        chase_state_path=tmp_path / "c_paper.json",
        broker_env="paper",
        audit_log_path=audit_p,
    )
    lp_paper._trade_ctx = lambda: live_ctx
    with pytest.raises(RuntimeError, match="non-paper channel"):
        lp_paper._assert_paper_channel(live_ctx)

    # Case 2: Configured `live`, but env var missing or wrong token -> MUST block!
    monkeypatch.delenv(LIVE_TRADING_ARM_ENV_VAR, raising=False)
    lp_live_unarmed = LongPortPaperBroker(
        budget_cny=200_000.0,
        sleeve_state_path=tmp_path / "s_unarmed.json",
        chase_state_path=tmp_path / "c_unarmed.json",
        broker_env="live",
        audit_log_path=audit_p,
    )
    lp_live_unarmed._trade_ctx = lambda: live_ctx
    with pytest.raises(RuntimeError, match="dual-key"):
        lp_live_unarmed._assert_paper_channel(live_ctx)

    monkeypatch.setenv(LIVE_TRADING_ARM_ENV_VAR, "true")  # Wrong confirmation string must still block!
    with pytest.raises(RuntimeError, match="dual-key"):
        lp_live_unarmed._assert_paper_channel(live_ctx)

    # Case 3: Both keys armed for `live`, but connected token is `lb_papertrading` -> block mismatch!
    monkeypatch.setenv(LIVE_TRADING_ARM_ENV_VAR, LIVE_TRADING_ARM_TOKEN)
    lp_live_mismatch = LongPortPaperBroker(
        budget_cny=200_000.0,
        sleeve_state_path=tmp_path / "s_mismatch.json",
        chase_state_path=tmp_path / "c_mismatch.json",
        broker_env="live",
        audit_log_path=audit_p,
    )
    with pytest.raises(RuntimeError, match="channel mismatch"):
        lp_live_mismatch._assert_paper_channel(paper_ctx)

    # Case 4: Both keys armed AND genuine live channel -> authorized & audited!
    lp_live_ok = LongPortPaperBroker(
        budget_cny=200_000.0,
        sleeve_state_path=tmp_path / "s_live.json",
        chase_state_path=tmp_path / "c_live.json",
        broker_env="live",
        audit_log_path=audit_p,
    )
    ch = lp_live_ok._assert_paper_channel(live_ctx)
    assert ch == "lb_hk_margin_live"
    assert lp_live_ok.is_live_mode is True

    events = _read_audit_events(audit_p)
    blocked_events = [e for e in events if e["event"] == "BROKER_CHANNEL_BLOCKED"]
    auth_events = [e for e in events if e["event"] == "LIVE_CHANNEL_AUTHORIZED"]
    assert len(blocked_events) == 4
    assert len(auth_events) == 1 and auth_events[0]["account_channel"] == "lb_hk_margin_live"

    # Case 5: FutuPaperBroker & PreTradeRiskGuardian respect the exact same Dual-Key Gate
    monkeypatch.delenv(LIVE_TRADING_ARM_ENV_VAR, raising=False)
    ft_live_unarmed = FutuPaperBroker(broker_env="live", audit_log_path=audit_p)
    assert ft_live_unarmed.check_gateway_health()["live_trading_armed"] is False

    guardian = PreTradeRiskGuardian()
    gates_unarmed = guardian.evaluate_gates([], 0.0, 0.0, 50_000.0, 200_000.0, broker_env="live")
    ch_gate_unarmed = next(g for g in gates_unarmed if g.code == "PAPER_CHANNEL_ISOLATION")
    assert ch_gate_unarmed.passed is False

    monkeypatch.setenv(LIVE_TRADING_ARM_ENV_VAR, LIVE_TRADING_ARM_TOKEN)
    gates_armed = guardian.evaluate_gates([], 0.0, 0.0, 50_000.0, 200_000.0, broker_env="live")
    ch_gate_armed = next(g for g in gates_armed if g.code == "PAPER_CHANNEL_ISOLATION")
    assert ch_gate_armed.passed is True and "LIVE DUAL-KEY ARMED" in ch_gate_armed.detail


# ==================== 2. Unified Margin Negative-Cash & Zero-Financing Lock Tests ====================
def test_live_margin_negative_cash_and_missing_hkd_zero_overdraft_lock(tmp_path: Path, monkeypatch):
    """
    Ensure live unified margin accounts NEVER trigger 6.8% HKD margin loans:
    1. Negative HKD `available_cash` (`-18,500 HKD`) with huge `buy_power` (`+600,000 HKD`) -> 0 spendable HKD.
    2. USD-only funded account (`HKD` absent from `cash_infos`) -> 0 spendable HKD (never `budget_hkd`!).
    3. Cross-currency margin debt (`HKD available_cash = +80,000`, `total_cash = -5,000`) -> 0 spendable HKD.
    4. Direct `place_order(BUY)`, `sync_target_weights`, `sync_hf_target_weights`, and upward `chase_stale_orders`
       are all hard-blocked from borrowing a single cent on margin!
    """
    monkeypatch.setenv(LIVE_TRADING_ARM_ENV_VAR, LIVE_TRADING_ARM_TOKEN)
    audit_p = tmp_path / "margin_audit.jsonl"
    monkeypatch.setattr(
        "ah_quant.broker.longport_adapter.compute_hk_proxy_chandelier_stops",
        lambda prov=None, atr_mult=3.0: {"3110.HK": 20.0, "3053.HK": 0.0},
    )
    monkeypatch.setattr(
        "ah_quant.broker.longport_adapter.get_notifier",
        lambda: type("_N", (), {"notify_orders_submitted": lambda *a, **k: None, "notify_order_chased": lambda *a, **k: None})(),
    )

    # 1. Negative HKD cash (-18,500 HKD) despite +600,000 HKD margin buy_power
    neg_ctx = _MockLiveMarginCtx(
        channel="lb_hk_margin_live",
        cash_infos=[_MockCashInfo("HKD", -18_500.0, 0.0)],
        buy_power=600_000.0,
    )
    lp = LongPortPaperBroker(
        budget_cny=200_000.0,
        sleeve_state_path=tmp_path / "neg_sleeve.json",
        chase_state_path=tmp_path / "neg_chase.json",
        broker_env="live",
        audit_log_path=audit_p,
    )
    lp._trade_ctx = lambda: neg_ctx
    lp._provider.is_market_open = lambda mkt, now=None: True
    lp.fetch_hk_quotes = lambda syms: {s: _quote(s, 30.0) for s in syms}

    raw_avail, _, _ = lp._read_hkd_cash_pool(neg_ctx)
    assert raw_avail == -18_500.0  # Preserved for accurate net-debt equity accounting
    assert lp._get_zero_margin_spendable_hkd(neg_ctx) == 0.0

    # Risk gate immediately flags negative HKD margin debt
    gates = PreTradeRiskGuardian().evaluate_gates(
        [], 0.0, 0.0, 10_000.0, 200_000.0, broker_env="live", account_available_cash_hkd=raw_avail
    )
    zm_gate = next(g for g in gates if g.code == "ZERO_MARGIN_CASH")
    assert zm_gate.passed is False and "融资负债" in zm_gate.detail

    # Direct BUY order must be hard-blocked before submit_order!
    with pytest.raises(RuntimeError, match="Zero-margin cash lock blocked BUY"):
        lp.place_order(
            symbol="3110.HK",
            side="BUY",
            qty=500,
            market_price=30.0,
            fx_hkdcny=0.852,
            trade_date="2026-12-28",
            is_market_open=True,
        )
    assert neg_ctx.orders == []

    # `sync_target_weights` must submit 0 BUY orders under negative cash
    recs = lp.sync_target_weights({"600900.SH": 0.30}, fx_hkdcny=0.852, trade_date="2026-12-28")
    assert recs == [] and neg_ctx.orders == []

    # 2. USD-only funded unified margin account (no HKD entry in `cash_infos`, +500k buy_power)
    usd_only_ctx = _MockLiveMarginCtx(
        channel="lb_hk_margin_live",
        cash_infos=[_MockCashInfo("USD", 100_000.0, 0.0)],
        buy_power=500_000.0,
    )
    hkd_avail_usd, _, _ = lp._read_hkd_cash_pool(usd_only_ctx)
    assert hkd_avail_usd == 0.0  # Fixed: never defaults to `self.budget_hkd`!
    assert lp._get_zero_margin_spendable_hkd(usd_only_ctx) == 0.0

    # 3. Cross-currency margin debt (`HKD = +80,000`, but unified `total_cash = -5,000` in base HKD)
    cross_debt_ctx = _MockLiveMarginCtx(
        channel="lb_hk_margin_live",
        cash_infos=[_MockCashInfo("HKD", 80_000.0, 0.0)],
        total_cash=-5_000.0,
    )
    assert lp._get_zero_margin_spendable_hkd(cross_debt_ctx) == 0.0

    # 4. Engine B (`LongPortHFT0PaperBroker`) & upward `chase_stale_orders` blocked when HKD cash <= 0
    hf_lp = LongPortHFT0PaperBroker(
        budget_cny=200_000.0,
        sleeve_state_path=tmp_path / "hf_neg_sleeve.json",
        chase_state_path=tmp_path / "hf_neg_chase.json",
        broker_env="live",
        audit_log_path=audit_p,
    )
    hf_lp._trade_ctx = lambda: neg_ctx
    hf_lp._provider.is_market_open = lambda mkt, now=None: True
    hf_lp.fetch_hk_quotes = lambda syms: {s: _quote(s, 34.0) for s in syms}
    hf_recs = hf_lp.sync_hf_target_weights({"7266.HK": 0.45}, {"7266.HK": 25.0}, 0.852, "2026-12-28")
    assert hf_recs == []

    # Resting BUY order trying to chase upward from 29.50 -> 30.05 with 0 HKD free cash -> blocked!
    sub_dt = dt.datetime(2026, 12, 28, 10, 0, 0, tzinfo=HK_TZ)
    neg_ctx.orders.append(
        _MockOrder(
            order_id="REST-BUY-1",
            symbol="3110.HK",
            side="OrderSide.Buy",
            quantity=1000,
            executed_quantity=0,
            price=29.50,
            executed_price=0.0,
            status="New",
            submitted_at=sub_dt,
        )
    )
    now_chase = (sub_dt + dt.timedelta(seconds=75)).timestamp()
    lp.fetch_hk_quotes = lambda syms: {"3110.HK": _quote("3110.HK", 30.00, 29.98, 30.00, ts="2026-12-28 10:01:10")}
    chased = lp.chase_stale_orders(now_ts=now_chase, force_market_open=True)
    assert chased == [] and neg_ctx.replaced_calls == []

    ev_types = {e["event"] for e in _read_audit_events(audit_p)}
    assert "ZERO_MARGIN_BUY_BLOCKED" in ev_types
    assert "ZERO_MARGIN_CHASE_BLOCKED" in ev_types


# ==================== 3. Deposit / Withdrawal / Dividend Calibration Tests ====================
def test_external_cash_flow_withdrawal_deposit_and_dividend_calibration(tmp_path: Path):
    """
    Verify live deposits, withdrawals, and cash dividends calibrate `reconcile_sleeve_equity`
    so a HK$120,000 bank withdrawal NEVER triggers a false -51% drawdown or -2.5% circuit breaker!
    """
    audit_p = tmp_path / "cashflow_audit.jsonl"
    lp = LongPortPaperBroker(
        budget_cny=200_000.0,
        sleeve_state_path=tmp_path / "cf_sleeve.json",
        chase_state_path=tmp_path / "cf_chase.json",
        audit_log_path=audit_p,
    )
    fx = 0.85

    # Day 1: Active live account starts with HK$500,000 total assets, HK$150,000 in positions -> Equity = ¥200,000
    s1 = lp.reconcile_sleeve_equity(
        account_total_hkd=500_000.0,
        positions_mv_hkd=150_000.0,
        pending_buy_hkd=0.0,
        has_any_fills_or_positions=True,
        fx_hkdcny=fx,
        trade_date="2026-12-24",
    )
    assert abs(s1["total_equity_cny"] - 200_000.0) < 0.05

    # Day 2: User withdraws HK$120,000 to bank (`account_total_hkd` drops 500,000 -> 380,000) while positions gain +HK$2,000!
    lp.record_external_cash_flow(-120_000.0, flow_type="withdrawal", reason="Live bank withdrawal HK$120k", fx_hkdcny=fx)
    s2 = lp.reconcile_sleeve_equity(
        account_total_hkd=382_000.0,
        positions_mv_hkd=152_000.0,
        pending_buy_hkd=0.0,
        has_any_fills_or_positions=True,
        fx_hkdcny=fx,
        trade_date="2026-12-28",
    )
    # True trading profit is +HK$2,000 * 0.85 = +¥1,700 (zero false drawdown!)
    assert s2["external_cash_adjustment_hkd"] == 120_000.0
    assert abs(s2["total_pnl_cny"] - 1_700.0) < 0.5
    assert s2["max_drawdown_pct"] == 0.0
    assert s2["daily_return_pct"] > 0.0
    mult, _ = PreTradeRiskGuardian().risk_budget_multiplier(s2["max_drawdown_pct"], s2["daily_return_pct"])
    assert mult == 1.0  # Circuit breaker NOT falsely triggered!

    # Day 3: User deposits +HK$200,000 into shared broker account (not allocated to sleeve) -> zero phantom profit!
    lp.record_external_cash_flow(+200_000.0, flow_type="deposit", reason="Live bank deposit HK$200k", fx_hkdcny=fx)
    s3 = lp.reconcile_sleeve_equity(
        account_total_hkd=582_000.0,
        positions_mv_hkd=152_000.0,
        pending_buy_hkd=0.0,
        has_any_fills_or_positions=True,
        fx_hkdcny=fx,
        trade_date="2026-12-29",
    )
    assert s3["external_cash_adjustment_hkd"] == -80_000.0
    assert abs(s3["total_pnl_cny"] - 1_700.0) < 0.5

    # Day 4: Ex-dividend receivable bridge (+HK$1,500 ex-date price drop before dividend pay-date)
    lp.record_external_cash_flow(-1_500.0, flow_type="ex_dividend_receivable", reason="3110.HK ex-dividend receivable")
    s4 = lp.reconcile_sleeve_equity(
        account_total_hkd=580_500.0,
        positions_mv_hkd=150_500.0,
        pending_buy_hkd=0.0,
        has_any_fills_or_positions=True,
        fx_hkdcny=fx,
        trade_date="2026-12-30",
    )
    assert abs(s4["total_pnl_cny"] - 1_700.0) < 0.5

    events = _read_audit_events(audit_p)
    assert sum(1 for e in events if e["event"] == "EXTERNAL_CASH_FLOW_CALIBRATED") == 3


# ==================== 4. Wide Spread, 09:30:00-09:30:15 Buffer & Stale Quote Guard Tests ====================
def test_wide_bid_ask_spread_opening_buffer_and_stale_quote_guards(tmp_path: Path):
    """
    Verify `compute_marketable_limit_price` and `OrderChaseTracker` / `chase_stale_orders` protect
    live execution against 1.5%~2.0%+ wide bid-ask spreads, 09:30:00-09:30:15 opening vacuums, and stale quotes.
    """
    # 1. Wide 2.0% spread (bid1=39.60, ask1=40.40, ref_price=40.00):
    #    Even though ask1=40.40 (+1.0%) is below the 1.2% ref slippage cap (40.48), Wide Spread Guard MUST trigger
    #    and rest BUY passively at midpoint 40.00 (< ask1) instead of crossing 40.46!
    wide_buy = compute_marketable_limit_price(
        side="BUY",
        market="HK",
        asset_type="ETF",
        last_price=40.00,
        bid1=39.60,
        ask1=40.40,
        ref_price=40.00,
        is_market_open=True,
    )
    assert wide_buy.wide_spread_guarded is True
    assert wide_buy.clamped_by_guard is True
    assert wide_buy.spread_bps == 200.0
    assert wide_buy.limit_price == 40.00

    wide_sell = compute_marketable_limit_price(
        side="SELL",
        market="HK",
        asset_type="ETF",
        last_price=40.00,
        bid1=39.60,
        ask1=40.40,
        ref_price=40.00,
        is_market_open=True,
    )
    assert wide_sell.wide_spread_guarded is True
    assert wide_sell.limit_price == 40.00

    # 2. Opening 15-second stabilization window (`09:30:00 - 09:30:15`):
    #    0.8% spread (bid1=49.80, ask1=50.20) is < 1.2% normal threshold, but > 0.6% opening threshold -> guarded!
    t_open_5s = dt.datetime(2026, 12, 28, 9, 30, 5, tzinfo=HK_TZ)
    t_open_20s = dt.datetime(2026, 12, 28, 9, 30, 20, tzinfo=HK_TZ)
    assert MarketDataProvider.is_opening_stabilization_window("HK", t_open_5s) is True
    assert MarketDataProvider.is_opening_stabilization_window("HK", t_open_20s) is False

    open_buf_buy = compute_marketable_limit_price(
        side="BUY",
        market="HK",
        asset_type="ETF",
        last_price=50.00,
        bid1=49.80,
        ask1=50.20,
        ref_price=50.00,
        is_market_open=True,
        in_opening_buffer=True,
    )
    assert open_buf_buy.wide_spread_guarded is True
    assert open_buf_buy.limit_price == 50.00  # Passive midpoint instead of crossing 50.28!

    # 3. Stale Quote Guard (`quote_age_seconds = 180s > 90s`):
    #    Must NOT add +15 bps aggressive market crossing onto a stale L1 feed!
    parsed_cn = parse_quote_timestamp("20261228101200")
    parsed_hk = parse_quote_timestamp("2026/12/28 10:12:00")
    assert parsed_cn == parsed_hk == dt.datetime(2026, 12, 28, 10, 12, 0, tzinfo=HK_TZ)

    stale_q = _quote("3110.HK", 30.00, bid1=29.98, ask1=30.02, ts="2026/12/28 10:12:00")
    age_s = stale_q.age_seconds(dt.datetime(2026, 12, 28, 10, 15, 30, tzinfo=HK_TZ))
    assert age_s == 210.0

    stale_buy = compute_marketable_limit_price(
        side="BUY",
        market="HK",
        asset_type="ETF",
        last_price=30.00,
        bid1=29.98,
        ask1=30.02,
        ref_price=30.00,
        is_market_open=True,
        quote_age_seconds=age_s,
    )
    assert stale_buy.stale_quote_guarded is True
    assert stale_buy.limit_price <= 30.00  # Does NOT cross ask1 + 15bps (30.08) on stale quote!

    # Stale quote also blocks `chase_stale_orders` from chasing with frozen L1 data
    audit_p = tmp_path / "stale_audit.jsonl"
    ctx = _MockLiveMarginCtx(
        channel="lb_papertrading",
        orders=[
            _MockOrder(
                order_id="STALE-ORD-1",
                symbol="3110.HK",
                side="OrderSide.Buy",
                quantity=500,
                executed_quantity=0,
                price=29.90,
                executed_price=0.0,
                status="New",
                submitted_at=dt.datetime(2026, 12, 28, 10, 14, 0, tzinfo=HK_TZ),
            )
        ],
    )
    lp = LongPortPaperBroker(
        budget_cny=200_000.0,
        sleeve_state_path=tmp_path / "stale_s.json",
        chase_state_path=tmp_path / "stale_c.json",
        audit_log_path=audit_p,
    )
    lp._trade_ctx = lambda: ctx
    lp.fetch_hk_quotes = lambda syms: {"3110.HK": stale_q}
    now_101530 = dt.datetime(2026, 12, 28, 10, 15, 30, tzinfo=HK_TZ).timestamp()
    assert lp.chase_stale_orders(now_ts=now_101530, force_market_open=True) == []
    assert any(e["event"] == "STALE_QUOTE_CHASE_SKIPPED" for e in _read_audit_events(audit_p))


# ==================== 5. HKEx POS/CAS Auction Rules & HK$15 Platform Fee Tests ====================
def test_hkex_pos_cas_auction_phases_and_no_cancel_protection(tmp_path: Path, monkeypatch):
    """
    Verify HKEx POS (`09:00-09:30`) and CAS (`16:00-16:10`) session rules:
    - `16:00:30` / `16:03:00` / `16:08:00` is CAS (`is_market_open("HK") == False`), never continuous trading.
    - `09:16:00` (`POS_NO_CANCEL`) forbids `cancel_order` on pre-open orders.
    - `09:25:00` (`POS_MATCHING_FREEZE`) & `16:03:00` (`CAS_INPUT`) defer `OrderType.LO` rebalances cleanly.
    - `compute_marketable_limit_price` enforces HKEx CAS `+-5%` reference price collar.
    """
    d = dt.date(2026, 12, 28)  # Monday trading day
    assert MarketDataProvider.get_hkex_session_phase(dt.datetime.combine(d, dt.time(9, 10))) == "POS_INPUT"
    assert MarketDataProvider.get_hkex_session_phase(dt.datetime.combine(d, dt.time(9, 16))) == "POS_NO_CANCEL"
    assert MarketDataProvider.get_hkex_session_phase(dt.datetime.combine(d, dt.time(9, 24))) == "POS_MATCHING_FREEZE"
    assert MarketDataProvider.get_hkex_session_phase(dt.datetime.combine(d, dt.time(9, 30, 5))) == "OPENING_BUFFER"
    assert MarketDataProvider.get_hkex_session_phase(dt.datetime.combine(d, dt.time(16, 0, 30))) == "CAS_REF_FIXING"
    assert MarketDataProvider.get_hkex_session_phase(dt.datetime.combine(d, dt.time(16, 3, 0))) == "CAS_INPUT"
    assert MarketDataProvider.get_hkex_session_phase(dt.datetime.combine(d, dt.time(16, 7, 0))) == "CAS_NO_CANCEL"
    assert MarketDataProvider.get_hkex_session_phase(dt.datetime.combine(d, dt.time(16, 12, 0))) == "POST_CLOSE"

    # Fix verification: 16:00:30 is CAS, NOT continuous market open!
    assert MarketDataProvider.is_market_open("HK", dt.datetime.combine(d, dt.time(15, 59, 50))) is True
    assert MarketDataProvider.is_market_open("HK", dt.datetime.combine(d, dt.time(16, 0, 30))) is False
    assert MarketDataProvider.is_hkex_cas_session(dt.datetime.combine(d, dt.time(16, 0, 30))) is True
    assert MarketDataProvider.is_hkex_cancel_forbidden(dt.datetime.combine(d, dt.time(9, 17, 0))) is True
    assert MarketDataProvider.is_hkex_cancel_forbidden(dt.datetime.combine(d, dt.time(16, 7, 0))) is True

    # CAS +-5% Reference Price Collar check
    cas_quote = compute_marketable_limit_price(
        side="BUY",
        market="HK",
        asset_type="STOCK",
        last_price=100.0,
        bid1=108.0,
        ask1=108.0,
        ref_price=100.0,
        is_market_open=False,
        max_slippage_pct=0.10,
        session_phase="CAS_INPUT",
    )
    assert cas_quote.auction_guarded is True
    assert cas_quote.limit_price <= 105.0

    # Broker deferral during CAS (16:03) & POS no-cancel preservation at 09:16
    audit_p = tmp_path / "auction_audit.jsonl"
    superseded_ord = _MockOrder(
        order_id="PRE-1",
        symbol="2800.HK",
        side="OrderSide.Buy",
        quantity=1000,
        executed_quantity=0,
        price=20.5,
        executed_price=0.0,
        status="NotReported",
        submitted_at=dt.datetime(2026, 12, 28, 8, 50, 0, tzinfo=HK_TZ),
    )
    ctx = _MockLiveMarginCtx(channel="lb_papertrading", orders=[superseded_ord])
    lp = LongPortPaperBroker(
        budget_cny=200_000.0,
        sleeve_state_path=tmp_path / "auc_s.json",
        chase_state_path=tmp_path / "auc_c.json",
        audit_log_path=audit_p,
    )
    lp._trade_ctx = lambda: ctx
    lp.fetch_hk_quotes = lambda syms: {s: _quote(s, 30.0) for s in syms}
    monkeypatch.setattr(
        "ah_quant.broker.longport_adapter.compute_hk_proxy_chandelier_stops",
        lambda prov=None, atr_mult=3.0: {"3110.HK": 20.0, "3053.HK": 0.0},
    )
    monkeypatch.setattr(
        "ah_quant.broker.longport_adapter.get_notifier",
        lambda: type("_N", (), {"notify_orders_submitted": lambda *a, **k: None})(),
    )

    # During CAS (16:03): `sync_target_weights` defers cleanly without submitting LO orders
    cas_dt = dt.datetime(2026, 12, 28, 16, 3, 0, tzinfo=HK_TZ)
    recs_cas = lp.sync_target_weights({"600900.SH": 0.30}, 0.852, "2026-12-28", now_dt=cas_dt)
    assert recs_cas == []
    assert lp.last_sync_has_deferred_buys is True
    assert any(e["event"] == "HKEX_AUCTION_WINDOW_DEFERRED" for e in _read_audit_events(audit_p))

    # During POS_NO_CANCEL (09:16): must NOT call `ctx.cancel_order("PRE-1")`!
    pos_nc_dt = dt.datetime(2026, 12, 28, 9, 16, 30, tzinfo=HK_TZ)
    lp.sync_target_weights({"600900.SH": 0.30}, 0.852, "2026-12-28", now_dt=pos_nc_dt)
    assert ctx.canceled_ids == []


def test_hk15_platform_fee_modeling_and_min_economical_order_notional_guard(tmp_path: Path, monkeypatch):
    """
    Verify fixed `HK$15.00` platform fee modeling and minimum economic order notional threshold:
    - Small 1-share `3053.HK` (`HK$1,201.40`) or 1-lot `3191.HK` (`HK$1,000`) incurs ~HK$20.10 explicit fee
      (`1.67%~2.01%` heavy tax!) -> rejected by `is_economical_hk_order`.
    - `sync_target_weights` & `sync_hf_target_weights` skip uneconomical micro-orders & micro `3053.HK` sweeps
      while executing full-sized alpha orders cleanly.
    """
    # 1. Explicit fee breakdown verification (HK$15 platform fee + min HK$3 commission + min HK$2 CCASS)
    hk_etf_spec = ASSET_BY_SYMBOL["02800.HK"]
    hk_stk_spec = ASSET_BY_SYMBOL["00700.HK"]

    micro_etf_fee = compute_execution_fees(hk_etf_spec, "BUY", 20.0, 100)  # HK$2,000 micro-order
    assert micro_etf_fee.platform_fee == 15.00
    assert micro_etf_fee.commission == 3.00
    assert micro_etf_fee.stamp_duty == 0.00
    assert micro_etf_fee.exchange_levy >= 2.00  # HKSCC CCASS min HK$2.00 + statutory levies
    assert micro_etf_fee.total_fee >= 20.15
    assert is_economical_hk_order(2000.0, micro_etf_fee.total_fee, min_notional_hkd=5000.0, max_fee_ratio=0.005) is False

    normal_etf_fee = compute_execution_fees(hk_etf_spec, "BUY", 20.0, 2500)  # HK$50,000 institutional order
    assert normal_etf_fee.platform_fee == 15.00
    assert is_economical_hk_order(50000.0, normal_etf_fee.total_fee, min_notional_hkd=5000.0, max_fee_ratio=0.005) is True

    stk_fee = compute_execution_fees(hk_stk_spec, "BUY", 400.0, 100)  # HK$40,000 Tencent order
    assert stk_fee.platform_fee == 15.00
    assert stk_fee.stamp_duty >= 40.00

    # 1 share of 3053.HK @ HK$1,201.40 -> ~1.67% one-way fee drag!
    mm_1share_fee = compute_hk_live_fee_hkd("ETF", "BUY", 1201.40)
    assert mm_1share_fee.total_fee >= 20.10
    assert (mm_1share_fee.total_fee / 1201.40) > 0.016

    # 2. Verify `sync_target_weights` skips micro-orders (< HK$5,000) & micro 3053.HK sweeps, executes normal legs
    audit_p = tmp_path / "fee_audit.jsonl"
    # Budget ¥56,000 (~HK$65,727):
    # - 3 diversified alpha legs within 32% cap (`3110.HK`, `3070.HK`, `2800.HK` @ 0.31 each -> ~HK$18k-20k each, EXECUTED!)
    # - 1 micro leg `512480.SH` (`3191.HK` @ 40.0, lot 25 = HK$1,000/lot) weight 0.03 -> ~HK$1,900 (~1.0% fee drag -> SKIPPED!)
    # - Residual cash after the 3 alpha legs is ~HK$7,000 (< HK$10,000 min 3053.HK MMF sweep -> micro 3053.HK sweep SKIPPED!)
    ctx = _MockLiveMarginCtx(
        channel="lb_papertrading",
        cash_infos=[_MockCashInfo("HKD", 75_000.0, 0.0)],
    )
    lp = LongPortPaperBroker(
        budget_cny=56_000.0,
        sleeve_state_path=tmp_path / "fee_s.json",
        chase_state_path=tmp_path / "fee_c.json",
        min_order_notional_hkd=5000.0,
        max_order_fee_ratio=0.0050,
        audit_log_path=audit_p,
    )
    lp._trade_ctx = lambda: ctx
    lp._provider.is_market_open = lambda mkt, now=None: True
    lp.fetch_hk_quotes = lambda syms: {
        s: _quote(s, {"3110.HK": 30.0, "3070.HK": 20.0, "2800.HK": 20.0, "3191.HK": 40.0, "3053.HK": 1201.40}.get(s, 30.0))
        for s in syms
    }
    monkeypatch.setattr(
        "ah_quant.broker.longport_adapter.compute_hk_proxy_chandelier_stops",
        lambda prov=None, atr_mult=3.0: {"3110.HK": 20.0, "3070.HK": 14.0, "2800.HK": 15.0, "3191.HK": 25.0, "3053.HK": 0.0},
    )
    monkeypatch.setattr(
        "ah_quant.broker.longport_adapter.get_notifier",
        lambda: type("_N", (), {"notify_orders_submitted": lambda *a, **k: None})(),
    )

    submitted = lp.sync_target_weights(
        {"600900.SH": 0.31, "512890.SH": 0.31, "02800.HK": 0.31, "512480.SH": 0.03},
        fx_hkdcny=0.852,
        trade_date="2026-12-28",
    )
    sub_syms = {r.symbol for r in submitted}
    assert sub_syms == {"3110.HK", "3070.HK", "2800.HK"}  # Micro 3191.HK & micro 3053.HK sweep both suppressed!
    assert all(r.commission >= 18.0 for r in submitted)  # Includes HK$15 platform fee + commission

    # 3. Verify `sync_hf_target_weights` also suppresses uneconomical micro-orders
    hf_ctx = _MockLiveMarginCtx(
        channel="lb_papertrading",
        cash_infos=[_MockCashInfo("HKD", 100_000.0, 0.0)],
    )
    hf_lp = LongPortHFT0PaperBroker(
        budget_cny=50_000.0,
        sleeve_state_path=tmp_path / "hf_fee_s.json",
        chase_state_path=tmp_path / "hf_fee_c.json",
        min_order_notional_hkd=5000.0,
        max_order_fee_ratio=0.0050,
        audit_log_path=audit_p,
    )
    hf_lp._trade_ctx = lambda: hf_ctx
    hf_lp._provider.is_market_open = lambda mkt, now=None: True
    hf_lp.fetch_hk_quotes = lambda syms: {
        s: _quote(s, {"7266.HK": 35.0, "7226.HK": 5.0}.get(s, 20.0)) for s in syms
    }
    # 7266.HK weight 0.50 (~HK$29,000 -> economical) vs 7226.HK weight 0.03 (~HK$1,500 -> uneconomical, skipped!)
    hf_sub = hf_lp.sync_hf_target_weights(
        {"7266.HK": 0.50, "7226.HK": 0.03},
        {"7266.HK": 25.0, "7226.HK": 3.0},
        fx_hkdcny=0.852,
        trade_date="2026-12-28",
    )
    assert [r.symbol for r in hf_sub] == ["7266.HK"]
    skipped_events = [e for e in _read_audit_events(audit_p) if e["event"] == "UNECONOMICAL_ORDER_SKIPPED"]
    assert len(skipped_events) >= 2
