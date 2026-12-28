"""
Verification Suite for 3-Sleeve Official LongPort Omnibus Execution (`lb_papertrading`):
1. `Sleeve A` (`longport_paper`, 20w standalone Engine A v2.2)
2. `Sleeve B` (`longport_hf_paper`, 20w standalone Engine B v2.3)
3. `Sleeve C` (`longport_coop_paper`, Single-20w Beta-Orthogonal Cooperative A+B)

Proves `0.00`-cent algebraic equity isolation, exact WAC cost unblending, and non-interfering stop/order execution
even when Sleeve A & Sleeve C hold overlapping `3110.HK` shares and Sleeve B & Sleeve C hold overlapping `7299.HK` shares
inside the same physical LongPort `lb_papertrading` account, plus full 7-account FastAPI dashboard regression.
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Dict, List

from ah_quant.broker.longport_adapter import (
    LongPortHFT0PaperBroker,
    LongPortPaperBroker,
    get_longport_coop_combined_view,
    make_longport_coop_sleeve_brokers,
)
from ah_quant.dashboard.app import _provider as dash_provider, api_export_tearsheet, api_hf_signals, api_overview, api_signals
from ah_quant.data.market_data import LiveQuote
from ah_quant.runner.paper_daemon import PaperTradingDaemon
from ah_quant.universe import DEFENSIVE_BOND_SYMBOL


@dataclass
class _Cash:
    currency: str
    available_cash: float
    frozen_cash: float


@dataclass
class _Fee:
    currency: str
    frozen_transaction_fee: float


@dataclass
class _Bal:
    currency: str
    total_cash: float
    cash_infos: List[_Cash]
    frozen_transaction_fees: List[_Fee]


@dataclass
class _Pos:
    symbol: str
    symbol_name: str
    quantity: int
    available_quantity: int
    cost_price: float


@dataclass
class _Ch:
    account_channel: str
    positions: List[_Pos]


@dataclass
class _PosResp:
    channels: List[_Ch]


@dataclass
class _Ord:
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
    submitted_at: str = "2026-12-28T09:31:00+08:00"
    stock_name: str = ""


@dataclass
class _SubResp:
    order_id: str


class _OmnibusPoolCtx:
    """Realistic LongPort `lb_papertrading` omnibus simulator merging identical ticker lots across sleeves."""

    def __init__(self, initial_hkd: float = 1_000_000.0, broker_helper: LongPortPaperBroker | None = None):
        self.avail_hkd = float(initial_hkd)
        self.frozen_hkd = 0.0
        self.frozen_fees_hkd = 0.0
        self.positions: Dict[str, dict] = {}
        self.orders: List[_Ord] = []
        self._seq = 0
        self._helper = broker_helper

    def account_balance(self, currency=None):
        tot = self.avail_hkd + self.frozen_hkd + self.frozen_fees_hkd
        return [_Bal("HKD", tot, [_Cash("HKD", self.avail_hkd, self.frozen_hkd)], [_Fee("HKD", self.frozen_fees_hkd)])]

    def stock_positions(self):
        items = [
            _Pos(sym, sym, d["qty"], d["qty"], round(d["cost"], 6))
            for sym, d in self.positions.items()
            if d["qty"] > 0
        ]
        return _PosResp([_Ch("lb_papertrading", items)])

    def today_orders(self, order_id=None):
        if order_id:
            return [o for o in self.orders if o.order_id == str(order_id)]
        return list(self.orders)

    def history_orders(self, start_at=None, end_at=None):
        return list(self.orders)

    def submit_order(self, symbol, order_type, side, submitted_quantity, time_in_force, submitted_price, remark=""):
        from ah_quant.broker.longport_adapter import ALL_LP_SYMBOL_META
        from ah_quant.universe import compute_hk_live_fee_hkd

        self._seq += 1
        oid = f"LP-OMNI-{self._seq}"
        qty_i = int(Decimal(str(submitted_quantity)))
        px_f = float(Decimal(str(submitted_price)))
        is_buy = "Buy" in str(side)
        meta = ALL_LP_SYMBOL_META[str(symbol)]
        fee = compute_hk_live_fee_hkd(meta.asset_type, "BUY" if is_buy else "SELL", qty_i * px_f, hk_platform_fee=15.0).total_fee

        if is_buy:
            self.avail_hkd -= qty_i * px_f + fee
            cur = self.positions.get(symbol, {"qty": 0, "cost": 0.0})
            new_q = cur["qty"] + qty_i
            new_c = (cur["qty"] * cur["cost"] + qty_i * px_f) / new_q
            self.positions[symbol] = {"qty": new_q, "cost": new_c}
        else:
            self.avail_hkd += qty_i * px_f - fee
            cur = self.positions.get(symbol, {"qty": 0, "cost": 0.0})
            rem = max(0, cur["qty"] - qty_i)
            self.positions[symbol] = {"qty": rem, "cost": cur["cost"] if rem > 0 else 0.0}

        # Note: emulate LongPort `today_orders()` stripping `remark` to ''!
        self.orders.append(
            _Ord(
                order_id=oid,
                symbol=str(symbol),
                side="OrderSide.Buy" if is_buy else "OrderSide.Sell",
                quantity=qty_i,
                executed_quantity=qty_i,
                price=px_f,
                executed_price=px_f,
                status="OrderStatus.Filled",
                remark="",
                submitted_at=f"2026-12-28T10:{self._seq:02d}:00+08:00",
            )
        )
        return _SubResp(oid)

    def cancel_order(self, order_id):
        return None


def _mk_quotes(px_map: Dict[str, float]) -> Dict[str, LiveQuote]:
    return {
        s: LiveQuote(
            symbol=s,
            name=s,
            market="HK",
            currency="HKD",
            price=px,
            prev_close=px,
            open=px,
            high=px,
            low=px,
            volume=500_000.0,
            bid1=px,
            ask1=px,
            change_pct=0.0,
            timestamp="2026-12-28T11:15:00+08:00",
        )
        for s, px in px_map.items()
    }


def test_three_official_sleeves_overlapping_tickers_penny_exact_isolation(tmp_path: Path, monkeypatch):
    """
    Prove that Sleeve A (20w), Sleeve B (20w), and Sleeve C Coop (20w) trading overlapping symbols
    (`3110.HK` and `7299.HK`) inside ONE shared LongPort `lb_papertrading` pool (`HK$1,000,000` HKD)
    preserve exact lot counts, exact unblended WAC entry prices, and `0.00`-cent isolated equities.
    """
    fx = 0.852
    rdir = tmp_path / "runtime"
    rdir.mkdir(parents=True, exist_ok=True)

    lp_a = LongPortPaperBroker(
        200_000.0,
        sleeve_state_path=rdir / "longport_sleeve_state.json",
        chase_state_path=rdir / "order_chase_state.json",
    )
    lp_b = LongPortHFT0PaperBroker(
        200_000.0,
        sleeve_state_path=rdir / "longport_hf_sleeve_state.json",
        chase_state_path=rdir / "hf_order_chase_state.json",
    )
    lp_ca, lp_cb = make_longport_coop_sleeve_brokers(budget_cny=200_000.0, runtime_dir=rdir)

    ctx = _OmnibusPoolCtx(initial_hkd=1_000_000.0)
    px_map = {"3110.HK": 29.62, "3053.HK": 1201.30, "7299.HK": 16.00}

    for brk in (lp_a, lp_b, lp_ca, lp_cb):
        monkeypatch.setattr(brk, "is_configured", lambda: True)
        monkeypatch.setattr(brk, "_trade_ctx", lambda: ctx)
        monkeypatch.setattr(brk, "fetch_hk_quotes", lambda syms: _mk_quotes({s: px_map.get(s, 10.0) for s in syms}))
        monkeypatch.setattr(brk._provider, "is_market_open", lambda mkt, now_dt=None: True)
        monkeypatch.setattr(brk._provider, "is_opening_stabilization_window", lambda mkt, now_dt=None: False)

    # 1. Initialize Sleeve A baseline (`¥200,000`) and buy 2,300 sh 3110.HK (marketable limit crosses +3 ticks)
    s_a_init = lp_a.get_account_summary(px_map, fx)
    assert s_a_init.total_equity_cny == 200_000.0
    rec_a = lp_a.place_order("3110.HK", "BUY", 2300, 29.62, fx, "2026-12-28", is_market_open=True, bid1=29.62, ask1=29.62)
    px_map["3110.HK"] = rec_a.fill_price
    s_a_after_own = lp_a.get_account_summary(px_map, fx)

    # 2. Sleeve B buys 5,000 sh 7299.HK
    rec_b = lp_b.place_order("7299.HK", "BUY", 5000, 16.00, fx, "2026-12-28", is_market_open=True, bid1=16.00, ask1=16.00)
    px_map["7299.HK"] = rec_b.fill_price
    s_b_after_own = lp_b.get_account_summary(px_map, fx)

    # 3. Sleeve C Coop buys OVERLAPPING 2,300 sh 3110.HK AND OVERLAPPING 4,000 sh 7299.HK at higher prices!
    rec_ca = lp_ca.place_order("3110.HK", "BUY", 2300, 30.20, fx, "2026-12-28", is_market_open=True, bid1=30.20, ask1=30.20)
    rec_cb = lp_cb.place_order("7299.HK", "BUY", 4000, 16.80, fx, "2026-12-28", is_market_open=True, bid1=16.80, ask1=16.80)
    px_map["3110.HK"] = rec_ca.fill_price
    px_map["7299.HK"] = rec_cb.fill_price
    expected_a_now = round(s_a_after_own.total_equity_cny + 2300 * (rec_ca.fill_price - rec_a.fill_price) * fx, 2)
    expected_b_now = round(s_b_after_own.total_equity_cny + 5000 * (rec_cb.fill_price - rec_b.fill_price) * fx, 2)

    # Omnibus pool physically holds merged 4,600 sh of 3110.HK and 9,000 sh of 7299.HK!
    assert ctx.positions["3110.HK"]["qty"] == 4600
    assert ctx.positions["7299.HK"]["qty"] == 9000

    # Yet Sleeve A, Sleeve B, and Sleeve C remain 100% isolated in lot count, WAC cost, orders, and 0.00-cent equity!
    pos_a = {p.symbol: p for p in lp_a.get_positions(px_map, fx)}
    pos_b = {p.symbol: p for p in lp_b.get_positions(px_map, fx)}
    coop_view = get_longport_coop_combined_view(lp_ca, lp_cb, px_map, fx)
    pos_c = {p["symbol"]: p for p in coop_view["positions"]}

    assert pos_a["3110.HK"].total_qty == 2300
    assert abs(pos_a["3110.HK"].avg_cost - rec_a.fill_price) < 1e-3
    assert pos_b["7299.HK"].total_qty == 5000
    assert abs(pos_b["7299.HK"].avg_cost - rec_b.fill_price) < 1e-3

    assert pos_c["3110.HK"]["total_qty"] == 2300
    assert abs(pos_c["3110.HK"]["avg_cost"] - rec_ca.fill_price) < 1e-3
    assert pos_c["7299.HK"]["total_qty"] == 4000
    assert abs(pos_c["7299.HK"]["avg_cost"] - rec_cb.fill_price) < 1e-3

    s_a_check = lp_a.get_account_summary(px_map, fx)
    s_b_check = lp_b.get_account_summary(px_map, fx)
    assert abs(s_a_check.total_equity_cny - expected_a_now) <= 0.02
    assert abs(s_b_check.total_equity_cny - expected_b_now) <= 0.02
    assert coop_view["summary"]["initial_capital_cny"] == 200_000.0
    assert len(lp_a.get_orders(fx)) == 1
    assert len(lp_b.get_orders(fx)) == 1
    assert len(coop_view["orders"]) == 2

    # 4. If Sleeve C Coop triggers an intraday stop on 3110.HK, it ONLY sells its own 2,300 shares, leaving Sleeve A's 2,300 untouched!
    px_map["3110.HK"] = 25.00
    stop_recs_c = lp_ca.check_intraday_stops(fx_hkdcny=fx, trade_date="2026-12-28")
    assert len(stop_recs_c) == 1 and stop_recs_c[0].qty == 2300
    assert ctx.positions["3110.HK"]["qty"] == 2300
    assert lp_a.get_positions(px_map, fx)[0].total_qty == 2300
    assert all(p.symbol != "3110.HK" for p in lp_ca.get_positions(px_map, fx))


def test_daemon_three_sleeves_and_dashboard_7_accounts(tmp_path: Path, monkeypatch):
    """Verify `PaperTradingDaemon` runs all 3 sleeves concurrently and FastAPI serves all 7 account views."""
    daemon = PaperTradingDaemon(db_path=tmp_path / "paper.db", runtime_dir=tmp_path / "runtime")
    daemon.app_cfg["broker_mode"] = "longport"
    daemon.enable_hf_engine = True
    daemon.enable_coop_3rd_sleeve = True
    daemon.lp_broker.sell_fill_wait_seconds = 0.0
    daemon.lp_hf_broker.sell_fill_wait_seconds = 0.0

    fx = 0.852
    ctx = _OmnibusPoolCtx(initial_hkd=1_000_000.0)
    px_map = {"3110.HK": 29.68, "3968.HK": 53.70, "3053.HK": 1203.40, "7299.HK": 16.20, "7226.HK": 5.20}

    monkeypatch.setattr(daemon.lp_broker, "is_configured", lambda: True)
    monkeypatch.setattr(daemon.lp_hf_broker, "is_configured", lambda: True)
    monkeypatch.setattr(daemon.lp_coop_a_broker, "is_configured", lambda: True)
    monkeypatch.setattr(daemon.lp_coop_hf_broker, "is_configured", lambda: True)
    monkeypatch.setattr(daemon.lp_broker, "_trade_ctx", lambda: ctx)
    monkeypatch.setattr(daemon.provider, "is_market_open", lambda mkt, now_dt=None: True)
    monkeypatch.setattr(daemon.provider, "is_intraday_break", lambda now_dt=None: False)
    monkeypatch.setattr(daemon.provider, "fetch_fx_hkdcny", lambda: fx)
    monkeypatch.setattr(daemon.provider, "fetch_live_quotes", lambda: {})
    monkeypatch.setattr(
        daemon.lp_broker,
        "fetch_hk_quotes",
        lambda syms: _mk_quotes({s: px_map.get(s, 20.0) for s in syms}),
    )

    class _MockPlanA:
        signal_date = "2026-12-25"
        market_regime = "STRUCTURAL_ROTATION"
        breadth_pct = 48.7
        orders = []
        target_weights = {"600900.SH": 0.29, "600036.SH": 0.23, DEFENSIVE_BOND_SYMBOL: 0.48}

    monkeypatch.setattr(daemon.strategy, "build_live_rebalance_plan", lambda *a, **kw: _MockPlanA())

    status = daemon.sync_live_paper_account()
    assert status["coop_sleeve_active"] is True
    assert status["coop_hf_quota_cny"] > 50_000.0
    # Sleeve A bought 3110.HK + 3968.HK + 3053.HK, whereas Sleeve C Coop bought 3110.HK + 3968.HK and kept idle cash liquid for Coop HF!
    pos_a = {p.symbol: p.total_qty for p in daemon.lp_broker.get_positions(px_map, fx)}
    pos_ca = {p.symbol: p.total_qty for p in daemon.lp_coop_a_broker.get_positions(px_map, fx)}
    assert pos_a.get("3110.HK", 0) > 0 and pos_ca.get("3110.HK", 0) > 0
    assert pos_a.get("3053.HK", 0) > 0
    # Coop Sleeve C leaves the ~¥86,000 delegated HF quota liquid (buying >=70 fewer shares of 3053.HK than standalone Sleeve A)!
    assert pos_ca.get("3053.HK", 0) <= pos_a.get("3053.HK", 0) - 70
    coop_v = get_longport_coop_combined_view(daemon.lp_coop_a_broker, daemon.lp_coop_hf_broker, px_map, fx)
    assert coop_v["summary"]["cash_cny"] >= status["coop_hf_quota_cny"] * 0.95

    # Verify all 7 dashboard accounts respond cleanly with HTTP 200 (offline-isolated from live network)
    test_db = tmp_path / "app_test.db"
    monkeypatch.setattr("ah_quant.broker.local_paper.DEFAULT_DB_PATH", test_db)
    monkeypatch.setattr(LongPortPaperBroker, "is_configured", lambda self: False)
    monkeypatch.setattr(LongPortHFT0PaperBroker, "is_configured", lambda self: False)
    monkeypatch.setattr(dash_provider, "fetch_live_quotes", lambda symbols=None: {})
    monkeypatch.setattr(dash_provider, "fetch_fx_hkdcny", lambda: fx)
    for acc_id in (
        "longport_coop_paper",
        "dual_combined",
        "longport_paper",
        "longport_hf_paper",
        "hf_walkforward_90d",
        "walkforward_90d",
        "live_paper",
    ):
        r_ov = api_overview(account_id=acc_id)
        assert r_ov.status_code == 200
        r_sig = api_signals(account_id=acc_id)
        assert r_sig.status_code == 200
        r_ts = api_export_tearsheet(account_id=acc_id)
        assert r_ts.status_code == 200
    r_hfs = api_hf_signals(account_id="longport_coop_paper")
    assert r_hfs.status_code == 200
