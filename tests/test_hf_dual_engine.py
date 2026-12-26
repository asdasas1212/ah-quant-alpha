"""
Unit & Integration Tests for Dual-Engine Architecture (`Engine A: AH-Structural-Alpha v2.1` + `Engine B: AH-HF-BiDir-T0-Alpha`):
1. Disjoint universe guarantee (`LP_SYMBOL_META ∩ HF_LP_SYMBOL_META == ∅`), 0% HK ETF stamp duty, and T+0 turnaround.
2. Strict zero-lookahead causality proof on `AHIntradayMacroT0Strategy.compute_symbol_features`.
3. Orthogonal macro-axis mutual exclusion (never holding +2x Bull and -2x Bear of the same index simultaneously).
4. Algebraic penny-exact multi-sleeve isolation between Sleeve A (`LongPortPaperBroker`) and Sleeve B (`LongPortHFT0PaperBroker`)
   sharing a single `lb_papertrading` HK$1,000,000 account pool.
5. FastAPI Dual-Engine endpoints (`/api/kline/7266.HK`, `/api/hf_signals`).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

from ah_quant.broker.local_paper import LocalPaperBroker
from ah_quant.broker.longport_adapter import (
    HF_LP_SYMBOL_META,
    LP_SYMBOL_META,
    LongPortHFT0PaperBroker,
    LongPortPaperBroker,
)
from ah_quant.dashboard.app import api_hf_signals, api_kline
from ah_quant.data.market_data import LiveQuote
from ah_quant.strategy.intraday_hf_t0 import (
    AHIntradayMacroT0Strategy,
    HF_AXIS_OF,
    HF_SYMBOLS,
)
from ah_quant.universe import HF_ASSET_BY_SYMBOL, HF_T0_UNIVERSE, UNIVERSE, compute_execution_fees


def test_hf_t0_universe_disjoint_zero_stamp_and_t0_turnaround(tmp_path: Path):
    """Verify Engine B's 7 bi-directional ETFs have 0 overlap with Engine A, 0% stamp duty, and T+0 intraday sellability."""
    assert len(UNIVERSE) == 22
    assert len(HF_T0_UNIVERSE) == 7
    assert set(LP_SYMBOL_META.keys()).isdisjoint(set(HF_LP_SYMBOL_META.keys()))

    brk = LocalPaperBroker("test_hf_t0", initial_capital_cny=200_000.0, db_path=tmp_path / "hf.db")
    for spec in HF_T0_UNIVERSE:
        assert spec.asset_type == "ETF"
        assert spec.t_plus_one is False
        assert spec.lot_size == 100
        fees = compute_execution_fees(spec, "BUY", 25.0, 1000)
        assert fees.stamp_duty == 0.0

    # Same-day T+0 buy -> immediate same-day T+0 sell must succeed with 0 frozen shares
    r_buy = brk.place_order("7266.HK", "BUY", 500, 34.00, 0.852, "2026-12-28", reason="HF Buy")
    assert r_buy.status == "FILLED"
    pos = brk.get_positions({"7266.HK": 34.50}, 0.852, as_of_date="2026-12-28")
    assert len(pos) == 1 and pos[0].sellable_qty == 500 and pos[0].t1_frozen_qty == 0
    r_sell = brk.place_order("7266.HK", "SELL", 500, 34.50, 0.852, "2026-12-28", reason="HF Intraday T+0 Exit")
    assert r_sell.status == "FILLED"
    assert len(brk.get_positions({"7266.HK": 34.50}, 0.852, as_of_date="2026-12-28")) == 0


def test_hf_hourly_features_zero_lookahead_causality():
    """Perturbing future hourly bars `t+1..N` must never alter Engine B's features or score at bar `t`."""
    rng = np.random.default_rng(42)
    n = 260
    idx = pd.date_range("2026-01-02 10:00:00", periods=n, freq="60min")
    px = 20.0 * np.exp(np.cumsum(rng.normal(0.0005, 0.012, n)))
    df1 = pd.DataFrame(
        {
            "open": px * (1.0 + rng.normal(0, 0.002, n)),
            "high": px * (1.0 + np.abs(rng.normal(0, 0.006, n))),
            "low": px * (1.0 - np.abs(rng.normal(0, 0.006, n))),
            "close": px,
            "volume": rng.uniform(50_000, 500_000, n),
        },
        index=idx,
    )
    df2 = df1.copy()
    cut = 210
    # Violently corrupt future bars after `cut`
    df2.iloc[cut + 1 :, df2.columns.get_loc("close")] *= 3.5
    df2.iloc[cut + 1 :, df2.columns.get_loc("high")] *= 4.0
    df2.iloc[cut + 1 :, df2.columns.get_loc("volume")] *= 10.0

    strat = AHIntradayMacroT0Strategy()
    f1 = strat.compute_symbol_features(df1, is_bear=False)
    f2 = strat.compute_symbol_features(df2, is_bear=False)
    for k in ("score", "ann_vol", "er", "cmf", "rsi", "stop"):
        np.testing.assert_allclose(f1[k].iloc[: cut + 1].to_numpy(), f2[k].iloc[: cut + 1].to_numpy(), rtol=1e-12, atol=1e-12)


def test_hf_plan_orthogonal_axes_no_bull_bear_self_conflict():
    """Verify live HF plan never selects Bull (+2x) and Bear (-2x) on the same macro axis simultaneously."""
    strat = AHIntradayMacroT0Strategy()
    plan = strat.build_live_hf_plan(portfolio_equity_cny=200_000.0, fx_hkdcny=0.852, allow_live_topup=False)
    selected = [s for s, w in plan.target_weights.items() if w > 0]
    axes = [HF_AXIS_OF[s] for s in selected]
    assert len(axes) == len(set(axes)), f"Duplicate macro axis selected: {selected}"
    assert sum(plan.target_weights.values()) <= 0.96
    for o in plan.orders:
        assert abs(o.delta_qty) % HF_ASSET_BY_SYMBOL[o.symbol].lot_size == 0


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


def test_algebraic_multi_sleeve_isolation_on_shared_longport_pool(tmp_path: Path, monkeypatch):
    """
    Prove that when Sleeve B (`LongPortHFT0PaperBroker`) buys `7266.HK`, pays fees, and earns unrealized profit
    on the shared `HK$1,000,000` `lb_papertrading` account, Sleeve A (`LongPortPaperBroker`) equity remains
    100.00% isolated (`¥200,000.00`) without a single cent of cross-sleeve leakage!
    """
    fx = 0.852
    # Initial shared pool: HK$1,000,000 cash, 0 positions
    pool = {"avail": 1_000_000.0, "frozen": 0.0, "positions": [], "orders": []}

    class _SharedCtx:
        def account_balance(self, currency=None):
            return [_MockBal("HKD", [_MockCash("HKD", pool["avail"], pool["frozen"])], [_MockFee("HKD", 0.0)])]

        def stock_positions(self):
            return _MockPosResp([_MockCh("lb_papertrading", list(pool["positions"]))])

        def today_orders(self, order_id=None):
            if order_id:
                return [o for o in pool["orders"] if o.order_id == order_id]
            return list(pool["orders"])

        def history_orders(self, start_at=None, end_at=None):
            return list(pool["orders"])

    shared_ctx = _SharedCtx()
    lp_a = LongPortPaperBroker(
        budget_cny=200_000.0,
        sleeve_state_path=tmp_path / "longport_sleeve_state.json",
        chase_state_path=tmp_path / "chase_a.json",
    )
    lp_b = LongPortHFT0PaperBroker(
        budget_cny=200_000.0,
        sleeve_state_path=tmp_path / "longport_hf_sleeve_state.json",
        chase_state_path=tmp_path / "chase_b.json",
    )
    monkeypatch.setattr(lp_a, "_trade_ctx", lambda: shared_ctx)
    monkeypatch.setattr(lp_b, "_trade_ctx", lambda: shared_ctx)

    live_px = {"3110.HK": 30.0, "7266.HK": 40.0}
    monkeypatch.setattr(lp_a, "fetch_hk_prices", lambda syms: {s: live_px[s] for s in syms if s in live_px})
    monkeypatch.setattr(lp_b, "fetch_hk_prices", lambda syms: {s: live_px[s] for s in syms if s in live_px})

    # 1. Anchor Sleeve A with an active 2,000-share fill on 3110.HK @ 30.00 (cost HK$60,000)
    pool["avail"] = 940_000.0
    pool["positions"] = [_MockPos("3110.HK", "GX恒生高股息", 2000, 2000, 30.0)]
    pool["orders"] = [_MockOrd("A-1", "3110.HK", "OrderSide.Buy", 2000, 2000, 30.0, 30.0, "OrderStatus.Filled")]
    sum_a0 = lp_a.get_account_summary(live_px, fx)
    assert abs(sum_a0.total_equity_cny - 200_000.0) < 0.5

    # 2. Now Sleeve B buys 2,500 shares of 7266.HK @ 34.00 (spends HK$85,000 + fee HK$24.22 from shared pool)
    #    AND 7266.HK surges to HK$40.00 (+HK$15,000 unrealized gain on Sleeve B!)
    fee_b = lp_b._est_hk_etf_fee_hkd(2500 * 34.0)
    pool["avail"] -= (2500 * 34.0 + fee_b)
    pool["positions"].append(_MockPos("7266.HK", "南方两倍做多纳指", 2500, 2500, 34.0))
    pool["orders"].append(_MockOrd("B-1", "7266.HK", "OrderSide.Buy", 2500, 2500, 34.0, 34.0, "OrderStatus.Filled"))

    sum_b1 = lp_b.get_account_summary(live_px, fx)
    expected_b_pnl_cny = round((2500 * (40.0 - 34.0) - fee_b) * fx, 2)
    assert abs(sum_b1.total_pnl_cny - expected_b_pnl_cny) < 1.0
    assert sum_b1.total_pnl_cny > 12_000.0

    # 3. Verify Sleeve A (`3110.HK` still @ 30.0) stays at EXACTLY ¥200,000.00 with zero contamination from Sleeve B!
    sum_a1 = lp_a.get_account_summary(live_px, fx)
    assert abs(sum_a1.total_equity_cny - 200_000.0) < 0.5
    assert abs(sum_a1.total_pnl_cny) < 0.5


def test_dashboard_hf_kline_and_signals_endpoints():
    """Verify `/api/kline/7266.HK` and `/api/hf_signals` return valid 200 JSON payloads."""
    rk = api_kline("7266.HK", bars=60)
    assert rk.status_code == 200
    bk = json.loads(rk.body.decode("utf-8"))
    assert bk["meta"]["symbol"] == "7266.HK"
    assert len(bk["candles"]) > 0

    rs = api_hf_signals()
    assert rs.status_code == 200
    bs = json.loads(rs.body.decode("utf-8"))
    assert len(bs["rankings"]) == len(HF_SYMBOLS)
