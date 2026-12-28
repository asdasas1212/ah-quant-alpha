"""
R3 Institutional Audit & Verification Suite:
1. HKEx true session-aligned 6-bar/day resampling (`10:30, 11:30, 12:00, 14:00, 15:00, 16:00`) — zero fake `13:00` 5m bar,
   and live LongPort `Period.Min_60` bar-start normalization with unclosed candle stripping.
2. Strict zero-lookahead causality proof on `causal_ols_log_return_and_r2` and `AHIntradayMacroT0Strategy.compute_symbol_features`.
3. Official live HKEx friction (`HK$15/order` platform fee + `3.5~8.0 bps` tiered slippage), symmetric HK Bear anti-crowding
   (`7552.HK + 7500.HK <= 1`), small-quota single-slot concentration, and `min_trade_notional_hkd` micro-churn suppression.
4. End-to-end `PaperTradingDaemon` Single-20w Dynamic Idle-Budget Sharing: elastic idle delegation when Engine A is light,
   pre-emptive T+0 Priority Recall (`优先收回`) BEFORE Engine A weekly rebalance buys, and `Gross Exposure <= 100.0%` zero-margin invariant.
5. Out-of-sample (`2025-07-01 ~ 2026-12-26`) empirical verification under strict live fees.
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

from ah_quant.backtest.engine import compute_performance_metrics, simulate_weight_schedule
from ah_quant.data.market_data import LiveQuote, MarketDataProvider
from ah_quant.runner.paper_daemon import PaperTradingDaemon
from ah_quant.strategy.intraday_hf_t0 import (
    AHIntradayMacroT0Strategy,
    HFStrategyConfig,
    HF_HK_BEAR_SYMBOLS,
    HF_HK_BULL_SYMBOLS,
    _fee_hkd,
    causal_ols_log_return_and_r2,
    compute_dynamic_idle_hf_quota,
    normalize_live_hkex_60m_bars,
    resample_hkex_5m_to_session_60m,
)
from ah_quant.strategy.structural_alpha import AHStructuralAlphaStrategy, StrategyConfig
from ah_quant.universe import (
    DEFENSIVE_BOND_SYMBOL,
    HF_ASSET_BY_SYMBOL,
    HF_LIVE_SLIP_BPS,
    HK_LIVE_PLATFORM_FEE_HKD,
    compute_execution_fees,
)


def test_hkex_session_aligned_60m_resampling_and_live_bar_normalization():
    """
    Verify 5m bar-start candles aggregate into 6 exact HKEx session bars (`10:30, 11:30, 12:00, 14:00, 15:00, 16:00`)
    with ZERO fake 1-bar `13:00` artifact, and live bar-start `Period.Min_60` candles normalize & drop unclosed bars.
    """
    morning = pd.date_range("2025-10-15 09:30:00", "2025-10-15 11:55:00", freq="5min")
    afternoon = pd.date_range("2025-10-15 13:00:00", "2025-10-15 16:00:00", freq="5min")
    ts = morning.append(afternoon)
    df5 = pd.DataFrame(
        {
            "timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
            "open": np.linspace(10.0, 11.0, len(ts)),
            "high": np.linspace(10.1, 11.1, len(ts)),
            "low": np.linspace(9.9, 10.9, len(ts)),
            "close": np.linspace(10.02, 11.02, len(ts)),
            "volume": np.full(len(ts), 10_000.0),
        }
    )
    r60 = resample_hkex_5m_to_session_60m(df5)
    hhmm = r60.index.strftime("%H:%M").tolist()
    assert hhmm == ["10:30", "11:30", "12:00", "14:00", "15:00", "16:00"]
    assert "13:00" not in hhmm
    # Afternoon 14:00 bar must contain all 12 5m bars [13:00..13:55] -> volume = 120,000
    assert abs(float(r60.loc["2025-10-15 14:00:00", "volume"]) - 120_000.0) < 1e-6

    # Live LongPort Period.Min_60 returns bar-start timestamps; at 14:22 HKT, the 14:00->15:00 bar is unclosed and MUST be dropped!
    live_raw = pd.DataFrame(
        {
            "open": [10.0, 10.2, 10.3, 10.4, 10.5],
            "high": [10.2, 10.3, 10.4, 10.5, 10.8],
            "low": [9.9, 10.1, 10.2, 10.3, 10.4],
            "close": [10.1, 10.25, 10.35, 10.45, 10.75],
            "volume": [1e5, 1e5, 5e4, 1e5, 3e4],
        },
        index=pd.to_datetime(
            [
                "2025-10-15 09:30:00",
                "2025-10-15 10:30:00",
                "2025-10-15 11:30:00",
                "2025-10-15 13:00:00",
                "2025-10-15 14:00:00",  # closes at 15:00 > 14:22 -> unclosed!
            ]
        ),
    )
    norm = normalize_live_hkex_60m_bars(live_raw, now_hk=dt.datetime(2025, 10, 15, 14, 22, 0))
    assert norm.index.strftime("%H:%M").tolist() == ["10:30", "11:30", "12:00", "14:00"]


def test_causal_ols_and_v22_features_strict_zero_lookahead():
    """Violently mutating future bars `t+1..N` must never alter OLS trend slope, R^2, or v2.2 features at `<= t`."""
    rng = np.random.default_rng(2026)
    n = 340
    idx = pd.date_range("2026-01-05 10:30:00", periods=n, freq="60min")
    px = 18.0 * np.exp(np.cumsum(rng.normal(0.0006, 0.011, n)))
    df1 = pd.DataFrame(
        {
            "open": px * (1.0 + rng.normal(0, 0.002, n)),
            "high": px * (1.0 + np.abs(rng.normal(0, 0.007, n))),
            "low": px * (1.0 - np.abs(rng.normal(0, 0.007, n))),
            "close": px,
            "volume": rng.uniform(80_000, 600_000, n),
        },
        index=idx,
    )
    cut = 220
    df2 = df1.copy()
    df2.iloc[cut + 1 :, df2.columns.get_loc("close")] *= 0.15
    df2.iloc[cut + 1 :, df2.columns.get_loc("low")] *= 0.10
    df2.iloc[cut + 1 :, df2.columns.get_loc("volume")] *= 25.0

    r_ols1, r2_1 = causal_ols_log_return_and_r2(df1["close"], 144, min_periods=48)
    r_ols2, r2_2 = causal_ols_log_return_and_r2(df2["close"], 144, min_periods=48)
    np.testing.assert_allclose(r_ols1.iloc[: cut + 1], r_ols2.iloc[: cut + 1], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(r2_1.iloc[: cut + 1], r2_2.iloc[: cut + 1], rtol=1e-12, atol=1e-12)

    strat = AHIntradayMacroT0Strategy()
    f1 = strat.compute_symbol_features(df1, is_bear=True, symbol="7552.HK")
    f2 = strat.compute_symbol_features(df2, is_bear=True, symbol="7552.HK")
    for k in ("score", "ann_vol", "mom_fast", "mom_mid", "mom_slow", "er", "cmf", "rsi", "stop"):
        np.testing.assert_allclose(
            f1[k].iloc[: cut + 1].to_numpy(), f2[k].iloc[: cut + 1].to_numpy(), rtol=1e-12, atol=1e-12
        )


def test_live_platform_fee_tiered_slippage_and_symmetric_hk_bear_guard():
    """Verify HK$15 platform fee + tiered slippage calculation, symmetric HK Bear anti-crowding, and small-quota single-slot."""
    notional = 50_000.0
    fee_tier1 = _fee_hkd(notional, symbol="7226.HK")
    fee_tier2 = _fee_hkd(notional, symbol="7266.HK")
    # Tier-2 (7266.HK @ 8.0 bps) must pay strictly higher execution friction than Tier-1 (7226.HK @ 3.5 bps)
    assert fee_tier2 - fee_tier1 == round(notional * (8.0 - 3.5) * 1e-4, 6)
    assert fee_tier1 >= HK_LIVE_PLATFORM_FEE_HKD + 10.0

    spec_7266 = HF_ASSET_BY_SYMBOL["7266.HK"]
    fb = compute_execution_fees(
        spec_7266,
        "BUY",
        raw_price=34.0,
        quantity=1000,
        hk_platform_fee_hkd=HK_LIVE_PLATFORM_FEE_HKD,
        slippage_bps_override=HF_LIVE_SLIP_BPS["7266.HK"],
    )
    assert fb.platform_fee == 15.0
    assert fb.stamp_duty == 0.0
    assert fb.total_fee >= 15.0 + 3.0

    strat = AHIntradayMacroT0Strategy()
    # Symmetric HK Bear anti-crowding: even if both 7552.HK and 7500.HK top the candidate list, at most 1 HK Bear can be chosen!
    chosen_bears = strat._select_orthogonal_axes([(0.95, "7552.HK"), (0.90, "7500.HK"), (0.60, "7568.HK")], eff_top_k=2)
    assert len(set(chosen_bears) & HF_HK_BEAR_SYMBOLS) == 1
    assert chosen_bears == ["7552.HK", "7568.HK"]

    chosen_bulls = strat._select_orthogonal_axes([(0.95, "7226.HK"), (0.90, "7200.HK"), (0.60, "7299.HK")], eff_top_k=2)
    assert len(set(chosen_bulls) & HF_HK_BULL_SYMBOLS) == 1
    assert chosen_bulls == ["7226.HK", "7299.HK"]

    # Small idle quota (< HK$80,000, e.g. ¥45,000 CNY) must concentrate into <= 1 slot to avoid double HK$15 platform fee drag
    small_plan = strat.build_live_hf_plan(portfolio_equity_cny=45_000.0, fx_hkdcny=0.852, allow_live_topup=False)
    active_small = [s for s, w in small_plan.target_weights.items() if w > 0]
    assert len(active_small) <= 1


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
class _SubmitResp:
    order_id: str


def test_dynamic_idle_sharing_priority_recall_and_zero_margin_in_daemon(tmp_path: Path, monkeypatch):
    """
    Verify Single-20w Dynamic Idle-Budget Sharing in `PaperTradingDaemon`:
    1. Elastic Delegation: when Engine A only occupies 30% offensive risk, unused budget (minus 5% reserve)
       is safely delegated to Engine B (`combined_gross_exposure_pct <= 100.0%`).
    2. Pre-Emptive Priority Recall (`优先收回`): when Engine B holds HK$140,000 of `7299.HK` and Engine A's
       weekly rebalance expands target offensive weight to 88% (shrinking HF quota to ¥0), Engine B submits
       its T+0 SELL order FIRST before Engine A submits offensive BUY orders!
    """
    # Unit-verify quota math & zero-margin invariant across extreme regimes
    q_defensive = compute_dynamic_idle_hf_quota(
        total_shared_equity_cny=200_000.0,
        engine_a_occupied_offensive_cny=50_000.0,
        engine_a_target_offensive_weight=0.25,
        engine_a_rebalance_due=False,
        hf_current_mv_cny=0.0,
        reserve_ratio=0.05,
        min_hf_budget_cny=25_000.0,
    )
    assert q_defensive.hf_quota_cny == 140_000.0
    assert q_defensive.need_priority_recall is False
    assert q_defensive.combined_gross_exposure_pct <= 100.0

    q_recall = compute_dynamic_idle_hf_quota(
        total_shared_equity_cny=200_000.0,
        engine_a_occupied_offensive_cny=50_000.0,
        engine_a_target_offensive_weight=0.88,
        engine_a_rebalance_due=True,
        hf_current_mv_cny=120_000.0,
        reserve_ratio=0.05,
        min_hf_budget_cny=25_000.0,
    )
    assert q_recall.hf_quota_cny == 0.0
    assert q_recall.need_priority_recall is True
    assert q_recall.combined_gross_exposure_pct <= 100.0

    # End-to-end daemon order-sequence proof during Engine A weekly rebalance recall
    daemon = PaperTradingDaemon(db_path=tmp_path / "paper.db", runtime_dir=tmp_path / "runtime")
    daemon.app_cfg["broker_mode"] = "longport"
    daemon.enable_hf_engine = True
    daemon.enable_dynamic_idle_sharing = True
    daemon.shared_total_budget_cny = 200_000.0
    daemon.lp_broker.sell_fill_wait_seconds = 0.0
    daemon.lp_hf_broker.sell_fill_wait_seconds = 0.0

    call_sequence: List[str] = []
    fx = 0.852
    # Shared 200k CNY (~HK$234,741.78) account currently holds:
    # - Engine A: 1,500 sh of 3110.HK @ HK$30.0 (HK$45,000 = ~¥38,340)
    # - Engine B: 8,000 sh of 7299.HK @ HK$16.0 (HK$128,000 = ~¥109,056)
    # - Remaining HKD cash: HK$61,741.78
    pool = {
        "avail": 61_741.78,
        "frozen": 0.0,
        "positions": [
            _MockPos("3110.HK", "GX恒生高股息", 1500, 1500, 30.0),
            _MockPos("7299.HK", "南方两倍看多黄金", 8000, 8000, 16.0),
        ],
        "orders": [
            _MockOrd("A-INIT", "3110.HK", "OrderSide.Buy", 1500, 1500, 30.0, 30.0, "OrderStatus.Filled"),
            _MockOrd("B-INIT", "7299.HK", "OrderSide.Buy", 8000, 8000, 16.0, 16.0, "OrderStatus.Filled"),
        ],
    }

    class _RecallCtx:
        def account_balance(self, currency=None):
            return [_MockBal("HKD", [_MockCash("HKD", pool["avail"], pool["frozen"])], [_MockFee("HKD", 0.0)])]

        def stock_positions(self):
            return _MockPosResp([_MockCh("lb_papertrading", list(pool["positions"]))])

        def today_orders(self, order_id=None):
            if order_id:
                return [o for o in pool["orders"] if o.order_id == str(order_id)]
            return list(pool["orders"])

        def history_orders(self, start_at=None, end_at=None):
            return list(pool["orders"])

        def submit_order(self, symbol, order_type, side, submitted_quantity, time_in_force, submitted_price, remark=""):
            qty_i = int(Decimal(str(submitted_quantity)))
            px_f = float(Decimal(str(submitted_price)))
            side_tag = "BUY" if "Buy" in str(side) else "SELL"
            call_sequence.append(f"{side_tag}:{symbol}:{qty_i}")
            oid = f"ORD-{len(call_sequence)}"
            # Simulate immediate T+0 fill in continuous HKEx trading
            if side_tag == "SELL":
                pool["avail"] += qty_i * px_f
                pool["positions"] = [
                    _MockPos(p.symbol, p.symbol_name, p.quantity - qty_i, p.available_quantity - qty_i, p.cost_price)
                    if p.symbol == symbol and p.quantity > qty_i
                    else p
                    for p in pool["positions"]
                    if not (p.symbol == symbol and p.quantity <= qty_i)
                ]
            else:
                pool["avail"] = max(0.0, pool["avail"] - qty_i * px_f)
                pool["positions"].append(_MockPos(symbol, symbol, qty_i, qty_i, px_f))
            pool["orders"].append(
                _MockOrd(
                    oid,
                    symbol,
                    "OrderSide.Buy" if side_tag == "BUY" else "OrderSide.Sell",
                    qty_i,
                    qty_i,
                    px_f,
                    px_f,
                    "OrderStatus.Filled",
                    remark=remark,
                )
            )
            return _SubmitResp(oid)

        def cancel_order(self, order_id):
            return None

    ctx = _RecallCtx()
    monkeypatch.setattr(daemon.lp_broker, "is_configured", lambda: True)
    monkeypatch.setattr(daemon.lp_hf_broker, "is_configured", lambda: True)
    monkeypatch.setattr(daemon.lp_broker, "_trade_ctx", lambda: ctx)
    monkeypatch.setattr(daemon.lp_hf_broker, "_trade_ctx", lambda: ctx)
    monkeypatch.setattr(daemon.provider, "is_market_open", lambda mkt, now_dt=None: True)
    monkeypatch.setattr(daemon.provider, "is_intraday_break", lambda now_dt=None: False)
    monkeypatch.setattr(daemon.provider, "fetch_fx_hkdcny", lambda: fx)
    monkeypatch.setattr(daemon.provider, "fetch_live_quotes", lambda: {})

    px_table = {"3110.HK": 40.0, "3188.HK": 60.0, "2800.HK": 32.0, "3053.HK": 1000.0, "7299.HK": 16.0, "7226.HK": 2.0}
    monkeypatch.setattr(
        daemon.lp_broker,
        "fetch_hk_quotes",
        lambda syms: {
            s: LiveQuote(
                symbol=s,
                name=s,
                market="HK",
                currency="HKD",
                price=px_table.get(s, 10.0),
                prev_close=px_table.get(s, 10.0),
                open=px_table.get(s, 10.0),
                high=px_table.get(s, 10.0),
                low=px_table.get(s, 10.0),
                volume=100_000.0,
                bid1=px_table.get(s, 10.0),
                ask1=px_table.get(s, 10.0),
                change_pct=0.0,
                timestamp="2026-12-28T10:35:00",
            )
            for s in syms
        },
    )
    monkeypatch.setattr(daemon.lp_broker, "check_intraday_stops", lambda fx_hkdcny, trade_date: [])
    monkeypatch.setattr(daemon.lp_hf_broker, "check_intraday_stops", lambda fx_hkdcny, trade_date: [])

    # Force Engine A weekly rebalance due (`last_lp_rebalance_date` > 10 sessions ago) and wanting 86% offensive allocation!
    daemon._save_daemon_state({"last_lp_rebalance_date": "2025-01-02"})

    class _MockPlanA:
        signal_date = "2026-12-24"
        market_regime = "BULL_EXPANSION"
        breadth_pct = 75.0
        orders = []
        target_weights = {"600900.SH": 0.22, "510300.SH": 0.32, "02800.HK": 0.32, DEFENSIVE_BOND_SYMBOL: 0.14}

    monkeypatch.setattr(daemon.strategy, "build_live_rebalance_plan", lambda *a, **kw: _MockPlanA())

    status = daemon.sync_live_paper_account()
    assert status["dynamic_idle_sharing_active"] is True
    assert status["priority_recall_triggered"] is True
    assert status["shared_hf_quota_cny"] == 0.0
    assert status["combined_gross_exposure_pct"] <= 100.0
    # Engine B's T+0 priority recall SELL of 7299.HK MUST execute strictly BEFORE Engine A's offensive BUYs!
    assert len(call_sequence) >= 2
    assert call_sequence[0] == "SELL:7299.HK:8000"
    assert any(c.startswith("BUY:3188.HK:") or c.startswith("BUY:2800.HK:") for c in call_sequence[1:])


def test_engine_b_v22_and_cooperative_oos_under_strict_live_fees():
    """
    Verify on real cached 2024-2026 data under strict live HK$15/order platform fee + tiered 3.5~8.0 bps slippage
    that Engine B v2.2 and Single-20w Dynamic Cooperative achieve strong OOS Sharpe and <=100% gross exposure.
    """
    prov = MarketDataProvider()
    fx = prov.fetch_fx_hkdcny()
    hf_strat = AHIntradayMacroT0Strategy(HFStrategyConfig())
    nav_b, trades_b = hf_strat.simulate_3yr_hourly_backtest(200_000.0, fx_hkdcny=fx, provider=prov)
    m_3yr = compute_performance_metrics(nav_b, "2024-01-01", "2026-12-31")
    m_oos = compute_performance_metrics(nav_b, "2025-07-01", "2026-12-31")

    assert len(trades_b) < 380  # Micro-churn slashed by >30% vs old 537 trades
    assert m_3yr["total_return_pct"] > 90.0
    assert m_3yr["sharpe"] > 1.20
    assert m_3yr["max_drawdown_pct"] > -14.0
    assert m_oos["sharpe"] > 1.65
    assert m_oos["calmar"] > 3.00

    o_a, h_a, l_a, c_a, v_a, t_a = prov.load_universe_panels("2023-01-01")
    strat_a = AHStructuralAlphaStrategy(StrategyConfig())
    w_a = strat_a.generate_historical_weights(h_a, l_a, c_a, reference_capital_cny=200_000.0, fx_hkdcny=fx, vol_df=v_a, open_df=o_a)
    nav_a_full, _ = simulate_weight_schedule(
        w_a, o_a, c_a, t_a, initial_capital_cny=200_000.0, fx_hkdcny=fx, hk_platform_fee_hkd=HK_LIVE_PLATFORM_FEE_HKD
    )
    m_a_3yr = compute_performance_metrics(nav_a_full, "2024-01-01", "2026-12-31")
    m_a_oos = compute_performance_metrics(nav_a_full, "2025-07-01", "2026-12-31")

    coop_nav, _, diag = hf_strat.simulate_cooperative_single_account(
        nav_a=nav_a_full,
        idle_weight_a=w_a[DEFENSIVE_BOND_SYMBOL],
        initial_capital_cny=200_000.0,
        fx_hkdcny=fx,
        provider=prov,
    )
    m_c_3yr = compute_performance_metrics(coop_nav, "2024-01-01", "2026-12-31")
    m_c_oos = compute_performance_metrics(coop_nav, "2025-07-01", "2026-12-31")

    assert diag["max_gross_exposure_pct"] <= 100.0
    assert diag["priority_recall_events"] > 0
    assert m_c_3yr["total_return_pct"] > m_a_3yr["total_return_pct"] + 10.0
    assert m_c_3yr["sharpe"] > max(1.68, m_3yr["sharpe"])
    assert m_c_oos["sharpe"] > max(1.95, m_oos["sharpe"])
