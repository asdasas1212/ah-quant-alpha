"""
Round-4 Engine A (`AH-Structural-Alpha v2.2`) Institutional Pareto Upgrade & Anti-Overfitting Suite:
1. Strict zero-lookahead causality proof across `compute_factor_panels` (`bond_score`), `compute_factor_snapshot`,
   and `AHStructuralAlphaStrategy.generate_historical_weights` (including future sovereign bond & equity shocks).
2. Microstructure mechanism unit proofs:
   - Pre-entry stale Chandelier stop proximity guard (`Close - ChandelierStop >= min_entry_stop_atr * ATR14`).
   - Sovereign bond (`511010.SH`) opportunity-cost & bear-breadth dynamic alpha hurdle (`compute_defensive_hurdles`).
   - Live-fee & stamp-duty aware rebalance hysteresis (`partial_rebalance_band`, `min_trade_notional_cny`) across
     `simulate_weight_schedule` and `build_live_rebalance_plan` (suppressing micro-churn while preserving instant full exits).
   - Unified `hk_platform_fee_hkd = 15.0` live-fee reporting in `run_empirical_3yr_suite` / `run_full_empirical_suite`.
3. Hard Pareto Acceptance Gates on cached 2024-2026 22-asset data under strict `hk_platform_fee_hkd = 15.0`
   plus 90-session `PaperTradingDaemon.bootstrap_walkforward_account` (`walkforward_90d >= 0.0%`).
4. 15-point parameter perturbation plateau anti-overfitting proof (`>= 90%` beating `+88.8%` Return & `1.65` Sharpe).
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from ah_quant.backtest.engine import (
    compute_performance_metrics,
    run_empirical_3yr_suite,
    simulate_weight_schedule,
)
from ah_quant.data.market_data import MarketDataProvider
from ah_quant.runner.paper_daemon import PaperTradingDaemon
from ah_quant.strategy.factors import (
    compute_defensive_hurdles,
    compute_factor_panels,
    compute_factor_snapshot,
    score_single_asset,
)
from ah_quant.strategy.structural_alpha import AHStructuralAlphaStrategy, StrategyConfig
from ah_quant.universe import DEFENSIVE_BOND_SYMBOL, HK_LIVE_PLATFORM_FEE_HKD, UNIVERSE


def _make_synthetic_ohlcv_panels(n_days: int = 170):
    rng = np.random.default_rng(202612)
    dates = pd.bdate_range("2025-01-02", periods=n_days)
    close_data, vol_data = {}, {}
    for idx, spec in enumerate(UNIVERSE):
        drift = 0.0020 if idx in (0, 6, 11, 14, 16) else -0.0004
        if spec.category == "BOND":
            rets = rng.normal(0.00020, 0.0009, size=n_days)
            base = 135.0
        else:
            rets = rng.normal(drift, 0.013, size=n_days)
            base = 80.0 if spec.asset_type == "STOCK" else 4.5
        close_data[spec.symbol] = base * np.cumprod(1.0 + rets)
        vol_data[spec.symbol] = rng.uniform(200_000.0, 2_000_000.0, size=n_days)

    close_df = pd.DataFrame(close_data, index=dates)
    open_df = close_df * (1.0 + rng.normal(0.0, 0.002, size=close_df.shape))
    high_df = np.maximum(open_df, close_df) * 1.012
    low_df = np.minimum(open_df, close_df) * 0.988
    vol_df = pd.DataFrame(vol_data, index=dates)
    return open_df, high_df, low_df, close_df, vol_df


def test_v22_strict_zero_lookahead_causality():
    """Violently mutating future OHLCV bars `> cutoff` (including 511010.SH) must never alter signals `<= cutoff`."""
    open_df, high_df, low_df, close_df, vol_df = _make_synthetic_ohlcv_panels(170)
    strat = AHStructuralAlphaStrategy(StrategyConfig())

    p_orig = compute_factor_panels(high_df, low_df, close_df, vol_df=vol_df, open_df=open_df)
    w_orig = strat.generate_historical_weights(
        high_df, low_df, close_df, reference_capital_cny=200_000.0, fx_hkdcny=0.853, vol_df=vol_df, open_df=open_df
    )

    cutoff = 115
    open_shk = open_df.copy()
    high_shk = high_df.copy()
    low_shk = low_df.copy()
    close_shk = close_df.copy()
    vol_shk = vol_df.copy()

    # Corrupt future equity & sovereign bond trajectories after `cutoff`
    open_shk.iloc[cutoff + 1 :] *= 0.18
    high_shk.iloc[cutoff + 1 :] *= 0.22
    low_shk.iloc[cutoff + 1 :] *= 0.12
    close_shk.iloc[cutoff + 1 :] *= 0.15
    close_shk.iloc[cutoff + 1 :, close_shk.columns.get_loc(DEFENSIVE_BOND_SYMBOL)] *= 8.0
    vol_shk.iloc[cutoff + 1 :] *= 40.0

    p_shk = compute_factor_panels(high_shk, low_shk, close_shk, vol_df=vol_shk, open_df=open_shk)
    w_shk = strat.generate_historical_weights(
        high_shk, low_shk, close_shk, reference_capital_cny=200_000.0, fx_hkdcny=0.853, vol_df=vol_shk, open_df=open_shk
    )

    pd.testing.assert_series_equal(p_orig["bond_score"].iloc[: cutoff + 1], p_shk["bond_score"].iloc[: cutoff + 1])
    pd.testing.assert_frame_equal(w_orig.iloc[: cutoff + 1], w_shk.iloc[: cutoff + 1])

    snap_orig = compute_factor_snapshot(
        high_df.iloc[: cutoff + 1],
        low_df.iloc[: cutoff + 1],
        close_df.iloc[: cutoff + 1],
        as_of_idx=-1,
        vol_df=vol_df.iloc[: cutoff + 1],
        open_df=open_df.iloc[: cutoff + 1],
    )
    snap_full_at_cut = compute_factor_snapshot(
        high_shk,
        low_shk,
        close_shk,
        as_of_idx=cutoff,
        vol_df=vol_shk,
        open_df=open_shk,
    )
    assert snap_orig.to_dict() == snap_full_at_cut.to_dict()


def test_stop_proximity_guard_bond_hurdle_and_rebalance_hysteresis():
    """Verify pre-entry Chandelier stop cushion, 511010.SH opportunity-cost hurdle, and non-exit notional hysteresis."""
    # 1. Pre-entry stale Chandelier stop proximity guard: 0.4 ATR cushion rejected for fresh entry, allowed for incumbent
    qual_cliff, sc_cliff = score_single_asset(
        "600036.SH",
        close_v=40.4,
        ma20_v=39.8,
        ma50_v=38.5,
        r10=0.04,
        r20=0.06,
        r60=0.10,
        v20=0.18,
        v60=0.18,
        eff_v=0.45,
        rsi_v=58.0,
        is_incumbent=False,
        atr_v=1.0,
        chand_stop_v=40.0,  # Only 0.40 * ATR above stop (< 1.0 * ATR)!
        min_entry_stop_atr=1.0,
    )
    assert sc_cliff > 0.30
    assert qual_cliff is False

    qual_safe, _ = score_single_asset(
        "600036.SH",
        close_v=41.2,
        ma20_v=39.8,
        ma50_v=38.5,
        r10=0.04,
        r20=0.06,
        r60=0.10,
        v20=0.18,
        v60=0.18,
        eff_v=0.45,
        rsi_v=58.0,
        is_incumbent=False,
        atr_v=1.0,
        chand_stop_v=40.0,  # 1.20 * ATR above stop (>= 1.0 * ATR) -> qualified!
        min_entry_stop_atr=1.0,
    )
    assert qual_safe is True

    # 2. Defensive Bond Opportunity-Cost & Bear-Breadth Dynamic Hurdle
    bull_h, _ = compute_defensive_hurdles(breadth_0_to_1=0.65, bond_score=0.0)
    bear_bond_h, bear_inc_h = compute_defensive_hurdles(breadth_0_to_1=0.22, bond_score=0.80)
    assert bull_h == 0.10
    assert bear_bond_h > 0.35
    assert bear_inc_h > 0.05

    # 3. Live-fee hysteresis in `build_live_rebalance_plan`: suppresses small partial trim, executes full exit
    open_df, high_df, low_df, close_df, vol_df = _make_synthetic_ohlcv_panels(120)
    strat = AHStructuralAlphaStrategy(StrategyConfig())
    live_px = {s: float(close_df.iloc[-1][s]) for s in close_df.columns}
    base_plan = strat.build_live_rebalance_plan(
        high_df,
        low_df,
        close_df,
        live_prices=live_px,
        current_positions={},
        available_sellable_qty={},
        portfolio_equity_cny=200_000.0,
        fx_hkdcny=0.853,
        vol_df=vol_df,
        open_df=open_df,
    )
    chosen_off = [s for s, w in base_plan.target_weights.items() if s != DEFENSIVE_BOND_SYMBOL and w > 0.12]
    assert len(chosen_off) >= 1
    top_sym = chosen_off[0]
    top_leg = next(o for o in base_plan.orders if o.symbol == top_sym and o.side == "BUY")

    # Holding slightly different quantity (+5% weight drift, < 8% partial band & < ¥20k notional) -> 0 micro-trim orders!
    lot = UNIVERSE[[u.symbol for u in UNIVERSE].index(top_sym)].lot_size
    slightly_over_qty = top_leg.target_qty + lot
    hold_plan = strat.build_live_rebalance_plan(
        high_df,
        low_df,
        close_df,
        live_prices=live_px,
        current_positions={top_sym: slightly_over_qty},
        available_sellable_qty={top_sym: slightly_over_qty},
        portfolio_equity_cny=200_000.0,
        fx_hkdcny=0.853,
        vol_df=vol_df,
        open_df=open_df,
    )
    assert all(o.symbol != top_sym for o in hold_plan.orders)

    # Full exit (when symbol is in stop cooldown -> target_weight == 0) MUST execute immediately even for 1 small lot!
    exit_plan = strat.build_live_rebalance_plan(
        high_df,
        low_df,
        close_df,
        live_prices=live_px,
        current_positions={top_sym: lot},
        available_sellable_qty={top_sym: lot},
        portfolio_equity_cny=200_000.0,
        fx_hkdcny=0.853,
        vol_df=vol_df,
        cooldown_symbols={top_sym},
        open_df=open_df,
    )
    sell_exits = [o for o in exit_plan.orders if o.symbol == top_sym and o.side == "SELL"]
    assert len(sell_exits) == 1 and sell_exits[0].target_qty == 0


def test_engine_a_v22_hard_pareto_gates_and_15_point_plateau_under_live_hk15_fees(tmp_path: Path):
    """
    Verify EVERY hard Pareto acceptance gate of `Engine A v2.2` under strict live `hk_platform_fee_hkd = 15.0`
    plus `walkforward_90d >= 0.0%` and 15-point parameter perturbation plateau (`>= 90%` pass rate).
    """
    rep = run_empirical_3yr_suite(output_dir=tmp_path)
    assert rep["hk_platform_fee_hkd"] == HK_LIVE_PLATFORM_FEE_HKD == 15.0

    alpha = next(s for s in rep["strategies"] if s["id"] == "AH_Structural_Alpha")
    m_3yr = alpha["full_3yr"]
    m_is = alpha["in_sample_24_25H1"]
    m_oos = alpha["out_of_sample_25H2_26"]

    # Hard Pareto Acceptance Gates (strictly beating BOTH HK$15 baseline AND old HK$0 baseline!)
    assert m_3yr["total_return_pct"] > 95.0
    assert m_3yr["sharpe"] > 1.74
    assert m_3yr["sortino"] > 2.70
    assert m_3yr["max_drawdown_pct"] > -10.0
    assert m_3yr["calmar"] > 2.55
    assert m_is["sharpe"] > 1.43
    assert m_oos["sharpe"] > 1.93
    assert alpha["year_2024_pct"] >= 20.5
    assert alpha["year_2025_pct"] >= 40.5
    assert alpha["year_2026_pct"] >= 15.5
    assert alpha["trade_count_3yr"] < 460

    # 90-day Walk-Forward Shadow Account (`PaperTradingDaemon.bootstrap_walkforward_account`)
    daemon = PaperTradingDaemon(db_path=tmp_path / "wf.db", runtime_dir=tmp_path / "rt")
    wf_summary = daemon.bootstrap_walkforward_account(lookback_sessions=90, force=True)
    assert wf_summary["total_return_pct"] >= 0.0
    assert wf_summary["max_drawdown_pct"] > -3.5

    # 15-Point Parameter Perturbation Neighborhood Anti-Overfitting Plateau Proof
    prov = MarketDataProvider()
    open_df, high_df, low_df, close_df, vol_df, traded_df = prov.load_universe_panels("2023-01-01")
    fx = prov.fetch_fx_hkdcny()
    base_cfg = StrategyConfig()

    perturbed_configs = [
        replace(base_cfg, min_entry_stop_atr=0.85),
        replace(base_cfg, min_entry_stop_atr=1.15),
        replace(base_cfg, bond_hurdle_weight=0.12),
        replace(base_cfg, bond_hurdle_weight=0.18),
        replace(base_cfg, bear_hurdle_weight=0.48),
        replace(base_cfg, bear_hurdle_weight=0.62),
        replace(base_cfg, bear_breadth_pivot=0.47),
        replace(base_cfg, bear_breadth_pivot=0.53),
        replace(base_cfg, bear_breadth_slot_cut=0.39),
        replace(base_cfg, bear_breadth_slot_cut=0.44),
        replace(base_cfg, partial_rebalance_band=0.07),
        replace(base_cfg, partial_rebalance_band=0.09),
        replace(base_cfg, min_trade_notional_cny=17_500.0),
        replace(base_cfg, min_trade_notional_cny=21_500.0),
        replace(base_cfg, cmf_score_weight=0.14),
    ]
    assert len(perturbed_configs) == 15

    passed_cnt = 0
    for p_cfg in perturbed_configs:
        w_p = AHStructuralAlphaStrategy(p_cfg).generate_historical_weights(
            high_df, low_df, close_df, reference_capital_cny=200_000.0, fx_hkdcny=fx, vol_df=vol_df, open_df=open_df
        )
        nav_p, _ = simulate_weight_schedule(
            w_p,
            open_df,
            close_df,
            traded_df,
            initial_capital_cny=200_000.0,
            fx_hkdcny=fx,
            rebalance_band=p_cfg.rebalance_band,
            hk_platform_fee_hkd=HK_LIVE_PLATFORM_FEE_HKD,
            partial_rebalance_band=p_cfg.partial_rebalance_band,
            min_trade_notional_cny=p_cfg.min_trade_notional_cny,
            bond_sweep_min_lots=p_cfg.bond_sweep_min_lots,
        )
        m_p = compute_performance_metrics(nav_p, "2024-01-01", "2026-12-31")
        if m_p["total_return_pct"] > 88.8 and m_p["sharpe"] > 1.65:
            passed_cnt += 1

    assert passed_cnt / len(perturbed_configs) >= 0.90
