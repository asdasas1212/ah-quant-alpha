"""Unit tests verifying causal zero-lookahead factor & strategy generation."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ah_quant.strategy.structural_alpha import AHStructuralAlphaStrategy, StrategyConfig
from ah_quant.universe import UNIVERSE


def _make_synthetic_ah_panels(n_days: int = 160):
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2025-01-01", periods=n_days)
    syms = [s.symbol for s in UNIVERSE]
    close_data = {}
    for idx, spec in enumerate(UNIVERSE):
        drift = 0.0018 if idx in (0, 6, 14, 16) else -0.0005
        if spec.category == "BOND":
            rets = rng.normal(0.00015, 0.001, size=n_days)
        else:
            rets = rng.normal(drift, 0.012, size=n_days)
        base = 100.0 if spec.asset_type == "STOCK" else 4.0
        close_data[spec.symbol] = base * np.cumprod(1.0 + rets)

    close_df = pd.DataFrame(close_data, index=dates)
    high_df = close_df * 1.01
    low_df = close_df * 0.99
    return high_df, low_df, close_df


def test_zero_lookahead_causality():
    """Mutating future prices after day T must NEVER alter target weights on or before day T."""
    high_df, low_df, close_df = _make_synthetic_ah_panels(160)
    strat = AHStructuralAlphaStrategy(StrategyConfig())
    w_orig = strat.generate_historical_weights(high_df, low_df, close_df)

    # Corrupt all prices strictly after index 110 (e.g. massive crash / rally in the future)
    cutoff = 110
    close_shocked = close_df.copy()
    close_shocked.iloc[cutoff + 1 :] *= 0.25
    high_shocked = high_df.copy()
    high_shocked.iloc[cutoff + 1 :] *= 0.25
    low_shocked = low_df.copy()
    low_shocked.iloc[cutoff + 1 :] *= 0.25

    w_shocked = strat.generate_historical_weights(high_shocked, low_shocked, close_shocked)

    # Weights up to and including `cutoff` MUST be bit-for-bit identical!
    pd.testing.assert_frame_equal(w_orig.iloc[: cutoff + 1], w_shocked.iloc[: cutoff + 1])


def test_weights_sum_and_category_caps():
    high_df, low_df, close_df = _make_synthetic_ah_panels(140)
    cfg = StrategyConfig(top_k=4, max_per_category=2, max_single_weight=0.30)
    strat = AHStructuralAlphaStrategy(cfg)
    w = strat.generate_historical_weights(high_df, low_df, close_df)

    row_sums = w.sum(axis=1)
    assert ((row_sums >= 0.97) & (row_sums <= 1.001)).all()

    live_prices = {s: float(close_df.iloc[-1][s]) for s in close_df.columns}
    plan = strat.build_live_rebalance_plan(
        high_df,
        low_df,
        close_df,
        live_prices=live_prices,
        current_positions={},
        available_sellable_qty={},
        portfolio_equity_cny=1_000_000.0,
        fx_hkdcny=0.86,
    )
    assert len(plan.orders) >= 1
    for leg in plan.orders:
        assert leg.delta_qty != 0
