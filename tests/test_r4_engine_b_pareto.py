"""
Round-4 Institutional Audit & Hard Pareto Verification Suite for `Engine B v2.3` (`AH-HF-BiDir-T0-Alpha v2.3`):
1. Pre-entry stale `rhi_54h` cliff-whipsaw elimination + post-entry peak-anchored causal profit-ratchet T+0 trailing stop,
   with live/backtest/walk-forward parity across `compute_hf_chandelier_stops`, `build_live_hf_plan`,
   `simulate_3yr_hourly_backtest`, and `PaperTradingDaemon.bootstrap_hf_walkforward_account`.
2. Strict zero-lookahead causality proof across all `v2.3` hourly features and candidate qualification decisions.
3. Multi-scale macro trend alignment (`mom_slow >= -5%`), asymmetric `-2x/+2x` anti-climax blow-off guard, and
   Bear `-2x` positive-CMF institutional accumulation filter.
4. Full-cycle Hard Pareto Acceptance Gates under strict live HKEx friction (`HK$15/order` platform fee + `3.5~8.0 bps`
   tiered slippage) plus 90-session `hf_walkforward_90d` positive turnaround (`> +2.0%`, `MaxDD > -8.0%`).
5. 15-point hyperparameter & lookback-window perturbation plateau check (`>= 90%` beating `v2.2` Return & Sharpe).
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from ah_quant.backtest.engine import compute_performance_metrics
from ah_quant.data.market_data import MarketDataProvider
from ah_quant.runner.paper_daemon import PaperTradingDaemon
from ah_quant.strategy.intraday_hf_t0 import (
    AHIntradayMacroT0Strategy,
    HFStrategyConfig,
    HF_T0_UNIVERSE,
    compute_hf_chandelier_stops,
    compute_post_entry_stop_price,
)


def test_r4_pre_entry_stale_stop_cliff_fix_and_post_entry_profit_ratchet():
    """
    Verify:
    1. Fresh entries sitting right on top of a stale pre-entry 54h Chandelier stop cliff (e.g. `2.023` vs `2.017`,
       `< 0.40 * ATR` breathing room) are rejected before entry.
    2. Newly opened positions anchor their trailing stop strictly to post-entry highs (never a stale pre-entry spike),
       ratchet monotonically upward, and progressively tighten ATR distance on parabolic `+18% -> +48%` surges.
    """
    assert len(HF_T0_UNIVERSE) == 7
    cfg = HFStrategyConfig()
    strat = AHIntradayMacroT0Strategy(cfg)

    # 1. Reproduce Dec 2026 `7500.HK` cliff-edge setup: price=2.023, pre_entry_stop=2.017, atr=0.025 (only 0.24 ATR cushion!)
    qual_cliff, _ = strat._qualifies_candidate(
        is_bear=True,
        is_held=False,
        in_cooldown=False,
        above_stop=True,
        score=0.22,
        mom_mid=0.12,
        price=2.023,
        ema_mid=1.96,
        ema_slow=1.94,
        trend_r2=0.35,
        cmf=0.08,
        rsi=46.0,
        mom_fast=0.05,
        mom_slow=0.06,
        pre_entry_stop=2.017,
        atr=0.025,
    )
    assert qual_cliff is False, "Fresh entry sitting only 0.24 ATR above pre-entry stop cliff must be rejected!"

    # When short-term fast slope is negative (`mom_fast <= 0`), require even wider `pullback_atr_cushion` (1.50 ATR)
    qual_pullback, _ = strat._qualifies_candidate(
        is_bear=True,
        is_held=False,
        in_cooldown=False,
        above_stop=True,
        score=0.22,
        mom_mid=0.15,
        price=2.040,  # +0.92 ATR above stop (< 1.50 ATR pullback cushion)
        ema_mid=1.96,
        ema_slow=1.94,
        trend_r2=0.38,
        cmf=0.06,
        rsi=48.0,
        mom_fast=-0.02,
        mom_slow=0.08,
        pre_entry_stop=2.017,
        atr=0.025,
    )
    assert qual_pullback is False

    # Healthy entry with aligned momentum and ample ATR breathing room qualifies cleanly
    qual_healthy, _ = strat._qualifies_candidate(
        is_bear=True,
        is_held=False,
        in_cooldown=False,
        above_stop=True,
        score=0.22,
        mom_mid=0.12,
        price=2.060,  # +1.72 ATR above stop
        ema_mid=1.96,
        ema_slow=1.94,
        trend_r2=0.35,
        cmf=0.08,
        rsi=54.0,
        mom_fast=0.08,
        mom_slow=0.06,
        pre_entry_stop=2.017,
        atr=0.025,
    )
    assert qual_healthy is True

    # 2. Post-entry trailing stop anchors to `entry_price_hkd` (never pre-entry 2.18 spike) and ratchets tighter on +35% surge
    st_at_entry = compute_post_entry_stop_price(
        cfg,
        is_bear=False,
        entry_price_hkd=10.0,
        peak_since_entry_hkd=10.0,
        recent_high_54h_since_entry_hkd=10.0,
        atr_hkd=0.20,
    )
    assert abs(st_at_entry - (10.0 - cfg.atr_stop_multiplier * 0.20)) < 1e-9

    # After a +38% parabolic surge (10.0 -> 13.8), profit ratchet tightens ATR distance strictly closer than base `k * ATR`
    st_parabolic = compute_post_entry_stop_price(
        cfg,
        is_bear=False,
        entry_price_hkd=10.0,
        peak_since_entry_hkd=13.8,
        recent_high_54h_since_entry_hkd=13.8,
        atr_hkd=0.20,
        prev_stop_hkd=st_at_entry,
    )
    unratcheted = 13.8 - cfg.atr_stop_multiplier * 0.20
    assert st_parabolic > unratcheted + 0.45, f"Expected profit-ratchet tightening > unratcheted ({st_parabolic} vs {unratcheted})"

    # Monotonicity guarantee: even if ATR widens later, trailing stop never moves down
    st_after_vol_spike = compute_post_entry_stop_price(
        cfg,
        is_bear=False,
        entry_price_hkd=10.0,
        peak_since_entry_hkd=13.8,
        recent_high_54h_since_entry_hkd=13.6,
        atr_hkd=0.60,
        prev_stop_hkd=st_parabolic,
    )
    assert st_after_vol_spike == st_parabolic

    # Live helper parity: `compute_hf_chandelier_stops` & `build_live_hf_plan` honor `entry_prices_hkd` / `peak_prices_hkd`
    prov = MarketDataProvider()
    stops_held = compute_hf_chandelier_stops(
        provider=prov,
        cfg=cfg,
        allow_live_topup=False,
        entry_prices_hkd={"7299.HK": 18.0},
        peak_prices_hkd={"7299.HK": 26.0},
    )
    plan_held = strat.build_live_hf_plan(
        current_positions={"7299.HK": 2000},
        entry_prices_hkd={"7299.HK": 18.0},
        peak_prices_hkd={"7299.HK": 26.0},
        provider=prov,
        allow_live_topup=False,
    )
    assert stops_held["7299.HK"] == plan_held.stop_prices_hkd["7299.HK"]


def test_r4_v23_features_and_qualification_strict_zero_lookahead():
    """Violently corrupting future bars `t+1..N` must have 0.0 effect on any `v2.3` feature or qualification at `<= t`."""
    rng = np.random.default_rng(20261227)
    n = 360
    idx = pd.date_range("2026-01-05 10:30:00", periods=n, freq="60min")
    px = 24.0 * np.exp(np.cumsum(rng.normal(0.0005, 0.011, n)))
    df1 = pd.DataFrame(
        {
            "open": px * (1.0 + rng.normal(0, 0.002, n)),
            "high": px * (1.0 + np.abs(rng.normal(0, 0.007, n))),
            "low": px * (1.0 - np.abs(rng.normal(0, 0.007, n))),
            "close": px,
            "volume": rng.uniform(100_000, 750_000, n),
        },
        index=idx,
    )
    cut = 235
    df2 = df1.copy()
    df2.iloc[cut + 1 :, df2.columns.get_loc("close")] *= 6.0
    df2.iloc[cut + 1 :, df2.columns.get_loc("high")] *= 7.5
    df2.iloc[cut + 1 :, df2.columns.get_loc("low")] *= 0.2
    df2.iloc[cut + 1 :, df2.columns.get_loc("volume")] *= 30.0

    strat = AHIntradayMacroT0Strategy()
    for is_b, sym in ((False, "7266.HK"), (True, "7552.HK")):
        f1 = strat.compute_symbol_features(df1, is_bear=is_b, symbol=sym)
        f2 = strat.compute_symbol_features(df2, is_bear=is_b, symbol=sym)
        for k in f1:
            np.testing.assert_allclose(
                f1[k].iloc[: cut + 1].to_numpy(),
                f2[k].iloc[: cut + 1].to_numpy(),
                rtol=1e-12,
                atol=1e-12,
            )
        q1, s1 = strat._qualifies_candidate(
            is_bear=is_b,
            is_held=False,
            in_cooldown=False,
            above_stop=float(f1["close"].iloc[cut]) >= float(f1["stop"].iloc[cut]),
            score=float(f1["score"].iloc[cut]),
            mom_mid=float(f1["mom_mid"].iloc[cut]),
            price=float(f1["close"].iloc[cut]),
            ema_mid=float(f1["ema_mid"].iloc[cut]),
            ema_slow=float(f1["ema_slow"].iloc[cut]),
            trend_r2=float(f1["er"].iloc[cut]),
            cmf=float(f1["cmf"].iloc[cut]),
            rsi=float(f1["rsi"].iloc[cut]),
            mom_fast=float(f1["mom_fast"].iloc[cut]),
            mom_slow=float(f1["mom_slow"].iloc[cut]),
            pre_entry_stop=float(f1["stop"].iloc[cut]),
            atr=float(f1["atr"].iloc[cut]),
        )
        q2, s2 = strat._qualifies_candidate(
            is_bear=is_b,
            is_held=False,
            in_cooldown=False,
            above_stop=float(f2["close"].iloc[cut]) >= float(f2["stop"].iloc[cut]),
            score=float(f2["score"].iloc[cut]),
            mom_mid=float(f2["mom_mid"].iloc[cut]),
            price=float(f2["close"].iloc[cut]),
            ema_mid=float(f2["ema_mid"].iloc[cut]),
            ema_slow=float(f2["ema_slow"].iloc[cut]),
            trend_r2=float(f2["er"].iloc[cut]),
            cmf=float(f2["cmf"].iloc[cut]),
            rsi=float(f2["rsi"].iloc[cut]),
            mom_fast=float(f2["mom_fast"].iloc[cut]),
            mom_slow=float(f2["mom_slow"].iloc[cut]),
            pre_entry_stop=float(f2["stop"].iloc[cut]),
            atr=float(f2["atr"].iloc[cut]),
        )
        assert q1 == q2 and abs(s1 - s2) < 1e-12


def test_r4_multi_scale_macro_alignment_and_asymmetric_climax_guard():
    """
    Verify:
    - Counter-macro-trend fresh entries (`mom_slow < -0.05`) are blocked.
    - Panic climax chasing on `-2x` Bear ETFs (`mom_fast > 0.26`) or negative CMF (`cmf < 0.0`) is blocked for fresh
      entries, while already-held winning Bear trends continue running until their trailing stop triggers.
    """
    strat = AHIntradayMacroT0Strategy()
    base_kw = dict(
        in_cooldown=False,
        above_stop=True,
        score=0.25,
        mom_mid=0.18,
        price=2.80,
        ema_mid=2.45,
        ema_slow=2.35,
        trend_r2=0.45,
        cmf=0.10,
        rsi=62.0,
        pre_entry_stop=2.55,
        atr=0.05,
    )
    # 1. Shorting a strong macro bull market (`mom_slow = -0.14 < -0.05`) -> rejected
    assert strat._qualifies_candidate(is_bear=True, is_held=False, mom_fast=0.12, mom_slow=-0.14, **base_kw)[0] is False
    # 2. Chasing a -2x Bear panic blow-off climax (`mom_fast = +0.34 > 0.26`) on fresh entry -> rejected
    assert strat._qualifies_candidate(is_bear=True, is_held=False, mom_fast=0.34, mom_slow=0.10, **base_kw)[0] is False
    # 3. Already-held -2x Bear winner during the same +34% surge (`is_held=True`) -> kept so winners ride!
    assert strat._qualifies_candidate(is_bear=True, is_held=True, mom_fast=0.34, mom_slow=0.10, **base_kw)[0] is True
    # 4. Bear -2x under volume distribution (`cmf = -0.03 < 0.0`) -> rejected
    bad_cmf_kw = {**base_kw, "cmf": -0.03}
    assert strat._qualifies_candidate(is_bear=True, is_held=False, mom_fast=0.12, mom_slow=0.10, **bad_cmf_kw)[0] is False


def test_r4_engine_b_v23_hard_pareto_gates_and_wf90_turnaround(tmp_path: Path):
    """
    Verify `Engine B v2.3` simultaneously beats `Engine B v1` and `Engine B v2.2` across EVERY metric under strict
    live HKEx fees (`HK$15/order` platform fee + `3.5~8.0 bps` tiered slippage) AND turns `hf_walkforward_90d`
    solidly positive (`> +2.0%`, `MaxDD > -8.0%`).
    """
    prov = MarketDataProvider()
    fx = prov.fetch_fx_hkdcny()
    strat = AHIntradayMacroT0Strategy(HFStrategyConfig())
    nav_b, trades_b = strat.simulate_3yr_hourly_backtest(200_000.0, fx_hkdcny=fx, provider=prov)

    m_3yr = compute_performance_metrics(nav_b, "2024-01-01", "2026-12-31")
    m_is = compute_performance_metrics(nav_b, "2024-01-01", "2025-06-30")
    m_oos = compute_performance_metrics(nav_b, "2025-07-01", "2026-12-31")
    m_24 = compute_performance_metrics(nav_b, "2024-01-01", "2024-12-31")
    m_25 = compute_performance_metrics(nav_b, "2025-01-01", "2025-12-31")
    m_26 = compute_performance_metrics(nav_b, "2026-01-01", "2026-12-31")
    trades_3yr = [t for t in trades_b if t["date"] >= "2024-01-01"]

    # Hard Pareto Gates vs v1 (+81.1% / Sh 0.98 / DD -16.7%) & v2.2 (+104.97% / Sh 1.353 / DD -12.47%)
    assert m_3yr["total_return_pct"] > 115.0
    assert m_3yr["sharpe"] > 1.58
    assert m_3yr["sortino"] > 2.40
    assert m_3yr["max_drawdown_pct"] > -10.5
    assert m_3yr["calmar"] > 2.80
    assert len(trades_3yr) < 294

    # Strict IS & OOS dominance over v2.2
    assert m_is["sharpe"] > 1.20
    assert m_is["total_return_pct"] > 27.50
    assert m_oos["sharpe"] > 1.92
    assert m_oos["total_return_pct"] > 60.90
    assert m_oos["max_drawdown_pct"] > -10.39

    # All 3 calendar years strictly improved vs v2.2 (2024: +9.91%, 2025: +43.40%, 2026: +33.53%)
    assert m_24["total_return_pct"] > 16.0
    assert m_25["total_return_pct"] >= 44.0
    assert m_26["total_return_pct"] >= 34.0

    # 90-session `hf_walkforward_90d` turnaround verification (vs v2.2's -1.30% / MaxDD -10.22%)
    daemon = PaperTradingDaemon(db_path=tmp_path / "wf90.db", runtime_dir=tmp_path / "rt")
    wf_summary = daemon.bootstrap_hf_walkforward_account(lookback_sessions=90, force=True)
    assert wf_summary["total_return_pct"] > 2.0
    assert wf_summary["max_drawdown_pct"] > -8.0

    # Confirm zero same-day BUY -> stop-loss SELL whipsaws in `hf_walkforward_90d`
    wf_orders = list(reversed(daemon.hf_wf_broker.get_orders(limit=200)))
    last_buy_date: dict[str, str] = {}
    for o in wf_orders:
        if o["side"] == "BUY":
            last_buy_date[o["symbol"]] = o["trade_date"]
        elif o["side"] == "SELL" and "止损" in str(o.get("reason", "")):
            assert last_buy_date.get(o["symbol"]) != o["trade_date"], f"Same-day stop whipsaw detected: {o}"


def test_r4_15_point_parameter_perturbation_plateau_anti_overfitting():
    """
    Prove `Engine B v2.3` sits on a broad, smooth structural plateau: across 15 independent perturbations
    spanning lookback horizons, stop multipliers, entry cushions, profit ratchets, climax thresholds, and vol targets,
    >= 90% simultaneously beat `Engine B v2.2` (`+104.97%` Return & `1.353` Sharpe).
    """
    prov = MarketDataProvider()
    fx = prov.fetch_fx_hkdcny()
    base = HFStrategyConfig()
    grid = [
        replace(base, fast_hours=54),
        replace(base, fast_hours=66),
        replace(base, mid_hours=132),
        replace(base, mid_hours=156),
        replace(base, slow_hours=264),
        replace(base, slow_hours=312),
        replace(base, atr_stop_multiplier=6.5),
        replace(base, atr_stop_multiplier=7.1),
        replace(base, entry_atr_cushion=0.25),
        replace(base, entry_atr_cushion=0.55),
        replace(base, profit_ratchet_start_gain=0.15),
        replace(base, profit_ratchet_start_gain=0.21),
        replace(base, bear_max_fast_mom=0.24),
        replace(base, bear_max_fast_mom=0.28),
        replace(base, target_annual_vol=0.205),
    ]
    assert len(grid) == 15
    beating_v22 = 0
    for cfg_i in grid:
        nav_i, _ = AHIntradayMacroT0Strategy(cfg_i).simulate_3yr_hourly_backtest(200_000.0, fx_hkdcny=fx, provider=prov)
        m_i = compute_performance_metrics(nav_i, "2024-01-01", "2026-12-31")
        if m_i["total_return_pct"] > 104.97 and m_i["sharpe"] > 1.353:
            beating_v22 += 1
    assert beating_v22 / len(grid) >= 0.90, f"Plateau stability failed: only {beating_v22}/15 beat v2.2"
