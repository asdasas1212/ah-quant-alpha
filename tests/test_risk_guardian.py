"""Industrial unit tests for Independent Pre-Trade Risk Guardian & Ex-Ante VaR/CVaR Engine."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ah_quant.risk.guardian import PreTradeRiskGuardian, RiskLimits, compute_portfolio_risk_report


def test_sequential_cash_cap_prevents_negative_margin():
    guardian = PreTradeRiskGuardian(RiskLimits(min_cash_reserve_ratio=0.01, fee_buffer_ratio=0.003))
    # Total proposed notional = 270k + 291.7k + 247.5k + 205.4k = 1,014.7k > 1,000k available cash!
    proposed = [
        {"symbol": "3968.HK", "price": 54.0, "lot_size": 500, "qty": 5000, "is_cash_anchor": False},
        {"symbol": "3110.HK", "price": 29.62, "lot_size": 50, "qty": 9850, "is_cash_anchor": False},
        {"symbol": "2822.HK", "price": 13.03, "lot_size": 200, "qty": 19000, "is_cash_anchor": False},
        {"symbol": "3053.HK", "price": 1201.4, "lot_size": 1, "qty": 171, "is_cash_anchor": True},
    ]
    approved = guardian.enforce_sequential_cash_cap(proposed, available_cash=1_000_000.0, total_equity=1_000_000.0)
    assert len(approved) == 4
    total_spent = sum(x["qty"] * x["price"] * 1.003 for x in approved)
    # Must leave at least 1% reserve (<= 990,000 spent) and trim 3053.HK automatically!
    assert total_spent <= 990_000.0 + 1e-6
    anchor = next(x for x in approved if x["symbol"] == "3053.HK")
    assert anchor["qty"] < 171
    assert anchor["risk_adjusted"] is True


def test_circuit_breaker_and_drawdown_governor():
    guardian = PreTradeRiskGuardian()
    m_normal, _ = guardian.risk_budget_multiplier(current_drawdown_pct=-3.2, daily_return_pct=-0.8)
    assert m_normal == 1.0

    m_tier1, _ = guardian.risk_budget_multiplier(current_drawdown_pct=-8.5, daily_return_pct=-0.5)
    assert m_tier1 == 0.70

    m_tier2, _ = guardian.risk_budget_multiplier(current_drawdown_pct=-12.8, daily_return_pct=-0.5)
    assert m_tier2 == 0.45

    m_halt, _ = guardian.risk_budget_multiplier(current_drawdown_pct=-4.0, daily_return_pct=-2.65)
    assert m_halt == 0.0


def test_ex_ante_var_cvar_and_correlation_matrix():
    rng = np.random.default_rng(7)
    dates = pd.bdate_range("2026-09-01", periods=80)
    syms = ["600036.SH", "600519.SH", "512890.SH", "511010.SH", "510300.SH", "02800.HK"]
    prices = {
        s: 100.0 * np.cumprod(1.0 + rng.normal(0.0005, 0.002 if s == "511010.SH" else 0.014, size=80))
        for s in syms
    }
    close_df = pd.DataFrame(prices, index=dates)
    alloc = [
        {"symbol": "3968.HK", "chart_symbol": "600036.SH", "name": "招商银行", "category": "DIVIDEND", "weight_pct": 28.0},
        {"symbol": "2822.HK", "chart_symbol": "600519.SH", "name": "贵州茅台", "category": "BLUECHIP", "weight_pct": 25.0},
        {"symbol": "3110.HK", "chart_symbol": "512890.SH", "name": "红利低波", "category": "DIVIDEND", "weight_pct": 27.0},
        {"symbol": "3053.HK", "chart_symbol": "511010.SH", "name": "国债ETF", "category": "BOND", "weight_pct": 18.0},
    ]
    rep = compute_portfolio_risk_report(
        close_df=close_df,
        allocation=alloc,
        total_equity_cny=1_000_000.0,
        daily_return_pct=0.25,
        max_drawdown_pct=-3.1,
        free_cash_cny=20_000.0,
    )
    assert rep["ex_ante_vol_pct"] > 0.0
    assert rep["cvar_95_1d_pct"] >= rep["var_95_1d_pct"] >= 0.0
    assert rep["diversification_ratio"] >= 1.0
    mat = rep["correlation_matrix"]["matrix"]
    assert len(mat) == 4
    for i in range(4):
        assert mat[i][i] == 1.0
    assert all(g["passed"] for g in rep["gates"])
