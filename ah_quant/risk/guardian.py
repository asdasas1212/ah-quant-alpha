"""
Industrial-Grade Independent Risk Management Layer (`ah_quant/risk/guardian.py`).

Separates Alpha Signal Generation from Hard Risk Enforcement & Ex-Ante Portfolio Risk Analytics:
1. `PreTradeRiskGuardian`:
   - Zero-Margin Sequential Cash Cap (guarantees total order notional + fee buffer <= available cash)
   - Single-Position Notional Cap (<= 32% of portfolio equity)
   - Single-Sector Concentration Cap (<= 62% of portfolio equity, excluding BOND/CASH)
   - Intraday Loss Circuit Breaker (-2.5% daily drawdown halts new risk entries)
   - Convex Drawdown De-Leveraging Curve (scales risk budget down smoothly if drawdown deepens)
2. `compute_portfolio_risk_report`:
   - Ex-ante covariance-matrix portfolio volatility `sqrt(w^T Sigma w)` (60-day realized covariance)
   - 1-Day 95% & 99% Historical Value-at-Risk (VaR) and 95% Conditional VaR (Expected Shortfall)
   - Portfolio Beta (`beta`) to 50% CSI300 + 50% HSI benchmark
   - Diversification Benefit Ratio & Pairwise Correlation Matrix across active holdings
3. `append_audit_event`:
   - Immutable JSONL operational audit log (`data/runtime/audit_trail.jsonl`)
"""
from __future__ import annotations

import datetime as dt
import json
import math
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from ah_quant.universe import ASSET_BY_SYMBOL, DEFENSIVE_BOND_SYMBOL

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
AUDIT_LOG_PATH = PROJECT_ROOT / "data" / "runtime" / "audit_trail.jsonl"


@dataclass(frozen=True)
class RiskLimits:
    max_single_weight: float = 0.32
    max_sector_weight: float = 0.62
    max_daily_loss_pct: float = -2.50
    delever_dd_tier1_pct: float = -8.00
    delever_dd_tier2_pct: float = -12.00
    min_cash_reserve_ratio: float = 0.010  # Keep >= 1.0% cash cushion for fees & price ticks
    fee_buffer_ratio: float = 0.0030       # 30 bps fee+slippage reservation on buy orders


@dataclass
class RiskGateStatus:
    code: str
    name: str
    passed: bool
    detail: str

    def to_dict(self) -> dict:
        return asdict(self)


def append_audit_event(event_type: str, payload: dict, log_path: Optional[Path] = None) -> None:
    target = Path(log_path) if log_path else AUDIT_LOG_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "ts": dt.datetime.now().isoformat(timespec="seconds"),
        "event": event_type,
        **payload,
    }
    with open(target, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


class PreTradeRiskGuardian:
    def __init__(self, limits: Optional[RiskLimits] = None):
        self.limits = limits or RiskLimits()

    def risk_budget_multiplier(self, current_drawdown_pct: float, daily_return_pct: float) -> Tuple[float, str]:
        """Compute dynamic risk scaling multiplier under intraday circuit breaker & drawdown tiers."""
        if daily_return_pct <= self.limits.max_daily_loss_pct:
            return 0.0, f"触发日内熔断 ({daily_return_pct:.2f}% <= {self.limits.max_daily_loss_pct:.2f}%)"
        if current_drawdown_pct <= self.limits.delever_dd_tier2_pct:
            return 0.45, f"二级回撤降仓保护 (DD {current_drawdown_pct:.2f}%)"
        if current_drawdown_pct <= self.limits.delever_dd_tier1_pct:
            return 0.70, f"一级回撤降仓保护 (DD {current_drawdown_pct:.2f}%)"
        return 1.0, "正常全额风险预算"

    def enforce_sequential_cash_cap(
        self,
        proposed_buys: List[dict],
        available_cash: float,
        total_equity: float,
        current_symbol_notional: Optional[Dict[str, float]] = None,
        current_sector_notional: Optional[Dict[str, float]] = None,
        daily_return_pct: float = 0.0,
        current_drawdown_pct: float = 0.0,
    ) -> List[dict]:
        """
        Enforce strict zero-margin sequential cash allocation + cumulative single-name (<=32%),
        cumulative sector (<=62%), intraday circuit-breaker (-2.5%), and drawdown governor caps.
        """
        risk_mult, _note = self.risk_budget_multiplier(current_drawdown_pct, daily_return_pct)
        min_reserve = max(0.0, total_equity * self.limits.min_cash_reserve_ratio)
        spendable = max(0.0, available_cash - min_reserve)

        sym_held = dict(current_symbol_notional or {})
        sec_held = dict(current_sector_notional or {})

        # Sort alpha positions ahead of cash/bond parking leg
        ordered = sorted(proposed_buys, key=lambda x: (1 if x.get("is_cash_anchor") else 0, -x["qty"] * x["price"]))
        approved: List[dict] = []

        for item in ordered:
            is_anchor = bool(item.get("is_cash_anchor"))
            if not is_anchor and risk_mult <= 0.0:
                continue  # Intraday circuit breaker active: block all new risk entries

            px = float(item["price"])
            lot = int(item["lot_size"])
            raw_req_qty = int(item["qty"])
            req_qty = raw_req_qty if is_anchor else (int((raw_req_qty * risk_mult) // max(lot, 1)) * lot)
            if px <= 0 or lot <= 0 or req_qty < lot:
                continue

            sym_key = str(item.get("lp_symbol") or item.get("symbol") or "")
            raw_cat = item.get("category")
            if not raw_cat and sym_key in ASSET_BY_SYMBOL:
                raw_cat = ASSET_BY_SYMBOL[sym_key].category
            cat_key = str(raw_cat or "UNSPECIFIED").upper()
            existing_sym = float(sym_held.get(sym_key, 0.0))
            existing_sec = float(sec_held.get(cat_key, 0.0))

            if is_anchor:
                rem_single_notional = max(0.0, total_equity * 0.985 - existing_sym)
                rem_sector_notional = total_equity
            else:
                rem_single_notional = max(0.0, total_equity * self.limits.max_single_weight - existing_sym)
                rem_sector_notional = (
                    total_equity
                    if cat_key in ("BOND", "CASH", "UNSPECIFIED", "OTHER")
                    else max(0.0, total_equity * self.limits.max_sector_weight - existing_sec)
                )

            unit_cost_with_fee = px * lot * (1.0 + self.limits.fee_buffer_ratio)
            max_lots_by_cash = int(spendable // unit_cost_with_fee)
            max_lots_by_single = int(rem_single_notional // (px * lot))
            max_lots_by_sector = int(rem_sector_notional // (px * lot))
            req_lots = req_qty // lot

            final_lots = max(0, min(req_lots, max_lots_by_cash, max_lots_by_single, max_lots_by_sector))
            if final_lots > 0:
                final_qty = final_lots * lot
                notional = final_qty * px
                reserved = notional * (1.0 + self.limits.fee_buffer_ratio)
                spendable = max(0.0, spendable - reserved)
                if sym_key:
                    sym_held[sym_key] = existing_sym + notional
                if not is_anchor and cat_key not in ("BOND", "CASH"):
                    sec_held[cat_key] = existing_sec + notional
                out_item = dict(item)
                out_item["qty"] = final_qty
                out_item["risk_adjusted"] = final_qty != raw_req_qty
                approved.append(out_item)

        return approved

    def evaluate_gates(
        self,
        allocation: List[dict],
        daily_return_pct: float,
        max_drawdown_pct: float,
        free_cash_cny: float,
        total_equity_cny: float,
        broker_channel_verified: bool = True,
    ) -> List[RiskGateStatus]:
        non_cash = [a for a in allocation if a.get("category") not in ("BOND", "CASH")]
        max_single = max((float(a.get("weight_pct", 0.0)) for a in non_cash), default=0.0)

        sec_totals: Dict[str, float] = {}
        for a in non_cash:
            cat = str(a.get("category", "OTHER"))
            sec_totals[cat] = sec_totals.get(cat, 0.0) + float(a.get("weight_pct", 0.0))
        max_sec = max(sec_totals.values(), default=0.0)
        top_sec_name = max(sec_totals.keys(), key=lambda k: sec_totals[k]) if sec_totals else "NONE"

        mult, dd_note = self.risk_budget_multiplier(max_drawdown_pct, daily_return_pct)
        return [
            RiskGateStatus(
                "ZERO_MARGIN_CASH",
                "零融资现金约束",
                free_cash_cny >= -1.0,
                f"预留 ¥{max(0.0, free_cash_cny):,.0f}",
            ),
            RiskGateStatus(
                "SINGLE_NAME_CAP",
                "单标的上限 ≤32%",
                max_single <= self.limits.max_single_weight * 100.0 + 0.5,
                f"最高 {max_single:.1f}%",
            ),
            RiskGateStatus(
                "SECTOR_CROWDING_CAP",
                "单赛道上限 ≤62%",
                max_sec <= self.limits.max_sector_weight * 100.0 + 0.5,
                f"{top_sec_name} {max_sec:.1f}%",
            ),
            RiskGateStatus(
                "INTRADAY_CIRCUIT_BREAKER",
                "日内熔断 -2.5%",
                daily_return_pct > self.limits.max_daily_loss_pct,
                f"当日 {daily_return_pct:+.2f}%",
            ),
            RiskGateStatus(
                "DRAWDOWN_GOVERNOR",
                "回撤动态守卫",
                mult >= 0.70,
                f"预算 {int(mult * 100)}%",
            ),
            RiskGateStatus(
                "PAPER_CHANNEL_ISOLATION",
                "实盘物理隔离锁",
                broker_channel_verified,
                "PAPER ONLY",
            ),
        ]


def compute_portfolio_risk_report(
    close_df: pd.DataFrame,
    allocation: List[dict],
    total_equity_cny: float,
    daily_return_pct: float,
    max_drawdown_pct: float,
    free_cash_cny: float,
    broker_channel_verified: bool = True,
    lookback_days: int = 60,
) -> dict:
    """
    Compute full institutional ex-ante portfolio risk report (VaR, CVaR, Volatility,
    Benchmark Beta, Diversification Ratio, Pairwise Correlation Matrix, and 6 Risk Gates).
    """
    guardian = PreTradeRiskGuardian()
    gates = guardian.evaluate_gates(
        allocation, daily_return_pct, max_drawdown_pct, free_cash_cny, total_equity_cny, broker_channel_verified
    )

    rets_df = close_df.pct_change().dropna().iloc[-lookback_days:]
    valid_items = [
        a for a in allocation
        if a.get("chart_symbol") in rets_df.columns and a.get("symbol") != "CASH" and float(a.get("weight_pct", 0.0)) > 0.1
    ]

    if not valid_items:
        return {
            "lookback_days": lookback_days,
            "ex_ante_vol_pct": 0.0,
            "var_95_1d_pct": 0.0,
            "var_95_1d_cny": 0.0,
            "cvar_95_1d_pct": 0.0,
            "cvar_95_1d_cny": 0.0,
            "var_99_1d_pct": 0.0,
            "beta_to_ah_bench": 0.0,
            "diversification_ratio": 1.0,
            "correlation_matrix": {"labels": [], "display_names": [], "matrix": []},
            "gates": [g.to_dict() for g in gates],
        }

    # Aggregate weights by canonical symbol in case two proxies map to same underlying
    w_by_canon: Dict[str, float] = {}
    disp_by_canon: Dict[str, str] = {}
    label_by_canon: Dict[str, str] = {}
    for a in valid_items:
        c_sym = a["chart_symbol"]
        w_by_canon[c_sym] = w_by_canon.get(c_sym, 0.0) + float(a["weight_pct"]) / 100.0
        label_by_canon[c_sym] = a["symbol"]
        spec = ASSET_BY_SYMBOL.get(c_sym)
        disp_by_canon[c_sym] = spec.name if spec else a["name"]

    syms = list(w_by_canon.keys())
    w_vec = np.array([w_by_canon[s] for s in syms], dtype=float)
    sub_rets = rets_df[syms]

    # Covariance matrix & Ex-Ante Annualized Volatility
    cov_daily = sub_rets.cov().values
    port_var_daily = float(w_vec.T @ cov_daily @ w_vec)
    port_std_daily = math.sqrt(max(port_var_daily, 0.0))
    ex_ante_vol_ann = port_std_daily * math.sqrt(250.0)

    # Weighted average standalone vol vs portfolio vol -> Diversification Ratio >= 1.0
    asset_stds_ann = np.sqrt(np.maximum(np.diag(cov_daily), 0.0)) * math.sqrt(250.0)
    weighted_standalone_vol = float(np.sum(w_vec * asset_stds_ann))
    div_ratio = (weighted_standalone_vol / ex_ante_vol_ann) if ex_ante_vol_ann > 1e-6 else 1.0

    # Historical Simulation 1-Day VaR & CVaR (Expected Shortfall) on current portfolio weights
    sim_port_daily_rets = sub_rets.values @ w_vec
    var_95 = float(-np.percentile(sim_port_daily_rets, 5))
    var_99 = float(-np.percentile(sim_port_daily_rets, 1))
    tail_losses = sim_port_daily_rets[sim_port_daily_rets <= -var_95]
    cvar_95 = float(-tail_losses.mean()) if len(tail_losses) > 0 else var_95

    var_95 = max(0.0, var_95)
    var_99 = max(0.0, var_99)
    cvar_95 = max(var_95, cvar_95)

    # Portfolio Beta vs 50% 510300.SH + 50% 02800.HK Benchmark
    bm_rets = 0.5 * rets_df["510300.SH"].values + 0.5 * rets_df["02800.HK"].values
    bm_var = float(np.var(bm_rets, ddof=1))
    beta = float(np.cov(sim_port_daily_rets, bm_rets, ddof=1)[0, 1] / bm_var) if bm_var > 1e-9 else 0.0

    corr_df = sub_rets.corr().fillna(0.0)
    corr_matrix = [
        [round(float(corr_df.iat[i, j]), 2) for j in range(len(syms))]
        for i in range(len(syms))
    ]

    return {
        "lookback_days": lookback_days,
        "ex_ante_vol_pct": round(ex_ante_vol_ann * 100.0, 2),
        "var_95_1d_pct": round(var_95 * 100.0, 2),
        "var_95_1d_cny": round(var_95 * total_equity_cny, 2),
        "cvar_95_1d_pct": round(cvar_95 * 100.0, 2),
        "cvar_95_1d_cny": round(cvar_95 * total_equity_cny, 2),
        "var_99_1d_pct": round(var_99 * 100.0, 2),
        "beta_to_ah_bench": round(beta, 2),
        "diversification_ratio": round(div_ratio, 2),
        "correlation_matrix": {
            "labels": [label_by_canon[s] for s in syms],
            "display_names": [disp_by_canon[s] for s in syms],
            "matrix": corr_matrix,
        },
        "gates": [g.to_dict() for g in gates],
    }
