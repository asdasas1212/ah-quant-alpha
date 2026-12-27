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
import os
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from ah_quant.io_guard import FileLock
from ah_quant.universe import ASSET_BY_SYMBOL, DEFENSIVE_BOND_SYMBOL

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
AUDIT_LOG_PATH = PROJECT_ROOT / "data" / "runtime" / "audit_trail.jsonl"

LIVE_TRADING_ARM_ENV_VAR = "AH_LIVE_TRADING_ARMED"
LIVE_TRADING_ARM_TOKEN = "YES_I_CONFIRM_LIVE"


def is_live_trading_armed(configured_env: str = "paper") -> bool:
    """
    Production Dual-Key Safety Gate:
    Returns True ONLY when BOTH:
      1. Configuration explicitly requests `"live"` (`configured_env.lower() == "live"`), AND
      2. Process environment explicitly carries `AH_LIVE_TRADING_ARMED=YES_I_CONFIRM_LIVE`.
    """
    env_mode = str(configured_env or "paper").strip().lower()
    env_token = os.getenv(LIVE_TRADING_ARM_ENV_VAR, "").strip()
    return bool(env_mode == "live" and env_token == LIVE_TRADING_ARM_TOKEN)


def verify_dual_key_broker_channel(
    broker_name: str,
    configured_env: str,
    detected_channels: List[str],
    is_paper_channel_fn: Optional[Callable[[str], bool]] = None,
    log_path: Optional[Path] = None,
) -> str:
    """
    Enforce strict dual-key Paper vs Live physical channel isolation:
    - Default (`configured_env != "live"`): strictly locks to `"paper"` channels. Even if
      `AH_LIVE_TRADING_ARMED` is set, non-paper channels are hard-blocked and audited.
    - `"live"` requested without `AH_LIVE_TRADING_ARMED=YES_I_CONFIRM_LIVE` (or invalid `configured_env`):
      hard-blocks ALL order operations and records `BROKER_CHANNEL_BLOCKED` audit event.
    - `"live"` dual-armed (`configured_env == "live"` AND `AH_LIVE_TRADING_ARMED == "YES_I_CONFIRM_LIVE"`):
      permits genuine live channels while blocking accidental paper-channel mismatch.
    """
    mode = str(configured_env or "paper").strip().lower() or "paper"
    check_paper = is_paper_channel_fn or (lambda ch: "paper" in str(ch).lower())
    env_armed = os.getenv(LIVE_TRADING_ARM_ENV_VAR, "").strip() == LIVE_TRADING_ARM_TOKEN
    clean_channels = [str(c).strip() for c in detected_channels if str(c).strip()]

    if mode not in ("paper", "live"):
        append_audit_event(
            "BROKER_CHANNEL_BLOCKED",
            {
                "broker": broker_name,
                "configured_env": mode,
                "env_armed": env_armed,
                "detected_channels": clean_channels,
                "reason": f"Invalid broker_env '{mode}' (expected 'paper' or 'live')",
            },
            log_path=log_path,
        )
        raise RuntimeError(f"Safety guard blocked order due to invalid broker_env: {mode}")

    if mode == "paper":
        for ch_name in clean_channels:
            if not check_paper(ch_name):
                append_audit_event(
                    "BROKER_CHANNEL_BLOCKED",
                    {
                        "broker": broker_name,
                        "configured_env": mode,
                        "env_armed": env_armed,
                        "detected_channels": clean_channels,
                        "reason": f"Non-paper channel '{ch_name}' blocked under paper-locked mode",
                    },
                    log_path=log_path,
                )
                raise RuntimeError(f"Safety guard blocked order on non-paper channel: {ch_name}")
        return clean_channels[0] if clean_channels else "lb_papertrading"

    # mode == "live": require BOTH keys + genuine live channel
    if not env_armed:
        append_audit_event(
            "BROKER_CHANNEL_BLOCKED",
            {
                "broker": broker_name,
                "configured_env": mode,
                "env_armed": False,
                "detected_channels": clean_channels,
                "reason": f"Missing {LIVE_TRADING_ARM_ENV_VAR}={LIVE_TRADING_ARM_TOKEN} dual-key confirmation",
            },
            log_path=log_path,
        )
        raise RuntimeError(
            f"Safety guard blocked live trading on {broker_name}: dual-key gate requires "
            f"config env=='live' AND {LIVE_TRADING_ARM_ENV_VAR}=='{LIVE_TRADING_ARM_TOKEN}'"
        )

    if not clean_channels:
        append_audit_event(
            "BROKER_CHANNEL_BLOCKED",
            {
                "broker": broker_name,
                "configured_env": mode,
                "env_armed": True,
                "detected_channels": [],
                "reason": "Empty broker account channel returned in live mode",
            },
            log_path=log_path,
        )
        raise RuntimeError(f"Safety guard blocked live trading on {broker_name}: could not verify live account channel")

    for ch_name in clean_channels:
        if check_paper(ch_name):
            append_audit_event(
                "BROKER_CHANNEL_BLOCKED",
                {
                    "broker": broker_name,
                    "configured_env": mode,
                    "env_armed": True,
                    "detected_channels": clean_channels,
                    "reason": f"Paper channel '{ch_name}' detected while armed for live mode",
                },
                log_path=log_path,
            )
            raise RuntimeError(
                f"Safety guard blocked channel mismatch: armed for live trading, but connected to paper channel '{ch_name}'"
            )

    return clean_channels[0]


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


def _finite(val: float, default: float = 0.0) -> float:
    try:
        fv = float(val)
        return fv if math.isfinite(fv) else default
    except (TypeError, ValueError):
        return default


def append_audit_event(event_type: str, payload: dict, log_path: Optional[Path] = None) -> None:
    target = Path(log_path) if log_path else AUDIT_LOG_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    lock_path = target.with_suffix(target.suffix + ".lock")
    record = {
        "ts": dt.datetime.now().isoformat(timespec="seconds"),
        "event": event_type,
        **payload,
    }
    line = json.dumps(record, ensure_ascii=False) + "\n"
    with FileLock(lock_path):
        with open(target, "a", encoding="utf-8") as f:
            f.write(line)
            f.flush()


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
        broker_env: str = "paper",
        account_available_cash_hkd: Optional[float] = None,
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
        has_margin_debt = account_available_cash_hkd is not None and float(account_available_cash_hkd) < -1.0
        zero_margin_ok = (free_cash_cny >= -1.0) and (not has_margin_debt)
        zero_margin_detail = (
            f"融资负债 HK${float(account_available_cash_hkd):,.0f}"
            if has_margin_debt
            else f"预留 ¥{max(0.0, free_cash_cny):,.0f}"
        )

        mode_u = str(broker_env or "paper").strip().lower()
        if mode_u == "live":
            dual_armed = is_live_trading_armed("live") and broker_channel_verified
            ch_passed = dual_armed
            ch_detail = "LIVE DUAL-KEY ARMED" if dual_armed else "LIVE BLOCKED (UNARMED)"
        else:
            ch_passed = bool(broker_channel_verified and mode_u == "paper")
            ch_detail = "PAPER ONLY" if ch_passed else f"BLOCKED ({mode_u.upper()})"

        return [
            RiskGateStatus(
                "ZERO_MARGIN_CASH",
                "零融资现金约束",
                zero_margin_ok,
                zero_margin_detail,
            ),
            RiskGateStatus(
                "SINGLE_NAME_CAP",
                f"单标的上限 ≤{int(round(self.limits.max_single_weight * 100))}%",
                max_single <= self.limits.max_single_weight * 100.0 + 0.5,
                f"最高 {max_single:.1f}%",
            ),
            RiskGateStatus(
                "SECTOR_CROWDING_CAP",
                f"单赛道上限 ≤{int(round(self.limits.max_sector_weight * 100))}%",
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
                "实盘双钥隔离门禁",
                ch_passed,
                ch_detail,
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
    broker_env: str = "paper",
    account_available_cash_hkd: Optional[float] = None,
    limits: Optional[RiskLimits] = None,
) -> dict:
    """
    Compute full institutional ex-ante portfolio risk report (VaR, CVaR, Volatility,
    Benchmark Beta, Diversification Ratio, Pairwise Correlation Matrix, and 6 Risk Gates).
    """
    guardian = PreTradeRiskGuardian(limits=limits)
    gates = guardian.evaluate_gates(
        allocation,
        daily_return_pct,
        max_drawdown_pct,
        free_cash_cny,
        total_equity_cny,
        broker_channel_verified=broker_channel_verified,
        broker_env=broker_env,
        account_available_cash_hkd=account_available_cash_hkd,
    )

    def _empty_report() -> dict:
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

    if close_df is None or close_df.empty or len(close_df) < 2 or not allocation:
        return _empty_report()

    # Resolve return series column per holding: prefer actual instrument column (e.g. HKEx proxy `3110.HK` / `3053.HK`)
    # if present with sufficient observations, falling back to `chart_symbol` canonical series.
    col_valid_counts = close_df.notna().sum()
    resolved_items: List[Tuple[str, dict]] = []
    for a in allocation:
        sym = str(a.get("symbol") or "")
        if sym == "CASH" or float(a.get("weight_pct", 0.0)) <= 0.1:
            continue
        c_sym = str(a.get("chart_symbol") or sym)
        if sym in close_df.columns and int(col_valid_counts.get(sym, 0)) >= 5:
            resolved_items.append((sym, a))
        elif c_sym in close_df.columns and int(col_valid_counts.get(c_sym, 0)) >= 2:
            resolved_items.append((c_sym, a))

    if not resolved_items:
        return _empty_report()

    # Aggregate weights by return series key while preserving actual held instrument ticker & display name
    w_by_key: Dict[str, float] = {}
    disp_by_key: Dict[str, str] = {}
    label_by_key: Dict[str, str] = {}
    for ret_col, a in resolved_items:
        w_by_key[ret_col] = w_by_key.get(ret_col, 0.0) + float(a["weight_pct"]) / 100.0
        label_by_key[ret_col] = str(a["symbol"])
        raw_name = str(a.get("name") or "").strip()
        spec = ASSET_BY_SYMBOL.get(ret_col) or ASSET_BY_SYMBOL.get(str(a.get("chart_symbol") or ""))
        disp_by_key[ret_col] = raw_name if raw_name else (spec.name if spec else str(a["symbol"]))

    syms = list(w_by_key.keys())
    needed_cols = list(dict.fromkeys(syms + [c for c in ("510300.SH", "02800.HK") if c in close_df.columns]))
    clean_prices = close_df[needed_cols].ffill().bfill()
    rets_df = clean_prices.pct_change().replace([np.inf, -np.inf], np.nan).iloc[1:].tail(lookback_days).fillna(0.0)
    if len(rets_df) < 2:
        return _empty_report()

    w_vec = np.array([w_by_key[s] for s in syms], dtype=float)
    sub_rets = rets_df[syms]

    # Covariance matrix & Ex-Ante Annualized Volatility
    cov_daily = np.nan_to_num(sub_rets.cov().values, nan=0.0, posinf=0.0, neginf=0.0)
    if cov_daily.ndim == 0:
        cov_daily = cov_daily.reshape((1, 1))
    port_var_daily = _finite(float(w_vec.T @ cov_daily @ w_vec), 0.0)
    port_std_daily = math.sqrt(max(port_var_daily, 0.0))
    ex_ante_vol_ann = _finite(port_std_daily * math.sqrt(250.0), 0.0)

    # Weighted average standalone vol vs portfolio vol -> Diversification Ratio >= 1.0
    asset_stds_ann = np.sqrt(np.maximum(np.diag(cov_daily), 0.0)) * math.sqrt(250.0)
    weighted_standalone_vol = _finite(float(np.sum(w_vec * asset_stds_ann)), 0.0)
    div_ratio = max(1.0, weighted_standalone_vol / ex_ante_vol_ann) if ex_ante_vol_ann > 1e-6 else 1.0

    # Historical Simulation 1-Day VaR & CVaR (Expected Shortfall) on current portfolio weights
    sim_port_daily_rets = sub_rets.values @ w_vec
    var_95 = _finite(float(-np.percentile(sim_port_daily_rets, 5)), 0.0)
    var_99 = _finite(float(-np.percentile(sim_port_daily_rets, 1)), 0.0)
    tail_losses = sim_port_daily_rets[sim_port_daily_rets <= -var_95]
    cvar_95 = _finite(float(-tail_losses.mean()), var_95) if len(tail_losses) > 0 else var_95

    var_95 = max(0.0, var_95)
    var_99 = max(0.0, var_99)
    cvar_95 = max(var_95, cvar_95)

    # Portfolio Beta vs 50% 510300.SH + 50% 02800.HK Benchmark (graceful fallback if benchmark cols absent)
    beta = 0.0
    if "510300.SH" in rets_df.columns and "02800.HK" in rets_df.columns:
        bm_rets = 0.5 * rets_df["510300.SH"].values + 0.5 * rets_df["02800.HK"].values
        bm_var = _finite(float(np.var(bm_rets, ddof=1)), 0.0)
        if bm_var > 1e-9:
            beta = _finite(float(np.cov(sim_port_daily_rets, bm_rets, ddof=1)[0, 1] / bm_var), 0.0)
    elif "510300.SH" in rets_df.columns or "02800.HK" in rets_df.columns:
        bm_col = "510300.SH" if "510300.SH" in rets_df.columns else "02800.HK"
        bm_rets = rets_df[bm_col].values
        bm_var = _finite(float(np.var(bm_rets, ddof=1)), 0.0)
        if bm_var > 1e-9:
            beta = _finite(float(np.cov(sim_port_daily_rets, bm_rets, ddof=1)[0, 1] / bm_var), 0.0)

    corr_df = sub_rets.corr().replace([np.inf, -np.inf], np.nan).fillna(0.0)
    corr_matrix = [
        [1.0 if i == j else round(_finite(float(corr_df.iat[i, j]), 0.0), 2) for j in range(len(syms))]
        for i in range(len(syms))
    ]

    safe_eq = max(0.0, _finite(total_equity_cny, 0.0))
    return {
        "lookback_days": lookback_days,
        "ex_ante_vol_pct": round(ex_ante_vol_ann * 100.0, 2),
        "var_95_1d_pct": round(var_95 * 100.0, 2),
        "var_95_1d_cny": round(var_95 * safe_eq, 2),
        "cvar_95_1d_pct": round(cvar_95 * 100.0, 2),
        "cvar_95_1d_cny": round(cvar_95 * safe_eq, 2),
        "var_99_1d_pct": round(var_99 * 100.0, 2),
        "beta_to_ah_bench": round(beta, 2),
        "diversification_ratio": round(_finite(div_ratio, 1.0), 2),
        "correlation_matrix": {
            "labels": [label_by_key[s] for s in syms],
            "display_names": [disp_by_key[s] for s in syms],
            "matrix": corr_matrix,
        },
        "gates": [g.to_dict() for g in gates],
    }
