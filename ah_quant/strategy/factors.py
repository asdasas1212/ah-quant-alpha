"""
Multi-Horizon Cross-Market Factor Library for A+H Quantitative Strategy (v2.2).

Factors computed strictly from causal historical data up to bar `t` (zero lookahead):
- Risk-Adjusted Momentum (10d, 20d, 60d return / realized annualized volatility)
- Kaufman Trend Efficiency Ratio (20d directional displacement / cumulative path length)
- Chaikin Money Flow (`CMF-20` causal volume-price accumulation/distribution confirmation)
- Short-Horizon Blow-Off Overheat Guard (5d vertical surge & MA20 extension penalty)
- Pre-Entry Stale Chandelier Stop Proximity Guard (`Close - ChandelierStop >= k * ATR14`)
- Defensive Sovereign Bond (`511010.SH`) Opportunity-Cost & Bear-Breadth Dynamic Alpha Hurdle
- Dual Moving Average Structure (MA20, MA50), Wilder RSI-14, Wilder ATR-14 & 15-Day Rolling High
- Cross-Market Breadth Thermometer (% of A+H risk equities above MA20 & MA50)
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from ah_quant.universe import ASSET_BY_SYMBOL, DEFENSIVE_BOND_SYMBOL


@dataclass
class AssetFactorRow:
    symbol: str
    name: str
    market: str
    category: str
    close: float
    ma20: float
    ma50: float
    ret10_pct: float
    ret20_pct: float
    ret60_pct: float
    vol20_pct: float
    rsi14: float
    atr14: float
    chandelier_stop: float
    efficiency20: float
    trend_qualified: bool
    composite_score: float
    cmf20: float = 0.0
    ret5_pct: float = 0.0
    size_vol20_pct: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class FactorSnapshot:
    as_of_date: str
    breadth_above_ma20_pct: float
    breadth_above_ma50_pct: float
    breadth_composite_pct: float
    market_regime: str  # "BULL_EXPANSION" | "STRUCTURAL_ROTATION" | "DEFENSIVE_BEAR"
    rankings: List[AssetFactorRow]
    defensive_entry_hurdle: float = 0.10
    bond_opportunity_score: float = 0.0

    def to_dict(self) -> dict:
        return {
            "as_of_date": self.as_of_date,
            "breadth_above_ma20_pct": self.breadth_above_ma20_pct,
            "breadth_above_ma50_pct": self.breadth_above_ma50_pct,
            "breadth_composite_pct": self.breadth_composite_pct,
            "market_regime": self.market_regime,
            "defensive_entry_hurdle": round(float(self.defensive_entry_hurdle), 4),
            "bond_opportunity_score": round(float(self.bond_opportunity_score), 4),
            "rankings": [r.to_dict() for r in self.rankings],
        }


def calc_rsi(close: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    delta = close.diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1.0 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / period, adjust=False).mean()
    rs = gain / loss.replace(0.0, np.nan)
    return (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)


def calc_atr(high: pd.DataFrame, low: pd.DataFrame, close: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    prev_close = close.shift(1)
    tr = np.maximum(
        high - low,
        np.maximum((high - prev_close).abs(), (low - prev_close).abs()),
    )
    return tr.ewm(alpha=1.0 / period, adjust=False).mean()


def calc_cmf(
    high: pd.DataFrame,
    low: pd.DataFrame,
    close: pd.DataFrame,
    volume: Optional[pd.DataFrame],
    period: int = 20,
) -> pd.DataFrame:
    """Causal Chaikin Money Flow (CMF-20) with typhoon/halt zero-volume sanitization."""
    if volume is None:
        return pd.DataFrame(0.0, index=close.index, columns=close.columns)
    clean_vol = volume.where(volume > 0, np.nan).ffill().fillna(0.0)
    hl_range = (high - low).replace(0.0, np.nan)
    mfm = (((close - low) - (high - close)) / hl_range).fillna(0.0).clip(-1.0, 1.0)
    vol_sum = clean_vol.rolling(period).sum().replace(0.0, np.nan)
    return ((mfm * clean_vol).rolling(period).sum() / vol_sum).fillna(0.0).clip(-1.0, 1.0)


def compute_factor_panels(
    high_df: pd.DataFrame,
    low_df: pd.DataFrame,
    close_df: pd.DataFrame,
    vol_df: Optional[pd.DataFrame] = None,
    open_df: Optional[pd.DataFrame] = None,
) -> Dict[str, pd.DataFrame]:
    """Vectorized causal factor computation across full date x symbol matrix."""
    rets = close_df.pct_change()
    vol20 = (rets.rolling(20).std() * math.sqrt(250.0)).clip(lower=0.09)
    vol60 = (rets.rolling(60).std() * math.sqrt(250.0)).clip(lower=0.09)
    if open_df is not None:
        prev_c = close_df.shift(1)
        log_hl = np.log((high_df / low_df.replace(0.0, np.nan)).clip(lower=1.0))
        log_co = np.log((close_df / open_df.replace(0.0, np.nan)).replace(0.0, np.nan)).fillna(0.0)
        log_oc = np.log((open_df / prev_c.replace(0.0, np.nan)).replace(0.0, np.nan)).fillna(0.0)
        gkyz_var = (log_oc ** 2) + (0.5 * (log_hl ** 2) - (2.0 * math.log(2.0) - 1.0) * (log_co ** 2)).clip(lower=0.0)
        gk20 = np.sqrt(gkyz_var.rolling(20).mean().clip(lower=0.0) * 250.0).fillna(vol20).clip(lower=0.09)
        size_vol20 = (0.5 * vol20 + 0.5 * gk20).clip(lower=0.09)
    else:
        size_vol20 = vol20
    mom5 = close_df.pct_change(5)
    mom10 = close_df.pct_change(10)
    mom20 = close_df.pct_change(20)
    mom60 = close_df.pct_change(60)
    ma20 = close_df.rolling(20).mean()
    ma50 = close_df.rolling(50).mean()
    rsi14 = calc_rsi(close_df, 14)
    atr14 = calc_atr(high_df, low_df, close_df, 14)
    roll_high15 = high_df.rolling(15).max()
    abs_path20 = close_df.diff().abs().rolling(20).sum()
    eff20 = ((close_df - close_df.shift(20)).abs() / abs_path20.replace(0.0, np.nan)).fillna(0.3)
    cmf20 = calc_cmf(high_df, low_df, close_df, vol_df, 20)

    # Causal Sovereign Bond (`511010.SH`) Multi-Horizon Opportunity-Cost Score (CAPM risk-free trend benchmark)
    if DEFENSIVE_BOND_SYMBOL in close_df.columns:
        b_c = close_df[DEFENSIVE_BOND_SYMBOL]
        b_r = rets[DEFENSIVE_BOND_SYMBOL]
        b_v20 = (b_r.rolling(20).std() * math.sqrt(250.0)).clip(lower=0.018)
        b_v60 = (b_r.rolling(60).std() * math.sqrt(250.0)).clip(lower=0.018)
        b_r10 = mom10[DEFENSIVE_BOND_SYMBOL].fillna(0.0)
        b_r20 = mom20[DEFENSIVE_BOND_SYMBOL].fillna(0.0)
        b_r60 = mom60[DEFENSIVE_BOND_SYMBOL].fillna(0.0)
        b_ma20 = ma20[DEFENSIVE_BOND_SYMBOL]
        raw_bond_sc = 0.45 * (b_r20 / b_v20) + 0.35 * (b_r60 / b_v60) + 0.20 * (b_r10 / b_v20)
        bond_score = raw_bond_sc.where(b_c >= b_ma20 * 0.999, 0.0).clip(lower=0.0, upper=1.2).fillna(0.0)
    else:
        bond_score = pd.Series(0.0, index=close_df.index)

    return {
        "vol20": vol20,
        "size_vol20": size_vol20,
        "vol60": vol60,
        "mom5": mom5,
        "mom10": mom10,
        "mom20": mom20,
        "mom60": mom60,
        "ma20": ma20,
        "ma50": ma50,
        "rsi14": rsi14,
        "atr14": atr14,
        "roll_high15": roll_high15,
        "eff20": eff20,
        "cmf20": cmf20,
        "bond_score": bond_score,
    }


def compute_defensive_hurdles(
    breadth_0_to_1: float,
    bond_score: float,
    base_entry_hurdle: float = 0.10,
    bond_hurdle_weight: float = 0.15,
    bear_hurdle_weight: float = 0.55,
    bear_breadth_pivot: float = 0.50,
    incumbent_hurdle_scale: float = 0.30,
) -> tuple[float, float]:
    """
    Compute causal dynamic alpha hurdles `(entry_hurdle, incumbent_hurdle)` incorporating:
    1. Sovereign bond (`511010.SH`) risk-adjusted trend opportunity cost (`bond_hurdle_weight * bond_score`).
    2. Bear-market breadth contraction risk premium (`bear_hurdle_weight * max(0, bear_breadth_pivot - breadth)`).
    Prevents weak bear-market dead-cat bounces from displacing defensive `511010.SH` / `3053.HK` holdings.
    """
    b_clean = max(0.0, min(1.0, 0.0 if pd.isna(breadth_0_to_1) else float(breadth_0_to_1)))
    b_sc = max(0.0, min(1.2, 0.0 if pd.isna(bond_score) else float(bond_score)))
    bear_gap = max(0.0, float(bear_breadth_pivot) - b_clean)
    opp_cost = float(bond_hurdle_weight) * b_sc + float(bear_hurdle_weight) * bear_gap
    return float(base_entry_hurdle) + opp_cost, float(incumbent_hurdle_scale) * opp_cost


def score_single_asset(
    symbol: str,
    close_v: float,
    ma20_v: float,
    ma50_v: float,
    r10: float,
    r20: float,
    r60: float,
    v20: float,
    v60: float,
    eff_v: float,
    rsi_v: float,
    is_incumbent: bool = False,
    max_entry_rsi: float = 78.0,
    r5: float = 0.0,
    cmf_v: float = 0.0,
    min_entry_cmf: float = -0.25,
    extra_friction_penalty: float = 0.0,
    cmf_score_weight: float = 0.16,
    entry_hurdle: float = 0.10,
    incumbent_hurdle: float = 0.0,
    atr_v: Optional[float] = None,
    chand_stop_v: Optional[float] = None,
    min_entry_stop_atr: float = 1.00,
) -> tuple[bool, float]:
    """Return (trend_qualified, composite_alpha_score) for a candidate asset."""
    spec = ASSET_BY_SYMBOL[symbol]
    if spec.category == "BOND":
        return False, 0.0
    if any(pd.isna(x) for x in (close_v, ma20_v, ma50_v, r20, r60, v20, v60)):
        return False, -99.0

    r5_clean = 0.0 if pd.isna(r5) else float(r5)
    cmf_clean = 0.0 if pd.isna(cmf_v) else float(cmf_v)

    # Pre-Entry Stale Chandelier Stop Proximity Guard: avoid entering right above a trailing-stop cliff
    has_stop_cushion = True
    if (
        (not is_incumbent)
        and min_entry_stop_atr > 0.0
        and atr_v is not None
        and chand_stop_v is not None
        and pd.notna(atr_v)
        and pd.notna(chand_stop_v)
        and float(atr_v) > 0.0
    ):
        has_stop_cushion = (float(close_v) - float(chand_stop_v)) >= float(min_entry_stop_atr) * float(atr_v)

    # Absolute Dual-Horizon Trend Filter + Anti-Distribution Entry Filter (RSI <= 78 & CMF20 >= -0.25)
    qualified = (
        close_v >= ma50_v
        and close_v >= ma20_v * 0.985
        and (0.6 * r20 + 0.4 * r60) > 0.0
        and has_stop_cushion
        and (is_incumbent or (rsi_v <= max_entry_rsi and cmf_clean >= min_entry_cmf))
    )

    friction_adj = (-0.10 if (spec.market == "HK" and spec.asset_type == "STOCK") else 0.0) + float(extra_friction_penalty)
    incumbent_bonus = 0.15 if is_incumbent else 0.0
    blowoff_penalty = (
        2.0 * max(0.0, r5_clean - 0.11)
        + 1.5 * max(0.0, close_v / max(ma20_v, 1e-6) - 1.13)
        - float(cmf_score_weight) * cmf_clean
    )
    raw_score = (
        0.45 * (r20 / max(v20, 0.09))
        + 0.35 * (r60 / max(v60, 0.09))
        + 0.20 * (r10 / max(v20, 0.09))
        + 0.25 * eff_v
        + friction_adj
        + incumbent_bonus
        - blowoff_penalty
    )
    min_score = float(incumbent_hurdle) if is_incumbent else float(entry_hurdle)
    return bool(qualified and raw_score > min_score), round(float(raw_score), 4)


def compute_factor_snapshot(
    high_df: pd.DataFrame,
    low_df: pd.DataFrame,
    close_df: pd.DataFrame,
    as_of_idx: int = -1,
    incumbents: set[str] | None = None,
    atr_stop_mult: float = 3.0,
    max_entry_rsi: float = 78.0,
    vol_df: Optional[pd.DataFrame] = None,
    cooldown_symbols: Optional[set[str]] = None,
    min_entry_cmf: float = -0.25,
    extra_friction_by_symbol: Optional[Dict[str, float]] = None,
    open_df: Optional[pd.DataFrame] = None,
    min_entry_stop_atr: float = 1.00,
    cmf_score_weight: float = 0.16,
    base_entry_hurdle: float = 0.10,
    bond_hurdle_weight: float = 0.15,
    bear_hurdle_weight: float = 0.55,
    bear_breadth_pivot: float = 0.50,
    incumbent_hurdle_scale: float = 0.30,
) -> FactorSnapshot:
    """Build full human-inspectable factor ranking & regime thermometer as of `as_of_idx`."""
    inc = incumbents or set()
    cd_set = cooldown_symbols or set()
    extra_fric = extra_friction_by_symbol or {}
    panels = compute_factor_panels(high_df, low_df, close_df, vol_df=vol_df, open_df=open_df)
    dt = close_df.index[as_of_idx]

    equity_syms = [s for s in close_df.columns if ASSET_BY_SYMBOL[s].category not in ("BOND", "GOLD")]
    above20 = sum(1 for s in equity_syms if close_df.at[dt, s] >= panels["ma20"].at[dt, s]) / len(equity_syms)
    above50 = sum(1 for s in equity_syms if close_df.at[dt, s] >= panels["ma50"].at[dt, s]) / len(equity_syms)
    breadth = 0.65 * above20 + 0.35 * above50
    if breadth >= 0.55:
        regime = "BULL_EXPANSION"
    elif breadth >= 0.25:
        regime = "STRUCTURAL_ROTATION"
    else:
        regime = "DEFENSIVE_BEAR"

    bond_sc = float(panels["bond_score"].at[dt]) if "bond_score" in panels else 0.0
    dyn_entry_hurdle, dyn_inc_hurdle = compute_defensive_hurdles(
        breadth_0_to_1=breadth,
        bond_score=bond_sc,
        base_entry_hurdle=base_entry_hurdle,
        bond_hurdle_weight=bond_hurdle_weight,
        bear_hurdle_weight=bear_hurdle_weight,
        bear_breadth_pivot=bear_breadth_pivot,
        incumbent_hurdle_scale=incumbent_hurdle_scale,
    )

    rows: List[AssetFactorRow] = []
    for sym in close_df.columns:
        spec = ASSET_BY_SYMBOL[sym]
        c = float(close_df.at[dt, sym])
        m20 = float(panels["ma20"].at[dt, sym])
        m50 = float(panels["ma50"].at[dt, sym])
        r5 = float(panels["mom5"].at[dt, sym])
        r10 = float(panels["mom10"].at[dt, sym])
        r20 = float(panels["mom20"].at[dt, sym])
        r60 = float(panels["mom60"].at[dt, sym])
        v20 = float(panels["vol20"].at[dt, sym])
        zv20 = float(panels["size_vol20"].at[dt, sym])
        v60 = float(panels["vol60"].at[dt, sym])
        rsi_v = float(panels["rsi14"].at[dt, sym])
        atr_v = float(panels["atr14"].at[dt, sym])
        rh15 = float(panels["roll_high15"].at[dt, sym])
        eff_v = float(panels["eff20"].at[dt, sym])
        cmf_v = float(panels["cmf20"].at[dt, sym])

        chand_stop = max(rh15 - atr_stop_mult * atr_v, m50 * 0.975) if pd.notna(rh15) and pd.notna(m50) else c * 0.92
        is_inc = sym in inc
        qual, score = score_single_asset(
            sym,
            c,
            m20,
            m50,
            r10,
            r20,
            r60,
            v20,
            v60,
            eff_v,
            rsi_v,
            is_incumbent=is_inc,
            max_entry_rsi=max_entry_rsi,
            r5=r5,
            cmf_v=cmf_v,
            min_entry_cmf=min_entry_cmf,
            extra_friction_penalty=extra_fric.get(sym, 0.0),
            cmf_score_weight=cmf_score_weight,
            entry_hurdle=dyn_entry_hurdle,
            incumbent_hurdle=dyn_inc_hurdle,
            atr_v=atr_v,
            chand_stop_v=chand_stop,
            min_entry_stop_atr=min_entry_stop_atr,
        )
        # Hard Chandelier Stop & Cooldown Enforcement (parity with historical backtest engine!)
        if sym in cd_set or (pd.notna(atr_v) and atr_v > 0 and c < chand_stop):
            qual = False

        rows.append(
            AssetFactorRow(
                symbol=sym,
                name=spec.name,
                market=spec.market,
                category=spec.category,
                close=round(c, 4),
                ma20=round(m20, 4) if pd.notna(m20) else c,
                ma50=round(m50, 4) if pd.notna(m50) else c,
                ret10_pct=round(r10 * 100, 2) if pd.notna(r10) else 0.0,
                ret20_pct=round(r20 * 100, 2) if pd.notna(r20) else 0.0,
                ret60_pct=round(r60 * 100, 2) if pd.notna(r60) else 0.0,
                vol20_pct=round(v20 * 100, 2) if pd.notna(v20) else 0.0,
                rsi14=round(rsi_v, 1) if pd.notna(rsi_v) else 50.0,
                atr14=round(atr_v, 4) if pd.notna(atr_v) else 0.0,
                chandelier_stop=round(chand_stop, 4),
                efficiency20=round(eff_v, 3) if pd.notna(eff_v) else 0.0,
                trend_qualified=qual,
                composite_score=score,
                cmf20=round(cmf_v, 3) if pd.notna(cmf_v) else 0.0,
                ret5_pct=round(r5 * 100, 2) if pd.notna(r5) else 0.0,
                size_vol20_pct=round(zv20 * 100, 2) if pd.notna(zv20) else round(v20 * 100, 2),
            )
        )

    rows.sort(key=lambda r: (r.trend_qualified, r.composite_score), reverse=True)
    return FactorSnapshot(
        as_of_date=str(dt.date()),
        breadth_above_ma20_pct=round(above20 * 100, 1),
        breadth_above_ma50_pct=round(above50 * 100, 1),
        breadth_composite_pct=round(breadth * 100, 1),
        market_regime=regime,
        rankings=rows,
        defensive_entry_hurdle=round(dyn_entry_hurdle, 4),
        bond_opportunity_score=round(bond_sc, 4),
    )
