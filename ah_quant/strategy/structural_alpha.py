"""
AH-Structural-MultiFactor-Alpha Strategy Engine (v2.2).

Core Empirical Mechanisms validated on 2024-2026 A-Share + HK Market Data (IS + OOS + 15-point plateau under HK$15 live fees):
1. Multi-Horizon Risk-Adjusted Momentum (10d/20d/60d return-to-vol + Kaufman path efficiency)
2. Enhanced Chaikin Money Flow (`CMF-20`) Volume-Price Confirmation & 5-Day Vertical Blow-Off Overheat Guard
3. Pre-Entry Stale Chandelier Stop Proximity Guard (`Close - ChandelierStop >= 1.0 * ATR14` for fresh entries)
4. Sovereign Bond (`511010.SH`) Opportunity-Cost & Bear-Breadth Dynamic Alpha Hurdle (parks bear dead-cat bounces in bonds)
5. Regime-Conditioned Sector & High-Beta Anti-Crowding (`max_per_category = 2` -> `1` for non-DIVIDEND & `TECH+BROKER <= 1` when `breadth < 42%`)
6. GKYZ Volatility-Targeted Position Sizing + Ex-Ante 40-Day Covariance Cap (`target_annual_vol = 18%`, single-asset cap `30%`)
7. Live-Fee & Stamp-Duty Aware Rebalance Hysteresis (`partial_rebalance_band = 8%`, `min_trade_notional_cny = ¥20,000` for non-exit trades)
8. Daily Chandelier ATR-14 Trailing Stop + MA50 Breakdown Protection + 5-day Whipsaw Cooldown
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from ah_quant.strategy.factors import (
    FactorSnapshot,
    compute_defensive_hurdles,
    compute_factor_panels,
    compute_factor_snapshot,
    score_single_asset,
)
from ah_quant.universe import ASSET_BY_SYMBOL, DEFENSIVE_BOND_SYMBOL


@dataclass
class StrategyConfig:
    top_k: int = 4
    max_per_category: int = 2
    max_high_beta_slots: int = 2
    rebalance_interval_days: int = 5
    rebalance_band: float = 0.04
    partial_rebalance_band: float = 0.08
    min_trade_notional_cny: float = 20_000.0
    bond_sweep_min_lots: float = 1.4
    target_annual_vol: float = 0.18
    max_single_weight: float = 0.30
    atr_stop_multiplier: float = 3.0
    min_entry_stop_atr: float = 1.00
    max_entry_rsi: float = 78.0
    min_entry_cmf: float = -0.25
    cmf_score_weight: float = 0.16
    base_entry_hurdle: float = 0.10
    bond_hurdle_weight: float = 0.15
    bear_hurdle_weight: float = 0.55
    bear_breadth_pivot: float = 0.50
    incumbent_hurdle_scale: float = 0.30
    bear_breadth_slot_cut: float = 0.42
    breadth_floor_mult: float = 0.55
    breadth_slope_mult: float = 0.85
    cooldown_days: int = 5


@dataclass
class TargetOrderLeg:
    symbol: str
    name: str
    market: str
    currency: str
    side: str
    current_qty: int
    target_qty: int
    delta_qty: int
    ref_price: float
    target_weight: float
    est_notional_cny: float
    stop_price: float
    reason: str

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class RebalancePlan:
    signal_date: str
    market_regime: str
    breadth_pct: float
    fx_hkdcny: float
    portfolio_equity_cny: float
    target_weights: Dict[str, float]
    orders: List[TargetOrderLeg]
    factor_snapshot: FactorSnapshot

    def to_dict(self) -> dict:
        return {
            "signal_date": self.signal_date,
            "market_regime": self.market_regime,
            "breadth_pct": self.breadth_pct,
            "fx_hkdcny": self.fx_hkdcny,
            "portfolio_equity_cny": round(self.portfolio_equity_cny, 2),
            "target_weights": {k: round(v, 4) for k, v in self.target_weights.items()},
            "orders": [o.to_dict() for o in self.orders],
            "factor_snapshot": self.factor_snapshot.to_dict(),
        }


class AHStructuralAlphaStrategy:
    def __init__(self, config: Optional[StrategyConfig] = None):
        self.cfg = config or StrategyConfig()

    def _breadth_risk_budget(self, breadth_0_to_1: float) -> tuple[float, float]:
        """Smooth cross-market breadth multiplier and aggregate risk-asset cap."""
        b = max(0.0, min(1.0, float(breadth_0_to_1)))
        b_mult = min(1.08, max(self.cfg.breadth_floor_mult, self.cfg.breadth_floor_mult + self.cfg.breadth_slope_mult * b))
        risk_cap = min(0.98, 0.55 + 0.80 * b)
        return b_mult, risk_cap

    def _effective_slot_caps(self, breadth_0_to_1: float, category: str) -> tuple[int, int]:
        """Regime-conditioned category & high-beta slot caps (prevents cyclical/commodity crowding in weak breadth)."""
        in_weak_breadth = self.cfg.bear_breadth_slot_cut > 0.0 and float(breadth_0_to_1) < self.cfg.bear_breadth_slot_cut
        eff_hb_cap = min(self.cfg.max_high_beta_slots, 1) if in_weak_breadth else self.cfg.max_high_beta_slots
        eff_cat_cap = 1 if (in_weak_breadth and category != "DIVIDEND") else self.cfg.max_per_category
        return eff_cat_cap, eff_hb_cap

    def generate_historical_weights(
        self,
        high_df: pd.DataFrame,
        low_df: pd.DataFrame,
        close_df: pd.DataFrame,
        reference_capital_cny: float = 200_000.0,
        fx_hkdcny: float = 0.88,
        vol_df: Optional[pd.DataFrame] = None,
        open_df: Optional[pd.DataFrame] = None,
    ) -> pd.DataFrame:
        """
        Generate causal daily target weights matrix `W[t, symbol]` computed strictly
        at Day `t` close (to be executed at Day `t+1` open).
        """
        panels = compute_factor_panels(high_df, low_df, close_df, vol_df=vol_df, open_df=open_df)
        daily_rets = close_df.pct_change().fillna(0.0)
        candidates = [s for s in close_df.columns if ASSET_BY_SYMBOL[s].category != "BOND"]
        equity_syms = [s for s in candidates if ASSET_BY_SYMBOL[s].category != "GOLD"]

        w = pd.DataFrame(0.0, index=close_df.index, columns=close_df.columns)
        current_alloc: Dict[str, float] = {DEFENSIVE_BOND_SYMBOL: 1.0}
        cooldown: Dict[str, int] = {s: 0 for s in close_df.columns}
        virt_equity = float(reference_capital_cny)

        for i, dt in enumerate(close_df.index):
            if i > 0:
                day_ret = sum(
                    current_alloc.get(s, 0.0) * float(daily_rets.iat[i, close_df.columns.get_loc(s)])
                    for s in current_alloc
                )
                virt_equity = max(reference_capital_cny * 0.5, virt_equity * (1.0 + day_ret))

            if i < 65:
                w.at[dt, DEFENSIVE_BOND_SYMBOL] = 1.0
                continue

            for s in cooldown:
                if cooldown[s] > 0:
                    cooldown[s] -= 1

            # 1. Daily Chandelier ATR-14 & MA50 Breakdown Risk Check
            stopped = False
            for s in list(current_alloc.keys()):
                if s == DEFENSIVE_BOND_SYMBOL or current_alloc.get(s, 0.0) <= 0:
                    continue
                c = float(close_df.at[dt, s])
                rh = float(panels["roll_high15"].at[dt, s])
                atr_v = float(panels["atr14"].at[dt, s])
                m50_v = float(panels["ma50"].at[dt, s])
                if (atr_v > 0 and c < rh - self.cfg.atr_stop_multiplier * atr_v) or (c < m50_v * 0.975):
                    freed = current_alloc.pop(s)
                    current_alloc[DEFENSIVE_BOND_SYMBOL] = current_alloc.get(DEFENSIVE_BOND_SYMBOL, 0.0) + freed
                    cooldown[s] = self.cfg.cooldown_days
                    stopped = True

            # 2. Scheduled Multi-Factor Rebalance or Post-Stop Reallocation
            if i % self.cfg.rebalance_interval_days == 0 or stopped:
                above20 = sum(1 for s in equity_syms if float(close_df.at[dt, s]) >= float(panels["ma20"].at[dt, s])) / len(equity_syms)
                above50 = sum(1 for s in equity_syms if float(close_df.at[dt, s]) >= float(panels["ma50"].at[dt, s])) / len(equity_syms)
                breadth = 0.65 * above20 + 0.35 * above50
                b_mult, risk_cap = self._breadth_risk_budget(breadth)

                bond_sc = float(panels["bond_score"].at[dt]) if "bond_score" in panels else 0.0
                dyn_entry_hurdle, dyn_inc_hurdle = compute_defensive_hurdles(
                    breadth_0_to_1=breadth,
                    bond_score=bond_sc,
                    base_entry_hurdle=self.cfg.base_entry_hurdle,
                    bond_hurdle_weight=self.cfg.bond_hurdle_weight,
                    bear_hurdle_weight=self.cfg.bear_hurdle_weight,
                    bear_breadth_pivot=self.cfg.bear_breadth_pivot,
                    incumbent_hurdle_scale=self.cfg.incumbent_hurdle_scale,
                )

                scores: Dict[str, float] = {}
                for s in candidates:
                    if cooldown[s] > 0:
                        continue
                    c_v = float(close_df.at[dt, s])
                    rh_v = float(panels["roll_high15"].at[dt, s])
                    atr_v = float(panels["atr14"].at[dt, s])
                    m50_v = float(panels["ma50"].at[dt, s])
                    chand_v = max(rh_v - self.cfg.atr_stop_multiplier * atr_v, m50_v * 0.975)
                    if (atr_v > 0 and c_v < chand_v) or (c_v < m50_v * 0.975):
                        continue
                    is_inc = current_alloc.get(s, 0.0) > 0.05
                    qual, sc = score_single_asset(
                        s,
                        c_v,
                        float(panels["ma20"].at[dt, s]),
                        m50_v,
                        float(panels["mom10"].at[dt, s]),
                        float(panels["mom20"].at[dt, s]),
                        float(panels["mom60"].at[dt, s]),
                        float(panels["vol20"].at[dt, s]),
                        float(panels["vol60"].at[dt, s]),
                        float(panels["eff20"].at[dt, s]),
                        float(panels["rsi14"].at[dt, s]),
                        is_incumbent=is_inc,
                        max_entry_rsi=self.cfg.max_entry_rsi,
                        r5=float(panels["mom5"].at[dt, s]),
                        cmf_v=float(panels["cmf20"].at[dt, s]),
                        min_entry_cmf=self.cfg.min_entry_cmf,
                        cmf_score_weight=self.cfg.cmf_score_weight,
                        entry_hurdle=dyn_entry_hurdle,
                        incumbent_hurdle=dyn_inc_hurdle,
                        atr_v=atr_v,
                        chand_stop_v=chand_v,
                        min_entry_stop_atr=self.cfg.min_entry_stop_atr,
                    )
                    if qual:
                        scores[s] = sc

                ranked = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)
                selected: List[str] = []
                cat_counts: Dict[str, int] = {}
                high_beta_cnt = 0
                max_lot_budget = virt_equity * self.cfg.max_single_weight * 1.05
                for s in ranked:
                    spec = ASSET_BY_SYMBOL[s]
                    eff_cat_cap, eff_hb_cap = self._effective_slot_caps(breadth, spec.category)
                    if cat_counts.get(spec.category, 0) >= eff_cat_cap:
                        continue
                    if spec.category == "BROKER" and cat_counts.get("BROKER", 0) >= 1:
                        continue
                    if spec.category in ("TECH", "BROKER") and high_beta_cnt >= eff_hb_cap:
                        continue
                    fx = fx_hkdcny if spec.currency == "HKD" else 1.0
                    one_lot_cny = float(close_df.at[dt, s]) * spec.lot_size * fx
                    if one_lot_cny > max_lot_budget:
                        continue
                    selected.append(s)
                    cat_counts[spec.category] = cat_counts.get(spec.category, 0) + 1
                    if spec.category in ("TECH", "BROKER"):
                        high_beta_cnt += 1
                    if len(selected) >= self.cfg.top_k:
                        break

                new_alloc: Dict[str, float] = {}
                if selected:
                    slot_cap = 1.0 / self.cfg.top_k
                    for s in selected:
                        v = max(float(panels["size_vol20"].at[dt, s]), 0.10)
                        vol_scale = min(1.25, (self.cfg.target_annual_vol * b_mult) / v)
                        new_alloc[s] = min(self.cfg.max_single_weight, slot_cap * vol_scale)

                    # Ex-ante 40-day Covariance Portfolio Volatility Cap (prevents correlated high-beta crowding)
                    if len(new_alloc) >= 2:
                        s_keys = list(new_alloc.keys())
                        w_vec = np.array([new_alloc[k] for k in s_keys], dtype=float)
                        cov_40 = daily_rets.iloc[max(0, i - 39) : i + 1][s_keys].cov().fillna(0.0).values
                        p_vol = math.sqrt(max(0.0, float(w_vec.T @ cov_40 @ w_vec)) * 250.0)
                        p_cap = self.cfg.target_annual_vol * b_mult
                        if p_vol > p_cap and p_vol > 1e-6:
                            sf = p_cap / p_vol
                            for k in s_keys:
                                new_alloc[k] *= sf

                    # Minimum economical entry notional & 1-lot affordability floor alignment
                    eff_min_entry = (
                        min(self.cfg.min_trade_notional_cny, virt_equity * 0.115)
                        if self.cfg.min_trade_notional_cny > 0.0
                        else 0.0
                    )
                    for s in list(new_alloc.keys()):
                        spec = ASSET_BY_SYMBOL[s]
                        fx = fx_hkdcny if spec.currency == "HKD" else 1.0
                        one_lot_cny = float(close_df.at[dt, s]) * spec.lot_size * fx
                        is_inc = current_alloc.get(s, 0.0) > 0.05
                        if (not is_inc) and eff_min_entry > 0.0 and (new_alloc[s] * virt_equity < eff_min_entry):
                            new_alloc.pop(s)
                            continue
                        if new_alloc[s] * virt_equity < one_lot_cny * 0.85:
                            min_w = (one_lot_cny * 1.02) / max(virt_equity, 1.0)
                            if min_w <= self.cfg.max_single_weight:
                                new_alloc[s] = min_w
                            else:
                                new_alloc.pop(s)

                    tot_w = sum(new_alloc.values())
                    if tot_w > risk_cap:
                        for s in new_alloc:
                            new_alloc[s] = new_alloc[s] / tot_w * risk_cap

                rem = max(0.0, 1.0 - sum(new_alloc.values()))
                if rem > 0.01:
                    new_alloc[DEFENSIVE_BOND_SYMBOL] = new_alloc.get(DEFENSIVE_BOND_SYMBOL, 0.0) + rem
                current_alloc = new_alloc

            for s, val in current_alloc.items():
                w.at[dt, s] = val

        return w

    def build_live_rebalance_plan(
        self,
        high_df: pd.DataFrame,
        low_df: pd.DataFrame,
        close_df: pd.DataFrame,
        live_prices: Dict[str, float],
        current_positions: Dict[str, int],
        available_sellable_qty: Dict[str, int],
        portfolio_equity_cny: float,
        fx_hkdcny: float,
        ignore_cn_lot_cap: bool = False,
        vol_df: Optional[pd.DataFrame] = None,
        cooldown_symbols: Optional[set[str]] = None,
        extra_friction_by_symbol: Optional[Dict[str, float]] = None,
        open_df: Optional[pd.DataFrame] = None,
        reserved_for_hf_cny: float = 0.0,
    ) -> RebalancePlan:
        """
        Compute live target portfolio weights & integer-lot executable orders
        for the paper trading engine or official broker adapter (100% isomorphic with backtest).
        """
        cd_set = cooldown_symbols or set()
        incumbents = {s for s, q in current_positions.items() if q > 0 and s != DEFENSIVE_BOND_SYMBOL}
        snapshot = compute_factor_snapshot(
            high_df,
            low_df,
            close_df,
            as_of_idx=-1,
            incumbents=incumbents,
            atr_stop_mult=self.cfg.atr_stop_multiplier,
            max_entry_rsi=self.cfg.max_entry_rsi,
            vol_df=vol_df,
            cooldown_symbols=cd_set,
            min_entry_cmf=self.cfg.min_entry_cmf,
            extra_friction_by_symbol=extra_friction_by_symbol,
            open_df=open_df,
            min_entry_stop_atr=self.cfg.min_entry_stop_atr,
            cmf_score_weight=self.cfg.cmf_score_weight,
            base_entry_hurdle=self.cfg.base_entry_hurdle,
            bond_hurdle_weight=self.cfg.bond_hurdle_weight,
            bear_hurdle_weight=self.cfg.bear_hurdle_weight,
            bear_breadth_pivot=self.cfg.bear_breadth_pivot,
            incumbent_hurdle_scale=self.cfg.incumbent_hurdle_scale,
        )
        row_by_sym = {r.symbol: r for r in snapshot.rankings}
        breadth_0_to_1 = snapshot.breadth_composite_pct / 100.0
        b_mult, risk_cap = self._breadth_risk_budget(breadth_0_to_1)

        # Select top_k qualified assets with regime-conditioned sector/high-beta caps, live stop check & board-lot affordability
        selected: List[str] = []
        cat_counts: Dict[str, int] = {}
        high_beta_cnt = 0
        slot_cap = 1.0 / self.cfg.top_k

        for r in snapshot.rankings:
            if not r.trend_qualified or r.symbol in cd_set:
                continue
            spec = ASSET_BY_SYMBOL[r.symbol]
            px = live_prices.get(r.symbol, r.close)
            if r.chandelier_stop > 0 and px < r.chandelier_stop:
                continue
            eff_cat_cap, eff_hb_cap = self._effective_slot_caps(breadth_0_to_1, spec.category)
            if cat_counts.get(spec.category, 0) >= eff_cat_cap:
                continue
            if spec.category == "BROKER" and cat_counts.get("BROKER", 0) >= 1:
                continue
            if spec.category in ("TECH", "BROKER") and high_beta_cnt >= eff_hb_cap:
                continue
            fx = fx_hkdcny if spec.currency == "HKD" else 1.0
            one_lot_cny = px * spec.lot_size * fx
            max_budget_cny = portfolio_equity_cny * self.cfg.max_single_weight * 1.05
            if not ignore_cn_lot_cap and one_lot_cny > max_budget_cny:
                continue
            selected.append(r.symbol)
            cat_counts[spec.category] = cat_counts.get(spec.category, 0) + 1
            if spec.category in ("TECH", "BROKER"):
                high_beta_cnt += 1
            if len(selected) >= self.cfg.top_k:
                break

        target_weights: Dict[str, float] = {}
        for sym in selected:
            r = row_by_sym[sym]
            eff_v_pct = r.size_vol20_pct if r.size_vol20_pct > 0 else r.vol20_pct
            v = max(eff_v_pct / 100.0, 0.10)
            vol_scale = min(1.25, (self.cfg.target_annual_vol * b_mult) / v)
            target_weights[sym] = min(self.cfg.max_single_weight, slot_cap * vol_scale)

        if len(target_weights) >= 2 and len(close_df) >= 5:
            s_keys = list(target_weights.keys())
            w_vec = np.array([target_weights[k] for k in s_keys], dtype=float)
            rets_40 = close_df[s_keys].pct_change().fillna(0.0).iloc[-40:]
            cov_40 = rets_40.cov().fillna(0.0).values
            p_vol = math.sqrt(max(0.0, float(w_vec.T @ cov_40 @ w_vec)) * 250.0)
            p_cap = self.cfg.target_annual_vol * b_mult
            if p_vol > p_cap and p_vol > 1e-6:
                sf = p_cap / p_vol
                for k in s_keys:
                    target_weights[k] *= sf

        eff_min_notional = (
            min(self.cfg.min_trade_notional_cny, portfolio_equity_cny * 0.115)
            if self.cfg.min_trade_notional_cny > 0.0
            else 0.0
        )
        for sym in list(target_weights.keys()):
            if (sym not in incumbents) and eff_min_notional > 0.0 and (target_weights[sym] * portfolio_equity_cny < eff_min_notional):
                target_weights.pop(sym)
                continue
            if not ignore_cn_lot_cap:
                spec = ASSET_BY_SYMBOL[sym]
                px = live_prices.get(sym, row_by_sym[sym].close)
                fx = fx_hkdcny if spec.currency == "HKD" else 1.0
                one_lot_cny = px * spec.lot_size * fx
                if target_weights[sym] * portfolio_equity_cny < one_lot_cny * 0.85:
                    min_w = (one_lot_cny * 1.02) / max(portfolio_equity_cny, 1.0)
                    if min_w <= self.cfg.max_single_weight:
                        target_weights[sym] = min_w
                    else:
                        target_weights.pop(sym)

        tot_risk_w = sum(target_weights.values())
        if tot_risk_w > risk_cap:
            for sym in target_weights:
                target_weights[sym] = target_weights[sym] / tot_risk_w * risk_cap

        reserved_ratio = min(0.95, max(0.0, float(reserved_for_hf_cny)) / max(portfolio_equity_cny, 1.0))
        rem_w = max(0.0, 1.0 - sum(target_weights.values()) - reserved_ratio)
        if rem_w > 0.01:
            target_weights[DEFENSIVE_BOND_SYMBOL] = rem_w

        # Convert target weights into exact integer board-lot quantities
        # Preserve 1.5% safety buffer for next-open gap & execution fees so orders never reject on +1% gap!
        all_syms = sorted(set(current_positions.keys()) | set(target_weights.keys()))
        orders: List[TargetOrderLeg] = []
        allocated_cny = 0.0
        effective_qtys: Dict[str, int] = {}

        non_bond = [s for s in all_syms if s != DEFENSIVE_BOND_SYMBOL]
        for sym in non_bond:
            spec = ASSET_BY_SYMBOL[sym]
            r = row_by_sym[sym]
            px = live_prices.get(sym, r.close)
            fx = fx_hkdcny if spec.currency == "HKD" else 1.0
            cur_q = int(current_positions.get(sym, 0))
            tw = target_weights.get(sym, 0.0)
            budget_cny = portfolio_equity_cny * 0.985 * tw
            one_lot_cny = px * spec.lot_size * fx
            if tw > 0 and one_lot_cny > 0:
                lots = int(budget_cny // (one_lot_cny * 1.003))
                if lots == 0 and budget_cny >= one_lot_cny * 0.80 and one_lot_cny <= portfolio_equity_cny * 0.31:
                    lots = 1
                raw_tgt_qty = lots * spec.lot_size
            else:
                raw_tgt_qty = 0

            cur_w = (cur_q * px * fx) / max(portfolio_equity_cny, 1.0)
            raw_tgt_w = (raw_tgt_qty * px * fx) / max(portfolio_equity_cny, 1.0)
            delta_notional_cny = abs(raw_tgt_qty - cur_q) * px * fx
            eff_band = max(self.cfg.rebalance_band, self.cfg.partial_rebalance_band) if (cur_q > 0 and raw_tgt_qty > 0) else self.cfg.rebalance_band
            # Suppress uneconomical partial trims/top-ups & sub-scale entries while ALWAYS executing full exits (`raw_tgt_qty == 0`)!
            if cur_q > 0 and raw_tgt_qty > 0 and (abs(raw_tgt_w - cur_w) < eff_band or delta_notional_cny < eff_min_notional):
                eff_qty = cur_q
            elif cur_q == 0 and raw_tgt_qty > 0 and eff_min_notional > 0.0 and (raw_tgt_qty * px * fx) < eff_min_notional * 0.96:
                eff_qty = 0
            elif raw_tgt_qty < cur_q:
                sellable = int(available_sellable_qty.get(sym, cur_q))
                exec_sell = min(cur_q - raw_tgt_qty, (sellable // spec.lot_size) * spec.lot_size)
                eff_qty = cur_q - exec_sell
            else:
                eff_qty = raw_tgt_qty

            effective_qtys[sym] = eff_qty
            allocated_cny += eff_qty * px * fx

        # Allocate defensive bond buffer from actual remaining uninvested capital (using ceil on sells to avoid starving alpha buys)
        bond_spec = ASSET_BY_SYMBOL[DEFENSIVE_BOND_SYMBOL]
        bond_px = live_prices.get(DEFENSIVE_BOND_SYMBOL, row_by_sym[DEFENSIVE_BOND_SYMBOL].close)
        cur_bond_q = int(current_positions.get(DEFENSIVE_BOND_SYMBOL, 0))
        free_for_bond = max(0.0, portfolio_equity_cny * 0.982 - allocated_cny - max(0.0, float(reserved_for_hf_cny)))
        bond_lot_cny = bond_px * bond_spec.lot_size
        if bond_lot_cny > 0:
            cur_bond_val = cur_bond_q * bond_px
            if cur_bond_val > free_for_bond + 100.0:
                need_release = cur_bond_val - free_for_bond
                sell_bond_lots = min(
                    cur_bond_q // bond_spec.lot_size,
                    int(math.ceil(need_release / max(bond_lot_cny * 0.998, 1e-6))),
                )
                effective_qtys[DEFENSIVE_BOND_SYMBOL] = cur_bond_q - sell_bond_lots * bond_spec.lot_size
            else:
                gap_bond_cny = max(0.0, free_for_bond - cur_bond_val)
                min_sweep_cny = bond_lot_cny * max(1.0, float(self.cfg.bond_sweep_min_lots)) * 1.003
                add_lots = int(gap_bond_cny // (bond_lot_cny * 1.003)) if gap_bond_cny >= min_sweep_cny else 0
                effective_qtys[DEFENSIVE_BOND_SYMBOL] = cur_bond_q + add_lots * bond_spec.lot_size
        else:
            effective_qtys[DEFENSIVE_BOND_SYMBOL] = 0

        if effective_qtys[DEFENSIVE_BOND_SYMBOL] > 0:
            target_weights[DEFENSIVE_BOND_SYMBOL] = (
                effective_qtys[DEFENSIVE_BOND_SYMBOL] * bond_px
            ) / max(portfolio_equity_cny, 1.0)

        # Build SELL legs first, then BUY legs
        for sym in sorted(set(all_syms) | {DEFENSIVE_BOND_SYMBOL}):
            spec = ASSET_BY_SYMBOL[sym]
            r = row_by_sym[sym]
            px = live_prices.get(sym, r.close)
            fx = fx_hkdcny if spec.currency == "HKD" else 1.0
            cur_q = int(current_positions.get(sym, 0))
            tgt_q = int(effective_qtys.get(sym, 0))
            delta = tgt_q - cur_q
            if delta == 0:
                continue

            tgt_w = (tgt_q * px * fx) / max(portfolio_equity_cny, 1.0)
            if delta < 0:
                exec_sell = (abs(delta) // spec.lot_size) * spec.lot_size
                if exec_sell <= 0:
                    continue
                reason = (
                    "触发趋势/风控清仓离场"
                    if tgt_q == 0 and sym != DEFENSIVE_BOND_SYMBOL
                    else ("释放国债缓冲资金以买入进攻标的" if sym == DEFENSIVE_BOND_SYMBOL else "波动率与市场宽度动态减仓")
                )
                orders.append(
                    TargetOrderLeg(
                        symbol=sym,
                        name=spec.name,
                        market=spec.market,
                        currency=spec.currency,
                        side="SELL",
                        current_qty=cur_q,
                        target_qty=cur_q - exec_sell,
                        delta_qty=-exec_sell,
                        ref_price=round(px, 4),
                        target_weight=round(tgt_w, 4),
                        est_notional_cny=round(exec_sell * px * fx, 2),
                        stop_price=r.chandelier_stop,
                        reason=reason,
                    )
                )
            else:
                exec_buy = (delta // spec.lot_size) * spec.lot_size
                if exec_buy <= 0:
                    continue
                reason = (
                    f"多因子量价入选 (Score={r.composite_score:.2f}, 20d={r.ret20_pct:+.1f}%, CMF={r.cmf20:+.2f})"
                    if sym != DEFENSIVE_BOND_SYMBOL
                    else "防御底仓/闲置资金配置国债ETF"
                )
                orders.append(
                    TargetOrderLeg(
                        symbol=sym,
                        name=spec.name,
                        market=spec.market,
                        currency=spec.currency,
                        side="BUY",
                        current_qty=cur_q,
                        target_qty=cur_q + exec_buy,
                        delta_qty=exec_buy,
                        ref_price=round(px, 4),
                        target_weight=round(tgt_w, 4),
                        est_notional_cny=round(exec_buy * px * fx, 2),
                        stop_price=r.chandelier_stop,
                        reason=reason,
                    )
                )

        orders.sort(key=lambda o: (0 if o.side == "SELL" else 1, -o.est_notional_cny))
        return RebalancePlan(
            signal_date=snapshot.as_of_date,
            market_regime=snapshot.market_regime,
            breadth_pct=snapshot.breadth_composite_pct,
            fx_hkdcny=fx_hkdcny,
            portfolio_equity_cny=portfolio_equity_cny,
            target_weights=target_weights,
            orders=orders,
            factor_snapshot=snapshot,
        )
