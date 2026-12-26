"""
AH-Structural-MultiFactor-Alpha Strategy Engine.

Core Empirical Mechanisms validated on 2024-2026 A-Share + HK Market Data:
1. Multi-Horizon Risk-Adjusted Momentum (10d/20d/60d return-to-vol + Kaufman path efficiency)
2. Absolute Dual-Trend Qualification (Close >= MA50 and Close >= 0.985 * MA20)
3. Anti-Crowding Sector Cap (`max_per_category = 2`) across CN & HK markets
4. Volatility-Targeted Position Sizing (`target_annual_vol = 18%`, single-asset cap `30%`)
5. Daily Chandelier ATR-14 Trailing Stop + MA50 Breakdown Protection + 5-day Whipsaw Cooldown
6. Lot-Size & FX-Aware Target Share Converter (respects exact 100/200/500/1000 integer board lots!)
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, List, Optional

import pandas as pd

from ah_quant.strategy.factors import (
    FactorSnapshot,
    compute_factor_panels,
    compute_factor_snapshot,
    score_single_asset,
)
from ah_quant.universe import ASSET_BY_SYMBOL, DEFENSIVE_BOND_SYMBOL


@dataclass
class StrategyConfig:
    top_k: int = 4
    max_per_category: int = 2
    rebalance_interval_days: int = 5
    rebalance_band: float = 0.04
    target_annual_vol: float = 0.18
    max_single_weight: float = 0.30
    atr_stop_multiplier: float = 3.0
    max_entry_rsi: float = 82.0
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

    def generate_historical_weights(
        self,
        high_df: pd.DataFrame,
        low_df: pd.DataFrame,
        close_df: pd.DataFrame,
        reference_capital_cny: float = 200_000.0,
        fx_hkdcny: float = 0.88,
    ) -> pd.DataFrame:
        """
        Generate causal daily target weights matrix `W[t, symbol]` computed strictly
        at Day `t` close (to be executed at Day `t+1` open).
        """
        panels = compute_factor_panels(high_df, low_df, close_df)
        candidates = [s for s in close_df.columns if ASSET_BY_SYMBOL[s].category != "BOND"]

        w = pd.DataFrame(0.0, index=close_df.index, columns=close_df.columns)
        current_alloc: Dict[str, float] = {DEFENSIVE_BOND_SYMBOL: 1.0}
        cooldown: Dict[str, int] = {s: 0 for s in close_df.columns}

        for i, dt in enumerate(close_df.index):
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
                scores: Dict[str, float] = {}
                for s in candidates:
                    if cooldown[s] > 0:
                        continue
                    qual, sc = score_single_asset(
                        s,
                        float(close_df.at[dt, s]),
                        float(panels["ma20"].at[dt, s]),
                        float(panels["ma50"].at[dt, s]),
                        float(panels["mom10"].at[dt, s]),
                        float(panels["mom20"].at[dt, s]),
                        float(panels["mom60"].at[dt, s]),
                        float(panels["vol20"].at[dt, s]),
                        float(panels["vol60"].at[dt, s]),
                        float(panels["eff20"].at[dt, s]),
                        float(panels["rsi14"].at[dt, s]),
                        is_incumbent=(current_alloc.get(s, 0.0) > 0.05),
                        max_entry_rsi=self.cfg.max_entry_rsi,
                    )
                    if qual:
                        scores[s] = sc

                ranked = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)
                selected: List[str] = []
                cat_counts: Dict[str, int] = {}
                max_lot_budget = reference_capital_cny * self.cfg.max_single_weight * 1.15
                for s in ranked:
                    spec = ASSET_BY_SYMBOL[s]
                    if cat_counts.get(spec.category, 0) >= self.cfg.max_per_category:
                        continue
                    fx = fx_hkdcny if spec.currency == "HKD" else 1.0
                    one_lot_cny = float(close_df.at[dt, s]) * spec.lot_size * fx
                    if one_lot_cny > max_lot_budget:
                        continue
                    selected.append(s)
                    cat_counts[spec.category] = cat_counts.get(spec.category, 0) + 1
                    if len(selected) >= self.cfg.top_k:
                        break

                new_alloc: Dict[str, float] = {}
                if selected:
                    slot_cap = 1.0 / self.cfg.top_k
                    for s in selected:
                        v = max(float(panels["vol20"].at[dt, s]), 0.10)
                        vol_scale = min(1.20, self.cfg.target_annual_vol / v)
                        new_alloc[s] = min(self.cfg.max_single_weight, slot_cap * vol_scale)
                    tot_w = sum(new_alloc.values())
                    if tot_w > 0.98:
                        for s in new_alloc:
                            new_alloc[s] = new_alloc[s] / tot_w * 0.98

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
    ) -> RebalancePlan:
        """
        Compute live target portfolio weights & integer-lot executable orders
        for the paper trading engine or official broker adapter.
        """
        incumbents = {s for s, q in current_positions.items() if q > 0 and s != DEFENSIVE_BOND_SYMBOL}
        snapshot = compute_factor_snapshot(
            high_df,
            low_df,
            close_df,
            as_of_idx=-1,
            incumbents=incumbents,
            atr_stop_mult=self.cfg.atr_stop_multiplier,
            max_entry_rsi=self.cfg.max_entry_rsi,
        )
        row_by_sym = {r.symbol: r for r in snapshot.rankings}

        # Select top_k qualified assets with sector cap AND board-lot affordability check
        selected: List[str] = []
        cat_counts: Dict[str, int] = {}
        slot_cap = 1.0 / self.cfg.top_k

        for r in snapshot.rankings:
            if not r.trend_qualified:
                continue
            spec = ASSET_BY_SYMBOL[r.symbol]
            if cat_counts.get(spec.category, 0) >= self.cfg.max_per_category:
                continue
            px = live_prices.get(r.symbol, r.close)
            fx = fx_hkdcny if spec.currency == "HKD" else 1.0
            one_lot_cny = px * spec.lot_size * fx
            max_budget_cny = portfolio_equity_cny * self.cfg.max_single_weight * 1.15
            if not ignore_cn_lot_cap and one_lot_cny > max_budget_cny:
                continue  # Skip single board lot too large for current account size
            selected.append(r.symbol)
            cat_counts[spec.category] = cat_counts.get(spec.category, 0) + 1
            if len(selected) >= self.cfg.top_k:
                break

        target_weights: Dict[str, float] = {}
        for sym in selected:
            r = row_by_sym[sym]
            v = max(r.vol20_pct / 100.0, 0.10)
            vol_scale = min(1.20, self.cfg.target_annual_vol / v)
            target_weights[sym] = min(self.cfg.max_single_weight, slot_cap * vol_scale)

        tot_risk_w = sum(target_weights.values())
        if tot_risk_w > 0.98:
            for sym in target_weights:
                target_weights[sym] = target_weights[sym] / tot_risk_w * 0.98

        rem_w = max(0.0, 1.0 - sum(target_weights.values()))
        if rem_w > 0.02:
            target_weights[DEFENSIVE_BOND_SYMBOL] = rem_w

        # Convert target weights into exact integer board-lot quantities
        all_syms = sorted(set(current_positions.keys()) | set(target_weights.keys()))
        orders: List[TargetOrderLeg] = []
        allocated_cny = 0.0
        target_qtys: Dict[str, int] = {}

        # First compute risk assets integer lots, then park remaining cash in Treasury Bond ETF (if >= 1 lot)
        non_bond = [s for s in all_syms if s != DEFENSIVE_BOND_SYMBOL]
        for sym in non_bond:
            spec = ASSET_BY_SYMBOL[sym]
            r = row_by_sym[sym]
            px = live_prices.get(sym, r.close)
            fx = fx_hkdcny if spec.currency == "HKD" else 1.0
            tw = target_weights.get(sym, 0.0)
            budget_cny = portfolio_equity_cny * tw
            one_lot_cny = px * spec.lot_size * fx
            if tw > 0 and one_lot_cny > 0:
                lots = int(budget_cny // one_lot_cny)
                # Round up to 1 lot if close to 1 lot and within single-asset cap
                if lots == 0 and budget_cny >= one_lot_cny * 0.75 and one_lot_cny <= portfolio_equity_cny * 0.33:
                    lots = 1
                tgt_qty = lots * spec.lot_size
            else:
                tgt_qty = 0
            target_qtys[sym] = tgt_qty
            allocated_cny += tgt_qty * px * fx

        # Allocate defensive bond buffer from actual remaining uninvested capital (keeps ~2% cash cushion for fees)
        bond_spec = ASSET_BY_SYMBOL[DEFENSIVE_BOND_SYMBOL]
        bond_px = live_prices.get(DEFENSIVE_BOND_SYMBOL, row_by_sym[DEFENSIVE_BOND_SYMBOL].close)
        free_for_bond = max(0.0, portfolio_equity_cny * 0.975 - allocated_cny)
        bond_lot_cny = bond_px * bond_spec.lot_size
        bond_lots = int(free_for_bond // bond_lot_cny) if bond_lot_cny > 0 else 0
        target_qtys[DEFENSIVE_BOND_SYMBOL] = bond_lots * bond_spec.lot_size
        if target_qtys[DEFENSIVE_BOND_SYMBOL] > 0:
            target_weights[DEFENSIVE_BOND_SYMBOL] = (target_qtys[DEFENSIVE_BOND_SYMBOL] * bond_px) / max(portfolio_equity_cny, 1.0)

        # Build SELL legs first, then BUY legs (respecting rebalance band & T+1 sellable shares)
        for sym in sorted(set(all_syms) | {DEFENSIVE_BOND_SYMBOL}):
            spec = ASSET_BY_SYMBOL[sym]
            r = row_by_sym[sym]
            px = live_prices.get(sym, r.close)
            fx = fx_hkdcny if spec.currency == "HKD" else 1.0
            cur_q = int(current_positions.get(sym, 0))
            tgt_q = int(target_qtys.get(sym, 0))
            delta = tgt_q - cur_q
            if delta == 0:
                continue

            cur_w = (cur_q * px * fx) / max(portfolio_equity_cny, 1.0)
            tgt_w = (tgt_q * px * fx) / max(portfolio_equity_cny, 1.0)
            # Suppress micro-churn within rebalance band unless full exit or fresh entry
            if cur_q > 0 and tgt_q > 0 and abs(tgt_w - cur_w) < self.cfg.rebalance_band:
                continue

            if delta < 0:
                sellable = int(available_sellable_qty.get(sym, cur_q))
                exec_sell = min(abs(delta), (sellable // spec.lot_size) * spec.lot_size)
                if exec_sell <= 0:
                    continue
                reason = (
                    "触发趋势/风控清仓离场"
                    if tgt_q == 0 and sym != DEFENSIVE_BOND_SYMBOL
                    else ("释放国债缓冲资金以买入进攻标的" if sym == DEFENSIVE_BOND_SYMBOL else "波动率目标动态减仓")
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
                    f"多因子评分入选 (Score={r.composite_score:.2f}, 20d={r.ret20_pct:+.1f}%, Vol={r.vol20_pct:.1f}%)"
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

        # Order execution priority: SELLs before BUYs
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
