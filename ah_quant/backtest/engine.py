"""
Institutional Multi-Strategy Backtest & Empirical Discovery Suite (2024-2026).

Strictly enforces:
- Signal at Day T Close -> Fill at Day T+1 Open (zero lookahead bias)
- Exchange-open calendar gating (CN holidays vs HK holidays handled independently)
- Exact CN/HK commissions, stamp duties, exchange levies, and market-impact slippage
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from ah_quant.data.market_data import MarketDataProvider
from ah_quant.strategy.factors import calc_rsi
from ah_quant.strategy.structural_alpha import AHStructuralAlphaStrategy, StrategyConfig
from ah_quant.universe import (
    ASSET_BY_SYMBOL,
    DEFENSIVE_BOND_SYMBOL,
    HK_LIVE_PLATFORM_FEE_HKD,
    compute_execution_fees,
)


def compute_performance_metrics(
    nav: pd.Series, start_date: str = "2024-01-01", end_date: str = "2026-12-31"
) -> Dict[str, float]:
    sub = nav.loc[start_date:end_date].dropna()
    if len(sub) < 5:
        return {}
    sub = sub / sub.iloc[0]
    rets = sub.pct_change().dropna()
    n_days = len(rets)
    ann = 250.0
    tot = float(sub.iloc[-1] - 1.0)
    cagr = float(sub.iloc[-1] ** (ann / max(n_days, 1)) - 1.0)
    vol = float(rets.std() * math.sqrt(ann)) if rets.std() > 0 else 0.0
    rf = 0.018
    sharpe = float((cagr - rf) / vol) if vol > 1e-8 else 0.0
    mar_daily = rf / ann
    downside_sq = np.minimum(rets.values - mar_daily, 0.0) ** 2
    down = float(math.sqrt(float(np.mean(downside_sq)) * ann)) if len(downside_sq) > 0 else 0.0
    sortino = float((cagr - rf) / down) if down > 1e-8 else 0.0
    dd = sub / sub.cummax() - 1.0
    mdd = float(dd.min())
    calmar = float(cagr / abs(mdd)) if abs(mdd) > 1e-8 else 0.0
    win_rate = float((rets > 0).mean())
    return {
        "total_return_pct": round(tot * 100, 2),
        "cagr_pct": round(cagr * 100, 2),
        "volatility_pct": round(vol * 100, 2),
        "sharpe": round(sharpe, 3),
        "sortino": round(sortino, 3),
        "max_drawdown_pct": round(mdd * 100, 2),
        "calmar": round(calmar, 3),
        "daily_win_rate_pct": round(win_rate * 100, 2),
    }


def simulate_weight_schedule(
    weights_df: pd.DataFrame,
    open_df: pd.DataFrame,
    close_df: pd.DataFrame,
    traded_df: pd.DataFrame,
    initial_capital_cny: float = 200_000.0,
    fx_hkdcny: float = 0.88,
    rebalance_band: float = 0.04,
    hk_platform_fee_hkd: float = HK_LIVE_PLATFORM_FEE_HKD,
    partial_rebalance_band: float = 0.08,
    min_trade_notional_cny: float = 20_000.0,
    bond_sweep_min_lots: float = 1.4,
) -> Tuple[pd.Series, List[dict]]:
    """
    Simulate daily close-signal -> next-open integer-lot portfolio execution
    with exact CN/HK live fee schedules (`HK$15/order` platform fee, CCASS min `HK$2`,
    stamp duties, exchange levies), slippage, and non-exit micro-churn hysteresis.
    """
    dates = close_df.index
    symbols = list(close_df.columns)
    cash_cny = float(initial_capital_cny)
    holdings: Dict[str, int] = {s: 0 for s in symbols}
    nav_records: List[Tuple[pd.Timestamp, float]] = []
    trades: List[dict] = []
    pending_w: Dict[str, float] | None = None

    for idx_d, dt in enumerate(dates):
        if pending_w is not None:
            open_px_cny = {}
            raw_open = {}
            for s in symbols:
                spec = ASSET_BY_SYMBOL[s]
                fx = fx_hkdcny if spec.currency == "HKD" else 1.0
                px = float(open_df.at[dt, s]) if traded_df.at[dt, s] else float(close_df.at[dt, s])
                raw_open[s] = px
                open_px_cny[s] = px * fx

            port_val = cash_cny + sum(holdings[s] * open_px_cny[s] for s in symbols)
            eff_min_notional = (
                min(float(min_trade_notional_cny), port_val * 0.115)
                if min_trade_notional_cny > 0.0
                else 0.0
            )
            eff_partial_band = max(float(rebalance_band), float(partial_rebalance_band))

            # 1. Execute non-bond SELL legs first (with CN Limit-Down guard; full exits ALWAYS execute!)
            for s in symbols:
                if s == DEFENSIVE_BOND_SYMBOL or not traded_df.at[dt, s] or holdings[s] <= 0:
                    continue
                spec = ASSET_BY_SYMBOL[s]
                if spec.price_limit_pct is not None and idx_d > 0:
                    prev_c = float(close_df.iat[idx_d - 1, close_df.columns.get_loc(s)])
                    dec = 3 if spec.asset_type == "ETF" else 2
                    lim_dn = round(prev_c * (1.0 - spec.price_limit_pct) + 1e-9, dec)
                    if raw_open[s] <= lim_dn + 1e-6:
                        continue
                fx = fx_hkdcny if spec.currency == "HKD" else 1.0
                cur_val = holdings[s] * open_px_cny[s]
                cur_w = cur_val / port_val if port_val > 0 else 0.0
                tgt_w = pending_w.get(s, 0.0)
                sell_band = eff_partial_band if tgt_w > 0.0 else rebalance_band
                if (cur_w - tgt_w > sell_band) or (tgt_w == 0.0 and holdings[s] > 0):
                    sell_val_cny = cur_val if tgt_w == 0.0 else max(0.0, cur_val - tgt_w * port_val)
                    one_lot_cny = raw_open[s] * spec.lot_size * fx
                    sell_lots = (
                        holdings[s] // spec.lot_size
                        if tgt_w == 0.0
                        else min(holdings[s] // spec.lot_size, int(sell_val_cny // max(one_lot_cny, 1e-6)))
                    )
                    sell_qty = sell_lots * spec.lot_size
                    if tgt_w > 0.0 and sell_qty < holdings[s] and (sell_qty * raw_open[s] * fx) < eff_min_notional:
                        continue
                    if sell_qty > 0:
                        fee = compute_execution_fees(spec, "SELL", raw_open[s], sell_qty, hk_platform_fee_hkd=hk_platform_fee_hkd)
                        proceeds_cny = (fee.effective_price * sell_qty - fee.total_fee) * fx
                        holdings[s] -= sell_qty
                        cash_cny += proceeds_cny
                        trades.append(
                            {
                                "date": str(dt.date()),
                                "symbol": s,
                                "name": spec.name,
                                "market": spec.market,
                                "side": "SELL",
                                "qty": sell_qty,
                                "fill_price": fee.effective_price,
                                "fee_cny": round(fee.total_fee * fx, 2),
                            }
                        )

            # 2. Identify non-bond Alpha BUY candidates (with CN Limit-Up guard & non-exit minimum notional hurdle)
            buy_reqs = []
            for s in symbols:
                if s == DEFENSIVE_BOND_SYMBOL or not traded_df.at[dt, s]:
                    continue
                spec = ASSET_BY_SYMBOL[s]
                if spec.price_limit_pct is not None and idx_d > 0:
                    prev_c = float(close_df.iat[idx_d - 1, close_df.columns.get_loc(s)])
                    dec = 3 if spec.asset_type == "ETF" else 2
                    lim_up = round(prev_c * (1.0 + spec.price_limit_pct) + 1e-9, dec)
                    if raw_open[s] >= lim_up - 1e-6:
                        continue
                cur_val = holdings[s] * open_px_cny[s]
                cur_w = cur_val / port_val if port_val > 0 else 0.0
                tgt_w = pending_w.get(s, 0.0)
                buy_band = eff_partial_band if holdings[s] > 0 else rebalance_band
                if tgt_w - cur_w > buy_band:
                    need_cny = tgt_w * port_val - cur_val
                    if eff_min_notional > 0.0 and need_cny < eff_min_notional:
                        continue
                    buy_reqs.append((s, need_cny))

            buy_reqs.sort(key=lambda x: -x[1])

            # 3. Release ONLY exact 511010.SH bond lots needed to fund executable Alpha BUYs (eliminates wash trades!)
            bond_sold_today = False
            if buy_reqs and traded_df.at[dt, DEFENSIVE_BOND_SYMBOL] and holdings[DEFENSIVE_BOND_SYMBOL] > 0:
                total_cash_required = 0.0
                for s, need_cny in buy_reqs:
                    spec = ASSET_BY_SYMBOL[s]
                    fx = fx_hkdcny if spec.currency == "HKD" else 1.0
                    one_lot_cny = raw_open[s] * spec.lot_size * fx
                    if one_lot_cny <= 0 or need_cny < one_lot_cny * 0.80:
                        continue
                    lots_est = int(need_cny // (one_lot_cny * 1.003)) or 1
                    if eff_min_notional > 0.0 and (lots_est * spec.lot_size * raw_open[s] * fx) < eff_min_notional * 0.96:
                        continue
                    fee_est = compute_execution_fees(spec, "BUY", raw_open[s], lots_est * spec.lot_size, hk_platform_fee_hkd=hk_platform_fee_hkd)
                    leg_cost = (fee_est.effective_price * lots_est * spec.lot_size + fee_est.total_fee) * fx
                    total_cash_required += max(leg_cost, min(need_cny, lots_est * one_lot_cny * 1.0031) / 0.996)

                deficit = max(0.0, total_cash_required - cash_cny)
                if deficit > 0:
                    b_spec = ASSET_BY_SYMBOL[DEFENSIVE_BOND_SYMBOL]
                    b_lot_net = raw_open[DEFENSIVE_BOND_SYMBOL] * b_spec.lot_size * 0.9994
                    sell_b_lots = min(
                        holdings[DEFENSIVE_BOND_SYMBOL] // b_spec.lot_size,
                        int(math.ceil(deficit / max(b_lot_net, 1e-6))),
                    )
                    sell_b_qty = sell_b_lots * b_spec.lot_size
                    if sell_b_qty > 0:
                        fee = compute_execution_fees(b_spec, "SELL", raw_open[DEFENSIVE_BOND_SYMBOL], sell_b_qty)
                        holdings[DEFENSIVE_BOND_SYMBOL] -= sell_b_qty
                        cash_cny += fee.effective_price * sell_b_qty - fee.total_fee
                        bond_sold_today = True
                        trades.append(
                            {
                                "date": str(dt.date()),
                                "symbol": DEFENSIVE_BOND_SYMBOL,
                                "name": b_spec.name,
                                "market": b_spec.market,
                                "side": "SELL",
                                "qty": sell_b_qty,
                                "fill_price": fee.effective_price,
                                "fee_cny": round(fee.total_fee, 2),
                            }
                        )

            # 4. Execute non-bond Alpha BUYs within settled cash
            for s, need_cny in buy_reqs:
                spec = ASSET_BY_SYMBOL[s]
                fx = fx_hkdcny if spec.currency == "HKD" else 1.0
                budget = min(need_cny, cash_cny * 0.996)
                one_lot_cny = raw_open[s] * spec.lot_size * fx
                if one_lot_cny <= 0 or budget < one_lot_cny * 0.80:
                    continue
                lots = int(budget // (one_lot_cny * 1.003))
                if lots == 0 and budget >= one_lot_cny * 0.80 and cash_cny >= one_lot_cny * 1.005:
                    lots = 1
                buy_qty = lots * spec.lot_size
                if buy_qty <= 0:
                    continue
                if eff_min_notional > 0.0 and (buy_qty * raw_open[s] * fx) < eff_min_notional * 0.96:
                    continue
                fee = compute_execution_fees(spec, "BUY", raw_open[s], buy_qty, hk_platform_fee_hkd=hk_platform_fee_hkd)
                cost_cny = (fee.effective_price * buy_qty + fee.total_fee) * fx
                if cost_cny <= cash_cny:
                    holdings[s] += buy_qty
                    cash_cny -= cost_cny
                    trades.append(
                        {
                            "date": str(dt.date()),
                            "symbol": s,
                            "name": spec.name,
                            "market": spec.market,
                            "side": "BUY",
                            "qty": buy_qty,
                            "fill_price": fee.effective_price,
                            "fee_cny": round(fee.total_fee * fx, 2),
                        }
                    )

            # 5. Park residual idle cash into 511010.SH ONLY if bonds were not sold today & cash clears sweep threshold
            if (not bond_sold_today) and traded_df.at[dt, DEFENSIVE_BOND_SYMBOL]:
                b_spec = ASSET_BY_SYMBOL[DEFENSIVE_BOND_SYMBOL]
                b_lot_cny = raw_open[DEFENSIVE_BOND_SYMBOL] * b_spec.lot_size
                min_sweep = b_lot_cny * max(1.0, float(bond_sweep_min_lots)) * 1.003
                if b_lot_cny > 0 and cash_cny * 0.985 >= min_sweep:
                    b_lots = int((cash_cny * 0.985) // (b_lot_cny * 1.003))
                    if b_lots > 0:
                        b_qty = b_lots * b_spec.lot_size
                        fee = compute_execution_fees(b_spec, "BUY", raw_open[DEFENSIVE_BOND_SYMBOL], b_qty)
                        cost_cny = fee.effective_price * b_qty + fee.total_fee
                        if cost_cny <= cash_cny:
                            holdings[DEFENSIVE_BOND_SYMBOL] += b_qty
                            cash_cny -= cost_cny
                            trades.append(
                                {
                                    "date": str(dt.date()),
                                    "symbol": DEFENSIVE_BOND_SYMBOL,
                                    "name": b_spec.name,
                                    "market": b_spec.market,
                                    "side": "BUY",
                                    "qty": b_qty,
                                    "fill_price": fee.effective_price,
                                    "fee_cny": round(fee.total_fee, 2),
                                }
                            )

        close_val = cash_cny
        for s in symbols:
            spec = ASSET_BY_SYMBOL[s]
            fx = fx_hkdcny if spec.currency == "HKD" else 1.0
            close_val += holdings[s] * float(close_df.at[dt, s]) * fx
        nav_records.append((dt, close_val))

        if dt in weights_df.index:
            row = weights_df.loc[dt]
            pending_w = {s: float(row[s]) for s in symbols if row[s] > 0}

    return pd.Series(dict(nav_records)).sort_index(), trades


def _baseline_50_50(close_df: pd.DataFrame) -> pd.DataFrame:
    w = pd.DataFrame(0.0, index=close_df.index, columns=close_df.columns)
    w["510300.SH"] = 0.50
    w["02800.HK"] = 0.50
    return w


def _baseline_dual_ma(close_df: pd.DataFrame) -> pd.DataFrame:
    ma20 = close_df.rolling(20).mean()
    ma60 = close_df.rolling(60).mean()
    risk = [s for s in close_df.columns if ASSET_BY_SYMBOL[s].category != "BOND"]
    sig = (ma20[risk] > ma60[risk]) & (close_df[risk] > ma20[risk])
    w = pd.DataFrame(0.0, index=close_df.index, columns=close_df.columns)
    for dt in close_df.index:
        act = [s for s in risk if bool(sig.at[dt, s])]
        if act:
            each = min(0.20, 1.0 / len(act))
            for s in act:
                w.at[dt, s] = each
            rem = 1.0 - each * len(act)
            if rem > 0.01:
                w.at[dt, DEFENSIVE_BOND_SYMBOL] = rem
        else:
            w.at[dt, DEFENSIVE_BOND_SYMBOL] = 1.0
    return w


def _baseline_donchian(high_df: pd.DataFrame, low_df: pd.DataFrame, close_df: pd.DataFrame) -> pd.DataFrame:
    hh20 = high_df.shift(1).rolling(20).max()
    ll10 = low_df.shift(1).rolling(10).min()
    vol20 = close_df.pct_change().rolling(20).std() * math.sqrt(250.0)
    risk = [s for s in close_df.columns if ASSET_BY_SYMBOL[s].category != "BOND"]
    state = {s: False for s in risk}
    w = pd.DataFrame(0.0, index=close_df.index, columns=close_df.columns)
    for dt in close_df.index:
        act = []
        for s in risk:
            c, h, l = close_df.at[dt, s], hh20.at[dt, s], ll10.at[dt, s]
            if pd.isna(h) or pd.isna(l):
                continue
            if not state[s] and c > h:
                state[s] = True
            elif state[s] and c < l:
                state[s] = False
            if state[s]:
                act.append(s)
        if act:
            inv_v = {s: 1.0 / max(float(vol20.at[dt, s]), 0.09) for s in act if pd.notna(vol20.at[dt, s])}
            top = sorted(inv_v.keys(), key=lambda x: inv_v[x], reverse=True)[:5]
            tot = sum(inv_v[s] for s in top)
            for s in top:
                w.at[dt, s] = inv_v[s] / tot
        else:
            w.at[dt, DEFENSIVE_BOND_SYMBOL] = 1.0
    return w


def _baseline_mean_reversion(close_df: pd.DataFrame) -> pd.DataFrame:
    ma20 = close_df.rolling(20).mean()
    lower = ma20 - 1.8 * close_df.rolling(20).std()
    rsi = calc_rsi(close_df, 14)
    risk = [s for s in close_df.columns if ASSET_BY_SYMBOL[s].category not in ("BOND", "GOLD")]
    state = {s: False for s in risk}
    w = pd.DataFrame(0.0, index=close_df.index, columns=close_df.columns)
    for dt in close_df.index:
        act = []
        for s in risk:
            c, lo, m, r = close_df.at[dt, s], lower.at[dt, s], ma20.at[dt, s], rsi.at[dt, s]
            if pd.isna(lo):
                continue
            if not state[s] and (c < lo or r < 32):
                state[s] = True
            elif state[s] and (c > m or r > 62):
                state[s] = False
            if state[s]:
                act.append(s)
        if act:
            top = sorted(act, key=lambda x: float(rsi.at[dt, x]))[:4]
            each = min(0.25, 1.0 / len(top))
            for s in top:
                w.at[dt, s] = each
            rem = 1.0 - each * len(top)
            if rem > 0.01:
                w.at[dt, DEFENSIVE_BOND_SYMBOL] = rem
        else:
            w.at[dt, DEFENSIVE_BOND_SYMBOL] = 1.0
    return w


def _baseline_pure_momentum(close_df: pd.DataFrame) -> pd.DataFrame:
    mom20 = close_df.pct_change(20)
    risk = [s for s in close_df.columns if ASSET_BY_SYMBOL[s].category != "BOND"]
    w = pd.DataFrame(0.0, index=close_df.index, columns=close_df.columns)
    last_w = None
    for idx_i, dt in enumerate(close_df.index):
        if idx_i % 5 == 0 or last_w is None:
            sc = {s: float(mom20.at[dt, s]) for s in risk if pd.notna(mom20.at[dt, s]) and mom20.at[dt, s] > 0}
            cur = {s: 0.0 for s in close_df.columns}
            if sc:
                top = sorted(sc.keys(), key=lambda x: sc[x], reverse=True)[:4]
                for s in top:
                    cur[s] = 1.0 / len(top)
            else:
                cur[DEFENSIVE_BOND_SYMBOL] = 1.0
            last_w = cur
        for s, val in last_w.items():
            w.at[dt, s] = val
    return w


def compute_monthly_returns(nav: pd.Series, start_date: str = "2024-01-01") -> Dict[str, Dict[str, float]]:
    sub = nav.loc[start_date:].dropna()
    monthly = sub.resample("ME").last()
    first_val = sub.iloc[0]
    out: Dict[str, Dict[str, float]] = {}
    prev = first_val
    for dt, val in monthly.items():
        yr = str(dt.year)
        mo = f"{dt.month:02d}"
        ret_pct = round((float(val) / float(prev) - 1.0) * 100.0, 2)
        out.setdefault(yr, {})[mo] = ret_pct
        prev = val
    return out


def run_full_empirical_suite(output_dir: Path | None = None, initial_capital_cny: float = 200_000.0) -> dict:
    """Run all 6 strategy comparisons (2024-2026) with exact integer-lot simulation and export JSON report."""
    provider = MarketDataProvider()
    open_df, high_df, low_df, close_df, vol_df, traded_df = provider.load_universe_panels("2023-01-01")
    fx = provider.fetch_fx_hkdcny()

    alpha_strat = AHStructuralAlphaStrategy(StrategyConfig())
    candidates = [
        (
            "AH_Structural_Alpha",
            "A+H结构化多因子量价+国债机会成本阈值+实盘费率迟滞控仓 (v2.2主策略)",
            alpha_strat.generate_historical_weights(
                high_df,
                low_df,
                close_df,
                reference_capital_cny=initial_capital_cny,
                fx_hkdcny=fx,
                vol_df=vol_df,
                open_df=open_df,
            ),
        ),
        ("Benchmark_50CN_50HK", "50%沪深300ETF + 50%盈富基金 (A+H双市场基准)", _baseline_50_50(close_df)),
        ("Pure_CS_Momentum", "纯截面20日动量Top4轮动 (无风控/无行业上限)", _baseline_pure_momentum(close_df)),
        ("Donchian_Turtle", "20日唐奇安突破 + 逆波动加权 (海龟改良)", _baseline_donchian(high_df, low_df, close_df)),
        ("Dual_MA_Trend", "经典双均线趋势跟踪 (MA20/MA60)", _baseline_dual_ma(close_df)),
        ("Bollinger_RSI_MeanRev", "布林带+RSI14超跌均值回归", _baseline_mean_reversion(close_df)),
    ]

    comparison = []
    curves = {}
    alpha_trades = []
    alpha_monthly = {}

    for key, label, w_df in candidates:
        is_alpha = key == "AH_Structural_Alpha"
        nav, trades = simulate_weight_schedule(
            w_df,
            open_df,
            close_df,
            traded_df,
            initial_capital_cny=initial_capital_cny,
            fx_hkdcny=fx,
            rebalance_band=alpha_strat.cfg.rebalance_band if is_alpha else 0.04,
            hk_platform_fee_hkd=HK_LIVE_PLATFORM_FEE_HKD,
            partial_rebalance_band=alpha_strat.cfg.partial_rebalance_band if is_alpha else 0.04,
            min_trade_notional_cny=alpha_strat.cfg.min_trade_notional_cny if is_alpha else 0.0,
            bond_sweep_min_lots=alpha_strat.cfg.bond_sweep_min_lots if is_alpha else 1.0,
        )
        sub_nav = nav.loc["2024-01-01":]
        norm_nav = (sub_nav / sub_nav.iloc[0]).round(4)
        curves[key] = {str(d.date()): float(v) for d, v in norm_nav.items()}

        m_full = compute_performance_metrics(nav, "2024-01-01", "2026-12-31")
        m_is = compute_performance_metrics(nav, "2024-01-01", "2025-06-30")
        m_oos = compute_performance_metrics(nav, "2025-07-01", "2026-12-31")
        m_24 = compute_performance_metrics(nav, "2024-01-01", "2024-12-31")
        m_25 = compute_performance_metrics(nav, "2025-01-01", "2025-12-31")
        m_26 = compute_performance_metrics(nav, "2026-01-01", "2026-12-31")
        t_3yr = [t for t in trades if t["date"] >= "2024-01-01"]

        if key == "AH_Structural_Alpha":
            alpha_trades = t_3yr[-80:]
            alpha_monthly = compute_monthly_returns(nav, "2024-01-01")

        comparison.append(
            {
                "id": key,
                "name": label,
                "full_3yr": m_full,
                "in_sample_24_25H1": m_is,
                "out_of_sample_25H2_26": m_oos,
                "year_2024_pct": m_24.get("total_return_pct", 0.0),
                "year_2025_pct": m_25.get("total_return_pct", 0.0),
                "year_2026_pct": m_26.get("total_return_pct", 0.0),
                "trade_count_3yr": len(t_3yr),
            }
        )

    dates_list = list(curves["AH_Structural_Alpha"].keys())
    report = {
        "as_of_date": dates_list[-1] if dates_list else "",
        "fx_hkdcny": fx,
        "hk_platform_fee_hkd": HK_LIVE_PLATFORM_FEE_HKD,
        "strategies": comparison,
        "dates": dates_list,
        "equity_curves": {k: [curves[k].get(d, 1.0) for d in dates_list] for k, _, _ in candidates},
        "alpha_monthly_returns": alpha_monthly,
        "alpha_recent_backtest_trades": alpha_trades,
    }

    out_dir = Path(output_dir) if output_dir else (Path(__file__).resolve().parent.parent.parent / "data" / "reports")
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "empirical_3yr_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    return report


run_empirical_3yr_suite = run_full_empirical_suite
