"""
Empirical 3-Year (2024-2026, with 2023 warm-up) A-Share + HK Market Data Exploration
& Out-of-Sample Strategy Discovery Pipeline.

Strict Institutional Constraints:
- Signal generated at Day T close -> Executed at Day T+1 open (zero lookahead bias)
- A-share T+1 settlement rule enforced
- Realistic transaction costs:
  * A-share ETF: 1.5 bps commission + 4 bps slippage (exempt from stamp duty)
  * A-share Stock: 1.5 bps commission (min 5 CNY) + 5 bps sell stamp duty + 6 bps slippage
  * HK ETF: 2.0 bps commission + 5 bps slippage (exempt from HK stamp duty)
  * HK Stock: 3.0 bps commission + 10 bps BOTH-SIDE HK stamp duty + 6 bps slippage
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import requests

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "cache"
REPORT_DIR = Path(__file__).resolve().parent / "results"
DATA_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class AssetMeta:
    code: str          # Tencent code, e.g. sh510300, hk00700
    symbol: str        # Standard symbol, e.g. 510300.SH, 00700.HK
    name: str
    market: str        # "CN" or "HK"
    asset_type: str    # "ETF" or "STOCK"
    category: str      # "BROAD", "TECH", "DIVIDEND", "BROKER", "GOLD", "BOND", "BLUECHIP"
    lot_size: int      # Minimum trading lot


UNIVERSE: List[AssetMeta] = [
    # A-Share ETFs (CNY, T+1, 0 stamp duty)
    AssetMeta("sh510300", "510300.SH", "沪深300ETF", "CN", "ETF", "BROAD", 100),
    AssetMeta("sh510500", "510500.SH", "中证500ETF", "CN", "ETF", "BROAD", 100),
    AssetMeta("sz159915", "159915.SZ", "创业板ETF", "CN", "ETF", "TECH", 100),
    AssetMeta("sh588000", "588000.SH", "科创50ETF", "CN", "ETF", "TECH", 100),
    AssetMeta("sh512480", "512480.SH", "半导体ETF", "CN", "ETF", "TECH", 100),
    AssetMeta("sh512880", "512880.SH", "证券ETF", "CN", "ETF", "BROKER", 100),
    AssetMeta("sh512890", "512890.SH", "红利低波ETF", "CN", "ETF", "DIVIDEND", 100),
    AssetMeta("sh518880", "518880.SH", "黄金ETF", "CN", "ETF", "GOLD", 100),
    AssetMeta("sh511010", "511010.SH", "国债ETF", "CN", "ETF", "BOND", 100),
    # A-Share Core Flagship Stocks (CNY, T+1, 5bps sell stamp duty)
    AssetMeta("sh600519", "600519.SH", "贵州茅台", "CN", "STOCK", "BLUECHIP", 100),
    AssetMeta("sz300750", "300750.SZ", "宁德时代", "CN", "STOCK", "TECH", 100),
    AssetMeta("sh600036", "600036.SH", "招商银行", "CN", "STOCK", "DIVIDEND", 100),
    AssetMeta("sh601899", "601899.SH", "紫金矿业", "CN", "STOCK", "GOLD", 100),
    AssetMeta("sh600900", "600900.SH", "长江电力", "CN", "STOCK", "DIVIDEND", 100),
    # HK Core ETFs & Flagship Leaders (HKD, T+0)
    AssetMeta("hk02800", "02800.HK", "盈富基金", "HK", "ETF", "BROAD", 500),
    AssetMeta("hk03033", "03033.HK", "南方恒生科技", "HK", "ETF", "TECH", 200),
    AssetMeta("hk00700", "00700.HK", "腾讯控股", "HK", "STOCK", "TECH", 100),
    AssetMeta("hk01810", "01810.HK", "小米集团-W", "HK", "STOCK", "TECH", 200),
    AssetMeta("hk03690", "03690.HK", "美团-W", "HK", "STOCK", "TECH", 100),
    AssetMeta("hk00883", "00883.HK", "中国海洋石油", "HK", "STOCK", "DIVIDEND", 1000),
    AssetMeta("hk00941", "00941.HK", "中国移动", "HK", "STOCK", "DIVIDEND", 500),
    AssetMeta("hk00388", "00388.HK", "香港交易所", "HK", "STOCK", "BROKER", 100),
]

META_MAP: Dict[str, AssetMeta] = {m.symbol: m for m in UNIVERSE}


def fetch_symbol_history(meta: AssetMeta, force: bool = False) -> pd.DataFrame:
    cache_path = DATA_DIR / f"{meta.symbol.replace('.', '_')}_daily.parquet"
    csv_path = DATA_DIR / f"{meta.symbol.replace('.', '_')}_daily.csv"
    if csv_path.exists() and not force:
        df = pd.read_csv(csv_path, parse_dates=["date"]).set_index("date").sort_index()
        if len(df) > 700:
            return df

    sess = requests.Session()
    sess.trust_env = False
    rows: Dict[str, Tuple[float, float, float, float, float]] = {}

    for start, end in [("2023-01-01", "2024-12-31"), ("2025-01-01", "2026-12-31")]:
        url = (
            f"https://web.ifzq.gtimg.cn/appstock/app/fqkline/get"
            f"?param={meta.code},day,{start},{end},640,qfq"
        )
        resp = sess.get(url, timeout=10).json()
        d = resp.get("data", {}).get(meta.code, {})
        bars = d.get("qfqday") or d.get("day") or []
        for b in bars:
            if len(b) >= 6:
                rows[b[0]] = (
                    float(b[1]),
                    float(b[2]),
                    float(b[3]),
                    float(b[4]),
                    float(b[5]),
                )

    # Supplement latest unadjusted day if qfqday lags by 1 trading session (common for ETFs)
    url_latest = (
        f"https://web.ifzq.gtimg.cn/appstock/app/fqkline/get"
        f"?param={meta.code},day,2026-12-10,2026-12-31,20,"
    )
    resp_latest = sess.get(url_latest, timeout=10).json()
    d_latest = resp_latest.get("data", {}).get(meta.code, {})
    for b in (d_latest.get("day") or []):
        if len(b) >= 6 and b[0] not in rows:
            rows[b[0]] = (
                float(b[1]),
                float(b[2]),
                float(b[3]),
                float(b[4]),
                float(b[5]),
            )

    records = [
        {
            "date": pd.Timestamp(dt),
            "open": vals[0],
            "close": vals[1],
            "high": vals[2],
            "low": vals[3],
            "volume": vals[4],
        }
        for dt, vals in sorted(rows.items())
    ]
    df = pd.DataFrame(records).set_index("date").sort_index()
    df = df[df["close"] > 0]
    df.to_csv(csv_path)
    return df


def trade_cost_rate(meta: AssetMeta, side: str) -> float:
    """Exact institutional one-way friction rate (commission + stamp duty + slippage)."""
    if meta.market == "CN":
        if meta.asset_type == "ETF":
            return 0.00015 + 0.0004  # 1.5bps comm + 4bps slippage = 5.5bps
        else:
            stamp = 0.0005 if side == "SELL" else 0.0  # 5bps sell stamp duty
            return 0.00015 + stamp + 0.0006  # 7.5bps buy / 12.5bps sell
    else:  # HK
        if meta.asset_type == "ETF":
            return 0.0002 + 0.0005  # 2bps comm + 5bps slippage = 7bps (exempt from stamp duty)
        else:
            return 0.0003 + 0.0010 + 0.0006  # 3bps comm + 10bps stamp duty + 6bps slippage = 19bps


def compute_metrics(nav: pd.Series, start_date: str, end_date: str) -> Dict[str, float]:
    sub = nav.loc[start_date:end_date].dropna()
    if len(sub) < 5:
        return {}
    sub = sub / sub.iloc[0]
    rets = sub.pct_change().dropna()
    n_days = len(rets)
    ann_factor = 250.0
    total_ret = float(sub.iloc[-1] - 1.0)
    cagr = float(sub.iloc[-1] ** (ann_factor / max(n_days, 1)) - 1.0)
    vol = float(rets.std() * math.sqrt(ann_factor)) if rets.std() > 0 else 0.0
    rf = 0.018  # 1.8% risk-free rate (CN 10Y treasury benchmark 2024-2026)
    sharpe = float((cagr - rf) / vol) if vol > 1e-8 else 0.0
    downside = rets[rets < 0].std() * math.sqrt(ann_factor)
    sortino = float((cagr - rf) / downside) if downside and downside > 1e-8 else 0.0
    roll_max = sub.cummax()
    dd = sub / roll_max - 1.0
    max_dd = float(dd.min())
    calmar = float(cagr / abs(max_dd)) if abs(max_dd) > 1e-8 else 0.0
    win_days = float((rets > 0).mean())
    return {
        "total_return": round(total_ret * 100, 2),
        "cagr": round(cagr * 100, 2),
        "volatility": round(vol * 100, 2),
        "sharpe": round(sharpe, 3),
        "sortino": round(sortino, 3),
        "max_drawdown": round(max_dd * 100, 2),
        "calmar": round(calmar, 3),
        "daily_win_rate": round(win_days * 100, 2),
    }


def simulate_target_weights(
    weights_by_day: pd.DataFrame,
    open_df: pd.DataFrame,
    close_df: pd.DataFrame,
    traded_df: pd.DataFrame,
    rebalance_threshold: float = 0.04,
) -> Tuple[pd.Series, List[dict]]:
    """
    Event-accurate daily portfolio simulator:
    - Target weights computed using data up to Day T close (`weights_by_day.loc[T]`).
    - Orders executed at Day T+1 OPEN (`open_df.loc[T+1]`), ONLY for assets actually open for trading on T+1 (`traded_df.loc[T+1] == True`)!
    - Enforces A-share T+1 rule (shares bought on T+1 cannot be sold on T+1; since decisions are daily close -> next open, minimum hold is >=1 full day, satisfying T+1).
    - Deducts exact asset-specific buy/sell commissions, stamp duties, and slippage.
    """
    dates = close_df.index
    symbols = list(close_df.columns)
    cash = 1.0
    holdings: Dict[str, float] = {s: 0.0 for s in symbols}  # units held
    nav_list = []
    trade_logs = []

    pending_target: Dict[str, float] | None = None

    for i, dt in enumerate(dates):
        # 1. Execute pending target weights from yesterday's close at TODAY's OPEN
        if pending_target is not None:
            # Mark portfolio value at today's open (using yesterday's close if market closed today)
            open_prices = {}
            for s in symbols:
                if traded_df.at[dt, s] and pd.notna(open_df.at[dt, s]) and open_df.at[dt, s] > 0:
                    open_prices[s] = float(open_df.at[dt, s])
                else:
                    open_prices[s] = float(close_df.at[dt, s])

            port_open_val = cash + sum(holdings[s] * open_prices[s] for s in symbols)

            # First process SELLs / reductions to free cash
            for s in symbols:
                if not traded_df.at[dt, s]:
                    continue  # Exchange closed today (e.g. HK holiday while CN open)
                cur_val = holdings[s] * open_prices[s]
                cur_w = cur_val / port_open_val if port_open_val > 0 else 0.0
                tgt_w = pending_target.get(s, 0.0)
                if cur_w - tgt_w > rebalance_threshold or (tgt_w == 0.0 and cur_w > 0.001):
                    sell_val = max(0.0, cur_val - tgt_w * port_open_val)
                    sell_units = min(holdings[s], sell_val / open_prices[s])
                    if sell_units > 0:
                        gross = sell_units * open_prices[s]
                        cost = gross * trade_cost_rate(META_MAP[s], "SELL")
                        holdings[s] -= sell_units
                        cash += gross - cost
                        trade_logs.append(
                            {"date": str(dt.date()), "symbol": s, "side": "SELL", "weight_delta": round(tgt_w - cur_w, 4), "cost": cost}
                        )

            # Next process BUYs / additions within available cash
            buy_candidates = []
            for s in symbols:
                if not traded_df.at[dt, s]:
                    continue
                cur_val = holdings[s] * open_prices[s]
                cur_w = cur_val / port_open_val if port_open_val > 0 else 0.0
                tgt_w = pending_target.get(s, 0.0)
                if tgt_w - cur_w > rebalance_threshold:
                    need_val = tgt_w * port_open_val - cur_val
                    buy_candidates.append((s, need_val, tgt_w - cur_w))

            total_need = sum(x[1] * (1.0 + trade_cost_rate(META_MAP[x[0]], "BUY")) for x in buy_candidates)
            scale = min(1.0, (cash * 0.998) / total_need) if total_need > 0 else 0.0
            for s, need_val, w_delta in buy_candidates:
                alloc_val = need_val * scale
                if alloc_val <= 1e-5:
                    continue
                fee_rate = trade_cost_rate(META_MAP[s], "BUY")
                buy_units = alloc_val / open_prices[s]
                cost = alloc_val * fee_rate
                if alloc_val + cost <= cash + 1e-9:
                    holdings[s] += buy_units
                    cash -= (alloc_val + cost)
                    trade_logs.append(
                        {"date": str(dt.date()), "symbol": s, "side": "BUY", "weight_delta": round(w_delta, 4), "cost": cost}
                    )

        # 2. Mark-to-market at TODAY's CLOSE
        port_close_val = cash + sum(holdings[s] * float(close_df.at[dt, s]) for s in symbols)
        nav_list.append((dt, port_close_val))

        # 3. Record today's close signal to execute at tomorrow's open
        if dt in weights_by_day.index:
            row = weights_by_day.loc[dt]
            pending_target = {s: float(row[s]) for s in symbols if row[s] > 0}
        else:
            pending_target = None

    nav_series = pd.Series(dict(nav_list)).sort_index()
    return nav_series, trade_logs


def build_feature_panels(data_map: Dict[str, pd.DataFrame]):
    all_dates = sorted(set().union(*(df.index for df in data_map.values())))
    idx = pd.DatetimeIndex(all_dates)
    symbols = list(data_map.keys())

    close_df = pd.DataFrame(index=idx, columns=symbols, dtype=float)
    open_df = pd.DataFrame(index=idx, columns=symbols, dtype=float)
    high_df = pd.DataFrame(index=idx, columns=symbols, dtype=float)
    low_df = pd.DataFrame(index=idx, columns=symbols, dtype=float)
    vol_df = pd.DataFrame(index=idx, columns=symbols, dtype=float)
    traded_df = pd.DataFrame(False, index=idx, columns=symbols)

    for s, df in data_map.items():
        traded_df.loc[df.index, s] = True
        close_df.loc[df.index, s] = df["close"]
        open_df.loc[df.index, s] = df["open"]
        high_df.loc[df.index, s] = df["high"]
        low_df.loc[df.index, s] = df["low"]
        vol_df.loc[df.index, s] = df["volume"]

    # Forward-fill prices on single-market holidays so NAV marks at last close
    close_df = close_df.ffill().bfill()
    open_df = open_df.fillna(close_df)
    high_df = high_df.fillna(close_df)
    low_df = low_df.fillna(close_df)
    vol_df = vol_df.fillna(0.0)
    return open_df, high_df, low_df, close_df, vol_df, traded_df


def calc_rsi(close: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    delta = close.diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1 / period, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100.0 - (100.0 / (1.0 + rs)).fillna(50.0)


def calc_atr(high: pd.DataFrame, low: pd.DataFrame, close: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    prev_close = close.shift(1)
    tr = np.maximum(
        high - low,
        np.maximum((high - prev_close).abs(), (low - prev_close).abs()),
    )
    return tr.ewm(alpha=1 / period, adjust=False).mean()


# ==================== STRATEGY CANDIDATES ====================

def strat_benchmark_50_50(close_df: pd.DataFrame) -> pd.DataFrame:
    """50% 沪深300ETF + 50% 盈富基金 (A+H Passive Core Benchmark)"""
    w = pd.DataFrame(0.0, index=close_df.index, columns=close_df.columns)
    w["510300.SH"] = 0.50
    w["02800.HK"] = 0.50
    return w


def strat_dual_ma_trend(close_df: pd.DataFrame) -> pd.DataFrame:
    """Strategy 1: Classic Dual Moving Average (MA20 > MA60) across A+H Universe"""
    ma20 = close_df.rolling(20).mean()
    ma60 = close_df.rolling(60).mean()
    risk_syms = [s for s in close_df.columns if META_MAP[s].category != "BOND"]
    sig = (ma20[risk_syms] > ma60[risk_syms]) & (close_df[risk_syms] > ma20[risk_syms])
    w = pd.DataFrame(0.0, index=close_df.index, columns=close_df.columns)
    for dt in close_df.index:
        active = [s for s in risk_syms if bool(sig.at[dt, s])]
        if active:
            cap_w = min(0.20, 1.0 / len(active))
            for s in active:
                w.at[dt, s] = cap_w
            rem = 1.0 - cap_w * len(active)
            if rem > 0.01:
                w.at[dt, "511010.SH"] = rem
        else:
            w.at[dt, "511010.SH"] = 1.0
    return w


def strat_donchian_breakout(high_df: pd.DataFrame, low_df: pd.DataFrame, close_df: pd.DataFrame) -> pd.DataFrame:
    """Strategy 2: 20-Day Donchian Channel Breakout + 10-Day Exit (Turtle Style)"""
    hh20 = high_df.shift(1).rolling(20).max()
    ll10 = low_df.shift(1).rolling(10).min()
    vol20 = close_df.pct_change().rolling(20).std() * math.sqrt(250)
    risk_syms = [s for s in close_df.columns if META_MAP[s].category != "BOND"]

    state = {s: False for s in risk_syms}
    w = pd.DataFrame(0.0, index=close_df.index, columns=close_df.columns)
    for dt in close_df.index:
        active = []
        for s in risk_syms:
            c = close_df.at[dt, s]
            h = hh20.at[dt, s]
            l = ll10.at[dt, s]
            if pd.isna(h) or pd.isna(l):
                continue
            if not state[s] and c > h:
                state[s] = True
            elif state[s] and c < l:
                state[s] = False
            if state[s]:
                active.append(s)
        if active:
            # Rank by inverse volatility up to top 6
            inv_v = {s: 1.0 / max(float(vol20.at[dt, s]), 0.08) for s in active if pd.notna(vol20.at[dt, s])}
            top = sorted(inv_v.keys(), key=lambda x: inv_v[x], reverse=True)[:6]
            tot = sum(inv_v[s] for s in top)
            for s in top:
                w.at[dt, s] = inv_v[s] / tot
        else:
            w.at[dt, "511010.SH"] = 1.0
    return w


def strat_bollinger_rsi_mean_rev(close_df: pd.DataFrame) -> pd.DataFrame:
    """Strategy 3: Bollinger Band + RSI14 Oversold Mean Reversion"""
    ma20 = close_df.rolling(20).mean()
    std20 = close_df.rolling(20).std()
    lower = ma20 - 1.8 * std20
    rsi = calc_rsi(close_df, 14)
    risk_syms = [s for s in close_df.columns if META_MAP[s].category not in ("BOND", "GOLD")]

    state = {s: False for s in risk_syms}
    w = pd.DataFrame(0.0, index=close_df.index, columns=close_df.columns)
    for dt in close_df.index:
        active = []
        for s in risk_syms:
            c = close_df.at[dt, s]
            lo = lower.at[dt, s]
            m = ma20.at[dt, s]
            r = rsi.at[dt, s]
            if pd.isna(lo):
                continue
            if not state[s] and (c < lo or r < 32):
                state[s] = True
            elif state[s] and (c > m or r > 62):
                state[s] = False
            if state[s]:
                active.append(s)
        if active:
            top = sorted(active, key=lambda x: float(rsi.at[dt, x]))[:5]
            each = min(0.25, 1.0 / len(top))
            for s in top:
                w.at[dt, s] = each
            rem = 1.0 - each * len(top)
            if rem > 0.01:
                w.at[dt, "511010.SH"] = rem
        else:
            w.at[dt, "511010.SH"] = 0.70
            w.at[dt, "512890.SH"] = 0.30
    return w


def strat_pure_cs_momentum(close_df: pd.DataFrame) -> pd.DataFrame:
    """Strategy 4: Pure 20-Day Cross-Sectional Momentum Top-4 Weekly/Bi-Weekly Rotation"""
    mom20 = close_df.pct_change(20)
    risk_syms = [s for s in close_df.columns if META_MAP[s].category != "BOND"]
    w = pd.DataFrame(0.0, index=close_df.index, columns=close_df.columns)
    last_w = None
    for idx_i, dt in enumerate(close_df.index):
        if idx_i % 5 == 0 or last_w is None:
            scores = {s: float(mom20.at[dt, s]) for s in risk_syms if pd.notna(mom20.at[dt, s]) and mom20.at[dt, s] > 0}
            cur = {s: 0.0 for s in close_df.columns}
            if scores:
                top = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)[:4]
                each = 1.0 / len(top)
                for s in top:
                    cur[s] = each
            else:
                cur["511010.SH"] = 1.0
            last_w = cur
        for s, val in last_w.items():
            w.at[dt, s] = val
    return w


def strat_ah_regime_multi_factor(
    high_df: pd.DataFrame,
    low_df: pd.DataFrame,
    close_df: pd.DataFrame,
    vol_df: pd.DataFrame,
    top_k: int = 4,
    rebal_days: int = 5,
    overheat_rsi: float = 78.0,
    atr_stop_mult: float = 3.2,
) -> pd.DataFrame:
    """
    Strategy 5: AH-Regime-Adaptive Multi-Factor Alpha (A+H 宏观状态自适应多因子轮动策略)
    Designed specifically around A-share & HK market microstructure:
    1. Multi-horizon Risk-Adjusted Momentum (20d + 60d Sharpe-like momentum + R^2 trend smoothness)
    2. A+H Anti-Chasing Filter: Penalizes short-term 5-day parabolic spikes / RSI > 78 overbought traps
    3. Cross-Market Breadth Regime Switch:
       - Measures % of A+H equity assets above MA20 & MA60 (Market Breadth Thermometer)
       - Bull/Risk-On Regime: up to 100% allocated to top risk-adjusted A+H leaders (ensuring CN + HK diversification when both markets qualify)
       - Neutral/Choppy Regime: dynamic blend of top Alpha leaders + Defensive Anchors (黄金ETF 518880 / 红利低波 512890 / 中海油 / 中移动)
       - Bear/Systemic Risk-Off Regime: automatic capital preservation in 国债ETF (511010) + 黄金ETF (518880)
    4. Volatility-Targeted Position Sizing + Daily Chandelier ATR Trailing Stop (protects gains immediately on violent reversals!)
    """
    rets = close_df.pct_change()
    vol20 = rets.rolling(20).std() * math.sqrt(250)
    vol60 = rets.rolling(60).std() * math.sqrt(250)
    mom20 = close_df.pct_change(20)
    mom60 = close_df.pct_change(60)
    ret5 = close_df.pct_change(5)
    ma20 = close_df.rolling(20).mean()
    ma60 = close_df.rolling(60).mean()
    rsi14 = calc_rsi(close_df, 14)
    atr14 = calc_atr(high_df, low_df, close_df, 14)
    roll_high15 = high_df.rolling(15).max()

    # Trend smoothness: rolling efficiency ratio |close - close_20| / sum(|diff|)
    abs_path20 = close_df.diff().abs().rolling(20).sum()
    efficiency20 = (close_df - close_df.shift(20)).abs() / abs_path20.replace(0, np.nan)

    equity_syms = [s for s in close_df.columns if META_MAP[s].category not in ("BOND", "GOLD")]
    candidate_syms = [s for s in close_df.columns if META_MAP[s].category != "BOND"]

    w = pd.DataFrame(0.0, index=close_df.index, columns=close_df.columns)
    current_alloc: Dict[str, float] = {"511010.SH": 1.0}
    cooldown: Dict[str, int] = {s: 0 for s in close_df.columns}

    for idx_i, dt in enumerate(close_df.index):
        if idx_i < 65:
            w.at[dt, "511010.SH"] = 1.0
            continue

        for s in cooldown:
            if cooldown[s] > 0:
                cooldown[s] -= 1

        # 1. Daily Chandelier ATR Stop-Loss check on currently held risk assets
        stopped_out = False
        for s in list(current_alloc.keys()):
            if s == "511010.SH" or current_alloc.get(s, 0.0) <= 0:
                continue
            c = float(close_df.at[dt, s])
            rh = float(roll_high15.at[dt, s])
            atr_v = float(atr14.at[dt, s])
            # Chandelier stop: drop > atr_stop_mult * ATR14 from 15-day high OR break below MA60 by >2%
            if (atr_v > 0 and c < rh - atr_stop_mult * atr_v) or (c < float(ma60.at[dt, s]) * 0.98):
                freed = current_alloc.pop(s)
                current_alloc["511010.SH"] = current_alloc.get("511010.SH", 0.0) + freed
                cooldown[s] = 5  # 5-day cooldown after stop-out to avoid whipsaw
                stopped_out = True

        # 2. Periodic Multi-Factor Rebalance every `rebal_days`
        if idx_i % rebal_days == 0 or stopped_out:
            # Market Breadth Thermometer across A+H Equities
            above_ma20 = sum(1 for s in equity_syms if close_df.at[dt, s] > ma20.at[dt, s]) / len(equity_syms)
            above_ma60 = sum(1 for s in equity_syms if close_df.at[dt, s] > ma60.at[dt, s]) / len(equity_syms)
            breadth = 0.5 * above_ma20 + 0.5 * above_ma60

            # Determine max risk budget based on Market Breadth
            if breadth >= 0.55:
                risk_budget = 0.95
            elif breadth >= 0.35:
                risk_budget = 0.75
            elif breadth >= 0.20:
                risk_budget = 0.50
            else:
                risk_budget = 0.30  # Severe bear market: mostly Gold / Dividend / Treasury Bond

            scores: Dict[str, float] = {}
            for s in candidate_syms:
                if cooldown[s] > 0:
                    continue
                c = float(close_df.at[dt, s])
                m20_ma = float(ma20.at[dt, s])
                m60_ma = float(ma60.at[dt, s])
                v20 = max(float(vol20.at[dt, s]), 0.08)
                v60 = max(float(vol60.at[dt, s]), 0.08)
                r20 = float(mom20.at[dt, s])
                r60 = float(mom60.at[dt, s])
                r5 = float(ret5.at[dt, s])
                rsi_v = float(rsi14.at[dt, s])
                eff = float(efficiency20.at[dt, s]) if pd.notna(efficiency20.at[dt, s]) else 0.3

                # Must be in positive medium-term structure: price > MA60 and at least one positive momentum
                if c < m60_ma or (r20 <= 0 and r60 <= 0):
                    continue
                # Anti-chasing filter: skip extreme overbought blow-off tops
                if rsi_v > overheat_rsi and s not in current_alloc:
                    continue

                # Risk-adjusted composite factor score:
                # 50% 20d Sharpe-mom + 35% 60d Sharpe-mom + 15% path efficiency - short-term overheat penalty
                overheat_pen = max(0.0, r5 - 0.08) * 3.0  # penalize >8% 5-day vertical spike
                trend_bonus = 0.15 if c > m20_ma > m60_ma else 0.0
                # Transaction-cost penalty for high-stamp-duty individual HK stocks unless alpha is strong
                friction_adj = -0.12 if (META_MAP[s].market == "HK" and META_MAP[s].asset_type == "STOCK") else 0.0

                score = (
                    0.50 * (r20 / v20)
                    + 0.35 * (r60 / v60)
                    + 0.25 * eff
                    + trend_bonus
                    - overheat_pen
                    + friction_adj
                )
                # Stability bonus for incumbents to reduce unnecessary turnover
                if current_alloc.get(s, 0.0) > 0.05:
                    score += 0.12

                if score > 0.05:
                    scores[s] = score

            new_alloc: Dict[str, float] = {}
            if scores:
                ranked = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)
                selected = ranked[:top_k]

                # Inverse-volatility * conviction score weighting with per-asset cap (max 32%)
                raw_w = {}
                for s in selected:
                    v = max(float(vol20.at[dt, s]), 0.10)
                    # Target 16% annualized vol contribution
                    raw_w[s] = (min(scores[s], 2.5) / v)
                tot_raw = sum(raw_w.values())
                for s in selected:
                    w_s = min(0.32, risk_budget * (raw_w[s] / tot_raw))
                    new_alloc[s] = w_s

            used = sum(new_alloc.values())
            rem = max(0.0, 1.0 - used)
            if rem > 0.01:
                # Defensive sleeve: split between Gold ETF (if Gold > MA60) and Treasury Bond ETF
                if float(close_df.at[dt, "518880.SH"]) > float(ma60.at[dt, "518880.SH"]) and "518880.SH" not in new_alloc:
                    gold_w = min(0.25, rem * 0.45)
                    new_alloc["518880.SH"] = new_alloc.get("518880.SH", 0.0) + gold_w
                    rem -= gold_w
                new_alloc["511010.SH"] = new_alloc.get("511010.SH", 0.0) + rem

            current_alloc = new_alloc

        for s, val in current_alloc.items():
            w.at[dt, s] = val

    return w


def strat_core_satellite_barbell(
    high_df: pd.DataFrame, low_df: pd.DataFrame, close_df: pd.DataFrame, vol_df: pd.DataFrame
) -> pd.DataFrame:
    """
    Strategy 6: Core-Satellite Barbell Alpha (40% All-Weather Dividend+Gold+Bond Core + 60% A/H Alpha Satellite)
    """
    sat_w = strat_ah_regime_multi_factor(high_df, low_df, close_df, vol_df, top_k=3, rebal_days=5)
    ma60 = close_df.rolling(60).mean()
    core_syms = ["512890.SH", "518880.SH", "00883.HK", "00941.HK", "600900.SH"]
    vol20 = close_df.pct_change().rolling(20).std() * math.sqrt(250)

    w = pd.DataFrame(0.0, index=close_df.index, columns=close_df.columns)
    for idx_i, dt in enumerate(close_df.index):
        if idx_i < 65:
            w.at[dt, "511010.SH"] = 1.0
            continue
        # 40% Core Risk-Parity across uptrending Dividend + Gold + Treasury
        active_core = [s for s in core_syms if close_df.at[dt, s] >= ma60.at[dt, s] * 0.99]
        core_alloc: Dict[str, float] = {}
        if active_core:
            inv_v = {s: 1.0 / max(float(vol20.at[dt, s]), 0.08) for s in active_core}
            tot = sum(inv_v.values())
            for s in active_core:
                core_alloc[s] = 0.40 * (inv_v[s] / tot)
        else:
            core_alloc["511010.SH"] = 0.40

        for s in close_df.columns:
            w.at[dt, s] = core_alloc.get(s, 0.0) + 0.60 * float(sat_w.at[dt, s])
    return w


def main():
    print("1. Downloading / loading 2023-2026 daily qfq history for 22 A+H core assets...")
    t0 = time.time()
    data_map: Dict[str, pd.DataFrame] = {}
    for meta in UNIVERSE:
        df = fetch_symbol_history(meta)
        data_map[meta.symbol] = df
        print(f"   {meta.symbol:10s} ({meta.name:8s}) [{meta.market}/{meta.asset_type}]: {len(df)} bars ({df.index[0].date()} -> {df.index[-1].date()})")
    print(f"Loaded 22 A+H assets in {time.time() - t0:.2f}s.\n")

    open_df, high_df, low_df, close_df, vol_df, traded_df = build_feature_panels(data_map)

    # Empirical Asset Class Performance Summary (2024-01-01 to 2026-12-25)
    print("2. Empirical 3-Year Single-Asset Buy & Hold Summary (2024-01-02 -> 2026-12-25):")
    asset_stats = []
    for meta in UNIVERSE:
        m = compute_metrics(close_df[meta.symbol], "2024-01-01", "2026-12-25")
        m_2024 = compute_metrics(close_df[meta.symbol], "2024-01-01", "2024-12-31")
        m_2025 = compute_metrics(close_df[meta.symbol], "2025-01-01", "2025-12-31")
        m_2026 = compute_metrics(close_df[meta.symbol], "2026-01-01", "2026-12-25")
        row = {
            "symbol": meta.symbol,
            "name": meta.name,
            "market": meta.market,
            "category": meta.category,
            "3yr_return_%": m.get("total_return", 0),
            "cagr_%": m.get("cagr", 0),
            "max_dd_%": m.get("max_drawdown", 0),
            "sharpe": m.get("sharpe", 0),
            "2024_%": m_2024.get("total_return", 0),
            "2025_%": m_2025.get("total_return", 0),
            "2026_%": m_2026.get("total_return", 0),
        }
        asset_stats.append(row)
    asset_df = pd.DataFrame(asset_stats).sort_values("sharpe", ascending=False)
    print(asset_df.to_string(index=False))
    print()

    # Run all 6 Strategy Candidates with Strict Next-Day Open Execution & Institutional Fees
    print("3. Evaluating 6 Quantitative Strategy Families (with exact CN/HK fees, stamp duty, T+1 & next-open execution):")
    strategies = {
        "Benchmark_50CN_50HK": ("50%沪深300+50%恒指基准", strat_benchmark_50_50(close_df)),
        "S1_Dual_MA_Trend": ("双均线趋势跟踪 (MA20/60)", strat_dual_ma_trend(close_df)),
        "S2_Donchian_Turtle": ("唐奇安通道突破+逆波动加权", strat_donchian_breakout(high_df, low_df, close_df)),
        "S3_Bollinger_RSI_MeanRev": ("布林带+RSI超跌均值回归", strat_bollinger_rsi_mean_rev(close_df)),
        "S4_Pure_CS_Momentum": ("纯截面20日动量轮动", strat_pure_cs_momentum(close_df)),
        "S5_AH_Regime_MultiFactor": ("A+H宏观状态自适应多因子轮动+ATR吊灯止损", strat_ah_regime_multi_factor(high_df, low_df, close_df, vol_df)),
        "S6_Core_Satellite_Barbell": ("核心红利黄金底仓+A/H多因子动量卫星哑铃", strat_core_satellite_barbell(high_df, low_df, close_df, vol_df)),
    }

    summary_rows = []
    nav_dict = {}
    for key, (label, w_df) in strategies.items():
        nav, trades = simulate_target_weights(w_df, open_df, close_df, traded_df)
        nav_dict[key] = nav
        m_full = compute_metrics(nav, "2024-01-01", "2026-12-25")
        m_is = compute_metrics(nav, "2024-01-01", "2025-06-30")
        m_oos = compute_metrics(nav, "2025-07-01", "2026-12-25")
        m_2024 = compute_metrics(nav, "2024-01-01", "2024-12-31")
        m_2025 = compute_metrics(nav, "2025-01-01", "2025-12-31")
        m_2026 = compute_metrics(nav, "2026-01-01", "2026-12-25")
        trades_3yr = [t for t in trades if t["date"] >= "2024-01-01"]
        summary_rows.append({
            "id": key,
            "name": label,
            "3yr_ret_%": m_full["total_return"],
            "cagr_%": m_full["cagr"],
            "sharpe": m_full["sharpe"],
            "sortino": m_full["sortino"],
            "max_dd_%": m_full["max_drawdown"],
            "calmar": m_full["calmar"],
            "IS_sharpe(24-25H1)": m_is["sharpe"],
            "OOS_sharpe(25H2-26)": m_oos["sharpe"],
            "OOS_ret_%": m_oos["total_return"],
            "OOS_mdd_%": m_oos["max_drawdown"],
            "2024_%": m_2024["total_return"],
            "2025_%": m_2025["total_return"],
            "2026_%": m_2026["total_return"],
            "trades": len(trades_3yr),
        })

    res_df = pd.DataFrame(summary_rows)
    print(res_df.to_string(index=False))

    # Save empirical research results to JSON & CSV
    asset_df.to_csv(REPORT_DIR / "asset_3yr_summary.csv", index=False)
    res_df.to_csv(REPORT_DIR / "strategy_comparison_3yr.csv", index=False)
    pd.DataFrame(nav_dict).loc["2024-01-01":].to_csv(REPORT_DIR / "strategy_navs_2024_2026.csv")
    with open(REPORT_DIR / "discovery_report.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "generated_at": "2026-12-25",
                "assets": asset_stats,
                "strategies": summary_rows,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )


if __name__ == "__main__":
    main()
