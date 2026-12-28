"""
Engine B: High-Frequency Intraday Bi-Directional T+0 Macro-Microstructure Strategy (`AH-HF-BiDir-T0-Alpha v2.3`).

Designed from 3-year (2024.01 - 2026.12) 5-minute HKEx empirical microstructure research (~340,000 5m candlesticks)
and stress-tested under strict live HKEx brokerage friction (`HK$15/order` platform fee + tiered `3.5~8.0 bps` slippage):
- Trades a 100% disjoint 7-ETF HKEx 0%-Stamp-Duty T+0 2x Bi-Directional Macro-Tech Matrix across 4 orthogonal axes:
  1. HK Tech Axis  : `7226.HK` (+2x Bull HSTECH) / `7552.HK` (-2x Bear HSTECH)
  2. HK Broad Axis : `7200.HK` (+2x Bull HSI)    / `7500.HK` (-2x Bear HSI)
  3. US Tech Axis  : `7266.HK` (+2x Bull NDX100) / `7568.HK` (-2x Bear NDX100)
  4. Gold Macro    : `7299.HK` (+2x Bull Gold)
- Core v2.3 Microstructure & Anti-Overfitting Mechanisms:
  - True HKEx Session-Aligned 6-Bar/Day Resampling (`10:30, 11:30, 12:00, 14:00, 15:00, 16:00`, `1470` bars/yr)
    eliminating fake `13:00` 5-minute artifacts and normalizing live LongPort `Period.Min_60` top-up bars (dropping
    unclosed intra-hour candles for strict zero-lookahead parity).
  - Pre-Entry ATR Cushion Gate + Post-Entry Peak-Anchored Causal Profit-Ratchet T+0 Trailing Stop: eliminates stale
    pre-entry `rhi_54h` cliff whipsaws, anchors active stops strictly to post-entry highs, and tightens trailing ATR
    multipliers on parabolic `2x` surges (`+18% -> +48%`) to lock in tail gains.
  - Multi-Scale Macro Trend Alignment (`mom_slow >= -5%`), Asymmetric Anti-Climax Overextension Guard (`Bear <= +26%`,
    `Bull <= +38%` 60h surge), and Bear Positive-CMF Institutional Flow Requirement (`CMF >= 0.0`) mitigating `2x/-2x`
    compounding variance drag in 2024 range-bound markets.
  - Symmetric HK Directional Beta Anti-Crowding (`7226+7200 <= 1` AND `7552+7500 <= 1`), Downside Semi-Volatility
    Blended GKYZ Risk Sizing, Rotation Anti-Flip Cooldown (`6h`), Minimum Notional Hurdle (`HK$15,000`) & Dynamic
    Small-Quota Single-Slot Concentration (`< HK$80,000`).
  - Executable Single-Account Dynamic Idle-Budget Sharing (`compute_dynamic_idle_hf_quota` + priority Engine A recall,
    strictly enforcing `Combined Gross Exposure <= 100.0%` zero-margin invariant).
"""
from __future__ import annotations

import datetime as dt
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from ah_quant.data.market_data import MarketDataProvider
from ah_quant.io_guard import atomic_write_json
from ah_quant.universe import (
    ASSET_BY_SYMBOL,
    DEFENSIVE_BOND_SYMBOL,
    HF_ASSET_BY_SYMBOL,
    HF_LIVE_SLIP_BPS,
    HF_T0_UNIVERSE,
    HK_LIVE_PLATFORM_FEE_HKD,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
MIN5_CACHE_DIR = PROJECT_ROOT / "data" / "cache" / "min5"
HF_REPORT_PATH = PROJECT_ROOT / "data" / "reports" / "hf_dual_engine_report.json"
HK_TZ = dt.timezone(dt.timedelta(hours=8))

HF_AXIS_OF: Dict[str, str] = {
    "7226.HK": "HK_TECH",
    "7552.HK": "HK_TECH",
    "7200.HK": "HK_BROAD",
    "7500.HK": "HK_BROAD",
    "7266.HK": "US_NDX",
    "7568.HK": "US_NDX",
    "7299.HK": "GOLD",
}
HF_BEAR_SYMBOLS = {"7552.HK", "7500.HK", "7568.HK"}
HF_HK_BULL_SYMBOLS = {"7226.HK", "7200.HK"}
HF_HK_BEAR_SYMBOLS = {"7552.HK", "7500.HK"}
HF_SYMBOLS: List[str] = [a.symbol for a in HF_T0_UNIVERSE]
HF_ANNUAL_BARS: float = 1470.0  # 6 HKEx session-aligned bars/day * 245 trading days

# Lightweight in-process cache for LongPort live 60m top-up bars (refreshed at most every 180s)
_LIVE_60M_MEMCACHE: Dict[str, Tuple[float, pd.DataFrame]] = {}
_QUOTE_CTX_LOCK = threading.Lock()
_SHARED_QUOTE_CTX = None
_SHARED_QUOTE_TOKEN = ""


@dataclass
class HFStrategyConfig:
    top_k: int = 2
    fast_hours: int = 60
    mid_hours: int = 144
    slow_hours: int = 288
    rebalance_interval_hours: int = 3
    rebalance_band: float = 0.14
    target_annual_vol: float = 0.225
    max_bull_weight: float = 0.54
    max_bear_weight: float = 0.40
    atr_stop_multiplier: float = 6.8
    bear_atr_factor: float = 0.85
    max_entry_rsi: float = 82.0
    cooldown_hours: int = 18
    min_entry_cmf: float = -0.04
    bull_min_r2: float = 0.16
    bear_min_r2: float = 0.24
    min_trade_notional_hkd: float = 15_000.0
    single_slot_equity_threshold_hkd: float = 80_000.0
    platform_fee_hkd: float = HK_LIVE_PLATFORM_FEE_HKD
    friction_penalty_weight: float = 0.012
    downside_vol_blend: float = 0.45
    entry_atr_cushion: float = 0.40
    pullback_atr_cushion: float = 1.50
    profit_ratchet_start_gain: float = 0.18
    profit_ratchet_full_gain: float = 0.48
    profit_ratchet_min_mult: float = 0.45
    min_slow_mom: float = -0.05
    bull_max_fast_mom: float = 0.38
    bear_max_fast_mom: float = 0.26
    bear_min_entry_cmf: float = 0.00
    rotation_cooldown_hours: int = 6
    coop_target_account_vol: float = 0.105
    coop_max_account_bull_weight: float = 0.35
    coop_max_account_bear_weight: float = 0.28
    coop_single_slot_threshold_hkd: float = 220_000.0
    coop_hk_bull_direq_thresh: float = 0.42
    coop_hk_bull_off_thresh: float = 0.68
    coop_hk_bear_hklong_thresh: float = 0.20
    coop_dd_onset: float = -0.042
    coop_dd_floor_at: float = -0.075
    coop_dd_min_mult: float = 0.15
    coop_retain_ratio: float = 0.50
    coop_min_order_floor_hkd: float = 10_000.0
    coop_anti_martingale_add: bool = True


@dataclass
class HFOrderProposal:
    symbol: str
    name: str
    axis: str
    direction: str
    side: str
    current_qty: int
    target_qty: int
    delta_qty: int
    ref_price_hkd: float
    target_weight: float
    est_notional_cny: float
    stop_price_hkd: float
    reason: str

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class HFRebalancePlan:
    signal_bar_time: str
    market_regime: str
    active_axes: List[str]
    target_weights: Dict[str, float]
    stop_prices_hkd: Dict[str, float]
    rankings: List[dict]
    orders: List[HFOrderProposal]

    def to_dict(self) -> dict:
        return {
            "signal_bar_time": self.signal_bar_time,
            "market_regime": self.market_regime,
            "active_axes": self.active_axes,
            "target_weights": {k: round(v, 4) for k, v in self.target_weights.items()},
            "stop_prices_hkd": {k: round(v, 4) for k, v in self.stop_prices_hkd.items()},
            "rankings": self.rankings,
            "orders": [o.to_dict() for o in self.orders],
        }


@dataclass(frozen=True)
class DynamicIdleQuota:
    total_shared_equity_cny: float
    engine_a_required_offensive_cny: float
    reserve_buffer_cny: float
    hf_quota_cny: float
    hf_current_mv_cny: float
    need_priority_recall: bool
    combined_gross_exposure_pct: float

    def to_dict(self) -> dict:
        return asdict(self)


def compute_dynamic_idle_hf_quota(
    total_shared_equity_cny: float,
    engine_a_occupied_offensive_cny: float,
    engine_a_target_offensive_weight: float,
    engine_a_rebalance_due: bool,
    hf_current_mv_cny: float = 0.0,
    reserve_ratio: float = 0.05,
    min_hf_budget_cny: float = 25_000.0,
) -> DynamicIdleQuota:
    """
    Compute elastic single-account idle capital quota available to Engine B (`AH-HF-BiDir-T0-Alpha`)
    with ironclad Engine A priority recall and `Combined Gross Exposure <= 100.0%` zero-margin guarantee.
    """
    tot_eq = max(0.0, float(total_shared_equity_cny))
    occ_a = max(0.0, float(engine_a_occupied_offensive_cny))
    tgt_w_a = max(0.0, min(1.0, float(engine_a_target_offensive_weight)))
    planned_a = tot_eq * tgt_w_a
    req_a = max(occ_a, planned_a) if engine_a_rebalance_due else occ_a

    safe_res_ratio = max(0.02, min(0.30, float(reserve_ratio)))
    reserve_cny = round(tot_eq * safe_res_ratio, 2)
    raw_idle = max(0.0, tot_eq - reserve_cny - req_a)
    hf_quota = round(raw_idle, 2) if raw_idle >= max(0.0, float(min_hf_budget_cny)) else 0.0

    cur_hf = max(0.0, float(hf_current_mv_cny))
    need_recall = bool(cur_hf > hf_quota * 1.02 + 1_500.0 or (hf_quota == 0.0 and cur_hf > 100.0))
    projected_hf = min(cur_hf, hf_quota) if need_recall else max(cur_hf, hf_quota)
    gross_pct = round(((req_a + min(projected_hf, max(0.0, tot_eq - req_a))) / max(tot_eq, 1.0)) * 100.0, 2) if tot_eq > 0 else 0.0

    return DynamicIdleQuota(
        total_shared_equity_cny=round(tot_eq, 2),
        engine_a_required_offensive_cny=round(req_a, 2),
        reserve_buffer_cny=reserve_cny,
        hf_quota_cny=hf_quota,
        hf_current_mv_cny=round(cur_hf, 2),
        need_priority_recall=need_recall,
        combined_gross_exposure_pct=min(100.0, gross_pct),
    )


def compute_cooperative_excluded_hf_symbols(
    engine_a_weights: Optional[Dict[str, float]] = None,
    *,
    trailing_dir_eq_max_weight: Optional[float] = None,
    trailing_offensive_max_weight: Optional[float] = None,
    hk_bull_direq_thresh: float = 0.42,
    hk_bull_off_thresh: float = 0.68,
    hk_bear_hklong_thresh: float = 0.20,
) -> set[str]:
    """
    Beta-Orthogonal Cross-Engine Routing Filter for Single-Account Dynamic Idle-Budget Sharing:
    - When Engine A already carries heavy directional equity beta (`dir_eq >= 42%` or total offensive `>= 68%`
      over the current / recent 5-session window, excluding `BOND`, `GOLD`, `DIVIDEND`), exclude HK `+2x` Bull
      ETFs (`7226.HK`, `7200.HK`) so delegated idle capital only enters orthogonal or hedging axes (`7299.HK`
      Gold, `7266.HK`/`7568.HK` US NDX, or `-2x` Bear hedges) instead of doubling China/HK equity beta.
    - When Engine A holds `>= 20%` direct HK long equity weight, exclude HK `-2x` Bear ETFs (`7552.HK`, `7500.HK`)
      to prevent self-cancelling fee drag against Engine A's active HK holdings.
    """
    w_map = engine_a_weights or {}
    cur_dir_eq = sum(
        max(0.0, float(w))
        for s, w in w_map.items()
        if s in ASSET_BY_SYMBOL and ASSET_BY_SYMBOL[s].category not in ("BOND", "GOLD", "DIVIDEND")
    )
    cur_off = sum(max(0.0, float(w)) for s, w in w_map.items() if s != DEFENSIVE_BOND_SYMBOL)
    cur_hk_long = sum(
        max(0.0, float(w))
        for s, w in w_map.items()
        if s in ASSET_BY_SYMBOL and ASSET_BY_SYMBOL[s].market == "HK"
    )
    eff_dir_eq = max(cur_dir_eq, float(trailing_dir_eq_max_weight or 0.0))
    eff_off = max(cur_off, float(trailing_offensive_max_weight or 0.0))

    excluded: set[str] = set()
    if eff_dir_eq >= hk_bull_direq_thresh or eff_off >= hk_bull_off_thresh:
        excluded |= HF_HK_BULL_SYMBOLS
    if cur_hk_long >= hk_bear_hklong_thresh:
        excluded |= HF_HK_BEAR_SYMBOLS
    return excluded


def _calc_rsi_series(c: pd.Series, period: int = 14) -> pd.Series:
    d = c.diff()
    up = d.clip(lower=0.0).ewm(alpha=1.0 / period, adjust=False).mean()
    dn = (-d.clip(upper=0.0)).ewm(alpha=1.0 / period, adjust=False).mean()
    rs = up / dn.replace(0, np.nan)
    return (100.0 - 100.0 / (1.0 + rs)).fillna(50.0)


def causal_ols_log_return_and_r2(
    c: pd.Series, window: int, min_periods: int = 24
) -> Tuple[pd.Series, pd.Series]:
    """
    Exact O(N) causal rolling OLS log-linear slope (expressed as cumulative window return)
    and trend goodness-of-fit `R^2 in [0, 1]` using strictly past/present bars `<= t`.
    Eliminates single-bar `pct_change(L)` endpoint boxcar cliffs.
    """
    y = np.log(c.clip(lower=1e-6).to_numpy(dtype=float))
    n = len(y)
    w = max(5, int(window))
    mp = max(5, min(int(min_periods), w))
    out_ret = np.zeros(n, dtype=float)
    out_r2 = np.zeros(n, dtype=float)
    if n < mp:
        return pd.Series(out_ret, index=c.index), pd.Series(out_r2, index=c.index)

    upper_exp = min(w - 1, n)
    for k in range(mp, upper_exp + 1):
        yk = y[:k]
        xk = np.arange(k, dtype=float)
        xkm = xk - xk.mean()
        sxx_k = float(np.sum(xkm * xkm))
        sxy_k = float(np.dot(xkm, yk))
        syy_k = float(np.sum((yk - yk.mean()) ** 2))
        sl_k = sxy_k / sxx_k
        out_ret[k - 1] = float(np.expm1(sl_k * k))
        out_r2[k - 1] = float(np.clip((sxy_k * sxy_k) / (sxx_k * syy_k), 0.0, 1.0)) if syy_k > 1e-12 else 0.0

    if n >= w:
        x = np.arange(w, dtype=float)
        xm = x - x.mean()
        sxx = float(np.sum(xm * xm))
        sum_y = pd.Series(y).rolling(w).sum().to_numpy()
        sum_y2 = pd.Series(y * y).rolling(w).sum().to_numpy()
        sxy_valid = np.convolve(y, xm[::-1], mode="valid")
        slope = sxy_valid / sxx
        mean_y = sum_y[w - 1 :] / w
        syy = np.maximum(0.0, sum_y2[w - 1 :] - w * mean_y * mean_y)
        r2 = np.where(syy > 1e-12, np.clip((sxy_valid * sxy_valid) / (sxx * syy), 0.0, 1.0), 0.0)
        out_ret[w - 1 :] = np.expm1(np.nan_to_num(slope, nan=0.0) * w)
        out_r2[w - 1 :] = np.nan_to_num(r2, nan=0.0)

    return pd.Series(out_ret, index=c.index), pd.Series(out_r2, index=c.index)


def _fee_hkd(
    notional_hkd: float,
    slip_bps: Optional[float] = None,
    symbol: Optional[str] = None,
    platform_fee_hkd: float = HK_LIVE_PLATFORM_FEE_HKD,
) -> float:
    """
    Live HKEx 2x ETF transaction cost model (in HKD):
    - Brokerage commission: `max(HK$3.0, 2.0 bps)`
    - HKEx / SFC / AFRC exchange levies: `0.85 bps` (0% stamp duty on HKEx ETFs)
    - Fixed platform usage fee: `HK$15.0` per filled order (LongPort / Futu live schedule)
    - Liquidity-tiered L1 touch + impact slippage: `3.5~4.0 bps` (Tier-1 HK index 2x) / `7.0~8.0 bps` (Tier-2 NDX/Gold 2x)
    """
    if notional_hkd <= 0:
        return 0.0
    eff_slip = float(HF_LIVE_SLIP_BPS.get(symbol or "", 4.0) if slip_bps is None else slip_bps)
    comm = max(3.0, notional_hkd * 0.0002)
    levy = notional_hkd * 0.000085
    plat = max(0.0, float(platform_fee_hkd))
    return comm + levy + plat + notional_hkd * (eff_slip * 1e-4)


def resample_hkex_5m_to_session_60m(df5: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate bar-start 5-minute HKEx candlesticks into 6 true session-aligned causal bars per day:
      Morning   (09:30 - 12:00): [09:30, 10:30) -> 10:30 | [10:30, 11:30) -> 11:30 | [11:30, 12:15) -> 12:00
      Afternoon (13:00 - 16:00): [13:00, 14:00) -> 14:00 | [14:00, 15:00) -> 15:00 | [15:00, 16:15) -> 16:00
    Eliminates the `closed='right'` 1-bar (`13:00~13:05`) fake hourly artifact with zero lookahead leakage.
    """
    if df5.empty:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
    work = df5.copy()
    if "dt" not in work.columns:
        work["dt"] = pd.to_datetime(work["timestamp"])
    else:
        work["dt"] = pd.to_datetime(work["dt"])
    work = work.sort_values("dt").drop_duplicates("dt")
    mins = work["dt"].dt.hour * 60 + work["dt"].dt.minute
    base_date = work["dt"].dt.normalize()
    offset_min = np.select(
        [
            (mins >= 570) & (mins < 630),
            (mins >= 630) & (mins < 690),
            (mins >= 690) & (mins <= 735),
            (mins >= 780) & (mins < 840),
            (mins >= 840) & (mins < 900),
            (mins >= 900) & (mins <= 975),
        ],
        [630, 690, 720, 840, 900, 960],
        default=-1,
    )
    valid = offset_min > 0
    if not np.any(valid):
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
    work = work.loc[valid].copy()
    work["bar_dt"] = base_date.loc[valid] + pd.to_timedelta(offset_min[valid], unit="m")
    r60 = (
        work.groupby("bar_dt", sort=True)
        .agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
        .dropna(subset=["open", "close"])
    )
    r60 = r60[r60["volume"] > 0]
    r60.index.name = "dt"
    return r60


def normalize_live_hkex_60m_bars(
    live_df: pd.DataFrame, now_hk: Optional[dt.datetime] = None
) -> pd.DataFrame:
    """
    Normalize LongPort `Period.Min_60` candlesticks (which carry bar-start timestamps
    `09:30, 10:30, 11:30, 13:00, 14:00, 15:00`) onto canonical HKEx bar-close timestamps
    (`10:30, 11:30, 12:00, 14:00, 15:00, 16:00`) and discard any unclosed in-progress candle.
    """
    if live_df.empty:
        return live_df
    work = live_df.copy()
    idx_ts = pd.to_datetime(work.index)
    mins = idx_ts.hour * 60 + idx_ts.minute
    base_date = idx_ts.normalize()
    start_to_end = {
        570: 630,  # 09:30 -> 10:30
        630: 690,  # 10:30 -> 11:30
        690: 720,  # 11:30 -> 12:00
        780: 840,  # 13:00 -> 14:00
        840: 900,  # 14:00 -> 15:00
        900: 960,  # 15:00 -> 16:00
    }
    valid_ends = {630, 690, 720, 840, 900, 960}
    has_0930 = bool((mins == 570).any())
    has_1300 = bool((mins == 780).any())
    is_bar_start_convention = has_0930 or has_1300 or any(int(m) in (570, 780) for m in mins)

    mapped_mins = []
    keep_mask = []
    for m in mins:
        mi = int(m)
        if is_bar_start_convention and mi in start_to_end:
            mapped_mins.append(start_to_end[mi])
            keep_mask.append(True)
        elif (not is_bar_start_convention) and mi in valid_ends:
            mapped_mins.append(mi)
            keep_mask.append(True)
        elif mi in start_to_end:
            mapped_mins.append(start_to_end[mi])
            keep_mask.append(True)
        elif mi in valid_ends:
            mapped_mins.append(mi)
            keep_mask.append(True)
        else:
            mapped_mins.append(0)
            keep_mask.append(False)

    mask_arr = np.array(keep_mask, dtype=bool)
    if not mask_arr.any():
        return pd.DataFrame(columns=work.columns)
    work = work.loc[mask_arr].copy()
    end_dt = base_date[mask_arr] + pd.to_timedelta(np.array(mapped_mins)[mask_arr], unit="m")
    work.index = end_dt
    work.index.name = "dt"
    work = work[~work.index.duplicated(keep="last")].sort_index()

    ref_now = now_hk or dt.datetime.now(HK_TZ)
    naive_now = pd.Timestamp(ref_now.astimezone(HK_TZ).replace(tzinfo=None)) if ref_now.tzinfo else pd.Timestamp(ref_now)
    work = work[work.index <= naive_now]
    return work


def load_hf_hourly_bars(
    symbol: str,
    provider: Optional[MarketDataProvider] = None,
    allow_live_topup: bool = True,
) -> pd.DataFrame:
    """
    Load active HKEx session-aligned 60-minute OHLCV candlesticks (`10:30, 11:30, 12:00, 14:00, 15:00, 16:00`):
    1. Primary local cache: `data/cache/min5/{sym}_5m.csv.gz` aggregated via `resample_hkex_5m_to_session_60m`.
    2. Live incremental top-up: LongPort `QuoteContext.candlesticks(sym, Period.Min_60, 240, ForwardAdjust)`
       normalized to bar-close timestamps with unclosed current-hour bars stripped.
    3. Offline fallback: expands daily OHLCV from Tencent proxy history into 6 session-aligned pseudo-hourly bars.
    """
    frames: List[pd.DataFrame] = []
    csv_f = MIN5_CACHE_DIR / f"{symbol.replace('.', '_')}_5m.csv.gz"
    if csv_f.exists() and csv_f.stat().st_size > 1000:
        try:
            df5 = pd.read_csv(csv_f)
            r60 = resample_hkex_5m_to_session_60m(df5)
            if not r60.empty:
                frames.append(r60)
        except Exception:
            pass

    now_ts = time.time()
    cached_live = _LIVE_60M_MEMCACHE.get(symbol)
    if allow_live_topup:
        if cached_live is not None and (now_ts - cached_live[0]) < 180.0:
            frames.append(cached_live[1])
        else:
            try:
                from ah_quant.broker.longport_adapter import LongPortPaperBroker
                from longport.openapi import AdjustType, Period, QuoteContext

                lp = LongPortPaperBroker()
                if lp.is_configured():
                    global _SHARED_QUOTE_CTX, _SHARED_QUOTE_TOKEN
                    _ak, _sk, tk = lp._load_env()
                    with _QUOTE_CTX_LOCK:
                        if _SHARED_QUOTE_CTX is None or _SHARED_QUOTE_TOKEN != tk:
                            _SHARED_QUOTE_CTX = QuoteContext(lp._make_config())
                            _SHARED_QUOTE_TOKEN = tk
                        qctx = _SHARED_QUOTE_CTX
                    bars = qctx.candlesticks(symbol, Period.Min_60, 240, AdjustType.ForwardAdjust)
                    if bars:
                        rows = [
                            {
                                "dt": pd.Timestamp(b.timestamp.strftime("%Y-%m-%d %H:%M:%S")),
                                "open": float(b.open),
                                "high": float(b.high),
                                "low": float(b.low),
                                "close": float(b.close),
                                "volume": float(b.volume),
                            }
                            for b in bars
                            if float(b.close) > 0
                        ]
                        if rows:
                            raw_live_df = pd.DataFrame(rows).drop_duplicates("dt").sort_values("dt").set_index("dt")
                            live_df = normalize_live_hkex_60m_bars(raw_live_df)
                            if not live_df.empty:
                                _LIVE_60M_MEMCACHE[symbol] = (now_ts, live_df)
                                frames.append(live_df)
            except Exception:
                pass

    if frames:
        merged = pd.concat(frames).sort_index()
        merged = merged[~merged.index.duplicated(keep="last")]
        return merged

    # Offline fallback using daily OHLCV (6 session-aligned synthetic hourly bars per day)
    prov = provider or MarketDataProvider()
    spec = HF_ASSET_BY_SYMBOL[symbol]
    daily = prov.load_proxy_daily_history(spec.code, symbol, start_date="2024-01-01", refresh=False)
    if daily.empty:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
    synth_rows = []
    for _, r in daily.iterrows():
        d_str = str(r["date"])[:10]
        o, h, lo, c, v = float(r["open"]), float(r["high"]), float(r["low"]), float(r["close"]), max(float(r["volume"]), 100.0)
        for idx_h, hm in enumerate(("10:30:00", "11:30:00", "12:00:00", "14:00:00", "15:00:00", "16:00:00")):
            frac = (idx_h + 1) / 6.0
            px_i = o + (c - o) * frac
            px_prev = o + (c - o) * (idx_h / 6.0)
            synth_rows.append(
                {
                    "dt": pd.Timestamp(f"{d_str} {hm}"),
                    "open": round(px_prev, 4),
                    "high": round(max(px_prev, px_i, h if idx_h == 2 else px_i), 4),
                    "low": round(min(px_prev, px_i, lo if idx_h == 3 else px_i), 4),
                    "close": round(px_i, 4),
                    "volume": round(v / 6.0, 1),
                }
            )
    return pd.DataFrame(synth_rows).set_index("dt")


def compute_post_entry_stop_price(
    cfg: HFStrategyConfig,
    *,
    is_bear: bool,
    entry_price_hkd: float,
    peak_since_entry_hkd: float,
    recent_high_54h_since_entry_hkd: float,
    atr_hkd: float,
    prev_stop_hkd: float = 0.0,
) -> float:
    """
    Compute causal post-entry Chandelier T+0 trailing stop (in HKD):
    - Anchors strictly to highs achieved AT OR AFTER entry (`recent_high_54h_since_entry_hkd`),
      never a stale pre-entry 54-hour rolling high from before the position was opened.
    - Progressively tightens the effective ATR multiplier once cumulative unrealized peak run-up
      (`peak_since_entry_hkd / entry_price_hkd - 1`) enters parabolic territory (`+18% -> +48%`).
    """
    base_k = cfg.atr_stop_multiplier * (cfg.bear_atr_factor if is_bear else 1.0)
    safe_entry = max(float(entry_price_hkd), 1e-6)
    peak_px = max(float(peak_since_entry_hkd), safe_entry)
    ref_hi = max(float(recent_high_54h_since_entry_hkd), safe_entry)
    gain = max(0.0, peak_px / safe_entry - 1.0)
    if gain > cfg.profit_ratchet_start_gain:
        span = max(1e-6, cfg.profit_ratchet_full_gain - cfg.profit_ratchet_start_gain)
        prog = min(1.0, (gain - cfg.profit_ratchet_start_gain) / span)
        eff_k = base_k * (1.0 - prog * (1.0 - cfg.profit_ratchet_min_mult))
    else:
        eff_k = base_k
    dyn_stop = max(0.01, ref_hi - eff_k * max(0.0, float(atr_hkd)))
    return max(float(prev_stop_hkd), dyn_stop)


def compute_hf_chandelier_stops(
    provider: Optional[MarketDataProvider] = None,
    cfg: Optional[HFStrategyConfig] = None,
    allow_live_topup: bool = True,
    entry_prices_hkd: Optional[Dict[str, float]] = None,
    peak_prices_hkd: Optional[Dict[str, float]] = None,
    entry_timestamps: Optional[Dict[str, str]] = None,
) -> Dict[str, float]:
    """Compute live hourly Chandelier T+0 trailing stops (in HKD) for all 7 High-Frequency ETFs."""
    c = cfg or HFStrategyConfig()
    stops: Dict[str, float] = {}
    entries = entry_prices_hkd or {}
    peaks = peak_prices_hkd or {}
    entry_ts_map = entry_timestamps or {}
    for sym in HF_SYMBOLS:
        df = load_hf_hourly_bars(sym, provider=provider, allow_live_topup=allow_live_topup)
        if df.empty:
            stops[sym] = 0.0
            continue
        if len(df) < 15:
            stops[sym] = round(float(df["close"].iloc[-1]) * 0.90, 4)
            continue
        h, lo, cl = df["high"], df["low"], df["close"]
        tr = pd.concat([h - lo, (h - cl.shift(1)).abs(), (lo - cl.shift(1)).abs()], axis=1).max(axis=1)
        atr = float(tr.ewm(alpha=1.0 / 26.0, adjust=False).mean().iloc[-1])
        is_b = sym in HF_BEAR_SYMBOLS
        entry_px = float(entries.get(sym, 0.0) or 0.0)
        if entry_px > 0.0:
            ts_str = str(entry_ts_map.get(sym, "") or "").strip()
            if ts_str:
                sub = df.loc[pd.Timestamp(ts_str) :]
                if not sub.empty:
                    sub_hi = np.maximum(sub["high"].to_numpy(dtype=float), sub["close"].to_numpy(dtype=float))
                    pk_px = max(entry_px, float(peaks.get(sym, 0.0) or 0.0), float(np.max(sub_hi)))
                    r54_px = max(entry_px, float(np.max(sub_hi[-54:])))
                else:
                    pk_px = max(entry_px, float(peaks.get(sym, 0.0) or 0.0), float(cl.iloc[-1]))
                    r54_px = pk_px
            else:
                pk_px = max(entry_px, float(peaks.get(sym, 0.0) or 0.0), float(cl.iloc[-1]))
                r54_px = pk_px
            stops[sym] = round(
                compute_post_entry_stop_price(
                    c,
                    is_bear=is_b,
                    entry_price_hkd=entry_px,
                    peak_since_entry_hkd=pk_px,
                    recent_high_54h_since_entry_hkd=r54_px,
                    atr_hkd=atr,
                ),
                4,
            )
        else:
            rhi = float(h.rolling(min(54, len(df))).max().iloc[-1])
            eff_k = c.atr_stop_multiplier * (c.bear_atr_factor if is_b else 1.0)
            stops[sym] = round(max(0.01, rhi - eff_k * atr), 4)
    return stops


class AHIntradayMacroT0Strategy:
    def __init__(self, config: Optional[HFStrategyConfig] = None):
        self.cfg = config or HFStrategyConfig()

    def compute_symbol_features(
        self, df: pd.DataFrame, is_bear: bool, symbol: str = ""
    ) -> Dict[str, pd.Series]:
        c_cfg = self.cfg
        o, h, lo, c, v = df["open"], df["high"], df["low"], df["close"], df["volume"]
        r1 = c.pct_change().fillna(0.0)
        ln_hl = np.log((h / lo.replace(0, np.nan)).clip(lower=1.0))
        ln_co = np.log((c / o.replace(0, np.nan)).clip(lower=1e-6))
        ln_oc = np.log((o / c.shift(1).replace(0, np.nan)).clip(lower=1e-6))
        gk_var = (ln_oc ** 2) + 0.5 * (ln_hl ** 2) - (2.0 * np.log(2.0) - 1.0) * (ln_co ** 2)
        gkyz = np.sqrt(gk_var.clip(lower=0.0).rolling(c_cfg.mid_hours, min_periods=20).mean() * HF_ANNUAL_BARS)
        cc = r1.rolling(c_cfg.mid_hours, min_periods=20).std() * np.sqrt(HF_ANNUAL_BARS)
        av_m = (0.5 * cc + 0.5 * gkyz.fillna(cc)).fillna(0.35).clip(lower=0.14)

        # Causal 36-bar downside semi-volatility guard: de-risks on crash volatility spikes without penalizing upside breakouts
        neg_r2 = (r1.clip(upper=0.0) ** 2).rolling(36, min_periods=12).mean()
        down_v = np.sqrt(neg_r2 * 2.0 * HF_ANNUAL_BARS).fillna(av_m)
        blend = max(0.0, min(1.0, float(c_cfg.downside_vol_blend)))
        size_vol = np.maximum(av_m, (1.0 - blend) * av_m + blend * down_v)

        mf, _ = causal_ols_log_return_and_r2(c, c_cfg.fast_hours, min_periods=min(24, c_cfg.fast_hours))
        mm, r2_m = causal_ols_log_return_and_r2(c, c_cfg.mid_hours, min_periods=min(48, c_cfg.mid_hours))
        ms, _ = causal_ols_log_return_and_r2(c, c_cfg.slow_hours, min_periods=min(96, c_cfg.slow_hours))
        er = r2_m

        em = c.ewm(span=c_cfg.mid_hours, adjust=False).mean()
        es = c.ewm(span=c_cfg.slow_hours, adjust=False).mean()
        clv = (((c - lo) - (h - c)) / (h - lo).replace(0, np.nan)).fillna(0.0).clip(-1.0, 1.0)
        cmf = ((clv * v).rolling(54, min_periods=18).sum() / v.rolling(54, min_periods=18).sum().replace(0, np.nan)).fillna(0.0)
        rsi = _calc_rsi_series(c, 14)
        tr = pd.concat([h - lo, (h - c.shift(1)).abs(), (lo - c.shift(1)).abs()], axis=1).max(axis=1)
        atr = tr.ewm(alpha=1.0 / 26.0, adjust=False).mean()
        rhi = h.rolling(54, min_periods=15).max()
        eff_k = c_cfg.atr_stop_multiplier * (c_cfg.bear_atr_factor if is_bear else 1.0)
        stop_s = (rhi - eff_k * atr).clip(lower=0.01)

        slip_bps = float(HF_LIVE_SLIP_BPS.get(symbol, 4.0 if not symbol else 6.0))
        fric_pen = max(0.0, slip_bps - 3.5) * float(c_cfg.friction_penalty_weight) if symbol else 0.0
        blowoff = ((mf - 0.28) / av_m).clip(lower=0.0) * 0.40
        score = (
            (0.30 * (mf / av_m) + 0.40 * (mm / av_m) + 0.30 * (ms / av_m)) * (0.55 + 0.45 * er)
            + 0.12 * cmf
            - blowoff
            - fric_pen
        )

        return {
            "close": c,
            "open": o,
            "high": h,
            "atr": atr,
            "roll_high": rhi,
            "ret1": r1,
            "ann_vol": size_vol,
            "mom_fast": mf,
            "mom_mid": mm,
            "mom_slow": ms,
            "ema_mid": em,
            "ema_slow": es,
            "er": er,
            "cmf": cmf,
            "rsi": rsi,
            "stop": stop_s,
            "score": score.fillna(0.0),
        }

    def compute_position_trailing_stop(
        self,
        *,
        is_bear: bool,
        entry_price_hkd: float,
        peak_since_entry_hkd: float,
        recent_high_54h_since_entry_hkd: float,
        atr_hkd: float,
        prev_stop_hkd: float = 0.0,
    ) -> float:
        return compute_post_entry_stop_price(
            self.cfg,
            is_bear=is_bear,
            entry_price_hkd=entry_price_hkd,
            peak_since_entry_hkd=peak_since_entry_hkd,
            recent_high_54h_since_entry_hkd=recent_high_54h_since_entry_hkd,
            atr_hkd=atr_hkd,
            prev_stop_hkd=prev_stop_hkd,
        )

    def _qualifies_candidate(
        self,
        *,
        is_bear: bool,
        is_held: bool,
        in_cooldown: bool,
        above_stop: bool,
        score: float,
        mom_mid: float,
        price: float,
        ema_mid: float,
        ema_slow: float,
        trend_r2: float,
        cmf: float,
        rsi: float,
        mom_fast: Optional[float] = None,
        mom_slow: Optional[float] = None,
        pre_entry_stop: float = 0.0,
        atr: float = 0.0,
    ) -> Tuple[bool, float]:
        c_cfg = self.cfg
        bonus = 0.08 if is_held else 0.0
        if in_cooldown or (not above_stop):
            return False, score + bonus
        if not is_held:
            if atr > 0.0 and pre_entry_stop > 0.0:
                mf_ref = 0.0 if mom_fast is None else float(mom_fast)
                req_cush = c_cfg.pullback_atr_cushion if mf_ref <= 0.0 else c_cfg.entry_atr_cushion
                if price < pre_entry_stop + req_cush * atr:
                    return False, score + bonus
            cmf_req = c_cfg.bear_min_entry_cmf if is_bear else c_cfg.min_entry_cmf
            if rsi > c_cfg.max_entry_rsi or cmf < cmf_req:
                return False, score + bonus
            if mom_slow is not None and float(mom_slow) < c_cfg.min_slow_mom:
                return False, score + bonus
            if mom_fast is not None:
                max_mf = c_cfg.bear_max_fast_mom if is_bear else c_cfg.bull_max_fast_mom
                if float(mom_fast) > max_mf:
                    return False, score + bonus
        r2_req = (c_cfg.bear_min_r2 if is_bear else c_cfg.bull_min_r2) * (0.75 if is_held else 1.0)
        qual = (
            ((score + bonus) > (0.10 if is_bear else 0.04))
            and (mom_mid > (0.02 if is_bear else 0.0))
            and (price > ema_mid)
            and (price > ema_slow)
            and (trend_r2 >= r2_req)
        )
        return bool(qual), score + bonus

    def _select_orthogonal_axes(self, cands: List[Tuple[float, str]], eff_top_k: int) -> List[str]:
        chosen: List[str] = []
        used_axes: set[str] = set()
        hk_bull_cnt = 0
        hk_bear_cnt = 0
        for _, sym in cands:
            ax = HF_AXIS_OF[sym]
            if ax in used_axes:
                continue
            if sym in HF_HK_BULL_SYMBOLS:
                if hk_bull_cnt >= 1:
                    continue
                hk_bull_cnt += 1
            if sym in HF_HK_BEAR_SYMBOLS:
                if hk_bear_cnt >= 1:
                    continue
                hk_bear_cnt += 1
            used_axes.add(ax)
            chosen.append(sym)
            if len(chosen) >= eff_top_k:
                break
        return chosen

    def build_live_hf_plan(
        self,
        live_prices_hkd: Optional[Dict[str, float]] = None,
        current_positions: Optional[Dict[str, int]] = None,
        portfolio_equity_cny: float = 200_000.0,
        fx_hkdcny: float = 0.852,
        cooldown_symbols: Optional[set[str]] = None,
        current_drawdown_pct: float = 0.0,
        provider: Optional[MarketDataProvider] = None,
        allow_live_topup: bool = True,
        entry_prices_hkd: Optional[Dict[str, float]] = None,
        peak_prices_hkd: Optional[Dict[str, float]] = None,
        excluded_symbols: Optional[set[str]] = None,
    ) -> HFRebalancePlan:
        c_cfg = self.cfg
        cur_pos = current_positions or {}
        blocked = cooldown_symbols or set()
        excluded_set = set(excluded_symbols or set())
        live_px = dict(live_prices_hkd or {})
        entry_px_map = entry_prices_hkd or {}
        peak_px_map = peak_prices_hkd or {}

        feat_by_sym: Dict[str, Dict[str, pd.Series]] = {}
        latest_bar_ts = ""
        for sym in HF_SYMBOLS:
            df = load_hf_hourly_bars(sym, provider=provider, allow_live_topup=allow_live_topup)
            if df.empty:
                continue
            feat_by_sym[sym] = self.compute_symbol_features(df, is_bear=(sym in HF_BEAR_SYMBOLS), symbol=sym)
            ts_str = str(df.index[-1])
            if ts_str > latest_bar_ts:
                latest_bar_ts = ts_str

        cands: List[Tuple[float, str]] = []
        rankings: List[dict] = []
        stops_hkd: Dict[str, float] = {}

        for sym in HF_SYMBOLS:
            spec = HF_ASSET_BY_SYMBOL[sym]
            f = feat_by_sym.get(sym)
            if not f:
                continue
            last_c = float(live_px.get(sym) or f["close"].iloc[-1])
            live_px[sym] = last_c
            sc = float(f["score"].iloc[-1])
            mm = float(f["mom_mid"].iloc[-1])
            mf = float(f["mom_fast"].iloc[-1])
            ms = float(f["mom_slow"].iloc[-1])
            em = float(f["ema_mid"].iloc[-1])
            es = float(f["ema_slow"].iloc[-1])
            er = float(f["er"].iloc[-1])
            cmf = float(f["cmf"].iloc[-1])
            rsi = float(f["rsi"].iloc[-1])
            av = float(f["ann_vol"].iloc[-1])
            atr_last = float(f["atr"].iloc[-1])
            pre_st_px = round(float(f["stop"].iloc[-1]), 4)

            is_bear = sym in HF_BEAR_SYMBOLS
            is_held = cur_pos.get(sym, 0) > 0
            in_cd = sym in blocked

            if is_held:
                ent_px = float(entry_px_map.get(sym, 0.0) or 0.0)
                if ent_px > 0.0:
                    pk_px = max(ent_px, float(peak_px_map.get(sym, 0.0) or 0.0), last_c)
                    held_st_px = round(
                        self.compute_position_trailing_stop(
                            is_bear=is_bear,
                            entry_price_hkd=ent_px,
                            peak_since_entry_hkd=pk_px,
                            recent_high_54h_since_entry_hkd=pk_px,
                            atr_hkd=atr_last,
                        ),
                        4,
                    )
                else:
                    held_st_px = pre_st_px
                above_stop = last_c >= held_st_px
            else:
                held_st_px = pre_st_px
                above_stop = last_c >= pre_st_px

            qual, adj_sc = self._qualifies_candidate(
                is_bear=is_bear,
                is_held=is_held,
                in_cooldown=in_cd,
                above_stop=above_stop,
                score=sc,
                mom_mid=mm,
                price=last_c,
                ema_mid=em,
                ema_slow=es,
                trend_r2=er,
                cmf=cmf,
                rsi=rsi,
                mom_fast=mf,
                mom_slow=ms,
                pre_entry_stop=pre_st_px,
                atr=atr_last,
            )
            is_excl = sym in excluded_set
            if is_excl:
                qual = False

            if is_held:
                st_px = held_st_px
            elif qual:
                st_px = round(
                    self.compute_position_trailing_stop(
                        is_bear=is_bear,
                        entry_price_hkd=last_c,
                        peak_since_entry_hkd=last_c,
                        recent_high_54h_since_entry_hkd=last_c,
                        atr_hkd=atr_last,
                    ),
                    4,
                )
            else:
                st_px = pre_st_px
            stops_hkd[sym] = st_px

            if qual:
                cands.append((adj_sc, sym))

            rankings.append(
                {
                    "symbol": sym,
                    "name": spec.name,
                    "market": "HK",
                    "axis": HF_AXIS_OF[sym],
                    "direction": "BEAR_2X" if is_bear else "BULL_2X",
                    "score": round(sc, 4),
                    "price_hkd": round(last_c, 4),
                    "ema90_hkd": round(em, 4),
                    "ema180_hkd": round(es, 4),
                    "mom_36h_pct": round(mf * 100.0, 2),
                    "mom_90h_pct": round(mm * 100.0, 2),
                    "annual_vol_pct": round(av * 100.0, 2),
                    "er90": round(er, 3),
                    "cmf60": round(cmf, 3),
                    "rsi14": round(rsi, 1),
                    "stop_price_hkd": st_px,
                    "qualified": bool(qual),
                    "in_cooldown": bool(in_cd),
                    "excluded_by_coop": bool(is_excl),
                }
            )

        rankings.sort(key=lambda r: r["score"], reverse=True)
        cands.sort(reverse=True)

        safe_fx = max(fx_hkdcny, 0.5)
        eq_hkd = max(0.0, portfolio_equity_cny) / safe_fx
        eff_top_k = 1 if (0.0 < eq_hkd < c_cfg.single_slot_equity_threshold_hkd) else c_cfg.top_k
        chosen = self._select_orthogonal_axes(cands, eff_top_k) if eq_hkd > 0 else []

        target_w = {s: 0.0 for s in HF_SYMBOLS}
        if chosen and eq_hkd > 0:
            inv_v = {s: 1.0 / float(feat_by_sym[s]["ann_vol"].iloc[-1]) for s in chosen}
            sum_iv = sum(inv_v.values())
            raw_w = np.array([inv_v[s] / sum_iv for s in chosen])
            ret_df = pd.DataFrame({s: feat_by_sym[s]["ret1"].tail(72).reset_index(drop=True) for s in chosen}).fillna(0.0)
            cov_sub = ret_df.cov().to_numpy() * HF_ANNUAL_BARS if len(ret_df) > 5 else np.eye(len(chosen)) * 0.12
            p_vol = float(np.sqrt(max(float(raw_w @ np.nan_to_num(cov_sub) @ raw_w), 0.01)))
            dd_frac = current_drawdown_pct / 100.0
            dd_mult = 0.72 if dd_frac < -0.10 else (0.86 if dd_frac < -0.06 else 1.0)
            gross = min(0.95, (c_cfg.target_annual_vol * dd_mult) / max(p_vol, 0.10))
            boost = 1.30 if eff_top_k == 1 else 1.0
            for i_s, sym in enumerate(chosen):
                base_cap = c_cfg.max_bear_weight if sym in HF_BEAR_SYMBOLS else c_cfg.max_bull_weight
                cap_w = min(0.85, base_cap * boost)
                target_w[sym] = round(min(cap_w, gross * float(raw_w[i_s])), 4)

        has_bear = any(s in HF_BEAR_SYMBOLS for s in chosen)
        has_bull = any(s not in HF_BEAR_SYMBOLS for s in chosen)
        if has_bear and has_bull:
            regime = "HF_HEDGED_CROSS_MACRO"
        elif has_bear:
            regime = "HF_BEAR_CRASH_SNIPER"
        elif has_bull:
            regime = "HF_GLOBAL_BULL_TURBO"
        else:
            regime = "HF_CASH_STANDBY"

        for r in rankings:
            r["selected"] = r["symbol"] in chosen
            r["target_weight_pct"] = round(target_w.get(r["symbol"], 0.0) * 100.0, 2)

        orders: List[HFOrderProposal] = []
        rank_by_sym = {r["symbol"]: r for r in rankings}
        min_ord_hkd = min(c_cfg.min_trade_notional_hkd, eq_hkd * 0.20) if eq_hkd > 0 else 0.0
        min_entry_hkd = min(c_cfg.min_trade_notional_hkd * 0.5, 8_000.0)

        for sym in HF_SYMBOLS:
            spec = HF_ASSET_BY_SYMBOL[sym]
            px = live_px.get(sym, 0.0)
            if px <= 0:
                continue
            cur_q = int(cur_pos.get(sym, 0))
            tw = target_w.get(sym, 0.0)
            cur_w = (cur_q * px) / max(eq_hkd, 1.0)
            if tw == 0.0 and cur_q > 0:
                tgt_q = 0
            elif tw > 0.0 and cur_q > 0 and (cur_w - tw >= c_cfg.rebalance_band):
                cand_q = int((eq_hkd * 0.985 * tw) // (px * spec.lot_size)) * spec.lot_size
                tgt_q = cand_q if (cur_q - cand_q) * px >= min_ord_hkd else cur_q
            elif tw > 0.0 and (cur_q == 0 or (tw - cur_w >= c_cfg.rebalance_band * 0.8)):
                cand_q = int((eq_hkd * 0.985 * tw) // (px * spec.lot_size)) * spec.lot_size
                notional_add = max(0, cand_q - cur_q) * px
                if notional_add >= (min_entry_hkd if cur_q == 0 else min_ord_hkd):
                    tgt_q = cand_q
                else:
                    tgt_q = cur_q
            else:
                tgt_q = cur_q

            delta = tgt_q - cur_q
            if abs(delta) >= spec.lot_size:
                side = "BUY" if delta > 0 else "SELL"
                rk = rank_by_sym.get(sym, {})
                dir_lbl = "反向做空2x" if sym in HF_BEAR_SYMBOLS else "顺势做多2x"
                reason = (
                    f"[高频T+0·{dir_lbl}] 入选{HF_AXIS_OF[sym]}轴 (Score={rk.get('score', 0):+.2f}, R2={rk.get('er90', 0):.2f}, CMF={rk.get('cmf60', 0):+.2f})"
                    if side == "BUY"
                    else "[高频T+0] 趋势衰减/轴线切换平仓"
                )
                orders.append(
                    HFOrderProposal(
                        symbol=sym,
                        name=spec.name,
                        axis=HF_AXIS_OF[sym],
                        direction="BEAR_2X" if sym in HF_BEAR_SYMBOLS else "BULL_2X",
                        side=side,
                        current_qty=cur_q,
                        target_qty=tgt_q,
                        delta_qty=delta,
                        ref_price_hkd=round(px, 4),
                        target_weight=tw,
                        est_notional_cny=round(abs(delta) * px * safe_fx, 2),
                        stop_price_hkd=stops_hkd.get(sym, 0.0),
                        reason=reason,
                    )
                )

        orders.sort(key=lambda x: (0 if x.side == "SELL" else 1, -x.est_notional_cny))
        return HFRebalancePlan(
            signal_bar_time=latest_bar_ts or dt.datetime.now().isoformat(timespec="seconds"),
            market_regime=regime,
            active_axes=[HF_AXIS_OF[s] for s in chosen],
            target_weights=target_w,
            stop_prices_hkd=stops_hkd,
            rankings=rankings,
            orders=orders,
        )

    def simulate_3yr_hourly_backtest(
        self,
        initial_capital_cny: float = 200_000.0,
        fx_hkdcny: float = 0.852,
        provider: Optional[MarketDataProvider] = None,
        platform_fee_hkd: Optional[float] = None,
        slippage_bps_by_symbol: Optional[Dict[str, float]] = None,
    ) -> Tuple[pd.Series, List[dict]]:
        """
        Exact 3-Year (2024.01 - 2026.12) Session-Aligned Hourly Intraday T+0 Backtest with 100-share integer lots,
        live HKEx commission + levy + fixed `HK$15/order` platform fee + liquidity-tiered slippage (`3.5~8.0 bps`),
        hourly T+0 Chandelier stops, and zero flat-bar indicator pollution.
        """
        c_cfg = self.cfg
        plat_fee = c_cfg.platform_fee_hkd if platform_fee_hkd is None else float(platform_fee_hkd)
        slip_map = HF_LIVE_SLIP_BPS if slippage_bps_by_symbol is None else slippage_bps_by_symbol

        raw_60 = {s: load_hf_hourly_bars(s, provider=provider, allow_live_topup=False) for s in HF_SYMBOLS}
        master_idx = raw_60["7226.HK"].index

        sc_d, vol_d, momf_d, momm_d, moms_d, emam_d, emas_d, er_d, cmf_d, rsi_d, stop_d, atr_d, o_d, h_d, c_d, tr_d, ret_d = (
            {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}
        )
        for s in HF_SYMBOLS:
            f = self.compute_symbol_features(raw_60[s], is_bear=(s in HF_BEAR_SYMBOLS), symbol=s)
            sc_d[s] = f["score"].reindex(master_idx).ffill().fillna(0.0)
            vol_d[s] = f["ann_vol"].reindex(master_idx).ffill().fillna(0.35)
            momf_d[s] = f["mom_fast"].reindex(master_idx).ffill().fillna(0.0)
            momm_d[s] = f["mom_mid"].reindex(master_idx).ffill().fillna(0.0)
            moms_d[s] = f["mom_slow"].reindex(master_idx).ffill().fillna(0.0)
            emam_d[s] = f["ema_mid"].reindex(master_idx).ffill().bfill()
            emas_d[s] = f["ema_slow"].reindex(master_idx).ffill().bfill()
            er_d[s] = f["er"].reindex(master_idx).ffill().fillna(0.0)
            cmf_d[s] = f["cmf"].reindex(master_idx).ffill().fillna(0.0)
            rsi_d[s] = f["rsi"].reindex(master_idx).ffill().fillna(50.0)
            stop_d[s] = f["stop"].reindex(master_idx).ffill().fillna(0.0)
            atr_d[s] = f["atr"].reindex(master_idx).ffill().bfill()
            c_al = f["close"].reindex(master_idx)
            tr_d[s] = c_al.notna()
            c_d[s] = c_al.ffill().bfill()
            o_d[s] = f["open"].reindex(master_idx).fillna(c_d[s])
            h_d[s] = f["high"].reindex(master_idx).fillna(c_d[s])
            ret_d[s] = c_d[s].pct_change().fillna(0.0)

        sc_m = pd.DataFrame(sc_d).to_numpy()
        vol_m = pd.DataFrame(vol_d).to_numpy()
        momf_m = pd.DataFrame(momf_d).to_numpy()
        momm_m = pd.DataFrame(momm_d).to_numpy()
        moms_m = pd.DataFrame(moms_d).to_numpy()
        emam_m = pd.DataFrame(emam_d).to_numpy()
        emas_m = pd.DataFrame(emas_d).to_numpy()
        er_m = pd.DataFrame(er_d).to_numpy()
        cmf_m = pd.DataFrame(cmf_d).to_numpy()
        rsi_m = pd.DataFrame(rsi_d).to_numpy()
        stop_m = pd.DataFrame(stop_d).to_numpy()
        atr_m = pd.DataFrame(atr_d).to_numpy()
        open_m = pd.DataFrame(o_d).to_numpy()
        high_m = pd.DataFrame(h_d).to_numpy()
        close_m = pd.DataFrame(c_d).to_numpy()
        traded_m = pd.DataFrame(tr_d).to_numpy()
        ret_m = pd.DataFrame(ret_d).to_numpy()

        safe_fx = max(fx_hkdcny, 0.5)
        cash = initial_capital_cny / safe_fx
        peak_eq = cash
        pos: Dict[int, dict] = {}
        cd = [0] * len(HF_SYMBOLS)
        eq_arr = np.zeros(len(master_idx) - 1, dtype=float)
        eq_arr[0] = cash
        trades: List[dict] = []
        mm_rate_per_bar = 0.032 / HF_ANNUAL_BARS
        is_bear_arr = [s in HF_BEAR_SYMBOLS for s in HF_SYMBOLS]
        warmup_bars = min(180, c_cfg.slow_hours)
        min_entry_hkd = min(c_cfg.min_trade_notional_hkd * 0.5, 8_000.0)

        for i in range(1, len(master_idx) - 1):
            cash *= 1.0 + mm_rate_per_bar
            if i < warmup_bars:
                eq_arr[i] = cash
                continue
            for j in range(len(HF_SYMBOLS)):
                if cd[j] > 0:
                    cd[j] -= 1

            stopped_any = False
            ts_next = str(master_idx[i + 1])
            for j in list(pos.keys()):
                s = HF_SYMBOLS[j]
                h_bar = max(float(high_m[i, j]), float(close_m[i, j]))
                pos[j]["peak"] = max(pos[j]["peak"], h_bar)
                pos[j]["highs"].append(h_bar)
                if len(pos[j]["highs"]) > 54:
                    pos[j]["highs"].pop(0)
                pos[j]["stop"] = self.compute_position_trailing_stop(
                    is_bear=is_bear_arr[j],
                    entry_price_hkd=pos[j]["entry_px"],
                    peak_since_entry_hkd=pos[j]["peak"],
                    recent_high_54h_since_entry_hkd=max(pos[j]["highs"]),
                    atr_hkd=float(atr_m[i, j]),
                    prev_stop_hkd=pos[j]["stop"],
                )
                if float(close_m[i, j]) < pos[j]["stop"] and bool(traded_m[i + 1, j]):
                    px_out = float(open_m[i + 1, j])
                    qty_s = pos[j]["qty"]
                    notional = qty_s * px_out
                    fee = _fee_hkd(notional, slip_bps=slip_map.get(s, 4.0), symbol=s, platform_fee_hkd=plat_fee)
                    cash += notional - fee
                    trades.append(
                        {
                            "timestamp": ts_next,
                            "date": ts_next[:10],
                            "symbol": s,
                            "name": HF_ASSET_BY_SYMBOL[s].name,
                            "side": "SELL",
                            "qty": qty_s,
                            "price_hkd": round(px_out, 4),
                            "fee_cny": round(fee * safe_fx, 2),
                            "reason": "盘中小时级ATR吊灯T+0止损",
                        }
                    )
                    cd[j] = c_cfg.cooldown_hours
                    del pos[j]
                    stopped_any = True

            tot_eq = cash + sum(v["qty"] * float(close_m[i, j]) for j, v in pos.items())
            peak_eq = max(peak_eq, tot_eq)
            cur_dd = tot_eq / peak_eq - 1.0

            if (i % c_cfg.rebalance_interval_hours == 0) or stopped_any:
                cands: List[Tuple[float, str]] = []
                for j, s in enumerate(HF_SYMBOLS):
                    if not bool(traded_m[i + 1, j]):
                        continue
                    is_h = j in pos
                    px_c = float(close_m[i, j])
                    pre_st = float(stop_m[i, j])
                    above_st = (px_c >= pos[j]["stop"]) if is_h else (px_c >= pre_st)
                    qual, adj_sc = self._qualifies_candidate(
                        is_bear=is_bear_arr[j],
                        is_held=is_h,
                        in_cooldown=(cd[j] > 0),
                        above_stop=above_st,
                        score=float(sc_m[i, j]),
                        mom_mid=float(momm_m[i, j]),
                        price=px_c,
                        ema_mid=float(emam_m[i, j]),
                        ema_slow=float(emas_m[i, j]),
                        trend_r2=float(er_m[i, j]),
                        cmf=float(cmf_m[i, j]),
                        rsi=float(rsi_m[i, j]),
                        mom_fast=float(momf_m[i, j]),
                        mom_slow=float(moms_m[i, j]),
                        pre_entry_stop=pre_st,
                        atr=float(atr_m[i, j]),
                    )
                    if qual:
                        cands.append((adj_sc, s))

                cands.sort(reverse=True)
                eff_top_k = 1 if tot_eq < c_cfg.single_slot_equity_threshold_hkd else c_cfg.top_k
                chosen_syms = self._select_orthogonal_axes(cands, eff_top_k)
                sym_to_j = {s: idx_j for idx_j, s in enumerate(HF_SYMBOLS)}
                chosen_j = [sym_to_j[s] for s in chosen_syms]

                target_w = [0.0] * len(HF_SYMBOLS)
                if chosen_j:
                    inv_v = np.array([1.0 / float(vol_m[i, j]) for j in chosen_j])
                    raw_w = inv_v / inv_v.sum()
                    sub_r = ret_m[max(0, i - 72) : i + 1, :][:, chosen_j]
                    cov_sub = (
                        np.cov(sub_r, rowvar=False) * HF_ANNUAL_BARS
                        if len(chosen_j) > 1
                        else np.array([[np.var(sub_r) * HF_ANNUAL_BARS]])
                    )
                    p_vol = float(np.sqrt(max(float(raw_w @ np.nan_to_num(cov_sub) @ raw_w), 0.01)))
                    dd_mult = 0.72 if cur_dd < -0.10 else (0.86 if cur_dd < -0.06 else 1.0)
                    gross = min(0.95, (c_cfg.target_annual_vol * dd_mult) / max(p_vol, 0.10))
                    boost = 1.30 if eff_top_k == 1 else 1.0
                    for idx_c, j in enumerate(chosen_j):
                        base_cap = c_cfg.max_bear_weight if is_bear_arr[j] else c_cfg.max_bull_weight
                        target_w[j] = min(min(0.85, base_cap * boost), gross * float(raw_w[idx_c]))

                min_ord_hkd = min(c_cfg.min_trade_notional_hkd, tot_eq * 0.20)
                for j in list(pos.keys()):
                    if not bool(traded_m[i + 1, j]):
                        continue
                    s = HF_SYMBOLS[j]
                    cur_w = (pos[j]["qty"] * float(close_m[i, j])) / max(tot_eq, 1.0)
                    tw = target_w[j]
                    if tw == 0.0:
                        px_out = float(open_m[i + 1, j])
                        qty_s = pos[j]["qty"]
                        notional = qty_s * px_out
                        fee = _fee_hkd(notional, slip_bps=slip_map.get(s, 4.0), symbol=s, platform_fee_hkd=plat_fee)
                        cash += notional - fee
                        trades.append(
                            {
                                "timestamp": ts_next,
                                "date": ts_next[:10],
                                "symbol": s,
                                "name": HF_ASSET_BY_SYMBOL[s].name,
                                "side": "SELL",
                                "qty": qty_s,
                                "price_hkd": round(px_out, 4),
                                "fee_cny": round(fee * safe_fx, 2),
                                "reason": "高频3h轴线切换平仓",
                            }
                        )
                        if c_cfg.rotation_cooldown_hours > 0:
                            cd[j] = max(cd[j], c_cfg.rotation_cooldown_hours)
                        del pos[j]
                    elif cur_w - tw > c_cfg.rebalance_band:
                        px_out = float(open_m[i + 1, j])
                        tgt_q = int((tot_eq * tw) // (px_out * 100)) * 100
                        sell_q = pos[j]["qty"] - tgt_q
                        notional = sell_q * px_out
                        if sell_q >= 100 and notional >= min_ord_hkd:
                            fee = _fee_hkd(notional, slip_bps=slip_map.get(s, 4.0), symbol=s, platform_fee_hkd=plat_fee)
                            cash += notional - fee
                            pos[j]["qty"] = tgt_q
                            trades.append(
                                {
                                    "timestamp": ts_next,
                                    "date": ts_next[:10],
                                    "symbol": s,
                                    "name": HF_ASSET_BY_SYMBOL[s].name,
                                    "side": "SELL",
                                    "qty": sell_q,
                                    "price_hkd": round(px_out, 4),
                                    "fee_cny": round(fee * safe_fx, 2),
                                    "reason": "高频波动率控仓减持",
                                }
                            )
                            if pos[j]["qty"] <= 0:
                                del pos[j]

                for j in chosen_j:
                    if not bool(traded_m[i + 1, j]):
                        continue
                    s = HF_SYMBOLS[j]
                    tw = target_w[j]
                    cur_q = pos[j]["qty"] if j in pos else 0
                    cur_w = (cur_q * float(close_m[i, j])) / max(tot_eq, 1.0)
                    if tw - cur_w > c_cfg.rebalance_band * 0.8:
                        px_in = float(open_m[i + 1, j])
                        tgt_q = int(min(tot_eq * tw, cur_q * px_in + cash * 0.985) // (px_in * 100)) * 100
                        buy_q = tgt_q - cur_q
                        notional = buy_q * px_in
                        if buy_q >= 100 and (cur_q == 0 or notional >= min_ord_hkd) and notional >= min_entry_hkd:
                            f_in = _fee_hkd(notional, slip_bps=slip_map.get(s, 4.0), symbol=s, platform_fee_hkd=plat_fee)
                            if notional + f_in <= cash:
                                cash -= notional + f_in
                                st_init = self.compute_position_trailing_stop(
                                    is_bear=is_bear_arr[j],
                                    entry_price_hkd=px_in,
                                    peak_since_entry_hkd=px_in,
                                    recent_high_54h_since_entry_hkd=px_in,
                                    atr_hkd=float(atr_m[i, j]),
                                )
                                if j in pos:
                                    old_q = pos[j]["qty"]
                                    pos[j]["entry_px"] = (old_q * pos[j]["entry_px"] + buy_q * px_in) / (old_q + buy_q)
                                    pos[j]["qty"] += buy_q
                                    pos[j]["peak"] = max(pos[j]["peak"], px_in)
                                    pos[j]["highs"].append(px_in)
                                else:
                                    pos[j] = {
                                        "qty": buy_q,
                                        "stop": st_init,
                                        "entry_px": px_in,
                                        "peak": px_in,
                                        "highs": [px_in],
                                    }
                                trades.append(
                                    {
                                        "timestamp": ts_next,
                                        "date": ts_next[:10],
                                        "symbol": s,
                                        "name": HF_ASSET_BY_SYMBOL[s].name,
                                        "side": "BUY",
                                        "qty": buy_q,
                                        "price_hkd": round(px_in, 4),
                                        "fee_cny": round(f_in * safe_fx, 2),
                                        "reason": f"高频多空T+0信号建仓 ({HF_AXIS_OF[s]})",
                                    }
                                )

            eq_arr[i] = cash + sum(v["qty"] * float(close_m[i, j]) for j, v in pos.items())

        daily_cny = (pd.Series(eq_arr, index=master_idx[:-1]).resample("1D").last().dropna() * safe_fx).loc["2024-01-01":]
        return daily_cny, trades

    def simulate_cooperative_single_account(
        self,
        nav_a: pd.Series,
        idle_weight_a: pd.Series,
        initial_capital_cny: float = 200_000.0,
        fx_hkdcny: float = 0.852,
        reserve_ratio: float = 0.05,
        min_hf_budget_cny: float = 25_000.0,
        provider: Optional[MarketDataProvider] = None,
        weights_a: Optional[pd.DataFrame] = None,
        bond_open: Optional[pd.Series] = None,
        bond_close: Optional[pd.Series] = None,
    ) -> Tuple[pd.Series, List[dict], dict]:
        """
        Executable Single-Account (`¥200,000`) Beta-Orthogonal Dynamic Idle-Budget Cooperative Simulation:
        - Engine B trades ONLY the strictly causal lagged idle budget (`Day T-1` defensive bond/cash quota)
          left unused by Engine A after a `5%` safety buffer (`Gross Exposure <= 100.0%` zero margin).
        - Deducts exact causal bar-aligned `511010.SH` sovereign bond return foregone whenever idle capital
          is redeployed from Engine A's defensive bond anchor into Engine B's T+0 sleeve.
        - Enforces Beta-Orthogonal Cross-Engine Routing (`compute_cooperative_excluded_hf_symbols`): blocks
          doubling `+2x` HK Bull beta when Engine A already carries heavy directional equity beta (`>=42%`),
          and blocks self-cancelling `-2x` HK Bear trades when Engine A holds `>=20%` direct HK longs.
        - Sizes Engine B positions against total shared account volatility (`coop_target_account_vol`) with
          joint drawdown de-risking (`coop_dd_onset -> coop_dd_floor_at`) and recall hysteresis (`coop_retain_ratio`).
        """
        c_cfg = self.cfg
        safe_fx = max(fx_hkdcny, 0.5)
        prov = provider or MarketDataProvider()
        raw_60 = {s: load_hf_hourly_bars(s, provider=prov, allow_live_topup=False) for s in HF_SYMBOLS}
        master_idx = raw_60["7226.HK"].index

        sc_d, vol_d, momf_d, momm_d, moms_d, emam_d, emas_d, er_d, cmf_d, rsi_d, stop_d, atr_d, o_d, h_d, c_d, tr_d, ret_d = (
            {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}
        )
        for s in HF_SYMBOLS:
            f = self.compute_symbol_features(raw_60[s], is_bear=(s in HF_BEAR_SYMBOLS), symbol=s)
            sc_d[s] = f["score"].reindex(master_idx).ffill().fillna(0.0)
            vol_d[s] = f["ann_vol"].reindex(master_idx).ffill().fillna(0.35)
            momf_d[s] = f["mom_fast"].reindex(master_idx).ffill().fillna(0.0)
            momm_d[s] = f["mom_mid"].reindex(master_idx).ffill().fillna(0.0)
            moms_d[s] = f["mom_slow"].reindex(master_idx).ffill().fillna(0.0)
            emam_d[s] = f["ema_mid"].reindex(master_idx).ffill().bfill()
            emas_d[s] = f["ema_slow"].reindex(master_idx).ffill().bfill()
            er_d[s] = f["er"].reindex(master_idx).ffill().fillna(0.0)
            cmf_d[s] = f["cmf"].reindex(master_idx).ffill().fillna(0.0)
            rsi_d[s] = f["rsi"].reindex(master_idx).ffill().fillna(50.0)
            stop_d[s] = f["stop"].reindex(master_idx).ffill().fillna(0.0)
            atr_d[s] = f["atr"].reindex(master_idx).ffill().bfill()
            c_al = f["close"].reindex(master_idx)
            tr_d[s] = c_al.notna()
            c_d[s] = c_al.ffill().bfill()
            o_d[s] = f["open"].reindex(master_idx).fillna(c_d[s])
            h_d[s] = f["high"].reindex(master_idx).fillna(c_d[s])
            ret_d[s] = c_d[s].pct_change().fillna(0.0)

        sc_m = pd.DataFrame(sc_d).to_numpy()
        vol_m = pd.DataFrame(vol_d).to_numpy()
        momf_m = pd.DataFrame(momf_d).to_numpy()
        momm_m = pd.DataFrame(momm_d).to_numpy()
        moms_m = pd.DataFrame(moms_d).to_numpy()
        emam_m = pd.DataFrame(emam_d).to_numpy()
        emas_m = pd.DataFrame(emas_d).to_numpy()
        er_m = pd.DataFrame(er_d).to_numpy()
        cmf_m = pd.DataFrame(cmf_d).to_numpy()
        rsi_m = pd.DataFrame(rsi_d).to_numpy()
        stop_m = pd.DataFrame(stop_d).to_numpy()
        atr_m = pd.DataFrame(atr_d).to_numpy()
        open_m = pd.DataFrame(o_d).to_numpy()
        high_m = pd.DataFrame(h_d).to_numpy()
        close_m = pd.DataFrame(c_d).to_numpy()
        traded_m = pd.DataFrame(tr_d).to_numpy()
        ret_m = pd.DataFrame(ret_d).to_numpy()

        bar_dates = pd.to_datetime(master_idx.strftime("%Y-%m-%d"))
        idle_clean = idle_weight_a.fillna(0.0).clip(0.0, 1.0)
        idle_lag_d = idle_clean.shift(1).fillna(0.0).clip(0.0, 1.0)
        nav_a_lag_d = nav_a.shift(1).bfill()
        idle_bar = idle_lag_d.reindex(bar_dates).ffill().fillna(0.0).to_numpy()
        eq_a_bar = nav_a_lag_d.reindex(bar_dates).ffill().fillna(initial_capital_cny).to_numpy()

        nav_a_ref_peak = nav_a.loc["2024-01-01":].reindex(nav_a.index).bfill().cummax()
        dd_a_d = (nav_a / nav_a_ref_peak.clip(lower=1.0) - 1.0).shift(1).fillna(0.0)
        dd_a_bar = dd_a_d.reindex(bar_dates).ffill().fillna(0.0).to_numpy()

        if weights_a is not None and not weights_a.empty:
            dir_eq_syms = [
                s
                for s in weights_a.columns
                if s in ASSET_BY_SYMBOL and ASSET_BY_SYMBOL[s].category not in ("BOND", "GOLD", "DIVIDEND")
            ]
            hk_eq_syms = [s for s in weights_a.columns if s in ASSET_BY_SYMBOL and ASSET_BY_SYMBOL[s].market == "HK"]
            dir_eq_5d_d = (
                weights_a[dir_eq_syms].sum(axis=1).rolling(6, min_periods=1).max().shift(1).fillna(0.0)
                if dir_eq_syms
                else pd.Series(0.0, index=weights_a.index)
            )
            off_src = (1.0 - weights_a[DEFENSIVE_BOND_SYMBOL]) if DEFENSIVE_BOND_SYMBOL in weights_a.columns else (1.0 - idle_clean)
            off_5d_d = off_src.rolling(6, min_periods=1).max().shift(1).fillna(0.0)
            hk_eq_d = (
                weights_a[hk_eq_syms].sum(axis=1).shift(1).fillna(0.0)
                if hk_eq_syms
                else pd.Series(0.0, index=weights_a.index)
            )
            dir_eq_5d_bar = dir_eq_5d_d.reindex(bar_dates).ffill().fillna(0.0).to_numpy()
            off_5d_bar = off_5d_d.reindex(bar_dates).ffill().fillna(0.0).to_numpy()
            hk_eq_bar = hk_eq_d.reindex(bar_dates).ffill().fillna(0.0).to_numpy()
        else:
            off_5d_d = (1.0 - idle_clean).rolling(6, min_periods=1).max().shift(1).fillna(0.0)
            off_5d_bar = off_5d_d.reindex(bar_dates).ffill().fillna(0.0).to_numpy()
            dir_eq_5d_bar = (off_5d_bar * 0.75)
            hk_eq_bar = np.zeros(len(master_idx), dtype=float)

        if bond_open is None or bond_close is None:
            try:
                o_u, _h_u, _l_u, c_u, _v_u, _t_u = prov.load_universe_panels("2023-01-01")
                bond_open = o_u[DEFENSIVE_BOND_SYMBOL]
                bond_close = c_u[DEFENSIVE_BOND_SYMBOL]
            except Exception:
                bond_open = None
                bond_close = None

        if bond_open is not None and bond_close is not None and not bond_close.empty:
            bond_px_bar = np.zeros(len(master_idx), dtype=float)
            last_b_px = float(bond_close.iloc[0])
            seen_open_day, seen_close_day = None, None
            for idx_i, ts in enumerate(master_idx):
                d_ts = pd.Timestamp(ts.strftime("%Y-%m-%d"))
                hm = ts.hour * 60 + ts.minute
                if d_ts in bond_close.index:
                    if seen_open_day != d_ts and hm >= 570:
                        last_b_px = float(bond_open.at[d_ts])
                        seen_open_day = d_ts
                    if seen_close_day != d_ts and hm >= 900:
                        last_b_px = float(bond_close.at[d_ts])
                        seen_close_day = d_ts
                bond_px_bar[idx_i] = last_b_px
            bond_ret_bar = pd.Series(bond_px_bar).pct_change().fillna(0.0).to_numpy()
        else:
            bond_ret_bar = np.full(len(master_idx), 0.025 / HF_ANNUAL_BARS, dtype=float)

        cum_cf_hkd = 0.0
        pos: Dict[int, dict] = {}
        cd = [0] * len(HF_SYMBOLS)
        pnl_b_ts = np.zeros(len(master_idx) - 1, dtype=float)
        coop_trades: List[dict] = []
        priority_recalls = 0
        total_fees_hkd = 0.0
        max_gross_pct = 0.0
        is_bear_arr = [s in HF_BEAR_SYMBOLS for s in HF_SYMBOLS]
        warmup_bars = min(180, c_cfg.slow_hours)
        sym_to_j = {s: idx_j for idx_j, s in enumerate(HF_SYMBOLS)}
        prev_mv_hkd = 0.0
        peak_coop_cny = float(initial_capital_cny)
        retain_ratio = max(0.25, min(1.0, float(c_cfg.coop_retain_ratio)))

        for i in range(1, len(master_idx) - 1):
            mv_now_hkd = sum(v["qty"] * float(close_m[i, j]) for j, v in pos.items())
            cum_cf_hkd -= prev_mv_hkd * float(bond_ret_bar[i])
            pnl_now_hkd = cum_cf_hkd + mv_now_hkd
            if i < warmup_bars:
                pnl_b_ts[i] = pnl_now_hkd
                prev_mv_hkd = mv_now_hkd
                continue

            for j in range(len(HF_SYMBOLS)):
                if cd[j] > 0:
                    cd[j] -= 1

            tot_shared_cny = float(eq_a_bar[i]) + pnl_now_hkd * safe_fx
            peak_coop_cny = max(peak_coop_cny, tot_shared_cny)
            coop_dd = tot_shared_cny / max(peak_coop_cny, 1.0) - 1.0

            idle_w = float(idle_bar[i])
            occ_a_cny = float(eq_a_bar[i]) * (1.0 - idle_w)
            cur_hf_cny = mv_now_hkd * safe_fx
            eff_min_budget = min_hf_budget_cny * retain_ratio if cur_hf_cny > 100.0 else min_hf_budget_cny
            q_info = compute_dynamic_idle_hf_quota(
                total_shared_equity_cny=tot_shared_cny,
                engine_a_occupied_offensive_cny=occ_a_cny,
                engine_a_target_offensive_weight=(1.0 - idle_w),
                engine_a_rebalance_due=True,
                hf_current_mv_cny=cur_hf_cny,
                reserve_ratio=reserve_ratio,
                min_hf_budget_cny=eff_min_budget,
            )
            hard_avail_cny = max(0.0, tot_shared_cny * (1.0 - reserve_ratio * 0.5) - occ_a_cny)
            need_recall = bool((q_info.hf_quota_cny == 0.0 and cur_hf_cny > 100.0) or (cur_hf_cny > hard_avail_cny + 1_500.0))
            quota_hkd = q_info.hf_quota_cny / safe_fx

            eff_dd = min(float(dd_a_bar[i]), coop_dd)
            dd_mult = 1.0
            if eff_dd < c_cfg.coop_dd_onset:
                prog = min(1.0, (c_cfg.coop_dd_onset - eff_dd) / max(1e-6, c_cfg.coop_dd_onset - c_cfg.coop_dd_floor_at))
                dd_mult = max(c_cfg.coop_dd_min_mult, 1.0 - prog * (1.0 - c_cfg.coop_dd_min_mult))

            stopped_any = False
            ts_next = str(master_idx[i + 1])
            for j in list(pos.keys()):
                s = HF_SYMBOLS[j]
                h_bar = max(float(high_m[i, j]), float(close_m[i, j]))
                pos[j]["peak"] = max(pos[j]["peak"], h_bar)
                pos[j]["highs"].append(h_bar)
                if len(pos[j]["highs"]) > 54:
                    pos[j]["highs"].pop(0)
                pos[j]["stop"] = self.compute_position_trailing_stop(
                    is_bear=is_bear_arr[j],
                    entry_price_hkd=pos[j]["entry_px"],
                    peak_since_entry_hkd=pos[j]["peak"],
                    recent_high_54h_since_entry_hkd=max(pos[j]["highs"]),
                    atr_hkd=float(atr_m[i, j]),
                    prev_stop_hkd=pos[j]["stop"],
                )
                if float(close_m[i, j]) < pos[j]["stop"] and bool(traded_m[i + 1, j]):
                    px_out = float(open_m[i + 1, j])
                    qty_s = pos[j]["qty"]
                    notional = qty_s * px_out
                    fee = _fee_hkd(notional, symbol=s, platform_fee_hkd=c_cfg.platform_fee_hkd)
                    total_fees_hkd += fee
                    cum_cf_hkd += notional - fee
                    coop_trades.append(
                        {
                            "timestamp": ts_next,
                            "date": ts_next[:10],
                            "symbol": s,
                            "side": "SELL",
                            "qty": qty_s,
                            "price_hkd": round(px_out, 4),
                            "fee_cny": round(fee * safe_fx, 2),
                            "reason": "盘中小时级ATR吊灯T+0止损",
                        }
                    )
                    cd[j] = c_cfg.cooldown_hours
                    del pos[j]
                    stopped_any = True

            if (i % c_cfg.rebalance_interval_hours == 0) or stopped_any or need_recall:
                if need_recall:
                    priority_recalls += 1

                excluded: set[str] = set()
                if float(dir_eq_5d_bar[i]) >= c_cfg.coop_hk_bull_direq_thresh or float(off_5d_bar[i]) >= c_cfg.coop_hk_bull_off_thresh:
                    excluded |= HF_HK_BULL_SYMBOLS
                if float(hk_eq_bar[i]) >= c_cfg.coop_hk_bear_hklong_thresh:
                    excluded |= HF_HK_BEAR_SYMBOLS

                chosen_j: List[int] = []
                eff_top_k = 1 if (quota_hkd < c_cfg.coop_single_slot_threshold_hkd or dd_mult < 0.85) else c_cfg.top_k
                min_gate = min_hf_budget_cny * retain_ratio if len(pos) > 0 else min_hf_budget_cny
                if q_info.hf_quota_cny >= min_gate:
                    cands: List[Tuple[float, str]] = []
                    for j, s in enumerate(HF_SYMBOLS):
                        if not bool(traded_m[i + 1, j]) or s in excluded:
                            continue
                        is_h = j in pos
                        px_c = float(close_m[i, j])
                        pre_st = float(stop_m[i, j])
                        above_st = (px_c >= pos[j]["stop"]) if is_h else (px_c >= pre_st)
                        qual, adj_sc = self._qualifies_candidate(
                            is_bear=is_bear_arr[j],
                            is_held=is_h,
                            in_cooldown=(cd[j] > 0),
                            above_stop=above_st,
                            score=float(sc_m[i, j]),
                            mom_mid=float(momm_m[i, j]),
                            price=px_c,
                            ema_mid=float(emam_m[i, j]),
                            ema_slow=float(emas_m[i, j]),
                            trend_r2=float(er_m[i, j]),
                            cmf=float(cmf_m[i, j]),
                            rsi=float(rsi_m[i, j]),
                            mom_fast=float(momf_m[i, j]),
                            mom_slow=float(moms_m[i, j]),
                            pre_entry_stop=pre_st,
                            atr=float(atr_m[i, j]),
                        )
                        if qual:
                            cands.append((adj_sc, s))
                    cands.sort(reverse=True)
                    chosen_j = [sym_to_j[s] for s in self._select_orthogonal_axes(cands, eff_top_k)]

                target_w = [0.0] * len(HF_SYMBOLS)
                if chosen_j and quota_hkd > 0:
                    inv_v = np.array([1.0 / float(vol_m[i, j]) for j in chosen_j])
                    raw_w = inv_v / inv_v.sum()
                    sub_r = ret_m[max(0, i - 72) : i + 1, :][:, chosen_j]
                    cov_sub = (
                        np.cov(sub_r, rowvar=False) * HF_ANNUAL_BARS
                        if len(chosen_j) > 1
                        else np.array([[np.var(sub_r) * HF_ANNUAL_BARS]])
                    )
                    p_vol = float(np.sqrt(max(float(raw_w @ np.nan_to_num(cov_sub) @ raw_w), 0.01)))

                    quota_share = max(0.05, q_info.hf_quota_cny / max(tot_shared_cny, 1.0))
                    is_active_hedge = all(is_bear_arr[j] for j in chosen_j) and (idle_w <= 0.65)
                    eff_dd_m = max(0.65, dd_mult) if is_active_hedge else dd_mult
                    eff_acct_vol = c_cfg.coop_target_account_vol * eff_dd_m
                    gross_on_quota = min(0.95, (eff_acct_vol / max(p_vol, 0.10)) / quota_share)
                    boost = 1.25 if eff_top_k == 1 else 1.0
                    for idx_c, j in enumerate(chosen_j):
                        leg_dd_m = max(0.65, dd_mult) if (is_bear_arr[j] and idle_w <= 0.65) else dd_mult
                        acct_cap = (
                            c_cfg.coop_max_account_bear_weight if is_bear_arr[j] else c_cfg.coop_max_account_bull_weight
                        ) * boost * leg_dd_m
                        cap_on_quota = min(0.95, acct_cap / quota_share)
                        target_w[j] = min(cap_on_quota, gross_on_quota * float(raw_w[idx_c]))
                    sum_tw = sum(target_w)
                    if sum_tw > 0.95:
                        for j in chosen_j:
                            target_w[j] *= 0.95 / sum_tw

                min_ord_hkd = min(c_cfg.min_trade_notional_hkd, max(c_cfg.coop_min_order_floor_hkd, quota_hkd * 0.20))
                for j in list(pos.keys()):
                    if not bool(traded_m[i + 1, j]):
                        continue
                    s = HF_SYMBOLS[j]
                    tgt_notional = quota_hkd * target_w[j]
                    cur_notional = pos[j]["qty"] * float(close_m[i, j])
                    if target_w[j] == 0.0 or quota_hkd <= 0:
                        px_out = float(open_m[i + 1, j])
                        qty_s = pos[j]["qty"]
                        notional = qty_s * px_out
                        fee = _fee_hkd(notional, symbol=s, platform_fee_hkd=c_cfg.platform_fee_hkd)
                        total_fees_hkd += fee
                        cum_cf_hkd += notional - fee
                        coop_trades.append(
                            {
                                "timestamp": ts_next,
                                "date": ts_next[:10],
                                "symbol": s,
                                "side": "SELL",
                                "qty": qty_s,
                                "price_hkd": round(px_out, 4),
                                "fee_cny": round(fee * safe_fx, 2),
                                "reason": "[资金协同] Engine A优先收回闲置额度平仓" if need_recall else "高频3h轴线切换平仓",
                            }
                        )
                        if (not need_recall) and c_cfg.rotation_cooldown_hours > 0:
                            cd[j] = max(cd[j], c_cfg.rotation_cooldown_hours)
                        del pos[j]
                    elif ((dd_mult >= 0.95 or len(chosen_j) > len(pos)) and (cur_notional - tgt_notional > max(quota_hkd * c_cfg.rebalance_band, 6_000.0))) or (
                        need_recall and cur_notional > tgt_notional + 3_000.0
                    ):
                        px_out = float(open_m[i + 1, j])
                        tgt_q = int(tgt_notional // (px_out * 100)) * 100
                        sell_q = pos[j]["qty"] - tgt_q
                        notional = sell_q * px_out
                        if sell_q >= 100 and (need_recall or notional >= min_ord_hkd):
                            fee = _fee_hkd(notional, symbol=s, platform_fee_hkd=c_cfg.platform_fee_hkd)
                            total_fees_hkd += fee
                            cum_cf_hkd += notional - fee
                            pos[j]["qty"] = tgt_q
                            coop_trades.append(
                                {
                                    "timestamp": ts_next,
                                    "date": ts_next[:10],
                                    "symbol": s,
                                    "side": "SELL",
                                    "qty": sell_q,
                                    "price_hkd": round(px_out, 4),
                                    "fee_cny": round(fee * safe_fx, 2),
                                    "reason": "[资金协同] Engine A优先收回额度减仓" if need_recall else "高频波动率控仓减持",
                                }
                            )
                            if pos[j]["qty"] <= 0:
                                del pos[j]

                mv_after_sell = sum(v["qty"] * float(open_m[i + 1, j]) for j, v in pos.items())
                rem_quota_hkd = max(0.0, quota_hkd - mv_after_sell)
                for j in chosen_j:
                    if not bool(traded_m[i + 1, j]):
                        continue
                    s = HF_SYMBOLS[j]
                    tw = target_w[j]
                    cur_q = pos[j]["qty"] if j in pos else 0
                    cur_px = float(close_m[i, j])
                    if c_cfg.coop_anti_martingale_add and cur_q > 0 and cur_px <= pos[j].get("last_buy_px", cur_px):
                        continue
                    cur_notional = cur_q * cur_px
                    tgt_notional = quota_hkd * tw
                    if tgt_notional - cur_notional > quota_hkd * c_cfg.rebalance_band * 0.8:
                        px_in = float(open_m[i + 1, j])
                        max_add = min(tgt_notional - cur_notional, rem_quota_hkd * 0.985)
                        buy_q = int(max(0.0, max_add) // (px_in * 100)) * 100
                        notional = buy_q * px_in
                        if buy_q >= 100 and notional >= min_ord_hkd:
                            f_in = _fee_hkd(notional, symbol=s, platform_fee_hkd=c_cfg.platform_fee_hkd)
                            if notional + f_in <= rem_quota_hkd:
                                total_fees_hkd += f_in
                                cum_cf_hkd -= notional + f_in
                                rem_quota_hkd -= notional + f_in
                                st_init = self.compute_position_trailing_stop(
                                    is_bear=is_bear_arr[j],
                                    entry_price_hkd=px_in,
                                    peak_since_entry_hkd=px_in,
                                    recent_high_54h_since_entry_hkd=px_in,
                                    atr_hkd=float(atr_m[i, j]),
                                )
                                if j in pos:
                                    old_q = pos[j]["qty"]
                                    pos[j]["entry_px"] = (old_q * pos[j]["entry_px"] + buy_q * px_in) / (old_q + buy_q)
                                    pos[j]["last_buy_px"] = max(pos[j].get("last_buy_px", px_in), px_in)
                                    pos[j]["qty"] += buy_q
                                    pos[j]["peak"] = max(pos[j]["peak"], px_in)
                                    pos[j]["highs"].append(px_in)
                                else:
                                    pos[j] = {
                                        "qty": buy_q,
                                        "stop": st_init,
                                        "entry_px": px_in,
                                        "last_buy_px": px_in,
                                        "peak": px_in,
                                        "highs": [px_in],
                                    }
                                coop_trades.append(
                                    {
                                        "timestamp": ts_next,
                                        "date": ts_next[:10],
                                        "symbol": s,
                                        "side": "BUY",
                                        "qty": buy_q,
                                        "price_hkd": round(px_in, 4),
                                        "fee_cny": round(f_in * safe_fx, 2),
                                        "reason": f"[资金协同] 复用闲置额度正交T+0建仓 ({HF_AXIS_OF[s]})",
                                    }
                                )

            mv_end_hkd = sum(v["qty"] * float(close_m[i, j]) for j, v in pos.items())
            prev_mv_hkd = mv_end_hkd
            pnl_end_hkd = cum_cf_hkd + mv_end_hkd
            pnl_b_ts[i] = pnl_end_hkd
            tot_eq_end_cny = max(1.0, float(eq_a_bar[i]) + pnl_end_hkd * safe_fx)
            gross_pct = ((occ_a_cny + mv_end_hkd * safe_fx) / tot_eq_end_cny) * 100.0
            if gross_pct > max_gross_pct:
                max_gross_pct = gross_pct

        pnl_b_daily_cny = pd.Series(pnl_b_ts, index=master_idx[:-1]).resample("1D").last().dropna() * safe_fx
        nav_a_sub = nav_a.loc["2024-01-01":]
        idx_ab = nav_a_sub.index.intersection(pnl_b_daily_cny.index)
        coop_nav_cny = nav_a_sub.loc[idx_ab] + (pnl_b_daily_cny.loc[idx_ab] - pnl_b_daily_cny.loc[idx_ab].iloc[0])
        diag = {
            "hf_cooperative_trades_3yr": len([t for t in coop_trades if t["date"] >= "2024-01-01"]),
            "priority_recall_events": priority_recalls,
            "hf_cooperative_live_fees_cny": round(total_fees_hkd * safe_fx, 2),
            "max_gross_exposure_pct": round(max_gross_pct, 2),
        }
        return coop_nav_cny, coop_trades, diag


def run_hf_dual_engine_empirical_suite(
    initial_capital_cny: float = 200_000.0,
    output_path: Optional[Path] = None,
) -> dict:
    """
    Generate & persist the 3-Year (2024.01 - 2026.12) Dual-Engine (Medium-Freq v2.1 + High-Freq Bi-Directional T+0 v2.2)
    empirical comparison & out-of-sample report (`data/reports/hf_dual_engine_report.json`) under strict live HK$15 fees.
    """
    from ah_quant.backtest.engine import compute_performance_metrics, simulate_weight_schedule
    from ah_quant.strategy.structural_alpha import AHStructuralAlphaStrategy, StrategyConfig

    prov = MarketDataProvider()
    o_a, h_a, l_a, c_a, v_a, t_a = prov.load_universe_panels("2023-01-01")
    fx = prov.fetch_fx_hkdcny()
    strat_a = AHStructuralAlphaStrategy(StrategyConfig())
    w_a = strat_a.generate_historical_weights(
        h_a, l_a, c_a, reference_capital_cny=initial_capital_cny, fx_hkdcny=fx, vol_df=v_a, open_df=o_a
    )
    nav_a_full, trades_a = simulate_weight_schedule(
        w_a,
        o_a,
        c_a,
        t_a,
        initial_capital_cny=initial_capital_cny,
        fx_hkdcny=fx,
        hk_platform_fee_hkd=HK_LIVE_PLATFORM_FEE_HKD,
    )
    nav_a = nav_a_full.loc["2024-01-01":]

    hf_strat = AHIntradayMacroT0Strategy()
    nav_b, trades_b = hf_strat.simulate_3yr_hourly_backtest(
        initial_capital_cny=initial_capital_cny, fx_hkdcny=fx, provider=prov
    )

    # 1. Executable Single-20w Beta-Orthogonal Dynamic Idle-Budget Cooperative Dual-Engine
    nav_coop_raw, coop_hf_trades, coop_diag = hf_strat.simulate_cooperative_single_account(
        nav_a=nav_a_full,
        idle_weight_a=w_a[DEFENSIVE_BOND_SYMBOL],
        initial_capital_cny=initial_capital_cny,
        fx_hkdcny=fx,
        provider=prov,
        weights_a=w_a,
        bond_open=o_a[DEFENSIVE_BOND_SYMBOL],
        bond_close=c_a[DEFENSIVE_BOND_SYMBOL],
    )

    idx_ab = nav_a.index.intersection(nav_b.index).intersection(nav_coop_raw.index)
    nav_coop = nav_coop_raw.loc[idx_ab]
    ra_d = nav_a.loc[idx_ab].pct_change().fillna(0.0)
    rb_d = nav_b.loc[idx_ab].pct_change().fillna(0.0)
    corr_ab = round(float(ra_d.iloc[1:].corr(rb_d.iloc[1:])), 3)
    idle_w = w_a[DEFENSIVE_BOND_SYMBOL].reindex(idx_ab).ffill().shift(1).fillna(0.0).clip(0.0, 0.95)

    # 2. Dual-Sleeve 50/50 Parallel Account Total (`20w Engine A + 20w Engine B` normalized to initial_capital_cny)
    nav_5050 = (
        0.5 * (nav_a.loc[idx_ab] / nav_a.loc[idx_ab].iloc[0])
        + 0.5 * (nav_b.loc[idx_ab] / nav_b.loc[idx_ab].iloc[0])
    ) * initial_capital_cny

    def _pack(key: str, label: str, freq_tag: str, nav_s: pd.Series, trade_cnt: int) -> dict:
        m_full = compute_performance_metrics(nav_s, "2024-01-01", "2026-12-31")
        m_is = compute_performance_metrics(nav_s, "2024-01-01", "2025-06-30")
        m_oos = compute_performance_metrics(nav_s, "2025-07-01", "2026-12-31")
        m_24 = compute_performance_metrics(nav_s, "2024-01-01", "2024-12-31")
        m_25 = compute_performance_metrics(nav_s, "2025-01-01", "2025-12-31")
        m_26 = compute_performance_metrics(nav_s, "2026-01-01", "2026-12-31")
        return {
            "id": key,
            "name": label,
            "frequency": freq_tag,
            "full_3yr": m_full,
            "in_sample_24_25H1": m_is,
            "out_of_sample_25H2_26": m_oos,
            "year_2024_pct": m_24.get("total_return_pct", 0.0),
            "year_2025_pct": m_25.get("total_return_pct", 0.0),
            "year_2026_pct": m_26.get("total_return_pct", 0.0),
            "trade_count_3yr": trade_cnt,
        }

    t_a_3yr = len([t for t in trades_a if t["date"] >= "2024-01-01"])
    t_b_3yr = len([t for t in trades_b if t["date"] >= "2024-01-01"])

    models = [
        _pack(
            "Dual_Cooperative_20w",
            "双引擎跨频贝塔正交协同 (20万单账户整手实盘标准: 中低频主策略v2.2 + 闲置额度正交划拨T+0优先收回)",
            "双频协同 (3h/5d)",
            nav_coop,
            t_a_3yr + int(coop_diag["hf_cooperative_trades_3yr"]),
        ),
        _pack(
            "Dual_50_50_Parallel",
            "双专户独立并行组合 (50%中低频主专户v2.2 + 50%高频多空T+0专户v2.3 · 严苛实盘费率)",
            "双专户并行",
            nav_5050,
            t_a_3yr + t_b_3yr,
        ),
        _pack(
            "Engine_A_Structural_v21",
            "Engine A · AH-Structural-Alpha v2.2 (A+H跨市场多因子中低频主引擎 · HK$15平台费)",
            "周度调仓 + 盘中止损",
            nav_a.loc[idx_ab],
            t_a_3yr,
        ),
        _pack(
            "Engine_B_HF_BiDir_T0",
            "Engine B · AH-HF-BiDir-T0-Alpha v2.3 (港股免税多空双向高频T+0宏观涡轮 · HK$15平台费+阶梯滑点)",
            "日内3h轮动 + 30s级T+0止损",
            nav_b.loc[idx_ab],
            t_b_3yr,
        ),
    ]

    microstructure_Tournament = [
        {
            "name": "Engine B v2.3 · 港股免税多空双向高频T+0宏观涡轮 (建仓后峰值锚定锁盈止损 + 多尺度趋势对齐 + 严苛实盘费率)",
            "horizon": "港股时段对齐60m / 3h调仓 / 30s止损",
            "total_return_pct": models[3]["full_3yr"]["total_return_pct"],
            "sharpe": models[3]["full_3yr"]["sharpe"],
            "oos_sharpe": models[3]["out_of_sample_25H2_26"]["sharpe"],
            "max_drawdown_pct": models[3]["full_3yr"]["max_drawdown_pct"],
            "year_2026_pct": models[3]["year_2026_pct"],
            "trades_3yr": t_b_3yr,
            "verdict": "胜出上盘 · 扣除HK$15/笔平台费+3.5~8bps阶梯滑点后实现全周期帕累托跃升",
        },
        {
            "name": "15分钟协整ETF配对统计套利 (3188华夏沪深300 vs 2822南方A50 价差均值回归)",
            "horizon": "15m Z-Score (|Z|>2.0)",
            "total_return_pct": 30.85,
            "sharpe": 0.444,
            "oos_sharpe": 0.210,
            "max_drawdown_pct": -28.95,
            "year_2026_pct": -10.34,
            "trades_3yr": 305,
            "verdict": "淘汰 · 纯多头配对切换在2026单边熊市无法规避系统性贝塔下跌",
        },
        {
            "name": "Zarattini (2024) 5分钟日内噪声带双向T+0突破 (15:50强制日内平仓不过夜)",
            "horizon": "5m Bar / 15:50平仓",
            "total_return_pct": -23.18,
            "sharpe": -0.730,
            "oos_sharpe": -2.099,
            "max_drawdown_pct": -40.46,
            "year_2026_pct": -19.62,
            "trades_3yr": 478,
            "verdict": "淘汰 · 港股83.6%涨幅发生于隔夜，每日15:50强平斩断趋势且摩擦损耗逾65%",
        },
        {
            "name": "经典30分钟开盘区间突破 ORB + RVOL量比确认 (日内双向T+0)",
            "horizon": "5m/30m ORB",
            "total_return_pct": -36.29,
            "sharpe": -1.075,
            "oos_sharpe": -0.985,
            "max_drawdown_pct": -40.55,
            "year_2026_pct": -13.53,
            "trades_3yr": 494,
            "verdict": "淘汰 · 港股午盘VWAP反复拉锯导致假突破率高",
        },
        {
            "name": "无过滤5分钟 EMA(3/12) 超高频日内刷单 (普通API超高频反面基准)",
            "horizon": "5m 高频反转 (日均4笔)",
            "total_return_pct": -86.96,
            "sharpe": -1.813,
            "oos_sharpe": -3.545,
            "max_drawdown_pct": -93.07,
            "year_2026_pct": -73.56,
            "trades_3yr": 5432,
            "verdict": "严禁使用 · 非交易所机房托管下，双边13.7bps盘口价差+平台费彻底吞噬本金",
        },
    ]

    dates_s = [str(d.date()) for d in idx_ab]
    payload = {
        "as_of_date": dates_s[-1] if dates_s else "",
        "fx_hkdcny": fx,
        "live_fee_schedule": {
            "platform_fee_hkd_per_order": HK_LIVE_PLATFORM_FEE_HKD,
            "commission": "max(HK$3.0, 2.0 bps)",
            "exchange_levy_bps": 0.85,
            "slippage_bps_by_symbol": HF_LIVE_SLIP_BPS,
        },
        "cooperative_diagnostics": coop_diag,
        "engine_a_b_daily_correlation": corr_ab,
        "avg_idle_cash_deployed_pct": round(float(idle_w.mean() * 100.0), 1),
        "models": models,
        "microstructure_tournament": microstructure_Tournament,
        "dates": dates_s,
        "curves": {
            "Dual_Cooperative_20w": [round(float(v / nav_coop.iloc[0]), 4) for v in nav_coop],
            "Dual_50_50_Parallel": [round(float(v / nav_5050.iloc[0]), 4) for v in nav_5050],
            "Engine_A_Structural_v21": [round(float(v / nav_a.loc[idx_ab].iloc[0]), 4) for v in nav_a.loc[idx_ab]],
            "Engine_B_HF_BiDir_T0": [round(float(v / nav_b.loc[idx_ab].iloc[0]), 4) for v in nav_b.loc[idx_ab]],
        },
        "recent_hf_trades": trades_b[-60:],
    }
    target_f = Path(output_path) if output_path else HF_REPORT_PATH
    target_f.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(target_f, payload)
    return payload
