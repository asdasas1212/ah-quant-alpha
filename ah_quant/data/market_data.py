"""
Dual-Source Market Data Engine for A-Shares (SH/SZ) and Hong Kong (HKEx).

Primary: Tencent Finance high-speed endpoints (`ifzq.gtimg.cn` / `qt.gtimg.cn`)
Fallback: AKShare Eastmoney (`stock_zh_a_hist_em` / `fund_etf_hist_em` / `stock_hk_hist_em`)
"""
from __future__ import annotations

import datetime as dt
import threading
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import pandas as pd
import requests

from ah_quant.universe import ASSET_BY_SYMBOL, AssetSpec, UNIVERSE

DEFAULT_CACHE_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "cache"
HK_TZ = dt.timezone(dt.timedelta(hours=8))

# Real-time HKEx quote overlay via LongPort OpenAPI (Tencent `qt.gtimg.cn` HK feed is ~15 minutes delayed!)
_LP_QUOTE_LOCK = threading.Lock()
_LP_QUOTE_CTX = None
_LP_QUOTE_TOKEN = ""
_LP_QUOTE_DISABLED_UNTIL = 0.0
_LP_LAST_CACHE: Dict[str, Tuple[float, "LiveQuote"]] = {}
_LP_DEPTH_CACHE: Dict[str, Tuple[float, float, float]] = {}


def _get_longport_quote_ctx():
    """Lazily create (and share per-process) a LongPort `QuoteContext`; returns `None` if unconfigured/offline."""
    global _LP_QUOTE_CTX, _LP_QUOTE_TOKEN, _LP_QUOTE_DISABLED_UNTIL
    if time.time() < _LP_QUOTE_DISABLED_UNTIL:
        return None
    try:
        from ah_quant.broker.longport_adapter import LongPortPaperBroker
        from longport.openapi import QuoteContext

        lp = LongPortPaperBroker()
        if not lp.is_configured():
            return None
        _ak, _sk, tk = lp._load_env()
        with _LP_QUOTE_LOCK:
            if _LP_QUOTE_CTX is None or _LP_QUOTE_TOKEN != tk:
                _LP_QUOTE_CTX = QuoteContext(lp._make_config())
                _LP_QUOTE_TOKEN = tk
            return _LP_QUOTE_CTX
    except Exception:
        _LP_QUOTE_DISABLED_UNTIL = time.time() + 60.0
        return None


def fetch_longport_realtime_hk_quotes(
    lp_symbols: List[str],
    with_depth: bool = True,
    ttl_seconds: float = 3.0,
) -> Dict[str, "LiveQuote"]:
    """
    Fetch genuinely real-time HKEx quotes (`last_done` + exchange timestamp) from LongPort OpenAPI,
    optionally with real L1 order book `bid1/ask1` via `depth()`. Uses a short per-symbol TTL cache and
    paced `depth()` calls (<= ~8 req/s) to stay well inside LongPort's 10 req/s quote rate limit.
    Returns `{}` on any failure so callers can fall back to the delayed Tencent feed.
    """
    syms = sorted({f"{int(s.split('.')[0])}.HK" for s in lp_symbols if s.endswith(".HK") and s.split(".")[0].isdigit()})
    if not syms:
        return {}
    now_m = time.monotonic()
    out: Dict[str, LiveQuote] = {}
    need = [s for s in syms if s not in _LP_LAST_CACHE or (now_m - _LP_LAST_CACHE[s][0]) >= ttl_seconds]
    for s in syms:
        if s not in need:
            out[s] = _LP_LAST_CACHE[s][1]
    if need:
        ctx = _get_longport_quote_ctx()
        if ctx is None:
            return out
        try:
            rows = ctx.quote(need)
        except Exception:
            return out
        for r in rows:
            try:
                sym = str(r.symbol)
                px = float(r.last_done or 0.0)
                if px <= 0:
                    continue
                prev_c = float(r.prev_close or 0.0) or px
                ts_obj = getattr(r, "timestamp", None)
                if isinstance(ts_obj, dt.datetime):
                    ts_s = (
                        ts_obj.astimezone(HK_TZ).strftime("%Y-%m-%d %H:%M:%S")
                        if ts_obj.tzinfo is not None
                        else ts_obj.strftime("%Y-%m-%d %H:%M:%S")
                    )
                else:
                    ts_s = str(ts_obj or "")
                q = LiveQuote(
                    symbol=sym,
                    name=sym,
                    market="HK",
                    currency="HKD",
                    price=px,
                    prev_close=prev_c,
                    open=float(r.open or 0.0) or px,
                    high=float(r.high or 0.0) or px,
                    low=float(r.low or 0.0) or px,
                    volume=float(r.volume or 0.0),
                    bid1=px,
                    ask1=px,
                    change_pct=round((px / prev_c - 1.0) * 100.0, 2) if prev_c > 0 else 0.0,
                    timestamp=ts_s,
                )
                _LP_LAST_CACHE[sym] = (time.monotonic(), q)
                out[sym] = q
            except Exception:
                continue

    if with_depth and out:
        ctx = _get_longport_quote_ctx()
        for sym, q in list(out.items()):
            hit = _LP_DEPTH_CACHE.get(sym)
            if hit is not None and (time.monotonic() - hit[0]) < ttl_seconds:
                b1, a1 = hit[1], hit[2]
            elif ctx is not None:
                try:
                    dp = ctx.depth(sym)
                    b1 = float(dp.bids[0].price) if dp.bids and dp.bids[0].price else 0.0
                    a1 = float(dp.asks[0].price) if dp.asks and dp.asks[0].price else 0.0
                    _LP_DEPTH_CACHE[sym] = (time.monotonic(), b1, a1)
                    time.sleep(0.12)
                except Exception:
                    b1, a1 = 0.0, 0.0
            else:
                b1, a1 = 0.0, 0.0
            if b1 > 0 and a1 > 0:
                out[sym] = LiveQuote(**{**q.to_dict(), "bid1": min(b1, a1), "ask1": max(b1, a1)})
            elif b1 > 0 or a1 > 0:
                out[sym] = LiveQuote(**{**q.to_dict(), "bid1": b1, "ask1": a1})
    return out


def parse_quote_timestamp(ts_str: str, tz: dt.timezone = HK_TZ) -> Optional[dt.datetime]:
    """
    Parse Tencent CN (`20261228101503`), Tencent HK (`2026/12/28 10:15:03`), ISO-8601,
    or date-only (`2026-12-25`) quote timestamps into timezone-aware `datetime`.
    """
    raw = str(ts_str or "").strip()
    if not raw:
        return None
    if len(raw) == 14 and raw.isdigit():
        try:
            return dt.datetime.strptime(raw, "%Y%m%d%H%M%S").replace(tzinfo=tz)
        except ValueError:
            return None
    norm = raw.replace("/", "-")
    if len(norm) == 10 and norm[4:5] == "-" and norm[7:8] == "-":
        try:
            d_obj = dt.date.fromisoformat(norm)
            return dt.datetime.combine(d_obj, dt.time(16, 0, 0), tzinfo=tz)
        except ValueError:
            return None
    try:
        iso_s = norm.replace(" ", "T").replace("Z", "+00:00")
        parsed = dt.datetime.fromisoformat(iso_s)
        if parsed.tzinfo is None:
            return parsed.replace(tzinfo=tz)
        return parsed.astimezone(tz)
    except ValueError:
        return None

# Official SSE/SZSE (CN) & HKEx (HK) Public Market Holidays (2026-2027)
CN_HOLIDAYS: Set[str] = {
    # 2026 CN Holidays
    "2026-01-01", "2026-01-02",
    "2026-02-16", "2026-02-17", "2026-02-18", "2026-02-19", "2026-02-20", "2026-02-23",
    "2026-04-06",
    "2026-05-01", "2026-05-04", "2026-05-05",
    "2026-06-19",
    "2026-09-25",
    "2026-10-01", "2026-10-02", "2026-10-05", "2026-10-06", "2026-10-07",
    # 2027 CN Holidays (New Year, Spring Festival, Qingming, Labour Day, Dragon Boat, Mid-Autumn, National Day)
    "2027-01-01",
    "2027-02-05", "2027-02-08", "2027-02-09", "2027-02-10", "2027-02-11", "2027-02-12",
    "2027-04-05",
    "2027-05-03", "2027-05-04", "2027-05-05",
    "2027-06-09",
    "2027-09-15",
    "2027-10-01", "2027-10-04", "2027-10-05", "2027-10-06", "2027-10-07",
}

HK_HOLIDAYS: Set[str] = {
    # 2026 HKEx Holidays
    "2026-01-01",
    "2026-02-17", "2026-02-18", "2026-02-19",
    "2026-04-03", "2026-04-06", "2026-04-07",
    "2026-05-01", "2026-05-25",
    "2026-06-19",
    "2026-07-01",
    "2026-09-26",
    "2026-10-01", "2026-10-19",
    "2026-12-25",
    # 2027 HKEx Holidays (New Year, Lunar New Year, Good Friday/Easter, Ching Ming, Labour Day, Buddha, Tuen Ng, HKSAR, Mid-Autumn, National Day, Chung Yeung, Christmas)
    "2027-01-01",
    "2027-02-08", "2027-02-09",
    "2027-03-26", "2027-03-29",
    "2027-04-05",
    "2027-05-03", "2027-05-13",
    "2027-06-09",
    "2027-07-01",
    "2027-09-16",
    "2027-10-01", "2027-10-08",
    "2027-12-27",
}


@dataclass
class LiveQuote:
    symbol: str
    name: str
    market: str
    currency: str
    price: float
    prev_close: float
    open: float
    high: float
    low: float
    volume: float
    bid1: float
    ask1: float
    change_pct: float
    timestamp: str

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def spread_pct(self) -> float:
        """Relative Level-1 bid-ask spread `(ask1 - bid1) / mid`, or 0.0 when book is unquoted/locked."""
        if self.bid1 > 0 and self.ask1 > self.bid1:
            mid = 0.5 * (self.bid1 + self.ask1)
            return (self.ask1 - self.bid1) / mid if mid > 0 else 0.0
        return 0.0

    def age_seconds(self, now: Optional[dt.datetime] = None) -> Optional[float]:
        """Compute quote staleness in seconds relative to `now` (in UTC+8 exchange timezone)."""
        parsed = parse_quote_timestamp(self.timestamp)
        if parsed is None:
            return None
        ref_now = now or dt.datetime.now(HK_TZ)
        if ref_now.tzinfo is None:
            ref_now = ref_now.replace(tzinfo=HK_TZ)
        else:
            ref_now = ref_now.astimezone(HK_TZ)
        return (ref_now - parsed).total_seconds()


class MarketDataProvider:
    def __init__(self, cache_dir: Optional[Path] = None):
        self.cache_dir = Path(cache_dir) if cache_dir else DEFAULT_CACHE_DIR
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._session = requests.Session()
        # Direct domestic connection avoids proxy latency on CN/HK quote feeds
        self._session.trust_env = False

    def fetch_fx_hkdcny(self) -> float:
        """Fetch live HKD/CNY mid exchange rate; fallback to 0.88 if offline."""
        try:
            resp = self._session.get("https://qt.gtimg.cn/q=whHKDCNY", timeout=4)
            resp.encoding = "gbk"
            parts = resp.text.strip().split("~")
            if len(parts) > 3:
                rate = float(parts[3])
                if 0.70 <= rate <= 1.15:
                    return rate
        except Exception:
            pass
        return 0.8800

    def fetch_live_quotes(self, symbols: Optional[List[str]] = None) -> Dict[str, LiveQuote]:
        """Batch-fetch real-time Level-1 quotes across CN and HK markets in a single HTTP request."""
        specs = [ASSET_BY_SYMBOL[s] for s in symbols] if symbols else UNIVERSE
        codes_str = ",".join(s.code for s in specs)
        quotes: Dict[str, LiveQuote] = {}
        try:
            resp = self._session.get(f"https://qt.gtimg.cn/q={codes_str}", timeout=6)
            resp.encoding = "gbk"
            code_to_spec = {s.code: s for s in specs}
            for line in resp.text.strip().splitlines():
                if "=" not in line:
                    continue
                lhs, rhs = line.split("=", 1)
                raw_code = lhs.strip().replace("v_", "")
                spec = code_to_spec.get(raw_code)
                if not spec:
                    continue
                parts = rhs.strip().strip('";').split("~")
                if len(parts) < 35:
                    continue
                price = _safe_float(parts[3])
                prev_close = _safe_float(parts[4]) or price
                open_p = _safe_float(parts[5]) or price
                vol = _safe_float(parts[6])
                raw_bid = _safe_float(parts[9])
                raw_ask = _safe_float(parts[19])
                if raw_bid > 0 and raw_ask > 0:
                    bid1 = min(raw_bid, raw_ask)
                    ask1 = max(raw_bid, raw_ask)
                elif raw_bid == 0.0 and raw_ask == 0.0:
                    # Off-hours / pre-open quote snapshot where both sides are 0
                    bid1, ask1 = price, price
                else:
                    # Limit-up (ask1==0) or Limit-down (bid1==0): preserve 0.0 on the locked side
                    bid1, ask1 = raw_bid, raw_ask
                high_p = _safe_float(parts[33]) or price
                low_p = _safe_float(parts[34]) or price
                ts = parts[30].strip()
                chg_pct = ((price / prev_close - 1.0) * 100.0) if prev_close > 0 else 0.0
                quotes[spec.symbol] = LiveQuote(
                    symbol=spec.symbol,
                    name=spec.name,
                    market=spec.market,
                    currency=spec.currency,
                    price=price,
                    prev_close=prev_close,
                    open=open_p,
                    high=high_p,
                    low=low_p,
                    volume=vol,
                    bid1=bid1,
                    ask1=ask1,
                    change_pct=round(chg_pct, 2),
                    timestamp=ts,
                )
        except Exception:
            # Fallback to last cached daily bar if network temporarily unavailable
            for spec in specs:
                df = self.load_daily_history(spec, refresh=False)
                if not df.empty:
                    last = df.iloc[-1]
                    prev_c = float(df.iloc[-2]["close"]) if len(df) > 1 else float(last["close"])
                    p = float(last["close"])
                    quotes[spec.symbol] = LiveQuote(
                        symbol=spec.symbol,
                        name=spec.name,
                        market=spec.market,
                        currency=spec.currency,
                        price=p,
                        prev_close=prev_c,
                        open=float(last["open"]),
                        high=float(last["high"]),
                        low=float(last["low"]),
                        volume=float(last["volume"]),
                        bid1=p,
                        ask1=p,
                        change_pct=round((p / prev_c - 1.0) * 100.0, 2) if prev_c > 0 else 0.0,
                        timestamp=str(df.index[-1].date()),
                    )
        # Overlay genuinely real-time LongPort HKEx last prices onto delayed (~15 min) Tencent HK quotes
        hk_specs = [s for s in specs if s.market == "HK" and s.symbol in quotes]
        if hk_specs:
            lp_map = {f"{int(s.symbol.split('.')[0])}.HK": s for s in hk_specs}
            rt = fetch_longport_realtime_hk_quotes(list(lp_map.keys()), with_depth=False)
            for lp_sym, rq in rt.items():
                spec = lp_map.get(lp_sym)
                if spec is None:
                    continue
                old = quotes[spec.symbol]
                quotes[spec.symbol] = LiveQuote(
                    symbol=spec.symbol,
                    name=old.name,
                    market=old.market,
                    currency=old.currency,
                    price=rq.price,
                    prev_close=rq.prev_close,
                    open=rq.open,
                    high=rq.high,
                    low=rq.low,
                    volume=rq.volume,
                    bid1=rq.price,
                    ask1=rq.price,
                    change_pct=rq.change_pct,
                    timestamp=rq.timestamp,
                )
        return quotes

    def fetch_hk_l1_quotes(self, lp_symbols: List[str]) -> Dict[str, LiveQuote]:
        """Batch-fetch real-time HKEx Level-1 quotes (bid1/ask1/last/prev_close) for LongPort HK tickers."""
        if not lp_symbols:
            return {}
        clean_syms = sorted({f"{int(s.split('.')[0])}.HK" for s in lp_symbols if s.endswith(".HK")})
        t_codes = [f"hk{s.split('.')[0].zfill(5)}" for s in clean_syms]
        out: Dict[str, LiveQuote] = {}
        try:
            resp = self._session.get(f"https://qt.gtimg.cn/q={','.join(t_codes)}", timeout=5)
            resp.encoding = "gbk"
            for line in resp.text.strip().splitlines():
                if "=" not in line:
                    continue
                _lhs, rhs = line.split("=", 1)
                parts = rhs.strip().strip('";').split("~")
                if len(parts) < 35 or not parts[2]:
                    continue
                lp_sym = f"{int(parts[2])}.HK"
                price = _safe_float(parts[3])
                if price <= 0:
                    continue
                prev_c = _safe_float(parts[4]) or price
                open_p = _safe_float(parts[5]) or price
                vol = _safe_float(parts[6])
                raw_bid = _safe_float(parts[9])
                raw_ask = _safe_float(parts[19])
                if raw_bid > 0 and raw_ask > 0:
                    bid1 = min(raw_bid, raw_ask)
                    ask1 = max(raw_bid, raw_ask)
                elif raw_bid == 0.0 and raw_ask == 0.0:
                    # Off-hours / pre-open quote snapshot where both sides are 0
                    bid1, ask1 = price, price
                else:
                    # Limit-up (ask1==0) or Limit-down (bid1==0): preserve 0.0 on the locked side
                    bid1, ask1 = raw_bid, raw_ask
                high_p = _safe_float(parts[33]) or price
                low_p = _safe_float(parts[34]) or price
                ts = parts[30].strip()
                chg_pct = ((price / prev_c - 1.0) * 100.0) if prev_c > 0 else 0.0
                out[lp_sym] = LiveQuote(
                    symbol=lp_sym,
                    name=parts[1].strip() or lp_sym,
                    market="HK",
                    currency="HKD",
                    price=price,
                    prev_close=prev_c,
                    open=open_p,
                    high=high_p,
                    low=low_p,
                    volume=vol,
                    bid1=bid1,
                    ask1=ask1,
                    change_pct=round(chg_pct, 2),
                    timestamp=ts,
                )
        except Exception:
            pass
        # Overlay real-time LongPort last price + real L1 order book (Tencent HK feed is ~15 min delayed)
        rt = fetch_longport_realtime_hk_quotes(clean_syms, with_depth=True)
        for lp_sym, rq in rt.items():
            old = out.get(lp_sym)
            out[lp_sym] = LiveQuote(**{**rq.to_dict(), "name": old.name if old else lp_sym})
        return out

    def load_daily_history(
        self,
        spec: AssetSpec,
        start_date: str = "2023-01-01",
        end_date: Optional[str] = None,
        refresh: bool = False,
        cache_ttl_seconds: int = 1800,
    ) -> pd.DataFrame:
        """Load forward-adjusted (qfq) daily OHLCV history with staleness-aware local CSV cache."""
        csv_path = self.cache_dir / f"{spec.symbol.replace('.', '_')}_daily.csv"
        today_str = end_date or dt.date.today().isoformat()

        if csv_path.exists() and not refresh:
            df = pd.read_csv(csv_path, parse_dates=["date"]).set_index("date").sort_index()
            if len(df) > 500:
                last_cached_dt = str(df.index[-1].date())
                expected_latest_dt = min(today_str, self.latest_completed_trading_date(spec.market))
                cache_age_sec = max(0.0, time.time() - csv_path.stat().st_mtime)
                if last_cached_dt >= expected_latest_dt or cache_age_sec < cache_ttl_seconds:
                    return df.loc[start_date:today_str]

        rows: Dict[str, Tuple[float, float, float, float, float]] = {}
        try:
            chunks = [("2023-01-01", "2024-12-31"), ("2025-01-01", "2026-12-31"), ("2027-01-01", "2028-12-31")]
            for c_start, c_end in chunks:
                if c_start > today_str:
                    continue
                url = (
                    f"https://web.ifzq.gtimg.cn/appstock/app/fqkline/get"
                    f"?param={spec.code},day,{c_start},{min(c_end, today_str)},640,qfq"
                )
                resp = self._session.get(url, timeout=10).json()
                d = resp.get("data", {}).get(spec.code, {})
                bars = d.get("qfqday") or d.get("day") or []
                for b in bars:
                    if len(b) >= 6:
                        rows[b[0]] = (float(b[1]), float(b[2]), float(b[3]), float(b[4]), float(b[5]))

            # Supplement latest trading day if ETF qfqday lags by 1 session (verify split/dividend factor continuity first)
            recent_start = (dt.date.today() - dt.timedelta(days=15)).isoformat()
            url_recent = (
                f"https://web.ifzq.gtimg.cn/appstock/app/fqkline/get"
                f"?param={spec.code},day,{recent_start},{today_str},20,"
            )
            resp_recent = self._session.get(url_recent, timeout=8).json()
            d_rec = resp_recent.get("data", {}).get(spec.code, {})
            raw_days = [b for b in (d_rec.get("day") or []) if len(b) >= 6]
            adj_ratio = 1.0
            for b in reversed(raw_days):
                if b[0] in rows and float(b[2]) > 0:
                    adj_ratio = rows[b[0]][1] / float(b[2])
                    break
            if 0.998 <= adj_ratio <= 1.002:
                for b in raw_days:
                    if b[0] not in rows:
                        rows[b[0]] = (float(b[1]), float(b[2]), float(b[3]), float(b[4]), float(b[5]))
        except Exception:
            rows = self._fallback_akshare(spec, start_date, today_str)

        if not rows and csv_path.exists():
            df = pd.read_csv(csv_path, parse_dates=["date"]).set_index("date").sort_index()
            return df.loc[start_date:today_str]

        records = [
            {"date": pd.Timestamp(d_str), "open": v[0], "close": v[1], "high": v[2], "low": v[3], "volume": v[4]}
            for d_str, v in sorted(rows.items())
        ]
        df = pd.DataFrame(records).set_index("date").sort_index()
        df = df[df["close"] > 0]
        df.to_csv(csv_path)
        return df.loc[start_date:today_str]

    def _fallback_akshare(self, spec: AssetSpec, start_date: str, end_date: str) -> Dict[str, Tuple[float, float, float, float, float]]:
        import akshare as ak
        s_clean = start_date.replace("-", "")
        e_clean = end_date.replace("-", "")
        raw_num = spec.symbol.split(".")[0]
        out: Dict[str, Tuple[float, float, float, float, float]] = {}
        try:
            if spec.market == "CN" and spec.asset_type == "ETF":
                df = ak.fund_etf_hist_em(symbol=raw_num, period="daily", start_date=s_clean, end_date=e_clean, adjust="qfq")
            elif spec.market == "CN":
                df = ak.stock_zh_a_hist_em(symbol=raw_num, period="daily", start_date=s_clean, end_date=e_clean, adjust="qfq")
            else:
                df = ak.stock_hk_hist_em(symbol=raw_num, period="daily", start_date=s_clean, end_date=e_clean, adjust="qfq")
            for _, r in df.iterrows():
                out[str(r["日期"])[:10]] = (
                    float(r["开盘"]),
                    float(r["收盘"]),
                    float(r["最高"]),
                    float(r["最低"]),
                    float(r["成交量"]),
                )
        except Exception:
            pass
        return out

    def load_universe_panels(
        self, start_date: str = "2023-01-01", end_date: Optional[str] = None, refresh: bool = False
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Return aligned (open_df, high_df, low_df, close_df, vol_df, traded_df) panels across all 22 A+H assets."""
        data_map = {spec.symbol: self.load_daily_history(spec, start_date, end_date, refresh=refresh) for spec in UNIVERSE}
        all_dates = sorted(set().union(*(df.index for df in data_map.values())))
        idx = pd.DatetimeIndex(all_dates)
        symbols = [s.symbol for s in UNIVERSE]

        close_df = pd.DataFrame(index=idx, columns=symbols, dtype=float)
        open_df = pd.DataFrame(index=idx, columns=symbols, dtype=float)
        high_df = pd.DataFrame(index=idx, columns=symbols, dtype=float)
        low_df = pd.DataFrame(index=idx, columns=symbols, dtype=float)
        vol_df = pd.DataFrame(index=idx, columns=symbols, dtype=float)
        traded_df = pd.DataFrame(False, index=idx, columns=symbols)

        for sym, df in data_map.items():
            traded_df.loc[df.index, sym] = True
            close_df.loc[df.index, sym] = df["close"]
            open_df.loc[df.index, sym] = df["open"]
            high_df.loc[df.index, sym] = df["high"]
            low_df.loc[df.index, sym] = df["low"]
            vol_df.loc[df.index, sym] = df["volume"]

        close_df = close_df.ffill().bfill()
        open_df = open_df.fillna(close_df)
        high_df = high_df.fillna(close_df)
        low_df = low_df.fillna(close_df)
        vol_df = vol_df.fillna(0.0)
        return open_df, high_df, low_df, close_df, vol_df, traded_df

    def load_proxy_daily_history(
        self,
        tencent_code: str,
        lp_symbol: str,
        start_date: str = "2025-01-01",
        refresh: bool = False,
    ) -> pd.DataFrame:
        """Load daily qfq OHLCV history for an HKEx execution proxy ticker (e.g. `3110.HK` / `hk03110`)."""
        csv_path = self.cache_dir / f"proxy_{lp_symbol.replace('.', '_')}_daily.csv"
        today_str = dt.date.today().isoformat()
        if csv_path.exists() and not refresh:
            df = pd.read_csv(csv_path, parse_dates=["date"]).set_index("date").sort_index()
            if len(df) > 0:
                last_dt = str(df.index[-1].date())
                expected_dt = self.latest_completed_trading_date("HK")
                cache_fresh = (time.time() - csv_path.stat().st_mtime) < 1800
                if (len(df) >= 55 and last_dt >= expected_dt) or cache_fresh:
                    return df.loc[start_date:today_str]

        rows: Dict[str, Tuple[float, float, float, float, float]] = {}
        try:
            url = (
                f"https://web.ifzq.gtimg.cn/appstock/app/fqkline/get"
                f"?param={tencent_code},day,{start_date},{today_str},640,qfq"
            )
            resp = self._session.get(url, timeout=8).json()
            d = resp.get("data", {}).get(tencent_code, {})
            bars = d.get("qfqday") or d.get("day") or []
            for b in bars:
                if len(b) >= 6:
                    rows[b[0]] = (float(b[1]), float(b[2]), float(b[3]), float(b[4]), float(b[5]))
        except Exception:
            pass

        if not rows:
            if csv_path.exists():
                df = pd.read_csv(csv_path, parse_dates=["date"]).set_index("date").sort_index()
                return df.loc[start_date:today_str]
            return pd.DataFrame(columns=["open", "close", "high", "low", "volume"])

        records = [
            {"date": pd.Timestamp(d_s), "open": v[0], "close": v[1], "high": v[2], "low": v[3], "volume": v[4]}
            for d_s, v in sorted(rows.items())
        ]
        df = pd.DataFrame(records).set_index("date").sort_index()
        df = df[df["close"] > 0]
        # Auto-heal any unadjusted integer stock-split discontinuities in HK ETF/stock feeds (e.g. 1-for-5 or 1-for-3 split)
        if len(df) > 2:
            closes = df["close"].values
            for k in range(len(df) - 1, 0, -1):
                ratio = closes[k - 1] / max(closes[k], 1e-9)
                nearest_int = round(ratio)
                if nearest_int in (2, 3, 4, 5, 10) and abs(ratio - nearest_int) / nearest_int < 0.08:
                    df.iloc[:k, df.columns.get_indexer(["open", "close", "high", "low"])] /= float(nearest_int)
                    df.iloc[:k, df.columns.get_loc("volume")] *= float(nearest_int)
                    closes = df["close"].values
        df.to_csv(csv_path)
        return df.loc[start_date:today_str]

    @staticmethod
    def is_trading_day(market: str, d: dt.date) -> bool:
        """Check whether date `d` is a scheduled exchange trading session (excluding weekends & holidays)."""
        if d.weekday() >= 5:
            return False
        d_str = d.isoformat()
        holidays = CN_HOLIDAYS if market.upper() == "CN" else HK_HOLIDAYS
        return d_str not in holidays

    @classmethod
    def latest_completed_trading_date(cls, market: str, now: Optional[dt.datetime] = None) -> str:
        """Return ISO date of the most recent completed daily close for `market`."""
        now_dt = now or dt.datetime.now()
        hm = now_dt.hour * 100 + now_dt.minute
        close_hm = 1510 if market.upper() == "CN" else 1615
        cur = now_dt.date() if hm >= close_hm else (now_dt.date() - dt.timedelta(days=1))
        for _ in range(20):
            if cls.is_trading_day(market, cur):
                return cur.isoformat()
            cur -= dt.timedelta(days=1)
        return cur.isoformat()

    @classmethod
    def next_trading_day_str(cls, d: dt.date, market: str = "HK") -> str:
        """Return ISO date of the next valid exchange trading day strictly after `d`."""
        nxt = d + dt.timedelta(days=1)
        for _ in range(25):
            if cls.is_trading_day(market, nxt):
                return nxt.isoformat()
            nxt += dt.timedelta(days=1)
        return nxt.isoformat()

    @classmethod
    def next_market_open_iso(cls, market: str = "HK", now: Optional[dt.datetime] = None) -> str:
        """Return ISO timestamp (`YYYY-MM-DDTHH:MM:SS`) of the next continuous trading session start."""
        now_dt = now or dt.datetime.now()
        hm = now_dt.hour * 100 + now_dt.minute
        d = now_dt.date()
        if cls.is_trading_day(market, d):
            if hm < 930:
                return dt.datetime.combine(d, dt.time(9, 30)).isoformat(timespec="seconds")
            lunch_start = 1130 if market.upper() == "CN" else 1200
            if lunch_start < hm < 1300:
                return dt.datetime.combine(d, dt.time(13, 0)).isoformat(timespec="seconds")
        nxt_d = dt.date.fromisoformat(cls.next_trading_day_str(d, market))
        return dt.datetime.combine(nxt_d, dt.time(9, 30)).isoformat(timespec="seconds")

    @classmethod
    def upcoming_session_date_str(cls, now: Optional[dt.datetime] = None, market: str = "HK") -> str:
        """Return target session date for pre-open order queueing (includes today if before 09:30 on a trading day)."""
        now_dt = now or dt.datetime.now()
        hm = now_dt.hour * 100 + now_dt.minute
        if cls.is_trading_day(market, now_dt.date()) and hm < 930:
            return now_dt.date().isoformat()
        return cls.next_trading_day_str(now_dt.date(), market)

    @classmethod
    def is_intraday_break(cls, now: Optional[dt.datetime] = None) -> bool:
        """Return True during midday lunch break (`11:30-13:00` CN or `12:00-13:00` HK) on active trading days."""
        now_dt = now or dt.datetime.now()
        t = now_dt.time()
        cn_mid = cls.is_trading_day("CN", now_dt.date()) and (dt.time(9, 30) <= t < dt.time(15, 0)) and not cls.is_market_open("CN", now_dt)
        hk_mid = cls.is_trading_day("HK", now_dt.date()) and (dt.time(9, 30) <= t < dt.time(16, 0)) and not cls.is_market_open("HK", now_dt)
        return bool(cn_mid or hk_mid)

    @classmethod
    def get_hkex_session_phase(cls, now: Optional[dt.datetime] = None) -> str:
        """
        Return exact HKEx microstructure session phase on trading days:
        - `CLOSED`: weekend or HKEx public holiday
        - `PRE_POS`: `00:00:00 - 09:00:00`
        - `POS_INPUT`: `09:00:00 - 09:15:00` (Pre-Opening Session order input; ALO/AO only)
        - `POS_NO_CANCEL`: `09:15:00 - 09:20:00` (Pre-Opening no-cancel / no-amend period)
        - `POS_MATCHING_FREEZE`: `09:20:00 - 09:30:00` (POS random matching & blocking freeze)
        - `OPENING_BUFFER`: `09:30:00 - 09:30:15` (First 15s continuous open liquidity vacuum guard)
        - `CONTINUOUS_AM`: `09:30:15 - 12:00:00`
        - `LUNCH_BREAK`: `12:00:00 - 13:00:00`
        - `CONTINUOUS_PM`: `13:00:00 - 16:00:00`
        - `CAS_REF_FIXING`: `16:00:00 - 16:01:00` (Closing Auction reference price fixing pause)
        - `CAS_INPUT`: `16:01:00 - 16:06:00` (Closing Auction ALO/AO input within +-5% collar)
        - `CAS_NO_CANCEL`: `16:06:00 - 16:10:00` (Closing Auction no-cancel & random close)
        - `POST_CLOSE`: `>= 16:10:00`
        """
        now_dt = now or dt.datetime.now()
        if not cls.is_trading_day("HK", now_dt.date()):
            return "CLOSED"
        t = now_dt.time()
        if t < dt.time(9, 0, 0):
            return "PRE_POS"
        if t < dt.time(9, 15, 0):
            return "POS_INPUT"
        if t < dt.time(9, 20, 0):
            return "POS_NO_CANCEL"
        if t < dt.time(9, 30, 0):
            return "POS_MATCHING_FREEZE"
        if t < dt.time(9, 30, 15):
            return "OPENING_BUFFER"
        if t < dt.time(12, 0, 0):
            return "CONTINUOUS_AM"
        if t < dt.time(13, 0, 0):
            return "LUNCH_BREAK"
        if t < dt.time(16, 0, 0):
            return "CONTINUOUS_PM"
        if t < dt.time(16, 1, 0):
            return "CAS_REF_FIXING"
        if t < dt.time(16, 6, 0):
            return "CAS_INPUT"
        if t < dt.time(16, 10, 0):
            return "CAS_NO_CANCEL"
        return "POST_CLOSE"

    @classmethod
    def is_hkex_pos_session(cls, now: Optional[dt.datetime] = None) -> bool:
        """Return True during HKEx Pre-Opening Auction Session (`09:00:00 - 09:20:00` POS & `09:20-09:30` freeze)."""
        return cls.get_hkex_session_phase(now) in {"POS_INPUT", "POS_NO_CANCEL", "POS_MATCHING_FREEZE"}

    @classmethod
    def is_hkex_cas_session(cls, now: Optional[dt.datetime] = None) -> bool:
        """Return True during HKEx Closing Auction Session (`16:00:00 - 16:10:00` CAS)."""
        return cls.get_hkex_session_phase(now) in {"CAS_REF_FIXING", "CAS_INPUT", "CAS_NO_CANCEL"}

    @classmethod
    def is_hkex_auction_session(cls, now: Optional[dt.datetime] = None) -> bool:
        """Return True during either HKEx Pre-Opening Session (POS) or Closing Auction Session (CAS)."""
        return cls.is_hkex_pos_session(now) or cls.is_hkex_cas_session(now)

    @classmethod
    def is_hkex_cancel_forbidden(cls, now: Optional[dt.datetime] = None) -> bool:
        """Return True during HKEx exchange-enforced no-cancel / matching windows (`09:15-09:30`, `16:00-16:01`, `16:06-16:10`)."""
        return cls.get_hkex_session_phase(now) in {
            "POS_NO_CANCEL",
            "POS_MATCHING_FREEZE",
            "CAS_REF_FIXING",
            "CAS_NO_CANCEL",
        }

    @classmethod
    def is_opening_stabilization_window(
        cls,
        market: str = "HK",
        now: Optional[dt.datetime] = None,
        window_seconds: int = 15,
    ) -> bool:
        """Return True during the first `window_seconds` (default 15s: `09:30:00-09:30:15`) of continuous open."""
        now_dt = now or dt.datetime.now()
        if not cls.is_trading_day(market, now_dt.date()):
            return False
        open_dt = dt.datetime.combine(now_dt.date(), dt.time(9, 30, 0), tzinfo=now_dt.tzinfo)
        elapsed = (now_dt - open_dt).total_seconds()
        return 0.0 <= elapsed < max(0, int(window_seconds))

    @classmethod
    def is_market_open(cls, market: str, now: Optional[dt.datetime] = None) -> bool:
        """
        Check whether CN (SSE/SZSE) or HK (HKEx) regular continuous trading session (CTS) is open.
        Excludes HKEx `09:00-09:30` POS and `16:00-16:10` CAS auction windows so continuous-only
        `OrderType.LO` orders and cancel-replace chasers never fire illegally into auction sessions.
        """
        now_dt = now or dt.datetime.now()
        if not cls.is_trading_day(market, now_dt.date()):
            return False
        t = now_dt.time()
        if market.upper() == "CN":
            return (dt.time(9, 30) <= t < dt.time(11, 30)) or (dt.time(13, 0) <= t < dt.time(15, 0))
        else:  # HK Continuous Trading Session (09:30:00-12:00:00, 13:00:00-16:00:00)
            return (dt.time(9, 30) <= t < dt.time(12, 0)) or (dt.time(13, 0) <= t < dt.time(16, 0))


def _safe_float(val: str) -> float:
    try:
        return float(val) if val else 0.0
    except (ValueError, TypeError):
        return 0.0
