"""
Dual-Source Market Data Engine for A-Shares (SH/SZ) and Hong Kong (HKEx).

Primary: Tencent Finance high-speed endpoints (`ifzq.gtimg.cn` / `qt.gtimg.cn`)
Fallback: AKShare Eastmoney (`stock_zh_a_hist_em` / `fund_etf_hist_em` / `stock_hk_hist_em`)
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
import requests

from ah_quant.universe import ASSET_BY_SYMBOL, AssetSpec, UNIVERSE

DEFAULT_CACHE_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "cache"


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
                bid1 = _safe_float(parts[9]) or price
                ask1 = _safe_float(parts[19]) or price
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
        return quotes

    def load_daily_history(
        self,
        spec: AssetSpec,
        start_date: str = "2023-01-01",
        end_date: Optional[str] = None,
        refresh: bool = False,
    ) -> pd.DataFrame:
        """Load forward-adjusted (qfq) daily OHLCV history with local CSV cache."""
        csv_path = self.cache_dir / f"{spec.symbol.replace('.', '_')}_daily.csv"
        today_str = end_date or dt.date.today().isoformat()

        if csv_path.exists() and not refresh:
            df = pd.read_csv(csv_path, parse_dates=["date"]).set_index("date").sort_index()
            if len(df) > 500:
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

            # Supplement latest trading day if ETF qfqday lags by 1 session
            recent_start = (dt.date.today() - dt.timedelta(days=15)).isoformat()
            url_recent = (
                f"https://web.ifzq.gtimg.cn/appstock/app/fqkline/get"
                f"?param={spec.code},day,{recent_start},{today_str},20,"
            )
            resp_recent = self._session.get(url_recent, timeout=8).json()
            d_rec = resp_recent.get("data", {}).get(spec.code, {})
            for b in (d_rec.get("day") or []):
                if len(b) >= 6 and b[0] not in rows:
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

    @staticmethod
    def is_market_open(market: str, now: Optional[dt.datetime] = None) -> bool:
        """Check whether CN (SSE/SZSE) or HK (HKEx) regular continuous auction is open (Asia/Shanghai)."""
        now_dt = now or dt.datetime.now()
        if now_dt.weekday() >= 5:  # Saturday / Sunday
            return False
        hm = now_dt.hour * 100 + now_dt.minute
        if market == "CN":
            return (930 <= hm <= 1130) or (1300 <= hm <= 1500)
        else:  # HK
            return (930 <= hm <= 1200) or (1300 <= hm <= 1600)


def _safe_float(val: str) -> float:
    try:
        return float(val) if val else 0.0
    except (ValueError, TypeError):
        return 0.0
