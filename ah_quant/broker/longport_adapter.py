"""
Official LongPort OpenAPI (`longport >= 5.0`) Paper Trading Gateway Adapter (v2).

Connects directly to LongPort's cloud-hosted Paper Account (`lb_papertrading`):
- Enforces an ironclad safety guard verifying `paper` account channel before any trade.
- Maps HK signals 1:1 (`00700.HK -> 700.HK`) and maps the 14 A-share signals via a
  **14-to-14 Collision-Free, High-Liquidity HKEx Proxy Table (`CN_TO_HK_PROXY` V2)** verified
  against LongPort `static_info` board lots (zero symbol collisions, zero split discontinuities).
- Executes via HKEx Part A / Part B tick-quantized Marketable Limit Orders (`ask1` / `bid1`
  with slippage guard) + 60-second unfilled order chase (`replace_order` / verified-cancel-replace).
- Merges `today_orders()` with recent `history_orders()` so cross-midnight / weekend `NotReported`
  orders remain 100% visible, preserving UTC+8 timezone offsets accurately.
- Maintains exact FX-consistent double-entry sleeve equity (`Assets == Equity`) including
  `frozen_transaction_fees` in `data/runtime/longport_sleeve_state.json`.
"""
from __future__ import annotations

import datetime as dt
import json
import math
import os
import threading
import time
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
from dotenv import load_dotenv

from ah_quant.broker.base import AccountSummary, BasePaperBroker, OrderRecord, PositionRecord
from ah_quant.data.market_data import LiveQuote, MarketDataProvider, parse_quote_timestamp
from ah_quant.execution.algo import (
    CHASEABLE_LP_STATUSES,
    OrderChaseTracker,
    compute_marketable_limit_price,
)
from ah_quant.io_guard import FileLock, atomic_write_json, read_json_safe
from ah_quant.notify.feishu import get_notifier
from ah_quant.risk.guardian import (
    AUDIT_LOG_PATH,
    LIVE_TRADING_ARM_ENV_VAR,
    LIVE_TRADING_ARM_TOKEN,
    PreTradeRiskGuardian,
    RiskLimits,
    append_audit_event,
    is_live_trading_armed,
    verify_dual_key_broker_channel,
)
from ah_quant.universe import (
    ASSET_BY_SYMBOL,
    FeeBreakdown,
    HF_T0_UNIVERSE,
    HK_LIVE_PLATFORM_FEE_HKD,
    UNIVERSE,
    compute_hk_live_fee_hkd,
    is_economical_hk_order,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_SLEEVE_STATE_PATH = PROJECT_ROOT / "data" / "runtime" / "longport_sleeve_state.json"
DEFAULT_HF_SLEEVE_STATE_PATH = PROJECT_ROOT / "data" / "runtime" / "longport_hf_sleeve_state.json"
DEFAULT_HF_CHASE_STATE_PATH = PROJECT_ROOT / "data" / "runtime" / "hf_order_chase_state.json"
DEFAULT_COOP_A_SLEEVE_STATE_PATH = PROJECT_ROOT / "data" / "runtime" / "longport_coop_a_sleeve_state.json"
DEFAULT_COOP_A_CHASE_STATE_PATH = PROJECT_ROOT / "data" / "runtime" / "coop_a_order_chase_state.json"
DEFAULT_COOP_HF_SLEEVE_STATE_PATH = PROJECT_ROOT / "data" / "runtime" / "longport_coop_hf_sleeve_state.json"
DEFAULT_COOP_HF_CHASE_STATE_PATH = PROJECT_ROOT / "data" / "runtime" / "coop_hf_order_chase_state.json"
HK_TZ = dt.timezone(dt.timedelta(hours=8))


@dataclass(frozen=True)
class HKProxySpec:
    lp_symbol: str       # LongPort HKEx ticker, e.g. "3968.HK"
    tencent_code: str    # Tencent quote code, e.g. "hk03968"
    name: str
    lot_size: int
    asset_type: str = "ETF"   # "ETF" (HKEx Part B spread table) or "STOCK" (HKEx Part A spread table)
    category: str = "BROAD"


# V2 14-to-14 Collision-Free Institutional HKEx Execution Proxy Map (`lb_papertrading`)
# Every lot_size & asset_type verified directly via LongPort QuoteContext.static_info()
CN_TO_HK_PROXY: Dict[str, HKProxySpec] = {
    "510300.SH": HKProxySpec("3188.HK", "hk03188", "华夏沪深三百", 200, "ETF", "BROAD"),
    "510500.SH": HKProxySpec("3173.HK", "hk03173", "PP中新经济ETF", 250, "ETF", "BROAD"),
    "159915.SZ": HKProxySpec("3147.HK", "hk03147", "南方创业板", 200, "ETF", "TECH"),
    "588000.SH": HKProxySpec("2828.HK", "hk02828", "恒生中国企业ETF", 200, "ETF", "TECH"),
    "512480.SH": HKProxySpec("3191.HK", "hk03191", "GX中国半导", 25, "ETF", "TECH"),
    "512880.SH": HKProxySpec("6030.HK", "hk06030", "中信证券H股", 500, "STOCK", "BROKER"),
    "512890.SH": HKProxySpec("3070.HK", "hk03070", "平安香港高息", 100, "ETF", "DIVIDEND"),
    "518880.SH": HKProxySpec("2840.HK", "hk02840", "SPDR金ETF", 1, "ETF", "GOLD"),
    "511010.SH": HKProxySpec("3053.HK", "hk03053", "A南方港元货币", 1, "ETF", "BOND"),
    "600519.SH": HKProxySpec("2823.HK", "hk02823", "安硕A50", 100, "ETF", "BLUECHIP"),
    "300750.SZ": HKProxySpec("2845.HK", "hk02845", "GX中国电车电池", 50, "ETF", "TECH"),
    "600036.SH": HKProxySpec("3968.HK", "hk03968", "招商银行H股", 500, "STOCK", "DIVIDEND"),
    "601899.SH": HKProxySpec("2899.HK", "hk02899", "紫金矿业H股", 500, "STOCK", "GOLD"),
    "600900.SH": HKProxySpec("3110.HK", "hk03110", "GX恒生高股息", 50, "ETF", "DIVIDEND"),
}

# Legacy V1 tickers retained in metadata registry so historical orders & pre-open migrations resolve cleanly
_LEGACY_HK_SPECS: Dict[str, HKProxySpec] = {
    "2822.HK": HKProxySpec("2822.HK", "hk02822", "南方A50", 200, "ETF", "BLUECHIP"),
    "3081.HK": HKProxySpec("3081.HK", "hk03081", "价值黄金", 100, "ETF", "GOLD"),
    "1211.HK": HKProxySpec("1211.HK", "hk01211", "比亚迪股份", 100, "STOCK", "TECH"),
    "2832.HK": HKProxySpec("2832.HK", "hk02832", "博时科创50", 100, "ETF", "TECH"),
}

# Master metadata lookup by LongPort HKEx ticker (e.g. "3968.HK" -> HKProxySpec)
LP_SYMBOL_META: Dict[str, HKProxySpec] = {**_LEGACY_HK_SPECS, **{v.lp_symbol: v for v in CN_TO_HK_PROXY.values()}}
for _spec in UNIVERSE:
    if _spec.market == "HK":
        _c, _ = _spec.symbol.split(".")
        _lp_s = f"{int(_c)}.HK"
        LP_SYMBOL_META[_lp_s] = HKProxySpec(
            lp_symbol=_lp_s,
            tencent_code=_spec.code,
            name=_spec.name,
            lot_size=_spec.lot_size,
            asset_type=_spec.asset_type,
            category=_spec.category,
        )

# Exact 1-to-1 reverse lookup from LongPort ticker back to canonical strategy universe symbol
LP_TO_CANONICAL_SYMBOL: Dict[str, str] = {v.lp_symbol: k for k, v in CN_TO_HK_PROXY.items()}
for _spec in UNIVERSE:
    if _spec.market == "HK":
        _c, _ = _spec.symbol.split(".")
        LP_TO_CANONICAL_SYMBOL[f"{int(_c)}.HK"] = _spec.symbol
LP_TO_CANONICAL_SYMBOL.setdefault("2822.HK", "600519.SH")
LP_TO_CANONICAL_SYMBOL.setdefault("3081.HK", "518880.SH")
LP_TO_CANONICAL_SYMBOL.setdefault("1211.HK", "300750.SZ")
LP_TO_CANONICAL_SYMBOL.setdefault("2832.HK", "588000.SH")

# Extra HK stamp-duty friction penalty for CN ETFs/stocks mapped onto HKEx taxable equities (`STOCK`)
LP_EXTRA_STAMP_FRICTION: Dict[str, float] = {
    cn_sym: -0.10
    for cn_sym, p in CN_TO_HK_PROXY.items()
    if p.asset_type == "STOCK"
}

LP_SYMBOL_CN_NAMES: Dict[str, str] = {k: v.name.split("(")[0] for k, v in LP_SYMBOL_META.items()}
LP_CASH_ANCHOR_SYMBOL = "3053.HK"

# Disjoint High-Frequency T+0 Sleeve Metadata (Engine B: 0% Stamp Duty, 100% zero overlap with LP_SYMBOL_META)
HF_LP_SYMBOL_META: Dict[str, HKProxySpec] = {
    a.symbol: HKProxySpec(
        lp_symbol=a.symbol,
        tencent_code=a.code,
        name=a.name,
        lot_size=a.lot_size,
        asset_type=a.asset_type,
        category=a.category,
    )
    for a in HF_T0_UNIVERSE
}
HF_LP_SYMBOL_CN_NAMES: Dict[str, str] = {k: v.name for k, v in HF_LP_SYMBOL_META.items()}
ALL_LP_SYMBOL_META: Dict[str, HKProxySpec] = {**LP_SYMBOL_META, **HF_LP_SYMBOL_META}

ACTIVE_LP_ORDER_STATUSES = {
    "NotReported",
    "ReplacedNotReported",
    "ProtectedNotReported",
    "VarietiesNotReported",
    "DelayedNotReported",
    "WaitToNew",
    "New",
    "WaitToReplace",
    "PendingReplace",
    "Replaced",
    "PartialFilled",
    "WaitToCancel",
    "PendingCancel",
}

PREOPEN_UNREPORTED_STATUSES = {
    "NotReported",
    "ReplacedNotReported",
    "ProtectedNotReported",
    "VarietiesNotReported",
    "DelayedNotReported",
}


def format_lp_timestamp(ts_obj: object) -> str:
    """Convert LongPort SDK timestamp (`datetime` in UTC or local tz) into explicit `+08:00` ISO string."""
    if ts_obj is None:
        return dt.datetime.now(HK_TZ).isoformat(timespec="seconds")
    if isinstance(ts_obj, dt.datetime):
        if ts_obj.tzinfo is not None:
            return ts_obj.astimezone(HK_TZ).isoformat(timespec="seconds")
        return ts_obj.replace(tzinfo=HK_TZ).isoformat(timespec="seconds")
    raw = str(ts_obj).strip()
    if not raw:
        return dt.datetime.now(HK_TZ).isoformat(timespec="seconds")
    try:
        parsed = dt.datetime.fromisoformat(raw.replace("Z", "+00:00"))
        if parsed.tzinfo is not None:
            return parsed.astimezone(HK_TZ).isoformat(timespec="seconds")
        return parsed.replace(tzinfo=HK_TZ).isoformat(timespec="seconds")
    except Exception:
        return raw[:19]


def resolve_lp_instrument(strategy_symbol: str) -> HKProxySpec:
    """Resolve any strategy universe symbol (CN, HK, or HF T+0) into a LongPort HKEx executable spec."""
    if strategy_symbol in CN_TO_HK_PROXY:
        return CN_TO_HK_PROXY[strategy_symbol]
    if strategy_symbol in ALL_LP_SYMBOL_META:
        return ALL_LP_SYMBOL_META[strategy_symbol]
    spec = ASSET_BY_SYMBOL.get(strategy_symbol)
    if "." in strategy_symbol:
        code, exch = strategy_symbol.split(".", 1)
    else:
        code, exch = strategy_symbol, "HK"
    lp_sym = f"{int(code)}.HK" if (exch == "HK" and code.isdigit()) else strategy_symbol
    if lp_sym in ALL_LP_SYMBOL_META:
        return ALL_LP_SYMBOL_META[lp_sym]
    t_code = f"hk{code.zfill(5)}" if exch == "HK" else (spec.code if spec else strategy_symbol.lower())
    return HKProxySpec(
        lp_symbol=lp_sym,
        tencent_code=t_code,
        name=spec.name if spec else lp_sym,
        lot_size=spec.lot_size if spec else 100,
        asset_type=spec.asset_type if spec else "STOCK",
        category=spec.category if spec else "EQUITY",
    )


def compute_hk_proxy_chandelier_stops(provider: Optional[MarketDataProvider] = None, atr_mult: float = 3.0) -> Dict[str, float]:
    """
    Compute native HKD Chandelier ATR-14 trailing stop prices directly on each HKEx ticker's
    own split-healed HKD daily OHLC history (with graceful short-history fallback for new proxy ETFs).
    """
    prov = provider or MarketDataProvider()
    stops: Dict[str, float] = {}
    for lp_sym, meta in LP_SYMBOL_META.items():
        if lp_sym == LP_CASH_ANCHOR_SYMBOL:
            stops[lp_sym] = 0.0
            continue
        df = prov.load_proxy_daily_history(meta.tencent_code, lp_sym, start_date="2025-06-01", refresh=False)
        if df.empty:
            continue
        c = df["close"]
        if len(df) < 15:
            stops[lp_sym] = round(float(c.iloc[-1]) * 0.92, 4)
            continue
        h = df["high"]
        lo = df["low"]
        prev_c = c.shift(1)
        tr = pd.concat([h - lo, (h - prev_c).abs(), (lo - prev_c).abs()], axis=1).max(axis=1)
        atr14 = float(tr.ewm(alpha=1.0 / 14.0, adjust=False).mean().iloc[-1])
        rh15 = float(h.rolling(15).max().iloc[-1])
        ma_win = min(50, len(df))
        ma_ref = float(c.rolling(ma_win).mean().iloc[-1])
        stops[lp_sym] = round(max(rh15 - atr_mult * atr14, ma_ref * 0.975), 4)
    return stops


@dataclass
class _InflightOrderStub:
    """Local short-TTL stub guarding against LongPort cloud REST indexing lag immediately after `submit_order`."""

    order_id: str
    symbol: str
    side: str
    quantity: int
    executed_quantity: int
    price: float
    executed_price: float
    status: str
    submitted_at: str
    currency: str = "HKD"
    remark: str = "AHAlpha InFlight"
    stock_name: str = ""


class _CachedCloudTradeContextProxy:
    """
    Thread-safe short-TTL read-through cache & `429002` rate-limit backoff wrapper around LongPort's
    cloud `TradeContext`. Slashes redundant omnibus multi-sleeve REST calls (`stock_positions`,
    `account_balance`, `today_orders`, `history_orders`) by ~90% while invalidating immediately on
    every order write (`submit_order`, `replace_order`, `cancel_order`).
    """

    def __init__(self, raw_ctx):
        self._raw = raw_ctx
        self._lock = threading.RLock()
        self._cache: Dict[str, tuple[float, object]] = {}

    def _invalidate(self) -> None:
        with self._lock:
            self._cache.pop("stock_positions", None)
            self._cache.pop("account_balance", None)
            self._cache.pop("today_orders_all", None)

    def _call_with_429_retry(self, fn, *args, **kwargs):
        for attempt in range(3):
            try:
                return fn(*args, **kwargs)
            except Exception as exc:
                msg = str(exc)
                if ("429002" in msg or "rate limit" in msg.lower()) and attempt < 2:
                    time.sleep(1.7 * (attempt + 1))
                    continue
                raise

    def stock_positions(self):
        now = time.monotonic()
        with self._lock:
            hit = self._cache.get("stock_positions")
            if hit is not None and (now - hit[0]) < 2.5:
                return hit[1]
        res = self._call_with_429_retry(self._raw.stock_positions)
        with self._lock:
            self._cache["stock_positions"] = (time.monotonic(), res)
        return res

    def account_balance(self, *args, **kwargs):
        if not args and not kwargs:
            now = time.monotonic()
            with self._lock:
                hit = self._cache.get("account_balance")
                if hit is not None and (now - hit[0]) < 2.5:
                    return hit[1]
            res = self._call_with_429_retry(self._raw.account_balance)
            with self._lock:
                self._cache["account_balance"] = (time.monotonic(), res)
            return res
        return self._call_with_429_retry(self._raw.account_balance, *args, **kwargs)

    def today_orders(self, *args, **kwargs):
        if not args and not kwargs:
            now = time.monotonic()
            with self._lock:
                hit = self._cache.get("today_orders_all")
                if hit is not None and (now - hit[0]) < 2.5:
                    return hit[1]
            res = list(self._call_with_429_retry(self._raw.today_orders))
            with self._lock:
                self._cache["today_orders_all"] = (time.monotonic(), res)
            return res
        return self._call_with_429_retry(self._raw.today_orders, *args, **kwargs)

    def history_orders(self, *args, **kwargs):
        now = time.monotonic()
        with self._lock:
            hit = self._cache.get("history_orders_7d")
            if hit is not None and (now - hit[0]) < 20.0:
                return hit[1]
        res = list(self._call_with_429_retry(self._raw.history_orders, *args, **kwargs))
        with self._lock:
            self._cache["history_orders_7d"] = (time.monotonic(), res)
        return res

    def submit_order(self, *args, **kwargs):
        res = self._call_with_429_retry(self._raw.submit_order, *args, **kwargs)
        self._invalidate()
        return res

    def replace_order(self, *args, **kwargs):
        res = self._call_with_429_retry(self._raw.replace_order, *args, **kwargs)
        self._invalidate()
        return res

    def cancel_order(self, *args, **kwargs):
        res = self._call_with_429_retry(self._raw.cancel_order, *args, **kwargs)
        self._invalidate()
        return res

    def __getattr__(self, name: str):
        return getattr(self._raw, name)


class LongPortPaperBroker(BasePaperBroker):
    _shared_ctx = None
    _shared_token = ""

    def __init__(
        self,
        budget_cny: Optional[float] = None,
        sleeve_state_path: Optional[Path] = None,
        chase_state_path: Optional[Path] = None,
        sell_fill_wait_seconds: float = 2.5,
        broker_env: Optional[str] = None,
        hk_platform_fee_hkd: Optional[float] = None,
        min_order_notional_hkd: Optional[float] = None,
        max_order_fee_ratio: Optional[float] = None,
        external_cash_adjustment_hkd: Optional[float] = None,
        audit_log_path: Optional[Path] = None,
        sleeve_tag: str = "sleeve_a",
        order_ledger_only: bool = False,
    ):
        cfg_p = PROJECT_ROOT / "config" / "default_config.json"
        cfg_d = read_json_safe(cfg_p, dict) if cfg_p.exists() else {}
        if not isinstance(cfg_d, dict):
            cfg_d = {}
        lp_cfg = cfg_d.get("longport", {}) if isinstance(cfg_d.get("longport"), dict) else {}

        if budget_cny is None:
            budget_cny = float(cfg_d.get("longport_budget_cny", cfg_d.get("initial_capital_cny", 200_000.0)))
        self.budget_cny = float(budget_cny)
        self.budget_hkd = round(self.budget_cny / 0.852, 2)
        self.sleeve_state_path = Path(sleeve_state_path) if sleeve_state_path else DEFAULT_SLEEVE_STATE_PATH
        self.sleeve_state_path.parent.mkdir(parents=True, exist_ok=True)
        self._sleeve_lock_path = self.sleeve_state_path.with_suffix(self.sleeve_state_path.suffix + ".lock")
        self.chase_tracker = OrderChaseTracker(state_path=chase_state_path)
        self.sell_fill_wait_seconds = max(0.0, float(sell_fill_wait_seconds))
        self.last_sync_has_deferred_buys: bool = False
        self.delegated_to_hf_cny: float = 0.0
        self._provider = MarketDataProvider()

        raw_env = broker_env if broker_env is not None else lp_cfg.get("env", "paper")
        self.broker_env = str(raw_env or "paper").strip().lower() or "paper"
        self.hk_platform_fee_hkd = max(
            0.0,
            float(hk_platform_fee_hkd if hk_platform_fee_hkd is not None else lp_cfg.get("hk_platform_fee_hkd", 15.0)),
        )
        self.min_order_notional_hkd = max(
            0.0,
            float(
                min_order_notional_hkd
                if min_order_notional_hkd is not None
                else lp_cfg.get("min_order_notional_hkd", 5000.0)
            ),
        )
        self.max_order_fee_ratio = max(
            0.0001,
            float(max_order_fee_ratio if max_order_fee_ratio is not None else lp_cfg.get("max_order_fee_ratio", 0.0050)),
        )
        self.default_external_cash_adjustment_hkd = float(
            external_cash_adjustment_hkd
            if external_cash_adjustment_hkd is not None
            else lp_cfg.get("external_cash_adjustment_hkd", 0.0)
        )
        if audit_log_path is not None:
            self.audit_log_path = Path(audit_log_path)
        elif sleeve_state_path is not None:
            self.audit_log_path = self.sleeve_state_path.parent / "audit_trail.jsonl"
        else:
            self.audit_log_path = AUDIT_LOG_PATH
        self._now_fn = lambda: dt.datetime.now(HK_TZ)
        self._live_channel_audited: set[str] = set()
        self.sleeve_tag = str(sleeve_tag or "sleeve_a").strip()
        self.order_ledger_only = bool(order_ledger_only)
        self.ownership_path = self.sleeve_state_path.parent / "longport_order_ownership.json"
        self._ownership_lock_path = self.ownership_path.with_suffix(".json.lock")

    def set_delegated_hf_budget(self, quota_cny: float) -> None:
        """Reserve single-account idle budget delegated to Engine B so Sleeve A does not double-lock it in 3053.HK."""
        self.delegated_to_hf_cny = max(0.0, round(float(quota_cny), 2))

    @property
    def is_live_mode(self) -> bool:
        return self.broker_env == "live" and is_live_trading_armed("live")

    @property
    def _account_id_label(self) -> str:
        if self.sleeve_tag == "coop_a":
            return "longport_coop_live" if self.broker_env == "live" else "longport_coop_paper"
        return "longport_live" if self.broker_env == "live" else "longport_paper"

    @property
    def _broker_display_label(self) -> str:
        if self.sleeve_tag == "coop_a":
            if self.broker_env == "live":
                return "长桥正式实盘 · 单20万跨频正交协同专户 (Engine A · LIVE 双钥门禁)"
            return "长桥官方模拟盘 · 单20万跨频正交协同专户 (Engine A · lb_papertrading)"
        if self.broker_env == "live":
            return "长桥证券正式实盘 (LongPort OpenAPI · LIVE 双钥门禁)"
        return "长桥证券官方模拟盘 (LongPort OpenAPI · lb_papertrading)"

    def _sleeve_symbol_pool(self) -> Dict[str, HKProxySpec]:
        return HF_LP_SYMBOL_META if self.sleeve_tag in ("sleeve_b", "coop_b") else LP_SYMBOL_META

    def _load_order_ownership_map(self) -> Dict[str, str]:
        if not self.ownership_path.exists():
            return {}
        data = read_json_safe(self.ownership_path, dict)
        if not isinstance(data, dict):
            return {}
        raw = data.get("orders")
        return {str(k): str(v) for k, v in raw.items()} if isinstance(raw, dict) else {}

    def _register_owned_order(self, order_id: str) -> None:
        oid = str(order_id or "").strip()
        if not oid:
            return
        with FileLock(self._ownership_lock_path):
            data = read_json_safe(self.ownership_path, dict)
            if not isinstance(data, dict):
                data = {}
            orders_map = dict(data.get("orders") or {})
            orders_map[oid] = self.sleeve_tag
            data["orders"] = orders_map
            atomic_write_json(self.ownership_path, data)

    def _order_belongs_to_sleeve(
        self,
        order_id: str,
        symbol: str,
        ownership_map: Optional[Dict[str, str]] = None,
    ) -> bool:
        if symbol not in self._sleeve_symbol_pool():
            return False
        omap = self._load_order_ownership_map() if ownership_map is None else ownership_map
        owner = omap.get(str(order_id))
        if self.sleeve_tag in ("coop_a", "coop_b"):
            return owner == self.sleeve_tag
        return owner in (None, "", self.sleeve_tag)

    def _fetch_sleeve_raw_orders(self, ctx) -> list:
        omap = self._load_order_ownership_map()
        return [
            o
            for o in self._fetch_merged_raw_orders(ctx)
            if self._order_belongs_to_sleeve(str(o.order_id), str(getattr(o, "symbol", "")), omap)
        ]

    def _sync_and_summarize_exec_records(
        self,
        raw_orders: list,
        state_path: Optional[Path] = None,
        lock_path: Optional[Path] = None,
    ) -> tuple[Dict[str, int], Dict[str, float], Dict[str, float], Dict[str, float]]:
        target_state_p = state_path or self.sleeve_state_path
        target_lock_p = lock_path or self._sleeve_lock_path
        with FileLock(target_lock_p):
            st = read_json_safe(target_state_p, dict) if target_state_p.exists() else {}
            if not isinstance(st, dict):
                st = {}
            prior_recs = dict(st.get("order_exec_records") or {})
            updated_recs, qty_map, cost_map, cf_map, fee_map = _reconcile_general_order_fills(
                raw_orders,
                prior_records=prior_recs,
                hk_platform_fee=self.hk_platform_fee_hkd,
            )
            if updated_recs != prior_recs and (target_state_p.exists() or updated_recs):
                st["order_exec_records"] = updated_recs
                atomic_write_json(target_state_p, st)
        return qty_map, cost_map, cf_map, fee_map

    def _get_sleeve_holdings_map(self, ctx) -> Dict[str, tuple[int, int, float]]:
        """
        Return `{lp_symbol: (sleeve_total_qty, sleeve_avail_qty, sleeve_avg_cost_hkd)}` strictly
        isolated to `self.sleeve_tag` on LongPort's shared `lb_papertrading` omnibus pool:
        - When `self.order_ledger_only` is True (`coop_a` / `coop_b`), derives exact lots & WAC cost
          from `self`'s owned executed orders, capped by physical omnibus shares.
        - When `self.order_ledger_only` is False (`sleeve_a` / `sleeve_b`), subtracts any active
          sibling `coop_a` / `coop_b` shares and unblends WAC cost (`0` overhead when coop hasn't traded).
        """
        sym_pool = self._sleeve_symbol_pool()
        pos_resp = ctx.stock_positions()
        pool_map: Dict[str, tuple[int, int, float]] = {}
        for ch in pos_resp.channels:
            for p in ch.positions:
                s = str(p.symbol)
                q_i = int(float(p.quantity))
                if q_i > 0 and s in sym_pool:
                    pool_map[s] = (q_i, int(float(p.available_quantity)), float(p.cost_price))

        if self.order_ledger_only:
            raw_own = self._fetch_sleeve_raw_orders(ctx)
            qty_map, cost_map, _, _ = self._sync_and_summarize_exec_records(raw_own)
            open_sell_rem: Dict[str, int] = {}
            for o in raw_own:
                st_raw = str(o.status).split(".")[-1]
                if st_raw in ACTIVE_LP_ORDER_STATUSES and "Sell" in str(o.side):
                    s = str(o.symbol)
                    rem_q = max(0, int(float(o.quantity)) - int(float(getattr(o, "executed_quantity", 0) or 0)))
                    open_sell_rem[s] = open_sell_rem.get(s, 0) + rem_q
            out: Dict[str, tuple[int, int, float]] = {}
            for s, q_net in qty_map.items():
                if q_net <= 0 or s not in pool_map:
                    continue
                p_tot, p_avail, p_cost = pool_map[s]
                eff_tot = min(q_net, p_tot)
                if eff_tot <= 0:
                    continue
                eff_avail = max(0, min(eff_tot - open_sell_rem.get(s, 0), p_avail))
                eff_cost = cost_map.get(s) or p_cost
                out[s] = (eff_tot, eff_avail, eff_cost)
            return out

        sibling_tag = "coop_b" if self.sleeve_tag == "sleeve_b" else "coop_a"
        sibling_state_name = "longport_coop_hf_sleeve_state.json" if sibling_tag == "coop_b" else "longport_coop_a_sleeve_state.json"
        sibling_state_p = self.sleeve_state_path.parent / sibling_state_name
        omap = self._load_order_ownership_map()
        has_sibling_orders = sibling_state_p.exists() or any(v == sibling_tag for v in omap.values())
        if not has_sibling_orders or not pool_map:
            return pool_map

        raw_all = self._fetch_merged_raw_orders(ctx)
        raw_sib = [
            o for o in raw_all if str(getattr(o, "symbol", "")) in sym_pool and omap.get(str(o.order_id)) == sibling_tag
        ]
        sib_lock_p = sibling_state_p.with_suffix(sibling_state_p.suffix + ".lock")
        sib_qty, sib_cost, _, _ = self._sync_and_summarize_exec_records(
            raw_sib, state_path=sibling_state_p, lock_path=sib_lock_p
        )
        sib_open_sell: Dict[str, int] = {}
        for o in raw_sib:
            st_raw = str(o.status).split(".")[-1]
            if st_raw in ACTIVE_LP_ORDER_STATUSES and "Sell" in str(o.side):
                s = str(o.symbol)
                rem_q = max(0, int(float(o.quantity)) - int(float(getattr(o, "executed_quantity", 0) or 0)))
                sib_open_sell[s] = sib_open_sell.get(s, 0) + rem_q

        out_base: Dict[str, tuple[int, int, float]] = {}
        for s, (p_tot, p_avail, p_cost) in pool_map.items():
            c_q = min(p_tot, max(0, int(sib_qty.get(s, 0))))
            own_tot = p_tot - c_q
            if own_tot <= 0:
                continue
            c_avail_est = max(0, c_q - sib_open_sell.get(s, 0))
            own_avail = max(0, min(own_tot, p_avail - c_avail_est))
            if c_q > 0:
                c_px = float(sib_cost.get(s) or p_cost)
                unblended = (p_tot * p_cost - c_q * c_px) / own_tot
                own_cost = unblended if unblended > 0 else p_cost
            else:
                own_cost = p_cost
            out_base[s] = (own_tot, own_avail, own_cost)
        return out_base

    def _reconcile_order_only_sleeve_equity(
        self,
        raw_own_orders: list,
        positions_mv_hkd: float,
        pending_buy_hkd: float,
        has_positions: bool,
        fx_hkdcny: float,
        trade_date: Optional[str] = None,
    ) -> dict:
        """
        Self-contained order-ledger double-entry equity reconciliation for `order_ledger_only=True`
        sleeves (`coop_a`), immune to omnibus pool cash movements from `sleeve_a` or `sleeve_b`.
        """
        d_str = trade_date or dt.date.today().isoformat()
        init_cny = round(self.budget_cny, 2)
        safe_fx = max(float(fx_hkdcny), 0.5)

        with FileLock(self._sleeve_lock_path):
            state = self._load_sleeve_state()
            updated_recs, _, _, cf_map, fee_map = _reconcile_general_order_fills(
                raw_own_orders,
                prior_records=state.get("order_exec_records"),
                hk_platform_fee=self.hk_platform_fee_hkd,
            )
            has_active = bool(has_positions or cf_map)
            need_reanchor = (
                not state
                or (not has_active and not state.get("active_trading_started", False))
                or (not has_active and abs(float(state.get("budget_cny", 0.0)) - init_cny) > 1.0)
            )
            if need_reanchor:
                state = {
                    "budget_cny": init_cny,
                    "inception_fx_hkdcny": round(safe_fx, 6),
                    "inception_sleeve_hkd": round(init_cny / safe_fx, 2),
                    "active_trading_started": has_active,
                    "created_at": dt.datetime.now(HK_TZ).isoformat(timespec="seconds"),
                    "order_exec_records": updated_recs,
                    "order_cash_flows_hkd": cf_map,
                    "order_fees_hkd": fee_map,
                    "current_pnl_hkd": 0.0,
                    "nav_history": {},
                }
            else:
                state["order_exec_records"] = updated_recs
                state["order_cash_flows_hkd"] = cf_map
                state["order_fees_hkd"] = fee_map
                if has_active:
                    state["active_trading_started"] = True

            inc_hkd = float(state.get("inception_sleeve_hkd", round(init_cny / safe_fx, 2)))
            cum_cf_hkd = sum(float(v) for v in cf_map.values())
            cum_fees_hkd = sum(float(v) for v in fee_map.values())
            if state.get("active_trading_started", False):
                pnl_hkd = round(cum_cf_hkd + positions_mv_hkd, 2)
                sleeve_equity_hkd = max(0.0, inc_hkd + pnl_hkd)
                tot_eq_cny = round(sleeve_equity_hkd * safe_fx, 2)
            else:
                pnl_hkd = 0.0
                sleeve_equity_hkd = round(init_cny / safe_fx, 2)
                tot_eq_cny = init_cny

            state["current_pnl_hkd"] = pnl_hkd
            pos_val_cny = round(positions_mv_hkd * safe_fx, 2)
            pending_buy_cny = round(pending_buy_hkd * safe_fx, 2)
            free_cash_cny = round(max(0.0, tot_eq_cny - pos_val_cny - pending_buy_cny), 2)
            tot_ret_pct = round((tot_eq_cny / init_cny - 1.0) * 100.0, 2) if init_cny > 0 else 0.0

            nav_map: Dict[str, dict] = state.setdefault("nav_history", {})
            if state.get("active_trading_started", False):
                nav_map[d_str] = {
                    "trade_date": d_str,
                    "cash_cny": free_cash_cny,
                    "positions_value_cny": pos_val_cny,
                    "total_equity_cny": tot_eq_cny,
                    "total_return_pct": tot_ret_pct,
                    "benchmark_return_pct": 0.0,
                }

            sorted_dates = sorted(nav_map.keys())
            eq_series = [init_cny] + [float(nav_map[k]["total_equity_cny"]) for k in sorted_dates] + [tot_eq_cny]
            peak = init_cny
            mdd = 0.0
            for v in eq_series:
                peak = max(peak, v)
                if peak > 0:
                    mdd = min(mdd, (v / peak - 1.0) * 100.0)

            prev_dates = [k for k in sorted_dates if k < d_str]
            prev_eq = float(nav_map[prev_dates[-1]]["total_equity_cny"]) if prev_dates else init_cny
            daily_pnl_cny = round(tot_eq_cny - prev_eq, 2)
            daily_ret_pct = round((tot_eq_cny / prev_eq - 1.0) * 100.0, 2) if prev_eq > 0 else 0.0
            self._save_sleeve_state(state)
            nav_hist_copy = [dict(nav_map[k]) for k in sorted_dates]
            active_started = bool(state.get("active_trading_started", False))

        return {
            "initial_capital_cny": init_cny,
            "sleeve_equity_hkd": round(sleeve_equity_hkd, 2),
            "external_cash_adjustment_hkd": 0.0,
            "cash_cny": free_cash_cny,
            "positions_value_cny": pos_val_cny,
            "total_equity_cny": tot_eq_cny,
            "total_pnl_cny": round(tot_eq_cny - init_cny, 2),
            "total_return_pct": tot_ret_pct,
            "daily_pnl_cny": daily_pnl_cny,
            "daily_return_pct": daily_ret_pct,
            "max_drawdown_pct": round(mdd, 2),
            "cumulative_fees_cny": round(cum_fees_hkd * safe_fx, 2),
            "nav_history": nav_hist_copy,
            "active_trading_started": active_started,
        }

    def _estimate_hk_fee(self, asset_type: str, side: str, notional_hkd: float) -> FeeBreakdown:
        return compute_hk_live_fee_hkd(
            asset_type=asset_type,
            side=side,
            notional_hkd=notional_hkd,
            hk_platform_fee=self.hk_platform_fee_hkd,
        )

    def _is_economical_order(
        self,
        asset_type: str,
        side: str,
        notional_hkd: float,
        min_notional_override: Optional[float] = None,
    ) -> tuple[bool, FeeBreakdown]:
        fee = self._estimate_hk_fee(asset_type, side, notional_hkd)
        min_notional = self.min_order_notional_hkd if min_notional_override is None else float(min_notional_override)
        ok = is_economical_hk_order(
            notional_hkd=notional_hkd,
            total_fee_hkd=fee.total_fee,
            min_notional_hkd=min_notional,
            max_fee_ratio=self.max_order_fee_ratio,
        )
        return ok, fee

    def _resolve_quote_age_seconds(
        self,
        quote: Optional[LiveQuote],
        now_dt: Optional[dt.datetime] = None,
        explicit_now: bool = False,
    ) -> Optional[float]:
        if quote is None:
            return None
        ref_now = now_dt or self._now_fn()
        age = quote.age_seconds(ref_now)
        if age is None:
            return None
        if explicit_now:
            return max(0.0, age) if age >= 0.0 else 0.0
        raw_ts = str(quote.timestamp or "").strip()
        if len(raw_ts) == 10 and age >= 0.0:
            # Date-only daily-bar fallback when live HTTP quote feed is offline
            return max(age, 86400.0)
        parsed_q = parse_quote_timestamp(raw_ts)
        ref_hk = ref_now.astimezone(HK_TZ) if ref_now.tzinfo else ref_now.replace(tzinfo=HK_TZ)
        if parsed_q is not None and parsed_q.date() == ref_hk.date() and age >= 0.0:
            return age
        return None

    def _load_env(self) -> tuple[str, str, str]:
        load_dotenv(PROJECT_ROOT / ".env", override=True)
        if not os.getenv("HTTPS_PROXY"):
            import socket
            proxy_url = os.getenv("LONGPORT_HTTP_PROXY", "http://127.0.0.1:7897")
            try:
                with socket.create_connection(("127.0.0.1", 7897), timeout=0.2):
                    os.environ["HTTPS_PROXY"] = proxy_url
                    os.environ["HTTP_PROXY"] = proxy_url
            except OSError:
                pass
        ak = os.getenv("LONGPORT_APP_KEY", "").strip()
        sk = os.getenv("LONGPORT_APP_SECRET", "").strip()
        tk = os.getenv("LONGPORT_ACCESS_TOKEN", "").strip()
        return ak, sk, tk

    def is_configured(self) -> bool:
        ak, sk, tk = self._load_env()
        return bool(ak and sk and tk)

    def _make_config(self):
        import longport.openapi as lp
        ak, sk, tk = self._load_env()
        if not (ak and sk and tk):
            raise RuntimeError("Missing LONGPORT_APP_KEY, LONGPORT_APP_SECRET, or LONGPORT_ACCESS_TOKEN in .env")
        return lp.Config.from_apikey(
            ak,
            sk,
            tk,
            http_url="https://openapi.longportapp.com",
            quote_ws_url="wss://openapi-quote.longportapp.com/v2",
            trade_ws_url="wss://openapi-trade.longportapp.com/v2",
            quote_transport=lp.QuoteTransport.Http,
        )

    def _trade_ctx(self):
        from longport.openapi import TradeContext
        _ak, _sk, tk = self._load_env()
        if LongPortPaperBroker._shared_ctx is None or LongPortPaperBroker._shared_token != tk:
            LongPortPaperBroker._shared_ctx = _CachedCloudTradeContextProxy(TradeContext(self._make_config()))
            LongPortPaperBroker._shared_token = tk
        return LongPortPaperBroker._shared_ctx

    def _fetch_merged_raw_orders(self, ctx) -> list:
        """
        Merge `ctx.today_orders()` with active orders from the last 7 days of `ctx.history_orders()`
        so pre-open `NotReported` orders submitted on Friday/Saturday never disappear across midnight!
        """
        by_id: Dict[str, object] = {}
        for o in ctx.today_orders():
            by_id[str(o.order_id)] = o
        try:
            now_utc = dt.datetime.now(dt.timezone.utc)
            hist = ctx.history_orders(
                start_at=now_utc - dt.timedelta(days=7),
                end_at=now_utc + dt.timedelta(minutes=5),
            )
            for ho in hist:
                oid = str(ho.order_id)
                if oid not in by_id:
                    st = str(ho.status).split(".")[-1]
                    exec_q = int(float(getattr(ho, "executed_quantity", 0) or 0))
                    if st in ACTIVE_LP_ORDER_STATUSES or st == "Filled" or exec_q > 0:
                        by_id[oid] = ho
        except Exception:
            pass

        # Synthesize local in-flight orders submitted < 20s ago if REST `today_orders()` lags behind order entry
        for oid, item in self.chase_tracker.get_recent_inflight_orders(max_age_seconds=20.0).items():
            if oid not in by_id and int(item.get("qty", 0)) > 0:
                side_lbl = "OrderSide.Buy" if str(item.get("side", "BUY")).upper() == "BUY" else "OrderSide.Sell"
                sym_i = str(item.get("symbol", ""))
                by_id[oid] = _InflightOrderStub(
                    order_id=oid,
                    symbol=sym_i,
                    side=side_lbl,
                    quantity=int(item.get("qty", 0)),
                    executed_quantity=0,
                    price=float(item.get("submitted_price") or item.get("ref_price") or 0.0),
                    executed_price=0.0,
                    status="WaitToNew",
                    submitted_at=str(item.get("updated_at", "")),
                    stock_name=LP_SYMBOL_CN_NAMES.get(sym_i) or HF_LP_SYMBOL_CN_NAMES.get(sym_i, ""),
                )
        return list(by_id.values())

    def _read_hkd_cash_pool(self, ctx) -> tuple[float, float, float]:
        """
        Return `(hkd_available, hkd_frozen, hkd_frozen_fees)` strictly from unleveraged HKD `cash_infos`.
        - Never falls back to `self.budget_hkd` if `HKD` is absent (e.g. USD-only unified margin account -> 0.0 HKD).
        - Never reads `buy_power` or `max_finance_amount` (eliminates 6.8% p.a. HKD margin overdraft trap).
        - Preserves negative `available_cash` on margin-debt accounts for accurate net-asset accounting;
          callers sizing BUY orders must use `_get_zero_margin_spendable_hkd(ctx)` which clamps `<= 0` to `0.0`.
        """
        hkd_avail = 0.0
        hkd_frozen = 0.0
        hkd_frozen_fees = 0.0
        balances = ctx.account_balance()
        if balances:
            b0 = balances[0]
            raw_fees = getattr(b0, "frozen_transaction_fees", None)
            if isinstance(raw_fees, (list, tuple)):
                for f_item in raw_fees:
                    if str(getattr(f_item, "currency", "")).upper() == "HKD":
                        hkd_frozen_fees += float(getattr(f_item, "frozen_transaction_fee", 0.0) or 0.0)
            elif raw_fees is not None:
                hkd_frozen_fees = float(raw_fees)
            for ci in getattr(b0, "cash_infos", []) or []:
                if str(ci.currency).upper() == "HKD":
                    hkd_avail = float(ci.available_cash)
                    hkd_frozen = float(ci.frozen_cash)
                    break
        return hkd_avail, hkd_frozen, hkd_frozen_fees

    def _get_zero_margin_spendable_hkd(self, ctx) -> float:
        """
        Return strictly unleveraged, non-negative HKD cash available for BUY orders (`>= 0.0`).
        Caps by both `HKD available_cash` AND unified account `total_cash` (if reported) so neither
        HKD debit balances nor cross-currency margin loans can ever be spent!
        """
        if not hasattr(ctx, "account_balance"):
            return 0.0 if self.broker_env == "live" else max(0.0, self.budget_hkd)
        hkd_avail, _, _ = self._read_hkd_cash_pool(ctx)
        if hkd_avail <= 0.0:
            return 0.0
        balances = ctx.account_balance()
        if balances:
            b0 = balances[0]
            raw_total_cash = getattr(b0, "total_cash", None)
            if raw_total_cash is not None:
                try:
                    hkd_avail = min(hkd_avail, float(raw_total_cash))
                except (TypeError, ValueError):
                    pass
        return max(0.0, hkd_avail)

    def check_gateway_health(self) -> dict:
        pkg_installed = False
        try:
            import longport  # noqa: F401
            pkg_installed = True
        except ImportError:
            pass
        ak, sk, tk = self._load_env()
        has_keys = bool(ak and sk and tk)
        connected = False
        channel = ""
        hkd_cash = 0.0
        err_msg = ""
        hkd_frozen = 0.0
        hkd_fees = 0.0
        if pkg_installed and has_keys:
            try:
                ctx = self._trade_ctx()
                pos_resp = ctx.stock_positions()
                channel = ",".join(str(c.account_channel) for c in pos_resp.channels) or "lb_papertrading"
                hkd_cash, hkd_frozen, hkd_fees = self._read_hkd_cash_pool(ctx)
                connected = True
            except Exception as exc:
                err_msg = str(exc)

        hkd_equity = max(0.0, hkd_cash + hkd_frozen + hkd_fees)
        live_armed = is_live_trading_armed(self.broker_env)
        return {
            "broker": self._broker_display_label,
            "broker_env": self.broker_env,
            "live_trading_armed": live_armed,
            "longport_sdk_installed": pkg_installed,
            "api_credentials_configured": has_keys,
            "connected": connected,
            "account_channel": channel,
            "hkd_available_cash": hkd_cash,
            "hkd_spendable_zero_margin_cash": max(0.0, hkd_cash),
            "hkd_margin_debt": round(max(0.0, -hkd_cash), 2),
            "hkd_equity_cash": hkd_equity,
            "error": err_msg,
            "ready": bool(pkg_installed and has_keys and connected and (self.broker_env == "paper" or live_armed)),
            "setup_guide": [
                f"通道状态: {'已连接 (' + channel + ') · 模式=' + self.broker_env + ' · 策略配置本金 ¥' + f'{self.budget_cny:,.0f}' if connected else '待配置 Access Token'}",
                "执行架构: V2 14对14零碰撞港股ETF/H股映射 · 港交所 Part A/B 报价量化 · 宽价差保护限价单 + 60秒追单 + HK$15平台费最小委托门槛",
                f"双钥隔离门禁: 默认锁定 paper；实盘必须同时满足 longport.env=='live' 与 {LIVE_TRADING_ARM_ENV_VAR}=='{LIVE_TRADING_ARM_TOKEN}'",
            ],
        }

    def fetch_hk_quotes(self, lp_symbols: List[str]) -> Dict[str, LiveQuote]:
        return self._provider.fetch_hk_l1_quotes(lp_symbols)

    def fetch_hk_prices(self, lp_symbols: List[str]) -> Dict[str, float]:
        quotes = self.fetch_hk_quotes(lp_symbols)
        return {sym: q.price for sym, q in quotes.items() if q.price > 0}

    def _assert_broker_channel(self, ctx) -> str:
        """
        Enforce Production Dual-Key Safety Gate (`paper` default vs dual-armed `live` mode):
        - `paper`: blocks any channel without `'paper'` and logs `BROKER_CHANNEL_BLOCKED`.
        - `live`: requires `longport.env == 'live'` AND `AH_LIVE_TRADING_ARMED == 'YES_I_CONFIRM_LIVE'`
          plus a genuine non-paper live channel; otherwise hard-blocks and logs `BROKER_CHANNEL_BLOCKED`.
        """
        pos_resp = ctx.stock_positions()
        channels = [str(c.account_channel) for c in pos_resp.channels]
        verified_ch = verify_dual_key_broker_channel(
            broker_name="longport",
            configured_env=self.broker_env,
            detected_channels=channels,
            is_paper_channel_fn=lambda ch: "paper" in str(ch).lower(),
            log_path=self.audit_log_path,
        )
        if self.broker_env == "live" and verified_ch not in self._live_channel_audited:
            self._live_channel_audited.add(verified_ch)
            append_audit_event(
                "LIVE_CHANNEL_AUTHORIZED",
                {"broker": "longport", "account_channel": verified_ch, "broker_env": self.broker_env},
                log_path=self.audit_log_path,
            )
        return verified_ch

    def _assert_paper_channel(self, ctx) -> str:
        return self._assert_broker_channel(ctx)

    def _load_sleeve_state(self) -> dict:
        data = read_json_safe(self.sleeve_state_path, dict)
        return data if isinstance(data, dict) else {}

    def _save_sleeve_state(self, state: dict) -> None:
        atomic_write_json(self.sleeve_state_path, state)

    def record_external_cash_flow(
        self,
        cash_flow_hkd: float,
        flow_type: str = "transfer",
        reason: str = "",
        adjust_sleeve_budget: bool = False,
        fx_hkdcny: float = 0.852,
    ) -> dict:
        """
        Calibrate sleeve PnL & drawdown accounting for external live brokerage cash flows
        (bank deposits, bank withdrawals, or external/ex-date cash dividends):
        - `cash_flow_hkd < 0` (Withdrawal, e.g. `-50000.0`): adds `+50000.0` to `external_cash_adjustment_hkd`
          so withdrawing cash from the live broker account is NEVER misclassified as a trading loss / circuit-breaker drawdown!
        - `cash_flow_hkd > 0` (Deposit / non-sleeve dividend, e.g. `+100000.0`): adds `-100000.0` to
          `external_cash_adjustment_hkd` so external inflows do not fabricate phantom trading profits.
        - If `adjust_sleeve_budget=True`, scales `budget_cny` and `inception_sleeve_hkd` simultaneously while
          keeping trading PnL and drawdown completely invariant (`0.0` jump).
        """
        flow_val = round(float(cash_flow_hkd), 2)
        safe_fx = max(float(fx_hkdcny), 0.5)
        now_iso = self._now_fn().isoformat(timespec="seconds")

        with FileLock(self._sleeve_lock_path):
            state = self._load_sleeve_state()
            cur_adj = float(state.get("external_cash_adjustment_hkd", self.default_external_cash_adjustment_hkd) or 0.0)
            new_adj = round(cur_adj - flow_val, 2)
            state["external_cash_adjustment_hkd"] = new_adj

            if adjust_sleeve_budget and state:
                inc_sleeve = float(state.get("inception_sleeve_hkd", round(self.budget_cny / safe_fx, 2)))
                new_inc_sleeve = max(0.0, round(inc_sleeve + flow_val, 2))
                new_budget_cny = max(0.0, round(float(state.get("budget_cny", self.budget_cny)) + flow_val * safe_fx, 2))
                state["inception_sleeve_hkd"] = new_inc_sleeve
                state["budget_cny"] = new_budget_cny
                self.budget_cny = new_budget_cny
                self.budget_hkd = round(self.budget_cny / safe_fx, 2)

            ledger_events = list(state.get("external_cash_ledger") or [])
            ev = {
                "ts": now_iso,
                "flow_type": str(flow_type),
                "cash_flow_hkd": flow_val,
                "new_external_cash_adjustment_hkd": new_adj,
                "adjust_sleeve_budget": bool(adjust_sleeve_budget),
                "reason": str(reason),
            }
            ledger_events.append(ev)
            state["external_cash_ledger"] = ledger_events[-200:]
            self._save_sleeve_state(state)

        append_audit_event("EXTERNAL_CASH_FLOW_CALIBRATED", ev, log_path=self.audit_log_path)
        return ev

    def set_external_cash_adjustment(self, adjustment_hkd: float, reason: str = "") -> dict:
        """Directly set cumulative `external_cash_adjustment_hkd` offset with immutable audit logging."""
        adj_val = round(float(adjustment_hkd), 2)
        now_iso = self._now_fn().isoformat(timespec="seconds")
        with FileLock(self._sleeve_lock_path):
            state = self._load_sleeve_state()
            prev_adj = float(state.get("external_cash_adjustment_hkd", self.default_external_cash_adjustment_hkd) or 0.0)
            state["external_cash_adjustment_hkd"] = adj_val
            self._save_sleeve_state(state)
        ev = {
            "ts": now_iso,
            "previous_adjustment_hkd": round(prev_adj, 2),
            "external_cash_adjustment_hkd": adj_val,
            "reason": str(reason),
        }
        append_audit_event("EXTERNAL_CASH_ADJUSTMENT_SET", ev, log_path=self.audit_log_path)
        return ev

    def reconcile_sleeve_equity(
        self,
        account_total_hkd: float,
        positions_mv_hkd: float,
        pending_buy_hkd: float,
        has_any_fills_or_positions: bool,
        fx_hkdcny: float,
        trade_date: Optional[str] = None,
        external_cash_adjustment_hkd: Optional[float] = None,
    ) -> dict:
        """
        FX-consistent double-entry sleeve accounting for LongPort paper & live accounts:
        - Pre-inception (0 fills & 0 positions): sleeve equity = `init_cny` (`¥200,000`).
        - Active trading:
          `sleeve_pnl_hkd = (account_total_hkd + external_cash_adjustment_hkd) - inception_account_total_hkd`,
          `sleeve_equity_hkd = inception_sleeve_hkd + sleeve_pnl_hkd`,
          neutralizing live deposits, withdrawals, and external cash dividends so withdrawals never trigger
          false drawdown circuit breakers!
        """
        d_str = trade_date or dt.date.today().isoformat()
        init_cny = round(self.budget_cny, 2)
        safe_fx = max(float(fx_hkdcny), 0.5)

        with FileLock(self._sleeve_lock_path):
            state = self._load_sleeve_state()
            preserved_ext_adj = (
                float(external_cash_adjustment_hkd)
                if external_cash_adjustment_hkd is not None
                else float(state.get("external_cash_adjustment_hkd", self.default_external_cash_adjustment_hkd) or 0.0)
            )
            preserved_ext_ledger = list(state.get("external_cash_ledger") or [])

            need_reanchor = (
                not state
                or (not has_any_fills_or_positions and not state.get("active_trading_started", False))
                or (not has_any_fills_or_positions and abs(float(state.get("budget_cny", 0.0)) - init_cny) > 1.0)
            )
            if need_reanchor:
                state = {
                    "budget_cny": init_cny,
                    "inception_fx_hkdcny": round(safe_fx, 6),
                    "inception_sleeve_hkd": round(init_cny / safe_fx, 2),
                    "inception_account_total_hkd": round(float(account_total_hkd) + preserved_ext_adj, 2),
                    "external_cash_adjustment_hkd": round(preserved_ext_adj, 2),
                    "external_cash_ledger": preserved_ext_ledger,
                    "active_trading_started": bool(has_any_fills_or_positions),
                    "created_at": dt.datetime.now(HK_TZ).isoformat(timespec="seconds"),
                    "nav_history": {},
                }
            elif external_cash_adjustment_hkd is not None:
                state["external_cash_adjustment_hkd"] = round(float(external_cash_adjustment_hkd), 2)
            else:
                state.setdefault("external_cash_adjustment_hkd", round(preserved_ext_adj, 2))

            if has_any_fills_or_positions:
                state["active_trading_started"] = True

            ext_adj_hkd = float(state.get("external_cash_adjustment_hkd", 0.0) or 0.0)
            inception_acct_hkd = float(state.get("inception_account_total_hkd", float(account_total_hkd) + ext_adj_hkd))
            inception_sleeve_hkd = float(state.get("inception_sleeve_hkd", round(init_cny / safe_fx, 2)))
            if state.get("active_trading_started", False):
                sleeve_pnl_hkd = (float(account_total_hkd) + ext_adj_hkd) - inception_acct_hkd
                sleeve_equity_hkd = max(0.0, inception_sleeve_hkd + sleeve_pnl_hkd)
                tot_eq_cny = round(sleeve_equity_hkd * safe_fx, 2)
            else:
                sleeve_equity_hkd = round(init_cny / safe_fx, 2)
                tot_eq_cny = init_cny

            pos_val_cny = round(positions_mv_hkd * safe_fx, 2)
            pending_buy_cny = round(pending_buy_hkd * safe_fx, 2)
            free_cash_cny = round(max(0.0, tot_eq_cny - pos_val_cny - pending_buy_cny), 2)
            tot_ret_pct = round((tot_eq_cny / init_cny - 1.0) * 100.0, 2) if init_cny > 0 else 0.0

            nav_map: Dict[str, dict] = state.setdefault("nav_history", {})
            if state.get("active_trading_started", False):
                nav_map[d_str] = {
                    "trade_date": d_str,
                    "cash_cny": free_cash_cny,
                    "positions_value_cny": pos_val_cny,
                    "total_equity_cny": tot_eq_cny,
                    "total_return_pct": tot_ret_pct,
                    "benchmark_return_pct": 0.0,
                }

            sorted_dates = sorted(nav_map.keys())
            eq_series = [init_cny] + [float(nav_map[k]["total_equity_cny"]) for k in sorted_dates] + [tot_eq_cny]
            peak = init_cny
            mdd = 0.0
            for v in eq_series:
                peak = max(peak, v)
                if peak > 0:
                    mdd = min(mdd, (v / peak - 1.0) * 100.0)

            prev_dates = [k for k in sorted_dates if k < d_str]
            prev_eq = float(nav_map[prev_dates[-1]]["total_equity_cny"]) if prev_dates else init_cny
            daily_pnl_cny = round(tot_eq_cny - prev_eq, 2)
            daily_ret_pct = round((tot_eq_cny / prev_eq - 1.0) * 100.0, 2) if prev_eq > 0 else 0.0

            self._save_sleeve_state(state)
            nav_hist_copy = [dict(nav_map[k]) for k in sorted_dates]
            active_started = bool(state.get("active_trading_started", False))

        return {
            "initial_capital_cny": init_cny,
            "sleeve_equity_hkd": round(sleeve_equity_hkd, 2),
            "external_cash_adjustment_hkd": round(ext_adj_hkd, 2),
            "cash_cny": free_cash_cny,
            "positions_value_cny": pos_val_cny,
            "total_equity_cny": tot_eq_cny,
            "total_pnl_cny": round(tot_eq_cny - init_cny, 2),
            "total_return_pct": tot_ret_pct,
            "daily_pnl_cny": daily_pnl_cny,
            "daily_return_pct": daily_ret_pct,
            "max_drawdown_pct": round(mdd, 2),
            "nav_history": nav_hist_copy,
            "active_trading_started": active_started,
        }

    def get_nav_history(self) -> List[dict]:
        with FileLock(self._sleeve_lock_path):
            state = self._load_sleeve_state()
        nav_map = state.get("nav_history", {})
        return [nav_map[k] for k in sorted(nav_map.keys())]

    def get_positions(
        self,
        live_prices: Dict[str, float],
        fx_hkdcny: float,
        sleeve_equity_cny: Optional[float] = None,
    ) -> List[PositionRecord]:
        ctx = self._trade_ctx()
        holdings_map = self._get_sleeve_holdings_map(ctx)

        hk_prices = self.fetch_hk_prices(list(holdings_map.keys())) if holdings_map else {}
        hk_stops = compute_hk_proxy_chandelier_stops(self._provider) if holdings_map else {}
        out: List[PositionRecord] = []
        tot_mv_cny = 0.0
        staged = []
        for sym, (qty, avail, avg_c) in holdings_map.items():
            px = hk_prices.get(sym, live_prices.get(sym, avg_c))
            mv_cny = qty * px * fx_hkdcny
            pnl_cny = qty * (px - avg_c) * fx_hkdcny
            pnl_pct = ((px / avg_c) - 1.0) * 100.0 if avg_c > 0 else 0.0
            tot_mv_cny += mv_cny
            cn_name = LP_SYMBOL_CN_NAMES.get(sym) or LP_SYMBOL_META[sym].name
            staged.append((sym, cn_name, qty, avail, avg_c, px, mv_cny, pnl_cny, pnl_pct))

        base_cny = float(sleeve_equity_cny) if (sleeve_equity_cny and sleeve_equity_cny > 0) else max(self.budget_cny, tot_mv_cny)
        for sym, s_name, qty, avail, avg_c, px, mv_cny, pnl_cny, pnl_pct in staged:
            out.append(
                PositionRecord(
                    symbol=sym,
                    name=s_name,
                    market="HK",
                    currency="HKD",
                    total_qty=qty,
                    sellable_qty=avail,
                    t1_frozen_qty=max(0, qty - avail),
                    avg_cost=round(avg_c, 4),
                    market_price=round(px, 4),
                    fx_rate=round(fx_hkdcny, 4),
                    market_value_cny=round(mv_cny, 2),
                    unrealized_pnl_cny=round(pnl_cny, 2),
                    unrealized_pnl_pct=round(pnl_pct, 2),
                    weight_pct=round((mv_cny / base_cny) * 100.0, 2) if base_cny > 0 else 0.0,
                    stop_price=hk_stops.get(sym, 0.0),
                    last_buy_date="",
                )
            )
        out.sort(key=lambda x: x.market_value_cny, reverse=True)
        return out

    def get_orders(self, fx_hkdcny: float = 0.852) -> List[dict]:
        ctx = self._trade_ctx()
        merged_list = self._fetch_sleeve_raw_orders(ctx)
        out: List[dict] = []
        for o in merged_list:
            lp_sym_str = str(o.symbol)
            if lp_sym_str not in LP_SYMBOL_META:
                continue
            status_raw = str(o.status).split(".")[-1]
            ui_status = "PENDING_OPEN" if status_raw in ACTIVE_LP_ORDER_STATUSES else status_raw.upper()
            side_s = "BUY" if "Buy" in str(o.side) else "SELL"
            qty = int(float(o.quantity))
            exec_qty = int(float(getattr(o, "executed_quantity", 0) or 0))
            if status_raw == "Filled" and exec_qty <= 0:
                exec_qty = qty
            rem_qty = max(0, qty - exec_qty) if ui_status == "PENDING_OPEN" else 0
            ref_px = float(o.price or o.executed_price or 0.0)
            exec_px = float(o.executed_price or o.price or 0.0)
            if ui_status == "PENDING_OPEN":
                px = ref_px if ref_px > 0 else exec_px
                rem_notional_cny = round(rem_qty * px * fx_hkdcny, 2)
                notional_cny = rem_notional_cny
            else:
                px = exec_px if exec_qty > 0 else ref_px
                rem_notional_cny = 0.0
                notional_cny = round(exec_qty * px * fx_hkdcny, 2)
            sub_at = format_lp_timestamp(getattr(o, "submitted_at", None))
            cn_name = LP_SYMBOL_CN_NAMES.get(lp_sym_str) or str(getattr(o, "stock_name", lp_sym_str))
            raw_remark = str(getattr(o, "remark", "") or "").strip()
            meta_o = LP_SYMBOL_META[lp_sym_str]
            fee_bd = self._estimate_hk_fee(meta_o.asset_type, side_s, exec_qty * px) if exec_qty > 0 else FeeBreakdown(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            net_delta_cny = (-notional_cny if side_s == "BUY" else notional_cny) if notional_cny > 0 else 0.0
            out.append(
                {
                    "order_id": str(o.order_id),
                    "account_id": self._account_id_label,
                    "trade_date": sub_at[:10],
                    "created_at": sub_at,
                    "symbol": lp_sym_str,
                    "name": cn_name,
                    "market": "HK",
                    "currency": str(getattr(o, "currency", "HKD")),
                    "side": side_s,
                    "qty": qty,
                    "executed_qty": exec_qty,
                    "remaining_qty": rem_qty,
                    "ref_price": ref_px,
                    "fill_price": px,
                    "commission": round(fee_bd.commission + fee_bd.platform_fee, 2),
                    "platform_fee": fee_bd.platform_fee,
                    "stamp_duty": fee_bd.stamp_duty,
                    "exchange_levy": fee_bd.exchange_levy,
                    "total_fee_cny": round(fee_bd.total_fee * fx_hkdcny, 2),
                    "fx_rate": fx_hkdcny,
                    "net_cash_delta_cny": net_delta_cny,
                    "remaining_notional_cny": rem_notional_cny,
                    "status": ui_status,
                    "raw_status": status_raw,
                    "reason": f"官方单号 #{o.order_id} · {status_raw}" + (f" · {raw_remark}" if raw_remark else ""),
                }
            )
        out.sort(
            key=lambda r: (
                0 if r["status"] == "PENDING_OPEN" else (1 if r["status"] == "FILLED" else 2),
                r["created_at"],
            )
        )
        return out

    def _other_hf_sleeve_adjustment_hkd(self, ctx) -> float:
        """
        Exact algebraic multi-sleeve isolation on LongPort's shared `lb_papertrading` cash pool:
        `Pool_Cash(t) == Pool_0 + CumCF_A(t) + CumCF_B(t)` across `NotReported`, `New` (frozen cash + frozen fees),
        `PartialFilled`, `PartialWithdrawal`, `Replaced`, `Filled`, `Canceled`, and intraday T+0 `SELL` proceeds.
        Adding `-CumCF_B(t)` to `(Pool_Cash(t) + MV_A(t))` yields `Pool_0 + PnL_A(t)` identically (0.00 cent error),
        completely immune to Engine B live quote moves or Engine A-before-B execution ordering!
        """
        hf_state_p = self.sleeve_state_path.parent / "longport_hf_sleeve_state.json"
        prior_cf: Dict[str, float] = {}
        prior_fees: Dict[str, float] = {}
        prior_exec_q: Dict[str, int] = {}
        hf_st: dict = {}
        if hf_state_p.exists():
            loaded = read_json_safe(hf_state_p, dict)
            if isinstance(loaded, dict):
                hf_st = loaded
                prior_cf = dict(hf_st.get("order_cash_flows_hkd") or {})
                prior_fees = dict(hf_st.get("order_fees_hkd") or {})
                prior_exec_q = dict(hf_st.get("order_exec_qty") or {})

        raw_hf = []
        try:
            raw_hf = [
                o for o in self._fetch_merged_raw_orders(ctx) if str(getattr(o, "symbol", "")) in HF_LP_SYMBOL_META
            ]
            hf_chase_p = self.sleeve_state_path.parent / "hf_order_chase_state.json"
            if hf_chase_p.exists():
                seen_ids = {str(o.order_id) for o in raw_hf}
                hf_tracker = OrderChaseTracker(state_path=hf_chase_p)
                for oid, item in hf_tracker.get_recent_inflight_orders(max_age_seconds=20.0).items():
                    sym_i = str(item.get("symbol", ""))
                    if oid not in seen_ids and sym_i in HF_LP_SYMBOL_META and int(item.get("qty", 0)) > 0:
                        raw_hf.append(
                            _InflightOrderStub(
                                order_id=oid,
                                symbol=sym_i,
                                side="OrderSide.Buy" if str(item.get("side", "BUY")).upper() == "BUY" else "OrderSide.Sell",
                                quantity=int(item.get("qty", 0)),
                                executed_quantity=0,
                                price=float(item.get("submitted_price") or item.get("ref_price") or 0.0),
                                executed_price=0.0,
                                status="WaitToNew",
                                submitted_at=str(item.get("updated_at", "")),
                                stock_name=HF_LP_SYMBOL_CN_NAMES.get(sym_i, ""),
                            )
                        )
        except Exception:
            raw_hf = []

        live_cf, _, _ = _extract_hf_order_cash_flows(
            raw_hf, prior_cf, prior_fees, prior_exec_q, hk_platform_fee=self.hk_platform_fee_hkd
        )
        coop_cf_sum = 0.0
        omap = self._load_order_ownership_map()
        raw_all_for_coop = self._fetch_merged_raw_orders(ctx) if any(v in ("coop_a", "coop_b") for v in omap.values()) else []
        for coop_tag, coop_st_name in (
            ("coop_a", "longport_coop_a_sleeve_state.json"),
            ("coop_b", "longport_coop_hf_sleeve_state.json"),
        ):
            coop_st_p = self.sleeve_state_path.parent / coop_st_name
            if not coop_st_p.exists() and not any(v == coop_tag for v in omap.values()):
                continue
            coop_st_d = read_json_safe(coop_st_p, dict) if coop_st_p.exists() else {}
            prior_coop_recs = dict((coop_st_d if isinstance(coop_st_d, dict) else {}).get("order_exec_records") or {})
            raw_coop = [o for o in raw_all_for_coop if omap.get(str(o.order_id)) == coop_tag]
            _, _, _, cf_coop_map, _ = _reconcile_general_order_fills(
                raw_coop, prior_records=prior_coop_recs, hk_platform_fee=self.hk_platform_fee_hkd
            )
            coop_cf_sum += sum(float(v) for v in cf_coop_map.values())

        # Exclude `coop_b` order flows from `live_cf` so `coop_b` is never double-counted with `coop_cf_sum`!
        sleeve_b_cf_sum = sum(float(v) for oid_k, v in live_cf.items() if omap.get(str(oid_k)) != "coop_b")
        if live_cf or coop_cf_sum != 0.0:
            return round(-(sleeve_b_cf_sum + coop_cf_sum), 2)

        # Fallback only if legacy synthetic state holds HF positions without order flow records
        other_mv_hkd = 0.0
        try:
            pos_resp = ctx.stock_positions()
            hf_held = []
            for ch in pos_resp.channels:
                for p in ch.positions:
                    s = str(p.symbol)
                    q_i = int(float(p.quantity))
                    if q_i > 0 and s in HF_LP_SYMBOL_META:
                        hf_held.append((s, q_i, float(p.cost_price)))
            if hf_held:
                hf_px = self.fetch_hk_prices([s for s, _, _ in hf_held])
                other_mv_hkd = sum(q * hf_px.get(s, c_px) for s, q, c_px in hf_held)
        except Exception:
            other_mv_hkd = 0.0
        other_pnl_hkd = float(hf_st.get("current_pnl_hkd", 0.0) or 0.0) if hf_st else 0.0
        return round(other_mv_hkd - other_pnl_hkd, 2)

    def get_account_summary(self, live_prices: Dict[str, float], fx_hkdcny: float) -> AccountSummary:
        ctx = self._trade_ctx()
        positions = self.get_positions(live_prices, fx_hkdcny)
        orders = self.get_orders(fx_hkdcny)
        pending_cnt = sum(1 for o in orders if o["status"] == "PENDING_OPEN")
        has_fills = any(o["status"] == "FILLED" or int(o.get("executed_qty", 0)) > 0 for o in orders)
        pending_buy_hkd = sum(
            float(o.get("remaining_qty", max(0, int(o["qty"]) - int(o.get("executed_qty", 0))))) * float(o["ref_price"])
            for o in orders
            if o["status"] == "PENDING_OPEN" and o["side"] == "BUY"
        )
        positions_mv_hkd = sum(p.total_qty * p.market_price for p in positions)
        self.budget_hkd = round(self.budget_cny / max(fx_hkdcny, 0.5), 2)

        if self.order_ledger_only:
            raw_own = self._fetch_sleeve_raw_orders(ctx)
            ledger = self._reconcile_order_only_sleeve_equity(
                raw_own_orders=raw_own,
                positions_mv_hkd=positions_mv_hkd,
                pending_buy_hkd=pending_buy_hkd,
                has_positions=bool(positions),
                fx_hkdcny=fx_hkdcny,
            )
            cum_fees_cny = ledger.get("cumulative_fees_cny", round(sum(float(o.get("total_fee_cny", 0.0)) for o in orders), 2))
        else:
            hkd_avail, hkd_frozen, hkd_frozen_fees = self._read_hkd_cash_pool(ctx)
            hf_adj_hkd = self._other_hf_sleeve_adjustment_hkd(ctx)
            account_total_hkd = hkd_avail + hkd_frozen + hkd_frozen_fees + positions_mv_hkd + hf_adj_hkd
            ledger = self.reconcile_sleeve_equity(
                account_total_hkd=account_total_hkd,
                positions_mv_hkd=positions_mv_hkd,
                pending_buy_hkd=pending_buy_hkd,
                has_any_fills_or_positions=bool(positions or has_fills),
                fx_hkdcny=fx_hkdcny,
            )
            cum_fees_cny = round(sum(float(o.get("total_fee_cny", 0.0)) for o in orders), 2)
        return AccountSummary(
            account_id=self._account_id_label,
            broker_name=self._broker_display_label,
            as_of_time=dt.datetime.now(HK_TZ).isoformat(timespec="seconds"),
            initial_capital_cny=ledger["initial_capital_cny"],
            cash_cny=ledger["cash_cny"],
            positions_value_cny=ledger["positions_value_cny"],
            total_equity_cny=ledger["total_equity_cny"],
            total_pnl_cny=ledger["total_pnl_cny"],
            total_return_pct=ledger["total_return_pct"],
            daily_pnl_cny=ledger["daily_pnl_cny"],
            daily_return_pct=ledger["daily_return_pct"],
            max_drawdown_pct=ledger["max_drawdown_pct"],
            cumulative_fees_cny=cum_fees_cny,
            fx_hkdcny=round(fx_hkdcny, 4),
            position_count=len(positions),
            pending_order_count=pending_cnt,
        )

    def place_order(
        self,
        symbol: str,
        side: str,
        qty: int,
        market_price: float,
        fx_hkdcny: float,
        trade_date: str,
        prev_close: Optional[float] = None,
        stop_price: float = 0.0,
        reason: str = "",
        queue_if_closed: bool = False,
        is_market_open: Optional[bool] = None,
        bid1: float = 0.0,
        ask1: float = 0.0,
        is_urgent_stop: bool = False,
        chase_attempt: int = 0,
        quote_age_seconds: Optional[float] = None,
        now_dt: Optional[dt.datetime] = None,
    ) -> OrderRecord:
        from longport.openapi import OrderSide, OrderType, TimeInForceType

        proxy = resolve_lp_instrument(symbol)
        ctx = self._trade_ctx()
        self._assert_broker_channel(ctx)

        cur_now = now_dt or self._now_fn()
        mkt_open = self._provider.is_market_open("HK", cur_now) if is_market_open is None else bool(is_market_open)
        in_open_buf = self._provider.is_opening_stabilization_window("HK", cur_now) if mkt_open else False
        phase = self._provider.get_hkex_session_phase(cur_now) if (not mkt_open and now_dt is not None) else ""

        mlo = compute_marketable_limit_price(
            side=side.upper(),
            market="HK",
            asset_type=proxy.asset_type,
            last_price=market_price,
            bid1=bid1,
            ask1=ask1,
            ref_price=market_price,
            is_market_open=mkt_open,
            is_urgent_stop=is_urgent_stop,
            chase_attempt=chase_attempt,
            quote_age_seconds=quote_age_seconds,
            in_opening_buffer=in_open_buf,
            session_phase=phase,
        )
        sub_px = mlo.limit_price
        est_fee = self._estimate_hk_fee(proxy.asset_type, side.upper(), int(qty) * sub_px)

        # Hard Zero-Margin Cash Lock: NEVER allow BUY order to borrow HKD on margin (6.8% p.a. overdraft trap)!
        if side.upper() == "BUY":
            req_hkd = int(qty) * sub_px + est_fee.total_fee
            spendable_hkd = self._get_zero_margin_spendable_hkd(ctx)
            if spendable_hkd <= 0.0 or spendable_hkd + 1e-6 < req_hkd:
                raw_avail, _, _ = self._read_hkd_cash_pool(ctx)
                append_audit_event(
                    "ZERO_MARGIN_BUY_BLOCKED",
                    {
                        "symbol": proxy.lp_symbol,
                        "qty": int(qty),
                        "limit_price_hkd": sub_px,
                        "required_hkd": round(req_hkd, 2),
                        "spendable_hkd": round(spendable_hkd, 2),
                        "raw_available_cash_hkd": round(raw_avail, 2),
                    },
                    log_path=self.audit_log_path,
                )
                raise RuntimeError(
                    f"Zero-margin cash lock blocked BUY {proxy.lp_symbol}: required HK${req_hkd:,.2f} > "
                    f"unleveraged HKD cash HK${spendable_hkd:,.2f} (raw HKD cash={raw_avail:,.2f}, margin borrowing forbidden)"
                )

        lp_side = OrderSide.Buy if side.upper() == "BUY" else OrderSide.Sell
        if self.sleeve_tag == "coop_a":
            tag_prefix = "COOPA_Stop" if is_urgent_stop else "COOPA"
        elif self.sleeve_tag == "coop_b":
            tag_prefix = "COOPB_Stop" if is_urgent_stop else "COOPB"
        elif self.sleeve_tag == "sleeve_b":
            tag_prefix = "AHStop" if is_urgent_stop else "HFT0"
        else:
            tag_prefix = "AHStop" if is_urgent_stop else "AHAlpha"
        safe_remark = f"{tag_prefix} {proxy.lp_symbol} {side.upper()}"[:48]
        resp = ctx.submit_order(
            symbol=proxy.lp_symbol,
            order_type=OrderType.LO,
            side=lp_side,
            submitted_quantity=Decimal(str(int(qty))),
            time_in_force=TimeInForceType.Day,
            submitted_price=Decimal(f"{sub_px:.4f}".rstrip("0").rstrip(".") if "." in f"{sub_px:.4f}" else str(sub_px)),
            remark=safe_remark,
        )
        oid_s = str(resp.order_id)
        self._register_owned_order(oid_s)
        self.chase_tracker.register_order(
            order_id=oid_s,
            symbol=proxy.lp_symbol,
            side=side.upper(),
            asset_type=proxy.asset_type,
            ref_price=market_price,
            submitted_price=sub_px,
            is_urgent_stop=is_urgent_stop,
            attempts=chase_attempt,
            qty=int(qty),
            trade_date=str(trade_date),
        )
        return OrderRecord(
            order_id=oid_s,
            account_id=self._account_id_label,
            trade_date=trade_date,
            created_at=dt.datetime.now(HK_TZ).isoformat(timespec="seconds"),
            symbol=proxy.lp_symbol,
            name=proxy.name,
            market="HK",
            currency="HKD",
            side=side.upper(),
            qty=qty,
            ref_price=round(market_price, 4),
            fill_price=sub_px,
            commission=round(est_fee.commission + est_fee.platform_fee, 2),
            stamp_duty=est_fee.stamp_duty,
            exchange_levy=est_fee.exchange_levy,
            total_fee_cny=round(est_fee.total_fee * fx_hkdcny, 2),
            fx_rate=fx_hkdcny,
            net_cash_delta_cny=round((-1 if side.upper() == "BUY" else 1) * qty * sub_px * fx_hkdcny, 2),
            status="PENDING_OPEN",
            reason=reason,
        )

    def _query_order_snapshots(self, ctx, order_id: str) -> list:
        try:
            res = list(ctx.today_orders(order_id=str(order_id)))
            if res:
                return res
        except TypeError:
            pass
        return [o for o in self._fetch_merged_raw_orders(ctx) if str(o.order_id) == str(order_id)]

    def _cancel_and_confirm_terminal(self, ctx, order_id: str, max_wait_seconds: float = 3.0) -> tuple[bool, int]:
        """Cancel an open LongPort order and verify terminal cancellation state to prevent double-fill races."""
        ctx.cancel_order(str(order_id))
        deadline = time.time() + max_wait_seconds
        terminal = {"Canceled", "PartialWithdrawal", "Filled", "Rejected", "Expired"}
        while True:
            for o in self._query_order_snapshots(ctx, str(order_id)):
                st = str(o.status).split(".")[-1]
                exec_q = int(float(getattr(o, "executed_quantity", 0) or 0))
                tot_q = int(float(o.quantity))
                if st in terminal:
                    return (st in {"Canceled", "PartialWithdrawal"}), max(0, tot_q - exec_q)
            if time.time() >= deadline:
                break
            time.sleep(0.25)
        return False, 0

    def _await_orders_fill(self, ctx, order_ids: List[str], max_wait_seconds: float = 2.5) -> None:
        """
        Bounded micro-poll during continuous auction awaiting asynchronous SELL orders to reach terminal/filled state
        so subsequent BUY leg submission uses genuinely settled cash instead of racing ahead of `available_cash`.
        """
        if not order_ids or max_wait_seconds <= 0.0:
            return
        pending = {str(oid) for oid in order_ids if oid}
        terminal = {"Filled", "Canceled", "PartialWithdrawal", "Rejected", "Expired"}
        deadline = time.time() + max_wait_seconds
        while pending:
            by_id = {str(o.order_id): o for o in self._fetch_merged_raw_orders(ctx)}
            for oid in list(pending):
                o = by_id.get(oid)
                if o is not None and str(o.status).split(".")[-1] in terminal:
                    pending.discard(oid)
            if not pending or time.time() >= deadline:
                break
            time.sleep(min(0.30, max(0.05, deadline - time.time())))

    def chase_stale_orders(
        self,
        timeout_seconds: float = 60.0,
        max_attempts: int = 3,
        now_ts: Optional[float] = None,
        force_market_open: bool = False,
    ) -> List[dict]:
        """
        Inspect live resting LongPort orders during HKEx continuous auction:
        If any order remains unfilled for >= `timeout_seconds` (60s), step to the latest L1
        counter-party touch (`ask1` / `bid1`) via `replace_order` (with verified-cancel fallback).
        Never modifies pre-open `NotReported` orders while market is closed.
        """
        from longport.openapi import OrderSide, OrderType, TimeInForceType

        if not force_market_open and not self._provider.is_market_open("HK"):
            return []

        ctx = self._trade_ctx()
        self._assert_paper_channel(ctx)
        raw_orders = self._fetch_sleeve_raw_orders(ctx)
        candidates = [
            o for o in raw_orders
            if str(o.symbol) in LP_SYMBOL_META and str(o.status).split(".")[-1] in CHASEABLE_LP_STATUSES
        ]
        if not candidates:
            return []

        quotes = self.fetch_hk_quotes([str(o.symbol) for o in candidates])
        chased_events: List[dict] = []

        for o in candidates:
            oid = str(o.order_id)
            lp_sym = str(o.symbol)
            status_raw = str(o.status).split(".")[-1]
            side_u = "BUY" if "Buy" in str(o.side) else "SELL"
            tot_qty = int(float(o.quantity))
            exec_qty = int(float(getattr(o, "executed_quantity", 0) or 0))
            rem_qty = max(0, tot_qty - exec_qty)
            if rem_qty <= 0:
                continue

            old_px = float(o.price or 0.0)
            meta = resolve_lp_instrument(lp_sym)
            remark_s = str(getattr(o, "remark", "") or "")
            is_stop = ("AHStop" in remark_s) or ("止损" in remark_s)
            sub_at_iso = format_lp_timestamp(getattr(o, "submitted_at", None))

            entry = self.chase_tracker.get_entry(
                order_id=oid,
                symbol=lp_sym,
                side=side_u,
                asset_type=meta.asset_type,
                current_price=old_px,
                submitted_at_str=sub_at_iso,
                is_urgent_stop=is_stop,
                now_ts=now_ts,
            )
            if not self.chase_tracker.should_chase(
                entry,
                raw_status=status_raw,
                now_ts=now_ts,
                timeout_seconds=timeout_seconds,
                max_attempts=max_attempts,
            ):
                continue

            q = quotes.get(lp_sym)
            ref_dt_for_age = dt.datetime.fromtimestamp(now_ts, tz=HK_TZ) if now_ts is not None else None
            q_age = self._resolve_quote_age_seconds(q, ref_dt_for_age, explicit_now=(now_ts is not None))
            if q_age is not None and q_age > 90.0:
                append_audit_event(
                    "STALE_QUOTE_CHASE_SKIPPED",
                    {"order_id": oid, "symbol": lp_sym, "quote_age_seconds": round(q_age, 1)},
                    log_path=self.audit_log_path,
                )
                continue
            last_px = q.price if (q and q.price > 0) else old_px
            bid1 = q.bid1 if (q and q.bid1 > 0) else last_px
            ask1 = q.ask1 if (q and q.ask1 > 0) else last_px
            next_attempt = int(entry.get("attempts", 0)) + 1

            mlo = compute_marketable_limit_price(
                side=side_u,
                market="HK",
                asset_type=meta.asset_type,
                last_price=last_px,
                bid1=bid1,
                ask1=ask1,
                ref_price=float(entry.get("ref_price", old_px)),
                is_market_open=True,
                is_urgent_stop=bool(entry.get("is_urgent_stop", is_stop)),
                chase_attempt=next_attempt,
                quote_age_seconds=q_age,
            )
            new_px = mlo.limit_price
            dec_px_str = f"{new_px:.4f}".rstrip("0").rstrip(".") if "." in f"{new_px:.4f}" else str(new_px)

            if abs(new_px - old_px) < 1e-6:
                self.chase_tracker.record_chase_replacement(oid, oid, new_px, now_ts=now_ts)
                continue

            if side_u == "BUY" and new_px > old_px:
                inc_hkd = rem_qty * (new_px - old_px)
                spendable_hkd = self._get_zero_margin_spendable_hkd(ctx)
                if spendable_hkd + 1e-6 < inc_hkd:
                    append_audit_event(
                        "ZERO_MARGIN_CHASE_BLOCKED",
                        {"order_id": oid, "symbol": lp_sym, "incremental_hkd": round(inc_hkd, 2), "spendable_hkd": round(spendable_hkd, 2)},
                        log_path=self.audit_log_path,
                    )
                    continue

            new_oid = oid
            replaced_ok = False
            try:
                ctx.replace_order(
                    order_id=oid,
                    quantity=Decimal(str(tot_qty)),
                    price=Decimal(dec_px_str),
                )
                replaced_ok = True
            except Exception:
                canceled_clean, verified_rem_qty = self._cancel_and_confirm_terminal(ctx, oid)
                if canceled_clean and verified_rem_qty >= meta.lot_size:
                    rem_qty = verified_rem_qty
                    lp_side = OrderSide.Buy if side_u == "BUY" else OrderSide.Sell
                    tag_p = "AHStop" if entry.get("is_urgent_stop") else "AHChase"
                    rep = ctx.submit_order(
                        symbol=lp_sym,
                        order_type=OrderType.LO,
                        side=lp_side,
                        submitted_quantity=Decimal(str(rem_qty)),
                        time_in_force=TimeInForceType.Day,
                        submitted_price=Decimal(dec_px_str),
                        remark=f"{tag_p}#{next_attempt} {lp_sym}"[:48],
                    )
                    new_oid = str(rep.order_id)
                    self._register_owned_order(new_oid)
                    replaced_ok = True

            if not replaced_ok:
                continue

            self.chase_tracker.record_chase_replacement(oid, new_oid, new_px, now_ts=now_ts)
            ev = {
                "symbol": lp_sym,
                "name": meta.name,
                "side": side_u,
                "qty": rem_qty,
                "old_price": old_px,
                "new_price": new_px,
                "attempt": next_attempt,
                "old_order_id": oid,
                "new_order_id": new_oid,
                "is_urgent_stop": bool(entry.get("is_urgent_stop", is_stop)),
            }
            append_audit_event("ORDER_CHASE_REPLACED", ev)
            get_notifier().notify_order_chased(**ev)
            chased_events.append(ev)

        return chased_events

    def check_intraday_stops(self, fx_hkdcny: float, trade_date: str) -> List[OrderRecord]:
        """
        Monitor held LongPort HKEx positions during live trading hours against native HKD
        Chandelier ATR-14 trailing stops and submit immediate Marketable Limit SELLs on breach.
        """
        if not self._provider.is_market_open("HK"):
            return []

        ctx = self._trade_ctx()
        self._assert_paper_channel(ctx)
        holdings_map = self._get_sleeve_holdings_map(ctx)
        held_items = [
            (sym_s, tot_q, avail)
            for sym_s, (tot_q, avail, _avg_c) in holdings_map.items()
            if tot_q > 0 and sym_s != LP_CASH_ANCHOR_SYMBOL
        ]
        if not held_items:
            return []

        active_sells_by_sym: Dict[str, list] = {}
        for o in self._fetch_sleeve_raw_orders(ctx):
            st = str(o.status).split(".")[-1]
            if st in ACTIVE_LP_ORDER_STATUSES and "Sell" in str(o.side):
                active_sells_by_sym.setdefault(str(o.symbol), []).append(o)

        hk_quotes = self.fetch_hk_quotes([s for s, _, _ in held_items])
        hk_stops = compute_hk_proxy_chandelier_stops(self._provider)
        triggered: List[OrderRecord] = []

        for lp_sym, tot_q, avail_q in held_items:
            stop_px = hk_stops.get(lp_sym, 0.0)
            q = hk_quotes.get(lp_sym)
            if not q or q.price <= 0 or stop_px <= 0 or q.price >= stop_px:
                continue

            existing_sells = active_sells_by_sym.get(lp_sym, [])
            if any("AHStop" in str(getattr(so, "remark", "") or "") for so in existing_sells):
                continue
            # Cancel any non-stop partial trim SELL order and verify actual remaining sellable shares!
            for so in existing_sells:
                canceled_clean, verified_rem_q = self._cancel_and_confirm_terminal(ctx, str(so.order_id))
                if canceled_clean:
                    avail_q = min(tot_q, avail_q + verified_rem_q)

            meta = resolve_lp_instrument(lp_sym)
            sell_q = (avail_q // meta.lot_size) * meta.lot_size
            if sell_q < meta.lot_size:
                continue
            rec = self.place_order(
                symbol=lp_sym,
                side="SELL",
                qty=sell_q,
                market_price=q.price,
                fx_hkdcny=fx_hkdcny,
                trade_date=trade_date,
                stop_price=stop_px,
                reason=f"盘中触发ATR吊灯止损 (现价 HK${q.price:.3f} < 止损线 HK${stop_px:.3f})",
                is_market_open=True,
                bid1=q.bid1,
                ask1=q.ask1,
                is_urgent_stop=True,
            )
            append_audit_event(
                "LONGPORT_INTRADAY_STOP_LOSS",
                {
                    "order_id": rec.order_id,
                    "symbol": lp_sym,
                    "qty": sell_q,
                    "trigger_price": q.price,
                    "stop_line": stop_px,
                    "limit_price": rec.fill_price,
                },
            )
            get_notifier().notify_stop_loss(
                symbol=lp_sym,
                name=meta.name,
                qty=sell_q,
                trigger_price=q.price,
                stop_line=stop_px,
                limit_price=rec.fill_price,
                account_label="长桥官方模拟盘 (lb_papertrading)",
            )
            triggered.append(rec)

        return triggered

    def sync_target_weights(
        self,
        target_weights: Dict[str, float],
        fx_hkdcny: float,
        trade_date: str,
        cooldown_lp_symbols: Optional[set[str]] = None,
        now_dt: Optional[dt.datetime] = None,
    ) -> List[OrderRecord]:
        """
        Translate strategy target weights into exact HKEx board-lot Marketable Limit Orders on
        LongPort paper or dual-armed live account:
        - Enforces HKEx POS (`09:15-09:30`) / CAS (`16:00-16:10`) auction freeze & no-cancel rules.
        - Enforces HKD native Chandelier stop entry gate (`hk_price >= hk_stop`) to prevent cross-market whipsaws.
        - Enforces minimum economic order notional & HK$15 platform fee drag cap (`_is_economical_order`).
        - Enforces cumulative single-position (<=32%) & sector (<=62%) pre-trade risk caps + zero-margin cash cap.
        - Sweeps residual unallocated sleeve HKD cash into `3053.HK` money-market ETF anchor only when economical.
        """
        ctx = self._trade_ctx()
        self._assert_broker_channel(ctx)
        blocked_syms = cooldown_lp_symbols or set()
        cur_now = now_dt or self._now_fn()
        explicit_clock = now_dt is not None
        real_clock = explicit_clock or ("is_market_open" not in self._provider.__dict__)
        mkt_open = self._provider.is_market_open("HK", cur_now)
        in_open_buf = (self._provider.is_opening_stabilization_window("HK", cur_now) if real_clock else False) if mkt_open else False
        hkex_phase = (self._provider.get_hkex_session_phase(cur_now) if real_clock else "CLOSED") if not mkt_open else ("OPENING_BUFFER" if in_open_buf else "CONTINUOUS")

        if not mkt_open and hkex_phase in {"POS_MATCHING_FREEZE", "CAS_REF_FIXING", "CAS_INPUT", "CAS_NO_CANCEL"}:
            self.last_sync_has_deferred_buys = True
            append_audit_event(
                "HKEX_AUCTION_WINDOW_DEFERRED",
                {"engine": "EngineA", "session_phase": hkex_phase, "trade_date": trade_date},
                log_path=self.audit_log_path,
            )
            return []

        cancel_forbidden = (not mkt_open) and real_clock and self._provider.is_hkex_cancel_forbidden(cur_now)
        hk_stops = compute_hk_proxy_chandelier_stops(self._provider)

        agg_weights: Dict[str, float] = {}
        proxy_meta: Dict[str, HKProxySpec] = {}
        source_map: Dict[str, List[str]] = {}
        for strat_sym, w in target_weights.items():
            if w <= 0.005:
                continue
            p = resolve_lp_instrument(strat_sym)
            if p.lp_symbol in blocked_syms and p.lp_symbol != LP_CASH_ANCHOR_SYMBOL:
                continue
            agg_weights[p.lp_symbol] = agg_weights.get(p.lp_symbol, 0.0) + float(w)
            proxy_meta[p.lp_symbol] = p
            source_map.setdefault(p.lp_symbol, []).append(strat_sym)

        # Current strategy-managed positions on LongPort Paper Account (strictly isolated to `self.sleeve_tag`)
        holdings_map = self._get_sleeve_holdings_map(ctx)
        cur_qty: Dict[str, int] = {s: tot_q for s, (tot_q, _av, _c) in holdings_map.items() if tot_q > 0}
        avail_qty: Dict[str, int] = {s: av_q for s, (tot_q, av_q, _c) in holdings_map.items() if tot_q > 0}

        self.budget_hkd = round(self.budget_cny / max(fx_hkdcny, 0.5), 2)
        open_order_syms: set[str] = set()
        active_orders = []
        raw_merged = self._fetch_sleeve_raw_orders(ctx)
        has_any_fills = any(
            str(o.symbol) in LP_SYMBOL_META
            and (str(o.status).split(".")[-1] == "Filled" or int(float(getattr(o, "executed_quantity", 0) or 0)) > 0)
            for o in raw_merged
        )
        for o in raw_merged:
            if str(o.symbol) not in LP_SYMBOL_META:
                continue
            st = str(o.status).split(".")[-1]
            if st in ACTIVE_LP_ORDER_STATUSES:
                open_order_syms.add(str(o.symbol))
                active_orders.append(o)

        # Pre-open order reconciliation: if market is closed and there are pre-open `NotReported` BUY orders
        # that exceed budget OR target superseded symbols (e.g. V1 -> V2 proxy upgrade), cancel & refresh cleanly!
        pending_buy_hkd = sum(
            max(0, int(float(o.quantity)) - int(float(getattr(o, "executed_quantity", 0) or 0))) * float(o.price or 0.0)
            for o in active_orders
            if "Buy" in str(o.side)
        )
        has_oversized_leg = any(
            "Buy" in str(o.side) and float(o.quantity) * float(o.price or 0.0) > self.budget_hkd * 0.45
            for o in active_orders
        )
        has_superseded_preopen = (not mkt_open) and any(
            "Buy" in str(o.side)
            and str(o.status).split(".")[-1] in PREOPEN_UNREPORTED_STATUSES
            and str(o.symbol) not in agg_weights
            for o in active_orders
        )
        if (not cancel_forbidden) and ((not cur_qty and (pending_buy_hkd > self.budget_hkd * 1.02 or has_oversized_leg)) or has_superseded_preopen):
            for o in list(active_orders):
                st = str(o.status).split(".")[-1]
                if "Buy" in str(o.side) and (not mkt_open or st in PREOPEN_UNREPORTED_STATUSES or not cur_qty):
                    ctx.cancel_order(str(o.order_id))
                    open_order_syms.discard(str(o.symbol))
                    active_orders.remove(o)
                    append_audit_event(
                        "PREOPEN_RECONCILE_CANCEL",
                        {"order_id": str(o.order_id), "symbol": str(o.symbol), "new_budget_hkd": self.budget_hkd},
                        log_path=self.audit_log_path,
                    )
            pending_buy_hkd = sum(
                max(0, int(float(o.quantity)) - int(float(getattr(o, "executed_quantity", 0) or 0))) * float(o.price or 0.0)
                for o in active_orders
                if "Buy" in str(o.side)
            )

        all_lp_syms = sorted(set(agg_weights.keys()) | set(cur_qty.keys()) | {LP_CASH_ANCHOR_SYMBOL})
        hk_quotes = self.fetch_hk_quotes(all_lp_syms)
        hk_prices = {s: q.price for s, q in hk_quotes.items() if q.price > 0}

        # Filter out any proxy ticker whose live HKD price is currently below its own HKD Chandelier stop!
        for lp_sym in list(agg_weights.keys()):
            if lp_sym == LP_CASH_ANCHOR_SYMBOL:
                continue
            px_hk = hk_prices.get(lp_sym, 0.0)
            st_hk = hk_stops.get(lp_sym, 0.0)
            if px_hk > 0 and st_hk > 0 and px_hk < st_hk:
                agg_weights.pop(lp_sym, None)

        invested_hkd = sum(cur_qty.get(s, 0) * hk_prices.get(s, 0.0) for s in cur_qty)
        if self.order_ledger_only:
            ledger = self._reconcile_order_only_sleeve_equity(
                raw_own_orders=raw_merged,
                positions_mv_hkd=invested_hkd,
                pending_buy_hkd=pending_buy_hkd,
                has_positions=bool(cur_qty),
                fx_hkdcny=fx_hkdcny,
                trade_date=trade_date,
            )
            hkd_avail, _, _ = self._read_hkd_cash_pool(ctx)
        else:
            hkd_avail, hkd_frozen, hkd_frozen_fees = self._read_hkd_cash_pool(ctx)
            hf_adj_hkd = self._other_hf_sleeve_adjustment_hkd(ctx)
            ledger = self.reconcile_sleeve_equity(
                account_total_hkd=hkd_avail + hkd_frozen + hkd_frozen_fees + invested_hkd + hf_adj_hkd,
                positions_mv_hkd=invested_hkd,
                pending_buy_hkd=pending_buy_hkd,
                has_any_fills_or_positions=bool(cur_qty or has_any_fills),
                fx_hkdcny=fx_hkdcny,
                trade_date=trade_date,
            )
        effective_sleeve_hkd = float(ledger["sleeve_equity_hkd"])
        self.last_sync_has_deferred_buys = False

        submitted: List[OrderRecord] = []
        new_sell_records: List[OrderRecord] = []
        planned_post_sell_qty = dict(cur_qty)
        est_off_sell_proceeds_hkd = 0.0

        # Account for already-open resting SELL orders on the book
        for o in active_orders:
            if "Sell" in str(o.side):
                s = str(o.symbol)
                rem_q = max(0, int(float(o.quantity)) - int(float(getattr(o, "executed_quantity", 0) or 0)))
                planned_post_sell_qty[s] = max(0, planned_post_sell_qty.get(s, 0) - rem_q)
                if s != LP_CASH_ANCHOR_SYMBOL:
                    est_off_sell_proceeds_hkd += rem_q * float(o.price or hk_prices.get(s, 0.0)) * 0.996

        # 1. Process offensive (non-3053.HK) SELLs first (never prematurely liquidate 3053.HK before sizing actual BUYs!)
        for lp_sym in all_lp_syms:
            if lp_sym == LP_CASH_ANCHOR_SYMBOL or lp_sym in open_order_syms:
                continue
            held = cur_qty.get(lp_sym, 0)
            if held <= 0:
                continue
            q_obj = hk_quotes.get(lp_sym)
            px = q_obj.price if q_obj else 0.0
            if px <= 0:
                continue
            meta = proxy_meta.get(lp_sym) or resolve_lp_instrument(lp_sym)
            lot = meta.lot_size
            tw = agg_weights.get(lp_sym, 0.0)
            tgt_lots = int((effective_sleeve_hkd * 0.985 * tw) // (px * lot)) if tw > 0 else 0
            tgt_q = tgt_lots * lot
            cur_w = (held * px) / max(effective_sleeve_hkd, 1.0)
            if tw > 0 and abs(tw - cur_w) < 0.04:
                continue
            if held - tgt_q >= lot:
                sell_q = min(avail_qty.get(lp_sym, held), ((held - tgt_q) // lot) * lot)
                if sell_q >= lot:
                    sell_notional = sell_q * px
                    is_econ_sell, sell_fee = self._is_economical_order(meta.asset_type, "SELL", sell_notional)
                    if tgt_q > 0 and not is_econ_sell:
                        append_audit_event(
                            "UNECONOMICAL_ORDER_SKIPPED",
                            {
                                "symbol": lp_sym,
                                "side": "SELL",
                                "qty": sell_q,
                                "notional_hkd": round(sell_notional, 2),
                                "est_fee_hkd": sell_fee.total_fee,
                                "reason": "Partial trim below min economic notional / above max fee ratio",
                            },
                            log_path=self.audit_log_path,
                        )
                        continue
                    q_age_sell = self._resolve_quote_age_seconds(q_obj, cur_now, explicit_now=explicit_clock)
                    rec = self.place_order(
                        symbol=lp_sym,
                        side="SELL",
                        qty=sell_q,
                        market_price=px,
                        fx_hkdcny=fx_hkdcny,
                        trade_date=trade_date,
                        reason="AH-Quant-Alpha 组合轮动调仓卖出",
                        is_market_open=mkt_open,
                        bid1=q_obj.bid1 if q_obj else px,
                        ask1=q_obj.ask1 if q_obj else px,
                        quote_age_seconds=q_age_sell,
                        now_dt=cur_now if explicit_clock else None,
                    )
                    est_off_sell_proceeds_hkd += max(0.0, sell_q * rec.fill_price - sell_fee.total_fee)
                    planned_post_sell_qty[lp_sym] = max(0, held - sell_q)
                    open_order_syms.add(lp_sym)
                    new_sell_records.append(rec)
                    submitted.append(rec)

        # 2. Size RiskGuardian-approved target offensive Alpha BUYs BEFORE deciding how much 3053.HK cash to release!
        planned_sym_notional_hkd: Dict[str, float] = {}
        planned_sec_notional_hkd: Dict[str, float] = {}
        for s, q_rem in planned_post_sell_qty.items():
            if q_rem <= 0 or s == LP_CASH_ANCHOR_SYMBOL:
                continue
            val_hkd = q_rem * hk_prices.get(s, 0.0)
            planned_sym_notional_hkd[s] = planned_sym_notional_hkd.get(s, 0.0) + val_hkd
            cat = LP_SYMBOL_META[s].category if s in LP_SYMBOL_META else "OTHER"
            if cat not in ("BOND", "CASH"):
                planned_sec_notional_hkd[cat] = planned_sec_notional_hkd.get(cat, 0.0) + val_hkd

        for o in active_orders:
            if "Buy" in str(o.side):
                s = str(o.symbol)
                rem_q = max(0, int(float(o.quantity)) - int(float(getattr(o, "executed_quantity", 0) or 0)))
                val_hkd = rem_q * float(o.price or 0.0)
                planned_sym_notional_hkd[s] = planned_sym_notional_hkd.get(s, 0.0) + val_hkd
                cat = LP_SYMBOL_META[s].category if s in LP_SYMBOL_META else "OTHER"
                if cat not in ("BOND", "CASH"):
                    planned_sec_notional_hkd[cat] = planned_sec_notional_hkd.get(cat, 0.0) + val_hkd

        proposed_alpha_buys = []
        for lp_sym, tw in sorted(agg_weights.items(), key=lambda x: -x[1]):
            if lp_sym == LP_CASH_ANCHOR_SYMBOL or lp_sym in open_order_syms:
                continue
            p = proxy_meta[lp_sym]
            q_obj = hk_quotes.get(lp_sym)
            px = q_obj.price if q_obj else 0.0
            if px <= 0:
                continue
            held = planned_post_sell_qty.get(lp_sym, 0)
            cur_w = (held * px) / max(effective_sleeve_hkd, 1.0)
            if held > 0 and abs(tw - cur_w) < 0.04:
                continue
            q_age_buy = self._resolve_quote_age_seconds(q_obj, cur_now, explicit_now=explicit_clock)
            mlo_est = compute_marketable_limit_price(
                side="BUY",
                market="HK",
                asset_type=p.asset_type,
                last_price=px,
                bid1=q_obj.bid1 if q_obj else px,
                ask1=q_obj.ask1 if q_obj else px,
                ref_price=px,
                is_market_open=mkt_open,
                quote_age_seconds=q_age_buy,
                in_opening_buffer=in_open_buf,
            )
            order_px = mlo_est.limit_price
            budget_for_sym = effective_sleeve_hkd * 0.985 * tw
            tgt_lots = int(budget_for_sym // (order_px * p.lot_size))
            if tgt_lots == 0 and budget_for_sym >= order_px * p.lot_size * 0.85 and order_px * p.lot_size <= effective_sleeve_hkd * 0.31:
                tgt_lots = 1
            tgt_q = tgt_lots * p.lot_size
            delta_q = ((tgt_q - held) // p.lot_size) * p.lot_size
            if delta_q >= p.lot_size:
                prop_notional = delta_q * order_px
                is_econ_buy, buy_fee = self._is_economical_order(p.asset_type, "BUY", prop_notional)
                if not is_econ_buy:
                    append_audit_event(
                        "UNECONOMICAL_ORDER_SKIPPED",
                        {
                            "symbol": lp_sym,
                            "side": "BUY",
                            "qty": delta_q,
                            "notional_hkd": round(prop_notional, 2),
                            "est_fee_hkd": buy_fee.total_fee,
                            "reason": "Order below min economic notional / HK$15 platform fee drag too high",
                        },
                        log_path=self.audit_log_path,
                    )
                    continue
                proposed_alpha_buys.append(
                    {
                        "lp_symbol": lp_sym,
                        "asset_type": p.asset_type,
                        "category": p.category,
                        "price": order_px,
                        "raw_last": px,
                        "bid1": q_obj.bid1 if q_obj else px,
                        "ask1": q_obj.ask1 if q_obj else px,
                        "quote_age_seconds": q_age_buy,
                        "lot_size": p.lot_size,
                        "qty": delta_q,
                        "tw": tw,
                        "is_cash_anchor": False,
                        "sources": source_map.get(lp_sym, [lp_sym]),
                    }
                )

        guardian = PreTradeRiskGuardian()
        fee_mult = 1.0 + guardian.limits.fee_buffer_ratio
        retained_off_mv_hkd = sum(
            planned_post_sell_qty.get(s, 0) * hk_prices.get(s, 0.0)
            for s in planned_post_sell_qty
            if s != LP_CASH_ANCHOR_SYMBOL
        )
        theoretical_alpha_cash_hkd = max(0.0, effective_sleeve_hkd - retained_off_mv_hkd - pending_buy_hkd)
        raw_target_alpha_buys = guardian.enforce_sequential_cash_cap(
            proposed_alpha_buys,
            available_cash=theoretical_alpha_cash_hkd,
            total_equity=effective_sleeve_hkd,
            current_symbol_notional=planned_sym_notional_hkd,
            current_sector_notional=planned_sec_notional_hkd,
            daily_return_pct=float(ledger["daily_return_pct"]),
            current_drawdown_pct=float(ledger["max_drawdown_pct"]),
        )
        target_alpha_buys = [
            it
            for it in raw_target_alpha_buys
            if self._is_economical_order(str(it.get("asset_type", "ETF")), "BUY", float(it["qty"]) * float(it["price"]))[0]
        ]
        alpha_cash_needed_hkd = sum(
            float(it["qty"]) * float(it["price"]) * fee_mult
            + self._estimate_hk_fee(str(it.get("asset_type", "ETF")), "BUY", float(it["qty"]) * float(it["price"])).platform_fee
            for it in target_alpha_buys
        )

        # 3. Exact 3053.HK cash-release liquidation: sell ONLY the exact shares required to fund `target_alpha_buys` (plus any idle quota newly delegated to Engine B)
        settled_free_sleeve_hkd = max(0.0, effective_sleeve_hkd - invested_hkd - pending_buy_hkd)
        projected_non_mm_cash_hkd = settled_free_sleeve_hkd + est_off_sell_proceeds_hkd
        delegated_hf_hkd = self.delegated_to_hf_cny / max(fx_hkdcny, 0.5) if self.delegated_to_hf_cny > 0 else 0.0
        min_reserve_hkd = effective_sleeve_hkd * max(0.013, guardian.limits.min_cash_reserve_ratio)
        cur_mm_held = cur_qty.get(LP_CASH_ANCHOR_SYMBOL, 0)
        cur_mm_avail = avail_qty.get(LP_CASH_ANCHOR_SYMBOL, cur_mm_held)
        if (
            (alpha_cash_needed_hkd > 0.0 or delegated_hf_hkd > 0.0)
            and cur_mm_avail > 0
            and LP_CASH_ANCHOR_SYMBOL not in open_order_syms
            and LP_CASH_ANCHOR_SYMBOL in hk_quotes
        ):
            mm_shortfall_hkd = (alpha_cash_needed_hkd + delegated_hf_hkd + min_reserve_hkd) - projected_non_mm_cash_hkd
            if mm_shortfall_hkd > 1e-2:
                mm_q_obj = hk_quotes[LP_CASH_ANCHOR_SYMBOL]
                mm_px = mm_q_obj.price
                mm_meta = LP_SYMBOL_META[LP_CASH_ANCHOR_SYMBOL]
                mm_lot = mm_meta.lot_size
                if mm_px > 0:
                    mm_sell_mlo = compute_marketable_limit_price(
                        side="SELL",
                        market="HK",
                        asset_type=mm_meta.asset_type,
                        last_price=mm_px,
                        bid1=mm_q_obj.bid1,
                        ask1=mm_q_obj.ask1,
                        ref_price=mm_px,
                        is_market_open=mkt_open,
                        in_opening_buffer=in_open_buf,
                    )
                    net_per_mm_lot = mm_sell_mlo.limit_price * mm_lot * 0.997
                    mm_shortfall_with_fee = mm_shortfall_hkd + self.hk_platform_fee_hkd + 5.0
                    mm_sell_lots = min(
                        cur_mm_avail // mm_lot,
                        int(math.ceil(mm_shortfall_with_fee / max(net_per_mm_lot, 1e-6))),
                    )
                    mm_sell_q = mm_sell_lots * mm_lot
                    if mm_sell_q >= mm_lot:
                        mm_rec = self.place_order(
                            symbol=LP_CASH_ANCHOR_SYMBOL,
                            side="SELL",
                            qty=mm_sell_q,
                            market_price=mm_px,
                            fx_hkdcny=fx_hkdcny,
                            trade_date=trade_date,
                            reason="AH-Quant-Alpha 释放货币基金现金以轮动买入进攻标的",
                            is_market_open=mkt_open,
                            bid1=mm_q_obj.bid1,
                            ask1=mm_q_obj.ask1,
                            now_dt=cur_now if explicit_clock else None,
                        )
                        planned_post_sell_qty[LP_CASH_ANCHOR_SYMBOL] = max(0, cur_mm_held - mm_sell_q)
                        open_order_syms.add(LP_CASH_ANCHOR_SYMBOL)
                        new_sell_records.append(mm_rec)
                        submitted.append(mm_rec)

        # 4. Await / verify confirmed SELL fills before submitting BUYs (never spend unexecuted SELL proceeds!)
        confirmed_qty = dict(cur_qty)
        live_hkd_avail = hkd_avail
        has_unfilled_sells = any("Sell" in str(o.side) for o in active_orders) or bool(new_sell_records)

        if mkt_open and new_sell_records:
            self._await_orders_fill(ctx, [r.order_id for r in new_sell_records], max_wait_seconds=self.sell_fill_wait_seconds)

        if new_sell_records or any("Sell" in str(o.side) for o in active_orders):
            latest_holdings = self._get_sleeve_holdings_map(ctx)
            latest_pos_qty: Dict[str, int] = {s: q_t for s, (q_t, _av, _c) in latest_holdings.items() if q_t > 0}
            live_hkd_avail, _, _ = self._read_hkd_cash_pool(ctx)
            latest_raw_orders = self._fetch_sleeve_raw_orders(ctx)
            latest_by_id = {str(o.order_id): o for o in latest_raw_orders}

            confirmed_qty = dict(latest_pos_qty)
            for sr in new_sell_records:
                mo = latest_by_id.get(str(sr.order_id))
                if mo is None:
                    continue
                st_s = str(mo.status).split(".")[-1]
                exec_q = int(float(getattr(mo, "executed_quantity", 0) or (sr.qty if st_s == "Filled" else 0)))
                if exec_q > 0:
                    post_exec_cap = max(0, cur_qty.get(sr.symbol, 0) - exec_q)
                    if confirmed_qty.get(sr.symbol, 0) > post_exec_cap:
                        confirmed_qty[sr.symbol] = post_exec_cap
                        if confirmed_qty[sr.symbol] == 0:
                            confirmed_qty.pop(sr.symbol, None)

            has_unfilled_sells = any(
                str(o.symbol) in LP_SYMBOL_META
                and "Sell" in str(o.side)
                and str(o.status).split(".")[-1] in ACTIVE_LP_ORDER_STATUSES
                for o in latest_raw_orders
            )

        confirmed_sym_notional_hkd: Dict[str, float] = {}
        confirmed_sec_notional_hkd: Dict[str, float] = {}
        for s, q_rem in confirmed_qty.items():
            if q_rem <= 0:
                continue
            val_hkd = q_rem * hk_prices.get(s, 0.0)
            confirmed_sym_notional_hkd[s] = confirmed_sym_notional_hkd.get(s, 0.0) + val_hkd
            cat = LP_SYMBOL_META[s].category if s in LP_SYMBOL_META else "OTHER"
            if cat not in ("BOND", "CASH"):
                confirmed_sec_notional_hkd[cat] = confirmed_sec_notional_hkd.get(cat, 0.0) + val_hkd

        for o in active_orders:
            if "Buy" in str(o.side):
                s = str(o.symbol)
                rem_q = max(0, int(float(o.quantity)) - int(float(getattr(o, "executed_quantity", 0) or 0)))
                val_hkd = rem_q * float(o.price or 0.0)
                confirmed_sym_notional_hkd[s] = confirmed_sym_notional_hkd.get(s, 0.0) + val_hkd
                cat = LP_SYMBOL_META[s].category if s in LP_SYMBOL_META else "OTHER"
                if cat not in ("BOND", "CASH"):
                    confirmed_sec_notional_hkd[cat] = confirmed_sec_notional_hkd.get(cat, 0.0) + val_hkd

        confirmed_invested_hkd = sum(confirmed_qty.get(s, 0) * hk_prices.get(s, 0.0) for s in confirmed_qty)
        confirmed_sleeve_free_hkd = max(0.0, effective_sleeve_hkd - confirmed_invested_hkd - pending_buy_hkd)
        live_zero_margin_hkd = self._get_zero_margin_spendable_hkd(ctx)
        confirmed_available_cash_hkd = min(confirmed_sleeve_free_hkd, live_zero_margin_hkd)

        raw_approved_buys = guardian.enforce_sequential_cash_cap(
            target_alpha_buys,
            available_cash=confirmed_available_cash_hkd,
            total_equity=effective_sleeve_hkd,
            current_symbol_notional=confirmed_sym_notional_hkd,
            current_sector_notional=confirmed_sec_notional_hkd,
            daily_return_pct=float(ledger["daily_return_pct"]),
            current_drawdown_pct=float(ledger["max_drawdown_pct"]),
        )
        approved_buys = []
        for it in raw_approved_buys:
            notional_it = float(it["qty"]) * float(it["price"])
            ok_econ, fee_it = self._is_economical_order(str(it.get("asset_type", "ETF")), "BUY", notional_it)
            if not ok_econ:
                append_audit_event(
                    "UNECONOMICAL_ORDER_SKIPPED",
                    {
                        "symbol": it["lp_symbol"],
                        "side": "BUY",
                        "qty": it["qty"],
                        "notional_hkd": round(notional_it, 2),
                        "est_fee_hkd": fee_it.total_fee,
                        "reason": "Scaled-down buy order below min economic notional",
                    },
                    log_path=self.audit_log_path,
                )
                continue
            approved_buys.append(it)

        approved_qty_by_sym = {it["lp_symbol"]: int(it["qty"]) for it in approved_buys}
        unfilled_alpha_demand = any(
            int(t["qty"]) > approved_qty_by_sym.get(t["lp_symbol"], 0) for t in target_alpha_buys
        )
        self.last_sync_has_deferred_buys = bool(
            has_unfilled_sells or (unfilled_alpha_demand and confirmed_sleeve_free_hkd > live_zero_margin_hkd + 100.0)
        )

        # 5. Residual cash sweep into 3053.HK money-market ETF ONLY when economical, no SELLs pending & no Alpha BUYs deferred!
        alpha_spent_hkd = sum(
            float(it["qty"]) * float(it["price"]) * fee_mult
            + self._estimate_hk_fee(str(it.get("asset_type", "ETF")), "BUY", float(it["qty"]) * float(it["price"])).platform_fee
            for it in approved_buys
        )
        cash_after_alpha_hkd = max(0.0, confirmed_available_cash_hkd - alpha_spent_hkd)
        if (
            LP_CASH_ANCHOR_SYMBOL not in open_order_syms
            and LP_CASH_ANCHOR_SYMBOL in hk_quotes
            and not has_unfilled_sells
            and not unfilled_alpha_demand
        ):
            mm_q = hk_quotes[LP_CASH_ANCHOR_SYMBOL]
            mm_meta = LP_SYMBOL_META[LP_CASH_ANCHOR_SYMBOL]
            mm_mlo = compute_marketable_limit_price(
                side="BUY",
                market="HK",
                asset_type=mm_meta.asset_type,
                last_price=mm_q.price,
                bid1=mm_q.bid1,
                ask1=mm_q.ask1,
                ref_price=mm_q.price,
                is_market_open=mkt_open,
                in_opening_buffer=in_open_buf,
            )
            spendable_for_mm = max(
                0.0,
                cash_after_alpha_hkd - effective_sleeve_hkd * 0.013 - delegated_hf_hkd - self.hk_platform_fee_hkd,
            )
            already_holding_mm = confirmed_qty.get(LP_CASH_ANCHOR_SYMBOL, 0) > 0
            if already_holding_mm and spendable_for_mm < effective_sleeve_hkd * 0.020:
                mm_lots = 0
            else:
                mm_lots = int(spendable_for_mm // (mm_mlo.limit_price * mm_meta.lot_size * fee_mult))
            mm_notional = mm_lots * mm_meta.lot_size * mm_mlo.limit_price
            min_mm_sweep = max(self.min_order_notional_hkd * 2.0, 10_000.0) if self.min_order_notional_hkd > 0 else 0.0
            mm_econ_ok, _ = self._is_economical_order("ETF", "BUY", mm_notional, min_notional_override=min_mm_sweep)
            if mm_lots >= 1 and mm_econ_ok:
                mm_approved = guardian.enforce_sequential_cash_cap(
                    [
                        {
                            "lp_symbol": LP_CASH_ANCHOR_SYMBOL,
                            "asset_type": "ETF",
                            "category": "BOND",
                            "price": mm_mlo.limit_price,
                            "raw_last": mm_q.price,
                            "bid1": mm_q.bid1,
                            "ask1": mm_q.ask1,
                            "lot_size": mm_meta.lot_size,
                            "qty": mm_lots * mm_meta.lot_size,
                            "tw": round((mm_lots * mm_mlo.limit_price) / max(effective_sleeve_hkd, 1.0), 4),
                            "is_cash_anchor": True,
                            "sources": ["511010.SH"],
                        }
                    ],
                    available_cash=max(0.0, cash_after_alpha_hkd - delegated_hf_hkd - self.hk_platform_fee_hkd),
                    total_equity=effective_sleeve_hkd,
                    current_symbol_notional=confirmed_sym_notional_hkd,
                    current_sector_notional=confirmed_sec_notional_hkd,
                )
                for mm_it in mm_approved:
                    if self._is_economical_order("ETF", "BUY", float(mm_it["qty"]) * float(mm_it["price"]), min_notional_override=min_mm_sweep)[0]:
                        approved_buys.append(mm_it)

        for item in approved_buys:
            lp_sym = item["lp_symbol"]
            srcs_list = item["sources"]
            srcs = "+".join(srcs_list)
            order_sym = srcs_list[0] if (srcs_list[0] in CN_TO_HK_PROXY and len(srcs_list) == 1) else lp_sym
            rec = self.place_order(
                symbol=order_sym,
                side="BUY",
                qty=int(item["qty"]),
                market_price=float(item["raw_last"]),
                fx_hkdcny=fx_hkdcny,
                trade_date=trade_date,
                reason=f"AH-Alpha信号({srcs}->{lp_sym}, 目标权重{item['tw']*100:.1f}%)",
                is_market_open=mkt_open,
                bid1=float(item["bid1"]),
                ask1=float(item["ask1"]),
                quote_age_seconds=item.get("quote_age_seconds"),
                now_dt=cur_now if explicit_clock else None,
            )
            append_audit_event(
                "LONGPORT_ORDER_SUBMITTED",
                {
                    "order_id": rec.order_id,
                    "symbol": lp_sym,
                    "qty": item["qty"],
                    "ref_price_hkd": item["raw_last"],
                    "limit_price_hkd": rec.fill_price,
                    "risk_adjusted": item.get("risk_adjusted", False),
                },
                log_path=self.audit_log_path,
            )
            submitted.append(rec)

        if submitted:
            get_notifier().notify_orders_submitted(
                [r.to_dict() for r in submitted],
                account_label=self._broker_display_label,
                fx_hkdcny=fx_hkdcny,
            )
        return submitted


def _est_hk_etf_fee_hkd_static(notional_hkd: float, hk_platform_fee: float = HK_LIVE_PLATFORM_FEE_HKD) -> float:
    if notional_hkd <= 0:
        return 0.0
    return compute_hk_live_fee_hkd("ETF", "BUY", notional_hkd, hk_platform_fee=hk_platform_fee).total_fee


def _reconcile_general_order_fills(
    raw_orders: list,
    prior_records: Optional[Dict[str, dict]] = None,
    hk_platform_fee: float = HK_LIVE_PLATFORM_FEE_HKD,
) -> tuple[Dict[str, dict], Dict[str, int], Dict[str, float], Dict[str, float], Dict[str, float]]:
    """
    Reconcile exact per-order-ID executed lots, WAC entry cost, net HKD cash flows, and fees
    across both `STOCK` (taxable stamp duty) and `ETF` (0% stamp duty) instruments for an isolated sleeve.
    """
    records: Dict[str, dict] = {
        str(k): dict(v) for k, v in (prior_records or {}).items() if isinstance(v, dict)
    }
    for o in raw_orders:
        sym = str(getattr(o, "symbol", ""))
        meta = ALL_LP_SYMBOL_META.get(sym)
        if meta is None:
            continue
        oid = str(o.order_id)
        st_raw = str(o.status).split(".")[-1]
        exec_q = int(float(getattr(o, "executed_quantity", 0) or 0))
        if st_raw == "Filled" and exec_q <= 0:
            exec_q = int(float(o.quantity))
        if exec_q <= 0:
            continue

        raw_exec_px = float(getattr(o, "executed_price", 0.0) or 0.0)
        prev_rec = records.get(oid)
        if raw_exec_px <= 0.0 and prev_rec is not None and exec_q == int(prev_rec.get("exec_qty", 0)):
            continue
        exec_px = raw_exec_px if raw_exec_px > 0.0 else float(getattr(o, "price", 0.0) or 0.0)
        if exec_px <= 0.0:
            continue

        side_u = "BUY" if "Buy" in str(o.side) else "SELL"
        notional = exec_q * exec_px
        fee_bd = compute_hk_live_fee_hkd(
            asset_type=meta.asset_type,
            side=side_u,
            notional_hkd=notional,
            hk_platform_fee=hk_platform_fee,
        )
        fee_hkd = float(fee_bd.total_fee)
        cf_hkd = round((-notional - fee_hkd) if side_u == "BUY" else (notional - fee_hkd), 2)
        sub_at = format_lp_timestamp(getattr(o, "submitted_at", None))
        records[oid] = {
            "order_id": oid,
            "symbol": sym,
            "side": side_u,
            "asset_type": meta.asset_type,
            "exec_qty": exec_q,
            "exec_price": round(exec_px, 6),
            "fee_hkd": round(fee_hkd, 4),
            "cash_flow_hkd": cf_hkd,
            "submitted_at": prev_rec.get("submitted_at", sub_at) if prev_rec else sub_at,
        }

    qty_map: Dict[str, int] = {}
    cost_map: Dict[str, float] = {}
    cf_map: Dict[str, float] = {}
    fee_map: Dict[str, float] = {}

    sorted_recs = sorted(
        records.values(),
        key=lambda r: (str(r.get("submitted_at", "")), str(r.get("order_id", ""))),
    )
    for rec in sorted_recs:
        oid_r = str(rec["order_id"])
        sym_r = str(rec["symbol"])
        q_r = int(rec.get("exec_qty", 0))
        px_r = float(rec.get("exec_price", 0.0))
        if q_r <= 0 or px_r <= 0.0:
            continue
        cf_map[oid_r] = float(rec.get("cash_flow_hkd", 0.0))
        fee_map[oid_r] = float(rec.get("fee_hkd", 0.0))
        if rec.get("side") == "BUY":
            old_q = qty_map.get(sym_r, 0)
            old_c = cost_map.get(sym_r, 0.0)
            new_q = old_q + q_r
            cost_map[sym_r] = (old_q * old_c + q_r * px_r) / new_q
            qty_map[sym_r] = new_q
        else:
            new_q = max(0, qty_map.get(sym_r, 0) - q_r)
            qty_map[sym_r] = new_q
            if new_q == 0:
                cost_map[sym_r] = 0.0

    return records, qty_map, cost_map, cf_map, fee_map


def _extract_hf_order_cash_flows(
    raw_hf_orders: list,
    prior_cf: Optional[Dict[str, float]] = None,
    prior_fees: Optional[Dict[str, float]] = None,
    prior_exec_qty: Optional[Dict[str, int]] = None,
    hk_platform_fee: float = HK_LIVE_PLATFORM_FEE_HKD,
) -> tuple[Dict[str, float], Dict[str, float], Dict[str, int]]:
    """
    Reconcile exact per-order-ID net HKD cash flows & fees for Engine B (`HF_LP_SYMBOL_META`)
    across `PartialFilled`, `PartialWithdrawal`, in-place `Replaced` (VWAP), and `Filled` transitions
    with zero missing fills and zero double-counting.
    """
    order_cf: Dict[str, float] = {str(k): float(v) for k, v in (prior_cf or {}).items()}
    order_fees: Dict[str, float] = {str(k): float(v) for k, v in (prior_fees or {}).items()}
    order_exec_q: Dict[str, int] = {str(k): int(v) for k, v in (prior_exec_qty or {}).items()}

    for o in raw_hf_orders:
        if str(getattr(o, "symbol", "")) not in HF_LP_SYMBOL_META:
            continue
        oid = str(o.order_id)
        st_raw = str(o.status).split(".")[-1]
        exec_q = int(float(getattr(o, "executed_quantity", 0) or 0))
        if st_raw == "Filled" and exec_q <= 0:
            exec_q = int(float(o.quantity))
        if exec_q <= 0:
            continue

        raw_exec_px = float(getattr(o, "executed_price", 0.0) or 0.0)
        prev_q = int(order_exec_q.get(oid, 0))
        if raw_exec_px <= 0.0 and oid in order_cf and exec_q == prev_q:
            # Guard against intermediate `Replaced` snapshot where `executed_price` is 0 while limit `o.price` changed
            continue
        exec_px = raw_exec_px if raw_exec_px > 0.0 else float(getattr(o, "price", 0.0) or 0.0)
        if exec_px > 0.0:
            notional = exec_q * exec_px
            fee = _est_hk_etf_fee_hkd_static(notional, hk_platform_fee=hk_platform_fee)
            is_buy = "Buy" in str(o.side)
            order_cf[oid] = round((-notional - fee) if is_buy else (notional - fee), 2)
            order_fees[oid] = fee
            order_exec_q[oid] = exec_q

    return order_cf, order_fees, order_exec_q


class LongPortHFT0PaperBroker(LongPortPaperBroker):
    """
    Isolated Sleeve B (`longport_hf_paper`) on LongPort's official `lb_papertrading` account
    for Engine B (`AH-HF-BiDir-T0-Alpha` High-Frequency Bi-Directional T+0 Macro-Tech Engine).

    - Trades ONLY `HF_LP_SYMBOL_META` (7 disjoint HKEx 0%-Stamp-Duty T+0 2x ETFs), zero overlap with Engine A.
    - Tracks exact per-order-ID net HKD cash flows (`order_cash_flows_hkd[oid]`) + open market value so Sleeve A
      and Sleeve B never interfere with each other's equity, cash, or PnL.
    """

    def __init__(
        self,
        budget_cny: Optional[float] = None,
        sleeve_state_path: Optional[Path] = None,
        chase_state_path: Optional[Path] = None,
        sell_fill_wait_seconds: float = 2.5,
        broker_env: Optional[str] = None,
        hk_platform_fee_hkd: Optional[float] = None,
        min_order_notional_hkd: Optional[float] = None,
        max_order_fee_ratio: Optional[float] = None,
        audit_log_path: Optional[Path] = None,
        sleeve_tag: str = "sleeve_b",
        order_ledger_only: bool = False,
    ):
        if budget_cny is None:
            cfg_p = PROJECT_ROOT / "config" / "default_config.json"
            cfg_d = read_json_safe(cfg_p, dict) if cfg_p.exists() else {}
            budget_cny = float(cfg_d.get("longport_hf_budget_cny", cfg_d.get("initial_capital_cny", 200_000.0)))
        super().__init__(
            budget_cny=budget_cny,
            sleeve_state_path=sleeve_state_path or DEFAULT_HF_SLEEVE_STATE_PATH,
            chase_state_path=chase_state_path or DEFAULT_HF_CHASE_STATE_PATH,
            sell_fill_wait_seconds=sell_fill_wait_seconds,
            broker_env=broker_env,
            hk_platform_fee_hkd=hk_platform_fee_hkd,
            min_order_notional_hkd=min_order_notional_hkd,
            max_order_fee_ratio=max_order_fee_ratio,
            audit_log_path=audit_log_path,
            sleeve_tag=sleeve_tag,
            order_ledger_only=order_ledger_only,
        )
        if self.sleeve_tag == "coop_b":
            self.account_id = "longport_coop_live" if self.broker_env == "live" else "longport_coop_paper"
            self.broker_label = (
                "长桥正式实盘 · 单20万跨频正交协同专户 (Engine B正交T+0 · LIVE 双钥门禁)"
                if self.broker_env == "live"
                else "长桥官方模拟盘 · 单20万跨频正交协同专户 (Engine B正交T+0 · lb_papertrading)"
            )
        else:
            self.account_id = "longport_hf_live" if self.broker_env == "live" else "longport_hf_paper"
            self.broker_label = (
                "长桥正式实盘 · 高频多空T+0专户 (Engine B · LIVE 双钥门禁)"
                if self.broker_env == "live"
                else "长桥官方模拟盘 · 高频多空T+0专户 (Engine B · lb_papertrading)"
            )
        self.dynamic_working_budget_cny: Optional[float] = None

    def set_dynamic_working_budget(self, quota_cny: Optional[float]) -> None:
        """
        Set elastic single-account idle budget quota for Engine B without altering `inception_sleeve_hkd`,
        preserving penny-exact realized/unrealized PnL double-entry isolation across Sleeve A & Sleeve B.
        """
        self.dynamic_working_budget_cny = None if quota_cny is None else max(0.0, round(float(quota_cny), 2))

    @staticmethod
    def _est_hk_etf_fee_hkd(notional_hkd: float, hk_platform_fee: float = HK_LIVE_PLATFORM_FEE_HKD) -> float:
        return _est_hk_etf_fee_hkd_static(notional_hkd, hk_platform_fee=hk_platform_fee)

    def _reconcile_hf_ledger(
        self,
        raw_hf_orders: list,
        positions_mv_hkd: float,
        pending_buy_hkd: float,
        has_positions: bool,
        fx_hkdcny: float,
        trade_date: Optional[str] = None,
    ) -> dict:
        d_str = trade_date or dt.date.today().isoformat()
        init_cny = round(self.budget_cny, 2)
        safe_fx = max(float(fx_hkdcny), 0.5)

        with FileLock(self._sleeve_lock_path):
            state = self._load_sleeve_state()
            order_cf, order_fees, order_exec_q = _extract_hf_order_cash_flows(
                raw_hf_orders,
                prior_cf=state.get("order_cash_flows_hkd"),
                prior_fees=state.get("order_fees_hkd"),
                prior_exec_qty=state.get("order_exec_qty"),
                hk_platform_fee=self.hk_platform_fee_hkd,
            )

            has_active = bool(has_positions or order_cf)
            need_reanchor = (
                not state
                or (not has_active and not state.get("active_trading_started", False))
                or (not has_active and abs(float(state.get("budget_cny", 0.0)) - init_cny) > 1.0)
            )
            if need_reanchor:
                state = {
                    "budget_cny": init_cny,
                    "inception_fx_hkdcny": round(safe_fx, 6),
                    "inception_sleeve_hkd": round(init_cny / safe_fx, 2),
                    "active_trading_started": has_active,
                    "created_at": dt.datetime.now(HK_TZ).isoformat(timespec="seconds"),
                    "order_cash_flows_hkd": order_cf,
                    "order_fees_hkd": order_fees,
                    "order_exec_qty": order_exec_q,
                    "current_pnl_hkd": 0.0,
                    "nav_history": {},
                }
            else:
                state["order_cash_flows_hkd"] = order_cf
                state["order_fees_hkd"] = order_fees
                state["order_exec_qty"] = order_exec_q
                if has_active:
                    state["active_trading_started"] = True

            inc_hkd = float(state.get("inception_sleeve_hkd", round(init_cny / safe_fx, 2)))
            cum_cf_hkd = sum(float(v) for v in order_cf.values())
            cum_fees_hkd = sum(float(v) for v in order_fees.values())

            if state.get("active_trading_started", False):
                sleeve_cash_hkd = max(0.0, inc_hkd + cum_cf_hkd)
                pnl_hkd = round(cum_cf_hkd + positions_mv_hkd, 2)
                sleeve_eq_hkd = max(0.0, inc_hkd + pnl_hkd)
                tot_eq_cny = round(sleeve_eq_hkd * safe_fx, 2)
            else:
                sleeve_cash_hkd = round(init_cny / safe_fx, 2)
                sleeve_eq_hkd = sleeve_cash_hkd
                pnl_hkd = 0.0
                tot_eq_cny = init_cny

            working_cap_hkd = (
                round(self.dynamic_working_budget_cny / safe_fx, 2)
                if self.dynamic_working_budget_cny is not None
                else round(sleeve_eq_hkd, 2)
            )

            state["current_pnl_hkd"] = pnl_hkd
            pos_val_cny = round(positions_mv_hkd * safe_fx, 2)
            pending_buy_cny = round(pending_buy_hkd * safe_fx, 2)
            free_cash_cny = round(max(0.0, tot_eq_cny - pos_val_cny - pending_buy_cny), 2)
            tot_ret_pct = round((tot_eq_cny / init_cny - 1.0) * 100.0, 2) if init_cny > 0 else 0.0

            nav_map: Dict[str, dict] = state.setdefault("nav_history", {})
            if state.get("active_trading_started", False):
                nav_map[d_str] = {
                    "trade_date": d_str,
                    "cash_cny": free_cash_cny,
                    "positions_value_cny": pos_val_cny,
                    "total_equity_cny": tot_eq_cny,
                    "total_return_pct": tot_ret_pct,
                    "benchmark_return_pct": 0.0,
                }

            sorted_dates = sorted(nav_map.keys())
            eq_series = [init_cny] + [float(nav_map[k]["total_equity_cny"]) for k in sorted_dates] + [tot_eq_cny]
            peak = init_cny
            mdd = 0.0
            for v in eq_series:
                peak = max(peak, v)
                if peak > 0:
                    mdd = min(mdd, (v / peak - 1.0) * 100.0)

            prev_dates = [k for k in sorted_dates if k < d_str]
            prev_eq = float(nav_map[prev_dates[-1]]["total_equity_cny"]) if prev_dates else init_cny
            daily_pnl_cny = round(tot_eq_cny - prev_eq, 2)
            daily_ret_pct = round((tot_eq_cny / prev_eq - 1.0) * 100.0, 2) if prev_eq > 0 else 0.0

            self._save_sleeve_state(state)

        return {
            "initial_capital_cny": init_cny,
            "sleeve_equity_hkd": round(sleeve_eq_hkd, 2),
            "working_cap_hkd": working_cap_hkd,
            "sleeve_cash_hkd": round(sleeve_cash_hkd, 2),
            "cash_cny": free_cash_cny,
            "positions_value_cny": pos_val_cny,
            "total_equity_cny": tot_eq_cny,
            "total_pnl_cny": round(tot_eq_cny - init_cny, 2),
            "total_return_pct": tot_ret_pct,
            "daily_pnl_cny": daily_pnl_cny,
            "daily_return_pct": daily_ret_pct,
            "max_drawdown_pct": round(mdd, 2),
            "cumulative_fees_cny": round(cum_fees_hkd * safe_fx, 2),
        }

    def get_positions(
        self,
        live_prices: Dict[str, float],
        fx_hkdcny: float,
        sleeve_equity_cny: Optional[float] = None,
    ) -> List[PositionRecord]:
        from ah_quant.strategy.intraday_hf_t0 import compute_hf_chandelier_stops

        ctx = self._trade_ctx()
        holdings_map = self._get_sleeve_holdings_map(ctx)

        hk_prices = self.fetch_hk_prices(list(holdings_map.keys())) if holdings_map else {}
        hf_stops = compute_hf_chandelier_stops(self._provider, allow_live_topup=False) if holdings_map else {}
        out: List[PositionRecord] = []
        tot_mv_cny = 0.0
        staged = []
        for sym, (qty, avail, avg_c) in holdings_map.items():
            px = hk_prices.get(sym, live_prices.get(sym, avg_c))
            mv_cny = qty * px * fx_hkdcny
            pnl_cny = qty * (px - avg_c) * fx_hkdcny
            pnl_pct = ((px / avg_c) - 1.0) * 100.0 if avg_c > 0 else 0.0
            tot_mv_cny += mv_cny
            cn_name = HF_LP_SYMBOL_CN_NAMES.get(sym) or HF_LP_SYMBOL_META[sym].name
            staged.append((sym, cn_name, qty, avail, avg_c, px, mv_cny, pnl_cny, pnl_pct))

        base_cny = float(sleeve_equity_cny) if (sleeve_equity_cny and sleeve_equity_cny > 0) else max(self.budget_cny, tot_mv_cny)
        for sym, s_name, qty, avail, avg_c, px, mv_cny, pnl_cny, pnl_pct in staged:
            out.append(
                PositionRecord(
                    symbol=sym,
                    name=s_name,
                    market="HK",
                    currency="HKD",
                    total_qty=qty,
                    sellable_qty=avail,
                    t1_frozen_qty=max(0, qty - avail),
                    avg_cost=round(avg_c, 4),
                    market_price=round(px, 4),
                    fx_rate=round(fx_hkdcny, 4),
                    market_value_cny=round(mv_cny, 2),
                    unrealized_pnl_cny=round(pnl_cny, 2),
                    unrealized_pnl_pct=round(pnl_pct, 2),
                    weight_pct=round((mv_cny / base_cny) * 100.0, 2) if base_cny > 0 else 0.0,
                    stop_price=hf_stops.get(sym, 0.0),
                    last_buy_date="",
                )
            )
        out.sort(key=lambda x: x.market_value_cny, reverse=True)
        return out

    def get_orders(self, fx_hkdcny: float = 0.852) -> List[dict]:
        ctx = self._trade_ctx()
        merged_list = self._fetch_sleeve_raw_orders(ctx)
        out: List[dict] = []
        for o in merged_list:
            lp_sym_str = str(o.symbol)
            if lp_sym_str not in HF_LP_SYMBOL_META:
                continue
            status_raw = str(o.status).split(".")[-1]
            ui_status = "PENDING_OPEN" if status_raw in ACTIVE_LP_ORDER_STATUSES else status_raw.upper()
            side_s = "BUY" if "Buy" in str(o.side) else "SELL"
            qty = int(float(o.quantity))
            exec_qty = int(float(getattr(o, "executed_quantity", 0) or 0))
            if status_raw == "Filled" and exec_qty <= 0:
                exec_qty = qty
            rem_qty = max(0, qty - exec_qty) if ui_status == "PENDING_OPEN" else 0
            ref_px = float(o.price or o.executed_price or 0.0)
            exec_px = float(o.executed_price or o.price or 0.0)
            fee_hkd = (
                self._est_hk_etf_fee_hkd(exec_qty * exec_px, hk_platform_fee=self.hk_platform_fee_hkd)
                if exec_qty > 0
                else 0.0
            )
            total_fee_cny = round(fee_hkd * fx_hkdcny, 2)
            if ui_status == "PENDING_OPEN":
                px = ref_px if ref_px > 0 else exec_px
                rem_notional_cny = round(rem_qty * px * fx_hkdcny, 2)
                net_delta_cny = -rem_notional_cny if side_s == "BUY" else rem_notional_cny
            else:
                px = exec_px if exec_qty > 0 else ref_px
                rem_notional_cny = 0.0
                gross_cny = round(exec_qty * px * fx_hkdcny, 2)
                net_delta_cny = (
                    round((-gross_cny - total_fee_cny) if side_s == "BUY" else (gross_cny - total_fee_cny), 2)
                    if exec_qty > 0
                    else 0.0
                )
            sub_at = format_lp_timestamp(getattr(o, "submitted_at", None))
            cn_name = HF_LP_SYMBOL_CN_NAMES.get(lp_sym_str) or lp_sym_str
            raw_remark = str(getattr(o, "remark", "") or "").strip()
            out.append(
                {
                    "order_id": str(o.order_id),
                    "account_id": self.account_id,
                    "trade_date": sub_at[:10],
                    "created_at": sub_at,
                    "symbol": lp_sym_str,
                    "name": cn_name,
                    "market": "HK",
                    "currency": "HKD",
                    "side": side_s,
                    "qty": qty,
                    "executed_qty": exec_qty,
                    "remaining_qty": rem_qty,
                    "ref_price": ref_px,
                    "fill_price": px,
                    "commission": fee_hkd,
                    "stamp_duty": 0.0,
                    "exchange_levy": 0.0,
                    "total_fee_cny": total_fee_cny,
                    "fx_rate": fx_hkdcny,
                    "net_cash_delta_cny": net_delta_cny,
                    "remaining_notional_cny": rem_notional_cny,
                    "status": ui_status,
                    "raw_status": status_raw,
                    "reason": f"官方单号 #{o.order_id} · {status_raw}" + (f" · {raw_remark}" if raw_remark else ""),
                }
            )
        out.sort(
            key=lambda r: (
                0 if r["status"] == "PENDING_OPEN" else (1 if r["status"] == "FILLED" else 2),
                r["created_at"],
            )
        )
        return out

    def get_account_summary(self, live_prices: Dict[str, float], fx_hkdcny: float) -> AccountSummary:
        ctx = self._trade_ctx()
        raw_hf = self._fetch_sleeve_raw_orders(ctx)
        positions = self.get_positions(live_prices, fx_hkdcny)
        orders = self.get_orders(fx_hkdcny)
        pending_cnt = sum(1 for o in orders if o["status"] == "PENDING_OPEN")
        pending_buy_hkd = sum(
            float(o.get("remaining_qty", max(0, int(o["qty"]) - int(o.get("executed_qty", 0))))) * float(o["ref_price"])
            for o in orders
            if o["status"] == "PENDING_OPEN" and o["side"] == "BUY"
        )
        pos_mv_hkd = sum(p.total_qty * p.market_price for p in positions)
        ledger = self._reconcile_hf_ledger(
            raw_hf_orders=raw_hf,
            positions_mv_hkd=pos_mv_hkd,
            pending_buy_hkd=pending_buy_hkd,
            has_positions=bool(positions),
            fx_hkdcny=fx_hkdcny,
        )
        return AccountSummary(
            account_id=self.account_id,
            broker_name=self.broker_label,
            as_of_time=dt.datetime.now(HK_TZ).isoformat(timespec="seconds"),
            initial_capital_cny=ledger["initial_capital_cny"],
            cash_cny=ledger["cash_cny"],
            positions_value_cny=ledger["positions_value_cny"],
            total_equity_cny=ledger["total_equity_cny"],
            total_pnl_cny=ledger["total_pnl_cny"],
            total_return_pct=ledger["total_return_pct"],
            daily_pnl_cny=ledger["daily_pnl_cny"],
            daily_return_pct=ledger["daily_return_pct"],
            max_drawdown_pct=ledger["max_drawdown_pct"],
            cumulative_fees_cny=ledger["cumulative_fees_cny"],
            fx_hkdcny=round(fx_hkdcny, 4),
            position_count=len(positions),
            pending_order_count=pending_cnt,
        )

    def place_order(self, *args, **kwargs) -> OrderRecord:
        rec = super().place_order(*args, **kwargs)
        return OrderRecord(
            order_id=rec.order_id,
            account_id=self.account_id,
            trade_date=rec.trade_date,
            created_at=rec.created_at,
            symbol=rec.symbol,
            name=rec.name,
            market=rec.market,
            currency=rec.currency,
            side=rec.side,
            qty=rec.qty,
            ref_price=rec.ref_price,
            fill_price=rec.fill_price,
            commission=rec.commission,
            stamp_duty=rec.stamp_duty,
            exchange_levy=rec.exchange_levy,
            total_fee_cny=rec.total_fee_cny,
            fx_rate=rec.fx_rate,
            net_cash_delta_cny=rec.net_cash_delta_cny,
            status=rec.status,
            reason=rec.reason,
        )

    def chase_stale_orders(
        self,
        timeout_seconds: float = 60.0,
        max_attempts: int = 3,
        now_ts: Optional[float] = None,
        force_market_open: bool = False,
    ) -> List[dict]:
        from longport.openapi import OrderSide, OrderType, TimeInForceType

        if not force_market_open and not self._provider.is_market_open("HK"):
            return []
        ctx = self._trade_ctx()
        self._assert_paper_channel(ctx)
        raw_orders = self._fetch_sleeve_raw_orders(ctx)
        candidates = [
            o for o in raw_orders
            if str(o.symbol) in HF_LP_SYMBOL_META and str(o.status).split(".")[-1] in CHASEABLE_LP_STATUSES
        ]
        if not candidates:
            return []
        quotes = self.fetch_hk_quotes([str(o.symbol) for o in candidates])
        chased_events: List[dict] = []
        for o in candidates:
            oid = str(o.order_id)
            lp_sym = str(o.symbol)
            status_raw = str(o.status).split(".")[-1]
            side_u = "BUY" if "Buy" in str(o.side) else "SELL"
            tot_qty = int(float(o.quantity))
            exec_qty = int(float(getattr(o, "executed_quantity", 0) or 0))
            rem_qty = max(0, tot_qty - exec_qty)
            if rem_qty <= 0:
                continue
            old_px = float(o.price or 0.0)
            meta = HF_LP_SYMBOL_META[lp_sym]
            is_stop = ("AHStop" in str(getattr(o, "remark", "") or ""))
            entry = self.chase_tracker.get_entry(
                order_id=oid,
                symbol=lp_sym,
                side=side_u,
                asset_type=meta.asset_type,
                current_price=old_px,
                submitted_at_str=format_lp_timestamp(getattr(o, "submitted_at", None)),
                is_urgent_stop=is_stop,
                now_ts=now_ts,
            )
            if not self.chase_tracker.should_chase(entry, raw_status=status_raw, now_ts=now_ts, timeout_seconds=timeout_seconds, max_attempts=max_attempts):
                continue
            q = quotes.get(lp_sym)
            if not q or q.price <= 0:
                continue
            ref_dt_for_age = dt.datetime.fromtimestamp(now_ts, tz=HK_TZ) if now_ts is not None else None
            q_age = self._resolve_quote_age_seconds(q, ref_dt_for_age, explicit_now=(now_ts is not None))
            if q_age is not None and q_age > 90.0:
                append_audit_event(
                    "STALE_QUOTE_CHASE_SKIPPED",
                    {"order_id": oid, "symbol": lp_sym, "quote_age_seconds": round(q_age, 1)},
                    log_path=self.audit_log_path,
                )
                continue
            next_att = int(entry.get("attempts", 0)) + 1
            mlo = compute_marketable_limit_price(
                side=side_u,
                market="HK",
                asset_type=meta.asset_type,
                last_price=q.price,
                bid1=q.bid1,
                ask1=q.ask1,
                ref_price=float(entry.get("ref_price") or old_px or q.price),
                is_market_open=True,
                is_urgent_stop=bool(entry.get("is_urgent_stop", is_stop)),
                chase_attempt=next_att,
                quote_age_seconds=q_age,
            )
            new_px = mlo.limit_price
            if abs(new_px - old_px) < 1e-6:
                self.chase_tracker.record_chase_replacement(oid, oid, new_px, now_ts=now_ts)
                continue
            if side_u == "BUY" and new_px > old_px:
                inc_hkd = rem_qty * (new_px - old_px)
                spendable_hkd = self._get_zero_margin_spendable_hkd(ctx)
                if spendable_hkd + 1e-6 < inc_hkd:
                    append_audit_event(
                        "ZERO_MARGIN_CHASE_BLOCKED",
                        {"order_id": oid, "symbol": lp_sym, "incremental_hkd": round(inc_hkd, 2), "spendable_hkd": round(spendable_hkd, 2)},
                        log_path=self.audit_log_path,
                    )
                    continue
            dec_px = f"{new_px:.4f}".rstrip("0").rstrip(".") if "." in f"{new_px:.4f}" else str(new_px)
            new_oid = oid
            replaced_ok = False
            try:
                ctx.replace_order(order_id=oid, quantity=Decimal(str(tot_qty)), price=Decimal(dec_px))
                replaced_ok = True
            except Exception:
                ok_c, v_rem = self._cancel_and_confirm_terminal(ctx, oid)
                if ok_c and v_rem >= meta.lot_size:
                    rem_qty = (v_rem // meta.lot_size) * meta.lot_size
                    rep = ctx.submit_order(
                        symbol=lp_sym,
                        order_type=OrderType.LO,
                        side=OrderSide.Buy if side_u == "BUY" else OrderSide.Sell,
                        submitted_quantity=Decimal(str(rem_qty)),
                        time_in_force=TimeInForceType.Day,
                        submitted_price=Decimal(dec_px),
                        remark=f"HFChase#{next_att} {lp_sym}"[:48],
                    )
                    new_oid = str(rep.order_id)
                    self._register_owned_order(new_oid)
                    replaced_ok = True
            if not replaced_ok:
                continue
            self.chase_tracker.record_chase_replacement(oid, new_oid, new_px, now_ts=now_ts)
            ev = {
                "symbol": lp_sym,
                "name": meta.name,
                "side": side_u,
                "qty": rem_qty,
                "old_price": old_px,
                "new_price": new_px,
                "attempt": next_att,
                "old_order_id": oid,
                "new_order_id": new_oid,
                "is_urgent_stop": is_stop,
            }
            append_audit_event("HF_ORDER_CHASE_REPLACED", ev)
            get_notifier().notify_order_chased(**ev)
            chased_events.append(ev)
        return chased_events

    def check_intraday_stops(self, fx_hkdcny: float, trade_date: str) -> List[OrderRecord]:
        from ah_quant.strategy.intraday_hf_t0 import compute_hf_chandelier_stops

        if not self._provider.is_market_open("HK"):
            return []
        ctx = self._trade_ctx()
        self._assert_paper_channel(ctx)
        holdings_map = self._get_sleeve_holdings_map(ctx)
        held_items = [(sym_s, tot_q, avail) for sym_s, (tot_q, avail, _c) in holdings_map.items() if tot_q > 0]
        if not held_items:
            return []
        active_sells_by_sym: Dict[str, list] = {}
        for o in self._fetch_sleeve_raw_orders(ctx):
            st = str(o.status).split(".")[-1]
            if st in ACTIVE_LP_ORDER_STATUSES and "Sell" in str(o.side):
                active_sells_by_sym.setdefault(str(o.symbol), []).append(o)

        hk_quotes = self.fetch_hk_quotes([s for s, _, _ in held_items])
        hf_stops = compute_hf_chandelier_stops(self._provider, allow_live_topup=True)
        triggered: List[OrderRecord] = []
        for lp_sym, tot_q, avail_q in held_items:
            stop_px = hf_stops.get(lp_sym, 0.0)
            q = hk_quotes.get(lp_sym)
            if not q or q.price <= 0 or stop_px <= 0 or q.price >= stop_px:
                continue
            existing_sells = active_sells_by_sym.get(lp_sym, [])
            if any("AHStop" in str(getattr(so, "remark", "") or "") for so in existing_sells):
                continue
            for so in existing_sells:
                ok_c, v_rem = self._cancel_and_confirm_terminal(ctx, str(so.order_id))
                if ok_c:
                    avail_q = min(tot_q, avail_q + v_rem)
            meta = HF_LP_SYMBOL_META[lp_sym]
            sell_q = (avail_q // meta.lot_size) * meta.lot_size
            if sell_q < meta.lot_size:
                continue
            rec = self.place_order(
                symbol=lp_sym,
                side="SELL",
                qty=sell_q,
                market_price=q.price,
                fx_hkdcny=fx_hkdcny,
                trade_date=trade_date,
                stop_price=stop_px,
                reason=f"[高频T+0止损] 现价 HK${q.price:.3f} < 小时吊灯止损 HK${stop_px:.3f}",
                is_market_open=True,
                bid1=q.bid1,
                ask1=q.ask1,
                is_urgent_stop=True,
            )
            append_audit_event("HF_INTRADAY_STOP_LOSS", {"order_id": rec.order_id, "symbol": lp_sym, "qty": sell_q, "trigger": q.price, "stop": stop_px})
            get_notifier().notify_stop_loss(
                symbol=lp_sym,
                name=meta.name,
                qty=sell_q,
                trigger_price=q.price,
                stop_line=stop_px,
                limit_price=rec.fill_price,
                account_label=self.broker_label,
            )
            triggered.append(rec)
        return triggered

    def sync_hf_target_weights(
        self,
        target_weights: Dict[str, float],
        stop_prices_hkd: Dict[str, float],
        fx_hkdcny: float,
        trade_date: str,
        cooldown_symbols: Optional[set[str]] = None,
        now_dt: Optional[dt.datetime] = None,
    ) -> List[OrderRecord]:
        """
        Execute intraday / pre-open target weights for Engine B (`HF_LP_SYMBOL_META`) on LongPort paper or
        dual-armed live account with isolated Sleeve B budget enforcement, HKEx POS/CAS auction protection,
        minimum economic order notional (HK$15 platform fee guard), zero-margin cash verification, and stop-gate filtering.
        """
        ctx = self._trade_ctx()
        self._assert_broker_channel(ctx)
        blocked = cooldown_symbols or set()
        cur_now = now_dt or self._now_fn()
        explicit_clock = now_dt is not None
        real_clock = explicit_clock or ("is_market_open" not in self._provider.__dict__)
        mkt_open = self._provider.is_market_open("HK", cur_now)
        in_open_buf = (self._provider.is_opening_stabilization_window("HK", cur_now) if real_clock else False) if mkt_open else False
        hkex_phase = (self._provider.get_hkex_session_phase(cur_now) if real_clock else "CLOSED") if not mkt_open else ("OPENING_BUFFER" if in_open_buf else "CONTINUOUS")

        if not mkt_open and hkex_phase in {"POS_MATCHING_FREEZE", "CAS_REF_FIXING", "CAS_INPUT", "CAS_NO_CANCEL"}:
            self.last_sync_has_deferred_buys = True
            append_audit_event(
                "HKEX_AUCTION_WINDOW_DEFERRED",
                {"engine": "EngineB", "session_phase": hkex_phase, "trade_date": trade_date},
                log_path=self.audit_log_path,
            )
            return []

        cancel_forbidden = (not mkt_open) and real_clock and self._provider.is_hkex_cancel_forbidden(cur_now)

        agg_w = {
            s: float(w)
            for s, w in target_weights.items()
            if s in HF_LP_SYMBOL_META and w > 0.01 and s not in blocked
        }
        holdings_map = self._get_sleeve_holdings_map(ctx)
        cur_qty: Dict[str, int] = {s: tot_q for s, (tot_q, _av, _c) in holdings_map.items() if tot_q > 0}
        avail_qty: Dict[str, int] = {s: av_q for s, (tot_q, av_q, _c) in holdings_map.items() if tot_q > 0}

        raw_hf = self._fetch_sleeve_raw_orders(ctx)
        active_orders = [o for o in raw_hf if str(o.status).split(".")[-1] in ACTIVE_LP_ORDER_STATUSES]
        open_order_syms = {str(o.symbol) for o in active_orders}
        self.budget_hkd = round(self.budget_cny / max(fx_hkdcny, 0.5), 2)

        all_syms = sorted(set(agg_w.keys()) | set(cur_qty.keys()) | open_order_syms)
        hk_quotes = self.fetch_hk_quotes(all_syms) if all_syms else {}
        hk_prices = {s: q.price for s, q in hk_quotes.items() if q.price > 0}

        for s in list(agg_w.keys()):
            px = hk_prices.get(s, 0.0)
            st_px = stop_prices_hkd.get(s, 0.0)
            if px > 0 and st_px > 0 and px < st_px:
                agg_w.pop(s, None)

        pending_buy_hkd = sum(
            max(0, int(float(o.quantity)) - int(float(getattr(o, "executed_quantity", 0) or 0))) * float(o.price or 0.0)
            for o in active_orders
            if "Buy" in str(o.side)
        )
        invested_hkd = sum(cur_qty.get(s, 0) * hk_prices.get(s, 0.0) for s in cur_qty)
        ledger = self._reconcile_hf_ledger(
            raw_hf_orders=raw_hf,
            positions_mv_hkd=invested_hkd,
            pending_buy_hkd=pending_buy_hkd,
            has_positions=bool(cur_qty),
            fx_hkdcny=fx_hkdcny,
            trade_date=trade_date,
        )
        eff_sleeve_hkd = float(ledger.get("working_cap_hkd", ledger["sleeve_equity_hkd"]))

        # Pre-open reconciliation: cancel superseded, over-budget, or materially weight-drifted `NotReported` BUY orders
        # (unless inside HKEx POS no-cancel window) while keeping accurate `NotReported` BUY orders untouched!
        if (not mkt_open) and (not cancel_forbidden):
            cap_hkd = max(eff_sleeve_hkd, self.budget_hkd) if self.dynamic_working_budget_cny is None else eff_sleeve_hkd
            over_budget_preopen = (not cur_qty and pending_buy_hkd > cap_hkd * 1.02)
            canceled_any_preopen = False
            for o in list(active_orders):
                if "Buy" not in str(o.side):
                    continue
                st = str(o.status).split(".")[-1]
                if st not in PREOPEN_UNREPORTED_STATUSES and not over_budget_preopen:
                    continue
                s = str(o.symbol)
                rem_q = max(0, int(float(o.quantity)) - int(float(getattr(o, "executed_quantity", 0) or 0)))
                ord_px = float(o.price or hk_prices.get(s, 0.0) or 0.0)
                cur_plus_ord_w = (cur_qty.get(s, 0) * hk_prices.get(s, ord_px) + rem_q * ord_px) / max(eff_sleeve_hkd, 1.0)
                tw_s = agg_w.get(s, 0.0)
                is_drifted = (s not in agg_w) or (abs(tw_s * 0.985 - cur_plus_ord_w) >= 0.088)
                if over_budget_preopen or is_drifted:
                    ctx.cancel_order(str(o.order_id))
                    open_order_syms.discard(s)
                    active_orders.remove(o)
                    canceled_any_preopen = True
            if canceled_any_preopen:
                pending_buy_hkd = sum(
                    max(0, int(float(o.quantity)) - int(float(getattr(o, "executed_quantity", 0) or 0))) * float(o.price or 0.0)
                    for o in active_orders
                    if "Buy" in str(o.side)
                )
                ledger = self._reconcile_hf_ledger(
                    raw_hf_orders=raw_hf,
                    positions_mv_hkd=invested_hkd,
                    pending_buy_hkd=pending_buy_hkd,
                    has_positions=bool(cur_qty),
                    fx_hkdcny=fx_hkdcny,
                    trade_date=trade_date,
                )
                eff_sleeve_hkd = float(ledger.get("working_cap_hkd", ledger["sleeve_equity_hkd"]))

        is_priority_recall = (
            self.dynamic_working_budget_cny is not None
            and (eff_sleeve_hkd <= 0.0 or invested_hkd > eff_sleeve_hkd * 1.02 + 500.0)
        )
        if eff_sleeve_hkd <= 0.0:
            agg_w = {}
        min_ord_hkd = min(15_000.0, max(6_000.0, eff_sleeve_hkd * 0.20)) if eff_sleeve_hkd > 0 else 0.0
        self.last_sync_has_deferred_buys = False

        submitted: List[OrderRecord] = []
        new_sells: List[OrderRecord] = []

        # 1. Process SELLs first (immediate T+0 priority recall bypasses deadband when Engine A reclaims budget!)
        for s in all_syms:
            if s in open_order_syms:
                continue
            held = cur_qty.get(s, 0)
            if held <= 0:
                continue
            q_obj = hk_quotes.get(s)
            px = q_obj.price if q_obj else 0.0
            if px <= 0:
                continue
            lot = HF_LP_SYMBOL_META[s].lot_size
            tw = agg_w.get(s, 0.0)
            cur_w = (held * px) / max(eff_sleeve_hkd, 1.0)
            if (not is_priority_recall) and tw > 0 and abs(tw - cur_w) < 0.11:
                continue
            tgt_q = (int((eff_sleeve_hkd * 0.985 * tw) // (px * lot)) * lot) if (tw > 0 and eff_sleeve_hkd > 0) else 0
            if held - tgt_q >= lot:
                sell_q = min(avail_qty.get(s, held), ((held - tgt_q) // lot) * lot)
                if sell_q >= lot:
                    sell_notional = sell_q * px
                    eff_min_sell = max(self.min_order_notional_hkd, min_ord_hkd) if self.min_order_notional_hkd > 0 else min_ord_hkd
                    is_econ_sell, sell_fee = self._is_economical_order(
                        "ETF", "SELL", sell_notional, min_notional_override=eff_min_sell
                    )
                    if (not is_priority_recall) and tw > 0.0 and (not is_econ_sell):
                        append_audit_event(
                            "UNECONOMICAL_ORDER_SKIPPED",
                            {
                                "engine": "EngineB",
                                "symbol": s,
                                "side": "SELL",
                                "qty": sell_q,
                                "notional_hkd": round(sell_notional, 2),
                                "est_fee_hkd": sell_fee.total_fee,
                                "reason": "HF partial trim below min economic notional",
                            },
                            log_path=self.audit_log_path,
                        )
                        continue
                    q_age_s = self._resolve_quote_age_seconds(q_obj, cur_now, explicit_now=explicit_clock)
                    sell_reason = (
                        "[资金协同] Engine A调仓优先收回闲置额度T+0减仓"
                        if is_priority_recall
                        else "[高频T+0] 3h轴线轮动平仓"
                    )
                    rec = self.place_order(
                        symbol=s,
                        side="SELL",
                        qty=sell_q,
                        market_price=px,
                        fx_hkdcny=fx_hkdcny,
                        trade_date=trade_date,
                        reason=sell_reason,
                        is_market_open=mkt_open,
                        bid1=q_obj.bid1 if q_obj else px,
                        ask1=q_obj.ask1 if q_obj else px,
                        quote_age_seconds=q_age_s,
                        now_dt=cur_now if explicit_clock else None,
                    )
                    open_order_syms.add(s)
                    new_sells.append(rec)
                    submitted.append(rec)

        # 2. Verify settled cash before submitting BUYs
        if mkt_open and new_sells:
            self._await_orders_fill(ctx, [r.order_id for r in new_sells], max_wait_seconds=self.sell_fill_wait_seconds)

        latest_raw = self._fetch_sleeve_raw_orders(ctx)
        latest_by_id = {str(o.order_id): o for o in latest_raw}
        still_active_sells = any(
            "Sell" in str(o.side) and str(o.status).split(".")[-1] in ACTIVE_LP_ORDER_STATUSES for o in latest_raw
        )
        holdings_map2 = self._get_sleeve_holdings_map(ctx)
        conf_qty: Dict[str, int] = {s: q_t for s, (q_t, _av, _c) in holdings_map2.items() if q_t > 0}
        for sr in new_sells:
            mo = latest_by_id.get(str(sr.order_id))
            if mo is None:
                continue
            st_s = str(mo.status).split(".")[-1]
            exec_q = int(float(getattr(mo, "executed_quantity", 0) or (sr.qty if st_s == "Filled" else 0)))
            if exec_q > 0:
                post_exec_cap = max(0, cur_qty.get(sr.symbol, 0) - exec_q)
                if conf_qty.get(sr.symbol, 0) > post_exec_cap:
                    conf_qty[sr.symbol] = post_exec_cap
                    if conf_qty[sr.symbol] == 0:
                        conf_qty.pop(sr.symbol, None)

        conf_mv_hkd = sum(conf_qty.get(s, 0) * hk_prices.get(s, 0.0) for s in conf_qty)
        ledger2 = self._reconcile_hf_ledger(
            raw_hf_orders=latest_raw,
            positions_mv_hkd=conf_mv_hkd,
            pending_buy_hkd=pending_buy_hkd,
            has_positions=bool(conf_qty),
            fx_hkdcny=fx_hkdcny,
            trade_date=trade_date,
        )
        live_zero_margin_hkd = self._get_zero_margin_spendable_hkd(ctx)
        eff_cap2_hkd = float(ledger2.get("working_cap_hkd", ledger2["sleeve_equity_hkd"]))
        settled_sleeve_free_hkd = max(0.0, eff_cap2_hkd - conf_mv_hkd - pending_buy_hkd)
        usable_cash_hkd = min(live_zero_margin_hkd, settled_sleeve_free_hkd)

        proposed_buys = []
        cur_sym_notional: Dict[str, float] = {s: conf_qty.get(s, 0) * hk_prices.get(s, 0.0) for s in conf_qty}
        cur_sec_notional: Dict[str, float] = {}
        for s, val in cur_sym_notional.items():
            cat = HF_LP_SYMBOL_META[s].category
            cur_sec_notional[cat] = cur_sec_notional.get(cat, 0.0) + val
        for o in active_orders:
            if "Buy" in str(o.side):
                s = str(o.symbol)
                rem_q = max(0, int(float(o.quantity)) - int(float(getattr(o, "executed_quantity", 0) or 0)))
                val_hkd = rem_q * float(o.price or 0.0)
                cur_sym_notional[s] = cur_sym_notional.get(s, 0.0) + val_hkd
                cat = HF_LP_SYMBOL_META[s].category
                cur_sec_notional[cat] = cur_sec_notional.get(cat, 0.0) + val_hkd

        for s, tw in sorted(agg_w.items(), key=lambda x: -x[1]):
            if s in open_order_syms or eff_sleeve_hkd <= 0:
                continue
            q_obj = hk_quotes.get(s)
            px = q_obj.price if q_obj else 0.0
            if px <= 0:
                continue
            held = conf_qty.get(s, 0)
            cur_w = (held * px) / max(eff_sleeve_hkd, 1.0)
            if held > 0 and abs(tw - cur_w) < 0.11:
                continue
            meta = HF_LP_SYMBOL_META[s]
            q_age_b = self._resolve_quote_age_seconds(q_obj, cur_now, explicit_now=explicit_clock)
            mlo_est = compute_marketable_limit_price(
                side="BUY",
                market="HK",
                asset_type="ETF",
                last_price=px,
                bid1=q_obj.bid1 if q_obj else px,
                ask1=q_obj.ask1 if q_obj else px,
                ref_price=px,
                is_market_open=mkt_open,
                quote_age_seconds=q_age_b,
                in_opening_buffer=in_open_buf,
            )
            order_px = mlo_est.limit_price
            tgt_q = int((eff_sleeve_hkd * 0.985 * tw) // (order_px * meta.lot_size)) * meta.lot_size
            delta_q = ((tgt_q - held) // meta.lot_size) * meta.lot_size
            if delta_q >= meta.lot_size:
                prop_notional = delta_q * order_px
                strat_min_buy = min(7_500.0, min_ord_hkd) if held == 0 else min_ord_hkd
                eff_min_buy = max(self.min_order_notional_hkd, strat_min_buy) if self.min_order_notional_hkd > 0 else 0.0
                is_econ_buy, buy_fee = self._is_economical_order(
                    "ETF", "BUY", prop_notional, min_notional_override=eff_min_buy
                )
                if not is_econ_buy:
                    append_audit_event(
                        "UNECONOMICAL_ORDER_SKIPPED",
                        {
                            "engine": "EngineB",
                            "symbol": s,
                            "side": "BUY",
                            "qty": delta_q,
                            "notional_hkd": round(prop_notional, 2),
                            "est_fee_hkd": buy_fee.total_fee,
                            "reason": "HF buy below min economic notional / HK$15 platform fee drag too high",
                        },
                        log_path=self.audit_log_path,
                    )
                    continue
                proposed_buys.append(
                    {
                        "lp_symbol": s,
                        "category": meta.category,
                        "price": order_px,
                        "raw_last": px,
                        "bid1": q_obj.bid1 if q_obj else px,
                        "ask1": q_obj.ask1 if q_obj else px,
                        "quote_age_seconds": q_age_b,
                        "lot_size": meta.lot_size,
                        "qty": delta_q,
                        "tw": tw,
                        "is_cash_anchor": False,
                    }
                )

        use_single_slot_cap = (self.dynamic_working_budget_cny is not None) or (eff_sleeve_hkd < 80_000.0)
        hf_guardian = PreTradeRiskGuardian(
            RiskLimits(
                max_single_weight=0.88 if use_single_slot_cap else 0.60,
                max_sector_weight=0.88 if use_single_slot_cap else 0.65,
                min_cash_reserve_ratio=0.02,
            )
        )
        raw_approved_buys = hf_guardian.enforce_sequential_cash_cap(
            proposed_buys,
            available_cash=usable_cash_hkd,
            total_equity=eff_sleeve_hkd,
            current_symbol_notional=cur_sym_notional,
            current_sector_notional=cur_sec_notional,
            daily_return_pct=float(ledger2["daily_return_pct"]),
            current_drawdown_pct=float(ledger2["max_drawdown_pct"]),
        )
        approved_buys = [
            it
            for it in raw_approved_buys
            if self._is_economical_order("ETF", "BUY", float(it["qty"]) * float(it["price"]))[0]
        ]
        approved_qty_by_sym = {it["lp_symbol"]: int(it["qty"]) for it in approved_buys}
        unfilled_hf_demand = any(
            int(t["qty"]) > approved_qty_by_sym.get(t["lp_symbol"], 0) for t in proposed_buys
        )
        if (still_active_sells and unfilled_hf_demand) or (
            unfilled_hf_demand and settled_sleeve_free_hkd > live_zero_margin_hkd + 100.0
        ):
            self.last_sync_has_deferred_buys = True

        for it in approved_buys:
            s = it["lp_symbol"]
            rec = self.place_order(
                symbol=s,
                side="BUY",
                qty=int(it["qty"]),
                market_price=float(it["raw_last"]),
                fx_hkdcny=fx_hkdcny,
                trade_date=trade_date,
                reason=f"AH-HF-T0涡轮信号({s}, 目标权重{it['tw']*100:.1f}%)",
                is_market_open=mkt_open,
                bid1=float(it["bid1"]),
                ask1=float(it["ask1"]),
                quote_age_seconds=it.get("quote_age_seconds"),
                now_dt=cur_now if explicit_clock else None,
            )
            append_audit_event(
                "HF_LONGPORT_ORDER_SUBMITTED",
                {"order_id": rec.order_id, "symbol": s, "qty": it["qty"], "limit_price_hkd": rec.fill_price},
                log_path=self.audit_log_path,
            )
            submitted.append(rec)

        if submitted:
            get_notifier().notify_orders_submitted(
                [r.to_dict() for r in submitted],
                account_label=self.broker_label,
                fx_hkdcny=fx_hkdcny,
            )
        return submitted


def make_longport_coop_sleeve_brokers(
    budget_cny: float = 200_000.0,
    runtime_dir: Optional[Path] = None,
) -> tuple[LongPortPaperBroker, LongPortHFT0PaperBroker]:
    """
    Construct the paired Engine A + Beta-Orthogonal Engine B brokers that share ONE single `¥200,000`
    cooperative wallet (`longport_coop_paper`) on LongPort's official `lb_papertrading` omnibus account.
    """
    r_dir = Path(runtime_dir) if runtime_dir is not None else (PROJECT_ROOT / "data" / "runtime")
    lp_coop_a = LongPortPaperBroker(
        budget_cny=budget_cny,
        sleeve_state_path=r_dir / "longport_coop_a_sleeve_state.json",
        chase_state_path=r_dir / "coop_a_order_chase_state.json",
        sleeve_tag="coop_a",
        order_ledger_only=True,
    )
    lp_coop_hf = LongPortHFT0PaperBroker(
        budget_cny=budget_cny,
        sleeve_state_path=r_dir / "longport_coop_hf_sleeve_state.json",
        chase_state_path=r_dir / "coop_hf_order_chase_state.json",
        sleeve_tag="coop_b",
        order_ledger_only=True,
    )
    return lp_coop_a, lp_coop_hf


def get_longport_coop_combined_view(
    lp_coop_a: LongPortPaperBroker,
    lp_coop_hf: LongPortHFT0PaperBroker,
    live_prices: Dict[str, float],
    fx_hkdcny: float,
) -> dict:
    """
    Assemble the unified Single-`¥200,000` Beta-Orthogonal Cooperative official LongPort account view
    (`initial_capital_cny == ¥200,000`, `total_equity_cny == ¥200,000 + PnL_CoopA + PnL_CoopB`).
    """
    s_ca = lp_coop_a.get_account_summary(live_prices, fx_hkdcny)
    s_cb = lp_coop_hf.get_account_summary(live_prices, fx_hkdcny)
    init_cny = round(s_ca.initial_capital_cny, 2)
    tot_pnl_cny = round(s_ca.total_pnl_cny + s_cb.total_pnl_cny, 2)
    tot_eq_cny = round(max(0.0, init_cny + tot_pnl_cny), 2)

    pos_ca = [p.to_dict() for p in lp_coop_a.get_positions(live_prices, fx_hkdcny, sleeve_equity_cny=max(tot_eq_cny, 1.0))]
    pos_cb = [p.to_dict() for p in lp_coop_hf.get_positions(live_prices, fx_hkdcny, sleeve_equity_cny=max(tot_eq_cny, 1.0))]
    positions = sorted(pos_ca + pos_cb, key=lambda x: float(x.get("market_value_cny", 0.0)), reverse=True)
    for p in positions:
        p["weight_pct"] = round((float(p["market_value_cny"]) / max(tot_eq_cny, 1.0)) * 100.0, 2)

    ord_ca = lp_coop_a.get_orders(fx_hkdcny=fx_hkdcny)
    ord_cb = lp_coop_hf.get_orders(fx_hkdcny=fx_hkdcny)
    orders = ord_ca + ord_cb
    orders.sort(
        key=lambda r: (
            0 if r.get("status") == "PENDING_OPEN" else (1 if r.get("status") == "FILLED" else 2),
            str(r.get("created_at", "")),
        )
    )

    pos_val_cny = round(sum(float(p["market_value_cny"]) for p in positions), 2)
    pending_buy_cny = round(
        sum(
            float(o.get("remaining_notional_cny", 0.0))
            if float(o.get("remaining_notional_cny", 0.0) or 0.0) > 0
            else abs(float(o.get("net_cash_delta_cny", 0.0)))
            for o in orders
            if o.get("status") == "PENDING_OPEN" and o.get("side") == "BUY"
        ),
        2,
    )
    free_cash_cny = round(max(0.0, tot_eq_cny - pos_val_cny - pending_buy_cny), 2)
    daily_pnl_cny = round(s_ca.daily_pnl_cny + s_cb.daily_pnl_cny, 2)
    prev_eq_cny = max(tot_eq_cny - daily_pnl_cny, 1.0)

    nav_ca = {r["trade_date"]: r for r in lp_coop_a.get_nav_history()}
    nav_cb = {r["trade_date"]: r for r in lp_coop_hf.get_nav_history()}
    all_d = sorted(set(nav_ca.keys()) | set(nav_cb.keys()))
    last_pnl_a = 0.0
    last_pnl_b = 0.0
    last_pos_a = 0.0
    last_pos_b = 0.0
    nav_history: List[dict] = []
    peak_eq = max(init_cny, 1.0)
    mdd_pct = 0.0

    for d in all_d:
        if d in nav_ca:
            last_pnl_a = float(nav_ca[d].get("total_equity_cny", init_cny)) - init_cny
            last_pos_a = float(nav_ca[d].get("positions_value_cny", 0.0))
        if d in nav_cb:
            last_pnl_b = float(nav_cb[d].get("total_equity_cny", s_cb.initial_capital_cny)) - s_cb.initial_capital_cny
            last_pos_b = float(nav_cb[d].get("positions_value_cny", 0.0))
        eq_d = round(max(0.0, init_cny + last_pnl_a + last_pnl_b), 2)
        pos_d = round(last_pos_a + last_pos_b, 2)
        cash_d = round(max(0.0, eq_d - pos_d), 2)
        ret_d = round((eq_d / max(init_cny, 1.0) - 1.0) * 100.0, 2)
        peak_eq = max(peak_eq, eq_d)
        mdd_pct = min(mdd_pct, (eq_d / peak_eq - 1.0) * 100.0)
        nav_history.append(
            {
                "trade_date": d,
                "cash_cny": cash_d,
                "positions_value_cny": pos_d,
                "total_equity_cny": eq_d,
                "total_return_pct": ret_d,
                "benchmark_return_pct": 0.0,
            }
        )

    peak_eq = max(peak_eq, tot_eq_cny)
    mdd_pct = round(min(mdd_pct, (tot_eq_cny / peak_eq - 1.0) * 100.0), 2)

    summary_dict = {
        "account_id": "longport_coop_paper",
        "broker_name": "长桥官方模拟盘 · 单20万跨频正交协同专户 (Engine A v2.2 + 闲置额度正交T+0优先收回 · lb_papertrading)",
        "as_of_time": s_ca.as_of_time,
        "initial_capital_cny": init_cny,
        "cash_cny": free_cash_cny,
        "positions_value_cny": pos_val_cny,
        "total_equity_cny": tot_eq_cny,
        "total_pnl_cny": tot_pnl_cny,
        "total_return_pct": round((tot_eq_cny / max(init_cny, 1.0) - 1.0) * 100.0, 2),
        "daily_pnl_cny": daily_pnl_cny,
        "daily_return_pct": round((daily_pnl_cny / prev_eq_cny) * 100.0, 2),
        "max_drawdown_pct": mdd_pct,
        "cumulative_fees_cny": round(s_ca.cumulative_fees_cny + s_cb.cumulative_fees_cny, 2),
        "fx_hkdcny": round(fx_hkdcny, 4),
        "position_count": len(positions),
        "pending_order_count": sum(1 for o in orders if o.get("status") == "PENDING_OPEN"),
    }
    return {
        "summary": summary_dict,
        "positions": positions,
        "orders": orders,
        "nav_history": nav_history,
    }
