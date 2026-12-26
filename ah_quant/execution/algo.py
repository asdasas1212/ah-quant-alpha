"""
Institutional Marketable Limit Order & 60-Second Unfilled Order Chase Algorithm.

Eliminates two classic automated trading failure modes:
1. Passive Limit Orders hanging unfilled when an opening gap or intraday stop-loss moves away.
2. Unprotected Market Orders suffering unbounded flash-crash / illiquidity slippage.

Mechanism:
- Quotes real-time Level-1 touch (`ask1` for BUY, `bid1` for SELL) + aggressive tick buffer
  quantized strictly to SSE/SZSE and HKEx Part A / Part B minimum spread tables.
- Enforces a hard slippage guard (`max_slippage_pct`, default 1.2% on entries, 4.0% on urgent
  stop-loss exits) relative to the signal reference price.
- Tracks live resting orders (`New`, `WaitToNew`, `Replaced`, `PartialFilled`) during continuous
  trading hours: if unfilled after `60s`, automatically steps aggression and replaces/cancels-and-resubmits
  up to `max_attempts` (3 for entries, 5 for urgent stop-loss exits). Never touches pre-open `NotReported` orders.
"""
from __future__ import annotations

import datetime as dt
import json
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, Optional

from ah_quant.universe import get_exchange_tick_size, quantize_tick_price

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_CHASE_STATE_PATH = PROJECT_ROOT / "data" / "runtime" / "order_chase_state.json"

# Only chase orders resting on the live exchange book during continuous auction.
# Never chase pre-open `NotReported` or in-flight `PendingReplace` / `WaitToReplace`.
CHASEABLE_LP_STATUSES = {
    "New",
    "WaitToNew",
    "Replaced",
    "PartialFilled",
}


@dataclass(frozen=True)
class MarketableOrderQuote:
    side: str
    market: str
    asset_type: str
    limit_price: float
    tick_size: float
    touch_price: float
    ref_price: float
    slippage_bound_price: float
    chase_attempt: int
    is_urgent_stop: bool
    clamped_by_guard: bool

    def to_dict(self) -> dict:
        return asdict(self)


def compute_marketable_limit_price(
    side: str,
    market: str,
    asset_type: str,
    last_price: float,
    bid1: float = 0.0,
    ask1: float = 0.0,
    ref_price: float = 0.0,
    is_market_open: bool = True,
    is_urgent_stop: bool = False,
    chase_attempt: int = 0,
    buffer_bps: float = 15.0,
    max_slippage_pct: Optional[float] = None,
) -> MarketableOrderQuote:
    """
    Compute an exchange-compliant Marketable Limit Order price crossing the L1 touch
    within a hard maximum slippage band.
    """
    side_u = side.upper()
    mkt_u = market.upper()
    atype_u = asset_type.upper()
    base_last = max(float(last_price), 0.001)
    anchor = float(ref_price) if (ref_price and ref_price > 0) else base_last
    attempt = max(0, int(chase_attempt))

    if max_slippage_pct is None:
        max_slip = 0.040 if (is_urgent_stop and side_u == "SELL") else 0.012
    else:
        max_slip = max(0.001, float(max_slippage_pct))

    # Pre-open / off-hours: submit clean tick-quantized reference price without pre-adding slippage
    if not is_market_open:
        q_px = quantize_tick_price(anchor, mkt_u, atype_u, mode="nearest")
        t_sz = get_exchange_tick_size(q_px, mkt_u, atype_u)
        return MarketableOrderQuote(
            side=side_u,
            market=mkt_u,
            asset_type=atype_u,
            limit_price=q_px,
            tick_size=t_sz,
            touch_price=base_last,
            ref_price=anchor,
            slippage_bound_price=q_px,
            chase_attempt=attempt,
            is_urgent_stop=is_urgent_stop,
            clamped_by_guard=False,
        )

    if side_u == "BUY":
        touch = float(ask1) if (ask1 and ask1 > 0) else base_last
        tick = get_exchange_tick_size(touch, mkt_u, atype_u)
        min_ticks_cross = (1 + attempt) * tick
        bps_cross = touch * (buffer_bps / 10000.0) + attempt * tick
        raw_target = touch + max(min_ticks_cross, bps_cross)
        raw_ceiling = max(anchor * (1.0 + max_slip), touch if attempt == 0 and touch <= anchor * (1.0 + max_slip) else 0.0)
        ceiling_q = quantize_tick_price(anchor * (1.0 + max_slip), mkt_u, atype_u, mode="floor")
        ceiling_q = max(ceiling_q, quantize_tick_price(anchor, mkt_u, atype_u, mode="nearest"))

        clamped = raw_target > ceiling_q + 1e-9
        if clamped:
            final_px = ceiling_q
        else:
            cand = quantize_tick_price(raw_target, mkt_u, atype_u, mode="ceil")
            if cand > ceiling_q + 1e-9:
                final_px = ceiling_q
                clamped = True
            else:
                final_px = cand
        bound_px = ceiling_q
    else:  # SELL
        touch = float(bid1) if (bid1 and bid1 > 0) else base_last
        tick = get_exchange_tick_size(touch, mkt_u, atype_u)
        step_mult = (3 + attempt * 2) if is_urgent_stop else (1 + attempt)
        min_ticks_cross = step_mult * tick
        bps_cross = touch * (buffer_bps / 10000.0) + attempt * tick
        raw_target = max(tick, touch - max(min_ticks_cross, bps_cross))
        floor_q = quantize_tick_price(max(tick, anchor * (1.0 - max_slip)), mkt_u, atype_u, mode="ceil")
        floor_q = min(floor_q, quantize_tick_price(anchor, mkt_u, atype_u, mode="nearest"))

        clamped = raw_target < floor_q - 1e-9
        if clamped:
            final_px = floor_q
        else:
            cand = quantize_tick_price(raw_target, mkt_u, atype_u, mode="floor")
            if cand < floor_q - 1e-9:
                final_px = floor_q
                clamped = True
            else:
                final_px = cand
        bound_px = floor_q

    final_tick = get_exchange_tick_size(final_px, mkt_u, atype_u)
    return MarketableOrderQuote(
        side=side_u,
        market=mkt_u,
        asset_type=atype_u,
        limit_price=final_px,
        tick_size=final_tick,
        touch_price=touch,
        ref_price=anchor,
        slippage_bound_price=bound_px,
        chase_attempt=attempt,
        is_urgent_stop=is_urgent_stop,
        clamped_by_guard=clamped,
    )


class OrderChaseTracker:
    """
    Persistent state machine tracking unfilled active broker orders for 60-second
    cancel/replace marketable limit chasing.
    """

    def __init__(self, state_path: Optional[Path] = None):
        self.state_path = Path(state_path) if state_path else DEFAULT_CHASE_STATE_PATH
        self.state_path.parent.mkdir(parents=True, exist_ok=True)

    def _load(self) -> Dict[str, dict]:
        if self.state_path.exists():
            try:
                return json.loads(self.state_path.read_text(encoding="utf-8"))
            except Exception:
                return {}
        return {}

    def _save(self, data: Dict[str, dict]) -> None:
        # Prune entries older than 3 days to keep runtime JSON compact
        cutoff = time.time() - 3 * 86400
        cleaned = {k: v for k, v in data.items() if float(v.get("last_action_ts", 0)) >= cutoff}
        self.state_path.write_text(json.dumps(cleaned, ensure_ascii=False, indent=2), encoding="utf-8")

    def register_order(
        self,
        order_id: str,
        symbol: str,
        side: str,
        asset_type: str,
        ref_price: float,
        submitted_price: float,
        is_urgent_stop: bool = False,
        now_ts: Optional[float] = None,
        attempts: int = 0,
    ) -> None:
        ts = float(now_ts) if now_ts is not None else time.time()
        state = self._load()
        state[str(order_id)] = {
            "order_id": str(order_id),
            "symbol": symbol,
            "side": side.upper(),
            "asset_type": asset_type.upper(),
            "ref_price": float(ref_price),
            "submitted_price": float(submitted_price),
            "is_urgent_stop": bool(is_urgent_stop),
            "first_seen_ts": ts,
            "last_action_ts": ts,
            "attempts": int(attempts),
            "updated_at": dt.datetime.fromtimestamp(ts).isoformat(timespec="seconds"),
        }
        self._save(state)

    def get_entry(
        self,
        order_id: str,
        symbol: str,
        side: str,
        asset_type: str,
        current_price: float,
        submitted_at_str: str = "",
        is_urgent_stop: bool = False,
        now_ts: Optional[float] = None,
    ) -> dict:
        ts = float(now_ts) if now_ts is not None else time.time()
        state = self._load()
        oid = str(order_id)
        if oid in state:
            return state[oid]

        parsed_ts = ts
        if submitted_at_str:
            try:
                clean_s = submitted_at_str[:19].replace(" ", "T")
                parsed_ts = dt.datetime.fromisoformat(clean_s).timestamp()
            except Exception:
                parsed_ts = ts

        entry = {
            "order_id": oid,
            "symbol": symbol,
            "side": side.upper(),
            "asset_type": asset_type.upper(),
            "ref_price": float(current_price),
            "submitted_price": float(current_price),
            "is_urgent_stop": bool(is_urgent_stop),
            "first_seen_ts": parsed_ts,
            "last_action_ts": parsed_ts,
            "attempts": 0,
            "updated_at": dt.datetime.fromtimestamp(ts).isoformat(timespec="seconds"),
        }
        state[oid] = entry
        self._save(state)
        return entry

    def should_chase(
        self,
        entry: dict,
        raw_status: str,
        now_ts: Optional[float] = None,
        timeout_seconds: float = 60.0,
        max_attempts: int = 3,
    ) -> bool:
        if raw_status not in CHASEABLE_LP_STATUSES:
            return False
        ts = float(now_ts) if now_ts is not None else time.time()
        attempts = int(entry.get("attempts", 0))
        cap = max(max_attempts, 5) if entry.get("is_urgent_stop") else max_attempts
        if attempts >= cap:
            return False
        elapsed = ts - float(entry.get("last_action_ts", ts))
        return elapsed >= float(timeout_seconds)

    def record_chase_replacement(
        self,
        old_order_id: str,
        new_order_id: str,
        new_price: float,
        now_ts: Optional[float] = None,
    ) -> dict:
        ts = float(now_ts) if now_ts is not None else time.time()
        state = self._load()
        base = dict(state.get(str(old_order_id), {}))
        new_attempts = int(base.get("attempts", 0)) + 1
        updated = {
            **base,
            "order_id": str(new_order_id),
            "parent_order_id": str(old_order_id),
            "submitted_price": float(new_price),
            "last_action_ts": ts,
            "attempts": new_attempts,
            "updated_at": dt.datetime.fromtimestamp(ts).isoformat(timespec="seconds"),
        }
        if str(new_order_id) != str(old_order_id):
            state.pop(str(old_order_id), None)
        state[str(new_order_id)] = updated
        self._save(state)
        return updated
