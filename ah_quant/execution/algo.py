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

from ah_quant.io_guard import FileLock, atomic_write_json, read_json_safe
from ah_quant.universe import get_exchange_tick_size, quantize_tick_price

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_CHASE_STATE_PATH = PROJECT_ROOT / "data" / "runtime" / "order_chase_state.json"
HK_TZ = dt.timezone(dt.timedelta(hours=8))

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
    spread_bps: float = 0.0
    wide_spread_guarded: bool = False
    stale_quote_guarded: bool = False
    auction_guarded: bool = False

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
    max_spread_pct: Optional[float] = None,
    quote_age_seconds: Optional[float] = None,
    max_quote_age_seconds: float = 90.0,
    in_opening_buffer: bool = False,
    session_phase: str = "",
) -> MarketableOrderQuote:
    """
    Compute an exchange-compliant Marketable Limit Order price crossing the L1 touch
    within a hard maximum slippage band, fortified with 4 live-microstructure guards:
    1. HKEx POS (`09:00-09:30`) / CAS (`16:00-16:10`) Auction Collar Guard (passive IEP/ref pricing,
       +-5% CAS collar, zero artificial aggressive crossing).
    2. Stale Quote Guard (`quote_age_seconds > max_quote_age_seconds`): disables aggressive spread
       crossing when L1 quote feed is delayed or stale, reverting to passive protected price.
    3. Wide Bid-Ask Spread Guard (`(ask1 - bid1) / mid > max_spread_pct`, default 1.2% normal /
       0.6% during 09:30:00-09:30:15 opening buffer / 2.5% urgent stop): falls back to passive
       midpoint / collar protection instead of crossing a 1.5%~2.0%+ liquidity vacuum.
    4. Hard Reference-Price Slippage Guard (`max_slippage_pct`, 1.2% normal / 4.0% urgent stop).
    """
    side_u = side.upper()
    mkt_u = market.upper()
    atype_u = asset_type.upper()
    base_last = max(float(last_price), 0.001)
    anchor = float(ref_price) if (ref_price and ref_price > 0) else base_last
    attempt = max(0, int(chase_attempt))
    phase_u = str(session_phase or "").strip().upper()

    if max_slippage_pct is None:
        max_slip = 0.040 if (is_urgent_stop and side_u == "SELL") else 0.012
    else:
        max_slip = max(0.001, float(max_slippage_pct))

    valid_book = (bid1 is not None and ask1 is not None and float(bid1) > 0 and float(ask1) >= float(bid1))
    mid_px = 0.5 * (float(bid1) + float(ask1)) if valid_book else base_last
    rel_spread = ((float(ask1) - float(bid1)) / mid_px) if (valid_book and mid_px > 0 and float(ask1) > float(bid1)) else 0.0
    spread_bps = round(rel_spread * 10000.0, 2)

    is_auction_phase = phase_u.startswith("POS_") or phase_u.startswith("CAS_")
    if is_auction_phase:
        # HKEx Pre-Opening (POS) or Closing Auction (CAS): passive equilibrium pricing within +-5% CAS collar
        auc_target = mid_px if (valid_book and abs(mid_px - anchor) / max(anchor, 1e-6) <= max_slip) else anchor
        if phase_u.startswith("CAS_"):
            cas_lo = anchor * 0.95
            cas_hi = anchor * 1.05
            auc_target = min(max(auc_target, cas_lo), cas_hi)
        q_px = quantize_tick_price(auc_target, mkt_u, atype_u, mode="nearest")
        t_sz = get_exchange_tick_size(q_px, mkt_u, atype_u)
        return MarketableOrderQuote(
            side=side_u,
            market=mkt_u,
            asset_type=atype_u,
            limit_price=q_px,
            tick_size=t_sz,
            touch_price=mid_px,
            ref_price=anchor,
            slippage_bound_price=q_px,
            chase_attempt=attempt,
            is_urgent_stop=is_urgent_stop,
            clamped_by_guard=True,
            spread_bps=spread_bps,
            wide_spread_guarded=False,
            stale_quote_guarded=False,
            auction_guarded=True,
        )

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
            spread_bps=spread_bps,
        )

    opening_buf_active = bool(in_opening_buffer or phase_u == "OPENING_BUFFER")
    if max_spread_pct is None:
        if is_urgent_stop and side_u == "SELL":
            eff_max_spread = 0.025
        elif opening_buf_active:
            eff_max_spread = 0.006
        else:
            eff_max_spread = 0.012
    else:
        eff_max_spread = max(0.0005, float(max_spread_pct))

    is_stale = bool(
        quote_age_seconds is not None
        and float(quote_age_seconds) > max(1.0, float(max_quote_age_seconds))
    )
    is_wide_spread = bool(valid_book and float(ask1) > float(bid1) and rel_spread > eff_max_spread + 1e-9)

    if side_u == "BUY":
        touch = float(ask1) if (ask1 and ask1 > 0) else base_last
        tick = get_exchange_tick_size(touch, mkt_u, atype_u)
        ceiling_q = quantize_tick_price(anchor * (1.0 + max_slip), mkt_u, atype_u, mode="floor")
        ceiling_q = max(ceiling_q, quantize_tick_price(anchor, mkt_u, atype_u, mode="nearest"))
        bound_px = ceiling_q

        if is_stale:
            passive_ref = min(anchor, mid_px) if valid_book else anchor
            final_px = min(ceiling_q, quantize_tick_price(passive_ref, mkt_u, atype_u, mode="floor"))
            clamped = True
        elif is_wide_spread:
            # Wide Bid-Ask Spread Guard: rest passively near midpoint instead of crossing bloated ask1!
            mid_step = mid_px + attempt * tick
            if float(ask1) - float(bid1) >= 2.0 * tick - 1e-9:
                mid_step = min(mid_step, float(ask1) - tick)
            cand = quantize_tick_price(mid_step, mkt_u, atype_u, mode="floor")
            if valid_book:
                cand = max(quantize_tick_price(float(bid1), mkt_u, atype_u, mode="ceil"), cand)
            final_px = min(cand, ceiling_q)
            clamped = True
        elif opening_buf_active and not is_urgent_stop and attempt == 0:
            # Opening 15s stabilization buffer: passive midpoint/touch without extra +15bps crossing
            open_ref = mid_px if (valid_book and float(ask1) > float(bid1)) else touch
            final_px = min(ceiling_q, quantize_tick_price(open_ref, mkt_u, atype_u, mode="floor"))
            clamped = True
        else:
            min_ticks_cross = (1 + attempt) * tick
            bps_cross = touch * (buffer_bps / 10000.0) + attempt * tick
            raw_target = touch + max(min_ticks_cross, bps_cross)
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
    else:  # SELL
        touch = float(bid1) if (bid1 and bid1 > 0) else base_last
        tick = get_exchange_tick_size(touch, mkt_u, atype_u)
        floor_q = quantize_tick_price(max(tick, anchor * (1.0 - max_slip)), mkt_u, atype_u, mode="ceil")
        floor_q = min(floor_q, quantize_tick_price(anchor, mkt_u, atype_u, mode="nearest"))
        bound_px = floor_q

        if is_stale:
            passive_ref = anchor if is_urgent_stop else (max(anchor, mid_px) if valid_book else anchor)
            final_px = max(floor_q, quantize_tick_price(max(tick, passive_ref), mkt_u, atype_u, mode="ceil"))
            clamped = True
        elif is_wide_spread:
            # Wide Bid-Ask Spread Guard: rest passively near midpoint instead of dumping into vacuum bid1!
            mid_step = max(tick, mid_px - attempt * tick)
            if not is_urgent_stop and (float(ask1) - float(bid1) >= 2.0 * tick - 1e-9):
                mid_step = max(mid_step, float(bid1) + tick)
            cand = quantize_tick_price(mid_step, mkt_u, atype_u, mode="ceil")
            if valid_book:
                cand = min(quantize_tick_price(float(ask1), mkt_u, atype_u, mode="floor"), cand)
            final_px = max(cand, floor_q)
            clamped = True
        elif opening_buf_active and not is_urgent_stop and attempt == 0:
            open_ref = mid_px if (valid_book and float(ask1) > float(bid1)) else touch
            final_px = max(floor_q, quantize_tick_price(max(tick, open_ref), mkt_u, atype_u, mode="ceil"))
            clamped = True
        else:
            step_mult = (3 + attempt * 2) if is_urgent_stop else (1 + attempt)
            min_ticks_cross = step_mult * tick
            bps_cross = touch * (buffer_bps / 10000.0) + attempt * tick
            raw_target = max(tick, touch - max(min_ticks_cross, bps_cross))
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
        spread_bps=spread_bps,
        wide_spread_guarded=is_wide_spread,
        stale_quote_guarded=is_stale,
        auction_guarded=False,
    )


class OrderChaseTracker:
    """
    Persistent state machine tracking unfilled active broker orders for 60-second
    cancel/replace marketable limit chasing.
    """

    def __init__(self, state_path: Optional[Path] = None):
        self.state_path = Path(state_path) if state_path else DEFAULT_CHASE_STATE_PATH
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock_path = self.state_path.with_suffix(self.state_path.suffix + ".lock")

    def _load(self) -> Dict[str, dict]:
        return read_json_safe(self.state_path, dict)

    def _save(self, data: Dict[str, dict]) -> None:
        # Prune entries older than 3 days to keep runtime JSON compact
        cutoff = time.time() - 3 * 86400
        cleaned = {k: v for k, v in data.items() if float(v.get("last_action_ts", 0)) >= cutoff}
        atomic_write_json(self.state_path, cleaned)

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
        qty: int = 0,
        trade_date: str = "",
    ) -> None:
        ts = float(now_ts) if now_ts is not None else time.time()
        with FileLock(self._lock_path):
            state = self._load()
            state[str(order_id)] = {
                "order_id": str(order_id),
                "symbol": symbol,
                "side": side.upper(),
                "asset_type": asset_type.upper(),
                "qty": int(qty),
                "trade_date": str(trade_date),
                "ref_price": float(ref_price),
                "submitted_price": float(submitted_price),
                "is_urgent_stop": bool(is_urgent_stop),
                "first_seen_ts": ts,
                "last_action_ts": ts,
                "attempts": int(attempts),
                "updated_at": dt.datetime.fromtimestamp(ts, tz=HK_TZ).isoformat(timespec="seconds"),
            }
            self._save(state)

    def get_recent_inflight_orders(self, max_age_seconds: float = 20.0, now_ts: Optional[float] = None) -> Dict[str, dict]:
        """Return orders submitted within `max_age_seconds` to guard against broker REST indexing lag."""
        ts = float(now_ts) if now_ts is not None else time.time()
        with FileLock(self._lock_path):
            state = self._load()
        out: Dict[str, dict] = {}
        for oid, item in state.items():
            age = ts - float(item.get("first_seen_ts", 0.0))
            if 0.0 <= age <= float(max_age_seconds):
                out[str(oid)] = dict(item)
        return out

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
        oid = str(order_id)
        with FileLock(self._lock_path):
            state = self._load()
            if oid in state:
                return state[oid]

            parsed_ts = ts
            if submitted_at_str:
                try:
                    raw_iso = submitted_at_str.strip().replace(" ", "T").replace("Z", "+00:00")
                    parsed_dt = dt.datetime.fromisoformat(raw_iso)
                    if parsed_dt.tzinfo is None:
                        parsed_dt = parsed_dt.replace(tzinfo=HK_TZ)
                    parsed_ts = parsed_dt.timestamp()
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
                "updated_at": dt.datetime.fromtimestamp(ts, tz=HK_TZ).isoformat(timespec="seconds"),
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
        with FileLock(self._lock_path):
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
                "updated_at": dt.datetime.fromtimestamp(ts, tz=HK_TZ).isoformat(timespec="seconds"),
            }
            if str(new_order_id) != str(old_order_id):
                state.pop(str(old_order_id), None)
            state[str(new_order_id)] = updated
            self._save(state)
            return updated
