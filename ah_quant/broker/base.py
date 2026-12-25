"""Abstract Broker Interfaces and Standardized Data Models for A+H Paper Trading."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional


@dataclass
class PositionRecord:
    symbol: str
    name: str
    market: str
    currency: str
    total_qty: int
    sellable_qty: int
    t1_frozen_qty: int
    avg_cost: float
    market_price: float
    fx_rate: float
    market_value_cny: float
    unrealized_pnl_cny: float
    unrealized_pnl_pct: float
    weight_pct: float
    stop_price: float
    last_buy_date: str

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class OrderRecord:
    order_id: str
    account_id: str
    trade_date: str
    created_at: str
    symbol: str
    name: str
    market: str
    currency: str
    side: str
    qty: int
    ref_price: float
    fill_price: float
    commission: float
    stamp_duty: float
    exchange_levy: float
    total_fee_cny: float
    fx_rate: float
    net_cash_delta_cny: float
    status: str  # "FILLED" | "PENDING_OPEN" | "REJECTED"
    reason: str

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class AccountSummary:
    account_id: str
    broker_name: str
    as_of_time: str
    initial_capital_cny: float
    cash_cny: float
    positions_value_cny: float
    total_equity_cny: float
    total_pnl_cny: float
    total_return_pct: float
    daily_pnl_cny: float
    daily_return_pct: float
    max_drawdown_pct: float
    cumulative_fees_cny: float
    fx_hkdcny: float
    position_count: int
    pending_order_count: int

    def to_dict(self) -> dict:
        return asdict(self)


class BasePaperBroker(ABC):
    @abstractmethod
    def get_account_summary(self, live_prices: Dict[str, float], fx_hkdcny: float) -> AccountSummary:
        raise NotImplementedError

    @abstractmethod
    def get_positions(self, live_prices: Dict[str, float], fx_hkdcny: float) -> List[PositionRecord]:
        raise NotImplementedError

    @abstractmethod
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
        is_market_open: bool = True,
    ) -> OrderRecord:
        raise NotImplementedError
