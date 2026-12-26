"""
Institutional SQLite-Backed Local A+H Paper Trading Broker.

Accurately simulates:
- A-Share (CN) T+1 Settlement Lock: shares purchased on `trade_date` are locked in
  `t1_frozen_qty` until `current_trade_date > buy_date`.
- Hong Kong (HK) T+0 Intraday Turnaround: shares purchased can be sold immediately.
- Board-lot validation (100 shares CN; 100/200/500/1000 shares HK).
- A-Share Limit-Up / Limit-Down (10% / 20%) execution guard.
- Full fee accounting: brokerage commission (with min fee), stamp duty (CN sell 5bps;
  HK both-side 10bps rounded up to HK$1; ETFs exempt), exchange levy, slippage, and HKD/CNY FX.
- Off-hours Order Queue (`PENDING_OPEN`): orders submitted when market is closed
  (e.g. Friday night / weekend) are persisted and automatically swept at next market open.
"""
from __future__ import annotations

import datetime as dt
import sqlite3
import uuid
from pathlib import Path
from typing import Dict, List, Optional

from ah_quant.broker.base import AccountSummary, BasePaperBroker, OrderRecord, PositionRecord
from ah_quant.universe import ASSET_BY_SYMBOL, EXTENDED_ASSET_BY_SYMBOL, compute_execution_fees

DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent.parent / "data" / "paper_trading.db"


class LocalPaperBroker(BasePaperBroker):
    def __init__(
        self,
        account_id: str = "live_paper",
        initial_capital_cny: float = 200_000.0,
        db_path: Optional[Path] = None,
    ):
        self.account_id = account_id
        self.initial_capital_cny = float(initial_capital_cny)
        self.db_path = Path(db_path) if db_path else DEFAULT_DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS accounts (
                    account_id TEXT PRIMARY KEY,
                    initial_capital_cny REAL NOT NULL,
                    cash_cny REAL NOT NULL,
                    cumulative_fees_cny REAL NOT NULL DEFAULT 0.0,
                    current_trade_date TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS positions (
                    account_id TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    total_qty INTEGER NOT NULL,
                    t1_frozen_qty INTEGER NOT NULL DEFAULT 0,
                    frozen_date TEXT NOT NULL DEFAULT '',
                    avg_cost REAL NOT NULL,
                    stop_price REAL NOT NULL DEFAULT 0.0,
                    last_buy_date TEXT NOT NULL DEFAULT '',
                    PRIMARY KEY (account_id, symbol)
                );

                CREATE TABLE IF NOT EXISTS orders (
                    order_id TEXT PRIMARY KEY,
                    account_id TEXT NOT NULL,
                    trade_date TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    name TEXT NOT NULL,
                    market TEXT NOT NULL,
                    currency TEXT NOT NULL,
                    side TEXT NOT NULL,
                    qty INTEGER NOT NULL,
                    ref_price REAL NOT NULL,
                    fill_price REAL NOT NULL,
                    commission REAL NOT NULL,
                    stamp_duty REAL NOT NULL,
                    exchange_levy REAL NOT NULL,
                    total_fee_cny REAL NOT NULL,
                    fx_rate REAL NOT NULL,
                    net_cash_delta_cny REAL NOT NULL,
                    stop_price REAL NOT NULL DEFAULT 0.0,
                    status TEXT NOT NULL,
                    reason TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS nav_history (
                    account_id TEXT NOT NULL,
                    trade_date TEXT NOT NULL,
                    cash_cny REAL NOT NULL,
                    positions_value_cny REAL NOT NULL,
                    total_equity_cny REAL NOT NULL,
                    total_return_pct REAL NOT NULL,
                    benchmark_return_pct REAL NOT NULL DEFAULT 0.0,
                    regime TEXT NOT NULL DEFAULT '',
                    PRIMARY KEY (account_id, trade_date)
                );
                """
            )
            cur = conn.execute("SELECT account_id FROM accounts WHERE account_id = ?", (self.account_id,))
            if cur.fetchone() is None:
                now_s = dt.datetime.now().isoformat(timespec="seconds")
                today_s = dt.date.today().isoformat()
                conn.execute(
                    """
                    INSERT INTO accounts (account_id, initial_capital_cny, cash_cny, cumulative_fees_cny, current_trade_date, created_at, updated_at)
                    VALUES (?, ?, ?, 0.0, ?, ?, ?)
                    """,
                    (self.account_id, self.initial_capital_cny, self.initial_capital_cny, today_s, now_s, now_s),
                )

    def reset_account(self, initial_capital_cny: Optional[float] = None, start_date: Optional[str] = None) -> None:
        cap = float(initial_capital_cny) if initial_capital_cny is not None else self.initial_capital_cny
        self.initial_capital_cny = cap
        now_s = dt.datetime.now().isoformat(timespec="seconds")
        d_s = start_date or dt.date.today().isoformat()
        with self._connect() as conn:
            conn.execute("DELETE FROM positions WHERE account_id = ?", (self.account_id,))
            conn.execute("DELETE FROM orders WHERE account_id = ?", (self.account_id,))
            conn.execute("DELETE FROM nav_history WHERE account_id = ?", (self.account_id,))
            conn.execute(
                """
                INSERT OR REPLACE INTO accounts
                (account_id, initial_capital_cny, cash_cny, cumulative_fees_cny, current_trade_date, created_at, updated_at)
                VALUES (?, ?, ?, 0.0, ?, ?, ?)
                """,
                (self.account_id, cap, cap, d_s, now_s, now_s),
            )

    def advance_trading_day(self, new_trade_date: str) -> None:
        """Advance settlement date: automatically unfreezes A-share T+1 shares bought on earlier dates."""
        with self._connect() as conn:
            conn.execute(
                "UPDATE accounts SET current_trade_date = ?, updated_at = ? WHERE account_id = ?",
                (new_trade_date, dt.datetime.now().isoformat(timespec="seconds"), self.account_id),
            )
            conn.execute(
                """
                UPDATE positions
                SET t1_frozen_qty = 0, frozen_date = ''
                WHERE account_id = ? AND frozen_date != '' AND frozen_date < ?
                """,
                (self.account_id, new_trade_date),
            )

    def ratchet_stop_prices(self, latest_stops: Dict[str, float]) -> None:
        """Ratchet trailing Chandelier stop prices upward (`MAX(stop_price, new_stop)`) across open positions."""
        if not latest_stops:
            return
        with self._connect() as conn:
            for sym, new_stop in latest_stops.items():
                if new_stop and new_stop > 0:
                    conn.execute(
                        """
                        UPDATE positions
                        SET stop_price = MAX(stop_price, ?)
                        WHERE account_id = ? AND symbol = ?
                        """,
                        (round(float(new_stop), 4), self.account_id, sym),
                    )

    def clear_pending_orders(self) -> None:
        with self._connect() as conn:
            conn.execute(
                "DELETE FROM orders WHERE account_id = ? AND status = 'PENDING_OPEN'",
                (self.account_id,),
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
        is_market_open: bool = True,
        timestamp_override: Optional[str] = None,
        allow_cash_scale_down: bool = False,
    ) -> OrderRecord:
        spec = EXTENDED_ASSET_BY_SYMBOL[symbol]
        side_u = side.upper()
        fx = fx_hkdcny if spec.currency == "HKD" else 1.0
        now_s = timestamp_override or dt.datetime.now().isoformat(timespec="seconds")
        oid = f"ORD-{trade_date.replace('-', '')}-{uuid.uuid4().hex[:8].upper()}"

        if qty <= 0 or qty % spec.lot_size != 0:
            return self._record_order(
                OrderRecord(
                    oid, self.account_id, trade_date, now_s, symbol, spec.name, spec.market, spec.currency,
                    side_u, qty, market_price, 0.0, 0.0, 0.0, 0.0, 0.0, fx, 0.0, "REJECTED",
                    f"委托股数 {qty} 非整手 ({spec.lot_size}股/手) 倍数",
                ),
                stop_price,
            )

        if queue_if_closed and not is_market_open:
            fee_est = compute_execution_fees(spec, side_u, market_price, qty)
            est_fee_cny = round(fee_est.total_fee * fx, 2)
            est_delta = (
                -round((fee_est.effective_price * qty + fee_est.total_fee) * fx, 2)
                if side_u == "BUY"
                else round((fee_est.effective_price * qty - fee_est.total_fee) * fx, 2)
            )
            return self._record_order(
                OrderRecord(
                    oid, self.account_id, trade_date, now_s, symbol, spec.name, spec.market, spec.currency,
                    side_u, qty, market_price, fee_est.effective_price, fee_est.commission, fee_est.stamp_duty,
                    fee_est.exchange_levy, est_fee_cny, fx, est_delta, "PENDING_OPEN", reason,
                ),
                stop_price,
            )

        # A-share Price Limit-Up / Limit-Down execution check (exact exchange 2-dec Stock / 3-dec ETF rounding)
        if spec.price_limit_pct is not None and prev_close and prev_close > 0:
            dec = 3 if spec.asset_type == "ETF" else 2
            lim_up = round(prev_close * (1.0 + spec.price_limit_pct) + 1e-9, dec)
            lim_dn = round(prev_close * (1.0 - spec.price_limit_pct) + 1e-9, dec)
            if side_u == "BUY" and market_price >= lim_up - 1e-6:
                return self._record_order(
                    OrderRecord(
                        oid, self.account_id, trade_date, now_s, symbol, spec.name, spec.market, spec.currency,
                        side_u, qty, market_price, 0.0, 0.0, 0.0, 0.0, 0.0, fx, 0.0, "REJECTED",
                        "A股涨停板封板无法买入",
                    ),
                    stop_price,
                )
            if side_u == "SELL" and market_price <= lim_dn + 1e-6:
                return self._record_order(
                    OrderRecord(
                        oid, self.account_id, trade_date, now_s, symbol, spec.name, spec.market, spec.currency,
                        side_u, qty, market_price, 0.0, 0.0, 0.0, 0.0, 0.0, fx, 0.0, "REJECTED",
                        "A股跌停板封板无法卖出",
                    ),
                    stop_price,
                )

        # Unfreeze any T+1 shares from strictly earlier dates before checking sellability
        self.advance_trading_day(trade_date)
        fee = compute_execution_fees(spec, side_u, market_price, qty)
        fee_cny = round(fee.total_fee * fx, 2)

        with self._connect() as conn:
            acc = conn.execute("SELECT cash_cny, cumulative_fees_cny FROM accounts WHERE account_id = ?", (self.account_id,)).fetchone()
            cash_cny = float(acc["cash_cny"])
            cum_fees = float(acc["cumulative_fees_cny"])
            pos = conn.execute(
                "SELECT total_qty, t1_frozen_qty, frozen_date, avg_cost, stop_price, last_buy_date FROM positions WHERE account_id = ? AND symbol = ?",
                (self.account_id, symbol),
            ).fetchone()

            if side_u == "BUY":
                gross_cost_cny = round((fee.effective_price * qty + fee.total_fee) * fx, 2)
                if gross_cost_cny > cash_cny + 1e-6 and allow_cash_scale_down:
                    # Sequential cash cap: scale down by integer board lots on mild opening gaps instead of 0-share rejection
                    max_lots = int((cash_cny / max(fx, 1e-6)) // max(fee.effective_price * spec.lot_size * 1.002, 1e-6))
                    while max_lots > 0:
                        cand_qty = max_lots * spec.lot_size
                        cand_fee = compute_execution_fees(spec, "BUY", market_price, cand_qty)
                        cand_cost = round((cand_fee.effective_price * cand_qty + cand_fee.total_fee) * fx, 2)
                        if cand_cost <= cash_cny + 1e-6:
                            qty = cand_qty
                            fee = cand_fee
                            fee_cny = round(fee.total_fee * fx, 2)
                            gross_cost_cny = cand_cost
                            break
                        max_lots -= 1

                if gross_cost_cny > cash_cny + 1e-6:
                    return self._record_order(
                        OrderRecord(
                            oid, self.account_id, trade_date, now_s, symbol, spec.name, spec.market, spec.currency,
                            side_u, qty, market_price, 0.0, 0.0, 0.0, 0.0, 0.0, fx, 0.0, "REJECTED",
                            f"可用资金不足 (需 ¥{gross_cost_cny:,.2f}, 可用 ¥{cash_cny:,.2f})",
                        ),
                        stop_price,
                    )

                old_qty = int(pos["total_qty"]) if pos else 0
                old_frozen = int(pos["t1_frozen_qty"]) if (pos and pos["frozen_date"] == trade_date) else 0
                old_cost = float(pos["avg_cost"]) if pos else 0.0
                new_qty = old_qty + qty
                new_avg_cost = ((old_qty * old_cost) + (qty * fee.effective_price + fee.total_fee)) / new_qty
                new_frozen = (old_frozen + qty) if spec.t_plus_one else 0
                frozen_dt = trade_date if spec.t_plus_one else ""

                conn.execute(
                    """
                    INSERT OR REPLACE INTO positions
                    (account_id, symbol, total_qty, t1_frozen_qty, frozen_date, avg_cost, stop_price, last_buy_date)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (self.account_id, symbol, new_qty, new_frozen, frozen_dt, round(new_avg_cost, 4), stop_price, trade_date),
                )
                conn.execute(
                    "UPDATE accounts SET cash_cny = ?, cumulative_fees_cny = ?, updated_at = ? WHERE account_id = ?",
                    (round(cash_cny - gross_cost_cny, 2), round(cum_fees + fee_cny, 2), now_s, self.account_id),
                )
                rec = OrderRecord(
                    oid, self.account_id, trade_date, now_s, symbol, spec.name, spec.market, spec.currency,
                    "BUY", qty, market_price, fee.effective_price, fee.commission, fee.stamp_duty,
                    fee.exchange_levy, fee_cny, fx, -gross_cost_cny, "FILLED", reason,
                )
            else:  # SELL
                old_qty = int(pos["total_qty"]) if pos else 0
                frozen_q = int(pos["t1_frozen_qty"]) if (pos and pos["frozen_date"] == trade_date) else 0
                sellable_q = max(0, old_qty - frozen_q)
                if qty > sellable_q:
                    msg = (
                        f"触发A股 T+1 交割限制: 总持仓 {old_qty}股, 今日买入冻结 {frozen_q}股, 可卖 {sellable_q}股"
                        if frozen_q > 0
                        else f"可卖持仓不足: 请求卖出 {qty}股, 当前可卖 {sellable_q}股"
                    )
                    return self._record_order(
                        OrderRecord(
                            oid, self.account_id, trade_date, now_s, symbol, spec.name, spec.market, spec.currency,
                            "SELL", qty, market_price, 0.0, 0.0, 0.0, 0.0, 0.0, fx, 0.0, "REJECTED", msg,
                        ),
                        stop_price,
                    )

                net_proceeds_cny = round((fee.effective_price * qty - fee.total_fee) * fx, 2)
                rem_qty = old_qty - qty
                if rem_qty == 0:
                    conn.execute("DELETE FROM positions WHERE account_id = ? AND symbol = ?", (self.account_id, symbol))
                else:
                    conn.execute(
                        "UPDATE positions SET total_qty = ? WHERE account_id = ? AND symbol = ?",
                        (rem_qty, self.account_id, symbol),
                    )
                conn.execute(
                    "UPDATE accounts SET cash_cny = ?, cumulative_fees_cny = ?, updated_at = ? WHERE account_id = ?",
                    (round(cash_cny + net_proceeds_cny, 2), round(cum_fees + fee_cny, 2), now_s, self.account_id),
                )
                rec = OrderRecord(
                    oid, self.account_id, trade_date, now_s, symbol, spec.name, spec.market, spec.currency,
                    "SELL", qty, market_price, fee.effective_price, fee.commission, fee.stamp_duty,
                    fee.exchange_levy, fee_cny, fx, net_proceeds_cny, "FILLED", reason,
                )

        return self._record_order(rec, stop_price)

    def sweep_pending_orders(
        self,
        live_prices: Dict[str, float],
        prev_closes: Dict[str, float],
        fx_hkdcny: float,
        trade_date: str,
        open_markets: set[str],
        live_quotes: Optional[Dict[str, object]] = None,
    ) -> List[OrderRecord]:
        """Execute queued `PENDING_OPEN` orders for markets that are now open using L1 touch marketable limit pricing."""
        from ah_quant.execution.algo import compute_marketable_limit_price

        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM orders
                WHERE account_id = ? AND status = 'PENDING_OPEN' AND trade_date <= ?
                ORDER BY CASE side WHEN 'SELL' THEN 0 ELSE 1 END, created_at ASC
                """,
                (self.account_id, trade_date),
            ).fetchall()

        executed: List[OrderRecord] = []
        has_unfilled_sell = False
        for row in rows:
            mkt = row["market"]
            if mkt not in open_markets:
                if row["side"] == "SELL":
                    has_unfilled_sell = True
                continue
            sym = row["symbol"]
            spec = EXTENDED_ASSET_BY_SYMBOL[sym]
            ref_px = float(row["ref_price"])
            px = live_prices.get(sym, ref_px)
            q_obj = live_quotes.get(sym) if live_quotes else None
            raw_b = float(getattr(q_obj, "bid1", 0.0)) if q_obj is not None else px
            raw_a = float(getattr(q_obj, "ask1", 0.0)) if q_obj is not None else px
            bid1 = raw_b if raw_b > 0 else px
            ask1 = raw_a if raw_a > 0 else px
            mlo = compute_marketable_limit_price(
                side=row["side"],
                market=spec.market,
                asset_type=spec.asset_type,
                last_price=px,
                bid1=bid1,
                ask1=ask1,
                ref_price=ref_px,
                is_market_open=True,
            )
            exec_touch_px = ask1 if row["side"] == "BUY" else bid1
            if (row["side"] == "BUY" and exec_touch_px > mlo.limit_price + 1e-6) or (
                row["side"] == "SELL" and exec_touch_px < mlo.limit_price - 1e-6
            ):
                if row["side"] == "SELL":
                    has_unfilled_sell = True
                # Update ref_price slightly toward market touch for next 30s cycle re-quote (local chase)
                stepped_ref = round(0.5 * ref_px + 0.5 * exec_touch_px, 4)
                with self._connect() as conn:
                    conn.execute("UPDATE orders SET ref_price = ? WHERE order_id = ?", (stepped_ref, row["order_id"]))
                continue

            if row["side"] == "BUY" and has_unfilled_sell:
                with self._connect() as conn:
                    cash_now = float(
                        conn.execute("SELECT cash_cny FROM accounts WHERE account_id = ?", (self.account_id,)).fetchone()["cash_cny"]
                    )
                fx_now = fx_hkdcny if spec.currency == "HKD" else 1.0
                if exec_touch_px * int(row["qty"]) * fx_now * 1.003 > cash_now:
                    # Defer BUY until pending SELL executes and releases cash!
                    continue

            with self._connect() as conn:
                cur = conn.execute(
                    "DELETE FROM orders WHERE order_id = ? AND status = 'PENDING_OPEN'",
                    (row["order_id"],),
                )
                if cur.rowcount == 0:
                    continue
            filled = self.place_order(
                symbol=sym,
                side=row["side"],
                qty=int(row["qty"]),
                market_price=exec_touch_px,
                fx_hkdcny=fx_hkdcny,
                trade_date=trade_date,
                prev_close=prev_closes.get(sym),
                stop_price=float(row["stop_price"]),
                reason=row["reason"],
                queue_if_closed=False,
                is_market_open=True,
                allow_cash_scale_down=(row["side"] == "BUY"),
            )
            if filled.side == "SELL" and filled.status != "FILLED":
                has_unfilled_sell = True
            executed.append(filled)
        return executed

    def _record_order(self, rec: OrderRecord, stop_price: float = 0.0) -> OrderRecord:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO orders
                (order_id, account_id, trade_date, created_at, symbol, name, market, currency, side, qty,
                 ref_price, fill_price, commission, stamp_duty, exchange_levy, total_fee_cny, fx_rate,
                 net_cash_delta_cny, stop_price, status, reason)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rec.order_id, rec.account_id, rec.trade_date, rec.created_at, rec.symbol, rec.name,
                    rec.market, rec.currency, rec.side, rec.qty, rec.ref_price, rec.fill_price,
                    rec.commission, rec.stamp_duty, rec.exchange_levy, rec.total_fee_cny, rec.fx_rate,
                    rec.net_cash_delta_cny, stop_price, rec.status, rec.reason,
                ),
            )
        return rec

    def record_nav_snapshot(
        self, trade_date: str, live_prices: Dict[str, float], fx_hkdcny: float, benchmark_return_pct: float = 0.0, regime: str = ""
    ) -> AccountSummary:
        summary = self.get_account_summary(live_prices, fx_hkdcny, as_of_date=trade_date)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO nav_history
                (account_id, trade_date, cash_cny, positions_value_cny, total_equity_cny, total_return_pct, benchmark_return_pct, regime)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    self.account_id,
                    trade_date,
                    summary.cash_cny,
                    summary.positions_value_cny,
                    summary.total_equity_cny,
                    summary.total_return_pct,
                    round(benchmark_return_pct, 2),
                    regime,
                ),
            )
        return self.get_account_summary(live_prices, fx_hkdcny, as_of_date=trade_date)

    def get_positions(
        self, live_prices: Dict[str, float], fx_hkdcny: float, as_of_date: Optional[str] = None
    ) -> List[PositionRecord]:
        with self._connect() as conn:
            acc = conn.execute("SELECT cash_cny, current_trade_date FROM accounts WHERE account_id = ?", (self.account_id,)).fetchone()
            cur_dt = as_of_date or str(acc["current_trade_date"])
            cash_cny = float(acc["cash_cny"])
            rows = conn.execute("SELECT * FROM positions WHERE account_id = ? ORDER BY symbol", (self.account_id,)).fetchall()

        temp = []
        tot_pos_cny = 0.0
        for r in rows:
            sym = r["symbol"]
            spec = EXTENDED_ASSET_BY_SYMBOL[sym]
            qty = int(r["total_qty"])
            if qty <= 0:
                continue
            frozen = int(r["t1_frozen_qty"]) if (spec.t_plus_one and r["frozen_date"] == cur_dt) else 0
            sellable = max(0, qty - frozen)
            avg_c = float(r["avg_cost"])
            mkt_px = float(live_prices.get(sym, avg_c))
            fx = fx_hkdcny if spec.currency == "HKD" else 1.0
            mv_cny = qty * mkt_px * fx
            cost_cny = qty * avg_c * fx
            pnl_cny = mv_cny - cost_cny
            pnl_pct = ((mkt_px / avg_c) - 1.0) * 100.0 if avg_c > 0 else 0.0
            tot_pos_cny += mv_cny
            temp.append((spec, qty, sellable, frozen, avg_c, mkt_px, fx, mv_cny, pnl_cny, pnl_pct, float(r["stop_price"]), r["last_buy_date"]))

        tot_eq = cash_cny + tot_pos_cny
        out: List[PositionRecord] = []
        for spec, qty, sellable, frozen, avg_c, mkt_px, fx, mv_cny, pnl_cny, pnl_pct, stop_p, buy_dt in temp:
            out.append(
                PositionRecord(
                    symbol=spec.symbol,
                    name=spec.name,
                    market=spec.market,
                    currency=spec.currency,
                    total_qty=qty,
                    sellable_qty=sellable,
                    t1_frozen_qty=frozen,
                    avg_cost=round(avg_c, 4),
                    market_price=round(mkt_px, 4),
                    fx_rate=round(fx, 4),
                    market_value_cny=round(mv_cny, 2),
                    unrealized_pnl_cny=round(pnl_cny, 2),
                    unrealized_pnl_pct=round(pnl_pct, 2),
                    weight_pct=round((mv_cny / tot_eq) * 100.0, 2) if tot_eq > 0 else 0.0,
                    stop_price=round(stop_p, 4),
                    last_buy_date=buy_dt,
                )
            )
        out.sort(key=lambda x: x.market_value_cny, reverse=True)
        return out

    def get_account_summary(
        self, live_prices: Dict[str, float], fx_hkdcny: float, as_of_date: Optional[str] = None
    ) -> AccountSummary:
        positions = self.get_positions(live_prices, fx_hkdcny, as_of_date=as_of_date)
        with self._connect() as conn:
            acc = conn.execute("SELECT * FROM accounts WHERE account_id = ?", (self.account_id,)).fetchone()
            nav_rows = conn.execute(
                "SELECT trade_date, total_equity_cny FROM nav_history WHERE account_id = ? ORDER BY trade_date ASC",
                (self.account_id,),
            ).fetchall()
            pending_cnt = conn.execute(
                "SELECT COUNT(*) AS cnt FROM orders WHERE account_id = ? AND status = 'PENDING_OPEN'",
                (self.account_id,),
            ).fetchone()["cnt"]

        init_cap = float(acc["initial_capital_cny"])
        cash_cny = round(float(acc["cash_cny"]), 2)
        pos_val = round(sum(p.market_value_cny for p in positions), 2)
        tot_eq = round(cash_cny + pos_val, 2)
        tot_pnl = round(tot_eq - init_cap, 2)
        tot_ret = round((tot_eq / init_cap - 1.0) * 100.0, 2) if init_cap > 0 else 0.0

        eq_series = [float(r["total_equity_cny"]) for r in nav_rows] + [tot_eq]
        peak = init_cap
        mdd = 0.0
        for v in eq_series:
            peak = max(peak, v)
            if peak > 0:
                mdd = min(mdd, (v / peak - 1.0) * 100.0)

        prev_eq = float(nav_rows[-2]["total_equity_cny"]) if len(nav_rows) >= 2 else (float(nav_rows[-1]["total_equity_cny"]) if len(nav_rows) == 1 else init_cap)
        if nav_rows and as_of_date and str(nav_rows[-1]["trade_date"]) != as_of_date:
            prev_eq = float(nav_rows[-1]["total_equity_cny"])
        daily_pnl = round(tot_eq - prev_eq, 2)
        daily_ret = round((tot_eq / prev_eq - 1.0) * 100.0, 2) if prev_eq > 0 else 0.0

        return AccountSummary(
            account_id=self.account_id,
            broker_name="Local Institutional A+H Paper Engine (T+1 / Stamp Duty / FX)",
            as_of_time=dt.datetime.now().isoformat(timespec="seconds"),
            initial_capital_cny=init_cap,
            cash_cny=cash_cny,
            positions_value_cny=pos_val,
            total_equity_cny=tot_eq,
            total_pnl_cny=tot_pnl,
            total_return_pct=tot_ret,
            daily_pnl_cny=daily_pnl,
            daily_return_pct=daily_ret,
            max_drawdown_pct=round(mdd, 2),
            cumulative_fees_cny=round(float(acc["cumulative_fees_cny"]), 2),
            fx_hkdcny=round(fx_hkdcny, 4),
            position_count=len(positions),
            pending_order_count=int(pending_cnt),
        )

    def get_orders(self, limit: int = 100, status: Optional[str] = None) -> List[dict]:
        with self._connect() as conn:
            if status:
                rows = conn.execute(
                    "SELECT * FROM orders WHERE account_id = ? AND status = ? ORDER BY trade_date DESC, created_at DESC LIMIT ?",
                    (self.account_id, status, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM orders WHERE account_id = ? ORDER BY CASE status WHEN 'PENDING_OPEN' THEN 0 ELSE 1 END, trade_date DESC, created_at DESC LIMIT ?",
                    (self.account_id, limit),
                ).fetchall()
        return [dict(r) for r in rows]

    def get_nav_history(self) -> List[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM nav_history WHERE account_id = ? ORDER BY trade_date ASC",
                (self.account_id,),
            ).fetchall()
        return [dict(r) for r in rows]
