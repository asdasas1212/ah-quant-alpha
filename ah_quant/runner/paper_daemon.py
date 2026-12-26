"""
A+H Paper Trading Daemon, Walk-Forward Shadow Account Builder & Saturday Replay Sandbox.

Responsibilities:
1. `bootstrap_walkforward_account`: Replays the most recent 90 trading sessions causally
   through `LocalPaperBroker("walkforward_90d")` so full realistic paper positions, fills,
   fee deductions, and equity curve are immediately inspectable even on weekends/holidays.
2. `sync_live_paper_account`: Maintains `LocalPaperBroker("live_paper")`:
   - During CN/HK trading hours: sweeps queued `PENDING_OPEN` orders at live L1 prices,
     monitors intraday Chandelier ATR stop-losses every 30s, and updates daily NAV snapshots.
   - Outside trading hours (nights/weekends/holidays): computes closing multi-factor signals
     and queues exact integer-lot `PENDING_OPEN` orders for the next market open.
3. `InteractiveReplaySession`: Powers the Web Dashboard's interactive market replay sandbox
   (`LocalPaperBroker("sandbox_replay")`) for bar-by-bar live matching simulation on weekends.
"""
from __future__ import annotations

import datetime as dt
import json
import time
from pathlib import Path
from typing import Dict, Optional

import pandas as pd

from ah_quant.broker.local_paper import LocalPaperBroker
from ah_quant.broker.longport_adapter import LP_CASH_ANCHOR_SYMBOL, LongPortPaperBroker, resolve_lp_instrument
from ah_quant.data.market_data import MarketDataProvider
from ah_quant.notify.feishu import get_notifier
from ah_quant.strategy.structural_alpha import AHStructuralAlphaStrategy, StrategyConfig
from ah_quant.universe import ASSET_BY_SYMBOL, DEFENSIVE_BOND_SYMBOL

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
RUNTIME_DIR = PROJECT_ROOT / "data" / "runtime"
RUNTIME_DIR.mkdir(parents=True, exist_ok=True)


def load_app_config() -> dict:
    cfg_path = PROJECT_ROOT / "config" / "default_config.json"
    if cfg_path.exists():
        with open(cfg_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


class PaperTradingDaemon:
    def __init__(self, db_path: Optional[Path] = None):
        self.app_cfg = load_app_config()
        sp = self.app_cfg.get("strategy_params", {})
        self.strat_cfg = StrategyConfig(
            top_k=sp.get("top_k", 4),
            max_per_category=sp.get("max_per_category", 2),
            rebalance_interval_days=sp.get("rebalance_interval_days", 5),
            rebalance_band=sp.get("rebalance_band", 0.04),
            target_annual_vol=sp.get("target_annual_vol", 0.18),
            max_single_weight=sp.get("max_single_weight", 0.30),
            atr_stop_multiplier=sp.get("atr_stop_multiplier", 3.0),
            max_entry_rsi=sp.get("max_entry_rsi", 82.0),
            cooldown_days=sp.get("cooldown_days", 5),
        )
        self.initial_capital = float(self.app_cfg.get("initial_capital_cny", 200_000.0))
        self.provider = MarketDataProvider()
        self.strategy = AHStructuralAlphaStrategy(self.strat_cfg)
        self.live_broker = LocalPaperBroker("live_paper", self.initial_capital, db_path=db_path)
        self.wf_broker = LocalPaperBroker("walkforward_90d", self.initial_capital, db_path=db_path)
        self.lp_broker = LongPortPaperBroker(float(self.app_cfg.get("longport_budget_cny", self.initial_capital)))
        self.notifier = get_notifier()
        self.heartbeat_path = RUNTIME_DIR / "daemon_heartbeat.json"
        self.daemon_state_path = RUNTIME_DIR / "daemon_state.json"

    def _load_daemon_state(self) -> dict:
        if self.daemon_state_path.exists():
            try:
                return json.loads(self.daemon_state_path.read_text(encoding="utf-8"))
            except Exception:
                pass
        return {
            "last_lp_rebalance_date": "",
            "last_lp_signal_date": "",
            "lp_stop_cooldown": {},
            "local_stop_cooldown": {},
        }

    def _save_daemon_state(self, state: dict) -> None:
        self.daemon_state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")

    def bootstrap_walkforward_account(self, lookback_sessions: int = 90, force: bool = False) -> dict:
        """
        Populate `walkforward_90d` by executing causal day-by-day close-signal -> next-open
        orders through `LocalPaperBroker` over the last `lookback_sessions` trading days.
        """
        existing_nav = self.wf_broker.get_nav_history()
        open_df, high_df, low_df, close_df, _vol_df, traded_df = self.provider.load_universe_panels("2023-01-01")
        fx = self.provider.fetch_fx_hkdcny()

        last_bar_dt = str(close_df.index[-1].date())
        if existing_nav and not force and existing_nav[-1]["trade_date"] >= last_bar_dt:
            return self.wf_broker.get_account_summary(
                {s: float(close_df.iloc[-1][s]) for s in close_df.columns}, fx
            ).to_dict()

        start_idx = max(70, len(close_df) - lookback_sessions)
        start_date_str = str(close_df.index[start_idx].date())
        self.wf_broker.reset_account(self.initial_capital, start_date=start_date_str)

        # Benchmark normalization anchor (50% 510300.SH + 50% 02800.HK)
        bm_cn_0 = float(close_df.iloc[start_idx]["510300.SH"])
        bm_hk_0 = float(close_df.iloc[start_idx]["02800.HK"])

        pending_plan = None
        for idx in range(start_idx, len(close_df)):
            dt_ts = close_df.index[idx]
            d_str = str(dt_ts.date())
            self.wf_broker.advance_trading_day(d_str)

            # 1. Execute yesterday's causal rebalance plan at TODAY's OPEN
            if pending_plan is not None:
                for leg in pending_plan.orders:
                    if not bool(traded_df.at[dt_ts, leg.symbol]):
                        continue
                    open_px = float(open_df.at[dt_ts, leg.symbol])
                    prev_c = float(close_df.iloc[idx - 1][leg.symbol]) if idx > 0 else open_px
                    self.wf_broker.place_order(
                        symbol=leg.symbol,
                        side=leg.side,
                        qty=abs(leg.delta_qty),
                        market_price=open_px,
                        fx_hkdcny=fx,
                        trade_date=d_str,
                        prev_close=prev_c,
                        stop_price=leg.stop_price,
                        reason=leg.reason,
                        timestamp_override=f"{d_str}T09:30:05",
                    )
                pending_plan = None

            # 2. Mark-to-market at TODAY's CLOSE
            close_prices = {s: float(close_df.at[dt_ts, s]) for s in close_df.columns}
            bm_ret = (
                0.5 * (close_prices["510300.SH"] / bm_cn_0 - 1.0)
                + 0.5 * (close_prices["02800.HK"] / bm_hk_0 - 1.0)
            ) * 100.0

            positions = self.wf_broker.get_positions(close_prices, fx, as_of_date=d_str)
            cur_pos_map = {p.symbol: p.total_qty for p in positions}
            # At tomorrow's open, all currently held shares will be T+1 unfrozen & sellable!
            next_day_sellable = dict(cur_pos_map)

            # Check if any held position breached its Chandelier stop today OR scheduled rebalance day
            stop_breached = any(
                p.symbol != DEFENSIVE_BOND_SYMBOL and p.stop_price > 0 and close_prices[p.symbol] < p.stop_price
                for p in positions
            )
            step_offset = idx - start_idx
            should_rebalance = (
                (step_offset == 0)
                or (step_offset % self.strat_cfg.rebalance_interval_days == 0)
                or stop_breached
                or (idx == len(close_df) - 1)
            )

            regime_label = "STRUCTURAL_ROTATION"
            if should_rebalance:
                sub_h = high_df.iloc[: idx + 1]
                sub_l = low_df.iloc[: idx + 1]
                sub_c = close_df.iloc[: idx + 1]
                summary_now = self.wf_broker.get_account_summary(close_prices, fx, as_of_date=d_str)
                plan = self.strategy.build_live_rebalance_plan(
                    sub_h,
                    sub_l,
                    sub_c,
                    live_prices=close_prices,
                    current_positions=cur_pos_map,
                    available_sellable_qty=next_day_sellable,
                    portfolio_equity_cny=summary_now.total_equity_cny,
                    fx_hkdcny=fx,
                )
                regime_label = plan.market_regime
                if idx < len(close_df) - 1:
                    pending_plan = plan
                else:
                    # Latest trading day close: queue orders as PENDING_OPEN for next trading session!
                    self.wf_broker.clear_pending_orders()
                    next_open_dt = self.provider.next_trading_day_str(dt_ts.date(), "CN")
                    for leg in plan.orders:
                        self.wf_broker.place_order(
                            symbol=leg.symbol,
                            side=leg.side,
                            qty=abs(leg.delta_qty),
                            market_price=leg.ref_price,
                            fx_hkdcny=fx,
                            trade_date=next_open_dt,
                            stop_price=leg.stop_price,
                            reason=f"[下个交易日开盘预埋单] {leg.reason}",
                            queue_if_closed=True,
                            is_market_open=False,
                        )

            self.wf_broker.record_nav_snapshot(
                trade_date=d_str,
                live_prices=close_prices,
                fx_hkdcny=fx,
                benchmark_return_pct=bm_ret,
                regime=regime_label,
            )

        return self.wf_broker.get_account_summary(
            {s: float(close_df.iloc[-1][s]) for s in close_df.columns}, fx
        ).to_dict()

    def sync_live_paper_account(self) -> dict:
        """
        Run one live paper-trading daemon cycle on `live_paper`:
        - Fetches live CN & HK Level-1 quotes and live HKD/CNY FX rate
        - Sweeps `PENDING_OPEN` orders when CN/HK exchanges open
        - Evaluates intraday Chandelier stop-losses during market hours
        - Generates / refreshes `PENDING_OPEN` order book for next session when markets are closed
        """
        now_dt = dt.datetime.now()
        today_s = now_dt.date().isoformat()
        cn_open = self.provider.is_market_open("CN", now_dt)
        hk_open = self.provider.is_market_open("HK", now_dt)
        open_markets = {m for m, is_o in (("CN", cn_open), ("HK", hk_open)) if is_o}

        fx = self.provider.fetch_fx_hkdcny()
        quotes = self.provider.fetch_live_quotes()
        live_prices = {s: q.price for s, q in quotes.items() if q.price > 0}
        prev_closes = {s: q.prev_close for s, q in quotes.items() if q.prev_close > 0}

        open_df, high_df, low_df, close_df, _vol_df, _traded_df = self.provider.load_universe_panels("2023-01-01")
        for s in close_df.columns:
            if s not in live_prices:
                live_prices[s] = float(close_df.iloc[-1][s])

        swept_orders = []
        d_state = self._load_daemon_state()
        cooldown_exp = (now_dt.date() + dt.timedelta(days=max(7, self.strat_cfg.cooldown_days + 2))).isoformat()

        if open_markets:
            self.live_broker.advance_trading_day(today_s)
            swept_orders = [
                o.to_dict()
                for o in self.live_broker.sweep_pending_orders(
                    live_prices, prev_closes, fx, today_s, open_markets, live_quotes=quotes
                )
            ]
            if swept_orders and self.app_cfg.get("broker_mode") != "longport":
                self.notifier.detect_and_notify_fills(swept_orders, "本地20万A+H仿真账本")

            # Intraday Chandelier ATR Stop-Loss guard on open markets
            positions = self.live_broker.get_positions(live_prices, fx, as_of_date=today_s)
            for p in positions:
                if p.market in open_markets and p.symbol != DEFENSIVE_BOND_SYMBOL and p.sellable_qty > 0:
                    if p.stop_price > 0 and live_prices[p.symbol] < p.stop_price:
                        spec = ASSET_BY_SYMBOL[p.symbol]
                        sell_q = (p.sellable_qty // spec.lot_size) * spec.lot_size
                        if sell_q > 0:
                            q_obj = quotes.get(p.symbol)
                            exec_px = float(q_obj.bid1) if (q_obj and q_obj.bid1 > 0) else live_prices[p.symbol]
                            stop_rec = self.live_broker.place_order(
                                symbol=p.symbol,
                                side="SELL",
                                qty=sell_q,
                                market_price=exec_px,
                                fx_hkdcny=fx,
                                trade_date=today_s,
                                prev_close=prev_closes.get(p.symbol),
                                stop_price=p.stop_price,
                                reason=f"盘中触发ATR吊灯风控止损 (现价 {live_prices[p.symbol]} < 止损线 {p.stop_price})",
                            )
                            d_state.setdefault("local_stop_cooldown", {})[p.symbol] = cooldown_exp
                            if self.app_cfg.get("broker_mode") != "longport":
                                self.notifier.notify_stop_loss(
                                    symbol=p.symbol,
                                    name=spec.name,
                                    qty=sell_q,
                                    trigger_price=live_prices[p.symbol],
                                    stop_line=p.stop_price,
                                    limit_price=stop_rec.fill_price,
                                    account_label="本地20万A+H仿真账本",
                                )

        positions = self.live_broker.get_positions(live_prices, fx)
        summary = self.live_broker.get_account_summary(live_prices, fx)
        # Auto-reset empty pre-open local account if configured principal changed (e.g. 100w -> 20w)
        if not positions and abs(summary.initial_capital_cny - self.initial_capital) > 1.0:
            self.live_broker.reset_account(self.initial_capital)
            summary = self.live_broker.get_account_summary(live_prices, fx)
        cur_pos_map = {p.symbol: p.total_qty for p in positions}
        # For next-session queued orders, all current holdings will be T+1 settled by next trading day
        sellable_map = {p.symbol: (p.sellable_qty if open_markets else p.total_qty) for p in positions}

        plan = self.strategy.build_live_rebalance_plan(
            high_df,
            low_df,
            close_df,
            live_prices=live_prices,
            current_positions=cur_pos_map,
            available_sellable_qty=sellable_map,
            portfolio_equity_cny=summary.total_equity_cny,
            fx_hkdcny=fx,
        )

        # If markets are closed and account has no positions yet (or needs next-open rebalance),
        # persist exact next-session `PENDING_OPEN` order book so user can review & auto-execute at next 09:30!
        if not open_markets:
            self.live_broker.clear_pending_orders()
            for leg in plan.orders:
                next_session_dt = self.provider.next_trading_day_str(now_dt.date(), leg.market)
                self.live_broker.place_order(
                    symbol=leg.symbol,
                    side=leg.side,
                    qty=abs(leg.delta_qty),
                    market_price=leg.ref_price,
                    fx_hkdcny=fx,
                    trade_date=next_session_dt,
                    stop_price=leg.stop_price,
                    reason=f"[预约 {next_session_dt} 09:30 开盘对手价委托] {leg.reason}",
                    queue_if_closed=True,
                    is_market_open=False,
                )
            self.live_broker.record_nav_snapshot(
                trade_date=str(close_df.index[-1].date()),
                live_prices=live_prices,
                fx_hkdcny=fx,
                benchmark_return_pct=0.0,
                regime=plan.market_regime,
            )
        else:
            self.live_broker.record_nav_snapshot(
                trade_date=today_s,
                live_prices=live_prices,
                fx_hkdcny=fx,
                benchmark_return_pct=0.0,
                regime=plan.market_regime,
            )

        lp_submitted = []
        lp_chased = []
        lp_stopped = []
        if self.app_cfg.get("broker_mode") == "longport" and self.lp_broker.is_configured():
            try:
                # 1. Detect newly filled LongPort orders & push instant Feishu mobile report
                lp_orders_now = self.lp_broker.get_orders(fx_hkdcny=fx)
                self.notifier.detect_and_notify_fills(lp_orders_now, "长桥官方模拟盘 (lb_papertrading)")

                # 2. During HKEx continuous trading hours: chase >60s unfilled orders & guard ATR trailing stops
                if hk_open:
                    lp_chased = self.lp_broker.chase_stale_orders(timeout_seconds=60.0, max_attempts=3)
                    lp_stop_recs = self.lp_broker.check_intraday_stops(fx_hkdcny=fx, trade_date=today_s)
                    for sr in lp_stop_recs:
                        d_state.setdefault("lp_stop_cooldown", {})[sr.symbol] = cooldown_exp
                        lp_stopped.append(sr.to_dict())

                # 3. Prune expired stop-loss cooldowns
                active_lp_cooldowns = {
                    sym for sym, exp_dt in d_state.get("lp_stop_cooldown", {}).items() if exp_dt >= today_s
                }
                d_state["lp_stop_cooldown"] = {
                    sym: exp_dt for sym, exp_dt in d_state.get("lp_stop_cooldown", {}).items() if exp_dt >= today_s
                }

                # 4. Determine whether scheduled multi-factor rebalance or bootstrap sync should execute
                lp_positions_now = self.lp_broker.get_positions(live_prices, fx)
                lp_summary_now = self.lp_broker.get_account_summary(live_prices, fx)
                has_active_lp_orders = any(o["status"] == "PENDING_OPEN" for o in lp_orders_now)

                last_reb_dt = str(d_state.get("last_lp_rebalance_date", "") or "")
                if lp_positions_now and not last_reb_dt:
                    # Anchor rebalance clock once initial opening orders fill
                    last_reb_dt = today_s
                    d_state["last_lp_rebalance_date"] = last_reb_dt

                sessions_elapsed = 999
                if last_reb_dt:
                    sessions_elapsed = int((close_df.index > pd.Timestamp(last_reb_dt)).sum())
                    if hk_open and today_s > last_reb_dt and str(close_df.index[-1].date()) < today_s:
                        sessions_elapsed += 1

                is_uninvested_bootstrap = (len(lp_positions_now) == 0 and not has_active_lp_orders)
                is_scheduled_rebalance = (
                    len(lp_positions_now) > 0 and sessions_elapsed >= self.strat_cfg.rebalance_interval_days
                )
                pending_buy_cny = sum(
                    abs(float(o["net_cash_delta_cny"]))
                    for o in lp_orders_now
                    if o["status"] == "PENDING_OPEN" and o["side"] == "BUY"
                )
                needs_budget_resize = (not lp_positions_now and pending_buy_cny > self.lp_broker.budget_cny * 1.03)

                if is_uninvested_bootstrap or is_scheduled_rebalance or bool(lp_stopped) or needs_budget_resize:
                    lp_plan = self.strategy.build_live_rebalance_plan(
                        high_df,
                        low_df,
                        close_df,
                        live_prices=live_prices,
                        current_positions={},
                        available_sellable_qty={},
                        portfolio_equity_cny=lp_summary_now.total_equity_cny,
                        fx_hkdcny=fx,
                        ignore_cn_lot_cap=True,
                    )
                    lp_submitted = [
                        r.to_dict()
                        for r in self.lp_broker.sync_target_weights(
                            lp_plan.target_weights,
                            fx,
                            today_s,
                            cooldown_lp_symbols=active_lp_cooldowns,
                        )
                    ]
                    if is_scheduled_rebalance and lp_submitted:
                        d_state["last_lp_rebalance_date"] = today_s
                    d_state["last_lp_signal_date"] = lp_plan.signal_date
            except Exception as lp_exc:
                lp_submitted = [{"error": str(lp_exc)}]
                self.notifier.notify_system_alert(str(lp_exc), "长桥OpenAPI同步异常")

        self._save_daemon_state(d_state)

        status_payload = {
            "daemon_status": "RUNNING",
            "broker_mode": self.app_cfg.get("broker_mode", "local_paper"),
            "last_heartbeat": now_dt.isoformat(timespec="seconds"),
            "cn_market_open": cn_open,
            "hk_market_open": hk_open,
            "next_hk_open": self.provider.next_market_open_iso("HK", now_dt),
            "fx_hkdcny": fx,
            "signal_date": plan.signal_date,
            "market_regime": plan.market_regime,
            "breadth_pct": plan.breadth_pct,
            "swept_orders_count": len(swept_orders),
            "pending_orders_count": len(self.live_broker.get_orders(status="PENDING_OPEN")),
            "longport_new_orders": len(lp_submitted),
            "longport_chased_orders": len(lp_chased),
            "longport_stopped_orders": len(lp_stopped),
        }
        with open(self.heartbeat_path, "w", encoding="utf-8") as f:
            json.dump(status_payload, f, ensure_ascii=False, indent=2)
        return status_payload

    def run_forever(self) -> None:
        poll_sec = int(self.app_cfg.get("poll_interval_seconds", 30))
        self.bootstrap_walkforward_account(lookback_sessions=90, force=False)
        while True:
            try:
                self.sync_live_paper_account()
            except Exception as exc:
                err_payload = {
                    "daemon_status": "DEGRADED_RETRYING",
                    "last_heartbeat": dt.datetime.now().isoformat(timespec="seconds"),
                    "last_error": str(exc),
                }
                with open(self.heartbeat_path, "w", encoding="utf-8") as f:
                    json.dump(err_payload, f, ensure_ascii=False, indent=2)
                self.notifier.notify_system_alert(str(exc), "守护进程主循环异常")
            # Poll every 30s during market hours, every 180s off-hours
            now_dt = dt.datetime.now()
            is_any_open = self.provider.is_market_open("CN", now_dt) or self.provider.is_market_open("HK", now_dt)
            time.sleep(poll_sec if is_any_open else max(poll_sec, 180))


class InteractiveReplaySession:
    """
    Weekend / Holiday Interactive Paper Trading Replay Sandbox (`account_id = "sandbox_replay"`).
    Allows stepping 1 or N real historical trading days per click in the Web UI to observe
    order generation, T+1 settlement locks, fee deductions, and live equity curve evolution.
    """

    def __init__(self, db_path: Optional[Path] = None):
        cfg = load_app_config()
        self.initial_capital = float(cfg.get("initial_capital_cny", 200_000.0))
        self.provider = MarketDataProvider()
        self.strategy = AHStructuralAlphaStrategy(StrategyConfig())
        self.broker = LocalPaperBroker("sandbox_replay", self.initial_capital, db_path=db_path)
        self.state_file = RUNTIME_DIR / "replay_cursor.json"
        self._panels = None

    def _get_panels(self):
        if self._panels is None:
            self._panels = self.provider.load_universe_panels("2023-01-01")
        return self._panels

    def reset(self, lookback_days: int = 120) -> dict:
        open_df, _h, _l, close_df, _v, _t = self._get_panels()
        start_idx = max(70, len(close_df) - lookback_days)
        d_str = str(close_df.index[start_idx].date())
        self.broker.reset_account(self.initial_capital, start_date=d_str)
        state = {
            "start_idx": start_idx,
            "cursor_idx": start_idx,
            "max_idx": len(close_df) - 1,
            "pending_orders": [],
            "bm_cn_0": float(close_df.iloc[start_idx]["510300.SH"]),
            "bm_hk_0": float(close_df.iloc[start_idx]["02800.HK"]),
        }
        self._save_state(state)
        return self.step(1)

    def step(self, n_days: int = 1) -> dict:
        open_df, high_df, low_df, close_df, _v, traded_df = self._get_panels()
        fx = self.provider.fetch_fx_hkdcny()
        state = self._load_state()
        if not state:
            return self.reset(120)

        events = []
        for _ in range(max(1, min(n_days, 30))):
            idx = int(state["cursor_idx"])
            if idx > int(state["max_idx"]):
                break
            dt_ts = close_df.index[idx]
            d_str = str(dt_ts.date())
            self.broker.advance_trading_day(d_str)

            # Execute queued orders from previous close at today's open
            for leg in state.get("pending_orders", []):
                sym = leg["symbol"]
                if not bool(traded_df.at[dt_ts, sym]):
                    continue
                open_px = float(open_df.at[dt_ts, sym])
                prev_c = float(close_df.iloc[idx - 1][sym]) if idx > 0 else open_px
                rec = self.broker.place_order(
                    symbol=sym,
                    side=leg["side"],
                    qty=int(leg["qty"]),
                    market_price=open_px,
                    fx_hkdcny=fx,
                    trade_date=d_str,
                    prev_close=prev_c,
                    stop_price=float(leg["stop_price"]),
                    reason=leg["reason"],
                    timestamp_override=f"{d_str}T09:30:00",
                )
                events.append(rec.to_dict())
            state["pending_orders"] = []

            close_prices = {s: float(close_df.at[dt_ts, s]) for s in close_df.columns}
            bm_ret = (
                0.5 * (close_prices["510300.SH"] / state["bm_cn_0"] - 1.0)
                + 0.5 * (close_prices["02800.HK"] / state["bm_hk_0"] - 1.0)
            ) * 100.0

            positions = self.broker.get_positions(close_prices, fx, as_of_date=d_str)
            cur_pos = {p.symbol: p.total_qty for p in positions}
            stop_hit = any(
                p.symbol != DEFENSIVE_BOND_SYMBOL and p.stop_price > 0 and close_prices[p.symbol] < p.stop_price
                for p in positions
            )
            offset = idx - int(state["start_idx"])
            regime = "STRUCTURAL_ROTATION"
            if offset == 0 or offset % 5 == 0 or stop_hit:
                summary_now = self.broker.get_account_summary(close_prices, fx, as_of_date=d_str)
                plan = self.strategy.build_live_rebalance_plan(
                    high_df.iloc[: idx + 1],
                    low_df.iloc[: idx + 1],
                    close_df.iloc[: idx + 1],
                    live_prices=close_prices,
                    current_positions=cur_pos,
                    available_sellable_qty=dict(cur_pos),
                    portfolio_equity_cny=summary_now.total_equity_cny,
                    fx_hkdcny=fx,
                )
                regime = plan.market_regime
                state["pending_orders"] = [
                    {
                        "symbol": o.symbol,
                        "side": o.side,
                        "qty": abs(o.delta_qty),
                        "stop_price": o.stop_price,
                        "reason": o.reason,
                    }
                    for o in plan.orders
                ]

            self.broker.record_nav_snapshot(d_str, close_prices, fx, bm_ret, regime)
            state["cursor_idx"] = idx + 1

        self._save_state(state)
        cur_i = min(int(state["cursor_idx"]) - 1, int(state["max_idx"]))
        cur_dt = str(close_df.index[cur_i].date())
        cur_prices = {s: float(close_df.iloc[cur_i][s]) for s in close_df.columns}
        return {
            "current_date": cur_dt,
            "progress_pct": round(
                (cur_i - state["start_idx"] + 1) / max(1, state["max_idx"] - state["start_idx"] + 1) * 100.0, 1
            ),
            "finished": int(state["cursor_idx"]) > int(state["max_idx"]),
            "summary": self.broker.get_account_summary(cur_prices, fx, as_of_date=cur_dt).to_dict(),
            "positions": [p.to_dict() for p in self.broker.get_positions(cur_prices, fx, as_of_date=cur_dt)],
            "recent_orders": self.broker.get_orders(limit=30),
            "nav_history": self.broker.get_nav_history(),
            "new_fills": events,
        }

    def get_status(self) -> dict:
        state = self._load_state()
        if not state:
            return self.reset(120)
        _o, _h, _l, close_df, _v, _t = self._get_panels()
        fx = self.provider.fetch_fx_hkdcny()
        cur_i = min(max(int(state["cursor_idx"]) - 1, int(state["start_idx"])), int(state["max_idx"]))
        cur_dt = str(close_df.index[cur_i].date())
        cur_prices = {s: float(close_df.iloc[cur_i][s]) for s in close_df.columns}
        return {
            "current_date": cur_dt,
            "progress_pct": round(
                (cur_i - state["start_idx"] + 1) / max(1, state["max_idx"] - state["start_idx"] + 1) * 100.0, 1
            ),
            "finished": int(state["cursor_idx"]) > int(state["max_idx"]),
            "summary": self.broker.get_account_summary(cur_prices, fx, as_of_date=cur_dt).to_dict(),
            "positions": [p.to_dict() for p in self.broker.get_positions(cur_prices, fx, as_of_date=cur_dt)],
            "recent_orders": self.broker.get_orders(limit=30),
            "nav_history": self.broker.get_nav_history(),
            "new_fills": [],
        }

    def _load_state(self) -> Optional[dict]:
        if self.state_file.exists():
            with open(self.state_file, "r", encoding="utf-8") as f:
                return json.load(f)
        return None

    def _save_state(self, state: dict) -> None:
        with open(self.state_file, "w", encoding="utf-8") as f:
            json.dump(state, f, ensure_ascii=False, indent=2)


def _next_weekday_str(d: dt.date) -> str:
    nxt = d + dt.timedelta(days=1)
    while nxt.weekday() >= 5:
        nxt += dt.timedelta(days=1)
    return nxt.isoformat()


if __name__ == "__main__":
    daemon = PaperTradingDaemon()
    daemon.run_forever()
