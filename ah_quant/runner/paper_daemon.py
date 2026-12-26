"""
A+H Paper Trading Daemon, Walk-Forward Shadow Account Builder & Saturday Replay Sandbox (v2).

Responsibilities:
1. `bootstrap_walkforward_account`: Replays the most recent 90 trading sessions causally
   through `LocalPaperBroker("walkforward_90d")` with daily Chandelier stop ratcheting,
   5-day whipsaw cooldowns, and sequential opening-gap cash scaling.
2. `sync_live_paper_account`: Maintains `LocalPaperBroker("live_paper")` & `LongPortPaperBroker`:
   - Distinguishes active continuous trading, midday lunch breaks (`11:30-13:00` / `12:00-13:00`),
     pre-market (`00:00-09:29`), and post-close / weekend sessions accurately.
   - Sweeps due `PENDING_OPEN` orders (`trade_date <= today`), chases >60s unfilled LongPort orders,
     enforces intraday Chandelier ATR stops with 5-session cooldowns, and pushes Feishu cards.
3. `InteractiveReplaySession`: Thread-safe Weekend Replay Sandbox (`sandbox_replay`).
"""
from __future__ import annotations

import datetime as dt
import json
import time
from pathlib import Path
from typing import Dict, Optional

import pandas as pd

from ah_quant.broker.local_paper import LocalPaperBroker
from ah_quant.broker.longport_adapter import (
    LP_CASH_ANCHOR_SYMBOL,
    LP_EXTRA_STAMP_FRICTION,
    LP_SYMBOL_META,
    LP_TO_CANONICAL_SYMBOL,
    LongPortPaperBroker,
    PREOPEN_UNREPORTED_STATUSES,
    compute_hk_proxy_chandelier_stops,
    resolve_lp_instrument,
)
from ah_quant.data.market_data import MarketDataProvider
from ah_quant.io_guard import FileLock, atomic_write_json, read_json_safe
from ah_quant.notify.feishu import get_notifier
from ah_quant.strategy.factors import compute_factor_panels
from ah_quant.strategy.structural_alpha import AHStructuralAlphaStrategy, StrategyConfig
from ah_quant.universe import ASSET_BY_SYMBOL, DEFENSIVE_BOND_SYMBOL

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
RUNTIME_DIR = PROJECT_ROOT / "data" / "runtime"
RUNTIME_DIR.mkdir(parents=True, exist_ok=True)


def load_app_config() -> dict:
    cfg_path = PROJECT_ROOT / "config" / "default_config.json"
    return read_json_safe(cfg_path, dict)


def build_strategy_config(app_cfg: dict) -> StrategyConfig:
    sp = app_cfg.get("strategy_params", {})
    return StrategyConfig(
        top_k=sp.get("top_k", 4),
        max_per_category=sp.get("max_per_category", 2),
        max_high_beta_slots=sp.get("max_high_beta_slots", 2),
        rebalance_interval_days=sp.get("rebalance_interval_days", 5),
        rebalance_band=sp.get("rebalance_band", 0.04),
        target_annual_vol=sp.get("target_annual_vol", 0.18),
        max_single_weight=sp.get("max_single_weight", 0.30),
        atr_stop_multiplier=sp.get("atr_stop_multiplier", 3.0),
        max_entry_rsi=sp.get("max_entry_rsi", 78.0),
        min_entry_cmf=sp.get("min_entry_cmf", -0.25),
        breadth_floor_mult=sp.get("breadth_floor_mult", 0.55),
        breadth_slope_mult=sp.get("breadth_slope_mult", 0.85),
        cooldown_days=sp.get("cooldown_days", 5),
    )


class PaperTradingDaemon:
    def __init__(self, db_path: Optional[Path] = None, runtime_dir: Optional[Path] = None):
        self.app_cfg = load_app_config()
        self.strat_cfg = build_strategy_config(self.app_cfg)
        self.initial_capital = float(self.app_cfg.get("initial_capital_cny", 200_000.0))
        self.runtime_dir = Path(runtime_dir) if runtime_dir else RUNTIME_DIR
        self.runtime_dir.mkdir(parents=True, exist_ok=True)
        self.provider = MarketDataProvider()
        self.strategy = AHStructuralAlphaStrategy(self.strat_cfg)
        self.live_broker = LocalPaperBroker("live_paper", self.initial_capital, db_path=db_path)
        self.wf_broker = LocalPaperBroker("walkforward_90d", self.initial_capital, db_path=db_path)
        lp_budget = float(self.app_cfg.get("longport_budget_cny", self.initial_capital))
        if runtime_dir is not None:
            self.lp_broker = LongPortPaperBroker(
                lp_budget,
                sleeve_state_path=self.runtime_dir / "longport_sleeve_state.json",
                chase_state_path=self.runtime_dir / "order_chase_state.json",
            )
        else:
            self.lp_broker = LongPortPaperBroker(lp_budget)
        self.notifier = get_notifier()
        self.heartbeat_path = self.runtime_dir / "daemon_heartbeat.json"
        self.daemon_state_path = self.runtime_dir / "daemon_state.json"
        self.sync_lock_path = self.runtime_dir / "daemon_sync.lock"
        self._state_lock_path = self.daemon_state_path.with_suffix(self.daemon_state_path.suffix + ".lock")

    @staticmethod
    def _default_daemon_state() -> dict:
        return {
            "last_lp_rebalance_date": "",
            "last_lp_signal_date": "",
            "lp_pending_rebalance_followup": False,
            "last_local_rebalance_date": "",
            "lp_stop_cooldown": {},
            "local_stop_cooldown": {},
        }

    def _load_daemon_state(self) -> dict:
        with FileLock(self._state_lock_path):
            loaded = read_json_safe(self.daemon_state_path, self._default_daemon_state)
            if not isinstance(loaded, dict):
                return self._default_daemon_state()
            base = self._default_daemon_state()
            base.update(loaded)
            return base

    def _save_daemon_state(self, state: dict) -> None:
        with FileLock(self._state_lock_path):
            atomic_write_json(self.daemon_state_path, state)

    @staticmethod
    def _latest_chandelier_stops_from_panels(panels: Dict[str, pd.DataFrame], idx: int, mult: float) -> Dict[str, float]:
        out: Dict[str, float] = {}
        rh_row = panels["roll_high15"].iloc[idx]
        atr_row = panels["atr14"].iloc[idx]
        m50_row = panels["ma50"].iloc[idx]
        for sym in rh_row.index:
            if sym == DEFENSIVE_BOND_SYMBOL:
                continue
            rh, av, m50 = float(rh_row[sym]), float(atr_row[sym]), float(m50_row[sym])
            if pd.notna(rh) and pd.notna(av) and pd.notna(m50):
                out[sym] = round(max(rh - mult * av, m50 * 0.975), 4)
        return out

    def bootstrap_walkforward_account(self, lookback_sessions: int = 90, force: bool = False) -> dict:
        """
        Populate `walkforward_90d` by executing causal day-by-day close-signal -> next-open
        orders through `LocalPaperBroker` over the last `lookback_sessions` trading days.
        """
        existing_nav = self.wf_broker.get_nav_history()
        open_df, high_df, low_df, close_df, vol_df, traded_df = self.provider.load_universe_panels("2023-01-01")
        fx = self.provider.fetch_fx_hkdcny()

        last_bar_dt = str(close_df.index[-1].date())
        if existing_nav and not force and existing_nav[-1]["trade_date"] >= last_bar_dt:
            return self.wf_broker.get_account_summary(
                {s: float(close_df.iloc[-1][s]) for s in close_df.columns}, fx
            ).to_dict()

        panels = compute_factor_panels(high_df, low_df, close_df, vol_df=vol_df)
        start_idx = max(70, len(close_df) - lookback_sessions)
        start_date_str = str(close_df.index[start_idx].date())
        self.wf_broker.reset_account(self.initial_capital, start_date=start_date_str)

        bm_cn_0 = float(close_df.iloc[start_idx]["510300.SH"])
        bm_hk_0 = float(close_df.iloc[start_idx]["02800.HK"])
        cooldown_ctr: Dict[str, int] = {s: 0 for s in close_df.columns}

        pending_plan = None
        for idx in range(start_idx, len(close_df)):
            dt_ts = close_df.index[idx]
            d_str = str(dt_ts.date())
            self.wf_broker.advance_trading_day(d_str)
            for s in cooldown_ctr:
                if cooldown_ctr[s] > 0:
                    cooldown_ctr[s] -= 1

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
                        allow_cash_scale_down=(leg.side == "BUY"),
                    )
                pending_plan = None

            # 2. Ratchet trailing Chandelier stops upward & mark-to-market at TODAY's CLOSE
            today_stops = self._latest_chandelier_stops_from_panels(panels, idx, self.strat_cfg.atr_stop_multiplier)
            self.wf_broker.ratchet_stop_prices(today_stops)

            close_prices = {s: float(close_df.at[dt_ts, s]) for s in close_df.columns}
            bm_ret = (
                0.5 * (close_prices["510300.SH"] / bm_cn_0 - 1.0)
                + 0.5 * (close_prices["02800.HK"] / bm_hk_0 - 1.0)
            ) * 100.0

            positions = self.wf_broker.get_positions(close_prices, fx, as_of_date=d_str)
            cur_pos_map = {p.symbol: p.total_qty for p in positions}
            next_day_sellable = dict(cur_pos_map)

            stop_breached = False
            for p in positions:
                if p.symbol != DEFENSIVE_BOND_SYMBOL and p.stop_price > 0 and close_prices[p.symbol] < p.stop_price:
                    cooldown_ctr[p.symbol] = self.strat_cfg.cooldown_days
                    stop_breached = True

            active_cd_syms = {s for s, cnt in cooldown_ctr.items() if cnt > 0}
            step_offset = idx - start_idx
            should_rebalance = (
                (step_offset == 0)
                or (step_offset % self.strat_cfg.rebalance_interval_days == 0)
                or stop_breached
                or (idx == len(close_df) - 1)
            )

            regime_label = "STRUCTURAL_ROTATION"
            if should_rebalance:
                sub_o = open_df.iloc[: idx + 1]
                sub_h = high_df.iloc[: idx + 1]
                sub_l = low_df.iloc[: idx + 1]
                sub_c = close_df.iloc[: idx + 1]
                sub_v = vol_df.iloc[: idx + 1]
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
                    vol_df=sub_v,
                    cooldown_symbols=active_cd_syms,
                    open_df=sub_o,
                )
                regime_label = plan.market_regime
                if idx < len(close_df) - 1:
                    pending_plan = plan
                else:
                    self.wf_broker.clear_pending_orders()
                    for leg in plan.orders:
                        next_open_dt = self.provider.next_trading_day_str(dt_ts.date(), leg.market)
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
        Run one live paper-trading daemon cycle across `live_paper` and `longport_paper`,
        serialized across daemon and FastAPI `POST /api/sync` via OS-level `fcntl.flock`.
        """
        with FileLock(self.sync_lock_path, timeout=90.0):
            return self._sync_live_paper_account_locked()

    def _sync_live_paper_account_locked(self) -> dict:
        now_dt = dt.datetime.now()
        today_s = now_dt.date().isoformat()
        cn_open = self.provider.is_market_open("CN", now_dt)
        hk_open = self.provider.is_market_open("HK", now_dt)
        in_midday_break = self.provider.is_intraday_break(now_dt)
        open_markets = {m for m, is_o in (("CN", cn_open), ("HK", hk_open)) if is_o}

        fx = self.provider.fetch_fx_hkdcny()
        quotes = self.provider.fetch_live_quotes()
        live_prices = {s: q.price for s, q in quotes.items() if q.price > 0}
        prev_closes = {s: q.prev_close for s, q in quotes.items() if q.prev_close > 0}

        open_df, high_df, low_df, close_df, vol_df, _traded_df = self.provider.load_universe_panels("2023-01-01")
        for s in close_df.columns:
            if s not in live_prices:
                live_prices[s] = float(close_df.iloc[-1][s])

        panels_latest = compute_factor_panels(high_df, low_df, close_df, vol_df=vol_df)
        latest_stops = self._latest_chandelier_stops_from_panels(
            panels_latest, len(close_df) - 1, self.strat_cfg.atr_stop_multiplier
        )
        self.live_broker.ratchet_stop_prices(latest_stops)

        swept_orders = []
        local_stopped = False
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

            positions = self.live_broker.get_positions(live_prices, fx, as_of_date=today_s)
            for p in positions:
                if p.market in open_markets and p.symbol != DEFENSIVE_BOND_SYMBOL and p.sellable_qty > 0:
                    cur_px = float(live_prices.get(p.symbol, p.market_price))
                    if p.stop_price > 0 and cur_px < p.stop_price:
                        spec = ASSET_BY_SYMBOL[p.symbol]
                        sell_q = (p.sellable_qty // spec.lot_size) * spec.lot_size
                        if sell_q > 0:
                            q_obj = quotes.get(p.symbol)
                            exec_px = float(q_obj.bid1) if (q_obj and q_obj.bid1 > 0) else cur_px
                            stop_rec = self.live_broker.place_order(
                                symbol=p.symbol,
                                side="SELL",
                                qty=sell_q,
                                market_price=exec_px,
                                fx_hkdcny=fx,
                                trade_date=today_s,
                                prev_close=prev_closes.get(p.symbol),
                                stop_price=p.stop_price,
                                reason=f"盘中触发ATR吊灯风控止损 (现价 {cur_px} < 止损线 {p.stop_price})",
                            )
                            if stop_rec.status == "FILLED":
                                d_state.setdefault("local_stop_cooldown", {})[p.symbol] = cooldown_exp
                                local_stopped = True
                                if self.app_cfg.get("broker_mode") != "longport":
                                    self.notifier.notify_stop_loss(
                                        symbol=p.symbol,
                                        name=spec.name,
                                        qty=sell_q,
                                        trigger_price=cur_px,
                                        stop_line=p.stop_price,
                                        limit_price=stop_rec.fill_price,
                                        account_label="本地20万A+H仿真账本",
                                    )

        d_state["local_stop_cooldown"] = {
            sym: exp_dt for sym, exp_dt in d_state.get("local_stop_cooldown", {}).items() if exp_dt >= today_s
        }
        active_local_cooldowns = set(d_state["local_stop_cooldown"].keys())

        positions = self.live_broker.get_positions(live_prices, fx)
        summary = self.live_broker.get_account_summary(live_prices, fx)
        if not positions and abs(summary.initial_capital_cny - self.initial_capital) > 1.0:
            self.live_broker.reset_account(self.initial_capital)
            summary = self.live_broker.get_account_summary(live_prices, fx)
        cur_pos_map = {p.symbol: p.total_qty for p in positions}
        is_intraday_session = bool(open_markets or in_midday_break)
        sellable_map = {p.symbol: (p.sellable_qty if is_intraday_session else p.total_qty) for p in positions}

        plan = self.strategy.build_live_rebalance_plan(
            high_df,
            low_df,
            close_df,
            live_prices=live_prices,
            current_positions=cur_pos_map,
            available_sellable_qty=sellable_map,
            portfolio_equity_cny=summary.total_equity_cny,
            fx_hkdcny=fx,
            vol_df=vol_df,
            cooldown_symbols=active_local_cooldowns,
            open_df=open_df,
        )

        # Only build / refresh next-session `PENDING_OPEN` order book outside active trading AND outside midday lunch break!
        if not open_markets and not in_midday_break:
            last_loc_reb = str(d_state.get("last_local_rebalance_date", "") or "")
            loc_sessions = int((close_df.index > pd.Timestamp(last_loc_reb)).sum()) if last_loc_reb else 999
            has_loc_pending = len(self.live_broker.get_orders(status="PENDING_OPEN")) > 0
            should_queue_local = (
                (not positions and not has_loc_pending)
                or (not positions)
                or (loc_sessions >= self.strat_cfg.rebalance_interval_days)
                or local_stopped
            )
            if should_queue_local:
                self.live_broker.clear_pending_orders()
                for leg in plan.orders:
                    target_session_dt = self.provider.upcoming_session_date_str(now_dt, leg.market)
                    self.live_broker.place_order(
                        symbol=leg.symbol,
                        side=leg.side,
                        qty=abs(leg.delta_qty),
                        market_price=leg.ref_price,
                        fx_hkdcny=fx,
                        trade_date=target_session_dt,
                        stop_price=leg.stop_price,
                        reason=f"[预约 {target_session_dt} 09:30 开盘对手价委托] {leg.reason}",
                        queue_if_closed=True,
                        is_market_open=False,
                    )
                if positions or plan.orders:
                    d_state["last_local_rebalance_date"] = str(close_df.index[-1].date())

            last_bar_s = str(close_df.index[-1].date())
            existing_loc_nav = {r["trade_date"] for r in self.live_broker.get_nav_history()}
            if last_bar_s not in existing_loc_nav or last_bar_s == today_s:
                self.live_broker.record_nav_snapshot(
                    trade_date=last_bar_s,
                    live_prices=live_prices,
                    fx_hkdcny=fx,
                    benchmark_return_pct=0.0,
                    regime=plan.market_regime,
                )
        else:
            if positions and not d_state.get("last_local_rebalance_date"):
                d_state["last_local_rebalance_date"] = today_s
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
                lp_orders_now = self.lp_broker.get_orders(fx_hkdcny=fx)
                self.notifier.detect_and_notify_fills(lp_orders_now, "长桥官方模拟盘 (lb_papertrading)")

                if hk_open:
                    lp_chased = self.lp_broker.chase_stale_orders(timeout_seconds=60.0, max_attempts=3)
                    lp_stop_recs = self.lp_broker.check_intraday_stops(fx_hkdcny=fx, trade_date=today_s)
                    for sr in lp_stop_recs:
                        d_state.setdefault("lp_stop_cooldown", {})[sr.symbol] = cooldown_exp
                        lp_stopped.append(sr.to_dict())

                d_state["lp_stop_cooldown"] = {
                    sym: exp_dt for sym, exp_dt in d_state.get("lp_stop_cooldown", {}).items() if exp_dt >= today_s
                }
                active_lp_cooldowns = set(d_state["lp_stop_cooldown"].keys())
                canon_lp_cooldowns = {
                    LP_TO_CANONICAL_SYMBOL[s] for s in active_lp_cooldowns if s in LP_TO_CANONICAL_SYMBOL
                }

                lp_summary_now = self.lp_broker.get_account_summary(live_prices, fx)
                lp_positions_now = self.lp_broker.get_positions(
                    live_prices, fx, sleeve_equity_cny=lp_summary_now.total_equity_cny
                )
                lp_cur_canon_pos: Dict[str, int] = {}
                for p in lp_positions_now:
                    if p.symbol == LP_CASH_ANCHOR_SYMBOL:
                        continue
                    c_sym = LP_TO_CANONICAL_SYMBOL.get(p.symbol)
                    if c_sym:
                        lp_cur_canon_pos[c_sym] = p.total_qty

                # Pre-selection HKD Chandelier stop cascade: exclude canonical symbols whose HKEx proxy is below stop
                # so `build_live_rebalance_plan` automatically cascades to the next qualified candidate!
                hk_stops_map = compute_hk_proxy_chandelier_stops(self.provider)
                hk_px_map = self.lp_broker.fetch_hk_prices(
                    [s for s in LP_SYMBOL_META if s != LP_CASH_ANCHOR_SYMBOL]
                )
                canon_hk_stop_blocked = {
                    c_sym
                    for lp_s, c_sym in LP_TO_CANONICAL_SYMBOL.items()
                    if lp_s != LP_CASH_ANCHOR_SYMBOL
                    and hk_px_map.get(lp_s, 0.0) > 0
                    and hk_stops_map.get(lp_s, 0.0) > 0
                    and hk_px_map[lp_s] < hk_stops_map[lp_s]
                }

                # Compute latest LongPort-tailored strategy plan (with HK stamp friction, real incumbents & stop cascade)
                lp_plan = self.strategy.build_live_rebalance_plan(
                    high_df,
                    low_df,
                    close_df,
                    live_prices=live_prices,
                    current_positions=lp_cur_canon_pos,
                    available_sellable_qty=dict(lp_cur_canon_pos),
                    portfolio_equity_cny=lp_summary_now.total_equity_cny,
                    fx_hkdcny=fx,
                    ignore_cn_lot_cap=True,
                    vol_df=vol_df,
                    cooldown_symbols=canon_lp_cooldowns | canon_hk_stop_blocked,
                    extra_friction_by_symbol=LP_EXTRA_STAMP_FRICTION,
                    open_df=open_df,
                )
                expected_lp_syms = {
                    resolve_lp_instrument(s).lp_symbol for s, w in lp_plan.target_weights.items() if w > 0.005
                } | {LP_CASH_ANCHOR_SYMBOL}

                active_open_orders = [o for o in lp_orders_now if o["status"] == "PENDING_OPEN"]
                has_active_lp_orders = len(active_open_orders) > 0
                has_superseded_preopen = (
                    (not hk_open)
                    and (not in_midday_break)
                    and any(
                        o["side"] == "BUY"
                        and o.get("raw_status") in PREOPEN_UNREPORTED_STATUSES
                        and o["symbol"] not in expected_lp_syms
                        for o in active_open_orders
                    )
                )

                last_reb_dt = str(d_state.get("last_lp_rebalance_date", "") or "")
                if lp_positions_now and not last_reb_dt:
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
                    float(o.get("remaining_notional_cny", abs(float(o["net_cash_delta_cny"]))))
                    for o in active_open_orders
                    if o["side"] == "BUY"
                )
                needs_budget_resize = (not lp_positions_now and pending_buy_cny > self.lp_broker.budget_cny * 1.03)
                has_incomplete_preopen = (
                    (not hk_open)
                    and (not in_midday_break)
                    and (not lp_positions_now)
                    and (pending_buy_cny < self.lp_broker.budget_cny * 0.90)
                )

                has_pending_followup = bool(d_state.get("lp_pending_rebalance_followup", False))
                if (
                    is_uninvested_bootstrap
                    or is_scheduled_rebalance
                    or has_pending_followup
                    or bool(lp_stopped)
                    or needs_budget_resize
                    or has_superseded_preopen
                    or has_incomplete_preopen
                ):
                    lp_submitted = [
                        r.to_dict()
                        for r in self.lp_broker.sync_target_weights(
                            lp_plan.target_weights,
                            fx,
                            today_s,
                            cooldown_lp_symbols=active_lp_cooldowns,
                        )
                    ]
                    d_state["lp_pending_rebalance_followup"] = bool(self.lp_broker.last_sync_has_deferred_buys)
                    if is_scheduled_rebalance or (is_uninvested_bootstrap and len(lp_submitted) > 0):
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
            "intraday_lunch_break": in_midday_break,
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
        atomic_write_json(self.heartbeat_path, status_payload)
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
                atomic_write_json(self.heartbeat_path, err_payload)
                self.notifier.notify_system_alert(str(exc), "守护进程主循环异常")
            now_dt = dt.datetime.now()
            is_any_open = self.provider.is_market_open("CN", now_dt) or self.provider.is_market_open("HK", now_dt)
            time.sleep(poll_sec if is_any_open else max(poll_sec, 180))


class InteractiveReplaySession:
    """
    Thread-safe Weekend / Holiday Interactive Paper Trading Replay Sandbox (`account_id = "sandbox_replay"`).
    """

    def __init__(self, db_path: Optional[Path] = None, state_file: Optional[Path] = None):
        cfg = load_app_config()
        self.initial_capital = float(cfg.get("initial_capital_cny", 200_000.0))
        self.provider = MarketDataProvider()
        self.strategy = AHStructuralAlphaStrategy(build_strategy_config(cfg))
        self.broker = LocalPaperBroker("sandbox_replay", self.initial_capital, db_path=db_path)
        self.state_file = Path(state_file) if state_file else (RUNTIME_DIR / "replay_cursor.json")
        self._lock_path = self.state_file.with_suffix(self.state_file.suffix + ".lock")
        self._panels = None

    def _get_panels(self):
        if self._panels is None:
            self._panels = self.provider.load_universe_panels("2023-01-01")
        return self._panels

    def reset(self, lookback_days: int = 120) -> dict:
        with FileLock(self._lock_path):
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
        with FileLock(self._lock_path):
            open_df, high_df, low_df, close_df, vol_df, traded_df = self._get_panels()
            fx = self.provider.fetch_fx_hkdcny()
            state = self._load_state()
            if not state:
                state = None
            if state is None:
                pass
            else:
                events = []
                for _ in range(max(1, min(n_days, 30))):
                    idx = int(state["cursor_idx"])
                    if idx > int(state["max_idx"]):
                        break
                    dt_ts = close_df.index[idx]
                    d_str = str(dt_ts.date())
                    self.broker.advance_trading_day(d_str)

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
                            allow_cash_scale_down=(leg["side"] == "BUY"),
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
                            vol_df=vol_df.iloc[: idx + 1],
                            open_df=open_df.iloc[: idx + 1],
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
        return self.reset(120)

    def get_status(self) -> dict:
        with FileLock(self._lock_path):
            state = self._load_state()
        if not state:
            return self.reset(120)
        with FileLock(self._lock_path):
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
        data = read_json_safe(self.state_file, lambda: None)
        return data if isinstance(data, dict) else None

    def _save_state(self, state: dict) -> None:
        atomic_write_json(self.state_file, state)


if __name__ == "__main__":
    daemon = PaperTradingDaemon()
    daemon.run_forever()
