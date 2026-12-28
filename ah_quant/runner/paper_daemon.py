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

import numpy as np
import pandas as pd

from ah_quant.broker.local_paper import LocalPaperBroker
from ah_quant.broker.longport_adapter import (
    HF_LP_SYMBOL_META,
    LP_CASH_ANCHOR_SYMBOL,
    LP_EXTRA_STAMP_FRICTION,
    LP_SYMBOL_META,
    LP_TO_CANONICAL_SYMBOL,
    LongPortHFT0PaperBroker,
    LongPortPaperBroker,
    PREOPEN_UNREPORTED_STATUSES,
    compute_hk_proxy_chandelier_stops,
    make_longport_coop_sleeve_brokers,
    resolve_lp_instrument,
)
from ah_quant.data.market_data import MarketDataProvider
from ah_quant.io_guard import FileLock, atomic_write_json, read_json_safe
from ah_quant.notify.feishu import get_notifier
from ah_quant.strategy.factors import compute_factor_panels
from ah_quant.strategy.intraday_hf_t0 import (
    AHIntradayMacroT0Strategy,
    DynamicIdleQuota,
    HF_ANNUAL_BARS,
    HF_AXIS_OF,
    HF_BEAR_SYMBOLS,
    HF_SYMBOLS,
    HFStrategyConfig,
    compute_cooperative_excluded_hf_symbols,
    compute_dynamic_idle_hf_quota,
    load_hf_hourly_bars,
)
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
        self.hf_strategy = AHIntradayMacroT0Strategy(HFStrategyConfig())
        self.enable_hf_engine = bool(self.app_cfg.get("enable_hf_t0_engine", True))
        self.enable_dynamic_idle_sharing = bool(self.app_cfg.get("enable_dynamic_idle_sharing", False))
        self.shared_total_budget_cny = float(self.app_cfg.get("shared_total_budget_cny", self.initial_capital))
        self.shared_idle_reserve_ratio = float(self.app_cfg.get("shared_idle_reserve_ratio", 0.05))
        self.min_hf_shared_budget_cny = float(self.app_cfg.get("min_hf_shared_budget_cny", 25_000.0))
        self.live_broker = LocalPaperBroker("live_paper", self.initial_capital, db_path=db_path)
        self.wf_broker = LocalPaperBroker("walkforward_90d", self.initial_capital, db_path=db_path)
        lp_budget = float(
            self.shared_total_budget_cny
            if self.enable_dynamic_idle_sharing
            else self.app_cfg.get("longport_budget_cny", self.initial_capital)
        )
        hf_budget = float(
            self.shared_total_budget_cny
            if self.enable_dynamic_idle_sharing
            else self.app_cfg.get("longport_hf_budget_cny", self.initial_capital)
        )
        self.hf_wf_broker = LocalPaperBroker("hf_walkforward_90d", hf_budget, db_path=db_path)
        if runtime_dir is not None:
            self.lp_broker = LongPortPaperBroker(
                lp_budget,
                sleeve_state_path=self.runtime_dir / "longport_sleeve_state.json",
                chase_state_path=self.runtime_dir / "order_chase_state.json",
            )
            self.lp_hf_broker = LongPortHFT0PaperBroker(
                hf_budget,
                sleeve_state_path=self.runtime_dir / "longport_hf_sleeve_state.json",
                chase_state_path=self.runtime_dir / "hf_order_chase_state.json",
            )
        else:
            self.lp_broker = LongPortPaperBroker(lp_budget)
            self.lp_hf_broker = LongPortHFT0PaperBroker(hf_budget)
        self.lp_hf_broker._provider = self.provider
        coop_budget = float(self.app_cfg.get("longport_coop_budget_cny", self.initial_capital))
        self.enable_coop_3rd_sleeve = (
            bool(self.app_cfg.get("enable_coop_3rd_sleeve", True)) if runtime_dir is None else False
        )
        self.lp_coop_a_broker, self.lp_coop_hf_broker = make_longport_coop_sleeve_brokers(
            budget_cny=coop_budget,
            runtime_dir=self.runtime_dir,
        )
        self.lp_coop_a_broker._provider = self.provider
        self.lp_coop_hf_broker._provider = self.provider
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
            "last_hf_rebalance_ts": "",
            "hf_pending_rebalance_followup": False,
            "hf_stop_cooldown": {},
            "last_coop_a_rebalance_date": "",
            "last_coop_a_signal_date": "",
            "coop_a_pending_rebalance_followup": False,
            "coop_a_stop_cooldown": {},
            "last_coop_hf_rebalance_ts": "",
            "coop_hf_pending_rebalance_followup": False,
            "coop_hf_stop_cooldown": {},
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

    def bootstrap_hf_walkforward_account(self, lookback_sessions: int = 90, force: bool = False) -> dict:
        """
        Populate `hf_walkforward_90d` by replaying the last `lookback_sessions` trading days of causal
        hourly intraday T+0 signals & fills through `LocalPaperBroker("hf_walkforward_90d")`.
        """
        existing_nav = self.hf_wf_broker.get_nav_history()
        fx = self.provider.fetch_fx_hkdcny()
        daily_cny, all_trades = self.hf_strategy.simulate_3yr_hourly_backtest(
            initial_capital_cny=self.hf_wf_broker.initial_capital_cny,
            fx_hkdcny=fx,
            provider=self.provider,
        )
        if daily_cny.empty:
            return self.hf_wf_broker.get_account_summary({}, fx).to_dict()

        sub_nav = daily_cny.iloc[-min(len(daily_cny), lookback_sessions) :]
        last_dt_s = str(sub_nav.index[-1].date())
        if existing_nav and not force and existing_nav[-1]["trade_date"] >= last_dt_s:
            hf_plan = self.hf_strategy.build_live_hf_plan(provider=self.provider, allow_live_topup=False)
            px_map = {r["symbol"]: float(r["price_hkd"]) for r in hf_plan.rankings}
            return self.hf_wf_broker.get_account_summary(px_map, fx).to_dict()

        start_dt_s = str(sub_nav.index[0].date())
        self.hf_wf_broker.reset_account(self.hf_wf_broker.initial_capital_cny, start_date=start_dt_s)

        # Replay exact causal hourly fills inside the 90-session window through LocalPaperBroker!
        raw_60 = {s: load_hf_hourly_bars(s, provider=self.provider, allow_live_topup=False) for s in HF_SYMBOLS}
        master_idx = raw_60["7226.HK"].index
        feats = {
            s: self.hf_strategy.compute_symbol_features(raw_60[s], is_bear=(s in HF_BEAR_SYMBOLS), symbol=s)
            for s in HF_SYMBOLS
        }
        sc_m = pd.DataFrame({s: feats[s]["score"].reindex(master_idx).ffill().fillna(0.0) for s in HF_SYMBOLS})
        vol_m = pd.DataFrame({s: feats[s]["ann_vol"].reindex(master_idx).ffill().fillna(0.35) for s in HF_SYMBOLS})
        momf_m = pd.DataFrame({s: feats[s]["mom_fast"].reindex(master_idx).ffill().fillna(0.0) for s in HF_SYMBOLS})
        momm_m = pd.DataFrame({s: feats[s]["mom_mid"].reindex(master_idx).ffill().fillna(0.0) for s in HF_SYMBOLS})
        moms_m = pd.DataFrame({s: feats[s]["mom_slow"].reindex(master_idx).ffill().fillna(0.0) for s in HF_SYMBOLS})
        emam_m = pd.DataFrame({s: feats[s]["ema_mid"].reindex(master_idx).ffill().bfill() for s in HF_SYMBOLS})
        emas_m = pd.DataFrame({s: feats[s]["ema_slow"].reindex(master_idx).ffill().bfill() for s in HF_SYMBOLS})
        er_m = pd.DataFrame({s: feats[s]["er"].reindex(master_idx).ffill().fillna(0.0) for s in HF_SYMBOLS})
        cmf_m = pd.DataFrame({s: feats[s]["cmf"].reindex(master_idx).ffill().fillna(0.0) for s in HF_SYMBOLS})
        rsi_m = pd.DataFrame({s: feats[s]["rsi"].reindex(master_idx).ffill().fillna(50.0) for s in HF_SYMBOLS})
        stop_m = pd.DataFrame({s: feats[s]["stop"].reindex(master_idx).ffill().fillna(0.0) for s in HF_SYMBOLS})
        atr_m = pd.DataFrame({s: feats[s]["atr"].reindex(master_idx).ffill().bfill() for s in HF_SYMBOLS})
        c_raw = pd.DataFrame({s: feats[s]["close"].reindex(master_idx) for s in HF_SYMBOLS})
        traded_m = c_raw.notna()
        close_m = c_raw.ffill().bfill()
        open_m = pd.DataFrame({s: feats[s]["open"].reindex(master_idx).fillna(close_m[s]) for s in HF_SYMBOLS})
        high_m = pd.DataFrame({s: feats[s]["high"].reindex(master_idx).fillna(close_m[s]) for s in HF_SYMBOLS})
        ret_m = close_m.pct_change().fillna(0.0)

        _o_u, _h_u, _l_u, close_u, _v_u, _t_u = self.provider.load_universe_panels("2024-01-01")
        bm_s = 0.5 * close_u["510300.SH"] + 0.5 * close_u["02800.HK"]
        bm_sub = bm_s.loc[start_dt_s:]
        bm_0 = float(bm_sub.iloc[0]) if not bm_sub.empty else 1.0

        start_bar_i = int(np.searchsorted(master_idx, pd.Timestamp(start_dt_s)))
        cd = {s: 0 for s in HF_SYMBOLS}
        pos_track: Dict[str, dict] = {}
        c_cfg = self.hf_strategy.cfg
        cur_day = ""
        last_regime = "HF_GLOBAL_BULL_TURBO"
        peak_eq_cny = float(self.hf_wf_broker.initial_capital_cny)
        min_entry_hkd = min(c_cfg.min_trade_notional_hkd * 0.5, 8_000.0)

        for i in range(max(180, start_bar_i), len(master_idx) - 1):
            ts_bar = master_idx[i]
            ts_next = master_idx[i + 1]
            d_bar = str(ts_bar.date())
            d_next = str(ts_next.date())
            if cur_day and d_bar != cur_day:
                px_eod = {s: float(close_m[s].iat[i - 1]) for s in HF_SYMBOLS}
                bm_now = float(bm_s.loc[:cur_day].iloc[-1]) if not bm_s.loc[:cur_day].empty else bm_0
                bm_ret = ((bm_now / bm_0) - 1.0) * 100.0
                self.hf_wf_broker.record_nav_snapshot(cur_day, px_eod, fx, bm_ret, last_regime)
            if d_bar != cur_day:
                cur_day = d_bar
                self.hf_wf_broker.advance_trading_day(cur_day)

            for s in cd:
                if cd[s] > 0:
                    cd[s] -= 1

            px_now_map = {s: float(close_m[s].iat[i]) for s in HF_SYMBOLS}
            held_pos = {p.symbol: p for p in self.hf_wf_broker.get_positions(px_now_map, fx, as_of_date=d_bar)}

            ratchet_updates: Dict[str, float] = {}
            for s, p_obj in held_pos.items():
                h_bar = max(float(high_m[s].iat[i]), px_now_map[s])
                tr_st = pos_track.setdefault(
                    s,
                    {
                        "entry_px": p_obj.avg_cost,
                        "peak": max(p_obj.avg_cost, h_bar),
                        "highs": [max(p_obj.avg_cost, h_bar)],
                        "stop": p_obj.stop_price,
                    },
                )
                tr_st["peak"] = max(tr_st["peak"], h_bar)
                tr_st["highs"].append(h_bar)
                if len(tr_st["highs"]) > 54:
                    tr_st["highs"].pop(0)
                tr_st["stop"] = round(
                    self.hf_strategy.compute_position_trailing_stop(
                        is_bear=(s in HF_BEAR_SYMBOLS),
                        entry_price_hkd=tr_st["entry_px"],
                        peak_since_entry_hkd=tr_st["peak"],
                        recent_high_54h_since_entry_hkd=max(tr_st["highs"]),
                        atr_hkd=float(atr_m[s].iat[i]),
                        prev_stop_hkd=tr_st["stop"],
                    ),
                    4,
                )
                ratchet_updates[s] = tr_st["stop"]
            if ratchet_updates:
                self.hf_wf_broker.ratchet_stop_prices(ratchet_updates)
                held_pos = {p.symbol: p for p in self.hf_wf_broker.get_positions(px_now_map, fx, as_of_date=d_bar)}

            stopped_any = False
            for s, p_obj in list(held_pos.items()):
                if px_now_map[s] < p_obj.stop_price and bool(traded_m[s].iat[i + 1]):
                    self.hf_wf_broker.place_order(
                        symbol=s,
                        side="SELL",
                        qty=p_obj.total_qty,
                        market_price=float(open_m[s].iat[i + 1]),
                        fx_hkdcny=fx,
                        trade_date=d_next,
                        stop_price=p_obj.stop_price,
                        reason=f"盘中小时级T+0吊灯止损 ({px_now_map[s]:.3f} < {p_obj.stop_price:.3f})",
                        timestamp_override=ts_next.isoformat(),
                    )
                    cd[s] = c_cfg.cooldown_hours
                    pos_track.pop(s, None)
                    del held_pos[s]
                    stopped_any = True

            if ((i - start_bar_i) % c_cfg.rebalance_interval_hours == 0) or stopped_any:
                cands = []
                for s in HF_SYMBOLS:
                    if not bool(traded_m[s].iat[i + 1]):
                        continue
                    is_h = s in held_pos
                    px_c = px_now_map[s]
                    pre_st = float(stop_m[s].iat[i])
                    above_st = (px_c >= held_pos[s].stop_price) if is_h else (px_c >= pre_st)
                    qual, adj_sc = self.hf_strategy._qualifies_candidate(
                        is_bear=(s in HF_BEAR_SYMBOLS),
                        is_held=is_h,
                        in_cooldown=(cd[s] > 0),
                        above_stop=above_st,
                        score=float(sc_m[s].iat[i]),
                        mom_mid=float(momm_m[s].iat[i]),
                        price=px_c,
                        ema_mid=float(emam_m[s].iat[i]),
                        ema_slow=float(emas_m[s].iat[i]),
                        trend_r2=float(er_m[s].iat[i]),
                        cmf=float(cmf_m[s].iat[i]),
                        rsi=float(rsi_m[s].iat[i]),
                        mom_fast=float(momf_m[s].iat[i]),
                        mom_slow=float(moms_m[s].iat[i]),
                        pre_entry_stop=pre_st,
                        atr=float(atr_m[s].iat[i]),
                    )
                    if qual:
                        cands.append((adj_sc, s))
                cands.sort(reverse=True)
                sum_now = self.hf_wf_broker.get_account_summary(px_now_map, fx, as_of_date=d_bar)
                peak_eq_cny = max(peak_eq_cny, sum_now.total_equity_cny)
                cur_dd = sum_now.total_equity_cny / max(peak_eq_cny, 1.0) - 1.0
                eq_hkd = sum_now.total_equity_cny / max(fx, 0.5)
                eff_top_k = 1 if eq_hkd < c_cfg.single_slot_equity_threshold_hkd else c_cfg.top_k
                chosen = self.hf_strategy._select_orthogonal_axes(cands, eff_top_k)

                last_regime = (
                    "HF_BEAR_CRASH_SNIPER"
                    if (chosen and all(s in HF_BEAR_SYMBOLS for s in chosen))
                    else ("HF_GLOBAL_BULL_TURBO" if chosen else "HF_CASH_STANDBY")
                )
                target_w = {s: 0.0 for s in HF_SYMBOLS}
                if chosen:
                    inv_v = {s: 1.0 / float(vol_m[s].iat[i]) for s in chosen}
                    sum_iv = sum(inv_v.values())
                    raw_w = np.array([inv_v[s] / sum_iv for s in chosen])
                    cov_sub = ret_m[chosen].iloc[max(0, i - 72) : i + 1].cov().to_numpy() * HF_ANNUAL_BARS
                    p_vol = float(np.sqrt(max(float(raw_w @ np.nan_to_num(cov_sub) @ raw_w), 0.01)))
                    dd_mult = 0.72 if cur_dd < -0.10 else (0.86 if cur_dd < -0.06 else 1.0)
                    gross = min(0.95, (c_cfg.target_annual_vol * dd_mult) / max(p_vol, 0.10))
                    boost = 1.30 if eff_top_k == 1 else 1.0
                    for idx_s, s in enumerate(chosen):
                        cap_w = min(0.85, (c_cfg.max_bear_weight if s in HF_BEAR_SYMBOLS else c_cfg.max_bull_weight) * boost)
                        target_w[s] = min(cap_w, gross * float(raw_w[idx_s]))

                min_ord_hkd = min(c_cfg.min_trade_notional_hkd, eq_hkd * 0.20)
                for s, p_obj in list(held_pos.items()):
                    if not bool(traded_m[s].iat[i + 1]):
                        continue
                    cur_w = (p_obj.total_qty * px_now_map[s]) / max(eq_hkd, 1.0)
                    tw = target_w[s]
                    if tw == 0.0:
                        self.hf_wf_broker.place_order(
                            symbol=s,
                            side="SELL",
                            qty=p_obj.total_qty,
                            market_price=float(open_m[s].iat[i + 1]),
                            fx_hkdcny=fx,
                            trade_date=d_next,
                            reason="[高频T+0] 3h轴线轮动平仓",
                            timestamp_override=ts_next.isoformat(),
                        )
                        if c_cfg.rotation_cooldown_hours > 0:
                            cd[s] = max(cd[s], c_cfg.rotation_cooldown_hours)
                        pos_track.pop(s, None)
                        del held_pos[s]
                    elif cur_w - tw > c_cfg.rebalance_band:
                        px_o = float(open_m[s].iat[i + 1])
                        tgt_q = int((eq_hkd * tw) // (px_o * 100)) * 100
                        sell_q = ((p_obj.total_qty - tgt_q) // 100) * 100
                        if sell_q >= 100 and sell_q * px_o >= min_ord_hkd:
                            self.hf_wf_broker.place_order(
                                symbol=s,
                                side="SELL",
                                qty=sell_q,
                                market_price=px_o,
                                fx_hkdcny=fx,
                                trade_date=d_next,
                                reason="[高频T+0] 波动率目标减仓",
                                timestamp_override=ts_next.isoformat(),
                            )
                            if p_obj.total_qty - sell_q <= 0:
                                pos_track.pop(s, None)

                held_pos = {p.symbol: p for p in self.hf_wf_broker.get_positions(px_now_map, fx, as_of_date=d_next)}
                for s in chosen:
                    if not bool(traded_m[s].iat[i + 1]):
                        continue
                    tw = target_w[s]
                    cur_q = held_pos[s].total_qty if s in held_pos else 0
                    cur_w = (cur_q * px_now_map[s]) / max(eq_hkd, 1.0)
                    if tw - cur_w > c_cfg.rebalance_band * 0.8:
                        px_i = float(open_m[s].iat[i + 1])
                        tgt_q = int((eq_hkd * 0.985 * tw) // (px_i * 100)) * 100
                        buy_q = ((tgt_q - cur_q) // 100) * 100
                        notional = buy_q * px_i
                        if buy_q >= 100 and (cur_q == 0 or notional >= min_ord_hkd) and notional >= min_entry_hkd:
                            st_init = round(
                                self.hf_strategy.compute_position_trailing_stop(
                                    is_bear=(s in HF_BEAR_SYMBOLS),
                                    entry_price_hkd=px_i,
                                    peak_since_entry_hkd=px_i,
                                    recent_high_54h_since_entry_hkd=px_i,
                                    atr_hkd=float(atr_m[s].iat[i]),
                                ),
                                4,
                            )
                            rec = self.hf_wf_broker.place_order(
                                symbol=s,
                                side="BUY",
                                qty=buy_q,
                                market_price=px_i,
                                fx_hkdcny=fx,
                                trade_date=d_next,
                                stop_price=st_init if s not in pos_track else pos_track[s]["stop"],
                                reason=f"[高频T+0] 多空双向涡轮入选 ({HF_AXIS_OF[s]}轴)",
                                timestamp_override=ts_next.isoformat(),
                                allow_cash_scale_down=True,
                            )
                            if rec.status == "FILLED":
                                fill_p = float(rec.fill_price)
                                if s in pos_track and cur_q > 0:
                                    pos_track[s]["entry_px"] = (cur_q * pos_track[s]["entry_px"] + rec.qty * fill_p) / (cur_q + rec.qty)
                                    pos_track[s]["peak"] = max(pos_track[s]["peak"], fill_p)
                                    pos_track[s]["highs"].append(fill_p)
                                else:
                                    st_f = round(
                                        self.hf_strategy.compute_position_trailing_stop(
                                            is_bear=(s in HF_BEAR_SYMBOLS),
                                            entry_price_hkd=fill_p,
                                            peak_since_entry_hkd=fill_p,
                                            recent_high_54h_since_entry_hkd=fill_p,
                                            atr_hkd=float(atr_m[s].iat[i]),
                                        ),
                                        4,
                                    )
                                    pos_track[s] = {"entry_px": fill_p, "peak": fill_p, "highs": [fill_p], "stop": st_f}

        final_d = str(master_idx[-1].date())
        final_px = {s: float(close_m[s].iloc[-1]) for s in HF_SYMBOLS}
        bm_now = float(bm_s.loc[:final_d].iloc[-1]) if not bm_s.loc[:final_d].empty else bm_0
        self.hf_wf_broker.record_nav_snapshot(final_d, final_px, fx, ((bm_now / bm_0) - 1.0) * 100.0, last_regime)
        return self.hf_wf_broker.get_account_summary(final_px, fx).to_dict()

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
            if self.runtime_dir.resolve() == RUNTIME_DIR.resolve() and self.wf_broker.get_orders(status="PENDING_OPEN"):
                self.wf_broker.advance_trading_day(today_s)
                self.wf_broker.sweep_pending_orders(
                    live_prices, prev_closes, fx, today_s, open_markets, live_quotes=quotes
                )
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
        hf_submitted = []
        hf_chased = []
        hf_stopped = []
        hf_regime = "HF_DISABLED"
        shared_quota_info: Optional[DynamicIdleQuota] = None
        coop_excluded_hf_syms: set[str] = set()
        hf_already_synced_via_recall = False
        is_prod_runtime = (self.runtime_dir.resolve() == RUNTIME_DIR.resolve())

        hf_enabled_on_lp = bool(
            self.enable_hf_engine
            and self.app_cfg.get("broker_mode") == "longport"
            and self.lp_hf_broker.is_configured()
            and hasattr(self.lp_broker, "_trade_ctx")
        )
        if hf_enabled_on_lp and not is_prod_runtime:
            # Propagate test-injected mocks on `self.lp_broker` so isolated unit tests never hit live cloud APIs!
            self.lp_hf_broker._trade_ctx = self.lp_broker._trade_ctx
            self.lp_hf_broker.fetch_hk_quotes = self.lp_broker.fetch_hk_quotes
        if self.enable_coop_3rd_sleeve and not is_prod_runtime:
            self.lp_coop_a_broker._trade_ctx = self.lp_broker._trade_ctx
            self.lp_coop_a_broker.fetch_hk_quotes = self.lp_broker.fetch_hk_quotes
            self.lp_coop_hf_broker._trade_ctx = self.lp_broker._trade_ctx
            self.lp_coop_hf_broker.fetch_hk_quotes = self.lp_broker.fetch_hk_quotes
            self.lp_coop_a_broker.sell_fill_wait_seconds = self.lp_broker.sell_fill_wait_seconds
            self.lp_coop_hf_broker.sell_fill_wait_seconds = self.lp_hf_broker.sell_fill_wait_seconds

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
                lp_occupied_offensive_cny = 0.0
                for p in lp_positions_now:
                    if p.symbol == LP_CASH_ANCHOR_SYMBOL:
                        continue
                    lp_occupied_offensive_cny += float(p.market_value_cny)
                    c_sym = LP_TO_CANONICAL_SYMBOL.get(p.symbol)
                    if c_sym:
                        lp_cur_canon_pos[c_sym] = p.total_qty

                # Pre-selection HKD Chandelier stop cascade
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
                pending_off_buy_cny = sum(
                    float(o.get("remaining_notional_cny", abs(float(o["net_cash_delta_cny"]))))
                    for o in active_open_orders
                    if o["side"] == "BUY" and o["symbol"] != LP_CASH_ANCHOR_SYMBOL
                )
                lp_occupied_offensive_cny += pending_off_buy_cny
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
                lp_rebalance_due = bool(
                    is_uninvested_bootstrap
                    or is_scheduled_rebalance
                    or has_pending_followup
                    or bool(lp_stopped)
                    or needs_budget_resize
                    or has_superseded_preopen
                    or has_incomplete_preopen
                )

                # Optional Single-Account Dynamic Idle-Budget Sharing + Pre-Emptive Priority Recall (`优先收回`)
                if self.enable_dynamic_idle_sharing and hf_enabled_on_lp:
                    hf_px_pre = self.lp_hf_broker.fetch_hk_prices(list(HF_LP_SYMBOL_META.keys()))
                    hf_sum_pre = self.lp_hf_broker.get_account_summary(hf_px_pre, fx)
                    hf_pos_pre = self.lp_hf_broker.get_positions(
                        hf_px_pre, fx, sleeve_equity_cny=max(hf_sum_pre.total_equity_cny, 1.0)
                    )
                    hf_mv_pre_cny = sum(float(p.market_value_cny) for p in hf_pos_pre)
                    total_shared_eq_cny = float(lp_summary_now.total_equity_cny) + float(hf_sum_pre.total_pnl_cny)
                    tgt_off_w_a = sum(
                        float(w) for sym_k, w in lp_plan.target_weights.items() if sym_k != DEFENSIVE_BOND_SYMBOL
                    )
                    occ_weights_a: Dict[str, float] = {}
                    denom_eq_a = max(total_shared_eq_cny, 1.0)
                    for p_a in lp_positions_now:
                        if p_a.symbol == LP_CASH_ANCHOR_SYMBOL:
                            continue
                        c_sym_a = LP_TO_CANONICAL_SYMBOL.get(p_a.symbol)
                        if c_sym_a:
                            occ_weights_a[c_sym_a] = occ_weights_a.get(c_sym_a, 0.0) + float(p_a.market_value_cny) / denom_eq_a
                    eff_weights_a = dict(lp_plan.target_weights) if lp_rebalance_due else (occ_weights_a or dict(lp_plan.target_weights))
                    coop_excluded_hf_syms = compute_cooperative_excluded_hf_symbols(
                        eff_weights_a,
                        trailing_offensive_max_weight=max(
                            tgt_off_w_a if lp_rebalance_due else 0.0,
                            lp_occupied_offensive_cny / denom_eq_a,
                        ),
                        hk_bull_direq_thresh=self.hf_strategy.cfg.coop_hk_bull_direq_thresh,
                        hk_bull_off_thresh=self.hf_strategy.cfg.coop_hk_bull_off_thresh,
                        hk_bear_hklong_thresh=self.hf_strategy.cfg.coop_hk_bear_hklong_thresh,
                    )
                    shared_quota_info = compute_dynamic_idle_hf_quota(
                        total_shared_equity_cny=total_shared_eq_cny,
                        engine_a_occupied_offensive_cny=lp_occupied_offensive_cny,
                        engine_a_target_offensive_weight=tgt_off_w_a,
                        engine_a_rebalance_due=lp_rebalance_due,
                        hf_current_mv_cny=hf_mv_pre_cny,
                        reserve_ratio=self.shared_idle_reserve_ratio,
                        min_hf_budget_cny=self.min_hf_shared_budget_cny,
                    )
                    self.lp_broker.set_delegated_hf_budget(shared_quota_info.hf_quota_cny)
                    self.lp_hf_broker.set_dynamic_working_budget(shared_quota_info.hf_quota_cny)

                    # Pre-emptive Priority Recall: release Engine B T+0 capital FIRST when Engine A needs cash!
                    if shared_quota_info.need_priority_recall:
                        now_iso_pre = now_dt.isoformat(timespec="seconds")
                        active_hf_cd_pre = {
                            sym
                            for sym, exp_ts in (d_state.get("hf_stop_cooldown") or {}).items()
                            if str(exp_ts) >= now_iso_pre
                        }
                        hf_recall_plan = self.hf_strategy.build_live_hf_plan(
                            live_prices_hkd=hf_px_pre,
                            current_positions={p.symbol: p.total_qty for p in hf_pos_pre},
                            portfolio_equity_cny=shared_quota_info.hf_quota_cny,
                            fx_hkdcny=fx,
                            cooldown_symbols=active_hf_cd_pre,
                            current_drawdown_pct=hf_sum_pre.max_drawdown_pct,
                            provider=self.provider,
                            allow_live_topup=is_prod_runtime,
                            excluded_symbols=coop_excluded_hf_syms,
                        )
                        hf_regime = hf_recall_plan.market_regime
                        hf_submitted = [
                            r.to_dict()
                            for r in self.lp_hf_broker.sync_hf_target_weights(
                                hf_recall_plan.target_weights,
                                hf_recall_plan.stop_prices_hkd,
                                fx,
                                today_s,
                                cooldown_symbols=active_hf_cd_pre,
                            )
                        ]
                        d_state["hf_pending_rebalance_followup"] = bool(self.lp_hf_broker.last_sync_has_deferred_buys)
                        d_state["last_hf_rebalance_ts"] = now_iso_pre
                        hf_already_synced_via_recall = True
                else:
                    self.lp_broker.set_delegated_hf_budget(0.0)
                    self.lp_hf_broker.set_dynamic_working_budget(None)

                if lp_rebalance_due:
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

        # ==================== ENGINE B: HIGH-FREQUENCY BI-DIRECTIONAL T+0 SLEEVE ====================
        if hf_enabled_on_lp:
            try:
                hf_orders_now = self.lp_hf_broker.get_orders(fx_hkdcny=fx)
                self.notifier.detect_and_notify_fills(hf_orders_now, "长桥模拟盘·高频T+0专户 (Engine B)")

                if hk_open:
                    hf_chased = self.lp_hf_broker.chase_stale_orders(timeout_seconds=60.0, max_attempts=3)
                    hf_stop_recs = self.lp_hf_broker.check_intraday_stops(fx_hkdcny=fx, trade_date=today_s)
                    hf_cd_exp = (now_dt + dt.timedelta(hours=24)).isoformat(timespec="seconds")
                    for hsr in hf_stop_recs:
                        d_state.setdefault("hf_stop_cooldown", {})[hsr.symbol] = hf_cd_exp
                        hf_stopped.append(hsr.to_dict())

                now_iso_s = now_dt.isoformat(timespec="seconds")

                def _ts_is_active(ts_val: object) -> bool:
                    raw = str(ts_val or "").strip()
                    if not raw:
                        return False
                    try:
                        parsed = dt.datetime.fromisoformat(raw.replace("Z", "+00:00"))
                        ref = now_dt if parsed.tzinfo is None else dt.datetime.now(parsed.tzinfo)
                        return parsed >= ref
                    except Exception:
                        return raw >= now_iso_s

                d_state["hf_stop_cooldown"] = {
                    sym: exp_ts
                    for sym, exp_ts in (d_state.get("hf_stop_cooldown") or {}).items()
                    if _ts_is_active(exp_ts)
                }
                active_hf_cd = set(d_state["hf_stop_cooldown"].keys())

                hf_px_map = self.lp_hf_broker.fetch_hk_prices(list(HF_LP_SYMBOL_META.keys()))
                hf_summary = self.lp_hf_broker.get_account_summary(hf_px_map, fx)
                eff_hf_plan_equity_cny = (
                    shared_quota_info.hf_quota_cny
                    if (self.enable_dynamic_idle_sharing and shared_quota_info is not None)
                    else hf_summary.total_equity_cny
                )
                hf_positions = self.lp_hf_broker.get_positions(
                    hf_px_map, fx, sleeve_equity_cny=max(eff_hf_plan_equity_cny, 1.0)
                )
                hf_cur_pos = {p.symbol: p.total_qty for p in hf_positions}

                hf_plan = self.hf_strategy.build_live_hf_plan(
                    live_prices_hkd=hf_px_map,
                    current_positions=hf_cur_pos,
                    portfolio_equity_cny=eff_hf_plan_equity_cny,
                    fx_hkdcny=fx,
                    cooldown_symbols=active_hf_cd,
                    current_drawdown_pct=hf_summary.max_drawdown_pct,
                    provider=self.provider,
                    allow_live_topup=is_prod_runtime,
                    excluded_symbols=(coop_excluded_hf_syms if self.enable_dynamic_idle_sharing else None),
                )
                hf_regime = hf_plan.market_regime

                if not hf_already_synced_via_recall:
                    active_hf_open = [o for o in hf_orders_now if o["status"] == "PENDING_OPEN"]
                    expected_hf_syms = {
                        s
                        for s, w in hf_plan.target_weights.items()
                        if w > 0.01
                        and s not in active_hf_cd
                        and (
                            hf_px_map.get(s, 0.0) <= 0
                            or hf_plan.stop_prices_hkd.get(s, 0.0) <= 0
                            or hf_px_map[s] >= hf_plan.stop_prices_hkd[s]
                        )
                    }
                    has_hf_superseded = (
                        (not hk_open)
                        and (not in_midday_break)
                        and any(
                            o["side"] == "BUY"
                            and o.get("raw_status") in PREOPEN_UNREPORTED_STATUSES
                            and o["symbol"] not in expected_hf_syms
                            for o in active_hf_open
                        )
                    )
                    pending_hf_buy_cny = sum(
                        float(o.get("remaining_notional_cny", abs(float(o["net_cash_delta_cny"]))))
                        for o in active_hf_open
                        if o["side"] == "BUY"
                    )
                    needs_hf_budget_resize = (not hf_positions and pending_hf_buy_cny > max(float(eff_hf_plan_equity_cny), self.lp_hf_broker.budget_cny) * 1.02)

                    has_hf_incomplete_preopen = False
                    if (not hk_open) and (not in_midday_break):
                        eq_cny_hf = max(float(eff_hf_plan_equity_cny), 1.0)
                        safe_fx_hf = max(float(fx), 0.5)
                        open_buy_cny_by_sym: Dict[str, float] = {}
                        open_preopen_syms: set[str] = set()
                        for o in active_hf_open:
                            if o["side"] == "BUY":
                                s_o = str(o["symbol"])
                                open_buy_cny_by_sym[s_o] = open_buy_cny_by_sym.get(s_o, 0.0) + float(
                                    o.get("remaining_notional_cny", abs(float(o["net_cash_delta_cny"])))
                                )
                                if o.get("raw_status") in PREOPEN_UNREPORTED_STATUSES:
                                    open_preopen_syms.add(s_o)
                        for s_exp in expected_hf_syms:
                            tw_exp = float(hf_plan.target_weights.get(s_exp, 0.0))
                            px_exp = float(hf_px_map.get(s_exp, 0.0))
                            lot_exp = HF_LP_SYMBOL_META[s_exp].lot_size
                            min_lot_cny = px_exp * lot_exp * safe_fx_hf if px_exp > 0 else 0.0
                            tgt_cny = eq_cny_hf * 0.985 * tw_exp
                            if min_lot_cny > 0 and tgt_cny < min_lot_cny:
                                continue
                            held_cny = hf_cur_pos.get(s_exp, 0) * px_exp * safe_fx_hf
                            tot_committed_w = (held_cny + open_buy_cny_by_sym.get(s_exp, 0.0)) / eq_cny_hf
                            if hf_cur_pos.get(s_exp, 0) <= 0 and open_buy_cny_by_sym.get(s_exp, 0.0) <= 0:
                                has_hf_incomplete_preopen = True
                                break
                            if s_exp in open_preopen_syms and abs(tw_exp * 0.985 - tot_committed_w) >= 0.088:
                                has_hf_incomplete_preopen = True
                                break

                    last_hf_ts_str = str(d_state.get("last_hf_rebalance_ts", "") or "")
                    hours_elapsed = 999.0
                    if last_hf_ts_str:
                        try:
                            parsed_last = dt.datetime.fromisoformat(last_hf_ts_str.replace("Z", "+00:00"))
                            ref_now = now_dt if parsed_last.tzinfo is None else dt.datetime.now(parsed_last.tzinfo)
                            hours_elapsed = (ref_now - parsed_last).total_seconds() / 3600.0
                        except Exception:
                            hours_elapsed = 999.0

                    is_hf_bootstrap = (len(hf_positions) == 0 and len(active_hf_open) == 0 and bool(expected_hf_syms))
                    is_hf_intraday_due = (hk_open and hours_elapsed >= float(self.hf_strategy.cfg.rebalance_interval_hours))
                    has_hf_followup = bool(d_state.get("hf_pending_rebalance_followup", False))

                    if (
                        is_hf_bootstrap
                        or is_hf_intraday_due
                        or has_hf_followup
                        or bool(hf_stopped)
                        or has_hf_superseded
                        or needs_hf_budget_resize
                        or has_hf_incomplete_preopen
                    ):
                        hf_submitted = [
                            r.to_dict()
                            for r in self.lp_hf_broker.sync_hf_target_weights(
                                hf_plan.target_weights,
                                hf_plan.stop_prices_hkd,
                                fx,
                                today_s,
                                cooldown_symbols=active_hf_cd,
                            )
                        ]
                        d_state["hf_pending_rebalance_followup"] = bool(self.lp_hf_broker.last_sync_has_deferred_buys)
                        if is_hf_intraday_due or ((is_hf_bootstrap or has_hf_incomplete_preopen) and len(hf_submitted) > 0):
                            d_state["last_hf_rebalance_ts"] = now_iso_s
            except Exception as hf_exc:
                hf_submitted = [{"error": str(hf_exc)}]
                self.notifier.notify_system_alert(str(hf_exc), "长桥高频T+0专户同步异常")

        # ==================== SLEEVE C: SINGLE-20W BETA-ORTHOGONAL COOPERATIVE OFFICIAL SLEEVE ====================
        coop_submitted: list = []
        coop_chased: list = []
        coop_stopped: list = []
        coop_hf_regime = "HF_DISABLED"
        coop_quota_info: Optional[DynamicIdleQuota] = None
        coop_excl_list: list = []
        coop_enabled_on_lp = bool(
            self.enable_coop_3rd_sleeve
            and self.enable_hf_engine
            and self.app_cfg.get("broker_mode") == "longport"
            and self.lp_coop_a_broker.is_configured()
            and hasattr(self.lp_broker, "_trade_ctx")
        )
        if coop_enabled_on_lp:
            try:
                ca_orders_now = self.lp_coop_a_broker.get_orders(fx_hkdcny=fx)
                cb_orders_now = self.lp_coop_hf_broker.get_orders(fx_hkdcny=fx)
                self.notifier.detect_and_notify_fills(ca_orders_now + cb_orders_now, "长桥模拟盘·单20万正交协同专户")

                if hk_open:
                    coop_chased.extend(self.lp_coop_a_broker.chase_stale_orders(timeout_seconds=60.0, max_attempts=3))
                    coop_chased.extend(self.lp_coop_hf_broker.chase_stale_orders(timeout_seconds=60.0, max_attempts=3))
                    for csr_a in self.lp_coop_a_broker.check_intraday_stops(fx_hkdcny=fx, trade_date=today_s):
                        d_state.setdefault("coop_a_stop_cooldown", {})[csr_a.symbol] = cooldown_exp
                        coop_stopped.append(csr_a.to_dict())
                    coop_hf_cd_exp = (now_dt + dt.timedelta(hours=24)).isoformat(timespec="seconds")
                    for csr_b in self.lp_coop_hf_broker.check_intraday_stops(fx_hkdcny=fx, trade_date=today_s):
                        d_state.setdefault("coop_hf_stop_cooldown", {})[csr_b.symbol] = coop_hf_cd_exp
                        coop_stopped.append(csr_b.to_dict())

                d_state["coop_a_stop_cooldown"] = {
                    sym: exp_dt for sym, exp_dt in (d_state.get("coop_a_stop_cooldown") or {}).items() if str(exp_dt) >= today_s
                }
                active_ca_cd = set(d_state["coop_a_stop_cooldown"].keys())
                canon_ca_cd = {LP_TO_CANONICAL_SYMBOL[s] for s in active_ca_cd if s in LP_TO_CANONICAL_SYMBOL}

                now_iso_c = now_dt.isoformat(timespec="seconds")

                def _coop_ts_active(ts_val: object) -> bool:
                    raw = str(ts_val or "").strip()
                    if not raw:
                        return False
                    try:
                        parsed = dt.datetime.fromisoformat(raw.replace("Z", "+00:00"))
                        ref = now_dt if parsed.tzinfo is None else dt.datetime.now(parsed.tzinfo)
                        return parsed >= ref
                    except Exception:
                        return raw >= now_iso_c

                d_state["coop_hf_stop_cooldown"] = {
                    sym: exp_ts
                    for sym, exp_ts in (d_state.get("coop_hf_stop_cooldown") or {}).items()
                    if _coop_ts_active(exp_ts)
                }
                active_cb_cd = set(d_state["coop_hf_stop_cooldown"].keys())

                ca_sum = self.lp_coop_a_broker.get_account_summary(live_prices, fx)
                ca_pos = self.lp_coop_a_broker.get_positions(live_prices, fx, sleeve_equity_cny=ca_sum.total_equity_cny)
                ca_canon_pos: Dict[str, int] = {}
                ca_occ_off_cny = 0.0
                for p_ca in ca_pos:
                    if p_ca.symbol == LP_CASH_ANCHOR_SYMBOL:
                        continue
                    ca_occ_off_cny += float(p_ca.market_value_cny)
                    c_sym = LP_TO_CANONICAL_SYMBOL.get(p_ca.symbol)
                    if c_sym:
                        ca_canon_pos[c_sym] = p_ca.total_qty

                hk_stops_c = compute_hk_proxy_chandelier_stops(self.provider)
                hk_px_c = self.lp_coop_a_broker.fetch_hk_prices([s for s in LP_SYMBOL_META if s != LP_CASH_ANCHOR_SYMBOL])
                canon_hk_blocked_c = {
                    c_sym
                    for lp_s, c_sym in LP_TO_CANONICAL_SYMBOL.items()
                    if lp_s != LP_CASH_ANCHOR_SYMBOL
                    and hk_px_c.get(lp_s, 0.0) > 0
                    and hk_stops_c.get(lp_s, 0.0) > 0
                    and hk_px_c[lp_s] < hk_stops_c[lp_s]
                }

                cb_px_map = self.lp_coop_hf_broker.fetch_hk_prices(list(HF_LP_SYMBOL_META.keys()))
                cb_sum = self.lp_coop_hf_broker.get_account_summary(cb_px_map, fx)
                total_coop_eq_cny = max(1.0, float(ca_sum.total_equity_cny) + float(cb_sum.total_pnl_cny))

                coop_plan_a = self.strategy.build_live_rebalance_plan(
                    high_df,
                    low_df,
                    close_df,
                    live_prices=live_prices,
                    current_positions=ca_canon_pos,
                    available_sellable_qty=dict(ca_canon_pos),
                    portfolio_equity_cny=total_coop_eq_cny,
                    fx_hkdcny=fx,
                    ignore_cn_lot_cap=True,
                    vol_df=vol_df,
                    cooldown_symbols=canon_ca_cd | canon_hk_blocked_c,
                    extra_friction_by_symbol=LP_EXTRA_STAMP_FRICTION,
                    open_df=open_df,
                )

                active_ca_open = [o for o in ca_orders_now if o["status"] == "PENDING_OPEN"]
                pending_ca_off_buy_cny = sum(
                    float(o.get("remaining_notional_cny", abs(float(o["net_cash_delta_cny"]))))
                    for o in active_ca_open
                    if o["side"] == "BUY" and o["symbol"] != LP_CASH_ANCHOR_SYMBOL
                )
                ca_occ_off_cny += pending_ca_off_buy_cny

                last_ca_reb = str(d_state.get("last_coop_a_rebalance_date", "") or "")
                if ca_pos and not last_ca_reb:
                    last_ca_reb = today_s
                    d_state["last_coop_a_rebalance_date"] = last_ca_reb
                ca_sessions = 999
                if last_ca_reb:
                    ca_sessions = int((close_df.index > pd.Timestamp(last_ca_reb)).sum())
                    if hk_open and today_s > last_ca_reb and str(close_df.index[-1].date()) < today_s:
                        ca_sessions += 1

                is_ca_bootstrap = (len(ca_pos) == 0 and len(active_ca_open) == 0)
                is_ca_sched = (len(ca_pos) > 0 and ca_sessions >= self.strat_cfg.rebalance_interval_days)
                has_ca_followup = bool(d_state.get("coop_a_pending_rebalance_followup", False))
                ca_stopped_today = any(s.get("symbol") in LP_SYMBOL_META for s in coop_stopped)
                ca_rebalance_due = bool(is_ca_bootstrap or is_ca_sched or has_ca_followup or ca_stopped_today)

                cb_pos_pre = self.lp_coop_hf_broker.get_positions(cb_px_map, fx, sleeve_equity_cny=total_coop_eq_cny)
                cb_mv_pre_cny = sum(float(p.market_value_cny) for p in cb_pos_pre)
                tgt_off_w_ca = sum(
                    float(w) for sym_k, w in coop_plan_a.target_weights.items() if sym_k != DEFENSIVE_BOND_SYMBOL
                )
                occ_w_ca: Dict[str, float] = {}
                for p_ca in ca_pos:
                    if p_ca.symbol == LP_CASH_ANCHOR_SYMBOL:
                        continue
                    c_sym_ca = LP_TO_CANONICAL_SYMBOL.get(p_ca.symbol)
                    if c_sym_ca:
                        occ_w_ca[c_sym_ca] = occ_w_ca.get(c_sym_ca, 0.0) + float(p_ca.market_value_cny) / total_coop_eq_cny
                eff_w_ca = dict(coop_plan_a.target_weights) if ca_rebalance_due else (occ_w_ca or dict(coop_plan_a.target_weights))
                coop_excl_set = compute_cooperative_excluded_hf_symbols(
                    eff_w_ca,
                    trailing_offensive_max_weight=max(
                        tgt_off_w_ca if ca_rebalance_due else 0.0,
                        ca_occ_off_cny / total_coop_eq_cny,
                    ),
                    hk_bull_direq_thresh=self.hf_strategy.cfg.coop_hk_bull_direq_thresh,
                    hk_bull_off_thresh=self.hf_strategy.cfg.coop_hk_bull_off_thresh,
                    hk_bear_hklong_thresh=self.hf_strategy.cfg.coop_hk_bear_hklong_thresh,
                )
                coop_excl_list = sorted(coop_excl_set)

                coop_quota_info = compute_dynamic_idle_hf_quota(
                    total_shared_equity_cny=total_coop_eq_cny,
                    engine_a_occupied_offensive_cny=ca_occ_off_cny,
                    engine_a_target_offensive_weight=tgt_off_w_ca,
                    engine_a_rebalance_due=ca_rebalance_due,
                    hf_current_mv_cny=cb_mv_pre_cny,
                    reserve_ratio=self.shared_idle_reserve_ratio,
                    min_hf_budget_cny=self.min_hf_shared_budget_cny,
                )
                self.lp_coop_a_broker.set_delegated_hf_budget(coop_quota_info.hf_quota_cny)
                self.lp_coop_hf_broker.set_dynamic_working_budget(coop_quota_info.hf_quota_cny)

                cb_synced_via_recall = False
                if coop_quota_info.need_priority_recall:
                    cb_recall_plan = self.hf_strategy.build_live_hf_plan(
                        live_prices_hkd=cb_px_map,
                        current_positions={p.symbol: p.total_qty for p in cb_pos_pre},
                        portfolio_equity_cny=coop_quota_info.hf_quota_cny,
                        fx_hkdcny=fx,
                        cooldown_symbols=active_cb_cd,
                        current_drawdown_pct=cb_sum.max_drawdown_pct,
                        provider=self.provider,
                        allow_live_topup=is_prod_runtime,
                        excluded_symbols=coop_excl_set,
                    )
                    coop_hf_regime = cb_recall_plan.market_regime
                    coop_submitted.extend(
                        r.to_dict()
                        for r in self.lp_coop_hf_broker.sync_hf_target_weights(
                            cb_recall_plan.target_weights,
                            cb_recall_plan.stop_prices_hkd,
                            fx,
                            today_s,
                            cooldown_symbols=active_cb_cd,
                        )
                    )
                    d_state["coop_hf_pending_rebalance_followup"] = bool(self.lp_coop_hf_broker.last_sync_has_deferred_buys)
                    d_state["last_coop_hf_rebalance_ts"] = now_iso_c
                    cb_synced_via_recall = True

                if ca_rebalance_due:
                    ca_recs = [
                        r.to_dict()
                        for r in self.lp_coop_a_broker.sync_target_weights(
                            coop_plan_a.target_weights,
                            fx,
                            today_s,
                            cooldown_lp_symbols=active_ca_cd,
                        )
                    ]
                    coop_submitted.extend(ca_recs)
                    d_state["coop_a_pending_rebalance_followup"] = bool(self.lp_coop_a_broker.last_sync_has_deferred_buys)
                    if is_ca_sched or (is_ca_bootstrap and len(ca_recs) > 0):
                        d_state["last_coop_a_rebalance_date"] = today_s
                    d_state["last_coop_a_signal_date"] = coop_plan_a.signal_date

                cb_pos_now = self.lp_coop_hf_broker.get_positions(
                    cb_px_map, fx, sleeve_equity_cny=max(coop_quota_info.hf_quota_cny, 1.0)
                )
                cb_cur_pos = {p.symbol: p.total_qty for p in cb_pos_now}
                cb_plan = self.hf_strategy.build_live_hf_plan(
                    live_prices_hkd=cb_px_map,
                    current_positions=cb_cur_pos,
                    portfolio_equity_cny=coop_quota_info.hf_quota_cny,
                    fx_hkdcny=fx,
                    cooldown_symbols=active_cb_cd,
                    current_drawdown_pct=cb_sum.max_drawdown_pct,
                    provider=self.provider,
                    allow_live_topup=is_prod_runtime,
                    excluded_symbols=coop_excl_set,
                )
                coop_hf_regime = cb_plan.market_regime

                if not cb_synced_via_recall:
                    active_cb_open = [o for o in cb_orders_now if o["status"] == "PENDING_OPEN"]
                    expected_cb_syms = {
                        s
                        for s, w in cb_plan.target_weights.items()
                        if w > 0.01
                        and s not in active_cb_cd
                        and (
                            cb_px_map.get(s, 0.0) <= 0
                            or cb_plan.stop_prices_hkd.get(s, 0.0) <= 0
                            or cb_px_map[s] >= cb_plan.stop_prices_hkd[s]
                        )
                    }
                    last_cb_ts = str(d_state.get("last_coop_hf_rebalance_ts", "") or "")
                    cb_hours_elapsed = 999.0
                    if last_cb_ts:
                        try:
                            p_cb = dt.datetime.fromisoformat(last_cb_ts.replace("Z", "+00:00"))
                            r_cb = now_dt if p_cb.tzinfo is None else dt.datetime.now(p_cb.tzinfo)
                            cb_hours_elapsed = (r_cb - p_cb).total_seconds() / 3600.0
                        except Exception:
                            cb_hours_elapsed = 999.0

                    is_cb_bootstrap = (len(cb_pos_now) == 0 and len(active_cb_open) == 0 and bool(expected_cb_syms))
                    is_cb_intraday_due = (hk_open and cb_hours_elapsed >= float(self.hf_strategy.cfg.rebalance_interval_hours))
                    has_cb_followup = bool(d_state.get("coop_hf_pending_rebalance_followup", False))
                    cb_stopped_today = any(s.get("symbol") in HF_LP_SYMBOL_META for s in coop_stopped)
                    has_excluded_held = any(s_h in coop_excl_set for s_h in cb_cur_pos)

                    if is_cb_bootstrap or is_cb_intraday_due or has_cb_followup or cb_stopped_today or has_excluded_held:
                        cb_recs = [
                            r.to_dict()
                            for r in self.lp_coop_hf_broker.sync_hf_target_weights(
                                cb_plan.target_weights,
                                cb_plan.stop_prices_hkd,
                                fx,
                                today_s,
                                cooldown_symbols=active_cb_cd,
                            )
                        ]
                        coop_submitted.extend(cb_recs)
                        d_state["coop_hf_pending_rebalance_followup"] = bool(self.lp_coop_hf_broker.last_sync_has_deferred_buys)
                        if is_cb_intraday_due or (is_cb_bootstrap and len(cb_recs) > 0):
                            d_state["last_coop_hf_rebalance_ts"] = now_iso_c
            except Exception as coop_exc:
                coop_submitted = [{"error": str(coop_exc)}]
                self.notifier.notify_system_alert(str(coop_exc), "长桥单20万正交协同专户同步异常")

        self._save_daemon_state(d_state)

        status_payload = {
            "daemon_status": "RUNNING",
            "broker_mode": self.app_cfg.get("broker_mode", "local_paper"),
            "dual_engine_active": bool(self.enable_hf_engine),
            "dynamic_idle_sharing_active": bool(self.enable_dynamic_idle_sharing),
            "shared_hf_quota_cny": shared_quota_info.hf_quota_cny if shared_quota_info else 0.0,
            "priority_recall_triggered": bool(shared_quota_info.need_priority_recall) if shared_quota_info else False,
            "combined_gross_exposure_pct": shared_quota_info.combined_gross_exposure_pct if shared_quota_info else 0.0,
            "last_heartbeat": now_dt.isoformat(timespec="seconds"),
            "cn_market_open": cn_open,
            "hk_market_open": hk_open,
            "intraday_lunch_break": in_midday_break,
            "next_hk_open": self.provider.next_market_open_iso("HK", now_dt),
            "fx_hkdcny": fx,
            "signal_date": plan.signal_date,
            "market_regime": plan.market_regime,
            "hf_market_regime": hf_regime,
            "breadth_pct": plan.breadth_pct,
            "swept_orders_count": len(swept_orders),
            "pending_orders_count": len(self.live_broker.get_orders(status="PENDING_OPEN")),
            "longport_new_orders": len([x for x in lp_submitted if "error" not in x]),
            "longport_chased_orders": len(lp_chased),
            "longport_stopped_orders": len(lp_stopped),
            "hf_new_orders": len([x for x in hf_submitted if "error" not in x]),
            "hf_chased_orders": len(hf_chased),
            "hf_stopped_orders": len(hf_stopped),
            "coop_sleeve_active": bool(coop_enabled_on_lp),
            "coop_hf_quota_cny": coop_quota_info.hf_quota_cny if coop_quota_info else 0.0,
            "coop_excluded_hf_symbols": coop_excl_list,
            "coop_hf_market_regime": coop_hf_regime,
            "coop_new_orders": len([x for x in coop_submitted if "error" not in x]),
            "coop_chased_orders": len(coop_chased),
            "coop_stopped_orders": len(coop_stopped),
        }
        lp_errs = [str(x["error"]) for x in lp_submitted if "error" in x]
        hf_errs = [str(x["error"]) for x in hf_submitted if "error" in x]
        coop_errs = [str(x["error"]) for x in coop_submitted if "error" in x]
        if lp_errs:
            status_payload["longport_error"] = lp_errs[0]
        if hf_errs:
            status_payload["hf_error"] = hf_errs[0]
        if coop_errs:
            status_payload["coop_error"] = coop_errs[0]
        atomic_write_json(self.heartbeat_path, status_payload)
        return status_payload

    def run_forever(self) -> None:
        poll_sec = int(self.app_cfg.get("poll_interval_seconds", 30))
        self.bootstrap_walkforward_account(lookback_sessions=90, force=False)
        if self.enable_hf_engine:
            try:
                self.bootstrap_hf_walkforward_account(lookback_sessions=90, force=False)
            except Exception:
                pass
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
