"""
Industrial Feishu (Lark) Real-Time Trade, Chase, Stop-Loss & Risk Alert Notifier.

Supports dual delivery channels out of the box:
1. Custom Group Bot Webhook (`FEISHU_WEBHOOK_URL` in `.env`) — sends Interactive Cards over HTTPS.
2. Local `lark-cli` OpenAPI Bot Identity (`FEISHU_USER_OPEN_ID` or `FEISHU_CHAT_ID` in `.env`) —
   delivers genuine Feishu Interactive Cards directly to the user's mobile Feishu app via P2P bot DM
   or group chat, with automatic markdown fallback.

Includes content-key deduplication, fill-state transition tracking (notifies each filled order ID
exactly once), and a 20-event ring buffer for terminal diagnostics.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Dict, List, Optional

import requests
from dotenv import load_dotenv

from ah_quant.io_guard import FileLock, atomic_write_json, read_json_safe

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_NOTIFY_STATE_PATH = PROJECT_ROOT / "data" / "runtime" / "feishu_notify_state.json"

_COLOR_BY_LEVEL = {
    "ORDER": "blue",
    "FILL": "turquoise",
    "CHASE": "orange",
    "STOP_LOSS": "red",
    "ERROR": "red",
    "INFO": "indigo",
}


class FeishuNotifier:
    def __init__(self, state_path: Optional[Path] = None, env_path: Optional[Path] = None):
        self.state_path = Path(state_path) if state_path else DEFAULT_NOTIFY_STATE_PATH
        self.env_path = Path(env_path) if env_path else (PROJECT_ROOT / ".env")
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock_path = self.state_path.with_suffix(self.state_path.suffix + ".lock")

    def _reload_config(self) -> dict:
        if self.env_path.exists():
            load_dotenv(self.env_path, override=True)
        enabled_raw = os.getenv("FEISHU_NOTIFY_ENABLED", "true").strip().lower()
        enabled = enabled_raw not in ("0", "false", "no", "off")
        webhook = os.getenv("FEISHU_WEBHOOK_URL", "").strip()
        open_id = os.getenv("FEISHU_USER_OPEN_ID", "").strip()
        chat_id = os.getenv("FEISHU_CHAT_ID", "").strip()
        lark_bin = os.getenv("LARK_CLI_BIN", "").strip() or shutil.which("lark-cli") or "/opt/homebrew/bin/lark-cli"
        has_lark_bin = Path(lark_bin).exists()
        return {
            "enabled": enabled,
            "webhook_url": webhook,
            "user_open_id": open_id,
            "chat_id": chat_id,
            "lark_cli_bin": lark_bin if has_lark_bin else "",
        }

    @staticmethod
    def _default_state() -> dict:
        return {"dedup": {}, "notified_fills": [], "notified_submissions": [], "history": []}

    def _load_state(self) -> dict:
        data = read_json_safe(self.state_path, self._default_state)
        return data if isinstance(data, dict) else self._default_state()

    def _save_state(self, state: dict) -> None:
        cutoff = time.time() - 7 * 86400
        state["dedup"] = {k: v for k, v in state.get("dedup", {}).items() if float(v) >= cutoff}
        state["notified_fills"] = list(dict.fromkeys(state.get("notified_fills", [])))[-400:]
        state["notified_submissions"] = list(dict.fromkeys(state.get("notified_submissions", [])))[-400:]
        state["history"] = list(state.get("history", []))[-25:]
        atomic_write_json(self.state_path, state)

    def check_health(self) -> dict:
        cfg = self._reload_config()
        state = self._load_state()
        has_webhook = bool(cfg["webhook_url"])
        has_bot_dm = bool(cfg["lark_cli_bin"] and (cfg["user_open_id"] or cfg["chat_id"]))
        ready = bool(cfg["enabled"] and (has_webhook or has_bot_dm))
        mode = "Webhook + Bot双通道" if (has_webhook and has_bot_dm) else (
            "飞书机器人 Webhook" if has_webhook else ("飞书 OpenAPI Bot 直推 (lark-cli)" if has_bot_dm else "未配置接收目标")
        )
        last_hist = state.get("history", [])[-1] if state.get("history") else None
        target_masked = (
            f"chat:{cfg['chat_id'][:10]}..."
            if cfg["chat_id"]
            else (f"open_id:{cfg['user_open_id'][:10]}..." if cfg["user_open_id"] else "待配置")
        )
        return {
            "broker": "飞书实时交易卡片推送网关 (Feishu Mobile Push)",
            "ready": ready,
            "enabled": cfg["enabled"],
            "transport_mode": mode,
            "target": target_masked,
            "last_delivery": last_hist,
            "delivered_count": len(state.get("history", [])),
            "setup_guide": [
                f"推送通道: {mode} ({'已就绪 · 手机秒级触达' if ready else '请在 .env 配置 FEISHU_USER_OPEN_ID 或 FEISHU_WEBHOOK_URL'})",
                "覆盖事件: 自动委托发单 · 挂单成交回报 · 60秒超时对手价追单 · 盘中ATR止损/熔断 · 网关异常告警",
                f"最近状态: {(last_hist['ts'] + ' · ' + last_hist['title'] + (' [送达]' if last_hist.get('ok') else ' [失败: ' + str(last_hist.get('error', ''))[:40] + ']')) if last_hist else '尚无历史推送，可点击右上角「飞书测试」即时验证'}",
            ],
        }

    @staticmethod
    def build_interactive_card(title: str, markdown_body: str, level: str = "INFO", subtitle: str = "") -> dict:
        template = _COLOR_BY_LEVEL.get(level.upper(), "blue")
        now_s = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        elements: List[dict] = []
        if subtitle:
            elements.append(
                {
                    "tag": "div",
                    "text": {"tag": "lark_md", "content": f"**{subtitle}**"},
                }
            )
        elements.append(
            {
                "tag": "div",
                "text": {"tag": "lark_md", "content": markdown_body},
            }
        )
        elements.append({"tag": "hr"})
        elements.append(
            {
                "tag": "note",
                "elements": [
                    {
                        "tag": "plain_text",
                        "content": f"AH-Quant-Alpha 机构级双市场量化终端 · {now_s} · PAPER ONLY",
                    }
                ],
            }
        )
        return {
            "config": {"wide_screen_mode": True},
            "header": {
                "template": template,
                "title": {"tag": "plain_text", "content": title},
            },
            "elements": elements,
        }

    def send_card(
        self,
        title: str,
        markdown_body: str,
        level: str = "INFO",
        subtitle: str = "",
        dedup_key: Optional[str] = None,
        cooldown_seconds: int = 300,
    ) -> dict:
        """
        Deliver an interactive Feishu notification card with automatic deduplication.
        Never raises exceptions into trading loops.
        """
        cfg = self._reload_config()
        now_ts = time.time()

        if not cfg["enabled"]:
            return {"ok": False, "skipped": True, "reason": "FEISHU_NOTIFY_ENABLED=false"}

        with FileLock(self._lock_path):
            state = self._load_state()
            if dedup_key:
                prev_ts = float(state.get("dedup", {}).get(dedup_key, 0.0))
                if (now_ts - prev_ts) < float(cooldown_seconds):
                    return {"ok": True, "skipped": True, "reason": "deduplicated_within_cooldown"}

        card = self.build_interactive_card(title=title, markdown_body=markdown_body, level=level, subtitle=subtitle)
        ok = False
        transport_used = "none"
        err_msg = ""
        msg_id = ""

        # 1. Webhook transport (if configured)
        if cfg["webhook_url"]:
            transport_used = "webhook"
            try:
                sess = requests.Session()
                sess.trust_env = False
                resp = sess.post(
                    cfg["webhook_url"],
                    json={"msg_type": "interactive", "card": card},
                    timeout=6,
                )
                data = resp.json()
                if resp.status_code == 200 and data.get("code", 0) == 0:
                    ok = True
                else:
                    err_msg = f"webhook error: {data}"
            except Exception as exc:
                err_msg = f"webhook exception: {exc}"

        # 2. Local `lark-cli` Bot OpenAPI transport
        if not ok and cfg["lark_cli_bin"] and (cfg["chat_id"] or cfg["user_open_id"]):
            transport_used = "lark_cli_bot"
            recv_type = "chat_id" if cfg["chat_id"] else "open_id"
            recv_id = cfg["chat_id"] if cfg["chat_id"] else cfg["user_open_id"]
            sub_env = dict(os.environ)
            sub_env["LARKSUITE_CLI_NO_UPDATE_NOTIFIER"] = "1"
            sub_env["LARKSUITE_CLI_NO_SKILLS_NOTIFIER"] = "1"
            # Direct domestic access to open.feishu.cn avoids local proxy hiccups
            sub_env["NO_PROXY"] = "open.feishu.cn,feishu.cn,larksuite.com,127.0.0.1,localhost"
            sub_env["no_proxy"] = sub_env["NO_PROXY"]

            try:
                target_flag = "--chat-id" if cfg["chat_id"] else "--user-id"
                idem_key = (dedup_key or f"ahq-{int(now_ts * 1000)}")[:48]
                cmd = [
                    cfg["lark_cli_bin"],
                    "im",
                    "+messages-send",
                    "--as",
                    "bot",
                    target_flag,
                    recv_id,
                    "--msg-type",
                    "interactive",
                    "--content",
                    json.dumps(card, ensure_ascii=False),
                    "--idempotency-key",
                    idem_key,
                ]
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=10, env=sub_env)
                stdout_s = (proc.stdout or "").strip()
                if proc.returncode == 0 and stdout_s:
                    parsed = json.loads(stdout_s)
                    if parsed.get("ok") is True or parsed.get("code", -1) == 0:
                        ok = True
                        msg_id = str(parsed.get("data", {}).get("message_id", ""))
                    else:
                        err_msg = f"resp={stdout_s[:180]}"
                else:
                    err_msg = (proc.stderr or stdout_s or f"exit={proc.returncode}").strip()[:200]
            except Exception as exc:
                err_msg = f"lark-cli exception: {exc}"

            # Fallback to `im +messages-send --markdown` if raw card call failed
            if not ok:
                try:
                    target_flag = "--chat-id" if cfg["chat_id"] else "--user-id"
                    fallback_cmd = [
                        cfg["lark_cli_bin"],
                        "im",
                        "+messages-send",
                        "--as",
                        "bot",
                        target_flag,
                        recv_id,
                        "--markdown",
                        f"**{title}**\n{markdown_body}",
                    ]
                    proc2 = subprocess.run(fallback_cmd, capture_output=True, text=True, timeout=10, env=sub_env)
                    out2 = (proc2.stdout or "").strip()
                    if proc2.returncode == 0 and '"ok": true' in out2.lower():
                        ok = True
                        err_msg = ""
                    elif out2:
                        err_msg = out2[:220]
                except Exception as exc2:
                    err_msg = f"{err_msg}; fallback: {exc2}"[:220]

        record = {
            "ts": dt.datetime.now().isoformat(timespec="seconds"),
            "title": title,
            "level": level,
            "transport": transport_used,
            "ok": ok,
            "message_id": msg_id,
            "error": "" if ok else err_msg,
        }
        with FileLock(self._lock_path):
            latest_state = self._load_state()
            if ok and dedup_key:
                latest_state.setdefault("dedup", {})[dedup_key] = now_ts
            latest_state.setdefault("history", []).append(record)
            self._save_state(latest_state)
        return record

    def notify_orders_submitted(self, orders: List[dict], account_label: str, fx_hkdcny: float = 0.852) -> Optional[dict]:
        if not orders:
            return None
        state = self._load_state()
        ordered_seen = list(dict.fromkeys(state.get("notified_submissions", [])))
        seen_set = set(ordered_seen)
        fresh = [o for o in orders if str(o.get("order_id", "")) not in seen_set and "error" not in o]
        if not fresh:
            return None

        batch = fresh[:8]
        lines = []
        tot_cny = 0.0
        sent_ids: List[str] = []
        for o in batch:
            oid = str(o.get("order_id", ""))
            side = o.get("side", "BUY")
            sym = o.get("symbol", "")
            name = o.get("name", sym)
            qty = int(o.get("qty", 0))
            px = float(o.get("fill_price") or o.get("ref_price") or 0.0)
            ccy = o.get("currency", "HKD")
            cny_val = abs(float(o.get("net_cash_delta_cny", qty * px * (fx_hkdcny if ccy == "HKD" else 1.0))))
            tot_cny += cny_val
            lines.append(f"- **{side}** `{sym}` ({name}) · `{qty:,}股` @ `{ccy} {px:.3f}` (约 `¥{cny_val:,.0f}`)")
            if oid:
                sent_ids.append(oid)

        body = (
            f"**账户通道**：{account_label}\n"
            f"**新增委托**：共 `{len(batch)}` 笔 · 合计约 `¥{tot_cny:,.2f}`\n\n"
            + "\n".join(lines)
        )
        res = self.send_card(
            title=f"策略自动发单通知 · {len(batch)}笔委托已提交",
            markdown_body=body,
            level="ORDER",
            dedup_key=f"sub_{'_'.join(sorted(sent_ids))}",
            cooldown_seconds=60,
        )
        if res.get("ok") or res.get("skipped"):
            with FileLock(self._lock_path):
                latest_state = self._load_state()
                merged = list(dict.fromkeys(latest_state.get("notified_submissions", []) + sent_ids))[-400:]
                latest_state["notified_submissions"] = merged
                self._save_state(latest_state)
        return res

    def detect_and_notify_fills(self, orders: List[dict], account_label: str) -> Optional[dict]:
        """Notify newly filled orders (each `order_id` notified strictly once across daemon restarts)."""
        state = self._load_state()
        ordered_notified = list(dict.fromkeys(state.get("notified_fills", [])))
        notified_set = set(ordered_notified)
        newly_filled = []
        for o in orders:
            oid = str(o.get("order_id", ""))
            if not oid or oid in notified_set:
                continue
            st_u = str(o.get("status", "")).upper()
            raw_u = str(o.get("raw_status", st_u)).upper()
            exec_q = int(o.get("executed_qty", o.get("qty", 0)) or 0)
            if st_u == "FILLED" or (raw_u == "PARTIALWITHDRAWAL" and exec_q > 0):
                newly_filled.append(o)
        if not newly_filled:
            return None

        batch = newly_filled[:8]
        lines = []
        sent_ids: List[str] = []
        for o in batch:
            oid = str(o["order_id"])
            sent_ids.append(oid)
            ccy = o.get("currency", "HKD")
            px = float(o.get("fill_price") or o.get("ref_price") or 0.0)
            fill_q = int(o.get("executed_qty") or o.get("qty") or 0)
            fx_r = float(o.get("fx_rate", 0.852) or 0.852)
            cny_val = abs(float(o.get("net_cash_delta_cny", fill_q * px * (fx_r if ccy == "HKD" else 1.0))))
            lines.append(
                f"- **{o.get('side')} 成交** `{o.get('symbol')}` ({o.get('name', '')}) · "
                f"`{fill_q:,}股` @ `{ccy} {px:.3f}` (`¥{cny_val:,.2f}`)"
            )

        body = f"**账户通道**：{account_label}\n**成交笔数**：`{len(batch)}` 笔\n\n" + "\n".join(lines)
        res = self.send_card(
            title=f"模拟盘成交通知 · {len(batch)}笔订单已撮合",
            markdown_body=body,
            level="FILL",
            dedup_key=f"fill_{'_'.join(sorted(sent_ids))}",
            cooldown_seconds=60,
        )
        if res.get("ok") or res.get("skipped"):
            with FileLock(self._lock_path):
                latest_state = self._load_state()
                merged = list(dict.fromkeys(latest_state.get("notified_fills", []) + sent_ids))[-400:]
                latest_state["notified_fills"] = merged
                self._save_state(latest_state)
        return res

    def notify_order_chased(
        self,
        symbol: str,
        name: str,
        side: str,
        qty: int,
        old_price: float,
        new_price: float,
        attempt: int,
        old_order_id: str,
        new_order_id: str,
        is_urgent_stop: bool = False,
    ) -> dict:
        tag = "止损紧急追单" if is_urgent_stop else "60秒未成交对手价追单"
        body = (
            f"**触发机制**：{tag} (第 `{attempt}` 次改单补报)\n"
            f"**交易标的**：**{side}** `{symbol}` ({name}) · `{qty:,}股`\n"
            f"**报价调整**：`HKD {old_price:.3f}` → **`HKD {new_price:.3f}`** (实时对手档可成交限价)\n"
            f"**单号追踪**：`#{old_order_id}` → `#{new_order_id}`"
        )
        return self.send_card(
            title=f"{tag} · {symbol} 第{attempt}次重报",
            markdown_body=body,
            level="STOP_LOSS" if is_urgent_stop else "CHASE",
            dedup_key=f"chase_{old_order_id}_{attempt}",
            cooldown_seconds=30,
        )

    def notify_stop_loss(
        self,
        symbol: str,
        name: str,
        qty: int,
        trigger_price: float,
        stop_line: float,
        limit_price: float,
        account_label: str,
    ) -> dict:
        body = (
            f"**账户通道**：{account_label}\n"
            f"**风控标的**：**SELL** `{symbol}` ({name}) · `{qty:,}股`\n"
            f"**触发条件**：现价 `{trigger_price:.3f}` 跌破 ATR 吊灯止损线 `{stop_line:.3f}`\n"
            f"**执行报价**：对手买一档可成交限价单 **`{limit_price:.3f}`** (附 60 秒自动追单保障)"
        )
        return self.send_card(
            title=f"盘中风控止损触发 · {symbol} 清仓保护",
            markdown_body=body,
            level="STOP_LOSS",
            dedup_key=f"stop_{account_label}_{symbol}_{dt.date.today().isoformat()}",
            cooldown_seconds=3600,
        )

    def notify_system_alert(self, error_summary: str, context: str = "守护进程异常") -> dict:
        body = (
            f"**告警模块**：{context}\n"
            f"**异常详情**：`{error_summary[:280]}`\n"
            f"**自动处置**：守护进程保持指数退避重试，模拟盘物理隔离锁正常开启。"
        )
        return self.send_card(
            title=f"量化系统运行告警 · {context}",
            markdown_body=body,
            level="ERROR",
            dedup_key=f"err_{context}_{error_summary[:48]}",
            cooldown_seconds=1800,
        )


_SHARED_NOTIFIER: Optional[FeishuNotifier] = None


def get_notifier() -> FeishuNotifier:
    global _SHARED_NOTIFIER
    if _SHARED_NOTIFIER is None:
        _SHARED_NOTIFIER = FeishuNotifier()
    return _SHARED_NOTIFIER
