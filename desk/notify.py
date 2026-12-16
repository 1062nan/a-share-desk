"""desk/notify.py — 企业微信群机器人 Webhook 推送（手机可读 Markdown 卡片 + 4096 字节分片 + SSRF 防护）。"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import sys
from typing import Any
from urllib.parse import parse_qs, urlsplit

import requests

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_CONFIG = Path(os.environ.get("DESK_STATE", ROOT / "paper" / "state")) / "my_desk.json"
DEFAULT_REPORT = Path(os.environ.get("DESK_REPORTS", ROOT / "reports")) / "my_desk.json"
WECOM_MAX_BYTES = 3900


def validate_wecom_webhook(url: str) -> str:
    raw = str(url or "").strip()
    parsed = urlsplit(raw)
    if parsed.scheme != "https" or parsed.hostname != "qyapi.weixin.qq.com" or parsed.path != "/cgi-bin/webhook/send":
        raise ValueError("企微 Webhook 地址无效，须为 https://qyapi.weixin.qq.com/cgi-bin/webhook/send?key=... 格式")
    qs = parse_qs(parsed.query)
    key = (qs.get("key") or [""])[0].strip()
    if not key:
        raise ValueError("企微 Webhook 缺少有效的 key 参数")
    return raw


def mask_webhook(url: str) -> str:
    raw = str(url or "").strip()
    if not raw:
        return ""
    def _mask_key(m: re.Match[str]) -> str:
        val = m.group(2)
        masked = f"{val[:4]}****{val[-4:]}" if len(val) >= 10 else "****"
        return f"{m.group(1)}{masked}"

    return re.sub(r"(key=)([^&\s]+)", _mask_key, raw)


def _utf8_len(s: str) -> int:
    return len(s.encode("utf-8"))


def _split_chunks(lines: list[str], title_prefix: str, max_bytes: int = WECOM_MAX_BYTES) -> list[str]:
    max_b = max(400, int(max_bytes))
    raw_chunks: list[list[str]] = []
    cur: list[str] = []
    reserve = 48  # 预留分页标题字节
    cur_bytes = 0

    for ln in lines:
        add_b = _utf8_len(ln) + (1 if cur else 0)
        if cur and cur_bytes + add_b > max_b - reserve:
            raw_chunks.append(cur)
            cur = [ln]
            cur_bytes = _utf8_len(ln)
        else:
            cur.append(ln)
            cur_bytes += add_b
    if cur:
        raw_chunks.append(cur)

    if len(raw_chunks) <= 1:
        text = "\n".join(raw_chunks[0]) if raw_chunks else title_prefix
        if _utf8_len(text) <= max_b:
            return [text]

    total = len(raw_chunks)
    out: list[str] = []
    for idx, chunk_lines in enumerate(raw_chunks, 1):
        head = f"{title_prefix}（{idx}/{total}）" if total > 1 else ""
        filtered = [ln for ln in chunk_lines if not (idx == 1 and ln == title_prefix)]
        body = (head + "\n" if head else "") + "\n".join(filtered)
        while _utf8_len(body) > max_b:
            body = body[:-1]
        out.append(body)
    return out


def format_wecom_markdown(rep: dict[str, Any], max_bytes: int = WECOM_MAX_BYTES) -> list[str]:
    """将个人风控报告格式化为企业微信手机端易读的 Markdown 卡片列表（自动按 ≤3900 UTF-8 字节分片）。"""
    acc = rep.get("account") or {}
    plan = rep.get("next_day_plan") or {}
    after = plan.get("after_priority_1_2") or {}
    indices = rep.get("indices") or {}
    holdings_by_code = {h["code"]: h for h in (rep.get("holdings") or [])}
    actions = plan.get("actions") or []
    for_date = str(plan.get("for_date") or rep.get("next_trade_date") or "次日")

    title_line = f"## 📋 A股操作指导（{for_date}）"
    lines: list[str] = [
        title_line,
        f"> 🕒 `{rep.get('generated_at', '—')}` ｜ 模式 `{rep.get('mode', '—')}`",
        f"> 💰 权益 **¥{acc.get('equity', 0):,.2f}** · 仓位 **{acc.get('position_ratio', 0):.1%}** · 现金 **¥{acc.get('cash', 0):,.2f}**",
    ]

    if acc.get("floor_breached"):
        lines.append(
            f"> <font color=\"warning\">⛔ 已触及 15% 硬地板 ¥{acc.get('equity_floor', 0):,.2f}（暂停新开仓）</font>"
        )
    else:
        lines.append(
            f"> <font color=\"info\">🛡 15%硬地板 ¥{acc.get('equity_floor', 0):,.2f}（缓冲 ¥{acc.get('remaining_dd_budget', 0):,.0f}）</font>"
        )

    lines.append(
        f"> ⚡ 2×ATR同步风险 **¥{acc.get('total_2atr_stop_risk', 0):,.0f} ({acc.get('total_2atr_stop_risk_pct', 0):.2%})**"
    )

    idx_parts = []
    for k, short in (("csi300", "沪深300"), ("chinext", "创业板"), ("star50", "科创50")):
        it = indices.get(k) or {}
        if it.get("price") is not None:
            chg = it.get("chg_pct")
            chg_s = f" {chg:+.2%}" if chg is not None else ""
            idx_parts.append(f"{short} `{it['price']}`{chg_s}")
    if idx_parts:
        lines.append(f"> 📊 {' ｜ '.join(idx_parts)}")

    sells = [a for a in actions if a.get("side") == "sell"]
    holds = [a for a in actions if a.get("side") == "hold"]
    watches = [a for a in actions if a.get("side") in ("watch", "buy")]

    lines.append("")
    if sells:
        lines.append(f"<font color=\"warning\">**🔥 优先减仓/退出（{len(sells)} 笔）**</font>")
        for a in sells:
            lines.append(
                f"> **{a['code']} {a['name']}**（{a['board_label']}·{a['sector']}）：<font color=\"warning\">**{a['action']} {a['suggested_qty']:,} 股**</font>"
            )
            lines.append(f"> 触发：{a['trigger_zone']}")
            lines.append(f"> 止损：`{a['stop_line']}` ｜ {a['lot_note']}")
        lines.append(
            f"✅ 执行后预期：{acc.get('holdings_count')}→**{after.get('holdings_count')}只** · 回笼 **¥{after.get('cash_freed', 0):,.0f}**（现金 **¥{after.get('cash', 0):,.0f}**，仓位 **{after.get('position_ratio', 0):.1%}**，风险 **{after.get('total_2atr_stop_risk_pct', 0):.2%}**）"
        )
    else:
        lines.append("<font color=\"info\">**✅ 当前无强制减仓动作，按防守线持有观察**</font>")

    if holds:
        lines.append("")
        lines.append(f"**🛡 持有防守（{len(holds)} 只）**")
        for a in holds:
            h = holdings_by_code.get(a["code"]) or {}
            px_s = f"`{h['last']:.2f}` " if h.get("last") is not None else ""
            qty_s = f"{h['qty']:,}股" if h.get("qty") else ""
            clr = "warning" if "谨慎" in str(a.get("action", "")) else "info"
            lines.append(
                f"- **{a['code']} {a['name']}** {px_s}{qty_s}｜<font color=\"{clr}\">{a['action']}</font>｜防线 `{a['stop_line']}`"
            )

    if watches:
        lines.append("")
        lines.append(f"**👀 重点自选（{len(watches)} 只）**")
        for a in watches:
            if a.get("side") == "buy":
                lines.append(
                    f"- <font color=\"info\">**买入候选 {a['code']} {a['name']}**</font>：≤ `{a['suggested_qty']:,}` 股｜{a['trigger_zone']}｜止损 `{a['stop_line']}`"
                )
            else:
                lines.append(
                    f"- <font color=\"comment\">{a['code']} {a['name']}：{a['action']}｜{a['trigger_zone']}</font>"
                )

    lines.append("")
    lines.append(
        f"<font color=\"comment\">📌 仅研究与人工确认参考（不自动下单）；权益逼近 ¥{acc.get('equity_floor', 0):,.2f} 触发15%硬地板停开新仓。</font>"
    )
    return _split_chunks(lines, title_line, max_bytes=max_bytes)


def send_wecom_markdown(webhook_url: str, chunks: list[str] | str, timeout: float = 10.0) -> dict[str, Any]:
    url = validate_wecom_webhook(webhook_url)
    msg_list = [chunks] if isinstance(chunks, str) else list(chunks)
    if not msg_list:
        raise ValueError("推送内容不能为空")

    sent_bytes: list[int] = []
    for idx, content in enumerate(msg_list, 1):
        try:
            r = requests.post(
                url,
                json={"msgtype": "markdown", "markdown": {"content": content}},
                timeout=timeout,
            )
            r.raise_for_status()
            data = r.json()
        except Exception as exc:  # noqa: BLE001
            err = repr(exc).replace(url, mask_webhook(url))
            raise ValueError(f"企微第 {idx} 段推送网络失败：{err[:180]}") from exc
        if int(data.get("errcode", -1)) != 0:
            raise ValueError(f"企微返回错误（errcode={data.get('errcode')}）：{data.get('errmsg')}")
        sent_bytes.append(_utf8_len(content))

    return {"ok": True, "chunks": len(sent_bytes), "bytes": sent_bytes, "target": mask_webhook(url)}


def push_personal_plan(rep: dict[str, Any], webhook_url: str = "") -> dict[str, Any]:
    url = (webhook_url or "").strip() or os.environ.get("WECOM_WEBHOOK_URL", "").strip()
    if not url:
        raise ValueError("未配置企微 Webhook，请在网页或设置中填写企微群机器人 Webhook 地址。")
    chunks = format_wecom_markdown(rep)
    return send_wecom_markdown(url, chunks)


def main():
    ap = argparse.ArgumentParser(description="推送个人 A 股次日操作指导到企业微信群机器人 Webhook")
    ap.add_argument("--report", default=str(DEFAULT_REPORT), help="reports/my_desk.json 路径")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG), help="paper/state/my_desk.json 路径（读取 notify.wecom_webhook）")
    ap.add_argument("--webhook", default="", help="显式指定企微 Webhook（默认读取配置或环境变量 WECOM_WEBHOOK_URL）")
    ap.add_argument("--dry-run", action="store_true", help="仅打印格式化后的企微 Markdown，不实际发送")
    a = ap.parse_args()

    rep_path = Path(a.report)
    if not rep_path.exists():
        raise SystemExit(f"report not found: {rep_path} (run uv run python -m desk.personal first)")
    rep = json.loads(rep_path.read_text(encoding="utf-8"))

    if a.dry_run:
        chunks = format_wecom_markdown(rep)
        for i, c in enumerate(chunks, 1):
            print(f"--- chunk {i}/{len(chunks)} ({_utf8_len(c)} bytes) ---")
            print(c)
        return

    webhook = a.webhook.strip()
    if not webhook and Path(a.config).exists():
        cfg = json.loads(Path(a.config).read_text(encoding="utf-8"))
        webhook = str((cfg.get("notify") or {}).get("wecom_webhook") or "").strip()
    res = push_personal_plan(rep, webhook_url=webhook)
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
