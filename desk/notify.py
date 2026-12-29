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


def _infer_exec_type(a: dict[str, Any]) -> str:
    et = str(a.get("exec_type") or "").strip()
    if et:
        return et
    side = a.get("side")
    if side == "sell":
        return "sell_now" if int(a.get("priority", 2)) == 1 else "sell_conditional"
    if side == "buy":
        return "buy_conditional"
    if side == "hold":
        return "hold"
    return "watch"


def format_wecom_markdown(rep: dict[str, Any], max_bytes: int = WECOM_MAX_BYTES) -> list[str]:
    """将个人风控报告格式化为企业微信手机端一目了然的操作指令卡片（自动按 ≤3900 UTF-8 字节分片）。"""
    acc = rep.get("account") or {}
    plan = rep.get("next_day_plan") or {}
    after = plan.get("after_priority_1_2") or {}
    indices = rep.get("indices") or {}
    holdings_by_code = {h["code"]: h for h in (rep.get("holdings") or [])}
    actions = plan.get("actions") or []
    for_date = str(plan.get("for_date") or rep.get("next_trade_date") or "次日")

    sell_now = [a for a in actions if _infer_exec_type(a) == "sell_now"]
    sell_cond = [a for a in actions if _infer_exec_type(a) == "sell_conditional"]
    buys = [a for a in actions if _infer_exec_type(a) == "buy_conditional"]
    holds = [a for a in actions if _infer_exec_type(a) == "hold"]
    watches = [a for a in actions if _infer_exec_type(a) == "watch"]

    headline = str(plan.get("headline") or "").strip()
    if not headline:
        hl_parts: list[str] = []
        if sell_now:
            sn_names = "、".join(f"{a['name']} {a['suggested_qty']:,}股" for a in sell_now)
            hl_parts.append(f"🔴 立即卖出 {len(sell_now)} 只（{sn_names}）")
        else:
            hl_parts.append("✅ 无需立即卖出")
        if sell_cond:
            sc_names = "、".join(f"{a['name']} {a['suggested_qty']:,}股" for a in sell_cond)
            hl_parts.append(f"🟠 设条件卖单 {len(sell_cond)} 只（{sc_names}）")
        if buys:
            hl_parts.append(f"🟢 条件买入 {len(buys)} 只")
        else:
            hl_parts.append("今日不买新股")
        if holds:
            hl_parts.append(f"其余 {len(holds)} 只持仓暂不动")
        headline = " ｜ ".join(hl_parts)

    def _px_meta(a: dict[str, Any]) -> str:
        h = holdings_by_code.get(a["code"]) or {}
        px_parts: list[str] = []
        if h.get("last") is not None:
            seg = f"现价 `{float(h['last']):.2f}`"
            sub: list[str] = []
            if h.get("day_chg_pct") is not None:
                sub.append(f"今日 {float(h['day_chg_pct']):+.2%}")
            if h.get("pnl_pct") is not None:
                sub.append(f"浮盈 {float(h['pnl_pct']):+.1%}")
            if sub:
                seg += f"（{'｜'.join(sub)}）"
            px_parts.append(seg)
        px_parts.append(f"{a['board_label']}·{a['sector']}")
        return "｜".join(px_parts)

    title_line = f"## 📋 A股操作指令（{for_date}）"
    lines: list[str] = [
        title_line,
        f"> ⚡ **今日结论**：{headline}",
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

    idx_parts = []
    for k, short in (("csi300", "沪深300"), ("chinext", "创业板"), ("star50", "科创50")):
        it = indices.get(k) or {}
        if it.get("price") is not None:
            chg = it.get("chg_pct")
            chg_s = f" {chg:+.2%}" if chg is not None else ""
            idx_parts.append(f"{short} `{it['price']}`{chg_s}")
    if idx_parts:
        lines.append(f"> 📊 {' ｜ '.join(idx_parts)}")

    def _fund_badge(code: str) -> str:
        it = holdings_by_code.get(code) or next((w for w in (rep.get("watchlist") or []) if w.get("code") == code), {})
        if not it or not it.get("thesis_status") or it.get("thesis_status") == "unverified":
            return ""
        sc = f" {it['fund_score']}分" if it.get("fund_score") is not None else ""
        return f"｜{it.get('thesis_label')}{sc}"

    if sell_now:
        lines.append("")
        lines.append(
            f"### 🔴 <font color=\"warning\">立即卖出（现在/开盘直接下单，{len(sell_now)} 笔）</font>"
        )
        for a in sell_now:
            h = holdings_by_code.get(a["code"]) or {}
            held_qty = int(h.get("qty") or 0)
            sell_qty = int(a.get("suggested_qty") or 0)
            kind_lbl = "全清" if (held_qty > 0 and sell_qty >= held_qty) else "减仓"
            do_now = str(a.get("do_now") or a.get("trigger_zone") or "")
            lines.append("")
            lines.append(
                f"🔴 **{a['name']}（{a['code']}）** — <font color=\"warning\">**立即卖出 {sell_qty:,} 股{kind_lbl}**</font>"
            )
            lines.append(f"> {_px_meta(a)}{_fund_badge(a['code'])}")
            lines.append(f"> 👉 **怎么做**：<font color=\"warning\">{do_now}</font>")
            lines.append(f"> 📌 原因：{a.get('reason', '')}（{a.get('lot_note', '')}）")

    if sell_cond:
        lines.append("")
        lines.append(
            f"### 🟠 <font color=\"warning\">暂不市价卖 · 设条件卖单（现价先不动，{len(sell_cond)} 笔）</font>"
        )
        for a in sell_cond:
            sell_qty = int(a.get("suggested_qty") or 0)
            upper_t = str(a.get("upper_trigger") or "").strip()
            lower_s = str(a.get("lower_stop") or "").strip()
            lines.append("")
            lines.append(
                f"🟠 **{a['name']}（{a['code']}）** — <font color=\"warning\">**条件卖出 {sell_qty:,} 股**</font>"
            )
            lines.append(f"> {_px_meta(a)}{_fund_badge(a['code'])}")
            if upper_t or lower_s:
                lines.append("> 👉 **现价先不市价卖**，券商 APP 设两头条件单：")
                if upper_t:
                    lines.append(f"> ↗️ **逢高卖**：{upper_t}")
                if lower_s:
                    lines.append(f"> ↘️ **破位止损**：<font color=\"warning\">{lower_s}</font>")
            else:
                lines.append(f"> 👉 **怎么做**：{a.get('do_now') or a.get('trigger_zone') or ''}")
            lines.append(f"> 📌 原因：{a.get('reason', '')}")

    if buys:
        lines.append("")
        lines.append(f"### 🟢 <font color=\"info\">条件买入（{len(buys)} 只）</font>")
        for a in buys:
            lines.append(
                f"- <font color=\"info\">**{a['name']}（{a['code']}）**</font>{_fund_badge(a['code'])}：{a.get('do_now') or a.get('trigger_zone') or ''}"
            )

    lines.append("")
    if not sell_now and not sell_cond:
        lines.append("<font color=\"info\">**✅ 今日无需卖出，现有持仓按防线持有**</font>")
    else:
        lines.append(
            f"<font color=\"info\">✅ 卖出执行后预期：{acc.get('holdings_count')}→**{after.get('holdings_count')}只** · 预计回笼 **¥{after.get('cash_freed', 0):,.0f}** · 现金 **¥{after.get('cash', 0):,.0f}** · 仓位 **{after.get('position_ratio', 0):.1%}** · 风险 **{after.get('total_2atr_stop_risk_pct', 0):.2%}**</font>"
        )

    if holds:
        lines.append("")
        lines.append(f"**⚪ 暂不动 · 继续持有（{len(holds)} 只，今日无需下单）**")
        for a in holds:
            h = holdings_by_code.get(a["code"]) or {}
            px_s = f"`{h['last']:.2f}` " if h.get("last") is not None else ""
            qty_s = f"{h['qty']:,}股" if h.get("qty") else ""
            act = str(a.get("action") or "")
            tag_s = "（核心宽防线）" if "60日" in act else ("（冲高可减）" if "继续持有" in act else ("（守MA20）" if "MA20" in act else "（盯紧止损）"))
            lines.append(
                f"- **{a['code']} {a['name']}** {px_s}{qty_s}｜不破 `{a['stop_line']}` 继续拿着{tag_s}"
            )

    if watches:
        lines.append("")
        lines.append(f"**⏸ 重点自选 · 今日不买（{len(watches)} 只）**")
        if all("上限" in str(a.get("action") or "") for a in watches):
            watch_names = "、".join(f"{a['name']}({a['code']})" for a in watches)
            lines.append(
                f"<font color=\"comment\">原因：持仓超目标上限（先按上方清单缩仓后再买）：{watch_names}</font>"
            )
        else:
            for a in watches:
                lines.append(
                    f"- <font color=\"comment\">{a['code']} {a['name']}：{a.get('do_now') or a.get('action') or ''}</font>"
                )

    fund = rep.get("fundamentals")
    if isinstance(fund, dict):
        lines.append("")
        lines.append("### 🏛️ 基本面与政策速览")
        if fund.get("macro_policy_summary"):
            lines.append(f"> {fund['macro_policy_summary'][:140]}")
        if fund.get("broken_codes"):
            lines.append(f"> <font color=\"warning\">⚠️ 排雷红线：{', '.join(fund['broken_codes'])}</font>")
        urgent_ul = [
            f"{x['name']}({x['urgent_unlock'].get('days_left')}天后解禁)"
            for x in list(rep.get("holdings") or []) + list(rep.get("watchlist") or [])
            if isinstance(x.get("urgent_unlock"), dict)
        ]
        if urgent_ul:
            lines.append(f"> <font color=\"warning\">⏳ 临近解禁：{'、'.join(urgent_ul[:4])}</font>")

    lines.append("")
    lines.append(
        f"<font color=\"comment\">🕒 `{rep.get('generated_at', '—')}` ｜ 仅研究参考（不自动下单）；权益逼近 ¥{acc.get('equity_floor', 0):,.2f} 停开新仓。</font>"
    )
    return _split_chunks(lines, title_line, max_bytes=max_bytes)


def format_monitor_wecom_markdown(monitor_res: dict[str, Any], max_bytes: int = WECOM_MAX_BYTES) -> list[str]:
    """将盘中实时行情与个股新闻监控结果格式化为企业微信 Markdown 提醒卡片（自动 ≤3900 字节分片）。"""
    ts = str(monitor_res.get("timestamp") or "")
    hhmm = ts[11:16] if len(ts) >= 16 and ts[10] in ("T", " ") else (ts or "实时")
    acc = monitor_res.get("account") or {}
    indices = monitor_res.get("indices") or {}
    alerts = monitor_res.get("alerts") or []
    news = monitor_res.get("news") or []
    snapshots = monitor_res.get("holdings_snapshot") or []
    interval_min = int(monitor_res.get("interval_minutes") or 15)

    if isinstance(monitor_res.get("triggered_categories"), list):
        raw_cats = [str(c) for c in monitor_res["triggered_categories"]]
    else:
        raw_cats = [str(a.get("category") or "action") for a in alerts]
        if news:
            raw_cats.append("news")
    cats = [c for c in ("action", "anomaly", "news") if c in raw_cats]

    if cats == ["action"]:
        title_line = f"## 🎯 A股盘中操作提醒（{hhmm}）"
    elif cats == ["anomaly"]:
        title_line = f"## ⚡ A股盘中行情异动（{hhmm}）"
    elif cats == ["news"]:
        title_line = f"## 📰 A股个股公告与新闻汇总（{hhmm}）"
    elif len(cats) >= 2:
        cat_lbl = {"action": "操作", "anomaly": "异动", "news": "新闻"}
        title_line = f"## 📡 A股盘中监控（{'+'.join(cat_lbl[c] for c in cats)} · {hhmm}）"
    else:
        title_line = f"## 📡 A股盘中行情快照（{hhmm}）"

    day_pnl = acc.get("day_pnl_est")
    pnl_s = f" · 今日估盈亏 **{float(day_pnl):+,.0f}**" if day_pnl is not None else ""
    lines: list[str] = [
        title_line,
        f"> 💰 权益 **¥{acc.get('equity', 0):,.0f}**{pnl_s} · 仓位 **{acc.get('position_ratio', 0):.1%}** · 现金 **¥{acc.get('cash', 0):,.0f}**",
    ]
    if acc.get("floor_breached"):
        lines.append(f"> <font color=\"warning\">⛔ 已触及 15% 硬地板 ¥{acc.get('equity_floor', 0):,.0f}（暂停新开仓）</font>")
    else:
        lines.append(f"> <font color=\"info\">🛡 15%硬地板 ¥{acc.get('equity_floor', 0):,.0f}（缓冲 ¥{acc.get('remaining_dd_budget', 0):,.0f}）</font>")

    idx_parts = []
    for k, short in (("csi300", "沪深300"), ("chinext", "创业板"), ("star50", "科创50")):
        it = indices.get(k) or {}
        if it.get("price") is not None:
            chg = it.get("chg_pct")
            chg_s = f" {chg:+.2%}" if chg is not None else ""
            idx_parts.append(f"{short} `{it['price']}`{chg_s}")
    if idx_parts:
        lines.append(f"> 📊 {' ｜ '.join(idx_parts)}")

    lines.append("")
    if alerts:
        alert_cats = {str(a.get("category") or "action") for a in alerts}
        if "action" in alert_cats:
            lines.append(f"### 🚨 <font color=\"warning\">即时操作提醒（{len(alerts)} 条）</font>")
        elif "anomaly" in alert_cats:
            lines.append(f"### ⚡ <font color=\"warning\">盘中行情异动（{len(alerts)} 条）</font>")
        else:
            lines.append(f"### 📰 <font color=\"warning\">重点公告/新闻提醒（{len(alerts)} 条）</font>")
        level_icon = {"critical": "🔴", "action": "🟠", "watch": "⚡"}
        for al in alerts:
            icon = level_icon.get(str(al.get("level") or "watch"), "⚡")
            code = str(al.get("code") or "")
            name = str(al.get("name") or "")
            if code and code != "ACCOUNT":
                px_s = f"`{float(al['price']):.2f}` " if al.get("price") is not None else ""
                chg_s = f"({float(al['chg_pct']):+.2%}) " if al.get("chg_pct") is not None else ""
                head = f"{icon} **{name}（{code}）** {px_s}{chg_s}— <font color=\"warning\">**{al.get('headline', '')}**</font>"
            else:
                head = f"{icon} <font color=\"warning\">**{al.get('headline', '')}**</font>"
            lines.append("")
            lines.append(head)
            if al.get("guidance"):
                lines.append(f"> 💡 指引：{al['guidance']}")
    else:
        lines.append("<font color=\"info\">✅ 持仓暂未触发止损/急跌/反抽卖窗，继续按防守线观察</font>")

    if news:
        lines.append("")
        lines.append(f"### 📰 个股最新公告与新闻（{len(news)} 条）")
        for n in news:
            sent = str(n.get("sentiment") or "neutral")
            kind = str(n.get("kind") or "news")
            if sent == "bearish":
                badge = "<font color=\"warning\">[利空/风险]</font>"
            elif sent == "bullish":
                badge = "<font color=\"info\">[利好/催化]</font>"
            elif kind == "announcement":
                badge = "[公告]"
            else:
                badge = "<font color=\"comment\">[资讯]</font>"
            title_clean = str(n.get("title") or "").replace("[", "【").replace("]", "】")
            url = str(n.get("url") or "").strip()
            t_short = str(n.get("time_short") or "")
            s_lbl = str(n.get("stock_label") or n.get("code") or "")
            title_part = f"[{title_clean}]({url})" if url.startswith(("http://", "https://")) else title_clean
            lines.append(f"- {badge} **{s_lbl}**（{t_short}）：{title_part}")

    if snapshots:
        lines.append("")
        lines.append("**📊 重点持仓实时快照**")
        tier_map = {"core": "核心", "broken_exit": "排雷", "legacy_deep": "旧仓", "swing": "波段"}
        status_icon_map = {"strong": "🟢", "intact": "🔵", "watch": "🟡", "broken": "🔴"}
        for s in snapshots[:12]:
            px = float(s.get("price") or 0.0)
            chg_pct = float(s.get("chg_pct") or 0.0)
            tier_short = tier_map.get(str(s.get("effective_tier") or ""), "")
            t_status = str(s.get("thesis_status") or "")
            f_sc = s.get("fund_score")
            fund_s = ""
            if t_status and t_status != "unverified":
                ic = status_icon_map.get(t_status, "⚪")
                fund_s = f"{ic}{int(f_sc)}分" if f_sc is not None else ic
            ul_days = s.get("urgent_unlock_days")
            if ul_days is not None:
                fund_s += f"({int(ul_days)}天解禁)"
            meta_tag = f"[{tier_short}{'·' if (tier_short and fund_s) else ''}{fund_s}]" if (tier_short or fund_s) else ""
            dist = s.get("dist_stop_pct")
            stop_lbl = str(s.get("hard_stop_source") or "止损")
            dist_s = f"｜距{stop_lbl} {float(dist):+.1%}" if dist is not None else ""
            tag_prefix = f" {meta_tag}" if meta_tag else ""
            if s.get("is_priority_exit"):
                p_icon = "🔴" if int(s.get("priority", 2)) == 1 else "🟠"
                lines.append(
                    f"- {p_icon} <font color=\"warning\">**{s['code']} {s['name']}**</font>{tag_prefix} `{px:.2f}` ({chg_pct:+.2%}){dist_s}｜**{s.get('action', '优先退出')}**"
                )
            else:
                lines.append(
                    f"- **{s['code']} {s['name']}**{tag_prefix} `{px:.2f}` ({chg_pct:+.2%}){dist_s}"
                )

    lines.append("")
    pi = monitor_res.get("push_intervals")
    if isinstance(pi, dict):
        def _fmt_pi(val: Any) -> str:
            try:
                iv = int(val)
            except (TypeError, ValueError):
                return "—"
            return "关" if iv <= 0 else f"{iv}m"
        lines.append(
            f"<font color=\"comment\">⏱ 推送间隔：操作 {_fmt_pi(pi.get('action'))} · 异动 {_fmt_pi(pi.get('anomaly'))} · 新闻 {_fmt_pi(pi.get('news'))}｜仅研究与人工确认参考，绝不自动下单。</font>"
        )
    else:
        lines.append(f"<font color=\"comment\">⏱ 每 {interval_min} 分钟巡检｜仅研究与人工确认参考，绝不自动下单。</font>")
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


def push_monitor_report(monitor_res: dict[str, Any], webhook_url: str = "") -> dict[str, Any]:
    url = (webhook_url or "").strip() or os.environ.get("WECOM_WEBHOOK_URL", "").strip()
    if not url:
        raise ValueError("未配置企微 Webhook，请在网页或设置中填写企微群机器人 Webhook 地址。")
    chunks = format_monitor_wecom_markdown(monitor_res)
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
