"""desk/monitor.py — 每 X 分钟监控个股实时行情与最新公告/新闻，给出即时操作指引并推送企业微信。

原则：
- 纯代码确定性规则触发，不依赖模型拍板，绝不触碰任何实盘下单密钥。
- 无硬编码私有股票或 Webhook；动态读取 paper/state/my_desk.json 中的 holdings 与 watchlist。
- 内置 A 股交易时段判断、新闻已读去重、同规则冷却防刷屏。
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
import html
import json
import math
import os
from pathlib import Path
import re
import sys
import threading
import time
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backtests import ashare  # noqa: E402
from desk import jobs, notify  # noqa: E402

TZ = ZoneInfo("Asia/Shanghai")
DEFAULT_STATE = Path(os.environ.get("DESK_STATE", ROOT / "paper" / "state"))
DEFAULT_DATA = Path(os.environ.get("DESK_DATA", ROOT / "data"))
DEFAULT_REPORTS = Path(os.environ.get("DESK_REPORTS", ROOT / "reports"))
_MONITOR_LOCK = threading.Lock()
_HTTP_HEADERS = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
}

RULE_CATEGORY: dict[str, str] = {
    "floor_breach": "action",
    "stop_breach": "action",
    "close_confirm_exit": "action",
    "tp1_reached": "action",
    "exit_rebound_window": "action",
    "ma20_break": "action",
    "close_confirm_buy": "action",
    "intraday_plunge": "anomaly",
    "intraday_surge": "anomaly",
    "watch_breakout": "anomaly",
    "bearish_news": "news",
    "key_news": "news",
}

DEFAULT_MONITOR_CONFIG: dict[str, Any] = {
    "enabled": False,
    "interval_minutes": 15,
    "action_interval_minutes": 30,
    "anomaly_interval_minutes": 60,
    "news_interval_minutes": 60,
    "only_on_alert": True,
    "trading_hours_only": True,
    "drop_alert_pct": 0.04,
    "surge_alert_pct": 0.04,
    "cooldown_minutes": 60,
    "include_news": True,
}

_GENERIC_SECTOR_WORDS = {"未分类", "待分类", "自选", "其他", "综合", "板块", "概念"}
_BEARISH_KWS = (
    "减持", "立案", "调查", "处罚", "问询函", "警示函", "监管函", "亏损", "预亏",
    "下修", "违约", "冻结", "终止", "质押", "爆雷", "退市", "停牌", "暴跌", "重挫",
    "跌停", "大跌", "利空", "业绩下滑", "净利下降", "同比下降", "诉讼", "仲裁",
    "违规", "合规难题", "质疑",
)
_BULLISH_KWS = (
    "中标", "签约", "战略合作", "预增", "扭亏", "回购", "增持", "分红", "获批",
    "批文", "大额订单", "重大合同", "发布新产品", "新品", "涨停", "直线拉升", "大涨",
    "量产", "利好", "高增长", "净利润增长", "同比增长", "登顶",
)


def parse_monitor_config(raw: Any) -> dict[str, Any]:
    d = dict(DEFAULT_MONITOR_CONFIG)
    if not isinstance(raw, dict):
        return d

    def _num(key: str, default: float, lo: float, hi: float) -> float:
        try:
            v = float(raw.get(key, default))
        except (TypeError, ValueError):
            v = default
        if math.isnan(v) or math.isinf(v):
            v = default
        return max(lo, min(hi, v))

    def _cat_int(key: str, fallback: int) -> int:
        if key not in raw or raw.get(key) is None or raw.get(key) == "":
            return fallback
        return int(round(_num(key, fallback, 0, 1440)))

    d["enabled"] = bool(raw.get("enabled", d["enabled"]))
    d["interval_minutes"] = int(round(_num("interval_minutes", d["interval_minutes"], 1, 240)))
    d["only_on_alert"] = bool(raw.get("only_on_alert", d["only_on_alert"]))
    d["trading_hours_only"] = bool(raw.get("trading_hours_only", d["trading_hours_only"]))
    d["drop_alert_pct"] = round(_num("drop_alert_pct", d["drop_alert_pct"], 0.01, 0.20), 4)
    d["surge_alert_pct"] = round(_num("surge_alert_pct", d["surge_alert_pct"], 0.01, 0.20), 4)
    has_legacy_cd = "cooldown_minutes" in raw and raw.get("cooldown_minutes") is not None and raw.get("cooldown_minutes") != ""
    d["cooldown_minutes"] = int(round(_num("cooldown_minutes", d["cooldown_minutes"], 5, 1440)))
    d["include_news"] = bool(raw.get("include_news", d["include_news"]))

    act_fb = d["cooldown_minutes"] if has_legacy_cd else DEFAULT_MONITOR_CONFIG["action_interval_minutes"]
    ano_fb = d["cooldown_minutes"] if has_legacy_cd else DEFAULT_MONITOR_CONFIG["anomaly_interval_minutes"]
    news_fb = 0 if raw.get("include_news") is False else (d["cooldown_minutes"] if has_legacy_cd else DEFAULT_MONITOR_CONFIG["news_interval_minutes"])
    d["action_interval_minutes"] = _cat_int("action_interval_minutes", act_fb)
    d["anomaly_interval_minutes"] = _cat_int("anomaly_interval_minutes", ano_fb)
    d["news_interval_minutes"] = _cat_int("news_interval_minutes", news_fb)
    return d


def is_trading_session(now_dt: datetime | None = None, data_dir: Path = DEFAULT_DATA) -> bool:
    dt = now_dt.astimezone(TZ) if (now_dt and now_dt.tzinfo) else (
        now_dt.replace(tzinfo=TZ) if now_dt else datetime.now(TZ)
    )
    hm = dt.hour * 100 + dt.minute
    if not ((925 <= hm <= 1135) or (1255 <= hm <= 1505)):
        return False

    today = dt.strftime("%Y-%m-%d")
    cal_f = Path(data_dir) / "calendar.csv"
    if cal_f.exists():
        try:
            cal = pd.read_csv(cal_f, usecols=["trade_date"], dtype=str)["trade_date"].dropna().tolist()
            if cal and cal[0] <= today <= cal[-1]:
                return today in set(cal)
        except Exception:  # noqa: BLE001
            pass
    return dt.weekday() < 5


def _safe_float(parts: list[str], idx: int, default: float = 0.0) -> float:
    try:
        if idx >= len(parts) or parts[idx] == "":
            return default
        val = float(parts[idx])
        return default if (math.isnan(val) or math.isinf(val)) else val
    except (ValueError, TypeError):
        return default


def fetch_live_quotes_rich(codes: list[str], timeout: float = 8.0) -> dict[str, dict[str, Any]]:
    clean_codes = sorted({str(c).strip().zfill(6) for c in codes if str(c).strip()})
    if not clean_codes:
        return {}
    syms = ",".join(ashare.exchange_prefix(c) + c for c in clean_codes)
    r = requests.get(f"https://qt.gtimg.cn/q={syms}", timeout=timeout)
    r.raise_for_status()
    r.encoding = "gbk"

    out: dict[str, dict[str, Any]] = {}
    for line in r.text.strip().split(";"):
        if "~" not in line or '"' not in line:
            continue
        f = line.split('"')[1].split("~")
        if len(f) < 6:
            continue
        code = str(f[2]).strip().zfill(6)
        price = _safe_float(f, 3)
        preclose = _safe_float(f, 4)
        open_px = _safe_float(f, 5)
        chg = _safe_float(f, 31, round(price - preclose, 3) if preclose > 0 else 0.0)
        chg_pct = (
            round(_safe_float(f, 32) / 100.0, 4)
            if (len(f) > 32 and f[32] != "")
            else (round(price / preclose - 1.0, 4) if preclose > 0 else 0.0)
        )
        out[code] = {
            "name": str(f[1]).strip(),
            "code": code,
            "price": price,
            "preclose": preclose,
            "open": open_px,
            "quote_time": str(f[30]).strip() if len(f) > 30 else "",
            "chg": chg,
            "chg_pct": chg_pct,
            "high": _safe_float(f, 33, price),
            "low": _safe_float(f, 34, price),
            "volume": _safe_float(f, 36),
            "amount_wan": _safe_float(f, 37),
            "turnover_pct": _safe_float(f, 38),
            "amplitude_pct": _safe_float(f, 43),
        }
    return out


def _parse_dt(raw: str, ref_dt: datetime) -> datetime | None:
    s = str(raw or "").strip()
    if not s:
        return None
    # 处理如 "2026-12-15 19:30:40:132"
    if len(s) > 19 and s[19] == ":" and s[10] == " ":
        s = s[:19]
    try:
        dt = datetime.fromisoformat(s)
        return dt.astimezone(TZ) if dt.tzinfo else dt.replace(tzinfo=TZ)
    except ValueError:
        pass
    for fmt, sl in (("%Y-%m-%d %H:%M:%S", 19), ("%Y-%m-%d %H:%M", 16), ("%Y-%m-%d", 10)):
        try:
            dt = datetime.strptime(s[:sl], fmt)
            return dt.replace(tzinfo=TZ)
        except ValueError:
            continue
    return None


def _time_short(dt: datetime | None, ref_dt: datetime) -> str:
    if dt is None:
        return "近期"
    if dt.date() == ref_dt.date():
        return dt.strftime("%H:%M")
    return dt.strftime("%m-%d %H:%M")


def _classify_sentiment(text: str) -> str:
    t = str(text or "")
    bear = sum(1 for kw in _BEARISH_KWS if kw in t)
    bull = sum(1 for kw in _BULLISH_KWS if kw in t)
    if bear == 0 and bull == 0:
        return "neutral"
    if bear >= bull:
        return "bearish"
    return "bullish"


def _clean_title(text: str) -> str:
    s = html.unescape(re.sub(r"<[^>]+>", "", str(text or ""))).strip()
    return re.sub(r"\s+", " ", s)


def _norm_title_key(text: str) -> str:
    return re.sub(r"[\s:：,，.。!！?？·\-—/【】\[\]()（）]+", "", str(text or "")).lower()[:24]


def _extract_sector_keywords(stocks: list[dict[str, Any]]) -> list[str]:
    kws: list[str] = []
    seen: set[str] = set()
    for s in stocks:
        sec = str(s.get("sector") or "")
        for part in re.split(r"[·、,/|（）()\s]+", sec):
            tok = part.strip()
            if len(tok) >= 2 and tok not in _GENERIC_SECTOR_WORDS and tok not in seen:
                seen.add(tok)
                kws.append(tok)
    return kws


def fetch_stock_news(
    stocks: list[dict[str, Any]],
    lookback_hours: float = 24.0,
    timeout: float = 6.0,
    now_dt: datetime | None = None,
) -> list[dict[str, Any]]:
    """从东财公告、腾讯个股资讯、新浪7x24快讯并发聚合焦点持仓与板块最新消息（零 Key，容错降级）。"""
    ref_dt = now_dt.astimezone(TZ) if (now_dt and now_dt.tzinfo) else (
        now_dt.replace(tzinfo=TZ) if now_dt else datetime.now(TZ)
    )
    cutoff = ref_dt - timedelta(hours=max(1.0, float(lookback_hours)))
    max_skew = ref_dt + timedelta(minutes=15)

    meta_by_code: dict[str, dict[str, Any]] = {}
    for s in stocks:
        c = str(s.get("code") or "").strip().zfill(6)
        if not (len(c) == 6 and c.isdigit()):
            continue
        meta_by_code[c] = {
            "code": c,
            "name": str(s.get("name") or c).strip(),
            "sector": str(s.get("sector") or "").strip(),
            "held": bool(s.get("held")),
        }
    if not meta_by_code:
        return []

    codes = sorted(meta_by_code)
    sector_kws = _extract_sector_keywords(list(meta_by_code.values()))
    collected: list[dict[str, Any]] = []

    def _add_item(
        *,
        item_id: str,
        code: str,
        stock_label: str,
        held: bool,
        kind: str,
        title: str,
        dt: datetime | None,
        source: str,
        url: str,
    ) -> None:
        t_clean = _clean_title(title)
        if not t_clean:
            return
        if dt is not None and (dt < cutoff or dt > max_skew):
            return
        collected.append({
            "id": item_id,
            "code": code,
            "stock_label": stock_label,
            "held": bool(held),
            "kind": kind,
            "sentiment": _classify_sentiment(t_clean),
            "title": t_clean,
            "time": dt.strftime("%Y-%m-%d %H:%M:%S") if dt else ref_dt.strftime("%Y-%m-%d %H:%M:%S"),
            "time_short": _time_short(dt, ref_dt),
            "source": source,
            "url": str(url or "").strip(),
        })

    # 1. 东方财富个股公告（单次批量）
    def _pull_em_ann() -> None:
        r = requests.get(
            "https://np-anotice-stock.eastmoney.com/api/security/ann",
            params={
                "sr": -1,
                "page_size": 25,
                "page_index": 1,
                "ann_type": "A",
                "stock_list": ",".join(codes),
                "f_node": "0",
                "s_node": "0",
            },
            headers=_HTTP_HEADERS,
            timeout=timeout,
        )
        r.raise_for_status()
        rows = ((r.json().get("data") or {}).get("list")) or []
        for it in rows:
            art_code = str(it.get("art_code") or "").strip()
            title = str(it.get("title") or "").strip()
            dt = _parse_dt(str(it.get("display_time") or it.get("notice_date") or ""), ref_dt)
            matched_codes = [
                str(c.get("stock_code") or "").zfill(6)
                for c in (it.get("codes") or [])
                if str(c.get("stock_code") or "").zfill(6) in meta_by_code
            ]
            for c in matched_codes[:1]:
                m = meta_by_code[c]
                _add_item(
                    item_id=f"em:{art_code}:{c}",
                    code=c,
                    stock_label=f"{m['name']}({c})",
                    held=m["held"],
                    kind="announcement",
                    title=title,
                    dt=dt,
                    source="东财公告",
                    url=f"https://data.eastmoney.com/notices/detail/{c}/{art_code}.html" if art_code else "",
                )

    # 2. 腾讯个股快讯
    def _pull_qq_one(c: str) -> None:
        m = meta_by_code[c]
        sym = ashare.exchange_prefix(c) + c
        r = requests.get(
            "https://proxy.finance.qq.com/ifzqgtimg/appstock/news/info/search",
            params={"symbol": sym, "page": 1, "n": 5, "type": 2},
            headers=_HTTP_HEADERS,
            timeout=timeout,
        )
        r.raise_for_status()
        rows = ((r.json().get("data") or {}).get("data")) or []
        for it in rows:
            title = str(it.get("title") or "").strip()
            nid = str(it.get("id") or _norm_title_key(title))
            dt = _parse_dt(str(it.get("time") or ""), ref_dt)
            src = str(it.get("src") or "腾讯财经").strip() or "腾讯财经"
            _add_item(
                item_id=f"qq:{nid}",
                code=c,
                stock_label=f"{m['name']}({c})",
                held=m["held"],
                kind="news",
                title=title,
                dt=dt,
                source=src,
                url=str(it.get("url") or ""),
            )

    # 3. 新浪 7x24 财经快讯（仅保留命中股票简称或焦点板块关键词）
    def _pull_sina_7x24() -> None:
        r = requests.get(
            "https://zhibo.sina.com.cn/api/zhibo/feed",
            params={"page": 1, "page_size": 30, "zhibo_id": 152, "tag_id": 0, "dire": "f", "dpc": 1},
            headers=_HTTP_HEADERS,
            timeout=timeout,
        )
        r.raise_for_status()
        feed = (((r.json().get("result") or {}).get("data") or {}).get("feed") or {}).get("list") or []
        sector_hits = 0
        for it in feed:
            txt = _clean_title(str(it.get("rich_text") or ""))
            if not txt:
                continue
            dt = _parse_dt(str(it.get("create_time") or ""), ref_dt)
            nid = str(it.get("id") or _norm_title_key(txt))
            m_bracket = re.match(r"【([^】]{2,55})】", txt)
            headline = m_bracket.group(1).strip() if m_bracket else txt[:64]
            url = str(it.get("docurl") or "https://finance.sina.com.cn/7x24/").strip()

            matched_stock: dict[str, Any] | None = None
            for c in codes:
                nm = meta_by_code[c]["name"]
                if len(nm) >= 2 and nm in txt:
                    matched_stock = meta_by_code[c]
                    break
            if matched_stock is not None:
                _add_item(
                    item_id=f"sina:{nid}:{matched_stock['code']}",
                    code=matched_stock["code"],
                    stock_label=f"{matched_stock['name']}({matched_stock['code']})",
                    held=matched_stock["held"],
                    kind="wire",
                    title=headline,
                    dt=dt,
                    source="新浪7x24",
                    url=url,
                )
            elif sector_hits < 2:
                hit_kw = next((kw for kw in sector_kws if kw in txt), None)
                if hit_kw:
                    sector_hits += 1
                    _add_item(
                        item_id=f"sina:{nid}:SECTOR",
                        code="SECTOR",
                        stock_label=f"板块·{hit_kw}",
                        held=False,
                        kind="wire",
                        title=headline,
                        dt=dt,
                        source="新浪7x24",
                        url=url,
                    )

    tasks = [_pull_em_ann, _pull_sina_7x24] + [lambda code=c: _pull_qq_one(code) for c in codes]
    with ThreadPoolExecutor(max_workers=min(8, max(2, len(tasks)))) as pool:
        futs = [pool.submit(fn) for fn in tasks]
        for fut in as_completed(futs):
            try:
                fut.result()
            except Exception:  # noqa: BLE001
                continue

    # 先按权重排序再按 (code, title_key) 去重，保留高优先级来源
    sent_rank = {"bearish": 3, "bullish": 2, "neutral": 1}
    collected.sort(
        key=lambda x: (
            int(x["held"]),
            int(x["kind"] == "announcement"),
            sent_rank.get(x["sentiment"], 1),
            x["time"],
        ),
        reverse=True,
    )
    deduped: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str]] = set()
    for it in collected:
        k = (it["code"], _norm_title_key(it["title"]))
        if not k[1] or k in seen_keys:
            continue
        seen_keys.add(k)
        deduped.append(it)
        if len(deduped) >= 10:
            break
    return deduped


def _interval_elapsed(prev_ts: datetime, now_dt: datetime, interval_min: int) -> bool:
    if interval_min <= 0:
        return False
    target_sec = interval_min * 60
    grace_sec = min(120, int(target_sec * 0.15)) if interval_min >= 5 else 0
    return (now_dt - prev_ts).total_seconds() >= (target_sec - grace_sec)


def _in_cooldown(
    key: str,
    cur_price: float,
    direction: str,
    prev_cooldowns: dict[str, Any],
    cooldown_minutes: int,
    now_dt: datetime,
    *,
    force: bool,
) -> bool:
    if force:
        return False
    rec = prev_cooldowns.get(key)
    if not isinstance(rec, dict):
        return False
    prev_ts = _parse_dt(str(rec.get("ts") or ""), now_dt)
    if prev_ts is None:
        return False
    if _interval_elapsed(prev_ts, now_dt, cooldown_minutes):
        return False
    last_px = float(rec.get("price") or 0.0)
    if last_px > 0 and cur_price > 0:
        if direction == "down" and cur_price <= last_px * 0.98:
            return False
        if direction == "up" and cur_price >= last_px * 1.02:
            return False
    return True


def _category_due(
    cat: str,
    interval_min: int,
    prev_cat_push: dict[str, Any],
    now_dt: datetime,
    *,
    force: bool,
) -> bool:
    if force:
        return True
    if interval_min <= 0:
        return False
    prev_raw = prev_cat_push.get(cat)
    if not prev_raw:
        return True
    prev_ts = _parse_dt(str(prev_raw), now_dt)
    if prev_ts is None:
        return True
    return _interval_elapsed(prev_ts, now_dt, interval_min)


def evaluate_intraday_alerts(
    rep: dict[str, Any],
    live_quotes: dict[str, dict[str, Any]],
    news_items: list[dict[str, Any]],
    prev_state: dict[str, Any] | None,
    mon_cfg: dict[str, Any],
    *,
    force: bool = False,
    now_dt: datetime | None = None,
) -> dict[str, Any]:
    """根据最新实时行情 + 个人风控基准 + 新闻/公告，生成可执行的即时提醒与下一状态。"""
    dt = now_dt.astimezone(TZ) if (now_dt and now_dt.tzinfo) else (
        now_dt.replace(tzinfo=TZ) if now_dt else datetime.now(TZ)
    )
    state = prev_state if isinstance(prev_state, dict) else {}
    prev_seen_ids = set(str(x) for x in (state.get("seen_news_ids") or []))
    prev_cooldowns = state.get("alert_cooldowns") if isinstance(state.get("alert_cooldowns"), dict) else {}
    prev_cat_push = state.get("last_push_by_category") if isinstance(state.get("last_push_by_category"), dict) else {}
    prev_prices = state.get("last_prices") if isinstance(state.get("last_prices"), dict) else {}

    acc = dict(rep.get("account") or {})
    holdings = rep.get("holdings") or []
    watch = rep.get("watchlist") or []
    plan_by_code = {a["code"]: a for a in ((rep.get("next_day_plan") or {}).get("actions") or [])}

    day_pnl_est = 0.0
    for h in holdings:
        c = h["code"]
        lq = live_quotes.get(c) or {}
        px = float(lq.get("price") or h.get("last") or 0.0)
        pre = float(lq.get("preclose") or h.get("preclose") or 0.0)
        if pre > 0 and px > 0:
            day_pnl_est += (px - pre) * int(h.get("qty") or 0)
    acc["day_pnl_est"] = round(day_pnl_est, 2)

    cooldown_min = int(mon_cfg.get("cooldown_minutes") or 60)

    def _cfg_int(key: str, fallback: int) -> int:
        if key not in mon_cfg or mon_cfg.get(key) is None or mon_cfg.get(key) == "":
            return fallback
        try:
            return max(0, int(mon_cfg[key]))
        except (TypeError, ValueError):
            return fallback

    cat_intervals = {
        "action": _cfg_int("action_interval_minutes", cooldown_min),
        "anomaly": _cfg_int("anomaly_interval_minutes", cooldown_min),
        "news": _cfg_int("news_interval_minutes", 0 if mon_cfg.get("include_news") is False else cooldown_min),
    }
    cat_due = {
        cat: _category_due(cat, iv, prev_cat_push, dt, force=force)
        for cat, iv in cat_intervals.items()
    }

    # 新闻去重：未读新闻仍供止损保护判断（has_bearish_news），但例行新闻推送受新闻间隔控制且不丢缓冲
    unseen_news = [n for n in news_items if str(n.get("id") or "") not in prev_seen_ids]
    news_should_deliver = force or cat_due["news"]
    display_news = news_items[:8] if force else (unseen_news[:8] if cat_due["news"] else [])
    news_by_code: dict[str, list[dict[str, Any]]] = {}
    for n in unseen_news:
        news_by_code.setdefault(str(n.get("code") or ""), []).append(n)

    drop_base = float(mon_cfg.get("drop_alert_pct") or 0.04)
    surge_base = float(mon_cfg.get("surge_alert_pct") or 0.04)

    alerts: list[dict[str, Any]] = []
    next_cooldowns = dict(prev_cooldowns)
    next_prices = dict(prev_prices)

    def _emit(
        *,
        code: str,
        rule: str,
        level: str,
        name: str,
        price: float | None,
        chg_pct: float | None,
        headline: str,
        guidance: str,
        direction: str = "flat",
        urgent_bypass: bool = False,
    ) -> None:
        cat = RULE_CATEGORY.get(rule, "action")
        cat_int = cat_intervals.get(cat, cooldown_min)
        if not force:
            if cat_int <= 0:
                return
            if (not cat_due.get(cat, True)) and (not urgent_bypass):
                return
        key = f"{code}:{rule}"
        cur_px = float(price or 0.0)
        eff_cd = cat_int if cat_int > 0 else cooldown_min
        if _in_cooldown(key, cur_px, direction, prev_cooldowns, eff_cd, dt, force=force):
            return
        next_cooldowns[key] = {"ts": dt.isoformat(timespec="seconds"), "price": cur_px}
        alerts.append({
            "code": code,
            "rule": rule,
            "category": cat,
            "level": level,
            "name": name,
            "price": price,
            "chg_pct": chg_pct,
            "headline": headline,
            "guidance": guidance,
        })

    # 1. 账户级：15% 硬地板熔断
    if acc.get("floor_breached"):
        eq = float(acc.get("equity") or 0.0)
        fl = float(acc.get("equity_floor") or 0.0)
        _emit(
            code="ACCOUNT",
            rule="floor_breach",
            level="critical",
            name="账户风控线",
            price=eq,
            chg_pct=None,
            headline=f"触及 15% 硬地板（¥{eq:,.0f} ≤ ¥{fl:,.0f}）",
            guidance="立即暂停所有新开仓；优先按清单清退弱势仓与碎仓，将总权益拉回安全缓冲上方。",
            direction="down",
            urgent_bypass=True,
        )

    hm = dt.hour * 100 + dt.minute
    is_open_noise = 930 <= hm <= 945
    is_midday_unconfirmed = 945 < hm < 1430
    is_close_confirm = 1430 <= hm <= 1500
    idx_map = rep.get("indices") or {}
    csi300_chg = float((idx_map.get("csi300") or {}).get("chg_pct") or 0.0)
    chinext_chg = float((idx_map.get("chinext") or {}).get("chg_pct") or 0.0)
    star50_chg = float((idx_map.get("star50") or {}).get("chg_pct") or 0.0)
    broad_selloff = (csi300_chg <= -0.015) or (chinext_chg <= -0.02) or (star50_chg <= -0.02)

    holdings_snapshot: list[dict[str, Any]] = []
    for h in holdings:
        c = h["code"]
        lq = live_quotes.get(c) or {}
        px = float(lq.get("price") or h.get("last") or 0.0)
        pre = float(lq.get("preclose") or h.get("preclose") or px)
        chg_pct = float(lq.get("chg_pct")) if ("chg_pct" in lq and lq.get("chg_pct") is not None) else (
            (px / pre - 1.0) if pre > 0 else float(h.get("day_chg_pct") or 0.0)
        )
        qty = int(h.get("qty") or 0)
        stop_2atr = float(h.get("stop_2atr") or 0.0)
        low20 = float(h.get("low20_prior") or h.get("low20") or 0.0)
        high20 = float(h.get("high20") or 0.0)
        ma10 = float(h.get("ma10") or 0.0)
        ma20 = float(h.get("ma20") or 0.0)
        cost = float(h.get("cost") or 0.0)
        board = str(h.get("board") or ashare.board(c))
        regime = str(h.get("regime") or ("legacy_deep" if (float(h.get("pnl_pct") or 0.0) <= -0.20 or float(h.get("dd120") or 0.0) <= -0.30) else "trend"))
        rsi14 = float(h.get("rsi14") if h.get("rsi14") is not None else 50.0)
        defer_hard_stop = float(h["defer_hard_stop"]) if h.get("defer_hard_stop") else 0.0
        tp1_done = bool(h.get("tp1_done", False))
        tp1_price = float(h.get("tp1_price") or 0.0)
        plan = plan_by_code.get(c) or {}
        is_exit = plan.get("side") == "sell"
        prev_px = float(prev_prices.get(c) or 0.0)
        next_prices[c] = round(px, 3)

        if h.get("hard_stop") and float(h["hard_stop"]) > 0:
            stop_ref = float(h["hard_stop"])
            stop_src = str(h.get("hard_stop_source") or "锚定防线")
        elif regime == "legacy_deep" and low20 > 0:
            stop_ref = low20
            stop_src = "20日低"
        else:
            stop_ref = max(stop_2atr, low20) if (stop_2atr > 0 and low20 > 0) else (stop_2atr or low20)
            stop_src = "20日低" if (low20 > 0 and low20 >= stop_2atr) else "2×ATR"

        stock_news = news_by_code.get(c, [])
        has_bearish_news = any(n.get("sentiment") == "bearish" for n in stock_news)
        thesis_status = str(h.get("thesis_status") or "unverified")
        thesis_label = str(h.get("thesis_label") or "")
        thesis_broken = thesis_status == "broken"
        fund_score = h.get("fund_score")
        urgent_ul = h.get("urgent_unlock") if isinstance(h.get("urgent_unlock"), dict) else None
        urgent_unlock_days = urgent_ul.get("days_left") if urgent_ul else None
        effective_tier = str(h.get("effective_tier") or ("broken_exit" if thesis_broken else ("legacy_deep" if regime == "legacy_deep" else "swing")))
        crash_line = -0.10 if board in ("chinext", "star") else -0.06
        is_crash = (chg_pct <= crash_line) or (prev_px > 0 and px > 0 and (px / prev_px - 1.0) <= -0.04)
        is_emergency = bool(thesis_broken or is_crash or has_bearish_news or acc.get("floor_breached"))
        oversold_deferred = bool(
            regime == "legacy_deep"
            and rsi14 < 30.0
            and not has_bearish_news
            and not thesis_broken
            and (defer_hard_stop <= 0 or px > defer_hard_stop)
            and not is_crash
        )

        snap_action = str(plan.get("action") or "持有观察")
        snap_priority = int(plan.get("priority", 3))
        if (
            (is_open_noise or is_midday_unconfirmed)
            and not is_emergency
            and plan.get("exec_type") == "sell_now"
            and "碎仓" not in snap_action
            and "反抽卖点" not in snap_action
        ):
            snap_action = "盘中破防线·待14:30尾盘确认"
            snap_priority = 2

        dist_stop = round(px / stop_ref - 1.0, 4) if (stop_ref > 0 and px > 0) else None
        holdings_snapshot.append({
            "code": c,
            "name": h["name"],
            "board_label": h.get("board_label") or ashare.board_label(c),
            "sector": h.get("sector") or "",
            "regime": regime,
            "effective_tier": effective_tier,
            "thesis_status": thesis_status,
            "thesis_label": thesis_label,
            "fund_score": fund_score,
            "urgent_unlock_days": urgent_unlock_days,
            "rsi14": round(rsi14, 1),
            "price": round(px, 2),
            "preclose": round(pre, 2),
            "chg_pct": round(chg_pct, 4),
            "mv": float(h.get("mv") or round(px * qty, 2)),
            "hard_stop": round(stop_ref, 2),
            "hard_stop_source": stop_src,
            "stop_2atr": stop_2atr,
            "low20": low20,
            "dist_stop_pct": dist_stop,
            "is_priority_exit": is_exit,
            "priority": snap_priority,
            "action": snap_action,
            "suggested_qty": int(plan.get("suggested_qty") or 0),
        })

        # 2. 跌破锚定硬防线（区分：超卖暂缓、早盘 09:30-09:45 防针尖、盘中待14:30尾盘确认、正式破位/紧急情况）
        breach_lvl = stop_ref
        if px > 0 and breach_lvl > 0 and px <= breach_lvl:
            sq = int(plan.get("suggested_qty") or 0)
            if sq <= 0:
                from desk import personal as _personal
                sq, _ = _personal.valid_sell_qty(c, qty, 0.5 if (regime == "legacy_deep" and not thesis_broken) else 1.0)
            if oversold_deferred:
                _emit(
                    code=c,
                    rule="stop_breach",
                    level="watch",
                    name=h["name"],
                    price=px,
                    chg_pct=chg_pct,
                    headline=f"深跌超卖触防线 {breach_lvl:.2f}（RSI={rsi14:.1f}<30，暂缓市价割）",
                    guidance=f"先观察 MA10({ma10:.2f}) 反抽卖窗；若跌破硬底 {defer_hard_stop:.2f} 或出利空立即止损。" if defer_hard_stop > 0 else f"先观察 MA10({ma10:.2f}) 反抽卖窗，严禁情绪化补仓；若出利空立即止损。",
                    direction="down",
                )
            elif is_open_noise and not is_emergency:
                _emit(
                    code=c,
                    rule="stop_breach",
                    level="watch",
                    name=h["name"],
                    price=px,
                    chg_pct=chg_pct,
                    headline=f"早盘试探防线 {breach_lvl:.2f}（防针尖观察中）",
                    guidance="09:30–09:45 波动剧烈，先观察是否收脚；若 09:45 后仍压在防线下方或放量急跌再执行止损。",
                    direction="down",
                )
            elif is_midday_unconfirmed and not is_emergency:
                _emit(
                    code=c,
                    rule="stop_breach",
                    level="watch",
                    name=h["name"],
                    price=px,
                    chg_pct=chg_pct,
                    headline=f"盘中破{stop_src} {breach_lvl:.2f}（待14:30尾盘确认{'·大盘普跌' if broad_selloff else ''}）",
                    guidance=(
                        f"日线防线（{stop_src} {breach_lvl:.2f}）以收盘确认为准，当前为盘中试探"
                        f"{'（创业板/科创普跌拖累，切忌恐慌齐砍）' if broad_selloff else ''}"
                        f"，先不市价割；若 14:30–14:55 仍收不回 {breach_lvl:.2f} 上方，再按纪律卖出 {sq:,} 股（若盘中急杀或出利空再提前处理）。"
                    ),
                    direction="down",
                )
            else:
                cancel_note = (
                    "（基本面/合规排雷已取消暂缓）"
                    if thesis_broken
                    else ("（利空公告已取消超卖暂缓保护）" if (has_bearish_news and rsi14 < 30.0) else "")
                )
                confirm_tag = "尾盘确认：" if (is_close_confirm and not is_emergency) else ""
                _emit(
                    code=c,
                    rule="stop_breach",
                    level="critical",
                    name=h["name"],
                    price=px,
                    chg_pct=chg_pct,
                    headline=f"跌破{stop_src} {breach_lvl:.2f}{cancel_note}",
                    guidance=f"{confirm_tag}现价 {px:.2f} 已穿破锚定防线 {breach_lvl:.2f}（{stop_src}），按纪律卖出 {sq:,} 股，绝不扛单。",
                    direction="down",
                    urgent_bypass=thesis_broken,
                )

        # 2b. 趋势仓触及 2R 减半止盈
        if regime == "trend" and not tp1_done and tp1_price > 0 and px >= tp1_price:
            from desk import personal as _personal
            half_q, _ = _personal.valid_sell_qty(c, qty, 0.5)
            be_px = round(cost * 1.005, 2) if cost > 0 else 0.0
            _emit(
                code=c,
                rule="tp1_reached",
                level="action",
                name=h["name"],
                price=px,
                chg_pct=chg_pct,
                headline=f"触及 2R 止盈位 {tp1_price:.2f}",
                guidance=f"先卖出 {half_q:,} 股落袋，并将余仓条件止损上移至保本线 {be_px:.2f}。",
                direction="up",
            )

        # 3. 盘中急跌 / 崩盘警报
        eff_drop = drop_base * 1.5 if board in ("chinext", "star") else drop_base
        rapid_drop = (prev_px > 0 and px > 0 and (px / prev_px - 1.0) <= -0.025)
        if px > 0 and (chg_pct <= -eff_drop or rapid_drop or is_crash):
            _emit(
                code=c,
                rule="intraday_plunge",
                level="critical",
                name=h["name"],
                price=px,
                chg_pct=chg_pct,
                headline=f"盘中{'崩盘急跌' if is_crash else '急跌'} {chg_pct:+.2%}",
                guidance=f"严禁情绪化补仓摊薄成本；紧盯锚定防线 {breach_lvl:.2f}（{stop_src}），若反抽无力优先降仓。",
                direction="down",
            )

        # 4 & 9. 个股新公告 / 利空 / 利好新闻
        for n in stock_news:
            sent = n.get("sentiment")
            if sent == "bearish":
                _emit(
                    code=c,
                    rule="bearish_news",
                    level="critical",
                    name=h["name"],
                    price=px,
                    chg_pct=chg_pct,
                    headline=f"利空/风险消息：{n['title'][:36]}",
                    guidance=f"核实{n['source']}消息影响；若资金抛压放大并破 {breach_lvl:.2f}，按计划果断减仓。",
                    direction="down",
                )
            elif n.get("kind") == "announcement" or sent == "bullish":
                tag = "利好催化" if sent == "bullish" else "最新公告"
                _emit(
                    code=c,
                    rule="key_news",
                    level="watch",
                    name=h["name"],
                    price=px,
                    chg_pct=chg_pct,
                    headline=f"{tag}：{n['title'][:36]}",
                    guidance="结合成交量与均线观察资金承接；有冲高可对照压力位处理，不追高。",
                    direction="flat",
                )

        # 5. 优先退出标的命中反抽卖窗
        if is_exit and px > 0 and ((ma20 > 0 and px >= ma20) or chg_pct >= 0.015):
            sq = int(plan.get("suggested_qty") or qty)
            _emit(
                code=c,
                rule="exit_rebound_window",
                level="action",
                name=h["name"],
                price=px,
                chg_pct=chg_pct,
                headline=f"优先退出标的命中卖窗（建议卖 {sq:,} 股）",
                guidance=f"当前现价 {px:.2f}（{chg_pct:+.2%}）已给出较好退出价位，按计划分批挂单卖出 {sq:,} 股（{plan.get('trigger_zone', '')}）。",
                direction="up",
            )

        # 6. 盘中跌破 MA20
        if ma20 > 0 and px > 0 and px < ma20 * 0.995:
            watch_ma20 = ("MA20" in str(plan.get("action") or "")) or (prev_px >= ma20)
            if watch_ma20 and px > breach_lvl:
                _emit(
                    code=c,
                    rule="ma20_break",
                    level="watch",
                    name=h["name"],
                    price=px,
                    chg_pct=chg_pct,
                    headline=f"跌破 MA20（{ma20:.2f}）",
                    guidance=f"若 14:45 前无法收回 {ma20:.2f} 上方，按计划减半保护；锚定防线 {breach_lvl:.2f}。",
                    direction="down",
                )

        # 6b. 尾盘 14:30-15:00 收盘确认卖出
        if is_close_confirm and px > 0 and breach_lvl > 0 and px <= breach_lvl and not oversold_deferred:
            sq = int(plan.get("suggested_qty") or 0)
            if sq <= 0:
                from desk import personal as _personal
                sq, _ = _personal.valid_sell_qty(c, qty, 1.0 if (regime == "trend" or thesis_broken) else 0.5)
            _emit(
                code=c,
                rule="close_confirm_exit",
                level="action",
                name=h["name"],
                price=px,
                chg_pct=chg_pct,
                headline=f"尾盘确认破位 {breach_lvl:.2f}（{stop_src}）",
                guidance=f"14:45 尾盘确认破位，按计划在 14:45–14:55 执行卖出 {sq:,} 股。",
                direction="down",
            )

        # 7. 盘中强势 / 突破 20 日高点
        eff_surge = surge_base * 1.5 if board in ("chinext", "star") else surge_base
        if px > 0 and (chg_pct >= eff_surge or (high20 > 0 and px >= high20)):
            _emit(
                code=c,
                rule="intraday_surge",
                level="watch",
                name=h["name"],
                price=px,
                chg_pct=chg_pct,
                headline="盘中走强 / 逼近20日高",
                guidance=f"可上移锚定防线至 {breach_lvl:.2f}（MA20={ma20:.2f}）；若冲高放量滞涨，可小幅减仓落袋。",
                direction="up",
            )

    watchlist_snapshot: list[dict[str, Any]] = []
    for w in watch:
        c = w["code"]
        lq = live_quotes.get(c) or {}
        px = float(lq.get("price") or w.get("last") or 0.0)
        pre = float(lq.get("preclose") or w.get("preclose") or px)
        chg_pct = float(lq.get("chg_pct")) if ("chg_pct" in lq and lq.get("chg_pct") is not None) else (
            (px / pre - 1.0) if pre > 0 else float(w.get("day_chg_pct") or 0.0)
        )
        ma20 = float(w.get("ma20") or 0.0)
        ma60 = float(w.get("ma60") or 0.0)
        board = str(w.get("board") or ashare.board(c))
        next_prices[c] = round(px, 3)

        watchlist_snapshot.append({
            "code": c,
            "name": w["name"],
            "price": round(px, 2),
            "chg_pct": round(chg_pct, 4),
            "ma20": ma20,
            "ma60": ma60,
            "sizing_decision": w.get("sizing_decision"),
        })

        w_plan = plan_by_code.get(c) or {}
        if is_close_confirm and w_plan.get("side") == "buy" and ma20 > 0 and px > ma20:
            _emit(
                code=c,
                rule="close_confirm_buy",
                level="action",
                name=w["name"],
                price=px,
                chg_pct=chg_pct,
                headline=f"尾盘确认站稳 MA20（建议买 ≤{int(w_plan.get('suggested_qty') or 0):,} 股）",
                guidance=f"14:45 尾盘确认站稳 MA20({ma20:.2f})，可按风控核准股数挂单买入，成交即设止损。",
                direction="up",
            )

        eff_surge = surge_base * 1.5 if board in ("chinext", "star") else surge_base
        if px > 0 and ma20 > 0 and ma60 > 0 and px > ma20 and px > ma60 and chg_pct >= eff_surge:
            sq_w = int(w_plan.get("suggested_qty") or w.get("sizing_qty") or 0)
            if sq_w > 0:
                w_guidance = f"现价站上双均线，风控核准参考 ≤ {sq_w:,} 股（不限持仓只数，仍受单笔风险/现金/15%地板约束），等 14:45 尾盘确认不追高。"
            else:
                w_guidance = f"现价站上双均线，但当前未通过买点/资金风控（{w.get('sizing_reason') or '检查现金或板块去重'}），暂观察不追涨。"
            _emit(
                code=c,
                rule="watch_breakout",
                level="watch",
                name=w["name"],
                price=px,
                chg_pct=chg_pct,
                headline=f"自选站上双均线放量走强（{chg_pct:+.2%}）",
                guidance=w_guidance,
                direction="up",
            )

        for n in news_by_code.get(c, []):
            if n.get("kind") == "announcement" or n.get("sentiment") in ("bearish", "bullish"):
                _emit(
                    code=c,
                    rule="key_news",
                    level="watch",
                    name=w["name"],
                    price=px,
                    chg_pct=chg_pct,
                    headline=f"自选资讯：{n['title'][:36]}",
                    guidance="结合板块强弱与资金承接观察，遵守腾笼换鸟上限。",
                    direction="flat",
                )

    level_rank = {"critical": 0, "action": 1, "watch": 2}
    alerts.sort(key=lambda a: (level_rank.get(a["level"], 9), a["code"]))
    holdings_snapshot.sort(key=lambda s: (not s["is_priority_exit"], s["priority"], -s["mv"]))

    ts_now_iso = dt.isoformat(timespec="seconds")
    next_cat_push = dict(prev_cat_push)
    triggered_categories: list[str] = []
    if any(a.get("category") == "action" for a in alerts):
        next_cat_push["action"] = ts_now_iso
        triggered_categories.append("action")
    if any(a.get("category") == "anomaly" for a in alerts):
        next_cat_push["anomaly"] = ts_now_iso
        triggered_categories.append("anomaly")
    if any(a.get("category") == "news" for a in alerts) or len(display_news) > 0:
        next_cat_push["news"] = ts_now_iso
        triggered_categories.append("news")

    if news_should_deliver:
        all_seen_list = list(dict.fromkeys([*(state.get("seen_news_ids") or []), *(str(n.get("id") or "") for n in news_items)]))
    else:
        all_seen_list = list(state.get("seen_news_ids") or [])

    # 清理超期冷却项，避免 state 无限膨胀
    fresh_cooldowns: dict[str, Any] = {}
    for k, rec in next_cooldowns.items():
        if not isinstance(rec, dict):
            continue
        rts = _parse_dt(str(rec.get("ts") or ""), dt)
        if rts is None or (dt - rts).total_seconds() <= 86400:
            fresh_cooldowns[k] = rec

    next_state = {
        "last_run_at": ts_now_iso,
        "seen_news_ids": all_seen_list[-400:],
        "alert_cooldowns": fresh_cooldowns,
        "last_push_by_category": next_cat_push,
        "last_prices": next_prices,
    }

    return {
        "ok": True,
        "timestamp": ts_now_iso,
        "interval_minutes": int(mon_cfg.get("interval_minutes") or 15),
        "push_intervals": cat_intervals,
        "triggered_categories": triggered_categories,
        "last_push_by_category": next_cat_push,
        "forced": bool(force),
        "mode": rep.get("mode"),
        "account": acc,
        "indices": rep.get("indices") or {},
        "broad_selloff": broad_selloff,
        "alerts": alerts,
        "news": display_news,
        "new_news_count": len(unseen_news) if news_should_deliver else 0,
        "pending_news_count": 0 if news_should_deliver else len(unseen_news),
        "total_news_fetched": len(news_items),
        "holdings_snapshot": holdings_snapshot,
        "watchlist_snapshot": watchlist_snapshot,
        "next_state": next_state,
    }


def _atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def run_monitor_cycle(
    state_dir: Path = DEFAULT_STATE,
    data_dir: Path = DEFAULT_DATA,
    reports_dir: Path = DEFAULT_REPORTS,
    *,
    force: bool = False,
    push: bool = True,
    live: bool = True,
    webhook_override: str = "",
    now_dt: datetime | None = None,
) -> dict[str, Any]:
    """执行一次完整的实时行情 + 新闻监控巡检，按配置决定是否推送企业微信。"""
    st_dir = Path(state_dir)
    dt_dir = Path(data_dir)
    rp_dir = Path(reports_dir)
    cfg_path = st_dir / "my_desk.json"
    if not cfg_path.exists():
        raise ValueError("尚未初始化个人持仓配置 paper/state/my_desk.json")

    with _MONITOR_LOCK:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        mon_cfg = parse_monitor_config(cfg.get("monitor"))
        dt = now_dt.astimezone(TZ) if (now_dt and now_dt.tzinfo) else (
            now_dt.replace(tzinfo=TZ) if now_dt else datetime.now(TZ)
        )

        if not force and mon_cfg["trading_hours_only"] and not is_trading_session(dt, dt_dir):
            return {
                "ok": True,
                "skipped": True,
                "reason": "outside_trading_hours",
                "pushed": False,
                "timestamp": dt.isoformat(timespec="seconds"),
            }

        from desk import personal as _personal

        holdings = cfg.get("holdings") or []
        watch = cfg.get("watchlist") or []
        all_codes = sorted({
            str(x["code"]).strip().zfill(6)
            for x in holdings + watch
            if x.get("code")
        })

        live_quotes: dict[str, dict[str, Any]] = {}
        if live and all_codes:
            try:
                live_quotes = fetch_live_quotes_rich(all_codes)
            except Exception:  # noqa: BLE001
                live_quotes = {}

        from desk import fundamentals as _fund
        fund_snap = None
        try:
            fund_snap = _fund.get_fundamentals_snapshot(
                cfg, state_dir=st_dir, live=live, force=False, use_ai=False
            )
        except Exception:  # noqa: BLE001
            fund_snap = _fund.load_cached_fundamentals(st_dir)

        rep = _personal.analyze_personal(
            cfg,
            data_dir=dt_dir,
            state_dir=st_dir,
            live=live,
            live_quotes=live_quotes or None,
            fundamentals=fund_snap,
        )

        stock_list = [
            {"code": str(h["code"]).zfill(6), "name": h.get("name") or h["code"], "sector": h.get("sector") or "", "held": True}
            for h in holdings
            if h.get("code")
        ] + [
            {"code": str(w["code"]).zfill(6), "name": w.get("name") or w["code"], "sector": w.get("sector") or "", "held": False}
            for w in watch
            if w.get("code")
        ]

        news_items: list[dict[str, Any]] = []
        if live and mon_cfg["include_news"]:
            news_items = fetch_stock_news(stock_list, lookback_hours=24.0, now_dt=dt)

        mon_state_path = st_dir / "monitor_state.json"
        prev_state: dict[str, Any] = {}
        if mon_state_path.exists():
            try:
                prev_state = json.loads(mon_state_path.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                prev_state = {}

        eval_out = evaluate_intraday_alerts(
            rep,
            live_quotes,
            news_items,
            prev_state,
            mon_cfg,
            force=force,
            now_dt=dt,
        )
        next_state = eval_out.pop("next_state")

        eff_webhook = (
            (webhook_override or "").strip()
            or str((cfg.get("notify") or {}).get("wecom_webhook") or "").strip()
            or os.environ.get("WECOM_WEBHOOK_URL", "").strip()
        )
        has_trigger = len(eval_out["alerts"]) > 0 or len(eval_out["news"]) > 0
        should_push = bool(push and eff_webhook and (force or (not mon_cfg["only_on_alert"]) or has_trigger))

        notify_res: dict[str, Any] = {"sent": False}
        if should_push:
            push_out = notify.push_monitor_report(eval_out, webhook_url=eff_webhook)
            _atomic_write_json(mon_state_path, next_state)
            notify_res = {"sent": True, **push_out}
        elif push and not eff_webhook:
            _atomic_write_json(mon_state_path, next_state)
            notify_res = {"sent": False, "reason": "未配置企微 Webhook"}
        elif push:
            _atomic_write_json(mon_state_path, next_state)
            notify_res = {"sent": False, "reason": "无新增提醒与新消息（免打扰跳过）"}
        else:
            _atomic_write_json(mon_state_path, next_state)

        public_report = {
            **eval_out,
            "monitor_config": mon_cfg,
            "notify": notify_res,
        }
        _atomic_write_json(rp_dir / "my_monitor.json", public_report)
        return public_report


def main() -> None:
    ap = argparse.ArgumentParser(description="每 X 分钟监控个股实时行情与新闻，并推送企业微信")
    ap.add_argument("--state-dir", default=str(DEFAULT_STATE))
    ap.add_argument("--data-dir", default=str(DEFAULT_DATA))
    ap.add_argument("--reports-dir", default=str(DEFAULT_REPORTS))
    ap.add_argument("--once", action="store_true", help="单次执行后退出")
    ap.add_argument("--loop", action="store_true", help="持续按间隔巡检")
    ap.add_argument("--interval", type=int, default=0, help="巡检间隔（分钟，覆盖 my_desk.json 设置）")
    ap.add_argument("--force", action="store_true", help="忽略交易时段/冷却限制，强制发送当前行情与新闻快照")
    ap.add_argument("--dry-run", action="store_true", help="仅打印企微卡片内容，不实际发送到企微")
    ap.add_argument("--offline", action="store_true", help="离线调试模式（不请求外部行情/新闻）")
    a = ap.parse_args()

    run_once = a.once or not a.loop
    st_dir = Path(a.state_dir)
    dt_dir = Path(a.data_dir)
    rp_dir = Path(a.reports_dir)

    while True:
        res = run_monitor_cycle(
            state_dir=st_dir,
            data_dir=dt_dir,
            reports_dir=rp_dir,
            force=a.force,
            push=not a.dry_run,
            live=not a.offline,
        )
        if res.get("skipped"):
            print(f"[{res.get('timestamp')}] Monitor skipped: {res.get('reason')}", flush=True)
        else:
            print(
                f"[{res.get('timestamp')}] Monitor alerts={len(res.get('alerts') or [])} "
                f"new_news={res.get('new_news_count', 0)}/{res.get('total_news_fetched', 0)} "
                f"notify={res.get('notify')}",
                flush=True,
            )
            if a.dry_run:
                for i, ch in enumerate(notify.format_monitor_wecom_markdown(res), 1):
                    print(f"--- monitor chunk {i} ({len(ch.encode('utf-8'))} bytes) ---")
                    print(ch)
        if run_once:
            break
        if a.interval > 0:
            interval_min = a.interval
        else:
            mc = res.get("monitor_config") or {}
            cands = [
                int(mc.get("interval_minutes") or 15),
                *[
                    int(mc[k])
                    for k in ("action_interval_minutes", "anomaly_interval_minutes", "news_interval_minutes")
                    if mc.get(k) is not None and int(mc[k]) > 0
                ],
            ]
            interval_min = min(cands)
        time.sleep(max(1, interval_min) * 60)


if __name__ == "__main__":
    main()
