"""desk/fundamentals.py — A股基本面、估值、事件排雷、行业与政策追踪引擎。

设计原则：
1. 硬财务指标与红线全部来自官方结构化接口（腾讯实时估值 + 东财 F10 财报/业绩预告/解禁/公告/机构研报 + 7×24 政策快讯），零 API Key 即可完整运行。
2. 纯代码确定性排雷与 4×25=100 透明评分；AI（Gemini，可选）仅负责政策/产业趋势定性综合，绝不允许覆盖硬财务数字，也不允许为红线破损标的洗白。
3. 严格无硬编码私有股票或密钥；原子缓存至 paper/state/fundamentals_cache.json；单源失败优雅降级，绝不阻塞主流程。
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta
import html
import json
import math
import os
from pathlib import Path
import re
import statistics
import sys
import tempfile
from typing import Any
from zoneinfo import ZoneInfo

from pydantic import BaseModel, Field
import requests

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backtests import ashare  # noqa: E402

TZ = ZoneInfo("Asia/Shanghai")
DEFAULT_STATE = Path(os.environ.get("DESK_STATE", ROOT / "paper" / "state"))
CACHE_FILENAME = "fundamentals_cache.json"
DEFAULT_TTL_HOURS = 12.0

_HTTP_HEADERS = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
}
_EM_DATA_URL = "https://datacenter.eastmoney.com/securities/api/data/v1/get"
_EM_REPORT_URL = "https://reportapi.eastmoney.com/report/list"
_EM_ANN_URL = "https://np-anotice-stock.eastmoney.com/api/security/ann"
_EM_FASTNEWS_URL = "https://np-listapi.eastmoney.com/comm/web/getFastNewsList"

_GENERIC_SECTOR_WORDS = {"未分类", "待分类", "自选", "其他", "综合", "板块", "概念"}
_POLICY_MACRO_KWS = (
    "政策", "十五五", "国产", "发改委", "工信部", "国务院", "央行",
    "出口管制", "补贴", "规划", "标准", "人工智能", "半导体", "航天",
    "新能源", "算力", "科技", "芯片", "低空", "机器人", "储能",
)
_SEVERE_REDLINE_KWS = (
    "立案", "行政处罚", "退市风险", "重大违法", "债务违约", "资金占用", "非标", "无法表示意见",
)
_BEARISH_ANN_KWS = (
    "减持", "问询函", "警示函", "监管函", "预亏", "业绩预减", "下修", "诉讼", "仲裁", "终止",
)
_BULLISH_ANN_KWS = (
    "中标", "重大合同", "战略合作", "预增", "扭亏", "回购", "增持", "获批", "量产",
)
_BUY_RATINGS = ("买入", "增持", "强烈推荐", "推荐")
_AI_MODELS = ("gemini-3.8-flash", "gemini-4-hydrogen", "gemini-2.5-flash")

_STATUS_LABELS = {
    "strong": "🟢 逻辑强劲",
    "intact": "🔵 逻辑完好",
    "watch": "🟡 基本面待察",
    "broken": "🔴 逻辑破损/排雷",
    "unverified": "⚪ 待拉取",
}


class AISectorBrief(BaseModel):
    sector: str = ""
    policy_bias: str = ""
    summary: str = ""
    key_catalyst: str = ""
    key_risk: str = ""


class AIStockEval(BaseModel):
    code: str = ""
    ai_verdict: str = ""  # 强化 / 不变 / 谨慎 / 证伪
    one_line_thesis: str = ""
    invalidation_watch: str = ""
    catalysts: list[str] = Field(default_factory=list)
    risks: list[str] = Field(default_factory=list)
    evidence_refs: list[str] = Field(default_factory=list)


class AIPolicySynthesis(BaseModel):
    macro_policy_summary: str = ""
    sector_briefs: list[AISectorBrief] = Field(default_factory=list)
    stock_evals: list[AIStockEval] = Field(default_factory=list)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            try:
                os.fsync(f.fileno())
            except OSError:
                pass
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            try:
                os.unlink(tmp_name)
            except OSError:
                pass


def _to_float(val: Any, *, allow_zero: bool = True, positive_only: bool = False) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    s = str(val).strip()
    if s in ("", "-", "--", "—", "None", "null"):
        return None
    try:
        v = float(s)
    except ValueError:
        return None
    if math.isnan(v) or math.isinf(v):
        return None
    if positive_only and v <= 0:
        return None
    if not allow_zero and v == 0:
        return None
    return v


def _clean_text(raw: Any, max_len: int = 180) -> str:
    txt = html.unescape(re.sub(r"<[^>]+>", "", str(raw or ""))).strip()
    txt = re.sub(r"\s+", " ", txt)
    if max_len > 0 and len(txt) > max_len:
        return txt[: max_len - 1] + "…"
    return txt


def _parse_date(raw: Any) -> date | None:
    s = str(raw or "").strip()
    if len(s) < 10:
        return None
    try:
        return date.fromisoformat(s[:10])
    except ValueError:
        return None


def _em_secucode(code: str) -> str:
    c = str(code).strip().zfill(6)
    pref = ashare.exchange_prefix(c).upper()
    if pref not in ("SH", "SZ", "BJ"):
        pref = "SH" if c.startswith(("5", "6", "9")) else "SZ"
    return f"{c}.{pref}"


def _extract_sector_keywords(stocks_meta: list[dict[str, Any]]) -> list[str]:
    kws: list[str] = []
    seen: set[str] = set()
    for s in stocks_meta:
        sec = str(s.get("sector") or "")
        for part in re.split(r"[·、,/|（）()\s]+", sec):
            tok = part.strip()
            if len(tok) >= 2 and tok not in _GENERIC_SECTOR_WORDS and tok not in seen:
                seen.add(tok)
                kws.append(tok)
    return kws


def _classify_announcement(title: str) -> str:
    t = str(title or "")
    if any(k in t for k in _SEVERE_REDLINE_KWS):
        return "severe_redline"
    if "员工持股" in t and "回购注销" in t:
        return "neutral"
    bear = sum(1 for k in _BEARISH_ANN_KWS if k in t)
    bull = sum(1 for k in _BULLISH_ANN_KWS if k in t)
    if bear > 0 and bear >= bull:
        return "bearish"
    if bull > 0:
        return "bullish"
    return "neutral"


def _collect_codes_meta(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for group_key, held in (("holdings", True), ("watchlist", False)):
        for item in cfg.get(group_key) or []:
            if not isinstance(item, dict):
                continue
            code = str(item.get("code") or "").strip().zfill(6)
            if not (len(code) == 6 and code.isdigit()) or code in seen:
                continue
            seen.add(code)
            out.append({
                "code": code,
                "name": str(item.get("name") or code).strip(),
                "sector": str(item.get("sector") or "未分类").strip(),
                "held": held,
                "tier": str(item.get("tier") or "auto").strip().lower(),
                "thesis_note": str(item.get("thesis_note") or "").strip(),
                "invalidation_note": str(item.get("invalidation_note") or "").strip(),
            })
    return out


# ── 官方结构化数据拉取器（零 API Key，单项容错） ──────────────────────────────


def fetch_valuation_batch(codes: list[str], timeout: float = 6.0) -> dict[str, dict[str, Any]]:
    clean = sorted({str(c).strip().zfill(6) for c in codes if str(c).strip().isdigit()})
    if not clean:
        return {}
    syms = ",".join(ashare.exchange_prefix(c) + c for c in clean)
    r = requests.get(f"https://qt.gtimg.cn/q={syms}", headers=_HTTP_HEADERS, timeout=timeout)
    r.raise_for_status()
    r.encoding = "gbk"
    out: dict[str, dict[str, Any]] = {}
    for line in r.text.strip().split(";"):
        if "~" not in line or '"' not in line:
            continue
        f = line.split('"')[1].split("~")
        if len(f) < 47:
            continue
        code = str(f[2]).strip().zfill(6)
        pe_dyn = _to_float(f[39] if len(f) > 39 else None)
        pe_ttm_raw = _to_float(f[52] if len(f) > 52 else None)
        pe_ttm = pe_ttm_raw if pe_ttm_raw is not None else pe_dyn
        out[code] = {
            "price": _to_float(f[3], positive_only=True),
            "pe_ttm": round(pe_ttm, 2) if pe_ttm is not None else None,
            "pe_dyn": round(pe_dyn, 2) if pe_dyn is not None else None,
            "pb": round(_to_float(f[46]), 2) if _to_float(f[46]) is not None else None,
            "circ_mv_yi": round(_to_float(f[44]), 2) if _to_float(f[44]) is not None else None,
            "tot_mv_yi": round(_to_float(f[45]), 2) if _to_float(f[45]) is not None else None,
            "turnover_pct": round(_to_float(f[38]), 2) if _to_float(f[38]) is not None else None,
        }
    return out


def fetch_f10_financials(code: str, timeout: float = 6.0) -> dict[str, Any]:
    secucode = _em_secucode(code)
    r = requests.get(
        _EM_DATA_URL,
        params={
            "reportName": "RPT_F10_FINANCE_MAINFINADATA",
            "columns": (
                "SECURITY_CODE,REPORT_DATE,REPORT_TYPE,TOTALOPERATEREVE,TOTALOPERATEREVETZ,"
                "PARENTNETPROFIT,PARENTNETPROFITTZ,KCFJCXSYJLR,KCFJCXSYJLRTZ,"
                "ROEJQ,XSMLL,ZCFZL,MGJYXJJE,EPSJB"
            ),
            "filter": f'(SECUCODE="{secucode}")',
            "pageNumber": 1,
            "pageSize": 4,
            "sortColumns": "REPORT_DATE",
            "sortTypes": -1,
        },
        headers=_HTTP_HEADERS,
        timeout=timeout,
    )
    r.raise_for_status()
    rows = ((r.json().get("result") or {}).get("data")) or []
    if not rows:
        return {}

    def _pack(row: dict[str, Any]) -> dict[str, Any]:
        return {
            "report_date": str(row.get("REPORT_DATE") or "")[:10],
            "report_type": str(row.get("REPORT_TYPE") or "").strip(),
            "rev": _to_float(row.get("TOTALOPERATEREVE")),
            "rev_yoy": _to_float(row.get("TOTALOPERATEREVETZ")),
            "np": _to_float(row.get("PARENTNETPROFIT")),
            "np_yoy": _to_float(row.get("PARENTNETPROFITTZ")),
            "deduct_np": _to_float(row.get("KCFJCXSYJLR")),
            "deduct_np_yoy": _to_float(row.get("KCFJCXSYJLRTZ")),
            "roe": _to_float(row.get("ROEJQ")),
            "gross_margin": _to_float(row.get("XSMLL")),
            "debt_ratio": _to_float(row.get("ZCFZL")),
            "ocf_ps": _to_float(row.get("MGJYXJJE")),
            "eps": _to_float(row.get("EPSJB")),
        }

    latest = _pack(rows[0])
    prev = _pack(rows[1]) if len(rows) >= 2 else None
    rev_accel = None
    margin_delta = None
    if prev:
        if latest["rev_yoy"] is not None and prev["rev_yoy"] is not None:
            rev_accel = round(latest["rev_yoy"] - prev["rev_yoy"], 2)
        if latest["gross_margin"] is not None and prev["gross_margin"] is not None:
            margin_delta = round(latest["gross_margin"] - prev["gross_margin"], 2)
    return {
        "latest": latest,
        "prev": prev,
        "rev_accel": rev_accel,
        "margin_delta": margin_delta,
        "periods": [_pack(x) for x in rows[:4]],
    }


def fetch_org_profile(code: str, timeout: float = 6.0) -> dict[str, Any]:
    secucode = _em_secucode(code)
    r = requests.get(
        _EM_DATA_URL,
        params={
            "reportName": "RPT_F10_BASIC_ORGINFO",
            "columns": "SECUCODE,SECURITY_NAME_ABBR,EM2016,MAIN_BUSINESS",
            "filter": f'(SECUCODE="{secucode}")',
            "pageNumber": 1,
            "pageSize": 1,
        },
        headers=_HTTP_HEADERS,
        timeout=timeout,
    )
    r.raise_for_status()
    rows = ((r.json().get("result") or {}).get("data")) or []
    if not rows:
        return {}
    row = rows[0]
    return {
        "em_industry": str(row.get("EM2016") or "").strip(),
        "main_business": _clean_text(row.get("MAIN_BUSINESS"), 180),
    }


def fetch_earnings_forecast(code: str, timeout: float = 6.0) -> dict[str, Any]:
    c = str(code).strip().zfill(6)
    r = requests.get(
        _EM_DATA_URL,
        params={
            "reportName": "RPT_PUBLIC_OP_NEWPREDICT",
            "columns": (
                "SECURITY_CODE,REPORT_DATE,NOTICE_DATE,PREDICT_FINANCE_CODE,"
                "PREDICT_TYPE,PREDICT_AMT_LOWER,PREDICT_AMT_UPPER,"
                "ADD_AMP_LOWER,ADD_AMP_UPPER,CHANGE_REASON_EXPLAIN"
            ),
            "filter": f'(SECURITY_CODE="{c}")',
            "pageNumber": 1,
            "pageSize": 2,
            "sortColumns": "NOTICE_DATE",
            "sortTypes": -1,
        },
        headers=_HTTP_HEADERS,
        timeout=timeout,
    )
    r.raise_for_status()
    rows = ((r.json().get("result") or {}).get("data")) or []
    if not rows:
        return {}
    row = rows[0]
    return {
        "report_date": str(row.get("REPORT_DATE") or "")[:10],
        "notice_date": str(row.get("NOTICE_DATE") or "")[:10],
        "predict_type": str(row.get("PREDICT_TYPE") or "").strip(),
        "amp_low": _to_float(row.get("ADD_AMP_LOWER")),
        "amp_high": _to_float(row.get("ADD_AMP_UPPER")),
        "reason_short": _clean_text(row.get("CHANGE_REASON_EXPLAIN"), 120),
    }


def fetch_upcoming_unlocks(code: str, ref_date: date | None = None, timeout: float = 6.0) -> dict[str, Any]:
    c = str(code).strip().zfill(6)
    today = ref_date or datetime.now(TZ).date()
    r = requests.get(
        _EM_DATA_URL,
        params={
            "reportName": "RPT_LIFT_STAGE",
            "columns": "SECURITY_CODE,FREE_DATE,FREE_SHARES_TYPE,CURRENT_FREE_SHARES,FREE_RATIO,TOTAL_RATIO",
            "filter": f'(SECURITY_CODE="{c}")',
            "pageNumber": 1,
            "pageSize": 5,
            "sortColumns": "FREE_DATE",
            "sortTypes": -1,
        },
        headers=_HTTP_HEADERS,
        timeout=timeout,
    )
    r.raise_for_status()
    rows = ((r.json().get("result") or {}).get("data")) or []
    upcoming: list[dict[str, Any]] = []
    for row in rows:
        fd = _parse_date(row.get("FREE_DATE"))
        if fd is None:
            continue
        days_left = (fd - today).days
        if not (0 <= days_left <= 90):
            continue
        free_ratio = _to_float(row.get("FREE_RATIO")) or 0.0
        total_ratio = _to_float(row.get("TOTAL_RATIO")) or 0.0
        upcoming.append({
            "free_date": fd.isoformat(),
            "days_left": days_left,
            "shares_type": str(row.get("FREE_SHARES_TYPE") or "").strip(),
            "free_ratio": round(free_ratio, 4),
            "total_ratio": round(total_ratio, 4),
        })
    upcoming.sort(key=lambda x: x["days_left"])
    urgent = None
    for item in upcoming:
        if item["days_left"] <= 45 and (item["total_ratio"] >= 0.05 or item["free_ratio"] >= 0.15):
            urgent = item
            break
    return {"upcoming": upcoming, "urgent_unlock": urgent}


def fetch_broker_reports(code: str, ref_date: date | None = None, timeout: float = 6.0) -> dict[str, Any]:
    c = str(code).strip().zfill(6)
    today = ref_date or datetime.now(TZ).date()
    begin_120 = (today - timedelta(days=120)).isoformat()
    cutoff_90 = today - timedelta(days=90)
    r = requests.get(
        _EM_REPORT_URL,
        params={
            "cb": "",
            "industryCode": "*",
            "pageSize": 8,
            "industry": "*",
            "rating": "",
            "ratingChange": "",
            "beginTime": begin_120,
            "endTime": today.isoformat(),
            "pageNo": 1,
            "fields": "",
            "qType": 0,
            "code": c,
        },
        headers=_HTTP_HEADERS,
        timeout=timeout,
    )
    r.raise_for_status()
    rows = (r.json().get("data")) or []
    if not rows:
        return {
            "report_count_90d": 0,
            "buy_count": 0,
            "buy_ratio": 0.0,
            "indv_indu_code": "",
            "indv_indu_name": "",
            "forward_pe_this": None,
            "forward_pe_next": None,
            "forward_eps_this": None,
            "forward_eps_next": None,
            "implied_eps_growth": None,
            "latest_reports": [],
        }

    recent_90 = []
    pe_this_vals: list[float] = []
    pe_next_vals: list[float] = []
    eps_this_vals: list[float] = []
    eps_next_vals: list[float] = []
    indv_code = ""
    indv_name = ""

    for row in rows:
        pd_dt = _parse_date(row.get("publishDate"))
        if not indv_code and row.get("indvInduCode"):
            indv_code = str(row.get("indvInduCode") or "").strip()
            indv_name = str(row.get("indvInduName") or "").strip()
        if pd_dt is None or pd_dt >= cutoff_90:
            recent_90.append(row)
        p_this = _to_float(row.get("predictThisYearPe"), positive_only=True)
        p_next = _to_float(row.get("predictNextYearPe"), positive_only=True)
        e_this = _to_float(row.get("predictThisYearEps"))
        e_next = _to_float(row.get("predictNextYearEps"))
        if p_this is not None:
            pe_this_vals.append(p_this)
        if p_next is not None:
            pe_next_vals.append(p_next)
        if e_this is not None:
            eps_this_vals.append(e_this)
        if e_next is not None:
            eps_next_vals.append(e_next)

    buy_cnt = 0
    for row in recent_90:
        rt = str(row.get("emRatingName") or row.get("sRatingName") or "").strip()
        if any(k in rt for k in _BUY_RATINGS):
            buy_cnt += 1
    cnt_90 = len(recent_90)
    buy_ratio = round(buy_cnt / cnt_90, 3) if cnt_90 > 0 else 0.0

    fwd_eps_this = round(statistics.median(eps_this_vals), 3) if eps_this_vals else None
    fwd_eps_next = round(statistics.median(eps_next_vals), 3) if eps_next_vals else None
    implied_g = None
    if fwd_eps_this is not None and fwd_eps_next is not None and fwd_eps_this > 0:
        implied_g = round((fwd_eps_next - fwd_eps_this) / abs(fwd_eps_this), 3)

    latest_reports = []
    for row in rows[:3]:
        ic = str(row.get("infoCode") or "").strip()
        latest_reports.append({
            "title": _clean_text(row.get("title"), 80),
            "rating": str(row.get("emRatingName") or row.get("sRatingName") or "").strip(),
            "org": str(row.get("orgSName") or "").strip(),
            "date": str(row.get("publishDate") or "")[:10],
            "url": f"https://data.eastmoney.com/report/zw_stock.jshtml?infocode={ic}" if ic else "",
        })

    return {
        "report_count_90d": cnt_90,
        "buy_count": buy_cnt,
        "buy_ratio": buy_ratio,
        "indv_indu_code": indv_code,
        "indv_indu_name": indv_name,
        "forward_pe_this": round(statistics.median(pe_this_vals), 2) if pe_this_vals else None,
        "forward_pe_next": round(statistics.median(pe_next_vals), 2) if pe_next_vals else None,
        "forward_eps_this": fwd_eps_this,
        "forward_eps_next": fwd_eps_next,
        "implied_eps_growth": implied_g,
        "latest_reports": latest_reports,
    }


def fetch_announcements_30d(
    codes: list[str],
    ref_date: date | None = None,
    timeout: float = 6.0,
) -> dict[str, list[dict[str, Any]]]:
    clean = sorted({str(c).strip().zfill(6) for c in codes if str(c).strip().isdigit()})
    if not clean:
        return {}
    today = ref_date or datetime.now(TZ).date()
    cutoff = today - timedelta(days=30)
    r = requests.get(
        _EM_ANN_URL,
        params={
            "sr": -1,
            "page_size": 40,
            "page_index": 1,
            "ann_type": "A",
            "stock_list": ",".join(clean),
            "f_node": "0",
            "s_node": "0",
        },
        headers=_HTTP_HEADERS,
        timeout=timeout,
    )
    r.raise_for_status()
    rows = ((r.json().get("data") or {}).get("list")) or []
    out: dict[str, list[dict[str, Any]]] = {c: [] for c in clean}
    for row in rows:
        dt = _parse_date(row.get("notice_date"))
        if dt is not None and dt < cutoff:
            continue
        title = _clean_text(row.get("title"), 100)
        art_code = str(row.get("art_code") or "").strip()
        row_codes = [str(x.get("stock_code") or "").strip().zfill(6) for x in (row.get("codes") or []) if isinstance(x, dict)]
        level = _classify_announcement(title)
        for c in row_codes:
            if c not in out:
                continue
            out[c].append({
                "date": dt.isoformat() if dt else today.isoformat(),
                "title": title,
                "level": level,
                "art_code": art_code,
                "url": f"https://data.eastmoney.com/notices/detail/{c}/{art_code}.html" if art_code else "",
            })
    return out


def fetch_industry_and_policy_context(
    stocks_meta: list[dict[str, Any]],
    indu_codes: list[str],
    ref_date: date | None = None,
    timeout: float = 6.0,
) -> dict[str, Any]:
    today = ref_date or datetime.now(TZ).date()
    begin_45 = (today - timedelta(days=45)).isoformat()
    sector_kws = _extract_sector_keywords(stocks_meta)
    unique_inds = []
    for ic in indu_codes:
        s = str(ic or "").strip()
        if s and s not in unique_inds:
            unique_inds.append(s)
    unique_inds = unique_inds[:6]

    industry_reports: list[dict[str, Any]] = []
    macro_reports: list[dict[str, Any]] = []
    policy_flashes: list[dict[str, Any]] = []

    def _pull_ind(ic: str) -> list[dict[str, Any]]:
        r = requests.get(
            _EM_REPORT_URL,
            params={
                "cb": "",
                "industryCode": ic,
                "pageSize": 2,
                "industry": "*",
                "rating": "",
                "ratingChange": "",
                "beginTime": begin_45,
                "endTime": today.isoformat(),
                "pageNo": 1,
                "fields": "",
                "qType": 1,
            },
            headers=_HTTP_HEADERS,
            timeout=timeout,
        )
        r.raise_for_status()
        res = []
        for row in (r.json().get("data") or [])[:2]:
            infoc = str(row.get("infoCode") or "").strip()
            res.append({
                "industry_code": ic,
                "industry": str(row.get("industryName") or "").strip(),
                "title": _clean_text(row.get("title"), 80),
                "rating": str(row.get("emRatingName") or "").strip(),
                "org": str(row.get("orgSName") or "").strip(),
                "date": str(row.get("publishDate") or "")[:10],
                "url": f"https://data.eastmoney.com/report/zw_industry.jshtml?infocode={infoc}" if infoc else "",
            })
        return res

    def _pull_macro() -> list[dict[str, Any]]:
        r = requests.get(
            _EM_REPORT_URL,
            params={
                "cb": "",
                "industryCode": "*",
                "pageSize": 4,
                "industry": "*",
                "rating": "",
                "ratingChange": "",
                "beginTime": begin_45,
                "endTime": today.isoformat(),
                "pageNo": 1,
                "fields": "",
                "qType": 2,
            },
            headers=_HTTP_HEADERS,
            timeout=timeout,
        )
        r.raise_for_status()
        res = []
        for row in (r.json().get("data") or [])[:4]:
            infoc = str(row.get("infoCode") or "").strip()
            res.append({
                "title": _clean_text(row.get("title"), 80),
                "org": str(row.get("orgSName") or "").strip(),
                "date": str(row.get("publishDate") or "")[:10],
                "url": f"https://data.eastmoney.com/report/zw_macrorate.jshtml?infocode={infoc}" if infoc else "",
            })
        return res

    def _pull_fastnews(col: str) -> list[dict[str, Any]]:
        r = requests.get(
            _EM_FASTNEWS_URL,
            params={"client": "web", "biz": "web_724", "fastColumn": col, "sortEnd": "", "pageSize": 15, "req_trace": "1"},
            headers=_HTTP_HEADERS,
            timeout=timeout,
        )
        r.raise_for_status()
        rows = ((r.json().get("data") or {}).get("fastNewsList")) or []
        out_f = []
        for row in rows:
            title = _clean_text(row.get("title"), 90)
            summary = _clean_text(row.get("summary"), 140)
            text = f"{title} {summary}"
            matched_sec = [kw for kw in sector_kws if kw in text]
            matched_mac = [kw for kw in _POLICY_MACRO_KWS if kw in text]
            score = len(matched_sec) * 3 + len(matched_mac)
            if score <= 0:
                continue
            out_f.append({
                "time": str(row.get("showTime") or "").strip(),
                "title": title,
                "summary": summary,
                "col": col,
                "matched_sectors": matched_sec,
                "matched_macro": matched_mac[:3],
                "score": score,
            })
        return out_f

    with ThreadPoolExecutor(max_workers=6) as ex:
        futs: list[tuple[str, Any]] = []
        for ic in unique_inds:
            futs.append(("ind", ex.submit(_pull_ind, ic)))
        futs.append(("macro", ex.submit(_pull_macro)))
        futs.append(("news", ex.submit(_pull_fastnews, "101")))
        futs.append(("news", ex.submit(_pull_fastnews, "105")))
        seen_titles: set[str] = set()
        for kind, fut in futs:
            try:
                res = fut.result()
            except Exception:  # noqa: BLE001
                continue
            if kind == "ind":
                industry_reports.extend(res)
            elif kind == "macro":
                macro_reports.extend(res)
            else:
                for it in res:
                    key = re.sub(r"\s+", "", it["title"])[:24]
                    if key and key not in seen_titles:
                        seen_titles.add(key)
                        policy_flashes.append(it)

    policy_flashes.sort(key=lambda x: x.get("time") or "", reverse=True)
    policy_flashes.sort(key=lambda x: int(x.get("score") or 0), reverse=True)
    return {
        "sector_keywords": sector_kws,
        "industry_reports": industry_reports[:12],
        "macro_reports": macro_reports[:6],
        "policy_flashes": policy_flashes[:12],
    }


# ── 纯代码确定性红线排雷与 4×25=100 透明评分 ──────────────────────────────────


def _clamp(val: float, lo: float = 0.0, hi: float = 25.0) -> int:
    return int(round(max(lo, min(hi, val))))


def evaluate_stock_fundamental(
    raw: dict[str, Any] | None,
    *,
    name: str = "",
    sector: str = "",
    thesis_note: str = "",
    invalidation_note: str = "",
    ref_date: date | None = None,
) -> dict[str, Any]:
    """根据结构化财务、估值、公告、解禁、研报与政策匹配执行确定性排雷与评分。"""
    raw = raw if isinstance(raw, dict) else {}
    today = ref_date or datetime.now(TZ).date()

    val = raw.get("valuation") if isinstance(raw.get("valuation"), dict) else {}
    fin = raw.get("financials") if isinstance(raw.get("financials"), dict) else {}
    latest_fin = fin.get("latest") if isinstance(fin.get("latest"), dict) else {}
    prev_fin = fin.get("prev") if isinstance(fin.get("prev"), dict) else {}
    org = raw.get("profile") if isinstance(raw.get("profile"), dict) else {}
    fc = raw.get("forecast") if isinstance(raw.get("forecast"), dict) else {}
    ul = raw.get("unlocks") if isinstance(raw.get("unlocks"), dict) else {}
    br = raw.get("broker_reports") if isinstance(raw.get("broker_reports"), dict) else {}
    anns = raw.get("announcements") if isinstance(raw.get("announcements"), list) else []
    ind_cnt = int(raw.get("matched_industry_reports") or 0)
    pol_cnt = int(raw.get("matched_policy_flashes") or 0)

    has_fin = bool(latest_fin)
    has_val = bool(val and (val.get("pe_ttm") is not None or val.get("pb") is not None))
    has_ann = len(anns) > 0
    has_reports = int(br.get("report_count_90d") or 0) > 0 or len(br.get("latest_reports") or []) > 0

    if not (has_fin or has_val or has_ann or has_reports):
        return {
            "data_complete": False,
            "thesis_status": "unverified",
            "thesis_label": _STATUS_LABELS["unverified"],
            "fund_score": None,
            "subscores": {},
            "is_financial": False,
            "em_industry": str(org.get("em_industry") or br.get("indv_indu_name") or ""),
            "main_business": str(org.get("main_business") or ""),
            "report_period": "",
            "pe_ttm": None,
            "pb": None,
            "fwd_pe_next": None,
            "rev_yoy": None,
            "deduct_np_yoy": None,
            "roe": None,
            "gross_margin": None,
            "debt_ratio": None,
            "ocf_ps": None,
            "eps": None,
            "red_flags": [],
            "watch_flags": [],
            "positives": [],
            "valuation_stretched": False,
            "urgent_unlock": None,
            "report_count_90d": 0,
            "buy_ratio": 0.0,
            "latest_reports": [],
            "latest_announcements": [],
            "forecast": None,
            "one_line_thesis": thesis_note,
            "invalidation_watch": invalidation_note,
        }

    em_ind = str(org.get("em_industry") or br.get("indv_indu_name") or "").strip()
    ind_txt = f"{em_ind} {sector}"
    gross_margin = _to_float(latest_fin.get("gross_margin"))
    debt_ratio = _to_float(latest_fin.get("debt_ratio"))
    is_financial = any(k in ind_txt for k in ("银行", "保险", "证券", "多元金融", "信托")) or (
        gross_margin is None and debt_ratio is not None and debt_ratio > 80.0
    )

    pe_ttm = _to_float(val.get("pe_ttm"))
    pb = _to_float(val.get("pb"))
    fwd_pe_next = _to_float(br.get("forward_pe_next"), positive_only=True)
    implied_eps_g = _to_float(br.get("implied_eps_growth"))
    cnt_90 = int(br.get("report_count_90d") or 0)
    buy_ratio = float(br.get("buy_ratio") or 0.0)

    rev_yoy = _to_float(latest_fin.get("rev_yoy"))
    deduct_np = _to_float(latest_fin.get("deduct_np"))
    deduct_np_yoy = _to_float(latest_fin.get("deduct_np_yoy"))
    roe = _to_float(latest_fin.get("roe"))
    ocf_ps = _to_float(latest_fin.get("ocf_ps"))
    eps = _to_float(latest_fin.get("eps"))
    rev_accel = _to_float(fin.get("rev_accel"))
    report_date_s = str(latest_fin.get("report_date") or "")
    report_type_s = str(latest_fin.get("report_type") or "")
    report_period = f"{report_date_s} {report_type_s}".strip()

    fc_notice_dt = _parse_date(fc.get("notice_date"))
    fc_rep_dt = _parse_date(fc.get("report_date"))
    fin_rep_dt = _parse_date(report_date_s)
    fc_fresh = bool(
        fc.get("predict_type")
        and fc_notice_dt is not None
        and 0 <= (today - fc_notice_dt).days <= 180
        and (fin_rep_dt is None or fc_rep_dt is None or fc_rep_dt >= fin_rep_dt)
    )
    fc_type = str(fc.get("predict_type") or "").strip() if fc_fresh else ""
    fc_amp_low = _to_float(fc.get("amp_low")) if fc_fresh else None

    urgent_unlock = ul.get("urgent_unlock") if isinstance(ul.get("urgent_unlock"), dict) else None

    red_flags: list[str] = []
    watch_flags: list[str] = []
    positives: list[str] = []

    # ── 硬红线（任一触发即强制 broken） ──
    if "ST" in str(name or "").upper():
        red_flags.append("ST/*ST 风险警示标的")

    severe_anns = [a for a in anns if a.get("level") == "severe_redline"]
    for a in severe_anns[:2]:
        red_flags.append(f"重大合规/违约公告({a.get('date', '')}): {a.get('title', '')[:42]}")

    if fc_fresh:
        if fc_type in ("首亏", "续亏"):
            red_flags.append(f"最新业绩预告{fc_type}({fc.get('report_date', '')})")
        elif fc_type == "预减" and fc_amp_low is not None and fc_amp_low <= -50.0:
            red_flags.append(f"最新业绩预告预减超50%(下限 {fc_amp_low:.1f}%)")

    if prev_fin:
        p_rev_yoy = _to_float(prev_fin.get("rev_yoy"))
        p_deduct_np = _to_float(prev_fin.get("deduct_np"))
        p_deduct_yoy = _to_float(prev_fin.get("deduct_np_yoy"))
        cur_bad = (rev_yoy is not None and rev_yoy < -15.0) and (
            (deduct_np is not None and deduct_np < 0) or (deduct_np_yoy is not None and deduct_np_yoy < -50.0)
        )
        prev_bad = (p_rev_yoy is not None and p_rev_yoy < -15.0) and (
            (p_deduct_np is not None and p_deduct_np < 0) or (p_deduct_yoy is not None and p_deduct_yoy < -50.0)
        )
        if cur_bad and prev_bad:
            red_flags.append(f"连续两期财报失速(营收同比 {rev_yoy:+.1f}% / 扣非严重恶化)")

    if (not is_financial) and debt_ratio is not None and ocf_ps is not None and deduct_np is not None:
        if debt_ratio >= 85.0 and ocf_ps < 0 and deduct_np < 0:
            red_flags.append(f"非金融高负债偿债警报(负债率 {debt_ratio:.1f}% 且现金流/扣非双负)")

    # ── 观察警告项 ──
    if (rev_yoy is not None and rev_yoy < 0) or (deduct_np_yoy is not None and deduct_np_yoy < -30.0):
        parts = []
        if rev_yoy is not None and rev_yoy < 0:
            parts.append(f"营收同比 {rev_yoy:+.1f}%")
        if deduct_np_yoy is not None and deduct_np_yoy < -30.0:
            parts.append(f"扣非同比 {deduct_np_yoy:+.1f}%")
        watch_flags.append("业绩增速承压(" + " / ".join(parts) + ")")

    bear_anns = [a for a in anns if a.get("level") == "bearish"]
    if bear_anns:
        watch_flags.append(f"近30日偏空公告({bear_anns[0].get('date', '')}): {bear_anns[0].get('title', '')[:36]}")

    if urgent_unlock:
        watch_flags.append(
            f"临近大额解禁({urgent_unlock.get('free_date')}, {urgent_unlock.get('days_left')}天后, "
            f"占总股本 {float(urgent_unlock.get('total_ratio') or 0):.1%}/占流通 {float(urgent_unlock.get('free_ratio') or 0):.1%})"
        )

    if (not is_financial) and eps is not None and ocf_ps is not None and eps > 0 and ocf_ps < 0:
        watch_flags.append(f"盈利现金流背离(EPS {eps:.2f} 但每股经营现金流 {ocf_ps:.2f})")

    if (not is_financial) and deduct_np is not None and ocf_ps is not None and deduct_np < 0 and ocf_ps < 0:
        watch_flags.append(f"扣非与经营现金流双负(每股现金流 {ocf_ps:.2f})")

    profit_inflection = bool(
        pe_ttm is not None
        and pe_ttm > 0
        and deduct_np_yoy is not None
        and deduct_np_yoy >= 50.0
        and rev_yoy is not None
        and rev_yoy >= 10.0
    )
    valuation_stretched = bool(
        pe_ttm is not None
        and (pe_ttm > 120.0 or pe_ttm < 0)
        and (rev_yoy is None or rev_yoy < 25.0)
        and (not profit_inflection)
        and (fwd_pe_next is None or fwd_pe_next > 80.0)
    )
    if valuation_stretched:
        watch_flags.append(f"估值显著偏高(PE_TTM {pe_ttm:.1f} 且高增长未兑现)")

    # ── 积极证据 ──
    bull_anns = [a for a in anns if a.get("level") == "bullish"]
    if rev_yoy is not None and rev_yoy >= 25.0:
        positives.append(f"营收高增 {rev_yoy:+.1f}%")
    if deduct_np_yoy is not None and deduct_np_yoy >= 30.0:
        positives.append(f"扣非净利高增 {deduct_np_yoy:+.1f}%")
    if fc_fresh and fc_type in ("预增", "扭亏"):
        positives.append(f"最新业绩预告{fc_type}")
    if bull_anns:
        positives.append(f"近30日利好公告: {bull_anns[0].get('title', '')[:32]}")
    if cnt_90 >= 3 and buy_ratio >= 0.7:
        positives.append(f"近90日 {cnt_90} 篇研报覆盖({buy_ratio:.0%}买入/增持)")
    if pol_cnt > 0:
        positives.append(f"命中 {pol_cnt} 条板块/政策催化快讯")

    # ── 4×25 = 100 透明评分 ──
    g_score = 10.0
    if rev_yoy is not None:
        if rev_yoy >= 25.0:
            g_score += 8.0
        elif rev_yoy >= 10.0:
            g_score += 5.0
        elif rev_yoy < 0:
            g_score -= 5.0
    if deduct_np_yoy is not None:
        if deduct_np_yoy >= 30.0:
            g_score += 7.0
        elif deduct_np_yoy >= 10.0:
            g_score += 4.0
        elif deduct_np_yoy < -20.0:
            g_score -= 5.0
    if rev_accel is not None and rev_accel > 5.0:
        g_score += 3.0
    if fc_fresh and fc_type in ("预增", "扭亏"):
        g_score += 4.0

    q_score = 12.0
    if roe is not None:
        if roe >= 12.0:
            q_score += 5.0
        elif roe >= 6.0:
            q_score += 2.0
        elif roe < 0:
            q_score -= 4.0
    if (not is_financial) and gross_margin is not None:
        if gross_margin >= 30.0:
            q_score += 4.0
        elif gross_margin >= 20.0:
            q_score += 2.0
        elif gross_margin < 12.0:
            q_score -= 3.0
    if ocf_ps is not None:
        if ocf_ps > 0:
            q_score += 4.0
        elif (not is_financial) and eps is not None and eps > 0:
            q_score -= 4.0
    if (not is_financial) and debt_ratio is not None and debt_ratio > 70.0:
        q_score -= 4.0

    v_score = 10.0
    if (fwd_pe_next is not None and 0 < fwd_pe_next <= 35.0) or (pe_ttm is not None and 0 < pe_ttm <= 35.0):
        v_score += 6.0
    elif pe_ttm is not None and 0 < pe_ttm <= 60.0 and rev_yoy is not None and rev_yoy >= 20.0:
        v_score += 3.0
    elif valuation_stretched:
        v_score -= 5.0
    if cnt_90 >= 3 and buy_ratio >= 0.7:
        v_score += 5.0
    elif cnt_90 >= 1:
        v_score += 2.0
    if implied_eps_g is not None and implied_eps_g >= 0.20:
        v_score += 4.0

    c_score = 12.0
    if bull_anns:
        c_score += 5.0
    if ind_cnt >= 1:
        c_score += 4.0
    if pol_cnt >= 1:
        c_score += 4.0
    if bear_anns:
        c_score -= 6.0
    if urgent_unlock:
        c_score -= 5.0
    if red_flags:
        c_score -= 12.0

    subscores = {
        "growth": _clamp(g_score),
        "quality": _clamp(q_score),
        "valuation": _clamp(v_score),
        "catalyst": _clamp(c_score),
    }
    fund_score = sum(subscores.values())

    has_severe_watch = any(
        any(k in wf for k in ("业绩增速承压", "偏空公告", "大额解禁", "双负"))
        for wf in watch_flags
    )
    if red_flags:
        thesis_status = "broken"
    elif fund_score >= 68 and (
        len(watch_flags) == 0
        or (
            len(watch_flags) == 1
            and not has_severe_watch
            and rev_yoy is not None
            and rev_yoy >= 25.0
            and (valuation_stretched or fund_score >= 72)
        )
    ):
        thesis_status = "strong"
    elif fund_score >= 48 and len(watch_flags) <= 1:
        thesis_status = "intact"
    else:
        thesis_status = "watch"

    return {
        "data_complete": bool(has_fin or has_val),
        "thesis_status": thesis_status,
        "thesis_label": _STATUS_LABELS[thesis_status],
        "fund_score": fund_score,
        "subscores": subscores,
        "is_financial": is_financial,
        "em_industry": em_ind,
        "main_business": str(org.get("main_business") or ""),
        "report_period": report_period,
        "pe_ttm": pe_ttm,
        "pb": pb,
        "fwd_pe_next": fwd_pe_next,
        "fwd_eps_this": br.get("forward_eps_this"),
        "fwd_eps_next": br.get("forward_eps_next"),
        "implied_eps_growth": implied_eps_g,
        "circ_mv_yi": val.get("circ_mv_yi"),
        "tot_mv_yi": val.get("tot_mv_yi"),
        "rev_yoy": round(rev_yoy, 2) if rev_yoy is not None else None,
        "rev_accel": rev_accel,
        "deduct_np_yoy": round(deduct_np_yoy, 2) if deduct_np_yoy is not None else None,
        "roe": round(roe, 2) if roe is not None else None,
        "gross_margin": round(gross_margin, 2) if gross_margin is not None else None,
        "debt_ratio": round(debt_ratio, 2) if debt_ratio is not None else None,
        "ocf_ps": round(ocf_ps, 2) if ocf_ps is not None else None,
        "eps": round(eps, 2) if eps is not None else None,
        "red_flags": red_flags,
        "watch_flags": watch_flags,
        "positives": positives,
        "valuation_stretched": valuation_stretched,
        "urgent_unlock": urgent_unlock,
        "upcoming_unlocks": ul.get("upcoming") or [],
        "report_count_90d": cnt_90,
        "buy_ratio": buy_ratio,
        "latest_reports": br.get("latest_reports") or [],
        "latest_announcements": anns[:5],
        "forecast": fc if fc_fresh else None,
        "one_line_thesis": thesis_note,
        "invalidation_watch": invalidation_note,
    }


# ── 可选 Gemini 政策/产业定性综合 + 纯代码权限防护栏 ───────────────────────────


def apply_ai_synthesis_guard(stock_eval: dict[str, Any], ai_item: dict[str, Any] | None) -> dict[str, Any]:
    """纯代码权限护栏：AI 仅可补充逻辑摘要与证伪警告，绝不可覆盖财务数字或为 broken 标的洗白。"""
    if not isinstance(ai_item, dict):
        return stock_eval
    out = dict(stock_eval)
    verdict = str(ai_item.get("ai_verdict") or "").strip()
    thesis = _clean_text(ai_item.get("one_line_thesis"), 140)
    inv_watch = _clean_text(ai_item.get("invalidation_watch"), 140)
    ev_refs = [str(x).strip() for x in (ai_item.get("evidence_refs") or []) if str(x).strip()]
    risks = [_clean_text(x, 100) for x in (ai_item.get("risks") or []) if str(x).strip()]
    cats = [_clean_text(x, 100) for x in (ai_item.get("catalysts") or []) if str(x).strip()]

    out["ai_verdict"] = verdict
    if thesis:
        out["one_line_thesis"] = thesis
    if inv_watch:
        out["invalidation_watch"] = inv_watch
    out["ai_catalysts"] = cats[:3]
    out["ai_risks"] = risks[:3]
    out["ai_evidence_refs"] = ev_refs[:4]

    cur_status = str(out.get("thesis_status") or "unverified")
    # 绝不允许 AI 把确定性 red_flags 触发的 broken 标的升级
    if cur_status == "broken":
        return out

    if verdict == "证伪" and ev_refs and risks:
        out["thesis_status"] = "broken"
        out["thesis_label"] = _STATUS_LABELS["broken"]
        rfs = list(out.get("red_flags") or [])
        rfs.append(f"AI政策/基本面证伪（请复核来源）：{risks[0][:60]}")
        out["red_flags"] = rfs
    elif verdict == "谨慎" and cur_status == "strong":
        wfs = list(out.get("watch_flags") or [])
        new_st = "watch" if wfs else "intact"
        out["thesis_status"] = new_st
        out["thesis_label"] = _STATUS_LABELS[new_st]
        if risks:
            wfs.append(f"AI提示谨慎：{risks[0][:50]}")
            out["watch_flags"] = wfs
    return out


def enrich_with_gemini_policy(
    snapshot: dict[str, Any],
    api_key: str = "",
    model: str = "",
) -> dict[str, Any]:
    """用 Gemini 对结构化财务/研报/公告/政策快讯做定性综合（无 Key 或失败时零报错降级）。"""
    key = str(api_key or os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY") or "").strip()
    out = dict(snapshot)
    if not key:
        out["ai_used"] = False
        out["ai_model"] = ""
        return out

    try:
        from google import genai
        from google.genai import types
    except Exception:  # noqa: BLE001
        out["ai_used"] = False
        out["ai_model"] = ""
        return out

    stocks = out.get("stocks") or {}
    compact_stocks = []
    for code, st in stocks.items():
        compact_stocks.append({
            "code": code,
            "name": st.get("name"),
            "sector": st.get("sector"),
            "em_industry": st.get("em_industry"),
            "thesis_status_det": st.get("thesis_status"),
            "fund_score": st.get("fund_score"),
            "report_period": st.get("report_period"),
            "pe_ttm": st.get("pe_ttm"),
            "fwd_pe_next": st.get("fwd_pe_next"),
            "rev_yoy": st.get("rev_yoy"),
            "deduct_np_yoy": st.get("deduct_np_yoy"),
            "gross_margin": st.get("gross_margin"),
            "roe": st.get("roe"),
            "red_flags": st.get("red_flags"),
            "watch_flags": st.get("watch_flags"),
            "positives": st.get("positives"),
            "latest_reports": [f"{x.get('date')} {x.get('org')}: {x.get('title')}" for x in (st.get("latest_reports") or [])],
            "latest_announcements": [f"{x.get('date')} [{x.get('level')}] {x.get('title')}" for x in (st.get("latest_announcements") or [])],
            "user_thesis_note": st.get("one_line_thesis"),
        })

    ctx = {
        "as_of": out.get("updated_at"),
        "stocks": compact_stocks,
        "industry_reports": [f"{x.get('date')} {x.get('industry')}: {x.get('title')}" for x in (out.get("industry_reports") or [])[:8]],
        "macro_reports": [f"{x.get('date')} {x.get('org')}: {x.get('title')}" for x in (out.get("macro_reports") or [])[:4]],
        "policy_flashes": [f"{x.get('time')} {x.get('title')}" for x in (out.get("policy_flashes") or [])[:10]],
    }
    prompt = (
        "你是严谨的 A 股产业政策与基本面投研助理。仅依据以下已提供的官方结构化财报、估值、公告、研报标题与政策快讯进行综合研判，严禁编造任何数字或未出现的事件。\n"
        "请输出 JSON：\n"
        "1. macro_policy_summary：用 1-2 句概括当前宏观与产业政策基调。\n"
        "2. sector_briefs：按涉及的核心板块总结 policy_bias(利好/中性/承压)、summary、key_catalyst、key_risk。\n"
        "3. stock_evals：逐只给出 ai_verdict(仅限 强化/不变/谨慎/证伪)、one_line_thesis(一句话核心逻辑)、invalidation_watch(最该盯的证伪信号)、catalysts、risks、evidence_refs(引用上面出现过的公告/研报/快讯标题或财报期间)。\n"
        "规则：仅在证据明确指向重大基本面或政策证伪时才能给「证伪」，且必须在 evidence_refs 和 risks 中写明依据。\n\n"
        f"输入数据：\n{json.dumps(ctx, ensure_ascii=False)}"
    )

    models_to_try = [model] if model else []
    for m in _AI_MODELS:
        if m not in models_to_try:
            models_to_try.append(m)

    client = genai.Client(api_key=key)
    parsed: dict[str, Any] | None = None
    used_model = ""
    for mname in models_to_try:
        try:
            resp = client.models.generate_content(
                model=mname,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=AIPolicySynthesis,
                ),
            )
            txt = getattr(resp, "text", "") or ""
            if txt.strip():
                obj = AIPolicySynthesis.model_validate_json(txt)
                parsed = obj.model_dump()
                used_model = mname
                break
        except Exception:  # noqa: BLE001
            continue

    if not parsed:
        out["ai_used"] = False
        out["ai_model"] = ""
        return out

    out["ai_used"] = True
    out["ai_model"] = used_model
    out["macro_policy_summary"] = _clean_text(parsed.get("macro_policy_summary"), 240)
    out["sector_briefs"] = [
        {
            "sector": _clean_text(b.get("sector"), 40),
            "policy_bias": _clean_text(b.get("policy_bias"), 20),
            "summary": _clean_text(b.get("summary"), 160),
            "key_catalyst": _clean_text(b.get("key_catalyst"), 100),
            "key_risk": _clean_text(b.get("key_risk"), 100),
        }
        for b in (parsed.get("sector_briefs") or [])
        if b.get("sector")
    ]
    eval_by_code = {str(e.get("code") or "").strip().zfill(6): e for e in (parsed.get("stock_evals") or [])}
    new_stocks = {}
    for code, st in stocks.items():
        new_stocks[code] = apply_ai_synthesis_guard(st, eval_by_code.get(code))
    out["stocks"] = new_stocks
    out["broken_codes"] = sorted(c for c, st in new_stocks.items() if st.get("thesis_status") == "broken")
    return out


# ── 原子缓存管理与统一入口 ────────────────────────────────────────────────────


def load_cached_fundamentals(state_dir: Path | str = DEFAULT_STATE) -> dict[str, Any] | None:
    p = Path(state_dir) / CACHE_FILENAME
    if not p.exists():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:  # noqa: BLE001
        return None


def _is_cache_fresh(cache: dict[str, Any] | None, codes: list[str], ttl_hours: float) -> bool:
    if not isinstance(cache, dict):
        return False
    stocks = cache.get("stocks")
    if not isinstance(stocks, dict):
        return False
    if any(c not in stocks for c in codes):
        return False
    ts_raw = str(cache.get("updated_at") or "").strip()
    if not ts_raw:
        return False
    try:
        dt = datetime.fromisoformat(ts_raw)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=TZ)
        age_sec = (datetime.now(TZ) - dt).total_seconds()
        return 0 <= age_sec <= max(0.1, float(ttl_hours)) * 3600.0
    except ValueError:
        return False


def refresh_fundamentals_cache(
    cfg: dict[str, Any],
    state_dir: Path | str = DEFAULT_STATE,
    api_key: str = "",
    use_ai: bool = True,
    timeout: float = 6.0,
    ref_date: date | None = None,
) -> dict[str, Any]:
    """并发抓取所有持仓与自选股的官方基本面、估值、公告、解禁、研报与政策快讯，评分后原子缓存。"""
    now_dt = datetime.now(TZ)
    today = ref_date or now_dt.date()
    metas = _collect_codes_meta(cfg)
    codes = [m["code"] for m in metas]

    valuations: dict[str, dict[str, Any]] = {}
    anns_map: dict[str, list[dict[str, Any]]] = {}
    per_stock_raw: dict[str, dict[str, Any]] = {m["code"]: {} for m in metas}
    errors: list[str] = []

    if codes:
        with ThreadPoolExecutor(max_workers=6) as ex:
            f_val = ex.submit(fetch_valuation_batch, codes, timeout)
            f_ann = ex.submit(fetch_announcements_30d, codes, today, timeout)
            stock_futs: list[tuple[str, str, Any]] = []
            for c in codes:
                stock_futs.append((c, "financials", ex.submit(fetch_f10_financials, c, timeout)))
                stock_futs.append((c, "profile", ex.submit(fetch_org_profile, c, timeout)))
                stock_futs.append((c, "forecast", ex.submit(fetch_earnings_forecast, c, timeout)))
                stock_futs.append((c, "unlocks", ex.submit(fetch_upcoming_unlocks, c, today, timeout)))
                stock_futs.append((c, "broker_reports", ex.submit(fetch_broker_reports, c, today, timeout)))

            try:
                valuations = f_val.result()
            except Exception as exc:  # noqa: BLE001
                errors.append(f"valuation: {exc}")
            try:
                anns_map = f_ann.result()
            except Exception as exc:  # noqa: BLE001
                errors.append(f"announcements: {exc}")
            for c, field, fut in stock_futs:
                try:
                    per_stock_raw[c][field] = fut.result()
                except Exception as exc:  # noqa: BLE001
                    per_stock_raw[c][field] = {}
                    errors.append(f"{c}.{field}: {exc}")

    indu_codes = [
        str((per_stock_raw[c].get("broker_reports") or {}).get("indv_indu_code") or "").strip()
        for c in codes
    ]
    ctx: dict[str, Any] = {"sector_keywords": [], "industry_reports": [], "macro_reports": [], "policy_flashes": []}
    if metas:
        try:
            ctx = fetch_industry_and_policy_context(metas, indu_codes, today, timeout=timeout)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"industry_policy: {exc}")

    ind_reports = ctx.get("industry_reports") or []
    pol_flashes = ctx.get("policy_flashes") or []
    ind_cnt_by_code: dict[str, int] = {}
    for rep in ind_reports:
        ic = str(rep.get("industry_code") or "").strip()
        if ic:
            ind_cnt_by_code[ic] = ind_cnt_by_code.get(ic, 0) + 1

    evaluated: dict[str, dict[str, Any]] = {}
    for m in metas:
        c = m["code"]
        raw = dict(per_stock_raw.get(c) or {})
        raw["valuation"] = valuations.get(c) or {}
        raw["announcements"] = anns_map.get(c) or []
        ic = str((raw.get("broker_reports") or {}).get("indv_indu_code") or "").strip()
        raw["matched_industry_reports"] = ind_cnt_by_code.get(ic, 0)
        sec_tokens = [t for t in _extract_sector_keywords([m])]
        raw["matched_policy_flashes"] = sum(
            1 for f in pol_flashes if any(t in (f.get("matched_sectors") or []) for t in sec_tokens)
        )
        ev = evaluate_stock_fundamental(
            raw,
            name=m["name"],
            sector=m["sector"],
            thesis_note=m["thesis_note"],
            invalidation_note=m["invalidation_note"],
            ref_date=today,
        )
        ev["code"] = c
        ev["name"] = m["name"]
        ev["sector"] = m["sector"]
        ev["held"] = m["held"]
        evaluated[c] = ev

    macro_summary = ""
    if pol_flashes:
        macro_summary = f"近段命中 {len(pol_flashes)} 条政策/产业快讯，重点关注：{pol_flashes[0].get('title', '')}"
    elif ctx.get("macro_reports"):
        macro_summary = f"最新宏观/策略报告：{ctx['macro_reports'][0].get('title', '')}"

    snapshot: dict[str, Any] = {
        "updated_at": now_dt.isoformat(timespec="seconds"),
        "as_of_date": today.isoformat(),
        "ai_used": False,
        "ai_model": "",
        "macro_policy_summary": macro_summary,
        "sector_briefs": [],
        "industry_reports": ind_reports,
        "macro_reports": ctx.get("macro_reports") or [],
        "policy_flashes": pol_flashes,
        "stocks": evaluated,
        "broken_codes": sorted(c for c, st in evaluated.items() if st.get("thesis_status") == "broken"),
        "errors_count": len(errors),
    }

    if use_ai and metas:
        snapshot = enrich_with_gemini_policy(snapshot, api_key=api_key)

    _atomic_write_text(
        Path(state_dir) / CACHE_FILENAME,
        json.dumps(snapshot, ensure_ascii=False, indent=2) + "\n",
    )
    return snapshot


def get_fundamentals_snapshot(
    cfg: dict[str, Any],
    state_dir: Path | str = DEFAULT_STATE,
    *,
    live: bool = False,
    force: bool = False,
    ttl_hours: float = DEFAULT_TTL_HOURS,
    api_key: str = "",
    use_ai: bool = True,
) -> dict[str, Any] | None:
    """读取或按 TTL 刷新基本面与政策缓存；live=False 时严禁发起任何网络请求。"""
    cache = load_cached_fundamentals(state_dir)
    if not live:
        return cache
    codes = [m["code"] for m in _collect_codes_meta(cfg)]
    if not force and _is_cache_fresh(cache, codes, ttl_hours):
        return cache
    return refresh_fundamentals_cache(
        cfg,
        state_dir=state_dir,
        api_key=api_key,
        use_ai=use_ai,
    )
