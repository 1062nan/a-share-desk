"""desk/screenshot.py — 券商/同花顺持仓截图与文本/表格智能解析及确定性校验。

流程：
1. Gemini 多模态视觉结构化提取（或免 Key 文本/表格解析）得到原始持仓与资金字段；
2. 本地股票池 + 在线新浪联想将证券简称映射为 6 位沪深 A 股代码；
3. 按腾讯实盘行情与本地日线收盘价执行确定性交叉校验：
   - 多张翻页截图自动去重；
   - 自动过滤 0 股清仓行与非沪深 A 股；
   - 自动检测并修正「成本 / 现价」列序倒置与「持仓 / 可用」倒置；
   - 校验 股数×现价≈市值、盈亏≈(现价-成本)×股数，并标注核对提示。
"""
from __future__ import annotations

import argparse
from difflib import SequenceMatcher
import json
import math
import os
from pathlib import Path
import re
import sys
from typing import Any
import unicodedata
from urllib.parse import quote

import pandas as pd
from pydantic import BaseModel, Field
import requests

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backtests import ashare  # noqa: E402
from desk import jobs  # noqa: E402

DEFAULT_DATA = Path(os.environ.get("DESK_DATA", ROOT / "data"))
MAX_SCREENSHOT_IMAGES = 5
MAX_IMAGE_BYTES = 10 * 1024 * 1024
ALLOWED_IMAGE_MIMES = {"image/png", "image/jpeg", "image/webp"}
DEFAULT_VISION_MODEL = "gemini-3.8-flash"
FALLBACK_VISION_MODELS = (
    "gemini-3.8-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.6-flash",
    "gemini-4-hydrogen",
    "gemini-2.5-flash",
)
V1BETA_EXTRA_MODELS = (
    "gemini-3.8-flash",
    "gemini-4-hydrogen",
    "gemini-3.5-flash-lite",
    "gemini-flash-latest",
)
_EXCLUDED_DISCOVERY_TOKENS = (
    "embedding",
    "tts",
    "audio",
    "live",
    "imagen",
    "veo",
    "aqa",
    "robotics",
    "computer-use",
    "deep-research",
    "decision",
    "gemma",
    "learnlm",
)
_PREFERRED_DISCOVERY_PREFIXES = (
    "gemini-3.8-flash",
    "gemini-4-hydrogen",
    "gemini-3.6-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.5-flash",
    "gemini-4-neon",
    "gemini-4-carbon",
)

VISION_PROMPT = """你是中国 A 股持仓截图精确识别助手。用户会上传 1 到 5 张同花顺、东方财富、雪球或国内券商 APP/PC 端的「持仓」页面截图（同一账户可能因屏幕滚动分多张截取）。

请严格按 JSON 结构提取信息，并遵守以下同花顺/券商界面识别规则：
1. 顶部资金汇总栏：
   - 提取「总资产」(total_assets)、「总市值」(total_market_value)、「可用资金/可用余额」(available_cash)、「可取资金」(withdrawable_cash)。
   - 若数字带「万」或「亿」（如 45.2万），换算为人民币元（452000.0）。
   - 如果页面看不到某项或被星号遮挡（****），填 null，绝不猜测。
2. 持仓列表每一行（同花顺手机端常见 4 列双行堆叠格式）：
   - 第 1 列上行：股票简称 (name)，下行：持仓市值 (market_value)（部分版本下方或左测带 6 位代码）。
   - 第 2 列上行：持仓盈亏额 (pnl)，下行：盈亏比例(%) (pnl_pct，填百分比数值如 -12.34 表示 -12.34%)。
   - 第 3 列上行：股票余额/当前持仓股数 (qty)，下行：可用余额/可卖股数 (available_qty)。通常取上行较大或等于下行的整数作为 qty。
   - 第 4 列上行：成本价/摊薄成本 (cost)，下行：现价/最新价 (current_price)。请仔细看表头列顺序，并结合盈亏正负辅助确认哪一个是成本价、哪一个是现价（亏损时 成本价 > 现价；盈利时 成本价 < 现价）。
3. 多张截图去重：
   - 若多张翻页截图中有重叠的同一只股票，请合并去重，优先保留信息完整、未被屏幕边缘截断的一条。
4. 代码与缺失字段规范：
   - 截图里明确可见 6 位数字代码时填写 `code`，**若截图未显示代码请保持 `code` 为空字符串 `""`，绝不要凭记忆编造 6 位股票代码**（后续代码层会精确查表）。
   - 若某只股仅显示 0 股历史清仓记录，如实保留 `qty: 0`（或跳过）。
   - 如有不确定或画面截断的地方，写入顶层 `notes` 数组说明。
"""


class RawHolding(BaseModel):
    name: str = ""
    code: str = ""
    qty: int = 0
    available_qty: int | None = None
    cost: float | None = None
    current_price: float | None = None
    market_value: float | None = None
    pnl: float | None = None
    pnl_pct: float | None = None


class ScreenshotExtraction(BaseModel):
    broker_app: str = ""
    total_assets: float | None = None
    total_market_value: float | None = None
    available_cash: float | None = None
    withdrawable_cash: float | None = None
    holdings: list[RawHolding] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


def _norm_name(s: str) -> str:
    txt = unicodedata.normalize("NFKC", str(s or "")).upper().strip()
    txt = re.sub(r"\s+", "", txt)
    txt = re.sub(r"^(?:\*ST|SST|S\*ST|ST|XD|XR|DR)+", "", txt)
    txt = re.sub(r"[…\.]+$", "", txt)
    return txt


def _parse_cn_number(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        f = float(val)
        return None if (math.isnan(f) or math.isinf(f)) else f
    s = unicodedata.normalize("NFKC", str(val)).strip()
    if not s or s in ("--", "-", "—", "N/A", "null", "None") or "*" in s:
        return None
    mult = 1.0
    if s.endswith("亿"):
        mult = 1e8
        s = s[:-1]
    elif s.endswith("万元") or s.endswith("万"):
        mult = 1e4
        s = s[:-2] if s.endswith("万元") else s[:-1]
    elif s.endswith("元"):
        s = s[:-1]
    s = s.replace(",", "").replace("￥", "").replace("¥", "").replace("%", "").replace("+", "").strip()
    try:
        f = float(s) * mult
        return None if (math.isnan(f) or math.isinf(f)) else f
    except ValueError:
        return None


def _clean_code(raw: Any) -> str:
    s = unicodedata.normalize("NFKC", str(raw or "")).strip().upper()
    s = re.sub(r"^(?:SH|SZ|BJ)\.?", "", s)
    s = re.sub(r"\.(?:SH|SZ|BJ)$", "", s)
    m = re.fullmatch(r"(\d{6})", s)
    return m.group(1) if m else ""


def _sina_suggest_lookup(query: str, timeout: float = 5.0) -> list[dict[str, str]]:
    q = str(query or "").strip()
    if not q:
        return []
    url = f"https://suggest3.sinajs.cn/suggest/type=11&key={quote(q)}"
    r = requests.get(url, timeout=timeout, headers={"User-Agent": "Mozilla/5.0"})
    r.encoding = "gbk"
    if '"' not in r.text:
        return []
    payload = r.text.split('"', 1)[1].rsplit('"', 1)[0]
    out: list[dict[str, str]] = []
    for item in payload.split(";"):
        if not item:
            continue
        parts = item.split(",")
        if len(parts) < 5:
            continue
        short, stype, code, _prefixed, full_name = parts[:5]
        code = _clean_code(code)
        if stype == "11" and code and ashare.board(code) != "unknown":
            out.append({"code": code, "short": short.strip(), "name": (full_name or short).strip()})
    return out


def _qq_smartbox_lookup(query: str, timeout: float = 5.0) -> list[dict[str, str]]:
    q = str(query or "").strip()
    if not q:
        return []
    url = f"https://smartbox.gtimg.cn/s3/?v=2&q={quote(q)}&t=gp"
    r = requests.get(url, timeout=timeout, headers={"User-Agent": "Mozilla/5.0"})
    if '"' not in r.text:
        return []
    payload = r.text.split('"', 1)[1].rsplit('"', 1)[0].strip()
    if not payload or payload == "N":
        return []
    out: list[dict[str, str]] = []
    for item in payload.split("^"):
        if not item:
            continue
        parts = item.split("~")
        if len(parts) < 5:
            continue
        mkt, code_raw, raw_name, _pinyin, sec_type = parts[:5]
        if mkt.strip().lower() not in ("sh", "sz"):
            continue
        if not sec_type.strip().upper().startswith("GP-A"):
            continue
        code = _clean_code(code_raw)
        if not code or ashare.board(code) not in ("main", "chinext", "star"):
            continue
        try:
            decoded = json.loads(f'"{raw_name}"')
        except Exception:  # noqa: BLE001
            decoded = raw_name
        clean_nm = str(decoded or "").strip()
        if clean_nm:
            out.append({"code": code, "short": clean_nm, "name": clean_nm})
    return out


def _online_suggest_lookup(query: str, timeout: float = 5.0) -> list[dict[str, str]]:
    try:
        hits = _sina_suggest_lookup(query, timeout=timeout)
        if hits:
            return hits
    except Exception:  # noqa: BLE001
        pass
    try:
        return _qq_smartbox_lookup(query, timeout=timeout)
    except Exception:  # noqa: BLE001
        return []


class StockResolver:
    """结合已有配置、data/universe.csv 与新浪联想，将股票简称精确解析为 6 位 A 股代码。"""

    def __init__(self, existing_cfg: dict[str, Any] | None = None, data_dir: Path = DEFAULT_DATA):
        self.existing_by_code: dict[str, str] = {}
        self.existing_by_norm: dict[str, tuple[str, str]] = {}
        self.universe_by_code: dict[str, str] = {}
        self.universe_by_norm: dict[str, tuple[str, str]] = {}

        if isinstance(existing_cfg, dict):
            for item in (existing_cfg.get("holdings") or []) + (existing_cfg.get("watchlist") or []):
                c = _clean_code(item.get("code"))
                n = str(item.get("name") or "").strip()
                if c and n:
                    self.existing_by_code[c] = n
                    self.existing_by_norm[_norm_name(n)] = (c, n)

        uni_path = Path(data_dir) / "universe.csv"
        if uni_path.exists():
            try:
                df = pd.read_csv(uni_path, usecols=["code", "name"], dtype=str)
                for c_raw, n_raw in zip(df["code"], df["name"]):
                    c = _clean_code(str(c_raw).zfill(6))
                    n = str(n_raw or "").strip()
                    if not c or not n or ashare.board(c) == "unknown":
                        continue
                    self.universe_by_code.setdefault(c, n)
                    self.universe_by_norm.setdefault(_norm_name(n), (c, n))
            except Exception:  # noqa: BLE001
                pass

    def resolve(self, query_name: str = "", query_code: str = "", allow_online: bool = True) -> dict[str, Any]:
        raw_name = str(query_name or "").strip()
        code = _clean_code(query_code)

        if code:
            if ashare.board(code) == "unknown":
                return {
                    "code": code,
                    "name": raw_name or code,
                    "board": "unknown",
                    "board_label": "非沪深A股",
                    "match_type": "code",
                    "warning": f"{code} 非沪深A股正股代码（暂不支持 ETF/逆回购/可转债）",
                }
            name = (
                self.existing_by_code.get(code)
                or self.universe_by_code.get(code)
                or raw_name
            )
            if not name and allow_online:
                try:
                    hits = _online_suggest_lookup(code)
                    for h in hits:
                        if h["code"] == code:
                            name = h["name"]
                            break
                except Exception:  # noqa: BLE001
                    pass
            return {
                "code": code,
                "name": name or code,
                "board": ashare.board(code),
                "board_label": ashare.board_label(code),
                "match_type": "code",
                "warning": "",
            }

        norm_q = _norm_name(raw_name)
        if norm_q and any(tok in norm_q for tok in ("逆回购", "ETF", "LOF", "转债", "国债")):
            return {
                "code": "NONASHARE",
                "name": raw_name,
                "board": "unknown",
                "board_label": "非沪深A股",
                "match_type": "none",
                "warning": "非沪深A股正股（暂不支持 ETF/逆回购/可转债）",
            }
        if not norm_q:
            return {
                "code": code,
                "name": raw_name,
                "board": "unknown",
                "board_label": "未知",
                "match_type": "none",
                "warning": "股票代码或名称为空",
            }

        # 1) 已有配置精准匹配
        if norm_q in self.existing_by_norm:
            c, n = self.existing_by_norm[norm_q]
            return {
                "code": c,
                "name": n,
                "board": ashare.board(c),
                "board_label": ashare.board_label(c),
                "match_type": "existing",
                "warning": "",
            }

        # 2) 本地股票池精准匹配
        if norm_q in self.universe_by_norm:
            c, n = self.universe_by_norm[norm_q]
            return {
                "code": c,
                "name": n,
                "board": ashare.board(c),
                "board_label": ashare.board_label(c),
                "match_type": "exact",
                "warning": "",
            }

        # 3) 截断前缀唯一匹配（手机小屏经常将名称截断为 2-3 字）
        if len(norm_q) >= 2:
            existing_pref = [v for k, v in self.existing_by_norm.items() if k.startswith(norm_q)]
            if len(existing_pref) == 1:
                c, n = existing_pref[0]
                return {
                    "code": c,
                    "name": n,
                    "board": ashare.board(c),
                    "board_label": ashare.board_label(c),
                    "match_type": "existing",
                    "warning": "名称疑有截断，已按已有持仓前缀匹配，请核对",
                }
            uni_pref = [v for k, v in self.universe_by_norm.items() if k.startswith(norm_q)]
            if len(uni_pref) == 1:
                c, n = uni_pref[0]
                return {
                    "code": c,
                    "name": n,
                    "board": ashare.board(c),
                    "board_label": ashare.board_label(c),
                    "match_type": "exact",
                    "warning": "名称疑有截断，已按股票池唯一前缀匹配，请核对",
                }

        # 4) 在线联想接口匹配（新浪优先 + 腾讯 Smartbox 容错兜底）
        if allow_online:
            q_candidates = list(dict.fromkeys([raw_name, norm_q]))
            trunc_q = norm_q[:4] if len(norm_q) >= 4 else ""
            if trunc_q and trunc_q not in q_candidates:
                q_candidates.append(trunc_q)
            for q_try in q_candidates:
                if not q_try:
                    continue
                hits = _online_suggest_lookup(q_try)
                if not hits:
                    continue
                for h in hits:
                    if _norm_name(h["name"]) == norm_q or _norm_name(h["short"]) == norm_q:
                        return {
                            "code": h["code"],
                            "name": h["name"],
                            "board": ashare.board(h["code"]),
                            "board_label": ashare.board_label(h["code"]),
                            "match_type": "exact",
                            "warning": "",
                        }
                best = max(
                    hits,
                    key=lambda h: SequenceMatcher(None, norm_q, _norm_name(h["name"])).ratio(),
                )
                ratio = SequenceMatcher(None, norm_q, _norm_name(best["name"])).ratio()
                is_trunc = bool(trunc_q and q_try == trunc_q and q_try not in (raw_name, norm_q))
                if is_trunc and ratio < 0.45:
                    continue
                return {
                    "code": best["code"],
                    "name": best["name"],
                    "board": ashare.board(best["code"]),
                    "board_label": ashare.board_label(best["code"]),
                    "match_type": "fuzzy",
                    "warning": f"「{raw_name}」通过模糊匹配识别为 {best['name']}({best['code']})，请务必核对",
                }

        return {
            "code": "",
            "name": raw_name,
            "board": "unknown",
            "board_label": "未知",
            "match_type": "none",
            "warning": f"未能将「{raw_name}」匹配为沪深A股代码，请手动输入6位代码",
        }


def resolve_query(
    q: str,
    existing_cfg: dict[str, Any] | None = None,
    data_dir: Path = DEFAULT_DATA,
    allow_online: bool = True,
) -> dict[str, Any]:
    s = str(q or "").strip()
    m = re.search(r"(?<![\d.])(\d{6})(?![\d.])", s)
    code = m.group(1) if m else ""
    name = (s[: m.start()] + s[m.end() :]).strip(" \t,;，；:-") if m else s
    res = StockResolver(existing_cfg=existing_cfg, data_dir=data_dir).resolve(
        query_name=name, query_code=code, allow_online=allow_online
    )
    if allow_online and res.get("code") and res.get("board") != "unknown":
        try:
            qs = jobs.tencent_quotes([res["code"]])
            lq = qs.get(res["code"])
            if lq:
                res["live_price"] = round(float(lq["price"]), 3)
                if lq.get("name") and (not res["name"] or res["name"] == res["code"]):
                    res["name"] = lq["name"]
        except Exception:  # noqa: BLE001
            pass
    return res


def _row_richness(h: RawHolding) -> tuple[int, int]:
    populated = sum(v is not None for v in (h.cost, h.current_price, h.market_value, h.pnl, h.available_qty))
    return (populated, int(h.qty or 0))


def _latest_csv_close(code: str, data_dir: Path) -> float | None:
    f = Path(data_dir) / "daily" / f"{code}.csv"
    if not f.exists():
        return None
    try:
        df = pd.read_csv(f, usecols=["close"])
        if not df.empty:
            val = float(df["close"].iloc[-1])
            return val if val > 0 else None
    except Exception:  # noqa: BLE001
        return None
    return None


def verify_and_normalize(
    extraction: ScreenshotExtraction,
    existing_cfg: dict[str, Any] | None = None,
    data_dir: Path = DEFAULT_DATA,
    live: bool = True,
    engine: str = "",
    merge_mode: str = "replace",
) -> dict[str, Any]:
    """对识别结果做沪深A股去重、成本/现价倒置检测、市值/盈亏交叉校验与资金对账。"""
    resolver = StockResolver(existing_cfg=existing_cfg, data_dir=data_dir)
    existing_sectors: dict[str, str] = {}
    if isinstance(existing_cfg, dict):
        for item in (existing_cfg.get("holdings") or []) + (existing_cfg.get("watchlist") or []):
            c = _clean_code(item.get("code"))
            if c and item.get("sector"):
                existing_sectors[c] = str(item["sector"])

    skipped: list[dict[str, str]] = []
    dedup: dict[str, tuple[RawHolding, dict[str, Any]]] = {}
    unresolved_idx = 0

    for raw in extraction.holdings:
        res = resolver.resolve(query_name=raw.name, query_code=raw.code, allow_online=live)
        qty_chk = int(raw.qty or 0)
        avail_chk = int(raw.available_qty) if raw.available_qty is not None else None
        effective_qty = max(qty_chk, avail_chk or 0)

        if effective_qty <= 0:
            skipped.append({"name": res.get("name") or raw.name, "code": res.get("code", ""), "reason": "持仓股数为 0（已清仓），已自动跳过"})
            continue

        code = res.get("code", "")
        if code and res.get("board") == "unknown":
            skipped.append({"name": res.get("name") or raw.name, "code": code, "reason": "非沪深A股代码，已自动跳过"})
            continue

        key = code or f"UNRESOLVED_{unresolved_idx}_{_norm_name(raw.name)}"
        if not code:
            unresolved_idx += 1
        prev = dedup.get(key)
        if prev is None or _row_richness(raw) > _row_richness(prev[0]):
            dedup[key] = (raw, res)

    valid_codes = sorted({k for k in dedup if len(k) == 6 and k.isdigit()})
    live_quotes: dict[str, Any] = {}
    quote_ok = False
    if live and valid_codes:
        try:
            live_quotes = jobs.tencent_quotes(valid_codes)
            quote_ok = bool(live_quotes)
        except Exception:  # noqa: BLE001
            live_quotes = {}
            quote_ok = False

    out_holdings: list[dict[str, Any]] = []
    recognized_codes: set[str] = set()
    sum_recognized_mv = 0.0

    for key, (raw, res) in dedup.items():
        code = res.get("code", "")
        if code:
            recognized_codes.add(code)
        name = res.get("name") or raw.name.strip() or code
        board = res.get("board") or "unknown"
        board_label = res.get("board_label") or "未知"
        warnings: list[str] = []
        if res.get("warning"):
            warnings.append(res["warning"])

        qty = int(raw.qty or 0)
        avail = int(raw.available_qty) if raw.available_qty is not None else None
        if avail is not None and avail > qty:
            qty = avail
            warnings.append("持仓/可用股数疑倒置，已取较大值，请核对")

        cost = _parse_cn_number(raw.cost)
        cur_px = _parse_cn_number(raw.current_price)
        mv = _parse_cn_number(raw.market_value)
        pnl = _parse_cn_number(raw.pnl)

        lq = live_quotes.get(code) if code else None
        live_price = round(float(lq["price"]), 3) if (lq and lq.get("price", 0) > 0) else None
        if lq and lq.get("name") and res.get("match_type") in ("code", "fuzzy"):
            name = lq["name"]
        ref_price = live_price or (_latest_csv_close(code, data_dir) if code else None)

        # 成本 vs 现价 列序倒置检测与自动修正
        if ref_price and ref_price > 0 and cost is not None and cur_px is not None:
            cost_near_live = abs(cost - ref_price) / ref_price <= 0.12
            price_far_live = abs(cur_px - ref_price) / ref_price > 0.15
            mv_supports = (
                mv is not None
                and qty > 0
                and abs(qty * cost - mv) < abs(qty * cur_px - mv) * 0.5
            )
            pnl_supports = (
                pnl is not None
                and qty > 0
                and abs(qty * (cost - cur_px) - pnl) < abs(qty * (cur_px - cost) - pnl) * 0.5
            )
            if cost_near_live and price_far_live and (mv_supports or pnl_supports):
                cost, cur_px = cur_px, cost
                warnings.append("已按实盘行情自动修正「成本/现价」顺序，请复核")

        if cost is None and pnl is not None and qty > 0:
            p_for_cost = cur_px or ref_price
            if p_for_cost and p_for_cost > 0:
                cost = round(p_for_cost - pnl / qty, 3)
                warnings.append("截图缺少成本列，已按现价与盈亏反推，请核对")

        if cost is None and (cur_px or ref_price):
            cost = round(float(cur_px or ref_price), 3)
            warnings.append("未识别到成本价，暂以参考价填充，请手动修正")

        px_check = cur_px or ref_price
        if mv is not None and px_check and px_check > 0 and qty > 0:
            est_mv = qty * px_check
            if abs(est_mv - mv) / max(mv, 1.0) > 0.035:
                warnings.append(f"截图市值({mv:,.2f})与 股数×价格({est_mv:,.2f}) 偏差超 3.5%，请核对")

        if pnl is not None and cost is not None and cur_px is not None and qty > 0:
            est_pnl = (cur_px - cost) * qty
            cur_mv = abs(mv if mv is not None else (cur_px * qty))
            cost_val = abs(cost * qty)
            base_scale = max(cost_val, cur_mv, abs(pnl), 1.0)
            diff = abs(est_pnl - pnl)
            sign_flip = (est_pnl * pnl < 0) and (diff > max(cur_mv * 0.02, 200.0))
            large_gap = diff > max(base_scale * 0.08, 200.0)
            if sign_flip or large_gap:
                warnings.append(
                    f"盈亏({pnl:,.2f})与 (现价-成本)×股数({est_pnl:,.2f}) 差距较大（超 8% 或正负号相反），可能因分红/摊薄成本口径差异或识别串列，请核对成本与股数"
                )

        if board == "star" and qty < 200:
            warnings.append("科创板不足200股碎仓（卖出须一次性报单）")
        elif board in ("main", "chinext") and qty % 100 != 0:
            warnings.append("非100股整手（可能含历史送转零股，请确认股数）")

        est_row_mv = mv if mv is not None else round((ref_price or cur_px or cost or 0.0) * qty, 2)
        sum_recognized_mv += est_row_mv

        out_holdings.append({
            "code": code,
            "name": name,
            "board": board,
            "board_label": board_label,
            "sector": existing_sectors.get(code, "待分类"),
            "qty": qty,
            "cost": round(float(cost), 3) if cost is not None else 0.0,
            "current_price": round(float(cur_px), 3) if cur_px is not None else None,
            "live_price": live_price or (round(float(ref_price), 3) if ref_price else None),
            "market_value": round(float(est_row_mv), 2),
            "pnl": round(float(pnl), 2) if pnl is not None else None,
            "status": "warn" if warnings else "ok",
            "warnings": warnings,
            "source": "recognized",
        })

    # 增量合并模式：保留未被本批截图覆盖的旧持仓
    if merge_mode == "merge" and isinstance(existing_cfg, dict):
        for old in existing_cfg.get("holdings") or []:
            c = _clean_code(old.get("code"))
            if not c or c in recognized_codes:
                continue
            q_old = int(old.get("qty") or 0)
            if q_old <= 0:
                continue
            c_old = float(old.get("cost") or 0.0)
            ref_old = _latest_csv_close(c, data_dir)
            out_holdings.append({
                "code": c,
                "name": str(old.get("name") or c),
                "board": ashare.board(c),
                "board_label": ashare.board_label(c),
                "sector": str(old.get("sector") or "待分类"),
                "qty": q_old,
                "cost": round(c_old, 3),
                "current_price": None,
                "live_price": round(ref_old, 3) if ref_old else None,
                "market_value": round((ref_old or c_old) * q_old, 2),
                "pnl": None,
                "status": "ok",
                "warnings": ["保留原有持仓（本次截图未覆盖该标的）"],
                "source": "existing",
            })

    top_warnings: list[str] = []
    ext_assets = _parse_cn_number(extraction.total_assets)
    ext_mv = _parse_cn_number(extraction.total_market_value)
    ext_cash = _parse_cn_number(extraction.available_cash)

    if ext_cash is not None and ext_cash >= 0:
        resolved_cash = round(float(ext_cash), 2)
        cash_source = "screenshot"
    elif ext_assets is not None and ext_mv is not None and ext_assets >= ext_mv:
        resolved_cash = round(float(ext_assets - ext_mv), 2)
        cash_source = "inferred_from_assets"
        top_warnings.append("未直接识别到可用资金栏，已按 总资产 - 总市值 推算现金，请核对")
    elif isinstance(existing_cfg, dict) and existing_cfg.get("cash") is not None:
        resolved_cash = round(float(existing_cfg["cash"]), 2)
        cash_source = "existing"
        top_warnings.append("输入未包含可用资金，暂沿用原配置可用现金，请核对是否需要修改")
    else:
        resolved_cash = 0.0
        cash_source = "missing"
        top_warnings.append("未包含可用资金字段，请在下方确认表单手动填入可用现金（如 50000）")

    if ext_mv and ext_mv > 0 and merge_mode == "replace" and sum_recognized_mv > 0:
        diff_pct = abs(sum_recognized_mv - ext_mv) / ext_mv
        if diff_pct > 0.05:
            top_warnings.append(
                f"已识别持仓市值合计(¥{sum_recognized_mv:,.0f})与总市值(¥{ext_mv:,.0f})相差 {diff_pct:.1%}，可能存在翻页遗漏行，建议补传其余持仓截图或勾选缺失行"
            )

    out_watchlist: list[dict[str, Any]] = []
    if isinstance(existing_cfg, dict):
        held_now = {h["code"] for h in out_holdings if h.get("code")}
        for w in existing_cfg.get("watchlist") or []:
            wc = _clean_code(w.get("code"))
            if wc and wc not in held_now:
                out_watchlist.append({
                    "code": wc,
                    "name": str(w.get("name") or wc),
                    "sector": str(w.get("sector") or "自选"),
                })

    return {
        "ok": True,
        "engine": engine,
        "broker_app": extraction.broker_app or "",
        "mode": merge_mode,
        "live_quotes_used": quote_ok,
        "cash": resolved_cash,
        "cash_source": cash_source,
        "total_assets": ext_assets,
        "total_market_value": ext_mv,
        "holdings": out_holdings,
        "watchlist": out_watchlist,
        "skipped": skipped,
        "warnings": top_warnings,
        "notes": list(extraction.notes or []),
    }


def _resolve_gemini_key(api_key: str = "") -> str:
    return (
        (api_key or "").strip()
        or os.environ.get("GEMINI_API_KEY", "").strip()
        or os.environ.get("GOOGLE_API_KEY", "").strip()
    )


def _sanitized_gemini_error(exc: Exception, key: str) -> str:
    msg = repr(exc)
    if key:
        msg = msg.replace(key, "***")
    low = msg.lower()
    if "api_key_invalid" in low or "invalid api key" in low or "401" in low or "403" in low or "permission_denied" in low:
        return "Gemini API Key 无效或无权访问视觉模型，请核对 Key 是否正确（也可切到「粘贴文本」免 Key 导入）。"
    if "429" in low or "quota" in low or "resource_exhausted" in low:
        return "Gemini API 配额或频率暂时受限，请稍等几秒重试，或临时使用「粘贴文本」免 Key 导入。"
    if "503" in low or "unavailable" in low or "high demand" in low or "overloaded" in low:
        return "Gemini 服务端暂时高负载拥堵（503），已尝试自动切换备用模型仍拥堵，请 5～10 秒后重试（或临时用「粘贴文本」免 Key 导入）。"
    return f"Gemini 视觉识别请求失败：{msg[:220]}"


def _make_genai_client(genai_mod: Any, types_mod: Any, api_key: str, api_version: str | None = None) -> Any:
    if not api_version:
        return genai_mod.Client(api_key=api_key)
    try:
        return genai_mod.Client(
            api_key=api_key,
            http_options=types_mod.HttpOptions(api_version=api_version),
        )
    except TypeError:
        return genai_mod.Client(api_key=api_key)


def _is_model_unavailable_error(exc: Exception) -> bool:
    low = repr(exc).lower()
    return (
        "404" in low
        or "not_found" in low
        or "not found for api version" in low
        or "not supported for generatecontent" in low
        or "no longer available" in low
        or "limit: 0" in low
        or ("free_tier" in low and "429" in low)
        or "503" in low
        or "unavailable" in low
        or "high demand" in low
        or "overloaded" in low
        or "deadline_exceeded" in low
    )


def _is_schema_or_version_error(exc: Exception) -> bool:
    low = repr(exc).lower()
    return "400" in low and ("response_schema" in low or "unknown name" in low or "invalid_argument" in low)


def _discover_vision_models(client: Any) -> list[str]:
    models_api = getattr(client, "models", None)
    if models_api is None or not hasattr(models_api, "list"):
        return []
    candidates: list[str] = []
    try:
        for idx, m in enumerate(models_api.list()):
            actions = getattr(m, "supported_actions", None) or getattr(m, "supported_generation_methods", None)
            if actions and not any("generatecontent" in str(a).lower() for a in actions):
                continue
            raw_name = str(getattr(m, "name", "") or "").removeprefix("models/").strip()
            low = raw_name.lower()
            if not low or not low.startswith("gemini"):
                continue
            if any(tok in low for tok in _EXCLUDED_DISCOVERY_TOKENS):
                continue
            candidates.append(raw_name)
            if idx >= 80:
                break
    except Exception:  # noqa: BLE001
        return []

    def _rank(name: str) -> tuple[int, int, str]:
        low = name.lower()
        for p_idx, pref in enumerate(_PREFERRED_DISCOVERY_PREFIXES):
            if low == pref or low.startswith(pref + "-"):
                return (0, p_idx, name)
        if "flash" in low and "latest" not in low:
            return (1, 0, name)
        if "pro" in low and "latest" not in low:
            return (2, 0, name)
        return (3, 0, name)

    return sorted(dict.fromkeys(candidates), key=_rank)


def parse_screenshots_gemini(
    images: list[tuple[bytes, str, str]],
    api_key: str = "",
    model: str = "",
    existing_cfg: dict[str, Any] | None = None,
    data_dir: Path = DEFAULT_DATA,
    live: bool = True,
    merge_mode: str = "replace",
) -> dict[str, Any]:
    """调用 Gemini 多模态结构化接口识别 1~5 张券商/同花顺持仓截图，再交由本地确定性校验。"""
    if not images:
        raise ValueError("请至少上传 1 张持仓截图。")
    if len(images) > MAX_SCREENSHOT_IMAGES:
        raise ValueError(f"单次最多上传 {MAX_SCREENSHOT_IMAGES} 张截图，请分批或删除多余截图。")

    cleaned_imgs: list[tuple[bytes, str, str]] = []
    for raw_bytes, mime_type, fname in images:
        mime = (mime_type or "").split(";", 1)[0].strip().lower()
        if mime == "image/jpg":
            mime = "image/jpeg"
        if mime not in ALLOWED_IMAGE_MIMES:
            raise ValueError(f"不支持的图片格式 {mime or fname}，请上传 PNG、JPG 或 WEBP 截图。")
        if not raw_bytes or len(raw_bytes) > MAX_IMAGE_BYTES:
            raise ValueError(f"图片 {fname} 体积为空或超过 10 MB。")
        cleaned_imgs.append((raw_bytes, mime, fname))

    key = _resolve_gemini_key(api_key)
    if not key:
        raise ValueError(
            "未检测到 Gemini API Key。请在页面填入 Google AI Studio Key（支持浏览器记住，绝不入库），或切换「粘贴文本/表格」免 Key 导入。"
        )

    from google import genai
    from google.genai import types

    explicit_model = (
        (model or "").strip()
        or os.environ.get("GEMINI_VISION_MODEL", "").strip()
        or os.environ.get("GEMINI_MODEL", "").strip()
    )
    target_model = explicit_model or DEFAULT_VISION_MODEL
    parts = [VISION_PROMPT, *(types.Part.from_bytes(data=b, mime_type=m) for b, m, _ in cleaned_imgs)]
    cfg = types.GenerateContentConfig(
        response_mime_type="application/json",
        response_schema=ScreenshotExtraction,
    )

    resp = None
    used_engine_model = target_model
    tried: list[str] = []
    last_exc: Exception | None = None

    def _try_candidates(cli: Any, candidates: list[str], tag: str = "") -> tuple[Any | None, str | None, bool]:
        nonlocal last_exc
        saw_schema_err = False
        for m_try in candidates:
            label = f"{m_try}{tag}"
            if label in tried:
                continue
            tried.append(label)
            try:
                out = cli.models.generate_content(model=m_try, contents=parts, config=cfg)
                return out, label, False
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                if _is_model_unavailable_error(exc):
                    continue
                if _is_schema_or_version_error(exc):
                    saw_schema_err = True
                    continue
                raise ValueError(_sanitized_gemini_error(exc, key)) from exc
        return None, None, saw_schema_err

    # Phase 1: default API (v1 in google-genai 3.x) with active 2026 model list
    client = _make_genai_client(genai, types, key)
    phase1 = list(dict.fromkeys([target_model, *FALLBACK_VISION_MODELS]))
    if not explicit_model:
        phase1 = [m for m in phase1 if not m.endswith("-latest")]
    resp, hit_label, schema_err = _try_candidates(client, phase1)

    # Phase 2: dynamic models.list() discovery on default API version
    if resp is None and not schema_err:
        discovered_v1 = [m for m in _discover_vision_models(client) if m not in tried][:3]
        if discovered_v1:
            resp, hit_label, schema_err = _try_candidates(client, discovered_v1)

    # Phase 3: automatic v1beta fallback + dynamic discovery on v1beta
    if resp is None:
        beta_client = _make_genai_client(genai, types, key, api_version="v1beta")
        beta_discovered = _discover_vision_models(beta_client)
        beta_candidates = list(dict.fromkeys([target_model, *beta_discovered, *V1BETA_EXTRA_MODELS]))[:6]
        resp, hit_label, _ = _try_candidates(beta_client, beta_candidates, tag="@v1beta")

    if resp is None:
        msg = _sanitized_gemini_error(last_exc or RuntimeError("404 NOT_FOUND"), key)
        if tried:
            msg = f"{msg}（已尝试：{', '.join(tried[:8])}）"
        raise ValueError(msg)

    assert hit_label is not None
    used_engine_model = hit_label

    if getattr(resp, "parsed", None) is not None and isinstance(resp.parsed, ScreenshotExtraction):
        ext = resp.parsed
    else:
        raw_text = (getattr(resp, "text", None) or "").strip()
        if not raw_text:
            raise ValueError("Gemini 未返回结构化识别内容，请确认截图清晰可读或尝试更换截图。")
        try:
            ext = ScreenshotExtraction.model_validate_json(raw_text)
        except Exception as e:  # noqa: BLE001
            raise ValueError(f"视觉结果 JSON 校验失败：{e}") from e

    return verify_and_normalize(
        ext,
        existing_cfg=existing_cfg,
        data_dir=data_dir,
        live=live,
        engine=f"gemini:{used_engine_model}",
        merge_mode=merge_mode,
    )


def _split_row(line: str, sep: str | None) -> list[str]:
    if sep == "\t":
        return [c.strip() for c in line.split("\t")]
    if sep == ",":
        return [c.strip() for c in line.split(",")]
    return [c.strip() for c in re.split(r"\s{2,}", line.strip()) if c.strip()]


def _parse_tabular_text(lines: list[str]) -> ScreenshotExtraction | None:
    col_hints = ("代码", "证券代码", "名称", "证券名称", "股票名称", "持仓", "股票余额", "证券数量", "可用", "成本", "现价", "最新", "市值", "盈亏")
    header_idx = None
    sep = None
    cols: list[str] = []
    for i, ln in enumerate(lines[:5]):
        for candidate_sep in ("\t", ",", "spaces"):
            parts = _split_row(ln, candidate_sep if candidate_sep != "spaces" else None)
            hits = sum(1 for p in parts if any(h in p for h in col_hints))
            if hits >= 2 and len(parts) >= 3:
                header_idx = i
                sep = candidate_sep
                cols = parts
                break
        if header_idx is not None:
            break
    if header_idx is None:
        return None

    col_map: dict[str, int] = {}
    for idx, h in enumerate(cols):
        if "代码" in h and "code" not in col_map:
            col_map["code"] = idx
        elif any(k in h for k in ("名称", "简称", "股票")) and "name" not in col_map:
            col_map["name"] = idx
        elif any(k in h for k in ("股票余额", "持仓数量", "证券数量", "持股数", "持仓", "当前拥股")) and "qty" not in col_map:
            col_map["qty"] = idx
        elif "可用" in h and "avail" not in col_map:
            col_map["avail"] = idx
        elif "成本" in h and "cost" not in col_map:
            col_map["cost"] = idx
        elif any(k in h for k in ("现价", "最新", "市价")) and "price" not in col_map:
            col_map["price"] = idx
        elif "市值" in h and "mv" not in col_map:
            col_map["mv"] = idx
        elif any(k in h for k in ("盈亏比", "比例", "幅度")) and "pnl_pct" not in col_map:
            col_map["pnl_pct"] = idx
        elif "盈亏" in h and "pnl" not in col_map:
            col_map["pnl"] = idx

    if "qty" not in col_map or ("code" not in col_map and "name" not in col_map):
        return None

    avail_cash: float | None = None
    total_assets: float | None = None
    total_mv: float | None = None
    holdings: list[RawHolding] = []

    for ln in lines:
        if any(k in ln for k in ("可用资金", "可用现金", "可用金额", "现金余额", "总资产", "总市值")):
            m_c = re.search(r"(?:可用资金|可用现金|可用金额|现金余额)\s*[:：=]?\s*([0-9,\.]+\s*[万亿]?元?)", ln)
            if m_c:
                avail_cash = _parse_cn_number(m_c.group(1))
            m_a = re.search(r"总资产\s*[:：=]?\s*([0-9,\.]+\s*[万亿]?元?)", ln)
            if m_a:
                total_assets = _parse_cn_number(m_a.group(1))
            m_m = re.search(r"总市值\s*[:：=]?\s*([0-9,\.]+\s*[万亿]?元?)", ln)
            if m_m:
                total_mv = _parse_cn_number(m_m.group(1))

    for ln in lines[header_idx + 1 :]:
        if any(k in ln for k in ("可用资金", "可用现金", "总资产", "合计")):
            continue
        cells = _split_row(ln, sep if sep != "spaces" else None)
        if len(cells) < 2:
            continue
        def _cell(k: str) -> str:
            idx = col_map.get(k)
            return cells[idx] if (idx is not None and idx < len(cells)) else ""

        q_num = _parse_cn_number(_cell("qty"))
        av_num = _parse_cn_number(_cell("avail"))
        holdings.append(RawHolding(
            code=_clean_code(_cell("code")),
            name=_cell("name"),
            qty=int(round(q_num)) if q_num is not None else 0,
            available_qty=int(round(av_num)) if av_num is not None else None,
            cost=_parse_cn_number(_cell("cost")),
            current_price=_parse_cn_number(_cell("price")),
            market_value=_parse_cn_number(_cell("mv")),
            pnl=_parse_cn_number(_cell("pnl")),
            pnl_pct=_parse_cn_number(_cell("pnl_pct")),
        ))

    if not holdings:
        return None
    return ScreenshotExtraction(
        broker_app="表格导出",
        total_assets=total_assets,
        total_market_value=total_mv,
        available_cash=avail_cash,
        holdings=holdings,
    )


def parse_holdings_text(
    text: str,
    existing_cfg: dict[str, Any] | None = None,
    data_dir: Path = DEFAULT_DATA,
    live: bool = True,
    merge_mode: str = "replace",
) -> dict[str, Any]:
    """免 API Key 解析用户粘贴的同花顺/券商表格，或中文自然行（例：平安银行 11.5 5000股；现金 10万）。"""
    raw_txt = unicodedata.normalize("NFKC", str(text or "")).strip()
    if not raw_txt:
        raise ValueError("请输入或粘贴持仓文本或导出的表格内容。")

    raw_lines = [ln.strip() for ln in raw_txt.splitlines() if ln.strip()]
    ext = _parse_tabular_text(raw_lines)

    if ext is None:
        segments = [seg.strip() for seg in re.split(r"[\n;；]+", raw_txt) if seg.strip()]
        avail_cash: float | None = None
        total_assets: float | None = None
        holdings: list[RawHolding] = []

        for seg in segments:
            m_cash = re.search(r"(?:可用资金|可用现金|现金|余额)\s*[:：=]?\s*([0-9,\.]+\s*[万亿]?元?)", seg)
            if m_cash:
                cval = _parse_cn_number(m_cash.group(1))
                if cval is not None:
                    avail_cash = cval
                # 若整段主要在说资金（没有其它股票字眼），直接下一段
                rest = (seg[: m_cash.start()] + seg[m_cash.end() :]).strip(" ，,。.")
                if not rest or not re.search(r"股|\d{6}|[\u4e00-\u9fff]{2,}", rest):
                    continue
                seg = rest

            m_assets = re.search(r"总资产\s*[:：=]?\s*([0-9,\.]+\s*[万亿]?元?)", seg)
            if m_assets:
                total_assets = _parse_cn_number(m_assets.group(1))
                continue

            code_m = re.search(r"(?<![\d.])(\d{6})(?![\d.])", seg)
            code = code_m.group(1) if code_m else ""
            work = (seg[: code_m.start()] + " " + seg[code_m.end() :]) if code_m else seg

            qty: int | None = None
            cost: float | None = None

            m_qty = re.search(r"([0-9,]+)\s*股", work)
            if m_qty:
                q_v = _parse_cn_number(m_qty.group(1))
                if q_v is not None:
                    qty = int(round(q_v))
                work = work[: m_qty.start()] + " " + work[m_qty.end() :]

            m_cost = re.search(r"(?:成本价?|均价|买价)\s*[:：=@]?\s*([0-9,\.]+)", work)
            if m_cost:
                cost = _parse_cn_number(m_cost.group(1))
                work = work[: m_cost.start()] + " " + work[m_cost.end() :]

            # 抽取剩余数值 token
            rem_nums: list[float] = []
            def _collect_num(m: re.Match[str]) -> str:
                v = _parse_cn_number(m.group(0))
                if v is not None:
                    rem_nums.append(v)
                return " "

            name_part = re.sub(r"[0-9][0-9,\.]*", _collect_num, work)
            name_part = re.sub(r"(?:成本价?|均价|现价|持仓|持股|股票|元|块|@|[:：,，])", " ", name_part)
            name_part = re.sub(r"\s+", "", name_part).strip()

            if qty is None and cost is None and len(rem_nums) >= 2:
                a, b = rem_nums[0], rem_nums[1]
                a_int_lot = abs(a - round(a)) < 1e-6 and a >= 100 and (int(round(a)) % 100 == 0 or not (abs(b - round(b)) < 1e-6 and b >= 100))
                b_int_lot = abs(b - round(b)) < 1e-6 and b >= 100 and (int(round(b)) % 100 == 0 or not (abs(a - round(a)) < 1e-6 and a >= 100))
                if b_int_lot and not a_int_lot:
                    cost, qty = a, int(round(b))
                elif a_int_lot and not b_int_lot:
                    qty, cost = int(round(a)), b
                elif b >= 100 and abs(b - round(b)) < 1e-6 and a < b:
                    cost, qty = a, int(round(b))
                elif a >= 100 and abs(a - round(a)) < 1e-6 and b < a:
                    qty, cost = int(round(a)), b
                else:
                    cost, qty = a, int(round(b))
            elif qty is None and rem_nums:
                if abs(rem_nums[0] - round(rem_nums[0])) < 1e-6 and rem_nums[0] >= 100:
                    qty = int(round(rem_nums[0]))
            elif cost is None and rem_nums:
                cost = rem_nums[0]

            if (code or name_part) and (qty is not None and qty > 0):
                holdings.append(RawHolding(code=code, name=name_part, qty=qty, cost=cost))

        if not holdings and avail_cash is None:
            raise ValueError("未能从文本中识别出有效的持仓或资金。示例格式：「平安银行 11.50 5000股；可用资金 10万」")

        ext = ScreenshotExtraction(
            broker_app="文本粘贴",
            total_assets=total_assets,
            available_cash=avail_cash,
            holdings=holdings,
        )

    return verify_and_normalize(
        ext,
        existing_cfg=existing_cfg,
        data_dir=data_dir,
        live=live,
        engine="text_parser",
        merge_mode=merge_mode,
    )


def _guess_mime(path: Path) -> str:
    ext = path.suffix.lower()
    return {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}.get(ext, "image/png")


def main():
    ap = argparse.ArgumentParser(description="券商/同花顺持仓截图与文本识别校验工具")
    ap.add_argument("--image", nargs="+", help="1~5 张同花顺或券商持仓截图路径")
    ap.add_argument("--text", default="", help="直接输入持仓文本或表格（免 Key）")
    ap.add_argument("--mode", default="replace", choices=["replace", "merge"])
    ap.add_argument("--offline", action="store_true", help="离线模式，不访问腾讯实盘行情与新浪代码联想")
    ap.add_argument("--data-dir", default=str(DEFAULT_DATA))
    a = ap.parse_args()

    data_dir = Path(a.data_dir)
    if a.image:
        imgs = []
        for p_str in a.image:
            p = Path(p_str)
            imgs.append((p.read_bytes(), _guess_mime(p), p.name))
        res = parse_screenshots_gemini(imgs, data_dir=data_dir, live=not a.offline, merge_mode=a.mode)
    elif a.text:
        res = parse_holdings_text(a.text, data_dir=data_dir, live=not a.offline, merge_mode=a.mode)
    else:
        raise SystemExit("请指定 --image <图片...> 或 --text \"...\"")

    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
