"""desk/personal.py — 精简自选 + 个人持仓风控盯盘引擎（纯代码计算，零 AI 调用）。

只读取本地 `.gitignore` 忽略的个人配置文件（默认 paper/state/my_desk.json），
计算实时浮亏、15% 最大再回撤硬地板、2xATR 止损风险、同板块高相关冗余对，
以及新开仓/加仓的纯代码风控试算。所有报告只写本地 reports/my_*，不进公开仓库。
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta
import html
import json
import math
import os
from pathlib import Path
import sys
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backtests import ashare  # noqa: E402
from desk import jobs  # noqa: E402

TZ = ZoneInfo("Asia/Shanghai")
DEFAULT_DATA = Path(os.environ.get("DESK_DATA", ROOT / "data"))
DEFAULT_STATE = Path(os.environ.get("DESK_STATE", ROOT / "paper" / "state"))
DEFAULT_REPORTS = Path(os.environ.get("DESK_REPORTS", ROOT / "reports"))
DEFAULT_CONFIG = DEFAULT_STATE / "my_desk.json"


@dataclass(frozen=True)
class PersonalLimits:
    max_further_drawdown: float = 0.15
    risk_per_trade: float = 0.015
    max_single_name: float = 0.30
    target_max_positions: int = 3
    block_buy_at_max_positions: bool = False
    max_per_sector: int = 1
    max_chase_atr: float = 3.0
    partial_tp_r: float = 2.0
    min_reward: float = 1.5
    fee_buffer: float = 0.002
    allow_chinext: bool = True
    allow_star: bool = True
    allow_bse: bool = False
    allow_st: bool = False


def parse_limits(raw: dict[str, Any] | None) -> PersonalLimits:
    if not isinstance(raw, dict):
        return PersonalLimits()
    d = PersonalLimits()
    return PersonalLimits(
        max_further_drawdown=float(raw.get("max_further_drawdown", d.max_further_drawdown)),
        risk_per_trade=float(raw.get("risk_per_trade", d.risk_per_trade)),
        max_single_name=float(raw.get("max_single_name", d.max_single_name)),
        target_max_positions=int(raw.get("target_max_positions", d.target_max_positions)),
        block_buy_at_max_positions=bool(raw.get("block_buy_at_max_positions", d.block_buy_at_max_positions)),
        max_per_sector=max(1, int(raw.get("max_per_sector", d.max_per_sector))),
        max_chase_atr=max(0.5, float(raw.get("max_chase_atr", d.max_chase_atr))),
        partial_tp_r=max(1.0, float(raw.get("partial_tp_r", d.partial_tp_r))),
        min_reward=float(raw.get("min_reward", d.min_reward)),
        fee_buffer=float(raw.get("fee_buffer", d.fee_buffer)),
        allow_chinext=bool(raw.get("allow_chinext", d.allow_chinext)),
        allow_star=bool(raw.get("allow_star", d.allow_star)),
        allow_bse=bool(raw.get("allow_bse", d.allow_bse)),
        allow_st=bool(raw.get("allow_st", d.allow_st)),
    )


def size_personal_buy(
    code: str,
    entry: float,
    stop: float,
    target: float,
    equity: float,
    cash: float,
    equity_floor: float,
    open_positions: int,
    limits: PersonalLimits,
    name: str = "",
    prev_close: float | None = None,
    risk_scale: float = 1.0,
) -> tuple[int, str]:
    """纯代码计算个人账户新开仓股数。返回 (股数, 审批原因)。"""
    code = str(code).strip().zfill(6)
    if not (len(code) == 6 and code.isdigit()):
        return 0, "REJECT: bad code"
    if equity <= 0:
        return 0, "REJECT: non-positive equity"
    if equity <= equity_floor:
        return 0, f"REJECT: {limits.max_further_drawdown:.0%} drawdown floor breached"
    if limits.block_buy_at_max_positions and open_positions >= limits.target_max_positions:
        return 0, "REJECT: open positions >= target cap (consolidate first)"

    b = ashare.board(code)
    if b == "unknown":
        return 0, "REJECT: unknown board"
    if b == "chinext" and not limits.allow_chinext:
        return 0, "REJECT: ChiNext (300/301/302) not enabled"
    if b == "star" and not limits.allow_star:
        return 0, "REJECT: STAR market (688/689) not enabled"
    if b == "bse" and not limits.allow_bse:
        return 0, "REJECT: Beijing Stock Exchange not enabled"
    if "ST" in name.upper() and not limits.allow_st:
        return 0, "REJECT: ST stock"

    if not (0 < stop < entry < target):
        return 0, "REJECT: stop or target on the wrong side (long only)"

    if prev_close is not None and prev_close > 0:
        today = datetime.now(TZ).strftime("%Y-%m-%d")
        lim = ashare.limit_pct(code, today, is_st=("ST" in name.upper()))
        up_lim = math.floor(prev_close * (1 + lim) * 100 + 0.5) / 100
        dn_lim = math.floor(prev_close * (1 - lim) * 100 + 0.5) / 100
        if entry >= up_lim - 1e-9:
            return 0, "REJECT: entry at/above limit-up, unfillable"
        if entry < dn_lim - 1e-9:
            return 0, "REJECT: entry below limit-down band"

    risk = entry - stop
    if (target - entry) / risk < limits.min_reward - 1e-9:
        return 0, "REJECT: reward too small for the risk"

    eff_risk = limits.risk_per_trade * max(0.1, min(1.0, float(risk_scale)))
    cash_room = max(0.0, cash * (1.0 - limits.fee_buffer))
    qty_raw = min(
        eff_risk * equity / risk,
        limits.max_single_name * equity / entry,
        cash_room / entry,
    )
    qty = ashare.lot_round(code, qty_raw)
    if qty <= 0:
        return 0, "REJECT: size below one board lot"
    return qty, "APPROVED"


def _compute_rsi14(series: pd.Series) -> float:
    """Wilder RSI(14)，样本不足或异常时安全回退 50.0。"""
    if len(series) < 15:
        return 50.0
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()
    g = float(avg_gain.iloc[-1])
    ls = float(avg_loss.iloc[-1])
    if math.isnan(g) or math.isnan(ls):
        return 50.0
    if ls <= 1e-12:
        return 100.0 if g > 0 else 50.0
    rs = g / ls
    return round(100.0 - 100.0 / (1.0 + rs), 2)


def _load_stock_series(code: str, data_dir: Path, live_quote: dict[str, Any] | None = None) -> dict[str, Any]:
    f = data_dir / "daily" / f"{code}.csv"
    if not f.exists():
        raise FileNotFoundError(f"missing daily CSV for {code}: {f}")
    df = pd.read_csv(f, dtype={"date": str}).set_index("date")
    if df.empty:
        raise ValueError(f"empty daily CSV for {code}")

    today_str = datetime.now(TZ).strftime("%Y-%m-%d")
    csv_last_date = str(df.index[-1])
    csv_close = float(df["close"].iloc[-1])
    has_live = bool(live_quote and live_quote.get("price", 0) > 0)
    last = float(live_quote["price"]) if has_live else csv_close
    preclose = float(live_quote["preclose"]) if (live_quote and live_quote.get("preclose", 0) > 0) else (
        float(df["close"].iloc[-2]) if len(df) >= 2 else csv_close
    )

    hi = df["high"].astype(float)
    lo = df["low"].astype(float)
    cl = df["close"].astype(float)
    hfq = df["hfq_factor"].astype(float)
    last_hfq = float(hfq.iloc[-1]) if len(hfq) else 1.0
    if not (last_hfq > 0) or math.isnan(last_hfq):
        last_hfq = 1.0

    tr = pd.concat([hi - lo, (hi - cl.shift()).abs(), (lo - cl.shift()).abs()], axis=1).max(axis=1)
    atr20 = float(tr.tail(20).mean()) if len(tr) else max(0.01, last * 0.03)
    if not (atr20 > 0) or math.isnan(atr20):
        atr20 = max(0.01, last * 0.03)

    adj = cl * hfq
    adj_for_rsi = pd.concat([adj, pd.Series([last * last_hfq])], ignore_index=True) if (has_live and csv_last_date < today_str) else adj
    rsi14 = _compute_rsi14(adj_for_rsi)

    rets = adj.pct_change().dropna()
    vol60 = float(rets.tail(60).std() * math.sqrt(244)) if len(rets) >= 5 else 0.0
    ma10 = float(cl.tail(10).mean())
    ma20 = float(cl.tail(20).mean())
    ma60 = float(cl.tail(60).mean())
    low20 = float(lo.tail(20).min())
    low60 = float(lo.tail(60).min())
    if has_live and csv_last_date < today_str:
        low20_prior = float(lo.tail(20).min())
        low60_prior = float(lo.tail(60).min())
    else:
        low20_prior = float(lo.iloc[:-1].tail(20).min()) if len(lo) >= 2 else low20
        low60_prior = float(lo.iloc[:-1].tail(60).min()) if len(lo) >= 2 else low60
    high20 = float(hi.tail(20).max())
    high120_adj = float(adj.tail(120).max()) if len(adj) else last * last_hfq
    dd120 = float((last * last_hfq) / high120_adj - 1.0) if high120_adj > 0 else 0.0
    dd_1y = float(last / (adj.tail(252).max() / last_hfq) - 1.0) if len(adj) else 0.0
    ret_5d = float(adj.iloc[-1] / adj.iloc[-6] - 1.0) if len(adj) >= 6 else None
    ret_20d = float(adj.iloc[-1] / adj.iloc[-21] - 1.0) if len(adj) >= 21 else None
    ret_60d = float(adj.iloc[-1] / adj.iloc[-61] - 1.0) if len(adj) >= 61 else None
    chase_atr = round((last - ma20) / atr20, 2) if atr20 > 0 else 0.0

    amt_ratio = 1.0
    if "amount" in df.columns:
        amt = pd.to_numeric(df["amount"], errors="coerce").dropna()
        if len(amt) >= 5:
            a20 = float(amt.tail(20).mean())
            if a20 > 0 and not math.isnan(a20):
                amt_ratio = round(float(amt.tail(5).mean()) / a20, 2)

    if last > ma20 and last > ma60:
        trend_state = "趋势走强"
    elif last > ma20:
        trend_state = "反弹修复"
    else:
        trend_state = "弱势承压"

    stop_2atr = round(max(0.01, last - 2.0 * atr20), 2)
    target_1_5r = round(math.ceil((last + 1.5 * max(0.01, last - stop_2atr)) * 100.0 - 1e-9) / 100.0, 2)

    return {
        "last": round(last, 3),
        "preclose": round(preclose, 3),
        "day_chg_pct": round(last / preclose - 1.0, 4) if preclose > 0 else 0.0,
        "as_of": csv_last_date,
        "rows": int(len(df)),
        "atr20": round(atr20, 3),
        "atr_pct": round(atr20 / last, 4) if last > 0 else 0.0,
        "vol60": round(vol60, 4),
        "ma10": round(ma10, 2),
        "ma20": round(ma20, 2),
        "ma60": round(ma60, 2),
        "vs_ma20_pct": round(last / ma20 - 1.0, 4) if ma20 > 0 else 0.0,
        "vs_ma60_pct": round(last / ma60 - 1.0, 4) if ma60 > 0 else 0.0,
        "low20": round(low20, 2),
        "low20_prior": round(low20_prior, 2),
        "low60": round(low60, 2),
        "low60_prior": round(low60_prior, 2),
        "high20": round(high20, 2),
        "rsi14": rsi14,
        "dd120": round(dd120, 4),
        "dd_1y": round(dd_1y, 4),
        "chase_atr": chase_atr,
        "amt_ratio": amt_ratio,
        "ret_5d": round(ret_5d, 4) if ret_5d is not None else None,
        "ret_20d": round(ret_20d, 4) if ret_20d is not None else None,
        "ret_60d": round(ret_60d, 4) if ret_60d is not None else None,
        "stop_2atr": stop_2atr,
        "target_1_5r": target_1_5r,
        "trend_state": trend_state,
        "_rets": rets,
    }


def _offline_indices(data_dir: Path) -> dict[str, Any]:
    out = {}
    for key, code, _sym, label in jobs.BOARD_INDICES:
        f = data_dir / f"bench_{code}.csv"
        if not f.exists():
            continue
        df = pd.read_csv(f, usecols=["date", "close"], dtype={"date": str})
        if df.empty:
            continue
        last = float(df["close"].iloc[-1])
        pre = float(df["close"].iloc[-2]) if len(df) >= 2 else last
        out[key] = {
            "code": code,
            "name": label,
            "price": round(last, 2),
            "preclose": round(pre, 2),
            "chg_pct": round(last / pre - 1.0, 4) if pre > 0 else 0.0,
        }
    return out


def _read_calendar_dates(data_dir: Path) -> list[str]:
    cal_f = Path(data_dir) / "calendar.csv"
    if not cal_f.exists():
        return []
    try:
        vals = pd.read_csv(cal_f, usecols=["trade_date"], dtype=str)["trade_date"].dropna().tolist()
        return sorted({str(v).strip()[:10] for v in vals if str(v).strip()[:10]})
    except Exception:  # noqa: BLE001
        return []


def is_trading_day(data_dir: Path, day_str: str) -> bool:
    ds = str(day_str or "")[:10]
    cal = _read_calendar_dates(data_dir)
    if cal and cal[0] <= ds <= cal[-1]:
        return ds in set(cal)
    try:
        return date.fromisoformat(ds).weekday() < 5
    except ValueError:
        return False


def expected_latest_close_date(data_dir: Path, now_dt: datetime | None = None) -> str:
    dt = now_dt.astimezone(TZ) if (now_dt and now_dt.tzinfo) else (
        now_dt.replace(tzinfo=TZ) if now_dt else datetime.now(TZ)
    )
    today = dt.strftime("%Y-%m-%d")
    hm = dt.hour * 100 + dt.minute
    if is_trading_day(data_dir, today) and hm >= 1530:
        return today
    cal = _read_calendar_dates(data_dir)
    if cal and cal[0] < today <= cal[-1]:
        earlier = [d for d in cal if d < today]
        if earlier:
            return earlier[-1]
    d = dt.date() - timedelta(days=1)
    while d.weekday() >= 5:
        d -= timedelta(days=1)
    return d.isoformat()


def _csv_last_date(path: Path) -> str:
    p = Path(path)
    if not p.exists():
        return ""
    try:
        with p.open("rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            if size <= 0:
                return ""
            f.seek(max(0, size - 4096))
            chunk = f.read().decode("utf-8", errors="ignore")
        for line in reversed(chunk.splitlines()):
            s = line.strip()
            if not s:
                continue
            head = s.split(",", 1)[0].strip().strip('"')[:10]
            if len(head) == 10 and head[4] == "-" and head[7] == "-":
                try:
                    date.fromisoformat(head)
                    return head
                except ValueError:
                    continue
    except Exception:  # noqa: BLE001
        return ""
    return ""


def resolve_plan_dates(
    data_dir: Path,
    csv_as_of: str,
    *,
    live: bool,
    now_dt: datetime | None = None,
) -> dict[str, str]:
    if not live:
        nxt = next_trading_date(data_dir, csv_as_of)
        return {
            "as_of_date": csv_as_of,
            "plan_date": nxt,
            "next_trade_date": nxt,
            "date_phase": "after_close",
            "header_date_text": f"下一交易日: {nxt}",
            "plan_title": f"次日操作指导清单（{nxt} 开盘前确认 · 人工在券商 APP 下单）",
            "plan_md_title": f"# 次日操作指导清单（{nxt}）",
        }
    dt = now_dt.astimezone(TZ) if (now_dt and now_dt.tzinfo) else (
        now_dt.replace(tzinfo=TZ) if now_dt else datetime.now(TZ)
    )
    today = dt.strftime("%Y-%m-%d")
    hm = dt.hour * 100 + dt.minute
    is_tday = is_trading_day(data_dir, today)
    if is_tday and hm < 930:
        return {
            "as_of_date": csv_as_of,
            "plan_date": today,
            "next_trade_date": today,
            "date_phase": "premarket",
            "header_date_text": f"今日交易日(盘前): {today} · 日线截至: {csv_as_of}",
            "plan_title": f"今日操作指导清单（{today} 开盘前确认 · 人工在券商 APP 下单）",
            "plan_md_title": f"# 今日操作指导清单（{today} 开盘前）",
        }
    if is_tday and hm < 1505:
        nxt = next_trading_date(data_dir, today)
        return {
            "as_of_date": csv_as_of,
            "plan_date": today,
            "next_trade_date": nxt,
            "date_phase": "intraday",
            "header_date_text": f"当前交易日: {today} · 下一交易日: {nxt} · 日线截至: {csv_as_of}",
            "plan_title": f"今日盘中操作指导清单（{today} 实时参考 · 人工在券商 APP 下单）",
            "plan_md_title": f"# 今日盘中操作指导清单（{today} 实时）",
        }
    ref = max(csv_as_of, today) if csv_as_of else today
    nxt = next_trading_date(data_dir, ref)
    return {
        "as_of_date": csv_as_of,
        "plan_date": nxt,
        "next_trade_date": nxt,
        "date_phase": "after_close",
        "header_date_text": f"下一交易日: {nxt} · 日线截至: {csv_as_of}",
        "plan_title": f"次日操作指导清单（{nxt} 开盘前确认 · 人工在券商 APP 下单）",
        "plan_md_title": f"# 次日操作指导清单（{nxt}）",
    }


def ensure_personal_data(
    cfg: dict[str, Any],
    data_dir: Path = DEFAULT_DATA,
    start: str = "2020-01-01",
    refresh_existing: bool = False,
    workers: int = 4,
    *,
    auto_refresh_stale: bool = False,
    now_dt: datetime | None = None,
) -> dict[str, Any]:
    """仅补全个人持仓与自选股所需的日线 CSV 与四大基准指数；全齐全且未过期/未强刷时零网络请求。"""
    target = Path(data_dir)
    codes = sorted({
        str(x["code"]).strip().zfill(6)
        for x in (cfg.get("holdings") or []) + (cfg.get("watchlist") or [])
        if x.get("code")
    })
    cal_ok = (target / "calendar.csv").exists()
    bench_ok = all((target / f"bench_{c}.csv").exists() for c in ("000300", "000905", "399006", "000688"))
    dt_now = now_dt.astimezone(TZ) if (now_dt and now_dt.tzinfo) else (
        now_dt.replace(tzinfo=TZ) if now_dt else datetime.now(TZ)
    )
    need_cal = refresh_existing or (not cal_ok)
    need_bench = refresh_existing or (not bench_ok)
    exp_close = ""
    if auto_refresh_stale:
        today_s = dt_now.strftime("%Y-%m-%d")
        exp_close = expected_latest_close_date(target, now_dt=dt_now)
        cal_dates = _read_calendar_dates(target)
        if (not cal_dates) or (cal_dates[-1] < today_s):
            need_cal = True
        if any(_csv_last_date(target / f"bench_{c}.csv") < exp_close for c in ("000300", "000905", "399006", "000688")):
            need_bench = True
        missing_codes = [
            c for c in codes
            if refresh_existing
            or not (target / "daily" / f"{c}.csv").exists()
            or (_csv_last_date(target / "daily" / f"{c}.csv") < exp_close)
        ]
    else:
        missing_codes = [c for c in codes if refresh_existing or not (target / "daily" / f"{c}.csv").exists()]
    skipped = [c for c in codes if c not in missing_codes]

    if not (need_cal or need_bench or missing_codes):
        return {"fetched": [], "skipped": skipped, "errors": []}

    from data import fetch as data_fetch

    fetched: list[str] = []
    errors: list[dict[str, str]] = []
    if need_cal:
        try:
            data_fetch.fetch_calendar(target)
        except Exception as exc:  # noqa: BLE001
            if not cal_ok:
                raise
            errors.append({"code": "calendar", "error": repr(exc)[:180]})
    if need_bench:
        try:
            data_fetch.fetch_benchmarks(target)
        except Exception as exc:  # noqa: BLE001
            if not bench_ok:
                raise
            errors.append({"code": "benchmarks", "error": repr(exc)[:180]})

    if missing_codes:
        end_str = dt_now.strftime("%Y-%m-%d")
        with ThreadPoolExecutor(max_workers=max(1, min(workers, len(missing_codes)))) as ex:
            futs = {
                ex.submit(data_fetch.fetch_one, c, start, end_str, False, target): c
                for c in missing_codes
            }
            for fut in as_completed(futs):
                c = futs[fut]
                try:
                    res = fut.result()
                    if res.get("status") == "ok":
                        fetched.append(c)
                    else:
                        errors.append({"code": c, "error": str(res.get("status") or "no data")})
                except Exception as exc:  # noqa: BLE001
                    errors.append({"code": c, "error": repr(exc)[:180]})

    return {"fetched": sorted(fetched), "skipped": skipped, "errors": errors}


def _bench_weak_map(data_dir: Path, indices: dict[str, Any]) -> dict[str, bool]:
    out: dict[str, bool] = {}
    for key, code, _sym, _lbl in jobs.BOARD_INDICES:
        f = data_dir / f"bench_{code}.csv"
        if not f.exists():
            out[key] = False
            continue
        try:
            df = pd.read_csv(f, usecols=["close"])
            if len(df) < 60:
                out[key] = False
                continue
            cl = df["close"].astype(float)
            ma60 = float(cl.tail(60).mean())
            cur_px = float((indices.get(key) or {}).get("price") or cl.iloc[-1])
            out[key] = bool(ma60 > 0 and cur_px < ma60)
        except Exception:  # noqa: BLE001
            out[key] = False
    return out


def _extract_fund_view(raw_f: dict[str, Any] | None, *, thesis_note: str = "", invalidation_note: str = "") -> dict[str, Any]:
    f = raw_f if isinstance(raw_f, dict) else {}
    return {
        "thesis_status": str(f.get("thesis_status") or "unverified"),
        "thesis_label": str(f.get("thesis_label") or "⚪ 待拉取"),
        "fund_score": f.get("fund_score"),
        "pe_ttm": f.get("pe_ttm"),
        "pb": f.get("pb"),
        "fwd_pe_next": f.get("fwd_pe_next"),
        "rev_yoy": f.get("rev_yoy"),
        "deduct_np_yoy": f.get("deduct_np_yoy"),
        "gross_margin": f.get("gross_margin"),
        "roe": f.get("roe"),
        "debt_ratio": f.get("debt_ratio"),
        "ocf_ps": f.get("ocf_ps"),
        "report_period": str(f.get("report_period") or ""),
        "red_flags": list(f.get("red_flags") or []),
        "watch_flags": list(f.get("watch_flags") or []),
        "positives": list(f.get("positives") or []),
        "valuation_stretched": bool(f.get("valuation_stretched", False)),
        "urgent_unlock": f.get("urgent_unlock"),
        "one_line_thesis": str(f.get("one_line_thesis") or thesis_note or ""),
        "invalidation_watch": str(f.get("invalidation_watch") or invalidation_note or ""),
        "em_industry": str(f.get("em_industry") or ""),
        "ai_verdict": str(f.get("ai_verdict") or ""),
        "report_count_90d": int(f.get("report_count_90d") or 0),
        "buy_ratio": float(f.get("buy_ratio") or 0.0),
        "latest_reports": list(f.get("latest_reports") or []),
        "latest_announcements": list(f.get("latest_announcements") or []),
        "forecast": f.get("forecast"),
    }


def analyze_personal(
    cfg: dict[str, Any],
    data_dir: Path = DEFAULT_DATA,
    live: bool = True,
    _cached_quotes: tuple[dict[str, Any], dict[str, Any], bool] | None = None,
    live_quotes: dict[str, Any] | None = None,
    *,
    state_dir: Path | None = None,
    fundamentals: dict[str, Any] | None = None,
    now_dt: datetime | None = None,
) -> dict[str, Any]:
    limits = parse_limits(cfg.get("limits"))
    cash = float(cfg.get("cash", 0.0))
    raw_holdings = [dict(h) for h in cfg.get("holdings") or []]
    raw_watch = [dict(w) for w in cfg.get("watchlist") or []]
    all_codes = sorted({str(x["code"]).zfill(6) for x in raw_holdings + raw_watch})

    fund_snap = fundamentals
    if fund_snap is None and state_dir is not None:
        from desk import fundamentals as fund_mod
        fund_snap = fund_mod.load_cached_fundamentals(state_dir)
    fund_stocks = (fund_snap.get("stocks") or {}) if isinstance(fund_snap, dict) else {}

    ext_quotes = live_quotes
    live_quotes = {}
    indices: dict[str, Any] = {}
    quote_ok = False
    if _cached_quotes is not None:
        live_quotes, indices, quote_ok = _cached_quotes
    elif ext_quotes is not None:
        live_quotes = ext_quotes
        quote_ok = bool(live_quotes)
        if live:
            try:
                indices = jobs.tencent_index_quotes()
            except Exception:  # noqa: BLE001
                indices = {}
    elif live and all_codes:
        try:
            live_quotes = jobs.tencent_quotes(all_codes)
            indices = jobs.tencent_index_quotes()
            quote_ok = bool(live_quotes)
        except Exception:  # noqa: BLE001
            live_quotes = {}
            indices = {}
            quote_ok = False
    if not indices:
        indices = _offline_indices(data_dir)
    bench_weak = _bench_weak_map(data_dir, indices)

    rets_map: dict[str, pd.Series] = {}
    meta_map: dict[str, dict[str, Any]] = {}
    holding_rows: list[dict[str, Any]] = []
    tot_cost = 0.0
    tot_mv = 0.0

    for h in raw_holdings:
        code = str(h["code"]).zfill(6)
        qty = int(h["qty"])
        cost = float(h["cost"])
        sector = str(h.get("sector") or "未分类")
        lq = live_quotes.get(code)
        name = str(h.get("name") or (lq.get("name") if lq else "") or code)
        s = _load_stock_series(code, data_dir, lq)
        rets_map[code] = s.pop("_rets")
        meta_map[code] = {"code": code, "name": name, "sector": sector, "held": True}

        cost_val = round(cost * qty, 2)
        mv = round(s["last"] * qty, 2)
        pnl = round(mv - cost_val, 2)
        pnl_pct = round(s["last"] / cost - 1.0, 4) if cost > 0 else 0.0

        fview = _extract_fund_view(
            fund_stocks.get(code),
            thesis_note=str(h.get("thesis_note") or "").strip(),
            invalidation_note=str(h.get("invalidation_note") or "").strip(),
        )
        raw_reg = str(h.get("regime") or "auto").strip().lower()
        if raw_reg in ("trend", "legacy_deep"):
            regime = raw_reg
        else:
            regime = "legacy_deep" if (pnl_pct <= -0.20 or s["dd120"] <= -0.30) else "trend"

        raw_tier = str(h.get("tier") or "auto").strip().lower()
        if raw_tier not in ("auto", "core", "swing"):
            raw_tier = "auto"
        f_status = fview["thesis_status"]
        f_score = fview["fund_score"]
        has_neg_watch = any(
            any(k in wf for k in ("业绩增速承压", "偏空公告", "大额解禁", "双负"))
            for wf in (fview.get("watch_flags") or [])
        )
        if f_status == "broken":
            effective_tier = "broken_exit"
        elif raw_tier == "core":
            effective_tier = "core"
        elif raw_tier == "swing":
            effective_tier = "swing"
        elif f_status == "strong" or (
            f_status == "intact" and f_score is not None and int(f_score) >= 65 and not has_neg_watch
        ):
            effective_tier = "core"
        elif regime == "legacy_deep":
            effective_tier = "legacy_deep"
        else:
            effective_tier = "swing"

        prev_peak = float(h["peak_price"]) if h.get("peak_price") and float(h["peak_price"]) > 0 else 0.0
        peak_price = round(max(prev_peak, cost, s["last"]), 3)
        tp1_done = bool(h.get("tp1_done", False))
        entry_date = str(h.get("entry_date") or "").strip() or None
        defer_until = str(h.get("defer_until") or "").strip() or None
        defer_hard_stop = (
            round(float(h["defer_hard_stop"]), 2)
            if h.get("defer_hard_stop") and float(h["defer_hard_stop"]) > 0
            else None
        )
        low20_p = float(s["low20_prior"])
        low60_p = float(s["low60_prior"])
        init_stop = (
            round(float(h["initial_stop"]), 2)
            if h.get("initial_stop") and float(h["initial_stop"]) > 0
            else round(max(0.01, min(low20_p, cost - 2.0 * s["atr20"])), 2)
        )
        r_unit = max(cost - init_stop, s["atr20"], 0.01)
        tp1_price = round(cost + limits.partial_tp_r * r_unit, 2)

        if effective_tier == "core":
            init_stop_core = (
                round(float(h["initial_stop"]), 2)
                if h.get("initial_stop") and float(h["initial_stop"]) > 0
                else round(max(0.01, min(low60_p, cost - 3.0 * s["atr20"])), 2)
            )
            chand_active = peak_price >= cost + 2.0 * s["atr20"]
            chandelier_stop = round(max(0.01, peak_price - 4.5 * s["atr20"]), 2) if chand_active else 0.0
            be_floor = round(cost * 1.005, 2) if tp1_done else 0.0
            candidates: list[tuple[str, float]] = [("60日结构线", low60_p), ("核心初始止损", init_stop_core)]
            if chandelier_stop > 0:
                candidates.append(("核心吊灯4.5ATR", chandelier_stop))
            if be_floor > 0:
                candidates.append(("保本线", be_floor))
            hard_stop_source, hard_stop_val = max(candidates, key=lambda x: x[1])
            hard_stop = round(hard_stop_val, 2)
            r_unit_core = max(cost - init_stop_core, s["atr20"], 0.01)
            tp1_price = round(cost + limits.partial_tp_r * r_unit_core, 2)
        elif effective_tier in ("swing", "broken_exit"):
            chand_active = peak_price >= cost + 1.5 * s["atr20"]
            chandelier_stop = round(max(0.01, peak_price - 3.0 * s["atr20"]), 2) if chand_active else 0.0
            be_floor = round(cost * 1.005, 2) if tp1_done else 0.0
            candidates = [("20日低", low20_p), ("初始止损", init_stop)]
            if chandelier_stop > 0:
                candidates.append(("吊灯3ATR", chandelier_stop))
            if be_floor > 0:
                candidates.append(("保本线", be_floor))
            hard_stop_source, hard_stop_val = max(candidates, key=lambda x: x[1])
            hard_stop = round(hard_stop_val, 2)
        else:
            chandelier_stop = 0.0
            hard_stop = round(low20_p, 2)
            hard_stop_source = "20日低"

        risk_to_2atr = round(max(0.0, s["last"] - hard_stop) * qty, 2)
        odd_lot_note = (
            "科创板不足200股碎仓（卖出需一次性报单，加仓须≥200股）"
            if (ashare.board(code) == "star" and 0 < qty < 200)
            else ""
        )
        tot_cost += cost_val
        tot_mv += mv
        holding_rows.append({
            "code": code,
            "name": name,
            "board": ashare.board(code),
            "board_label": ashare.board_label(code),
            "sector": sector,
            "qty": qty,
            "cost": round(cost, 3),
            "cost_val": cost_val,
            "mv": mv,
            "pnl": pnl,
            "pnl_pct": pnl_pct,
            "regime": regime,
            "tier": raw_tier,
            "effective_tier": effective_tier,
            "thesis_note": str(h.get("thesis_note") or "").strip(),
            "invalidation_note": str(h.get("invalidation_note") or "").strip(),
            "entry_date": entry_date,
            "peak_price": peak_price,
            "initial_stop": init_stop,
            "tp1_done": tp1_done,
            "tp1_price": tp1_price,
            "chandelier_stop": chandelier_stop,
            "hard_stop": hard_stop,
            "hard_stop_source": hard_stop_source,
            "defer_until": defer_until,
            "defer_hard_stop": defer_hard_stop,
            "risk_to_2atr": risk_to_2atr,
            "odd_lot_note": odd_lot_note,
            **fview,
            **s,
        })

    equity = round(tot_mv + cash, 2)
    tot_cost = round(tot_cost, 2)
    tot_mv = round(tot_mv, 2)
    tot_pnl = round(tot_mv - tot_cost, 2)
    tot_pnl_pct = round(tot_pnl / tot_cost, 4) if tot_cost > 0 else 0.0
    baseline_equity = round(float(cfg.get("baseline_equity") or equity), 2)
    equity_floor = round(baseline_equity * (1.0 - limits.max_further_drawdown), 2)
    remaining_dd_budget = round(max(0.0, equity - equity_floor), 2)
    floor_breached = bool(equity <= equity_floor) if equity > 0 else True
    near_floor = bool(
        baseline_equity > 0 and equity <= baseline_equity * (1.0 - max(0.0, limits.max_further_drawdown - 0.05))
    )
    position_ratio = round(tot_mv / equity, 4) if equity > 0 else 0.0

    for row in holding_rows:
        row["weight_pct"] = round(row["mv"] / equity, 4) if equity > 0 else 0.0
        row["risk_to_2atr_pct"] = round(row["risk_to_2atr"] / equity, 4) if equity > 0 else 0.0

    watch_rows: list[dict[str, Any]] = []
    for w in raw_watch:
        code = str(w["code"]).zfill(6)
        sector = str(w.get("sector") or "未分类")
        lq = live_quotes.get(code)
        name = str(w.get("name") or (lq.get("name") if lq else "") or code)
        s = _load_stock_series(code, data_dir, lq)
        rets_map[code] = s.pop("_rets")
        meta_map[code] = {"code": code, "name": name, "sector": sector, "held": False}

        b = ashare.board(code)
        b_key = "star50" if b == "star" else ("chinext" if b == "chinext" else "csi300")
        idx_weak = bool(bench_weak.get(b_key, False))
        fview = _extract_fund_view(
            fund_stocks.get(code),
            thesis_note=str(w.get("thesis_note") or "").strip(),
            invalidation_note=str(w.get("invalidation_note") or "").strip(),
        )
        risk_scale_reasons: list[str] = []
        if idx_weak:
            risk_scale_reasons.append("指数偏弱")
        if near_floor:
            risk_scale_reasons.append("回撤警戒")
        if fview["valuation_stretched"]:
            risk_scale_reasons.append("估值偏高")
        if fview["thesis_status"] == "watch":
            risk_scale_reasons.append("基本面待察")
        if isinstance(fview.get("urgent_unlock"), dict) and int(fview["urgent_unlock"].get("days_left") or 999) <= 45:
            risk_scale_reasons.append("解禁临近")
        risk_scale = 0.5 if risk_scale_reasons else 1.0
        raw_init_stop = round(max(0.01, min(float(s["low20_prior"]), float(s["last"]) - 2.0 * float(s["atr20"]))), 2)
        risk_dist = max(float(s["last"]) - raw_init_stop, float(s["atr20"]), 0.01)
        eff_init_stop = round(max(0.01, float(s["last"]) - risk_dist), 2)
        target_2r = round(float(s["last"]) + 2.0 * risk_dist, 2)

        qty_chk, reason_chk = size_personal_buy(
            code=code,
            entry=round(s["last"], 2),
            stop=eff_init_stop,
            target=target_2r,
            equity=equity,
            cash=cash,
            equity_floor=equity_floor,
            open_positions=len(holding_rows),
            limits=limits,
            name=name,
            prev_close=s["preclose"],
            risk_scale=risk_scale,
        )
        watch_rows.append({
            "code": code,
            "name": name,
            "board": b,
            "board_label": ashare.board_label(code),
            "sector": sector,
            "init_stop": eff_init_stop,
            "target_2r": target_2r,
            "risk_scale": risk_scale,
            "risk_scale_reasons": risk_scale_reasons,
            "idx_weak": idx_weak,
            "sizing_qty": qty_chk,
            "sizing_decision": "APPROVED" if qty_chk > 0 else "REJECTED",
            "sizing_reason": reason_chk,
            **fview,
            **s,
        })

    # 高相关冗余对（过去 240 个交易日，交集 ≥ 60 天）
    redundant_pairs: list[dict[str, Any]] = []
    eligible_rets = {c: s.tail(240) for c, s in rets_map.items() if len(s) >= 60}
    held_redundant_codes: set[str] = set()
    codes_for_corr = sorted(eligible_rets)
    if len(codes_for_corr) >= 2:
        rmat = pd.DataFrame(eligible_rets).tail(240)
        for idx_i, ca in enumerate(codes_for_corr):
            for cb in codes_for_corr[idx_i + 1 :]:
                pair_df = rmat[[ca, cb]].dropna()
                if len(pair_df) < 60:
                    continue
                corr_val = float(pair_df[ca].corr(pair_df[cb]))
                if not math.isnan(corr_val) and corr_val >= 0.60:
                    ma, mb = meta_map[ca], meta_map[cb]
                    both_held = bool(ma["held"] and mb["held"])
                    if both_held:
                        held_redundant_codes.update((ca, cb))
                    redundant_pairs.append({
                        "code_a": ca,
                        "name_a": ma["name"],
                        "sector_a": ma["sector"],
                        "held_a": ma["held"],
                        "code_b": cb,
                        "name_b": mb["name"],
                        "sector_b": mb["sector"],
                        "held_b": mb["held"],
                        "both_held": both_held,
                        "corr": round(corr_val, 2),
                        "overlap_days": int(len(pair_df)),
                    })
    redundant_pairs.sort(key=lambda x: (-x["both_held"], -x["corr"]))

    # 组合历史实现波动与 1 年回撤（按当前权重，样本 ≥ 60 天的持仓）
    port_vol_240d = None
    port_dd_1y = None
    w_valid = {r["code"]: r["weight_pct"] for r in holding_rows if r["code"] in eligible_rets}
    if w_valid:
        pr_mat = pd.DataFrame({c: eligible_rets[c] for c in w_valid}).dropna()
        if len(pr_mat) >= 60:
            port_r = sum(pr_mat[c] * w_valid[c] for c in w_valid)
            port_vol_240d = round(float(port_r.std() * math.sqrt(244)), 4)
            port_eq = (1.0 + port_r).cumprod()
            port_dd_1y = round(float((port_eq / port_eq.cummax() - 1.0).min()), 4)

    tier_lbls = {
        "core": "核心长线",
        "swing": "波段趋势",
        "legacy_deep": "深套旧仓",
        "broken_exit": "逻辑破损排雷",
    }
    for row in holding_rows:
        tags: list[str] = [tier_lbls.get(row.get("effective_tier") or "", "波段趋势")]
        if row.get("thesis_status") and row["thesis_status"] != "unverified":
            tags.append(row["thesis_label"])
        if row["odd_lot_note"] or row["weight_pct"] < 0.02:
            tags.append("碎仓(<2%)")
        if row["code"] in held_redundant_codes:
            tags.append("高相关冗余")
        tags.append(row["trend_state"])
        row["consolidation_tag"] = " · ".join(tags)

    holding_rows.sort(key=lambda x: -x["mv"])

    # 分板块汇总
    sec_acc: dict[str, dict[str, Any]] = {}
    for r in holding_rows:
        s = sec_acc.setdefault(r["sector"], {
            "sector": r["sector"], "mv": 0.0, "cost_val": 0.0, "pnl": 0.0, "count": 0, "codes": []
        })
        s["mv"] += r["mv"]
        s["cost_val"] += r["cost_val"]
        s["pnl"] += r["pnl"]
        s["count"] += 1
        s["codes"].append(r["code"])
    sectors = []
    for s in sec_acc.values():
        s["mv"] = round(s["mv"], 2)
        s["cost_val"] = round(s["cost_val"], 2)
        s["pnl"] = round(s["pnl"], 2)
        s["weight_pct"] = round(s["mv"] / equity, 4) if equity > 0 else 0.0
        s["pnl_pct"] = round(s["pnl"] / s["cost_val"], 4) if s["cost_val"] > 0 else 0.0
        sectors.append(s)
    sectors.sort(key=lambda x: -x["mv"])

    tot_2atr = round(sum(r["risk_to_2atr"] for r in holding_rows), 2)
    tot_2atr_pct = round(tot_2atr / equity, 4) if equity > 0 else 0.0
    as_of_dates = [r["as_of"] for r in holding_rows + watch_rows if r.get("as_of")]
    as_of_date = max(as_of_dates) if as_of_dates else datetime.now(TZ).strftime("%Y-%m-%d")
    date_info = resolve_plan_dates(data_dir, as_of_date, live=live, now_dt=now_dt)
    nxt_date = date_info["next_trade_date"]
    plan_date = date_info["plan_date"]

    fund_summary = None
    if isinstance(fund_snap, dict):
        fund_summary = {
            "updated_at": str(fund_snap.get("updated_at") or ""),
            "as_of_date": str(fund_snap.get("as_of_date") or ""),
            "ai_used": bool(fund_snap.get("ai_used", False)),
            "ai_model": str(fund_snap.get("ai_model") or ""),
            "macro_policy_summary": str(fund_snap.get("macro_policy_summary") or ""),
            "sector_briefs": list(fund_snap.get("sector_briefs") or []),
            "industry_reports": list(fund_snap.get("industry_reports") or [])[:10],
            "macro_reports": list(fund_snap.get("macro_reports") or [])[:6],
            "policy_flashes": list(fund_snap.get("policy_flashes") or [])[:10],
            "broken_codes": sorted(r["code"] for r in holding_rows + watch_rows if r.get("thesis_status") == "broken"),
        }

    rep: dict[str, Any] = {
        "title": cfg.get("title") or "聚焦板块与持仓风控盯盘台",
        "generated_at": datetime.now(TZ).isoformat(timespec="seconds"),
        "as_of_date": as_of_date,
        "plan_date": plan_date,
        "next_trade_date": nxt_date,
        "date_phase": date_info["date_phase"],
        "header_date_text": date_info["header_date_text"],
        "plan_title": date_info["plan_title"],
        "plan_md_title": date_info["plan_md_title"],
        "mode": "live_quotes" if quote_ok else "csv_close",
        "indices": indices,
        "bench_weak": bench_weak,
        "account": {
            "total_cost": tot_cost,
            "market_value": tot_mv,
            "cash": round(cash, 2),
            "equity": equity,
            "position_ratio": position_ratio,
            "unrealized_pnl": tot_pnl,
            "unrealized_pnl_pct": tot_pnl_pct,
            "baseline_equity": baseline_equity,
            "max_further_drawdown": limits.max_further_drawdown,
            "equity_floor": equity_floor,
            "remaining_dd_budget": remaining_dd_budget,
            "floor_breached": floor_breached,
            "near_floor": near_floor,
            "holdings_count": len(holding_rows),
            "watchlist_count": len(watch_rows),
            "total_2atr_stop_risk": tot_2atr,
            "total_2atr_stop_risk_pct": tot_2atr_pct,
            "port_vol_240d": port_vol_240d,
            "port_dd_1y": port_dd_1y,
        },
        "limits": asdict(limits),
        "fundamentals": fund_summary,
        "sectors": sectors,
        "holdings": holding_rows,
        "watchlist": watch_rows,
        "redundant_pairs": redundant_pairs,
    }
    rep["next_day_plan"] = build_next_day_plan(rep, limits, plan_date)
    return rep


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}"
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def save_and_rebuild_personal(
    cfg: dict[str, Any],
    state_dir: Path = DEFAULT_STATE,
    data_dir: Path = DEFAULT_DATA,
    reports_dir: Path = DEFAULT_REPORTS,
    refresh_history: bool = False,
    reset_baseline: bool = False,
    live: bool = True,
    send_notify: bool | None = None,
    *,
    refresh_fundamentals: bool = False,
    force_fundamentals: bool = False,
    gemini_api_key: str = "",
) -> dict[str, Any]:
    """校验并原子写入 paper/state/my_desk.json，增量补齐历史日线并重算次日操作指导与个人看板。"""
    if not isinstance(cfg, dict):
        raise ValueError("配置必须是 JSON 对象")

    lim = parse_limits(cfg.get("limits"))
    if not (0.01 <= lim.max_further_drawdown <= 0.50):
        raise ValueError("最大再回撤上限应在 1% 到 50% 之间")
    if not (1 <= lim.target_max_positions <= 20):
        raise ValueError("目标持仓上限应在 1 到 20 只之间")

    try:
        cash = round(float(cfg.get("cash", 0.0)), 2)
    except (TypeError, ValueError) as e:
        raise ValueError("可用现金格式不正确") from e
    if math.isnan(cash) or math.isinf(cash) or cash < 0:
        raise ValueError("可用现金不能为负数")

    state_path = Path(state_dir) / "my_desk.json"
    prev_baseline = 0.0
    prev_notify: dict[str, Any] = {}
    prev_monitor: dict[str, Any] = {}
    prev_holdings_map: dict[str, dict[str, Any]] = {}
    if state_path.exists():
        try:
            prev_cfg = json.loads(state_path.read_text(encoding="utf-8"))
            prev_baseline = float(prev_cfg.get("baseline_equity") or 0.0)
            if isinstance(prev_cfg.get("notify"), dict):
                prev_notify = dict(prev_cfg["notify"])
            if isinstance(prev_cfg.get("monitor"), dict):
                prev_monitor = dict(prev_cfg["monitor"])
            for ph in prev_cfg.get("holdings") or []:
                if isinstance(ph, dict) and ph.get("code"):
                    prev_holdings_map[str(ph["code"]).strip().zfill(6)] = ph
        except Exception:  # noqa: BLE001
            prev_baseline = 0.0

    def _opt_pos_float(val: Any) -> float | None:
        if val in (None, ""):
            return None
        try:
            v = float(val)
            return None if (math.isnan(v) or math.isinf(v) or v <= 0) else v
        except (TypeError, ValueError):
            return None

    seen_codes: set[str] = set()
    clean_holdings: list[dict[str, Any]] = []
    for idx, raw_h in enumerate(cfg.get("holdings") or [], 1):
        code = str(raw_h.get("code") or "").strip().upper()
        code = code.removeprefix("SH").removeprefix("SZ").removeprefix("BJ").lstrip(".")
        if not (len(code) == 6 and code.isdigit() and ashare.board(code) != "unknown"):
            raise ValueError(f"第 {idx} 行持仓代码无效：{raw_h.get('code') or '(空)'}（须为6位沪深A股代码）")
        if code in seen_codes:
            raise ValueError(f"持仓中存在重复股票代码：{code}")
        seen_codes.add(code)
        name = str(raw_h.get("name") or code).strip()
        sector = str(raw_h.get("sector") or "未分类").strip() or "未分类"
        try:
            qty = int(raw_h.get("qty"))
            cost = round(float(raw_h.get("cost")), 3)
        except (TypeError, ValueError) as e:
            raise ValueError(f"{name}({code}) 的股数或成本格式有误") from e
        if qty <= 0:
            raise ValueError(f"{name}({code}) 持仓股数必须大于 0")
        if math.isnan(cost) or math.isinf(cost) or cost <= 0:
            raise ValueError(f"{name}({code}) 成本价必须大于 0")

        prev_h = prev_holdings_map.get(code) or {}
        prev_cost = _opt_pos_float(prev_h.get("cost"))
        cost_changed = bool(prev_cost and abs(cost - prev_cost) / prev_cost > 0.01)

        ch: dict[str, Any] = {"code": code, "name": name, "sector": sector, "cost": cost, "qty": qty}
        entry_date = str(raw_h.get("entry_date") if "entry_date" in raw_h else (prev_h.get("entry_date") or "")).strip()
        if entry_date:
            ch["entry_date"] = entry_date
        raw_reg = str(raw_h.get("regime") if "regime" in raw_h else (prev_h.get("regime") or "")).strip().lower()
        if raw_reg in ("trend", "legacy_deep", "auto"):
            ch["regime"] = raw_reg
        raw_tier = str(raw_h.get("tier") if "tier" in raw_h else (prev_h.get("tier") or "")).strip().lower()
        if raw_tier in ("core", "swing", "auto"):
            ch["tier"] = raw_tier
        thesis_note = str(raw_h.get("thesis_note") if "thesis_note" in raw_h else (prev_h.get("thesis_note") or "")).strip()
        if thesis_note:
            ch["thesis_note"] = thesis_note
        inv_note = str(raw_h.get("invalidation_note") if "invalidation_note" in raw_h else (prev_h.get("invalidation_note") or "")).strip()
        if inv_note:
            ch["invalidation_note"] = inv_note
        peak_val = _opt_pos_float(raw_h.get("peak_price")) if "peak_price" in raw_h else _opt_pos_float(prev_h.get("peak_price"))
        if peak_val is not None:
            ch["peak_price"] = round(peak_val, 3)
        if "initial_stop" in raw_h:
            init_s = _opt_pos_float(raw_h.get("initial_stop"))
        elif not cost_changed:
            init_s = _opt_pos_float(prev_h.get("initial_stop"))
        else:
            init_s = None
        if init_s is not None:
            ch["initial_stop"] = round(init_s, 2)
        tp1_done = bool(raw_h.get("tp1_done")) if "tp1_done" in raw_h else bool(prev_h.get("tp1_done", False))
        if tp1_done:
            ch["tp1_done"] = True
        defer_until = str(raw_h.get("defer_until") if "defer_until" in raw_h else (prev_h.get("defer_until") or "")).strip()
        if defer_until:
            ch["defer_until"] = defer_until
        defer_hs = _opt_pos_float(raw_h.get("defer_hard_stop")) if "defer_hard_stop" in raw_h else _opt_pos_float(prev_h.get("defer_hard_stop"))
        if defer_hs is not None:
            ch["defer_hard_stop"] = round(defer_hs, 2)
        clean_holdings.append(ch)

    clean_watch: list[dict[str, Any]] = []
    seen_watch: set[str] = set()
    for idx, raw_w in enumerate(cfg.get("watchlist") or [], 1):
        code = str(raw_w.get("code") or "").strip().upper()
        code = code.removeprefix("SH").removeprefix("SZ").removeprefix("BJ").lstrip(".")
        if not (len(code) == 6 and code.isdigit() and ashare.board(code) != "unknown"):
            raise ValueError(f"第 {idx} 个自选股代码无效：{raw_w.get('code') or '(空)'}")
        if code in seen_codes or code in seen_watch:
            continue
        seen_watch.add(code)
        cw: dict[str, Any] = {
            "code": code,
            "name": str(raw_w.get("name") or code).strip() or code,
            "sector": str(raw_w.get("sector") or "自选").strip() or "自选",
        }
        w_tn = str(raw_w.get("thesis_note") or "").strip()
        if w_tn:
            cw["thesis_note"] = w_tn
        w_in = str(raw_w.get("invalidation_note") or "").strip()
        if w_in:
            cw["invalidation_note"] = w_in
        clean_watch.append(cw)

    if not clean_holdings and not clean_watch and cash <= 0:
        raise ValueError("请至少保留一只持仓、自选股或填写可用现金")

    raw_notify = cfg.get("notify") if isinstance(cfg.get("notify"), dict) else prev_notify
    wecom_url = str((raw_notify or {}).get("wecom_webhook") or "").strip()
    if wecom_url:
        from desk import notify as wecom_notify
        wecom_url = wecom_notify.validate_wecom_webhook(wecom_url)
    auto_push = bool((raw_notify or {}).get("auto_push", False))
    clean_notify: dict[str, Any] = {}
    if wecom_url or auto_push:
        clean_notify = {"wecom_webhook": wecom_url, "auto_push": auto_push}

    raw_monitor = cfg.get("monitor") if isinstance(cfg.get("monitor"), dict) else prev_monitor
    clean_monitor: dict[str, Any] = {}
    if raw_monitor:
        from desk import monitor as desk_monitor
        clean_monitor = desk_monitor.parse_monitor_config(raw_monitor)

    if reset_baseline:
        baseline_val = 0.0
    elif prev_baseline > 0:
        baseline_val = prev_baseline
    else:
        raw_base = cfg.get("baseline_equity")
        baseline_val = round(float(raw_base), 2) if raw_base and float(raw_base) > 0 else 0.0

    clean_cfg: dict[str, Any] = {
        "title": str(cfg.get("title") or "聚焦板块与持仓风控盯盘台").strip(),
        "baseline_equity": baseline_val,
        "cash": cash,
        "limits": asdict(lim),
        "holdings": clean_holdings,
        "watchlist": clean_watch,
    }
    if clean_notify:
        clean_cfg["notify"] = clean_notify
    if clean_monitor:
        clean_cfg["monitor"] = clean_monitor

    data_path = Path(data_dir)
    rep_path = Path(reports_dir)
    fetch_res = ensure_personal_data(
        clean_cfg,
        data_dir=data_path,
        refresh_existing=refresh_history,
        auto_refresh_stale=bool(live),
    )

    missing_after = [
        x["code"]
        for x in clean_holdings + clean_watch
        if not (data_path / "daily" / f"{x['code']}.csv").exists()
    ]
    if missing_after:
        raise ValueError(f"未能获取到以下标的的历史日线，请核对代码或网络后重试：{', '.join(missing_after)}")

    fund_snap: dict[str, Any] | None = None
    if refresh_fundamentals and live:
        try:
            from desk import fundamentals as fund_mod
            fund_snap = fund_mod.get_fundamentals_snapshot(
                clean_cfg,
                state_dir=state_dir,
                live=True,
                force=force_fundamentals,
                api_key=gemini_api_key,
            )
        except Exception:  # noqa: BLE001
            fund_snap = None

    rep = analyze_personal(
        clean_cfg,
        data_dir=data_path,
        live=live,
        state_dir=Path(state_dir),
        fundamentals=fund_snap,
    )
    if clean_cfg["baseline_equity"] <= 0:
        clean_cfg["baseline_equity"] = float(rep["account"]["baseline_equity"])

    # 回写单调递增的 peak_price（仅趋势/核心仓）与超卖暂缓截止状态
    rep_h_map = {r["code"]: r for r in rep.get("holdings") or []}
    plan_act_map = {a["code"]: a for a in (rep.get("next_day_plan") or {}).get("actions") or []}
    for ch in clean_holdings:
        rh = rep_h_map.get(ch["code"])
        if not rh:
            continue
        if rh.get("regime") == "trend" or rh.get("effective_tier") in ("core", "swing"):
            ch["peak_price"] = round(max(float(ch.get("peak_price") or 0.0), float(rh.get("peak_price") or 0.0)), 3)
            ch.pop("defer_until", None)
            ch.pop("defer_hard_stop", None)
        else:
            pa = plan_act_map.get(ch["code"]) or {}
            if pa.get("defer_until") and pa.get("defer_hard_stop"):
                ch["defer_until"] = str(pa["defer_until"])
                ch["defer_hard_stop"] = round(float(pa["defer_hard_stop"]), 2)
            elif float(rh.get("last") or 0.0) >= float(rh.get("ma10") or 0.0):
                ch.pop("defer_until", None)
                ch.pop("defer_hard_stop", None)

    _atomic_write_text(state_path, json.dumps(clean_cfg, ensure_ascii=False, indent=2) + "\n")
    _atomic_write_text(rep_path / "my_desk.json", json.dumps(rep, ensure_ascii=False, indent=1))
    _atomic_write_text(rep_path / "my_action_plan.md", render_action_plan_md(rep))
    _atomic_write_text(rep_path / "my_dashboard.html", render_html(rep))

    eff_webhook = wecom_url or os.environ.get("WECOM_WEBHOOK_URL", "").strip()
    should_push = (send_notify is True) or (send_notify is None and auto_push and bool(eff_webhook))
    notify_res: dict[str, Any] = {"sent": False}
    if should_push and eff_webhook:
        try:
            from desk import notify as wecom_notify
            push_out = wecom_notify.push_personal_plan(rep, webhook_url=eff_webhook)
            notify_res = {"sent": True, **push_out}
        except Exception as exc:  # noqa: BLE001
            notify_res = {"sent": True, "ok": False, "error": str(exc)[:220]}

    return {"config": clean_cfg, "report": rep, "fetch": fetch_res, "notify": notify_res}


def next_trading_date(data_dir: Path, as_of: str) -> str:
    cal_f = data_dir / "calendar.csv"
    if cal_f.exists():
        cal = pd.read_csv(cal_f, dtype=str)["trade_date"].dropna().tolist()
        later = [d for d in cal if d > as_of]
        if later:
            return str(later[0])
    try:
        d = date.fromisoformat(as_of[:10]) + timedelta(days=1)
    except ValueError:
        d = datetime.now(TZ).date() + timedelta(days=1)
    while d.weekday() >= 5:
        d += timedelta(days=1)
    return d.isoformat()


def valid_sell_qty(code: str, held_qty: int, fraction: float = 1.0) -> tuple[int, str]:
    """按 A 股卖出整手与科创板 200 股门槛计算合规卖出股数。"""
    held_qty = int(held_qty)
    if held_qty <= 0:
        return 0, "无持仓"
    if fraction >= 0.99:
        return held_qty, "全部卖出"
    if ashare.board(str(code).zfill(6)) == "star":
        if held_qty < 200:
            return held_qty, "科创板碎仓须一次性全部卖出"
        if held_qty < 400:
            return held_qty, "科创板单笔卖单须≥200股，无法拆半，建议一次性全卖"
        q = max(200, int(held_qty * fraction))
        if held_qty - q < 200:
            q = held_qty - 200
        return q, "科创板合规部分卖出（单笔≥200股且余仓≥200股）"
    if held_qty < 200:
        return held_qty, "不足两手，建议全部卖出"
    q = max(100, int(math.floor(held_qty * fraction / 100.0)) * 100)
    if q > held_qty:
        q = held_qty
    return q, f"按100股整手部分卖出（余 {held_qty - q:,} 股）"


def _strength_score(row: dict[str, Any]) -> float:
    trend_rank = {"趋势走强": 2.0, "反弹修复": 1.0, "弱势承压": 0.0}.get(str(row.get("trend_state", "")), 0.0)
    vs_ma20 = float(row.get("vs_ma20_pct") or 0.0)
    vol60 = float(row.get("vol60") or 0.0)
    ret20 = float(row.get("ret_20d") or 0.0)
    status_bonus = {"strong": 2.0, "intact": 0.5, "watch": -1.5, "broken": -10.0}.get(
        str(row.get("thesis_status") or ""), 0.0
    )
    f_sc = row.get("fund_score")
    score_bonus = ((float(f_sc) - 50.0) / 25.0) if f_sc is not None else 0.0
    unlock_pen = -1.5 if isinstance(row.get("urgent_unlock"), dict) else 0.0
    return trend_rank + 2.0 * vs_ma20 - 0.5 * vol60 + 0.5 * ret20 + status_bonus + score_bonus + unlock_pen


def _add_business_days(start_date: str, n: int) -> str:
    try:
        d = date.fromisoformat(str(start_date)[:10])
    except ValueError:
        d = datetime.now(TZ).date()
    added = 0
    while added < max(1, int(n)):
        d += timedelta(days=1)
        if d.weekday() < 5:
            added += 1
    return d.isoformat()


def build_next_day_plan(rep: dict[str, Any], limits: PersonalLimits, next_date: str) -> dict[str, Any]:
    """纯代码确定性生成下一交易日操作指导建议（两套退出纪律 + 锚定防线 + 6道买点硬门 + 明确指令）。"""
    acc = rep.get("account") or {}
    holdings = rep.get("holdings") or []
    watch = rep.get("watchlist") or []
    pairs = rep.get("redundant_pairs") or []

    holdings_by_code = {h["code"]: h for h in holdings}
    weak_legs: dict[str, dict[str, Any]] = {}
    keep_partners: set[str] = set()
    for p in pairs:
        if not p.get("both_held"):
            continue
        ca, cb = p["code_a"], p["code_b"]
        ha, hb = holdings_by_code.get(ca), holdings_by_code.get(cb)
        if not ha or not hb:
            continue
        sa = (_strength_score(ha), ha.get("weight_pct", 0.0), -ha.get("vol60", 0.0))
        sb = (_strength_score(hb), hb.get("weight_pct", 0.0), -hb.get("vol60", 0.0))
        weak_c, keep_h = (ca, hb) if sa < sb else (cb, ha)
        weak_legs.setdefault(weak_c, {"code": keep_h["code"], "name": keep_h["name"], "corr": p["corr"]})
        keep_partners.add(keep_h["code"])

    sec_counts = Counter(h["sector"] for h in holdings)
    held_sectors = {
        str(h.get("sector") or "").strip()
        for h in holdings
        if str(h.get("sector") or "").strip() not in ("", "未分类", "待分类", "自选", "其他")
    }
    floor_breached = bool(acc.get("floor_breached"))
    open_cnt = len(holdings)
    need_reduce = open_cnt > limits.target_max_positions
    equity = float(acc.get("equity") or 0.0)
    cash = float(acc.get("cash") or 0.0)
    equity_floor = float(acc.get("equity_floor") or 0.0)
    as_of_date = str(rep.get("as_of_date") or datetime.now(TZ).strftime("%Y-%m-%d"))

    actions: list[dict[str, Any]] = []
    for h in holdings:
        code = h["code"]
        qty = int(h["qty"])
        cost = float(h.get("cost") or 0.0)
        last = float(h["last"])
        ma10 = float(h.get("ma10") or h["ma20"])
        ma20 = float(h["ma20"])
        ma60 = float(h["ma60"])
        low20_ref = float(h.get("low20_prior") or h.get("low20") or 0.0)
        stop_2atr = float(h.get("stop_2atr") or 0.0)
        atr20 = float(h.get("atr20") or max(0.01, last * 0.03))
        target_1_5r = float(h.get("target_1_5r") or last * 1.1)
        odd_note = h.get("odd_lot_note") or ""
        w_pct = float(h.get("weight_pct") or 0.0)
        trend = h.get("trend_state") or ""
        sector = h.get("sector") or ""
        pnl_pct = float(h.get("pnl_pct") or 0.0)
        dd120 = float(h.get("dd120") or 0.0)
        rsi14 = float(h.get("rsi14") if h.get("rsi14") is not None else 50.0)
        regime = str(h.get("regime") or ("legacy_deep" if (pnl_pct <= -0.20 or dd120 <= -0.30) else "trend"))
        thesis_status = str(h.get("thesis_status") or "unverified")
        thesis_label = str(h.get("thesis_label") or "⚪ 待拉取")
        red_flags = list(h.get("red_flags") or [])
        effective_tier = str(h.get("effective_tier") or ("broken_exit" if thesis_status == "broken" else ("legacy_deep" if regime == "legacy_deep" else "swing")))
        tp1_done = bool(h.get("tp1_done", False))
        tp1_price = float(h.get("tp1_price") or target_1_5r)
        defer_until = str(h.get("defer_until") or "").strip() or None
        defer_hard_stop = float(h["defer_hard_stop"]) if h.get("defer_hard_stop") else None

        if h.get("hard_stop") and float(h["hard_stop"]) > 0:
            hard_stop = float(h["hard_stop"])
            hard_stop_src = str(h.get("hard_stop_source") or "锚定防线")
        elif effective_tier == "legacy_deep":
            hard_stop = low20_ref
            hard_stop_src = "20日低"
        else:
            hard_stop = max(low20_ref, stop_2atr) if (low20_ref > 0 and stop_2atr > 0) else (low20_ref or stop_2atr)
            hard_stop_src = "20日低" if (low20_ref > 0 and low20_ref >= stop_2atr) else "2×ATR"

        broke_low20 = low20_ref > 0 and last <= low20_ref and last < ma20
        broke_hard = hard_stop > 0 and last <= hard_stop
        stop_line_normal = (
            f"{hard_stop:.2f}({hard_stop_src}) / {stop_2atr:.2f}(参考2×ATR)"
            if (effective_tier == "legacy_deep" and abs(hard_stop - stop_2atr) >= 0.01 and stop_2atr > 0)
            else f"{hard_stop:.2f}({hard_stop_src})"
        )

        if odd_note or w_pct < 0.02:
            sq, lnote = valid_sell_qty(code, qty, 1.0)
            do_now = f"开盘/现价 {last:.2f} 附近直接全卖 {sq:,} 股"
            actions.append({
                "priority": 1,
                "code": code,
                "name": h["name"],
                "board_label": h["board_label"],
                "sector": sector,
                "side": "sell",
                "exec_type": "sell_now",
                "exec_label": "🔴 立即卖出",
                "action": "立即全清（碎仓）",
                "suggested_qty": sq,
                "lot_note": lnote,
                "do_now": do_now,
                "upper_trigger": "",
                "lower_stop": "",
                "trigger_zone": f"不用等！开盘/现价 {last:.2f} 附近直接全卖 {sq:,} 股",
                "stop_line": f"已破20日低 {low20_ref:.2f}" if broke_low20 else stop_line_normal,
                "reason": f"占比仅 {w_pct:.2%}" + (f"且{odd_note}" if odd_note else "，净值贡献微弱"),
                "mv": h["mv"],
            })
        elif thesis_status == "broken":
            sq, lnote = valid_sell_qty(code, qty, 1.0)
            rf_txt = str(red_flags[0]) if red_flags else "触发基本面/合规红线"
            do_now = f"基本面/合规证伪（{rf_txt[:42]}），开盘/现价 {last:.2f} 直接全卖 {sq:,} 股，取消核心保护与超卖暂缓"
            actions.append({
                "priority": 1,
                "code": code,
                "name": h["name"],
                "board_label": h["board_label"],
                "sector": sector,
                "side": "sell",
                "exec_type": "sell_now",
                "exec_label": "🔴 立即卖出",
                "action": "立即全清（逻辑破损/排雷）",
                "suggested_qty": sq,
                "lot_note": lnote,
                "do_now": do_now,
                "upper_trigger": "",
                "lower_stop": "",
                "trigger_zone": do_now,
                "stop_line": f"基本面排雷（{thesis_label}）",
                "reason": f"红线排雷：{rf_txt}",
                "mv": h["mv"],
            })
        elif floor_breached and trend == "弱势承压":
            sq, lnote = valid_sell_qty(code, qty, 0.5)
            sell_verb = "全卖" if sq == qty else "卖出"
            actions.append({
                "priority": 1,
                "code": code,
                "name": h["name"],
                "board_label": h["board_label"],
                "sector": sector,
                "side": "sell",
                "exec_type": "sell_now",
                "exec_label": "🔴 立即卖出",
                "action": "立即全清（触15%地板）" if sq == qty else "立即减仓（触15%地板）",
                "suggested_qty": sq,
                "lot_note": lnote,
                "do_now": f"已触15%硬地板，开盘/现价 {last:.2f} 直接{sell_verb} {sq:,} 股",
                "upper_trigger": "",
                "lower_stop": "",
                "trigger_zone": f"不用等！开盘/现价 {last:.2f} 附近直接{sell_verb} {sq:,} 股降仓",
                "stop_line": f"已破20日低 {low20_ref:.2f}" if broke_low20 else stop_line_normal,
                "reason": f"权益跌破 {limits.max_further_drawdown:.0%} 地板线且走势弱于双均线",
                "mv": h["mv"],
            })
        elif effective_tier == "legacy_deep" and broke_low20:
            is_weak_reduce = need_reduce and code in weak_legs
            frac = 1.0 if is_weak_reduce else 0.5
            sq, lnote = valid_sell_qty(code, qty, frac)
            sell_verb = "全卖" if sq == qty else "卖出"
            defer_hit_stop = bool(defer_hard_stop and last <= defer_hard_stop)
            defer_expired = bool(defer_until and as_of_date >= defer_until)

            if defer_hit_stop or defer_expired:
                why_tag = f"跌破暂缓硬底({defer_hard_stop:.2f})" if defer_hit_stop else f"满10日暂缓超时({defer_until})"
                actions.append({
                    "priority": 1,
                    "code": code,
                    "name": h["name"],
                    "board_label": h["board_label"],
                    "sector": sector,
                    "side": "sell",
                    "exec_type": "sell_now",
                    "exec_label": "🔴 立即卖出",
                    "action": f"立即{'清仓' if sq == qty else '止损减仓'}（超卖暂缓结束）",
                    "suggested_qty": sq,
                    "lot_note": lnote,
                    "do_now": f"{why_tag}，开盘/现价 {last:.2f} 直接{sell_verb} {sq:,} 股",
                    "upper_trigger": "",
                    "lower_stop": "",
                    "trigger_zone": f"不用再等！{why_tag}，开盘/现价 {last:.2f} 直接{sell_verb} {sq:,} 股",
                    "stop_line": f"已触发 {why_tag}",
                    "reason": f"深套旧仓超卖暂缓未反抽至MA10({ma10:.2f})且{why_tag}",
                    "mv": h["mv"],
                })
            elif rsi14 < 30.0:
                eff_defer_stop = defer_hard_stop if defer_hard_stop else round(max(0.01, last - 1.0 * atr20), 2)
                eff_defer_until = defer_until if defer_until else _add_business_days(as_of_date, 10)
                upper_trig = f"反抽到 {ma10:.2f}（MA10）挂限价卖 {sq:,} 股"
                lower_stp = f"跌破 {eff_defer_stop:.2f}（-1×ATR硬底）或满10日({eff_defer_until})立刻止损卖 {sq:,} 股"
                actions.append({
                    "priority": 2,
                    "code": code,
                    "name": h["name"],
                    "board_label": h["board_label"],
                    "sector": sector,
                    "side": "sell",
                    "exec_type": "sell_conditional",
                    "exec_label": "🟠 设条件卖单",
                    "action": "超卖暂缓·设双向条件卖单",
                    "suggested_qty": sq,
                    "lot_note": lnote,
                    "defer_until": eff_defer_until,
                    "defer_hard_stop": eff_defer_stop,
                    "do_now": f"现价 {last:.2f} 已深跌超卖(RSI={rsi14:.1f}<30)，先不市价割！涨到 {ma10:.2f}(MA10) 挂卖 {sq:,} 股，跌破 {eff_defer_stop:.2f} 立刻止损（最晚 {eff_defer_until}）",
                    "upper_trigger": upper_trig,
                    "lower_stop": lower_stp,
                    "trigger_zone": f"先不市价割｜↗️ 涨到 {ma10:.2f} 挂卖 {sq:,} 股｜↘️ 跌破 {eff_defer_stop:.2f} 止损（截止 {eff_defer_until}）",
                    "stop_line": f"暂缓硬底 {eff_defer_stop:.2f}(-1×ATR) / 截止 {eff_defer_until}",
                    "reason": f"深套旧仓破20日低({low20_ref:.2f})但 RSI={rsi14:.1f}<30 超卖，防割在针尖（若出重大利空取消暂缓）",
                    "mv": h["mv"],
                })
            else:
                if code in weak_legs:
                    partner = weak_legs[code]
                    reason = f"已跌破20日低({low20_ref:.2f})且RSI={rsi14:.1f}未超卖，并与 {partner['name']}({partner['code']}) 同板块冗余"
                else:
                    reason = f"现价 {last:.2f} 已跌破20日低点({low20_ref:.2f})且RSI={rsi14:.1f}≥30，实证等反弹为负期望"
                actions.append({
                    "priority": 1,
                    "code": code,
                    "name": h["name"],
                    "board_label": h["board_label"],
                    "sector": sector,
                    "side": "sell",
                    "exec_type": "sell_now",
                    "exec_label": "🔴 立即卖出",
                    "action": "立即清仓（已破20日低）" if sq == qty else "立即止损减仓（已破20日低）",
                    "suggested_qty": sq,
                    "lot_note": lnote,
                    "do_now": f"现价 {last:.2f} 已破20日低({low20_ref:.2f})且非超卖(RSI={rsi14:.1f})，开盘/现价直接{sell_verb} {sq:,} 股",
                    "upper_trigger": "",
                    "lower_stop": "",
                    "trigger_zone": f"不用等反弹！现价 {last:.2f} 已跌破20日低 {low20_ref:.2f}，开盘/现价直接{sell_verb} {sq:,} 股",
                    "stop_line": f"已破20日低 {low20_ref:.2f}（参考2×ATR {stop_2atr:.2f}）",
                    "reason": reason,
                    "mv": h["mv"],
                })
        elif effective_tier in ("core", "swing") and broke_hard:
            frac = 0.5 if (effective_tier == "core" and regime == "legacy_deep") else 1.0
            sq, lnote = valid_sell_qty(code, qty, frac)
            sell_verb = "全卖" if sq == qty else "卖出"
            tier_name = "核心长线仓" if effective_tier == "core" else "趋势仓"
            actions.append({
                "priority": 1,
                "code": code,
                "name": h["name"],
                "board_label": h["board_label"],
                "sector": sector,
                "side": "sell",
                "exec_type": "sell_now",
                "exec_label": "🔴 立即卖出",
                "action": f"立即{'清仓' if sq == qty else '止损减仓'}（破{hard_stop_src}）",
                "suggested_qty": sq,
                "lot_note": lnote,
                "do_now": f"现价 {last:.2f} 已跌破锚定防线 {hard_stop:.2f}({hard_stop_src})，开盘/现价直接{sell_verb} {sq:,} 股",
                "upper_trigger": "",
                "lower_stop": "",
                "trigger_zone": f"不用等反弹！现价 {last:.2f} 已破锚定防线 {hard_stop:.2f}({hard_stop_src})，直接{sell_verb} {sq:,} 股",
                "stop_line": f"已破{hard_stop_src} {hard_stop:.2f}",
                "reason": f"{tier_name}触及锚定只升不降防线({hard_stop_src})，果断{'全清' if sq == qty else '减半'}保护本金/利润",
                "mv": h["mv"],
            })
        elif need_reduce and code in weak_legs and not (effective_tier == "core" and thesis_status == "strong"):
            partner = weak_legs[code]
            sq, lnote = valid_sell_qty(code, qty, 0.5)
            sell_verb = "全卖" if sq == qty else "卖出"
            reason = f"与 {partner['name']}({partner['code']}) 相关系数 {partner['corr']:.2f}，属同板块弱腿，按缩仓纪律退出"
            if ma20 > 0 and last >= ma20:
                actions.append({
                    "priority": 1,
                    "code": code,
                    "name": h["name"],
                    "board_label": h["board_label"],
                    "sector": sector,
                    "side": "sell",
                    "exec_type": "sell_now",
                    "exec_label": "🔴 立即卖出",
                    "action": "立即清仓（已到反抽卖点）" if sq == qty else "立即减仓（已到反抽卖点）",
                    "suggested_qty": sq,
                    "lot_note": lnote,
                    "do_now": f"现价 {last:.2f} 已站上 MA20({ma20:.2f})，开盘/现价直接{sell_verb} {sq:,} 股",
                    "upper_trigger": "",
                    "lower_stop": "",
                    "trigger_zone": f"已到卖点！开盘/现价 {last:.2f} 附近直接{sell_verb} {sq:,} 股",
                    "stop_line": stop_line_normal,
                    "reason": reason,
                    "mv": h["mv"],
                })
            else:
                sell_hi = max(ma20, ma60)
                rebound_s = f"{ma20:.2f}–{sell_hi:.2f}" if sell_hi > ma20 * 1.005 else f"{ma20:.2f}"
                rem_s = "（全清）" if sq == qty else f"（先卖一半，余 {qty - sq:,} 股）"
                if effective_tier == "legacy_deep" and rsi14 < 30.0:
                    eff_low = round(max(0.01, last - 1.0 * atr20), 2)
                    eff_low_lbl = "-1×ATR硬底"
                else:
                    eff_low = hard_stop if hard_stop > 0 else low20_ref
                    eff_low_lbl = hard_stop_src
                upper_trig = f"反抽到 {rebound_s}（MA20）附近挂限价卖 {sq:,} 股{rem_s}"
                lower_stp = f"跌破 {eff_low:.2f}（{eff_low_lbl}）立刻止损卖 {sq:,} 股"
                actions.append({
                    "priority": 2,
                    "code": code,
                    "name": h["name"],
                    "board_label": h["board_label"],
                    "sector": sector,
                    "side": "sell",
                    "exec_type": "sell_conditional",
                    "exec_label": "🟠 设条件卖单",
                    "action": "先不市价卖·设条件卖单",
                    "suggested_qty": sq,
                    "lot_note": lnote,
                    "do_now": f"现价 {last:.2f} 先不市价卖｜涨到 {ma20:.2f} 挂卖 {sq:,} 股，或跌破 {eff_low:.2f} 止损卖 {sq:,} 股",
                    "upper_trigger": upper_trig,
                    "lower_stop": lower_stp,
                    "trigger_zone": f"现价 {last:.2f} 先不市价卖｜↗️ 涨到 {rebound_s} 挂卖 {sq:,} 股｜↘️ 跌破 {eff_low:.2f} 止损卖 {sq:,} 股",
                    "stop_line": stop_line_normal,
                    "reason": reason,
                    "mv": h["mv"],
                })
        elif effective_tier in ("core", "swing") and not tp1_done and tp1_price > 0 and last >= tp1_price:
            sq, lnote = valid_sell_qty(code, qty, 0.5)
            be_px = round(cost * 1.005, 2) if cost > 0 else hard_stop
            actions.append({
                "priority": 2,
                "code": code,
                "name": h["name"],
                "board_label": h["board_label"],
                "sector": sector,
                "side": "sell",
                "exec_type": "sell_conditional",
                "exec_label": "🟠 设条件卖单",
                "action": "达2R目标·减半止盈保本",
                "suggested_qty": sq,
                "lot_note": lnote,
                "do_now": f"现价 {last:.2f} 已达2R止盈位({tp1_price:.2f})，先卖出 {sq:,} 股落袋，余仓止损上移保本 {be_px:.2f}",
                "upper_trigger": f"现价/冲高 {tp1_price:.2f} 以上先卖 {sq:,} 股止盈",
                "lower_stop": f"余仓条件止损上移至保本线 {be_px:.2f}",
                "trigger_zone": f"↗️ 现价/冲高 {tp1_price:.2f} 先卖 {sq:,} 股｜↘️ 余仓止损移至保本 {be_px:.2f}",
                "stop_line": f"保本线 {be_px:.2f} / 当前防线 {hard_stop:.2f}({hard_stop_src})",
                "reason": "达 2R 盈利目标（全双创实证 X7 最低回撤纪律），先锁一半利润",
                "mv": h["mv"],
            })
        elif effective_tier == "core" and broke_low20 and not broke_hard:
            do_now = f"今日不用买卖（持有 {qty:,} 股）｜虽跌破20日低({low20_ref:.2f})但基本面未证伪({thesis_label})，守60日结构防线 {hard_stop:.2f}({hard_stop_src})"
            actions.append({
                "priority": 3,
                "code": code,
                "name": h["name"],
                "board_label": h["board_label"],
                "sector": sector,
                "side": "hold",
                "exec_type": "hold",
                "exec_label": "⚪ 暂不动",
                "action": "暂不动·核心仓守60日结构线",
                "suggested_qty": 0,
                "lot_note": f"核心仓宽防线 {hard_stop:.2f}（防短期洗盘，破线或逻辑证伪才退出）",
                "do_now": do_now,
                "upper_trigger": "",
                "lower_stop": "",
                "trigger_zone": do_now,
                "stop_line": stop_line_normal,
                "reason": f"核心长线逻辑未破({thesis_label})，放宽至 60 日结构线防短期洗盘；若出现公告/财报红线仍立即退出",
                "mv": h["mv"],
            })
        elif trend == "趋势走强":
            tp_note = f"，冲高 {tp1_price:.2f}(2R) 减半保本" if (effective_tier in ("core", "swing") and not tp1_done and tp1_price > last) else ""
            f_note = f" · {thesis_label}" if thesis_status != "unverified" else ""
            do_now = f"今日不用买卖（持有 {qty:,} 股）｜APP挂条件止损 {hard_stop:.2f}({hard_stop_src}){tp_note}"
            actions.append({
                "priority": 3,
                "code": code,
                "name": h["name"],
                "board_label": h["board_label"],
                "sector": sector,
                "side": "hold",
                "exec_type": "hold",
                "exec_label": "⚪ 暂不动",
                "action": "暂不动·继续持有",
                "suggested_qty": 0,
                "lot_note": f"暂全持 {qty:,} 股（锚定防线 {hard_stop:.2f} 只升不降）",
                "do_now": do_now,
                "upper_trigger": "",
                "lower_stop": "",
                "trigger_zone": do_now,
                "stop_line": stop_line_normal,
                "reason": f"同时站上 MA20 与 MA60，按锚定防线持有不猜顶{f_note}",
                "mv": h["mv"],
            })
        elif trend == "反弹修复":
            extra_sec = f"；{sector}板块持2只，后续择强留一" if sec_counts[sector] >= 2 else ""
            partner_note = "；冗余对相对较强腿" if code in keep_partners else ""
            do_now = f"今日不用买卖（持有 {qty:,} 股）｜收盘不破 MA20({ma20:.2f}) 继续拿着，APP挂硬防线 {hard_stop:.2f}({hard_stop_src})"
            actions.append({
                "priority": 3,
                "code": code,
                "name": h["name"],
                "board_label": h["board_label"],
                "sector": sector,
                "side": "hold",
                "exec_type": "hold",
                "exec_label": "⚪ 暂不动",
                "action": "暂不动·守MA20",
                "suggested_qty": 0,
                "lot_note": f"暂持 {qty:,} 股",
                "do_now": do_now,
                "upper_trigger": "",
                "lower_stop": "",
                "trigger_zone": do_now,
                "stop_line": f"{ma20:.2f}(MA20) / {hard_stop:.2f}({hard_stop_src})",
                "reason": f"已收复 MA20 但未越 MA60（{ma60:.2f}）{partner_note}{extra_sec}",
                "mv": h["mv"],
            })
        else:
            cut_q, cut_note = valid_sell_qty(code, qty, 1.0 if effective_tier in ("core", "swing") else 0.50)
            do_now = f"今日不用买卖（持有 {qty:,} 股）｜APP挂止损 {hard_stop:.2f}({hard_stop_src})，跌破减/清 {cut_q:,} 股"
            actions.append({
                "priority": 3,
                "code": code,
                "name": h["name"],
                "board_label": h["board_label"],
                "sector": sector,
                "side": "hold",
                "exec_type": "hold",
                "exec_label": "⚪ 暂不动",
                "action": "暂不动·盯紧止损",
                "suggested_qty": 0,
                "lot_note": f"暂持 {qty:,} 股（若破位至少处理 {cut_q:,} 股：{cut_note}）",
                "do_now": do_now,
                "upper_trigger": "",
                "lower_stop": "",
                "trigger_zone": do_now,
                "stop_line": stop_line_normal,
                "reason": "虽暂作板块保留腿，但仍低于双均线，不可再扛深跌",
                "mv": h["mv"],
            })

    for w in watch:
        code = w["code"]
        sector = str(w.get("sector") or "").strip()
        w_init_stop = float(w.get("init_stop") or w.get("stop_2atr") or 0.0)
        w_target = float(w.get("target_2r") or w.get("target_1_5r") or 0.0)
        chase_atr = float(w.get("chase_atr") or 0.0)
        risk_scale = float(w.get("risk_scale") or 1.0)
        theo_qty, theo_reason = size_personal_buy(
            code=code,
            entry=round(float(w["last"]), 2),
            stop=w_init_stop,
            target=w_target,
            equity=equity,
            cash=cash,
            equity_floor=equity_floor,
            open_positions=0,
            limits=limits,
            name=w["name"],
            prev_close=float(w["preclose"]),
            risk_scale=risk_scale,
        )
        raw_reason = str(w.get("sizing_reason") or "")
        if (not limits.block_buy_at_max_positions) and "target cap" in raw_reason:
            eff_qty = theo_qty
            eff_decision = "APPROVED" if theo_qty > 0 else "REJECTED"
            eff_reason = theo_reason
        else:
            eff_qty = int(w.get("sizing_qty") or 0)
            eff_decision = str(w.get("sizing_decision") or "")
            eff_reason = raw_reason

        w_thesis_status = str(w.get("thesis_status") or "unverified")
        w_thesis_label = str(w.get("thesis_label") or "⚪ 待拉取")
        w_fund_score = w.get("fund_score")
        w_red_flags = list(w.get("red_flags") or [])
        w_unlock = w.get("urgent_unlock") if isinstance(w.get("urgent_unlock"), dict) else None
        w_scale_reasons = list(w.get("risk_scale_reasons") or [])

        if floor_breached:
            do_now = f"今日不买｜总权益已触及 {limits.max_further_drawdown:.0%} 硬地板（¥{equity_floor:,.0f}），暂停一切新开仓"
            actions.append({
                "priority": 4,
                "code": code,
                "name": w["name"],
                "board_label": w["board_label"],
                "sector": sector,
                "side": "watch",
                "exec_type": "watch",
                "exec_label": "⏸ 暂不买",
                "action": "暂不买（触15%硬地板）",
                "suggested_qty": 0,
                "lot_note": "已触及回撤地板熔断，严禁新开仓",
                "do_now": do_now,
                "upper_trigger": "",
                "lower_stop": "",
                "trigger_zone": do_now,
                "stop_line": f"{w_init_stop:.2f}(初始止损) → {w_target:.2f}(2R)",
                "reason": eff_reason,
                "mv": 0.0,
            })
        elif w_thesis_status == "broken":
            rf_txt = str(w_red_flags[0]) if w_red_flags else "触发基本面/合规红线"
            do_now = f"今日不买｜基本面/合规排雷拦截：{rf_txt[:42]}"
            actions.append({
                "priority": 4,
                "code": code,
                "name": w["name"],
                "board_label": w["board_label"],
                "sector": sector,
                "side": "watch",
                "exec_type": "watch",
                "exec_label": "⏸ 暂不买",
                "action": "暂不买（基本面/合规排雷拦截）",
                "suggested_qty": 0,
                "lot_note": f"排雷一票否决（{w_thesis_label}）",
                "do_now": do_now,
                "upper_trigger": "",
                "lower_stop": "",
                "trigger_zone": do_now,
                "stop_line": f"{w_init_stop:.2f}(初始止损) → {w_target:.2f}(2R)",
                "reason": rf_txt,
                "mv": 0.0,
            })
        elif w_unlock and int(w_unlock.get("days_left") or 999) <= 30:
            ul_txt = f"{w_unlock.get('free_date')}（{w_unlock.get('days_left')}天后）解禁占总股本 {float(w_unlock.get('total_ratio') or 0):.1%}/流通 {float(w_unlock.get('free_ratio') or 0):.1%}"
            do_now = f"今日不买｜临近大额限售解禁（{ul_txt}），等抛压落地后再评估"
            actions.append({
                "priority": 4,
                "code": code,
                "name": w["name"],
                "board_label": w["board_label"],
                "sector": sector,
                "side": "watch",
                "exec_type": "watch",
                "exec_label": "⏸ 暂不买",
                "action": "暂不买（临近大额限售解禁）",
                "suggested_qty": 0,
                "lot_note": "30天内大额解禁窗口回避",
                "do_now": do_now,
                "upper_trigger": "",
                "lower_stop": "",
                "trigger_zone": do_now,
                "stop_line": f"{w_init_stop:.2f}(初始止损) → {w_target:.2f}(2R)",
                "reason": ul_txt,
                "mv": 0.0,
            })
        elif limits.block_buy_at_max_positions and open_cnt >= limits.target_max_positions:
            do_now = f"今日不买｜需先缩仓至 ≤{limits.target_max_positions - 1} 只后再考虑"
            actions.append({
                "priority": 4,
                "code": code,
                "name": w["name"],
                "board_label": w["board_label"],
                "sector": sector,
                "side": "watch",
                "exec_type": "watch",
                "exec_label": "⏸ 暂不买",
                "action": "暂不买（持仓超上限）",
                "suggested_qty": 0,
                "lot_note": f"名额已满（{open_cnt} ≥ {limits.target_max_positions}）；待缩仓后按真止损距理论参考 ≤ {theo_qty:,} 股",
                "do_now": do_now,
                "upper_trigger": "",
                "lower_stop": "",
                "trigger_zone": do_now,
                "stop_line": f"{w_init_stop:.2f}(初始止损) → {w_target:.2f}(2R)",
                "reason": eff_reason,
                "mv": 0.0,
            })
        elif limits.max_per_sector >= 1 and sector in held_sectors:
            do_now = f"今日不买｜同板块（{sector}）已有持仓，遵守单板块限持 1 只"
            actions.append({
                "priority": 4,
                "code": code,
                "name": w["name"],
                "board_label": w["board_label"],
                "sector": sector,
                "side": "watch",
                "exec_type": "watch",
                "exec_label": "⏸ 暂不买",
                "action": "暂不买（同板块已有持仓）",
                "suggested_qty": 0,
                "lot_note": f"板块去重拦截（{sector}）",
                "do_now": do_now,
                "upper_trigger": "",
                "lower_stop": "",
                "trigger_zone": do_now,
                "stop_line": f"{w_init_stop:.2f}(初始止损) → {w_target:.2f}(2R)",
                "reason": f"同板块已有持仓，避免集中暴露（若要切换需先卖出原持仓）",
                "mv": 0.0,
            })
        elif w["trend_state"] != "趋势走强":
            do_now = f"今日不买｜等放量站稳 MA20({w['ma20']:.2f}) 与 MA60({w['ma60']:.2f})"
            actions.append({
                "priority": 4,
                "code": code,
                "name": w["name"],
                "board_label": w["board_label"],
                "sector": sector,
                "side": "watch",
                "exec_type": "watch",
                "exec_label": "⏸ 暂不买",
                "action": "暂不买（未站稳双均线）",
                "suggested_qty": 0,
                "lot_note": f"若站稳双均线可按真止损距核准 {eff_qty:,} 股" if eff_qty > 0 else eff_reason,
                "do_now": do_now,
                "upper_trigger": "",
                "lower_stop": "",
                "trigger_zone": do_now,
                "stop_line": f"{w_init_stop:.2f}(初始止损) → {w_target:.2f}(2R)",
                "reason": f"当前 {w['trend_state']}（60日年化波动 {w['vol60']:.1%}）",
                "mv": 0.0,
            })
        elif chase_atr > limits.max_chase_atr:
            do_now = f"今日不追高｜现价偏离MA20达 {chase_atr:.1f}×ATR(上限 {limits.max_chase_atr:.1f}×)，等回踩 {w['ma20']:.2f} 附近"
            actions.append({
                "priority": 4,
                "code": code,
                "name": w["name"],
                "board_label": w["board_label"],
                "sector": sector,
                "side": "watch",
                "exec_type": "watch",
                "exec_label": "⏸ 暂不买",
                "action": "暂不买（乖离过大，等回踩）",
                "suggested_qty": 0,
                "lot_note": f"极端防追高护栏（{chase_atr:.1f} > {limits.max_chase_atr:.1f} ATR）",
                "do_now": do_now,
                "upper_trigger": "",
                "lower_stop": "",
                "trigger_zone": do_now,
                "stop_line": f"{w_init_stop:.2f}(初始止损) → {w_target:.2f}(2R)",
                "reason": f"虽站上双均线，但短期乖离 {chase_atr:.1f}×ATR 过高，防追高站岗",
                "mv": 0.0,
            })
        elif eff_decision == "APPROVED":
            scale_why = "、".join(w_scale_reasons) if w_scale_reasons else "指数偏弱/回撤警戒"
            scale_note = f"（{scale_why}·已自动半仓）" if risk_scale < 1.0 else ""
            f_note = f" · {w_thesis_label}" + (f"({w_fund_score}分)" if w_fund_score is not None else "") if w_thesis_status != "unverified" else ""
            cap_note = f"；当前持仓 {open_cnt} 只高于精简目标 {limits.target_max_positions} 只（不拦买入，可同步逢高减冗余仓）" if open_cnt >= limits.target_max_positions else ""
            do_now = f"14:45 确认不破 MA20({w['ma20']:.2f}) 买 ≤{eff_qty:,} 股，成交即挂止损 {w_init_stop:.2f} / 2R 目标 {w_target:.2f}{scale_note}"
            rank_score = _strength_score(w) + ((float(w_fund_score) - 50.0) / 25.0 if w_fund_score is not None else 0.0)
            actions.append({
                "priority": 2,
                "code": code,
                "name": w["name"],
                "board_label": w["board_label"],
                "sector": sector,
                "side": "buy",
                "exec_type": "buy_conditional",
                "exec_label": "🟢 条件买入",
                "action": f"条件买入 ≤{eff_qty:,} 股",
                "suggested_qty": eff_qty,
                "lot_note": f"按真止损距核准 ≤ {eff_qty:,} 股{scale_note}",
                "do_now": do_now,
                "upper_trigger": "",
                "lower_stop": "",
                "trigger_zone": do_now,
                "stop_line": f"{w_init_stop:.2f}(初始止损)",
                "reason": f"通过全部8道买点硬门{f_note}，按真实止损距控风险{scale_note}{cap_note}",
                "mv": 0.0,
                "_score": rank_score,
            })
        else:
            do_now = f"今日不买｜{eff_reason}"
            actions.append({
                "priority": 4,
                "code": code,
                "name": w["name"],
                "board_label": w["board_label"],
                "sector": sector,
                "side": "watch",
                "exec_type": "watch",
                "exec_label": "⏸ 暂不买",
                "action": "暂不买（资金或风控未通过）",
                "suggested_qty": 0,
                "lot_note": eff_reason,
                "do_now": do_now,
                "upper_trigger": "",
                "lower_stop": "",
                "trigger_zone": do_now,
                "stop_line": f"{w_init_stop:.2f}(初始止损) → {w_target:.2f}(2R)",
                "reason": eff_reason,
                "mv": 0.0,
            })

    actions.sort(
        key=lambda x: (
            x["priority"],
            -float(x.get("_score") or 0.0) if x["exec_type"] == "buy_conditional" else -float(x.get("mv") or 0.0),
            x["code"],
        )
    )
    for x in actions:
        x.pop("_score", None)

    sell_now_list = [a for a in actions if a["exec_type"] == "sell_now"]
    sell_cond_list = [a for a in actions if a["exec_type"] == "sell_conditional"]
    buy_list = [a for a in actions if a["exec_type"] == "buy_conditional"]
    hold_list = [a for a in actions if a["exec_type"] == "hold"]

    hl_parts: list[str] = []
    if sell_now_list:
        names_s = "、".join(f"{a['name']} {a['suggested_qty']:,}股" for a in sell_now_list)
        hl_parts.append(f"🔴 立即卖出 {len(sell_now_list)} 只（{names_s}）")
    else:
        hl_parts.append("✅ 无需立即卖出")
    if sell_cond_list:
        names_c = "、".join(f"{a['name']} {a['suggested_qty']:,}股" for a in sell_cond_list)
        hl_parts.append(f"🟠 设条件卖单 {len(sell_cond_list)} 只（{names_c}）")
    if buy_list:
        hl_parts.append(f"🟢 条件买入 {len(buy_list)} 只（{'、'.join(a['name'] for a in buy_list)}）")
    else:
        hl_parts.append("今日不买新股")
    if hold_list:
        hl_parts.append(f"其余 {len(hold_list)} 只持仓暂不动")
    headline = " ｜ ".join(hl_parts)

    sold_map = {a["code"]: a["suggested_qty"] for a in actions if a["priority"] in (1, 2) and a["side"] == "sell" and a["suggested_qty"] > 0}
    cash_freed = round(sum(q * float(holdings_by_code[c]["last"]) for c, q in sold_map.items()), 2)
    after_cash = round(cash + cash_freed, 2)
    after_mv = round(float(acc.get("market_value") or 0.0) - cash_freed, 2)
    after_pos_ratio = round(after_mv / equity, 4) if equity > 0 else 0.0
    after_holdings = sum(1 for h in holdings if int(h["qty"]) - sold_map.get(h["code"], 0) > 0)
    after_risk = round(
        sum(
            ((int(h["qty"]) - sold_map.get(h["code"], 0)) / int(h["qty"])) * float(h["risk_to_2atr"])
            for h in holdings
            if int(h["qty"]) > 0
        ),
        2,
    )
    after_risk_pct = round(after_risk / equity, 4) if equity > 0 else 0.0

    contingencies = [
        f"【立即卖出执行】🔴 标记的标的不用等反弹，开盘/现价直接按参考股数卖出（挂买一或限价小幅让价确保成交）。",
        f"【条件卖单设置】🟠 标记的标的先不市价割，在券商 APP 设两头条件单：上沿挂限价卖单，下沿设破位止损卖出（任一先触发即撤另一边）。",
        f"【15% 硬地板熔断】若账户总权益盘中逼近或跌破 ¥{equity_floor:,.2f}，立即暂停一切新开仓，对所有 MA20 下方弱势持仓执行至少减半保护。",
    ]

    return {
        "for_date": next_date,
        "headline": headline,
        "summary": headline,
        "actions": [{k: v for k, v in a.items() if k != "mv"} for a in actions],
        "after_priority_1_2": {
            "reduced_count": len(sold_map),
            "cash_freed": cash_freed,
            "holdings_count": after_holdings,
            "cash": after_cash,
            "market_value": after_mv,
            "position_ratio": after_pos_ratio,
            "total_2atr_stop_risk": after_risk,
            "total_2atr_stop_risk_pct": after_risk_pct,
        },
        "contingencies": contingencies,
    }


def render_action_plan_md(rep: dict[str, Any]) -> str:
    acc = rep.get("account") or {}
    plan = rep.get("next_day_plan") or {}
    after = plan.get("after_priority_1_2") or {}
    lines = [
        str(rep.get("plan_md_title") or f"# 次日操作指导清单（{plan.get('for_date', '—')}）"),
        "",
        f"> 生成时间：{rep.get('generated_at')} ｜ 模式：{rep.get('mode')} ｜ **人工确认后在券商 APP 执行，本系统不自动下单**",
        "",
        f"- 账户权益：¥{acc.get('equity', 0):,.2f}（仓位 {acc.get('position_ratio', 0):.2%}，现金 ¥{acc.get('cash', 0):,.2f}）",
        f"- 15% 硬地板：¥{acc.get('equity_floor', 0):,.2f}（当前缓冲 ¥{acc.get('remaining_dd_budget', 0):,.2f}）",
        f"- **今日一句话结论**：{plan.get('headline') or plan.get('summary', '')}",
        "",
        "## 逐只操作清单（按执行紧迫度排序）",
        "",
        "| 指令 | 代码 | 名称 | 参考股数 | 现在怎么做（明确操作） | 防线/止损 | 依据 |",
        "|---|---|---|---:|---|---|---|",
    ]
    for a in plan.get("actions") or []:
        qty_s = f"{a['suggested_qty']:,}" if a.get("suggested_qty") else "0"
        lbl = a.get("exec_label") or f"P{a.get('priority', '')} {a.get('action', '')}"
        do_now = a.get("do_now") or a.get("trigger_zone") or ""
        lines.append(
            f"| {lbl} | {a['code']} | {a['name']} | {qty_s} | {do_now} | {a['stop_line']} | {a['reason']}（{a['lot_note']}） |"
        )
    lines.extend([
        "",
        "## 若完成 P1 + P2 减仓后的预期结构",
        f"- 持仓只数：{acc.get('holdings_count')} 只 → **{after.get('holdings_count')} 只**（回笼现金 ¥{after.get('cash_freed', 0):,.2f}）",
        f"- 现金 / 仓位：¥{acc.get('cash', 0):,.2f} ({acc.get('position_ratio', 0):.1%}) → **¥{after.get('cash', 0):,.2f} ({after.get('position_ratio', 0):.1%})**",
        f"- 2×ATR 同步止损总风险：¥{acc.get('total_2atr_stop_risk', 0):,.2f} ({acc.get('total_2atr_stop_risk_pct', 0):.2%}) → **¥{after.get('total_2atr_stop_risk', 0):,.2f} ({after.get('total_2atr_stop_risk_pct', 0):.2%})**",
        "",
        "## 执行说明",
    ])
    for c in plan.get("contingencies") or []:
        lines.append(f"- {c}")
    fund = rep.get("fundamentals")
    if isinstance(fund, dict):
        lines.extend([
            "",
            f"## 🏛️ 政策 · 产业趋势 · 公司基本面体检（更新于 {fund.get('updated_at') or '—'}）",
        ])
        if fund.get("macro_policy_summary"):
            ai_tag = f"（AI综合: {fund.get('ai_model')}）" if fund.get("ai_used") else "（官方结构化汇总）"
            lines.append(f"- **宏观/政策基调{ai_tag}**：{fund['macro_policy_summary']}")
        if fund.get("broken_codes"):
            lines.append(f"- **⚠️ 红线排雷标的**：{', '.join(fund['broken_codes'])}")
        for h in rep.get("holdings") or []:
            if h.get("thesis_status") and h.get("thesis_status") != "unverified":
                sc_s = f"{h['fund_score']}分" if h.get("fund_score") is not None else "—"
                rev_s = f"营收{h['rev_yoy']:+.1f}%" if h.get("rev_yoy") is not None else ""
                pe_s = f"PE_TTM {h['pe_ttm']:.1f}" if h.get("pe_ttm") is not None else ""
                meta = " · ".join(x for x in (sc_s, rev_s, pe_s, h.get("report_period") or "") if x)
                lines.append(f"- **持仓 {h['code']} {h['name']}**：{h.get('thesis_label')}（{meta}）")
    return "\n".join(lines) + "\n"


def _esc(v: Any, default: str = "—") -> str:
    return default if (v is None or v == "") else html.escape(str(v), quote=True)


def _money(v: Any, signed: bool = False) -> str:
    if v is None:
        return "—"
    n = float(v)
    sign = "+" if (signed and n > 0) else ("-" if n < 0 else "")
    return f"{sign}¥{abs(n):,.2f}"


def _pct(v: Any, signed: bool = False) -> str:
    if v is None:
        return "—"
    p = float(v) * 100.0
    return f"{'+' if (signed and p > 0) else ''}{p:.2f}%"


def _cls(v: Any) -> str:
    if v is None or v == 0:
        return "neu"
    return "up" if float(v) > 0 else "down"


_WORKBENCH_CSS = r"""
.wb-actions { display:none; flex-wrap:wrap; gap:8px; align-items:center; }
.wb-btn { cursor:pointer; border:1px solid var(--border); background:var(--panel2); color:var(--text); border-radius:6px; padding:6px 11px; font-size:12px; font-weight:600; display:inline-flex; align-items:center; gap:5px; }
.wb-btn:hover { border-color:#5b8def; color:#fff; }
.wb-btn.primary { background:#2563eb; border-color:#3b82f6; color:#fff; }
.wb-btn.primary:hover { background:#1d4ed8; }
.wb-btn.success { background:#16a34a; border-color:#22c55e; color:#fff; }
.wb-btn.success:hover { background:#15803d; }
.wb-btn.danger-xs { padding:2px 7px; font-size:11px; color:#ff8589; border-color:rgba(229,72,77,.4); }
.wb-btn:disabled { opacity:.55; cursor:wait; }
.wb-modal { position:fixed; inset:0; background:rgba(7,10,15,.82); backdrop-filter:blur(3px); z-index:999; display:none; align-items:flex-start; justify-content:center; overflow-y:auto; padding:24px 12px; }
.wb-modal.open { display:flex; }
.wb-shell { width:100%; max-width:1120px; background:var(--panel); border:1px solid var(--border); border-radius:10px; padding:18px; display:flex; flex-direction:column; gap:14px; }
.wb-top { display:flex; justify-content:space-between; align-items:center; gap:10px; border-bottom:1px solid var(--border); padding-bottom:10px; }
.wb-tabs { display:flex; gap:8px; flex-wrap:wrap; }
.wb-tab { cursor:pointer; padding:7px 14px; border-radius:6px; border:1px solid var(--border); background:var(--panel2); color:var(--muted); font-size:12px; font-weight:600; }
.wb-tab.active { background:#1f2f46; border-color:#5b8def; color:#fff; }
.wb-pane { display:none; flex-direction:column; gap:10px; }
.wb-pane.active { display:flex; }
.wb-drop { border:2px dashed #3a4a63; border-radius:8px; padding:20px 14px; text-align:center; background:var(--panel2); cursor:pointer; transition:border-color .15s, background .15s; }
.wb-drop.drag { border-color:#5b8def; background:rgba(91,141,239,.1); }
.wb-thumbs { display:flex; flex-wrap:wrap; gap:10px; }
.wb-thumb { position:relative; border:1px solid var(--border); border-radius:6px; padding:4px; background:#0b0f16; width:112px; }
.wb-thumb img { width:102px; height:86px; object-fit:cover; border-radius:4px; display:block; }
.wb-thumb button { position:absolute; top:-6px; right:-6px; width:20px; height:20px; border-radius:50%; border:1px solid var(--border); background:#1f2937; color:#fff; cursor:pointer; font-size:12px; line-height:18px; }
.wb-row { display:flex; flex-wrap:wrap; gap:10px; align-items:center; font-size:12px; }
.wb-input, .wb-textarea, .wb-select { background:#0d1117; border:1px solid var(--border); color:var(--text); border-radius:5px; padding:6px 8px; font-size:12px; }
.wb-input.code { width:78px; font-family:ui-monospace,monospace; }
.wb-input.num { width:88px; text-align:right; font-family:ui-monospace,monospace; }
.wb-textarea { width:100%; min-height:118px; font-family:ui-monospace,monospace; line-height:1.5; resize:vertical; }
.wb-note { padding:9px 12px; border-radius:6px; font-size:12px; border:1px solid var(--border); background:var(--panel2); }
.wb-note.warn { border-color:rgba(245,166,35,.55); background:rgba(245,166,35,.1); color:#ffd166; }
.wb-note.err { border-color:rgba(229,72,77,.6); background:rgba(229,72,77,.12); color:#ff9498; }
.wb-note.ok { border-color:rgba(48,164,108,.5); background:rgba(48,164,108,.1); color:#8de8b5; }
.wb-grid-card { background:var(--panel2); border:1px solid var(--border); border-radius:8px; padding:12px; display:flex; flex-direction:column; gap:10px; }
"""

_WORKBENCH_HTML = r"""
<datalist id="wb-sector-list">
  <option value="国产替代"><option value="半导体芯片"><option value="人工智能">
  <option value="光通信"><option value="新能源"><option value="航空装备">
  <option value="金融"><option value="消费"><option value="待分类">
</datalist>
<div class="wb-shell" id="wb-shell">
  __WORKBENCH_TOP__
  <div class="wb-tabs">
    <button type="button" class="wb-tab active" data-tab="screenshot" onclick="wbSwitchTab('screenshot')">📸 持仓截图识别（推荐）</button>
    <button type="button" class="wb-tab" data-tab="text" onclick="wbSwitchTab('text')">📋 粘贴文本 / 表格（免 Key）</button>
    <button type="button" class="wb-tab" data-tab="editor" onclick="wbSwitchTab('editor')">✏️ 手动增删与设置</button>
  </div>

  <div class="wb-pane active" id="wb-pane-screenshot">
    <div class="wb-drop" id="wb-dropzone" onclick="document.getElementById('wb-file-input').click()">
      <div><strong>点击选择、拖拽图片，或直接按 <kbd>Ctrl+V</kbd> / <kbd>⌘+V</kbd> 粘贴同花顺/券商「持仓」截图</strong></div>
      <div class="small muted" style="margin-top:4px;">支持同时上传 1～5 张翻页截图（自动合并去重、跳过 0 股历史清仓与非 A 股、按实时行情修正「成本/现价」顺序）</div>
      <input type="file" id="wb-file-input" accept="image/png,image/jpeg,image/webp" multiple style="display:none">
    </div>
    <div class="wb-thumbs" id="wb-thumbs"></div>
    <div class="wb-row">
      <label><input type="radio" name="wb-mode-img" value="replace" checked> 完整覆盖当前持仓（完整截屏推荐）</label>
      <label><input type="radio" name="wb-mode-img" value="merge"> 增量合并（仅更新截出来的股票）</label>
    </div>
    <div class="wb-row" id="wb-key-box">
      <span id="wb-env-key-badge" class="wb-note ok" style="display:none;padding:5px 10px;">✅ 服务端已配置 Gemini 视觉引擎（免填 Key，或右侧可选填临时 Key）</span>
      <label class="small muted" id="wb-key-label">Gemini API Key：</label>
      <input type="password" id="wb-api-key" class="wb-input" style="width:240px;" placeholder="AIza...（只在浏览器保留，绝不写入仓库）" autocomplete="off">
      <label class="small muted"><input type="checkbox" id="wb-remember-key" checked> 在本机浏览器记住</label>
      <a class="small" href="https://aistudio.google.com/apikey" target="_blank" rel="noopener">获取/查看 API Key ↗</a>
      <span class="small muted">（无 Key 可切「粘贴文本」免 Key 导入）</span>
    </div>
    <div class="wb-row">
      <button type="button" class="wb-btn primary" id="wb-parse-img-btn" onclick="wbParseScreenshots()">✨ 开始智能识别并按实盘校验</button>
      <span class="small muted" id="wb-img-status"></span>
    </div>
  </div>

  <div class="wb-pane" id="wb-pane-text">
    <div class="small muted">支持直接粘贴<strong>同花顺 / 券商 PC 端复制的持仓表格</strong>，或用中文逐行输入（代码/简称 + 成本 + 股数 + 可用现金，完全不需要 API Key）：</div>
    <textarea class="wb-textarea" id="wb-text-input" placeholder="示例 1（中文自然行）：
平安银行 11.50 5000股
300750 宁德时代 成本210 500股
可用资金 10万

示例 2（粘贴同花顺 PC 导出的持仓表格）：含 证券代码、证券名称、股票余额、成本价、现价、市值 列"></textarea>
    <div class="wb-row">
      <label><input type="radio" name="wb-mode-txt" value="replace" checked> 完整覆盖当前持仓</label>
      <label><input type="radio" name="wb-mode-txt" value="merge"> 增量合并</label>
      <button type="button" class="wb-btn primary" id="wb-parse-txt-btn" onclick="wbParseText()">⚡ 免 Key 立即解析并校验</button>
      <span class="small muted" id="wb-txt-status"></span>
    </div>
  </div>

  <div class="wb-pane" id="wb-pane-editor">
    <div class="wb-note ok">下方表格可直接增删改任意持仓、板块、可用现金、自选股与 15% 回撤基准；改完后点底部「确认保存并生成次日操作指导」即可生效。</div>
  </div>

  <div id="wb-alert-box" style="display:none;" class="wb-note"></div>

  <div class="wb-grid-card" id="wb-confirm-card">
    <div class="wb-row" style="justify-content:space-between;">
      <strong>待确认账户与持仓明细（保存前均可逐格修改）</strong>
      <span class="small muted" id="wb-count-badge">持仓 0 只 · 自选 0 只</span>
    </div>
    <div class="wb-row">
      <label>可用现金(¥)：<input type="number" step="0.01" min="0" id="wb-cash" class="wb-input num" style="width:118px;" value="0"></label>
      <label>最大再回撤(%)：<input type="number" step="1" min="1" max="50" id="wb-max-dd" class="wb-input num" style="width:66px;" value="15"></label>
      <label title="仅用于提示逐步精简同板块冗余持仓，不限制新买入机会">精简目标(只)：<input type="number" step="1" min="1" max="20" id="wb-max-pos" class="wb-input num" style="width:62px;" value="4"></label>
      <label class="small muted"><input type="checkbox" id="wb-refresh-hist"> 顺带强制刷新日线</label>
      <label class="small muted"><input type="checkbox" id="wb-reset-base"> 以本次总权益重设回撤基准</label>
    </div>
    <div class="wb-row">
      <label>企微 Webhook：<input type="password" id="wb-wecom-url" class="wb-input" style="width:300px;" placeholder="https://qyapi.weixin.qq.com/cgi-bin/webhook/send?key=..." autocomplete="off"></label>
      <span id="wb-wecom-badge" class="tag small muted"></span>
      <label class="small muted"><input type="checkbox" id="wb-wecom-auto"> 每次保存/刷新后自动推送操作指导到企微</label>
    </div>
    <div class="wb-row">
      <label class="small muted"><input type="checkbox" id="wb-mon-enabled"> 开启盘中行情+新闻自动监控</label>
      <label class="small muted" title="本地/Cloud Shell 后台轮询基础周期">本地巡检 <input type="number" min="1" max="240" step="1" id="wb-mon-interval" class="wb-input num" style="width:54px;" value="15"> 分</label>
      <label class="small muted"><input type="checkbox" id="wb-mon-alert-only" checked> 仅触发提醒/新消息时推送（免打扰）</label>
      <label class="small muted"><input type="checkbox" id="wb-mon-hours-only" checked> 仅A股交易时段(09:25-15:05)</label>
    </div>
    <div class="wb-row">
      <label class="small muted" title="止损破位、触地板、尾盘确认买卖、反抽卖窗、2R止盈等操作类提醒的推送间隔（0=关闭自动推送）">操作推送间隔 <input type="number" min="0" max="1440" step="1" id="wb-mon-action-interval" class="wb-input num" style="width:60px;" value="30"> 分</label>
      <label class="small muted" title="盘中急跌/崩盘、强势突破、自选走强等异动提醒的推送间隔（0=关闭自动推送）">异动推送间隔 <input type="number" min="0" max="1440" step="1" id="wb-mon-anomaly-interval" class="wb-input num" style="width:60px;" value="60"> 分</label>
      <label class="small muted" title="个股公告、利空/利好新闻资讯的汇总推送间隔（冷却期间新消息会缓冲不丢失；0=关闭新闻推送）">新闻推送间隔 <input type="number" min="0" max="1440" step="1" id="wb-mon-news-interval" class="wb-input num" style="width:60px;" value="60"> 分</label>
      <span class="small muted">（填 0 = 关闭该类自动推送）</span>
    </div>
    <div class="small muted" id="wb-mon-last-push"></div>
    <div class="small muted">💡 云端定时任务：交易日 08:50 盘前 / 15:35 收盘自动推「操作指导清单」；开盘时段 09:25–15:05 云端基础调度每 15 分钟唤醒一次，按上方「操作 / 异动 / 新闻」各自间隔独立节流（冷却期间新闻自动缓冲到下次推送窗口不丢失；若需比 15 分钟更细的云端频率可调整 Cloud Scheduler）。</div>

    <div class="tbl-wrap">
      <table>
        <thead>
          <tr><th>校验</th><th>代码(6位)</th><th>名称</th><th>板块分类</th><th title="核心长线使用60日结构宽防线（基本面证伪仍立即退出）；自动根据基本面强度与回撤判定">仓位分层</th><th class="num">持仓股数</th><th class="num">成本价</th><th class="num">实盘参考价</th><th>操作</th></tr>
        </thead>
        <tbody id="wb-holdings-tbody"></tbody>
      </table>
    </div>

    <div class="wb-row">
      <input type="text" id="wb-add-holding-q" class="wb-input" style="width:210px;" placeholder="新增持仓：输入代码或简称（如 平安银行）">
      <input type="text" id="wb-add-holding-sec" class="wb-input" list="wb-sector-list" style="width:120px;" placeholder="板块（可选）">
      <button type="button" class="wb-btn" onclick="wbResolveAndAdd('holding')">🔍 匹配加入持仓</button>
    </div>

    <div style="border-top:1px solid var(--border); padding-top:10px;">
      <div class="small muted" style="margin-bottom:6px;"><strong>重点自选观察（未持有）</strong></div>
      <div class="tbl-wrap">
        <table>
          <thead><tr><th>代码(6位)</th><th>名称</th><th>板块分类</th><th>实盘参考价</th><th>操作</th></tr></thead>
          <tbody id="wb-watchlist-tbody"></tbody>
        </table>
      </div>
      <div class="wb-row" style="margin-top:8px;">
        <input type="text" id="wb-add-watch-q" class="wb-input" style="width:210px;" placeholder="新增自选：输入代码或简称（如 600519）">
        <input type="text" id="wb-add-watch-sec" class="wb-input" list="wb-sector-list" style="width:120px;" placeholder="板块（可选）">
        <button type="button" class="wb-btn" onclick="wbResolveAndAdd('watch')">➕ 加入自选</button>
      </div>
    </div>

    <div class="wb-row" style="justify-content:flex-end; border-top:1px solid var(--border); padding-top:10px;">
      __CANCEL_BTN__
      <button type="button" class="wb-btn success" id="wb-save-btn" onclick="wbSaveDesk()">✅ 确认保存并生成次日操作指导</button>
    </div>
  </div>
</div>
"""

_WORKBENCH_JS = r"""
<script>
(function(){
  const WB_STANDALONE = __STANDALONE__;
  let wbState = { ui_write_enabled: false, has_env_gemini_key: __HAS_ENV_KEY__, config: null };
  let wbImages = [];
  let wbHoldings = [];
  let wbWatchlist = [];
  let wbExtraLimits = { risk_per_trade: 0.015, max_single_name: 0.30, block_buy_at_max_positions: false, max_per_sector: 1, max_chase_atr: 3.0, partial_tp_r: 2.0, min_reward: 1.5, allow_chinext: true, allow_star: true, allow_bse: false, allow_st: false };

  function esc(s) {
    return String(s == null ? '' : s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');
  }

  function showAlert(msg, kind) {
    const box = document.getElementById('wb-alert-box');
    if (!box) return;
    if (!msg) { box.style.display = 'none'; box.innerHTML = ''; return; }
    box.className = 'wb-note ' + (kind || 'warn');
    box.innerHTML = msg;
    box.style.display = 'block';
  }

  function loadStoredKey() {
    const inp = document.getElementById('wb-api-key');
    if (!inp) return;
    try {
      const saved = localStorage.getItem('ashare_desk_gemini_key');
      if (saved) inp.value = saved;
    } catch (_) {}
  }

  function persistKeyIfNeeded() {
    const inp = document.getElementById('wb-api-key');
    const chk = document.getElementById('wb-remember-key');
    if (!inp || !chk) return;
    try {
      if (chk.checked && inp.value.trim()) {
        localStorage.setItem('ashare_desk_gemini_key', inp.value.trim());
      } else if (!chk.checked) {
        localStorage.removeItem('ashare_desk_gemini_key');
      }
    } catch (_) {}
  }

  function renderThumbs() {
    const box = document.getElementById('wb-thumbs');
    if (!box) return;
    box.innerHTML = wbImages.map((im, i) => (
      `<div class="wb-thumb"><img src="${im.previewUrl}" alt="img"><button type="button" onclick="wbRemoveImg(${i})">×</button><div class="small muted" style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">${esc(im.name)}</div></div>`
    )).join('');
  }

  window.wbRemoveImg = function(idx) {
    wbImages.splice(idx, 1);
    renderThumbs();
  };

  function addImageFile(file) {
    if (!file || !file.type || !file.type.startsWith('image/')) return;
    if (wbImages.length >= 5) { showAlert('单次最多上传 5 张截图。', 'warn'); return; }
    const reader = new FileReader();
    reader.onload = function(ev) {
      const dataUrl = String(ev.target.result || '');
      const comma = dataUrl.indexOf(',');
      if (comma < 0) return;
      wbImages.push({
        name: file.name || ('pasted-' + (wbImages.length + 1) + '.png'),
        mime_type: file.type === 'image/jpg' ? 'image/jpeg' : file.type,
        data_base64: dataUrl.slice(comma + 1),
        previewUrl: dataUrl,
      });
      renderThumbs();
      showAlert('', 'ok');
    };
    reader.readAsDataURL(file);
  }

  function renderTables() {
    const hb = document.getElementById('wb-holdings-tbody');
    const wb = document.getElementById('wb-watchlist-tbody');
    if (hb) {
      hb.innerHTML = wbHoldings.map((h, i) => {
        const badge = h.warnings && h.warnings.length
          ? `<span class="tag warn-tag" title="${esc(h.warnings.join('；'))}">⚠️ ${esc(h.warnings[0])}</span>`
          : `<span class="tag" style="color:#8de8b5;border-color:rgba(48,164,108,.45)">✅ 正常</span>`;
        const refPx = h.live_price != null ? Number(h.live_price).toFixed(2) : (h.current_price != null ? Number(h.current_price).toFixed(2) : '—');
        const tierVal = (h.tier === 'core' || h.tier === 'swing') ? h.tier : 'auto';
        return `<tr>
          <td>${badge}</td>
          <td><input class="wb-input code" value="${esc(h.code)}" oninput="wbUpdateHolding(${i},'code',this.value)"></td>
          <td><input class="wb-input" style="width:92px;" value="${esc(h.name)}" oninput="wbUpdateHolding(${i},'name',this.value)"></td>
          <td><input class="wb-input" list="wb-sector-list" style="width:110px;" value="${esc(h.sector || '待分类')}" oninput="wbUpdateHolding(${i},'sector',this.value)"></td>
          <td><select class="wb-input" style="width:84px;" onchange="wbUpdateHolding(${i},'tier',this.value)"><option value="auto"${tierVal==='auto'?' selected':''}>自动</option><option value="core"${tierVal==='core'?' selected':''}>核心长线</option><option value="swing"${tierVal==='swing'?' selected':''}>波段趋势</option></select></td>
          <td class="num"><input type="number" min="1" step="1" class="wb-input num" value="${esc(h.qty)}" oninput="wbUpdateHolding(${i},'qty',Number(this.value))"></td>
          <td class="num"><input type="number" min="0.001" step="0.001" class="wb-input num" value="${esc(h.cost)}" oninput="wbUpdateHolding(${i},'cost',Number(this.value))"></td>
          <td class="num mono muted">${esc(refPx)}</td>
          <td><button type="button" class="wb-btn danger-xs" onclick="wbDelHolding(${i})">删</button></td>
        </tr>`;
      }).join('') || '<tr><td colspan="9" class="muted">暂无持仓（可通过上方截图识别、文本粘贴或下方搜索添加）</td></tr>';
    }
    if (wb) {
      wb.innerHTML = wbWatchlist.map((w, i) => {
        const refPx = w.live_price != null ? Number(w.live_price).toFixed(2) : '—';
        return `<tr>
          <td><input class="wb-input code" value="${esc(w.code)}" oninput="wbUpdateWatch(${i},'code',this.value)"></td>
          <td><input class="wb-input" style="width:96px;" value="${esc(w.name)}" oninput="wbUpdateWatch(${i},'name',this.value)"></td>
          <td><input class="wb-input" list="wb-sector-list" style="width:115px;" value="${esc(w.sector || '自选')}" oninput="wbUpdateWatch(${i},'sector',this.value)"></td>
          <td class="num mono muted">${esc(refPx)}</td>
          <td><button type="button" class="wb-btn danger-xs" onclick="wbDelWatch(${i})">删</button></td>
        </tr>`;
      }).join('') || '<tr><td colspan="5" class="muted">暂无自选股</td></tr>';
    }
    const cnt = document.getElementById('wb-count-badge');
    if (cnt) cnt.textContent = `持仓 ${wbHoldings.length} 只 · 自选 ${wbWatchlist.length} 只`;
  }

  window.wbUpdateHolding = function(i, k, v) { if (wbHoldings[i]) wbHoldings[i][k] = v; };
  window.wbDelHolding = function(i) { wbHoldings.splice(i, 1); renderTables(); };
  window.wbUpdateWatch = function(i, k, v) { if (wbWatchlist[i]) wbWatchlist[i][k] = v; };
  window.wbDelWatch = function(i) { wbWatchlist.splice(i, 1); renderTables(); };

  window.wbSwitchTab = function(tab) {
    document.querySelectorAll('.wb-tab').forEach(el => el.classList.toggle('active', el.dataset.tab === tab));
    document.querySelectorAll('.wb-pane').forEach(el => el.classList.toggle('active', el.id === 'wb-pane-' + tab));
  };

  function updateWecomBadge(hasHook) {
    const b = document.getElementById('wb-wecom-badge');
    if (!b) return;
    if (hasHook) {
      b.textContent = '✅ 已配置企微';
      b.style.color = '#8de8b5';
    } else {
      b.textContent = '⚠️ 未配置企微';
      b.style.color = '#f7b955';
    }
  }

  function populateFromConfig(cfg) {
    if (!cfg) return;
    wbHoldings = (cfg.holdings || []).map(h => ({ ...h, warnings: [] }));
    wbWatchlist = (cfg.watchlist || []).map(w => ({ ...w }));
    const lim = cfg.limits || {};
    wbExtraLimits = {
      risk_per_trade: lim.risk_per_trade != null ? lim.risk_per_trade : 0.015,
      max_single_name: lim.max_single_name != null ? lim.max_single_name : 0.30,
      block_buy_at_max_positions: Boolean(lim.block_buy_at_max_positions),
      max_per_sector: lim.max_per_sector != null ? lim.max_per_sector : 1,
      max_chase_atr: lim.max_chase_atr != null ? lim.max_chase_atr : 3.0,
      partial_tp_r: lim.partial_tp_r != null ? lim.partial_tp_r : 2.0,
      min_reward: lim.min_reward != null ? lim.min_reward : 1.5,
      allow_chinext: lim.allow_chinext !== false,
      allow_star: lim.allow_star !== false,
      allow_bse: Boolean(lim.allow_bse),
      allow_st: Boolean(lim.allow_st),
    };
    const cInp = document.getElementById('wb-cash');
    if (cInp) cInp.value = cfg.cash != null ? cfg.cash : 0;
    const ddInp = document.getElementById('wb-max-dd');
    if (ddInp && lim.max_further_drawdown != null) ddInp.value = Math.round(lim.max_further_drawdown * 100);
    const mpInp = document.getElementById('wb-max-pos');
    if (mpInp && lim.target_max_positions != null) mpInp.value = lim.target_max_positions;
    const nCfg = cfg.notify || {};
    const wUrl = document.getElementById('wb-wecom-url');
    if (wUrl) wUrl.value = nCfg.wecom_webhook || '';
    const wAuto = document.getElementById('wb-wecom-auto');
    if (wAuto) wAuto.checked = Boolean(nCfg.auto_push);
    updateWecomBadge(Boolean(nCfg.wecom_webhook || wbState.has_wecom_webhook));
    const mCfg = cfg.monitor || wbState.monitor_config || {};
    const mEn = document.getElementById('wb-mon-enabled');
    if (mEn) mEn.checked = Boolean(mCfg.enabled);
    const mInt = document.getElementById('wb-mon-interval');
    if (mInt) mInt.value = mCfg.interval_minutes != null ? mCfg.interval_minutes : 15;
    const mAct = document.getElementById('wb-mon-action-interval');
    if (mAct) mAct.value = mCfg.action_interval_minutes != null ? mCfg.action_interval_minutes : 30;
    const mAno = document.getElementById('wb-mon-anomaly-interval');
    if (mAno) mAno.value = mCfg.anomaly_interval_minutes != null ? mCfg.anomaly_interval_minutes : 60;
    const mNews = document.getElementById('wb-mon-news-interval');
    if (mNews) mNews.value = mCfg.news_interval_minutes != null ? mCfg.news_interval_minutes : 60;
    const mAo = document.getElementById('wb-mon-alert-only');
    if (mAo) mAo.checked = mCfg.only_on_alert !== false;
    const mHo = document.getElementById('wb-mon-hours-only');
    if (mHo) mHo.checked = mCfg.trading_hours_only !== false;
    renderMonitorLastPush();
    renderTables();
  }

  function _fmtHHMM(raw) {
    if (!raw || typeof raw !== 'string') return '—';
    return (raw.length >= 16 && (raw[10] === 'T' || raw[10] === ' ')) ? raw.slice(11, 16) : raw.slice(0, 16);
  }

  function renderMonitorLastPush() {
    const el = document.getElementById('wb-mon-last-push');
    if (!el) return;
    const lp = wbState.monitor_last_push || {};
    const lr = wbState.monitor_last_run_at || '';
    if (!lr && !lp.action && !lp.anomaly && !lp.news) {
      el.textContent = '';
      return;
    }
    el.textContent = `最近自动推送：操作 ${_fmtHHMM(lp.action)} · 异动 ${_fmtHHMM(lp.anomaly)} · 新闻 ${_fmtHHMM(lp.news)}${lr ? '（上次巡检 ' + _fmtHHMM(lr) + '）' : ''}`;
  }

  function applyParseResult(data) {
    wbHoldings = (data.holdings || []).map(h => ({ ...h }));
    if (Array.isArray(data.watchlist) && data.watchlist.length) {
      wbWatchlist = data.watchlist.map(w => ({ ...w }));
    }
    const cInp = document.getElementById('wb-cash');
    if (cInp && data.cash != null) cInp.value = data.cash;
    renderTables();

    const msgs = [];
    (data.warnings || []).forEach(w => msgs.push('⚠️ ' + esc(w)));
    (data.skipped || []).forEach(s => msgs.push(`ℹ️ 已过滤 ${esc(s.name || s.code)}：${esc(s.reason)}`));
    (data.notes || []).forEach(n => msgs.push('📝 ' + esc(n)));
    const headerMsg = `<strong>识别完成（${esc(data.engine || 'parser')}）：共 ${wbHoldings.length} 只有效持仓，可用资金 ¥${Number(data.cash || 0).toLocaleString()}</strong>`;
    showAlert(headerMsg + (msgs.length ? '<div style="margin-top:4px;">' + msgs.join('<br>') + '</div>' : ''), (data.warnings && data.warnings.length) ? 'warn' : 'ok');
    document.getElementById('wb-confirm-card')?.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  }

  window.wbOpenModal = function(tab) {
    const modal = document.getElementById('wb-modal');
    if (!modal) return;
    if (wbState.config && wbHoldings.length === 0 && wbWatchlist.length === 0) {
      populateFromConfig(wbState.config);
    }
    showAlert('', 'ok');
    modal.classList.add('open');
    wbSwitchTab(tab || 'screenshot');
  };

  window.wbCloseModal = function() {
    document.getElementById('wb-modal')?.classList.remove('open');
  };

  window.wbParseScreenshots = async function() {
    if (!wbImages.length) { showAlert('请先拖入、选择或 Ctrl+V 粘贴至少 1 张持仓截图。', 'err'); return; }
    persistKeyIfNeeded();
    const btn = document.getElementById('wb-parse-img-btn');
    const st = document.getElementById('wb-img-status');
    const mode = document.querySelector('input[name="wb-mode-img"]:checked')?.value || 'replace';
    const apiKey = (document.getElementById('wb-api-key')?.value || '').trim();
    btn.disabled = true; st.textContent = `正在上传并识别 ${wbImages.length} 张截图 + 按实盘校验...`;
    showAlert('', 'ok');
    try {
      const headers = { 'Content-Type': 'application/json' };
      if (apiKey) headers['X-Gemini-Api-Key'] = apiKey;
      const r = await fetch('/api/personal/parse-screenshot', {
        method: 'POST',
        headers,
        body: JSON.stringify({ images: wbImages.map(({name, mime_type, data_base64}) => ({name, mime_type, data_base64})), mode }),
      });
      const res = await r.json();
      if (!r.ok || !res.ok) throw new Error(res.error || '截图识别失败');
      applyParseResult(res);
      st.textContent = '识别完成，请在下方确认表复核后点击保存';
    } catch (e) {
      showAlert(esc(e.message || String(e)), 'err');
      st.textContent = '';
    } finally {
      btn.disabled = false;
    }
  };

  window.wbParseText = async function() {
    const txt = (document.getElementById('wb-text-input')?.value || '').trim();
    if (!txt) { showAlert('请先粘贴持仓文本或同花顺导出表格。', 'err'); return; }
    const btn = document.getElementById('wb-parse-txt-btn');
    const st = document.getElementById('wb-txt-status');
    const mode = document.querySelector('input[name="wb-mode-txt"]:checked')?.value || 'replace';
    btn.disabled = true; st.textContent = '正在解析代码并校验...';
    showAlert('', 'ok');
    try {
      const r = await fetch('/api/personal/parse-text', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text: txt, mode }),
      });
      const res = await r.json();
      if (!r.ok || !res.ok) throw new Error(res.error || '文本解析失败');
      applyParseResult(res);
      st.textContent = '解析完成，请在下方确认表复核后保存';
    } catch (e) {
      showAlert(esc(e.message || String(e)), 'err');
      st.textContent = '';
    } finally {
      btn.disabled = false;
    }
  };

  window.wbResolveAndAdd = async function(kind) {
    const qEl = document.getElementById(kind === 'holding' ? 'wb-add-holding-q' : 'wb-add-watch-q');
    const sEl = document.getElementById(kind === 'holding' ? 'wb-add-holding-sec' : 'wb-add-watch-sec');
    const q = (qEl?.value || '').trim();
    const sec = (sEl?.value || '').trim();
    if (!q) return;
    try {
      const r = await fetch('/api/personal/resolve?q=' + encodeURIComponent(q));
      const res = await r.json();
      if (!r.ok || !res.ok || !res.item || !res.item.code || res.item.board === 'unknown') {
        throw new Error((res.item && res.item.warning) || res.error || '未能匹配到沪深A股代码');
      }
      const it = res.item;
      if (kind === 'holding') {
        if (wbHoldings.some(h => h.code === it.code)) throw new Error(`${it.name}(${it.code}) 已在持仓表中`);
        const px = it.live_price || 10.0;
        wbHoldings.push({ code: it.code, name: it.name, sector: sec || '待分类', qty: it.board === 'star' ? 200 : 100, cost: px, live_price: it.live_price, warnings: ['请确认实际股数与成本'] });
      } else {
        if (wbWatchlist.some(w => w.code === it.code)) throw new Error(`${it.name}(${it.code}) 已在自选列表中`);
        wbWatchlist.push({ code: it.code, name: it.name, sector: sec || '自选', live_price: it.live_price });
      }
      qEl.value = '';
      if (it.warning) showAlert('⚠️ ' + esc(it.warning), 'warn');
      renderTables();
    } catch (e) {
      showAlert(esc(e.message || String(e)), 'err');
    }
  };

  window.wbSaveDesk = async function() {
    const btn = document.getElementById('wb-save-btn');
    const cash = Number(document.getElementById('wb-cash')?.value || 0);
    const maxDd = Number(document.getElementById('wb-max-dd')?.value || 15) / 100.0;
    const maxPos = Number(document.getElementById('wb-max-pos')?.value || 3);
    const refreshHist = Boolean(document.getElementById('wb-refresh-hist')?.checked);
    const resetBase = Boolean(document.getElementById('wb-reset-base')?.checked);
    const wecomUrl = (document.getElementById('wb-wecom-url')?.value || '').trim();
    const wecomAuto = Boolean(document.getElementById('wb-wecom-auto')?.checked);
    const monPrev = (wbState.config && wbState.config.monitor) || wbState.monitor_config || {};
    const _readIntZeroOk = (id, fallback) => {
      const el = document.getElementById(id);
      if (!el || String(el.value).trim() === '') return fallback;
      const n = Number(el.value);
      return Number.isFinite(n) ? Math.max(0, Math.round(n)) : fallback;
    };
    const monEnabled = Boolean(document.getElementById('wb-mon-enabled')?.checked);
    const monInterval = Number(document.getElementById('wb-mon-interval')?.value || monPrev.interval_minutes || 15);
    const monActionInt = _readIntZeroOk('wb-mon-action-interval', monPrev.action_interval_minutes != null ? monPrev.action_interval_minutes : 30);
    const monAnomalyInt = _readIntZeroOk('wb-mon-anomaly-interval', monPrev.anomaly_interval_minutes != null ? monPrev.anomaly_interval_minutes : 60);
    const monNewsInt = _readIntZeroOk('wb-mon-news-interval', monPrev.news_interval_minutes != null ? monPrev.news_interval_minutes : 60);
    const monAlertOnly = document.getElementById('wb-mon-alert-only') ? Boolean(document.getElementById('wb-mon-alert-only').checked) : (monPrev.only_on_alert !== false);
    const monHoursOnly = document.getElementById('wb-mon-hours-only') ? Boolean(document.getElementById('wb-mon-hours-only').checked) : (monPrev.trading_hours_only !== false);

    const payload = {
      config: {
        title: (wbState.config && wbState.config.title) || '聚焦板块与持仓风控盯盘台',
        cash,
        limits: { ...wbExtraLimits, max_further_drawdown: maxDd, target_max_positions: maxPos },
        holdings: wbHoldings.map(h => {
          const obj = { code: String(h.code || '').trim(), name: String(h.name || '').trim(), sector: String(h.sector || '未分类').trim(), qty: Number(h.qty), cost: Number(h.cost) };
          ['entry_date', 'regime', 'tier', 'thesis_note', 'invalidation_note', 'peak_price', 'initial_stop', 'tp1_done', 'defer_until', 'defer_hard_stop'].forEach(k => {
            if (h[k] != null && h[k] !== '') obj[k] = h[k];
          });
          return obj;
        }),
        watchlist: wbWatchlist.map(w => ({ code: String(w.code || '').trim(), name: String(w.name || '').trim(), sector: String(w.sector || '自选').trim() })),
        notify: { wecom_webhook: wecomUrl, auto_push: wecomAuto },
        monitor: {
          ...monPrev,
          enabled: monEnabled,
          interval_minutes: monInterval,
          action_interval_minutes: monActionInt,
          anomaly_interval_minutes: monAnomalyInt,
          news_interval_minutes: monNewsInt,
          only_on_alert: monAlertOnly,
          trading_hours_only: monHoursOnly,
          include_news: monNewsInt > 0,
        },
      },
      refresh_history: refreshHist,
      reset_baseline: resetBase,
    };
    btn.disabled = true;
    const prevTxt = btn.textContent;
    btn.textContent = '⏳ 正在拉取日线并重算次日操作指导...';
    showAlert('正在验证持仓、补齐个股日线并重算次日操作清单，首次添加新股票约需 5～15 秒...', 'ok');
    try {
      const r = await fetch('/api/personal/save', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      const res = await r.json();
      if (!r.ok || !res.ok) throw new Error(res.error || '保存失败');
      if (res.notify && res.notify.sent && res.notify.ok === false) {
        alert('持仓已保存，但企微自动推送失败：' + (res.notify.error || '未知错误'));
      }
      window.location.href = (res.redirect || '/my') + '?t=' + Date.now();
    } catch (e) {
      showAlert(esc(e.message || String(e)), 'err');
      btn.disabled = false;
      btn.textContent = prevTxt;
    }
  };

  window.wbRefreshNow = async function(btnEl) {
    if (btnEl) btnEl.disabled = true;
    try {
      const r = await fetch('/api/personal/refresh', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ refresh_history: false }),
      });
      const res = await r.json();
      if (!r.ok || !res.ok) throw new Error(res.error || '刷新失败');
      if (res.notify && res.notify.sent && res.notify.ok === false) {
        alert('行情已刷新，但企微自动推送失败：' + (res.notify.error || '未知错误'));
      }
      window.location.href = '/my?t=' + Date.now();
    } catch (e) {
      alert('刷新失败：' + (e.message || String(e)));
      if (btnEl) btnEl.disabled = false;
    }
  };

  window.wbPushWecom = async function(btnEl) {
    const oldTxt = btnEl ? btnEl.textContent : '';
    if (btnEl) { btnEl.disabled = true; btnEl.textContent = '⏳ 推送操作清单中...'; }
    try {
      const r = await fetch('/api/personal/notify', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({}),
      });
      const res = await r.json();
      if (!r.ok || !res.ok) throw new Error(res.error || '推送失败');
      if (btnEl) {
        btnEl.textContent = `✅ 已推清单 (${res.chunks || 1}段)`;
        setTimeout(() => { btnEl.textContent = oldTxt; btnEl.disabled = false; }, 2200);
      }
    } catch (e) {
      const msg = e.message || String(e);
      if (msg.includes('未配置企微 Webhook')) {
        wbOpenModal('editor');
        showAlert('请先在下方填写「企微 Webhook」地址（可顺带勾选自动推送）后点保存，再点「推操作清单到企微」。', 'warn');
      } else {
        alert('企微推送失败：' + msg);
      }
      if (btnEl) { btnEl.textContent = oldTxt; btnEl.disabled = false; }
    }
  };

  window.wbRunMonitor = async function(btnEl) {
    const oldTxt = btnEl ? btnEl.textContent : '';
    if (btnEl) { btnEl.disabled = true; btnEl.textContent = '⏳ 查异动+抓新闻中...'; }
    try {
      const r = await fetch('/api/personal/monitor', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ force: true, push: true }),
      });
      const res = await r.json();
      if (!r.ok || !res.ok) throw new Error(res.error || '监控失败');
      const aCnt = (res.alerts || []).length;
      const nCnt = (res.news || []).length;
      if (res.notify && !res.notify.sent && res.notify.reason && res.notify.reason.includes('未配置')) {
        wbOpenModal('editor');
        showAlert('请先填写「企微 Webhook」地址并保存，即可把实时行情与新闻提醒推到企微群。', 'warn');
      } else if (btnEl) {
        btnEl.textContent = `✅ 已推异动(${aCnt}提醒·${nCnt}新闻)`;
        setTimeout(() => { btnEl.textContent = oldTxt; btnEl.disabled = false; }, 2600);
        return;
      }
    } catch (e) {
      alert('实时监控执行失败：' + (e.message || String(e)));
    }
    if (btnEl) { btnEl.textContent = oldTxt; btnEl.disabled = false; }
  };

  window.wbRefreshFundamentals = async function(btnEl) {
    const oldTxt = btnEl ? btnEl.textContent : '';
    if (btnEl) { btnEl.disabled = true; btnEl.textContent = '⏳ 抓财报/研报/政策中...'; }
    try {
      const headers = { 'Content-Type': 'application/json' };
      try {
        const saved = localStorage.getItem('ashare_desk_gemini_key');
        if (saved && saved.trim()) headers['X-Gemini-Api-Key'] = saved.trim();
      } catch (_) {}
      const r = await fetch('/api/personal/refresh-fundamentals', {
        method: 'POST',
        headers,
        body: JSON.stringify({ use_ai: true }),
      });
      const res = await r.json();
      if (!r.ok || !res.ok) throw new Error(res.error || '刷新基本面/政策失败');
      window.location.href = '/my?t=' + Date.now();
    } catch (e) {
      alert('刷新基本面/政策失败：' + (e.message || String(e)));
      if (btnEl) { btnEl.textContent = oldTxt; btnEl.disabled = false; }
    }
  };

  window.wbCopyPlan = function(btnEl) {
    const el = document.getElementById('action-plan-md-data');
    if (!el) return;
    let md = '';
    try { md = JSON.parse(el.textContent || '""'); } catch (_) { md = el.textContent || ''; }
    if (!md) return;
    const done = () => {
      if (!btnEl) return;
      const old = btnEl.textContent;
      btnEl.textContent = '✅ 已复制清单';
      setTimeout(() => { btnEl.textContent = old; }, 1800);
    };
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(md).then(done).catch(() => {});
    } else {
      const ta = document.createElement('textarea');
      ta.value = md; document.body.appendChild(ta); ta.select();
      try { document.execCommand('copy'); done(); } catch (_) {}
      document.body.removeChild(ta);
    }
  };

  function bindEvents() {
    loadStoredKey();
    const inp = document.getElementById('wb-file-input');
    const dz = document.getElementById('wb-dropzone');
    if (inp) {
      inp.addEventListener('change', () => { Array.from(inp.files || []).forEach(addImageFile); inp.value = ''; });
    }
    if (dz) {
      dz.addEventListener('dragover', e => { e.preventDefault(); dz.classList.add('drag'); });
      dz.addEventListener('dragleave', () => dz.classList.remove('drag'));
      dz.addEventListener('drop', e => {
        e.preventDefault(); dz.classList.remove('drag');
        Array.from(e.dataTransfer?.files || []).forEach(addImageFile);
      });
    }
    document.addEventListener('paste', e => {
      const modalOpen = WB_STANDALONE || document.getElementById('wb-modal')?.classList.contains('open');
      if (!modalOpen) return;
      const items = e.clipboardData?.items || [];
      let foundImg = false;
      for (const it of items) {
        if (it.type && it.type.startsWith('image/')) {
          const f = it.getAsFile();
          if (f) { addImageFile(f); foundImg = true; }
        }
      }
      if (foundImg) { e.preventDefault(); wbSwitchTab('screenshot'); }
    });
    document.addEventListener('keydown', e => {
      if (e.key === 'Escape' && !WB_STANDALONE) wbCloseModal();
    });
  }

  async function init() {
    bindEvents();
    if (wbState.has_env_gemini_key) {
      const b = document.getElementById('wb-env-key-badge');
      if (b) b.style.display = 'inline-block';
    }
    try {
      const r = await fetch('/api/personal/state', { cache: 'no-store' });
      if (!r.ok) return;
      wbState = await r.json();
      if (wbState.ui_write_enabled) {
        const bar = document.getElementById('wb-toolbar');
        if (bar) bar.style.display = 'flex';
      }
      if (wbState.git_commit || wbState.vision_model) {
        const vb = document.getElementById('wb-ver-badge');
        if (vb) {
          const parts = [];
          if (wbState.git_commit) parts.push('代码 ' + wbState.git_commit);
          if (wbState.vision_model) parts.push(wbState.vision_model);
          vb.textContent = parts.join(' · ');
          vb.style.display = 'inline-block';
        }
      }
      if (wbState.auth_enabled) {
        const lo = document.getElementById('wb-logout-link');
        if (lo) lo.style.display = 'inline-flex';
      }
      updateWecomBadge(Boolean(wbState.has_wecom_webhook));
      if (wbState.has_env_gemini_key) {
        const b = document.getElementById('wb-env-key-badge');
        if (b) b.style.display = 'inline-block';
      }
      if (wbState.config) {
        populateFromConfig(wbState.config);
      } else {
        renderTables();
      }
    } catch (_) {}
  }

  init();
})();
</script>
"""


def _workbench_assets(standalone: bool = False, has_env_key: bool = False) -> tuple[str, str, str]:
    top = (
        '<div><strong style="font-size:15px;">导入或更新个人持仓与自选</strong></div>'
        '<div class="small muted">第1步：截图/文本导入 → 第2步：核对表格 → 第3步：保存生效</div>'
        if standalone
        else '<div><strong style="font-size:15px;">持仓截图更新与自选管理</strong></div>'
        '<button type="button" class="wb-btn" onclick="wbCloseModal()">关闭 ✕</button>'
    )
    top_wrap = f'<div class="wb-top">{top}</div>'
    cancel_btn = "" if standalone else '<button type="button" class="wb-btn" onclick="wbCloseModal()">取消</button>'
    body = _WORKBENCH_HTML.replace("__WORKBENCH_TOP__", top_wrap).replace("__CANCEL_BTN__", cancel_btn)
    js = _WORKBENCH_JS.replace("__STANDALONE__", "true" if standalone else "false").replace("__HAS_ENV_KEY__", "true" if has_env_key else "false")
    return _WORKBENCH_CSS, body, js


def render_setup_html(has_env_key: bool = False) -> str:
    """首次未配置 my_desk.json 时直接展示在 `/` 的零 JSON 引导建仓工作台。"""
    wb_css, wb_body, wb_js = _workbench_assets(standalone=True, has_env_key=has_env_key)
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>初始化您的 A 股交易台（免写 JSON）</title>
<style>
:root {{ --bg:#0d1117; --panel:#141a23; --panel2:#19212c; --border:#242d3c; --text:#e6edf5; --muted:#8b95a7; --up:#e5484d; --down:#30a46c; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; background:var(--bg); color:var(--text); font:13px/1.5 -apple-system,BlinkMacSystemFont,"PingFang SC","Microsoft YaHei",sans-serif; }}
.wrap {{ max-width:1160px; margin:0 auto; padding:18px 16px; display:flex; flex-direction:column; gap:14px; }}
header {{ background:var(--panel); border:1px solid var(--border); border-radius:10px; padding:16px; display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:10px; }}
h1 {{ margin:0; font-size:19px; }}
a {{ color:#8ab4f8; text-decoration:none; }} a:hover {{ text-decoration:underline; }}
.tbl-wrap {{ overflow-x:auto; }}
table {{ width:100%; border-collapse:collapse; font-size:12px; white-space:nowrap; }}
th, td {{ padding:6px 8px; border-bottom:1px solid var(--border); text-align:left; vertical-align:middle; }}
th {{ color:var(--muted); background:var(--panel2); }}
.num, th.num {{ text-align:right; }} .mono {{ font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace; }}
.muted {{ color:var(--muted); }} .small {{ font-size:11px; }}
.tag {{ display:inline-block; padding:1px 6px; border-radius:4px; font-size:11px; background:var(--panel2); border:1px solid var(--border); }}
.warn-tag {{ border-color:rgba(245,166,35,.5); color:#f7b955; }}
{wb_css}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>欢迎使用 A 股个人持仓风控与次日操作台</h1>
      <div class="small muted">无需手动编写 JSON、无需跑命令行：直接上传同花顺持仓截图或粘贴文本，即刻自动补齐日线并生成 15% 硬地板、2×ATR 止损线与次日操作指导清单。</div>
    </div>
    <div class="small muted"><span id="wb-ver-badge" class="tag mono muted" style="display:none;margin-right:8px;"></span><a href="/paper">查看通用纸面研究台 →</a></div>
  </header>
  {wb_body}
</div>
{wb_js}
</body>
</html>"""


def render_html(rep: dict[str, Any]) -> str:
    acc = rep.get("account") or {}
    lim = rep.get("limits") or {}
    indices = rep.get("indices") or {}
    holdings = rep.get("holdings") or []
    watch = rep.get("watchlist") or []
    sectors = rep.get("sectors") or []
    pairs = rep.get("redundant_pairs") or []
    plan = rep.get("next_day_plan") or {}
    after = plan.get("after_priority_1_2") or {}
    wb_css, wb_body, wb_js = _workbench_assets(standalone=False)
    action_md_json = json.dumps(render_action_plan_md(rep), ensure_ascii=False).replace("</", "<\\/")

    idx_cards = "".join(
        f"<div class='idx-item'><span>{_esc((indices.get(k) or {}).get('name', lbl))} "
        f"<span class='mono muted'>{_esc((indices.get(k) or {}).get('code', c))}</span></span>"
        f"<span class='mono {_cls((indices.get(k) or {}).get('chg_pct'))}'>"
        f"{(indices.get(k) or {}).get('price', '—')} {_pct((indices.get(k) or {}).get('chg_pct'), True)}</span></div>"
        for k, lbl, c in (("csi300", "沪深300", "000300"), ("chinext", "创业板指", "399006"), ("star50", "科创50", "000688"))
    )

    banner = (
        f"<div class='banner danger'>⛔ 触及 {lim.get('max_further_drawdown', 0.15):.0%} 回撤硬地板（¥{acc.get('equity_floor', 0):,.2f}），停止新开仓</div>"
        if acc.get("floor_breached")
        else f"<div class='banner ok'>🛡 15% 防火墙正常 · 距硬地板（{_money(acc.get('equity_floor'))}）尚余缓冲 {_money(acc.get('remaining_dd_budget'))} · 当前 2×ATR 同步止损总风险 {_money(acc.get('total_2atr_stop_risk'))}（{_pct(acc.get('total_2atr_stop_risk_pct'))}）</div>"
    )
    broken_holds = [r for r in holdings if r.get("thesis_status") == "broken"]
    if broken_holds:
        bh_names = "、".join(f"{r['name']}({r['code']})" for r in broken_holds)
        banner += f"\n  <div class='banner danger'>🚨 基本面/合规排雷警报：持仓 { _esc(bh_names) } 触发红线，已自动取消核心宽防线与超卖暂缓保护，请优先核实清仓</div>"

    fund_meta = rep.get("fundamentals") if isinstance(rep.get("fundamentals"), dict) else None
    all_rows_for_fund = list(holdings) + list(watch)
    fund_rows_html = []
    for r in all_rows_for_fund:
        st_lbl = str(r.get("thesis_label") or "⚪ 待拉取")
        st_cls = "p-now" if r.get("thesis_status") == "broken" else ("p-buy" if r.get("thesis_status") == "strong" else ("p-hold" if r.get("thesis_status") == "intact" else ("p-cond" if r.get("thesis_status") == "watch" else "p-watch")))
        fsc = f"{r['fund_score']}分" if r.get("fund_score") is not None else "—"
        pe_s = f"{float(r['pe_ttm']):.1f}" if r.get("pe_ttm") is not None else "—"
        fpe_s = f"{float(r['fwd_pe_next']):.1f}" if r.get("fwd_pe_next") is not None else "—"
        pb_s = f"{float(r['pb']):.2f}" if r.get("pb") is not None else "—"
        rev_s = f"{float(r['rev_yoy']):+.1f}%" if r.get("rev_yoy") is not None else "—"
        dnp_s = f"{float(r['deduct_np_yoy']):+.1f}%" if r.get("deduct_np_yoy") is not None else "—"
        roe_s = f"{float(r['roe']):.1f}%" if r.get("roe") is not None else "—"
        gm_s = f"{float(r['gross_margin']):.1f}%" if r.get("gross_margin") is not None else "—"
        rp_s = _esc(r.get("report_period") or "")
        ev_parts = []
        if r.get("red_flags"):
            ev_parts.append(f"<span class='up'>红线：{_esc('；'.join(r['red_flags'][:2]))}</span>")
        if r.get("watch_flags"):
            ev_parts.append(f"<span class='warn'>提示：{_esc('；'.join(r['watch_flags'][:2]))}</span>")
        if r.get("positives"):
            ev_parts.append(f"亮点：{_esc('；'.join(r['positives'][:2]))}")
        if r.get("one_line_thesis"):
            ev_parts.append(f"逻辑：{_esc(r['one_line_thesis'])}")
        if r.get("invalidation_watch"):
            ev_parts.append(f"盯防：{_esc(r['invalidation_watch'])}")
        ev_html = "<br>".join(ev_parts) if ev_parts else "<span class='muted'>点右上角「🧠 刷新基本面/政策」拉取最新财报、预告、解禁、公告与研报</span>"
        rep_cnt = int(r.get("report_count_90d") or 0)
        buy_rat = float(r.get("buy_ratio") or 0.0)
        cons_s = f"{rep_cnt}篇 · {buy_rat:.0%}买" if rep_cnt > 0 else "—"
        role_s = "持仓" if r in holdings else "自选"
        tier_map = {"core": "核心", "swing": "波段", "legacy_deep": "旧仓", "broken_exit": "排雷"}
        tier_tag = tier_map.get(str(r.get("effective_tier") or ""), "自选") if r in holdings else "自选"
        fund_rows_html.append(
            f"<tr><td class='mono'>{_esc(r['code'])}</td>"
            f"<td>{_esc(r['name'])}<div class='small muted'>{role_s}·{tier_tag}·{_esc(r.get('em_industry') or r.get('sector'))}</div></td>"
            f"<td><span class='tag {st_cls}'>{_esc(st_lbl)}</span><div class='small mono muted'>综合 {fsc}</div></td>"
            f"<td class='num mono'>{pe_s} / {fpe_s}<div class='small muted'>PB {pb_s}</div></td>"
            f"<td class='num mono'>{rev_s} / {dnp_s}<div class='small muted'>ROE {roe_s} · 毛利 {gm_s} · {rp_s}</div></td>"
            f"<td class='mono'>{cons_s}</td>"
            f"<td class='wrap-cell'>{ev_html}</td></tr>"
        )

    fund_links_html = ""
    macro_txt = "尚未拉取最新基本面/政策数据（点击右上角「🧠 刷新基本面/政策」即时抓取；云端交易日 15:35 收盘自动更新）"
    fund_updated_s = "未更新"
    if fund_meta:
        fund_updated_s = f"更新于 {fund_meta.get('updated_at') or '—'}" + (f" · AI综合({fund_meta.get('ai_model')})" if fund_meta.get("ai_used") else " · 官方结构化直出")
        if fund_meta.get("macro_policy_summary"):
            macro_txt = str(fund_meta["macro_policy_summary"])
        fl_items = []
        for ir in (fund_meta.get("industry_reports") or [])[:4]:
            title = _esc(ir.get("title") or "")
            url = str(ir.get("url") or "")
            meta_s = _esc(f"{ir.get('date', '')} {ir.get('industry', '')} {ir.get('org', '')}".strip())
            lnk = f"<a href='{_esc(url)}' target='_blank' rel='noopener noreferrer'>{title}</a>" if url.startswith("https://") else title
            fl_items.append(f"<li><span class='tag'>行业研报</span> {lnk} <span class='small muted'>({meta_s})</span></li>")
        for pf in (fund_meta.get("policy_flashes") or [])[:4]:
            fl_items.append(f"<li><span class='tag warn-tag'>政策快讯</span> {_esc(pf.get('title'))} <span class='small muted'>({_esc(pf.get('time'))})</span></li>")
        if fl_items:
            fund_links_html = "<ul>" + "".join(fl_items) + "</ul>"
    fund_panel_html = (
        f"<section class='panel'><h2>🏛️ 政策 · 产业趋势 · 公司基本面体检与排雷 <span class='small muted' style='font-weight:400;'>（{_esc(fund_updated_s)}）</span></h2>"
        f"<div class='preview-box'><span><strong>宏观与政策基调：</strong>{_esc(macro_txt)}</span></div>"
        f"<div class='tbl-wrap'><table><thead><tr>"
        f"<th>代码</th><th>名称 / 分层</th><th>逻辑判定 / 评分</th><th class='num'>PE_TTM / 远期PE</th>"
        f"<th class='num'>营收YoY / 扣非YoY</th><th>90日研报</th><th>关键证据 · 红线 · 盯防</th>"
        f"</tr></thead><tbody>{''.join(fund_rows_html)}</tbody></table></div>{fund_links_html}</section>"
    )

    def _pill_cls(a: dict[str, Any]) -> str:
        et = a.get("exec_type") or ""
        if et == "sell_now":
            return "p-now"
        if et == "sell_conditional":
            return "p-cond"
        if et == "buy_conditional":
            return "p-buy"
        if et == "hold":
            return "p-hold"
        if a.get("side") == "sell":
            return "p-now" if int(a.get("priority", 2)) == 1 else "p-cond"
        if a.get("side") == "buy":
            return "p-buy"
        if a.get("side") == "hold":
            return "p-hold"
        return "p-watch"

    def _exec_lbl(a: dict[str, Any]) -> str:
        return str(a.get("exec_label") or f"P{a.get('priority', '')} {a.get('action', '')}")

    plan_rows = "".join(
        f"<tr><td><span class='tag {_pill_cls(a)}'>{_esc(_exec_lbl(a))}</span></td>"
        f"<td class='mono'>{_esc(a['code'])}</td><td>{_esc(a['name'])}<div class='small muted'>{_esc(a['board_label'])}·{_esc(a['sector'])}</div></td>"
        f"<td class='num mono'>{a['suggested_qty']:,}<div class='small muted'>{_esc(a['lot_note'])}</div></td>"
        f"<td class='wrap-cell'><strong>{_esc(a.get('do_now') or a['trigger_zone'])}</strong></td>"
        f"<td class='mono wrap-cell'>{_esc(a['stop_line'])}</td>"
        f"<td class='muted wrap-cell'>{_esc(a['reason'])}</td></tr>"
        for a in (plan.get("actions") or [])
    )
    contingencies_li = "".join(f"<li>{_esc(c)}</li>" for c in (plan.get("contingencies") or []))

    sec_cards = "".join(
        f"<div class='card'><div class='card-k'>{_esc(s['sector'])} ({s['count']}只)</div>"
        f"<div class='card-v'>{_money(s['mv'])} <span class='small muted'>({_pct(s['weight_pct'])})</span></div>"
        f"<div class='card-sub {_cls(s['pnl'])}'>浮亏/盈 {_money(s['pnl'], True)} ({_pct(s['pnl_pct'], True)})</div></div>"
        for s in sectors
    )

    hold_rows = "".join(
        f"<tr><td class='mono'>{_esc(r['code'])}</td>"
        f"<td>{_esc(r['name'])}{('<div class=\"small warn\">' + _esc(r['odd_lot_note']) + '</div>') if r.get('odd_lot_note') else ''}</td>"
        f"<td><span class='tag'>{_esc(r['board_label'])}</span></td>"
        f"<td>{_esc(r['sector'])}</td>"
        f"<td class='num mono'>{r['qty']:,}</td>"
        f"<td class='num mono'>{r['cost']:.3f}</td>"
        f"<td class='num mono'>{r['last']:.2f}</td>"
        f"<td class='num mono'>{_money(r['mv'])}</td>"
        f"<td class='num mono'>{_pct(r['weight_pct'])}</td>"
        f"<td class='num mono {_cls(r['pnl'])}'>{_money(r['pnl'], True)}<div class='small'>{_pct(r['pnl_pct'], True)}</div></td>"
        f"<td class='num mono'>{float(r.get('hard_stop') or r['stop_2atr']):.2f}<div class='small muted'>{_esc(r.get('hard_stop_source') or '2×ATR')} · 风险 {_money(r['risk_to_2atr'])}</div></td>"
        f"<td class='num mono'>{r['ma20']:.2f} / {r['ma60']:.2f}<div class='small muted'>{_pct(r['vs_ma20_pct'], True)} / {_pct(r['vs_ma60_pct'], True)}</div></td>"
        f"<td class='num mono'>{float(r.get('rsi14') if r.get('rsi14') is not None else 50.0):.1f}<div class='small muted'>{'深套旧仓' if (r.get('regime') == 'legacy_deep' or (not r.get('regime') and float(r.get('pnl_pct') or 0.0) <= -0.20)) else ('核心长线' if r.get('effective_tier') == 'core' else '趋势仓')}</div></td>"
        f"<td><span class='tag'>{_esc(r['consolidation_tag'])}</span></td></tr>"
        for r in holdings
    )

    watch_rows = "".join(
        f"<tr><td class='mono'>{_esc(w['code'])}</td><td>{_esc(w['name'])}</td>"
        f"<td><span class='tag'>{_esc(w['board_label'])}</span></td><td>{_esc(w['sector'])}</td>"
        f"<td class='num mono'>{w['last']:.2f}</td>"
        f"<td class='num mono {_cls(w['day_chg_pct'])}'>{_pct(w['day_chg_pct'], True)}</td>"
        f"<td class='num mono'>{_pct(w['atr_pct'])} / {_pct(w['vol60'])}</td>"
        f"<td class='num mono'>{w['ma20']:.2f} / {w['ma60']:.2f}</td>"
        f"<td class='num mono'>{float(w.get('init_stop') or w['stop_2atr']):.2f} → {float(w.get('target_2r') or w['target_1_5r']):.2f}</td>"
        f"<td><span class='tag'>{_esc(w['trend_state'])}</span></td>"
        f"<td class='muted'>{_esc(w['sizing_reason'])} ({w['sizing_qty']}股){(' · 半仓降档' if float(w.get('risk_scale') or 1.0) < 1.0 else '')}</td></tr>"
        for w in watch
    )

    pair_rows = "".join(
        f"<tr><td class='mono'>{_esc(p['code_a'])} {_esc(p['name_a'])}</td>"
        f"<td class='mono'>{_esc(p['code_b'])} {_esc(p['name_b'])}</td>"
        f"<td>{_esc(p['sector_a'])} / {_esc(p['sector_b'])}</td>"
        f"<td class='num mono'>{p['corr']:.2f}</td>"
        f"<td class='num mono'>{p['overlap_days']}天</td>"
        f"<td>{'<span class=\"tag warn-tag\">双方同持冗余</span>' if p['both_held'] else '<span class=\"tag\">持仓-自选替代</span>'}</td></tr>"
        for p in pairs
    ) or "<tr><td colspan='6' class='empty'>暂无相关系数 ≥ 0.60 的组合对</td></tr>"

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{_esc(rep.get('title'))}</title>
<style>
:root {{ --bg:#0d1117; --panel:#141a23; --panel2:#19212c; --border:#242d3c; --text:#e6edf5; --muted:#8b95a7; --up:#e5484d; --down:#30a46c; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; background:var(--bg); color:var(--text); font:13px/1.5 -apple-system,BlinkMacSystemFont,"PingFang SC","Microsoft YaHei",sans-serif; }}
.wrap {{ max-width:1360px; margin:0 auto; padding:16px; display:flex; flex-direction:column; gap:14px; }}
header, .panel, .card {{ background:var(--panel); border:1px solid var(--border); border-radius:8px; padding:14px; }}
header {{ display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:10px; }}
h1 {{ margin:0; font-size:18px; }} h2 {{ margin:0 0 10px; font-size:14px; color:#cfd8e6; }}
a {{ color:#8ab4f8; text-decoration:none; }} a:hover {{ text-decoration:underline; }}
.cards {{ display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:10px; }}
.idx-bar {{ display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:10px; }}
.idx-item {{ background:var(--panel); border:1px solid var(--border); border-radius:8px; padding:10px 14px; display:flex; justify-content:space-between; font-weight:600; }}
.card-k {{ color:var(--muted); font-size:12px; }} .card-v {{ font-size:17px; font-weight:700; margin:4px 0; }} .card-sub {{ font-size:12px; }}
.banner {{ padding:10px 14px; border-radius:6px; font-weight:600; border:1px solid; }}
.banner.ok {{ background:rgba(48,164,108,.12); border-color:rgba(48,164,108,.45); color:#8de8b5; }}
.banner.danger {{ background:rgba(229,72,77,.15); border-color:rgba(229,72,77,.6); color:#ff8589; }}
.headline-box {{ background:rgba(245,166,35,.10); border:1px solid rgba(245,166,35,.45); border-radius:6px; padding:10px 12px; margin-bottom:10px; font-size:13px; color:#ffe3a3; line-height:1.55; }}
.preview-box {{ background:var(--panel2); border:1px solid var(--border); border-radius:6px; padding:10px 12px; margin-bottom:10px; display:flex; flex-wrap:wrap; gap:16px; font-size:12px; }}
.tbl-wrap {{ overflow-x:auto; }}
table {{ width:100%; border-collapse:collapse; font-size:12px; white-space:nowrap; }}
th, td {{ padding:7px 8px; border-bottom:1px solid var(--border); text-align:left; vertical-align:top; }}
th {{ color:var(--muted); background:var(--panel2); }}
.wrap-cell {{ white-space:normal; min-width:190px; max-width:340px; line-height:1.45; }}
.num, th.num {{ text-align:right; }} .mono {{ font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace; }}
.up {{ color:var(--up); }} .down {{ color:var(--down); }} .muted {{ color:var(--muted); }} .small {{ font-size:11px; }} .warn {{ color:#f5a623; }}
.tag {{ display:inline-block; padding:2px 7px; border-radius:4px; font-size:11px; background:var(--panel2); border:1px solid var(--border); font-weight:600; }}
.warn-tag {{ border-color:rgba(245,166,35,.5); color:#f7b955; }}
.p-now {{ background:rgba(229,72,77,.18); border-color:rgba(229,72,77,.7); color:#ff9699; }}
.p-cond {{ background:rgba(245,166,35,.15); border-color:rgba(245,166,35,.65); color:#ffd166; }}
.p-buy {{ background:rgba(48,164,108,.18); border-color:rgba(48,164,108,.65); color:#8de8b5; }}
.p-sell {{ border-color:rgba(245,166,35,.6); color:#ffd166; }}
.p-hold {{ border-color:rgba(91,141,239,.6); color:#8ab4f8; }}
.p-watch {{ border-color:var(--border); color:var(--muted); }}
ul {{ margin:8px 0 0; padding-left:18px; color:var(--muted); font-size:12px; }}
.head-right {{ display:flex; flex-direction:column; align-items:flex-end; gap:8px; }}
@media (max-width:900px) {{ .cards, .idx-bar {{ grid-template-columns:1fr; }} .head-right {{ align-items:flex-start; }} }}
{wb_css}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div><h1>{_esc(rep.get('title'))}</h1><div class="small muted">纯本地私有盯盘（.gitignore 隔离，不上传 GitHub） · <a href="/paper" title="全市场量化回测与模拟盘（仅在 MODE=both/paper 部署时启用）">查看通用纸面研究台</a></div></div>
    <div class="head-right">
      <div class="wb-row">
        <button type="button" class="wb-btn" onclick="wbCopyPlan(this)">📋 复制操作清单</button>
        <div class="wb-actions" id="wb-toolbar">
          <button type="button" class="wb-btn primary" onclick="wbOpenModal('screenshot')">📸 上传截图更新持仓</button>
          <button type="button" class="wb-btn" onclick="wbOpenModal('editor')">✏️ 编辑持仓 / 自选</button>
          <button type="button" class="wb-btn" onclick="wbRefreshNow(this)">🔄 刷新行情与清单</button>
          <button type="button" class="wb-btn" title="拉取东财最新F10财报、业绩预告、限售解禁、公告、机构研报与政策快讯（零Key可用；有Gemini Key时自动附加政策研判）" onclick="wbRefreshFundamentals(this)">🧠 刷新基本面/政策</button>
          <button type="button" class="wb-btn" title="立即将当前《操作指导清单》（P1/P2减仓、防守线、自选）推到企微，不含新闻；云端交易日08:50/15:35自动推" onclick="wbPushWecom(this)">📨 推操作清单到企微</button>
          <button type="button" class="wb-btn" title="立即现场抓实时行情+公告/新闻并强推预警卡片到企微；云端开盘时段(09:25-15:05)每15分钟自动巡检，有异动或新消息才推" onclick="wbRunMonitor(this)">📡 查盘中异动+新闻推企微</button>
          <a id="wb-logout-link" class="wb-btn" href="/logout" style="display:none;">🔒 退出</a>
        </div>
      </div>
      <div class="small muted mono"><span id="wb-ver-badge" class="tag mono muted" style="display:none;margin-right:6px;"></span>{_esc(rep.get('header_date_text') or f"下一交易日: {rep.get('next_trade_date')}")} · 模式: {_esc(rep.get('mode'))} · {_esc(rep.get('generated_at'))}</div>
    </div>
  </header>
  {banner}
  <section class="panel">
    <h2>{_esc(rep.get('plan_title') or f"次日操作指导清单（{plan.get('for_date')} 开盘前确认 · 人工在券商 APP 下单）")}</h2>
    <div class="headline-box">⚡ <strong>今日一句话结论：</strong>{_esc(plan.get('headline') or plan.get('summary'))}</div>
    <div class="preview-box">
      <span><strong>执行 P1+P2 后预演：</strong>持仓 {acc.get('holdings_count')} 只 → <strong>{after.get('holdings_count')} 只</strong></span>
      <span>回笼现金 <strong>{_money(after.get('cash_freed'))}</strong>（总现金 → <strong>{_money(after.get('cash'))}</strong>，仓位 → <strong>{_pct(after.get('position_ratio'))}</strong>）</span>
      <span>2×ATR 同步止损总风险：{_pct(acc.get('total_2atr_stop_risk_pct'))} → <strong>{_pct(after.get('total_2atr_stop_risk_pct'))}</strong></span>
    </div>
    <div class="tbl-wrap"><table><thead><tr>
      <th>指令</th><th>代码</th><th>名称 / 板块</th><th class="num">参考股数</th><th>现在怎么做（明确操作）</th><th>防线 / 止损</th><th>依据</th>
    </tr></thead><tbody>{plan_rows}</tbody></table></div>
    <ul>{contingencies_li}</ul>
  </section>
  {fund_panel_html}
  <section class="idx-bar">{idx_cards}</section>
  <section class="cards">
    <div class="card"><div class="card-k">当前总权益（含现金）</div><div class="card-v mono">{_money(acc.get('equity'))}</div><div class="card-sub muted">总成本 {_money(acc.get('total_cost'))}</div></div>
    <div class="card"><div class="card-k">持仓市值 / 仓位</div><div class="card-v mono">{_money(acc.get('market_value'))}</div><div class="card-sub muted">仓位 {_pct(acc.get('position_ratio'))} · 现金 {_money(acc.get('cash'))}</div></div>
    <div class="card"><div class="card-k">累计浮盈/浮亏</div><div class="card-v mono {_cls(acc.get('unrealized_pnl'))}">{_money(acc.get('unrealized_pnl'), True)}</div><div class="card-sub {_cls(acc.get('unrealized_pnl'))}">{_pct(acc.get('unrealized_pnl_pct'), True)}</div></div>
    <div class="card"><div class="card-k">15% 防火墙地板 / 目标持仓</div><div class="card-v mono">{_money(acc.get('equity_floor'))}</div><div class="card-sub muted">持仓 {acc.get('holdings_count')} 只 · 精简目标 ≤ {lim.get('target_max_positions')} 只（不限新买入）</div></div>
  </section>
  <section class="cards">{sec_cards}</section>
  <section class="panel"><h2>当前持仓体检与锚定防线</h2><div class="tbl-wrap"><table><thead><tr>
    <th>代码</th><th>名称</th><th>板块</th><th>方向</th><th class="num">股数</th><th class="num">成本</th>
    <th class="num">现价</th><th class="num">市值</th><th class="num">占权益</th><th class="num">浮亏/盈</th>
    <th class="num">锚定硬防线</th><th class="num">MA20 / MA60</th><th class="num">RSI14 / 制度</th><th>精简标签</th>
  </tr></thead><tbody>{hold_rows}</tbody></table></div></section>
  <section class="panel"><h2>重点自选观察（未持有）</h2><div class="tbl-wrap"><table><thead><tr>
    <th>代码</th><th>名称</th><th>板块</th><th>方向</th><th class="num">现价</th><th class="num">当日</th>
    <th class="num">ATR% / 年化波动</th><th class="num">MA20 / MA60</th><th class="num">初始止损 → 2R目标</th>
    <th>趋势</th><th>新开仓试算</th>
  </tr></thead><tbody>{watch_rows}</tbody></table></div></section>
  <section class="panel"><h2>同板块/高相关冗余对（相关系数 ≥ 0.60）</h2><div class="tbl-wrap"><table><thead><tr>
    <th>标的 A</th><th>标的 B</th><th>所属方向</th><th class="num">日收益相关</th><th class="num">重叠交易日</th><th>关系</th>
  </tr></thead><tbody>{pair_rows}</tbody></table></div></section>
</div>
<div class="wb-modal" id="wb-modal">{wb_body}</div>
<script type="application/json" id="action-plan-md-data">{action_md_json}</script>
{wb_js}
</body>
</html>"""


def main():
    ap = argparse.ArgumentParser(description="个人聚焦板块与持仓风控诊断（纯本地私有运行）")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG), help="个人持仓配置文件路径（默认 paper/state/my_desk.json）")
    ap.add_argument("--data-dir", default=str(DEFAULT_DATA))
    ap.add_argument("--reports-dir", default=str(DEFAULT_REPORTS))
    ap.add_argument("--offline", action="store_true", help="仅使用本地 data/daily CSV，不请求腾讯实时行情")
    ap.add_argument("--notify", action="store_true", help="生成操作指导后立即推送到企业微信 Webhook")
    ap.add_argument("--size", nargs=4, metavar=("CODE", "ENTRY", "STOP", "TARGET"), help="测算单笔新开仓建议股数")
    a = ap.parse_args()

    cfg_path = Path(a.config)
    if not cfg_path.exists():
        raise SystemExit(f"config not found: {cfg_path} (copy desk/my_desk.example.json to {cfg_path} first)")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    data_dir = Path(a.data_dir)
    rep_dir = Path(a.reports_dir)
    rep = analyze_personal(cfg, data_dir=data_dir, state_dir=cfg_path.parent, live=not a.offline)

    rep_dir.mkdir(parents=True, exist_ok=True)
    (rep_dir / "my_desk.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    (rep_dir / "my_action_plan.md").write_text(render_action_plan_md(rep), encoding="utf-8")
    (rep_dir / "my_dashboard.html").write_text(render_html(rep), encoding="utf-8")

    acc = rep["account"]
    plan = rep["next_day_plan"]
    print(
        f"Personal Desk [{rep['mode']}] | equity=¥{acc['equity']:,.2f} (mv=¥{acc['market_value']:,.2f}, cash=¥{acc['cash']:,.2f}) | "
        f"floor(15%)=¥{acc['equity_floor']:,.2f} | 2ATR_risk=¥{acc['total_2atr_stop_risk']:,.2f} ({acc['total_2atr_stop_risk_pct']:.1%}) | "
        f"next={plan['for_date']}"
    )
    print(f"Action Summary: {plan['summary']}")
    for act in plan["actions"]:
        if act["priority"] <= 3:
            q_txt = f"卖出 {act['suggested_qty']:,} 股" if act["side"] == "sell" else act["action"]
            print(f"  [P{act['priority']}] {act['code']} {act['name']} -> {q_txt} | {act['trigger_zone']} | 止损 {act['stop_line']}")

    if a.notify or os.environ.get("DESK_NOTIFY") == "1":
        from desk import notify as wecom_notify
        wh = str((cfg.get("notify") or {}).get("wecom_webhook") or "").strip()
        nres = wecom_notify.push_personal_plan(rep, webhook_url=wh)
        print(f"WeCom pushed: ok={nres.get('ok')} chunks={nres.get('chunks')} bytes={nres.get('bytes')} target={nres.get('target')}")

    if a.size:
        code, entry_s, stop_s, target_s = a.size
        lim = parse_limits(cfg.get("limits"))
        qty, why = size_personal_buy(
            code=code,
            entry=float(entry_s),
            stop=float(stop_s),
            target=float(target_s),
            equity=acc["equity"],
            cash=acc["cash"],
            equity_floor=acc["equity_floor"],
            open_positions=acc["holdings_count"],
            limits=lim,
        )
        print(f"Size check {code} entry={entry_s} stop={stop_s} target={target_s} -> {qty} 股 | {why}")


if __name__ == "__main__":
    main()
