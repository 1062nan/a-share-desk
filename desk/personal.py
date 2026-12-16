"""desk/personal.py — 精简自选 + 个人持仓风控盯盘引擎（纯代码计算，零 AI 调用）。

只读取本地 `.gitignore` 忽略的个人配置文件（默认 paper/state/my_desk.json），
计算实时浮亏、15% 最大再回撤硬地板、2xATR 止损风险、同板块高相关冗余对，
以及新开仓/加仓的纯代码风控试算。所有报告只写本地 reports/my_*，不进公开仓库。
"""
from __future__ import annotations

import argparse
from collections import Counter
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
    target_max_positions: int = 4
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
) -> tuple[int, str]:
    """纯代码计算个人账户新开仓股数。返回 (股数, 审批原因)。"""
    code = str(code).strip().zfill(6)
    if not (len(code) == 6 and code.isdigit()):
        return 0, "REJECT: bad code"
    if equity <= 0:
        return 0, "REJECT: non-positive equity"
    if equity <= equity_floor:
        return 0, f"REJECT: {limits.max_further_drawdown:.0%} drawdown floor breached"
    if open_positions >= limits.target_max_positions:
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

    cash_room = max(0.0, cash * (1.0 - limits.fee_buffer))
    qty_raw = min(
        limits.risk_per_trade * equity / risk,
        limits.max_single_name * equity / entry,
        cash_room / entry,
    )
    qty = ashare.lot_round(code, qty_raw)
    if qty <= 0:
        return 0, "REJECT: size below one board lot"
    return qty, "APPROVED"


def _load_stock_series(code: str, data_dir: Path, live_quote: dict[str, Any] | None = None) -> dict[str, Any]:
    f = data_dir / "daily" / f"{code}.csv"
    if not f.exists():
        raise FileNotFoundError(f"missing daily CSV for {code}: {f}")
    df = pd.read_csv(f, dtype={"date": str}).set_index("date")
    if df.empty:
        raise ValueError(f"empty daily CSV for {code}")

    csv_last_date = str(df.index[-1])
    csv_close = float(df["close"].iloc[-1])
    last = float(live_quote["price"]) if (live_quote and live_quote.get("price", 0) > 0) else csv_close
    preclose = float(live_quote["preclose"]) if (live_quote and live_quote.get("preclose", 0) > 0) else (
        float(df["close"].iloc[-2]) if len(df) >= 2 else csv_close
    )

    hi = df["high"].astype(float)
    lo = df["low"].astype(float)
    cl = df["close"].astype(float)
    tr = pd.concat([hi - lo, (hi - cl.shift()).abs(), (lo - cl.shift()).abs()], axis=1).max(axis=1)
    atr20 = float(tr.tail(20).mean()) if len(tr) else max(0.01, last * 0.03)
    if not (atr20 > 0) or math.isnan(atr20):
        atr20 = max(0.01, last * 0.03)

    adj = cl * df["hfq_factor"].astype(float)
    rets = adj.pct_change().dropna()
    vol60 = float(rets.tail(60).std() * math.sqrt(244)) if len(rets) >= 5 else 0.0
    ma20 = float(cl.tail(20).mean())
    ma60 = float(cl.tail(60).mean())
    low20 = float(lo.tail(20).min())
    high20 = float(hi.tail(20).max())
    dd_1y = float(last / (adj.tail(252).max() / float(df["hfq_factor"].iloc[-1])) - 1.0) if len(adj) else 0.0
    ret_5d = float(adj.iloc[-1] / adj.iloc[-6] - 1.0) if len(adj) >= 6 else None
    ret_20d = float(adj.iloc[-1] / adj.iloc[-21] - 1.0) if len(adj) >= 21 else None
    ret_60d = float(adj.iloc[-1] / adj.iloc[-61] - 1.0) if len(adj) >= 61 else None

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
        "ma20": round(ma20, 2),
        "ma60": round(ma60, 2),
        "vs_ma20_pct": round(last / ma20 - 1.0, 4) if ma20 > 0 else 0.0,
        "vs_ma60_pct": round(last / ma60 - 1.0, 4) if ma60 > 0 else 0.0,
        "low20": round(low20, 2),
        "high20": round(high20, 2),
        "dd_1y": round(dd_1y, 4),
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


def analyze_personal(cfg: dict[str, Any], data_dir: Path = DEFAULT_DATA, live: bool = True) -> dict[str, Any]:
    limits = parse_limits(cfg.get("limits"))
    cash = float(cfg.get("cash", 0.0))
    raw_holdings = [dict(h) for h in cfg.get("holdings") or []]
    raw_watch = [dict(w) for w in cfg.get("watchlist") or []]
    all_codes = sorted({str(x["code"]).zfill(6) for x in raw_holdings + raw_watch})

    live_quotes: dict[str, Any] = {}
    indices: dict[str, Any] = {}
    quote_ok = False
    if live and all_codes:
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
        risk_to_2atr = round(max(0.0, s["last"] - s["stop_2atr"]) * qty, 2)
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
            "risk_to_2atr": risk_to_2atr,
            "odd_lot_note": odd_lot_note,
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
        qty_chk, reason_chk = size_personal_buy(
            code=code,
            entry=round(s["last"], 2),
            stop=s["stop_2atr"],
            target=s["target_1_5r"],
            equity=equity,
            cash=cash,
            equity_floor=equity_floor,
            open_positions=len(holding_rows),
            limits=limits,
            name=name,
            prev_close=s["preclose"],
        )
        watch_rows.append({
            "code": code,
            "name": name,
            "board": ashare.board(code),
            "board_label": ashare.board_label(code),
            "sector": sector,
            "sizing_qty": qty_chk,
            "sizing_decision": "APPROVED" if qty_chk > 0 else "REJECTED",
            "sizing_reason": reason_chk,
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

    for row in holding_rows:
        tags: list[str] = []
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
    nxt_date = next_trading_date(data_dir, as_of_date)

    rep: dict[str, Any] = {
        "title": cfg.get("title") or "聚焦板块与持仓风控盯盘台",
        "generated_at": datetime.now(TZ).isoformat(timespec="seconds"),
        "as_of_date": as_of_date,
        "next_trade_date": nxt_date,
        "mode": "live_quotes" if quote_ok else "csv_close",
        "indices": indices,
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
            "holdings_count": len(holding_rows),
            "watchlist_count": len(watch_rows),
            "total_2atr_stop_risk": tot_2atr,
            "total_2atr_stop_risk_pct": tot_2atr_pct,
            "port_vol_240d": port_vol_240d,
            "port_dd_1y": port_dd_1y,
        },
        "limits": asdict(limits),
        "sectors": sectors,
        "holdings": holding_rows,
        "watchlist": watch_rows,
        "redundant_pairs": redundant_pairs,
    }
    rep["next_day_plan"] = build_next_day_plan(rep, limits, nxt_date)
    return rep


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
    return trend_rank + 2.0 * vs_ma20 - 0.5 * vol60 + 0.5 * ret20


def build_next_day_plan(rep: dict[str, Any], limits: PersonalLimits, next_date: str) -> dict[str, Any]:
    """纯代码确定性生成下一交易日操作指导建议、执行后效果预演与盘中应急预案。"""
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
    floor_breached = bool(acc.get("floor_breached"))
    open_cnt = len(holdings)
    need_reduce = open_cnt > limits.target_max_positions
    equity = float(acc.get("equity") or 0.0)
    cash = float(acc.get("cash") or 0.0)
    equity_floor = float(acc.get("equity_floor") or 0.0)

    actions: list[dict[str, Any]] = []
    for h in holdings:
        code = h["code"]
        qty = int(h["qty"])
        last = float(h["last"])
        ma20 = float(h["ma20"])
        ma60 = float(h["ma60"])
        low20 = float(h["low20"])
        high20 = float(h["high20"])
        stop_2atr = float(h["stop_2atr"])
        target_1_5r = float(h["target_1_5r"])
        odd_note = h.get("odd_lot_note") or ""
        w_pct = float(h.get("weight_pct") or 0.0)
        trend = h.get("trend_state") or ""
        sector = h.get("sector") or ""

        if odd_note or w_pct < 0.02:
            sq, lnote = valid_sell_qty(code, qty, 1.0)
            rebound = min(high20, ma60) if ma60 > last else high20
            actions.append({
                "priority": 1,
                "code": code,
                "name": h["name"],
                "board_label": h["board_label"],
                "sector": sector,
                "side": "sell",
                "action": "清仓碎仓",
                "suggested_qty": sq,
                "lot_note": lnote,
                "trigger_zone": f"开盘现价 {last:.2f} 附近或反抽至 {rebound:.2f} 择机全清",
                "stop_line": f"{stop_2atr:.2f} (2×ATR) / 20日低 {low20:.2f}",
                "reason": f"占比仅 {w_pct:.2%}" + (f"且{odd_note}" if odd_note else "，净值贡献微弱"),
                "mv": h["mv"],
            })
        elif floor_breached and trend == "弱势承压":
            sq, lnote = valid_sell_qty(code, qty, 0.5)
            actions.append({
                "priority": 1,
                "code": code,
                "name": h["name"],
                "board_label": h["board_label"],
                "sector": sector,
                "side": "sell",
                "action": "触及15%地板·强制减仓",
                "suggested_qty": sq,
                "lot_note": lnote,
                "trigger_zone": f"次日开盘 {last:.2f} 附近优先降仓至15%硬地板上方",
                "stop_line": f"{low20:.2f} (20日低) / {stop_2atr:.2f} (2×ATR)",
                "reason": f"权益跌破 {limits.max_further_drawdown:.0%} 地板线且走势弱于双均线",
                "mv": h["mv"],
            })
        elif need_reduce and code in weak_legs:
            partner = weak_legs[code]
            sq, lnote = valid_sell_qty(code, qty, 0.5)
            if sq == qty:
                trig = f"反抽 {last:.2f}–{max(last, ma20):.2f}（MA20）附近优先出清 {sq:,} 股；跌破 {low20:.2f}（20日低）/{stop_2atr:.2f} 止损"
            else:
                trig = f"反抽 {ma20:.2f}–{max(ma20, ma60):.2f} 分批先减 {sq:,} 股（目标清仓 {qty:,} 股）；跌破 {low20:.2f}/{stop_2atr:.2f} 直接止损"
            actions.append({
                "priority": 2,
                "code": code,
                "name": h["name"],
                "board_label": h["board_label"],
                "sector": sector,
                "side": "sell",
                "action": "减冗余退出",
                "suggested_qty": sq,
                "lot_note": lnote,
                "trigger_zone": trig,
                "stop_line": f"{stop_2atr:.2f} (2×ATR) / 20日低 {low20:.2f}",
                "reason": f"与 {partner['name']}({partner['code']}) 相关系数 {partner['corr']:.2f}，属同板块弱腿/高波腿",
                "mv": h["mv"],
            })
        elif trend == "趋势走强":
            trim_q, trim_note = valid_sell_qty(code, qty, 0.30)
            actions.append({
                "priority": 3,
                "code": code,
                "name": h["name"],
                "board_label": h["board_label"],
                "sector": sector,
                "side": "hold",
                "action": "持有·上移防线",
                "suggested_qty": 0,
                "lot_note": f"暂全持 {qty:,} 股（若冲高 {target_1_5r:.2f} 滞涨可顺势减 {trim_q:,} 股：{trim_note}）",
                "trigger_zone": f"持有为主；若冲高 {target_1_5r:.2f} 滞涨可减 {trim_q:,} 股落袋；回踩守 {ma20:.2f}（MA20）",
                "stop_line": f"移动防线 {stop_2atr:.2f} (2×ATR) / MA20 {ma20:.2f}",
                "reason": "同时站上 MA20 与 MA60，趋势强于组合，移防线不猜顶",
                "mv": h["mv"],
            })
        elif trend == "反弹修复":
            extra_sec = f"；{sector}板块持2只，后续择强留一" if sec_counts[sector] >= 2 else ""
            partner_note = "；冗余对相对较强腿" if code in keep_partners else ""
            actions.append({
                "priority": 3,
                "code": code,
                "name": h["name"],
                "board_label": h["board_label"],
                "sector": sector,
                "side": "hold",
                "action": "暂留观察·守 MA20",
                "suggested_qty": 0,
                "lot_note": f"暂持 {qty:,} 股",
                "trigger_zone": f"站稳 MA20（{ma20:.2f}）上方观察突破 MA60（{ma60:.2f}）；收盘破 MA20 减半{extra_sec}",
                "stop_line": f"{stop_2atr:.2f} (2×ATR) / MA20 {ma20:.2f}",
                "reason": f"已收复 MA20 但未越 MA60（{ma60:.2f}）{partner_note}",
                "mv": h["mv"],
            })
        else:
            cut_q, cut_note = valid_sell_qty(code, qty, 0.50)
            actions.append({
                "priority": 3,
                "code": code,
                "name": h["name"],
                "board_label": h["board_label"],
                "sector": sector,
                "side": "hold",
                "action": "谨慎观察·严守防线",
                "suggested_qty": 0,
                "lot_note": f"暂持 {qty:,} 股（若破位至少减 {cut_q:,} 股：{cut_note}）",
                "trigger_zone": f"破双均线状态；跌破 20日低 {low20:.2f} 或 {stop_2atr:.2f} 果断减 {cut_q:,} 股，反抽 MA60（{ma60:.2f}）重估",
                "stop_line": f"20日低 {low20:.2f} / {stop_2atr:.2f} (2×ATR)",
                "reason": "虽暂作板块保留腿，但仍低于双均线，不可再扛深跌",
                "mv": h["mv"],
            })

    for w in watch:
        code = w["code"]
        theo_qty, _ = size_personal_buy(
            code=code,
            entry=round(float(w["last"]), 2),
            stop=float(w["stop_2atr"]),
            target=float(w["target_1_5r"]),
            equity=equity,
            cash=cash,
            equity_floor=equity_floor,
            open_positions=0,
            limits=limits,
            name=w["name"],
            prev_close=float(w["preclose"]),
        )
        if floor_breached or open_cnt >= limits.target_max_positions:
            actions.append({
                "priority": 4,
                "code": code,
                "name": w["name"],
                "board_label": w["board_label"],
                "sector": w["sector"],
                "side": "watch",
                "action": "观望·暂不新开",
                "suggested_qty": 0,
                "lot_note": f"名额已满（{open_cnt} ≥ {limits.target_max_positions}）；待缩仓后按现金理论参考 ≤ {theo_qty:,} 股",
                "trigger_zone": f"前置条件：先缩仓至 ≤{limits.target_max_positions - 1} 只，且放量站稳 MA20（{w['ma20']:.2f}）",
                "stop_line": f"{w['stop_2atr']:.2f} (2×ATR) → {w['target_1_5r']:.2f} (1.5R)",
                "reason": w["sizing_reason"],
                "mv": 0.0,
            })
        elif w["sizing_decision"] == "APPROVED" and w["trend_state"] == "趋势走强":
            actions.append({
                "priority": 4,
                "code": code,
                "name": w["name"],
                "board_label": w["board_label"],
                "sector": w["sector"],
                "side": "buy",
                "action": "条件触发可买入",
                "suggested_qty": int(w["sizing_qty"]),
                "lot_note": f"风控核准 ≤ {int(w['sizing_qty']):,} 股",
                "trigger_zone": f"MA20（{w['ma20']:.2f}）上方回踩不破介入，目标 {w['target_1_5r']:.2f}",
                "stop_line": f"{w['stop_2atr']:.2f} (2×ATR)",
                "reason": "持仓名额充足且站上双均线，符合 1.5% 风险与 ≥1.5x 盈亏比",
                "mv": 0.0,
            })
        else:
            actions.append({
                "priority": 4,
                "code": code,
                "name": w["name"],
                "board_label": w["board_label"],
                "sector": w["sector"],
                "side": "watch",
                "action": "观望·等站稳均线",
                "suggested_qty": 0,
                "lot_note": f"名额允许（若触发信号核准 {int(w['sizing_qty']):,} 股）" if w["sizing_qty"] > 0 else w["sizing_reason"],
                "trigger_zone": f"等待放量站稳 MA20（{w['ma20']:.2f}）与 MA60（{w['ma60']:.2f}）",
                "stop_line": f"{w['stop_2atr']:.2f} (2×ATR) → {w['target_1_5r']:.2f} (1.5R)",
                "reason": f"当前 {w['trend_state']}（60日年化波动 {w['vol60']:.1%}）",
                "mv": 0.0,
            })

    actions.sort(key=lambda x: (x["priority"], -float(x.get("mv") or 0.0), x["code"]))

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
        f"【高开反抽预案】若 Priority 1/2 待减标的（如 {'/'.join(holdings_by_code[c]['name'] for c in sold_map) or '碎仓/弱腿'}）开盘高开或盘中反抽至 MA20 附近，按清单分批/整清兑现，不因盘中小反弹取消缩仓纪律。",
        "【急跌破位预案】盘中任意持仓有效跌破各自 2×ATR 止损位（或收盘跌破 20 日低点），优先减仓或止损，确保不放大单日回撤。",
        f"【15% 硬地板熔断】若账户总权益盘中逼近或跌破 ¥{equity_floor:,.2f}，立即暂停一切新开仓，对所有 MA20 下方弱势持仓执行至少减半保护。",
    ]

    return {
        "for_date": next_date,
        "summary": f"{next_date} 重点：优先处理 {len(sold_map)} 笔减仓/清碎仓（预计回笼现金 ¥{cash_freed:,.0f}），持仓降至 {after_holdings} 只、仓位降到 {after_pos_ratio:.1%}；其余持仓严守 2×ATR 防线；自选暂观望。",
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
        f"# 次日操作指导清单（{plan.get('for_date', '—')}）",
        "",
        f"> 生成时间：{rep.get('generated_at')} ｜ 模式：{rep.get('mode')} ｜ **人工确认后在券商 APP 执行，本系统不自动下单**",
        "",
        f"- 账户权益：¥{acc.get('equity', 0):,.2f}（仓位 {acc.get('position_ratio', 0):.2%}，现金 ¥{acc.get('cash', 0):,.2f}）",
        f"- 15% 硬地板：¥{acc.get('equity_floor', 0):,.2f}（当前缓冲 ¥{acc.get('remaining_dd_budget', 0):,.2f}）",
        f"- 核心目标：{plan.get('summary', '')}",
        "",
        "## 逐只操作清单（按优先级排序）",
        "",
        "| 优先级 | 代码 | 名称 | 板块 | 动作 | 建议股数 | 触发价格区间 | 防守止损线 | 依据 |",
        "|---|---|---|---|---|---:|---|---|---|",
    ]
    for a in plan.get("actions") or []:
        qty_s = f"{a['suggested_qty']:,}" if a.get("suggested_qty") else "0"
        lines.append(
            f"| P{a['priority']} | {a['code']} | {a['name']} | {a['board_label']}·{a['sector']} | {a['action']} | {qty_s} | {a['trigger_zone']} | {a['stop_line']} | {a['reason']}（{a['lot_note']}） |"
        )
    lines.extend([
        "",
        "## 若完成 P1 + P2 减仓后的预期结构",
        f"- 持仓只数：{acc.get('holdings_count')} 只 → **{after.get('holdings_count')} 只**（回笼现金 ¥{after.get('cash_freed', 0):,.2f}）",
        f"- 现金 / 仓位：¥{acc.get('cash', 0):,.2f} ({acc.get('position_ratio', 0):.1%}) → **¥{after.get('cash', 0):,.2f} ({after.get('position_ratio', 0):.1%})**",
        f"- 2×ATR 同步止损总风险：¥{acc.get('total_2atr_stop_risk', 0):,.2f} ({acc.get('total_2atr_stop_risk_pct', 0):.2%}) → **¥{after.get('total_2atr_stop_risk', 0):,.2f} ({after.get('total_2atr_stop_risk_pct', 0):.2%})**",
        "",
        "## 盘中应急预案",
    ])
    for c in plan.get("contingencies") or []:
        lines.append(f"- {c}")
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

    plan_rows = "".join(
        f"<tr><td><span class='tag {'p-sell' if a['side']=='sell' else ('p-hold' if a['side']=='hold' else 'p-watch')}'>P{a['priority']}</span></td>"
        f"<td class='mono'>{_esc(a['code'])}</td><td>{_esc(a['name'])}</td>"
        f"<td><span class='tag'>{_esc(a['board_label'])}</span> {_esc(a['sector'])}</td>"
        f"<td><strong>{_esc(a['action'])}</strong></td>"
        f"<td class='num mono'>{a['suggested_qty']:,}<div class='small muted'>{_esc(a['lot_note'])}</div></td>"
        f"<td>{_esc(a['trigger_zone'])}</td>"
        f"<td class='mono'>{_esc(a['stop_line'])}</td>"
        f"<td class='muted'>{_esc(a['reason'])}</td></tr>"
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
        f"<td class='num mono'>{r['stop_2atr']:.2f}<div class='small muted'>风险 {_money(r['risk_to_2atr'])}</div></td>"
        f"<td class='num mono'>{r['ma20']:.2f} / {r['ma60']:.2f}<div class='small muted'>{_pct(r['vs_ma20_pct'], True)} / {_pct(r['vs_ma60_pct'], True)}</div></td>"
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
        f"<td class='num mono'>{w['stop_2atr']:.2f} → {w['target_1_5r']:.2f}</td>"
        f"<td><span class='tag'>{_esc(w['trend_state'])}</span></td>"
        f"<td class='muted'>{_esc(w['sizing_reason'])} ({w['sizing_qty']}股)</td></tr>"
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
.preview-box {{ background:var(--panel2); border:1px solid var(--border); border-radius:6px; padding:10px 12px; margin-bottom:10px; display:flex; flex-wrap:wrap; gap:16px; font-size:12px; }}
.tbl-wrap {{ overflow-x:auto; }}
table {{ width:100%; border-collapse:collapse; font-size:12px; white-space:nowrap; }}
th, td {{ padding:7px 8px; border-bottom:1px solid var(--border); text-align:left; vertical-align:top; }}
th {{ color:var(--muted); background:var(--panel2); }}
.num, th.num {{ text-align:right; }} .mono {{ font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace; }}
.up {{ color:var(--up); }} .down {{ color:var(--down); }} .muted {{ color:var(--muted); }} .small {{ font-size:11px; }} .warn {{ color:#f5a623; }}
.tag {{ display:inline-block; padding:1px 6px; border-radius:4px; font-size:11px; background:var(--panel2); border:1px solid var(--border); }}
.warn-tag {{ border-color:rgba(245,166,35,.5); color:#f7b955; }}
.p-sell {{ border-color:rgba(245,166,35,.6); color:#ffd166; }}
.p-hold {{ border-color:rgba(91,141,239,.6); color:#8ab4f8; }}
.p-watch {{ border-color:var(--border); color:var(--muted); }}
ul {{ margin:8px 0 0; padding-left:18px; color:var(--muted); font-size:12px; }}
@media (max-width:900px) {{ .cards, .idx-bar {{ grid-template-columns:1fr; }} }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div><h1>{_esc(rep.get('title'))}</h1><div class="small muted">纯本地私有盯盘（.gitignore 隔离，不上传 GitHub） · <a href="/paper">查看通用纸面研究台</a></div></div>
    <div class="small muted mono">下一交易日: {_esc(rep.get('next_trade_date'))} · 模式: {_esc(rep.get('mode'))} · {_esc(rep.get('generated_at'))}</div>
  </header>
  {banner}
  <section class="panel">
    <h2>次日操作指导清单（{_esc(plan.get('for_date'))} 开盘前确认 · 人工在券商 APP 下单）</h2>
    <div class="preview-box">
      <span><strong>执行 P1+P2 后预演：</strong>持仓 {acc.get('holdings_count')} 只 → <strong>{after.get('holdings_count')} 只</strong></span>
      <span>回笼现金 <strong>{_money(after.get('cash_freed'))}</strong>（总现金 → <strong>{_money(after.get('cash'))}</strong>，仓位 → <strong>{_pct(after.get('position_ratio'))}</strong>）</span>
      <span>2×ATR 同步止损总风险：{_pct(acc.get('total_2atr_stop_risk_pct'))} → <strong>{_pct(after.get('total_2atr_stop_risk_pct'))}</strong></span>
    </div>
    <div class="tbl-wrap"><table><thead><tr>
      <th>级</th><th>代码</th><th>名称</th><th>板块</th><th>建议动作</th><th class="num">参考股数</th><th>触发价区间</th><th>防守止损线</th><th>依据</th>
    </tr></thead><tbody>{plan_rows}</tbody></table></div>
    <ul>{contingencies_li}</ul>
  </section>
  <section class="idx-bar">{idx_cards}</section>
  <section class="cards">
    <div class="card"><div class="card-k">当前总权益（含现金）</div><div class="card-v mono">{_money(acc.get('equity'))}</div><div class="card-sub muted">总成本 {_money(acc.get('total_cost'))}</div></div>
    <div class="card"><div class="card-k">持仓市值 / 仓位</div><div class="card-v mono">{_money(acc.get('market_value'))}</div><div class="card-sub muted">仓位 {_pct(acc.get('position_ratio'))} · 现金 {_money(acc.get('cash'))}</div></div>
    <div class="card"><div class="card-k">累计浮盈/浮亏</div><div class="card-v mono {_cls(acc.get('unrealized_pnl'))}">{_money(acc.get('unrealized_pnl'), True)}</div><div class="card-sub {_cls(acc.get('unrealized_pnl'))}">{_pct(acc.get('unrealized_pnl_pct'), True)}</div></div>
    <div class="card"><div class="card-k">15% 防火墙地板 / 目标持仓</div><div class="card-v mono">{_money(acc.get('equity_floor'))}</div><div class="card-sub muted">持仓 {acc.get('holdings_count')} 只 · 目标 ≤ {lim.get('target_max_positions')} 只</div></div>
  </section>
  <section class="cards">{sec_cards}</section>
  <section class="panel"><h2>当前持仓体检与 2×ATR 防线</h2><div class="tbl-wrap"><table><thead><tr>
    <th>代码</th><th>名称</th><th>板块</th><th>方向</th><th class="num">股数</th><th class="num">成本</th>
    <th class="num">现价</th><th class="num">市值</th><th class="num">占权益</th><th class="num">浮亏/盈</th>
    <th class="num">2×ATR止损</th><th class="num">MA20 / MA60</th><th>精简标签</th>
  </tr></thead><tbody>{hold_rows}</tbody></table></div></section>
  <section class="panel"><h2>重点自选观察（未持有）</h2><div class="tbl-wrap"><table><thead><tr>
    <th>代码</th><th>名称</th><th>板块</th><th>方向</th><th class="num">现价</th><th class="num">当日</th>
    <th class="num">ATR% / 年化波动</th><th class="num">MA20 / MA60</th><th class="num">2ATR止损 → 1.5R目标</th>
    <th>趋势</th><th>新开仓试算</th>
  </tr></thead><tbody>{watch_rows}</tbody></table></div></section>
  <section class="panel"><h2>同板块/高相关冗余对（相关系数 ≥ 0.60）</h2><div class="tbl-wrap"><table><thead><tr>
    <th>标的 A</th><th>标的 B</th><th>所属方向</th><th class="num">日收益相关</th><th class="num">重叠交易日</th><th>关系</th>
  </tr></thead><tbody>{pair_rows}</tbody></table></div></section>
</div>
</body>
</html>"""


def main():
    ap = argparse.ArgumentParser(description="个人聚焦板块与持仓风控诊断（纯本地私有运行）")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG), help="个人持仓配置文件路径（默认 paper/state/my_desk.json）")
    ap.add_argument("--data-dir", default=str(DEFAULT_DATA))
    ap.add_argument("--reports-dir", default=str(DEFAULT_REPORTS))
    ap.add_argument("--offline", action="store_true", help="仅使用本地 data/daily CSV，不请求腾讯实时行情")
    ap.add_argument("--size", nargs=4, metavar=("CODE", "ENTRY", "STOP", "TARGET"), help="测算单笔新开仓建议股数")
    a = ap.parse_args()

    cfg_path = Path(a.config)
    if not cfg_path.exists():
        raise SystemExit(f"config not found: {cfg_path} (copy desk/my_desk.example.json to {cfg_path} first)")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    data_dir = Path(a.data_dir)
    rep_dir = Path(a.reports_dir)
    rep = analyze_personal(cfg, data_dir=data_dir, live=not a.offline)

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
