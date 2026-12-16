"""desk/personal.py — 精简自选 + 个人持仓风控盯盘引擎（纯代码计算，零 AI 调用）。

只读取本地 `.gitignore` 忽略的个人配置文件（默认 paper/state/my_desk.json），
计算实时浮亏、15% 最大再回撤硬地板、2xATR 止损风险、同板块高相关冗余对，
以及新开仓/加仓的纯代码风控试算。所有报告只写本地 reports/my_*，不进公开仓库。
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime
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
    target_1_5r = round(last + 3.0 * atr20, 2)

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

    return {
        "title": cfg.get("title") or "聚焦板块与持仓风控盯盘台",
        "generated_at": datetime.now(TZ).isoformat(timespec="seconds"),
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
.cards {{ display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:10px; }}
.idx-bar {{ display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:10px; }}
.idx-item {{ background:var(--panel); border:1px solid var(--border); border-radius:8px; padding:10px 14px; display:flex; justify-content:space-between; font-weight:600; }}
.card-k {{ color:var(--muted); font-size:12px; }} .card-v {{ font-size:17px; font-weight:700; margin:4px 0; }} .card-sub {{ font-size:12px; }}
.banner {{ padding:10px 14px; border-radius:6px; font-weight:600; border:1px solid; }}
.banner.ok {{ background:rgba(48,164,108,.12); border-color:rgba(48,164,108,.45); color:#8de8b5; }}
.banner.danger {{ background:rgba(229,72,77,.15); border-color:rgba(229,72,77,.6); color:#ff8589; }}
.tbl-wrap {{ overflow-x:auto; }}
table {{ width:100%; border-collapse:collapse; font-size:12px; white-space:nowrap; }}
th, td {{ padding:7px 8px; border-bottom:1px solid var(--border); text-align:left; vertical-align:top; }}
th {{ color:var(--muted); background:var(--panel2); }}
.num, th.num {{ text-align:right; }} .mono {{ font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace; }}
.up {{ color:var(--up); }} .down {{ color:var(--down); }} .muted {{ color:var(--muted); }} .small {{ font-size:11px; }} .warn {{ color:#f5a623; }}
.tag {{ display:inline-block; padding:1px 6px; border-radius:4px; font-size:11px; background:var(--panel2); border:1px solid var(--border); }}
.warn-tag {{ border-color:rgba(245,166,35,.5); color:#f7b955; }}
@media (max-width:900px) {{ .cards, .idx-bar {{ grid-template-columns:1fr; }} }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div><h1>{_esc(rep.get('title'))}</h1><div class="small muted">纯本地私有盯盘（.gitignore 隔离，不上传 GitHub）</div></div>
    <div class="small muted mono">数据模式: {_esc(rep.get('mode'))} · 生成时间: {_esc(rep.get('generated_at'))}</div>
  </header>
  {banner}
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
    (rep_dir / "my_dashboard.html").write_text(render_html(rep), encoding="utf-8")

    acc = rep["account"]
    print(
        f"Personal Desk [{rep['mode']}] | equity=¥{acc['equity']:,.2f} (mv=¥{acc['market_value']:,.2f}, cash=¥{acc['cash']:,.2f}) | "
        f"floor(15%)=¥{acc['equity_floor']:,.2f} | 2ATR_risk=¥{acc['total_2atr_stop_risk']:,.2f} ({acc['total_2atr_stop_risk_pct']:.1%}) | "
        f"holdings={acc['holdings_count']} | redundant_pairs={len(rep['redundant_pairs'])}"
    )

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
