"""desk/paper.py — 本地纸面账户（A 股没有通用的券商模拟盘 API，这里用账本文件模拟）。

纸面成交规则与回测引擎完全相同（backtests/ashare.py）：
提议在 T 日晚生成，在 T+1 日用当日真实开盘价成交；涨停开盘买不进、跌停开盘卖不出、停牌不成交。
这里没有任何实盘密钥，也不会向外发送订单。
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd

from backtests import ashare

ROOT = Path(__file__).resolve().parents[1]
STATE = Path(os.environ.get("DESK_STATE", ROOT / "paper" / "state"))


def _p(name: str) -> Path:
    STATE.mkdir(parents=True, exist_ok=True)
    return STATE / name


def load_json(name, default):
    p = _p(name)
    return json.loads(p.read_text()) if p.exists() else default


def save_json(name, obj):
    p = _p(name)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=str))
    tmp.replace(p)


def load_account(init_cash: float) -> dict:
    return load_json("account.json", {"init_cash": init_cash, "cash": init_cash, "positions": {},
                                      "peak_equity": init_cash, "equity": init_cash, "last_mark_date": None,
                                      "equity_history": []})


def halted() -> list[str]:
    reasons = []
    if _p("HALT").exists():
        reasons.append(_p("HALT").read_text().strip() or "manual kill switch")
    return reasons


def halt(reason: str):
    p = _p("HALT")
    prev = p.read_text() if p.exists() else ""
    p.write_text((prev + "\n" + reason).strip())


def bar(code: str, date: str, data_dir: Path) -> dict | None:
    f = data_dir / "daily" / f"{code}.csv"
    if not f.exists():
        return None
    df = pd.read_csv(f, dtype={"date": str}).set_index("date")
    if date not in df.index:
        return None
    i = df.index.get_loc(date)
    row = df.iloc[i]
    if row["volume"] <= 0:
        return None
    prev = df.iloc[i - 1] if i > 0 else None
    preclose = float(prev["close"] * prev["hfq_factor"] / row["hfq_factor"]) if prev is not None else float(row["open"])
    return {"open": float(row["open"]), "high": float(row["high"]), "low": float(row["low"]), "close": float(row["close"]),
            "amount": float(row["amount"]), "factor": float(row["hfq_factor"]), "preclose": preclose}


def adjust_ex_rights(acct: dict, date: str, data_dir: Path) -> None:
    """除权除息调整（应在开盘撮合前执行；更新 factor 后同日再调无副作用）。"""
    for code, pos in acct["positions"].items():
        b = bar(code, date, data_dir)
        if b is not None:
            f0 = pos.get("factor") or b["factor"]
            if b["factor"] != f0 and f0 > 0:
                k = b["factor"] / f0
                pos["qty"] = pos["qty"] * k
                pos["stop"] = pos["stop"] / k
                pos["target"] = pos["target"] / k
                pos["avg_cost"] = pos["avg_cost"] / k
                pos["last"] = pos["last"] / k
                pos["factor"] = b["factor"]


def execute_pending(acct: dict, pending: list, date: str, data_dir: Path) -> list:
    """用 date 当天真实开盘价撮合昨晚的提议。返回成交记录（含未成交原因）。"""
    adjust_ex_rights(acct, date, data_dir)
    fills = []
    for side in ("sell", "buy"):
        for p in [x for x in pending if x["side"] == side and x.get("qty", 0) > 0]:
            code = p["code"]
            b = bar(code, date, data_dir)
            rec = {"date": date, "code": code, "name": p.get("name", ""), "side": side, "qty": 0, "price": 0.0, "fee": 0.0}
            if b is None:
                fills.append({**rec, "note": "unfilled: suspended / no bar"}); continue
            if side == "sell":
                pos = acct["positions"].get(code)
                if not pos:
                    fills.append({**rec, "note": "unfilled: no position"}); continue
                if pos["buy_date"] == date:
                    fills.append({**rec, "note": "unfilled: T+1"}); continue
                if not ashare.can_sell_at_open(code, date, b["preclose"], b["open"], b["high"], b["low"]):
                    fills.append({**rec, "note": "unfilled: limit-down at open (retry tomorrow)"}); continue
                px = ashare.fill_price("sell", b["open"])
                qty = pos["qty"]
                val = qty * px
                fee = ashare.fees("sell", val, date)
                acct["cash"] += val - fee
                pnl = val - fee - pos["cost"]
                del acct["positions"][code]
                fills.append({**rec, "qty": qty, "price": round(px, 3), "fee": round(fee, 2), "pnl": round(pnl, 2),
                              "note": f"filled at open ({p.get('why', '')})"})
            else:
                if code in acct["positions"]:
                    fills.append({**rec, "note": "unfilled: already holding"}); continue
                if not ashare.can_buy_at_open(code, date, b["preclose"], b["open"], b["high"], b["low"]):
                    fills.append({**rec, "note": "unfilled: limit-up at open"}); continue
                px = ashare.fill_price("buy", b["open"])
                qty = int(p["qty"])
                # 开盘跳空导致现金不够：先按可用现金封顶并取整，再逐步减仓（科创板每次减 1 股，主板/创业板减 100 股），绝不加仓超过风控给的股数
                affordable = ashare.lot_round(code, acct["cash"] / (px * 1.001))
                qty = min(qty, affordable)
                step = 1 if ashare.board(code) == "star" else 100
                while qty > 0 and qty * px + ashare.fees("buy", qty * px, date) > acct["cash"]:
                    qty = ashare.lot_round(code, qty - step)
                if qty <= 0:
                    fills.append({**rec, "note": "unfilled: not enough cash"}); continue
                val = qty * px
                fee = ashare.fees("buy", val, date)
                acct["cash"] -= val + fee
                acct["positions"][code] = {"qty": qty, "buy_date": date, "cost": val + fee, "avg_cost": (val + fee) / qty,
                                           "stop": p["stop"], "target": p["target"], "strategy": p.get("strategy"),
                                           "name": p.get("name", ""), "factor": b["factor"], "last": b["close"]}
                fills.append({**rec, "qty": qty, "price": round(px, 3), "fee": round(fee, 2), "note": "filled at open"})
    return fills


def mark(acct: dict, date: str, data_dir: Path) -> float:
    """收盘估值；确保除权除息已按当日复权因子生效。"""
    adjust_ex_rights(acct, date, data_dir)
    exposure = 0.0
    for code, pos in acct["positions"].items():
        b = bar(code, date, data_dir)
        if b is not None:
            pos["last"] = b["close"]
        exposure += pos["qty"] * pos["last"]
    return exposure
