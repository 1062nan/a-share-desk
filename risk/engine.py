# risk/engine.py — A股风控墙。此文件内没有任何 AI 调用。只有人类可以修改。
"""Agent 只能提交交易提议（代码、方向、入场、止损、目标）。
这里的普通代码决定做不做、做多少股。引擎不和模型讨价还价。

运行示例:  uv run python -m risk.engine --demo
"""
from __future__ import annotations

import argparse
import math
from dataclasses import dataclass, field

# ---- 限额（与 risk/limits.md 保持一致）----------------------------------
RISK_PER_TRADE = 0.005     # 止损触发时最多亏权益的 0.5%
MAX_EXPOSURE = 1.0         # 全部持仓市值 <= 1 倍权益（A股现金账户，不加杠杆）
MAX_SINGLE_NAME = 0.20     # 单只股票市值 <= 权益的 20%
MAX_DAILY_LOSS = 0.02      # 当日亏损达 2%，不再开新仓
MAX_POSITIONS = 8
MIN_REWARD = 1.5           # 目标距离必须 >= 1.5 倍止损距离
MAX_DRAWDOWN_HALT = 0.10   # 纸面账户从高点回撤 10%：暂停开仓
FEE_BUFFER = 0.002         # 预留手续费+滑点的现金缓冲
ALLOW_CHINEXT = True       # 创业板(300/301/302)默认启用（实盘须已在券商开通创业板权限）
ALLOW_STAR = True          # 科创板(688/689)默认启用（200 股起、1 股递增；实盘须已在券商开通科创板权限）
ALLOW_BSE = False          # 北交所默认禁止
ALLOW_ST = False           # ST / *ST 默认禁止


@dataclass(frozen=True)
class Proposal:
    code: str          # 6 位代码，如 "600519"
    side: str          # A股散户只能 "buy" 开仓；"sell" 只能平掉已有持仓
    entry: float
    stop: float
    target: float
    name: str = ""     # 股票简称，用于识别 ST


@dataclass
class Account:
    equity: float
    cash: float
    exposure: float = 0.0                 # 当前持仓市值
    pnl_today: float = 0.0
    peak_equity: float = 0.0
    positions: dict = field(default_factory=dict)   # code -> {"qty": int, "buy_date": "YYYY-MM-DD", "value": float}
    halted: bool = False                  # 人工/心跳/漂移熔断


def board(code: str) -> str:
    if code.startswith(("688", "689")):
        return "star"
    if code.startswith("30"):
        return "chinext"
    if code.startswith(("60", "00")):
        return "main"
    if code.startswith(("4", "8", "92")):
        return "bse"
    return "unknown"


def limit_pct(code: str, name: str = "") -> float:
    """当前规则下的涨跌停幅度。"""
    b = board(code)
    if b in ("star", "chinext"):
        return 0.20
    if b == "bse":
        return 0.30
    if "ST" in name.upper():
        return 0.05
    return 0.10


def round_lot(code: str, qty: float) -> int:
    """向下取整到可交易股数：主板/创业板 100 股整数倍；科创板最少 200 股，之后 1 股递增。"""
    if board(code) == "star":
        q = int(math.floor(qty))
        return q if q >= 200 else 0
    return int(math.floor(qty / 100.0)) * 100


def check(p: Proposal, acct: Account, today: str, prev_close: float | None = None):
    """返回 (股数, 原因)。股数 0 即拒绝。"""
    if acct.halted:
        return 0, "REJECT: desk halted (kill switch / heartbeat / drift)"
    if p.side not in ("buy", "sell"):
        return 0, "REJECT: side must be buy or sell"
    if not (len(p.code) == 6 and p.code.isdigit()):
        return 0, "REJECT: bad code"

    # ---- 卖出：只能平已有持仓，且遵守 T+1 ----
    if p.side == "sell":
        pos = acct.positions.get(p.code)
        if not pos or pos.get("qty", 0) <= 0:
            return 0, "REJECT: no short selling in A-share; nothing to sell"
        if pos.get("buy_date") == today:
            return 0, "REJECT: T+1, bought today cannot sell today"
        return int(pos["qty"]), "APPROVED: close position"

    # ---- 买入 ----
    b = board(p.code)
    if b == "unknown":
        return 0, "REJECT: unknown board"
    if b == "chinext" and not ALLOW_CHINEXT:
        return 0, "REJECT: ChiNext (300/301/302) not enabled"
    if b == "star" and not ALLOW_STAR:
        return 0, "REJECT: STAR market (688/689) not enabled"
    if b == "bse" and not ALLOW_BSE:
        return 0, "REJECT: Beijing Stock Exchange not enabled"
    if "ST" in p.name.upper() and not ALLOW_ST:
        return 0, "REJECT: ST stock"
    if acct.equity <= 0:
        return 0, "REJECT: non-positive equity"
    if acct.pnl_today <= -MAX_DAILY_LOSS * acct.equity:
        return 0, "REJECT: daily loss limit hit"
    peak = max(acct.peak_equity, acct.equity)
    if peak > 0 and acct.equity <= (1 - MAX_DRAWDOWN_HALT) * peak:
        return 0, "REJECT: drawdown halt"
    if p.code in acct.positions and acct.positions[p.code].get("qty", 0) > 0:
        return 0, "REJECT: already holding this stock"
    if len([c for c, v in acct.positions.items() if v.get("qty", 0) > 0]) >= MAX_POSITIONS:
        return 0, "REJECT: too many open positions"
    if not (0 < p.stop < p.entry < p.target):
        return 0, "REJECT: stop or target on the wrong side (long only)"
    if prev_close is not None and prev_close > 0:
        lim = limit_pct(p.code, p.name)
        up_lim = math.floor(prev_close * (1 + lim) * 100 + 0.5) / 100
        if p.entry >= up_lim - 1e-9:
            return 0, "REJECT: entry at/above limit-up, unfillable"
        if p.entry < prev_close * (1 - lim):
            return 0, "REJECT: entry below limit-down band"
    risk = p.entry - p.stop
    if (p.target - p.entry) / risk < MIN_REWARD:
        return 0, "REJECT: reward too small for the risk"
    room = MAX_EXPOSURE * acct.equity - acct.exposure
    if room <= 0:
        return 0, "REJECT: no exposure room left"
    cash_room = acct.cash * (1 - FEE_BUFFER)
    qty = min(
        RISK_PER_TRADE * acct.equity / risk,
        room / p.entry,
        MAX_SINGLE_NAME * acct.equity / p.entry,
        cash_room / p.entry,
    )
    qty = round_lot(p.code, qty)
    if qty <= 0:
        return 0, "REJECT: size below one board lot"
    return qty, "APPROVED"


def _demo():
    acct = Account(equity=100_000, cash=100_000, peak_equity=100_000)
    today = "2026-12-15"
    cases = [
        Proposal("600519", "buy", 1500.0, 1450.0, 1600.0, "贵州茅台"),
        Proposal("000001", "buy", 11.00, 10.60, 11.70, "平安银行"),
        Proposal("000001", "buy", 11.00, 10.60, 11.30, "平安银行"),
        Proposal("300750", "buy", 200.0, 195.0, 210.0, "宁德时代"),
        Proposal("302132", "buy", 50.0, 48.0, 54.0, "中航成飞"),
        Proposal("688981", "buy", 50.0, 47.5, 55.0, "中芯国际(达200股)"),
        Proposal("688981", "buy", 90.0, 85.0, 100.0, "中芯国际(不足200股)"),
        Proposal("600001", "buy", 5.0, 4.8, 5.5, "*ST示例"),
        Proposal("601318", "sell", 50.0, 52.0, 45.0, "中国平安"),
    ]
    for p in cases:
        qty, why = check(p, acct, today)
        print(f"{p.code} {p.name:<14} {p.side:<4} entry={p.entry:<8} stop={p.stop:<8} target={p.target:<8} -> {qty:>6} 股  {why}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true")
    if ap.parse_args().demo:
        _demo()
