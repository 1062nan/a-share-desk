"""A股交易规则与成本（回测引擎与纸面账户共用）。

每一个数字都在这里，改动要在 PR 里说明来源。
"""
from __future__ import annotations

import math

COMMISSION = 0.00025          # 佣金 万2.5，双边
COMMISSION_MIN = 5.0          # 每笔最低 5 元
SLIPPAGE = 0.0010             # 滑点 10 bps 单边
STAMP_CUTOFF = "2023-08-28"   # 印花税减半生效日
STAMP_OLD, STAMP_NEW = 0.001, 0.0005   # 仅卖出
TRANSFER_CUTOFF = "2022-04-29"
TRANSFER_OLD, TRANSFER_NEW = 0.00002, 0.00001  # 过户费，双边
CHINEXT_REFORM = "2020-08-24"  # 创业板注册制，涨跌幅 10% -> 20%
PARTICIPATION = 0.05          # 单笔成交额不超过当日成交额的 5%


BOARD_LABELS = {
    "main": "主板",
    "chinext": "创业板",
    "star": "科创板",
    "bse": "北交所",
    "unknown": "未知",
}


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


def board_label(code: str) -> str:
    return BOARD_LABELS.get(board(code), "未知")


def exchange_prefix(code: str) -> str:
    if code.startswith(("6", "9")) and not code.startswith("92"):
        return "sh"
    if code.startswith(("4", "8", "92")):
        return "bj"
    return "sz"


def limit_pct(code: str, date: str, is_st: bool = False) -> float:
    b = board(code)
    if b == "star":
        return 0.20
    if b == "chinext":
        return 0.20 if date >= CHINEXT_REFORM else (0.05 if is_st else 0.10)
    if b == "bse":
        return 0.30
    if is_st:
        return 0.05
    return 0.10


def limit_prices(code: str, date: str, preclose: float, is_st: bool = False):
    lim = limit_pct(code, date, is_st)
    up = math.floor(preclose * (1 + lim) * 100 + 0.5) / 100
    dn = math.floor(preclose * (1 - lim) * 100 + 0.5) / 100
    return up, dn


def can_buy_at_open(code, date, preclose, o, h, l, is_st=False) -> bool:
    """涨停开盘买不进；一字涨停（开=高=低 且上涨）也买不进（覆盖历史 ST 5% 的情况）。"""
    if not (o > 0 and preclose > 0):
        return False
    up, _ = limit_prices(code, date, preclose, is_st)
    if o >= up - 0.005:
        return False
    if h == l and o > preclose * 1.04:
        return False
    return True


def can_sell_at_open(code, date, preclose, o, h, l, is_st=False) -> bool:
    if not (o > 0 and preclose > 0):
        return False
    _, dn = limit_prices(code, date, preclose, is_st)
    if o <= dn + 0.005:
        return False
    if h == l and o < preclose * 0.96:
        return False
    return True


def lot_round(code: str, qty: float) -> int:
    if board(code) == "star":
        q = int(math.floor(qty))
        return q if q >= 200 else 0
    return int(math.floor(qty / 100.0)) * 100


def fees(side: str, value: float, date: str) -> float:
    """一笔成交的全部费用（不含滑点，滑点体现在成交价里）。"""
    if value <= 0:
        return 0.0
    c = max(COMMISSION_MIN, value * COMMISSION)
    t = value * (TRANSFER_NEW if date >= TRANSFER_CUTOFF else TRANSFER_OLD)
    s = value * (STAMP_NEW if date >= STAMP_CUTOFF else STAMP_OLD) if side == "sell" else 0.0
    return c + t + s


def fill_price(side: str, open_price: float) -> float:
    return open_price * (1 + SLIPPAGE) if side == "buy" else open_price * (1 - SLIPPAGE)
