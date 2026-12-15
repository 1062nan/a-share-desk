"""backtests/engine.py — A股日线组合回测引擎。

约定:
- 策略在 T 日收盘后给出目标权重 W[T]（只能用 T 日及以前的数据）。
- 引擎在 T+1 日开盘按 W[T] 调仓：先卖后买，成交价 = 开盘价 ± 滑点。
- 规则：T+1、涨跌停开盘不成交、停牌不成交、一手取整、成交额参与率上限、佣金最低 5 元、印花税仅卖出、过户费。
- 除权除息：用后复权因子变化调整持股数（分红再投资近似，不计红利税）。
- 退市/长期无数据：最后一根 K 线后 20 个交易日仍无数据，按最后收盘价强制平仓并记为 forced。
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from backtests import ashare

DATA = Path(os.environ.get("DESK_DATA", Path(__file__).resolve().parents[1] / "data"))
MIN_LISTED_BARS = 120


def load_panel(
    codes=None,
    start="2015-01-01",
    end=None,
    data_dir: Path | None = None,
    boards=None,
    bench_code: str = "000300",
) -> dict:
    d = Path(data_dir or DATA)
    cal = pd.read_csv(d / "calendar.csv", dtype=str)["trade_date"]
    files = sorted((d / "daily").glob("*.csv"))
    if codes is not None:
        codes = set(codes)
        files = [f for f in files if f.stem in codes]
    if boards is not None:
        board_set = {str(b).strip() for b in boards if str(b).strip()}
        if board_set:
            files = [f for f in files if ashare.board(f.stem) in board_set]
    frames = {}
    for f in files:
        x = pd.read_csv(f, dtype={"date": str})
        if len(x):
            frames[f.stem] = x.set_index("date")
    if not frames:
        raise SystemExit("no data: run data/fetch.py first")
    last = max(x.index[-1] for x in frames.values())
    end = min(end or last, last)
    dates = pd.Index([c for c in cal if start <= c <= end], name="date")
    panel = {}
    for col in ("open", "high", "low", "close", "volume", "amount", "turnover", "hfq_factor"):
        panel[col] = pd.DataFrame({c: x[col] for c, x in frames.items()}).reindex(dates)
    del frames
    hb = panel["close"].notna() & (panel["volume"].fillna(0) > 0)
    panel["has_bar"] = hb
    cf = panel["close"].ffill()
    ff = panel["hfq_factor"].ffill()
    panel["close_ff"] = cf
    panel["factor_ff"] = ff
    # 除权调整后的昨收（用于涨跌停判断）
    panel["preclose"] = (cf.shift(1) * ff.shift(1) / ff)
    panel["adj_close"] = cf * ff          # 后复权收盘（停牌日沿用）
    panel["adj_close_raw"] = panel["close"] * panel["hfq_factor"]  # 停牌日为 NaN
    panel["eligible"] = hb & (hb.cumsum() >= MIN_LISTED_BARS)
    # 退市判定所需：每只股票最后一根 K 线的位置
    panel["_last_bar_pos"] = {c: (np.where(hb[c].values)[0].max() if hb[c].any() else -1) for c in hb.columns}
    bench_f = d / f"bench_{bench_code}.csv"
    if not bench_f.exists():
        bench_f = d / "bench_000300.csv"
    bench = pd.read_csv(bench_f, dtype={"date": str}).set_index("date")["close"]
    panel["bench"] = bench.reindex(dates).ffill()
    panel["bench_code"] = bench_code
    return panel


def truncate(panel: dict, end_date: str) -> dict:
    """返回只含 end_date（含）以前数据的面板——给调参阶段和偷看检测用。"""
    out = {}
    for k, v in panel.items():
        if isinstance(v, (pd.DataFrame, pd.Series)):
            out[k] = v.loc[:end_date]
        else:
            out[k] = v
    n = len(out["close"])
    out["_last_bar_pos"] = {c: min(p, n - 1) for c, p in panel["_last_bar_pos"].items()}
    return out


@dataclass
class Result:
    equity: pd.Series
    bench: pd.Series
    trades: pd.DataFrame
    fills: pd.DataFrame
    stats: dict = field(default_factory=dict)


def run(panel: dict, weights: pd.DataFrame, init_cash: float = 1_000_000.0, tol: float = 0.25) -> Result:
    dates = panel["close"].index
    codes = list(panel["close"].columns)
    W = weights.reindex(index=dates, columns=codes).fillna(0.0).clip(lower=0.0)
    rs = W.sum(axis=1)
    W = W.div(rs.where(rs > 1.0, 1.0), axis=0)          # 不加杠杆
    O = panel["open"].values; H = panel["high"].values; L = panel["low"].values
    C = panel["close_ff"].values; F = panel["factor_ff"].values; PC = panel["preclose"].values
    HB = panel["has_bar"].values; AMT = panel["amount"].fillna(0).values
    Wv = W.values
    lastpos = panel["_last_bar_pos"]
    n = len(dates)
    idx = {c: j for j, c in enumerate(codes)}

    cash = init_cash
    shares = {}          # code -> float shares
    buy_date = {}        # code -> last buy date (T+1)
    open_trade = {}      # code -> dict(entry_date, cost, proceeds)
    equity = np.zeros(n); equity[0] = init_cash
    fills, trades = [], []

    def close_trade(code, date, forced=False):
        t = open_trade.pop(code)
        trades.append({"code": code, "entry": t["entry"], "exit": date, "cost": t["cost"],
                       "proceeds": t["proceeds"], "ret": t["proceeds"] / t["cost"] - 1 if t["cost"] > 0 else 0.0,
                       "forced": forced})

    for i in range(1, n):
        date = dates[i]
        pre_shares = dict(shares)
        # 1) 除权除息
        for c in sorted(shares):
            j = idx[c]
            if F[i - 1, j] > 0 and F[i, j] > 0 and F[i, j] != F[i - 1, j]:
                shares[c] *= F[i, j] / F[i - 1, j]
        # 2) 退市/长期无数据强制平仓
        for c in sorted(shares):
            j = idx[c]
            lp = lastpos[c]
            if lp < n - 21 and i > lp + 20:
                px = C[i, j] * (1 - ashare.SLIPPAGE)
                val = shares[c] * px
                fee = ashare.fees("sell", val, date)
                cash += val - fee
                open_trade[c]["proceeds"] += val - fee
                fills.append({"date": date, "code": c, "side": "sell", "qty": shares[c], "price": px, "fee": fee, "forced": True})
                del shares[c]
                close_trade(c, date, forced=True)
        eq_prev = equity[i - 1]
        tgt = Wv[i - 1]
        cand = sorted(set(shares) | {codes[j] for j in np.nonzero(tgt)[0]})
        sells, buys = [], []
        for c in cand:
            j = idx[c]
            cur_w = (pre_shares.get(c, 0.0) * C[i - 1, j] / eq_prev) if (eq_prev > 0 and c in shares) else 0.0
            tw = tgt[j]
            band = max(tol * tw, 0.005)
            if tw == 0 and shares.get(c, 0) > 0:
                sells.append((c, j, tw))
            elif tw < cur_w - band:
                sells.append((c, j, tw))
            elif tw > cur_w + band:
                buys.append((c, j, tw))
        # 3) 先卖
        for c, j, tw in sells:
            if not HB[i, j] or buy_date.get(c) == date:
                continue
            if not ashare.can_sell_at_open(c, date, PC[i, j], O[i, j], H[i, j], L[i, j]):
                continue
            px = ashare.fill_price("sell", O[i, j])
            if tw == 0:
                qty = shares[c]
            else:
                qty = ashare.lot_round(c, shares[c] - tw * eq_prev / O[i, j])
            cap = ashare.lot_round(c, ashare.PARTICIPATION * AMT[i, j] / px) if AMT[i, j] > 0 else 0
            if qty > cap:
                qty = cap
            if qty <= 0:
                continue
            val = qty * px
            fee = ashare.fees("sell", val, date)
            cash += val - fee
            shares[c] -= qty
            open_trade[c]["proceeds"] += val - fee
            fills.append({"date": date, "code": c, "side": "sell", "qty": qty, "price": px, "fee": fee, "forced": False})
            if shares[c] < 1e-6:
                del shares[c]
                close_trade(c, date)
        # 4) 后买
        for c, j, tw in sorted(buys, key=lambda x: (-x[2], x[0])):
            if not HB[i, j]:
                continue
            if not ashare.can_buy_at_open(c, date, PC[i, j], O[i, j], H[i, j], L[i, j]):
                continue
            px = ashare.fill_price("buy", O[i, j])
            want = tw * eq_prev - shares.get(c, 0.0) * O[i, j]
            qty = ashare.lot_round(c, min(want, cash * 0.998, ashare.PARTICIPATION * AMT[i, j]) / px)
            if qty <= 0:
                continue
            val = qty * px
            fee = ashare.fees("buy", val, date)
            if val + fee > cash:
                continue
            cash -= val + fee
            shares[c] = shares.get(c, 0.0) + qty
            buy_date[c] = date
            if c not in open_trade:
                open_trade[c] = {"entry": date, "cost": 0.0, "proceeds": 0.0}
            open_trade[c]["cost"] += val + fee
            fills.append({"date": date, "code": c, "side": "buy", "qty": qty, "price": px, "fee": fee, "forced": False})
        # 5) 收盘估值
        equity[i] = cash + sum(q * C[i, idx[c]] for c, q in shares.items())

    eq = pd.Series(equity, index=dates, name="equity")
    return Result(equity=eq, bench=panel["bench"], trades=pd.DataFrame(trades), fills=pd.DataFrame(fills))


def stats(res: Result, start: str | None = None, end: str | None = None) -> dict:
    eq = res.equity.loc[start:end]
    bn = res.bench.loc[start:end]
    r = eq.pct_change().dropna()
    b = bn.pct_change().reindex(r.index).fillna(0.0)
    ex = r - b
    n = len(r)
    if n < 20:
        return {"days": n, "note": "too short"}
    yrs = n / 244
    ann = (eq.iloc[-1] / eq.iloc[0]) ** (1 / yrs) - 1
    bann = (bn.iloc[-1] / bn.iloc[0]) ** (1 / yrs) - 1
    vol = r.std() * np.sqrt(244)
    dd = (eq / eq.cummax() - 1).min()
    tr = res.trades
    if len(tr):
        tr = tr[(tr["exit"] >= eq.index[0]) & (tr["exit"] <= eq.index[-1])]
    fl = res.fills
    turnover = 0.0
    if len(fl):
        f = fl[(fl["date"] >= eq.index[0]) & (fl["date"] <= eq.index[-1])]
        turnover = float((f["qty"] * f["price"]).sum() / eq.mean() / yrs)
        fees_paid = float(f["fee"].sum())
    else:
        fees_paid = 0.0
    tret = tr["ret"] if len(tr) else pd.Series(dtype=float)
    return {
        "start": str(eq.index[0]), "end": str(eq.index[-1]), "days": n,
        "ann_return": round(float(ann), 4), "bench_ann_return": round(float(bann), 4),
        "excess_ann": round(float(ann - bann), 4),
        "vol": round(float(vol), 4), "sharpe": round(float(r.mean() / r.std() * np.sqrt(244)) if r.std() > 0 else 0.0, 3),
        "max_drawdown": round(float(dd), 4),
        "tstat_daily_excess": round(float(ex.mean() / ex.std() * np.sqrt(n)) if ex.std() > 0 else 0.0, 3),
        "info_ratio": round(float(ex.mean() / ex.std() * np.sqrt(244)) if ex.std() > 0 else 0.0, 3),
        "trades": int(len(tret)), "forced_exits": int(tr["forced"].sum()) if len(tr) else 0,
        "win_rate": round(float((tret > 0).mean()), 3) if len(tret) else None,
        "avg_trade_ret": round(float(tret.mean()), 4) if len(tret) else None,
        "tstat_trades": round(float(tret.mean() / tret.std() * np.sqrt(len(tret))), 3) if len(tret) > 2 and tret.std() > 0 else None,
        "turnover_per_year": round(turnover, 2), "fees_paid": round(fees_paid, 2),
    }
