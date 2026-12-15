"""策略共用小工具。所有函数只用 T 日及以前的数据。"""
import numpy as np
import pandas as pd


def rebalance_mask(index: pd.Index, freq: str) -> pd.Series:
    """每周/每月的第一个交易日为 True（只看当日与前一日，不需要知道未来日期）。"""
    d = pd.to_datetime(index)
    iso = d.isocalendar()
    key = iso.week.to_numpy() + iso.year.to_numpy() * 100 if freq == "W" else d.month.to_numpy() + d.year.to_numpy() * 100
    m = np.r_[True, key[1:] != key[:-1]]
    return pd.Series(m, index=index)


def top_n_equal(score: pd.DataFrame, eligible: pd.DataFrame, n: int, mask: pd.Series, ascending: bool) -> pd.DataFrame:
    s = score.where(eligible)
    rank = s.rank(axis=1, ascending=ascending, method="first")
    w = (rank <= n).astype(float)
    w = w.div(w.sum(axis=1).replace(0, np.nan), axis=0)
    w[~mask.values] = np.nan
    return w.ffill().fillna(0.0)
