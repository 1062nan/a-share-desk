from strategies.common import rebalance_mask, top_n_equal

GRID = {"lookback": [60, 120, 250], "n": [10, 20]}


def signals(panel, params):
    lb, n = int(params.get("lookback", 120)), int(params.get("n", 20))
    ac = panel["adj_close"]
    mom = ac.shift(20) / ac.shift(lb) - 1
    mask = rebalance_mask(panel["close"].index, "W")
    w = top_n_equal(mom, panel["eligible"], n, mask, ascending=False)
    b = panel["bench"]
    risk_on = (b > b.rolling(200, min_periods=200).mean())
    # 大盘过滤也只在调仓日更新
    gate = risk_on.where(mask.values).ffill().fillna(False).astype(float)
    return w.mul(gate, axis=0)
