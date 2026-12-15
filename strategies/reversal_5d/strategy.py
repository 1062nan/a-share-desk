from strategies.common import rebalance_mask, top_n_equal

GRID = {"lookback": [5, 10, 20], "n": [10, 20]}


def signals(panel, params):
    lb, n = int(params.get("lookback", 5)), int(params.get("n", 20))
    ret = panel["adj_close"] / panel["adj_close"].shift(lb) - 1
    mask = rebalance_mask(panel["close"].index, "W")
    return top_n_equal(ret, panel["eligible"], n, mask, ascending=True)
