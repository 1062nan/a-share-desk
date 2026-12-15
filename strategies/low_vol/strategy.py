from strategies.common import rebalance_mask, top_n_equal

GRID = {"window": [20, 60, 120], "n": [10, 20, 30]}


def signals(panel, params):
    win, n = int(params.get("window", 60)), int(params.get("n", 20))
    r = panel["adj_close_raw"].pct_change(fill_method=None)
    vol = r.rolling(win, min_periods=int(win * 0.8)).std()
    mask = rebalance_mask(panel["close"].index, "M")
    return top_n_equal(vol, panel["eligible"], n, mask, ascending=True)
