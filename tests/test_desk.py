import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from backtests import ashare, engine
from risk import engine as risk


# ---------------- 风控墙 ----------------
def acct(**kw):
    base = dict(equity=100_000, cash=100_000, peak_equity=100_000)
    base.update(kw)
    return risk.Account(**base)


def test_risk_sizes_by_stop_and_rounds_to_lot():
    qty, why = risk.check(risk.Proposal("000001", "buy", 11.0, 10.6, 11.7, "平安银行"), acct(), "2026-12-15")
    # 0.5% * 100000 / 0.4 = 1250 -> 单票上限 20% = 1818 -> 取 1250 -> 一手取整 1200
    assert why == "APPROVED" and qty == 1200


def test_risk_rejects_low_reward():
    qty, why = risk.check(risk.Proposal("000001", "buy", 11.0, 10.6, 11.3), acct(), "2026-12-15")
    assert qty == 0 and "reward" in why


def test_risk_no_short_and_t_plus_1():
    a = acct(positions={"600000": {"qty": 1000, "buy_date": "2026-12-15"}})
    assert risk.check(risk.Proposal("601318", "sell", 50, 52, 45), a, "2026-12-15")[0] == 0
    q, why = risk.check(risk.Proposal("600000", "sell", 8, 9, 7), a, "2026-12-15")
    assert q == 0 and "T+1" in why
    q, why = risk.check(risk.Proposal("600000", "sell", 8, 9, 7), a, "2026-12-16")
    assert q == 1000


def test_risk_blocks_st_star_limitup_daily_loss_halt(monkeypatch):
    assert "ST" in risk.check(risk.Proposal("600001", "buy", 5, 4.8, 5.5, "*ST示例"), acct(), "d")[1]
    assert "limit-up" in risk.check(risk.Proposal("600000", "buy", 11.0, 10.5, 12.0), acct(), "d", prev_close=10.0)[1]
    assert "daily loss" in risk.check(risk.Proposal("600000", "buy", 10, 9.5, 11), acct(pnl_today=-2000), "d")[1]
    assert "halted" in risk.check(risk.Proposal("600000", "buy", 10, 9.5, 11), acct(halted=True), "d")[1]
    monkeypatch.setattr(risk, "ALLOW_STAR", False)
    assert "STAR" in risk.check(risk.Proposal("688981", "buy", 50, 47.5, 55), acct(), "d")[1]
    monkeypatch.setattr(risk, "ALLOW_CHINEXT", False)
    assert "ChiNext" in risk.check(risk.Proposal("302132", "buy", 50, 48, 54), acct(), "d")[1]


def test_risk_below_one_lot_rejected():
    q, why = risk.check(risk.Proposal("600519", "buy", 1500, 1400, 1700), acct(equity=10_000, cash=10_000, peak_equity=10_000), "d")
    assert q == 0 and "lot" in why


def test_risk_max_positions():
    pos = {f"60000{i}": {"qty": 100, "buy_date": "x"} for i in range(risk.MAX_POSITIONS)}
    assert "too many" in risk.check(risk.Proposal("000001", "buy", 11, 10.6, 11.7), acct(positions=pos), "d")[1]


# ---------------- A股规则 ----------------
def test_fees_min_commission_and_stamp_duty_dates():
    assert ashare.fees("buy", 10_000, "2024-01-02") == pytest.approx(5 + 0.1)          # 佣金最低 5 元 + 过户费
    assert ashare.fees("sell", 10_000, "2024-01-02") == pytest.approx(5 + 0.1 + 5)     # + 印花税 0.05%
    assert ashare.fees("sell", 10_000, "2023-01-03") == pytest.approx(5 + 0.1 + 10)    # 减半前 0.1%
    assert ashare.fees("sell", 10_000, "2020-01-03") == pytest.approx(5 + 0.2 + 10)    # 过户费 0.002%


def test_limits_by_board_and_date():
    assert ashare.board("302132") == "chinext" and ashare.board_label("302132") == "创业板"
    assert ashare.board("689009") == "star" and ashare.board_label("689009") == "科创板"
    assert ashare.limit_pct("600000", "2024-01-02") == 0.10
    assert ashare.limit_pct("600001", "2024-01-02", is_st=True) == 0.05
    assert ashare.limit_pct("300750", "2020-08-21") == 0.10
    assert ashare.limit_pct("300750", "2020-08-21", is_st=True) == 0.05
    assert ashare.limit_pct("300750", "2020-08-24") == 0.20
    assert ashare.limit_pct("300750", "2024-01-02", is_st=True) == 0.20
    assert ashare.limit_pct("302132", "2024-01-02") == 0.20
    assert ashare.limit_pct("688981", "2024-01-02") == 0.20
    assert ashare.limit_pct("688981", "2024-01-02", is_st=True) == 0.20
    assert ashare.limit_prices("600000", "2024", 10.0) == (11.0, 9.0)


def test_open_fill_feasibility():
    assert not ashare.can_buy_at_open("600000", "2024", 10.0, 11.0, 11.0, 10.8)   # 涨停开盘
    assert ashare.can_buy_at_open("600000", "2024", 10.0, 10.5, 11.0, 10.2)
    assert not ashare.can_sell_at_open("600000", "2024", 10.0, 9.0, 9.2, 9.0)     # 跌停开盘
    assert not ashare.can_buy_at_open("600001", "2024", 10.0, 10.5, 10.5, 10.5)   # 一字板（ST 5%）


def test_lot_round():
    assert ashare.lot_round("600000", 1299) == 1200
    assert ashare.lot_round("302132", 290) == 200
    assert ashare.lot_round("688981", 199) == 0 and ashare.lot_round("688981", 257) == 257
    assert ashare.lot_round("689009", 201) == 201


# ---------------- 回测引擎（合成数据）----------------
def synth_panel(n=10, codes=("600000",), opens=None):
    dates = pd.Index([f"2024-01-{i+2:02d}" for i in range(n)], name="date")
    o = pd.DataFrame({c: (opens if opens is not None else np.full(n, 10.0)) for c in codes}, index=dates)
    p = {"open": o, "high": o * 1.02, "low": o * 0.98, "close": o.copy(), "volume": o * 0 + 1e6,
         "amount": o * 0 + 1e9, "turnover": o * 0, "hfq_factor": o * 0 + 1.0}
    p["has_bar"] = p["close"].notna()
    p["close_ff"] = p["close"].ffill(); p["factor_ff"] = p["hfq_factor"].ffill()
    p["preclose"] = p["close_ff"].shift(1)
    p["adj_close"] = p["close_ff"]; p["adj_close_raw"] = p["close"]; p["eligible"] = p["has_bar"]
    p["_last_bar_pos"] = {c: n - 1 for c in codes}
    p["bench"] = pd.Series(1000.0, index=dates)
    return p


def test_engine_fills_next_open_with_costs():
    p = synth_panel()
    w = pd.DataFrame(0.0, index=p["close"].index, columns=["600000"])
    w.iloc[0] = 0.5
    res = engine.run(p, w, init_cash=100_000)
    f = res.fills.iloc[0]
    assert f["date"] == "2024-01-03"                       # 信号 T 日，T+1 成交
    assert f["price"] == pytest.approx(10.0 * 1.001)       # 滑点
    assert f["qty"] % 100 == 0 and f["fee"] >= 5           # 一手 & 最低佣金
    assert res.equity.iloc[-1] < 100_000                   # 价格不动，只有成本 -> 亏钱


def test_engine_blocks_limit_up_buy():
    opens = np.array([10.0, 11.0, 11.0, 11.0, 11.0])       # 第二天起涨停开盘
    p = synth_panel(n=5, opens=opens)
    p["close"].iloc[1:] = 11.0
    p["close_ff"] = p["close"]; p["preclose"] = p["close"].shift(1)
    p["preclose"].iloc[1] = 10.0
    p["preclose"].iloc[2:] = 10.0                           # 连续"涨停开盘"
    w = pd.DataFrame(1.0, index=p["close"].index, columns=["600000"])
    res = engine.run(p, w, init_cash=100_000)
    assert len(res.fills) == 0


def test_engine_t_plus_1_no_same_day_roundtrip():
    p = synth_panel(n=6)
    w = pd.DataFrame(0.0, index=p["close"].index, columns=["600000"])
    w.iloc[0] = 0.5; w.iloc[1] = 0.0
    res = engine.run(p, w, init_cash=100_000)
    buys = res.fills[res.fills.side == "buy"]; sells = res.fills[res.fills.side == "sell"]
    assert sells.iloc[0]["date"] > buys.iloc[0]["date"]


def test_engine_suspension_blocks_trade():
    p = synth_panel(n=6)
    p["has_bar"].iloc[1] = False
    w = pd.DataFrame(0.0, index=p["close"].index, columns=["600000"])
    w.iloc[0:] = 0.5
    res = engine.run(p, w, init_cash=100_000)
    assert res.fills.iloc[0]["date"] == "2024-01-04"       # 停牌日跳过，次日补单


def test_truncate_keeps_only_past():
    p = synth_panel(n=8)
    t = engine.truncate(p, "2024-01-05")
    assert t["close"].index[-1] == "2024-01-05" and len(t["bench"]) == 4


def test_risk_edge_cases_and_star_boundary(monkeypatch):
    # 止损 <= 0 或 权益 <= 0 被拒
    assert "wrong side" in risk.check(risk.Proposal("000001", "buy", 10.0, 0.0, 12.0), acct(), "d")[1]
    assert "wrong side" in risk.check(risk.Proposal("000001", "buy", 10.0, -1.0, 12.0), acct(), "d")[1]
    assert "non-positive equity" in risk.check(risk.Proposal("000001", "buy", 10.0, 9.5, 12.0), acct(equity=0, cash=0), "d")[1]
    # 回撤熔断 (equity <= 0.9 * peak)
    assert "drawdown halt" in risk.check(risk.Proposal("000001", "buy", 10.0, 9.5, 12.0), acct(equity=90_000, cash=90_000, peak_equity=100_000), "d")[1]
    # 单票上限 20% 截断 (100000 * 20% / 10 = 2000; 若止损很近 9.99, 风险仓位=50000 股 -> 被单票上限封顶为 2000 股)
    q, why = risk.check(risk.Proposal("000001", "buy", 10.0, 9.99, 10.10), acct(), "d")
    assert why == "APPROVED" and q == 2000
    # 总敞口上限截断 (已占用 95000, 仅剩 5000 room -> 500 股)
    q, why = risk.check(risk.Proposal("000001", "buy", 10.0, 9.5, 11.0), acct(exposure=95_000, cash=10_000), "d")
    assert why == "APPROVED" and q == 500
    assert "exposure" in risk.check(risk.Proposal("000001", "buy", 10.0, 9.5, 11.0), acct(exposure=100_000, cash=10_000), "d")[1]
    # 北交所默认禁止 & 已持仓禁止
    assert "Beijing" in risk.check(risk.Proposal("830799", "buy", 10.0, 9.5, 11.0), acct(), "d")[1]
    assert "Beijing" in risk.check(risk.Proposal("920001", "buy", 10.0, 9.5, 11.0), acct(), "d")[1]
    assert "already holding" in risk.check(risk.Proposal("000001", "buy", 10.0, 9.5, 11.0), acct(positions={"000001": {"qty": 100, "buy_date": "x"}}), "d")[1]
    # 创业板 302132 与科创板 688/689 默认放行：200 股门槛与 1 股递增边界
    assert risk.board("302132") == "chinext"
    q_cy, why_cy = risk.check(risk.Proposal("302132", "buy", 50.0, 48.0, 54.0, "中航成飞"), acct(), "d")
    assert why_cy == "APPROVED" and q_cy == 200
    # 0.5% * 100000 / 2.5 = 200 股 -> 正好 200 股通过（无需 monkeypatch，默认 ALLOW_STAR=True）
    q, why = risk.check(risk.Proposal("688981", "buy", 50.0, 47.5, 55.0), acct(), "d")
    assert why == "APPROVED" and q == 200
    # 0.5% * 100000 / 2.25 = 222.2 -> 科创板 222 股（1 股递增，而非整百 200）
    q2, why2 = risk.check(risk.Proposal("689009", "buy", 50.0, 47.75, 55.0), acct(), "d")
    assert why2 == "APPROVED" and q2 == 222
    # 0.5% * 100000 / 2.6 = 192.3 -> 低于 200 股被拒
    q, why = risk.check(risk.Proposal("688981", "buy", 50.0, 47.4, 55.0), acct(), "d")
    assert q == 0 and "lot" in why


def test_risk_engine_static_no_ai_or_network_imports():
    import ast
    from pathlib import Path

    src = Path(risk.__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    forbidden = {"google", "genai", "openai", "anthropic", "requests", "urllib", "http", "httpx", "aiohttp", "socket"}
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.update(alias.name.split("."))
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.update(node.module.split("."))
    assert not (imported & forbidden), f"risk/engine.py contains forbidden imports: {imported & forbidden}"


# ---------------- 纸面账户 ----------------
def _write_csv(data_dir, code, rows):
    d = data_dir / "daily"
    d.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(d / f"{code}.csv", index=False)


def test_paper_execution_t_plus_1_limits_ex_rights_and_star(tmp_path):
    from desk import paper

    # 主板 600000：Day1 正常买；Day2 涨停开盘不可买；Day3 跌停开盘不可卖；Day4 正常卖 & 除权 1->1.5
    _write_csv(tmp_path, "600000", [
        {"date": "2024-01-02", "open": 10.0, "high": 10.2, "low": 9.8, "close": 10.0, "volume": 1e6, "amount": 1e8, "turnover": 0.01, "hfq_factor": 1.0},
        {"date": "2024-01-03", "open": 11.0, "high": 11.0, "low": 10.9, "close": 11.0, "volume": 1e6, "amount": 1e8, "turnover": 0.01, "hfq_factor": 1.0},
        {"date": "2024-01-04", "open": 9.9,  "high": 10.0, "low": 9.9,  "close": 9.9,  "volume": 1e6, "amount": 1e8, "turnover": 0.01, "hfq_factor": 1.0},
        {"date": "2024-01-05", "open": 7.0,  "high": 7.2,  "low": 6.9,  "close": 7.1,  "volume": 1e6, "amount": 1e8, "turnover": 0.01, "hfq_factor": 1.5},
    ])
    # 科创板 688981：测试资金略紧时逐股减仓（从 220 减到 201 仍成交，而非直接减 200 到 20）
    _write_csv(tmp_path, "688981", [
        {"date": "2024-01-02", "open": 10.0, "high": 10.2, "low": 9.8, "close": 10.0, "volume": 1e6, "amount": 1e8, "turnover": 0.01, "hfq_factor": 1.0},
    ])

    a = {"init_cash": 100_000.0, "cash": 100_000.0, "positions": {}, "peak_equity": 100_000.0, "equity": 100_000.0}
    # 1) 买入成交
    f1 = paper.execute_pending(a, [{"code": "600000", "name": "浦发", "side": "buy", "qty": 1000, "stop": 9.0, "target": 12.0}], "2024-01-02", tmp_path)
    assert f1[0]["qty"] == 1000 and "filled" in f1[0]["note"]
    assert a["positions"]["600000"]["buy_date"] == "2024-01-02"

    # 2) 当日 T+1 卖出被拦截
    f_t1 = paper.execute_pending(a, [{"code": "600000", "name": "浦发", "side": "sell", "qty": 1000}], "2024-01-02", tmp_path)
    assert f_t1[0]["qty"] == 0 and "T+1" in f_t1[0]["note"]

    # 3) 涨停开盘买单拦截
    _write_csv(tmp_path, "600001", [
        {"date": "2024-01-02", "open": 10.0, "high": 10.0, "low": 10.0, "close": 10.0, "volume": 1e6, "amount": 1e8, "turnover": 0.01, "hfq_factor": 1.0},
        {"date": "2024-01-03", "open": 11.0, "high": 11.0, "low": 11.0, "close": 11.0, "volume": 1e6, "amount": 1e8, "turnover": 0.01, "hfq_factor": 1.0},
    ])
    f_lu = paper.execute_pending(a, [{"code": "600001", "side": "buy", "qty": 100, "stop": 9.0, "target": 12.0}], "2024-01-03", tmp_path)
    assert f_lu[0]["qty"] == 0 and "limit-up" in f_lu[0]["note"]

    # 4) 跌停开盘卖单拦截
    f_ld = paper.execute_pending(a, [{"code": "600000", "side": "sell", "qty": 1000}], "2024-01-04", tmp_path)
    assert f_ld[0]["qty"] == 0 and "limit-down" in f_ld[0]["note"]

    # 5) 除权调整 (factor 1.0 -> 1.5, qty 1000 -> 1500, stop 9.0 -> 6.0, target 12.0 -> 8.0)
    mv = paper.mark(a, "2024-01-05", tmp_path)
    assert a["positions"]["600000"]["qty"] == pytest.approx(1500.0)
    assert a["positions"]["600000"]["stop"] == pytest.approx(6.0)
    assert a["positions"]["600000"]["target"] == pytest.approx(8.0)
    assert mv == pytest.approx(1500.0 * 7.1)

    # 6) 次日正常卖出平仓，含印花税与过户费并记账盈亏
    cash_before = a["cash"]
    f_sell = paper.execute_pending(a, [{"code": "600000", "side": "sell", "qty": 1500, "why": "target"}], "2024-01-05", tmp_path)
    assert f_sell[0]["qty"] == pytest.approx(1500.0) and f_sell[0]["fee"] > 5 and a["cash"] > cash_before
    assert "600000" not in a["positions"]

    # 7) 科创板资金略紧时逐步减仓：目标 250 股，现金仅够买 ~205 股（含滑点与最低5元佣金）
    a_star = {"init_cash": 2065.0, "cash": 2065.0, "positions": {}, "peak_equity": 2065.0, "equity": 2065.0}
    f_star = paper.execute_pending(a_star, [{"code": "688981", "side": "buy", "qty": 250, "stop": 9.0, "target": 12.0}], "2024-01-02", tmp_path)
    assert 200 <= f_star[0]["qty"] <= 206 and "filled" in f_star[0]["note"]


# ---------------- 未来函数检查与看板 ----------------
def test_lookahead_check_catches_peeking():
    from types import SimpleNamespace
    from backtests import run as runner

    p = synth_panel(n=10, codes=("600000", "000001"))
    p["adj_close"].iloc[5] = 20.0
    causal = SimpleNamespace(signals=lambda pnl, prm: (pnl["adj_close"] > 0).astype(float) * 0.5)
    peeking = SimpleNamespace(signals=lambda pnl, prm: (pnl["adj_close"].shift(-1).fillna(0) > 15).astype(float) * 0.5)
    assert runner.lookahead_check(causal, {}, p, "2024-01-06")["ok"] is True
    assert runner.lookahead_check(peeking, {}, p, "2024-01-06")["ok"] is False


def test_dashboard_render_empty_brief_and_xss():
    from desk import dashboard

    empty_html = dashboard.render({})
    assert "A股 AI 研究交易台" in empty_html

    xss = "<script>alert(1)</script>"
    html_out = dashboard.render({"brief": f"今日晨报 {xss}", "halt": {"halted": True, "reasons": [xss]}})
    assert "盘前晨报" in html_out
    assert xss not in html_out
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html_out


# ---------------- Verifier 发现的回归测试 ----------------
def test_engine_deterministic_across_hash_seeds():
    import json
    import os
    import subprocess
    import sys

    script = """
import json, numpy as np, pandas as pd
from backtests import engine
codes = [f"6000{i:02d}" for i in range(10)]
dates = pd.Index([f"2024-01-{i+2:02d}" for i in range(6)], name="date")
o = pd.DataFrame(10.0, index=dates, columns=codes)
p = {"open": o, "high": o * 1.02, "low": o * 0.98, "close": o.copy(), "volume": o * 0 + 1e6,
     "amount": o * 0 + 1e9, "turnover": o * 0, "hfq_factor": o * 0 + 1.0}
p["has_bar"] = p["close"].notna()
p["close_ff"] = p["close"].ffill(); p["factor_ff"] = p["hfq_factor"].ffill()
p["preclose"] = p["close_ff"].shift(1)
p["adj_close"] = p["close_ff"]; p["adj_close_raw"] = p["close"]; p["eligible"] = p["has_bar"]
p["_last_bar_pos"] = {c: 5 for c in codes}
p["bench"] = pd.Series(1000.0, index=dates)
w = pd.DataFrame(0.25, index=dates, columns=codes)  # 等权且总权重 > 1.0，触发归一化与现金约束
res = engine.run(p, w, init_cash=50_000)
print(json.dumps({"eq": float(res.equity.iloc[-1]), "fills": res.fills.to_dict("records")}))
"""
    outs = []
    for seed in ("1", "999"):
        env = {**os.environ, "PYTHONHASHSEED": seed}
        r = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True, env=env)
        outs.append(json.loads(r.stdout))
    assert outs[0] == outs[1]


def test_engine_ex_rights_no_spurious_sell():
    dates = pd.Index([f"2024-01-0{i+2}" for i in range(5)], name="date")
    # Day 0-1: 价格 10.0, factor 1.0; Day 2 起 1 拆 2 除权: 价格 5.0, factor 2.0
    px = np.array([10.0, 10.0, 5.0, 5.0, 5.0])
    fac = np.array([1.0, 1.0, 2.0, 2.0, 2.0])
    o = pd.DataFrame({"600000": px}, index=dates)
    f = pd.DataFrame({"600000": fac}, index=dates)
    p = {"open": o, "high": o * 1.02, "low": o * 0.98, "close": o.copy(), "volume": o * 0 + 1e6,
         "amount": o * 0 + 1e9, "turnover": o * 0, "hfq_factor": f}
    p["has_bar"] = p["close"].notna()
    p["close_ff"] = p["close"].ffill(); p["factor_ff"] = p["hfq_factor"].ffill()
    p["preclose"] = p["close_ff"].shift(1) * p["factor_ff"].shift(1) / p["factor_ff"]
    p["adj_close"] = p["close_ff"] * p["factor_ff"]
    p["adj_close_raw"] = p["close"] * p["hfq_factor"]
    p["eligible"] = p["has_bar"]
    p["_last_bar_pos"] = {"600000": 4}
    p["bench"] = pd.Series(1000.0, index=dates)

    w = pd.DataFrame(0.5, index=dates, columns=["600000"])
    res = engine.run(p, w, init_cash=100_000)
    # 仅在 Day 1 买入一次；除权日(Day 2)不应因 cur_w 虚高触发虚假部分卖出
    assert len(res.fills) == 1 and res.fills.iloc[0]["side"] == "buy"


def test_paper_execute_pending_adjusts_ex_rights_before_sell(tmp_path):
    from desk import paper

    _write_csv(tmp_path, "600000", [
        {"date": "2024-01-02", "open": 10.0, "high": 10.2, "low": 9.8, "close": 10.0, "volume": 1e6, "amount": 1e8, "turnover": 0.01, "hfq_factor": 1.0},
        {"date": "2024-01-03", "open": 7.0,  "high": 7.2,  "low": 6.8, "close": 7.0,  "volume": 1e6, "amount": 1e8, "turnover": 0.01, "hfq_factor": 1.5},
    ])
    a = {"init_cash": 100_000.0, "cash": 100_000.0, "positions": {}, "peak_equity": 100_000.0, "equity": 100_000.0}
    paper.execute_pending(a, [{"code": "600000", "side": "buy", "qty": 1000, "stop": 9.0, "target": 12.0}], "2024-01-02", tmp_path)
    # 不预先调用 mark()，直接在除权日 execute_pending 卖出 -> 必须卖出除权后的 1500 股而非 1000 股
    fills = paper.execute_pending(a, [{"code": "600000", "side": "sell", "qty": 1000, "why": "exit"}], "2024-01-03", tmp_path)
    assert fills[0]["qty"] == pytest.approx(1500.0)
    assert "600000" not in a["positions"]


def test_rebalance_mask_iso_year_boundary():
    from strategies.common import rebalance_mask

    # 2024-12-30 (周一) 与 2025-01-02 (周四) 同属 ISO 2025年第1周，不应在周四重复调仓
    idx = pd.Index(["2024-12-30", "2024-12-31", "2025-01-02", "2025-01-03", "2025-01-06"])
    m = rebalance_mask(idx, "W")
    assert list(m.values) == [True, False, False, False, True]


def test_fetch_one_schema_empty_factor_and_universe_merge(tmp_path, monkeypatch):
    from data import fetch as dfetch

    class FakeResp:
        def __init__(self, status_code, text):
            self.status_code = status_code
            self.text = text

        def raise_for_status(self):
            if self.status_code >= 400:
                raise RuntimeError(f"http {self.status_code}")

    class FakeSess:
        def get(self, url, timeout=20):
            if "hfq" in url:
                if "600519" in url:
                    return FakeResp(200, 'var sh600519hfq={"total":2,"data":[{"d":"2024-01-02", "f":"8.25"},{"d":"1900-01-01", "f":"1.0"}]}\n')
                return FakeResp(200, "var f={data:[]}\n")  # 空复权因子 -> 回落为 1.0
            return FakeResp(200, 'var S="dummy_encoded";')

    class FakeMR:
        def call(self, fn, payload):
            return [
                {"date": "2024-01-02T00:00:00.000Z", "open": 10.123, "high": 10.5, "low": 9.9, "close": 10.2, "volume": 1000, "amount": 10200},
                {"date": "2014-12-31T00:00:00.000Z", "open": 9.0, "high": 9.0, "low": 9.0, "close": 9.0, "volume": 100, "amount": 900},
            ]

    monkeypatch.setattr(dfetch, "_worker", lambda: (FakeSess(), FakeMR()))
    res = dfetch.fetch_one("600005", "2015-01-01", "2026-12-15", skip_existing=False, data_dir=tmp_path)
    assert res["status"] == "ok" and res["rows"] == 1
    out = pd.read_csv(tmp_path / "daily" / "600005.csv")
    assert list(out.columns) == dfetch.COLS
    assert out["date"].iloc[0] == "2024-01-02"
    assert out["open"].iloc[0] == pytest.approx(10.12)
    assert out["hfq_factor"].iloc[0] == pytest.approx(1.0)
    assert dfetch.fetch_one("600005", "2015-01-01", "2026-12-15", skip_existing=True, data_dir=tmp_path)["status"] == "skipped"

    res2 = dfetch.fetch_one("600519", "2015-01-01", "2026-12-15", skip_existing=False, data_dir=tmp_path)
    assert res2["status"] == "ok"
    out2 = pd.read_csv(tmp_path / "daily" / "600519.csv")
    assert out2["hfq_factor"].iloc[0] == pytest.approx(8.25)

    # universe 合并隔离：hs300 不应吞并 previous universe 里的 listed/delisted
    u_path = tmp_path / "universe.csv"
    pd.DataFrame([
        {"code": "600519", "name": "茅台", "source": "listed"},
        {"code": "600005", "name": "武钢", "source": "delisted"},
        {"code": "000002", "name": "万科", "source": "hs300"},
    ]).to_csv(u_path, index=False)
    cur_hs300 = pd.DataFrame([{"code": "600519", "name": "茅台", "source": "hs300"}])
    merged = dfetch.merge_universe(cur_hs300, u_path, "hs300")
    assert set(merged["code"]) == {"600519", "000002"}


def test_load_panel_board_filter_and_bench_select(tmp_path):
    pd.DataFrame({"trade_date": ["2024-01-02", "2024-01-03"]}).to_csv(tmp_path / "calendar.csv", index=False)
    pd.DataFrame({"date": ["2024-01-02", "2024-01-03"], "close": [3500.0, 3550.0]}).to_csv(tmp_path / "bench_000300.csv", index=False)
    pd.DataFrame({"date": ["2024-01-02", "2024-01-03"], "close": [2100.0, 2150.0]}).to_csv(tmp_path / "bench_399006.csv", index=False)
    pd.DataFrame({"date": ["2024-01-02", "2024-01-03"], "close": [950.0, 980.0]}).to_csv(tmp_path / "bench_000688.csv", index=False)
    for code in ("600519", "302132", "688981"):
        _write_csv(tmp_path, code, [
            {"date": "2024-01-02", "open": 10.0, "high": 10.5, "low": 9.9, "close": 10.2, "volume": 1000, "amount": 1e5, "turnover": 0.01, "hfq_factor": 1.0},
            {"date": "2024-01-03", "open": 10.2, "high": 10.6, "low": 10.0, "close": 10.4, "volume": 1200, "amount": 1.2e5, "turnover": 0.01, "hfq_factor": 1.0},
        ])
    p_cy = engine.load_panel(start="2024-01-01", data_dir=tmp_path, boards=["chinext"], bench_code="399006")
    assert list(p_cy["close"].columns) == ["302132"]
    assert p_cy["bench_code"] == "399006"
    assert p_cy["bench"].iloc[-1] == pytest.approx(2150.0)

    p_star = engine.load_panel(start="2024-01-01", data_dir=tmp_path, boards=["star"], bench_code="000688")
    assert list(p_star["close"].columns) == ["688981"]
    assert p_star["bench"].iloc[-1] == pytest.approx(980.0)


def test_tencent_index_quotes_avoids_000688_collision(monkeypatch):
    import requests
    from desk import jobs

    class FakeResp:
        encoding = "gbk"
        text = (
            'v_sh000300="1~沪深300~000300~3991.33~4000.00~3995.00";'
            'v_sz399006="1~创业板指~399006~2329.16~2300.00~2310.00";'
            'v_sz000688="1~盛达资源~000688~15.00~14.80~14.90";'
            'v_sh000688="1~科创50~000688~1343.80~1330.00~1335.00";'
        )

    monkeypatch.setattr(requests, "get", lambda *a, **kw: FakeResp())
    out = jobs.tencent_index_quotes()
    assert out["csi300"]["price"] == pytest.approx(3991.33)
    assert out["chinext"]["price"] == pytest.approx(2329.16)
    assert out["star50"]["name"] == "科创50"
    assert out["star50"]["price"] == pytest.approx(1343.80)


def test_dashboard_renders_boards_indices_and_permissions():
    from desk import dashboard

    html_out = dashboard.render({
        "indices": {
            "csi300": {"code": "000300", "name": "沪深300", "price": 3991.33, "chg_pct": -0.0022},
            "chinext": {"code": "399006", "name": "创业板指", "price": 2329.16, "chg_pct": 0.0127},
            "star50": {"code": "000688", "name": "科创50", "price": 1343.80, "chg_pct": 0.0104},
        },
        "positions": [{"code": "302132", "name": "中航成飞", "board": "chinext", "board_label": "创业板", "qty": 200}],
        "proposals": [{"code": "688981", "name": "中芯国际", "board": "star", "board_label": "科创板", "side": "buy", "qty": 200, "decision": "APPROVED", "reason": "APPROVED"}],
        "data_health": {"board_counts": {"main": 3404, "chinext": 1454, "star": 623}},
        "risk_limits": {"ALLOW_CHINEXT": True, "ALLOW_STAR": True, "ALLOW_BSE": False, "ALLOW_ST": False},
    })
    for expected in ("创业板指", "科创50", "2,329.16", "1,343.80", "创业板", "科创板", "3,404", "1,454", "623", "创业板 开", "科创板 开", "北交所 关"):
        assert expected in html_out


def test_personal_desk_analysis_dd_floor_corr_and_odd_lot(tmp_path):
    from desk import personal

    dates = pd.bdate_range("2026-01-01", periods=80).strftime("%Y-%m-%d")
    rng = np.random.default_rng(7)
    base_ret = rng.normal(0.001, 0.02, size=80)
    p1 = 20.0 * np.cumprod(1.0 + base_ret)
    p2 = 30.0 * np.cumprod(1.0 + base_ret + rng.normal(0.0, 0.001, size=80))
    p3 = 40.0 * np.cumprod(1.0 + rng.normal(0.0, 0.02, size=80))
    p4 = 25.0 * np.cumprod(1.0 + rng.normal(0.0, 0.02, size=80))

    for code, closes in (("600001", p1), ("600002", p2), ("688001", p3), ("300001", p4)):
        _write_csv(tmp_path, code, [
            {
                "date": d,
                "open": round(float(c * 0.995), 2),
                "high": round(float(c * 1.02), 2),
                "low": round(float(c * 0.98), 2),
                "close": round(float(c), 2),
                "volume": 1e6,
                "amount": 1e8,
                "turnover": 0.02,
                "hfq_factor": 1.0,
            }
            for d, c in zip(dates, closes)
        ])

    cfg = {
        "title": "测试 <script>alert(1)</script>",
        "cash": 50_000.0,
        "limits": {"max_further_drawdown": 0.15, "target_max_positions": 4},
        "holdings": [
            {"code": "600001", "name": "航天甲", "sector": "航天", "cost": 25.0, "qty": 1000},
            {"code": "600002", "name": "航天乙", "sector": "航天", "cost": 35.0, "qty": 1000},
            {"code": "688001", "name": "芯片碎仓", "sector": "芯片", "cost": 45.0, "qty": 100},
        ],
        "watchlist": [
            {"code": "300001", "name": "创业自选", "sector": "CPO"},
        ],
    }
    rep = personal.analyze_personal(cfg, data_dir=tmp_path, live=False)
    acc = rep["account"]
    assert acc["holdings_count"] == 3
    assert acc["floor_breached"] is False
    assert acc["equity_floor"] == pytest.approx(round(acc["equity"] * 0.85, 2))
    assert acc["total_2atr_stop_risk"] > 0
    assert any(p["both_held"] and {p["code_a"], p["code_b"]} == {"600001", "600002"} and p["corr"] > 0.90 for p in rep["redundant_pairs"])
    star_row = next(r for r in rep["holdings"] if r["code"] == "688001")
    assert "不足200股碎仓" in star_row["odd_lot_note"]
    assert rep["watchlist"][0]["sizing_decision"] == "APPROVED"

    # 若基准权益远高于当前权益 -> 触发 15% 硬地板熔断
    cfg_breach = {**cfg, "baseline_equity": acc["equity"] * 1.25}
    rep_breach = personal.analyze_personal(cfg_breach, data_dir=tmp_path, live=False)
    assert rep_breach["account"]["floor_breached"] is True
    assert "floor breached" in rep_breach["watchlist"][0]["sizing_reason"]

    html_out = personal.render_html(rep)
    assert "<script>alert(1)</script>" not in html_out
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html_out


def test_personal_sizing_floor_cap_and_star_lot():
    from desk.personal import PersonalLimits, size_personal_buy

    lim = PersonalLimits()
    # 1) 触发 15% 回撤地板直接熔断
    q, why = size_personal_buy("300750", 200.0, 190.0, 220.0, equity=400_000, cash=50_000, equity_floor=400_067, open_positions=2, limits=lim)
    assert q == 0 and "15% drawdown floor" in why

    # 2) 默认不因目标持仓只数拦截新买点；仅在显式开启 block_buy_at_max_positions=True 时拦截
    q, why = size_personal_buy("300750", 200.0, 190.0, 220.0, equity=500_000, cash=50_000, equity_floor=400_000, open_positions=4, limits=lim)
    assert why == "APPROVED" and q == 200
    lim_cap = PersonalLimits(block_buy_at_max_positions=True)
    q, why = size_personal_buy("300750", 200.0, 190.0, 220.0, equity=500_000, cash=50_000, equity_floor=400_000, open_positions=4, limits=lim_cap)
    assert q == 0 and "target cap" in why

    # 3) 单票 30% 上限截断：equity=100k, cash=100k, entry=10, stop=9.99 -> 按风险可买 15000 股，被 30% 单票上限卡在 3000 股
    q, why = size_personal_buy("000001", 10.0, 9.99, 10.1, equity=100_000, cash=100_000, equity_floor=80_000, open_positions=1, limits=lim)
    assert why == "APPROVED" and q == 3000

    # 4) 科创板 200 股起 + 1 股递增：0.015 * 100000 / 3.5 = 428.57 -> 428 股；低于 200 股被拒
    q, why = size_personal_buy("688981", 50.0, 46.5, 56.0, equity=100_000, cash=100_000, equity_floor=80_000, open_positions=1, limits=lim)
    assert why == "APPROVED" and q == 428
    q, why = size_personal_buy("688981", 50.0, 40.0, 70.0, equity=100_000, cash=100_000, equity_floor=80_000, open_positions=1, limits=lim)
    assert q == 0 and "board lot" in why


def test_valid_sell_qty_star_and_main_rules():
    from desk.personal import valid_sell_qty

    q_star_310, note_310 = valid_sell_qty("688981", 310, 0.5)
    assert q_star_310 == 310 and "≥200" in note_310

    q_star_500, _ = valid_sell_qty("688981", 500, 0.5)
    assert q_star_500 == 250

    q_star_100, _ = valid_sell_qty("688001", 100, 0.5)
    assert q_star_100 == 100

    q_main_1200, _ = valid_sell_qty("600519", 1200, 0.5)
    assert q_main_1200 == 600


def test_personal_next_day_plan_actions_and_after_preview(tmp_path):
    from desk import personal

    dates = pd.bdate_range("2026-01-01", periods=80).strftime("%Y-%m-%d")
    pd.DataFrame({"trade_date": list(dates) + ["2026-04-23"]}).to_csv(tmp_path / "calendar.csv", index=False)
    rng = np.random.default_rng(11)
    base_ret = rng.normal(-0.002, 0.02, size=80)
    p1 = 30.0 * np.cumprod(1.0 + base_ret)
    p2 = 25.0 * np.cumprod(1.0 + base_ret + rng.normal(0.0, 0.001, size=80))
    p3 = 40.0 * np.cumprod(1.0 + rng.normal(0.0, 0.02, size=80))
    p4 = 20.0 * np.cumprod(1.0 + rng.normal(0.003, 0.015, size=80))
    p5 = 18.0 * np.cumprod(1.0 + rng.normal(0.002, 0.015, size=80))
    p6 = 50.0 * np.cumprod(1.0 + rng.normal(0.001, 0.02, size=80))

    for code, closes in (("600001", p1), ("600002", p2), ("688001", p3), ("600003", p4), ("600004", p5), ("300001", p6)):
        _write_csv(tmp_path, code, [
            {
                "date": d,
                "open": round(float(c * 0.995), 2),
                "high": round(float(c * 1.02), 2),
                "low": round(float(c * 0.98), 2),
                "close": round(float(c), 2),
                "volume": 1e6,
                "amount": 1e8,
                "turnover": 0.02,
                "hfq_factor": 1.0,
            }
            for d, c in zip(dates, closes)
        ])

    cfg = {
        "cash": 50_000.0,
        "limits": {"max_further_drawdown": 0.15, "target_max_positions": 4},
        "holdings": [
            {"code": "600001", "name": "航天甲", "sector": "航天", "cost": 35.0, "qty": 1000},
            {"code": "600002", "name": "航天乙", "sector": "航天", "cost": 30.0, "qty": 1000},
            {"code": "688001", "name": "芯片碎仓", "sector": "芯片", "cost": 45.0, "qty": 100},
            {"code": "600003", "name": "新能源", "sector": "新能源", "cost": 18.0, "qty": 2000},
            {"code": "600004", "name": "光电", "sector": "CPO", "cost": 16.0, "qty": 2000},
        ],
        "watchlist": [{"code": "300001", "name": "自选甲", "sector": "CPO"}],
    }
    rep = personal.analyze_personal(cfg, data_dir=tmp_path, live=False)
    plan = rep["next_day_plan"]
    assert plan["for_date"] == "2026-04-23"
    assert plan.get("headline")
    by_code = {a["code"]: a for a in plan["actions"]}
    assert by_code["688001"]["priority"] == 1 and by_code["688001"]["exec_type"] == "sell_now" and by_code["688001"]["suggested_qty"] == 100
    assert any(a["exec_type"] in ("sell_now", "sell_conditional") and a["code"] in ("600001", "600002") and a["suggested_qty"] > 0 for a in plan["actions"])
    assert by_code["300001"]["priority"] == 4 and by_code["300001"]["exec_type"] == "watch" and "暂不买" in by_code["300001"]["exec_label"]

    after = plan["after_priority_1_2"]
    assert after["cash"] > rep["account"]["cash"]
    assert after["total_2atr_stop_risk"] < rep["account"]["total_2atr_stop_risk"]
    assert after["holdings_count"] < rep["account"]["holdings_count"]

    md = personal.render_action_plan_md(rep)
    assert "次日操作指导清单" in md and "2026-04-23" in md and "今日一句话结论" in md
    html_out = personal.render_html(rep)
    assert "次日操作指导清单" in html_out and "执行 P1+P2 后预演" in html_out and "今日一句话结论" in html_out


def _seed_generic_data(data_dir: Path, codes: tuple[str, ...] = ("000001", "300750", "688981", "600519")):
    names_map = {"000001": "平安银行", "300750": "宁德时代", "688981": "中芯国际", "600519": "贵州茅台"}
    prices_map = {"000001": 12.5, "300750": 220.0, "688981": 115.0, "600519": 1520.0}
    dates = pd.bdate_range("2026-01-01", periods=70).strftime("%Y-%m-%d")
    data_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"trade_date": list(dates) + ["2026-04-10"]}).to_csv(data_dir / "calendar.csv", index=False)
    for bcode in ("000300", "000905", "399006", "000688"):
        pd.DataFrame({"date": dates, "close": [3000.0 + i for i in range(len(dates))]}).to_csv(
            data_dir / f"bench_{bcode}.csv", index=False
        )
    pd.DataFrame(
        [{"code": c, "name": names_map[c], "source": "core", "included": ""} for c in codes]
    ).to_csv(data_dir / "universe.csv", index=False)
    rng = np.random.default_rng(21)
    for c in codes:
        rets = rng.normal(0.001, 0.018, size=len(dates))
        series = prices_map[c] * np.cumprod(1.0 + rets)
        _write_csv(data_dir, c, [
            {
                "date": d,
                "open": round(float(px * 0.995), 2),
                "high": round(float(px * 1.02), 2),
                "low": round(float(px * 0.98), 2),
                "close": round(float(px), 2),
                "volume": 1e6,
                "amount": 1e8,
                "turnover": 0.02,
                "hfq_factor": 1.0,
            }
            for d, px in zip(dates, series)
        ])


def test_screenshot_parse_text_and_table(tmp_path):
    from desk import screenshot

    _seed_generic_data(tmp_path)
    txt = "平安银行 11.50 5000股；300750 宁德时代 成本210 500股；可用资金 10万"
    res = screenshot.parse_holdings_text(txt, data_dir=tmp_path, live=False)
    assert res["ok"] is True
    assert res["cash"] == 100000.0 and res["cash_source"] == "screenshot"
    by_code = {h["code"]: h for h in res["holdings"]}
    assert set(by_code) == {"000001", "300750"}
    assert by_code["000001"]["qty"] == 5000 and by_code["000001"]["cost"] == 11.5
    assert by_code["300750"]["qty"] == 500 and by_code["300750"]["cost"] == 210.0

    tsv = (
        "证券代码\t证券名称\t股票余额\t可用余额\t成本价\t当前价\t最新市值\t浮动盈亏\n"
        "688981\t中芯国际\t400\t400\t110.00\t115.00\t46000.00\t2000.00\n"
        "可用资金：8.5万"
    )
    res_tbl = screenshot.parse_holdings_text(tsv, data_dir=tmp_path, live=False)
    assert res_tbl["cash"] == 85000.0
    assert len(res_tbl["holdings"]) == 1
    assert res_tbl["holdings"][0]["code"] == "688981" and res_tbl["holdings"][0]["qty"] == 400


def test_screenshot_verify_swap_dedup_and_skip(tmp_path, monkeypatch):
    from desk import jobs, screenshot

    _seed_generic_data(tmp_path)
    monkeypatch.setattr(
        jobs,
        "tencent_quotes",
        lambda codes: {"000001": {"name": "平安银行", "price": 12.5, "preclose": 12.4, "open": 12.45}},
    )
    ext = screenshot.ScreenshotExtraction(
        broker_app="同花顺测试",
        total_assets=100000.0,
        total_market_value=24800.0,
        holdings=[
            # 故意把 cost 与 current_price 写反，检验实盘交叉校验自动修正
            screenshot.RawHolding(
                name="平安银行", code="", qty=2000, cost=12.40, current_price=15.00, market_value=24800.0, pnl=-5200.0
            ),
            # 翻页重复行
            screenshot.RawHolding(name="平安银行", code="000001", qty=2000),
            # 已清仓 0 股与非 A 股代码应自动过滤
            screenshot.RawHolding(name="宁德时代", code="300750", qty=0),
            screenshot.RawHolding(name="国债逆回购", code="204001", qty=100),
        ],
    )
    existing = {"holdings": [{"code": "688981", "name": "中芯国际", "sector": "半导体", "cost": 110.0, "qty": 400}]}
    res = screenshot.verify_and_normalize(ext, existing_cfg=existing, data_dir=tmp_path, live=True, merge_mode="merge")
    assert res["cash"] == 75200.0 and res["cash_source"] == "inferred_from_assets"
    assert len(res["skipped"]) == 2
    by_code = {h["code"]: h for h in res["holdings"]}
    assert by_code["000001"]["cost"] == 15.0 and by_code["000001"]["current_price"] == 12.4
    assert any("成本/现价" in w for w in by_code["000001"]["warnings"])
    assert by_code["688981"]["source"] == "existing" and by_code["688981"]["sector"] == "半导体"


def test_screenshot_gemini_structured_mock(tmp_path, monkeypatch):
    from desk import screenshot

    _seed_generic_data(tmp_path)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    with pytest.raises(ValueError, match="Gemini API Key"):
        screenshot.parse_screenshots_gemini([(b"\x89PNG\r\n\x1a\nxxx", "image/png", "shot.png")], data_dir=tmp_path, live=False)

    captured = {}

    class _FakeResp:
        def __init__(self, parsed):
            self.parsed = parsed
            self.text = parsed.model_dump_json()

    class _FakeModels:
        def generate_content(self, model, contents, config):
            captured["model"] = model
            captured["contents"] = contents
            captured["config"] = config
            return _FakeResp(
                screenshot.ScreenshotExtraction(
                    broker_app="同花顺",
                    available_cash=65000.0,
                    holdings=[screenshot.RawHolding(name="中芯国际", code="", qty=400, cost=110.0, current_price=115.0)],
                )
            )

    class _FakeClient:
        def __init__(self, api_key):
            captured["api_key"] = api_key
            self.models = _FakeModels()

    import google.genai as real_genai
    monkeypatch.setattr(real_genai, "Client", _FakeClient)

    existing = {"holdings": [{"code": "688981", "name": "中芯国际", "sector": "半导体", "cost": 100.0, "qty": 200}]}
    res = screenshot.parse_screenshots_gemini(
        [(b"\x89PNG\r\n\x1a\nxxx", "image/png", "shot1.png")],
        api_key="secret-demo-key",
        existing_cfg=existing,
        data_dir=tmp_path,
        live=False,
    )
    assert captured["api_key"] == "secret-demo-key"
    assert len(captured["contents"]) == 2
    assert res["engine"].startswith("gemini:")
    assert res["cash"] == 65000.0
    assert res["holdings"][0]["code"] == "688981" and res["holdings"][0]["sector"] == "半导体"

    # 错误信息脱敏验证（绝不泄露 Key）
    class _FailModels:
        def generate_content(self, **_kw):
            raise RuntimeError("401 API_KEY_INVALID secret-demo-key")

    class _FailClient:
        def __init__(self, api_key):
            self.models = _FailModels()

    monkeypatch.setattr(real_genai, "Client", _FailClient)
    with pytest.raises(ValueError) as ei:
        screenshot.parse_screenshots_gemini([(b"\x89PNG\r\n\x1a\nxxx", "image/png", "s.png")], api_key="secret-demo-key", data_dir=tmp_path, live=False)
    assert "secret-demo-key" not in str(ei.value) and "Key" in str(ei.value)


def test_serve_workbench_onboarding_save_refresh_and_readonly(tmp_path, monkeypatch):
    import threading
    import requests
    from desk import serve

    data_dir = tmp_path / "data"
    state_dir = tmp_path / "state"
    rep_dir = tmp_path / "reports"
    _seed_generic_data(data_dir)

    # 1) 只读模式保护
    ro_srv = serve.create_server("127.0.0.1", 0, reports_dir=rep_dir, state_dir=state_dir, data_dir=data_dir, write_enabled=False, live=False)
    ro_port = ro_srv.server_address[1]
    ro_th = threading.Thread(target=ro_srv.serve_forever, daemon=True)
    ro_th.start()
    try:
        r_ro = requests.post(f"http://127.0.0.1:{ro_port}/api/personal/save", json={"cash": 10000}, timeout=5)
        assert r_ro.status_code == 403
        st_ro = requests.get(f"http://127.0.0.1:{ro_port}/api/personal/state", timeout=5).json()
        assert st_ro["ui_write_enabled"] is False and st_ro["config"] is None
    finally:
        ro_srv.shutdown()
        ro_srv.server_close()

    # 2) 可写工作台：首次引导建仓 -> 解析文本 -> 保存建档 -> 看板展现 -> 一键刷新
    srv = serve.create_server("127.0.0.1", 0, reports_dir=rep_dir, state_dir=state_dir, data_dir=data_dir, write_enabled=True, live=False)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        base = f"http://127.0.0.1:{port}"
        r_home = requests.get(f"{base}/", timeout=5)
        assert r_home.status_code == 200 and "wb-dropzone" in r_home.text and "初始化" in r_home.text

        r_res = requests.get(f"{base}/api/personal/resolve", params={"q": "平安银行"}, timeout=5).json()
        assert r_res["ok"] is True and r_res["item"]["code"] == "000001"

        r_txt = requests.post(
            f"{base}/api/personal/parse-text",
            json={"text": "平安银行 11.5 5000股；可用资金 10万", "mode": "replace"},
            timeout=5,
        ).json()
        assert r_txt["ok"] is True and r_txt["holdings"][0]["code"] == "000001"
        assert not (state_dir / "my_desk.json").exists()

        r_save = requests.post(
            f"{base}/api/personal/save",
            json={
                "config": {
                    "cash": 100000.0,
                    "limits": {"max_further_drawdown": 0.15, "target_max_positions": 4},
                    "holdings": [{"code": "000001", "name": "平安银行", "sector": "金融", "qty": 5000, "cost": 11.5}],
                    "watchlist": [{"code": "600519", "name": "贵州茅台", "sector": "消费"}],
                }
            },
            timeout=10,
        )
        assert r_save.status_code == 200 and r_save.json()["ok"] is True
        saved_cfg = json.loads((state_dir / "my_desk.json").read_text(encoding="utf-8"))
        assert saved_cfg["baseline_equity"] > 0
        assert (rep_dir / "my_dashboard.html").exists() and (rep_dir / "my_action_plan.md").exists()

        r_dash = requests.get(f"{base}/", timeout=5)
        assert r_dash.status_code == 200 and "次日操作指导清单" in r_dash.text and "上传截图更新持仓" in r_dash.text
        assert "推操作清单到企微" in r_dash.text and "查盘中异动+新闻推企微" in r_dash.text

        r_ref = requests.post(f"{base}/api/personal/refresh", json={}, timeout=10)
        assert r_ref.status_code == 200 and r_ref.json()["ok"] is True

        # Saving notify.wecom_webhook & monitor exposes has_wecom_webhook, monitor_config & git_commit without leaking raw key into reports
        demo_hook = "https://qyapi.weixin.qq.com/cgi-bin/webhook/send?key=demo-wecom-key-1234"
        cfg_with_notify = dict(saved_cfg)
        cfg_with_notify["notify"] = {"wecom_webhook": demo_hook, "auto_push": False}
        cfg_with_notify["monitor"] = {"enabled": True, "interval_minutes": 10, "only_on_alert": True, "trading_hours_only": True}
        r_save2 = requests.post(f"{base}/api/personal/save", json={"config": cfg_with_notify}, timeout=10)
        assert r_save2.status_code == 200 and r_save2.json()["ok"] is True

        r_st2 = requests.get(f"{base}/api/personal/state", timeout=5)
        assert r_st2.status_code == 200
        st2 = r_st2.json()
        assert st2.get("has_wecom_webhook") is True
        assert "git_commit" in st2
        assert st2["config"]["notify"]["wecom_webhook"] == demo_hook
        assert st2["monitor_config"]["enabled"] is True and st2["monitor_config"]["interval_minutes"] == 10
        assert "demo-wecom-key-1234" not in (rep_dir / "my_dashboard.html").read_text(encoding="utf-8")
        assert "demo-wecom-key-1234" not in (rep_dir / "my_desk.json").read_text(encoding="utf-8")
        assert "demo-wecom-key-1234" not in (rep_dir / "my_action_plan.md").read_text(encoding="utf-8")

        pushed_payloads: list[dict] = []

        class _FakeWecomResp:
            status_code = 200

            def raise_for_status(self):
                return None

            def json(self):
                return {"errcode": 0, "errmsg": "ok"}

        real_post = requests.post

        def _fake_notify_post(url, *args, **kwargs):
            if str(url).startswith("https://qyapi.weixin.qq.com/"):
                pushed_payloads.append({"url": url, "json": kwargs.get("json")})
                return _FakeWecomResp()
            return real_post(url, *args, **kwargs)

        import desk.notify as desk_notify
        monkeypatch.setattr(desk_notify.requests, "post", _fake_notify_post)

        r_not = requests.post(f"{base}/api/personal/notify", json={}, timeout=10)
        assert r_not.status_code == 200 and r_not.json()["ok"] is True
        assert len(pushed_payloads) >= 1 and pushed_payloads[0]["url"] == demo_hook
        assert "demo-wecom-key-1234" not in r_not.text

        r_mon = requests.post(f"{base}/api/personal/monitor", json={"force": True, "push": True}, timeout=10)
        assert r_mon.status_code == 200
        mon_js = r_mon.json()
        assert mon_js["ok"] is True and mon_js["notify"]["sent"] is True
        assert "demo-wecom-key-1234" not in r_mon.text
        assert "demo-wecom-key-1234" not in (rep_dir / "my_monitor.json").read_text(encoding="utf-8")

        # Read-only server rejects /api/personal/notify and /api/personal/monitor with 403 and hides config from state
        import threading
        from desk.serve import create_server

        ro_srv = create_server(
            host="127.0.0.1",
            port=0,
            reports_dir=rep_dir,
            state_dir=state_dir,
            data_dir=data_dir,
            write_enabled=False,
            live=False,
        )
        ro_thread = threading.Thread(target=ro_srv.serve_forever, daemon=True)
        ro_thread.start()
        try:
            ro_base = f"http://127.0.0.1:{ro_srv.server_address[1]}"
            assert requests.post(f"{ro_base}/api/personal/notify", json={}, timeout=5).status_code == 403
            assert requests.post(f"{ro_base}/api/personal/monitor", json={}, timeout=5).status_code == 403
            r_ro_st = requests.get(f"{ro_base}/api/personal/state", timeout=5)
            assert r_ro_st.status_code == 200
            assert r_ro_st.json()["config"] is None
            assert r_ro_st.json()["monitor_config"] is None
            assert "demo-wecom-key-1234" not in r_ro_st.text
        finally:
            ro_srv.shutdown()
            ro_srv.server_close()
    finally:
        srv.shutdown()
        srv.server_close()


def test_screenshot_gemini_404_auto_discovery_and_v1beta_fallback(tmp_path, monkeypatch):
    import sys
    import types
    from desk.screenshot import parse_screenshots_gemini

    _seed_generic_data(tmp_path)

    valid_payload = json.dumps(
        {
            "available_cash": 50000.0,
            "holdings": [
                {"code": "600519", "name": "贵州茅台", "qty": 100, "cost": 1500.0},
            ],
            "notes": ["mocked vision ok"],
        },
        ensure_ascii=False,
    )

    class _FakeResp:
        def __init__(self, text: str):
            self.text = text
            self.parsed = None

    class _FakeModelInfo:
        def __init__(self, name: str, methods=None):
            self.name = name
            self.supported_actions = methods or ["generateContent"]
            self.supported_generation_methods = methods or ["generateContent"]

    # Case A: preset v1 models return 404 NOT_FOUND; Phase 2 models.list() discovers gemini-3.9-flash
    case_a_calls: list[tuple[str, str]] = []

    class _ClientCaseA:
        def __init__(self, api_key=None, http_options=None, **kwargs):
            ver = getattr(http_options, "api_version", None) if http_options is not None else "v1"
            self.api_version = ver or "v1"
            self.models = self

        def list(self):
            return [
                _FakeModelInfo("models/gemini-embedding-2", ["embedContent"]),
                _FakeModelInfo("models/gemini-3.8-flash-tts", ["generateContent"]),
                _FakeModelInfo("models/gemini-3.9-flash", ["generateContent"]),
            ]

        def generate_content(self, model=None, contents=None, config=None, **kwargs):
            assert "temperature" not in getattr(config, "kwargs", {})
            m = str(model or "").removeprefix("models/")
            case_a_calls.append((self.api_version, m))
            if m == "gemini-3.9-flash" and self.api_version == "v1":
                return _FakeResp(valid_payload)
            raise Exception(f"404 NOT_FOUND: models/{m} is not found for API version {self.api_version}")

    fake_genai_mod = types.ModuleType("google.genai")
    fake_genai_mod.Client = _ClientCaseA
    fake_types_mod = types.ModuleType("google.genai.types")

    class _HttpOptions:
        def __init__(self, api_version="v1", **kwargs):
            self.api_version = api_version

    class _Part:
        @staticmethod
        def from_bytes(data=b"", mime_type="image/png"):
            return {"data": data, "mime_type": mime_type}

    class _GenerateContentConfig:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    fake_types_mod.HttpOptions = _HttpOptions
    fake_types_mod.Part = _Part
    fake_types_mod.GenerateContentConfig = _GenerateContentConfig
    fake_genai_mod.types = fake_types_mod

    fake_google_mod = types.ModuleType("google")
    fake_google_mod.genai = fake_genai_mod

    monkeypatch.setitem(sys.modules, "google", fake_google_mod)
    monkeypatch.setitem(sys.modules, "google.genai", fake_genai_mod)
    monkeypatch.setitem(sys.modules, "google.genai.types", fake_types_mod)

    sample_imgs = [(b"\x89PNG\r\n\x1a\nfake", "image/png", "ths.png")]
    res_a = parse_screenshots_gemini(
        sample_imgs,
        api_key="test-fake-key",
        data_dir=tmp_path,
        live=False,
    )
    assert res_a.get("ok") is True
    assert "gemini-3.9-flash" in str(res_a.get("engine", ""))
    assert len(res_a.get("holdings", [])) == 1
    assert any(m == "gemini-3.9-flash" and v == "v1" for v, m in case_a_calls)

    # Case B: all v1 models return 404 NOT_FOUND; falls back to v1beta and succeeds on gemini-flash-latest
    case_b_calls: list[tuple[str, str]] = []

    class _ClientCaseB:
        def __init__(self, api_key=None, http_options=None, **kwargs):
            ver = getattr(http_options, "api_version", None) if http_options is not None else "v1"
            self.api_version = ver or "v1"
            self.models = self

        def list(self):
            return [_FakeModelInfo("models/gemini-flash-latest", ["generateContent"])]

        def generate_content(self, model=None, contents=None, config=None, **kwargs):
            assert "temperature" not in getattr(config, "kwargs", {})
            m = str(model or "").removeprefix("models/")
            case_b_calls.append((self.api_version, m))
            if self.api_version == "v1beta" and m == "gemini-flash-latest":
                return _FakeResp(valid_payload)
            raise Exception(f"404 NOT_FOUND: models/{m} is not found for API version {self.api_version}")

    fake_genai_mod.Client = _ClientCaseB
    res_b = parse_screenshots_gemini(
        sample_imgs,
        api_key="test-fake-key",
        data_dir=tmp_path,
        live=False,
    )
    assert res_b.get("ok") is True
    assert str(res_b.get("engine", "")).endswith("@v1beta")
    assert any(v == "v1beta" and m == "gemini-flash-latest" for v, m in case_b_calls)

    # Case C: gemini-3.8-flash hits free-tier limit: 0; falls back immediately to gemini-3.5-flash-lite
    case_c_calls: list[str] = []

    class _ClientCaseC:
        def __init__(self, api_key=None, http_options=None, **kwargs):
            self.models = self

        def list(self):
            return []

        def generate_content(self, model=None, contents=None, config=None, **kwargs):
            assert "temperature" not in getattr(config, "kwargs", {})
            m = str(model or "").removeprefix("models/")
            case_c_calls.append(m)
            if m == "gemini-3.5-flash-lite":
                return _FakeResp(valid_payload)
            raise Exception("429 RESOURCE_EXHAUSTED: Quota exceeded for free_tier_requests, limit: 0")

    fake_genai_mod.Client = _ClientCaseC
    res_c = parse_screenshots_gemini(
        sample_imgs,
        api_key="test-fake-key",
        data_dir=tmp_path,
        live=False,
    )
    assert res_c.get("ok") is True
    assert "gemini-3.5-flash-lite" in str(res_c.get("engine", ""))
    assert case_c_calls[:2] == ["gemini-3.8-flash", "gemini-3.5-flash-lite"]

    # Case D: gemini-3.8-flash hits 503 UNAVAILABLE high demand; fails over to gemini-3.5-flash-lite
    case_d_calls: list[str] = []

    class _ClientCaseD:
        def __init__(self, api_key=None, http_options=None, **kwargs):
            self.models = self

        def list(self):
            return []

        def generate_content(self, model=None, contents=None, config=None, **kwargs):
            m = str(model or "").removeprefix("models/")
            case_d_calls.append(m)
            if m == "gemini-3.5-flash-lite":
                return _FakeResp(valid_payload)
            raise Exception(
                "503 UNAVAILABLE. {'error': {'code': 503, 'message': 'This model is currently experiencing high demand.', 'status': 'UNAVAILABLE'}}"
            )

    fake_genai_mod.Client = _ClientCaseD
    res_d = parse_screenshots_gemini(
        sample_imgs,
        api_key="test-fake-key",
        data_dir=tmp_path,
        live=False,
    )
    assert res_d.get("ok") is True
    assert "gemini-3.5-flash-lite" in str(res_d.get("engine", ""))
    assert case_d_calls[:2] == ["gemini-3.8-flash", "gemini-3.5-flash-lite"]


def test_wecom_notify_format_validation_and_split(tmp_path, monkeypatch):
    from desk.notify import (
        format_wecom_markdown,
        mask_webhook,
        send_wecom_markdown,
        validate_wecom_webhook,
    )
    from desk.personal import save_and_rebuild_personal

    valid_url = "https://qyapi.weixin.qq.com/cgi-bin/webhook/send?key=secret-demo-token-9988"
    assert validate_wecom_webhook(valid_url) == valid_url

    for bad_url in [
        "http://qyapi.weixin.qq.com/cgi-bin/webhook/send?key=abc",
        "https://evil.example.com/cgi-bin/webhook/send?key=abc",
        "https://qyapi.weixin.qq.com/cgi-bin/webhook/send",
        "https://qyapi.weixin.qq.com/other/path?key=abc",
        "",
    ]:
        with pytest.raises(ValueError):
            validate_wecom_webhook(bad_url)

    masked = mask_webhook(valid_url)
    assert "secret-demo-token-9988" not in masked
    assert "qyapi.weixin.qq.com" in masked

    data_dir = tmp_path / "data"
    _seed_generic_data(data_dir)
    dates = pd.bdate_range("2026-01-01", periods=70).strftime("%Y-%m-%d")

    holdings = [
        {
            "code": f"{600000 + i:06d}",
            "name": f"测试标的甲乙丙丁戊己庚辛{i:02d}",
            "sector": "半导体" if i % 2 == 0 else "人工智能",
            "qty": 100 * (i + 1),
            "cost": 25.5 + i,
        }
        for i in range(30)
    ]
    for idx, h in enumerate(holdings):
        px0 = float(h["cost"])
        _write_csv(data_dir, h["code"], [
            {
                "date": d,
                "open": round(px0 * (1 + 0.001 * k) * 0.995, 2),
                "high": round(px0 * (1 + 0.001 * k) * 1.02, 2),
                "low": round(px0 * (1 + 0.001 * k) * 0.98, 2),
                "close": round(px0 * (1 + 0.001 * k) + 0.01 * (idx % 3), 2),
                "volume": 1e6,
                "amount": 1e8,
                "turnover": 0.02,
                "hfq_factor": 1.0,
            }
            for k, d in enumerate(dates)
        ])

    cfg = {
        "cash": 50000.0,
        "limits": {"max_further_drawdown": 0.15, "target_max_positions": 3},
        "holdings": holdings,
        "watchlist": [
            {"code": "300750", "name": "宁德时代", "sector": "新能源"},
            {"code": "688981", "name": "中芯国际", "sector": "半导体"},
        ],
    }
    save_and_rebuild_personal(
        cfg,
        state_dir=tmp_path / "state",
        reports_dir=tmp_path / "reports",
        data_dir=data_dir,
        live=False,
    )
    rep = json.loads((tmp_path / "reports" / "my_desk.json").read_text(encoding="utf-8"))
    chunks = format_wecom_markdown(rep, max_bytes=3900)
    assert len(chunks) >= 2
    full_md = "\n".join(chunks)
    assert "今日结论" in chunks[0]
    assert ("### 🔴" in chunks[0] or "### 🟠" in chunks[0])
    assert ("立即卖出" in chunks[0] or "暂不市价卖 · 设条件卖单" in chunks[0])
    assert ("👉 **怎么做**" in chunks[0] or "↗️ **逢高卖**" in chunks[0])
    assert "**⚪ 暂不动 · 继续持有" in full_md and "- **" in full_md
    for ch in chunks:
        assert len(ch.encode("utf-8")) <= 3900
        assert "|---" not in ch

    sent_chunks: list[str] = []

    class _RespOk:
        status_code = 200

        def raise_for_status(self):
            return None

        def json(self):
            return {"errcode": 0, "errmsg": "ok"}

    def _fake_post(url, json=None, timeout=10.0, **kwargs):
        assert url == valid_url
        sent_chunks.append(json["markdown"]["content"])
        return _RespOk()

    import desk.notify as desk_notify
    monkeypatch.setattr(desk_notify.requests, "post", _fake_post)

    send_res = send_wecom_markdown(valid_url, chunks)
    assert send_res.get("ok") is True
    assert len(sent_chunks) == len(chunks)


def test_monitor_alerts_news_dedup_and_wecom_card(tmp_path):
    from datetime import datetime
    from zoneinfo import ZoneInfo
    from desk import monitor, notify, personal

    tz = ZoneInfo("Asia/Shanghai")
    data_dir = tmp_path / "data"
    _seed_generic_data(data_dir)

    # 交易时段校验（calendar.csv 覆盖 2026-01-01 ~ 2026-04-10；其后退回工作日规则）
    assert monitor.is_trading_session(datetime(2026, 12, 14, 9, 30, tzinfo=tz), data_dir) is True    # 周一盘中
    assert monitor.is_trading_session(datetime(2026, 12, 14, 12, 0, tzinfo=tz), data_dir) is False   # 午休
    assert monitor.is_trading_session(datetime(2026, 12, 14, 14, 30, tzinfo=tz), data_dir) is True   # 周一下午
    assert monitor.is_trading_session(datetime(2026, 12, 13, 10, 0, tzinfo=tz), data_dir) is False   # 周日

    cfg = {
        "cash": 50000.0,
        "limits": {"max_further_drawdown": 0.15, "target_max_positions": 3},
        "holdings": [
            {"code": "688981", "name": "中芯国际", "sector": "半导体", "qty": 100, "cost": 115.0},   # 科创板<200股碎仓 -> P1 sell
            {"code": "000001", "name": "平安银行", "sector": "金融", "qty": 10000, "cost": 12.5},
        ],
        "watchlist": [
            {"code": "300750", "name": "宁德时代", "sector": "新能源"},
        ],
    }
    rep = personal.analyze_personal(cfg, data_dir=data_dir, live=False)
    h_by_code = {h["code"]: h for h in rep["holdings"]}
    smic = h_by_code["688981"]
    pingan = h_by_code["000001"]

    live_quotes = {
        "688981": {
            "code": "688981",
            "name": "中芯国际",
            "price": round(smic["preclose"] * 1.028, 2),
            "preclose": smic["preclose"],
            "chg_pct": 0.028,
        },
        "000001": {
            "code": "000001",
            "name": "平安银行",
            "price": round(min(pingan["stop_2atr"], pingan["low20"]) * 0.98, 2),
            "preclose": pingan["preclose"],
            "chg_pct": -0.02,
        },
        "300750": {
            "code": "300750",
            "name": "宁德时代",
            "price": round(rep["watchlist"][0]["preclose"] * 1.01, 2),
            "preclose": rep["watchlist"][0]["preclose"],
            "chg_pct": 0.01,
        },
    }
    news_items = [
        {
            "id": "em:AN123:000001",
            "code": "000001",
            "stock_label": "平安银行(000001)",
            "held": True,
            "kind": "announcement",
            "sentiment": "bearish",
            "title": "平安银行关于重要股东减持股份计划的公告",
            "time": "2026-12-16 10:15:00",
            "time_short": "10:15",
            "source": "东财公告",
            "url": "https://data.eastmoney.com/notices/detail/000001/AN123.html",
        }
    ]
    mon_cfg = monitor.parse_monitor_config({"enabled": True, "interval_minutes": 15, "cooldown_minutes": 60})
    t0 = datetime(2026, 12, 16, 10, 20, tzinfo=tz)

    # Case 1: 首次触发止损破位 + 利空公告 + 优先退出标的反抽卖窗
    res1 = monitor.evaluate_intraday_alerts(rep, live_quotes, news_items, prev_state={}, mon_cfg=mon_cfg, force=False, now_dt=t0)
    rules_hit = {(a["code"], a["rule"]): a for a in res1["alerts"]}
    assert ("688981", "exit_rebound_window") in rules_hit
    assert rules_hit[("688981", "exit_rebound_window")]["level"] == "action"
    assert ("000001", "stop_breach") in rules_hit
    assert rules_hit[("000001", "stop_breach")]["level"] == "critical"
    assert ("000001", "bearish_news") in rules_hit
    assert rules_hit[("000001", "bearish_news")]["level"] == "critical"
    assert len(res1["news"]) == 1

    # Case 2: 5分钟后同价同新闻再次评估（force=False），冷却与已读去重屏蔽重复推送
    t1 = datetime(2026, 12, 16, 10, 25, tzinfo=tz)
    res2 = monitor.evaluate_intraday_alerts(rep, live_quotes, news_items, prev_state=res1["next_state"], mon_cfg=mon_cfg, force=False, now_dt=t1)
    assert res2["alerts"] == []
    assert res2["news"] == [] and res2["new_news_count"] == 0

    # Case 3: 企微实时监控卡片格式与字节分片合规
    mon_chunks = notify.format_monitor_wecom_markdown(res1, max_bytes=3900)
    assert len(mon_chunks) >= 1
    joined = "\n".join(mon_chunks)
    assert "### 🚨" in joined and "### 📰" in joined
    for ch in mon_chunks:
        assert len(ch.encode("utf-8")) <= 3900
        assert "|---" not in ch


def test_screenshot_pnl_tolerance_and_qq_smartbox_fallback(tmp_path, monkeypatch):
    from desk import jobs, screenshot

    _seed_generic_data(tmp_path)
    monkeypatch.setattr(
        jobs,
        "tencent_quotes",
        lambda codes: {"000001": {"name": "平安银行", "price": 45.0, "preclose": 44.8, "open": 44.9}},
    )

    # 1) 深套持仓存在 ~1.7% 分红/手续费/摊薄口径差异，不应误报警
    ext_ok = screenshot.ScreenshotExtraction(
        broker_app="同花顺",
        available_cash=20000.0,
        holdings=[
            screenshot.RawHolding(
                name="平安银行",
                code="000001",
                qty=1000,
                cost=150.0,
                current_price=45.0,
                market_value=45000.0,
                pnl=-103000.0,  # (45 - 150) * 1000 = -105000, 差 2000 < max(150000*0.08, 200)
            )
        ],
    )
    res_ok = screenshot.verify_and_normalize(ext_ok, data_dir=tmp_path, live=True)
    assert not any("盈亏(" in w for w in res_ok["holdings"][0]["warnings"])

    # 2) 成本与现价未倒置但成本识别错位/盈亏正负相反（>8% 且反号），必须报警
    ext_bad = screenshot.ScreenshotExtraction(
        broker_app="同花顺",
        available_cash=20000.0,
        holdings=[
            screenshot.RawHolding(
                name="平安银行",
                code="000001",
                qty=1000,
                cost=15.0,
                current_price=45.0,
                market_value=45000.0,
                pnl=-103000.0,
            )
        ],
    )
    res_bad = screenshot.verify_and_normalize(ext_bad, data_dir=tmp_path, live=True)
    assert any("差距较大" in w for w in res_bad["holdings"][0]["warnings"])

    # 3) 无本地 universe.csv 且新浪联想超时失败时，腾讯 Smartbox 自动兜底匹配创业板标的
    empty_dir = tmp_path / "empty_data"
    empty_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(screenshot, "_sina_suggest_lookup", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("timeout")))

    class _FakeQQResp:
        text = 'v_hint="sz~300750~\\u5b81\\u5fb7\\u65f6\\u4ee3~ndsd~GP-A"'

    monkeypatch.setattr(screenshot.requests, "get", lambda *a, **kw: _FakeQQResp())
    hit = screenshot.StockResolver(data_dir=empty_dir).resolve(query_name="宁德时代", allow_online=True)
    assert hit["code"] == "300750"
    assert hit["name"] == "宁德时代"
    assert hit["board"] == "chinext"
    assert hit["match_type"] == "exact"
    assert hit["warning"] == ""


def test_jobs_personal_cloud_run_tasks_and_commit_env(tmp_path, monkeypatch):
    from datetime import datetime
    from zoneinfo import ZoneInfo
    from desk import jobs, notify, serve

    data_dir = tmp_path / "data"
    state_dir = tmp_path / "state"
    rep_dir = tmp_path / "reports"
    _seed_generic_data(data_dir)
    state_dir.mkdir(parents=True, exist_ok=True)
    demo_hook = "https://qyapi.weixin.qq.com/cgi-bin/webhook/send?key=cloudrun-demo-key-5678"
    (state_dir / "my_desk.json").write_text(
        json.dumps(
            {
                "title": "云端个人盯盘测试",
                "cash": 50000.0,
                "limits": {"max_further_drawdown": 0.15, "target_max_positions": 3},
                "holdings": [
                    {"code": "000001", "name": "平安银行", "sector": "金融", "qty": 2000, "cost": 12.0},
                ],
                "watchlist": [
                    {"code": "300750", "name": "宁德时代", "sector": "新能源"},
                ],
                "notify": {"wecom_webhook": demo_hook, "auto_push": True},
                "monitor": {"enabled": True, "interval_minutes": 15, "only_on_alert": True, "trading_hours_only": True},
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    sent_urls: list[str] = []

    class _FakeResp:
        status_code = 200

        def raise_for_status(self):
            return None

        def json(self):
            return {"errcode": 0, "errmsg": "ok"}

    monkeypatch.setattr(notify.requests, "post", lambda url, *a, **kw: (sent_urls.append(url), _FakeResp())[1])

    # 1) 非交易日（周日）未加 force 时自动跳过
    sunday = datetime(2026, 12, 13, 8, 50, tzinfo=ZoneInfo("Asia/Shanghai"))
    monkeypatch.setattr(jobs, "now", lambda: sunday)
    skip_res = jobs.personal_daily(force=False, state_dir=state_dir, data_dir=data_dir, reports_dir=rep_dir, live=False)
    assert skip_res["ok"] is True and skip_res["skipped"] is True
    assert sent_urls == []

    # 2) force=True 生成看板并推送企微（不泄露原始 key）
    d_res = jobs.personal_daily(
        force=True,
        refresh_history=False,
        send_notify=True,
        state_dir=state_dir,
        data_dir=data_dir,
        reports_dir=rep_dir,
        live=False,
    )
    assert d_res["ok"] is True and d_res["notify"]["sent"] is True and d_res["notify"]["ok"] is True
    assert (rep_dir / "my_dashboard.html").exists()
    assert "cloudrun-demo-key-5678" not in json.dumps(d_res, ensure_ascii=False)
    assert sent_urls == [demo_hook]

    # 3) personal_monitor force=True 生成 my_monitor.json 且不泄露原始 key
    m_res = jobs.personal_monitor(
        force=True,
        push=True,
        state_dir=state_dir,
        data_dir=data_dir,
        reports_dir=rep_dir,
        live=False,
    )
    assert m_res["ok"] is True and m_res["notify"]["sent"] is True
    assert "cloudrun-demo-key-5678" not in (rep_dir / "my_monitor.json").read_text(encoding="utf-8")

    # 4) Cloud Run 容器内无 .git 时支持 DESK_GIT_COMMIT 展示版本
    monkeypatch.setenv("DESK_GIT_COMMIT", "abc1234")
    assert serve._git_short_commit() == "abc1234"


def test_serve_password_auth_cookie_and_rate_limit(tmp_path):
    import threading
    import requests
    from desk import personal, serve

    data_dir = tmp_path / "data"
    state_dir = tmp_path / "state"
    rep_dir = tmp_path / "reports"
    _seed_generic_data(data_dir)
    state_dir.mkdir(parents=True, exist_ok=True)
    cfg = {
        "title": "密码登录测试",
        "cash": 50000.0,
        "limits": {"max_further_drawdown": 0.15, "target_max_positions": 3},
        "holdings": [
            {"code": "000001", "name": "平安银行", "sector": "金融", "qty": 2000, "cost": 12.0},
        ],
        "watchlist": [
            {"code": "300750", "name": "宁德时代", "sector": "新能源"},
        ],
    }
    personal.save_and_rebuild_personal(
        cfg,
        state_dir=state_dir,
        data_dir=data_dir,
        reports_dir=rep_dir,
        refresh_history=False,
        reset_baseline=True,
        live=False,
        send_notify=False,
    )

    srv = serve.create_server(
        host="127.0.0.1",
        port=0,
        reports_dir=rep_dir,
        state_dir=state_dir,
        data_dir=data_dir,
        write_enabled=True,
        live=False,
        access_password="my-test-pass-99",
    )
    port = srv.server_address[1]
    base = f"http://127.0.0.1:{port}"
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        # 1) 健康检查放行
        assert requests.get(f"{base}/healthz", timeout=5).status_code == 200

        # 2) 未登录访问页面跳 /login，不泄露看板内容
        r_root = requests.get(f"{base}/", allow_redirects=False, timeout=5)
        assert r_root.status_code == 302
        assert r_root.headers["Location"].startswith("/login")
        assert "次日操作指导清单" not in r_root.text

        # 3) 未登录访问 GET/POST API 均返回 401
        assert requests.get(f"{base}/api/personal/state", timeout=5).status_code == 401
        assert requests.post(f"{base}/api/personal/save", json={}, timeout=5).status_code == 401

        # 4) 错误密码返回 401
        r_bad = requests.post(
            f"{base}/login",
            data={"password": "wrong-password", "next": "/"},
            headers={"X-Forwarded-For": "2.2.2.2"},
            allow_redirects=False,
            timeout=5,
        )
        assert r_bad.status_code == 401

        # 5) 正确密码下发 HttpOnly Cookie 并 303 跳转
        sess = requests.Session()
        r_ok = sess.post(
            f"{base}/login",
            data={"password": "my-test-pass-99", "next": "/"},
            headers={"X-Forwarded-For": "2.2.2.2"},
            allow_redirects=False,
            timeout=5,
        )
        assert r_ok.status_code == 303
        set_cookie = r_ok.headers.get("Set-Cookie", "")
        assert "ashare_desk_auth=" in set_cookie
        assert "HttpOnly" in set_cookie

        # 6) 携带 Cookie 正常访问首页与状态 API
        r_dash = sess.get(f"{base}/", timeout=5)
        assert r_dash.status_code == 200
        assert "次日操作指导清单" in r_dash.text
        r_state = sess.get(f"{base}/api/personal/state", timeout=5)
        assert r_state.status_code == 200
        assert r_state.json()["auth_enabled"] is True

        # 7) 退出登录清除 Cookie 后 API 回到 401
        r_out = sess.get(f"{base}/logout", allow_redirects=False, timeout=5)
        assert r_out.status_code == 303
        assert "Max-Age=0" in r_out.headers.get("Set-Cookie", "")
        assert sess.get(f"{base}/api/personal/state", timeout=5).status_code == 401

        # 8) 同一 IP 连续失败 10 次后第 11 次触发 429 限流
        for _ in range(10):
            r_try = requests.post(
                f"{base}/login",
                data={"password": "bad"},
                headers={"X-Forwarded-For": "1.2.3.4"},
                allow_redirects=False,
                timeout=5,
            )
            assert r_try.status_code == 401
        r_429 = requests.post(
            f"{base}/login",
            data={"password": "my-test-pass-99"},
            headers={"X-Forwarded-For": "1.2.3.4"},
            allow_redirects=False,
            timeout=5,
        )
        assert r_429.status_code == 429
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(timeout=2)


def test_serve_renders_fresh_html_from_my_desk_json(tmp_path):
    import threading
    import requests
    from desk import personal, serve

    data_dir = tmp_path / "data"
    state_dir = tmp_path / "state"
    rep_dir = tmp_path / "reports"
    _seed_generic_data(data_dir)
    state_dir.mkdir(parents=True, exist_ok=True)
    cfg = {
        "title": "动态渲染测试",
        "cash": 50000.0,
        "limits": {"max_further_drawdown": 0.15, "target_max_positions": 3},
        "holdings": [
            {"code": "000001", "name": "平安银行", "sector": "金融", "qty": 2000, "cost": 12.0},
        ],
        "watchlist": [
            {"code": "300750", "name": "宁德时代", "sector": "新能源"},
        ],
    }
    personal.save_and_rebuild_personal(
        cfg,
        state_dir=state_dir,
        data_dir=data_dir,
        reports_dir=rep_dir,
        refresh_history=False,
        reset_baseline=True,
        live=False,
        send_notify=False,
    )

    # 模拟 GCS 上残留的旧模板 HTML，验证服务重启/滚动后仍会用 my_desk.json 动态渲染最新按钮与界面
    (rep_dir / "my_dashboard.html").write_text("<html>STALE_OLD_TEMPLATE</html>", encoding="utf-8")

    srv = serve.create_server(
        host="127.0.0.1",
        port=0,
        reports_dir=rep_dir,
        state_dir=state_dir,
        data_dir=data_dir,
        write_enabled=True,
        live=False,
        access_password="",
    )
    port = srv.server_address[1]
    base = f"http://127.0.0.1:{port}"
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        for path in ("/", "/my"):
            r = requests.get(f"{base}{path}", timeout=5)
            assert r.status_code == 200
            assert "STALE_OLD_TEMPLATE" not in r.text
            assert "推操作清单到企微" in r.text
            assert "查盘中异动+新闻推企微" in r.text
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(timeout=2)


def test_plan_distinguishes_broken_low20_vs_conditional_sell():
    from desk import notify, personal

    # Stock A: 科创板 293 股，现价 168.00 已跌破 20 日低 169.54 -> 必须立即全卖，不得再写“跌破169.54止损”
    # Stock B: 主板 1200 股，现价 47.03 位于 20 日低 44.92 与 MA20 49.67 之间 -> 先不市价卖，设两头条件卖单
    # Stock C: 较强腿，与 Stock B 同板块高度相关，使 Stock B 成为待退出弱腿
    rep = {
        "generated_at": "2026-12-23T15:35:00+08:00",
        "next_trade_date": "2026-12-24",
        "mode": "personal",
        "account": {
            "equity": 400000.0,
            "cash": 50000.0,
            "market_value": 350000.0,
            "equity_floor": 340000.0,
            "remaining_dd_budget": 60000.0,
            "floor_breached": False,
            "position_ratio": 0.875,
            "holdings_count": 3,
            "total_2atr_stop_risk": 30000.0,
            "total_2atr_stop_risk_pct": 0.075,
        },
        "indices": {},
        "holdings": [
            {
                "code": "688002",
                "name": "测试科创甲",
                "board": "star",
                "board_label": "科创板",
                "sector": "半导体",
                "qty": 293,
                "cost": 327.0,
                "last": 168.0,
                "day_chg_pct": -0.0164,
                "pnl_pct": -0.486,
                "mv": 49224.0,
                "weight_pct": 0.123,
                "ma20": 203.23,
                "ma60": 230.0,
                "vs_ma20_pct": -0.173,
                "low20": 169.54,
                "high20": 215.0,
                "stop_2atr": 131.40,
                "target_1_5r": 222.90,
                "risk_to_2atr": 10723.8,
                "vol60": 0.55,
                "ret_20d": -0.18,
                "trend_state": "弱势承压",
                "odd_lot_note": "",
            },
            {
                "code": "600008",
                "name": "测试主板乙",
                "board": "main",
                "board_label": "主板",
                "sector": "航天",
                "qty": 1200,
                "cost": 108.0,
                "last": 47.03,
                "day_chg_pct": -0.0323,
                "pnl_pct": -0.565,
                "mv": 56436.0,
                "weight_pct": 0.141,
                "ma20": 49.67,
                "ma60": 53.02,
                "vs_ma20_pct": -0.053,
                "low20": 44.92,
                "high20": 54.0,
                "stop_2atr": 41.48,
                "target_1_5r": 55.36,
                "risk_to_2atr": 6660.0,
                "vol60": 0.50,
                "ret_20d": -0.08,
                "trend_state": "弱势承压",
                "odd_lot_note": "",
            },
            {
                "code": "600009",
                "name": "测试主板丙",
                "board": "main",
                "board_label": "主板",
                "sector": "航天",
                "qty": 2600,
                "cost": 35.0,
                "last": 36.0,
                "day_chg_pct": 0.01,
                "pnl_pct": 0.028,
                "mv": 93600.0,
                "weight_pct": 0.234,
                "ma20": 35.0,
                "ma60": 34.0,
                "vs_ma20_pct": 0.028,
                "low20": 32.0,
                "high20": 38.0,
                "stop_2atr": 31.5,
                "target_1_5r": 42.75,
                "risk_to_2atr": 11700.0,
                "vol60": 0.35,
                "ret_20d": 0.06,
                "trend_state": "趋势走强",
                "odd_lot_note": "",
            },
        ],
        "watchlist": [],
        "redundant_pairs": [
            {"code_a": "600008", "code_b": "600009", "corr": 0.85, "both_held": True, "overlap_days": 60},
        ],
    }

    lim = personal.parse_limits({"max_further_drawdown": 0.15, "target_max_positions": 1})
    plan = personal.build_next_day_plan(rep, lim, "2026-12-24")
    rep["next_day_plan"] = plan
    by_code = {a["code"]: a for a in plan["actions"]}

    # Stock A 已跌破 20 日低 -> 🔴 立即卖出
    a_act = by_code["688002"]
    assert a_act["exec_type"] == "sell_now"
    assert a_act["priority"] == 1
    assert a_act["suggested_qty"] == 293
    assert "已破20日低" in a_act["do_now"]
    assert "直接全卖" in a_act["do_now"]
    assert a_act["lower_stop"] == ""

    # Stock B 介于 20 日低与 MA20 之间 -> 🟠 设条件卖单
    b_act = by_code["600008"]
    assert b_act["exec_type"] == "sell_conditional"
    assert b_act["priority"] == 2
    assert b_act["suggested_qty"] == 600
    assert "先不市价卖" in b_act["do_now"]
    assert "49.67" in b_act["upper_trigger"]
    assert "44.92" in b_act["lower_stop"]

    chunks = notify.format_wecom_markdown(rep, max_bytes=3900)
    assert "今日结论" in chunks[0]
    full_md = "\n".join(chunks)
    assert "立即卖出" in full_md and "测试科创甲" in full_md
    assert "暂不市价卖 · 设条件卖单" in full_md and "测试主板乙" in full_md
    assert "↗️ **逢高卖**" in full_md and "↘️ **破位止损**" in full_md


def _write_synth_daily_csv(path: Path, closes: list[float], *, spread: float = 0.015, start: str = "2026-06-01") -> None:
    import pandas as pd

    dates = pd.bdate_range(start=start, periods=len(closes))
    rows = []
    for d, c in zip(dates, closes):
        rows.append({
            "date": d.strftime("%Y-%m-%d"),
            "open": round(c, 3),
            "high": round(c * (1.0 + spread), 3),
            "low": round(c * (1.0 - spread), 3),
            "close": round(c, 3),
            "volume": 100000.0,
            "amount": round(c * 100000.0, 2),
            "hfq_factor": 1.0,
        })
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def test_experiment_c_oversold_defer_and_anchored_chandelier_and_true_sizing(tmp_path):
    from desk import personal

    # ── A. 深套旧仓破 20 日低：RSI<30 暂缓双向条件单 vs RSI>=30 立即卖 vs 硬底/超时升级立即卖 ──
    def _deep_rep(*, rsi14: float, defer_until: str | None = None, defer_hard_stop: float | None = None, as_of: str = "2026-12-23"):
        return {
            "as_of_date": as_of,
            "next_trade_date": "2026-12-24",
            "account": {"equity": 400000.0, "cash": 100000.0, "equity_floor": 340000.0, "floor_breached": False, "near_floor": False},
            "holdings": [
                {
                    "code": "600011",
                    "name": "测试深套甲",
                    "board": "main",
                    "board_label": "主板",
                    "sector": "测试板块甲",
                    "qty": 1000,
                    "cost": 26.0,
                    "last": 18.0,
                    "mv": 18000.0,
                    "weight_pct": 0.045,
                    "pnl_pct": -0.3077,
                    "dd120": -0.35,
                    "regime": "legacy_deep",
                    "rsi14": rsi14,
                    "atr20": 1.2,
                    "ma10": 20.0,
                    "ma20": 21.0,
                    "ma60": 24.0,
                    "low20": 18.0,
                    "low20_prior": 19.0,
                    "stop_2atr": 15.6,
                    "hard_stop": 19.0,
                    "hard_stop_source": "20日低",
                    "target_1_5r": 21.6,
                    "risk_to_2atr": 0.0,
                    "vol60": 0.45,
                    "ret_20d": -0.15,
                    "trend_state": "弱势承压",
                    "odd_lot_note": "",
                    "defer_until": defer_until,
                    "defer_hard_stop": defer_hard_stop,
                }
            ],
            "watchlist": [],
            "redundant_pairs": [],
        }

    lim = personal.parse_limits({"max_further_drawdown": 0.15, "target_max_positions": 3})

    p_defer = personal.build_next_day_plan(_deep_rep(rsi14=24.0), lim, "2026-12-24")
    a_defer = p_defer["actions"][0]
    assert a_defer["exec_type"] == "sell_conditional"
    assert a_defer["priority"] == 2
    assert a_defer["defer_hard_stop"] == 16.8
    assert a_defer["defer_until"] == personal._add_business_days("2026-12-23", 10)
    assert "超卖" in a_defer["do_now"] and "20.00" in a_defer["upper_trigger"]

    p_non_os = personal.build_next_day_plan(_deep_rep(rsi14=38.0), lim, "2026-12-24")
    assert p_non_os["actions"][0]["exec_type"] == "sell_now"
    assert p_non_os["actions"][0]["priority"] == 1
    assert "非超卖" in p_non_os["actions"][0]["do_now"]

    p_hit_floor = personal.build_next_day_plan(_deep_rep(rsi14=24.0, defer_hard_stop=18.5, defer_until="2027-01-06"), lim, "2026-12-24")
    assert p_hit_floor["actions"][0]["exec_type"] == "sell_now"
    assert "跌破暂缓硬底" in p_hit_floor["actions"][0]["do_now"]

    p_expired = personal.build_next_day_plan(_deep_rep(rsi14=24.0, defer_hard_stop=16.0, defer_until="2026-12-23", as_of="2026-12-23"), lim, "2026-12-24")
    assert p_expired["actions"][0]["exec_type"] == "sell_now"
    assert "满10日暂缓超时" in p_expired["actions"][0]["do_now"]

    # ── B. 趋势仓锚定吊灯止损 / 保本线 / 2R 减半止盈 ──
    data_dir = tmp_path / "data"
    daily_dir = data_dir / "daily"
    # 130 个交易日平稳上涨后急升再小幅回撤：last 低于 peak，吊灯止损应高于 20 日低且锚定 peak
    closes_trend = [10.0 + i * 0.04 for i in range(115)] + [14.6, 15.0, 15.4, 15.8, 16.2, 16.5, 16.8, 17.0, 16.7, 16.5, 16.3, 16.1, 15.9, 15.7, 15.5]
    _write_synth_daily_csv(daily_dir / "600012.csv", closes_trend, spread=0.01)
    # 弱势基准（000300 收盘 < MA60）用于测试半仓降档；其余基准与交易日历用于离线保存测试
    closes_weak_idx = [4000.0 - i * 4.0 for i in range(130)]
    for bc in ("000300", "000905", "399006", "000688"):
        _write_synth_daily_csv(data_dir / f"bench_{bc}.csv", closes_weak_idx, spread=0.005)
    import pandas as pd
    pd.DataFrame({"trade_date": [d.strftime("%Y-%m-%d") for d in pd.bdate_range(start="2026-06-01", periods=140)]}).to_csv(data_dir / "trade_cal.csv", index=False)
    # 自选 600021：同板块（被 max_per_sector=1 拦）
    _write_synth_daily_csv(daily_dir / "600021.csv", [20.0 + i * 0.05 for i in range(130)], spread=0.01)
    # 自选 600022：独立板块但末端暴涨（chase_atr > 3.0，被防追高拦）
    _write_synth_daily_csv(daily_dir / "600022.csv", [20.0] * 127 + [21.0, 23.0, 26.0], spread=0.01)
    # 自选 600023：独立板块温和上行（通过全部 6 道门，验证真止损距与弱势指数半仓）
    _write_synth_daily_csv(daily_dir / "600023.csv", [20.0 + i * 0.05 for i in range(130)], spread=0.01)

    cfg_base = {
        "cash": 200000.0,
        "baseline_equity": 215500.0,
        "limits": {"max_further_drawdown": 0.15, "target_max_positions": 3, "risk_per_trade": 0.015, "max_per_sector": 1, "max_chase_atr": 3.0},
        "holdings": [
            {"code": "600012", "name": "测试趋势甲", "sector": "测试板块甲", "qty": 1000, "cost": 10.0, "regime": "trend", "peak_price": 17.0, "initial_stop": 9.0, "tp1_done": False},
        ],
        "watchlist": [
            {"code": "600021", "name": "测试同板块", "sector": "测试板块甲"},
            {"code": "600022", "name": "测试追高股", "sector": "测试板块乙"},
            {"code": "600023", "name": "测试合格股", "sector": "测试板块丙"},
        ],
    }
    rep1 = personal.analyze_personal(cfg_base, data_dir=data_dir, live=False)
    h1 = rep1["holdings"][0]
    expected_chand = round(17.0 - 3.0 * h1["atr20"], 2)
    expected_hard = round(max(h1["low20_prior"], 9.0, expected_chand), 2)
    assert h1["regime"] == "trend"
    assert h1["hard_stop"] == expected_hard
    assert h1["hard_stop_source"] == "吊灯3ATR"

    # 若 tp1_done=True 且保本线高于吊灯止损，应切换为保本线
    cfg_be = {
        **cfg_base,
        "holdings": [
            {"code": "600012", "name": "测试趋势甲", "sector": "测试板块甲", "qty": 1000, "cost": 16.5, "regime": "trend", "peak_price": 17.0, "initial_stop": 9.0, "tp1_done": True},
        ],
    }
    rep_be = personal.analyze_personal(cfg_be, data_dir=data_dir, live=False)
    h_be = rep_be["holdings"][0]
    assert h_be["hard_stop"] == round(16.5 * 1.005, 2)
    assert h_be["hard_stop_source"] == "保本线"

    # 趋势仓达 2R 目标 -> 减半止盈保本；破锚定防线 -> 立即全清
    rep_tp = dict(rep1)
    rep_tp["holdings"] = [{**h1, "last": round(max(h1["tp1_price"], h1["hard_stop"]) + 1.0, 2), "tp1_done": False}]
    plan_tp = personal.build_next_day_plan(rep_tp, personal.parse_limits(cfg_base["limits"]), "2026-12-24")
    act_tp = next(a for a in plan_tp["actions"] if a["code"] == "600012")
    assert act_tp["exec_type"] == "sell_conditional"
    assert act_tp["suggested_qty"] == 500
    assert "2R" in act_tp["action"] and "保本线" in act_tp["lower_stop"]

    rep_brk = dict(rep1)
    rep_brk["holdings"] = [{**h1, "last": round(h1["hard_stop"] - 0.1, 2)}]
    plan_brk = personal.build_next_day_plan(rep_brk, personal.parse_limits(cfg_base["limits"]), "2026-12-24")
    act_brk = next(a for a in plan_brk["actions"] if a["code"] == "600012")
    assert act_brk["exec_type"] == "sell_now"
    assert act_brk["suggested_qty"] == 1000

    # ── C. 自选 6 道买点硬门 + 真止损距定仓 + 弱势指数 / 近地板半仓 ──
    by_code = {a["code"]: a for a in rep1["next_day_plan"]["actions"]}
    assert by_code["600021"]["exec_type"] == "watch"
    assert "同板块" in by_code["600021"]["do_now"]
    assert by_code["600022"]["exec_type"] == "watch"
    assert "不追高" in by_code["600022"]["do_now"]

    w_ok = next(w for w in rep1["watchlist"] if w["code"] == "600023")
    raw_stop = round(max(0.01, min(float(w_ok["low20_prior"]), float(w_ok["last"]) - 2.0 * float(w_ok["atr20"]))), 2)
    risk_dist = max(float(w_ok["last"]) - raw_stop, float(w_ok["atr20"]), 0.01)
    assert w_ok["init_stop"] == round(max(0.01, float(w_ok["last"]) - risk_dist), 2)
    assert w_ok["target_2r"] == round(float(w_ok["last"]) + 2.0 * risk_dist, 2)
    assert w_ok["risk_scale"] == 0.5
    assert by_code["600023"]["exec_type"] == "buy_conditional"
    assert "已自动半仓" in by_code["600023"]["do_now"]

    # 对比 risk_scale=1.0 vs 0.5（不受现金/单票上限约束）
    lim_big = personal.parse_limits({"max_further_drawdown": 0.15, "risk_per_trade": 0.015, "max_single_name": 0.90})
    q_full, _ = personal.size_personal_buy(
        code="600023", entry=25.0, stop=23.0, target=29.0, equity=1000000.0, cash=500000.0,
        equity_floor=850000.0, open_positions=0, limits=lim_big, risk_scale=1.0,
    )
    q_half, _ = personal.size_personal_buy(
        code="600023", entry=25.0, stop=23.0, target=29.0, equity=1000000.0, cash=500000.0,
        equity_floor=850000.0, open_positions=0, limits=lim_big, risk_scale=0.5,
    )
    assert q_full == 7500 and q_half == 3700

    # 强势指数下仅触发 near_floor（回撤接近地板 5% 内）也应半仓
    _write_synth_daily_csv(data_dir / "bench_000300.csv", [4000.0 + i * 3.0 for i in range(130)], spread=0.005)
    cfg_nf = {**cfg_base, "baseline_equity": 240000.0}  # equity ~214.4k <= 240k * 0.90 = 216k
    rep_nf = personal.analyze_personal(cfg_nf, data_dir=data_dir, live=False)
    assert rep_nf["account"]["near_floor"] is True
    assert next(w for w in rep_nf["watchlist"] if w["code"] == "600023")["risk_scale"] == 0.5

    # ── D. save_and_rebuild_personal 持久化与 peak_price 单调递增 ──
    state_dir = tmp_path / "state"
    rep_dir = tmp_path / "reports"
    res1 = personal.save_and_rebuild_personal(
        {
            **cfg_base,
            "holdings": [
                {
                    "code": "600012",
                    "name": "测试趋势甲",
                    "sector": "测试板块甲",
                    "qty": 1000,
                    "cost": 10.0,
                    "entry_date": "2026-10-10",
                    "regime": "trend",
                    "peak_price": 16.0,
                    "initial_stop": 9.5,
                    "tp1_done": True,
                }
            ],
        },
        state_dir=state_dir,
        reports_dir=rep_dir,
        data_dir=data_dir,
        live=False,
        refresh_history=False,
        send_notify=False,
    )
    assert res1["config"]["holdings"][0]["peak_price"] == 16.0

    # 第二次保存故意省略可选字段，cost 不变 -> 全部保留且 peak_price 不回退
    res2 = personal.save_and_rebuild_personal(
        {
            **cfg_base,
            "holdings": [
                {"code": "600012", "name": "测试趋势甲", "sector": "测试板块甲", "qty": 1000, "cost": 10.0}
            ],
        },
        state_dir=state_dir,
        reports_dir=rep_dir,
        data_dir=data_dir,
        live=False,
        refresh_history=False,
        send_notify=False,
    )
    h_saved = res2["config"]["holdings"][0]
    assert h_saved["entry_date"] == "2026-10-10"
    assert h_saved["regime"] == "trend"
    assert h_saved["peak_price"] >= 16.0
    assert h_saved["initial_stop"] == 9.5
    assert h_saved["tp1_done"] is True

    # 第三次保存省略 initial_stop 且 cost 变动 >1% -> 重置 initial_stop，但 peak_price 仍单调不减
    res3 = personal.save_and_rebuild_personal(
        {
            **cfg_base,
            "holdings": [
                {"code": "600012", "name": "测试趋势甲", "sector": "测试板块甲", "qty": 1000, "cost": 11.0}
            ],
        },
        state_dir=state_dir,
        reports_dir=rep_dir,
        data_dir=data_dir,
        live=False,
        refresh_history=False,
        send_notify=False,
    )
    h_reset = res3["config"]["holdings"][0]
    assert "initial_stop" not in h_reset
    assert h_reset["peak_price"] >= 16.0


def test_monitor_open_noise_filter_and_close_confirm():
    from datetime import datetime
    from zoneinfo import ZoneInfo
    from desk import monitor

    tz = ZoneInfo("Asia/Shanghai")
    mon_cfg = monitor.parse_monitor_config({"enabled": True, "interval_minutes": 15, "cooldown_minutes": 60})
    rep = {
        "account": {"equity": 300000.0, "equity_floor": 255000.0, "floor_breached": False},
        "holdings": [
            {
                "code": "600031",
                "name": "测试主板趋势",
                "board": "main",
                "board_label": "主板",
                "sector": "测试A",
                "qty": 1000,
                "cost": 18.0,
                "last": 20.0,
                "preclose": 20.0,
                "ma10": 20.2,
                "ma20": 20.5,
                "high20": 22.0,
                "low20": 19.7,
                "low20_prior": 19.7,
                "stop_2atr": 19.2,
                "hard_stop": 19.7,
                "hard_stop_source": "吊灯3ATR",
                "regime": "trend",
                "rsi14": 48.0,
                "tp1_done": False,
                "tp1_price": 21.0,
            },
            {
                "code": "688031",
                "name": "测试科创崩盘",
                "board": "star",
                "board_label": "科创板",
                "sector": "测试B",
                "qty": 400,
                "cost": 50.0,
                "last": 50.0,
                "preclose": 50.0,
                "ma10": 51.0,
                "ma20": 52.0,
                "high20": 55.0,
                "low20": 48.0,
                "low20_prior": 48.0,
                "stop_2atr": 46.0,
                "hard_stop": 48.0,
                "hard_stop_source": "20日低",
                "regime": "trend",
                "rsi14": 42.0,
                "tp1_done": False,
                "tp1_price": 58.0,
            },
            {
                "code": "600032",
                "name": "测试深套超卖",
                "board": "main",
                "board_label": "主板",
                "sector": "测试C",
                "qty": 1000,
                "cost": 30.0,
                "last": 19.8,
                "preclose": 20.0,
                "ma10": 21.0,
                "ma20": 22.0,
                "high20": 24.0,
                "low20": 19.5,
                "low20_prior": 19.5,
                "stop_2atr": 17.5,
                "hard_stop": 19.5,
                "hard_stop_source": "20日低",
                "regime": "legacy_deep",
                "rsi14": 24.0,
                "defer_hard_stop": 18.0,
            },
        ],
        "watchlist": [
            {
                "code": "300033",
                "name": "测试买点股",
                "board": "chinext",
                "board_label": "创业板",
                "sector": "测试D",
                "last": 31.0,
                "preclose": 30.5,
                "ma20": 30.0,
                "ma60": 28.0,
                "sizing_qty": 300,
                "sizing_decision": "APPROVED",
            }
        ],
        "next_day_plan": {
            "actions": [
                {"code": "600031", "side": "hold", "priority": 3, "action": "持有", "suggested_qty": 0},
                {"code": "688031", "side": "sell", "priority": 1, "action": "立即清仓", "suggested_qty": 400},
                {"code": "600032", "side": "sell", "priority": 2, "action": "超卖暂缓", "suggested_qty": 500},
                {"code": "300033", "side": "buy", "priority": 2, "action": "条件买入", "suggested_qty": 300},
            ]
        },
    }

    # 1. 早盘 09:35：主板轻破降级 watch；科创板 -11% 崩盘保持 critical
    quotes_open = {
        "600031": {"price": 19.6, "preclose": 20.0, "chg_pct": -0.02},
        "688031": {"price": 44.5, "preclose": 50.0, "chg_pct": -0.11},
        "600032": {"price": 19.8, "preclose": 20.0, "chg_pct": -0.01},
        "300033": {"price": 30.8, "preclose": 30.5, "chg_pct": 0.01},
    }
    res_open = monitor.evaluate_intraday_alerts(rep, quotes_open, [], {}, mon_cfg, now_dt=datetime(2026, 12, 24, 9, 35, tzinfo=tz))
    open_hits = {(a["code"], a["rule"]): a for a in res_open["alerts"]}
    assert open_hits[("600031", "stop_breach")]["level"] == "watch"
    assert open_hits[("688031", "stop_breach")]["level"] == "critical"

    # 2. 盘中 10:20：深套超卖无利空降级 watch；叠加利空公告则取消暂缓恢复 critical；跌破 defer_hard_stop 亦恢复 critical
    quotes_mid = {
        "600031": {"price": 20.1, "preclose": 20.0, "chg_pct": 0.005},
        "688031": {"price": 49.0, "preclose": 50.0, "chg_pct": -0.02},
        "600032": {"price": 19.4, "preclose": 20.0, "chg_pct": -0.03},
        "300033": {"price": 30.8, "preclose": 30.5, "chg_pct": 0.01},
    }
    res_os = monitor.evaluate_intraday_alerts(rep, quotes_mid, [], {}, mon_cfg, now_dt=datetime(2026, 12, 24, 10, 20, tzinfo=tz))
    os_hits = {(a["code"], a["rule"]): a for a in res_os["alerts"]}
    assert os_hits[("600032", "stop_breach")]["level"] == "watch"

    bearish_news = [{"id": "n1", "code": "600032", "sentiment": "bearish", "title": "业绩预减公告", "source": "公告"}]
    res_news = monitor.evaluate_intraday_alerts(rep, quotes_mid, bearish_news, {}, mon_cfg, now_dt=datetime(2026, 12, 24, 10, 20, tzinfo=tz))
    news_hits = {(a["code"], a["rule"]): a for a in res_news["alerts"]}
    assert news_hits[("600032", "stop_breach")]["level"] == "critical"
    assert "利空" in news_hits[("600032", "stop_breach")]["headline"]

    quotes_defer_brk = {**quotes_mid, "600032": {"price": 17.8, "preclose": 20.0, "chg_pct": -0.11}}
    res_db = monitor.evaluate_intraday_alerts(rep, quotes_defer_brk, [], {}, mon_cfg, now_dt=datetime(2026, 12, 24, 10, 20, tzinfo=tz))
    assert {(a["code"], a["rule"]): a for a in res_db["alerts"]}[("600032", "stop_breach")]["level"] == "critical"

    # 3. 尾盘 14:45：确认卖出、触及 2R 减半止盈、确认买入
    quotes_close = {
        "600031": {"price": 21.2, "preclose": 20.0, "chg_pct": 0.06},
        "688031": {"price": 47.5, "preclose": 50.0, "chg_pct": -0.05},
        "600032": {"price": 19.8, "preclose": 20.0, "chg_pct": -0.01},
        "300033": {"price": 31.2, "preclose": 30.5, "chg_pct": 0.023},
    }
    res_close = monitor.evaluate_intraday_alerts(rep, quotes_close, [], {}, mon_cfg, now_dt=datetime(2026, 12, 24, 14, 45, tzinfo=tz))
    close_hits = {(a["code"], a["rule"]): a for a in res_close["alerts"]}
    assert close_hits[("600031", "tp1_reached")]["level"] == "action"
    assert close_hits[("688031", "close_confirm_exit")]["level"] == "action"
    assert close_hits[("300033", "close_confirm_buy")]["level"] == "action"


def test_new_buy_not_blocked_by_target_max_positions(tmp_path):
    from desk import personal
    from desk.serve import DeskHandler

    data_dir = tmp_path / "data"
    daily_dir = data_dir / "daily"
    for bc in ("000300", "000905", "399006", "000688"):
        _write_synth_daily_csv(data_dir / f"bench_{bc}.csv", [3500.0 + i * 2.0 for i in range(130)], spread=0.005)
    # 4 只持仓跨 3 个板块（其中 600041 与 600042 高度相关构成冗余对），目标精简为 3 只
    base_up = [20.0 + i * 0.05 for i in range(130)]
    base_down = [30.0 - i * 0.04 for i in range(130)]
    _write_synth_daily_csv(daily_dir / "600041.csv", base_down, spread=0.01)
    _write_synth_daily_csv(daily_dir / "600042.csv", [x * 1.2 for x in base_down], spread=0.01)
    _write_synth_daily_csv(daily_dir / "600043.csv", base_up, spread=0.01)
    _write_synth_daily_csv(daily_dir / "600044.csv", base_up, spread=0.01)
    # 独立第 4 板块的自选股，温和趋势走强
    _write_synth_daily_csv(daily_dir / "600045.csv", [18.0 + i * 0.06 for i in range(130)], spread=0.01)

    cfg = {
        "cash": 150000.0,
        "limits": {"max_further_drawdown": 0.15, "target_max_positions": 3, "max_per_sector": 1, "max_chase_atr": 3.0},
        "holdings": [
            {"code": "600041", "name": "测试冗余甲", "sector": "板块甲", "qty": 1000, "cost": 30.0},
            {"code": "600042", "name": "测试冗余乙", "sector": "板块甲", "qty": 1000, "cost": 36.0},
            {"code": "600043", "name": "测试持仓丙", "sector": "板块乙", "qty": 1000, "cost": 22.0},
            {"code": "600044", "name": "测试持仓丁", "sector": "板块丙", "qty": 1000, "cost": 22.0},
        ],
        "watchlist": [
            {"code": "600045", "name": "测试独立新股", "sector": "板块丁"},
        ],
    }

    # 1) 默认：持仓 4 > target_max_positions(3)，但新买点不受只数限制；旧冗余腿仍提示精简
    rep = personal.analyze_personal(cfg, data_dir=data_dir, live=False)
    w = rep["watchlist"][0]
    assert w["sizing_decision"] == "APPROVED" and w["sizing_qty"] > 0
    by_code = {a["code"]: a for a in rep["next_day_plan"]["actions"]}
    assert by_code["600045"]["exec_type"] == "buy_conditional"
    assert by_code["600045"]["suggested_qty"] == w["sizing_qty"]
    assert "不拦买入" in by_code["600045"]["reason"]
    assert any(by_code[c]["side"] == "sell" for c in ("600041", "600042"))

    # 2) 触及 15% 硬地板仍拦截新开仓
    cfg_floor = {**cfg, "baseline_equity": rep["account"]["equity"] * 1.25}
    rep_floor = personal.analyze_personal(cfg_floor, data_dir=data_dir, live=False)
    act_floor = next(a for a in rep_floor["next_day_plan"]["actions"] if a["code"] == "600045")
    assert act_floor["exec_type"] == "watch" and "硬地板" in act_floor["action"]

    # 3) 显式开启 block_buy_at_max_positions=True 恢复旧的拦截行为
    cfg_cap = {**cfg, "limits": {**cfg["limits"], "block_buy_at_max_positions": True}}
    rep_cap = personal.analyze_personal(cfg_cap, data_dir=data_dir, live=False)
    act_cap = next(a for a in rep_cap["next_day_plan"]["actions"] if a["code"] == "600045")
    assert act_cap["exec_type"] == "watch" and "持仓超上限" in act_cap["action"]

    # 4) 缓存报告含旧版 "target cap" 拒绝时，_upgrade_report_plan 自动重算放行
    stale = {
        **rep,
        "watchlist": [{**w, "sizing_qty": 0, "sizing_decision": "REJECTED", "sizing_reason": "REJECT: open positions >= target cap (consolidate first)"}],
        "next_day_plan": {
            **rep["next_day_plan"],
            "actions": [
                {**a, "side": "watch", "exec_type": "watch", "action": "暂不买（持仓超上限）", "suggested_qty": 0}
                if a["code"] == "600045" else a
                for a in rep["next_day_plan"]["actions"]
            ],
        },
    }
    handler = object.__new__(DeskHandler)
    upgraded = handler._upgrade_report_plan(stale)
    assert upgraded["watchlist"][0]["sizing_decision"] == "APPROVED"
    assert upgraded["watchlist"][0]["sizing_qty"] > 0
    up_act = next(a for a in upgraded["next_day_plan"]["actions"] if a["code"] == "600045")
    assert up_act["exec_type"] == "buy_conditional" and up_act["suggested_qty"] > 0


def test_fundamental_scorer_redlines_financial_sector_and_growth_tech():
    from datetime import date
    from desk import fundamentals as fund

    ref = date(2026, 12, 25)

    # 1) 高成长科技龙头（估值虽 > 120 但在高营收增长+远期合理 PE 下仍可评 strong）
    tech_raw = {
        "valuation": {"pe_ttm": 135.0, "pb": 7.5, "circ_mv_yi": 1500.0},
        "financials": {
            "latest": {"report_date": "2026-09-30", "report_type": "三季报", "rev_yoy": 38.0, "deduct_np": 5e9, "deduct_np_yoy": 65.0, "roe": 15.0, "gross_margin": 42.0, "debt_ratio": 32.0, "ocf_ps": 3.5, "eps": 2.1},
            "prev": {"report_date": "2026-06-30", "report_type": "中报", "rev_yoy": 28.0, "deduct_np": 3e9, "deduct_np_yoy": 40.0},
            "rev_accel": 10.0,
        },
        "profile": {"em_industry": "电子设备-半导体-集成电路"},
        "forecast": {"report_date": "2026-12-31", "notice_date": "2026-12-10", "predict_type": "预增", "amp_low": 40.0, "amp_high": 60.0},
        "unlocks": {"upcoming": [], "urgent_unlock": None},
        "broker_reports": {"report_count_90d": 6, "buy_count": 5, "buy_ratio": 0.833, "forward_pe_next": 32.0, "implied_eps_growth": 0.35, "latest_reports": []},
        "announcements": [{"date": "2026-12-20", "title": "签署重大合同公告", "level": "bullish"}],
        "matched_industry_reports": 2,
        "matched_policy_flashes": 3,
    }
    ev_tech = fund.evaluate_stock_fundamental(tech_raw, name="测试科技龙头", sector="半导体", ref_date=ref)
    assert ev_tech["thesis_status"] == "strong"
    assert ev_tech["fund_score"] >= 72
    assert ev_tech["is_financial"] is False

    # 2) 银行高负债率不应误判为偿债红线破损
    bank_raw = {
        "valuation": {"pe_ttm": 6.5, "pb": 0.65},
        "financials": {
            "latest": {"report_date": "2026-09-30", "report_type": "三季报", "rev_yoy": 2.5, "deduct_np": 3e10, "deduct_np_yoy": 3.0, "roe": 9.5, "gross_margin": None, "debt_ratio": 91.5, "ocf_ps": 12.0, "eps": 1.8},
            "prev": {"report_date": "2026-06-30", "report_type": "中报", "rev_yoy": 1.8, "deduct_np": 2e10, "deduct_np_yoy": 2.5},
            "rev_accel": 0.7,
        },
        "profile": {"em_industry": "金融-银行"},
        "broker_reports": {"report_count_90d": 4, "buy_count": 4, "buy_ratio": 1.0, "forward_pe_next": 6.0},
        "announcements": [],
    }
    ev_bank = fund.evaluate_stock_fundamental(bank_raw, name="测试银行", sector="银行", ref_date=ref)
    assert ev_bank["is_financial"] is True
    assert ev_bank["red_flags"] == []
    assert ev_bank["thesis_status"] in ("intact", "strong")

    # 3) 立案/违约公告强制 broken，且 AI 权限护栏绝不能洗白 broken
    bad_raw = {
        **tech_raw,
        "announcements": [{"date": "2026-12-22", "title": "关于收到证监会立案告知书的公告", "level": "severe_redline"}],
    }
    ev_bad = fund.evaluate_stock_fundamental(bad_raw, name="测试雷股", sector="半导体", ref_date=ref)
    assert ev_bad["thesis_status"] == "broken"
    assert any("立案" in x for x in ev_bad["red_flags"])
    guarded = fund.apply_ai_synthesis_guard(ev_bad, {"ai_verdict": "强化", "one_line_thesis": "试图洗白", "evidence_refs": ["x"], "risks": []})
    assert guarded["thesis_status"] == "broken"

    # 4) AI 仅在带 evidence_refs + risks 时才可将非 broken 标的降级为 broken
    no_ev = fund.apply_ai_synthesis_guard(ev_tech, {"ai_verdict": "证伪", "evidence_refs": [], "risks": ["空口猜测"]})
    assert no_ev["thesis_status"] == "strong"
    with_ev = fund.apply_ai_synthesis_guard(ev_tech, {"ai_verdict": "证伪", "evidence_refs": ["2026-12-20 公告"], "risks": ["核心客户终止合作"]})
    assert with_ev["thesis_status"] == "broken"

    # 5) 无任何数据时返回 unverified，不误触发
    ev_empty = fund.evaluate_stock_fundamental({}, name="测试空股", sector="自选", ref_date=ref)
    assert ev_empty["thesis_status"] == "unverified" and ev_empty["fund_score"] is None

    # 6) 连续两期营收<-15%且扣非恶化 -> 硬红线 broken；ST 股票 -> broken
    two_bad = {
        "financials": {
            "latest": {"report_date": "2026-09-30", "rev_yoy": -22.0, "deduct_np": -5e7, "deduct_np_yoy": -120.0},
            "prev": {"report_date": "2026-06-30", "rev_yoy": -18.0, "deduct_np": -2e7, "deduct_np_yoy": -80.0},
        },
        "announcements": [],
    }
    assert fund.evaluate_stock_fundamental(two_bad, name="测试连亏", ref_date=ref)["thesis_status"] == "broken"
    assert fund.evaluate_stock_fundamental(tech_raw, name="*ST测试", ref_date=ref)["thesis_status"] == "broken"


def test_logic_x_price_matrix_core_protection_and_broken_exit_and_buy_gates(tmp_path):
    from desk import personal

    data_dir = tmp_path / "data"
    daily_dir = data_dir / "daily"
    for bc in ("000300", "000905", "399006", "000688"):
        _write_synth_daily_csv(data_dir / f"bench_{bc}.csv", [3500.0 + i * 2.0 for i in range(130)], spread=0.005)

    # 600051：核心长线股，近期跌破20日低但仍稳稳高于60日低 -> 核心仓守60日结构线，不按20日低洗出
    closes_core = [95.0] * 90 + [108.0 + i * 0.2 for i in range(15)] + [110.0 - i * 0.2 for i in range(24)] + [103.0]
    _write_synth_daily_csv(daily_dir / "600051.csv", closes_core[-130:], spread=0.005)
    # 600052：深套超卖但基本面 broken -> 取消超卖暂缓保护，强制立即全清
    closes_brk = [50.0 - i * 0.25 for i in range(130)]
    _write_synth_daily_csv(daily_dir / "600052.csv", closes_brk, spread=0.01)
    # 600053：趋势走强自选但基本面 broken -> 排雷拦截暂不买
    closes_up = [20.0 + i * 0.06 for i in range(130)]
    _write_synth_daily_csv(daily_dir / "600053.csv", closes_up, spread=0.01)
    # 600054：趋势走强自选但 15 天后大额限售解禁 -> 解禁窗口拦截暂不买
    _write_synth_daily_csv(daily_dir / "600054.csv", closes_up, spread=0.01)
    # 600055：趋势走强自选 + 逻辑强劲 -> 条件买入放行
    _write_synth_daily_csv(daily_dir / "600055.csv", closes_up, spread=0.01)

    fund_snap = {
        "updated_at": "2026-12-25T15:35:00+08:00",
        "macro_policy_summary": "测试政策支持半导体与高端制造",
        "ai_used": False,
        "stocks": {
            "600051": {"thesis_status": "strong", "thesis_label": "🟢 逻辑强劲", "fund_score": 82, "rev_yoy": 35.0, "pe_ttm": 28.0, "red_flags": [], "watch_flags": [], "positives": ["高增长"]},
            "600052": {"thesis_status": "broken", "thesis_label": "🔴 逻辑破损/排雷", "fund_score": 25, "red_flags": ["立案调查"], "watch_flags": []},
            "600053": {"thesis_status": "broken", "thesis_label": "🔴 逻辑破损/排雷", "fund_score": 20, "red_flags": ["业绩预告首亏"], "watch_flags": []},
            "600054": {"thesis_status": "intact", "thesis_label": "🔵 逻辑完好", "fund_score": 60, "urgent_unlock": {"free_date": "2027-01-10", "days_left": 16, "total_ratio": 0.12, "free_ratio": 0.25}, "red_flags": [], "watch_flags": ["解禁"]},
            "600055": {"thesis_status": "strong", "thesis_label": "🟢 逻辑强劲", "fund_score": 85, "rev_yoy": 40.0, "pe_ttm": 25.0, "red_flags": [], "watch_flags": [], "positives": ["高景气"]},
        },
    }

    cfg = {
        "cash": 200000.0,
        "limits": {"max_further_drawdown": 0.15, "target_max_positions": 3, "max_per_sector": 1},
        "holdings": [
            {"code": "600051", "name": "测试核心股", "sector": "板块A", "qty": 500, "cost": 100.0, "tier": "auto"},
            {"code": "600052", "name": "测试破损旧仓", "sector": "板块B", "qty": 1000, "cost": 45.0, "tier": "core"},
        ],
        "watchlist": [
            {"code": "600053", "name": "测试排雷自选", "sector": "板块C"},
            {"code": "600054", "name": "测试解禁自选", "sector": "板块D"},
            {"code": "600055", "name": "测试优质自选", "sector": "板块E"},
        ],
    }

    rep = personal.analyze_personal(cfg, data_dir=data_dir, live=False, fundamentals=fund_snap)
    h_by = {h["code"]: h for h in rep["holdings"]}
    assert h_by["600051"]["effective_tier"] == "core"
    assert h_by["600051"]["hard_stop_source"] in ("60日结构线", "核心初始止损", "核心吊灯4.5ATR")
    assert h_by["600052"]["effective_tier"] == "broken_exit"

    a_by = {a["code"]: a for a in rep["next_day_plan"]["actions"]}
    assert a_by["600051"]["exec_type"] == "hold"
    assert "60日结构线" in a_by["600051"]["action"]
    assert a_by["600052"]["exec_type"] == "sell_now" and a_by["600052"]["suggested_qty"] == 1000
    assert "逻辑破损" in a_by["600052"]["action"]
    assert a_by["600053"]["exec_type"] == "watch" and "排雷" in a_by["600053"]["action"]
    assert a_by["600054"]["exec_type"] == "watch" and "解禁" in a_by["600054"]["action"]
    assert a_by["600055"]["exec_type"] == "buy_conditional" and "8道" in a_by["600055"]["reason"]


def test_fundamentals_cache_html_wecom_monitor_and_api_endpoint(tmp_path, monkeypatch):
    import json
    import threading
    from datetime import datetime
    from zoneinfo import ZoneInfo
    import requests
    from desk import fundamentals as fund, monitor, notify, personal, serve

    data_dir = tmp_path / "data"
    daily_dir = data_dir / "daily"
    state_dir = tmp_path / "state"
    rep_dir = tmp_path / "reports"
    state_dir.mkdir(parents=True)
    rep_dir.mkdir(parents=True)
    for bc in ("000300", "000905", "399006", "000688"):
        _write_synth_daily_csv(data_dir / f"bench_{bc}.csv", [3500.0 + i * 2.0 for i in range(130)], spread=0.005)
    pd.DataFrame({"trade_date": [d.strftime("%Y-%m-%d") for d in pd.bdate_range(start="2026-06-01", periods=140)]}).to_csv(data_dir / "trade_cal.csv", index=False)
    _write_synth_daily_csv(daily_dir / "600061.csv", [30.0 - i * 0.08 for i in range(130)], spread=0.01)

    fake_snap = {
        "updated_at": "2026-12-25T15:35:00+08:00",
        "as_of_date": "2026-12-25",
        "ai_used": False,
        "ai_model": "",
        "macro_policy_summary": "测试政策支持高端制造",
        "industry_reports": [{"title": "测试行业深度<script>", "url": "https://data.eastmoney.com/report/zw_industry.jshtml?infocode=TEST", "date": "2026-12-25", "industry": "半导体", "org": "测试券商"}],
        "policy_flashes": [{"title": "测试政策快讯", "time": "2026-12-25 10:00:00"}],
        "stocks": {
            "600061": {
                "code": "600061", "name": "测试监控股", "sector": "板块X",
                "thesis_status": "broken", "thesis_label": "🔴 逻辑破损/排雷", "fund_score": 22,
                "pe_ttm": 88.0, "pb": 5.1, "rev_yoy": -20.0, "deduct_np_yoy": -90.0,
                "red_flags": ["立案调查"], "watch_flags": [], "positives": [],
                "urgent_unlock": {"free_date": "2027-01-05", "days_left": 11, "total_ratio": 0.1, "free_ratio": 0.2},
            }
        },
        "broken_codes": ["600061"],
    }

    def _fake_refresh(cfg, state_dir, api_key="", use_ai=True, **kw):
        (Path(state_dir) / fund.CACHE_FILENAME).write_text(
            json.dumps(fake_snap, ensure_ascii=False), encoding="utf-8"
        )
        return fake_snap

    monkeypatch.setattr(fund, "refresh_fundamentals_cache", _fake_refresh)
    cfg = {
        "cash": 100000.0,
        "limits": {"max_further_drawdown": 0.15, "target_max_positions": 3},
        "holdings": [{"code": "600061", "name": "测试监控股", "sector": "板块X", "qty": 1000, "cost": 30.0, "tier": "core", "thesis_note": "初始逻辑"}],
        "watchlist": [],
    }
    saved = personal.save_and_rebuild_personal(
        cfg, state_dir=state_dir, data_dir=data_dir, reports_dir=rep_dir,
        live=False, refresh_history=False, send_notify=False,
    )
    assert saved["config"]["holdings"][0]["tier"] == "core"
    assert saved["config"]["holdings"][0]["thesis_note"] == "初始逻辑"

    # 启动本地服务验证 POST /api/personal/refresh-fundamentals + HTML 转义 + 企微卡片 + 监控取消暂缓
    srv = serve.create_server(host="127.0.0.1", port=0, reports_dir=rep_dir, state_dir=state_dir, data_dir=data_dir, live=False, write_enabled=True, access_password="")
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        r = requests.post(f"http://127.0.0.1:{port}/api/personal/refresh-fundamentals", json={"use_ai": False}, timeout=5)
        assert r.status_code == 200
        body = r.json()
        assert body["ok"] is True and body["broken_count"] == 1
        page = requests.get(f"http://127.0.0.1:{port}/my", timeout=5)
        assert page.status_code == 200
        assert "政策 · 产业趋势 · 公司基本面体检与排雷" in page.text
        assert "基本面/合规排雷警报" in page.text
        assert "测试行业深度<script>" not in page.text and "测试行业深度&lt;script&gt;" in page.text
        assert "🧠 刷新基本面/政策" in page.text
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(timeout=2)

    rep_loaded = json.loads((rep_dir / "my_desk.json").read_text(encoding="utf-8"))
    chunks = notify.format_wecom_markdown(rep_loaded, max_bytes=3900)
    joined = "\n".join(chunks)
    assert "基本面与政策速览" in joined and "排雷红线" in joined and "临近解禁" in joined
    for ch in chunks:
        assert len(ch.encode("utf-8")) <= 3900
        assert "|---" not in ch

    # monitor：即使 RSI<30 且处于 09:35 早盘噪音窗，只要 thesis_status=='broken' 必须维持 critical
    tz = ZoneInfo("Asia/Shanghai")
    mon_cfg = monitor.parse_monitor_config({"enabled": True, "interval_minutes": 15, "cooldown_minutes": 60})
    m_rep = {
        "account": {"equity": 120000.0, "equity_floor": 100000.0, "floor_breached": False},
        "holdings": [{
            **rep_loaded["holdings"][0],
            "regime": "legacy_deep", "rsi14": 22.0, "thesis_status": "broken", "hard_stop": 21.0, "hard_stop_source": "20日低",
        }],
        "watchlist": [],
        "next_day_plan": {"actions": []},
    }
    mres = monitor.evaluate_intraday_alerts(
        m_rep,
        {"600061": {"price": 20.5, "preclose": 21.2, "chg_pct": -0.033}},
        [], {}, mon_cfg, now_dt=datetime(2026, 12, 25, 9, 35, tzinfo=tz),
    )
    sb = next(a for a in mres["alerts"] if a["rule"] == "stop_breach")
    assert sb["level"] == "critical" and "排雷" in sb["headline"]


def test_fundamental_inflection_dual_negative_and_esop_classification():
    from desk import fundamentals as fund

    # 1. ESOP 员工持股回购注销不应误判为利好
    assert fund._classify_announcement("测试公司:关于拟回购注销公司2024年员工持股计划部分股份的公告") == "neutral"
    assert fund._classify_announcement("测试公司:关于以集中竞价交易方式回购公司股份的回购报告书") == "bullish"

    # 2. 周期利润拐点（PE_TTM=150, rev_yoy=14, deduct_np_yoy=325）不应误标 valuation_stretched
    ev_inflect = fund.evaluate_stock_fundamental(
        {
            "valuation": {"pe_ttm": 150.0, "pb": 4.2},
            "financials": {
                "latest": {
                    "report_date": "2026-09-30",
                    "rev_yoy": 14.0,
                    "deduct_np": 500_000_000.0,
                    "deduct_np_yoy": 325.0,
                    "roe": 4.0,
                    "gross_margin": 24.0,
                    "debt_ratio": 36.0,
                    "ocf_ps": 3.5,
                    "eps": 0.85,
                }
            },
            "matched_policy_flashes": 2,
        },
        name="测试拐点股",
        sector="半导体",
    )
    assert ev_inflect["valuation_stretched"] is False
    assert ev_inflect["fund_score"] >= 65
    assert ev_inflect["thesis_status"] in ("intact", "strong")

    # 3. 扣非与经营现金流双负应进入观察警告（不能再是干净 intact）
    ev_dual_neg = fund.evaluate_stock_fundamental(
        {
            "valuation": {"pe_ttm": -120.0, "pb": 3.0},
            "financials": {
                "latest": {
                    "report_date": "2026-09-30",
                    "rev_yoy": -20.0,
                    "deduct_np": -300_000_000.0,
                    "deduct_np_yoy": -160.0,
                    "roe": -1.5,
                    "gross_margin": 22.0,
                    "debt_ratio": 66.0,
                    "ocf_ps": -5.0,
                    "eps": -0.2,
                }
            },
        },
        name="测试双负股",
        sector="制造",
    )
    assert any("双负" in w for w in ev_dual_neg["watch_flags"])
    assert ev_dual_neg["thesis_status"] == "watch"

    # 4. 高增龙头（fund_score >= 72, rev_yoy >= 25）仅带 1 条非严重观察项（如营运现金流背离）仍判 strong
    ev_growth = fund.evaluate_stock_fundamental(
        {
            "valuation": {"pe_ttm": 108.0, "pb": 12.0},
            "financials": {
                "latest": {
                    "report_date": "2026-09-30",
                    "rev_yoy": 55.0,
                    "deduct_np": 2_000_000_000.0,
                    "deduct_np_yoy": 42.0,
                    "roe": 12.0,
                    "gross_margin": 56.0,
                    "debt_ratio": 25.0,
                    "ocf_ps": -1.0,
                    "eps": 1.2,
                }
            },
            "broker_reports": {"report_count_90d": 3, "buy_ratio": 1.0, "forward_pe_next": 75.0},
            "matched_policy_flashes": 2,
        },
        name="测试龙头股",
        sector="半导体",
    )
    assert ev_growth["fund_score"] >= 72
    assert ev_growth["thesis_status"] == "strong"
    assert any("盈利现金流背离" in w for w in ev_growth["watch_flags"])


def test_core_promotion_before_legacy_deep_and_strength_ranking(tmp_path):
    from desk import personal

    data_dir = tmp_path / "data"
    daily_dir = data_dir / "daily"
    daily_dir.mkdir(parents=True)
    idx = pd.bdate_range("2026-06-01", periods=130)
    # 深套旧仓（cost=150, last=103），跌破 low20_prior(~105) 但仍在 low60_prior(95) 上方
    closes = [95.0] * 90 + [108.0 + i * 0.2 for i in range(15)] + [110.0 - i * 0.2 for i in range(24)] + [103.0]
    df = pd.DataFrame(
        {
            "date": idx.strftime("%Y-%m-%d"),
            "open": closes,
            "high": [c + 1.0 for c in closes],
            "low": [c - 1.0 for c in closes],
            "close": closes,
            "volume": [100000] * len(closes),
            "hfq_factor": [1.0] * len(closes),
        }
    )
    df.to_csv(daily_dir / "600071.csv", index=False)

    fund_snap = {
        "updated_at": "2026-12-25T15:35:00+08:00",
        "as_of_date": "2026-12-25",
        "stocks": {
            "600071": {
                "code": "600071",
                "thesis_status": "intact",
                "thesis_label": "🔵 逻辑完好",
                "fund_score": 66,
                "watch_flags": [],
                "red_flags": [],
            }
        },
    }
    cfg = {
        "cash": 50000.0,
        "limits": {"max_further_drawdown": 0.15, "target_max_positions": 3},
        "holdings": [{"code": "600071", "name": "测试深套优质股", "sector": "板块A", "qty": 1000, "cost": 150.0, "tier": "auto"}],
        "watchlist": [],
    }
    rep = personal.analyze_personal(cfg, data_dir=data_dir, live=False, fundamentals=fund_snap)
    h = rep["holdings"][0]
    assert h["regime"] == "legacy_deep"
    assert h["effective_tier"] == "core"
    assert h["hard_stop_source"] in ("60日结构线", "核心初始止损", "核心吊灯4.5ATR")
    act = rep["next_day_plan"]["actions"][0]
    assert act["exec_type"] == "hold" and "60日结构线" in act["action"]

    # _strength_score：基本面更强者应优于基本面待察且带解禁者
    s_strong = personal._strength_score({
        "trend_state": "弱势承压", "vs_ma20_pct": -0.05, "vol60": 0.4, "ret_20d": -0.05,
        "thesis_status": "intact", "fund_score": 61,
    })
    s_weak = personal._strength_score({
        "trend_state": "弱势承压", "vs_ma20_pct": -0.04, "vol60": 0.4, "ret_20d": -0.04,
        "thesis_status": "watch", "fund_score": 35, "urgent_unlock": {"days_left": 25},
    })
    assert s_strong > s_weak


def test_monitor_midday_gate_snapshot_consistency_and_fundamentals_wiring(tmp_path, monkeypatch):
    from datetime import datetime
    from zoneinfo import ZoneInfo
    from desk import fundamentals as fund, monitor, notify, personal

    tz = ZoneInfo("Asia/Shanghai")
    mon_cfg = monitor.parse_monitor_config({"enabled": True, "interval_minutes": 15, "cooldown_minutes": 60})
    base_rep = {
        "mode": "live_quotes",
        "indices": {"csi300": {"chg_pct": -0.0067}, "chinext": {"chg_pct": -0.0199}, "star50": {"chg_pct": -0.0286}},
        "account": {"equity": 200000.0, "equity_floor": 170000.0, "floor_breached": False, "position_ratio": 0.8, "cash": 40000.0},
        "holdings": [
            {
                "code": "600072", "name": "测试破防股", "board": "main", "board_label": "主板", "sector": "板块A",
                "qty": 1000, "cost": 60.0, "last": 38.4, "preclose": 39.8, "day_chg_pct": -0.035, "mv": 38400.0,
                "regime": "legacy_deep", "effective_tier": "legacy_deep", "thesis_status": "watch",
                "thesis_label": "🟡 基本面待察", "fund_score": 38, "rsi14": 38.0, "atr20": 1.6,
                "ma10": 40.0, "ma20": 41.2, "high20": 43.0, "low20": 38.8, "low20_prior": 38.8,
                "hard_stop": 38.8, "hard_stop_source": "20日低", "stop_2atr": 35.2,
                "urgent_unlock": {"days_left": 31},
            },
            {
                "code": "600073", "name": "测试排雷股", "board": "main", "board_label": "主板", "sector": "板块B",
                "qty": 1000, "cost": 30.0, "last": 20.5, "preclose": 21.2, "day_chg_pct": -0.033, "mv": 20500.0,
                "regime": "legacy_deep", "effective_tier": "broken_exit", "thesis_status": "broken",
                "thesis_label": "🔴 逻辑破损/排雷", "fund_score": 20, "rsi14": 25.0, "atr20": 1.0,
                "ma10": 22.0, "ma20": 23.0, "high20": 24.0, "low20": 21.0, "low20_prior": 21.0,
                "hard_stop": 21.0, "hard_stop_source": "20日低", "stop_2atr": 18.5,
            },
        ],
        "watchlist": [],
        "next_day_plan": {
            "actions": [
                {"code": "600072", "side": "sell", "priority": 1, "exec_type": "sell_now", "action": "立即止损减仓（已破20日低）", "suggested_qty": 500},
                {"code": "600073", "side": "sell", "priority": 1, "exec_type": "sell_now", "action": "立即全清（逻辑破损/排雷）", "suggested_qty": 1000},
            ]
        },
    }
    quotes = {
        "600072": {"price": 38.4, "preclose": 39.8, "chg_pct": -0.035},
        "600073": {"price": 20.5, "preclose": 21.2, "chg_pct": -0.033},
    }
    # 1. 14:15 盘中普跌未确认：纯价格破位降级 watch 且底部快照同步改写；broken 维持 critical
    res_mid = monitor.evaluate_intraday_alerts(base_rep, quotes, [], {}, mon_cfg, now_dt=datetime(2026, 12, 25, 14, 15, tzinfo=tz))
    assert res_mid["broad_selloff"] is True
    alerts_mid = {(a["code"], a["rule"]): a for a in res_mid["alerts"]}
    assert alerts_mid[("600072", "stop_breach")]["level"] == "watch"
    assert "待14:30尾盘确认" in alerts_mid[("600072", "stop_breach")]["headline"]
    assert alerts_mid[("600073", "stop_breach")]["level"] == "critical"
    snaps_mid = {s["code"]: s for s in res_mid["holdings_snapshot"]}
    assert snaps_mid["600072"]["action"] == "盘中破防线·待14:30尾盘确认" and snaps_mid["600072"]["priority"] == 2
    assert snaps_mid["600072"]["urgent_unlock_days"] == 31
    assert snaps_mid["600073"]["priority"] == 1

    # 2. 14:45 尾盘确认窗口：升级 critical + close_confirm_exit
    res_close = monitor.evaluate_intraday_alerts(base_rep, quotes, [], {}, mon_cfg, now_dt=datetime(2026, 12, 25, 14, 45, tzinfo=tz))
    alerts_close = {(a["code"], a["rule"]): a for a in res_close["alerts"]}
    assert alerts_close[("600072", "stop_breach")]["level"] == "critical"
    assert "尾盘确认" in alerts_close[("600072", "stop_breach")]["guidance"]
    assert ("600072", "close_confirm_exit") in alerts_close

    # 3. 紧急条件（账户硬地板/利空/急跌）：14:15 也保持 critical
    floor_rep = {**base_rep, "account": {**base_rep["account"], "floor_breached": True}}
    res_floor = monitor.evaluate_intraday_alerts(floor_rep, quotes, [], {}, mon_cfg, now_dt=datetime(2026, 12, 25, 14, 15, tzinfo=tz))
    assert {(a["code"], a["rule"]): a for a in res_floor["alerts"]}[("600072", "stop_breach")]["level"] == "critical"

    bear_news = [{"id": "bn1", "code": "600072", "sentiment": "bearish", "title": "业绩下修公告", "source": "公告"}]
    res_bn = monitor.evaluate_intraday_alerts(base_rep, quotes, bear_news, {}, mon_cfg, now_dt=datetime(2026, 12, 25, 14, 15, tzinfo=tz))
    assert {(a["code"], a["rule"]): a for a in res_bn["alerts"]}[("600072", "stop_breach")]["level"] == "critical"

    # 4. 企微卡片含分层/基本面/解禁/防线来源徽章且 <= 3900B
    chunks = notify.format_monitor_wecom_markdown(res_mid, max_bytes=3900)
    joined = "\n".join(chunks)
    assert "[旧仓·🟡38分(31天解禁)]" in joined and "距20日低" in joined
    for ch in chunks:
        assert len(ch.encode("utf-8")) <= 3900

    # 5. run_monitor_cycle 透传 state_dir 与 fundamentals_cache
    state_dir = tmp_path / "state"
    data_dir = tmp_path / "data"
    rep_dir = tmp_path / "reports"
    state_dir.mkdir()
    (data_dir / "daily").mkdir(parents=True)
    rep_dir.mkdir()
    (state_dir / "my_desk.json").write_text(
        json.dumps({"cash": 50000.0, "holdings": [{"code": "600072", "name": "测试破防股", "sector": "板块A", "qty": 1000, "cost": 60.0}], "watchlist": []}),
        encoding="utf-8",
    )
    fake_snap = {"updated_at": "2026-12-25T15:35:00+08:00", "stocks": {"600072": {"code": "600072", "thesis_status": "strong", "fund_score": 88}}}
    seen = {}

    monkeypatch.setattr(fund, "get_fundamentals_snapshot", lambda cfg, state_dir, live=True, force=False, use_ai=False: fake_snap)
    def _fake_analyze(cfg, **kw):
        seen.update(kw)
        return base_rep
    monkeypatch.setattr(personal, "analyze_personal", _fake_analyze)
    monitor.run_monitor_cycle(state_dir=state_dir, data_dir=data_dir, reports_dir=rep_dir, force=True, push=False, live=False, now_dt=datetime(2026, 12, 25, 14, 15, tzinfo=tz))
    assert seen["state_dir"] == state_dir
    assert seen["fundamentals"] == fake_snap


def test_live_trading_date_resolution_and_stale_csv_refresh(tmp_path, monkeypatch):
    from datetime import datetime
    from zoneinfo import ZoneInfo
    from desk import personal
    from data import fetch as data_fetch

    tz = ZoneInfo("Asia/Shanghai")
    data_dir = tmp_path / "data"
    daily_dir = data_dir / "daily"
    daily_dir.mkdir(parents=True)

    cal_dates = [
        "2026-12-23", "2026-12-24", "2026-12-25",
        "2026-12-28", "2026-12-29", "2026-12-30", "2026-12-31",
    ]
    pd.DataFrame({"trade_date": cal_dates}).to_csv(data_dir / "calendar.csv", index=False)

    idx = pd.bdate_range("2026-07-06", end="2026-12-25")
    closes = [100.0 + i * 0.1 for i in range(len(idx))]
    df_stale = pd.DataFrame({
        "date": idx.strftime("%Y-%m-%d"),
        "open": closes, "high": [c + 1.0 for c in closes], "low": [c - 1.0 for c in closes],
        "close": closes, "volume": [100000] * len(closes), "hfq_factor": [1.0] * len(closes),
    })
    df_stale.to_csv(daily_dir / "600081.csv", index=False)
    for bc in ("000300", "000905", "399006", "000688"):
        df_stale.to_csv(data_dir / f"bench_{bc}.csv", index=False)

    # 1. 盘中 2026-12-29 09:45（日线仍停留在 2026-12-25）：绝不能显示“下一交易日: 2026-12-28”
    d_intra = personal.resolve_plan_dates(data_dir, "2026-12-25", live=True, now_dt=datetime(2026, 12, 29, 9, 45, tzinfo=tz))
    assert d_intra["plan_date"] == "2026-12-29"
    assert d_intra["next_trade_date"] == "2026-12-30"
    assert d_intra["date_phase"] == "intraday"
    assert "当前交易日: 2026-12-29 · 下一交易日: 2026-12-30" in d_intra["header_date_text"]
    assert "下一交易日: 2026-12-28" not in d_intra["header_date_text"]

    # 2. 盘前 08:50
    d_pre = personal.resolve_plan_dates(data_dir, "2026-12-25", live=True, now_dt=datetime(2026, 12, 29, 8, 50, tzinfo=tz))
    assert d_pre["plan_date"] == "2026-12-29" and d_pre["next_trade_date"] == "2026-12-29" and d_pre["date_phase"] == "premarket"

    # 3. 盘后 15:35
    d_after = personal.resolve_plan_dates(data_dir, "2026-12-29", live=True, now_dt=datetime(2026, 12, 29, 15, 35, tzinfo=tz))
    assert d_after["plan_date"] == "2026-12-30" and d_after["next_trade_date"] == "2026-12-30" and d_after["date_phase"] == "after_close"

    # 4. 周末 2026-12-27
    d_wknd = personal.resolve_plan_dates(data_dir, "2026-12-25", live=True, now_dt=datetime(2026, 12, 27, 11, 0, tzinfo=tz))
    assert d_wknd["plan_date"] == "2026-12-28" and d_wknd["next_trade_date"] == "2026-12-28" and d_wknd["date_phase"] == "after_close"

    # 5. 离线 live=False：维持基于 CSV 的 next_trading_date
    d_off = personal.resolve_plan_dates(data_dir, "2026-12-25", live=False, now_dt=datetime(2026, 12, 29, 9, 45, tzinfo=tz))
    assert d_off["plan_date"] == "2026-12-28" and d_off["next_trade_date"] == "2026-12-28"

    # 6. analyze_personal(live=True, now_dt=...) 与 render_html/md 输出正确日期
    cfg = {
        "cash": 50000.0,
        "limits": {"max_further_drawdown": 0.15, "target_max_positions": 3},
        "holdings": [{"code": "600081", "name": "测试日期股", "sector": "板块A", "qty": 1000, "cost": 100.0}],
        "watchlist": [],
    }
    fake_q = {"600081": {"name": "测试日期股", "price": 112.0, "preclose": 111.0, "chg_pct": 0.009}}
    rep = personal.analyze_personal(
        cfg, data_dir=data_dir, live=True, _cached_quotes=(fake_q, {}, True),
        now_dt=datetime(2026, 12, 29, 9, 45, tzinfo=tz),
    )
    assert rep["plan_date"] == "2026-12-29" and rep["next_trade_date"] == "2026-12-30"
    html_out = personal.render_html(rep)
    md_out = personal.render_action_plan_md(rep)
    assert "当前交易日: 2026-12-29 · 下一交易日: 2026-12-30" in html_out
    assert "下一交易日: 2026-12-28" not in html_out
    assert "今日盘中操作指导清单（2026-12-29 实时" in html_out
    assert "# 今日盘中操作指导清单（2026-12-29 实时）" in md_out
    assert "wb-mon-action-interval" in html_out and "wb-mon-anomaly-interval" in html_out and "wb-mon-news-interval" in html_out

    # 7. ensure_personal_data(auto_refresh_stale=True)：2026-12-25 在 2026-12-29 09:45 触发补拉；若已到 2026-12-28 则零请求
    calls = {"cal": 0, "bench": 0, "codes": []}
    monkeypatch.setattr(data_fetch, "fetch_calendar", lambda target: calls.__setitem__("cal", calls["cal"] + 1))
    monkeypatch.setattr(data_fetch, "fetch_benchmarks", lambda target: calls.__setitem__("bench", calls["bench"] + 1))
    def _fake_one(code, start, end, skip, target):
        calls["codes"].append(code)
        return {"status": "ok"}
    monkeypatch.setattr(data_fetch, "fetch_one", _fake_one)

    res_stale = personal.ensure_personal_data(cfg, data_dir=data_dir, auto_refresh_stale=True, now_dt=datetime(2026, 12, 29, 9, 45, tzinfo=tz))
    assert calls["bench"] == 1 and calls["codes"] == ["600081"] and res_stale["fetched"] == ["600081"]

    # 更新至 2026-12-28 后再次调用应零网络请求
    idx_fresh = pd.bdate_range("2026-07-06", end="2026-12-28")
    cl_fresh = [100.0 + i * 0.1 for i in range(len(idx_fresh))]
    df_fresh = pd.DataFrame({
        "date": idx_fresh.strftime("%Y-%m-%d"),
        "open": cl_fresh, "high": [c + 1.0 for c in cl_fresh], "low": [c - 1.0 for c in cl_fresh],
        "close": cl_fresh, "volume": [100000] * len(cl_fresh), "hfq_factor": [1.0] * len(cl_fresh),
    })
    df_fresh.to_csv(daily_dir / "600081.csv", index=False)
    for bc in ("000300", "000905", "399006", "000688"):
        df_fresh.to_csv(data_dir / f"bench_{bc}.csv", index=False)
    calls = {"cal": 0, "bench": 0, "codes": []}
    res_fresh = personal.ensure_personal_data(cfg, data_dir=data_dir, auto_refresh_stale=True, now_dt=datetime(2026, 12, 29, 9, 45, tzinfo=tz))
    assert calls["cal"] == 0 and calls["bench"] == 0 and calls["codes"] == [] and res_fresh["fetched"] == []


def test_separate_monitor_push_intervals_buffering_and_disable(tmp_path):
    from datetime import datetime
    from zoneinfo import ZoneInfo
    from desk import monitor, notify, personal

    tz = ZoneInfo("Asia/Shanghai")

    # 1. parse_monitor_config 兼容旧 cooldown_minutes 并保留 0
    mc_legacy = monitor.parse_monitor_config({"enabled": True, "cooldown_minutes": 45})
    assert mc_legacy["action_interval_minutes"] == 45
    assert mc_legacy["anomaly_interval_minutes"] == 45
    assert mc_legacy["news_interval_minutes"] == 45

    mc_zero = monitor.parse_monitor_config({
        "enabled": True,
        "action_interval_minutes": 15,
        "anomaly_interval_minutes": 60,
        "news_interval_minutes": 0,
    })
    assert mc_zero["action_interval_minutes"] == 15
    assert mc_zero["anomaly_interval_minutes"] == 60
    assert mc_zero["news_interval_minutes"] == 0

    # 保存后再读回必须保留 0
    data_dir = tmp_path / "data"
    daily_dir = data_dir / "daily"
    daily_dir.mkdir(parents=True)
    idx = pd.bdate_range("2026-07-06", end="2026-12-28")
    cl = [20.0] * len(idx)
    pd.DataFrame({
        "date": idx.strftime("%Y-%m-%d"), "open": cl, "high": [21.0] * len(idx),
        "low": [19.0] * len(idx), "close": cl, "volume": [100000] * len(idx), "hfq_factor": [1.0] * len(idx),
    }).to_csv(daily_dir / "600082.csv", index=False)
    for bc in ("000300", "000905", "399006", "000688"):
        pd.DataFrame({"date": idx.strftime("%Y-%m-%d"), "open": cl, "high": [21.0] * len(idx), "low": [19.0] * len(idx), "close": cl, "volume": [100000] * len(idx)}).to_csv(data_dir / f"bench_{bc}.csv", index=False)
    pd.DataFrame({"trade_date": idx.strftime("%Y-%m-%d")}).to_csv(data_dir / "calendar.csv", index=False)

    saved = personal.save_and_rebuild_personal(
        {
            "cash": 50000.0,
            "holdings": [{"code": "600082", "name": "测试间隔股", "sector": "板块A", "qty": 1000, "cost": 20.0}],
            "watchlist": [],
            "monitor": mc_zero,
        },
        state_dir=tmp_path / "state",
        data_dir=data_dir,
        reports_dir=tmp_path / "reports",
        live=False,
        refresh_history=False,
        send_notify=False,
    )
    assert saved["config"]["monitor"]["news_interval_minutes"] == 0
    assert saved["config"]["monitor"]["action_interval_minutes"] == 15

    # 2. 独立间隔触发 + 新闻缓冲不丢失
    mon_cfg = monitor.parse_monitor_config({
        "enabled": True,
        "interval_minutes": 15,
        "action_interval_minutes": 15,
        "anomaly_interval_minutes": 60,
        "news_interval_minutes": 120,
    })
    rep = {
        "mode": "live_quotes",
        "indices": {"csi300": {"chg_pct": 0.0}, "chinext": {"chg_pct": 0.0}, "star50": {"chg_pct": 0.0}},
        "account": {"equity": 100000.0, "equity_floor": 85000.0, "floor_breached": False, "position_ratio": 0.8, "cash": 20000.0},
        "holdings": [{
            "code": "600082", "name": "测试间隔股", "board": "main", "board_label": "主板", "sector": "板块A",
            "qty": 1000, "cost": 20.0, "last": 21.0, "preclose": 20.0, "day_chg_pct": 0.05, "mv": 21000.0,
            "regime": "trend", "effective_tier": "swing", "thesis_status": "intact", "fund_score": 60,
            "rsi14": 55.0, "atr20": 0.8, "ma10": 20.5, "ma20": 20.2, "high20": 20.8, "low20": 19.0, "low20_prior": 19.0,
            "hard_stop": 19.0, "hard_stop_source": "20日低", "stop_2atr": 19.4,
        }],
        "watchlist": [],
        "next_day_plan": {
            "actions": [{
                "code": "600082", "side": "sell", "priority": 2, "exec_type": "sell_conditional",
                "action": "条件减仓", "suggested_qty": 500, "trigger_zone": "反抽卖",
            }]
        },
    }
    quotes = {"600082": {"price": 21.0, "preclose": 20.0, "chg_pct": 0.05}}
    news1 = [{"id": "n1", "code": "600082", "kind": "announcement", "sentiment": "bullish", "title": "测试重大合同公告1", "time_short": "10:00", "source": "公告"}]
    news2 = [{"id": "n2", "code": "600082", "kind": "announcement", "sentiment": "bullish", "title": "测试重大合同公告2", "time_short": "10:20", "source": "公告"}]

    # 10:00：三类全到期
    r1 = monitor.evaluate_intraday_alerts(rep, quotes, news1, {}, mon_cfg, now_dt=datetime(2026, 12, 29, 10, 0, tzinfo=tz))
    cats1 = {a["category"] for a in r1["alerts"]}
    assert cats1 == {"action", "anomaly", "news"}
    assert len(r1["news"]) == 1 and r1["pending_news_count"] == 0

    # 10:20：仅 action 到期（20>=15）；news2 必须缓冲且不标记已读
    r2 = monitor.evaluate_intraday_alerts(rep, quotes, news1 + news2, r1["next_state"], mon_cfg, now_dt=datetime(2026, 12, 29, 10, 20, tzinfo=tz))
    cats2 = {a["category"] for a in r2["alerts"]}
    assert cats2 == {"action"}
    assert r2["news"] == [] and r2["new_news_count"] == 0 and r2["pending_news_count"] == 1
    assert "n2" not in r2["next_state"]["seen_news_ids"]

    # 11:05：anomaly 到期（65>=60），news 仍未到期（65<120）
    r3 = monitor.evaluate_intraday_alerts(rep, quotes, news1 + news2, r2["next_state"], mon_cfg, now_dt=datetime(2026, 12, 29, 11, 5, tzinfo=tz))
    cats3 = {a["category"] for a in r3["alerts"]}
    assert "anomaly" in cats3 and "news" not in cats3
    assert r3["news"] == [] and r3["pending_news_count"] == 1

    # 12:05：news 到期（125>=120），缓冲的 news2 完整送达并标已读
    r4 = monitor.evaluate_intraday_alerts(rep, quotes, news1 + news2, r3["next_state"], mon_cfg, now_dt=datetime(2026, 12, 29, 12, 5, tzinfo=tz))
    cats4 = {a["category"] for a in r4["alerts"]}
    assert "news" in cats4
    assert [n["id"] for n in r4["news"]] == ["n2"] and r4["new_news_count"] == 1 and r4["pending_news_count"] == 0
    assert "n2" in r4["next_state"]["seen_news_ids"]

    # 3. 设 news=0 关闭新闻自动推送；WeCom 页脚显示“操作 15m · 异动 60m · 新闻 关”且 <= 3900B
    r_zero = monitor.evaluate_intraday_alerts(rep, quotes, news2, {}, mc_zero, now_dt=datetime(2026, 12, 29, 10, 0, tzinfo=tz))
    assert "news" not in {a["category"] for a in r_zero["alerts"]}
    assert r_zero["news"] == [] and r_zero["new_news_count"] == 0
    chunks = notify.format_monitor_wecom_markdown(r_zero, max_bytes=3900)
    joined = "\n".join(chunks)
    assert "操作 15m · 异动 60m · 新闻 关" in joined
    for ch in chunks:
        assert len(ch.encode("utf-8")) <= 3900


def test_monitor_jitter_grace_dynamic_titles_and_safe_state_commit(tmp_path, monkeypatch):
    from datetime import datetime
    from zoneinfo import ZoneInfo
    from desk import monitor, notify, personal

    tz = ZoneInfo("Asia/Shanghai")

    # 1. 云端调度秒级抖动容差：10:00:25 推送，action=15m / anomaly=45m / news=60m
    prev_push = {
        "action": "2026-12-29T10:00:25+08:00",
        "anomaly": "2026-12-29T10:00:25+08:00",
        "news": "2026-12-29T10:00:25+08:00",
    }
    t15 = datetime(2026, 12, 29, 10, 15, 15, tzinfo=tz)  # 14m50s
    assert monitor._category_due("action", 15, prev_push, t15, force=False) is True
    assert monitor._category_due("anomaly", 45, prev_push, t15, force=False) is False
    assert monitor._category_due("news", 60, prev_push, t15, force=False) is False

    t45 = datetime(2026, 12, 29, 10, 45, 15, tzinfo=tz)  # 44m50s
    assert monitor._category_due("anomaly", 45, prev_push, t45, force=False) is True
    assert monitor._category_due("news", 60, prev_push, t45, force=False) is False

    t60 = datetime(2026, 12, 29, 11, 0, 10, tzinfo=tz)  # 59m45s
    assert monitor._category_due("news", 60, prev_push, t60, force=False) is True

    # 2. 动态企微卡片标题与告警分节标题
    base = {
        "timestamp": "2026-12-29T13:15:10+08:00",
        "account": {"equity": 100000.0, "equity_floor": 85000.0, "floor_breached": False, "position_ratio": 0.8, "cash": 20000.0},
        "indices": {},
        "holdings_snapshot": [],
        "push_intervals": {"action": 15, "anomaly": 45, "news": 60},
    }
    c_act = "\n".join(notify.format_monitor_wecom_markdown({
        **base,
        "triggered_categories": ["action"],
        "alerts": [{"code": "600001", "rule": "stop_breach", "category": "action", "level": "watch", "name": "测试甲", "price": 10.0, "chg_pct": -0.02, "headline": "待尾盘确认", "guidance": "观察"}],
        "news": [],
    }))
    assert "🎯 A股盘中操作提醒（13:15）" in c_act
    assert "### 🚨" in c_act
    assert "新闻监控" not in c_act and "### 📰" not in c_act

    c_ano = "\n".join(notify.format_monitor_wecom_markdown({
        **base,
        "triggered_categories": ["anomaly"],
        "alerts": [{"code": "600001", "rule": "intraday_surge", "category": "anomaly", "level": "watch", "name": "测试甲", "price": 11.0, "chg_pct": 0.05, "headline": "走强", "guidance": "观察"}],
        "news": [],
    }))
    assert "⚡ A股盘中行情异动（13:15）" in c_ano and "### ⚡" in c_ano

    c_news = "\n".join(notify.format_monitor_wecom_markdown({
        **base,
        "triggered_categories": ["news"],
        "alerts": [],
        "news": [{"code": "600001", "stock_label": "测试甲(600001)", "kind": "news", "sentiment": "neutral", "title": "测试资讯", "time_short": "13:10", "url": ""}],
    }))
    assert "📰 A股个股公告与新闻汇总（13:15）" in c_news and "### 📰 个股最新公告与新闻（1 条）" in c_news

    c_mix = "\n".join(notify.format_monitor_wecom_markdown({
        **base,
        "triggered_categories": ["action", "news"],
        "alerts": [{"code": "600001", "rule": "stop_breach", "category": "action", "level": "watch", "name": "测试甲", "price": 10.0, "chg_pct": -0.02, "headline": "待尾盘确认", "guidance": "观察"}],
        "news": [{"code": "600001", "stock_label": "测试甲(600001)", "kind": "news", "sentiment": "neutral", "title": "测试资讯", "time_short": "13:10", "url": ""}],
    }))
    assert "📡 A股盘中监控（操作+新闻 · 13:15）" in c_mix and "### 🚨" in c_mix and "### 📰" in c_mix

    # 3. 企微推送异常时不得写入 monitor_state.json（避免丢未读新闻和推进冷却）
    state_dir = tmp_path / "state"
    data_dir = tmp_path / "data"
    rep_dir = tmp_path / "reports"
    state_dir.mkdir()
    (data_dir / "daily").mkdir(parents=True)
    rep_dir.mkdir()
    (state_dir / "my_desk.json").write_text(
        json.dumps({
            "cash": 50000.0,
            "holdings": [{"code": "600001", "name": "测试甲", "sector": "板块A", "qty": 1000, "cost": 10.0}],
            "watchlist": [],
            "notify": {"wecom_webhook": "https://qyapi.weixin.qq.com/cgi-bin/webhook/send?key=TEST_ONLY"},
            "monitor": {"enabled": True, "action_interval_minutes": 15, "anomaly_interval_minutes": 45, "news_interval_minutes": 60},
        }),
        encoding="utf-8",
    )
    fake_rep = {
        "mode": "live_quotes",
        "indices": {},
        "account": {"equity": 60000.0, "equity_floor": 51000.0, "floor_breached": False, "position_ratio": 0.2, "cash": 50000.0},
        "holdings": [{
            "code": "600001", "name": "测试甲", "board": "main", "board_label": "主板", "sector": "板块A",
            "qty": 1000, "cost": 10.0, "last": 10.5, "preclose": 10.0, "day_chg_pct": 0.05, "mv": 10500.0,
            "regime": "trend", "rsi14": 55.0, "atr20": 0.5, "ma10": 10.0, "ma20": 10.0, "high20": 10.2,
            "low20": 9.5, "low20_prior": 9.5, "hard_stop": 9.5, "hard_stop_source": "20日低", "stop_2atr": 9.5,
        }],
        "watchlist": [],
        "next_day_plan": {"actions": []},
    }
    monkeypatch.setattr(personal, "analyze_personal", lambda cfg, **kw: fake_rep)
    def _boom_push(*a, **kw):
        raise ValueError("simulated wecom failure")
    monkeypatch.setattr(notify, "push_monitor_report", _boom_push)
    try:
        monitor.run_monitor_cycle(
            state_dir=state_dir, data_dir=data_dir, reports_dir=rep_dir,
            force=True, push=True, live=False, now_dt=datetime(2026, 12, 29, 13, 15, tzinfo=tz),
        )
        raise AssertionError("expected ValueError")
    except ValueError as e:
        assert "simulated wecom failure" in str(e)
    assert not (state_dir / "monitor_state.json").exists()

    # 4. 看板 HTML 包含 wb-mon-last-push 占位元素
    html_out = personal.render_html({
        "title": "测试", "generated_at": "2026-12-29T13:15:00+08:00", "as_of_date": "2026-12-28",
        "next_trade_date": "2026-12-30", "mode": "live_quotes", "indices": {}, "bench_weak": {},
        "account": {"total_cost": 0.0, "market_value": 0.0, "cash": 50000.0, "equity": 50000.0,
                    "position_ratio": 0.0, "unrealized_pnl": 0.0, "unrealized_pnl_pct": 0.0,
                    "baseline_equity": 50000.0, "max_further_drawdown": 0.15, "equity_floor": 42500.0,
                    "remaining_dd_budget": 7500.0, "floor_breached": False, "near_floor": False,
                    "holdings_count": 0, "watchlist_count": 0, "total_2atr_stop_risk": 0.0,
                    "total_2atr_stop_risk_pct": 0.0},
        "limits": {}, "sectors": [], "holdings": [], "watchlist": [], "redundant_pairs": [],
        "next_day_plan": {"for_date": "2026-12-29", "headline": "x", "summary": "x", "actions": [],
                          "after_priority_1_2": {"holdings_count": 0, "cash": 50000.0, "cash_freed": 0.0, "position_ratio": 0.0, "total_2atr_stop_risk_pct": 0.0},
                          "contingencies": []},
    })
    assert 'id="wb-mon-last-push"' in html_out





