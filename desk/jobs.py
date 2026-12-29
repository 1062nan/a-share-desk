"""desk/jobs.py — 三个定时任务（北京时间）。

  uv run python -m desk.jobs night       # 交易日 18:30：更新数据 → 撮合昨晚提议 → 估值 → 熔断检查 → 研究监控 → 生成明日提议
  uv run python -m desk.jobs premarket   # 交易日 08:45：晨报
  uv run python -m desk.jobs watch       # 盘中每 30 分钟：心跳、行情源健康、盘中估值
  加 --force 可在非交易日运行（调试用）。
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backtests import ashare, engine  # noqa: E402
from desk import paper  # noqa: E402
from risk import engine as risk  # noqa: E402

TZ = ZoneInfo("Asia/Shanghai")
DATA = engine.DATA
STATE = Path(os.environ.get("DESK_STATE", ROOT / "paper" / "state"))
REPORTS = Path(os.environ.get("DESK_REPORTS", ROOT / "reports"))
RESULTS = Path(os.environ.get("DESK_RESULTS", ROOT / "backtests" / "results"))
CFG = json.loads((ROOT / "desk" / "config.json").read_text())
BOARD_INDICES = [
    ("csi300", "000300", "sh000300", "沪深300"),
    ("chinext", "399006", "sz399006", "创业板指"),
    ("star50", "000688", "sh000688", "科创50"),
]


def now():
    return datetime.now(TZ)


def calendar() -> list[str]:
    f = DATA / "calendar.csv"
    return pd.read_csv(f, dtype=str)["trade_date"].tolist() if f.exists() else []


def next_trade_date(cal, d):
    later = [x for x in cal if x > d]
    return later[0] if later else None


def names() -> dict:
    f = DATA / "universe.csv"
    if not f.exists():
        return {}
    u = pd.read_csv(f, dtype={"code": str})
    return dict(zip(u["code"].str.zfill(6), u["name"].fillna("")))


def log(msg):
    print(f"[{now():%Y-%m-%d %H:%M:%S}] {msg}", flush=True)


def _board_counts_from_manifest(manifest: dict) -> dict[str, int]:
    if isinstance(manifest.get("board_counts"), dict):
        return manifest["board_counts"]
    per = manifest.get("per_stock")
    if isinstance(per, dict) and per:
        counts = {"main": 0, "chinext": 0, "star": 0}
        for c in per:
            b = ashare.board(str(c).zfill(6))
            counts[b] = counts.get(b, 0) + 1
        return counts
    return {}


def _latest_bench_indices(as_of: str | None = None) -> dict:
    out = {}
    for key, code, _sym, label in BOARD_INDICES:
        f = DATA / f"bench_{code}.csv"
        if not f.exists():
            continue
        df = pd.read_csv(f, usecols=["date", "close"], dtype={"date": str})
        if as_of:
            df = df[df["date"] <= as_of]
        if df.empty:
            continue
        last = float(df["close"].iloc[-1])
        pre = float(df["close"].iloc[-2]) if len(df) >= 2 else last
        chg_pct = round(last / pre - 1, 4) if pre > 0 else 0.0
        out[key] = {"code": code, "name": label, "price": round(last, 2), "preclose": round(pre, 2), "chg_pct": chg_pct}
    return out


def load_strategy_results() -> list:
    out = []
    for d in sorted(RESULTS.glob("*/")):
        f = d / "monitor.json"
        if not f.exists():
            f = d / "latest.json"
        if f.exists():
            r = json.loads(f.read_text())
            out.append({k: r.get(k) for k in ("strategy", "rule", "verdict", "reasons", "n_tried_total", "in_sample",
                                               "out_of_sample", "full", "split", "equity_curve", "params", "run_at")}
                       | {"lookahead_ok": (r.get("lookahead_check") or {}).get("ok")})
    return out


def build_desk(acct, date, pending, fills, extra=None) -> dict:
    nm = names()
    positions = []
    exposure = 0.0
    for code, p in acct["positions"].items():
        val = p["qty"] * p["last"]
        exposure += val
        positions.append({"code": code, "name": p.get("name") or nm.get(code, ""),
                          "board": ashare.board(code), "board_label": ashare.board_label(code),
                          "qty": round(p["qty"], 2),
                          "buy_date": p["buy_date"], "avg_cost": round(p["avg_cost"], 3), "last": p["last"],
                          "value": round(val, 2), "pnl": round(val - p["qty"] * p["avg_cost"], 2),
                          "pnl_pct": round(p["last"] / p["avg_cost"] - 1, 4), "stop": round(p["stop"], 2),
                          "target": round(p["target"], 2), "strategy": p.get("strategy")})
    raw_props = (pending or {}).get("proposals", [])
    proposals = [
        {**pr,
         "board": pr.get("board") or ashare.board(str(pr.get("code", ""))),
         "board_label": pr.get("board_label") or ashare.board_label(str(pr.get("code", "")))}
        for pr in raw_props
    ]
    eq = acct["equity"]
    hist = acct.get("equity_history", [])
    prev = hist[-2]["equity"] if len(hist) >= 2 else acct["init_cash"]
    manifest = json.loads((DATA / "manifest.json").read_text()) if (DATA / "manifest.json").exists() else {}
    watch = paper.load_json("watch.json", {})
    dh = {k: (len(v) if k == "errors" else v) for k, v in manifest.items() if k != "per_stock"}
    if not dh.get("board_counts"):
        bc = _board_counts_from_manifest(manifest)
        if bc:
            dh["board_counts"] = bc
    desk = {
        "generated_at": now().isoformat(timespec="seconds"), "trade_date": date,
        "next_trade_date": pending.get("for_date") if pending else None, "mode": "paper",
        "plumbing_test": CFG.get("plumbing_test", False), "paper_strategy": CFG.get("paper_strategy"),
        "halt": {"halted": bool(paper.halted()), "reasons": paper.halted()},
        "account": {"init_cash": acct["init_cash"], "equity": round(eq, 2), "cash": round(acct["cash"], 2),
                    "exposure": round(exposure, 2), "pnl_today": round(eq - prev, 2),
                    "pnl_today_pct": round(eq / prev - 1, 4) if prev else None, "peak_equity": round(acct["peak_equity"], 2),
                    "drawdown": round(eq / acct["peak_equity"] - 1, 4), "positions_count": len(positions)},
        "positions": positions,
        "proposals": proposals,
        "fills": (fills or [])[-50:],
        "equity_history": hist[-500:],
        "strategies": load_strategy_results(),
        "data_health": dh,
        "watch": watch,
        "indices": watch.get("indices") or _latest_bench_indices(date),
        "risk_limits": {k: getattr(risk, k) for k in ("RISK_PER_TRADE", "MAX_EXPOSURE", "MAX_SINGLE_NAME", "MAX_DAILY_LOSS",
                                                      "MAX_POSITIONS", "MIN_REWARD", "MAX_DRAWDOWN_HALT",
                                                      "ALLOW_CHINEXT", "ALLOW_STAR", "ALLOW_BSE", "ALLOW_ST")},
        "ladder": {"current_rung": CFG.get("ladder_rung", 1),
                   "rungs": ["回测通过核查", "封存30%通过", "纸面30天", "实盘10%仓位", "全仓"]},
    }
    if extra:
        desk.update(extra)
    return desk


def publish(desk: dict):
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "desk.json").write_text(json.dumps(desk, ensure_ascii=False, indent=1, default=str))
    try:
        from desk import dashboard
        dashboard.write(desk, REPORTS / "dashboard.html")
    except Exception as e:  # noqa: BLE001
        log(f"dashboard render failed: {e!r}")


def make_proposals(acct, date, nxt, pnl_today) -> list:
    strat = CFG.get("paper_strategy")
    if not strat:
        return []
    from backtests.run import load_strategy
    mod, params, _ = load_strategy(strat)
    p = {**params.get("fixed", {}), **params.get("tuned", {})}
    start = (pd.Timestamp(date) - pd.Timedelta(days=550)).strftime("%Y-%m-%d")
    panel = engine.load_panel(start=start, end=date)
    if panel["close"].index[-1] != date:
        log(f"data last date {panel['close'].index[-1]} != {date}; no proposals")
        return []
    w = mod.signals(panel, p).iloc[-1]
    targets = set(w[w > 0].index)
    nm = names()
    hi, lo, cl = panel["high"], panel["low"], panel["close"]
    tr = pd.concat([hi - lo, (hi - cl.shift()).abs(), (lo - cl.shift()).abs()]).groupby(level=0).max()
    atr = tr.reindex(cl.index).rolling(20, min_periods=10).mean().iloc[-1]
    last = panel["close_ff"].iloc[-1]
    halted = bool(paper.halted())
    a = risk.Account(equity=acct["equity"], cash=acct["cash"],
                     exposure=sum(x["qty"] * x["last"] for x in acct["positions"].values()),
                     pnl_today=pnl_today, peak_equity=acct["peak_equity"],
                     positions={c: {"qty": x["qty"], "buy_date": x["buy_date"]} for c, x in acct["positions"].items()},
                     halted=halted)
    out = []
    # 平仓：策略不再持有 / 触发止损 / 达到目标
    for code, pos in acct["positions"].items():
        px = float(last.get(code, pos["last"]))
        why = None
        if code not in targets:
            why = "strategy exit"
        if px <= pos["stop"]:
            why = "stop hit"
        if px >= pos["target"]:
            why = "target hit"
        if why:
            prop = risk.Proposal(code, "sell", px, pos["stop"], pos["target"], pos.get("name") or nm.get(code, ""))
            qty, reason = risk.check(prop, a, nxt)
            out.append({"code": code, "name": prop.name, "board": ashare.board(code), "board_label": ashare.board_label(code),
                        "side": "sell", "entry": px, "stop": None, "target": None,
                        "qty": qty, "decision": "APPROVED" if qty else "REJECTED", "reason": reason, "why": why,
                        "strategy": pos.get("strategy")})
    # 保守保护：刻意不从 a.positions 扣除昨日已提交的卖出提议；A 股可能跌停卖不出，未实际成交前不提前释放仓位名额与现金。
    # 开仓：按策略权重从大到小（同权按代码字典序）逐个过风控（每批准一个就更新账户占用）
    for code in sorted(targets - set(acct["positions"]), key=lambda c: (-w[c], c)):
        px = float(last[code])
        k = float(atr.get(code, float("nan")))
        if not (k > 0):
            continue
        entry = round(px, 2)
        stop = max(0.01, round(px - 2 * k, 2))
        target = round(entry + 1.6 * (entry - stop), 2)
        prop = risk.Proposal(code, "buy", entry, stop, target, nm.get(code, ""))
        qty, reason = risk.check(prop, a, nxt, prev_close=px)
        out.append({"code": code, "name": prop.name, "board": ashare.board(code), "board_label": ashare.board_label(code),
                    "side": "buy", "entry": prop.entry, "stop": prop.stop,
                    "target": prop.target, "qty": qty, "decision": "APPROVED" if qty else "REJECTED", "reason": reason,
                    "strategy": strat, "weight": round(float(w[code]), 4)})
        if qty:
            a.cash -= qty * px * 1.002
            a.exposure += qty * px
            a.positions[code] = {"qty": qty, "buy_date": nxt}
    return out


def _bench_close_on_or_before(date: str) -> float | None:
    f = DATA / "bench_000300.csv"
    if not f.exists():
        return None
    df = pd.read_csv(f, usecols=["date", "close"], dtype={"date": str})
    df = df[df["date"] <= date]
    return float(df["close"].iloc[-1]) if len(df) else None


def night(force=False, skip_fetch=False):
    today = now().strftime("%Y-%m-%d")
    cal = calendar()
    if cal and today not in cal and not force:
        log(f"{today} is not a trading day; skip")
        return
    if not skip_fetch:
        log("updating data …")
        uni = CFG.get("universe", "core")
        subprocess.run([sys.executable, str(ROOT / "data" / "fetch.py"), "--universe", uni, "--start", "2015-01-01"], check=False)
    else:
        log("skipping data fetch (--skip-fetch)")
    cal = calendar()
    panel_last = engine.load_panel(start=(pd.Timestamp(today) - pd.Timedelta(days=30)).strftime("%Y-%m-%d"))["close"].index[-1]
    date = panel_last
    nxt = next_trade_date(cal, date)
    acct = paper.load_account(CFG.get("init_cash", 1_000_000))
    if acct.get("last_mark_date") == date and not force:
        log(f"already processed {date}")
        return
    pending = paper.load_json("pending.json", {})
    fills = []
    if pending.get("for_date") == date and not pending.get("executed"):
        fills = paper.execute_pending(acct, pending.get("proposals", []), date, DATA)
        pending["executed"] = True
        allf = paper.load_json("fills.json", [])
        paper.save_json("fills.json", allf + fills)
        log(f"executed {len([f for f in fills if f['qty']])} fills, {len([f for f in fills if not f['qty']])} unfilled")
    exposure = paper.mark(acct, date, DATA)
    prev_eq = acct["equity"]
    acct["equity"] = acct["cash"] + exposure
    acct["peak_equity"] = max(acct["peak_equity"], acct["equity"])
    bench = _bench_close_on_or_before(date)
    hist = [h for h in acct.get("equity_history", []) if h["date"] != date]
    hist.append({"date": date, "equity": round(acct["equity"], 2), "bench": bench})
    acct["equity_history"] = hist
    acct["last_mark_date"] = date
    pnl_today = acct["equity"] - (hist[-2]["equity"] if len(hist) >= 2 else prev_eq)

    # ---- 熔断（全部是代码，不是提示词）----
    research_flags = []
    log("research monitor (frozen params, does not count as a final run) …")
    subprocess.run([sys.executable, str(ROOT / "backtests" / "run.py"), "--all", "--phase", "monitor"], check=False)
    strat = CFG.get("paper_strategy")
    mon = RESULTS / str(strat) / "monitor.json"
    if strat and mon.exists():
        worst = abs(json.loads(mon.read_text())["full"]["max_drawdown"])
        dd = 1 - acct["equity"] / acct["peak_equity"]
        if worst > 0 and dd > 1.5 * worst:
            paper.halt(f"{date} DRIFT: paper drawdown {dd:.2%} > 1.5x worst backtest drawdown {worst:.2%}")
    hb = paper.load_json("heartbeat.json", None)
    watch_deployed = CFG.get("watch_deployed", False) or os.environ.get("DESK_WATCH_DEPLOYED") == "1"
    if hb and watch_deployed and hb.get("date") != date:
        paper.halt(f"{date} HEARTBEAT: desk-watch silent today (last {hb.get('ts')})")

    proposals = make_proposals(acct, date, nxt, pnl_today) if nxt else []
    new_pending = {"for_date": nxt, "created": date, "executed": False, "proposals": proposals}
    paper.save_json("pending.json", new_pending)
    paper.save_json("account.json", acct)
    desk = build_desk(acct, date, new_pending, paper.load_json("fills.json", []), {"research_flags": research_flags})
    publish(desk)
    (REPORTS / "tonight.json").write_text(json.dumps({"date": date, "next": nxt, "proposals": proposals, "fills": fills,
                                                      "equity": acct["equity"], "halt": paper.halted()},
                                                     ensure_ascii=False, indent=1, default=str))
    log(f"{date}: equity {acct['equity']:,.2f} | {len(proposals)} proposals for {nxt} | halt={paper.halted()}")


def premarket(force=False):
    today = now().strftime("%Y-%m-%d")
    cal = calendar()
    if cal and today not in cal and not force:
        log("not a trading day; skip")
        return
    f = REPORTS / "desk.json"
    if not f.exists():
        log("no desk.json yet; run night first")
        return
    desk = json.loads(f.read_text())
    from desk import llm
    text = llm.brief(desk)
    acc = desk.get("account", {})
    tpl = [f"# 晨报 {today}", "",
           f"- 纸面权益 ¥{acc.get('equity', 0):,.2f}，现金 ¥{acc.get('cash', 0):,.2f}，持仓 {acc.get('positions_count')} 只，回撤 {acc.get('drawdown', 0):.2%}",
           f"- 熔断：{'是 — ' + '; '.join(desk['halt']['reasons']) if desk.get('halt', {}).get('halted') else '否'}",
           f"- 今日开盘待执行提议（{desk.get('next_trade_date')}）："]
    for p in desk.get("proposals", []):
        tpl.append(f"  - {p['decision']:<8} {p['side']:<4} {p['code']} {p.get('name','')} {p['qty']} 股 @≈{p['entry']}  {p['reason']}")
    tpl.append("- 研究结论：")
    for s in desk.get("strategies", []):
        tpl.append(f"  - {s['strategy']}: {s['verdict']} {('— ' + '; '.join(s.get('reasons') or [])) if s.get('reasons') else ''}")
    body = (text + "\n\n---\n\n" if text else "") + "\n".join(tpl)
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / f"brief_{today}.md").write_text(body)
    desk["brief"] = body
    desk["generated_at"] = now().isoformat(timespec="seconds")
    publish(desk)
    log(body)


def tencent_quotes(codes: list[str]) -> dict:
    if not codes:
        return {}
    import requests
    from backtests.ashare import exchange_prefix
    syms = ",".join(exchange_prefix(c) + c for c in codes)
    r = requests.get(f"https://qt.gtimg.cn/q={syms}", timeout=10)
    r.encoding = "gbk"
    out = {}
    for line in r.text.strip().split(";"):
        if "~" not in line or '"' not in line:
            continue
        f = line.split('"')[1].split("~")
        if len(f) < 6:
            continue
        out[f[2]] = {"name": f[1], "price": float(f[3]), "preclose": float(f[4]), "open": float(f[5])}
    return out


def _parse_tencent_index_response(text: str) -> dict:
    sym_to_meta = {sym: (key, code, label) for key, code, sym, label in BOARD_INDICES}
    out = {}
    for line in text.strip().split(";"):
        if "~" not in line or "=" not in line or '"' not in line:
            continue
        lhs, rhs = line.split("=", 1)
        sym = lhs.strip().removeprefix("v_")
        if sym not in sym_to_meta:
            continue
        key, code, label = sym_to_meta[sym]
        f = rhs.split('"')[1].split("~")
        if len(f) < 5:
            continue
        price = float(f[3])
        preclose = float(f[4])
        chg_pct = round(price / preclose - 1, 4) if preclose > 0 else 0.0
        out[key] = {"code": code, "name": f[1] or label, "price": price, "preclose": preclose, "chg_pct": chg_pct}
    return out


def tencent_index_quotes() -> dict:
    import requests
    syms = ",".join(sym for _key, _code, sym, _label in BOARD_INDICES)
    r = requests.get(f"https://qt.gtimg.cn/q={syms}", timeout=10)
    r.encoding = "gbk"
    return _parse_tencent_index_response(r.text)


def watch(force=False):
    t = now()
    today = t.strftime("%Y-%m-%d")
    cal = calendar()
    hm = t.hour * 100 + t.minute
    in_session = (925 <= hm <= 1135) or (1255 <= hm <= 1505)
    if not force and ((cal and today not in cal) or not in_session):
        log("outside trading session; skip")
        return
    acct = paper.load_account(CFG.get("init_cash", 1_000_000))
    codes = list(acct["positions"])
    w = {"ts": t.isoformat(timespec="seconds"), "date": today}
    try:
        idx_q = tencent_index_quotes()
        q = tencent_quotes(codes)
        w["quote_source_ok"] = bool(idx_q)
        mv = sum(acct["positions"][c]["qty"] * q[c]["price"] for c in codes if c in q and q[c]["price"] > 0)
        mv += sum(acct["positions"][c]["qty"] * acct["positions"][c]["last"] for c in codes if c not in q)
        eq = acct["cash"] + mv
        w["intraday_equity"] = round(eq, 2)
        w["intraday_pnl_pct"] = round(eq / acct["equity"] - 1, 4) if acct["equity"] else None
        w["indices"] = idx_q
        w["csi300"] = idx_q.get("csi300", {}).get("price")
        w["chinext"] = idx_q.get("chinext", {}).get("price")
        w["star50"] = idx_q.get("star50", {}).get("price")
        if w["intraday_pnl_pct"] is not None and w["intraday_pnl_pct"] <= -risk.MAX_DAILY_LOSS:
            w["alert"] = f"intraday loss {w['intraday_pnl_pct']:.2%} hit daily limit; night job will block new buys"
    except Exception as e:  # noqa: BLE001
        w["quote_source_ok"] = False
        w["error"] = repr(e)[:200]
    w["last_heartbeat"] = w["ts"]
    paper.save_json("heartbeat.json", {"ts": w["ts"], "date": today})
    paper.save_json("watch.json", w)
    f = REPORTS / "desk.json"
    if f.exists():
        desk = json.loads(f.read_text())
        desk["watch"] = w
        if w.get("indices"):
            desk["indices"] = w["indices"]
        desk["generated_at"] = w["ts"]
        publish(desk)
    log(json.dumps(w, ensure_ascii=False))


def _is_trading_day(t: datetime, data_dir: Path) -> bool:
    today = t.strftime("%Y-%m-%d")
    cal_f = Path(data_dir) / "calendar.csv"
    if cal_f.exists():
        try:
            cal = pd.read_csv(cal_f, usecols=["trade_date"], dtype=str)["trade_date"].dropna().tolist()
            if cal and cal[0] <= today <= cal[-1]:
                return today in set(cal)
        except Exception:  # noqa: BLE001
            pass
    return t.weekday() < 5


def personal_daily(
    force: bool = False,
    refresh_history: bool = False,
    send_notify: bool = True,
    *,
    state_dir: Path | None = None,
    data_dir: Path | None = None,
    reports_dir: Path | None = None,
    live: bool = True,
) -> dict:
    """个人盯盘每日定时任务（盘前刷新 / 收盘拉日线+推送次日操作指导）。"""
    st = Path(state_dir) if state_dir is not None else STATE
    dt = Path(data_dir) if data_dir is not None else DATA
    rp = Path(reports_dir) if reports_dir is not None else REPORTS
    t = now()
    if not force and not _is_trading_day(t, dt):
        log(f"{t:%Y-%m-%d} is not a trading day; skip personal-daily")
        return {"ok": True, "skipped": True, "reason": "not_trading_day"}

    cfg_path = st / "my_desk.json"
    if not cfg_path.exists():
        msg = f"my_desk.json not found: {cfg_path}"
        log(msg)
        return {"ok": False, "error": msg}

    from desk import personal
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    saved = personal.save_and_rebuild_personal(
        cfg,
        state_dir=st,
        data_dir=dt,
        reports_dir=rp,
        refresh_history=refresh_history,
        reset_baseline=False,
        live=live,
        send_notify=send_notify,
        refresh_fundamentals=bool(live),
        force_fundamentals=bool(refresh_history),
    )
    rep = saved["report"]
    acc = rep.get("account") or {}
    actions = (rep.get("next_day_plan") or {}).get("actions") or []
    notify_out = saved.get("notify") or {}
    summary = {
        "ok": True,
        "skipped": False,
        "date": t.strftime("%Y-%m-%d"),
        "equity": acc.get("equity"),
        "holdings_count": acc.get("holdings_count"),
        "actions_count": len(actions),
        "notify": notify_out,
    }
    log(json.dumps(summary, ensure_ascii=False))
    return summary


def personal_monitor(
    force: bool = False,
    push: bool = True,
    *,
    state_dir: Path | None = None,
    data_dir: Path | None = None,
    reports_dir: Path | None = None,
    live: bool = True,
) -> dict:
    """个人盯盘盘中实时行情与新闻监控任务（供 Cloud Run Scheduler 按每 X 分钟触发）。"""
    st = Path(state_dir) if state_dir is not None else STATE
    dt = Path(data_dir) if data_dir is not None else DATA
    rp = Path(reports_dir) if reports_dir is not None else REPORTS
    from desk import monitor
    res = monitor.run_monitor_cycle(
        state_dir=st,
        data_dir=dt,
        reports_dir=rp,
        force=force,
        push=push,
        live=live,
    )
    if res.get("skipped"):
        log(f"personal-monitor skipped: {res.get('reason')}")
    else:
        log(json.dumps({
            "ok": res.get("ok"),
            "alerts": len(res.get("alerts") or []),
            "categories": res.get("triggered_categories") or [],
            "new_news": res.get("new_news_count", 0),
            "pending_news": res.get("pending_news_count", 0),
            "push_intervals": res.get("push_intervals"),
            "notify": res.get("notify"),
        }, ensure_ascii=False))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "task",
        nargs="?",
        default=os.environ.get("DESK_TASK", "night"),
        choices=["night", "premarket", "watch", "personal-daily", "personal-monitor"],
    )
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--skip-fetch", action="store_true")
    ap.add_argument("--refresh-history", action="store_true")
    ap.add_argument("--no-notify", action="store_true")
    a = ap.parse_args()
    force = a.force or os.environ.get("DESK_FORCE") == "1"
    skip_fetch = a.skip_fetch or os.environ.get("DESK_SKIP_FETCH") == "1"
    if a.task == "night":
        night(force=force, skip_fetch=skip_fetch)
    elif a.task == "premarket":
        premarket(force=force)
    elif a.task == "watch":
        watch(force=force)
    elif a.task == "personal-daily":
        refresh_hist = a.refresh_history or os.environ.get("DESK_REFRESH_HISTORY") == "1"
        send_n = (not a.no_notify) and (os.environ.get("DESK_NOTIFY", "1") != "0")
        personal_daily(force=force, refresh_history=refresh_hist, send_notify=send_n)
    else:
        personal_monitor(force=force, push=not a.no_notify)
