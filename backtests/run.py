"""backtests/run.py — 跑一个策略。

  uv run python backtests/run.py reversal_5d --phase tune          # 只用前 70%，按 GRID 调参，写回 params.json
  uv run python backtests/run.py reversal_5d --phase final         # 全样本，报告样本内/样本外；每个点子只该跑一次
  uv run python backtests/run.py --all --phase final               # 夜间任务用

结果只由本脚本写入 backtests/results/<strategy>/。
"""
from __future__ import annotations

import argparse
import importlib.util
import itertools
import json
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backtests import engine  # noqa: E402

import os
RESULTS = Path(os.environ.get("DESK_RESULTS", ROOT / "backtests" / "results"))
CONFIG = ROOT / "backtests" / "config.json"
BAR_T, BAR_TRADES = 3.0, 100


def load_config(panel_dates) -> dict:
    if CONFIG.exists():
        return json.loads(CONFIG.read_text())
    d = list(panel_dates)
    cfg = {"start": d[0], "split": d[int(len(d) * 0.7)],
           "note": "split fixed at creation: tune on dates < split; dates >= split are the untouched 30%"}
    CONFIG.write_text(json.dumps(cfg, indent=1))
    return cfg


def load_strategy(name: str):
    path = ROOT / "strategies" / name / "strategy.py"
    spec = importlib.util.spec_from_file_location(f"strategies.{name}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    pfile = path.parent / "params.json"
    params = json.loads(pfile.read_text()) if pfile.exists() else {}
    return mod, params, pfile


def lookahead_check(mod, params, panel, split) -> dict:
    """在截断面板上算的信号必须与全样本信号在重叠日期上完全一致，否则策略偷看了未来。"""
    full = mod.signals(panel, params)
    cut = engine.truncate(panel, split)
    part = mod.signals(cut, params)
    a = full.loc[part.index].reindex(columns=part.columns).fillna(0.0)
    b = part.fillna(0.0)
    diff = float((a - b).abs().to_numpy().max()) if len(b) else 0.0
    return {"max_abs_diff": diff, "ok": diff < 1e-9}


def verdict(full: dict, ins: dict, oos: dict, look: dict, survivorship: str, bench_code: str = "000300") -> tuple[str, list]:
    why = []
    bench_label = "CSI300" if bench_code == "000300" else bench_code
    if not look["ok"]:
        why.append("lookahead suspected (signals change when future data is removed)")
    if (full.get("tstat_daily_excess") or 0) <= BAR_T:
        why.append(f"t-stat of daily excess {full.get('tstat_daily_excess')} <= {BAR_T}")
    if (full.get("trades") or 0) < BAR_TRADES:
        why.append(f"trades {full.get('trades')} < {BAR_TRADES}")
    if (oos.get("excess_ann") or 0) <= 0:
        why.append(f"out-of-sample excess vs {bench_label} {oos.get('excess_ann')} <= 0")
    if ins.get("sharpe") and oos.get("sharpe") is not None and oos["sharpe"] < 0.5 * ins["sharpe"]:
        why.append(f"OOS sharpe {oos['sharpe']} < half of IS sharpe {ins['sharpe']}")
    if "biased" in survivorship:
        why.append("universe has survivorship bias (rerun with --universe all)")
    return ("PASS-TO-VERIFIER" if not why else "NOT AN EDGE"), why


def run_one(name: str, phase: str, panel: dict, manifest: dict, boards=None) -> dict:
    mod, params, pfile = load_strategy(name)
    cfg = load_config(panel["close"].index)
    split = cfg["split"]
    bench_code = panel.get("bench_code", "000300")
    out_dir = RESULTS / name
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    if phase == "tune":
        before = [d for d in panel["close"].index if d < split]
        cut = engine.truncate(panel, before[-1])
        grid = getattr(mod, "GRID", None) or {}
        keys = list(grid)
        combos = [dict(zip(keys, v)) for v in itertools.product(*[grid[k] for k in keys])] or [{}]
        rows = []
        for combo in combos:
            p = {**params.get("fixed", {}), **combo}
            res = engine.run(cut, mod.signals(cut, p))
            s = engine.stats(res)
            rows.append({"params": combo, **{k: s.get(k) for k in ("sharpe", "excess_ann", "tstat_daily_excess", "trades", "max_drawdown")}})
            print(f"  tune {combo} -> sharpe={s.get('sharpe')} excess={s.get('excess_ann')} trades={s.get('trades')}")
        best = max(rows, key=lambda r: (r["sharpe"] or -9))
        params["tuned"] = best["params"]
        params["n_tried"] = params.get("n_tried", 0) + len(combos)
        params["tuned_on"] = f"< {split}"
        pfile.write_text(json.dumps(params, ensure_ascii=False, indent=1))
        rep = {"strategy": name, "phase": "tune", "split": split, "boards": boards or "all", "bench_code": bench_code,
               "n_tried_this_run": len(combos), "n_tried_total": params["n_tried"], "best": best, "grid": rows}
        (out_dir / "tune.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1))
        print(f"{name}: tried {len(combos)} combos on data < {split}; best {best['params']} -> params.json")
        return rep

    p = {**params.get("fixed", {}), **params.get("tuned", {})}
    look = lookahead_check(mod, p, panel, split)
    res = engine.run(panel, mod.signals(panel, p))
    full = engine.stats(res)
    ins = engine.stats(res, end=[d for d in panel["close"].index if d < split][-1])
    oos = engine.stats(res, start=split)
    log_f = out_dir / "final_log.json"
    log = json.loads(log_f.read_text()) if log_f.exists() else []
    monitor = phase == "monitor"   # 夜间监控：参数冻结，不选参，不计入 final 次数
    v, why = verdict(full, ins, oos, look, manifest.get("survivorship_note", ""), bench_code=bench_code)
    rep = {
        "strategy": name, "phase": "final", "run_at": pd.Timestamp.now(tz="Asia/Shanghai").isoformat(),
        "command": f"uv run python backtests/run.py {name} --phase final",
        "rule": (ROOT / "strategies" / name / "README.md").read_text().splitlines()[0] if (ROOT / "strategies" / name / "README.md").exists() else "",
        "params": p, "n_tried_total": params.get("n_tried", 0), "final_runs_before": len(log),
        "split": split, "universe": manifest.get("universe"), "boards": boards or "all", "bench_code": bench_code,
        "survivorship": manifest.get("survivorship_note"),
        "lookahead_check": look, "full": full, "in_sample": ins, "out_of_sample": oos,
        "verdict": v, "reasons": why, "seconds": round(time.time() - t0, 1),
        "equity_curve": {"dates": list(res.equity.index[::5]), "equity": [round(x, 2) for x in res.equity.values[::5]],
                         "bench": [round(x, 2) for x in res.bench.values[::5]]},
        "last_weights": {k: round(float(v_), 4) for k, v_ in mod.signals(panel, p).iloc[-1].items() if v_ > 0},
    }
    if phase == "verify":
        latest_f = out_dir / "latest.json"
        if not latest_f.exists():
            raise SystemExit(f"VERIFY FAILED ({name}): {latest_f} not found; run --phase final first")
        latest = json.loads(latest_f.read_text())
        metrics = ("ann_return", "excess_ann", "sharpe", "max_drawdown", "tstat_daily_excess", "trades")
        checks = {"full": full, "in_sample": ins, "out_of_sample": oos}
        max_rel_diff = 0.0
        bad = []
        print(f"\n== VERIFY {name} ==  (read-only vs backtests/results/{name}/latest.json)")
        print(f"{'split/metric':<26}{'latest':>12}{'re-run':>12}{'diff':>12}")
        for sec, cur_d in checks.items():
            prev_d = latest.get(sec) or {}
            for m in metrics:
                pv, cv = prev_d.get(m), cur_d.get(m)
                if pv is None or cv is None:
                    if pv != cv:
                        bad.append(f"{sec}.{m}: {pv} != {cv}")
                    continue
                diff = abs(cv - pv)
                if m == "trades":
                    rel = 0.0 if int(cv) == int(pv) else 1.0
                    print(f"{sec + '.' + m:<26}{int(pv):>12d}{int(cv):>12d}{int(cv) - int(pv):>+12d}")
                    if int(cv) != int(pv):
                        bad.append(f"{sec}.{m}: {pv} != {cv}")
                else:
                    denom = max(abs(pv), 1e-6)
                    rel = diff / denom if abs(pv) > 1e-9 or diff > 1e-9 else 0.0
                    print(f"{sec + '.' + m:<26}{pv:>12.4f}{cv:>12.4f}{cv - pv:>+12.4f}")
                    if rel > 0.01 and diff > 1e-4:
                        bad.append(f"{sec}.{m}: {pv} vs {cv} (rel {rel:.2%})")
                max_rel_diff = max(max_rel_diff, rel)
        print(f"lookahead_ok={look['ok']} | verdict={v} | max_rel_diff={max_rel_diff:.4%}")
        if bad:
            raise SystemExit("VERIFY FAILED: " + "; ".join(bad))
        return {"strategy": name, "phase": "verify", "verdict": v, "reasons": why,
                "lookahead_check": look, "full": full, "in_sample": ins, "out_of_sample": oos,
                "max_rel_diff": max_rel_diff, "verified": True}

    if monitor:
        rep["phase"] = "monitor"
        (out_dir / "monitor.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1))
        print(f"{name}: monitor verdict {v}")
        return rep
    log.append({"run_at": rep["run_at"], "oos_excess": oos.get("excess_ann"), "verdict": v})
    log_f.write_text(json.dumps(log, indent=1))
    (out_dir / "latest.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1))
    if len(res.trades):
        res.trades.to_csv(out_dir / "trades.csv", index=False)
    print(f"\n== {name} ==  ideas/params tried: {rep['n_tried_total']}  final runs before this: {len(log)-1}")
    print(f"{'':10}{'ann':>8}{'bench':>8}{'excess':>8}{'sharpe':>8}{'maxDD':>8}{'t(ex)':>8}{'trades':>8}")
    for lbl, s in (("in-sample", ins), ("OOS 30%", oos), ("full", full)):
        print(f"{lbl:10}{s.get('ann_return',0):8.2%}{s.get('bench_ann_return',0):8.2%}{s.get('excess_ann',0):8.2%}"
              f"{s.get('sharpe',0):8.2f}{s.get('max_drawdown',0):8.2%}{s.get('tstat_daily_excess',0):8.2f}{s.get('trades',0):8d}")
    print(f"lookahead check: {'ok' if look['ok'] else 'FAILED'} | verdict: {v}" + (f" — {'; '.join(why)}" if why else ""))
    print(f"file: backtests/results/{name}/latest.json")
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("strategy", nargs="?")
    ap.add_argument("--phase", choices=["tune", "final", "monitor", "verify"], default="final")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--boards", default="", help="逗号分隔板块过滤，如 chinext,star 或 main,chinext,star")
    ap.add_argument("--bench", default="000300", choices=["000300", "000905", "399006", "000688"])
    a = ap.parse_args()
    boards = [b.strip() for b in a.boards.split(",") if b.strip()] or None
    manifest_f = engine.DATA / "manifest.json"
    manifest = json.loads(manifest_f.read_text()) if manifest_f.exists() else {}
    panel = engine.load_panel(start="2015-01-01", boards=boards, bench_code=a.bench)
    names = sorted(p.parent.name for p in (ROOT / "strategies").glob("*/strategy.py")) if a.all else [a.strategy]
    reps = [run_one(n, a.phase, panel, manifest, boards=boards) for n in names]
    if a.all and a.phase in ("final", "monitor"):
        summary = [{"strategy": r["strategy"], "boards": r.get("boards"), "bench_code": r.get("bench_code"),
                    "trades": r["full"].get("trades"), "t": r["full"].get("tstat_daily_excess"),
                    "oos_excess": r["out_of_sample"].get("excess_ann"), "verdict": r["verdict"], "reasons": r["reasons"]}
                   for r in reps]
        (RESULTS / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
