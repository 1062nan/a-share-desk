"""data/fetch.py — 拉取 A 股日线（不复权 + 后复权因子）到 data/，并报告缺口。

数据源：新浪（经 akshare）。东方财富/baostock 对云服务器 IP 常有限流/封禁，故默认用新浪。

用法:
  uv run python data/fetch.py --universe hs300 --start 2015-01-01
  uv run python data/fetch.py --universe all   --start 2015-01-01 --workers 4   # 全市场 + 已退市（慢）
  uv run python data/fetch.py --codes 600519,000001
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backtests.ashare import board as ashare_board, exchange_prefix  # noqa: E402

DATA = Path(os.environ.get("DESK_DATA", Path(__file__).resolve().parent))
DAILY = DATA / "daily"
COLS = ["date", "open", "high", "low", "close", "volume", "amount", "turnover", "hfq_factor"]
BENCHMARKS = ("sh000300", "sh000905", "sz399006", "sh000688")
INDEX_UNIVERSES = {"hs300": "000300", "csi500": "000905", "chinext": "399006", "star50": "000688"}
_TLS = threading.local()


def _ak():
    import warnings
    warnings.filterwarnings("ignore")
    import akshare as ak
    return ak


def _worker():
    if not hasattr(_TLS, "sess"):
        import py_mini_racer
        from akshare.stock.cons import hk_js_decode

        sess = requests.Session()
        sess.headers.update({"User-Agent": "Mozilla/5.0"})
        mr = py_mini_racer.MiniRacer()
        mr.eval(hk_js_decode)
        _TLS.sess = sess
        _TLS.mr = mr
    return _TLS.sess, _TLS.mr


def retry(fn, tries=4, wait=3.0):
    for i in range(tries):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001
            if i == tries - 1:
                raise
            time.sleep(wait * (i + 1))
            last = e  # noqa: F841


def fetch_calendar(data_dir: Path | None = None):
    ak = _ak()
    target = Path(data_dir) if data_dir is not None else DATA
    target.mkdir(parents=True, exist_ok=True)
    cal = retry(lambda: ak.calendar_trade_date_hist_sina())
    cal["trade_date"] = pd.to_datetime(cal["trade_date"]).dt.strftime("%Y-%m-%d")
    cal[["trade_date"]].to_csv(target / "calendar.csv", index=False)
    return cal


def fetch_benchmarks(data_dir: Path | None = None):
    ak = _ak()
    target = Path(data_dir) if data_dir is not None else DATA
    target.mkdir(parents=True, exist_ok=True)
    for sym in BENCHMARKS:
        df = retry(lambda s=sym: ak.index_zh_daily_sina(symbol=s))
        df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
        df.to_csv(target / f"bench_{sym[2:]}.csv", index=False)


def _fetch_index_cons(ak, sym: str, source: str) -> pd.DataFrame:
    df = retry(lambda s=sym: ak.index_stock_cons(symbol=s))
    df = df.rename(columns={"品种代码": "code", "品种名称": "name", "纳入日期": "included"})
    df["code"] = df["code"].astype(str).str.zfill(6)
    df["source"] = source
    return df[["code", "name", "included", "source"]].drop_duplicates("code")


def universe(name: str, start: str) -> pd.DataFrame:
    """返回 code,name,source。"""
    ak = _ak()
    if name in INDEX_UNIVERSES:
        return _fetch_index_cons(ak, INDEX_UNIVERSES[name], name)
    if name == "core":
        parts = [_fetch_index_cons(ak, sym, "core") for sym in ("000300", "399006", "000688")]
        return pd.concat(parts, ignore_index=True).drop_duplicates("code")
    if name == "all":
        cur = retry(lambda: ak.stock_info_a_code_name()).rename(columns={"code": "code", "name": "name"})
        cur["source"] = "listed"
        parts = [cur[["code", "name", "source"]]]
        for f, cc, nc, dc in ((ak.stock_info_sh_delist, "公司代码", "公司简称", "暂停上市日期"),
                              (ak.stock_info_sz_delist, "证券代码", "证券简称", "终止上市日期")):
            try:
                d = retry(lambda: f())
                d = d.rename(columns={cc: "code", nc: "name", dc: "delisted"})
                d["delisted"] = pd.to_datetime(d["delisted"], errors="coerce")
                d = d[d["delisted"] >= pd.Timestamp(start)]
                d["code"] = d["code"].astype(str).str.zfill(6)
                d = d[d["code"].str.match(r"^(60|00|30|68)")]
                d["source"] = "delisted"
                parts.append(d[["code", "name", "source"]])
            except Exception as e:  # noqa: BLE001
                print("warn: delist list failed:", repr(e)[:120])
        df = pd.concat(parts).drop_duplicates("code")
        df["code"] = df["code"].astype(str).str.zfill(6)
        return df[df["code"].str.match(r"^(60|00|30|68)")]
    raise SystemExit(f"unknown universe {name}")


def count_boards(codes) -> dict[str, int]:
    counts = {"main": 0, "chinext": 0, "star": 0}
    for c in codes:
        b = ashare_board(str(c).zfill(6))
        counts[b] = counts.get(b, 0) + 1
    return counts


def merge_universe(uni: pd.DataFrame, universe_path: Path, name: str) -> pd.DataFrame:
    if universe_path.exists():
        prev = pd.read_csv(universe_path, dtype={"code": str})
        prev["code"] = prev["code"].astype(str).str.zfill(6)
        if name != "all":
            prev = prev[prev["source"] == name]
        uni = pd.concat([uni, prev[~prev["code"].isin(uni["code"])]], ignore_index=True)
    return uni


def _get_text(sess: requests.Session, url: str) -> str | None:
    def _req():
        r = sess.get(url, timeout=20)
        if r.status_code == 404:
            return None
        r.raise_for_status()
        return r.text

    return retry(_req)


def fetch_one(code: str, start: str, end: str, skip_existing: bool = False, data_dir: Path | None = None) -> dict:
    from akshare.stock.cons import zh_sina_a_stock_hfq_url, zh_sina_a_stock_hist_url

    daily_dir = (Path(data_dir) / "daily") if data_dir is not None else DAILY
    daily_dir.mkdir(parents=True, exist_ok=True)
    path = daily_dir / f"{code}.csv"
    if skip_existing and path.exists() and path.stat().st_size > 100:
        return {"code": code, "status": "skipped"}

    sym = exchange_prefix(code) + code
    sess, mr = _worker()
    hist_txt = _get_text(sess, zh_sina_a_stock_hist_url.format(sym))
    if not hist_txt or "=" not in hist_txt:
        return {"code": code, "rows": 0, "status": "no data"}
    payload = hist_txt.split("=", 1)[1].split(";", 1)[0].strip().strip('"')
    if not payload or payload in ("null", "None"):
        return {"code": code, "rows": 0, "status": "no data"}
    dict_list = mr.call("d", payload)
    if not dict_list:
        return {"code": code, "rows": 0, "status": "no data"}

    raw = pd.DataFrame(dict_list)
    if raw.empty or "date" not in raw.columns:
        return {"code": code, "rows": 0, "status": "no data"}
    raw["date"] = pd.to_datetime(raw["date"], errors="coerce").dt.strftime("%Y-%m-%d")
    raw = raw.dropna(subset=["date"])
    raw = raw[(raw["date"] >= start) & (raw["date"] <= end)]
    if raw.empty:
        return {"code": code, "rows": 0, "status": "no data"}

    for col in ("open", "high", "low", "close", "volume", "amount"):
        raw[col] = pd.to_numeric(raw[col], errors="coerce")
    raw = raw.dropna(subset=["open", "high", "low", "close", "volume"])
    if raw.empty:
        return {"code": code, "rows": 0, "status": "no data"}
    for col in ("open", "high", "low", "close"):
        raw[col] = raw[col].round(2)
    raw["turnover"] = float("nan")
    raw = raw[["date", "open", "high", "low", "close", "volume", "amount", "turnover"]]
    raw = raw.drop_duplicates("date", keep="last").sort_values("date").reset_index(drop=True)

    fac_txt = _get_text(sess, zh_sina_a_stock_hfq_url.format(sym))
    fac_df = None
    if fac_txt and "=" in fac_txt:
        try:
            parsed = ast.literal_eval(fac_txt.split("=", 1)[1].split("\n", 1)[0].strip())
            rows_fac = parsed.get("data") if isinstance(parsed, dict) else None
            if rows_fac:
                fac_df = pd.DataFrame(rows_fac)
                if {"d", "f"}.issubset(fac_df.columns):
                    fac_df = fac_df.rename(columns={"d": "date", "f": "hfq_factor"})[["date", "hfq_factor"]]
                else:
                    fac_df = fac_df.iloc[:, :2]
                    fac_df.columns = ["date", "hfq_factor"]
                fac_df["date"] = pd.to_datetime(fac_df["date"], errors="coerce").dt.strftime("%Y-%m-%d")
                fac_df["hfq_factor"] = pd.to_numeric(fac_df["hfq_factor"], errors="coerce")
                fac_df = fac_df.dropna(subset=["date", "hfq_factor"])
                fac_df = fac_df[fac_df["date"] > "1901-01-01"].sort_values("date")
        except (SyntaxError, ValueError, TypeError):
            fac_df = None

    if fac_df is not None and len(fac_df):
        m = pd.merge_asof(
            raw.assign(_d=pd.to_datetime(raw["date"])),
            fac_df.assign(_d=pd.to_datetime(fac_df["date"]))[["_d", "hfq_factor"]],
            on="_d",
            direction="backward",
        ).drop(columns="_d")
        m["hfq_factor"] = m["hfq_factor"].fillna(1.0)
    else:
        m = raw.copy()
        m["hfq_factor"] = 1.0

    m = m[COLS]
    m.to_csv(path, index=False)
    return {"code": code, "rows": len(m), "first": m["date"].iloc[0], "last": m["date"].iloc[-1], "status": "ok"}


def gap_report(codes, cal: pd.Series) -> dict:
    """停牌/缺口：在首末交易日之间，交易日历有而数据没有的天数。不补，只标记。"""
    from bisect import bisect_left, bisect_right

    out = {}
    cal_list = sorted(str(x) for x in cal)
    for c in codes:
        p = DAILY / f"{c}.csv"
        if not p.exists():
            continue
        with p.open("r", encoding="utf-8") as fh:
            header = fh.readline()
            if not header:
                continue
            d = [line.split(",", 1)[0] for line in fh if line.strip()]
        if not d:
            continue
        uniq = set(d)
        lo = bisect_left(cal_list, d[0])
        hi = bisect_right(cal_list, d[-1])
        missing = len(set(cal_list[lo:hi]) - uniq)
        dupes = len(d) - len(uniq)
        out[c] = {"rows": len(d), "first": d[0], "last": d[-1], "missing_days": missing, "duplicates": dupes}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--universe", default="core", choices=["hs300", "csi500", "chinext", "star50", "core", "all"])
    ap.add_argument("--codes", default="")
    ap.add_argument("--start", default="2015-01-01")
    ap.add_argument("--end", default=pd.Timestamp.now(tz="Asia/Shanghai").strftime("%Y-%m-%d"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--benchmarks-only", action="store_true")
    a = ap.parse_args()
    DAILY.mkdir(parents=True, exist_ok=True)

    cal = fetch_calendar()
    fetch_benchmarks()
    bench_codes = [s[2:] for s in BENCHMARKS]
    if a.benchmarks_only:
        mf = DATA / "manifest.json"
        manifest = json.loads(mf.read_text()) if mf.exists() else {}
        stock_codes = list((manifest.get("per_stock") or {}).keys()) or [p.stem for p in sorted(DAILY.glob("*.csv"))]
        manifest["benchmarks"] = bench_codes
        manifest["board_counts"] = count_boards(stock_codes)
        manifest["benchmarks_fetched_at"] = pd.Timestamp.now(tz="Asia/Shanghai").isoformat()
        mf.write_text(json.dumps(manifest, ensure_ascii=False, indent=1))
        print(f"benchmarks updated: {bench_codes} | board_counts={manifest['board_counts']}", flush=True)
        return

    if a.codes:
        uni = pd.DataFrame({"code": a.codes.split(","), "name": "", "source": "manual"})
    else:
        uni = universe(a.universe, a.start)
        old = DATA / "universe.csv"
        uni = merge_universe(uni, old, a.universe)
        uni.to_csv(old, index=False)
    codes = uni["code"].astype(str).str.zfill(6).tolist()
    print(f"universe={a.universe} codes={len(codes)} {a.start}..{a.end} skip_existing={a.skip_existing}", flush=True)

    results, errors = [], []
    consec_err = 0
    aborted = False
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(fetch_one, c, a.start, a.end, a.skip_existing): c for c in codes}
        for i, f in enumerate(as_completed(futs), 1):
            try:
                res = f.result()
                results.append(res)
                if res.get("status") != "skipped":
                    consec_err = 0
            except Exception as e:  # noqa: BLE001
                errors.append({"code": futs[f], "error": repr(e)[:200]})
                consec_err += 1
                if consec_err >= 25:
                    aborted = True
                    for pf in futs:
                        pf.cancel()
                    break
            if i % 200 == 0 or i == len(codes):
                el = max(time.time() - t0, 1e-6)
                rate = i / el
                eta = (len(codes) - i) / rate if rate > 0 else 0.0
                n_ok = sum(1 for r in results if r.get("status") == "ok")
                n_skip = sum(1 for r in results if r.get("status") == "skipped")
                n_nodata = sum(1 for r in results if r.get("status") == "no data")
                print(
                    f"  {i}/{len(codes)} | ok={n_ok} skipped={n_skip} no_data={n_nodata} err={len(errors)} | "
                    f"{rate:.1f}/s | ETA {eta:.0f}s",
                    flush=True,
                )

    gaps = gap_report(codes, cal["trade_date"])
    total_missing = sum(v["missing_days"] for v in gaps.values())
    n_ok = sum(1 for r in results if r.get("status") == "ok")
    n_skip = sum(1 for r in results if r.get("status") == "skipped")
    n_nodata = sum(1 for r in results if r.get("status") == "no data")
    manifest = {
        "fetched_at": pd.Timestamp.now(tz="Asia/Shanghai").isoformat(),
        "universe": a.universe,
        "survivorship_note": ("index constituents are CURRENT members; stocks removed from the index are missing "
                              "unless seen in a previous run -> results biased upward") if a.universe != "all"
                             else "all listed + delisted (since start) SH/SZ stocks",
        "codes": len(codes),
        "total_csvs": len(gaps),
        "ok": n_ok,
        "skipped": n_skip,
        "no_data": n_nodata,
        "errors": errors,
        "benchmarks": bench_codes,
        "board_counts": count_boards(gaps.keys()),
        "missing_days_total": total_missing,
        "stocks_with_gaps": len([v for v in gaps.values() if v["missing_days"] > 0]),
        "duplicates_total": sum(v["duplicates"] for v in gaps.values()),
        "per_stock": gaps,
    }
    (DATA / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1))
    print(
        f"total_csvs={len(gaps)}/{len(codes)} (ok={n_ok}, skipped={n_skip}, no_data={n_nodata}) | "
        f"errors: {len(errors)} | suspended/missing days: {total_missing} across {manifest['stocks_with_gaps']} stocks | "
        f"duplicates: {manifest['duplicates_total']} | {time.time()-t0:.0f}s",
        flush=True,
    )
    if aborted:
        raise SystemExit(f"aborted: {consec_err} consecutive errors (possible Sina rate limit/block)")


if __name__ == "__main__":
    main()
