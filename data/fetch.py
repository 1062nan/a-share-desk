"""data/fetch.py — 拉取 A 股日线（不复权 + 后复权因子）到 data/，并报告缺口。

数据源：新浪（经 akshare）。东方财富/baostock 对云服务器 IP 常有限流/封禁，故默认用新浪。

用法:
  uv run python data/fetch.py --universe hs300 --start 2015-01-01
  uv run python data/fetch.py --universe all   --start 2015-01-01 --workers 4   # 全市场 + 已退市（慢）
  uv run python data/fetch.py --codes 600519,000001
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backtests.ashare import exchange_prefix  # noqa: E402

DATA = Path(os.environ.get("DESK_DATA", Path(__file__).resolve().parent))
DAILY = DATA / "daily"


def _ak():
    import warnings
    warnings.filterwarnings("ignore")
    import akshare as ak
    return ak


def retry(fn, tries=4, wait=3.0):
    for i in range(tries):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001
            if i == tries - 1:
                raise
            time.sleep(wait * (i + 1))
            last = e  # noqa: F841


def fetch_calendar():
    ak = _ak()
    cal = retry(lambda: ak.calendar_trade_date_hist_sina())
    cal["trade_date"] = pd.to_datetime(cal["trade_date"]).dt.strftime("%Y-%m-%d")
    cal[["trade_date"]].to_csv(DATA / "calendar.csv", index=False)
    return cal


def fetch_benchmarks():
    ak = _ak()
    for sym in ("sh000300", "sh000905"):
        df = retry(lambda: ak.index_zh_daily_sina(symbol=sym))
        df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
        df.to_csv(DATA / f"bench_{sym[2:]}.csv", index=False)


def universe(name: str, start: str) -> pd.DataFrame:
    """返回 code,name,source。"""
    ak = _ak()
    if name in ("hs300", "csi500"):
        sym = {"hs300": "000300", "csi500": "000905"}[name]
        df = retry(lambda: ak.index_stock_cons(symbol=sym))
        df = df.rename(columns={"品种代码": "code", "品种名称": "name", "纳入日期": "included"})
        df["source"] = name
        return df[["code", "name", "included", "source"]].drop_duplicates("code")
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


def fetch_one(code: str, start: str, end: str) -> dict:
    ak = _ak()
    sym = exchange_prefix(code) + code
    path = DAILY / f"{code}.csv"
    s = start.replace("-", "")
    old = None
    if path.exists():
        old = pd.read_csv(path, dtype={"date": str})
        if len(old):
            s = (pd.Timestamp(old["date"].iloc[-1]) - pd.Timedelta(days=10)).strftime("%Y%m%d")
    raw = retry(lambda: ak.stock_zh_a_hist_sina(symbol=sym, start_date=s, end_date=end.replace("-", ""), adjust=""))
    if raw is None or len(raw) == 0:
        return {"code": code, "rows": 0 if old is None else len(old), "status": "no new data"}
    raw["date"] = pd.to_datetime(raw["date"]).dt.strftime("%Y-%m-%d")
    raw = raw[["date", "open", "high", "low", "close", "volume", "amount", "turnover"]]
    if old is not None and len(old):
        raw = pd.concat([old[raw.columns], raw]).drop_duplicates("date", keep="last")
    raw = raw.sort_values("date").reset_index(drop=True)
    fac = retry(lambda: ak.stock_zh_a_hist_sina(symbol=sym, adjust="hfq-factor"))
    fac["date"] = pd.to_datetime(fac["date"]).dt.strftime("%Y-%m-%d")
    fac["hfq_factor"] = fac["hfq_factor"].astype(float)
    fac = fac[fac["date"] > "1901-01-01"].sort_values("date")
    m = pd.merge_asof(raw.assign(_d=pd.to_datetime(raw["date"])),
                      fac.assign(_d=pd.to_datetime(fac["date"]))[["_d", "hfq_factor"]],
                      on="_d", direction="backward").drop(columns="_d")
    m["hfq_factor"] = m["hfq_factor"].fillna(1.0)
    m.to_csv(path, index=False)
    return {"code": code, "rows": len(m), "first": m["date"].iloc[0], "last": m["date"].iloc[-1], "status": "ok"}


def gap_report(codes, cal: pd.Series) -> dict:
    """停牌/缺口：在首末交易日之间，交易日历有而数据没有的天数。不补，只标记。"""
    out = {}
    cal = cal.sort_values().tolist()
    for c in codes:
        p = DAILY / f"{c}.csv"
        if not p.exists():
            continue
        d = pd.read_csv(p, usecols=["date"], dtype={"date": str})["date"]
        if d.empty:
            continue
        days = [x for x in cal if d.iloc[0] <= x <= d.iloc[-1]]
        missing = len(set(days) - set(d))
        dupes = int(d.duplicated().sum())
        out[c] = {"rows": int(len(d)), "first": d.iloc[0], "last": d.iloc[-1], "missing_days": missing, "duplicates": dupes}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--universe", default="hs300", choices=["hs300", "csi500", "all"])
    ap.add_argument("--codes", default="")
    ap.add_argument("--start", default="2015-01-01")
    ap.add_argument("--end", default=pd.Timestamp.now(tz="Asia/Shanghai").strftime("%Y-%m-%d"))
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    DAILY.mkdir(parents=True, exist_ok=True)

    cal = fetch_calendar()
    fetch_benchmarks()
    if a.codes:
        uni = pd.DataFrame({"code": a.codes.split(","), "name": "", "source": "manual"})
    else:
        uni = universe(a.universe, a.start)
        old = DATA / "universe.csv"
        if old.exists():  # 保留曾经出现过的股票，避免剔除后消失（幸存者偏差）
            prev = pd.read_csv(old, dtype={"code": str})
            uni = pd.concat([uni, prev[~prev["code"].isin(uni["code"])]])
        uni.to_csv(old, index=False)
    codes = uni["code"].astype(str).str.zfill(6).tolist()
    print(f"universe={a.universe} codes={len(codes)} {a.start}..{a.end}")

    results, errors = [], []
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(fetch_one, c, a.start, a.end): c for c in codes}
        for i, f in enumerate(as_completed(futs), 1):
            try:
                results.append(f.result())
            except Exception as e:  # noqa: BLE001
                errors.append({"code": futs[f], "error": repr(e)[:200]})
            if i % 50 == 0:
                print(f"  {i}/{len(codes)} done, {len(errors)} errors, {time.time()-t0:.0f}s")

    gaps = gap_report(codes, cal["trade_date"])
    total_missing = sum(v["missing_days"] for v in gaps.values())
    manifest = {
        "fetched_at": pd.Timestamp.now(tz="Asia/Shanghai").isoformat(),
        "universe": a.universe,
        "survivorship_note": ("index constituents are CURRENT members; stocks removed from the index are missing "
                              "unless seen in a previous run -> results biased upward") if a.universe != "all"
                             else "all listed + delisted (since start) SH/SZ stocks",
        "codes": len(codes), "ok": len([r for r in results if r.get("status") == "ok"]),
        "errors": errors, "missing_days_total": total_missing,
        "stocks_with_gaps": len([v for v in gaps.values() if v["missing_days"] > 0]),
        "duplicates_total": sum(v["duplicates"] for v in gaps.values()),
        "per_stock": gaps,
    }
    (DATA / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1))
    print(f"{manifest['ok']}/{len(codes)} ok | errors: {len(errors)} | suspended/missing days: {total_missing} "
          f"across {manifest['stocks_with_gaps']} stocks | duplicates: {manifest['duplicates_total']} | {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
