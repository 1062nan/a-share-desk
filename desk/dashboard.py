from __future__ import annotations

from datetime import date
import html
import json
from pathlib import Path
import sys
from typing import Any


def _esc(val: Any, default: str = "—") -> str:
    return default if (val is None or val == "") else html.escape(str(val), quote=True)


def _num(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        return float(val)
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _dict(val: Any) -> dict[str, Any]:
    return val if isinstance(val, dict) else {}


def _list(val: Any) -> list[Any]:
    return val if isinstance(val, list) else []


def _fmt_money(val: Any, signed: bool = False) -> str:
    n = _num(val)
    if n is None:
        return "—"
    sign = "+" if (signed and n > 0) else ("-" if n < 0 else "")
    return f"{sign}¥{abs(n):,.2f}"


def _fmt_price(val: Any) -> str:
    n = _num(val)
    return "—" if n is None else f"{n:,.2f}"


def _fmt_int(val: Any) -> str:
    n = _num(val)
    return "—" if n is None else f"{int(round(n)):,}"


def _fmt_pct(val: Any, signed: bool = False) -> str:
    n = _num(val)
    if n is None:
        return "—"
    p = n * 100.0
    return f"{'+' if (signed and p > 0) else ''}{p:.2f}%"


def _fmt_float(val: Any, digits: int = 2) -> str:
    n = _num(val)
    return "—" if n is None else f"{n:.{digits}f}"


def _pnl_cls(val: Any) -> str:
    n = _num(val)
    return "neu" if (n is None or n == 0) else ("up" if n > 0 else "down")


def _parse_date_ord(s: Any) -> int | None:
    if not isinstance(s, str) or len(s) < 10:
        return None
    try:
        return date.fromisoformat(s[:10]).toordinal()
    except ValueError:
        return None


def _svg_chart(
    dates: list[Any],
    eq_raw: list[Any],
    bench_raw: list[Any],
    width: int = 760,
    height: int = 210,
    split_date: str | None = None,
    show_legend: bool = True,
) -> str:
    pts: list[tuple[str, float, float | None]] = []
    n_len = min(len(dates), len(eq_raw)) if dates else len(eq_raw)
    for i in range(n_len):
        eq_v = _num(eq_raw[i])
        if eq_v is None:
            continue
        b_v = _num(bench_raw[i]) if i < len(bench_raw) else None
        d_s = str(dates[i]) if i < len(dates) and dates[i] is not None else str(i)
        pts.append((d_s, eq_v, b_v))

    if len(pts) < 2 or pts[0][1] <= 0:
        return '<div class="chart-empty">暂无足够净值序列绘制曲线</div>'

    eq0 = pts[0][1]
    b0 = next((p[2] for p in pts if p[2] not in (None, 0)), None)
    eq_norm = [p[1] / eq0 for p in pts]
    b_norm = [(p[2] / b0) if (b0 and p[2] is not None) else None for p in pts]

    all_y = eq_norm + [v for v in b_norm if v is not None]
    y_min, y_max = min(all_y), max(all_y)
    if y_max == y_min:
        y_min -= 0.05
        y_max += 0.05
    pad_y = (y_max - y_min) * 0.1
    y_lo, y_hi = y_min - pad_y, y_max + pad_y
    ml, mr, mt, mb = 54, 16, 18, 26
    pw, ph = width - ml - mr, height - mt - mb

    def x_pos(idx: int) -> float:
        return ml + (idx / (len(pts) - 1)) * pw

    def y_pos(val: float) -> float:
        return mt + (1.0 - (val - y_lo) / (y_hi - y_lo)) * ph

    grid = []
    for k in range(4):
        frac = k / 3.0
        yv, yp = y_lo + (y_hi - y_lo) * (1.0 - frac), mt + ph * frac
        grid.append(
            f'<line x1="{ml}" y1="{yp:.1f}" x2="{width-mr}" y2="{yp:.1f}" stroke="#232a36" stroke-dasharray="3,3"/>'
            f'<text x="{ml-6}" y="{yp+3:.1f}" text-anchor="end" fill="#8b95a7" font-size="10">{(yv-1.0)*100:+.1f}%</text>'
        )

    eq_poly = " ".join(f"{x_pos(i):.1f},{y_pos(v):.1f}" for i, v in enumerate(eq_norm))
    b_pts = [(x_pos(i), y_pos(v)) for i, v in enumerate(b_norm) if v is not None]
    b_poly = " ".join(f"{x:.1f},{y:.1f}" for x, y in b_pts)

    split_svg = ""
    if split_date:
        s_ord, d0_ord, d1_ord = _parse_date_ord(split_date), _parse_date_ord(pts[0][0]), _parse_date_ord(pts[-1][0])
        sx: float | None = None
        if s_ord is not None and d0_ord is not None and d1_ord is not None and d1_ord > d0_ord:
            sx = ml + max(0.0, min(1.0, (s_ord - d0_ord) / (d1_ord - d0_ord))) * pw
        else:
            for i, p in enumerate(pts):
                if str(p[0]) >= str(split_date):
                    sx = x_pos(i)
                    break
        if sx is not None:
            tx = min(sx + 4, width - mr - 70)
            split_svg = (
                f'<line x1="{sx:.1f}" y1="{mt}" x2="{sx:.1f}" y2="{mt+ph}" stroke="#f5a623" stroke-width="1.3" stroke-dasharray="4,3"/>'
                f'<text x="{tx:.1f}" y="{mt+11}" fill="#f5a623" font-size="10">封存 30% →</text>'
            )

    legend_svg = (
        f'<g transform="translate({ml+8},{mt+4})"><rect width="14" height="2.5" y="4" fill="#e5484d"/>'
        '<text x="19" y="9" fill="#d7deea" font-size="11">纸面账户</text>'
        '<rect x="76" width="14" height="2.5" y="4" fill="#5b8def"/>'
        '<text x="95" y="9" fill="#d7deea" font-size="11">沪深300</text></g>'
        if show_legend
        else ""
    )
    bench_el = f'<polyline fill="none" stroke="#5b8def" stroke-width="1.6" stroke-opacity="0.85" points="{b_poly}"/>' if len(b_pts) >= 2 else ""
    return (
        f'<svg viewBox="0 0 {width} {height}" class="chart-svg" role="img" aria-label="净值曲线">'
        + "".join(grid) + split_svg + bench_el
        + f'<polyline fill="none" stroke="#e5484d" stroke-width="2" points="{eq_poly}"/>'
        + f'<text x="{ml}" y="{height-6}" fill="#8b95a7" font-size="10">{_esc(pts[0][0])}</text>'
        + f'<text x="{width-mr}" y="{height-6}" text-anchor="end" fill="#8b95a7" font-size="10">{_esc(pts[-1][0])}</text>'
        + legend_svg + "</svg>"
    )


def _metric_row(label: str, m: dict[str, Any]) -> str:
    return (
        f"<tr><td class='muted'>{label}</td>"
        f"<td class='num {_pnl_cls(m.get('ann_return'))}'>{_fmt_pct(m.get('ann_return'), True)}</td>"
        f"<td class='num {_pnl_cls(m.get('excess_ann'))}'>{_fmt_pct(m.get('excess_ann'), True)}</td>"
        f"<td class='num'>{_fmt_float(m.get('sharpe'))}</td>"
        f"<td class='num {_pnl_cls(m.get('max_drawdown'))}'>{_fmt_pct(m.get('max_drawdown'))}</td>"
        f"<td class='num'>{_fmt_float(m.get('tstat_daily_excess'))}</td>"
        f"<td class='num'>{_fmt_int(m.get('trades'))}</td></tr>"
    )


def _board_tag(row: dict[str, Any]) -> str:
    code = str(row.get("code") or "")
    b = row.get("board")
    if not b:
        if code.startswith(("688", "689")):
            b = "star"
        elif code.startswith("30"):
            b = "chinext"
        elif code.startswith(("60", "00")):
            b = "main"
        elif code.startswith(("4", "8", "92")):
            b = "bse"
        else:
            b = "unknown"
    lbl = row.get("board_label") or {"main": "主板", "chinext": "创业板", "star": "科创板", "bse": "北交所"}.get(b, "—")
    cls = {"chinext": "tag-chinext", "star": "tag-star", "bse": "tag-warn"}.get(b, "tag-muted")
    return f"<span class='tag {cls}'>{_esc(lbl)}</span>"


def _perm_badge(label: str, val: Any) -> str:
    if val is True:
        return f"<span class='tag tag-ok'>{label} 开</span>"
    if val is False:
        return f"<span class='tag tag-muted'>{label} 关</span>"
    return ""


def render(desk: dict) -> str:
    d = _dict(desk)
    trade_date = d.get("trade_date")
    acc, halt = _dict(d.get("account")), _dict(d.get("halt"))
    positions = [p for p in _list(d.get("positions")) if isinstance(p, dict)]
    proposals = [p for p in _list(d.get("proposals")) if isinstance(p, dict)]
    fills = [f for f in _list(d.get("fills")) if isinstance(f, dict)]
    eq_hist = [e for e in _list(d.get("equity_history")) if isinstance(e, dict)]
    strategies = [s for s in _list(d.get("strategies")) if isinstance(s, dict)]
    dh, watch = _dict(d.get("data_health")), _dict(d.get("watch"))
    indices = _dict(d.get("indices")) or _dict(watch.get("indices"))
    limits, ladder = _dict(d.get("risk_limits")), _dict(d.get("ladder"))

    mode_raw = str(d.get("mode") or "paper").upper()
    mode_label = "纸面 PAPER" if mode_raw == "PAPER" else f"纸面 {_esc(mode_raw)}"

    banners = []
    if d.get("plumbing_test"):
        banners.append('<div class="banner warn">⚠ 管道测试：当前纸面策略未通过核查员验收，仅用于检验流程</div>')
    if halt.get("halted"):
        reasons = "；".join(_esc(r) for r in _list(halt.get("reasons")) if r) or "未提供原因"
        banners.append(f'<div class="banner danger">⛔ 交易熔断暂停：{reasons}</div>')

    idx_specs = [("csi300", "沪深300", "000300"), ("chinext", "创业板指", "399006"), ("star50", "科创50", "000688")]
    idx_items = []
    for key, label, fallback_code in idx_specs:
        it = _dict(indices.get(key))
        px = it.get("price") if it else watch.get(key)
        chg = it.get("chg_pct") if it else None
        cls = _pnl_cls(chg)
        chg_str = f" {_fmt_pct(chg, True)}" if chg is not None else ""
        idx_items.append(
            f"<div class='idx-item'>"
            f"<span class='idx-name'>{_esc(it.get('name') or label)} <span class='mono muted'>{_esc(it.get('code') or fallback_code)}</span></span>"
            f"<span class='idx-val {cls}'>{_fmt_price(px)}<span class='idx-chg'>{chg_str}</span></span>"
            f"</div>"
        )
    idx_html = f"<section class='idx-bar'>{''.join(idx_items)}</section>"

    pos_count = acc.get("positions_count") if acc.get("positions_count") is not None else (len(positions) if positions else None)
    cards = [
        ("总权益", _fmt_money(acc.get("equity")), "", "neu"),
        ("可用现金", _fmt_money(acc.get("cash")), "", "neu"),
        ("持仓敞口", _fmt_money(acc.get("exposure")), "", "neu"),
        ("当日盈亏", _fmt_money(acc.get("pnl_today"), True), _fmt_pct(acc.get("pnl_today_pct"), True), _pnl_cls(acc.get("pnl_today"))),
        ("当前回撤", _fmt_pct(acc.get("drawdown")), f"峰值 {_fmt_money(acc.get('peak_equity'))}", _pnl_cls(acc.get("drawdown"))),
        ("持仓数量", _fmt_int(pos_count), f"策略 {_esc(d.get('paper_strategy'))}", "neu"),
    ]
    cards_html = "".join(
        f'<div class="card"><div class="card-k">{k}</div><div class="card-v {cls}">{v}</div>'
        f'<div class="card-sub {cls if k == "当日盈亏" else "muted"}">{sub or "&nbsp;"}</div></div>'
        for k, v, sub, cls in cards
    )

    eq_svg = _svg_chart([e.get("date") for e in eq_hist], [e.get("equity") for e in eq_hist], [e.get("bench") for e in eq_hist], 820, 230)

    pos_rows = [
        f"<tr><td class='mono'>{_esc(p.get('code'))}</td>"
        f"<td>{_esc(p.get('name'))}{' <span class=\"tag tag-warn\">T+1 锁定</span>' if (trade_date and p.get('buy_date') == trade_date) else ''}</td>"
        f"<td>{_board_tag(p)}</td>"
        f"<td class='num'>{_fmt_int(p.get('qty'))}</td><td class='num'>{_fmt_price(p.get('avg_cost'))}</td>"
        f"<td class='num'>{_fmt_price(p.get('last'))}</td><td class='num'>{_fmt_money(p.get('value'))}</td>"
        f"<td class='num {_pnl_cls(p.get('pnl'))}'>{_fmt_money(p.get('pnl'), True)}</td>"
        f"<td class='num {_pnl_cls(p.get('pnl'))}'>{_fmt_pct(p.get('pnl_pct'), True)}</td>"
        f"<td class='num'>{_fmt_price(p.get('stop'))}</td><td class='num'>{_fmt_price(p.get('target'))}</td>"
        f"<td class='mono'>{_esc(p.get('buy_date'))}</td></tr>"
        for p in positions
    ]
    pos_body = "".join(pos_rows) or '<tr><td colspan="12" class="empty">暂无持仓</td></tr>'

    prop_rows = []
    for pr in proposals:
        dec = str(pr.get("decision") or "").upper()
        dec_cls = "tag-ok" if dec == "APPROVED" else ("tag-bad" if dec == "REJECTED" else "tag-muted")
        prop_rows.append(
            f"<tr><td class='mono'>{_esc(pr.get('code'))}</td><td>{_esc(pr.get('name'))}</td><td>{_board_tag(pr)}</td><td>{_esc(pr.get('side'))}</td>"
            f"<td class='num'>{_fmt_price(pr.get('entry'))}</td><td class='num'>{_fmt_price(pr.get('stop'))}</td>"
            f"<td class='num'>{_fmt_price(pr.get('target'))}</td><td class='num'>{_fmt_int(pr.get('qty'))}</td>"
            f"<td><span class='tag {dec_cls}'>{_esc(dec or '—')}</span></td><td class='muted'>{_esc(pr.get('reason'))}</td></tr>"
        )
    prop_body = "".join(prop_rows) or '<tr><td colspan="10" class="empty">暂无次日交易提议</td></tr>'

    fill_rows = [
        f"<tr><td class='mono'>{_esc(fl.get('date'))}</td><td class='mono'>{_esc(fl.get('code'))}</td>"
        f"<td>{_esc(fl.get('name'))}</td><td>{_esc(fl.get('side'))}</td><td class='num'>{_fmt_int(fl.get('qty'))}</td>"
        f"<td class='num'>{_fmt_price(fl.get('price'))}</td><td class='num'>{_fmt_money(fl.get('fee'))}</td>"
        f"<td class='muted'>{_esc(fl.get('note'))}</td></tr>"
        for fl in fills
    ]
    fill_body = "".join(fill_rows) or '<tr><td colspan="8" class="empty">暂无近期成交记录</td></tr>'

    strat_blocks = []
    for st in strategies:
        verdict = str(st.get("verdict") or "—").upper()
        v_cls = "tag-ok" if verdict == "ACCEPTED" else ("tag-warn" if verdict == "PASS-TO-VERIFIER" else ("tag-muted" if verdict == "NOT AN EDGE" else "tag-bad"))
        la = st.get("lookahead_ok")
        la_txt = '<span class="tag tag-ok">无未来函数</span>' if la is True else ('<span class="tag tag-bad">未来函数风险</span>' if la is False else '<span class="tag tag-muted">—</span>')
        reasons_li = "".join(f"<li>{_esc(r)}</li>" for r in _list(st.get("reasons")) if r) or "<li>—</li>"
        ec = _dict(st.get("equity_curve"))
        st_svg = _svg_chart(_list(ec.get("dates")), _list(ec.get("equity")), _list(ec.get("bench")), 460, 170, st.get("split") if isinstance(st.get("split"), str) else None, False)
        strat_blocks.append(
            f'<div class="strat-card"><div class="strat-head">'
            f'<div><strong class="mono">{_esc(st.get("strategy"))}</strong> <span class="tag {v_cls}">{_esc(verdict)}</span> {la_txt} '
            f'<span class="muted small">累计尝试 {_fmt_int(st.get("n_tried_total"))} 次 · 分割点 {_esc(st.get("split"))}</span></div>'
            f'<div class="muted small">{_esc(st.get("rule"))}</div></div>'
            f'<div class="strat-grid"><div><table><thead><tr><th>区间</th><th class="num">年化</th><th class="num">超额</th>'
            f'<th class="num">Sharpe</th><th class="num">最大回撤</th><th class="num">t值</th><th class="num">交易数</th></tr></thead><tbody>'
            + _metric_row("样本内 IS", _dict(st.get("in_sample")))
            + _metric_row("样本外 OOS", _dict(st.get("out_of_sample")))
            + _metric_row("全样本 Full", _dict(st.get("full")))
            + f'</tbody></table><ul class="reasons">{reasons_li}</ul></div><div class="strat-chart">{st_svg}</div></div></div>'
        )
    strat_html = "".join(strat_blocks) or '<div class="empty">暂无策略研究数据</div>'

    q_ok = watch.get("quote_source_ok")
    q_badge = '<span class="tag tag-ok">正常</span>' if q_ok is True else ('<span class="tag tag-bad">异常</span>' if q_ok is False else '<span class="tag tag-muted">—</span>')
    bc = _dict(dh.get("board_counts"))
    bc_text = (
        f"主板 {_fmt_int(bc.get('main'))} · 创业板 {_fmt_int(bc.get('chinext'))} · 科创板 {_fmt_int(bc.get('star'))}"
        if bc else "—"
    )
    dh_items = [
        ("抓取时间", _esc(dh.get("fetched_at"))),
        ("股票池", _esc(dh.get("universe"))),
        ("板块覆盖", bc_text),
        ("代码数 / 正常 / 错误", f"{_fmt_int(dh.get('codes'))} / {_fmt_int(dh.get('ok'))} / {_fmt_int(dh.get('errors'))}"),
        ("缺失交易日 / 缺口股", f"{_fmt_int(dh.get('missing_days_total'))} / {_fmt_int(dh.get('stocks_with_gaps'))}"),
        ("幸存者偏差说明", _esc(dh.get("survivorship_note"))),
        ("盘中监控心跳", _esc(watch.get("last_heartbeat"))),
        ("行情源状态", q_badge),
        ("盘中实时盈亏", f"<span class='{_pnl_cls(watch.get('intraday_pnl_pct'))}'>{_fmt_pct(watch.get('intraday_pnl_pct'), True)}</span>"),
    ]
    dh_html = "".join(f"<div class='kv'><span class='muted'>{k}</span><span>{v}</span></div>" for k, v in dh_items)

    perm_badges = " ".join(
        x for x in (
            _perm_badge("创业板", limits.get("ALLOW_CHINEXT")),
            _perm_badge("科创板", limits.get("ALLOW_STAR")),
            _perm_badge("北交所", limits.get("ALLOW_BSE")),
            _perm_badge("ST", limits.get("ALLOW_ST")),
        )
        if x
    ) or "—"
    lim_items = [
        ("板块权限", perm_badges),
        ("单笔风险 RISK_PER_TRADE", _fmt_pct(limits.get("RISK_PER_TRADE"))),
        ("最大总敞口 MAX_EXPOSURE", _fmt_pct(limits.get("MAX_EXPOSURE"))),
        ("单票上限 MAX_SINGLE_NAME", _fmt_pct(limits.get("MAX_SINGLE_NAME"))),
        ("单日亏损上限 MAX_DAILY_LOSS", _fmt_pct(limits.get("MAX_DAILY_LOSS"))),
        ("最大持仓数 MAX_POSITIONS", _fmt_int(limits.get("MAX_POSITIONS"))),
        ("最小盈亏比 MIN_REWARD", _fmt_float(limits.get("MIN_REWARD"))),
        ("回撤熔断 MAX_DRAWDOWN_HALT", _fmt_pct(limits.get("MAX_DRAWDOWN_HALT"))),
    ]
    lim_html = "".join(f"<div class='kv'><span class='muted'>{k}</span><span class='mono'>{v}</span></div>" for k, v in lim_items)

    default_rungs = ["回测通过核查", "封存30%通过", "纸面30天", "实盘10%仓位", "全仓"]
    raw_rungs = _list(ladder.get("rungs"))
    rungs = [raw_rungs[i] if i < len(raw_rungs) else default_rungs[i] for i in range(5)]
    cur_rung = _num(ladder.get("current_rung"))
    cur_idx = int(cur_rung) if cur_rung is not None else 0
    rung_html = "".join(
        f'<div class="rung {"active" if idx == cur_idx else ("done" if 0 < idx < cur_idx else "")}">'
        f'<div class="rung-n">第 {idx} 阶</div><div class="rung-t">{_esc(label)}</div></div>'
        for idx, label in enumerate(rungs, start=1)
    )

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>A股 AI 研究交易台 · 纸面账户</title>
<style>
:root {{ --bg:#0d1117; --panel:#141a23; --panel2:#19212c; --border:#242d3c; --text:#e6edf5; --muted:#8b95a7; --up:#e5484d; --down:#30a46c; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; background:var(--bg); color:var(--text); font:13px/1.5 -apple-system,BlinkMacSystemFont,"PingFang SC","Microsoft YaHei",sans-serif; }}
.wrap {{ max-width:1360px; margin:0 auto; padding:16px; display:flex; flex-direction:column; gap:14px; }}
header {{ display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:10px; background:var(--panel); border:1px solid var(--border); border-radius:8px; padding:14px 16px; }}
h1 {{ margin:0; font-size:18px; font-weight:600; }}
h2 {{ margin:0 0 10px; font-size:14px; font-weight:600; color:#cfd8e6; display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:6px; }}
.meta {{ display:flex; flex-wrap:wrap; align-items:center; gap:10px; color:var(--muted); font-size:12px; }}
.badge-paper {{ background:#1f2c44; color:#8ab4f8; border:1px solid #334a73; padding:2px 8px; border-radius:4px; font-weight:600; font-size:12px; }}
.banner {{ padding:10px 14px; border-radius:6px; font-weight:600; font-size:13px; border:1px solid; }}
.banner.warn {{ background:rgba(245,166,35,.13); border-color:rgba(245,166,35,.55); color:#ffd166; }}
.banner.danger {{ background:rgba(229,72,77,.15); border-color:rgba(229,72,77,.6); color:#ff8589; }}
.idx-bar {{ display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:10px; }}
.idx-item {{ background:var(--panel); border:1px solid var(--border); border-radius:8px; padding:10px 14px; display:flex; justify-content:space-between; align-items:center; gap:8px; }}
.idx-name {{ color:#cfd8e6; font-size:12px; font-weight:600; }}
.idx-val {{ font-size:15px; font-weight:700; font-variant-numeric:tabular-nums; }}
.idx-chg {{ font-size:12px; font-weight:600; }}
.cards {{ display:grid; grid-template-columns:repeat(6,minmax(0,1fr)); gap:10px; }}
.card {{ background:var(--panel); border:1px solid var(--border); border-radius:8px; padding:12px; }}
.card-k {{ color:var(--muted); font-size:12px; }}
.card-v {{ font-size:18px; font-weight:700; margin:4px 0 2px; font-variant-numeric:tabular-nums; }}
.card-sub {{ font-size:11px; font-variant-numeric:tabular-nums; }}
.panel {{ background:var(--panel); border:1px solid var(--border); border-radius:8px; padding:14px; }}
.two-col {{ display:grid; grid-template-columns:1fr 1fr; gap:14px; }}
.tbl-wrap {{ overflow-x:auto; }}
table {{ width:100%; border-collapse:collapse; font-size:12px; white-space:nowrap; }}
th, td {{ padding:7px 8px; border-bottom:1px solid var(--border); text-align:left; }}
th {{ color:var(--muted); font-weight:500; background:var(--panel2); }}
.num, th.num {{ text-align:right; font-variant-numeric:tabular-nums; }}
.mono {{ font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace; }}
.up {{ color:var(--up); }} .down {{ color:var(--down); }} .neu {{ color:var(--text); }} .muted {{ color:var(--muted); }} .small {{ font-size:11px; }}
.empty, .chart-empty {{ text-align:center; color:var(--muted); padding:20px 8px; }}
.tag {{ display:inline-block; padding:1px 6px; border-radius:4px; font-size:11px; font-weight:600; border:1px solid transparent; }}
.tag-ok {{ background:rgba(48,164,108,.16); color:#5cd494; border-color:rgba(48,164,108,.4); }}
.tag-bad {{ background:rgba(229,72,77,.16); color:#ff7b7f; border-color:rgba(229,72,77,.45); }}
.tag-warn {{ background:rgba(245,166,35,.16); color:#f7b955; border-color:rgba(245,166,35,.45); }}
.tag-chinext {{ background:rgba(91,141,239,.16); color:#8ab4f8; border-color:rgba(91,141,239,.45); }}
.tag-star {{ background:rgba(168,85,247,.16); color:#d8b4fe; border-color:rgba(168,85,247,.45); }}
.tag-muted {{ background:rgba(139,149,167,.14); color:#a6b0c3; border-color:rgba(139,149,167,.3); }}
.chart-svg {{ width:100%; height:auto; display:block; background:#0f141c; border-radius:6px; border:1px solid var(--border); }}
.strat-card {{ background:var(--panel2); border:1px solid var(--border); border-radius:6px; padding:12px; margin-top:10px; }}
.strat-head {{ margin-bottom:10px; display:flex; flex-direction:column; gap:4px; }}
.strat-grid {{ display:grid; grid-template-columns:1.35fr 1fr; gap:12px; align-items:start; }}
.reasons {{ margin:8px 0 0; padding-left:18px; color:var(--muted); font-size:12px; }}
.brief {{ white-space:pre-wrap; font-family:inherit; margin:0; color:var(--text); font-size:13px; line-height:1.65; }}
.kv {{ display:flex; justify-content:space-between; gap:10px; padding:6px 0; border-bottom:1px solid var(--border); font-size:12px; }}
.kv:last-child {{ border-bottom:none; }}
.ladder {{ display:grid; grid-template-columns:repeat(5,minmax(0,1fr)); gap:8px; margin-top:12px; }}
.rung {{ background:var(--panel2); border:1px solid var(--border); border-radius:6px; padding:10px 8px; text-align:center; color:var(--muted); }}
.rung.done {{ border-color:rgba(48,164,108,.45); color:#a9e4c5; }}
.rung.active {{ border-color:#5b8def; background:rgba(91,141,239,.18); color:#fff; box-shadow:0 0 0 1px rgba(91,141,239,.35); }}
.rung-n {{ font-size:11px; opacity:.85; }} .rung-t {{ font-size:12px; font-weight:600; margin-top:3px; }}
footer {{ text-align:center; color:var(--muted); font-size:12px; padding:8px 4px 16px; }}
@media (max-width:1024px) {{ .cards {{ grid-template-columns:repeat(3,1fr); }} .strat-grid, .two-col {{ grid-template-columns:1fr; }} }}
@media (max-width:600px) {{ .cards {{ grid-template-columns:repeat(2,1fr); }} .idx-bar, .ladder {{ grid-template-columns:1fr; }} }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div><h1>A股 AI 研究交易台 · 纸面账户</h1></div>
    <div class="meta">
      <span class="badge-paper">{mode_label}</span>
      <span>交易日：<strong class="mono">{_esc(trade_date)}</strong></span>
      <span>下一交易日：<span class="mono">{_esc(d.get('next_trade_date'))}</span></span>
      <span>生成时间：<span class="mono">{_esc(d.get('generated_at'))}</span></span>
    </div>
  </header>
  {"".join(banners)}
  {idx_html}
  <section class="cards">{cards_html}</section>
  <section class="panel"><h2>净值曲线对比（归一化）</h2>{eq_svg}</section>
  <section class="panel"><h2>当前持仓</h2><div class="tbl-wrap"><table><thead><tr>
    <th>代码</th><th>名称</th><th>板块</th><th class="num">数量</th><th class="num">成本</th><th class="num">现价</th>
    <th class="num">市值</th><th class="num">盈亏</th><th class="num">盈亏%</th>
    <th class="num">止损</th><th class="num">目标</th><th>买入日</th>
  </tr></thead><tbody>{pos_body}</tbody></table></div></section>
  <section class="panel"><h2>次日交易提议 <span class="muted small">提议由策略代码生成，股数仅由 risk/engine.py 决定</span></h2>
    <div class="tbl-wrap"><table><thead><tr>
      <th>代码</th><th>名称</th><th>板块</th><th>方向</th><th class="num">入场</th><th class="num">止损</th>
      <th class="num">目标</th><th class="num">股数</th><th>风控裁决</th><th>原因</th>
    </tr></thead><tbody>{prop_body}</tbody></table></div></section>
  <section class="panel"><h2>近期成交记录</h2><div class="tbl-wrap"><table><thead><tr>
    <th>日期</th><th>代码</th><th>名称</th><th>方向</th><th class="num">数量</th>
    <th class="num">成交价</th><th class="num">费用</th><th>备注</th>
  </tr></thead><tbody>{fill_body}</tbody></table></div></section>
  {f'<section class="panel"><h2>盘前晨报</h2><pre class="brief">{_esc(d.get("brief"))}</pre></section>' if isinstance(d.get("brief"), str) and d.get("brief").strip() else ''}
  <section class="panel"><h2>策略研究与样本外核查</h2>{strat_html}</section>
  <div class="two-col">
    <section class="panel"><h2>数据健康与盘中监控</h2>{dh_html}</section>
    <section class="panel"><h2>风控硬约束与实盘阶梯</h2>{lim_html}<div class="ladder">{rung_html}</div></section>
  </div>
  <footer>只做研究与纸面交易。Agent 永远看不到实盘密钥；真钱上不上、上多少，只能人来决定。</footer>
</div>
</body>
</html>"""


def write(desk: dict, path: str | Path) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render(desk), encoding="utf-8")


if __name__ == "__main__":
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("desk/desk_schema_example.json")
    dst = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("reports/dashboard.html")
    data = json.loads(src.read_text(encoding="utf-8")) if src.exists() else {}
    write(data, dst)
