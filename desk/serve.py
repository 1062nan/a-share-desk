"""desk/serve.py — 个人交互盯盘工作台 + 通用纸面研究台 Web 服务。

默认行为：
- 本地 / Google Cloud Shell：开启个人工作台写入（截图识别、文本导入、表格编辑、一键刷新）。
- Google Cloud Run（检测到 K_SERVICE）：默认关闭写入，仅提供只读看板与静态报告；可用 DESK_ENABLE_UI_WRITE 显式覆写。
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import html as html_lib
from http.cookies import SimpleCookie
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from typing import Any
from urllib.parse import parse_qs, quote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from desk import monitor, notify, personal, screenshot  # noqa: E402

REPORTS = Path(os.environ.get("DESK_REPORTS", ROOT / "reports"))
STATE = Path(os.environ.get("DESK_STATE", ROOT / "paper" / "state"))
DATA = Path(os.environ.get("DESK_DATA", ROOT / "data"))
MAX_BODY_BYTES = 25 * 1024 * 1024
AUTH_COOKIE_NAME = "ashare_desk_auth"
AUTH_COOKIE_MAX_AGE = 30 * 86400
AUTH_FAIL_WINDOW_SEC = 300
AUTH_FAIL_MAX = 10
_WRITE_LOCK = threading.Lock()


def ui_write_enabled() -> bool:
    raw = os.environ.get("DESK_ENABLE_UI_WRITE")
    if raw is not None and raw.strip() != "":
        return raw.strip().lower() in ("1", "true", "yes", "on")
    if os.environ.get("K_SERVICE"):
        return False
    return True


def _has_env_gemini_key() -> bool:
    return bool(os.environ.get("GEMINI_API_KEY", "").strip() or os.environ.get("GOOGLE_API_KEY", "").strip())


def _git_short_commit() -> str:
    env_sha = os.environ.get("DESK_GIT_COMMIT", "").strip()
    if env_sha:
        return env_sha
    try:
        out = subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            timeout=2,
        )
        return out.decode("utf-8", errors="ignore").strip()
    except Exception:  # noqa: BLE001
        return ""


def _auth_key(password: str) -> bytes:
    return hashlib.sha256(f"ashare-desk-session:{password}".encode("utf-8")).digest()


def _make_auth_token(password: str, now_ts: int | None = None) -> str:
    exp = int(now_ts if now_ts is not None else time.time()) + AUTH_COOKIE_MAX_AGE
    sig = hmac.new(_auth_key(password), f"v1:{exp}".encode("utf-8"), hashlib.sha256).hexdigest()
    return f"{exp}.{sig}"


def _verify_auth_token(token: str, password: str, now_ts: int | None = None) -> bool:
    if not token or not password or "." not in token:
        return False
    exp_s, sig = token.split(".", 1)
    if not exp_s.isdigit():
        return False
    exp = int(exp_s)
    now_i = int(now_ts if now_ts is not None else time.time())
    if exp <= now_i:
        return False
    expected = hmac.new(_auth_key(password), f"v1:{exp}".encode("utf-8"), hashlib.sha256).hexdigest()
    return hmac.compare_digest(sig, expected)


def _safe_next_path(raw: str) -> str:
    s = str(raw or "").strip()
    if not s.startswith("/") or s.startswith("//") or "\r" in s or "\n" in s:
        return "/"
    return s


def _render_login_html(next_path: str = "/", error: str = "") -> str:
    safe_next = html_lib.escape(_safe_next_path(next_path), quote=True)
    err_block = (
        f'<div class="err">{html_lib.escape(error)}</div>'
        if error
        else ""
    )
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>登录 — A 股个人交易台</title>
<style>
:root {{ --bg:#0d1117; --panel:#141a23; --border:#242d3c; --text:#e6edf5; --muted:#8b95a7; --accent:#3b82f6; --err:#ff8589; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; min-height:100vh; display:flex; align-items:center; justify-content:center; padding:16px;
  background:var(--bg); color:var(--text); font:14px/1.5 -apple-system,BlinkMacSystemFont,"PingFang SC","Microsoft YaHei",sans-serif; }}
.card {{ width:100%; max-width:360px; background:var(--panel); border:1px solid var(--border); border-radius:12px; padding:24px; }}
h1 {{ margin:0 0 6px; font-size:18px; }}
p {{ margin:0 0 18px; color:var(--muted); font-size:12px; }}
label {{ display:block; font-size:12px; color:var(--muted); margin-bottom:6px; }}
input[type=password] {{ width:100%; padding:10px 12px; border-radius:8px; border:1px solid var(--border);
  background:#0f141b; color:var(--text); font-size:14px; outline:none; }}
input[type=password]:focus {{ border-color:var(--accent); }}
button {{ width:100%; margin-top:14px; padding:10px; border:none; border-radius:8px;
  background:var(--accent); color:#fff; font-size:14px; font-weight:600; cursor:pointer; }}
button:hover {{ filter:brightness(1.08); }}
.err {{ margin-bottom:12px; padding:8px 10px; border-radius:6px; border:1px solid rgba(229,72,77,.6);
  background:rgba(229,72,77,.14); color:var(--err); font-size:12px; }}
</style>
</head>
<body>
  <form class="card" method="post" action="/login">
    <h1>🔒 A 股个人交易台</h1>
    <p>请输入访问密码（验证后 30 天内免登录，手机与电脑均可直接收藏访问）。</p>
    {err_block}
    <input type="hidden" name="next" value="{safe_next}">
    <label for="pw">访问密码</label>
    <input id="pw" name="password" type="password" autocomplete="current-password" autofocus required placeholder="输入密码">
    <button type="submit">进入交易台</button>
  </form>
</body>
</html>"""


class DeskServer(ThreadingHTTPServer):
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        RequestHandlerClass: type[DeskHandler],
        *,
        reports_dir: Path,
        state_dir: Path,
        data_dir: Path,
        write_enabled: bool,
        live: bool = True,
        access_password: str = "",
    ):
        self.reports_dir = Path(reports_dir)
        self.state_dir = Path(state_dir)
        self.data_dir = Path(data_dir)
        self.write_enabled = bool(write_enabled)
        self.live = bool(live)
        self.access_password = str(access_password or "").strip()
        self._auth_fails: dict[str, list[float]] = {}
        self._auth_lock = threading.Lock()
        super().__init__(server_address, RequestHandlerClass)


class DeskHandler(SimpleHTTPRequestHandler):
    server: DeskServer  # type: ignore[assignment]

    def __init__(self, *args: Any, **kwargs: Any):
        self._no_store = False
        super().__init__(*args, **kwargs)

    def end_headers(self) -> None:
        if getattr(self, "_no_store", False):
            self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def guess_type(self, path: str) -> str:
        ctype = super().guess_type(path)
        if ctype in ("text/html", "application/json", "text/plain", "text/markdown"):
            return f"{ctype}; charset=utf-8"
        return ctype

    def _send_html(self, html_str: str, status: int = 200) -> None:
        body = html_str.encode("utf-8")
        self._no_store = True
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, obj: dict[str, Any], status: int = 200) -> None:
        body = json.dumps(obj, ensure_ascii=False, default=str).encode("utf-8")
        self._no_store = True
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict[str, Any]:
        raw_len = self.headers.get("Content-Length")
        if not raw_len:
            return {}
        try:
            length = int(raw_len)
        except ValueError as e:
            raise ValueError("非法的 Content-Length") from e
        if length < 0:
            raise ValueError("非法的 Content-Length")
        if length > MAX_BODY_BYTES:
            raise OverflowError("请求体超过 25 MB 限制")
        raw = self.rfile.read(length) if length else b"{}"
        try:
            data = json.loads(raw.decode("utf-8"))
        except Exception as e:  # noqa: BLE001
            raise ValueError(f"JSON 解析失败：{e}") from e
        if not isinstance(data, dict):
            raise ValueError("请求体必须是 JSON 对象")
        return data

    def _load_existing_cfg(self) -> dict[str, Any] | None:
        cfg_path = self.server.state_dir / "my_desk.json"
        if not cfg_path.exists():
            return None
        try:
            return json.loads(cfg_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            return None

    def _serve_report_file(self, filename: str) -> None:
        self.path = "/" + filename.lstrip("/")
        if self.path in ("/my_dashboard.html", "/index.html"):
            self._no_store = True
        super().do_GET()

    def _upgrade_report_plan(self, rep: dict[str, Any]) -> dict[str, Any]:
        if isinstance(rep, dict) and "account" in rep and "holdings" in rep:
            lim = personal.parse_limits(rep.get("limits"))
            needs_upgrade = not (rep.get("next_day_plan") or {}).get("headline")
            if not needs_upgrade:
                hlist = rep.get("holdings") or []
                if any(isinstance(h, dict) and "hard_stop" not in h for h in hlist):
                    needs_upgrade = True
            wlist = rep.get("watchlist") or []
            has_stale_cap = (not lim.block_buy_at_max_positions) and (
                any(isinstance(w, dict) and "target cap" in str(w.get("sizing_reason") or "") for w in wlist)
                or any(isinstance(a, dict) and "持仓超上限" in str(a.get("action") or "") for a in ((rep.get("next_day_plan") or {}).get("actions") or []))
            )
            if needs_upgrade or has_stale_cap:
                upgraded = dict(rep)
                if has_stale_cap:
                    acc = upgraded.get("account") or {}
                    eq = float(acc.get("equity") or 0.0)
                    cash = float(acc.get("cash") or 0.0)
                    eq_floor = float(acc.get("equity_floor") or 0.0)
                    new_watch = []
                    for w in wlist:
                        if isinstance(w, dict) and "target cap" in str(w.get("sizing_reason") or ""):
                            nw = dict(w)
                            stop_px = float(nw.get("init_stop") or nw.get("stop_2atr") or 0.0)
                            target_px = float(nw.get("target_2r") or nw.get("target_1_5r") or 0.0)
                            pre_px = nw.get("preclose")
                            qty, reason = personal.size_personal_buy(
                                code=str(nw.get("code") or ""),
                                entry=round(float(nw.get("last") or 0.0), 2),
                                stop=stop_px,
                                target=target_px,
                                equity=eq,
                                cash=cash,
                                equity_floor=eq_floor,
                                open_positions=len(upgraded.get("holdings") or []),
                                limits=lim,
                                name=str(nw.get("name") or ""),
                                prev_close=float(pre_px) if pre_px is not None else None,
                                risk_scale=float(nw.get("risk_scale") or 1.0),
                            )
                            nw["sizing_qty"] = qty
                            nw["sizing_decision"] = "APPROVED" if qty > 0 else "REJECTED"
                            nw["sizing_reason"] = reason
                            new_watch.append(nw)
                        else:
                            new_watch.append(w)
                    upgraded["watchlist"] = new_watch
                for_date = str(upgraded.get("next_trade_date") or (upgraded.get("next_day_plan") or {}).get("for_date") or "")
                upgraded["next_day_plan"] = personal.build_next_day_plan(
                    upgraded,
                    lim,
                    for_date,
                )
                return upgraded
        return rep

    def _serve_personal_dashboard(self) -> bool:
        rep_json = self.server.reports_dir / "my_desk.json"
        if rep_json.exists():
            try:
                rep = json.loads(rep_json.read_text(encoding="utf-8"))
                if isinstance(rep, dict) and "account" in rep and "next_day_plan" in rep:
                    self._send_html(personal.render_html(self._upgrade_report_plan(rep)))
                    return True
            except Exception:  # noqa: BLE001
                pass
        if (self.server.reports_dir / "my_dashboard.html").exists():
            self._serve_report_file("my_dashboard.html")
            return True
        return False

    def _client_ip(self) -> str:
        xff = self.headers.get("X-Forwarded-For", "").strip()
        if xff:
            return xff.split(",", 1)[0].strip() or "unknown"
        return str(self.client_address[0]) if self.client_address else "unknown"

    def _is_https(self) -> bool:
        return self.headers.get("X-Forwarded-Proto", "").strip().lower() == "https" or bool(os.environ.get("K_SERVICE"))

    def _cookie_header(self, value: str, max_age: int) -> str:
        parts = [f"{AUTH_COOKIE_NAME}={value}", "Path=/", f"Max-Age={max_age}", "HttpOnly", "SameSite=Lax"]
        if self._is_https():
            parts.append("Secure")
        return "; ".join(parts)

    def _is_authenticated(self) -> bool:
        pw = self.server.access_password
        if not pw:
            return True
        raw_cookie = self.headers.get("Cookie", "")
        if not raw_cookie:
            return False
        jar = SimpleCookie()
        try:
            jar.load(raw_cookie)
        except Exception:  # noqa: BLE001
            return False
        morsel = jar.get(AUTH_COOKIE_NAME)
        return bool(morsel and _verify_auth_token(morsel.value, pw))

    def _send_redirect(self, location: str, status: int = 302, extra_headers: list[tuple[str, str]] | None = None) -> None:
        self._no_store = True
        self.send_response(status)
        self.send_header("Location", location)
        for hk, hv in extra_headers or []:
            self.send_header(hk, hv)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def _check_rate_limited(self, ip: str) -> bool:
        now_m = time.monotonic()
        with self.server._auth_lock:
            hist = [ts for ts in self.server._auth_fails.get(ip, []) if now_m - ts < AUTH_FAIL_WINDOW_SEC]
            self.server._auth_fails[ip] = hist
            return len(hist) >= AUTH_FAIL_MAX

    def _record_auth_fail(self, ip: str) -> None:
        now_m = time.monotonic()
        with self.server._auth_lock:
            hist = [ts for ts in self.server._auth_fails.get(ip, []) if now_m - ts < AUTH_FAIL_WINDOW_SEC]
            hist.append(now_m)
            self.server._auth_fails[ip] = hist

    def _clear_auth_fails(self, ip: str) -> None:
        with self.server._auth_lock:
            self.server._auth_fails.pop(ip, None)

    def _handle_login_post(self) -> None:
        if not self.server.access_password:
            self._send_redirect("/", status=303)
            return
        ip = self._client_ip()
        ctype = (self.headers.get("Content-Type") or "").lower()
        is_json = "application/json" in ctype
        if self._check_rate_limited(ip):
            msg = "登录尝试过于频繁，请 5 分钟后再试"
            if is_json:
                self._send_json({"ok": False, "error": msg}, status=429)
            else:
                self._send_html(_render_login_html("/", error=msg), status=429)
            return

        raw_len = self.headers.get("Content-Length") or "0"
        try:
            length = int(raw_len)
        except ValueError:
            length = -1
        if length < 0 or length > 4096:
            msg = "请求体无效"
            if is_json:
                self._send_json({"ok": False, "error": msg}, status=400)
            else:
                self._send_html(_render_login_html("/", error=msg), status=400)
            return

        raw_body = self.rfile.read(length).decode("utf-8", errors="ignore") if length else ""
        pw = ""
        nxt = "/"
        if is_json:
            try:
                obj = json.loads(raw_body or "{}")
                if isinstance(obj, dict):
                    pw = str(obj.get("password") or "")
                    nxt = _safe_next_path(str(obj.get("next") or "/"))
            except Exception:  # noqa: BLE001
                pw = ""
        else:
            form = parse_qs(raw_body, keep_blank_values=True)
            pw = (form.get("password") or [""])[0]
            nxt = _safe_next_path((form.get("next") or ["/"])[0])

        if hmac.compare_digest(pw.encode("utf-8"), self.server.access_password.encode("utf-8")):
            self._clear_auth_fails(ip)
            tok = _make_auth_token(self.server.access_password)
            sc = self._cookie_header(tok, AUTH_COOKIE_MAX_AGE)
            if is_json:
                body = json.dumps({"ok": True, "redirect": nxt}, ensure_ascii=False).encode("utf-8")
                self._no_store = True
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Set-Cookie", sc)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self._send_redirect(nxt, status=303, extra_headers=[("Set-Cookie", sc)])
            return

        self._record_auth_fail(ip)
        err_msg = "密码不正确，请重试"
        if is_json:
            self._send_json({"ok": False, "error": err_msg}, status=401)
        else:
            self._send_html(_render_login_html(nxt, error=err_msg), status=401)

    def do_GET(self) -> None:
        parsed = urlsplit(self.path)
        path = parsed.path
        reports_dir = self.server.reports_dir
        write_ok = self.server.write_enabled

        if path == "/healthz":
            self._send_json({"ok": True})
            return

        if path == "/login":
            qs = parse_qs(parsed.query)
            nxt = _safe_next_path((qs.get("next") or ["/"])[0])
            if not self.server.access_password or self._is_authenticated():
                self._send_redirect(nxt, status=302)
                return
            self._send_html(_render_login_html(nxt))
            return

        if path == "/logout":
            target = "/login" if self.server.access_password else "/"
            self._send_redirect(target, status=303, extra_headers=[("Set-Cookie", self._cookie_header("", 0))])
            return

        if not self._is_authenticated():
            if path.startswith("/api/"):
                self._send_json({"ok": False, "error": "请先登录交易台"}, status=401)
            else:
                self._send_redirect(f"/login?next={quote(self.path, safe='/?=&')}", status=302)
            return

        if path == "/api/personal/state":
            cfg = self._load_existing_cfg() if write_ok else None
            plan_md_path = reports_dir / "my_action_plan.md"
            plan_md = plan_md_path.read_text(encoding="utf-8") if (write_ok and plan_md_path.exists()) else ""
            vision_model = (
                os.environ.get("GEMINI_VISION_MODEL", "").strip()
                or os.environ.get("GEMINI_MODEL", "").strip()
                or screenshot.DEFAULT_VISION_MODEL
            )
            has_wh = bool(
                ((cfg or {}).get("notify") or {}).get("wecom_webhook")
                or os.environ.get("WECOM_WEBHOOK_URL", "").strip()
            )
            mon_last_push: dict[str, Any] = {}
            mon_last_run_at = ""
            if write_ok:
                mst_path = self.server.state_dir / "monitor_state.json"
                if mst_path.exists():
                    try:
                        mst = json.loads(mst_path.read_text(encoding="utf-8"))
                        if isinstance(mst, dict):
                            if isinstance(mst.get("last_push_by_category"), dict):
                                mon_last_push = dict(mst["last_push_by_category"])
                            mon_last_run_at = str(mst.get("last_run_at") or "")
                    except Exception:  # noqa: BLE001
                        mon_last_push = {}
                        mon_last_run_at = ""
            self._send_json({
                "ok": True,
                "auth_enabled": bool(self.server.access_password),
                "ui_write_enabled": write_ok,
                "has_config": (self.server.state_dir / "my_desk.json").exists(),
                "has_dashboard": (reports_dir / "my_desk.json").exists() or (reports_dir / "my_dashboard.html").exists(),
                "has_env_gemini_key": _has_env_gemini_key(),
                "has_wecom_webhook": has_wh,
                "git_commit": _git_short_commit(),
                "vision_model": vision_model,
                "monitor_config": monitor.parse_monitor_config((cfg or {}).get("monitor")) if write_ok else None,
                "monitor_last_push": mon_last_push,
                "monitor_last_run_at": mon_last_run_at,
                "config": cfg,
                "action_plan_md": plan_md,
            })
            return

        if path == "/api/personal/resolve":
            qs = parse_qs(parsed.query)
            q = (qs.get("q") or [""])[0].strip()
            if not q:
                self._send_json({"ok": False, "error": "缺少查询参数 q"}, status=400)
                return
            try:
                item = screenshot.resolve_query(
                    q,
                    existing_cfg=self._load_existing_cfg(),
                    data_dir=self.server.data_dir,
                    allow_online=self.server.live,
                )
                self._send_json({"ok": True, "item": item})
            except Exception as e:  # noqa: BLE001
                self._send_json({"ok": False, "error": str(e)}, status=500)
            return

        if path in ("/setup", "/import"):
            if not write_ok:
                self._send_html("<h3>当前为只读模式，不允许在网页导入或修改配置。</h3>", status=403)
                return
            self._send_html(personal.render_setup_html(has_env_key=_has_env_gemini_key()))
            return

        if path in ("/", "/index.html"):
            self._no_store = True
            if self._serve_personal_dashboard():
                return
            if write_ok:
                self._send_html(personal.render_setup_html(has_env_key=_has_env_gemini_key()))
                return
            if (reports_dir / "dashboard.html").exists():
                self._serve_report_file("dashboard.html")
                return
            self._send_html("<h3>还没有报告：等 desk-night 跑完一次，或启用本地个人配置。</h3>")
            return

        if path in ("/my", "/my/", "/my.html"):
            self._no_store = True
            if self._serve_personal_dashboard():
                return
            if write_ok:
                self._send_html(personal.render_setup_html(has_env_key=_has_env_gemini_key()))
                return
            self._send_html("<h3>尚未生成个人持仓盯盘看板：请先运行 uv run python -m desk.personal。</h3>")
            return

        if path in ("/paper", "/paper/"):
            if (reports_dir / "dashboard.html").exists():
                self._serve_report_file("dashboard.html")
                return
            self._send_html("<h3>还没有报告：等 desk-night 跑完一次。</h3>")
            return

        if path == "/my_dashboard.html":
            self._no_store = True
            if self._serve_personal_dashboard():
                return
            if write_ok:
                self._send_html(personal.render_setup_html(has_env_key=_has_env_gemini_key()))
            else:
                self._send_html("<h3>尚未生成个人持仓盯盘看板：请先运行 uv run python -m desk.personal。</h3>")
            return

        if path == "/dashboard.html" and not (reports_dir / "dashboard.html").exists():
            self._send_html("<h3>还没有报告：等 desk-night 跑完一次。</h3>")
            return

        super().do_GET()

    def do_POST(self) -> None:
        path = urlsplit(self.path).path
        if path == "/login":
            self._handle_login_post()
            return
        if path == "/logout":
            target = "/login" if self.server.access_password else "/"
            self._send_redirect(target, status=303, extra_headers=[("Set-Cookie", self._cookie_header("", 0))])
            return
        if not path.startswith("/api/personal/"):
            self.send_error(405)
            return
        if not self._is_authenticated():
            self._send_json({"ok": False, "error": "请先登录交易台"}, status=401)
            return
        if not self.server.write_enabled:
            self._send_json({"ok": False, "error": "只读模式已禁用网页修改（请设置 DESK_ENABLE_UI_WRITE=1）"}, status=403)
            return

        try:
            body = self._read_json_body()
        except OverflowError as e:
            self._send_json({"ok": False, "error": str(e)}, status=413)
            return
        except ValueError as e:
            self._send_json({"ok": False, "error": str(e)}, status=400)
            return

        try:
            if path == "/api/personal/parse-screenshot":
                raw_imgs = body.get("images") or []
                if not isinstance(raw_imgs, list) or not raw_imgs:
                    raise ValueError("请求体中缺少 images 图片列表")
                decoded: list[tuple[bytes, str, str]] = []
                for idx, item in enumerate(raw_imgs, 1):
                    if not isinstance(item, dict):
                        raise ValueError(f"第 {idx} 张图片格式不正确")
                    b64 = str(item.get("data_base64") or "").strip()
                    if "," in b64 and b64.startswith("data:"):
                        b64 = b64.split(",", 1)[1]
                    try:
                        img_bytes = base64.b64decode(b64, validate=True)
                    except Exception as e:  # noqa: BLE001
                        raise ValueError(f"第 {idx} 张图片 Base64 解码失败") from e
                    mime = str(item.get("mime_type") or "image/png")
                    fname = str(item.get("name") or f"screenshot-{idx}.png")
                    decoded.append((img_bytes, mime, fname))
                api_key = self.headers.get("X-Gemini-Api-Key") or str(body.get("api_key") or "")
                mode = str(body.get("mode") or "replace")
                if mode not in ("replace", "merge"):
                    mode = "replace"
                res = screenshot.parse_screenshots_gemini(
                    decoded,
                    api_key=api_key,
                    model=str(body.get("model") or ""),
                    existing_cfg=self._load_existing_cfg(),
                    data_dir=self.server.data_dir,
                    live=self.server.live,
                    merge_mode=mode,
                )
                self._send_json(res)
                return

            if path == "/api/personal/parse-text":
                mode = str(body.get("mode") or "replace")
                if mode not in ("replace", "merge"):
                    mode = "replace"
                res = screenshot.parse_holdings_text(
                    str(body.get("text") or ""),
                    existing_cfg=self._load_existing_cfg(),
                    data_dir=self.server.data_dir,
                    live=self.server.live,
                    merge_mode=mode,
                )
                self._send_json(res)
                return

            if path == "/api/personal/save":
                cfg = body.get("config") if isinstance(body.get("config"), dict) else body
                raw_sn = body.get("send_notify")
                send_notify = bool(raw_sn) if raw_sn is not None else None
                with _WRITE_LOCK:
                    saved = personal.save_and_rebuild_personal(
                        cfg,
                        state_dir=self.server.state_dir,
                        data_dir=self.server.data_dir,
                        reports_dir=self.server.reports_dir,
                        refresh_history=bool(body.get("refresh_history", False)),
                        reset_baseline=bool(body.get("reset_baseline", False)),
                        live=self.server.live,
                        send_notify=send_notify,
                    )
                rep = saved["report"]
                self._send_json({
                    "ok": True,
                    "account": rep["account"],
                    "next_day_plan": rep["next_day_plan"],
                    "fetch": saved["fetch"],
                    "notify": saved.get("notify"),
                    "redirect": "/my",
                })
                return

            if path == "/api/personal/refresh":
                cfg = self._load_existing_cfg()
                if not cfg:
                    raise ValueError("尚未保存任何个人持仓配置，请先上传截图或填写持仓。")
                raw_sn = body.get("send_notify")
                send_notify = bool(raw_sn) if raw_sn is not None else None
                with _WRITE_LOCK:
                    saved = personal.save_and_rebuild_personal(
                        cfg,
                        state_dir=self.server.state_dir,
                        data_dir=self.server.data_dir,
                        reports_dir=self.server.reports_dir,
                        refresh_history=bool(body.get("refresh_history", False)),
                        reset_baseline=False,
                        live=self.server.live,
                        send_notify=send_notify,
                        refresh_fundamentals=bool(self.server.live),
                    )
                rep = saved["report"]
                self._send_json({
                    "ok": True,
                    "account": rep["account"],
                    "next_day_plan": rep["next_day_plan"],
                    "fetch": saved["fetch"],
                    "notify": saved.get("notify"),
                    "redirect": "/my",
                })
                return

            if path == "/api/personal/notify":
                cfg = self._load_existing_cfg()
                wh = str(body.get("wecom_webhook") or ((cfg or {}).get("notify") or {}).get("wecom_webhook") or "").strip()
                rep_json = self.server.reports_dir / "my_desk.json"
                if rep_json.exists():
                    rep = self._upgrade_report_plan(json.loads(rep_json.read_text(encoding="utf-8")))
                elif cfg:
                    rep = personal.analyze_personal(cfg, data_dir=self.server.data_dir, state_dir=self.server.state_dir, live=self.server.live)
                else:
                    raise ValueError("尚未初始化个人持仓，无法生成操作指导。")
                out = notify.push_personal_plan(rep, webhook_url=wh)
                self._send_json(out)
                return

            if path == "/api/personal/monitor":
                with _WRITE_LOCK:
                    out = monitor.run_monitor_cycle(
                        state_dir=self.server.state_dir,
                        data_dir=self.server.data_dir,
                        reports_dir=self.server.reports_dir,
                        force=bool(body.get("force", True)),
                        push=bool(body.get("push", True)),
                        live=self.server.live,
                        webhook_override=str(body.get("wecom_webhook") or ""),
                    )
                self._send_json(out)
                return

            if path == "/api/personal/refresh-fundamentals":
                cfg = self._load_existing_cfg()
                if not cfg:
                    raise ValueError("尚未保存任何个人持仓配置，请先上传截图或填写持仓。")
                from desk import fundamentals as fund_mod
                api_key = self.headers.get("X-Gemini-Api-Key") or str(body.get("api_key") or "")
                use_ai = bool(body.get("use_ai", True))
                with _WRITE_LOCK:
                    snap = fund_mod.refresh_fundamentals_cache(
                        cfg,
                        state_dir=self.server.state_dir,
                        api_key=api_key,
                        use_ai=use_ai,
                    )
                    personal.save_and_rebuild_personal(
                        cfg,
                        state_dir=self.server.state_dir,
                        data_dir=self.server.data_dir,
                        reports_dir=self.server.reports_dir,
                        refresh_history=False,
                        reset_baseline=False,
                        live=self.server.live,
                        send_notify=False,
                        refresh_fundamentals=False,
                    )
                self._send_json({
                    "ok": True,
                    "updated_at": snap.get("updated_at"),
                    "ai_used": bool(snap.get("ai_used", False)),
                    "stocks_count": len(snap.get("stocks") or {}),
                    "broken_count": len(snap.get("broken_codes") or []),
                })
                return

            self.send_error(404)
        except ValueError as e:
            self._send_json({"ok": False, "error": str(e)}, status=400)
        except Exception as e:  # noqa: BLE001
            self._send_json({"ok": False, "error": f"服务端处理失败：{type(e).__name__}: {str(e)[:200]}"}, status=500)


def create_server(
    host: str = "0.0.0.0",
    port: int = 8080,
    reports_dir: Path | None = None,
    state_dir: Path | None = None,
    data_dir: Path | None = None,
    write_enabled: bool | None = None,
    live: bool = True,
    access_password: str | None = None,
) -> DeskServer:
    rep = Path(reports_dir) if reports_dir is not None else REPORTS
    st = Path(state_dir) if state_dir is not None else STATE
    dt = Path(data_dir) if data_dir is not None else DATA
    rep.mkdir(parents=True, exist_ok=True)
    w_ok = ui_write_enabled() if write_enabled is None else bool(write_enabled)
    pw = os.environ.get("DESK_ACCESS_PASSWORD", "").strip() if access_password is None else str(access_password).strip()

    class _BoundHandler(DeskHandler):
        def __init__(self, *args: Any, **kwargs: Any):
            super().__init__(*args, directory=str(rep), **kwargs)

    return DeskServer(
        (host, port),
        _BoundHandler,
        reports_dir=rep,
        state_dir=st,
        data_dir=dt,
        write_enabled=w_ok,
        live=live,
        access_password=pw,
    )


def start_monitor_thread(srv: DeskServer) -> threading.Thread:
    """后台按配置间隔每 X 分钟执行盘中行情与新闻监控（仅在启用写入的主进程中运行）。"""
    def _loop() -> None:
        last_tick = 0.0
        time.sleep(5)
        while True:
            try:
                cfg_path = srv.state_dir / "my_desk.json"
                if cfg_path.exists():
                    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
                    m_cfg = monitor.parse_monitor_config(cfg.get("monitor"))
                    if m_cfg["enabled"]:
                        now_mono = time.monotonic()
                        poll_candidates = [
                            m_cfg["interval_minutes"],
                            *[
                                v
                                for v in (
                                    m_cfg.get("action_interval_minutes", 0),
                                    m_cfg.get("anomaly_interval_minutes", 0),
                                    m_cfg.get("news_interval_minutes", 0),
                                )
                                if v > 0
                            ],
                        ]
                        poll_min = max(1, min(poll_candidates))
                        if last_tick == 0.0 or (now_mono - last_tick) >= poll_min * 60:
                            last_tick = now_mono
                            res = monitor.run_monitor_cycle(
                                state_dir=srv.state_dir,
                                data_dir=srv.data_dir,
                                reports_dir=srv.reports_dir,
                                force=False,
                                push=True,
                                live=srv.live,
                            )
                            if not res.get("skipped"):
                                print(
                                    f"[monitor] alerts={len(res.get('alerts') or [])} "
                                    f"new_news={res.get('new_news_count', 0)} notify={res.get('notify')}",
                                    flush=True,
                                )
            except Exception as exc:  # noqa: BLE001
                print(f"[monitor] loop error: {type(exc).__name__}: {str(exc)[:180]}", flush=True)
            time.sleep(10)

    th = threading.Thread(target=_loop, name="ashare-desk-monitor", daemon=True)
    th.start()
    return th


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8080))
    srv = create_server(host="0.0.0.0", port=port)
    if srv.write_enabled and (not os.environ.get("K_SERVICE") or os.environ.get("DESK_ENABLE_BG_MONITOR") == "1"):
        start_monitor_thread(srv)
    print(f"serving {srv.reports_dir} on :{port} (ui_write={srv.write_enabled})", flush=True)
    srv.serve_forever()
