"""desk/serve.py — 个人交互盯盘工作台 + 通用纸面研究台 Web 服务。

默认行为：
- 本地 / Google Cloud Shell：开启个人工作台写入（截图识别、文本导入、表格编辑、一键刷新）。
- Google Cloud Run（检测到 K_SERVICE）：默认关闭写入，仅提供只读看板与静态报告；可用 DESK_ENABLE_UI_WRITE 显式覆写。
"""
from __future__ import annotations

import base64
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from typing import Any
from urllib.parse import parse_qs, urlsplit

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from desk import monitor, notify, personal, screenshot  # noqa: E402

REPORTS = Path(os.environ.get("DESK_REPORTS", ROOT / "reports"))
STATE = Path(os.environ.get("DESK_STATE", ROOT / "paper" / "state"))
DATA = Path(os.environ.get("DESK_DATA", ROOT / "data"))
MAX_BODY_BYTES = 25 * 1024 * 1024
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
    ):
        self.reports_dir = Path(reports_dir)
        self.state_dir = Path(state_dir)
        self.data_dir = Path(data_dir)
        self.write_enabled = bool(write_enabled)
        self.live = bool(live)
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

    def do_GET(self) -> None:
        parsed = urlsplit(self.path)
        path = parsed.path
        reports_dir = self.server.reports_dir
        write_ok = self.server.write_enabled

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
            self._send_json({
                "ok": True,
                "ui_write_enabled": write_ok,
                "has_config": (self.server.state_dir / "my_desk.json").exists(),
                "has_dashboard": (reports_dir / "my_dashboard.html").exists(),
                "has_env_gemini_key": _has_env_gemini_key(),
                "has_wecom_webhook": has_wh,
                "git_commit": _git_short_commit(),
                "vision_model": vision_model,
                "monitor_config": monitor.parse_monitor_config((cfg or {}).get("monitor")) if write_ok else None,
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
            if (reports_dir / "my_dashboard.html").exists():
                self._serve_report_file("my_dashboard.html")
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
            if (reports_dir / "my_dashboard.html").exists():
                self._serve_report_file("my_dashboard.html")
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
            if not (reports_dir / "my_dashboard.html").exists():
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
        if not path.startswith("/api/personal/"):
            self.send_error(405)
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
                    rep = json.loads(rep_json.read_text(encoding="utf-8"))
                elif cfg:
                    rep = personal.analyze_personal(cfg, data_dir=self.server.data_dir, live=self.server.live)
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
) -> DeskServer:
    rep = Path(reports_dir) if reports_dir is not None else REPORTS
    st = Path(state_dir) if state_dir is not None else STATE
    dt = Path(data_dir) if data_dir is not None else DATA
    rep.mkdir(parents=True, exist_ok=True)
    w_ok = ui_write_enabled() if write_enabled is None else bool(write_enabled)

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
                        if last_tick == 0.0 or (now_mono - last_tick) >= m_cfg["interval_minutes"] * 60:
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
