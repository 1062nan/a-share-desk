"""desk/serve.py — Cloud Run 上的只读看板服务：只提供 reports/ 下的静态文件。"""
import os
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORTS = Path(os.environ.get("DESK_REPORTS", ROOT / "reports"))


class H(SimpleHTTPRequestHandler):
    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self.path = "/my_dashboard.html" if (REPORTS / "my_dashboard.html").exists() else "/dashboard.html"
        elif self.path in ("/my", "/my/", "/my.html"):
            self.path = "/my_dashboard.html"
        elif self.path in ("/paper", "/paper/"):
            self.path = "/dashboard.html"
        target = self.path.lstrip("/").split("?")[0]
        if not (REPORTS / target).exists():
            if self.path == "/dashboard.html":
                self.send_response(200); self.send_header("Content-Type", "text/html; charset=utf-8"); self.end_headers()
                self.wfile.write("<h3>还没有报告：等 desk-night 跑完一次。</h3>".encode()); return
            if self.path == "/my_dashboard.html":
                self.send_response(200); self.send_header("Content-Type", "text/html; charset=utf-8"); self.end_headers()
                self.wfile.write("<h3>尚未生成个人持仓盯盘看板：请先运行 uv run python -m desk.personal。</h3>".encode()); return
        return super().do_GET()

    def do_POST(self):
        self.send_error(405)


if __name__ == "__main__":
    REPORTS.mkdir(parents=True, exist_ok=True)
    port = int(os.environ.get("PORT", 8080))
    print(f"serving {REPORTS} on :{port}")
    ThreadingHTTPServer(("0.0.0.0", port), partial(H, directory=str(REPORTS))).serve_forever()
