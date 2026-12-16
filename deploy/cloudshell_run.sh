#!/usr/bin/env bash
# Google Cloud Shell 零账单交互交易台 + GitHub 自动热更新守护脚本
# 特点：
# 1. 默认开启 AUTO_UPDATE=1（每 30 秒自动检测 GitHub origin/main 新提交，拉取并热重启 8080 端口，无需手工执行命令）
# 2. 默认开启 MODE=personal（无需手写 JSON，打开 Web Preview 8080 即可上传/Ctrl+V 粘贴同花顺截图或配置企微推送）
# 3. 可选设 INSTALL_AUTOSTART=1：写入受保护的 ~/.bashrc 钩子，每次 Cloud Shell 休眠重连后自动拉起 8080 后台服务
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
if ! command -v uv >/dev/null 2>&1; then
  echo "[1/5] 安装 uv ..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
fi

mkdir -p paper/state reports
PORT="${PORT:-8080}"
AUTO_UPDATE="${AUTO_UPDATE:-1}"
UPDATE_INTERVAL="${UPDATE_INTERVAL:-30}"
INSTALL_AUTOSTART="${INSTALL_AUTOSTART:-0}"
PIDFILE="$ROOT/paper/state/cloudshell.pid"
LOGFILE="$ROOT/reports/cloudshell.log"

_file_hash() {
  if [[ -f "$1" ]]; then sha256sum "$1" | awk '{print $1}'; fi
}

if [[ "$INSTALL_AUTOSTART" == "1" ]]; then
  touch "$HOME/.bashrc"
  if ! grep -q "# a-share-desk-autostart" "$HOME/.bashrc" 2>/dev/null; then
    cat <<EOF >> "$HOME/.bashrc"

# a-share-desk-autostart
if [[ -n "\${CLOUD_SHELL:-}" && -f "$ROOT/deploy/cloudshell_run.sh" ]]; then
  if ! { [[ -f "$PIDFILE" ]] && kill -0 "\$(cat "$PIDFILE" 2>/dev/null)" 2>/dev/null; }; then
    nohup bash "$ROOT/deploy/cloudshell_run.sh" >> "$LOGFILE" 2>&1 &
  fi
fi
EOF
    echo "[autostart] 已写入 Cloud Shell 开机自启钩子到 ~/.bashrc（后续休眠重连后将自动拉起 :${PORT}）。"
  else
    echo "[autostart] ~/.bashrc 已包含自启钩子。"
  fi
fi

# 清理先前残留的监督器/服务进程，避免热重启端口冲突
if [[ -f "$PIDFILE" ]]; then
  OLD_PID="$(cat "$PIDFILE" 2>/dev/null || true)"
  if [[ -n "$OLD_PID" && "$OLD_PID" != "$$" ]] && kill -0 "$OLD_PID" 2>/dev/null; then
    kill "$OLD_PID" 2>/dev/null || true
    for _ in $(seq 1 15); do
      kill -0 "$OLD_PID" 2>/dev/null || break
      sleep 0.2
    done
  fi
  rm -f "$PIDFILE"
fi
if command -v pkill >/dev/null 2>&1; then
  pkill -f "python.*desk/serve\.py" 2>/dev/null || true
  sleep 0.5
fi

# 启动前先同步一次最新 GitHub 代码（仅在已跟踪文件干净时生效，私有 paper/ 与 reports/ 绝不受影响）
if [[ "$AUTO_UPDATE" == "1" ]] && git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  if git diff --quiet && git diff --cached --quiet; then
    git fetch -q origin main 2>/dev/null || true
    CUR_SHA="$(git rev-parse HEAD 2>/dev/null || true)"
    REM_SHA="$(git rev-parse origin/main 2>/dev/null || true)"
    if [[ -n "$CUR_SHA" && -n "$REM_SHA" && "$CUR_SHA" != "$REM_SHA" ]]; then
      OLD_SELF="$(_file_hash deploy/cloudshell_run.sh)"
      echo "[auto-update] 发现 GitHub 新提交 (${CUR_SHA:0:7} -> ${REM_SHA:0:7})，自动更新中..."
      git pull --ff-only origin main
      NEW_SELF="$(_file_hash deploy/cloudshell_run.sh)"
      if [[ "$OLD_SELF" != "$NEW_SELF" ]]; then
        exec bash "$ROOT/deploy/cloudshell_run.sh"
      fi
    fi
  fi
fi

echo "[2/5] 同步 Python 3.12 依赖 ..."
uv python install 3.12 >/dev/null 2>&1 || true
uv sync --frozen --no-dev

MODE="${MODE:-personal}"
if [[ "$MODE" == "auto" ]]; then
  MODE="personal"
fi

if [[ "$MODE" == "personal" ]]; then
  if [[ -f paper/state/my_desk.json ]]; then
    echo "[3/5] 检测到已有个人持仓配置 paper/state/my_desk.json ..."
    MY_CODES="$(uv run python -c 'import json; c=json.load(open("paper/state/my_desk.json")); print(",".join(sorted({str(x["code"]).zfill(6) for x in (c.get("holdings") or [])+(c.get("watchlist") or []) if x.get("code")})))')"
    NEED_FETCH="$(uv run python -c 'import json,os; c=json.load(open("paper/state/my_desk.json")); codes={str(x["code"]).zfill(6) for x in (c.get("holdings") or [])+(c.get("watchlist") or []) if x.get("code")}; ok=os.path.exists("data/calendar.csv") and os.path.exists("data/bench_000300.csv") and os.path.exists("data/bench_399006.csv") and os.path.exists("data/bench_000688.csv") and os.path.exists("data/bench_000905.csv") and all(os.path.exists(f"data/daily/{k}.csv") for k in codes); print("0" if ok else "1")')"
    if [[ "$NEED_FETCH" == "1" || "${REFRESH_DATA:-0}" == "1" ]]; then
      if [[ -n "$MY_CODES" ]]; then
        echo "  -> 拉取聚焦个股与四大指数（${MY_CODES}，约 5-15 秒）..."
        uv run python data/fetch.py --codes "$MY_CODES" --start 2020-01-01 --workers 4
      else
        uv run python data/fetch.py --benchmarks-only
      fi
    else
      echo "  -> 复用已有聚焦个股数据（刷新行情可在网页点「刷新行情与清单」）"
    fi
    echo "[4/5] 生成实时风险体检、次日操作指导清单与个人看板..."
    uv run python -m desk.personal
  else
    echo "[3/5] 尚未建立个人持仓配置，跳过批量拉数，将在网页打开「截图建仓向导」..."
    echo "[4/5] 支持拖入 / Ctrl+V 粘贴同花顺持仓截图（或免 Key 粘贴文本/表格），保存后自动补齐日线。"
  fi
else
  UNIVERSE="${UNIVERSE:-core}"
  if [[ ! -f data/manifest.json || "${REFRESH_DATA:-0}" == "1" ]]; then
    echo "[3/5] 首次拉取核心池日线数据（universe=${UNIVERSE}，约 5 分钟）..."
    uv run python data/fetch.py --universe "$UNIVERSE" --start 2015-01-01 --workers 4
  else
    echo "[3/5] 复用已有 data/manifest.json"
  fi
  echo "[4/5] 运行纸面交易台定时流水线（night -> premarket -> watch）..."
  uv run python -m desk.jobs night --force --skip-fetch
  uv run python -m desk.jobs premarket --force
  uv run python -m desk.jobs watch --force
fi

echo "[5/5] 启动个人交互盯盘工作台（端口 ${PORT}，auto_update=${AUTO_UPDATE} 每 ${UPDATE_INTERVAL}s 巡检 GitHub）"
echo "请在 Cloud Shell 右上角点击「Web Preview（网页预览）-> Preview on port ${PORT}」。"

if [[ "$AUTO_UPDATE" != "1" ]]; then
  echo "$$" > "$PIDFILE"
  exec env PORT="$PORT" DESK_ENABLE_UI_WRITE=1 uv run python desk/serve.py
fi

SERVER_PID=""
start_server() {
  PORT="$PORT" DESK_ENABLE_UI_WRITE=1 uv run python desk/serve.py &
  SERVER_PID=$!
}

cleanup() {
  if [[ -n "${SERVER_PID:-}" ]]; then
    kill "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
  fi
  if [[ "$(cat "$PIDFILE" 2>/dev/null || true)" == "$$" ]]; then
    rm -f "$PIDFILE"
  fi
  exit 0
}
trap cleanup INT TERM

echo "$$" > "$PIDFILE"
start_server
ELAPSED=0

while true; do
  sleep 2
  ELAPSED=$((ELAPSED + 2))

  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "[supervisor] 检测到服务退出，正在重启 :${PORT} ..."
    start_server
  fi

  if (( ELAPSED >= UPDATE_INTERVAL )); then
    ELAPSED=0
    if git rev-parse --is-inside-work-tree >/dev/null 2>&1 && git diff --quiet && git diff --cached --quiet; then
      git fetch -q origin main 2>/dev/null || true
      CUR_SHA="$(git rev-parse HEAD 2>/dev/null || true)"
      REM_SHA="$(git rev-parse origin/main 2>/dev/null || true)"
      if [[ -n "$CUR_SHA" && -n "$REM_SHA" && "$CUR_SHA" != "$REM_SHA" ]]; then
        OLD_SELF="$(_file_hash deploy/cloudshell_run.sh)"
        OLD_PYPROJ="$(_file_hash pyproject.toml)"
        OLD_LOCK="$(_file_hash uv.lock)"
        echo "[auto-update] 拉取 GitHub 新提交 (${CUR_SHA:0:7} -> ${REM_SHA:0:7})..."
        if git pull --ff-only origin main; then
          NEW_SELF="$(_file_hash deploy/cloudshell_run.sh)"
          NEW_PYPROJ="$(_file_hash pyproject.toml)"
          NEW_LOCK="$(_file_hash uv.lock)"
          if [[ "$OLD_PYPROJ" != "$NEW_PYPROJ" || "$OLD_LOCK" != "$NEW_LOCK" ]]; then
            echo "[auto-update] 同步依赖..."
            uv sync --frozen --no-dev
          fi
          kill "$SERVER_PID" 2>/dev/null || true
          wait "$SERVER_PID" 2>/dev/null || true
          if [[ "$OLD_SELF" != "$NEW_SELF" ]]; then
            echo "[auto-update] 启动脚本自身已更新，重新加载..."
            exec bash "$ROOT/deploy/cloudshell_run.sh"
          fi
          if [[ "$MODE" == "personal" && -f paper/state/my_desk.json ]]; then
            uv run python -m desk.personal || true
          fi
          start_server
          echo "[auto-update] 已热升级到 ${REM_SHA:0:7}，刷新网页即可查看新版。"
        fi
      fi
    fi
  fi
done
