#!/usr/bin/env bash
# Google Cloud Shell 零账单快速体验脚本（不产生 Cloud Run / GCS 计费）
# 用法：在 Cloud Shell 进入仓库根目录后运行：
#   bash deploy/cloudshell_run.sh
# 若要强制刷新历史行情：REFRESH_DATA=1 bash deploy/cloudshell_run.sh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
if ! command -v uv >/dev/null 2>&1; then
  echo "[1/5] 安装 uv ..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
fi

echo "[2/5] 同步 Python 3.12 依赖 ..."
uv python install 3.12 >/dev/null 2>&1 || true
uv sync --frozen --no-dev

UNIVERSE="${UNIVERSE:-core}"
if [[ ! -f data/manifest.json || "${REFRESH_DATA:-0}" == "1" ]]; then
  echo "[3/5] 首次拉取核心池日线数据（universe=${UNIVERSE}，覆盖主板+创业板+科创板，约 5 分钟；全市场可设 UNIVERSE=all）..."
  uv run python data/fetch.py --universe "$UNIVERSE" --start 2015-01-01 --workers 4
else
  echo "[3/5] 复用已有 data/manifest.json（如需重拉可设 REFRESH_DATA=1）"
fi

echo "[4/5] 运行纸面交易台定时流水线（night -> premarket -> watch）..."
uv run python -m desk.jobs night --force --skip-fetch
uv run python -m desk.jobs premarket --force
uv run python -m desk.jobs watch --force

PORT="${PORT:-8080}"
echo "[5/5] 启动只读看板服务（端口 ${PORT}）"
echo "请在 Cloud Shell 右上角点击「Web Preview（网页预览）-> Preview on port ${PORT}」。"
echo "按 Ctrl+C 可随时停止；纸面状态保存在 paper/state/，报告在 reports/。"
exec env PORT="$PORT" uv run python desk/serve.py
