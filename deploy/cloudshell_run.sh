#!/usr/bin/env bash
# Google Cloud Shell 零账单快速启动脚本（不产生 Cloud Run / GCS 计费）
# 默认进入个人盯盘工作台（MODE=personal）：无需手动写 JSON，打开网页即可拖入/Ctrl+V粘贴同花顺截图建仓或更新！
# 用法：在 Cloud Shell 进入仓库根目录后运行：
#   bash deploy/cloudshell_run.sh
# 可选：若要在服务端预先配置 Gemini 视觉 Key：GEMINI_API_KEY="AIza..." bash deploy/cloudshell_run.sh
# 可选：强刷行情请加 REFRESH_DATA=1；体验 400+ 只全市场纸面研究台请设 MODE=paper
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

MODE="${MODE:-personal}"
if [[ "$MODE" == "auto" ]]; then
  if [[ -f paper/state/my_desk.json ]]; then MODE="personal"; else MODE="personal"; fi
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
      echo "  -> 复用已有聚焦个股数据（刷新行情也可直接在网页点「刷新行情与清单」）"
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
    echo "[3/5] 首次拉取核心池日线数据（universe=${UNIVERSE}，覆盖主板+创业板+科创板，约 5 分钟；全市场可设 UNIVERSE=all）..."
    uv run python data/fetch.py --universe "$UNIVERSE" --start 2015-01-01 --workers 4
  else
    echo "[3/5] 复用已有 data/manifest.json（如需重拉可设 REFRESH_DATA=1）"
  fi

  echo "[4/5] 运行纸面交易台定时流水线（night -> premarket -> watch）..."
  uv run python -m desk.jobs night --force --skip-fetch
  uv run python -m desk.jobs premarket --force
  uv run python -m desk.jobs watch --force
fi

PORT="${PORT:-8080}"
echo "[5/5] 启动个人交互盯盘工作台（端口 ${PORT}）"
echo "请在 Cloud Shell 右上角点击「Web Preview（网页预览）-> Preview on port ${PORT}」。"
echo "提示：未设置 GEMINI_API_KEY 也可直接在网页填写 Key 识别截图，或切到「粘贴文本/表格」免 Key 导入。"
echo "按 Ctrl+C 可随时停止；个人配置保存在 paper/state/，报告与操作清单在 reports/（均不入库）。"
exec env PORT="$PORT" DESK_ENABLE_UI_WRITE=1 uv run python desk/serve.py
