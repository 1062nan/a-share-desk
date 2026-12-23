#!/usr/bin/env bash
# 在 Google Cloud Shell 里运行：  bash deploy/deploy.sh YOUR_PROJECT_ID
# 常用环境变量：
#   EXPECTED_ACCOUNT=li   # 校验当前 gcloud 激活账号包含指定关键字，防止误部署到其他账号
#   MODE=auto             # auto(有 my_desk.json 默认 personal，否则 paper) | personal | paper | both
#   REGION=asia-east2     # 默认香港；如需优先用免费额度层可设 REGION=asia-east1（台湾）
#   MONITOR_INTERVAL=15   # 盘中行情+新闻监控间隔（分钟，1..60）
#   PUBLIC_DASHBOARD=0    # 默认仅 IAM 鉴权私有访问（设为 1 时自动强制关闭网页写入）
#   ENABLE_UI_WRITE=""    # 私有看板默认开启写入（可用 proxy 传截图/改配置）；公网强制为 0
#   SYNC_STATE=1          # 默认自动把 Cloud Shell 本地 my_desk.json / monitor_state.json / data 同步到 GCS
#   TEST_NOTIFY=0         # 部署预热时是否立刻向企微发送一条测试指导卡片
#   GEMINI_API_KEY=""     # 可选：写入 Secret Manager 供云端截图识别或晨报文字使用
set -euo pipefail

ACTIVE_ACCT="$(gcloud auth list --filter=status:ACTIVE --format='value(account)' | head -n1 || true)"
if [[ -z "$ACTIVE_ACCT" ]]; then
  echo "错误：当前没有激活的 gcloud 账号，请先执行 gcloud auth login。" >&2
  exit 1
fi
echo "当前激活 Google 账号：${ACTIVE_ACCT}"
if [[ -n "${EXPECTED_ACCOUNT:-}" && "$ACTIVE_ACCT" != *"$EXPECTED_ACCOUNT"* ]]; then
  echo "错误：当前激活账号 (${ACTIVE_ACCT}) 与 EXPECTED_ACCOUNT=${EXPECTED_ACCOUNT} 不匹配！" >&2
  echo "请先切换到目标账号后重试：gcloud config set account <邮箱> 或 gcloud auth login" >&2
  exit 1
fi

PROJECT="${1:-$(gcloud config get-value project 2>/dev/null || true)}"
if [[ -z "$PROJECT" || "$PROJECT" == "(unset)" ]]; then
  echo "错误：未指定 PROJECT_ID。当前账号可见项目：" >&2
  gcloud projects list || true
  echo "用法：bash deploy/deploy.sh YOUR_PROJECT_ID" >&2
  exit 1
fi

REGION="${REGION:-asia-east2}"
BUCKET="${BUCKET:-${PROJECT}-ashare-desk}"
REPO=desk
IMAGE="${REGION}-docker.pkg.dev/${PROJECT}/${REPO}/desk:latest"
RUNNER="desk-runner@${PROJECT}.iam.gserviceaccount.com"
SCHED="desk-scheduler@${PROJECT}.iam.gserviceaccount.com"
TZ_CN="Asia/Shanghai"
MODE="${MODE:-auto}"
MONITOR_INTERVAL="${MONITOR_INTERVAL:-15}"
PUBLIC_DASHBOARD="${PUBLIC_DASHBOARD:-0}"
SYNC_STATE="${SYNC_STATE:-1}"
TEST_NOTIFY="${TEST_NOTIFY:-0}"
COMMIT_SHA="$(git rev-parse --short HEAD 2>/dev/null || echo unknown)"

if [[ "$MODE" == "auto" ]]; then
  if [[ -f paper/state/my_desk.json ]]; then
    MODE="personal"
  else
    MODE="paper"
  fi
fi
case "$MODE" in
  personal|paper|both) ;;
  *) echo "错误：MODE 必须是 auto / personal / paper / both（当前：${MODE}）" >&2; exit 1 ;;
esac

if ! [[ "$MONITOR_INTERVAL" =~ ^[0-9]+$ ]] || (( MONITOR_INTERVAL < 1 || MONITOR_INTERVAL > 60 )); then
  echo "错误：MONITOR_INTERVAL 必须是 1..60 的整数分钟（当前：${MONITOR_INTERVAL}）" >&2
  exit 1
fi

if [[ "$PUBLIC_DASHBOARD" == "1" ]]; then
  UI_WRITE_VAL="0"
  AUTH_FLAG="--allow-unauthenticated"
else
  UI_WRITE_VAL="${ENABLE_UI_WRITE:-1}"
  AUTH_FLAG="--no-allow-unauthenticated"
fi

echo "部署目标：account=${ACTIVE_ACCT} | project=${PROJECT} | region=${REGION} | mode=${MODE} | commit=${COMMIT_SHA} | ui_write=${UI_WRITE_VAL}"

gcloud config set project "$PROJECT"
gcloud services enable run.googleapis.com cloudscheduler.googleapis.com cloudbuild.googleapis.com \
  artifactregistry.googleapis.com secretmanager.googleapis.com storage.googleapis.com iam.googleapis.com

# 1) 私有状态桶：数据、个人持仓配置、纸面账本、报告全部放在 GCS（绝不打进镜像）
gcloud storage buckets describe "gs://${BUCKET}" >/dev/null 2>&1 || \
  gcloud storage buckets create "gs://${BUCKET}" --location="$REGION" --uniform-bucket-level-access

# 2) 最小权限服务账号：runner 仅读写此桶；scheduler 仅触发 Cloud Run Jobs；补齐新项目默认 Cloud Build 账号权限
PROJECT_NUMBER="$(gcloud projects describe "$PROJECT" --format='value(projectNumber)')"
BUILD_SA="${PROJECT_NUMBER}-compute@developer.gserviceaccount.com"
for role in roles/cloudbuild.builds.builder roles/storage.objectViewer roles/artifactregistry.writer roles/logging.logWriter; do
  gcloud projects add-iam-policy-binding "$PROJECT" \
    --member "serviceAccount:${BUILD_SA}" --role "$role" --condition=None >/dev/null
done

gcloud iam service-accounts describe "$RUNNER" >/dev/null 2>&1 || \
  gcloud iam service-accounts create desk-runner --display-name "A-share desk runner"
gcloud iam service-accounts describe "$SCHED" >/dev/null 2>&1 || \
  gcloud iam service-accounts create desk-scheduler --display-name "A-share desk scheduler"
gcloud storage buckets add-iam-policy-binding "gs://${BUCKET}" --member "serviceAccount:${RUNNER}" --role roles/storage.objectAdmin >/dev/null
gcloud projects add-iam-policy-binding "$PROJECT" --member "serviceAccount:${SCHED}" --role roles/run.invoker --condition=None >/dev/null

# 3) 可选：Gemini API key（Secret Manager 托管，支持更新版本）
SECRET_FLAG=()
if [[ -n "${GEMINI_API_KEY:-}" ]]; then
  if gcloud secrets describe gemini-api-key >/dev/null 2>&1; then
    printf "%s" "$GEMINI_API_KEY" | gcloud secrets versions add gemini-api-key --data-file=- >/dev/null
  else
    printf "%s" "$GEMINI_API_KEY" | gcloud secrets create gemini-api-key --data-file=- >/dev/null
  fi
  gcloud secrets add-iam-policy-binding gemini-api-key --member "serviceAccount:${RUNNER}" --role roles/secretmanager.secretAccessor >/dev/null
  SECRET_FLAG=(--set-secrets "GOOGLE_API_KEY=gemini-api-key:latest")
fi

# 4) 同步 Cloud Shell 已有个人配置与历史日线到私有 GCS 桶
if [[ ( "$MODE" == "personal" || "$MODE" == "both" ) && "$SYNC_STATE" == "1" ]]; then
  if [[ -f paper/state/my_desk.json ]]; then
    echo "同步个人配置 paper/state/my_desk.json -> gs://${BUCKET}/paper/my_desk.json"
    gcloud storage cp paper/state/my_desk.json "gs://${BUCKET}/paper/my_desk.json"
  else
    echo "提示：本地未发现 paper/state/my_desk.json（稍后可通过 proxy 打开看板上传截图初始化）"
  fi
  if [[ -f paper/state/monitor_state.json ]]; then
    gcloud storage cp paper/state/monitor_state.json "gs://${BUCKET}/paper/monitor_state.json"
  fi
  for f in data/calendar.csv data/universe.csv data/bench_*.csv; do
    if [[ -f "$f" ]]; then
      gcloud storage cp "$f" "gs://${BUCKET}/${f}"
    fi
  done
  if [[ -d data/daily ]]; then
    echo "同步本地日线目录 data/daily -> gs://${BUCKET}/data/daily"
    gcloud storage rsync -r data/daily "gs://${BUCKET}/data/daily"
  fi
fi

# 5) 构建容器镜像
gcloud artifacts repositories describe "$REPO" --location "$REGION" >/dev/null 2>&1 || \
  gcloud artifacts repositories create "$REPO" --repository-format docker --location "$REGION"
if ! gcloud builds submit --tag "$IMAGE" .; then
  echo "等待新授权 IAM 生效（15 秒后自动重试一次 Cloud Build）..."
  sleep 15
  gcloud builds submit --tag "$IMAGE" .
fi

VOL=(--add-volume "name=state,type=cloud-storage,bucket=${BUCKET}" --add-volume-mount "volume=state,mount-path=/state")

deploy_job () {  # name env_vars timeout memory
  gcloud run jobs deploy "$1" --image "$IMAGE" --region "$REGION" --service-account "$RUNNER" \
    --set-env-vars "$2" ${SECRET_FLAG[@]+"${SECRET_FLAG[@]}"} "${VOL[@]}" \
    --task-timeout "$3" --memory "$4" --cpu 2 --max-retries 1
}

schedule () {  # job cron
  local uri="https://run.googleapis.com/v2/projects/${PROJECT}/locations/${REGION}/jobs/$1:run"
  if gcloud scheduler jobs describe "$1-trigger" --location "$REGION" >/dev/null 2>&1; then
    gcloud scheduler jobs update http "$1-trigger" --location "$REGION" --schedule "$2" --time-zone "$TZ_CN" \
      --uri "$uri" --http-method POST --oauth-service-account-email "$SCHED"
  else
    gcloud scheduler jobs create http "$1-trigger" --location "$REGION" --schedule "$2" --time-zone "$TZ_CN" \
      --uri "$uri" --http-method POST --oauth-service-account-email "$SCHED"
  fi
}

# 6) 按模式部署 Cloud Run Jobs & Cloud Scheduler（北京时间）
if [[ "$MODE" == "personal" || "$MODE" == "both" ]]; then
  deploy_job desk-personal-premarket "DESK_TASK=personal-daily,DESK_NOTIFY=1,DESK_REFRESH_HISTORY=0,DESK_GIT_COMMIT=${COMMIT_SHA}" 600s 1Gi
  deploy_job desk-personal-close     "DESK_TASK=personal-daily,DESK_NOTIFY=1,DESK_REFRESH_HISTORY=1,DESK_GIT_COMMIT=${COMMIT_SHA}" 600s 1Gi
  deploy_job desk-personal-monitor   "DESK_TASK=personal-monitor,DESK_GIT_COMMIT=${COMMIT_SHA}" 300s 1Gi

  schedule desk-personal-premarket "50 8 * * 1-5"
  schedule desk-personal-close     "35 15 * * 1-5"
  schedule desk-personal-monitor   "*/${MONITOR_INTERVAL} 9-15 * * 1-5"

  if gcloud storage objects describe "gs://${BUCKET}/paper/my_desk.json" >/dev/null 2>&1; then
    echo "预热执行一次 desk-personal-premarket 生成云端个人看板（TEST_NOTIFY=${TEST_NOTIFY}）..."
    gcloud run jobs execute desk-personal-premarket --region "$REGION" \
      --update-env-vars "DESK_FORCE=1,DESK_NOTIFY=${TEST_NOTIFY}" --wait || \
      gcloud run jobs execute desk-personal-premarket --region "$REGION" --async
  fi
fi

if [[ "$MODE" == "paper" || "$MODE" == "both" ]]; then
  deploy_job desk-night     "DESK_TASK=night,DESK_WATCH_DEPLOYED=1,DESK_GIT_COMMIT=${COMMIT_SHA}"     3600s 4Gi
  deploy_job desk-premarket "DESK_TASK=premarket,DESK_WATCH_DEPLOYED=1,DESK_GIT_COMMIT=${COMMIT_SHA}" 600s  1Gi
  deploy_job desk-watch     "DESK_TASK=watch,DESK_WATCH_DEPLOYED=1,DESK_GIT_COMMIT=${COMMIT_SHA}"     300s  1Gi

  schedule desk-night     "30 18 * * 1-5"
  schedule desk-premarket "45 8 * * 1-5"
  schedule desk-watch     "*/30 9-15 * * 1-5"

  gcloud run jobs execute desk-night --region "$REGION" --update-env-vars DESK_FORCE=1 --async || \
    gcloud run jobs execute desk-night --region "$REGION" --async
fi

# 7) 部署 Cloud Run 看板 Service（desk-dashboard）
gcloud run deploy desk-dashboard --image "$IMAGE" --region "$REGION" --service-account "$RUNNER" \
  --command python --args desk/serve.py \
  --set-env-vars "DESK_ENABLE_UI_WRITE=${UI_WRITE_VAL},DESK_GIT_COMMIT=${COMMIT_SHA}" \
  ${SECRET_FLAG[@]+"${SECRET_FLAG[@]}"} "${VOL[@]}" "$AUTH_FLAG" \
  --memory 512Mi --max-instances 1

echo
echo "=== 部署完成 ==="
echo "账号：${ACTIVE_ACCT} | 项目：${PROJECT} | 区域：${REGION} | 模式：${MODE} | 版本：${COMMIT_SHA}"
if [[ "$MODE" == "personal" || "$MODE" == "both" ]]; then
  echo "定时任务（北京时间）："
  echo "  - desk-personal-premarket : 交易日 08:50（刷新盘前指导 + 企微推送）"
  echo "  - desk-personal-close     : 交易日 15:35（拉取最新日线 + 生成次日指导 + 企微推送）"
  echo "  - desk-personal-monitor   : 交易日 09:00-15:59 每 ${MONITOR_INTERVAL} 分钟（行情+新闻监控 + 异动推企微）"
fi
if [[ "$MODE" == "paper" || "$MODE" == "both" ]]; then
  echo "纸面定时任务（北京时间）：desk-night (18:30) / desk-premarket (08:45) / desk-watch (每30分钟)"
fi
echo "看板预览："
if [[ "${PUBLIC_DASHBOARD:-0}" == "1" ]]; then
  gcloud run services describe desk-dashboard --region "$REGION" --format 'value(status.url)'
else
  echo "  gcloud run services proxy desk-dashboard --region ${REGION} --port 8080   # 再点 Cloud Shell 右上角 Web Preview → 8080"
fi
echo "查看日志：gcloud run jobs executions list --region ${REGION}"
echo "紧急停止（纸面模式）：echo 'manual stop' | gcloud storage cp - gs://${BUCKET}/paper/HALT"
