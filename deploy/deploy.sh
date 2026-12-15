#!/usr/bin/env bash
# 在 Google Cloud Shell 里运行：  bash deploy/deploy.sh YOUR_PROJECT_ID
# 可选环境变量：REGION（默认 asia-east2 香港）、GEMINI_API_KEY（晨报用，可不填）、PUBLIC_DASHBOARD=1（看板公开访问）
set -euo pipefail
PROJECT="${1:?usage: bash deploy/deploy.sh PROJECT_ID}"
REGION="${REGION:-asia-east2}"
BUCKET="${BUCKET:-${PROJECT}-ashare-desk}"
REPO=desk
IMAGE="${REGION}-docker.pkg.dev/${PROJECT}/${REPO}/desk:latest"
RUNNER="desk-runner@${PROJECT}.iam.gserviceaccount.com"
SCHED="desk-scheduler@${PROJECT}.iam.gserviceaccount.com"
TZ_CN="Asia/Shanghai"

gcloud config set project "$PROJECT"
gcloud services enable run.googleapis.com cloudscheduler.googleapis.com cloudbuild.googleapis.com \
  artifactregistry.googleapis.com secretmanager.googleapis.com storage.googleapis.com

# 1) 状态桶：数据、纸面账本、报告都在这里（不在镜像里）
gcloud storage buckets describe "gs://${BUCKET}" >/dev/null 2>&1 || \
  gcloud storage buckets create "gs://${BUCKET}" --location="$REGION" --uniform-bucket-level-access

# 2) 服务账号：runner 只能读写这个桶；scheduler 只能触发 job。两者都看不到任何券商密钥（本来也没有）。
gcloud iam service-accounts describe "$RUNNER" >/dev/null 2>&1 || gcloud iam service-accounts create desk-runner --display-name "A-share desk runner"
gcloud iam service-accounts describe "$SCHED"  >/dev/null 2>&1 || gcloud iam service-accounts create desk-scheduler --display-name "A-share desk scheduler"
gcloud storage buckets add-iam-policy-binding "gs://${BUCKET}" --member "serviceAccount:${RUNNER}" --role roles/storage.objectAdmin >/dev/null
gcloud projects add-iam-policy-binding "$PROJECT" --member "serviceAccount:${SCHED}" --role roles/run.invoker --condition=None >/dev/null

# 3) 可选：Gemini API key（只给晨报写文字）
SECRET_FLAG=()
if [[ -n "${GEMINI_API_KEY:-}" ]]; then
  gcloud secrets describe gemini-api-key >/dev/null 2>&1 || printf "%s" "$GEMINI_API_KEY" | gcloud secrets create gemini-api-key --data-file=-
  gcloud secrets add-iam-policy-binding gemini-api-key --member "serviceAccount:${RUNNER}" --role roles/secretmanager.secretAccessor >/dev/null
  SECRET_FLAG=(--set-secrets "GOOGLE_API_KEY=gemini-api-key:latest")
fi

# 4) 构建镜像
gcloud artifacts repositories describe "$REPO" --location "$REGION" >/dev/null 2>&1 || \
  gcloud artifacts repositories create "$REPO" --repository-format docker --location "$REGION"
gcloud builds submit --tag "$IMAGE" .

VOL=(--add-volume "name=state,type=cloud-storage,bucket=${BUCKET}" --add-volume-mount "volume=state,mount-path=/state")

# 5) 三个 Cloud Run job
deploy_job () {  # name task timeout memory
  gcloud run jobs deploy "$1" --image "$IMAGE" --region "$REGION" --service-account "$RUNNER" \
    --set-env-vars "DESK_TASK=$2,DESK_WATCH_DEPLOYED=1" "${SECRET_FLAG[@]}" "${VOL[@]}" \
    --task-timeout "$3" --memory "$4" --cpu 2 --max-retries 1
}
deploy_job desk-night     night     3600s 4Gi
deploy_job desk-premarket premarket 600s  1Gi
deploy_job desk-watch     watch     300s  1Gi

# 6) Cloud Scheduler（北京时间）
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
schedule desk-night     "30 18 * * 1-5"      # 收盘后：数据→撮合→估值→熔断→研究→明日提议
schedule desk-premarket "45 8 * * 1-5"       # 开盘前晨报
schedule desk-watch     "*/30 9-15 * * 1-5"  # 盘中心跳/行情健康/盘中估值（代码内再按交易时段过滤）

# 7) 只读看板（Cloud Run service）
AUTH_FLAG=--no-allow-unauthenticated
[[ "${PUBLIC_DASHBOARD:-0}" == "1" ]] && AUTH_FLAG=--allow-unauthenticated
gcloud run deploy desk-dashboard --image "$IMAGE" --region "$REGION" --service-account "$RUNNER" \
  --command python --args desk/serve.py "${VOL[@]}" $AUTH_FLAG --memory 512Mi --max-instances 1

# 8) 立刻跑一次夜间任务做初始化（首次约 10 分钟：拉 10 年数据）
gcloud run jobs execute desk-night --region "$REGION" --update-env-vars DESK_FORCE=1 --async || \
  gcloud run jobs execute desk-night --region "$REGION" --async

echo
echo "完成。看板："
if [[ "${PUBLIC_DASHBOARD:-0}" == "1" ]]; then
  gcloud run services describe desk-dashboard --region "$REGION" --format 'value(status.url)'
else
  echo "  gcloud run services proxy desk-dashboard --region $REGION --port 8080   # 然后点 Cloud Shell 右上角 Web Preview → 8080"
fi
echo "日志：gcloud run jobs executions list --job desk-night --region $REGION"
echo "紧急停止：echo 'manual stop' | gcloud storage cp - gs://${BUCKET}/paper/HALT"
