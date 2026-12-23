#!/usr/bin/env bash
# 一次性配置 GitHub Actions 免密钥自动部署到 Google Cloud Run（Workload Identity Federation）。
# 用法（在 Google Cloud Shell 里运行一次）：
#   EXPECTED_ACCOUNT=li REGION=asia-east1 bash deploy/setup_cd.sh YOUR_PROJECT_ID
# 可选环境变量：
#   GH_REPO=owner/repo      # 默认自动从 git remote origin 解析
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
  echo "用法：bash deploy/setup_cd.sh YOUR_PROJECT_ID" >&2
  exit 1
fi

REGION="${REGION:-asia-east1}"
REPO="desk"
POOL="github-desk-pool"
PROVIDER="github-desk-provider"
RUNNER="desk-runner@${PROJECT}.iam.gserviceaccount.com"
DEPLOYER="desk-deployer@${PROJECT}.iam.gserviceaccount.com"

if [[ -z "${GH_REPO:-}" ]]; then
  REMOTE_URL="$(git remote get-url origin 2>/dev/null || true)"
  if [[ -z "$REMOTE_URL" ]]; then
    echo "错误：无法读取 git remote origin，请显式指定 GH_REPO=owner/repo。" >&2
    exit 1
  fi
  GH_REPO="$(printf '%s' "$REMOTE_URL" | sed -E 's#^(https?://github\.com/|git@github\.com:)##; s#\.git$##')"
fi
if ! [[ "$GH_REPO" =~ ^[^/]+/[^/]+$ ]]; then
  echo "错误：GH_REPO 格式无效（应为 owner/repo，当前：${GH_REPO}）。" >&2
  exit 1
fi

echo "配置目标：account=${ACTIVE_ACCT} | project=${PROJECT} | region=${REGION} | repo=${GH_REPO}"

gcloud config set project "$PROJECT"
gcloud services enable iam.googleapis.com iamcredentials.googleapis.com sts.googleapis.com \
  run.googleapis.com artifactregistry.googleapis.com

if ! gcloud iam service-accounts describe "$RUNNER" >/dev/null 2>&1; then
  echo "错误：未找到运行账号 ${RUNNER}，请先执行一次 bash deploy/deploy.sh ${PROJECT} 完成初始化部署。" >&2
  exit 1
fi

gcloud artifacts repositories describe "$REPO" --location "$REGION" >/dev/null 2>&1 || \
  gcloud artifacts repositories create "$REPO" --repository-format docker --location "$REGION"

PROJECT_NUMBER="$(gcloud projects describe "$PROJECT" --format='value(projectNumber)')"

# 1) 创建最小权限部署服务账号 desk-deployer
gcloud iam service-accounts describe "$DEPLOYER" >/dev/null 2>&1 || \
  gcloud iam service-accounts create desk-deployer --display-name "A-share desk GitHub deployer"

retry_iam () {
  local attempt
  for attempt in 1 2 3; do
    if "$@" >/dev/null; then
      return 0
    fi
    if (( attempt == 3 )); then
      return 1
    fi
    echo "等待新建服务账号 IAM 传播（5 秒后第 $((attempt + 1)) 次重试）..."
    sleep 5
  done
}

retry_iam gcloud projects add-iam-policy-binding "$PROJECT" \
  --member "serviceAccount:${DEPLOYER}" --role roles/artifactregistry.writer --condition=None
retry_iam gcloud projects add-iam-policy-binding "$PROJECT" \
  --member "serviceAccount:${DEPLOYER}" --role roles/run.developer --condition=None
retry_iam gcloud iam service-accounts add-iam-policy-binding "$RUNNER" \
  --member "serviceAccount:${DEPLOYER}" --role roles/iam.serviceAccountUser --condition=None

# 2) 创建/更新 Workload Identity Pool 与 GitHub OIDC Provider（仅限该仓库 main 分支）
if ! gcloud iam workload-identity-pools describe "$POOL" --location="global" >/dev/null 2>&1; then
  gcloud iam workload-identity-pools create "$POOL" \
    --location="global" \
    --display-name="GitHub Actions Pool"
fi

if gcloud iam workload-identity-pools providers describe "$PROVIDER" \
  --location="global" --workload-identity-pool="$POOL" >/dev/null 2>&1; then
  gcloud iam workload-identity-pools providers update-oidc "$PROVIDER" \
    --location="global" \
    --workload-identity-pool="$POOL" \
    --issuer-uri="https://token.actions.githubusercontent.com" \
    --attribute-mapping="google.subject=assertion.sub,attribute.actor=assertion.actor,attribute.repository=assertion.repository,attribute.ref=assertion.ref" \
    --attribute-condition="assertion.repository == '${GH_REPO}' && assertion.ref == 'refs/heads/main'" >/dev/null
else
  gcloud iam workload-identity-pools providers create-oidc "$PROVIDER" \
    --location="global" \
    --workload-identity-pool="$POOL" \
    --display-name="GitHub Actions Provider" \
    --issuer-uri="https://token.actions.githubusercontent.com" \
    --attribute-mapping="google.subject=assertion.sub,attribute.actor=assertion.actor,attribute.repository=assertion.repository,attribute.ref=assertion.ref" \
    --attribute-condition="assertion.repository == '${GH_REPO}' && assertion.ref == 'refs/heads/main'" >/dev/null
fi

retry_iam gcloud iam service-accounts add-iam-policy-binding "$DEPLOYER" \
  --role="roles/iam.workloadIdentityUser" \
  --member="principalSet://iam.googleapis.com/projects/${PROJECT_NUMBER}/locations/global/workloadIdentityPools/${POOL}/attribute.repository/${GH_REPO}"

WIF_PROVIDER="projects/${PROJECT_NUMBER}/locations/global/workloadIdentityPools/${POOL}/providers/${PROVIDER}"

echo
echo "=== GitHub Actions 自动部署（OIDC）配置完成 ==="
if command -v gh >/dev/null 2>&1 && gh auth status >/dev/null 2>&1; then
  gh variable set GCP_WIF_PROVIDER --repo "$GH_REPO" --body "$WIF_PROVIDER"
  gh variable set GCP_DEPLOY_SA --repo "$GH_REPO" --body "$DEPLOYER"
  gh variable set GCP_REGION --repo "$GH_REPO" --body "$REGION"
  echo "已通过 gh 自动写入仓库 Variables：GCP_WIF_PROVIDER / GCP_DEPLOY_SA / GCP_REGION"
  echo "现在可打开 https://github.com/${GH_REPO}/actions 手动触发一次，之后每次 push main 都会自动部署。"
else
  echo "请打开：https://github.com/${GH_REPO}/settings/variables/actions"
  echo "点击 New repository variable，添加以下变量（放入 Secrets 也兼容）："
  echo
  echo "  GCP_WIF_PROVIDER = ${WIF_PROVIDER}"
  echo "  GCP_DEPLOY_SA    = ${DEPLOYER}"
  if [[ "$REGION" != "asia-east1" ]]; then
    echo "  GCP_REGION       = ${REGION}"
  fi
  echo
  echo "添加完成后，打开：https://github.com/${GH_REPO}/actions"
  echo "点击 Auto Deploy to Google Cloud Run -> Run workflow 立即触发首次自动部署；"
  echo "此后每次推送到 main 分支都会自动跑单测、构建镜像并滚动更新 Cloud Run 服务与定时任务。"
fi
