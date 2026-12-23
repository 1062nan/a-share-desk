# 中国 A 股 AI 研究与纸面交易台 (China A-Share AI Trading Desk)

参考 Gemini 4 Neon 研究交易台架构，针对**中国沪深 A 股市场微结构**从零改造的多智能体研究与全天候纸面交易系统。

> **立场声明**：本系统**只做研究与纸面交易**。任何 Agent 永远看不到实盘或券商密钥；仓位大小永远不交给大模型，只由纯 Python 风控墙 [`risk/engine.py`](risk/engine.py) 决定；策略能否从回测升到纸面或实盘，只能由人亲手签字。

---

## 一、与美股/加密原版的核心差异（A 股本地化）

| 维度 | 原版（美股 / 加密货币） | 本台（沪深 A 股） | 代码位置 |
|---|---|---|---|
| **交易制度** | T+0、可做空、连续撮合 | **T+1**（当日买次日卖）、**仅做多**、主板/创业板 100 股一手（科创板 688/689 最少 200 股起、1 股递增） | `backtests/ashare.py`, `risk/engine.py` |
| **涨跌停与停牌** | 无统一涨跌停 | 主板 ±10%、创业板(300/301/302)/科创板(688/689) ±20%（2020-08-24 前创业板 ±10%）、主板 ST ±5%；涨停开盘买不进、跌停开盘卖不出、停牌跳过 | `backtests/ashare.py`, `backtests/engine.py`, `desk/paper.py` |
| **交易成本** | 双边 10 bps 估测 | 佣金万 2.5（**最低 5 元**）+ 印花税（**仅卖出**，2023-08-28 前 0.1%，之后 0.05%）+ 过户费（2022-04-29 前 0.002%，之后 0.001%）+ 单边 10 bps 滑点 | `backtests/ashare.py` |
| **复权与幸存者偏差** | 交易所 K 线 | 不复权成交价（判断涨跌停与整手）+ 后复权因子（收益与除权除息调仓）；标记停牌缺口；`--universe all` 支持全市场含退市股（覆盖主板+创业板+科创板） | `data/fetch.py`, `backtests/engine.py` |
| **数据源抗封禁** | Binance `ccxt` | 历史日线与沪深300/中证500/创业板指/科创50基准走新浪（`akshare`），盘中实时估值与三大指数走腾讯（`qt.gtimg.cn`），避开云服务器封禁 | `data/fetch.py`, `desk/jobs.py` |
| **基准与及格线** | 绝对收益 | 相对对应指数基准（默认**沪深 300**，可选 `399006` 创业板指 / `000688` 科创 50）日超额收益 `t > 3.0`、交易 ≥ 100 笔、样本外 30% 超额 > 0 且无幸存者偏差 | `backtests/run.py`, `.agents/skills/backtest-checks/SKILL.md` |

---

## 二、系统架构与分工

```text
                        你（唯一决定实盘与否的人）
                                   │
                        研究主管 (head-of-research)
                                   │
   ┌──────────────┬──────────────┬─┴────────────┬──────────────┐
数据工程师       量化研究员      回测员         风控分析师       独立核查员
data-engineer    quant          backtester     risk-analyst    verifier (model: pro)
只写 data/      只写 strategies/  只跑脚本       对照 limits.md    只读，永不改代码
```

- **台规与禁线**：见 [`AGENTS.md`](AGENTS.md) 与 [`.agents/agents/`](.agents/agents/)（每个角色都有一条 `Your one never`）。
- **硬风控墙**：[`risk/engine.py`](risk/engine.py) 内**零 AI / 零网络调用**（单元测试用 AST 静态强制校验）。创业板与科创板默认已启用（实盘须确认券商权限已开通）；**实盘只输出风控审批单，仓库与 Agent 永远不存放券商账号或密钥**。
- **代码级熔断**：单日亏损 ≥ 2% 停开新仓、纸面回撤 ≥ 10% 熔断、回撤超过最差回测 1.5 倍写入 `HALT`、盘中 `watch` 失联写入 `HALT`。

---

## 三、目录结构

```text
a-share-desk/
├── AGENTS.md                  # 台规：所有 Agent 开工前必读
├── .agents/
│   ├── agents/*.md            # 6 个角色设定（含 model: pro 独立 verifier）
│   └── skills/backtest-checks/ # 共用回测验收清单
├── data/
│   ├── fetch.py               # 新浪日线 + 复权因子 + 交易日历 + 四大指数基准 + 缺口标记
│   └── manifest.json          # 数据健康报告（含分板块统计，不悄悄补缺口）
├── strategies/
│   ├── common.py              # 因果调仓掩码与横截面排序
│   ├── reversal_5d/           # 示例1：短期反转
│   ├── low_vol/               # 示例2：低波动
│   └── momentum_trend/        # 示例3：动量+大盘过滤（对照组）
├── backtests/
│   ├── ashare.py              # A 股成本/涨跌停/一手规则单一事实来源
│   ├── engine.py              # 组合回测引擎（T+1/次日开盘/分板块过滤/退市强平）
│   ├── config.json            # 固定 70%/30% 时间切分点（2023-05-15）
│   └── run.py                 # tune / final / monitor / verify（支持 --boards / --bench）
├── risk/
│   ├── engine.py              # 纯代码风控墙（人类只读锁定）
│   └── limits.md              # 风控参数说明
├── desk/
│   ├── config.json            # 当前纸面策略、universe 与五阶梯状态
│   ├── paper.py               # 本地账本撮合（与回测同套规则，除权自动调股）
│   ├── jobs.py                # 定时任务：night / premarket / watch
│   ├── llm.py                 # 可选：Gemini 写盘前晨报文字（不进信号/仓位）
│   ├── dashboard.py           # 单文件响应式中文看板（三大指数、板块标签、SVG 净值图）
│   └── serve.py               # 只读看板 HTTP 服务
├── prompts/swarm_prompts.md   # 复制即用的 /swarm 提示词与 Pro 省额度指南
├── deploy/
│   ├── cloudshell_run.sh      # Google Cloud Shell 零账单快速启动
│   └── deploy.sh              # Google Cloud Run + Cloud Scheduler 全天托管部署
├── Dockerfile                 # 云端容器镜像
└── tests/test_desk.py         # 风控/A股规则/撮合/未来函数/看板 单元测试
```

---

## 四、本地快速启动

```bash
cd a-share-desk
uv sync

# 1. 跑单元测试
uv run pytest -q

# 2. 拉取核心池日线（沪深300+创业板指+科创50，兼顾三板块初筛；正式全市场用 --universe all；单板块用 --universe chinext / star50）
uv run python data/fetch.py --universe core --start 2015-01-01

# 3. 仅在前 70% 调参，然后在封存 30% 跑一次 final，最后由核查员只读 verify
uv run python backtests/run.py low_vol --phase tune
uv run python backtests/run.py low_vol --phase final
uv run python backtests/run.py low_vol --phase verify

# 单独按板块回测（例：仅创业板对比创业板指 / 仅科创板对比科创50）
uv run python backtests/run.py low_vol --phase final --boards chinext --bench 399006
uv run python backtests/run.py low_vol --phase final --boards star --bench 000688

# 4. 运行风控示例与纸面流水线
uv run python -m risk.engine --demo
uv run python -m desk.jobs night --force --skip-fetch
uv run python -m desk.jobs premarket --force
uv run python -m desk.jobs watch --force
```

在 Antigravity 中使用时，把聊天模型选为 **Orchestrator · Gemini 4 Neon High**，然后按 [`prompts/swarm_prompts.md`](prompts/swarm_prompts.md) 复制 `/swarm` 指令即可。

---

## 五、部署到 Google Cloud

### 方式 A：Google Cloud Shell 零账单立即跑（推荐先试・无需手写 JSON・GitHub 自动热更新）

打开 [Google Cloud Shell](https://shell.cloud.google.com/)，把本项目传上去或克隆后运行：

```bash
bash deploy/cloudshell_run.sh
# 如需每次打开 Cloud Shell 休眠重连后自动后台拉起 8080 服务，加 INSTALL_AUTOSTART=1：
# INSTALL_AUTOSTART=1 bash deploy/cloudshell_run.sh
# 可选：若已在终端设置 GEMINI_API_KEY，网页上传截图可直接免填 Key；不设也可在网页填 Key 或用免 Key 文本粘贴
# GEMINI_API_KEY="your-key" bash deploy/cloudshell_run.sh
# 若要体验全市场/核心池纸面回测与研究台：UNIVERSE=core MODE=paper bash deploy/cloudshell_run.sh
```

脚本会自动安装 `uv` 并在 `8080` 端口启动个人交互工作台；点击 Cloud Shell 右上角 **Web Preview → Preview on port 8080**：
- **GitHub 自动热更新（无需再手动敲 `git pull`）**：脚本默认启用 `AUTO_UPDATE=1`，每 `30` 秒后台检查一次 `origin/main`，只要仓库有新推送便自动拉取代码、重算本地个人看板（不影响 `paper/` 与 `reports/` 私有文件）并热重启 `8080` 服务，您只需刷新浏览器页面即可。（注：Google Cloud Shell 在无操作约 20 分钟后会按平台规则休眠；若配了 `INSTALL_AUTOSTART=1`，下次重连会自动拉起服务。）
- **首次打开（无需编写任何 JSON 文件）**：直接进入引导建仓页，支持 **拖入 / 选择 / `Ctrl+V` 粘贴同花顺或券商「持仓」截图（最多 5 张，多页自动去重、跳过 0 股清仓与非 A 股、按实时行情修正成本/现价顺序）**，或切到 **「粘贴文本 / 表格（免 Key）」** 导入后一键保存。
- **保存后（约 5～15 秒）**：自动仅拉取您关注个股的日线与四大基准指数，刷新出 **15% 硬地板、2×ATR 止损防线、高相关冗余对与次日 P1–P4 操作指导清单**。
- **日常每次交易与企微推送 / 盘中监控**：在看板顶部可点 **「📸 上传截图更新持仓」**、**「✏️ 编辑持仓 / 自选」**、**「🔄 刷新行情与清单」**、**「📨 推送企微」** 与 **「📡 实时监控推企微」**；在编辑表单填入企业微信群机器人 Webhook 并勾选 **「开启盘中行情+新闻自动监控（每 X 分钟）」**，即可在交易时段自动抓取个股实时行情、东财公告、腾讯个股资讯与新浪 7×24 快讯，按止损/反抽卖窗/重大消息推送即时提醒卡片。

### 方式 B：Google Cloud Run + Cloud Scheduler 全天候托管（合上电脑也自动跑）

在已开通计费的 Google Cloud 项目中执行（在已完成持仓配置的 Cloud Shell 里运行最佳）：

```bash
# 先核对当前激活账号与项目 ID
gcloud auth list && gcloud projects list

# 默认在存在 paper/state/my_desk.json 时自动启用 MODE=personal，并校验账号包含指定关键字
EXPECTED_ACCOUNT=li bash deploy/deploy.sh YOUR_PROJECT_ID

# 可选参数：
#   ACCESS_PASSWORD="你的密码"   # 开启内置登录保护 + 固定永久 HTTPS 链接（手机/电脑直接收藏访问，免开 Cloud Shell）
#   REGION=asia-east1          # 切换台湾免费层 Region（默认 asia-east2 香港）
#   MODE=both                  # 同时部署个人盯盘 + 全市场纸面研究台
#   MONITOR_INTERVAL=15        # 盘中监控频率（分钟，默认 15）
#   GEMINI_API_KEY="AIza..."   # 存入 Secret Manager 供云端截图识别或晨报使用
#   TEST_NOTIFY=1              # 部署预热时立刻发一条企微测试卡片
```

脚本会自动完成：
1. 校验当前激活 Google 账号（可选 `EXPECTED_ACCOUNT` 防误操作）并创建/复用私有 GCS 状态桶 `gs://YOUR_PROJECT_ID-ashare-desk`（挂载为 `/state`）。
2. 自动同步本地配置（默认 `SYNC_STATE=auto`：仅在 GCS 桶尚无 `my_desk.json` 时首次上传，防止覆盖云端后续通过网页修改的最新持仓；设 `SYNC_STATE=1` 可强制覆盖）。
3. 创建最小权限服务账号 `desk-runner` 与 `desk-scheduler`（不含任何实盘或券商密钥）。
4. 构建并推送容器镜像，部署 Cloud Run Jobs 与 Cloud Scheduler（北京时间）：
   - **个人盯盘模式（`MODE=personal` 或 `both`）**：
     - `desk-personal-premarket`：交易日 **08:50**（`50 8 * * 1-5`）— 刷新盘前操作指导并推送企微
     - `desk-personal-close`：交易日 **15:35**（`35 15 * * 1-5`）— 增量拉取最新日线并推送次日清单
     - `desk-personal-monitor`：交易日 **09:00–15:59 每 `15` 分钟**（`*/15 9-15 * * 1-5`）— 实时行情 + 新闻公告监控与异动提醒
   - **全市场纸面模式（`MODE=paper` 或 `both`）**：
     - `desk-night`（**18:30**）/ `desk-premarket`（**08:45**）/ `desk-watch`（**每 30 分钟**）
   - **`desk-dashboard` 服务**：Cloud Run 24/7 看板。若设置 `ACCESS_PASSWORD`，密码存入 Secret Manager 并直接开放固定永久 `https://desk-dashboard-xxxx.a.run.app` 链接（30 天 `HttpOnly` Cookie + 登录防爆破限流，支持完整截图/编辑/推送）；未设密码时默认 IAM 鉴权私有访问（通过 `gcloud run services proxy desk-dashboard --region asia-east2 --port 8080` 预览），若设 `PUBLIC_DASHBOARD=1` 会强制关闭网页写入。
   - **自动部署（免手动重跑 Cloud Shell）**：首次部署完成后，在 Cloud Shell 执行一次 `EXPECTED_ACCOUNT=li REGION=asia-east1 bash deploy/setup_cd.sh YOUR_PROJECT_ID` 并填入 GitHub Actions 变量 `GCP_WIF_PROVIDER` / `GCP_DEPLOY_SA`，此后每次推送到 `main` 分支都会由 `.github/workflows/deploy-cloudrun.yml` 自动跑单测、构建镜像并滚动更新 `desk-dashboard` 及已有定时任务（保留全部密钥、密码与 GCS 持仓）。

---

## 六、锁死风控墙与紧急熔断

在你把台子交给 `/swarm` 自由探索策略前，先把风控文件设为只读：

```bash
chmod a-w risk/engine.py risk/limits.md
```

**紧急停止（Kill Switch）**：
- 本地：`echo "manual stop" > paper/state/HALT`
- 云端：`echo "manual stop" | gcloud storage cp - gs://YOUR_PROJECT_ID-ashare-desk/paper/HALT`

台子恢复交易必须由**人类**手动检查日志并删除 `HALT` 文件。

---

## 七、精简自选 + 个人持仓人工盯盘模式（零密钥、不入库）

如果你只做少数重点板块与几只持仓股、全部人工下单，不需要开启全市场纸面流水线或任何券商接口：

1. **网页端免 JSON 使用（推荐）**：在 Cloud Shell 或本机运行 `bash deploy/cloudshell_run.sh`（或直接运行 `uv run python desk/serve.py`）并打开网页，拖入/`Ctrl+V` 粘贴同花顺持仓截图，或粘贴文本/PC 表格，核对表格后点 **「确认保存并生成次日操作指导」** 即可自动维护被 `.gitignore` 隔离的 `paper/state/my_desk.json` 与 `reports/my_action_plan.md`。
2. **命令行运行 / 企微 Webhook 与盘中监控（可选）**：
   ```bash
   # 从截图或文本解析校验（可配合 --offline）
   uv run python -m desk.screenshot --image shot1.png shot2.png
   uv run python -m desk.screenshot --text "平安银行 11.5 5000股；可用资金 10万"
   # 基于已保存配置重算次日操作指导，并立即推送企微群机器人（也可单独设 WECOM_WEBHOOK_URL）
   uv run python -m desk.personal --notify
   # 单次立即执行个股行情+新闻实时监控并推企微（忽略时段/冷却强制推送即时快照）
   uv run python -m desk.monitor --once --force
   # 按每 15 分钟持续轮询监控（默认仅交易时段且仅触发提醒/新消息时推送，防刷屏）
   uv run python -m desk.monitor --loop --interval 15
   # 单独测试/预览企微推送格式（Webhook 示例：https://qyapi.weixin.qq.com/cgi-bin/webhook/send?key=YOUR_KEY）
   uv run python -m desk.notify --dry-run
   # 试算单笔新开仓建议股数（仅输出给人工参考）
   uv run python -m desk.personal --size 300750 210.0 195.0 235.0
   ```
3. 看板首页（`/` 或 `/my`）会自动展示次日 `P1–P4` 操作指导清单、减仓后预期结构与 2×ATR 防线（`/paper` 仍可查看通用纸面研究台）。



