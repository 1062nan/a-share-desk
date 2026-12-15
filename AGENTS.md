# AGENTS.md — A股研究交易台 (China A-Share Research Desk)

每个 agent 开工前必须先读完本文件与 `.agents/` 下全部文件。

| 项目 | 规则 |
|---|---|
| MARKETS | 沪深 A 股（主板 `60/00` + 创业板 `300/301/302` + 科创板 `688/689`）。默认 `--universe core` 拉取沪深300+创业板指+科创50成分股（快速启动，脚本会自动标记幸存者偏差，仅作管道与初筛）；正式研究须改用 `--universe all`（含沪深上市及退市股票）。日线。仅做多。 |
| MISSION | 寻找、检验、否掉策略。只做研究和纸面交易。**永远不下真实订单。** |
| COMMANDS | 测试: `uv run pytest -q` |
| | 数据: `uv run python data/fetch.py --universe core --start 2015-01-01` （支持 `hs300/csi500/chinext/star50/core/all`；仅更新指数用 `--benchmarks-only`） |
| | 回测: `uv run python backtests/run.py STRATEGY --phase tune|final|verify` （可加 `--boards chinext,star` 与 `--bench 399006|000688`；`@verifier` 只用 `--phase verify`） |
| | 风控: `uv run python -m risk.engine --demo` |
| | 任务: `uv run python -m desk.jobs night|premarket|watch` |
| OWNERSHIP | `data/` → data-engineer ｜ `strategies/` → quant ｜ `backtests/results/` → 只由脚本写入 ｜ `risk/` → **NOBODY（仅人类）** ｜ `paper/` → 只由 `desk/jobs.py` 经风控引擎写入 |
| SPLIT | 按时间切分：前 70% 调参，后 30% 封存，直到最终测试只跑一次。 |
| NO PEEKING | 信号只能用**信号日收盘及以前**的数据，最早在**下一交易日开盘**成交。 |
| A股规则 | T+1（当日买入次日才能卖）；涨停开盘买不进、跌停开盘卖不出；停牌日不成交；主板/创业板最小 100 股一手，科创板(688/689)最小 200 股、之后 1 股递增；不做空。 |
| 涨跌停 | 主板 ±10%，创业板(300/301/302)/科创板(688/689) ±20%（2020-08-24 前创业板 ±10%），主板 ST ±5%，北交所 ±30%。 |
| COSTS | 佣金 万2.5 双边（最低 5 元）+ 印花税 0.05% 仅卖出（2023-08-28 前 0.1%）+ 过户费 0.001% 双边 + 滑点 10 bps 单边。每一笔成交都要算。 |
| THE BAR | 没有 t 值 > 3.0 且 100+ 笔交易，不许叫"有效"。还要跑赢对应基准（默认沪深300，超额收益为正）。 |
| HONESTY | 不编数字。没测过就写 "not measured"。 |
| DONE | 测试通过；每个数字都附命令 + 文件 + 行号；然后发 "@verifier [done]"。 |
| NEVER | 下真实订单；打开 `.env` 或任何密钥文件；修改 `risk/`；让模型决定仓位大小。 |

## 三条台规

1. 主管带头，但从不独自拍板。每条主张都要由另一个模型复核（@verifier）。
2. 没有来源的数字不算数。不是命令跑出来的、也不是文件里写着的，就不存在。
3. 仓位大小永远不交给模型，只由 `risk/engine.py` 这段普通代码决定。

## 研究工具

财报、公告、新闻、研报只给台子**背景**。信号只能来自 `strategies/` 里的代码。
如已配置 `GOOGLE_API_KEY`，`desk/llm.py` 可用于写晨报的文字部分；模型输出永远不进入信号或仓位。
