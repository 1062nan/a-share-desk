# A股交易台 `/swarm` 提示词与 Pro 额度省流指南

> 配合 Antigravity 里的 **Orchestrator · Gemini 4 Neon High**（规划端 Neon，执行端 Hydrogen）与本仓库的 `.agents/` 台规使用。
> 记住：Swarm 消耗的额度大约是单个 Agent 的 **4–5 倍**，大 Swarm 放晚上跑，白天尽量只做单独诊断。

---

## 一、Google AI Pro 额度与思考档位分工

| 档位 | 单任务相对消耗 | 在 A 股台子上的用途 |
|---|---|---|
| `low` | `1x` | 心跳检查、晨报格式整理、简单数据清单查看 |
| `medium` | `2.5x` | 白天盯盘时的单策略小问题与参数解释 |
| `high` | `5x` | **默认主力**：研究规划、Swarm 简报拆解、`@verifier` 核查 |
| `xhigh` | `8.6x` | 只留给解释不了、卡住一整晚的那一次回测 Bug |

**三条省额度原则**：
1. 聊天框右下角选 **Orchestrator · Gemini 4 Neon High**，不要直接选单独的 `Gemini 4 Neon`，否则每次写数据脚本和跑命令都会按主管价计费。
2. 审核员 `.agents/agents/verifier.md` 固定 `model: pro`（与工人不同模型，避免共享盲区）。
3. 夜间三点子跑批时先从 `--universe hs300` 快速淘汰垃圾点子；只有 `t > 3.0` 的候选才值得开 `--universe all` 全市场（含退市股）重验。

---

## 二、Swarm 1：三路只读审计（查回测里的三种假）

把 `<strategy>` 换成你要审计的策略名（例如 `reversal_5d`）：

```text
/swarm Read AGENTS.md and .agents/skills/backtest-checks/SKILL.md.
Audit strategies/<strategy>/ and backtests/ with three separate read-only workers:
(1) signal code in strategies/<strategy>/strategy.py for lookahead: any input not available before T close, any unshifted rolling window, cross-sectional lookahead, or future calendar peeking,
(2) backtests/engine.py & backtests/ashare.py for A-share fills and costs: T+1 sell lock, limit-up open unfillable, limit-down open unsellable, suspension blocks, 100/200 lot rounding, min 5 RMB commission, sell-only stamp duty (with 2023-08-28 cutoff), transfer fee, and 10 bps slippage,
(3) data/ for survivorship and dirty data: current HS300 constituents vs --universe all delisted stocks, unadjusted ex-rights/dividends, calendar gaps, duplicate bars, and timezone alignment (Asia/Shanghai).
Every finding must cite file path and line number.
Have @verifier (on a different model) cross-check every finding, then post one ranked summary, most dangerous first. Do NOT edit any file.
```

---

## 三、Swarm 2：定向修复第 1 号问题 + 回归测试

```text
/swarm Fix finding #1 from the audit.
One worker owns ONLY <target_file> and tests/test_desk.py (must not touch risk/ or backtests/config.json).
Add a pytest regression test that fails before the fix and passes after.
Run `uv run pytest -q`.
Have @verifier (on a different model) run `uv run python backtests/run.py <strategy> --phase verify` (or `--phase final` if the engine changed) and post before/after numbers side by side.
```

---

## 四、Swarm 3：整晚并行研究三个 A 股新点子（70% 调参，30% 只跑一次）

```text
/swarm Read AGENTS.md and .agents/skills/backtest-checks/SKILL.md first.
Research three A-share long-only ideas in parallel. Each worker owns ONLY its own folder under strategies/ (must not touch risk/, backtests/, data/, or other strategies):
@reversal: on A-shares, does buying the bottom N stocks by 10-day return combined with low turnover revert over the next week?
@lowvol: does 60-day idiosyncratic volatility (residual vs CSI 300) outperform raw low_vol after full stamp duty and slippage?
@vol_breakout: after the quietest 20% of 60-day ATR/price, do breakouts above the 20-day high with volume > 1.5x 20-day avg outperform over 10 days?

Hard rules for every worker:
- Express the rule in one sentence in strategies/<idea>/README.md and record n_tried at the top.
- Tune ONLY via `uv run python backtests/run.py <idea> --phase tune` (locked to dates < split in backtests/config.json).
- Then run `uv run python backtests/run.py <idea> --phase final` ONCE on the untouched 30%.
- Never edit risk/ or look at dates >= split while tuning.

Have @verifier (model: pro) re-run `uv run python backtests/run.py <idea> --phase verify` on every idea using .agents/skills/backtest-checks/SKILL.md.
Post ONE summary table: idea | n_tried | trades | t-stat | OOS excess vs CSI300 | [accepted] or [rejected] + exact reason.
Rejected ideas stay in the table.
```

---

## 五、Swarm 4：风控墙边界测试与纸面一致性核查

```text
/swarm Audit risk/engine.py and desk/paper.py with two workers (read-only on risk/; tests may be added to tests/test_desk.py):
(1) Verify risk/engine.py contains zero AI/LLM/network imports, enforces long-only, T+1 sell lock, 100/200 lot rounding, ST/STAR/BSE blocks, 0.5% per-trade risk, 1.5x min R:R, 2% daily loss halt, 10% drawdown halt, and limit-up rejection.
(2) Have @verifier (model: pro) write or inspect 10 edge-case tests in tests/test_desk.py and run `uv run pytest -q` plus `uv run python -m risk.engine --demo`.
Report exact pass/fail output and file:line evidence.
```
