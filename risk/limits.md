# risk/limits.md — 只有人类可以修改（与 risk/engine.py 顶部常量一致）

| 限额 | 值 | 含义 |
|---|---|---|
| RISK_PER_TRADE | 0.5% | 止损触发时单笔最多亏权益的 0.5% |
| MAX_EXPOSURE | 1.0x | 总持仓市值不超过权益（现金账户，不融资） |
| MAX_SINGLE_NAME | 20% | 单只股票不超过权益的 20% |
| MAX_DAILY_LOSS | 2% | 当日亏损达 2%，次日不开新仓 |
| MAX_POSITIONS | 8 | 最多同时持有 8 只 |
| MIN_REWARD | 1.5x | 目标距离 ≥ 1.5 倍止损距离 |
| MAX_DRAWDOWN_HALT | 10% | 纸面账户回撤 10% 暂停开仓 |
| 漂移熔断 | 1.5x | 纸面回撤超过回测最差回撤 1.5 倍 → 写入 HALT（desk/jobs.py） |
| 心跳熔断 | 当日无心跳 | watch 部署后，交易日无心跳 → 写入 HALT |
| 板块权限 | 科创板/北交所/ST 默认禁止 | ALLOW_STAR / ALLOW_BSE / ALLOW_ST |
| 做空 | 禁止 | A 股散户只能做多；卖出只能平已有持仓，且遵守 T+1 |

解除熔断：人工删除状态目录下的 `HALT` 文件。
密钥：任何 agent 都看不到实盘密钥。本仓库里没有、也不该有任何券商密钥。
