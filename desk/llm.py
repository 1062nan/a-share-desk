"""desk/llm.py — 可选：用 Gemini 写晨报文字。模型输出只进报告，永远不进信号或仓位。"""
from __future__ import annotations

import json
import os

PROMPT = """你是 A 股研究台的晨报撰写员。下面是台子昨晚由代码生成的 JSON 状态。
用简体中文写一页晨报（不超过 300 字），包括：账户概况、今日开盘将执行的纸面提议（已由风控引擎定好股数）、
被风控拒绝的提议及原因、熔断/数据健康状况、各研究策略的结论。
硬性规则：只能引用 JSON 里出现过的数字；不许编造任何数字；不许给出仓位建议或"看好"之类的判断；
不确定就写"未测量"。

JSON:
{payload}
"""


def brief(desk: dict) -> str | None:
    if not (os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")):
        return None
    try:
        from google import genai
        client = genai.Client()
        slim = {k: desk.get(k) for k in ("trade_date", "next_trade_date", "halt", "account", "positions", "proposals",
                                          "fills", "data_health", "plumbing_test", "paper_strategy")}
        slim["strategies"] = [{k: s.get(k) for k in ("strategy", "verdict", "reasons")} for s in desk.get("strategies", [])]
        r = client.models.generate_content(
            model=os.environ.get("GEMINI_MODEL", "gemini-flash-latest"),
            contents=PROMPT.format(payload=json.dumps(slim, ensure_ascii=False, default=str)[:60000]),
        )
        return (r.text or "").strip() or None
    except Exception as e:  # noqa: BLE001
        return f"(LLM 晨报生成失败：{repr(e)[:160]}；以下为模板晨报)"
