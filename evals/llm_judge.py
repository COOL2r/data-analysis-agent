"""LLM-as-Judge：用大模型判定模型回答是否满足期望（评测时 --llm-judge 启用）。"""

from __future__ import annotations

import json
import re

from data_agent.llm import as_chat_response

JUDGE_SYSTEM_PROMPT = """你是一个严格的数据分析答案评分员。你会看到【问题】【期望答案】【模型回答】【代码输出】。
请判断模型回答（结合代码输出）是否回答了问题且与期望一致：数字允许合理的四舍五入误差，表述允许同义改写。
只输出一个 JSON 对象，不要输出其他文字：{"correct": true, "reason": "一句话理由"}"""

JUDGE_USER_PROMPT = """【问题】
{question}

【期望答案（评测断言）】
{expect}

【模型回答】
{answer}

【代码输出】
{stdout}
"""


def build_judge_messages(question: str, answer: str, expect: dict, stdout: str = "") -> list[dict]:
    return [
        {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": JUDGE_USER_PROMPT.format(
                question=question,
                expect=json.dumps(expect, ensure_ascii=False),
                answer=(answer or "（空）"),
                stdout=(stdout or "（空）"),
            ),
        },
    ]


def _coerce_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes", "正确"}
    return bool(value)


def parse_judge_response(text: str) -> tuple[bool, str]:
    """解析 judge 的 JSON 输出（容忍 markdown code fence 与前后缀文字）。"""
    raw = (text or "").strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```[a-zA-Z]*\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw).strip()
    start, end = raw.find("{"), raw.rfind("}")
    if start == -1 or end <= start:
        raise ValueError(f"judge 返回无法解析：{raw[:120]}")
    data = json.loads(raw[start : end + 1])
    if not isinstance(data, dict) or "correct" not in data:
        raise ValueError("judge 返回缺少 correct 字段")
    return _coerce_bool(data["correct"]), str(data.get("reason", ""))


def judge_answer(llm, question: str, answer: str, expect: dict, stdout: str = "") -> tuple[bool, str]:
    """调用 LLM 判定；调用失败/解析失败均返回 (False, 原因)。"""
    messages = build_judge_messages(question, answer, expect, stdout)
    try:
        resp = as_chat_response(llm.chat(messages))
        return parse_judge_response(resp.content)
    except Exception as exc:  # noqa: BLE001 - judge 失败不中断评测
        return False, f"judge 失败：{exc}"
