"""LLM 客户端：OpenAI 兼容接口（默认 DeepSeek），解析 token 用量并支持工具调用。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from .config import LLMConfig


class LLMError(RuntimeError):
    """LLM 调用失败。"""


@dataclass
class ChatResponse:
    """一次 LLM 调用的结果：文本内容 + 用量 + （可能的）工具调用。"""

    content: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    model: str = ""
    tool_calls: list[dict] = field(default_factory=list)


@runtime_checkable
class ChatModel(Protocol):
    """最小编程接口：只要求实现 chat(messages)。

    返回值可以是 str（测试里的简化 fake）或 ChatResponse（真实客户端）。
    """

    def chat(self, messages: list[dict]) -> str | ChatResponse: ...


@runtime_checkable
class ToolChatModel(Protocol):
    """支持 Function Calling 的模型接口（仅 tool_call 模式需要）。"""

    def chat_with_tools(
        self, messages: list[dict], tools: list[dict], tool_choice: str = "auto"
    ) -> ChatResponse: ...


def as_chat_response(raw: str | ChatResponse) -> ChatResponse:
    """把 fake LLM 返回的 str 或 ChatResponse 统一成 ChatResponse。"""
    if isinstance(raw, ChatResponse):
        return raw
    return ChatResponse(content=str(raw))


def _usage_fields(raw) -> dict:
    usage = getattr(raw, "usage", None)
    if usage is None:
        return {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    prompt = int(getattr(usage, "prompt_tokens", 0) or 0)
    completion = int(getattr(usage, "completion_tokens", 0) or 0)
    total = int(getattr(usage, "total_tokens", 0) or 0) or (prompt + completion)
    return {"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": total}


def _normalize_tool_calls(message) -> list[dict]:
    """把 OpenAI 风格的 message.tool_calls 归一化为 [{"id", "name", "arguments"}]。"""
    calls = getattr(message, "tool_calls", None) or []
    normalized: list[dict] = []
    for tc in calls:
        if isinstance(tc, dict):
            fn = tc.get("function") or {}
            normalized.append(
                {
                    "id": str(tc.get("id") or ""),
                    "name": str(fn.get("name") or ""),
                    "arguments": str(fn.get("arguments") or ""),
                }
            )
            continue
        fn = getattr(tc, "function", None)
        normalized.append(
            {
                "id": str(getattr(tc, "id", "") or ""),
                "name": str(getattr(fn, "name", "") or ""),
                "arguments": str(getattr(fn, "arguments", "") or ""),
            }
        )
    return normalized


def parse_completion_response(raw) -> ChatResponse:
    """从 OpenAI SDK 的 ChatCompletion 对象解析出 ChatResponse。"""
    choices = getattr(raw, "choices", None) or []
    message = getattr(choices[0], "message", None) if choices else None
    content = (getattr(message, "content", None) or "") if message is not None else ""
    return ChatResponse(
        content=str(content),
        model=str(getattr(raw, "model", "") or ""),
        tool_calls=_normalize_tool_calls(message),
        **_usage_fields(raw),
    )


class LLMClient:
    """OpenAI 兼容接口的 LLM 客户端（DeepSeek / OpenAI / 其他兼容网关）。"""

    def __init__(self, config: LLMConfig):
        if not config.api_key:
            raise LLMError(
                "未配置 API Key：请在项目根目录 .env 中设置 DATA_AGENT_API_KEY（参考 .env.example）"
            )
        from openai import OpenAI

        self._config = config
        self._client = OpenAI(
            api_key=config.api_key,
            base_url=config.base_url,
            timeout=config.timeout,
            max_retries=config.max_retries,
        )

    def _create(self, **kwargs):
        from openai import OpenAIError

        try:
            return self._client.chat.completions.create(
                model=self._config.model,
                temperature=self._config.temperature,
                **kwargs,
            )
        except OpenAIError as exc:
            raise LLMError(f"LLM 调用失败：{exc}") from exc

    def chat(self, messages: list[dict]) -> ChatResponse:
        return parse_completion_response(self._create(messages=messages))

    def chat_with_tools(
        self, messages: list[dict], tools: list[dict], tool_choice: str = "auto"
    ) -> ChatResponse:
        return parse_completion_response(
            self._create(messages=messages, tools=tools, tool_choice=tool_choice)
        )
