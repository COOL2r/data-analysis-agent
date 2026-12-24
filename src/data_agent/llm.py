"""LLM 客户端：OpenAI 兼容接口（默认 DeepSeek）。"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from .config import LLMConfig


class LLMError(RuntimeError):
    """LLM 调用失败。"""


@runtime_checkable
class ChatModel(Protocol):
    def chat(self, messages: list[dict[str, str]]) -> str: ...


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

    def chat(self, messages: list[dict[str, str]]) -> str:
        from openai import OpenAIError

        try:
            resp = self._client.chat.completions.create(
                model=self._config.model,
                messages=messages,
                temperature=self._config.temperature,
            )
        except OpenAIError as exc:
            raise LLMError(f"LLM 调用失败：{exc}") from exc
        return resp.choices[0].message.content or ""
