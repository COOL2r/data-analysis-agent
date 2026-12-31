"""配置加载：configs/default.yaml + .env / 环境变量。"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "default.yaml"

DEFAULT_BASE_URL = "https://api.deepseek.com"
DEFAULT_MODEL = "deepseek-chat"


def load_dotenv(path: Path | None = None) -> None:
    """极简 .env 读取（KEY=VALUE），不覆盖已存在的环境变量。"""
    path = path or PROJECT_ROOT / ".env"
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


@dataclass
class LLMConfig:
    base_url: str = DEFAULT_BASE_URL
    model: str = DEFAULT_MODEL
    api_key: str = ""
    temperature: float = 0.0
    timeout: float = 60.0
    max_retries: int = 2


@dataclass
class AgentConfig:
    max_attempts: int = 3
    timeout_seconds: float = 30.0
    max_output_chars: int = 4000
    max_sample_rows: int = 3
    mode: str = "code_block"  # code_block（CodeAct）| tool_call（Function Calling）
    input_price_per_1m: float = 0.27  # 成本估算（USD / 1M tokens），按供应商调整
    output_price_per_1m: float = 1.10
    max_history_chars: int = 3000  # 多轮历史超过该字符数触发压缩
    max_history_turns: int = 6  # 未压缩轮次超过该数量触发压缩
    keep_recent_turns: int = 2  # 压缩时保留最近 N 轮原文
    llm_summary_enabled: bool = False  # True 时用 LLM 合并旧摘要（消耗额外 token）


@dataclass
class ServerConfig:
    host: str = "127.0.0.1"
    port: int = 8000
    rate_limit_per_minute: int = 30
    max_concurrency: int = 4
    request_timeout_seconds: float = 180.0


@dataclass
class AppConfig:
    llm: LLMConfig = field(default_factory=LLMConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    server: ServerConfig = field(default_factory=ServerConfig)


def load_config(path: str | Path | None = None) -> AppConfig:
    load_dotenv()
    config_path = Path(path) if path else DEFAULT_CONFIG_PATH
    raw: dict = {}
    if config_path.exists():
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}

    llm_raw = raw.get("llm") or {}
    agent_raw = raw.get("agent") or {}
    server_raw = raw.get("server") or {}
    pricing_raw = llm_raw.get("pricing") or {}

    llm = LLMConfig(
        base_url=os.environ.get("DATA_AGENT_BASE_URL") or llm_raw.get("base_url", DEFAULT_BASE_URL),
        model=os.environ.get("DATA_AGENT_MODEL") or llm_raw.get("model", DEFAULT_MODEL),
        api_key=os.environ.get("DATA_AGENT_API_KEY") or llm_raw.get("api_key", ""),
        temperature=float(llm_raw.get("temperature", 0.0)),
        timeout=float(llm_raw.get("timeout", 60.0)),
        max_retries=int(llm_raw.get("max_retries", 2)),
    )
    agent = AgentConfig(
        max_attempts=int(agent_raw.get("max_attempts", 3)),
        timeout_seconds=float(agent_raw.get("timeout_seconds", 30.0)),
        max_output_chars=int(agent_raw.get("max_output_chars", 4000)),
        max_sample_rows=int(agent_raw.get("max_sample_rows", 3)),
        mode=str(agent_raw.get("mode", "code_block")),
        input_price_per_1m=float(pricing_raw.get("input_per_1m", 0.27)),
        output_price_per_1m=float(pricing_raw.get("output_per_1m", 1.10)),
        max_history_chars=int(agent_raw.get("max_history_chars", 3000)),
        max_history_turns=int(agent_raw.get("max_history_turns", 6)),
        keep_recent_turns=int(agent_raw.get("keep_recent_turns", 2)),
        llm_summary_enabled=bool(agent_raw.get("llm_summary_enabled", False)),
    )
    server = ServerConfig(
        host=str(server_raw.get("host", "127.0.0.1")),
        port=int(server_raw.get("port", 8000)),
        rate_limit_per_minute=int(server_raw.get("rate_limit_per_minute", 30)),
        max_concurrency=int(server_raw.get("max_concurrency", 4)),
        request_timeout_seconds=float(server_raw.get("request_timeout_seconds", 180.0)),
    )
    return AppConfig(llm=llm, agent=agent, server=server)
