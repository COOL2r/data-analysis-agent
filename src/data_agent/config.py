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


@dataclass
class AppConfig:
    llm: LLMConfig = field(default_factory=LLMConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)


def load_config(path: str | Path | None = None) -> AppConfig:
    load_dotenv()
    config_path = Path(path) if path else DEFAULT_CONFIG_PATH
    raw: dict = {}
    if config_path.exists():
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}

    llm_raw = raw.get("llm") or {}
    agent_raw = raw.get("agent") or {}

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
    )
    return AppConfig(llm=llm, agent=agent)
