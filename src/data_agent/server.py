"""FastAPI 服务化入口。

用法：
    uvicorn data_agent.server:app --host 0.0.0.0 --port 8000
    python -m data_agent.server

环境变量：
    DATA_AGENT_SERVER_KEY   可选 API Key；设置后请求需带请求头 X-API-Key
"""

from __future__ import annotations

import asyncio
import os
import time
import uuid
from collections import defaultdict, deque
from pathlib import Path

from fastapi import FastAPI, Header, HTTPException, Request
from pydantic import BaseModel, Field

from .agent import DataAnalysisAgent
from .config import PROJECT_ROOT, AppConfig, load_config
from .llm import LLMClient, LLMError
from .profiler import DataLoadError
from .session import ChatSession, ConversationState, sanitize_session_id

DATA_DIR = PROJECT_ROOT / "data"


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    data_files: list[str] | None = None
    session_id: str | None = Field(default=None, max_length=64)


class AskResponse(BaseModel):
    success: bool
    answer: str
    attempts: int
    repaired: bool
    figures: list[str]
    duration: float
    usage: dict
    trace_id: str
    session_id: str


class SlidingWindowLimiter:
    """按 key（默认 client host）的内存滑动窗口限流器。"""

    def __init__(self, max_requests: int, window_seconds: float = 60.0):
        self.max_requests = max(1, int(max_requests))
        self.window_seconds = float(window_seconds)
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def allow(self, key: str, now: float | None = None) -> tuple[bool, int]:
        """返回 (是否放行, 建议的 Retry-After 秒数)。"""
        now = time.monotonic() if now is None else now
        window = self._hits[key]
        cutoff = now - self.window_seconds
        while window and window[0] <= cutoff:
            window.popleft()
        if len(window) >= self.max_requests:
            retry_after = max(1, int(self.window_seconds - (now - window[0])) + 1)
            return False, retry_after
        window.append(now)
        return True, 0


def resolve_data_files(names: list[str] | None) -> dict[str, Path]:
    """把请求里的文件名解析到 data/ 目录下（只允许 data/ 里的普通文件名，防路径穿越）。"""
    names = names or ["orders.csv"]
    base = DATA_DIR.resolve()
    files: dict[str, Path] = {}
    for name in names:
        if not isinstance(name, str) or not name or Path(name).name != name or name.startswith("."):
            raise ValueError(f"非法数据文件名：{name}")
        path = (base / name).resolve()
        if path.parent != base:
            raise ValueError(f"非法数据文件名：{name}")
        if not path.is_file():
            raise ValueError(f"数据文件不存在：{name}")
        files[path.stem] = path
    return files


def create_app(
    llm_factory=None,
    config: AppConfig | None = None,
    api_key: str | None = None,
) -> FastAPI:
    """创建 FastAPI 应用；测试可注入 llm_factory / config / api_key。"""
    config = config or load_config()
    app = FastAPI(title="Data Analysis Agent", version="0.2.0")
    limiter = SlidingWindowLimiter(config.server.rate_limit_per_minute, 60.0)
    semaphore_holder: dict[str, asyncio.Semaphore | None] = {"sem": None}
    sessions: dict[str, ConversationState] = {}
    effective_key = api_key if api_key is not None else os.environ.get("DATA_AGENT_SERVER_KEY")

    def _llm():
        if llm_factory is not None:
            return llm_factory()
        return LLMClient(config.llm)

    def _get_semaphore() -> asyncio.Semaphore:
        if semaphore_holder["sem"] is None:
            semaphore_holder["sem"] = asyncio.Semaphore(config.server.max_concurrency)
        return semaphore_holder["sem"]

    def _check_api_key(x_api_key: str | None) -> None:
        if effective_key and x_api_key != effective_key:
            raise HTTPException(status_code=401, detail="X-API-Key 无效或缺失")

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "model": config.llm.model}

    @app.post("/ask", response_model=AskResponse)
    async def ask(
        req: AskRequest,
        request: Request,
        x_api_key: str | None = Header(default=None),
    ) -> AskResponse:
        _check_api_key(x_api_key)
        client_host = request.client.host if request.client else "unknown"
        allowed, retry_after = limiter.allow(client_host)
        if not allowed:
            raise HTTPException(
                status_code=429,
                detail="请求过于频繁，请稍后再试",
                headers={"Retry-After": str(retry_after)},
            )
        try:
            files = resolve_data_files(req.data_files)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        session_key = sanitize_session_id(req.session_id) if req.session_id else None

        def _run_sync():
            agent = DataAnalysisAgent(_llm(), config.agent)
            state = sessions.get(session_key) if session_key else None
            session = ChatSession(
                agent, state=state, session_id=session_key or uuid.uuid4().hex[:12]
            )
            result = session.ask(req.question, files)
            if session_key:
                sessions[session_key] = session.state
            return result, session.session_id

        try:
            async with _get_semaphore():
                result, sid = await asyncio.wait_for(
                    asyncio.to_thread(_run_sync),
                    timeout=config.server.request_timeout_seconds,
                )
        except TimeoutError as exc:
            raise HTTPException(status_code=504, detail="请求超时") from exc
        except LLMError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        except (DataLoadError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        return AskResponse(
            success=result.success,
            answer=result.answer,
            attempts=len(result.steps),
            repaired=result.repaired,
            figures=[Path(f).name for f in result.figures],
            duration=round(result.duration, 3),
            usage=result.usage,
            trace_id=result.trace_id,
            session_id=sid,
        )

    return app


app = create_app()


def main() -> None:
    import uvicorn

    cfg = load_config()
    uvicorn.run("data_agent.server:app", host=cfg.server.host, port=cfg.server.port)


if __name__ == "__main__":
    main()
