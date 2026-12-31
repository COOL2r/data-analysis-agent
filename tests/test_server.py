import asyncio

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient

from data_agent.config import AgentConfig, AppConfig, LLMConfig, ServerConfig
from data_agent.server import SlidingWindowLimiter, create_app, resolve_data_files


class FakeLLM:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def chat(self, messages):
        self.calls.append(messages)
        if not self.replies:
            raise AssertionError("LLM 调用次数超出预期")
        return self.replies.pop(0)


CODE_AND_FINAL = ["```python\nprint(len(df))\n```", "共 600 行。"]


def make_config(rate_limit=30, timeout=60.0):
    return AppConfig(
        llm=LLMConfig(model="fake-model", api_key="test-key"),
        agent=AgentConfig(max_attempts=1, timeout_seconds=60),
        server=ServerConfig(
            rate_limit_per_minute=rate_limit,
            max_concurrency=2,
            request_timeout_seconds=timeout,
        ),
    )


def make_app(replies_per_call, rate_limit=30, api_key=None, timeout=60.0):
    """replies_per_call: list[list[str]]，每次请求对应一个 FakeLLM 的回复序列。"""
    created = []

    def factory():
        idx = len(created)
        replies = replies_per_call[idx] if idx < len(replies_per_call) else []
        llm = FakeLLM(list(replies))
        created.append(llm)
        return llm

    app = create_app(
        llm_factory=factory,
        config=make_config(rate_limit=rate_limit, timeout=timeout),
        api_key=api_key if api_key is not None else "",
    )
    return app, created


def test_health():
    app, _ = make_app([])
    with TestClient(app) as client:
        resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok", "model": "fake-model"}


def test_ask_success_returns_usage_and_trace_id():
    app, created = make_app([CODE_AND_FINAL])
    with TestClient(app) as client:
        resp = client.post("/ask", json={"question": "有多少行？", "data_files": ["orders.csv"]})
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["success"] is True
    assert body["answer"] == "共 600 行。"
    assert body["attempts"] == 1
    assert body["repaired"] is False
    assert body["trace_id"]
    assert body["session_id"]
    assert "usage" in body and body["usage"]["llm_calls"] == 2
    assert len(created) == 1


def test_resolve_data_files_rejects_path_traversal():
    assert set(resolve_data_files(None)) == {"orders"}
    for bad in ("../configs/default.yaml", "..\\x.csv", "sub/orders.csv", ".env", "/etc/passwd"):
        with pytest.raises(ValueError, match="非法数据文件"):
            resolve_data_files([bad])
    with pytest.raises(ValueError, match="不存在"):
        resolve_data_files(["nope.csv"])


def test_ask_rejects_invalid_data_files_with_400():
    app, _ = make_app([])
    with TestClient(app) as client:
        r1 = client.post("/ask", json={"question": "q", "data_files": ["../configs/default.yaml"]})
        r2 = client.post("/ask", json={"question": "q", "data_files": ["nope.csv"]})
        r3 = client.post("/ask", json={"question": ""})
    assert r1.status_code == 400
    assert r2.status_code == 400
    assert r3.status_code == 422  # pydantic 校验


def test_rate_limit_returns_429_with_retry_after():
    app, _ = make_app(
        [CODE_AND_FINAL, CODE_AND_FINAL, CODE_AND_FINAL], rate_limit=2
    )
    with TestClient(app) as client:
        r1 = client.post("/ask", json={"question": "有多少行？"})
        r2 = client.post("/ask", json={"question": "有多少行？"})
        r3 = client.post("/ask", json={"question": "有多少行？"})
    assert r1.status_code == 200 and r2.status_code == 200
    assert r3.status_code == 429
    assert int(r3.headers["Retry-After"]) >= 1


def test_api_key_auth():
    app, _ = make_app([CODE_AND_FINAL], api_key="secret")
    with TestClient(app) as client:
        r_missing = client.post("/ask", json={"question": "有多少行？"})
        r_wrong = client.post("/ask", json={"question": "有多少行？"}, headers={"X-API-Key": "bad"})
        r_ok = client.post("/ask", json={"question": "有多少行？"}, headers={"X-API-Key": "secret"})
    assert r_missing.status_code == 401
    assert r_wrong.status_code == 401
    assert r_ok.status_code == 200


def test_session_id_keeps_multi_turn_history():
    replies = [CODE_AND_FINAL, CODE_AND_FINAL]
    app, created = make_app(replies)
    with TestClient(app) as client:
        r1 = client.post("/ask", json={"question": "有多少行？", "session_id": "demo-1"})
        r2 = client.post("/ask", json={"question": "那翻倍呢？", "session_id": "demo-1"})
    assert r1.status_code == 200 and r2.status_code == 200
    # 会话 ID 会被规范成安全文件名片段（demo-1 → demo_1）
    assert r1.json()["session_id"] == r2.json()["session_id"] == "demo_1"
    second_llm = created[1]
    second_user = second_llm.calls[0][-1]["content"]
    assert "【对话历史（已压缩，仅作参考）】" in second_user
    assert "有多少行？" in second_user
    assert "共 600 行。" in second_user


def test_timeout_returns_504():
    class SlowLLM:
        def chat(self, messages):
            import time

            time.sleep(0.3)
            return "```python\nprint(1)\n```"

    app = create_app(
        llm_factory=lambda: SlowLLM(),
        config=make_config(timeout=0.05),
        api_key="",
    )
    with TestClient(app) as client:
        resp = client.post("/ask", json={"question": "有多少行？"})
    assert resp.status_code == 504


def test_sliding_window_limiter_unit():
    limiter = SlidingWindowLimiter(max_requests=2, window_seconds=60.0)
    assert limiter.allow("a", now=0.0)[0] is True
    assert limiter.allow("a", now=1.0)[0] is True
    allowed, retry_after = limiter.allow("a", now=2.0)
    assert allowed is False and retry_after >= 1
    assert limiter.allow("b", now=2.0)[0] is True  # 不同 key 互不影响
    assert limiter.allow("a", now=61.5)[0] is True  # 窗口滑过第一条后可再放行


def test_concurrency_semaphore_limits_parallel_requests():
    """max_concurrency=2 时，4 个并发请求不会同时进入 agent.run（用 fake 计数验证）。"""
    state = {"active": 0, "peak": 0}

    class CountingLLM:
        def chat(self, messages):
            import time

            state["active"] += 1
            state["peak"] = max(state["peak"], state["active"])
            time.sleep(0.05)
            state["active"] -= 1
            return "```python\nprint(len(df))\n```" if "【数据概况" in messages[-1]["content"] else "ok"

    config = make_config(rate_limit=100, timeout=10.0)
    config.server.max_concurrency = 2
    app = create_app(llm_factory=CountingLLM, config=config, api_key="")
    asyncio.run(asyncio.sleep(0))  # 确认事件循环可用（无副作用）

    with TestClient(app) as client:
        import concurrent.futures

        def call():
            return client.post("/ask", json={"question": "有多少行？"}).status_code

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            codes = list(pool.map(lambda _: call(), range(4)))
    assert all(code == 200 for code in codes), codes
    assert state["peak"] <= 2
