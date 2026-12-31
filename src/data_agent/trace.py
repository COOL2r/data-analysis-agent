"""可观测性：trace span 记录与 token / 成本统计。"""

from __future__ import annotations

import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone

from .llm import ChatResponse


def _new_span_id() -> str:
    return uuid.uuid4().hex[:8]


@dataclass
class Span:
    span_id: str
    parent_span_id: str | None
    name: str
    kind: str
    start_offset_ms: float
    duration_ms: float = 0.0
    status: str = "ok"
    attributes: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "span_id": self.span_id,
            "parent_span_id": self.parent_span_id,
            "name": self.name,
            "kind": self.kind,
            "start_offset_ms": round(self.start_offset_ms, 3),
            "duration_ms": round(self.duration_ms, 3),
            "status": self.status,
            "attributes": self.attributes,
        }


class TraceRecorder:
    """一次 Agent 运行的 trace：根 span + 子 span（llm / sandbox / profile）。"""

    def __init__(self, name: str = "agent.run"):
        self.name = name
        self.trace_id = uuid.uuid4().hex[:16]
        self.started_at = datetime.now(timezone.utc).isoformat()
        self._t0 = time.perf_counter()
        self.spans: list[Span] = []

    def elapsed_ms(self) -> float:
        return (time.perf_counter() - self._t0) * 1000

    @contextmanager
    def span(self, name: str, kind: str = "custom", parent: str | None = None, **attributes):
        span = Span(
            span_id=_new_span_id(),
            parent_span_id=parent,
            name=name,
            kind=kind,
            start_offset_ms=self.elapsed_ms(),
            attributes=dict(attributes),
        )
        self.spans.append(span)
        try:
            yield span
        except Exception:
            span.status = "error"
            raise
        finally:
            span.duration_ms = self.elapsed_ms() - span.start_offset_ms

    def record(
        self,
        name: str,
        kind: str = "custom",
        duration_ms: float = 0.0,
        *,
        parent: str | None = None,
        status: str = "ok",
        **attributes,
    ) -> Span:
        """记录一个已经完成的 span（适合包裹一次性调用）。"""
        span = Span(
            span_id=_new_span_id(),
            parent_span_id=parent,
            name=name,
            kind=kind,
            start_offset_ms=max(self.elapsed_ms() - duration_ms, 0.0),
            duration_ms=duration_ms,
            status=status,
            attributes=dict(attributes),
        )
        self.spans.append(span)
        return span

    def to_dict(self) -> dict:
        return {
            "trace_id": self.trace_id,
            "started_at": self.started_at,
            "duration_ms": round(self.elapsed_ms(), 3),
            "spans": [s.to_dict() for s in self.spans],
        }


@dataclass
class Usage:
    """一次 Agent 运行的 token 用量与成本汇总。"""

    llm_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cost_usd: float = 0.0

    def record(
        self,
        resp: ChatResponse,
        *,
        input_price_per_1m: float = 0.0,
        output_price_per_1m: float = 0.0,
    ) -> None:
        self.llm_calls += 1
        prompt = int(resp.prompt_tokens or 0)
        completion = int(resp.completion_tokens or 0)
        self.prompt_tokens += prompt
        self.completion_tokens += completion
        self.total_tokens += int(resp.total_tokens or 0) or (prompt + completion)
        self.cost_usd += (
            prompt / 1_000_000 * input_price_per_1m
            + completion / 1_000_000 * output_price_per_1m
        )

    def to_dict(self) -> dict:
        return {
            "llm_calls": self.llm_calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "cost_usd": round(self.cost_usd, 6),
        }
