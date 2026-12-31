"""多轮会话：会话状态、历史压缩与持久化。"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .agent import AgentResult, DataAnalysisAgent
from .llm import as_chat_response
from .prompts import build_summary_messages


def _short(text: str, limit: int) -> str:
    text = re.sub(r"\s+", " ", (text or "").strip())
    return text if len(text) <= limit else text[:limit] + "…"


def sanitize_session_id(session_id: str) -> str:
    """把会话 ID 规范成安全的文件名片段。"""
    cleaned = re.sub(r"\W+", "_", (session_id or "").strip()).strip("_")
    return cleaned or "default"


@dataclass
class Turn:
    question: str
    answer: str
    code: str | None = None
    success: bool = False
    attempts: int = 0
    duration: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict) -> Turn:
        return cls(
            question=str(raw.get("question", "")),
            answer=str(raw.get("answer", "")),
            code=raw.get("code"),
            success=bool(raw.get("success", False)),
            attempts=int(raw.get("attempts", 0)),
            duration=float(raw.get("duration", 0.0)),
        )


def summarize_turns_rule(turns: list[Turn], start_index: int = 1) -> str:
    """规则摘要：每条旧轮次压成一行（问 ≤80 字、答 ≤120 字 + 成败）。"""
    lines: list[str] = []
    for i, turn in enumerate(turns, start=start_index):
        status = "成功" if turn.success else "失败"
        lines.append(f"- 第{i}轮｜问：{_short(turn.question, 80)}｜答：{_short(turn.answer, 120)}｜{status}")
    return "\n".join(lines)


@dataclass
class ConversationState:
    """一次多轮会话的状态。

    - turns: 全量轮次（持久化与追溯用，原文不丢）；
    - summary + compressed_count: 前 compressed_count 轮已折叠进摘要；
    - original_question: 会话首问，压缩后仍原文保留；
    - render_history(): 给模型看的"摘要 + 最近未压缩轮次"。
    """

    session_id: str = ""
    original_question: str = ""
    summary: str = ""
    compressed_count: int = 0
    turns: list[Turn] = field(default_factory=list)
    compressions: int = 0

    def add_turn(self, turn: Turn) -> None:
        if not self.original_question:
            self.original_question = turn.question
        self.turns.append(turn)

    def pending_turns(self) -> list[Turn]:
        return self.turns[self.compressed_count :]

    def render_history(self) -> str:
        parts: list[str] = []
        if self.summary:
            parts.append("【历史摘要】\n" + self.summary)
        pending = self.pending_turns()
        if pending:
            parts.append(
                "【最近对话】\n" + summarize_turns_rule(pending, start_index=self.compressed_count + 1)
            )
        return "\n\n".join(parts)

    def maybe_compress(
        self,
        llm=None,
        *,
        max_chars: int = 3000,
        max_turns: int = 6,
        keep_recent: int = 2,
        use_llm: bool = False,
    ) -> bool:
        """历史超过阈值时，把较早轮次折叠进 summary；返回是否发生了压缩。"""
        keep_recent = max(int(keep_recent), 0)
        pending_count = len(self.turns) - self.compressed_count
        if pending_count <= keep_recent:
            return False
        over_chars = len(self.render_history()) > max_chars
        over_turns = pending_count > max_turns
        if not (over_chars or over_turns):
            return False
        cutoff = len(self.turns) - keep_recent
        if cutoff <= self.compressed_count:
            return False
        older = self.turns[self.compressed_count : cutoff]
        rule_summary = summarize_turns_rule(older, start_index=self.compressed_count + 1)
        new_summary = ""
        if use_llm and llm is not None:
            try:
                messages = build_summary_messages(self.original_question, self.summary, rule_summary)
                new_summary = as_chat_response(llm.chat(messages)).content.strip()
            except Exception:  # noqa: BLE001 - LLM 摘要失败时回退规则摘要
                new_summary = ""
        if not new_summary:
            new_summary = f"{self.summary}\n{rule_summary}".strip() if self.summary else rule_summary
        self.summary = new_summary
        self.compressed_count = cutoff
        self.compressions += 1
        return True

    def to_dict(self) -> dict:
        return {
            "session_id": self.session_id,
            "original_question": self.original_question,
            "summary": self.summary,
            "compressed_count": self.compressed_count,
            "compressions": self.compressions,
            "turns": [t.to_dict() for t in self.turns],
        }

    @classmethod
    def from_dict(cls, raw: dict) -> ConversationState:
        state = cls(
            session_id=str(raw.get("session_id", "")),
            original_question=str(raw.get("original_question", "")),
            summary=str(raw.get("summary", "")),
            compressed_count=int(raw.get("compressed_count", 0)),
            compressions=int(raw.get("compressions", 0)),
        )
        state.turns = [Turn.from_dict(t) for t in raw.get("turns", [])]
        state.compressed_count = max(0, min(state.compressed_count, len(state.turns)))
        return state

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> ConversationState:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(raw)


class ChatSession:
    """把 DataAnalysisAgent 包成多轮会话：自动带入压缩后的历史并保存状态。"""

    def __init__(
        self,
        agent: DataAnalysisAgent,
        state: ConversationState | None = None,
        session_id: str | None = None,
    ):
        self.agent = agent
        self.state = state or ConversationState(session_id=session_id or "")
        if session_id and not self.state.session_id:
            self.state.session_id = session_id

    @property
    def session_id(self) -> str:
        return self.state.session_id

    def ask(self, question: str, data_files, run_dir=None) -> AgentResult:
        history = self.state.render_history()
        original_question = self.state.original_question or None
        result = self.agent.run(
            question,
            data_files,
            run_dir=run_dir,
            history=history,
            original_question=original_question,
        )
        self.state.add_turn(
            Turn(
                question=question,
                answer=result.answer,
                code=result.code,
                success=result.success,
                attempts=len(result.steps),
                duration=round(result.duration, 3),
            )
        )
        config = self.agent.config
        self.state.maybe_compress(
            llm=self.agent.llm if config.llm_summary_enabled else None,
            max_chars=config.max_history_chars,
            max_turns=config.max_history_turns,
            keep_recent=config.keep_recent_turns,
            use_llm=config.llm_summary_enabled,
        )
        return result
