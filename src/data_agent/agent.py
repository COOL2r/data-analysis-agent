"""Agent 核心循环：生成代码 -> 沙箱执行 -> 失败则把报错喂回模型自修复 -> 总结结论。

支持两种执行模式（AgentConfig.mode）：
- code_block（默认，CodeAct）：模型输出 ```python 代码块，正则提取后执行；
- tool_call（Function Calling）：模型通过 run_python 工具提交代码。
每次运行都会记录 trace（span 树 + token/成本用量）。
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .config import AgentConfig
from .llm import ChatModel, ChatResponse, LLMError, as_chat_response
from .profiler import detect_injection, profile_files
from .prompts import (
    FINAL_SYSTEM_PROMPT,
    FINAL_USER_PROMPT,
    REPAIR_PROMPT,
    RUN_PYTHON_TOOL,
    build_code_messages,
    build_tool_messages,
)
from .sandbox import ExecResult, run_code
from .trace import TraceRecorder, Usage

CODE_BLOCK_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
MAX_REPAIR_STDOUT_CHARS = 1000
TOOL_NAME = "run_python"


def extract_code(text: str) -> str | None:
    match = CODE_BLOCK_RE.search(text or "")
    if not match:
        return None
    code = match.group(1).strip()
    return code or None


def _dataset_name(name: str) -> str:
    stem = re.sub(r"\W+", "_", name.strip().lower()).strip("_") or "data"
    if stem[0].isdigit():
        stem = f"d_{stem}"
    return stem


@dataclass
class AgentStep:
    attempt: int
    code: str
    ok: bool
    stdout: str = ""
    error: str | None = None
    figures: list[str] = field(default_factory=list)
    duration: float = 0.0


@dataclass
class AgentResult:
    question: str
    success: bool
    answer: str
    code: str | None
    steps: list[AgentStep]
    figures: list[str]
    repaired: bool
    duration: float
    trace_id: str = ""
    usage: dict = field(default_factory=dict)
    spans: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "trace_id": self.trace_id,
            "question": self.question,
            "success": self.success,
            "answer": self.answer,
            "code": self.code,
            "repaired": self.repaired,
            "duration": round(self.duration, 3),
            "usage": self.usage,
            "figures": self.figures,
            "steps": [asdict(step) for step in self.steps],
            "spans": self.spans,
        }


class DataAnalysisAgent:
    def __init__(self, llm: ChatModel, config: AgentConfig | None = None):
        self.llm = llm
        self.config = config or AgentConfig()

    def run(
        self,
        question: str,
        data_files: list[str | Path] | dict[str, str | Path],
        run_dir: str | Path | None = None,
        *,
        history: str = "",
        original_question: str | None = None,
    ) -> AgentResult:
        start = time.perf_counter()
        if isinstance(data_files, dict):
            files = {_dataset_name(k): Path(p) for k, p in data_files.items()}
        else:
            files = {_dataset_name(Path(p).stem): Path(p) for p in data_files}
        if not files:
            raise ValueError("至少需要一个数据文件")
        if self.config.max_attempts < 1:
            raise ValueError("max_attempts 必须 >= 1")
        mode = getattr(self.config, "mode", "code_block")
        if mode not in ("code_block", "tool_call"):
            raise ValueError(f"不支持的执行模式：{mode}")

        trace = TraceRecorder("agent.run")
        usage = Usage()
        with trace.span("agent.run", "agent", mode=mode, history_chars=len(history or "")) as root:
            root_id = root.span_id
            profile_started = time.perf_counter()
            profile = profile_files(files, max_sample_rows=self.config.max_sample_rows)
            injection_hits = detect_injection(profile)
            trace.record(
                "profile",
                "profile",
                (time.perf_counter() - profile_started) * 1000,
                parent=root_id,
                tables=len(files),
                profile_chars=len(profile),
                injection_suspected=len(injection_hits),
            )

            run_path = Path(run_dir) if run_dir else None
            figure_dir = None
            if run_path is not None:
                run_path.mkdir(parents=True, exist_ok=True)
                figure_dir = run_path / "figures"

            if mode == "tool_call":
                steps, code_used = self._loop_tool_call(
                    question, profile, files, figure_dir, trace, root_id, usage, history, original_question
                )
            else:
                steps, code_used = self._loop_code_block(
                    question, profile, files, figure_dir, trace, root_id, usage, history, original_question
                )

            success = bool(steps and steps[-1].ok)
            repaired = success and any(not s.ok for s in steps[:-1])
            if success:
                answer = self._finalize(question, code_used or "", steps[-1].stdout, trace, root_id, usage)
            else:
                last_error = steps[-1].error if steps else "无"
                answer = f"分析失败：在 {self.config.max_attempts} 次尝试内未能得到可执行的结果。最后一次错误：{last_error}"

            root.attributes.update(
                {
                    "success": success,
                    "repaired": repaired,
                    "llm_calls": usage.llm_calls,
                    "total_tokens": usage.total_tokens,
                    "cost_usd": round(usage.cost_usd, 6),
                }
            )
            if not success:
                root.status = "error"

        result = AgentResult(
            question=question,
            success=success,
            answer=answer,
            code=code_used,
            steps=steps,
            figures=steps[-1].figures if success else [],
            repaired=repaired,
            duration=time.perf_counter() - start,
            trace_id=trace.trace_id,
            usage=usage.to_dict(),
            spans=trace.to_dict()["spans"],
        )
        if run_path is not None:
            (run_path / "trace.json").write_text(
                json.dumps(result.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
            )
        return result

    # ---------- 内部实现 ----------

    def _record_llm_span(self, span, resp: ChatResponse) -> None:
        span.attributes.update(
            {
                "prompt_tokens": resp.prompt_tokens,
                "completion_tokens": resp.completion_tokens,
                "total_tokens": resp.total_tokens,
                "model": resp.model,
            }
        )

    def _chat(
        self,
        messages: list[dict],
        trace: TraceRecorder,
        parent: str | None,
        usage: Usage,
        *,
        attempt: int,
        phase: str,
    ) -> ChatResponse:
        with trace.span("llm.call", "llm", parent=parent, attempt=attempt, phase=phase) as sp:
            resp = as_chat_response(self.llm.chat(messages))
            usage.record(
                resp,
                input_price_per_1m=self.config.input_price_per_1m,
                output_price_per_1m=self.config.output_price_per_1m,
            )
            self._record_llm_span(sp, resp)
            return resp

    def _chat_with_tools(
        self,
        messages: list[dict],
        trace: TraceRecorder,
        parent: str | None,
        usage: Usage,
        *,
        attempt: int,
    ) -> ChatResponse:
        with trace.span("llm.call", "llm", parent=parent, attempt=attempt, phase="tool") as sp:
            raw = self.llm.chat_with_tools(messages, tools=[RUN_PYTHON_TOOL], tool_choice="auto")
            resp = as_chat_response(raw)
            usage.record(
                resp,
                input_price_per_1m=self.config.input_price_per_1m,
                output_price_per_1m=self.config.output_price_per_1m,
            )
            self._record_llm_span(sp, resp)
            return resp

    def _execute(
        self,
        code: str,
        files: dict[str, Path],
        figure_dir: Path | None,
        trace: TraceRecorder,
        parent: str | None,
        attempt: int,
    ) -> ExecResult:
        with trace.span("sandbox.run", "sandbox", parent=parent, attempt=attempt, code_chars=len(code)) as sp:
            res = run_code(
                code,
                {name: str(p) for name, p in files.items()},
                timeout=self.config.timeout_seconds,
                max_output_chars=self.config.max_output_chars,
                figure_dir=figure_dir,
            )
            sp.attributes["ok"] = res.ok
            if not res.ok:
                sp.status = "error"
            return res

    def _loop_code_block(
        self,
        question: str,
        profile: str,
        files: dict[str, Path],
        figure_dir: Path | None,
        trace: TraceRecorder,
        parent: str | None,
        usage: Usage,
        history: str,
        original_question: str | None,
    ) -> tuple[list[AgentStep], str | None]:
        messages = build_code_messages(
            question,
            profile,
            list(files.keys()),
            self.config,
            history=history,
            original_question=original_question,
        )
        steps: list[AgentStep] = []
        code_used: str | None = None
        for attempt in range(1, self.config.max_attempts + 1):
            resp = self._chat(messages, trace, parent, usage, attempt=attempt, phase="code")
            raw = resp.content
            code = extract_code(raw)
            if code is None:
                step = AgentStep(
                    attempt=attempt,
                    code="",
                    ok=False,
                    error="模型没有输出 ```python 代码块，请只输出一个完整的 python 代码块",
                )
            else:
                res = self._execute(code, files, figure_dir, trace, parent, attempt)
                step = AgentStep(
                    attempt=attempt,
                    code=code,
                    ok=res.ok,
                    stdout=res.stdout,
                    error=res.error,
                    figures=res.figures if figure_dir is not None else [],
                    duration=round(res.duration, 3),
                )
            steps.append(step)
            if step.ok:
                code_used = code
                break
            messages.append({"role": "assistant", "content": raw})
            messages.append(
                {
                    "role": "user",
                    "content": REPAIR_PROMPT.format(
                        error=step.error or "未知错误",
                        stdout=step.stdout[-MAX_REPAIR_STDOUT_CHARS:] if step.stdout else "（无）",
                    ),
                }
            )
        return steps, code_used

    @staticmethod
    def _parse_tool_arguments(arguments) -> tuple[str, str | None]:
        """解析 run_python 的工具参数；返回 (code, error)，error 非 None 表示解析失败。"""
        try:
            args = json.loads(arguments)
        except (TypeError, json.JSONDecodeError) as exc:
            return "", f"工具参数不是合法 JSON：{exc}"
        if not isinstance(args, dict):
            return "", "工具参数必须是 JSON 对象"
        code = args.get("code")
        if not isinstance(code, str) or not code.strip():
            return "", "工具参数缺少非空的 code 字段"
        return code.strip(), None

    def _loop_tool_call(
        self,
        question: str,
        profile: str,
        files: dict[str, Path],
        figure_dir: Path | None,
        trace: TraceRecorder,
        parent: str | None,
        usage: Usage,
        history: str,
        original_question: str | None,
    ) -> tuple[list[AgentStep], str | None]:
        if not hasattr(self.llm, "chat_with_tools"):
            raise ValueError("tool_call 模式需要 LLM 客户端实现 chat_with_tools（LLMClient 已支持）")
        messages = build_tool_messages(
            question,
            profile,
            list(files.keys()),
            self.config,
            history=history,
            original_question=original_question,
        )
        steps: list[AgentStep] = []
        code_used: str | None = None
        for attempt in range(1, self.config.max_attempts + 1):
            resp = self._chat_with_tools(messages, trace, parent, usage, attempt=attempt)
            call = next((c for c in resp.tool_calls if c.get("name") == TOOL_NAME), None)
            if call is None:
                code = extract_code(resp.content)
                if code is None:
                    step = AgentStep(
                        attempt=attempt,
                        code="",
                        ok=False,
                        error="模型没有调用 run_python 工具，也没有输出 python 代码块",
                    )
                    steps.append(step)
                    messages.append({"role": "assistant", "content": resp.content or ""})
                    messages.append(
                        {"role": "user", "content": "请调用 run_python 工具执行 Python 代码来回答上面的问题。"}
                    )
                    continue
                res = self._execute(code, files, figure_dir, trace, parent, attempt)
                step = AgentStep(
                    attempt=attempt,
                    code=code,
                    ok=res.ok,
                    stdout=res.stdout,
                    error=res.error,
                    figures=res.figures if figure_dir is not None else [],
                    duration=round(res.duration, 3),
                )
                steps.append(step)
                if step.ok:
                    code_used = code
                    break
                messages.append({"role": "assistant", "content": resp.content or ""})
                messages.append(
                    {
                        "role": "user",
                        "content": "代码执行失败，请调用 run_python 工具提交修复后的完整代码。\n【报错】\n"
                        + (step.error or ""),
                    }
                )
                continue

            tool_call_id = call.get("id") or f"call_{attempt}"
            assistant_msg = {
                "role": "assistant",
                "content": resp.content or "",
                "tool_calls": [
                    {
                        "id": c.get("id") or f"call_{attempt}_{i}",
                        "type": "function",
                        "function": {"name": c.get("name") or "", "arguments": c.get("arguments") or "{}"},
                    }
                    for i, c in enumerate(resp.tool_calls)
                ],
            }
            code, parse_error = self._parse_tool_arguments(call.get("arguments") or "")
            if parse_error is not None:
                step = AgentStep(attempt=attempt, code="", ok=False, error=parse_error)
                steps.append(step)
                messages.append(assistant_msg)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call_id,
                        "content": f"参数解析失败：{parse_error}。请在 code 字段中传入完整可执行的 Python 代码。",
                    }
                )
                continue

            res = self._execute(code, files, figure_dir, trace, parent, attempt)
            step = AgentStep(
                attempt=attempt,
                code=code,
                ok=res.ok,
                stdout=res.stdout,
                error=res.error,
                figures=res.figures if figure_dir is not None else [],
                duration=round(res.duration, 3),
            )
            steps.append(step)
            messages.append(assistant_msg)
            if res.ok:
                tool_content = res.stdout or "（无输出）"
            else:
                tail = res.stdout[-MAX_REPAIR_STDOUT_CHARS:] if res.stdout else ""
                tool_content = (res.error or "执行失败") + ("\n" + tail if tail else "")
            messages.append({"role": "tool", "tool_call_id": tool_call_id, "content": tool_content})
            if step.ok:
                code_used = code
                break
        return steps, code_used

    def _finalize(
        self,
        question: str,
        code: str,
        stdout: str,
        trace: TraceRecorder | None = None,
        parent: str | None = None,
        usage: Usage | None = None,
    ) -> str:
        messages = [
            {"role": "system", "content": FINAL_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": FINAL_USER_PROMPT.format(
                    question=question, code=code, stdout=stdout or "（无输出）"
                ),
            },
        ]
        try:
            if trace is not None and usage is not None:
                text = self._chat(messages, trace, parent, usage, attempt=0, phase="finalize").content.strip()
            else:
                text = as_chat_response(self.llm.chat(messages)).content.strip()
        except LLMError:
            return stdout.strip() or "（无输出）"
        return text or stdout.strip() or "（无输出）"
