"""Agent 核心循环：生成代码 -> 沙箱执行 -> 失败则把报错喂回模型自修复 -> 总结结论。"""

from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .config import AgentConfig
from .llm import ChatModel, LLMError
from .profiler import profile_files
from .prompts import (
    FINAL_SYSTEM_PROMPT,
    FINAL_USER_PROMPT,
    REPAIR_PROMPT,
    build_code_messages,
)
from .sandbox import ExecResult, run_code

CODE_BLOCK_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
MAX_REPAIR_STDOUT_CHARS = 1000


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

    def to_dict(self) -> dict:
        return {
            "question": self.question,
            "success": self.success,
            "answer": self.answer,
            "code": self.code,
            "repaired": self.repaired,
            "duration": round(self.duration, 3),
            "figures": self.figures,
            "steps": [asdict(step) for step in self.steps],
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

        profile = profile_files(files, max_sample_rows=self.config.max_sample_rows)

        run_path = Path(run_dir) if run_dir else None
        figure_dir = None
        if run_path is not None:
            run_path.mkdir(parents=True, exist_ok=True)
            figure_dir = run_path / "figures"

        messages = build_code_messages(question, profile, list(files.keys()), self.config)
        steps: list[AgentStep] = []
        code_used: str | None = None

        for attempt in range(1, self.config.max_attempts + 1):
            raw = self.llm.chat(messages)
            code = extract_code(raw)
            if code is None:
                step = AgentStep(
                    attempt=attempt,
                    code="",
                    ok=False,
                    error="模型没有输出 ```python 代码块，请只输出一个完整的 python 代码块",
                )
            else:
                res: ExecResult = run_code(
                    code,
                    {name: str(p) for name, p in files.items()},
                    timeout=self.config.timeout_seconds,
                    max_output_chars=self.config.max_output_chars,
                    figure_dir=figure_dir,
                )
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

        success = bool(steps and steps[-1].ok)
        repaired = success and any(not s.ok for s in steps[:-1])
        if success:
            answer = self._finalize(question, code_used or "", steps[-1].stdout)
        else:
            last_error = steps[-1].error if steps else "无"
            answer = f"分析失败：在 {self.config.max_attempts} 次尝试内未能得到可执行的结果。最后一次错误：{last_error}"

        result = AgentResult(
            question=question,
            success=success,
            answer=answer,
            code=code_used,
            steps=steps,
            figures=steps[-1].figures if success else [],
            repaired=repaired,
            duration=time.perf_counter() - start,
        )
        if run_path is not None:
            (run_path / "trace.json").write_text(
                json.dumps(result.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
            )
        return result

    def _finalize(self, question: str, code: str, stdout: str) -> str:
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
            text = self.llm.chat(messages).strip()
        except LLMError:
            return stdout.strip() or "（无输出）"
        return text or stdout.strip() or "（无输出）"
