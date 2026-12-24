"""代码执行沙箱：静态检查 + 子进程隔离 + 超时终止。

注意：这是面向本地 demo / 评测的轻量沙箱（纵深防御），不是强安全边界。
"""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[1]

ALLOWED_IMPORT_ROOTS = frozenset(
    {
        "pandas",
        "numpy",
        "matplotlib",
        "duckdb",
        "math",
        "statistics",
        "datetime",
        "re",
        "json",
        "collections",
        "itertools",
        "functools",
        "decimal",
        "random",
        "string",
    }
)

FORBIDDEN_NAMES = frozenset(
    {
        "open",
        "eval",
        "exec",
        "compile",
        "input",
        "breakpoint",
        "globals",
        "locals",
        "vars",
        "getattr",
        "setattr",
        "delattr",
        "exit",
        "quit",
        "memoryview",
        "type",
        "object",
    }
)

MAX_CODE_CHARS = 20000


@dataclass
class ExecResult:
    ok: bool
    stdout: str = ""
    error: str | None = None
    figures: list[str] = field(default_factory=list)
    duration: float = 0.0


def validate_code(code: str) -> str | None:
    """静态检查代码；通过返回 None，否则返回违规说明。"""
    if len(code) > MAX_CODE_CHARS:
        return f"代码过长（超过 {MAX_CODE_CHARS} 字符）"
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return f"语法错误：{exc.msg}（第 {exc.lineno} 行）"
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in ALLOWED_IMPORT_ROOTS:
                    return f"禁止导入模块 `{alias.name}`；允许：{', '.join(sorted(ALLOWED_IMPORT_ROOTS))}"
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if node.level or root not in ALLOWED_IMPORT_ROOTS:
                return f"禁止导入模块 `{node.module or '.'}`"
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("__"):
                return f"禁止访问魔术属性 `{node.attr}`"
        elif isinstance(node, ast.Name):
            if node.id.startswith("__"):
                return f"禁止访问 `{node.id}`"
            if node.id in FORBIDDEN_NAMES:
                return f"禁止使用 `{node.id}`"
    return None


def run_code(
    code: str,
    datasets: dict[str, str | Path] | None = None,
    *,
    timeout: float = 30.0,
    max_output_chars: int = 4000,
    figure_dir: str | Path | None = None,
) -> ExecResult:
    """在隔离子进程中执行代码；返回 stdout / 错误 / 生成的图表路径。"""
    violation = validate_code(code)
    if violation:
        return ExecResult(ok=False, error=f"沙箱拒绝执行：{violation}")

    paths = {name: str(Path(p).resolve()) for name, p in (datasets or {}).items()}

    with tempfile.TemporaryDirectory(prefix="data_agent_") as tmp:
        tmp_path = Path(tmp)
        fig_path = Path(figure_dir).resolve() if figure_dir else tmp_path / "figures"
        fig_path.mkdir(parents=True, exist_ok=True)
        task = {
            "code": code,
            "datasets": paths,
            "work_dir": str(tmp_path),
            "figure_dir": str(fig_path),
        }
        task_path = tmp_path / "task.json"
        task_path.write_text(json.dumps(task, ensure_ascii=False), encoding="utf-8")

        env = os.environ.copy()
        env["PYTHONPATH"] = str(SRC_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
        env["PYTHONIOENCODING"] = "utf-8"

        start = time.perf_counter()
        try:
            proc = subprocess.run(
                [sys.executable, "-m", "data_agent.sandbox_worker", str(task_path)],
                cwd=str(tmp_path),
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return ExecResult(
                ok=False,
                error=f"执行超时（超过 {timeout:g} 秒），进程已终止",
                duration=time.perf_counter() - start,
            )
        duration = time.perf_counter() - start

        result_path = tmp_path / "result.json"
        if not result_path.exists():
            tail = (proc.stderr or "").strip()[-500:]
            return ExecResult(
                ok=False,
                error=f"沙箱进程异常退出（exit={proc.returncode}）{('：' + tail) if tail else ''}",
                duration=duration,
            )
        raw = json.loads(result_path.read_text(encoding="utf-8"))
        return ExecResult(
            ok=bool(raw.get("ok")),
            stdout=(raw.get("stdout") or "")[:max_output_chars],
            error=raw.get("error"),
            figures=raw.get("figures") or [],
            duration=duration,
        )
