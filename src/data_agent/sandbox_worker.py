"""子进程执行入口：python -m data_agent.sandbox_worker <task.json>"""

from __future__ import annotations

import builtins
import importlib
import io
import json
import os
import sys
import traceback
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from data_agent.sandbox import ALLOWED_IMPORT_ROOTS

SAFE_BUILTIN_NAMES = (
    "abs all any bool bytes callable chr complex dict divmod enumerate filter float "
    "format frozenset hash int isinstance issubclass iter len list map max min next "
    "ord pow print range repr reversed round set slice sorted str sum tuple zip "
    "Exception ValueError TypeError KeyError IndexError ZeroDivisionError "
    "ArithmeticError AttributeError RuntimeError LookupError StopIteration "
    "NotImplementedError FileNotFoundError"
).split()


def _safe_builtins() -> dict:
    safe = {name: getattr(builtins, name) for name in SAFE_BUILTIN_NAMES}
    safe["__import__"] = _safe_import
    return safe


def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    root = name.split(".")[0]
    if level != 0 or root not in ALLOWED_IMPORT_ROOTS:
        raise ImportError(f"禁止导入模块 `{name}`")
    return importlib.__import__(name, globals, locals, fromlist, level)


def _format_error(exc: BaseException, code: str) -> str:
    frames = [f for f in traceback.extract_tb(exc.__traceback__) if f.filename == "<agent_code>"]
    msg = f"{type(exc).__name__}: {exc}"
    if frames:
        lineno = frames[-1].lineno
        lines = code.splitlines()
        line = lines[lineno - 1].strip() if 1 <= lineno <= len(lines) else ""
        msg += f"\n出错位置：第 {lineno} 行: {line}"
    return msg


def _save_figures(plt, figure_dir: Path) -> list[str]:
    saved = []
    for i, num in enumerate(plt.get_fignums(), start=1):
        fig = plt.figure(num)
        path = figure_dir / f"figure_{i}.png"
        fig.savefig(path, bbox_inches="tight", dpi=120)
        saved.append(str(path))
    plt.close("all")
    return saved


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".svg", ".webp"}


def _collect_saved_images(work_dir: Path, figure_dir: Path) -> list[str]:
    """模型自己 savefig 到当前目录的图片（可能在 plt.close() 后拿不到 figure）也一并收集。"""
    saved = []
    for path in sorted(work_dir.iterdir()):
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            target = figure_dir / f"saved_{path.name}"
            target.write_bytes(path.read_bytes())
            saved.append(str(target))
    return saved


def main() -> None:
    task = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    work_dir = Path(task["work_dir"])
    figure_dir = Path(task["figure_dir"])
    result_path = work_dir / "result.json"
    os.chdir(work_dir)

    result: dict = {"ok": False, "stdout": "", "error": None, "figures": []}
    buf_out, buf_err = io.StringIO(), io.StringIO()
    try:
        os.environ.setdefault("MPLBACKEND", "Agg")
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        try:
            plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"]
            plt.rcParams["axes.unicode_minus"] = False
        except Exception:
            pass

        import duckdb
        import numpy as np
        import pandas as pd

        from data_agent.profiler import load_dataframe

        datasets = {name: load_dataframe(path) for name, path in (task.get("datasets") or {}).items()}

        con = duckdb.connect(":memory:")
        for name, frame in datasets.items():
            try:
                con.register(name, frame)
            except Exception:
                pass  # 表名不合法时跳过 SQL 注册，仍可用 DataFrame 变量访问

        namespace: dict = {
            "__name__": "__main__",
            "__builtins__": _safe_builtins(),
            "pd": pd,
            "np": np,
            "plt": plt,
            "duckdb": duckdb,
            "con": con,
            "datasets": datasets,
        }
        if len(datasets) == 1:
            only = next(iter(datasets.values()))
            namespace["df"] = only
            namespace["data"] = only
        else:
            for name, frame in datasets.items():
                namespace[f"df_{name}"] = frame

        with redirect_stdout(buf_out), redirect_stderr(buf_err):
            try:
                exec(compile(task["code"], "<agent_code>", "exec"), namespace)
                result["ok"] = True
            except Exception as exc:
                result["error"] = _format_error(exc, task["code"])
            result["figures"] = _save_figures(plt, figure_dir) + _collect_saved_images(work_dir, figure_dir)
    except Exception as exc:
        result["error"] = f"沙箱初始化失败：{type(exc).__name__}: {exc}"

    stdout = buf_out.getvalue()
    stderr = buf_err.getvalue()
    if stderr.strip():
        stdout += f"\n[stderr]\n{stderr}"
    result["stdout"] = stdout
    result_path.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
