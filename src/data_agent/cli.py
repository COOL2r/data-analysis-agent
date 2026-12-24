"""命令行入口：python -m data_agent.cli ask --data data/orders.csv -q "..." """

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from .agent import DataAnalysisAgent
from .config import PROJECT_ROOT, load_config
from .llm import LLMClient, LLMError


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="data-agent", description="自然语言数据分析 Agent")
    sub = parser.add_subparsers(dest="command", required=True)

    ask = sub.add_parser("ask", help="对数据提问")
    ask.add_argument("--data", "-d", nargs="+", required=True, help="数据文件（CSV / Excel / Parquet）")
    ask.add_argument("--question", "-q", required=True, help="自然语言问题")
    ask.add_argument("--config", "-c", default=None, help="配置文件路径（默认 configs/default.yaml）")
    ask.add_argument("--run-dir", default=None, help="运行目录（保存 trace.json 与 figures/）")
    ask.add_argument("--max-attempts", type=int, default=None, help="最大尝试次数（覆盖配置）")
    ask.add_argument("--json", action="store_true", help="输出完整 JSON 结果")

    prof = sub.add_parser("profile", help="打印数据概况")
    prof.add_argument("--data", "-d", nargs="+", required=True)
    return parser


def _configure_stdio() -> None:
    """避免 Windows 控制台编码（如 GBK）遇到生僻字符时抛 UnicodeEncodeError。"""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass


def main(argv: list[str] | None = None) -> int:
    _configure_stdio()
    args = build_parser().parse_args(argv)

    if args.command == "profile":
        from .profiler import profile_files

        files = {Path(p).stem: Path(p) for p in args.data}
        try:
            print(profile_files(files))
        except (ValueError, OSError) as exc:
            print(f"[错误] {exc}", file=sys.stderr)
            return 2
        return 0

    config = load_config(args.config)
    if args.max_attempts is not None:
        if args.max_attempts < 1:
            print("[错误] --max-attempts 必须 >= 1", file=sys.stderr)
            return 2
        config.agent.max_attempts = args.max_attempts
    try:
        agent = DataAnalysisAgent(LLMClient(config.llm), config.agent)
    except LLMError as exc:
        print(f"[错误] {exc}", file=sys.stderr)
        return 2

    run_dir = (
        Path(args.run_dir)
        if args.run_dir
        else PROJECT_ROOT / "runs" / time.strftime("%Y%m%d_%H%M%S")
    )
    files = {Path(p).stem: Path(p) for p in args.data}
    try:
        result = agent.run(args.question, files, run_dir=run_dir)
    except (LLMError, ValueError, OSError) as exc:
        print(f"[错误] {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
        return 0 if result.success else 1

    print(f"问题：{result.question}")
    for step in result.steps:
        status = "成功" if step.ok else "失败"
        print(f"- 第 {step.attempt} 次尝试：{status}（{step.duration:.2f}s）")
        if step.error:
            print(f"  {step.error.splitlines()[0]}")
    print(f"\n结论：\n{result.answer}")
    if result.figures:
        print("\n图表：")
        for fig in result.figures:
            print(f"  - {fig}")
    print(f"\nTrace：{run_dir / 'trace.json'}")
    return 0 if result.success else 1


if __name__ == "__main__":
    raise SystemExit(main())
