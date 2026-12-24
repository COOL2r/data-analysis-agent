"""批量评测：执行成功率 / 答案正确率 / 自修复率 等指标。

用法：
    python evals/run_eval.py --questions evals/questions/orders.json --data data/orders.csv
    python evals/run_eval.py --max-attempts 1 --out evals/results/no_repair.json   # 无自修复基线
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from data_agent.agent import DataAnalysisAgent  # noqa: E402
from data_agent.config import load_config  # noqa: E402
from data_agent.llm import LLMClient  # noqa: E402


def check_expect(expect: dict, answer: str, stdout: str) -> bool:
    text = f"{answer}\n{stdout}"
    kind = expect.get("type", "contains")
    if kind in {"contains", "contains_all"}:
        # 忽略空白差异（如 "7 月" 与 "7月"），避免格式噪声造成误判
        compact = re.sub(r"\s+", "", text).lower()
        values = expect["value"] if isinstance(expect["value"], list) else [expect["value"]]
        hits = [re.sub(r"\s+", "", str(v)).lower() in compact for v in values]
        return any(hits) if kind == "contains" else all(hits)
    if kind == "regex":
        return re.search(expect["value"], text, re.IGNORECASE) is not None
    if kind == "number":
        target = float(expect["value"])
        tol = float(expect.get("tol", 0.01))
        nums = re.findall(r"-?\d+(?:\.\d+)?", text.replace(",", ""))
        return any(abs(float(n) - target) <= tol for n in nums)
    raise ValueError(f"未知的 expect.type：{kind}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", default=str(PROJECT_ROOT / "evals" / "questions" / "orders.json"))
    parser.add_argument("--data", nargs="+", default=[str(PROJECT_ROOT / "data" / "orders.csv")])
    parser.add_argument("--max-attempts", type=int, default=None)
    parser.add_argument("--out", default=None, help="结果 JSON 路径")
    args = parser.parse_args()

    config = load_config()
    if args.max_attempts is not None:
        config.agent.max_attempts = args.max_attempts
    agent = DataAnalysisAgent(LLMClient(config.llm), config.agent)

    questions = json.loads(Path(args.questions).read_text(encoding="utf-8"))
    if not questions:
        print(f"[错误] 题库为空：{args.questions}", file=sys.stderr)
        return 2
    files = {Path(p).stem: Path(p) for p in args.data}

    records = []
    for q in questions:
        try:
            result = agent.run(q["question"], files)
        except ValueError as exc:
            print(f"[错误] {exc}", file=sys.stderr)
            return 2
        last_stdout = result.steps[-1].stdout if result.steps else ""
        correct = result.success and check_expect(q["expect"], result.answer, last_stdout)
        records.append(
            {
                "id": q["id"],
                "question": q["question"],
                "exec_ok": result.success,
                "correct": correct,
                "attempts": len(result.steps),
                "ok_first_try": bool(result.steps and result.steps[0].ok),
                "repaired": result.repaired,
                "duration": round(result.duration, 2),
                "answer": result.answer,
            }
        )
        print(
            f"[{q['id']}] exec_ok={result.success} correct={correct} "
            f"attempts={len(result.steps)} repaired={result.repaired} ({result.duration:.1f}s)"
        )

    n = len(records)
    first_fail = [r for r in records if not r["ok_first_try"]]
    summary = {
        "total": n,
        "execution_success_rate": round(sum(r["exec_ok"] for r in records) / n, 4),
        "answer_accuracy": round(sum(r["correct"] for r in records) / n, 4),
        "first_attempt_success_rate": round(sum(r["ok_first_try"] for r in records) / n, 4),
        "repaired_count": sum(r["repaired"] for r in records),
        "repair_success_rate": round(
            sum(r["repaired"] for r in first_fail) / len(first_fail), 4
        )
        if first_fail
        else 0.0,
        "avg_attempts": round(sum(r["attempts"] for r in records) / n, 2),
        "avg_duration": round(sum(r["duration"] for r in records) / n, 2),
        "max_attempts": config.agent.max_attempts,
        "model": config.llm.model,
    }

    print("\n===== 评测汇总 =====")
    for k, v in summary.items():
        print(f"{k}: {v}")

    out = Path(args.out) if args.out else PROJECT_ROOT / "evals" / "results" / time.strftime("eval_%Y%m%d_%H%M%S.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps({"summary": summary, "records": records}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\n结果已保存：{out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
