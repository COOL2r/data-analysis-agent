"""批量评测：执行成功率 / 答案正确率 / 自修复率 / 成本 / bad case 分类。

用法：
    python evals/run_eval.py --questions evals/questions/orders.json --data data/orders.csv
    python evals/run_eval.py --max-attempts 1 --out evals/results/no_repair.json   # 无自修复基线
    python evals/run_eval.py --min-accuracy 0.9 --min-exec-rate 0.95               # CI 门禁
    python evals/run_eval.py --llm-judge                                          # 追加 LLM-as-Judge
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_agent.agent import DataAnalysisAgent  # noqa: E402
from data_agent.config import load_config  # noqa: E402
from data_agent.llm import LLMClient  # noqa: E402

try:
    from evals.llm_judge import judge_answer
except ImportError:  # 直接 `python evals/run_eval.py` 运行时
    from llm_judge import judge_answer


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


def classify_failure(record: dict) -> str:
    """给失败样本归类；通过样本返回空字符串。

    类别：no_code / sandbox_rejected / syntax_error / module_error / timeout /
    runtime_error / wrong_answer
    """
    if record.get("exec_ok") and record.get("correct"):
        return ""
    if record.get("exec_ok") and not record.get("correct"):
        return "wrong_answer"
    error = record.get("error") or ""
    if "没有输出" in error and "代码块" in error:
        return "no_code"
    if "没有调用" in error:
        return "no_code"
    if "沙箱拒绝执行" in error:
        return "sandbox_rejected"
    if "语法错误" in error:
        return "syntax_error"
    if "超时" in error:
        return "timeout"
    if "ModuleNotFoundError" in error or "ImportError" in error or "禁止导入" in error:
        return "module_error"
    return "runtime_error"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", default=str(PROJECT_ROOT / "evals" / "questions" / "orders.json"))
    parser.add_argument("--data", nargs="+", default=[str(PROJECT_ROOT / "data" / "orders.csv")])
    parser.add_argument("--max-attempts", type=int, default=None)
    parser.add_argument("--out", default=None, help="结果 JSON 路径")
    parser.add_argument("--llm-judge", action="store_true", help="额外用 LLM-as-Judge 判定答案正确性")
    parser.add_argument("--min-accuracy", type=float, default=None, help="CI 门禁：answer_accuracy 下限")
    parser.add_argument("--min-exec-rate", type=float, default=None, help="CI 门禁：execution_success_rate 下限")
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
        last_error = result.steps[-1].error if result.steps else None
        correct = result.success and check_expect(q["expect"], result.answer, last_stdout)
        usage = result.usage or {}
        record = {
            "id": q["id"],
            "question": q["question"],
            "exec_ok": result.success,
            "correct": bool(correct),
            "attempts": len(result.steps),
            "ok_first_try": bool(result.steps and result.steps[0].ok),
            "repaired": result.repaired,
            "duration": round(result.duration, 2),
            "tokens": int(usage.get("total_tokens", 0) or 0),
            "cost_usd": round(float(usage.get("cost_usd", 0.0) or 0.0), 6),
            "error": last_error,
            "answer": result.answer,
        }
        if args.llm_judge:
            judge_ok, judge_reason = judge_answer(
                agent.llm, q["question"], result.answer, q["expect"], last_stdout
            )
            record["judge_ok"] = bool(judge_ok)
            record["judge_reason"] = judge_reason
        records.append(record)
        extra = f" judge_ok={record['judge_ok']}" if args.llm_judge else ""
        print(
            f"[{q['id']}] exec_ok={result.success} correct={correct} "
            f"attempts={len(result.steps)} repaired={result.repaired} "
            f"tokens={record['tokens']} ({result.duration:.1f}s){extra}"
        )

    n = len(records)
    first_fail = [r for r in records if not r["ok_first_try"]]
    failed = [r for r in records if not (r["exec_ok"] and r["correct"])]
    badcase = Counter(classify_failure(r) for r in failed)
    total_tokens = sum(r["tokens"] for r in records)
    total_cost = sum(r["cost_usd"] for r in records)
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
        "avg_tokens": round(total_tokens / n, 1),
        "total_tokens": total_tokens,
        "cost_usd": round(total_cost, 6),
        "avg_cost_usd": round(total_cost / n, 6),
        "badcase_breakdown": dict(badcase),
        "max_attempts": config.agent.max_attempts,
        "model": config.llm.model,
    }
    if args.llm_judge:
        summary["llm_judge_accuracy"] = round(sum(r["judge_ok"] for r in records) / n, 4)
        summary["judge_disagreement"] = sum(
            1 for r in records if r.get("judge_ok") != r["correct"]
        )

    gates = {}
    if args.min_accuracy is not None:
        gates["min_accuracy"] = {
            "threshold": args.min_accuracy,
            "actual": summary["answer_accuracy"],
            "passed": summary["answer_accuracy"] >= args.min_accuracy,
        }
    if args.min_exec_rate is not None:
        gates["min_exec_rate"] = {
            "threshold": args.min_exec_rate,
            "actual": summary["execution_success_rate"],
            "passed": summary["execution_success_rate"] >= args.min_exec_rate,
        }
    if gates:
        summary["gates"] = gates
        summary["passed_gate"] = all(g["passed"] for g in gates.values())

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
    if summary.get("passed_gate") is False:
        print("[门禁未通过] 指标低于设定阈值", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
