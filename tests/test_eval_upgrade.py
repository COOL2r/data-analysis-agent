import json
from pathlib import Path

import pytest

from evals.llm_judge import build_judge_messages, parse_judge_response
from evals.run_eval import classify_failure

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_question_banks_expanded_and_valid():
    single = json.loads(
        (PROJECT_ROOT / "evals" / "questions" / "orders.json").read_text(encoding="utf-8")
    )
    multi = json.loads(
        (PROJECT_ROOT / "evals" / "questions" / "orders_multi.json").read_text(encoding="utf-8")
    )
    assert len(single) == 50 and len(multi) == 20
    for bank in (single, multi):
        ids = [q["id"] for q in bank]
        assert len(ids) == len(set(ids))
        assert all(isinstance(q["question"], str) and q["question"].strip() for q in bank)
        assert all(
            q["expect"]["type"] in {"contains", "contains_all", "regex", "number"} for q in bank
        )
        for q in bank:
            kind = q["expect"]["type"]
            value = q["expect"]["value"]
            if kind == "number":
                assert isinstance(value, (int, float))
            elif kind in {"contains", "contains_all"}:
                assert isinstance(value, (str, list))
            else:
                assert isinstance(value, str) and value


def test_classify_failure_categories():
    assert classify_failure({"exec_ok": True, "correct": True}) == ""
    assert classify_failure({"exec_ok": True, "correct": False, "error": None}) == "wrong_answer"
    assert (
        classify_failure(
            {
                "exec_ok": False,
                "correct": False,
                "error": "模型没有输出 ```python 代码块，请只输出一个完整的 python 代码块",
            }
        )
        == "no_code"
    )
    assert (
        classify_failure(
            {
                "exec_ok": False,
                "correct": False,
                "error": "模型没有调用 run_python 工具，也没有输出 python 代码块",
            }
        )
        == "no_code"
    )
    assert (
        classify_failure(
            {"exec_ok": False, "correct": False, "error": "沙箱拒绝执行：禁止导入模块 `os`"}
        )
        == "sandbox_rejected"
    )
    assert (
        classify_failure(
            {"exec_ok": False, "correct": False, "error": "语法错误：invalid syntax（第 1 行）"}
        )
        == "syntax_error"
    )
    assert (
        classify_failure(
            {"exec_ok": False, "correct": False, "error": "执行超时（超过 30 秒），进程已终止"}
        )
        == "timeout"
    )
    assert (
        classify_failure(
            {
                "exec_ok": False,
                "correct": False,
                "error": "ModuleNotFoundError: No module named 'scipy'",
            }
        )
        == "module_error"
    )
    assert (
        classify_failure(
            {"exec_ok": False, "correct": False, "error": "KeyError: 'missing'\n出错位置：第 1 行"}
        )
        == "runtime_error"
    )
    assert classify_failure({"exec_ok": False, "correct": False, "error": None}) == "runtime_error"


def test_parse_judge_response_variants():
    assert parse_judge_response('{"correct": true, "reason": "数值一致"}') == (True, "数值一致")
    fenced = '```json\n{"correct": false, "reason": "答成了华北"}\n```'
    assert parse_judge_response(fenced) == (False, "答成了华北")
    assert parse_judge_response('前缀说明 {"correct": "false", "reason": "x"} 后缀')[0] is False
    assert parse_judge_response('{"correct": "true"}')[0] is True


def test_parse_judge_response_raises_on_garbage():
    with pytest.raises(ValueError):
        parse_judge_response("我觉得是对的")
    with pytest.raises(ValueError):
        parse_judge_response('{"reason": "缺字段"}')


def test_build_judge_messages_contains_question_expect_answer():
    msgs = build_judge_messages(
        "哪个区域最高？", "华东", {"type": "contains", "value": "华东"}, "华东 300"
    )
    assert msgs[0]["role"] == "system" and "JSON" in msgs[0]["content"]
    user = msgs[1]["content"]
    assert "哪个区域最高？" in user and "华东" in user and "代码输出" in user
