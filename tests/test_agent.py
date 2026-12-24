import pytest

from data_agent.agent import DataAnalysisAgent, extract_code
from data_agent.config import AgentConfig


class ScriptedLLM:
    """按顺序返回预设回复的假 LLM，用于离线测试 Agent 循环。"""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def chat(self, messages):
        self.calls.append(list(messages))
        if not self.replies:
            raise AssertionError("LLM 调用次数超出预期")
        return self.replies.pop(0)


def make_csv(tmp_path):
    p = tmp_path / "sales.csv"
    p.write_text("region,revenue\n华东,100\n华北,50\n华东,200\n", encoding="utf-8")
    return p


def test_extract_code():
    assert extract_code("```python\nprint(1)\n```") == "print(1)"
    assert extract_code("```\nprint(1)\n```") == "print(1)"
    assert extract_code("no code here") is None


def test_agent_repairs_after_execution_error(tmp_path):
    llm = ScriptedLLM(
        [
            "```python\nprint(df['missing'].sum())\n```",
            "```python\nprint(df.groupby('region')['revenue'].sum())\n```",
            "华东区域销售额最高，为 300。",
        ]
    )
    agent = DataAnalysisAgent(llm, AgentConfig(max_attempts=3, timeout_seconds=60))
    result = agent.run("哪个区域销售额最高？", [str(make_csv(tmp_path))])

    assert result.success and result.repaired
    assert len(result.steps) == 2
    assert not result.steps[0].ok and result.steps[1].ok
    assert "华东" in result.answer
    repair_msg = llm.calls[1][-1]["content"]
    assert "KeyError" in repair_msg


def test_agent_fails_after_max_attempts(tmp_path):
    llm = ScriptedLLM(["```python\nraise ValueError('boom')\n```"])
    agent = DataAnalysisAgent(llm, AgentConfig(max_attempts=1, timeout_seconds=60))
    result = agent.run("q", [str(make_csv(tmp_path))])

    assert not result.success and not result.repaired
    assert len(result.steps) == 1
    assert "ValueError" in result.answer


def test_agent_handles_missing_code_block(tmp_path):
    llm = ScriptedLLM(
        [
            "抱歉，我无法回答。",
            "```python\nprint(len(df))\n```",
            "共有 3 行数据。",
        ]
    )
    agent = DataAnalysisAgent(llm, AgentConfig(max_attempts=2, timeout_seconds=60))
    result = agent.run("有多少行？", [str(make_csv(tmp_path))])

    assert result.success and result.repaired
    assert result.steps[0].code == ""
    assert "没有输出" in result.steps[0].error


def test_agent_writes_trace(tmp_path):
    llm = ScriptedLLM(["```python\nprint(len(df))\n```", "3 行"])
    agent = DataAnalysisAgent(llm, AgentConfig(max_attempts=1, timeout_seconds=60))
    run_dir = tmp_path / "run"
    result = agent.run("有多少行？", [str(make_csv(tmp_path))], run_dir=run_dir)

    assert result.success
    assert (run_dir / "trace.json").exists()


def test_agent_rejects_empty_data_files():
    agent = DataAnalysisAgent(ScriptedLLM([]), AgentConfig(max_attempts=1))
    with pytest.raises(ValueError, match="至少需要一个数据文件"):
        agent.run("有多少行？", [])


def test_agent_rejects_invalid_max_attempts(tmp_path):
    agent = DataAnalysisAgent(ScriptedLLM([]), AgentConfig(max_attempts=0))
    with pytest.raises(ValueError, match="max_attempts"):
        agent.run("有多少行？", [str(make_csv(tmp_path))])


def test_build_code_messages_includes_sql_tables():
    from data_agent.prompts import build_code_messages

    messages = build_code_messages("问题", "画像", ["orders", "customers"], AgentConfig())
    system = messages[0]["content"]
    assert '"orders"' in system and '"customers"' in system
    assert "con" in system and "duckdb" in system
