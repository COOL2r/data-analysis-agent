import json

import pytest

from data_agent.agent import DataAnalysisAgent
from data_agent.config import AgentConfig
from data_agent.llm import ChatResponse


class FakeToolLLM:
    """tool_call 模式 fake：chat_with_tools 按脚本返回，chat 用于最终总结。"""

    def __init__(self, tool_replies, final_replies=None):
        self.tool_replies = list(tool_replies)
        self.final_replies = list(final_replies or [])
        self.tool_calls = []
        self.chat_calls = []

    def chat_with_tools(self, messages, tools, tool_choice="auto"):
        self.tool_calls.append(
            {"messages": [dict(m) for m in messages], "tools": tools, "tool_choice": tool_choice}
        )
        if not self.tool_replies:
            raise AssertionError("chat_with_tools 调用次数超出预期")
        return self.tool_replies.pop(0)

    def chat(self, messages):
        self.chat_calls.append(messages)
        if not self.final_replies:
            raise AssertionError("chat 调用次数超出预期")
        return self.final_replies.pop(0)


def make_csv(tmp_path):
    p = tmp_path / "sales.csv"
    p.write_text("region,revenue\n华东,100\n华北,50\n华东,200\n", encoding="utf-8")
    return p


def tool_reply(code, call_id="call_1", content=""):
    args = json.dumps({"code": code}, ensure_ascii=False)
    return ChatResponse(
        content=content,
        tool_calls=[{"id": call_id, "name": "run_python", "arguments": args}],
        prompt_tokens=100,
        completion_tokens=20,
        total_tokens=120,
    )


def test_tool_mode_success_first_try(tmp_path):
    llm = FakeToolLLM(
        [tool_reply("print(df.groupby('region')['revenue'].sum())")],
        ["华东销售额最高，为 300。"],
    )
    agent = DataAnalysisAgent(llm, AgentConfig(max_attempts=3, timeout_seconds=60, mode="tool_call"))
    result = agent.run("哪个区域销售额最高？", [str(make_csv(tmp_path))])

    assert result.success and not result.repaired
    assert len(result.steps) == 1 and result.steps[0].ok
    assert "华东" in result.answer
    call = llm.tool_calls[0]
    assert call["tool_choice"] == "auto"
    assert call["tools"][0]["function"]["name"] == "run_python"
    assert call["messages"][0]["role"] == "system"
    assert "run_python" in call["messages"][0]["content"]
    assert "安全边界" in call["messages"][0]["content"]
    # finalize 调用的 user 消息里应有代码输出
    assert "300" in llm.chat_calls[0][-1]["content"]
    # 用量统计：1 次 tool 调用（带 usage）+ 1 次 finalize 调用（fake 返回 str，无 usage）
    assert result.usage["llm_calls"] == 2
    assert result.usage["total_tokens"] == 120


def test_tool_mode_repairs_after_execution_error(tmp_path):
    llm = FakeToolLLM(
        [
            tool_reply("print(df['missing'].sum())", "call_1"),
            tool_reply("print(df.groupby('region')['revenue'].sum())", "call_2"),
        ],
        ["修复后得到：华东最高。"],
    )
    agent = DataAnalysisAgent(llm, AgentConfig(max_attempts=3, timeout_seconds=60, mode="tool_call"))
    result = agent.run("哪个区域销售额最高？", [str(make_csv(tmp_path))])

    assert result.success and result.repaired
    assert len(result.steps) == 2
    assert not result.steps[0].ok and result.steps[1].ok

    second_messages = llm.tool_calls[1]["messages"]
    assert any(m["role"] == "assistant" and m.get("tool_calls") for m in second_messages)
    tool_msg = next(m for m in second_messages if m["role"] == "tool")
    assert tool_msg["tool_call_id"] == "call_1"
    assert "KeyError" in tool_msg["content"]


def test_tool_mode_invalid_arguments_json_then_repair(tmp_path):
    bad = ChatResponse(
        content="",
        tool_calls=[{"id": "call_x", "name": "run_python", "arguments": "{not json"}],
        total_tokens=10,
    )
    good = tool_reply("print(len(df))", "call_y")
    llm = FakeToolLLM([bad, good], ["共 3 行。"])
    agent = DataAnalysisAgent(llm, AgentConfig(max_attempts=3, timeout_seconds=60, mode="tool_call"))
    result = agent.run("有多少行？", [str(make_csv(tmp_path))])

    assert result.success and result.repaired
    assert len(result.steps) == 2
    assert "参数" in result.steps[0].error
    second_messages = llm.tool_calls[1]["messages"]
    tool_msg = next(m for m in second_messages if m["role"] == "tool")
    assert "参数解析失败" in tool_msg["content"]
    assert tool_msg["tool_call_id"] == "call_x"


def test_tool_mode_missing_code_field_is_rejected(tmp_path):
    bad = ChatResponse(
        content="",
        tool_calls=[{"id": "call_x", "name": "run_python", "arguments": '{"script": "print(1)"}'}],
    )
    llm = FakeToolLLM([bad], [])
    agent = DataAnalysisAgent(llm, AgentConfig(max_attempts=1, timeout_seconds=60, mode="tool_call"))
    result = agent.run("有多少行？", [str(make_csv(tmp_path))])

    assert not result.success
    assert "code" in result.steps[0].error


def test_tool_mode_no_tool_call_fails(tmp_path):
    llm = FakeToolLLM([ChatResponse(content="我认为是华东。")], [])
    agent = DataAnalysisAgent(llm, AgentConfig(max_attempts=1, timeout_seconds=60, mode="tool_call"))
    result = agent.run("哪个区域销售额最高？", [str(make_csv(tmp_path))])

    assert not result.success
    assert "没有调用" in result.steps[0].error
    assert "没有调用" in result.answer


def test_tool_mode_falls_back_to_code_block_in_content(tmp_path):
    llm = FakeToolLLM(
        [ChatResponse(content="```python\nprint(len(df))\n```")],
        ["共 3 行。"],
    )
    agent = DataAnalysisAgent(llm, AgentConfig(max_attempts=1, timeout_seconds=60, mode="tool_call"))
    result = agent.run("有多少行？", [str(make_csv(tmp_path))])

    assert result.success and not result.repaired
    assert len(result.steps) == 1 and result.steps[0].code == "print(len(df))"


def test_tool_mode_requires_chat_with_tools(tmp_path):
    class ChatOnly:
        def chat(self, messages):
            return "x"

    agent = DataAnalysisAgent(ChatOnly(), AgentConfig(max_attempts=1, mode="tool_call"))
    with pytest.raises(ValueError, match="chat_with_tools"):
        agent.run("q", [str(make_csv(tmp_path))])


def test_unknown_mode_raises(tmp_path):
    agent = DataAnalysisAgent(FakeToolLLM([]), AgentConfig(max_attempts=1, mode="unknown"))
    with pytest.raises(ValueError, match="不支持"):
        agent.run("q", [str(make_csv(tmp_path))])
