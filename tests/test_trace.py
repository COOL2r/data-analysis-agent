import json

from data_agent.agent import DataAnalysisAgent
from data_agent.config import AgentConfig
from data_agent.llm import ChatResponse
from data_agent.trace import TraceRecorder, Usage


def test_trace_records_parent_child_spans():
    trace = TraceRecorder("agent.run")
    with trace.span("agent.run", "agent") as root:
        with trace.span("llm.call", "llm", parent=root.span_id, attempt=1) as sp:
            sp.attributes["total_tokens"] = 10
        trace.record("profile", "profile", 1.5, parent=root.span_id, tables=1)
    data = trace.to_dict()
    assert data["trace_id"] == trace.trace_id
    names = [s["name"] for s in data["spans"]]
    assert names == ["agent.run", "llm.call", "profile"]
    root_span, llm_span, profile_span = data["spans"]
    assert llm_span["parent_span_id"] == root_span["span_id"]
    assert profile_span["parent_span_id"] == root_span["span_id"]
    assert llm_span["duration_ms"] >= 0 and root_span["duration_ms"] >= 0
    assert root_span["status"] == "ok"


def test_trace_marks_span_as_error_when_exception_raised():
    trace = TraceRecorder()
    try:
        with trace.span("agent.run", "agent"):
            raise RuntimeError("boom")
    except RuntimeError:
        pass
    assert trace.spans[0].status == "error"


def test_usage_accumulates_tokens_and_cost():
    usage = Usage()
    usage.record(
        ChatResponse(prompt_tokens=1_000_000, completion_tokens=0, total_tokens=1_000_000),
        input_price_per_1m=0.27,
        output_price_per_1m=1.10,
    )
    usage.record(
        ChatResponse(prompt_tokens=0, completion_tokens=1_000_000, total_tokens=1_000_000),
        input_price_per_1m=0.27,
        output_price_per_1m=1.10,
    )
    data = usage.to_dict()
    assert data["llm_calls"] == 2
    assert data["total_tokens"] == 2_000_000
    assert abs(data["cost_usd"] - 1.37) < 1e-9


def test_usage_falls_back_to_prompt_plus_completion():
    usage = Usage()
    usage.record(ChatResponse(prompt_tokens=10, completion_tokens=5, total_tokens=0))
    assert usage.total_tokens == 15


def test_agent_result_records_trace_usage_and_spans(tmp_path):
    csv = tmp_path / "sales.csv"
    csv.write_text("region,revenue\n华东,100\n华北,50\n", encoding="utf-8")

    class FakeLLM:
        def chat(self, messages):
            if "【数据概况" in messages[-1]["content"]:
                code = "```python\nprint(df['region'].value_counts().idxmax())\n```"
                return ChatResponse(content=code, prompt_tokens=100, completion_tokens=20, total_tokens=120)
            return ChatResponse(content="华东。", prompt_tokens=50, completion_tokens=10, total_tokens=60)

    run_dir = tmp_path / "run"
    agent = DataAnalysisAgent(FakeLLM(), AgentConfig(max_attempts=1, timeout_seconds=60))
    result = agent.run("哪个区域订单最多？", [str(csv)], run_dir=run_dir)

    assert result.success
    assert result.trace_id
    assert result.usage["llm_calls"] == 2
    assert result.usage["total_tokens"] == 180
    assert result.usage["cost_usd"] > 0
    span_names = [s["name"] for s in result.spans]
    assert span_names[0] == "agent.run"
    assert "profile" in span_names
    assert span_names.count("llm.call") == 2
    assert "sandbox.run" in span_names
    trace = json.loads((run_dir / "trace.json").read_text(encoding="utf-8"))
    assert trace["trace_id"] == result.trace_id
    assert trace["usage"]["total_tokens"] == 180
    assert len(trace["spans"]) == len(result.spans)
