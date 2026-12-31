from types import SimpleNamespace

from data_agent.llm import ChatResponse, as_chat_response, parse_completion_response


def _fake_completion(content="hi", usage=(10, 5), tool_calls=None, model="deepseek-chat"):
    message = SimpleNamespace(content=content, tool_calls=tool_calls)
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message)],
        model=model,
        usage=SimpleNamespace(
            prompt_tokens=usage[0], completion_tokens=usage[1], total_tokens=sum(usage)
        ),
    )


def test_parse_completion_response_extracts_usage():
    resp = parse_completion_response(_fake_completion("hello", usage=(120, 30)))
    assert isinstance(resp, ChatResponse)
    assert resp.content == "hello"
    assert (resp.prompt_tokens, resp.completion_tokens, resp.total_tokens) == (120, 30, 150)
    assert resp.model == "deepseek-chat"


def test_parse_completion_response_normalizes_tool_calls():
    tc = SimpleNamespace(
        id="call_1",
        function=SimpleNamespace(name="run_python", arguments='{"code": "print(1)"}'),
    )
    resp = parse_completion_response(_fake_completion(content=None, tool_calls=[tc]))
    assert resp.content == ""
    assert resp.tool_calls == [
        {"id": "call_1", "name": "run_python", "arguments": '{"code": "print(1)"}'}
    ]


def test_parse_completion_response_without_usage():
    raw = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="ok", tool_calls=None))],
        model="m",
        usage=None,
    )
    resp = parse_completion_response(raw)
    assert resp.content == "ok"
    assert resp.total_tokens == 0


def test_as_chat_response_wraps_str_and_keeps_instance():
    resp = as_chat_response("abc")
    assert resp.content == "abc" and resp.total_tokens == 0
    assert as_chat_response(resp) is resp
