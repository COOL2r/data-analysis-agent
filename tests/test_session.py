from data_agent.agent import DataAnalysisAgent
from data_agent.config import AgentConfig
from data_agent.session import (
    ChatSession,
    ConversationState,
    Turn,
    sanitize_session_id,
    summarize_turns_rule,
)


class ScriptedLLM:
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


def code_reply():
    return "```python\nprint(df['region'].value_counts().idxmax())\n```"


def test_chat_session_passes_history_to_next_turn(tmp_path):
    llm = ScriptedLLM([code_reply(), "华东订单最多。", code_reply(), "华北最少。"])
    agent = DataAnalysisAgent(llm, AgentConfig(max_attempts=1, timeout_seconds=60))
    session = ChatSession(agent)

    r1 = session.ask("哪个区域订单最多？", [str(make_csv(tmp_path))])
    r2 = session.ask("那最少的呢？", [str(make_csv(tmp_path))])

    assert r1.success and r2.success
    assert len(session.state.turns) == 2
    assert session.state.original_question == "哪个区域订单最多？"

    second_turn_user = llm.calls[2][-1]["content"]
    assert "【会话原始问题】" in second_turn_user
    assert "【对话历史（已压缩，仅作参考）】" in second_turn_user
    assert "哪个区域订单最多" in second_turn_user
    assert "华东订单最多" in second_turn_user
    assert "【当前问题】\n那最少的呢？" in second_turn_user


def test_conversation_state_compresses_by_chars_and_keeps_recent(tmp_path):
    state = ConversationState(session_id="s1")
    for i in range(5):
        state.add_turn(Turn(question=f"问题{i}", answer=f"答案{i}" + "细节" * 80, success=True))

    changed = state.maybe_compress(max_chars=200, max_turns=6, keep_recent=2)
    assert changed
    assert state.compressed_count == 3
    assert state.compressions == 1
    assert state.original_question == "问题0"

    history = state.render_history()
    summary_part, recent_part = history.split("【最近对话】")
    assert "问题0" in state.summary and "问题0" in summary_part
    assert "问题0" not in recent_part and "问题1" not in recent_part
    assert "问题3" in recent_part and "问题4" in recent_part

    # 只剩 keep_recent 轮未压缩时不再压缩
    assert state.maybe_compress(max_chars=200, max_turns=6, keep_recent=2) is False

    # 再来两轮后再次压缩：旧摘要 + 新折叠轮次合并
    state.add_turn(Turn(question="问题5", answer="答案5" + "细节" * 80, success=True))
    state.add_turn(Turn(question="问题6", answer="答案6", success=True))
    assert state.maybe_compress(max_chars=200, max_turns=6, keep_recent=2)
    assert state.compressed_count == 5
    assert state.compressions == 2
    assert "问题3" in state.summary and "问题0" in state.summary
    assert "问题5" in state.render_history().split("【最近对话】")[1]


def test_compression_triggered_by_turn_count():
    state = ConversationState()
    for i in range(7):
        state.add_turn(Turn(question=f"q{i}", answer=f"a{i}", success=True))
    assert state.maybe_compress(max_chars=10_000, max_turns=6, keep_recent=2)
    assert state.compressed_count == 5
    assert len(state.pending_turns()) == 2


def test_chat_session_compresses_and_prompt_contains_summary_and_original(tmp_path):
    replies = [
        code_reply(),
        "华东最多。",
        code_reply(),
        "华北最少。",
        code_reply(),
        "还是华东。",
        code_reply(),
        "结论不变。",
    ]
    llm = ScriptedLLM(replies)
    cfg = AgentConfig(
        max_attempts=1,
        timeout_seconds=60,
        max_history_chars=80,
        max_history_turns=10,
        keep_recent_turns=1,
    )
    agent = DataAnalysisAgent(llm, cfg)
    session = ChatSession(agent)
    csv = str(make_csv(tmp_path))
    session.ask("第一问：哪个区域订单最多？", [csv])
    session.ask("第二问：哪个区域最少？", [csv])
    session.ask("第三问：再确认一下。", [csv])

    # 第 3 轮回答完后触发压缩：前 2 轮折进摘要，仅保留最近 1 轮原文
    assert session.state.compressions == 1
    assert session.state.compressed_count == 2
    assert session.state.original_question == "第一问：哪个区域订单最多？"

    # 第 4 轮的 prompt 里应同时出现：原始问题原文、历史摘要、最近对话
    session.ask("第四问：继续。", [csv])
    fourth_user = llm.calls[6][-1]["content"]
    assert "【会话原始问题】" in fourth_user
    assert "第一问：哪个区域订单最多？" in fourth_user
    assert "【历史摘要】" in fourth_user
    summary_part, recent_part = fourth_user.split("【最近对话】")
    assert "第一问：哪个区域订单最多？" in summary_part
    assert "第二问：哪个区域最少？" in summary_part
    assert "第三问：再确认一下。" in recent_part
    assert "第一问：哪个区域订单最多？" not in recent_part


def test_llm_summary_path_and_fallback():
    class SummaryLLM:
        def __init__(self, reply=None, fail=False):
            self.reply = reply
            self.fail = fail
            self.calls = []

        def chat(self, messages):
            self.calls.append(messages)
            if self.fail:
                raise RuntimeError("boom")
            return self.reply

    state = ConversationState()
    for i in range(4):
        state.add_turn(Turn(question=f"问题{i}", answer=f"答案{i}", success=True))

    llm = SummaryLLM(reply="LLM 摘要：用户依次问了问题0到问题3。")
    assert state.maybe_compress(llm=llm, max_chars=10, max_turns=10, keep_recent=2, use_llm=True)
    assert state.summary == "LLM 摘要：用户依次问了问题0到问题3。"
    assert llm.calls and "摘要" in llm.calls[0][0]["content"]
    assert state.compressed_count == 2

    state2 = ConversationState()
    for i in range(4):
        state2.add_turn(Turn(question=f"问题{i}", answer=f"答案{i}", success=True))
    failing = SummaryLLM(fail=True)
    assert state2.maybe_compress(llm=failing, max_chars=10, max_turns=10, keep_recent=2, use_llm=True)
    assert "问题0" in state2.summary  # 回退规则摘要


def test_conversation_state_persistence_roundtrip(tmp_path):
    state = ConversationState(session_id="abc")
    state.add_turn(Turn(question="问1", answer="答1", code="print(1)", success=True, attempts=1, duration=0.5))
    state.add_turn(Turn(question="问2", answer="答2", success=False, attempts=3))
    state.summary = "- 第1轮摘要"
    state.compressed_count = 1
    state.compressions = 2

    path = tmp_path / "sessions" / "abc.json"
    state.save(path)
    loaded = ConversationState.load(path)
    assert loaded.to_dict() == state.to_dict()

    # 非法 compressed_count 会被夹到合法范围
    raw = state.to_dict()
    raw["compressed_count"] = 99
    assert ConversationState.from_dict(raw).compressed_count == 2


def test_sanitize_session_id_and_rule_summary():
    assert sanitize_session_id("my/session 01!") == "my_session_01"
    assert sanitize_session_id("***") == "default"
    text = summarize_turns_rule([Turn(question="问题", answer="答案", success=True)])
    assert text == "- 第1轮｜问：问题｜答：答案｜成功"
