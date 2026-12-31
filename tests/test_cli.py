from data_agent.cli import main


def test_profile_missing_file_returns_2(tmp_path, capsys):
    rc = main(["profile", "--data", str(tmp_path / "nope.csv")])
    assert rc == 2
    assert "数据文件不存在" in capsys.readouterr().err


def test_profile_empty_file_returns_2(tmp_path, capsys):
    p = tmp_path / "empty.csv"
    p.write_text("", encoding="utf-8")
    rc = main(["profile", "--data", str(p)])
    assert rc == 2
    assert "数据文件为空" in capsys.readouterr().err


def test_ask_missing_file_returns_2(tmp_path, capsys):
    rc = main(["ask", "--data", str(tmp_path / "nope.csv"), "-q", "有多少行？"])
    assert rc == 2
    assert "[错误]" in capsys.readouterr().err


def test_ask_invalid_max_attempts_returns_2(tmp_path, capsys):
    p = tmp_path / "sales.csv"
    p.write_text("a\n1\n", encoding="utf-8")
    rc = main(["ask", "--data", str(p), "-q", "有多少行？", "--max-attempts", "0"])
    assert rc == 2
    assert "max-attempts" in capsys.readouterr().err


def test_ask_with_session_persists_multi_turn_state(tmp_path, monkeypatch):
    import json

    import data_agent.cli as cli

    class FakeLLM:
        calls = []

        def __init__(self, config):
            pass

        def chat(self, messages):
            FakeLLM.calls.append(messages)
            if "【数据概况" in messages[-1]["content"]:
                return "```python\nprint(len(df))\n```"
            return "共 2 行。"

    monkeypatch.setattr(cli, "LLMClient", FakeLLM)
    monkeypatch.setattr(cli, "PROJECT_ROOT", tmp_path)
    p = tmp_path / "sales.csv"
    p.write_text("a\n1\n2\n", encoding="utf-8")

    assert cli.main(["ask", "--data", str(p), "-q", "有多少行？", "--session", "sid/1"]) == 0
    assert cli.main(["ask", "--data", str(p), "-q", "那翻倍呢？", "--session", "sid/1"]) == 0

    state_file = tmp_path / "runs" / "sessions" / "sid_1.json"
    assert state_file.exists()
    state = json.loads(state_file.read_text(encoding="utf-8"))
    assert len(state["turns"]) == 2
    assert state["original_question"] == "有多少行？"
    second_turn_prompt = FakeLLM.calls[2][-1]["content"]
    assert "【对话历史（已压缩，仅作参考）】" in second_turn_prompt
    assert "有多少行？" in second_turn_prompt
