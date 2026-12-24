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
