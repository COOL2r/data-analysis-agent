from evals.run_eval import check_expect


def test_contains_accepts_any_value_in_list():
    expect = {"type": "contains", "value": ["2025-07", "7月"]}
    assert check_expect(expect, "销售额最高的是 7 月", "")
    assert check_expect(expect, "", "最高月份 2025-07")
    assert not check_expect(expect, "最高的是 6 月", "")


def test_contains_all():
    expect = {"type": "contains_all", "value": ["电脑", "手机", "家电"]}
    assert check_expect(expect, "前三：电脑、手机、家电", "")
    assert not check_expect(expect, "前三：电脑、手机", "")


def test_number_ignores_thousands_separator_and_uses_tolerance():
    expect = {"type": "number", "value": 1538396.04, "tol": 1.0}
    assert check_expect(expect, "华东销售额 1,538,396.04 元", "")
    assert check_expect(expect, "", "1538396.0")
    assert not check_expect(expect, "总额 100", "")


def test_regex_accepts_percent_variants():
    expect = {"type": "regex", "value": r"5(\.0+)?\s*%|0\.05"}
    assert check_expect(expect, "退货率：5.0000%（30/600）", "")
    assert check_expect(expect, "退货率为 5%", "")
    assert not check_expect(expect, "退货率 6%", "")
