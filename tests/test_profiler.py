import pandas as pd
import pytest

from data_agent.profiler import DataLoadError, load_dataframe, profile_files


def test_profile_contains_schema(tmp_path):
    p = tmp_path / "sales.csv"
    p.write_text("region,revenue\n华东,100\n华北,50\n华东,200\n", encoding="utf-8")
    text = profile_files({"sales": p})
    assert "数据集 `sales`" in text
    assert "行数：3，列数：2" in text
    assert "region" in text and "revenue" in text
    assert "取值: 华东, 华北" in text


def test_profile_handles_missing_values(tmp_path):
    p = tmp_path / "sales.csv"
    p.write_text("a,b\n1,\n2,x\n", encoding="utf-8")
    text = profile_files({"sales": p})
    assert "缺失 1" in text


def test_load_missing_file_raises_data_load_error(tmp_path):
    with pytest.raises(DataLoadError, match="数据文件不存在"):
        load_dataframe(tmp_path / "nope.csv")


def test_load_empty_file_raises_data_load_error(tmp_path):
    p = tmp_path / "empty.csv"
    p.write_text("", encoding="utf-8")
    with pytest.raises(DataLoadError, match="数据文件为空"):
        load_dataframe(p)


def test_load_directory_raises_data_load_error(tmp_path):
    with pytest.raises(DataLoadError, match="目录"):
        load_dataframe(tmp_path)


def test_load_gbk_csv(tmp_path):
    p = tmp_path / "gbk.csv"
    pd.DataFrame({"地区": ["华东"], "销售额": [100]}).to_csv(p, index=False, encoding="gbk")
    df = load_dataframe(p)
    assert df["地区"].tolist() == ["华东"]


def test_load_excel(tmp_path):
    p = tmp_path / "sales.xlsx"
    pd.DataFrame({"region": ["华东", "华北"], "revenue": [100, 50]}).to_excel(p, index=False)
    df = load_dataframe(p)
    assert df["revenue"].tolist() == [100, 50]


def test_profile_detects_date_column(tmp_path):
    p = tmp_path / "t.csv"
    p.write_text("date,amount,code\n2025-01-01,10,A1\n2025-01-02,20,A2\n", encoding="utf-8")
    text = profile_files({"t": p})
    date_line = next(line for line in text.splitlines() if line.startswith("- date"))
    assert "日期型（字符串，2025-01-01 ~ 2025-01-02）" in date_line
    code_line = next(line for line in text.splitlines() if line.startswith("- code"))
    assert "日期型" not in code_line


def test_profile_detects_relations_between_tables(tmp_path):
    orders = tmp_path / "orders.csv"
    customers = tmp_path / "customers.csv"
    orders.write_text("order_id,customer_id,amount\n1,C1,10\n2,C2,20\n3,C1,5\n", encoding="utf-8")
    customers.write_text("customer_id,name\nC1,张三\nC2,李四\n", encoding="utf-8")
    text = profile_files({"orders": orders, "customers": customers})
    assert "表关系" in text
    assert "`orders.customer_id` → `customers.customer_id`" in text
    assert "多对一" in text
    assert "主键" in text


def test_single_table_has_no_relation_section(tmp_path):
    p = tmp_path / "s.csv"
    p.write_text("a,b\n1,2\n", encoding="utf-8")
    assert "表关系" not in profile_files({"s": p})
