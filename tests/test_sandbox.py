from pathlib import Path

import pytest

from data_agent.sandbox import run_code, validate_code


@pytest.fixture
def sales_csv(tmp_path):
    p = tmp_path / "sales.csv"
    p.write_text("region,revenue\n华东,100\n华北,50\n华东,200\n", encoding="utf-8")
    return p


def test_validate_blocks_os_import():
    err = validate_code("import os\nprint(os.listdir('.'))")
    assert err is not None and "os" in err


def test_validate_blocks_dunder_access():
    assert validate_code("print(().__class__.__bases__)") is not None


def test_validate_blocks_forbidden_builtins():
    assert validate_code("open('a.txt', 'w')") is not None
    assert validate_code("eval('1+1')") is not None


def test_validate_allows_pandas_and_numpy():
    assert validate_code("import pandas as pd\nimport numpy as np\nprint(pd.DataFrame({'a': [1]}).sum())") is None


def test_validate_allows_duckdb_import():
    assert validate_code("import duckdb\nprint(con.sql('SELECT 1').df())") is None


def test_validate_reports_syntax_error():
    err = validate_code("print('hi'")
    assert err is not None and "语法错误" in err


def test_run_code_success(sales_csv):
    code = "print(df.groupby('region')['revenue'].sum().sort_values(ascending=False))"
    res = run_code(code, {"sales": sales_csv}, timeout=60)
    assert res.ok, res.error
    assert "华东" in res.stdout and "300" in res.stdout


def test_run_code_reports_error_with_line(sales_csv):
    res = run_code("print(df['missing'].sum())", {"sales": sales_csv}, timeout=60)
    assert not res.ok
    assert "KeyError" in res.error
    assert "第 1 行" in res.error


def test_run_code_blocks_forbidden_import(sales_csv):
    res = run_code("import os\nprint(os.getcwd())", {"sales": sales_csv}, timeout=60)
    assert not res.ok
    assert "沙箱拒绝执行" in res.error


def test_run_code_timeout(sales_csv):
    res = run_code("while True:\n    pass", {"sales": sales_csv}, timeout=2)
    assert not res.ok
    assert "超时" in res.error


def test_run_code_saves_figure(sales_csv, tmp_path):
    fig_dir = tmp_path / "figs"
    code = (
        "import matplotlib.pyplot as plt\n"
        "df.groupby('region')['revenue'].sum().plot(kind='bar')\n"
        "plt.title('sales')"
    )
    res = run_code(code, {"sales": sales_csv}, timeout=60, figure_dir=fig_dir)
    assert res.ok, res.error
    assert len(res.figures) == 1
    assert Path(res.figures[0]).exists()


def test_run_code_collects_manual_savefig(sales_csv, tmp_path):
    fig_dir = tmp_path / "figs"
    code = (
        "import matplotlib.pyplot as plt\n"
        "fig, ax = plt.subplots()\n"
        "df.groupby('region')['revenue'].sum().plot(kind='bar', ax=ax)\n"
        "plt.savefig('my_chart.png')\n"
        "plt.close()"
    )
    res = run_code(code, {"sales": sales_csv}, timeout=60, figure_dir=fig_dir)
    assert res.ok, res.error
    assert len(res.figures) == 1
    assert Path(res.figures[0]).name == "saved_my_chart.png"
    assert Path(res.figures[0]).exists()


def test_run_code_duckdb_join(tmp_path):
    orders = tmp_path / "orders.csv"
    customers = tmp_path / "customers.csv"
    orders.write_text("customer_id,amount\nC1,10\nC2,20\nC1,5\n", encoding="utf-8")
    customers.write_text("customer_id,level\nC1,金卡\nC2,银卡\n", encoding="utf-8")
    code = (
        'res = con.sql(\'SELECT c.level, SUM(o.amount) AS total FROM "orders" o '
        'JOIN "customers" c ON o.customer_id = c.customer_id GROUP BY c.level ORDER BY total DESC\').df()\n'
        "print(res.to_string(index=False))"
    )
    res = run_code(code, {"orders": orders, "customers": customers}, timeout=60)
    assert res.ok, res.error
    assert "金卡" in res.stdout and "15" in res.stdout and "20" in res.stdout
