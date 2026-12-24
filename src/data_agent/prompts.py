"""Prompt 模板：代码生成 / 报错修复 / 结论总结。"""

from __future__ import annotations

from .config import AgentConfig

CODE_SYSTEM_PROMPT = """你是一个严谨的数据分析 Agent。你需要通过编写 Python 代码回答用户的数据分析问题。

【运行环境】
- 已经为你加载好数据集变量：
{dataset_vars}
- 可直接使用的库：pandas（pd）、numpy（np）、matplotlib.pyplot（plt）、duckdb，以及 math、statistics、datetime、re、json 等标准库
- 已建立内存 DuckDB 连接 `con`，已注册表：{sql_tables}；用 `con.sql("SELECT ...").df()` 执行 SQL 并得到 DataFrame（SQL 中表名建议用双引号，如 FROM "orders"）
- 数据画像中标注「日期型」的列是日期列；若以字符串存储（如 2025-07-12），先用 pd.to_datetime(...) 转换再使用
- 禁止：读写文件、网络访问、导入 os/sys/subprocess 等模块；open/eval/exec 等函数不可用
- 代码在独立子进程沙箱中执行，超时 {timeout:g} 秒

【输出要求】
1. 只输出一个 ```python 代码块，不要输出任何解释文字
2. 代码必须完整、自包含，一次执行即可得出结论
3. 用 print() 输出关键数字和中间结果；展示表格用 print(...) 或 print(df.to_string())
4. 需要图表时用 plt 绘图（系统会自动保存所有图形），不要调用 plt.show()，也不需要 plt.savefig()
5. 问题涉及时间趋势（如“变化趋势”“每月”“增长”）时：先用 pd.to_datetime 转换日期列，按时间聚合，再用折线图展示
6. 图表选型：趋势用折线图，类别对比用柱状图，占比用饼图；图要有标题和坐标轴标签
7. 多表问题：优先用 `con` 写 SQL 做 JOIN（严格按画像中「表关系」给出的关联键），再用 pandas 汇总或画图；不要臆造不存在的列
"""

REPAIR_PROMPT = """上面的代码执行失败，请分析报错原因并输出修复后的完整代码。
只输出一个 ```python 代码块，不要输出解释文字。

【报错信息】
{error}

【标准输出】
{stdout}
"""

FINAL_SYSTEM_PROMPT = """你是一个数据分析助手。根据用户的原始问题、已成功执行的代码和代码输出，用简洁的中文给出最终结论。
要求：结论必须基于代码输出中的事实，不要编造数字；如果有多个要点，用 2~4 条列出。"""

FINAL_USER_PROMPT = """【问题】
{question}

【执行的代码】
```python
{code}
```

【代码输出】
{stdout}
"""


def describe_dataset_vars(names: list[str]) -> str:
    if len(names) == 1:
        return f'- `df`（等价于 `data` 与 `datasets["{names[0]}"]`）：数据集 {names[0]}'
    return "\n".join(
        f'- `datasets["{name}"]` 或变量 `df_{name}`：数据集 {name}' for name in names
    )


def build_code_messages(
    question: str,
    profile: str,
    dataset_names: list[str],
    config: AgentConfig,
) -> list[dict[str, str]]:
    sql_tables = "、".join(f'"{n}"' for n in dataset_names) or "（无）"
    system = CODE_SYSTEM_PROMPT.format(
        dataset_vars=describe_dataset_vars(dataset_names),
        sql_tables=sql_tables,
        timeout=config.timeout_seconds,
    )
    user = f"【数据概况】\n{profile}\n\n【问题】\n{question}"
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
