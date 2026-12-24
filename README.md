# Data Analysis Agent

自然语言驱动的数据分析 Agent：输入 CSV / Excel 和一个问题，Agent 自主完成
**数据画像 → 生成 Python 分析代码 → 沙箱执行 → 报错自修复 → 图表与结论**。

> 完整的设计思路、架构、实现步骤、评测结果与项目意义见 [docs/开发文档.md](docs/开发文档.md)。

```
用户问题 + 数据文件
   │
   ▼
[profiler] 数据画像（schema / 缺失 / 唯一值 / 数值范围 / 样例）
   │
   ▼
[agent] 循环（最多 max_attempts 次）
   ├─► LLM：只输出一个 ```python 代码块（CodeAct）
   ├─► sandbox.validate_code：AST 静态检查（导入白名单、禁止 dunder / 危险内建）
   ├─► sandbox.run_code：子进程隔离执行（超时终止、异常定位、图表落盘）
   └─► 失败 → 报错 + 标准输出喂回 LLM，生成修复代码
   │
   ▼
[finalize] LLM 基于代码输出总结结论
   │
   ▼
结论 + 图表 + trace.json（每步代码 / 输出 / 错误 / 耗时）
```

## 特性

- **数据画像**：自动提取列类型、缺失、唯一值、数值范围、样例值，并自动识别日期列，压缩成给模型的 schema 上下文
- **多表分析**：多文件输入自动注册为 DuckDB 表（`con`），画像自动探测同名列主外键（值域重合度），模型用 SQL JOIN 求解
- **报错自修复**：执行失败时把 traceback（含出错行号与源码行）和 stdout 喂回模型重试
- **轻量沙箱**：AST 白名单 + 受限 builtins + 子进程隔离 + 超时强杀 + 图表自动保存
- **图表与趋势**：趋势折线图 / 对比柱状图 / 占比饼图，图表自动落盘并在界面展示
- **可观测**：每次运行生成 `trace.json`；CLI 支持 `--json` 输出完整结果
- **评测脚本**：执行成功率 / 答案正确率 / 首轮成功率 / 自修复成功率 / 平均尝试次数
- **两种入口**：CLI 与 Streamlit 前端（上传 CSV / Excel、快捷提问、调试模式查看执行过程）

## 快速开始

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pip install -e .

copy .env.example .env    # 填入 DATA_AGENT_API_KEY（DeepSeek 或任意 OpenAI 兼容服务）
```

CLI：

```powershell
.venv\Scripts\python -m data_agent.cli ask --data data/orders.csv --question "哪个区域的销售额最高？"
.venv\Scripts\python -m data_agent.cli profile --data data/orders.csv

# 多表问答（自动识别关联键，DuckDB SQL JOIN）
.venv\Scripts\python -m data_agent.cli ask --data data/orders.csv data/customers.csv data/products.csv data/regions.csv --question "哪个品牌的销售额最高？"
```

Web UI：

```powershell
.venv\Scripts\python -m streamlit run app.py
```

## 评测

```powershell
# 全部题目（默认 data/orders.csv + evals/questions/orders.json）
.venv\Scripts\python evals/run_eval.py

# 消融：关闭自修复（只允许 1 次尝试），对比首轮成功率与最终成功率
.venv\Scripts\python evals/run_eval.py --max-attempts 1 --out evals/results/no_repair.json
```

评测集为 `data/orders.csv`（600 行合成电商订单数据）上手工标注的 25 道题，覆盖聚合、分组排序、
占比、均值、月份趋势、条件筛选、相关系数等题型。每题校验 `answer + 代码输出` 是否包含期望值。
模型 `deepseek-chat`（temperature=0），2026-12-24 实测结果：

| 配置 | execution_success_rate | answer_accuracy | first_attempt_success_rate | repair_success_rate | avg_attempts |
| --- | --- | --- | --- | --- | --- |
| max_attempts=3（含自修复，`evals/results/with_repair.json`） | 1.00（25/25） | 1.00（25/25） | 0.96（24/25） | 1.00（1/1） | 1.04 |
| max_attempts=1（无自修复基线，`evals/results/no_repair.json`） | 0.96（24/25） | 0.96（24/25） | 0.96（24/25） | — | 1.00 |

q21（相关系数）首次尝试调用了需要 scipy 的 `corr(method='spearman')` 触发
`ModuleNotFoundError`，把报错回传给模型后修复成功；关闭自修复时该题直接失败，自修复把
执行成功率从 96% 提升到 100%。

**跨表评测**（`evals/questions/orders_multi.json`，10 题，输入 `orders + customers + products + regions` 四张表）：

```powershell
.venv\Scripts\python evals\run_eval.py --questions evals\questions\orders_multi.json --data data\orders.csv data\customers.csv data\products.csv data\regions.csv --out evals\results\multi_with_repair.json
```

结果：执行成功率 1.00（10/10）、答案正确率 1.00（10/10），全部首轮通过（平均 3.85s）。模型按画像里
自动探测出的表关系（`orders.customer_id → customers.customer_id` 等 3 条）生成 DuckDB SQL JOIN 求解；
关闭自修复（`--max-attempts 1`）结果相同（`evals/results/multi_no_repair.json`）。

## 测试

```powershell
.venv\Scripts\python -m pytest
```

39 个离线测试（沙箱拦截 / DuckDB JOIN / 超时 / 图表落盘与 savefig 收集 / 数据画像与数据加载错误 / 表关系探测 / Agent 自修复循环 / trace 落盘 / CLI 错误处理 / 评测校验器），不需要 API Key。

## 目录结构

```
data-analysis-agent/
├── app.py                      # Streamlit 前端
├── configs/default.yaml        # 模型与 Agent 配置
├── data/
│   ├── make_demo_data.py       # 生成示例数据（固定随机种子）
│   ├── orders.csv              # 600 行合成电商订单数据
│   ├── customers.csv           # 260 行客户维表（customer_id 主键）
│   ├── products.csv            # 14 行产品维表（product 主键）
│   └── regions.csv             # 5 行区域维表（region 主键）
├── evals/
│   ├── questions/orders.json        # 25 道单表评测题
│   ├── questions/orders_multi.json  # 10 道跨表评测题
│   ├── results/                # 评测原始结果（单表 / 跨表，含自修复 / 无自修复）
│   └── run_eval.py             # 批量评测 + 指标汇总
├── docs/
│   └── 开发文档.md              # 完整开发文档（思路 / 架构 / 实现 / 评测 / 意义）
├── src/data_agent/
│   ├── agent.py                # 核心循环：生成 -> 执行 -> 修复 -> 总结
│   ├── sandbox.py              # AST 静态检查 + 子进程调度
│   ├── sandbox_worker.py       # 沙箱子进程：受限 builtins 执行代码
│   ├── profiler.py             # 数据画像
│   ├── prompts.py              # Prompt 模板
│   ├── llm.py                  # OpenAI 兼容 LLM 客户端
│   ├── config.py               # YAML + .env 配置
│   └── cli.py                  # 命令行入口
└── tests/                      # pytest 离线测试
```

## Roadmap

- [ ] 多表增强：不同名主外键规则（`orders.customer_id → customers.id`）/ 客户数据字典、表多时的 schema 检索
- [ ] 评测集扩充到 50–100 题、多数据集，补充弱模型 / 脏数据场景下的自修复消融
- [ ] 沙箱资源限制加强（内存 / CPU）
- [ ] 多轮追问（对话式分析）
- [ ] Markdown 分析报告导出
