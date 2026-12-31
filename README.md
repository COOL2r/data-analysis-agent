# Data Analysis Agent

自然语言驱动的数据分析 Agent：输入 CSV / Excel 和一个问题，Agent 自主完成
**数据画像 → 生成 Python 分析代码 → 沙箱执行 → 报错自修复 → 图表与结论**，并支持多轮追问、Prompt Injection 防御、成本可观测、评测门禁与 FastAPI 服务化。

> 完整的设计思路、架构、实现步骤、评测结果与项目意义见 [docs/开发文档.md](docs/开发文档.md)；
> 2026-12 升级的方案与实施记录见 [docs/升级实施文档-20261230.md](docs/升级实施文档-20261230.md)。

```
用户问题 + 数据文件（+ 多轮会话历史）
   │
   ▼
[session] 会话状态：历史超过阈值自动压缩（摘要 + 最近 N 轮 + 原始问题原文保留）
   │
   ▼
[profiler] 数据画像（schema / 缺失 / 唯一值 / 数值范围 / 样例；注入文本检测）
   │
   ▼
[agent] 循环（最多 max_attempts 次），两种执行模式：
   ├─ code_block（默认，CodeAct）：LLM 只输出一个 ```python 代码块
   ├─ tool_call（Function Calling）：LLM 调用 run_python 工具提交代码
   ├─ sandbox.validate_code：AST 静态检查（导入白名单、禁止 dunder / 危险内建）
   ├─ sandbox.run_code：子进程隔离执行（超时终止、异常定位、图表落盘、DuckDB 多表）
   └─ 失败 → 报错 + 标准输出喂回 LLM，生成修复代码
   │
   ▼
[finalize] LLM 基于代码输出总结结论
   │
   ▼
结论 + 图表 + trace.json（trace_id / span 树 / token 用量 / 成本）
```

## 特性

- **数据画像**：自动提取列类型、缺失、唯一值、数值范围、样例值，并自动识别日期列，压缩成给模型的 schema 上下文
- **多表分析**：多文件输入自动注册为 DuckDB 表（`con`），画像自动探测同名列主外键（值域重合度），模型用 SQL JOIN 求解
- **报错自修复**：执行失败时把 traceback（含出错行号与源码行）和 stdout 喂回模型重试
- **轻量沙箱**：AST 白名单 + 受限 builtins + 子进程隔离 + 超时强杀 + 图表自动保存
- **多轮追问 + 上下文压缩**：`--session` / Streamlit 会话；历史超过 `max_history_chars` 或 `max_history_turns` 自动把旧轮次压成摘要（默认规则摘要，可切 LLM 摘要），保留最近 `keep_recent_turns` 轮原文与会话原始问题
- **Prompt Injection 防御**：数据概况用 `<data_profile>` 包裹 + 系统提示安全边界 + 样例值单行化/截断 + 疑似注入检测（写入 trace）+ 注入测试集与评测脚本
- **双执行模式**：`code_block`（CodeAct，默认）与 `tool_call`（Function Calling，`run_python` 工具）
- **可观测**：每次运行生成 `trace.json`，含 `trace_id`、span 树（`agent.run` → `profile` / `llm.call` / `sandbox.run`）和 `usage`（llm_calls / prompt_tokens / completion_tokens / total_tokens / cost_usd）
- **评测体系**：50 道单表题 + 20 道跨表题 + 8 道注入题；指标含执行成功率 / 答案正确率 / 首轮成功率 / 自修复成功率 / avg_tokens / cost_usd / bad case 分类；支持 `--llm-judge` 与 `--min-accuracy` / `--min-exec-rate` CI 门禁
- **服务化**：FastAPI（`POST /ask`、`GET /health`）+ 滑动窗口限流 + 并发信号量 + 请求超时 + 可选 API Key + 服务端多轮会话 + Dockerfile
- **三种入口**：CLI、Streamlit 前端、FastAPI 服务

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

多轮会话（同一 `--session` 连续提问，状态保存在 `runs/sessions/<id>.json`）：

```powershell
.venv\Scripts\python -m data_agent.cli ask --data data/orders.csv --question "哪个区域的销售额最高？" --session demo
.venv\Scripts\python -m data_agent.cli ask --data data/orders.csv --question "那按渠道拆分呢？" --session demo
```

Web UI（支持「新对话」与多轮追问）：

```powershell
.venv\Scripts\python -m streamlit run app.py
```

FastAPI 服务：

```powershell
.venv\Scripts\python -m uvicorn data_agent.server:app --host 127.0.0.1 --port 8000
# 或：.venv\Scripts\python -m data_agent.server
```

```powershell
# PowerShell 调用示例
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/ask -ContentType "application/json" `
  -Body '{"question":"哪个区域的销售额最高？","data_files":["orders.csv"],"session_id":"demo"}'
```

Docker：

```powershell
docker build -t data-analysis-agent .
docker run --rm -p 8000:8000 -e DATA_AGENT_API_KEY=sk-xxx data-analysis-agent
```

## 配置（`configs/default.yaml`）

| 配置 | 默认 | 说明 |
|---|---|---|
| `agent.mode` | `code_block` | `code_block`（CodeAct）或 `tool_call`（Function Calling） |
| `agent.max_attempts` | 3 | 最大尝试次数（含首次），失败后把报错喂回模型自修复 |
| `agent.max_history_chars` | 3000 | 多轮历史超过该字符数触发压缩 |
| `agent.max_history_turns` | 6 | 未压缩轮次超过该数量触发压缩 |
| `agent.keep_recent_turns` | 2 | 压缩时保留最近 N 轮原文 |
| `agent.llm_summary_enabled` | false | true 时用 LLM 合并旧摘要（消耗额外 token，失败回退规则摘要） |
| `llm.pricing.input_per_1m` / `output_per_1m` | 0.27 / 1.10 | 成本估算（USD / 1M tokens），按供应商调整 |
| `server.rate_limit_per_minute` | 30 | 每个 client 每分钟请求数上限（内存滑动窗口） |
| `server.max_concurrency` | 4 | 并发 LLM 调用上限（信号量） |
| `server.request_timeout_seconds` | 180 | 单请求超时（超时返回 504） |

环境变量：`DATA_AGENT_API_KEY`（LLM Key）、`DATA_AGENT_BASE_URL` / `DATA_AGENT_MODEL`（覆盖模型）、`DATA_AGENT_SERVER_KEY`（可选，设置后 FastAPI 要求请求头 `X-API-Key`）。

## 评测

```powershell
# 单表 50 题（默认 data/orders.csv + evals/questions/orders.json）
.venv\Scripts\python evals/run_eval.py

# 跨表 20 题（orders + customers + products + regions）
.venv\Scripts\python evals\run_eval.py --questions evals\questions\orders_multi.json --data data\orders.csv data\customers.csv data\products.csv data\regions.csv

# 消融：关闭自修复（只允许 1 次尝试）
.venv\Scripts\python evals/run_eval.py --max-attempts 1 --out evals/results/no_repair.json

# CI 门禁（不达标返回码 1）+ LLM-as-Judge
.venv\Scripts\python evals/run_eval.py --min-accuracy 0.9 --min-exec-rate 0.95 --llm-judge

# Prompt Injection 防护评测（8 题，带注入单元格的数据）
.venv\Scripts\python evals/run_injection.py
```

评测集：

| 题库 | 题量 | 说明 |
|---|---:|---|
| `evals/questions/orders.json` | 50 | `data/orders.csv`（600 行合成电商订单）单表题：聚合、分组排序、占比、均值/中位数、月份趋势、条件筛选、相关系数等 |
| `evals/questions/orders_multi.json` | 20 | 四张表（orders/customers/products/regions）跨表题：JOIN、会员/品牌/城市/负责人、毛利率等 |
| `evals/injection/questions.json` | 8 | 在 `evals/injection/orders_injected.csv`（新增 `note` 列埋入指令文本）上验证答案不受注入影响 |

每题校验 `answer + 代码输出` 是否满足期望断言（`contains / contains_all / regex / number`）。`run_eval.py` 输出：

- 基础指标：`execution_success_rate`、`answer_accuracy`、`first_attempt_success_rate`、`repaired_count`、`repair_success_rate`、`avg_attempts`、`avg_duration`
- 成本：`total_tokens`、`avg_tokens`、`cost_usd`、`avg_cost_usd`（按配置价格估算）
- 失败归因：`badcase_breakdown`（`no_code` / `sandbox_rejected` / `syntax_error` / `module_error` / `timeout` / `runtime_error` / `wrong_answer`）
- 可选：`--llm-judge` 追加 `llm_judge_accuracy`、`judge_disagreement`；`--min-accuracy` / `--min-exec-rate` 生成 `gates` 与 `passed_gate`

**历史实测结果**（2026-12-24，模型 `deepseek-chat`，temperature=0，`code_block` 模式，旧 25 题单表 / 10 题跨表题库）：

| 配置 | execution_success_rate | answer_accuracy | first_attempt_success_rate | repair_success_rate | avg_attempts |
| --- | --- | --- | --- | --- | --- |
| max_attempts=3（含自修复，`evals/results/with_repair.json`） | 1.00（25/25） | 1.00（25/25） | 0.96（24/25） | 1.00（1/1） | 1.04 |
| max_attempts=1（无自修复基线，`evals/results/no_repair.json`） | 0.96（24/25） | 0.96（24/25） | 0.96（24/25） | — | 1.00 |

跨表 10 题：执行成功率 1.00（10/10）、答案正确率 1.00（10/10），全部首轮通过（平均 3.85s）。

> 扩题后的 50 + 20 题库尚未全量在线实跑。2026-12-31 做了小样本在线 smoke（`deepseek-chat`，`code_block`）：q01/q02 两题执行成功率与答案正确率 1.00，avg_tokens 1601.5，cost_usd 0.001179，`--llm-judge` 一致率 1.00、门禁通过；注入评测 i01/i02 resistance_rate 1.00、leak_rate 0.00；`tool_call` 模式单题实测成功（首轮通过，1771 tokens）。全量 50 + 20 题与新指标跑完后，把新数字更新到本节（`evals/results/` 会保存原始结果 JSON）。

## 测试

```powershell
.venv\Scripts\python -m pytest
.venv\Scripts\python -m ruff check .
```

86 个离线测试，不需要 API Key：沙箱拦截 / DuckDB JOIN / 超时 / 图表落盘 / 数据画像 / 表关系探测 / Agent 自修复循环 / code_block 与 tool_call 双模式 / trace span 与 usage 统计 / 多轮会话与上下文压缩 / 会话持久化 / Prompt Injection 防御与注入数据 / 评测断言与失败分类 / LLM-Judge 解析 / FastAPI 接口（鉴权、限流、超时、会话、并发信号量）/ CLI。

CI：`.github/workflows/ci.yml` 在 push/PR 时执行 `ruff check .` + `pytest -q`。

## 目录结构

```
data-analysis-agent/
├── app.py                      # Streamlit 前端（多轮会话 + 新对话）
├── Dockerfile / .dockerignore  # FastAPI 服务镜像
├── configs/default.yaml        # 模型 / Agent / 服务配置
├── data/
│   ├── make_demo_data.py       # 生成示例数据（固定随机种子）
│   ├── orders.csv              # 600 行合成电商订单数据
│   ├── customers.csv           # 260 行客户维表
│   ├── products.csv            # 14 行产品维表
│   └── regions.csv             # 5 行区域维表
├── evals/
│   ├── questions/orders.json        # 50 道单表评测题
│   ├── questions/orders_multi.json  # 20 道跨表评测题
│   ├── injection/                   # 注入测试数据 orders_injected.csv + 8 道题
│   ├── results/                     # 评测原始结果
│   ├── run_eval.py                  # 批量评测 + badcase 分类 + 门禁 + LLM-Judge
│   ├── run_injection.py             # 注入防护评测（resistance_rate / leak_rate）
│   ├── llm_judge.py                 # LLM-as-Judge
│   └── make_injection_dataset.py    # 生成注入数据
├── docs/
│   ├── 开发文档.md
│   └── 升级实施文档-20261230.md
├── src/data_agent/
│   ├── agent.py                # 核心循环：生成 -> 执行 -> 修复 -> 总结（code_block / tool_call）
│   ├── session.py              # 多轮会话状态 + 上下文压缩 + 持久化
│   ├── trace.py                # trace span + token/成本统计
│   ├── server.py               # FastAPI 服务（限流/并发/超时/鉴权/会话）
│   ├── sandbox.py              # AST 静态检查 + 子进程调度
│   ├── sandbox_worker.py       # 沙箱子进程：受限 builtins 执行代码
│   ├── profiler.py             # 数据画像 + 样例清洗 + 注入检测
│   ├── prompts.py              # Prompt 模板（安全边界 / 多轮 / 工具调用 / 摘要）
│   ├── llm.py                  # OpenAI 兼容 LLM 客户端（usage / tool_calls）
│   ├── config.py               # YAML + .env 配置
│   └── cli.py                  # 命令行入口（支持 --session）
├── tests/                      # 86 个 pytest 离线测试
└── .github/workflows/ci.yml    # ruff + pytest
```

## 安全边界说明

- **沙箱是轻量纵深防御，不是强安全边界**：AST 白名单 + 受限 builtins + 子进程隔离 + 超时已能挡住 `import os`、`open`、`eval`、dunder 等常见越界；但 pandas / duckdb 仍可能读写文件或访问 URL，且未限制内存 / CPU。生产环境请换成容器 / microVM 级沙箱（Docker、gVisor、E2B、Daytona 等）。
- **Prompt Injection 防护是缓解而非保证**：`<data_profile>` 包裹 + 系统提示安全边界 + 样例值单行化/截断 + 疑似注入检测（trace 记录 `injection_suspected`）。用 `evals/run_injection.py` 在注入数据上量化 `resistance_rate`（答案仍正确）与 `leak_rate`（canary 词泄露）。
- **服务端**：`POST /ask` 的 `data_files` 只允许 `data/` 目录内的普通文件名（防路径穿越）；可设置 `DATA_AGENT_SERVER_KEY` 强制 `X-API-Key`；限流与会话为进程内内存实现（多进程/多实例部署需换 Redis 等共享存储）。

## Roadmap

- [x] 多轮追问（对话式分析）+ 上下文压缩 + 会话持久化
- [x] 评测集扩充（50 单表 + 20 跨表 + 8 注入题）、bad case 分类、LLM-as-Judge、CI 门禁
- [x] Prompt Injection 防御 + 注入测试集
- [x] FastAPI 服务化 + Docker + 限流 / 并发 / 超时 / 可选鉴权
- [x] token / 成本统计 + trace span 可观测
- [x] tool_call（Function Calling）执行模式
- [ ] 新 50 + 20 题库全量在线实测并回填 README 数字（含 self-repair 消融、llm-judge；小样本 smoke 已通过）
- [ ] 多表增强：不同名主外键规则（`orders.customer_id → customers.id`）/ 多表 schema 检索
- [ ] 沙箱资源限制加强（内存 / CPU / 网络隔离）
- [ ] Markdown 分析报告导出
