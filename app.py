"""Streamlit 前端：streamlit run app.py"""

from __future__ import annotations

import time
from pathlib import Path

import streamlit as st

from data_agent.agent import AgentResult, DataAnalysisAgent
from data_agent.config import PROJECT_ROOT, load_config
from data_agent.llm import LLMClient, LLMError
from data_agent.profiler import DataLoadError
from data_agent.session import ChatSession, ConversationState

DATA_DIR = PROJECT_ROOT / "data"
DEMO_FILES = ["orders.csv", "customers.csv", "products.csv", "regions.csv"]
UPLOAD_DIR = PROJECT_ROOT / "runs" / "uploads"

QUICK_QUESTIONS = {
    "区域销售额对比": "画出各区域销售额的柱状图，并指出销售额最高的区域",
    "月度销售额趋势": "销售额的月度变化趋势如何？画出折线图",
    "品类销售额占比": "各产品类别销售额占比是多少？画出饼图",
    "渠道订单量": "哪个渠道的订单量最多？",
    "会员等级销售额": "结合客户表，各会员等级客户贡献的销售额分别是多少？画出柱状图",
}

st.set_page_config(page_title="Data Analysis Agent", page_icon="📊", layout="wide")


@st.cache_resource
def get_config():
    return load_config()


def demo_files() -> dict[str, Path]:
    files: dict[str, Path] = {}
    for name in DEMO_FILES:
        path = DATA_DIR / name
        if path.exists():
            files[path.stem] = path
    return files


def resolve_data(uploaded, use_demo: bool) -> dict[str, Path]:
    if uploaded:
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        files: dict[str, Path] = {}
        for item in uploaded:
            path = UPLOAD_DIR / Path(item.name).name
            path.write_bytes(item.getvalue())
            files[path.stem] = path
        return files
    if use_demo:
        return demo_files()
    return {}


def _md(text: str) -> str:
    """转义 `$`，避免答案里的金额被 Streamlit 当成 LaTeX 公式渲染。"""
    return text.replace("$", r"\$")


def render_result(result: AgentResult, show_steps: bool = False) -> None:
    with st.container(border=True):
        st.markdown(f"**问：** {_md(result.question)}")
        st.markdown(_md(result.answer))
        for fig in result.figures:
            if Path(fig).exists():
                st.image(fig)
        if not show_steps:
            return
        label = f"执行过程（{len(result.steps)} 次尝试{'，含自修复' if result.repaired else ''}）"
        with st.expander(label):
            for step in result.steps:
                status = "成功" if step.ok else "失败"
                st.markdown(f"**尝试 {step.attempt}：{status}**（{step.duration:.2f}s）")
                if step.code:
                    st.code(step.code, language="python")
                if step.stdout:
                    st.text(f"输出：\n{step.stdout}")
                if step.error:
                    st.error(step.error)


def main() -> None:
    st.title("Data Analysis Agent")
    st.caption("自然语言 → Agent 生成并执行 Python 代码 → 图表与结论")

    if "runs" not in st.session_state:
        st.session_state.runs = []
    if "chat_state" not in st.session_state:
        st.session_state.chat_state = ConversationState()

    config = get_config()
    with st.sidebar:
        st.header("数据")
        uploaded = st.file_uploader(
            "上传 CSV / Excel（可多选，多表自动识别关联键）",
            type=["csv", "xlsx"],
            accept_multiple_files=True,
        )
        use_demo = st.toggle("使用示例数据（orders + 3 张关联维表）", value=not uploaded)
        st.divider()
        st.write(f"模型：`{config.llm.model}`")
        st.write(f"最大尝试次数：{config.agent.max_attempts}")
        st.write(f"执行超时：{config.agent.timeout_seconds:g}s")
        st.write(f"多轮压缩阈值：{config.agent.max_history_chars} 字 / {config.agent.max_history_turns} 轮")
        if st.button("新对话"):
            st.session_state.chat_state = ConversationState()
            st.session_state.runs = []
            st.rerun()
        st.divider()
        show_steps = st.toggle("显示执行过程（调试模式）", value=False, key="show_steps")

    question = st.chat_input("问一个关于数据的问题，例如：各区域销售额排名？")
    using_demo = not uploaded and use_demo and bool(demo_files())
    if not question and using_demo:
        st.caption("快捷提问（示例数据）：")
        cols = st.columns(len(QUICK_QUESTIONS))
        for col, (label, quick_question) in zip(cols, QUICK_QUESTIONS.items()):
            if col.button(label, key=f"quick_{label}"):
                question = quick_question
    if question:
        files = resolve_data(uploaded, use_demo)
        if not files:
            st.warning("请先上传 CSV / Excel 或勾选示例数据")
        else:
            with st.spinner("Agent 分析中…"):
                try:
                    run_dir = PROJECT_ROOT / "runs" / time.strftime("ui_%Y%m%d_%H%M%S")
                    agent = DataAnalysisAgent(LLMClient(config.llm), config.agent)
                    session = ChatSession(agent, state=st.session_state.chat_state)
                    result = session.ask(question, files, run_dir=run_dir)
                except LLMError as exc:
                    st.error(str(exc))
                    result = None
                except DataLoadError as exc:
                    st.error(f"数据文件无法加载：{exc}")
                    result = None
                except ValueError as exc:
                    st.error(f"输入有误：{exc}")
                    result = None
                except Exception as exc:  # noqa: BLE001
                    st.error(f"运行出错：{type(exc).__name__}: {exc}")
                    result = None
            if result is not None:
                st.session_state.runs.insert(0, result)

    chat_state = st.session_state.chat_state
    if chat_state.turns:
        st.caption(
            f"多轮会话：共 {len(chat_state.turns)} 轮，已压缩 {chat_state.compressions} 次"
            f"（摘要覆盖前 {chat_state.compressed_count} 轮；原始问题：{chat_state.original_question[:40]}）"
        )
    for result in st.session_state.runs:
        render_result(result, show_steps)


if __name__ == "__main__":
    main()
