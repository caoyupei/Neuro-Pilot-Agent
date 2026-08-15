"""
Neuro-Pilot Streamlit 前端

功能：
1. 对话界面 - 用户输入问题
2. 论文搜索 - 展示搜索结果，支持选择下载
3. 代码展示 - 语法高亮显示生成的代码
4. 执行结果 - 显示代码执行输出
"""
import streamlit as st
import sys
import os

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from dotenv import load_dotenv
load_dotenv()

from src.graph.agent import NeuroPilotAgent
from src.tools.paper_manager import PaperManager, Paper


# ==================== 页面配置 ====================

st.set_page_config(
    page_title="Neuro-Pilot",
    page_icon="🧠",
    layout="wide",
)

# 自定义样式
st.markdown("""
<style>
    .stApp { max-width: 1200px; margin: 0 auto; }
    .stChatMessage { padding: 1rem; }
    .paper-card {
        background: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)


# ==================== 初始化 ====================

@st.cache_resource
def get_agent():
    """初始化 Agent（缓存）"""
    return NeuroPilotAgent(max_iterations=3)


def init_session_state():
    """初始化会话状态"""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "papers" not in st.session_state:
        st.session_state.papers = []
    if "waiting_selection" not in st.session_state:
        st.session_state.waiting_selection = False


# ==================== 侧边栏 ====================

def render_sidebar():
    """渲染侧边栏"""
    with st.sidebar:
        st.title("🧠 Neuro-Pilot")
        st.markdown("---")

        st.markdown("### 功能说明")
        st.markdown("""
        **支持的任务：**
        - 🔍 **搜索论文** - 搜索 arXiv 最新论文
        - 💻 **生成代码** - 生成 BCI 相关代码
        - 🐛 **调试代码** - 自动修复代码错误
        - ❓ **问答** - 基于知识库回答问题

        **示例输入：**
        - "帮我找最新的脑电解码论文"
        - "写一个 CSP 分类代码"
        - "解释一下 FBCSP 的原理"
        """)

        st.markdown("---")
        st.markdown("### 系统与记忆状态")
        try:
            agent = get_agent()
            stats = agent.get_memory_stats()
            conv_count = stats.get("conversation_count", 0)
            file_count = stats.get("file_count", 0)
        except Exception:
            conv_count, file_count = 0, 0

        st.markdown(f"""
        - **LLM**: qwen-plus
        - **Embedding**: text-embedding-v2
        - **知识库**: 28 篇精选 BCI 论文
        - **对话记忆条数**: `{conv_count}`
        - **文件记忆条数**: `{file_count}`
        """)

        if st.button("🗑️ 清空对话与记忆"):
            try:
                agent = get_agent()
                agent.clear_memory()
            except Exception:
                pass
            st.session_state.messages = []
            st.session_state.papers = []
            st.session_state.waiting_selection = False
            st.rerun()


# ==================== 主界面 ====================

def render_chat():
    """渲染对话界面"""
    st.title("💬 对话")

    # 显示历史消息
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # 论文选择界面
    if st.session_state.waiting_selection and st.session_state.papers:
        render_paper_selection()

    # 用户输入
    if prompt := st.chat_input("输入你的问题..."):
        handle_user_input(prompt)


def render_paper_selection():
    """渲染论文选择界面"""
    st.markdown("---")
    st.markdown("### 📚 选择要下载的论文")

    papers = st.session_state.papers
    selected = []

    for i, paper in enumerate(papers):
        col1, col2 = st.columns([0.1, 0.9])
        with col1:
            if st.checkbox(f"{i+1}", key=f"paper_{i}"):
                selected.append(i)
        with col2:
            st.markdown(f"**{paper['title']}**")
            st.caption(f"{', '.join(paper['authors'][:3])} | {paper['published']}")
            st.caption(f"{paper['abstract'][:150]}...")

    col1, col2, col3 = st.columns(3)
    with col1:
        if st.button("📥 下载选中论文"):
            if selected:
                handle_paper_download(selected)
            else:
                st.warning("请先选择论文")
    with col2:
        if st.button("📥 下载全部"):
            handle_paper_download(list(range(len(papers))))
    with col3:
        if st.button("⏭️ 跳过"):
            st.session_state.waiting_selection = False
            st.session_state.papers = []
            st.rerun()


def handle_user_input(prompt: str):
    """处理用户输入（带实时状态与节点流转跟踪）"""
    # 添加用户消息
    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("user"):
        st.markdown(prompt)

    # 如果正在等待论文选择
    if st.session_state.waiting_selection:
        handle_paper_selection_input(prompt)
        return

    # 正常处理：流式节点跟踪
    with st.chat_message("assistant"):
        agent = get_agent()
        final_answer = ""
        need_paper_selection = False
        papers = []

        with st.status("🧠 Agent 思考与 LangGraph 状态节点流转中...", expanded=True) as status_box:
            for event in agent.stream(prompt):
                node_name = event.get("node", "")
                progress_text = event.get("progress", "")
                state_snap = event.get("state", {})

                if node_name == "__end__":
                    status_box.update(label="✅ 执行完成！", state="complete", expanded=False)
                    final_answer = state_snap.get("final_answer", "")
                    need_paper_selection = state_snap.get("need_paper_selection", False)
                    papers = state_snap.get("arxiv_results", [])
                elif node_name == "__error__":
                    status_box.update(label="❌ 执行出错", state="error", expanded=True)
                    final_answer = state_snap.get("final_answer", "执行发生异常")
                else:
                    st.write(f"⚙️ **节点【{node_name}】**: {progress_text}")

        # 渲染最终结果
        if need_paper_selection:
            st.session_state.papers = papers
            st.session_state.waiting_selection = True
            st.markdown(final_answer)
            st.session_state.messages.append({
                "role": "assistant",
                "content": final_answer,
            })
            st.rerun()
        else:
            st.markdown(final_answer)
            st.session_state.messages.append({
                "role": "assistant",
                "content": final_answer,
            })


def handle_paper_selection_input(prompt: str):
    """处理论文选择输入"""
    # 解析用户选择
    selection = prompt.strip().lower()

    if selection == "0" or selection == "跳过":
        st.session_state.waiting_selection = False
        st.session_state.papers = []
        response = "已跳过论文下载。"
    elif selection in ["all", "全部"]:
        handle_paper_download(list(range(len(st.session_state.papers))))
        return
    else:
        # 尝试解析编号
        try:
            indices = [int(i.strip()) - 1 for i in selection.split(",") if i.strip().isdigit()]
            if indices:
                handle_paper_download(indices)
                return
            else:
                response = "请输入有效的编号，如 `1,3` 或 `all`"
        except:
            response = "请输入有效的编号，如 `1,3` 或 `all`"

    with st.chat_message("assistant"):
        st.markdown(response)
    st.session_state.messages.append({"role": "assistant", "content": response})


def handle_paper_download(indices: list):
    """处理论文下载"""
    with st.spinner("正在下载论文..."):
        try:
            from src.tools.registry import create_default_registry

            papers_data = st.session_state.papers
            paper_objs = [Paper(**p) for p in papers_data]

            registry = create_default_registry()
            pm = PaperManager(retriever=registry.get("retriever"))
            response = pm.download_and_ingest(paper_objs, indices)
        except Exception as e:
            response = f"下载失败: {e}"

        st.session_state.waiting_selection = False
        st.session_state.papers = []

        with st.chat_message("assistant"):
            st.markdown(response)
        st.session_state.messages.append({"role": "assistant", "content": response})


# ==================== 主程序 ====================

def main():
    init_session_state()
    render_sidebar()
    render_chat()


if __name__ == "__main__":
    main()
