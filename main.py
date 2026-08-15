"""
Neuro-Pilot Agent - CLI 命令行交互终端

使用方法：
    python main.py
"""
import os
import sys
from pathlib import Path
from dotenv import load_dotenv

# 加载环境变量
load_dotenv()

# 添加项目根目录到系统路径
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.graph.agent import NeuroPilotAgent
from config.logging_config import logger


def print_banner():
    """打印欢迎横幅"""
    banner = r"""
========================================================================
    🧠 Neuro-Pilot: BCI 领域智能研究助理 Agent
    集成文献调研、代码生成、沙盒自反思修复与向量记忆系统
========================================================================
    • 输入你的需求（如 "写一个基于 CSP 的运动想象分类代码" 或 "找最新的 EEG 论文"）
    • 输入 "clear" 清空当前会话记忆
    • 输入 "exit" 或 "quit" 退出程序
========================================================================
"""
    print(banner)


def handle_paper_selection(agent: NeuroPilotAgent, papers: list):
    """处理论文下载选择交互"""
    if not papers:
        return

    print("\n" + "=" * 60)
    print("📚 请选择要下载并入库的论文编号（如 1,2 或 all，输入 0 跳过）:")
    try:
        choice = input("👤 选择 > ").strip()
    except (KeyboardInterrupt, EOFError):
        print("\n跳过选择")
        return

    if choice in ["0", ""]:
        print("⏭️ 跳过下载")
        return

    from src.graph.state import AgentState
    state = AgentState(
        user_query=choice,
        arxiv_results=papers,
        selected_papers=choice,
        intent="find_papers",
    )
    from src.graph.nodes import download_papers
    result_state = download_papers(state)
    print("\n" + result_state.final_answer)


def main():
    """CLI 主交互循环"""
    print_banner()

    agent = NeuroPilotAgent(max_iterations=3)

    while True:
        try:
            print("\n" + "-" * 60)
            user_input = input("👤 你: ").strip()

            if not user_input:
                continue

            if user_input.lower() in ["exit", "quit", "q"]:
                print("\n👋 感谢使用 Neuro-Pilot，再见！")
                break

            if user_input.lower() in ["clear", "cls"]:
                agent.clear_memory()
                print("🧹 当前会话记忆已清空！")
                continue

            print("\n🤖 Neuro-Pilot 正在思考与流式执行...")
            final_answer = ""
            need_paper_selection = False
            papers = []

            for event in agent.stream(user_input):
                node_name = event.get("node", "")
                progress = event.get("progress", "")
                state_snap = event.get("state", {})

                if node_name == "__end__":
                    final_answer = state_snap.get("final_answer", "")
                    need_paper_selection = state_snap.get("need_paper_selection", False)
                    papers = state_snap.get("arxiv_results", [])
                elif node_name == "__error__":
                    final_answer = state_snap.get("final_answer", "执行发生异常")
                else:
                    print(f"  ⚙️ [{node_name}] {progress}")

            # 打印最终回答
            print("\n" + "=" * 60)
            print(final_answer)

            # 如果需要选择论文
            if need_paper_selection and papers:
                handle_paper_selection(agent, papers)

        except KeyboardInterrupt:
            print("\n\n⚠️ 用户中断 (Ctrl+C)，输入 'exit' 退出程序。")
        except Exception as e:
            logger.error(f"交互循环异常: {e}")
            print(f"\n❌ 发生异常: {e}")


if __name__ == "__main__":
    main()