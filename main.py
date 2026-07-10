#!/usr/bin/env python
"""
Neuro-Pilot - BCI 领域全栈式开发与文献分析 Agent

功能：
- 支持向量记忆（持久化，关机不丢失）
- 基于语义检索相关历史
- 跨会话记忆保留
"""
import sys
import os
import uuid

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from dotenv import load_dotenv
load_dotenv()


def print_banner():
    """打印欢迎横幅"""
    print("""
╔══════════════════════════════════════════════════════════════╗
║                    🧠 Neuro-Pilot                           ║
║          BCI 领域全栈式开发与文献分析 Agent                   ║
╚══════════════════════════════════════════════════════════════╝

📌 功能：
   • 搜索论文  - "帮我找最新的脑电解码论文"
   • 生成代码  - "写一个 CSP 分类代码"
   • 读取文件  - "读取 test.py 的内容"
   • 修改代码  - "修改 test.py，添加可视化"
   • 知识问答  - "解释一下 FBCSP 的原理"

📌 特性：
   ✨ 向量记忆 - 关机后记忆不丢失
   ✨ 语义检索 - 自动找到相关的历史对话
   ✨ 跨会话   - 下次打开还能记住

📌 命令：
   • quit/exit  - 退出程序
   • clear      - 清空当前会话记忆
   • stats      - 查看记忆统计
   • help       - 显示帮助信息
""")


def print_help():
    """打印帮助信息"""
    print("""
┌─────────────────────────────────────────────────────────────┐
│ 📖 使用帮助                                                 │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│ 🔍 搜索论文：                                               │
│    "帮我找 EEG 运动想象的最新论文"                           │
│                                                             │
│ 💻 生成代码：                                               │
│    "写一个 CSP 分类代码"                                    │
│    "刚才那个代码加上可视化功能"                              │
│                                                             │
│ 📖 读取/修改文件：                                          │
│    "读取 test.py 的内容"                                    │
│    "修改 test.py，添加交叉验证"                              │
│                                                             │
│ ❓ 知识问答：                                               │
│    "解释 CSP 空间滤波的原理"                                 │
│    "继续说" (接着上一个话题)                                 │
│                                                             │
│ 📝 特殊命令：                                               │
│    clear  - 清空当前会话记忆                                │
│    stats  - 查看记忆统计                                    │
│    help   - 显示此帮助                                      │
│    quit   - 退出程序                                        │
│                                                             │
└─────────────────────────────────────────────────────────────┘
""")


def handle_paper_selection(agent, papers: list) -> str:
    """处理论文选择"""
    print("\n" + "=" * 60)
    print("📥 请选择要下载的论文（输入编号，如 1,3 或 all 或 0 跳过）")
    print("=" * 60)

    while True:
        choice = input("\n你的选择: ").strip().lower()

        if choice == "0" or choice == "跳过":
            return "已跳过论文下载。"

        if choice == "all" or choice == "全部":
            indices = list(range(len(papers)))
        else:
            try:
                indices = [int(i.strip()) - 1 for i in choice.split(",") if i.strip().isdigit()]
            except ValueError:
                print("❌ 输入无效，请重新输入（如 1,3 或 all 或 0）")
                continue

        if not indices:
            print("❌ 请输入有效的编号")
            continue

        print("\n⏳ 正在下载论文...")
        from src.tools.paper_manager import PaperManager, Paper
        from src.tools.registry import create_default_registry

        registry = create_default_registry()
        pm = PaperManager(retriever=registry.get("retriever"))
        paper_objs = [Paper(**p) for p in papers]
        result = pm.download_and_ingest(paper_objs, indices)

        return result


def main():
    """主函数"""
    print_banner()

    # 生成会话 ID（每次启动一个新会话）
    session_id = f"session_{uuid.uuid4().hex[:8]}"

    print("⏳ 正在初始化...")
    try:
        from src.graph.agent import NeuroPilotAgent
        from src.tools.file_manager import FileManager

        agent = NeuroPilotAgent(max_iterations=3, session_id=session_id)
        file_manager = FileManager(work_dir=PROJECT_ROOT)

        # 显示记忆统计
        stats = agent.get_memory_stats()
        print(f"✅ 初始化完成！")
        print(f"   📚 历史对话: {stats['conversation_count']} 条")
        print(f"   📁 文件记录: {stats['file_count']} 条")
        print()
    except Exception as e:
        print(f"❌ 初始化失败: {e}")
        print("请检查 .env 文件中的 API 配置")
        return

    while True:
        try:
            user_input = input("👤 你: ").strip()

            if not user_input:
                continue

            # 特殊命令
            if user_input.lower() in ["quit", "exit", "退出"]:
                print("\n👋 再见！")
                break

            if user_input.lower() in ["clear", "清空"]:
                agent.clear_memory()
                print("\n🗑️ 当前会话记忆已清空\n")
                continue

            if user_input.lower() in ["stats", "统计"]:
                stats = agent.get_memory_stats()
                print(f"\n📊 记忆统计：")
                print(f"   对话记忆: {stats['conversation_count']} 条")
                print(f"   文件记忆: {stats['file_count']} 条\n")
                continue

            if user_input.lower() in ["help", "帮助"]:
                print_help()
                continue

            # 流式调用 Agent（实时显示进度）
            print("\n🤖 Agent:")
            result = None
            try:
                for event in agent.stream(user_input):
                    node = event["node"]
                    progress = event["progress"]

                    # 显示进度（跳过 __end__ 和 __error__）
                    if node not in ("__end__", "__error__"):
                        print(f"   ⏳ {progress}")
                        import sys
                        sys.stdout.flush()

                    # 处理错误
                    if node == "__error__":
                        print(f"   ❌ {progress}")
                        break

                    # 收集最终状态（state 可能是 dict 或 Pydantic 模型）
                    state = event["state"]
                    if node == "__end__":
                        # 兼容 dict 和 Pydantic 模型两种格式
                        if isinstance(state, dict):
                            answer = state.get("final_answer", "")
                            intent = state.get("intent", "")
                            need_sel = state.get("need_paper_selection", False)
                            papers = state.get("arxiv_results", []) if need_sel else []
                            code = state.get("generated_code", "")
                            trace = state.get("trace", [])
                        else:
                            answer = getattr(state, "final_answer", "")
                            intent = getattr(state, "intent", "")
                            need_sel = getattr(state, "need_paper_selection", False)
                            papers = getattr(state, "arxiv_results", []) if need_sel else []
                            code = getattr(state, "generated_code", "")
                            trace = getattr(state, "trace", [])

                        result = {
                            "answer": answer,
                            "intent": intent,
                            "need_paper_selection": need_sel,
                            "papers": papers,
                            "generated_code": code,
                            "trace": trace,
                        }
            except Exception as stream_error:
                print(f"\n❌ Agent 执行出错: {stream_error}")
                import traceback
                traceback.print_exc()
                continue

            if result is None:
                print("❌ Agent 未返回结果")
                continue

            print()  # 空行分隔

            # 处理结果
            print(result["answer"])

            # 如果需要论文选择，处理下载
            if result.get("need_paper_selection"):
                papers = result.get("papers", [])
                if papers:
                    download_result = handle_paper_selection(agent, papers)
                    print(f"\n{download_result}")

            print()

        except KeyboardInterrupt:
            print("\n\n👋 再见！")
            break
        except Exception as e:
            print(f"\n❌ 发生错误: {e}\n")


if __name__ == "__main__":
    main()
