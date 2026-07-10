"""
Neuro-Pilot Agent - 支持向量记忆

功能：
- 对话历史持久化存储（向量数据库）
- 文件上下文持久化存储
- 跨会话记忆保留
- 基于语义检索相关记忆
- 流式输出（实时显示中间结果）
"""
from typing import Optional, Generator
from .builder import compile_agent_graph
from .state import AgentState
from src.tools.memory_manager import MemoryManager


class NeuroPilotAgent:
    """Neuro-Pilot BCI 研究助理 Agent"""

    def __init__(self, max_iterations: int = 3, session_id: str = "default"):
        self.graph = compile_agent_graph()
        self.max_iterations = max_iterations
        self.session_id = session_id

        # 初始化记忆管理器
        self.memory = MemoryManager()

    def run(self, query: str) -> dict:
        """
        运行 Agent（使用向量记忆）

        Args:
            query: 用户输入

        Returns:
            {
                "answer": str,
                "intent": str,
                "need_paper_selection": bool,
                "papers": list,
                "generated_code": str,
                "trace": list,
            }
        """
        # 1. 从记忆中检索相关历史
        relevant_history = self.memory.retrieve_conversations(query, n_results=5)

        # 2. 获取最近的对话（保持连续性）
        recent_history = self.memory.get_recent_conversations(n_turns=3, session_id=self.session_id)

        # 3. 合并历史（相关 + 最近）
        combined_history = self._merge_history(relevant_history, recent_history)

        # 4. 获取文件上下文
        current_file = self.memory.get_current_file(session_id=self.session_id)
        file_history = self.memory.get_file_history(session_id=self.session_id)
        file_context = {
            "current_file": current_file,
            "file_history": file_history,
        }

        # 5. 运行 Agent
        initial_state = AgentState(
            user_query=query,
            conversation_history=combined_history,
            file_context=file_context,
            max_iterations=self.max_iterations,
        )

        result = self.graph.invoke(initial_state)

        # 6. 存储本次对话到记忆
        answer = result.get("final_answer", "")
        self.memory.store_conversation(
            user_msg=query,
            assistant_msg=answer,
            session_id=self.session_id,
        )

        # 7. 存储文件操作到记忆
        intent = result.get("intent", "")
        if intent in ["file_read", "file_modify"]:
            file_ctx = result.get("file_context", {})
            current = file_ctx.get("current_file")
            if current:
                self.memory.store_file_operation(
                    file_path=current,
                    operation="读取" if intent == "file_read" else "修改",
                    session_id=self.session_id,
                )

        return {
            "answer": answer,
            "intent": result.get("intent", ""),
            "need_paper_selection": result.get("need_paper_selection", False),
            "papers": result.get("arxiv_results", []) if result.get("need_paper_selection") else [],
            "generated_code": result.get("generated_code", ""),
            "trace": result.get("trace", []),
        }

    def stream(self, query: str) -> Generator[dict, None, None]:
        """
        流式运行 Agent — 实时输出中间结果

        与 run() 的区别：
        - run() 等待全部完成后一次性返回
        - stream() 每完成一个节点就 yield 一次，可以实时展示进度

        Yields:
            {
                "node": str,           # 当前完成的节点名
                "state": dict,         # 当前状态快照
                "progress": str,       # 进度描述
            }

        使用示例：
            for event in agent.stream("写一个 CSP 分类代码"):
                print(f"[{event['node']}] {event['progress']}")
                if event['state'].get('final_answer'):
                    print(event['state']['final_answer'])
        """
        # 1. 准备初始状态（与 run() 相同）
        try:
            relevant_history = self.memory.retrieve_conversations(query, n_results=5)
            recent_history = self.memory.get_recent_conversations(n_turns=3, session_id=self.session_id)
            combined_history = self._merge_history(relevant_history, recent_history)

            current_file = self.memory.get_current_file(session_id=self.session_id)
            file_history = self.memory.get_file_history(session_id=self.session_id)
            file_context = {
                "current_file": current_file,
                "file_history": file_history,
            }
        except Exception as e:
            # 记忆检索失败时，使用空历史（不影响核心功能）
            print(f"   [WARN] 记忆检索失败，使用空历史: {e}")
            combined_history = []
            file_context = {}

        initial_state = AgentState(
            user_query=query,
            conversation_history=combined_history,
            file_context=file_context,
            max_iterations=self.max_iterations,
        )

        # 2. 流式执行图
        final_state = None
        node_progress = {
            "classify_intent": "正在分析意图...",
            "rewrite_query": "正在优化检索查询...",
            "retrieve_knowledge": "正在检索知识库...",
            "search_papers": "正在搜索论文...",
            "download_papers": "正在下载论文...",
            "generate_code": "正在生成代码...",
            "execute_code": "正在执行代码...",
            "reflect_on_error": "正在分析错误...",
            "synthesize_answer": "正在生成回答...",
            "read_file": "正在读取文件...",
            "modify_file": "正在修改文件...",
        }

        try:
            for event in self.graph.stream(initial_state):
                # event 格式: {"node_name": state_dict}
                for node_name, state in event.items():
                    final_state = state
                    yield {
                        "node": node_name,
                        "state": state,
                        "progress": node_progress.get(node_name, f"执行: {node_name}"),
                    }
        except Exception as e:
            # 图执行失败时，yield 错误信息
            yield {
                "node": "__error__",
                "state": {"final_answer": f"执行出错: {e}"},
                "progress": f"出错: {e}",
            }
            return

        # 3. 存储记忆（与 run() 相同）
        if final_state:
            try:
                answer = final_state.get("final_answer", "")
                self.memory.store_conversation(
                    user_msg=query,
                    assistant_msg=answer,
                    session_id=self.session_id,
                )

                intent = final_state.get("intent", "")
                if intent in ["file_read", "file_modify"]:
                    file_ctx = final_state.get("file_context", {})
                    current = file_ctx.get("current_file")
                    if current:
                        self.memory.store_file_operation(
                            file_path=current,
                            operation="读取" if intent == "file_read" else "修改",
                            session_id=self.session_id,
                        )
            except Exception as e:
                print(f"   [WARN] 记忆存储失败: {e}")

            # 最终结果
            yield {
                "node": "__end__",
                "state": final_state,
                "progress": "完成",
            }

    def _merge_history(self, relevant: list, recent: list) -> list:
        """
        合并相关历史和最近历史

        策略：
        1. 最近的历史保持顺序
        2. 相关的历史补充上下文
        3. 去重
        """
        merged = []
        seen_contents = set()

        # 先加最近的（保持顺序）
        for msg in recent:
            content = msg["content"][:100]
            if content not in seen_contents:
                merged.append({
                    "role": msg["role"],
                    "content": msg["content"],
                })
                seen_contents.add(content)

        # 再加相关的（补充上下文）
        for msg in relevant:
            content = msg["content"][:100]
            if content not in seen_contents:
                merged.append({
                    "role": msg["role"],
                    "content": msg["content"],
                })
                seen_contents.add(content)

        # 限制总长度
        return merged[-20:]  # 最多 20 条

    def clear_memory(self):
        """清空当前会话的记忆"""
        self.memory.clear_session(session_id=self.session_id)

    def get_memory_stats(self) -> dict:
        """获取记忆统计"""
        return self.memory.get_memory_stats()
