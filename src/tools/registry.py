"""
工具注册表 - 统一管理所有工具
"""
from typing import Any, Callable, Optional
from .arxiv_search import ArxivSearchTool
from .code_generator import CodeGeneratorTool
from .code_executor import CodeExecutorTool


class ToolRegistry:
    """工具注册表"""

    def __init__(self):
        self._tools: dict[str, Any] = {}

    def register(self, name: str, tool: Any) -> None:
        """注册工具"""
        self._tools[name] = tool

    def get(self, name: str) -> Optional[Any]:
        """获取工具"""
        return self._tools.get(name)

    def list_tools(self) -> list[str]:
        """列出所有工具名称"""
        return list(self._tools.keys())

    def get_all(self) -> dict[str, Any]:
        """获取所有工具"""
        return self._tools.copy()


def _create_retriever():
    """创建 RAG 检索器实例"""
    try:
        from src.rag.embedder import EmbeddingFactory
        from src.rag.retriever import Retriever

        embedding = EmbeddingFactory.create(mode="auto")
        return Retriever(embedding=embedding)
    except Exception as e:
        print(f"[WARN] 检索器初始化失败: {e}")
        return None


def create_default_registry() -> ToolRegistry:
    """创建默认工具注册表"""
    registry = ToolRegistry()

    # 注册工具
    registry.register("arxiv_search", ArxivSearchTool())
    registry.register("code_generator", CodeGeneratorTool())
    registry.register("code_executor", CodeExecutorTool())

    # 注册 RAG 检索器
    retriever = _create_retriever()
    if retriever is not None:
        registry.register("retriever", retriever)

    return registry
