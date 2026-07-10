"""
文档入库流水线 - 从文档目录到向量数据库的完整流程

这是 RAG 系统的核心模块，负责将原始文档转换为可检索的向量数据。

完整流程：
┌─────────────┐    ┌─────────────┐    ┌─────────────┐    ┌─────────────┐
│  PDF 文件    │───▶│ 文档加载器   │───▶│ Embedding   │───▶│ ChromaDB    │
│ (28篇论文)   │    │ (提取文本)   │    │ (文本→向量)  │    │ (向量存储)   │
└─────────────┘    └─────────────┘    └─────────────┘    └─────────────┘
                          │
                          ▼
                   ┌─────────────┐
                   │ 文本分块器   │
                   │ (切分文本)   │
                   └─────────────┘

示例运行：
    python scripts/ingest_docs.py dashscope
"""
from pathlib import Path
from config.settings import KNOWLEDGE_BASE_DIR, PAPERS_DIR, DOCS_DIR

from .document_loader import DocumentLoader
from .embedder import EmbeddingFactory
from .retriever import Retriever


class IngestPipeline:
    """
    文档入库流水线

    职责：
    1. 协调 DocumentLoader、EmbeddingFactory、Retriever 三个组件
    2. 将原始文档转换为向量并存入 ChromaDB
    3. 提供简单的查询接口

    使用示例：
        # 创建流水线（使用 DashScope Embedding）
        pipeline = IngestPipeline(embedding_mode="dashscope")

        # 入库所有文档
        results = pipeline.ingest_all()

        # 查询知识库
        answers = pipeline.query("什么是 CSP？")
    """

    def __init__(self, embedding_mode: str = "auto"):
        """
        初始化入库流水线

        Args:
            embedding_mode: Embedding 方案选择
                - "auto": 自动选择（优先 DashScope）
                - "dashscope": 使用阿里通义千问 API（推荐）
                - "deepseek": 使用 DeepSeek API（备用）
                - "local": 使用本地模型（免费，需要下载）
                - "hash": 使用简单哈希（仅测试用）
        """
        # 文档加载器：负责读取 PDF 和文本文件，并切分成小块
        self.loader = DocumentLoader()

        # Embedding 模型：负责将文本转换为向量
        self.embedding = EmbeddingFactory.create(mode=embedding_mode)

        # 检索器：负责与 ChromaDB 交互（写入和查询）
        self.retriever = Retriever(self.embedding)

    def ingest_directory(self, directory: Path) -> int:
        """
        将指定目录下的文档入库

        处理流程：
        1. 扫描目录下的所有 PDF 和文本文件
        2. 提取文本内容（PDF 按页提取）
        3. 将文本切分成小块（默认 1000 字符，重叠 200 字符）
        4. 调用 Embedding API 将文本块转换为向量
        5. 将向量和原始文本存入 ChromaDB

        Args:
            directory: 文档目录路径

        Returns:
            int: 入库的文档块数量

        注意：
        - 这个过程会调用 Embedding API，消耗 token
        - 2453 个文档块约消耗 50 万 token（约 ¥0.35）
        """
        print(f"正在加载文档: {directory}")

        # 步骤 1-3：加载文档并分块
        documents = self.loader.load_and_split(directory)
        print(f"共加载 {len(documents)} 个文档块")

        if documents:
            # 步骤 4-5：生成 Embedding 并存入数据库
            print("正在生成 Embedding 并存入向量数据库...")
            self.retriever.add_documents(documents)
            print("入库完成！")

        return len(documents)

    def ingest_all(self) -> dict[str, int]:
        """
        入库所有知识库文档

        会处理以下目录：
        - knowledge_base/papers_selected/: 精选的 BCI 论文（28 篇）
        - knowledge_base/docs/: 技术文档（如果有）

        Returns:
            dict[str, int]: 各目录入库的文档块数量
                例如: {"papers": 2453, "docs": 0}
        """
        results = {}

        # 入库论文
        if PAPERS_DIR.exists():
            results["papers"] = self.ingest_directory(PAPERS_DIR)

        # 入库技术文档（如果有）
        if DOCS_DIR.exists():
            results["docs"] = self.ingest_directory(DOCS_DIR)

        return results

    def query(self, question: str, top_k: int = 5) -> list[str]:
        """
        查询知识库，返回相关文档片段

        使用场景：
        - 用户提问 "什么是 CSP？"
        - 系统检索知识库，找到最相关的 5 个文档片段
        - 将这些片段作为上下文传给 LLM 生成回答

        Args:
            question: 用户问题
            top_k: 返回的文档片段数量（默认 5）

        Returns:
            list[str]: 相关文档的文本内容列表
        """
        docs = self.retriever.retrieve(question, top_k=top_k)
        return [doc.page_content for doc in docs]


if __name__ == "__main__":
    # 命令行运行：入库所有文档
    # 使用方法: python -m src.rag.ingest_pipeline
    pipeline = IngestPipeline()
    results = pipeline.ingest_all()
    print(f"入库结果: {results}")
