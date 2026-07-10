"""
检索器模块 - 从向量数据库中检索相关文档

核心功能：
1. 将文档存入向量数据库（ChromaDB）
2. 根据用户查询，检索语义最相似的文档
3. 返回 top-k 个最相关的文档片段

支持两种检索模式：
- Dense Retrieval（向量检索）：语义理解，适合同义词/释义
- Hybrid Retrieval（混合检索）：BM25 + Dense + RRF 融合，兼顾关键词精确匹配和语义理解

工作原理：
- 文档 → Embedding 模型 → 向量 → 存入 ChromaDB
- 用户查询 → Embedding 模型 → 查询向量 → 与数据库中的向量计算相似度 → 返回最相似的文档

混合检索原理（Hybrid Retrieval）：
- BM25：基于词频的经典检索，擅长精确关键词匹配
- Dense：基于向量的语义检索，擅长理解同义词和上下文
- RRF（Reciprocal Rank Fusion）：融合两种检索的排名，取长补短

为什么需要混合检索？
- 纯 Dense 检索可能漏掉包含精确关键词的文档
- 纯 BM25 检索无法理解同义词（"EEG" 和 "脑电" 是不同词）
- 混合检索结合两者优势，通常比单一检索效果更好
"""
from typing import Optional
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from config.settings import CHROMA_PERSIST_DIR, CHROMA_COLLECTION_NAME, RAG_TOP_K


class Retriever:
    """
    向量数据库检索器

    职责：
    1. 管理与 ChromaDB 的连接
    2. 将文档写入数据库（带 Embedding）
    3. 根据查询检索相似文档

    使用示例：
        embedding = DashScopeEmbedding()  # 创建 Embedding 模型
        retriever = Retriever(embedding)  # 创建检索器

        # 添加文档
        retriever.add_documents(documents)

        # 检索
        results = retriever.retrieve("什么是 CSP？")
    """

    def __init__(self, embedding: Embeddings, top_k: int = RAG_TOP_K):
        """
        初始化检索器

        Args:
            embedding: Embedding 模型实例，用于将文本转换为向量
                      （例如 DashScopeEmbedding、OpenAIEmbeddings 等）
            top_k: 默认返回的文档数量（默认从配置读取，通常为 5）
        """
        self.embedding = embedding
        self.top_k = top_k
        self._vectorstore = None  # 延迟初始化，首次使用时才连接数据库

    def _get_vectorstore(self):
        """
        获取或创建向量数据库连接（懒加载模式）

        说明：
        - 使用懒加载，避免在导入模块时就连接数据库
        - 首次调用时创建 ChromaDB 连接，后续调用直接返回缓存的连接
        - ChromaDB 会自动加载 persist_directory 中的已有数据

        Returns:
            Chroma: LangChain 的 ChromaDB 包装器实例
        """
        if self._vectorstore is None:
            from langchain_chroma import Chroma

            # 创建 ChromaDB 连接
            # - collection_name: 数据库中的集合名称（类似数据库表名）
            # - embedding_function: 用于将文本转换为向量的模型
            # - persist_directory: 数据持久化目录（数据保存在这个文件夹中）
            self._vectorstore = Chroma(
                collection_name=CHROMA_COLLECTION_NAME,
                embedding_function=self.embedding,
                persist_directory=CHROMA_PERSIST_DIR,
            )
        return self._vectorstore

    def add_documents(self, documents: list[Document], batch_size: int = 5000) -> list[str]:
        """
        将文档添加到向量数据库（分批处理）

        处理流程：
        1. 将文档列表按 batch_size 分成多个批次
        2. 每个批次调用 ChromaDB 的 add_documents 方法
        3. ChromaDB 会自动调用 embedding 模型将文本转换为向量
        4. 向量和原始文本一起存入数据库

        Args:
            documents: LangChain Document 对象列表
                      每个 Document 包含 page_content（文本）和 metadata（元数据）
            batch_size: 每批处理的文档数量
                       （ChromaDB 限制单批最多 5461 个，所以需要分批）

        Returns:
            list[str]: 所有文档的 ID 列表

        注意：
        - 这个过程会调用 Embedding API，消耗 token
        - 2453 个文档块大约消耗 50 万 token
        """
        vectorstore = self._get_vectorstore()
        all_ids = []

        # 分批处理，避免超出 ChromaDB 的批次大小限制
        total_batches = (len(documents) + batch_size - 1) // batch_size
        for i in range(0, len(documents), batch_size):
            batch = documents[i:i + batch_size]
            batch_num = i // batch_size + 1
            print(f"  处理批次 {batch_num}/{total_batches} ({len(batch)} 个文档)")

            # 调用 ChromaDB 添加文档
            # 内部会：文本 → embedding.embed_documents() → 向量 → 存入数据库
            ids = vectorstore.add_documents(batch)
            all_ids.extend(ids)

        return all_ids

    def retrieve(self, query: str, top_k: Optional[int] = None) -> list[Document]:
        """
        检索与查询语义最相似的文档

        检索流程：
        1. 用户输入查询文本（如 "什么是 CSP？"）
        2. 调用 Embedding 模型将查询转换为向量
        3. 与数据库中的所有向量计算余弦相似度
        4. 返回相似度最高的 top_k 个文档

        Args:
            query: 用户查询文本
            top_k: 返回的文档数量（默认使用初始化时设置的值）

        Returns:
            list[Document]: 最相关的文档列表，按相似度降序排列

        示例：
            results = retriever.retrieve("CSP 空间滤波方法")
            for doc in results:
                print(doc.page_content)  # 文档内容
                print(doc.metadata)      # 元数据（来源、页码等）
        """
        vectorstore = self._get_vectorstore()
        k = top_k or self.top_k

        # similarity_search: 内部会将 query 转换为向量，然后计算相似度
        return vectorstore.similarity_search(query, k=k)

    def retrieve_with_scores(
        self, query: str, top_k: Optional[int] = None
    ) -> list[tuple[Document, float]]:
        """
        检索文档并返回相似度分数

        与 retrieve() 的区别：
        - retrieve() 只返回文档
        - retrieve_with_scores() 同时返回文档和相似度分数

        Args:
            query: 用户查询文本
            top_k: 返回的文档数量

        Returns:
            list[tuple[Document, float]]: (文档, 相似度分数) 的列表
                - 相分数范围：0 到 1（1 表示完全相似，0 表示完全不相关）
                - 按相似度降序排列

        示例：
            results = retriever.retrieve_with_scores("CSP 方法")
            for doc, score in results:
                print(f"相似度: {score:.4f}")
                print(f"内容: {doc.page_content[:100]}")
        """
        vectorstore = self._get_vectorstore()
        k = top_k or self.top_k

        # similarity_search_with_relevance_scores: 返回文档和相似度分数
        return vectorstore.similarity_search_with_relevance_scores(query, k=k)


class HybridRetriever:
    """
    混合检索器 — BM25 + Dense Retrieval + RRF 融合

    原理：
    ┌─────────────┐     ┌─────────────┐
    │   BM25 检索  │     │  Dense 检索  │
    │ (关键词匹配) │     │ (语义理解)   │
    └──────┬──────┘     └──────┬──────┘
           │                   │
           ▼                   ▼
    ┌─────────────────────────────────┐
    │      RRF (排名融合)             │
    │  score = Σ 1/(k + rank_i)      │
    └──────────────┬──────────────────┘
                   │
                   ▼
           ┌──────────────┐
           │  最终结果     │
           │  (top-k)     │
           └──────────────┘

    RRF 公式：score(d) = Σ 1 / (k + rank_i(d))
    - k=60（经验常数，原始论文推荐值）
    - rank_i(d)：文档 d 在第 i 个检索器中的排名
    - 分数越高，排名越靠前

    使用示例：
        dense_retriever = Retriever(embedding)
        hybrid = HybridRetriever(dense_retriever, k=60)
        hybrid.build_bm25_index(documents)  # 构建 BM25 索引
        results = hybrid.retrieve("CSP 方法", top_k=5)
    """

    def __init__(self, dense_retriever: Retriever, k: int = 60):
        """
        初始化混合检索器

        Args:
            dense_retriever: Dense 检索器实例
            k: RRF 公式中的常数（默认 60，原始论文推荐值）
        """
        self.dense_retriever = dense_retriever
        self.k = k
        self._bm25 = None
        self._bm25_docs = []  # BM25 索引对应的文档列表

    def build_bm25_index(self, documents: list[Document]) -> None:
        """
        构建 BM25 索引

        BM25 需要预先对文档进行分词建索引。
        建议在入库时同步构建，或在首次检索前构建。

        Args:
            documents: 文档列表（从 ChromaDB 加载或从文件加载）
        """
        from rank_bm25 import BM25Okapi
        import jieba

        self._bm25_docs = documents

        # 对文档进行分词
        # jieba 是中文分词库，对中文文本效果好
        tokenized_docs = []
        for doc in documents:
            # 中文分词 + 英文按空格分词
            tokens = list(jieba.cut(doc.page_content))
            tokenized_docs.append(tokens)

        self._bm25 = BM25Okapi(tokenized_docs)

    def _rrf_fusion(
        self,
        bm25_results: list[tuple[Document, int]],  # (文档, 排名)
        dense_results: list[tuple[Document, int]],  # (文档, 排名)
        top_k: int,
    ) -> list[Document]:
        """
        RRF（Reciprocal Rank Fusion）排名融合

        公式：score(d) = Σ 1 / (k + rank_i(d))

        举例：
        - 文档 A 在 BM25 排名第 1，Dense 排名第 3
          score = 1/(60+1) + 1/(60+3) = 0.0164 + 0.0159 = 0.0323
        - 文档 B 在 BM25 排名第 3，Dense 排名第 1
          score = 1/(60+3) + 1/(60+1) = 0.0159 + 0.0164 = 0.0323
        - 文档 C 只在 BM25 排名第 2
          score = 1/(60+2) = 0.0161

        结果：A 和 B 并列第一（两个检索器都认为相关）
              C 排第三（只有一个检索器认为相关）

        Args:
            bm25_results: BM25 检索结果 (文档, 排名)
            dense_results: Dense 检索结果 (文档, 排名)
            top_k: 返回前 k 个结果

        Returns:
            融合后的文档列表
        """
        # 用文档内容的前 100 字符作为去重 key
        scores: dict[str, float] = {}
        doc_map: dict[str, Document] = {}

        for doc, rank in bm25_results:
            key = doc.page_content[:100]
            scores[key] = scores.get(key, 0) + 1.0 / (self.k + rank)
            doc_map[key] = doc

        for doc, rank in dense_results:
            key = doc.page_content[:100]
            scores[key] = scores.get(key, 0) + 1.0 / (self.k + rank)
            doc_map[key] = doc

        # 按 RRF 分数降序排列
        sorted_keys = sorted(scores.keys(), key=lambda k: scores[k], reverse=True)

        return [doc_map[k] for k in sorted_keys[:top_k]]

    def retrieve(self, query: str, top_k: int = 5) -> list[Document]:
        """
        混合检索 — BM25 + Dense + RRF

        步骤：
        1. BM25 检索（关键词匹配）
        2. Dense 检索（语义理解）
        3. RRF 融合排名
        4. 返回 top_k 结果

        Args:
            query: 用户查询
            top_k: 返回的文档数量

        Returns:
            融合后的文档列表
        """
        import jieba

        # 1. Dense 检索（语义理解）
        dense_docs = self.dense_retriever.retrieve(query, top_k=top_k * 2)
        dense_ranked = [(doc, rank) for rank, doc in enumerate(dense_docs, 1)]

        # 2. BM25 检索（关键词匹配）
        if self._bm25 is not None:
            tokens = list(jieba.cut(query))
            bm25_scores = self._bm25.get_scores(tokens)

            # 获取 top_k*2 个结果（多取一些，融合后再筛选）
            top_indices = bm25_scores.argsort()[::-1][:top_k * 2]
            bm25_ranked = [
                (self._bm25_docs[idx], rank)
                for rank, idx in enumerate(top_indices, 1)
            ]

            # 3. RRF 融合
            return self._rrf_fusion(bm25_ranked, dense_ranked, top_k)
        else:
            # BM25 索引未构建，回退到纯 Dense 检索
            return dense_docs

    def retrieve_with_scores(
        self, query: str, top_k: int = 5
    ) -> list[tuple[Document, float]]:
        """
        混合检索并返回 RRF 分数

        Args:
            query: 用户查询
            top_k: 返回的文档数量

        Returns:
            (文档, RRF 分数) 的列表
        """
        import jieba

        dense_docs = self.dense_retriever.retrieve(query, top_k=top_k * 2)
        dense_ranked = [(doc, rank) for rank, doc in enumerate(dense_docs, 1)]

        if self._bm25 is not None:
            tokens = list(jieba.cut(query))
            bm25_scores = self._bm25.get_scores(tokens)
            top_indices = bm25_scores.argsort()[::-1][:top_k * 2]
            bm25_ranked = [
                (self._bm25_docs[idx], rank)
                for rank, idx in enumerate(top_indices, 1)
            ]

            # 计算 RRF 分数
            scores: dict[str, float] = {}
            doc_map: dict[str, Document] = {}

            for doc, rank in bm25_ranked:
                key = doc.page_content[:100]
                scores[key] = scores.get(key, 0) + 1.0 / (self.k + rank)
                doc_map[key] = doc

            for doc, rank in dense_ranked:
                key = doc.page_content[:100]
                scores[key] = scores.get(key, 0) + 1.0 / (self.k + rank)
                doc_map[key] = doc

            sorted_keys = sorted(scores.keys(), key=lambda k: scores[k], reverse=True)
            return [(doc_map[k], scores[k]) for k in sorted_keys[:top_k]]
        else:
            return [(doc, 0.0) for doc in dense_docs[:top_k]]
