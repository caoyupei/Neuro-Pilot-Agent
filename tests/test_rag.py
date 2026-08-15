"""
RAG 管道测试

测试覆盖：
1. DocumentLoader — 文档加载与分块
2. Retriever — 向量检索（mock ChromaDB）
3. SimpleHashEmbedding — 哈希 Embedding
4. EmbeddingFactory — Embedding 工厂

测试策略：
- DocumentLoader：用临时文本文件测试，不依赖真实 PDF
- Retriever：mock 掉 ChromaDB，测试调用逻辑
- Embedding：测试 SimpleHashEmbedding 的确定性和区分性
- 集成测试：加载文本 → 分块 → embedding → 检索的完整流程
"""
import pytest
from pathlib import Path
from unittest.mock import MagicMock, patch
from langchain_core.documents import Document

from src.rag.document_loader import DocumentLoader
from src.rag.retriever import Retriever
from src.rag.embedder import SimpleHashEmbedding, EmbeddingFactory


# ============================================================================
# 1. DocumentLoader — 文档加载
# ============================================================================

class TestDocumentLoader:
    """
    测试文档加载器。

    DocumentLoader 的职责：
    1. 从文件系统加载 PDF/TXT/MD 文件
    2. 将长文本切分成小块（chunk）
    3. 为每个块添加元数据（来源、页码）
    """

    def test_load_text_file(self, tmp_path):
        """加载单个文本文件"""
        # 创建一个临时文本文件
        test_file = tmp_path / "test.txt"
        test_file.write_text("这是第一段。\n\n这是第二段。", encoding="utf-8")

        loader = DocumentLoader()
        docs = loader.load_text(test_file)

        assert len(docs) == 1
        assert "第一段" in docs[0].page_content
        assert docs[0].metadata["source"] == str(test_file)

    def test_load_directory(self, tmp_path):
        """加载目录下所有支持的文件"""
        # 创建多个文件
        (tmp_path / "a.txt").write_text("文件A内容", encoding="utf-8")
        (tmp_path / "b.md").write_text("# 文件B", encoding="utf-8")
        (tmp_path / "c.py").write_text("print('skip')", encoding="utf-8")  # 不支持的格式

        loader = DocumentLoader()
        docs = loader.load_directory(tmp_path)

        # 应该加载 .txt 和 .md，跳过 .py
        sources = [d.metadata["source"] for d in docs]
        assert any("a.txt" in s for s in sources)
        assert any("b.md" in s for s in sources)
        assert not any("c.py" in s for s in sources)

    def test_split_documents(self):
        """测试文本分块"""
        # 创建一个长文本
        long_text = "这是第一页的内容。" * 100  # 约 900 字符
        docs = [Document(page_content=long_text, metadata={"source": "test"})]

        loader = DocumentLoader(chunk_size=200, chunk_overlap=50)
        chunks = loader.split_documents(docs)

        # 长文本应该被分成多个块
        assert len(chunks) > 1
        # 每个块应该不超过 chunk_size（允许一些误差）
        for chunk in chunks:
            assert len(chunk.page_content) <= 250  # 允许 50 字符误差

    def test_split_preserves_metadata(self):
        """分块后应该保留元数据"""
        docs = [Document(
            page_content="段落一。\n\n段落二。\n\n段落三。",
            metadata={"source": "paper.pdf", "page": 1},
        )]

        loader = DocumentLoader(chunk_size=20, chunk_overlap=0)
        chunks = loader.split_documents(docs)

        for chunk in chunks:
            assert chunk.metadata.get("source") == "paper.pdf"

    def test_load_and_split(self, tmp_path):
        """load_and_split = load_directory + split_documents"""
        test_file = tmp_path / "test.txt"
        test_file.write_text("A" * 2000, encoding="utf-8")  # 长文本

        loader = DocumentLoader(chunk_size=500, chunk_overlap=100)
        chunks = loader.load_and_split(tmp_path)

        assert len(chunks) > 1  # 应该被分块

    def test_filter_references(self):
        """测试尾部参考文献识别与清洗"""
        text = (
            "# 1. Introduction\n"
            "This is intro content.\n\n"
            "# 2. Methods\n"
            "This is method content.\n\n"
            "## References\n"
            "[1] Author A, Title A, 2020.\n"
            "[2] Author B, Title B, 2021.\n"
        )
        loader = DocumentLoader(filter_references=True)
        cleaned, found = loader._filter_references_from_text(text)

        assert found is True
        assert "Introduction" in cleaned
        assert "Methods" in cleaned
        assert "Author A" not in cleaned
        assert "Author B" not in cleaned

    def test_clean_page_noise(self):
        """测试独立页码与 arXiv 噪声清洗"""
        text = "arXiv:2303.12345v1 [cs.LG]\n# Introduction\nValid text\npage 1 of 8\n12\n"
        loader = DocumentLoader()
        cleaned = loader._clean_page_noise(text)

        assert "arXiv:2303.12345v1" not in cleaned
        assert "page 1 of 8" not in cleaned
        assert "# Introduction" in cleaned
        assert "Valid text" in cleaned

    def test_section_aware_chunking(self):
        """测试 Markdown 章节感知元数据动态注入"""
        doc = Document(
            page_content=(
                "# 1. Introduction\n"
                "Introduction details here. " * 30 + "\n\n"
                "## 2. CSP Methodology\n"
                "CSP details here. " * 30
            ),
            metadata={"source": "paper.md", "is_structured": True, "section": "1. Introduction"},
        )
        loader = DocumentLoader(chunk_size=300, chunk_overlap=50)
        chunks = loader.split_documents([doc])

        assert len(chunks) >= 2
        sections = [c.metadata.get("section") for c in chunks]
        assert any("Introduction" in sec for sec in sections)
        assert any("CSP Methodology" in sec for sec in sections)



# ============================================================================
# 2. SimpleHashEmbedding — 哈希 Embedding
# ============================================================================

class TestSimpleHashEmbedding:
    """
    测试哈希 Embedding。

    SimpleHashEmbedding 的特性：
    - 相同文本 → 相同向量（确定性）
    - 不同文本 → 不同向量（区分性）
    - 没有语义信息（"猫"和"狗"的向量不相似）
    - 不需要网络、不需要 API Key
    """

    def test_deterministic(self):
        """相同文本应该产生相同向量"""
        emb = SimpleHashEmbedding(dim=384)
        v1 = emb.embed_query("CSP 空间滤波")
        v2 = emb.embed_query("CSP 空间滤波")
        assert v1 == v2

    def test_different_texts_different_vectors(self):
        """不同文本应该产生不同向量"""
        emb = SimpleHashEmbedding(dim=384)
        v1 = emb.embed_query("CSP 空间滤波")
        v2 = emb.embed_query("运动想象分类")
        assert v1 != v2

    def test_vector_dimension(self):
        """向量维度应该正确"""
        emb = SimpleHashEmbedding(dim=384)
        v = emb.embed_query("test")
        assert len(v) == 384

        emb2 = SimpleHashEmbedding(dim=768)
        v2 = emb2.embed_query("test")
        assert len(v2) == 768

    def test_embed_documents_batch(self):
        """批量嵌入"""
        emb = SimpleHashEmbedding(dim=384)
        texts = ["文档一", "文档二", "文档三"]
        vectors = emb.embed_documents(texts)

        assert len(vectors) == 3
        assert all(len(v) == 384 for v in vectors)
        # 不同文档的向量应该不同
        assert vectors[0] != vectors[1]

    def test_normalized(self):
        """向量应该是归一化的（单位向量）"""
        emb = SimpleHashEmbedding(dim=384)
        v = emb.embed_query("test")
        norm = sum(x ** 2 for x in v) ** 0.5
        assert abs(norm - 1.0) < 1e-6  # 接近 1.0


# ============================================================================
# 3. Retriever — 向量检索器
# ============================================================================

class TestRetriever:
    """
    测试向量检索器。

    Retriever 的职责：
    1. 管理与 ChromaDB 的连接
    2. 将文档写入数据库
    3. 根据查询检索相似文档

    这里 mock 掉 ChromaDB，只测试 Retriever 的调用逻辑。
    """

    def test_retrieve_calls_vectorstore(self, mock_embedding):
        """retrieve 应该调用 vectorstore.similarity_search"""
        retriever = Retriever(embedding=mock_embedding, top_k=3)

        # mock 掉 _get_vectorstore
        mock_vectorstore = MagicMock()
        mock_vectorstore.similarity_search.return_value = [
            Document(page_content="doc1", metadata={}),
            Document(page_content="doc2", metadata={}),
        ]
        retriever._vectorstore = mock_vectorstore

        results = retriever.retrieve("CSP 方法", top_k=3)

        mock_vectorstore.similarity_search.assert_called_once_with("CSP 方法", k=3)
        assert len(results) == 2

    def test_retrieve_default_top_k(self, mock_embedding):
        """不指定 top_k 时，使用初始化时的默认值"""
        retriever = Retriever(embedding=mock_embedding, top_k=5)
        mock_vectorstore = MagicMock()
        mock_vectorstore.similarity_search.return_value = []
        retriever._vectorstore = mock_vectorstore

        retriever.retrieve("test")
        mock_vectorstore.similarity_search.assert_called_once_with("test", k=5)

    def test_retrieve_with_scores(self, mock_embedding):
        """retrieve_with_scores 应该返回 (文档, 分数) 的列表"""
        retriever = Retriever(embedding=mock_embedding)
        mock_vectorstore = MagicMock()
        mock_vectorstore.similarity_search_with_relevance_scores.return_value = [
            (Document(page_content="doc1", metadata={}), 0.95),
            (Document(page_content="doc2", metadata={}), 0.80),
        ]
        retriever._vectorstore = mock_vectorstore

        results = retriever.retrieve_with_scores("test", top_k=2)

        assert len(results) == 2
        assert results[0][1] == 0.95  # 第一个文档的相似度
        assert results[1][1] == 0.80  # 第二个文档的相似度

    def test_add_documents(self, mock_embedding):
        """add_documents 应该调用 vectorstore.add_documents"""
        retriever = Retriever(embedding=mock_embedding)
        mock_vectorstore = MagicMock()
        mock_vectorstore.add_documents.return_value = ["id1", "id2"]
        retriever._vectorstore = mock_vectorstore

        docs = [
            Document(page_content="doc1", metadata={}),
            Document(page_content="doc2", metadata={}),
        ]
        ids = retriever.add_documents(docs)

        mock_vectorstore.add_documents.assert_called_once()
        assert ids == ["id1", "id2"]

    def test_lazy_initialization(self, mock_embedding):
        """_get_vectorstore 应该懒加载"""
        retriever = Retriever(embedding=mock_embedding)

        # 初始时 _vectorstore 应该是 None
        assert retriever._vectorstore is None

        # mock Chroma 构造函数
        mock_chroma_class = MagicMock()
        mock_instance = MagicMock()
        mock_chroma_class.return_value = mock_instance

        with patch("src.rag.retriever.Chroma", mock_chroma_class, create=True):
            # 这里会尝试导入 langchain_chroma
            # 由于我们 patch 了，所以不会真正连数据库
            pass

        # 注意：懒加载测试需要实际的 langchain_chroma 模块
        # 这里主要验证 _vectorstore 初始为 None


# ============================================================================
# 4. EmbeddingFactory — Embedding 工厂
# ============================================================================

class TestEmbeddingFactory:
    """
    测试 Embedding 工厂。

    EmbeddingFactory 的职责：
    - 根据 mode 参数创建合适的 Embedding 实例
    - 支持自动降级：DashScope → DeepSeek → 本地 → 哈希
    """

    def test_hash_mode(self):
        """mode="hash" 应该返回 SimpleHashEmbedding"""
        emb = EmbeddingFactory.create(mode="hash")
        assert isinstance(emb, SimpleHashEmbedding)

    def test_hash_mode_deterministic(self):
        """hash 模式应该是确定性的"""
        emb = EmbeddingFactory.create(mode="hash")
        v1 = emb.embed_query("test")
        v2 = emb.embed_query("test")
        assert v1 == v2

    def test_auto_mode_fallback(self):
        """mode="auto" 时，如果 DashScope 不可用，应该降级"""
        # mock 掉 DashScopeEmbedding 让它抛异常
        with patch("src.rag.embedder.DashScopeEmbedding", side_effect=ValueError("no key")):
            with patch("src.rag.embedder.DeepSeekEmbedding", side_effect=ValueError("no key")):
                # 本地模型也可能不可用，最终应该降级到 SimpleHash
                emb = EmbeddingFactory.create(mode="auto")
                assert isinstance(emb, SimpleHashEmbedding)


# ============================================================================
# 5. 集成测试 — RAG 管道端到端
# ============================================================================

class TestRAGIntegration:
    """
    RAG 管道集成测试。

    测试完整的流程：加载文本 → 分块 → embedding → 检索
    使用 SimpleHashEmbedding 避免调真实 API。
    """

    def test_load_split_embed_retrieve(self, tmp_path):
        """
        完整流程测试：
        1. 创建临时文本文件
        2. 加载并分块
        3. 用 hash embedding 向量化
        4. 验证检索能工作
        """
        # 1. 创建测试文件
        content = "CSP 空间滤波是一种用于脑电信号分类的方法。\n\n" * 50
        test_file = tmp_path / "csp_paper.txt"
        test_file.write_text(content, encoding="utf-8")

        # 2. 加载并分块
        loader = DocumentLoader(chunk_size=200, chunk_overlap=50)
        chunks = loader.load_and_split(tmp_path)
        assert len(chunks) > 0

        # 3. 用 hash embedding
        embedding = SimpleHashEmbedding(dim=384)

        # 4. 验证 embedding 能处理这些文档
        texts = [c.page_content for c in chunks]
        vectors = embedding.embed_documents(texts)
        assert len(vectors) == len(chunks)
        assert all(len(v) == 384 for v in vectors)

        # 5. 验证查询向量与文档向量的维度一致
        query_vector = embedding.embed_query("CSP 方法")
        assert len(query_vector) == 384


# ============================================================================
# 6. HybridRetriever — 混合检索器
# ============================================================================

class TestHybridRetriever:
    """
    测试混合检索器。

    HybridRetriever 的职责：
    1. 组合 BM25 和 Dense 检索
    2. 用 RRF（Reciprocal Rank Fusion）融合排名
    3. 返回 top-k 结果
    """

    def test_rrf_fusion(self):
        """RRF 融合应该正确合并两个排名列表"""
        from src.rag.retriever import HybridRetriever

        # 创建 mock dense retriever
        mock_dense = MagicMock()
        hybrid = HybridRetriever(mock_dense, k=60)

        # 构造两个排名列表
        doc_a = Document(page_content="Document A about CSP", metadata={})
        doc_b = Document(page_content="Document B about EEG", metadata={})
        doc_c = Document(page_content="Document C about BCI", metadata={})

        bm25_results = [(doc_a, 1), (doc_b, 2)]  # A 排第 1，B 排第 2
        dense_results = [(doc_b, 1), (doc_a, 2)]  # B 排第 1，A 排第 2

        fused = hybrid._rrf_fusion(bm25_results, dense_results, top_k=3)

        # A 和 B 应该排在前面（两个列表都出现）
        assert len(fused) >= 2
        # A 和 B 的 RRF 分数相同，C 不在结果中
        top_contents = [d.page_content[:10] for d in fused[:2]]
        assert any("Document A" in c for c in top_contents)
        assert any("Document B" in c for c in top_contents)

    def test_rrf_fusion_single_list(self):
        """只有一个排名列表时，RRF 仍然能工作"""
        from src.rag.retriever import HybridRetriever

        mock_dense = MagicMock()
        hybrid = HybridRetriever(mock_dense, k=60)

        doc_a = Document(page_content="Doc A", metadata={})
        bm25_results = [(doc_a, 1)]
        dense_results = []

        fused = hybrid._rrf_fusion(bm25_results, dense_results, top_k=5)
        assert len(fused) == 1
        assert fused[0].page_content == "Doc A"

    def test_build_bm25_index(self):
        """构建 BM25 索引"""
        from src.rag.retriever import HybridRetriever

        mock_dense = MagicMock()
        hybrid = HybridRetriever(mock_dense)

        docs = [
            Document(page_content="CSP spatial filtering method", metadata={}),
            Document(page_content="EEG motor imagery classification", metadata={}),
            Document(page_content="Deep learning for BCI", metadata={}),
        ]

        hybrid.build_bm25_index(docs)
        assert hybrid._bm25 is not None
        assert len(hybrid._bm25_docs) == 3

    def test_retrieve_without_bm25_falls_back_to_dense(self):
        """未构建 BM25 索引时，回退到纯 Dense 检索"""
        from src.rag.retriever import HybridRetriever

        mock_dense = MagicMock()
        mock_dense.retrieve.return_value = [
            Document(page_content="doc1", metadata={}),
            Document(page_content="doc2", metadata={}),
        ]

        hybrid = HybridRetriever(mock_dense)
        results = hybrid.retrieve("test query", top_k=2)

        # 应该调用 dense retriever
        mock_dense.retrieve.assert_called_once()
        assert len(results) == 2

    def test_retrieve_with_bm25_merges_results(self):
        """有 BM25 索引时，应该合并两种检索结果"""
        from src.rag.retriever import HybridRetriever

        # Dense 返回的结果
        dense_doc = Document(page_content="Dense result about CSP", metadata={})
        mock_dense = MagicMock()
        mock_dense.retrieve.return_value = [dense_doc]

        hybrid = HybridRetriever(mock_dense, k=60)

        # 构建 BM25 索引
        bm25_doc = Document(page_content="BM25 result about CSP filtering", metadata={})
        hybrid.build_bm25_index([bm25_doc, dense_doc])

        results = hybrid.retrieve("CSP filtering", top_k=2)
        assert len(results) > 0


# ============================================================================
# 7. 评估指标
# ============================================================================

class TestEvaluationMetrics:
    """
    测试 RAG 评估指标计算。

    指标：
    - Recall@k：前 k 个结果中是否命中相关文档
    - MRR：第一个相关文档的排名倒数
    - Hit@k：是否命中
    """

    def test_recall_at_k_hit(self):
        """命中时 Recall@k = 1.0"""
        from scripts.evaluate_rag import compute_recall_at_k

        docs = [
            Document(page_content="CSP spatial filtering method", metadata={}),
            Document(page_content="Unrelated document", metadata={}),
        ]
        result = compute_recall_at_k(docs, ["CSP", "spatial"], k=5)
        assert result == 1.0

    def test_recall_at_k_miss(self):
        """未命中时 Recall@k = 0.0"""
        from scripts.evaluate_rag import compute_recall_at_k

        docs = [
            Document(page_content="Unrelated document", metadata={}),
            Document(page_content="Another unrelated", metadata={}),
        ]
        result = compute_recall_at_k(docs, ["CSP", "spatial"], k=5)
        assert result == 0.0

    def test_mrr_first_rank(self):
        """相关文档排第 1 时 MRR = 1.0"""
        from scripts.evaluate_rag import compute_mrr

        docs = [
            Document(page_content="CSP spatial filtering", metadata={}),
            Document(page_content="Other", metadata={}),
        ]
        result = compute_mrr(docs, ["CSP"])
        assert result == 1.0

    def test_mrr_second_rank(self):
        """相关文档排第 2 时 MRR = 0.5"""
        from scripts.evaluate_rag import compute_mrr

        docs = [
            Document(page_content="Unrelated", metadata={}),
            Document(page_content="CSP spatial filtering", metadata={}),
        ]
        result = compute_mrr(docs, ["CSP"])
        assert result == 0.5

    def test_mrr_no_match(self):
        """没有相关文档时 MRR = 0.0"""
        from scripts.evaluate_rag import compute_mrr

        docs = [
            Document(page_content="Unrelated", metadata={}),
        ]
        result = compute_mrr(docs, ["CSP"])
        assert result == 0.0

    def test_hit_at_k(self):
        """Hit@k 测试"""
        from scripts.evaluate_rag import compute_hit_at_k

        docs = [
            Document(page_content="Unrelated", metadata={}),
            Document(page_content="CSP method", metadata={}),
        ]
        assert compute_hit_at_k(docs, ["CSP"], k=1) == 0.0  # top-1 没命中
        assert compute_hit_at_k(docs, ["CSP"], k=2) == 1.0  # top-2 命中了

    def test_check_relevance_case_insensitive(self):
        """关键词匹配应该不区分大小写"""
        from scripts.evaluate_rag import check_relevance

        assert check_relevance("CSP method", ["csp"]) is True
        assert check_relevance("eeg signal", ["EEG"]) is True
        assert check_relevance("unrelated", ["CSP"]) is False

    def test_load_test_set(self):
        """测试集应该能正确加载"""
        from scripts.evaluate_rag import load_test_set

        test_cases = load_test_set()
        assert len(test_cases) > 0
        # 每个测试用例应该有必要的字段
        for case in test_cases:
            assert "id" in case
            assert "query" in case
            assert "expected_keywords" in case
            assert len(case["expected_keywords"]) > 0
