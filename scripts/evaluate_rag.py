#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
RAG 检索评估脚本

评估指标：
- Recall@k：前 k 个检索结果中，包含至少一个相关文档的比例
- MRR（Mean Reciprocal Rank）：第一个相关文档的排名倒数的均值
- Hit@k：前 k 个结果中命中相关文档的比例

使用方法：
    python scripts/evaluate_rag.py                   # 评估 Dense 检索
    python scripts/evaluate_rag.py --mode hybrid      # 评估混合检索
    python scripts/evaluate_rag.py --top-k 10         # 评估 top-10

输出示例：
    ╔══════════════════════════════════════════════════╗
    ║           RAG 检索评估报告                        ║
    ╠══════════════════════════════════════════════════╣
    ║  检索模式: Dense Retrieval                       ║
    ║  测试用例: 15                                    ║
    ║  Top-K:    5                                     ║
    ╠══════════════════════════════════════════════════╣
    ║  Recall@5:  0.733                                ║
    ║  MRR:       0.612                                ║
    ║  Hit@5:     0.867                                ║
    ╚══════════════════════════════════════════════════╝
"""
import sys
import os
import json
import argparse
from pathlib import Path

# 添加项目根目录到 path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def load_test_set(path: str = None) -> list[dict]:
    """加载测试集"""
    if path is None:
        path = PROJECT_ROOT / "tests" / "fixtures" / "bci_qa_testset.json"
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data["test_cases"]


def check_relevance(doc_content: str, expected_keywords: list[str]) -> bool:
    """
    检查文档是否相关（基于关键词匹配）

    判定标准：文档内容中包含至少一个预期关键词（不区分大小写）

    Args:
        doc_content: 文档内容
        expected_keywords: 预期关键词列表

    Returns:
        是否相关
    """
    content_lower = doc_content.lower()
    return any(kw.lower() in content_lower for kw in expected_keywords)


def compute_recall_at_k(retrieved_docs: list, expected_keywords: list[str], k: int) -> float:
    """
    计算 Recall@k

    定义：前 k 个检索结果中，相关文档数 / 总相关文档数
    简化版：前 k 个结果中是否包含相关文档（二值：0 或 1）

    Args:
        retrieved_docs: 检索到的文档列表
        expected_keywords: 预期关键词
        k: top-k

    Returns:
        Recall@k 分数（0 或 1）
    """
    top_k = retrieved_docs[:k]
    for doc in top_k:
        content = doc.page_content if hasattr(doc, 'page_content') else str(doc)
        if check_relevance(content, expected_keywords):
            return 1.0
    return 0.0


def compute_mrr(retrieved_docs: list, expected_keywords: list[str]) -> float:
    """
    计算 MRR（Mean Reciprocal Rank）

    定义：第一个相关文档的排名的倒数
    例：相关文档排第 3 → MRR = 1/3 = 0.333

    Args:
        retrieved_docs: 检索到的文档列表
        expected_keywords: 预期关键词

    Returns:
        MRR 分数
    """
    for rank, doc in enumerate(retrieved_docs, 1):
        content = doc.page_content if hasattr(doc, 'page_content') else str(doc)
        if check_relevance(content, expected_keywords):
            return 1.0 / rank
    return 0.0


def compute_hit_at_k(retrieved_docs: list, expected_keywords: list[str], k: int) -> float:
    """
    计算 Hit@k

    定义：前 k 个结果中是否包含相关文档（0 或 1）

    Args:
        retrieved_docs: 检索到的文档列表
        expected_keywords: 预期关键词
        k: top-k

    Returns:
        Hit@k（0 或 1）
    """
    return compute_recall_at_k(retrieved_docs, expected_keywords, k)


def evaluate(
    retriever,
    test_cases: list[dict],
    top_k: int = 5,
) -> dict:
    """
    运行评估

    Args:
        retriever: 检索器实例（Dense 或 Hybrid）
        test_cases: 测试用例列表
        top_k: 检索数量

    Returns:
        评估指标字典
    """
    recalls = []
    mrrs = []
    hits = []
    details = []

    for case in test_cases:
        query = case["query"]
        expected_keywords = case["expected_keywords"]

        # 执行检索
        try:
            docs = retriever.retrieve(query, top_k=top_k)
        except Exception as e:
            print(f"  [WARN] Query failed: {query[:50]}... -> {e}")
            recalls.append(0.0)
            mrrs.append(0.0)
            hits.append(0.0)
            details.append({
                "id": case["id"],
                "query": query[:50],
                "recall": 0.0,
                "mrr": 0.0,
                "hit": 0.0,
                "error": str(e),
            })
            continue

        recall = compute_recall_at_k(docs, expected_keywords, top_k)
        mrr = compute_mrr(docs, expected_keywords)
        hit = compute_hit_at_k(docs, expected_keywords, top_k)

        recalls.append(recall)
        mrrs.append(mrr)
        hits.append(hit)

        details.append({
            "id": case["id"],
            "query": query[:50],
            "recall": recall,
            "mrr": mrr,
            "hit": hit,
            "category": case.get("category", ""),
            "difficulty": case.get("difficulty", ""),
        })

        status = "OK" if hit > 0 else "MISS"
        print(f"  [{status}] {case['id']}: {query[:50]}... -> Hit={hit:.0f}, MRR={mrr:.3f}")

    n = len(test_cases)
    return {
        "recall_at_k": sum(recalls) / n if n > 0 else 0.0,
        "mrr": sum(mrrs) / n if n > 0 else 0.0,
        "hit_at_k": sum(hits) / n if n > 0 else 0.0,
        "total_cases": n,
        "top_k": top_k,
        "details": details,
    }


def print_report(results: dict, mode: str) -> None:
    """打印评估报告"""
    print()
    print("=" * 55)
    print("           RAG Retrieval Evaluation Report")
    print("=" * 55)
    print(f"  Mode:     {mode}")
    print(f"  Cases:    {results['total_cases']}")
    print(f"  Top-K:    {results['top_k']}")
    print("-" * 55)
    print(f"  Recall@{results['top_k']}: {results['recall_at_k']:.3f}")
    print(f"  MRR:       {results['mrr']:.3f}")
    print(f"  Hit@{results['top_k']}:  {results['hit_at_k']:.3f}")
    print("=" * 55)

    # 按难度统计
    by_difficulty = {}
    for d in results["details"]:
        diff = d.get("difficulty", "unknown")
        if diff not in by_difficulty:
            by_difficulty[diff] = {"hits": 0, "total": 0}
        by_difficulty[diff]["total"] += 1
        if d["hit"] > 0:
            by_difficulty[diff]["hits"] += 1

    if by_difficulty:
        print()
        print("  Hit Rate by Difficulty:")
        for diff in ["easy", "medium", "hard"]:
            if diff in by_difficulty:
                stats = by_difficulty[diff]
                rate = stats["hits"] / stats["total"] if stats["total"] > 0 else 0
                print(f"    {diff:>8}: {rate:.1%} ({stats['hits']}/{stats['total']})")
        print()


def main():
    parser = argparse.ArgumentParser(description="Evaluate RAG retrieval quality")
    parser.add_argument("--mode", choices=["dense", "hybrid"], default="dense",
                        help="Retrieval mode: dense or hybrid")
    parser.add_argument("--top-k", type=int, default=5,
                        help="Number of results to retrieve")
    parser.add_argument("--test-set", type=str, default=None,
                        help="Path to test set JSON file")
    parser.add_argument("--output", type=str, default=None,
                        help="Path to save results JSON")
    args = parser.parse_args()

    # 加载测试集
    print(f"\nLoading test set...")
    test_cases = load_test_set(args.test_set)
    print(f"  Loaded {len(test_cases)} test cases")

    # 初始化检索器
    print(f"\nInitializing {args.mode} retriever...")
    from src.rag.embedder import EmbeddingFactory
    from src.rag.retriever import Retriever, HybridRetriever

    embedding = EmbeddingFactory.create(mode="auto")
    dense_retriever = Retriever(embedding=embedding)

    if args.mode == "hybrid":
        retriever = HybridRetriever(dense_retriever)
        # 从 ChromaDB 加载文档构建 BM25 索引
        print("  Building BM25 index from ChromaDB...")
        try:
            from langchain_chroma import Chroma
            from config.settings import CHROMA_PERSIST_DIR, CHROMA_COLLECTION_NAME
            vectorstore = Chroma(
                collection_name=CHROMA_COLLECTION_NAME,
                embedding_function=embedding,
                persist_directory=CHROMA_PERSIST_DIR,
            )
            # 获取所有文档
            result = vectorstore.get()
            docs = []
            if result and result["documents"]:
                from langchain_core.documents import Document
                for i, text in enumerate(result["documents"]):
                    meta = result["metadatas"][i] if result["metadatas"] else {}
                    docs.append(Document(page_content=text, metadata=meta))
            retriever.build_bm25_index(docs)
            print(f"  BM25 index built with {len(docs)} documents")
        except Exception as e:
            print(f"  [WARN] BM25 index failed: {e}, falling back to dense")
            retriever = dense_retriever
    else:
        retriever = dense_retriever

    # 运行评估
    print(f"\nRunning evaluation (top-{args.top_k})...")
    results = evaluate(retriever, test_cases, top_k=args.top_k)

    # 打印报告
    print_report(results, args.mode)

    # 保存结果
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f"Results saved to {args.output}")


if __name__ == "__main__":
    main()
