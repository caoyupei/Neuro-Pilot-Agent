#!/usr/bin/env python
"""
文档入库脚本

使用方法：
  # 入库所有论文（knowledge_base/papers/ 目录）
  python scripts/ingest_docs.py

  # 入库单篇论文
  python scripts/ingest_docs.py --file /path/to/paper.pdf

  # 入库指定目录
  python scripts/ingest_docs.py --dir /path/to/papers/

  # 使用指定 Embedding 方案
  python scripts/ingest_docs.py --mode dashscope
  python scripts/ingest_docs.py --mode hash

支持的 Embedding 方案：
- dashscope: 使用阿里通义千问 API（推荐，效果最好）
- local: 使用本地模型（免费，需要下载模型）
- hash: 使用简单哈希（测试用，无语义效果）
"""
import sys
import argparse
from pathlib import Path

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from config.settings import PAPERS_DIR, KNOWLEDGE_BASE_DIR


def ingest_single_file(file_path: str, embedding_mode: str = "dashscope"):
    """入库单篇论文"""
    file_path = Path(file_path)

    if not file_path.exists():
        print(f"❌ 文件不存在: {file_path}")
        return False

    if not file_path.suffix.lower() == ".pdf":
        print(f"❌ 不支持的文件格式: {file_path.suffix}（仅支持 PDF）")
        return False

    print(f"📄 正在入库: {file_path.name}")

    from src.rag.document_loader import DocumentLoader
    from src.rag.embedder import EmbeddingFactory
    from src.rag.retriever import Retriever

    # 加载文档
    loader = DocumentLoader()
    documents = loader.load_pdf(file_path)

    if not documents:
        print("❌ 文档内容为空或无法解析")
        return False

    # 分块
    chunks = loader.split_documents(documents)
    print(f"   文档分块: {len(chunks)} 个")

    # 入库
    embedding = EmbeddingFactory.create(mode=embedding_mode)
    retriever = Retriever(embedding)
    retriever.add_documents(chunks)

    print(f"✅ 入库成功: {file_path.name} → {len(chunks)} 个文档块")
    return True


def ingest_directory(dir_path: str, embedding_mode: str = "dashscope"):
    """入库指定目录"""
    dir_path = Path(dir_path)

    if not dir_path.exists():
        print(f"❌ 目录不存在: {dir_path}")
        return False

    pdf_files = list(dir_path.glob("*.pdf"))
    if not pdf_files:
        print(f"❌ 目录中没有 PDF 文件: {dir_path}")
        return False

    print(f"📁 正在入库目录: {dir_path}")
    print(f"   找到 {len(pdf_files)} 个 PDF 文件")

    from src.rag.document_loader import DocumentLoader
    from src.rag.embedder import EmbeddingFactory
    from src.rag.retriever import Retriever

    embedding = EmbeddingFactory.create(mode=embedding_mode)
    retriever = Retriever(embedding)
    loader = DocumentLoader()

    total_chunks = 0
    for pdf_file in pdf_files:
        print(f"\n📄 处理: {pdf_file.name}")
        documents = loader.load_pdf(pdf_file)
        if documents:
            chunks = loader.split_documents(documents)
            retriever.add_documents(chunks)
            total_chunks += len(chunks)
            print(f"   → {len(chunks)} 个文档块")

    print(f"\n✅ 入库完成: {len(pdf_files)} 篇论文, {total_chunks} 个文档块")
    return True


def ingest_all(embedding_mode: str = "dashscope"):
    """入库所有知识库文档"""
    from src.rag.ingest_pipeline import IngestPipeline

    print("=" * 50)
    print("Neuro-Pilot 知识库入库工具")
    print("=" * 50)

    if not PAPERS_DIR.exists():
        print(f"\n❌ 论文目录不存在: {PAPERS_DIR}")
        print("\n请先创建目录并添加论文 PDF：")
        print(f"   mkdir -p {PAPERS_DIR}")
        print(f"   # 将 PDF 文件放入 {PAPERS_DIR}/")
        print(f"\n然后重新运行此脚本。")
        return

    pdf_files = list(PAPERS_DIR.glob("*.pdf"))
    if not pdf_files:
        print(f"\n❌ 论文目录为空: {PAPERS_DIR}")
        print("\n请将 BCI 论文 PDF 文件放入该目录。")
        print("支持的论文来源：")
        print("  - arXiv: https://arxiv.org/")
        print("  - Google Scholar: https://scholar.google.com/")
        print("  - IEEE Xplore: https://ieeexplore.ieee.org/")
        return

    print(f"\n📁 论文目录: {PAPERS_DIR}")
    print(f"📄 找到 {len(pdf_files)} 个 PDF 文件")

    print(f"\n🔧 使用 Embedding 方案: {embedding_mode}")

    try:
        pipeline = IngestPipeline(embedding_mode=embedding_mode)
        results = pipeline.ingest_all()

        print("\n" + "=" * 50)
        print("✅ 入库完成！")
        for key, count in results.items():
            print(f"   {key}: {count} 个文档块")
        print("=" * 50)
    except Exception as e:
        print(f"\n❌ 入库失败: {e}")
        print("\n如果是 API 问题，可以尝试使用 hash 模式：")
        print("  python scripts/ingest_docs.py --mode hash")


def main():
    parser = argparse.ArgumentParser(
        description="Neuro-Pilot 知识库入库工具",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例：
  # 入库所有论文
  python scripts/ingest_docs.py

  # 入库单篇论文
  python scripts/ingest_docs.py --file paper.pdf

  # 入库指定目录
  python scripts/ingest_docs.py --dir ./my_papers/

  # 使用 hash 模式（不需要 API）
  python scripts/ingest_docs.py --mode hash
        """
    )
    parser.add_argument("--file", "-f", help="入库单篇论文的路径")
    parser.add_argument("--dir", "-d", help="入库指定目录的路径")
    parser.add_argument("--mode", "-m", default="dashscope",
                        choices=["dashscope", "deepseek", "local", "hash"],
                        help="Embedding 方案（默认: dashscope）")

    args = parser.parse_args()

    if args.file:
        ingest_single_file(args.file, args.mode)
    elif args.dir:
        ingest_directory(args.dir, args.mode)
    else:
        ingest_all(args.mode)


if __name__ == "__main__":
    main()
