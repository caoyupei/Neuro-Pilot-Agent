"""
文档入库脚本
支持多种 Embedding 方案：
- deepseek: 使用 DeepSeek API（推荐，效果最好）
- local: 使用本地模型（免费，需要下载模型）
- hash: 使用简单哈希（测试用，无语义效果）
"""
import sys
from pathlib import Path

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from config.settings import PAPERS_DIR, DOCS_DIR
from src.rag.ingest_pipeline import IngestPipeline


def main():
    """运行文档入库"""
    print("=" * 50)
    print("Neuro-Pilot 知识库入库工具")
    print("=" * 50)

    # 检查目录
    if not PAPERS_DIR.exists():
        print(f"论文目录不存在: {PAPERS_DIR}")
        print("请先将 BCI 论文 PDF 放入该目录")
        return

    # 选择 Embedding 方案
    print("\n请选择 Embedding 方案:")
    print("  1. dashscope - 使用阿里通义千问 API（推荐，效果最好）")
    print("  2. deepseek  - 使用 DeepSeek API（备用）")
    print("  3. local     - 使用本地模型（免费，需要下载）")
    print("  4. hash      - 使用简单哈希（测试用）")

    if len(sys.argv) > 1:
        embedding_mode = sys.argv[1]
    else:
        embedding_mode = input("\n请输入选择 (1/2/3/4 或 dashscope/deepseek/local/hash): ").strip()

        # 数字映射
        mode_map = {"1": "dashscope", "2": "deepseek", "3": "local", "4": "hash"}
        embedding_mode = mode_map.get(embedding_mode, embedding_mode)

    if embedding_mode not in ["dashscope", "deepseek", "local", "hash"]:
        print(f"无效选择: {embedding_mode}，使用默认 dashscope")
        embedding_mode = "dashscope"

    print(f"\n使用 Embedding 方案: {embedding_mode}")

    # 运行入库
    try:
        pipeline = IngestPipeline(embedding_mode=embedding_mode)
        results = pipeline.ingest_all()

        print("\n" + "=" * 50)
        print("入库完成！")
        print(f"论文文档块: {results.get('papers', 0)}")
        print(f"技术文档块: {results.get('docs', 0)}")
        print("=" * 50)
    except Exception as e:
        print(f"\n入库失败: {e}")
        print("\n如果是 DeepSeek API 问题，请尝试:")
        print("  python scripts/ingest_docs.py local")
        print("  python scripts/ingest_docs.py hash")


if __name__ == "__main__":
    main()
