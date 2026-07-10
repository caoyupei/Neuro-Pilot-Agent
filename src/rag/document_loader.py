"""
文档加载器 - 支持 PDF 和文本文档的加载与解析

核心功能：
1. 从文件系统加载 PDF 和文本文件
2. 将文档切分成小的文本块（chunk）
3. 为每个文本块添加元数据（来源、页码等）

为什么要分块？
- Embedding 模型有 token 限制（通常 512-8192 token）
- 太长的文本无法一次性转换为向量
- 分块后每个块有独立的向量，检索更精确
- 分块大小通常 500-1500 字符，重叠 100-300 字符

处理流程：
PDF 文件 → PyMuPDF 提取文本 → 按页分割 → 文本分块 → Document 对象列表
"""
from pathlib import Path
from typing import Iterator
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config.settings import RAG_CHUNK_SIZE, RAG_CHUNK_OVERLAP


class DocumentLoader:
    """
    文档加载与分块器

    使用示例：
        loader = DocumentLoader()

        # 加载单个 PDF
        docs = loader.load_pdf(Path("paper.pdf"))

        # 加载整个目录
        docs = loader.load_directory(Path("knowledge_base/papers/"))

        # 加载并分块（一步到位）
        chunks = loader.load_and_split(Path("knowledge_base/papers/"))
    """

    def __init__(
        self,
        chunk_size: int = RAG_CHUNK_SIZE,      # 每个块的最大字符数（默认 1000）
        chunk_overlap: int = RAG_CHUNK_OVERLAP,  # 相邻块的重叠字符数（默认 200）
    ):
        """
        初始化文档加载器

        Args:
            chunk_size: 每个文本块的最大字符数
                - 太小：语义不完整，检索质量下降
                - 太大：包含太多无关信息，检索不精确
                - 推荐：500-1500 字符

            chunk_overlap: 相邻块之间的重叠字符数
                - 作用：避免在句子中间切断，保持语义连贯
                - 推荐：chunk_size 的 10%-30%
                - 例如：chunk_size=1000, chunk_overlap=200
        """
        # 创建文本分割器
        # RecursiveCharacterTextSplitter 会按层级分隔符切分：
        # 1. 先尝试按 "\n\n"（段落）切分
        # 2. 如果段落太长，按 "\n"（换行）切分
        # 3. 如果还是太长，按 ". "（句子）切分
        # 4. 最后按 " "（单词）切分
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,  # 使用字符数计算长度
            separators=["\n\n", "\n", ". ", " ", ""],  # 分隔符优先级
        )

    def load_pdf(self, file_path: Path) -> list[Document]:
        """
        加载 PDF 文件

        处理流程：
        1. 使用 PyMuPDF (fitz) 打开 PDF
        2. 逐页提取文本内容
        3. 跳过空白页
        4. 为每页创建 Document 对象，包含元数据

        Args:
            file_path: PDF 文件路径

        Returns:
            list[Document]: 每页一个 Document 对象
                - page_content: 该页的文本内容
                - metadata: 包含 source（文件路径）、page（页码）、total_pages（总页数）

        Raises:
            ImportError: 如果未安装 PyMuPDF
        """
        try:
            import fitz  # PyMuPDF 库，用于读取 PDF

            doc = fitz.open(str(file_path))
            documents = []

            # 逐页处理
            for page_num in range(len(doc)):
                page = doc[page_num]
                text = page.get_text()  # 提取该页的文本内容

                # 跳过空白页
                if text.strip():
                    documents.append(
                        Document(
                            page_content=text,
                            metadata={
                                "source": str(file_path),  # 文件路径，用于追溯来源
                                "page": page_num + 1,       # 页码（从 1 开始）
                                "total_pages": len(doc),    # PDF 总页数
                            },
                        )
                    )

            doc.close()
            return documents

        except ImportError:
            raise ImportError("请安装 PyMuPDF: pip install pymupdf")

    def load_text(self, file_path: Path) -> list[Document]:
        """
        加载文本文件（.txt, .md, .rst）

        Args:
            file_path: 文本文件路径

        Returns:
            list[Document]: 单个 Document 对象（整个文件作为一个文档）
        """
        text = file_path.read_text(encoding="utf-8")
        return [
            Document(
                page_content=text,
                metadata={"source": str(file_path)},
            )
        ]

    def load_directory(self, directory: Path) -> list[Document]:
        """
        加载目录下所有支持的文档

        支持的文件格式：
        - .pdf: PDF 文件（使用 PyMuPDF 解析）
        - .txt: 纯文本文件
        - .md: Markdown 文件
        - .rst: reStructuredText 文件

        Args:
            directory: 目录路径

        Returns:
            list[Document]: 所有文档的列表
        """
        documents = []

        # rglob("*") 递归遍历所有文件
        for file_path in directory.rglob("*"):
            if file_path.is_file():
                if file_path.suffix.lower() == ".pdf":
                    documents.extend(self.load_pdf(file_path))
                elif file_path.suffix.lower() in [".txt", ".md", ".rst"]:
                    documents.extend(self.load_text(file_path))

        return documents

    def split_documents(self, documents: list[Document]) -> list[Document]:
        """
        将文档切分成小的文本块

        为什么要分块？
        - Embedding 模型有 token 限制
        - 小块检索更精确
        - 每个块有独立的向量

        分块策略（RecursiveCharacterTextSplitter）：
        1. 优先按段落（\n\n）切分
        2. 段落太长则按换行（\n）切分
        3. 换行太长则按句子（. ）切分
        4. 最后按单词（ ）切分

        Args:
            documents: 原始文档列表

        Returns:
            list[Document]: 分块后的文档列表（数量会增加）
        """
        return self.text_splitter.split_documents(documents)

    def load_and_split(self, directory: Path) -> list[Document]:
        """
        加载目录并分块（一步到位）

        等同于：
            documents = loader.load_directory(directory)
            chunks = loader.split_documents(documents)

        Args:
            directory: 文档目录路径

        Returns:
            list[Document]: 分块后的文档列表
        """
        documents = self.load_directory(directory)
        return self.split_documents(documents)
