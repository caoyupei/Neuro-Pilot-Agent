"""
文档加载器 - 支持 PDF（结构化 Markdown 提取与版式感知）和文本文档的加载与解析

核心功能：
1. 学术论文结构化解析（Structure-aware Parsing）：
   - 基于 pymupdf4llm 将 PDF 转换为原生 Markdown（保留表格、多级标题、代码块与格式）
   - 自动清洗噪声：剔除页眉页脚、DOI、以及末尾参考文献（References）对向量库的污染
2. 章节感知分块（Section-aware Chunking）：
   - 识别多级标题（# ## ###），为切分出的每个 Document Chunk 注入所属章节元数据
3. 容错平滑降级（Graceful Fallback）：
   - 若 pymupdf4llm 不可用或解析异常，自动回退到 PyMuPDF 双栏版式坐标排序解析
"""
import re
from pathlib import Path
from typing import Iterator, Optional
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config.settings import RAG_CHUNK_SIZE, RAG_CHUNK_OVERLAP


class DocumentLoader:
    """
    文档加载与分块器（支持结构化 Markdown 解析与章节元数据增强）

    使用示例：
        loader = DocumentLoader()

        # 加载单个 PDF（结构化模式）
        docs = loader.load_pdf(Path("paper.pdf"), mode="structured")

        # 加载整个目录并按章节感知分块
        chunks = loader.load_and_split(Path("knowledge_base/papers/"))
    """

    # 参考文献标题识别正则（用于防止参考文献列表污染向量库）
    REFERENCE_PATTERNS = [
        r"(?i)^#{1,4}\s*(?:references|bibliography|works cited|literature cited)\s*$",
        r"(?i)^\*{1,2}(?:references|bibliography|works cited)\*{1,2}\s*$",
        r"(?i)^(?:references|bibliography)\s*\n[-=]{3,}",
        r"(?i)^\b(?:references|bibliography)\b\s*$",
    ]

    # 噪声正则（页眉、arXiv 标识、独立页码）
    NOISE_PATTERNS = [
        r"(?i)^arxiv:\d{4}\.\d{4,5}(?:v\d+)?\s*(?:\[[\w\.-]+\])?\s*$",
        r"(?i)^pre-print\s*-\s*.*$",
        r"^page\s+\d+\s+(?:of|/)\s+\d+$",
        r"^\d+\s*$",  # 独立单行页码
    ]

    def __init__(
        self,
        chunk_size: int = RAG_CHUNK_SIZE,        # 每个块的最大字符数（默认 1000）
        chunk_overlap: int = RAG_CHUNK_OVERLAP,  # 相邻块的重叠字符数（默认 200）
        filter_references: bool = True,          # 是否过滤尾部参考文献
    ):
        """
        初始化文档加载器

        Args:
            chunk_size: 每个文本块的最大字符数
            chunk_overlap: 相邻块之间的重叠字符数
            filter_references: 是否自动清洗过滤尾部 References 参考文献列表
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.filter_references = filter_references

        # 结构化 Markdown 增强分块器（优先按 Markdown 标题层级切分）
        self.markdown_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n# ", "\n## ", "\n### ", "\n#### ", "\n\n", "\n", ". ", " ", ""],
        )

        # 常规文本分块器
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    def load_pdf(self, file_path: Path, mode: str = "structured") -> list[Document]:
        """
        加载 PDF 文件（支持结构化 Markdown 解析与版式坐标降级）

        Args:
            file_path: PDF 文件路径
            mode: 解析模式
                - "structured": 使用 pymupdf4llm 提取 Markdown 结构（保留表格、标题与粗体）
                - "layout_aware": 使用 PyMuPDF 双栏坐标版式重排

        Returns:
            list[Document]: 文档对象列表（包含 page, section, is_structured 等元数据）
        """
        if mode == "structured":
            try:
                return self._load_pdf_structured(file_path)
            except Exception as e:
                # 出现异常时平滑回退到 layout_aware 模式
                return self._load_pdf_layout_aware(file_path)
        else:
            return self._load_pdf_layout_aware(file_path)

    def _load_pdf_structured(self, file_path: Path) -> list[Document]:
        """使用 pymupdf4llm 进行结构化 Markdown 提取与清洗"""
        import pymupdf4llm

        md_pages = pymupdf4llm.to_markdown(str(file_path), page_chunks=True)
        documents = []
        total_pages = len(md_pages)
        current_section = "Abstract / Header"
        in_references = False

        for idx, page_info in enumerate(md_pages):
            page_text = page_info.get("text", "")
            meta = page_info.get("metadata", {})
            page_num = meta.get("page_number", idx + 1) if meta else idx + 1

            if not page_text.strip():
                continue

            # 1. 参考文献区域检测与清洗
            if self.filter_references:
                if in_references:
                    # 已经在参考文献区域，且后续页面基本为引用项，跳过后续页面
                    continue

                cleaned_text, found_ref = self._filter_references_from_text(page_text)
                if found_ref:
                    in_references = True
                    page_text = cleaned_text
                    if not page_text.strip():
                        continue

            # 2. 页眉/独立页码噪声过滤
            page_text = self._clean_page_noise(page_text)
            if not page_text.strip():
                continue

            # 3. 提取本页涉及的章节标题
            sections_in_page = self._extract_sections(page_text)
            if sections_in_page:
                current_section = sections_in_page[-1]

            documents.append(
                Document(
                    page_content=page_text,
                    metadata={
                        "source": str(file_path),
                        "page": page_num,
                        "total_pages": total_pages,
                        "section": current_section,
                        "is_structured": True,
                    },
                )
            )

        return documents

    def _load_pdf_layout_aware(self, file_path: Path) -> list[Document]:
        """使用 PyMuPDF 进行双栏版式坐标排序提取（降级方案）"""
        try:
            import fitz

            doc = fitz.open(str(file_path))
            documents = []

            for page_num in range(len(doc)):
                page = doc[page_num]
                page_width = page.rect.width

                blocks = page.get_text("blocks")
                text_blocks = [b for b in blocks if b[6] == 0 and b[4].strip()]

                # 双栏检测与坐标排序：先左右列，再纵向
                text_blocks.sort(key=lambda b: (0 if b[0] < page_width / 2 else 1, b[1]))
                page_text = "\n\n".join(b[4].strip() for b in text_blocks)

                # 参考文献清洗
                if self.filter_references:
                    cleaned_text, _ = self._filter_references_from_text(page_text)
                    page_text = cleaned_text

                page_text = self._clean_page_noise(page_text)

                if page_text.strip():
                    documents.append(
                        Document(
                            page_content=page_text,
                            metadata={
                                "source": str(file_path),
                                "page": page_num + 1,
                                "total_pages": len(doc),
                                "section": "General",
                                "is_structured": False,
                            },
                        )
                    )

            doc.close()
            return documents
        except ImportError:
            raise ImportError("请安装 PyMuPDF / pymupdf4llm: pip install pymupdf pymupdf4llm")

    def _filter_references_from_text(self, text: str) -> tuple[str, bool]:
        """检测并截断文本中的 References 参考文献内容"""
        lines = text.split("\n")
        cleaned_lines = []
        found_ref = False

        for line in lines:
            stripped = line.strip()
            # 判断当前行是否匹配参考文献标题
            for pat in self.REFERENCE_PATTERNS:
                if re.match(pat, stripped):
                    found_ref = True
                    break
            if found_ref:
                break
            cleaned_lines.append(line)

        return "\n".join(cleaned_lines).strip(), found_ref

    def _clean_page_noise(self, text: str) -> str:
        """清洗页眉、页脚及独立噪声行"""
        lines = text.split("\n")
        cleaned = []
        for line in lines:
            stripped = line.strip()
            # 过滤匹配噪声正则的行
            is_noise = any(re.match(pat, stripped) for pat in self.NOISE_PATTERNS)
            if not is_noise:
                cleaned.append(line)
        return "\n".join(cleaned).strip()

    def _extract_sections(self, text: str) -> list[str]:
        """从 Markdown 文本中提取所有一级/二级/三级标题"""
        sections = []
        for line in text.split("\n"):
            line_str = line.strip()
            match = re.match(r"^(#{1,3})\s+(.+)$", line_str)
            if match:
                title = match.group(2).strip().replace("**", "").replace("*", "")
                if len(title) < 80:  # 避免误判长文本
                    sections.append(title)
        return sections

    def load_text(self, file_path: Path) -> list[Document]:
        """加载文本文件（.txt, .md, .rst）"""
        text = file_path.read_text(encoding="utf-8")
        is_md = file_path.suffix.lower() == ".md"
        first_section = "General"

        if is_md:
            sections = self._extract_sections(text)
            if sections:
                first_section = sections[0]

        return [
            Document(
                page_content=text,
                metadata={
                    "source": str(file_path),
                    "section": first_section,
                    "is_structured": is_md,
                },
            )
        ]

    def load_directory(self, directory: Path, mode: str = "structured") -> list[Document]:
        """加载目录下所有支持的文档"""
        documents = []
        for file_path in directory.rglob("*"):
            if file_path.is_file():
                if file_path.suffix.lower() == ".pdf":
                    documents.extend(self.load_pdf(file_path, mode=mode))
                elif file_path.suffix.lower() in [".txt", ".md", ".rst"]:
                    documents.extend(self.load_text(file_path))
        return documents

    def split_documents(self, documents: list[Document]) -> list[Document]:
        """
        将文档切分成文本块（支持章节感知 Section-Aware 标题继承）
        """
        all_chunks = []

        for doc in documents:
            is_structured = doc.metadata.get("is_structured", False)
            splitter = self.markdown_splitter if is_structured else self.text_splitter

            # 进行切分
            chunks = splitter.split_documents([doc])

            # 动态继承与细化章节元数据
            current_sec = doc.metadata.get("section", "General")
            for chunk in chunks:
                # 检查 chunk 内部是否有新的子标题
                inner_sections = self._extract_sections(chunk.page_content)
                if inner_sections:
                    current_sec = inner_sections[-1]
                chunk.metadata["section"] = current_sec

            all_chunks.extend(chunks)

        return all_chunks

    def load_and_split(self, directory: Path, mode: str = "structured") -> list[Document]:
        """加载目录并分块（一步到位）"""
        documents = self.load_directory(directory, mode=mode)
        return self.split_documents(documents)

