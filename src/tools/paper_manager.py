"""
论文管理工具 - 搜索、展示、下载、入库

流程：搜索 → 展示 → 用户选择 → 下载 → 入库
"""
import arxiv
import os
import tempfile
from pathlib import Path
from dataclasses import dataclass

from src.rag.document_loader import DocumentLoader
from src.rag.retriever import Retriever


@dataclass
class Paper:
    """论文信息"""
    title: str
    authors: list[str]
    abstract: str
    url: str
    pdf_url: str
    published: str


class PaperManager:
    """论文管理器"""

    def __init__(self, retriever: Retriever = None):
        self.retriever = retriever
        self.loader = DocumentLoader(chunk_size=1000, chunk_overlap=200)

    def search(self, query: str, max_results: int = 5) -> list[Paper]:
        """搜索 arXiv 论文"""
        client = arxiv.Client(
            page_size=max_results,
            delay_seconds=3.0,
            num_retries=2,
        )
        search = arxiv.Search(
            query=query,
            max_results=max_results,
            sort_by=arxiv.SortCriterion.Relevance,
        )

        papers = []
        for result in client.results(search):
            papers.append(Paper(
                title=result.title,
                authors=[str(a) for a in result.authors[:3]],
                abstract=result.summary[:300],
                url=result.entry_id,
                pdf_url=result.pdf_url,
                published=result.published.strftime("%Y-%m-%d"),
            ))
        return papers

    def format_papers(self, papers: list[Paper]) -> str:
        """格式化论文列表供用户选择"""
        output = "## 搜索结果\n\n"
        for i, p in enumerate(papers, 1):
            output += f"**{i}. {p.title}**\n"
            output += f"   - 作者: {', '.join(p.authors)}\n"
            output += f"   - 日期: {p.published}\n"
            output += f"   - 摘要: {p.abstract}...\n\n"
        output += "---\n请输入要下载的编号（如 `1,3` 或 `all`），或输入 `0` 跳过："
        return output

    def download_and_ingest(self, papers: list[Paper], indices: list[int]) -> str:
        """下载选中的论文并入库"""
        if not self.retriever:
            return "❌ 检索器未初始化，无法入库"

        success, failed = [], []
        download_dir = Path("knowledge_base/papers_selected")
        download_dir.mkdir(parents=True, exist_ok=True)

        for idx in indices:
            if idx < 0 or idx >= len(papers):
                failed.append(f"编号 {idx + 1} 无效")
                continue

            paper = papers[idx]
            try:
                # 下载 PDF（arxiv 4.0+ 没有 download_pdf 方法，手动下载）
                import requests

                safe_name = paper.title[:50].replace("/", "_").replace("\\", "_")
                pdf_path = download_dir / f"{safe_name}.pdf"

                # 从 pdf_url 直接下载
                pdf_url = paper.pdf_url
                if not pdf_url:
                    # 如果没有 pdf_url，从 arxiv ID 构造
                    arxiv_id = paper.url.split("/")[-1]
                    pdf_url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"

                response = requests.get(pdf_url, timeout=60)
                response.raise_for_status()
                pdf_path.write_bytes(response.content)

                # 提取文本并入库
                docs = self.loader.load_and_split(download_dir)
                new_docs = [d for d in docs if safe_name in str(d.metadata.get("source", ""))]

                if new_docs:
                    self.retriever.add_documents(new_docs)
                    success.append(paper.title)
                else:
                    failed.append(f"{paper.title}: 提取文本失败")

            except Exception as e:
                failed.append(f"{paper.title}: {str(e)[:50]}")

        # 构建结果
        result = ""
        if success:
            result += f"✅ 成功下载并入库 {len(success)} 篇论文：\n"
            for s in success:
                result += f"   - {s}\n"
        if failed:
            result += f"\n❌ {len(failed)} 篇失败：\n"
            for f in failed:
                result += f"   - {f}\n"
        if success:
            result += "\n现在可以基于新论文提问了！"
        return result
