"""
arXiv 搜索工具 - 搜索学术论文
"""
import arxiv
from typing import Optional
from pydantic import BaseModel, Field


class ArxivPaper(BaseModel):
    """arXiv 论文信息"""
    title: str = Field(description="论文标题")
    authors: list[str] = Field(description="作者列表")
    abstract: str = Field(description="摘要")
    url: str = Field(description="论文链接")
    published: str = Field(description="发布日期")
    categories: list[str] = Field(description="分类标签")


class ArxivSearchTool:
    """arXiv 论文搜索工具"""

    name = "arxiv_search"
    description = "搜索 arXiv 上的学术论文，用于文献调研"

    def search(
        self,
        query: str,
        max_results: int = 5,
        sort_by: str = "relevance",
        date_from: Optional[str] = None,
    ) -> list[ArxivPaper]:
        """
        搜索 arXiv 论文

        Args:
            query: 搜索关键词
            max_results: 最大返回结果数
            sort_by: 排序方式 (relevance, lastUpdatedDate, submittedDate)
            date_from: 起始日期过滤 (YYYY-MM-DD)

        Returns:
            论文信息列表
        """
        # 构建搜索查询
        search_query = query

        # 日期过滤
        if date_from:
            search_query += f" AND submittedDate:[{date_from}0000 TO 99991231235959]"

        # 排序方式映射
        sort_map = {
            "relevance": arxiv.SortCriterion.Relevance,
            "lastUpdatedDate": arxiv.SortCriterion.LastUpdatedDate,
            "submittedDate": arxiv.SortCriterion.SubmittedDate,
        }

        # 设置超时，避免网络问题导致无限等待
        client = arxiv.Client(
            page_size=max_results,
            delay_seconds=3.0,
            num_retries=2,
        )
        search = arxiv.Search(
            query=search_query,
            max_results=max_results,
            sort_by=sort_map.get(sort_by, arxiv.SortCriterion.Relevance),
        )

        results = []
        for result in client.results(search):
            paper = ArxivPaper(
                title=result.title,
                authors=[str(author) for author in result.authors],
                abstract=result.summary,
                url=result.entry_id,
                published=result.published.strftime("%Y-%m-%d"),
                categories=result.categories,
            )
            results.append(paper)

        return results

    def run(self, query: str, max_results: int = 5) -> str:
        """运行搜索并返回格式化结果"""
        papers = self.search(query, max_results)

        if not papers:
            return "未找到相关论文"

        output = f"找到 {len(papers)} 篇相关论文：\n\n"
        for i, paper in enumerate(papers, 1):
            output += f"## {i}. {paper.title}\n"
            output += f"**作者**: {', '.join(paper.authors[:3])}{'...' if len(paper.authors) > 3 else ''}\n"
            output += f"**日期**: {paper.published}\n"
            output += f"**分类**: {', '.join(paper.categories)}\n"
            output += f"**摘要**: {paper.abstract[:300]}{'...' if len(paper.abstract) > 300 else ''}\n"
            output += f"**链接**: {paper.url}\n\n"

        return output
