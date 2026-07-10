"""
LangGraph 状态定义 - Agent 的"大脑记忆"

什么是 State（状态）？
- 状态是 Agent 在执行过程中维护的所有信息
- 类似于人类的"工作记忆"，存储当前任务的所有上下文
- 每个节点（Node）都可以读取和修改状态

状态流转示例：
┌──────────────────────────────────────────────────────────────────┐
│                        AgentState                                │
├──────────────────────────────────────────────────────────────────┤
│ user_query: "帮我写一个 CSP 分类代码"                              │
│ intent: "code_generation"                                        │
│ retrieved_docs: [Document(...), Document(...)]                   │
│ generated_code: "import mne\n..."                                │
│ execution_result: ExecutionResult(success=True, ...)             │
│ iteration: 2                                                     │
│ final_answer: "## 代码生成结果\n..."                              │
└──────────────────────────────────────────────────────────────────┘
"""
from typing import Optional
from pydantic import BaseModel, Field
from langchain_core.documents import Document
from src.tools.code_executor import ExecutionResult
from src.tools.arxiv_search import ArxivPaper


class AgentState(BaseModel):
    """
    Agent 状态 - 存储 Agent 运行过程中的所有信息

    这是 LangGraph 的核心概念：
    - 所有节点共享同一个状态对象
    - 节点可以读取状态中的信息
    - 节点可以修改状态，传递给下一个节点
    - 状态是整个 Agent 的"大脑"

    字段分类：
    1. 输入：用户查询
    2. 中间结果：意图、检索结果、生成的代码、执行结果
    3. 控制：迭代次数、最大迭代次数
    4. 输出：最终回答、执行轨迹
    """

    # ==================== 用户输入 ====================
    user_query: str = Field(description="用户原始输入，如 '帮我写一个 CSP 分类代码'")

    # ==================== 对话历史（短期记忆）====================
    # 用于保持上下文连贯性，让 Agent 知道之前聊了什么
    conversation_history: list[dict] = Field(
        default_factory=list,
        description="对话历史列表，格式: [{'role': 'user'/'assistant', 'content': '...'}]",
    )

    # ==================== 文件记忆 ====================
    # 记录本次对话中涉及的文件操作
    file_context: dict = Field(
        default_factory=dict,
        description="文件上下文，记录当前讨论的文件: {'current_file': '...', 'file_history': {...}}",
    )

    # ==================== 意图分类 ====================
    # Agent 会先分析用户意图，然后选择不同的处理流程
    intent: str = Field(
        default="",
        description="意图分类: literature_review(文献调研), code_generation(代码生成), code_debug(代码调试), general_qa(一般问答)",
    )

    # ==================== 查询改写 ====================
    # LLM 改写后的查询，用于提升 RAG 检索质量
    rewritten_query: str = Field(
        default="",
        description="LLM 改写后的检索查询，比原始查询更适合向量检索",
    )

    # ==================== RAG 检索结果 ====================
    # 从知识库中检索到的相关文档片段
    # 用于为代码生成提供上下文，避免 LLM 幻觉
    retrieved_docs: list[Document] = Field(
        default_factory=list,
        description="从知识库检索到的文档，包含 page_content 和 metadata",
    )

    # ==================== 论文搜索相关 ====================
    # arXiv 搜索结果（原始数据）
    arxiv_results: list[dict] = Field(
        default_factory=list,
        description="arXiv 搜索结果（Paper 对象的字典列表）",
    )
    # 用户选择要下载的论文编号
    selected_papers: str = Field(
        default="",
        description="用户选择的论文编号，如 '1,3' 或 'all'",
    )
    # 是否需要用户选择论文
    need_paper_selection: bool = Field(
        default=False,
        description="是否需要等待用户选择论文",
    )
    # 论文下载入库结果
    paper_ingest_result: str = Field(
        default="",
        description="论文下载入库的结果",
    )

    # ==================== 代码生成 ====================
    # LLM 生成的 Python 代码
    generated_code: str = Field(
        default="",
        description="生成的 Python 代码，如 CSP 特征提取代码",
    )
    # LLM 建议的文件名
    generated_filename: str = Field(
        default="",
        description="LLM 建议的代码文件名，如 csp_classifier.py",
    )
    # 代码是否已保存
    code_saved: bool = Field(
        default=False,
        description="代码是否已自动保存到文件",
    )

    # ==================== 执行结果 ====================
    # 代码在沙盒中执行的结果
    execution_result: Optional[ExecutionResult] = Field(
        default=None,
        description="代码执行结果，包含 stdout、stderr、exit_code",
    )

    # ==================== 反思与修复 ====================
    # 当代码执行失败时，Agent 会分析错误并尝试修复
    reflection: str = Field(
        default="",
        description="反思分析内容，如 '矩阵维度不匹配是因为...' ",
    )
    error_history: list[str] = Field(
        default_factory=list,
        description="历史错误记录，避免重复犯同样的错误",
    )

    # ==================== 迭代控制 ====================
    # 控制代码修复循环的最大次数
    iteration: int = Field(default=0, description="当前迭代次数（每次代码生成+1）")
    max_iterations: int = Field(default=3, description="最大迭代次数（避免无限循环）")

    # ==================== 最终输出 ====================
    # 汇总所有信息后生成的最终回答
    final_answer: str = Field(
        default="",
        description="最终输出给用户的回答，包含代码、执行结果、分析等",
    )

    # ==================== 执行轨迹 ====================
    # 记录 Agent 的每一步操作，用于调试和展示
    trace: list[str] = Field(
        default_factory=list,
        description="执行轨迹记录，如 '[Iteration 1] 意图分类: code_generation'",
    )

    def add_trace(self, step: str) -> None:
        """
        添加执行轨迹

        用途：
        - 调试：查看 Agent 的执行过程
        - 展示：在 UI 中显示 Agent 的思考过程
        - 日志：记录每次迭代的操作

        Args:
            step: 轨迹描述，如 "意图分类: code_generation"

        示例：
            state.add_trace("检索到 3 个相关文档")
            # trace: ["[Iteration 0] 检索到 3 个相关文档"]
        """
        self.trace.append(f"[Iteration {self.iteration}] {step}")
