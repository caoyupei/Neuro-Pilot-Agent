"""
conftest.py — 测试共享配置与 Mock Fixtures

============================================================================
什么是 conftest.py？
============================================================================

conftest.py 是 pytest 的特殊文件，用于存放"共享的测试夹具（fixtures）"。
它的特点是：
- pytest 自动加载，不需要 import
- 里面定义的 fixture 可以被同目录及子目录的所有测试文件使用
- 适合放"测试的准备工作"，比如创建 mock 对象、构造测试数据等

============================================================================
什么是 Fixture？
============================================================================

Fixture 就是"测试前的准备工作"。比如：
- 测试 RAG 检索 → 需要一个假的 ChromaDB（不想连真实数据库）
- 测试代码生成 → 需要一个假的 LLM（不想消耗 API 额度）
- 测试意图分类 → 需要一个构造好的 AgentState

用 @pytest.fixture 装饰器标记一个函数，pytest 会在测试运行前自动调用它，
把返回值注入到测试函数的参数里。

示例：
    @pytest.fixture
    def fake_llm():
        return MockLLM()

    def test_something(fake_llm):  # pytest 自动把 fake_llm 注入进来
        result = fakellm.invoke("hello")
        assert result == "mock response"

============================================================================
什么是 Mock？
============================================================================

Mock 就是"假对象"，用来替换真实的依赖。目的：
- 隔离测试：测试 A 模块时，不想受 B 模块的影响
- 降低成本：不想每次测试都调真实 API（花钱、慢、不稳定）
- 可控返回值：让假对象返回我们指定的结果，方便验证逻辑

Python 的 unittest.mock 模块提供了两种主要方式：
1. MagicMock() — 创建一个万能假对象，任何属性访问和方法调用都不报错
2. @patch("模块路径.对象名") — 临时替换某个对象，测试结束后自动恢复

============================================================================
本文件的 Fixtures 一览
============================================================================

| Fixture                  | 用途                          | 替换什么              |
|--------------------------|-------------------------------|-----------------------|
| mock_llm                 | 假的 LLM，返回固定响应        | ChatOpenAI            |
| mock_embedding            | 假的 Embedding 模型           | DashScopeEmbedding    |
| mock_retriever            | 假的 RAG 检索器               | Retriever             |
| mock_tool_registry        | 假的工具注册表                 | ToolRegistry          |
| sample_execution_success  | 代码执行成功的假结果           | ExecutionResult       |
| sample_execution_failure  | 代码执行失败的假结果           | ExecutionResult       |
| sample_agent_state        | 一个基础的 AgentState         | 无                    |
| sample_documents          | 几个假的 Document 对象        | RAG 检索返回的文档     |
| sample_papers             | 几篇假的 arXiv 论文           | PaperManager 返回值   |

============================================================================
为什么用 Hash Embedding 而不是 Mock Embedding？
============================================================================

测试 RAG 管道时，我们需要 embedding 至少能返回"相同文本→相同向量"，
否则无法验证检索逻辑。SimpleHashEmbedding 虽然没有语义信息，
但能保证：
- 相同文本 → 相同向量（确定性）
- 不同文本 → 不同向量（区分性）
- 不需要网络、不需要 API Key

这比纯 Mock 更适合做集成测试。
"""

import pytest
from unittest.mock import MagicMock, patch
from langchain_core.documents import Document

from src.tools.code_executor import ExecutionResult
from src.tools.arxiv_search import ArxivPaper
from src.tools.paper_manager import Paper


# ============================================================================
# 1. Mock LLM — 假的大语言模型
# ============================================================================

class MockLLM:
    """
    假的 LLM，返回预设的响应。

    为什么需要它？
    - 测试意图分类时，不想每次都调 DashScope API（花钱、慢）
    - 测试代码生成时，想让 LLM 返回固定的代码，方便验证提取逻辑
    - 测试问答时，想让 LLM 返回固定答案，方便验证格式化逻辑

    工作方式：
    - 调用 .invoke(messages) 时，返回一个有 .content 属性的对象
    - 可以通过 response_content 属性自定义返回内容
    """

    def __init__(self, response_content: str = "mock response"):
        self.response_content = response_content

    def invoke(self, messages, **kwargs):
        """模拟 LLM 的 invoke 调用"""
        result = MagicMock()
        result.content = self.response_content
        return result


@pytest.fixture
def mock_llm():
    """
    提供一个默认的 Mock LLM 实例。

    使用方式：
        def test_intent(mock_llm):
            with patch("src.graph.nodes._get_llm", return_value=mock_llm):
                # 这里的 classify_intent 会调用 mock_llm 而不是真实 API
                state = classify_intent(state)
    """
    return MockLLM()


@pytest.fixture
def mock_llm_factory():
    """
    提供一个可以自定义响应内容的 Mock LLM 工厂。

    使用方式：
        def test_code_gen(mock_llm_factory):
            llm = mock_llm_factory("```python\\nprint('hello')\\n```")
            # 用这个 llm 测试代码生成
    """
    def _factory(response_content: str = "mock response"):
        return MockLLM(response_content=response_content)
    return _factory


# ============================================================================
# 2. Mock Embedding — 假的向量化模型
# ============================================================================

@pytest.fixture
def mock_embedding():
    """
    假的 Embedding 模型，返回固定维度的零向量。

    什么时候用？
    - 测试 Retriever 的 add_documents / retrieve 逻辑，但不想调 DashScope API
    - 测试 ingest_pipeline 的流程，但不想等真实的 embedding 计算

    注意：
    - 零向量没有语义信息，不能用来测试检索质量
    - 如果需要测试检索质量，用下面的 hash_embedding
    """
    embedding = MagicMock()
    # embed_query: 把一条文本变成一个 384 维的向量
    embedding.embed_query.return_value = [0.0] * 384
    # embed_documents: 把多条文本变成多组向量
    embedding.embed_documents.return_value = [[0.0] * 384]
    return embedding


@pytest.fixture
def hash_embedding():
    """
    基于哈希的 Embedding，相同文本产生相同向量。

    与 mock_embedding 的区别：
    - mock_embedding: 所有文本都返回同一个零向量 → 无法区分不同文档
    - hash_embedding: 不同文本返回不同向量 → 可以验证检索逻辑

    使用场景：
    - 测试 "输入 'CSP' 能检索到包含 'CSP' 的文档" 这类逻辑
    - 集成测试中替代真实 embedding，避免调 API
    """
    from src.rag.embedder import SimpleHashEmbedding
    return SimpleHashEmbedding(dim=384)


# ============================================================================
# 3. Mock Retriever — 假的 RAG 检索器
# ============================================================================

@pytest.fixture
def mock_retriever(sample_documents):
    """
    假的 RAG 检索器，返回预设的文档列表。

    为什么需要它？
    - 测试 retrieve_knowledge 节点时，不想连真实的 ChromaDB
    - 测试代码生成节点时，需要可控的 retrieved_docs

    默认行为：
    - retrieve("任意查询") → 返回 sample_documents（3 篇假文档）
    - retrieve_with_scores("任意查询") → 返回 (文档, 分数) 的列表
    """
    retriever = MagicMock()
    retriever.retrieve.return_value = sample_documents
    retriever.retrieve_with_scores.return_value = [
        (doc, 0.9 - i * 0.1) for i, doc in enumerate(sample_documents)
    ]
    retriever.add_documents.return_value = ["doc_id_1", "doc_id_2"]
    return retriever


# ============================================================================
# 4. Mock Tool Registry — 假的工具注册表
# ============================================================================

@pytest.fixture
def mock_tool_registry(mock_retriever):
    """
    假的工具注册表，预注册了所有工具的 Mock 版本。

    对应真实代码中的 create_default_registry()。
    测试 LangGraph 节点时，用这个替换真实的 registry，
    这样节点函数调用 tool_registry.get("xxx") 时拿到的都是 mock 对象。

    注册的工具：
    - retriever: mock_retriever（假的 RAG 检索器）
    - code_generator: MagicMock（假的代码生成器）
    - code_executor: MagicMock（假的代码执行器）
    - arxiv_search: MagicMock（假的论文搜索）
    """
    registry = MagicMock()
    tools = {
        "retriever": mock_retriever,
        "code_generator": MagicMock(),
        "code_executor": MagicMock(),
        "arxiv_search": MagicMock(),
    }
    registry.get.side_effect = lambda name: tools.get(name)
    registry.list_tools.return_value = list(tools.keys())
    return registry


# ============================================================================
# 5. 代码执行结果 — 测试数据
# ============================================================================

@pytest.fixture
def sample_execution_success():
    """
    代码执行成功的假结果。

    对应 ExecutionResult(success=True, stdout="...", stderr="", exit_code=0)
    用于测试：执行成功后应该显示结果、不进入重试循环
    """
    return ExecutionResult(
        success=True,
        stdout="Hello, Neuro-Pilot!\n",
        stderr="",
        exit_code=0,
        execution_time=1.5,
    )


@pytest.fixture
def sample_execution_failure():
    """
    代码执行失败的假结果。

    用于测试：执行失败后应该进入反思 → 重试循环
    """
    return ExecutionResult(
        success=False,
        stdout="",
        stderr="ModuleNotFoundError: No module named 'mne'\n",
        exit_code=1,
        execution_time=0.3,
    )


# ============================================================================
# 6. AgentState — 测试用的状态对象
# ============================================================================

@pytest.fixture
def sample_agent_state():
    """
    一个基础的 AgentState，用于测试各节点函数。

    这是最常用的 fixture 之一。大部分节点测试都需要一个初始状态。

    使用方式：
        def test_classify(sample_agent_state):
            sample_agent_state.user_query = "帮我找 EEG 论文"
            result = classify_intent(sample_agent_state)
            assert result.intent == "find_papers"
    """
    from src.graph.state import AgentState
    return AgentState(user_query="什么是 CSP 空间滤波？")


@pytest.fixture
def sample_code_state():
    """
    一个包含代码生成信息的 AgentState。

    用于测试：代码执行、反思修复等需要 generated_code 的节点。
    """
    from src.graph.state import AgentState
    return AgentState(
        user_query="写一个 CSP 分类代码",
        generated_code="import mne\nprint('hello')",
        iteration=1,
    )


@pytest.fixture
def sample_state_with_history():
    """
    一个包含对话历史的 AgentState。

    用于测试：意图分类时考虑上下文、指代消解等功能。
    """
    from src.graph.state import AgentState
    return AgentState(
        user_query="继续修改那个文件",
        conversation_history=[
            {"role": "user", "content": "帮我写一个 CSP 分类代码"},
            {"role": "assistant", "content": "好的，代码已生成并保存到 csp_classifier.py"},
        ],
        file_context={
            "current_file": "csp_classifier.py",
            "file_history": {
                "csp_classifier.py": {"last_action": "创建"},
            },
        },
    )


# ============================================================================
# 7. RAG 文档 — 测试数据
# ============================================================================

@pytest.fixture
def sample_documents():
    """
    几篇假的 RAG 文档，模拟从知识库检索出来的结果。

    每个 Document 包含：
    - page_content: 文档内容（论文摘要、技术描述等）
    - metadata: 元数据（来源文件、页码等）

    使用场景：
    - 测试 retrieve_knowledge 节点返回的文档格式
    - 测试代码生成时 context 的拼接逻辑
    - 测试问答时参考资料的展示
    """
    return [
        Document(
            page_content="CSP（Common Spatial Pattern）是一种广泛应用于脑机接口的空间滤波方法。"
                         "它通过最大化两类运动想象任务的方差比来提取特征。",
            metadata={"source": "papers/csp_review.pdf", "page": 1},
        ),
        Document(
            page_content="EEG 信号预处理通常包括带通滤波（8-30Hz）、去伪迹、重参考等步骤。"
                         "预处理质量直接影响后续分类性能。",
            metadata={"source": "papers/eeg_preprocessing.pdf", "page": 3},
        ),
        Document(
            page_content="运动想象（Motor Imagery）是 BCI 中最常用的范式之一。"
                         "用户想象左手或右手运动，大脑产生可检测的事件相关去同步化（ERD）。",
            metadata={"source": "papers/motor_imagery.pdf", "page": 5},
        ),
    ]


# ============================================================================
# 8. 论文数据 — 测试数据
# ============================================================================

@pytest.fixture
def sample_papers():
    """
    几篇假的 arXiv 论文，模拟搜索结果。

    Paper 是 paper_manager.py 中定义的 dataclass，
    与 ArxivSearchTool 的 ArxivPaper 不同（Paper 有 pdf_url 字段）。

    使用场景：
    - 测试 search_papers 节点的格式化输出
    - 测试 download_papers 节点的下载逻辑（mock 掉真实下载）
    """
    return [
        Paper(
            title="EEG Motor Imagery Classification with CSP",
            authors=["Zhang Wei", "Li Ming"],
            abstract="This paper proposes a novel CSP-based method for EEG motor imagery classification...",
            url="https://arxiv.org/abs/2401.12345",
            pdf_url="https://arxiv.org/pdf/2401.12345.pdf",
            published="2024-01-15",
        ),
        Paper(
            title="Deep Learning for Brain-Computer Interface",
            authors=["Wang Fang", "Chen Lei"],
            abstract="We present a comprehensive survey of deep learning methods applied to BCI...",
            url="https://arxiv.org/abs/2401.67890",
            pdf_url="https://arxiv.org/pdf/2401.67890.pdf",
            published="2024-01-20",
        ),
    ]


# ============================================================================
# 9. ArxivPaper 数据 — 测试数据
# ============================================================================

@pytest.fixture
def sample_arxiv_papers():
    """
    几篇假的 ArxivPaper（注意：不是 Paper）。

    ArxivPaper 是 arxiv_search.py 中定义的 Pydantic 模型，
    没有 pdf_url 字段。
    """
    return [
        ArxivPaper(
            title="Transfer Learning for Motor Imagery BCI",
            authors=["Guetschel", "Tangermann"],
            abstract="Transfer learning methods can reduce calibration time in BCI systems...",
            url="https://arxiv.org/abs/2402.11111",
            published="2024-02-01",
            categories=["cs.HC", "q-bio.NC"],
        ),
    ]


# ============================================================================
# 10. LLM 响应模板 — 预设的 LLM 返回内容
# ============================================================================

@pytest.fixture
def llm_responses():
    """
    预设的 LLM 响应内容，用于测试不同场景。

    使用方式：
        def test_intent_llm_fallback(mock_llm_factory, llm_responses):
            llm = mock_llm_factory(llm_responses["intent_general_qa"])
            with patch("src.graph.nodes._get_llm", return_value=llm):
                ...
    """
    return {
        # 意图分类：general_qa
        "intent_general_qa": "general_qa",
        # 意图分类：code_generation
        "intent_code_generation": "code_generation",
        # 代码生成：一个简单的 Python 代码块
        "code_simple": "```python\nimport mne\nprint('Hello BCI')\n```",
        # 代码生成：包含前后文字的代码块
        "code_with_explanation": (
            "好的，下面是 CSP 分类代码：\n\n"
            "```python\n"
            "from mne.decoding import CSP\n"
            "from sklearn.svm import SVC\n"
            "print('CSP classifier ready')\n"
            "```\n\n"
            "这段代码实现了基本的 CSP 分类流程。"
        ),
        # 代码生成：没有代码块标记（纯代码）
        "code_no_fences": "import mne\nprint('Hello BCI')",
        # 问答回答
        "qa_answer": "CSP（Common Spatial Pattern）是一种空间滤波方法，广泛应用于脑机接口领域。",
        # 反思分析
        "reflection": "错误原因：缺少 mne 库的导入。修复方案：在代码开头添加 import mne。",
    }
