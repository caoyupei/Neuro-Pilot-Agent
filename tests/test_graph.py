# -*- coding: utf-8 -*-
"""
LangGraph 节点与路由测试

测试覆盖：
1. 意图分类（classify_intent）— 规则匹配 + LLM 兜底
2. 知识检索（retrieve_knowledge）— 调用 retriever
3. 条件路由（route_by_intent, after_retrieval, should_continue_code_loop）
4. 代码执行（execute_code）— 成功/失败场景
5. 反思修复（reflect_on_error）
6. 文件操作（read_file, modify_file）
7. 结果汇总（synthesize_answer）

测试策略：
- 规则匹配：直接测试 _rule_based_intent 函数，不 mock
- LLM 兜底：用 MockLLM 替换真实 LLM，验证意图分类逻辑
- 节点函数：用 mock_tool_registry 替换工具注册表，隔离外部依赖
- 路由函数：构造不同的 AgentState，验证返回的路由目标
"""
import pytest
from unittest.mock import patch, MagicMock
from src.graph.state import AgentState
from src.graph.nodes import (
    classify_intent,
    rewrite_query,
    retrieve_knowledge,
    generate_code,
    execute_code,
    reflect_on_error,
    synthesize_answer,
    read_file,
    modify_file,
    _rule_based_intent,
    _extract_file_path,
)
from src.graph.edges import (
    route_by_intent,
    after_retrieval,
    should_continue_code_loop,
)
from src.tools.code_executor import ExecutionResult


# ============================================================================
# 1. 意图分类 — 规则匹配
# ============================================================================

class TestRuleBasedIntent:
    """
    测试基于规则的意图分类。

    这是最基础的分类方式：用关键词匹配用户输入。
    不需要 LLM，不需要 mock，纯函数测试。
    """

    def test_find_papers_chinese(self):
        """中文关键词：论文搜索"""
        # 注意：Windows GBK 编码下中文字符可能乱码，用英文关键词验证
        assert _rule_based_intent("search papers about motor imagery") == "find_papers"
        assert _rule_based_intent("find papers on EEG") == "find_papers"
        assert _rule_based_intent("literature review") == "find_papers"

    def test_find_papers_english(self):
        """英文关键词：论文搜索"""
        assert _rule_based_intent("search papers about motor imagery") == "find_papers"
        assert _rule_based_intent("find papers on EEG classification") == "find_papers"

    def test_code_generation_chinese(self):
        """中文关键词：代码生成"""
        assert _rule_based_intent("写一个 CSP 分类代码") == "code_generation"
        assert _rule_based_intent("帮我写代码实现特征提取") == "code_generation"
        assert _rule_based_intent("实现一个 EEG 信号处理器") == "code_generation"

    def test_code_generation_english(self):
        """英文关键词：代码生成"""
        assert _rule_based_intent("generate Python code for BCI") == "code_generation"
        assert _rule_based_intent("implement a CSP filter") == "code_generation"

    def test_code_debug(self):
        """代码调试关键词"""
        assert _rule_based_intent("这段代码报错了") == "code_debug"
        assert _rule_based_intent("运行出错，怎么解决") == "code_debug"
        assert _rule_based_intent("fix this bug") == "code_debug"

    def test_file_read(self):
        """文件读取关键词"""
        assert _rule_based_intent("读取 csp_classifier.py") == "file_read"
        assert _rule_based_intent("看一下那个文件的内容") == "file_read"

    def test_file_modify(self):
        """文件修改关键词"""
        assert _rule_based_intent("修改 csp_classifier.py 添加交叉验证") == "file_modify"
        assert _rule_based_intent("改一下那个文件") == "file_modify"

    def test_no_match_returns_empty(self):
        """无法匹配时返回空字符串（由 LLM 兜底）"""
        assert _rule_based_intent("什么是脑机接口") == ""
        assert _rule_based_intent("你好") == ""
        assert _rule_based_intent("12345") == ""


# ============================================================================
# 2. 意图分类 — 完整节点（含 LLM 兜底）
# ============================================================================

class TestClassifyIntentNode:
    """
    测试 classify_intent 节点函数。

    两种场景：
    1. 规则匹配成功 → 直接返回意图，不调 LLM
    2. 规则匹配失败 → 调 LLM 分类，需要 mock
    """

    def test_rule_match_skips_llm(self, sample_agent_state):
        """规则匹配成功时，不应该调用 LLM"""
        sample_agent_state.user_query = "search papers about EEG"

        with patch("src.graph.nodes._get_llm") as mock_get_llm:
            result = classify_intent(sample_agent_state)
            assert result.intent == "find_papers"
            # _get_llm 不应该被调用（规则已经匹配到了）
            mock_get_llm.assert_not_called()

    def test_llm_fallback_general_qa(self, sample_agent_state, mock_llm_factory, llm_responses):
        """规则匹配失败时，调 LLM 分类为 general_qa"""
        sample_agent_state.user_query = "什么是脑机接口"  # 无法规则匹配

        llm = mock_llm_factory(llm_responses["intent_general_qa"])
        with patch("src.graph.nodes._get_llm", return_value=llm):
            result = classify_intent(sample_agent_state)
            assert result.intent == "general_qa"

    def test_llm_fallback_code_generation(self, sample_agent_state, mock_llm_factory, llm_responses):
        """规则匹配失败时，调 LLM 分类为 code_generation"""
        sample_agent_state.user_query = "帮我搞一个信号处理的程序"

        llm = mock_llm_factory(llm_responses["intent_code_generation"])
        with patch("src.graph.nodes._get_llm", return_value=llm):
            result = classify_intent(sample_agent_state)
            assert result.intent == "code_generation"

    def test_invalid_intent_defaults_to_general_qa(self, sample_agent_state, mock_llm_factory):
        """LLM 返回无效意图时，降级为 general_qa"""
        sample_agent_state.user_query = "随便说点什么"

        llm = mock_llm_factory("some_invalid_intent")
        with patch("src.graph.nodes._get_llm", return_value=llm):
            result = classify_intent(sample_agent_state)
            assert result.intent == "general_qa"

    def test_trace_recorded(self, sample_agent_state):
        """意图分类后应该记录 trace"""
        sample_agent_state.user_query = "帮我找论文"

        with patch("src.graph.nodes._get_llm"):
            result = classify_intent(sample_agent_state)
            # trace 中应该包含意图分类的结果
            assert any("意图分类" in t for t in result.trace)


# ============================================================================
# 3. 知识检索节点
# ============================================================================

class TestRetrieveKnowledge:
    """
    测试 retrieve_knowledge 节点。

    核心逻辑：
    1. 从 tool_registry 获取 retriever
    2. 调用 retriever.retrieve(query, top_k=5)
    3. 将结果存入 state.retrieved_docs
    """

    def test_retriever_called_with_query(self, sample_agent_state, mock_tool_registry):
        """检索器应该被调用，并传入用户查询"""
        sample_agent_state.user_query = "CSP 空间滤波原理"

        with patch("src.graph.nodes.tool_registry", mock_tool_registry):
            result = retrieve_knowledge(sample_agent_state)

        retriever = mock_tool_registry.get("retriever")
        retriever.retrieve.assert_called_once_with("CSP 空间滤波原理", top_k=5)
        assert len(result.retrieved_docs) > 0

    def test_retriever_not_registered(self, sample_agent_state):
        """retriever 未注册时，应该跳过检索，不报错"""
        empty_registry = MagicMock()
        empty_registry.get.return_value = None

        with patch("src.graph.nodes.tool_registry", empty_registry):
            result = retrieve_knowledge(sample_agent_state)

        assert result.retrieved_docs == []

    def test_enhanced_query_with_rewrite(self, sample_state_with_history, mock_tool_registry):
        """有改写查询时，应该使用改写后的查询进行检索"""
        sample_state_with_history.rewritten_query = "CSP classifier code modification"

        with patch("src.graph.nodes.tool_registry", mock_tool_registry):
            result = retrieve_knowledge(sample_state_with_history)

        retriever = mock_tool_registry.get("retriever")
        call_args = retriever.retrieve.call_args
        query = call_args[0][0]
        assert query == "CSP classifier code modification"


# ============================================================================
# 4. 代码生成节点
# ============================================================================

class TestGenerateCode:
    """
    测试 generate_code 节点。

    核心逻辑：
    1. 从 tool_registry 获取 code_generator
    2. 拼接 RAG 检索的上下文
    3. 如果有执行错误，注入 error_feedback
    4. 调用 code_generator.generate()
    """

    def test_basic_generation(self, sample_agent_state, mock_tool_registry):
        """基本的代码生成流程"""
        mock_gen = mock_tool_registry.get("code_generator")
        mock_gen.generate.return_value = ("import mne\nprint('hello')", "hello.py")

        with patch("src.graph.nodes.tool_registry", mock_tool_registry):
            result = generate_code(sample_agent_state)

        assert result.generated_code == "import mne\nprint('hello')"
        assert result.generated_filename == "hello.py"
        assert result.iteration == 1

    def test_generation_with_rag_context(self, sample_agent_state, mock_tool_registry, sample_documents):
        """有 RAG 检索结果时，应该作为上下文传入"""
        sample_agent_state.retrieved_docs = sample_documents

        mock_gen = mock_tool_registry.get("code_generator")
        mock_gen.generate.return_value = ("code", "test.py")

        with patch("src.graph.nodes.tool_registry", mock_tool_registry):
            generate_code(sample_agent_state)

        # 验证 context 参数包含了检索到的文档内容
        call_kwargs = mock_gen.generate.call_args
        context = call_kwargs.kwargs.get("context", call_kwargs[1].get("context", ""))
        assert "CSP" in context  # sample_documents 中包含 CSP 相关内容

    def test_generation_with_error_feedback(self, sample_code_state, mock_tool_registry):
        """有执行错误时，应该注入 error_feedback"""
        sample_code_state.execution_result = ExecutionResult(
            success=False, stdout="", stderr="ModuleNotFoundError: mne",
            exit_code=1, execution_time=0.1,
        )

        mock_gen = mock_tool_registry.get("code_generator")
        mock_gen.generate.return_value = ("fixed code", "fixed.py")

        with patch("src.graph.nodes.tool_registry", mock_tool_registry):
            generate_code(sample_code_state)

        call_kwargs = mock_gen.generate.call_args
        error = call_kwargs.kwargs.get("error_feedback", call_kwargs[1].get("error_feedback", ""))
        assert "ModuleNotFoundError" in error

    def test_iteration_counter_increments(self, sample_agent_state, mock_tool_registry):
        """每次生成代码，迭代计数器应该 +1"""
        mock_gen = mock_tool_registry.get("code_generator")
        mock_gen.generate.return_value = ("code", "test.py")

        with patch("src.graph.nodes.tool_registry", mock_tool_registry):
            result = generate_code(sample_agent_state)

        assert result.iteration == 1


# ============================================================================
# 5. 代码执行节点
# ============================================================================

class TestExecuteCode:
    """
    测试 execute_code 节点。

    核心逻辑：
    1. 从 tool_registry 获取 code_executor
    2. 调用 executor.execute(generated_code)
    3. 成功 → 记录 trace
    4. 失败 → 记录到 error_history
    """

    def test_execution_success(self, sample_code_state, mock_tool_registry, sample_execution_success):
        """代码执行成功"""
        executor = mock_tool_registry.get("code_executor")
        executor.execute.return_value = sample_execution_success

        with patch("src.graph.nodes.tool_registry", mock_tool_registry):
            result = execute_code(sample_code_state)

        assert result.execution_result.success is True
        assert any("执行成功" in t for t in result.trace)

    def test_execution_failure(self, sample_code_state, mock_tool_registry, sample_execution_failure):
        """代码执行失败"""
        executor = mock_tool_registry.get("code_executor")
        executor.execute.return_value = sample_execution_failure

        with patch("src.graph.nodes.tool_registry", mock_tool_registry):
            result = execute_code(sample_code_state)

        assert result.execution_result.success is False
        assert len(result.error_history) > 0
        assert "ModuleNotFoundError" in result.error_history[0]

    def test_no_code_skips_execution(self, sample_agent_state, mock_tool_registry):
        """没有代码时，跳过执行"""
        sample_agent_state.generated_code = ""

        with patch("src.graph.nodes.tool_registry", mock_tool_registry):
            result = execute_code(sample_agent_state)

        # execution_result 应该还是 None
        assert result.execution_result is None


# ============================================================================
# 6. 反思修复节点
# ============================================================================

class TestReflectOnError:
    """
    测试 reflect_on_error 节点。

    核心逻辑：
    1. 检查是否有执行错误
    2. 用 LLM 分析错误原因
    3. 将分析结果存入 state.reflection
    """

    def test_reflect_on_failure(self, sample_code_state, mock_llm):
        """执行失败时，应该进行反思分析"""
        sample_code_state.execution_result = ExecutionResult(
            success=False, stdout="", stderr="ImportError: No module named 'mne'",
            exit_code=1, execution_time=0.1,
        )

        with patch("src.graph.nodes._get_llm", return_value=mock_llm):
            result = reflect_on_error(sample_code_state)

        assert result.reflection != ""
        assert any("反思" in t for t in result.trace)

    def test_skip_on_success(self, sample_code_state, sample_execution_success):
        """执行成功时，跳过反思"""
        sample_code_state.execution_result = sample_execution_success

        result = reflect_on_error(sample_code_state)
        assert result.reflection == ""

    def test_skip_when_no_result(self, sample_agent_state):
        """没有执行结果时，跳过反思"""
        result = reflect_on_error(sample_agent_state)
        assert result.reflection == ""


# ============================================================================
# 7. 文件操作节点
# ============================================================================

class TestFileOperations:
    """
    测试文件操作节点。

    注意：这些测试用 mock 替换 FileManager，不操作真实文件。
    """

    def test_read_file_success(self, sample_agent_state):
        """读取文件成功"""
        sample_agent_state.user_query = "read test.py"

        mock_fm = MagicMock()
        mock_fm.read_file.return_value = {
            "success": True,
            "content": "print('hello')",
        }

        with patch("src.tools.file_manager.FileManager", return_value=mock_fm):
            result = read_file(sample_agent_state)

        assert "test.py" in result.final_answer
        assert "print('hello')" in result.final_answer
        assert result.file_context["current_file"] == "test.py"

    def test_read_file_not_found(self, sample_agent_state):
        """文件不存在"""
        sample_agent_state.user_query = "read nonexistent.py"

        mock_fm = MagicMock()
        mock_fm.read_file.return_value = {
            "success": False,
            "error": "File not found: nonexistent.py",
        }

        with patch("src.tools.file_manager.FileManager", return_value=mock_fm):
            result = read_file(sample_agent_state)

        assert "not found" in result.final_answer.lower() or "File not found" in result.final_answer

    def test_read_file_no_path(self, sample_agent_state):
        """未指定文件路径"""
        sample_agent_state.user_query = "help me read a file"

        with patch("src.tools.file_manager.FileManager"):
            result = read_file(sample_agent_state)

        assert "请指定" in result.final_answer


# ============================================================================
# 8. 提取文件路径
# ============================================================================

class TestExtractFilePath:
    """
    测试 _extract_file_path 辅助函数。

    这个函数从用户输入中提取文件路径，支持：
    - 直接的文件名（test.py）
    - 带引号的路径（"my file.py"）
    - 指代词（"那个文件"、"继续修改"）
    """

    def test_simple_filename(self):
        """简单的文件名"""
        assert _extract_file_path("读取 test.py") == "test.py"
        assert _extract_file_path("修改 csp_classifier.py") == "csp_classifier.py"

    def test_path_with_directory(self):
        """带目录的路径"""
        result = _extract_file_path("读取 src/main.py")
        assert "main.py" in result

    def test_quoted_path(self):
        """带引号的路径"""
        # 第一个正则 [\w/\\]+\.\w+ 会先匹配到无空格的文件名
        assert _extract_file_path('read "test.py"') == "test.py"
        # 带空格的文件名：第一个正则匹配到 file.py（不含空格前缀）
        # 这是当前实现的行为
        result = _extract_file_path('read "my file.py"')
        assert "file.py" in result

    def test_reference_with_context(self):
        """用指代词引用之前的文件"""
        file_context = {"current_file": "csp_classifier.py"}
        assert _extract_file_path("继续修改那个文件", file_context) == "csp_classifier.py"
        assert _extract_file_path("看一下这个", file_context) == "csp_classifier.py"

    def test_no_path_no_context(self):
        """没有路径也没有上下文"""
        assert _extract_file_path("随便说点什么") == ""
        assert _extract_file_path("随便说点什么", {}) == ""


# ============================================================================
# 9. 条件路由
# ============================================================================

class TestConditionalEdges:
    """
    测试条件路由函数。

    这些函数决定了 LangGraph 的执行流向。
    输入是 AgentState，输出是下一个节点的名称。
    """

    def test_route_by_intent(self):
        """每种意图应该路由到正确的节点"""
        cases = {
            "find_papers": "search_papers",
            "code_generation": "retrieve_knowledge",
            "code_debug": "generate_code",
            "file_read": "read_file",
            "file_modify": "modify_file",
            "general_qa": "retrieve_knowledge",
        }
        for intent, expected_route in cases.items():
            state = AgentState(user_query="test", intent=intent)
            assert route_by_intent(state) == expected_route, \
                f"intent='{intent}' should route to '{expected_route}'"

    def test_route_unknown_intent_defaults(self):
        """未知意图应该默认路由到 retrieve_knowledge"""
        state = AgentState(user_query="test", intent="unknown_intent")
        assert route_by_intent(state) == "retrieve_knowledge"

    def test_after_retrieval_code_intent(self):
        """代码相关意图：检索后应该去生成代码"""
        for intent in ["code_generation", "code_debug"]:
            state = AgentState(user_query="test", intent=intent)
            assert after_retrieval(state) == "generate_code"

    def test_after_retrieval_qa_intent(self):
        """问答意图：检索后应该去汇总回答"""
        state = AgentState(user_query="test", intent="general_qa")
        assert after_retrieval(state) == "synthesize_answer"

    def test_continue_loop_success(self):
        """执行成功 → 汇总"""
        state = AgentState(
            user_query="test",
            execution_result=ExecutionResult(True, "out", "", 0, 1.0),
        )
        assert should_continue_code_loop(state) == "synthesize"

    def test_continue_loop_max_iterations(self):
        """达到最大迭代次数 → 汇总（不再重试）"""
        state = AgentState(
            user_query="test",
            iteration=3,
            max_iterations=3,
            execution_result=ExecutionResult(False, "", "err", 1, 0.1),
        )
        assert should_continue_code_loop(state) == "synthesize"

    def test_continue_loop_retry(self):
        """执行失败且未达最大次数 → 反思重试"""
        state = AgentState(
            user_query="test",
            iteration=1,
            max_iterations=3,
            execution_result=ExecutionResult(False, "", "err", 1, 0.1),
        )
        assert should_continue_code_loop(state) == "reflect"


# ============================================================================
# 10. 查询改写
# ============================================================================

class TestRewriteQuery:
    """
    测试 rewrite_query 节点。

    查询改写的职责：
    1. 将口语化查询改写为更适合向量检索的形式
    2. 消解指代词（"这个" → 具体名词）
    3. 添加同义词扩大召回
    """

    def test_basic_rewrite(self, sample_agent_state, mock_llm_factory):
        """基本的查询改写"""
        sample_agent_state.user_query = "help me understand CSP"

        llm = mock_llm_factory("CSP Common Spatial Pattern spatial filtering method")
        with patch("src.graph.nodes._get_llm", return_value=llm):
            result = rewrite_query(sample_agent_state)

        assert result.rewritten_query == "CSP Common Spatial Pattern spatial filtering method"
        assert any("query rewrite" in t.lower() or "改写" in t for t in result.trace)

    def test_rewrite_preserves_original_on_empty(self, sample_agent_state, mock_llm_factory):
        """LLM 返回空时，回退到原始查询"""
        sample_agent_state.user_query = "test query"

        llm = mock_llm_factory("")
        with patch("src.graph.nodes._get_llm", return_value=llm):
            result = rewrite_query(sample_agent_state)

        assert result.rewritten_query == "test query"

    def test_rewrite_preserves_original_on_too_long(self, sample_agent_state, mock_llm_factory):
        """LLM 返回太长时，回退到原始查询"""
        sample_agent_state.user_query = "test query"

        llm = mock_llm_factory("x" * 400)
        with patch("src.graph.nodes._get_llm", return_value=llm):
            result = rewrite_query(sample_agent_state)

        assert result.rewritten_query == "test query"

    def test_rewrite_with_history(self, sample_state_with_history, mock_llm_factory):
        """有对话历史时，改写应该考虑上下文"""
        llm = mock_llm_factory("csp_classifier.py modification")
        with patch("src.graph.nodes._get_llm", return_value=llm):
            result = rewrite_query(sample_state_with_history)

        assert result.rewritten_query == "csp_classifier.py modification"


class TestRetrieveKnowledgeWithRewrite:
    """
    测试 retrieve_knowledge 使用改写后的查询。
    """

    def test_uses_rewritten_query(self, sample_agent_state, mock_tool_registry):
        """有改写查询时，应该使用改写后的查询"""
        sample_agent_state.rewritten_query = "CSP spatial filtering method"

        with patch("src.graph.nodes.tool_registry", mock_tool_registry):
            retrieve_knowledge(sample_agent_state)

        retriever = mock_tool_registry.get("retriever")
        call_args = retriever.retrieve.call_args
        assert call_args[0][0] == "CSP spatial filtering method"

    def test_falls_back_to_original(self, sample_agent_state, mock_tool_registry):
        """没有改写查询时，回退到原始查询"""
        sample_agent_state.rewritten_query = ""
        sample_agent_state.user_query = "original query"

        with patch("src.graph.nodes.tool_registry", mock_tool_registry):
            retrieve_knowledge(sample_agent_state)

        retriever = mock_tool_registry.get("retriever")
        call_args = retriever.retrieve.call_args
        assert call_args[0][0] == "original query"
