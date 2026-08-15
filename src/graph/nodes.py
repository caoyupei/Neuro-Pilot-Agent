"""
LangGraph 节点函数 - 支持对话历史（短期记忆）

核心改进：
- 意图分类时考虑对话上下文
- 回答生成时引用历史对话
- 支持指代消解（"刚才那个"、"继续"）
"""
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from config.settings import DASHSCOPE_API_KEY, DASHSCOPE_MODEL, AGENT_TEMPERATURE
from .state import AgentState
from src.tools.registry import create_default_registry
from src.tools.paper_manager import PaperManager

# 工具注册表
tool_registry = create_default_registry()

# 论文管理器（懒加载）
_paper_manager = None


def _get_paper_manager():
    global _paper_manager
    if _paper_manager is None:
        _paper_manager = PaperManager(retriever=tool_registry.get("retriever"))
    return _paper_manager


def _get_llm(temperature=None):
    """获取 DashScope LLM 实例"""
    return ChatOpenAI(
        model=DASHSCOPE_MODEL,
        api_key=DASHSCOPE_API_KEY,
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        temperature=temperature or AGENT_TEMPERATURE,
        timeout=60,  # 60 秒超时，避免无限等待
        max_retries=2,
    )


def _build_history_context(history: list, max_turns: int = 3) -> str:
    """构建对话历史上下文"""
    if not history:
        return ""

    recent = history[-(max_turns * 2):]  # 最近 N 轮
    context = "\n【对话历史】\n"
    for msg in recent:
        role = "用户" if msg["role"] == "user" else "助手"
        content = msg["content"][:200]  # 截断过长内容
        context += f"{role}: {content}\n"
    return context


# ==================== 意图分类规则 ====================

INTENT_RULES = {
    "find_papers": [
        "搜索论文", "查找论文", "找论文", "论文推荐", "最新研究",
        "papers", "find papers", "search papers", "literature",
        "有哪些论文", "推荐论文", "相关文献", "研究进展",
    ],
    "code_generation": [
        "写代码", "生成代码", "实现", "编写", "代码示例",
        "code", "generate", "implement", "program", "script",
        "帮我写", "写一个", "实现一个", "用代码",
    ],
    "code_debug": [
        "报错", "错误", "修复", "调试", "出错", "失败",
        "debug", "error", "fix", "bug", "traceback",
        "这段代码", "运行不了", "怎么解决",
    ],
    "file_read": [
        "读取文件", "查看文件", "看一下", "打开文件",
        "read file", "show file", "cat ",
        "读取", "查看", "内容是什么",
    ],
    "file_modify": [
        "修改文件", "改一下", "添加功能", "删掉",
        "modify", "edit", "update", "change",
        "修改", "改改", "加上", "删除",
    ],
}


def _rule_based_intent(query: str) -> str:
    """基于规则的意图分类"""
    query_lower = query.lower()
    for intent, keywords in INTENT_RULES.items():
        if any(kw in query_lower for kw in keywords):
            return intent
    return ""


# ==================== 文件操作辅助 ====================

def _extract_file_path(query: str, file_context: dict = None) -> str:
    """
    从用户输入中提取文件路径

    改进：
    1. 优先从输入中提取（只匹配 ASCII 文件名，避免中文字符混入）
    2. 如果没有，从文件上下文中获取（"那个文件"、"继续修改"）
    """
    import re
    patterns = [
        r'[a-zA-Z0-9_/\\.-]+\.[a-zA-Z0-9]+',  # 只匹配 ASCII 文件名
        r'["\']([^"\']+)["\']',
    ]
    for pattern in patterns:
        match = re.search(pattern, query)
        if match:
            return match.group(0) if not match.groups() else match.group(1)

    # 如果没有明确文件名，检查是否指代之前的文件
    if file_context and file_context.get("current_file"):
        # 检查是否有指代词
        refer_words = ["那个", "这个", "刚才", "继续", "它", "该文件"]
        if any(word in query for word in refer_words):
            return file_context["current_file"]

    return ""


def _build_file_context(file_context: dict) -> str:
    """构建文件上下文信息"""
    if not file_context:
        return ""

    current = file_context.get("current_file", "")
    history = file_context.get("file_history", {})

    if not current and not history:
        return ""

    ctx = "\n【文件上下文】\n"
    if current:
        ctx += f"当前讨论的文件: {current}\n"

    if history:
        ctx += "最近操作的文件:\n"
        for f, info in list(history.items())[-3:]:  # 最近 3 个文件
            ctx += f"  - {f}: {info.get('last_action', '未知')}\n"

    return ctx


# ==================== 节点函数 ====================

def rewrite_query(state: AgentState) -> AgentState:
    """
    查询改写 — 提升 RAG 检索和 arXiv 搜索质量

    为什么要改写？
    - 用户的口语化查询往往不适合向量检索
      例："帮我看看 CSP 怎么用" → "CSP Common Spatial Pattern usage"
    - 中文查询在 arXiv 搜索效果差
      例："脑机接口论文" → "brain-computer interface BCI"
    - 短查询缺少上下文，向量检索效果差
      例："这个方法" → "CSP spatial filtering method"
    - 添加同义词扩大召回
      例："脑电解码" → "EEG decoding brain-computer interface BCI"

    改写策略：
    1. 将中文翻译为英文（arXiv 和学术文献以英文为主）
    2. 消解指代词（"这个"→具体名词，"它"→具体名词）
    3. 添加相关同义词或英文术语
    4. 去除口语化表达（"帮我看看"、"能不能"）
    5. 保持简洁，不超过 80 字
    6. 如果查询已经是英文且很清晰，直接返回原文
    """
    history_ctx = _build_history_context(state.conversation_history, max_turns=2)

    prompt = f"""你是一个学术查询改写专家。将用户查询改写为适合 arXiv 论文搜索和向量检索的英文查询。

改写规则：
1. 翻译为英文（学术文献以英文为主）
2. 消解指代词（"这个"→具体名词，"它"→具体名词）
3. 添加相关同义词和缩写（如 "脑机接口" → "brain-computer interface BCI"）
4. 去除口语化表达（"帮我看看"、"能不能"、"帮我找"）
5. 保持简洁，不超过 80 个单词
6. 如果查询已经是英文且很清晰，直接返回原文

{history_ctx}

用户查询：{state.user_query}

只返回改写后的英文查询，不要解释。"""

    llm = _get_llm(temperature=0)
    response = llm.invoke([HumanMessage(content=prompt)])
    rewritten = response.content.strip()

    # 如果 LLM 返回空或太长，回退到原始查询
    if not rewritten or len(rewritten) > 300:
        rewritten = state.user_query

    state.rewritten_query = rewritten
    state.add_trace(f"查询改写: '{state.user_query}' → '{rewritten}'")
    return state


from pydantic import BaseModel, Field
from config.logging_config import logger


class IntentResult(BaseModel):
    """意图分类结构化输出"""
    intent: str = Field(description="类别名称: find_papers / code_generation / code_debug / file_read / file_modify / general_qa")
    reasoning: str = Field(default="", description="意图分类理由")


def classify_intent(state: AgentState) -> AgentState:
    """
    分类用户意图（考虑对话历史与 Pydantic 结构化输出）

    改进：
    - 规则匹配优先
    - LLM 兜底时使用 structured_output 进行类型强约束
    - 结合系统的统一 logger 记录分流跟踪
    """
    # 先用规则匹配
    intent = _rule_based_intent(state.user_query)

    # 规则匹配失败时用 LLM
    if not intent:
        history_ctx = _build_history_context(state.conversation_history)

        prompt = f"""判断用户意图，只返回指定类别名称。
{history_ctx}

当前用户输入：{state.user_query}

类别：find_papers / code_generation / code_debug / file_read / file_modify / general_qa"""

        llm = _get_llm(temperature=0)
        try:
            structured_llm = llm.with_structured_output(IntentResult)
            res = structured_llm.invoke([HumanMessage(content=prompt)])
            intent = res.intent.strip().lower()
        except Exception as e:
            logger.warning(f"结构化意图分类回退到文本模式: {e}")
            response = llm.invoke([HumanMessage(content=prompt)])
            intent = response.content.strip().lower()

    valid = ["find_papers", "code_generation", "code_debug", "file_read", "file_modify", "general_qa"]
    state.intent = intent if intent in valid else "general_qa"
    state.add_trace(f"意图分类: {state.intent}")
    logger.info(f"[Node: classify_intent] Query: '{state.user_query[:40]}' -> Intent: '{state.intent}'")
    return state


def retrieve_knowledge(state: AgentState) -> AgentState:
    """
    从知识库检索相关文档

    改进：优先使用改写后的查询，回退到原始查询
    """
    retriever = tool_registry.get("retriever")
    if retriever:
        # 优先使用改写后的查询（语义更清晰，检索效果更好）
        query = state.rewritten_query or state.user_query

        docs = retriever.retrieve(query, top_k=5)
        state.retrieved_docs = docs
        state.add_trace(f"检索到 {len(docs)} 个文档块 (查询: '{query[:50]}')")
    return state


def read_file(state: AgentState) -> AgentState:
    """
    读取文件内容

    改进：读取后更新文件上下文，方便后续指代
    """
    from src.tools.file_manager import FileManager
    fm = FileManager()

    file_path = _extract_file_path(state.user_query, state.file_context)
    if not file_path:
        state.final_answer = "❌ 请指定要读取的文件路径，如：读取 test.py"
        return state

    result = fm.read_file(file_path)
    if result["success"]:
        state.final_answer = f"## 📄 {file_path}\n\n```python\n{result['content']}\n```"
        state.add_trace(f"读取文件: {file_path}")

        # 更新文件上下文
        state.file_context["current_file"] = file_path
        if "file_history" not in state.file_context:
            state.file_context["file_history"] = {}
        state.file_context["file_history"][file_path] = {
            "last_action": "读取",
            "content_preview": result["content"][:200],
        }
    else:
        state.final_answer = f"❌ {result['error']}"
    return state


def modify_file(state: AgentState) -> AgentState:
    """
    修改现有代码文件

    改进：
    1. 支持指代（"那个文件"、"继续修改"）
    2. 更新文件上下文
    """
    from src.tools.file_manager import FileManager
    fm = FileManager()

    file_path = _extract_file_path(state.user_query, state.file_context)
    if not file_path:
        # 尝试从上下文获取
        if state.file_context.get("current_file"):
            file_path = state.file_context["current_file"]
        else:
            state.final_answer = "❌ 请指定要修改的文件路径"
            return state

    # 读取原文件
    read_result = fm.read_file(file_path)
    if not read_result["success"]:
        state.final_answer = f"❌ {read_result['error']}"
        return state

    # 构建对话历史上下文
    history_ctx = _build_history_context(state.conversation_history)

    # 用 LLM 生成修改后的代码
    prompt = f"""你是一个 Python 代码修改专家。根据用户需求修改代码。
{history_ctx}

原文件 ({file_path}):
```python
{read_result['content']}
```

用户需求：{state.user_query}

请输出修改后的完整代码。只输出代码，不要解释。"""

    llm = _get_llm()
    response = llm.invoke([HumanMessage(content=prompt)])

    # 提取代码
    import re
    code = response.content
    code_match = re.search(r'```python\s*\n(.*?)```', code, re.DOTALL)
    if code_match:
        code = code_match.group(1).strip()
    elif "```" in code:
        code_match = re.search(r'```\w*\s*\n(.*?)```', code, re.DOTALL)
        if code_match:
            code = code_match.group(1).strip()

    # 保存修改
    save_result = fm.write_file(file_path, code, overwrite=True)

    state.generated_code = code
    state.final_answer = f"## ✏️ 已修改 {file_path}\n\n```python\n{code}\n```\n\n{save_result['message']}"
    state.add_trace(f"修改文件: {file_path}")

    # 更新文件上下文
    state.file_context["current_file"] = file_path
    if "file_history" not in state.file_context:
        state.file_context["file_history"] = {}
    state.file_context["file_history"][file_path] = {
        "last_action": "修改",
        "last_change": state.user_query,
    }

    return state


def search_papers(state: AgentState) -> AgentState:
    """搜索 arXiv 论文"""
    pm = _get_paper_manager()

    # 优先使用改写后的英文查询（arXiv 搜索英文效果更好）
    search_query = state.rewritten_query or state.user_query
    papers = pm.search(search_query, max_results=5)

    # 如果改写后搜不到，回退到原始查询
    if not papers and state.rewritten_query:
        papers = pm.search(state.user_query, max_results=5)
        if papers:
            state.add_trace(f"改写查询无结果，回退到原始查询: {state.user_query}")

    state.arxiv_results = [
        {"title": p.title, "authors": p.authors, "abstract": p.abstract,
         "url": p.url, "pdf_url": p.pdf_url, "published": p.published}
        for p in papers
    ]
    state.final_answer = pm.format_papers(papers)
    state.need_paper_selection = True
    state.add_trace(f"搜索到 {len(papers)} 篇论文，等待用户选择")

    # 如果没搜到论文，给出提示
    if not papers:
        state.final_answer = f"未找到与 \"{search_query}\" 相关的论文。\n\n"
        state.final_answer += "建议：\n"
        state.final_answer += "- 使用英文关键词搜索\n"
        state.final_answer += "- 尝试更宽泛的关键词\n"
        state.final_answer += "- 检查网络连接"
        state.need_paper_selection = False

    return state


def download_papers(state: AgentState) -> AgentState:
    """下载用户选择的论文并入库"""
    # 如果用户还没选择论文，跳过下载（保持 final_answer 为论文列表）
    if not state.selected_papers.strip():
        state.add_trace("等待用户选择论文，跳过下载")
        return state

    from src.tools.paper_manager import Paper
    pm = _get_paper_manager()
    papers = [Paper(**p) for p in state.arxiv_results]

    selection = state.selected_papers.strip().lower()
    if selection == "all":
        indices = list(range(len(papers)))
    else:
        indices = [int(i.strip()) - 1 for i in selection.split(",") if i.strip().isdigit()]

    if not indices:
        state.add_trace("用户跳过论文下载")
        return state

    result = pm.download_and_ingest(papers, indices)
    state.paper_ingest_result = result
    state.final_answer = result
    state.need_paper_selection = False
    state.add_trace("论文下载完成")
    return state


def generate_code(state: AgentState) -> AgentState:
    """
    生成代码（考虑对话历史）

    改进：
    1. 结合历史对话理解上下文
    2. 同时获取 LLM 建议的文件名
    3. 首次生成时自动保存代码到文件
    """
    code_gen = tool_registry.get("code_generator")
    if code_gen:
        context = "\n\n".join([d.page_content for d in state.retrieved_docs[:3]]) if state.retrieved_docs else ""
        error = state.execution_result.stderr if state.execution_result and not state.execution_result.success else None

        # 构建对话历史上下文
        history_ctx = _build_history_context(state.conversation_history)

        # 增强需求描述
        requirement = state.user_query
        if history_ctx:
            requirement = f"{history_ctx}\n\n当前需求：{state.user_query}"

        # 生成代码（返回 code + filename）
        code, filename = code_gen.generate(
            requirement=requirement,
            context=context,
            error_feedback=error,
        )
        state.generated_code = code
        state.generated_filename = filename
        state.iteration += 1
        state.add_trace(f"生成代码（第 {state.iteration} 次）")

        # 首次生成时自动保存代码到文件
        if state.iteration == 1 and code and filename:
            try:
                from src.tools.file_manager import FileManager
                fm = FileManager()
                save_result = fm.write_file(filename, code)
                if save_result.get("success"):
                    state.code_saved = True
                    state.add_trace(f"代码已保存: {filename}")
            except Exception as e:
                state.add_trace(f"自动保存失败: {e}")
    return state


def execute_code(state: AgentState) -> AgentState:
    """执行代码"""
    executor = tool_registry.get("code_executor")
    if executor and state.generated_code:
        result = executor.execute(state.generated_code)
        state.execution_result = result

        if result.success:
            state.add_trace("代码执行成功")
        else:
            state.error_history.append(result.stderr)
            state.add_trace(f"代码执行失败")
    return state


def reflect_on_error(state: AgentState) -> AgentState:
    """反思错误"""
    if not state.execution_result or state.execution_result.success:
        return state

    prompt = f"""分析代码错误，给出修复建议。

代码：```python
{state.generated_code}
```

错误：{state.execution_result.stderr}

历史错误：{chr(10).join(state.error_history[:-1]) if len(state.error_history) > 1 else '无'}

分析原因和修复方案（简洁）。"""

    llm = _get_llm()
    response = llm.invoke([HumanMessage(content=prompt)])
    state.reflection = response.content
    state.add_trace("反思完成")
    return state


def synthesize_answer(state: AgentState) -> AgentState:
    """
    汇总最终回答（考虑对话历史）

    改进：回答时引用历史对话，保持连贯性
    """
    if state.intent == "find_papers":
        pass  # 已在 search_papers 中处理
    elif state.intent in ["code_generation", "code_debug"]:
        state.final_answer = _format_code_result(state)
    elif state.intent == "file_read":
        pass  # 已在 read_file 中处理
    elif state.intent == "file_modify":
        pass  # 已在 modify_file 中处理
    else:
        state.final_answer = _format_qa_result(state)

    state.add_trace("生成最终回答")
    return state


# ==================== 辅助函数 ====================

def _format_code_result(state: AgentState) -> str:
    """格式化代码结果"""
    output = "## 代码生成结果\n\n"
    output += f"```python\n{state.generated_code}\n```\n\n"

    # 显示文件保存状态
    if state.code_saved and state.generated_filename:
        output += f"💾 代码已保存: `{state.generated_filename}`\n"
    elif state.generated_filename:
        output += f"📄 建议文件名: `{state.generated_filename}`\n"

    if state.execution_result:
        if state.execution_result.success:
            output += f"✅ 执行成功（{state.execution_result.execution_time:.1f}s）\n"
            if state.execution_result.stdout:
                output += f"```\n{state.execution_result.stdout}\n```\n"
        else:
            output += f"❌ 执行失败\n```\n{state.execution_result.stderr}\n```\n"
            if state.reflection:
                output += f"\n**分析**: {state.reflection}\n"
            if state.iteration >= state.max_iterations:
                output += f"\n⚠️ 已达到最大重试次数（{state.max_iterations} 次）\n"
    return output


def _format_qa_result(state: AgentState) -> str:
    """
    格式化问答结果（支持对话历史）

    改进：回答时考虑历史对话上下文
    """
    context = "\n\n".join([d.page_content for d in state.retrieved_docs[:3]]) if state.retrieved_docs else ""

    # 构建对话历史上下文
    history_ctx = _build_history_context(state.conversation_history, max_turns=3)

    prompt = f"""你是 BCI 领域的研究助手。基于参考资料和对话历史回答问题。
{history_ctx}

参考资料：
{context[:2000]}

当前问题：{state.user_query}

请准确、简洁地回答。如果问题涉及历史对话，请结合上下文回答。"""

    llm = _get_llm()
    response = llm.invoke([HumanMessage(content=prompt)])
    return response.content
