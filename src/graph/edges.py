"""
LangGraph 条件路由 - 决定执行流向
"""
from .state import AgentState


def route_by_intent(state: AgentState) -> str:
    """根据意图路由"""
    route_map = {
        "find_papers": "search_papers",      # 找论文 → 搜索 arXiv
        "code_generation": "retrieve_knowledge",  # 生成代码 → 先检索知识库
        "code_debug": "generate_code",       # 调试代码 → 直接生成
        "file_read": "read_file",            # 读取文件
        "file_modify": "modify_file",        # 修改文件
        "general_qa": "retrieve_knowledge",  # 一般问答 → 先检索知识库
    }
    return route_map.get(state.intent, "retrieve_knowledge")


def after_retrieval(state: AgentState) -> str:
    """检索后路由"""
    if state.intent in ["code_generation", "code_debug"]:
        return "generate_code"
    return "synthesize_answer"


def should_continue_code_loop(state: AgentState) -> str:
    """判断是否继续代码修复循环"""
    if state.execution_result and state.execution_result.success:
        return "synthesize"
    if state.iteration >= state.max_iterations:
        return "synthesize"
    return "reflect"


def after_paper_search(state: AgentState) -> str:
    """论文搜索后路由"""
    if state.selected_papers:
        return "download_papers"
    return "synthesize_answer"
