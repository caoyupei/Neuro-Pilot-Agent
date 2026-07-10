"""
LangGraph 状态图构建器

状态流转：
┌─────────────────┐
│ classify_intent │
└────────┬────────┘
         │
    ┌────┴────────────────────┐
    ▼                         ▼
┌─────────────┐        ┌─────────────┐
│ search_papers│        │ retrieve    │
│ (找论文)     │        │ knowledge   │
└──────┬──────┘        └──────┬──────┘
       │                      │
       ▼                      ▼
┌─────────────┐        ┌─────────────┐
│ download    │        │ synthesize  │
│ papers      │        │ / generate  │
└─────────────┘        └──────┬──────┘
                              │
                         ┌────┴────┐
                         ▼         ▼
                   ┌─────────┐ ┌─────────┐
                   │ success │ │ execute │
                   └─────────┘ │ code    │
                               └────┬────┘
                                    │
                              ┌─────┴─────┐
                              ▼           ▼
                        ┌─────────┐ ┌─────────┐
                        │ synthesize│ │ reflect │
                        └─────────┘ └────┬────┘
                                         │
                                         ▼
                                    ┌─────────┐
                                    │ generate│
                                    │ code    │
                                    └─────────┘
"""
from langgraph.graph import StateGraph, END

from .state import AgentState
from .nodes import (
    classify_intent,
    rewrite_query,
    retrieve_knowledge,
    search_papers,
    download_papers,
    generate_code,
    execute_code,
    reflect_on_error,
    synthesize_answer,
    read_file,
    modify_file,
)
from .edges import route_by_intent, after_retrieval, should_continue_code_loop


def build_agent_graph() -> StateGraph:
    """构建 Agent 状态图"""
    workflow = StateGraph(AgentState)

    # 添加节点
    workflow.add_node("classify_intent", classify_intent)
    workflow.add_node("rewrite_query", rewrite_query)
    workflow.add_node("retrieve_knowledge", retrieve_knowledge)
    workflow.add_node("search_papers", search_papers)
    workflow.add_node("download_papers", download_papers)
    workflow.add_node("generate_code", generate_code)
    workflow.add_node("execute_code", execute_code)
    workflow.add_node("reflect_on_error", reflect_on_error)
    workflow.add_node("synthesize_answer", synthesize_answer)
    workflow.add_node("read_file", read_file)
    workflow.add_node("modify_file", modify_file)

    # 入口
    workflow.set_entry_point("classify_intent")

    # 意图路由：需要检索的意图先经过查询改写
    workflow.add_conditional_edges(
        "classify_intent",
        route_by_intent,
        {
            "search_papers": "rewrite_query",      # 先改写再搜索论文
            "retrieve_knowledge": "rewrite_query",  # 先改写再检索
            "generate_code": "generate_code",
            "read_file": "read_file",
            "modify_file": "modify_file",
        },
    )

    # 查询改写后，根据意图路由到不同的检索节点
    def after_rewrite(state: AgentState) -> str:
        if state.intent == "find_papers":
            return "search_papers"
        return "retrieve_knowledge"

    workflow.add_conditional_edges(
        "rewrite_query",
        after_rewrite,
        {
            "search_papers": "search_papers",
            "retrieve_knowledge": "retrieve_knowledge",
        },
    )

    # 论文搜索后直接结束（显示论文列表，等待用户在 CLI 中选择）
    workflow.add_edge("search_papers", "synthesize_answer")

    # 文件操作后 → 结束
    workflow.add_edge("read_file", END)
    workflow.add_edge("modify_file", END)

    # 知识检索后 → 代码生成或汇总
    workflow.add_conditional_edges(
        "retrieve_knowledge",
        after_retrieval,
        {"generate_code": "generate_code", "synthesize_answer": "synthesize_answer"},
    )

    # 代码生成 → 执行
    workflow.add_edge("generate_code", "execute_code")

    # 执行后 → 成功则汇总，失败则反思
    workflow.add_conditional_edges(
        "execute_code",
        should_continue_code_loop,
        {"synthesize": "synthesize_answer", "reflect": "reflect_on_error"},
    )

    # 反思后 → 重新生成代码
    workflow.add_edge("reflect_on_error", "generate_code")

    # 汇总后 → 结束
    workflow.add_edge("synthesize_answer", END)

    return workflow


def compile_agent_graph():
    """编译状态图"""
    return build_agent_graph().compile()
