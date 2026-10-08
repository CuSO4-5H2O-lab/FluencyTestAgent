"""LangGraph 状态图。"""
from langgraph.graph import StateGraph, START, END
from agent.state import AgentState
from agent.nodes.probe_node import probe_node
from agent.nodes.screening_node import screening_node
from agent.nodes.reasoning_node import reasoning_node
from agent.nodes.report_node import report_node


def route_after_screening(state: AgentState) -> str:
    """粗筛后路由：有异常进推理，无异常直接出报告。"""
    drops = state.get("frame_drops") or {}
    if drops.get("count", 0) > 0:
        return "reasoning"
    return "report"


def build_graph():
    """构建 Agent 状态图。"""
    graph = StateGraph(AgentState)

    graph.add_node("probe", probe_node)
    graph.add_node("screening", screening_node)
    graph.add_node("reasoning", reasoning_node)
    graph.add_node("report", report_node)

    graph.add_edge(START, "probe")
    graph.add_edge("probe", "screening")
    graph.add_conditional_edges(
        "screening",
        route_after_screening,
        {
            "reasoning": "reasoning",
            "report": "report",
        },
    )
    graph.add_edge("reasoning", "report")
    graph.add_edge("report", END)

    return graph.compile()