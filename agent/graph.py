"""LangGraph 状态图。"""
from langgraph.graph import StateGraph, START, END
from agent.state import AgentState
from agent.nodes.probe_node import probe_node
from agent.nodes.screening_node import screening_node
from agent.nodes.ssim_screening_node import ssim_screening_node
from agent.nodes.refine_node import refine_node
from agent.nodes.reasoning_node import reasoning_node
from agent.nodes.report_node import report_node


def _has_anomalies(state: AgentState) -> bool:
    """判断 PTS 粗筛、全局帧率校验、渐进式卡顿或 SSIM 初筛是否检出任何异常。"""
    drops = state.get("frame_drops") or {}
    stutter = state.get("stutter") or {}
    freeze = state.get("freeze") or {}
    progressive = state.get("progressive_stutter") or {}
    ssim_res = state.get("ssim_screening") or {}
    low_fps = drops.get("low_fps") or {}
    return bool(
        drops.get("count", 0) > 0
        or low_fps.get("is_low_fps", False)
        or stutter.get("total_segments", 0) > 0
        or freeze.get("count", 0) > 0
        or progressive.get("count", 0) > 0
        or ssim_res.get("suspect_freeze", False)
    )


def route_after_probe(state: AgentState) -> str:
    """元数据探测失败时直接出 INCONCLUSIVE 报告，避免在损坏文件上重复解码。"""
    meta = state.get("metadata") or {}
    return "report" if meta.get("error") else "screening"


def route_after_screening(state: AgentState) -> str:
    """PTS 与 SSIM 双重筛查后：任一异常进精验，全部正常直接出报告。"""
    return "refine" if _has_anomalies(state) else "report"


def route_after_refine(state: AgentState) -> str:
    """精验后：未关闭 LLM 且有异常证据时进 LLM 辅助总结，否则直接出报告。"""
    if state.get("skip_llm"):
        return "report"
    return "reasoning" if _has_anomalies(state) else "report"


def build_graph():
    graph = StateGraph(AgentState)

    graph.add_node("probe", probe_node)
    graph.add_node("screening", screening_node)
    graph.add_node("ssim_screening", ssim_screening_node)
    graph.add_node("refine", refine_node)
    graph.add_node("reasoning", reasoning_node)
    graph.add_node("report", report_node)

    graph.add_edge(START, "probe")
    graph.add_conditional_edges("probe", route_after_probe, {
        "screening": "screening",
        "report": "report",
    })
    # 丢帧(PTS)与画面冻结(SSIM)彼此独立，不再因检测到丢帧而短路冻结筛查
    graph.add_edge("screening", "ssim_screening")
    graph.add_conditional_edges("ssim_screening", route_after_screening, {
        "refine": "refine",
        "report": "report",
    })
    graph.add_conditional_edges("refine", route_after_refine, {
        "reasoning": "reasoning",
        "report": "report",
    })
    graph.add_edge("reasoning", "report")
    graph.add_edge("report", END)

    return graph.compile()