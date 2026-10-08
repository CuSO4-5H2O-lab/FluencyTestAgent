"""screening_node：调用粗筛工具，填充丢帧/卡顿/冻结结果。"""
from agent.state import AgentState
from tools.frame_drop import detect_frame_drop
from tools.stutter import detect_stutter, detect_freeze


def screening_node(state: AgentState) -> dict:
    """粗筛：丢帧、卡顿段、冻结。"""
    video_path = state["video_path"]

    drops = detect_frame_drop(video_path)
    stutter = detect_stutter(video_path)
    freeze = detect_freeze(video_path)

    return {
        "frame_drops": drops,
        "stutter": stutter,
        "freeze": freeze,
        "iteration": state.get("iteration", 0) + 1,
    }