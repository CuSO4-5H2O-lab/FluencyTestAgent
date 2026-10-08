"""probe_node：调用 probe_metadata，填充元数据。"""
from agent.state import AgentState
from tools.probe import probe_metadata


def probe_node(state: AgentState) -> dict:
    """获取视频元数据。"""
    video_path = state["video_path"]
    meta = probe_metadata(video_path)
    return {
        "metadata": meta,
        "iteration": state.get("iteration", 0) + 1,
    }