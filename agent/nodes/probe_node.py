"""probe_node：调用 probe_metadata，填充元数据（失败时安全记录错误供上层判 INCONCLUSIVE）。"""
from agent.state import AgentState
from tools.probe import probe_metadata


def probe_node(state: AgentState) -> dict:
    """获取视频元数据；若文件损坏或 ffprobe 失败则记录错误而不中断整批任务。"""
    video_path = state["video_path"]
    try:
        meta = probe_metadata(video_path)
    except Exception as exc:
        meta = {"error": f"元数据探测失败: {exc}"}
    return {
        "metadata": meta,
        "iteration": state.get("iteration", 0) + 1,
    }