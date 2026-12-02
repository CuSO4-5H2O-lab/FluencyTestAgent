"""screening_node：调用粗筛工具，填充丢帧/卡顿/冻结/渐进卡顿与全局低帧率校验结果。"""
from agent.state import AgentState
from tools.frame_drop import _get_pts_list, detect_frame_drop
from tools.stutter import detect_stutter, detect_freeze
from tools.cusum_detect import detect_progressive_stutter


def screening_node(state: AgentState) -> dict:
    """粗筛：单次提取 PTS，复用完成丢帧、卡顿段、PTS 长间隔与鲁棒 CUSUM 渐进式卡顿检测。"""
    video_path = state["video_path"]
    baseline_video = state.get("baseline_video")
    expected_fps = state.get("expected_fps")

    pts_list = _get_pts_list(video_path)
    drops = detect_frame_drop(
        video_path,
        baseline_video=baseline_video,
        expected_fps=expected_fps,
        pts_list=pts_list,
    )
    stutter = detect_stutter(video_path, drops=drops)
    freeze = detect_freeze(video_path, drops=drops)
    progressive_stutter = detect_progressive_stutter(video_path, pts_list=pts_list)

    return {
        "frame_drops": drops,
        "stutter": stutter,
        "freeze": freeze,
        "progressive_stutter": progressive_stutter,
        "iteration": state.get("iteration", 0) + 1,
    }