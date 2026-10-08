"""Agent 状态图的基础验证。"""
from agent.graph import build_graph

def _run_graph(video_path: str) -> dict:
    graph = build_graph()
    initial_state = {
        "video_path": video_path,
        "metadata": None,
        "frame_drops": None,
        "stutter": None,
        "freeze": None,
        "optical_flow": None,
        "ssim": None,
        "reasoning": None,          # ← 新增
        "iteration": 0,
        "messages": [],
        "report": None,
    }
    return graph.invoke(initial_state)


def test_graph_runs_on_normal_video():
    result = _run_graph("data/test1.mp4")
    assert result["report"] is not None
    assert "未发现异常" in result["report"]


def test_graph_detects_gap_video():
    result = _run_graph("data/test1_gap.mp4")
    assert "丢帧" in result["report"]
    assert "3.0" in result["report"]


def test_graph_fills_metadata():
    result = _run_graph("data/test1.mp4")
    assert result["metadata"]["width"] == 1920
    assert result["metadata"]["height"] == 1080
    assert result["metadata"]["fps"] > 0

def test_graph_reasoning_on_gap_video():
    """有丢帧的视频，应经过 reasoning 节点。"""
    result = _run_graph("data/test1_gap.mp4")
    assert result["reasoning"] is not None
    assert "丢帧" in result["reasoning"]


def test_graph_skips_reasoning_on_normal_video():
    """正常视频，reasoning 应保持 None。"""
    result = _run_graph("data/test1.mp4")
    assert result["reasoning"] is None