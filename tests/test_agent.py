"""Agent 状态图的基础验证。"""
import subprocess
from unittest.mock import MagicMock, patch
import pytest

from agent.graph import build_graph
from agent.nodes.refine_node import _collect_refine_windows, _classify_freeze_window, refine_node
from agent.nodes.reasoning_node import _build_prompt, reasoning_node
from agent.nodes.report_node import report_node
from agent.nodes.ssim_screening_node import ssim_screening_node, _compute_sample_step
from tools.probe import probe_metadata
from tools._subprocess_utils import CREATE_NO_WINDOW


def _run_graph(
    video_path: str,
    baseline_video: str | None = None,
    expected_fps: float | None = None,
    skip_llm: bool = False,
) -> dict:
    graph = build_graph()
    initial_state = {
        "video_path": video_path,
        "baseline_video": baseline_video,
        "expected_fps": expected_fps,
        "skip_llm": skip_llm,
        "metadata": None,
        "frame_drops": None,
        "stutter": None,
        "freeze": None,
        "progressive_stutter": None,
        "optical_flow": None,
        "reasoning": None,
        "iteration": 0,
        "report": None,
        "summary": None,
        "ssim_screening": None,
        "ssim_refine": None,
    }
    return graph.invoke(initial_state)


def test_graph_runs_on_normal_video():
    result = _run_graph("data/test1_30fps.mp4")
    assert result["report"] is not None
    assert "未发现异常" in result["report"]


def test_graph_runs_on_normal_60fps_video():
    """60fps 正常录像（由 test7_oneFreeze_60fps.mp4 冻结前片段无损截取）应稳定判为 PASS。"""
    result = _run_graph("data/test7_normal_60fps.mp4", expected_fps=60.0, skip_llm=True)
    assert result["summary"]["verdict"] == "PASS"
    assert result["metadata"]["fps"] >= 59.0
    assert result["frame_drops"]["count"] == 0
    assert result["ssim_screening"]["suspect_freeze"] is False
    assert "未发现异常" in result["report"]


@pytest.mark.llm
def test_graph_detects_gap_video():
    result = _run_graph("data/test1_gap.mp4")
    assert "丢帧" in result["report"]
    assert "3.0" in result["report"]


def test_graph_fills_metadata():
    result = _run_graph("data/test1_30fps.mp4")
    assert result["metadata"]["width"] == 1920
    assert result["metadata"]["height"] == 1080
    assert result["metadata"]["fps"] > 0


@pytest.mark.llm
def test_graph_reasoning_on_gap_video():
    """有丢帧的视频，应经过 reasoning 节点。"""
    result = _run_graph("data/test1_gap.mp4")
    assert result["reasoning"] is not None
    assert "丢帧" in result["reasoning"]


def test_graph_skips_reasoning_on_normal_video():
    """正常视频，reasoning 应保持 None。"""
    result = _run_graph("data/test1_30fps.mp4")
    assert result["reasoning"] is None


def test_collect_refine_windows_preserves_both_sources_and_merges():
    """丢帧数量较多时也不能挤占冻结段精验，且重叠窗口应合并保留来源。"""
    drops = {
        "count": 5,
        "frames": [
            {"time": 1.0},
            {"time": 1.2},  # 与 1.0 的窗口重叠，应合并
            {"time": 5.0},
            {"time": 10.0},
            {"time": 12.0},
        ],
    }
    ssim_screening = {
        "suspect_freeze": True,
        "segments": [
            {"start": 1.3, "end": 2.5, "duration": 1.2},     # 与 1.0/1.2 窗口重叠
            {"start": 20.0, "end": 30.0, "duration": 10.0},  # 超长冻结应截断到 4s 上限
        ],
    }

    windows = _collect_refine_windows(drops, ssim_screening)
    assert len(windows) == 3
    assert windows[0][0] == 0.5 and windows[0][1] == 2.5
    assert set(windows[0][2]) == {"frame_drop", "suspect_freeze"}
    assert windows[1] == (4.5, 5.5, ["frame_drop"])
    assert windows[2] == (20.0, 24.0, ["suspect_freeze"])


def test_report_node_lists_all_drops_and_freezes():
    """报告应展示所有异常项，而不是只列第一条。"""
    state = {
        "video_path": "dummy.mp4",
        "metadata": {"width": 1920, "height": 1080, "fps": 30.0, "duration": 100.0, "codec": "hevc"},
        "frame_drops": {
            "count": 2,
            "frames": [
                {"time": 3.0, "interval": 0.5, "expected": 0.033},
                {"time": 15.2, "interval": 0.4, "expected": 0.033},
            ],
        },
        "stutter": {
            "total_segments": 2,
            "segments": [
                {"start": 3.0, "end": 3.0, "drop_count": 1, "duration": 0.0},
                {"start": 15.2, "end": 15.2, "drop_count": 1, "duration": 0.0},
            ],
        },
        "freeze": {"count": 0, "freezes": []},
        "ssim_screening": {
            "suspect_freeze": True,
            "segments": [
                {"start": 18.1, "end": 23.6, "duration": 5.5},
                {"start": 74.1, "end": 82.4, "duration": 8.3},
            ],
        },
        "ssim_refine": {
            "windows": [
                {"window": [2.5, 3.5], "sources": ["frame_drop"], "mean": 0.72, "drops": [{"time": 3.0}]},
                {"window": [18.1, 22.1], "sources": ["suspect_freeze"], "mean": 0.999, "drops": []},
            ]
        },
        "optical_flow": {
            "windows": [
                {"window": [2.5, 3.5], "sources": ["frame_drop"], "mean": 3.2, "jumps": [{"time": 3.0}]},
                {"window": [18.1, 22.1], "sources": ["suspect_freeze"], "mean": 0.01, "jumps": []},
            ]
        },
        "reasoning": "同时存在丢帧和静止冻结。",
    }
    report = report_node(state)["report"]
    assert "3.0s" in report and "15.2s" in report
    assert "18.1s-23.6s" in report and "74.1s-82.4s" in report
    assert "局部精验明细" in report
    assert "光流均值=0.01" in report


def test_graph_does_not_short_circuit_freeze_when_drops_present():
    """同时存在 PTS 丢帧和 SSIM 冻结时，不能因丢帧而跳过冻结检测与精验。"""
    captured_prompts = []

    def fake_create(**kwargs):
        captured_prompts.append(kwargs["messages"][0]["content"])
        msg = MagicMock()
        msg.content = "存在丢帧且在后半段发生画面冻结。"
        choice = MagicMock()
        choice.message = msg
        resp = MagicMock()
        resp.choices = [choice]
        return resp

    fake_client = MagicMock()
    fake_client.chat.completions.create.side_effect = fake_create

    def fake_ssim_diff(video_path, start, end, sample_step=1, resize_width=None):
        if sample_step == 5:
            return {
                "samples": [
                    {"time": 0.2, "ssim": 0.5, "mae": 20.0},
                    {"time": 4.0, "ssim": 0.99, "mae": 0.2},
                    {"time": 4.5, "ssim": 0.99, "mae": 0.1},
                    {"time": 5.0, "ssim": 0.99, "mae": 0.1},
                ],
                "drops": [],
                "mean": 0.87,
                "mean_mae": 5.1,
                "near_dup_ratio": 0.75,
            }
        return {
            "samples": [{"time": start, "ssim": 0.995, "mae": 0.1}],
            "drops": [],
            "mean": 0.995,
            "mean_mae": 0.1,
            "near_dup_ratio": 0.9,
        }

    with (
        patch("agent.nodes.probe_node.probe_metadata", return_value={
            "width": 1920, "height": 1080, "fps": 30.0, "duration": 6.0, "codec": "h264", "bit_rate": 5000000,
        }),
        patch("agent.nodes.screening_node._get_pts_list", return_value=[]),
        patch("agent.nodes.screening_node.detect_frame_drop", return_value={
            "count": 1, "frames": [{"time": 1.0, "interval": 0.5, "expected": 0.033}],
        }),
        patch("agent.nodes.screening_node.detect_stutter", return_value={
            "segments": [{"start": 1.0, "end": 1.0, "drop_count": 1, "duration": 0.0}], "total_segments": 1,
        }),
        patch("agent.nodes.screening_node.detect_freeze", return_value={"freezes": [], "count": 0}),
        patch("agent.nodes.screening_node.detect_progressive_stutter", return_value={"count": 0, "segments": []}),
        patch("agent.nodes.ssim_screening_node.ssim_diff", side_effect=fake_ssim_diff),
        patch(
            "agent.nodes.refine_node._analyze_refine_window",
            side_effect=lambda vp, start, end, **kw: (
                fake_ssim_diff(vp, start, end, sample_step=1),
                {"samples": [], "jumps": [], "mean": 0.1, "std": 0.05},
            ),
        ),
        patch("agent.nodes.reasoning_node.OpenAI", return_value=fake_client),
    ):
        result = _run_graph("dummy_mixed.mp4")

    assert result["ssim_screening"] is not None
    assert result["ssim_screening"]["suspect_freeze"] is True
    assert len(result["ssim_refine"]["windows"]) == 2
    assert len(result["optical_flow"]["windows"]) == 2
    assert "丢帧" in result["report"]
    assert "疑似冻结" in result["report"]
    assert "4.0s-5.0s" in result["report"]
    assert len(captured_prompts) == 1
    assert "局部精验（SSIM、像素MAE 与光流）" in captured_prompts[0]
    assert "4.0" in captured_prompts[0] and "光流均值" in captured_prompts[0]


def test_graph_end_to_end_real_video_drop_and_freeze(tmp_path):
    """用 ffmpeg 合成真实视频（前段 PTS 丢帧 + 后段内容重复冻结），端到端验证不短路。"""
    seg1 = tmp_path / "seg1_drop.mp4"
    seg2 = tmp_path / "seg2_freeze.mp4"
    concat_list = tmp_path / "concat.txt"
    mixed_video = tmp_path / "mixed.mp4"

    # 前段：2秒 30fps 动态画面，删掉 0.8s~1.2s 的帧制造真实 PTS 间隔跳变
    cmd1 = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=30:duration=2",
        "-vf", "select='not(between(t,0.8,1.2))'", "-fps_mode", "vfr",
        "-video_track_timescale", "90000",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", str(seg1),
    ]
    # 后段：2秒 30fps 内容完全静止的重复帧（PTS 正常但像素冻结）
    cmd2 = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=30:duration=1",
        "-vf", "select='eq(n,0)',loop=loop=60:size=1:start=0,setpts=N/(30*TB)",
        "-r", "30", "-t", "2", "-video_track_timescale", "90000",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", str(seg2),
    ]
    for cmd in (cmd1, cmd2):
        res = subprocess.run(cmd, capture_output=True, text=True, creationflags=CREATE_NO_WINDOW)
        assert res.returncode == 0, res.stderr

    concat_list.write_text(
        f"file '{seg1.as_posix()}'\nfile '{seg2.as_posix()}'\n",
        encoding="utf-8",
    )
    cmd_concat = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "concat", "-safe", "0", "-i", str(concat_list),
        "-c", "copy", str(mixed_video),
    ]
    res_concat = subprocess.run(cmd_concat, capture_output=True, text=True, creationflags=CREATE_NO_WINDOW)
    assert res_concat.returncode == 0, res_concat.stderr

    msg = MagicMock()
    msg.content = "同时检出早期丢帧与后段画面重复冻结。"
    choice = MagicMock()
    choice.message = msg
    resp = MagicMock()
    resp.choices = [choice]
    fake_client = MagicMock()
    fake_client.chat.completions.create.return_value = resp

    with patch("agent.nodes.reasoning_node.OpenAI", return_value=fake_client):
        result = _run_graph(str(mixed_video))

    assert result["frame_drops"]["count"] >= 1
    assert result["ssim_screening"] is not None
    assert result["ssim_screening"]["suspect_freeze"] is True
    assert len(result["ssim_refine"]["windows"]) >= 2
    assert "丢帧" in result["report"]
    assert "疑似冻结" in result["report"]


def test_graph_detects_global_low_fps_video():
    """传入正常基线视频时，全片 6fps 录像（test1_dropped.mp4）应被检出全局低帧率并进入报告。"""
    msg = MagicMock()
    msg.content = "整段视频帧率仅约 6fps，远低于 30fps 基线。"
    choice = MagicMock()
    choice.message = msg
    resp = MagicMock()
    resp.choices = [choice]
    fake_client = MagicMock()
    fake_client.chat.completions.create.return_value = resp

    with patch("agent.nodes.reasoning_node.OpenAI", return_value=fake_client):
        result = _run_graph("data/test1_dropped.mp4", baseline_video="data/test1_30fps.mp4")

    assert result["frame_drops"]["low_fps"]["is_low_fps"] is True
    assert result["reasoning"] is not None
    assert "全局低帧率" in result["report"]
    assert "PTS容差: 1.5x" in result["report"]


def test_ssim_screening_no_false_positive_on_slow_normal_video():
    """台架静置/微小变化内窥镜视频（test2_30fps.mp4，SSIM 约 0.93~0.95，MAE>=2.3）不应误报冻结。"""
    meta = probe_metadata("data/test2_30fps.mp4")
    res = ssim_screening_node({"video_path": "data/test2_30fps.mp4", "metadata": meta, "iteration": 0})
    assert res["ssim_screening"]["suspect_freeze"] is False
    assert res["ssim_screening"]["segments"] == []


def test_ssim_screening_detects_real_freezes_in_two_freeze_video():
    """真实两段冻结视频（test5_TwoFreeze_30fps.mp4，18s 与 74s 附近冻结）在双指标下应准确检出两段。"""
    meta = probe_metadata("data/test5_TwoFreeze_30fps.mp4")
    res = ssim_screening_node({"video_path": "data/test5_TwoFreeze_30fps.mp4", "metadata": meta, "iteration": 0})
    assert res["ssim_screening"]["suspect_freeze"] is True
    segs = res["ssim_screening"]["segments"]
    assert len(segs) == 2
    assert 17.5 <= segs[0]["start"] <= 19.0 and segs[0]["duration"] >= 4.0
    assert 73.5 <= segs[1]["start"] <= 75.0 and segs[1]["duration"] >= 6.0


def test_classify_freeze_window_distinguishes_confirmed_vs_static():
    """精验复核应能区分真实重复帧冻结与静置/微动观察画面。"""
    # 典型真实冻结（对齐 test3 / test5 实测值）
    assert _classify_freeze_window(ssim_mean=0.995, mean_mae=0.45, near_dup_ratio=0.72, flow_mean=0.015) == "confirmed_freeze"
    # 缓慢移动/静置观察（光流和 MAE 明显偏高）
    assert _classify_freeze_window(ssim_mean=0.96, mean_mae=2.5, near_dup_ratio=0.0, flow_mean=0.74) == "static_scene"
    assert _classify_freeze_window(ssim_mean=0.985, mean_mae=1.8, near_dup_ratio=0.1, flow_mean=0.25) == "static_scene"


def test_graph_detects_progressive_stutter_when_frame_drop_is_zero():
    """亚阈值渐进卡顿（30fps→24fps，frame_drops=0）应由 CUSUM 触发完整精验、推理与报告。"""
    pts = [0.0]
    for _ in range(60):
        pts.append(pts[-1] + 1.0 / 30.0)
    for _ in range(48):
        pts.append(pts[-1] + 1.0 / 24.0)
    for _ in range(60):
        pts.append(pts[-1] + 1.0 / 30.0)

    msg = MagicMock()
    msg.content = "2s-4s 存在持续帧率滑落（约 24fps），属轻度渐进式卡顿。"
    choice = MagicMock()
    choice.message = msg
    resp = MagicMock()
    resp.choices = [choice]
    fake_client = MagicMock()
    fake_client.chat.completions.create.return_value = resp

    with (
        patch("agent.nodes.probe_node.probe_metadata", return_value={
            "width": 1920, "height": 1080, "fps": 28.0, "duration": 6.0, "codec": "hevc", "bit_rate": 5000000,
        }),
        patch("agent.nodes.screening_node._get_pts_list", return_value=pts),
        patch("agent.nodes.ssim_screening_node.ssim_diff", return_value={
            "samples": [{"time": 0.5, "ssim": 0.7, "mae": 10.0}], "drops": [], "mean": 0.7, "mean_mae": 10.0, "near_dup_ratio": 0.0,
        }),
        patch(
            "agent.nodes.refine_node._analyze_refine_window",
            return_value=(
                {"samples": [{"time": 2.5, "ssim": 0.8, "mae": 8.0}], "drops": [], "mean": 0.8, "mean_mae": 8.0, "near_dup_ratio": 0.0},
                {"samples": [], "jumps": [], "mean": 1.2, "std": 0.3},
            ),
        ),
        patch("agent.nodes.reasoning_node.OpenAI", return_value=fake_client),
    ):
        result = _run_graph("dummy_progressive.mp4")

    assert result["frame_drops"]["count"] == 0
    assert result["progressive_stutter"]["count"] == 1
    assert result["reasoning"] is not None
    assert "轻度/渐进式卡顿(CUSUM)" in result["report"]
    assert len(result["ssim_refine"]["windows"]) == 1
    assert result["ssim_refine"]["windows"][0]["sources"] == ["progressive_stutter"]


def test_reasoning_prompt_offline_focus_and_error_fallback(monkeypatch):
    """离线录像 Prompt 不应含网络丢帧猜测，且 LLM 调用失败时应安全降级不崩溃。"""
    state = {
        "video_path": "dummy.mp4",
        "metadata": {"width": 1920, "height": 1080, "fps": 30.0, "duration": 10.0, "codec": "hevc", "bit_rate": 5000000},
        "frame_drops": {"count": 1, "frames": [{"time": 3.0, "interval": 0.5, "expected": 0.033}], "tolerance": 1.5},
        "stutter": {"total_segments": 1, "segments": [{"start": 3.0, "end": 3.0, "duration": 0.0, "drop_count": 1}]},
        "freeze": {"count": 0, "freezes": []},
        "progressive_stutter": {"count": 0, "segments": []},
        "ssim_screening": {"suspect_freeze": False, "segments": []},
        "ssim_refine": None,
        "optical_flow": None,
        "iteration": 1,
    }
    prompt = _build_prompt(state)
    assert "网络传输丢帧" not in prompt
    assert "测试人员优先复核建议" in prompt

    monkeypatch.setenv("LLM_BASE_URL", "http://127.0.0.1:9999/v1")
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    monkeypatch.setenv("LLM_MODEL", "test-model")
    fake_client = MagicMock()
    fake_client.chat.completions.create.side_effect = RuntimeError("mock timeout")
    with patch("agent.nodes.reasoning_node.OpenAI", return_value=fake_client):
        res = reasoning_node(state)
    assert "已降级保留客观检测报告" in res["reasoning"]


def test_report_node_verdicts_pass_review_fail():
    """验证 report_node 的 PASS / REVIEW / FAIL 三级判定。"""
    base = {
        "video_path": "dummy.mp4",
        "metadata": {"width": 1920, "height": 1080, "fps": 30.0, "duration": 10.0, "codec": "hevc"},
        "frame_drops": {"count": 0, "frames": []},
        "stutter": {"total_segments": 0, "segments": []},
        "freeze": {"count": 0, "freezes": []},
        "progressive_stutter": {"count": 0, "segments": []},
        "ssim_screening": {"suspect_freeze": False, "segments": []},
        "ssim_refine": None,
        "optical_flow": None,
        "reasoning": None,
    }
    assert report_node(base)["summary"]["verdict"] == "PASS"

    review_state = {
        **base,
        "ssim_screening": {"suspect_freeze": True, "segments": [{"start": 2.0, "end": 3.5, "duration": 1.5}]},
        "ssim_refine": {"windows": [{"window": [2.0, 3.5], "sources": ["suspect_freeze"], "mean": 0.975, "mean_mae": 1.2, "drops": [], "freeze_verdict": "static_scene"}]},
        "optical_flow": {"windows": [{"window": [2.0, 3.5], "sources": ["suspect_freeze"], "mean": 0.3, "jumps": []}]},
    }
    assert report_node(review_state)["summary"]["verdict"] == "REVIEW"

    fail_state = {
        **review_state,
        "ssim_refine": {"windows": [{"window": [2.0, 3.5], "sources": ["suspect_freeze"], "mean": 0.998, "mean_mae": 0.1, "drops": [], "freeze_verdict": "confirmed_freeze"}]},
    }
    assert report_node(fail_state)["summary"]["verdict"] == "FAIL"


def test_graph_skip_llm_mode_on_gap_video():
    """--no-llm（skip_llm=True）应跳过 OpenAI 调用，直接输出 FAIL 客观报告。"""
    with patch("agent.nodes.reasoning_node.OpenAI", side_effect=AssertionError("不应调用 LLM")):
        result = _run_graph("data/test1_gap.mp4", skip_llm=True)
    assert result["reasoning"] is None
    assert result["summary"]["verdict"] == "FAIL"
    assert "判定结论: FAIL" in result["report"]
    assert "3.0" in result["report"]


def test_report_node_verdict_inconclusive_and_fail_precedence():
    """PTS 或视觉解码失败时绝不能落为 PASS，应判 INCONCLUSIVE；若有明确缺陷则 FAIL 优先。"""
    base = {
        "video_path": "dummy.mp4",
        "metadata": {"width": 1920, "height": 1080, "fps": 30.0, "duration": 10.0, "codec": "hevc"},
        "frame_drops": {"count": 0, "frames": []},
        "stutter": {"total_segments": 0, "segments": []},
        "freeze": {"count": 0, "freezes": []},
        "progressive_stutter": {"count": 0, "segments": []},
        "ssim_screening": {"suspect_freeze": False, "segments": [], "sample_count": 10, "error": None},
        "ssim_refine": None,
        "optical_flow": None,
        "reasoning": None,
    }

    # 1. PTS 提取失败 -> INCONCLUSIVE（绝非 PASS）
    pts_err_res = report_node({**base, "frame_drops": {"count": 0, "frames": [], "error": "PTS 列表不足"}})
    assert pts_err_res["summary"]["verdict"] == "INCONCLUSIVE"
    assert "未发现异常" not in pts_err_res["report"]
    assert "检测异常(结论无效)" in pts_err_res["report"]

    # 2. 视觉初筛解码失败 -> INCONCLUSIVE
    vis_err_res = report_node({
        **base,
        "ssim_screening": {"suspect_freeze": False, "segments": [], "sample_count": 0, "error": "无法读取帧率"},
    })
    assert vis_err_res["summary"]["verdict"] == "INCONCLUSIVE"
    assert len(vis_err_res["summary"]["errors"]) == 1

    # 3. 明确丢帧 + 视觉解码失败 -> FAIL 优先，且保留错误明细
    fail_with_err = report_node({
        **base,
        "frame_drops": {"count": 1, "frames": [{"time": 3.0, "interval": 0.5, "expected": 0.033}]},
        "ssim_screening": {"suspect_freeze": False, "segments": [], "sample_count": 0, "error": "无法读取帧率"},
    })
    assert fail_with_err["summary"]["verdict"] == "FAIL"
    assert "检测异常(结论无效)" in fail_with_err["report"]


def test_ssim_screening_propagates_decode_errors():
    """ssim_screening_node 应透传 ssim_diff 错误，并在长视频 0 样本时标记解码异常。"""
    with patch("agent.nodes.ssim_screening_node.ssim_diff", return_value={"samples": [], "drops": [], "error": "无法读取帧率"}):
        res1 = ssim_screening_node({"video_path": "bad.mp4", "metadata": {"duration": 5.0}, "iteration": 0})
    assert res1["ssim_screening"]["error"] == "无法读取帧率"

    with patch("agent.nodes.ssim_screening_node.ssim_diff", return_value={"samples": [], "drops": []}):
        res2 = ssim_screening_node({"video_path": "empty.mp4", "metadata": {"duration": 5.0}, "iteration": 0})
    assert res2["ssim_screening"]["error"] == "视觉初筛未能解码出有效对比帧"


def test_graph_corrupted_video_returns_inconclusive(tmp_path):
    """损坏或无法探测的视频应返回 INCONCLUSIVE 而非崩溃或误判 PASS。"""
    bad_video = tmp_path / "corrupted.mp4"
    bad_video.write_bytes(b"not a valid mp4 file")

    result = _run_graph(str(bad_video), skip_llm=True)
    assert result["summary"]["verdict"] == "INCONCLUSIVE"
    assert len(result["summary"]["errors"]) >= 1
    assert "判定结论: INCONCLUSIVE" in result["report"]
    assert "未发现异常" not in result["report"]


def test_ssim_screening_scales_sample_step_with_fps():
    """初筛抽样步长应随帧率自适应缩放，保持跨帧率 ~0.167s 一致时间步长。"""
    assert _compute_sample_step(30.0) == 5
    assert _compute_sample_step(60.0) == 10
    assert _compute_sample_step(6.0) == 1
    assert _compute_sample_step(None) == 5


def test_refine_node_propagates_decode_error_and_summary_includes_flow():
    """精验解码报错时必须透传 error 且不能将疑似冻结误降级为 static_scene；正常精验摘要须含光流指标。"""
    base_state = {
        "video_path": "broken_mid.mp4",
        "metadata": {"width": 1920, "height": 1080, "fps": 30.0, "duration": 10.0, "codec": "h264"},
        "frame_drops": {"count": 0, "frames": []},
        "stutter": {"total_segments": 0, "segments": []},
        "freeze": {"count": 0, "freezes": []},
        "progressive_stutter": {"count": 0, "segments": []},
        "ssim_screening": {"suspect_freeze": True, "segments": [{"start": 2.0, "end": 4.0, "duration": 2.0}]},
        "iteration": 2,
    }
    err_pair = (
        {"samples": [], "drops": [], "mean": 0.0, "mean_mae": 0.0, "near_dup_ratio": 0.0, "error": "解码失败"},
        {"samples": [], "jumps": [], "mean": 0.0, "std": 0.0, "error": "解码失败"},
    )
    with patch("agent.nodes.refine_node._analyze_refine_window", return_value=err_pair):
        ref = refine_node(base_state)
    assert ref["ssim_refine"]["error"] == "解码失败"
    assert ref["optical_flow"]["error"] == "解码失败"
    assert ref["ssim_refine"]["windows"][0]["freeze_verdict"] is None

    rep = report_node({**base_state, **ref, "reasoning": None})
    assert rep["summary"]["verdict"] == "FAIL"
    assert any("局部 SSIM 精验失败" in e for e in rep["summary"]["errors"])

    ok_pair = (
        {"samples": [{"time": 2.1, "ssim": 0.996, "mae": 0.2}], "drops": [], "mean": 0.996, "mean_mae": 0.2, "near_dup_ratio": 0.9},
        {"samples": [{"time": 2.1, "magnitude": 0.02}], "jumps": [], "mean": 0.02, "std": 0.005},
    )
    with patch("agent.nodes.refine_node._analyze_refine_window", return_value=ok_pair):
        ref_ok = refine_node(base_state)
    rep_ok = report_node({**base_state, **ref_ok, "reasoning": None})
    win_summary = rep_ok["summary"]["refine_windows"][0]
    assert win_summary["flow_mean"] == 0.02
    assert win_summary["flow_std"] == 0.005
    assert win_summary["flow_jumps"] == []