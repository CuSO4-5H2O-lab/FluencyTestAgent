"""工具集的基础验证。"""

from unittest.mock import patch
import pytest
from tools.probe import probe_metadata
from tools.frame_drop import (
    _get_pts_list,
    _cached_baseline_calibration,
    detect_frame_drop,
    calibrate_tolerance_from_baseline,
    calibrate_tolerance_from_intervals,
)
from tools.stutter import detect_stutter, detect_freeze
from tools.cusum_detect import detect_progressive_stutter
from tools.optical_flow import optical_flow
from tools.ssim import ssim_diff, summarize_ssim_samples
from tools._video_utils import iter_frames_by_pts

GAP_VIDEO = "data/test1_gap.mp4"  # 放一个测试视频到 data/

def test_probe_metadata():
    meta = probe_metadata(GAP_VIDEO)
    assert meta["width"] > 0
    assert meta["height"] > 0
    assert meta["fps"] > 0
    assert meta["duration"] > 0

def test_detect_frame_drop_no_error():
    result = detect_frame_drop(GAP_VIDEO)
    assert "count" in result
    assert isinstance(result["frames"], list)

def test_detect_frame_drop_invalid_range():
    result = detect_frame_drop(GAP_VIDEO, start=100, end=50)
    assert "error" in result

def test_detect_frame_drop_detects_gap():
    """人为制造 2 秒间隔突变的视频，应检出至少 1 条异常。"""
    result = detect_frame_drop("data/test1_gap.mp4")
    assert result["count"] >= 1
    # 异常应出现在 3 秒附近
    times = [f["time"] for f in result["frames"]]
    assert any(2.5 < t < 3.5 for t in times)

def test_detect_stutter_finds_gap():
    """有间隔突变的视频应聚合成至少 1 个卡顿段。"""
    result = detect_stutter(GAP_VIDEO)
    assert result["total_segments"] >= 1
    seg = result["segments"][0]
    assert 2.5 < seg["start"] < 3.5

def test_detect_stutter_normal_video():
    """正常视频不应报卡顿段。"""
    result = detect_stutter("data/test1_30fps.mp4")
    assert result["total_segments"] == 0

def test_detect_freeze_finds_gap():
    result = detect_freeze(GAP_VIDEO)
    assert result["count"] >= 1

def test_calibrate_tolerance_cfr_baseline_uses_floor():
    """CFR 基线视频（test1_30fps.mp4）P99.9/P50≈1.0，应自动兜底到 1.5x 并推断出约 30fps。"""
    cal = calibrate_tolerance_from_baseline("data/test1_30fps.mp4")
    assert cal["used_floor"] is True
    assert cal["tolerance"] == 1.5
    assert cal["ratio"] == pytest.approx(1.0, abs=0.01)
    assert 29.5 <= cal["inferred_fps"] <= 30.5

def test_calibrate_tolerance_vfr_intervals_lifts_threshold():
    """存在明显正常抖动的 VFR 间隔序列，应按 P99.9/P50 * 1.1 自适应抬升容差。"""
    intervals = [0.033] * 998 + [0.056, 0.058]
    cal = calibrate_tolerance_from_intervals(intervals)
    assert cal["used_floor"] is False
    assert cal["tolerance"] > 1.5

def test_detect_frame_drop_catches_global_low_fps_with_baseline():
    """全片 6fps 录像（test1_dropped.mp4）相对 30fps 基线应触发全局低帧率告警。"""
    result = detect_frame_drop("data/test1_dropped.mp4", baseline_video="data/test1_30fps.mp4")
    assert result["count"] == 0
    assert result["low_fps"]["checked"] is True
    assert result["low_fps"]["is_low_fps"] is True
    assert result["low_fps"]["actual_fps"] < 10.0
    assert 29.5 <= result["low_fps"]["expected_fps"] <= 30.5

def test_detect_frame_drop_isolated_gap_not_flagged_as_global_low_fps():
    """偶发单次 2s 丢帧（test1_gap.mp4）应报丢帧，而不应误判为全局低帧率。"""
    result = detect_frame_drop("data/test1_gap.mp4", baseline_video="data/test1_30fps.mp4")
    assert result["count"] >= 1
    assert result["low_fps"]["checked"] is True
    assert result["low_fps"]["is_low_fps"] is False

def test_optical_flow_returns_samples():
    result = optical_flow(GAP_VIDEO, 2.5, 3.5)
    assert len(result["samples"]) > 0
    assert "mean" in result
    assert "std" in result

def test_ssim_diff_returns_samples():
    result = ssim_diff(GAP_VIDEO, 2.5, 3.5)
    assert len(result["samples"]) > 0
    assert "mean" in result

def test_ssim_diff_detects_hardcut():
    """concat 硬切视频，1.0 秒处应检出 SSIM 骤降。"""
    result = ssim_diff("data/test1_hardcut.mp4", 0.8, 1.2)
    assert len(result["drops"]) >= 1
    times = [d["time"] for d in result["drops"]]
    assert any(0.9 < t < 1.1 for t in times)


def test_progressive_stutter_zero_false_alarm_on_cfr_normal_video():
    """CFR 正常视频（test1_30fps.mp4）不应因微秒级舍入误差触发渐进式卡顿误报。"""
    res = detect_progressive_stutter("data/test1_30fps.mp4")
    assert res["count"] == 0
    assert res["segments"] == []


def test_progressive_stutter_ignores_isolated_single_gap():
    """孤立单次断帧（test1_gap.mp4）应由 frame_drop 负责，不重复误报为持续渐进卡顿。"""
    res = detect_progressive_stutter("data/test1_gap.mp4")
    assert res["count"] == 0


def test_progressive_stutter_detects_subthreshold_slowdown():
    """30fps 滑落到 24fps（间隔 1.25x < 1.5x 阈值）持续 2 秒，1.5x 会漏检但鲁棒 CUSUM 应检出。"""
    pts = [0.0]
    for _ in range(60):  # 0s ~ 2s: 30fps
        pts.append(pts[-1] + 1.0 / 30.0)
    for _ in range(48):  # 2s ~ 4s: 24fps (1.25x interval)
        pts.append(pts[-1] + 1.0 / 24.0)
    for _ in range(60):  # 4s ~ 6s: 30fps
        pts.append(pts[-1] + 1.0 / 30.0)

    drops = detect_frame_drop("dummy.mp4", pts_list=pts)
    assert drops["count"] == 0

    prog = detect_progressive_stutter("dummy.mp4", pts_list=pts)
    assert prog["count"] == 1
    seg = prog["segments"][0]
    assert 1.8 <= seg["start"] <= 2.2
    assert 3.8 <= seg["end"] <= 4.2
    assert 22.0 <= seg["effective_fps"] <= 26.0


def test_progressive_stutter_robust_with_large_outlier_present():
    """同视频内即使存在 2s 大断帧，MAD 鲁棒尺度也不应被拉爆从而掩盖后续轻度卡顿。"""
    pts = [0.0]
    for _ in range(30):
        pts.append(pts[-1] + 1.0 / 30.0)
    pts.append(pts[-1] + 2.0)  # 孤立 2s 大断帧
    for _ in range(45):
        pts.append(pts[-1] + 1.0 / 30.0)
    for _ in range(48):  # 24fps 渐进卡顿（2s）
        pts.append(pts[-1] + 1.0 / 24.0)
    for _ in range(45):
        pts.append(pts[-1] + 1.0 / 30.0)

    prog = detect_progressive_stutter("dummy.mp4", pts_list=pts)
    assert prog["count"] == 1
    assert 22.0 <= prog["segments"][0]["effective_fps"] <= 26.0


def test_iter_frames_by_pts_matches_ffprobe_across_gap():
    """跨过 2s 丢帧断层（test1_gap.mp4）时，读取到的时间戳应与 ffprobe pts_time 毫秒级对齐。"""
    ffprobe_pts = [p for p in _get_pts_list(GAP_VIDEO) if 0.899 <= p <= 3.201]
    reader_pts = [t for t, _ in iter_frames_by_pts(GAP_VIDEO, start=0.9, end=3.2)]
    assert len(reader_pts) == len(ffprobe_pts)
    for t_reader, t_probe in zip(reader_pts, ffprobe_pts):
        assert abs(t_reader - t_probe) < 0.005


def test_ssim_and_flow_stay_within_pts_window_after_gap():
    """丢帧后（test1_gap.mp4 [2.5, 3.5]），ssim_diff 与 optical_flow 不应偏移到 3.8s 之后。"""
    ssim_res = ssim_diff(GAP_VIDEO, 2.5, 3.5, resize_width=320)
    flow_res = optical_flow(GAP_VIDEO, 2.5, 3.5)

    assert len(ssim_res["samples"]) > 0
    assert len(flow_res["samples"]) > 0
    for s in ssim_res["samples"]:
        assert 2.5 <= s["time"] <= 3.505
    for s in flow_res["samples"]:
        assert 2.5 <= s["time"] <= 3.505
    # 第一对比较帧应紧邻 3.0s 断层恢复点（3.000s 与 3.033s），而非旧版偏移后的 3.8s+
    assert ssim_res["samples"][0]["time"] < 3.1
    assert flow_res["samples"][0]["time"] < 3.1


def test_summarize_ssim_samples_ignores_high_ssim_freeze_jitter():
    """冻结段内 0.96~0.99 的微小波动不应被报为视觉断裂点，真正跌破 0.95 的硬切才计入 drops。"""
    freeze_samples = [
        {"time": 1.0 + i * 0.033, "ssim": 0.999, "mae": 0.05} for i in range(10)
    ] + [{"time": 1.4, "ssim": 0.982, "mae": 0.9}]
    assert summarize_ssim_samples(freeze_samples)["drops"] == []

    with_hard_drop = freeze_samples + [{"time": 1.5, "ssim": 0.88, "mae": 6.5}]
    drops = summarize_ssim_samples(with_hard_drop)["drops"]
    assert len(drops) == 1 and drops[0]["time"] == 1.5


def test_baseline_calibration_cache_reuses_result():
    """同一基线视频重复标定时应命中缓存，避免批量扫描重复调用 ffprobe。"""
    _cached_baseline_calibration.cache_clear()
    real_pts = _get_pts_list("data/test1_30fps.mp4")
    with patch("tools.frame_drop._get_pts_list", return_value=real_pts) as mock_pts:
        c1 = calibrate_tolerance_from_baseline("data/test1_30fps.mp4")
        c2 = calibrate_tolerance_from_baseline("data/test1_30fps.mp4")
    assert mock_pts.call_count == 1
    assert c1 == c2
