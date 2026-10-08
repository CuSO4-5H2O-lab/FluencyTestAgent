"""工具集的基础验证。"""

import pytest
from tools.probe import probe_metadata
from tools.frame_drop import detect_frame_drop
from tools.stutter import detect_stutter
from tools.stutter import detect_stutter, detect_freeze
from tools.optical_flow import optical_flow
from tools.ssim import ssim_diff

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
    result = detect_stutter("data/test1_gap.mp4")
    assert result["total_segments"] >= 1
    seg = result["segments"][0]
    assert 2.5 < seg["start"] < 3.5

def test_detect_stutter_normal_video():
    """正常视频不应报卡顿段。"""
    result = detect_stutter("data/test1.mp4")
    assert result["total_segments"] == 0

def test_detect_stutter_finds_gap():
    result = detect_stutter(GAP_VIDEO)
    assert result["total_segments"] >= 1
    assert 2.5 < result["segments"][0]["start"] < 3.5


def test_detect_stutter_normal_video():
    result = detect_stutter("data/test1.mp4")
    assert result["total_segments"] == 0


def test_detect_freeze_finds_gap():
    result = detect_freeze(GAP_VIDEO)
    assert result["count"] >= 1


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
