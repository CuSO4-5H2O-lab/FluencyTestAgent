"""detect_frame_drop：基于 PTS 序列检测丢帧、基线自适应门槛标定与全局低帧率校验。"""
from functools import lru_cache
import json
import os
import subprocess
import numpy as np
from tools._subprocess_utils import CREATE_NO_WINDOW

DEFAULT_MIN_TOLERANCE = 1.5
DEFAULT_BASELINE_QUANTILE = 99.9
DEFAULT_SAFETY_MARGIN = 1.1
DEFAULT_LOW_FPS_RATIO = 0.85


def _probe_pts_entries(video_path: str, entry: str, key: str) -> list[float]:
    cmd = [
        "ffprobe", "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", entry,
        "-of", "json",
        video_path,
    ]
    result = subprocess.run(
        cmd, capture_output=True, text=True,
        creationflags=CREATE_NO_WINDOW,
    )
    if result.returncode != 0:
        return []
    try:
        data = json.loads(result.stdout)
    except json.JSONDecodeError:
        return []

    pts = []
    for item in data.get(key, []):
        val = item.get("pts_time")
        if val and val != "N/A":
            try:
                pts.append(float(val))
            except ValueError:
                continue
    return pts


def _get_pts_list(video_path: str) -> list[float]:
    """读取所有视频帧的显示序 PTS（秒）：优先走免解码 packet 层并排序处理 B 帧，缺失时回退 frame 层。"""
    pts = _probe_pts_entries(video_path, "packet=pts_time", "packets")
    if pts:
        pts.sort()
        return pts
    return _probe_pts_entries(video_path, "frame=pts_time", "frames")


def calibrate_tolerance_from_intervals(
    intervals: list[float] | np.ndarray,
    quantile: float = DEFAULT_BASELINE_QUANTILE,
    safety_margin: float = DEFAULT_SAFETY_MARGIN,
    min_tolerance: float = DEFAULT_MIN_TOLERANCE,
) -> dict:
    """根据正常基线间隔序列标定自适应容差倍率。

    公式：tolerance = max(min_tolerance, (P_q / P_50) * safety_margin)
    - 基线为 CFR 恒定帧率视频时，P_q / P_50 ≈ 1.0，自动兜底到 min_tolerance（1.5），
      防止纯分位数退化为 1.0x 引起大量误报；
    - 基线为存在正常时钟抖动的 VFR 视频时，按高分位相对倍率自动抬升门槛。
    """
    pos = np.array([x for x in intervals if x > 0], dtype=float)
    if len(pos) < 2:
        return {
            "tolerance": min_tolerance,
            "p50": None,
            "p_quantile": None,
            "quantile": quantile,
            "ratio": None,
            "safety_margin": safety_margin,
            "min_tolerance": min_tolerance,
            "used_floor": True,
            "sample_count": int(len(pos)),
            "inferred_fps": None,
            "warning": "基线有效帧间隔不足，回退至默认容差",
        }

    p50, pq = np.percentile(pos, [50.0, quantile])
    if p50 <= 0:
        return {
            "tolerance": min_tolerance,
            "p50": None,
            "p_quantile": None,
            "quantile": quantile,
            "ratio": None,
            "safety_margin": safety_margin,
            "min_tolerance": min_tolerance,
            "used_floor": True,
            "sample_count": int(len(pos)),
            "inferred_fps": None,
            "warning": "基线中位帧间隔无效，回退至默认容差",
        }

    ratio = float(pq / p50)
    calibrated = ratio * safety_margin
    used_floor = calibrated < min_tolerance
    tolerance = round(max(min_tolerance, calibrated), 4)

    return {
        "tolerance": tolerance,
        "p50": round(float(p50), 6),
        "p_quantile": round(float(pq), 6),
        "quantile": quantile,
        "ratio": round(ratio, 4),
        "safety_margin": safety_margin,
        "min_tolerance": min_tolerance,
        "used_floor": used_floor,
        "sample_count": int(len(pos)),
        "inferred_fps": round(float(1.0 / p50), 2),
    }


@lru_cache(maxsize=32)
def _cached_baseline_calibration(
    abs_path: str,
    mtime_ns: int,
    size: int,
    quantile: float,
    safety_margin: float,
    min_tolerance: float,
) -> dict:
    pts_list = _get_pts_list(abs_path)
    intervals = [pts_list[i] - pts_list[i - 1] for i in range(1, len(pts_list))]
    return calibrate_tolerance_from_intervals(
        intervals,
        quantile=quantile,
        safety_margin=safety_margin,
        min_tolerance=min_tolerance,
    )


def calibrate_tolerance_from_baseline(
    baseline_video_path: str,
    quantile: float = DEFAULT_BASELINE_QUANTILE,
    safety_margin: float = DEFAULT_SAFETY_MARGIN,
    min_tolerance: float = DEFAULT_MIN_TOLERANCE,
) -> dict:
    """从正常基线视频文件提取 PTS 间隔并标定自适应容差倍率与基线帧率（按文件指纹缓存）。"""
    abs_path = os.path.abspath(baseline_video_path)
    try:
        st = os.stat(abs_path)
        result = dict(
            _cached_baseline_calibration(
                abs_path, st.st_mtime_ns, st.st_size, quantile, safety_margin, min_tolerance
            )
        )
    except OSError:
        pts_list = _get_pts_list(baseline_video_path)
        intervals = [pts_list[i] - pts_list[i - 1] for i in range(1, len(pts_list))]
        result = calibrate_tolerance_from_intervals(
            intervals,
            quantile=quantile,
            safety_margin=safety_margin,
            min_tolerance=min_tolerance,
        )
    result["baseline_video"] = baseline_video_path
    return result


def check_global_low_fps(
    pts_list: list[float],
    median_interval: float,
    expected_fps: float | None,
    low_fps_ratio: float = DEFAULT_LOW_FPS_RATIO,
) -> dict:
    """校验整段录像是否存在全局低帧率（防止全片降帧率导致自序列中位数失灵）。"""
    actual_fps = round(1.0 / median_interval, 2) if median_interval > 0 else 0.0
    total_span = pts_list[-1] - pts_list[0] if len(pts_list) >= 2 else 0.0
    avg_fps = round((len(pts_list) - 1) / total_span, 2) if total_span > 0 else 0.0

    if not expected_fps or expected_fps <= 0:
        return {
            "checked": False,
            "is_low_fps": False,
            "actual_fps": actual_fps,
            "avg_fps": avg_fps,
            "expected_fps": None,
            "min_allowed_fps": None,
            "ratio": None,
        }

    min_allowed = round(expected_fps * low_fps_ratio, 2)
    fps_ratio = round(actual_fps / expected_fps, 4)
    is_low = actual_fps < min_allowed

    return {
        "checked": True,
        "is_low_fps": is_low,
        "actual_fps": actual_fps,
        "avg_fps": avg_fps,
        "expected_fps": round(float(expected_fps), 2),
        "min_allowed_fps": min_allowed,
        "ratio": fps_ratio,
    }


def detect_frame_drop(
    video_path: str,
    start: float | None = None,
    end: float | None = None,
    tolerance: float | None = None,
    baseline_video: str | None = None,
    expected_fps: float | None = None,
    low_fps_ratio: float = DEFAULT_LOW_FPS_RATIO,
    pts_list: list[float] | None = None,
) -> dict:
    """检测指定时间范围内的丢帧事件，并支持基线自适应容差与全局低帧率校验。

    理论间隔取 PTS 序列正间隔的中位数，不依赖 avg_frame_rate，避免帧率被重算或局部丢帧拉低均值导致误判；
    当提供 baseline_video 时，自动按 max(1.5, 1.1 * P99.9/P50) 标定容差并推断期望帧率；
    当提供 expected_fps 或 baseline_video 时，额外校验整段录像是否出现全局低帧率。
    """
    if pts_list is None:
        pts_list = _get_pts_list(video_path)

    if len(pts_list) < 2:
        return {"count": 0, "frames": [], "error": "PTS 列表不足"}

    pos_intervals = [
        pts_list[i] - pts_list[i - 1]
        for i in range(1, len(pts_list))
        if pts_list[i] > pts_list[i - 1]
    ]
    if not pos_intervals:
        return {"count": 0, "frames": [], "error": "有效正 PTS 间隔不足"}

    sorted_intervals = sorted(pos_intervals)
    median_interval = sorted_intervals[len(sorted_intervals) // 2]

    calibration = None
    if baseline_video:
        calibration = calibrate_tolerance_from_baseline(baseline_video)

    if tolerance is not None:
        effective_tolerance = float(tolerance)
    elif calibration is not None:
        effective_tolerance = calibration["tolerance"]
    else:
        effective_tolerance = DEFAULT_MIN_TOLERANCE

    target_fps = expected_fps
    if target_fps is None and calibration is not None:
        target_fps = calibration.get("inferred_fps")

    low_fps = check_global_low_fps(
        pts_list=pts_list,
        median_interval=median_interval,
        expected_fps=target_fps,
        low_fps_ratio=low_fps_ratio,
    )

    threshold = median_interval * effective_tolerance

    if start is None:
        start = 0.0
    if end is None:
        end = pts_list[-1]
    if start >= end:
        return {"count": 0, "frames": [], "error": f"时间范围无效: {start}-{end}"}

    anomalies = []
    for i in range(1, len(pts_list)):
        t_prev, t_curr = pts_list[i - 1], pts_list[i]
        if t_curr < start or t_curr > end:
            continue
        interval = t_curr - t_prev
        if interval > threshold:
            anomalies.append({
                "time": round(t_curr, 3),
                "interval": round(interval, 3),
                "expected": round(median_interval, 3),
            })

    return {
        "count": len(anomalies),
        "frames": anomalies,
        "checked_range": [start, end],
        "tolerance": effective_tolerance,
        "tolerance_calibration": calibration,
        "low_fps": low_fps,
    }
