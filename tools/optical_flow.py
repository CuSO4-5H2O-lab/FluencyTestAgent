"""optical_flow：光流分析，用于根因验证。
使用 Gunnar Farneback 稠密光流算法计算运动幅度均值，并用 2 倍标准差规则检测突变点。
"""
import cv2
import numpy as np
from tools._video_utils import iter_frames_by_pts


def compute_flow_magnitude(
    prev_gray: np.ndarray,
    gray: np.ndarray,
    scale: float = 1.0,
) -> float:
    """计算相邻灰度帧的 Farneback 稠密光流平均幅度，并按缩放倍率还原到原分辨率像素尺度。"""
    flow = cv2.calcOpticalFlowFarneback(
        prev_gray, gray, None,
        0.5, 3, 15, 3, 5, 1.2, 0,
    )
    return float(np.mean(np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2))) * scale


def summarize_flow_samples(samples: list[dict]) -> dict:
    """汇总光流样本，输出均值、标准差与 2σ 突变跳变点。"""
    jumps = []
    mean_val = std_val = 0.0
    if samples:
        mags = np.array([s["magnitude"] for s in samples])
        mean_val = float(mags.mean())
        std_val = float(mags.std())
        if std_val > 0:
            for s in samples:
                if abs(s["magnitude"] - mean_val) > 2 * std_val:
                    jumps.append(s)

    return {
        "samples": samples,
        "jumps": jumps,
        "mean": round(mean_val, 4),
        "std": round(std_val, 4),
    }


def optical_flow(
    video_path: str,
    start: float,
    end: float,
    resize_width: int | None = None,
) -> dict:
    """在指定真实 PTS 时间段内计算光流幅度，找突变点。

    Returns:
        {"samples": [{"time": float, "magnitude": float}, ...],
         "jumps": [{"time": float, "magnitude": float}, ...],
         "mean": float, "std": float}
    """
    prev_gray = None
    samples = []

    try:
        for pts_sec, frame in iter_frames_by_pts(video_path, start=start, end=end, sample_step=1):
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            scale = 1.0
            if resize_width and gray.shape[1] > resize_width:
                scale = gray.shape[1] / resize_width
                target_h = max(1, int(gray.shape[0] * resize_width / gray.shape[1]))
                gray = cv2.resize(gray, (resize_width, target_h), interpolation=cv2.INTER_AREA)

            if prev_gray is not None:
                magnitude = compute_flow_magnitude(prev_gray, gray, scale=scale)
                samples.append({
                    "time": round(pts_sec, 3),
                    "magnitude": round(magnitude, 4),
                })
            prev_gray = gray
    except ValueError as exc:
        return {"samples": [], "jumps": [], "error": str(exc)}

    return summarize_flow_samples(samples)