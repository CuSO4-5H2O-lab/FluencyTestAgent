"""基于真实容器 PTS 的视频按时间窗口读取工具，消除 OpenCV 帧索引与 PTS 的时空错位。"""
from typing import Iterator
import cv2
import numpy as np


def _read_pts_seconds(cap: cv2.VideoCapture, fallback_idx: int, fps: float) -> float:
    """读取当前已 grab 帧的真实 PTS（秒），仅在容器缺失时间戳时回退到帧索引估算。"""
    pos_msec = cap.get(cv2.CAP_PROP_POS_MSEC)
    if pos_msec > 0.0 or fallback_idx == 0:
        return pos_msec / 1000.0
    return fallback_idx / fps if fps > 0 else 0.0


def _seek_before_pts(cap: cv2.VideoCapture, start: float, fps: float) -> tuple[bool, float, int]:
    """定位到不晚于 start 的位置，防止 OpenCV 在 VFR/丢帧视频上按帧率估算 seek 过头。

    Returns:
        (has_grabbed_frame, current_pts, fallback_idx)
    """
    if start <= 0.0:
        if not cap.grab():
            return False, 0.0, 0
        return True, _read_pts_seconds(cap, 0, fps), 0

    # 先带回退余量尝试快速 seek；若在 VFR/丢帧视频上落点超过 start，则指数回退直至不超前或回到 0
    for preroll in (0.5, 2.0, 5.0, 15.0, None):
        if preroll is None or start - preroll <= 0.0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            if not cap.grab():
                return False, 0.0, 0
            return True, _read_pts_seconds(cap, 0, fps), 0

        target_ms = (start - preroll) * 1000.0
        cap.set(cv2.CAP_PROP_POS_MSEC, target_ms)
        if not cap.grab():
            continue
        fallback_idx = max(0, int(round((start - preroll) * fps)))
        landed_t = _read_pts_seconds(cap, fallback_idx, fps)
        if landed_t <= start:
            return True, landed_t, fallback_idx

    return False, 0.0, 0


def _open_capture(video_path: str) -> cv2.VideoCapture:
    """优先启用硬件解码加速打开视频，不可用时自动回退默认软解。"""
    cap = cv2.VideoCapture(
        video_path,
        cv2.CAP_FFMPEG,
        [cv2.CAP_PROP_HW_ACCELERATION, cv2.VIDEO_ACCELERATION_ANY],
    )
    if cap.isOpened():
        return cap
    cap.release()
    return cv2.VideoCapture(video_path)


def iter_frames_by_pts(
    video_path: str,
    start: float,
    end: float,
    sample_step: int = 1,
) -> Iterator[tuple[float, np.ndarray]]:
    """按真实 PTS 时间窗口 [start, end] 产出 (pts_seconds, frame)。

    - 跳过窗口之前与非采样步长的帧时仅调用 cap.grab()，避免无意义解码；
    - 输出时间戳严格取自容器 PTS（CAP_PROP_POS_MSEC），与 ffprobe pts_time 对齐。
    """
    if sample_step < 1:
        sample_step = 1

    cap = _open_capture(video_path)
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or fps <= 0:
            raise ValueError("无法读取帧率")

        has_frame, current_t, fallback_idx = _seek_before_pts(cap, start, fps)
        if not has_frame:
            return

        # 快进到第一个 PTS >= start 的帧
        while current_t < start - 1e-3:
            if not cap.grab():
                return
            fallback_idx += 1
            current_t = _read_pts_seconds(cap, fallback_idx, fps)

        in_window_idx = 0
        while current_t <= end + 1e-3:
            if in_window_idx % sample_step == 0:
                ret, frame = cap.retrieve()
                if not ret:
                    break
                yield current_t, frame

            in_window_idx += 1
            if not cap.grab():
                break
            fallback_idx += 1
            current_t = _read_pts_seconds(cap, fallback_idx, fps)
    finally:
        cap.release()
