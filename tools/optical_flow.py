"""optical_flow：光流分析，用于根因验证。"""
import cv2
import numpy as np

def optical_flow(video_path: str, start: float, end: float) -> dict:
    """在指定时间段内计算光流幅度，找突变点。

    Returns:
        {"samples": [{"time": float, "magnitude": float}, ...],
         "jumps": [{"time": float, "magnitude": float}, ...]}
    """
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        cap.release()
        return {"samples": [], "jumps": [], "error": "无法读取帧率"}

    start_frame = int(start * fps)
    end_frame = int(end * fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    prev_gray = None
    samples = []
    frame_idx = start_frame

    while frame_idx <= end_frame:
        ret, frame = cap.read()
        if not ret:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if prev_gray is not None:
            flow = cv2.calcOpticalFlowFarneback(
                prev_gray, gray, None,
                0.5, 3, 15, 3, 5, 1.2, 0,
            )
            magnitude = float(np.mean(np.sqrt(flow[..., 0]**2 + flow[..., 1]**2)))
            samples.append({
                "time": round(frame_idx / fps, 3),
                "magnitude": round(magnitude, 4),
            })
        prev_gray = gray
        frame_idx += 1

    cap.release()

    # 找突变点：幅度变化超过均值 2 倍标准差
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