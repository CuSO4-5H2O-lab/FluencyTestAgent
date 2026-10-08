"""detect_frame_drop：基于 PTS 序列检测丢帧。"""
from tools._subprocess_utils import run_ffprobe
from tools.probe import probe_metadata

def _get_pts_list(video_path: str) -> list[float]:
    """读取所有视频帧的 PTS 时间戳（秒）。"""
    import subprocess
    import json
    from tools._subprocess_utils import CREATE_NO_WINDOW

    cmd = [
        "ffprobe", "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "frame=pts_time",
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
    for frame in data.get("frames", []):
        val = frame.get("pts_time")
        if val and val != "N/A":
            try:
                pts.append(float(val))
            except ValueError:
                continue

    return pts

def detect_frame_drop(
    video_path: str,
    start: float | None = None,
    end: float | None = None,
    tolerance: float = 1.5,
) -> dict:
    """检测指定时间范围内的丢帧事件。

    Args:
        video_path: 视频路径。
        start: 起始时间（秒），None 表示从头。
        end: 结束时间（秒），None 表示到结尾。
        tolerance: 间隔超过理论间隔的多少倍算异常。

    Returns:
        {
            "count": int,
            "frames": [{"time": float, "interval": float}, ...],
            "checked_range": [start, end]
        }
    """
    meta = probe_metadata(video_path)
    duration = meta["duration"]
    fps = meta["fps"]

    if fps <= 0:
        return {"count": 0, "frames": [], "error": "无法解析帧率"}

    # 参数校验
    start = 0.0 if start is None else max(0.0, start)
    end = duration if end is None else min(duration, end)
    if start >= end:
        return {"count": 0, "frames": [], "error": f"时间范围无效: {start}-{end}"}

    theoretical_interval = 1.0 / fps
    threshold = theoretical_interval * tolerance

    pts_list = _get_pts_list(video_path)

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
                "expected": round(theoretical_interval, 3),
            })

    return {
        "count": len(anomalies),
        "frames": anomalies,
        "checked_range": [start, end],
    }