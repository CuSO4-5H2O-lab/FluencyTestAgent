"""detect_stutter / detect_freeze：粗筛卡顿与冻结。"""
from tools.frame_drop import detect_frame_drop


def detect_stutter(
    video_path: str,
    window: float = 1.0,
    drops: dict | None = None,
) -> dict:
    """粗筛卡顿：基于丢帧密度，把连续的丢帧聚合成时间段。

    Args:
        video_path: 视频路径。
        window: 相邻丢帧间隔小于该值（秒）就归入同一段。
        drops: 可选，复用已计算好的 detect_frame_drop 结果，避免重复调用 ffprobe。

    Returns:
        {
            "segments": [
                {"start": float, "end": float, "drop_count": int, "duration": float},
                ...
            ],
            "total_segments": int,
        }
    """
    if drops is None:
        drops = detect_frame_drop(video_path)

    if drops["count"] == 0:
        return {"segments": [], "total_segments": 0}

    frames = drops["frames"]
    segments = []
    seg_start = frames[0]["time"]
    seg_end = frames[0]["time"]
    count = 1

    for f in frames[1:]:
        if f["time"] - seg_end <= window:
            seg_end = f["time"]
            count += 1
        else:
            segments.append({
                "start": round(seg_start, 3),
                "end": round(seg_end, 3),
                "drop_count": count,
                "duration": round(seg_end - seg_start, 3),
            })
            seg_start = seg_end = f["time"]
            count = 1

    segments.append({
        "start": round(seg_start, 3),
        "end": round(seg_end, 3),
        "drop_count": count,
        "duration": round(seg_end - seg_start, 3),
    })

    return {"segments": segments, "total_segments": len(segments)}


def detect_freeze(
    video_path: str,
    threshold: float = 2.0,
    drops: dict | None = None,
) -> dict:
    """检测 PTS 长间隔：相邻帧间隔过大（超过 threshold 秒）视为长时断帧。

    注意：这是基于 PTS 的粗筛。真正的画面内容冻结需要逐帧像素比对，
    在 ssim_screening / optical_flow / ssim_diff 里做验证。
    """
    if drops is None:
        drops = detect_frame_drop(video_path)
    freezes = [f for f in drops["frames"] if f["interval"] >= threshold]
    return {"freezes": freezes, "count": len(freezes)}