"""probe_metadata：获取视频基础元数据。"""
from tools._subprocess_utils import run_ffprobe

def _parse_fps(rate_str: str) -> float:
    """把 ffprobe 的 '30/1' 格式转成浮点帧率。"""
    if "/" in rate_str:
        num, den = rate_str.split("/")
        return float(num) / float(den) if float(den) != 0 else 0.0
    return float(rate_str)

def probe_metadata(video_path: str) -> dict:
    """获取视频元数据：分辨率、帧率、码率、时长、编码格式。

    Args:
        video_path: 视频文件路径。

    Returns:
        {
            "width": int, "height": int, "fps": float,
            "duration": float, "codec": str, "bit_rate": int
        }
    """
    data = run_ffprobe([
        "-select_streams", "v:0",
        "-show_entries",
        "stream=width,height,avg_frame_rate,duration,codec_name,bit_rate",
        "-show_entries", "format=duration,bit_rate",
        video_path,
    ])

    stream = data["streams"][0]
    fmt = data.get("format", {})

    duration = float(stream.get("duration") or fmt.get("duration", 0))
    bit_rate = int(stream.get("bit_rate") or fmt.get("bit_rate", 0) or 0)

    return {
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "fps": _parse_fps(stream.get("avg_frame_rate", "0/1")),
        "duration": duration,
        "codec": stream.get("codec_name", "unknown"),
        "bit_rate": bit_rate,
    }