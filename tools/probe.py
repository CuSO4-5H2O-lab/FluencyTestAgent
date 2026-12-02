"""probe_metadata：获取视频基础元数据。"""
from tools._subprocess_utils import run_ffprobe

def _parse_fps(rate_str: str) -> float:  # 解析帧率的辅助函数
    """把 ffprobe 的 '30/1' 格式转成浮点帧率。"""
    if "/" in rate_str:
        num, den = rate_str.split("/")  # 分割分子和分母
        return float(num) / float(den) if float(den) != 0 else 0.0  # 安全除法：先将分子分母转换为浮点数，如果分母不为0，执行出发，分母为0，返回0.0防止除0错误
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
    data = run_ffprobe([    # FFmpeg ffprobe工具的方法
        "-select_streams", "v:0",    # 只选择特定的流进行分析，而不是分析所有流（音频、视频、字幕等），v表示视频流，0表示第一个视频流
        "-show_entries",        # 显示以下字段
        "stream=width,height,avg_frame_rate,duration,codec_name,bit_rate",   # 包括平均帧率，视频流持续时间、编解码器名称、视频流比特率
        "-show_entries", "format=duration,bit_rate",    # 格式级别的元数据，包括视频时长和文件整体比特率
        video_path,
    ])

    stream = data["streams"][0]   # 从返回的数据中获取第一个视频流。data["streams"]是包含所有流的列表
    fmt = data.get("format", {})   # 获取格式级别的信息

    duration = float(stream.get("duration") or fmt.get("duration", 0))   # 先尝试获取视频流的duration，为空则返回格式级别的duration，最后默认返回0
    bit_rate = int(stream.get("bit_rate") or fmt.get("bit_rate", 0) or 0)  # 比特率逻辑和duration一样

    return {
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "fps": _parse_fps(stream.get("avg_frame_rate", "0/1")),   # 调用自定义函数解析帧率
        "duration": duration,
        "codec": stream.get("codec_name", "unknown"),
        "bit_rate": bit_rate,
    }