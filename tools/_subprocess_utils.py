"""ffmpeg/ffprobe 子进程调用的公共封装。"""
import subprocess
import json

CREATE_NO_WINDOW = 0x08000000  # Windows 下隐藏控制台窗口

def run_ffprobe(args: list[str]) -> dict:
    """调用 ffprobe，返回解析后的 JSON。"""
    cmd = ["ffprobe", "-v", "error", "-of", "json"] + args
    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        creationflags=CREATE_NO_WINDOW,
    )
    if result.returncode != 0:
        raise RuntimeError(f"ffprobe 失败: {result.stderr}")
    return json.loads(result.stdout)

def run_ffmpeg(args: list[str]) -> subprocess.CompletedProcess:
    """调用 ffmpeg，用于抽帧等操作。"""
    cmd = ["ffmpeg", "-v", "error"] + args
    return subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        creationflags=CREATE_NO_WINDOW,
    )