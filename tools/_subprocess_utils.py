"""ffmpeg/ffprobe 子进程调用的公共封装。"""
import subprocess
import json

CREATE_NO_WINDOW = 0x08000000  # Windows 下隐藏控制台窗口

def run_ffprobe(args: list[str]) -> dict:
    """调用 ffprobe，返回解析后的 JSON。"""
    cmd = ["ffprobe", "-v", "error", "-of", "json"] + args
    result = subprocess.run(   # python的标准库函数，用来运行外部程序
        cmd,
        capture_output=True,  # 捕获程序的输出
        text=True,  # 输出以文本形式返回
        creationflags=CREATE_NO_WINDOW,  # 隐藏黑色命令窗口
    )
    if result.returncode != 0:   # 程序执行后的返回码
        raise RuntimeError(f"ffprobe 失败: {result.stderr}")
    return json.loads(result.stdout)   # 将程序的标准输出（JSON）

def run_ffmpeg(args: list[str]) -> subprocess.CompletedProcess:
    """调用 ffmpeg，用于抽帧等操作。"""
    cmd = ["ffmpeg", "-v", "error"] + args
    return subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        creationflags=CREATE_NO_WINDOW,
    )