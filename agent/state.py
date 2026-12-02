"""Agent 的 Working Memory 定义。"""
from typing import TypedDict


class AgentState(TypedDict):
    # 输入与可选校验配置
    video_path: str
    baseline_video: str | None
    expected_fps: float | None
    skip_llm: bool | None

    # 第一层：PTS 粗筛
    metadata: dict | None
    frame_drops: dict | None
    stutter: dict | None
    freeze: dict | None
    progressive_stutter: dict | None

    # 第二层：SSIM 抽样初筛
    ssim_screening: dict | None      # 新增：抽样 SSIM 结果 + 疑似冻结标记

    # 第三层：可疑区间精验
    optical_flow: dict | None
    ssim_refine: dict | None         # 新增：局部全分辨率 SSIM

    # 推理与输出
    reasoning: str | None
    iteration: int
    report: str | None
    summary: dict | None