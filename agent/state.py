"""Agent 的 Working Memory 定义。"""
from typing import TypedDict, Annotated
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    # 输入
    video_path: str

    # 诊断过程记忆
    metadata: dict | None
    frame_drops: dict | None
    stutter: dict | None
    freeze: dict | None

    # 根因验证
    optical_flow: dict | None
    ssim: dict | None
    reasoning: str | None          # ← 新增：LLM 推理结果

    # 控制
    iteration: int
    messages: Annotated[list, add_messages]

    # 最终输出
    report: str | None