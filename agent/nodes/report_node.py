"""report_node：把工具结果拼成文本报告。"""
from agent.state import AgentState


def report_node(state: AgentState) -> dict:
    """根据工具输出生成诊断报告。"""
    meta = state.get("metadata") or {}
    drops = state.get("frame_drops") or {}
    stutter = state.get("stutter") or {}
    freeze = state.get("freeze") or {}
    reasoning = state.get("reasoning")

    lines = []
    lines.append("=== 诊断报告 ===")
    lines.append(f"视频: {state['video_path']}")
    lines.append(
        f"分辨率: {meta.get('width')}x{meta.get('height')} | "
        f"帧率: {meta.get('fps', 0):.1f}fps | "
        f"时长: {meta.get('duration', 0):.1f}s | "
        f"编码: {meta.get('codec')}"
    )
    lines.append("")

    problems = []
    drop_count = drops.get("count", 0)
    if drop_count > 0:
        times = [f["time"] for f in drops.get("frames", [])]
        problems.append(f"丢帧: {drop_count} 处，集中在 {times[0]}s")

    seg_count = stutter.get("total_segments", 0)
    if seg_count > 0:
        seg = stutter["segments"][0]
        problems.append(
            f"卡顿段: {seg_count} 段，"
            f"{seg['start']}s - {seg['end']}s，"
            f"共 {seg['drop_count']} 次丢帧"
        )

    freeze_count = freeze.get("count", 0)
    if freeze_count > 0:
        fz = freeze["freezes"][0]
        problems.append(
            f"冻结: {freeze_count} 处，{fz['time']}s，持续 {fz['interval']}s"
        )

    if problems:
        lines.append("发现问题:")
        for p in problems:
            lines.append(f"  - {p}")
        lines.append("")
        if reasoning:
            lines.append(f"根因分析: {reasoning}")
    else:
        lines.append("未发现异常")

    return {"report": "\n".join(lines)}