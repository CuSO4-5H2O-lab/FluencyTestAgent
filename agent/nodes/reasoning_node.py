"""reasoning_node：调用 LLM 做根因推理。"""
import os
from openai import OpenAI
from agent.state import AgentState


def _build_prompt(state: AgentState) -> str:
    """把结构化工具结果转成自然语言 prompt。"""
    meta = state.get("metadata") or {}
    drops = state.get("frame_drops") or {}
    stutter = state.get("stutter") or {}
    freeze = state.get("freeze") or {}

    lines = []
    lines.append("你是一名视频质量诊断专家。以下是一段视频的检测数据，请判断卡顿/丢帧的根因。")
    lines.append("")
    lines.append("【视频元数据】")
    lines.append(
        f"分辨率 {meta.get('width')}x{meta.get('height')}，"
        f"帧率 {meta.get('fps', 0):.2f}fps，"
        f"时长 {meta.get('duration', 0):.2f}s，"
        f"编码 {meta.get('codec')}，"
        f"码率 {meta.get('bit_rate', 0)} bps"
    )
    lines.append("")

    lines.append("【丢帧检测】")
    lines.append(f"共检出 {drops.get('count', 0)} 处异常间隔。")
    for f in drops.get("frames", [])[:5]:
        lines.append(
            f"  - {f['time']}s 处间隔 {f['interval']}s，正常约 {f['expected']}s"
        )
    lines.append("")

    lines.append("【卡顿段聚合】")
    segs = stutter.get("segments", [])
    lines.append(f"共 {stutter.get('total_segments', 0)} 段。")
    for seg in segs[:5]:
        lines.append(
            f"  - {seg['start']}s - {seg['end']}s，"
            f"持续 {seg['duration']}s，含 {seg['drop_count']} 次丢帧"
        )
    lines.append("")

    lines.append("【冻结检测】")
    lines.append(f"共 {freeze.get('count', 0)} 处。")
    for fz in freeze.get("freezes", [])[:5]:
        lines.append(f"  - {fz['time']}s 处持续 {fz['interval']}s")
    lines.append("")

    lines.append("请给出：")
    lines.append("1. 最可能的根因（如网络传输丢帧、编码器丢帧、源文件损坏、设备性能不足等）")
    lines.append("2. 判断依据（引用上面数据中的具体数字）")
    lines.append("3. 如果数据不足以确定根因，明确说明还需要哪些额外信息")
    lines.append("")
    lines.append("回答控制在 150 字以内，直接给结论和依据，不要复述原始数据。")

    return "\n".join(lines)


def reasoning_node(state: AgentState) -> dict:
    """调用 LLM 做根因推理。"""
    prompt = _build_prompt(state)

    client = OpenAI(
        base_url=os.environ["LLM_BASE_URL"],
        api_key=os.environ["LLM_API_KEY"],
    )
    resp = client.chat.completions.create(
        model=os.environ["LLM_MODEL"],
        messages=[{"role": "user", "content": prompt}],
        max_tokens=300,
        temperature=0.3,
    )
    reasoning = resp.choices[0].message.content.strip()

    return {
        "reasoning": reasoning,
        "iteration": state.get("iteration", 0) + 1,
    }