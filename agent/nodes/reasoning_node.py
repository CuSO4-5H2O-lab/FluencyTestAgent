"""reasoning_node：调用 LLM 将客观检测结果归纳为面向测试人员的复核建议与现象摘要。"""
import os
from openai import OpenAI
from agent.state import AgentState

LLM_TIMEOUT_SECONDS = 30.0
LLM_MAX_TOKENS = 500


def _build_prompt(state: AgentState) -> str:
    """把结构化工具结果转成面向内窥镜离线录像测试人员的自然语言 prompt。"""
    meta = state.get("metadata") or {}
    drops = state.get("frame_drops") or {}
    stutter = state.get("stutter") or {}
    freeze = state.get("freeze") or {}
    progressive = state.get("progressive_stutter") or {}
    ssim_screening = state.get("ssim_screening") or {}
    ssim_refine = state.get("ssim_refine") or {}
    flow_refine = state.get("optical_flow") or {}

    lines = []
    lines.append(
        "你是一名内窥镜离线录像测试辅助分析师。以下是一段内窥镜机器本地录制的离线视频的卡顿/丢帧/冻结检测数据"
        "（不涉及网络推流或花屏画质检测）。请基于客观数据协助测试人员快速复核。"
    )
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
    tol = drops.get("tolerance")
    tol_note = f"（容差倍率 {tol}x）" if tol is not None else ""
    lines.append(f"共检出 {drops.get('count', 0)} 处异常间隔{tol_note}。")
    for f in drops.get("frames", [])[:10]:
        lines.append(
            f"  - {f['time']}s 处间隔 {f['interval']}s，正常约 {f['expected']}s"
        )
    lines.append("")

    low_fps = drops.get("low_fps") or {}
    if low_fps.get("checked"):
        lines.append("【全局帧率校验】")
        status = "异常（全局低帧率）" if low_fps.get("is_low_fps") else "正常"
        lines.append(
            f"状态: {status}；实测中位帧率 {low_fps.get('actual_fps')}fps，"
            f"平均帧率 {low_fps.get('avg_fps')}fps，期望帧率 {low_fps.get('expected_fps')}fps"
        )
        lines.append("")

    lines.append("【卡顿段聚合】")
    segs = stutter.get("segments", [])
    lines.append(f"共 {stutter.get('total_segments', 0)} 段。")
    for seg in segs[:10]:
        lines.append(
            f"  - {seg['start']}s - {seg['end']}s，"
            f"持续 {seg['duration']}s，含 {seg['drop_count']} 次丢帧"
        )
    lines.append("")

    lines.append("【PTS 长间隔检测（相邻帧时间戳间隔，非画面静止）】")
    lines.append(f"共 {freeze.get('count', 0)} 处。")
    for fz in freeze.get("freezes", [])[:10]:
        lines.append(f"  - {fz['time']}s 处间隔 {fz['interval']}s")
    lines.append("")

    prog_segs = progressive.get("segments", [])
    if progressive.get("count", 0) > 0:
        lines.append("【轻度/渐进式卡顿检测（鲁棒 CUSUM）】")
        lines.append(f"共 {progressive.get('count', 0)} 段。")
        for seg in prog_segs[:10]:
            lines.append(
                f"  - {seg['start']}s - {seg['end']}s，持续 {seg['duration']}s，"
                f"平均间隔 {seg['mean_interval']}s（有效帧率约 {seg['effective_fps']}fps）"
            )
        lines.append("")

    lines.append("【SSIM 抽样初筛】")
    if ssim_screening.get("suspect_freeze"):
        lines.append(f"疑似冻结段: {ssim_screening.get('segments', [])[:10]}")
    else:
        lines.append("未发现疑似冻结")
    lines.append("")

    ssim_windows = ssim_refine.get("windows") or ([ssim_refine] if ssim_refine else [])
    flow_windows = flow_refine.get("windows") or ([flow_refine] if flow_refine else [])
    if ssim_windows:
        lines.append("【局部精验（SSIM、像素MAE 与光流）】")
        for idx, sw in enumerate(ssim_windows):
            fw = flow_windows[idx] if idx < len(flow_windows) else {}
            sources = ",".join(sw.get("sources", [])) or "unknown"
            verdict = sw.get("freeze_verdict")
            verdict_note = f"，冻结复核={verdict}" if verdict else ""
            lines.append(
                f"  - 窗口 {sw.get('window')}（来源: {sources}）："
                f"SSIM 均值 {sw.get('mean')}，MAE 均值 {sw.get('mean_mae')}，"
                f"近重复帧占比 {sw.get('near_dup_ratio')}，断裂点 {sw.get('drops', [])[:3]}；"
                f"光流均值 {fw.get('mean')}，跳变点 {fw.get('jumps', [])[:3]}{verdict_note}"
            )
        lines.append("（注：confirmed_freeze 表示重复帧冻结特征明确；static_scene 表示更接近静置或缓慢观察画面，需人工复核。）")
        lines.append("")

    lines.append("请严格基于以上客观数据（切勿编造网络传输或未观测到的硬件日志原因），给出：")
    lines.append("1. 异常模式归纳（明确区分偶发丢帧、连续卡顿、渐进掉帧、确认冻结、疑似静置或全局低帧率，引用具体时间点与数字）")
    lines.append("2. 测试人员优先复核建议（指出最值得拖进度条重点核查的时间段与确认要点）")
    lines.append("3. 一句话缺陷单现象摘要（可直接用于提单，客观描述现象）")
    lines.append("")
    lines.append("回答控制在 200 字以内，简明扼要，不要复述全部原始数据。")

    return "\n".join(lines)


def reasoning_node(state: AgentState) -> dict:
    """调用 LLM 生成测试复核分析；若环境未配置或接口异常则安全降级，不中断报告生成。"""
    prompt = _build_prompt(state)

    base_url = os.environ.get("LLM_BASE_URL")
    api_key = os.environ.get("LLM_API_KEY")
    model = os.environ.get("LLM_MODEL")
    if not (base_url and api_key and model):
        return {
            "reasoning": "LLM 辅助分析未启用（缺少 LLM_BASE_URL / LLM_API_KEY / LLM_MODEL 配置），请直接参考上方客观检测明细。",
            "iteration": state.get("iteration", 0) + 1,
        }

    try:
        client = OpenAI(
            base_url=base_url,
            api_key=api_key,
            timeout=LLM_TIMEOUT_SECONDS,
        )
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=LLM_MAX_TOKENS,
            temperature=0.3,
            stream=False,
        )
        reasoning = (resp.choices[0].message.content or "").strip()
    except Exception as exc:
        reasoning = f"LLM 辅助分析调用失败（{type(exc).__name__}: {exc}），已降级保留客观检测报告。"

    return {
        "reasoning": reasoning,
        "iteration": state.get("iteration", 0) + 1,
    }