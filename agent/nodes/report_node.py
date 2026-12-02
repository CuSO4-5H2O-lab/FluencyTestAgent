"""report_node：把工具结果拼成可读文本报告与结构化摘要（含 PASS / REVIEW / FAIL 判定）。"""
from typing import Callable
from agent.state import AgentState


def _format_items(items: list, formatter: Callable[[dict], str], limit: int = 10) -> str:
    """格式化异常明细列表，避免只展示首条导致漏报。"""
    preview = "；".join(formatter(item) for item in items[:limit])
    if len(items) > limit:
        return f"{preview}（仅列前 {limit} 项，共 {len(items)} 项）"
    return preview


def _collect_analysis_errors(
    meta: dict,
    drops: dict,
    ssim_screening: dict,
    ssim_refine: dict,
    flow_refine: dict,
) -> list[str]:
    """收集各检测层的执行/解码错误；存在任意错误时不允许结论静默落为 PASS。"""
    errors: list[str] = []
    if meta.get("error"):
        errors.append(str(meta["error"]))
    if drops.get("error"):
        errors.append(f"PTS 分析失败: {drops['error']}")
    if ssim_screening.get("error"):
        errors.append(f"视觉冻结初筛失败: {ssim_screening['error']}")
    if ssim_refine.get("error"):
        errors.append(f"局部 SSIM 精验失败: {ssim_refine['error']}")
    if flow_refine.get("error"):
        errors.append(f"局部光流精验失败: {flow_refine['error']}")
    return errors


def _compute_verdict(
    drops: dict,
    stutter: dict,
    freeze: dict,
    progressive: dict,
    ssim_screening: dict,
    ssim_windows: list[dict],
    analysis_errors: list[str],
) -> str:
    """输出面向测试人员的质检判定，优先级：FAIL > INCONCLUSIVE > REVIEW > PASS。"""
    low_fps = drops.get("low_fps") or {}
    has_hard_issue = bool(
        drops.get("count", 0) > 0
        or low_fps.get("is_low_fps", False)
        or stutter.get("total_segments", 0) > 0
        or freeze.get("count", 0) > 0
        or progressive.get("count", 0) > 0
    )
    if has_hard_issue:
        return "FAIL"

    freeze_verdicts = [w.get("freeze_verdict") for w in ssim_windows if w.get("freeze_verdict")]
    if ssim_screening.get("suspect_freeze") and (not freeze_verdicts or "confirmed_freeze" in freeze_verdicts):
        return "FAIL"

    if analysis_errors:
        return "INCONCLUSIVE"

    if ssim_screening.get("suspect_freeze"):
        return "REVIEW"

    return "PASS"


def report_node(state: AgentState) -> dict:
    """根据工具输出生成文本诊断报告与结构化摘要。"""
    meta = state.get("metadata") or {}
    drops = state.get("frame_drops") or {}
    stutter = state.get("stutter") or {}
    freeze = state.get("freeze") or {}
    progressive = state.get("progressive_stutter") or {}
    ssim_screening = state.get("ssim_screening") or {}
    ssim_refine = state.get("ssim_refine") or {}
    flow_refine = state.get("optical_flow") or {}
    reasoning = state.get("reasoning")

    ssim_windows = ssim_refine.get("windows") or ([ssim_refine] if ssim_refine else [])
    flow_windows = flow_refine.get("windows") or ([flow_refine] if flow_refine else [])
    analysis_errors = _collect_analysis_errors(meta, drops, ssim_screening, ssim_refine, flow_refine)
    verdict = _compute_verdict(
        drops, stutter, freeze, progressive, ssim_screening, ssim_windows, analysis_errors
    )

    lines = []
    lines.append("=== 诊断报告 ===")
    lines.append(f"视频: {state['video_path']}")
    lines.append(f"判定结论: {verdict}")
    lines.append(
        f"分辨率: {meta.get('width')}x{meta.get('height')} | "
        f"帧率: {meta.get('fps', 0):.1f}fps | "
        f"时长: {meta.get('duration', 0):.1f}s | "
        f"编码: {meta.get('codec')}"
    )
    cal = drops.get("tolerance_calibration")
    if cal:
        mode = "触发下限兜底" if cal.get("used_floor") else "基线分位自适应抬升"
        lines.append(
            f"PTS容差: {drops.get('tolerance')}x（基线 P{cal.get('quantile')}/P50={cal.get('ratio')}，{mode}）"
        )
    lines.append("")

    problems = []
    low_fps = drops.get("low_fps") or {}
    if low_fps.get("is_low_fps"):
        problems.append(
            f"全局低帧率: 实测中位帧率 {low_fps.get('actual_fps')}fps（平均 {low_fps.get('avg_fps')}fps），"
            f"低于期望帧率 {low_fps.get('expected_fps')}fps（最低允许 {low_fps.get('min_allowed_fps')}fps）"
        )

    drop_frames = drops.get("frames", [])
    drop_count = drops.get("count", 0)
    if drop_count > 0:
        detail = _format_items(drop_frames, lambda f: f"{f['time']}s(间隔{f['interval']}s)")
        problems.append(f"丢帧: {drop_count} 处，时间点: {detail}")

    stutter_segs = stutter.get("segments", [])
    seg_count = stutter.get("total_segments", 0)
    if seg_count > 0:
        detail = _format_items(
            stutter_segs,
            lambda s: f"{s['start']}s-{s['end']}s(含{s['drop_count']}次丢帧)",
        )
        problems.append(f"卡顿段: {seg_count} 段，{detail}")

    freeze_items = freeze.get("freezes", [])
    freeze_count = freeze.get("count", 0)
    if freeze_count > 0:
        detail = _format_items(freeze_items, lambda fz: f"{fz['time']}s(间隔{fz['interval']}s)")
        problems.append(f"PTS长间隔(>=2s): {freeze_count} 处，{detail}")

    prog_segs = progressive.get("segments", [])
    prog_count = progressive.get("count", 0)
    if prog_count > 0:
        detail = _format_items(
            prog_segs,
            lambda s: f"{s['start']}s-{s['end']}s(持续{s['duration']}s, 有效帧率约{s['effective_fps']}fps)",
        )
        problems.append(f"轻度/渐进式卡顿(CUSUM): {prog_count} 段，{detail}")

    if ssim_screening.get("suspect_freeze"):
        segs = ssim_screening.get("segments", [])
        detail = _format_items(
            segs,
            lambda s: f"{s['start']}s-{s['end']}s(持续{s['duration']}s)",
        )
        problems.append(f"疑似冻结(画面静止): {len(segs)} 段，{detail}")

    if problems:
        lines.append("发现问题:")
        for p in problems:
            lines.append(f"  - {p}")

        if ssim_windows:
            lines.append("")
            lines.append("局部精验明细:")
            verdict_labels = {
                "confirmed_freeze": "确认冻结",
                "static_scene": "疑似静置画面(建议复核)",
            }
            for idx, sw in enumerate(ssim_windows):
                fw = flow_windows[idx] if idx < len(flow_windows) else {}
                sources = ",".join(sw.get("sources", [])) or "未标注"
                v = sw.get("freeze_verdict")
                verdict_str = f", 判定={verdict_labels.get(v, v)}" if v else ""
                mae_str = f", MAE均值={sw.get('mean_mae')}" if sw.get("mean_mae") is not None else ""
                lines.append(
                    f"  - 窗口 {sw.get('window')} [{sources}]: "
                    f"SSIM均值={sw.get('mean')}{mae_str}, 断裂点={len(sw.get('drops', []))}处; "
                    f"光流均值={fw.get('mean')}, 跳变点={len(fw.get('jumps', []))}处{verdict_str}"
                )

        if reasoning:
            lines.append("")
            lines.append(f"测试复核建议: {reasoning}")

    if analysis_errors:
        if problems:
            lines.append("")
        lines.append("检测异常(结论无效):")
        for err in analysis_errors:
            lines.append(f"  - {err}")

    if not problems and not analysis_errors:
        lines.append("未发现异常")

    refine_summary = []
    for idx, sw in enumerate(ssim_windows):
        fw = flow_windows[idx] if idx < len(flow_windows) else {}
        refine_summary.append({
            **sw,
            "flow_mean": fw.get("mean"),
            "flow_std": fw.get("std"),
            "flow_jumps": fw.get("jumps", []),
        })

    summary = {
        "video_path": state["video_path"],
        "verdict": verdict,
        "metadata": meta,
        "counts": {
            "frame_drops": drop_count,
            "stutter_segments": seg_count,
            "pts_long_gaps": freeze_count,
            "progressive_stutters": prog_count,
            "suspect_freezes": len(ssim_screening.get("segments", [])) if ssim_screening.get("suspect_freeze") else 0,
            "global_low_fps": bool(low_fps.get("is_low_fps", False)),
        },
        "problems": problems,
        "errors": analysis_errors,
        "refine_windows": refine_summary,
        "reasoning": reasoning,
    }

    return {"report": "\n".join(lines), "summary": summary}