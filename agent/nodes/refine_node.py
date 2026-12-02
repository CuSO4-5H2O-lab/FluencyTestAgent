"""refine_node：在可疑区间单遍流式解码并联合执行 SSIM 与光流精验。"""
import cv2
from agent.state import AgentState
from tools._video_utils import iter_frames_by_pts
from tools.ssim import compute_ssim_mae, summarize_ssim_samples
from tools.optical_flow import compute_flow_magnitude, summarize_flow_samples

MAX_WINDOWS_PER_SOURCE = 3
MAX_REFINE_WINDOW_SECONDS = 4.0
MERGE_GAP_SECONDS = 0.2
# shortcut: 精验统一缩放至 640px 宽度并还原光流像素尺度，兼顾 1080p/4K 速度与精度；若需像素级细节复核可调大或置 None
REFINE_RESIZE_WIDTH = 640

CONFIRMED_FREEZE_SSIM = 0.98
CONFIRMED_FREEZE_FLOW_MAX = 0.15
CONFIRMED_FREEZE_MAE_MAX = 1.0
CONFIRMED_FREEZE_NEAR_DUP_MIN = 0.5


def _analyze_refine_window(
    video_path: str,
    start: float,
    end: float,
    resize_width: int | None = REFINE_RESIZE_WIDTH,
) -> tuple[dict, dict]:
    """单遍流式读取窗口帧，O(1) 内存同步计算 SSIM/MAE 与光流，避免双遍解码。"""
    prev_gray = None
    ssim_samples: list[dict] = []
    flow_samples: list[dict] = []

    try:
        for pts_sec, frame in iter_frames_by_pts(video_path, start=start, end=end, sample_step=1):
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            scale = 1.0
            if resize_width and gray.shape[1] > resize_width:
                scale = gray.shape[1] / resize_width
                target_h = max(1, int(gray.shape[0] * resize_width / gray.shape[1]))
                gray = cv2.resize(gray, (resize_width, target_h), interpolation=cv2.INTER_AREA)

            if prev_gray is not None:
                score, mae = compute_ssim_mae(prev_gray, gray)
                mag = compute_flow_magnitude(prev_gray, gray, scale=scale)
                t_round = round(pts_sec, 3)
                ssim_samples.append({"time": t_round, "ssim": round(score, 4), "mae": round(mae, 4)})
                flow_samples.append({"time": t_round, "magnitude": round(mag, 4)})
            prev_gray = gray
    except ValueError as exc:
        err = str(exc)
        return (
            {"samples": [], "drops": [], "mean": 0.0, "mean_mae": 0.0, "near_dup_ratio": 0.0, "error": err},
            {"samples": [], "jumps": [], "mean": 0.0, "std": 0.0, "error": err},
        )

    ssim_res = summarize_ssim_samples(ssim_samples)
    flow_res = summarize_flow_samples(flow_samples)
    if (end - start) >= 0.1 and not ssim_samples:
        err = f"局部精验窗口 [{round(start, 3)}, {round(end, 3)}] 未能解码出有效对比帧"
        ssim_res["error"] = err
        flow_res["error"] = err
    return ssim_res, flow_res


def _classify_freeze_window(
    ssim_mean: float,
    mean_mae: float,
    near_dup_ratio: float,
    flow_mean: float,
) -> str:
    """结合全分辨率 SSIM、像素 MAE、近重复帧占比与光流均值，区分确认冻结与静置观察画面。"""
    if (
        ssim_mean >= CONFIRMED_FREEZE_SSIM
        and flow_mean <= CONFIRMED_FREEZE_FLOW_MAX
        and (mean_mae <= CONFIRMED_FREEZE_MAE_MAX or near_dup_ratio >= CONFIRMED_FREEZE_NEAR_DUP_MIN)
    ):
        return "confirmed_freeze"
    return "static_scene"


def _collect_refine_windows(
    drops: dict,
    ssim_screening: dict,
    progressive_stutter: dict | None = None,
) -> list[tuple[float, float, list[str]]]:
    """分别从 PTS 丢帧、渐进式卡顿和 SSIM 疑似冻结收集窗口并合并重叠区间，避免彼此挤占。"""
    raw_windows: list[tuple[float, float, str]] = []

    for f in drops.get("frames", [])[:MAX_WINDOWS_PER_SOURCE]:
        t = f["time"]
        raw_windows.append((max(0.0, t - 0.5), t + 0.5, "frame_drop"))

    for seg in (progressive_stutter or {}).get("segments", [])[:MAX_WINDOWS_PER_SOURCE]:
        start = max(0.0, seg["start"])
        end = min(seg["end"], start + MAX_REFINE_WINDOW_SECONDS)
        if end > start:
            raw_windows.append((start, end, "progressive_stutter"))

    for seg in ssim_screening.get("segments", [])[:MAX_WINDOWS_PER_SOURCE]:
        start = max(0.0, seg["start"])
        end = min(seg["end"], start + MAX_REFINE_WINDOW_SECONDS)
        if end > start:
            raw_windows.append((start, end, "suspect_freeze"))

    if not raw_windows:
        return []

    raw_windows.sort(key=lambda w: w[0])
    merged: list[tuple[float, float, list[str]]] = []
    for start, end, source in raw_windows:
        if merged and start <= merged[-1][1] + MERGE_GAP_SECONDS:
            prev_start, prev_end, prev_sources = merged[-1]
            if source not in prev_sources:
                prev_sources.append(source)
            merged[-1] = (prev_start, max(prev_end, end), prev_sources)
        else:
            merged.append((start, end, [source]))
    return merged


def refine_node(state: AgentState) -> dict:
    """对所有来源的可疑区间（丢帧 + 疑似冻结）做全分辨率 SSIM 和光流验证。"""
    video_path = state["video_path"]
    drops = state.get("frame_drops") or {}
    ssim_screening = state.get("ssim_screening") or {}
    progressive_stutter = state.get("progressive_stutter") or {}

    windows = _collect_refine_windows(drops, ssim_screening, progressive_stutter)
    if not windows:
        return {
            "optical_flow": None,
            "ssim_refine": None,
            "iteration": state.get("iteration", 0) + 1,
        }

    ssim_windows = []
    flow_windows = []
    all_drops = []
    all_jumps = []
    ssim_errors = []
    flow_errors = []

    for start, end, sources in windows:
        win_range = [round(start, 3), round(end, 3)]
        ssim_res, flow_res = _analyze_refine_window(video_path, start=start, end=end)

        ssim_err = ssim_res.get("error")
        flow_err = flow_res.get("error")
        if ssim_err:
            ssim_errors.append(ssim_err)
        if flow_err:
            flow_errors.append(flow_err)

        win_drops = ssim_res.get("drops", [])
        win_jumps = flow_res.get("jumps", [])
        all_drops.extend(win_drops)
        all_jumps.extend(win_jumps)

        ssim_mean = ssim_res.get("mean", 0.0) or 0.0
        mean_mae = ssim_res.get("mean_mae", 0.0) or 0.0
        near_dup_ratio = ssim_res.get("near_dup_ratio", 0.0) or 0.0
        flow_mean = flow_res.get("mean", 0.0) or 0.0

        # 局部解码失败时不给假 static_scene 判定，避免把真冻结静默降级为 REVIEW
        freeze_verdict = None
        if "suspect_freeze" in sources and not ssim_err and not flow_err:
            freeze_verdict = _classify_freeze_window(
                ssim_mean=ssim_mean,
                mean_mae=mean_mae,
                near_dup_ratio=near_dup_ratio,
                flow_mean=flow_mean,
            )

        ssim_windows.append({
            "window": win_range,
            "sources": sources,
            "drops": win_drops,
            "mean": ssim_mean,
            "mean_mae": mean_mae,
            "near_dup_ratio": near_dup_ratio,
            "freeze_verdict": freeze_verdict,
            **({"error": ssim_err} if ssim_err else {}),
        })
        flow_windows.append({
            "window": win_range,
            "sources": sources,
            "jumps": win_jumps,
            "mean": flow_mean,
            "std": flow_res.get("std"),
            **({"error": flow_err} if flow_err else {}),
        })

    ssim_refine_payload = {
        "window": ssim_windows[0]["window"],
        "drops": all_drops,
        "mean": ssim_windows[0]["mean"],
        "windows": ssim_windows,
    }
    if ssim_errors:
        ssim_refine_payload["error"] = "；".join(dict.fromkeys(ssim_errors))

    flow_refine_payload = {
        "window": flow_windows[0]["window"],
        "jumps": all_jumps,
        "mean": flow_windows[0]["mean"],
        "std": flow_windows[0]["std"],
        "windows": flow_windows,
    }
    if flow_errors:
        flow_refine_payload["error"] = "；".join(dict.fromkeys(flow_errors))

    return {
        "ssim_refine": ssim_refine_payload,
        "optical_flow": flow_refine_payload,
        "iteration": state.get("iteration", 0) + 1,
    }