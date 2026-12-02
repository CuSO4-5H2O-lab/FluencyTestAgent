"""ssim_screening_node：用抽样 SSIM + 像素 MAE 双指标做第二层初筛，检测疑似画面冻结。"""
from agent.state import AgentState
from tools.ssim import ssim_diff

SCREENING_SAMPLE_STEP = 5
SCREENING_TARGET_HZ = 6.0  # 30fps->5, 60fps->10, 低帧率->1，保证跨帧率时间步长一致(~0.167s)
SCREENING_RESIZE_WIDTH = 320
FREEZE_SSIM_THRESHOLD = 0.97
FREEZE_MAE_THRESHOLD = 1.5
MIN_FREEZE_DURATION = 0.5


def _compute_sample_step(fps: float | None) -> int:
    if not fps or fps <= 0:
        return SCREENING_SAMPLE_STEP
    return max(1, int(round(fps / SCREENING_TARGET_HZ)))


def _is_freeze_sample(sample: dict) -> bool:
    """双指标判定单采样点是否处于静止冻结态：高 SSIM 且极低像素 MAE。"""
    ssim_ok = sample.get("ssim", 0.0) >= FREEZE_SSIM_THRESHOLD
    mae_ok = sample.get("mae", 0.0) <= FREEZE_MAE_THRESHOLD
    return ssim_ok and mae_ok


def _build_segment(seg_samples: list[dict]) -> dict:
    start = seg_samples[0]["time"]
    end = seg_samples[-1]["time"]
    mean_ssim = sum(s["ssim"] for s in seg_samples) / len(seg_samples)
    maes = [s["mae"] for s in seg_samples if "mae" in s]
    mean_mae = sum(maes) / len(maes) if maes else 0.0
    return {
        "start": round(start, 3),
        "end": round(end, 3),
        "duration": round(end - start, 3),
        "mean_ssim": round(mean_ssim, 4),
        "mean_mae": round(mean_mae, 4),
    }


def ssim_screening_node(state: AgentState) -> dict:
    """抽样计算全片下采样 SSIM 与像素 MAE，标记连续高相似极低帧差段为疑似冻结。

    针对满屏无黑边内窥镜录像：
    - 正常缓慢移动/准静止画面（如 test2.mp4）通常 SSIM <= 0.95、MAE >= 2.3；
    - 真实冻结段（如 test3.mp4 / test5_TwoFreeze.mp4）通常 SSIM >= 0.98、MAE <= 1.2；
    使用 SSIM >= 0.97 且 MAE <= 1.5 持续 >= 0.5s 既过滤慢动误报，又保留真实冻结。
    """
    video_path = state["video_path"]
    meta = state.get("metadata") or {}
    duration = meta.get("duration", 0)
    sample_step = _compute_sample_step(meta.get("fps"))

    result = ssim_diff(
        video_path,
        start=0,
        end=duration,
        sample_step=sample_step,
        resize_width=SCREENING_RESIZE_WIDTH,
    )
    samples = result.get("samples", [])
    error = result.get("error")
    if not error and duration >= MIN_FREEZE_DURATION and len(samples) == 0:
        error = "视觉初筛未能解码出有效对比帧"

    suspect_segments = []
    current_seg: list[dict] = []
    for s in samples:
        if _is_freeze_sample(s):
            current_seg.append(s)
        else:
            if current_seg and (current_seg[-1]["time"] - current_seg[0]["time"]) >= MIN_FREEZE_DURATION:
                suspect_segments.append(_build_segment(current_seg))
            current_seg = []
    if current_seg and (current_seg[-1]["time"] - current_seg[0]["time"]) >= MIN_FREEZE_DURATION:
        suspect_segments.append(_build_segment(current_seg))

    return {
        "ssim_screening": {
            "suspect_freeze": len(suspect_segments) > 0,
            "segments": suspect_segments,
            "sample_count": len(samples),
            "error": error,
            "thresholds": {
                "ssim": FREEZE_SSIM_THRESHOLD,
                "mae": FREEZE_MAE_THRESHOLD,
                "min_duration": MIN_FREEZE_DURATION,
            },
        },
        "iteration": state.get("iteration", 0) + 1,
    }