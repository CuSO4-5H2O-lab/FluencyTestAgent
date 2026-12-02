"""CUSUM 版本的 PTS 间隔异常检测：包含经典对照版本与面向生产环境的鲁棒渐进式卡顿检测。"""
import numpy as np
from tools.frame_drop import _get_pts_list

DEFAULT_CUSUM_H = 10.0
DEFAULT_CUSUM_K = 1.5
DEFAULT_Z_CLIP = 6.0
DEFAULT_REL_SCALE_FLOOR = 0.05
DEFAULT_MIN_DRIFT_DURATION = 0.2
DEFAULT_MERGE_GAP = 1.0


def _standardize_intervals(pts_list: list[float]) -> tuple[np.ndarray, float, float]:
    """把 PTS 间隔序列标准化为 z-score，返回 (z序列, 均值, 标准差)。"""
    intervals = np.array([pts_list[i] - pts_list[i - 1] for i in range(1, len(pts_list))])
    mu = float(np.mean(intervals))
    sigma = float(np.std(intervals, ddof=1))
    if sigma <= 0:
        return np.zeros_like(intervals), mu, 0.0
    return (intervals - mu) / sigma, mu, sigma


def _robust_standardize_intervals(
    pts_list: list[float],
    rel_scale_floor: float = DEFAULT_REL_SCALE_FLOOR,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """用中位数 + 归一化 MAD + 相对尺度下限做鲁棒标准化。

    相比经典均值/标准差：
    1. 中位数与 MAD 具备 50% 崩溃点，不会被单个 2s 大断帧拉爆标准差而掩盖轻度卡顿；
    2. rel_scale_floor * median（默认 5% 帧周期）防止 CFR 恒定帧率视频因小数舍入导致
       sigma ≈ 1e-6 而产生海量误报。

    Returns:
        (z_scores, intervals, end_times, median_interval, sigma_eff)
    """
    intervals_list = []
    end_times_list = []
    for i in range(1, len(pts_list)):
        dt = pts_list[i] - pts_list[i - 1]
        if dt > 0:
            intervals_list.append(dt)
            end_times_list.append(pts_list[i])

    if len(intervals_list) < 2:
        empty = np.array([], dtype=float)
        return empty, empty, empty, 0.0, 0.0

    intervals = np.array(intervals_list, dtype=float)
    end_times = np.array(end_times_list, dtype=float)
    median_interval = float(np.median(intervals))
    if median_interval <= 0:
        empty = np.array([], dtype=float)
        return empty, empty, empty, 0.0, 0.0

    mad = float(np.median(np.abs(intervals - median_interval)))
    sigma_mad = 1.4826 * mad
    sigma_eff = max(sigma_mad, rel_scale_floor * median_interval)
    z = (intervals - median_interval) / sigma_eff
    return z, intervals, end_times, median_interval, sigma_eff


def detect_progressive_stutter(
    video_path: str,
    pts_list: list[float] | None = None,
    h: float = DEFAULT_CUSUM_H,
    k: float = DEFAULT_CUSUM_K,
    z_clip: float = DEFAULT_Z_CLIP,
    rel_scale_floor: float = DEFAULT_REL_SCALE_FLOOR,
    min_duration: float = DEFAULT_MIN_DRIFT_DURATION,
    merge_gap: float = DEFAULT_MERGE_GAP,
) -> dict:
    """用 Winsorized 鲁棒 CUSUM 检测亚阈值（<1.5x）轻度/渐进式持续卡顿。

    特性：
    - 截断单帧极端 z 值（z_clip=6.0 < h=10.0），避免单个孤立丢帧触发渐进卡顿告警；
    - 对连续多帧 15%~45% 的轻微帧率滑落（如 30fps→24fps、60fps→45fps）在数帧内累积报警，
      并回溯记录完整漂移起止时间段与段内有效帧率。
    """
    if pts_list is None:
        pts_list = _get_pts_list(video_path)

    if len(pts_list) < 3:
        return {
            "count": 0,
            "segments": [],
            "baseline_interval": 0.0,
            "effective_scale": 0.0,
            "params": {"h": h, "k": k, "z_clip": z_clip, "rel_scale_floor": rel_scale_floor},
        }

    z, intervals, end_times, median_interval, sigma_eff = _robust_standardize_intervals(
        pts_list, rel_scale_floor=rel_scale_floor
    )
    if len(z) == 0 or sigma_eff <= 0:
        return {
            "count": 0,
            "segments": [],
            "baseline_interval": round(median_interval, 6),
            "effective_scale": round(sigma_eff, 6),
            "params": {"h": h, "k": k, "z_clip": z_clip, "rel_scale_floor": rel_scale_floor},
        }

    raw_runs = []
    s = 0.0
    run_start_idx: int | None = None
    run_last_pos_idx: int | None = None
    run_alarmed = False
    run_peak = 0.0
    run_alarm_count = 0

    def _close_run():
        nonlocal run_start_idx, run_last_pos_idx, run_alarmed, run_peak, run_alarm_count
        if run_alarmed and run_start_idx is not None and run_last_pos_idx is not None:
            seg_intervals = intervals[run_start_idx : run_last_pos_idx + 1]
            seg_start = float(end_times[run_start_idx] - intervals[run_start_idx])
            seg_end = float(end_times[run_last_pos_idx])
            duration = seg_end - seg_start
            if duration >= min_duration and len(seg_intervals) > 0:
                mean_iv = float(np.mean(seg_intervals))
                raw_runs.append({
                    "start": round(max(0.0, seg_start), 3),
                    "end": round(seg_end, 3),
                    "duration": round(duration, 3),
                    "mean_interval": round(mean_iv, 4),
                    "effective_fps": round(1.0 / mean_iv, 2) if mean_iv > 0 else 0.0,
                    "peak_cusum": round(run_peak, 2),
                    "alarm_count": run_alarm_count,
                })
        run_start_idx = None
        run_last_pos_idx = None
        run_alarmed = False
        run_peak = 0.0
        run_alarm_count = 0

    for i, zi in enumerate(z):
        z_eff = float(np.clip(zi, -z_clip, z_clip))
        s_next = max(0.0, s + z_eff - k)

        if s_next > 0:
            if run_start_idx is None:
                run_start_idx = i
            if z_eff > k:
                run_last_pos_idx = i
            if s_next > run_peak:
                run_peak = s_next
            if s_next >= h:
                run_alarmed = True
                run_alarm_count += 1
                # 报警后回落到 h/2 继续跟踪同一连续漂移段，避免单段被拆碎或无限增长
                s_next = h * 0.5
        else:
            if s > 0:
                _close_run()

        s = s_next

    if s > 0:
        _close_run()

    # 合并相邻间距 <= merge_gap 的漂移段
    segments = []
    for seg in raw_runs:
        if segments and seg["start"] <= segments[-1]["end"] + merge_gap:
            prev = segments[-1]
            new_end = max(prev["end"], seg["end"])
            new_dur = round(new_end - prev["start"], 3)
            avg_iv = (prev["mean_interval"] * prev["duration"] + seg["mean_interval"] * seg["duration"]) / max(
                prev["duration"] + seg["duration"], 1e-6
            )
            segments[-1] = {
                "start": prev["start"],
                "end": new_end,
                "duration": new_dur,
                "mean_interval": round(avg_iv, 4),
                "effective_fps": round(1.0 / avg_iv, 2) if avg_iv > 0 else 0.0,
                "peak_cusum": max(prev["peak_cusum"], seg["peak_cusum"]),
                "alarm_count": prev["alarm_count"] + seg["alarm_count"],
            }
        else:
            segments.append(seg)

    return {
        "count": len(segments),
        "segments": segments,
        "baseline_interval": round(median_interval, 6),
        "effective_scale": round(sigma_eff, 6),
        "params": {"h": h, "k": k, "z_clip": z_clip, "rel_scale_floor": rel_scale_floor},
    }


def cusum_detect(
    pts_list: list[float],
    h: float,
    k: float = 0.5,
) -> dict:
    """CUSUM 检测 PTS 间隔的向上均值漂移。

    Args:
        pts_list: 帧时间戳序列。
        h: 报警门限（标准化后的累积和阈值）。
        k: 参照值，通常取“希望检测的偏移量”的一半。默认 0.5（检测 1σ 偏移）。

    Returns:
        {"alarms": [{"time": float, "cusum": float}, ...], "count": int}
    """
    if len(pts_list) < 2:
        return {"alarms": [], "count": 0}

    z, mu, sigma = _standardize_intervals(pts_list)
    if sigma == 0:
        return {"alarms": [], "count": 0}

    s = 0.0
    alarms = []
    for i, zi in enumerate(z):
        s = max(0.0, s + zi - k)
        if s >= h:
            alarms.append({"time": round(pts_list[i + 1], 3), "cusum": round(s, 3)})
            s = 0.0  # 报警后重置，避免连续报警淹没结果

    return {"alarms": alarms, "count": len(alarms)}


def calibrate_h(
    normal_pts_list: list[float],
    target_arl0: int = 10000,
    k: float = 0.5,
    n_paths: int = 2000,
    seed: int = 42,
) -> float:
    """用蒙特卡洛标定门限 h，使正常序列的平均运行长度接近 target_arl0。

    做法：从正常间隔分布中重采样，对每个候选 h 计算平均首次报警时间（ARL0），
    选择使 ARL0 最接近 target_arl0 的 h。
    """
    rng = np.random.default_rng(seed)
    z, _, sigma = _standardize_intervals(normal_pts_list)
    if sigma == 0:
        return 5.0

    # 从正常 z 序列中有放回重采样，构造多条“正常路径”
    n = len(z)
    paths = [rng.choice(z, size=n, replace=True) for _ in range(n_paths)]

    def arl_for_h(h_val: float) -> float:
        run_lengths = []
        for path in paths:
            s = 0.0
            detected_at = n  # 未报警则记为路径长度
            for t, zi in enumerate(path):
                s = max(0.0, s + zi - k)
                if s >= h_val:
                    detected_at = t + 1
                    break
            run_lengths.append(detected_at)
        return float(np.mean(run_lengths))

    candidates = np.linspace(3.0, 15.0, 121)
    best_h, best_diff, best_arl = 5.0, float("inf"), 0.0
    for h_cand in candidates:
        arl = arl_for_h(h_cand)
        diff = abs(arl - target_arl0)
        if diff < best_diff:
            best_diff, best_h, best_arl = diff, h_cand, arl
    print(f"[标定] 实际达到 ARL0 = {best_arl:.1f} (目标 {target_arl0})")
    return float(best_h)