"""ssim_diff：SSIM 结构相似度与像素 MAE 比对，用于冻结初筛与根因精验。"""
import cv2
import numpy as np
from tools._video_utils import iter_frames_by_pts

NEAR_DUP_MAE_THRESHOLD = 0.5
DROP_SSIM_CEILING = 0.95  # 冻结段内 0.96~0.99 的微小编码波动不应误报为视觉断裂


def compute_ssim_mae(prev_gray: np.ndarray, gray: np.ndarray) -> tuple[float, float]:
    """用 OpenCV 7x7 盒式滤波计算与 skimage 等价的 SSIM（Wang et al. 2004）及像素 MAE。"""
    x = prev_gray.astype(np.float32)
    y = gray.astype(np.float32)
    win = (7, 7)
    ux = cv2.boxFilter(x, -1, win)
    uy = cv2.boxFilter(y, -1, win)
    uxx = cv2.boxFilter(x * x, -1, win)
    uyy = cv2.boxFilter(y * y, -1, win)
    uxy = cv2.boxFilter(x * y, -1, win)

    cov_norm = 49.0 / 48.0
    vx = cov_norm * (uxx - ux * ux)
    vy = cov_norm * (uyy - uy * uy)
    vxy = cov_norm * (uxy - ux * uy)

    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    ssim_map = ((2.0 * ux * uy + c1) * (2.0 * vxy + c2)) / (
        (ux * ux + uy * uy + c1) * (vx + vy + c2)
    )
    if ssim_map.shape[0] > 6 and ssim_map.shape[1] > 6:
        score = float(ssim_map[3:-3, 3:-3].mean())
    else:
        score = float(ssim_map.mean())
    mae = float(np.mean(cv2.absdiff(prev_gray, gray)))
    return score, mae


def summarize_ssim_samples(samples: list[dict]) -> dict:
    """汇总 SSIM / MAE 样本，提取显著视觉断裂点并计算均值与近重复帧占比。"""
    drops = []
    if len(samples) >= 5:
        ssim_vals = [s["ssim"] for s in samples]
        mean_val = sum(ssim_vals) / len(ssim_vals)
        std_val = (sum((v - mean_val) ** 2 for v in ssim_vals) / len(ssim_vals)) ** 0.5

        if std_val > 0:
            for s in samples:
                if s["ssim"] < mean_val - 1.5 * std_val and s["ssim"] < DROP_SSIM_CEILING:
                    drops.append(s)

    if samples:
        mean_ssim = sum(s["ssim"] for s in samples) / len(samples)
        mean_mae = sum(s["mae"] for s in samples) / len(samples)
        near_dup_ratio = sum(1 for s in samples if s["mae"] <= NEAR_DUP_MAE_THRESHOLD) / len(samples)
    else:
        mean_ssim = 0.0
        mean_mae = 0.0
        near_dup_ratio = 0.0

    return {
        "samples": samples,
        "drops": drops,
        "mean": round(mean_ssim, 4),
        "mean_mae": round(mean_mae, 4),
        "near_dup_ratio": round(near_dup_ratio, 4),
    }


def ssim_diff(
    video_path: str,
    start: float,
    end: float,
    sample_step: int = 1,
    resize_width: int | None = None,
) -> dict:
    """计算指定真实 PTS 时间段内相邻采样帧的 SSIM 与像素平均绝对误差（MAE）。

    Args:
        video_path: 视频路径。
        start: 起始 PTS 时间（秒）。
        end: 结束 PTS 时间（秒）。
        sample_step: 帧采样步长；跳过的帧仅调用 grab() 不做解码与灰度转换。
        resize_width: 可选下采样宽度（如初筛传 320），None 表示保持原分辨率。

    Returns:
        {
            "samples": [{"time": float, "ssim": float, "mae": float}, ...],
            "drops": [{"time": float, "ssim": float, "mae": float}, ...],
            "mean": float,
            "mean_mae": float,
            "near_dup_ratio": float,
        }
    """
    prev_gray = None
    samples = []

    try:
        for pts_sec, frame in iter_frames_by_pts(
            video_path, start=start, end=end, sample_step=sample_step
        ):
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if resize_width and gray.shape[1] > resize_width:
                target_h = max(1, int(gray.shape[0] * resize_width / gray.shape[1]))
                gray = cv2.resize(gray, (resize_width, target_h), interpolation=cv2.INTER_AREA)

            if prev_gray is not None:
                score, mae = compute_ssim_mae(prev_gray, gray)
                samples.append({
                    "time": round(pts_sec, 3),
                    "ssim": round(score, 4),
                    "mae": round(mae, 4),
                })
            prev_gray = gray
    except ValueError as exc:
        return {
            "samples": [],
            "drops": [],
            "mean": 0.0,
            "mean_mae": 0.0,
            "near_dup_ratio": 0.0,
            "error": str(exc),
        }

    return summarize_ssim_samples(samples)