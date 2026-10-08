"""ssim_diff：SSIM 结构相似度比对，用于根因验证。"""
import cv2
from skimage.metrics import structural_similarity as ssim

def ssim_diff(video_path: str, start: float, end: float) -> dict:
    """计算指定时间段内相邻帧的 SSIM，找结构断裂点。

    Returns:
        {"samples": [{"time": float, "ssim": float}, ...],
         "drops": [{"time": float, "ssim": float}, ...]}
    """
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        cap.release()
        return {"samples": [], "drops": [], "error": "无法读取帧率"}

    start_frame = int(start * fps)
    end_frame = int(end * fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    prev_gray = None
    samples = []
    frame_idx = start_frame

    while frame_idx <= end_frame:
        ret, frame = cap.read()
        if not ret:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if prev_gray is not None:
            score = float(ssim(prev_gray, gray))
            samples.append({
                "time": round(frame_idx / fps, 3),
                "ssim": round(score, 4),
            })
        prev_gray = gray
        frame_idx += 1

    cap.release()

    # 新逻辑：相对突变——找出显著低于局部均值的点
    drops = []
    if len(samples) >= 5:
        ssim_vals = [s["ssim"] for s in samples]
        mean_val = sum(ssim_vals) / len(ssim_vals)
        std_val = (sum((v - mean_val) ** 2 for v in ssim_vals) / len(ssim_vals)) ** 0.5

        if std_val > 0:
            for s in samples:
                # 低于均值 1.5 倍标准差，视为显著突变
                if s["ssim"] < mean_val - 1.5 * std_val:
                    drops.append(s)

    mean_val = sum(s["ssim"] for s in samples) / len(samples) if samples else 0.0
    return {
        "samples": samples,
        "drops": drops,
        "mean": round(mean_val, 4),
    }