"""对比 CUSUM 和经验阈值的检测延迟与虚警。"""
from tools.frame_drop import _get_pts_list, detect_frame_drop
from tools.cusum_detect import cusum_detect, calibrate_h

# 1. 用正常视频标定 h
normal_pts = _get_pts_list("data/test1_30fps.mp4")
h = calibrate_h(normal_pts, target_arl0=10000, k=0.5)
print(f"标定门限 h = {h:.2f} (目标 ARL0=10000)")

# 2. 在异常视频上对比
for video in ["data/test1_gap.mp4", "data/test3_OoneFreeze_30fps.mp4"]:
    print(f"\n=== {video} ===")
    pts = _get_pts_list(video)

    # CUSUM
    cus = cusum_detect(pts, h=h, k=0.5)
    print(f"CUSUM: count={cus['count']}, alarms={cus['alarms'][:3]}")

    # 经验阈值
    emp = detect_frame_drop(video)
    print(f"经验阈值: count={emp['count']}, frames={emp['frames'][:3]}")