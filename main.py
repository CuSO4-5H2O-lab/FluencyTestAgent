"""Video Agent 入口：支持单文件检测、目录批量扫描、--no-llm 纯离线模式与 JSON 报告导出。"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import sys
import time
from pathlib import Path
from dotenv import load_dotenv
load_dotenv()
from agent.graph import build_graph

VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi"}


def _collect_videos(target: str) -> list[Path]:
    p = Path(target)
    if p.is_file():
        return [p]
    if p.is_dir():
        return sorted(
            f for f in p.iterdir()
            if f.is_file() and f.suffix.lower() in VIDEO_EXTS
        )
    return []


def _run_one(
    graph,
    video_path: str,
    baseline_video: str | None,
    expected_fps: float | None,
    skip_llm: bool,
) -> dict:
    initial_state = {
        "video_path": video_path,
        "baseline_video": baseline_video,
        "expected_fps": expected_fps,
        "skip_llm": skip_llm,
        "metadata": None,
        "frame_drops": None,
        "stutter": None,
        "freeze": None,
        "progressive_stutter": None,
        "optical_flow": None,
        "reasoning": None,
        "iteration": 0,
        "report": None,
        "summary": None,
        "ssim_screening": None,
        "ssim_refine": None,
    }
    return graph.invoke(initial_state)


def main():
    parser = argparse.ArgumentParser(description="内窥镜离线视频卡顿/冻结检测工具")
    parser.add_argument("target", help="待检测视频文件路径，或包含多个视频的目录路径")
    parser.add_argument(
        "--baseline",
        dest="baseline_video",
        default=None,
        help="可选：正常基线视频路径，用于自适应标定 PTS 容差与推断期望帧率",
    )
    parser.add_argument(
        "--expected-fps",
        dest="expected_fps",
        type=float,
        default=None,
        help="可选：设备标称期望帧率（如 30 或 60），用于全局低帧率校验",
    )
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="跳过 LLM 推理，仅输出客观检测结果与判定结论（适合批量快速扫描）",
    )
    parser.add_argument(
        "--json-out",
        dest="json_out",
        default=None,
        help="可选：将结构化检测结果导出为 JSON 文件路径",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="批量目录扫描时的并发线程数（默认 1）",
    )
    parser.add_argument(
        "--summary-only",
        action="store_true",
        help="批量扫描时仅输出汇总表与异常项，省略每支视频的完整文本报告",
    )
    args = parser.parse_args()

    videos = _collect_videos(args.target)
    if not videos:
        print(f"未找到可检测的视频文件: {args.target}")
        sys.exit(1)

    t_start = time.perf_counter()
    results_by_path: dict[str, dict] = {}
    workers = max(1, args.workers)
    if workers == 1 or len(videos) == 1:
        graph = build_graph()
        for video in videos:
            results_by_path[str(video)] = _run_one(
                graph=graph,
                video_path=str(video),
                baseline_video=args.baseline_video,
                expected_fps=args.expected_fps,
                skip_llm=args.no_llm,
            )
    else:
        def _worker(v_path: str) -> dict:
            return _run_one(
                graph=build_graph(),
                video_path=v_path,
                baseline_video=args.baseline_video,
                expected_fps=args.expected_fps,
                skip_llm=args.no_llm,
            )

        with ThreadPoolExecutor(max_workers=workers) as pool:
            fut_map = {pool.submit(_worker, str(v)): str(v) for v in videos}
            for fut in as_completed(fut_map):
                results_by_path[fut_map[fut]] = fut.result()

    elapsed_wall = round(time.perf_counter() - t_start, 2)
    summaries = []
    for idx, video in enumerate(videos):
        result = results_by_path[str(video)]
        if not args.summary_only:
            if idx > 0:
                print("")
            print(result["report"])
        summaries.append(result["summary"])

    if len(summaries) > 1:
        verdict_counts = {
            "PASS": sum(1 for s in summaries if s["verdict"] == "PASS"),
            "REVIEW": sum(1 for s in summaries if s["verdict"] == "REVIEW"),
            "FAIL": sum(1 for s in summaries if s["verdict"] == "FAIL"),
            "INCONCLUSIVE": sum(1 for s in summaries if s["verdict"] == "INCONCLUSIVE"),
        }
        print("\n=== 批量扫描汇总 ===")
        print(
            f"共检测 {len(summaries)} 个视频（耗时 {elapsed_wall}s, workers={workers}） | "
            f"PASS: {verdict_counts['PASS']} | "
            f"REVIEW: {verdict_counts['REVIEW']} | "
            f"FAIL: {verdict_counts['FAIL']} | "
            f"INCONCLUSIVE: {verdict_counts['INCONCLUSIVE']}"
        )
        for s in summaries:
            if args.summary_only and s["verdict"] == "PASS":
                continue
            err_note = f", 错误数: {len(s.get('errors', []))}" if s.get("errors") else ""
            print(f"  - [{s['verdict']}] {s['video_path']} (问题数: {len(s['problems'])}{err_note})")

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = summaries[0] if len(summaries) == 1 else {
            "total": len(summaries),
            "elapsed_wall_sec": elapsed_wall,
            "verdict_counts": verdict_counts,
            "results": summaries,
        }
        out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n结构化报告已导出至: {out_path}")


if __name__ == "__main__":
    main()