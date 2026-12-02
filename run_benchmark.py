"""全量真值基准回归脚本：自动按帧率分组跑完基准集，校验真值并输出指标与耗时对比。"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import sys
import time

from dotenv import load_dotenv

load_dotenv()

from agent.graph import build_graph


def _run_one_case(case: dict, skip_llm: bool = True) -> dict:
    t0 = time.perf_counter()
    graph = build_graph()
    result = graph.invoke({
        "video_path": case["video_path"],
        "baseline_video": case.get("baseline_video"),
        "expected_fps": case.get("expected_fps"),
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
    })
    elapsed = round(time.perf_counter() - t0, 2)
    summary = dict(result["summary"])
    summary["group"] = case.get("group")
    summary["baseline_video"] = case.get("baseline_video")
    summary["elapsed_sec"] = elapsed
    return summary


def _check_expected_issues(summary: dict, expected_issues: list[str]) -> list[str]:
    counts = summary.get("counts") or {}
    errors = summary.get("errors") or []
    missing = []
    for key in expected_issues:
        if key == "errors":
            if not errors:
                missing.append("errors")
        elif key == "global_low_fps":
            if not counts.get("global_low_fps"):
                missing.append("global_low_fps")
        else:
            if not (counts.get(key, 0) > 0):
                missing.append(key)
    return missing


def _compute_metrics(evaluations: list[dict]) -> dict:
    total = len(evaluations)
    exact_matches = sum(1 for e in evaluations if e["verdict_match"] and not e["missing_issues"])

    # 二分类缺陷检出指标（针对可有效分析且非 REVIEW 的正负样本：FAIL=正例，PASS=负例）
    tp = sum(1 for e in evaluations if e["expected_verdict"] == "FAIL" and e["actual_verdict"] == "FAIL")
    fn = sum(1 for e in evaluations if e["expected_verdict"] == "FAIL" and e["actual_verdict"] != "FAIL")
    fp = sum(1 for e in evaluations if e["expected_verdict"] == "PASS" and e["actual_verdict"] == "FAIL")
    tn = sum(1 for e in evaluations if e["expected_verdict"] == "PASS" and e["actual_verdict"] == "PASS")

    precision = round(tp / (tp + fp), 4) if (tp + fp) else 1.0
    recall = round(tp / (tp + fn), 4) if (tp + fn) else 1.0
    f1 = round(2 * precision * recall / (precision + recall), 4) if (precision + recall) else 0.0
    fpr = round(fp / (fp + tn), 4) if (fp + tn) else 0.0

    return {
        "total": total,
        "exact_matches": exact_matches,
        "exact_accuracy": round(exact_matches / total, 4) if total else 0.0,
        "defect_tp": tp,
        "defect_fp": fp,
        "defect_fn": fn,
        "defect_tn": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "false_positive_rate": fpr,
    }


def main():
    parser = argparse.ArgumentParser(description="全量真值基准回归与耗时对比工具")
    parser.add_argument("--manifest", default="benchmark_manifest.json", help="真值基准清单路径")
    parser.add_argument("--workers", type=int, default=4, help="并发检测线程数（默认 4）")
    parser.add_argument("--quick", action="store_true", help="跳过标记为 slow_4k 的 GB 级 4K 长片做快速回归")
    parser.add_argument("--with-llm", action="store_true", help="启用 LLM 推理（默认纯离线 --no-llm）")
    parser.add_argument(
        "--baseline-report",
        default="full_test_report_baseline.json",
        help="可选：优化前报告路径，用于输出耗时加速比对比",
    )
    parser.add_argument("--json-out", default="full_test_report.json", help="结果 JSON 导出路径")
    args = parser.parse_args()

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    cases = manifest["cases"]
    if args.quick:
        cases = [c for c in cases if not c.get("slow_4k")]

    baseline_map: dict[str, float] = {}
    baseline_wall: float | None = None
    bp = Path(args.baseline_report) if args.baseline_report else None
    if bp and bp.exists():
        bdata = json.loads(bp.read_text(encoding="utf-8"))
        baseline_wall = bdata.get("total_wall_sec")
        for r in bdata.get("results", []):
            baseline_map[r["video_path"]] = r.get("elapsed_sec")

    t_wall_start = time.perf_counter()
    results_by_path: dict[str, dict] = {}
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        future_map = {pool.submit(_run_one_case, c, not args.with_llm): c for c in cases}
        for fut in as_completed(future_map):
            case = future_map[fut]
            results_by_path[case["video_path"]] = fut.result()
    total_wall = round(time.perf_counter() - t_wall_start, 2)

    ordered_results = [results_by_path[c["video_path"]] for c in cases]
    evaluations = []
    verdict_counts: dict[str, int] = {}

    print(f"\n=== 全量基准回归结果（共 {len(cases)} 支视频，workers={args.workers}，墙钟 {total_wall}s）===")
    for case, res in zip(cases, ordered_results):
        actual = res["verdict"]
        expected = case["expected_verdict"]
        verdict_counts[actual] = verdict_counts.get(actual, 0) + 1
        missing = _check_expected_issues(res, case.get("expected_issues", []))
        ok = (actual == expected) and not missing
        status = "OK  " if ok else "FAIL"

        prev_t = baseline_map.get(case["video_path"])
        speed_note = f" (基线 {prev_t:.1f}s -> {prev_t / max(res['elapsed_sec'], 0.01):.1f}x)" if prev_t else ""
        flows = [w.get("flow_mean") for w in res.get("refine_windows", []) if w.get("flow_mean") is not None]
        flow_note = f" | flow={flows}" if flows else ""
        miss_note = f" | 缺失项={missing}" if missing else ""
        print(
            f"  [{status}] {case['video_path']:42s} "
            f"exp={expected:12s} act={actual:12s} "
            f"{res['elapsed_sec']:6.2f}s{speed_note}{flow_note}{miss_note}"
        )
        evaluations.append({
            "video_path": case["video_path"],
            "expected_verdict": expected,
            "actual_verdict": actual,
            "verdict_match": actual == expected,
            "missing_issues": missing,
            "elapsed_sec": res["elapsed_sec"],
            "baseline_elapsed_sec": prev_t,
        })

    metrics = _compute_metrics(evaluations)
    print("\n=== 汇总指标 ===")
    print(f"判定分布: {verdict_counts}")
    print(
        f"全量一致率: {metrics['exact_matches']}/{metrics['total']} ({metrics['exact_accuracy']*100:.1f}%) | "
        f"缺陷 Precision={metrics['precision']*100:.1f}%, Recall={metrics['recall']*100:.1f}%, "
        f"F1={metrics['f1']*100:.1f}%, FPR={metrics['false_positive_rate']*100:.1f}%"
    )
    if baseline_wall and not args.quick:
        print(f"总墙钟耗时: {baseline_wall:.2f}s -> {total_wall:.2f}s (提速 {baseline_wall / max(total_wall, 0.01):.2f}x)")

    payload = {
        "mode": "llm" if args.with_llm else "no-llm",
        "quick": args.quick,
        "workers": args.workers,
        "grouping": manifest.get("grouping", {}),
        "total": len(ordered_results),
        "total_wall_sec": total_wall,
        "baseline_wall_sec": baseline_wall if not args.quick else None,
        "verdict_counts": verdict_counts,
        "metrics": metrics,
        "evaluations": evaluations,
        "results": ordered_results,
    }
    if args.json_out:
        out_path = Path(args.json_out)
        out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"报告已写入: {out_path}")

    if metrics["exact_matches"] != metrics["total"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
