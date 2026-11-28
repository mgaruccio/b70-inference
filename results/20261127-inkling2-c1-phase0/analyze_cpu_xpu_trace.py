"""Analyze a bounded CPU+XPU Kineto trace in graph mode to quantify wall-time vs device-time gaps."""
import collections
import gzip
import json
import sys
from pathlib import Path


def load_events(path: Path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as f:
        return json.load(f)["traceEvents"]


def merge_intervals(intervals):
    if not intervals:
        return []
    intervals = sorted(intervals)
    merged = [list(intervals[0])]
    for s, e in intervals[1:]:
        if s <= merged[-1][1]:
            if e > merged[-1][1]:
                merged[-1][1] = e
        else:
            merged.append([s, e])
    return merged


def analyze(path: Path, n_iters: int = 4):
    events = load_events(path)
    gpu_events = []
    cpu_events = []
    cats = collections.Counter()
    for e in events:
        if e.get("ph") != "X":
            continue
        cat = (e.get("cat") or "").lower()
        cats[cat] += 1
        dur = e.get("dur", 0.0)
        ts = e.get("ts", 0.0)
        if cat in ("gpu_op", "kernel", "gpu_memcpy", "gpu_memset"):
            gpu_events.append((ts, ts + dur, dur, e.get("name", ""), cat))
        elif cat in ("cpu_op", "user_annotation", "python_function", "xpu_runtime", "sycl", "runtime"):
            cpu_events.append((ts, ts + dur, dur, e.get("name", ""), cat))

    if not gpu_events:
        print(f"No GPU events found in {path}. Categories: {dict(cats)}")
        return

    gpu_events.sort(key=lambda x: x[0])
    t_start = gpu_events[0][0]
    t_end = max(e[1] for e in gpu_events)
    total_span_us = t_end - t_start
    sum_kernel_us = sum(e[2] for e in gpu_events)
    merged = merge_intervals([(e[0], e[1]) for e in gpu_events])
    active_gpu_us = sum(e - s for s, e in merged)
    idle_gpu_us = total_span_us - active_gpu_us

    gaps = []
    for i in range(len(merged) - 1):
        g_start, g_end = merged[i][1], merged[i + 1][0]
        if g_end > g_start:
            gaps.append((g_end - g_start, g_start, g_end))
    gaps.sort(reverse=True)

    # Identify large inter-step gaps (>500 us) to measure step-to-step wall time accurately
    step_gaps = sorted([g for g in gaps if g[0] > 300.0], key=lambda x: x[1])

    # Inspect CPU events overlapping the largest GPU idle gaps
    gap_cpu_ops = collections.Counter()
    for g_dur, g_s, g_e in gaps[:20]:
        for c_s, c_e, c_dur, c_name, c_cat in cpu_events:
            overlap = min(g_e, c_e) - max(g_s, c_s)
            if overlap > 5.0 and c_cat in ("cpu_op", "xpu_runtime", "sycl", "runtime", "user_annotation"):
                gap_cpu_ops[(c_cat, c_name)] += overlap

    # Also summarize top CPU ops overall inside [t_start, t_end]
    cpu_totals = collections.defaultdict(lambda: [0, 0.0])
    for c_s, c_e, c_dur, c_name, c_cat in cpu_events:
        if c_e >= t_start and c_s <= t_end:
            cpu_totals[(c_cat, c_name)][0] += 1
            cpu_totals[(c_cat, c_name)][1] += c_dur

    summary = dict(
        trace=path.name,
        n_iters=n_iters,
        event_categories=dict(cats),
        gpu_event_count=len(gpu_events),
        total_span_ms=round(total_span_us / 1000.0, 3),
        span_per_iter_ms=round(total_span_us / 1000.0 / n_iters, 3),
        sum_kernel_ms=round(sum_kernel_us / 1000.0, 3),
        sum_kernel_per_iter_ms=round(sum_kernel_us / 1000.0 / n_iters, 3),
        active_gpu_ms=round(active_gpu_us / 1000.0, 3),
        active_gpu_per_iter_ms=round(active_gpu_us / 1000.0 / n_iters, 3),
        idle_gpu_ms=round(idle_gpu_us / 1000.0, 3),
        idle_gpu_per_iter_ms=round(idle_gpu_us / 1000.0 / n_iters, 3),
        gpu_utilization_pct=round(100.0 * active_gpu_us / total_span_us, 2),
        largest_gaps_us=[round(g[0], 1) for g in gaps[:20]],
        gaps_gt_300us_count=len(step_gaps),
        gaps_gt_300us_sum_ms=round(sum(g[0] for g in step_gaps) / 1000.0, 3),
        gaps_le_300us_sum_ms=round(sum(g[0] for g in gaps if g[0] <= 300.0) / 1000.0, 3),
        top_cpu_during_top20_gaps=[
            dict(cat=k[0], name=k[1][:100], overlap_us=round(v, 1))
            for k, v in gap_cpu_ops.most_common(15)
        ],
        top_cpu_ops=[
            dict(cat=k[0], name=k[1][:100], calls=v[0], total_ms=round(v[1] / 1000.0, 3))
            for k, v in sorted(cpu_totals.items(), key=lambda kv: -kv[1][1])[:20]
        ],
    )
    out_path = path.with_suffix("").with_suffix(".cpu_xpu_summary.json")
    out_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    analyze(Path(sys.argv[1]), n)
