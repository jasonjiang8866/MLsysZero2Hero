"""Recompute 2026-12-15 MiniMind evidence without CUDA or networking.
Trace schema and bucket semantics follow FAAnyCard examples/minimind_trace.py (MIT, JYC 2026).
"""

import argparse
import hashlib
import json
import math
import tarfile
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from solution import (
    block_deltas,
    by_order,
    equivalent_share,
    interval_union,
    kernel_reduction,
    paired,
)

ROOT = Path(__file__).resolve().parent
REPORT = ROOT / "data/minimind-20261215-report.json"
COUNTS = ROOT / "data/kernel-start-counts.json"
COUNTS_SHA = "ce298abdbd1c13e66f521c1a7420d3817704f612a320931dd9fb0d702c8da7c4"
GPU_UUID = "2349605e-3176-31c5-6961-18cb5d516508"
BINS = 100
REPORT_SHA = "c89cb4ff955fe8cc853378f546a5ac40157991e936aeeb0a506bc5287fb345e9"
ARCHIVE_SHA = "d7c4e22d2451a26ddb6159dd83f0b2f370b7666df242057545d69739be8fb788"
MODES = {"prefill": ("eager", "static_eager", "graph"), "rmsnorm": ("eager", "graph")}
ARMS = ("native", "triton")
PRIORITY = ("launch", "sync", "other_cuda", "aten", "python", "unattributed")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def close_tree(a, b, path="root"):
    """Compare exact structure; tolerate only floating-point rounding noise."""
    if isinstance(a, dict) and isinstance(b, dict):
        require(a.keys() == b.keys(), f"{path}: keys mismatch")
        for key in a:
            close_tree(a[key], b[key], f"{path}.{key}")
    elif type(a) is float or type(b) is float:
        require(
            type(a) in (int, float)
            and type(b) in (int, float)
            and math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-8),
            f"{path}: numeric mismatch {a} != {b}",
        )
    else:
        require(a == b, f"{path}: {a!r} != {b!r}")


def timing_summary(row, tokens=None):
    arrays = [row[x]["samples_ms"] for x in ARMS]
    require(all(len(x) == 30 for x in arrays), "Expected 30 original pairs")
    result = paired(*arrays, tokens=tokens)
    for arm, arr in zip(ARMS, arrays, strict=True):
        m = median(arr)
        stats = dict(
            latency_ms=m, mad_ms=median(abs(x - m) for x in arr), min_ms=min(arr), max_ms=max(arr)
        )
        if tokens is not None:
            stats["tokens_per_second"] = 1000 * tokens / m
        close_tree(stats, {k: v for k, v in row[arm].items() if k != "samples_ms"}, arm)
    close_tree(result["speedup"], row["speedup"], "speedup")
    close_tree(result["latency_change_pct"], row["latency_change_pct"], "latency change")
    if tokens is not None:
        close_tree(
            result["throughput_gain_pct"], row["tokens_per_second_change_pct"], "throughput change"
        )
    return result


def classify(event):
    cat, name = event.get("cat"), event.get("name", "")
    if cat in ("cuda_runtime", "cuda_driver"):
        if any(x in name for x in ("GraphLaunch", "LaunchKernel", "LaunchCooperativeKernel")):
            return "launch"
        if "Synchronize" in name:
            return "sync"
        return "other_cuda"
    if cat == "cpu_op":
        return "aten"
    if cat == "python_function":
        return "python"
    return None


def trace_summary(trace, label, window_us=None):
    """Sweep host ranges once by priority; merge GPU kernel intervals independently."""
    events = [e for e in trace["traceEvents"] if e.get("ph") == "X"]
    marks = [e for e in events if e.get("cat") == "user_annotation" and e.get("name") == label]
    require(len(marks) == 1, "Missing/duplicate submission marker")
    marker = marks[0]
    start, end = marker["ts"], marker["ts"] + marker["dur"]
    require(math.isfinite(start) and math.isfinite(end) and end > start, "Invalid host marker")
    changes = defaultdict(Counter)
    changes[start]["unattributed"] += 1
    changes[end]["unattributed"] -= 1
    launches = Counter()
    scalar = frames = 0
    for e in events:
        if (e["pid"], e["tid"]) != (marker["pid"], marker["tid"]):
            continue
        a, b = max(start, e["ts"]), min(end, e["ts"] + e["dur"])
        if b <= a:
            continue
        bucket = classify(e)
        if bucket is None:
            continue
        changes[a][bucket] += 1
        changes[b][bucket] -= 1
        if bucket == "launch":
            launches[e["name"]] += 1
        if bucket == "aten":
            scalar += e["name"] == "aten::_local_scalar_dense"
        if bucket == "python":
            frames += 1
    require(frames > 0 and bool(launches), "Missing Python frames or launch events")
    active = Counter()
    totals = dict.fromkeys(PRIORITY, 0.0)
    last = start
    for timestamp, deltas in sorted(changes.items()):
        if timestamp > last:
            owner = next(k for k in PRIORITY if active[k] > 0)
            totals[owner] += timestamp - last
        active.update(deltas)
        last = timestamp
    close_tree(sum(totals.values()), end - start, "exclusive host sum")
    kernels = sorted((e for e in events if e.get("cat") == "kernel"), key=lambda e: e["ts"])
    require(
        bool(kernels) and all(math.isfinite(e["dur"]) and e["dur"] >= 0 for e in kernels),
        "Invalid/missing GPU kernels",
    )
    spans = interval_union([(k["ts"], k["ts"] + k["dur"]) for k in kernels])
    require(spans["busy_us"] > 0, "Missing measurable device time")
    norms = [k for k in kernels if "_rmsnorm" in k["name"]]
    host = dict(
        submission_us=end - start,
        exclusive_us=totals,
        launch_api_events=dict(launches),
        scalar_reads=scalar,
    )
    device = dict(
        kernels=len(kernels),
        kernel_sum_us=sum(k["dur"] for k in kernels),
        kernel_busy_us=spans["busy_us"],
        kernel_span_us=spans["span_us"],
        between_kernels_us=spans["gaps_us"],
        triton_rmsnorm_kernels=len(norms),
        triton_rmsnorm_sum_us=sum(k["dur"] for k in norms),
    )
    # Count starts relative to each arm's own first kernel on a shared time scale.
    # Keep only the counts. The two traces do not have synchronized origins.
    window = spans["span_us"] if window_us is None else window_us
    require(window >= spans["span_us"], "Short histogram window")
    counts = {"all": [0] * BINS, "fused": [0] * BINS}
    for kernel in kernels:
        offset = kernel["ts"] - kernels[0]["ts"]
        index = min(BINS - 1, int(BINS * offset / window))
        counts["all"][index] += 1
        counts["fused"][index] += int("_rmsnorm" in kernel["name"])
    return dict(host=host, device=device), counts


def check_counts(counts, device):
    """Check the two histogram totals independently against the public record."""
    total, fused = counts["all"], counts["fused"]
    require(
        len(total) == len(fused) == BINS
        and all(type(n) is int and n >= 0 for n in total + fused)
        and all(f <= n for f, n in zip(fused, total, strict=True))
        and sum(total) == device["kernels"]
        and sum(fused) == device["triton_rmsnorm_kernels"],
        "Inconsistent kernel counts",
    )


def audit_archive(path, expected):
    """Verify optional local originals in memory. Never extract member paths to disk."""
    require(digest(Path(path).read_bytes()) == ARCHIVE_SHA, "Trace archive digest mismatch")
    pending = expected.copy()
    with tarfile.open(path, "r:gz") as archive:
        for member in archive:
            require(
                member.name in pending and member.isfile() and 0 < member.size <= 32 << 20,
                "Unexpected/duplicate/oversized trace member",
            )
            saved, window, counts = pending.pop(member.name)
            raw = archive.extractfile(member).read()
            require(digest(raw) == saved["sha256"], f"{member.name}: trace digest mismatch")
            summary, actual = trace_summary(
                json.loads(raw), member.name.removesuffix(".json"), window
            )
            close_tree(summary, {k: saved[k] for k in ("host", "device")}, member.name)
            close_tree(actual, counts, member.name)
    require(not pending, "Incomplete trace archive")


def validate_run(report):
    """Check the recorded acceptance results. This CPU lab never evaluates model logits."""
    require(report["hardware"]["uuid"] == GPU_UUID, "Unexpected physical GPU")
    require(report["passed"] is True and report["cuda_status"] == "passed", "Source run failed")
    require(
        report["batch"] == 1
        and report["replaced_norms"] == 16
        and report["dtype"] in ("float16", "torch.float16", "fp16")
        and report["input_seed"] == 42
        and report["logits_to_keep"] == 0
        and not report["use_cache"],
        "Unexpected workload",
    )
    require(
        report["protocol"]["repeats_per_arm"] == 30
        and report["protocol"]["warmup_per_arm"] == 10
        and report["protocol"]["op_calls_per_sample"] == 32,
        "Unexpected sampling protocol",
    )
    diag = report["diagnostics"]
    require(diag["protocol"]["profiler"] == "separate pass", "Profiler timing is not wall timing")
    for s in ("127", "128", "512"):
        comparison = report["correctness"][s]
        require(
            comparison["passed"]
            and comparison["logits"]["passed"]
            and comparison["logits_shape"] == [1, int(s), 6400]
            and len(comparison["layers"]) == 16
            and all(row["passed"] for row in comparison["layers"].values())
            and comparison["calls_by_layer"] == dict.fromkeys(comparison["layers"], 1),
            f"S={s}: failed native vs Triton checks",
        )
        checks = diag["checks"][s]
        require(
            checks["passed"] and len(checks["against_same_arm_eager"]) == 6,
            "Missing correctness checks",
        )
        require(
            all(
                v["passed"] and v["max_abs"] == 0 and v["mean_abs"] == 0
                for v in checks["against_same_arm_eager"].values()
            ),
            "Static/replay correctness failed",
        )
        calls = checks["triton_calls_at_capture"]
        require(
            len(calls["prefill"]) == 16
            and all(x == 1 for x in calls["prefill"].values())
            and sum(calls["rmsnorm"].values()) == 32,
            "Unexpected captured norm calls",
        )


def analyze(report_path=REPORT, archive_path=None):
    report = json.loads(Path(report_path).read_bytes())
    require(
        digest(json.dumps(report, sort_keys=True).encode()) == REPORT_SHA, "Report digest mismatch"
    )
    validate_run(report)
    histograms = json.loads(COUNTS.read_bytes())
    require(
        digest(json.dumps(histograms, sort_keys=True).encode()) == COUNTS_SHA,
        "Histogram digest mismatch",
    )
    diag = report["diagnostics"]
    require(
        set(diag["measurements"]) == set(report["timings"]) == {"128", "512"},
        "Unexpected timed sequence lengths",
    )
    results = {}
    expected = {}
    inventory = []
    for s in ("128", "512"):
        work = diag["measurements"][s]
        require(set(work) == set(MODES), "Unexpected workload matrix")
        results[s] = {}
        for w, modes in MODES.items():
            require(set(work[w]) == set(modes), "Unexpected mode matrix")
            results[s][w] = {}
            for mode in modes:
                row = work[w][mode]
                units = 1 if w == "prefill" else 32
                require(
                    row["units_per_sample"] == units
                    and row["submissions_per_sample"] == (1 if mode == "graph" else units),
                    "Sample unit mismatch",
                )
                wall = report["timings"][s][w] if mode == "eager" else row["wall"]
                p = timing_summary(wall, int(s) if w == "prefill" else None)
                orders = by_order(p["deltas_us"])
                blocks = block_deltas(p["deltas_us"])
                close_tree(
                    {k: {a: b for a, b in v.items() if a != "ties"} for k, v in orders.items()},
                    row["wall_order"],
                    "original order",
                )
                results[s][w][mode] = entry = dict(
                    wall=p,
                    order=orders,
                    blocks_us=blocks,
                    units=units,
                    samples_ms={a: wall[a]["samples_ms"] for a in ARMS},
                    host_submit=timing_summary(row["host_submit"]),
                    stream_span=timing_summary(row["stream_span"]),
                    traces={},
                )
                window = max(t["device"]["kernel_span_us"] for t in row["traces"].values())
                for arm in ARMS:
                    name = f"s{s}-{w}-{mode}-{arm}.json"
                    saved = row["traces"][arm]
                    require(saved["file"] == name, "Unexpected trace identity")
                    counts = histograms[name]
                    check_counts(counts, saved["device"])
                    expected[name] = (saved, window, counts)
                    h, d = saved["host"], saved["device"]
                    close_tree(sum(h["exclusive_us"].values()), h["submission_us"], "host buckets")
                    close_tree(
                        d["kernel_busy_us"] + d["between_kernels_us"], d["kernel_span_us"], "span"
                    )
                    launches = h["launch_api_events"]
                    if mode == "graph":
                        require(launches == {"cudaGraphLaunch": 1}, "Unexpected graph launches")
                    else:
                        require(not any("GraphLaunch" in k for k in launches), "Unexpected replay")
                    norms = 16 if w == "prefill" else 32
                    require(
                        d["triton_rmsnorm_kernels"] == (norms if arm == "triton" else 0),
                        "Triton norm count mismatch",
                    )
                    require(
                        h["scalar_reads"] == int(w == "prefill" and mode == "eager"),
                        "Scalar read mismatch",
                    )
                    entry["traces"][arm] = dict(saved, counts=counts)
                    inventory.append(
                        dict(
                            file=name,
                            sha256=saved["sha256"],
                            units=units,
                            kernels=d["kernels"],
                            host_launches=sum(launches.values()),
                            scalar_reads=h["scalar_reads"],
                        )
                    )
    require(len(expected) == 20 and expected.keys() == histograms.keys(), "Incomplete trace matrix")
    if archive_path is not None:
        audit_archive(archive_path, expected)
    for work in results.values():
        for w, modes in work.items():
            for entry in modes.values():
                n, t = [entry["traces"][a]["device"]["kernels"] for a in ARMS]
                entry["kernels_removed_per_unit"] = kernel_reduction(n, t, entry["units"])
                require(
                    entry["kernels_removed_per_unit"] == (112 if w == "prefill" else 7),
                    "Kernel reduction mismatch",
                )
        for mode in ("eager", "graph"):
            full = work["prefill"][mode]
            local = work["rmsnorm"][mode]
            full["fitted_share"] = equivalent_share(
                full["wall"]["speedup"], local["wall"]["speedup"]
            )
    return dict(
        run_id="49439121855",
        report_sha256=REPORT_SHA,
        archive_sha256=ARCHIVE_SHA,
        device=report["hardware"]["name"],
        raw_archive_checked=archive_path is not None,
        revision=report["faanycard_revision"],
        results=results,
        inventory=sorted(inventory, key=lambda x: x["file"]),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Also replay the original minimind.tar.gz")
    args = parser.parse_args()
    data = analyze(archive_path=args.archive)
    for s, work in data["results"].items():
        for w, modes in work.items():
            for m, row in modes.items():
                p = row["wall"]
                print(
                    f"S={s} {w:7} {m:12} {p['native_ms'] * 1000:9.3f} -> "
                    f"{p['triton_ms'] * 1000:9.3f} us, {p['speedup']:.5f}x, "
                    f"kernel reduction/unit {row['kernels_removed_per_unit']:g}"
                )
    print("PASS: 300 wall pairs, 300 diagnostic pairs, 20 trace summaries and histograms")
    if data["raw_archive_checked"]:
        print("PASS: archive digest, all 20 raw file digests, summaries and histograms")
    else:
        print("Summary mode. Supply --archive to verify the original trace files locally.")
