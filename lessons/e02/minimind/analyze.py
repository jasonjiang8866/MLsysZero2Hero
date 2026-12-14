"""Rebuild the two independent CPU analyses and the bilingual field guide."""

import argparse
import csv
import json
from math import isclose
from pathlib import Path
from statistics import median

import evidence as ev
import solution as ref


def close(got, recorded, name):
    ev.require(isclose(got, recorded, abs_tol=1e-9, rel_tol=1e-10), f"{name}: {got} vs {recorded}")


def compare(a, b, impl):
    stats = impl.paired(a, b)
    stats["orders"] = impl.by_order(stats["delta"])
    return stats


def mini_analysis(report, impl=ref):
    results = {}
    for s, timed in report["timings"].items():
        result = {}
        for section in ("rmsnorm", "prefill"):
            a, b = ev.mini_arms(report, s, section)
            stats = compare(a, b, impl)
            recorded = timed[section]
            close(stats["speedup"], recorded["speedup"], "MiniMind speedup")
            close(stats["latency_pct"], recorded["latency_change_pct"], "latency %")
            for arm, role in (("native", "a"), ("triton", "b")):
                close(stats[role + "50"], 1000 * recorded[arm]["latency_ms"], arm + " p50")
                close(stats["mad_" + role], 1000 * recorded[arm]["mad_ms"], arm + " MAD")
                if section == "prefill":
                    tps = report["batch"] * int(s) * 1e6 / stats[role + "50"]
                    close(tps, recorded[arm]["tokens_per_second"], arm + " throughput")
                    stats[role + "_tps"] = tps
            if section == "prefill":
                close(stats["gain_pct"], recorded["tokens_per_second_change_pct"], "gain %")
                blocks = impl.block_deltas(stats["delta"])
                stats.update(
                    blocks=blocks, block50=median(blocks), block_wins=sum(x > 0 for x in blocks)
                )
            result[section] = stats
        result["scenario"] = impl.scenarios(
            result["rmsnorm"], result["prefill"], report["replaced_norms"]
        )
        results[s] = result
    return results


def e02_analysis(cases, traces, impl=ref):
    results = {}
    for c in cases:
        case = ev.case_id(c)
        methods = c["methods"]
        stats = compare(*(methods[arm]["samples_us"] for arm in ev.METHODS), impl)
        stats["methods"] = {}
        for role, arm in zip(("a", "b"), ev.METHODS, strict=True):
            m = methods[arm]
            close(stats[role + "50"], m["median_us"], case + " " + arm)
            events = impl.kernels(traces[m["trace"]])
            ev.require(len(events) == m["kernels"], "kernel count mismatch " + m["trace"])
            # Positions refer to this trace only. Do not compare its duration with timed calls.
            copy_pos = [i for i, e in enumerate(events, start=1) if "copy_kernel" in e["name"]]
            stats["methods"][arm] = dict(
                trace=m["trace"],
                sha256=m["trace_sha256"],
                count=len(events),
                copies=copy_pos,
                max_abs=m["max_abs_error"],
                max_tolerance_ratio=m["max_tolerance_ratio"],
            )
        results[case] = stats
    return results


def csv_file(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        out = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def pair_rows(meta, xname, yname, a, b, stats):
    for i, (x, y, d) in enumerate(zip(a, b, stats["delta"], strict=True)):
        yield {
            **meta,
            "pair_zero_based": i,
            "order": "AB" if i % 2 == 0 else "BA",
            xname: format(x, ".12f"),
            yname: format(y, ".12f"),
            "A_minus_B_us": format(d, ".12f"),
            "B_wins": int(d > 0),
        }


def export_tables(out, r, cases, mini, e02):
    rows = []
    for s in mini:
        for section in ("rmsnorm", "prefill"):
            a, b = ev.mini_arms(r, s, section)
            rows.extend(
                pair_rows(
                    dict(S=s, scope=section, calls_per_sample=32 if section == "rmsnorm" else 1),
                    "native_us",
                    "triton_us",
                    a,
                    b,
                    mini[s][section],
                )
            )
    csv_file(out / "minimind_pairs.csv", rows)
    rows, inventory, comparison = [], [], []
    for c in cases:
        case = ev.case_id(c)
        stats = e02[case]
        a, b = (c["methods"][arm]["samples_us"] for arm in ev.METHODS)
        rows.extend(
            pair_rows(dict(case=case, calls_per_sample=20), "eager_us", "fused_us", a, b, stats)
        )
        for arm, m in stats["methods"].items():
            inventory.append(
                dict(
                    case=case,
                    method=arm,
                    trace=m["trace"],
                    kernels=m["count"],
                    copy_positions_1_based=" ".join(map(str, m["copies"])),
                    sha256=m["sha256"],
                )
            )
        comparison.append(
            dict(
                case=case,
                dtype=c["dtype"],
                rows=c["shape"][0],
                width=c["shape"][1],
                column_stride=c["strides"][1],
                eager_us=stats["a50"],
                fused_us=stats["b50"],
                speedup=stats["speedup"],
                median_paired_us=stats["paired50"],
                fused_wins=stats["wins"],
                eager_kernels=stats["methods"]["eager"]["count"],
                fused_kernels=stats["methods"]["fused"]["count"],
                eager_max_abs=stats["methods"]["eager"]["max_abs"],
                fused_max_abs=stats["methods"]["fused"]["max_abs"],
            )
        )
    csv_file(out / "e02_pairs.csv", rows)
    csv_file(out / "trace_inventory.csv", inventory)
    csv_file(out / "e02_cases.csv", comparison)
    full = {
        "units": "time in us per call, gain_pct is fixed-work throughput change in percent",
        "minimind_native_vs_triton": mini,
        "e02_eager_vs_fused": e02,
    }
    (out / "results.json").write_text(
        json.dumps(full, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def build(out, impl=ref):
    report = ev.load_mini()
    cases, traces = ev.load_e02()
    mini = mini_analysis(report, impl)
    e02 = e02_analysis(cases, traces, impl)
    out.mkdir(parents=True, exist_ok=True)
    export_tables(out, report, cases, mini, e02)
    from figures import draw
    from lesson import render

    draw(out, mini, e02, impl.amdahl)
    render(out, mini, e02)
    return mini, e02


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ev.REPO / "out" / "e02-minimind")
    parser.add_argument(
        "--student", action="store_true", help="run exercise.py instead of solution.py"
    )
    args = parser.parse_args()
    if args.student:
        import exercise as impl
    else:
        impl = ref
    mini, e02 = build(args.out, impl)
    print("MiniMind | same B=1 | native vs Triton")
    for s, result in mini.items():
        op, p, sc = (result[k] for k in ("rmsnorm", "prefill", "scenario"))
        print(
            f"S={s}: op {op['latency_pct']:.3f}% | prefill {p['gain_pct']:+.4f}% tok/s | "
            f"p50 gap {p['gap']:+.3f} us | paired median {p['paired50']:+.4f} us"
        )
        for order, group in p["orders"].items():
            print(
                f"  {order}: {group['wins']}/{group['n']} wins, median {group['paired50']:+.3f} us"
            )
        print(
            f"  hypothetical 16x extrapolation {sc['naive_us']:.3f} us | "
            f"equivalent f {100 * sc['equivalent_f']:.4f}% (scenario only)"
        )
    print("E02 | eager vs fused | CUDA events, us/call | separate trace counts")
    for key, st in e02.items():
        a, b = (st["methods"][arm]["count"] for arm in ev.METHODS)
        print(f"{key:22} {st['a50']:.4f} -> {st['b50']:.4f} | {st['speedup']:.3f}x | {a} -> {b}")
    print("Verified 120 MiniMind pairs, 70 E02 pairs and 20 traces.")
