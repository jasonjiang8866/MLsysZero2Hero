"""Rebuild offline HTML, JSON and CSV from the public record and aggregate counts."""

import argparse
import csv
import json
from pathlib import Path

from audit import analyze

ROOT = Path(__file__).resolve().parent


DEFAULT_OUT = ROOT.parents[3] / "out/e02-minimind-graph"
GUIDE = "E02-CUDA-Graph-Lab.html"


def build(out=DEFAULT_OUT):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    d = analyze()
    payload = json.dumps(d, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    template = (ROOT / "guide.html.in").read_text(encoding="utf-8")
    assert template.count("__EVIDENCE_JSON__") == 1
    (out / GUIDE).write_text(template.replace("__EVIDENCE_JSON__", payload), encoding="utf-8")
    # Keep the per-bin arrays in the interactive guide and the source fixture only.
    for work in d["results"].values():
        for modes in work.values():
            for row in modes.values():
                for t in row["traces"].values():
                    t.pop("counts")
    (out / "results.json").write_text(json.dumps(d, indent=2) + "\n")
    with (out / "trace_inventory.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(d["inventory"][0]))
        writer.writeheader()
        writer.writerows(d["inventory"])
    with (out / "pairs.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "run_id",
                "S",
                "workload",
                "mode",
                "pass",
                "pair_index",
                "order",
                "native_ms",
                "triton_ms",
                "native_minus_triton_us",
            ]
        )
        for s, work in d["results"].items():
            for workload, modes in work.items():
                for mode, row in modes.items():
                    for i, (n, t) in enumerate(
                        zip(row["samples_ms"]["native"], row["samples_ms"]["triton"], strict=True)
                    ):
                        writer.writerow(
                            [
                                d["run_id"],
                                s,
                                workload,
                                mode,
                                "wall",
                                i,
                                "AB" if i % 2 == 0 else "BA",
                                n,
                                t,
                                (n - t) * 1000,
                            ]
                        )
    print(f"Built {out / GUIDE}, results.json, pairs.csv and trace_inventory.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    build(parser.parse_args().out)
