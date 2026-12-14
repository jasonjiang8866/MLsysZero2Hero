"""L13 • evidence replay and a synthetic fault matrix. All decisions are in memory."""

import argparse
import json
from itertools import product
from pathlib import Path

import evidence
import solution

# The two observed views map to "{}". Other inputs are synthetic contract probes.
MISSING = "missing"
LABELS = (
    "{}",
    "[]",
    MISSING,
    "null",
    "false",
    "0",
    "0.0",
    '""',
    '"[]"',
    '"{}"',
    '["volume"]',
    "[{}]",
    '{"network":[]}',
    '{"volume":"data"}',
    "true",
)
# Synthetic markers. Both views must match the same trusted allocation.
EXPECTED = {"id": "demo", "name": "lab", "owner": "course", "run": "17", "grant": "once"}


def view(label):
    return EXPECTED.copy() if label == MISSING else {**EXPECTED, "mounts": json.loads(label)}


def original(inventory, detail):
    return detail.get("mounts") == [] and not inventory.get("mounts")


def truthiness(inventory, detail):
    return not detail.get("mounts") and not inventory.get("mounts")


def decide(rule, rows, detail):
    """The mount rule only runs after the shared, simplified ownership gate."""
    if len(rows) != 1 or not isinstance(detail, dict):
        return False
    for row in (rows[0], detail):
        if not isinstance(row, dict) or any(row.get(k) != v for k, v in EXPECTED.items()):
            return False
    return rule(rows[0], detail)


def matrix(rule):
    return [[decide(rule, [view(i)], view(d)) for d in LABELS] for i in LABELS]


def expected(i, d):
    # Oracle over fixture labels, independent of Python's JSON truth values.
    return i in ("{}", "[]", MISSING) and d in ("{}", "[]")


def errors(grid):
    over = missed = 0
    for (i, row), (d, col) in product(enumerate(LABELS), repeat=2):
        actual = grid[i][d]
        over += actual and not expected(row, col)
        missed += not actual and expected(row, col)
    return {"unsafe_allows": over, "false_refusals": missed}


def estimate(data):
    return data["elapsed_s"] * (data["gpu_usd_h"] + data["disk_usd_h"]) / 3600


def report():
    data = evidence.load()
    policies = {"original": original, "truthiness": truthiness, "fixed": solution.mounts_ok}
    grids = {key: matrix(rule) for key, rule in policies.items()}
    return {
        "record": data,
        "cost": estimate(data),
        "labels": LABELS,
        "grids": grids,
        "scores": {key: errors(grid) for key, grid in grids.items()},
    }


def check_work():
    import exercise

    problems = []
    for left, right in product(LABELS, repeat=2):
        if exercise.mounts_ok(view(left), view(right)) is not expected(left, right):
            problems.append(f"A  inventory={left} detail={right} expected={expected(left, right)}")
    # A prior success cannot stand in for the latest observations.
    for length in range(6):
        for stream in product(("absent", "present", "unknown"), repeat=length):
            for count in (1, 2, 3, 8):
                answer = stream[-count:] == ("absent",) * count
                if exercise.confirmed(list(stream), count) is not answer:
                    problems.append(f"B  {stream} required={count} expected={answer}")
    if exercise.confirmed(["absent"] * 8, 8) is not True:
        problems.append("B  eight consecutive absences must count")
    for bad in (0, -1, True, 1.5):
        try:
            exercise.confirmed([], bad)
        except ValueError:
            continue
        problems.append(f"B  expected ValueError for {bad!r}")
    if problems:
        raise SystemExit("\n".join(problems[:5]) + f"\n{len(problems)} mismatches")
    print("A + B passed. All view pairs and observation checks match.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="grade exercise.py")
    mode.add_argument("--html", type=Path, help="write a standalone bilingual case")
    args = parser.parse_args()
    if args.check:
        try:
            check_work()
        except NotImplementedError:
            raise SystemExit("Finish both functions in exercise.py first.") from None
        return
    output = report()
    data = output["record"]
    print(f"FAAC {data['run']} | {data['measurements']['status']}")
    print(f"Cleanup {data['cleanup']} -> {data['independent']['status']}")
    print(f"Formal acceptance {data['accepted']} | grant closed {data['grant_closed']}")
    print(f"Billing bound {data['elapsed_s']:.3f} s | estimate USD {output['cost']:.6f}")
    print(f"Simulation only | {len(LABELS) ** 2} view pairs per rule | same trusted identity")
    for name, grid in output["grids"].items():
        print(f"{name:12} {{}} + {{}} => {str(grid[0][0]):5}  {output['scores'][name]}")
    if args.html:
        template = (evidence.HERE / "guide.html.in").read_text(encoding="utf-8")
        payload = json.dumps(output, separators=(",", ":")).replace("<", r"\u003c")
        args.html.parent.mkdir(parents=True, exist_ok=True)
        args.html.write_text(template.replace("__REPORT__", payload), encoding="utf-8")


if __name__ == "__main__":
    main()
