"""Check the worksheet incrementally. The reference implementation supplies only the oracle."""

import argparse
from math import isclose

import evidence as ev
import solution as ref


def same(x, y):
    if isinstance(y, dict):
        return isinstance(x, dict) and x.keys() == y.keys() and all(same(x[k], y[k]) for k in y)
    if isinstance(y, list):
        return (
            isinstance(x, list)
            and len(x) == len(y)
            and all(same(i, j) for i, j in zip(x, y, strict=True))
        )
    if isinstance(y, (int, float)):
        return type(x) in (int, float) and isclose(x, y, abs_tol=1e-8, rel_tol=1e-9)
    return x == y


def examples():
    report = ev.load_mini()
    cases, traces = ev.load_e02()
    arms = [ev.mini_arms(report, s, k) for s in (128, 512) for k in ("rmsnorm", "prefill")]
    arms += [tuple(c["methods"][m]["samples_us"] for m in ev.METHODS) for c in cases]
    arms.append(([4, 12, 9, 8], [4, 14, 2, 7]))
    ds = [ref.paired(a, b)["delta"] for a, b in arms]
    return {
        "paired": arms + [([], []), ([1], [1, 2]), ([0], [2]), ([float("inf")], [1])],
        "by_order": [(d,) for d in ds] + [([1],)],
        "block_deltas": [(d,) for d in ds] + [([],)],
        "amdahl": [(0, 4), (1, 4), (0.01, 1.85), (0.16, 0.75), (0.3, 0), (-0.1, 1), (1.1, 2)],
        "scenarios": [(ref.paired(*arms[i]), ref.paired(*arms[i + 1]), 16) for i in (0, 2)]
        + [
            (ref.paired([2], [2]), ref.paired([100], [104]), 10),
            (ref.paired([2], [1]), ref.paired([100], [104]), 10),
        ],
        "kernels": [(list(reversed(events)),) for events in traces.values()] + [([],)],
    }


def check(impl):
    from copy import deepcopy

    failures = 0
    for name, inputs in examples().items():
        for i, args in enumerate(inputs, start=1):
            try:
                try:
                    target = getattr(ref, name)(*args)
                except ValueError:
                    try:
                        getattr(impl, name)(*deepcopy(args))
                    except ValueError:
                        continue
                    raise AssertionError("expected ValueError") from None
                value = getattr(impl, name)(*deepcopy(args))
                if not same(value, target):
                    hint = (
                        "check filtering and ts order"
                        if name == "kernels"
                        else f"expected {str(target)[:220]}"
                    )
                    raise AssertionError(hint)
            except Exception as err:
                print(f"  {name} #{i} | {type(err).__name__}: {err}")
                failures += 1
                break
        else:
            print(f"  PASS {name} ({len(inputs)} checks)")
    return failures


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", action="store_true")
    args = parser.parse_args()
    if args.reference:
        module = ref
    else:
        import exercise as module
    print("Checking", module.__name__)
    raise SystemExit(int(check(module) != 0))
