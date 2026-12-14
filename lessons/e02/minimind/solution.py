"""Reference computations. All input latencies are in microseconds. Durations are per call."""

from math import isfinite
from statistics import median


def paired(a, b):
    """A1 · Compare two aligned arms in µs. 正数表示 B 更快，平局单列。

    Require nonempty equally long sequences of positive finite numbers (no bool).
    Return a dict with a50, b50, mad_a, mad_b (unscaled median absolute deviation),
    speedup (A/B), latency_pct (signed B vs A), gain_pct (fixed-work throughput),
    gap (difference of p50s), delta (list A[i]-B[i]), paired50, wins, ties and n.
    """
    if not a or len(a) != len(b):
        raise ValueError("one sample per arm and pair required")
    if any(type(x) not in (float, int) or not isfinite(x) or x <= 0 for arm in (a, b) for x in arm):
        raise ValueError("invalid time")
    ma, mb = median(a), median(b)
    delta = [x - y for x, y in zip(a, b, strict=True)]
    return dict(
        a50=ma,
        b50=mb,
        mad_a=median(abs(x - ma) for x in a),
        mad_b=median(abs(y - mb) for y in b),
        speedup=ma / mb,
        latency_pct=100 * (mb / ma - 1),
        gain_pct=100 * (ma / mb - 1),
        gap=ma - mb,
        delta=delta,
        paired50=median(delta),
        wins=sum(d > 0 for d in delta),
        ties=delta.count(0),
        n=len(delta),
    )


def by_order(delta):
    """A2 · Split differences by original zero-based index. 不要在分组前排序。

    AB = even, BA = odd. Return {'AB': {'n', 'wins', 'paired50'}, 'BA': ...}.
    Accept odd totals (E02). Require at least two differences.
    """
    if len(delta) < 2:
        raise ValueError("need both orders")
    result = {}
    for offset, order in enumerate(("AB", "BA")):
        ds = delta[offset::2]
        result[order] = dict(n=len(ds), wins=sum(d > 0 for d in ds), paired50=median(ds))
    return result


def block_deltas(delta):
    """A3 · Adjacent AB/BA sensitivity check. 相邻两对取均值，返回完整列表。

    Require a positive even number of differences. Never silently drop the last pair.
    """
    if not delta or len(delta) % 2:
        raise ValueError("need complete AB/BA blocks")
    return [(delta[i] + delta[i + 1]) / 2 for i in range(0, len(delta), 2)]


def amdahl(f, k):
    """B1 · Return total speedup at fraction f and local factor k. 返回整体加速比。

    f in [0,1], k finite > 0. Invalid values raise ValueError. k < 1 is allowed.
    """
    if not 0 <= f <= 1 or not isfinite(k) or k <= 0:
        raise ValueError("f must be in [0,1], k finite and positive")
    return 1 / ((1 - f) + f / k)


def scenarios(op, model, calls):
    """B2 · Same S only. op and model are outputs of paired(). 仅用于同一长度的 MiniMind。

    Return naive_us (linear extrapolation), naive_f (baseline fraction proxy),
    naive_gain_pct (hypothetical fixed-work gain), equivalent_f (fraction that
    fits the two observed ratios, None when k=1). Do not clip a negative fit.
    """
    k = op["speedup"]
    proxy = calls * op["a50"] / model["a50"]
    return dict(
        naive_us=calls * op["gap"],
        naive_f=proxy,
        naive_gain_pct=100 * (amdahl(proxy, k) - 1),
        equivalent_f=(1 - 1 / model["speedup"]) / (1 - 1 / k) if k != 1 else None,
    )


def kernels(events):
    """C · Return original GPU kernel events by ts. 保留真实 GPU kernel，按起点排序。

    Keep only complete, positive-duration ('ph' == 'X', 'cat' == 'kernel')
    events. Ignore CPU/runtime/flow entries. Raise ValueError on an empty result.
    """
    matched = [
        e for e in events if e.get("ph") == "X" and e.get("cat") == "kernel" and e.get("dur", 0) > 0
    ]
    if not matched:
        raise ValueError("no complete GPU kernels")
    return sorted(matched, key=lambda e: e["ts"])
