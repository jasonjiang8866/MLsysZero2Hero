"""CPU-only reference functions; all raw timing inputs are milliseconds."""

from math import isfinite
from statistics import median


def paired(native, triton, tokens=None):
    """Pair by original index; positive differences favor Triton."""
    a, b = list(native), list(triton)
    if not a or len(a) != len(b) or any(not isfinite(x) or x <= 0 for x in a + b):
        raise ValueError("Expected equal nonempty positive finite timing arms")
    if tokens is not None and (not isfinite(tokens) or tokens <= 0):
        raise ValueError("Expected positive token count")
    n, t = median(a), median(b)
    diffs = [(x - y) * 1000 for x, y in zip(a, b, strict=True)]
    return dict(
        native_ms=n,
        triton_ms=t,
        native_mad_ms=median(abs(x - n) for x in a),
        triton_mad_ms=median(abs(x - t) for x in b),
        speedup=n / t,
        latency_change_pct=(t / n - 1) * 100,
        throughput_gain_pct=(n / t - 1) * 100,
        native_tokens_s=None if tokens is None else tokens * 1000 / n,
        triton_tokens_s=None if tokens is None else tokens * 1000 / t,
        p50_saved_us=(n - t) * 1000,
        median_pair_saved_us=median(diffs),
        deltas_us=diffs,
    )


def by_order(deltas_us):
    """Even indices are native-first; never reverse the sign for odd indices."""
    if len(deltas_us) < 2 or len(deltas_us) % 2 or any(not isfinite(x) for x in deltas_us):
        raise ValueError("Expected complete alternating AB/BA blocks")

    def group(values):
        return dict(
            pairs=len(values),
            triton_wins=sum(x > 0 for x in values),
            ties=sum(x == 0 for x in values),
            median_saved_us=median(values),
        )

    return dict(native_first=group(deltas_us[::2]), triton_first=group(deltas_us[1::2]))


def block_deltas(deltas_us):
    by_order(deltas_us)
    return [(a + b) / 2 for a, b in zip(deltas_us[::2], deltas_us[1::2], strict=True)]


def interval_union(intervals):
    """Return union busy time, enclosing span and gaps between intervals, in µs."""
    spans = sorted(intervals)
    if not spans or any(not isfinite(a) or not isfinite(b) or b < a for a, b in spans):
        raise ValueError("Expected finite, ordered intervals")
    first, end = spans[0][0], spans[0][0]
    busy = 0.0
    for a, b in spans:
        busy += max(0.0, b - max(end, a))
        end = max(end, b)
    span = end - first
    return dict(busy_us=busy, span_us=span, gaps_us=span - busy)


def kernel_reduction(native_count, triton_count, units=1):
    if (
        any(type(x) is not int or x < 0 for x in (native_count, triton_count))
        or type(units) is not int
        or units <= 0
    ):
        raise ValueError("Expected nonnegative integer counts and positive integer units")
    return (native_count - triton_count) / units


def equivalent_share(speedup, local_speedup):
    """Fit Amdahl's model, not a measured attribution. None if unidentifiable."""
    if not isfinite(speedup) or not isfinite(local_speedup) or min(speedup, local_speedup) <= 0:
        raise ValueError("Expected positive finite speedups")
    if local_speedup == 1:
        return None
    return (1 - 1 / speedup) / (1 - 1 / local_speedup)
