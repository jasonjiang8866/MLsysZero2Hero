"""Student starter. Implement each function, then run python test_exercises.py --student."""


def paired(native, triton, tokens=None):
    """A1 · Preserve the original index, use unscaled MAD and return a dictionary.

    Fields: native_ms, triton_ms, native_mad_ms, triton_mad_ms, native_tokens_s,
    triton_tokens_s, speedup, latency_change_pct, throughput_gain_pct, p50_saved_us,
    median_pair_saved_us, deltas_us. Use None for both rates without a token count.
    """
    raise NotImplementedError("A1")


def by_order(deltas_us):
    """A2 · Even indices are native_first and odd indices are triton_first.

    Each group returns pairs, triton_wins, ties and median_saved_us. Keep N−T in both.
    """
    raise NotImplementedError("A2")


def block_deltas(deltas_us):
    """A2: average each adjacent AB/BA block; reject incomplete blocks."""
    raise NotImplementedError("A2 blocks")


def interval_union(intervals):
    """B1: merge intervals; return busy_us, span_us and gaps_us."""
    raise NotImplementedError("B1")


def kernel_reduction(native_count, triton_count, units=1):
    """B2: distinguish total traced executions from per-unit executions."""
    raise NotImplementedError("B2")


def equivalent_share(speedup, local_speedup):
    """C1: algebraic Amdahl inversion, not measured time attribution."""
    raise NotImplementedError("C1")
