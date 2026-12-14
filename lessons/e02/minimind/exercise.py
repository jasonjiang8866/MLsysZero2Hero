"""Student worksheet / 练习。Replace the six TODOs, then run python check_work.py."""


def paired(a, b):
    """A1 · Compare two aligned arms in µs. 正数表示 B 更快，平局单列。

    Require nonempty equally long sequences of positive finite numbers (no bool).
    Return a dict with a50, b50, mad_a, mad_b (unscaled median absolute deviation),
    speedup (A/B), latency_pct (signed B vs A), gain_pct (fixed-work throughput),
    gap (difference of p50s), delta (list A[i]-B[i]), paired50, wins, ties and n.
    """
    raise NotImplementedError("TODO · paired")


def by_order(delta):
    """A2 · Split differences by original zero-based index. 不要在分组前排序。

    AB = even, BA = odd. Return {'AB': {'n', 'wins', 'paired50'}, 'BA': ...}.
    Accept odd totals (E02). Require at least two differences.
    """
    raise NotImplementedError("TODO · by_order")


def block_deltas(delta):
    """A3 · Adjacent AB/BA sensitivity check. 相邻两对取均值，返回完整列表。

    Require a positive even number of differences. Never silently drop the last pair.
    """
    raise NotImplementedError("TODO · block_deltas")


def amdahl(f, k):
    """B1 · Return total speedup at fraction f and local factor k. 返回整体加速比。

    f in [0,1], k finite > 0. Invalid values raise ValueError. k < 1 is allowed.
    """
    raise NotImplementedError("TODO · amdahl")


def scenarios(op, model, calls):
    """B2 · Same S only. op and model are outputs of paired(). 仅用于同一长度的 MiniMind。

    Return naive_us (linear extrapolation), naive_f (baseline fraction proxy),
    naive_gain_pct (hypothetical fixed-work gain), equivalent_f (fraction that
    fits the two observed ratios, None when k=1). Do not clip a negative fit.
    """
    raise NotImplementedError("TODO · scenarios")


def kernels(events):
    """C · Return original GPU kernel events by ts. 保留真实 GPU kernel，按起点排序。

    Keep only complete, positive-duration ('ph' == 'X', 'cat' == 'kernel')
    events. Ignore CPU/runtime/flow entries. Raise ValueError on an empty result.
    """
    raise NotImplementedError("TODO · kernels")
