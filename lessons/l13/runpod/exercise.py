"""Two pure functions. See the L13 guide, then run python -S replay.py --check."""


def mounts_ok(inventory: dict, detail: dict) -> bool:
    """A. Compare two JSON views of an already identified, temporary Pod."""
    raise NotImplementedError


def confirmed(observations: list[str], required: int) -> bool:
    """B. Has the stream ended with at least 'required' consecutive 'absent' readings?"""
    raise NotImplementedError
