"""Reference answers for the offline RunPod case. No provider operations."""


def mounts_ok(inventory: dict, detail: dict) -> bool:
    """FAAC transfer policy. Empty detail is mandatory, inventory can omit mounts."""
    empty = ([], {})
    return detail.get("mounts") in empty and (
        "mounts" not in inventory or inventory["mounts"] in empty
    )


def confirmed(observations: list[str], required: int) -> bool:
    """Teaching model for a trailing streak. Unknown or present breaks the streak."""
    if type(required) is not int or required <= 0:
        raise ValueError("A positive integer threshold is required")
    streak = 0
    for observation in observations:
        streak = streak + 1 if observation == "absent" else 0
    return streak >= required
