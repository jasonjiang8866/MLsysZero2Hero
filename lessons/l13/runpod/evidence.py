"""Check the classroom extract against a local copy of the pinned public record."""

import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RECORD_SHA256 = "a884a082a746daae2b9bdcc600423f7038e7f1036a556613489e5eaff31214b6"


def project(raw: bytes) -> dict:
    if hashlib.sha256(raw).hexdigest() != RECORD_SHA256:
        raise ValueError("Expected the original FlashAttentionAnyCard #32 record (LF)")
    record = json.loads(raw)
    work = record["provisional_measurements"]
    quote = work["budget_plan"]["project_cumulative_estimate"]
    cost = record["local_reconciliation"]
    keys = ("gpu_tests", "studies", "search_attempts", "paired_workers", "verified_epoch", "status")
    return {
        "source_sha256": RECORD_SHA256,
        "run": record["original_run_id"],
        "measurements": {key: work[key] for key in keys},
        "workflow": [
            {k: row[k] for k in ("id", "run_attempt", "conclusion", "updated_at")}
            for row in record["actions"]
        ],
        "cleanup": record["original_cleanup"]["status"],
        "first_observer": record["initial_observer"]["status"],
        "recovery": {k: v for k, v in record["recovery"].items() if k != "name"},
        "independent": {k: v for k, v in record["independent_cleanup"].items() if k != "name"},
        "accepted": record["paid_execution_accepted"],
        "grant_closed": record["authorization_closed"],
        "gpu_usd_h": quote["gpu_hourly_usd"],
        "disk_usd_h": quote["disk_hourly_usd"],
        "elapsed_s": cost["elapsed_billing_bound_s"],
        "estimate_usd": cost["target_incremental_estimate_usd"],
    }


def load() -> dict:
    return json.loads((HERE / "incident.json").read_bytes())


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python evidence.py PATH_TO_ORIGINAL_RECORD")
    if project(Path(sys.argv[1]).read_bytes()) != load():
        sys.exit("Local extract differs from the pinned record")
    print("Record hash and extracted fields match.")
