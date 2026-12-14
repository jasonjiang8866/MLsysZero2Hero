"""L13 regression checks with the standard library only."""

import hashlib
import json
import unittest
from unittest.mock import patch

import evidence
import replay
import solution


class IncidentTests(unittest.TestCase):
    def test_extract_and_provenance(self):
        raw = (evidence.HERE / "incident.json").read_text(encoding="utf-8").encode()
        self.assertEqual(
            hashlib.sha256(raw).hexdigest(),
            "6a17a0c18e53720fb477d971ae9ea2f76f31f9dbba9f4f1785c583f2bd1ad84a",
        )
        self.assertEqual(json.loads(raw)["source_sha256"], evidence.RECORD_SHA256)
        with self.assertRaises(ValueError):
            evidence.project(raw)

    def test_separate_workflow_and_cleanup_receipts(self):
        record = evidence.load()
        m = record["measurements"]
        self.assertEqual(m["status"], "artifact_verified_cleanup_pending")
        self.assertEqual(m["paired_workers"], 6 * m["studies"])
        self.assertEqual(m["search_attempts"], 648)
        self.assertEqual(record["cleanup"], "unknown")
        self.assertEqual(record["first_observer"], "unknown")
        origin, first, second, recovery = record["workflow"]
        self.assertEqual([origin["conclusion"], first["conclusion"]], ["failure"] * 2)
        self.assertEqual([second["conclusion"], recovery["conclusion"]], ["success"] * 2)
        self.assertEqual(first["id"], second["id"])
        self.assertEqual([first["run_attempt"], second["run_attempt"]], [1, 2])
        self.assertEqual(record["run"], origin["id"])
        fix = record["recovery"]
        obs = record["independent"]
        self.assertEqual(str(recovery["id"]), fix["recovery_run_id"])
        self.assertEqual(str(second["id"]), obs["observer_run_id"])
        for receipt, count in [(fix, 3), (obs, 8)]:
            self.assertEqual(receipt["origin_run_id"], str(origin["id"]))
            self.assertEqual(receipt["status"], "verified_absent")
            self.assertEqual(receipt["consecutive_absent_checks"], count)
        times = [m["verified_epoch"], *fix["absent_epochs"], obs["checked_epoch"]]
        self.assertEqual(len(times), 5)
        self.assertEqual(times, sorted(set(times)))
        self.assertIs(record["accepted"], False)
        self.assertIs(record["grant_closed"], True)

    def test_cost_window(self):
        r = evidence.load()
        self.assertEqual(r["independent"]["cost"], "unverified_no_local_intent")
        self.assertAlmostEqual(replay.estimate(r), r["estimate_usd"], places=12)
        self.assertEqual(round(replay.estimate(r), 6), 1.240073)
        delayed = {**r, "elapsed_s": r["elapsed_s"] + 80 * 60}
        self.assertGreater(delayed["elapsed_s"], 130 * 60)
        self.assertLess(replay.estimate(delayed), 4)


class PolicyTests(unittest.TestCase):
    def test_matrix(self):
        data = replay.report()
        self.assertEqual(len(set(data["labels"])), 15)
        for name, grid in data["grids"].items():
            self.assertEqual(len(grid), 15)
            self.assertTrue(all(len(row) == 15 for row in grid))
            self.assertEqual(
                list(data["scores"][name].values()),
                {"original": [5, 3], "truthiness": [58, 0], "fixed": [0, 0]}[name],
            )
        valid = {
            (a, b)
            for i, a in enumerate(data["labels"])
            for j, b in enumerate(data["labels"])
            if data["grids"]["fixed"][i][j]
        }
        self.assertEqual(valid, {(i, j) for i in ("missing", "{}", "[]") for j in ("{}", "[]")})

    def test_empty_object_incident_and_shortcut(self):
        obj = {"mounts": {}}
        self.assertFalse(replay.original(obj, obj))
        self.assertTrue(solution.mounts_ok(obj, obj))
        self.assertTrue(replay.truthiness(obj, {}))
        self.assertFalse(solution.mounts_ok(obj, {}))
        self.assertTrue(solution.mounts_ok({}, obj))
        self.assertFalse(solution.mounts_ok({"mounts": None}, obj))

    def test_no_mount_rule_can_override_ownership(self):
        row = replay.view("{}")
        for rule in (replay.original, replay.truthiness, solution.mounts_ok):
            for rows in ([], [row, row], [None]):
                self.assertFalse(replay.decide(rule, rows, row))
            self.assertFalse(replay.decide(rule, [row], None))
            for field in replay.EXPECTED:
                foreign = {**row, field: "other"}
                self.assertFalse(replay.decide(rule, [row], foreign))
                self.assertFalse(replay.decide(rule, [foreign], row))

    def test_streak(self):
        for gap in ("unknown", "present", "ack"):
            self.assertFalse(solution.confirmed(["absent", gap, "absent"], 2))
            self.assertFalse(solution.confirmed(["absent", "absent", gap], 2))
            self.assertTrue(solution.confirmed([gap] + ["absent"] * 8, 8))
        for bad in (-1, True, 0, 1.0):
            with self.assertRaises(ValueError):
                solution.confirmed([], bad)

    def test_grader_accepts_solution_and_catches_shortcut(self):
        with patch.dict("sys.modules", exercise=solution):
            replay.check_work()
            with (
                patch.object(solution, "mounts_ok", replay.truthiness),
                self.assertRaisesRegex(SystemExit, "58 mismatches"),
            ):
                replay.check_work()


if __name__ == "__main__":
    unittest.main()
