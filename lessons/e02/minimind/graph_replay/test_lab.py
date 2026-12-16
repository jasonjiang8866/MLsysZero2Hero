import json
import tempfile
import unittest
from pathlib import Path

from audit import REPORT, analyze, check_counts, trace_summary, validate_run


class ArchiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = analyze()
        cls.rows = cls.data["results"]

    def test_inventory(self):
        self.assertEqual(len(self.data["inventory"]), 20)
        self.assertEqual(len({x["sha256"] for x in self.data["inventory"]}), 20)
        self.assertEqual(
            sum(
                len(r["wall"]["deltas_us"])
                for s in self.rows.values()
                for w in s.values()
                for r in w.values()
            ),
            300,
        )

    def test_graph_host_and_device(self):
        for s, expected in [("128", (466, 354)), ("512", (474, 362))]:
            row = self.rows[s]["prefill"]["graph"]
            traces = row["traces"]
            self.assertEqual(
                tuple(traces[a]["device"]["kernels"] for a in ("native", "triton")), expected
            )
            for a in traces:
                self.assertEqual(traces[a]["host"]["launch_api_events"], {"cudaGraphLaunch": 1})
            self.assertEqual(row["kernels_removed_per_unit"], 112)

    def test_all_modes(self):
        for work in self.rows.values():
            self.assertNotIn("static_eager", work["rmsnorm"])
            for m, row in work["prefill"].items():
                self.assertEqual(row["kernels_removed_per_unit"], 112)
                self.assertEqual(sum(v["triton_wins"] for v in row["order"].values()), 30)
                self.assertEqual(row["traces"]["triton"]["device"]["triton_rmsnorm_kernels"], 16)
                for t in row["traces"].values():
                    self.assertEqual(t["host"]["scalar_reads"], int(m == "eager"))

    def test_span_invariants(self):
        for s in self.rows.values():
            for work in s.values():
                for r in work.values():
                    for t in r["traces"].values():
                        d, h = t["device"], t["host"]
                        self.assertAlmostEqual(sum(h["exclusive_us"].values()), h["submission_us"])
                        self.assertAlmostEqual(
                            d["kernel_busy_us"] + d["between_kernels_us"], d["kernel_span_us"]
                        )

    def test_corrupt_report(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "report.json"
            r = json.loads(REPORT.read_text())
            r["batch"] = 2
            p.write_text(json.dumps(r))
            with self.assertRaisesRegex(ValueError, "Report digest"):
                analyze(p)

    def test_corrupt_archive(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "traces.tar.gz"
            p.write_bytes(b"unrecognized archive")
            with self.assertRaisesRegex(ValueError, "Trace archive digest"):
                analyze(REPORT, p)

    def test_report_only_keeps_the_scope_explicit(self):
        self.assertFalse(self.data["raw_archive_checked"])
        self.assertEqual(set(self.rows), {"128", "512"})
        self.assertEqual(self.data["run_id"], "49439121855")
        for work in self.rows.values():
            for modes in work.values():
                for row in modes.values():
                    for clock in ("host_submit", "stream_span"):
                        self.assertEqual(len(row[clock]["deltas_us"]), 30)
                    for trace in row["traces"].values():
                        self.assertNotIn("segments", trace)
                        self.assertEqual(sum(trace["counts"]["all"]), trace["device"]["kernels"])

    def test_wrong_card(self):
        report = json.loads(REPORT.read_bytes())
        report["hardware"]["uuid"] = "another RTX 4090"
        with self.assertRaisesRegex(ValueError, "physical GPU"):
            validate_run(report)

    def test_correctness_failure_at_untimed_length(self):
        report = json.loads(REPORT.read_bytes())
        report["correctness"]["127"]["logits"]["passed"] = False
        with self.assertRaisesRegex(ValueError, "S=127"):
            validate_run(report)

    def test_inconsistent_histogram(self):
        counts = {"all": [1] * 100, "fused": [2] + [0] * 99}
        with self.assertRaisesRegex(ValueError, "kernel counts"):
            check_counts(counts, {"kernels": 100, "triton_rmsnorm_kernels": 2})

    def test_missing_marker(self):
        with self.assertRaisesRegex(ValueError, "marker"):
            trace_summary({"traceEvents": []}, "missing")

    def test_nested_and_overlapping(self):
        def e(name, cat, ts, dur, pid=1, tid=1):
            return dict(ph="X", name=name, cat=cat, ts=ts, dur=dur, pid=pid, tid=tid)

        events = [
            e("unit", "user_annotation", 0, 10),
            e("frame", "python_function", 0, 10),
            e("aten::x", "cpu_op", 1, 5),
            e("cudaLaunchKernel", "cuda_runtime", 2, 1),
            e("k1", "kernel", 20, 5, 2),
            e("k2", "kernel", 23, 5, 2),
            e("triton_rmsnorm", "kernel", 30, 1, 2),
        ]
        s, counts = trace_summary({"traceEvents": events}, "unit", 20)
        self.assertEqual([i for i, n in enumerate(counts["all"]) if n], [0, 15, 50])
        self.assertEqual(counts["fused"][50], 1)
        self.assertEqual(sum(counts["fused"]), 1)
        self.assertEqual(
            s["host"]["exclusive_us"],
            dict(launch=1, sync=0, other_cuda=0, aten=4, python=5, unattributed=0),
        )
        self.assertEqual(s["device"]["kernel_sum_us"], 11)
        self.assertEqual(s["device"]["kernel_busy_us"], 9)
        self.assertEqual(s["device"]["between_kernels_us"], 2)

    def test_fitted_share_is_mode_specific(self):
        for work in self.rows.values():
            self.assertIn("fitted_share", work["prefill"]["eager"])
            self.assertNotIn("fitted_share", work["prefill"]["static_eager"])

    def test_no_cross_clock_attribution(self):
        for work in self.rows.values():
            for r in work["prefill"].values():
                self.assertEqual(
                    set(k for k in r if "host" in k or "stream" in k),
                    {"host_submit", "stream_span"},
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)
