"""Numerical anchors, counterexamples and export tests. No accelerator dependencies."""

import contextlib
import csv
import io
import json
import math
import re
import tempfile
import unittest
from html.parser import HTMLParser
from pathlib import Path
from unittest.mock import patch
from xml.etree import ElementTree as ET

import analyze
import check_work
import evidence as ev
import solution as sol


class Statistics(unittest.TestCase):
    def test_pair_before_reduce(self):
        st = sol.paired([1, 3, 100], [2, 9, 10])
        self.assertEqual(st["gap"], -6)
        self.assertEqual(st["paired50"], -1)
        self.assertEqual(st["delta"], [-1, -6, 90])

    def test_ties_and_mad(self):
        st = sol.paired([7, 8, 10, 80], [7, 6, 20, 80])
        self.assertEqual((st["wins"], st["ties"]), (1, 2))
        self.assertEqual((st["mad_a"], st["mad_b"]), (1.5, 7))

    def test_reciprocal_metrics(self):
        st = sol.paired([4, 4], [3, 3])
        self.assertAlmostEqual(st["latency_pct"], -25)
        self.assertAlmostEqual(st["gain_pct"], 100 / 3)

    def test_bad_timings(self):
        for arm in ([], [1, 2], [0], [-1], [math.nan], [math.inf], [True], ["1"]):
            with self.subTest(arm=arm), self.assertRaises(ValueError):
                sol.paired([1], arm)
        with self.assertRaises(ValueError):
            sol.paired([], [])

    def test_alternation_and_even_blocks(self):
        delta = [-2, 6, -1, 9, -4, 8, 1]
        ab, ba = sol.by_order(delta).values()
        self.assertEqual(ab, dict(n=4, wins=1, paired50=-1.5))
        self.assertEqual(ba, dict(n=3, wins=3, paired50=8))
        self.assertEqual(sol.block_deltas(delta[:6]), [2, 4, 2])
        with self.assertRaises(ValueError):
            sol.block_deltas(delta)
        with self.assertRaises(ValueError):
            sol.by_order([1])

    def test_f_limits_and_slowdown(self):
        self.assertEqual(sol.amdahl(0, 4), 1)
        self.assertEqual(sol.amdahl(1, 4), 4)
        self.assertEqual(sol.amdahl(0.84, 1), 1)
        self.assertAlmostEqual(sol.amdahl(0.1, 0.5), 1 / 1.1)
        self.assertAlmostEqual(sol.amdahl(0.25, 1e15), 4 / 3)

    def test_invalid_scenarios(self):
        for f, k in [(-0.01, 2), (1.01, 2), (0.1, 0), (0.1, -1), (math.nan, 2), (0.1, math.inf)]:
            with self.subTest(f=f, k=k), self.assertRaises(ValueError):
                sol.amdahl(f, k)

    def test_inversion_not_clipped(self):
        slow = sol.paired([100], [101])
        loss = sol.scenarios(sol.paired([2], [1]), slow, 10)
        self.assertAlmostEqual(loss["equivalent_f"], -0.02)
        self.assertIsNone(sol.scenarios(sol.paired([2], [2]), slow, 10)["equivalent_f"])

    def test_filter_positive_complete_kernel_only(self):
        event = dict(cat="kernel", ph="X", dur=0.01, ts=11)
        wrong = [dict(event, cat=cat) for cat in ("cpu_op", "cuda_runtime", "cuda_driver", "ac2g")]
        wrong += [dict(event, ph="s"), dict(event, dur=0), dict(event, dur=-1), {}]
        first = dict(event, ts=1)
        self.assertEqual(sol.kernels([event, *wrong, first]), [first, event])
        with self.assertRaises(ValueError):
            sol.kernels(wrong)


class MiniMind(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = ev.load_mini()
        cls.mini = analyze.mini_analysis(cls.raw)

    def test_coverage_not_extra_timing(self):
        self.assertEqual(set(self.raw["correctness"]), {"127", "128", "512"})
        self.assertEqual(set(self.mini), {"128", "512"})
        self.assertEqual(sum(len(c["layers"]) for c in self.raw["correctness"].values()), 48)
        self.assertEqual(self.raw["replaced_norms"], 16)

    def test_op_results(self):
        for s, a, b, k in [
            ("128", 30.167046875, 16.278796875, 1.8531496588),
            ("512", 30.0170625, 16.17675, 1.8555681765),
        ]:
            st = self.mini[s]["rmsnorm"]
            self.assertEqual((st["wins"], st["n"]), (30, 30))
            self.assertAlmostEqual(st["a50"], a)
            self.assertAlmostEqual(st["b50"], b)
            self.assertAlmostEqual(st["speedup"], k)
            self.assertTrue(-46.2 < st["latency_pct"] < -46)

    def test_prefill_throughput(self):
        for s, a, b, pct in [
            ("128", 42776, 42923, 0.3416699711),
            ("512", 167593, 168384, 0.472495792),
        ]:
            st = self.mini[s]["prefill"]
            self.assertEqual((round(st["a_tps"]), round(st["b_tps"])), (a, b))
            self.assertAlmostEqual(st["gain_pct"], pct)
            self.assertEqual((st["wins"], st["n"]), (20, 30))

    def test_location_estimators(self):
        for s, gap, paired, mad in [
            ("128", 10.189, 13.505, 15.679),
            ("512", 14.367, 13.8005, 19.1115),
        ]:
            st = self.mini[s]["prefill"]
            for key, val in zip(("gap", "paired50", "mad_a"), (gap, paired, mad), strict=True):
                self.assertAlmostEqual(st[key], val)

    def test_order_reversal(self):
        for s, ab, ba, n_ab, n_ba in [
            ("128", -11.471, 35.487, 6, 14),
            ("512", -21.251, 45.976, 5, 15),
        ]:
            groups = self.mini[s]["prefill"]["orders"]
            for k, target, wins in (("AB", ab, n_ab), ("BA", ba, n_ba)):
                self.assertAlmostEqual(groups[k]["paired50"], target)
                self.assertEqual((groups[k]["wins"], groups[k]["n"]), (wins, 15))

    def test_all_extremes_retained(self):
        d = self.mini["512"]["prefill"]["delta"]
        self.assertEqual((d.index(min(d)), d.index(max(d))), (28, 20))
        self.assertAlmostEqual(d[28], -293.29)
        self.assertAlmostEqual(d[20], 188.343)

    def test_block_sensitivity(self):
        for s, target in (("128", 18.6255), ("512", 14.557)):
            pf = self.mini[s]["prefill"]
            self.assertEqual((pf["block_wins"], len(pf["blocks"])), (12, 15))
            self.assertAlmostEqual(pf["block50"], target)

    def test_scenarios_use_only_matching_length(self):
        for s, naive, gain, fit in [
            ("128", 222.212, 8.02182019, 0.007396235976),
            ("512", 221.445, 7.81501448, 0.01019936298),
        ]:
            r = self.mini[s]
            c = r["scenario"]
            self.assertAlmostEqual(c["naive_us"], naive)
            self.assertAlmostEqual(c["naive_gain_pct"], gain)
            self.assertAlmostEqual(c["equivalent_f"], fit)
            self.assertAlmostEqual(
                sol.amdahl(fit, r["rmsnorm"]["speedup"]), r["prefill"]["speedup"]
            )

    def test_detect_report_change(self):
        record = json.loads(ev.read_original(ev.MINI))
        record["timings"]["128"]["prefill"]["native"]["samples_ms"].reverse()
        with self.assertRaisesRegex(ValueError, "report digest"):
            ev.validate_mini(record)


class E02(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases, cls.events = ev.load_e02()
        cls.results = analyze.e02_analysis(cls.cases, cls.events)

    def test_case_grid_and_raw_pairs(self):
        self.assertEqual(len(self.results), 10)
        self.assertEqual(sum(r["n"] for r in self.results.values()), 70)
        for r in self.results.values():
            self.assertEqual([g["n"] for g in r["orders"].values()], [4, 3])
            self.assertEqual(r["wins"], 7)

    def test_all_twenty_trace_counts(self):
        self.assertEqual(len(self.events), 20)
        self.assertEqual(sum(len(sol.kernels(v)) for v in self.events.values()), 85)
        for key, r in self.results.items():
            a, b = (r["methods"][arm] for arm in ev.METHODS)
            fp16 = key.startswith("float16")
            self.assertEqual((a["count"], b["count"]), (9 if fp16 else 6, 1))
            self.assertEqual(a["copies"], [1, 7, 9] if fp16 else [])
            self.assertEqual(b["copies"], [])

    def test_speedups_match_published_rounding(self):
        expected = [1.91, 1.98, 2.23, 2.16, 2.30, 3.25, 3.35, 3.39, 3.37, 3.34]
        self.assertEqual([round(row["speedup"], 2) for row in self.results.values()], expected)

    def test_unit_no_second_division(self):
        st = self.results["float16-64x1024-s1"]
        self.assertAlmostEqual(st["a50"], 48.84, places=4)
        self.assertAlmostEqual(st["b50"], 14.5888, places=4)
        self.assertAlmostEqual(st["paired50"], 34.608, places=4)

    def test_stride_opposite_sign(self):
        for dtype, expected in (("float32", -0.6944), ("float16", 0.336)):
            a, b = (self.results[f"{dtype}-64x1000-s{i}"]["b50"] for i in (1, 2))
            self.assertAlmostEqual(b - a, expected, places=4)

    def test_trace_time_does_not_drive_speedup(self):
        traces = {
            name: [dict(e, dur=999) if e.get("cat") == "kernel" else e for e in events]
            for name, events in self.events.items()
        }
        self.assertEqual(analyze.e02_analysis(self.cases, traces), self.results)

    def test_mismatched_trace_rejected(self):
        altered = dict(self.events)
        altered["float16-64x1024-s1-eager.json"] = altered["float16-64x1024-s1-fused.json"]
        with self.assertRaisesRegex(ValueError, "kernel count mismatch"):
            analyze.e02_analysis(self.cases, altered)


class Markup(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tags = []

    def handle_starttag(self, tag, attrs):
        self.tags.append((tag, dict(attrs)))


class OfflineBuild(unittest.TestCase):
    def test_both_integrity_checks(self):
        with tempfile.TemporaryDirectory() as root:
            for filename, load in [(ev.MINI, ev.load_mini), (ev.E02, ev.load_e02)]:
                bad = bytearray(ev.read_original(filename))
                bad[len(bad) // 2] ^= 1
                (Path(root) / filename).write_bytes(bad)
                with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                    load(Path(root))

    def test_reference_worksheet(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(check_work.check(sol), 0)

    def test_reference_build_without_network(self):
        with (
            tempfile.TemporaryDirectory() as folder,
            patch("socket.socket", side_effect=AssertionError),
        ):
            out = Path(folder)
            analyze.build(out)
            for name, n in (
                ("minimind_pairs", 120),
                ("e02_pairs", 70),
                ("trace_inventory", 20),
                ("e02_cases", 10),
            ):
                with (out / (name + ".csv")).open(encoding="utf-8") as f:
                    rows = list(csv.DictReader(f))
                self.assertEqual(len(rows), n)
                if name.endswith("_pairs"):
                    self.assertTrue(
                        all(
                            r["order"] == ("AB" if int(r["pair_zero_based"]) % 2 == 0 else "BA")
                            for r in rows
                        )
                    )
            self.assertEqual(len(list(out.glob("*.svg"))), 5)
            for svg in out.glob("*.svg"):
                self.assertTrue(ET.parse(svg).getroot().tag.endswith("svg"))
            doc = (out / "RMSNorm-Lab.html").read_text(encoding="utf-8")
            p = Markup()
            p.feed(doc)
            ids = [a["id"] for _, a in p.tags if "id" in a]
            self.assertEqual(len(ids), len(set(ids)))
            self.assertTrue(
                all(
                    a["href"][1:] in ids
                    for t, a in p.tags
                    if t == "a" and a["href"].startswith("#")
                )
            )
            self.assertFalse(any("src" in a or t == "link" for t, a in p.tags))
            self.assertEqual(sum(t == "details" for t, a in p.tags), 6)
            self.assertEqual(sum("data-case" in a for t, a in p.tags), 10)
            self.assertEqual(sum("data-pair" in a for t, a in p.tags), 60)
            self.assertNotIn("[[", doc)
            self.assertNotIn("{{", doc)
            self.assertNotRegex(doc, r'<span class="en" lang="en">[^<]*[\u4e00-\u9fff]')
            model = json.loads(re.search(r"const records=(.*);", doc).group(1))
            self.assertAlmostEqual(model["512"]["delta"][28], -293.29)

    def test_deterministic_rebuild(self):
        with tempfile.TemporaryDirectory() as root:
            left, right = (Path(root) / x for x in ("one", "two"))
            analyze.build(left)
            analyze.build(right)
            self.assertEqual(
                {p.name: p.read_bytes() for p in left.iterdir()},
                {p.name: p.read_bytes() for p in right.iterdir()},
            )


if __name__ == "__main__":
    unittest.main()
