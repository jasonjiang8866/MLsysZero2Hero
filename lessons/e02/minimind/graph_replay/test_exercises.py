"""Run reference tests by default; --student checks the editable exercise.py."""

import json
import math
import sys
import unittest
from pathlib import Path

if "--student" in sys.argv:
    sys.argv.remove("--student")
    import exercise as impl
else:
    import solution as impl


class ExerciseTests(unittest.TestCase):
    def test_paired(self):
        r = impl.paired([1.0, 2.0, 9.0], [0.5, 3.0, 4.0], tokens=128)
        self.assertEqual(r["native_ms"], 2)
        self.assertEqual(r["triton_ms"], 3)
        self.assertAlmostEqual(r["speedup"], 2 / 3)
        self.assertAlmostEqual(r["latency_change_pct"], 50)
        self.assertAlmostEqual(r["throughput_gain_pct"], -100 / 3)
        self.assertAlmostEqual(r["native_tokens_s"], 64000)
        self.assertAlmostEqual(r["triton_tokens_s"], 128000 / 3)
        self.assertEqual(r["p50_saved_us"], -1000)
        self.assertEqual(r["median_pair_saved_us"], 500)
        self.assertEqual(r["native_mad_ms"], 1)
        self.assertEqual(r["triton_mad_ms"], 1)
        self.assertEqual(r["deltas_us"], [500, -1000, 5000])

    def test_bad_pairs(self):
        for a, b in [([], []), ([1], [1, 2]), ([math.nan], [1]), ([0], [1]), ([1], [-1])]:
            with self.subTest(a=a, b=b), self.assertRaises(ValueError):
                impl.paired(a, b)

    def test_order(self):
        r = impl.by_order([2, -3, 0, 5])
        self.assertEqual(r["native_first"], dict(pairs=2, triton_wins=1, ties=1, median_saved_us=1))
        self.assertEqual(r["triton_first"], dict(pairs=2, triton_wins=1, ties=0, median_saved_us=1))
        self.assertEqual(impl.block_deltas([2, -3, 0, 5]), [-0.5, 2.5])
        with self.assertRaises(ValueError):
            impl.by_order([1, 2, 3])

    def test_union(self):
        self.assertEqual(
            impl.interval_union([(8, 9), (0, 4), (2, 6), (3, 4)]),
            dict(busy_us=7, span_us=9, gaps_us=2),
        )
        self.assertEqual(
            impl.interval_union([(0, 1), (1, 2)]), dict(busy_us=2, span_us=2, gaps_us=0)
        )
        with self.assertRaises(ValueError):
            impl.interval_union([(3, 2)])

    def test_kernel_units(self):
        self.assertEqual(impl.kernel_reduction(466, 354), 112)
        self.assertEqual(impl.kernel_reduction(256, 32, 32), 7)
        with self.assertRaises(ValueError):
            impl.kernel_reduction(1, 1, 0)

    def test_fit(self):
        self.assertAlmostEqual(impl.equivalent_share(1.25, 2), 0.4)
        self.assertIsNone(impl.equivalent_share(1, 1))
        self.assertLess(impl.equivalent_share(0.8, 2), 0)  # exposes failed assumptions, no clipping

    def test_real_rows(self):
        r = json.loads((Path(__file__).parent / "data/minimind-20261215-report.json").read_text())
        expected = {
            "128": [6.58581595753234, 6.62373337079365, 22.50226245686495],
            "512": [6.61050004714272, 6.49924375642483, 16.13110194968614],
        }
        for s, gains in expected.items():
            for m, gain in zip(("eager", "static_eager", "graph"), gains, strict=True):
                row = (
                    r["timings"][s]["prefill"]
                    if m == "eager"
                    else r["diagnostics"]["measurements"][s]["prefill"][m]["wall"]
                )
                out = impl.paired(row["native"]["samples_ms"], row["triton"]["samples_ms"], int(s))
                self.assertAlmostEqual(out["throughput_gain_pct"], gain, places=8)
                orders = impl.by_order(out["deltas_us"])
                self.assertTrue(
                    all(x["triton_wins"] == 15 and x["ties"] == 0 for x in orders.values())
                )
                self.assertEqual(len(impl.block_deltas(out["deltas_us"])), 15)


if __name__ == "__main__":
    unittest.main(verbosity=2)
