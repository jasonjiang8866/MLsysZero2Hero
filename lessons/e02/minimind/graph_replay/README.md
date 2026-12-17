# E02 advanced · Case II · RMSNorm fusion under CUDA Graph replay

[简体中文](README.zh-CN.md) · [Case I](../README.md) · [Evidence](data/SOURCES.md) · [Answers](ANSWERS.md)

**Make a prediction.** Both graph variants issue one host launch per prefill. Can fusing 16 RMSNorms still help? Which execution mode will save the most microseconds? Which will show the largest percentage gain?

Use a CPU and the Python 3.12 standard library. All measurements come from the [December 15 RTX 4090 study](https://github.com/jasonjiang8866/flashattentionanycard/pull/37). The December 13 MiniMind study in Case I used another physical 4090. Its <0.5% gain and the December 9 operator traces remain separate.

## Run the offline lab

Start at the repository root and stay in this lesson directory.

```sh
cd lessons/e02/minimind/graph_replay
python audit.py
python -m unittest -v test_lab test_exercises
python build.py
```

Open `out/e02-minimind-graph/E02-CUDA-Graph-Lab.html` relative to the repository root. Select EN, S=128 and prefill. Switch from eager to static eager to graph. Compare the host launch and device execution rows. Tap a point or move the slider to see both original times. Then change S to 512. The same directory contains `pairs.csv` (300 wall pairs), `trace_inventory.csv` (20 summaries) and `results.json`. Override the destination with `python build.py --out PATH`.

Use **Inspect bin** to move both cursors together. Select a window of 20% and move to bin 20. Restore 100% and check that the time interval and counts in bin 20 stay the same. Cropping preserves the original bins. A bar counts kernels that **start** in the interval. An empty bin alone cannot establish GPU idleness.

The default audit checks the public report, archived summary invariants and aggregate kernel-start counts. The authors also verified the 20 raw traces locally. To repeat that check with an existing copy, run `python audit.py --archive /path/to/minimind.tar.gz`. See [sources and verification levels](data/SOURCES.md). Raw traces are excluded from the repository.

After a default build, run `node test_controls.cjs ../../../../out/e02-minimind-graph/E02-CUDA-Graph-Lab.html` for control logic. With Playwright and Chromium installed, run `python test_browser.py --screenshots` to check offline rendering and save two example views. Set `CHROMIUM` to use a system executable.

The [E02 offline guide workflow](../../../../.github/workflows/e02-guide.yml) runs this browser check on changes to the guide. Each of the 320, 360, 768 and 1100 px viewports exercises both languages, both sequence lengths and all five valid workload/mode choices. Touch emulation checks tap targets. Successful runs keep the standalone HTML and two screenshots in the `E02-Graph-Guide` artifact for 14 days. The guide itself still builds with the standard library alone.

## Hold one thing fixed at a time

Both arms use identical SFT weights, full logits, FP16, B=1, seed 42 and no KV cache. Only the two decoder norms in each of eight blocks change between native (A) and Triton (B) within a mode. The archived cross-backend checks use tolerances. Static eager and replay match their own backend's eager output exactly. S=127 is correctness-only. The CPU checks inspect recorded results, without running the model.

| Mode | Path | What to compare |
|---|---|---|
| Eager | Original upstream forward, per-operation submission | Compare A and B within eager |
| Static eager | Precheck RoPE and omit a scalar read, unused auxiliary loss and output container. Still submit per operation. | Control for the computation used in the capture |
| Graph | Replay that static computation with fixed inputs and reused output buffers. Capture and setup are excluded. | Compare A and B within graph, or compare modes within one backend |

For each of S=128 and 512 there are three prefill conditions and two isolated RMSNorm conditions (eager and graph). Each condition has 10 warmups per arm and 30 alternating AB/BA wall pairs. A second pass yields 30 diagnostic pairs with two overlapping readings each, host submit and stream span. A third pass profiles one sample per arm. Across the ten conditions this gives **300 wall pairs, 300 diagnostic pairs and 20 traces**. Do not pair different passes or conditions by index.

One prefill sample covers one forward. One isolated sample covers 32 norm calls. Timers already report **ms per unit**. Divide raw trace counts or durations by 32 for per-norm values, and leave the timing samples alone.

## Inspect one pair

```python
import json
from pathlib import Path

report = json.loads(Path("data/minimind-20261215-report.json").read_bytes())
eager = report["timings"]["128"]["prefill"]
graph = report["diagnostics"]["measurements"]["128"]["prefill"]["graph"]["wall"]
for row in (eager, graph):
    n, t = (row[arm]["samples_ms"][0] for arm in ("native", "triton"))
    print(n, t, (n - t) * 1000)  # ms, ms, µs
```

## CPU assignment

Edit [exercise.py](exercise.py) and run `python test_exercises.py --student`. The starter intentionally leaves six functions open. [Tests](test_exercises.py) define the exact fields and use both small examples and original rows. Compare with [solution.py](solution.py) and the [bilingual answers](ANSWERS.md) after your attempt.

1. **A1 · Pair before reducing.** In `paired` compute arm medians and unscaled MAD, speedup N/T, signed latency change (T/N−1)×100, throughput gain (N/T−1)×100 and tokens/s when given a token count. Return the difference of medians, median paired saving and original deltas in µs. Reject empty, unequal, nonpositive or nonfinite timings. Rank all six prefill rows by relative and absolute benefit.
2. **A2 · Order.** Use `by_order` for even AB and odd BA indices, always N−T. Record wins, ties, sample count and median. Use `block_deltas` to average adjacent AB/BA deltas and reject incomplete blocks. What position effect can blocking mitigate? What can 30 wins on one GPU establish?
3. **B1 · Overlap.** Use `interval_union` to find busy time, span and gaps for (0,4), (2,6), (8,9). Compare with the sum of durations. In [audit.py](audit.py), explain how the submitting-thread priority launch > sync > other CUDA > ATen > Python > unattributed avoids double counting. Can wall minus stream identify Python time?
4. **B2 · Units.** Implement `kernel_reduction`. Check the isolated 256→32 executions and the six prefill reductions. Explain one host launch and hundreds of executions. Find the scalar read in `trace_inventory.csv`. What else changed on the static path?
5. **C1 · Amdahl.** In `equivalent_share` compute (1−1/S)/(1−1/k) from whole-model speedup S and local speedup k **in the same mode and at the same length**. Return `None` for k=1 and keep out-of-range results. Why is fitted f only a scenario? Try the slider.
6. **C2 · Review.** Distinguish a backend gain from the static-eager/graph wall ratio within one backend. Report the p50 saving, launch count, kernel count and timing boundaries. Design a same-card repeat with randomized preparation order. What else would you measure to support a decode or online serving claim? End at the design.
