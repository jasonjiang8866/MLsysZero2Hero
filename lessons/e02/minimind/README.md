# E02 advanced · From RMSNorm to MiniMind prefill throughput

[简体中文](README.zh-CN.md) · [E02 forward lab](../README.md) · [Data and revisions](data/SOURCES.md)

**Continue to [Case II · CUDA Graph replay](graph_replay/README.md).** Compare eager, static eager and replay on a different physical RTX 4090 using the December 15 study.

**Research question**  How can a 46% drop in isolated latency coexist with less than 0.5% higher prefill throughput? Use two RTX 4090 archives to decide which measurements belong in the same calculation.

Prerequisites are Python, [RMSNorm fusion](../README.md) and medians. This T0 exercise uses the Python 3.12 standard library and two archived runs in this repository. No package installation, weights or GPU are needed.

**Make a prediction.** Each of MiniMind's eight decoder blocks replaces two norms. Could you predict the saving in a full forward by multiplying the isolated gap by 16? Write down the assumptions first. For a blind attempt, start with the assignment below and edit [exercise.py](exercise.py).

## Run

Start at the repository root. Stay in the lesson directory for subsequent commands.

```sh
cd lessons/e02/minimind
python -m unittest -v test_lab
python check_work.py --reference
python analyze.py
```

The last command rebuilds the tables and figures with the reference implementation. Open `out/e02-minimind/RMSNorm-Lab.html` relative to the repository root, select EN and change sequence length. Check your work after each function. Unfinished TODOs are reported separately. Once all checks pass, generate your own outputs.

```sh
python check_work.py
python analyze.py --student --out ../../../out/e02-minimind-student
```

## Inspect your first pair

```python
from evidence import load_mini, mini_arms, load_e02

r = load_mini()
a, b = mini_arms(r, 128, "prefill")
print(a[0], b[0], a[0] - b[0])  # µs
cases, traces = load_e02()
m = cases[0]["methods"]["eager"]
print(m["samples_us"], len(traces[m["trace"]]))
```

The final number counts raw events. You will filter GPU kernels yourself. Match by experiment, scope, shape, precision, stride and original index as applicable. The operator and the forward were timed in separate loops. An equal index across these loops does not form a pair.

## Assignment

1. **A1 · Units and pairs**. Implement `paired` for arm medians, unscaled MAD, speedup, signed latency change, fixed-work throughput gain and within-pair differences. Compare a difference of medians with a median of differences. Reproduce tokens/s at each length. MiniMind stores ms per call and E02 stores µs per call.
2. **A2 · Order**. Split AB and BA in `by_order` using the original zero-based index. A is native or eager, B is Triton or fused. Always compute A−B. Count ties separately. Explain why identical win counts at two lengths leave uncertainty.
3. **A3 · Sensitivity**. In `block_deltas`, average adjacent AB and BA differences. Report the median and number of positive values among 15 blocks. Under which position effect does blocking help? Try seven pairs and explain why dropping the last one changes the evidence.
4. **B1 · Amdahl**. Implement `amdahl`. Try f=0, 1%, 5%, 100% and a local slowdown. With f=1%, what is the gain ceiling if the entire component disappears?
5. **B2 · Extrapolation and inversion**. In `scenarios` use only the two MiniMind summaries from the same length. Calculate 16 times the isolated saving, the implied baseline share, predicted throughput change and equivalent share fitted to observations. List the necessary assumptions.
6. **C · Trace audit**. In `kernels`, return the valid events in time order. Recompute seven paired measurements for each of ten cases. Inspect conversion events at FP16, 64×1024, s1 and compare strides at 64×1000. Identify what the evidence can establish.
7. **D · Review decision**. Write three sentences covering the observation, limitation and next design. Distinguish prefill, decode and online serving. This lab ends at design.

## Check your work

[Bilingual answers and five plots](ANSWERS.md) · [Reference implementation](solution.py) · [Regression suite](test_lab.py)

Inspect the two datasets separately under `out/e02-minimind/` at the repository root.

- `minimind_pairs.csv` has 120 rows grouped by S and scope. `e02_pairs.csv` has 70 rows grouped by case. Compute with the original full-precision data.
- `e02_cases.csv` covers all ten cases. `trace_inventory.csv` lists 20 files with their SHA-256 hashes. In `results.json` times are in µs, percentages use a scale of 100 and f is a fraction.

Optionally run `node test_controls.cjs ../../../out/e02-minimind/RMSNorm-Lab.html` with Node.js built-ins. It checks the guide's logic with simulated elements, independent of browser layout.
