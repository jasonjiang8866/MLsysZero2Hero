# E02 · Stable softmax for attention

[简体中文](softmax.zh-CN.md) · [RMSNorm lab](README.md) · [Course map](../../docs/curriculum.md)

One query can attend to two keys. A third key is hidden. The scores are `[1000, 1000, −∞]`. Predict the probabilities and the score gradients if the upstream gradient is `[1, −2, 4]`. Then hide all three keys. What should the next layer receive?

## Work one row by hand

For finite scores and optional `−∞` masks, take the row maximum $m$, compute $u_i = \exp(x_i - m)$ and divide by $\sum_j u_j$. The example becomes `[1, 1, 0]` before division, so $p$ is `[0.5, 0.5, 0]`. Subtracting the maximum keeps every exponent at or below zero.

Given $g = \partial L / \partial p$, the score gradient is $dx_i = p_i (g_i - \sum_j p_j g_j)$. The weighted mean of the upstream gradient is −0.5, so the answer is `[0.75, −0.75, 0]`. Checking only the gradient of `p.sum()` would miss many bugs because that gradient vanishes for every normalized row.

**Empty rows.** This lab assigns zero output and zero gradient to a fully masked row. Use a safe shift of zero and a safe divisor of one for that row. Subtracting two negative infinities would produce NaN. Inputs containing NaN or positive infinity are outside the exercise.

## Write two kernels

1. In [the Triton implementation](../../src/mlsys_lab/e02_softmax.py), cover the bodies of `_forward` and `_backward`. Keep one program per row. Use FP32 reductions and return the input dtype. The exercise supports nonempty FP16 or FP32 matrices up to 4,096 columns and first-order gradients.
2. For a row of 1,000 scores, load 1,024 lanes. Which value should the last 24 contribute to the maximum? Try zero with an all-negative row and predict how the denominator changes. Use `−∞` for invalid forward loads and zero for invalid backward loads.
3. Save the output for backward. Read the upstream gradient using its own strides. An expanded gradient can have a row stride of zero. Run the [tests](../../tests/test_e02.py) and explain why a masked score gets zero gradient even when its upstream gradient is nonzero.

## Run and submit

Use Linux and Python 3.12 with PyTorch 2.9.0, Triton 3.5.0, NumPy and pytest. The CPU wheel of PyTorch works for interpreter checks. From the repository root, choose a new output file for each run.

```bash
TRITON_INTERPRET=1 OMP_NUM_THREADS=1 PYTHONPATH=src python -m pytest -q tests/test_e02.py -k softmax
TRITON_INTERPRET=1 OMP_NUM_THREADS=1 PYTHONPATH=src python -m mlsys_lab.e02_softmax_lab --device cpu --output out/softmax-cpu.json
```

The tests exercise masks, large scores, width limits and strided gradients. The runner checks ten finite-input cases against CPU FP64 PyTorch and autograd. Compare FP16 and FP32 at widths 1,024 and 1,000. Check that the stride-1 and stride-2 cases at 64 × 1,000 have matching input and gradient hashes.

For forward timing on an NVIDIA GPU, use CUDA-enabled PyTorch and a shell with `TRITON_INTERPRET` unset.

```bash
git rev-parse HEAD
PYTHONPATH=src python -m mlsys_lab.e02_softmax_lab --device cuda --output out/softmax-cuda.json
```

Submit the JSON, revision, maximum forward and gradient errors, and an explanation of the fully masked case. For CUDA include the ratio of PyTorch to Triton median latency. Each median uses seven CUDA-event samples of 20 calls each, alternating method order after warm-up. The baseline is `torch.softmax` on finite rows. Timing covers the forward call including any layout conversion, so report a slowdown if you see one.

**Bridge to blockwise attention.** Split `[0, 0, 2]` after the second score. The first block has maximum 0 and denominator 2. When the maximum becomes 2, rescale the old denominator by $\exp(0-2)$ before adding 1. Derive the same correction for a running weighted sum of value vectors.
