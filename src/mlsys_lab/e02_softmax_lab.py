"""Check softmax values and gradients, then benchmark finite rows on CUDA."""

import argparse
import hashlib
import json
import os
from functools import partial
from pathlib import Path
from statistics import median

from . import e02


def reference(torch, scores):
    """An empty row has zero probability and zero derivative by lab convention."""
    empty = torch.isneginf(scores).all(dim=1, keepdim=True)
    safe = scores.masked_fill(empty, 0.0)
    return torch.softmax(safe, dim=1).masked_fill(empty, 0.0)


def check(torch, scores, grad):
    from .e02_softmax import softmax

    x = scores.detach().requires_grad_()
    ref = scores.detach().cpu().double().requires_grad_()
    expected = reference(torch, ref)
    (expected_dx,) = torch.autograd.grad(expected, ref, grad.cpu().double())
    y = softmax(x)
    (dx,) = torch.autograd.grad(y, x, grad)
    tol = e02.TOLERANCES["float16" if scores.dtype == torch.float16 else "float32"]
    return {
        "forward": e02.compare(torch, y.detach(), expected.detach(), tol),
        "backward": e02.compare(torch, dx, expected_dx, tol),
    }


def run(device):
    import torch
    import triton

    from .e02_softmax import softmax

    interpret = os.environ.get("TRITON_INTERPRET") == "1"
    if device == "cpu" and not interpret:
        raise ValueError("Start Python with TRITON_INTERPRET=1 for CPU checks")
    if device == "cuda" and (interpret or not torch.cuda.is_available()):
        raise ValueError("CUDA timing requires a GPU with the Triton interpreter disabled")
    report = {
        "device": torch.cuda.get_device_name() if device == "cuda" else "cpu-interpreter",
        "torch": torch.__version__,
        "triton": triton.__version__,
        "seed": e02.SEED,
        "gradient_seed": e02.SEED + 1,
        "source_sha256": {
            name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            for name in ("e02.py", "e02_softmax.py", "e02_softmax_lab.py")
        },
        "cases": [],
    }
    if device == "cuda":
        report.update(cuda=torch.version.cuda, repeats=e02.REPEATS, calls_per_sample=e02.BATCH)
    for dtype in e02.TOLERANCES:
        for rows, width, step in e02.CASES:
            x, _ = e02.inputs(torch, rows, width, step, getattr(torch, dtype), device)
            generator = torch.Generator().manual_seed(report["gradient_seed"])
            grad = torch.randn(x.shape, generator=generator).to(x)
            case = {
                "dtype": dtype,
                "shape": list(x.shape),
                "strides": list(x.stride()),
                "input_sha256": hashlib.sha256(x.cpu().contiguous().numpy().tobytes()).hexdigest(),
                "gradient_sha256": hashlib.sha256(grad.cpu().numpy().tobytes()).hexdigest(),
                **check(torch, x, grad),
            }
            case["torch_forward"] = e02.compare(
                torch,
                torch.softmax(x, dim=1),
                torch.softmax(x.cpu().double(), dim=1),
                e02.TOLERANCES[dtype],
            )
            if device == "cuda":
                methods = {"torch": partial(torch.softmax, x, dim=1), "triton": partial(softmax, x)}
                samples = e02.measure(torch, methods)
                case["forward_timing"] = {
                    name: {"samples_us": values, "median_us": median(values)}
                    for name, values in samples.items()
                }
            report["cases"].append(case)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = run(args.device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        stream.write(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
