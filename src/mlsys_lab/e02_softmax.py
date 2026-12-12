"""Row softmax with -inf masks and a first-order Triton backward pass."""

import os

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable


@triton.jit
def _forward(X, Y, width: tl.constexpr, row_stride, col_stride, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    valid = col < width
    x = tl.load(X + row * row_stride + col * col_stride, valid, other=-float("inf"))
    x = x.to(tl.float32)
    peak = tl.max(x, axis=0)
    # Empty attention rows must avoid both (-inf) - (-inf) and 0 / 0.
    shift = tl.where(peak == -float("inf"), 0.0, peak)
    numer = tl.exp(x - shift)
    denom = tl.sum(numer, axis=0)
    probs = numer / tl.where(denom == 0.0, 1.0, denom)
    tl.store(Y + row * width + col, probs, mask=valid)


@triton.jit
def _backward(Y, DY, DX, width: tl.constexpr, row_stride, col_stride, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    valid = col < width
    offset = row * width + col
    p = tl.load(Y + offset, valid, other=0.0).to(tl.float32)
    g = tl.load(DY + row * row_stride + col * col_stride, valid, other=0.0).to(tl.float32)
    dot = tl.sum(p * g, axis=0)
    tl.store(DX + offset, p * (g - dot), mask=valid)


class _Softmax(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        rows, width = x.shape
        y = torch.empty_like(x, memory_format=torch.contiguous_format)
        _forward[(rows,)](x, y, width, *x.stride(), BLOCK=triton.next_power_of_2(width))
        ctx.save_for_backward(y)
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        (y,) = ctx.saved_tensors
        rows, width = y.shape
        dx = torch.empty_like(y)
        _backward[(rows,)](y, grad, dx, width, *grad.stride(), BLOCK=triton.next_power_of_2(width))
        return dx


def softmax(x):
    """Normalize rows of finite scores with optional -inf masks. Empty rows yield zeros."""
    if x.ndim != 2 or not x.shape[0] or not 1 <= x.shape[1] <= 4096:
        raise ValueError("Expected nonempty rows with width 1 through 4096")
    if x.dtype not in (torch.float16, torch.float32):
        raise TypeError("Expected float16 or float32")
    if x.is_cuda:
        with torch.cuda.device(x.device):
            return _Softmax.apply(x)
    if x.device.type != "cpu" or os.environ.get("TRITON_INTERPRET") != "1":
        raise ValueError("Use CUDA or start Python with TRITON_INTERPRET=1 on CPU")
    return _Softmax.apply(x)
