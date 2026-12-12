"""Use TRITON_INTERPRET=1 with torch/triton installed for CPU kernel validation."""

import os

import pytest

from mlsys_lab import e02


@pytest.fixture
def runtime():
    torch = pytest.importorskip("torch")
    pytest.importorskip("triton")
    interpret = os.environ.get("TRITON_INTERPRET") == "1"
    if not interpret and not torch.cuda.is_available():
        pytest.skip("Use TRITON_INTERPRET=1 or a CUDA device")
    device = "cpu" if interpret else "cuda"
    return torch, device


@pytest.mark.parametrize("dtype", e02.TOLERANCES)
@pytest.mark.parametrize("rows,width,step", e02.CASES)
def test_rmsnorm_matrix(rows, width, step, dtype, runtime):
    torch, device = runtime
    x, weight = e02.inputs(torch, rows, width, step, getattr(torch, dtype), device)
    assert x.stride() == (width * step, step)
    if rows > 1:
        x[0].zero_()
        x[1].fill_(1e-4)
        x[2].fill_(-512)  # Squaring in FP16 would overflow.
    expected = e02.reference(torch, x, weight)
    for impl in (e02.eager, e02.fused):
        output = impl(torch, x, weight)
        assert output.dtype == x.dtype and output.shape == x.shape
        e02.compare(torch, output, expected, e02.TOLERANCES[dtype])


@pytest.mark.parametrize("dtype", e02.TOLERANCES)
@pytest.mark.parametrize("rows,width,step", e02.CASES)
def test_softmax_matrix(rows, width, step, dtype, runtime):
    from mlsys_lab.e02_softmax_lab import check

    torch, device = runtime
    x, _ = e02.inputs(torch, rows, width, step, getattr(torch, dtype), device)
    grad = torch.linspace(-2, 1, width * 2, device=device, dtype=x.dtype)[1::2].expand(rows, -1)
    assert grad.stride(1) == 2
    check(torch, x, grad)


@pytest.mark.parametrize("dtype", e02.TOLERANCES)
def test_softmax_masks_and_extremes(dtype, runtime):
    from mlsys_lab.e02_softmax import softmax
    from mlsys_lab.e02_softmax_lab import check

    torch, device = runtime
    mask = -float("inf")
    scores = torch.tensor(
        [[1000, 1000, mask], [-1000, mask, -1001], [mask, mask, mask], [mask, 3, mask]],
        dtype=getattr(torch, dtype),
        device=device,
    )
    grad = torch.tensor([1, -2, 4], device=device, dtype=scores.dtype).expand_as(scores)
    check(torch, scores, grad)
    scores.requires_grad_()
    p = softmax(scores)
    (dx,) = torch.autograd.grad(p, scores, grad)
    masked = torch.isneginf(scores)
    assert p.dtype == dx.dtype == scores.dtype
    assert torch.count_nonzero(p[masked]) == torch.count_nonzero(dx[masked]) == 0
    torch.testing.assert_close(p[0], scores.new_tensor([0.5, 0.5, 0]))
    torch.testing.assert_close(dx[0], scores.new_tensor([0.75, -0.75, 0]))


def test_softmax_width_limits(runtime):
    from mlsys_lab.e02_softmax import softmax

    torch, device = runtime
    for width in (1, 4096):
        x = torch.zeros((2, width), device=device, requires_grad=True)
        y = softmax(x)
        torch.testing.assert_close(y, torch.full_like(x, 1 / width))
        y.sum().backward()
        assert torch.count_nonzero(x.grad) == 0
    for shape in [(2, 0), (0, 3), (2, 4097), (2, 3, 4)]:
        with pytest.raises(ValueError, match="width"):
            softmax(torch.empty(shape, device=device))
    with pytest.raises(TypeError, match="float16 or float32"):
        softmax(torch.ones((2, 3), device=device, dtype=torch.int32))
