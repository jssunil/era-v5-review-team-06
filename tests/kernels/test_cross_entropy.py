"""triton_cross_entropy.py (FusedLinearCrossEntropyLoss) against a float64 linear + softcap + CE reference.

Team 6 review: the kernel had no test in this repository. Cases: V a multiple of the 8192 block and not, softcap on and
off, targets outside the vocabulary, eval under no_grad, a second backward, all targets ignored, no rows.
Run: PYTHONPATH=. python -m pytest -q tests/kernels/test_cross_entropy.py"""
import pytest
import torch
import torch.nn.functional as F

from tests.helpers import CUDA, rel, requires_cuda

pytestmark = requires_cuda
DEV = "cuda"
if CUDA:
    from v5.kernels.triton_cross_entropy import FusedLinearCrossEntropyLoss


def _ref(h, W, y, cap):
    z = h.double() @ W.double().t()
    if cap:
        z = cap * torch.tanh(z / cap)
    return F.cross_entropy(z, y, ignore_index=-100)


def _both(h, W, y, cap):
    """(loss, dh, dW) of the kernel and of the fp64 reference."""
    out = []
    for fn, dt in ((lambda a, b: FusedLinearCrossEntropyLoss(softcap=cap)(a, b, y), None),
                   (lambda a, b: _ref(a, b, y, cap), torch.float64)):
        a = (h.to(dt) if dt else h).detach().clone().requires_grad_(True)
        b = (W.to(dt) if dt else W).detach().clone().requires_grad_(True)
        loss = fn(a, b)
        loss.backward()
        out.append((loss.detach(), a.grad, b.grad))
    return out


@pytest.mark.parametrize("V", [8192, 50257])
@pytest.mark.parametrize("cap", [0.0, 15.0])
def test_fp32_matches_fp64(V, cap):
    g = torch.Generator(device=DEV).manual_seed(0)
    h = torch.randn(256, 64, device=DEV, generator=g)
    W = torch.randn(V, 64, device=DEV, generator=g) * 0.1
    y = torch.randint(0, V, (256,), device=DEV, generator=g)
    (l, dh, dW), (l64, dh64, dW64) = _both(h, W, y, cap)
    assert abs(float(l.double() - l64)) < 1e-5
    assert rel(dh, dh64) < 1e-5 and rel(dW, dW64) < 1e-5


@pytest.mark.parametrize("V", [50257, 65537])
def test_softcap_padding_adds_no_mass(V):
    """V not a multiple of the block: padded columns load -inf, and the softcap turned them into -cap (each adds
    exp(-cap - m) to the sum). Logits near -14 make the padding visible; at normal logits the bias is about 1e-7."""
    N, H = 64, 64
    h = torch.ones(N, H, device=DEV)
    W = torch.full((V, H), -14.0 / H, device=DEV)
    W[: V // 2] += torch.randn(V // 2, H, device=DEV) * 1e-3
    y = torch.randint(0, V, (N,), device=DEV)
    loss = FusedLinearCrossEntropyLoss(softcap=15.0)(h, W, y)
    assert abs(float(loss.double() - _ref(h, W, y, 15.0))) < 1e-5


@pytest.mark.parametrize("bad", [1000, -3])
def test_target_outside_vocab_raises(bad):
    V = 1000
    h, W = torch.randn(4, 32, device=DEV), torch.randn(V, 32, device=DEV)
    y = torch.tensor([0, 1, bad, 2], device=DEV)
    with pytest.raises(ValueError):
        FusedLinearCrossEntropyLoss()(h, W, y)


def test_no_grad_eval_builds_no_weight_gradient():
    """A parameter keeps requires_grad=True under torch.no_grad(): the forward must not build grad_weight then."""
    V, H, N = 65536, 1024, 2048
    W = torch.nn.Parameter(torch.randn(V, H, device=DEV, dtype=torch.bfloat16) * 0.03)
    h = torch.randn(N, H, device=DEV, dtype=torch.bfloat16)
    y = torch.randint(0, V, (N,), device=DEV)
    fn = FusedLinearCrossEntropyLoss(softcap=15.0)
    peaks = []
    for w in (W, W.detach()):
        with torch.no_grad():
            fn(h, w, y)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        with torch.no_grad():
            lw = fn(h, w, y)
        torch.cuda.synchronize()
        peaks.append(torch.cuda.max_memory_allocated() - base)
        assert not lw.requires_grad
    assert peaks[0] - peaks[1] < 0.1 * W.numel() * W.element_size()


def test_second_backward_gives_the_same_gradient():
    """backward scaled the saved gradients in place, so a retained graph could not be backpropagated twice."""
    V, H, N = 1000, 32, 16
    W = torch.randn(V, H, device=DEV, requires_grad=True)
    h = torch.randn(N, H, device=DEV, requires_grad=True)
    y = torch.randint(0, V, (N,), device=DEV)
    loss = FusedLinearCrossEntropyLoss()(h, W, y) * 2.0
    loss.backward(retain_graph=True)
    g1 = h.grad.clone()
    h.grad = None
    loss.backward()
    assert torch.equal(h.grad, g1)


def test_all_ignored_and_no_rows():
    V, H = 1000, 32
    W = torch.randn(V, H, device=DEV, requires_grad=True)
    for N in (8, 0):
        h = torch.randn(N, H, device=DEV, requires_grad=True)
        loss = FusedLinearCrossEntropyLoss()(h, W, torch.full((N,), -100, device=DEV))
        loss.backward()
        assert float(loss) == 0.0
        assert float(W.grad.abs().max()) == 0.0
        W.grad = None
