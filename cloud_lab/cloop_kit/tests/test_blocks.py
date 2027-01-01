"""Tests for the block and loss fixes: DP2 update ordering (v1.1 Part 0) and the strict
expansive check (v1.2), the elementwise window cap at 2.0 before the output projection
(v1.1 finding 3A, v1.2 decision 1), C's DP2 output path and the z-loss."""
import math
import pytest
import torch
import torch.nn.functional as F

from cloop import config as C
from cloop.blocks import ReferenceDP2, ReferenceWindow, dp2_eigenvalue, expansive
from cloop.losses import lm_loss


@pytest.fixture(autouse=True)
def float64():
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(old)


def test_dp2_eigenvalues_of_the_two_orderings():
    assert dp2_eigenvalue(0.5, 1.9) == pytest.approx(0.5 * (1 - 1.9))
    assert dp2_eigenvalue(0.5, 1.9, "spinor_exact") == pytest.approx(0.5 - 1.9)
    with pytest.raises(ValueError):
        dp2_eigenvalue(0.5, 1.0, "other")
    grid = [(g / 100, b / 50) for g in range(101) for b in range(101)]   # gamma in [0,1], beta in [0,2]
    old = sum(abs(dp2_eigenvalue(g, b, "spinor_exact")) > 1 for g, b in grid) / len(grid)
    new = sum(abs(dp2_eigenvalue(g, b)) > 1 for g, b in grid) / len(grid)
    assert new == 0.0 and 0.23 < old < 0.27


def test_reference_dp2_uses_the_gated_deltanet_order():
    """With beta = 1.9 and decay 0.5 the old order multiplies the key direction by -1.4 per
    token; the GDN order by -0.45. Feed one repeated token with v = 0 and check the state."""
    torch.manual_seed(0)
    blk = ReferenceDP2(d=8, n_heads=1, d_k=4, d_v=3, n_h=1)
    with torch.no_grad():
        blk.v.weight.zero_()
        blk.b.weight.zero_()
        blk.b.bias.fill_(torch.logit(torch.tensor(0.95)).item())   # beta = 2 * 0.95 = 1.9
        blk.a.weight.zero_()
        blk.a.bias.zero_()                                          # alpha = 0.5
    x = torch.randn(1, 1, 8).expand(1, 30, 8).contiguous()
    k = F.normalize(F.silu(blk.k(x[:, :1])).view(4), dim=-1)
    u = torch.randn(3)
    S0 = torch.outer(u, k).view(1, 1, 3, 4)
    _, S = blk(x, S0.clone())
    alpha, beta = 0.5, 1.9
    assert torch.allclose(S, S0 * (alpha * (1 - beta)) ** 30, atol=1e-14)
    assert abs(alpha - beta) ** 30 > 1e4                           # what the old order would do


def test_reference_dp2_output_path_defaults_to_cs():
    blk = ReferenceDP2(d=8, n_heads=2, d_k=4, d_v=4)
    assert blk.out_norm is False and blk.gate_kind == "sigmoid"
    with pytest.raises(ValueError):
        ReferenceDP2(d=8, n_heads=2, d_k=4, d_v=4, gate="tanh")


def test_strict_expansive_check():
    assert dp2_eigenvalue(1.0, 2.0) == -1.0 and not expansive(1.0, 2.0)    # exact reflection
    assert expansive(0.5, 1.9, "spinor_exact")                            # old order: -1.4
    assert not expansive(0.5, 1.9)
    f32 = torch.float32
    one = torch.tensor(1.0, dtype=f32)
    g = torch.stack([one, torch.nextafter(one, torch.tensor(0.0, dtype=f32))])
    b = 2 * torch.sigmoid(torch.tensor([16.0, 16.7, 18.0, 30.0], dtype=f32))
    lam = g[:, None] * (1 - b[None, :])                                   # fp32, as a kernel would
    assert lam.dtype == f32
    assert float(lam.min()) >= -1.0 and int((lam == -1.0).sum()) >= 1


def _pre_projection(window, x):
    seen = {}
    h = window.o.register_forward_pre_hook(lambda mod, args: seen.setdefault("a", args[0]))
    y, _ = window(x)
    h.remove()
    return seen["a"], y


@pytest.mark.parametrize("d", [7, 64, 416, 352])       # none of these needs d % 3 == 0
def test_window_cap_is_elementwise_before_the_output_projection(d):
    torch.manual_seed(1)
    capped = ReferenceWindow(d, 2, 1, 8, window=4)
    raw = ReferenceWindow(d, 2, 1, 8, window=4, out_cap=None)
    raw.load_state_dict(capped.state_dict())
    assert capped.out_cap == C.WINDOW_CAP == 2.0
    with torch.no_grad():
        for m in (capped, raw):
            m.v.weight.mul_(50.0)                      # push attention outputs past the cap
    x = torch.randn(2, 6, d)
    a_raw, _ = _pre_projection(raw, x)
    a_cap, y_cap = _pre_projection(capped, x)
    assert a_raw.abs().max() > 2 and a_cap.abs().max() <= 2.0
    assert torch.allclose(a_cap, 2.0 * torch.tanh(a_raw / 2.0), atol=1e-12)
    assert torch.allclose(y_cap, capped.o(a_cap), atol=1e-12)


def _legacy_cap(a, bound=2.0):
    """C's old 3-vector cap on (d/3, 3) triples, kept only to compare against."""
    v = a.reshape(*a.shape[:-1], -1, 3)
    r = v.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    return (bound * torch.tanh(r / bound) * v / r).reshape(a.shape)


def test_elementwise_cap_matches_the_legacy_cap_on_axis_aligned_triples():
    x = torch.zeros(5, 3)
    x[:, 0] = torch.tensor([-6.0, -1.0, 0.3, 2.0, 9.0])
    assert torch.allclose(2.0 * torch.tanh(x / 2.0), _legacy_cap(x), atol=1e-12)
    iso = torch.full((1, 3), 2.0)                      # equal components: elementwise squeezes less
    assert (2.0 * torch.tanh(iso / 2.0)).norm() > _legacy_cap(iso).norm()
    assert math.isclose(float(_legacy_cap(iso).norm()), 2 * math.tanh(math.sqrt(12) / 2), rel_tol=1e-12)


def test_lm_loss_is_cross_entropy_plus_z_loss():
    torch.manual_seed(2)
    logits = torch.randn(2, 5, 11) * 3
    tgt = torch.randint(0, 11, (2, 5))
    tgt[0, 1] = -100
    total, ce, z = lm_loss(logits, tgt)
    keep = tgt.reshape(-1) != -100
    lse = torch.logsumexp(logits.reshape(-1, 11)[keep], dim=-1)
    assert torch.allclose(ce, F.cross_entropy(logits.reshape(-1, 11), tgt.reshape(-1)))
    assert torch.allclose(z, lse.pow(2).mean())
    assert torch.allclose(total, ce + C.Z_LOSS * z) and C.Z_LOSS == 1e-4


def test_lm_loss_runs_in_fp32_for_bf16_logits_and_has_gradients():
    logits = (torch.randn(3, 4, 9) * 2).to(torch.bfloat16).requires_grad_()
    total, ce, z = lm_loss(logits, torch.randint(0, 9, (3, 4)))
    assert total.dtype == torch.float32 and torch.isfinite(total)
    total.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad.float()).all()
