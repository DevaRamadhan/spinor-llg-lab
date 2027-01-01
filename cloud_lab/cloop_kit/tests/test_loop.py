"""Tests for the loop machinery. These are the plan's five pre-Stage-2 tests plus checks of
the paper's protocol (detached start state, tied scalars, bridge) and the v1.1 audit fixes
(step-0 scaling, core re-init, FRESH decode states, readout scale, NCCL device, routing).
Run them again after wiring in C's blocks: build the arms with block_factory or
stack_factory (plus core_out_suffixes) and keep every assertion."""
import copy
import math
import pickle

import pytest
import torch
import torch.nn.functional as F

from cloop import config as C
from cloop.depth import DepthSampler, depth_seed
from cloop.diagnostics import SpikeMonitor, summarize_run
from cloop.depth import broadcast_device
from cloop.diagnostics import pass_trace
from cloop.loop import (FRESH, CycleBridge, LoopCore, is_fresh, loop_param_lr,
                        loop_param_names, reference_param_groups, rms)
from cloop.models import (RefSpec, build_l_compute, build_l_param, build_plain,
                          build_tiny_twins, check_param_budget, core_slice, l_compute_p,
                          l_param_sizes, make_block, non_embedding_params)

SPEC = RefSpec(vocab=40, d=64, n_blocks=12, dp2_heads=2, dp2_dk=8, dp2_dv=8,
               win_q_heads=2, win_kv_heads=1, win_d_head=8, window=5)


@pytest.fixture(autouse=True)
def float64():
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(old)


def tokens(B=2, T=14, seed=0, vocab=SPEC.vocab):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, vocab, (B, T), generator=g)


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def lm_loss(model, idx, **kw):
    logits = model(idx[:, :-1], **kw)
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), idx[:, 1:].reshape(-1))


# --- building blocks -------------------------------------------------------------------

def test_rms_has_unit_mean_square():
    x = torch.randn(3, 5, 64) * 7.0
    assert torch.allclose(rms(x).pow(2).mean(-1), torch.ones(3, 5), atol=1e-6)


def test_bridge_is_identity_at_start():
    b = CycleBridge(64)
    s = torch.randn(2, 3, 64)
    assert torch.equal(b.matrix(), torch.eye(32).expand(2, 32, 32))
    assert torch.allclose(b(s), s, atol=1e-14)
    assert b.deviation().abs().max() < 1e-14


def test_bridge_is_orthogonal_after_training_moves_it():
    b = CycleBridge(64)
    with torch.no_grad():
        b.A.normal_(std=0.5)
    s = torch.randn(4, 7, 64)
    Q = b.matrix()
    assert torch.allclose(Q @ Q.transpose(-1, -2), torch.eye(32).expand(2, 32, 32), atol=1e-10)
    assert torch.allclose(b(s).norm(dim=-1), s.norm(dim=-1), atol=1e-10)


def test_scalars_start_at_the_calibrated_values_and_are_shared_by_passes():
    m = build_l_param(SPEC, seed=0)
    ga, gm, lam = m.core.scalars()
    assert (C.INIT_GAMMA, C.INIT_LAMBDA) == (0.20, 0.25)
    for t, want in ((ga, C.INIT_GAMMA), (gm, C.INIT_GAMMA), (lam, C.INIT_LAMBDA)):
        assert t.shape == (C.CORE_BLOCKS,)
        assert torch.allclose(t, torch.full_like(t, want), atol=1e-12)


# --- test 1 of the plan: decode parity -------------------------------------------------

@pytest.mark.parametrize("R", [1, 4, 8])
def test_decode_parity_loop(R):
    m = build_l_param(SPEC, seed=1).eval()
    idx = tokens(T=13)                    # longer than the window, so the band matters
    par = m(idx, R=R)
    cache, outs = m.init_cache(R), []
    for t in range(idx.shape[1]):
        lo, cache = m.decode_step(idx[:, t:t + 1], cache)
        outs.append(lo)
    assert (par - torch.cat(outs, 1)).abs().max().item() < 1e-9


def test_decode_parity_with_chunked_prefill():
    m = build_l_param(SPEC, seed=1).eval()
    idx = tokens(T=13)
    par = m(idx, R=4)
    cache = m.init_cache(4)
    first, cache = m.decode_step(idx[:, :6], cache)
    rest = []
    for t in range(6, idx.shape[1]):
        lo, cache = m.decode_step(idx[:, t:t + 1], cache)
        rest.append(lo)
    assert (par - torch.cat([first] + rest, 1)).abs().max().item() < 1e-9


def test_decode_parity_plain_c24():
    m = build_plain(SPEC, seed=1).eval()
    idx = tokens(T=13)
    par = m(idx)
    cache, outs = m.init_cache(), []
    for t in range(idx.shape[1]):
        lo, cache = m.decode_step(idx[:, t:t + 1], cache)
        outs.append(lo)
    assert (par - torch.cat(outs, 1)).abs().max().item() < 1e-9


# --- test 2 of the plan: passes without gradient add nothing to the graph ---------------

def saved_tensor_count(model, idx, r_pre):
    n = [0]

    def pack(t):
        n[0] += 1
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        model(idx, r_pre=r_pre)
    return n[0]


def test_graph_size_does_not_grow_with_r_pre():
    m = build_l_param(SPEC, seed=2).train()
    idx = tokens()
    counts = {r: saved_tensor_count(m, idx, r) for r in (0, 1, C.R_PRE_MAX)}
    assert min(counts.values()) > 100, counts          # the hook really counts saved tensors
    assert len(set(counts.values())) == 1, counts


def test_training_value_equals_eval_at_r_pre_plus_two():
    m = build_l_param(SPEC, seed=3)
    idx = tokens()
    m.train()
    a = m(idx, r_pre=3)
    m.eval()
    b = m(idx, R=3 + C.R_BPTT)
    assert torch.allclose(a, b, atol=1e-10)


def test_r_pre_changes_the_output():
    m = build_l_param(SPEC, seed=2).train()
    idx = tokens()
    assert (m(idx, r_pre=0) - m(idx, r_pre=3)).abs().max() > 1e-6


# --- test 5 of the plan: gradients --------------------------------------------------------

def test_gradients_reach_every_part():
    m = build_l_param(SPEC, seed=4).train()
    lm_loss(m, tokens(T=15), r_pre=C.R_PRE_MAX).backward()
    parts = {"embedding": m.embed.weight, "prelude": next(m.prelude.parameters()),
             "core block": next(m.core.blocks.parameters()), "gamma_a": m.core.g_a_raw,
             "gamma_m": m.core.g_m_raw, "lambda": m.core.lam_raw, "bridge": m.core.bridge.A,
             "coda": next(m.coda.parameters()), "final norm": m.final_norm.weight}
    for name, p in parts.items():
        assert p.grad is not None, name
        assert torch.isfinite(p.grad).all(), name
        assert p.grad.abs().sum() > 0, name


@pytest.mark.parametrize("r_pre", [0, 3])
def test_no_unused_parameters(r_pre):
    m = build_l_param(SPEC, seed=5).train()
    lm_loss(m, tokens(T=15), r_pre=r_pre).backward()
    unused = [n for n, p in m.named_parameters() if p.requires_grad and p.grad is None]
    assert not unused, unused       # DDP would fail on these


def test_start_state_is_detached_so_prelude_learns_only_through_the_anchor():
    idx = tokens(T=15)
    m = build_l_param(SPEC, seed=6).train()
    with torch.no_grad():
        m.core.lam_raw.fill_(-60.0)     # lambda ~ 1e-26: injection switched off
    lm_loss(m, idx, r_pre=0).backward()
    off = max(p.grad.abs().max().item() for p in m.prelude.parameters())
    m2 = build_l_param(SPEC, seed=6).train()
    lm_loss(m2, idx, r_pre=0).backward()
    on = max(p.grad.abs().max().item() for p in m2.prelude.parameters())
    assert off < 1e-15 < on


# --- test 4 of the plan: parameter count -------------------------------------------------

def test_parameter_count_against_c24():
    lp, c24 = build_l_param(SPEC, seed=7), build_plain(SPEC, seed=7)
    d = SPEC.d
    assert lp.core.stripped_params == 8 * d
    assert n_params(lp) - n_params(c24) == 24 * d + 12


def test_l_param_and_l_compute_layouts():
    assert l_param_sizes(12) == (4, 4) and l_param_sizes(16) == (6, 6) and l_param_sizes(24) == (10, 10)
    assert (l_compute_p(12), l_compute_p(16), l_compute_p(24)) == (1, 2, 6)
    lc = build_l_compute(SPEC, seed=0)
    assert len(lc.prelude) == 1 and len(lc.core.blocks) == 4 and len(lc.coda) == 1
    kinds = [b.kind for b in lc.core.blocks]
    assert kinds == ["D", "D", "W", "D"]           # C24-L12's middle four blocks


# --- test 3 of the plan: resume --------------------------------------------------------------

def _train(model, opt, sampler, steps):
    out = []
    for step in steps:
        r = sampler.draw()
        idx = tokens(T=12, seed=1000 + step)
        opt.zero_grad(set_to_none=True)
        loss = lm_loss(model, idx, r_pre=r)
        loss.backward()
        opt.step()
        out.append(loss.item())
    return out


def _fresh(seed=8):
    m = build_l_param(SPEC, seed=seed).train()
    return m, torch.optim.AdamW(m.parameters(), lr=1e-3), DepthSampler(depth_seed(43))


def test_resume_reproduces_the_unbroken_run():
    m, opt, s = _fresh()
    full = _train(m, opt, s, range(6))
    m, opt, s = _fresh()
    _train(m, opt, s, range(3))
    ck = copy.deepcopy({"model": m.state_dict(), "opt": opt.state_dict(), "depth": s.state_dict()})
    m2, opt2, s2 = _fresh()
    m2.load_state_dict(ck["model"])
    opt2.load_state_dict(ck["opt"])
    s2.load_state_dict(ck["depth"])
    assert _train(m2, opt2, s2, range(3, 6)) == pytest.approx(full[3:], abs=1e-12)


def test_depth_sampler_is_uniform_and_restorable():
    s = DepthSampler(1)
    draws = [s.draw() for _ in range(6000)]
    for v in range(C.R_PRE_MAX + 1):
        assert 850 < draws.count(v) < 1150
    state = s.state_dict()
    nxt = [s.draw() for _ in range(20)]
    s2 = DepthSampler(999)
    s2.load_state_dict(state)
    assert [s2.draw() for _ in range(20)] == nxt


def test_depth_rng_is_separate_from_data_order():
    for seed in C.GATE_SEEDS:
        assert depth_seed(seed) != seed + C.DATA_ORDER_OFFSET


# --- protocol guards -----------------------------------------------------------------------

def test_forward_rejects_wrong_arguments():
    m = build_l_param(SPEC, seed=0)
    idx = tokens()
    m.train()
    with pytest.raises(ValueError):
        m(idx)
    with pytest.raises(ValueError):
        m(idx, R=4)
    m.eval()
    with pytest.raises(ValueError):
        m(idx)


def test_deep_evaluation_stays_finite():
    m = build_l_param(SPEC, seed=0).eval()
    assert torch.isfinite(m(tokens(), R=16)).all()


def test_tiny_twins_start_from_the_same_weights():
    spec = RefSpec(vocab=40, d=64, n_blocks=4, dp2_heads=2, dp2_dk=8, dp2_dv=8,
                   win_q_heads=2, win_kv_heads=1, win_d_head=8, window=5)
    base, loop = build_tiny_twins(spec, seed=3)
    assert torch.equal(base.embed.weight, loop.embed.weight)
    compared = 0
    for b, l in zip(base.blocks, loop.core.blocks):
        for part in ("mixer", "ffn"):
            pairs = zip(getattr(b, part).named_parameters(), getattr(l, part).named_parameters())
            for (nb, pb), (nl, pl) in pairs:
                assert nb == nl and torch.equal(pb, pl), (part, nb)
                compared += 1
    assert compared > 0 and len(loop.prelude) == 0 and len(loop.coda) == 0
    # the redrawn output projections are redrawn identically in both twins
    assert loop.core.reinit_params and base.blocks[0].mixer.o.weight.std() > 0.015


def test_reference_param_groups_route_loop_parameters_to_no_decay():
    m = build_l_param(SPEC, seed=0)
    g = reference_param_groups(m)
    assert set(g) == {"decay", "embeddings", "no_decay"}
    ids = {k: {id(p) for p in v} for k, v in g.items()}
    for p in (m.core.g_a_raw, m.core.g_m_raw, m.core.lam_raw, m.core.bridge.A):
        assert id(p) in ids["no_decay"]
    assert ids["embeddings"] == {id(m.embed.weight)}
    all_ids = [i for v in ids.values() for i in v]
    assert len(all_ids) == len(set(all_ids)) == len(list(m.parameters()))
    assert all(p.ndim == 2 for p in g["decay"])


def test_loop_param_names_are_exactly_the_loop_only_parameters():
    names = loop_param_names(build_l_param(SPEC, seed=0))
    assert sorted(names) == sorted(C.LOOP_PARAM_NAMES)
    assert loop_param_names(build_plain(SPEC, seed=0)) == []
    # C's router must see prelude and coda blocks as blocks (audit finding 5B)
    for name in ("prelude.0.mixer.o.weight", "coda.3.ffn.w2.weight", "core.blocks.1.norm1.weight",
                 "blocks.7.mixer.a.bias"):
        assert name.startswith(C.C_ROUTER_BLOCK_PREFIXES), name


def test_bf16_forward_tracks_fp32():
    torch.set_default_dtype(torch.float32)
    m = build_l_param(SPEC, seed=9).eval()
    idx = tokens()
    ref = m(idx, R=4)
    out = m.to(torch.bfloat16)(idx, R=4).float()
    assert torch.isfinite(out).all()
    assert (out - ref).abs().max() < 0.25 * ref.abs().max() + 0.05


# --- diagnostics ------------------------------------------------------------------------------

def test_summarize_run_reports_every_signal():
    m = build_l_param(SPEC, seed=8).eval()
    out = summarize_run(m, tokens(), R_max=8, r_sweep_bpb={2: 1.000, 4: 0.999},
                        ptq_drift=0.03, c24_ptq_drift=0.005)
    assert len(out["pass_steps"]) == 8
    assert 0 < out["near_zero_min"] < float("inf")
    assert len(out["scalars"]["lambda"]) == C.CORE_BLOCKS
    assert out["window_max_logit_by_pass"] and out["dp2_state_norm_by_pass"]
    assert out["loop_ignored"] and out["ptq_drift_flag"]
    assert "loop_ignored" in out["flags"] and "ptq_drift_flag" in out["flags"]
    assert m.core.record is None


def test_spike_monitor():
    mon = SpikeMonitor(steps=200, warmup=5)
    for _ in range(100):
        assert not mon.update(1.0)
    for _ in range(50):                     # a short spike does not abort
        assert not mon.update(3.0)
    assert not mon.update(1.0)
    stopped = [mon.update(3.0) for _ in range(200)]
    assert stopped[-1] and not any(stopped[:-1])
    assert SpikeMonitor().update(float("nan"))


# --- v1.1: step-0 scaling and initialisation (audit findings 1A, 3B, 4A, 9) ------------------

def test_core_output_projections_are_redrawn_and_everything_else_is_c24s():
    lp, c24 = build_l_param(SPEC, seed=7), build_plain(SPEC, seed=7)
    P, Co = l_param_sizes(SPEC.n_blocks)
    a, b = core_slice(SPEC.n_blocks)
    assert len(lp.core.reinit_params) == 2 * C.CORE_BLOCKS
    assert all(n.endswith(C.REF_CORE_OUT_SUFFIXES) for n in lp.core.reinit_params)
    for mine, theirs in [(lp.prelude[i], c24.blocks[i]) for i in range(P)] + \
                        [(lp.coda[i], c24.blocks[b + i]) for i in range(Co)]:
        for (n1, p1), (n2, p2) in zip(mine.named_parameters(), theirs.named_parameters()):
            assert n1 == n2 and torch.equal(p1, p2), n1     # prelude and coda: C24's init
    redrawn = 0
    for j, blk in enumerate(lp.core.blocks):
        theirs = dict(c24.blocks[a + j].named_parameters())
        for n, p in blk.named_parameters():
            if n.endswith(C.REF_CORE_OUT_SUFFIXES):
                assert not torch.equal(p, theirs[n])
                assert abs(p.std().item() / C.CORE_OUT_STD - 1) < 0.15, n
                redrawn += 1
            else:
                assert torch.equal(p, theirs[n]), n
    assert redrawn == 2 * C.CORE_BLOCKS


def test_core_reinit_fails_loudly_on_a_wrong_suffix():
    blocks = [make_block(k, SPEC) for k in "DDWD"]
    with pytest.raises(ValueError, match="core_out_suffixes"):
        LoopCore(blocks, SPEC.d, core_out_suffixes=("o_proj.weight",))


def test_custom_blocks_must_name_their_output_projections():
    factory = lambda kind, d: make_block(kind, SPEC)       # noqa: E731
    with pytest.raises(ValueError, match="core_out_suffixes"):
        build_l_param(SPEC, seed=0, block_factory=factory)
    m = build_l_param(SPEC, seed=0, block_factory=factory, core_out_suffixes=C.REF_CORE_OUT_SUFFIXES)
    assert len(m.core.reinit_params) == 2 * C.CORE_BLOCKS


def _contraction_and_r_gap(model, idx):
    steps = [t["step"] for t in pass_trace(model, idx, 8)]
    ratio = (steps[-1] / steps[1]) ** (1 / (len(steps) - 2))
    gap = (model(idx, R=8) - model(idx, R=4)).abs().max().item()
    return ratio, gap


def test_the_loop_is_alive_at_step_0():
    """Audit finding 1A: with gamma = lambda = 1 and C's depth-shrunk output projections the
    passes contract about 16x each and R no longer matters (a dead loop)."""
    idx = tokens()
    ratio, gap = _contraction_and_r_gap(build_l_param(SPEC, seed=1).eval(), idx)
    assert 0.6 < ratio < 0.95 and gap > 1e-3, (ratio, gap)
    dead = build_l_param(SPEC, seed=1, init_gamma=1.0, init_lambda=1.0,
                         core_out_std=0.02 / math.sqrt(2 * SPEC.n_blocks)).eval()
    ratio, gap = _contraction_and_r_gap(dead, idx)
    assert ratio < 0.2 and gap < 1e-5, (ratio, gap)


def test_readout_scale_multiplies_the_logits():
    idx = tokens()
    for build, kw in ((build_l_param, {"R": 4}), (build_plain, {})):
        a = build(SPEC, seed=2).eval()(idx, **kw)
        b = build(SPEC, seed=2, readout_scale=384 / 480).eval()(idx, **kw)
        assert torch.allclose(b, a * 0.8, atol=1e-12)


def test_fresh_sentinel_survives_copies_and_is_not_none():
    assert FRESH is not None and is_fresh(FRESH) and not is_fresh(None)
    assert pickle.loads(pickle.dumps(FRESH)) is FRESH
    assert copy.deepcopy(FRESH) is FRESH
    cache = build_l_param(SPEC, seed=0).init_cache(3)
    assert all(is_fresh(st) for row in cache["core"] for st in row)
    assert copy.deepcopy(cache)["core"][0][0] is FRESH


@pytest.mark.parametrize("arm", ["plain", "loop"])
def test_a_block_that_returns_no_state_in_decode_is_an_error(arm):
    m = (build_plain if arm == "plain" else build_l_param)(SPEC, seed=0).eval()
    blk = m.blocks[0] if arm == "plain" else m.core.blocks[0]
    inner = blk.mixer.forward
    blk.mixer.forward = lambda x, state=None: (inner(x, state)[0], None)
    cache = m.init_cache() if arm == "plain" else m.init_cache(2)
    with pytest.raises(RuntimeError, match="no state"):
        m.decode_step(tokens(T=3), cache)
    m(tokens(), **({} if arm == "plain" else {"R": 2}))     # stateless forwards still work


def test_broadcast_device_follows_the_backend(monkeypatch):
    assert broadcast_device("gloo") == torch.device("cpu")
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 3)
    assert broadcast_device("nccl") == torch.device("cuda", 3)


def test_draw_synced_without_a_process_group_is_a_plain_draw():
    a, b = DepthSampler(5), DepthSampler(5)
    assert [a.draw_synced() for _ in range(10)] == [b.draw() for _ in range(10)]


def test_param_budget_check():
    m = build_plain(SPEC, seed=0)
    n = non_embedding_params(m)
    assert n == sum(p.numel() for p in m.parameters()) - SPEC.vocab * SPEC.d
    assert check_param_budget(m, n * 1.01) == n
    with pytest.raises(ValueError, match="FFN widths"):
        check_param_budget(m, n * 1.3)


@pytest.mark.parametrize("build", [build_l_param, build_l_compute])
def test_every_parameter_has_a_route(build):
    """C's router must see every parameter: block prefixes, the embedding, the final norm, or
    an explicit loop-parameter route (the 3-D bridge generator must never reach Muon)."""
    m = build(SPEC, seed=0)
    loop = set(loop_param_names(m))
    for name, p in m.named_parameters():
        routed = (name.startswith(C.C_ROUTER_BLOCK_PREFIXES) or name in loop
                  or name in ("embed.weight", "final_norm.weight"))
        assert routed, name
    assert m.core.bridge.A.ndim == 3 and "core.bridge.A" in loop


def test_loop_parameter_lr_uses_c24s_depth():
    assert loop_param_lr(1e-3, 12) == pytest.approx(1e-3 * math.sqrt(4 / 12))
    assert loop_param_lr(1e-3, 4) == pytest.approx(1e-3)
