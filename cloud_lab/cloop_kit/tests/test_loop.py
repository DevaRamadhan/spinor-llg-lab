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
                          build_tiny_twins, check_param_budget, choose_gamma, core_slice,
                          step0_growth,
                          default_calibration_batch, l_compute_p, l_param_sizes, make_block,
                          measure_rho, non_embedding_params)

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
    assert (C.INIT_GAMMA, C.INIT_LAMBDA, C.BRANCH_NORM) == (0.1, 0.5, True)
    assert C.INIT_GAMMA * C.INIT_LAMBDA == pytest.approx(C.ANCHOR) and C.ANCHOR == pytest.approx(0.2 * 0.25)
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
    assert n_params(lp) - n_params(c24) == 24 * d + 12 + 1    # + the exit scale (v1.2)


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


TINY4 = RefSpec(vocab=40, d=64, n_blocks=4, dp2_heads=2, dp2_dk=8, dp2_dv=8,
                win_q_heads=2, win_kv_heads=1, win_d_head=8, window=5)


def test_tiny_twins_share_every_weight_but_the_plain_twins_output_projections():
    """Kit v1.2.2: the unlooped twin's output projections are redrawn at TINY_PLAIN_OUT_STD
    (Stage 0b A2's init); the loop twin keeps the blocks' own init (Stage 0c 5B). Everything
    else is shared."""
    base, loop = build_tiny_twins(TINY4, seed=3)
    fresh = build_plain(TINY4, seed=3)
    assert torch.equal(base.embed.weight, loop.embed.weight)
    compared = redrawn = 0
    for b, l, f in zip(base.blocks, loop.core.blocks, fresh.blocks):
        for part in ("mixer", "ffn"):
            trip = zip(getattr(b, part).named_parameters(), getattr(l, part).named_parameters(),
                       getattr(f, part).named_parameters())
            for (nb, pb), (nl, pl), (_, pf) in trip:
                assert nb == nl and torch.equal(pl, pf), (part, nb)        # loop twin: blocks' own init
                if f"{part}.{nb}".endswith(C.REF_CORE_OUT_SUFFIXES):
                    assert abs(pb.std().item() / C.TINY_PLAIN_OUT_STD - 1) < 0.15, nb
                    redrawn += 1
                else:
                    assert torch.equal(pb, pf), (part, nb)                 # shared with the loop twin
                compared += 1
    assert redrawn == 2 * TINY4.n_blocks and compared > redrawn
    assert loop.core.reinit_params == [] and loop.core.branch_norm
    assert len(loop.prelude) == 0 and len(loop.coda) == 0 and loop.exit_log_scale is None
    assert loop.rho is None


def test_tiny_twins_with_plain_out_std_none_are_the_v12_twins():
    base, loop = build_tiny_twins(TINY4, seed=3, plain_out_std=None)
    fresh = build_plain(TINY4, seed=3)
    for (n, pb), (_, pf) in zip(base.named_parameters(), fresh.named_parameters()):
        assert torch.equal(pb, pf), n
    for b, l in zip(fresh.blocks, loop.core.blocks):
        for part in ("mixer", "ffn"):
            for (n, p1), (_, p2) in zip(getattr(b, part).named_parameters(),
                                        getattr(l, part).named_parameters()):
                assert torch.equal(p1, p2), (part, n)
    assert loop.core.reinit_params == []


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
    """A full bf16 cast stays finite at every depth, and at the evaluation depth its error is of
    the order of C24's own bf16 error at the same shape. At step 0 the v1.2 core map is mildly
    expansive (perturbations grow ~1.3x a pass at this shape), so the error grows with R; after
    training, depth robustness is what G2 measures."""
    torch.set_default_dtype(torch.float32)
    idx = tokens()
    with torch.no_grad():
        c24 = build_plain(SPEC, seed=9).eval()
        c24_err = float((c24.to(torch.bfloat16)(idx).float() - build_plain(SPEC, seed=9)(idx)).abs().max())
        m = build_l_param(SPEC, seed=9).eval()
        ref = m(idx, R=C.R_EVAL)
        m16 = copy.deepcopy(m).to(torch.bfloat16)
        out = m16(idx, R=C.R_EVAL).float()
        assert all(torch.isfinite(m16(idx, R=R)).all() for R in (8, 16))
    assert torch.isfinite(out).all()
    assert float((out - ref).abs().max()) < 2.0 * c24_err + 0.05, (float((out - ref).abs().max()), c24_err)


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

def test_every_block_keeps_c24s_initialisation():
    lp, c24 = build_l_param(SPEC, seed=7), build_plain(SPEC, seed=7)
    P, Co = l_param_sizes(SPEC.n_blocks)
    a, b = core_slice(SPEC.n_blocks)
    assert lp.core.reinit_params == []
    pairs = [(lp.prelude[i], c24.blocks[i]) for i in range(P)] + \
            [(lp.core.blocks[j], c24.blocks[a + j]) for j in range(C.CORE_BLOCKS)] + \
            [(lp.coda[i], c24.blocks[b + i]) for i in range(Co)]
    for mine, theirs in pairs:
        theirs = dict(theirs.named_parameters())
        for n, p in mine.named_parameters():
            assert torch.equal(p, theirs[n]), n


def test_core_out_std_still_redraws_the_output_projections_on_request():
    lp, c24 = build_l_param(SPEC, seed=7, core_out_std=0.01), build_plain(SPEC, seed=7)
    a, _ = core_slice(SPEC.n_blocks)
    assert len(lp.core.reinit_params) == 2 * C.CORE_BLOCKS
    for j, blk in enumerate(lp.core.blocks):
        theirs = dict(c24.blocks[a + j].named_parameters())
        for n, p in blk.named_parameters():
            if n.endswith(C.REF_CORE_OUT_SUFFIXES):
                assert abs(p.std().item() / 0.01 - 1) < 0.15, n
            else:
                assert torch.equal(p, theirs[n]), n


def test_core_reinit_fails_loudly_on_a_wrong_suffix():
    blocks = [make_block(k, SPEC) for k in "DDWD"]
    with pytest.raises(ValueError, match="core_out_suffixes"):
        LoopCore(blocks, SPEC.d, core_out_suffixes=("o_proj.weight",), core_out_std=0.01)
    with pytest.raises(ValueError, match="core_out_suffixes"):
        LoopCore([make_block(k, SPEC) for k in "DDWD"], SPEC.d, core_out_suffixes=None,
                 core_out_std=0.01)


def test_custom_blocks_calibrate_the_exit_scale_on_real_data():
    factory = lambda kind, d: make_block(kind, SPEC)       # noqa: E731
    with pytest.raises(ValueError, match="calib_idx"):
        build_l_param(SPEC, seed=0, block_factory=factory)
    m = build_l_param(SPEC, seed=0, block_factory=factory, calib_idx=tokens(T=9))
    assert m.core.reinit_params == [] and m.rho > 0
    m2 = build_l_param(SPEC, seed=0, block_factory=factory, rho=0.5)
    assert m2.rho == pytest.approx(0.5) and float(m2.exit_log_scale.detach().exp()) == pytest.approx(0.5)
    # a redraw needs the projections' names; the tiny twins need no calibration at all
    with pytest.raises(ValueError, match="core_out_suffixes"):
        build_l_param(SPEC, seed=0, block_factory=factory, rho=0.5, core_out_std=0.01)
    spec4 = RefSpec(vocab=40, d=64, n_blocks=4, dp2_heads=2, dp2_dk=8, dp2_dv=8,
                    win_q_heads=2, win_kv_heads=1, win_d_head=8, window=5)
    fac4 = lambda kind, d: make_block(kind, spec4)        # noqa: E731
    with pytest.raises(ValueError, match="core_out_suffixes"):
        build_tiny_twins(spec4, seed=0, block_factory=fac4)   # the plain twin's redraw needs the names
    build_tiny_twins(spec4, seed=0, block_factory=fac4, core_out_suffixes=C.REF_CORE_OUT_SUFFIXES)
    build_tiny_twins(spec4, seed=0, block_factory=fac4, plain_out_std=None)


def _contraction_and_r_gap(model, idx):
    steps = [t["step"] for t in pass_trace(model, idx, 8)]
    ratio = (steps[-1] / steps[1]) ** (1 / (len(steps) - 2))
    gap = (model(idx, R=8) - model(idx, R=4)).abs().max().item()
    return ratio, gap


def test_the_loop_is_alive_at_step_0():
    """Audit finding 1A: with gamma = lambda = 1 and C's depth-shrunk output projections the
    v1.0 passes contracted about 16x each and R no longer mattered (a dead loop). With branch
    normalisation every step is gamma, so the same initialisation is alive."""
    idx = tokens()
    ratio, gap = _contraction_and_r_gap(build_l_param(SPEC, seed=1).eval(), idx)
    assert 0.6 < ratio < 1.1 and gap > 1e-3, (ratio, gap)
    v10 = dict(init_gamma=1.0, init_lambda=1.0, core_out_std=0.02 / math.sqrt(2 * SPEC.n_blocks))
    dead = build_l_param(SPEC, seed=1, branch_norm=False, exit_rescale=False, **v10).eval()
    ratio, gap = _contraction_and_r_gap(dead, idx)
    assert ratio < 0.2 and gap < 1e-5, (ratio, gap)
    revived = build_l_param(SPEC, seed=1, **v10).eval()
    ratio, gap = _contraction_and_r_gap(revived, idx)
    assert 0.6 < ratio < 1.1 and gap > 1e-3, (ratio, gap)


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


# --- v1.2: branch normalisation and exit scale (Stage 0b finding 3) -------------------------

V11 = dict(branch_norm=False, core_out_std=0.02, exit_rescale=False)    # the v1.1 arm


def test_rho_is_the_unlooped_counterparts_residual_rms_where_the_core_ends():
    lp, c24 = build_l_param(SPEC, seed=4), build_plain(SPEC, seed=4)
    a, b = core_slice(SPEC.n_blocks)
    calib = default_calibration_batch(SPEC, 4)
    assert lp.rho == pytest.approx(measure_rho(c24.embed, list(c24.blocks), calib, b))
    assert float(lp.exit_log_scale.detach().exp()) == pytest.approx(lp.rho)
    lc = build_l_compute(SPEC, seed=4)
    p = l_compute_p(SPEC.n_blocks)
    own = list(c24.blocks[:p]) + list(c24.blocks[a:b]) + list(c24.blocks[SPEC.n_blocks - p:])
    assert lc.rho == pytest.approx(measure_rho(c24.embed, own, calib, p + C.CORE_BLOCKS))
    old = build_l_param(SPEC, seed=4, **V11)
    assert old.exit_log_scale is None and old.rho is None


def _scale_out_projections(model, factor):
    with torch.no_grad():
        for blk in model.core.blocks:
            for n, p in blk.named_parameters():
                if n.endswith(C.REF_CORE_OUT_SUFFIXES):
                    p.mul_(factor)


def test_branch_norm_makes_the_core_blind_to_its_output_projections_scale():
    """v1.2: a step is gamma whatever the weights' scale, so scaling every core output
    projection leaves the forward pass unchanged; in v1.1 the same change moves it."""
    idx = tokens()
    for kw, same in (({}, True), (V11, False)):
        m = build_l_param(SPEC, seed=2, **kw).eval()
        with torch.no_grad():
            before = m(idx, R=4)
            _scale_out_projections(m, 7.0)
            after = m(idx, R=4)
        diff = float((before - after).abs().max())
        assert (diff < 1e-6) if same else (diff > 1e-3), (kw, diff)


def test_each_core_step_is_gamma():
    m = build_l_param(SPEC, seed=2).eval()
    e = rms(torch.randn(2, 9, SPEC.d, generator=torch.Generator().manual_seed(0)))
    ga = float(m.core.scalars()[0][0].detach())
    z = e
    blk = m.core.blocks[0]
    with torch.no_grad():
        br = rms(blk.mixer(z, None)[0], C.BRANCH_RMS_EPS)
        z1 = rms(z + ga * br)
        cos = (z * br).sum(-1) / (z.norm(dim=-1) * br.norm(dim=-1))
        want = ga * (1 - cos ** 2).sqrt()            # the component of the step off z
        step = (z1 - z).norm(dim=-1) / z.norm(dim=-1)
    # a unit step of gamma, renormalised: |step| = 2 sin(atan(want / (1 + ga*cos)) / 2)
    theta = torch.atan2(want, 1 + ga * cos)
    assert torch.allclose(step, 2 * torch.sin(theta / 2), atol=1e-5)
    assert 0.7 * ga < float(step.mean()) < 1.05 * ga


def test_exit_scale_hands_the_coda_c24s_scale():
    lp = build_l_param(SPEC, seed=5).eval()
    seen = {}
    h = lp.coda[0].register_forward_pre_hook(lambda mod, args: seen.setdefault("x", args[0]))
    lp(tokens(), R=4)
    h.remove()
    rms_in = float(seen["x"].pow(2).mean().sqrt())
    assert rms_in == pytest.approx(lp.rho, rel=1e-6)


def _core_out_grad_l1(model, loss, c24=None):
    if c24 is not None:
        a, b = core_slice(SPEC.n_blocks)
        params = [p for blk in model.blocks[a:b] for n, p in blk.named_parameters()
                  if n.endswith(C.REF_CORE_OUT_SUFFIXES)]
    else:
        params = [p for blk in model.core.blocks for n, p in blk.named_parameters()
                  if n.endswith(C.REF_CORE_OUT_SUFFIXES)]
    grads = torch.autograd.grad(loss, params)
    return sum(float(g.abs().sum()) for g in grads)


def test_core_learns_as_fast_as_c24s_blocks_at_step_0():
    """Adam's first step lowers the loss by lr x the L1 norm of the gradient. v1.1's core
    output projections got under a tenth of what the same projections get in C24. With branch
    normalisation the speed scales with gamma: about C24's at 0.2 and half of it at the
    edge-of-chaos pick 0.1."""
    idx = tokens(B=2, T=16)
    inp, tgt = idx[:, :-1], idx[:, 1:]
    def ce(logits):
        return torch.nn.functional.cross_entropy(logits.reshape(-1, SPEC.vocab), tgt.reshape(-1))
    c24 = build_plain(SPEC, seed=3)
    ref = _core_out_grad_l1(c24, ce(c24(inp)), c24=True)
    ratios = {}
    for name, kw in (("v1.2", {}), ("gamma 0.2", dict(init_gamma=0.2)), ("v1.1", V11)):
        m = build_l_param(SPEC, seed=3, **kw).train()
        ratios[name] = _core_out_grad_l1(m, ce(m(inp, r_pre=2))) / ref
    assert 0.3 < ratios["v1.2"] < 4.0 and 0.6 < ratios["gamma 0.2"] < 4.0, ratios
    assert ratios["v1.1"] < 0.25 * ratios["v1.2"], ratios


def test_lambda_follows_gamma_so_the_anchor_stays_at_the_papers_value():
    for gam in C.GAMMA_LADDER:
        ga, gm, lam = build_l_param(SPEC, seed=0, init_gamma=gam).core.scalars()
        assert float(gm[0]) * float(lam[0]) == pytest.approx(C.ANCHOR)
    _, _, lam = build_l_param(SPEC, seed=0, init_gamma=0.2, init_lambda=0.9).core.scalars()
    assert float(lam[0]) == pytest.approx(0.9)               # an explicit lambda wins


def test_choose_gamma_picks_the_edge_of_chaos():
    """Growth of a small perturbation per pass rises with gamma; the rule takes the ladder value
    closest to neutral. v1.1 contracted (its steps were tiny); gamma 0.2 is chaotic."""
    idx = tokens(B=8, T=64, seed=11)
    pick, growth = choose_gamma(lambda gam: build_l_param(SPEC, seed=1, init_gamma=gam), idx)
    assert growth[0.05] < growth[0.1] < growth[0.2], growth
    assert growth[0.05] < 1.0 < growth[0.2] and growth[0.2] > 1.15, growth
    assert pick == min(growth, key=lambda gam: abs(math.log(growth[gam]))), growth
    # 0.1 at the S3-twin and L12 reference shapes (results/c_loop_r25_checks.txt, E3); this toy
    # shape (8-channel heads, vocab 40) stretches faster and picks 0.05 or 0.1 depending on the seed
    assert pick in (0.05, 0.1), growth
    assert step0_growth(build_l_param(SPEC, seed=1, **V11).eval(), idx) < 0.9
    # the tiny twins follow the same rule from the same ladder
    spec4 = RefSpec(vocab=40, d=64, n_blocks=4, dp2_heads=2, dp2_dk=8, dp2_dv=8,
                    win_q_heads=2, win_kv_heads=1, win_d_head=8, window=5)
    tiny_pick, _ = choose_gamma(lambda gam: build_tiny_twins(spec4, seed=1, init_gamma=gam)[1], idx)
    assert tiny_pick in C.GAMMA_LADDER
