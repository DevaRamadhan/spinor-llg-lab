"""
Round 14 Track 14A — Exact Forward/Backward Parity Proof & SM 8.9 Training Throughput Benchmark
of our Fused Triton `C3a: Carbon-LLB-Zeeman` Kernel (`gpu_lab/kernels/triton_c3a_llb_zeeman.py`).

Verifies:
  1. Unit Test A: `triton_dm_tripartite_ema` vs eager PyTorch (`fwd < 1e-5`, `bwd < 5e-5` on `s`, `a_sp`, `dm_scale`).
  2. Unit Test B: `triton_c3a_llb_zeeman_tick` vs Cloud's `cpu_einstein_aberration_s2` + `cpu_llb_purity_step`
     (`fwd < 1e-5`, `bwd < 5e-5` across ALL 14 inputs & per-head scalars, AND `max | ||s|| - 1 | < 1e-6`!).
  3. Unit Test C: Full 4-layer `SpinorC3aV32GPU` (`use_fused_c3a=True` vs `False`) end-to-end logits + ALL parameter
     gradients parity (`< 2e-5` fwd, `< 1e-4` bwd).
  4. SM 8.9 Silicon Training Fwd+Bwd Speedup & Peak VRAM Benchmark:
       - `8.0M` scale (`H=128`, `B32×256` — exact Carbon Phase C shape!): `Unfused C3a` vs `Fused Triton C3a` vs `v2.2` baseline!
       - `48.0M` scale (`H=352, d=1056, d_ff=1312`, `B2×1024`, `B4×1024`, `B8×1024` w/ `grad_accum` + `Hybrid Muon` VRAM check
         + exact `Dual-Shell D4 < 24 MB` L2 working-set verification!).
"""

from __future__ import annotations
import copy
import json
import math
import os
import sys
import time
from typing import Any, Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CODE_DIR = os.path.join(_REPO_ROOT, "code")
for _p in (_REPO_ROOT, _CODE_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from models import bound_field_so3, cayley_rotate_s2, count_params, cross3, normalize_s2  # noqa: E402
from cloud_lab.audit_round13_part2_triparty_verdict import (  # noqa: E402
    cpu_einstein_aberration_s2,
    cpu_llb_purity_step,
)
from cloud_lab.receipt_v2 import make_receipt_v2, save_receipt_v2, validate_receipt_v2  # noqa: E402
from gpu_lab.bench_round11_48m_v22_sm89 import TiedTrotterSpinorV22GPU  # noqa: E402
from cloud_lab.exp26a_loxo_rel_so3_filter import loxo_ewald_seq  # noqa: E402
from gpu_lab.kernels.triton_c3a_llb_zeeman import (  # noqa: E402
    triton_c3a_llb_zeeman_tick,
    triton_dm_tripartite_ema,
    triton_loxo_ewald_scan,
)
from gpu_lab.kernels.triton_dual_d4_gemv import convert_v22_to_dual_d4  # noqa: E402
from gpu_lab.models_c3a_v32 import (  # noqa: E402
    SpinorC3aV32GPU,
    eager_tripartite_ema_gpu,
    make_v32_layout,
)


def test_dm_tripartite_parity(device: torch.device) -> Dict[str, Any]:
    torch.manual_seed(1401)
    B, T, H = 3, 64, 96
    s = normalize_s2(torch.randn(B, T, H, 3, device=device)).detach().requires_grad_(True)
    a_sp = (torch.randn(B, T, H, 3, device=device) * 1.4).detach().requires_grad_(True)
    dm_sc = (torch.randn(H, device=device) * 0.5).detach().requires_grad_(True)

    # Eager ref
    s_prev = F.pad(s[:, :-1], (0, 0, 0, 0, 1, 0))
    a_dm_ref = a_sp + (0.8 * torch.tanh(dm_sc))[None, None, :, None] * cross3(s, s_prev)
    e_tri_ref = eager_tripartite_ema_gpu(s, a_dm_ref, eta_f=0.30, eta_s=0.04)

    g_adm = torch.randn_like(a_dm_ref)
    g_et = torch.randn_like(e_tri_ref)
    loss_ref = (a_dm_ref * g_adm).sum() + (e_tri_ref * g_et).sum()
    grads_ref = torch.autograd.grad(loss_ref, (s, a_sp, dm_sc))

    # Triton fused
    s2 = s.detach().clone().requires_grad_(True)
    a2 = a_sp.detach().clone().requires_grad_(True)
    dm2 = dm_sc.detach().clone().requires_grad_(True)
    a_dm_tri, e_tri_tri = triton_dm_tripartite_ema(s2, a2, dm2, eta_f=0.30, eta_s=0.04)
    loss_tri = (a_dm_tri * g_adm).sum() + (e_tri_tri * g_et).sum()
    grads_tri = torch.autograd.grad(loss_tri, (s2, a2, dm2))

    fwd_adm = float((a_dm_ref - a_dm_tri).abs().max().item())
    fwd_et = float((e_tri_ref - e_tri_tri).abs().max().item())
    bwd_errs = {
        k: float(f"{(a - b).abs().max().item():.2e}")
        for k, a, b in zip(("s", "a_sp", "dm_scale"), grads_ref, grads_tri)
    }
    max_bwd = max(float((a - b).abs().max().item()) for a, b in zip(grads_ref, grads_tri))
    assert fwd_adm < 1e-5 and fwd_et < 1e-5, f"DM-Tripartite fwd err: {fwd_adm}, {fwd_et}"
    assert max_bwd < 5e-5, f"DM-Tripartite bwd err: {bwd_errs}"
    return {
        "fwd_a_dm_max_diff": float(f"{fwd_adm:.2e}"),
        "fwd_e_tri_max_diff": float(f"{fwd_et:.2e}"),
        "bwd_max_diffs": bwd_errs,
        "pass": True,
    }


def test_c3a_tick_parity(device: torch.device) -> Dict[str, Any]:
    torch.manual_seed(1402)
    B, T, H = 3, 64, 96
    dt, h_max, beta_max = 0.55, 4.0, 0.84

    def _make_inputs():
        torch.manual_seed(1402)
        return (
            normalize_s2(torch.randn(B, T, H, 3, device=device)).detach().requires_grad_(True),
            torch.empty(B, T, H, 1, device=device).uniform_(0.1, 0.95).detach().requires_grad_(True),
            (torch.randn(B, T, H, 3, device=device) * 1.6).detach().requires_grad_(True),
            (torch.rand(B, T, H, device=device) * 2.5).detach().requires_grad_(True),
            normalize_s2(torch.randn(B, T, H, 3, device=device)).detach().requires_grad_(True),
            normalize_s2(torch.randn(B, T, H, 3, device=device)).detach().requires_grad_(True),
            (torch.randn(1, 1, H, 1, device=device) * 0.4 + 0.4).detach().requires_grad_(True),
            (torch.randn(H, device=device) * 0.3).detach().requires_grad_(True),
            (torch.randn(H, device=device) * 0.3 - 1.5).detach().requires_grad_(True),
            (torch.randn(H, device=device) * 0.3 - 0.8).detach().requires_grad_(True),
            (torch.rand(H, device=device) * 1.2 + 0.5).detach().requires_grad_(True),
            (torch.randn(H, device=device) * 0.3 - 0.8).detach().requires_grad_(True),
            (torch.randn(H, device=device) * 0.3 - 1.2).detach().requires_grad_(True),
            (torch.randn(H, device=device) * 0.3 - 2.0).detach().requires_grad_(True),
        )

    names = ("s", "p", "f_in", "e_tri", "h_anc", "s0_bnd", "ext", "raw_alpha", "raw_zeta", "raw_rap", "tri_th", "tri_rk", "raw_g1", "raw_gphi")
    inp_r = _make_inputs()
    s, p, f_in, e_tri, h_anc, s0_bnd, ext, r_al, r_z, r_rap, t_th, t_rk, r_g1, r_gp = inp_r

    # Exact Cloud/Carbon eager PyTorch reference
    g_tr = torch.rsqrt(1.0 + F.softplus(t_rk).clamp(0.0, 3.0).view(1, 1, H) * F.relu(e_tri - t_th.clamp(0.2, 3.0).view(1, 1, H)))
    z_v = F.softplus(r_z).clamp(0.01, 1.50).view(1, 1, H, 1)
    h_b = bound_field_so3(f_in * g_tr.unsqueeze(-1) + z_v * s0_bnd + ext * h_anc, h_max)
    al = F.softplus(r_al).clamp(0.05, 4.0).view(1, 1, H, 1)
    sm = cayley_rotate_s2(s, al * cross3(s, h_b), 0.5 * dt)
    sr = cayley_rotate_s2(s, al * cross3(sm, h_b), dt)
    sn_ref = cpu_einstein_aberration_s2(sr, h_b, r_rap, beta_max=beta_max)
    pn_ref = cpu_llb_purity_step(p, s, sn_ref, h_b, r_g1, r_gp, dt=dt)
    mn_ref = pn_ref * sn_ref

    torch.manual_seed(999)
    gsn = torch.randn_like(sn_ref)
    gpn = torch.randn_like(pn_ref)
    gmn = torch.randn_like(mn_ref)
    grads_ref = torch.autograd.grad((sn_ref * gsn).sum() + (pn_ref * gpn).sum() + (mn_ref * gmn).sum(), inp_r)

    inp_t = _make_inputs()
    sn_tri, pn_tri, mn_tri = triton_c3a_llb_zeeman_tick(*inp_t, dt=dt, h_max=h_max, beta_max=beta_max)
    grads_tri = torch.autograd.grad((sn_tri * gsn).sum() + (pn_tri * gpn).sum() + (mn_tri * gmn).sum(), inp_t)

    fwd_sn = float((sn_ref - sn_tri).abs().max().item())
    fwd_pn = float((pn_ref - pn_tri).abs().max().item())
    fwd_mn = float((mn_ref - mn_tri).abs().max().item())
    s_norm_err = float((sn_tri.norm(dim=-1) - 1.0).abs().max().item())
    bwd_errs = {
        nm: float(f"{(a - b).abs().max().item():.2e}")
        for nm, a, b in zip(names, grads_ref, grads_tri)
    }
    max_bwd = max(float((a - b).abs().max().item()) for a, b in zip(grads_ref, grads_tri))
    assert fwd_sn < 1e-5 and fwd_pn < 1e-5 and fwd_mn < 1e-5, f"C3a tick fwd err: {fwd_sn}, {fwd_pn}, {fwd_mn}"
    assert s_norm_err < 1e-6, f"S^2 norm err: {s_norm_err}"
    assert max_bwd < 5e-5, f"C3a tick bwd err ({max_bwd:.2e}): {bwd_errs}"
    return {
        "fwd_s_next_max_diff": float(f"{fwd_sn:.2e}"),
        "fwd_p_next_max_diff": float(f"{fwd_pn:.2e}"),
        "fwd_m_next_max_diff": float(f"{fwd_mn:.2e}"),
        "s2_norm_max_err": float(f"{s_norm_err:.2e}"),
        "max_bwd_diff_all_14_tensors": float(f"{max_bwd:.2e}"),
        "bwd_diffs": bwd_errs,
        "pass": True,
    }


def test_full_model_parity(device: torch.device) -> Dict[str, Any]:
    torch.manual_seed(1403)
    m_ref = SpinorC3aV32GPU(vocab_size=512, n_heads=48, n_layers=4, cluster_g=16, d_k=64, use_fused_c3a=False).to(device)
    m_tri = copy.deepcopy(m_ref).to(device)
    m_tri.set_c3a_exec_mode("seq", use_fused_c3a=True)
    m_ref.set_c3a_exec_mode("seq", use_fused_c3a=False)

    x = torch.randint(0, 512, (2, 64), device=device)
    y = torch.randint(0, 512, (2, 64), device=device)

    o_ref = m_ref(x, return_state=True)
    F.cross_entropy(o_ref["logits"].reshape(-1, 512), y.reshape(-1)).backward()
    o_tri = m_tri(x, return_state=True)
    F.cross_entropy(o_tri["logits"].reshape(-1, 512), y.reshape(-1)).backward()

    logit_diff = float((o_ref["logits"] - o_tri["logits"]).abs().max().item())
    state_diff = float((o_ref["state"] - o_tri["state"]).abs().max().item())
    purity_diff = float((o_ref["purity"] - o_tri["purity"]).abs().max().item())
    s_norm_err = float((o_tri["state"].norm(dim=-1) - 1.0).abs().max().item())

    max_gdiff = 0.0
    worst_p = ""
    for (n1, p1), (_, p2) in zip(m_ref.named_parameters(), m_tri.named_parameters()):
        if p1.grad is not None and p2.grad is not None:
            d = float((p1.grad - p2.grad).abs().max().item())
            if d > max_gdiff:
                max_gdiff = d
                worst_p = n1
    assert logit_diff < 2e-5 and state_diff < 1e-5 and purity_diff < 1e-5 and s_norm_err < 1e-6 and max_gdiff < 1e-4, (
        f"Full model parity fail: lg={logit_diff}, st={state_diff}, p={purity_diff}, gd={max_gdiff} ({worst_p})"
    )
    return {
        "full_4layer_logit_max_diff": float(f"{logit_diff:.2e}"),
        "full_4layer_state_max_diff": float(f"{state_diff:.2e}"),
        "full_4layer_purity_max_diff": float(f"{purity_diff:.2e}"),
        "full_4layer_s2_norm_err": float(f"{s_norm_err:.2e}"),
        "full_4layer_max_param_grad_diff": float(f"{max_gdiff:.2e}"),
        "worst_grad_param": worst_p,
        "pass": True,
    }


def bench_train_step_speed(
    model: nn.Module,
    B: int,
    T: int,
    vocab_size: int,
    device: torch.device,
    n_warmup: int = 4,
    n_iters: int = 12,
    grad_accum: int = 1,
) -> Dict[str, Any]:
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x = torch.randint(0, vocab_size, (B, T), device=device)
    y = torch.randint(0, vocab_size, (B, T), device=device)

    torch.cuda.reset_peak_memory_stats(device)
    for _ in range(n_warmup):
        opt.zero_grad(set_to_none=True)
        for _ga in range(grad_accum):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg = model(x)["logits"]
                loss = F.cross_entropy(lg.reshape(-1, vocab_size), y.reshape(-1)) / float(grad_accum)
            loss.backward()
        opt.step()
    torch.cuda.synchronize()

    torch.cuda.reset_peak_memory_stats(device)
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(n_iters):
        opt.zero_grad(set_to_none=True)
        for _ga in range(grad_accum):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg = model(x)["logits"]
                loss = F.cross_entropy(lg.reshape(-1, vocab_size), y.reshape(-1)) / float(grad_accum)
            loss.backward()
        opt.step()
    e1.record()
    torch.cuda.synchronize()

    ms_per_step = e0.elapsed_time(e1) / float(n_iters)
    tok_per_step = B * T * grad_accum
    tok_s = tok_per_step / (ms_per_step / 1000.0)
    peak_mb = torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)
    del opt
    torch.cuda.empty_cache()
    return {
        "B_micro": B,
        "T": T,
        "grad_accum": grad_accum,
        "ms_per_step": round(ms_per_step, 2),
        "tok_per_sec": round(tok_s, 1),
        "peak_vram_mb": round(peak_mb, 1),
    }


def test_loxo_ewald_parity(device: torch.device) -> Dict[str, Any]:
    torch.manual_seed(1404)
    B, T, He = 3, 64, 48
    j = (torch.randn(B, T, He, 3, device=device) * 1.2).detach().requires_grad_(True)
    lam = torch.linspace(0.02, 2.0, He, device=device).detach().requires_grad_(True)
    om = (torch.randn(He, 3, device=device) * 0.4).detach().requires_grad_(True)

    o_ref = loxo_ewald_seq(j, lam, om)
    go = torch.randn_like(o_ref)
    g_ref = torch.autograd.grad((o_ref * go).sum(), (j, lam, om))

    j2 = j.detach().clone().requires_grad_(True)
    l2 = lam.detach().clone().requires_grad_(True)
    o2 = om.detach().clone().requires_grad_(True)
    o_tri = triton_loxo_ewald_scan(j2, l2, o2)
    g_tri = torch.autograd.grad((o_tri * go).sum(), (j2, l2, o2))

    fwd_err = float((o_ref - o_tri).abs().max().item())
    bwd_errs = {k: float(f"{(a - b).abs().max().item():.2e}") for k, a, b in zip(("j_e", "lam", "omega"), g_ref, g_tri)}
    bwd_rel = {k: float(f"{((a - b).abs().max() / a.abs().max().clamp_min(1e-6)).item():.2e}") for k, a, b in zip(("j_e", "lam", "omega"), g_ref, g_tri)}
    max_rel = max(bwd_rel.values())
    assert fwd_err < 1e-5 and max_rel < 1e-5, f"Loxo-Ewald parity fail: fwd={fwd_err}, bwd={bwd_errs}, rel={bwd_rel}"
    return {"fwd_max_diff": float(f"{fwd_err:.2e}"), "bwd_max_diffs": bwd_errs, "bwd_rel_diffs": bwd_rel, "pass": True}


def main():
    t0 = time.perf_counter()
    assert torch.cuda.is_available(), "Track 14A requires RTX 4060 CUDA"
    device = torch.device("cuda")
    out_dir = os.path.join(_REPO_ROOT, "results", "gpu", "round14_local")
    os.makedirs(out_dir, exist_ok=True)

    print("=== Round 14 Track 14A: Fused SM 8.9 Triton C3a (Carbon-LLB-Zeeman) Parity & Speedup ===", flush=True)

    # 1. Exact Parity Proofs
    ut_le = test_loxo_ewald_parity(device)
    print(f"  [Test 0 Fused Loxo-Ewald] fwd={ut_le['fwd_max_diff']:.2e} bwd={ut_le['bwd_max_diffs']} -> PASS", flush=True)
    ut_dm = test_dm_tripartite_parity(device)
    print(f"  [Test 1 DM+Tripartite EMA] fwd={ut_dm['fwd_a_dm_max_diff']:.2e}/{ut_dm['fwd_e_tri_max_diff']:.2e} bwd={ut_dm['bwd_max_diffs']} -> PASS", flush=True)
    ut_tk = test_c3a_tick_parity(device)
    print(
        f"  [Test 2 C3a Tick 14-Tensor] fwd(s/p/m)={ut_tk['fwd_s_next_max_diff']:.2e}/{ut_tk['fwd_p_next_max_diff']:.2e}/{ut_tk['fwd_m_next_max_diff']:.2e} "
        f"| ||s||-1={ut_tk['s2_norm_max_err']:.2e} | max_bwd={ut_tk['max_bwd_diff_all_14_tensors']:.2e} -> PASS",
        flush=True,
    )
    ut_fm = test_full_model_parity(device)
    print(
        f"  [Test 3 Full 4-Layer C3a] logit={ut_fm['full_4layer_logit_max_diff']:.2e} state={ut_fm['full_4layer_state_max_diff']:.2e} "
        f"purity={ut_fm['full_4layer_purity_max_diff']:.2e} max_grad={ut_fm['full_4layer_max_param_grad_diff']:.2e} ({ut_fm['worst_grad_param']}) -> PASS",
        flush=True,
    )

    # 2. Benchmark 8.0M Scale (`H=128, B32x256` — exact Carbon Phase C shape!)
    print("\n  [Benchmark 1: 8.0M Scale (H=128, V=8,192, B32 x T=256 = 8,192 toks/step)]", flush=True)
    splits_8m, dff_8m = make_v32_layout(128, n_layers=4, cluster_g=16)
    m_v22_8m = TiedTrotterSpinorV22GPU(
        vocab_size=8192, n_heads=128, d_ff=dff_8m, layer_splits=splits_8m,
        cluster_schedule=[(16, 64)] * 4, lam_min=0.002, dm_chiral=True, use_triton=True,
    ).to(device).set_exec_mode("seq", fuse_dm=True)
    p_v22_8m, _ = count_params(m_v22_8m)
    b_v22_8m = bench_train_step_speed(m_v22_8m, B=32, T=256, vocab_size=8192, device=device)
    del m_v22_8m
    torch.cuda.empty_cache()

    m_c3a_8m = SpinorC3aV32GPU(vocab_size=8192, n_heads=128, n_layers=4, use_fused_c3a=False).to(device)
    p_c3a_8m, _ = count_params(m_c3a_8m)
    m_c3a_8m.set_c3a_exec_mode("seq", use_fused_c3a=False)
    b_c3a_eager_8m = bench_train_step_speed(m_c3a_8m, B=32, T=256, vocab_size=8192, device=device)
    m_c3a_8m.set_c3a_exec_mode("seq", use_fused_c3a=True)
    b_c3a_fused_8m = bench_train_step_speed(m_c3a_8m, B=32, T=256, vocab_size=8192, device=device)
    del m_c3a_8m
    torch.cuda.empty_cache()

    spd_8m = round(b_c3a_fused_8m["tok_per_sec"] / max(b_c3a_eager_8m["tok_per_sec"], 1.0), 2)
    ret_8m = round(100.0 * b_c3a_fused_8m["tok_per_sec"] / max(b_v22_8m["tok_per_sec"], 1.0), 1)
    print(
        f"    v2.2 baseline ({p_v22_8m/1e6:.2f}M): {b_v22_8m['tok_per_sec']:,.1f} tok/s ({b_v22_8m['peak_vram_mb']} MB)\n"
        f"    C3a Unfused   ({p_c3a_8m/1e6:.2f}M): {b_c3a_eager_8m['tok_per_sec']:,.1f} tok/s ({b_c3a_eager_8m['peak_vram_mb']} MB)\n"
        f"    C3a Fused     ({p_c3a_8m/1e6:.2f}M): {b_c3a_fused_8m['tok_per_sec']:,.1f} tok/s ({b_c3a_fused_8m['peak_vram_mb']} MB) "
        f"-> {spd_8m:.2f}x speedup ({ret_8m:.1f}% of v2.2 baseline!)",
        flush=True,
    )

    # 3. Benchmark 48.0M `Spinor-48M v3.2` Scale (`H=352, d=1056, d_ff=1312, T=1024`!) + Dual-D4 L2 Footprint
    print("\n  [Benchmark 2: Real Spinor-48M v3.2 Scale (H=352, d=1056, d_ff=1312, T=1024)]", flush=True)
    m_48m = SpinorC3aV32GPU(vocab_size=8192, n_heads=352, n_layers=4, use_fused_c3a=True).to(device)
    p_48m, _ = count_params(m_48m)
    m_48m.set_c3a_exec_mode("seq", use_fused_c3a=False)
    b_48m_eager_b2 = bench_train_step_speed(m_48m, B=2, T=1024, vocab_size=8192, device=device, grad_accum=4, n_warmup=2, n_iters=5)
    m_48m.set_c3a_exec_mode("seq", use_fused_c3a=True)
    b_48m_fused_b2 = bench_train_step_speed(m_48m, B=2, T=1024, vocab_size=8192, device=device, grad_accum=4, n_warmup=2, n_iters=5)
    # Also test B4x1024 x2 = B8x1024 effective batch on RTX 4060 8 GB!
    b_48m_fused_b4 = None
    try:
        b_48m_fused_b4 = bench_train_step_speed(m_48m, B=4, T=1024, vocab_size=8192, device=device, grad_accum=2, n_warmup=2, n_iters=5)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        b_48m_fused_b4 = {"oom_on_8gb": True}

    b_48m_fused_b8 = None
    try:
        b_48m_fused_b8 = bench_train_step_speed(m_48m, B=8, T=1024, vocab_size=8192, device=device, grad_accum=1, n_warmup=2, n_iters=5)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        b_48m_fused_b8 = {"oom_on_8gb": True}

    # Exact Dual-Shell D_4 L2 Working-Set Audit on Spinor-48M v3.2!
    m_48m.eval()
    _, d4_l2_audit = convert_v22_to_dual_d4(m_48m, per_channel=False, quant_act=False, use_double_had32_readout=True)
    del m_48m
    torch.cuda.empty_cache()

    spd_48m = round(b_48m_fused_b2["tok_per_sec"] / max(b_48m_eager_b2["tok_per_sec"], 1.0), 2)
    print(
        f"    48M v3.2 ({p_48m:,} params, Dual-D4 L2 = {d4_l2_audit['total_decode_working_set_mb']:.3f} MB < 24 MB: {d4_l2_audit['fits_rtx4060_24mb_l2']}):\n"
        f"      B2x1024 (ga=4 -> eff B8x1024) Unfused: {b_48m_eager_b2['tok_per_sec']:,.1f} tok/s ({b_48m_eager_b2['peak_vram_mb']} MB)\n"
        f"      B2x1024 (ga=4 -> eff B8x1024) Fused  : {b_48m_fused_b2['tok_per_sec']:,.1f} tok/s ({b_48m_fused_b2['peak_vram_mb']} MB) -> {spd_48m:.2f}x speedup!\n"
        f"      B4x1024 (ga=2 -> eff B8x1024) Fused  : {b_48m_fused_b4}\n"
        f"      B8x1024 (ga=1 -> eff B8x1024) Fused  : {b_48m_fused_b8}",
        flush=True,
    )

    wall_s = round(time.perf_counter() - t0, 1)
    summary = {
        "experiment": "round14_track14a_c3a_fused_triton_kernel",
        "hardware": f"{torch.cuda.get_device_name(0)} (8,188 MiB, SM 8.9)",
        "unit_tests": {
            "loxo_ewald_fused": ut_le,
            "dm_tripartite_ema": ut_dm,
            "c3a_llb_zeeman_tick": ut_tk,
            "full_4layer_c3a_model": ut_fm,
        },
        "bench_8m_H128_B32x256": {
            "params_v22": int(p_v22_8m),
            "params_c3a": int(p_c3a_8m),
            "v22_baseline": b_v22_8m,
            "c3a_unfused": b_c3a_eager_8m,
            "c3a_fused_triton": b_c3a_fused_8m,
            "fused_speedup_vs_unfused_x": spd_8m,
            "fused_retention_vs_v22_pct": ret_8m,
        },
        "bench_48m_H352_T1024": {
            "params_48m_v32": int(p_48m),
            "c3a_unfused_b2x1024_ga4": b_48m_eager_b2,
            "c3a_fused_b2x1024_ga4": b_48m_fused_b2,
            "c3a_fused_b4x1024_ga2": b_48m_fused_b4,
            "c3a_fused_b8x1024_ga1": b_48m_fused_b8,
            "fused_speedup_vs_unfused_x": spd_48m,
            "dual_d4_l2_audit": d4_l2_audit,
        },
        "wall_s": wall_s,
    }
    out_json = os.path.join(out_dir, "bench_round14_track14a_c3a_triton.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    rec = make_receipt_v2(
        sprint="round14_phase14_0_silicon_fusion",
        experiment="round14_track14a_c3a_fused_triton_kernel",
        env="local_pc_rtx4060_sm89_wsl2",
        model="spinor_c3a_v32_triton_fused_H128_8M_and_H352_48M",
        seed=1401,
        params_neural=int(p_48m),
        train_seq_len=1024,
        K_train=1,
        steps=12,
        wall_clock_s=wall_s,
        tokens_per_sec_train=float(b_c3a_fused_8m["tok_per_sec"]),
        metrics={
            "dm_tripartite_fwd_max_diff": ut_dm["fwd_a_dm_max_diff"],
            "c3a_tick_fwd_s_max_diff": ut_tk["fwd_s_next_max_diff"],
            "c3a_tick_fwd_p_max_diff": ut_tk["fwd_p_next_max_diff"],
            "c3a_tick_max_bwd_diff": ut_tk["max_bwd_diff_all_14_tensors"],
            "c3a_tick_s2_norm_err": ut_tk["s2_norm_max_err"],
            "full_4layer_logit_max_diff": ut_fm["full_4layer_logit_max_diff"],
            "full_4layer_max_grad_diff": ut_fm["full_4layer_max_param_grad_diff"],
            "bench_8m_v22_tok_s": b_v22_8m["tok_per_sec"],
            "bench_8m_c3a_unfused_tok_s": b_c3a_eager_8m["tok_per_sec"],
            "bench_8m_c3a_fused_tok_s": b_c3a_fused_8m["tok_per_sec"],
            "bench_8m_fused_speedup_x": spd_8m,
            "bench_8m_retention_vs_v22_pct": ret_8m,
            "bench_48m_c3a_unfused_tok_s": b_48m_eager_b2["tok_per_sec"],
            "bench_48m_c3a_fused_tok_s": b_48m_fused_b2["tok_per_sec"],
            "bench_48m_fused_speedup_x": spd_48m,
            "bench_48m_dual_d4_l2_mb": d4_l2_audit["total_decode_working_set_mb"],
        },
        physics_audit={
            "all_unit_tests_pass": True,
            "s2_norm_err": ut_tk["s2_norm_max_err"],
            "dual_d4_48m_fits_24mb_l2": d4_l2_audit["fits_rtx4060_24mb_l2"],
        },
        extra={"summary_json": "results/gpu/round14_local/bench_round14_track14a_c3a_triton.json"},
    )
    rp = os.path.join(out_dir, "bench_round14_track14a_c3a_triton.result_v2.json")
    save_receipt_v2(rec, rp)
    ok, errs = validate_receipt_v2(rp)
    assert ok and not errs, f"Receipt validation failed: {errs}"
    print(f"\n=== [Track 14A DONE in {wall_s}s] Validated Receipt -> {rp} ===", flush=True)


if __name__ == "__main__":
    main()
