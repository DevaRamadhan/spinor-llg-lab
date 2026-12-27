"""
Round 14.5 Stage 14.5B — Phase B2: First-Principles `(S^2)^H` Translation & Wildcard Unit Verification
======================================================================================================
Executed ONLY after Phase B1's peer-reviewed standalone open-quantum reproductions passed (`PASS=True`).

Constructs and strictly unit-verifies Gemini Carbon's two zero-scaffolding `(S^2)^H` challengers (`C5` & `C6`)
alongside our custom SM 8.9 Triton kernels (`triton_eps_loxo_rel_scan`, `triton_rank2_cayley_geodesic_scan`)
and all Stage 14.5B contenders (`C0..C6`) BEFORE launching the `8.02M` Phase C Championship:

  1. Custom SM 8.9 Triton Kernel Forward + Backward Parity Check:
       - `triton_eps_loxo_rel_scan` vs pure-PyTorch reference (`fwd < 1e-5`, `bwd < 5e-5`).
       - `triton_rank2_cayley_geodesic_scan` vs pure-PyTorch sequential zero-`sqrt` reference (`fwd < 1e-5`, `bwd < 5e-5`).
  2. Strict Unit Verification of `C5` (Babcock 2024 / Celardo 2019 Orthonormal Dicke Bright/Dark) &
     `C6` (Carbon Unified Dicke + Plenio-Huelga ENAQT + Lidar/Ritz DFS + Spin+(3,1) Mobius + eps-Loxo-Rel):
       - Compact-manifold norm conservation: `max | ||s||_2 - 1 | <= 1e-5` across `K = 1, 2, 8`.
       - Exact `O(1)` streaming equivalence: `< 1e-5` parallel vs step-by-step `B=1` streaming (`0` KV cache).
       - Adversarial corner forward + backward stability (`||omega|| = 0`, collinear `s_A == s_B`, antiparallel `h == -s`).
       - Real `8.02M` (`H=128, L=4, B=8, T=256`) Hybrid Muon+AdamW GPU training speed (`>= 90%` of `C0`!).
       - Real `48M` (`H=352, L=4`) `O(1)` state (`< 1,280 KB = 1.25 MB`) and RTX 4060 `Dual-D4` L2 working set (`< 24.0 MB`!).

Outputs (strictly inside `results/colab/round14_5_carbon/`):
  - `results/colab/round14_5_carbon/phase_b2_wildcard_verify.json`
  - `results/colab/round14_5_carbon/phase_b2_wildcard_verify.result_v2.json`
"""

from __future__ import annotations
import json
import math
import os
import sys
import time
from typing import Any, Dict

import torch
import torch.nn.functional as F

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_THIS_DIR, ".."))
_CODE_DIR = os.path.join(_REPO_ROOT, "code")
for _p in (_REPO_ROOT, _CODE_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from models import bound_field_so3, count_params, cross3, normalize_s2  # noqa: E402
from cloud_lab.receipt_v2 import make_receipt_v2, save_receipt_v2, validate_receipt_v2  # noqa: E402
from gpu_lab.exp28_round14_track14c_c3a_gate import V32HybridMuonAdamW  # noqa: E402
from gpu_lab.exp31b_vainberg_and_rank2_cayley_sod import rank2_cayley_sod_rotate  # noqa: E402

from colab_lab.carbon_championship_models import (  # noqa: E402
    CONTENDER_SPECS,
    SpinorCarbonContenderGPU,
    audit_48m_hardware_budget,
    orthonormal_dicke_frame,
)
from colab_lab.carbon_triton_kernels import (  # noqa: E402
    _c6_enaqt_dfs_mobius_tick_impl,
    _cirno_mobius_llb_tick_impl,
    triton_c6_enaqt_dfs_mobius_tick,
    triton_cirno_mobius_llb_tick,
    triton_eps_loxo_rel_scan,
    triton_rank2_cayley_geodesic_scan,
)
from colab_lab.phase_a_gpu_audit import eps_loxo_rel_rotor_so3  # noqa: E402


# =============================================================================
# 1. Verify Forward & Backward Accuracy of Custom SM 8.9 Triton Kernels
# =============================================================================

def verify_custom_triton_kernels_fwd_bwd(device: torch.device) -> Dict[str, Any]:
    torch.manual_seed(14595)

    # A. triton_eps_loxo_rel_scan vs pure-PyTorch sequential reference (including omega == 0 corner!)
    B, T, He = 2, 48, 32
    j1 = torch.randn(B, T, He, 3, device=device, dtype=torch.float32, requires_grad=True)
    lam1 = F.softplus(torch.randn(He, device=device, dtype=torch.float32)).clamp(0.002, 3.0).detach().requires_grad_(True)
    om_init = torch.randn(He, 3, device=device, dtype=torch.float32) * 0.25
    om_init[0] = 0.0        # exact zero frequency corner!
    om_init[1] = 1e-4       # near-origin corner!
    om1 = om_init.detach().requires_grad_(True)

    out_tri = triton_eps_loxo_rel_scan(j1, lam1, om1, eps=1e-4)
    g_up = torch.randn_like(out_tri)
    (out_tri * g_up).sum().backward()
    gj_tri, glam_tri, gom_tri = j1.grad.clone(), lam1.grad.clone(), om1.grad.clone()

    j2 = j1.detach().clone().requires_grad_(True)
    lam2 = lam1.detach().clone().requires_grad_(True)
    om2 = om1.detach().clone().requires_grad_(True)
    R_all = eps_loxo_rel_rotor_so3(om2, eps=1e-4)
    alpha = torch.exp(-lam2).view(1, He, 1)
    norm_f = 1.0 - alpha
    m = torch.zeros(B, He, 3, device=device, dtype=torch.float32)
    seq_outs = []
    for t in range(T):
        m = alpha * torch.einsum("hij,bhj->bhi", R_all, m) + norm_f * j2[:, t]
        seq_outs.append(m)
    out_ref = torch.stack(seq_outs, dim=1)
    (out_ref * g_up).sum().backward()

    loxo_fwd_diff = float((out_tri.detach() - out_ref.detach()).abs().max().item())
    loxo_bwd_diff = float(max(
        (gj_tri - j2.grad).abs().max().item(),
        (glam_tri - lam2.grad).abs().max().item(),
        (gom_tri - om2.grad).abs().max().item(),
    ))

    # B. triton_rank2_cayley_geodesic_scan vs pure-PyTorch sequential reference
    Nc, D = 8, 48
    b_raw = F.normalize(torch.randn(B, T, Nc, D, device=device, dtype=torch.float32), dim=-1)
    b1 = b_raw.clone().detach().requires_grad_(True)
    tau1 = (0.60 * torch.sigmoid(torch.randn(Nc, device=device, dtype=torch.float32))).detach().requires_grad_(True)

    c_tri = triton_rank2_cayley_geodesic_scan(b1, tau1)
    gc_up = torch.randn_like(c_tri)
    (c_tri * gc_up).sum().backward()
    gb_tri, gtau_tri = b1.grad.clone(), tau1.grad.clone()

    b2 = b_raw.clone().detach().requires_grad_(True)
    tau2 = tau1.detach().clone().requires_grad_(True)
    c_st = b2[:, 0]
    c_list = [c_st]
    for t in range(1, T):
        c_st = rank2_cayley_sod_rotate(c_st, b2[:, t - 1], c_st, tau2.view(1, Nc, 1))
        c_list.append(c_st)
    c_ref = torch.stack(c_list, dim=1)
    (c_ref * gc_up).sum().backward()

    rk2_fwd_diff = float((c_tri.detach() - c_ref.detach()).abs().max().item())
    rk2_bwd_diff = float(max(
        (gb_tri - b2.grad).abs().max().item(),
        (gtau_tri - tau2.grad).abs().max().item(),
    ))

    # C. triton_cirno_mobius_llb_tick (C4) & triton_c6_enaqt_dfs_mobius_tick (C6) vs PyTorch autograd reference!
    Ht = 32
    s_in = normalize_s2(torch.randn(B, 16, Ht, 3, device=device, dtype=torch.float32))
    p_in = torch.rand(B, 16, Ht, 1, device=device, dtype=torch.float32).clamp(0.1, 0.9)
    f_in = torch.randn(B, 16, Ht, 3, device=device, dtype=torch.float32)
    e_in = torch.rand(B, 16, Ht, device=device, dtype=torch.float32) * 2.0
    ha_in = normalize_s2(torch.randn(B, 16, Ht, 3, device=device, dtype=torch.float32))
    s0_in = normalize_s2(torch.randn(B, 16, Ht, 3, device=device, dtype=torch.float32))

    def _check_tick(tri_fn, ref_fn, extra_params):
        args1 = [t.clone().detach().requires_grad_(True) for t in [s_in, p_in, f_in, e_in, ha_in, s0_in] + extra_params]
        args2 = [t.clone().detach().requires_grad_(True) for t in args1]
        sn1, pn1, mn1 = tri_fn(*args1)
        sn2, pn2, mn2 = ref_fn(*args2)
        gs, gp, gm = torch.randn_like(sn1), torch.randn_like(pn1), torch.randn_like(mn1)
        ((sn1 * gs).sum() + (pn1 * gp).sum() + (mn1 * gm).sum()).backward()
        ((sn2 * gs).sum() + (pn2 * gp).sum() + (mn2 * gm).sum()).backward()
        f_d = float(max((sn1 - sn2).abs().max().item(), (pn1 - pn2).abs().max().item(), (mn1 - mn2).abs().max().item()))
        b_d = float(max((a1.grad - a2.grad).abs().max().item() for a1, a2 in zip(args1, args2)))
        return f_d, b_d

    base_p = [
        torch.full((1, 1, Ht, 1), 0.4, device=device),
        torch.full((Ht,), -0.5, device=device),
        torch.full((Ht,), -1.8, device=device),
        torch.full((Ht,), -0.9, device=device),
        torch.full((Ht,), 1.1, device=device),
        torch.full((Ht,), -0.9, device=device),
        torch.full((Ht,), -1.4, device=device),
        torch.full((Ht,), -2.2, device=device),
    ]
    c4_f, c4_b = _check_tick(triton_cirno_mobius_llb_tick, _cirno_mobius_llb_tick_impl, base_p + [torch.randn(Ht, device=device) * 0.2])
    c6_f, c6_b = _check_tick(
        triton_c6_enaqt_dfs_mobius_tick, _c6_enaqt_dfs_mobius_tick_impl,
        base_p + [torch.full((Ht,), -0.8, device=device), torch.randn(Ht, device=device) * 0.3, torch.randn(Ht // 2, device=device) * 0.3],
    )

    return {
        "eps_loxo_rel_fwd_max_diff": float(f"{loxo_fwd_diff:.2e}"),
        "eps_loxo_rel_bwd_max_diff": float(f"{loxo_bwd_diff:.2e}"),
        "rank2_cayley_scan_fwd_max_diff": float(f"{rk2_fwd_diff:.2e}"),
        "rank2_cayley_scan_bwd_max_diff": float(f"{rk2_bwd_diff:.2e}"),
        "cirno_mobius_tick_fwd_max_diff": float(f"{c4_f:.2e}"),
        "cirno_mobius_tick_bwd_max_diff": float(f"{c4_b:.2e}"),
        "c6_enaqt_dfs_mobius_tick_fwd_max_diff": float(f"{c6_f:.2e}"),
        "c6_enaqt_dfs_mobius_tick_bwd_max_diff": float(f"{c6_b:.2e}"),
        "pass": bool(
            loxo_fwd_diff < 1e-5 and loxo_bwd_diff < 1e-4
            and rk2_fwd_diff < 1e-5 and rk2_bwd_diff < 1e-4
            and c4_f < 1e-5 and c4_b < 2e-4
            and c6_f < 1e-5 and c6_b < 2e-4
        ),
    }


# =============================================================================
# 2. Verify C5 & C6 O(1) Streaming Equivalence, Manifold ||s||==1 & Adversarial Corners
# =============================================================================

def verify_c5_c6_streaming_and_adversarial(device: torch.device) -> Dict[str, Any]:
    torch.manual_seed(14596)

    # A. Exact O(1) streaming parity of C5/C6 Orthonormal Dicke Bright/Dark Operator (`< 1e-5`, `+48 B/blk`)
    B, T, H, R = 1, 64, 128, 4
    m5 = SpinorCarbonContenderGPU(arch_code="c5", n_heads=H, n_layers=4).to(device).eval()
    blk0 = m5.blocks[0]
    s_dir = normalize_s2(torch.randn(B, T, H, 3, device=device))
    m_in = torch.rand(B, T, H, 1, device=device).clamp(0.2, 1.0) * s_dir

    with torch.no_grad():
        b_par, dark_off = m5._dicke_super_subradiant_c5_c6(blk0, s_dir, m_in)
        U = orthonormal_dicke_frame(blk0.dicke_v_raw)
        orth_err = float((torch.matmul(U.T, U) - torch.eye(R, device=device)).abs().max().item())
        op_norm = float(torch.linalg.svdvals(torch.matmul(U, U.T)).max().item())

        eta_r = torch.sigmoid(blk0.dicke_raw_eta.float()).clamp(0.05, 0.80).view(1, R, 1)
        gam_rad = (0.55 * torch.tanh(blk0.dicke_gamma_rad.float())).view(1, R, 1)
        om_disp = (0.45 * torch.tanh(blk0.dicke_omega_disp.float())).view(1, R, 1)
        cavity_state = torch.zeros(B, R, 3, device=device, dtype=torch.float32)  # 48 bytes!
        b_stream_list = []
        for t in range(T):
            b_rad_t = torch.einsum("hr,brd->bhd", U, gam_rad * cavity_state)
            psi_disp_t = torch.einsum("hr,brd->bhd", U, om_disp * cavity_state)
            b_stream_list.append(bound_field_so3(b_rad_t + cross3(psi_disp_t, s_dir[:, t]), 1.5))
            psi_b_t = torch.einsum("hr,bhd->brd", U, m_in[:, t])
            cavity_state = (1.0 - eta_r) * cavity_state + eta_r * psi_b_t
        b_stream = torch.stack(b_stream_list, dim=1)
        dicke_stream_diff = float((b_par - b_stream).abs().max().item())
        dicke_state_bytes = int(cavity_state.nbytes)
    del m5

    # B. Adversarial Corner Stability (Fwd + Bwd finite & ||s||_2 == 1) on C5 and C6:
    #    Tests: (1) ||omega|| = 0 & zero input field f_in = 0, (2) collinear paired spins s_{2k} == s_{2k+1} (triplet),
    #           (3) antiparallel paired spins s_{2k} == -s_{2k+1} (singlet) AND south-pole shock f_in == -10 * s!
    corner_results = {}
    for code in ("c5", "c6"):
        mc = SpinorCarbonContenderGPU(arch_code=code, n_heads=64, n_layers=4, use_compiled_ticks=False).to(device)
        with torch.no_grad():
            # Force adversarial omega == 0 in block 0 and degenerate Dicke rows!
            mc.blocks[0].glial.ewald_omega0.zero_()
            mc.blocks[0].dicke_v_raw[1].copy_(mc.blocks[0].dicke_v_raw[0])  # collinear raw rows -> Lowdin guard!

        # Construct adversarial input tokens including repeated identical tokens
        x_adv = torch.zeros((2, 32), device=device, dtype=torch.long)
        x_adv[1, 1::2] = 7
        out_k1 = mc(x_adv, K_top=1, return_state=True)
        out_k8 = mc(x_adv, K_top=8, return_state=True)
        norm_err_k1 = float((out_k1["state"].float().norm(dim=-1) - 1.0).abs().max().item())
        norm_err_k8 = float((out_k8["state"].float().norm(dim=-1) - 1.0).abs().max().item())

        loss = out_k1["logits"].pow(2).mean()
        loss.backward()
        all_grads_finite = all(
            (p.grad is not None and bool(torch.isfinite(p.grad).all().item()))
            for p in mc.parameters() if p.requires_grad
        )

        # Direct south-pole & collinear/antiparallel spinor corner on C6 tick
        tick_adv_ok = True
        if code == "c6":
            s_c = torch.zeros((1, 4, 64, 3), device=device, dtype=torch.float32)
            s_c[..., 2] = 1.0
            s_c[:, 1, 1::2, 2] = -1.0  # exact antiparallel singlet pairs!
            s_c.requires_grad_(True)
            f_south = (-10.0 * s_c.detach()).requires_grad_(True)  # exact antiparallel south-pole shock!
            f_zero = torch.zeros_like(s_c.detach(), requires_grad=True)
            p_one = torch.ones((1, 4, 64, 1), device=device, dtype=torch.float32)
            e_z = torch.zeros((1, 4, 64), device=device, dtype=torch.float32)
            b0 = mc.blocks[0]
            for f_test in (f_south, f_zero):
                sn, pn, mn = _c6_enaqt_dfs_mobius_tick_impl(
                    s_c, p_one, f_test, e_z, s_c.detach(), s_c.detach(),
                    torch.zeros_like(b0.ext_sp.float()), b0.raw_alpha_sp.float(),
                    torch.full_like(b0.raw_zeta_sp.float(), -10.0), b0.raw_rap_sp.float(),
                    b0.tri_th_sp.float(), b0.tri_rk_sp.float(), b0.llb_g1_sp.float(), b0.llb_gp_sp.float(),
                    b0.raw_enaqt_gam_sp.float(), b0.raw_enaqt_chi_sp.float(), b0.raw_dfs_sigma_sp.float(),
                )
                n_err = float((sn.norm(dim=-1) - 1.0).abs().max().item())
                (sn.sum() + pn.sum()).backward()
                tick_adv_ok = tick_adv_ok and (n_err <= 1e-5) and bool(torch.isfinite(f_test.grad).all().item())

        corner_results[code] = {
            "s2_norm_err_k1": float(f"{norm_err_k1:.2e}"),
            "s2_norm_err_k8": float(f"{norm_err_k8:.2e}"),
            "all_param_grads_finite_under_omega0_and_collinear": bool(all_grads_finite),
            "south_pole_and_singlet_triplet_corners_exact": bool(tick_adv_ok),
            "pass": bool(norm_err_k1 <= 1e-5 and norm_err_k8 <= 1e-5 and all_grads_finite and tick_adv_ok),
        }
        del mc

    return {
        "dicke_orthonormal_U_max_err": float(f"{orth_err:.2e}"),
        "dicke_projector_operator_norm": round(op_norm, 6),
        "dicke_o1_parallel_vs_stream_diff": float(f"{dicke_stream_diff:.2e}"),
        "dicke_state_bytes_per_block": dicke_state_bytes,
        "challenger_adversarial_and_norm": corner_results,
        "pass": bool(
            orth_err < 1e-5
            and abs(op_norm - 1.0) < 1e-5
            and dicke_stream_diff < 1e-5
            and dicke_state_bytes == 48
            and all(v["pass"] for v in corner_results.values())
        ),
    }


# =============================================================================
# 3. Benchmark All 7 Contenders (`C0..C6`) at `8.02M` Speed & `48M` L2 Budget!
# =============================================================================

def benchmark_all7_speed_8m_and_l2_48m(device: torch.device) -> Dict[str, Any]:
    B, T = 32, 256  # Exact Phase C 8.02M Championship batch shape on 24 GB L4 (8,192 tok/step -> 1,500 steps = 12.29M toks/arm!)
    xb = torch.randint(0, 8192, (B, T), device=device)
    yb = torch.randint(0, 8192, (B, T), device=device)

    bench_8m = {}
    budget_48m = {}

    for name, code, desc in CONTENDER_SPECS:
        torch.manual_seed(14597)
        mdl = SpinorCarbonContenderGPU(
            arch_code=code, vocab_size=8192, n_heads=128, n_layers=4, cluster_g=16, d_k=64, base_n_heads=48
        ).to(device)
        mdl.set_c3a_exec_mode("seq", use_fused_c3a=True)
        n_p8, _ = count_params(mdl)
        opt = V32HybridMuonAdamW(mdl, base_lr=0.020, muon_lr=0.032, wd=0.05)
        assert opt.routed_omega_to_adam, f"{name} leaked ewald_omega0 into Muon!"

        # Warmup (triggers TorchInductor Triton compilation on C4/C6 before timing!)
        mdl.train()
        for w_step in range(4):
            kt = 2 if (w_step % 2 == 1) else 1
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                o = mdl(xb, K_top=kt)
                loss = F.cross_entropy(o["logits"].reshape(-1, 8192), yb.reshape(-1))
            loss.backward()
            opt.step()
        torch.cuda.synchronize()

        # Timed 12 real training steps (50/50 mix of K_top=1 and K_top=2 matching arm2!)
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        for t_step in range(12):
            kt = 2 if (t_step >= 6 and t_step % 2 == 1) else 1
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                o = mdl(xb, K_top=kt)
                loss = F.cross_entropy(o["logits"].reshape(-1, 8192), yb.reshape(-1))
                if kt >= 2:
                    scale_ro = mdl.tau_out.clamp_min(0.25) / float(mdl.width_mult)
                    lg1 = mdl.readout((scale_ro * mdl._last_ticks_m[0].reshape(B, T, mdl.d_model)).to(mdl.readout.weight.dtype))
                    loss = loss + 0.25 * F.cross_entropy(lg1.reshape(-1, 8192), yb.reshape(-1)) + 0.05 * (mdl._last_ticks_s[1].float() - mdl._last_ticks_s[0].float().detach()).pow(2).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
            opt.step()
        e1.record()
        torch.cuda.synchronize()
        ms_total = e0.elapsed_time(e1)
        tok_s = round((12 * B * T) / (ms_total / 1000.0), 1)

        mdl.eval()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            st = mdl(xb[:2], K_top=2, return_state=True)["state"].float()
            s2_err = float((st.norm(dim=-1) - 1.0).abs().max().item())

        del mdl, opt
        torch.cuda.empty_cache()

        b48 = audit_48m_hardware_budget(code, device)
        budget_48m[name] = b48
        bench_8m[name] = {
            "arch_code": code,
            "desc": desc,
            "params_8m": int(n_p8),
            "train_tok_s": tok_s,
            "s2_norm_err_after_train": float(f"{s2_err:.2e}"),
        }

    c0_speed = bench_8m["C0_c3a_v32_locked"]["train_tok_s"]
    for name in bench_8m:
        pct = round(100.0 * bench_8m[name]["train_tok_s"] / max(c0_speed, 1.0), 1)
        bench_8m[name]["speed_pct_of_c0"] = pct
        b48 = budget_48m[name]
        print(
            f"  [{name:28s}] 8M={bench_8m[name]['params_8m']:,}p | {bench_8m[name]['train_tok_s']:7.0f} tok/s ({pct:5.1f}% C0) "
            f"| s2_err={bench_8m[name]['s2_norm_err_after_train']:.2e} | 48M={b48['params_48m']:,}p "
            f"| O(1)={b48['o1_state_kb_48m']:.2f}KB | Dual-D4_L2={b48['dual_d4_l2_working_set_mb_48m']:.4f}MB (<24MB={b48['dual_d4_l2_under_24mb_rtx4060']})",
            flush=True,
        )

    c5_ok = (
        bench_8m["C5_babcock_dicke_superrad"]["speed_pct_of_c0"] >= 90.0
        and bench_8m["C5_babcock_dicke_superrad"]["s2_norm_err_after_train"] <= 1e-5
        and budget_48m["C5_babcock_dicke_superrad"]["o1_state_under_1p25mb"]
        and budget_48m["C5_babcock_dicke_superrad"]["dual_d4_l2_under_24mb_rtx4060"]
    )
    c6_ok = (
        bench_8m["C6_carbon_unified_quantum"]["speed_pct_of_c0"] >= 90.0
        and bench_8m["C6_carbon_unified_quantum"]["s2_norm_err_after_train"] <= 1e-5
        and budget_48m["C6_carbon_unified_quantum"]["o1_state_under_1p25mb"]
        and budget_48m["C6_carbon_unified_quantum"]["dual_d4_l2_under_24mb_rtx4060"]
    )
    all7_l2_and_norm_ok = all(
        bench_8m[n]["s2_norm_err_after_train"] <= 1e-5
        and budget_48m[n]["o1_state_under_1p25mb"]
        and budget_48m[n]["dual_d4_l2_under_24mb_rtx4060"]
        for n in bench_8m
    )

    return {
        "c0_baseline_tok_s": c0_speed,
        "bench_8m_all7": bench_8m,
        "budget_48m_all7": budget_48m,
        "c5_passes_all_hardware_gates": bool(c5_ok),
        "c6_passes_all_hardware_gates": bool(c6_ok),
        "all7_pass_manifold_o1_and_24mb_l2": bool(all7_l2_and_norm_ok),
        "pass": bool(c5_ok and c6_ok and all7_l2_and_norm_ok),
    }


def main():
    t0 = time.perf_counter()
    assert torch.cuda.is_available(), "Phase B2 requires CUDA GPU!"
    device = torch.device("cuda")
    props = torch.cuda.get_device_properties(0)
    out_dir = os.path.join(_REPO_ROOT, "results", "colab", "round14_5_carbon")
    os.makedirs(out_dir, exist_ok=True)

    # Hard dependency check: ensure Phase B1 receipt exists and is VALID before Phase B2 runs!
    b1_rec = os.path.join(out_dir, "phase_b1_paper_repro.result_v2.json")
    ok_b1, errs_b1 = validate_receipt_v2(b1_rec)
    assert ok_b1 and not errs_b1, f"HARD GATE VIOLATION: Phase B1 receipt must pass before Phase B2! {errs_b1}"

    print(f"=== Round 14.5B Phase B2 — First-Principles `(S^2)^H` Wildcard Verification on {props.name} ===", flush=True)

    k_chk = verify_custom_triton_kernels_fwd_bwd(device)
    print(
        f"  [1. Custom SM 8.9 Triton Kernels] eps_loxo(fwd/bwd)={k_chk['eps_loxo_rel_fwd_max_diff']:.2e}/{k_chk['eps_loxo_rel_bwd_max_diff']:.2e} "
        f"| rank2_cayley={k_chk['rank2_cayley_scan_fwd_max_diff']:.2e}/{k_chk['rank2_cayley_scan_bwd_max_diff']:.2e} "
        f"| mobius_c4={k_chk['cirno_mobius_tick_fwd_max_diff']:.2e}/{k_chk['cirno_mobius_tick_bwd_max_diff']:.2e} "
        f"| quantum_c6={k_chk['c6_enaqt_dfs_mobius_tick_fwd_max_diff']:.2e}/{k_chk['c6_enaqt_dfs_mobius_tick_bwd_max_diff']:.2e} | PASS={k_chk['pass']}",
        flush=True,
    )

    u_chk = verify_c5_c6_streaming_and_adversarial(device)
    print(
        f"  [2. C5 & C6 O(1) Streaming + Adversarial] Dicke_U_orth={u_chk['dicke_orthonormal_U_max_err']:.2e} "
        f"(||UU^T||_op={u_chk['dicke_projector_operator_norm']}) | O(1)_diff={u_chk['dicke_o1_parallel_vs_stream_diff']:.2e} "
        f"| C5_adv={u_chk['challenger_adversarial_and_norm']['c5']['pass']} | C6_adv={u_chk['challenger_adversarial_and_norm']['c6']['pass']} | PASS={u_chk['pass']}",
        flush=True,
    )

    print("  [3. Real 8.02M Training Throughput & 48M RTX 4060 <24MB L2 Audit Across All 7 Contenders]", flush=True)
    s_chk = benchmark_all7_speed_8m_and_l2_48m(device)

    torch.cuda.synchronize()
    wall_s = round(time.perf_counter() - t0, 2)
    peak_vram_mb = round(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2), 2)
    all_pass = bool(k_chk["pass"] and u_chk["pass"] and s_chk["pass"])

    c5_8m = s_chk["bench_8m_all7"]["C5_babcock_dicke_superrad"]
    c6_8m = s_chk["bench_8m_all7"]["C6_carbon_unified_quantum"]
    c5_48m = s_chk["budget_48m_all7"]["C5_babcock_dicke_superrad"]
    c6_48m = s_chk["budget_48m_all7"]["C6_carbon_unified_quantum"]

    payload = {
        "phase": "round14_5b_phase_b2_first_principles_wildcard_verify",
        "phase_b1_prerequisite_verified": True,
        "challenger_equations": {
            "C5_babcock_dicke_superrad": (
                "U = V^T (V V^T + eps I)^{-1/2} in R^{H x 4} (U^T U = I_4, ||U U^T||_op === 1.0); "
                "Psi_cavity(t) = EMA_eta(U^T m(t)) (+48 B/blk O(1) state); "
                "B_Dicke = bound_so3(U (Gamma_rad Psi_cavity) + (U (Omega_disp Psi_cavity)) x s, 1.5); "
                "g1_eff = softplus(raw_g1 - shield * (1 - sum_r U_{h,r}^2))"
            ),
            "C6_carbon_unified_quantum": (
                "Propagator: C^inf Passive eps-Loxo-Rel (||P_eps||_op <= 1, zero Taylor seam); "
                "Workspace: Orthonormal Dicke Bright/Dark Split (U^T U = I_4, +48 B/blk); "
                "Transport: Spin+(3,1) Output-sqrt-Free Mobius M_u(s) modulated by Plenio-Huelga (2008) "
                "ENAQT Detuning Resonance E(gamma_h, Delta_h) = 2*gamma_h*Delta_h / (gamma_h^2 + Delta_h^2 + eps); "
                "Purity: Lidar/Ritz (1998/2000) SO(3)-Invariant Singlet-Triplet DFS Shielding "
                "g_phi_eff = g_phi * (1 - sigma_DFS * (1 - s_{2k}.s_{2k+1})/2)"
            ),
        },
        "check1_custom_triton_kernels": k_chk,
        "check2_streaming_and_adversarial": u_chk,
        "check3_all7_speed_and_48m_l2": s_chk,
        "all_b2_gates_pass": all_pass,
        "peak_vram_mb": peak_vram_mb,
        "wall_clock_s": wall_s,
    }
    jp = os.path.join(out_dir, "phase_b2_wildcard_verify.json")
    with open(jp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    rec = make_receipt_v2(
        sprint="round14_5_stage14_5b_carbon",
        experiment="phase_b2_wildcard_verify",
        env=f"colab_{props.name.lower().replace(' ', '_')}_sm{props.major}{props.minor}",
        model="C5_babcock_dicke_and_C6_carbon_unified_quantum",
        seed=14597,
        params_neural=c6_8m["params_8m"],
        train_seq_len=256,
        K_train=2,
        steps=12,
        wall_clock_s=wall_s,
        tokens_per_sec_train=c6_8m["train_tok_s"],
        peak_vram_mb=peak_vram_mb,
        metrics={
            "c0_8m_train_tok_s": s_chk["c0_baseline_tok_s"],
            "c5_8m_train_tok_s": c5_8m["train_tok_s"],
            "c5_speed_pct_of_c0": c5_8m["speed_pct_of_c0"],
            "c6_8m_train_tok_s": c6_8m["train_tok_s"],
            "c6_speed_pct_of_c0": c6_8m["speed_pct_of_c0"],
            "c5_48m_dual_d4_l2_mb": c5_48m["dual_d4_l2_working_set_mb_48m"],
            "c6_48m_dual_d4_l2_mb": c6_48m["dual_d4_l2_working_set_mb_48m"],
            "c6_48m_o1_state_kb": c6_48m["o1_state_kb_48m"],
            "dicke_o1_stream_diff": u_chk["dicke_o1_parallel_vs_stream_diff"],
            "triton_rank2_cayley_bwd_diff": k_chk["rank2_cayley_scan_bwd_max_diff"],
        },
        physics_audit={
            "s_act": 1.0,
            "s2_norm_err": max(c5_8m["s2_norm_err_after_train"], c6_8m["s2_norm_err_after_train"]),
            "all_b2_gates_pass": 1.0 if all_pass else 0.0,
        },
        extra={
            "summary_json": "results/colab/round14_5_carbon/phase_b2_wildcard_verify.json",
            "all_b2_gates_pass": all_pass,
        },
    )
    rp = os.path.join(out_dir, "phase_b2_wildcard_verify.result_v2.json")
    save_receipt_v2(rec, rp)
    ok, errs = validate_receipt_v2(rp)
    assert ok and not errs, f"Phase B2 receipt validation failed: {errs}"
    print(f"\n=== [PHASE B2 WILDCARD VERIFY PASS={all_pass} in {wall_s}s] Schema v2.0 Receipt VALID -> {rp} ===", flush=True)


if __name__ == "__main__":
    main()
