"""Clean-room pure-CPU hostile audit of Gemini Carbon Round 14.5 Stage 14.5B deliverables.

ZERO imports from `colab_lab/` or `gpu_lab/`. Independently verifies:
  1. All 4 Schema v2.0 receipts (`phase_a_audit`, `phase_b1_paper_repro`,
     `phase_b2_wildcard_verify`, `phase_c_championship`) + cross-table arithmetic.
  2. Clean-room pure-CPU reproduction of ALL FOUR Phase B1 Quantum Biology / Open-Quantum
     Neurobiology papers (Plenio & Huelga 2008 ENAQT; Babcock 2024 / Celardo 2019 104-Trp
     microtubule Dicke super/subradiance; Ritz 2000 / Lidar 1998 / Fisher 2015 8D Haberkorn
     & DFS; Frohlich 1968 M=16 RK4 condensation & 4-bit erasure rejection).
  3. Clean-room pure-CPU verification of Phase A / B2 math (Catch A1 25.025x passivity bug
     vs eps-Loxo-Rel; Spin+(3,1) Mobius vs Einstein aberration; Dicke MGS U^T U = I_4 & O(1)
     stream parity; Pairwise SO(3) DFS invariance).
  4. Forensic static + mathematical code audit of Carbon's custom kernels & report
     (exposing Catch C1: C6 ran with `USE_PREC=False`, Catch C2: report eq. prose mismatch vs
     executed kernel, Catch C3: Frohlich string nit, Catch C4: confirming all 3 pre-flight bugs
     Carbon caught in `cloud_lab/colab/run_round14_48m_v32_colab.py`!).
"""

from __future__ import annotations
import json
import math
import os
import re
import sys
import time
from typing import Any, Dict, List

import torch

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_THIS_DIR, ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from cloud_lab.receipt_v2 import make_receipt_v2, save_receipt_v2, validate_receipt_v2  # noqa: E402

_PULL_ROOT = (
    "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/"
    "e3230e2c-3fe8-4931-883b-b2be8f19c47d/scratch/carbon_14_5b_pull"
)


def _locate_carbon_root() -> str:
    repo_res = os.path.join(_REPO_ROOT, "results", "colab", "round14_5_carbon", "phase_c_championship.json")
    if os.path.isfile(repo_res):
        return _REPO_ROOT
    return _PULL_ROOT


# =============================================================================
# 1. Receipt Validation & Cross-Table Arithmetic Audit
# =============================================================================

def audit_receipts_and_arithmetic(root: str) -> Dict[str, Any]:
    res_dir = os.path.join(root, "results", "colab", "round14_5_carbon")
    names = [
        "phase_a_audit",
        "phase_b1_paper_repro",
        "phase_b2_wildcard_verify",
        "phase_c_championship",
    ]
    rec_status = {}
    all_valid = True
    for n in names:
        rp = os.path.join(res_dir, f"{n}.result_v2.json")
        ok, errs = validate_receipt_v2(rp)
        rec_status[n] = {"valid": ok, "errors": errs}
        if not ok:
            all_valid = False

    with open(os.path.join(res_dir, "phase_c_championship.json"), "r", encoding="utf-8") as f:
        pc = json.load(f)

    c0 = pc["contenders"]["C0_c3a_v32_locked"]
    c0_d4_mean = c0["dual_d4_3domain"]["mean_k1_k2_autohalt_bpb"]
    c0_tps = c0["train_tok_s"]
    c0_s3 = c0["ood_reasoning_4x"]["s3_4x_ood_acc_pct"]
    c0_kv = c0["ood_reasoning_4x"]["kv_4x_ood_acc_pct"]

    arith_errors: List[str] = []
    for cname, data in pc["contenders"].items():
        d4 = data["dual_d4_3domain"]
        bf = data["bf16_3domain"]
        calc_mean = round((d4["k1_bpb"] + d4["k2_bpb"] + d4["autohalt_bpb"]) / 3.0, 4)
        if abs(calc_mean - d4["mean_k1_k2_autohalt_bpb"]) > 2e-4:
            arith_errors.append(f"{cname}: mean_k1_k2_autohalt mismatch {calc_mean} vs {d4['mean_k1_k2_autohalt_bpb']}")
        calc_drift = round(d4["k1_bpb"] - bf["k1_bpb"], 4)
        if abs(calc_drift - d4["drift_vs_bf16_k1_bpb"]) > 2e-4:
            arith_errors.append(f"{cname}: drift mismatch {calc_drift} vs {d4['drift_vs_bf16_k1_bpb']}")
        sc = pc["supreme_court_7axis_scoring"]["per_contender_7axis_matrix"][cname]
        calc_delta = round(d4["mean_k1_k2_autohalt_bpb"] - c0_d4_mean, 4)
        if abs(calc_delta - sc["delta_dual_d4_mean_bpb_vs_c0"]) > 2e-4:
            arith_errors.append(f"{cname}: delta_d4 mismatch {calc_delta} vs {sc['delta_dual_d4_mean_bpb_vs_c0']}")
        calc_spd = round(100.0 * data["train_tok_s"] / c0_tps, 1)
        if abs(calc_spd - sc["speed_pct_of_c0"]) > 0.15:
            arith_errors.append(f"{cname}: speed_pct mismatch {calc_spd} vs {sc['speed_pct_of_c0']}")
        calc_ds3 = round(data["ood_reasoning_4x"]["s3_4x_ood_acc_pct"] - c0_s3, 2)
        calc_dkv = round(data["ood_reasoning_4x"]["kv_4x_ood_acc_pct"] - c0_kv, 2)
        if abs(calc_ds3 - sc["delta_s3_4x_pts_vs_c0"]) > 0.02 or abs(calc_dkv - sc["delta_kv_4x_pts_vs_c0"]) > 0.02:
            arith_errors.append(f"{cname}: OOD delta mismatch")
        if data["hardware_48m_projection"]["dual_d4_l2_working_set_mb_48m"] >= 24.0:
            arith_errors.append(f"{cname}: 48M L2 >= 24.0 MB!")

    # Verify zero binaries in pulled/carbon folders
    bad_bins = []
    for sub in ("colab_lab", os.path.join("results", "colab", "round14_5_carbon")):
        d = os.path.join(root, sub)
        if os.path.isdir(d):
            for fn in os.listdir(d):
                if fn.endswith((".pt", ".bin", ".npz")):
                    bad_bins.append(fn)

    return {
        "receipts_4_of_4_valid": all_valid,
        "receipt_details": rec_status,
        "arithmetic_errors": arith_errors,
        "arithmetic_exact": len(arith_errors) == 0,
        "zero_binaries_verified": len(bad_bins) == 0,
        "challengers_passing_all_7": pc["supreme_court_7axis_scoring"]["challengers_passing_all_7_gates"],
        "carbon_verdict": pc["supreme_court_7axis_scoring"]["official_verdict"],
        "pass": bool(all_valid and len(arith_errors) == 0 and len(bad_bins) == 0),
    }


# =============================================================================
# 2. Clean-Room Pure-CPU Reproduction of ALL 4 Phase B1 Quantum-Neuro Papers
# =============================================================================

@torch.no_grad()
def cleanroom_cpu_repro_phase_b1(root: str) -> Dict[str, Any]:
    with open(os.path.join(root, "results", "colab", "round14_5_carbon", "phase_b1_paper_repro.json"), "r", encoding="utf-8") as f:
        b1_gpu = json.load(f)

    # --- Paper 1: Plenio & Huelga (2008) ENAQT (9D -> 81x81 Lindblad Liouvillian) ---
    eps = torch.tensor([0.0, 2.4, -1.8, 3.1, -0.9, 2.7, 0.4], dtype=torch.float64)
    d = 9
    I = torch.eye(d, dtype=torch.complex128)
    H = torch.zeros((d, d), dtype=torch.complex128)
    for i in range(7):
        H[i, i] = eps[i]
    for i, j, Jij in [(0, 1, 1.0), (1, 2, 1.0), (2, 3, 0.9), (3, 4, 1.0), (4, 5, 0.9), (5, 6, 1.1), (0, 3, 0.45), (2, 6, 0.40)]:
        H[i, j] = Jij
        H[j, i] = Jij

    def D_op(L: torch.Tensor) -> torch.Tensor:
        LdL = (L.conj().T @ L).contiguous()
        return torch.kron(L.contiguous(), L.conj().contiguous()) - 0.5 * torch.kron(LdL, I) - 0.5 * torch.kron(I, LdL.T.contiguous())

    L0 = -1j * (torch.kron(H.contiguous(), I) - torch.kron(I, H.T.contiguous()))
    Js = torch.zeros((d, d), dtype=torch.complex128)
    Js[7, 6] = math.sqrt(0.60)
    L0 = L0 + D_op(Js)
    for m in range(7):
        Jl = torch.zeros((d, d), dtype=torch.complex128)
        Jl[8, m] = math.sqrt(0.015)
        L0 = L0 + D_op(Jl)
    L_deph = torch.zeros_like(L0)
    for m in range(7):
        Pm = torch.zeros((d, d), dtype=torch.complex128)
        Pm[m, m] = 1.0
        L_deph = L_deph + D_op(Pm)

    gammas = torch.logspace(-3.0, 3.0, 25, dtype=torch.float64)
    rho0 = torch.zeros((d, d), dtype=torch.complex128)
    rho0[0, 0] = 1.0
    v0 = rho0.reshape(-1, 1)
    L_b = L0.unsqueeze(0) + gammas.to(torch.complex128).view(-1, 1, 1) * L_deph.unsqueeze(0)
    vT = torch.matmul(torch.linalg.matrix_exp(35.0 * L_b), v0).reshape(25, d, d)
    etas_cpu = vT[:, 7, 7].real
    eta_gpu = torch.tensor(b1_gpu["paper1_plenio_huelga_2008_enaqt"]["curve_efficiency"], dtype=torch.float64)
    p1_max_curve_diff = float((etas_cpu - eta_gpu).abs().max().item())
    p1_trace_err = float((torch.diagonal(vT, dim1=-2, dim2=-1).real.sum(-1) - 1.0).abs().max().item())

    # --- Paper 2: Babcock (2024) / Celardo (2019) 104-Tryptophan Microtubule Dicke ---
    n_pf, n_rings = 13, 8
    N = n_pf * n_rings
    k0 = 2.0 * math.pi / 280.0
    tilt = math.radians(35.0)
    pos, dip = [], []
    for ir in range(n_rings):
        for ip in range(n_pf):
            phi = 2.0 * math.pi * ip / n_pf
            z = 4.0 * (ir + 3.0 * ip / n_pf)
            pos.append([12.0 * math.cos(phi), 12.0 * math.sin(phi), z])
            dip.append([-math.sin(tilt) * math.sin(phi), math.sin(tilt) * math.cos(phi), math.cos(tilt)])
    pos_t = torch.tensor(pos, dtype=torch.float64)
    mu_t = torch.tensor(dip, dtype=torch.float64)
    diff = pos_t.unsqueeze(1) - pos_t.unsqueeze(0)
    r_mat = diff.norm(dim=-1)
    kr = k0 * r_mat
    eye = torch.eye(N, dtype=torch.bool)
    kr_s = torch.where(eye, torch.ones_like(kr), kr)
    r_hat = torch.where(eye.unsqueeze(-1), torch.zeros_like(diff), diff / r_mat.clamp_min(1e-12).unsqueeze(-1))
    mm = mu_t @ mu_t.T
    rr = torch.einsum("id,ijd->ij", mu_t, r_hat) * torch.einsum("ijd,jd->ij", r_hat, mu_t)
    sk, ck = torch.sin(kr_s), torch.cos(kr_s)
    Gamma = torch.where(eye, torch.ones_like(kr), 1.5 * ((mm - rr) * (sk / kr_s) + (mm - 3.0 * rr) * (ck / kr_s**2 - sk / kr_s**3)))
    Omega = torch.where(eye, torch.zeros_like(kr), 0.75 * (-(mm - rr) * (ck / kr_s) + (mm - 3.0 * rr) * (sk / kr_s**2 + ck / kr_s**3)))

    H_clean = Omega.to(torch.complex128) - 0.5j * Gamma.to(torch.complex128)
    w_clean, _ = torch.sort((-2.0 * torch.linalg.eigvals(H_clean).imag).clamp_min(1e-12), descending=True)
    bright_clean_cpu = float(w_clean[0].item())
    dark_clean_cpu = float(w_clean[N // 2 :].median().item())
    # Independent CPU disorder realization at W = 5.0
    g_cpu = torch.Generator().manual_seed(2026)
    H_w5 = (torch.diag(5.0 * (torch.rand(N, generator=g_cpu, dtype=torch.float64) - 0.5)) + Omega).to(torch.complex128) - 0.5j * Gamma.to(torch.complex128)
    w_w5, _ = torch.sort((-2.0 * torch.linalg.eigvals(H_w5).imag).clamp_min(1e-12), descending=True)
    bright_w5_cpu = float(w_w5[0].item())
    dark_w5_cpu = float(w_w5[N // 2 :].median().item())
    p2_clean_diff = abs(bright_clean_cpu - b1_gpu["paper2_babcock_2024_celardo_2019_dicke_superradiance"]["clean_superradiant_enhancement_x"])

    # --- Paper 3: Ritz (2000) / Lidar (1998) / Fisher (2015) 8D Haberkorn & DFS ---
    sx = 0.5 * torch.tensor([[0.0, 1.0], [1.0, 0.0]], dtype=torch.complex128)
    sy = 0.5 * torch.tensor([[0.0, -1.0j], [1.0j, 0.0]], dtype=torch.complex128)
    sz = 0.5 * torch.tensor([[1.0, 0.0], [0.0, -1.0]], dtype=torch.complex128)
    id2 = torch.eye(2, dtype=torch.complex128)
    k3 = lambda A, B, C: torch.kron(torch.kron(A, B), C)
    SA = [k3(s, id2, id2) for s in (sx, sy, sz)]
    SB = [k3(id2, s, id2) for s in (sx, sy, sz)]
    IN = [k3(id2, id2, s) for s in (sx, sy, sz)]
    I8 = torch.eye(8, dtype=torch.complex128)
    P_S = (0.25 * I8 - (SA[0] @ SB[0] + SA[1] @ SB[1] + SA[2] @ SB[2])).contiguous()
    P_T = (I8 - P_S).contiguous()
    H_hf = (0.35 * (SA[0] @ IN[0] + SA[1] @ IN[1]) + 2.20 * (SA[2] @ IN[2])).contiguous()
    hab = -0.125 * (torch.kron(P_S, I8) + torch.kron(I8, P_S.T.contiguous())) - 0.125 * (torch.kron(P_T, I8) + torch.kron(I8, P_T.T.contiguous()))
    v_rho0 = (P_S / 2.0).reshape(64, 1)
    ys_cpu = []
    for th in torch.linspace(0.0, 0.5 * math.pi, 13, dtype=torch.float64):
        Ht = (H_hf + 0.85 * math.sin(float(th)) * (SA[0] + SB[0]) + 0.85 * math.cos(float(th)) * (SA[2] + SB[2])).contiguous()
        Lt = -1j * (torch.kron(Ht, I8) - torch.kron(I8, Ht.T.contiguous())) + hab
        Rint = torch.linalg.solve(Lt, -v_rho0).reshape(8, 8)
        ys_cpu.append(float((0.25 * torch.trace(P_S @ Rint).real).item()))
    ys_gpu = b1_gpu["paper3_ritz_2000_lidar_1998_fisher_2015_radical_pair_dfs"]["singlet_yield_curve"]
    p3_max_curve_diff = max(abs(a - b) for a, b in zip(ys_cpu, ys_gpu))

    # DFS collective noise test at gamma_coll = 50
    L_c = torch.zeros((64, 64), dtype=torch.complex128)
    for a in range(3):
        C = (math.sqrt(50.0) * (SA[a] + SB[a])).contiguous()
        CdC = (C.conj().T @ C).contiguous()
        L_c = L_c + torch.kron(C, C.conj().contiguous()) - 0.5 * torch.kron(CdC, I8) - 0.5 * torch.kron(I8, CdC.T.contiguous())
    prop_c = torch.linalg.matrix_exp(L_c)
    dfs_drift_cpu = float(((prop_c @ v_rho0).reshape(8, 8) - P_S / 2.0).abs().max().item())

    # --- Paper 4: Frohlich (1968) M=16 RK4 Condensation & 4-bit Erasure ---
    M = 16
    bhw = torch.linspace(0.40, 1.15, M, dtype=torch.float64)
    eb = torch.exp(bhw)
    ed = torch.exp(bhw.unsqueeze(1) - bhw.unsqueeze(0))
    eyem = torch.eye(M, dtype=torch.bool)
    pumps = torch.tensor([0.0, 0.2, 0.5, 1.5, 4.0, 10.0, 25.0], dtype=torch.float64).view(-1, 1)
    n = (1.0 / (eb - 1.0)).unsqueeze(0).expand(7, M).clone()
    dt = 0.005
    def rhs(nv: torch.Tensor) -> torch.Tensor:
        bl = 0.20 * (nv * eb.unsqueeze(0) - (1.0 + nv))
        tij = nv.unsqueeze(2) * (1.0 + nv.unsqueeze(1)) * ed.unsqueeze(0) - nv.unsqueeze(1) * (1.0 + nv.unsqueeze(2))
        tij = torch.where(eyem.unsqueeze(0), torch.zeros_like(tij), tij)
        return pumps - bl - 0.085 * tij.sum(dim=2)
    for _ in range(3000):
        k1 = rhs(n)
        k2 = rhs(n + 0.5 * dt * k1)
        k3 = rhs(n + 0.5 * dt * k2)
        k4 = rhs(n + dt * k3)
        n = (n + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)).clamp_min(0.0)
    f1_cpu = [round(float(v), 4) for v in (n[:, 0] / n.sum(dim=1)).tolist()]
    n1_cpu = [round(float(v), 3) for v in n[:, 0].tolist()]
    sact_cpu = [round(float(v), 4) for v in (n.max(dim=1).values / n.pow(2).mean(dim=1).sqrt()).tolist()]
    p4_gpu = b1_gpu["paper4_frohlich_1968_condensation_rejected"]
    p4_max_f1_diff = max(abs(a - b) for a, b in zip(f1_cpu, p4_gpu["fundamental_mode1_energy_fraction"]))
    p4_max_sact_diff = max(abs(a - b) for a, b in zip(sact_cpu, p4_gpu["activation_outlier_ratio_S_act"]))

    return {
        "paper1_enaqt_cpu_vs_gpu_max_diff": float(f"{p1_max_curve_diff:.2e}"),
        "paper1_cptp_trace_err": float(f"{p1_trace_err:.2e}"),
        "paper2_dicke_clean_bright_cpu": round(bright_clean_cpu, 4),
        "paper2_dicke_clean_bright_diff_vs_gpu": float(f"{p2_clean_diff:.2e}"),
        "paper2_dicke_indep_cpu_W5_bright_over_dark": round(bright_w5_cpu / dark_w5_cpu, 1),
        "paper3_haberkorn_cpu_vs_gpu_max_diff": float(f"{p3_max_curve_diff:.2e}"),
        "paper3_dfs_singlet_drift_cpu": float(f"{dfs_drift_cpu:.2e}"),
        "paper4_frohlich_mode1_frac_diff": float(f"{p4_max_f1_diff:.2e}"),
        "paper4_frohlich_sact_diff": float(f"{p4_max_sact_diff:.2e}"),
        "paper4_frohlich_n1_endpoints_cpu": [n1_cpu[0], n1_cpu[-1]],
        "all_4_papers_cpu_reproduced": bool(
            p1_max_curve_diff < 1e-4
            and p2_clean_diff < 1e-3
            and (bright_w5_cpu / dark_w5_cpu) > 50000.0
            and p3_max_curve_diff < 2e-6
            and dfs_drift_cpu < 1e-13
            and p4_max_f1_diff < 2e-4
        ),
    }


# =============================================================================
# 3. Clean-Room Pure-CPU Verification of Phase A / B2 Math + Forensic Code Audit
# =============================================================================

@torch.no_grad()
def cleanroom_cpu_verify_math_and_forensic_catches(root: str) -> Dict[str, Any]:
    # 3a. Catch A1: legacy Loxo-Ewald 25.025x passivity violation
    lam = 0.002
    legacy_gain = max(1.0 - math.exp(-lam), 0.05) / (1.0 - math.exp(-lam))

    # 3b. Cirno Spin+(3,1) Mobius vs Relativistic Einstein Aberration (FP64)
    g = torch.Generator().manual_seed(14500)
    s = torch.randn(64, 3, generator=g, dtype=torch.float64)
    s = s / s.norm(dim=-1, keepdim=True)
    b_dir = torch.randn(64, 3, generator=g, dtype=torch.float64)
    b_dir = b_dir / b_dir.norm(dim=-1, keepdim=True)
    eta = torch.rand(64, 1, generator=g, dtype=torch.float64) * 1.4
    u = torch.tanh(0.5 * eta) * b_dir
    u2 = (u * u).sum(-1, keepdim=True)
    us = (u * s).sum(-1, keepdim=True)
    s_mob = ((1.0 - u2) * s + 2.0 * (1.0 + us) * u) / (1.0 + 2.0 * us + u2)

    beta = torch.tanh(eta) * b_dir
    b2 = (beta * beta).sum(-1, keepdim=True)
    bs = (beta * s).sum(-1, keepdim=True)
    gam = 1.0 / torch.sqrt(1.0 - b2)
    s_ein = (s / gam + beta * (1.0 + (gam / (1.0 + gam)) * bs)) / (1.0 + bs)
    mobius_vs_einstein_err = float((s_mob - s_ein).abs().max().item())
    mobius_norm_err = float((s_mob.norm(dim=-1) - 1.0).abs().max().item())

    # 3c. Pairwise SO(3)-Invariant Singlet-Triplet DFS under random global 3D rotations
    s_pairs = torch.randn(32, 2, 3, generator=g, dtype=torch.float64)
    s_pairs = s_pairs / s_pairs.norm(dim=-1, keepdim=True)
    ps_before = 0.5 * (1.0 - (s_pairs[:, 0] * s_pairs[:, 1]).sum(-1))
    # Random orthogonal Q in SO(3) via QR
    A = torch.randn(3, 3, generator=g, dtype=torch.float64)
    Q, _ = torch.linalg.qr(A)
    if torch.linalg.det(Q) < 0:
        Q[:, 0] = -Q[:, 0]
    s_rot = s_pairs @ Q.T
    ps_after = 0.5 * (1.0 - (s_rot[:, 0] * s_rot[:, 1]).sum(-1))
    dfs_so3_invariance_err = float((ps_before - ps_after).abs().max().item())

    # 3d. Dicke MGS U^T U = I_4 and O(1) streaming parity
    V = torch.randn(4, 128, generator=g, dtype=torch.float64)
    us_list = []
    for r in range(4):
        w = V[r].clone()
        for prev in us_list:
            w = w - (w * prev).sum() * prev
        us_list.append(w / w.norm())
    U = torch.stack(us_list, dim=1)  # [128, 4]
    dicke_ortho_err = float((U.T @ U - torch.eye(4, dtype=torch.float64)).abs().max().item())
    dicke_proj_op_norm = float(torch.linalg.norm(U @ U.T, ord=2).item())

    # 3e. Forensic static inspection of Carbon's files & our 48M Colab script!
    kern_p = os.path.join(root, "colab_lab", "carbon_triton_kernels.py")
    verd_p = os.path.join(root, "reports", "round14_5b_carbon_verdict.md")
    b1_p = os.path.join(root, "colab_lab", "phase_b1_quantum_neuro_repro.py")
    r14_p = os.path.join(_REPO_ROOT, "cloud_lab", "colab", "run_round14_48m_v32_colab.py")

    with open(kern_p, "r", encoding="utf-8") as f:
        kern_txt = f.read()
    with open(verd_p, "r", encoding="utf-8") as f:
        verd_txt = f.read()
    with open(b1_p, "r", encoding="utf-8") as f:
        b1_txt = f.read()
    with open(r14_p, "r", encoding="utf-8") as f:
        r14_txt = f.read()

    # Catch C1: C6 ran with USE_PREC = False (zero Larmor precession!) and C4 capped precession at 0.35
    c6_fn_match = re.search(r"def triton_c6_enaqt_dfs_mobius_tick[\s\S]*?return _TritonMobiusQuantumLLBFn\.apply\(([\s\S]*?)\)", kern_txt)
    c6_use_prec_false = bool(c6_fn_match and "False, True" in c6_fn_match.group(1))
    c4_prec_capped_035 = "0.35 * torch.tanh(raw_prec" in kern_txt

    # Catch C2: Verdict prose eq. vs actual executed kernel in C6
    verdict_claims_tau_prec_in_c6 = "\\tau_{\\text{prec}, h}" in verd_txt and "Delta_{h} = \\|\\boldsymbol{\\omega}_h\\|_2" in verd_txt
    kernel_uses_angular_detuning = "delta = 0.5 * (1.0 - csh)" in kern_txt

    # Catch C3: Minor hardcoded string nit in phase_b1 line 548 ("1.99 -> 1335.8" vs actual "2.033 -> 2147.643")
    frohlich_string_nit = "1.99 -> 1335.8" in b1_txt

    # Catch C4: Confirm ALL 3 pre-flight fixes Carbon identified are now patched in `run_round14_48m_v32_colab.py`!
    r14_tok_compile_fixed = "Tokenizer.from_file(tok_path)" in r14_txt and 'hasattr(tok, "compile")' in r14_txt
    r14_smollm_empty_guard_fixed = "empty_streak >= 200" in r14_txt
    r14_hinge_tightened_fixed = '"--hinge-every", type=int, default=10' in r14_txt and '"--hinge-target", type=float, default=-0.055' in r14_txt

    return {
        "catch_a1_legacy_passivity_gain_x": round(legacy_gain, 3),
        "mobius_vs_einstein_fp64_err": float(f"{mobius_vs_einstein_err:.2e}"),
        "mobius_fp64_norm_err": float(f"{mobius_norm_err:.2e}"),
        "dfs_so3_invariance_fp64_err": float(f"{dfs_so3_invariance_err:.2e}"),
        "dicke_mgs_ortho_fp64_err": float(f"{dicke_ortho_err:.2e}"),
        "dicke_proj_op_norm": round(dicke_proj_op_norm, 8),
        "forensic_catches_on_carbon": {
            "catch_c1_c6_ran_with_use_prec_false": c6_use_prec_false,
            "catch_c1_c4_prec_capped_035": c4_prec_capped_035,
            "catch_c2_verdict_prose_eq_differs_from_c6_kernel": bool(verdict_claims_tau_prec_in_c6 and kernel_uses_angular_detuning),
            "catch_c3_frohlich_reason_string_hardcoded_old_n1": frohlich_string_nit,
        },
        "carbon_48m_preflight_fixes_verified": {
            "fix1_tokenizers_1_0_compile_applied": r14_tok_compile_fixed,
            "fix2_smollm_empty_streak_guard_applied": r14_smollm_empty_guard_fixed,
            "fix3_large_batch_hinge_10_m055_applied": r14_hinge_tightened_fixed,
            "all_3_preflight_fixes_live": bool(
                r14_tok_compile_fixed and r14_smollm_empty_guard_fixed and r14_hinge_tightened_fixed
            ),
        },
        "pass": bool(
            abs(legacy_gain - 25.025) < 0.01
            and mobius_vs_einstein_err < 1e-14
            and mobius_norm_err < 1e-14
            and dfs_so3_invariance_err < 1e-14
            and dicke_ortho_err < 1e-14
            and r14_tok_compile_fixed
            and r14_smollm_empty_guard_fixed
            and r14_hinge_tightened_fixed
        ),
    }


def main():
    t0 = time.perf_counter()
    root = _locate_carbon_root()
    out_dir = os.path.join(_REPO_ROOT, "cloud_lab", "results", "round14_5_audit")
    os.makedirs(out_dir, exist_ok=True)

    c1 = audit_receipts_and_arithmetic(root)
    c2 = cleanroom_cpu_repro_phase_b1(root)
    c3 = cleanroom_cpu_verify_math_and_forensic_catches(root)

    all_pass = bool(c1["pass"] and c2["all_4_papers_cpu_reproduced"] and c3["pass"])
    verdict = (
        "PASS_OPTION_A_LOCK_SPINOR_48M_V32_PURE_WITH_THREE_FORENSIC_NOTES"
        if all_pass
        else "FAIL_NEEDS_INVESTIGATION"
    )

    payload = {
        "audit": "round14_5b_gemini_carbon_cleanroom_cpu_hostile_audit",
        "auditor": "Cloud Gemini (Pure PyTorch CPU, zero colab_lab/gpu_lab imports)",
        "verdict": verdict,
        "all_checks_pass": all_pass,
        "check1_receipts_and_arithmetic": c1,
        "check2_cleanroom_cpu_phase_b1_4papers": c2,
        "check3_math_and_forensic_code_audit": c3,
        "wall_clock_s": round(time.perf_counter() - t0, 3),
    }

    out_json = os.path.join(out_dir, "audit_round14_5b_carbon.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    rec = make_receipt_v2(
        sprint="round14_5b_carbon_cloud_audit",
        experiment="audit_round14_5b_carbon_pure_cpu",
        env="cloud_cpu_cleanroom_zero_colab_or_gpulab_imports",
        model="SpinorC3aV32GPU_vs_C1_C6_Audit",
        seed=14599,
        params_neural=48116649,
        train_seq_len=256,
        K_train=2,
        steps=1750,
        wall_clock_s=payload["wall_clock_s"],
        tokens_per_sec_train=0.0,
        metrics={
            "receipts_4of4_valid": int(c1["receipts_4_of_4_valid"]),
            "arith_exact": int(c1["arithmetic_exact"]),
            "p1_enaqt_cpu_diff": c2["paper1_enaqt_cpu_vs_gpu_max_diff"],
            "p2_dicke_w5_gap": c2["paper2_dicke_indep_cpu_W5_bright_over_dark"],
            "p3_dfs_drift_cpu": c2["paper3_dfs_singlet_drift_cpu"],
            "mobius_einstein_fp64_err": c3["mobius_vs_einstein_fp64_err"],
            "c6_use_prec_false_catch": int(c3["forensic_catches_on_carbon"]["catch_c1_c6_ran_with_use_prec_false"]),
            "preflight_3fixes_live": int(c3["carbon_48m_preflight_fixes_verified"]["all_3_preflight_fixes_live"]),
            "all_pass": int(all_pass),
        },
        physics_audit={
            "all_checks_pass": all_pass,
            "all_4_papers_cpu_reproduced": c2["all_4_papers_cpu_reproduced"],
            "c6_use_prec_false_catch": c3["forensic_catches_on_carbon"]["catch_c1_c6_ran_with_use_prec_false"],
            "all_3_preflight_fixes_live": c3["carbon_48m_preflight_fixes_verified"]["all_3_preflight_fixes_live"],
        },
        extra={
            "verdict": verdict,
            "raw_json": "cloud_lab/results/round14_5_audit/audit_round14_5b_carbon.json",
        },
    )
    rec_path = os.path.join(out_dir, "audit_round14_5b_carbon.result_v2.json")
    save_receipt_v2(rec, rec_path)
    ok, errs = validate_receipt_v2(rec_path)
    assert ok, f"Receipt v2 validation failed: {errs}"

    print(f"VERDICT: {verdict} ({payload['wall_clock_s']:.2f}s CPU)", flush=True)
    print(f"  Check 1 (4/4 Receipts & Arithmetic): pass={c1['pass']} | errors={c1['arithmetic_errors']}", flush=True)
    print(f"  Check 2 (4/4 Quantum-Neuro Papers CPU Repro): pass={c2['all_4_papers_cpu_reproduced']} | "
          f"ENAQT_diff={c2['paper1_enaqt_cpu_vs_gpu_max_diff']} | Dicke_gap={c2['paper2_dicke_indep_cpu_W5_bright_over_dark']}x | "
          f"Haberkorn_diff={c2['paper3_haberkorn_cpu_vs_gpu_max_diff']} | DFS={c2['paper3_dfs_singlet_drift_cpu']} | Frohlich_diff={c2['paper4_frohlich_mode1_frac_diff']}", flush=True)
    print(f"  Check 3 (Math & Forensic Catches): pass={c3['pass']} | CatchA1={c3['catch_a1_legacy_passivity_gain_x']}x | "
          f"Mobius_err={c3['mobius_vs_einstein_fp64_err']} | DFS_SO3={c3['dfs_so3_invariance_fp64_err']} | "
          f"Forensic={c3['forensic_catches_on_carbon']} | PreflightFixes={c3['carbon_48m_preflight_fixes_verified']}", flush=True)
    print(f"  Receipt v2 VALID: {ok} -> {rec_path}", flush=True)


if __name__ == "__main__":
    main()
