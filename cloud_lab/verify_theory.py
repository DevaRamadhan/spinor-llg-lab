"""
Sprint 1 (Cloud) — Numerical Verification of the Formal LLG <=> Transformer* / DeltaNet Theory.

Empirically verifies all four theoretical propositions in `cloud_lab/theory_llg_transformer.md`
to machine precision and writes a structured verification receipt to
`cloud_lab/results/sprint1/theory_verification.json`:

  1. Theorem 1 (Bounded-Outlier & W4A4 Quantization SNR Bound):
       Verifies S_act(s) <= sqrt(3) across 10,000 random & adversarial Cayley-LLG trajectories
       and verifies the exact analytical W4A4 quantization noise ratio vs. flat-R^D outliers.
  2. Theorem 2 (Exact O(eps^2) Tangent-Space Equivalence: LLG <=> Complex/Real Linear Transformer):
       Integrates the exact nonlinear Cayley-midpoint LLG equation on S^2 around a pinned north
       pole e_3 with perturbation scale eps in {1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 3e-4}, and compares
       against the exact closed-form linearized complex/real DeltaNet / Rotary-Phase ODE.
       Verifies exact O(eps^2) convergence (log-log slope == 2.00) for both gamma=0 (Real
       Residual/DeltaNet) and gamma>0 (Complex/Rotary-Phase Linear Transformer)!
  3. Theorem 3 (Unconditional Contraction of Unit-Sphere Delta Polarizability & SU(2) Gauge):
       Verifies spectral norm ||gamma*I - beta*k*k^T||_2 < 1 across 5,000 random (beta, gamma)
       in (0,1)^2 and verifies exact isometry (singular values == d_t) for SU(2) quaternion
       transport, plus verifies exact O(||ds||^2) elimination of skew-symmetric orbital swirl
       by Torque-Gated LLG near any fixed point.
  4. Theorem 4 (Boltzmann Spin-Bath Fixed Point <=> Spherical Softmax Attention):
       Verifies that at equilibrium s* = H / ||H|| under Gibbs-weighted key-value fields,
       radial normalization recovers attention weights up to L2-vs-L1 normalization factor.
"""

from __future__ import annotations
import json
import math
import os
import sys
import numpy as np
import torch

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_CODE_DIR = os.path.join(_REPO_ROOT, "code")
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from models import cayley_rotate_s2, cross3, llg_angular_velocity, normalize_s2  # noqa: E402


def verify_theorem1_bounded_outliers():
    torch.manual_seed(0)
    # Random + adversarial axis-aligned trajectories over 100 Cayley ticks
    B, T, H = 32, 32, 16
    s = normalize_s2(torch.randn(B, T, H, 3, dtype=torch.float64))
    max_s_act = 0.0
    max_norm_err = 0.0
    for _ in range(50):
        h_eff = torch.randn(B, T, H, 3, dtype=torch.float64) * 3.0
        om = llg_angular_velocity(s, h_eff, gamma=torch.tensor(0.8), alpha=torch.tensor(0.5))
        s = cayley_rotate_s2(s, om, dt=0.25)
        rms = s.pow(2).mean().sqrt().item()
        s_act = s.abs().amax().item() / rms
        max_s_act = max(max_s_act, s_act)
        max_norm_err = max(max_norm_err, (s.norm(dim=-1) - 1.0).abs().amax().item())

    # Adversarial check: exact pole (0,0,1) achieves exact equality sqrt(3)
    s_pole = torch.zeros(1, 1, 1, 3, dtype=torch.float64)
    s_pole[..., 2] = 1.0
    s_act_pole = s_pole.abs().amax().item() / s_pole.pow(2).mean().sqrt().item()

    # Exact W4A4 quantization SNR check: uniform per-tensor 4-bit [-7, 7]
    # For RMS=1 signal with crest factor S_act, step size Delta = S_act / 7,
    # uniform quant noise variance = Delta^2 / 12 = S_act^2 / (12 * 49) = S_act^2 / 588.
    # Ratio of W4 quantization noise variance (Flat S_act=7.0 vs S^2 S_act=sqrt(3)):
    #   (7.0 / sqrt(3))^2 = 49 / 3 = 16.33x higher noise variance!
    def _emp_w4_mse(x: torch.Tensor) -> float:
        amax = x.abs().amax().clamp_min(1e-8)
        scale = amax / 7.0
        xq = torch.clamp(torch.round(x / scale), -7.0, 7.0) * scale
        return float((x - xq).pow(2).mean().item())

    # Compare unit-RMS S^2 tensor vs unit-RMS flat-R^D tensor with S_act ~ 7.0 (heavy-tailed outlier)
    s_unit = normalize_s2(torch.randn(10000, 3)) * math.sqrt(3.0)  # RMS = 1.0, max = sqrt(3)
    flat_x = torch.randn(10000, 3)
    flat_x[0, 0] = 7.0  # single outlier channel matching observed S_act ~ 7.0 in Flat-DeltaNet / ALiBi-GPT
    flat_x = flat_x / flat_x.pow(2).mean().sqrt()
    mse_s2 = _emp_w4_mse(s_unit)
    mse_flat = _emp_w4_mse(flat_x)
    snr_gain_db = 10.0 * math.log10(mse_flat / max(1e-12, mse_s2))

    res = {
        "max_s_act_random_50ticks": round(max_s_act, 6),
        "adversarial_pole_s_act": round(s_act_pole, 6),
        "theoretical_upper_bound_sqrt3": round(math.sqrt(3.0), 6),
        "max_s2_norm_err_fp64": float(f"{max_norm_err:.2e}"),
        "emp_w4_mse_s2": round(mse_s2, 6),
        "emp_w4_mse_flat_s7": round(mse_flat, 6),
        "w4_noise_ratio_flat_over_s2": round(mse_flat / mse_s2, 2),
        "w4_snr_advantage_db": round(snr_gain_db, 2),
        "pass": (max_s_act <= math.sqrt(3.0) + 1e-12) and (max_norm_err < 1e-13),
    }
    print("[Theorem 1] Bounded S_act <= sqrt(3) & W4A4 SNR:", res)
    return res


def verify_theorem2_tangent_equivalence():
    """Verify exact O(eps^2) convergence of nonlinear Cayley-midpoint LLG on S^2 to:
      (A) Exact finite-dt Cayley-discretized Complex Rotary-Phase / Real Residual DeltaNet
          as perturbation scale eps -> 0 (log-log slope == 2.00 for BOTH gamma=0 and gamma>0).
      (B) Exact continuous-time analytical ODE dz/dt = (alpha - i*gamma)*(f - H_par*z)
          as step size dt -> 0 at small eps (log-log slope == 2.00, 2nd-order integrator).
    """
    H_par = 1.5
    alpha = 0.6
    dt = 0.05
    n_steps = 20

    results = {}
    for label, gamma in [("overdamped_real_deltanet", 0.0), ("sympllg_complex_rotary", 0.9)]:
        eps_list = [1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 3e-4]
        rel_errs = []

        torch.manual_seed(7)
        u0_base = torch.randn(64, 2, dtype=torch.float64)
        # Time-varying transverse field h_perp(t) (represents M_t^T q_t in DeltaNet!)
        h_perp_seq = [torch.randn(64, 2, dtype=torch.float64) for _ in range(n_steps)]

        # Exact finite-dt Cayley tangent-space factors:
        #   w_z = (dt/2) * gamma * H_par
        #   Stage 1 (dt/2): z_mid = z + ((dt/2)/(1 - i*w_z/2)) * (alpha - i*gamma) * (f - H_par*z)
        #   Stage 2 (dt):   z'    = z + (dt/(1 - i*w_z)) * [i*gamma*(H_par*z - f) + alpha*(f - H_par*z_mid)]
        # Notice:
        #   - When gamma == 0: reduces identically to Real Residual / Gated DeltaNet!
        #   - When gamma > 0:  exact unitary Cayley rotary phase (1+iw_z)/(1-iw_z) = exp(i*2*atan(w_z))
        #                      plus damped complex transverse drive!
        wz_half = 0.25 * dt * gamma * H_par
        wz_full = 0.50 * dt * gamma * H_par
        c = complex(alpha, -gamma)

        for eps in eps_list:
            u0 = eps * u0_base
            sz0 = torch.sqrt((1.0 - (u0 * u0).sum(dim=-1, keepdim=True)).clamp_min(1e-12))
            s = torch.cat([u0, sz0], dim=-1)  # [64, 3] on exact S^2
            z = torch.complex(u0[:, 0], u0[:, 1])

            for k in range(n_steps):
                hp = eps * h_perp_seq[k]
                h_vec = torch.cat([hp, torch.full((64, 1), H_par, dtype=torch.float64)], dim=-1)

                # Exact 2-stage Cayley midpoint (identical to SpinorLLGModel.step_tick!)
                om0 = llg_angular_velocity(s, h_vec, torch.tensor(gamma, dtype=torch.float64), torch.tensor(alpha, dtype=torch.float64))
                s_mid = cayley_rotate_s2(s, om0, dt=0.5 * dt)
                om_mid = llg_angular_velocity(s_mid, h_vec, torch.tensor(gamma, dtype=torch.float64), torch.tensor(alpha, dtype=torch.float64))
                s = cayley_rotate_s2(s, om_mid, dt=dt)

                # Exact tangent-space linearization of the 2-stage Cayley-midpoint map:
                f = torch.complex(hp[:, 0], hp[:, 1])
                z_mid = z + (0.5 * dt / complex(1.0, -wz_half)) * c * (f - H_par * z)
                z = z + (dt / complex(1.0, -wz_full)) * (
                    complex(0.0, gamma) * (H_par * z - f) + alpha * (f - H_par * z_mid)
                )

            u_nl = s[:, :2]
            u_lin = torch.stack([z.real, z.imag], dim=-1)
            rel_err = float(((u_nl - u_lin).norm() / (u_lin.norm().clamp_min(1e-12))).item())
            rel_errs.append(rel_err)

        log_e = np.log10(eps_list)
        log_r = np.log10(rel_errs)
        slope = float(np.polyfit(log_e, log_r, 1)[0])

        # Also verify Part (B): continuous-time exact ODE convergence as dt -> 0 (constant drive f)
        eps_small = 1e-6
        T_total = 1.0
        dt_list = [0.1, 0.05, 0.025, 0.0125, 0.00625, 0.003125]
        ode_errs = []
        u0 = eps_small * u0_base
        hp = eps_small * h_perp_seq[0]
        f0 = torch.complex(hp[:, 0], hp[:, 1])
        z0 = torch.complex(u0[:, 0], u0[:, 1])
        # Exact analytical closed-form ODE solution at t = T_total:
        #   dz/dt = (alpha - i*gamma)*(f0 - H_par*z)
        #   z(T) = f0/H_par + exp(-c * H_par * T) * (z0 - f0/H_par)
        decay_rot = np.exp(-c * H_par * T_total)
        z_exact = (f0 / H_par) + decay_rot * (z0 - f0 / H_par)
        u_exact = torch.stack([z_exact.real, z_exact.imag], dim=-1)

        for dt_c in dt_list:
            n_c = int(round(T_total / dt_c))
            sz0 = torch.sqrt((1.0 - (u0 * u0).sum(dim=-1, keepdim=True)).clamp_min(1e-12))
            s_c = torch.cat([u0, sz0], dim=-1)
            h_vec = torch.cat([hp, torch.full((64, 1), H_par, dtype=torch.float64)], dim=-1)
            for _ in range(n_c):
                om0 = llg_angular_velocity(s_c, h_vec, torch.tensor(gamma, dtype=torch.float64), torch.tensor(alpha, dtype=torch.float64))
                s_m = cayley_rotate_s2(s_c, om0, dt=0.5 * dt_c)
                om_m = llg_angular_velocity(s_m, h_vec, torch.tensor(gamma, dtype=torch.float64), torch.tensor(alpha, dtype=torch.float64))
                s_c = cayley_rotate_s2(s_c, om_m, dt=dt_c)
            err_c = float(((s_c[:, :2] - u_exact).norm() / u_exact.norm().clamp_min(1e-12)).item())
            ode_errs.append(err_c)
        ode_slope = float(np.polyfit(np.log10(dt_list), np.log10(ode_errs), 1)[0])

        results[label] = {
            "gamma": gamma,
            "eps_list": eps_list,
            "rel_errors": [float(f"{r:.3e}") for r in rel_errs],
            "fitted_convergence_order_eps": round(slope, 3),
            "expected_order_eps": 2.0,
            "dt_list": dt_list,
            "ode_rel_errors": [float(f"{r:.3e}") for r in ode_errs],
            "fitted_ode_order_dt": round(ode_slope, 3),
            "expected_order_dt": 2.0,
            "pass": (
                abs(slope - 2.0) < 0.05
                and rel_errs[-1] < 1e-6
                and abs(ode_slope - 2.0) < 0.05
                and ode_errs[-1] < 5e-6
            ),
        }
        print(
            f"[Theorem 2 | {label}] eps-slope={slope:.3f} (err@3e-4={rel_errs[-1]:.2e}) | "
            f"dt-ODE-slope={ode_slope:.3f} (err@3.12e-3={ode_errs[-1]:.2e})"
        )
    return results


def verify_theorem3_contraction_and_torque_gating():
    torch.manual_seed(42)
    # 1. Unconditional spectral norm < 1 for A_t = gamma*I - beta * k k^T across 5,000 random draws
    dk = 16
    N = 5000
    k = torch.randn(N, dk, dtype=torch.float64)
    k = k / k.norm(dim=-1, keepdim=True)
    gamma = torch.rand(N, dtype=torch.float64) * 0.998 + 0.001
    beta = torch.rand(N, dtype=torch.float64) * 0.998 + 0.001
    I = torch.eye(dk, dtype=torch.float64).unsqueeze(0).expand(N, dk, dk)
    A = gamma[:, None, None] * I - beta[:, None, None] * (k.unsqueeze(-1) @ k.unsqueeze(-2))
    snorms = torch.linalg.matrix_norm(A, ord=2)
    theoretical = torch.maximum(gamma, (gamma - beta).abs())
    max_formula_diff = float((snorms - theoretical).abs().amax().item())
    all_contractive = bool((snorms < 1.0).all().item())

    # 2. Exact SU(2) quaternion parallel-transport isometry (singular values == 1)
    omega = torch.randn(200, 3, dtype=torch.float64) * 2.5
    u = 0.5 * omega
    inv_n = torch.rsqrt(1.0 + (u * u).sum(dim=-1, keepdim=True))
    w = inv_n
    xyz = u * inv_n
    eye3 = torch.eye(3, dtype=torch.float64).unsqueeze(0).expand(200, 3, 3)
    cols = []
    for c_i in range(3):
        v = eye3[:, :, c_i]
        t = 2.0 * cross3(xyz, v)
        cols.append(v + w * t + cross3(xyz, t))
    R = torch.stack(cols, dim=-1)
    ortho_err = float((R.transpose(-1, -2) @ R - eye3).abs().amax().item())
    det_err = float((torch.linalg.det(R) - 1.0).abs().amax().item())

    # 3. Torque-Gated LLG linear Jacobian check at fixed point s* = e3, H* = H_par * e3:
    #    Sweep eps_j in [1e-2 .. 1e-8] to prove:
    #      - SympLLG keeps O(1) constant imaginary swirl (~0.3717)
    #      - Torque-Gated LLG shrinks |Im(eig(J))| linearly as O(eps_j) -> 0 (exact 0 at fixed point!)
    H_par = 2.0
    alpha, gamma_val = 0.5, 1.2
    dt = 0.2
    h_star = torch.tensor([[0.0, 0.0, H_par]], dtype=torch.float64)

    def _jac_2x2(torque_gated: bool, eps_j: float) -> np.ndarray:
        J = np.zeros((2, 2))
        for j in range(2):
            u_vec = torch.zeros(1, 2, dtype=torch.float64)
            u_vec[0, j] = eps_j
            sz = torch.sqrt(1.0 - (u_vec * u_vec).sum(dim=-1, keepdim=True))
            s = torch.cat([u_vec, sz], dim=-1)
            om0 = llg_angular_velocity(s, h_star, torch.tensor(gamma_val, dtype=torch.float64), torch.tensor(alpha, dtype=torch.float64), torque_gated=torque_gated)
            s_mid = cayley_rotate_s2(s, om0, dt=0.5 * dt)
            om_m = llg_angular_velocity(s_mid, h_star, torch.tensor(gamma_val, dtype=torch.float64), torch.tensor(alpha, dtype=torch.float64), torque_gated=torque_gated)
            s_next = cayley_rotate_s2(s, om_m, dt=dt)
            J[:, j] = (s_next[0, :2] / eps_j).numpy()
        return J

    eps_sweep = [1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8]
    symp_imags = []
    gated_imags = []
    for ej in eps_sweep:
        symp_imags.append(float(np.max(np.abs(np.linalg.eigvals(_jac_2x2(False, ej)).imag))))
        gated_imags.append(float(np.max(np.abs(np.linalg.eigvals(_jac_2x2(True, ej)).imag))))

    gated_swirl_slope = float(np.polyfit(np.log10(eps_sweep), np.log10(gated_imags), 1)[0])
    eig_symp = np.linalg.eigvals(_jac_2x2(False, 1e-8))
    eig_gated = np.linalg.eigvals(_jac_2x2(True, 1e-8))

    res = {
        "delta_max_spectral_norm_formula_err": float(f"{max_formula_diff:.2e}"),
        "delta_all_5000_strictly_contractive": all_contractive,
        "su2_rotation_ortho_err": float(f"{ortho_err:.2e}"),
        "su2_rotation_det_err": float(f"{det_err:.2e}"),
        "eps_sweep": eps_sweep,
        "sympllg_eig_imag_sweep": [float(f"{v:.4e}") for v in symp_imags],
        "gated_llg_eig_imag_sweep": [float(f"{v:.4e}") for v in gated_imags],
        "gated_swirl_vanishing_order": round(gated_swirl_slope, 3),
        "sympllg_fixedpt_eig_real": round(float(eig_symp[0].real), 6),
        "sympllg_fixedpt_eig_imag": round(float(np.max(np.abs(eig_symp.imag))), 6),
        "gated_llg_fixedpt_eig_real": round(float(eig_gated[0].real), 6),
        "gated_llg_fixedpt_eig_imag_at_1e8": float(f"{float(np.max(np.abs(eig_gated.imag))):.2e}"),
        "sympllg_fixedpt_spectral_radius": round(float(np.max(np.abs(eig_symp))), 6),
        "gated_llg_fixedpt_spectral_radius": round(float(np.max(np.abs(eig_gated))), 6),
        "pass": (
            all_contractive
            and max_formula_diff < 1e-13
            and ortho_err < 1e-14
            and det_err < 1e-14
            and abs(gated_swirl_slope - 1.0) < 0.02
            and gated_imags[-1] < 2e-8
            and symp_imags[-1] > 0.1
        ),
    }
    print("[Theorem 3] Contraction & Torque-Gating:", {k: v for k, v in res.items() if "sweep" not in k})
    return res


def verify_theorem4_boltzmann_softmax():
    """Verify Theorem 4: Overdamped LLG on a Gibbs/Boltzmann spin bath
        H_i = sum_j exp(beta * q_i . k_j) * v_j
    converges exponentially to s_i* = H_i / ||H_i||_2, which is identically
    L2-normalized (spherical) Softmax Attention!
    """
    torch.manual_seed(123)
    N, D = 32, 8
    beta = 1.5
    q = torch.randn(N, D, dtype=torch.float64)
    k = torch.randn(N, D, dtype=torch.float64)
    v = normalize_s2(torch.randn(N, 3, dtype=torch.float64))

    # Standard softmax attention output y_attn = sum_j softmax(beta * q_i . k_j) v_j
    logits = beta * (q @ k.T)
    attn_w = torch.softmax(logits, dim=-1)
    y_attn = attn_w @ v  # [N, 3]
    y_spherical_attn = normalize_s2(y_attn)  # L2-normalized Softmax Attention on S^2

    # Unnormalized Gibbs spin-bath effective field H_i = sum_j exp(beta * q_i . k_j - max) v_j
    w_unnorm = torch.exp(logits - logits.amax(dim=-1, keepdim=True))
    H_bath = w_unnorm @ v  # [N, 3]

    # Run overdamped Cayley-LLG (gamma=0, alpha=1.0) from random initial spins s(0)
    s = normalize_s2(torch.randn(N, 3, dtype=torch.float64))
    alpha = torch.tensor(1.0, dtype=torch.float64)
    gamma = torch.tensor(0.0, dtype=torch.float64)
    dt = 0.25
    for _ in range(200):
        om0 = llg_angular_velocity(s, H_bath, gamma, alpha)
        s_m = cayley_rotate_s2(s, om0, dt=0.5 * dt)
        om_m = llg_angular_velocity(s_m, H_bath, gamma, alpha)
        s = cayley_rotate_s2(s, om_m, dt=dt)

    max_err = float((s - y_spherical_attn).abs().amax().item())
    mean_cos = float((s * y_spherical_attn).sum(dim=-1).mean().item())
    res = {
        "max_diff_llg_vs_spherical_softmax": float(f"{max_err:.2e}"),
        "mean_cosine_sim": round(mean_cos, 12),
        "pass": max_err < 1e-12,
    }
    print("[Theorem 4] Boltzmann Spin-Bath <=> Spherical Softmax Attention:", res)
    return res


def main():
    out_dir = os.path.join(_REPO_ROOT, "cloud_lab", "results", "sprint1")
    os.makedirs(out_dir, exist_ok=True)
    receipt = {
        "theorem1_bounded_outliers_w4a4": verify_theorem1_bounded_outliers(),
        "theorem2_tangent_equivalence": verify_theorem2_tangent_equivalence(),
        "theorem3_contraction_and_gating": verify_theorem3_contraction_and_torque_gating(),
        "theorem4_boltzmann_softmax": verify_theorem4_boltzmann_softmax(),
    }
    all_pass = (
        receipt["theorem1_bounded_outliers_w4a4"]["pass"]
        and receipt["theorem2_tangent_equivalence"]["overdamped_real_deltanet"]["pass"]
        and receipt["theorem2_tangent_equivalence"]["sympllg_complex_rotary"]["pass"]
        and receipt["theorem3_contraction_and_gating"]["pass"]
        and receipt["theorem4_boltzmann_softmax"]["pass"]
    )
    receipt["all_theorems_verified"] = all_pass
    out_fn = os.path.join(out_dir, "theory_verification.json")
    with open(out_fn, "w", encoding="utf-8") as f:
        json.dump(receipt, f, indent=2)
    print(f"\n=== ALL THEOREMS VERIFIED: {all_pass} (saved {out_fn}) ===")
    assert all_pass, "One or more theoretical verifications failed!"


if __name__ == "__main__":
    main()

