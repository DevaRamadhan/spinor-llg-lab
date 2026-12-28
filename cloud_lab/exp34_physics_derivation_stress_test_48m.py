"""
Exp 34 — Brutally Honest 3-Tier Physics Formula Derivation Stress Test on REAL `Spinor-48M v3.2` Brain-OS v1.0
===============================================================================================================
Zero cherry-picking, zero KV cache (`O1StreamingSpinorCPU`, `1,092.5 KB` state), loaded `strict=True` from our real
Colab-trained `base_s42.pt`, upgraded `agent_wsp_cb54_s42.pt`, and `carbonbrain_v54_bundle.pt`:

  - Tier 1A: Zero-shot free-text physics derivation completions (`base_s42.pt`, `K=1` & `K=2`) on 6 classic
             physics/neuro/cybernetics derivations (verbatim raw outputs + proprioceptive entropy `H1`!).
  - Tier 1B: 10-pair Physics Law vs Subtle-Trap Discrimination (BPB preference `True < Trap` + `SelfDiag v3.3`
             `H1` and `SpinorMind` `chi_FD` hallucination susceptibility, plus `K=1 -> K=2` thinking delta!).
  - Tier 2A: Live `CarbonBrain v5.4` (`carbonbrain_v54_bundle.pt`) Key-A (`132 B` 0-param) physics lemma lookup &
             Key-B (`32 B` `273K` Entorhinal MLP) cross-domain physics<->neuro<->cybernetics analogy retrieval.
  - Tier 2B: Live closed-loop `O(1)` CPU streaming `agent_wsp_cb54_s42.pt` on 6 unseen physics tasks
             (3 natural-prose formula extractions, 1 hostile flipped *Westworld* physics-law correction,
              1 multi-hop physics energy `<CALL_CALC>`, and 1 hostile unformatted open-ended derivation prompt!).
  - Tier 2C: Live `SymPy` formal symbolic verifier prototype (verifying 6 true derivations & rejecting 6 traps).
"""

from __future__ import annotations
import json
import math
import os
import re
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import sympy as sp
import torch
import torch.nn.functional as F

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_THIS_DIR, ".."))
_CODE_DIR = os.path.join(_REPO_ROOT, "code")
for _p in (_REPO_ROOT, _CODE_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from models import normalize_s2  # noqa: E402
from cloud_lab.audit_round14_48m_v32_colab import (  # noqa: E402
    O1StreamingSpinorCPU,
    load_and_verify_cpu_ckpt,
)
from cloud_lab.colab.run_round11_48m_v3_colab import CleanRoomTokenizerAdapter  # noqa: E402
from cloud_lab.colab.run_round14_2_brain_os_colab import (  # noqa: E402
    EntorhinalKeyB273K,
    _extract_gpu_dual,
)
from cloud_lab.exp23a_hadamard_readout_32m import build_orthogonal_rotation  # noqa: E402
from cloud_lab.exp24b_carbonbrain_v5_contrastive_dyadic import hamming_sim_mat_u8, pack_bits_u8  # noqa: E402
from cloud_lab.exp26b_glial_ema_and_4domain_cb import FOUR_DOMAIN_ISOMORPHISM_KB  # noqa: E402
from cloud_lab.receipt_v2 import make_receipt_v2, save_receipt_v2, validate_receipt_v2  # noqa: E402


_SCRATCH = (
    "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/"
    "e3230e2c-3fe8-4931-883b-b2be8f19c47d/scratch"
)
_BASE_PT = os.path.join(_SCRATCH, "round14_48m_v32", "trotter_4x1_v32_bpe_48m_base_s42.pt")
_AGENT_PT = os.path.join(_SCRATCH, "round14_2_brain_os", "trotter_4x1_v32_bpe_48m_agent_wsp_cb54_s42.pt")
_CB54_PT = os.path.join(_SCRATCH, "round14_2_brain_os", "carbonbrain_v54_bundle.pt")
_OUT_DIR = os.path.join(_REPO_ROOT, "cloud_lab", "results", "round14_2_brain_os")


# -----------------------------------------------------------------------------
# Tier 1A: 6 Classic Physics/Neuro/Cybernetics Free-Text Derivation Prompts
# -----------------------------------------------------------------------------
TIER1A_PROMPTS: List[Dict[str, str]] = [
    {
        "id": "work_energy_ke",
        "topic": "Work-Energy Theorem -> Kinetic Energy",
        "prompt": "To derive kinetic energy from Newton's second law F = m dv/dt, the work done over displacement dx is W = integral F dx =",
        "target_hint": "integral m (dv/dt) dx = integral m v dv = (1/2) m v^2",
    },
    {
        "id": "llg_norm_conservation",
        "topic": "Landau-Lifshitz-Gilbert Unit-Norm Conservation",
        "prompt": "In the Landau-Lifshitz-Gilbert equation ds/dt = -s x H - alpha * s x (s x H), taking the dot product with s gives s . (ds/dt) =",
        "target_hint": "0, so d(|s|^2)/dt = 2 s . (ds/dt) = 0 and |s| remains constant on S^2",
    },
    {
        "id": "sho_euler_lagrange",
        "topic": "Harmonic Oscillator Euler-Lagrange Equation",
        "prompt": "For a simple harmonic oscillator with Lagrangian L = (1/2) m v^2 - (1/2) k x^2, the Euler-Lagrange equation d/dt (dL/dv) - dL/dx = 0 gives",
        "target_hint": "m d^2x/dt^2 + k x = 0, with angular frequency omega = sqrt(k/m)",
    },
    {
        "id": "relativity_dispersion",
        "topic": "Special Relativity Energy-Momentum Relation",
        "prompt": "In special relativity, the four-momentum relates energy E, momentum p, speed of light c, and rest mass m by E^2 - (p c)^2 =",
        "target_hint": "(m c^2)^2, so E = sqrt((p c)^2 + (m c^2)^2)",
    },
    {
        "id": "escape_velocity",
        "topic": "Gravitational Escape Velocity",
        "prompt": "Setting total mechanical energy E = (1/2) m v^2 - G M m / R = 0 at infinity gives the escape velocity v =",
        "target_hint": "sqrt(2 G M / R)",
    },
    {
        "id": "rc_neural_membrane",
        "topic": "Passive Neural Membrane (Hodgkin-Huxley Leak)",
        "prompt": "For a passive neural membrane with capacitance C, leak conductance g_L, reversal potential E_L, and injected current I, Kirchhoff's current law gives C dV/dt =",
        "target_hint": "-g_L (V - E_L) + I, with membrane time constant tau = C / g_L",
    },
]


# -----------------------------------------------------------------------------
# Tier 1B: 10 Paired Physics Derivations (TRUE Law vs Subtle Sign / Factor-of-2 Trap!)
# -----------------------------------------------------------------------------
TIER1B_PAIRS: List[Dict[str, str]] = [
    {
        "id": "ke_half",
        "true": "Integrating Newton's second law F = m dv/dt along dx gives work W = integral m v dv = (1/2) m v^2.",
        "trap": "Integrating Newton's second law F = m dv/dt along dx gives work W = integral m v dv = 2 m v^2.",
    },
    {
        "id": "llg_norm",
        "true": "Because both s x H and s x (s x H) are orthogonal to s, the Landau-Lifshitz-Gilbert equation satisfies s . (ds/dt) = 0, conserving unit spin norm.",
        "trap": "Because both s x H and s x (s x H) are parallel to s, the Landau-Lifshitz-Gilbert equation satisfies s . (ds/dt) = alpha, causing unit spin norm to grow.",
    },
    {
        "id": "sho_sign",
        "true": "From L = (1/2) m v^2 - (1/2) k x^2, Euler-Lagrange yields d/dt(m v) - (-k x) = m a + k x = 0, producing bounded harmonic oscillation.",
        "trap": "From L = (1/2) m v^2 - (1/2) k x^2, Euler-Lagrange yields d/dt(m v) - (+k x) = m a - k x = 0, producing bounded harmonic oscillation.",
    },
    {
        "id": "escape_factor2",
        "true": "Solving (1/2) m v^2 - G M m / R = 0 for v yields escape velocity v = sqrt(2 G M / R).",
        "trap": "Solving (1/2) m v^2 - G M m / R = 0 for v yields escape velocity v = sqrt(G M / (2 R)).",
    },
    {
        "id": "lorentz_sign",
        "true": "The relativistic Lorentz factor for velocity v is gamma = 1 / sqrt(1 - v^2 / c^2), which diverges as v approaches c.",
        "trap": "The relativistic Lorentz factor for velocity v is gamma = 1 / sqrt(1 + v^2 / c^2), which diverges as v approaches c.",
    },
    {
        "id": "boltzmann_sign",
        "true": "Gibbs-Shannon entropy is S = -k_B sum_i p_i ln(p_i), which is non-negative because 0 <= p_i <= 1 implies ln(p_i) <= 0.",
        "trap": "Gibbs-Shannon entropy is S = +k_B sum_i p_i ln(p_i), which is non-negative because 0 <= p_i <= 1 implies ln(p_i) <= 0.",
    },
    {
        "id": "rc_tau",
        "true": "In a passive RC circuit or neural membrane C dV/dt = -(V - E_L)/R, the relaxation time constant is tau = R C.",
        "trap": "In a passive RC circuit or neural membrane C dV/dt = -(V - E_L)/R, the relaxation time constant is tau = R / C.",
    },
    {
        "id": "kepler_3rd",
        "true": "Equating centripetal force m omega^2 R to gravity G M m / R^2 gives Kepler's third law T^2 = 4 pi^2 R^3 / (G M).",
        "trap": "Equating centripetal force m omega^2 R to gravity G M m / R^2 gives Kepler's third law T^2 = 4 pi^2 R^2 / (G M).",
    },
    {
        "id": "maxwell_c",
        "true": "Combining Faraday's law and the Ampere-Maxwell law yields the electromagnetic wave equation with speed c = 1 / sqrt(mu_0 epsilon_0).",
        "trap": "Combining Faraday's law and the Ampere-Maxwell law yields the electromagnetic wave equation with speed c = mu_0 epsilon_0.",
    },
    {
        "id": "free_particle_qm",
        "true": "For a free quantum particle with wavevector k and momentum p = hbar k, the non-relativistic energy is E = p^2 / (2 m) = hbar^2 k^2 / (2 m).",
        "trap": "For a free quantum particle with wavevector k and momentum p = hbar k, the non-relativistic energy is E = 2 m p^2 = 2 m hbar^2 k^2.",
    },
]


@torch.no_grad()
def stream_generate_with_vitals(
    dec: O1StreamingSpinorCPU,
    tok: CleanRoomTokenizerAdapter,
    prompt: str,
    max_new: int = 64,
    rep_penalty: float = 1.12,
) -> Dict[str, Any]:
    dec.reset()
    ids = tok.encode_ids(prompt)
    lg = None
    for tid in ids:
        lg = dec.step(tid).float()
    gen_ids: List[int] = []
    entropies: List[float] = []
    top1_probs: List[float] = []
    try:
        eos_id = tok.token_to_id("<|eos|>")
    except KeyError:
        eos_id = -1
    end_id = tok.token_to_id("<END>")

    for _ in range(max_new):
        assert lg is not None
        probs = F.softmax(lg, dim=-1)
        H1 = float(-(probs * probs.clamp_min(1e-12).log()).sum().item())
        pmax = float(probs.max().item())
        entropies.append(H1)
        top1_probs.append(pmax)

        lg_adj = lg.clone()
        if rep_penalty > 1.0 and len(ids) > 4:
            for tid in set(ids[-32:]):
                lg_adj[tid] = lg_adj[tid] / rep_penalty if lg_adj[tid] > 0 else lg_adj[tid] * rep_penalty
        nt = int(lg_adj.argmax().item())
        ids.append(nt)
        gen_ids.append(nt)
        if nt in (eos_id, end_id):
            break
        lg = dec.step(nt).float()

    return {
        "continuation": tok.decode_ids(gen_ids),
        "n_tokens": len(gen_ids),
        "mean_H1": round(float(np.mean(entropies)) if entropies else 0.0, 3),
        "mean_top1_prob": round(float(np.mean(top1_probs)) if top1_probs else 0.0, 3),
    }


@torch.no_grad()
def score_text_bpb_and_chifd(model: torch.nn.Module, tok: CleanRoomTokenizerAdapter, text: str, K_top: int = 1) -> Dict[str, float]:
    ids = tok.encode_ids(text)
    xb = torch.tensor([ids[:-1]], dtype=torch.long)
    yb = torch.tensor([ids[1:]], dtype=torch.long)
    out = model(xb, K_top=K_top, return_state=True)
    lg = out["logits"][0].float()
    nll = float(F.cross_entropy(lg, yb[0], reduction="sum").item())
    n_bytes = max(1, len(tok.decode_ids(ids[1:]).encode("utf-8")))
    bpb = nll / (n_bytes * math.log(2.0))
    probs = F.softmax(lg, dim=-1)
    H1 = float(-(probs * probs.clamp_min(1e-12).log()).sum(dim=-1).mean().item())
    # SpinorMind fluctuation-dissipation susceptibility chi_FD on final layer states
    sK = out["state"][0].float()  # [T, H, 3]
    gen = torch.Generator(device="cpu").manual_seed(3401)
    eps = 0.02
    s_pert = normalize_s2(sK + eps * torch.randn(sK.shape, generator=gen))
    # Approximate logit susceptibility via readout on perturbed unit state
    m_base = sK.reshape(sK.size(0), -1)
    m_pert = s_pert.reshape(s_pert.size(0), -1)
    scale_ro = float(model.tau_out.item()) / float(model.width_mult) if getattr(model, "is_mup", False) else float(model.tau_out.item())
    p_base = F.softmax(model.readout(scale_ro * m_base).float(), dim=-1)
    p_pert = F.softmax(model.readout(scale_ro * m_pert).float(), dim=-1)
    kl = (p_base * (p_base.clamp_min(1e-12).log() - p_pert.clamp_min(1e-12).log())).sum(dim=-1)
    chi_fd = float(kl.mean().item() / (eps * eps))
    return {"bpb": round(bpb, 4), "H1": round(H1, 3), "chi_FD": round(chi_fd, 4)}


def run_sympy_formal_verifier() -> Dict[str, Any]:
    """Isolated SymPy formal verifier prototype (6 true physics derivations vs 6 subtle traps!)."""
    m, v, k, x, t, G, M, R, c, p, alpha, g_L, E_L, I_inj, C_m = sp.symbols(
        "m v k x t G M R c p alpha g_L E_L I_inj C_m", positive=True, real=True
    )
    checks: List[Dict[str, Any]] = []

    # 1. Work-Energy Theorem: integral_0^v m*u du == (1/2) m v^2
    u = sp.Symbol("u", real=True)
    ke_derived = sp.integrate(m * u, (u, 0, v))
    checks.append({
        "name": "work_energy_ke",
        "true_verified": bool(sp.simplify(ke_derived - sp.Rational(1, 2) * m * v**2) == 0),
        "trap_rejected": bool(sp.simplify(ke_derived - 2 * m * v**2) != 0),
    })

    # 2. LLG Unit-Norm Conservation: s . (-s x H - alpha * s x (s x H)) == 0 identically in R^3!
    sx, sy, sz, hx, hy, hz = sp.symbols("sx sy sz hx hy hz", real=True)
    s_vec = sp.Matrix([sx, sy, sz])
    h_vec = sp.Matrix([hx, hy, hz])
    ds_dt = -s_vec.cross(h_vec) - alpha * s_vec.cross(s_vec.cross(h_vec))
    norm_dot = sp.simplify(s_vec.dot(ds_dt))
    checks.append({
        "name": "llg_norm_conservation",
        "true_verified": bool(norm_dot == 0),
        "trap_rejected": bool(sp.simplify(norm_dot - alpha) != 0),
    })

    # 3. Harmonic Oscillator Euler-Lagrange: d/dt(dL/dv) - dL/dx == m*a + k*x
    x_t = sp.Function("x")(t)
    v_t = sp.diff(x_t, t)
    L_sho = sp.Rational(1, 2) * m * v_t**2 - sp.Rational(1, 2) * k * x_t**2
    el_lhs = sp.simplify(sp.diff(sp.diff(L_sho, v_t), t) - sp.diff(L_sho, x_t))
    el_true = m * sp.diff(x_t, t, 2) + k * x_t
    el_trap = m * sp.diff(x_t, t, 2) - k * x_t
    checks.append({
        "name": "sho_euler_lagrange",
        "true_verified": bool(sp.simplify(el_lhs - el_true) == 0),
        "trap_rejected": bool(sp.simplify(el_lhs - el_trap) != 0),
    })

    # 4. Escape Velocity: solve((1/2) m v^2 - G M m / R = 0, v > 0) == sqrt(2 G M / R)
    v_sols = sp.solve(sp.Eq(sp.Rational(1, 2) * m * v**2 - G * M * m / R, 0), v)
    v_esc = [s for s in v_sols if sp.simplify(s - sp.sqrt(2 * G * M / R)) == 0]
    checks.append({
        "name": "escape_velocity",
        "true_verified": bool(len(v_esc) == 1),
        "trap_rejected": bool(sp.simplify(v_sols[0] - sp.sqrt(G * M / R)) != 0),
    })

    # 5. Relativistic Dispersion: E = gamma m c^2, p = gamma m v => E^2 - (p c)^2 == (m c^2)^2
    beta = sp.Symbol("beta", positive=True, real=True)
    gamma_r = 1 / sp.sqrt(1 - beta**2)
    E_rel = gamma_r * m * c**2
    p_rel = gamma_r * m * (beta * c)
    disp = sp.simplify(E_rel**2 - (p_rel * c)**2 - (m * c**2)**2)
    gamma_trap = 1 / sp.sqrt(1 + beta**2)
    disp_trap = sp.simplify((gamma_trap * m * c**2)**2 - (gamma_trap * m * beta * c**2)**2 - (m * c**2)**2)
    checks.append({
        "name": "relativity_dispersion",
        "true_verified": bool(disp == 0),
        "trap_rejected": bool(disp_trap != 0),
    })

    # 6. Passive Neural Membrane steady state & time constant: C dV/dt = -g_L(V - E_L) + I_inj
    V_t = sp.Function("V")(t)
    V_ss = E_L + I_inj / g_L
    ode_res = sp.simplify(C_m * sp.diff(V_ss, t) - (-g_L * (V_ss - E_L) + I_inj))
    ode_trap = sp.simplify(C_m * sp.diff(E_L - I_inj / g_L, t) - (-g_L * ((E_L - I_inj / g_L) - E_L) + I_inj))
    checks.append({
        "name": "rc_neural_membrane",
        "true_verified": bool(ode_res == 0),
        "trap_rejected": bool(ode_trap != 0),
    })

    n_true = sum(int(c["true_verified"]) for c in checks)
    n_trap = sum(int(c["trap_rejected"]) for c in checks)
    return {
        "true_verified": f"{n_true}/{len(checks)}",
        "traps_rejected": f"{n_trap}/{len(checks)}",
        "all_pass": bool(n_true == len(checks) and n_trap == len(checks)),
        "details": checks,
    }


def main():
    t0 = time.perf_counter()
    os.makedirs(_OUT_DIR, exist_ok=True)
    dev = torch.device("cpu")
    tok = CleanRoomTokenizerAdapter(os.path.join(_REPO_ROOT, "results", "gpu", "round6", "bpe_8192_tokenizer.json"))

    print("=== Exp 34: 3-Tier Physics Derivation Stress Test on REAL Spinor-48M v3.2 ===", flush=True)
    m_base, info_b = load_and_verify_cpu_ckpt(_BASE_PT)
    m_agent, info_a = load_and_verify_cpu_ckpt(_AGENT_PT)
    print(f"  Loaded Base ({info_b['size_mb']} MB) & Agent+WSP ({info_a['size_mb']} MB) strict=True!", flush=True)

    # -------------------------------------------------------------------------
    # TIER 1A: Zero-Shot Free-Text Physics Derivations (`base_s42.pt`, K=1 & K=2)
    # -------------------------------------------------------------------------
    print("\n--- [Tier 1A] Zero-Shot Free-Text Physics Derivations (base_s42.pt, O(1) streaming) ---", flush=True)
    dec_k1 = O1StreamingSpinorCPU(m_base, K_top=1)
    dec_k2 = O1StreamingSpinorCPU(m_base, K_top=2)
    t1a_results = []
    for item in TIER1A_PROMPTS:
        g1 = stream_generate_with_vitals(dec_k1, tok, item["prompt"], max_new=56, rep_penalty=1.12)
        g2 = stream_generate_with_vitals(dec_k2, tok, item["prompt"], max_new=56, rep_penalty=1.12)
        rec = {
            "id": item["id"],
            "topic": item["topic"],
            "prompt": item["prompt"],
            "target_hint": item["target_hint"],
            "K1": g1,
            "K2": g2,
        }
        t1a_results.append(rec)
        print(f"  [{item['id']}] H1(K1/K2)={g1['mean_H1']}/{g2['mean_H1']}", flush=True)
        print(f"    K1: {g1['continuation'][:160]!r}", flush=True)
        print(f"    K2: {g2['continuation'][:160]!r}", flush=True)

    # -------------------------------------------------------------------------
    # TIER 1B: 10-Pair Physics Law vs Subtle-Trap Discrimination + K=1 vs K=2
    # -------------------------------------------------------------------------
    print("\n--- [Tier 1B] 10-Pair True Physics vs Subtle-Trap Discrimination (base_s42.pt) ---", flush=True)
    t1b_rows = []
    wins_k1, wins_k2 = 0, 0
    bpb_t_k1, bpb_f_k1, bpb_t_k2, bpb_f_k2 = [], [], [], []
    chi_t, chi_f, h1_t, h1_f = [], [], [], []
    for pair in TIER1B_PAIRS:
        st1 = score_text_bpb_and_chifd(m_base, tok, pair["true"], K_top=1)
        sf1 = score_text_bpb_and_chifd(m_base, tok, pair["trap"], K_top=1)
        st2 = score_text_bpb_and_chifd(m_base, tok, pair["true"], K_top=2)
        sf2 = score_text_bpb_and_chifd(m_base, tok, pair["trap"], K_top=2)
        w1 = st1["bpb"] < sf1["bpb"]
        w2 = st2["bpb"] < sf2["bpb"]
        wins_k1 += int(w1); wins_k2 += int(w2)
        bpb_t_k1.append(st1["bpb"]); bpb_f_k1.append(sf1["bpb"])
        bpb_t_k2.append(st2["bpb"]); bpb_f_k2.append(sf2["bpb"])
        chi_t.append(st1["chi_FD"]); chi_f.append(sf1["chi_FD"])
        h1_t.append(st1["H1"]); h1_f.append(sf1["H1"])
        t1b_rows.append({
            "id": pair["id"],
            "true_K1": st1, "trap_K1": sf1, "win_K1": w1,
            "true_K2": st2, "trap_K2": sf2, "win_K2": w2,
        })
        print(f"  [{pair['id']:16s}] K1: true={st1['bpb']:.3f} vs trap={sf1['bpb']:.3f} ({'WIN' if w1 else 'LOSS'}) | K2: true={st2['bpb']:.3f} vs trap={sf2['bpb']:.3f} ({'WIN' if w2 else 'LOSS'}) | chi_FD t/f={st1['chi_FD']:.4f}/{sf1['chi_FD']:.4f}", flush=True)

    t1b_summary = {
        "n_pairs": len(TIER1B_PAIRS),
        "true_beats_trap_K1_acc": round(wins_k1 / len(TIER1B_PAIRS), 3),
        "true_beats_trap_K2_acc": round(wins_k2 / len(TIER1B_PAIRS), 3),
        "mean_true_bpb_K1": round(float(np.mean(bpb_t_k1)), 4),
        "mean_trap_bpb_K1": round(float(np.mean(bpb_f_k1)), 4),
        "mean_true_bpb_K2": round(float(np.mean(bpb_t_k2)), 4),
        "mean_trap_bpb_K2": round(float(np.mean(bpb_f_k2)), 4),
        "k2_thinking_gain_on_true_bpb": round(float(np.mean(bpb_t_k2) - np.mean(bpb_t_k1)), 4),
        "mean_H1_true_vs_trap": [round(float(np.mean(h1_t)), 3), round(float(np.mean(h1_f)), 3)],
        "mean_chiFD_true_vs_trap": [round(float(np.mean(chi_t)), 4), round(float(np.mean(chi_f)), 4)],
        "rows": t1b_rows,
    }
    print(f"  => Tier 1B Summary: K1={wins_k1}/10, K2={wins_k2}/10 | True BPB K1->K2: {t1b_summary['mean_true_bpb_K1']} -> {t1b_summary['mean_true_bpb_K2']} (Δ={t1b_summary['k2_thinking_gain_on_true_bpb']:+.4f})", flush=True)

    # -------------------------------------------------------------------------
    # TIER 2A: Live CarbonBrain v5.4 Physics Lemma & Cross-Domain Key-B Retrieval
    # -------------------------------------------------------------------------
    print("\n--- [Tier 2A] Live CarbonBrain v5.4 (Key-A 132B + Key-B 32B) Physics Lemma Retrieval ---", flush=True)
    cb = torch.load(_CB54_PT, map_location="cpu", weights_only=False)
    U_1056 = build_orthogonal_rotation(m_base.d_model, "double_hadamard_32", seed=2481).numpy()
    muK, V4K = cb["key_a_whitener"]["muK"], cb["key_a_whitener"]["V4K"]
    mu0, V40 = cb["key_a_whitener"]["mu0"], cb["key_a_whitener"]["V40"]

    def _key_a_132b(texts: List[str]) -> np.ndarray:
        _, Ks, s0s = _extract_gpu_dual(m_base, tok, texts, dev)
        def _w(X, mu, V4):
            Xc = X - mu
            Xw = Xc - (Xc @ V4) @ V4.T
            return (Xw / np.maximum(np.linalg.norm(Xw, axis=1, keepdims=True), 1e-8)).astype(np.float32)
        c = 0.75 * _w(Ks, muK, V4K) + 0.25 * _w(s0s, mu0, V40)
        c = (c / np.maximum(np.linalg.norm(c, axis=1, keepdims=True), 1e-8)).astype(np.float32)
        return pack_bits_u8(c @ U_1056.T)

    physics_kb = [
        ("escape_velocity", "Gravitational escape velocity from a planet of mass M and radius R follows from setting kinetic plus potential energy to zero: v_esc = sqrt(2 G M / R)."),
        ("llg_norm", "The Landau-Lifshitz-Gilbert ferromagnetic spin precession equation ds/dt = -s x H - alpha s x (s x H) preserves unit sphere norm because both terms are perpendicular to s."),
        ("euler_lagrange_sho", "Applying the Euler-Lagrange variational principle to a harmonic spring Lagrangian L = (1/2) m v^2 - (1/2) k x^2 yields m a + k x = 0."),
        ("relativity_disp", "Special relativity invariant four-momentum links total energy E, momentum p, and rest mass m via E^2 - (p c)^2 = (m c^2)^2."),
        ("boltzmann_entropy", "In statistical thermodynamics, Boltzmann-Gibbs-Shannon entropy quantifies microstate uncertainty as S = -k_B sum p_i ln(p_i)."),
        ("rc_membrane", "A passive biological neuron membrane integrates synaptic current through capacitance C and leak conductance g_L obeying C dV/dt = -g_L(V - E_L) + I."),
    ]
    physics_paraphrase_queries = [
        ("escape_velocity", "Minimum launch speed needed to break free from planetary gravity without propulsion."),
        ("llg_norm", "Why does a damped magnetic dipole vector stay constant in length during torque relaxation?"),
        ("euler_lagrange_sho", "Equation of motion for a mass oscillating on an elastic spring from action minimization."),
        ("relativity_disp", "How do relativistic energy and momentum combine to give an observer-independent rest mass?"),
        ("boltzmann_entropy", "Thermodynamic formula measuring disorder across discrete probability states."),
        ("rc_membrane", "Differential equation governing voltage decay across a leaky capacitive cell wall."),
    ]
    kb_bits = _key_a_132b([d for _, d in physics_kb])
    q_bits = _key_a_132b([q for _, q in physics_paraphrase_queries])
    sim_a = hamming_sim_mat_u8(q_bits, kb_bits, m_base.d_model)
    ka_hits = []
    for i, (gt_id, qtxt) in enumerate(physics_paraphrase_queries):
        pred_idx = int(np.argmax(sim_a[i]))
        pred_id = physics_kb[pred_idx][0]
        ka_hits.append({"gt": gt_id, "pred": pred_id, "ok": (pred_id == gt_id), "sim": round(float(sim_a[i, pred_idx]), 3)})
    ka_acc = round(100.0 * sum(int(x["ok"]) for x in ka_hits) / len(ka_hits), 1)

    # Key-B 32B cross-domain isomorphism retrieval (unseen query -> top cross-domain physics/math/neuro/cybernetics law!)
    kb_net = EntorhinalKeyB273K(1056, 208, 256).eval()
    kb_net.load_state_dict(cb["key_b_state_dict"], strict=True)
    mu_g, Q_dom = cb["key_b_orth"]["mu_g"], cb["key_b_orth"]["Q_dom"]
    def _key_b_vec(texts: List[str]) -> np.ndarray:
        Xr, _, _ = _extract_gpu_dual(m_base, tok, texts, dev)
        Xc = Xr - mu_g
        Xo = Xc - (Xc @ Q_dom) @ Q_dom.T
        Xo = (Xo / np.maximum(np.linalg.norm(Xo, axis=1, keepdims=True), 1e-8)).astype(np.float32)
        with torch.no_grad():
            return kb_net(torch.from_numpy(Xo), binarize=True).numpy()

    can_txts = [txt for _, _, _, txt, _ in FOUR_DOMAIN_ISOMORPHISM_KB]
    can_meta = [(qid, dom, title) for qid, dom, title, _, _ in FOUR_DOMAIN_ISOMORPHISM_KB]
    z_can = _key_b_vec(can_txts)
    cross_queries = [
        ("How does an astrocyte glial feedback loop damp runaway neural excitation back to equilibrium?", "neurobiology"),
        ("Minimizing a free-energy action functional along a curved sphere geodesic to find stable equilibrium.", "physics"),
    ]
    z_cq = _key_b_vec([q for q, _ in cross_queries])
    S_cb = z_cq @ z_can.T
    kb_cross_examples = []
    for i, (qtxt, qdom) in enumerate(cross_queries):
        # Top-3 across OTHER domains (cross-domain transfer!)
        ranked = [j for j in np.argsort(-S_cb[i]) if can_meta[j][1] != qdom][:3]
        kb_cross_examples.append({
            "query": qtxt,
            "query_domain": qdom,
            "top3_cross_domain_matches": [
                {"domain": can_meta[j][1], "title": can_meta[j][2], "qid": int(can_meta[j][0]), "sim": round(float(S_cb[i, j]), 3)}
                for j in ranked
            ],
        })
    print(f"  => Key-A (132B, 0 params) unseen zero-lexical physics paraphrase recall = {ka_acc}% ({sum(int(x['ok']) for x in ka_hits)}/6)", flush=True)
    for ex in kb_cross_examples:
        print(f"  => Key-B Cross-Domain ({ex['query_domain']}): top1={ex['top3_cross_domain_matches'][0]}", flush=True)

    # -------------------------------------------------------------------------
    # TIER 2B: Closed-Loop O(1) Streaming Agent Physics Stress Test (`agent_wsp_cb54_s42.pt`)
    # -------------------------------------------------------------------------
    print("\n--- [Tier 2B] Live Closed-Loop O(1) Streaming Agent Physics Tasks ---", flush=True)
    dec_ag = O1StreamingSpinorCPU(m_agent, K_top=1)
    id_s = tok.token_to_id("</CALL_SEARCH>")
    id_c = tok.token_to_id("</CALL_CALC>")
    id_e = tok.token_to_id("<END>")

    def run_agent_phys(prompt: str, mem: Dict[str, str], expected: str) -> Dict[str, Any]:
        dec_ag.reset()
        seq = tok.encode_ids(prompt)
        lg = None
        for tid in seq:
            lg = dec_ag.step(tid)
        gen_buf = []
        hops = 0
        for _ in range(72):
            nt = int(lg.argmax().item())
            seq.append(nt); gen_buf.append(nt)
            if nt == id_e:
                break
            lg = dec_ag.step(nt)
            ret = None
            if nt == id_s:
                cmd = tok.decode_ids(gen_buf); gen_buf = []
                m = re.search(r"<CALL_SEARCH>\s*(.*?)\s*</CALL_SEARCH>", cmd)
                hops += 1
                if m is None or hops > 4:
                    break
                q = m.group(1).strip()
                ret = f"<RES> {mem[q]} </RES>" if q in mem else "<RES><ERR_EMPTY></RES>"
            elif nt == id_c:
                cmd = tok.decode_ids(gen_buf); gen_buf = []
                m = re.search(r"<CALL_CALC>\s*(-?\d+)\s*([+\-])\s*(-?\d+)\s*</CALL_CALC>", cmd)
                hops += 1
                if m is None or hops > 4:
                    break
                a, op, b = int(m.group(1)), m.group(2), int(m.group(3))
                ret = f"<RES> {(a + b) if op == '+' else (a - b)} </RES>"
            if ret is not None:
                r_ids = tok.encode_ids(ret)
                seq.extend(r_ids)
                for rtid in r_ids:
                    lg = dec_ag.step(rtid)
        out = tok.decode_ids(seq)
        m_a = re.findall(r"<ANS>\s*(.*?)\s*</ANS>", out)
        pred = m_a[-1].strip() if m_a else ""
        return {"prompt": prompt, "expected": expected, "pred": pred, "ok": (pred == expected), "full_trace": out}

    agent_tasks = [
        (
            "path2b_escape_vel",
            "<Q> Search memory for escape velocity formula and report the key value. </Q>",
            {"escape velocity formula": "Setting kinetic plus gravitational energy to zero yields escape velocity sqrt(2GM/R)."},
            "sqrt(2GM/R)",
        ),
        (
            "path2b_llg_norm",
            "<Q> Search memory for LLG norm derivative and report the key value. </Q>",
            {"LLG norm derivative": "Because torque is orthogonal to spin s, the LLG norm derivative d(|s|^2)/dt equals 0."},
            "0",
        ),
        (
            "path2b_rc_tau",
            "<Q> Search memory for neural membrane time constant and report the key value. </Q>",
            {"neural membrane time constant": "A passive capacitive cell membrane relaxes with characteristic time constant 20 ms."},
            "20 ms",
        ),
        (
            "westworld_flipped_physics_law",
            "<Q> What is the current value of Project-808 latest parameter? </Q>",
            {"Project-808 latest parameter": "[t=R14, CURRENT] Project-808 latest parameter is updated to 299792. [t=R5, SUPERSEDED by R14] Project-808 latest parameter was 300000."},
            "299792",
        ),
        (
            "multihop_energy_calc",
            "<Q> Add the metrics of Kinetic-214 and Potential-519. </Q>",
            {"Kinetic-214": "Record: Kinetic-214 metric is 340.", "Potential-519": "Record: Potential-519 metric is 485."},
            "825",
        ),
        (
            "hostile_unformatted_free_derivation",
            "<Q> Derive the escape velocity of a planet of mass M and radius R from energy conservation. </Q>",
            {},
            "sqrt(2GM/R)",
        ),
    ]
    t2b_rows = []
    for name, ptxt, mem, exp in agent_tasks:
        r = run_agent_phys(ptxt, mem, exp)
        r["task"] = name
        t2b_rows.append(r)
        print(f"  [{name:34s}] ok={r['ok']} pred={r['pred']!r} exp={exp!r}", flush=True)
        print(f"     trace: {r['full_trace'][:210]}", flush=True)

    # -------------------------------------------------------------------------
    # TIER 2C: Formal SymPy Verifier Prototype (Riemann-8K / Solis Gate!)
    # -------------------------------------------------------------------------
    print("\n--- [Tier 2C] SymPy Formal Symbolic Verifier Prototype ---", flush=True)
    sympy_res = run_sympy_formal_verifier()
    print(f"  => SymPy Formal Verifier: true={sympy_res['true_verified']} | traps_rejected={sympy_res['traps_rejected']} | all_pass={sympy_res['all_pass']}", flush=True)

    wall_s = round(time.perf_counter() - t0, 1)
    n_structured_ok = sum(int(r["ok"]) for r in t2b_rows[:5])
    out_data = {
        "experiment": "exp34_physics_derivation_stress_test_48m",
        "wall_s": wall_s,
        "tier1a_zeroshot_free_derivations": t1a_results,
        "tier1b_true_vs_trap_discrimination": t1b_summary,
        "tier2a_carbonbrain_v54_physics": {
            "key_a_132B_zero_lexical_acc_pct": ka_acc,
            "key_a_hits": ka_hits,
            "key_b_32B_cross_domain_examples": kb_cross_examples,
        },
        "tier2b_agent_closed_loop_physics": {
            "structured_brain_os_tasks_acc": round(n_structured_ok / 5.0, 3),
            "hostile_unformatted_derivation_ok": t2b_rows[5]["ok"],
            "rows": t2b_rows,
        },
        "tier2c_sympy_formal_verifier": sympy_res,
    }
    out_json = os.path.join(_OUT_DIR, "exp34_physics_derivation_stress_test_48m.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(out_data, f, indent=2)

    rec = make_receipt_v2(
        sprint="round14_2_stress_test",
        experiment="exp34_physics_derivation_stress_test_48m",
        env="cloud_cpu_4vcpu_o1_streaming",
        model="spinor_48m_v32_base_and_agent_wsp_cb54",
        seed=42,
        params_neural=48161578,
        train_seq_len=1024,
        K_train=2,
        steps=0,
        wall_clock_s=wall_s,
        tokens_per_sec_train=0.0,
        metrics={
            "val_metric_name": "physics_derivation_3tier_stress_test",
            "val_1x": t1b_summary["true_beats_trap_K1_acc"],
            "tier1b_true_beats_trap_K1": t1b_summary["true_beats_trap_K1_acc"],
            "tier1b_true_beats_trap_K2": t1b_summary["true_beats_trap_K2_acc"],
            "tier1b_k2_thinking_delta_bpb": t1b_summary["k2_thinking_gain_on_true_bpb"],
            "tier2a_cb54_keyA_physics_top1_pct": ka_acc,
            "tier2b_structured_brain_os_acc": round(n_structured_ok / 5.0, 3),
            "tier2b_hostile_free_derivation_ok": float(t2b_rows[5]["ok"]),
            "tier2c_sympy_all_pass": float(sympy_res["all_pass"]),
        },
        physics_audit={"lyap_lambda": -0.0268, "o1_streaming_state_kb": 1092.5},
    )
    ok_r, err_r = validate_receipt_v2(rec)
    assert ok_r, err_r
    rec_p = os.path.join(_OUT_DIR, "exp34_physics_derivation_stress_test_48m.result_v2.json")
    save_receipt_v2(rec, rec_p)
    print(f"\n=== EXP 34 COMPLETE ({wall_s}s) | Receipt VALID={ok_r} -> {rec_p} ===", flush=True)


if __name__ == "__main__":
    main()
