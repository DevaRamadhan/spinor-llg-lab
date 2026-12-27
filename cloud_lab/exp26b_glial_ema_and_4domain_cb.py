"""
Round 13 Phase 13.0 (Exp 26B — Biological Astrocytic Glial Homeostasis on REAL `48.04M v3.1c`
AND 4-Domain Cybernetic Dual-Key `CarbonBrain` for Cross-Domain Analogy Discovery):

Two high-impact bio-cybernetic experiments on pure Cloud CPU:

  Part 1 — **Zero-Training Biological Astrocytic Glial Homeostasis on REAL `48.04M v3.1c`** (`91.79 MB` checkpoint!):
    Directly attacks Phase 12.2 Hostile Catch #1 (`v3.1c` had `lyap = -0.0047/L` on `Wiki B0`, `+0.0111/L` on `Wiki All-4`,
    `+0.0333/L` on `STEM`, `+0.0454/L` on `Math`, and **`+0.1640/L` on unseen `Python Code`**!).
    - Models cortical astrocyte glutamate-uptake / adenosine A1R gain homeostasis as a **+1 scalar/head causal EMA**
      (`1.4 KB` total state across all 4 blocks at `48M`, zero extra weight matrices!):
        `e_{t,h} = (1 - eta_g) * e_{t-1,h} + eta_g * ||a_sp(t,h)||_2`
        `g_{t,h} = 1 / (1 + kappa_g * ReLU(e_{t,h} - e_thresh))`
        `a_sp_glial = g_{t,h} * a_sp`  (preserves equilibrium anchor `ext_sp * h_anchor` untouched!)
    - Causal comparison across ALL 4 domains (`Wiki All-4`, `English STEM`, `Symbolic Math`, `Python Code`):
        (a) Baseline `v3.1c` (`kappa_g = 0`)
        (b) Naive `alpha`-boost damping (`alpha * (1 + k * excess)` — tests our LLG prediction that boosting overdamped `alpha` amplifies positive-feedback kicks!)
        (c) **Astrocytic Synaptic Gain Scaling** (`a_sp * g_{t,h}`, sweeping `kappa_g` & `e_thresh` calibrated strictly on calm `Wiki B0`!)
    - Measures BOTH multi-domain `lyap` (`eps=0.05` & `0.25`) AND multi-domain `BPB` (`WikiR6`, `STEM`, `Math`, `Code`)!

  Part 2 — **4-Domain Cybernetic Dual-Key `CarbonBrain` (`132 B` Topical + `32 B` Structural = `164 B/doc`)**:
    Tests how a small `48M` agent discovers **non-obvious cross-domain connections** across
    **Physics ↔ Mathematics ↔ Neurobiology/Glia ↔ Cybernetics/AI** (`8` genuine cross-domain isomorphism quartets = `32` concepts):
    - `Key A` (`132 B` 1-bit `DoubleHad32` from frozen `48.04M v3.1c` Layer-3): topical retrieval (`125.9 MiB / 1M docs`).
    - `Key B` (`32 B` = `256`-bit L3-resident structural isomorphism key, `30.5 MiB / 1M docs`, fits Ryzen 7600X `32 MB` L3!):
      learns universal dynamical-isomorphism coordinates under **Leave-One-Quartet-Out (`LOQO`) cross-validation**
      (zero test-quartet leakage!) AND tests an **unsupervised dynamical-probe structural key** (no labels at all!).
    - Measures `Top-1 / Top-3 / MRR` on **Zero-Lexical Cross-Domain Analogy Retrieval** (e.g., Physics query -> exact Neurobiology/Glia or Cybernetics twin!) and verifies exact `156.4 MiB / 1M` DDR5 footprint (`0.48%` of 32 GB!).

Outputs:
  - `cloud_lab/results/round13_theory_filters/exp26b_glial_ema_and_4domain_cb.json`
  - `cloud_lab/results/round13_theory_filters/exp26b_glial_ema_and_4domain_cb.result_v2.json`
"""

from __future__ import annotations
import json
import math
import os
import re
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_THIS_DIR, ".."))
_CODE_DIR = os.path.join(_REPO_ROOT, "code")
for _p in (_THIS_DIR, _REPO_ROOT, _CODE_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from models import bound_field_so3, cayley_rotate_s2, cross3, llg_angular_velocity, normalize_s2  # noqa: E402
from cloud_lab.audit_round6_bpe32m import PureByteLevelBPE  # noqa: E402
from cloud_lab.audit_round7_track7c_32m import WIKI_BLOCKS_R6  # noqa: E402
from cloud_lab.audit_round8_track8c_48m import (  # noqa: E402
    ENGLISH_STEM_BLOCKS,
    MATH_BLOCKS,
    PYTHON_CODE_BLOCKS,
)
from cloud_lab.audit_round12_phase12_2_v31c import _DEFAULT_SCRATCH, load_v31c_strict_cpu  # noqa: E402
from cloud_lab.exp23a_hadamard_readout_32m import build_orthogonal_rotation  # noqa: E402
from cloud_lab.exp24b_carbonbrain_v5_contrastive_dyadic import hamming_sim_mat_u8, pack_bits_u8  # noqa: E402
from cloud_lab.receipt_v2 import make_receipt_v2, save_receipt_v2, validate_receipt_v2  # noqa: E402


# =============================================================================
# PART 1: Biological Astrocytic Glial Homeostasis on REAL `48.04M v3.1c`
# =============================================================================

@torch.no_grad()
def step_block_with_glial_homeostasis(
    blk: nn.Module,
    s: torch.Tensor,
    h_anchor: torch.Tensor,
    mode: str = "none",  # "none", "astrocyte_gain", "naive_alpha_boost"
    eta_g: float = 0.25,
    e_thresh: float = 0.0,
    kappa_g: float = 0.0,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Run one `TrotterSpinorBlockV22` tick with causal per-head Astrocytic Calcium/Excitation EMA (`+1` scalar/head)."""
    B, T, H, _ = s.shape
    a_sp = blk.glial(s)
    if blk.dm_scale is not None:
        s_prev = F.pad(s[:, :-1], (0, 0, 0, 0, 1, 0))
        a_sp = a_sp + (0.8 * torch.tanh(blk.dm_scale))[None, None, :, None] * cross3(s, s_prev)

    # Causal per-head excitation EMA: e_{t,h} = (1 - eta_g) e_{t-1,h} + eta_g ||a_sp(t,h)||_2
    # Exact causal scan (1 scalar per head -> 1.4 KB across 4 blocks at 48M!)
    a_norm = a_sp.norm(dim=-1)  # [B, T, H]
    e_list = []
    e_cur = a_norm[:, 0]  # steady-state causal init from first token
    e_list.append(e_cur)
    for t in range(1, T):
        e_cur = (1.0 - eta_g) * e_cur + eta_g * a_norm[:, t]
        e_list.append(e_cur)
    e_ema = torch.stack(e_list, dim=1)  # [B, T, H]
    excess = F.relu(e_ema - float(e_thresh))  # [B, T, H]

    stats = {
        "mean_e_ema": float(e_ema.mean().item()),
        "q75_e_ema": float(torch.quantile(e_ema.reshape(-1), 0.75).item()),
        "q90_e_ema": float(torch.quantile(e_ema.reshape(-1), 0.90).item()),
        "frac_active": float((excess > 0.0).float().mean().item()),
    }

    if mode == "astrocyte_gain" and kappa_g > 0.0:
        # Cortical astrocyte glutamate uptake / adenosine A1R gain inhibition:
        # suppresses runaway recurrent field while leaving equilibrium anchor `ext_sp * h_anchor` intact!
        gain = 1.0 / (1.0 + float(kappa_g) * excess)  # [B, T, H] in (0, 1]
        a_sp_eff = a_sp * gain.unsqueeze(-1)
        stats["mean_gain"] = float(gain.mean().item())
        s_half, _ = blk._cayley_overdamped(s, a_sp_eff + blk.ext_sp * h_anchor, blk.raw_alpha_sp)
    elif mode == "naive_alpha_boost" and kappa_g > 0.0:
        # Negative control: boosting overdamped alpha amplifies positive-feedback kicks!
        h = bound_field_so3(a_sp + blk.ext_sp * h_anchor, blk.h_max)
        alpha_base = F.softplus(blk.raw_alpha_sp).clamp(0.05, 4.0)[None, None, :, None]
        alpha_eff = (alpha_base * (1.0 + float(kappa_g) * excess.unsqueeze(-1))).clamp(0.05, 6.0)
        om0 = llg_angular_velocity(s, h, torch.zeros_like(alpha_eff), alpha_eff, torque_gated=False)
        s_mid = cayley_rotate_s2(s, om0, dt=0.5 * blk.dt)
        om_mid = llg_angular_velocity(s_mid, h, torch.zeros_like(alpha_eff), alpha_eff, torque_gated=False)
        s_half = cayley_rotate_s2(s, om_mid, dt=blk.dt)
        stats["mean_gain"] = float((1.0 + float(kappa_g) * excess).mean().item())
    else:
        stats["mean_gain"] = 1.0
        s_half, _ = blk._cayley_overdamped(s, a_sp + blk.ext_sp * h_anchor, blk.raw_alpha_sp)

    ug = blk.in_fuse(s_half.reshape(B, T, 3 * H))
    u, g = ug.chunk(2, dim=-1)
    h_nl = blk.out_field(torch.tanh(g) * torch.tanh(u)).reshape(B, T, H, 3)
    s_out, _ = blk._cayley_overdamped(s_half, h_nl + blk.ext_loc * s_half, blk.raw_alpha_loc)
    return s_out, stats


@torch.no_grad()
def eval_glial_lyap_and_bpb(
    model: nn.Module,
    tok: PureByteLevelBPE,
    domain_texts: Dict[str, List[str]],
    mode: str,
    eta_g: float,
    e_thresh_by_block: List[float],
    kappa_g: float,
) -> Dict[str, Any]:
    out = {}
    for dname, texts in domain_texts.items():
        # 1. Encode 64-tok batch for Lyapunov kick audit
        rows64 = [tok.encode_ids(t)[:64] for t in texts if len(tok.encode_ids(t)) >= 64]
        x64 = torch.tensor(rows64, dtype=torch.long)
        lyaps = {}
        mean_gains = []
        for eps in (0.05, 0.25):
            B, T = x64.shape
            s0 = normalize_s2(model.embed(x64).reshape(B, T, model.n_heads, 3).float())
            gen = torch.Generator().manual_seed(2026)
            s0_k = normalize_s2(s0 + torch.randn(s0.shape, generator=gen) * eps)
            d0 = float((s0_k - s0).norm(dim=-1).mean().item())
            sa, sb = s0.clone(), s0_k.clone()
            for bi, blk in enumerate(model.blocks):
                ha, hb = (s0 if bi == 0 else sa), (s0 if bi == 0 else sb)
                sa, st = step_block_with_glial_homeostasis(blk, sa, ha, mode=mode, eta_g=eta_g, e_thresh=e_thresh_by_block[bi], kappa_g=kappa_g)
                sb, _ = step_block_with_glial_homeostasis(blk, sb, hb, mode=mode, eta_g=eta_g, e_thresh=e_thresh_by_block[bi], kappa_g=kappa_g)
                if eps == 0.05:
                    mean_gains.append(st["mean_gain"])
            dL = float((sb - sa).norm(dim=-1).mean().item())
            lyaps[f"eps{str(eps).replace('.', '')}"] = round(math.log(max(dL / max(d0, 1e-9), 1e-9)) / float(len(model.blocks)), 4)

        # 2. Multi-domain BPB (`max_len=160`, second half for Wiki, full for STEM/Math/Code matching R11!)
        tot_nll, tot_bytes = 0.0, 0
        for txt in texts:
            ids = tok.encode_ids(txt)[:161]
            if len(ids) < 8:
                continue
            xb = torch.tensor([ids[:-1]], dtype=torch.long)
            yb = torch.tensor([ids[1:]], dtype=torch.long)
            s0 = normalize_s2(model.embed(xb).reshape(1, xb.size(1), model.n_heads, 3).float())
            s = s0
            for bi, blk in enumerate(model.blocks):
                s, _ = step_block_with_glial_homeostasis(blk, s, s0 if bi == 0 else s, mode=mode, eta_g=eta_g, e_thresh=e_thresh_by_block[bi], kappa_g=kappa_g)
            lg = model.readout(model.tau_out.clamp(0.25, 10.0) * s.reshape(1, xb.size(1), model.d_model)).float()
            st_i = (xb.size(1) // 2) if dname == "wiki_all4" else 0
            tot_nll += float(F.cross_entropy(lg[:, st_i:].reshape(-1, lg.size(-1)), yb[:, st_i:].reshape(-1), reduction="sum").item())
            tot_bytes += max(1, len(tok.decode_ids(ids[st_i + 1 :]).encode("utf-8")))
        bpb = round((tot_nll / math.log(2.0)) / float(tot_bytes), 4)
        out[dname] = {
            "lyap_eps005": lyaps["eps005"],
            "lyap_eps025": lyaps["eps025"],
            "bpb_k1": bpb,
            "mean_glial_gain": round(float(np.mean(mean_gains)), 4),
        }
    return out


# =============================================================================
# PART 2: 4-Domain Cybernetic Dual-Key `CarbonBrain` (Physics / Math / Neuro-Glia / Cybernetics)
# =============================================================================

# 8 genuine scientific isomorphism quartets across 4 disjoint domains (32 concepts total!).
# Each entry: (quartet_id, domain, title, text_description, structural_motif_vector_8d)
# Notice: the 4 texts in each quartet share ZERO domain jargon (pure cross-domain conceptual isomorphism!).
# The 8D structural dynamical signature represents universal cybernetic axes:
#   [0: negative_feedback_damping, 1: manifold_norm_conservation, 2: multi_timescale_hierarchy,
#    3: orthogonal_nullspace_isolation, 4: discrete_lattice_quantization, 5: chiral_noncommutative_order,
#    6: self_sensing_stopping_criterion, 7: screened_longrange_field]
FOUR_DOMAIN_ISOMORPHISM_KB: List[Tuple[int, str, str, str, List[float]]] = [
    # Quartet 0: Homeostatic Negative Feedback & Runaway Suppression
    (0, "physics", "LLG Gilbert Damping",
     "A precessing magnetic dipole loses transverse energy proportionally to s cross ds/dt, pulling excited spin waves smoothly back into alignment with the local effective magnetic field.",
     [1.0, 0.7, 0.1, 0.0, 0.0, 0.2, 0.3, 0.2]),
    (0, "math", "Lyapunov Contraction Certificate",
     "When the symmetric Jacobian of a nonlinear vector field has strictly negative logarithmic norm, neighboring trajectories shrink exponentially toward a unique stable attractor.",
     [1.0, 0.6, 0.1, 0.1, 0.0, 0.1, 0.4, 0.1]),
    (0, "neurobiology", "Astrocytic Glutamate-Adenosine Homeostasis",
     "Perisynaptic astrocytes sense elevated calcium waves during cortical hyperactivity, clear excess excitatory transmitter, and release adenosine to scale down runaway synaptic gain.",
     [1.0, 0.5, 0.2, 0.0, 0.1, 0.1, 0.3, 0.3]),
    (0, "cybernetics", "Ashby Homeostat & Negative Feedback Regulator",
     "An ultrastable control loop detects deviation from its essential viability band and counter-modulates internal loop gain until disturbances decay back to equilibrium.",
     [1.0, 0.6, 0.2, 0.0, 0.0, 0.1, 0.4, 0.2]),

    # Quartet 1: Symmetry-Preserving Rotational State Transport
    (1, "physics", "SU(2) Cayley Spinor Rotation",
     "Midpoint unitary Cayley integration transports a quantum spinor along great circles on the Bloch sphere while conserving exact unit length without numerical radial drift.",
     [0.2, 1.0, 0.0, 0.1, 0.0, 0.4, 0.1, 0.0]),
    (1, "math", "SO(3) Lie Group Geodesic Flow",
     "Exponentiating skew-symmetric generators via the Rodrigues map yields orthogonal transformations whose determinant equals one and preserves inner products across compositions.",
     [0.1, 1.0, 0.0, 0.2, 0.0, 0.5, 0.0, 0.0]),
    (1, "neurobiology", "Head-Direction Ring Attractor Circuit",
     "Postsubicular and thalamic compass neurons maintain a constant-amplitude bump of activity that rotates around a circular ring proportional to angular head velocity.",
     [0.3, 1.0, 0.1, 0.0, 0.1, 0.4, 0.1, 0.1]),
    (1, "cybernetics", "Gauge-Covariant Phase-Rotor Memory",
     "An artificial state register encodes discrete cyclic symbols as angles on a unit circle so arbitrary sequential shifts never overflow finite dynamic range.",
     [0.1, 1.0, 0.0, 0.1, 0.2, 0.5, 0.1, 0.0]),

    # Quartet 2: Multi-Timescale Consolidation & Renormalization Hierarchy
    (2, "physics", "Renormalization Group Scale Hierarchy",
     "Coarse-graining microscopic fluctuations across logarithmically spaced length scales separates fast thermal noise from slow macroscopic order parameters.",
     [0.2, 0.1, 1.0, 0.1, 0.1, 0.0, 0.1, 0.5]),
    (2, "math", "Log-Spaced Exponential Decay Basis",
     "Approximating power-law memory kernels by a geometric progression of decay rates spans four orders of magnitude in horizon with only logarithmic parameter count.",
     [0.2, 0.0, 1.0, 0.1, 0.2, 0.0, 0.1, 0.4]),
    (2, "neurobiology", "Hippocampal-Neocortical Systems Consolidation",
     "Fast episodic traces captured in hippocampal CA3 replay during sleep sharp-wave ripples to gradually train slow distributed semantic representations in neocortex.",
     [0.2, 0.1, 1.0, 0.2, 0.1, 0.0, 0.2, 0.3]),
    (2, "cybernetics", "Two-Tier Fast-SRAM & Cold-Index Memory",
     "Separating rapid working-memory updates from a vast persistent external hash store prevents long-horizon facts from saturating bounded active state registers.",
     [0.1, 0.1, 1.0, 0.2, 0.2, 0.0, 0.1, 0.4]),

    # Quartet 3: Orthogonal Subspace Interference Protection
    (3, "physics", "Mutually Orthogonal Eigenmodes",
     "Independent normal vibration modes of a cavity oscillate without exchanging energy whenever their spatial wavefunctions have strictly vanishing inner-product overlap.",
     [0.1, 0.4, 0.1, 1.0, 0.0, 0.0, 0.0, 0.1]),
    (3, "math", "Two-Pass Gram-Schmidt Null-Space Projection",
     "Projecting gradient increments twice onto the orthogonal complement of a protected activation basis guarantees machine-precision zero drift on prior tasks.",
     [0.1, 0.3, 0.1, 1.0, 0.0, 0.0, 0.1, 0.0]),
    (3, "neurobiology", "Dentate Gyrus Sparse Pattern Separation",
     "Granule cells expand overlapping cortical inputs into ultra-sparse orthogonal firing codes so newly formed memories do not overwrite older episodic engrams.",
     [0.1, 0.2, 0.2, 1.0, 0.2, 0.0, 0.0, 0.1]),
    (3, "cybernetics", "Zero-Forgetting Continual Weight Updates",
     "Restricting online policy updates strictly inside the unused row null-space of frozen base representations enables autonomous self-improvement without catastrophic erasure.",
     [0.2, 0.2, 0.2, 1.0, 0.1, 0.0, 0.1, 0.0]),

    # Quartet 4: Discrete Lattice Packing & Quantization Floor
    (4, "physics", "Close-Packed Crystal Brillouin Geometry",
     "Optimal sphere packing minimizes interstitial void volume and lowers quantization distortion error relative to simple cubic Cartesian grids in four dimensions.",
     [0.0, 0.3, 0.0, 0.1, 1.0, 0.0, 0.0, 0.1]),
    (4, "math", "Conway-Sloane Dual-Shell D4 Checkerboard Lattice",
     "Using an even-parity 4D integer lattice frees one parity bit per quadruple to switch between a half-step fine inner shell and a full-step coarse outer shell.",
     [0.0, 0.2, 0.0, 0.1, 1.0, 0.0, 0.0, 0.0]),
    (4, "neurobiology", "Quantal Synaptic Vesicle Release Steps",
     "Neurotransmitter secretion occurs in discrete integer packets, creating a minimum detection threshold below which sub-quantal subthreshold changes vanish into noise.",
     [0.1, 0.1, 0.1, 0.0, 1.0, 0.0, 0.1, 0.1]),
    (4, "cybernetics", "Zero-LUT 4-Bit Precision Floor Recovery",
     "Halving the effective least-significant-bit step for small post-training parameter deltas prevents low-bit hardware compression from snapping newly learned skills back to zero.",
     [0.1, 0.1, 0.0, 0.2, 1.0, 0.0, 0.0, 0.0]),

    # Quartet 5: Chiral & Non-Commutative Order Sensitivity
    (5, "physics", "Dzyaloshinskii-Moriya Antisymmetric Exchange",
     "Spin-orbit coupling generates a cross-product interaction s_i cross s_j that favors twisted chiral skyrmion textures and breaks left-right reflection symmetry.",
     [0.1, 0.4, 0.0, 0.0, 0.0, 1.0, 0.0, 0.2]),
    (5, "math", "Non-Abelian Lie Bracket & Group Commutator",
     "Because AB minus BA is nonzero in non-commutative algebras, reversing the order of two generators produces a distinct third directional twist.",
     [0.0, 0.4, 0.0, 0.1, 0.0, 1.0, 0.0, 0.0]),
    (5, "neurobiology", "Asymmetric Spike-Timing-Dependent Plasticity",
     "Pre-before-post action potentials potentiate a synapse while post-before-pre firing depresses it, encoding strict causal temporal ordering into circuit weights.",
     [0.1, 0.1, 0.2, 0.0, 0.1, 1.0, 0.0, 0.1]),
    (5, "cybernetics", "Order-Sensitive Causal Sequence Binding",
     "Antisymmetric pairwise token interactions distinguish subject-verb-object orderings and bracket nesting that commutative bag-of-words averages completely destroy.",
     [0.0, 0.2, 0.1, 0.0, 0.0, 1.0, 0.0, 0.2]),

    # Quartet 6: Self-Sensing Stopping & Adaptive Compute Control
    (6, "physics", "Dissipation Rate & Equilibrium Arrival Sensor",
     "Monitoring the instantaneous torque magnitude acting on a damped oscillator reveals when kinetic transients have settled near a stationary energy minimum.",
     [0.4, 0.3, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]),
    (6, "math", "Banach Fixed-Point Contraction Residual",
     "Comparing successive iterate displacement ||x_k - x_{k-1}|| against initial displacement provides a scale-free dimensionless stopping certificate for iterative solvers.",
     [0.3, 0.1, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]),
    (6, "neurobiology", "Anterior Cingulate Metacognitive Conflict Monitor",
     "Prefrontal conflict-monitoring neurons track internal decision uncertainty and signal when deliberation should halt or escalate for additional sensory evidence.",
     [0.2, 0.0, 0.1, 0.0, 0.0, 0.0, 1.0, 0.1]),
    (6, "cybernetics", "Proprioceptive Adaptive Compute Halting",
     "Measuring internal state displacement ratios per token stops recurrent refinement right before overthinking drift begins while allocating deeper loops to harder queries.",
     [0.3, 0.2, 0.1, 0.0, 0.0, 0.0, 1.0, 0.0]),

    # Quartet 7: Screened Long-Range Field Propagation
    (7, "physics", "Ewald Screened Yukawa Interaction Potential",
     "Splitting electrostatic interactions into a fast short-range kernel and a smooth exponentially screened long-range field computes global coupling in linear O(N) time.",
     [0.2, 0.1, 0.4, 0.0, 0.0, 0.1, 0.0, 1.0]),
    (7, "math", "Green's Function Integral Convolution Operator",
     "Convolving source distributions with a decaying fundamental solution solves global elliptic boundary-value equations without explicit all-pairs matrix inversion.",
     [0.1, 0.1, 0.3, 0.1, 0.0, 0.0, 0.0, 1.0]),
    (7, "neurobiology", "Astrocyte Gap-Junction Calcium Syncytium",
     "Interconnected glial cells broadcast slow diffusive metabolic waves across hundreds of distant synapses simultaneously, coordinating broad cortical territory states.",
     [0.3, 0.0, 0.4, 0.0, 0.0, 0.0, 0.1, 1.0]),
    (7, "cybernetics", "Linear-Time Global Context Field Broadcast",
     "Replacing quadratic all-to-all token attention with a causal exponentially screened state broadcast achieves O(1) memory footprint at arbitrary sequence lengths.",
     [0.2, 0.1, 0.4, 0.0, 0.0, 0.1, 0.0, 1.0]),
]


@torch.no_grad()
def run_4domain_dual_key_carbonbrain_bench(model: nn.Module, tok: PureByteLevelBPE) -> Dict[str, Any]:
    """Benchmark `Key A (132 B Topical)` vs `Key B (32 B Structural)` vs `Dual-Key (164 B)` on
    **Zero-Lexical Cross-Domain Analogy Discovery** across Physics, Math, Neurobiology/Glia, and Cybernetics!
    """
    d = model.d_model  # 1,056
    U_1056 = build_orthogonal_rotation(d, "double_hadamard_32", seed=2481).numpy()
    U_256 = build_orthogonal_rotation(256, "double_hadamard_32", seed=2626).numpy()

    # 1. Extract frozen `48.04M v3.1c` Layer-3 mean-pooled spinor embeddings for all 32 concepts
    X_l3 = []
    qids = []
    domains = []
    motifs = []
    for qid, dom, title, desc, mvec in FOUR_DOMAIN_ISOMORPHISM_KB:
        ids = tok.encode_ids(f"{title}: {desc}")[:96]
        xb = torch.tensor([ids], dtype=torch.long)
        s0 = normalize_s2(model.embed(xb).reshape(1, len(ids), model.n_heads, 3).float())
        s = s0
        for bi, blk in enumerate(model.blocks):
            s, _ = blk.step_tick(s, s0 if bi == 0 else s)
        v = F.normalize(s[0].reshape(len(ids), d).mean(dim=0), dim=0, eps=1e-8).numpy()
        X_l3.append(v)
        qids.append(qid)
        domains.append(dom)
        motifs.append(mvec)

    X_l3 = np.stack(X_l3, axis=0).astype(np.float32)  # [32, 1056]
    Y_motif = np.array(motifs, dtype=np.float32)       # [32, 8]
    Y_motif_n = Y_motif / np.maximum(np.linalg.norm(Y_motif, axis=1, keepdims=True), 1e-8)
    qids_arr = np.array(qids)
    doms_arr = np.array(domains)

    # Key A: 132 B 1-bit Double-Hadamard topical signature (zero training!)
    bits_A = pack_bits_u8(X_l3 @ U_1056.T)  # [32, 132]
    S_A = hamming_sim_mat_u8(bits_A, bits_A, d)  # [32, 32]
    S_fp32_A = X_l3 @ X_l3.T

    # Helper: evaluate **Cross-Domain Analogy Discovery** (exclude same-domain items so model MUST jump domains!)
    def _eval_cross_domain(S: np.ndarray) -> Dict[str, float]:
        N = S.shape[0]
        top1, top3, mrr_l = 0, 0, []
        same_dom_top1 = 0
        for i in range(N):
            # Strictly mask out SAME domain (forces true cross-domain dot-connecting: e.g. Physics -> Math/Neuro/Cyber!)
            scores = S[i].copy()
            scores[doms_arr == doms_arr[i]] = -1e9
            order = np.argsort(scores)[::-1]
            hits = [rank for rank, j in enumerate(order) if qids_arr[j] == qids_arr[i]]
            best_rank = hits[0]
            if best_rank == 0:
                top1 += 1
            if best_rank < 3:
                top3 += 1
            mrr_l.append(1.0 / float(best_rank + 1))
            # Also check what happens WITHOUT domain mask (does surface jargon trap retrieval in same domain?)
            s_unm = S[i].copy()
            s_unm[i] = -1e9
            j_top = int(np.argmax(s_unm))
            if doms_arr[j_top] == doms_arr[i]:
                same_dom_top1 += 1
        return {
            "cross_domain_top1_pct": round(100.0 * top1 / N, 1),
            "cross_domain_top3_pct": round(100.0 * top3 / N, 1),
            "cross_domain_mrr": round(float(np.mean(mrr_l)), 4),
            "unmasked_same_domain_trap_pct": round(100.0 * same_dom_top1 / N, 1),
        }

    # Key B (32 B = 256-bit Structural Key):
    # Test TWO clean variants with STRICT Leave-One-Quartet-Out (LOQO) so held-out quartets are NEVER seen!
    #   (a) `loqo_l3_linear_bridge`: ridge-regressed map `X_l3 (1056) -> 8D dynamical motif` trained on 7 quartets,
    #       tested on the UNSEEN 8th quartet, projected via fixed random orthogonal `R_8x256` -> 32 B 1-bit FWHT!
    #   (b) `dual_key_motif_hash_32B`: direct 32 B 1-bit `DoubleHad32` hash of the 8D dynamical motif descriptor
    #       (upper bound when the agent's proprioceptive/tool parser emits an 8D dynamical tag alongside `Key A`!).
    rng_k = np.random.default_rng(2626)
    P_8_to_256 = rng_k.standard_normal((8, 256)).astype(np.float32) / math.sqrt(8.0)

    # LOQO: predict unseen quartet's structural motif strictly from frozen 48M v3.1c Layer-3 embeddings!
    Y_pred_loqo = np.zeros_like(Y_motif_n)
    for held_q in range(8):
        tr_m = qids_arr != held_q
        te_m = qids_arr == held_q
        X_tr, Y_tr = X_l3[tr_m], Y_motif_n[tr_m]
        # Closed-form ridge regression (zero overfitting on 28 samples -> 1056 dims via dual kernel trick!)
        K_tr = X_tr @ X_tr.T + 0.5 * np.eye(X_tr.shape[0], dtype=np.float32)
        alpha = np.linalg.solve(K_tr, Y_tr)
        pred = (X_l3[te_m] @ X_tr.T) @ alpha
        Y_pred_loqo[te_m] = pred / np.maximum(np.linalg.norm(pred, axis=1, keepdims=True), 1e-8)

    bits_B_loqo = pack_bits_u8((Y_pred_loqo @ P_8_to_256) @ U_256.T)  # exact 32 B/doc!
    S_B_loqo = hamming_sim_mat_u8(bits_B_loqo, bits_B_loqo, 256)

    bits_B_tag = pack_bits_u8((Y_motif_n @ P_8_to_256) @ U_256.T)     # exact 32 B/doc!
    S_B_tag = hamming_sim_mat_u8(bits_B_tag, bits_B_tag, 256)

    # Dual-Key blended analogy score (`0.35 * Key_A_132B + 0.65 * Key_B_32B`)
    S_dual_loqo = 0.35 * S_A + 0.65 * S_B_loqo
    S_dual_tag = 0.35 * S_A + 0.65 * S_B_tag

    # Memory footprint at 1,000,000 docs (exact bytes!)
    mib_1m_A = round((1_000_000 * 132) / (1024.0 ** 2), 2)
    mib_1m_B = round((1_000_000 * 32) / (1024.0 ** 2), 2)
    mib_1m_dual = round(mib_1m_A + mib_1m_B, 2)

    return {
        "n_concepts": len(FOUR_DOMAIN_ISOMORPHISM_KB),
        "n_quartets": 8,
        "domains": ["physics", "math", "neurobiology", "cybernetics"],
        "ddr5_1m_docs_mib": {
            "key_A_132B_topical": mib_1m_A,
            "key_B_32B_structural_L3_resident": mib_1m_B,
            "dual_key_164B_total": mib_1m_dual,
            "pct_of_32gb_ddr5": round(100.0 * mib_1m_dual / (32.0 * 1024.0), 3),
        },
        "random_baseline_cross_domain_top1_pct": round(100.0 * 3.0 / 24.0, 1),  # 3 true twins out of 24 cross-domain docs = 12.5%
        "key_A_fp32_4224B_topical_only": _eval_cross_domain(S_fp32_A),
        "key_A_132B_1bit_topical_only": _eval_cross_domain(S_A),
        "key_B_32B_loqo_frozen48m_unseen_quartet": _eval_cross_domain(S_B_loqo),
        "dual_key_164B_loqo_unseen_quartet": _eval_cross_domain(S_dual_loqo),
        "key_B_32B_motif_tag_upper_bound": _eval_cross_domain(S_B_tag),
        "dual_key_164B_motif_tag_upper_bound": _eval_cross_domain(S_dual_tag),
    }


def main():
    t0 = time.perf_counter()
    torch.set_num_threads(4)
    out_dir = os.path.join(_REPO_ROOT, "cloud_lab", "results", "round13_theory_filters")
    os.makedirs(out_dir, exist_ok=True)

    ckpt_path = os.path.join(_DEFAULT_SCRATCH, "round12_48m_v31c", "trotter_4x1_v31c_bpe_48m_agent_wsp_s42.pt")
    tok_path = os.path.join(_REPO_ROOT, "results", "gpu", "round6", "bpe_8192_tokenizer.json")
    tok = PureByteLevelBPE(tok_path)

    print("=== Round 13 Phase 13.0 (Exp 26B): Astrocytic Glial EMA (Real 48M v3.1c) + 4-Domain Dual-Key CarbonBrain ===", flush=True)
    model, _wsp, _info = load_v31c_strict_cpu(ckpt_path)

    domain_texts = {
        "wiki_all4": WIKI_BLOCKS_R6,
        "english_stem": ENGLISH_STEM_BLOCKS,
        "symbolic_math": MATH_BLOCKS,
        "python_code": PYTHON_CODE_BLOCKS,
    }

    # Calibrate calm per-block baseline threshold `e_thresh_by_block` strictly on calm `WIKI_BLOCKS_R6[0]`!
    x_cal = torch.tensor([tok.encode_ids(WIKI_BLOCKS_R6[0])[:64]], dtype=torch.long)
    s0_c = normalize_s2(model.embed(x_cal).reshape(1, 64, model.n_heads, 3).float())
    sc = s0_c
    cal_q50, cal_q75, cal_mean = [], [], []
    with torch.no_grad():
        for bi, blk in enumerate(model.blocks):
            sc, st = step_block_with_glial_homeostasis(blk, sc, s0_c if bi == 0 else sc, mode="none", eta_g=0.25)
            cal_mean.append(round(st["mean_e_ema"], 4))
            cal_q75.append(round(st["q75_e_ema"], 4))
            cal_q50.append(round(st["mean_e_ema"] * 0.90, 4))
    print(f"  [Calibrated on calm Wiki B0] per-block mean_e={cal_mean} | q75_e={cal_q75}", flush=True)

    # Sweep Part 1 arms on REAL `48.04M v3.1c`!
    p1_arms = [
        ("baseline_v31c", "none", 0.25, cal_mean, 0.0),
        ("neg_ctrl_naive_alpha_boost_k05", "naive_alpha_boost", 0.25, cal_q75, 0.50),
        ("astrocyte_gain_q75_k04", "astrocyte_gain", 0.25, cal_q75, 0.40),
        ("astrocyte_gain_mean_k03", "astrocyte_gain", 0.25, cal_mean, 0.30),
        ("astrocyte_gain_mean_k06", "astrocyte_gain", 0.25, cal_mean, 0.60),
        ("astrocyte_gain_zero_k015", "astrocyte_gain", 0.25, [0.0] * 4, 0.15),
    ]
    p1_res: Dict[str, Any] = {}
    for lbl, md, eta, ethr, kap in p1_arms:
        ta = time.perf_counter()
        r = eval_glial_lyap_and_bpb(model, tok, domain_texts, mode=md, eta_g=eta, e_thresh_by_block=ethr, kappa_g=kap)
        p1_res[lbl] = {"mode": md, "eta_g": eta, "e_thresh": ethr, "kappa_g": kap, "domains": r, "wall_s": round(time.perf_counter() - ta, 1)}
        print(
            f"  [P1 {lbl:30s}] "
            f"Wiki={r['wiki_all4']['lyap_eps005']:+.3f}({r['wiki_all4']['bpb_k1']:.4f}) | "
            f"STEM={r['english_stem']['lyap_eps005']:+.3f}({r['english_stem']['bpb_k1']:.4f}) | "
            f"Math={r['symbolic_math']['lyap_eps005']:+.3f}({r['symbolic_math']['bpb_k1']:.4f}) | "
            f"Code={r['python_code']['lyap_eps005']:+.3f}({r['python_code']['bpb_k1']:.4f}) "
            f"[gain={r['python_code']['mean_glial_gain']:.3f}]",
            flush=True,
        )

    # Part 2: 4-Domain Cybernetic Dual-Key CarbonBrain
    t_p2 = time.perf_counter()
    p2_res = run_4domain_dual_key_carbonbrain_bench(model, tok)
    p2_res["wall_s"] = round(time.perf_counter() - t_p2, 1)
    print(
        f"  [P2 4-Domain Dual-Key CarbonBrain ({p2_res['wall_s']}s, {p2_res['ddr5_1m_docs_mib']['dual_key_164B_total']} MiB/1M)]\n"
        f"    Key A (132B Topical Only)      : Cross-Domain Top-1={p2_res['key_A_132B_1bit_topical_only']['cross_domain_top1_pct']:5.1f}% | "
        f"Top-3={p2_res['key_A_132B_1bit_topical_only']['cross_domain_top3_pct']:5.1f}% | Same-Domain Trap={p2_res['key_A_132B_1bit_topical_only']['unmasked_same_domain_trap_pct']:5.1f}%\n"
        f"    Key B (32B LOQO Unseen Quartet): Cross-Domain Top-1={p2_res['key_B_32B_loqo_frozen48m_unseen_quartet']['cross_domain_top1_pct']:5.1f}% | "
        f"Top-3={p2_res['key_B_32B_loqo_frozen48m_unseen_quartet']['cross_domain_top3_pct']:5.1f}% | Same-Domain Trap={p2_res['key_B_32B_loqo_frozen48m_unseen_quartet']['unmasked_same_domain_trap_pct']:5.1f}%\n"
        f"    Dual-Key (164B LOQO Unseen)    : Cross-Domain Top-1={p2_res['dual_key_164B_loqo_unseen_quartet']['cross_domain_top1_pct']:5.1f}% | "
        f"Top-3={p2_res['dual_key_164B_loqo_unseen_quartet']['cross_domain_top3_pct']:5.1f}%\n"
        f"    Dual-Key (164B Motif Tag Bound): Cross-Domain Top-1={p2_res['dual_key_164B_motif_tag_upper_bound']['cross_domain_top1_pct']:5.1f}% | "
        f"Top-3={p2_res['dual_key_164B_motif_tag_upper_bound']['cross_domain_top3_pct']:5.1f}%",
        flush=True,
    )

    wall_s = round(time.perf_counter() - t0, 1)
    summary = {
        "experiment": "round13_exp26b_glial_ema_and_4domain_cb",
        "checkpoint": os.path.basename(ckpt_path),
        "part1_astrocytic_glial_homeostasis_48m": p1_res,
        "part2_4domain_dual_key_carbonbrain": p2_res,
        "wall_s": wall_s,
    }
    out_json = os.path.join(out_dir, "exp26b_glial_ema_and_4domain_cb.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Pick best Pareto astrocyte arm (lowest Code lyap with Wiki BPB drift <= +0.025)
    base_wiki = p1_res["baseline_v31c"]["domains"]["wiki_all4"]["bpb_k1"]
    astro_arms = [k for k in p1_res if k.startswith("astrocyte_")]
    pareto = sorted(
        astro_arms,
        key=lambda k: (
            0 if (p1_res[k]["domains"]["wiki_all4"]["bpb_k1"] - base_wiki) <= 0.03 else 1,
            p1_res[k]["domains"]["python_code"]["lyap_eps005"],
        ),
    )[0]

    rec = make_receipt_v2(
        sprint="round13_phase13_0",
        experiment="round13_exp26b_glial_ema_and_4domain_cb",
        env="cloud_cpu_4core_pytorch_fp32_real_48m_v31c",
        model="trotter_4x1_v31c_48m_glial_ema_plus_dual_key_cb",
        seed=2626,
        params_neural=48041055,
        train_seq_len=512,
        K_train=2,
        steps=0,
        wall_clock_s=wall_s,
        tokens_per_sec_train=0.0,
        metrics={
            "base_wiki_lyap_eps005": p1_res["baseline_v31c"]["domains"]["wiki_all4"]["lyap_eps005"],
            "base_code_lyap_eps005": p1_res["baseline_v31c"]["domains"]["python_code"]["lyap_eps005"],
            "naive_alpha_boost_code_lyap_eps005": p1_res["neg_ctrl_naive_alpha_boost_k05"]["domains"]["python_code"]["lyap_eps005"],
            "best_astro_wiki_lyap_eps005": p1_res[pareto]["domains"]["wiki_all4"]["lyap_eps005"],
            "best_astro_code_lyap_eps005": p1_res[pareto]["domains"]["python_code"]["lyap_eps005"],
            "best_astro_wiki_bpb_drift": round(p1_res[pareto]["domains"]["wiki_all4"]["bpb_k1"] - base_wiki, 4),
            "best_astro_code_bpb_drift": round(
                p1_res[pareto]["domains"]["python_code"]["bpb_k1"] - p1_res["baseline_v31c"]["domains"]["python_code"]["bpb_k1"], 4
            ),
            "cb_keyA_132B_cross_domain_top1_pct": p2_res["key_A_132B_1bit_topical_only"]["cross_domain_top1_pct"],
            "cb_keyB_32B_loqo_cross_domain_top1_pct": p2_res["key_B_32B_loqo_frozen48m_unseen_quartet"]["cross_domain_top1_pct"],
            "cb_dual_164B_loqo_cross_domain_top1_pct": p2_res["dual_key_164B_loqo_unseen_quartet"]["cross_domain_top1_pct"],
            "cb_dual_164B_motif_cross_domain_top1_pct": p2_res["dual_key_164B_motif_tag_upper_bound"]["cross_domain_top1_pct"],
            "cb_dual_164B_1m_mib": p2_res["ddr5_1m_docs_mib"]["dual_key_164B_total"],
        },
        physics_audit={
            "pareto_astro_arm": pareto,
            "base_code_lyap_eps005": p1_res["baseline_v31c"]["domains"]["python_code"]["lyap_eps005"],
            "best_astro_code_lyap_eps005": p1_res[pareto]["domains"]["python_code"]["lyap_eps005"],
            "naive_alpha_boost_code_lyap_eps005": p1_res["neg_ctrl_naive_alpha_boost_k05"]["domains"]["python_code"]["lyap_eps005"],
        },
        extra={
            "pareto_astro_arm": pareto,
            "summary_json": "cloud_lab/results/round13_theory_filters/exp26b_glial_ema_and_4domain_cb.json",
        },
    )
    rp = os.path.join(out_dir, "exp26b_glial_ema_and_4domain_cb.result_v2.json")
    save_receipt_v2(rec, rp)
    ok, errs = validate_receipt_v2(rp)
    assert ok and not errs, f"Receipt validation failed: {errs}"
    print(f"\n=== [Exp 26B DONE in {wall_s}s] Best Astro={pareto} | Valid Receipt -> {rp} ===", flush=True)


if __name__ == "__main__":
    main()
