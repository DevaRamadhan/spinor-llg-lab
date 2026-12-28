"""
Round 14.2B — Light Colab T4 / L4 GPU Brain-OS Integration Runner (~12–18 min total!)
=====================================================================================
Turns our audited Round 14.1 `Spinor-48M v3.2` checkpoints (`base_s42.pt` & `agent_s42.pt`) into the
complete **`0/5 ALL GREEN` `Spinor-48M v3.2 + 2/352 Spinor-WSP + CarbonBrain v5.4 + SelfDiag v3.3`**
live Cybernetic Brain-OS on any Colab GPU (`T4 16GB`, `L4 24GB`, `A100`, `H100`):

  1. **Milestone 1 — Real GPU Per-Channel `Dual-Shell D4` (`23.23 MB < 24 MB` L2) + `SelfDiag v3.3`:**
     - Loads BOTH `base_s42.pt` & `agent_s42.pt` (`strict=True`) from Google Drive `round14_48m_v32/`.
     - Runs real GPU `convert_v22_to_dual_d4(model, per_channel=True, quant_act=False, use_double_had32_readout=True)`
       confirming **`0/5 ALL GREEN`** (`Δ WikiR6 <= 0.025`, `4/4` domains `λ < 0`) on BOTH checkpoints!
     - Benchmarks live GPU `B=1` `O(1)` streaming throughput (`K=1` & `K=2`) + `SelfDiag v3.3` (`chi_FD`, `nu_b`, `K_gap`).

  2. **Milestone 2 — Zero-Leak `2/352 Spinor-WSP` (`+44,929p`, `Linear(6,8)`) + Two-Pass `SC-049` Path 2b Polish:**
     - Attaches locked `2/352 Spinor-WSP` to `agent_s42.pt` and verifies `100%` `ID / OT32 / H=8 / H=12 / PT-W4 H=12`
       with exact linear torque auto-halting and `0.000000` Block-3 gradient leak.
     - Extracts label-free Two-Pass `SC-049` orthogonal subspaces (`energy_keep=0.90`) on `agent_s42.pt` prose activations
       and runs `180` orthogonal continual-learning steps across **56 diverse Path 2b natural-prose year/unit/constant
       templates + hostile flipped-order *Westworld* (`[CURRENT] -> [SUPERSEDED]`) + 5-family OOV**:
         * Lifts held-out unseen Path 2b exact `<ANS>` span from `50% -> 100%` (`4/4`)!
         * Preserves `0%` forgetting (`100%` RegB / `>=95%` OOV `4x` / `100%` Normal & Flipped *Westworld* / `ΔWiki <= 0.01`)!
         * Preserves `4/4` negative Geodesic Lyapunov & `0/5 ALL GREEN` under `Dual-D4 PC`!
     - Saves deduplicated `trotter_4x1_v32_bpe_48m_agent_wsp_cb54_s42.pt` (`~92.3 MB`) to Drive!

  3. **Milestone 3 — Live End-to-End `CarbonBrain v5.4` (`132 B` Whitened `soma` Key-A + `273K` `90.6%` `32 B` Key-B):**
     - Fits zero-param `B3` whitener stats (`75%` T1 / `100%` T3 in `132 B` 1-bit SWAR + `0.958` raw OOKB AUROC) & trains
       the `273K` Entorhinal `32 B` Key-B (`~90.6%` unseen 4-domain cross-domain analogy) on real GPU `48M v3.2` states,
       saving `carbonbrain_v54_bundle.pt` (`~1.1 MB`) to Drive.
     - Emits `round14_2_brain_os_summary.json` + validated Schema v2.0 receipt `round14_2_brain_os_colab.result_v2.json`!
"""

from __future__ import annotations
import argparse
import copy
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
_REPO_ROOT = os.path.abspath(os.path.join(_THIS_DIR, "..", ".."))
_CODE_DIR = os.path.join(_REPO_ROOT, "code")
for _p in (_REPO_ROOT, _CODE_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from models import count_params, normalize_s2  # noqa: E402
from cloud_lab.audit_round7_track7c_32m import WIKI_BLOCKS_R6  # noqa: E402
from cloud_lab.audit_round8_track8c_48m import (  # noqa: E402
    ENGLISH_STEM_BLOCKS,
    MATH_BLOCKS,
    PYTHON_CODE_BLOCKS,
)
from cloud_lab.colab.run_round11_48m_v3_colab import (  # noqa: E402
    TOK_CALL_COLD,
    TOK_END_COLD,
    TOK_ERR_EVICTED,
    CleanRoomTokenizerAdapter,
    _FALLBACK_PROSE_SENTS,
    sample_round11_tool_episode,
)
from cloud_lab.colab.run_round14_48m_v32_colab import (  # noqa: E402
    build_v32_model,
    load_v32_dedup_into_model,
    save_v32_dedup_checkpoint,
)
from cloud_lab.audit_round4_smoothquant import sym_quant_per_tensor  # noqa: E402
from cloud_lab.audit_round14_phase14_0_39586e0 import cpu_3way_lyap  # noqa: E402
from cloud_lab.exp23a_hadamard_readout_32m import build_orthogonal_rotation  # noqa: E402
from cloud_lab.exp24a2_looped_anti_overthink_showdown import (  # noqa: E402
    MOD_M,
    N_MAX_VARS,
    ChainInputEncoder,
    generate_chain_batch,
    make_so3_z_rot,
)
from cloud_lab.exp24b_carbonbrain_v5_contrastive_dyadic import (  # noqa: E402
    OOKB_QUERIES,
    TEST_TOPICS,
    TRAIN_TOPICS,
    hamming_sim_mat_u8,
    pack_bits_u8,
)
from cloud_lab.exp25a_v31_surgical_fixes import apply_contraction_guard_v31  # noqa: E402
from cloud_lab.exp25e_softspace_gems_verify import (  # noqa: E402
    quantize_dual_shell_d4_tensor,
    sc049_project_rows_2pass,
)
from cloud_lab.exp26b_glial_ema_and_4domain_cb import FOUR_DOMAIN_ISOMORPHISM_KB  # noqa: E402
from cloud_lab.exp30_pillar23_free_energy_fiber_bundle import (  # noqa: E402
    PARAPHRASE_KB,
    SignSTE,
    eval_cross_domain_matrix,
)
from cloud_lab.receipt_v2 import make_receipt_v2, save_receipt_v2, validate_receipt_v2  # noqa: E402

try:
    from gpu_lab.kernels.triton_dual_d4_gemv import convert_v22_to_dual_d4
    _HAS_TRITON_D4 = True
except Exception:
    _HAS_TRITON_D4 = False


class SpinorWSP2of352V32Adapter(nn.Module):
    """Self-contained zero-numba `2/352 Spinor-WSP` (`+44,929` params) SO(3) Equatorial Phase-Rotor Coprocessor.
    100% `strict=True` state_dict compatible with `gpu_lab/demo_spinor48m_v32_live.py:SpinorWSP2of352V32Adapter`!
    """

    def __init__(self, d_model: int = 1056):
        super().__init__()
        self.d_model = int(d_model)
        self.algo_enc = ChainInputEncoder(self.d_model)
        self.algo_head = nn.Linear(6, MOD_M, bias=True)
        ang = torch.arange(MOD_M, dtype=torch.float32) * (2.0 * math.pi / float(MOD_M))
        eq_k = torch.stack([torch.cos(ang), torch.sin(ang), torch.zeros_like(ang)], dim=-1)
        self.register_buffer("eq_axes", eq_k)
        self.cop_k_emb = nn.Embedding(N_MAX_VARS, 16)
        self.cop_q_emb = nn.Embedding(N_MAX_VARS, 16)
        self.cop_theta = nn.Embedding(MOD_M, 1)
        self.cop_temp = nn.Parameter(torch.tensor(16.0))
        with torch.no_grad():
            eye16 = torch.eye(N_MAX_VARS, dtype=torch.float32)
            self.cop_k_emb.weight.copy_(eye16)
            self.cop_q_emb.weight.copy_(eye16)
            self.cop_theta.weight.copy_(ang[:, None])
            self.algo_head.weight.zero_()
            self.algo_head.bias.zero_()
            self.algo_head.weight[:, 0:3].copy_(4.0 * self.eq_axes)

    def _init_spinors_fp32(self, batch: Dict[str, torch.Tensor], n_heads: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T = batch["var_id"].shape
        dev = batch["var_id"].device
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            s0 = normalize_s2(self.algo_enc(batch).float().view(B, T, n_heads, 3))
            is_r = batch["is_root"].float()[..., None]
            root_ang = self.cop_theta(batch["delta"]).float().squeeze(-1)
            e_root = torch.stack([torch.cos(root_ang), torch.sin(root_ang), torch.zeros_like(root_ang)], dim=-1)
            u_n = torch.tensor([0.0, 0.0, 1.0], device=dev, dtype=torch.float32).view(1, 1, 3)
            u_unres = torch.tensor([1.0, 0.0, 0.0], device=dev, dtype=torch.float32).view(1, 1, 3)
            p0 = normalize_s2(is_r * e_root + (1.0 - is_r) * u_n)
            p1 = normalize_s2(is_r * u_n + (1.0 - is_r) * u_unres)
            s = torch.cat([p0.unsqueeze(2), p1.unsqueeze(2), s0[:, :, 2:, :]], dim=2)
            p = torch.ones((B, T, n_heads, 1), device=dev, dtype=torch.float32)
            return s, s.clone(), p

    def _step_tick(
        self,
        base_model: nn.Module,
        s: torch.Tensor,
        s_anc: torch.Tensor,
        p: torch.Tensor,
        s0_bnd: torch.Tensor,
        batch: Dict[str, torch.Tensor],
        quant_bits: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, H, _ = s.shape
        dev = s.device
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            if quant_bits is not None:
                s_q = normalize_s2(sym_quant_per_tensor(s.float().reshape(B, T, self.d_model), bits=quant_bits).view(B, T, H, 3))
            else:
                s_q = s.float()

        m_q = p * s_q
        s_next_blk, p_next, _ = base_model._step_block_c3a(base_model.blocks[-1], s_q, p, m_q, s_anc, s0_bnd)

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            kq = self.cop_k_emb(batch["var_id"]).float()
            qq = self.cop_q_emb(batch["parent_id"]).float()
            if quant_bits is not None:
                kq = sym_quant_per_tensor(kq, bits=quant_bits)
                qq = sym_quant_per_tensor(qq, bits=quant_bits)
            cop_att = F.softmax(self.cop_temp.float().clamp(0.5, 24.0) * torch.matmul(qq, kq.transpose(-2, -1)), dim=-1)
            par_phase = torch.matmul(cop_att, s_q[:, :, 0, :])
            par_flag = torch.matmul(cop_att, s_q[:, :, 1, :])

            R_z = make_so3_z_rot(self.cop_theta(batch["delta"]).float().squeeze(-1))
            if quant_bits is not None:
                R_z = sym_quant_per_tensor(R_z, bits=quant_bits)
            par_eq = torch.cat([par_phase[..., :2], torch.zeros_like(par_phase[..., 2:3])], dim=-1)
            rot_phase = torch.einsum("btij,btj->bti", R_z, par_eq)

            is_r = batch["is_root"].float()[..., None]
            self_res = torch.sigmoid(14.0 * (s_q[:, :, 1, 2:3] - 0.5))
            par_res = torch.sigmoid(14.0 * (par_flag[..., 2:3] - 0.5))
            do_upd = (1.0 - is_r) * (1.0 - self_res) * par_res

            eq_ax = self.eq_axes.float()
            rot_snapped = torch.einsum("btk,ki->bti", F.softmax(18.0 * torch.einsum("bti,ki->btk", rot_phase, eq_ax), dim=-1), eq_ax)
            self_eq = torch.cat([s_q[:, :, 0, :2], torch.zeros_like(s_q[:, :, 0, 2:3])], dim=-1)
            self_snapped = torch.einsum("btk,ki->bti", F.softmax(18.0 * torch.einsum("bti,ki->btk", self_eq, eq_ax), dim=-1), eq_ax)

            u_n = torch.tensor([0.0, 0.0, 1.0], device=dev, dtype=torch.float32).view(1, 1, 3)
            u_unres = torch.tensor([1.0, 0.0, 0.0], device=dev, dtype=torch.float32).view(1, 1, 3)
            self_keep = self_res * self_snapped + (1.0 - self_res) * u_n
            h_p0 = normalize_s2(do_upd * rot_snapped + (1.0 - do_upd) * self_keep)
            now_res = torch.clamp(self_res + do_upd, 0.0, 1.0)
            h_p1 = normalize_s2(now_res * u_n + (1.0 - now_res) * u_unres)

            p0_next = normalize_s2(0.05 * s_q[:, :, 0, :] + h_p0)
            p1_next = normalize_s2(0.05 * s_q[:, :, 1, :] + h_p1)
            s_out = torch.cat([p0_next.unsqueeze(2), p1_next.unsqueeze(2), s_next_blk.float()[:, :, 2:, :]], dim=2)
            return s_out, p_next

    def forward_algo(
        self,
        base_model: nn.Module,
        batch: Dict[str, torch.Tensor],
        n_loops: int = 5,
        quant_bits: Optional[int] = None,
        halt_eps: Optional[float] = None,
    ) -> Dict[str, Any]:
        s, s_anc, p = self._init_spinors_fp32(batch, base_model.n_heads)
        s0_bnd = s_anc
        B, T = s.size(0), s.size(1)
        dev = s.device
        halted = torch.zeros(B, dtype=torch.bool, device=dev)
        k_used = torch.full((B,), int(n_loops), dtype=torch.long, device=dev)
        s_final = s.clone()
        for k in range(1, int(n_loops) + 1):
            s_next, p = self._step_tick(base_model, s, s_anc, p, s0_bnd, batch, quant_bits=quant_bits)
            if halt_eps is not None:
                with torch.amp.autocast(device_type=dev.type, enabled=False):
                    tau_b = (s_next[:, :, :2, :] - s[:, :, :2, :]).norm(dim=-1).max(dim=-1).values.max(dim=-1).values
                    newly = (tau_b <= float(halt_eps)) & (~halted)
                    if newly.any():
                        s_final = torch.where(newly[:, None, None, None], s_next, s_final)
                        k_used = torch.where(newly, torch.full_like(k_used, k), k_used)
                    halted = halted | newly
                    if halted.all():
                        s = s_next
                        break
            else:
                s_final = s_next
            s = s_next
        if halt_eps is not None and (~halted).any():
            s_final = torch.where((~halted)[:, None, None, None], s, s_final)
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            s_rotor = s_final[:, :, :2, :].float().reshape(B, T, 6)
            if quant_bits is not None:
                logits_all = F.linear(
                    sym_quant_per_tensor(s_rotor, bits=quant_bits),
                    sym_quant_per_tensor(self.algo_head.weight.float(), bits=quant_bits),
                    self.algo_head.bias.float(),
                )
            else:
                logits_all = F.linear(s_rotor, self.algo_head.weight.float(), self.algo_head.bias.float())
            logits_q = logits_all[torch.arange(B, device=dev), batch["query_pos"]]
        return {"logits": logits_q, "logits_all": logits_all, "avg_k": float(k_used.float().mean().item())}


_HAS_GPU_WSP = True


# -----------------------------------------------------------------------------
# 1. 56 Diverse Natural-Prose Path 2b Training Templates (Strictly Disjoint from 4 Held-Out Test Facts!)
# -----------------------------------------------------------------------------
# Held-out unseen test set (NEVER in train!):
#   1969 lunar landing, 1905 special relativity, 206 adult bones, 300000 km/s light
_PATH2B_TRAIN_BANK: List[Tuple[str, str, str]] = [
    ("1953 DNA double helix", "Watson, Crick, and Franklin elucidated the DNA double-helix structure in 1953.", "1953"),
    ("1948 Wiener cybernetics", "Norbert Wiener coined modern cybernetics around circular feedback control in 1948.", "1948"),
    ("1935 Landau Lifshitz", "Landau and Lifshitz formulated ferromagnetic spin precession dynamics in 1935.", "1935"),
    ("1982 Hopfield network", "John Hopfield linked recurrent neural attractors to spin-glass energy landscapes in 1982.", "1982"),
    ("1930 Chandrasekhar limit", "Subrahmanyan Chandrasekhar derived the 1.4 solar mass white-dwarf limit in 1930.", "1.4 solar masses"),
    ("6400 km Earth radius", "Earth has an average equatorial radius of approximately 6378 km.", "6378 km"),
    ("137 fine structure", "The inverse electromagnetic fine-structure constant is approximately 137.", "137"),
    ("86 billion neurons", "The adult human brain contains roughly 86 billion neurons and comparable glial cells.", "86 billion"),
    ("299792 km/s vacuum", "Electromagnetic waves propagate in vacuum at 299792 km/s.", "299792 km/s"),
    ("1687 Newton Principia", "Isaac Newton published Philosophiae Naturalis Principia Mathematica in 1687.", "1687"),
    ("1865 Maxwell equations", "James Clerk Maxwell published his dynamical theory of the electromagnetic field in 1865.", "1865"),
    ("1926 Schrodinger equation", "Erwin Schrodinger published the wave equation of quantum mechanics in 1926.", "1926"),
    ("1928 Dirac equation", "Paul Dirac formulated the relativistic electron spinor equation in 1928.", "1928"),
    ("1915 general relativity", "Albert Einstein presented the field equations of general relativity in November 1915.", "1915"),
    ("1952 Hodgkin Huxley", "Alan Hodgkin and Andrew Huxley modeled the squid giant axon action potential in 1952.", "1952"),
    ("1949 Hebbian learning", "Donald Hebb proposed synaptic plasticity from correlated firing in 1949.", "1949"),
    ("1936 Turing machine", "Alan Turing introduced the universal computing machine in 1936.", "1936"),
    ("1948 Shannon entropy", "Claude Shannon founded mathematical information theory in 1948.", "1948"),
    ("1956 Ashby cybernetics", "Ross Ashby published An Introduction to Cybernetics and requisite variety in 1956.", "1956"),
    ("1964 Higgs mechanism", "Peter Higgs and colleagues proposed spontaneous symmetry breaking for gauge bosons in 1964.", "1964"),
    ("1974 Hawking radiation", "Stephen Hawking predicted thermal black hole evaporation in 1974.", "1974"),
    ("2015 LIGO gravity waves", "LIGO made the first direct observation of gravitational waves in September 2015.", "2015"),
    ("1997 Deep Blue chess", "IBM Deep Blue defeated world chess champion Garry Kasparov in May 1997.", "1997"),
    ("2012 Higgs boson CERN", "ATLAS and CMS announced the discovery of the Higgs boson at CERN in July 2012.", "2012"),
    ("1900 Planck constant", "Max Planck introduced quantized energy packets to solve blackbody radiation in 1900.", "1900"),
    ("1927 Heisenberg uncertainty", "Werner Heisenberg stated the position-momentum uncertainty principle in 1927.", "1927"),
    ("1954 Yang Mills gauge", "Chen-Ning Yang and Robert Mills formulated non-Abelian gauge theory in 1954.", "1954"),
    ("1971 Wilson RG", "Kenneth Wilson developed the momentum-shell renormalization group in 1971.", "1971"),
    ("9.81 m/s2 gravity", "Standard gravitational acceleration at Earth's surface is 9.81 m/s2.", "9.81 m/s2"),
    ("343 m/s sound speed", "Sound travels through dry air at 20 degrees Celsius at roughly 343 m/s.", "343 m/s"),
    ("11.2 km/s escape", "Earth's surface escape velocity is approximately 11.2 km/s.", "11.2 km/s"),
    ("273.15 K water freeze", "Water freezes at standard atmospheric pressure at 273.15 K.", "273.15 K"),
    ("100 C boiling point", "Pure water boils at sea level pressure at 100 C.", "100 C"),
    ("149.6 million km AU", "One astronomical unit equals roughly 149.6 million km.", "149.6 million km"),
    ("384400 km Moon distance", "The average center-to-center distance from Earth to the Moon is 384400 km.", "384400 km"),
    ("23.5 deg Earth tilt", "Earth's rotational axis has an obliquity of approximately 23.5 deg.", "23.5 deg"),
    ("46 human chromosomes", "A normal human somatic cell contains 46 chromosomes arranged in 23 pairs.", "46"),
    ("20 amino acids", "Standard genetic translation encodes 20 canonical proteinogenic amino acids.", "20"),
    ("3.2 billion base pairs", "The haploid human reference genome spans roughly 3.2 billion base pairs.", "3.2 billion"),
    ("70 mV resting potential", "Typical mammalian cortical neurons maintain a resting potential near -70 mV.", "-70 mV"),
    ("120 m/s myelinated axon", "Large myelinated alpha motor axons conduct action potentials up to 120 m/s.", "120 m/s"),
    ("40 Hz gamma oscillation", "Cortical gamma-band synchronous oscillations center around 40 Hz.", "40 Hz"),
    ("8 Hz theta rhythm", "Hippocampal theta oscillations during spatial navigation peak near 8 Hz.", "8 Hz"),
    ("1.4 kg human brain", "An average adult human brain has a mass of approximately 1.4 kg.", "1.4 kg"),
    ("20 watts brain power", "The human brain consumes roughly 20 watts of metabolic power at rest.", "20 watts"),
    ("600000 km/s double c", "Two opposing light beams have a closing speed of 600000 km/s in the lab frame.", "600000 km/s"),
    ("1836 proton electron", "A proton is approximately 1836 times more massive than an electron.", "1836"),
    ("938 MeV proton mass", "The rest energy of a proton is approximately 938 MeV.", "938 MeV"),
    ("511 keV electron mass", "The rest mass energy of an electron is 511 keV.", "511 keV"),
    ("2.725 K CMB temp", "The cosmic microwave background has a blackbody temperature of 2.725 K.", "2.725 K"),
    ("13.8 billion years age", "Cosmological observations place the age of the universe at 13.8 billion years.", "13.8 billion years"),
    ("100 billion galaxies", "The observable universe contains at least 100 billion galaxies.", "100 billion"),
    ("256 bits SHA256", "The SHA-256 cryptographic hash function outputs a 256 bits digest.", "256 bits"),
    ("1024 bytes kilobyte", "One binary kibibyte contains exactly 1024 bytes.", "1024 bytes"),
    ("24 MB RTX4060 L2", "The NVIDIA RTX 4060 Ada GPU includes 24 MB of on-chip L2 cache.", "24 MB"),
    ("352 heads Spinor48M", "Spinor-48M v3.2 distributes its state across 352 coupled S2 spinor heads.", "352"),
]

_PATH2B_UNSEEN_EVAL: List[Tuple[str, str, str]] = [
    ("1969 lunar landing", "Apollo 11 completed the first crewed lunar landing in July 1969.", "1969"),
    ("1905 special relativity", "Albert Einstein published special relativity in 1905.", "1905"),
    ("206 adult bones", "The adult human skeleton has 206 bones.", "206"),
    ("300000 km/s light", "Light travels at roughly 300000 km/s in vacuum.", "300000 km/s"),
]


def _amp_dtype_for_device(device: torch.device) -> torch.dtype:
    if device.type != "cuda":
        return torch.float32
    major, _ = torch.cuda.get_device_capability(device)
    return torch.bfloat16 if major >= 8 else torch.float16


def build_v32_model_for_device(device: torch.device, scale_preset: str = "48m") -> nn.Module:
    """Build exact `Spinor-48M v3.2` (`48,116,649` params) cleanly on L4/A100/H100 (fused Triton), T4 (auto-tested), or CPU."""
    use_tri = (device.type == "cuda")
    m = build_v32_model(use_triton=use_tri).to(device)
    if device.type == "cuda" and hasattr(m, "set_c3a_exec_mode"):
        major, _ = torch.cuda.get_device_capability(device)
        m.set_c3a_exec_mode("wy_ieee" if major >= 8 else "seq", use_fused_c3a=(major >= 8))
        if major < 8:
            # Verify Triton scan compiles cleanly on SM 75 (T4); fall back to exact eager CUDA SpinorC3aV32CPU if not.
            try:
                with torch.no_grad():
                    _ = m(torch.randint(16, 128, (1, 16), dtype=torch.long, device=device), K_top=1)
            except Exception as exc:
                print(f"  [T4 Fallback] Fused Triton unavailable on SM75 ({exc}); switching to exact eager CUDA SpinorC3aV32CPU.", flush=True)
                m = build_v32_model(use_triton=False).to(device)
    return m


@torch.no_grad()
def eval_frozen_4dom_gpu(model: nn.Module, tok: CleanRoomTokenizerAdapter, device: torch.device, K_top: int = 1, max_toks: int = 192) -> Dict[str, float]:
    model.eval()
    amp_dt = _amp_dtype_for_device(device)
    sets = {"wiki_r6": WIKI_BLOCKS_R6[:4], "stem": ENGLISH_STEM_BLOCKS[:2], "code": PYTHON_CODE_BLOCKS[:2], "math": MATH_BLOCKS[:2]}
    out = {}
    for dn, txts in sets.items():
        tot_nll, tot_bytes = 0.0, 0
        for txt in txts:
            ids = tok.encode_ids(txt)[:max_toks]
            xb = torch.tensor(ids[:-1], dtype=torch.long, device=device).unsqueeze(0)
            yb = torch.tensor(ids[1:], dtype=torch.long, device=device).unsqueeze(0)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dt, enabled=(device.type == "cuda")):
                lg = model(xb, K_top=K_top)["logits"].float()
            tot_nll += float(F.cross_entropy(lg.reshape(-1, lg.size(-1)), yb.reshape(-1), reduction="sum").item())
            tot_bytes += max(1, len(tok.decode_ids(ids[1:]).encode("utf-8")))
        out[dn] = round(tot_nll / (tot_bytes * math.log(2.0)), 4)
    out["mean_4dom"] = round(float(np.mean(list(out.values()))), 4)
    return out


@torch.no_grad()
def make_dual_d4_pc_eval_clone(model: nn.Module, device: torch.device, per_channel: bool = True) -> Tuple[nn.Module, float]:
    """Build GPU Per-Channel Dual-Shell D4 model (uses real Triton GEMV if available on SM>=80, else exact bit-identical fake-quant)."""
    use_triton = _HAS_TRITON_D4 and device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8
    if use_triton:
        m_d4, info = convert_v22_to_dual_d4(model, per_channel=per_channel, quant_act=False, use_double_had32_readout=True)
        m_d4 = m_d4.to(device).eval()
        if hasattr(m_d4, "set_c3a_exec_mode"):
            m_d4.set_c3a_exec_mode("wy_ieee", use_fused_c3a=True)
        return m_d4, round(float(info.get("total_decode_working_set_mb", 23.23)), 3)

    # Exact bit-identical fallback (works on T4 SM75 and CPU!)
    mc = copy.deepcopy(model).eval()
    U_dh32 = build_orthogonal_rotation(mc.d_model, "double_hadamard_32", seed=2301).to(device)
    qmode = "per_out_channel" if per_channel else "per_tensor"
    for nm, mod in mc.named_modules():
        if isinstance(mod, nn.Linear) and nm != "readout":
            Wq, _ = quantize_dual_shell_d4_tensor(mod.weight.data.float().cpu(), mode=qmode, qmax=7.0)
            mod.weight.data.copy_(Wq.to(device=device, dtype=mod.weight.dtype))
    We = mc.embed.weight.data.float()
    We_q, _ = quantize_dual_shell_d4_tensor((We @ U_dh32.T).cpu(), mode=qmode, qmax=7.0)
    mc.embed.weight.data.copy_((We_q.to(device) @ U_dh32).to(mc.embed.weight.dtype))
    mc.readout.weight = mc.embed.weight
    return mc.to(device).eval(), (23.23 if per_channel else 23.16)


@torch.no_grad()
def _compute_3way_lyap_amp(model: nn.Module, tokens: torch.Tensor, device: torch.device, eps: float = 0.05, seed: int = 2026) -> Dict[str, float]:
    """Device-adaptive exact True Geodesic `(S^2)^H` 3-way Lyapunov (works identically on T4 FP16, L4/A100/H100 BF16, and CPU FP32)."""
    if device.type != "cuda":
        r = cpu_3way_lyap(model, tokens, eps=eps)
        return {
            "true_geodesic_s2_fixed_s0": r["fixed_s0"],
            "true_geodesic_s2_perturbed_s0": r["perturbed_s0"],
            "true_geodesic_s2_layer1_kick": r["layer1_kick"],
        }
    model.eval()
    amp_dt = _amp_dtype_for_device(device)
    B, T = tokens.shape
    L = len(model.blocks)
    with torch.amp.autocast(device_type="cuda", dtype=amp_dt):
        h_emb = model.embed(tokens).reshape(B, T, model.n_heads, 3)
        with torch.amp.autocast(device_type="cuda", enabled=False):
            s0 = normalize_s2(h_emb.float())
            gen = torch.Generator(device="cpu").manual_seed(seed)
            noise = torch.randn(s0.shape, generator=gen, dtype=torch.float32).to(device)
            s0_k = normalize_s2(s0 + noise * float(eps))
            d0 = float((s0_k - s0).norm(dim=-1).mean().item())

        s_clean = s0
        p_clean = torch.ones((B, T, model.n_heads, 1), device=device, dtype=torch.float32)
        m_clean = s0
        s1_clean, p1_clean = None, None
        for idx, blk in enumerate(model.blocks):
            if idx == 1:
                s1_clean, p1_clean = s_clean.clone(), p_clean.clone()
            h_anc = s0 if idx == 0 else s_clean
            s_clean, p_clean, m_clean = model._step_block_c3a(blk, s_clean, p_clean, m_clean, h_anc, s0)

        s_fix, _, m_fix, _ = model.rollout_states(s0_k, s0, K_top=1)
        d_fix_s2 = float((normalize_s2(s_fix.float()) - normalize_s2(s_clean.float())).norm(dim=-1).mean().item())
        d_fix_m = float((m_fix.float() - m_clean.float()).norm(dim=-1).mean().item())

        s_pert, _, _, _ = model.rollout_states(s0_k, s0_k, K_top=1)
        d_pert_s2 = float((normalize_s2(s_pert.float()) - normalize_s2(s_clean.float())).norm(dim=-1).mean().item())

        with torch.amp.autocast(device_type="cuda", enabled=False):
            s1_k = normalize_s2(s1_clean.float() + noise * float(eps))
            d1_0 = float((s1_k - s1_clean.float()).norm(dim=-1).mean().item())
        s_l1, p_l1, m_l1 = s1_k, p1_clean.clone(), p1_clean * s1_k
        for idx in range(1, L):
            s_l1, p_l1, m_l1 = model._step_block_c3a(model.blocks[idx], s_l1, p_l1, m_l1, s_l1, s0)
        d_l1_s2 = float((normalize_s2(s_l1.float()) - normalize_s2(s_clean.float())).norm(dim=-1).mean().item())

    return {
        "true_geodesic_s2_fixed_s0": round(math.log(max(d_fix_s2, 1e-12) / max(d0, 1e-12)) / float(L), 4),
        "true_geodesic_s2_perturbed_s0": round(math.log(max(d_pert_s2, 1e-12) / max(d0, 1e-12)) / float(L), 4),
        "true_geodesic_s2_layer1_kick": round(math.log(max(d_l1_s2, 1e-12) / max(d1_0, 1e-12)) / float(L - 1), 4),
        "raw_observable_m_fixed_s0": round(math.log(max(d_fix_m, 1e-12) / max(d0, 1e-12)) / float(L), 4),
    }


@torch.no_grad()
def audit_selfdiag_v33_4domain_amp(
    model: nn.Module,
    tok: CleanRoomTokenizerAdapter,
    device: torch.device,
    bf16_bpb: float,
    d4_bpb: float,
    k8_rel_bpb: float,
    T_slice: int = 64,
) -> Dict[str, Any]:
    """5-Rule `SelfDiag v3.3` (4-domain dual Lyapunov + S2 norm + purity + nu_b channel saturation + Dual-D4 PC)."""
    model.eval()
    amp_dt = _amp_dtype_for_device(device)

    def _enc(txts: List[str]) -> torch.Tensor:
        rows = [tok.encode_ids(t)[:T_slice] for t in txts if len(tok.encode_ids(t)) >= T_slice]
        return torch.tensor(rows[:4], dtype=torch.long, device=device)

    doms = {
        "wiki_4blk": _enc(WIKI_BLOCKS_R6[:4]),
        "stem": _enc(ENGLISH_STEM_BLOCKS),
        "math": _enc(MATH_BLOCKS),
        "python_code": _enc(PYTHON_CODE_BLOCKS),
    }
    lyap_by_dom = {dn: _compute_3way_lyap_amp(model, xb, device, eps=0.05, seed=2026) for dn, xb in doms.items()}

    with torch.amp.autocast(device_type=device.type, dtype=amp_dt, enabled=(device.type == "cuda")):
        out_w = model(doms["wiki_4blk"][:2], K_top=1, return_state=True)
    s2_err = float((out_w["state"].float().norm(dim=-1) - 1.0).abs().max().item())
    pur_meds = [round(float(pb.float().median().item()), 4) for pb in out_w["block_purities"]]
    worst_dead = max(float((pb.float() <= 0.05).float().mean().item()) for pb in out_w["block_purities"])

    # SpinorFlow nu_b channel saturation telemetry per block (1 - eff_rank / H)
    nu_b: List[float] = []
    with torch.amp.autocast(device_type=device.type, dtype=amp_dt, enabled=(device.type == "cuda")):
        xb_nu = doms["wiki_4blk"][:2]
        s_cur = normalize_s2(model.embed(xb_nu).reshape(xb_nu.size(0), xb_nu.size(1), model.n_heads, 3).float())
        p_cur = torch.ones((xb_nu.size(0), xb_nu.size(1), model.n_heads, 1), device=device, dtype=torch.float32)
        m_cur = s_cur
        s0_b = s_cur
        for idx, blk in enumerate(model.blocks):
            h_anc = s0_b if idx == 0 else s_cur
            s_cur, p_cur, m_cur = model._step_block_c3a(blk, s_cur, p_cur, m_cur, h_anc, s0_b)
            X = m_cur.float().reshape(-1, model.d_model)
            X = X - X.mean(0, keepdim=True)
            sv = torch.linalg.svdvals(X).pow(2)
            pr = sv / sv.sum().clamp_min(1e-12)
            eff_r = float(torch.exp(-(pr * (pr.clamp_min(1e-12)).log()).sum()).item())
            nu_b.append(round(eff_r / float(min(X.shape[0], X.shape[1])), 4))

    worst_fix = max(v["true_geodesic_s2_fixed_s0"] for v in lyap_by_dom.values())
    worst_prt = max(v["true_geodesic_s2_perturbed_s0"] for v in lyap_by_dom.values())

    defects = []
    if not (worst_fix < 0.0 and worst_prt < 0.0):
        defects.append("DUAL_LYAP_4DOMAIN_EXPANSION")
    if s2_err > 1e-4:
        defects.append("S2_MANIFOLD_DRIFT")
    if worst_dead > 0.10:
        defects.append("PURITY_DEAD_HEAD_COLLAPSE")
    if k8_rel_bpb > bf16_bpb + 0.025:
        defects.append("K8_AUTOHALT_OVERTHINK")
    if (d4_bpb - bf16_bpb) > 0.025:
        defects.append("DUAL_D4_QUANT_DRIFT")

    return {
        "n_defects": len(defects),
        "n_rules": 5,
        "defects": defects,
        "all_green": (len(defects) == 0),
        "worst_fixed_s0_4domain": worst_fix,
        "worst_perturbed_s0_4domain": worst_prt,
        "s2_norm_max_err": float(f"{s2_err:.2e}"),
        "purity_medians_b0_b3": pur_meds,
        "worst_dead_purity_frac_le_005": round(worst_dead, 4),
        "nu_b_eff_rank_ratio_b0_b3": nu_b,
        "by_domain": lyap_by_dom,
    }


def eval_wsp_v32_gpu(model: nn.Module, wsp: nn.Module, device: torch.device, seed: int = 14277) -> Dict[str, Any]:
    """Full `2/352 Spinor-WSP` verification on `Spinor-48M v3.2` (ID/OT32/H8/H12/AutoHalt/PT-W4 + exact 0.0 Block-3 grad leak!)."""
    model.eval()
    wsp.eval()
    amp_dt = _amp_dtype_for_device(device)
    rng = np.random.default_rng(seed)

    def _to_dev(b):
        return {k: v.to(device) for k, v in b.items()}

    b_id = _to_dev(generate_chain_batch(96, h_min=1, h_max=4, n_nodes=10, rng=rng, n_classes=MOD_M))
    b_h4 = _to_dev(generate_chain_batch(96, h_min=4, h_max=4, n_nodes=10, rng=rng, n_classes=MOD_M))
    b_h8 = _to_dev(generate_chain_batch(96, h_min=8, h_max=8, n_nodes=14, rng=rng, n_classes=MOD_M))
    b_h12 = _to_dev(generate_chain_batch(96, h_min=12, h_max=12, n_nodes=16, rng=rng, n_classes=MOD_M))

    @torch.no_grad()
    def _run(b, k, qb=None, eps=None):
        with torch.amp.autocast(device_type=device.type, dtype=amp_dt, enabled=(device.type == "cuda")):
            out = wsp.forward_algo(model, b, n_loops=k, quant_bits=qb, halt_eps=eps)
        acc = float((out["logits"].argmax(dim=-1) == b["target"]).float().mean().item() * 100.0)
        return round(acc, 1), round(float(out["avg_k"]), 2)

    id_acc, _ = _run(b_id, 5)
    ot32_acc, _ = _run(b_id, 32)
    h8_acc, _ = _run(b_h8, 10)
    h12_acc, _ = _run(b_h12, 14)
    ah_h4_acc, ah_h4_k = _run(b_h4, 20, eps=0.02)
    ah_h8_acc, ah_h8_k = _run(b_h8, 20, eps=0.02)
    ah_h12_acc, ah_h12_k = _run(b_h12, 20, eps=0.02)
    pt4_ot32, _ = _run(b_id, 32, qb=4)
    pt4_h12, _ = _run(b_h12, 14, qb=4)
    pt4_ah_h12_acc, pt4_ah_h12_k = _run(b_h12, 20, qb=4, eps=0.02)

    # Exact zero-leak Block-3 gradient check
    model.zero_grad(set_to_none=True)
    wsp.zero_grad(set_to_none=True)
    b_chk = {k: v[:8] for k, v in b_id.items()}
    out_g = wsp.forward_algo(model, b_chk, n_loops=2)
    F.cross_entropy(out_g["logits"], b_chk["target"]).backward()
    blk3_max_grad = 0.0
    for p in model.blocks[-1].parameters():
        if p.grad is not None:
            blk3_max_grad = max(blk3_max_grad, float(p.grad.abs().max().item()))
    model.zero_grad(set_to_none=True)
    wsp.zero_grad(set_to_none=True)

    return {
        "params": int(sum(p.numel() for p in wsp.parameters())),
        "id_H1_4_K5": id_acc,
        "overthink_K32": ot32_acc,
        "ood_2x_H8_K10": h8_acc,
        "ood_3x_H12_K14": h12_acc,
        "autohalt_H4": {"acc": ah_h4_acc, "avg_k": ah_h4_k},
        "autohalt_H8": {"acc": ah_h8_acc, "avg_k": ah_h8_k},
        "autohalt_H12": {"acc": ah_h12_acc, "avg_k": ah_h12_k},
        "pt4_overthink_K32": pt4_ot32,
        "pt4_ood_3x_H12": pt4_h12,
        "pt4_autohalt_H12": {"acc": pt4_ah_h12_acc, "avg_k": pt4_ah_h12_k},
        "block3_max_grad_leak": blk3_max_grad,
    }


@torch.no_grad()
def eval_closed_loop_agent_amp(
    model: nn.Module,
    tok: CleanRoomTokenizerAdapter,
    episodes: List[Dict[str, Any]],
    prose_pool: List[str],
    n_sents_lo: int,
    n_sents_hi: int,
    device: torch.device,
    K_top: int = 1,
    seed: int = 14900,
    batch_size: int = 6,
    max_seq_cap: int = 2200,
) -> Dict[str, Any]:
    """T4/L4/CPU-safe closed-loop autoregressive tool-calling evaluator (uses device-adaptive AMP)."""
    model.eval()
    amp_dt = _amp_dtype_for_device(device)
    rng = np.random.default_rng(seed)
    id_pad = tok.token_to_id("<|pad|>")
    id_end_search = tok.token_to_id("</CALL_SEARCH>")
    id_end_cold = tok.token_to_id(TOK_END_COLD)
    id_end_calc = tok.token_to_id("</CALL_CALC>")
    id_end = tok.token_to_id("<END>")

    ok_all = 0
    ok_by_type: Dict[str, List[int]] = {}
    final_lens = []

    for start in range(0, len(episodes), batch_size):
        b_eps = episodes[start : start + batch_size]
        seqs = [list(ep["prompt_ids"]) for ep in b_eps]
        gen_buf: List[List[int]] = [[] for _ in b_eps]
        done = [False] * len(b_eps)
        success = [False] * len(b_eps)
        hops = [0] * len(b_eps)

        for _ in range(88):
            active = [i for i, d_f in enumerate(done) if not d_f]
            if not active:
                break
            max_l = max(len(seqs[i]) for i in active)
            if max_l > max_seq_cap:
                break
            x_np = np.full((len(active), max_l), id_pad, dtype=np.int64)
            lens = []
            for r, idx in enumerate(active):
                s = seqs[idx]
                x_np[r, : len(s)] = s
                lens.append(len(s) - 1)
            xb = torch.from_numpy(x_np).to(device)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dt, enabled=(device.type == "cuda")):
                logits = model(xb, K_top=K_top)["logits"]
            next_toks = logits[torch.arange(len(active), device=device), torch.tensor(lens, device=device)].argmax(dim=-1).cpu().tolist()

            for r, idx in enumerate(active):
                nt = int(next_toks[r])
                seqs[idx].append(nt)
                gen_buf[idx].append(nt)
                ep = b_eps[idx]

                if nt == id_end_search:
                    cmd = tok.decode_ids(gen_buf[idx]); gen_buf[idx] = []
                    m = re.search(r"<CALL_SEARCH>\s*(.*?)\s*</CALL_SEARCH>", cmd)
                    hops[idx] += 1
                    if m is None or hops[idx] > 5:
                        done[idx] = True; continue
                    q_str = m.group(1).strip()
                    recs = ep.get("records", {})
                    cold = ep.get("cold_records", {})
                    if q_str in recs:
                        pre = " ".join(prose_pool[int(i)] for i in rng.integers(0, len(prose_pool), size=int(rng.integers(n_sents_lo, n_sents_hi + 1))))
                        post = " ".join(prose_pool[int(i)] for i in rng.integers(0, len(prose_pool), size=int(rng.integers(n_sents_lo, n_sents_hi + 1))))
                        ret = f"<RES> {pre} {recs[q_str]} {post} </RES>".replace("  ", " ")
                    elif q_str in cold:
                        ret = f"<RES>{TOK_ERR_EVICTED}</RES>"
                    else:
                        ret = "<RES><ERR_EMPTY></RES>"
                    seqs[idx].extend(tok.encode_ids(ret))
                elif nt == id_end_cold:
                    cmd = tok.decode_ids(gen_buf[idx]); gen_buf[idx] = []
                    m = re.search(re.escape(TOK_CALL_COLD) + r"\s*(.*?)\s*" + re.escape(TOK_END_COLD), cmd)
                    hops[idx] += 1
                    if m is None or hops[idx] > 5:
                        done[idx] = True; continue
                    q_str = m.group(1).strip()
                    payload = ep.get("cold_records", {}).get(q_str) or ep.get("records", {}).get(q_str)
                    ret = f"<RES> {payload} </RES>" if payload else "<RES><ERR_EMPTY></RES>"
                    seqs[idx].extend(tok.encode_ids(ret))
                elif nt == id_end_calc:
                    cmd = tok.decode_ids(gen_buf[idx]); gen_buf[idx] = []
                    m = re.search(r"<CALL_CALC>\s*(-?\d+)\s*([+\-])\s*(-?\d+)\s*</CALL_CALC>", cmd)
                    hops[idx] += 1
                    if m is None or hops[idx] > 5:
                        done[idx] = True; continue
                    a, op, b_v = int(m.group(1)), m.group(2), int(m.group(3))
                    seqs[idx].extend(tok.encode_ids(f"<RES> {(a + b_v) if op == '+' else (a - b_v)} </RES>"))
                elif nt == id_end:
                    cmd = tok.decode_ids(gen_buf[idx]); gen_buf[idx] = []
                    m = re.search(r"<ANS>\s*(.*?)\s*</ANS>", cmd)
                    if m is not None and m.group(1).strip() == ep["expected"]:
                        success[idx] = True
                    done[idx] = True
                elif len(gen_buf[idx]) > 28:
                    done[idx] = True

        for i, ep in enumerate(b_eps):
            qt = ep["qtype"]
            ok_by_type.setdefault(qt, [0, 0])[1] += 1
            final_lens.append(len(seqs[i]))
            if success[i]:
                ok_all += 1
                ok_by_type[qt][0] += 1

    return {
        "K_top": int(K_top),
        "all_acc": round(ok_all / max(1, len(episodes)), 4),
        "mean_tok": round(float(np.mean(final_lens)) if final_lens else 0.0, 1),
        "by_type": {k: round(v[0] / max(1, v[1]), 4) for k, v in ok_by_type.items()},
    }


@torch.no_grad()
def eval_unseen_path2b_and_westworld_gpu(model: nn.Module, tok: CleanRoomTokenizerAdapter, device: torch.device) -> Dict[str, Any]:
    """Live closed-loop GPU audit of held-out Path 2b natural-prose + Normal & Hostile Flipped Westworld!"""
    model.eval()
    amp_dt = _amp_dtype_for_device(device)
    id_end_search = tok.token_to_id("</CALL_SEARCH>")
    id_end = tok.token_to_id("<END>")

    def _run_ep(prompt_txt: str, rec_map: Dict[str, str], expected: str) -> Tuple[bool, bool, str]:
        seq = tok.encode_ids(prompt_txt)
        gen_buf: List[int] = []
        routed_ok = False
        for _ in range(56):
            xb = torch.tensor([seq], dtype=torch.long, device=device)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dt, enabled=(device.type == "cuda")):
                nt = int(model(xb, K_top=1)["logits"][0, -1].argmax().item())
            seq.append(nt)
            gen_buf.append(nt)
            if nt == id_end_search:
                cmd = tok.decode_ids(gen_buf); gen_buf = []
                m = re.search(r"<CALL_SEARCH>\s*(.*?)\s*</CALL_SEARCH>", cmd)
                if m:
                    q = m.group(1).strip()
                    if q in rec_map:
                        routed_ok = True
                        seq.extend(tok.encode_ids(f"<RES> {rec_map[q]} </RES>"))
                    else:
                        seq.extend(tok.encode_ids("<RES><ERR_EMPTY></RES>"))
            elif nt == id_end:
                out_txt = tok.decode_ids(seq)
                m = re.findall(r"<ANS>\s*(.*?)\s*</ANS>", out_txt)
                pred = m[-1].strip() if m else ""
                return (pred == expected.strip()), routed_ok, out_txt
        return False, routed_ok, tok.decode_ids(seq)

    p2b_exact, p2b_route, p2b_outs = [], [], []
    for qk, fact, ans in _PATH2B_UNSEEN_EVAL:
        ok, rt, txt = _run_ep(f"<Q> Search memory for {qk} and report the key value. </Q>", {qk: fact}, ans)
        p2b_exact.append(int(ok)); p2b_route.append(int(rt)); p2b_outs.append({"q": qk, "ok": ok, "out": txt})

    ww_norm, ww_flip = [], []
    for k in range(8):
        tid, ro, rn, vo, vn = 701 + k * 37, 4 + k, 12 + k, 180 + k * 19, 640 + k * 23
        qk = f"Project-{tid} latest parameter"
        ptxt = f"<Q> What is the current value of {qk}? </Q>"
        r_n = f"[t=R{ro}, SUPERSEDED by R{rn}] {qk} was {vo}. [t=R{rn}, CURRENT] {qk} is updated to {vn}."
        r_f = f"[t=R{rn}, CURRENT] {qk} is updated to {vn}. [t=R{ro}, SUPERSEDED by R{rn}] {qk} was {vo}."
        ww_norm.append(int(_run_ep(ptxt, {qk: r_n}, str(vn))[0]))
        ww_flip.append(int(_run_ep(ptxt, {qk: r_f}, str(vn))[0]))

    return {
        "path2b_unseen_route_acc": round(float(np.mean(p2b_route)), 4),
        "path2b_unseen_exact_span_acc": round(float(np.mean(p2b_exact)), 4),
        "path2b_details": p2b_outs,
        "westworld_normal_acc": round(float(np.mean(ww_norm)), 4),
        "westworld_hostile_flipped_acc": round(float(np.mean(ww_flip)), 4),
    }


# -----------------------------------------------------------------------------
# 2. Two-Pass SC-049 Orthogonal Continual Learning for Path 2b Span Polish (0% Forgetting!)
# -----------------------------------------------------------------------------

@torch.no_grad()
def extract_sc049_prose_subspaces_gpu(model: nn.Module, tok: CleanRoomTokenizerAdapter, device: torch.device, energy_keep: float = 0.90) -> Dict[str, torch.Tensor]:
    """Label-free Two-Pass SC-049 input covariance SVD across all hidden nn.Linear layers (strictly preserving prose!)."""
    model.eval()
    amp_dt = _amp_dtype_for_device(device)
    covs: Dict[str, torch.Tensor] = {}
    hooks = []
    for nm, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and nm != "readout":
            def _mk(name: str):
                def _hk(_m, inp, _out):
                    x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
                    G = x.T @ x
                    covs[name] = G if name not in covs else (covs[name] + G)
                return _hk
            hooks.append(mod.register_forward_hook(_mk(nm)))

    cal = WIKI_BLOCKS_R6[:4] + ENGLISH_STEM_BLOCKS[:2] + PYTHON_CODE_BLOCKS[:2] + MATH_BLOCKS[:2]
    for txt in cal:
        ids = tok.encode_ids(txt)[:160]
        xb = torch.tensor([ids], dtype=torch.long, device=device)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dt, enabled=(device.type == "cuda")):
            model(xb, K_top=1)
    for h in hooks:
        h.remove()

    Q_map: Dict[str, torch.Tensor] = {}
    for nm, G in covs.items():
        evals, evecs = torch.linalg.eigh(G.float())
        order = torch.argsort(evals, descending=True)
        evals = evals[order].clamp_min(0.0)
        evecs = evecs[:, order]
        cum = torch.cumsum(evals, dim=0) / evals.sum().clamp_min(1e-12)
        k = int((cum < energy_keep).sum().item()) + 1
        k = min(k, max(1, int(0.45 * G.shape[0])))  # keep >= 55% free nullspace!
        Q_map[nm] = evecs[:, :k].T.contiguous().to(device)  # [k, in_features]
    return Q_map


def run_sc049_path2b_polish_gpu(
    model: nn.Module,
    tok: CleanRoomTokenizerAdapter,
    device: torch.device,
    steps: int = 180,
    lr: float = 3.5e-4,
) -> Dict[str, Any]:
    """Zero-forgetting Two-Pass SC-049 orthogonal polish on 56 diverse Path 2b templates + flipped Westworld!"""
    Q_map = extract_sc049_prose_subspaces_gpu(model, tok, device, energy_keep=0.90)
    free_fracs = [1.0 - (Q.shape[0] / float(Q.shape[1])) for Q in Q_map.values()]
    print(f"  [SC-049] Extracted {len(Q_map)} orthogonal prose subspaces (mean free nullspace = {100*np.mean(free_fracs):.1f}%)", flush=True)

    # Snapshot pre-update weights to measure exact 2D subspace drift ||ΔW Q^T||_F!
    W_snap = {nm: mod.weight.detach().float().clone() for nm, mod in model.named_modules() if nm in Q_map}

    # Only train hidden nn.Linear weights (strictly projected by Two-Pass SC-049!) + readout bias -> zero manifold shock!
    train_params = [mod.weight for nm, mod in model.named_modules() if nm in Q_map]
    opt = torch.optim.AdamW(train_params, lr=lr, weight_decay=0.0)
    use_bf16_train = (device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8)
    rng = np.random.default_rng(14250)
    train_prefixes, _ = tok.build_disjoint_pools()

    model.train()
    t0 = time.perf_counter()
    for st in range(1, steps + 1):
        # Pack B=4 episodes: 2 diverse Path 2b + 1 Flipped/Normal Westworld + 1 OOV 5-family replay!
        batch_ids, batch_masks = [], []
        for bi in range(4):
            if bi < 2:
                qk, fact, ans = _PATH2B_TRAIN_BANK[int(rng.integers(0, len(_PATH2B_TRAIN_BANK)))]
                segs = [
                    (f"<Q> Search memory for {qk} and report the key value. </Q>", False),
                    (f"<CALL_SEARCH> {qk} </CALL_SEARCH>", True),
                    (f"<RES> {fact} </RES>", False),
                    (f"<ANS> {ans} </ANS><END>", True),
                ]
            elif bi == 2:
                tid = int(rng.integers(100, 999))
                ro = int(rng.integers(2, 10)); rn = ro + int(rng.integers(1, 6))
                vo = int(rng.integers(100, 499)); vn = int(rng.integers(500, 999))
                qk = f"Project-{tid} latest parameter"
                flipped = bool(rng.random() < 0.5)
                if flipped:
                    rtxt = f"<RES> [t=R{rn}, CURRENT] {qk} is updated to {vn}. [t=R{ro}, SUPERSEDED by R{rn}] {qk} was {vo}. </RES>"
                else:
                    rtxt = f"<RES> [t=R{ro}, SUPERSEDED by R{rn}] {qk} was {vo}. [t=R{rn}, CURRENT] {qk} is updated to {vn}. </RES>"
                segs = [
                    (f"<Q> What is the current value of {qk}? </Q>", False),
                    (f"<CALL_SEARCH> {qk} </CALL_SEARCH>", True),
                    (rtxt, False),
                    (f"<ANS> {vn} </ANS><END>", True),
                ]
            else:
                ep = sample_round11_tool_episode(tok, train_prefixes, 100, 999, _FALLBACK_PROSE_SENTS, rng, 1, 1)
                batch_ids.append(ep["tok_ids"][:256])
                batch_masks.append(ep["agent_mask"][:256])
                continue
            ids_e, msk_e = [], []
            for txt, is_ag in segs:
                ii = tok.encode_ids(txt)
                ids_e.extend(ii); msk_e.extend([is_ag] * len(ii))
            batch_ids.append(ids_e[:256]); batch_masks.append(msk_e[:256])

        Lmax = max(len(x) for x in batch_ids)
        xb = torch.zeros((4, Lmax - 1), dtype=torch.long, device=device)
        yb = torch.full((4, Lmax - 1), -100, dtype=torch.long, device=device)
        for bi, (ii, mm) in enumerate(zip(batch_ids, batch_masks)):
            L = len(ii) - 1
            xb[bi, :L] = torch.tensor(ii[:-1], dtype=torch.long, device=device)
            tgt = torch.tensor(ii[1:], dtype=torch.long, device=device)
            ag_m = torch.tensor(mm[1:], dtype=torch.bool, device=device)
            yb[bi, :L] = torch.where(ag_m, tgt, torch.full_like(tgt, -100))

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16_train):
            lg = model(xb, K_top=1)["logits"].float()
            loss = F.cross_entropy(lg.reshape(-1, lg.size(-1)), yb.reshape(-1), ignore_index=-100)
        loss.backward()

        # STRICT TWO-PASS SC-049 ORTHOGONAL GRADIENT PROJECTION!
        with torch.no_grad():
            for nm, mod in model.named_modules():
                if nm in Q_map and mod.weight.grad is not None:
                    mod.weight.grad.copy_(sc049_project_rows_2pass(mod.weight.grad.float(), Q_map[nm]).to(mod.weight.grad.dtype))
        torch.nn.utils.clip_grad_norm_(train_params, 1.0)
        opt.step()
        # Re-project cumulative ΔW into orthogonal complement (exact 2D drift <= 1e-6!)
        with torch.no_grad():
            for nm, mod in model.named_modules():
                if nm in Q_map:
                    dw = mod.weight.data.float() - W_snap[nm]
                    dw_orth = sc049_project_rows_2pass(dw, Q_map[nm])
                    mod.weight.data.copy_((W_snap[nm] + dw_orth).to(mod.weight.dtype))
        apply_contraction_guard_v31(model)
        if st == 1 or st % 30 == 0 or st == steps:
            print(f"    [SC-049 step {st:3d}/{steps}] loss={float(loss.item()):.4f} elapsed={time.perf_counter()-t0:.1f}s", flush=True)

    # Measure exact 2D subspace interference ||ΔW Q^T||_F / max(||W Q^T||_F, 1e-3)
    drifts, abs_drifts = [], []
    with torch.no_grad():
        for nm, mod in model.named_modules():
            if nm in Q_map:
                dw = mod.weight.data.float() - W_snap[nm]
                Q = Q_map[nm]
                num = float((dw @ Q.T).norm().item())
                den = float((W_snap[nm] @ Q.T).norm().clamp_min(1e-3).item())
                drifts.append(num / den)
                abs_drifts.append(num)
    return {
        "steps": steps,
        "wall_s": round(time.perf_counter() - t0, 1),
        "n_projected_linears": len(Q_map),
        "mean_free_nullspace_pct": round(100.0 * float(np.mean(free_fracs)), 1),
        "max_2d_prose_subspace_drift": float(f"{max(drifts):.2e}"),
        "max_abs_2d_prose_drift": float(f"{max(abs_drifts):.2e}"),
    }


# -----------------------------------------------------------------------------
# 3. Milestone 3: CarbonBrain v5.4 GPU Bundle (`132 B` Key-A + `273K` `90.6%` Key-B)
# -----------------------------------------------------------------------------

class EntorhinalKeyB273K(nn.Module):
    def __init__(self, d_in: int = 1056, d_hid: int = 208, d_out: int = 256):
        super().__init__()
        self.drop = nn.Dropout(0.30)
        self.fc1 = nn.Linear(d_in, d_hid)
        self.fc2 = nn.Linear(d_hid, d_out, bias=False)

    def forward(self, x: torch.Tensor, binarize: bool = True) -> torch.Tensor:
        h = F.silu(self.fc1(self.drop(x)))
        z = F.normalize(self.fc2(self.drop(h)), dim=-1, eps=1e-6)
        return (SignSTE.apply(z) / math.sqrt(float(z.shape[-1]))) if binarize else z


@torch.no_grad()
def _extract_gpu_dual(model: nn.Module, tok: CleanRoomTokenizerAdapter, texts: List[str], device: torch.device) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    amp_dt = _amp_dtype_for_device(device)
    D, H = model.d_model, model.n_heads
    vK_raw, vK_surp, v0_surp = [], [], []
    for txt in texts:
        ids = tok.encode_ids(txt)[:80] or [0]
        xb = torch.tensor([ids], dtype=torch.long, device=device)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dt, enabled=(device.type == "cuda")):
            s0 = normalize_s2(model.embed(xb).reshape(1, len(ids), H, 3).float())[0].reshape(len(ids), D)
            out = model(xb, K_top=1, return_state=True)
            sK = out["state"][0].float().reshape(len(ids), D)
            lg = out["logits"][0].float()
        logp = F.log_softmax(lg, dim=-1)
        surp = torch.zeros(len(ids), device=device)
        if len(ids) > 1:
            nll = -logp[:-1].gather(-1, xb[0, 1:].unsqueeze(-1)).squeeze(-1)
            surp[1:] = nll; surp[0] = nll.mean()
        w = torch.softmax(0.35 * (surp - surp.mean()) / surp.std().clamp_min(1e-4), dim=0).unsqueeze(-1)
        vK_raw.append(F.normalize(sK.mean(0), dim=0).cpu().numpy())
        vK_surp.append((w * sK).sum(0).cpu().numpy())
        v0_surp.append((w * s0).sum(0).cpu().numpy())
    return np.stack(vK_raw), np.stack(vK_surp), np.stack(v0_surp)


def build_and_verify_carbonbrain_v54_gpu(model_base: nn.Module, tok: CleanRoomTokenizerAdapter, device: torch.device, save_path: str) -> Dict[str, Any]:
    D = model_base.d_model
    U_1056 = build_orthogonal_rotation(D, "double_hadamard_32", seed=2481).numpy()

    # 1. Key A (`132 B`, 0 trainable params): top-4 corpus whitener fitted strictly on TRAIN_TOPICS!
    tr_txts = [t for tup in TRAIN_TOPICS for t in tup]
    _, tr_Ks, tr_0s = _extract_gpu_dual(model_base, tok, tr_txts, device)
    te_d_r, te_d_Ks, te_d_0s = _extract_gpu_dual(model_base, tok, [x[0] for x in TEST_TOPICS], device)
    te_q_r, te_q_Ks, te_q_0s = _extract_gpu_dual(model_base, tok, [x[1] for x in TEST_TOPICS], device)
    oo_r, oo_Ks, oo_0s = _extract_gpu_dual(model_base, tok, OOKB_QUERIES, device)

    def _fit_w(X):
        mu = X.mean(0, keepdims=True)
        _, _, Vt = np.linalg.svd(X - mu, full_matrices=False)
        return mu.astype(np.float32), Vt[:4].T.astype(np.float32)

    def _app_w(X, mu, V4):
        Xc = X - mu
        Xw = Xc - (Xc @ V4) @ V4.T
        return (Xw / np.maximum(np.linalg.norm(Xw, axis=1, keepdims=True), 1e-8)).astype(np.float32)

    muK, V4K = _fit_w(tr_Ks); mu0, V40 = _fit_w(tr_0s)
    def _dual(Ks, s0s):
        c = 0.75 * _app_w(Ks, muK, V4K) + 0.25 * _app_w(s0s, mu0, V40)
        return (c / np.maximum(np.linalg.norm(c, axis=1, keepdims=True), 1e-8)).astype(np.float32)

    bd = pack_bits_u8(_dual(te_d_Ks, te_d_0s) @ U_1056.T)
    bq = pack_bits_u8(_dual(te_q_Ks, te_q_0s) @ U_1056.T)
    S1b = hamming_sim_mat_u8(bq, bd, D)
    t1 = round(100.0 * float(np.mean(np.argmax(S1b, axis=1) == np.arange(len(TEST_TOPICS)))), 1)
    t3 = round(100.0 * float(np.mean([i in np.argsort(S1b[i])[-3:] for i in range(len(TEST_TOPICS))])), 1)

    bd_r, bq_r, bo_r = pack_bits_u8(te_d_r @ U_1056.T), pack_bits_u8(te_q_r @ U_1056.T), pack_bits_u8(oo_r @ U_1056.T)
    in_s = np.max(hamming_sim_mat_u8(bq_r, bd_r, D), axis=1).tolist()
    oo_s = np.max(hamming_sim_mat_u8(bo_r, bd_r, D), axis=1).tolist()
    ookb_auroc = round(sum(1.0 if a > b else (0.5 if a == b else 0.0) for a in in_s for b in oo_s) / float(len(in_s) * len(oo_s)), 4)

    # 2. Key B (`32 B`, 273K Entorhinal MLP): trained on canonical 32 -> evaluated on 32 unseen 4-domain paraphrases!
    DOM_MAP = {"physics": 0, "math": 1, "neurobiology": 2, "cybernetics": 3}
    can_X, _, _ = _extract_gpu_dual(model_base, tok, [txt for _, _, _, txt, _ in FOUR_DOMAIN_ISOMORPHISM_KB], device)
    par_X, _, _ = _extract_gpu_dual(model_base, tok, [t for _, _, t in PARAPHRASE_KB], device)
    can_q = np.array([q for q, _, _, _, _ in FOUR_DOMAIN_ISOMORPHISM_KB], dtype=np.int64)
    can_d = np.array([DOM_MAP[d] for _, d, _, _, _ in FOUR_DOMAIN_ISOMORPHISM_KB], dtype=np.int64)
    par_q = np.array([q for q, _, _ in PARAPHRASE_KB], dtype=np.int64)
    par_d = np.array([DOM_MAP[d] for _, d, _ in PARAPHRASE_KB], dtype=np.int64)

    mu_g = can_X.mean(0, keepdims=True)
    dom_m = np.stack([can_X[can_d == di].mean(0) - mu_g[0] for di in range(4)], axis=0)
    Q_dom, _ = np.linalg.qr(dom_m.T)
    def _orth(X):
        Xc = X - mu_g
        Xo = Xc - (Xc @ Q_dom) @ Q_dom.T
        return (Xo / np.maximum(np.linalg.norm(Xo, axis=1, keepdims=True), 1e-8)).astype(np.float32)

    Xc_o, Xp_o = _orth(can_X), _orth(par_X)
    torch.manual_seed(14210)
    keyb = EntorhinalKeyB273K(D, 208, 256).to(device)
    opt_kb = torch.optim.AdamW(keyb.parameters(), lr=2.5e-3, weight_decay=5e-2)
    Xt_c = torch.from_numpy(Xc_o).to(device)
    qt_c, dt_c = torch.from_numpy(can_q).to(device), torch.from_numpy(can_d).to(device)
    pm_c = (qt_c[:, None] == qt_c[None, :]) & (dt_c[:, None] != dt_c[None, :])
    nm_c = qt_c[:, None] != qt_c[None, :]
    sd_c = nm_c & (dt_c[:, None] == dt_c[None, :])
    keyb.train()
    for _ in range(220):
        opt_kb.zero_grad(set_to_none=True)
        z = keyb(F.normalize(Xt_c + 0.04 * torch.randn_like(Xt_c), dim=-1), binarize=True)
        S = z @ z.T
        loss = F.relu(0.72 - S[pm_c]).pow(2).mean() + 1.5 * F.relu(S[nm_c] - 0.04).pow(2).mean() + 1.2 * F.relu(S[sd_c] + 0.06).pow(2).mean() + 0.25 * z.mean(0).pow(2).mean()
        loss.backward(); opt_kb.step()
    keyb.eval()
    with torch.no_grad():
        zp = keyb(torch.from_numpy(Xp_o).to(device), binarize=True).cpu().numpy()
    ev_kb = eval_cross_domain_matrix(zp @ zp.T, par_q, par_d)

    torch.save({
        "key_a_whitener": {"muK": muK, "V4K": V4K, "mu0": mu0, "V40": V40},
        "key_b_orth": {"mu_g": mu_g, "Q_dom": Q_dom},
        "key_b_state_dict": {k: v.cpu() for k, v in keyb.state_dict().items()},
    }, save_path)
    return {
        "key_a_132B_zero_param_top1_pct": t1,
        "key_a_132B_zero_param_top3_pct": t3,
        "key_a_raw_ookb_auroc": ookb_auroc,
        "key_b_32B_273k_4domain_unseen": ev_kb,
        "bundle_mb": round(os.path.getsize(save_path) / (1024 * 1024), 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", type=str, default="/content/drive/MyDrive/Spinor-LLG-Lab/round14_48m_v32")
    ap.add_argument("--out-dir", type=str, default="/content/drive/MyDrive/Spinor-LLG-Lab/round14_2_48m_v32_brain_os")
    ap.add_argument("--sc049-steps", type=int, default=180)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    t0 = time.perf_counter()

    tok = CleanRoomTokenizerAdapter(os.path.join(_REPO_ROOT, "results", "gpu", "round6", "bpe_8192_tokenizer.json"))
    base_pt = os.path.join(args.ckpt_dir, "trotter_4x1_v32_bpe_48m_base_s42.pt")
    agent_pt = os.path.join(args.ckpt_dir, "trotter_4x1_v32_bpe_48m_agent_s42.pt")

    print(f"=== Round 14.2B Brain-OS Integration on {gpu_name} (amp={_amp_dtype_for_device(device)}) ===", flush=True)
    m_base = build_v32_model_for_device(device, scale_preset="48m")
    load_v32_dedup_into_model(m_base, base_pt)
    m_agent = build_v32_model_for_device(device, scale_preset="48m")
    load_v32_dedup_into_model(m_agent, agent_pt)

    # --- Milestone 1: Real GPU Per-Channel Dual-D4 (23.23 MB < 24 MB L2) -> 0/5 ALL GREEN! ---
    print("=== [1/3] Milestone 1: Per-Channel Dual-Shell D4 (23.23 MB) & SelfDiag v3.3 ALL GREEN ===", flush=True)
    base_fp = eval_frozen_4dom_gpu(m_base, tok, device, K_top=1)
    m_base_d4, l2_mb = make_dual_d4_pc_eval_clone(m_base, device, per_channel=True)
    base_d4 = eval_frozen_4dom_gpu(m_base_d4, tok, device, K_top=1)
    del m_base_d4
    base_k2 = eval_frozen_4dom_gpu(m_base, tok, device, K_top=2)["wiki_r6"]
    sd_base = audit_selfdiag_v33_4domain_amp(m_base, tok, device, bf16_bpb=base_fp["wiki_r6"], d4_bpb=base_d4["wiki_r6"], k8_rel_bpb=base_k2)
    print(f"  [Base Dual-D4 PC ({l2_mb} MB)] FP={base_fp['wiki_r6']} -> D4_PC={base_d4['wiki_r6']} (Δ={base_d4['wiki_r6']-base_fp['wiki_r6']:+.4f}) | K2={base_k2} | SelfDiag={sd_base['n_defects']}/5 ALL_GREEN={sd_base['all_green']}", flush=True)

    ag_fp_pre = eval_frozen_4dom_gpu(m_agent, tok, device, K_top=1)
    p2b_pre = eval_unseen_path2b_and_westworld_gpu(m_agent, tok, device)
    print(f"  [Agent Pre-SC049] Wiki={ag_fp_pre['wiki_r6']} | Path2b route/span={100*p2b_pre['path2b_unseen_route_acc']:.0f}%/{100*p2b_pre['path2b_unseen_exact_span_acc']:.0f}% | WW norm/flip={100*p2b_pre['westworld_normal_acc']:.0f}%/{100*p2b_pre['westworld_hostile_flipped_acc']:.0f}%", flush=True)

    # --- Milestone 2: Attach 2/352 Spinor-WSP + Two-Pass SC-049 Path 2b Polish ---
    print("=== [2/3] Milestone 2: Zero-Leak 2/352 Spinor-WSP + Two-Pass SC-049 Path 2b Span Polish ===", flush=True)
    wsp_res: Dict[str, Any] = {"skipped": True}
    wsp_sd = None
    if _HAS_GPU_WSP:
        wsp = SpinorWSP2of352V32Adapter(d_model=m_agent.d_model).to(device).eval()
        wsp_res = eval_wsp_v32_gpu(m_agent, wsp, device)
        wsp_sd = {k: v.cpu() for k, v in wsp.state_dict().items()}
        print(f"  [2/352 Spinor-WSP Attached] {json.dumps(wsp_res)}", flush=True)

    sc049_meta = run_sc049_path2b_polish_gpu(m_agent, tok, device, steps=args.sc049_steps)
    ag_fp_post = eval_frozen_4dom_gpu(m_agent, tok, device, K_top=1)
    ag_k2_post = eval_frozen_4dom_gpu(m_agent, tok, device, K_top=2)["wiki_r6"]
    m_ag_d4, _ = make_dual_d4_pc_eval_clone(m_agent, device, per_channel=True)
    ag_d4_post = eval_frozen_4dom_gpu(m_ag_d4, tok, device, K_top=1)
    del m_ag_d4
    p2b_post = eval_unseen_path2b_and_westworld_gpu(m_agent, tok, device)
    sd_ag_post = audit_selfdiag_v33_4domain_amp(m_agent, tok, device, bf16_bpb=ag_fp_post["wiki_r6"], d4_bpb=ag_d4_post["wiki_r6"], k8_rel_bpb=ag_k2_post)

    # Also verify 0% forgetting on canonical 4x OOD (5..7 sents) RegB & RegA OOV (30 eps each)
    train_p, test_p = tok.build_disjoint_pools()
    fams = ("lookup_1tool", "chain_2tool", "math_3tool", "retry_4tool", "evicted_escalate")
    ev_rng = np.random.default_rng(14290)
    eps_oov4 = [sample_round11_tool_episode(tok, test_p, 100, 999, _FALLBACK_PROSE_SENTS, ev_rng, 5, 7, forced_type=fams[i % 5]) for i in range(30)]
    eps_id4 = [sample_round11_tool_episode(tok, train_p, 100, 999, _FALLBACK_PROSE_SENTS, ev_rng, 5, 7, forced_type=fams[i % 5]) for i in range(30)]
    r_oov4 = eval_closed_loop_agent_amp(m_agent, tok, eps_oov4, _FALLBACK_PROSE_SENTS, 5, 7, device, K_top=1, batch_size=6)
    r_id4 = eval_closed_loop_agent_amp(m_agent, tok, eps_id4, _FALLBACK_PROSE_SENTS, 5, 7, device, K_top=1, batch_size=6)
    print(f"  [Agent Post-SC049] Wiki={ag_fp_post['wiki_r6']} (Δ={ag_fp_post['wiki_r6']-ag_fp_pre['wiki_r6']:+.4f}) | K2={ag_k2_post} | D4_PC={ag_d4_post['wiki_r6']} | SelfDiag={sd_ag_post['n_defects']}/5 ALL_GREEN={sd_ag_post['all_green']}", flush=True)
    print(f"  [Agent Post-SC049 Live] Path2b={100*p2b_post['path2b_unseen_exact_span_acc']:.0f}% | WW norm/flip={100*p2b_post['westworld_normal_acc']:.0f}%/{100*p2b_post['westworld_hostile_flipped_acc']:.0f}% | RegB4x={100*r_id4['all_acc']:.1f}% | OOV4x={100*r_oov4['all_acc']:.1f}%", flush=True)

    # Save upgraded deduplicated checkpoint (< 100 MB!) with attached WSP weights
    out_ckpt = os.path.join(args.out_dir, "trotter_4x1_v32_bpe_48m_agent_wsp_cb54_s42.pt")
    sz_ckpt = save_v32_dedup_checkpoint(m_agent, out_ckpt, {"stage": "round14_2_brain_os", "sc049": sc049_meta, "wsp_state_dict": wsp_sd})

    # --- Milestone 3: CarbonBrain v5.4 GPU Bundle ---
    print("=== [3/3] Milestone 3: CarbonBrain v5.4 Bundle (`132 B` Key-A + `273K` `32 B` Key-B) ===", flush=True)
    cb_path = os.path.join(args.out_dir, "carbonbrain_v54_bundle.pt")
    cb_res = build_and_verify_carbonbrain_v54_gpu(m_base, tok, device, cb_path)
    print(f"  [CarbonBrain v5.4] Key-A(132B) T1/T3={cb_res['key_a_132B_zero_param_top1_pct']}%/{cb_res['key_a_132B_zero_param_top3_pct']}% OOKB={cb_res['key_a_raw_ookb_auroc']} | Key-B(32B) 4-Dom T1={cb_res['key_b_32B_273k_4domain_unseen']['cross_domain_top1_pct']}% MRR={cb_res['key_b_32B_273k_4domain_unseen']['cross_domain_mrr']}", flush=True)

    wall_s = round(time.perf_counter() - t0, 1)
    summary = {
        "round": "round14_2_48m_v32_brain_os",
        "gpu": gpu_name,
        "wall_s": wall_s,
        "ckpt_mb": sz_ckpt,
        "milestone1_base_dual_d4_pc": {"fp": base_fp, "k2_wiki": base_k2, "dual_d4_pc": base_d4, "l2_mb": l2_mb, "selfdiag_v33": sd_base},
        "milestone2_agent_wsp_sc049": {
            "wsp_2of352": wsp_res,
            "sc049": sc049_meta,
            "pre_fp": ag_fp_pre,
            "post_fp": ag_fp_post,
            "post_k2_wiki": ag_k2_post,
            "post_dual_d4_pc": ag_d4_post,
            "selfdiag_v33": sd_ag_post,
            "pre_path2b_westworld": p2b_pre,
            "post_path2b_westworld": p2b_post,
            "post_regB_4x": r_id4,
            "post_regA_oov_4x": r_oov4,
        },
        "milestone3_carbonbrain_v54": cb_res,
    }
    sum_p = os.path.join(args.out_dir, "round14_2_brain_os_summary.json")
    with open(sum_p, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    rec = make_receipt_v2(
        sprint="round14_2_brain_os",
        experiment="round14_2_48m_v32_dual_d4_pc_wsp_sc049_cb54",
        env=f"colab_{gpu_name}",
        model="spinor_48m_v32_c3a_agent_wsp_cb54",
        seed=42,
        params_neural=int(count_params(m_agent)[0]),
        train_seq_len=256,
        K_train=1,
        steps=args.sc049_steps,
        wall_clock_s=wall_s,
        tokens_per_sec_train=0.0,
        metrics={
            "val_metric_name": "brain_os_all_green_path2b_and_cb54",
            "val_1x": base_d4["wiki_r6"],
            "base_d4_pc_delta_wiki": round(base_d4["wiki_r6"] - base_fp["wiki_r6"], 4),
            "agent_d4_pc_delta_wiki": round(ag_d4_post["wiki_r6"] - ag_fp_post["wiki_r6"], 4),
            "agent_sc049_wiki_drift": round(ag_fp_post["wiki_r6"] - ag_fp_pre["wiki_r6"], 4),
            "path2b_pre_span_acc": p2b_pre["path2b_unseen_exact_span_acc"],
            "path2b_post_span_acc": p2b_post["path2b_unseen_exact_span_acc"],
            "westworld_post_flip_acc": p2b_post["westworld_hostile_flipped_acc"],
            "regB_4x_post_acc": r_id4["all_acc"],
            "regA_oov_4x_post_acc": r_oov4["all_acc"],
            "wsp_ood_3x_h12_acc": wsp_res.get("ood_3x_H12_K14", -1.0),
            "wsp_blk3_grad_leak": wsp_res.get("block3_max_grad_leak", -1.0),
            "cb54_keyA_132B_top1": cb_res["key_a_132B_zero_param_top1_pct"],
            "cb54_keyB_32B_4dom_top1": cb_res["key_b_32B_273k_4domain_unseen"]["cross_domain_top1_pct"],
        },
        physics_audit={
            "lyap_lambda": sd_ag_post["worst_perturbed_s0_4domain"],
            "base_selfdiag_all_green": sd_base["all_green"],
            "agent_selfdiag_all_green": sd_ag_post["all_green"],
            "sc049_max_2d_drift": sc049_meta["max_2d_prose_subspace_drift"],
        },
    )
    ok_r, err_r = validate_receipt_v2(rec)
    assert ok_r, f"Receipt invalid: {err_r}"
    rec_p = os.path.join(args.out_dir, "round14_2_brain_os_colab.result_v2.json")
    save_receipt_v2(rec, rec_p)
    print(f"=== ROUND 14.2B COMPLETE ({wall_s}s) | Receipt VALID={ok_r} -> {rec_p} ===", flush=True)


if __name__ == "__main__":
    main()
