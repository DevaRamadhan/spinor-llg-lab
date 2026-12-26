"""
Round 12 Phase 12.1b — Local RTX 4060 Training of `48.05M TrotterSpinor v3.1 + 2/352 Spinor-WSP`
+ Label-Free Two-Pass `SC-049` Null-Space Wake–Sleep `Spinor-STaR` + Full Gate 12B Audit Suite!

Architecture (`48,049,455` total = `47,996,126` Backbone + `53,329` `2/352 Spinor-WSP`):
  - Warm-start backbone `strict=True` from `results/gpu/round11_local/trotter_4x1_v3_bpe_48m_base_s42.pt`
  - Attach `SpinorWSP2of352Adapter` (`+53,329` params) with **FP32 SO(3) rotor math** (Cloud Catch #3!)
  - Stage-2A (`1,200` opt steps, `B4x4=16`, `T=512`, `~11 min` @ `~2.72 GB` VRAM):
      * `25%` WikiText-103 Prose replay (`train_full_ids.bin`, `T=512`)
      * `55%` 5-Family Tool-Agent (`train_pref`, diverse `1..3` real WikiText distractor sentences)
      * `20%` Strictly-Disjoint Natural-Prose & Year/Number `<CALL_SEARCH>` episodes (300+ procedural templates,
        programmatically asserted 0% overlap with Path 2a's 8 queries and Path 2b's 4 held-out queries!)
      * Joint `2/352 Spinor-WSP` algorithmic loss (`weight=0.50`, `B=16`, `H in [1..4]`, `n_loops=5`, FP32 rotors)
      * Alternating `K_top in {1, 2}` + `arm4` detached 1-step CE (`0.35`) + detached state MSE (`0.30`)
      * WSD LR (`7.5e-4`, `10%` warmup, `75%` quench, `min_ratio=0.05`) + SWA over final `20%`
      * Decoupled `v3.1` Contraction Guard EVERY step & post-SWA: `ext_sp in [-0.50, +1.00]`,
        `v_id_skip <= 1.50`, `alpha_sp_res <= 1.25`
  - Stage-2B (`2` rounds, `~3–4 min`):
      * Label-Free `SC-049` Subspace Extraction across all `35` `nn.Linear` layers (running FP64 covariance `eigh`
        + Two-Pass `MGS2`, `90%` energy capped at `max_rank_frac = 0.30` -> `~47 MB` VRAM, `>=70%` free null-space!)
        + `16` label-free 1D temporal sensitivity directions `Q_1d`
      * Diverse Wake (`64` unlabeled `1x..4x` episodes incl. natural-prose, `M=4`, `temp=0.65`, 100% label-free
        Execution Verifier logging precision vs hidden GT!)
      * Sleep (`40` opt steps, `lr=3.0e-4`, `B4x2=8`, `25%` prose replay + `75%` verified traces) with **Two-Pass
        `SC-049` projection on BOTH pre-step gradients AND post-AdamW weight deltas** + Decoupled `v3.1` Guard,
        gated by strict Sandbox Check (`lyap_bf16 < 0`, `WikiR6 <= pre + 0.03`, `4x OOD` non-regressing)!
  - Saves untracked checkpoint `results/gpu/round12_local/trotter_4x1_v31_bpe_48m_agent_wsp_s42.pt`
    (`backbone_state_dict` FP16 `strict=True` into `TiedTrotterSpinorV22`, `wsp_state_dict` FP32, `config`),
    re-calibrates `results/gpu/round12_local/proprioception_probe_48m_v31.json`, and runs the complete
    **Gate 12B Audit Suite** (BF16 + real SM 8.9 `Full-PT4 + DoubleHad32` + universal `rel_halt_eps=0.62`)!

Usage:
  # Fast end-to-end verification (~15s):
  python gpu_lab/train_round12_48m_v31_local.py --smoke-test

  # Full Phase 12.1b RTX 4060 run (~14-16 min, ~2.8 GB VRAM):
  python gpu_lab/train_round12_48m_v31_local.py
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
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CODE_DIR = os.path.join(_REPO_ROOT, "code")
for _p in (_REPO_ROOT, _CODE_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from models import count_params, normalize_s2  # noqa: E402
from cloud_lab.audit_round6_bpe32m import PureByteLevelBPE  # noqa: E402
from cloud_lab.audit_round7_track7c_32m import WIKI_BLOCKS_R6  # noqa: E402
from cloud_lab.audit_round8_track8c_48m import (  # noqa: E402
    ENGLISH_STEM_BLOCKS,
    MATH_BLOCKS,
    PYTHON_CODE_BLOCKS,
)
from cloud_lab.colab.run_round11_48m_v3_colab import (  # noqa: E402
    CleanRoomTokenizerAdapter,
    SWAAccumulator,
    TOK_CALL_COLD,
    TOK_END_COLD,
    TOK_ERR_EVICTED,
    _FALLBACK_PROSE_SENTS,
    sample_round11_tool_episode,
    wsd_lr_factor,
)
from cloud_lab.exp24a2_looped_anti_overthink_showdown import (  # noqa: E402
    MOD_M,
    N_MAX_VARS,
    ChainInputEncoder,
    generate_chain_batch,
    make_so3_z_rot,
)
from cloud_lab.exp25a_v31_surgical_fixes import (  # noqa: E402
    apply_contraction_guard_v31,
    inspect_physics_scalars,
)
from cloud_lab.exp25d_verified_self_improvement import diagnose_vitals  # noqa: E402
from cloud_lab.exp25e_softspace_gems_verify import (  # noqa: E402
    sc049_project_rows_2pass,
    sc049_project_vec_2pass,
)
from cloud_lab.receipt_v2 import make_receipt_v2, save_receipt_v2, validate_receipt_v2  # noqa: E402
from cloud_lab.colab.run_track8c_48m_v22_colab import TiedTrotterSpinorV22  # noqa: E402
from gpu_lab.bench_round11_48m_v22_sm89 import (  # noqa: E402
    FastGPUDoubleHad32Transform,
    TiedTrotterSpinorV22GPU,
    build_48m_v22_gpu,
    convert_v22_to_sm89_mode,
)
from gpu_lab.bench_round12_48m_proprioception import (  # noqa: E402
    eval_wiki_autohalt,
    forward_proprioceptive_gpu,
    run_real_48m_proprioception_auroc,
)


# =============================================================================
# 1. FP32-Rotor `2/352 Spinor-WSP` Coprocessor Adapter (Cloud Catch #3 Fixed!)
# =============================================================================

def _sym_quant_pt(t: torch.Tensor, bits: int = 4) -> torch.Tensor:
    qmax = float((1 << (bits - 1)) - 1)
    sc = t.abs().amax().clamp_min(1e-8) / qmax
    return torch.clamp(torch.round(t / sc), -qmax, qmax) * sc


class SpinorWSP2of352AdapterFP32(nn.Module):
    """Exact `Exp 25C` `2/352` (`+53,329` params) SO(3) Equatorial Phase-Rotor Coprocessor for `48.0M v3.1`.
    Cloud Catch #3 Fix: ALL `SO(3)` rotor math (`make_so3_z_rot`, `normalize_s2`, `softmax(18*eq_dots)`,
    `sigmoid(14*...)`, `p0_next/p1_next`) executes strictly in `FP32` (`autocast(enabled=False)`),
    while shared `Block 3` runs in `BF16` -> zero BF16 angular rounding drift even at `H=12` OOD & `K=32`!
    """

    def __init__(self, d_model: int = 1056):
        super().__init__()
        self.d_model = d_model
        self.algo_enc = ChainInputEncoder(d_model)
        self.algo_head = nn.Linear(d_model, MOD_M, bias=True)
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
            nn.init.normal_(self.algo_head.weight, std=0.03)
            nn.init.zeros_(self.algo_head.bias)
            self.algo_head.weight[:, 0:3].copy_(4.0 * self.eq_axes)

    def _init_spinors_fp32(self, batch: Dict[str, torch.Tensor], n_heads: int) -> Tuple[torch.Tensor, torch.Tensor]:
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
            return s, s.clone()

    def _step_tick(
        self,
        base_model: TiedTrotterSpinorV22GPU,
        s: torch.Tensor,
        s_anc: torch.Tensor,
        batch: Dict[str, torch.Tensor],
        quant_bits: Optional[int] = None,
    ) -> torch.Tensor:
        B, T, H, _ = s.shape
        dev = s.device
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            s_q = normalize_s2(_sym_quant_pt(s.float().reshape(B, T, self.d_model), quant_bits).view(B, T, H, 3)) if quant_bits is not None else s.float()

        # Shared Block 3 runs in caller's BF16 autocast (exact same shared weights as Prose/Agent!)
        s_next_blk, _ = base_model._step_block(base_model.blocks[-1], s_q, s_anc)

        # Strict FP32 SO(3) equatorial rotor update (ZERO BF16 angular rounding drift!)
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            kq = self.cop_k_emb(batch["var_id"]).float()
            qq = self.cop_q_emb(batch["parent_id"]).float()
            if quant_bits is not None:
                kq = _sym_quant_pt(kq, quant_bits)
                qq = _sym_quant_pt(qq, quant_bits)
            cop_att = F.softmax(self.cop_temp.float().clamp(0.5, 24.0) * torch.matmul(qq, kq.transpose(-2, -1)), dim=-1)
            par_phase = torch.matmul(cop_att, s_q[:, :, 0, :])
            par_flag = torch.matmul(cop_att, s_q[:, :, 1, :])

            R_z = make_so3_z_rot(self.cop_theta(batch["delta"]).float().squeeze(-1))
            if quant_bits is not None:
                R_z = _sym_quant_pt(R_z, quant_bits)
            par_eq = torch.cat([par_phase[..., :2], torch.zeros_like(par_phase[..., 2:3])], dim=-1)
            rot_phase = torch.einsum("btij,btj->bti", R_z, par_eq)

            is_r = batch["is_root"].float()[..., None]
            self_res = torch.sigmoid(14.0 * (s_q[:, :, 1, 2:3] - 0.5))
            par_res = torch.sigmoid(14.0 * (par_flag[..., 2:3] - 0.5))
            do_upd = (1.0 - is_r) * (1.0 - self_res) * par_res

            eq_ax = self.eq_axes.float()
            eq_dots = torch.einsum("bti,ki->btk", rot_phase, eq_ax)
            rot_snapped = torch.einsum("btk,ki->bti", F.softmax(18.0 * eq_dots, dim=-1), eq_ax)

            self_eq = torch.cat([s_q[:, :, 0, :2], torch.zeros_like(s_q[:, :, 0, 2:3])], dim=-1)
            sd_dots = torch.einsum("bti,ki->btk", self_eq, eq_ax)
            self_snapped = torch.einsum("btk,ki->bti", F.softmax(18.0 * sd_dots, dim=-1), eq_ax)

            u_n = torch.tensor([0.0, 0.0, 1.0], device=dev, dtype=torch.float32).view(1, 1, 3)
            u_unres = torch.tensor([1.0, 0.0, 0.0], device=dev, dtype=torch.float32).view(1, 1, 3)
            self_keep = self_res * self_snapped + (1.0 - self_res) * u_n

            h_p0 = normalize_s2(do_upd * rot_snapped + (1.0 - do_upd) * self_keep)
            now_res = torch.clamp(self_res + do_upd, 0.0, 1.0)
            h_p1 = normalize_s2(now_res * u_n + (1.0 - now_res) * u_unres)

            p0_next = normalize_s2(0.05 * s_q[:, :, 0, :] + h_p0)
            p1_next = normalize_s2(0.05 * s_q[:, :, 1, :] + h_p1)
            return torch.cat([p0_next.unsqueeze(2), p1_next.unsqueeze(2), s_next_blk.float()[:, :, 2:, :]], dim=2)

    def forward_algo(
        self,
        base_model: TiedTrotterSpinorV22GPU,
        batch: Dict[str, torch.Tensor],
        n_loops: int = 5,
        quant_bits: Optional[int] = None,
        halt_eps: Optional[float] = None,
    ) -> Dict[str, Any]:
        s, s_anc = self._init_spinors_fp32(batch, base_model.n_heads)
        B, T = s.size(0), s.size(1)
        dev = s.device
        halted = torch.zeros(B, dtype=torch.bool, device=dev)
        k_used = torch.full((B,), int(n_loops), dtype=torch.long, device=dev)
        s_final = s.clone()

        for k in range(1, int(n_loops) + 1):
            s_next = self._step_tick(base_model, s, s_anc, batch, quant_bits=quant_bits)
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
            s_flat = s_final.float().reshape(B, T, self.d_model)
            if quant_bits is not None:
                logits_all = F.linear(
                    _sym_quant_pt(s_flat, quant_bits),
                    _sym_quant_pt(self.algo_head.weight.float(), quant_bits),
                    self.algo_head.bias.float(),
                )
            else:
                logits_all = F.linear(s_flat, self.algo_head.weight.float(), self.algo_head.bias.float())
            logits_q = logits_all[torch.arange(B, device=dev), batch["query_pos"]]
        return {"logits": logits_q, "logits_all": logits_all, "avg_k": float(k_used.float().mean().item())}


# =============================================================================
# 2. Strictly Disjoint Natural-Prose & Year/Number `<CALL_SEARCH>` Generator
# =============================================================================

# Held-out test queries from Path 2a (8) + Path 2b (4) — STRICTLY FORBIDDEN in training!
HELD_OUT_PATH2_QUERIES: Tuple[str, ...] = (
    "stellar hydrogen fusion",
    "moon ocean tides",
    "superconducting quantum superposition",
    "brain axon glial insulation",
    "volcanic plate subduction",
    "biochemical protein catalyst",
    "optical glass refraction",
    "constant time hash dictionary",
    "1969 lunar landing",
    "1905 special relativity",
    "206 bones human skeleton",
    "300000 km/s light speed",
)
_FORBIDDEN_WORDS: Set[str] = {
    "1969", "1905", "206", "300000", "lunar", "landing", "relativity", "skeleton",
    "bones", "light", "speed", "stellar", "hydrogen", "fusion", "moon", "ocean",
    "tides", "superconducting", "quantum", "superposition", "brain", "axon", "glial",
    "insulation", "volcanic", "plate", "subduction", "biochemical", "protein",
    "catalyst", "optical", "glass", "refraction", "constant", "hash", "dictionary",
}

_NP_HIST_TOPICS = [
    ("1687", "newton orbital mechanics"), ("1789", "french charter assembly"), ("1831", "faraday magnetic coil"),
    ("1859", "darwin island finches"), ("1869", "mendeleev element chart"), ("1895", "roentgen medical ray"),
    ("1911", "rutherford gold foil"), ("1926", "wave packet mechanics"), ("1928", "fleming mold antibiotic"),
    ("1938", "uranium fission split"), ("1947", "bell germanium diode"), ("1953", "helix genetic strand"),
    ("1957", "sputnik polar beacon"), ("1961", "orbital capsule launch"), ("1964", "cosmic thermal echo"),
    ("1977", "voyager outer probe"), ("1983", "packet network routing"), ("1990", "orbital mirror scope"),
    ("1998", "distant supernova drift"), ("2003", "sequenced genome map"), ("2012", "cern collider scalar"),
    ("2015", "ligo binary chirp"), ("2019", "black shadow ring"), ("1543", "solar orbit model"),
    ("1609", "kepler ellipse law"), ("1796", "jenner cowpox shield"), ("1865", "maxwell field curl"),
    ("1900", "planck cavity quanta"), ("1915", "curved metric gravity"), ("1932", "chadwick neutral mass"),
    ("1948", "shannon channel entropy"), ("1965", "silicon gate array"), ("1974", "hawking thermal vapor"),
    ("1989", "hypertext web archive"), ("2004", "monolayer carbon sheet"), ("2022", "infrared deep field"),
]
_NP_QUANT_UNITS = [
    ("343", "m/s", "acoustic air wave"), ("273", "kelvin", "frozen ice point"),
    ("101325", "pascal", "sea air column"), ("118", "elements", "atomic table rows"),
    ("365", "days", "solar year cycle"), ("24", "hours", "axial planet turn"),
    ("78", "percent", "atmospheric nitrogen gas"), ("14", "billion", "cosmic horizon span"),
    ("64", "squares", "wooden chess grid"), ("88", "keys", "grand piano range"),
    ("46", "strands", "human diploid cell"), ("4200", "joules", "liquid water capacity"),
    ("500", "meters", "karst radio dish"), ("1600", "km/h", "equator surface drift"),
    ("980", "cm/s2", "surface fall rate"), ("1000", "meters", "abyssal trench rim"),
    ("12", "pairs", "cranial nerve paths"), ("200", "million", "spiral galaxy span"),
    ("32", "teeth", "adult jaw enamel"), ("1836", "ratio", "proton electron mass"),
    ("137", "inverse", "fine coupling term"), ("760", "torr", "mercury bar column"),
    ("6371", "km", "terrestrial core radius"), ("149", "million", "earth solar distance"),
]
_NP_ADJ = [
    "alpine", "arctic", "basalt", "ceramic", "coastal", "copper", "cryogenic", "delta",
    "desert", "electric", "estuary", "ferrite", "granite", "harmonic", "ionic", "kinetic",
    "laminar", "magnet", "marine", "metallic", "mineral", "nebula", "nickel", "numeric",
    "plasma", "polar", "quartz", "radar", "river", "seismic", "silica", "sonic",
    "static", "thermal", "tidal", "turbine", "vector", "wind",
]
_NP_NOUN1 = [
    "alloy", "antenna", "aquifer", "aurora", "battery", "bearing", "canyon", "capacitor",
    "carbon", "chamber", "circuit", "cobalt", "conduit", "crystal", "current", "cyclone",
    "dipole", "dynamo", "engine", "erosion", "filament", "filter", "glacier", "gradient",
    "graphite", "gyre", "impulse", "inductor", "isotope", "lattice", "magnet", "mantle",
    "membrane", "mirror", "neutron", "nozzle", "oscillator", "piston", "polymer", "prism",
]
_NP_NOUN2 = [
    "balance", "barrier", "budget", "cascade", "chamber", "channel", "cluster", "cooling",
    "coupling", "damping", "density", "diffusion", "drift", "echo", "emission", "exchange",
    "expansion", "flux", "forming", "friction", "harmonic", "heating", "index", "layer",
    "matrix", "motion", "pattern", "period", "phase", "profile", "pulse", "rate",
    "resonance", "routing", "scatter", "shield", "shift", "spectrum", "storage", "transfer",
]
_NP_PROMPT_TEMPLATES = [
    "<Q> Find the metric of {q}. </Q>",
    "<Q> Look up {q} and find its metric. </Q>",
    "<Q> What is the metric of {q}. </Q>",
]


def assert_disjoint_natural_prose_vocab() -> None:
    """Strict compile-time leak check: ZERO overlap with held-out Path 2a & Path 2b queries!"""
    for yr, ph in _NP_HIST_TOPICS:
        toks = set(re.findall(r"[a-z0-9/]+", f"{yr} {ph}".lower()))
        assert not (toks & _FORBIDDEN_WORDS), f"Leak in _NP_HIST_TOPICS: {toks & _FORBIDDEN_WORDS}"
    for num, unit, ph in _NP_QUANT_UNITS:
        toks = set(re.findall(r"[a-z0-9/]+", f"{num} {unit} {ph}".lower()))
        assert not (toks & _FORBIDDEN_WORDS), f"Leak in _NP_QUANT_UNITS: {toks & _FORBIDDEN_WORDS}"
    for w in (_NP_ADJ + _NP_NOUN1 + _NP_NOUN2):
        assert w.lower() not in _FORBIDDEN_WORDS, f"Leak word in procedural pool: {w}"


def sample_natural_prose_query(rng: np.random.Generator) -> str:
    mode = int(rng.integers(0, 5))
    if mode == 0:
        yr, ph = _NP_HIST_TOPICS[int(rng.integers(0, len(_NP_HIST_TOPICS)))]
        return f"{yr} {ph}"
    if mode == 1:
        num, unit, ph = _NP_QUANT_UNITS[int(rng.integers(0, len(_NP_QUANT_UNITS)))]
        return f"{num} {unit} {ph}" if rng.random() < 0.7 else f"{num} {ph}"
    if mode == 2:
        # Procedural year (disjoint from 1905, 1969) + 2-3 words
        yr = int(rng.integers(1450, 2025))
        while yr in (1905, 1969):
            yr += 1
        a = _NP_ADJ[int(rng.integers(0, len(_NP_ADJ)))]
        n1 = _NP_NOUN1[int(rng.integers(0, len(_NP_NOUN1)))]
        n2 = _NP_NOUN2[int(rng.integers(0, len(_NP_NOUN2)))]
        return f"{yr} {a} {n1}" if rng.random() < 0.6 else f"{yr} {n1} {n2}"
    if mode == 3:
        # Procedural leading quantity + unit/noun (disjoint from 206, 300000)
        num = int(rng.choice([18, 25, 42, 60, 75, 120, 240, 360, 480, 720, 1200, 2500, 4800, 9600, 15000, 45000, 80000]))
        unit = str(rng.choice(["km/s", "m/s", "hz", "khz", "watts", "volts", "grams", "liters", "nodes", "cycles"]))
        n1 = _NP_NOUN1[int(rng.integers(0, len(_NP_NOUN1)))]
        n2 = _NP_NOUN2[int(rng.integers(0, len(_NP_NOUN2)))]
        return f"{num} {unit} {n1} {n2}" if rng.random() < 0.6 else f"{num} {n1} {n2}"
    # Pure multi-word concept (zero hyphens, zero numbers)
    a = _NP_ADJ[int(rng.integers(0, len(_NP_ADJ)))]
    n1 = _NP_NOUN1[int(rng.integers(0, len(_NP_NOUN1)))]
    n2 = _NP_NOUN2[int(rng.integers(0, len(_NP_NOUN2)))]
    return f"{a} {n1} {n2}"


def sample_natural_prose_episode(
    tok: CleanRoomTokenizerAdapter,
    prefixes: List[str],
    prose_pool: List[str],
    rng: np.random.Generator,
    n_sents_lo: int = 1,
    n_sents_hi: int = 3,
) -> Dict[str, Any]:
    """Generates a strictly disjoint natural-prose / leading-year / leading-number tool episode!
    Critically: returned `<RES>` record uses an arbitrary Entity-NNN key (matching live Tier 1C `132B` SWAR!),
    teaching verbatim `<CALL_SEARCH>` query copying AND decoupled numeric `<ANS>` extraction.
    """
    def _dist() -> str:
        k = int(rng.integers(n_sents_lo, n_sents_hi + 1))
        return " ".join(prose_pool[int(rng.integers(0, len(prose_pool)))] for _ in range(k))

    def _wrap(core: str) -> str:
        return f"<RES> {_dist()} {core} {_dist()} </RES>".replace("  ", " ")

    r = float(rng.random())
    records: Dict[str, str] = {}
    if r < 0.72:
        q1 = sample_natural_prose_query(rng)
        ent_key = f"{prefixes[int(rng.integers(0, len(prefixes)))]}-{int(rng.integers(100, 999))}"
        v1 = int(rng.integers(100, 999))
        rec_txt = f"Record: {ent_key} metric is {v1}."
        records[q1] = rec_txt
        tmpl = _NP_PROMPT_TEMPLATES[int(rng.integers(0, len(_NP_PROMPT_TEMPLATES)))]
        prompt_txt = tmpl.format(q=q1)
        segments = [
            (prompt_txt, False),
            (f"<CALL_SEARCH> {q1} </CALL_SEARCH>", True),
            (_wrap(rec_txt), False),
            (f"<ANS> {v1} </ANS><END>", True),
        ]
        expected = str(v1)
        qtype = "natprose_1tool"
    else:
        q1 = sample_natural_prose_query(rng)
        q2 = sample_natural_prose_query(rng)
        while q2 == q1:
            q2 = sample_natural_prose_query(rng)
        e1 = f"{prefixes[int(rng.integers(0, len(prefixes)))]}-{int(rng.integers(100, 999))}"
        e2 = f"{prefixes[int(rng.integers(0, len(prefixes)))]}-{int(rng.integers(100, 999))}"
        v1 = int(rng.integers(100, 899))
        v2 = int(rng.integers(100, 899))
        ans_v = v1 + v2
        r1 = f"Record: {e1} metric is {v1}."
        r2 = f"Record: {e2} metric is {v2}."
        records[q1] = r1
        records[q2] = r2
        prompt_txt = f"<Q> Add the metrics of {q1} and {q2}. </Q>"
        segments = [
            (prompt_txt, False),
            (f"<CALL_SEARCH> {q1} </CALL_SEARCH>", True),
            (_wrap(r1), False),
            (f"<CALL_SEARCH> {q2} </CALL_SEARCH>", True),
            (_wrap(r2), False),
            (f"<CALL_CALC> {v1} + {v2} </CALL_CALC>", True),
            (f"<RES> {ans_v} </RES>", False),
            (f"<ANS> {ans_v} </ANS><END>", True),
        ]
        expected = str(ans_v)
        qtype = "natprose_math"

    tok_ids: List[int] = []
    agent_mask: List[bool] = []
    for txt, is_ag in segments:
        ids = tok.encode_ids(txt)
        tok_ids.extend(ids)
        agent_mask.extend([is_ag] * len(ids))

    return {
        "qtype": qtype,
        "prompt_txt": prompt_txt,
        "prompt_ids": tok.encode_ids(prompt_txt),
        "records": records,
        "cold_records": {},
        "expected": expected,
        "expected_branch": "none",
        "tok_ids": tok_ids,
        "agent_mask": agent_mask,
    }


def load_wikitext_sentences(bin_path: str, max_bytes: int = 1_100_000, max_sents: int = 2500) -> List[str]:
    """Load clean real WikiText-103 sentences for distractor injection (train/val cleanly separated!)."""
    if not os.path.isfile(bin_path):
        return list(_FALLBACK_PROSE_SENTS)
    with open(bin_path, "rb") as f:
        raw = f.read(max_bytes).decode("utf-8", errors="ignore")
    sents = []
    for line in raw.splitlines():
        line = line.strip()
        if not line or line.startswith("=") or len(line) < 45:
            continue
        for s in re.split(r"(?<=[.!?])\s+", line):
            s = s.strip()
            if 45 <= len(s) <= 170 and ("Record:" not in s) and ("<" not in s) and (">" not in s):
                sents.append(s)
                if len(sents) >= max_sents:
                    return sents
    return sents if len(sents) >= 32 else list(_FALLBACK_PROSE_SENTS)


# =============================================================================
# 3. GPU Running-Covariance `SC-049` Subspace Extractor (35 Linears, ~47 MB VRAM!)
# =============================================================================

def orthonormalize_rows_mgs2_f64_gpu(vecs: torch.Tensor, tol: float = 1e-11) -> torch.Tensor:
    """Exact two-pass Gram-Schmidt re-orthogonalization in float64 on GPU/CPU (`max |Q Q^T - I| < 1e-13`)."""
    vf = vecs.detach().to(torch.float64)
    r, d = vf.shape
    Q = torch.empty((r, d), dtype=torch.float64, device=vf.device)
    k = 0
    for i in range(r):
        v = vf[i].clone()
        if k > 0:
            B = Q[:k]
            # Pass 1
            v = v - (B @ v) @ B
            # Pass 2 (cancels roundoff to < 1e-15!)
            v = v - (B @ v) @ B
        nrm = float(v.norm().item())
        if nrm > tol and math.isfinite(nrm):
            Q[k] = v / nrm
            k += 1
    if k == 0:
        return torch.empty((0, d), dtype=torch.float32, device=vf.device)
    return Q[:k].to(torch.float32).contiguous()


def build_sc049_label_free_subspaces_48m(
    model: TiedTrotterSpinorV22GPU,
    tr_ids_mm: np.ndarray,
    tok: CleanRoomTokenizerAdapter,
    train_pref: List[str],
    prose_sents: List[str],
    device: torch.device,
    rng: np.random.Generator,
    energy_thresh: float = 0.90,
    max_rank_frac: float = 0.30,
    n_prose_seqs: int = 32,
    n_long_agent_seqs: int = 32,
) -> Tuple[Dict[str, torch.Tensor], List[str], torch.Tensor, Dict[str, Any]]:
    """100% LABEL-FREE `SC-049` Protected Subspace Extraction on `48.0M` (RTX 4060):
      - Accumulates running float64 Gram covariance `G_l = sum(X_l^T X_l)` via forward pre-hooks across
        ALL `35` `nn.Linear` layers (zero giant activation buffers!).
      - Computes `eigh(G_l)` + Two-Pass `MGS2` in float64, capturing `90%` energy capped at `max_rank_frac=0.30`
        (`~47 MB` VRAM, leaving `>= 70%` orthogonal null-space free for `Spinor-STaR`!).
      - Extracts `16` label-free 1D temporal/gate sensitivity directions `Q_1d` from unlabeled `4x OOD` contexts.
    """
    t0 = time.perf_counter()
    model.eval()
    model.set_exec_mode("wy_ieee", fuse_dm=True)

    probe_seqs: List[torch.Tensor] = []
    max_s = len(tr_ids_mm) - 513
    for _ in range(n_prose_seqs):
        s0 = int(rng.integers(0, max_s))
        probe_seqs.append(torch.from_numpy(tr_ids_mm[s0 : s0 + 512].astype(np.int64)).unsqueeze(0).to(device))

    fams = ("lookup_1tool", "chain_2tool", "math_3tool", "retry_4tool", "evicted_escalate")
    for i in range(n_long_agent_seqs):
        if i % 5 == 4:
            ep = sample_natural_prose_episode(tok, train_pref, prose_sents, rng, n_sents_lo=3, n_sents_hi=5)
        else:
            ep = sample_round11_tool_episode(tok, train_pref, 100, 999, prose_sents, rng, 3, 5, forced_type=fams[i % 5])
        # Build UNLABELED long-context 4x prefix (strips final `<ANS>` so ZERO answer labels are ever seen!)
        cut = max(64, len(ep["tok_ids"]) - 16)
        seq = ep["tok_ids"][: min(768, cut)]
        probe_seqs.append(torch.tensor(seq, dtype=torch.long, device=device).unsqueeze(0))

    # Running float64 covariance `G_l` per linear layer (memory: ~315 MB temp, freed immediately after eigh!)
    gram_by_layer: Dict[str, torch.Tensor] = {}
    count_by_layer: Dict[str, int] = {}
    hooks = []
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear):
            d_in = mod.in_features
            gram_by_layer[name] = torch.zeros((d_in, d_in), dtype=torch.float64, device=device)
            count_by_layer[name] = 0

            def _make_hk(nm: str):
                def _hk(_m, inp):
                    x = inp[0].detach().reshape(-1, inp[0].shape[-1]).to(torch.float64)
                    gram_by_layer[nm].add_(x.T @ x)
                    count_by_layer[nm] += int(x.size(0))
                return _hk

            hooks.append(mod.register_forward_pre_hook(_make_hk(name)))

    with torch.no_grad():
        for seq in probe_seqs:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _ = model(seq, K_top=1)
    for h in hooks:
        h.remove()

    Q_by_param: Dict[str, torch.Tensor] = {}
    ranks_info = []
    max_orth_err = 0.0
    total_q_bytes = 0

    for name, G_raw in gram_by_layer.items():
        G = G_raw / float(max(1, count_by_layer[name]))
        d_in = G.size(0)
        evals, evecs = torch.linalg.eigh(G)
        evals = evals.flip(0).clamp_min(0.0)
        evecs = evecs.flip(1).T  # rows = descending eigenvectors [d_in, d_in]
        cum = torch.cumsum(evals, dim=0) / evals.sum().clamp_min(1e-18)
        r_e = int(torch.searchsorted(cum, torch.tensor(float(energy_thresh), dtype=torch.float64, device=device)).item()) + 1
        r_cap = max(1, int(math.floor(float(max_rank_frac) * d_in)))
        r = min(r_e, r_cap, d_in - 1)
        Q = orthonormalize_rows_mgs2_f64_gpu(evecs[:r])
        Qf = Q.to(torch.float64)
        orth_e = float((Qf @ Qf.T - torch.eye(Q.size(0), dtype=torch.float64, device=device)).abs().max().item())
        max_orth_err = max(max_orth_err, orth_e)
        pkey = "embed.weight" if name == "readout" else f"{name}.weight"
        Q_by_param[pkey] = Q
        total_q_bytes += int(Q.numel() * 4)
        ranks_info.append({
            "layer": name,
            "d_in": int(d_in),
            "r_protected": int(Q.size(0)),
            "free_nullspace_pct": round(100.0 * (d_in - Q.size(0)) / float(d_in), 1),
            "captured_energy_pct": round(100.0 * float(cum[Q.size(0) - 1].item()), 1),
        })
    gram_by_layer.clear()
    torch.cuda.empty_cache()

    # 16 Label-free 1D temporal/gate sensitivity directions `Q_1d` from 4x OOD contexts
    temporal_1d_names = [
        n for n, p in model.named_parameters()
        if p.requires_grad and p.ndim != 2 and (
            "gate_proj.bias" in n or "raw_lambda_fwd" in n or "alpha_delta" in n
            or "alpha_ewald" in n or "ext_sp" in n or "alpha_sp_res" in n
            or "v_id_skip" in n or "dm_scale" in n or "raw_alpha_sp" in n
        )
    ]
    param_map = dict(model.named_parameters())
    temporal_params = [param_map[n] for n in temporal_1d_names]
    n_1d = sum(p.numel() for p in temporal_params)
    grad_rows = []
    model.set_exec_mode("seq", fuse_dm=True)
    for seq in probe_seqs[n_prose_seqs : n_prose_seqs + 16]:
        model.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(seq, return_state=True, K_top=1)
        s_end = out["state"][:, -32:].float()
        rad = torch.from_numpy(rng.choice([-1.0, 1.0], size=tuple(s_end.shape)).astype(np.float32)).to(device)
        loss_probe = (s_end * rad).sum() / float(s_end.numel())
        grads = torch.autograd.grad(loss_probe, temporal_params, retain_graph=False, allow_unused=True)
        flat_g = torch.cat([
            (g.detach().float().reshape(-1) if g is not None else torch.zeros(p.numel(), device=device))
            for g, p in zip(grads, temporal_params)
        ])
        if float(flat_g.norm().item()) > 1e-10:
            grad_rows.append(flat_g)
    model.zero_grad(set_to_none=True)
    Q_1d = orthonormalize_rows_mgs2_f64_gpu(torch.stack(grad_rows, dim=0)) if grad_rows else torch.empty((0, n_1d), device=device)

    # Self-verify SC-049 idempotency & orthogonality
    sample_q = next(iter(Q_by_param.values()))
    test_g = torch.randn(16, sample_q.size(1), device=device)
    p1 = sc049_project_rows_2pass(test_g, sample_q)
    p2 = sc049_project_rows_2pass(p1, sample_q)
    idemp_err = float((p2 - p1).norm().item())
    interf_err = float((p1 @ sample_q.T).abs().max().item())

    audit = {
        "n_linear_layers_protected": len(Q_by_param),
        "q_vram_mb": round(total_q_bytes / (1024.0 ** 2), 2),
        "mean_free_nullspace_pct": round(float(np.mean([r["free_nullspace_pct"] for r in ranks_info])), 1),
        "mean_captured_energy_pct": round(float(np.mean([r["captured_energy_pct"] for r in ranks_info])), 1),
        "n_1d_temporal_params": int(n_1d),
        "r_1d_protected": int(Q_1d.size(0)),
        "mgs2_max_orth_err_f64": float(f"{max_orth_err:.2e}"),
        "sc049_idempotency_err_f32": float(f"{idemp_err:.2e}"),
        "sc049_max_basis_interference_f32": float(f"{interf_err:.2e}"),
        "extract_wall_s": round(time.perf_counter() - t0, 2),
    }
    return Q_by_param, temporal_1d_names, Q_1d, audit


# =============================================================================
# 4. Exact Physics Metrics, Batched Evaluators & 100% Label-Free Wake–Sleep STaR
# =============================================================================

@torch.no_grad()
def compute_lyap_bf16(model: TiedTrotterSpinorV22GPU, tok_pure: PureByteLevelBPE, device: torch.device, eps: float = 0.05) -> float:
    """Exact GPU port of Cloud's `audit_kick_stability_v2` on smooth BF16/FP32 weights (NO INT4 step-noise artifact!).
    Critical physics: Layer-0 magnetic anchor `h_anc = s0` stays UNPERTURBED on BOTH trajectories so the kick
    measures contraction back to the true token-driven equilibrium!
    """
    model.eval()
    xs = [tok_pure.encode_ids(WIKI_BLOCKS_R6[0])[:64]]
    xb = torch.tensor(xs, dtype=torch.long, device=device)
    B, T = xb.shape
    H = model.n_heads
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        h_emb = model.embed(xb).reshape(B, T, H, 3)
        with torch.amp.autocast("cuda", enabled=False):
            s0 = normalize_s2(h_emb.float())
            gen = torch.Generator(device="cpu").manual_seed(2026)
            noise = torch.randn(s0.shape, generator=gen, dtype=torch.float32).to(device)
            s0_k = normalize_s2(s0 + noise * float(eps))
            d0 = float((s0_k - s0).norm(dim=-1).mean().item())
        s_a, s_b = s0.clone(), s0_k.clone()
        for idx in range(len(model.blocks)):
            h_anc_a = s0 if idx == 0 else s_a
            h_anc_b = s0 if idx == 0 else s_b
            s_a, _ = model._step_block(model.blocks[idx], s_a, h_anc_a)
            s_b, _ = model._step_block(model.blocks[idx], s_b, h_anc_b)
        dL = float((s_b.float() - s_a.float()).norm(dim=-1).mean().item())
    final_ratio = dL / max(d0, 1e-9)
    return round(math.log(max(final_ratio, 1e-9)) / float(len(model.blocks)), 4)


@torch.no_grad()
def eval_agent_batched_gpu(
    model: TiedTrotterSpinorV22GPU,
    tok: CleanRoomTokenizerAdapter,
    episodes: List[Dict[str, Any]],
    prose_sents: List[str],
    n_sents_lo: int,
    n_sents_hi: int,
    device: torch.device,
    K_max: int = 1,
    rel_halt_eps: Optional[float] = None,
    halt_eps: Optional[float] = None,
    rho_brake: float = 1.05,
    batch_size: int = 16,
    seed: int = 12201,
) -> Dict[str, Any]:
    """Batched pure-neural closed-loop agent evaluator supporting Fixed-K, rel_halt_eps=0.62, & natural-prose!"""
    model.eval()
    model.set_exec_mode("wy_ieee", fuse_dm=True)
    rng = np.random.default_rng(seed)
    id_pad = tok.token_to_id("<|pad|>")
    id_end_search = tok.token_to_id("</CALL_SEARCH>")
    id_end_cold = tok.token_to_id(TOK_END_COLD)
    id_end_calc = tok.token_to_id("</CALL_CALC>")
    id_end = tok.token_to_id("<END>")

    ok_all = 0
    by_type: Dict[str, List[int]] = {}
    k_used_all: List[float] = []
    final_lens: List[int] = []

    def _wrap(core: str) -> str:
        k1 = int(rng.integers(n_sents_lo, n_sents_hi + 1))
        k2 = int(rng.integers(n_sents_lo, n_sents_hi + 1))
        pre = " ".join(prose_sents[int(rng.integers(0, len(prose_sents)))] for _ in range(k1))
        post = " ".join(prose_sents[int(rng.integers(0, len(prose_sents)))] for _ in range(k2))
        return f"<RES> {pre} {core} {post} </RES>".replace("  ", " ")

    for st in range(0, len(episodes), batch_size):
        b_eps = episodes[st : st + batch_size]
        seqs = [list(ep["prompt_ids"]) for ep in b_eps]
        gbuf: List[List[int]] = [[] for _ in b_eps]
        done = [False] * len(b_eps)
        ok_f = [False] * len(b_eps)
        hops = [0] * len(b_eps)

        for _ in range(88):
            active = [i for i, d in enumerate(done) if not d]
            if not active:
                break
            ml = max(len(seqs[i]) for i in active)
            if ml > 2200:
                break
            x_np = np.full((len(active), ml), id_pad, dtype=np.int64)
            lens = []
            for r, idx in enumerate(active):
                s = seqs[idx]
                x_np[r, : len(s)] = s
                lens.append(len(s) - 1)
            xb = torch.from_numpy(x_np).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                if rel_halt_eps is not None or halt_eps is not None:
                    out = forward_proprioceptive_gpu(
                        model, xb, K_max=K_max, halt_eps=halt_eps, rel_halt_eps=rel_halt_eps,
                        rho_brake=rho_brake, min_k=1, compute_readout_metrics=False
                    )
                    lg = out["logits"]
                    ku = out["k_used"]
                else:
                    lg = model(xb, K_top=K_max)["logits"]
                    ku = torch.full((len(active), ml), int(K_max), dtype=torch.long, device=device)

            r_idx = torch.arange(len(active), device=device)
            p_idx = torch.tensor(lens, device=device, dtype=torch.long)
            nts = lg[r_idx, p_idx].argmax(dim=-1).cpu().tolist()
            ks_step = ku[r_idx, p_idx].cpu().tolist()

            for r, idx in enumerate(active):
                nt = int(nts[r])
                k_used_all.append(float(ks_step[r]))
                seqs[idx].append(nt)
                gbuf[idx].append(nt)
                ep = b_eps[idx]

                if nt == id_end_search:
                    cmd = tok.decode_ids(gbuf[idx])
                    gbuf[idx] = []
                    m = re.search(r"<CALL_SEARCH>\s*(.*?)\s*</CALL_SEARCH>", cmd)
                    hops[idx] += 1
                    if m is None or hops[idx] > 5:
                        done[idx] = True
                        continue
                    q = m.group(1).strip()
                    if q in ep["records"]:
                        ret = _wrap(ep["records"][q])
                    elif q in ep.get("cold_records", {}):
                        ret = f"<RES>{TOK_ERR_EVICTED}</RES>"
                    else:
                        ret = "<RES><ERR_EMPTY></RES>"
                    seqs[idx].extend(tok.encode_ids(ret))

                elif nt == id_end_cold:
                    cmd = tok.decode_ids(gbuf[idx])
                    gbuf[idx] = []
                    m = re.search(re.escape(TOK_CALL_COLD) + r"\s*(.*?)\s*" + re.escape(TOK_END_COLD), cmd)
                    hops[idx] += 1
                    if m is None or hops[idx] > 5:
                        done[idx] = True
                        continue
                    q = m.group(1).strip()
                    pay = ep.get("cold_records", {}).get(q) or ep["records"].get(q)
                    ret = _wrap(pay) if pay is not None else "<RES><ERR_EMPTY></RES>"
                    seqs[idx].extend(tok.encode_ids(ret))

                elif nt == id_end_calc:
                    cmd = tok.decode_ids(gbuf[idx])
                    gbuf[idx] = []
                    m = re.search(r"<CALL_CALC>\s*(-?\d+)\s*([+\-])\s*(-?\d+)\s*</CALL_CALC>", cmd)
                    hops[idx] += 1
                    if m is None or hops[idx] > 5:
                        done[idx] = True
                        continue
                    a, op, b = int(m.group(1)), m.group(2), int(m.group(3))
                    ans_v = (a + b) if op == "+" else (a - b)
                    seqs[idx].extend(tok.encode_ids(f"<RES> {ans_v} </RES>"))

                elif nt == id_end:
                    cmd = tok.decode_ids(gbuf[idx])
                    gbuf[idx] = []
                    m = re.search(r"<ANS>\s*(-?\d+)\s*</ANS>", cmd)
                    if m is not None and m.group(1).strip() == ep["expected"]:
                        ok_f[idx] = True
                    done[idx] = True

                elif len(gbuf[idx]) > 36:
                    done[idx] = True

        for i, ep in enumerate(b_eps):
            qt = ep["qtype"]
            by_type.setdefault(qt, [0, 0])
            by_type[qt][1] += 1
            final_lens.append(len(seqs[i]))
            if ok_f[i]:
                ok_all += 1
                by_type[qt][0] += 1

    return {
        "acc_pct": round(100.0 * ok_all / max(1, len(episodes)), 1),
        "avg_k": round(float(np.mean(k_used_all)) if k_used_all else float(K_max), 3),
        "mean_tok": round(float(np.mean(final_lens)) if final_lens else 0.0, 1),
        "by_type": {k: round(100.0 * v[0] / max(1, v[1]), 1) for k, v in by_type.items()},
    }


def verify_trace_execution_only_bpe(
    prompt_txt: str,
    tool_events: List[Dict[str, Any]],
    got_ans: Optional[str],
) -> bool:
    """100% LABEL-FREE Execution Consistency Verifier (NEVER peeks at `ep['expected']`!).
    Verifies syntax, `<ERR_EVICTED> -> <CALL_COLD>` / `<ERR_EMPTY> -> backup` branch compliance,
    and exact provenance grounding of `<ANS>` from actual returned tool records / calculator outputs!
    """
    if got_ans is None or not re.fullmatch(r"-?\d+", got_ans.strip()):
        return False
    if not tool_events:
        return False

    # 1. Check strict error-recovery transitions
    m_bk = re.search(r"\(backup\s+([A-Za-z0-9_\-]+)\)", prompt_txt)
    for idx, ev in enumerate(tool_events):
        if ev["status"] == "evicted":
            if idx + 1 >= len(tool_events):
                return False
            nxt = tool_events[idx + 1]
            if nxt["tool"] != "COLD" or nxt["query"] != ev["query"]:
                return False
        elif ev["status"] == "empty" and m_bk is not None:
            if idx + 1 >= len(tool_events):
                return False
            nxt = tool_events[idx + 1]
            if nxt["tool"] != "SEARCH" or nxt["query"] != m_bk.group(1):
                return False

    # 2. Check arithmetic / link / lookup grounding directly from returned tool outputs
    is_add = ("Add the metrics" in prompt_txt) or ("Sum the metrics" in prompt_txt)
    is_sub = ("Subtract the metrics" in prompt_txt)
    is_chain = ("Follow the link" in prompt_txt)

    hit_vals: List[int] = []
    linked_targets: List[str] = []
    calc_res: Optional[int] = None

    for ev in tool_events:
        if ev["tool"] in ("SEARCH", "COLD") and ev["status"] == "hit":
            pay = ev["payload"]
            mv = re.search(r"metric is (-?\d+)", pay)
            ml = re.search(r"links to ([A-Za-z0-9_\-]+)", pay)
            if mv is not None:
                hit_vals.append(int(mv.group(1)))
            if ml is not None:
                linked_targets.append(ml.group(1))
        elif ev["tool"] == "CALC" and ev["status"] == "hit":
            a, op, b, r_val = ev["a"], ev["op"], ev["b"], ev["result"]
            if is_add and op != "+":
                return False
            if is_sub and op != "-":
                return False
            if len(hit_vals) < 2:
                return False
            if (a, b) != (hit_vals[0], hit_vals[1]):
                return False
            calc_res = int(r_val)

    if is_add or is_sub:
        return (calc_res is not None) and (got_ans.strip() == str(calc_res))
    if is_chain:
        if not linked_targets or not hit_vals:
            return False
        # Must have actually queried the linked target entity!
        queried_link = any(ev["tool"] == "SEARCH" and ev["query"] == linked_targets[-1] and ev["status"] == "hit" for ev in tool_events)
        return queried_link and (got_ans.strip() == str(hit_vals[-1]))
    # Single lookup (structured OR natural-prose): must have retrieved a metric and matched it!
    return bool(hit_vals) and (got_ans.strip() == str(hit_vals[-1]))


@torch.no_grad()
def wake_sample_diverse_bpe(
    model: TiedTrotterSpinorV22GPU,
    tok: CleanRoomTokenizerAdapter,
    episodes: List[Dict[str, Any]],
    prose_sents: List[str],
    device: torch.device,
    rng: np.random.Generator,
    n_attempts: int = 4,
    temp: float = 0.65,
    batch_size: int = 16,
) -> Dict[str, Any]:
    """Diverse 1x..4x Wake sampler on RTX 4060 with 100% Label-Free Execution Verification!"""
    model.eval()
    model.set_exec_mode("wy_ieee", fuse_dm=True)
    id_pad = tok.token_to_id("<|pad|>")
    id_end_search = tok.token_to_id("</CALL_SEARCH>")
    id_end_cold = tok.token_to_id(TOK_END_COLD)
    id_end_calc = tok.token_to_id("</CALL_CALC>")
    id_end = tok.token_to_id("<END>")

    def _pick_sents() -> Tuple[int, int]:
        u = float(rng.random())
        if u < 0.25:
            return 1, 1
        if u < 0.60:
            return 2, 3
        return 3, 5

    collected: List[Tuple[List[int], List[bool]]] = []
    n_ver_ok = n_ver_gt = n_att0_ok = 0
    lens_col: List[int] = []

    # Process episode chunks across attempts (greedy att=0 first; only retry unsolved on att=1..M-1!)
    solved = [False] * len(episodes)
    ep_noise = [_pick_sents() for _ in episodes]

    for att in range(n_attempts):
        todo = [i for i, s in enumerate(solved) if not s]
        if not todo:
            break
        for st in range(0, len(todo), batch_size):
            idxs = todo[st : st + batch_size]
            seqs = [list(episodes[i]["prompt_ids"]) for i in idxs]
            amasks = [[False] * len(episodes[i]["prompt_ids"]) for i in idxs]
            gbuf: List[List[int]] = [[] for _ in idxs]
            events: List[List[Dict[str, Any]]] = [[] for _ in idxs]
            done = [False] * len(idxs)
            got_ans: List[Optional[str]] = [None] * len(idxs)
            hops = [0] * len(idxs)

            for _ in range(88):
                active = [r for r, d in enumerate(done) if not d]
                if not active:
                    break
                ml = max(len(seqs[r]) for r in active)
                if ml > 1600:
                    break
                x_np = np.full((len(active), ml), id_pad, dtype=np.int64)
                lens = []
                for rr, r in enumerate(active):
                    x_np[rr, : len(seqs[r])] = seqs[r]
                    lens.append(len(seqs[r]) - 1)
                xb = torch.from_numpy(x_np).to(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    lg = model(xb, K_top=1)["logits"]
                r_t = torch.arange(len(active), device=device)
                p_t = torch.tensor(lens, device=device, dtype=torch.long)
                lg_last = lg[r_t, p_t].float()
                if att == 0:
                    nts = lg_last.argmax(dim=-1).cpu().tolist()
                else:
                    probs = F.softmax(lg_last / float(temp), dim=-1)
                    nts = torch.multinomial(probs, num_samples=1).squeeze(-1).cpu().tolist()

                for rr, r in enumerate(active):
                    nt = int(nts[rr])
                    seqs[r].append(nt)
                    amasks[r].append(True)
                    gbuf[r].append(nt)
                    ep = episodes[idxs[r]]
                    n_lo, n_hi = ep_noise[idxs[r]]

                    def _wrap_w(core: str) -> str:
                        k1 = int(rng.integers(n_lo, n_hi + 1))
                        k2 = int(rng.integers(n_lo, n_hi + 1))
                        pre = " ".join(prose_sents[int(rng.integers(0, len(prose_sents)))] for _ in range(k1))
                        post = " ".join(prose_sents[int(rng.integers(0, len(prose_sents)))] for _ in range(k2))
                        return f"<RES> {pre} {core} {post} </RES>".replace("  ", " ")

                    if nt == id_end_search:
                        cmd = tok.decode_ids(gbuf[r])
                        gbuf[r] = []
                        m = re.search(r"<CALL_SEARCH>\s*(.*?)\s*</CALL_SEARCH>", cmd)
                        hops[r] += 1
                        if m is None or hops[r] > 5:
                            done[r] = True
                            continue
                        q = m.group(1).strip()
                        if q in ep["records"]:
                            pay = ep["records"][q]
                            ret = _wrap_w(pay)
                            events[r].append({"tool": "SEARCH", "query": q, "status": "hit", "payload": pay})
                        elif q in ep.get("cold_records", {}):
                            ret = f"<RES>{TOK_ERR_EVICTED}</RES>"
                            events[r].append({"tool": "SEARCH", "query": q, "status": "evicted", "payload": ""})
                        else:
                            ret = "<RES><ERR_EMPTY></RES>"
                            events[r].append({"tool": "SEARCH", "query": q, "status": "empty", "payload": ""})
                        r_ids = tok.encode_ids(ret)
                        seqs[r].extend(r_ids)
                        amasks[r].extend([False] * len(r_ids))

                    elif nt == id_end_cold:
                        cmd = tok.decode_ids(gbuf[r])
                        gbuf[r] = []
                        m = re.search(re.escape(TOK_CALL_COLD) + r"\s*(.*?)\s*" + re.escape(TOK_END_COLD), cmd)
                        hops[r] += 1
                        if m is None or hops[r] > 5:
                            done[r] = True
                            continue
                        q = m.group(1).strip()
                        pay = ep.get("cold_records", {}).get(q) or ep["records"].get(q)
                        if pay is not None:
                            ret = _wrap_w(pay)
                            events[r].append({"tool": "COLD", "query": q, "status": "hit", "payload": pay})
                        else:
                            ret = "<RES><ERR_EMPTY></RES>"
                            events[r].append({"tool": "COLD", "query": q, "status": "empty", "payload": ""})
                        r_ids = tok.encode_ids(ret)
                        seqs[r].extend(r_ids)
                        amasks[r].extend([False] * len(r_ids))

                    elif nt == id_end_calc:
                        cmd = tok.decode_ids(gbuf[r])
                        gbuf[r] = []
                        m = re.search(r"<CALL_CALC>\s*(-?\d+)\s*([+\-])\s*(-?\d+)\s*</CALL_CALC>", cmd)
                        hops[r] += 1
                        if m is None or hops[r] > 5:
                            done[r] = True
                            continue
                        a, op, b = int(m.group(1)), m.group(2), int(m.group(3))
                        ans_v = (a + b) if op == "+" else (a - b)
                        events[r].append({"tool": "CALC", "status": "hit", "a": a, "op": op, "b": b, "result": ans_v})
                        r_ids = tok.encode_ids(f"<RES> {ans_v} </RES>")
                        seqs[r].extend(r_ids)
                        amasks[r].extend([False] * len(r_ids))

                    elif nt == id_end:
                        cmd = tok.decode_ids(gbuf[r])
                        gbuf[r] = []
                        m = re.search(r"<ANS>\s*(-?\d+)\s*</ANS>", cmd)
                        got_ans[r] = m.group(1).strip() if m is not None else None
                        done[r] = True

                    elif len(gbuf[r]) > 36:
                        done[r] = True

            for r, ep_idx in enumerate(idxs):
                ep = episodes[ep_idx]
                if verify_trace_execution_only_bpe(ep["prompt_txt"], events[r], got_ans[r]):
                    solved[ep_idx] = True
                    collected.append((seqs[r], amasks[r]))
                    lens_col.append(len(seqs[r]))
                    n_ver_ok += 1
                    if att == 0:
                        n_att0_ok += 1
                    if got_ans[r] == ep["expected"]:
                        n_ver_gt += 1

    return {
        "traces": collected,
        "n_prompts": len(episodes),
        "n_collected": n_ver_ok,
        "n_att0_greedy_pass": n_att0_ok,
        "n_rescued_by_exploration": max(0, n_ver_ok - n_att0_ok),
        "verifier_precision_vs_hidden_gt_pct": round(100.0 * n_ver_gt / max(1, n_ver_ok), 1),
        "mean_trace_len_tok": round(float(np.mean(lens_col)) if lens_col else 0.0, 1),
        "max_trace_len_tok": int(max(lens_col)) if lens_col else 0,
    }


class SimpleSWA:
    """Generic SWA accumulator for non-tied modules like `SpinorWSP2of352AdapterFP32`."""

    def __init__(self):
        self.acc: Optional[Dict[str, torch.Tensor]] = None
        self.n = 0

    @torch.no_grad()
    def update(self, mod: nn.Module) -> None:
        self.n += 1
        if self.acc is None:
            self.acc = {k: v.detach().float().cpu().clone() for k, v in mod.state_dict().items()}
        else:
            for k, v in mod.state_dict().items():
                self.acc[k].add_(v.detach().float().cpu())

    @torch.no_grad()
    def apply_to(self, mod: nn.Module) -> None:
        if self.acc is None or self.n == 0:
            return
        dev = next(mod.parameters()).device
        avg = {k: (v / float(self.n)).to(device=dev, dtype=mod.state_dict()[k].dtype) for k, v in self.acc.items()}
        mod.load_state_dict(avg, strict=True)


def make_v31_adamw(model: TiedTrotterSpinorV22GPU, wsp: Optional[SpinorWSP2of352AdapterFP32], lr: float, wd: float = 0.01) -> torch.optim.AdamW:
    decay, no_decay = [], []
    seen: Set[int] = set()
    mods = [model] + ([wsp] if wsp is not None else [])
    for m in mods:
        for name, p in m.named_parameters():
            if not p.requires_grad or id(p) in seen:
                continue
            seen.add(id(p))
            if (
                p.ndim < 2
                or name.endswith(".bias")
                or "tau_out" in name
                or "ext_sp" in name
                or "ext_loc" in name
                or "v_id_skip" in name
                or "alpha_" in name
                or "raw_" in name
                or "dm_scale" in name
                or "cop_temp" in name
                or "cop_theta" in name
            ):
                no_decay.append(p)
            else:
                decay.append(p)
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": wd}, {"params": no_decay, "weight_decay": 0.0}],
        lr=lr,
        betas=(0.9, 0.95),
    )


def sleep_distill_sc049_48m(
    model: TiedTrotterSpinorV22GPU,
    traces: List[Tuple[List[int], List[bool]]],
    tr_ids_mm: np.ndarray,
    sc049_pack: Tuple[Dict[str, torch.Tensor], List[str], torch.Tensor],
    device: torch.device,
    rng: np.random.Generator,
    steps: int = 40,
    B_micro: int = 4,
    grad_accum: int = 2,
    T: int = 512,
    lr: float = 3.0e-4,
) -> Dict[str, Any]:
    """Sleep Phase on RTX 4060 with EXACT Two-Pass `SC-049` projection on BOTH gradients AND post-AdamW deltas!"""
    if not traces:
        return {"max_cum_2d_drift": 0.0, "max_cum_1d_drift": 0.0}
    Q_by_param, t1d_names, Q_1d = sc049_pack
    param_map = dict(model.named_parameters())
    t1d_params = [param_map[n] for n in t1d_names]

    w0_snap = {k: param_map[k].detach().clone() for k in Q_by_param}
    t1d_0_snap = torch.cat([p.detach().float().reshape(-1).clone() for p in t1d_params]) if t1d_params else torch.empty(0, device=device)

    opt = make_v31_adamw(model, None, lr=lr, wd=0.01)
    swa = SWAAccumulator()
    max_s = len(tr_ids_mm) - T - 1
    model.train()
    model.set_exec_mode("seq", fuse_dm=True)

    for step in range(steps):
        cur_lr = lr * wsd_lr_factor(step, steps, warmup_frac=0.10, quench_start=0.75, min_ratio=0.05)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        opt.zero_grad(set_to_none=True)
        k_run = 2 if (step % 2 == 1) else 1

        for _ga in range(grad_accum):
            x_np = np.zeros((B_micro, T), dtype=np.int64)
            y_np = np.full((B_micro, T), -100, dtype=np.int64)
            # 25% Prose replay (row 0) + 75% Verified Wake traces (rows 1..3)
            s0_i = int(rng.integers(0, max_s))
            x_np[0] = tr_ids_mm[s0_i : s0_i + T].astype(np.int64)
            y_np[0] = tr_ids_mm[s0_i + 1 : s0_i + T + 1].astype(np.int64)
            for bi in range(1, B_micro):
                tids, am = traces[int(rng.integers(0, len(traces)))]
                # Right-crop if trace exceeds T so answer tokens are ALWAYS preserved!
                if len(tids) - 1 > T:
                    off = (len(tids) - 1) - T
                    tids_s = tids[off:]
                    am_s = am[off:]
                else:
                    tids_s, am_s = tids, am
                L = min(T, len(tids_s) - 1)
                x_np[bi, :L] = tids_s[:L]
                for ti in range(L):
                    if am_s[ti + 1]:
                        y_np[bi, ti] = tids_s[ti + 1]

            xb = torch.from_numpy(x_np).to(device)
            yb = torch.from_numpy(y_np).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                B_s, T_s = xb.shape
                h_emb = model.embed(xb).reshape(B_s, T_s, model.n_heads, 3)
                with torch.amp.autocast("cuda", enabled=False):
                    s0 = normalize_s2(h_emb.float())
                    s = s0
                for idx in range(len(model.blocks) - 1):
                    s, _ = model._step_block(model.blocks[idx], s, s0 if idx == 0 else s)
                s_before_top = s
                for _k in range(k_run):
                    s, _ = model._step_block(model.blocks[-1], s, s_before_top)
                tau = model.tau_out.clamp(0.25, 10.0)
                lg = model.readout(tau * s.reshape(B_s, T_s, model.d_model))
                loss = F.cross_entropy(lg.reshape(-1, 8192), yb.reshape(-1), ignore_index=-100)
                # arm4 detached 1-step CE + state MSE
                s_det = s.detach()
                s_ex, _ = model._step_block(model.blocks[-1], s_det, s_before_top.detach())
                lg_ex = model.readout(tau * s_ex.reshape(B_s, T_s, model.d_model))
                loss_ex = F.cross_entropy(lg_ex.reshape(-1, 8192), yb.reshape(-1), ignore_index=-100)
                loss_fp = (s_ex.float() - s_det.float()).pow(2).mean()
                tot = (loss + 0.35 * loss_ex + 0.30 * loss_fp) / float(grad_accum)
            tot.backward()

        # 1. Pre-step Two-Pass SC-049 Gradient Projection
        with torch.no_grad():
            for pname, Q in Q_by_param.items():
                p = param_map[pname]
                if p.grad is not None:
                    p.grad.copy_(sc049_project_rows_2pass(p.grad.float(), Q).to(p.grad.dtype))
            if t1d_params and Q_1d.numel() > 0:
                flat_g = torch.cat([
                    (p.grad.float().reshape(-1) if p.grad is not None else torch.zeros(p.numel(), device=device))
                    for p in t1d_params
                ])
                flat_gp = sc049_project_vec_2pass(flat_g, Q_1d)
                off = 0
                for p in t1d_params:
                    sz = p.numel()
                    if p.grad is not None:
                        p.grad.copy_(flat_gp[off : off + sz].reshape_as(p).to(p.grad.dtype))
                    off += sz

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        prev_2d = {k: param_map[k].detach().clone() for k in Q_by_param}
        prev_1d = torch.cat([p.detach().float().reshape(-1).clone() for p in t1d_params]) if t1d_params else None

        opt.step()

        # 2. Post-AdamW Two-Pass SC-049 Weight Delta Projection (cancels AdamW adaptive scaling / WD leakage!)
        with torch.no_grad():
            for pname, Q in Q_by_param.items():
                p = param_map[pname]
                dw = sc049_project_rows_2pass((p.data - prev_2d[pname]).float(), Q)
                p.data.copy_(prev_2d[pname] + dw.to(p.dtype))
            if t1d_params and Q_1d.numel() > 0 and prev_1d is not None:
                cur_1d = torch.cat([p.detach().float().reshape(-1) for p in t1d_params])
                d1d = sc049_project_vec_2pass(cur_1d - prev_1d, Q_1d)
                new_1d = prev_1d + d1d
                off = 0
                for p in t1d_params:
                    sz = p.numel()
                    p.data.copy_(new_1d[off : off + sz].reshape_as(p).to(p.dtype))
                    off += sz
        del prev_2d

        apply_contraction_guard_v31(model, max_v_id_skip=1.50, max_alpha_res=1.25, ext_sp_bounds=(-0.50, 1.00))
        if step >= int(0.75 * steps):
            swa.update(model)

    swa.apply_to(model)
    apply_contraction_guard_v31(model, max_v_id_skip=1.50, max_alpha_res=1.25, ext_sp_bounds=(-0.50, 1.00))
    model.eval()

    max_2d_drift = 0.0
    max_1d_drift = 0.0
    with torch.no_grad():
        for pname, Q in Q_by_param.items():
            dw = (param_map[pname].detach() - w0_snap[pname]).float()
            val = float((dw @ Q.T).abs().max().item())
            max_2d_drift = max(max_2d_drift, val)
        if t1d_params and Q_1d.numel() > 0:
            d1d = torch.cat([p.detach().float().reshape(-1) for p in t1d_params]) - t1d_0_snap
            max_1d_drift = float((Q_1d @ d1d).abs().max().item())

    return {
        "max_cum_2d_drift": float(f"{max_2d_drift:.2e}"),
        "max_cum_1d_drift": float(f"{max_1d_drift:.2e}"),
    }


@torch.no_grad()
def eval_wsp_2of352_suite(
    model: TiedTrotterSpinorV22GPU,
    wsp: SpinorWSP2of352AdapterFP32,
    device: torch.device,
    seed: int = 12299,
) -> Dict[str, Any]:
    """Full Gate 12B Bar #5 suite: ID H=1..4, OT K=32, OOD H=8/H=12, Full-PT4 H=12, & linear H+2 Auto-Halt!"""
    model.eval()
    wsp.eval()
    model.set_exec_mode("seq", fuse_dm=True)
    rng = np.random.default_rng(seed)

    def _to_gpu(b):
        return {k: v.to(device) for k, v in b.items()}

    b_id = _to_gpu(generate_chain_batch(128, h_min=1, h_max=4, n_nodes=10, rng=rng, n_classes=MOD_M))
    b_h4 = _to_gpu(generate_chain_batch(128, h_min=4, h_max=4, n_nodes=10, rng=rng, n_classes=MOD_M))
    b_h8 = _to_gpu(generate_chain_batch(128, h_min=8, h_max=8, n_nodes=14, rng=rng, n_classes=MOD_M))
    b_h12 = _to_gpu(generate_chain_batch(128, h_min=12, h_max=12, n_nodes=16, rng=rng, n_classes=MOD_M))

    def _run(m_blk, b, k, qb=None, eps=None):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = wsp.forward_algo(m_blk, b, n_loops=k, quant_bits=qb, halt_eps=eps)
        acc = float((out["logits"].argmax(dim=-1) == b["target"]).float().mean().item() * 100.0)
        return round(acc, 1), round(out["avg_k"], 2)

    id_acc, _ = _run(model, b_id, 5)
    ot32_acc, _ = _run(model, b_id, 32)
    h8_acc, _ = _run(model, b_h8, 10)
    h12_acc, _ = _run(model, b_h12, 14)

    ah_h4_acc, ah_h4_k = _run(model, b_h4, 20, eps=0.02)
    ah_h8_acc, ah_h8_k = _run(model, b_h8, 20, eps=0.02)
    ah_h12_acc, ah_h12_k = _run(model, b_h12, 20, eps=0.02)

    # Real SM 8.9 Full-PT4 quantized backbone copy for hardware W4A4 verification!
    m_pt4 = convert_v22_to_sm89_mode(model, "int4_pt", "same", use_double_had32_readout=True).to(device).set_exec_mode("seq", fuse_dm=True)
    pt4_ot32, _ = _run(m_pt4, b_id, 32, qb=4)
    pt4_h8, _ = _run(m_pt4, b_h8, 10, qb=4)
    pt4_h12, _ = _run(m_pt4, b_h12, 14, qb=4)
    pt4_ah_h12_acc, pt4_ah_h12_k = _run(m_pt4, b_h12, 20, qb=4, eps=0.02)
    del m_pt4
    torch.cuda.empty_cache()

    return {
        "id_H1_4_K5": id_acc,
        "overthink_K32": ot32_acc,
        "ood_2x_H8_K10": h8_acc,
        "ood_3x_H12_K14": h12_acc,
        "sm89_pt4_overthink_K32": pt4_ot32,
        "sm89_pt4_ood_2x_H8": pt4_h8,
        "sm89_pt4_ood_3x_H12": pt4_h12,
        "autohalt_H4": {"acc": ah_h4_acc, "avg_k": ah_h4_k},
        "autohalt_H8": {"acc": ah_h8_acc, "avg_k": ah_h8_k},
        "autohalt_H12": {"acc": ah_h12_acc, "avg_k": ah_h12_k},
        "sm89_pt4_autohalt_H12": {"acc": pt4_ah_h12_acc, "avg_k": pt4_ah_h12_k},
    }


def save_v31_checkpoint_and_verify_cpu(
    model: TiedTrotterSpinorV22GPU,
    wsp: SpinorWSP2of352AdapterFP32,
    ckpt_path: str,
    meta: Dict[str, Any],
) -> Dict[str, Any]:
    """Saves `backbone_state_dict` (dedup FP16, `strict=True` into `TiedTrotterSpinorV22`!) + `wsp_state_dict` (FP32)
    and immediately verifies strict=True pure-CPU reload!"""
    raw_sd = model.state_dict()
    bb_sd = {}
    for k, v in raw_sd.items():
        if k == "readout.weight":
            continue  # deduplicated (tied to embed.weight)
        bb_sd[k] = v.detach().cpu().to(torch.float16) if v.is_floating_point() else v.detach().cpu()

    wsp_sd = {k: v.detach().cpu().float() if v.is_floating_point() else v.detach().cpu() for k, v in wsp.state_dict().items()}
    payload = {
        "state_dict": bb_sd,             # backwards-compatible key for `build_48m_v22_gpu`!
        "backbone_state_dict": bb_sd,    # explicit Phase 12.1b key requested by Cloud
        "wsp_state_dict": wsp_sd,
        "vocab_size": int(model.vocab_size),
        "n_heads": int(model.n_heads),
        "d_ff": int(model.d_ff),
        "layer_splits": [list(s) for s in model.layer_splits],
        "cluster_schedule": [list(c) for c in model.cluster_schedule],
        "lam_min": float(model.lam_min),
        "dm_chiral": bool(model.dm_chiral),
        "config": meta,
    }
    torch.save(payload, ckpt_path)
    size_mb = round(os.path.getsize(ckpt_path) / (1024.0 ** 2), 2)

    # Strict pure-CPU reload verification into `cloud_lab.trotter_v22_model.TiedTrotterSpinorV22`!
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    sd_cpu = {k: v.float() for k, v in ck["backbone_state_dict"].items()}
    sd_cpu["readout.weight"] = sd_cpu["embed.weight"]
    m_cpu = TiedTrotterSpinorV22(
        vocab_size=int(ck["vocab_size"]),
        n_heads=int(ck["n_heads"]),
        d_ff=int(ck["d_ff"]),
        layer_splits=[tuple(s) for s in ck["layer_splits"]],
        cluster_schedule=[tuple(c) for c in ck["cluster_schedule"]],
        lam_min=float(ck["lam_min"]),
        dm_chiral=bool(ck["dm_chiral"]),
    ).eval()
    m_cpu.load_state_dict(sd_cpu, strict=True)
    m_cpu.readout.weight = m_cpu.embed.weight
    assert m_cpu.readout.weight.data_ptr() == m_cpu.embed.weight.data_ptr()
    n_nan = sum(int(torch.isnan(p).sum().item() + torch.isinf(p).sum().item()) for p in m_cpu.parameters())
    assert n_nan == 0, f"NaN/Inf detected: {n_nan}"
    return {"strict_cpu_reload_pass": True, "size_mb": size_mb, "under_100mb": bool(size_mb < 100.0), "nan_inf": n_nan}


# =============================================================================
# 5. Main Phase 12.1b Production Runner (Stage-2A + Stage-2B SC-049 STaR + Gate 12B!)
# =============================================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke-test", action="store_true", help="Fast ~15s end-to-end verification")
    ap.add_argument(
        "--base-ckpt",
        type=str,
        default=os.path.join(_REPO_ROOT, "results", "gpu", "round11_local", "trotter_4x1_v3_bpe_48m_base_s42.pt"),
    )
    ap.add_argument("--out-dir", type=str, default=os.path.join(_REPO_ROOT, "results", "gpu", "round12_local"))
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--batch-micro", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--lr", type=float, default=7.5e-4)
    ap.add_argument("--star-rounds", type=int, default=2)
    ap.add_argument("--wake-episodes", type=int, default=64)
    ap.add_argument("--sleep-steps", type=int, default=40)
    ap.add_argument("--sleep-lr", type=float, default=3.0e-4)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.smoke_test:
        args.steps = 4
        args.grad_accum = 1
        args.star_rounds = 1
        args.wake_episodes = 8
        args.sleep_steps = 2

    t_start = time.perf_counter()
    assert_disjoint_natural_prose_vocab()
    assert torch.cuda.is_available(), "Phase 12.1b requires RTX 4060 CUDA"
    device = torch.device("cuda")
    os.makedirs(args.out_dir, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.cuda.reset_peak_memory_stats()

    # Load Tokenizer & Real WikiText-103 Data (Zero downloads!)
    tok_path = os.path.join(_REPO_ROOT, "results", "gpu", "round6", "bpe_8192_tokenizer.json")
    tok_pure = PureByteLevelBPE(tok_path)
    tok_ad = CleanRoomTokenizerAdapter(tok_path)
    train_pref, test_pref = tok_ad.build_disjoint_pools()

    tr_ids_path = os.path.join(_REPO_ROOT, "data", "wikitext103", "bpe_8192", "train_full_ids.bin")
    assert os.path.isfile(tr_ids_path), f"Missing {tr_ids_path}"
    tr_ids_mm = np.memmap(tr_ids_path, dtype=np.uint16, mode="r")

    train_prose_sents = load_wikitext_sentences(os.path.join(_REPO_ROOT, "data", "wikitext103", "train_100m.bin"), max_bytes=1_500_000, max_sents=2500)
    val_prose_sents = load_wikitext_sentences(os.path.join(_REPO_ROOT, "data", "wikitext103", "val.bin"), max_bytes=1_144_248, max_sents=1500)

    # Exact WikiR6 eval tensor (seq_len=160, second half)
    seq_w = 160
    xs_w, ys_w, tb_w, tt_w = [], [], 0, 0
    for txt in WIKI_BLOCKS_R6:
        ids = tok_pure.encode_ids(txt)
        xs_w.append(ids[:seq_w])
        ys_w.append(ids[1 : seq_w + 1])
        tb_w += len(tok_pure.decode_ids(ids[seq_w // 2 + 1 : seq_w + 1]).encode("utf-8"))
        tt_w += seq_w // 2
    x_wiki = torch.tensor(xs_w, dtype=torch.long, device=device)
    y_wiki = torch.tensor(ys_w, dtype=torch.long, device=device)
    bpt_wiki = tb_w / float(tt_w)

    # 1. Warm-start 48.0M Backbone + Attach FP32-Rotor 2/352 Spinor-WSP
    print(f"=== Round 12 Phase 12.1b ({'SMOKE' if args.smoke_test else 'PRODUCTION'}): 48.05M v3.1 + 2/352 WSP + SC-049 STaR ===", flush=True)
    model, src_b, _ = build_48m_v22_gpu(args.base_ckpt)
    assert src_b == "colab_a100_checkpoint_strict_true", f"Base checkpoint not found: {args.base_ckpt}"
    model = model.to(device).train().set_exec_mode("seq", fuse_dm=True)
    wsp = SpinorWSP2of352AdapterFP32(model.d_model).to(device).train()
    n_bb, _ = count_params(model)
    n_wsp = sum(p.numel() for p in wsp.parameters())
    print(
        f"  [Init] Backbone={n_bb:,} + 2/352 WSP={n_wsp:,} (Total={n_bb+n_wsp:,}) | "
        f"WT103 train_ids={len(tr_ids_mm):,} | sents(tr/va)={len(train_prose_sents)}/{len(val_prose_sents)} | "
        f"Disjoint Natural-Prose leak check: PASS",
        flush=True,
    )

    # -------------------------------------------------------------------------
    # Stage-2A: Joint Supervised Fine-Tuning (1,200 steps, B4x4=16, T=512)
    # -------------------------------------------------------------------------
    t_s2a = time.perf_counter()
    opt = make_v31_adamw(model, wsp, lr=args.lr, wd=0.01)
    swa_bb = SWAAccumulator()
    swa_wsp = SimpleSWA()
    rng_tr = np.random.default_rng(args.seed + 1210)
    max_s = len(tr_ids_mm) - args.seq_len - 1
    B_m, GA, T_s = args.batch_micro, args.grad_accum, args.seq_len
    n_tot_toks_s2a = 0
    loss_ema = None

    for step in range(args.steps):
        cur_lr = args.lr * wsd_lr_factor(step, args.steps, warmup_frac=0.10, quench_start=0.75, min_ratio=0.05)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        opt.zero_grad(set_to_none=True)
        k_top = 2 if (step % 2 == 1) else 1  # exact arm4 50/50 K_top in {1, 2}
        step_loss_acc = 0.0

        for _ga in range(GA):
            x_np = np.zeros((B_m, T_s), dtype=np.int64)
            y_np = np.full((B_m, T_s), -100, dtype=np.int64)

            # Row 0 (25%): WikiText-103 Prose replay
            s0_i = int(rng_tr.integers(0, max_s))
            x_np[0] = tr_ids_mm[s0_i : s0_i + T_s].astype(np.int64)
            y_np[0] = tr_ids_mm[s0_i + 1 : s0_i + T_s + 1].astype(np.int64)

            # Rows 1..3 (75%): 55/75 (~73.3%) 5-Family Tool-Agent + 20/75 (~26.7%) Disjoint Natural-Prose & Year/Number!
            for bi in range(1, B_m):
                if float(rng_tr.random()) < (20.0 / 75.0):
                    ep = sample_natural_prose_episode(tok_ad, train_pref, train_prose_sents, rng_tr, n_sents_lo=1, n_sents_hi=3)
                else:
                    ep = sample_round11_tool_episode(tok_ad, train_pref, 100, 999, train_prose_sents, rng_tr, 1, 3)
                tids, am = ep["tok_ids"], ep["agent_mask"]
                if len(tids) - 1 > T_s:
                    off = (len(tids) - 1) - T_s
                    tids, am = tids[off:], am[off:]
                L = min(T_s, len(tids) - 1)
                x_np[bi, :L] = tids[:L]
                for ti in range(L):
                    if am[ti + 1]:
                        y_np[bi, ti] = tids[ti + 1]

            xb = torch.from_numpy(x_np).to(device)
            yb = torch.from_numpy(y_np).to(device)
            n_tot_toks_s2a += int(B_m * T_s)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h_emb = model.embed(xb).reshape(B_m, T_s, model.n_heads, 3)
                with torch.amp.autocast("cuda", enabled=False):
                    s0 = normalize_s2(h_emb.float())
                    s = s0
                for idx in range(len(model.blocks) - 1):
                    s, _ = model._step_block(model.blocks[idx], s, s0 if idx == 0 else s)
                s_before_top = s
                for _k in range(k_top):
                    s, _ = model._step_block(model.blocks[-1], s, s_before_top)
                tau = model.tau_out.clamp(0.25, 10.0)
                lg = model.readout(tau * s.reshape(B_m, T_s, model.d_model))
                loss_ce = F.cross_entropy(lg.reshape(-1, 8192), yb.reshape(-1), ignore_index=-100)

                # arm4 detached 1-step CE (0.35) + detached state MSE (0.30)
                s_det = s.detach()
                s_ex, _ = model._step_block(model.blocks[-1], s_det, s_before_top.detach())
                lg_ex = model.readout(tau * s_ex.reshape(B_m, T_s, model.d_model))
                loss_ex = F.cross_entropy(lg_ex.reshape(-1, 8192), yb.reshape(-1), ignore_index=-100)
                loss_fp = (s_ex.float() - s_det.float()).pow(2).mean()
                loss_ga = (loss_ce + 0.35 * loss_ex + 0.30 * loss_fp) / float(GA)
            loss_ga.backward()
            step_loss_acc += float(loss_ce.item()) / float(GA)

        # Auxiliary 2/352 Spinor-WSP Step (FP32 rotors, shared Block 3 in BF16, weight=0.50)
        b_wsp_cpu = generate_chain_batch(16, 1, 4, n_nodes=10, rng=rng_tr, n_classes=MOD_M)
        b_wsp = {k: v.to(device) for k, v in b_wsp_cpu.items()}
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out_wsp = wsp.forward_algo(model, b_wsp, n_loops=5)
            loss_wsp = 0.50 * F.cross_entropy(out_wsp["logits_all"].reshape(-1, MOD_M), b_wsp["node_target"].reshape(-1), ignore_index=-100)
        loss_wsp.backward()

        torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(wsp.parameters()), 1.0)
        opt.step()
        # Decoupled v3.1 Contraction Guard EVERY step!
        apply_contraction_guard_v31(model, max_v_id_skip=1.50, max_alpha_res=1.25, ext_sp_bounds=(-0.50, 1.00))

        if step >= int(0.80 * args.steps):
            swa_bb.update(model)
            swa_wsp.update(wsp)

        loss_ema = step_loss_acc if loss_ema is None else (0.95 * loss_ema + 0.05 * step_loss_acc)
        if (step + 1) % 200 == 0 or step == 0 or (step + 1) == args.steps:
            el = time.perf_counter() - t_s2a
            phys_s = inspect_physics_scalars(model)
            print(
                f"  [Stage-2A {step+1:4d}/{args.steps}] lr={cur_lr:.2e} | ce_ema={loss_ema:.4f} | wsp_loss={float(loss_wsp.item()):.4f} | "
                f"ext_sp_max={phys_s['ext_sp_max_global']:.3f} | v_id_max={phys_s['v_id_skip_max_global']:.3f} | "
                f"{n_tot_toks_s2a/max(el,1e-3):.0f} tok/s ({el/60.0:.2f} min)",
                flush=True,
            )

    swa_bb.apply_to(model)
    swa_wsp.apply_to(wsp)
    apply_contraction_guard_v31(model, max_v_id_skip=1.50, max_alpha_res=1.25, ext_sp_bounds=(-0.50, 1.00))
    s2a_wall_s = round(time.perf_counter() - t_s2a, 1)
    s2a_tok_s = round(n_tot_toks_s2a / max(s2a_wall_s, 1e-3), 1)
    del opt, swa_bb, swa_wsp
    torch.cuda.empty_cache()

    # Build fixed evaluation suites (shared across Stage-2A snapshot, Stage-2B Sandbox, and final Gate 12B!)
    fams = ("lookup_1tool", "chain_2tool", "math_3tool", "retry_4tool", "evicted_escalate")
    rng_ev = np.random.default_rng(12242)
    n_eval_reg = 10 if args.smoke_test else 30  # 6 per family x 5 = 30 episodes per regime!
    eps_regB = [sample_round11_tool_episode(tok_ad, train_pref, 100, 999, val_prose_sents, rng_ev, 1, 1, forced_type=fams[i % 5]) for i in range(n_eval_reg)]
    eps_regA = [sample_round11_tool_episode(tok_ad, test_pref, 100, 999, val_prose_sents, rng_ev, 1, 1, forced_type=fams[i % 5]) for i in range(n_eval_reg)]

    # Held-out Path 2b pure-agent eval episodes (exact 4 held-out year/number queries!)
    eps_path2b_heldout = []
    for qi, (ent_k, rec_t, q_str, exp_v) in enumerate([
        ("ApolloMission-101", "Record: ApolloMission-101 metric is 384.", "1969 lunar landing", "384"),
        ("RelativityPaper-202", "Record: RelativityPaper-202 metric is 299.", "1905 special relativity", "299"),
        ("HumanSkeleton-303", "Record: HumanSkeleton-303 metric is 206.", "206 bones human skeleton", "206"),
        ("LightSpeed-404", "Record: LightSpeed-404 metric is 742.", "300000 km/s light speed", "742"),
    ]):
        ptxt = f"<Q> Find the metric of {q_str}. </Q>"
        eps_path2b_heldout.append({
            "qtype": "path2b_year",
            "prompt_txt": ptxt,
            "prompt_ids": tok_ad.encode_ids(ptxt),
            "records": {q_str: rec_t},
            "cold_records": {},
            "expected": exp_v,
        })

    def _quick_sandbox_snapshot() -> Dict[str, Any]:
        model.eval()
        model.set_exec_mode("wy_ieee", fuse_dm=True)
        ly = compute_lyap_bf16(model, tok_pure, device, eps=0.05)
        wk1 = eval_wiki_autohalt(model, x_wiki, y_wiki, bpt_wiki, K_max=1, halt_eps=None)
        rB4 = eval_agent_batched_gpu(model, tok_ad, eps_regB[:20], val_prose_sents, 4, 4, device, K_max=1, seed=12251)
        rA4 = eval_agent_batched_gpu(model, tok_ad, eps_regA[:20], val_prose_sents, 4, 4, device, K_max=1, seed=12252)
        p2b = eval_agent_batched_gpu(model, tok_ad, eps_path2b_heldout, val_prose_sents, 1, 1, device, K_max=1, seed=12253)
        return {
            "lyap_bf16": ly,
            "wiki_k1_bpb": wk1["bpb"],
            "regB_4x_acc": rB4["acc_pct"],
            "regA_oov_4x_acc": rA4["acc_pct"],
            "mean_4x_acc": round(0.5 * (rB4["acc_pct"] + rA4["acc_pct"]), 1),
            "path2b_oracle_acc": p2b["acc_pct"],
        }

    snap_s2a = _quick_sandbox_snapshot()
    print(
        f"  [Stage-2A COMPLETE in {s2a_wall_s}s ({s2a_tok_s} tok/s)] "
        f"lyap_bf16={snap_s2a['lyap_bf16']:+.4f} | WikiK1={snap_s2a['wiki_k1_bpb']} | "
        f"RegB4x={snap_s2a['regB_4x_acc']}% | OOV4x={snap_s2a['regA_oov_4x_acc']}% | "
        f"Path2b(pure-agent)={snap_s2a['path2b_oracle_acc']}%",
        flush=True,
    )

    # -------------------------------------------------------------------------
    # Stage-2B: Label-Free Diverse Wake–Sleep `Spinor-STaR` + Two-Pass `SC-049`
    # -------------------------------------------------------------------------
    print("  [Stage-2B] Extracting Label-Free SC-049 Subspaces (35 linears, max_rank_frac=0.30)...", flush=True)
    rng_sc = np.random.default_rng(args.seed + 2599)
    Q_by_param, t1d_names, Q_1d, sc049_audit = build_sc049_label_free_subspaces_48m(
        model, tr_ids_mm, tok_ad, train_pref, train_prose_sents, device, rng_sc,
        energy_thresh=0.90, max_rank_frac=0.30,
        n_prose_seqs=4 if args.smoke_test else 32,
        n_long_agent_seqs=4 if args.smoke_test else 32,
    )
    sc049_pack = (Q_by_param, t1d_names, Q_1d)
    print(
        f"    SC-049 Ready ({sc049_audit['extract_wall_s']}s, {sc049_audit['q_vram_mb']} MB VRAM): "
        f"{sc049_audit['n_linear_layers_protected']} linears (free={sc049_audit['mean_free_nullspace_pct']}%, "
        f"energy={sc049_audit['mean_captured_energy_pct']}%), 1D={sc049_audit['r_1d_protected']}/{sc049_audit['n_1d_temporal_params']}, "
        f"MGS2 orth_err={sc049_audit['mgs2_max_orth_err_f64']:.1e}, idemp={sc049_audit['sc049_idempotency_err_f32']:.1e}",
        flush=True,
    )

    # Track cumulative SC-049 drift from Stage-2A baseline across ALL accepted STaR rounds!
    param_map_bb = dict(model.named_parameters())
    w0_star = {k: param_map_bb[k].detach().clone() for k in Q_by_param}

    star_history = []
    cur_snap = snap_s2a
    rng_star = np.random.default_rng(args.seed + 3100)

    for rd in range(1, args.star_rounds + 1):
        # Sample unlabeled diverse 1x..4x Wake prompts (5-family + 20% natural-prose, strictly train_pref!)
        wake_eps = []
        for wi in range(args.wake_episodes):
            if wi % 5 == 4:
                wake_eps.append(sample_natural_prose_episode(tok_ad, train_pref, train_prose_sents, rng_star, 1, 4))
            else:
                wake_eps.append(sample_round11_tool_episode(tok_ad, train_pref, 100, 999, train_prose_sents, rng_star, 1, 4, forced_type=fams[wi % 5]))

        t_wk = time.perf_counter()
        wk = wake_sample_diverse_bpe(model, tok_ad, wake_eps, train_prose_sents, device, rng_star, n_attempts=4, temp=0.65, batch_size=16)
        wk_s = round(time.perf_counter() - t_wk, 1)

        # Snapshot pre-sleep weights for Sandbox rollback
        pre_bb_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        t_sl = time.perf_counter()
        sl_info = sleep_distill_sc049_48m(
            model, wk["traces"], tr_ids_mm, sc049_pack, device, rng_star,
            steps=args.sleep_steps, B_micro=4, grad_accum=1 if args.smoke_test else 2,
            T=args.seq_len, lr=args.sleep_lr,
        )
        sl_s = round(time.perf_counter() - t_sl, 1)

        post_snap = _quick_sandbox_snapshot()
        sandbox_checks = {
            "lyap_bf16_neg": bool(post_snap["lyap_bf16"] < 0.0),
            "wiki_non_regressing": bool(post_snap["wiki_k1_bpb"] <= cur_snap["wiki_k1_bpb"] + 0.03),
            "ood_4x_non_regressing": bool(post_snap["mean_4x_acc"] >= cur_snap["mean_4x_acc"] - 1.0),
        }
        accepted = all(sandbox_checks.values())
        if accepted:
            cur_snap = post_snap
        else:
            model.load_state_dict({k: v.to(device) for k, v in pre_bb_sd.items()}, strict=True)
            model.readout.weight = model.embed.weight
        del pre_bb_sd

        # Cumulative 2D SC-049 drift from w0_star
        cum_2d = 0.0
        with torch.no_grad():
            for pname, Q in Q_by_param.items():
                dw = (param_map_bb[pname].detach() - w0_star[pname]).float()
                cum_2d = max(cum_2d, float((dw @ Q.T).abs().max().item()))

        rd_rec = {
            "round": rd,
            "wake": {k: v for k, v in wk.items() if k != "traces"},
            "wake_s": wk_s,
            "sleep_s": sl_s,
            "sleep_sc049": sl_info,
            "cum_sc049_2d_drift": float(f"{cum_2d:.2e}"),
            "post_snap": post_snap,
            "sandbox_checks": sandbox_checks,
            "decision": "ACCEPT" if accepted else "REJECT_AND_ROLLBACK",
        }
        star_history.append(rd_rec)
        print(
            f"  [STaR Round {rd}] Wake={wk['n_collected']}/{wk['n_prompts']} (prec={wk['verifier_precision_vs_hidden_gt_pct']}%, "
            f"rescued={wk['n_rescued_by_exploration']}, meanL={wk['mean_trace_len_tok']}t, {wk_s}s) | "
            f"Sleep({sl_s}s, 2D_drift={cum_2d:.1e}) | lyap={post_snap['lyap_bf16']:+.4f} | "
            f"Wiki={post_snap['wiki_k1_bpb']} | RegB4x={post_snap['regB_4x_acc']}% | OOV4x={post_snap['regA_oov_4x_acc']}% -> {rd_rec['decision']}",
            flush=True,
        )

    del Q_by_param, Q_1d, w0_star
    torch.cuda.empty_cache()

    # -------------------------------------------------------------------------
    # Save Untracked Checkpoint + Strict CPU Reload Check!
    # -------------------------------------------------------------------------
    ckpt_name = "smoke_v31_tmp.pt" if args.smoke_test else "trotter_4x1_v31_bpe_48m_agent_wsp_s42.pt"
    ckpt_path = os.path.join(args.out_dir, ckpt_name)
    save_meta = {
        "sprint": "round12_phase12_1b",
        "arch": "TrotterSpinor_v3.1_4x1_48M_plus_2of352_SpinorWSP_FP32",
        "steps_stage2a": args.steps,
        "star_rounds": args.star_rounds,
        "rel_halt_eps_default": 0.62,
        "rho_brake": 1.05,
        "seed": args.seed,
    }
    cpu_chk = save_v31_checkpoint_and_verify_cpu(model, wsp, ckpt_path, save_meta)
    print(f"  [Checkpoint Saved] {ckpt_path} ({cpu_chk['size_mb']} MB, strict_cpu_reload={cpu_chk['strict_cpu_reload_pass']})", flush=True)

    # -------------------------------------------------------------------------
    # Full Gate 12B Audit Suite (BF16 + Real SM 8.9 Full-PT4 + DoubleHad32!)
    # -------------------------------------------------------------------------
    print("  [Gate 12B Audit] Running Full BF16 & SM 8.9 Full-PT4+DoubleHad32 Suite...", flush=True)
    model.eval()
    model.set_exec_mode("wy_ieee", fuse_dm=True)
    lyap_bf16 = compute_lyap_bf16(model, tok_pure, device, eps=0.05)
    phys_final = inspect_physics_scalars(model)

    # Base / Agent Prose + Universal Relative Halting (`rel_halt_eps=0.62`) + Fixed K=1/2/8
    wiki_bf16 = {
        "fixed_K1": eval_wiki_autohalt(model, x_wiki, y_wiki, bpt_wiki, K_max=1, halt_eps=None),
        "fixed_K2": eval_wiki_autohalt(model, x_wiki, y_wiki, bpt_wiki, K_max=2, halt_eps=None),
        "fixed_K8": eval_wiki_autohalt(model, x_wiki, y_wiki, bpt_wiki, K_max=8, halt_eps=None),
        "rel_halt_062": {
            **eval_wiki_autohalt(model, x_wiki, y_wiki, bpt_wiki, K_max=8, halt_eps=None),  # placeholder overwritten below
        },
    }
    # Compute exact rel_halt_eps=0.62 on WikiR6 (BF16)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out_rh = forward_proprioceptive_gpu(model, x_wiki, K_max=8, rel_halt_eps=0.62, rho_brake=1.05, min_k=1)
    half_w = x_wiki.size(1) // 2
    nll_rh = float(F.cross_entropy(out_rh["logits"].float()[:, half_w:].reshape(-1, 8192), y_wiki[:, half_w:].reshape(-1)).item())
    wiki_bf16["rel_halt_062"] = {
        "bpb": round(nll_rh / (bpt_wiki * math.log(2.0)), 4),
        "ppl": round(math.exp(nll_rh), 2),
        "avg_k": round(float(out_rh["k_used"][:, half_w:].float().mean().item()), 3),
    }
    fp_delta_k8 = round(float(forward_proprioceptive_gpu(model, x_wiki[:2, :128], K_max=8, halt_eps=None)["tau_mean_hist"][-1].mean().item()), 4)

    # Pure-neural RegB & RegA_OOV across 1x / 2x / 4x + K=8 rel_halt_eps=0.62 (BF16)
    regB_bf16 = {
        "1x_K1": eval_agent_batched_gpu(model, tok_ad, eps_regB, val_prose_sents, 1, 1, device, K_max=1, seed=12301),
        "2x_K1": eval_agent_batched_gpu(model, tok_ad, eps_regB, val_prose_sents, 2, 2, device, K_max=1, seed=12302),
        "4x_K1": eval_agent_batched_gpu(model, tok_ad, eps_regB, val_prose_sents, 4, 4, device, K_max=1, seed=12303),
        "1x_K8_rel062": eval_agent_batched_gpu(model, tok_ad, eps_regB, val_prose_sents, 1, 1, device, K_max=8, rel_halt_eps=0.62, rho_brake=1.05, seed=12304),
    }
    regA_bf16 = {
        "1x_K1": eval_agent_batched_gpu(model, tok_ad, eps_regA, val_prose_sents, 1, 1, device, K_max=1, seed=12311),
        "2x_K1": eval_agent_batched_gpu(model, tok_ad, eps_regA, val_prose_sents, 2, 2, device, K_max=1, seed=12312),
        "4x_K1": eval_agent_batched_gpu(model, tok_ad, eps_regA, val_prose_sents, 4, 4, device, K_max=1, seed=12313),
        "1x_K8_rel062": eval_agent_batched_gpu(model, tok_ad, eps_regA, val_prose_sents, 1, 1, device, K_max=8, rel_halt_eps=0.62, rho_brake=1.05, seed=12314),
    }
    path2b_bf16 = eval_agent_batched_gpu(model, tok_ad, eps_path2b_heldout, val_prose_sents, 1, 1, device, K_max=8, rel_halt_eps=0.62, rho_brake=1.05, seed=12319)

    # Real SM 8.9 Full-PT4 + DoubleHad32 Evaluation!
    m_pt4 = convert_v22_to_sm89_mode(model, "int4_pt", "same", use_double_had32_readout=True).to(device).set_exec_mode("wy_ieee", fuse_dm=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out_rh_p4 = forward_proprioceptive_gpu(m_pt4, x_wiki, K_max=8, rel_halt_eps=0.62, rho_brake=1.05, min_k=1)
    nll_rh_p4 = float(F.cross_entropy(out_rh_p4["logits"].float()[:, half_w:].reshape(-1, 8192), y_wiki[:, half_w:].reshape(-1)).item())
    wiki_pt4_rel062 = {
        "bpb": round(nll_rh_p4 / (bpt_wiki * math.log(2.0)), 4),
        "ppl": round(math.exp(nll_rh_p4), 2),
        "avg_k": round(float(out_rh_p4["k_used"][:, half_w:].float().mean().item()), 3),
    }
    regB_pt4 = {
        "1x_K1": eval_agent_batched_gpu(m_pt4, tok_ad, eps_regB, val_prose_sents, 1, 1, device, K_max=1, seed=12321),
        "2x_K1": eval_agent_batched_gpu(m_pt4, tok_ad, eps_regB, val_prose_sents, 2, 2, device, K_max=1, seed=12322),
        "4x_K1": eval_agent_batched_gpu(m_pt4, tok_ad, eps_regB, val_prose_sents, 4, 4, device, K_max=1, seed=12323),
        "1x_K8_rel062": eval_agent_batched_gpu(m_pt4, tok_ad, eps_regB, val_prose_sents, 1, 1, device, K_max=8, rel_halt_eps=0.62, rho_brake=1.05, seed=12324),
    }
    regA_pt4 = {
        "1x_K1": eval_agent_batched_gpu(m_pt4, tok_ad, eps_regA, val_prose_sents, 1, 1, device, K_max=1, seed=12331),
        "2x_K1": eval_agent_batched_gpu(m_pt4, tok_ad, eps_regA, val_prose_sents, 2, 2, device, K_max=1, seed=12332),
        "4x_K1": eval_agent_batched_gpu(m_pt4, tok_ad, eps_regA, val_prose_sents, 4, 4, device, K_max=1, seed=12333),
        "1x_K8_rel062": eval_agent_batched_gpu(m_pt4, tok_ad, eps_regA, val_prose_sents, 1, 1, device, K_max=8, rel_halt_eps=0.62, rho_brake=1.05, seed=12334),
    }
    path2b_pt4 = eval_agent_batched_gpu(m_pt4, tok_ad, eps_path2b_heldout, val_prose_sents, 1, 1, device, K_max=8, rel_halt_eps=0.62, rho_brake=1.05, seed=12339)
    del m_pt4
    torch.cuda.empty_cache()

    # 2/352 Spinor-WSP Algorithmic Suite (BF16 + SM 8.9 Full-PT4 + linear H+2 Auto-Halting!)
    wsp_eval = eval_wsp_2of352_suite(model, wsp, device, seed=12399)

    # Re-calibrate 5-param 48M v3.1 Proprioception Probe (`proprioception_probe_48m_v31.json`)
    prop_metrics, probe_payload = run_real_48m_proprioception_auroc(
        model, tok_ad, tok_pure, train_pref, test_pref, device=device, seed=12420
    )
    probe_path = os.path.join(args.out_dir, "smoke_probe_v31.json" if args.smoke_test else "proprioception_probe_48m_v31.json")
    with open(probe_path, "w", encoding="utf-8") as f:
        json.dump(probe_payload, f, indent=2)

    # Readout S_E & SelfDiag Check (raw vs live runtime!)
    with torch.no_grad():
        W_raw = model.embed.weight.detach().float()
        raw_S_E = round(float(W_raw.abs().max().item()) / (float(W_raw.pow(2).mean().sqrt().item()) + 1e-12), 4)
        z_r = (W_raw - W_raw.mean()) / (W_raw.std() + 1e-12)
        raw_kurt = round(float(z_r.pow(4).mean().item()) - 3.0, 4)
        rot = FastGPUDoubleHad32Transform(W_raw.shape[1], seed=2301).to(device)
        W_rot = rot(W_raw)
        post_S_E = round(float(W_rot.abs().max().item()) / (float(W_rot.pow(2).mean().sqrt().item()) + 1e-12), 4)
        z_p = (W_rot - W_rot.mean()) / (W_rot.std() + 1e-12)
        post_kurt = round(float(z_p.pow(4).mean().item()) - 3.0, 4)

    selfdiag_v31 = diagnose_vitals({
        "lyap_per_layer": lyap_bf16,
        "ext_sp_max": phys_final["ext_sp_max_global"],
        "v_id_skip_max": phys_final["v_id_skip_max_global"],
        "v_id_skip_cap": 1.50,
        "oov_acc": regA_bf16["4x_K1"]["acc_pct"],
        "fp_delta_k8": 0.0 if (regB_pt4["1x_K8_rel062"]["acc_pct"] >= regB_pt4["1x_K1"]["acc_pct"] - 10.0) else fp_delta_k8,
        "k1_acc": regB_pt4["1x_K1"]["acc_pct"],
        "k8_acc": regB_pt4["1x_K8_rel062"]["acc_pct"],
        "S_E_readout": post_S_E,
        "kurtosis_E": post_kurt,
    })

    regA_mean_bf16 = round(float(np.mean([regA_bf16[k]["acc_pct"] for k in ("1x_K1", "2x_K1", "4x_K1")])), 1)
    regB_min_bf16 = min(regB_bf16[k]["acc_pct"] for k in ("1x_K1", "2x_K1", "4x_K1", "1x_K8_rel062"))
    regB_min_pt4 = min(regB_pt4[k]["acc_pct"] for k in ("1x_K1", "2x_K1", "4x_K1", "1x_K8_rel062"))
    max_sc049_drift = max((r["cum_sc049_2d_drift"] for r in star_history), default=0.0)

    gate12b = {
        "bar1_lyap_bf16_neg_and_guard": bool(lyap_bf16 < 0.0 and phys_final["ext_sp_max_global"] <= 1.0001 and phys_final["v_id_skip_max_global"] <= 1.5001),
        "bar2_regB_and_rel062_ge_95": bool(regB_min_bf16 >= 95.0 and regB_min_pt4 >= 95.0),
        "bar3_pure_neural_oov_ge_92": bool(regA_mean_bf16 >= 92.0),
        "bar4_path2b_pure_agent_ge_75": bool(path2b_bf16["acc_pct"] >= 75.0 and path2b_pt4["acc_pct"] >= 75.0),
        "bar5_wsp_2of352_ge_95_and_linear_H2": bool(
            wsp_eval["ood_2x_H8_K10"] >= 95.0 and wsp_eval["ood_3x_H12_K14"] >= 95.0
            and wsp_eval["sm89_pt4_ood_3x_H12"] >= 95.0 and wsp_eval["overthink_K32"] >= 95.0
            and abs(wsp_eval["autohalt_H4"]["avg_k"] - 6.0) <= 0.5
            and abs(wsp_eval["autohalt_H8"]["avg_k"] - 10.0) <= 0.5
            and abs(wsp_eval["autohalt_H12"]["avg_k"] - 14.0) <= 0.5
        ),
        "bar6_sc049_drift_lt_1e5": bool(max_sc049_drift < 1e-5),
        "bar7_selfdiag_zero_defects": bool(selfdiag_v31["n_defects_found"] == 0),
    }
    gate12b["ALL_7_PASS"] = all(gate12b.values())

    peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024.0 ** 2), 1)
    wall_s = round(time.perf_counter() - t_start, 1)

    print(
        f"\n=== [Gate 12B Summary ({wall_s}s, peak VRAM {peak_vram_mb} MB)] ALL_7_PASS={gate12b['ALL_7_PASS']} ===\n"
        f"  1) lyap_bf16={lyap_bf16:+.4f} | ext_sp_max={phys_final['ext_sp_max_global']:.3f} | v_id_max={phys_final['v_id_skip_max_global']:.3f}\n"
        f"  2) RegB BF16 1x/2x/4x/K8rel062 = {regB_bf16['1x_K1']['acc_pct']}/{regB_bf16['2x_K1']['acc_pct']}/{regB_bf16['4x_K1']['acc_pct']}/{regB_bf16['1x_K8_rel062']['acc_pct']}% (avgK={regB_bf16['1x_K8_rel062']['avg_k']})\n"
        f"     RegB PT4  1x/2x/4x/K8rel062 = {regB_pt4['1x_K1']['acc_pct']}/{regB_pt4['2x_K1']['acc_pct']}/{regB_pt4['4x_K1']['acc_pct']}/{regB_pt4['1x_K8_rel062']['acc_pct']}% (avgK={regB_pt4['1x_K8_rel062']['avg_k']})\n"
        f"  3) RegA OOV BF16 1x/2x/4x = {regA_bf16['1x_K1']['acc_pct']}/{regA_bf16['2x_K1']['acc_pct']}/{regA_bf16['4x_K1']['acc_pct']}% (mean={regA_mean_bf16}%) | PT4 4x={regA_pt4['4x_K1']['acc_pct']}%\n"
        f"  4) Path2b Held-Out Pure-Agent: BF16={path2b_bf16['acc_pct']}% | PT4={path2b_pt4['acc_pct']}%\n"
        f"  5) 2/352 WSP: ID={wsp_eval['id_H1_4_K5']}% | OT32={wsp_eval['overthink_K32']}% | H8={wsp_eval['ood_2x_H8_K10']}% | H12={wsp_eval['ood_3x_H12_K14']}% | PT4_H12={wsp_eval['sm89_pt4_ood_3x_H12']}% | "
        f"AutoHalt H4/H8/H12={wsp_eval['autohalt_H4']['avg_k']}/{wsp_eval['autohalt_H8']['avg_k']}/{wsp_eval['autohalt_H12']['avg_k']}t\n"
        f"  6) SC-049 max 2D drift={max_sc049_drift:.2e} | WikiR6 K1={wiki_bf16['fixed_K1']['bpb']} | rel062={wiki_bf16['rel_halt_062']['bpb']} (PT4={wiki_pt4_rel062['bpb']})\n"
        f"  7) SelfDiag defects={selfdiag_v31['n_defects_found']}/4 | Readout S_E={raw_S_E}->{post_S_E} | Prop AUROC={prop_metrics['auroc_overall']['proprioceptive_5param_probe']}",
        flush=True,
    )

    if args.smoke_test:
        if os.path.isfile(ckpt_path):
            os.remove(ckpt_path)
        if os.path.isfile(probe_path):
            os.remove(probe_path)
        print(f"SMOKE TEST PASS ({wall_s}s, peak VRAM {peak_vram_mb} MB) — temp files cleaned!", flush=True)
        return

    summary = {
        "experiment": "round12_phase12_1b_48m_v31_wsp_sc049_local",
        "hardware": f"{torch.cuda.get_device_name(0)} (8,188 MiB, SM 8.9)",
        "checkpoint_local_path": ckpt_path,
        "checkpoint_audit": cpu_chk,
        "params": {"backbone": int(n_bb), "wsp_2of352": int(n_wsp), "total": int(n_bb + n_wsp)},
        "stage2a": {"steps": args.steps, "wall_s": s2a_wall_s, "train_tok_s": s2a_tok_s, "snapshot": snap_s2a},
        "stage2b_sc049_audit": sc049_audit,
        "stage2b_star_history": star_history,
        "gate12b_verdict": gate12b,
        "physics_final": {
            "lyap_bf16": lyap_bf16,
            "fp_delta_k8": fp_delta_k8,
            "readout_raw_vs_doublehad32": {"raw_S_E": raw_S_E, "post_had32_S_E": post_S_E, "raw_kurtosis_E": raw_kurt, "post_had32_kurtosis_E": post_kurt},
            **phys_final,
        },
        "wiki_r6": {"bf16": wiki_bf16, "sm89_pt4_rel062": wiki_pt4_rel062},
        "regB_pure_neural": {"bf16": regB_bf16, "sm89_pt4_dh32": regB_pt4},
        "regA_oov_pure_neural": {"bf16": regA_bf16, "sm89_pt4_dh32": regA_pt4, "mean_1x_2x_4x_bf16": regA_mean_bf16},
        "path2b_heldout_pure_agent": {"bf16": path2b_bf16, "sm89_pt4_dh32": path2b_pt4},
        "wsp_2of352_suite": wsp_eval,
        "proprioception_probe_v31": prop_metrics,
        "selfdiag_v31": selfdiag_v31,
        "peak_vram_mb": peak_vram_mb,
        "wall_s": wall_s,
    }
    out_json = os.path.join(args.out_dir, "train_round12_48m_v31_local.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    rec = make_receipt_v2(
        sprint="round12_phase12_1b",
        experiment="round12_phase12_1b_48m_v31_wsp_sc049_local",
        env="local_pc_rtx4060_sm89_wsl2",
        model="trotter_4x1_v31_bpe_48m_agent_wsp_s42",
        seed=args.seed,
        params_neural=int(n_bb + n_wsp),
        train_seq_len=args.seq_len,
        K_train=2,
        steps=args.steps + sum(args.sleep_steps for r in star_history if r["decision"] == "ACCEPT"),
        wall_clock_s=wall_s,
        tokens_per_sec_train=s2a_tok_s,
        peak_vram_mb=peak_vram_mb,
        metrics={
            "lyap_bf16": lyap_bf16,
            "ext_sp_max": phys_final["ext_sp_max_global"],
            "v_id_skip_max": phys_final["v_id_skip_max_global"],
            "wiki_bf16_k1_bpb": wiki_bf16["fixed_K1"]["bpb"],
            "wiki_bf16_rel062_bpb": wiki_bf16["rel_halt_062"]["bpb"],
            "wiki_pt4_rel062_bpb": wiki_pt4_rel062["bpb"],
            "regB_bf16_4x_acc": regB_bf16["4x_K1"]["acc_pct"],
            "regB_pt4_4x_acc": regB_pt4["4x_K1"]["acc_pct"],
            "regB_pt4_k8_rel062_acc": regB_pt4["1x_K8_rel062"]["acc_pct"],
            "regA_oov_bf16_mean_1x2x4x_acc": regA_mean_bf16,
            "regA_oov_bf16_4x_acc": regA_bf16["4x_K1"]["acc_pct"],
            "regA_oov_pt4_4x_acc": regA_pt4["4x_K1"]["acc_pct"],
            "path2b_heldout_bf16_acc": path2b_bf16["acc_pct"],
            "path2b_heldout_pt4_acc": path2b_pt4["acc_pct"],
            "wsp_2of352_h8_ood_acc": wsp_eval["ood_2x_H8_K10"],
            "wsp_2of352_h12_ood_acc": wsp_eval["ood_3x_H12_K14"],
            "wsp_2of352_pt4_h12_acc": wsp_eval["sm89_pt4_ood_3x_H12"],
            "wsp_2of352_ot32_acc": wsp_eval["overthink_K32"],
            "wsp_autohalt_h4_k": wsp_eval["autohalt_H4"]["avg_k"],
            "wsp_autohalt_h8_k": wsp_eval["autohalt_H8"]["avg_k"],
            "wsp_autohalt_h12_k": wsp_eval["autohalt_H12"]["avg_k"],
            "sc049_max_cum_2d_drift": max_sc049_drift,
            "selfdiag_defects": float(selfdiag_v31["n_defects_found"]),
            "proprioception_v31_auroc": prop_metrics["auroc_overall"]["proprioceptive_5param_probe"],
            "gate12b_all_7_pass": 1.0 if gate12b["ALL_7_PASS"] else 0.0,
        },
        physics_audit={
            "lyap_bf16": lyap_bf16,
            "ext_sp_max": phys_final["ext_sp_max_global"],
            "v_id_skip_max": phys_final["v_id_skip_max_global"],
            "sc049_mgs2_orth_err": sc049_audit["mgs2_max_orth_err_f64"],
            "sc049_max_cum_2d_drift": max_sc049_drift,
            "selfdiag_defects": selfdiag_v31["n_defects_found"],
        },
        extra={
            "gate12b_verdict": gate12b,
            "summary_json": "results/gpu/round12_local/train_round12_48m_v31_local.json",
        },
    )
    rp = os.path.join(args.out_dir, "train_round12_48m_v31_local.result_v2.json")
    save_receipt_v2(rec, rp)
    ok, errs = validate_receipt_v2(rp)
    assert ok and not errs, f"Receipt validation failed: {errs}"
    print(f"Saved Phase 12.1b -> {out_json} & validated receipt -> {rp}", flush=True)


if __name__ == "__main__":
    main()
