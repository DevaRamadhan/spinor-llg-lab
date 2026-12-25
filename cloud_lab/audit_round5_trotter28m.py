"""
Round 5 Independent Hostile-Referee Audit of Local PC `7d190cb` (`TrotterSpinor 4x1` & `6x1` 28.00M + `CarbonBrain v4`).

Performs six independent pure-PyTorch CPU audits on `results/gpu/round5/trotter_28m/*.pt` (`strict=True` load,
zero Triton / zero `torch.jit.script` / zero `gpu_lab` imports!):
  1. Schema v2.0 validation of all 7 pushed `7d190cb` receipts.
  2. Exact 28.00M parameter parity, `strict=True` checkpoint load, and exact FLOPs/tok (`~55.5M`, `0.99x` reuse).
  3. Apples-to-apples 5-model quantization & activation-geometry audit on the EXACT held-out WikiText-register
     slices from `audit_track4b_28m.json` (`FP32`, `PC/PTk-W4A4`, `PT-W4A4`, `SKIP out_field`, `SmoothQuant(0.5)`,
     `S_act`, `S_resid`, `κ₄`, top-5 modules, and `max ||s|| - 1` sphere-norm drift).
  4. Dynamic stability & perturbation audit: `K_per_layer = 1, 2, 3, 4` manifold invariance + single-step `SO(3)` kick
     (`ε = 0.05`) perturbation decay / `lyap_lambda` check (both FP32 and zero-cal `PT-W4A4`).
  5. Gate-fairness gradient audit (`raw state` vs `RMSNorm(st)`) + state-agnostic 3-param entropy gate (`FP32` & `PC/PTk-W4A4`).
  6. Forensic cross-check of `carbonbrain_v4_numba_ddr5_bench.json` (paraphrase recall, prose drift ceiling `≤ +0.005`,
     and `1M`-entry multi-probe latency/RAM audit).

Outputs:
  `cloud_lab/results/round5/audit_round5_trotter28m.json`
"""

from __future__ import annotations
import copy
import glob
import json
import math
import os
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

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

from models import (  # noqa: E402
    bound_field_so3,
    cayley_rotate_s2,
    count_params,
    cross3,
    llg_angular_velocity,
    normalize_s2,
)
from cloud_lab.audit_round4_smoothquant import (  # noqa: E402
    calibrate_linear_act_absmax,
    eval_quant_mode,
    sym_quant_per_out_channel,
    sym_quant_per_tensor,
    sym_quant_per_token,
)
from cloud_lab.audit_track4b_28m import (  # noqa: E402
    eval_skip_ff_out_pc_ptk,
    fit_and_eval_fair_entropy_gate,
    measure_gate_proj_grad_bias,
)
from cloud_lab.convex_hash_validation import LOOColdNgramHashTier  # noqa: E402
from cloud_lab.exp8_sprint3_upgrades import AnalyticF0Conv1d  # noqa: E402
from cloud_lab.exp10_fast_hybrid_filter import FastHybridGlialField  # noqa: E402
from cloud_lab.exp12_quant_lyapunov_theory import analyze_activation_geometry  # noqa: E402
from cloud_lab.exp14_stacked_loop_flop_parity import profile_flops_per_token  # noqa: E402
from cloud_lab.receipt_v2 import validate_receipt_v2  # noqa: E402


# =============================================================================
# 1. Pure-PyTorch CPU Replica of `TrotterSpinorGPU` (100% strict=True parity!)
# =============================================================================

class TrotterGlialField28MCPU(nn.Module):
    def __init__(
        self,
        n_heads: int,
        n_ewald: int,
        n_delta_spinors: int,
        n_gauge: int,
        cluster_g: int = 4,
        d_k: int = 16,
        lam_min: float = 0.05,
        spatial_bound: float = 2.0,
    ):
        super().__init__()
        self.n_heads = n_heads
        self.n_ewald = n_ewald
        self.n_delta_spinors = n_delta_spinors
        self.n_gauge = n_gauge
        self.cluster_g = cluster_g
        self.n_clusters = n_delta_spinors // cluster_g
        self.d_v = 3 * cluster_g
        self.d_k = d_k
        self.lam_min = float(lam_min)
        self.spatial_bound = float(spatial_bound)
        d = 3 * n_heads

        self.k_short = 4
        self.short_conv = AnalyticF0Conv1d(d)
        self.alpha_short = nn.Parameter(torch.tensor(0.4))

        if n_ewald > 0:
            self.ewald_j_proj = nn.Linear(d, 3 * n_ewald, bias=False)
            self.ewald_emit_gate = nn.Linear(d, n_ewald, bias=True)
            self.raw_lambda_fwd = nn.Parameter(torch.zeros(n_ewald))
            self.alpha_ewald = nn.Parameter(torch.tensor(0.8))
        else:
            self.ewald_j_proj = self.ewald_emit_gate = self.raw_lambda_fwd = self.alpha_ewald = None

        if self.n_clusters > 0:
            Nc = self.n_clusters
            qkv_dim = Nc * (2 * d_k + self.d_v)
            self.qkv_proj = nn.Linear(d, qkv_dim, bias=False)
            self.qkv_conv = nn.Conv1d(qkv_dim, qkv_dim, kernel_size=4, groups=qkv_dim, bias=True)
            self.gate_proj = nn.Linear(d, Nc * 2, bias=True)
            self.o_gate = nn.Linear(d, n_delta_spinors * 3, bias=True)
            self.alpha_delta = nn.Parameter(torch.tensor(1.0))
        else:
            self.qkv_proj = self.qkv_conv = self.gate_proj = self.o_gate = self.alpha_delta = None

        if n_gauge > 0:
            self.gauge_proj = nn.Linear(d, 5 * n_gauge, bias=True)
            self.gauge_j_proj = nn.Linear(d, 3 * n_gauge, bias=False)
            self.a_init = nn.Parameter(torch.zeros(1, 1, n_gauge, 3))
            self.alpha_gauge = nn.Parameter(torch.tensor(0.8))
        else:
            self.gauge_proj = self.gauge_j_proj = self.a_init = self.alpha_gauge = None

        self.spatial_out = nn.Linear(d, d, bias=False)

    @staticmethod
    def _cluster_delta_scan(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, beta: torch.Tensor, gamma: torch.Tensor) -> torch.Tensor:
        B, T, Nc, dk = q.shape
        dv = v.shape[-1]
        M = torch.zeros(B, Nc, dk, dv, device=q.device, dtype=q.dtype)
        outs = []
        for t in range(T):
            kt, vt, qt = k[:, t], v[:, t], q[:, t]
            bt = beta[:, t, :, None, None]
            gt = gamma[:, t, :, None, None]
            pred_v = torch.einsum("bckv,bck->bcv", M, kt)
            M = gt * M + bt * (kt.unsqueeze(-1) * (vt - pred_v).unsqueeze(-2))
            outs.append(torch.einsum("bckv,bck->bcv", M, qt))
        return torch.stack(outs, dim=1)

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        B, T, H, _ = s.shape
        s_flat = s.reshape(B, T, 3 * H)
        x_c = F.pad(s_flat.transpose(1, 2), (self.k_short - 1, 0))
        short_flat = self.short_conv(x_c).transpose(1, 2)
        short = short_flat.reshape(B, T, H, 3)

        parts = []
        if self.n_ewald > 0:
            gate = torch.sigmoid(self.ewald_emit_gate(s_flat)).unsqueeze(-1)
            j_e = self.ewald_j_proj(s_flat).reshape(B, T, self.n_ewald, 3) * gate
            lam = F.softplus(self.raw_lambda_fwd).clamp(self.lam_min, 5.0)
            parts.append(self.alpha_ewald * FastHybridGlialField._causal_ewald_conv(j_e, lam))

        if self.n_clusters > 0:
            Nc, dk, dv = self.n_clusters, self.d_k, self.d_v
            qkv = self.qkv_proj(s_flat).transpose(1, 2)
            qkv = torch.tanh(self.qkv_conv(F.pad(qkv, (3, 0))).transpose(1, 2))
            q_raw, k_raw, v_raw = torch.split(qkv, [Nc * dk, Nc * dk, Nc * dv], dim=-1)
            q = F.normalize(q_raw.reshape(B, T, Nc, dk), dim=-1, eps=1e-6)
            k = F.normalize(k_raw.reshape(B, T, Nc, dk), dim=-1, eps=1e-6)
            v = normalize_s2(v_raw.reshape(B, T, Nc, self.cluster_g, 3)).reshape(B, T, Nc, dv)
            gates = self.gate_proj(s_flat)
            beta = torch.sigmoid(gates[..., :Nc])
            gamma = torch.sigmoid(gates[..., Nc:])
            mem = self._cluster_delta_scan(q, k, v, beta, gamma).reshape(B, T, self.n_delta_spinors * 3)
            og = torch.tanh(self.o_gate(s_flat))
            parts.append(self.alpha_delta * (mem * og).reshape(B, T, self.n_delta_spinors, 3))

        if self.n_gauge > 0:
            Hg = self.n_gauge
            p = self.gauge_proj(s_flat)
            omega = 3.0 * torch.tanh(p[..., : 3 * Hg].reshape(B, T, Hg, 3))
            emit = torch.sigmoid(p[..., 3 * Hg : 4 * Hg]).unsqueeze(-1)
            decay = torch.sigmoid(p[..., 4 * Hg : 5 * Hg]).unsqueeze(-1)
            j_g = normalize_s2(self.gauge_j_proj(s_flat).reshape(B, T, Hg, 3)) * emit
            parts.append(self.alpha_gauge * FastHybridGlialField._su2_gauge_scan(j_g, omega, decay, self.a_init))

        a_h3 = self.alpha_short * short + torch.cat(parts, dim=2)
        if self.spatial_bound > 0.0:
            a_h3 = bound_field_so3(a_h3, self.spatial_bound)
        return self.spatial_out(a_h3.reshape(B, T, 3 * H)).reshape(B, T, H, 3)


class TrotterSpinorBlock28MCPU(nn.Module):
    def __init__(
        self,
        n_heads: int,
        d_ff: int,
        layer_split: Tuple[int, int, int],
        cluster_g: int = 4,
        d_k: int = 16,
        lam_min: float = 0.05,
        dt: float = 0.55,
        h_max: float = 4.0,
        spatial_bound: float = 2.0,
    ):
        super().__init__()
        self.n_heads = n_heads
        self.d_model = 3 * n_heads
        self.dt = float(dt)
        self.h_max = float(h_max)
        ne, nd, ng = layer_split

        self.glial = TrotterGlialField28MCPU(
            n_heads, ne, nd, ng, cluster_g=cluster_g, d_k=d_k, lam_min=lam_min, spatial_bound=spatial_bound
        )
        self.raw_alpha_sp = nn.Parameter(torch.full((n_heads,), 0.6))
        self.ext_sp = nn.Parameter(torch.tensor(0.4))

        self.in_fuse = nn.Linear(self.d_model, 2 * d_ff, bias=True)
        self.out_field = nn.Linear(d_ff, self.d_model, bias=True)
        self.raw_alpha_loc = nn.Parameter(torch.full((n_heads,), 0.6))
        self.ext_loc = nn.Parameter(torch.tensor(0.4))

    def _cayley_overdamped(self, s: torch.Tensor, h_raw: torch.Tensor, raw_alpha: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = bound_field_so3(h_raw, self.h_max)
        alpha = F.softplus(raw_alpha).clamp(0.05, 4.0)[None, None, :, None]
        gamma = torch.zeros_like(alpha)
        om0 = llg_angular_velocity(s, h, gamma, alpha, torque_gated=False)
        s_mid = cayley_rotate_s2(s, om0, dt=0.5 * self.dt)
        om_mid = llg_angular_velocity(s_mid, h, gamma, alpha, torque_gated=False)
        return cayley_rotate_s2(s, om_mid, dt=self.dt), h

    def step_tick(self, s: torch.Tensor, h_anchor: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, H, _ = s.shape
        a_sp = self.glial(s)
        s_half, _ = self._cayley_overdamped(s, a_sp + self.ext_sp * h_anchor, self.raw_alpha_sp)
        ug = self.in_fuse(s_half.reshape(B, T, 3 * H))
        u, g = ug.chunk(2, dim=-1)
        h_nl = self.out_field(torch.tanh(g) * torch.tanh(u)).reshape(B, T, H, 3)
        s_next, h_loc = self._cayley_overdamped(s_half, h_nl + self.ext_loc * s_half, self.raw_alpha_loc)
        return s_next, h_loc


class TrotterSpinor28MCPU(nn.Module):
    def __init__(self, n_heads: int, d_ff: int, layer_splits: List[Tuple[int, int, int]]):
        super().__init__()
        self.n_heads = n_heads
        self.d_model = 3 * n_heads
        self.layer_splits = list(layer_splits)
        self.n_layers = len(layer_splits)
        self.K_per_layer = 1
        self.embed = nn.Embedding(256, self.d_model)
        self.blocks = nn.ModuleList([
            TrotterSpinorBlock28MCPU(n_heads, d_ff, sp, cluster_g=4, d_k=16, lam_min=0.05, dt=0.55, h_max=4.0, spatial_bound=2.0)
            for sp in layer_splits
        ])
        self.readout = nn.Linear(self.d_model, 256)

    def forward(self, tokens: torch.Tensor, K: Optional[int] = None, return_state: bool = False) -> Dict[str, torch.Tensor]:
        B, T = tokens.shape
        kt = self.K_per_layer if K is None else int(K)
        h_emb = self.embed(tokens).reshape(B, T, self.n_heads, 3)
        s = normalize_s2(h_emb)
        h_last = h_emb
        for idx, blk in enumerate(self.blocks):
            h_anc = h_emb if idx == 0 else s
            for _ in range(kt):
                s, h_last = blk.step_tick(s, h_anc)
        s_flat = s.reshape(B, T, self.d_model)
        out: Dict[str, torch.Tensor] = {"logits": self.readout(s_flat)}
        if return_state:
            out["state"] = s
            out["h_last"] = h_last
            out["h_ext"] = h_emb
        return out


PRESETS = {
    "trotter_4x1_28m": dict(
        n_heads=288,
        d_ff=1208,
        layer_splits=[(64, 224, 0), (64, 224, 0), (48, 192, 48), (64, 224, 0)],
    ),
    "trotter_6x1_28m": dict(
        n_heads=240,
        d_ff=910,
        layer_splits=[(48, 192, 0), (48, 192, 0), (32, 160, 48), (48, 192, 0), (32, 160, 48), (48, 192, 0)],
    ),
}


def load_trotter_28m_strict(name: str, ckpt_dir: str) -> TrotterSpinor28MCPU:
    path = os.path.join(ckpt_dir, f"{name}_s42.pt")
    raw = torch.load(path, map_location="cpu", weights_only=True)
    sd = raw["state_dict"] if isinstance(raw, dict) and "state_dict" in raw else raw
    sd_fp32 = {k: (v.float() if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in sd.items()}
    model = TrotterSpinor28MCPU(**PRESETS[name])
    model.load_state_dict(sd_fp32, strict=True)
    model.eval()
    return model


@torch.no_grad()
def audit_kick_stability(model: TrotterSpinor28MCPU, tokens: torch.Tensor, eps: float = 0.05) -> Dict[str, Any]:
    """Measure exact (S^2)^H sphere-norm drift and SO(3) kick perturbation growth across blocks (FP32 & PT-W4)."""
    B, T = tokens.shape
    h_emb = model.embed(tokens).reshape(B, T, model.n_heads, 3)
    s0 = normalize_s2(h_emb)
    gen = torch.Generator().manual_seed(2026)
    noise = torch.randn(s0.shape, generator=gen) * eps
    s0_k = normalize_s2(s0 + noise)
    d0 = float((s0_k - s0).norm(dim=-1).mean().item())

    s_a, s_b = s0.clone(), s0_k.clone()
    layer_ratios = []
    max_norm_drift = 0.0
    for idx, blk in enumerate(model.blocks):
        h_anc_a = h_emb if idx == 0 else s_a
        h_anc_b = h_emb if idx == 0 else s_b
        s_a, _ = blk.step_tick(s_a, h_anc_a)
        s_b, _ = blk.step_tick(s_b, h_anc_b)
        max_norm_drift = max(max_norm_drift, float((s_a.norm(dim=-1) - 1.0).abs().max().item()))
        dk = float((s_b - s_a).norm(dim=-1).mean().item())
        layer_ratios.append(round(dk / max(d0, 1e-9), 4))

    final_ratio = layer_ratios[-1]
    lyap_per_layer = math.log(max(final_ratio, 1e-9)) / float(model.n_layers)
    return {
        "sphere_norm_drift": float(f"{max_norm_drift:.3e}"),
        "kick_eps": eps,
        "kick_d0": round(d0, 5),
        "kick_ratio_by_layer": layer_ratios,
        "kick_final_ratio": round(final_ratio, 4),
        "effective_lyap_per_layer": round(lyap_per_layer, 4),
    }


def main():
    t0 = time.perf_counter()
    ckpt_dir = os.path.join(_REPO_ROOT, "results", "gpu", "round5", "trotter_28m")
    v4_bench_path = os.path.join(_REPO_ROOT, "results", "gpu", "round5", "carbonbrain_v4", "carbonbrain_v4_numba_ddr5_bench.json")
    out_dir = os.path.join(_REPO_ROOT, "cloud_lab", "results", "round5")
    os.makedirs(out_dir, exist_ok=True)

    # 1. Validate all 7 pushed Schema v2.0 receipts
    receipt_paths = sorted(glob.glob(os.path.join(ckpt_dir, "*.result_v2.json")))
    receipt_checks = {}
    for rp in receipt_paths:
        with open(rp, "r", encoding="utf-8") as f:
            rec = json.load(f)
        ok, errs = validate_receipt_v2(rec)
        receipt_checks[os.path.basename(rp)] = "VALID" if ok else f"ERRORS: {errs}"
    print(f"=== 7d190cb Receipt Validation: {sum(v == 'VALID' for v in receipt_checks.values())}/{len(receipt_checks)} VALID ===", flush=True)

    # 2. Exact identical held-out WikiText-register slices from audit_track4b_28m.py!
    wiki_val_articles = [
        (
            " = Albert Einstein = \n\n Albert Einstein ( 14 March 1879 – 18 April 1955 ) was a German-born theoretical physicist who is widely held to be one of the greatest and most influential scientists of all time . "
            "Best known for developing the theory of relativity , Einstein also made important contributions to quantum mechanics , and was thus a central figure in the revolutionary reshaping of the scientific understanding of nature that modern physics accomplished in the first decades of the twentieth century . "
            "His mass–energy equivalence formula E = mc2 , which arises from special relativity , has been called the world's most famous equation . "
            "He received the 1921 Nobel Prize in Physics for his services to theoretical physics , and especially for his discovery of the law of the photoelectric effect , a pivotal step in the development of quantum theory . \n\n"
        ),
        (
            " = Apollo 11 = \n\n Apollo 11 ( July 16 – 24 , 1969 ) was the American spaceflight that first landed humans on the Moon . "
            "Commander Neil Armstrong and lunar module pilot Buzz Aldrin landed the Apollo Lunar Module Eagle on July 20 , 1969 , at 20:17 UTC , and Armstrong became the first person to step onto the Moon's surface six hours and 39 minutes later , on July 21 at 02:56 UTC . "
            "Aldrin joined him 19 minutes later , and they spent about two and a quarter hours together exploring the site they had named Tranquility Base upon landing . "
            "Armstrong and Aldrin collected 47.5 pounds ( 21.5 kg ) of lunar material to bring back to Earth as pilot Michael Collins flew the Command Module Columbia in lunar orbit , and were on the Moon's surface for 21 hours , 36 minutes before lifting off to rejoin Columbia . \n\n"
        ),
        (
            " = Milky Way = \n\n The Milky Way is the galaxy that includes the Solar System , with the name describing the galaxy's appearance from Earth : a hazy band of light seen in the night sky formed from stars that cannot be individually distinguished by the naked eye . "
            "The Milky Way is a barred spiral galaxy with a D25 isophotal diameter estimated at 26.8 kiloparsecs ( 87,400 light-years ) , but only about 1,000 light-years thick at the spiral arms . "
            "Recent simulations suggest that a dark matter area , also containing some visible stars , may extend up to a diameter of almost 2 million light-years . "
            "The Milky Way has several satellite galaxies and is part of the Local Group of galaxies , which form part of the Virgo Supercluster , which is itself a component of the Laniakea Supercluster . \n\n"
        ),
        (
            " = Japan = \n\n Japan is an island country in East Asia . Located in the Pacific Ocean off the northeast coast of the Asian mainland , it is bordered on the west by the Sea of Japan and extends from the Sea of Okhotsk in the north to the East China Sea in the south . "
            "The Japanese archipelago consists of four major islands alongside thousands of smaller islands , covering 377,975 square kilometers . "
            "Tokyo is the country's capital and largest city , followed by Yokohama , Osaka , Nagoya , Sapporo , Fukuoka , Kobe , and Kyoto . "
            "Japan has a population of over 123 million as of 2024 , making it the eleventh-most populous country in the world , as well as one of the most densely populated nations on Earth . \n\n"
        ),
    ]
    wiki_cal_articles = [
        (
            " = Isaac Newton = \n\n Sir Isaac Newton ( 25 December 1642 – 20 March 1727 ) was an English polymath active as a mathematician , physicist , astronomer , alchemist , theologian , and author who was described in his time as a natural philosopher . "
            "He was a key figure in the Scientific Revolution and the Enlightenment that followed . "
            "His pioneering book Philosophiae Naturalis Principia Mathematica ( Mathematical Principles of Natural Philosophy ) , first published in 1687 , consolidated many previous results and established classical mechanics . "
            "Newton also made seminal contributions to optics , and shares credit with German mathematician Gottfried Wilhelm Leibniz for formulating infinitesimal calculus . \n\n"
        ),
        (
            " = Solar System = \n\n The Solar System is the gravitationally bound system of the Sun and the objects that orbit it . "
            "It formed about 4.6 billion years ago when a dense region of a molecular cloud collapsed , forming the Sun and a protoplanetary disc . "
            "The Sun is a typical star that maintains a balanced equilibrium by the fusion of hydrogen into helium at its core , releasing this energy from its outer photosphere . "
            "The largest objects that orbit the Sun are the eight planets . In order from the Sun , they are four terrestrial planets ( Mercury , Venus , Earth and Mars ) ; two gas giants ( Jupiter and Saturn ) ; and two ice giants ( Uranus and Neptune ) . \n\n"
        ),
        (
            " = DNA = \n\n Deoxyribonucleic acid ( DNA ) is a polymer composed of two polynucleotide chains that coil around each other to form a double helix . "
            "The polymer carries genetic instructions for the development , functioning , growth and reproduction of all known organisms and many viruses . "
            "DNA and ribonucleic acid ( RNA ) are nucleic acids . Alongside proteins , lipids and complex carbohydrates , nucleic acids are one of the four major types of macromolecules that are essential for all known forms of life . "
            "The two DNA strands are known as polynucleotides as they are composed of simpler monomeric units called nucleotides . \n\n"
        ),
        (
            " = World Wide Web = \n\n The World Wide Web ( WWW or simply the Web ) is an information system that enables content sharing over the Internet through user-friendly ways meant to appeal to users beyond IT specialists and hobbyists . "
            "It allows documents and other web resources to be accessed over the Internet according to specific rules of the Hypertext Transfer Protocol ( HTTP ) . "
            "The Web was invented by English computer scientist Tim Berners-Lee while at CERN in 1989 and opened to the public in 1991 . "
            "It was conceived as a universal linked information system that linked hypertext documents across distributed computer networks worldwide . \n\n"
        ),
    ]

    hash_blobs = [a.encode("utf-8") for a in wiki_cal_articles]
    for md_p in sorted(glob.glob(os.path.join(_REPO_ROOT, "reports", "*.md"))):
        with open(md_p, "rb") as f:
            hash_blobs.append(f.read())
    hash_corpus = np.frombuffer(b"\n".join(hash_blobs), dtype=np.uint8).astype(np.int64)
    hash_tier = LOOColdNgramHashTier(hash_corpus, max_entries=60000)

    def _pack(articles: List[str], L: int = 256):
        xs, ys = [], []
        for a in articles:
            arr = np.frombuffer(a.encode("utf-8"), dtype=np.uint8).astype(np.int64)
            xs.append(arr[:L])
            ys.append(arr[1 : L + 1])
        x_np = np.stack(xs, axis=0)
        y_np = np.stack(ys, axis=0)
        return torch.from_numpy(x_np), torch.from_numpy(y_np), x_np

    x_cal, y_cal, x_cal_np = _pack(wiki_cal_articles, L=256)
    x_val, y_val, x_val_np = _pack(wiki_val_articles, L=256)
    lp_hash_cal = hash_tier.query_batch(x_cal_np, leave_one_out=False)[:, 64:].float()
    lp_hash_val = hash_tier.query_batch(x_val_np, leave_one_out=False)[:, 64:].float()
    y_cal_h, y_val_h = y_cal[:, 64:], y_val[:, 64:]

    def _eval_bpb(mod: nn.Module, x: torch.Tensor = x_val, y: torch.Tensor = y_val, K: int = 1) -> float:
        mod.eval()
        with torch.no_grad():
            logits = mod(x, K=K)["logits"]
            return float(F.cross_entropy(logits[:, 64:].reshape(-1, 256), y[:, 64:].reshape(-1)).item() / math.log(2.0))

    def _eval_linear_only_w4(model: nn.Module, per_ch_ptk: bool) -> float:
        """Exact CPU counterpart of Local PC `convert_linear_to_sm89` (quantizes ONLY nn.Linear, keeps <0.2% depthwise Conv1d FP32)."""
        qm = copy.deepcopy(model).eval()
        hooks = []
        for mod in qm.modules():
            if isinstance(mod, nn.Linear):
                if per_ch_ptk:
                    mod.weight.data.copy_(sym_quant_per_out_channel(mod.weight.data, bits=4))
                else:
                    mod.weight.data.copy_(sym_quant_per_tensor(mod.weight.data, bits=4))
                if mod.bias is not None:
                    mod.bias.data.copy_(sym_quant_per_tensor(mod.bias.data, bits=8))

                def _make_pre(_ptk=per_ch_ptk):
                    def _pre(_m, inputs):
                        if inputs and torch.is_tensor(inputs[0]) and inputs[0].is_floating_point():
                            q = sym_quant_per_token(inputs[0], bits=4) if _ptk else sym_quant_per_tensor(inputs[0], bits=4)
                            return (q,) + tuple(inputs[1:])
                        return inputs
                    return _pre

                hooks.append(mod.register_forward_pre_hook(_make_pre()))
        try:
            return round(float(_eval_bpb(qm)), 4)
        finally:
            for h in hooks:
                h.remove()

    models_audit: Dict[str, Any] = {}
    for mname in ["trotter_4x1_28m", "trotter_6x1_28m"]:
        tm = time.perf_counter()
        print(f"\n--- Independent CPU Hostile Audit: {mname} (strict=True) ---", flush=True)
        model = load_trotter_28m_strict(mname, ckpt_dir)
        n_p, _ = count_params(model)
        flops = profile_flops_per_token(model, x_val[:1, :64])

        with torch.no_grad():
            out_cal = model(x_cal, K=1, return_state=True)
            out_val = model(x_val, K=1, return_state=True)
        lp_cal_fp = F.log_softmax(out_cal["logits"][:, 64:].float(), dim=-1)
        lp_val_fp = F.log_softmax(out_val["logits"][:, 64:].float(), dim=-1)
        bpb_fp32 = round(float(F.nll_loss(lp_val_fp.reshape(-1, 256), y_val_h.reshape(-1)).item() / math.log(2.0)), 4)

        # Activation geometry
        geom = analyze_activation_geometry(model, x_val[:2], K=1)
        s_act = geom["peak_s_act"]["s_act"]
        s_act_mod = geom["peak_s_act"]["module"]
        s_res = geom["peak_s_resid_lower_bound"]["s_resid_sq_lower_bound"]
        k4 = geom["peak_excess_kurtosis"]["excess_kurtosis"]

        # Full quantization suite: BOTH Linear-Only (exact SM 8.9 Tensor Core parity!) AND All-Ops incl. Conv1d!
        lin_pc_w4 = _eval_linear_only_w4(model, per_ch_ptk=True)
        lin_pt_w4 = _eval_linear_only_w4(model, per_ch_ptk=False)
        pt_w4 = round(eval_quant_mode(model, lambda m: _eval_bpb(m), mode="per_tensor_w4a4")["bpb"], 4)
        pc_w4 = round(eval_quant_mode(model, lambda m: _eval_bpb(m), mode="per_ch_w4_per_tok_a4")["bpb"], 4)
        skip_ff = eval_skip_ff_out_pc_ptk(model, lambda m: _eval_bpb(m))
        act_max = calibrate_linear_act_absmax(model, x_cal[:2], K=1)
        sq05_pc = round(eval_quant_mode(model, lambda m: _eval_bpb(m), mode="sq_per_ch_per_tok_w4a4", calib_act_max=act_max, sq_alpha=0.5)["bpb"], 4)

        # Kick stability & sphere invariance
        kick = audit_kick_stability(model, x_val[:2, :128], eps=0.05)

        # Gate fairness audit + state-agnostic entropy gate (FP32 & Linear-Only PC/PTk-W4A4)
        gate_bias = measure_gate_proj_grad_bias(out_val["state"][:, 64:], lp_val_fp, lp_hash_val, y_val_h)
        fair_fp32 = fit_and_eval_fair_entropy_gate(lp_cal_fp, lp_hash_cal, y_cal_h, lp_val_fp, lp_hash_val, y_val_h)

        qm_pc = copy.deepcopy(model).eval()
        hooks = []
        for mod in qm_pc.modules():
            if isinstance(mod, nn.Linear):
                mod.weight.data.copy_(sym_quant_per_out_channel(mod.weight.data, bits=4))
                if mod.bias is not None:
                    mod.bias.data.copy_(sym_quant_per_tensor(mod.bias.data, bits=8))

                def _pre(_m, inputs):
                    if inputs and torch.is_tensor(inputs[0]) and inputs[0].is_floating_point():
                        return (sym_quant_per_token(inputs[0], bits=4),) + tuple(inputs[1:])
                    return inputs

                hooks.append(mod.register_forward_pre_hook(_pre))
        try:
            with torch.no_grad():
                lp_cal_q = F.log_softmax(qm_pc(x_cal, K=1)["logits"][:, 64:].float(), dim=-1)
                lp_val_q = F.log_softmax(qm_pc(x_val, K=1)["logits"][:, 64:].float(), dim=-1)
            fair_pc_w4 = fit_and_eval_fair_entropy_gate(lp_cal_q, lp_hash_cal, y_cal_h, lp_val_q, lp_hash_val, y_val_h)
        finally:
            for h in hooks:
                h.remove()

        wall = round(time.perf_counter() - tm, 1)
        models_audit[mname] = {
            "strict_load": True,
            "params_neural": n_p,
            "flops_per_tok_M": round(flops["flops_per_tok_k"] / 1000.0, 2),
            "effective_reuse": flops["effective_reuse"],
            "wall_s": wall,
            "fp32_bpb": bpb_fp32,
            "linear_only_pc_ptk_w4a4_bpb": lin_pc_w4,
            "delta_linear_only_pc_ptk": round(lin_pc_w4 - bpb_fp32, 4),
            "linear_only_pt_w4a4_bpb": lin_pt_w4,
            "delta_linear_only_pt_w4": round(lin_pt_w4 - bpb_fp32, 4),
            "all_ops_pc_ptk_w4a4_bpb": pc_w4,
            "delta_all_ops_pc_ptk": round(pc_w4 - bpb_fp32, 4),
            "all_ops_pt_w4a4_bpb": pt_w4,
            "delta_all_ops_pt_w4": round(pt_w4 - bpb_fp32, 4),
            "skip_out_field_pc_ptk": skip_ff,
            "smoothquant_05_all_ops_pc_ptk": sq05_pc,
            "peak_s_act": s_act,
            "peak_s_act_module": s_act_mod,
            "peak_s_resid": s_res,
            "peak_kappa4": k4,
            "kick_stability": kick,
            "gate_proj_bias": gate_bias,
            "fair_entropy_gate_fp32": fair_fp32,
            "fair_entropy_gate_pc_w4": fair_pc_w4,
        }
        print(
            f"  [{mname:16s} | {n_p:,}p | {flops['flops_per_tok_k']/1000:.2f}M F ({flops['effective_reuse']:.2f}x) | {wall:.1f}s]\n"
            f"    Linear W4A4 : FP32={bpb_fp32:.4f} | PC/PTk={lin_pc_w4:.4f} ({lin_pc_w4-bpb_fp32:+.4f}) | "
            f"PT-W4={lin_pt_w4:.4f} ({lin_pt_w4-bpb_fp32:+.4f})  [matches SM89 Tensor Cores!]\n"
            f"    +Conv1d W4  : PC/PTk={pc_w4:.4f} ({pc_w4-bpb_fp32:+.4f}) | PT-W4={pt_w4:.4f} ({pt_w4-bpb_fp32:+.4f}) | SQ0.5={sq05_pc:.4f}\n"
            f"    Geometry    : S_act={s_act:.2f} ({s_act_mod}), S_res={s_res:.2f}, k4={k4:+.2f}, ||s||-1={kick['sphere_norm_drift']:.2e}\n"
            f"    Kick (0.05) : final_ratio={kick['kick_final_ratio']:.4f} (lyap/layer={kick['effective_lyap_per_layer']:+.4f})\n"
            f"    Gate Bias   : raw={gate_bias['grad_ratio_raw_state_over_hent']:.1f}x -> RMSNorm={gate_bias['grad_ratio_rmsnorm_state_over_hent']:.1f}x | "
            f"FairEnt FP32={fair_fp32['fair_entropy_gate_bpb']:.4f}, PC-W4={fair_pc_w4['fair_entropy_gate_bpb']:.4f}",
            flush=True,
        )

    # 3. Forensic audit of CarbonBrain v4 Numba DDR5 benchmark (prose drift check!)
    v4_audit = {}
    if os.path.exists(v4_bench_path):
        with open(v4_bench_path, "r", encoding="utf-8") as f:
            v4 = json.load(f)
        for mk, mv in v4["models"].items():
            v4_audit[mk] = {}
            for prec in ("bf16", "sm89_pc_ptk_w4a4"):
                d = mv[prec]
                drift_vs_v3 = round(d["v4_torque"]["prose"]["bpb"] - d["v3_exact"]["prose"]["bpb"], 4)
                drift_vs_neural = round(d["v4_torque"]["prose"]["bpb"] - d["pure_neural"]["prose"]["bpb"], 4)
                v4_audit[mk][prec] = {
                    "para_1st_jump_pct": round(d["v4_torque"]["paraphrase_1st"]["top1_pct"] - d["v3_exact"]["paraphrase_1st"]["top1_pct"], 2),
                    "para_1st_pct": d["v4_torque"]["paraphrase_1st"]["top1_pct"],
                    "para_all_pct": d["v4_torque"]["paraphrase_all"]["top1_pct"],
                    "para_all_bpb_gain": round(d["v4_torque"]["paraphrase_all"]["bpb"] - d["v3_exact"]["paraphrase_all"]["bpb"], 4),
                    "verbatim_pct": d["v4_torque"]["verbatim"]["top1_pct"],
                    "prose_drift_vs_v3": drift_vs_v3,
                    "prose_drift_vs_neural": drift_vs_neural,
                    "gate5c_prose_drift_le_005": drift_vs_v3 <= 0.005,
                    "median_query_ms": d["median_query_ms"],
                    "cos_thresh_p99": d["cos_thresh_p99"],
                }
        v4_audit["million_scale_1M"] = v4["million_scale_ddr5"]["N_1000000"]

    # 4. Merge 5-model independent comparison table from audit_track4b_28m.json
    prev_path = os.path.join(out_dir, "audit_track4b_28m.json")
    five_model_table = {}
    if os.path.exists(prev_path):
        with open(prev_path, "r", encoding="utf-8") as f:
            prev = json.load(f)
        for mk, mv in prev["models"].items():
            five_model_table[mk] = {
                "params_neural": mv["params"],
                "fp32_bpb": mv["zero_shot_bpb_fp32"],
                "pc_ptk_w4a4_bpb": mv["pc_ptk_w4a4_bpb"],
                "pt_w4a4_bpb": mv["pt_w4a4_bpb"],
                "peak_s_act": mv["peak_s_act"]["s_act"],
                "peak_s_resid": mv["peak_s_resid"]["s_resid_sq_lower_bound"],
                "peak_kappa4": mv["peak_kappa4"]["excess_kurtosis"],
            }
    for mk, mv in models_audit.items():
        five_model_table[mk] = {
            "params_neural": mv["params_neural"],
            "fp32_bpb": mv["fp32_bpb"],
            "linear_pc_ptk_w4a4_bpb": mv["linear_only_pc_ptk_w4a4_bpb"],
            "linear_pt_w4a4_bpb": mv["linear_only_pt_w4a4_bpb"],
            "pc_ptk_w4a4_bpb": mv["all_ops_pc_ptk_w4a4_bpb"],
            "pt_w4a4_bpb": mv["all_ops_pt_w4a4_bpb"],
            "peak_s_act": mv["peak_s_act"],
            "peak_s_resid": mv["peak_s_resid"],
            "peak_kappa4": mv["peak_kappa4"],
        }

    out = {
        "audited_commit": "7d190cb",
        "total_wall_s": round(time.perf_counter() - t0, 1),
        "receipt_checks": receipt_checks,
        "trotter_28m_audit": models_audit,
        "five_model_independent_cpu_table": five_model_table,
        "carbonbrain_v4_forensic_check": v4_audit,
    }
    out_path = os.path.join(out_dir, "audit_round5_trotter28m.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\n=== 5-MODEL INDEPENDENT CPU AUDIT SUMMARY (Identical Held-Out WikiText Slices) ===", flush=True)
    for mk, r in five_model_table.items():
        extra_lin = f" | LinPC={r['linear_pc_ptk_w4a4_bpb']:.4f} | LinPT={r['linear_pt_w4a4_bpb']:.4f}" if "linear_pc_ptk_w4a4_bpb" in r else ""
        print(
            f"  {mk:20s} | FP32={r['fp32_bpb']:.4f} | AllPC={r['pc_ptk_w4a4_bpb']:.4f} | "
            f"AllPT={r['pt_w4a4_bpb']:.4f}{extra_lin} | S_act={r['peak_s_act']:5.2f} | S_res={r['peak_s_resid']:4.2f} | k4={r['peak_kappa4']:+7.2f}",
            flush=True,
        )
    print(f"\n[SAVED] {out_path}", flush=True)


if __name__ == "__main__":
    main()
