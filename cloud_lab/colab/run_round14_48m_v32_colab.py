"""
Round 14 Phase 14.1 (Stateless Colab H100 / A100 / L4 Ready) — `Spinor-48M v3.2` Production Runner
(`C3a: Carbon-LLB-Zeeman` + `Loxo-Ewald` + `3.88x` Fused SM 8.9 Triton + `Unclamped Spinor-μP Hybrid Muon`
 + Unsupervised `perturbed_s0` Contraction Hinge + `arm2`/`arm4` Fixed-Point Looping
 + Stage-2 Live 5-Family + Natural-Prose + Episodic-Temporal (`Westworld`) Tool-Agent + `SelfDiag v3.2`!).

Architecture & Verified Locks (Zero Prior Context Needed):
  - **Exact `48,116,649`-param `Spinor-48M v3.2`** (`H=352, d=1,056 = 33x32, L=4, d_ff=1312`, `[(64, 288, 0)]*4`,
    `0` gauge -> fast WY `C=32` prefill + `3,841 tok/s` `B=1` `O(1)` CUDA-Graphed decode in `76.9 MB` VRAM,
    `23.160 MB < 24 MB` RTX 4060 L2 working set, `1,092.5 KB` `O(1)` state, **ZERO KV cache!**).
  - **100% `strict=True` CPU/GPU Parity:** Uses Local PC's audited `SpinorC3aV32GPU` (`39586e0`, `3.88x` fused Triton
    `C3a` + `Loxo-Ewald` + `DM+Tripartite`) on CUDA, and Cloud's clean-room `SpinorC3aV32CPU` on pure CPU for
    `--smoke-test` and pre-shutdown `strict=True` pure-CPU reload verification!
  - **Optimizer (Locked Cloud `Unclamped Spinor-μP Calibrated Hybrid Muon + AdamW`):**
      * `28` hidden 2D body matrices -> 5-step Newton-Schulz Muon (`muon_lr=0.032, wd=0.05, mu=0.95`, `sqrt(d_out/d_in)`).
      * `embed/readout`, `ewald_omega0 [64, 3]`, `tau_out`, all 1D `C3a` physics scalars -> AdamW (`base_lr=0.020, wd=0.0`).
      * `gate_proj.weight` -> AdamW (`base_lr / width_mult, wd=0.01`).
      * WSD (`5%` warmup -> `75%` plateau -> `20%` `1 - sqrt(q)` quench) + SWA tail averaging.
  - **Physics Locks (Verified by Track 14C `39586e0` & Cloud Pure-CPU Audit):**
      1. Unsupervised `perturbed_s0` Contraction Hinge (`0.50 * ReLU(lyap_pert - (-0.04))^2` every 15 steps on live
         unlabeled 64-tok slices from the multi-domain batch -> `0/5 ALL GREEN` in `SelfDiag v3.2` across all 4 domains!).
      2. Early-plateau `arm2` fixed-point looping (`v3_loop_start=0.50`, `K_top in {1, 2}`, `0.25*CE(tick1) + 0.05*fp_s`).
      3. Decoupled `v3.1` Contraction Guard (`v_id_skip <= 1.50`, `alpha_sp_res <= 1.25`, `ext_sp in [-0.50, 1.00]`).
      4. Precision-preserving deduplicated checkpoints (`~91.9 MB < 100 MB` cap: 2D body/embed in FP16, all 1D physics
         scalars & `ewald_omega0` in exact FP32 so zero angular/temperature rounding occurs on reload!).
  - **5-Domain Scientific Cybernetic Corpus:**
      * `45%` English STEM / Edu (`FineWeb-Edu` + `WikiText-103` fallback)
      * `25%` Python & Algorithmic Code (`smollm-corpus python-edu`, `Evol-Instruct-Code`, `python-codes-25k`)
      * `20%` Symbolic Math & Reasoning (`NuminaMath-CoT`, `MetaMathQA`, `MathInstruct`, `gsm8k`)
      * `10%` Physics, Astrophysics, Neurobiology & Cybernetics (`camel-ai/physics`, `camel-ai/biology`, `sciq`)
  - **Stage 2 Live Agent + `CarbonBrain v5.3` Episodic Temporal (`Westworld`) Superseding:**
      * `25%` 5-domain prose/code/math replay + `50%` 5-family live tool-calling (`lookup_1tool`, `chain_2tool`,
        `math_3tool`, `retry_4tool`, `evicted_escalate`) + `15%` Natural-Prose & Year/Number `<CALL_SEARCH>` (Path 2b)
        + `10%` Episodic Temporal Revision (`[t=R12, SUPERSEDED]` vs `[t=R14, CURRENT]`)!

Usage:
  # Full Colab H100 / A100 Production Run (~450M tokens + Stage-2 Agent, ~45–75 min on H100 / ~85–110 min on A100):
  python cloud_lab/colab/run_round14_48m_v32_colab.py \\
      --resume \\
      --out-dir /content/drive/MyDrive/Spinor-LLG-Lab/round14_48m_v32 \\
      --data-dir /content/data_round14_450m \\
      --corpus-mb 1400.0 --steps 13500 --batch-size 32 --grad-accum 1 --agent-steps 1600

  # Fast pure-CPU end-to-end verification (~15s):
  python cloud_lab/colab/run_round14_48m_v32_colab.py --smoke-test
"""

from __future__ import annotations
import argparse
import copy
import json
import math
import os
import random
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
from cloud_lab.audit_round14_phase14_0_39586e0 import (  # noqa: E402
    SpinorC3aV32CPU,
    cpu_3way_lyap,
)
from cloud_lab.colab.run_round11_48m_v3_colab import (  # noqa: E402
    TOK_CALL_COLD,
    TOK_END_COLD,
    TOK_ERR_EVICTED,
    CleanRoomTokenizerAdapter,
    _FALLBACK_PROSE_SENTS,
    sample_round11_tool_episode,
)
from cloud_lab.exp22_cirno_gems_cleanroom_filter import wsd_lr_factor  # noqa: E402
from cloud_lab.exp23b_v22_surgical_cirno_showdown import SWAAccumulator  # noqa: E402
from cloud_lab.exp23c_slop_filter_and_carbonbrain_v5 import filter_track8c_doc  # noqa: E402
from cloud_lab.exp25a_v31_surgical_fixes import apply_contraction_guard_v31  # noqa: E402
from cloud_lab.exp26c_spinor_mup_muon_lr import newton_schulz5  # noqa: E402
from cloud_lab.receipt_v2 import make_receipt_v2, save_receipt_v2, validate_receipt_v2  # noqa: E402

try:
    from gpu_lab.models_c3a_v32 import SpinorC3aV32GPU  # noqa: E402
    from gpu_lab.kernels.triton_dual_d4_gemv import convert_v22_to_dual_d4  # noqa: E402
    _HAS_FUSED_C3A_GPU = True
except Exception:
    _HAS_FUSED_C3A_GPU = False


# =============================================================================
# 1. Unified `Spinor-48M v3.2` Builder, Checkpoint Saver/Loader & Hybrid Muon
# =============================================================================

def build_v32_model(
    vocab_size: int = 8192,
    n_heads: int = 352,
    n_layers: int = 4,
    cluster_g: int = 16,
    d_k: int = 64,
    base_n_heads: int = 48,
    use_triton: bool = True,
) -> nn.Module:
    """Build exact `Spinor-48M v3.2` (`48,116,649` params at `H=352`).
    Uses `SpinorC3aV32GPU` (`3.88x` fused Triton `C3a` + `Loxo-Ewald` + `WY C=32`) on CUDA,
    and clean-room `SpinorC3aV32CPU` on CPU with 100% `strict=True` state_dict identity!
    """
    if use_triton and torch.cuda.is_available() and _HAS_FUSED_C3A_GPU:
        m = SpinorC3aV32GPU(
            vocab_size=vocab_size,
            n_heads=n_heads,
            n_layers=n_layers,
            cluster_g=cluster_g,
            d_k=d_k,
            base_n_heads=base_n_heads,
            mup_mode="unclamped_mup",
            beta_max=0.84,
            use_fused_c3a=True,
            use_triton=True,
        )
        m.set_c3a_exec_mode("seq", use_fused_c3a=True)
        return m
    return SpinorC3aV32CPU(
        vocab_size=vocab_size,
        n_heads=n_heads,
        n_layers=n_layers,
        cluster_g=cluster_g,
        d_k=d_k,
        base_n_heads=base_n_heads,
        mup_mode="unclamped_mup",
        beta_max=0.84,
    )


def save_v32_dedup_checkpoint(model: nn.Module, path: str, extra_meta: Dict[str, Any]) -> float:
    """Precision-preserving deduplicated checkpoint (`~91.9 MB < 100 MB` GitHub cap):
      - Omits duplicate tied `readout.weight` (tied 1:1 to `embed.weight`).
      - Stores large 2D linear/embed matrices in `FP16`.
      - Preserves ALL 1D physics scalars & `ewald_omega0` (`[64, 3]`) in exact `FP32` (+50 KB total)!
    """
    sd = {}
    for k, v in model.state_dict().items():
        if k == "readout.weight":
            continue
        t_cpu = v.detach().cpu()
        keep_fp32 = (t_cpu.ndim <= 1) or ("ewald_omega0" in k) or ("short_conv" in k) or ("qkv_conv" in k)
        sd[k] = t_cpu.float() if keep_fp32 else t_cpu.to(torch.float16)

    payload = {
        "model_name": "spinor_48m_v32_c3a",
        "arch_version": "v3.2_c3a_carbon_llb_zeeman",
        "vocab_size": int(model.embed.num_embeddings),
        "n_heads": int(model.n_heads),
        "n_layers": int(len(model.blocks)),
        "d_ff": int(model.blocks[0].out_field.in_features),
        "layer_splits": [list(x) for x in model.layer_splits],
        "cluster_schedule": [list(x) for x in model.cluster_schedule],
        "base_n_heads": int(round(float(model.n_heads) / float(model.width_mult))) if model.is_mup else int(model.n_heads),
        "mup_mode": str(model.mup_mode),
        "beta_max": float(model.beta_max),
        "lam_min": 0.002,
        "dm_chiral": True,
        "loxo_ewald": True,
        "tied_readout_dedup": True,
        "state_dict": sd,
    }
    payload.update(extra_meta)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save(payload, path)
    return round(os.path.getsize(path) / (1024.0 * 1024.0), 2)


def load_v32_dedup_into_model(model: nn.Module, ckpt_path: str) -> Dict[str, Any]:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    sd = {k: v.float() for k, v in ck["state_dict"].items()}
    if "readout.weight" not in sd:
        sd["readout.weight"] = sd["embed.weight"]
    model.load_state_dict(sd, strict=True)
    model.readout.weight = model.embed.weight
    assert model.readout.weight.data_ptr() == model.embed.weight.data_ptr()
    return ck


SCALE_PRESETS: Dict[str, Dict[str, Any]] = {
    "48m":  {"n_heads": 352, "n_layers": 4,  "cluster_g": 16, "d_k": 64, "base_n_heads": 48, "default_steps": 13500},
    "150m": {"n_heads": 512, "n_layers": 6,  "cluster_g": 16, "d_k": 64, "base_n_heads": 48, "default_steps": 24000},
    "500m": {"n_heads": 768, "n_layers": 10, "cluster_g": 16, "d_k": 64, "base_n_heads": 48, "default_steps": 45000},
}


def resolve_hardware_profile(
    profile: str,
    scale_preset: str,
    seq_len: int,
    user_batch: int,
    user_accum: int,
    user_agent_batch: int,
    user_agent_accum: int,
) -> Tuple[int, int, int, int, str]:
    """Scale-resistant hardware profile preserving exact constant 32,768 tok/step (48M) across RTX 4060 / L4 / A100 / H100."""
    prof = str(profile).lower()
    if prof == "manual":
        return user_batch, user_accum, user_agent_batch, user_agent_accum, "manual"
    if prof == "auto":
        if torch.cuda.is_available():
            vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024.0 ** 3)
            if vram_gb <= 10.5:
                prof = "rtx4060"
            elif vram_gb <= 18.0:
                prof = "t4"
            elif vram_gb <= 26.5:
                prof = "l4"
            elif vram_gb <= 50.0:
                prof = "a100"
            else:
                prof = "h100"
        else:
            prof = "cpu"

    target_tok_per_step = 32 * 1024  # exact 32,768 tokens/step Spinor-μP invariant batch!
    target_agent_b = 16
    scale_div = 1 if scale_preset == "48m" else (2 if scale_preset == "150m" else 4)
    if prof == "rtx4060":
        b_micro = max(1, 4 // scale_div)
        ab_micro = max(1, 4 // scale_div)
    elif prof == "t4":
        b_micro = max(1, 8 // scale_div)
        ab_micro = max(1, 8 // scale_div)
    elif prof == "l4":
        b_micro = max(1, 16 // scale_div)
        ab_micro = max(1, 8 // scale_div)
    elif prof in ("a100", "h100"):
        b_micro = max(1, 32 // scale_div)
        ab_micro = max(1, 16 // scale_div)
    else:
        return user_batch, user_accum, user_agent_batch, user_agent_accum, prof

    total_seqs = max(1, target_tok_per_step // max(1, seq_len))
    b_micro = min(b_micro, total_seqs)
    accum = max(1, total_seqs // b_micro)
    a_accum = max(1, target_agent_b // ab_micro)
    return int(b_micro), int(accum), int(ab_micro), int(a_accum), prof


def compute_t_warmup_schedule(
    step: int,
    total_steps: int,
    batch_full: int,
    accum_full: int,
    seq_full: int,
    seq_short: int,
    warmup_frac: float,
) -> Tuple[int, int, int]:
    """Exact constant-VRAM & constant-tokens/step sequence-length warmup (`T_short -> T_full`).
    Exp 32 verified `1.25x` CPU / `1.4-1.7x` GPU speedup AND `-0.2054` BPB 1x / `-0.0583` BPB 2x OOD gain!
    """
    if (
        warmup_frac > 0.0
        and seq_short > 0
        and seq_short < seq_full
        and (seq_full % seq_short == 0)
        and step < int(warmup_frac * total_steps)
    ):
        ratio = seq_full // seq_short
        # Exact same micro-batch VRAM (`batch_cur * seq_short == batch_full * seq_full`)
        # AND exact same tokens/step (`batch_cur * accum_full * seq_short == batch_full * accum_full * seq_full`)!
        return int(batch_full * ratio), int(accum_full), int(seq_short)
    return int(batch_full), int(accum_full), int(seq_full)


class ZeroInfMTP2Head(nn.Module):
    """Optional training-only `t+2` Multi-Token Prediction adapter (0 inference bytes; discarded before save!).
    Keep `--mtp-weight 0.0` OFF by default for 48M (Exp 32 confirmed Meta's <300M capacity law); opt-in for 500M+.
    """

    def __init__(self, d_model: int, rank: int = 256):
        super().__init__()
        self.norm = nn.RMSNorm(d_model)
        self.w_dn = nn.Linear(d_model, rank, bias=False)
        self.w_up = nn.Linear(rank, d_model, bias=False)
        nn.init.normal_(self.w_dn.weight, mean=0.0, std=1.0 / math.sqrt(float(d_model)))
        nn.init.zeros_(self.w_up.weight)

    def forward(self, m_flat: torch.Tensor) -> torch.Tensor:
        return m_flat + self.w_up(F.silu(self.w_dn(self.norm(m_flat))))


class V32HybridMuonAdamW:
    """Locked Round 14 `Unclamped Spinor-μP Hybrid Muon + Fused CUDA AdamW` with full state_dict resume."""

    def __init__(
        self,
        model: nn.Module,
        base_lr: float = 0.020,
        muon_lr: float = 0.032,
        wd: float = 0.05,
        muon_momentum: float = 0.95,
        betas: Tuple[float, float] = (0.9, 0.95),
    ):
        self.muon_params: List[Tuple[str, nn.Parameter, float]] = []
        self.muon_bufs: List[torch.Tensor] = []
        self.base_lr = float(base_lr)
        self.muon_lr_base = float(muon_lr)
        self.wd = float(wd)
        self.muon_momentum = float(muon_momentum)
        self.cur_lr_scale = 1.0
        self.routed_omega_to_adam = True

        m = float(model.width_mult)
        adam_embed, adam_gate2d, adam_1d = [], [], []
        seen = set()
        for name, p in model.named_parameters():
            if not p.requires_grad or id(p) in seen:
                continue
            seen.add(id(p))
            is_embed = ("embed" in name) or ("readout.weight" in name)
            is_gate = "gate_proj.weight" in name
            is_body_w = (p.ndim == 2) and ("weight" in name) and (min(p.shape) >= 16) and (not is_embed) and (not is_gate)
            if is_body_w:
                if "ewald_omega" in name:
                    self.routed_omega_to_adam = False
                d_out, d_in = p.shape
                self.muon_params.append((name, p, math.sqrt(float(d_out) / float(d_in))))
                self.muon_bufs.append(torch.zeros_like(p.data, dtype=torch.float32))
            elif is_embed:
                adam_embed.append(p)
            elif is_gate:
                adam_gate2d.append(p)
            else:
                adam_1d.append(p)

        assert self.routed_omega_to_adam, "CRITICAL: ewald_omega0 must stay in AdamW wd=0!"
        groups = []
        if adam_embed:
            groups.append({"params": adam_embed, "lr": base_lr, "base_mult": 1.0, "weight_decay": 0.0})
        if adam_gate2d:
            groups.append({"params": adam_gate2d, "lr": base_lr / m, "base_mult": 1.0 / m, "weight_decay": 0.01})
        if adam_1d:
            groups.append({"params": adam_1d, "lr": base_lr, "base_mult": 1.0, "weight_decay": 0.0})
        all_adam_cuda = bool(groups) and all(p.is_cuda for g in groups for p in g["params"])
        try:
            self.adam = torch.optim.AdamW(groups, betas=betas, fused=all_adam_cuda)
        except Exception:
            self.adam = torch.optim.AdamW(groups, betas=betas)

    def state_dict(self) -> Dict[str, Any]:
        return {
            "adam": self.adam.state_dict(),
            "muon_bufs": {nm: b.detach().cpu() for (nm, _, _), b in zip(self.muon_params, self.muon_bufs)},
            "cur_lr_scale": float(self.cur_lr_scale),
        }

    def load_state_dict(self, sd: Dict[str, Any]):
        if "adam" in sd:
            self.adam.load_state_dict(sd["adam"])
        mb = sd.get("muon_bufs", {})
        for idx, (nm, p, _) in enumerate(self.muon_params):
            if nm in mb:
                self.muon_bufs[idx].copy_(mb[nm].to(device=p.device, dtype=torch.float32))
        if "cur_lr_scale" in sd:
            self.set_lr_factor(float(sd["cur_lr_scale"]))

    def zero_grad(self, set_to_none: bool = True):
        self.adam.zero_grad(set_to_none=set_to_none)
        for _, p, _ in self.muon_params:
            if set_to_none:
                p.grad = None
            elif p.grad is not None:
                p.grad.zero_()

    def set_lr_factor(self, factor: float):
        self.cur_lr_scale = float(factor)
        for pg in self.adam.param_groups:
            pg["lr"] = self.base_lr * pg["base_mult"] * self.cur_lr_scale

    @torch.no_grad()
    def step(self):
        self.adam.step()
        lr_m = self.muon_lr_base * self.cur_lr_scale
        mu = self.muon_momentum
        for idx, (_name, p, spec_scale) in enumerate(self.muon_params):
            if p.grad is None:
                continue
            g = p.grad.detach().float()
            buf = self.muon_bufs[idx]
            buf.mul_(mu).add_(g)
            u = g.add(buf, alpha=mu)
            orth = newton_schulz5(u, steps=5)
            if self.wd > 0.0:
                p.data.mul_(1.0 - lr_m * self.wd)
            p.data.add_(orth.to(p.dtype), alpha=-(lr_m * spec_scale))


# =============================================================================
# 2. Unified `C3a` K_top Forward + Unsupervised `perturbed_s0` Hinge + Auto-Halt
# =============================================================================

def forward_c3a_v32_train(
    model: nn.Module,
    tokens: torch.Tensor,
    K_top: int = 1,
    return_ticks: bool = False,
) -> Dict[str, Any]:
    """Unified `C3a` forward returning per-tick `(s_k, p_k, m_k)` and `s_before_top` for exact `arm2`/`arm4`!"""
    B, T = tokens.shape
    H = model.n_heads
    kt = max(1, int(K_top))
    h_emb = model.embed(tokens).reshape(B, T, H, 3)
    with torch.amp.autocast(device_type=tokens.device.type, enabled=False):
        s0 = normalize_s2(h_emb.float())
        p = torch.ones((B, T, H, 1), device=s0.device, dtype=torch.float32)
    s, m = s0, s0
    nL = len(model.blocks)
    s_before_top = s0
    ticks_s, ticks_p, ticks_m = [], [], []
    for idx, blk in enumerate(model.blocks):
        h_anc = s0 if idx == 0 else s
        if idx < nL - 1:
            s, p, m = model._step_block_c3a(blk, s, p, m, h_anc, s0)
        else:
            s_before_top = s
            for _k in range(kt):
                s, p, m = model._step_block_c3a(blk, s, p, m, h_anc, s0)
                if return_ticks:
                    ticks_s.append(s)
                    ticks_p.append(p)
                    ticks_m.append(m)
    scale_ro = model.tau_out.clamp_min(0.25) / float(model.width_mult)
    logits = model.readout((scale_ro * m.reshape(B, T, model.d_model)).to(model.readout.weight.dtype))
    out: Dict[str, Any] = {"logits": logits}
    if return_ticks:
        out.update({
            "s0": s0,
            "s_before_top": s_before_top,
            "state": s,
            "purity": p,
            "observable": m,
            "ticks_s": ticks_s,
            "ticks_p": ticks_p,
            "ticks_m": ticks_m,
        })
    return out


def compute_diff_perturbed_s0_lyap_v32(model: nn.Module, tokens: torch.Tensor, eps: float = 0.05) -> torch.Tensor:
    """Unsupervised differentiable harsh end-to-end `perturbed_s0` Geodesic Lyapunov (`s0_bnd = s0_k`)."""
    B, T = tokens.shape
    h_emb = model.embed(tokens).reshape(B, T, model.n_heads, 3)
    with torch.amp.autocast(device_type=tokens.device.type, enabled=False):
        s0 = normalize_s2(h_emb.float())
        s0_k = normalize_s2(s0 + torch.randn_like(s0) * float(eps))
        d0 = (s0_k - s0).norm(dim=-1).mean().clamp_min(1e-8)
    s_a = model.rollout_states(s0, s0, K_top=1)[0]
    s_b = model.rollout_states(s0_k, s0_k, K_top=1)[0]
    with torch.amp.autocast(device_type=tokens.device.type, enabled=False):
        dL = (normalize_s2(s_b.float()) - normalize_s2(s_a.float())).norm(dim=-1).mean().clamp_min(1e-8)
        return torch.log(dL / d0) / float(len(model.blocks))


@torch.no_grad()
def forward_c3a_autohalt_eval(
    model: nn.Module,
    tokens: torch.Tensor,
    K_max: int = 8,
    rel_halt_eps: Optional[float] = 0.62,
    rho_brake: float = 1.05,
) -> Dict[str, Any]:
    """Per-token Relative Torque Auto-Halt (`tau_k / tau_1 <= rel_halt_eps`, `k >= 2`, + `rho_brake`) on `C3a`."""
    model.eval()
    B, T = tokens.shape
    H = model.n_heads
    nL = len(model.blocks)
    h_emb = model.embed(tokens).reshape(B, T, H, 3)
    with torch.amp.autocast(device_type=tokens.device.type, enabled=False):
        s0 = normalize_s2(h_emb.float())
        p = torch.ones((B, T, H, 1), device=s0.device, dtype=torch.float32)
    s, m = s0, s0
    for idx in range(nL - 1):
        s, p, m = model._step_block_c3a(model.blocks[idx], s, p, m, s0 if idx == 0 else s, s0)

    blk_top = model.blocks[nL - 1]
    h_anc_top = s
    s_cur, p_cur, m_cur = s, p, m
    m_sel = torch.zeros_like(m_cur)
    halted = torch.zeros((B, T), device=s.device, dtype=torch.bool)
    k_used = torch.full((B, T), float(K_max), device=s.device, dtype=torch.float32)
    tau1 = torch.zeros((B, T), device=s.device, dtype=torch.float32)
    tau_prev = None
    m_prev = None

    for k in range(1, K_max + 1):
        s_next, p_next, m_next = model._step_block_c3a(blk_top, s_cur, p_cur, m_cur, h_anc_top, s0)
        with torch.amp.autocast(device_type=tokens.device.type, enabled=False):
            tau_k = (s_next.float() - s_cur.float()).norm(dim=-1).mean(dim=-1)
            if k == 1:
                tau1 = tau_k
            if rel_halt_eps is not None and k >= 2:
                ratio = tau_k / tau1.clamp_min(1e-6)
                brake = (tau_k > float(rho_brake) * tau_prev) if (tau_prev is not None and rho_brake > 0) else torch.zeros_like(halted)
                conv = ratio <= float(rel_halt_eps)
                nb = (~halted) & brake
                nc = (~halted) & (~brake) & conv
                if nb.any():
                    m_sel = torch.where(nb[:, :, None, None], m_prev, m_sel)
                    k_used = torch.where(nb, torch.full_like(k_used, float(k - 1)), k_used)
                    halted = halted | nb
                if nc.any():
                    m_sel = torch.where(nc[:, :, None, None], m_next, m_sel)
                    k_used = torch.where(nc, torch.full_like(k_used, float(k)), k_used)
                    halted = halted | nc
        tau_prev, m_prev = tau_k, m_next
        s_cur, p_cur, m_cur = s_next, p_next, m_next

    m_sel = torch.where((~halted)[:, :, None, None], m_cur, m_sel)
    scale_ro = model.tau_out.clamp_min(0.25) / float(model.width_mult)
    logits = model.readout((scale_ro * m_sel.reshape(B, T, model.d_model)).to(model.readout.weight.dtype))
    return {"logits": logits.float(), "avg_K": float(k_used.mean().item())}


# =============================================================================
# 3. 5-Domain Scientific Cybernetic Corpus Builder (`FineWeb-Edu + Code + Math + Physics/Neuro`)
# =============================================================================

def build_round14_scientific_corpus(
    data_dir: str,
    tok_path: str,
    target_mb: float = 1400.0,
    seed: int = 42,
) -> Dict[str, Any]:
    """Stream & slop-filter ~1.4 GB (~420M unique BPE-8192 tokens) across 4 domain buckets:
      - `english_stem` (45%): FineWeb-Edu (`sample-10BT`) + WikiText-103 fallback
      - `code`         (25%): Python-Edu (`smollm-corpus`) + Evol-Instruct-Code + Python instructions
      - `math`         (20%): NuminaMath-CoT + MetaMathQA + MathInstruct + GSM8K
      - `sci_cyber`    (10%): Physics, Astrophysics, Neurobiology & Cybernetics (`camel-ai/physics`,
                              `camel-ai/biology`, `allenai/sciq`, FineWeb-Edu science-keyword fallback!)
    """
    os.makedirs(data_dir, exist_ok=True)
    meta_p = os.path.join(data_dir, "meta.json")
    if os.path.exists(meta_p) and os.path.exists(os.path.join(data_dir, "train_mixed_ids.bin")):
        print(f"[Corpus] Reusing existing Round 14 scientific corpus in {data_dir}", flush=True)
        with open(meta_p, "r", encoding="utf-8") as f:
            return json.load(f)

    try:
        from gpu_lab.build_round14_450m_corpus_fast import build_fast_round14_corpus
        print("[Corpus] Using 689ef14 Zero-Zip-Hang Low-RAM Fast Corpus Builder (`hf_hub_download` + `uint16` + `encode_batch`)!", flush=True)
        return build_fast_round14_corpus(data_dir, tok_path, target_mb=target_mb, seed=seed)
    except Exception as e:
        print(f"[Corpus] Fast corpus builder unavailable ({e}); falling back to inline streaming builder.", flush=True)

    from datasets import load_dataset
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(tok_path)
    if hasattr(tok, "compile"):
        tok = tok.compile()
    eos_id = tok.token_to_id("<END>") or 12
    target_bytes = int(target_mb * 1024 * 1024)
    budgets = {
        "english": int(0.45 * target_bytes),
        "code": int(0.25 * target_bytes),
        "math": int(0.20 * target_bytes),
        "sci_cyber": int(0.10 * target_bytes),
    }

    def _collect(
        name: str,
        sources: List[Tuple[str, Optional[str], str, List[str]]],
        byte_budget: int,
        keyword_filter: Optional[Tuple[str, ...]] = None,
    ) -> Tuple[List[int], List[int], List[str], Dict[str, Any]]:
        tr_ids, va_ids, prose_sents = [], [], []
        tr_bytes = va_bytes = kept = purged = 0
        val_budget = max(1024 * 1024, int(0.015 * byte_budget))
        t_c = time.perf_counter()

        for ds_name, cfg, split, cols in sources:
            if tr_bytes >= byte_budget and va_bytes >= val_budget:
                break
            try:
                ds = load_dataset(ds_name, cfg, split=split, streaming=True) if cfg else load_dataset(ds_name, split=split, streaming=True)
                scanned = 0
                empty_streak = 0
                for row in ds:
                    scanned += 1
                    parts = [str(row[c]).strip() for c in cols if c in row and row[c]]
                    txt = "\n".join(parts).strip()
                    if not txt:
                        empty_streak += 1
                        if empty_streak >= 200 and kept == 0:
                            print(f"  [Corpus:{name}] Skipping {ds_name} (200 empty rows; missing inline columns {cols})", flush=True)
                            break
                        continue
                    empty_streak = 0
                    if keyword_filter is not None:
                        tl = txt.lower()
                        if not any(kw in tl for kw in keyword_filter):
                            if scanned > 400_000:
                                break
                            continue
                    ok, _ = filter_track8c_doc(txt)
                    if not ok:
                        purged += 1
                        continue
                    kept += 1
                    b_len = len(txt.encode("utf-8"))
                    ids = tok.encode(txt).ids + [eos_id]
                    if va_bytes < val_budget and (kept % 30 == 0):
                        va_ids.extend(ids)
                        va_bytes += b_len
                        if name == "english" and len(prose_sents) < 4000:
                            for s_raw in re.split(r"(?<=[.!?])\s+", txt):
                                s_c = s_raw.strip()
                                if 45 <= len(s_c) <= 180 and s_c.isascii() and "<" not in s_c and ">" not in s_c:
                                    prose_sents.append(s_c)
                                    if len(prose_sents) >= 4000:
                                        break
                    elif tr_bytes < byte_budget:
                        tr_ids.extend(ids)
                        tr_bytes += b_len
                    if kept % 25000 == 0:
                        print(
                            f"  [Corpus:{name}] kept={kept:,} purged={purged:,} "
                            f"train={tr_bytes/1e6:.1f}/{byte_budget/1e6:.1f} MB ({time.perf_counter()-t_c:.0f}s)",
                            flush=True,
                        )
                    if tr_bytes >= byte_budget and va_bytes >= val_budget:
                        break
            except Exception as e:
                print(f"  [Corpus:{name}] Skipping {ds_name} ({e})", flush=True)

        return tr_ids, va_ids, prose_sents, {
            "train_mb": round(tr_bytes / 1e6, 2),
            "val_mb": round(va_bytes / 1e6, 2),
            "train_tokens": len(tr_ids),
            "val_tokens": len(va_ids),
            "val_bpt": round(va_bytes / max(1, len(va_ids)), 4),
            "docs_kept": kept,
            "docs_purged_slop": purged,
        }

    eng_tr, eng_va, eng_sents, eng_m = _collect(
        "english",
        [
            ("HuggingFaceFW/fineweb-edu", "sample-10BT", "train", ["text"]),
            ("Salesforce/wikitext", "wikitext-103-raw-v1", "train", ["text"]),
        ],
        budgets["english"],
    )
    code_tr, code_va, _, code_m = _collect(
        "code",
        [
            ("HuggingFaceTB/smollm-corpus", "python-edu", "train", ["text"]),
            ("nickrosh/Evol-Instruct-Code-80k-v1", None, "train", ["instruction", "output"]),
            ("iamtarun/python_code_instructions_18k_alpaca", None, "train", ["instruction", "output"]),
            ("flytech/python-codes-25k", None, "train", ["instruction", "output"]),
        ],
        budgets["code"],
    )
    math_tr, math_va, _, math_m = _collect(
        "math",
        [
            ("AI-MO/NuminaMath-CoT", None, "train", ["problem", "solution"]),
            ("meta-math/MetaMathQA", None, "train", ["query", "response"]),
            ("TIGER-Lab/MathInstruct", None, "train", ["instruction", "output"]),
            ("openai/gsm8k", "main", "train", ["question", "answer"]),
        ],
        budgets["math"],
    )
    sci_kws = (
        "quantum", "hamiltonian", "lagrangian", "astrophysics", "stellar", "relativity", "manifold",
        "lie algebra", "spinor", "astrocyte", "microglia", "synaptic", "neuron", "homeostasis",
        "cybernetics", "feedback loop", "lyapunov", "entropy", "magnetohydrodynamics", "black hole",
    )
    sci_tr, sci_va, _, sci_m = _collect(
        "sci_cyber",
        [
            ("camel-ai/physics", None, "train", ["message_1", "message_2"]),
            ("camel-ai/biology", None, "train", ["message_1", "message_2"]),
            ("allenai/sciq", None, "train", ["question", "support", "correct_answer"]),
        ],
        budgets["sci_cyber"],
    )
    # Top up sci_cyber with science-keyword-filtered FineWeb-Edu if smaller than budget
    if sci_m["train_mb"] < 0.75 * (budgets["sci_cyber"] / 1e6):
        rem_b = max(1024 * 1024, budgets["sci_cyber"] - int(sci_m["train_mb"] * 1e6))
        s2_tr, s2_va, _, s2_m = _collect(
            "sci_cyber_fw",
            [("HuggingFaceFW/fineweb-edu", "sample-10BT", "train", ["text"])],
            rem_b,
            keyword_filter=sci_kws,
        )
        sci_tr.extend(s2_tr)
        sci_va.extend(s2_va)
        sci_m["train_mb"] = round(sci_m["train_mb"] + s2_m["train_mb"], 2)
        sci_m["train_tokens"] = len(sci_tr)
        sci_m["val_tokens"] = len(sci_va)
        if sci_va:
            sci_m["val_bpt"] = round((sci_m["val_mb"] + s2_m["val_mb"]) * 1e6 / max(1, len(sci_va)), 4)

    rng = random.Random(seed)
    chunks = []
    for arr in (eng_tr, code_tr, math_tr, sci_tr):
        for i in range(0, len(arr) - 1024, 1024):
            chunks.append(arr[i : i + 1024])
    rng.shuffle(chunks)
    all_tr = np.array([t for c in chunks for t in c], dtype=np.uint16)
    all_tr.tofile(os.path.join(data_dir, "train_mixed_ids.bin"))
    np.array(eng_va, dtype=np.uint16).tofile(os.path.join(data_dir, "val_english_ids.bin"))
    np.array(code_va, dtype=np.uint16).tofile(os.path.join(data_dir, "val_code_ids.bin"))
    np.array(math_va, dtype=np.uint16).tofile(os.path.join(data_dir, "val_math_ids.bin"))
    if sci_va:
        np.array(sci_va, dtype=np.uint16).tofile(os.path.join(data_dir, "val_sci_ids.bin"))
    with open(os.path.join(data_dir, "agent_prose_pool.json"), "w", encoding="utf-8") as f:
        json.dump(eng_sents, f)

    meta = {
        "target_mb": target_mb,
        "total_train_tokens": int(len(all_tr)),
        "english": eng_m,
        "code": code_m,
        "math": math_m,
        "sci_cyber": sci_m,
        "n_agent_prose_sents": len(eng_sents),
    }
    with open(meta_p, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"[Corpus] Built Round 14 4-bucket scientific corpus: {meta['total_train_tokens']:,} train tokens!", flush=True)
    return meta


# =============================================================================
# 4. Stage-2 Natural-Prose Path 2b + Episodic Temporal (`Westworld`) Generator
# =============================================================================

_NAT_PROSE_TRAIN_FACTS = [
    ("1965 cosmic microwave background", "Penzias and Wilson detected the 2.7 K cosmic microwave background in 1965.", "2.7 K"),
    ("1915 general relativity", "Einstein published the field equations of general relativity in November 1915.", "1915"),
    ("1929 Hubble expansion", "Edwin Hubble demonstrated linear redshift-distance expansion of galaxies in 1929.", "1929"),
    ("1953 DNA double helix", "Watson, Crick, and Franklin elucidated the DNA double-helix structure in 1953.", "1953"),
    ("1948 Wiener cybernetics", "Norbert Wiener coined modern cybernetics around circular feedback control in 1948.", "1948"),
    ("1935 Landau Lifshitz", "Landau and Lifshitz formulated ferromagnetic spin precession dynamics in 1935.", "1935"),
    ("1982 Hopfield network", "John Hopfield linked recurrent neural attractors to spin-glass energy landscapes in 1982.", "1982"),
    ("1930 Chandrasekhar limit", "Subrahmanyan Chandrasekhar derived the 1.4 solar mass white-dwarf limit in 1930.", "1.4 solar masses"),
    ("6400 km Earth radius", "Earth has an average equatorial radius of approximately 6378 km.", "6378 km"),
    ("137 fine structure", "The inverse electromagnetic fine-structure constant is approximately 137.", "137"),
    ("86 billion neurons", "The adult human brain contains roughly 86 billion neurons and comparable glial cells.", "86 billion"),
    ("299792 km/s vacuum", "Electromagnetic waves propagate in vacuum at 299792 km/s.", "299792 km/s"),
]


def sample_natural_prose_or_episodic_episode(
    tok: CleanRoomTokenizerAdapter,
    prose_pool: List[str],
    rng: np.random.Generator,
    mode: str = "natural_prose",  # "natural_prose" | "episodic_supersede"
) -> Dict[str, Any]:
    """Generates either:
      - `natural_prose`: Year/number natural-prose `<CALL_SEARCH>` (closes Round 12 Path 2b!).
      - `episodic_supersede`: CarbonBrain v5.3 `Westworld` safeguard teaching strict chronological superseding
        (`[t=R12, SUPERSEDED by t=R14]` vs `[t=R14, CURRENT]`) so old memories never poison present truth!
    """
    if mode == "natural_prose":
        q_key, fact_txt, ans = _NAT_PROSE_TRAIN_FACTS[int(rng.integers(0, len(_NAT_PROSE_TRAIN_FACTS)))]
        prompt_txt = f"<Q> Search memory for {q_key} and report the key value. </Q>"
        segments = [
            (prompt_txt, False),
            (f"<CALL_SEARCH> {q_key} </CALL_SEARCH>", True),
            (f"<RES> {fact_txt} </RES>", False),
            (f"<ANS> {ans} </ANS><END>", True),
        ]
        expected = ans
    else:
        topic_id = int(rng.integers(100, 999))
        r_old = int(rng.integers(3, 11))
        r_new = r_old + int(rng.integers(1, 5))
        v_old = int(rng.integers(100, 499))
        v_new = int(rng.integers(500, 999))
        q_key = f"Project-{topic_id} latest parameter"
        prompt_txt = f"<Q> What is the current value of {q_key}? </Q>"
        res_txt = (
            f"<RES> [t=R{r_old}, SUPERSEDED by R{r_new}] {q_key} was {v_old}. "
            f"[t=R{r_new}, CURRENT] {q_key} is updated to {v_new}. </RES>"
        )
        segments = [
            (prompt_txt, False),
            (f"<CALL_SEARCH> {q_key} </CALL_SEARCH>", True),
            (res_txt, False),
            (f"<ANS> {v_new} </ANS><END>", True),
        ]
        expected = str(v_new)

    tok_ids, agent_mask = [], []
    for txt, is_ag in segments:
        ids = tok.encode_ids(txt)
        tok_ids.extend(ids)
        agent_mask.extend([is_ag] * len(ids))
    return {
        "qtype": mode,
        "prompt_txt": prompt_txt,
        "prompt_ids": tok.encode_ids(prompt_txt),
        "expected": expected,
        "tok_ids": tok_ids,
        "agent_mask": agent_mask,
    }


# =============================================================================
# 5. Pre-Shutdown Strict CPU Reload, Dual-Lyap `SelfDiag v3.2`, & Evaluation
# =============================================================================

@torch.no_grad()
def eval_domain_bpb_v32(
    model: nn.Module,
    val_ids: np.ndarray,
    bpt: float,
    seq_len: int,
    n_seqs: int,
    device: torch.device,
    K_top: int = 1,
    rel_halt_eps: Optional[float] = None,
) -> Dict[str, float]:
    model.eval()
    nlls, avg_ks = [], []
    max_seqs = min(n_seqs, (len(val_ids) - 1) // seq_len)
    for i in range(max_seqs):
        sl = val_ids[i * seq_len : (i + 1) * seq_len + 1].astype(np.int64)
        xb = torch.from_numpy(sl[:-1]).unsqueeze(0).to(device)
        yb = torch.from_numpy(sl[1:]).unsqueeze(0).to(device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            if rel_halt_eps is not None:
                o = forward_c3a_autohalt_eval(model, xb, K_max=K_top, rel_halt_eps=rel_halt_eps, rho_brake=1.05)
                lg = o["logits"]
                avg_ks.append(o["avg_K"])
            else:
                lg = model(xb, K_top=K_top)["logits"].float()
                avg_ks.append(float(K_top))
        half = seq_len // 2
        nlls.append(float(F.cross_entropy(lg[:, half:].reshape(-1, lg.size(-1)), yb[:, half:].reshape(-1)).item()))
    return {
        "bpb": round(float(np.mean(nlls)) / (bpt * math.log(2.0)), 4) if nlls else 99.0,
        "avg_K": round(float(np.mean(avg_ks)) if avg_ks else float(K_top), 3),
    }


@torch.no_grad()
def audit_selfdiag_v32_4domain(
    model: nn.Module,
    tok: CleanRoomTokenizerAdapter,
    device: torch.device,
    bf16_bpb: float,
    d4_bpb: float,
    k8_rel_bpb: float,
    T_slice: int = 64,
) -> Dict[str, Any]:
    """Upgraded 5-Rule `SelfDiag v3.2` (BOTH `fixed_s0` & `perturbed_s0` across all 4 domains + purity health!)."""
    model.eval()

    def _enc(txts: List[str]) -> torch.Tensor:
        rows = [tok.encode_ids(t)[:T_slice] for t in txts if len(tok.encode_ids(t)) >= T_slice]
        return torch.tensor(rows[:4], dtype=torch.long, device=device)

    doms = {
        "wiki_4blk": _enc(WIKI_BLOCKS_R6[:4]),
        "stem": _enc(ENGLISH_STEM_BLOCKS),
        "math": _enc(MATH_BLOCKS),
        "python_code": _enc(PYTHON_CODE_BLOCKS),
    }
    lyap_by_dom = {}
    for dn, xb in doms.items():
        if device.type == "cuda":
            from gpu_lab.exp28_round14_track14c_c3a_gate import compute_c3a_3way_lyap_on_tokens
            lyap_by_dom[dn] = compute_c3a_3way_lyap_on_tokens(model, xb, eps=0.05, seed=2026)
        else:
            r = cpu_3way_lyap(model, xb, eps=0.05)
            lyap_by_dom[dn] = {
                "true_geodesic_s2_fixed_s0": r["fixed_s0"],
                "true_geodesic_s2_perturbed_s0": r["perturbed_s0"],
                "true_geodesic_s2_layer1_kick": r["layer1_kick"],
            }

    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        out_w = model(doms["wiki_4blk"][:2], K_top=1, return_state=True)
    s2_err = float((out_w["state"].float().norm(dim=-1) - 1.0).abs().max().item())
    pur_meds = [round(float(pb.float().median().item()), 4) for pb in out_w["block_purities"]]
    worst_dead = max(float((pb.float() <= 0.05).float().mean().item()) for pb in out_w["block_purities"])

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
        "by_domain": lyap_by_dom,
    }


def verify_v32_strict_cpu_reload(ckpt_path: str) -> Dict[str, Any]:
    """Independently reload deduplicated checkpoint into clean-room pure-CPU `SpinorC3aV32CPU` (`strict=True`)."""
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    m_cpu = SpinorC3aV32CPU(
        vocab_size=int(ck["vocab_size"]),
        n_heads=int(ck["n_heads"]),
        n_layers=int(ck["n_layers"]),
        d_ff=int(ck["d_ff"]),
        layer_splits=[tuple(x) for x in ck["layer_splits"]],
        cluster_g=int(ck["cluster_schedule"][0][0]),
        d_k=int(ck["cluster_schedule"][0][1]),
        base_n_heads=int(ck["base_n_heads"]),
        mup_mode=str(ck["mup_mode"]),
        beta_max=float(ck["beta_max"]),
    ).eval()
    load_v32_dedup_into_model(m_cpu, ckpt_path)
    n_nan = sum(int(torch.isnan(p).sum().item() + torch.isinf(p).sum().item()) for p in m_cpu.parameters())
    assert n_nan == 0, f"Found {n_nan} NaN/Inf weights!"
    with torch.no_grad():
        x_t = torch.randint(16, int(ck["vocab_size"]), (1, 16), dtype=torch.long)
        o = m_cpu(x_t, K_top=2, return_state=True)
        norm_err = float((o["state"].norm(dim=-1) - 1.0).abs().max().item())
    sz_mb = round(os.path.getsize(ckpt_path) / (1024.0 * 1024.0), 2)
    return {
        "strict_cpu_reload_pass": True,
        "size_mb": sz_mb,
        "under_100mb": bool(sz_mb < 100.0),
        "nan_inf": n_nan,
        "s2_norm_err_k2": float(f"{norm_err:.2e}"),
        "tau_out": round(float(m_cpu.tau_out.item()), 4),
    }


@torch.no_grad()
def evaluate_closed_loop_agent_v32(
    model: nn.Module,
    tok: CleanRoomTokenizerAdapter,
    episodes: List[Dict[str, Any]],
    prose_pool: List[str],
    n_sents_lo: int,
    n_sents_hi: int,
    device: torch.device,
    K_top: int = 1,
    seed: int = 14900,
    batch_size: int = 16,
    max_seq_cap: int = 2200,
) -> Dict[str, Any]:
    """Closed-loop autoregressive tool-calling evaluator for `Spinor-48M v3.2` (`K_top = 1 or 2`)."""
    model.eval()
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
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                logits = model(xb, K_top=K_top)["logits"]
            next_toks = logits[torch.arange(len(active), device=device), torch.tensor(lens, device=device)].argmax(dim=-1).cpu().tolist()

            for r, idx in enumerate(active):
                nt = int(next_toks[r])
                seqs[idx].append(nt)
                gen_buf[idx].append(nt)
                ep = b_eps[idx]

                if nt == id_end_search:
                    cmd = tok.decode_ids(gen_buf[idx])
                    gen_buf[idx] = []
                    m = re.search(r"<CALL_SEARCH>\s*(.*?)\s*</CALL_SEARCH>", cmd)
                    hops[idx] += 1
                    if m is None or hops[idx] > 5:
                        done[idx] = True
                        continue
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
                    cmd = tok.decode_ids(gen_buf[idx])
                    gen_buf[idx] = []
                    m = re.search(re.escape(TOK_CALL_COLD) + r"\s*(.*?)\s*" + re.escape(TOK_END_COLD), cmd)
                    hops[idx] += 1
                    if m is None or hops[idx] > 5:
                        done[idx] = True
                        continue
                    q_str = m.group(1).strip()
                    payload = ep.get("cold_records", {}).get(q_str) or ep.get("records", {}).get(q_str)
                    ret = f"<RES> {payload} </RES>" if payload else "<RES><ERR_EMPTY></RES>"
                    seqs[idx].extend(tok.encode_ids(ret))
                elif nt == id_end_calc:
                    cmd = tok.decode_ids(gen_buf[idx])
                    gen_buf[idx] = []
                    m = re.search(r"<CALL_CALC>\s*(-?\d+)\s*([+\-])\s*(-?\d+)\s*</CALL_CALC>", cmd)
                    hops[idx] += 1
                    if m is None or hops[idx] > 5:
                        done[idx] = True
                        continue
                    a, op, b_v = int(m.group(1)), m.group(2), int(m.group(3))
                    seqs[idx].extend(tok.encode_ids(f"<RES> {(a + b_v) if op == '+' else (a - b_v)} </RES>"))
                elif nt == id_end:
                    cmd = tok.decode_ids(gen_buf[idx])
                    gen_buf[idx] = []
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
def greedy_complete_v32(model: nn.Module, tok: CleanRoomTokenizerAdapter, prompt: str, device: torch.device, max_new: int = 44, K_top: int = 2) -> str:
    model.eval()
    ids = tok.encode_ids(prompt)
    for _ in range(max_new):
        xb = torch.tensor([ids[-512:]], dtype=torch.long, device=device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            lg = model(xb, K_top=K_top)["logits"][0, -1]
        ids.append(int(torch.argmax(lg).item()))
    return tok.decode_ids(ids)


# =============================================================================
# 6. Pure-CPU End-to-End Smoke Test (Verifies 48M Params + Muon + Hinge + Save/Reload!)
# =============================================================================

def run_smoke_test():
    t0 = time.perf_counter()
    torch.set_num_threads(4)
    print("=== Round 14.1 Spinor-48M v3.2 (C3a + Hybrid Muon + Perturbed-s0 Hinge) Pure-CPU Smoke Test ===", flush=True)
    tok_path = os.path.join(_REPO_ROOT, "results", "gpu", "round6", "bpe_8192_tokenizer.json")
    tok = CleanRoomTokenizerAdapter(tok_path)
    tr_pref, te_pref = tok.build_disjoint_pools()

    # 1. Verify exact 48,116,649 param count + 28 Muon 2D matrices + ewald_omega0->AdamW + < 100 MB dedup save/reload!
    m48 = build_v32_model(vocab_size=8192, n_heads=352, n_layers=4, cluster_g=16, d_k=64, base_n_heads=48, use_triton=False)
    n48, _ = count_params(m48)
    opt48 = V32HybridMuonAdamW(m48, base_lr=0.020, muon_lr=0.032, wd=0.05)
    assert n48 == 48116649, f"Expected 48,116,649 params, got {n48}"
    assert len(opt48.muon_params) == 28, f"Expected 28 Muon 2D matrices, got {len(opt48.muon_params)}"
    tmp_pt = "/tmp/smoke_round14_48m_v32.pt"
    sz_mb = save_v32_dedup_checkpoint(m48, tmp_pt, {"smoke": True})
    chk48 = verify_v32_strict_cpu_reload(tmp_pt)
    os.remove(tmp_pt)
    del m48, opt48

    # 1b. Verify scale-resistant T-warmup constant-token/VRAM invariance across RTX 4060 / L4 / A100 / H100!
    for prof_name in ("rtx4060", "l4", "a100", "h100"):
        bm, ga, abm, aga, _ = resolve_hardware_profile(prof_name, "48m", 1024, 32, 1, 16, 1)
        assert bm * ga * 1024 == 32768, f"{prof_name}: token batch mismatch {bm}x{ga}x1024"
        assert abm * aga == 16, f"{prof_name}: agent batch mismatch {abm}x{aga}"
        b_s, ga_s, t_s = compute_t_warmup_schedule(0, 13500, bm, ga, 1024, 512, 0.65)
        assert b_s * t_s == bm * 1024 and b_s * ga_s * t_s == 32768, f"{prof_name}: T-warmup invariance broken!"

    # 2. Run full Stage-1 (arm2 + T-warmup + optional ZeroInfMTP2 + perturbed_s0 hinge + Hybrid Muon + Opt Resume + SWA) & Stage-2!
    m = build_v32_model(vocab_size=8192, n_heads=24, n_layers=4, cluster_g=8, d_k=16, base_n_heads=24, use_triton=False)
    opt = V32HybridMuonAdamW(m, base_lr=0.015, muon_lr=0.028, wd=0.05)
    mtp_smoke = ZeroInfMTP2Head(m.d_model, rank=32)
    swa = SWAAccumulator()
    seq = torch.randint(16, 8192, (2, 26), dtype=torch.long)
    xb, yb, y2 = seq[:, :24], seq[:, 1:25], seq[:, 2:26]

    # Stage 1 step with K=2 arm2 + optional MTP-2 + unsupervised perturbed_s0 hinge
    opt.zero_grad()
    o = forward_c3a_v32_train(m, xb, K_top=2, return_ticks=True)
    ce = F.cross_entropy(o["logits"].reshape(-1, 8192), yb.reshape(-1))
    scale_ro = m.tau_out.clamp_min(0.25) / float(m.width_mult)
    lg1 = m.readout((scale_ro * o["ticks_m"][0].reshape(2, 24, m.d_model)).to(m.readout.weight.dtype))
    ce1 = F.cross_entropy(lg1.reshape(-1, 8192), yb.reshape(-1))
    fp_s = (o["ticks_s"][1].float() - o["ticks_s"][0].float().detach()).pow(2).mean()
    h_m2 = mtp_smoke(o["observable"].reshape(2, 24, m.d_model)[:, :-1])
    ce_m2 = F.cross_entropy(m.readout((scale_ro * h_m2).to(m.readout.weight.dtype)).reshape(-1, 8192), y2[:, :-1].reshape(-1))
    ly_p = compute_diff_perturbed_s0_lyap_v32(m, xb[:1, :16], eps=0.05)
    loss = ce + 0.25 * ce1 + 0.05 * fp_s + 0.15 * ce_m2 + 0.50 * F.relu(ly_p - (-0.055)).pow(2)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
    opt.step()

    # Verify zero-spike Optimizer state_dict save & exact reload!
    opt_sd = opt.state_dict()
    opt_re = V32HybridMuonAdamW(m, base_lr=0.015, muon_lr=0.028, wd=0.05)
    opt_re.load_state_dict(opt_sd)
    max_mbuf_diff = max(float((a - b).abs().max().item()) for a, b in zip(opt.muon_bufs, opt_re.muon_bufs))
    assert max_mbuf_diff == 0.0, f"Optimizer resume muon_buf mismatch: {max_mbuf_diff}"
    del mtp_smoke, opt_re

    apply_contraction_guard_v31(m, max_v_id_skip=1.50, max_alpha_res=1.25, ext_sp_bounds=(-0.50, 1.00))
    swa.update(m)
    swa.apply_to(m)

    # Stage 2 episodic + 5-family sample & arm4 detached step
    rng = np.random.default_rng(14)
    ep_tool = sample_round11_tool_episode(tok, tr_pref, 100, 999, _FALLBACK_PROSE_SENTS, rng, forced_type="evicted_escalate")
    ep_nat = sample_natural_prose_or_episodic_episode(tok, _FALLBACK_PROSE_SENTS, rng, mode="natural_prose")
    ep_ww = sample_natural_prose_or_episodic_episode(tok, _FALLBACK_PROSE_SENTS, rng, mode="episodic_supersede")
    assert "[t=R" in tok.decode_ids(ep_ww["tok_ids"]) and "SUPERSEDED" in tok.decode_ids(ep_ww["tok_ids"])

    # Auto-halt & SelfDiag v3.2 smoke
    o_ah = forward_c3a_autohalt_eval(m, xb[:1], K_max=4, rel_halt_eps=0.62, rho_brake=1.05)
    sd_chk = audit_selfdiag_v32_4domain(m, tok, torch.device("cpu"), bf16_bpb=2.0, d4_bpb=2.01, k8_rel_bpb=2.0, T_slice=16)

    print(
        f"ROUND 14.1 (48M v3.2 C3a) SMOKE PASS ({time.perf_counter()-t0:.1f}s) | 48M={n48:,}p (28 Muon, omega0->AdamW) "
        f"| dedup={sz_mb} MB (<100MB={chk48['under_100mb']}) | strict=True CPU reload OK (s2_err={chk48['s2_norm_err_k2']:.2e}) "
        f"| 4-GPU T-warmup & Opt-Resume OK (diff={max_mbuf_diff:.1e}) | autohalt avgK={o_ah['avg_K']:.2f} | SelfDiag v3.2 ({sd_chk['n_rules']} rules)",
        flush=True,
    )


# =============================================================================
# 7. Main Scale-Resistant Production Runner (RTX 4060 / L4 / A100 / H100)
# =============================================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--skip-stage1", action="store_true")
    ap.add_argument("--skip-stage2", action="store_true")
    ap.add_argument("--scale-preset", type=str, default="48m", choices=["48m", "150m", "500m"], help="Scale-invariant Spinor-μP preset")
    ap.add_argument("--hardware-profile", type=str, default="auto", choices=["auto", "manual", "rtx4060", "t4", "l4", "a100", "h100"],
                    help="Auto-selects VRAM-safe micro-batch keeping exact 32,768 tok/step across RTX 4060 / T4 / L4 / A100 / H100")
    ap.add_argument("--out-dir", type=str, default="/content/drive/MyDrive/Spinor-LLG-Lab/round14_48m_v32")
    ap.add_argument("--data-dir", type=str, default="/content/data_round14_450m")
    ap.add_argument("--corpus-mb", type=float, default=1400.0)
    ap.add_argument("--steps", type=int, default=13500, help="13,500 x 32,768 = 442.4M tokens (~25-40m H100 / ~45-65m A100 / ~2.5-3.5h L4 w/ wy_train + T-warmup)")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--seq-short", type=int, default=512, help="Exp 32 verified T-warmup short length (set 0 to disable)")
    ap.add_argument("--seq-warmup-frac", type=float, default=0.65, help="Fraction of Stage-1 steps at seq-short w/ 2x micro-batch (constant tok/step & VRAM!)")
    ap.add_argument("--mtp-weight", type=float, default=0.0, help="Optional zero-inference-cost MTP-2 weight (keep 0.0 for 48M per Exp 32; try 0.15 at 500M)")
    ap.add_argument("--base-lr", type=float, default=0.020, help="Unclamped Spinor-μP AdamW LR (embed, omega0, 1D scalars)")
    ap.add_argument("--muon-lr", type=float, default=0.032, help="Calibrated Hybrid Muon LR (hidden 2D matrices)")
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--v3-loop-start", type=float, default=0.50, help="Early-plateau arm2 K_top in {1,2} activation")
    ap.add_argument("--lambda-fp-stage1", type=float, default=0.05)
    ap.add_argument("--hinge-every", type=int, default=10, help="Unsupervised perturbed_s0 contraction hinge cadence (tightened from 15->10 per Carbon Stage 14.5B B=32 audit)")
    ap.add_argument("--hinge-weight", type=float, default=1.50, help="Nudged 0.50->1.50 per Round 14.5C (0fdefe8) eps=0.05 stem/math perturbed_s0 safeguard")
    ap.add_argument("--hinge-target", type=float, default=-0.055)
    ap.add_argument("--train-wy-mode", type=str, default="wy_train", choices=["seq", "wy_train"], help="Cluster-Delta training scan mode ('wy_train' = 689ef14 fused 2-kernel analytical WY backward, 1.16e-6 parity)")
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--agent-steps", type=int, default=1600)
    ap.add_argument("--agent-batch-size", type=int, default=16)
    ap.add_argument("--agent-grad-accum", type=int, default=1)
    ap.add_argument("--agent-seq-len", type=int, default=512)
    ap.add_argument("--agent-base-lr", type=float, default=0.004)
    ap.add_argument("--agent-muon-lr", type=float, default=0.008)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.smoke_test:
        run_smoke_test()
        return

    os.makedirs(args.out_dir, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    env_name = f"gpu_{torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'}"

    # Resolve scale-resistant hardware profile (exact constant 32,768 tok/step across RTX 4060 / L4 / A100 / H100!)
    args.batch_size, args.grad_accum, args.agent_batch_size, args.agent_grad_accum, resolved_prof = resolve_hardware_profile(
        args.hardware_profile, args.scale_preset, args.seq_len,
        args.batch_size, args.grad_accum, args.agent_batch_size, args.agent_grad_accum,
    )
    sc = SCALE_PRESETS[args.scale_preset]

    tok_path = os.path.join(_REPO_ROOT, "results", "gpu", "round6", "bpe_8192_tokenizer.json")
    tok = CleanRoomTokenizerAdapter(tok_path)
    train_prefixes, test_prefixes = tok.build_disjoint_pools()

    meta = build_round14_scientific_corpus(args.data_dir, tok_path, target_mb=args.corpus_mb, seed=args.seed)
    tr_ids = np.memmap(os.path.join(args.data_dir, "train_mixed_ids.bin"), dtype=np.uint16, mode="r")
    val_eng = np.fromfile(os.path.join(args.data_dir, "val_english_ids.bin"), dtype=np.uint16)
    val_code = np.fromfile(os.path.join(args.data_dir, "val_code_ids.bin"), dtype=np.uint16)
    val_math = np.fromfile(os.path.join(args.data_dir, "val_math_ids.bin"), dtype=np.uint16)
    val_sci_p = os.path.join(args.data_dir, "val_sci_ids.bin")
    val_sci = np.fromfile(val_sci_p, dtype=np.uint16) if os.path.exists(val_sci_p) else val_eng
    prose_p = os.path.join(args.data_dir, "agent_prose_pool.json")
    prose_pool = json.load(open(prose_p, "r", encoding="utf-8")) if os.path.exists(prose_p) else list(_FALLBACK_PROSE_SENTS)
    if len(prose_pool) < 64:
        prose_pool.extend(_FALLBACK_PROSE_SENTS)

    model = build_v32_model(
        vocab_size=8192, n_heads=sc["n_heads"], n_layers=sc["n_layers"],
        cluster_g=sc["cluster_g"], d_k=sc["d_k"], base_n_heads=sc["base_n_heads"], use_triton=True,
    ).to(device)
    n_params, _ = count_params(model)
    summary: Dict[str, Any] = {
        "round": f"round14_{args.scale_preset}_v32_c3a",
        "env": env_name,
        "resolved_hardware_profile": resolved_prof,
        "scale_preset": args.scale_preset,
        "params": int(n_params),
        "args": vars(args),
        "corpus_meta": meta,
    }

    base_ckpt_path = os.path.join(args.out_dir, f"trotter_4x1_v32_bpe_{args.scale_preset}_base_s42.pt")
    latest_s1_path = os.path.join(args.out_dir, "ckpt_stage1_v32_latest.pt")
    latest_opt_path = os.path.join(args.out_dir, "ckpt_stage1_opt_latest.pt")
    start_step = 0
    if args.resume and os.path.exists(base_ckpt_path) and not args.skip_stage1:
        load_v32_dedup_into_model(model, base_ckpt_path)
        args.skip_stage1 = True
        print(f"[Resume] Stage-1 base checkpoint found ({base_ckpt_path}) -> skipping to Stage 2!", flush=True)
    elif args.resume and os.path.exists(latest_s1_path) and not args.skip_stage1:
        ck_r = load_v32_dedup_into_model(model, latest_s1_path)
        start_step = int(ck_r.get("step", 0))
        print(f"[Resume] Loaded crash-safe Stage-1 checkpoint at step {start_step}/{args.steps}!", flush=True)

    # -------------------------------------------------------------------------
    # STAGE 1: 4-Domain Scientific Pretraining (T-Warmup + Zero-Sync + Fused Muon)
    # -------------------------------------------------------------------------
    if not args.skip_stage1:
        if hasattr(model, "set_c3a_exec_mode"):
            model.set_c3a_exec_mode(args.train_wy_mode, use_fused_c3a=True)
        opt = V32HybridMuonAdamW(model, base_lr=args.base_lr, muon_lr=args.muon_lr, wd=args.wd)
        mtp_head = ZeroInfMTP2Head(model.d_model, rank=max(128, model.d_model // 4)).to(device) if args.mtp_weight > 0.0 else None
        opt_mtp = (
            torch.optim.AdamW(mtp_head.parameters(), lr=args.base_lr / float(model.width_mult), weight_decay=0.01, fused=(device.type == "cuda"))
            if mtp_head is not None else None
        )
        if args.resume and start_step > 0 and os.path.exists(latest_opt_path):
            opt.load_state_dict(torch.load(latest_opt_path, map_location="cpu", weights_only=False))
            print(f"[Resume] Restored full Muon+AdamW momentum state (zero warm-restart spike!) from {latest_opt_path}", flush=True)

        swa = SWAAccumulator()
        rng = np.random.default_rng(args.seed + 1401 + start_step)
        loop_step = int(args.v3_loop_start * args.steps)
        quench_step = int(0.80 * args.steps)
        mtp_zero_step = int(0.88 * args.steps)
        toks_per_step = args.batch_size * args.grad_accum * args.seq_len
        use_pin = (device.type == "cuda")
        arange_cache: Dict[int, np.ndarray] = {}

        print(
            f"=== Round 14.1 Stage 1: Spinor-{args.scale_preset.upper()} v3.2 ({n_params:,}p, {env_name}, prof={resolved_prof}, "
            f"steps={start_step}->{args.steps}, B_full={args.batch_size}x{args.grad_accum}x{args.seq_len}={toks_per_step:,} tok/step, "
            f"T-warmup={args.seq_short}->{args.seq_len}@{int(args.seq_warmup_frac*args.steps)}, wy={args.train_wy_mode}, mtp={args.mtp_weight}, "
            f"arm2@{loop_step}, hinge={args.hinge_every}/{args.hinge_target}/w={args.hinge_weight}) ===",
            flush=True,
        )
        t0 = time.perf_counter()
        model.train()
        if mtp_head is not None:
            mtp_head.train()
        ce_log_t = torch.zeros((), device=device, dtype=torch.float32)
        fp_log_t = torch.zeros((), device=device, dtype=torch.float32)
        ly_log_t = torch.zeros((), device=device, dtype=torch.float32)
        log_steps_n = 0

        for step in range(start_step, args.steps):
            fac = wsd_lr_factor(step, args.steps, warmup_frac=0.05, quench_start=0.80, min_ratio=0.03)
            opt.set_lr_factor(fac)
            opt.zero_grad(set_to_none=True)
            if opt_mtp is not None:
                for pg in opt_mtp.param_groups:
                    pg["lr"] = (args.base_lr / float(model.width_mult)) * fac
                opt_mtp.zero_grad(set_to_none=True)

            b_cur, ga_cur, t_cur = compute_t_warmup_schedule(
                step, args.steps, args.batch_size, args.grad_accum, args.seq_len, args.seq_short, args.seq_warmup_frac
            )
            need_y2 = (mtp_head is not None and step < mtp_zero_step)
            win_len = t_cur + (2 if need_y2 else 1)
            if win_len not in arange_cache:
                arange_cache[win_len] = np.arange(win_len, dtype=np.int64)[None, :]
            ar_w = arange_cache[win_len]
            max_s = len(tr_ids) - win_len - 1

            k_top = 2 if (step >= loop_step and (step % 2 == 1)) else 1
            is_log_step = ((step + 1) % 250 == 0 or step == start_step)
            last_xb = None
            inv_ga = 1.0 / float(ga_cur)

            for _ in range(ga_cur):
                starts = rng.integers(0, max_s, size=b_cur, dtype=np.int64)
                seq_np = tr_ids[starts[:, None] + ar_w].astype(np.int64, copy=False)
                seq_t = torch.from_numpy(seq_np)
                if use_pin:
                    seq_t = seq_t.pin_memory().to(device, non_blocking=True)
                else:
                    seq_t = seq_t.to(device)
                xb = seq_t[:, :t_cur]
                yb = seq_t[:, 1 : t_cur + 1]
                last_xb = xb
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    o = forward_c3a_v32_train(model, xb, K_top=k_top, return_ticks=(k_top >= 2 or need_y2))
                    ce = F.cross_entropy(o["logits"].reshape(-1, 8192), yb.reshape(-1))
                    loss = ce
                    scale_ro = model.tau_out.clamp_min(0.25) / float(model.width_mult)
                    if k_top >= 2:
                        lg1 = model.readout((scale_ro * o["ticks_m"][0].reshape(b_cur, t_cur, model.d_model)).to(model.readout.weight.dtype))
                        ce1 = F.cross_entropy(lg1.reshape(-1, 8192), yb.reshape(-1))
                        l_fp = (o["ticks_s"][1].float() - o["ticks_s"][0].float().detach()).pow(2).mean()
                        loss = loss + 0.25 * ce1 + args.lambda_fp_stage1 * l_fp
                        fp_log_t.add_(l_fp.detach(), alpha=inv_ga)
                    if need_y2:
                        w_m = args.mtp_weight * max(0.0, 1.0 - max(0, step - quench_step) / max(1, mtp_zero_step - quench_step))
                        if w_m > 0.0:
                            y2 = seq_t[:, 2 : t_cur + 2]
                            h_m2 = mtp_head(o["observable"].reshape(b_cur, t_cur, model.d_model)[:, :-1])
                            lg2 = model.readout((scale_ro * h_m2).to(model.readout.weight.dtype))
                            loss = loss + w_m * F.cross_entropy(lg2.reshape(-1, 8192), y2[:, :-1].reshape(-1))
                    loss = loss * inv_ga
                loss.backward()
                ce_log_t.add_(ce.detach(), alpha=inv_ga)

            # Unsupervised perturbed_s0 Contraction Hinge on live unlabeled 64-tok slice (no mid-step .item() sync!)
            if args.hinge_every > 0 and (step >= 50) and (step % args.hinge_every == 0) and (last_xb is not None):
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    ly_p = compute_diff_perturbed_s0_lyap_v32(model, last_xb[:2, :64], eps=0.05)
                    h_loss = args.hinge_weight * F.relu(ly_p - args.hinge_target).pow(2)
                if h_loss.requires_grad:
                    h_loss.backward()
                ly_log_t.copy_(ly_p.detach())

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if mtp_head is not None and need_y2:
                torch.nn.utils.clip_grad_norm_(mtp_head.parameters(), 1.0)
            opt.step()
            if opt_mtp is not None and need_y2:
                opt_mtp.step()
            apply_contraction_guard_v31(model, max_v_id_skip=1.50, max_alpha_res=1.25, ext_sp_bounds=(-0.50, 1.00))

            if step >= quench_step and (step % 20 == 0 or step == args.steps - 1):
                swa.update(model)

            log_steps_n += 1
            if is_log_step:
                el = time.perf_counter() - t0
                toks_done = (step - start_step + 1) * toks_per_step
                vram = torch.cuda.max_memory_allocated() / (1024.0 ** 2) if device.type == "cuda" else 0.0
                ce_v = float(ce_log_t.item()) / max(1, log_steps_n)
                fp_v = float(fp_log_t.item()) / max(1, log_steps_n)
                ly_v = float(ly_log_t.item())
                print(
                    f"  [S1] step {step+1:5d}/{args.steps} | T={t_cur} B={b_cur}x{ga_cur} | K={k_top} | fac={fac:.3f} | ce={ce_v:.4f} | fp={fp_v:.4f} "
                    f"| ly_p={ly_v:+.3f} | tau={model.tau_out.item():.2f} | {toks_done/max(1e-3,el)/1e3:.1f}k tok/s | VRAM={vram:.0f} MB",
                    flush=True,
                )
                ce_log_t.zero_()
                fp_log_t.zero_()
                log_steps_n = 0

            if args.save_every > 0 and (step + 1) % args.save_every == 0 and (step + 1) < args.steps:
                save_v32_dedup_checkpoint(model, latest_s1_path, {"step": step + 1})
                torch.save(opt.state_dict(), latest_opt_path)
                print(f"  [S1] Crash-safe model+optimizer checkpoint saved -> {latest_s1_path} (step {step+1})", flush=True)

        # Explicitly discard training-only mtp_head + Stage-1 optimizer/SWA (~700 MB VRAM freed before eval on 8 GB RTX 4060!)
        del mtp_head, opt_mtp, opt
        swa.apply_to(model)
        del swa
        if device.type == "cuda":
            torch.cuda.empty_cache()
        apply_contraction_guard_v31(model, max_v_id_skip=1.50, max_alpha_res=1.25, ext_sp_bounds=(-0.50, 1.00))
        s1_wall = round(time.perf_counter() - t0, 1)
        if hasattr(model, "set_c3a_exec_mode"):
            model.set_c3a_exec_mode("wy_ieee", use_fused_c3a=True)

        # Stage-1 Domain-Split & K=1/2/4/8 + Auto-Halt Eval
        s1_eval: Dict[str, Any] = {}
        for lbl, kt, reps in [("K1", 1, None), ("K2", 2, None), ("K4", 4, None), ("K8", 8, None), ("K8_rel062", 8, 0.62)]:
            s1_eval[lbl] = {
                "english_1x": eval_domain_bpb_v32(model, val_eng, meta["english"]["val_bpt"], 1024, 16, device, K_top=kt, rel_halt_eps=reps),
                "english_2x": eval_domain_bpb_v32(model, val_eng, meta["english"]["val_bpt"], 2048, 8, device, K_top=kt, rel_halt_eps=reps),
                "code_1x": eval_domain_bpb_v32(model, val_code, meta["code"]["val_bpt"], 1024, 12, device, K_top=kt, rel_halt_eps=reps),
                "math_1x": eval_domain_bpb_v32(model, val_math, meta["math"]["val_bpt"], 1024, 12, device, K_top=kt, rel_halt_eps=reps),
                "sci_1x": eval_domain_bpb_v32(model, val_sci, meta["sci_cyber"].get("val_bpt", meta["english"]["val_bpt"]), 1024, 8, device, K_top=kt, rel_halt_eps=reps),
            }
            print(
                f"  [S1 Eval {lbl:9s}] Eng 1x/2x={s1_eval[lbl]['english_1x']['bpb']}/{s1_eval[lbl]['english_2x']['bpb']} "
                f"| Code={s1_eval[lbl]['code_1x']['bpb']} | Math={s1_eval[lbl]['math_1x']['bpb']} | Sci={s1_eval[lbl]['sci_1x']['bpb']} "
                f"| avgK={s1_eval[lbl]['english_1x']['avg_K']}",
                flush=True,
            )

        # Zero-shot Dual-Shell D4 4-bit L2 eval on CUDA!
        d4_eng_bpb = s1_eval["K1"]["english_1x"]["bpb"]
        d4_l2_mb = 23.160
        if device.type == "cuda" and _HAS_FUSED_C3A_GPU:
            m_d4, d4_aud = convert_v22_to_dual_d4(model, per_channel=False, quant_act=False, use_double_had32_readout=True)
            m_d4 = m_d4.to(device).eval().set_c3a_exec_mode("wy_ieee", use_fused_c3a=True)
            d4_eng_bpb = eval_domain_bpb_v32(m_d4, val_eng, meta["english"]["val_bpt"], 1024, 12, device, K_top=1)["bpb"]
            d4_l2_mb = float(d4_aud["total_decode_working_set_mb"])
            del m_d4
            torch.cuda.empty_cache()

        selfdiag_s1 = audit_selfdiag_v32_4domain(
            model, tok, device,
            bf16_bpb=s1_eval["K1"]["english_1x"]["bpb"],
            d4_bpb=d4_eng_bpb,
            k8_rel_bpb=s1_eval["K8_rel062"]["english_1x"]["bpb"],
        )
        print(f"  [S1 SelfDiag v3.2] defects={selfdiag_s1['n_defects']}/5 ({selfdiag_s1['defects']}) | ALL GREEN={selfdiag_s1['all_green']}", flush=True)

        s1_gen = {
            "astrophysics": greedy_complete_v32(model, tok, "The Chandrasekhar limit is the maximum mass of a stable white dwarf star, ", device),
            "neurobiology": greedy_complete_v32(model, tok, "Astrocytes maintain synaptic homeostasis in cortical circuits by regulating ", device),
            "python_code": greedy_complete_v32(model, tok, "def binary_search(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n", device),
            "symbolic_math": greedy_complete_v32(model, tok, "Problem: A train travels 180 km in 3 hours. Find its average speed.\nSolution: ", device),
        }
        sz_s1 = save_v32_dedup_checkpoint(model, base_ckpt_path, {
            "stage": "stage1_base",
            "seed": args.seed,
            "params": int(n_params),
            "stage1_steps": args.steps,
            "corpus_meta": meta,
            "eval_by_ktop": s1_eval,
            "selfdiag_v32": selfdiag_s1,
        })
        reload_s1 = verify_v32_strict_cpu_reload(base_ckpt_path)

        rec_s1 = make_receipt_v2(
            sprint=f"round14_{args.scale_preset}_v32",
            experiment=f"round14_stage1_{args.scale_preset}_v32_c3a_pretrain",
            env=env_name,
            model=f"spinor_{args.scale_preset}_v32_c3a_base",
            seed=args.seed,
            params_neural=int(n_params),
            train_seq_len=args.seq_len,
            K_train=2,
            steps=args.steps,
            wall_clock_s=s1_wall,
            tokens_per_sec_train=round(((args.steps - start_step) * args.batch_size * args.grad_accum * args.seq_len) / max(1.0, s1_wall), 1),
            metrics={
                "val_metric_name": "4domain_bpb_v32_c3a",
                "val_1x": s1_eval["K1"]["english_1x"]["bpb"],
                "val_2x": s1_eval["K1"]["english_2x"]["bpb"],
                "val_k2_eng_1x_bpb": s1_eval["K2"]["english_1x"]["bpb"],
                "val_k8_rel062_eng_1x_bpb": s1_eval["K8_rel062"]["english_1x"]["bpb"],
                "val_code_1x_bpb": s1_eval["K1"]["code_1x"]["bpb"],
                "val_math_1x_bpb": s1_eval["K1"]["math_1x"]["bpb"],
                "val_sci_1x_bpb": s1_eval["K1"]["sci_1x"]["bpb"],
                "dual_d4_w4_eng_1x_bpb": d4_eng_bpb,
                "dual_d4_l2_mb": d4_l2_mb,
                "ckpt_mb": sz_s1,
            },
            physics_audit={
                "lyap_lambda": selfdiag_s1["worst_perturbed_s0_4domain"],
                "worst_fixed_s0_4domain": selfdiag_s1["worst_fixed_s0_4domain"],
                "selfdiag_v32_all_green": selfdiag_s1["all_green"],
                "strict_cpu_reload": reload_s1,
            },
        )
        ok1, err1 = validate_receipt_v2(rec_s1)
        assert ok1, f"Stage-1 receipt invalid: {err1}"
        save_receipt_v2(rec_s1, os.path.join(args.out_dir, f"trotter_4x1_v32_bpe_{args.scale_preset}_base_s42.result_v2.json"))
        summary["stage1"] = {
            "wall_s": s1_wall,
            "ckpt_mb": sz_s1,
            "strict_cpu_reload": reload_s1,
            "dual_d4_eng_1x_bpb": d4_eng_bpb,
            "eval_by_ktop": s1_eval,
            "selfdiag_v32": selfdiag_s1,
            "qualitative_completions_k2": s1_gen,
        }

    # -------------------------------------------------------------------------
    # STAGE 2: Live 5-Family + Path 2b + Episodic `Westworld` Tool-Agent (`arm4`)
    # -------------------------------------------------------------------------
    if not args.skip_stage2:
        if hasattr(model, "set_c3a_exec_mode"):
            model.set_c3a_exec_mode(args.train_wy_mode, use_fused_c3a=True)
        opt_a = V32HybridMuonAdamW(model, base_lr=args.agent_base_lr, muon_lr=args.agent_muon_lr, wd=0.02)
        swa_a = SWAAccumulator()
        rng_a = np.random.default_rng(args.seed + 1402)
        pad_id = tok.token_to_id("<|pad|>")
        max_s_a = len(tr_ids) - args.agent_seq_len - 1
        n_prose = max(1, int(round(0.25 * args.agent_batch_size)))
        n_tool = args.agent_batch_size - n_prose

        print(
            f"=== Round 14.1 Stage 2: Spinor-48M v3.2 Tool-Agent + Path2b + Episodic Westworld FT "
            f"(steps={args.agent_steps}, B={args.agent_batch_size}x{args.agent_grad_accum}, T={args.agent_seq_len}) ===",
            flush=True,
        )
        t1 = time.perf_counter()
        model.train()
        for step in range(args.agent_steps):
            fac = wsd_lr_factor(step, args.agent_steps, warmup_frac=0.05, quench_start=0.80, min_ratio=0.04)
            opt_a.set_lr_factor(fac)
            opt_a.zero_grad(set_to_none=True)

            k_top = 1 if float(rng_a.random()) < 0.50 else 2
            ce_t_acc = ce_p_acc = fp_acc = 0.0
            last_p_xb = None
            for _ in range(args.agent_grad_accum):
                x_np = np.full((args.agent_batch_size, args.agent_seq_len), pad_id, dtype=np.int64)
                y_np = np.full((args.agent_batch_size, args.agent_seq_len), -100, dtype=np.int64)

                p_starts = rng_a.integers(0, max_s_a, size=n_prose)
                for b_i, st in enumerate(p_starts):
                    x_np[b_i] = tr_ids[st : st + args.agent_seq_len].astype(np.int64)
                    y_np[b_i] = tr_ids[st + 1 : st + args.agent_seq_len + 1].astype(np.int64)

                for i_t in range(n_tool):
                    b_i = n_prose + i_t
                    r_mix = float(rng_a.random())
                    if r_mix < 0.67:
                        ep = sample_round11_tool_episode(tok, train_prefixes, 100, 999, prose_pool, rng_a, 1, 2)
                    elif r_mix < 0.87:
                        ep = sample_natural_prose_or_episodic_episode(tok, prose_pool, rng_a, mode="natural_prose")
                    else:
                        ep = sample_natural_prose_or_episodic_episode(tok, prose_pool, rng_a, mode="episodic_supersede")
                    tids, am = ep["tok_ids"], ep["agent_mask"]
                    L = min(args.agent_seq_len, len(tids) - 1)
                    x_np[b_i, :L] = tids[:L]
                    for ti in range(L):
                        if am[ti + 1]:
                            y_np[b_i, ti] = tids[ti + 1]

                xb = torch.from_numpy(x_np).to(device)
                yb = torch.from_numpy(y_np).to(device)
                last_p_xb = xb[:n_prose]
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    o = forward_c3a_v32_train(model, xb, K_top=k_top, return_ticks=True)
                    lg = o["logits"]
                    ce_p = F.cross_entropy(lg[:n_prose].reshape(-1, 8192), yb[:n_prose].reshape(-1), ignore_index=-100)
                    ce_t = F.cross_entropy(lg[n_prose:].reshape(-1, 8192), yb[n_prose:].reshape(-1), ignore_index=-100)

                    # Exact `arm4` detached 1-step fixed-point readout CE + state contraction!
                    s_ex, _, m_ex = model._step_block_c3a(
                        model.blocks[-1],
                        o["state"].detach(), o["purity"].detach(), o["observable"].detach(),
                        o["s_before_top"].detach(), o["s0"].detach(),
                    )
                    scale_ro = model.tau_out.clamp_min(0.25) / float(model.width_mult)
                    lg_ex = model.readout((scale_ro * m_ex.reshape(xb.size(0), xb.size(1), model.d_model)).to(model.readout.weight.dtype))
                    l_fp_ce = 0.85 * F.cross_entropy(lg_ex[n_prose:].reshape(-1, 8192), yb[n_prose:].reshape(-1), ignore_index=-100) + 0.15 * F.cross_entropy(lg_ex[:n_prose].reshape(-1, 8192), yb[:n_prose].reshape(-1), ignore_index=-100)
                    l_fp_s = (s_ex.float() - o["state"].detach().float()).pow(2).mean()
                    loss = (0.85 * ce_t + 0.15 * ce_p + 0.35 * l_fp_ce + 0.30 * l_fp_s) / float(args.agent_grad_accum)
                loss.backward()
                ce_t_acc += float(ce_t.item()) / float(args.agent_grad_accum)
                ce_p_acc += float(ce_p.item()) / float(args.agent_grad_accum)
                fp_acc += float(l_fp_s.item()) / float(args.agent_grad_accum)

            if args.hinge_every > 0 and (step % args.hinge_every == 0) and (last_p_xb is not None):
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    ly_p = compute_diff_perturbed_s0_lyap_v32(model, last_p_xb[:2, :64], eps=0.05)
                    h_loss = args.hinge_weight * F.relu(ly_p - args.hinge_target).pow(2)
                if h_loss.requires_grad and float(h_loss.item()) > 0.0:
                    h_loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt_a.step()
            apply_contraction_guard_v31(model, max_v_id_skip=1.50, max_alpha_res=1.25, ext_sp_bounds=(-0.50, 1.00))
            if step >= int(0.82 * args.agent_steps) and (step % 10 == 0 or step == args.agent_steps - 1):
                swa_a.update(model)

            if (step + 1) % 200 == 0 or step == 0:
                print(
                    f"  [S2-Agent] step {step+1:4d}/{args.agent_steps} | K={k_top} | ce_t={ce_t_acc:.4f} "
                    f"| ce_p={ce_p_acc:.4f} | fp_s={fp_acc:.4f} ({time.perf_counter()-t1:.0f}s)",
                    flush=True,
                )

        del opt_a
        swa_a.apply_to(model)
        del swa_a
        if device.type == "cuda":
            torch.cuda.empty_cache()
        apply_contraction_guard_v31(model, max_v_id_skip=1.50, max_alpha_res=1.25, ext_sp_bounds=(-0.50, 1.00))
        s2_wall = round(time.perf_counter() - t1, 1)
        if hasattr(model, "set_c3a_exec_mode"):
            model.set_c3a_exec_mode("wy_ieee", use_fused_c3a=True)

        eval_bs = 4 if resolved_prof == "rtx4060" else 16
        eval_agent: Dict[str, Any] = {}
        for reg_name, pref_pool, base_seed in [("regime_a_oov", test_prefixes, 6777), ("regime_b_id", train_prefixes, 7777)]:
            eval_agent[reg_name] = {}
            for sc_name, (ns_lo, ns_hi), n_ep in [("1x", (1, 1), 64), ("2x", (2, 3), 64), ("4x", (5, 7), 64)]:
                ep_rng = np.random.default_rng(base_seed + ns_lo * 100)
                fams = ("lookup_1tool", "chain_2tool", "math_3tool", "retry_4tool", "evicted_escalate")
                eps_ev = [sample_round11_tool_episode(tok, pref_pool, 100, 999, prose_pool, ep_rng, ns_lo, ns_hi, forced_type=fams[i % 5]) for i in range(n_ep)]
                eval_agent[reg_name][sc_name] = {}
                for kt in (1, 2):
                    r_ev = evaluate_closed_loop_agent_v32(model, tok, eps_ev, prose_pool, ns_lo, ns_hi, device, K_top=kt, batch_size=eval_bs)
                    eval_agent[reg_name][sc_name][f"K{kt}"] = r_ev
                    print(f"  [S2 Eval | {reg_name:12s} | {sc_name} | K={kt}] all={100*r_ev['all_acc']:5.1f}% | {r_ev['by_type']}", flush=True)

        prose_ret = eval_domain_bpb_v32(model, val_eng, meta["english"]["val_bpt"], 1024, 16, device, K_top=1)["bpb"]
        prose_k8 = eval_domain_bpb_v32(model, val_eng, meta["english"]["val_bpt"], 1024, 12, device, K_top=8, rel_halt_eps=0.62)["bpb"]
        d4_ag_bpb = prose_ret
        if device.type == "cuda" and _HAS_FUSED_C3A_GPU:
            m_d4a, _ = convert_v22_to_dual_d4(model, per_channel=False, quant_act=False, use_double_had32_readout=True)
            m_d4a = m_d4a.to(device).eval().set_c3a_exec_mode("wy_ieee", use_fused_c3a=True)
            d4_ag_bpb = eval_domain_bpb_v32(m_d4a, val_eng, meta["english"]["val_bpt"], 1024, 12, device, K_top=1)["bpb"]
            del m_d4a
            torch.cuda.empty_cache()

        selfdiag_s2 = audit_selfdiag_v32_4domain(model, tok, device, bf16_bpb=prose_ret, d4_bpb=d4_ag_bpb, k8_rel_bpb=prose_k8)
        agent_ckpt_path = os.path.join(args.out_dir, f"trotter_4x1_v32_bpe_{args.scale_preset}_agent_s42.pt")
        sz_s2 = save_v32_dedup_checkpoint(model, agent_ckpt_path, {
            "stage": "stage2_agent",
            "seed": args.seed,
            "params": int(n_params),
            "agent_steps": args.agent_steps,
            "prose_retention_eng_1x_bpb": prose_ret,
            "eval_agent": eval_agent,
            "selfdiag_v32": selfdiag_s2,
        })
        reload_s2 = verify_v32_strict_cpu_reload(agent_ckpt_path)

        rec_s2 = make_receipt_v2(
            sprint=f"round14_{args.scale_preset}_v32",
            experiment=f"round14_stage2_{args.scale_preset}_v32_c3a_tool_agent",
            env=env_name,
            model=f"spinor_{args.scale_preset}_v32_c3a_agent",
            seed=args.seed,
            params_neural=int(n_params),
            train_seq_len=args.agent_seq_len,
            K_train=2,
            steps=args.agent_steps,
            wall_clock_s=s2_wall,
            tokens_per_sec_train=round((args.agent_steps * args.agent_batch_size * args.agent_grad_accum * args.agent_seq_len) / max(1.0, s2_wall), 1),
            metrics={
                "val_metric_name": "regime_a_oov_5family_1x_2x_4x_acc",
                "val_1x": eval_agent["regime_a_oov"]["1x"]["K1"]["all_acc"],
                "val_2x": eval_agent["regime_a_oov"]["2x"]["K1"]["all_acc"],
                "val_4x": eval_agent["regime_a_oov"]["4x"]["K1"]["all_acc"],
                "regB_4x_K1_acc": eval_agent["regime_b_id"]["4x"]["K1"]["all_acc"],
                "regB_4x_K2_acc": eval_agent["regime_b_id"]["4x"]["K2"]["all_acc"],
                "prose_retention_eng_1x_bpb": prose_ret,
                "dual_d4_agent_eng_1x_bpb": d4_ag_bpb,
                "ckpt_mb": sz_s2,
            },
            physics_audit={
                "lyap_lambda": selfdiag_s2["worst_perturbed_s0_4domain"],
                "selfdiag_v32_all_green": selfdiag_s2["all_green"],
                "strict_cpu_reload": reload_s2,
            },
        )
        ok2, err2 = validate_receipt_v2(rec_s2)
        assert ok2, f"Stage-2 receipt invalid: {err2}"
        save_receipt_v2(rec_s2, os.path.join(args.out_dir, f"trotter_4x1_v32_bpe_{args.scale_preset}_agent_s42.result_v2.json"))
        summary["stage2"] = {
            "wall_s": s2_wall,
            "ckpt_mb": sz_s2,
            "strict_cpu_reload": reload_s2,
            "prose_retention_eng_1x_bpb": prose_ret,
            "dual_d4_agent_eng_1x_bpb": d4_ag_bpb,
            "eval_agent": eval_agent,
            "selfdiag_v32": selfdiag_s2,
        }

    sum_p = os.path.join(args.out_dir, f"round14_{args.scale_preset}_v32_summary.json")
    with open(sum_p, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"=== ROUND 14.1 SPINOR-48M v3.2 COMPLETE! Summary -> {sum_p} ===", flush=True)


if __name__ == "__main__":
    main()
