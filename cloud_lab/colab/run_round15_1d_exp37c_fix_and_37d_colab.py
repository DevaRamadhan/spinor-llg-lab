"""
Round 15.1d (Colab VM T4/L4/A100/CPU-Smoke Ready) — Combined `Exp 37C-fix` + `Exp 37D`
========================================================================================
Single self-contained, crash-safe (`--resume`), zero-Local-PC-dependency runner covering Step 1.5a:

  - **Stage 0 — Self-Contained 3-Domain Corpus + Base `M3c-E` (`600` steps) + Fixed-`Q` `SC-049`:**
      * Loads committed `results/gpu/round6/bpe_8192_tokenizer.json` (`vocab_size = 8,192`).
      * Builds balanced `WikiText-103` (HF streaming w/ offline fallback) + `Python stdlib/purelib` +
        disjoint `SymPy` math corpus (ZERO hardcoded PC paths!).
      * Loads `--base-ckpt` (`strict=True`) OR trains `SpinorV4M3cEColab` (`8,029,433` params: `L=4, H=128,
        d=384`, `48 Ewald + 0 SU(2) + 80 DeltaProduct-2`, Blocks `0..2` `bounded_glu`, Block `3`
        `TiedHopfieldFFN`), verifying monotone Block-3 Free Energy descent across `K = 1..4`.
      * Extracts Fixed-`Q` Two-Pass `MGS2` `SC-049` prose null-space (`32` linears, `>= 75%` free null-space).
      * Mandatory startup parity gate: exact `O(1)` incremental decode cache (`< 1e-4` vs unpadded forward)
        on variable-length left-padded batches for BOTH pure backbone and `O1FailClosedRoleCenteredAlphaB`.

  - **Stage 1 — `Exp 37C-fix` (Opus Q1–Q2 Verified Fixes on `n = 600` OOD, `±4 pt` 95% CI):**
      * **Arm 1:** Pure `M3c-E + Alpha-Events (<ID_0>..<ID_31>) + Canonical-ID <CALL_SYMPY> + Fixed-Q SC-049`.
      * **Arm 2-fix:** `+ 16 KB (64x64) Fail-Closed Role-Centered B` (`score > 0.70` & `id != slot` -> erase
        collided role instead of overwriting at `rho > 0.618`!), `0.30` unscaled Read-Dropout + learned read gate,
        prompt-only `B` writes (eliminates `7/7` `<RES_SYMPY>` two-`sqrt` self-overwrite!), distinct-ID margin
        regularizer + `max_distinct_id_role_cos` telemetry, AND **Canonical-`ID_k` SymPy execution** (`500/500`
        `100.0%` bit-identical `<RES_SYMPY>` renaming invariance, zero alphabetical spelling leak!).

  - **Stage 2 — `Exp 37D-Part1` (Opus Idea #3 Kill Gate — SymPy-Trained Block-3 Free Energy `F` vs `H1`):**
      * Samples `N = 8` candidates on `240` template-disjoint multi-term prompts + `N = 16` candidates on `200`
        held-out `ds_600["ood_combos"]` (`3,200` candidates total) using the fast `O(1)` decode cache.
      * Trains Block-3 Free Energy `F` contrastively (`400` steps, `Fixed-Q SC-049` + `30%` prose replay).
      * Emits automatic `PASS_KEEP_TIED_HOPFIELD` vs `KILL_ENERGY_F_STANDARDIZE_ON_M3C` verdict!

  - **Stage 3 — `Exp 37D-Part2` (Opus Idea #2 + Q4 — 3-Round Wake-Sleep `STaR` vs `STaR + CAS Repair + Plan`):**
      * Closed-form 2-step composite physics derivation suite (`comp_work_to_speed`, `comp_orbital_speed`,
        `comp_el_tangent_freq`, `comp_llg_eval_proj`, `n = 600` OOD eval, `0%` raw & alpha leakage!).
      * Strictly matched `8` step-samples per 2-step wake problem (`Arm S1`: `4` full rollouts `whole` only vs
        `Arm S2`: `2` full rollouts + `4` Step-2 `repair` rollouts branching directly from cloned `O(1)` cache
        state after verified Step-1 `<RES_SYMPY>`, plus narrow stuck-step `plan` contrastive pairs!).
      * Evaluates Round `0..3` on `eval_2step_ood_600`, `ds_600["ood_combos"]`, `ds_600["ood_symbols"]`, `WikiR6`
        drift, `SC-049` drift, and `rescue_rate_on_arm_s1_zero_hit_pct`.

Usage:
  # Full Colab GPU run (T4 / L4 / A100, crash-safe --resume):
  python3 cloud_lab/colab/run_round15_1d_exp37c_fix_and_37d_colab.py \\
      --resume --out-dir results/colab/round15_1d --ckpt-dir /tmp/spinor_r15_1d_ckpts

  # Fast end-to-end CPU smoke test (~20-40s, zero Triton / internet required):
  python3 cloud_lab/colab/run_round15_1d_exp37c_fix_and_37d_colab.py --smoke-test
"""

from __future__ import annotations
import argparse
import ast
import contextlib
import glob
import hashlib
import json
import math
import os
import random
import re
import signal
import sys
import sysconfig
import time
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import numpy as np
import sympy as sp
import torch
import torch.nn as nn
import torch.nn.functional as F

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_THIS_DIR, "..", ".."))
_CODE_DIR = os.path.join(_REPO_ROOT, "code")
for _p in (_REPO_ROOT, _CODE_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from cloud_lab.audit_round6_bpe32m import PureByteLevelBPE  # noqa: E402
from cloud_lab.audit_round7_track7c_32m import WIKI_BLOCKS_R6  # noqa: E402
from cloud_lab.audit_round8_track8c_48m import ENGLISH_STEM_BLOCKS  # noqa: E402
from cloud_lab.colab.run_round11_48m_v3_colab import CleanRoomTokenizerAdapter, SWAAccumulator, wsd_lr_factor  # noqa: E402
from cloud_lab.colab.run_round14_48m_v32_colab import V32HybridMuonAdamW  # noqa: E402
from cloud_lab.exp23c_slop_filter_and_carbonbrain_v5 import filter_track8c_doc  # noqa: E402
from cloud_lab.exp25e_softspace_gems_verify import quantize_dual_shell_d4_tensor, sc049_project_rows_2pass  # noqa: E402
from cloud_lab.exp35_sympy_derivation_dataset import (  # noqa: E402
    OOD_ACC,
    OOD_COEFF,
    OOD_COORD,
    OOD_MASS,
    OOD_VECS,
    OOD_VEL,
    TRAIN_ACC,
    TRAIN_COEFF,
    TRAIN_COORD,
    TRAIN_MASS,
    TRAIN_VECS,
    TRAIN_VEL,
    build_exp35_dataset,
    grade_derivation_sympy,
)
from cloud_lab.receipt_v2 import make_receipt_v2, save_receipt_v2, validate_receipt_v2  # noqa: E402

# Optional GPU Triton imports — NEVER imported at top level on CPU!
_HAS_GPU_M3CE = False
_gpu_build_m3ce_model = None
_gpu_convert_dual_d4_pc = None
_gpu_triton_sl2c_gibbs_tick = None
if torch.cuda.is_available():
    try:
        from gpu_lab.kernels.triton_spinor_v4 import triton_sl2c_gibbs_tick as _gpu_triton_sl2c_gibbs_tick  # noqa: E402
        from gpu_lab.models_spinor_v4 import convert_any_model_to_dual_d4_pc as _gpu_convert_dual_d4_pc  # noqa: E402
        from gpu_lab.models_spinor_v4_r15_1 import build_m3ce_model as _gpu_build_m3ce_model  # noqa: E402
        _HAS_GPU_M3CE = True
    except Exception as _exc:
        print(f"[Warn] Falling back to pure-PyTorch M3c-E on CUDA ({type(_exc).__name__}: {_exc})", flush=True)


def _pad_len_wy(L: int, enabled: bool = True) -> int:
    """Round sequence length up so `(2 * T) >= 64` and `(2 * T) % 32 == 0` hits fast Triton WY."""
    if not enabled:
        return int(L)
    return max(32, ((int(L) + 15) // 16) * 16)


# =============================================================================
# 1. Hardware / AMP Helper & Dual-Backend `SpinorV4M3cEColab` (strict=True!)
# =============================================================================

def get_amp_ctx_and_scaler(device: torch.device) -> Tuple[Callable[[], Any], torch.amp.GradScaler, bool, bool]:
    """Return `(amp_ctx_fn, grad_scaler, use_fp16_t4, is_sm80_plus)` safely for CPU, T4, L4, A100, H100."""
    if device.type != "cuda":
        return (lambda: contextlib.nullcontext()), torch.amp.GradScaler("cpu", enabled=False), False, False
    major, _minor = torch.cuda.get_device_capability(device)
    if major >= 8:
        return (
            (lambda: torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=True)),
            torch.amp.GradScaler("cuda", enabled=False),
            False,
            True,
        )
    # Tesla T4 (SM 7.5): FP16 AMP + GradScaler (never emit bf16 Triton stores!)
    return (
        (lambda: torch.amp.autocast("cuda", dtype=torch.float16, enabled=True)),
        torch.amp.GradScaler("cuda", enabled=True),
        True,
        False,
    )


def _count_params(model: nn.Module) -> int:
    seen = set()
    tot = 0
    for p in model.parameters():
        if id(p) not in seen:
            seen.add(id(p))
            tot += int(p.numel())
    return tot


def _normalize_s2(x: torch.Tensor) -> torch.Tensor:
    return F.normalize(x.float(), dim=-1, eps=1e-8)


def _bound_field_so3(h_raw: torch.Tensor, h_max: float = 4.0) -> torch.Tensor:
    r = h_raw.norm(dim=-1, keepdim=True)
    return h_raw * (float(h_max) * torch.tanh(r / float(h_max)) / r.clamp_min(1e-8))


def _sl2c_gibbs_tick_eager(
    s: torch.Tensor,
    p: torch.Tensor,
    f_in: torch.Tensor,
    h_anc: torch.Tensor,
    s0_bnd: torch.Tensor,
    ext: torch.Tensor,
    raw_a: torch.Tensor,
    raw_b: torch.Tensor,
    raw_zeta: torch.Tensor,
    raw_lam: torch.Tensor,
    h_max: float = 4.0,
    a_max: float = 6.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact pure-PyTorch reference matching `gpu_lab/kernels/triton_spinor_v4.py:triton_sl2c_gibbs_tick`."""
    B, T, H, _ = s.shape
    sf = s.float()
    pf = p.float().reshape(B, T, H, 1)
    a_rate = F.softplus(raw_a.float()).clamp(0.01, 4.0).view(1, 1, H, 1)
    b_rate = raw_b.float().clamp(-4.0, 4.0).view(1, 1, H, 1)
    zeta = F.softplus(raw_zeta.float()).clamp(0.0, 1.50).view(1, 1, H, 1)
    lam = F.softplus(raw_lam.float()).clamp(0.01, 6.0).view(1, 1, H, 1)
    ext_v = ext.float().reshape(1, 1, -1, 1)

    h_raw = f_in.float() + zeta * s0_bnd.float() + ext_v * h_anc.float()
    h = _bound_field_so3(h_raw, h_max=h_max)
    hn = h.norm(dim=-1, keepdim=True)
    h_hat = torch.where(hn > 1e-8, h / hn.clamp_min(1e-8), torch.zeros_like(h))

    a_val = (a_rate * hn).clamp_max(a_max)
    b_val = b_rate * hn

    c = (sf * h_hat).sum(dim=-1, keepdim=True).clamp(-1.0, 1.0)
    s_perp = sf - c * h_hat
    u_vec = torch.cross(h_hat, s_perp, dim=-1)
    rot_perp = s_perp * torch.cos(b_val) + u_vec * torch.sin(b_val)

    e_a = torch.exp(-a_val)
    e2_a = e_a * e_a
    inv_1pe2 = 1.0 / (1.0 + e2_a)
    sech = (2.0 * e_a) * inv_1pe2
    one_m_th = (2.0 * e2_a) * inv_1pe2
    den = ((1.0 + c) - c * one_m_th).clamp_min(1e-5)
    cth = (1.0 + c) - one_m_th

    s_new = _normalize_s2((sech * rot_perp + cth * h_hat) / den)
    tau = torch.tanh(hn)
    p_new = (tau + (pf - tau) * torch.exp(-lam)).clamp(0.02, 1.0)
    m_new = p_new * s_new
    return s_new, p_new, m_new


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (y * self.weight.float()).to(x.dtype)


class EagerTiedHopfieldFFN(nn.Module):
    def __init__(self, d_model: int, d_hop: int, width_mult: float = 1.0):
        super().__init__()
        self.d_model = int(d_model)
        self.d_hop = int(d_hop)
        self.w_hop = nn.Linear(d_model, d_hop, bias=True)
        self.scale = 1.0 / math.sqrt(max(1.0, float(d_hop) / float(d_model)))
        with torch.no_grad():
            nn.init.normal_(self.w_hop.weight, std=0.05 / math.sqrt(max(1.0, float(width_mult))))
            nn.init.zeros_(self.w_hop.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.tanh(self.w_hop(x))
        return F.linear(h, self.w_hop.weight.t()) * self.scale


class EagerGlialField(nn.Module):
    """Exact pure-PyTorch `SpinorV4FinalGlialField` (`n_su2=0`, `48 Ew + 80 DP2` at 8M) matching `strict=True`."""

    def __init__(
        self,
        n_heads: int = 128,
        n_ewald: int = 48,
        n_delta: int = 80,
        cluster_g: int = 16,
        d_k: int = 48,
        lam_min: float = 0.002,
        width_mult: float = 1.0,
    ):
        super().__init__()
        assert n_ewald + n_delta == n_heads
        assert n_delta % cluster_g == 0
        self.n_heads = int(n_heads)
        self.d_model = 3 * self.n_heads
        self.n_ewald = int(n_ewald)
        self.n_su2 = 0
        self.n_delta_spinors = int(n_delta)
        self.cluster_g = int(cluster_g)
        self.n_clusters = int(n_delta // cluster_g)
        self.d_k = int(d_k)
        self.d_v = 3 * self.cluster_g
        self.dp_steps = 2
        self.lam_min = float(lam_min)
        self.spatial_bound = 2.0

        self.short_conv = nn.Conv1d(self.d_model, self.d_model, kernel_size=3, groups=self.d_model, bias=False)
        self.alpha_short = nn.Parameter(torch.tensor(0.30))

        self.ewald_j_proj = nn.Linear(self.d_model, 3 * self.n_ewald, bias=False)
        self.ewald_emit_gate = nn.Linear(self.d_model, self.n_ewald, bias=True)
        nn.init.constant_(self.ewald_emit_gate.bias, 0.0)
        lams = torch.logspace(math.log10(max(lam_min, 0.002)), math.log10(0.8), self.n_ewald)
        self.raw_lambda_fwd = nn.Parameter(torch.log(torch.expm1(lams).clamp_min(1e-4)))
        self.alpha_ewald = nn.Parameter(torch.tensor(0.35))

        Nc, dk, dv = self.n_clusters, self.d_k, self.d_v
        qkv_dim = Nc * (3 * dk + 2 * dv)
        self.qkv_proj = nn.Linear(self.d_model, qkv_dim, bias=False)
        self.qkv_conv = nn.Conv1d(qkv_dim, qkv_dim, kernel_size=4, groups=qkv_dim, bias=False)
        self.gate_proj = nn.Linear(self.d_model, 3 * Nc, bias=True)
        self.o_gate = nn.Linear(self.d_model, 3 * self.n_delta_spinors, bias=True)
        self.v_id_skip = nn.Parameter(torch.tensor(0.5))
        self.alpha_delta = nn.Parameter(torch.tensor(0.45))
        with torch.no_grad():
            nn.init.zeros_(self.o_gate.weight)
            nn.init.constant_(self.o_gate.bias, 1.0)
            hls = torch.logspace(math.log10(16.0), math.log10(4096.0), Nc)
            gam_t = torch.exp(-math.log(2.0) / hls).clamp(0.05, 0.9995)
            gam_b = torch.log(gam_t / (1.0 - gam_t))
            bet_b = torch.linspace(-0.7, -2.0, Nc)
            self.gate_proj.bias[:Nc].copy_(bet_b)
            self.gate_proj.bias[Nc : 2 * Nc].copy_(bet_b - 0.3)
            self.gate_proj.bias[2 * Nc :].copy_(gam_b)

        self.spatial_out = nn.Linear(self.d_model, self.d_model, bias=False)
        self.alpha_sp_res = nn.Parameter(torch.tensor(0.5))
        with torch.no_grad():
            nn.init.normal_(self.spatial_out.weight, std=0.05 / math.sqrt(max(1.0, float(width_mult))))

    def forward(self, s_dir: torch.Tensor, m_obs: torch.Tensor, wy_mode: str = "seq") -> torch.Tensor:
        B, T, H, _ = s_dir.shape
        m_flat = m_obs.reshape(B, T, 3 * H)
        short = self.short_conv(F.pad(m_flat.transpose(1, 2), (2, 0))).transpose(1, 2).reshape(B, T, H, 3)

        # Ewald causal scan matching triton_spinor_ops.py L582-584
        gate = torch.sigmoid(self.ewald_emit_gate(m_flat)).unsqueeze(-1).float()
        j_e = self.ewald_j_proj(m_flat).reshape(B, T, self.n_ewald, 3).float() * gate
        lam = F.softplus(self.raw_lambda_fwd.float()).clamp(self.lam_min, 5.0)
        ew_alpha = torch.exp(-lam).view(1, self.n_ewald, 1)
        ew_norm = (1.0 - torch.exp(-lam)).clamp_min(0.05).view(1, self.n_ewald, 1)
        ew_s = torch.zeros((B, self.n_ewald, 3), device=s_dir.device, dtype=torch.float32)
        ew_outs = []
        for t in range(T):
            ew_s = ew_alpha * ew_s + ew_norm * j_e[:, t]
            ew_outs.append(ew_s)
        ew = (self.alpha_ewald.float() * torch.stack(ew_outs, dim=1)).to(short.dtype)

        # DeltaProduct-2 causal scan matching triton_spinor_v4.py L692-700
        Nc, dk, dv = self.n_clusters, self.d_k, self.d_v
        qkv_c = self.qkv_conv(F.pad(self.qkv_proj(m_flat).transpose(1, 2), (3, 0))).transpose(1, 2).float()
        og = torch.sigmoid(self.o_gate(m_flat).float())
        gates = self.gate_proj(m_flat).float()
        s_delta = _normalize_s2(s_dir[:, :, self.n_ewald :, :])

        q_r, k1_r, k2_r, v1_r, v2_r = torch.split(qkv_c, [Nc * dk, Nc * dk, Nc * dk, Nc * dv, Nc * dv], dim=-1)
        q = F.normalize(F.silu(q_r).reshape(B, T, Nc, dk), dim=-1, eps=1e-6)
        k1 = F.normalize(F.silu(k1_r).reshape(B, T, Nc, dk), dim=-1, eps=1e-6)
        k2 = F.normalize(F.silu(k2_r).reshape(B, T, Nc, dk), dim=-1, eps=1e-6)
        v1 = _normalize_s2(v1_r.reshape(B, T, self.n_delta_spinors, 3) + self.v_id_skip.float() * s_delta).reshape(B, T, Nc, dv)
        v2 = _normalize_s2(v2_r.reshape(B, T, self.n_delta_spinors, 3) + self.v_id_skip.float() * s_delta).reshape(B, T, Nc, dv)
        b1 = 2.0 * torch.sigmoid(gates[..., :Nc])
        b2 = 2.0 * torch.sigmoid(gates[..., Nc : 2 * Nc])
        gam = torch.sigmoid(gates[..., 2 * Nc :])

        M = torch.zeros((B, Nc, dk, dv), device=s_dir.device, dtype=torch.float32)
        dp_outs = []
        for t in range(T):
            k1t = k1[:, t]
            u1 = b1[:, t, :, None] * (v1[:, t] - torch.einsum("bhk,bhkv->bhv", k1t, M))
            M = gam[:, t, :, None, None] * M + torch.einsum("bhk,bhv->bhkv", k1t, u1)
            k2t = k2[:, t]
            u2 = b2[:, t, :, None] * (v2[:, t] - torch.einsum("bhk,bhkv->bhv", k2t, M))
            M = M + torch.einsum("bhk,bhv->bhkv", k2t, u2)
            dp_outs.append(torch.einsum("bhk,bhkv->bhv", q[:, t], M))
        mem = torch.stack(dp_outs, dim=1)
        mem_gated = (mem.reshape(B, T, self.n_delta_spinors * 3) * og).to(short.dtype)
        d_part = self.alpha_delta.to(short.dtype) * mem_gated.reshape(B, T, self.n_delta_spinors, 3)

        a_h3 = self.alpha_short.to(short.dtype) * short + torch.cat([ew, d_part], dim=2)
        a_h3 = _bound_field_so3(a_h3.float(), self.spatial_bound).to(short.dtype)
        a_flat = a_h3.reshape(B, T, 3 * H)
        return (self.spatial_out(a_flat) + self.alpha_sp_res.to(short.dtype) * a_flat).reshape(B, T, H, 3)


class EagerM3cEBlock(nn.Module):
    def __init__(
        self,
        n_heads: int,
        n_ewald: int,
        n_delta: int,
        cluster_g: int,
        d_k: int,
        d_ff: int,
        ffn_type: str = "bounded_glu",
        width_mult: float = 1.0,
    ):
        super().__init__()
        self.n_heads = int(n_heads)
        self.d_model = 3 * self.n_heads
        self.ffn_type = str(ffn_type)
        self.h_max = 4.0
        self.a_max = 6.0
        self.glial = EagerGlialField(
            n_heads=n_heads, n_ewald=n_ewald, n_delta=n_delta,
            cluster_g=cluster_g, d_k=d_k, width_mult=width_mult,
        )
        if self.ffn_type == "tied_hopfield":
            self.hopfield = EagerTiedHopfieldFFN(self.d_model, d_ff, width_mult=width_mult)
        else:
            self.in_fuse = nn.Linear(self.d_model, 2 * d_ff, bias=False)
            self.out_field = nn.Linear(d_ff, self.d_model, bias=False)
            with torch.no_grad():
                nn.init.normal_(self.out_field.weight, std=0.05 / math.sqrt(max(1.0, float(width_mult))))

        self.ext_sp = nn.Parameter(torch.full((1, 1, n_heads, 1), 0.4))
        self.ext_loc = nn.Parameter(torch.full((1, 1, n_heads, 1), 1.0))
        self.raw_a_sp = nn.Parameter(torch.full((n_heads,), -0.4))
        self.raw_b_sp = nn.Parameter(torch.randn(n_heads) * 0.15)
        self.raw_zeta_sp = nn.Parameter(torch.full((n_heads,), -1.8))
        self.raw_lam_sp = nn.Parameter(torch.full((n_heads,), -1.0))
        self.raw_a_loc = nn.Parameter(torch.full((n_heads,), -0.4))
        self.raw_b_loc = nn.Parameter(torch.randn(n_heads) * 0.15)
        self.raw_zeta_loc = nn.Parameter(torch.full((n_heads,), -2.0))
        self.raw_lam_loc = nn.Parameter(torch.full((n_heads,), -1.0))

    def _tick(self, s, p, f_in, h_anc, s0_bnd, which: str):
        ext = self.ext_sp if which == "sp" else self.ext_loc
        ra = self.raw_a_sp if which == "sp" else self.raw_a_loc
        rb = self.raw_b_sp if which == "sp" else self.raw_b_loc
        rz = self.raw_zeta_sp if which == "sp" else self.raw_zeta_loc
        rl = self.raw_lam_sp if which == "sp" else self.raw_lam_loc
        return _sl2c_gibbs_tick_eager(s, p, f_in, h_anc, s0_bnd, ext, ra, rb, rz, rl, self.h_max, self.a_max)

    def forward(self, s, p, m, h_anc, s0_bnd, wy_mode: str = "seq", return_hext: bool = False):
        B, T, H, _ = s.shape
        a_sp = self.glial(s, m, wy_mode=wy_mode)
        s_half, p_half, m_half = self._tick(s, p, a_sp, h_anc, s0_bnd, "sp")
        x = m_half.reshape(B, T, 3 * H).to(a_sp.dtype)
        if self.ffn_type == "tied_hopfield":
            h_nl = self.hopfield(x).reshape(B, T, H, 3)
        else:
            ug = self.in_fuse(x)
            half = ug.shape[-1] // 2
            nl = torch.tanh(ug[..., half:]) * torch.tanh(ug[..., :half])
            h_nl = self.out_field(nl).reshape(B, T, H, 3)
        s_out, p_out, m_out = self._tick(s_half, p_half, h_nl, s_half, s0_bnd, "loc")
        if return_hext:
            z_loc = F.softplus(self.raw_zeta_loc.float()).clamp(0.0, 1.50).view(1, 1, H, 1)
            h_ext = self.ext_loc.float() * s_half.float() + z_loc * s0_bnd.float()
            return s_out, p_out, m_out, h_ext
        return s_out, p_out, m_out


class SpinorV4M3cEColab(nn.Module):
    """Exact pure-PyTorch mirror of `build_m3ce_model` (`strict=True` state_dict parity)."""

    def __init__(
        self,
        vocab_size: int = 8192,
        n_heads: int = 128,
        n_layers: int = 4,
        n_ewald: int = 48,
        n_delta: int = 80,
        cluster_g: int = 16,
        d_k: int = 48,
        d_ff_body: int = 376,
        d_hop_top: int = 1128,
        base_n_heads: int = 48,
    ):
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.n_heads = int(n_heads)
        self.d_model = 3 * self.n_heads
        self.n_layers = int(n_layers)
        self.n_loop_blocks = 1
        self.width_mult = float(n_heads) / float(base_n_heads)
        self.wy_mode = "seq"

        self.embed = nn.Embedding(vocab_size, self.d_model)
        self.blocks = nn.ModuleList([
            EagerM3cEBlock(
                n_heads=n_heads, n_ewald=n_ewald, n_delta=n_delta,
                cluster_g=cluster_g, d_k=d_k,
                d_ff=(d_hop_top if i == n_layers - 1 else d_ff_body),
                ffn_type=("tied_hopfield" if i == n_layers - 1 else "bounded_glu"),
                width_mult=self.width_mult,
            )
            for i in range(n_layers)
        ])
        self.tau_out = nn.Parameter(torch.tensor(math.sqrt(3.0) * self.width_mult))
        self.readout = nn.Linear(self.d_model, vocab_size, bias=False)
        self.readout.weight = self.embed.weight
        with torch.no_grad():
            nn.init.normal_(self.embed.weight, std=0.04)

    def block3_free_energy(self, m_3: torch.Tensor, h_ext_3: torch.Tensor, temp: float = 1.0) -> torch.Tensor:
        B, T, H, _ = m_3.shape
        mf = m_3.float()
        hf = h_ext_3.float()
        hop = self.blocks[-1].hopfield
        e_ext = -(hf * mf).sum(dim=(-2, -1))
        z = F.linear(mf.reshape(B, T, 3 * H), hop.w_hop.weight.float(), hop.w_hop.bias.float())
        az = z.abs()
        e_hop = -float(hop.scale) * (az + F.softplus(-2.0 * az) - math.log(2.0)).sum(dim=-1)
        p = mf.norm(dim=-1).clamp(1e-6, 1.0 - 1e-6)
        qp, qn = 0.5 * (1.0 + p), 0.5 * (1.0 - p)
        ent = (qp * torch.log(qp) + qn * torch.log(qn)).sum(dim=-1)
        return e_ext + e_hop + float(temp) * ent

    def _readout_from_m(self, m: torch.Tensor) -> torch.Tensor:
        B, T, H, _ = m.shape
        scale_ro = self.tau_out.clamp_min(0.25) / float(self.width_mult)
        m_scaled = (scale_ro * m.reshape(B, T, 3 * H)).to(self.embed.weight.dtype)
        return self.readout(m_scaled)

    def rollout_states(self, s0: torch.Tensor, s0_bnd: torch.Tensor, K_top: int = 1, return_energy: bool = False):
        s = s0
        p = torch.ones((s0.shape[0], s0.shape[1], s0.shape[2], 1), device=s0.device, dtype=torch.float32)
        m = s0
        ticks_m: List[torch.Tensor] = []
        h_ext_last = None
        for idx in range(self.n_layers - 1):
            s, p, m = self.blocks[idx](s, p, m, (s0_bnd if idx == 0 else s), s0_bnd, wy_mode=self.wy_mode)
        ha_top = s
        for _k in range(max(1, int(K_top))):
            if return_energy:
                s, p, m, h_ext_last = self.blocks[-1](s, p, m, ha_top, s0_bnd, wy_mode=self.wy_mode, return_hext=True)
            else:
                s, p, m = self.blocks[-1](s, p, m, ha_top, s0_bnd, wy_mode=self.wy_mode)
            ticks_m.append(m)
        if return_energy:
            return s, p, m, ticks_m, self.block3_free_energy(m, h_ext_last)
        return s, p, m, ticks_m

    def forward(
        self,
        tokens: torch.Tensor,
        K_top: int = 1,
        return_ticks_m: bool = False,
        return_energy: bool = False,
    ) -> Dict[str, Any]:
        B, T = tokens.shape
        h_emb = self.embed(tokens).reshape(B, T, self.n_heads, 3)
        s0 = _normalize_s2(h_emb)
        if return_energy:
            _s, _p, m, ticks_m, fe = self.rollout_states(s0, s0, K_top=K_top, return_energy=True)
        else:
            _s, _p, m, ticks_m = self.rollout_states(s0, s0, K_top=K_top, return_energy=False)
            fe = None
        out: Dict[str, Any] = {"logits": self._readout_from_m(m)}
        if return_ticks_m:
            out["ticks_m"] = ticks_m
        if return_energy:
            out["free_energy_block3"] = fe
        return out


def build_backbone_model(vocab_size: int, device: torch.device, smoke_test: bool) -> nn.Module:
    if smoke_test:
        return SpinorV4M3cEColab(
            vocab_size=vocab_size, n_heads=16, n_layers=4,
            n_ewald=4, n_delta=12, cluster_g=4, d_k=16,
            d_ff_body=32, d_hop_top=64, base_n_heads=16,
        ).to(device)
    if device.type == "cuda" and _HAS_GPU_M3CE and _gpu_build_m3ce_model is not None:
        m = _gpu_build_m3ce_model(vocab_size, algo_small=False).to(device)
        m.wy_mode = "wy_train"
        return m
    return SpinorV4M3cEColab(vocab_size=vocab_size).to(device)


def clamp_ext_sp(bb: nn.Module, max_ext_sp: float = 1.0) -> None:
    with torch.no_grad():
        for blk in bb.blocks:
            blk.ext_sp.clamp_(max=float(max_ext_sp))


def compute_diff_all4_lyap(bb: nn.Module, xh: torch.Tensor, amp_ctx: Callable[[], Any], eps: float = 0.05) -> torch.Tensor:
    B, T = xh.shape
    with amp_ctx():
        h_emb = bb.embed(xh).reshape(B, T, bb.n_heads, 3)
        s0 = _normalize_s2(h_emb)
        s0_k = _normalize_s2(s0 + torch.randn_like(s0) * float(eps))
        d0 = (s0_k - s0).norm(dim=-1).mean().clamp_min(1e-6)
        sc, _, _, _ = bb.rollout_states(s0, s0, K_top=1)
        sk, _, _, _ = bb.rollout_states(s0_k, s0_k, K_top=1)
    d_out = (_normalize_s2(sk) - _normalize_s2(sc)).norm(dim=-1).mean().clamp_min(1e-8)
    return torch.log(d_out / d0) / float(bb.n_layers)


@torch.no_grad()
def eval_block3_fe_ticks(bb: nn.Module, x_eval: torch.Tensor, K_max: int = 4) -> Dict[str, Any]:
    bb.eval()
    B, T = x_eval.shape
    H = bb.n_heads
    s0 = _normalize_s2(bb.embed(x_eval).reshape(B, T, H, 3))
    s, p, m = s0, torch.ones((B, T, H, 1), device=x_eval.device, dtype=torch.float32), s0
    for idx in range(bb.n_layers - 1):
        s, p, m = bb.blocks[idx](s, p, m, (s0 if idx == 0 else s), s0, wy_mode=bb.wy_mode)
    ha_top, top_blk = s, bb.blocks[-1]
    fe_ticks: List[float] = []
    hop_deltas: List[float] = []
    for _ in range(K_max):
        a_sp = top_blk.glial(s, m, wy_mode=bb.wy_mode)
        sh, ph, mh = top_blk._tick(s, p, a_sp, ha_top, s0, "sp")
        h_nl = top_blk.hopfield(mh.reshape(B, T, 3 * H).to(a_sp.dtype)).reshape(B, T, H, 3)
        s, p, m = top_blk._tick(sh, ph, h_nl, sh, s0, "loc")
        z_loc = F.softplus(top_blk.raw_zeta_loc.float()).clamp(0.0, 1.50).view(1, 1, H, 1)
        h_ext = top_blk.ext_loc.float() * sh.float() + z_loc * s0.float()
        f_h = float(bb.block3_free_energy(mh, h_ext).mean().item())
        f_o = float(bb.block3_free_energy(m, h_ext).mean().item())
        fe_ticks.append(round(f_o, 3))
        hop_deltas.append(round(f_o - f_h, 3))
    return {
        "fe_by_tick_k1_to_k4": fe_ticks,
        "hopfield_substep_delta_k1_to_k4": hop_deltas,
        "monotone_k1_to_k4": all(fe_ticks[i + 1] <= fe_ticks[i] + 1e-4 for i in range(len(fe_ticks) - 1)),
        "all_hopfield_substeps_descent": all(d < 0.0 for d in hop_deltas),
    }


# =============================================================================
# 2. Alpha-Events (`ID_0..ID_31`) & Canonical-`ID_k` AST-Sandboxed SymPy CAS
# =============================================================================

ALPHA_EVENT_TOKEN_IDS: Tuple[int, ...] = (
    182, 186, 188, 189, 190, 191, 192, 193,
    194, 195, 196, 197, 198, 199, 200, 201,
    202, 203, 204, 205, 206, 207, 208, 209,
    210, 211, 212, 213, 215, 216, 217, 218,
)
N_ALPHA_SLOTS: int = len(ALPHA_EVENT_TOKEN_IDS)
ALPHA_ID_TO_SLOT: Dict[int, int] = {tid: k for k, tid in enumerate(ALPHA_EVENT_TOKEN_IDS)}

RESERVED_MATH_KEYWORDS: Set[str] = {
    "Family", "Given", "From", "Euler", "Lagrange", "LHS", "Integrate", "Evaluate", "Solve", "Compute",
    "Then", "Step", "Using", "Find", "Determine", "At", "With", "Let",
    "work_energy", "euler_lagrange", "energy_conserv", "cross_llg",
    "comp_work_to_speed", "comp_orbital_speed", "comp_el_tangent_freq", "comp_llg_eval_proj",
    "force", "derive", "the", "work", "done", "from", "to", "Lagrangian", "with", "coordinate",
    "velocity", "and", "acceleration", "energy", "conservation", "solve", "for", "positive", "speed",
    "vectors", "write", "compute", "dot", "product", "equation", "rhs", "potential", "rest", "initial",
    "starting", "particle", "mass", "radius", "circular", "orbit", "orbital", "tangent", "frequency",
    "small", "oscillation", "evaluate", "magnitude", "when", "using", "result", "step", "first", "then",
    "integrate", "diff", "simplify", "solve_pos", "vec3_dot_simplify", "cross", "sqrt", "Rational", "Abs",
    "S2", "sdotH", "ERR_EXEC", "ERR_SYNTAX", "ERR_TIMEOUT", "ERR_EMPTY",
}

_ALPHA_LEX_RE = re.compile(
    r"</?[A-Z_0-9]+>"
    r"|\bd/dt\b"
    r"|\bdL/d([A-Za-z_][A-Za-z0-9_]*)"
    r"|\bforce F(?=\()"
    r"|\bwork W\b"
    r"|\bpotential U(?=\()"
    r"|(?<=[A-Za-z0-9_)]) x (?=[A-Za-z0-9_(])"
    r"|(?<![A-Za-z0-9_])[A-Za-z_][A-Za-z0-9_]*"
)


def detect_bound_math_names(prompt: str) -> Set[str]:
    b: Set[str] = set()
    m = re.search(r"\bLagrangian\s+([A-Za-z_][A-Za-z0-9_]*)\s*=", prompt)
    if m:
        b.add(m.group(1))
    return b


def encode_alpha_segment(
    text: str,
    raw_tok: Any,
    sym2slot: Dict[str, int],
    slot2sym: Dict[int, str],
    bound_names: Set[str],
    slot_pool: Optional[List[int]] = None,
) -> List[int]:
    ids: List[int] = []
    buf = ""
    last = 0

    def _emit_ident(nm: str) -> None:
        nonlocal buf
        if buf:
            ids.extend(raw_tok.encode(buf).ids)
            buf = ""
        if nm not in sym2slot:
            idx = len(sym2slot)
            assert idx < N_ALPHA_SLOTS, f"Exceeded {N_ALPHA_SLOTS} alpha slots: {text[:120]}"
            k = slot_pool[idx] if slot_pool is not None else idx
            sym2slot[nm] = k
            slot2sym[k] = nm
        ids.append(ALPHA_EVENT_TOKEN_IDS[sym2slot[nm]])

    for m in _ALPHA_LEX_RE.finditer(text):
        s, e = m.start(), m.end()
        tok_s = m.group(0)
        if s > last:
            buf += text[last:s]
        if m.group(1) is not None:
            buf += "dL/d"
            _emit_ident(m.group(1))
        elif (
            tok_s.startswith("<")
            or tok_s in ("d/dt", "force F", "work W", "potential U", " x ")
            or tok_s in RESERVED_MATH_KEYWORDS
            or tok_s in bound_names
        ):
            buf += tok_s
        else:
            _emit_ident(tok_s)
        last = e
    if last < len(text):
        buf += text[last:]
    if buf:
        ids.extend(raw_tok.encode(buf).ids)
    return ids


def decode_alpha_ids(token_ids: List[int], tok: CleanRoomTokenizerAdapter, slot2sym: Dict[int, str]) -> str:
    out: List[str] = []
    buf: List[int] = []
    for tid in token_ids:
        k = ALPHA_ID_TO_SLOT.get(int(tid), -1)
        if k >= 0:
            if buf:
                out.append(tok.decode_ids(buf))
                buf = []
            out.append(slot2sym.get(k, f"UNK_ID_{k}"))
        else:
            buf.append(int(tid))
    if buf:
        out.append(tok.decode_ids(buf))
    return "".join(out)


def decode_alpha_to_canonical_ids(token_ids: List[int], tok: CleanRoomTokenizerAdapter) -> str:
    """Q2 Fix: replace `<ID_k>` tokens with canonical `ID_k` strings for zero-leak SymPy execution."""
    out: List[str] = []
    buf: List[int] = []
    for tid in token_ids:
        k = ALPHA_ID_TO_SLOT.get(int(tid), -1)
        if k >= 0:
            if buf:
                out.append(tok.decode_ids(buf))
                buf = []
            out.append(f"ID_{k}")
        else:
            buf.append(int(tid))
    if buf:
        out.append(tok.decode_ids(buf))
    return "".join(out)


_CANON_ID_RE = re.compile(r"\bID_(\d+)\b")


def encode_canonical_text_to_alpha_ids(text: str, raw_tok: Any) -> List[int]:
    """Re-encode canonical `<RES_SYMPY> ... </RES_SYMPY>` directly back to exact `<ID_k>` token IDs!"""
    ids: List[int] = []
    last = 0
    for m in _CANON_ID_RE.finditer(text):
        if m.start() > last:
            ids.extend(raw_tok.encode(text[last : m.start()]).ids)
        k = int(m.group(1))
        if 0 <= k < N_ALPHA_SLOTS:
            ids.append(ALPHA_EVENT_TOKEN_IDS[k])
        else:
            ids.extend(raw_tok.encode(m.group(0)).ids)
        last = m.end()
    if last < len(text):
        ids.extend(raw_tok.encode(text[last:]).ids)
    return ids


def canonical_to_raw_text(canon_txt: str, slot2sym: Dict[int, str]) -> str:
    return _CANON_ID_RE.sub(lambda m: slot2sym.get(int(m.group(1)), f"UNK_ID_{m.group(1)}"), canon_txt)


# Self-contained AST-sandboxed SymPy CAS evaluator (zero eval/exec, zero gpu_lab dependency!)
class _SymPyTimeout(Exception):
    pass


def _timeout_handler(_signum, _frame):
    raise _SymPyTimeout("SymPy CAS timeout")


def _flatten_mul(node: ast.AST) -> List[ast.AST]:
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        return _flatten_mul(node.left) + _flatten_mul(node.right)
    return [node]


def _eval_vec3_ast(node: ast.AST, v1_nm: str, v2_nm: str, v1_m: sp.Matrix, v2_m: sp.Matrix, env_scalars: Dict[str, Any]) -> Any:
    if isinstance(node, ast.UnaryOp):
        val = _eval_vec3_ast(node.operand, v1_nm, v2_nm, v1_m, v2_m, env_scalars)
        return +val if isinstance(node.op, ast.UAdd) else -val
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
        l = _eval_vec3_ast(node.left, v1_nm, v2_nm, v1_m, v2_m, env_scalars)
        r = _eval_vec3_ast(node.right, v1_nm, v2_nm, v1_m, v2_m, env_scalars)
        return (l + r) if isinstance(node.op, ast.Add) else (l - r)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "cross":
        if len(node.args) != 2:
            raise ValueError("cross takes 2 vectors")
        a = _eval_vec3_ast(node.args[0], v1_nm, v2_nm, v1_m, v2_m, env_scalars)
        b = _eval_vec3_ast(node.args[1], v1_nm, v2_nm, v1_m, v2_m, env_scalars)
        return a.cross(b)
    if isinstance(node, ast.Name):
        if node.id == v1_nm:
            return v1_m
        if node.id == v2_nm:
            return v2_m
        return _eval_ast_node(node, env_scalars, allow_vec=False)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        factors = _flatten_mul(node)
        vec_idx = -1
        for i, fn in enumerate(factors):
            if isinstance(fn, ast.Call) and isinstance(fn.func, ast.Name) and fn.func.id == "cross":
                vec_idx = i
            elif isinstance(fn, ast.BinOp) and isinstance(fn.op, (ast.Add, ast.Sub)):
                vec_idx = i
        if vec_idx < 0:
            for i in range(len(factors) - 1, -1, -1):
                fn = factors[i]
                if isinstance(fn, ast.Name) and fn.id in (v1_nm, v2_nm):
                    vec_idx = i
                    break
        if vec_idx < 0:
            raise ValueError("Product term has no 3D vector factor")
        vec_val = _eval_vec3_ast(factors[vec_idx], v1_nm, v2_nm, v1_m, v2_m, env_scalars)
        sc_val = sp.Integer(1)
        for i, fn in enumerate(factors):
            if i != vec_idx:
                sc_val = sc_val * _eval_ast_node(fn, env_scalars, allow_vec=False)
        return sc_val * vec_val
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
        l = _eval_vec3_ast(node.left, v1_nm, v2_nm, v1_m, v2_m, env_scalars)
        r = _eval_ast_node(node.right, env_scalars, allow_vec=False)
        return l / r
    return _eval_ast_node(node, env_scalars, allow_vec=False)


def _vec3_dot_simplify_impl(v1: sp.Symbol, v2: sp.Symbol, rhs_node: ast.AST, env: Dict[str, Any]) -> sp.Expr:
    from sympy.matrices import Matrix, MatrixBase

    x1, y1, z1, x2, y2, z2 = sp.symbols("_vx1 _vy1 _vz1 _vx2 _vy2 _vz2", real=True)
    m1, m2 = Matrix([x1, y1, z1]), Matrix([x2, y2, z2])
    rhs_vec = _eval_vec3_ast(rhs_node, str(v1), str(v2), m1, m2, env)
    if not isinstance(rhs_vec, MatrixBase):
        raise ValueError("rhs must be a 3D vector expression")
    dot_poly = sp.expand(m1.dot(rhs_vec))
    if dot_poly == 0:
        return sp.Integer(0)
    S2, sdotH = sp.symbols("S2 sdotH", real=True)
    c_s2 = sp.simplify(dot_poly.coeff(x1, 2))
    c_sd = sp.simplify(dot_poly.coeff(x1).coeff(x2))
    rem = sp.expand(dot_poly - c_s2 * (x1**2 + y1**2 + z1**2) - c_sd * (x1 * x2 + y1 * y2 + z1 * z2))
    if rem != 0:
        raise ValueError(f"Non-invariant residual in vec3_dot_simplify: {rem}")
    return sp.simplify(c_s2 * S2 + c_sd * sdotH)


_CAS_CACHE: Dict[str, Dict[str, Any]] = {}
_EQUIV_CACHE: Dict[Tuple[str, str], bool] = {}


def _solve_pos_impl(expr: sp.Expr, var: sp.Symbol) -> sp.Expr:
    num, _den = sp.together(expr).as_numer_denom()
    try:
        poly = sp.Poly(sp.expand(num), var)
        if poly.degree() == 2 and poly.nth(1) == 0:
            rad = sp.cancel(-poly.nth(0) / poly.nth(2))
            fvars = list(rad.free_symbols)
            val = complex(rad.subs({fv: 2.0 for fv in fvars}).evalf())
            if abs(val.imag) < 1e-7 and val.real > 0:
                return sp.sqrt(rad)
    except Exception:
        pass
    sols = sp.solve(num, var, simplify=False)
    pos_sols = []
    for s in sols:
        s_simp = sp.cancel(s)
        if not str(s_simp).startswith("-"):
            fvars = list(s_simp.free_symbols)
            try:
                val = complex(s_simp.subs({fv: 2.0 for fv in fvars}).evalf())
                if abs(val.imag) < 1e-7 and val.real > 0:
                    pos_sols.append(s_simp)
            except Exception:
                pass
    if not pos_sols:
        raise ValueError("No positive solution")
    return pos_sols[0]


def _eval_ast_node(node: ast.AST, env: Dict[str, Any], allow_vec: bool = False) -> Any:
    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body, env, allow_vec=allow_vec)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, int):
            return sp.Integer(node.value)
        if isinstance(node.value, float):
            return sp.nsimplify(node.value)
        raise ValueError(f"Unsupported constant: {node.value!r}")
    if isinstance(node, ast.Name):
        nm = node.id
        if nm in env:
            return env[nm]
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", nm):
            raise ValueError(f"Bad identifier: {nm}")
        sym = sp.Symbol(nm, positive=True, real=True)
        env[nm] = sym
        return sym
    if isinstance(node, ast.Tuple):
        return tuple(_eval_ast_node(e, env, allow_vec=allow_vec) for e in node.elts)
    if isinstance(node, ast.UnaryOp):
        v = _eval_ast_node(node.operand, env, allow_vec=allow_vec)
        if isinstance(node.op, ast.UAdd):
            return +v
        if isinstance(node.op, ast.USub):
            return -v
        raise ValueError("Bad unary op")
    if isinstance(node, ast.BinOp):
        l = _eval_ast_node(node.left, env, allow_vec=allow_vec)
        r = _eval_ast_node(node.right, env, allow_vec=allow_vec)
        if isinstance(node.op, ast.Add):
            return l + r
        if isinstance(node.op, ast.Sub):
            return l - r
        if isinstance(node.op, ast.Mult):
            return l * r
        if isinstance(node.op, ast.Div):
            return l / r
        if isinstance(node.op, ast.Pow):
            return l ** r
        raise ValueError("Bad binary op")
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name):
            raise ValueError("Direct calls only")
        fn = node.func.id
        if fn == "vec3_dot_simplify":
            if len(node.args) != 3:
                raise ValueError("vec3_dot_simplify expects 3 args")
            v1 = _eval_ast_node(node.args[0], env)
            v2 = _eval_ast_node(node.args[1], env)
            return _vec3_dot_simplify_impl(v1, v2, node.args[2], env)
        args = [_eval_ast_node(a, env, allow_vec=allow_vec) for a in node.args]
        if fn == "integrate":
            return sp.integrate(*args)
        if fn == "diff":
            return sp.diff(*args)
        if fn == "simplify":
            if len(args) != 1:
                raise ValueError("simplify takes 1 arg")
            return sp.simplify(args[0])
        if fn == "solve_pos":
            if len(args) != 2:
                raise ValueError("solve_pos takes 2 args")
            return _solve_pos_impl(args[0], args[1])
        if fn == "cross" and allow_vec:
            if len(args) != 2:
                raise ValueError("cross takes 2 args")
            return args[0].cross(args[1])
        if fn == "sqrt":
            return sp.sqrt(*args)
        if fn == "Rational":
            return sp.Rational(*args)
        raise ValueError(f"Disallowed call: {fn}")
    raise ValueError(f"Disallowed AST node: {type(node).__name__}")


def execute_sympy_cas_call(call_str: str, timeout_s: float = 1.0) -> Dict[str, Any]:
    code = call_str.strip().replace("^", "**")
    if not code or len(code) > 420:
        return {"ok": False, "result": "ERR_SYNTAX", "error": "empty_or_too_long"}
    cached = _CAS_CACHE.get(code)
    if cached is not None:
        return dict(cached)
    use_alarm = hasattr(signal, "SIGALRM")
    old_h = None
    res_obj: Dict[str, Any]
    try:
        if use_alarm:
            old_h = signal.signal(signal.SIGALRM, _timeout_handler)
            signal.setitimer(signal.ITIMER_REAL, float(timeout_s))
        tree = ast.parse(code, mode="exec")
        if not tree.body or len(tree.body) > 3:
            res_obj = {"ok": False, "result": "ERR_SYNTAX", "error": "statement_count"}
        else:
            env: Dict[str, Any] = {}
            last_val = None
            already_simplified = False
            bad_res: Optional[Dict[str, Any]] = None
            for stmt in tree.body:
                if isinstance(stmt, ast.Assign):
                    if len(stmt.targets) != 1 or not isinstance(stmt.targets[0], ast.Name):
                        bad_res = {"ok": False, "result": "ERR_SYNTAX", "error": "bad_assign"}
                        break
                    env[stmt.targets[0].id] = _eval_ast_node(stmt.value, env)
                elif isinstance(stmt, ast.Expr):
                    last_val = _eval_ast_node(stmt.value, env)
                    already_simplified = (
                        isinstance(stmt.value, ast.Call)
                        and isinstance(stmt.value.func, ast.Name)
                        and stmt.value.func.id in ("simplify", "vec3_dot_simplify")
                    )
                else:
                    bad_res = {"ok": False, "result": "ERR_SYNTAX", "error": "bad_stmt"}
                    break
            if bad_res is not None:
                res_obj = bad_res
            elif last_val is None:
                res_obj = {"ok": False, "result": "ERR_EMPTY", "error": "no_val"}
            else:
                out_expr = last_val if already_simplified else sp.simplify(last_val)
                res_obj = {"ok": True, "result": str(out_expr), "error": ""}
    except _SymPyTimeout:
        return {"ok": False, "result": "ERR_TIMEOUT", "error": "timeout"}
    except Exception as exc:
        res_obj = {"ok": False, "result": "ERR_EXEC", "error": f"{type(exc).__name__}:{str(exc)[:60]}"}
    finally:
        if use_alarm:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
            if old_h is not None:
                signal.signal(signal.SIGALRM, old_h)
    if len(_CAS_CACHE) < 16384:
        _CAS_CACHE[code] = dict(res_obj)
    return dict(res_obj)


def _convert_infix_cross(expr_txt: str) -> str:
    out = expr_txt
    for _ in range(4):
        out_n = re.sub(r"\(([A-Za-z0-9_]+)\s+x\s+([A-Za-z0-9_]+)\)", r"cross(\1, \2)", out)
        out_n = re.sub(r"\(([A-Za-z0-9_]+)\s+x\s+(cross\([^()]+\))\)", r"cross(\1, \2)", out_n)
        if out_n == out:
            break
        out = out_n
    return out


def build_tool_target(row: Dict[str, Any]) -> Dict[str, Any]:
    """Unified 1-step & 2-step target builder returning segments `[(text, sol_mask), ...]`."""
    fam = row["family"]
    p = row["prompt"]
    if row.get("is_2step", False):
        s1 = f"<STEP> {row['step1']} </STEP><CALL_SYMPY> {row['call_1']} </CALL_SYMPY>"
        r1 = f"<RES_SYMPY> {row['res_1']} </RES_SYMPY>"
        s2 = f"<STEP> {row['step2']} </STEP><CALL_SYMPY> {row['call_2']} </CALL_SYMPY>"
        r2 = f"<RES_SYMPY> {row['final_expr']} </RES_SYMPY>"
        fin = f"<FINAL> {row['final_expr']} </FINAL><END>"
        return {
            "is_2step": True,
            "call_1": row["call_1"],
            "res_1": row["res_1"],
            "call_2": row["call_2"],
            "segments": [(p, 0), (s1, 1), (r1, 0), (s2, 1), (r2, 0), (fin, 1)],
            "prefix_solution": s1,
            "res_block": r1,
            "step2_solution": s2,
            "res2_block": r2,
            "suffix_solution": fin,
            "call_str": row["call_1"],
        }

    ans = row["final_expr"]
    if fam == "work_energy":
        m = re.search(r"Given force F\(([^)]+)\)\s*=\s*(.+?),\s*derive the work W done from\s+([A-Za-z0-9_]+)\s*=\s*0\s+to\s+[A-Za-z0-9_]+\s*=\s*([A-Za-z0-9_]+)\.", p)
        assert m, f"Bad work_energy: {p}"
        xv, fx, _, lv = m.group(1).strip(), m.group(2).strip(), m.group(3).strip(), m.group(4).strip()
        call, step = f"integrate({fx}, ({xv}, 0, {lv}))", f"Integrate force F({xv}) from 0 to {lv}"
    elif fam == "euler_lagrange":
        m = re.search(r"Given Lagrangian L\s*=\s*(.+?)\s+with coordinate\s+([A-Za-z0-9_]+),\s*velocity\s+([A-Za-z0-9_]+),\s*and acceleration\s+([A-Za-z0-9_]+),", p)
        assert m, f"Bad euler_lagrange: {p}"
        le, qv, vv, av = m.group(1).strip(), m.group(2).strip(), m.group(3).strip(), m.group(4).strip()
        call, step = f"L = {le}; simplify({av}*diff(L, {vv}, 2) - diff(L, {qv}))", f"Evaluate Euler-Lagrange for {qv}, {vv}, {av}"
    elif fam == "energy_conserv":
        m = re.search(r"From energy conservation\s+(.+?)\s*=\s*(.+?),\s*solve for the positive speed\s+([A-Za-z0-9_]+)\.", p)
        assert m, f"Bad energy_conserv: {p}"
        lhs, rhs, vv = m.group(1).strip(), m.group(2).strip(), m.group(3).strip()
        call, step = f"solve_pos(({lhs}) - ({rhs}), {vv})", f"Solve energy equation for positive {vv}"
    elif fam == "cross_llg":
        m = re.search(r"Given 3D vectors\s+([A-Za-z0-9_]+),\s*([A-Za-z0-9_]+)\s*\(.*?\),\s*compute the dot product\s+[A-Za-z0-9_]+\s*\.\s*\((.+)\)\.\s*</DERIVE>", p)
        assert m, f"Bad cross_llg: {p}"
        v1, v2, rt = m.group(1).strip(), m.group(2).strip(), m.group(3).strip()
        call, step = f"vec3_dot_simplify({v1}, {v2}, {_convert_infix_cross(rt)})", f"Compute 3D dot product {v1} . rhs"
    else:
        raise ValueError(f"Unknown family: {fam}")

    s1 = f"<STEP> {step} </STEP><CALL_SYMPY> {call} </CALL_SYMPY>"
    r1 = f"<RES_SYMPY> {ans} </RES_SYMPY>"
    fin = f"<FINAL> {ans} </FINAL><END>"
    return {
        "is_2step": False,
        "call_str": call,
        "segments": [(p, 0), (s1, 1), (r1, 0), (fin, 1)],
        "prefix_solution": s1,
        "res_block": r1,
        "suffix_solution": fin,
    }


def sympy_equiv(pred_str: str, gt_str: str, symbols: List[str]) -> bool:
    ps = pred_str.strip()
    gs = gt_str.strip()
    if ps == gs and ps != "":
        return True
    key = (ps, gs)
    hit = _EQUIV_CACHE.get(key)
    if hit is not None:
        return hit
    try:
        loc = {s: sp.Symbol(s, positive=True, real=True) for s in set(list(symbols) + ["S2", "sdotH"])}
        loc["sqrt"] = sp.sqrt
        pe = sp.sympify(ps.replace("^", "**"), locals=loc)
        ge = sp.sympify(gs.replace("^", "**"), locals=loc)
        ok = False
        if sp.simplify(sp.expand(pe - ge)) == 0:
            ok = True
        elif pe.has(sp.sqrt) or ge.has(sp.sqrt):
            ok = bool(sp.simplify(sp.expand(pe**2 - ge**2)) == 0)
    except Exception:
        ok = False
    if len(_EQUIV_CACHE) < 32768:
        _EQUIV_CACHE[key] = ok
    return ok


def verify_canonical_sympy_equivariance_precheck(
    ds: Dict[str, List[Dict[str, Any]]],
    raw_tok: Any,
    tok: CleanRoomTokenizerAdapter,
    n_renamings: int = 500,
) -> Dict[str, Any]:
    """Q2 Pre-Check: prove Canonical-`ID_k` `<RES_SYMPY>` streams are 100.0% bit-identical under renamings."""
    rng = np.random.default_rng(37102)
    alt_pool = [
        "al1", "be2", "ga3", "de4", "ep5", "ze6", "et7", "th8", "io9", "ka0",
        "la1", "mu2", "nu3", "xi4", "om5", "pi6", "rh7", "si8", "ta9", "up0",
        "ph1", "ch2", "ps3", "wg4", "q_vec", "m_star", "v_max", "r_orbit", "E_tot", "a_rad",
    ]
    pool = ds["ood_symbols"] + ds["id_val"] + ds["ood_combos"]
    bit_ok = 0
    for i in range(n_renamings):
        r = pool[i % len(pool)]
        tgt = build_tool_target(r)
        syms = [s for s in r["symbols"] if s not in ("S2", "sdotH") and re.search(rf"(?<![A-Za-z0-9_]){re.escape(s)}(?![A-Za-z0-9_])", r["prompt"])]
        pi = dict(zip(syms, [str(z) for z in rng.choice(alt_pool, size=len(syms), replace=False)]))
        pat = re.compile(
            r"(?<![A-Za-z0-9_])(" + "|".join(re.escape(k) for k in sorted(pi.keys(), key=len, reverse=True)) + r")(?![A-Za-z0-9_])"
            r"|(?<=\bdL/d)(" + "|".join(re.escape(k) for k in sorted(pi.keys(), key=len, reverse=True)) + r")(?![A-Za-z0-9_])"
        )
        p_ren = pat.sub(lambda mm: pi[mm.group(1) or mm.group(2)], r["prompt"])
        c_ren = pat.sub(lambda mm: pi[mm.group(1) or mm.group(2)], tgt["call_str"])

        s1, k1 = {}, {}
        pa = encode_alpha_segment(r["prompt"], raw_tok, s1, k1, detect_bound_math_names(r["prompt"]))
        ca = encode_alpha_segment(tgt["call_str"], raw_tok, s1, k1, detect_bound_math_names(r["prompt"]))
        ev_a = execute_sympy_cas_call(decode_alpha_to_canonical_ids(ca, tok), timeout_s=1.0)
        ra_ids = encode_canonical_text_to_alpha_ids(f"<RES_SYMPY> {ev_a['result']} </RES_SYMPY>", raw_tok)

        s2, k2 = {}, {}
        pb = encode_alpha_segment(p_ren, raw_tok, s2, k2, detect_bound_math_names(p_ren))
        cb = encode_alpha_segment(c_ren, raw_tok, s2, k2, detect_bound_math_names(p_ren))
        ev_b = execute_sympy_cas_call(decode_alpha_to_canonical_ids(cb, tok), timeout_s=1.0)
        rb_ids = encode_canonical_text_to_alpha_ids(f"<RES_SYMPY> {ev_b['result']} </RES_SYMPY>", raw_tok)

        if pa == pb and ca == cb and ev_a["ok"] and ev_b["ok"] and ra_ids == rb_ids:
            bit_ok += 1
    assert bit_ok == n_renamings, f"Canonical-ID renaming failed: {bit_ok}/{n_renamings}"
    return {"canonical_res_bit_identical": f"{bit_ok}/{n_renamings}", "pct": 100.0}


# =============================================================================
# 3. `O1FailClosedRoleCenteredAlphaB` (Opus Q1 Fixes: Fail-Closed + 0.3 Drop!)
# =============================================================================

class O1FailClosedRoleCenteredAlphaB(nn.Module):
    """Upgraded `16 KB` (`64 x 64` FP32) Role-Centered `b = 1` Binding Memory:
      1. **Fail-Closed Write:** If `v = B r_c` matches a DIFFERENT identifier `k* != slot_t` with score `> 0.70`,
         erase the collided role (`B <- B - w_t * v r_c^T`) instead of overwriting at `rho > 0.618`!
      2. **Unscaled `0.30` Read-Dropout + Learned Gate** during training so backbone keeps its own copy path alive.
      3. **Prompt-Only Writes** (`allow_write = 1` on prompt tokens, `0` on generated/CAS tokens).
      4. **True Collision Telemetry:** `max_distinct_id_role_cos` (never hidden by centering!).
    """

    def __init__(
        self,
        backbone: nn.Module,
        d_u: int = 64,
        d_r: int = 64,
        fail_closed_thresh: float = 0.70,
        read_dropout: float = 0.30,
        eval_code_seed: int = 15373,
    ):
        super().__init__()
        self.backbone = backbone
        self.vocab_size = backbone.vocab_size
        self.d_model = backbone.d_model
        self.width_mult = backbone.width_mult
        self.d_u = int(d_u)
        self.d_r = int(d_r)
        self.fail_closed_thresh = float(fail_closed_thresh)
        self.read_dropout = float(read_dropout)
        self.state_bytes = int(self.d_u * self.d_r * 4)

        slot_lut = torch.full((self.vocab_size,), -1, dtype=torch.long)
        for k, tid in enumerate(ALPHA_EVENT_TOKEN_IDS):
            slot_lut[tid] = k
        self.register_buffer("slot_lut", slot_lut)
        self.register_buffer("alpha_ids_t", torch.tensor(ALPHA_EVENT_TOKEN_IDS, dtype=torch.long))

        gen = torch.Generator(device="cpu").manual_seed(eval_code_seed)
        U_eval, _ = torch.linalg.qr(torch.randn(self.d_u, N_ALPHA_SLOTS, generator=gen, dtype=torch.float32))
        self.register_buffer("U_eval", F.normalize(U_eval.T.contiguous(), dim=-1))

        self.mid_norm = RMSNorm(self.d_model)
        self.top_norm = RMSNorm(self.d_model)
        self.write_role_proj = nn.Linear(self.d_model, self.d_r, bias=False)
        self.match_inject = nn.Linear(self.d_r, self.d_model, bias=False)
        self.read_role_proj = nn.Linear(self.d_model, self.d_r, bias=False)
        self.copy_gate_proj = nn.Linear(self.d_model, 2, bias=True)
        with torch.no_grad():
            nn.init.normal_(self.write_role_proj.weight, std=0.04)
            nn.init.normal_(self.match_inject.weight, std=0.03)
            nn.init.normal_(self.read_role_proj.weight, std=0.04)
            nn.init.normal_(self.copy_gate_proj.weight, std=0.02)
            self.copy_gate_proj.bias[0].fill_(-1.5)
            self.copy_gate_proj.bias[1].fill_(0.5)

    def _sample_unit_codes(self, B: int, device: torch.device, rand_eval_codes: bool = False) -> torch.Tensor:
        if self.training or rand_eval_codes:
            return F.normalize(torch.randn((B, N_ALPHA_SLOTS, self.d_u), device=device, dtype=torch.float32), dim=-1, eps=1e-6)
        return self.U_eval.unsqueeze(0).expand(B, N_ALPHA_SLOTS, self.d_u)

    def _fail_closed_step_update(
        self,
        B_mat: torch.Tensor,      # [B, d_u, d_r]
        r_sum: torch.Tensor,      # [B, d_r]
        n_wr: torch.Tensor,       # [B, 1]
        r_raw_t: torch.Tensor,    # [B, d_r]
        u_t: torch.Tensor,        # [B, d_u]
        slot_safe_t: torch.Tensor,# [B]
        w_t: torch.Tensor,        # [B, 1] in {0, 1}
        U_seq: torch.Tensor,      # [B, 32, d_u]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        has_prev = (n_wr > 0.5).float()
        r_mean_eff = has_prev * (r_sum / n_wr.clamp_min(1.0))
        r_c = F.normalize(r_raw_t - r_mean_eff, dim=-1, eps=1e-6)
        v_prev = torch.bmm(B_mat, r_c.unsqueeze(-1)).squeeze(-1)  # [B, d_u]
        scores = torch.bmm(U_seq, v_prev.unsqueeze(-1)).squeeze(-1)  # [B, 32]
        max_sc, arg_k = scores.max(dim=-1)  # [B]
        collided = ((max_sc > self.fail_closed_thresh) & (arg_k != slot_safe_t) & (w_t.squeeze(-1) > 0.5))
        delta = torch.where(collided.unsqueeze(-1), -v_prev, u_t - v_prev)
        B_new = B_mat + (w_t * delta).unsqueeze(-1) * r_c.unsqueeze(1)
        r_sum_new = r_sum + w_t * r_raw_t
        n_wr_new = n_wr + w_t
        return B_new, r_sum_new, n_wr_new, r_mean_eff, r_c * w_t, collided.float() * w_t.squeeze(-1), max_sc

    def forward(
        self,
        tokens: torch.Tensor,
        K_top: int = 1,
        allow_write_mask: Optional[torch.Tensor] = None,
        rand_eval_codes: bool = False,
        return_role_stats: bool = False,
        return_energy: bool = False,
    ) -> Dict[str, Any]:
        B, T = tokens.shape
        device = tokens.device
        bb = self.backbone
        mid_idx = max(1, bb.n_layers // 2)

        s0 = _normalize_s2(bb.embed(tokens).reshape(B, T, bb.n_heads, 3))
        s, p, m = s0, torch.ones((B, T, bb.n_heads, 1), device=device, dtype=torch.float32), s0
        for idx in range(mid_idx):
            s, p, m = bb.blocks[idx](s, p, m, (s0 if idx == 0 else s), s0, wy_mode=bb.wy_mode)

        slots = self.slot_lut[tokens]
        is_alpha_b = slots >= 0
        any_alpha = bool(is_alpha_b.any().item())

        max_dist_cos = 0.0
        mean_dist_cos = 0.0
        erase_cnt = 0.0
        role_orth_pen = torch.tensor(0.0, device=device)
        copy_gate_mean = 0.0

        if any_alpha:
            with torch.amp.autocast(device_type=device.type, enabled=False):
                h_mid = self.mid_norm(m.reshape(B, T, self.d_model)).float()
                r_raw = self.write_role_proj(h_mid)
                U_seq = self._sample_unit_codes(B, device, rand_eval_codes=rand_eval_codes)
                slot_safe = slots.clamp_min(0)
                u_seq = torch.gather(U_seq, 1, slot_safe.unsqueeze(-1).expand(B, T, self.d_u)) * is_alpha_b.unsqueeze(-1).float()
                is_alpha_f = is_alpha_b.unsqueeze(-1).float()
                aw_seq = torch.ones((B, T, 1), device=device) if allow_write_mask is None else allow_write_mask.unsqueeze(-1).to(device=device, dtype=torch.float32)
                w_all = is_alpha_f * aw_seq
                wr_any_t = (w_all.squeeze(-1).max(dim=0).values > 0.5).cpu().tolist()
                t_last_wr = -1
                for ti, fl in enumerate(wr_any_t):
                    if fl:
                        t_last_wr = ti
                t_suf = t_last_wr + 1

                B_mat = torch.zeros((B, self.d_u, self.d_r), device=device, dtype=torch.float32)
                r_sum = torch.zeros((B, self.d_r), device=device, dtype=torch.float32)
                n_wr = torch.zeros((B, 1), device=device, dtype=torch.float32)
                erase_acc = torch.tensor(0.0, device=device, dtype=torch.float32)
                B_list, rm_list, g_list, rc_list = [], [], [], []
                for t in range(t_suf):
                    g_t = torch.bmm(B_mat.transpose(1, 2), u_seq[:, t].unsqueeze(-1)).squeeze(-1) * is_alpha_f[:, t]
                    g_list.append(g_t)
                    if not wr_any_t[t]:
                        has_prev = (n_wr > 0.5).float()
                        rm_list.append(has_prev * (r_sum / n_wr.clamp_min(1.0)))
                        B_list.append(B_mat)
                        rc_list.append(torch.zeros((B, self.d_r), device=device, dtype=torch.float32))
                        continue
                    B_mat, r_sum, n_wr, rm_t, rc_t, er_t, _ = self._fail_closed_step_update(
                        B_mat, r_sum, n_wr, r_raw[:, t], u_seq[:, t], slot_safe[:, t], w_all[:, t], U_seq
                    )
                    erase_acc = erase_acc + er_t.sum()
                    rm_list.append(rm_t)
                    B_list.append(B_mat)
                    rc_list.append(rc_t)

                rm_final = (n_wr > 0.5).float() * (r_sum / n_wr.clamp_min(1.0))
                if t_suf == 0:
                    B_pre = None
                    g_seq = torch.zeros((B, T, self.d_r), device=device, dtype=torch.float32)
                    r_mean_seq = torch.zeros((B, T, self.d_r), device=device, dtype=torch.float32)
                    r_cent_pre = None
                else:
                    B_pre = torch.stack(B_list, dim=1)
                    g_pre = torch.stack(g_list, dim=1)
                    rm_pre = torch.stack(rm_list, dim=1)
                    r_cent_pre = torch.stack(rc_list, dim=1)
                    if t_suf < T:
                        g_suf = torch.bmm(u_seq[:, t_suf:], B_mat) * is_alpha_f[:, t_suf:]
                        g_seq = torch.cat([g_pre, g_suf], dim=1)
                        rm_suf = rm_final.unsqueeze(1).expand(B, T - t_suf, self.d_r)
                        r_mean_seq = torch.cat([rm_pre, rm_suf], dim=1)
                    else:
                        g_seq = g_pre
                        r_mean_seq = rm_pre

                if return_role_stats:
                    erase_cnt = float(erase_acc.item())

                if (return_role_stats or self.training) and (r_cent_pre is not None):
                    wm = w_all[:, :t_suf].squeeze(-1)
                    G_r = torch.bmm(r_cent_pre, r_cent_pre.transpose(1, 2))
                    ss_pre = slot_safe[:, :t_suf]
                    dist_id = (ss_pre.unsqueeze(2) != ss_pre.unsqueeze(1)).float()
                    pair_m = (wm.unsqueeze(2) * wm.unsqueeze(1)) * dist_id
                    p_sum = pair_m.sum()
                    denom = p_sum.clamp_min(1.0)
                    if return_role_stats:
                        mean_dist_cos = float((G_r * pair_m).sum().item() / denom.item())
                        if float(p_sum.item()) > 0.0:
                            max_dist_cos = float((G_r * pair_m - 2.0 * (1.0 - pair_m)).amax().item())
                    role_orth_pen = (
                        0.10 * (F.relu(G_r - 0.35).pow(2) * pair_m).sum() / denom
                        + 0.02 * (G_r.pow(2) * pair_m).sum() / denom
                    )

                role_field = self.match_inject(g_seq).reshape(B, T, bb.n_heads, 3)
                s = _normalize_s2(s + 0.5 * torch.tanh(role_field))
                m = p * s

        for idx in range(mid_idx, bb.n_layers - 1):
            s, p, m = bb.blocks[idx](s, p, m, s, s0, wy_mode=bb.wy_mode)
        ha_top = s
        h_ext_last = None
        for _tick in range(max(1, int(K_top))):
            if return_energy:
                s, p, m, h_ext_last = bb.blocks[-1](s, p, m, ha_top, s0, wy_mode=bb.wy_mode, return_hext=True)
            else:
                s, p, m = bb.blocks[-1](s, p, m, ha_top, s0, wy_mode=bb.wy_mode)

        logits = bb._readout_from_m(m).float()
        if any_alpha and (t_suf > 0):
            with torch.amp.autocast(device_type=device.type, enabled=False):
                h_top = self.top_norm(m.reshape(B, T, self.d_model)).float()
                q_c = F.normalize(self.read_role_proj(h_top) - r_mean_seq, dim=-1, eps=1e-6)
                cg = self.copy_gate_proj(h_top)
                copy_w = torch.sigmoid(cg[..., 0:1]) * (F.softplus(cg[..., 1:2]) * 4.0 + 2.0)
                if self.training and self.read_dropout > 0.0:
                    # Unscaled 0/1 dropout so backbone learns full copy backup when B abstains!
                    drop_m = (torch.rand((B, T, 1), device=device) >= self.read_dropout).float()
                    copy_w = copy_w * drop_m
                if return_role_stats:
                    copy_gate_mean = float(copy_w.mean().item())
                v_ret_pre = torch.einsum("btur,btr->btu", B_pre, q_c[:, :t_suf])
                if t_suf < T:
                    v_ret_suf = torch.bmm(q_c[:, t_suf:], B_mat.transpose(1, 2))
                    v_ret = torch.cat([v_ret_pre, v_ret_suf], dim=1)
                else:
                    v_ret = v_ret_pre
                alpha_lg = copy_w * torch.einsum("btu,bku->btk", v_ret, U_seq)
                logits = logits.clone()
                logits.index_add_(2, self.alpha_ids_t, alpha_lg)

        out: Dict[str, Any] = {
            "logits": logits,
            "copy_gate_mean": copy_gate_mean,
            "mean_distinct_role_cos": mean_dist_cos,
            "max_distinct_role_cos": max_dist_cos,
            "erase_count": erase_cnt,
            "role_orth_pen": role_orth_pen,
        }
        if return_energy:
            out["free_energy_block3"] = bb.block3_free_energy(m, h_ext_last)
        return out


# =============================================================================
# 4. Exact `O(1)` Incremental Recurrent + Fail-Closed `B` Decode Cache!
# =============================================================================

def init_o1_cache(
    model: nn.Module,
    batch_size: int,
    device: torch.device,
    rand_eval_codes: bool = False,
) -> Dict[str, Any]:
    is_b = isinstance(model, O1FailClosedRoleCenteredAlphaB)
    bb = model.backbone if is_b else model
    blk_states = []
    for blk in bb.blocks:
        gl = blk.glial
        blk_states.append({
            "short_buf": torch.zeros((batch_size, gl.d_model, 2), device=device, dtype=torch.float32),
            "ew_state": torch.zeros((batch_size, gl.n_ewald, 3), device=device, dtype=torch.float32),
            "qkv_buf": torch.zeros((batch_size, gl.qkv_proj.out_features, 3), device=device, dtype=torch.float32),
            "M_dp2": torch.zeros((batch_size, gl.n_clusters, gl.d_k, gl.d_v), device=device, dtype=torch.float32),
        })
    cache: Dict[str, Any] = {"blocks": blk_states}
    if is_b:
        U_seq = model._sample_unit_codes(batch_size, device, rand_eval_codes=rand_eval_codes).clone()
        cache["role_b"] = {
            "B_mat": torch.zeros((batch_size, model.d_u, model.d_r), device=device, dtype=torch.float32),
            "r_sum": torch.zeros((batch_size, model.d_r), device=device, dtype=torch.float32),
            "n_wr": torch.zeros((batch_size, 1), device=device, dtype=torch.float32),
            "U_seq": U_seq,
            "erase_count": torch.zeros((batch_size,), device=device, dtype=torch.float32),
            "max_dist_cos": torch.zeros((batch_size,), device=device, dtype=torch.float32),
            "hist_rc": [[] for _ in range(batch_size)],
            "hist_slot": [[] for _ in range(batch_size)],
        }
    return cache


def clone_o1_cache(cache: Dict[str, Any]) -> Dict[str, Any]:
    out = {
        "blocks": [
            {k: v.clone() for k, v in st.items()}
            for st in cache["blocks"]
        ]
    }
    if "role_b" in cache:
        rb = cache["role_b"]
        out["role_b"] = {
            "B_mat": rb["B_mat"].clone(),
            "r_sum": rb["r_sum"].clone(),
            "n_wr": rb["n_wr"].clone(),
            "U_seq": rb["U_seq"].clone(),
            "erase_count": rb["erase_count"].clone(),
            "max_dist_cos": rb["max_dist_cos"].clone(),
            "hist_rc": [list(h) for h in rb["hist_rc"]],
            "hist_slot": [list(h) for h in rb["hist_slot"]],
        }
    return out


def repeat_single_o1_cache(cache: Dict[str, Any], idx: int, reps: int) -> Dict[str, Any]:
    """Branch `reps` copies of sequence `idx` from an `O(1)` cache for Step-Level `repair`!"""
    out = {
        "blocks": [
            {k: v[idx : idx + 1].repeat(reps, *([1] * (v.ndim - 1))).contiguous() for k, v in st.items()}
            for st in cache["blocks"]
        ]
    }
    if "role_b" in cache:
        rb = cache["role_b"]
        out["role_b"] = {
            "B_mat": rb["B_mat"][idx : idx + 1].repeat(reps, 1, 1).contiguous(),
            "r_sum": rb["r_sum"][idx : idx + 1].repeat(reps, 1).contiguous(),
            "n_wr": rb["n_wr"][idx : idx + 1].repeat(reps, 1).contiguous(),
            "U_seq": rb["U_seq"][idx : idx + 1].repeat(reps, 1, 1).contiguous(),
            "erase_count": rb["erase_count"][idx : idx + 1].repeat(reps).contiguous(),
            "max_dist_cos": rb["max_dist_cos"][idx : idx + 1].repeat(reps).contiguous(),
            "hist_rc": [list(rb["hist_rc"][idx]) for _ in range(reps)],
            "hist_slot": [list(rb["hist_slot"][idx]) for _ in range(reps)],
        }
    return out


def subset_o1_cache(cache: Dict[str, Any], indices: List[int]) -> Dict[str, Any]:
    """Gather a contiguous batch subset of sequences from an `O(1)` cache."""
    dev = cache["blocks"][0]["short_buf"].device
    idx_t = torch.tensor(indices, device=dev, dtype=torch.long)
    out = {
        "blocks": [
            {k: v.index_select(0, idx_t).contiguous() for k, v in st.items()}
            for st in cache["blocks"]
        ]
    }
    if "role_b" in cache:
        rb = cache["role_b"]
        out["role_b"] = {
            "B_mat": rb["B_mat"].index_select(0, idx_t).contiguous(),
            "r_sum": rb["r_sum"].index_select(0, idx_t).contiguous(),
            "n_wr": rb["n_wr"].index_select(0, idx_t).contiguous(),
            "U_seq": rb["U_seq"].index_select(0, idx_t).contiguous(),
            "erase_count": rb["erase_count"].index_select(0, idx_t).contiguous(),
            "max_dist_cos": rb["max_dist_cos"].index_select(0, idx_t).contiguous(),
            "hist_rc": [list(rb["hist_rc"][i]) for i in indices],
            "hist_slot": [list(rb["hist_slot"][i]) for i in indices],
        }
    return out


def repeat_batch_o1_cache(cache: Dict[str, Any], reps: int) -> Dict[str, Any]:
    """Expand `P` prefilled sequences into `P * reps` interleaved parallel rollouts in 1 GPU op."""
    out = {
        "blocks": [
            {k: torch.repeat_interleave(v, repeats=reps, dim=0).contiguous() for k, v in st.items()}
            for st in cache["blocks"]
        ]
    }
    if "role_b" in cache:
        rb = cache["role_b"]
        out["role_b"] = {
            "B_mat": torch.repeat_interleave(rb["B_mat"], repeats=reps, dim=0).contiguous(),
            "r_sum": torch.repeat_interleave(rb["r_sum"], repeats=reps, dim=0).contiguous(),
            "n_wr": torch.repeat_interleave(rb["n_wr"], repeats=reps, dim=0).contiguous(),
            "U_seq": torch.repeat_interleave(rb["U_seq"], repeats=reps, dim=0).contiguous(),
            "erase_count": torch.repeat_interleave(rb["erase_count"], repeats=reps, dim=0).contiguous(),
            "max_dist_cos": torch.repeat_interleave(rb["max_dist_cos"], repeats=reps, dim=0).contiguous(),
            "hist_rc": [list(h) for h in rb["hist_rc"] for _ in range(reps)],
            "hist_slot": [list(h) for h in rb["hist_slot"] for _ in range(reps)],
        }
    return out


@torch.no_grad()
def step_o1_token(
    model: nn.Module,
    tok_t: torch.Tensor,                      # [B]
    cache: Dict[str, Any],
    active_mask: Optional[torch.Tensor] = None,  # [B] bool (False = left-pad, freeze all states!)
    allow_write_t: Optional[torch.Tensor] = None,# [B] float {0, 1}
    allow_write_any: bool = True,
    K_top: int = 1,
    return_energy: bool = False,
) -> Dict[str, Any]:
    """Exact single-token `O(1)` step in FP32 matching full unpadded forward `< 1e-4`."""
    is_b = isinstance(model, O1FailClosedRoleCenteredAlphaB)
    bb = model.backbone if is_b else model
    B = tok_t.shape[0]
    device = tok_t.device
    mid_idx = max(1, bb.n_layers // 2)
    act_f = torch.ones((B,), device=device, dtype=torch.bool) if active_mask is None else active_mask.bool()
    use_triton_tick = (device.type == "cuda" and _gpu_triton_sl2c_gibbs_tick is not None)

    s0 = _normalize_s2(bb.embed(tok_t).reshape(B, 1, bb.n_heads, 3).float())
    s = s0
    p = torch.ones((B, 1, bb.n_heads, 1), device=device, dtype=torch.float32)
    m = s0

    def _step_block(idx: int, s_in, p_in, m_in, h_anc, return_hext: bool = False):
        blk = bb.blocks[idx]
        gl = blk.glial
        st = cache["blocks"][idx]
        m_flat = m_in.reshape(B, gl.d_model).float()

        # 1. short_conv [D, 1, 3]
        win_s = torch.cat([st["short_buf"], m_flat.unsqueeze(-1)], dim=-1)  # [B, D, 3]
        short = (win_s * gl.short_conv.weight.float().squeeze(1).unsqueeze(0)).sum(dim=-1).reshape(B, 1, gl.n_heads, 3)
        st["short_buf"] = torch.where(act_f[:, None, None], win_s[:, :, 1:], st["short_buf"])

        # 2. Ewald
        gate = torch.sigmoid(F.linear(m_flat, gl.ewald_emit_gate.weight.float(), gl.ewald_emit_gate.bias.float())).unsqueeze(-1)
        j_e = F.linear(m_flat, gl.ewald_j_proj.weight.float()).reshape(B, gl.n_ewald, 3) * gate
        lam = F.softplus(gl.raw_lambda_fwd.float()).clamp(gl.lam_min, 5.0)
        ea = torch.exp(-lam).view(1, gl.n_ewald, 1)
        en = (1.0 - torch.exp(-lam)).clamp_min(0.05).view(1, gl.n_ewald, 1)
        ew_new = ea * st["ew_state"] + en * j_e
        st["ew_state"] = torch.where(act_f[:, None, None], ew_new, st["ew_state"])
        ew = (gl.alpha_ewald.float() * ew_new).unsqueeze(1)

        # 3. DeltaProduct-2 (batched bmm, zero einsum parsing)
        Nc, dk, dv = gl.n_clusters, gl.d_k, gl.d_v
        qkv_p = F.linear(m_flat, gl.qkv_proj.weight.float())
        win_q = torch.cat([st["qkv_buf"], qkv_p.unsqueeze(-1)], dim=-1)  # [B, qkv_dim, 4]
        qkv_c = (win_q * gl.qkv_conv.weight.float().squeeze(1).unsqueeze(0)).sum(dim=-1)
        st["qkv_buf"] = torch.where(act_f[:, None, None], win_q[:, :, 1:], st["qkv_buf"])

        og = torch.sigmoid(F.linear(m_flat, gl.o_gate.weight.float(), gl.o_gate.bias.float()))
        gates = F.linear(m_flat, gl.gate_proj.weight.float(), gl.gate_proj.bias.float())
        s_delta = _normalize_s2(s_in[:, 0, gl.n_ewald :, :])

        q_r, k1_r, k2_r, v1_r, v2_r = torch.split(qkv_c, [Nc * dk, Nc * dk, Nc * dk, Nc * dv, Nc * dv], dim=-1)
        q = F.normalize(F.silu(q_r).reshape(B, Nc, dk), dim=-1, eps=1e-6)
        k1 = F.normalize(F.silu(k1_r).reshape(B, Nc, dk), dim=-1, eps=1e-6)
        k2 = F.normalize(F.silu(k2_r).reshape(B, Nc, dk), dim=-1, eps=1e-6)
        v1 = _normalize_s2(v1_r.reshape(B, gl.n_delta_spinors, 3) + gl.v_id_skip.float() * s_delta).reshape(B, Nc, dv)
        v2 = _normalize_s2(v2_r.reshape(B, gl.n_delta_spinors, 3) + gl.v_id_skip.float() * s_delta).reshape(B, Nc, dv)
        b1 = 2.0 * torch.sigmoid(gates[:, :Nc])
        b2 = 2.0 * torch.sigmoid(gates[:, Nc : 2 * Nc])
        gam = torch.sigmoid(gates[:, 2 * Nc :])

        BNc = B * Nc
        M = st["M_dp2"]
        M_f = M.reshape(BNc, dk, dv)
        k1_f = k1.reshape(BNc, 1, dk)
        k2_f = k2.reshape(BNc, 1, dk)
        u1_f = b1.reshape(BNc, 1, 1) * (v1.reshape(BNc, 1, dv) - torch.bmm(k1_f, M_f))
        M1_f = gam.reshape(BNc, 1, 1) * M_f + torch.bmm(k1_f.transpose(1, 2), u1_f)
        u2_f = b2.reshape(BNc, 1, 1) * (v2.reshape(BNc, 1, dv) - torch.bmm(k2_f, M1_f))
        M2_f = M1_f + torch.bmm(k2_f.transpose(1, 2), u2_f)
        st["M_dp2"] = torch.where(act_f[:, None, None, None], M2_f.reshape(B, Nc, dk, dv), M)
        mem = torch.bmm(q.reshape(BNc, 1, dk), M2_f).reshape(B, gl.n_delta_spinors * 3) * og
        d_part = (gl.alpha_delta.float() * mem).reshape(B, 1, gl.n_delta_spinors, 3)

        a_h3 = _bound_field_so3(gl.alpha_short.float() * short + torch.cat([ew, d_part], dim=2), gl.spatial_bound)
        a_flat = a_h3.reshape(B, 1, gl.d_model)
        a_sp = (F.linear(a_flat, gl.spatial_out.weight.float()) + gl.alpha_sp_res.float() * a_flat).reshape(B, 1, gl.n_heads, 3)

        if use_triton_tick:
            s_h, p_h, m_h = _gpu_triton_sl2c_gibbs_tick(s_in, p_in, a_sp, h_anc, s0, blk.ext_sp.float(), blk.raw_a_sp, blk.raw_b_sp, blk.raw_zeta_sp, blk.raw_lam_sp, h_max=blk.h_max, a_max=blk.a_max)
        else:
            s_h, p_h, m_h = _sl2c_gibbs_tick_eager(s_in, p_in, a_sp, h_anc, s0, blk.ext_sp, blk.raw_a_sp, blk.raw_b_sp, blk.raw_zeta_sp, blk.raw_lam_sp, h_max=blk.h_max, a_max=blk.a_max)
        xh = m_h.reshape(B, 1, gl.d_model)
        if blk.ffn_type == "tied_hopfield":
            hh = torch.tanh(F.linear(xh, blk.hopfield.w_hop.weight.float(), blk.hopfield.w_hop.bias.float()))
            h_nl = (F.linear(hh, blk.hopfield.w_hop.weight.float().t()) * float(blk.hopfield.scale)).reshape(B, 1, gl.n_heads, 3)
        else:
            ug = F.linear(xh, blk.in_fuse.weight.float())
            half = ug.shape[-1] // 2
            nl = torch.tanh(ug[..., half:]) * torch.tanh(ug[..., :half])
            h_nl = F.linear(nl, blk.out_field.weight.float()).reshape(B, 1, gl.n_heads, 3)
        if use_triton_tick:
            s_o, p_o, m_o = _gpu_triton_sl2c_gibbs_tick(s_h, p_h, h_nl, s_h, s0, blk.ext_loc.float(), blk.raw_a_loc, blk.raw_b_loc, blk.raw_zeta_loc, blk.raw_lam_loc, h_max=blk.h_max, a_max=blk.a_max)
        else:
            s_o, p_o, m_o = _sl2c_gibbs_tick_eager(s_h, p_h, h_nl, s_h, s0, blk.ext_loc, blk.raw_a_loc, blk.raw_b_loc, blk.raw_zeta_loc, blk.raw_lam_loc, h_max=blk.h_max, a_max=blk.a_max)
        if return_hext:
            z_loc = F.softplus(blk.raw_zeta_loc.float()).clamp(0.0, 1.50).view(1, 1, gl.n_heads, 1)
            h_ext = blk.ext_loc.float() * s_h.float() + z_loc * s0.float()
            return s_o, p_o, m_o, h_ext
        return s_o, p_o, m_o

    for idx in range(mid_idx):
        s, p, m = _step_block(idx, s, p, m, (s0 if idx == 0 else s))

    if is_b:
        rb = cache["role_b"]
        slots = model.slot_lut[tok_t]
        is_alpha = (slots >= 0) & act_f
        slot_safe = slots.clamp_min(0)
        U_seq = rb["U_seq"]
        u_t = torch.gather(U_seq, 1, slot_safe.view(B, 1, 1).expand(B, 1, model.d_u)).squeeze(1) * is_alpha.unsqueeze(-1).float()
        g_t = torch.bmm(rb["B_mat"].transpose(1, 2), u_t.unsqueeze(-1)).squeeze(-1) * is_alpha.unsqueeze(-1).float()
        if allow_write_any:
            aw_t = torch.ones((B,), device=device, dtype=torch.float32) if allow_write_t is None else allow_write_t.to(device=device, dtype=torch.float32)
            w_t = (is_alpha.float() * aw_t).unsqueeze(-1)
            if bool((w_t > 0.5).any().item()):
                h_mid = model.mid_norm(m.reshape(B, model.d_model)).float()
                r_raw = F.linear(h_mid, model.write_role_proj.weight.float())
                Bn, rsn, nwn, _rm, rct, ert, _ = model._fail_closed_step_update(
                    rb["B_mat"], rb["r_sum"], rb["n_wr"], r_raw, u_t, slot_safe, w_t, U_seq
                )
                rb["B_mat"] = Bn
                rb["r_sum"] = rsn
                rb["n_wr"] = nwn
                rb["erase_count"] = rb["erase_count"] + ert
                # Track true per-sequence max distinct-ID cosine on written prompt roles
                for bi in torch.nonzero(w_t.squeeze(-1) > 0.5, as_tuple=False).view(-1).tolist():
                    sl_i = int(slot_safe[bi].item())
                    rc_i = rct[bi].detach()
                    for prev_rc, prev_sl in zip(rb["hist_rc"][bi], rb["hist_slot"][bi]):
                        if prev_sl != sl_i:
                            c_val = float(torch.dot(rc_i, prev_rc).item())
                            if c_val > float(rb["max_dist_cos"][bi].item()):
                                rb["max_dist_cos"][bi] = c_val
                    rb["hist_rc"][bi].append(rc_i)
                    rb["hist_slot"][bi].append(sl_i)
        role_field = F.linear(g_t, model.match_inject.weight.float()).reshape(B, 1, bb.n_heads, 3)
        s = _normalize_s2(s + 0.5 * torch.tanh(role_field))
        m = p * s

    for idx in range(mid_idx, bb.n_layers - 1):
        s, p, m = _step_block(idx, s, p, m, s)
    ha_top = s
    h_ext_last = None
    for _tick in range(max(1, int(K_top))):
        if return_energy:
            s, p, m, h_ext_last = _step_block(bb.n_layers - 1, s, p, m, ha_top, return_hext=True)
        else:
            s, p, m = _step_block(bb.n_layers - 1, s, p, m, ha_top, return_hext=False)

    scale_ro = bb.tau_out.float().clamp_min(0.25) / float(bb.width_mult)
    logits = F.linear(scale_ro * m.reshape(B, bb.d_model), bb.embed.weight.float())
    if is_b:
        rb = cache["role_b"]
        r_mean_eff = (rb["n_wr"] > 0.5).float() * (rb["r_sum"] / rb["n_wr"].clamp_min(1.0))
        h_top = model.top_norm(m.reshape(B, model.d_model)).float()
        q_c = F.normalize(F.linear(h_top, model.read_role_proj.weight.float()) - r_mean_eff, dim=-1, eps=1e-6)
        cg = F.linear(h_top, model.copy_gate_proj.weight.float(), model.copy_gate_proj.bias.float())
        copy_w = torch.sigmoid(cg[:, 0:1]) * (F.softplus(cg[:, 1:2]) * 4.0 + 2.0)
        v_ret = torch.bmm(rb["B_mat"], q_c.unsqueeze(-1)).squeeze(-1)
        alpha_lg = copy_w * torch.bmm(rb["U_seq"], v_ret.unsqueeze(-1)).squeeze(-1)
        logits.index_add_(1, model.alpha_ids_t, alpha_lg)

    out: Dict[str, Any] = {"logits": logits}
    if return_energy:
        out["free_energy_block3"] = bb.block3_free_energy(m, h_ext_last)[:, 0]
    return out


@torch.no_grad()
def verify_o1_cache_parity(bb: nn.Module, device: torch.device, id_pad: int = 0) -> Dict[str, float]:
    """Mandatory parity assertion: variable-length left-padded `O(1)` cache vs unpadded full forward `< 1e-4`."""
    bb.eval()
    old_wy = bb.wy_mode
    bb.wy_mode = "seq"
    lens = [7, 11, 15]
    maxL = max(lens)
    raw_seqs = [
        [10, ALPHA_EVENT_TOKEN_IDS[0], 25, ALPHA_EVENT_TOKEN_IDS[1], 30, ALPHA_EVENT_TOKEN_IDS[2], 42],
        [12, 19, ALPHA_EVENT_TOKEN_IDS[3], 40, ALPHA_EVENT_TOKEN_IDS[0], 55, 61, ALPHA_EVENT_TOKEN_IDS[4], 77, 81, 90],
        [14, ALPHA_EVENT_TOKEN_IDS[1], 21, 33, ALPHA_EVENT_TOKEN_IDS[5], 44, 52, ALPHA_EVENT_TOKEN_IDS[2], 66, 70, 88, 99, 101, 110, 120],
    ]
    errs = {}
    for label, mdl in (("backbone", bb), ("fail_closed_role_b", O1FailClosedRoleCenteredAlphaB(bb).to(device).eval())):
        full_last = []
        for s in raw_seqs:
            xt = torch.tensor([s], device=device, dtype=torch.long)
            aw = torch.zeros((1, len(s)), device=device, dtype=torch.float32)
            aw[:, : min(6, len(s))] = 1.0
            if isinstance(mdl, O1FailClosedRoleCenteredAlphaB):
                full_last.append(mdl(xt, allow_write_mask=aw)["logits"][0, -1].float())
            else:
                full_last.append(mdl(xt)["logits"][0, -1].float())
        ref = torch.stack(full_last, dim=0)

        # Variable-length left-padded O(1) prefill
        cache = init_o1_cache(mdl, len(raw_seqs), device)
        last_lg = None
        for t in range(maxL):
            tok_col = torch.full((len(raw_seqs),), id_pad, device=device, dtype=torch.long)
            act_col = torch.zeros((len(raw_seqs),), device=device, dtype=torch.bool)
            aw_col = torch.zeros((len(raw_seqs),), device=device, dtype=torch.float32)
            for bi, s in enumerate(raw_seqs):
                pad_l = maxL - len(s)
                if t >= pad_l:
                    pos = t - pad_l
                    tok_col[bi] = s[pos]
                    act_col[bi] = True
                    aw_col[bi] = 1.0 if pos < min(6, len(s)) else 0.0
            last_lg = step_o1_token(mdl, tok_col, cache, active_mask=act_col, allow_write_t=aw_col)["logits"]
        diff = float((ref - last_lg).abs().max().item())
        errs[f"o1_parity_{label}_max_err"] = float(f"{diff:.2e}")
        assert diff < 1e-4, f"O(1) cache parity failed for {label}: {diff}"

        # Multi-segment continuation & branch check: prefill s[:5] (aw=1), step s[5:9] (aw=0), branch x2, step s[9:] (aw=0)
        s_ms = raw_seqs[2]
        xt_ms = torch.tensor([s_ms], device=device, dtype=torch.long)
        aw_ms = torch.zeros((1, len(s_ms)), device=device, dtype=torch.float32)
        aw_ms[:, :5] = 1.0
        ref_ms = (
            mdl(xt_ms, allow_write_mask=aw_ms)["logits"][0, -1].float()
            if isinstance(mdl, O1FailClosedRoleCenteredAlphaB)
            else mdl(xt_ms)["logits"][0, -1].float()
        )
        c_ms = init_o1_cache(mdl, 1, device)
        if isinstance(mdl, O1FailClosedRoleCenteredAlphaB):
            c_ms["role_b"]["U_seq"].copy_(mdl.U_eval.unsqueeze(0))
        for t in range(5):
            step_o1_token(mdl, torch.tensor([s_ms[t]], device=device, dtype=torch.long), c_ms, allow_write_t=torch.ones((1,), device=device))
        for t in range(5, 9):
            step_o1_token(mdl, torch.tensor([s_ms[t]], device=device, dtype=torch.long), c_ms, allow_write_t=torch.zeros((1,), device=device))
        c_br = repeat_single_o1_cache(c_ms, 0, 2)
        lg_br = None
        for t in range(9, len(s_ms)):
            tok_2 = torch.tensor([s_ms[t], s_ms[t]], device=device, dtype=torch.long)
            lg_br = step_o1_token(mdl, tok_2, c_br, allow_write_t=torch.zeros((2,), device=device))["logits"]
        diff_ms = float((ref_ms.unsqueeze(0).expand(2, -1) - lg_br).abs().max().item())
        errs[f"o1_parity_{label}_multiseg_branch_max_err"] = float(f"{diff_ms:.2e}")
        assert diff_ms < 1e-4, f"O(1) multi-segment branch parity failed for {label}: {diff_ms}"

        # Batched subset + left-padded multi-segment continuation parity check
        c_sub = init_o1_cache(mdl, len(raw_seqs), device)
        if isinstance(mdl, O1FailClosedRoleCenteredAlphaB):
            c_sub["role_b"]["U_seq"].copy_(mdl.U_eval.unsqueeze(0).expand(len(raw_seqs), -1, -1))
        for t in range(5):
            tok_c = torch.tensor([s[t] for s in raw_seqs], device=device, dtype=torch.long)
            step_o1_token(mdl, tok_c, c_sub, allow_write_t=torch.ones((len(raw_seqs),), device=device))
        c_sub2 = subset_o1_cache(c_sub, [2, 0])
        tail_seqs = [raw_seqs[2][5:], raw_seqs[0][5:]]
        lg_sub2 = _step_left_padded_into_cache(mdl, c_sub2, tail_seqs, id_pad, device)
        ref_sub2 = []
        for s_item in (raw_seqs[2], raw_seqs[0]):
            xt_i = torch.tensor([s_item], device=device, dtype=torch.long)
            aw_i = torch.zeros((1, len(s_item)), device=device, dtype=torch.float32)
            aw_i[:, :5] = 1.0
            ref_sub2.append(
                mdl(xt_i, allow_write_mask=aw_i)["logits"][0, -1].float()
                if isinstance(mdl, O1FailClosedRoleCenteredAlphaB)
                else mdl(xt_i)["logits"][0, -1].float()
            )
        diff_sub = float((torch.stack(ref_sub2, dim=0) - lg_sub2).abs().max().item())
        errs[f"o1_parity_{label}_subset_step_max_err"] = float(f"{diff_sub:.2e}")
        assert diff_sub < 1e-4, f"O(1) subset_o1_cache + left-padded continuation parity failed for {label}: {diff_sub}"
    bb.wy_mode = old_wy
    return errs


# =============================================================================
# 5. Self-Contained Colab 3-Domain Corpus + 2-Step Composite Derivation Suite
# =============================================================================

def _gen_sympy_math_docs(rng: random.Random, target_bytes: int, var_names: Tuple[str, ...], val_mode: bool = False) -> Tuple[List[str], int]:
    syms = [sp.Symbol(v) for v in var_names]
    docs: List[str] = []
    tot_b = 0
    primes = [17, 19, 23, 29, 31, 37] if not val_mode else [53, 59, 61, 67, 71]
    idx = 0
    while tot_b < target_bytes:
        fam = idx % 3
        idx += 1
        x, y = syms[idx % len(syms)], syms[(idx + 1) % len(syms)]
        if fam == 0:
            a, b, c = rng.randint(1, 7), rng.randint(-7, 7), rng.randint(-7, 7)
            expr = a * x**3 + b * x**2 + c * x
            txt = f"Problem: Differentiate and integrate f({x}) = {expr}.\nStep 1: f'({x}) = {sp.diff(expr, x)}.\nStep 2: F({x}) = {sp.integrate(expr, x)} + C.\nFinal: {sp.diff(expr, x)}."
        elif fam == 1:
            p = rng.choice(primes)
            a = rng.randint(2, p - 1)
            e = rng.randint(3, 12)
            txt = f"Problem: Compute {a}^{e} mod {p} and inverse.\nStep 1: {pow(a, e, p)}.\nStep 2: {pow(a, -1, p)}.\nFinal: {pow(a, e, p)}."
        else:
            sx, sy = rng.randint(-9, 9), rng.randint(-9, 9)
            a, b, c, d = 2, 1, 1, 3
            txt = f"Problem: Solve 2*{x} + {y} = {a*sx+b*sy}, {x} + 3*{y} = {c*sx+d*sy}.\nFinal: {x} = {sx}, {y} = {sy}."
        docs.append(txt)
        tot_b += len(txt.encode("utf-8"))
    return docs, tot_b


class _EncOut:
    def __init__(self, ids: List[int]):
        self.ids = ids


class _RawTokCompat:
    def __init__(self, adapter: CleanRoomTokenizerAdapter):
        self._a = adapter

    def encode(self, txt: str) -> _EncOut:
        return _EncOut(self._a.encode_ids(txt))

    def encode_batch(self, txts: List[str]) -> List[_EncOut]:
        return [_EncOut(self._a.encode_ids(t)) for t in txts]

    def token_to_id(self, tok_str: str) -> int:
        return self._a.token_to_id(tok_str)


def _load_raw_tok_safe(tok_path: str) -> Any:
    try:
        from tokenizers import Tokenizer
        t = Tokenizer.from_file(tok_path)
        if hasattr(t, "token_to_id") and hasattr(t, "encode"):
            return t
    except Exception:
        pass
    return _RawTokCompat(CleanRoomTokenizerAdapter(tok_path))


def build_or_load_colab_3domain_corpus(data_dir: str, tok_path: str, smoke_test: bool = False, seed: int = 14599) -> Dict[str, Any]:
    os.makedirs(data_dir, exist_ok=True)
    meta_p = os.path.join(data_dir, "meta.json")
    if os.path.exists(meta_p) and os.path.exists(os.path.join(data_dir, "train_mixed_ids.bin")):
        with open(meta_p, "r", encoding="utf-8") as f:
            return json.load(f)

    tok_raw = _load_raw_tok_safe(tok_path)
    eos_id = tok_raw.token_to_id("<END>") or 12

    if smoke_test:
        # Fast offline corpus for CPU smoke test (< 1s)
        wiki_txt = "\n\n".join(list(WIKI_BLOCKS_R6) + list(ENGLISH_STEM_BLOCKS))
        wiki_tr = np.array((tok_raw.encode(wiki_txt).ids + [eos_id]) * 10, dtype=np.uint16)
        wiki_va = np.array((tok_raw.encode(wiki_txt).ids + [eos_id]) * 4, dtype=np.uint16)
        code_tr, code_va = wiki_tr[:16000].copy(), wiki_va[:4000].copy()
        math_docs, _ = _gen_sympy_math_docs(random.Random(seed), 12000, ("x", "y", "z"), val_mode=False)
        m_ids = []
        for d in math_docs:
            m_ids.extend(tok_raw.encode(d).ids + [eos_id])
        math_tr = np.array(m_ids * 4, dtype=np.uint16)
        math_va = np.array(m_ids[:4000] * 2, dtype=np.uint16)
        wiki_bpt = code_bpt = math_bpt = 4.0
    else:
        # 1. WikiText-103 via HuggingFace streaming (clean offline fallback if unavailable)
        wiki_tr_ids: List[int] = []
        wiki_va_ids: List[int] = []
        wiki_tr_b = wiki_va_b = 0
        try:
            from datasets import load_dataset
            ds_tr = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train", streaming=True)
            batch = []
            for row in ds_tr:
                t = str(row.get("text", "")).strip()
                if len(t) < 60:
                    continue
                ok, _ = filter_track8c_doc(t)
                if not ok:
                    continue
                batch.append(t)
                if len(batch) >= 256:
                    for tx, enc in zip(batch, tok_raw.encode_batch(batch)):
                        wiki_tr_ids.extend([tid for tid in enc.ids if tid not in ALPHA_ID_TO_SLOT] + [eos_id])
                        wiki_tr_b += len(tx.encode("utf-8"))
                    batch.clear()
                if wiki_tr_b >= 24_000_000:
                    break
            ds_va = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="validation", streaming=True)
            for row in ds_va:
                t = str(row.get("text", "")).strip()
                if len(t) < 60:
                    continue
                wiki_va_ids.extend([tid for tid in tok_raw.encode(t).ids if tid not in ALPHA_ID_TO_SLOT] + [eos_id])
                wiki_va_b += len(t.encode("utf-8"))
                if wiki_va_b >= 500_000:
                    break
        except Exception as exc:
            print(f"[Corpus] HF WikiText streaming unavailable ({exc}); using curated offline blocks.", flush=True)
            base_w = "\n\n".join(list(WIKI_BLOCKS_R6) + list(ENGLISH_STEM_BLOCKS))
            wiki_tr_ids = (tok_raw.encode(base_w).ids + [eos_id]) * 400
            wiki_va_ids = (tok_raw.encode(base_w).ids + [eos_id]) * 25
            wiki_tr_b = len(base_w.encode("utf-8")) * 400
            wiki_va_b = len(base_w.encode("utf-8")) * 25
        wiki_bpt = round(wiki_va_b / max(1, len(wiki_va_ids)), 6)
        wiki_tr = np.array(wiki_tr_ids, dtype=np.uint16)
        wiki_va = np.array(wiki_va_ids, dtype=np.uint16)

        # 2. Real Python stdlib + purelib `.py` files (portable across Colab / Linux!)
        paths = sysconfig.get_paths()
        py_roots = [paths.get("stdlib", ""), os.path.join(paths.get("purelib", ""), "torch"),
                    os.path.join(paths.get("purelib", ""), "numpy"), os.path.join(paths.get("purelib", ""), "sympy")]
        py_files: List[str] = []
        for rt in py_roots:
            if rt and os.path.isdir(rt):
                py_files.extend(sorted(glob.glob(os.path.join(rt, "**", "*.py"), recursive=True)))
        rng_py = random.Random(seed)
        rng_py.shuffle(py_files)
        code_tr_ids, code_va_ids = [], []
        code_tr_b = code_va_b = 0
        for fp in py_files:
            if code_tr_b >= 12_000_000 and code_va_b >= 500_000:
                break
            try:
                txt = open(fp, "r", encoding="utf-8", errors="ignore").read()
            except OSError:
                continue
            if not (200 <= len(txt) <= 120_000):
                continue
            ok, _ = filter_track8c_doc(txt[:8000])
            if not ok:
                continue
            is_va = (int(hashlib.sha256(fp.encode()).hexdigest()[:8], 16) % 12 == 0)
            enc = [tid for tid in tok_raw.encode(txt).ids if tid not in ALPHA_ID_TO_SLOT] + [eos_id]
            bl = len(txt.encode("utf-8"))
            if is_va and code_va_b < 500_000:
                code_va_ids.extend(enc); code_va_b += bl
            elif (not is_va) and code_tr_b < 12_000_000:
                code_tr_ids.extend(enc); code_tr_b += bl
        if len(code_va_ids) < 4096:
            code_va_ids = list(code_tr_ids[:8192])
            code_va_b = int(round(code_tr_b * (len(code_va_ids) / max(1, len(code_tr_ids)))))
        code_bpt = round(code_va_b / max(1, len(code_va_ids)), 6)
        code_tr = np.array(code_tr_ids, dtype=np.uint16)
        code_va = np.array(code_va_ids, dtype=np.uint16)

        # 3. Disjoint SymPy Math derivations
        mtr_d, _ = _gen_sympy_math_docs(random.Random(seed + 1), 10_000_000, ("x", "y", "z", "a", "b", "c"), False)
        mva_d, mva_b = _gen_sympy_math_docs(random.Random(seed + 999), 480_000, ("p", "q", "r", "u", "v", "w"), True)
        math_tr_ids, math_va_ids = [], []
        for i in range(0, len(mtr_d), 256):
            for e in tok_raw.encode_batch(mtr_d[i : i + 256]):
                math_tr_ids.extend(e.ids + [eos_id])
        for d in mva_d:
            math_va_ids.extend(tok_raw.encode(d).ids + [eos_id])
        math_bpt = round(mva_b / max(1, len(math_va_ids)), 6)
        math_tr = np.array(math_tr_ids, dtype=np.uint16)
        math_va = np.array(math_va_ids, dtype=np.uint16)

    # Interleave 50/25/25 chunks of 2,048 tokens
    rng_m = np.random.default_rng(seed + 7)
    chunks = []
    for arr, wt in ((wiki_tr, 2), (code_tr, 1), (math_tr, 1)):
        nc = len(arr) // 2048
        for i in range(nc):
            seg = arr[i * 2048 : (i + 1) * 2048]
            chunks.append(seg)
            if wt == 2 and i < nc // 2:
                chunks.append(seg)
    perm = rng_m.permutation(len(chunks))
    mixed = np.concatenate([chunks[i] for i in perm]).astype(np.uint16)
    # Verify zero collision with ALPHA_EVENT_TOKEN_IDS
    cnts = np.bincount(mixed, minlength=8192)
    assert sum(int(cnts[t]) for t in ALPHA_EVENT_TOKEN_IDS) == 0, "ALPHA_EVENT_TOKEN_IDS collided with corpus!"

    mixed.tofile(os.path.join(data_dir, "train_mixed_ids.bin"))
    wiki_va.tofile(os.path.join(data_dir, "val_wiki_ids.bin"))
    code_va.tofile(os.path.join(data_dir, "val_code_ids.bin"))
    math_va.tofile(os.path.join(data_dir, "val_math_ids.bin"))
    meta = {
        "total_train_tokens": int(len(mixed)),
        "wiki": {"val_bpt": wiki_bpt, "val_tokens": int(len(wiki_va))},
        "code": {"val_bpt": code_bpt, "val_tokens": int(len(code_va))},
        "math": {"val_bpt": math_bpt, "val_tokens": int(len(math_va))},
    }
    with open(meta_p, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"[Corpus] Built {len(mixed):,} train tokens into {data_dir}", flush=True)
    return meta


def generate_factored_gencopy_row(rng: np.random.Generator, fam: str) -> Dict[str, Any]:
    n1, n2, n3 = int(rng.integers(1, 6)), int(rng.integers(1, 5)), int(rng.integers(1, 5))
    if fam == "work_energy":
        xn = str(rng.choice(TRAIN_COORD))
        c1n, c2n, c3n = [str(z) for z in rng.choice(TRAIN_COEFF, size=3, replace=False)]
        ln = str(rng.choice(["X", "L", "d"]))
        x, c1, c2, c3, lim = sp.symbols(f"{xn} {c1n} {c2n} {c3n} {ln}", positive=True, real=True)
        k = int(rng.integers(0, 6))
        fe = [
            n1 * c1 * x + n2 * c2 * x**3, n1 * c1 * x**2 + n2 * c2 * x**4, n1 * c1 * x**3 + n2 * c2 * x**4,
            n1 * c1 * x**5, n1 * c1 + n2 * c2 * x + n3 * c3 * x**2, n1 * c1 * x + n2 * c2 * x**2 + n3 * c3 * x**3,
        ][k]
        fe = sp.simplify(fe)
        wa = sp.simplify(sp.integrate(fe, (x, 0, lim)))
        return {"family": fam, "split_mode": "gencopy", "prompt": f"<DERIVE> Family: work_energy. Given force F({xn}) = {fe}, derive the work W done from {xn} = 0 to {xn} = {ln}. </DERIVE>", "final_expr": str(wa), "symbols": [xn, c1n, c2n, c3n, ln]}
    if fam == "euler_lagrange":
        qn, vn, an = [("x", "xdot", "xdd"), ("q", "qdot", "qdd"), ("r", "v", "a"), ("z", "v", "a")][int(rng.integers(0, 4))]
        mn = str(rng.choice(TRAIN_MASS))
        c1n, c2n, c3n = [str(z) for z in rng.choice(TRAIN_COEFF, size=3, replace=False)]
        q, m, v, a, c1, c2, c3 = sp.symbols(f"{qn} {mn} {vn} {an} {c1n} {c2n} {c3n}", positive=True, real=True)
        Te = sp.Rational(int(rng.choice([1, 2])), 2) * m * v**2
        Ve = [
            sp.Rational(n1, 3) * c1 * q**3 + sp.Rational(n2, 4) * c2 * q**4,
            n1 * c1 * q + sp.Rational(n2, 4) * c2 * q**4,
            n1 * c1 * q - n2 * c2 / q,
            sp.Rational(n1, 3) * c1 * q**3 - n2 * c2 / q,
            sp.Rational(n1, 2) * c1 * q**2 + sp.Rational(n2, 3) * c2 * q**3,
            n1 * c1 + n2 * c2 * q + sp.Rational(n3, 2) * c3 * q**2,
        ][int(rng.integers(0, 6))]
        Le = sp.simplify(Te - Ve)
        ans = sp.simplify(sp.diff(Le, v, 2) * a - sp.diff(Le, q))
        return {"family": fam, "split_mode": "gencopy", "prompt": f"<DERIVE> Family: euler_lagrange. Given Lagrangian L = {Le} with coordinate {qn}, velocity {vn}, and acceleration {an}, derive the Euler-Lagrange LHS d/dt(dL/d{vn}) - dL/d{qn}. </DERIVE>", "final_expr": str(ans), "symbols": [qn, mn, vn, an, c1n, c2n, c3n]}
    if fam == "energy_conserv":
        mn, vn, rn = str(rng.choice(TRAIN_MASS)), str(rng.choice(["v", "v_e"])), str(rng.choice(["R", "h", "x"]))
        c1n, c2n = [str(z) for z in rng.choice(TRAIN_COEFF, size=2, replace=False)]
        En = str(rng.choice(["E", "U0"]))
        m, v, r, c1, c2, E = sp.symbols(f"{mn} {vn} {rn} {c1n} {c2n} {En}", positive=True, real=True)
        k = int(rng.integers(0, 6))
        if k == 0:
            lhs, rhs = sp.simplify(sp.Rational(1, 2) * m * v**2 - n1 * c1 * m / r**2), sp.simplify(E if n2 == 1 else n2 * E)
        elif k == 1:
            lhs, rhs = sp.simplify(sp.Rational(1, 2) * m * v**2 - n1 * c1 * m * r), sp.simplify(E if n2 == 1 else n2 * E)
        elif k == 2:
            lhs, rhs = sp.simplify(sp.Rational(1, 2) * m * v**2 - sp.Rational(n1, 2) * c1 * r**2), sp.simplify(E if n2 == 1 else n2 * E)
        elif k == 3:
            lhs, rhs = sp.Rational(1, 2) * m * v**2, sp.simplify(n1 * c1 * m * r + sp.Rational(n2, 3) * c2 * r**3)
        elif k == 4:
            lhs, rhs = sp.Rational(1, 2) * m * v**2, sp.simplify(sp.Rational(n1, 2) * c1 * r**2 + sp.Rational(n2, 2) * c2 * r**3)
        else:
            lhs, rhs = sp.Rational(1, 2) * m * v**2, sp.simplify(sp.Rational(n1, 2) * c1 * r**3)
        va = sp.simplify(sp.sqrt(sp.cancel(2 * (rhs - (lhs - sp.Rational(1, 2) * m * v**2)) / m)))
        return {"family": fam, "split_mode": "gencopy", "prompt": f"<DERIVE> Family: energy_conserv. From energy conservation {lhs} = {rhs}, solve for the positive speed {vn}. </DERIVE>", "final_expr": str(va), "symbols": [mn, vn, rn, c1n, c2n, En]}

    sn, hn = TRAIN_VECS[int(rng.integers(0, len(TRAIN_VECS)))]
    c1n, c2n, c3n = [str(z) for z in rng.choice(TRAIN_COEFF, size=3, replace=False)]
    c1, c2, c3, S2, sdotH = sp.symbols(f"{c1n} {c2n} {c3n} S2 sdotH", real=True)
    k = int(rng.integers(0, 4))
    if k == 0:
        rt, ae = f"{n1}*{c1n}*({sn} x {hn}) + {n2}*{c2n}*({sn} x ({sn} x {hn})) + {n3}*{c3n}*{sn}", n3 * c3 * S2
    elif k == 1:
        rt, ae = f"-{n1}*{c1n}*({hn} x {sn}) - {n2}*{c2n}*({sn} x ({sn} x {hn})) + {n3}*{c3n}*{hn}", n3 * c3 * sdotH
    elif k == 2:
        rt, ae = f"-{n1}*{c1n}*({sn} x {hn}) + {n2}*{c2n}*{sn} + {n3}*{c3n}*{hn}", n2 * c2 * S2 + n3 * c3 * sdotH
    else:
        rt, ae = f"{n1}*{c1n}*({sn} x {hn}) + {n2}*{c2n}*({sn} x ({sn} x {hn})) - {n3}*{c3n}*({hn} x {sn})", sp.Integer(0)
    return {"family": fam, "split_mode": "gencopy", "prompt": f"<DERIVE> Family: cross_llg. Given 3D vectors {sn}, {hn} (write S2 for |{sn}|^2 and sdotH for {sn}.{hn}), compute the dot product {sn} . ({rt}). </DERIVE>", "final_expr": str(sp.simplify(ae)), "symbols": [sn, hn, c1n, c2n, c3n, "S2", "sdotH"]}


def generate_2step_composite_row(rng: np.random.Generator, fam: str, mode: str) -> Dict[str, Any]:
    """4 closed-form 2-step composite physics derivation families (< 5 ms SymPy each!).
    Modes: `bootstrap` (1-term train syms) | `wake` (disjoint multi-term train syms) | `ood_eval` (unseen OOD syms & shapes!).
    """
    n1, n2 = int(rng.integers(1, 5)), int(rng.integers(1, 4))
    is_ood = (mode == "ood_eval")
    c_pool = OOD_COEFF if is_ood else TRAIN_COEFF
    m_pool = OOD_MASS if is_ood else TRAIN_MASS
    x_pool = OOD_COORD if is_ood else TRAIN_COORD
    v_pool = OOD_VECS if is_ood else TRAIN_VECS

    if fam == "comp_work_to_speed":
        xn = str(rng.choice(x_pool))
        ln = str(rng.choice(["L0", "X0", "R0"] if is_ood else ["X", "L", "d"]))
        mn = str(rng.choice(m_pool))
        vn = str(rng.choice(["u_s", "v_f"] if is_ood else ["v", "vf"]))
        en = str(rng.choice(["E0", "K_i"] if is_ood else ["E0", "K0"]))
        c1n, c2n = [str(z) for z in rng.choice(c_pool, size=2, replace=False)]
        x, lim, m, v, E0, c1, c2 = sp.symbols(f"{xn} {ln} {mn} {vn} {en} {c1n} {c2n}", positive=True, real=True)
        if mode == "bootstrap":
            F_e = n1 * c1 * x
        elif mode == "wake":
            F_e = sp.simplify(n1 * c1 + n2 * c2 * x**2)
        else:
            F_e = sp.simplify(n1 * c1 * x + n2 * c2 * x**3)
        W_e = sp.simplify(sp.integrate(F_e, (x, 0, lim)))
        v_e = sp.simplify(sp.sqrt(2 * (W_e + E0) / m))
        c1s = f"integrate({F_e}, ({xn}, 0, {ln}))"
        c2s = f"solve_pos(({mn}*{vn}**2/2) - ({W_e} + {en}), {vn})"
        prompt = f"<DERIVE> Family: comp_work_to_speed. Step 1 integrate force F({xn}) = {F_e} from {xn} = 0 to {xn} = {ln}; Step 2 find positive speed {vn} for mass {mn} with initial energy {en}. </DERIVE>"
        return {"family": fam, "is_2step": True, "split_mode": mode, "prompt": prompt, "step1": f"Integrate force F({xn})", "call_1": c1s, "res_1": str(W_e), "step2": f"Solve kinetic energy for {vn}", "call_2": c2s, "final_expr": str(v_e), "symbols": [xn, ln, mn, vn, en, c1n, c2n]}

    if fam == "comp_orbital_speed":
        rn = str(rng.choice(x_pool))
        mn = str(rng.choice(m_pool))
        vn = str(rng.choice(["u_orb", "w_s"] if is_ood else ["v", "vo"]))
        c1n, c2n = [str(z) for z in rng.choice(c_pool, size=2, replace=False)]
        r, m, v, c1, c2 = sp.symbols(f"{rn} {mn} {vn} {c1n} {c2n}", positive=True, real=True)
        if mode == "bootstrap":
            U_e = n1 * c1 * r**2
        elif mode == "wake":
            U_e = sp.simplify(n1 * c1 * r + sp.Rational(n2, 3) * c2 * r**3)
        else:
            U_e = sp.simplify(sp.Rational(n1, 2) * c1 * r**2 + sp.Rational(n2, 4) * c2 * r**4)
        Up = sp.simplify(sp.diff(U_e, r))
        v_e = sp.simplify(sp.sqrt(r * Up / m))
        c1s = f"diff({U_e}, {rn})"
        c2s = f"solve_pos(({mn}*{vn}**2/{rn}) - ({Up}), {vn})"
        prompt = f"<DERIVE> Family: comp_orbital_speed. Step 1 differentiate potential U({rn}) = {U_e} with respect to {rn}; Step 2 find positive orbital speed {vn} for mass {mn} in circular orbit. </DERIVE>"
        return {"family": fam, "is_2step": True, "split_mode": mode, "prompt": prompt, "step1": f"Differentiate U({rn})", "call_1": c1s, "res_1": str(Up), "step2": f"Balance centripetal force for {vn}", "call_2": c2s, "final_expr": str(v_e), "symbols": [rn, mn, vn, c1n, c2n]}

    if fam == "comp_el_tangent_freq":
        qn, vn, an = [("y", "ydot", "ydd"), ("w", "wdot", "wdd"), ("u", "u_v", "acc")][int(rng.integers(0, 3))] if is_ood else [("x", "xdot", "xdd"), ("q", "qdot", "qdd"), ("z", "v", "a")][int(rng.integers(0, 3))]
        mn = str(rng.choice(m_pool))
        wn = str(rng.choice(["om0", "freq"] if is_ood else ["om", "w0"]))
        c1n, c2n = [str(z) for z in rng.choice(c_pool, size=2, replace=False)]
        q, v, a, m, om, c1, c2 = sp.symbols(f"{qn} {vn} {an} {mn} {wn} {c1n} {c2n}", positive=True, real=True)
        if mode == "bootstrap":
            Ve = sp.Rational(n1, 2) * c1 * q**2
        elif mode == "wake":
            Ve = sp.simplify(n1 * c1 * q + sp.Rational(n2, 2) * c2 * q**2)
        else:
            Ve = sp.simplify(sp.Rational(n1, 2) * c1 * q**2 + sp.Rational(n2, 4) * c2 * q**4)
        Le = sp.simplify(sp.Rational(1, 2) * m * v**2 - Ve)
        el = sp.simplify(sp.diff(Le, v, 2) * a - sp.diff(Le, q))
        k_eff = sp.simplify(sp.diff(el, q))
        om_e = sp.simplify(sp.sqrt(k_eff / m))
        c1s = f"L = {Le}; simplify({an}*diff(L, {vn}, 2) - diff(L, {qn}))"
        c2s = f"solve_pos(({mn}*{wn}**2) - (diff({el}, {qn})), {wn})"
        prompt = f"<DERIVE> Family: comp_el_tangent_freq. Given Lagrangian L = {Le} with coordinate {qn}, velocity {vn}, acceleration {an}; Step 1 derive Euler-Lagrange LHS; Step 2 solve positive tangent frequency {wn} for mass {mn}. </DERIVE>"
        return {"family": fam, "is_2step": True, "split_mode": mode, "prompt": prompt, "step1": f"Derive Euler-Lagrange for {qn}", "call_1": c1s, "res_1": str(el), "step2": f"Solve tangent frequency {wn}", "call_2": c2s, "final_expr": str(om_e), "symbols": [qn, vn, an, mn, wn, c1n, c2n]}

    # comp_llg_eval_proj
    sn, hn = v_pool[int(rng.integers(0, len(v_pool)))]
    c1n, c2n, c3n = [str(z) for z in rng.choice(c_pool, size=3, replace=False)]
    r0n, h0n = ("rmag", "hmag") if is_ood else ("r0", "h0")
    c1, c2, c3, r0, h0, S2, sdotH = sp.symbols(f"{c1n} {c2n} {c3n} {r0n} {h0n} S2 sdotH", positive=True, real=True)
    if mode == "bootstrap":
        rt = f"{n1}*{c1n}*({sn} x {hn}) + {n2}*{c2n}*{sn}"
        d_e = n2 * c2 * S2
    elif mode == "wake":
        rt = f"-{n1}*{c1n}*({sn} x {hn}) + {n2}*{c2n}*{hn}"
        d_e = n2 * c2 * sdotH
    else:
        rt = f"{n1}*{c1n}*({sn} x {hn}) + {n2}*{c2n}*{sn} + {c3n}*{hn}"
        d_e = n2 * c2 * S2 + c3 * sdotH
    val_e = sp.simplify(r0**2 * sp.diff(d_e, S2) + r0 * h0 * sp.diff(d_e, sdotH))
    c1s = f"vec3_dot_simplify({sn}, {hn}, {_convert_infix_cross(rt)})"
    c2s = f"simplify({r0n}**2*diff({d_e}, S2) + {r0n}*{h0n}*diff({d_e}, sdotH))"
    prompt = f"<DERIVE> Family: comp_llg_eval_proj. Given 3D vectors {sn}, {hn} (write S2 for |{sn}|^2 and sdotH for {sn}.{hn}); Step 1 compute dot product {sn} . ({rt}); Step 2 evaluate magnitude at S2 = {r0n}**2 and sdotH = {r0n}*{h0n}. </DERIVE>"
    return {"family": fam, "is_2step": True, "split_mode": mode, "prompt": prompt, "step1": f"Compute 3D dot product {sn} . rhs", "call_1": c1s, "res_1": str(d_e), "step2": f"Substitute {r0n}, {h0n}", "call_2": c2s, "final_expr": str(val_e), "symbols": [sn, hn, c1n, c2n, c3n, r0n, h0n, "S2", "sdotH"]}


def build_all_datasets(data_dir: str, raw_tok: Any, smoke_test: bool = False, seed: int = 3730) -> Dict[str, Any]:
    os.makedirs(data_dir, exist_ok=True)
    n_id = 16 if smoke_test else 200
    n_os = 16 if smoke_test else 600
    n_oc = 16 if smoke_test else 600
    n_gen = 40 if smoke_test else 3000
    n_boot = 24 if smoke_test else 320
    n_e_tr = 12 if smoke_test else 240
    n_w_rnd = 12 if smoke_test else 240
    n_2ev = 16 if smoke_test else 600

    ds_base = build_exp35_dataset(n_train=(80 if smoke_test else 4000), n_id_val=n_id, n_ood_sym=n_os, n_ood_combo=n_oc, seed=37000)
    ds_600 = {k: [{fk: ([str(z) for z in fv] if fk == "symbols" else fv) for fk, fv in r.items()} for r in rows] for k, rows in ds_base.items() if k != "train"}
    std_train = [{fk: ([str(z) for z in fv] if fk == "symbols" else fv) for fk, fv in r.items()} for r in ds_base["train"]]

    rng = np.random.default_rng(seed)
    fams1 = ("work_energy", "euler_lagrange", "energy_conserv", "cross_llg")
    fams2 = ("comp_work_to_speed", "comp_orbital_speed", "comp_el_tangent_freq", "comp_llg_eval_proj")

    def _asig(prompt: str) -> Tuple[int, ...]:
        s2k, k2s = {}, {}
        return tuple(encode_alpha_segment(prompt, raw_tok, s2k, k2s, detect_bound_math_names(prompt)))

    eval_2step_ood = [generate_2step_composite_row(rng, fams2[i % 4], "ood_eval") for i in range(n_2ev)]
    eval_prompts = {r["prompt"] for k in ("id_val", "ood_symbols", "ood_combos") for r in ds_600[k]} | {r["prompt"] for r in eval_2step_ood}
    forbidden_alpha = {_asig(r["prompt"]) for r in ds_600["ood_combos"]} | {_asig(r["prompt"]) for r in eval_2step_ood}

    std_train = [r for r in std_train if r["prompt"] not in eval_prompts]
    gencopy = []
    seen = {r["prompt"] for r in std_train} | eval_prompts
    tries = 0
    while len(gencopy) < n_gen and tries < n_gen * 15:
        tries += 1
        row = generate_factored_gencopy_row(rng, fams1[len(gencopy) % 4])
        if row["prompt"] in seen or _asig(row["prompt"]) in forbidden_alpha:
            continue
        seen.add(row["prompt"]); gencopy.append(row)

    boot_2step = [generate_2step_composite_row(rng, fams2[i % 4], "bootstrap") for i in range(n_boot)]
    energy_train = [generate_factored_gencopy_row(np.random.default_rng(seed + 500 + i), fams1[i % 4]) for i in range(n_e_tr)]
    energy_train = [r for r in energy_train if _asig(r["prompt"]) not in forbidden_alpha]

    wake_rounds: List[List[Dict[str, Any]]] = []
    for rd in range(3):
        rr: List[Dict[str, Any]] = []
        n1_w = max(4, n_w_rnd // 3)
        for j in range(n1_w):
            row = generate_factored_gencopy_row(rng, fams1[j % 4])
            if _asig(row["prompt"]) not in forbidden_alpha:
                rr.append(row)
        for j in range(n_w_rnd - len(rr)):
            row = generate_2step_composite_row(rng, fams2[j % 4], "wake")
            if _asig(row["prompt"]) not in forbidden_alpha:
                rr.append(row)
        wake_rounds.append(rr)

    train_stage1 = std_train + gencopy + boot_2step
    # Strict zero-leakage assertions (raw & alpha-normalized!)
    tr_alpha = {_asig(r["prompt"]) for r in train_stage1}
    raw_ov = len({r["prompt"] for r in train_stage1} & eval_prompts)
    alpha_ov = len(tr_alpha & forbidden_alpha)
    assert raw_ov == 0 and alpha_ov == 0, f"Leakage detected: raw={raw_ov}, alpha={alpha_ov}"

    # Verify 100% CAS round-trip on sampled 2-step OOD & bootstrap rows
    check_rows = eval_2step_ood[: (16 if smoke_test else 80)] + boot_2step[:16]
    t_cas = time.perf_counter()
    for r in check_rows:
        e1 = execute_sympy_cas_call(r["call_1"], timeout_s=1.0)
        e2 = execute_sympy_cas_call(r["call_2"], timeout_s=1.0)
        assert e1["ok"] and e2["ok"] and sympy_equiv(e2["result"], r["final_expr"], r["symbols"]), f"2-step CAS failed: {r['family']} -> {e1} / {e2}"
    cas_ms = round(1000.0 * (time.perf_counter() - t_cas) / max(1, 2 * len(check_rows)), 2)

    return {
        "ds_600": ds_600,
        "train_stage1": train_stage1,
        "energy_train": energy_train,
        "wake_rounds": wake_rounds,
        "eval_2step_ood": eval_2step_ood,
        "audit": {
            "n_train_stage1": len(train_stage1),
            "n_gencopy": len(gencopy),
            "n_boot_2step": len(boot_2step),
            "n_energy_train": len(energy_train),
            "n_eval_2step_ood": len(eval_2step_ood),
            "raw_leak_overlap": raw_ov,
            "alpha_ood_leak_overlap": alpha_ov,
            "mean_2step_cas_call_ms": cas_ms,
        },
    }


def encode_rows_alpha(rows: List[Dict[str, Any]], raw_tok: Any, max_len: int = 384) -> List[Tuple[List[int], List[int], List[int]]]:
    """Return `(full_ids, sol_mask, prompt_write_mask)` — `prompt_write_mask` is 1 ONLY on prompt tokens!"""
    out = []
    for r in rows:
        tgt = build_tool_target(r)
        s2k, k2s = {}, {}
        bn = detect_bound_math_names(r["prompt"])
        full_ids, sol_m, pr_m = [], [], []
        for si, (txt, sm) in enumerate(tgt["segments"]):
            ids = encode_alpha_segment(txt, raw_tok, s2k, k2s, bn)
            full_ids.extend(ids)
            sol_m.extend([sm] * len(ids))
            pr_m.extend([1 if si == 0 else 0] * len(ids))
        full_ids, sol_m, pr_m = full_ids[:max_len], sol_m[:max_len], pr_m[:max_len]
        if sum(sol_m[1:]) > 0:
            out.append((full_ids, sol_m, pr_m))
    return out


def permute_alpha_onthefly(seq: List[int], rng: np.random.Generator) -> List[int]:
    perm = rng.permutation(N_ALPHA_SLOTS)
    return [ALPHA_EVENT_TOKEN_IDS[int(perm[ALPHA_ID_TO_SLOT[t]])] if t in ALPHA_ID_TO_SLOT else t for t in seq]


# =============================================================================
# 6. Fast `O(1)` Batched Closed-Loop Evaluator & Sampling (Canonical-`ID_k`!)
# =============================================================================

_GT_TOK_CACHE: Dict[int, Set[int]] = {}


def _get_gt_token_ids(tok: CleanRoomTokenizerAdapter) -> Set[int]:
    key = id(tok)
    s = _GT_TOK_CACHE.get(key)
    if s is None:
        s = set()
        for tid in range(8192):
            try:
                if ">" in tok.decode_ids([tid]):
                    s.add(tid)
            except Exception:
                pass
        _GT_TOK_CACHE[key] = s
    return s


@torch.no_grad()
def _prefill_left_padded(
    model: nn.Module,
    seqs: List[List[int]],
    allow_write_masks: List[List[float]],
    id_pad: int,
    device: torch.device,
    rand_eval_codes: bool = False,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    B = len(seqs)
    cache = init_o1_cache(model, B, device, rand_eval_codes=rand_eval_codes)
    maxL = max(len(s) for s in seqs)
    tok_mat = torch.full((maxL, B), id_pad, dtype=torch.long)
    act_mat = torch.zeros((maxL, B), dtype=torch.bool)
    aw_mat = torch.zeros((maxL, B), dtype=torch.float32)
    for bi, (s, aw) in enumerate(zip(seqs, allow_write_masks)):
        pad_l = maxL - len(s)
        tok_mat[pad_l:, bi] = torch.tensor(s, dtype=torch.long)
        act_mat[pad_l:, bi] = True
        aw_n = min(len(s), len(aw))
        if aw_n > 0:
            aw_mat[pad_l : pad_l + aw_n, bi] = torch.tensor(aw[:aw_n], dtype=torch.float32)
    tok_mat = tok_mat.to(device)
    act_mat = act_mat.to(device)
    aw_mat = aw_mat.to(device)
    last_lg = None
    for t in range(maxL):
        last_lg = step_o1_token(
            model, tok_mat[t], cache, active_mask=act_mat[t], allow_write_t=aw_mat[t], allow_write_any=True
        )["logits"]
    return last_lg, cache


@torch.no_grad()
def _step_left_padded_into_cache(
    model: nn.Module,
    cache: Dict[str, Any],
    seqs: List[List[int]],
    id_pad: int,
    device: torch.device,
) -> torch.Tensor:
    """Step variable-length frozen (`allow_write=0`) segments into an existing batched `O(1)` cache."""
    B = len(seqs)
    assert B > 0 and all(len(s) > 0 for s in seqs)
    maxL = max(len(s) for s in seqs)
    tok_mat = torch.full((maxL, B), id_pad, dtype=torch.long)
    act_mat = torch.zeros((maxL, B), dtype=torch.bool)
    for bi, s in enumerate(seqs):
        pad_l = maxL - len(s)
        tok_mat[pad_l:, bi] = torch.tensor(s, dtype=torch.long)
        act_mat[pad_l:, bi] = True
    tok_mat = tok_mat.to(device)
    act_mat = act_mat.to(device)
    aw0 = torch.zeros((B,), device=device, dtype=torch.float32)
    last_lg = None
    for t in range(maxL):
        last_lg = step_o1_token(
            model, tok_mat[t], cache, active_mask=act_mat[t], allow_write_t=aw0, allow_write_any=False
        )["logits"]
    return last_lg


@torch.no_grad()
def _continue_o1_generate(
    model: nn.Module,
    init_logits: torch.Tensor,
    cache: Dict[str, Any],
    tok: CleanRoomTokenizerAdapter,
    stop_substrs: Tuple[str, ...],
    id_end: int,
    max_new: int,
    temperature: float = 0.0,
    top_p: float = 0.92,
    return_entropy: bool = False,
) -> Tuple[List[List[int]], List[float]]:
    B = init_logits.shape[0]
    device = init_logits.device
    gen_ids: List[List[int]] = [[] for _ in range(B)]
    ent_sums = [0.0] * B
    done = [False] * B
    gt_ids = _get_gt_token_ids(tok) if stop_substrs else set()
    aw0 = torch.zeros((B,), device=device, dtype=torch.float32)
    lg = init_logits
    for _step in range(max_new):
        if all(done):
            break
        if temperature <= 0.0:
            nts = lg.argmax(dim=-1)
            if return_entropy:
                probs = F.softmax(lg.float(), dim=-1)
                h1 = (-(probs * torch.log(probs.clamp_min(1e-12))).sum(dim=-1)).tolist()
            else:
                h1 = None
        else:
            probs = F.softmax(lg.float() / float(temperature), dim=-1)
            if top_p < 1.0:
                sp_v, sp_i = torch.sort(probs, descending=True, dim=-1)
                csum = torch.cumsum(sp_v, dim=-1)
                keep = (csum - sp_v) <= float(top_p)
                sp_v = sp_v * keep.float()
                sp_v = sp_v / sp_v.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                pick = torch.multinomial(sp_v, num_samples=1)
                nts = sp_i.gather(-1, pick).squeeze(-1)
            else:
                nts = torch.multinomial(probs, num_samples=1).squeeze(-1)
            h1 = (-(probs * torch.log(probs.clamp_min(1e-12))).sum(dim=-1)).tolist() if return_entropy else None
        step_act = [not d for d in done]
        nt_list = nts.tolist()
        for bi in range(B):
            if not done[bi]:
                nt = int(nt_list[bi])
                gen_ids[bi].append(nt)
                if h1 is not None:
                    ent_sums[bi] += float(h1[bi])
                if nt == id_end:
                    done[bi] = True
                elif stop_substrs and len(gen_ids[bi]) >= 4 and (nt in gt_ids):
                    tail = decode_alpha_to_canonical_ids(gen_ids[bi][-14:], tok)
                    if any(ss in tail for ss in stop_substrs):
                        done[bi] = True
        if any(step_act):
            act = torch.tensor(step_act, device=device, dtype=torch.bool)
            lg = step_o1_token(model, nts, cache, active_mask=act, allow_write_t=aw0, allow_write_any=False)["logits"]
        if all(done):
            break
    return gen_ids, [ent_sums[i] / max(1, len(gen_ids[i])) for i in range(B)]


@torch.no_grad()
def evaluate_alpha_canonical_split(
    model: nn.Module,
    rows: List[Dict[str, Any]],
    raw_tok: Any,
    tok: CleanRoomTokenizerAdapter,
    device: torch.device,
    batch_size: int = 128,
    max_new_call: int = 112,
    max_new_final: int = 64,
    rand_eval_codes: bool = False,
    eval_neural_final: bool = True,
    cas_timeout_s: float = 0.35,
) -> Dict[str, Any]:
    """Full live 1-step & 2-step batched closed-loop evaluator (ZERO B=1 loops!)."""
    model.eval()
    is_b = isinstance(model, O1FailClosedRoleCenteredAlphaB)
    id_pad = tok.token_to_id("<|pad|>")
    id_end = tok.token_to_id("<END>")

    enc = []
    for r in rows:
        s2k, k2s = {}, {}
        bn = detect_bound_math_names(r["prompt"])
        enc.append((encode_alpha_segment(r["prompt"], raw_tok, s2k, k2s, bn), s2k, k2s, bn))

    order = sorted(range(len(rows)), key=lambda i: len(enc[i][0]))
    dc_ok_all = [False] * len(rows)
    n_ok_all = [False] * len(rows)
    pred_dc_canon = [""] * len(rows)
    pred_n_canon = [""] * len(rows)
    exec_ok_all = [False] * len(rows)
    max_dcos_all: List[float] = []
    erase_total = 0.0

    for st in range(0, len(order), batch_size):
        b_idxs = order[st : st + batch_size]
        p_seqs = [enc[i][0] for i in b_idxs]
        p_aws = [[1.0] * len(s) for s in p_seqs]
        lg0, cache = _prefill_left_padded(model, p_seqs, p_aws, id_pad, device, rand_eval_codes=rand_eval_codes)
        if is_b:
            max_dcos_all.extend(cache["role_b"]["max_dist_cos"].tolist())
            erase_total += float(cache["role_b"]["erase_count"].sum().item())

        # Step 1 batched generation
        g1, _ = _continue_o1_generate(model, lg0, cache, tok, ("</CALL_SYMPY>",), id_end, max_new=max_new_call, temperature=0.0)

        step1_final_bi: List[int] = []
        step1_final_oi: List[int] = []
        step1_final_res_ids: List[List[int]] = []
        step2_bi: List[int] = []
        step2_oi: List[int] = []
        step2_res1_ids: List[List[int]] = []

        for bi, oi in enumerate(b_idxs):
            r = rows[oi]
            _p_ids, _s2k, k2s, _bn = enc[oi]
            c1_canon = decode_alpha_to_canonical_ids(g1[bi], tok)
            m1 = re.search(r"<CALL_SYMPY>\s*(.*?)\s*</CALL_SYMPY>", c1_canon, flags=re.DOTALL)
            if not m1:
                continue
            ev1 = execute_sympy_cas_call(m1.group(1).strip(), timeout_s=cas_timeout_s)
            res1_str = ev1["result"]
            is_2 = bool(r.get("is_2step", False))
            if not is_2:
                exec_ok_all[oi] = bool(ev1["ok"])
                if ev1["ok"]:
                    pred_dc_canon[oi] = res1_str
                    dc_ok_all[oi] = sympy_equiv(canonical_to_raw_text(res1_str, k2s), r["final_expr"], r["symbols"])
                if eval_neural_final:
                    step1_final_bi.append(bi)
                    step1_final_oi.append(oi)
                    step1_final_res_ids.append(encode_canonical_text_to_alpha_ids(f"<RES_SYMPY> {res1_str} </RES_SYMPY>", raw_tok))
            else:
                if not ev1["ok"]:
                    continue
                step2_bi.append(bi)
                step2_oi.append(oi)
                step2_res1_ids.append(encode_canonical_text_to_alpha_ids(f"<RES_SYMPY> {res1_str} </RES_SYMPY>", raw_tok))

        # Batched Neural <FINAL> for 1-step items
        if step1_final_bi:
            c_f1 = subset_o1_cache(cache, step1_final_bi)
            lg_f1 = _step_left_padded_into_cache(model, c_f1, step1_final_res_ids, id_pad, device)
            gf1, _ = _continue_o1_generate(model, lg_f1, c_f1, tok, ("</FINAL>",), id_end, max_new=max_new_final, temperature=0.0)
            for j, oi in enumerate(step1_final_oi):
                r = rows[oi]
                k2s = enc[oi][2]
                f_can = decode_alpha_to_canonical_ids(gf1[j], tok)
                mf = re.search(r"<FINAL>\s*(.*?)\s*</FINAL>", f_can, flags=re.DOTALL)
                if mf:
                    pred_n_canon[oi] = mf.group(1).strip()
                    n_ok_all[oi] = sympy_equiv(canonical_to_raw_text(pred_n_canon[oi], k2s), r["final_expr"], r["symbols"])

        # Batched Step-2 <CALL_SYMPY> (+ optional batched Neural <FINAL>) for 2-step items
        if step2_bi:
            c_s2 = subset_o1_cache(cache, step2_bi)
            lg_r1 = _step_left_padded_into_cache(model, c_s2, step2_res1_ids, id_pad, device)
            g2, _ = _continue_o1_generate(model, lg_r1, c_s2, tok, ("</CALL_SYMPY>",), id_end, max_new=max_new_call, temperature=0.0)
            s2_final_sub: List[int] = []
            s2_final_oi: List[int] = []
            s2_final_res2_ids: List[List[int]] = []
            for j, oi in enumerate(step2_oi):
                r = rows[oi]
                k2s = enc[oi][2]
                c2_can = decode_alpha_to_canonical_ids(g2[j], tok)
                m2 = re.search(r"<CALL_SYMPY>\s*(.*?)\s*</CALL_SYMPY>", c2_can, flags=re.DOTALL)
                if not m2:
                    continue
                ev2 = execute_sympy_cas_call(m2.group(1).strip(), timeout_s=cas_timeout_s)
                exec_ok_all[oi] = bool(ev2["ok"])
                if ev2["ok"]:
                    pred_dc_canon[oi] = ev2["result"]
                    dc_ok_all[oi] = sympy_equiv(canonical_to_raw_text(ev2["result"], k2s), r["final_expr"], r["symbols"])
                if eval_neural_final:
                    s2_final_sub.append(j)
                    s2_final_oi.append(oi)
                    s2_final_res2_ids.append(encode_canonical_text_to_alpha_ids(f"<RES_SYMPY> {ev2['result']} </RES_SYMPY>", raw_tok))
            if s2_final_sub:
                c_f2 = subset_o1_cache(c_s2, s2_final_sub)
                lg_f2 = _step_left_padded_into_cache(model, c_f2, s2_final_res2_ids, id_pad, device)
                gf2, _ = _continue_o1_generate(model, lg_f2, c_f2, tok, ("</FINAL>",), id_end, max_new=max_new_final, temperature=0.0)
                for k_i, oi in enumerate(s2_final_oi):
                    r = rows[oi]
                    k2s = enc[oi][2]
                    f_can = decode_alpha_to_canonical_ids(gf2[k_i], tok)
                    mf = re.search(r"<FINAL>\s*(.*?)\s*</FINAL>", f_can, flags=re.DOTALL)
                    if mf:
                        pred_n_canon[oi] = mf.group(1).strip()
                        n_ok_all[oi] = sympy_equiv(canonical_to_raw_text(pred_n_canon[oi], k2s), r["final_expr"], r["symbols"])

    fam_tot: Dict[str, int] = {}
    fam_dc: Dict[str, int] = {}
    fam_n: Dict[str, int] = {}
    for i, r in enumerate(rows):
        f = r["family"]
        fam_tot[f] = fam_tot.get(f, 0) + 1
        fam_dc[f] = fam_dc.get(f, 0) + int(dc_ok_all[i])
        fam_n[f] = fam_n.get(f, 0) + int(n_ok_all[i])
    n = max(1, len(rows))
    return {
        "n": len(rows),
        "sympy_acc": round(100.0 * sum(n_ok_all) / n, 1),
        "direct_commit_e2e_acc": round(100.0 * sum(dc_ok_all) / n, 1),
        "neural_to_dc_gap_pts": round(100.0 * (sum(dc_ok_all) - sum(n_ok_all)) / n, 1),
        "sandbox_exec_ok_pct": round(100.0 * sum(exec_ok_all) / n, 1),
        "by_family_dc_pct": {f: round(100.0 * fam_dc[f] / fam_tot[f], 1) for f in fam_tot},
        "by_family_neural_pct": {f: round(100.0 * fam_n[f] / fam_tot[f], 1) for f in fam_tot},
        "max_distinct_id_role_cos_mean": round(float(np.mean(max_dcos_all)), 4) if max_dcos_all else None,
        "max_distinct_id_role_cos_p95": round(float(np.percentile(max_dcos_all, 95)), 4) if max_dcos_all else None,
        "frac_items_max_cos_gt_062": round(float(np.mean([c > 0.62 for c in max_dcos_all])), 4) if max_dcos_all else None,
        "fail_closed_erases_total": int(round(erase_total)) if is_b else 0,
        "pred_dc_canon": pred_dc_canon,
        "pred_n_canon": pred_n_canon,
    }


@torch.no_grad()
def evaluate_renaming_canonical(
    model: nn.Module,
    ood_rows: List[Dict[str, Any]],
    raw_tok: Any,
    tok: CleanRoomTokenizerAdapter,
    device: torch.device,
    n_pairs: int = 200,
    rand_eval_codes: bool = False,
) -> Dict[str, Any]:
    """Exact bijective renaming equivariance under Canonical-`ID_k` SymPy (expects `100.0%` Neural & DC!)."""
    rng = np.random.default_rng(37199)
    alt = [
        "al1", "be2", "ga3", "de4", "ep5", "ze6", "et7", "th8", "io9", "ka0",
        "la1", "mu2", "nu3", "xi4", "om5", "pi6", "rh7", "si8", "ta9", "up0",
    ]
    rows_a, rows_b = [], []
    for i in range(n_pairs):
        r = ood_rows[i % len(ood_rows)]
        syms = [s for s in r["symbols"] if s not in ("S2", "sdotH") and re.search(rf"(?<![A-Za-z0-9_]){re.escape(s)}(?![A-Za-z0-9_])", r["prompt"])]
        pi = dict(zip(syms, [str(z) for z in rng.choice(alt, size=len(syms), replace=False)]))
        pat = re.compile(
            r"(?<![A-Za-z0-9_])(" + "|".join(re.escape(k) for k in sorted(pi.keys(), key=len, reverse=True)) + r")(?![A-Za-z0-9_])"
            r"|(?<=\bdL/d)(" + "|".join(re.escape(k) for k in sorted(pi.keys(), key=len, reverse=True)) + r")(?![A-Za-z0-9_])"
        )
        rb = dict(r)
        rb["prompt"] = pat.sub(lambda mm: pi[mm.group(1) or mm.group(2)], r["prompt"])
        rb["final_expr"] = pat.sub(lambda mm: pi[mm.group(1) or mm.group(2)], r["final_expr"])
        rb["symbols"] = [pi.get(s, s) for s in r["symbols"]]
        rows_a.append(r); rows_b.append(rb)
    ea = evaluate_alpha_canonical_split(model, rows_a, raw_tok, tok, device, batch_size=64, rand_eval_codes=rand_eval_codes)
    eb = evaluate_alpha_canonical_split(model, rows_b, raw_tok, tok, device, batch_size=64, rand_eval_codes=rand_eval_codes)
    n_eq = sum(1 for a, b in zip(ea["pred_n_canon"], eb["pred_n_canon"]) if a == b and a != "")
    d_eq = sum(1 for a, b in zip(ea["pred_dc_canon"], eb["pred_dc_canon"]) if a == b and a != "")
    nt = max(1, n_pairs)
    return {
        "n_pairs": n_pairs,
        "neural_canonical_exact_eq_pct": round(100.0 * n_eq / nt, 1),
        "dc_canonical_exact_eq_pct": round(100.0 * d_eq / nt, 1),
    }


@torch.no_grad()
def eval_wikir6_bpb(model: nn.Module, tok_pure: PureByteLevelBPE, device: torch.device, T_seq: int = 256) -> float:
    model.eval()
    tot_nll = 0.0
    tot_bytes = 0
    for txt in WIKI_BLOCKS_R6:
        ids = tok_pure.encode_ids(txt)[:T_seq]
        if len(ids) < 8:
            continue
        x = torch.tensor([ids[:-1]], device=device, dtype=torch.long)
        y = torch.tensor([ids[1:]], device=device, dtype=torch.long)
        out = model(x, K_top=1)
        tot_nll += float(F.cross_entropy(out["logits"].float().reshape(-1, 8192), y.reshape(-1), reduction="sum").item())
        tot_bytes += len(txt.encode("utf-8"))
    return round((tot_nll / math.log(2.0)) / max(1, tot_bytes), 4)


@torch.no_grad()
def eval_3dom_bpb(model: nn.Module, val_sets: Dict[str, Tuple[torch.Tensor, torch.Tensor, float]]) -> float:
    model.eval()
    bpbs = []
    for _dom, (xv, yv, bpt) in val_sets.items():
        lg = model(xv, K_top=1)["logits"].float()
        ce = float(F.cross_entropy(lg.reshape(-1, lg.shape[-1]), yv.reshape(-1)).item())
        bpbs.append(ce / (math.log(2.0) * bpt))
    return round(float(np.mean(bpbs)), 4)


@torch.no_grad()
def eval_dual_d4_bpb_safe(bb: nn.Module, val_sets: Dict[str, Tuple[torch.Tensor, torch.Tensor, float]], device: torch.device, is_sm80_plus: bool) -> float:
    bb.eval()
    if device.type == "cuda" and _gpu_convert_dual_d4_pc is not None:
        m_d4, _ = _gpu_convert_dual_d4_pc(bb, use_double_had32_readout=True, per_channel=True)
        m_d4 = m_d4.to(device).eval()
        # SM < 8.0 (Tesla T4): run Dual-D4 in FP32 to avoid tl.bfloat16 Triton stores!
        ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if is_sm80_plus else torch.amp.autocast("cuda", enabled=False)
        bpbs = []
        with ctx:
            for _dom, (xv, yv, bpt) in val_sets.items():
                lg = m_d4(xv, K_top=1)["logits"].float()
                bpbs.append(float(F.cross_entropy(lg.reshape(-1, lg.shape[-1]), yv.reshape(-1)).item()) / (math.log(2.0) * bpt))
        del m_d4
        return round(float(np.mean(bpbs)), 4)
    # Pure-PyTorch fake Per-Channel Dual-Shell D4 check (CPU smoke-test!)
    sd_orig = {k: v.detach().clone() for k, v in bb.state_dict().items()}
    for nm, mod in bb.named_modules():
        if isinstance(mod, nn.Linear) and nm != "readout":
            wq, _ = quantize_dual_shell_d4_tensor(mod.weight.data, mode="per_out_channel", qmax=7.0)
            mod.weight.data.copy_(wq.to(mod.weight.dtype))
    bpb = eval_3dom_bpb(bb, val_sets)
    bb.load_state_dict(sd_orig, strict=True)
    return bpb


# =============================================================================
# 7. Fixed-`Q` Two-Pass `MGS2` `SC-049` (Works on Both CUDA & CPU!)
# =============================================================================

def _mgs2_rows_f64(V: torch.Tensor, tol: float = 1e-10) -> torch.Tensor:
    vf = V.to(torch.float64)
    basis: List[torch.Tensor] = []
    for i in range(vf.size(0)):
        v = vf[i].clone()
        for _pass in range(2):
            for q in basis:
                v = v - torch.dot(v, q) * q
        nrm = float(v.norm().item())
        if nrm > tol and math.isfinite(nrm):
            basis.append(v / nrm)
    if not basis:
        return torch.empty((0, vf.size(1)), device=V.device, dtype=torch.float32)
    return torch.stack(basis, dim=0).to(torch.float32)


def build_sc049_subspaces(
    bb: nn.Module, tr_ids: np.ndarray, device: torch.device,
    n_seqs: int = 48, seq_len: int = 128, energy_thresh: float = 0.85, max_rank_frac: float = 0.25,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    t0 = time.perf_counter()
    rng = np.random.default_rng(37049)
    bb.eval()
    grams: Dict[str, torch.Tensor] = {}
    cnts: Dict[str, int] = {}
    hooks = []
    for nm, mod in bb.named_modules():
        if isinstance(mod, nn.Linear):
            grams[nm] = torch.zeros((mod.in_features, mod.in_features), dtype=torch.float64, device=device)
            cnts[nm] = 0

            def _mk(name_s: str):
                def _hk(_m, inp):
                    x = inp[0].detach().reshape(-1, inp[0].shape[-1]).to(torch.float64)
                    grams[name_s].add_(x.T @ x)
                    cnts[name_s] += int(x.size(0))
                return _hk

            hooks.append(mod.register_forward_pre_hook(_mk(nm)))

    max_s = len(tr_ids) - seq_len - 1
    with torch.no_grad():
        for _ in range(0, n_seqs, 8):
            bs = min(8, n_seqs)
            starts = rng.integers(0, max_s, size=bs)
            xb = torch.from_numpy(np.stack([tr_ids[s : s + seq_len].astype(np.int64) for s in starts])).to(device)
            _ = bb(xb, K_top=1)
    for h in hooks:
        h.remove()

    Q_map: Dict[str, torch.Tensor] = {}
    free_pcts = []
    for nm, Gr in grams.items():
        if cnts[nm] == 0:
            continue
        evals, evecs = torch.linalg.eigh(Gr / float(cnts[nm]))
        evals = evals.flip(0).clamp_min(0.0)
        evecs = evecs.flip(1).T
        cum = torch.cumsum(evals, dim=0) / evals.sum().clamp_min(1e-18)
        re_i = int(torch.searchsorted(cum, torch.tensor(float(energy_thresh), dtype=torch.float64, device=device)).item()) + 1
        r = min(re_i, max(1, int(math.floor(float(max_rank_frac) * Gr.size(0)))), Gr.size(0) - 1)
        Q = _mgs2_rows_f64(evecs[:r])
        pkey = "embed.weight" if nm == "readout" else f"{nm}.weight"
        Q_map[pkey] = Q
        free_pcts.append(100.0 * (Gr.size(0) - Q.size(0)) / float(Gr.size(0)))
    return Q_map, {
        "n_linear_layers_protected": len(Q_map),
        "mean_free_nullspace_pct": round(float(np.mean(free_pcts)), 1),
        "extract_wall_s": round(time.perf_counter() - t0, 2),
    }


@torch.no_grad()
def _proj_grads_sc049(bb: nn.Module, Q_map: Dict[str, torch.Tensor]) -> None:
    for nm, p in bb.named_parameters():
        if p.grad is not None and nm in Q_map:
            p.grad.copy_(sc049_project_rows_2pass(p.grad.detach().float(), Q_map[nm]).to(p.grad.dtype))


@torch.no_grad()
def _proj_deltas_sc049(bb: nn.Module, base_w: Dict[str, torch.Tensor], Q_map: Dict[str, torch.Tensor]) -> None:
    for nm, p in bb.named_parameters():
        if nm in Q_map and nm in base_w:
            dw = sc049_project_rows_2pass(p.data.float() - base_w[nm], Q_map[nm])
            p.data.copy_((base_w[nm] + dw).to(p.dtype))


@torch.no_grad()
def _max_sc049_drift(bb: nn.Module, base_w: Dict[str, torch.Tensor], Q_map: Dict[str, torch.Tensor]) -> float:
    mx = 0.0
    for nm, p in bb.named_parameters():
        if nm in Q_map and nm in base_w:
            dw = p.data.float() - base_w[nm]
            mx = max(mx, float((dw @ Q_map[nm].T).abs().max().item()))
    return float(f"{mx:.2e}")


def _make_opt_m3ce(mdl: nn.Module, base_lr: float, muon_lr: float, wd: float) -> V32HybridMuonAdamW:
    opt = V32HybridMuonAdamW(mdl, base_lr=base_lr, muon_lr=muon_lr, wd=wd)
    opt.muon_params = [(n, p, 1.0 if "w_hop" in n else sc) for (n, p, sc) in opt.muon_params]
    return opt


def _auroc(pos: List[float], neg: List[float]) -> float:
    if not pos or not neg:
        return 0.5
    wins = sum(1.0 if a > b else (0.5 if a == b else 0.0) for a in pos for b in neg)
    return round(wins / float(len(pos) * len(neg)), 4)


# =============================================================================
# 8. Stage 2 (`Exp 37D-Part1`) — Opus Idea #3 Energy-`F` Reranker Kill Gate
# =============================================================================

@torch.no_grad()
def sample_call_candidates(
    model: nn.Module,
    rows: List[Dict[str, Any]],
    raw_tok: Any,
    tok: CleanRoomTokenizerAdapter,
    device: torch.device,
    n_samples: int,
    temperature: float = 0.80,
    max_new: int = 96,
    max_total_batch: int = 128,
    cas_timeout_s: float = 0.35,
) -> List[Dict[str, Any]]:
    model.eval()
    id_pad = tok.token_to_id("<|pad|>")
    id_end = tok.token_to_id("<END>")
    enc_rows = []
    for r in rows:
        s2k, k2s = {}, {}
        bn = detect_bound_math_names(r["prompt"])
        p_ids = encode_alpha_segment(r["prompt"], raw_tok, s2k, k2s, bn)
        enc_rows.append((r, p_ids, s2k, k2s, bn))

    order = sorted(range(len(rows)), key=lambda i: len(enc_rows[i][1]))
    p_chunk = max(1, int(max_total_batch) // max(1, int(n_samples)))
    out_records: List[Optional[Dict[str, Any]]] = [None] * len(rows)

    for st in range(0, len(order), p_chunk):
        b_idxs = order[st : st + p_chunk]
        p_seqs = [enc_rows[i][1] for i in b_idxs]
        p_aws = [[1.0] * len(s) for s in p_seqs]
        lg0, c0 = _prefill_left_padded(model, p_seqs, p_aws, id_pad, device)
        lg_rep = torch.repeat_interleave(lg0, repeats=n_samples, dim=0)
        c_rep = repeat_batch_o1_cache(c0, n_samples)
        gens, ents = _continue_o1_generate(
            model, lg_rep, c_rep, tok, ("</CALL_SYMPY>",), id_end,
            max_new=max_new, temperature=temperature, top_p=0.92, return_entropy=True,
        )
        for bi, oi in enumerate(b_idxs):
            r, p_ids, s2k, k2s, bn = enc_rows[oi]
            cands = []
            for j in range(n_samples):
                gi = gens[bi * n_samples + j]
                h1_m = ents[bi * n_samples + j]
                can = decode_alpha_to_canonical_ids(gi, tok)
                m = re.search(r"<CALL_SYMPY>\s*(.*?)\s*</CALL_SYMPY>", can, flags=re.DOTALL)
                ok = False
                if m:
                    ev = execute_sympy_cas_call(m.group(1).strip(), timeout_s=cas_timeout_s)
                    if ev["ok"]:
                        ok = sympy_equiv(canonical_to_raw_text(ev["result"], k2s), r["final_expr"], r["symbols"])
                cands.append({"gen_ids": gi, "ok": bool(ok), "h1_mean": h1_m, "can_text": can})
            out_records[oi] = {"row": r, "p_ids": p_ids, "s2k": s2k, "k2s": k2s, "bn": bn, "cands": cands}
    return [x for x in out_records if x is not None]


@torch.no_grad()
def score_candidates_energy_entropy_logp(
    model: O1FailClosedRoleCenteredAlphaB,
    records: List[Dict[str, Any]],
    device: torch.device,
    batch_size: int = 64,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    model.eval()
    is_cuda = (device.type == "cuda")
    old_wy = model.backbone.wy_mode
    model.backbone.wy_mode = "wy_train" if is_cuda else "seq"

    # Flatten valid candidates for batched forward passes (strictly causal -> right-pad safe!)
    per_prompt: List[List[Optional[Dict[str, Any]]]] = [
        [None for _ in rec["cands"]] for rec in records
    ]
    valid_jobs: List[Tuple[int, int, List[int], int, bool]] = []
    for ri, rec in enumerate(records):
        p_ids = rec["p_ids"]
        Lp = len(p_ids)
        for ci, c in enumerate(rec["cands"]):
            seq = p_ids + c["gen_ids"]
            if len(seq) < Lp + 2:
                per_prompt[ri][ci] = {"ok": c["ok"], "neg_F": -1e6, "neg_H1": -1e6, "lp": -1e6}
            else:
                valid_jobs.append((ri, ci, seq, Lp, bool(c["ok"])))

    # Sort by length to minimize padding waste inside each B=64 chunk
    valid_jobs.sort(key=lambda x: len(x[2]))
    for st in range(0, len(valid_jobs), batch_size):
        chunk = valid_jobs[st : st + batch_size]
        Bc = len(chunk)
        max_in = max(len(x[2]) - 1 for x in chunk)
        L_pad = _pad_len_wy(max_in, enabled=is_cuda)
        xt = torch.zeros((Bc, L_pad), device=device, dtype=torch.long)
        yt = torch.zeros((Bc, L_pad), device=device, dtype=torch.long)
        aw = torch.zeros((Bc, L_pad), device=device, dtype=torch.float32)
        for bi, (_ri, _ci, seq, Lp, _ok) in enumerate(chunk):
            Lin = len(seq) - 1
            xt[bi, :Lin] = torch.tensor(seq[:-1], device=device, dtype=torch.long)
            yt[bi, :Lin] = torch.tensor(seq[1:], device=device, dtype=torch.long)
            aw[bi, : min(Lp, Lin)] = 1.0
        out = model(xt, K_top=2, allow_write_mask=aw, return_energy=True)
        lg_all = out["logits"].float()
        fe_all = out["free_energy_block3"].float()
        for bi, (ri, ci, seq, Lp, ok) in enumerate(chunk):
            Lin = len(seq) - 1
            lg = lg_all[bi, Lp - 1 : Lin]
            tgt = yt[bi, Lp - 1 : Lin]
            lp_v = -float(F.cross_entropy(lg, tgt, reduction="mean").item())
            probs = F.softmax(lg, dim=-1)
            h1_v = float(-(probs * torch.log(probs.clamp_min(1e-12))).sum(dim=-1).mean().item())
            fe_v = float(fe_all[bi, Lp - 1 : Lin].mean().item())
            per_prompt[ri][ci] = {"ok": ok, "neg_F": -fe_v, "neg_H1": -h1_v, "lp": lp_v}

    model.backbone.wy_mode = old_wy

    flat_scores: List[Dict[str, Any]] = []
    pos_f, neg_f, pos_h, neg_h, pos_lp, neg_lp = [], [], [], [], [], []
    top1_f = top1_h = top1_lp = oracle_any = 0
    for ri, rec in enumerate(records):
        cand_rows = [x for x in per_prompt[ri] if x is not None]
        for item in cand_rows:
            flat_scores.append(item)
            if item["ok"]:
                pos_f.append(item["neg_F"]); pos_h.append(item["neg_H1"]); pos_lp.append(item["lp"])
            else:
                neg_f.append(item["neg_F"]); neg_h.append(item["neg_H1"]); neg_lp.append(item["lp"])
        if any(x["ok"] for x in cand_rows):
            oracle_any += 1
        top1_f += int(max(cand_rows, key=lambda x: x["neg_F"])["ok"])
        top1_h += int(max(cand_rows, key=lambda x: x["neg_H1"])["ok"])
        top1_lp += int(max(cand_rows, key=lambda x: x["lp"])["ok"])

    n_p = max(1, len(records))
    return flat_scores, {
        "n_prompts": len(records),
        "n_candidates": len(flat_scores),
        "auroc_neg_F": _auroc(pos_f, neg_f),
        "auroc_neg_H1": _auroc(pos_h, neg_h),
        "auroc_logprob": _auroc(pos_lp, neg_lp),
        "best_of_N_top1_F_pct": round(100.0 * top1_f / n_p, 1),
        "best_of_N_top1_H1_pct": round(100.0 * top1_h / n_p, 1),
        "best_of_N_top1_logp_pct": round(100.0 * top1_lp / n_p, 1),
        "oracle_pass_N_pct": round(100.0 * oracle_any / n_p, 1),
    }


def _mutate_wrong_call(call_str: str) -> str:
    if "+" in call_str:
        return call_str.replace("+", "-", 1)
    if "-" in call_str:
        return call_str.replace("-", "+", 1)
    if "*2" in call_str:
        return call_str.replace("*2", "*3", 1)
    return call_str.replace(",", ", 0,", 1) if "," in call_str else call_str + " + 1"


def _step_hybrid_opt(
    opt: V32HybridMuonAdamW,
    scaler: torch.amp.GradScaler,
    mdl: nn.Module,
    bb: nn.Module,
    Q_map: Dict[str, torch.Tensor],
    base_weights: Dict[str, torch.Tensor],
    project_grads: bool = True,
) -> None:
    if scaler.is_enabled():
        scaler.unscale_(opt.adam)
        inv_s = 1.0 / max(float(scaler.get_scale()), 1e-12)
        for _nm, p, _sc in opt.muon_params:
            if p.grad is not None:
                p.grad.mul_(inv_s)
    if project_grads:
        _proj_grads_sc049(bb, Q_map)
    torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
    if scaler.is_enabled():
        scaler.step(opt.adam)
        # Step Muon only when gradients are finite (matching GradScaler semantics!)
        if all(p.grad is None or bool(torch.isfinite(p.grad).all().item()) for _n, p, _s in opt.muon_params):
            old_adam_step = opt.adam.step
            opt.adam.step = lambda *a, **kw: None  # type: ignore[method-assign]
            try:
                opt.step()
            finally:
                opt.adam.step = old_adam_step  # type: ignore[method-assign]
        scaler.update()
    else:
        opt.step()
    _proj_deltas_sc049(bb, base_weights, Q_map)
    clamp_ext_sp(bb, 1.0)


def run_stage2_energy_f_gate(
    arm2_state: Dict[str, torch.Tensor],
    Q_map: Dict[str, torch.Tensor],
    base_weights: Dict[str, torch.Tensor],
    data_bundle: Dict[str, Any],
    tr_ids: np.ndarray,
    raw_tok: Any,
    tok: CleanRoomTokenizerAdapter,
    tok_pure: PureByteLevelBPE,
    device: torch.device,
    amp_ctx: Callable[[], Any],
    scaler: torch.amp.GradScaler,
    wikir6_before: float,
    greedy_combos_dc: float,
    energy_steps: int,
    smoke_test: bool,
    out_dir: str = "",
    resume: bool = False,
) -> Dict[str, Any]:
    partial_p = os.path.join(out_dir, "exp37d_part1_energy_f_partial.json") if out_dir else ""
    if resume and partial_p and os.path.exists(partial_p):
        with open(partial_p, "r", encoding="utf-8") as f:
            cached = json.load(f)
        print(f"  [Stage 2 / Energy-F Gate] Resumed from {partial_p} -> {cached['verdict']}", flush=True)
        return cached

    is_cuda = (device.type == "cuda")
    bb = build_backbone_model(8192, device, smoke_test)
    mdl = O1FailClosedRoleCenteredAlphaB(bb).to(device)
    mdl.load_state_dict(arm2_state, strict=True)
    bb.wy_mode = "wy_train" if is_cuda else "seq"

    eval_prompts = data_bundle["ds_600"]["ood_combos"][: (8 if smoke_test else 200)]
    n_ev_cands = 4 if smoke_test else 16
    n_tr_cands = 4 if smoke_test else 8

    print(f"\n=== [Stage 2 / Exp 37D-Part1] Energy-F Reranker Gate ({len(eval_prompts)}x{n_ev_cands} held-out cands, {energy_steps} contrastive steps) ===", flush=True)
    t_s2 = time.perf_counter()
    tr_recs = sample_call_candidates(mdl, data_bundle["energy_train"], raw_tok, tok, device, n_samples=n_tr_cands, temperature=0.80)
    ev_recs = sample_call_candidates(mdl, eval_prompts, raw_tok, tok, device, n_samples=n_ev_cands, temperature=0.80)
    _, before_stats = score_candidates_energy_entropy_logp(mdl, ev_recs, device, batch_size=64)

    # Build contrastive (p_ids, pos_gen_ids, neg_gen_ids) pairs strictly from disjoint energy_train
    pairs = []
    for rec in tr_recs:
        pos_c = [c["gen_ids"] for c in rec["cands"] if c["ok"] and len(c["gen_ids"]) >= 3]
        neg_c = [c["gen_ids"] for c in rec["cands"] if (not c["ok"]) and len(c["gen_ids"]) >= 3]
        tgt = build_tool_target(rec["row"])
        if not pos_c:
            g_ids = encode_alpha_segment(tgt["prefix_solution"], raw_tok, dict(rec["s2k"]), dict(rec["k2s"]), rec["bn"])
            pos_c = [g_ids]
        if not neg_c:
            bad_pre = tgt["prefix_solution"].replace(tgt["call_str"], _mutate_wrong_call(tgt["call_str"]))
            neg_c = [encode_alpha_segment(bad_pre, raw_tok, dict(rec["s2k"]), dict(rec["k2s"]), rec["bn"])]
        pairs.append((rec["p_ids"], pos_c[0], neg_c[0]))

    raw_beta = nn.Parameter(torch.tensor(0.0, device=device))
    opt = _make_opt_m3ce(mdl, base_lr=0.002, muon_lr=0.006, wd=0.01)
    opt_beta = torch.optim.Adam([raw_beta], lr=0.02)
    rng = np.random.default_rng(37401)
    max_ps = len(tr_ids) - 129
    bs_e = 2 if smoke_test else 8

    mdl.train()
    for step in range(1, energy_steps + 1):
        opt.set_lr_factor(wsd_lr_factor(step - 1, energy_steps, warmup_frac=0.10, quench_start=0.75, min_ratio=0.10))
        opt.zero_grad(set_to_none=True); opt_beta.zero_grad(set_to_none=True)
        if (step % 10) in (3, 6, 9):
            bs = 4 if smoke_test else 16
            starts = rng.integers(0, max_ps, size=bs)
            xb = torch.from_numpy(np.stack([tr_ids[s : s + 128].astype(np.int64) for s in starts])).to(device)
            yb = torch.from_numpy(np.stack([tr_ids[s + 1 : s + 129].astype(np.int64) for s in starts])).to(device)
            with amp_ctx():
                loss = F.cross_entropy(mdl(xb, K_top=1)["logits"].float().reshape(-1, 8192), yb.reshape(-1))
            scaler.scale(loss).backward()
            _step_hybrid_opt(opt, scaler, mdl, bb, Q_map, base_weights, project_grads=False)
            continue

        pick = rng.integers(0, len(pairs), size=bs_e)
        b_pairs = [pairs[int(i)] for i in pick]
        max_p = max(len(p_ids) + len(pos_g) - 1 for p_ids, pos_g, _ in b_pairs)
        max_n = max(len(p_ids) + len(neg_g) - 1 for p_ids, _, neg_g in b_pairs)
        Lp_pad = _pad_len_wy(max_p, enabled=is_cuda)
        Ln_pad = _pad_len_wy(max_n, enabled=is_cuda)

        xp = torch.zeros((bs_e, Lp_pad), device=device, dtype=torch.long)
        yp = torch.zeros((bs_e, Lp_pad), device=device, dtype=torch.long)
        awp = torch.zeros((bs_e, Lp_pad), device=device, dtype=torch.float32)
        xn = torch.zeros((bs_e, Ln_pad), device=device, dtype=torch.long)
        awn = torch.zeros((bs_e, Ln_pad), device=device, dtype=torch.float32)
        meta_p = []
        for bi, (p_ids, pos_g, neg_g) in enumerate(b_pairs):
            Lp = len(p_ids)
            sp_s, sn_s = p_ids + pos_g, p_ids + neg_g
            lp_in, ln_in = len(sp_s) - 1, len(sn_s) - 1
            xp[bi, :lp_in] = torch.tensor(sp_s[:-1], device=device, dtype=torch.long)
            yp[bi, :lp_in] = torch.tensor(sp_s[1:], device=device, dtype=torch.long)
            awp[bi, :Lp] = 1.0
            xn[bi, :ln_in] = torch.tensor(sn_s[:-1], device=device, dtype=torch.long)
            awn[bi, :Lp] = 1.0
            meta_p.append((Lp, lp_in, ln_in))

        with amp_ctx():
            op = mdl(xp, K_top=2, allow_write_mask=awp, return_energy=True)
            on = mdl(xn, K_top=2, allow_write_mask=awn, return_energy=True)
            beta_e = F.softplus(raw_beta).clamp(0.05, 5.0)
            loss_acc = torch.tensor(0.0, device=device, dtype=torch.float32)
            for bi, (Lp, lp_in, ln_in) in enumerate(meta_p):
                fp_i = op["free_energy_block3"][bi, Lp - 1 : lp_in].mean()
                fn_i = on["free_energy_block3"][bi, Lp - 1 : ln_in].mean()
                ce_i = F.cross_entropy(op["logits"][bi, Lp - 1 : lp_in].float(), yp[bi, Lp - 1 : lp_in])
                loss_acc = loss_acc + (F.softplus(beta_e * (fp_i - fn_i) + 0.5) + 0.5 * ce_i)
            loss = loss_acc / float(bs_e)
        scaler.scale(loss).backward()
        if scaler.is_enabled() and raw_beta.grad is not None:
            raw_beta.grad.mul_(1.0 / max(float(scaler.get_scale()), 1e-12))
        _step_hybrid_opt(opt, scaler, mdl, bb, Q_map, base_weights, project_grads=True)
        if raw_beta.grad is None or bool(torch.isfinite(raw_beta.grad).all().item()):
            opt_beta.step()

    _, after_stats = score_candidates_energy_entropy_logp(mdl, ev_recs, device, batch_size=64)
    wiki_after = eval_wikir6_bpb(mdl, tok_pure, device, T_seq=256)
    sc_drift = _max_sc049_drift(bb, base_weights, Q_map)
    pass_bars = {
        "auroc_F_ge_075": after_stats["auroc_neg_F"] >= 0.75,
        "auroc_F_beats_H1_by_005": after_stats["auroc_neg_F"] >= after_stats["auroc_neg_H1"] + 0.05,
        "top1_F_beats_greedy_by_10": after_stats["best_of_N_top1_F_pct"] >= greedy_combos_dc + 10.0,
    }
    verdict = "PASS_KEEP_TIED_HOPFIELD" if all(pass_bars.values()) else "KILL_ENERGY_F_STANDARDIZE_ON_M3C"
    s2_wall = round(time.perf_counter() - t_s2, 1)
    print(
        f"  [Energy-F Gate ({s2_wall}s)] Untrained AUROC(F)={before_stats['auroc_neg_F']:.4f} -> Trained AUROC(F)={after_stats['auroc_neg_F']:.4f} "
        f"vs H1={after_stats['auroc_neg_H1']:.4f} | Top1 F={after_stats['best_of_N_top1_F_pct']:.1f}% "
        f"(greedy={greedy_combos_dc:.1f}%, oracle={after_stats['oracle_pass_N_pct']:.1f}%) -> {verdict}",
        flush=True,
    )
    res_s2 = {
        "before_training": before_stats,
        "after_training": after_stats,
        "greedy_ood_combos_dc_pct": greedy_combos_dc,
        "wikir6_after": wiki_after,
        "wikir6_drift": round(wiki_after - wikir6_before, 4),
        "sc049_max_drift": sc_drift,
        "wall_clock_s": s2_wall,
        "pass_bars": pass_bars,
        "verdict": verdict,
    }
    if partial_p:
        with open(partial_p, "w", encoding="utf-8") as f:
            json.dump(res_s2, f, indent=2)
    return res_s2


# =============================================================================
# 9. Stage 3 (`Exp 37D-Part2`) — 3-Round Wake–Sleep `STaR` vs `Repair + Plan`
# =============================================================================

@torch.no_grad()
def _collect_wake_data_arm(
    mdl: O1FailClosedRoleCenteredAlphaB,
    wake_rows: List[Dict[str, Any]],
    raw_tok: Any,
    tok: CleanRoomTokenizerAdapter,
    device: torch.device,
    use_repair_plan: bool,
    prompt_chunk: int = 32,
    cas_timeout_s: float = 0.35,
) -> Tuple[List[Tuple[List[int], List[int], List[int]]], List[Tuple[List[int], List[int], List[int], List[int]]], Dict[str, Any]]:
    """Collect strictly matched step-samples (`8` step-samples per 2-step wake prompt, `4` per 1-step!) with ZERO B=1 loops."""
    mdl.eval()
    id_pad = tok.token_to_id("<|pad|>")
    id_end = tok.token_to_id("<END>")

    enc_rows = []
    for r in wake_rows:
        s2k, k2s = {}, {}
        bn = detect_bound_math_names(r["prompt"])
        p_ids = encode_alpha_segment(r["prompt"], raw_tok, s2k, k2s, bn)
        enc_rows.append((r, p_ids, k2s))

    idx_1 = sorted([i for i, r in enumerate(wake_rows) if not bool(r.get("is_2step", False))], key=lambda i: len(enc_rows[i][1]))
    idx_2 = sorted([i for i, r in enumerate(wake_rows) if bool(r.get("is_2step", False))], key=lambda i: len(enc_rows[i][1]))

    solved_flags = [False] * len(wake_rows)
    whole_by_idx: Dict[int, Tuple[List[int], List[int], List[int]]] = {}
    plan_by_idx: Dict[int, Tuple[List[int], List[int], List[int], List[int]]] = {}
    n_repaired = 0

    def _pack_verified(p_ids: List[int], seq_full: List[int], sol_m: List[int]) -> Tuple[List[int], List[int], List[int]]:
        pr_m = [1 if i < len(p_ids) else 0 for i in range(len(seq_full))]
        return (seq_full[:384], sol_m[:384], pr_m[:384])

    # 1. Batched 1-step wake rollouts (`prompt_chunk * 4` up to 128)
    for st in range(0, len(idx_1), prompt_chunk):
        b_idxs = idx_1[st : st + prompt_chunk]
        p_seqs = [enc_rows[i][1] for i in b_idxs]
        p_aws = [[1.0] * len(s) for s in p_seqs]
        lg0, c0 = _prefill_left_padded(mdl, p_seqs, p_aws, id_pad, device)
        lg_rep = torch.repeat_interleave(lg0, repeats=4, dim=0)
        c_rep = repeat_batch_o1_cache(c0, 4)
        g1s, _ = _continue_o1_generate(mdl, lg_rep, c_rep, tok, ("</CALL_SYMPY>",), id_end, max_new=96, temperature=0.75)
        for bi, oi in enumerate(b_idxs):
            r, p_ids, k2s = enc_rows[oi]
            for j in range(4):
                gi = g1s[bi * 4 + j]
                can = decode_alpha_to_canonical_ids(gi, tok)
                m = re.search(r"<CALL_SYMPY>\s*(.*?)\s*</CALL_SYMPY>", can, flags=re.DOTALL)
                if not m:
                    continue
                ev = execute_sympy_cas_call(m.group(1).strip(), timeout_s=cas_timeout_s)
                if ev["ok"] and sympy_equiv(canonical_to_raw_text(ev["result"], k2s), r["final_expr"], r["symbols"]):
                    r_ids = encode_canonical_text_to_alpha_ids(f"<RES_SYMPY> {ev['result']} </RES_SYMPY>", raw_tok)
                    f_ids = encode_canonical_text_to_alpha_ids(f"<FINAL> {ev['result']} </FINAL><END>", raw_tok)
                    hit_seq = p_ids + gi + r_ids + f_ids
                    hit_sm = [0] * len(p_ids) + [1] * len(gi) + [0] * len(r_ids) + [1] * len(f_ids)
                    whole_by_idx[oi] = _pack_verified(p_ids, hit_seq, hit_sm)
                    solved_flags[oi] = True
                    break

    # 2. Batched 2-step wake rollouts (`Arm S1`: 4*2=8; `Arm S2`: 2*2 + 4 repair=8)
    n_init = 2 if use_repair_plan else 4
    for st in range(0, len(idx_2), prompt_chunk):
        b_idxs = idx_2[st : st + prompt_chunk]
        p_seqs = [enc_rows[i][1] for i in b_idxs]
        p_aws = [[1.0] * len(s) for s in p_seqs]
        lg0, c0 = _prefill_left_padded(mdl, p_seqs, p_aws, id_pad, device)
        lg_rep = torch.repeat_interleave(lg0, repeats=n_init, dim=0)
        c_rep = repeat_batch_o1_cache(c0, n_init)
        g1s, _ = _continue_o1_generate(mdl, lg_rep, c_rep, tok, ("</CALL_SYMPY>",), id_end, max_new=96, temperature=0.75)

        s1_ok_items: List[Tuple[int, int, int, List[int], List[int]]] = []  # (flat_i, oi, j, g1_ids, r1_ids)
        for bi, oi in enumerate(b_idxs):
            for j in range(n_init):
                fi = bi * n_init + j
                c1_can = decode_alpha_to_canonical_ids(g1s[fi], tok)
                m1 = re.search(r"<CALL_SYMPY>\s*(.*?)\s*</CALL_SYMPY>", c1_can, flags=re.DOTALL)
                if not m1:
                    continue
                ev1 = execute_sympy_cas_call(m1.group(1).strip(), timeout_s=cas_timeout_s)
                if ev1["ok"]:
                    r1_ids = encode_canonical_text_to_alpha_ids(f"<RES_SYMPY> {ev1['result']} </RES_SYMPY>", raw_tok)
                    s1_ok_items.append((fi, oi, j, g1s[fi], r1_ids))

        if not s1_ok_items:
            continue

        c_s2 = subset_o1_cache(c_rep, [x[0] for x in s1_ok_items])
        lg_r1 = _step_left_padded_into_cache(mdl, c_s2, [x[4] for x in s1_ok_items], id_pad, device)
        c_after_s1 = clone_o1_cache(c_s2) if use_repair_plan else None
        g2s, _ = _continue_o1_generate(mdl, lg_r1, c_s2, tok, ("</CALL_SYMPY>",), id_end, max_new=96, temperature=0.75)

        first_good_s1: Dict[int, Tuple[int, List[int], List[int], List[int]]] = {}  # oi -> (sub_i, g1, r1_ids, failed_g2)
        for sub_i, (_fi, oi, _j, g1_ids, r1_ids) in enumerate(s1_ok_items):
            if solved_flags[oi]:
                continue
            r, p_ids, k2s = enc_rows[oi]
            g2_ids = g2s[sub_i]
            c2_can = decode_alpha_to_canonical_ids(g2_ids, tok)
            m2 = re.search(r"<CALL_SYMPY>\s*(.*?)\s*</CALL_SYMPY>", c2_can, flags=re.DOTALL)
            ok2 = False
            if m2:
                ev2 = execute_sympy_cas_call(m2.group(1).strip(), timeout_s=cas_timeout_s)
                if ev2["ok"] and sympy_equiv(canonical_to_raw_text(ev2["result"], k2s), r["final_expr"], r["symbols"]):
                    ok2 = True
                    r2_ids = encode_canonical_text_to_alpha_ids(f"<RES_SYMPY> {ev2['result']} </RES_SYMPY>", raw_tok)
                    f_ids = encode_canonical_text_to_alpha_ids(f"<FINAL> {ev2['result']} </FINAL><END>", raw_tok)
                    hit_seq = p_ids + g1_ids + r1_ids + g2_ids + r2_ids + f_ids
                    hit_sm = [0] * len(p_ids) + [1] * len(g1_ids) + [0] * len(r1_ids) + [1] * len(g2_ids) + [0] * len(r2_ids) + [1] * len(f_ids)
                    whole_by_idx[oi] = _pack_verified(p_ids, hit_seq, hit_sm)
                    solved_flags[oi] = True
            if (not ok2) and use_repair_plan and (oi not in first_good_s1):
                first_good_s1[oi] = (sub_i, g1_ids, r1_ids, g2_ids)

        if use_repair_plan and c_after_s1 is not None:
            rep_ois = [oi for oi in b_idxs if (not solved_flags[oi]) and (oi in first_good_s1)]
            if rep_ois:
                sub_indices = [first_good_s1[oi][0] for oi in rep_ois]
                c_rep0 = subset_o1_cache(c_after_s1, sub_indices)
                lg_rep0 = lg_r1[sub_indices]
                c_rep4 = repeat_batch_o1_cache(c_rep0, 4)
                lg_rep4 = torch.repeat_interleave(lg_rep0, repeats=4, dim=0)
                g2_reps, _ = _continue_o1_generate(mdl, lg_rep4, c_rep4, tok, ("</CALL_SYMPY>",), id_end, max_new=96, temperature=0.85)
                for ri, oi in enumerate(rep_ois):
                    r, p_ids, k2s = enc_rows[oi]
                    _si, g1_ok, r1_ids, failed_c2 = first_good_s1[oi]
                    for k in range(4):
                        g2r = g2_reps[ri * 4 + k]
                        c2_can = decode_alpha_to_canonical_ids(g2r, tok)
                        m2 = re.search(r"<CALL_SYMPY>\s*(.*?)\s*</CALL_SYMPY>", c2_can, flags=re.DOTALL)
                        if not m2:
                            continue
                        ev2 = execute_sympy_cas_call(m2.group(1).strip(), timeout_s=cas_timeout_s)
                        if ev2["ok"] and sympy_equiv(canonical_to_raw_text(ev2["result"], k2s), r["final_expr"], r["symbols"]):
                            n_repaired += 1
                            r2_ids = encode_canonical_text_to_alpha_ids(f"<RES_SYMPY> {ev2['result']} </RES_SYMPY>", raw_tok)
                            f_ids = encode_canonical_text_to_alpha_ids(f"<FINAL> {ev2['result']} </FINAL><END>", raw_tok)
                            hit_seq = p_ids + g1_ok + r1_ids + g2r + r2_ids + f_ids
                            hit_sm = [0] * len(p_ids) + [1] * len(g1_ok) + [0] * len(r1_ids) + [1] * len(g2r) + [0] * len(r2_ids) + [1] * len(f_ids)
                            whole_by_idx[oi] = _pack_verified(p_ids, hit_seq, hit_sm)
                            solved_flags[oi] = True
                            if failed_c2 and len(failed_c2) >= 3:
                                pre_p = p_ids + g1_ok + r1_ids
                                pr_m = [1 if i < len(p_ids) else 0 for i in range(len(pre_p))]
                                plan_by_idx[oi] = (pre_p, pr_m, g2r, failed_c2)
                            break

    whole_enc = [whole_by_idx[i] for i in sorted(whole_by_idx.keys())]
    plan_pairs = [plan_by_idx[i] for i in sorted(plan_by_idx.keys())]
    return whole_enc, plan_pairs, {"solved_flags": solved_flags, "n_verified": len(whole_enc), "n_repaired": n_repaired, "n_plan_pairs": len(plan_pairs)}


def _sleep_consolidate(
    mdl: O1FailClosedRoleCenteredAlphaB,
    Q_map: Dict[str, torch.Tensor],
    base_weights: Dict[str, torch.Tensor],
    wake_enc: List[Tuple[List[int], List[int], List[int]]],
    plan_pairs: List[Tuple[List[int], List[int], List[int], List[int]]],
    anchor_enc: List[Tuple[List[int], List[int], List[int]]],
    tr_ids: np.ndarray,
    device: torch.device,
    amp_ctx: Callable[[], Any],
    scaler: torch.amp.GradScaler,
    steps: int,
    seed: int,
    smoke_test: bool,
) -> float:
    bb = mdl.backbone
    is_cuda = (device.type == "cuda")
    opt = _make_opt_m3ce(mdl, base_lr=0.003, muon_lr=0.009, wd=0.015)
    rng = np.random.default_rng(seed)
    max_ps = len(tr_ids) - 129
    bs = 4 if smoke_test else 16
    mdl.train()
    for step in range(1, steps + 1):
        opt.set_lr_factor(wsd_lr_factor(step - 1, steps, warmup_frac=0.08, quench_start=0.75, min_ratio=0.05))
        opt.zero_grad(set_to_none=True)
        mod10 = step % 10
        if mod10 in (3, 6, 9):
            starts = rng.integers(0, max_ps, size=bs)
            xb = torch.from_numpy(np.stack([tr_ids[s : s + 128].astype(np.int64) for s in starts])).to(device)
            yb = torch.from_numpy(np.stack([tr_ids[s + 1 : s + 129].astype(np.int64) for s in starts])).to(device)
            with amp_ctx():
                loss = F.cross_entropy(mdl(xb, K_top=1)["logits"].float().reshape(-1, 8192), yb.reshape(-1))
        elif plan_pairs and mod10 == 5:
            pre_p, pr_m, c_pos, c_neg = plan_pairs[int(rng.integers(0, len(plan_pairs)))]
            Lp = len(pre_p)
            sp_s, sn_s = pre_p + c_pos, pre_p + c_neg
            lp_in, ln_in = len(sp_s) - 1, len(sn_s) - 1
            Lp_pad = _pad_len_wy(lp_in, enabled=is_cuda)
            Ln_pad = _pad_len_wy(ln_in, enabled=is_cuda)
            xp = torch.zeros((1, Lp_pad), device=device, dtype=torch.long)
            yp = torch.zeros((Lp_pad,), device=device, dtype=torch.long)
            awp = torch.zeros((1, Lp_pad), device=device, dtype=torch.float32)
            xp[0, :lp_in] = torch.tensor(sp_s[:-1], device=device, dtype=torch.long)
            yp[:lp_in] = torch.tensor(sp_s[1:], device=device, dtype=torch.long)
            awp[0, : len(pr_m)] = torch.tensor(pr_m, device=device, dtype=torch.float32)
            xn = torch.zeros((1, Ln_pad), device=device, dtype=torch.long)
            yn = torch.zeros((Ln_pad,), device=device, dtype=torch.long)
            awn = torch.zeros((1, Ln_pad), device=device, dtype=torch.float32)
            xn[0, :ln_in] = torch.tensor(sn_s[:-1], device=device, dtype=torch.long)
            yn[:ln_in] = torch.tensor(sn_s[1:], device=device, dtype=torch.long)
            awn[0, : len(pr_m)] = torch.tensor(pr_m, device=device, dtype=torch.float32)
            with amp_ctx():
                lp_pos = -F.cross_entropy(mdl(xp, allow_write_mask=awp)["logits"][0, Lp - 1 : lp_in].float(), yp[Lp - 1 : lp_in])
                lp_neg = -F.cross_entropy(mdl(xn, allow_write_mask=awn)["logits"][0, Lp - 1 : ln_in].float(), yn[Lp - 1 : ln_in])
                loss = -lp_pos + 0.5 * F.relu(0.20 - (lp_pos - lp_neg))
        else:
            pool = anchor_enc if ((mod10 in (1, 7)) or (not wake_enc)) else wake_enc
            idxs = rng.integers(0, len(pool), size=bs)
            b_seqs = [permute_alpha_onthefly(pool[int(i)][0], rng) for i in idxs]
            b_msks = [pool[int(i)][1] for i in idxs]
            b_prs = [pool[int(i)][2] for i in idxs]
            Lmax = max(len(s) for s in b_seqs)
            L_pad = _pad_len_wy(Lmax - 1, enabled=is_cuda)
            xb = torch.zeros((bs, L_pad), dtype=torch.long, device=device)
            yb = torch.full((bs, L_pad), -100, dtype=torch.long, device=device)
            aw = torch.zeros((bs, L_pad), dtype=torch.float32, device=device)
            for bi, (seq, sm, pm) in enumerate(zip(b_seqs, b_msks, b_prs)):
                L = len(seq) - 1
                xb[bi, :L] = torch.tensor(seq[:-1], dtype=torch.long, device=device)
                tgt = torch.tensor(seq[1:], dtype=torch.long, device=device)
                yb[bi, :L] = torch.where(torch.tensor(sm[1:], dtype=torch.bool, device=device), tgt, torch.full_like(tgt, -100))
                aw[bi, :L] = torch.tensor(pm[:-1], dtype=torch.float32, device=device)
            with amp_ctx():
                out = mdl(xb, K_top=1, allow_write_mask=aw)
                loss = F.cross_entropy(out["logits"].float().reshape(-1, 8192), yb.reshape(-1), ignore_index=-100) + out["role_orth_pen"]
        scaler.scale(loss).backward()
        _step_hybrid_opt(opt, scaler, mdl, bb, Q_map, base_weights, project_grads=(mod10 not in (3, 6, 9)))
    return _max_sc049_drift(bb, base_weights, Q_map)


def run_stage3_star_comparison(
    arm2_state: Dict[str, torch.Tensor],
    Q_map: Dict[str, torch.Tensor],
    base_weights: Dict[str, torch.Tensor],
    data_bundle: Dict[str, Any],
    anchor_enc: List[Tuple[List[int], List[int], List[int]]],
    tr_ids: np.ndarray,
    raw_tok: Any,
    tok: CleanRoomTokenizerAdapter,
    tok_pure: PureByteLevelBPE,
    device: torch.device,
    amp_ctx: Callable[[], Any],
    scaler: torch.amp.GradScaler,
    wikir6_before: float,
    star_rounds: int,
    steps_per_round: int,
    smoke_test: bool,
    r0_shared_metrics: Optional[Dict[str, Any]] = None,
    ckpt_dir: str = "",
    resume: bool = False,
) -> Dict[str, Any]:
    print(f"\n=== [Stage 3 / Exp 37D-Part2] {star_rounds}-Round Wake-Sleep: Plain STaR vs STaR + CAS Repair + Plan ===", flush=True)
    eval_2 = data_bundle["eval_2step_ood"]
    eval_1c = data_bundle["ds_600"]["ood_combos"]
    eval_1s = data_bundle["ds_600"]["ood_symbols"]
    is_cuda = (device.type == "cuda")
    prog_p = os.path.join(ckpt_dir, "stage3_progress.pt") if ckpt_dir else ""

    prog: Dict[str, Any] = {}
    if resume and prog_p and os.path.exists(prog_p):
        prog = torch.load(prog_p, map_location="cpu", weights_only=False)
        print(f"  [Stage 3] Loaded per-round progress checkpoint ({prog_p}): keys={sorted(prog.keys())}", flush=True)

    # Compute Round-0 baseline ONCE and share across both arms (reusing Stage 1 Arm-2 1-step scores if provided!)
    if "r0_hist" in prog:
        r0_hist = prog["r0_hist"]
    else:
        bb0 = build_backbone_model(8192, device, smoke_test)
        mdl0 = O1FailClosedRoleCenteredAlphaB(bb0).to(device)
        mdl0.load_state_dict(arm2_state, strict=True)
        bb0.wy_mode = "wy_train" if is_cuda else "seq"
        e2_0 = evaluate_alpha_canonical_split(mdl0, eval_2, raw_tok, tok, device, batch_size=128, eval_neural_final=False)
        if r0_shared_metrics is not None:
            oc_dc = float(r0_shared_metrics["ood_combos_dc"])
            os_dc = float(r0_shared_metrics["ood_sym_dc"])
            w0 = float(r0_shared_metrics["wikir6"])
        else:
            ec_0 = evaluate_alpha_canonical_split(mdl0, eval_1c, raw_tok, tok, device, batch_size=128, eval_neural_final=False)
            es_0 = evaluate_alpha_canonical_split(mdl0, eval_1s, raw_tok, tok, device, batch_size=128, eval_neural_final=False)
            oc_dc = float(ec_0["direct_commit_e2e_acc"])
            os_dc = float(es_0["direct_commit_e2e_acc"])
            w0 = eval_wikir6_bpb(mdl0, tok_pure, device, 256)
        r0_hist = {
            "round": 0, "eval_2step_dc": e2_0["direct_commit_e2e_acc"],
            "ood_combos_dc": oc_dc, "ood_sym_dc": os_dc,
            "wikir6": w0, "wikir6_drift": round(w0 - wikir6_before, 4),
        }
        prog["r0_hist"] = r0_hist
        if prog_p:
            torch.save(prog, prog_p)
        del mdl0, bb0
        if is_cuda:
            torch.cuda.empty_cache()

    results: Dict[str, Any] = prog.setdefault("results", {})
    s1_zero_solved_union: List[List[bool]] = prog.setdefault("s1_zero_solved_union", [])
    s2_solved_union: List[List[bool]] = prog.setdefault("s2_solved_union", [])
    arms_state: Dict[str, Any] = prog.setdefault("arms_state", {})

    for arm_name, use_rp in (("arm_s1_plain_star", False), ("arm_s2_star_repair_plan", True)):
        st_a = arms_state.get(arm_name)
        if st_a is not None and len(st_a.get("hist", [])) >= star_rounds + 1:
            results[arm_name] = st_a["hist"]
            print(f"  [{arm_name}] Resumed completed arm from {prog_p} (R{star_rounds} 2step_DC={st_a['hist'][-1]['eval_2step_dc']:.1f}%)", flush=True)
            continue

        bb = build_backbone_model(8192, device, smoke_test)
        mdl = O1FailClosedRoleCenteredAlphaB(bb).to(device)
        bb.wy_mode = "wy_train" if is_cuda else "seq"

        if st_a is not None and len(st_a.get("hist", [])) >= 1:
            hist = list(st_a["hist"])
            cum_wake = list(st_a["cum_wake"])
            cum_plan = list(st_a["cum_plan"])
            start_rd = len(hist) - 1
            mdl.load_state_dict(st_a["state_dict"], strict=True)
            print(f"  [{arm_name}] Resumed from R{start_rd} (2step_DC={hist[-1]['eval_2step_dc']:.1f}%)", flush=True)
        else:
            mdl.load_state_dict(arm2_state, strict=True)
            hist = [dict(r0_hist)]
            cum_wake = []
            cum_plan = []
            start_rd = 0
            print(f"  [{arm_name} R0] 2step_DC={r0_hist['eval_2step_dc']:.1f}% | 1step_combos_DC={r0_hist['ood_combos_dc']:.1f}% | WikiR6={r0_hist['wikir6']:.4f}", flush=True)

        for rd in range(start_rd, star_rounds):
            t_rd = time.perf_counter()
            w_rows = data_bundle["wake_rounds"][rd % len(data_bundle["wake_rounds"])]
            w_enc, p_pairs, w_stat = _collect_wake_data_arm(mdl, w_rows, raw_tok, tok, device, use_repair_plan=use_rp)
            if not use_rp:
                s1_zero_solved_union.append(w_stat["solved_flags"])
            else:
                s2_solved_union.append(w_stat["solved_flags"])
            cum_wake.extend(w_enc)
            cum_plan.extend(p_pairs)
            if smoke_test and use_rp and (not cum_plan) and anchor_enc:
                a_seq, _a_sm, a_pm = anchor_enc[0]
                if len(a_seq) >= 12:
                    cut = max(4, len(a_seq) // 2)
                    c_pos = a_seq[cut : cut + 4]
                    c_neg = list(reversed(c_pos))
                    if len(c_pos) >= 3 and len(c_neg) >= 3:
                        cum_plan.append((a_seq[:cut], a_pm[:cut], c_pos, c_neg))
            sc_d = _sleep_consolidate(mdl, Q_map, base_weights, cum_wake, cum_plan, anchor_enc, tr_ids, device, amp_ctx, scaler, steps_per_round, 37500 + rd * 17 + int(use_rp) * 999, smoke_test)
            e2 = evaluate_alpha_canonical_split(mdl, eval_2, raw_tok, tok, device, batch_size=128, eval_neural_final=False)
            ec = evaluate_alpha_canonical_split(mdl, eval_1c, raw_tok, tok, device, batch_size=128, eval_neural_final=False)
            es = evaluate_alpha_canonical_split(mdl, eval_1s, raw_tok, tok, device, batch_size=128, eval_neural_final=False)
            wk = eval_wikir6_bpb(mdl, tok_pure, device, 256)
            rd_s = round(time.perf_counter() - t_rd, 1)
            hist.append({
                "round": rd + 1, "n_verified": w_stat["n_verified"], "n_repaired": w_stat["n_repaired"],
                "n_plan_pairs": w_stat["n_plan_pairs"], "eval_2step_dc": e2["direct_commit_e2e_acc"],
                "ood_combos_dc": ec["direct_commit_e2e_acc"], "ood_sym_dc": es["direct_commit_e2e_acc"],
                "wikir6": wk, "wikir6_drift": round(wk - wikir6_before, 4), "sc049_max_drift": sc_d,
                "round_wall_s": rd_s,
            })
            print(f"  [{arm_name} R{rd+1} ({rd_s}s)] ver={w_stat['n_verified']} rep={w_stat['n_repaired']} plan={w_stat['n_plan_pairs']} | 2step_DC={e2['direct_commit_e2e_acc']:.1f}% | 1step_combos_DC={ec['direct_commit_e2e_acc']:.1f}% | WikiR6={wk:.4f} (SC049={sc_d:.2e})", flush=True)
            arms_state[arm_name] = {
                "hist": hist, "cum_wake": cum_wake, "cum_plan": cum_plan,
                "state_dict": {k: v.detach().cpu() for k, v in mdl.state_dict().items()},
            }
            results[arm_name] = hist
            if prog_p:
                torch.save(prog, prog_p)
        del mdl, bb
        if is_cuda:
            torch.cuda.empty_cache()

    s1_zero_tot = 0
    s2_rescued = 0
    for f1, f2 in zip(s1_zero_solved_union, s2_solved_union):
        for a, b in zip(f1, f2):
            if not a:
                s1_zero_tot += 1
                if b:
                    s2_rescued += 1
    rescue_pct = round(100.0 * s2_rescued / max(1, s1_zero_tot), 1)
    s1_f, s2_f = results["arm_s1_plain_star"][-1], results["arm_s2_star_repair_plan"][-1]
    s2_r0 = results["arm_s2_star_repair_plan"][0]
    pass_bars = {
        "s2_2step_gain_ge_15_pts": (s2_f["eval_2step_dc"] - s2_r0["eval_2step_dc"]) >= 15.0,
        "s2_beats_s1_by_5_pts": (s2_f["eval_2step_dc"] - s1_f["eval_2step_dc"]) >= 5.0,
        "rescue_on_s1_zero_ge_10_pct": rescue_pct >= 10.0,
        "s2_wikir6_drift_le_002": s2_f["wikir6_drift"] <= 0.02,
    }
    return {
        "arms": results,
        "s1_zero_hit_count": s1_zero_tot,
        "s2_rescued_on_s1_zero": s2_rescued,
        "rescue_rate_on_arm_s1_zero_hit_pct": rescue_pct,
        "pass_bars": pass_bars,
    }


# =============================================================================
# 10. Main Orchestrator (Crash-Safe `--resume`, `3/3` Valid Schema v2.0 Receipts!)
# =============================================================================

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--base-ckpt", type=str, default="")
    ap.add_argument("--out-dir", type=str, default=os.path.join(_REPO_ROOT, "results", "colab", "round15_1d"))
    ap.add_argument("--ckpt-dir", type=str, default="/tmp/spinor_r15_1d_ckpts")
    ap.add_argument("--data-dir", type=str, default="/tmp/spinor_r15_1d_data")
    ap.add_argument("--base-steps", type=int, default=600)
    ap.add_argument("--c-steps", type=int, default=2000)
    ap.add_argument("--energy-steps", type=int, default=400)
    ap.add_argument("--star-rounds", type=int, default=3)
    ap.add_argument("--star-steps-per-round", type=int, default=350)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.smoke_test:
        args.base_steps = 4
        args.c_steps = 8
        args.energy_steps = 6
        args.star_rounds = 2
        args.star_steps_per_round = 5

    t_all = time.perf_counter()
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.ckpt_dir, exist_ok=True)
    os.makedirs(args.data_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_ctx, scaler, is_t4, is_sm80_plus = get_amp_ctx_and_scaler(device)
    dev_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU (smoke-test)"
    print(f"=== Round 15.1d Combined Colab Runner on {dev_name} (smoke={args.smoke_test}, T4_fp16={is_t4}) ===", flush=True)

    tok_path = os.path.join(_REPO_ROOT, "results", "gpu", "round6", "bpe_8192_tokenizer.json")
    raw_tok = _load_raw_tok_safe(tok_path)
    tok = CleanRoomTokenizerAdapter(tok_path)
    tok_pure = PureByteLevelBPE(tok_path)

    # -------------------------------------------------------------------------
    # STAGE 0: Corpus + Datasets + Base M3c-E + Mandatory O(1) Parity + SC-049
    # -------------------------------------------------------------------------
    meta = build_or_load_colab_3domain_corpus(os.path.join(args.data_dir, "corpus"), tok_path, smoke_test=args.smoke_test)
    tr_ids = np.memmap(os.path.join(args.data_dir, "corpus", "train_mixed_ids.bin"), dtype=np.uint16, mode="r")

    def _mk_val(fn: str, bpt: float):
        arr = np.memmap(os.path.join(args.data_dir, "corpus", fn), dtype=np.uint16, mode="r")
        nw = 2 if args.smoke_test else 16
        Tv = 64 if args.smoke_test else 256
        xs, ys = [], []
        step_v = max(1, (len(arr) - Tv - 1) // nw)
        for i in range(nw):
            s = min(i * step_v, len(arr) - Tv - 1)
            xs.append(arr[s : s + Tv].astype(np.int64))
            ys.append(arr[s + 1 : s + Tv + 1].astype(np.int64))
        return (torch.from_numpy(np.stack(xs)).to(device), torch.from_numpy(np.stack(ys)).to(device), float(bpt))

    val_sets = {
        "wiki": _mk_val("val_wiki_ids.bin", meta["wiki"]["val_bpt"]),
        "code": _mk_val("val_code_ids.bin", meta["code"]["val_bpt"]),
        "math": _mk_val("val_math_ids.bin", meta["math"]["val_bpt"]),
    }

    data_bundle = build_all_datasets(args.data_dir, raw_tok, smoke_test=args.smoke_test, seed=3730)
    canon_audit = verify_canonical_sympy_equivariance_precheck(
        data_bundle["ds_600"], raw_tok, tok, n_renamings=(20 if args.smoke_test else 500)
    )
    print(f"[Precheck] Dataset audit={data_bundle['audit']} | Canonical-ID renaming={canon_audit}", flush=True)

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    bb_base = build_backbone_model(8192, device, args.smoke_test)
    base_ckpt_file = args.base_ckpt if (args.base_ckpt and os.path.exists(args.base_ckpt)) else os.path.join(args.ckpt_dir, "m3ce_base_s42.pt")
    if os.path.exists(base_ckpt_file) and (args.resume or args.base_ckpt):
        sd_obj = torch.load(base_ckpt_file, map_location="cpu", weights_only=True)
        bb_base.load_state_dict(sd_obj.get("state_dict", sd_obj), strict=True)
        print(f"[Stage 0] Loaded base checkpoint strict=True from {base_ckpt_file}", flush=True)
    else:
        opt_b = _make_opt_m3ce(bb_base, base_lr=0.020, muon_lr=0.032, wd=0.05)
        swa_b = SWAAccumulator()
        rng_b = np.random.default_rng(args.seed + 2000)
        Bb, Tb = (4, 64) if args.smoke_test else (16, 256)
        max_sb = len(tr_ids) - Tb - 1
        lyap_pool = [torch.tensor(tr_ids[i * 256 : i * 256 + 48].astype(np.int64), device=device).unsqueeze(0) for i in range(6)]
        bb_base.train()
        for step in range(args.base_steps):
            opt_b.set_lr_factor(wsd_lr_factor(step, args.base_steps, warmup_frac=0.08, quench_start=0.75, min_ratio=0.05))
            st_i = rng_b.integers(0, max_sb, size=Bb)
            xb = torch.from_numpy(np.stack([tr_ids[s : s + Tb].astype(np.int64) for s in st_i])).to(device)
            yb = torch.from_numpy(np.stack([tr_ids[s + 1 : s + Tb + 1].astype(np.int64) for s in st_i])).to(device)
            opt_b.zero_grad(set_to_none=True)
            with amp_ctx():
                kt = 2 if (step >= args.base_steps // 2 and step % 2 == 1) else 1
                o = bb_base(xb, K_top=kt, return_ticks_m=(kt >= 2))
                loss = F.cross_entropy(o["logits"].float().reshape(-1, 8192), yb.reshape(-1))
                if kt >= 2:
                    lg1 = bb_base._readout_from_m(o["ticks_m"][0]).float()
                    loss = loss + 0.25 * F.cross_entropy(lg1.reshape(-1, 8192), yb.reshape(-1)) + 0.25 * (o["ticks_m"][1].float() - o["ticks_m"][0].float().detach()).pow(2).mean()
            scaler.scale(loss).backward()
            if not args.smoke_test and step >= 40 and step % 10 == 0:
                ly4 = compute_diff_all4_lyap(bb_base, lyap_pool[(step // 10) % len(lyap_pool)], amp_ctx, eps=0.05)
                h_l = 0.35 * F.relu(ly4 + 0.03)
                if h_l.requires_grad and float(h_l.item()) > 0.0:
                    scaler.scale(h_l).backward()
            _step_hybrid_opt(opt_b, scaler, bb_base, bb_base, {}, {}, project_grads=False)
            if step >= int(0.82 * args.base_steps) and (step % 10 == 0 or step == args.base_steps - 1):
                swa_b.update(bb_base)
        swa_b.apply_to(bb_base)
        clamp_ext_sp(bb_base, 1.0)
        torch.save({"state_dict": {k: v.detach().cpu() for k, v in bb_base.state_dict().items()}}, os.path.join(args.ckpt_dir, "m3ce_base_s42.pt"))
        print(f"[Stage 0] Trained & saved base M3c-E ({_count_params(bb_base)/1e6:.3f}M) to {args.ckpt_dir}/m3ce_base_s42.pt", flush=True)

    bb_base.eval()
    parity_errs = verify_o1_cache_parity(bb_base, device, id_pad=tok.token_to_id("<|pad|>"))
    fe_audit = eval_block3_fe_ticks(bb_base, val_sets["wiki"][0][:2, :48], K_max=4)
    print(f"[Stage 0] O(1) parity PASS={parity_errs} | Block-3 FE={fe_audit['fe_by_tick_k1_to_k4']}", flush=True)

    Q_map, sc049_audit = build_sc049_subspaces(bb_base, tr_ids, device, n_seqs=(8 if args.smoke_test else 48), seq_len=(64 if args.smoke_test else 128))
    base_state_cpu = {k: v.detach().cpu().clone() for k, v in bb_base.state_dict().items()}
    base_weights = {nm: p.detach().clone().float() for nm, p in bb_base.named_parameters() if nm in Q_map}
    wikir6_before = eval_wikir6_bpb(bb_base, tok_pure, device, T_seq=256)
    dom3_bf16_before = eval_3dom_bpb(bb_base, val_sets)
    dom3_d4_before = eval_dual_d4_bpb_safe(bb_base, val_sets, device, is_sm80_plus=is_sm80_plus)
    del bb_base
    if device.type == "cuda":
        torch.cuda.empty_cache()

    train_enc = encode_rows_alpha(data_bundle["train_stage1"], raw_tok, max_len=384)

    # -------------------------------------------------------------------------
    # STAGE 1: `Exp 37C-fix` (Arm 1 pure vs Arm 2-fix Fail-Closed 16 KB B)
    # -------------------------------------------------------------------------
    s1_json_p = os.path.join(args.out_dir, "exp37c_fix_colab.json")
    arm2_ckpt_p = os.path.join(args.ckpt_dir, "arm2_fix_s42.pt")
    if args.resume and os.path.exists(s1_json_p) and os.path.exists(arm2_ckpt_p):
        with open(s1_json_p, "r", encoding="utf-8") as f:
            exp37c_res = json.load(f)
        arm2_state_cpu = torch.load(arm2_ckpt_p, map_location="cpu", weights_only=True)["state_dict"]
        print("[Stage 1] Resumed Exp 37C-fix from saved JSON + arm2_fix_s42.pt", flush=True)
    else:
        def _run_c_arm(arm_id: str, use_b: bool) -> Tuple[Dict[str, Any], Optional[Dict[str, torch.Tensor]]]:
            torch.manual_seed(3730); np.random.seed(3730)
            rng = np.random.default_rng(3730 + int(use_b) * 11)
            bb = build_backbone_model(8192, device, args.smoke_test)
            bb.load_state_dict(base_state_cpu, strict=True)
            is_cuda = (device.type == "cuda")
            bb.wy_mode = "wy_train" if is_cuda else "seq"
            mdl: nn.Module = O1FailClosedRoleCenteredAlphaB(bb).to(device) if use_b else bb
            opt = _make_opt_m3ce(mdl, base_lr=0.005, muon_lr=0.015, wd=0.015)
            swa = SWAAccumulator()
            bs = 4 if args.smoke_test else 16
            max_ps = len(tr_ids) - 129
            sorted_idx = np.argsort([len(x[0]) for x in train_enc])
            buckets = np.array_split(sorted_idx, min(4, max(1, len(train_enc))))
            t0 = time.perf_counter()
            tot_tok = 0
            mdl.train()
            for step in range(1, args.c_steps + 1):
                opt.set_lr_factor(wsd_lr_factor(step - 1, args.c_steps, warmup_frac=0.06, quench_start=0.75, min_ratio=0.05))
                opt.zero_grad(set_to_none=True)
                if (step % 10) in (3, 6, 9):
                    starts = rng.integers(0, max_ps, size=bs)
                    xb = torch.from_numpy(np.stack([tr_ids[s : s + 128].astype(np.int64) for s in starts])).to(device)
                    yb = torch.from_numpy(np.stack([tr_ids[s + 1 : s + 129].astype(np.int64) for s in starts])).to(device)
                    tot_tok += bs * 128
                    with amp_ctx():
                        loss = F.cross_entropy(mdl(xb, K_top=1)["logits"].float().reshape(-1, 8192), yb.reshape(-1))
                else:
                    bkt = buckets[int(rng.integers(0, len(buckets)))]
                    idxs = bkt[rng.integers(0, len(bkt), size=bs)]
                    b_s = [permute_alpha_onthefly(train_enc[int(i)][0], rng) for i in idxs]
                    b_m = [train_enc[int(i)][1] for i in idxs]
                    b_p = [train_enc[int(i)][2] for i in idxs]
                    Lmax = max(len(s) for s in b_s)
                    L_pad = _pad_len_wy(Lmax - 1, enabled=is_cuda)
                    xb = torch.zeros((bs, L_pad), dtype=torch.long, device=device)
                    yb = torch.full((bs, L_pad), -100, dtype=torch.long, device=device)
                    aw = torch.zeros((bs, L_pad), dtype=torch.float32, device=device)
                    for bi, (seq, sm, pm) in enumerate(zip(b_s, b_m, b_p)):
                        L = len(seq) - 1
                        xb[bi, :L] = torch.tensor(seq[:-1], dtype=torch.long, device=device)
                        tgt = torch.tensor(seq[1:], dtype=torch.long, device=device)
                        yb[bi, :L] = torch.where(torch.tensor(sm[1:], dtype=torch.bool, device=device), tgt, torch.full_like(tgt, -100))
                        aw[bi, :L] = torch.tensor(pm[:-1], dtype=torch.float32, device=device)
                        tot_tok += L
                    with amp_ctx():
                        if use_b:
                            out = mdl(xb, K_top=1, allow_write_mask=aw, return_role_stats=True)
                            loss = F.cross_entropy(out["logits"].float().reshape(-1, 8192), yb.reshape(-1), ignore_index=-100) + out["role_orth_pen"]
                        else:
                            loss = F.cross_entropy(mdl(xb, K_top=1)["logits"].float().reshape(-1, 8192), yb.reshape(-1), ignore_index=-100)
                scaler.scale(loss).backward()
                _step_hybrid_opt(opt, scaler, mdl, bb, Q_map, base_weights, project_grads=((step % 10) not in (3, 6, 9)))
                if step >= int(0.85 * args.c_steps) and (step % 10 == 0 or step == args.c_steps):
                    swa.update(mdl)
            if swa.n > 0 and swa.acc is not None:
                avg_sd = {k: (v / float(swa.n)).to(mdl.state_dict()[k].dtype) for k, v in swa.acc.items()}
                mdl.load_state_dict(avg_sd, strict=True)
                bb.readout.weight = bb.embed.weight
                _proj_deltas_sc049(bb, base_weights, Q_map)
            clamp_ext_sp(bb, 1.0)
            tr_s = round(time.perf_counter() - t0, 1)
            sc_d = _max_sc049_drift(bb, base_weights, Q_map)
            saved_sd = {k: v.detach().cpu().clone() for k, v in mdl.state_dict().items()} if use_b else None
            if use_b:
                torch.save({"state_dict": saved_sd}, arm2_ckpt_p)

            ev_id = evaluate_alpha_canonical_split(mdl, data_bundle["ds_600"]["id_val"], raw_tok, tok, device, batch_size=128)
            ev_sym = evaluate_alpha_canonical_split(mdl, data_bundle["ds_600"]["ood_symbols"], raw_tok, tok, device, batch_size=128)
            ev_cmb = evaluate_alpha_canonical_split(mdl, data_bundle["ds_600"]["ood_combos"], raw_tok, tok, device, batch_size=128)
            ev_ren = evaluate_renaming_canonical(mdl, data_bundle["ds_600"]["ood_symbols"], raw_tok, tok, device, n_pairs=(12 if args.smoke_test else 200))
            ev_ren_u = evaluate_renaming_canonical(mdl, data_bundle["ds_600"]["ood_symbols"], raw_tok, tok, device, n_pairs=(8 if args.smoke_test else 64), rand_eval_codes=True) if use_b else None
            wk_a = eval_wikir6_bpb(mdl, tok_pure, device, 256)
            d3_a = eval_3dom_bpb(mdl, val_sets)
            # Strip large per-item strings before JSON serialization
            for e_d in (ev_id, ev_sym, ev_cmb):
                e_d.pop("pred_dc_canon", None); e_d.pop("pred_n_canon", None)
            print(
                f"  [{arm_id}] {tot_tok/max(tr_s,1e-3):.0f} tok/s | OOD-Sym={ev_sym['direct_commit_e2e_acc']:.1f}%DC "
                f"| Combos={ev_cmb['direct_commit_e2e_acc']:.1f}%DC (gap={ev_cmb['neural_to_dc_gap_pts']:.1f}pts, "
                f"EC={ev_cmb['by_family_dc_pct'].get('energy_conserv',0):.1f}, EL={ev_cmb['by_family_dc_pct'].get('euler_lagrange',0):.1f}, "
                f"Cross={ev_cmb['by_family_dc_pct'].get('cross_llg',0):.1f}) | Rename={ev_ren['neural_canonical_exact_eq_pct']:.1f}%N/{ev_ren['dc_canonical_exact_eq_pct']:.1f}%DC "
                f"| WikiR6={wk_a:.4f} | max_dcos={ev_cmb['max_distinct_id_role_cos_mean']} erases={ev_cmb['fail_closed_erases_total']}",
                flush=True,
            )
            del mdl, bb, opt
            if device.type == "cuda":
                torch.cuda.empty_cache()
            return {
                "arm_id": arm_id, "params": int(_count_params(build_backbone_model(8192, torch.device("cpu"), args.smoke_test)) + (75266 if use_b else 0)),
                "train_wall_s": tr_s, "train_tok_s": round(tot_tok / max(tr_s, 1e-3), 1),
                "sc049_max_drift": sc_d, "wikir6_after": wk_a, "wikir6_drift": round(wk_a - wikir6_before, 4),
                "dom3_bf16_after": d3_a, "id_val": ev_id, "ood_symbols": ev_sym, "ood_combos": ev_cmb,
                "renaming_200": ev_ren, "renaming_64_rand_U": ev_ren_u,
            }, saved_sd

        print("\n=== [Stage 1 / Exp 37C-fix] Fail-Closed Role-Centered 16 KB B + Canonical-ID SymPy ===", flush=True)
        a1_res, _ = _run_c_arm("Arm1_PureAlpha_CanonID", use_b=False)
        a2_res, arm2_state_cpu = _run_c_arm("Arm2fix_FailClosedB_03Drop_CanonID", use_b=True)
        oc2 = a2_res["ood_combos"]
        bars_37c = {
            "ec_dc_ge_96": oc2["by_family_dc_pct"].get("energy_conserv", 0.0) >= 96.0,
            "el_dc_ge_83": oc2["by_family_dc_pct"].get("euler_lagrange", 0.0) >= 83.0,
            "cross_dc_ge_52": oc2["by_family_dc_pct"].get("cross_llg", 0.0) >= 52.0,
            "neural_to_dc_gap_le_6": oc2["neural_to_dc_gap_pts"] <= 6.0,
            "rename_neural_eq_100": a2_res["renaming_200"]["neural_canonical_exact_eq_pct"] == 100.0,
            "rename_dc_eq_100": a2_res["renaming_200"]["dc_canonical_exact_eq_pct"] == 100.0,
            "wikir6_drift_le_002": a2_res["wikir6_drift"] <= 0.02,
        }
        exp37c_res = {
            "experiment": "round15_1d_exp37c_fix_colab",
            "hardware": dev_name,
            "o1_cache_parity": parity_errs,
            "canonical_precheck": canon_audit,
            "data_audit": data_bundle["audit"],
            "sc049_audit": sc049_audit,
            "baseline": {"wikir6_before": wikir6_before, "dom3_bf16_before": dom3_bf16_before, "dom3_d4_before": dom3_d4_before, "block3_fe": fe_audit},
            "arms": {"arm1_pure_alpha": a1_res, "arm2_fail_closed_b": a2_res},
            "pass_bars": bars_37c,
            "verdict": "PASS_ALL_Q1_Q2_BARS" if all(bars_37c.values()) else "PARTIAL_INSPECT_METRICS",
        }
        with open(s1_json_p, "w", encoding="utf-8") as f:
            json.dump(exp37c_res, f, indent=2)

    rec_37c = make_receipt_v2(
        sprint="round15_1d_colab",
        experiment="exp37c_fix_colab",
        env=f"{dev_name}_smoke{int(args.smoke_test)}",
        model="M3cE_Alpha_FailClosed16KB_B_CanonID",
        seed=args.seed,
        params_neural=int(exp37c_res["arms"]["arm2_fail_closed_b"]["params"]),
        train_seq_len=384,
        K_train=1,
        steps=args.c_steps,
        wall_clock_s=round(time.perf_counter() - t_all, 2),
        tokens_per_sec_train=float(exp37c_res["arms"]["arm2_fail_closed_b"]["train_tok_s"]),
        metrics={
            "arm2_ood_sym_dc": exp37c_res["arms"]["arm2_fail_closed_b"]["ood_symbols"]["direct_commit_e2e_acc"],
            "arm2_ood_combos_dc": exp37c_res["arms"]["arm2_fail_closed_b"]["ood_combos"]["direct_commit_e2e_acc"],
            "arm2_neural_dc_gap": exp37c_res["arms"]["arm2_fail_closed_b"]["ood_combos"]["neural_to_dc_gap_pts"],
            "arm2_rename_neural_eq": exp37c_res["arms"]["arm2_fail_closed_b"]["renaming_200"]["neural_canonical_exact_eq_pct"],
            "arm2_wikir6_drift": exp37c_res["arms"]["arm2_fail_closed_b"]["wikir6_drift"],
        },
        extra={"verdict": exp37c_res["verdict"], "summary_json": os.path.basename(s1_json_p)},
    )
    save_receipt_v2(rec_37c, os.path.join(args.out_dir, "exp37c_fix_colab.result_v2.json"))
    ok_c, errs_c = validate_receipt_v2(rec_37c)
    assert ok_c, f"exp37c_fix receipt invalid: {errs_c}"

    # -------------------------------------------------------------------------
    # STAGE 2 & 3: `Exp 37D` (Energy-F Gate + 3-Round STaR vs Repair+Plan)
    # -------------------------------------------------------------------------
    s23_json_p = os.path.join(args.out_dir, "exp37d_energy_and_star_colab.json")
    if args.resume and os.path.exists(s23_json_p):
        with open(s23_json_p, "r", encoding="utf-8") as f:
            exp37d_res = json.load(f)
        print("[Stage 2/3] Resumed Exp 37D from saved JSON", flush=True)
    else:
        a2_m = exp37c_res["arms"]["arm2_fail_closed_b"]
        greedy_cmb_dc = float(a2_m["ood_combos"]["direct_commit_e2e_acc"])
        r0_shared = {
            "ood_combos_dc": float(a2_m["ood_combos"]["direct_commit_e2e_acc"]),
            "ood_sym_dc": float(a2_m["ood_symbols"]["direct_commit_e2e_acc"]),
            "wikir6": float(a2_m["wikir6_after"]),
        }
        e_res = run_stage2_energy_f_gate(
            arm2_state_cpu, Q_map, base_weights, data_bundle, tr_ids, raw_tok, tok, tok_pure,
            device, amp_ctx, scaler, wikir6_before, greedy_cmb_dc, args.energy_steps, args.smoke_test,
            out_dir=args.out_dir, resume=args.resume,
        )
        star_res = run_stage3_star_comparison(
            arm2_state_cpu, Q_map, base_weights, data_bundle, train_enc, tr_ids, raw_tok, tok, tok_pure,
            device, amp_ctx, scaler, wikir6_before, args.star_rounds, args.star_steps_per_round, args.smoke_test,
            r0_shared_metrics=r0_shared, ckpt_dir=args.ckpt_dir, resume=args.resume,
        )
        exp37d_res = {
            "experiment": "round15_1d_exp37d_energy_and_star_colab",
            "hardware": dev_name,
            "part1_energy_f_gate": e_res,
            "part2_star_vs_repair_plan": star_res,
        }
        with open(s23_json_p, "w", encoding="utf-8") as f:
            json.dump(exp37d_res, f, indent=2)

    rec_37d = make_receipt_v2(
        sprint="round15_1d_colab",
        experiment="exp37d_energy_and_star_colab",
        env=f"{dev_name}_smoke{int(args.smoke_test)}",
        model="M3cE_Alpha_FailClosed16KB_B_EnergyF_STaR",
        seed=args.seed,
        params_neural=int(exp37c_res["arms"]["arm2_fail_closed_b"]["params"]),
        train_seq_len=384,
        K_train=2,
        steps=args.energy_steps + args.star_rounds * args.star_steps_per_round,
        wall_clock_s=round(time.perf_counter() - t_all, 2),
        tokens_per_sec_train=0.0,
        metrics={
            "energy_auroc_trained_F": exp37d_res["part1_energy_f_gate"]["after_training"]["auroc_neg_F"],
            "energy_auroc_H1": exp37d_res["part1_energy_f_gate"]["after_training"]["auroc_neg_H1"],
            "star_s1_final_2step_dc": exp37d_res["part2_star_vs_repair_plan"]["arms"]["arm_s1_plain_star"][-1]["eval_2step_dc"],
            "star_s2_final_2step_dc": exp37d_res["part2_star_vs_repair_plan"]["arms"]["arm_s2_star_repair_plan"][-1]["eval_2step_dc"],
            "star_rescue_on_s1_zero_pct": exp37d_res["part2_star_vs_repair_plan"]["rescue_rate_on_arm_s1_zero_hit_pct"],
        },
        extra={
            "energy_verdict": exp37d_res["part1_energy_f_gate"]["verdict"],
            "summary_json": os.path.basename(s23_json_p),
        },
    )
    save_receipt_v2(rec_37d, os.path.join(args.out_dir, "exp37d_energy_and_star_colab.result_v2.json"))
    ok_d, errs_d = validate_receipt_v2(rec_37d)
    assert ok_d, f"exp37d receipt invalid: {errs_d}"

    # Combined rollup summary + Schema v2.0 receipt
    wall_all = round(time.perf_counter() - t_all, 2)
    comb = {
        "experiment": "round15_1d_exp37cd_combined_colab",
        "hardware": dev_name,
        "smoke_test": bool(args.smoke_test),
        "wall_clock_s": wall_all,
        "verdict_37c_fix": exp37c_res["verdict"],
        "verdict_37d_energy_f": exp37d_res["part1_energy_f_gate"]["verdict"],
        "pass_bars_37d_star": exp37d_res["part2_star_vs_repair_plan"]["pass_bars"],
        "next_step_base_model": "M3c-E (with TiedHopfield)" if exp37d_res["part1_energy_f_gate"]["verdict"] == "PASS_KEEP_TIED_HOPFIELD" else "M3c (bounded_glu all blocks, low-variance 0.0083 BPB MDE)",
    }
    comb_p = os.path.join(args.out_dir, "exp37cd_combined_colab.json")
    with open(comb_p, "w", encoding="utf-8") as f:
        json.dump(comb, f, indent=2)
    rec_comb = make_receipt_v2(
        sprint="round15_1d_colab",
        experiment="exp37cd_combined_colab",
        env=f"{dev_name}_smoke{int(args.smoke_test)}",
        model="M3cE_Step1_5a_Combined",
        seed=args.seed,
        params_neural=int(exp37c_res["arms"]["arm2_fail_closed_b"]["params"]),
        train_seq_len=384,
        K_train=2,
        steps=args.base_steps + 2 * args.c_steps + args.energy_steps + 2 * args.star_rounds * args.star_steps_per_round,
        wall_clock_s=wall_all,
        tokens_per_sec_train=float(exp37c_res["arms"]["arm2_fail_closed_b"]["train_tok_s"]),
        metrics={
            "o1_parity_backbone_err": parity_errs["o1_parity_backbone_max_err"],
            "o1_parity_role_b_err": parity_errs["o1_parity_fail_closed_role_b_max_err"],
            "exp37c_verdict_pass": int(exp37c_res["verdict"] == "PASS_ALL_Q1_Q2_BARS"),
            "energy_f_keep_hopfield": int(exp37d_res["part1_energy_f_gate"]["verdict"] == "PASS_KEEP_TIED_HOPFIELD"),
            "star_rescue_pct": exp37d_res["part2_star_vs_repair_plan"]["rescue_rate_on_arm_s1_zero_hit_pct"],
        },
        extra={"next_step_base_model": comb["next_step_base_model"]},
    )
    save_receipt_v2(rec_comb, os.path.join(args.out_dir, "exp37cd_combined_colab.result_v2.json"))
    ok_cb, errs_cb = validate_receipt_v2(rec_comb)
    assert ok_cb, f"combined receipt invalid: {errs_cb}"
    print(f"\n=== [ALL DONE in {wall_all}s] 3/3 Schema v2.0 receipts VALID -> {args.out_dir} ===", flush=True)
    print(json.dumps(comb, indent=2), flush=True)


if __name__ == "__main__":
    main()
