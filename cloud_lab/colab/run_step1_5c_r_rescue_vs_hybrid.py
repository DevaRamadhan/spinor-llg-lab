"""Step 1.5c-R — Opus Round 22 Decision Crucible: Rescued Spinor (A*) vs Pre-Norm Hybrid (B) vs FlatGDN-DP2 (C).

Self-contained turnkey runner (~2.7–3.1 h on NVIDIA L4; reuses `corpus_cache_130m` from Drive when present)
implementing ALL three stages and pre-registered sunk-cost-proof pass/kill gates from Opus Round 22:

  Stage 0 (~25 min L4):
    - Trains 1 seed (s42) each of Legacy Spinor v4 & FlatGDN-DP2 (C) to 90% (2,250 steps),
    - Runs 10,000-position Block-2 Token Identity Probe (current token t AND previous token t-1),
    - Runs all 4 exact 250-step QAT tail branches from the 90% checkpoint on BOTH models:
      (1) BF16 tail + PTQ D4, (2) STE everywhere, (3) STE with embed/readout BF16, (4) SWA only.

  Stage 1 (~55 min L4):
    - Full-horizon (2,500 steps, T=1024, eff_B=16) LR calibration of Rescued Spinor (A*) across
      {0.25x, 0.3536x, 0.50x, 0.7071x} (+ 1 outer sqrt(2) edge check if needed),
    - Runs Block-2 Token Identity Probe on winning A* s42 checkpoint.

  Stage 2 (~75 min L4):
    - Runs A* seeds s43 & s44 (3 seeds total) + 8-seed 50%-distractor S_3 (L=128..2048).
    - Runs B (Pre-Norm Hybrid FlatGDN-DP2 + 25% Spinor-S^2) 8-seed 50%-distractor S_3 FIRST (~3 min);
      only runs B's 3 LM seeds (2,500 steps) if B clears the S_3 >= 62.0% kill bar!
    - Evaluates hard-coded Opus Round 22 PASS / KILL / IN_BETWEEN decision gate against pre-registered
      Step 1.5c C reference (3-seed mean 1.2556 D4 BPB, 52,739.3 tok/s, S_3 L=128 = 51.97%).

Strict hygiene:
  - Strictly inside `cloud_lab/`; read-only imports from `cloud_lab/colab/run_step1_5c_crucible.py`.
  - Crash-proof rolling checkpoints (`--resume`, `--mirror-dir`), auto-deleted before exit (0 leftover `.pt`).
  - Strict RFC-8259 JSON (`allow_nan=False`), Schema v2.0 receipt validation, 6-panel summary PNG.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import shutil
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from cloud_lab.receipt_v2 import make_receipt_v2, validate_receipt_v2
from cloud_lab.colab import run_step1_5c_crucible as _c2

# Reuse verified core primitives from Crucible v2
normalize_s2 = _c2.normalize_s2
bound_field_so3 = _c2.bound_field_so3
rate_scaled_smooth_sl2c_gibbs_tick = _c2.rate_scaled_smooth_sl2c_gibbs_tick
DP2EwaldGlialField = _c2.DP2EwaldGlialField
BandedSinkSharedKVWindow = _c2.BandedSinkSharedKVWindow
FlatGDNDP2Mixer = _c2.FlatGDNDP2Mixer
FlatGDNBlock = _c2.FlatGDNBlock
HostileFlatGDNDP2LM = _c2.HostileFlatGDNDP2LM
CrucibleSpinorLM = _c2.CrucibleSpinorLM
_RMSNorm = _c2._RMSNorm
_ExactSTED4PCFn = _c2._ExactSTED4PCFn
_STELinearKeepParam = _c2._STELinearKeepParam
SWAAccumulator = _c2.SWAAccumulator
attach_inplace_ste = _c2.attach_inplace_ste
set_inplace_ste_active = _c2.set_inplace_ste_active
fast_quantize_dual_shell_d4_pc = _c2.fast_quantize_dual_shell_d4_pc
_fast_newton_schulz5 = _c2._fast_newton_schulz5
_clip_grad_norm = _c2._clip_grad_norm
_count_params_split = _c2._count_params_split
_trunk_wsd_lr_factor = _c2._trunk_wsd_lr_factor
wsd_lr_factor = _c2.wsd_lr_factor
eval_per_domain_and_ptq = _c2.eval_per_domain_and_ptq
eval_cap_and_repeat = _c2.eval_cap_and_repeat
build_or_load_130m_corpus = _c2.build_or_load_130m_corpus
sample_distractor_s3_batch = _c2.sample_distractor_s3_batch
configure_vm_max_power = _c2.configure_vm_max_power
get_amp_ctx_and_scaler = _c2.get_amp_ctx_and_scaler
maybe_enable_triton_smooth_sl2c = _c2.maybe_enable_triton_smooth_sl2c
_atomic_write_json = _c2._atomic_write_json
_mirror_file = _c2._mirror_file

# Pre-registered Step 1.5c Reference for C (FlatGDN_8M_DP2_win1_sink, 3 seeds, 2,500 st, calibrated 1.4142x)
C_REF_8M: Dict[str, Any] = {
    "arm_id": "FlatGDN_8M_DP2_win1_sink",
    "params_non_embed": 4879320,
    "seeds_d4": [1.2542, 1.2327, 1.2800],
    "mean_d4": 1.2556,
    "sd_d4": 0.0237,
    "mean_bf16": 1.2588,
    "dom_d4": {"wiki": 1.3449, "code": 1.3403, "math": 1.0818},
    "slope_30_to_75": -0.1915,
    "rep_within_dbpb": -0.6033,
    "tok_s": 52739.3,
    "s3_l128_mean": 51.97,
    "s3_l2048_mean": 22.44,
}


@torch.no_grad()
def _stream_dp2_glial(g: DP2EwaldGlialField, s: torch.Tensor, m: torch.Tensor, st: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, float]:
    """Exact chunk-streaming forward for `DP2EwaldGlialField` matching `CrucibleSpinorBlock`."""
    B, T, H, _ = s.shape
    mf = m.reshape(B, T, 3 * H).float()
    sh_in = torch.cat([st["short_tail"], mf.transpose(1, 2)], dim=-1)
    st["short_tail"] = sh_in[:, :, -2:].contiguous()
    short = F.conv1d(sh_in, g.short_conv.weight.float(), groups=g.d_model).transpose(1, 2).reshape(B, T, H, 3)

    jg = torch.sigmoid(g.ewald_emit_gate(mf.to(g.ewald_emit_gate.weight.dtype)).float()).unsqueeze(-1)
    je = g.ewald_j_proj(mf.to(g.ewald_j_proj.weight.dtype)).float().reshape(B, T, g.n_ewald, 3) * jg
    lam = F.softplus(g.raw_lambda_fwd.float()).clamp(g.lam_min, 5.0)
    ew, ew_end = _c2._chunk_ewald_with_state(je, lam, st["ewald_st"])
    st["ewald_st"] = ew_end.contiguous()
    ew_part = g.alpha_ewald.float() * ew

    Nc, dk, dv = g.n_clusters, g.d_k, g.d_v
    qp = g.qkv_proj(mf.to(g.qkv_proj.weight.dtype)).float().transpose(1, 2)
    qv_in = torch.cat([st["qkv_tail"], qp], dim=-1)
    st["qkv_tail"] = qv_in[:, :, -3:].contiguous()
    qkv_c = F.conv1d(qv_in, g.qkv_conv.weight.float(), groups=Nc * (3 * dk + 2 * dv)).transpose(1, 2)
    og = torch.sigmoid(g.o_gate(mf.to(g.o_gate.weight.dtype)).float())
    gates = g.gate_proj(mf.to(g.gate_proj.weight.dtype)).float()
    sd = normalize_s2(s[:, :, g.n_ewald :, :].float())
    q_r, k1_r, k2_r, v1_r, v2_r = torch.split(qkv_c, [Nc * dk, Nc * dk, Nc * dk, Nc * dv, Nc * dv], dim=-1)
    q = F.normalize(F.silu(q_r).reshape(B, T, Nc, dk), dim=-1, eps=1e-6)
    k1 = F.normalize(F.silu(k1_r).reshape(B, T, Nc, dk), dim=-1, eps=1e-6)
    k2 = F.normalize(F.silu(k2_r).reshape(B, T, Nc, dk), dim=-1, eps=1e-6)
    v1 = normalize_s2(v1_r.reshape(B, T, g.n_delta_spinors, 3) + g.v_id_skip.float() * sd).reshape(B, T, Nc, dv)
    v2 = normalize_s2(v2_r.reshape(B, T, g.n_delta_spinors, 3) + g.v_id_skip.float() * sd).reshape(B, T, Nc, dv)
    b1 = 2.0 * torch.sigmoid(gates[..., :Nc])
    b2 = 2.0 * torch.sigmoid(gates[..., Nc : 2 * Nc])
    gam = torch.sigmoid(gates[..., 2 * Nc :])
    mem, M_end = _c2._stream_delta_with_state(q, k1, v1, b1, k2, v2, b2, gam, st["dp2_M"], dp_steps=2, chunk_tok=32)
    st["dp2_M"] = M_end.contiguous()
    dp_part = g.alpha_delta.float() * (mem.reshape(B, T, g.n_delta_spinors * 3) * og).reshape(B, T, g.n_delta_spinors, 3)
    ah3 = bound_field_so3(g.alpha_short.float() * short + torch.cat([ew_part, dp_part], dim=2), g.spatial_bound)
    af = ah3.reshape(B, T, 3 * H)
    a_sp = (g.spatial_out(af.to(g.spatial_out.weight.dtype)).float() + g.alpha_sp_res.float() * af).reshape(B, T, H, 3)
    return a_sp, float(M_end.pow(2).mean().sqrt().item())


# =============================================================================
# 1. Arm A*: Rescued Spinor (Unit-S^2 Retracted Embed + Protected Identity
#    Window + Bounded S^2 Slerp Copy Heads + Centred-Bias FFN + Rate LR)
# =============================================================================

class ProtectedIdentitySinkWindow(BandedSinkSharedKVWindow):
    """Exact `BandedSinkSharedKVWindow` (`d_hd >= 32`, learnable `raw_beta in [6..14]`, `sink_logit`)
    extended with a protected un-rotated `s0` identity path (`id_qkv_proj(s0)`) entering `qkv_conv(k=4)`
    AND a bounded slerp copy-assignment gate for `n_copy_heads` dedicated `S^2` copy heads.
    Strictly `O(1)` streaming with ZERO extra ring memory."""

    def __init__(
        self, n_heads: int, window_size: int = 512, n_qh: int = 8, n_kvh: int = 4, d_hd: int = 32,
        n_copy_heads: int = 32, width_mult: float = 1.0, sink_init: float = 0.0,
    ):
        super().__init__(
            n_heads=n_heads, window_size=window_size, n_qh=n_qh, n_kvh=n_kvh,
            d_hd=d_hd, width_mult=width_mult, sink_init=sink_init,
        )
        self.n_copy_heads = int(n_copy_heads)
        self.id_qkv_proj = nn.Linear(self.d_model, self.d_q + 2 * self.d_kv, bias=False)
        self.copy_assign_gate = nn.Linear(self.d_q, self.n_copy_heads, bias=True)
        with torch.no_grad():
            nn.init.normal_(self.id_qkv_proj.weight, std=0.04 / math.sqrt(max(1.0, float(width_mult))))
            nn.init.normal_(self.copy_assign_gate.weight, std=0.02)
            nn.init.constant_(self.copy_assign_gate.bias, -1.0)

    def forward_with_id(
        self, s_dir: torch.Tensor, m_obs: torch.Tensor, s0_id: torch.Tensor, wy_mode: str = "wy_train",
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, H, _ = s_dir.shape
        m_flat = m_obs.reshape(B, T, 3 * H)
        s0_flat = s0_id.reshape(B, T, 3 * H).to(m_flat.dtype)
        short = self.short_conv(F.pad(m_flat.transpose(1, 2), (2, 0))).transpose(1, 2).reshape(B, T, H, 3)
        qkv_pre = self.qkv_proj(m_flat) + self.id_qkv_proj(s0_flat)
        qkv_c = self.qkv_conv(F.pad(qkv_pre.transpose(1, 2), (3, 0))).transpose(1, 2)
        q_r, k_r, v_r = torch.split(qkv_c, [self.d_q, self.d_kv, self.d_kv], dim=-1)
        og = torch.sigmoid(self.o_gate(m_flat).float())

        with torch.amp.autocast(device_type=s_dir.device.type, enabled=False):
            q = F.normalize(q_r.float().reshape(B, T, self.n_qh, self.d_hd), dim=-1, eps=1e-6).transpose(1, 2)
            k = F.normalize(k_r.float().reshape(B, T, self.n_kvh, self.d_hd), dim=-1, eps=1e-6).transpose(1, 2)
            v = v_r.float().reshape(B, T, self.n_kvh, self.d_hd).transpose(1, 2)
            if T <= 2 * self.window_size:
                k_rep = torch.repeat_interleave(k, repeats=self.gqa_rep, dim=1)
                v_rep = torch.repeat_interleave(v, repeats=self.gqa_rep, dim=1)
                beta = F.softplus(self.raw_beta.float()).clamp(0.1, 32.0).view(1, self.n_qh, 1, 1)
                dec = F.softplus(self.raw_decay.float()).clamp(0.0, 1.0).view(1, self.n_qh, 1, 1)
                dist_f, inv_m = self._get_window_masks(T, s_dir.device)
                scores = torch.matmul(q, k_rep.transpose(-2, -1)) * beta - dec * dist_f
                scores = scores.masked_fill(inv_m, -1e9)
                sink = self.sink_logit.float().view(1, self.n_qh, 1, 1).expand(B, self.n_qh, T, 1)
                attn = F.softmax(torch.cat([scores, sink], dim=-1), dim=-1)[..., :-1]
                self.last_sink_mass = float((1.0 - attn.sum(dim=-1)).mean().item())
                ctx_h = torch.matmul(attn, v_rep)
            else:
                ctx_h = self._banded_attn(q, k, v, L_pre=0)
            ctx = ctx_h.transpose(1, 2).reshape(B, T, self.d_q) * og
            c_gate = torch.sigmoid(self.copy_assign_gate(ctx.to(self.copy_assign_gate.weight.dtype)).float()).unsqueeze(-1)

        out_w = self.spatial_out(ctx.to(short.dtype)).reshape(B, T, H, 3)
        a_h3 = self.alpha_short.to(short.dtype) * short + self.alpha_win.to(short.dtype) * out_w
        with torch.amp.autocast(device_type=s_dir.device.type, enabled=False):
            a_bnd = bound_field_so3(a_h3.float(), self.spatial_bound).to(short.dtype)
        return a_bnd, out_w.float(), c_gate

    @torch.no_grad()
    def forward_stream_chunk_with_id(
        self, s_dir: torch.Tensor, m_obs: torch.Tensor, s0_id: torch.Tensor, state: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, H, _ = s_dir.shape
        m_flat = m_obs.reshape(B, T, 3 * H).float()
        s0_flat = s0_id.reshape(B, T, 3 * H).float()
        sh_in = torch.cat([state["short_tail"], m_flat.transpose(1, 2)], dim=-1)
        state["short_tail"] = sh_in[:, :, -2:].contiguous()
        short = F.conv1d(sh_in, self.short_conv.weight.float(), groups=self.d_model).transpose(1, 2).reshape(B, T, H, 3)

        qp = (
            self.qkv_proj(m_flat.to(self.qkv_proj.weight.dtype)).float()
            + self.id_qkv_proj(s0_flat.to(self.id_qkv_proj.weight.dtype)).float()
        ).transpose(1, 2)
        qv_in = torch.cat([state["qkv_tail"], qp], dim=-1)
        state["qkv_tail"] = qv_in[:, :, -3:].contiguous()
        qkv_c = F.conv1d(qv_in, self.qkv_conv.weight.float(), groups=self.d_q + 2 * self.d_kv).transpose(1, 2)
        q_r, k_r, v_r = torch.split(qkv_c, [self.d_q, self.d_kv, self.d_kv], dim=-1)
        og = torch.sigmoid(self.o_gate(m_flat.to(self.o_gate.weight.dtype)).float())

        q = F.normalize(q_r.reshape(B, T, self.n_qh, self.d_hd), dim=-1, eps=1e-6).transpose(1, 2)
        k_cur = F.normalize(k_r.reshape(B, T, self.n_kvh, self.d_hd), dim=-1, eps=1e-6).transpose(1, 2)
        v_cur = v_r.reshape(B, T, self.n_kvh, self.d_hd).transpose(1, 2)
        L_pre = int(state["k_tail"].shape[2])
        k_full = torch.cat([state["k_tail"], k_cur], dim=2) if L_pre > 0 else k_cur
        v_full = torch.cat([state["v_tail"], v_cur], dim=2) if L_pre > 0 else v_cur
        keep = max(0, self.window_size - 1)
        state["k_tail"] = k_full[:, :, -keep:].contiguous() if keep > 0 else k_full[:, :, :0]
        state["v_tail"] = v_full[:, :, -keep:].contiguous() if keep > 0 else v_full[:, :, :0]

        ctx_h = self._banded_attn(q, k_full, v_full, L_pre=L_pre)
        ctx = ctx_h.transpose(1, 2).reshape(B, T, self.d_q) * og
        c_gate = torch.sigmoid(self.copy_assign_gate(ctx.to(self.copy_assign_gate.weight.dtype)).float()).unsqueeze(-1)
        out_w = self.spatial_out(ctx.to(self.spatial_out.weight.dtype)).float().reshape(B, T, H, 3)
        a_h3 = self.alpha_short.float() * short + self.alpha_win.float() * out_w
        return bound_field_so3(a_h3, self.spatial_bound), out_w, c_gate


class RescuedSpinorBlock(nn.Module):
    """Arm A* block: exact Smooth-SL(2,C) Gibbs tick + Centred-Bias parity-breaking `cbglu` FFN +
    (on the window block) protected `s0` identity input and slerp-assign `S^2` copy heads."""

    def __init__(
        self, n_heads: int, n_ewald: int, n_delta: int, cluster_g: int, d_k: int, d_ff: int,
        glial_type: str = "dp2", window_size: int = 512, win_qh: int = 8, win_kvh: int = 4, win_d_hd: int = 32,
        n_copy_heads: int = 32, width_mult: float = 1.0, depth_scale: float = 1.0, a_max: float = 1.2,
    ):
        super().__init__()
        self.n_heads = int(n_heads)
        self.d_model = 3 * self.n_heads
        self.glial_type = str(glial_type)
        self.n_copy_heads = int(n_copy_heads) if glial_type == "win_sink_id" else 0
        self.h_max = 4.0
        self.a_max = float(a_max)
        self.depth_scale = float(depth_scale)

        if self.glial_type == "dp2":
            self.glial: Optional[nn.Module] = DP2EwaldGlialField(
                n_heads=n_heads, n_ewald=n_ewald, n_delta=n_delta,
                cluster_g=cluster_g, d_k=d_k, width_mult=width_mult,
            )
        elif self.glial_type == "win_sink_id":
            self.glial = ProtectedIdentitySinkWindow(
                n_heads=n_heads, window_size=window_size, n_qh=win_qh, n_kvh=win_kvh,
                d_hd=win_d_hd, n_copy_heads=n_copy_heads, width_mult=width_mult, sink_init=0.0,
            )
        else:
            raise ValueError(glial_type)

        # Centred-bias bounded_glu (Opus R17 Q1 & R22 Stage 0: breaks f(-m)=f(m) parity with 0 step-0 shock!)
        self.in_fuse = nn.Linear(self.d_model, 2 * d_ff, bias=False)
        self.ffn_b_g = nn.Parameter(torch.zeros(d_ff))
        self.ffn_b_u = nn.Parameter(torch.zeros(d_ff))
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

    def _apply_ffn(self, m_half: torch.Tensor, ref_dtype: torch.dtype) -> torch.Tensor:
        B, T, H, _ = m_half.shape
        ug = self.in_fuse(m_half.reshape(B, T, 3 * H).to(ref_dtype))
        half = ug.shape[-1] // 2
        bg = self.ffn_b_g.to(ug.dtype)
        bu = self.ffn_b_u.to(ug.dtype)
        act = torch.tanh(ug[..., :half] + bg) * torch.tanh(ug[..., half:] + bu) - torch.tanh(bg) * torch.tanh(bu)
        return self.out_field(act).reshape(B, T, H, 3)

    def _tick(self, s, p, f_in, h_anc, s0_bnd, which: str):
        ext = self.ext_sp if which == "sp" else self.ext_loc
        ra = self.raw_a_sp if which == "sp" else self.raw_a_loc
        rb = self.raw_b_sp if which == "sp" else self.raw_b_loc
        rz = self.raw_zeta_sp if which == "sp" else self.raw_zeta_loc
        rl = self.raw_lam_sp if which == "sp" else self.raw_lam_loc
        with torch.amp.autocast(device_type=s.device.type, enabled=False):
            return rate_scaled_smooth_sl2c_gibbs_tick(
                s, p, f_in, h_anc, s0_bnd, ext, ra, rb, rz, rl,
                rate_scale=self.depth_scale, h_max=self.h_max, a_max=self.a_max,
            )

    def _slerp_assign_copy(
        self, s_in: torch.Tensor, p_in: torch.Tensor, out_w: torch.Tensor, c_gate: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact bounded S^2 assignment on the last `n_copy_heads` heads (reaches cos=1.0 when c_gate -> 1!)."""
        nc = self.n_copy_heads
        w_cp = out_w[:, :, -nc:, :]
        w_norm = w_cp.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        w_dir = w_cp / w_norm
        p_tgt = torch.tanh(w_norm).clamp(0.05, 0.999)
        s_cp = normalize_s2((1.0 - c_gate) * s_in[:, :, -nc:, :] + c_gate * w_dir)
        p_cp = ((1.0 - c_gate) * p_in[:, :, -nc:, :] + c_gate * p_tgt).clamp(0.05, 0.999)
        m_cp = p_cp * s_cp
        s_out = torch.cat([s_in[:, :, :-nc, :], s_cp], dim=2)
        p_out = torch.cat([p_in[:, :, :-nc, :], p_cp], dim=2)
        m_out = p_out * s_out
        return s_out, p_out, m_out, m_cp

    def forward(self, s, p, m, h_anc, s0_bnd, wy_mode: str = "wy_train"):
        m_copy_bypass: Optional[torch.Tensor] = None
        if self.glial_type == "win_sink_id":
            assert isinstance(self.glial, ProtectedIdentitySinkWindow)
            a_sp, out_w, c_gate = self.glial.forward_with_id(s, m, s0_bnd, wy_mode=wy_mode)
            s_half, p_half, m_half = self._tick(s, p, a_sp, h_anc, s0_bnd, "sp")
            with torch.amp.autocast(device_type=s.device.type, enabled=False):
                s_half, p_half, m_half, m_copy_bypass = self._slerp_assign_copy(s_half, p_half, out_w, c_gate)
            ref_dt = a_sp.dtype
        else:
            a_sp = self.glial(s, m, wy_mode=wy_mode)
            ref_dt = a_sp.dtype
            s_half, p_half, m_half = self._tick(s, p, a_sp, h_anc, s0_bnd, "sp")
        h_nl = self._apply_ffn(m_half, ref_dt)
        s_out, p_out, m_out = self._tick(s_half, p_half, h_nl, s_half, s0_bnd, "loc")
        return s_out, p_out, m_out, m_copy_bypass

    @torch.no_grad()
    def init_stream_state(self, B: int, device: torch.device) -> Dict[str, torch.Tensor]:
        if self.glial_type == "dp2":
            g = self.glial
            assert isinstance(g, DP2EwaldGlialField)
            qkv_dim = g.n_clusters * (3 * g.d_k + 2 * g.d_v)
            return {
                "short_tail": torch.zeros((B, self.d_model, 2), device=device, dtype=torch.float32),
                "ewald_st": torch.zeros((B, g.n_ewald, 3), device=device, dtype=torch.float32),
                "qkv_tail": torch.zeros((B, qkv_dim, 3), device=device, dtype=torch.float32),
                "dp2_M": torch.zeros((B, g.n_clusters, g.d_k, g.d_v), device=device, dtype=torch.float32),
            }
        g = self.glial
        assert isinstance(g, ProtectedIdentitySinkWindow)
        return {
            "short_tail": torch.zeros((B, self.d_model, 2), device=device, dtype=torch.float32),
            "qkv_tail": torch.zeros((B, g.d_q + 2 * g.d_kv, 3), device=device, dtype=torch.float32),
            "k_tail": torch.zeros((B, g.n_kvh, 0, g.d_hd), device=device, dtype=torch.float32),
            "v_tail": torch.zeros((B, g.n_kvh, 0, g.d_hd), device=device, dtype=torch.float32),
        }

    @torch.no_grad()
    def forward_stream_chunk(self, s, p, m, h_anc, s0_bnd, st: Dict[str, torch.Tensor]):
        m_copy_bypass: Optional[torch.Tensor] = None
        if self.glial_type == "win_sink_id":
            assert isinstance(self.glial, ProtectedIdentitySinkWindow)
            a_sp, out_w, c_gate = self.glial.forward_stream_chunk_with_id(s, m, s0_bnd, st)
            rms_i = 0.0
            s_half, p_half, m_half = self._tick(s, p, a_sp, h_anc, s0_bnd, "sp")
            s_half, p_half, m_half, m_copy_bypass = self._slerp_assign_copy(s_half, p_half, out_w, c_gate)
        else:
            a_sp, rms_i = _stream_dp2_glial(self.glial, s, m, st)
            s_half, p_half, m_half = self._tick(s, p, a_sp, h_anc, s0_bnd, "sp")
        h_nl = self._apply_ffn(m_half, self.in_fuse.weight.dtype).float()
        s_out, p_out, m_out = self._tick(s_half, p_half, h_nl, s_half, s0_bnd, "loc")
        return s_out, p_out, m_out, m_copy_bypass, rms_i


class RescuedSpinorLM(nn.Module):
    """Arm A*: Unit-norm S^2 retracted tied embeddings (||e_h||=1, <=1 deg turn/step),
    protected s0 identity window input, bounded S^2 slerp copy heads with protected readout blend,
    centred-bias parity-breaking FFN, and strict O(1) streaming."""

    _UNIT_RO_TAU0 = 12.0  # Exact 1/H unit-sphere temperature: logit margin >= 12 (> log(8192)=9.01) & width-μP invariant!

    def __init__(self, cfg: Dict[str, Any], vocab_size: int = 8192, a_max: float = 1.2):
        super().__init__()
        self.cfg = dict(cfg)
        self.vocab_size = int(vocab_size)
        self.n_heads = int(cfg["n_heads"])
        self.d_model = 3 * self.n_heads
        self.n_layers = int(cfg["n_layers"])
        self.width_mult = float(self.n_heads) / float(cfg["base_n_heads"])
        self.depth_scale = float(cfg.get("depth_scale", 1.0))
        self.n_copy_heads = int(cfg.get("n_copy_heads", 32))
        self.wy_mode = "wy_train"
        self.a_max = float(a_max)
        self.qat_ste_active = False
        self.unit_s2_embed = True

        self.embed = nn.Embedding(self.vocab_size, self.d_model)
        with torch.no_grad():
            self.embed.weight.copy_(
                normalize_s2(torch.randn(self.vocab_size, self.n_heads, 3)).reshape(self.vocab_size, self.d_model)
            )
        self.readout = nn.Linear(self.d_model, self.vocab_size, bias=False)
        self.readout.weight = self.embed.weight
        # Per-head unit-sphere temperature (1D -> adam_root1d, 0 WD): lets copy heads sharpen independently!
        self.log_tau_h = nn.Parameter(torch.zeros(self.n_heads))
        # Bounded convex blend protecting window copy heads straight to readout (||m_h|| <= 1 preserved!)
        self.copy_ro_logit = nn.Parameter(torch.full((1, 1, self.n_copy_heads, 1), 0.0))

        sp_idx = int(cfg.get("special_idx", self.n_layers // 2))
        sp_type = str(cfg.get("special_type", "win_sink_id"))
        self.blocks = nn.ModuleList([
            RescuedSpinorBlock(
                n_heads=self.n_heads, n_ewald=cfg["n_ewald"], n_delta=cfg["n_delta"],
                cluster_g=cfg["cluster_g"], d_k=cfg["d_k"],
                d_ff=(cfg["d_ff_special"] if i == sp_idx else cfg["d_ff"]),
                glial_type=(sp_type if i == sp_idx else "dp2"),
                window_size=cfg.get("window_size", 512), win_qh=cfg.get("win_qh", 8),
                win_kvh=cfg.get("win_kvh", 4), win_d_hd=cfg.get("win_d_hd", 32),
                n_copy_heads=self.n_copy_heads,
                width_mult=self.width_mult, depth_scale=self.depth_scale, a_max=self.a_max,
            )
            for i in range(self.n_layers)
        ])

    @torch.no_grad()
    def retract_embed_s2(self) -> None:
        w = self.embed.weight.data
        w.copy_(normalize_s2(w.float().reshape(self.vocab_size, self.n_heads, 3)).reshape(self.vocab_size, self.d_model).to(w.dtype))

    def _embed_and_readout(self, tokens: torch.Tensor):
        w_emb = _ExactSTED4PCFn.apply(self.embed.weight) if self.qat_ste_active else self.embed.weight
        return w_emb, F.embedding(tokens, w_emb)

    def _blend_copy_readout(self, m: torch.Tensor, m_copy: Optional[torch.Tensor]) -> torch.Tensor:
        if m_copy is None or self.n_copy_heads <= 0:
            return m
        nc = self.n_copy_heads
        g = torch.sigmoid(self.copy_ro_logit.float())
        m_cp = (1.0 - g) * m[:, :, -nc:, :] + g * m_copy
        return torch.cat([m[:, :, :-nc, :], m_cp], dim=2)

    def _readout_logits(self, m_ro: torch.Tensor, w_emb: torch.Tensor) -> torch.Tensor:
        B, T, H, _ = m_ro.shape
        scale_h = (self._UNIT_RO_TAU0 / float(H)) * torch.exp(self.log_tau_h.float().clamp(-2.0, 2.5)).view(1, 1, H, 1)
        return F.linear((scale_h * m_ro).reshape(B, T, 3 * H).to(w_emb.dtype), w_emb)

    def forward(self, tokens: torch.Tensor, return_block2_in: bool = False) -> Dict[str, Any]:
        B, T = tokens.shape
        w_emb, h_emb_raw = self._embed_and_readout(tokens)
        with torch.amp.autocast(device_type=tokens.device.type, enabled=False):
            s0 = normalize_s2(h_emb_raw.reshape(B, T, self.n_heads, 3).float())
        s = s0
        p = torch.ones((B, T, self.n_heads, 1), device=tokens.device, dtype=torch.float32)
        m = s0
        m_copy_saved: Optional[torch.Tensor] = None
        b2_in: Optional[torch.Tensor] = None
        sp_idx = int(self.cfg.get("special_idx", self.n_layers // 2))
        for idx, blk in enumerate(self.blocks):
            if return_block2_in and idx == sp_idx:
                b2_in = m.detach().clone()
            s, p, m, m_cp = blk(s, p, m, (s0 if idx == 0 else s), s0, wy_mode=self.wy_mode)
            if m_cp is not None:
                m_copy_saved = m_cp
        m_ro = self._blend_copy_readout(m, m_copy_saved)
        logits = self._readout_logits(m_ro, w_emb)
        out: Dict[str, Any] = {"logits": logits}
        if return_block2_in:
            out["block2_in"] = b2_in
        return out

    @torch.no_grad()
    def init_stream_state(self, B: int, device: torch.device) -> List[Dict[str, torch.Tensor]]:
        return [blk.init_stream_state(B, device) for blk in self.blocks]

    @torch.no_grad()
    def forward_stream_chunk(self, tokens: torch.Tensor, state: List[Dict[str, torch.Tensor]]) -> Dict[str, Any]:
        B, T = tokens.shape
        w_emb, h_emb_raw = self._embed_and_readout(tokens)
        s0 = normalize_s2(h_emb_raw.reshape(B, T, self.n_heads, 3).float())
        s, p, m = s0, torch.ones((B, T, self.n_heads, 1), device=tokens.device, dtype=torch.float32), s0
        m_copy_saved: Optional[torch.Tensor] = None
        max_nrm_err = 0.0
        max_rms = 0.0
        for idx, blk in enumerate(self.blocks):
            s, p, m, m_cp, rms_i = blk.forward_stream_chunk(s, p, m, (s0 if idx == 0 else s), s0, state[idx])
            if m_cp is not None:
                m_copy_saved = m_cp
            ne = float((s.norm(dim=-1) - 1.0).abs().max().item())
            if ne > max_nrm_err:
                max_nrm_err = ne
            if rms_i > max_rms:
                max_rms = rms_i
        m_ro = self._blend_copy_readout(m, m_copy_saved)
        logits = self._readout_logits(m_ro, w_emb)
        return {"logits": logits, "max_spinor_norm_err": max_nrm_err, "max_state_rms": max_rms}

    def avg_sink_mass(self) -> float:
        vals = [blk.glial.last_sink_mass for blk in self.blocks if isinstance(blk.glial, BandedSinkSharedKVWindow)]
        return float(np.mean(vals)) if vals else 0.0


# =============================================================================
# 2. Arm B: Pre-Norm Hybrid (`FlatGDN-DP2` + `25%` Spinor `S^2` State-Tracking
#    Side-Channel Read Out Into Pre-Norm Residual Stream, Iso-Param & O(1))
# =============================================================================

class HybridFlatSpinorBlock(nn.Module):
    """Pre-RMSNorm FlatGDN block where `25%` of the recurrent state budget is a true Spinor `S^2`
    sub-manifold (`Smooth-SL(2,C)` Gibbs tick + `DP2EwaldGlialField`) carried continuously across
    blocks and read out additively into the pre-norm flat residual stream."""

    def __init__(
        self, d_model: int, flat_heads: int, d_k: int, d_v: int, d_ff: int, n_layers: int,
        spinor_heads: int = 32, spinor_ewald: int = 16, spinor_delta: int = 16, spinor_g: int = 16,
        mixer_type: str = "hybrid_dp2", window_size: int = 512, win_qh: int = 8, win_kvh: int = 4, win_d_hd: int = 32,
        a_max: float = 1.2,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.mixer_type = str(mixer_type)
        self.spinor_heads = int(spinor_heads)
        self.a_max = float(a_max)
        self.h_max = 4.0
        self.norm1 = _RMSNorm(d_model)

        if self.mixer_type == "hybrid_dp2":
            self.flat_mixer: Optional[nn.Module] = FlatGDNDP2Mixer(
                d_model, flat_heads, d_k, d_v, dp_steps=2, n_layers=n_layers,
            )
            # True Spinor S^2 state-tracking branch (carries s_sp across layers + DP2/Ewald glial field!)
            self.sp_in_field = nn.Linear(d_model, 3 * self.spinor_heads, bias=False)
            self.sp_glial = DP2EwaldGlialField(
                n_heads=self.spinor_heads, n_ewald=spinor_ewald, n_delta=spinor_delta,
                cluster_g=spinor_g, d_k=d_k, width_mult=1.0,
            )
            self.sp_out = nn.Linear(3 * self.spinor_heads, d_model, bias=False)
            self.sp_ext = nn.Parameter(torch.full((1, 1, self.spinor_heads, 1), 0.4))
            self.sp_raw_a = nn.Parameter(torch.full((self.spinor_heads,), -0.4))
            self.sp_raw_b = nn.Parameter(torch.randn(self.spinor_heads) * 0.15)
            self.sp_raw_zeta = nn.Parameter(torch.full((self.spinor_heads,), -1.8))
            self.sp_raw_lam = nn.Parameter(torch.full((self.spinor_heads,), -1.0))
            with torch.no_grad():
                nn.init.normal_(self.sp_in_field.weight, std=0.04)
                nn.init.normal_(self.sp_out.weight, std=0.02 / math.sqrt(2.0 * n_layers))
        elif self.mixer_type == "win_sink":
            assert d_model % 3 == 0
            self.flat_mixer = BandedSinkSharedKVWindow(
                n_heads=d_model // 3, window_size=window_size, n_qh=win_qh, n_kvh=win_kvh, d_hd=win_d_hd, sink_init=0.0,
            )
            with torch.no_grad():
                self.flat_mixer.spatial_out.weight.mul_(0.4 / math.sqrt(max(1.0, float(n_layers) / 4.0)))
        else:
            raise ValueError(mixer_type)

        self.norm2 = _RMSNorm(d_model)
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)
        with torch.no_grad():
            nn.init.normal_(self.w_down.weight, std=0.02 / math.sqrt(2.0 * n_layers))

    def _swiglu(self, h2: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(h2)) * self.w_up(h2))

    def forward(
        self, x: torch.Tensor, s_sp: torch.Tensor, p_sp: torch.Tensor, m_sp: torch.Tensor, s0_sp: torch.Tensor,
        wy_mode: str = "wy_train",
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, D = x.shape
        h = self.norm1(x)
        if self.mixer_type == "hybrid_dp2":
            y_fl = self.flat_mixer(h, wy_mode=wy_mode)
            f_ext = self.sp_in_field(h).float().reshape(B, T, self.spinor_heads, 3)
            a_gl = self.sp_glial(s_sp, m_sp, wy_mode=wy_mode).float()
            with torch.amp.autocast(device_type=x.device.type, enabled=False):
                s_sp, p_sp, m_sp = rate_scaled_smooth_sl2c_gibbs_tick(
                    s_sp, p_sp, a_gl + f_ext, s_sp, s0_sp,
                    self.sp_ext, self.sp_raw_a, self.sp_raw_b, self.sp_raw_zeta, self.sp_raw_lam,
                    rate_scale=1.0, h_max=self.h_max, a_max=self.a_max,
                )
            y_sp = self.sp_out(m_sp.reshape(B, T, 3 * self.spinor_heads).to(self.sp_out.weight.dtype))
            x = x + y_fl + y_sp.to(x.dtype)
        else:
            h3 = h.reshape(B, T, D // 3, 3)
            x = x + self.flat_mixer(h3, h3, wy_mode=wy_mode).reshape(B, T, D)
        return x + self._swiglu(self.norm2(x)), s_sp, p_sp, m_sp

    @torch.no_grad()
    def init_stream_state(self, B: int, device: torch.device) -> Dict[str, Any]:
        if self.mixer_type == "hybrid_dp2":
            g = self.sp_glial
            qkv_dim = g.n_clusters * (3 * g.d_k + 2 * g.d_v)
            return {
                "flat": self.flat_mixer.init_stream_state(B, device),
                "sp": {
                    "short_tail": torch.zeros((B, 3 * self.spinor_heads, 2), device=device, dtype=torch.float32),
                    "ewald_st": torch.zeros((B, g.n_ewald, 3), device=device, dtype=torch.float32),
                    "qkv_tail": torch.zeros((B, qkv_dim, 3), device=device, dtype=torch.float32),
                    "dp2_M": torch.zeros((B, g.n_clusters, g.d_k, g.d_v), device=device, dtype=torch.float32),
                },
            }
        g = self.flat_mixer
        return {
            "short_tail": torch.zeros((B, self.d_model, 2), device=device, dtype=torch.float32),
            "qkv_tail": torch.zeros((B, g.d_q + 2 * g.d_kv, 3), device=device, dtype=torch.float32),
            "k_tail": torch.zeros((B, g.n_kvh, 0, g.d_hd), device=device, dtype=torch.float32),
            "v_tail": torch.zeros((B, g.n_kvh, 0, g.d_hd), device=device, dtype=torch.float32),
        }

    @torch.no_grad()
    def forward_stream_chunk(
        self, x: torch.Tensor, s_sp: torch.Tensor, p_sp: torch.Tensor, m_sp: torch.Tensor, s0_sp: torch.Tensor,
        st: Dict[str, Any],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float]:
        B, T, D = x.shape
        h = self.norm1(x.float())
        if self.mixer_type == "hybrid_dp2":
            y_fl, rms_fl = self.flat_mixer.forward_stream_chunk(h, st["flat"])
            f_ext = self.sp_in_field(h.to(self.sp_in_field.weight.dtype)).float().reshape(B, T, self.spinor_heads, 3)
            a_gl, rms_sp = _stream_dp2_glial(self.sp_glial, s_sp, m_sp, st["sp"])
            s_sp, p_sp, m_sp = rate_scaled_smooth_sl2c_gibbs_tick(
                s_sp, p_sp, a_gl + f_ext, s_sp, s0_sp,
                self.sp_ext, self.sp_raw_a, self.sp_raw_b, self.sp_raw_zeta, self.sp_raw_lam,
                rate_scale=1.0, h_max=self.h_max, a_max=self.a_max,
            )
            y_sp = self.sp_out(m_sp.reshape(B, T, 3 * self.spinor_heads).to(self.sp_out.weight.dtype)).float()
            x = x.float() + y_fl + y_sp
            rms_i = max(rms_fl, rms_sp)
        else:
            h3 = h.reshape(B, T, D // 3, 3)
            y = self.flat_mixer.forward_stream_chunk(h3, h3, st).reshape(B, T, D)
            x = x.float() + y
            rms_i = 0.0
        h2 = self.norm2(x).to(self.w_gate.weight.dtype)
        return x + self._swiglu(h2).float(), s_sp, p_sp, m_sp, rms_i


class HybridFlatSpinorLM(nn.Module):
    """Arm B: Pre-RMSNorm FlatGDN-DP2 (`W=512` sink window at Block 2) + continuous `25%` Spinor `S^2`
    state-tracking side-channel across `DP2` blocks, textbook tied-μP, and exact `O(1)` streaming."""

    def __init__(self, cfg: Dict[str, Any], vocab_size: int = 8192):
        super().__init__()
        self.cfg = dict(cfg)
        self.vocab_size = int(vocab_size)
        self.d_model = int(cfg["d_model"])
        self.n_layers = int(cfg["n_layers"])
        base_d = float(cfg.get("base_d_model", 384.0))
        self.width_mult = float(self.d_model) / max(1.0, base_d)
        self.depth_scale = float(cfg.get("depth_scale", 1.0))
        self.spinor_heads = int(cfg["spinor_heads"])
        self.wy_mode = "wy_train"
        self.qat_ste_active = False

        self.embed = nn.Embedding(self.vocab_size, self.d_model)
        nn.init.normal_(self.embed.weight, std=0.02)
        self.sp_init_proj = nn.Linear(self.d_model, 3 * self.spinor_heads, bias=False)
        nn.init.normal_(self.sp_init_proj.weight, std=0.04)

        sp_idx = int(cfg.get("special_idx", self.n_layers // 2))
        sp_type = str(cfg.get("special_type", "win_sink"))
        self.blocks = nn.ModuleList([
            HybridFlatSpinorBlock(
                d_model=self.d_model, flat_heads=cfg["flat_heads"], d_k=cfg["d_k"], d_v=cfg["d_v"],
                d_ff=(cfg["d_ff_special"] if i == sp_idx else cfg["d_ff"]), n_layers=self.n_layers,
                spinor_heads=self.spinor_heads, spinor_ewald=cfg["spinor_ewald"],
                spinor_delta=cfg["spinor_delta"], spinor_g=cfg["spinor_g"],
                mixer_type=(sp_type if i == sp_idx else "hybrid_dp2"),
                window_size=cfg.get("window_size", 512), win_qh=cfg.get("win_qh", 8),
                win_kvh=cfg.get("win_kvh", 4), win_d_hd=cfg.get("win_d_hd", 32),
            )
            for i in range(self.n_layers)
        ])
        self.norm_f = _RMSNorm(self.d_model)
        self.readout = nn.Linear(self.d_model, self.vocab_size, bias=False)
        self.readout.weight = self.embed.weight

    def _embed_and_readout(self, tokens: torch.Tensor):
        w_emb = _ExactSTED4PCFn.apply(self.embed.weight) if self.qat_ste_active else self.embed.weight
        return w_emb, F.embedding(tokens, w_emb)

    def forward(self, tokens: torch.Tensor, return_block2_in: bool = False) -> Dict[str, Any]:
        B, T = tokens.shape
        w_emb, x = self._embed_and_readout(tokens)
        with torch.amp.autocast(device_type=tokens.device.type, enabled=False):
            s0_sp = normalize_s2(self.sp_init_proj(x).float().reshape(B, T, self.spinor_heads, 3))
        s_sp = s0_sp
        p_sp = torch.ones((B, T, self.spinor_heads, 1), device=tokens.device, dtype=torch.float32)
        m_sp = s0_sp
        b2_in: Optional[torch.Tensor] = None
        sp_idx = int(self.cfg.get("special_idx", self.n_layers // 2))
        for idx, blk in enumerate(self.blocks):
            if return_block2_in and idx == sp_idx:
                b2_in = x.detach().clone()
            x, s_sp, p_sp, m_sp = blk(x, s_sp, p_sp, m_sp, s0_sp, wy_mode=self.wy_mode)
        logits = F.linear(self.norm_f(x).to(w_emb.dtype), w_emb) * (1.0 / float(self.width_mult))
        out: Dict[str, Any] = {"logits": logits}
        if return_block2_in:
            out["block2_in"] = b2_in
        return out

    @torch.no_grad()
    def init_stream_state(self, B: int, device: torch.device) -> List[Dict[str, Any]]:
        return [blk.init_stream_state(B, device) for blk in self.blocks]

    @torch.no_grad()
    def forward_stream_chunk(self, tokens: torch.Tensor, state: List[Dict[str, Any]]) -> Dict[str, Any]:
        B, T = tokens.shape
        w_emb, x = self._embed_and_readout(tokens)
        s0_sp = normalize_s2(self.sp_init_proj(x).float().reshape(B, T, self.spinor_heads, 3))
        s_sp = s0_sp
        p_sp = torch.ones((B, T, self.spinor_heads, 1), device=tokens.device, dtype=torch.float32)
        m_sp = s0_sp
        x = x.float()
        max_nrm_err = 0.0
        max_rms = 0.0
        for idx, blk in enumerate(self.blocks):
            x, s_sp, p_sp, m_sp, rms_i = blk.forward_stream_chunk(x, s_sp, p_sp, m_sp, s0_sp, state[idx])
            ne = float((s_sp.norm(dim=-1) - 1.0).abs().max().item())
            if ne > max_nrm_err:
                max_nrm_err = ne
            if rms_i > max_rms:
                max_rms = rms_i
        logits = F.linear(self.norm_f(x).to(w_emb.dtype), w_emb) * (1.0 / float(self.width_mult))
        return {"logits": logits, "max_spinor_norm_err": max_nrm_err, "max_state_rms": max_rms}

    def avg_sink_mass(self) -> float:
        vals = [blk.flat_mixer.last_sink_mass for blk in self.blocks if isinstance(blk.flat_mixer, BandedSinkSharedKVWindow)]
        return float(np.mean(vals)) if vals else 0.0


# =============================================================================
# 3. Dedicated Rescue Optimizer (Unit-S^2 Retraction + Conservative Physics-Rate LR)
# =============================================================================

_RATE_1D_PATTERNS = ("raw_a", "raw_b", "raw_lam", "raw_zeta", "ext_sp", "ext_loc", "sp_ext", "ffn_b_", "copy_ro_logit")


class RescueHybridMuonAdamW:
    """Clean extension of `NameRoutedMuPHybridMuonAdamW` adding:
      - Separate `embed_lr` (`0.008 * mult` on unit-S^2 embed -> <= 0.7 deg turn/step, 0 WD + S^2 retraction!)
      - Separate `rate_lr` (`0.003 * mult` on `raw_a/b/lam/zeta/ext/ffn_b` so rapidity never creeps to 55% cap!)
    """

    def __init__(
        self, model: nn.Module, base_lr: float, muon_lr: float, embed_lr: float, rate_lr: float,
        wd: float = 0.05, momentum: float = 0.95,
    ):
        self.model = model
        self.retract_s2 = bool(getattr(model, "unit_s2_embed", False))
        self.muon_params: List[Tuple[str, nn.Parameter, float]] = []
        self.muon_bufs: List[torch.Tensor] = []
        self.base_lr = float(base_lr)
        self.muon_lr_raw = float(muon_lr)
        ds = float(getattr(model, "depth_scale", 1.0))
        m = max(1e-6, float(getattr(model, "width_mult", 1.0)))
        self.muon_lr_base = float(muon_lr) * ds
        self.wd = float(wd)
        self.muon_momentum = float(momentum)
        self.cur_lr_scale = 1.0

        adam_embed, adam_gate2d, adam_rate1d, adam_block1d, adam_root1d = [], [], [], [], []
        seen = set()
        for name, p in model.named_parameters():
            if not p.requires_grad or id(p) in seen:
                continue
            seen.add(id(p))
            route = _c2.classify_param_route(name, p)
            if route == "muon_2d":
                d_out, d_in = p.shape
                self.muon_params.append((name, p, math.sqrt(float(d_out) / float(d_in))))
                self.muon_bufs.append(torch.zeros_like(p.data, dtype=torch.float32))
            elif route == "adam_embed":
                adam_embed.append(p)
            elif route == "adam_gate2d":
                adam_gate2d.append(p)
            elif any(tok in name for tok in _RATE_1D_PATTERNS):
                adam_rate1d.append(p)
            elif route == "adam_block1d":
                adam_block1d.append(p)
            else:
                adam_root1d.append(p)

        gate_wd = 0.01 * (m / max(ds, 1e-6))
        groups = []
        if adam_embed:
            groups.append({"params": adam_embed, "lr": embed_lr, "base_lr_g": embed_lr, "weight_decay": 0.0})
        if adam_gate2d:
            g_lr = base_lr * ds / m
            groups.append({"params": adam_gate2d, "lr": g_lr, "base_lr_g": g_lr, "weight_decay": gate_wd})
        if adam_rate1d:
            r_lr = rate_lr * ds
            groups.append({"params": adam_rate1d, "lr": r_lr, "base_lr_g": r_lr, "weight_decay": 0.0})
        if adam_block1d:
            b_lr = base_lr * ds
            groups.append({"params": adam_block1d, "lr": b_lr, "base_lr_g": b_lr, "weight_decay": 0.0})
        if adam_root1d:
            groups.append({"params": adam_root1d, "lr": base_lr, "base_lr_g": base_lr, "weight_decay": 0.0})
        use_cuda_fused = any(p.is_cuda for g in groups for p in g["params"])
        if use_cuda_fused:
            try:
                self.adam = torch.optim.AdamW(groups, betas=(0.9, 0.95), fused=True)
            except (TypeError, RuntimeError):
                self.adam = torch.optim.AdamW(groups, betas=(0.9, 0.95))
        else:
            self.adam = torch.optim.AdamW(groups, betas=(0.9, 0.95))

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
            pg["lr"] = pg["base_lr_g"] * self.cur_lr_scale

    @torch.no_grad()
    def step(self, scaler: Optional[torch.amp.GradScaler] = None):
        if scaler is not None and scaler.is_enabled():
            scaler.unscale_(self.adam)
            inv_s = 1.0 / max(float(scaler.get_scale()), 1e-12)
            for _n, p, _s in self.muon_params:
                if p.grad is not None:
                    p.grad.mul_(inv_s)
            scaler.step(self.adam)
            if all(p.grad is None or bool(torch.isfinite(p.grad).all().item()) for _n, p, _s in self.muon_params):
                self._muon_step()
            scaler.update()
        else:
            self.adam.step()
            self._muon_step()
        if self.retract_s2:
            self.model.retract_embed_s2()

    @torch.no_grad()
    def _muon_step(self):
        lr_m = self.muon_lr_base * self.cur_lr_scale
        wd_step = self.muon_lr_raw * self.cur_lr_scale * self.wd
        mu = self.muon_momentum
        for idx, (_nm, p, spec_sc) in enumerate(self.muon_params):
            if p.grad is None:
                continue
            g = p.grad.detach().float()
            buf = self.muon_bufs[idx]
            buf.mul_(mu).add_(g)
            orth = _fast_newton_schulz5(g.add(buf, alpha=mu), steps=5)
            if self.wd > 0.0:
                p.data.mul_(1.0 - wd_step)
            p.data.add_(orth.to(p.dtype), alpha=-(lr_m * spec_sc))


def build_r22_specs(smoke_test: bool = False) -> Dict[str, Dict[str, Any]]:
    base8 = _c2.build_8m_specs(smoke_test=smoke_test)
    if smoke_test:
        a_star = dict(
            arch="spinor_a_star", arm_id="A_star_RescuedSpinor_8M", n_layers=4, n_heads=24, n_ewald=8, n_delta=16,
            cluster_g=8, d_k=16, d_ff=72, d_ff_special=80, base_n_heads=24, depth_scale=1.0,
            special_idx=2, special_type="win_sink_id", n_copy_heads=8, window_size=64, win_qh=4, win_kvh=2, win_d_hd=16,
        )
        b_hyb = dict(
            arch="hybrid_b", arm_id="B_HybridFlatSpinor_8M", n_layers=4, d_model=72, base_d_model=72,
            flat_heads=2, d_k=16, d_v=24, spinor_heads=8, spinor_ewald=4, spinor_delta=4, spinor_g=4,
            d_ff=72, d_ff_special=100, depth_scale=1.0, special_idx=2, special_type="win_sink",
            window_size=64, win_qh=4, win_kvh=2, win_d_hd=16, calibrated_lr_mult=1.0,
        )
        return {
            "Legacy_Spinor_8M": dict(base8["Spinor_8M_L4_win1_sink"]),
            "C_FlatGDN_8M": dict(base8["FlatGDN_8M_DP2_win1_sink"], calibrated_lr_mult=1.0),
            "A_star_RescuedSpinor_8M": a_star,
            "B_HybridFlatSpinor_8M": b_hyb,
        }
    # Full 8M parameter-matched specs (all within <= 0.06% of C = 4,879,320 non-embed params!)
    a_star = dict(
        arch="spinor_a_star", arm_id="A_star_RescuedSpinor_8M", n_layers=4, n_heads=128, n_ewald=48, n_delta=80,
        cluster_g=16, d_k=48, d_ff=372, d_ff_special=544, base_n_heads=48, depth_scale=1.0,
        special_idx=2, special_type="win_sink_id", n_copy_heads=32, window_size=512, win_qh=8, win_kvh=4, win_d_hd=32,
    )
    # B: 4 flat DP2 heads + 32 Spinor S^2 heads (16 Ewald + 16 DP2 = 1x 48x48 matrix -> 4+1 = 5 DP2 matrices!)
    b_hyb = dict(
        arch="hybrid_b", arm_id="B_HybridFlatSpinor_8M", n_layers=4, d_model=384, base_d_model=384,
        flat_heads=4, d_k=48, d_v=48, spinor_heads=32, spinor_ewald=16, spinor_delta=16, spinor_g=16,
        d_ff=488, d_ff_special=716, depth_scale=1.0, special_idx=2, special_type="win_sink",
        window_size=512, win_qh=8, win_kvh=4, win_d_hd=32, calibrated_lr_mult=1.4142,
    )
    return {
        "Legacy_Spinor_8M": dict(base8["Spinor_8M_L4_win1_sink"]),
        "C_FlatGDN_8M": dict(base8["FlatGDN_8M_DP2_win1_sink"], calibrated_lr_mult=1.4142),
        "A_star_RescuedSpinor_8M": a_star,
        "B_HybridFlatSpinor_8M": b_hyb,
    }


def build_r22_model(cfg: Dict[str, Any], vocab_size: int = 8192) -> nn.Module:
    arch = cfg["arch"]
    if arch == "spinor_a_star":
        return RescuedSpinorLM(cfg, vocab_size=vocab_size, a_max=1.2)
    if arch == "hybrid_b":
        return HybridFlatSpinorLM(cfg, vocab_size=vocab_size)
    return _c2.build_model_from_spec(cfg, vocab_size=vocab_size)


def make_r22_optimizer(model: nn.Module, cfg: Dict[str, Any], lr_mult: float = 1.0):
    arch = cfg["arch"]
    eff = float(lr_mult) * float(cfg.get("calibrated_lr_mult", 1.0))
    if arch == "spinor_a_star":
        # Unit-S^2 embed_lr = 0.020 * eff -> 0.45..1.27 deg turn/step across [0.25x..0.71x] (~0.90 deg @ 0.50x)!
        # Physics rates at 0.004 * eff so a_rate doesn't creep to 55% cap; Muon/base scaled from legacy 0.032/0.016.
        return RescueHybridMuonAdamW(
            model, base_lr=0.016 * eff, muon_lr=0.032 * eff,
            embed_lr=0.020 * eff, rate_lr=0.004 * eff, wd=0.05,
        )
    if arch == "hybrid_b":
        return RescueHybridMuonAdamW(
            model, base_lr=0.004 * eff, muon_lr=0.028 * eff,
            embed_lr=0.004 * eff, rate_lr=0.002 * eff, wd=0.05,
        )
    return _c2.make_optimizer_for_spec(model, cfg, lr_mult=lr_mult)


# =============================================================================
# 4. Stage 0 Diagnostics: Token Identity Probe (t & t-1) + 4 QAT Tail Branches
# =============================================================================

@torch.no_grad()
def probe_block2_token_identity(
    model: nn.Module, val_wiki_x: torch.Tensor, device: torch.device, amp_ctx, max_positions: int = 10000,
) -> Dict[str, float]:
    """Opus R22 Stage 0 Probe: Decode current token `t` and previous token `t-1` at Block 2's
    window input by nearest tied embedding over up to 10,000 held-out positions."""
    model.eval()
    prev_ste = bool(getattr(model, "qat_ste_active", False))
    set_inplace_ste_active(model, False)
    B_v, T_v = val_wiki_x.shape
    is_sp = isinstance(model, (CrucibleSpinorLM, RescuedSpinorLM))

    # Build normalized tied-embedding lookup table [V, D]
    if is_sp:
        H = model.n_heads
        emb_u = normalize_s2(model.embed.weight.detach().float().reshape(model.vocab_size, H, 3)).reshape(model.vocab_size, 3 * H)
    else:
        emb_u = F.normalize(model.embed.weight.detach().float(), dim=-1)

    hit_cur = hit_prev = tot_cur = tot_prev = 0
    for bi in range(B_v):
        if tot_cur >= max_positions:
            break
        xt = val_wiki_x[bi : bi + 1].to(device)
        with amp_ctx():
            if isinstance(model, (RescuedSpinorLM, HybridFlatSpinorLM)):
                h_in = model(xt, return_block2_in=True)["block2_in"].float()
            elif isinstance(model, CrucibleSpinorLM):
                w_emb, h_raw = model._embed_and_readout(xt)
                s0 = normalize_s2(h_raw.reshape(1, T_v, model.n_heads, 3).float())
                s, p, m = s0, torch.ones((1, T_v, model.n_heads, 1), device=device), s0
                for idx in range(int(model.cfg.get("special_idx", 2))):
                    s, p, m = model.blocks[idx](s, p, m, (s0 if idx == 0 else s), s0, wy_mode=model.wy_mode)
                h_in = m.float()
            else:
                _, x = model._embed_and_readout(xt)
                for idx in range(int(model.cfg.get("special_idx", 2))):
                    x = model.blocks[idx](x, wy_mode=model.wy_mode)
                h_in = x.float()
        if is_sp:
            h_flat = h_in.reshape(T_v, 3 * model.n_heads)
        else:
            h_flat = F.normalize(h_in.reshape(T_v, model.d_model), dim=-1)
        preds = (h_flat @ emb_u.T).argmax(dim=-1)
        gt = xt[0]
        hit_cur += int((preds == gt).sum().item())
        tot_cur += T_v
        hit_prev += int((preds[1:] == gt[:-1]).sum().item())
        tot_prev += (T_v - 1)
    set_inplace_ste_active(model, prev_ste)
    return {
        "n_positions": int(tot_cur),
        "cur_tok_top1_pct": round(100.0 * hit_cur / max(1, tot_cur), 2),
        "prev_tok_top1_pct": round(100.0 * hit_prev / max(1, tot_prev), 2),
    }


def _set_ste_body_only(model: nn.Module) -> None:
    """Enable STE on all Linear body weights while leaving tied embed/readout in BF16 (Opus R22 Q3 Branch 3)."""
    set_inplace_ste_active(model, True)
    model.qat_ste_active = False  # Leaves `_embed_and_readout` in BF16!


def run_four_qat_tail_branches(
    base_sd: Dict[str, torch.Tensor], adam_sd: Dict[str, Any], muon_bufs: List[torch.Tensor],
    swa_sd: Optional[Dict[str, torch.Tensor]], cfg: Dict[str, Any], seed: int,
    tr_gpu_i16: torch.Tensor, val_sets, all_starts: np.ndarray, qat_start: int, total_steps: int,
    warmup_steps: int, quench_start: int, eff_B: int, micro_B: int, T_seq: int,
    device: torch.device, amp_ctx, scaler, lr_mult: float = 1.0,
) -> Dict[str, Any]:
    """Opus R22 Stage 0 QAT Causal Test: From the EXACT SAME 90% checkpoint, run 4 branches:
      1. `bf16_tail_ptq`: BF16 training tail (STE OFF) + SWA + PTQ Dual-D4 PC
      2. `ste_everywhere`: STE on body + tied embed/readout + SWA + PTQ Dual-D4 PC
      3. `ste_body_only_bf16_embed`: STE on body Linear layers ONLY (embed/readout BF16) + SWA + PTQ D4
      4. `swa_only_no_tail`: Evaluate 70%-90% SWA checkpoint immediately with ZERO extra steps
    """
    offs = torch.arange(T_seq + 1, device=device).unsqueeze(0)
    grad_accum = max(1, eff_B // micro_B)
    results: Dict[str, Any] = {}

    # Branch 4: SWA-only at 90%
    mdl0 = build_r22_model(cfg, 8192).to(device)
    attach_inplace_ste(mdl0); set_inplace_ste_active(mdl0, False)
    mdl0.load_state_dict(swa_sd if swa_sd is not None else base_sd, strict=True)
    mdl0.readout.weight = mdl0.embed.weight
    mdl0.wy_mode = "wy_ieee" if device.type == "cuda" else "seq"
    ev_swa90 = eval_per_domain_and_ptq(mdl0, val_sets, amp_ctx, do_ptq=True)
    results["branch4_swa_only_90pct"] = {"bf16": ev_swa90["bf16_bpb"], "d4": ev_swa90["d4_pc_bpb"], "d4_by_dom": ev_swa90["d4_by_dom"]}
    del mdl0

    for b_name, mode in (
        ("branch1_bf16_tail_ptq", "bf16"),
        ("branch2_ste_everywhere", "ste_all"),
        ("branch3_ste_body_bf16_embed", "ste_body"),
    ):
        mdl = build_r22_model(cfg, 8192).to(device)
        attach_inplace_ste(mdl); set_inplace_ste_active(mdl, False)
        mdl.load_state_dict(base_sd, strict=True)
        mdl.readout.weight = mdl.embed.weight
        mdl.wy_mode = "wy_train" if device.type == "cuda" else "seq"
        opt = make_r22_optimizer(mdl, cfg, lr_mult=lr_mult)
        opt.adam.load_state_dict(copy.deepcopy(adam_sd))
        for i, bf in enumerate(muon_bufs):
            opt.muon_bufs[i].copy_(bf.to(device))
        if mode == "ste_all":
            set_inplace_ste_active(mdl, True)
        elif mode == "ste_body":
            _set_ste_body_only(mdl)
        swa_t = SWAAccumulator()
        mdl.train()
        for step in range(qat_start, total_steps):
            opt.set_lr_factor(_trunk_wsd_lr_factor(step, total_steps, warmup_steps, quench_start, min_ratio=0.05))
            opt.zero_grad(set_to_none=True)
            for ga in range(grad_accum):
                st_sl = torch.from_numpy(all_starts[step, ga * micro_B : (ga + 1) * micro_B]).to(device)
                seq = (tr_gpu_i16[st_sl.unsqueeze(1) + offs].to(torch.int64) & 0xFFFF)
                with amp_ctx():
                    loss = F.cross_entropy(mdl(seq[:, :-1])["logits"].float().reshape(-1, 8192), seq[:, 1:].reshape(-1)) / float(grad_accum)
                scaler.scale(loss).backward()
            _clip_grad_norm(mdl.parameters(), 1.0, device)
            opt.step(scaler)
            if (step - qat_start) % max(1, (total_steps - qat_start) // 6) == 0 or step == total_steps - 1:
                swa_t.update(mdl)
        mdl.wy_mode = "wy_ieee" if device.type == "cuda" else "seq"
        ev_fin = eval_per_domain_and_ptq(mdl, val_sets, amp_ctx, do_ptq=True)
        if swa_t.n > 0:
            swa_t.apply_to(mdl)
        ev_swa = eval_per_domain_and_ptq(mdl, val_sets, amp_ctx, do_ptq=True)
        results[b_name] = {
            "final_d4": ev_fin["d4_pc_bpb"],
            "swa_bf16": ev_swa["bf16_bpb"],
            "swa_d4": ev_swa["d4_pc_bpb"],
            "delta_vs_90_d4": round(ev_swa["d4_pc_bpb"] - ev_swa90["d4_pc_bpb"], 4),
            "d4_by_dom": ev_swa["d4_by_dom"],
        }
        del mdl, opt, swa_t
    return results


# =============================================================================
# 5. Core Training Loop (Crash-Safe, Supports BF16-Tail + Optional STE Tail)
# =============================================================================

@torch.no_grad()
def eval_r22_cap_and_repeat(model: nn.Module, val_wiki, amp_ctx, smoke_test: bool) -> Dict[str, float]:
    """Computes `cap_active_pct` (supporting BOTH `CrucibleSpinorLM` and `RescuedSpinorLM`),
    `sink_off_mass_pct`, and natural-language repeat induction (`rep_within_dbpb`, `rep_beyond_dbpb`)."""
    if isinstance(model, CrucibleSpinorLM):
        return eval_cap_and_repeat(model, val_wiki, amp_ctx, smoke_test)
    model.eval()
    prev_ste = bool(getattr(model, "qat_ste_active", False))
    set_inplace_ste_active(model, False)
    xv, _yv, bpt = val_wiki
    cap_pct = 0.0
    if isinstance(model, RescuedSpinorLM):
        xp = xv[: min(4, xv.shape[0]), : min(128, xv.shape[1])]
        B, T = xp.shape; H = model.n_heads
        s0 = normalize_s2(model.embed(xp).reshape(B, T, H, 3).float())
        s, p, m = s0, torch.ones((B, T, H, 1), device=xp.device), s0
        n_gt = n_tot = 0
        wy_eval = "wy_ieee" if xv.device.type == "cuda" else "seq"
        for idx, blk in enumerate(model.blocks):
            ha = s0 if idx == 0 else s
            rs = float(blk.depth_scale)
            if blk.glial_type == "win_sink_id":
                asp, out_w, cg = blk.glial.forward_with_id(s, m, s0, wy_mode=wy_eval)
            else:
                asp = blk.glial(s, m, wy_mode=wy_eval)
                out_w = cg = None
            he = bound_field_so3(asp.float() + F.softplus(blk.raw_zeta_sp.float()).clamp(0, 1.5).view(1, 1, H, 1) * s0 + blk.ext_sp.float().view(1, 1, -1, 1) * ha, blk.h_max)
            u = (rs * F.softplus(blk.raw_a_sp.float())).view(1, 1, H, 1) * he.norm(dim=-1, keepdim=True)
            n_gt += int((u > blk.a_max).sum().item()); n_tot += int(u.numel())
            sh, ph, mh = blk._tick(s, p, asp, ha, s0, "sp")
            if out_w is not None:
                sh, ph, mh, _ = blk._slerp_assign_copy(sh, ph, out_w, cg)
            hnl = blk._apply_ffn(mh, asp.dtype)
            he2 = bound_field_so3(hnl.float() + F.softplus(blk.raw_zeta_loc.float()).clamp(0, 1.5).view(1, 1, H, 1) * s0 + blk.ext_loc.float().view(1, 1, -1, 1) * sh, blk.h_max)
            u2 = (rs * F.softplus(blk.raw_a_loc.float())).view(1, 1, H, 1) * he2.norm(dim=-1, keepdim=True)
            n_gt += int((u2 > blk.a_max).sum().item()); n_tot += int(u2.numel())
            s, p, m = blk._tick(sh, ph, hnl, sh, s0, "loc")
        cap_pct = 100.0 * n_gt / max(1, n_tot)
    out = {"cap_active_pct": round(cap_pct, 2), "sink_off_mass_pct": round(100.0 * model.avg_sink_mass(), 2)}
    if smoke_test or xv.shape[1] < 1024:
        out["rep_within_dbpb"] = 0.0; out["rep_beyond_dbpb"] = 0.0
        set_inplace_ste_active(model, prev_ste)
        return out
    nw = min(8, xv.shape[0]); Lp = 192
    for lbl, dist in (("rep_within_dbpb", 320), ("rep_beyond_dbpb", 640)):
        xs = xv[:nw].clone()
        xs[:, 64 + dist : 64 + dist + Lp] = xs[:, 64 : 64 + Lp]
        with amp_ctx():
            lg = model(xs)["logits"].float()
        n1 = float(F.cross_entropy(lg[:, 64 : 64 + Lp - 1].reshape(-1, lg.shape[-1]), xs[:, 65 : 64 + Lp].reshape(-1)).item())
        n2 = float(F.cross_entropy(lg[:, 64 + dist : 64 + dist + Lp - 1].reshape(-1, lg.shape[-1]), xs[:, 65 + dist : 64 + dist + Lp].reshape(-1)).item())
        out[lbl] = round((n2 - n1) / (math.log(2.0) * bpt), 4)
    set_inplace_ste_active(model, prev_ste)
    return out


def train_r22_arm(
    stage_tag: str, cfg: Dict[str, Any], seed: int, tr_gpu_i16: torch.Tensor, val_sets,
    device: torch.device, amp_ctx, scaler, steps: int, eff_B: int, micro_B: int, T_seq: int,
    out_dir: str, mirror_dir: str, ckpt_every: int, smoke_test: bool,
    lr_mult: float = 1.0, use_ste_tail: bool = False, stop_at_90_for_stage0: bool = False,
    run_id_probe: bool = False, run_tag_extra: str = "",
) -> Dict[str, Any]:
    run_key = f"{stage_tag}:{cfg['arm_id']}{run_tag_extra}:s{seed}:st{steps}:lrm{lr_mult:.4f}:ste{int(use_ste_tail)}"
    ck_path = os.path.join(out_dir, "active_r22_ckpt.pt")
    torch.manual_seed(seed); np.random.seed(seed)
    rng = np.random.default_rng(seed + 15300)  # Exact same data order as Step 1.5c!
    mdl = build_r22_model(cfg, 8192).to(device)
    attach_inplace_ste(mdl); set_inplace_ste_active(mdl, False)
    mdl.wy_mode = "wy_train" if device.type == "cuda" else "seq"
    ps = _count_params_split(mdl)
    opt = make_r22_optimizer(mdl, cfg, lr_mult=lr_mult)
    swa, swa_tail = SWAAccumulator(), SWAAccumulator()

    warmup_steps = 1 if smoke_test else min(125, max(10, int(0.05 * steps)))
    quench_start = max(warmup_steps + 1, int(0.75 * steps))
    qat_start = max(2, int(0.90 * steps))
    swa_start = max(0, int(0.78 * qat_start))
    grad_accum = max(1, eff_B // micro_B)
    eval_pts = {min(steps - 1, max(0, int(round(f * steps)) - 1)): lbl for f, lbl in ((0.10, "10%"), (0.30, "30%"), (0.50, "50%"), (0.75, "75%"))}
    curve: Dict[str, Any] = {}
    start_step = 0
    elapsed_prev = 0.0

    ck = _c2.load_rolling_ckpt(ck_path, mirror_dir, run_key)
    if ck is not None:
        mdl.load_state_dict(ck["model_sd"], strict=True)
        mdl.readout.weight = mdl.embed.weight
        set_inplace_ste_active(mdl, bool(ck.get("ste_active", False)))
        opt.adam.load_state_dict(ck["adam_sd"])
        for i, bf in enumerate(ck["muon_bufs"]):
            opt.muon_bufs[i].copy_(bf.to(device))
        swa.n = int(ck["swa_n"]); swa.acc = None if ck["swa_acc"] is None else {k: v.to(device) for k, v in ck["swa_acc"].items()}
        swa_tail.n = int(ck["swa_qat_n"]); swa_tail.acc = None if ck["swa_qat_acc"] is None else {k: v.to(device) for k, v in ck["swa_qat_acc"].items()}
        curve = dict(ck["curve"]); start_step = int(ck["step_next"]); elapsed_prev = float(ck["elapsed_s"])
        print(f"  [Resume {run_key}] Restored step {start_step}/{steps}", flush=True)

    max_ps = int(tr_gpu_i16.numel()) - T_seq - 1
    all_starts = rng.integers(0, max_ps, size=(steps, eff_B))
    offs = torch.arange(T_seq + 1, device=device).unsqueeze(0)
    end_loop = qat_start if stop_at_90_for_stage0 else steps
    t0 = time.perf_counter()
    any_nan = False
    mdl.train()
    for step in range(start_step, end_loop):
        if step == qat_start:
            cur_sd = {k: v.detach().cpu().clone() for k, v in mdl.state_dict().items()}
            if swa.n > 0:
                swa.apply_to(mdl)
            mdl.wy_mode = "wy_ieee" if device.type == "cuda" else "seq"
            curve["90%"] = eval_per_domain_and_ptq(mdl, val_sets, amp_ctx, do_ptq=True)
            mdl.load_state_dict(cur_sd, strict=True)
            mdl.readout.weight = mdl.embed.weight
            mdl.wy_mode = "wy_train" if device.type == "cuda" else "seq"
            if use_ste_tail:
                set_inplace_ste_active(mdl, True)
            mdl.train()

        opt.set_lr_factor(_trunk_wsd_lr_factor(step, steps, warmup_steps, quench_start, min_ratio=0.05))
        opt.zero_grad(set_to_none=True)
        for ga in range(grad_accum):
            st_sl = torch.from_numpy(all_starts[step, ga * micro_B : (ga + 1) * micro_B]).to(device)
            seq = (tr_gpu_i16[st_sl.unsqueeze(1) + offs].to(torch.int64) & 0xFFFF)
            with amp_ctx():
                loss = F.cross_entropy(mdl(seq[:, :-1])["logits"].float().reshape(-1, 8192), seq[:, 1:].reshape(-1)) / float(grad_accum)
            if not torch.isfinite(loss):
                any_nan = True
                break
            scaler.scale(loss).backward()
        if any_nan:
            print(f"  [NaN DETECTED] {run_key} diverged at step {step}!", flush=True)
            break
        _clip_grad_norm(mdl.parameters(), 1.0, device)
        opt.step(scaler)

        if step in eval_pts:
            mdl.wy_mode = "wy_ieee" if device.type == "cuda" else "seq"
            curve[eval_pts[step]] = eval_per_domain_and_ptq(mdl, val_sets, amp_ctx, do_ptq=False)
            mdl.wy_mode = "wy_train" if device.type == "cuda" else "seq"
            mdl.train()
        if step < qat_start and step >= swa_start and (step % max(1, (qat_start - swa_start) // 10) == 0 or step == qat_start - 1):
            swa.update(mdl)
        if step >= qat_start and ((step - qat_start) % max(1, (steps - qat_start) // 6) == 0 or step == steps - 1):
            swa_tail.update(mdl)
        step_done = step + 1
        if (not smoke_test) and (step_done < end_loop) and ckpt_every > 0 and (step_done % ckpt_every == 0):
            _c2.save_rolling_ckpt(ck_path, mirror_dir, run_key, step_done, mdl, opt, swa, swa_tail, curve, elapsed_prev + (time.perf_counter() - t0))

    if device.type == "cuda":
        torch.cuda.synchronize()
    wall_s = round(elapsed_prev + (time.perf_counter() - t0), 2)
    tok_s = round((max(1, end_loop) * eff_B * T_seq) / max(wall_s, 1e-6), 1)
    _c2.clear_rolling_ckpt(ck_path, mirror_dir)

    if stop_at_90_for_stage0:
        base_sd = {k: v.detach().cpu().clone() for k, v in mdl.state_dict().items()}
        adam_sd = {
            "param_groups": [dict(pg) for pg in opt.adam.state_dict()["param_groups"]],
            "state": {pk: {sk: (sv.detach().cpu().clone() if isinstance(sv, torch.Tensor) else sv) for sk, sv in pv.items()} for pk, pv in opt.adam.state_dict()["state"].items()},
        }
        muon_bufs = [b.detach().cpu().clone() for b in opt.muon_bufs]
        swa_sd = None
        if swa.n > 0:
            swa.apply_to(mdl)
            swa_sd = {k: v.detach().cpu().clone() for k, v in mdl.state_dict().items()}
        mdl.wy_mode = "wy_ieee" if device.type == "cuda" else "seq"
        id_probe = probe_block2_token_identity(mdl, val_sets["wiki"][0], device, amp_ctx, max_positions=(256 if smoke_test else 10000))
        tail_res = run_four_qat_tail_branches(
            base_sd, adam_sd, muon_bufs, swa_sd, cfg, seed, tr_gpu_i16, val_sets, all_starts,
            qat_start, steps, warmup_steps, quench_start, eff_B, micro_B, T_seq, device, amp_ctx, scaler, lr_mult=lr_mult,
        )
        del mdl, opt, swa, swa_tail, base_sd, adam_sd, muon_bufs, swa_sd
        return {
            "arm_id": cfg["arm_id"], "seed": seed, "any_nan": any_nan, "wall_s": wall_s, "tok_s": tok_s,
            "block2_token_identity_probe": id_probe, "qat_4branch_audit": tail_res,
        }

    if any_nan:
        del mdl, opt, swa, swa_tail
        return {
            "arm_id": cfg["arm_id"], "arch": cfg["arch"], "seed": seed, "lr_mult": round(float(lr_mult), 4),
            "params_non_embed": ps["non_embed"], "params_total": ps["total"], "any_nan": True,
            "train_wall_s": wall_s, "train_tok_s": tok_s, "curve": curve,
            "slope_30_to_75": None, "final_bf16": None, "final_d4": None, "final_by_dom": {},
            "cap_active_pct": None, "sink_off_mass_pct": None, "rep_within_dbpb": None, "rep_beyond_dbpb": None,
        }

    mdl.wy_mode = "wy_ieee" if device.type == "cuda" else "seq"
    ev_fin = eval_per_domain_and_ptq(mdl, val_sets, amp_ctx, do_ptq=True)
    if swa_tail.n > 0:
        swa_tail.apply_to(mdl)
    ev_swa = eval_per_domain_and_ptq(mdl, val_sets, amp_ctx, do_ptq=True)
    extra = eval_r22_cap_and_repeat(mdl, val_sets["wiki"], amp_ctx, smoke_test=smoke_test)
    id_probe = probe_block2_token_identity(mdl, val_sets["wiki"][0], device, amp_ctx, max_positions=(256 if smoke_test else 10000)) if run_id_probe else None
    del mdl, opt, swa, swa_tail

    b30 = curve.get("30%", {}).get("bf16_bpb", ev_fin["bf16_bpb"])
    b75 = curve.get("75%", curve.get("50%", {})).get("bf16_bpb", ev_fin["bf16_bpb"])
    rec = {
        "arm_id": cfg["arm_id"], "arch": cfg["arch"], "seed": int(seed), "lr_mult": round(float(lr_mult), 4),
        "use_ste_tail": bool(use_ste_tail), "params_non_embed": ps["non_embed"], "params_total": ps["total"],
        "any_nan": False, "train_wall_s": wall_s, "train_tok_s": tok_s, "curve": curve,
        "slope_30_to_75": round(b75 - b30, 4),
        "final_no_swa_d4": ev_fin["d4_pc_bpb"],
        "final_bf16": ev_swa["bf16_bpb"], "final_d4": ev_swa["d4_pc_bpb"], "final_by_dom": ev_swa["d4_by_dom"],
        **extra, "block2_token_identity_probe": id_probe,
    }
    print(
        f"  [{stage_tag} {cfg['arm_id']:26s} s{seed} lrm={lr_mult:.4f}] {tok_s:6.0f} tok/s | 75%={b75:.4f} | "
        f"final_D4={ev_swa['d4_pc_bpb']:.4f} (BF16={ev_swa['bf16_bpb']:.4f}) | slope={rec['slope_30_to_75']:+.4f} | "
        f"cap={extra['cap_active_pct']:.1f}% | rep_in={extra['rep_within_dbpb']:+.4f}",
        flush=True,
    )
    return rec


def run_s3_8seed_test(
    arm_tag: str, cfg_s3: Dict[str, Any], device: torch.device, amp_ctx, scaler, smoke_test: bool, lr_mult: float = 1.0,
) -> Dict[str, Any]:
    """Exact Crucible v2 Suite 4B 8-seed 50%-distractor S_3 test (L_train=32 -> L=128,256,512,1024,2048)."""
    s3_steps = 4 if smoke_test else 800
    s3_seeds = [42, 43] if smoke_test else list(range(42, 50))
    B_s3 = 16 if smoke_test else 32
    L_tr = 16 if smoke_test else 32
    eval_Ls = (32, 64, 128) if smoke_test else (128, 256, 512, 1024, 2048)
    runs = []
    for sd in s3_seeds:
        torch.manual_seed(sd); rng_s = np.random.default_rng(sd + 4900)
        mdl = build_r22_model(cfg_s3, vocab_size=16).to(device)
        mdl.wy_mode = "wy_train" if device.type == "cuda" else "seq"
        opt = make_r22_optimizer(mdl, cfg_s3, lr_mult=lr_mult)
        mdl.train()
        for step in range(s3_steps):
            opt.set_lr_factor(wsd_lr_factor(step, s3_steps, warmup_frac=0.05, quench_start=0.75, min_ratio=0.05))
            xs, ys = sample_distractor_s3_batch(B_s3, L_tr, rng_s, distractor_prob=0.5)
            xs, ys = xs.to(device), ys.to(device)
            opt.zero_grad(set_to_none=True)
            with amp_ctx():
                loss = F.cross_entropy(mdl(xs)["logits"][:, :, :6].float().reshape(-1, 6), ys.reshape(-1))
            scaler.scale(loss).backward(); _clip_grad_norm(mdl.parameters(), 1.0, device); opt.step(scaler)
        mdl.eval(); mdl.wy_mode = "wy_ieee" if device.type == "cuda" else "seq"
        row: Dict[str, Any] = {"arm_id": arm_tag, "seed": sd}
        with torch.no_grad():
            for L_ev in eval_Ls:
                xe, ye = sample_distractor_s3_batch(16 if smoke_test else 32, L_ev, np.random.default_rng(88000 + L_ev + sd), distractor_prob=0.5)
                xe, ye = xe.to(device), ye.to(device)
                with amp_ctx():
                    pr = mdl(xe)["logits"][:, :, :6].argmax(-1)
                row[f"L{L_ev}"] = round(100.0 * float((pr == ye).float().mean().item()), 2)
        runs.append(row)
        del mdl, opt
    key128 = f"L{eval_Ls[0]}"
    keymax = f"L{eval_Ls[-1]}"
    v128 = [r[key128] for r in runs]
    vmax = [r[keymax] for r in runs]
    summary = {
        "arm_id": arm_tag, "eval_Ls": list(eval_Ls), "runs": runs,
        "l128_mean": round(float(np.mean(v128)), 2), "l128_median": round(float(np.median(v128)), 2),
        "l128_ge90": sum(1 for v in v128 if v >= 90.0),
        "lmax_mean": round(float(np.mean(vmax)), 2), "lmax_median": round(float(np.median(vmax)), 2),
    }
    print(f"  [S3-Distr 8-Seed {arm_tag:22s}] {key128}: mean={summary['l128_mean']:.1f}% med={summary['l128_median']:.1f}% >=90:{summary['l128_ge90']}/{len(runs)} | {keymax}: mean={summary['lmax_mean']:.1f}%", flush=True)
    return summary


# =============================================================================
# 6. Pre-Registered Opus Round 22 Decision Gate (Zero Wiggle Room)
# =============================================================================

def evaluate_opus_r22_decision_gate(
    a_runs: List[Dict[str, Any]], b_runs: List[Dict[str, Any]], b_s3: Dict[str, Any],
    c_ref: Dict[str, Any] = C_REF_8M,
) -> Dict[str, Any]:
    """Hard-coded Opus Round 22 PASS / KILL / IN_BETWEEN gate (zero sunk-cost wiggle room)."""
    c_d4 = float(c_ref["mean_d4"])
    c_tok = float(c_ref["tok_s"])
    c_dom = c_ref["dom_d4"]

    # --- A* vs C ---
    a_any_nan = (not a_runs) or any(bool(r.get("any_nan")) or (r.get("final_d4") is None) for r in a_runs)
    if a_any_nan:
        a_status = "KILL"
        a_metrics = {"any_nan": True, "reasons": ["diverged_or_missing_seed"]}
    else:
        a_d4s = [float(r["final_d4"]) for r in a_runs]
        a_mean = float(np.mean(a_d4s))
        a_sd = float(np.std(a_d4s, ddof=1)) if len(a_d4s) >= 2 else 0.0
        a_delta = a_mean - c_d4
        a_slope = float(np.mean([float(r["slope_30_to_75"]) for r in a_runs]))
        a_rep = float(np.mean([float(r["rep_within_dbpb"]) for r in a_runs]))
        a_tok = float(np.mean([float(r["train_tok_s"]) for r in a_runs]))
        a_dom_gaps = {
            dm: round(float(np.mean([float(r["final_by_dom"][dm]) for r in a_runs])) - float(c_dom[dm]), 4)
            for dm in ("wiki", "code", "math")
        }
        a_max_dom = max(a_dom_gaps.values())
        a_pass_checks = {
            "delta_le_0p03": a_delta <= 0.030,
            "sd_le_0p035": a_sd <= 0.035,
            "slope_le_m0p10": a_slope <= -0.100,
            "rep_in_le_m0p45": a_rep <= -0.450,
            "max_dom_gap_le_0p06": a_max_dom <= 0.060,
            "no_nan": True,
            "tok_s_ge_75pct_C": a_tok >= 0.75 * c_tok,
        }
        a_kill_checks = {
            "delta_ge_0p06": a_delta >= 0.060,
            "sd_gt_0p05": a_sd > 0.050,
            "slope_gt_m0p07": a_slope > -0.070,
        }
        if any(a_kill_checks.values()):
            a_status = "KILL"
        elif all(a_pass_checks.values()):
            a_status = "PASS"
        else:
            a_status = "IN_BETWEEN"
        a_metrics = {
            "any_nan": False, "mean_d4": round(a_mean, 4), "sd_d4": round(a_sd, 4),
            "delta_vs_C": round(a_delta, 4), "slope_30_to_75": round(a_slope, 4),
            "rep_within_dbpb": round(a_rep, 4), "dom_gaps_vs_C": a_dom_gaps,
            "tok_s_mean": round(a_tok, 1), "tok_s_ratio_C": round(a_tok / c_tok, 3),
            "pass_checks": a_pass_checks, "kill_checks": a_kill_checks,
        }

    # --- B vs C ---
    b_s3_128 = float(b_s3["l128_mean"])
    if b_s3_128 < 62.0:
        b_status = "KILL"
        b_metrics = {"s3_l128_mean": b_s3_128, "lm_skipped_due_to_s3_kill": True, "reasons": ["s3_below_62_kill_bar"]}
    elif (not b_runs) or any(bool(r.get("any_nan")) or (r.get("final_d4") is None) for r in b_runs):
        b_status = "KILL"
        b_metrics = {"s3_l128_mean": b_s3_128, "any_nan": True, "reasons": ["diverged_or_missing_seed"]}
    else:
        b_d4s = [float(r["final_d4"]) for r in b_runs]
        b_mean = float(np.mean(b_d4s))
        b_sd = float(np.std(b_d4s, ddof=1)) if len(b_d4s) >= 2 else 0.0
        b_delta = b_mean - c_d4
        if b_delta >= 0.030:
            b_status = "KILL"
        elif b_s3_128 >= 67.0 and b_delta <= 0.010:
            b_status = "ADOPT"
        else:
            b_status = "IN_BETWEEN_ADOPT_IF_S3_GE_72" if b_s3_128 >= 72.0 else "IN_BETWEEN_TAKE_C"
        b_metrics = {
            "s3_l128_mean": b_s3_128, "any_nan": False, "mean_d4": round(b_mean, 4),
            "sd_d4": round(b_sd, 4), "delta_vs_C": round(b_delta, 4),
            "tok_s_mean": round(float(np.mean([float(r["train_tok_s"]) for r in b_runs])), 1),
        }

    # --- Final Verdict ---
    if a_status == "PASS":
        verdict = "CONTINUE_SPINOR_A_STAR_24M_CONFIRM"
    elif a_status == "IN_BETWEEN":
        verdict = "RUN_24M_2500ST_TIEBREAKER_A_STAR"
    elif b_status in ("ADOPT", "IN_BETWEEN_ADOPT_IF_S3_GE_72"):
        verdict = "PIVOT_TO_HYBRID_B"
    else:
        verdict = "PIVOT_TO_FLAT_C_PLUS_BRAIN_OS"

    return {"a_star_status": a_status, "a_star_metrics": a_metrics, "b_status": b_status, "b_metrics": b_metrics, "verdict": verdict}


def verify_r22_invariants(device: torch.device, smoke_test: bool) -> Dict[str, Any]:
    """Verify exact parameter matching (< 0.5%), O(1) streaming parity (< 1e-6), unit-S^2 embed norm,
    and FFN parity break on A* & B before spending GPU hours."""
    specs = build_r22_specs(smoke_test=False)
    ne = {}
    for k, cfg in specs.items():
        m = build_r22_model(cfg, 8192)
        ne[k] = _count_params_split(m)["non_embed"]
        del m
    spread_pct = round(100.0 * (max(ne.values()) - min(ne.values())) / float(ne["C_FlatGDN_8M"]), 3)
    assert spread_pct < 0.50, f"8M non-embed spread {spread_pct}% >= 0.50%: {ne}"

    sm = build_r22_specs(smoke_test=True)
    stream_errs = {}
    for k in ("A_star_RescuedSpinor_8M", "B_HybridFlatSpinor_8M"):
        torch.manual_seed(2201)
        mdl = build_r22_model(sm[k], 128).to(device).eval()
        mdl.wy_mode = "seq"
        xt = torch.randint(0, 128, (2, 160), device=device)
        with torch.no_grad():
            ref = mdl(xt)["logits"].float()
            st = mdl.init_stream_state(2, device)
            outs = [mdl.forward_stream_chunk(xt[:, p : p + 48], st)["logits"].float() for p in range(0, 160, 48)]
            got = torch.cat(outs, dim=1)
            err = float((ref - got).abs().max().item())
        assert err < 1e-5, f"{k} O(1) stream parity failed: {err}"
        stream_errs[k] = float(f"{err:.2e}")
        if k == "A_star_RescuedSpinor_8M":
            w_n = mdl.embed.weight.detach().float().reshape(128, mdl.n_heads, 3).norm(dim=-1)
            emb_err = float((w_n - 1.0).abs().max().item())
            assert emb_err < 1e-5, f"A* unit-S^2 embed norm err {emb_err}"
            # Verify centred-bias breaks parity once bias != 0
            mdl.blocks[0].ffn_b_g.data.fill_(0.25)
            m_r = torch.randn(1, 4, mdl.n_heads, 3, device=device)
            fp = mdl.blocks[0]._apply_ffn(m_r, torch.float32)
            fn = mdl.blocks[0]._apply_ffn(-m_r, torch.float32)
            odd_norm = float((fp - fn).abs().max().item())
            assert odd_norm > 1e-3, f"A* FFN failed to break parity: {odd_norm}"
        del mdl
    # Unit-test all 4 Opus R22 decision-gate paths before burning GPU hours
    def _mk_r(d4, sl=-0.16, rep=-0.55, tok=48000.0, nan=False):
        return {
            "any_nan": nan, "final_d4": None if nan else d4, "slope_30_to_75": sl,
            "rep_within_dbpb": rep, "train_tok_s": tok,
            "final_by_dom": {"wiki": d4 + 0.09, "code": d4 + 0.09, "math": d4 - 0.17},
        }
    g1 = evaluate_opus_r22_decision_gate([_mk_r(1.275), _mk_r(1.280), _mk_r(1.282)], [_mk_r(1.260)], {"l128_mean": 70.0})
    assert g1["a_star_status"] == "PASS" and g1["verdict"] == "CONTINUE_SPINOR_A_STAR_24M_CONFIRM", g1
    g2 = evaluate_opus_r22_decision_gate([_mk_r(1.330), _mk_r(1.340), _mk_r(1.350)], [_mk_r(1.260), _mk_r(1.262), _mk_r(1.264)], {"l128_mean": 71.0})
    assert g2["a_star_status"] == "KILL" and g2["b_status"] == "ADOPT" and g2["verdict"] == "PIVOT_TO_HYBRID_B", g2
    g3 = evaluate_opus_r22_decision_gate([_mk_r(1.270, nan=True)], [], {"l128_mean": 58.0})
    assert g3["a_star_status"] == "KILL" and g3["b_status"] == "KILL" and g3["verdict"] == "PIVOT_TO_FLAT_C_PLUS_BRAIN_OS", g3
    g4 = evaluate_opus_r22_decision_gate([_mk_r(1.300), _mk_r(1.305), _mk_r(1.302)], [_mk_r(1.275)], {"l128_mean": 65.0})
    assert g4["a_star_status"] == "IN_BETWEEN" and g4["verdict"] == "RUN_24M_2500ST_TIEBREAKER_A_STAR", g4

    return {
        "non_embed_8m": ne,
        "non_embed_spread_pct": spread_pct,
        "stream_o1_errs": stream_errs,
        "a_star_unit_s2_err": float(f"{emb_err:.2e}"),
        "a_star_ffn_odd_norm": round(odd_norm, 4),
        "gate_unit_tests_passed": 4,
    }


def render_r22_summary_plot(payload: Dict[str, Any], out_png: str) -> None:
    """Render a crisp 6-panel visual dashboard of Step 1.5c-R Stages 0, 1, and 2."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.5), dpi=150)
    fig.patch.set_facecolor("#0f172a")
    for ax in axes.flat:
        ax.set_facecolor("#1e293b")
        ax.tick_params(colors="#e2e8f0", labelsize=8.5)
        for sp in ax.spines.values():
            sp.set_color("#475569")
        ax.title.set_color("#f8fafc")
        ax.xaxis.label.set_color("#cbd5e1")
        ax.yaxis.label.set_color("#cbd5e1")

    # Panel 1: Stage 0 Block-2 Token Identity Probe (t and t-1)
    ax = axes[0, 0]
    s0 = payload.get("stage_0", {})
    labels_p, cur_v, prev_v = [], [], []
    for k, lbl in (("Legacy_Spinor_8M", "Legacy Spinor"), ("C_FlatGDN_8M", "FlatGDN (C)")):
        if k in s0 and s0[k].get("block2_token_identity_probe"):
            p = s0[k]["block2_token_identity_probe"]
            labels_p.append(lbl); cur_v.append(p["cur_tok_top1_pct"]); prev_v.append(p["prev_tok_top1_pct"])
    s2 = payload.get("stage_2", {})
    for arr_k, lbl in (("a_star_runs", "A* Rescued"), ("b_hybrid_runs", "B Hybrid")):
        for r in s2.get(arr_k, []):
            if r.get("block2_token_identity_probe"):
                p = r["block2_token_identity_probe"]
                labels_p.append(lbl); cur_v.append(p["cur_tok_top1_pct"]); prev_v.append(p["prev_tok_top1_pct"])
                break
    if labels_p:
        x = np.arange(len(labels_p))
        ax.bar(x - 0.18, cur_v, 0.34, label="tok t top-1 (%)", color="#38bdf8")
        ax.bar(x + 0.18, prev_v, 0.34, label="tok t-1 top-1 (%)", color="#a78bfa")
        ax.set_xticks(x); ax.set_xticklabels(labels_p, rotation=15, ha="right")
        ax.legend(fontsize=8, facecolor="#0f172a", labelcolor="#f8fafc")
    ax.set_title("1. Block-2 Token Identity Probe (t & t-1)")
    ax.set_ylabel("Top-1 Accuracy (%)")

    # Panel 2: Stage 0 4-Branch QAT Causal Test (delta vs 90% SWA)
    ax = axes[0, 1]
    brs = [
        ("branch1_bf16_tail_ptq", "BF16+PTQ"),
        ("branch2_ste_everywhere", "STE All"),
        ("branch3_ste_body_bf16_embed", "STE Body"),
    ]
    if s0:
        x = np.arange(len(brs))
        for idx_m, (mk, lbl, col) in enumerate((("Legacy_Spinor_8M", "Legacy Spinor", "#f97316"), ("C_FlatGDN_8M", "FlatGDN (C)", "#34d399"))):
            qa = s0.get(mk, {}).get("qat_4branch_audit", {})
            vals = [qa.get(bk, {}).get("delta_vs_90_d4", 0.0) for bk, _ in brs]
            ax.bar(x + (idx_m - 0.5) * 0.36, vals, 0.34, label=lbl, color=col)
        ax.axhline(0.0, color="#94a3b8", ls="--", lw=0.8)
        ax.set_xticks(x); ax.set_xticklabels([b[1] for b in brs])
        ax.legend(fontsize=8, facecolor="#0f172a", labelcolor="#f8fafc")
    ax.set_title("2. Stage 0: 4-Branch QAT Tail (ΔD4 vs 90% SWA)")
    ax.set_ylabel("Δ Dual-D4 BPB (lower = better)")

    # Panel 3: Stage 1 A* LR Calibration Sweep
    ax = axes[0, 2]
    s1 = payload.get("stage_1_a_star_cal", {})
    sc = s1.get("scores_d4_by_lr_mult", {})
    if sc:
        xs = [float(k) for k in sc.keys()]
        ys = [float(v) if v is not None else np.nan for v in sc.values()]
        order = np.argsort(xs)
        ax.plot([xs[i] for i in order], [ys[i] for i in order], marker="o", color="#38bdf8", lw=2.0, label="A* s42 D4")
        ax.axhline(C_REF_8M["mean_d4"], color="#34d399", ls="--", lw=1.2, label=f"C Ref ({C_REF_8M['mean_d4']:.4f})")
        ax.axhline(C_REF_8M["mean_d4"] + 0.03, color="#facc15", ls=":", lw=1.0, label="A* PASS (+0.03)")
        ax.set_xscale("log", base=2)
        ax.legend(fontsize=8, facecolor="#0f172a", labelcolor="#f8fafc")
    ax.set_title(f"3. Stage 1: A* LR Sweep (locked={s1.get('locked_lr_mult')}x)")
    ax.set_xlabel("LR Multiplier"); ax.set_ylabel("Final Dual-D4 BPB")

    # Panel 4: Stage 2 Final 3-Seed Dual-D4 BPB vs Pre-Registered Bars
    ax = axes[1, 0]
    gate = s2.get("opus_r22_gate", {})
    am = gate.get("a_star_metrics", {}); bm = gate.get("b_metrics", {})
    bars_lbl = ["C FlatGDN\n(Ref)"]
    bars_val = [C_REF_8M["mean_d4"]]
    bars_err = [C_REF_8M["sd_d4"]]
    bars_col = ["#34d399"]
    if am.get("mean_d4") is not None:
        bars_lbl.append("A* Rescued\nSpinor"); bars_val.append(am["mean_d4"]); bars_err.append(am.get("sd_d4", 0.0)); bars_col.append("#38bdf8")
    if bm.get("mean_d4") is not None:
        bars_lbl.append("B Pre-Norm\nHybrid"); bars_val.append(bm["mean_d4"]); bars_err.append(bm.get("sd_d4", 0.0)); bars_col.append("#c084fc")
    x = np.arange(len(bars_lbl))
    ax.bar(x, bars_val, yerr=bars_err, capsize=4, color=bars_col, edgecolor="#f8fafc", lw=0.7)
    ax.axhline(C_REF_8M["mean_d4"] + 0.03, color="#facc15", ls="--", lw=1.0, label="A* PASS (+0.03)")
    ax.axhline(C_REF_8M["mean_d4"] + 0.06, color="#f87171", ls=":", lw=1.0, label="A* KILL (+0.06)")
    ax.set_xticks(x); ax.set_xticklabels(bars_lbl)
    ax.legend(fontsize=8, facecolor="#0f172a", labelcolor="#f8fafc")
    ax.set_title("4. Stage 2: 3-Seed Dual-D4 BPB vs C Ref")
    ax.set_ylabel("Mean Dual-D4 BPB (±1 SD)")

    # Panel 5: 8-Seed 50%-Distractor S_3 Extrapolation (L=128..2048)
    ax = axes[1, 1]
    s3p = s2.get("s3_results", {})
    for key_s, lbl, col in (("A_star_S3", "A* Rescued", "#38bdf8"), ("B_Hybrid_S3", "B Hybrid", "#c084fc")):
        if key_s in s3p:
            Ls = s3p[key_s]["eval_Ls"]
            means = [float(np.mean([r[f"L{L}"] for r in s3p[key_s]["runs"]])) for L in Ls]
            ax.plot(Ls, means, marker="o", lw=2.0, label=lbl, color=col)
    ax.axhline(C_REF_8M["s3_l128_mean"], color="#34d399", ls="--", lw=1.1, label=f"C S3@128 ({C_REF_8M['s3_l128_mean']:.1f}%)")
    ax.axhline(67.0, color="#facc15", ls=":", lw=1.1, label="B ADOPT (67%)")
    ax.axhline(62.0, color="#f87171", ls=":", lw=1.1, label="B KILL (62%)")
    ax.set_xscale("log", base=2); ax.set_ylim(0, 105)
    ax.legend(fontsize=7.5, facecolor="#0f172a", labelcolor="#f8fafc")
    ax.set_title("5. 8-Seed 50%-Distractor S_3 Beyond Window")
    ax.set_xlabel("Eval Length L"); ax.set_ylabel("Accuracy (%)")

    # Panel 6: Pre-Registered Opus R22 Decision Scorecard
    ax = axes[1, 2]
    ax.axis("off")
    lines = [
        "OPUS R22 DECISION GATE",
        f"VERDICT: {gate.get('verdict', 'PARTIAL')}",
        "",
        f"A* Status: {gate.get('a_star_status', 'N/A')}",
        f"  D4={am.get('mean_d4')} (Δ={am.get('delta_vs_C')}) | SD={am.get('sd_d4')}",
        f"  Slope={am.get('slope_30_to_75')} | RepIn={am.get('rep_within_dbpb')}",
        f"  Speed={am.get('tok_s_mean')} ({am.get('tok_s_ratio_C')}x C)",
        "",
        f"B Status:  {gate.get('b_status', 'N/A')}",
        f"  S3@128={bm.get('s3_l128_mean')}% | D4={bm.get('mean_d4')} (Δ={bm.get('delta_vs_C')})",
        "",
        f"GPU: {payload.get('hardware_info', {}).get('gpu_name', 'N/A')}",
        f"Wall: {payload.get('wall_s', 0)}s | Spread: {payload.get('invariants', {}).get('non_embed_spread_pct')}%",
    ]
    ax.text(
        0.04, 0.94, "\n".join(lines), transform=ax.transAxes, va="top", ha="left",
        fontsize=9.5, family="monospace", color="#f8fafc",
        bbox=dict(boxstyle="round,pad=0.6", facecolor="#0f172a", edgecolor="#38bdf8", lw=1.2),
    )

    fig.suptitle("Step 1.5c-R — Opus Round 22 Decision Crucible: Rescued Spinor (A*) vs Hybrid (B) vs FlatGDN (C)", color="#f8fafc", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_png, facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Step 1.5c-R — Opus Round 22 Rescued Spinor (A*) vs Hybrid (B) vs FlatGDN (C)")
    ap.add_argument("--out-dir", type=str, default="results/colab/step1_5c_r_rescue")
    ap.add_argument("--mirror-dir", type=str, default="")
    ap.add_argument("--data-dir", type=str, default="/content/spinor_step1_5c_crucible_data")
    ap.add_argument("--corpus-mirror-dir", type=str, default="", help="Optional Drive dir containing corpus_cache_130m from Step 1.5c")
    ap.add_argument("--stages", type=str, default="0,1,2", help="Comma-separated stages from {0,1,2}")
    ap.add_argument("--ckpt-every", type=int, default=500)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    t_start = time.perf_counter()
    os.makedirs(args.out_dir, exist_ok=True)
    if args.mirror_dir:
        os.makedirs(args.mirror_dir, exist_ok=True)
    stages = {int(s.strip()) for s in args.stages.split(",") if s.strip()}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hw = configure_vm_max_power(device)
    amp_ctx, scaler, is_t4, _ = get_amp_ctx_and_scaler(device)
    eff_B = 4 if args.smoke_test else 16
    T_seq = 128 if args.smoke_test else 1024
    micro_B = 4 if args.smoke_test else (16 if hw["vram_gib"] >= 18.0 else 8)
    steps_lm = 6 if args.smoke_test else 2500
    hw["triton_smooth_sl2c_enabled"] = bool(maybe_enable_triton_smooth_sl2c(device))
    hw["triton_wy_enabled"] = bool(device.type == "cuda" and _c2._s15b._gpu_wy_cluster_delta_train is not None)
    print(f"=== Step 1.5c-R (Opus R22 Decision Crucible, stages={sorted(stages)}) on {hw['gpu_name']} (VRAM={hw['vram_gib']} GiB, smoke={args.smoke_test}) ===", flush=True)

    inv = verify_r22_invariants(device, args.smoke_test)
    print(f"[Precheck] R22 INVARIANTS PASS: {json.dumps(inv)}", flush=True)

    tok_path = os.path.join(_REPO_ROOT, "results", "gpu", "round6", "bpe_8192_tokenizer.json")
    corp_dir = os.path.join(args.data_dir, "corpus_130m")
    meta = build_or_load_130m_corpus(corp_dir, tok_path, mirror_dir=(args.corpus_mirror_dir or args.mirror_dir), smoke_test=args.smoke_test)
    tr_mm = np.memmap(os.path.join(corp_dir, "train_mixed_ids.bin"), dtype=np.uint16, mode="r")
    tr_gpu_i16 = torch.from_numpy(np.asarray(tr_mm, dtype=np.int16)).to(device)

    def _mk_val(fn: str, bpt: float):
        arr = np.memmap(os.path.join(corp_dir, fn), dtype=np.uint16, mode="r")
        nw = 2 if args.smoke_test else 10
        xs, ys = [], []
        sv = max(1, (len(arr) - T_seq - 1) // nw)
        for i in range(nw):
            s = min(i * sv, len(arr) - T_seq - 1)
            xs.append(arr[s : s + T_seq].astype(np.int64))
            ys.append(arr[s + 1 : s + T_seq + 1].astype(np.int64))
        return (torch.from_numpy(np.stack(xs)).to(device), torch.from_numpy(np.stack(ys)).to(device), float(bpt))

    val_sets = {
        "wiki": _mk_val("val_wiki_ids.bin", meta["wiki"]["val_bpt"]),
        "code": _mk_val("val_code_ids.bin", meta["code"]["val_bpt"]),
        "math": _mk_val("val_math_ids.bin", meta["math"]["val_bpt"]),
    }

    def _load_prog(fn: str):
        if not args.resume:
            return None
        for d_c in [args.out_dir] + ([args.mirror_dir] if args.mirror_dir else []):
            p = os.path.join(d_c, fn)
            if os.path.exists(p):
                return json.load(open(p, "r", encoding="utf-8"))
        return None

    specs = build_r22_specs(smoke_test=args.smoke_test)
    payload: Dict[str, Any] = {
        "experiment": "step1_5c_r_opus_r22_rescue_vs_hybrid",
        "hardware_info": hw, "invariants": inv, "c_reference_step1_5c": C_REF_8M, "smoke_test": bool(args.smoke_test),
    }

    # --- STAGE 0: Token Identity Probe + 4 QAT Tail Branches on Legacy Spinor & FlatGDN (C) ---
    if 0 in stages:
        s0_res = _load_prog("stage0_results.json")
        if s0_res is None:
            print("\n=== STAGE 0: Block-2 Token Identity Probe (10K pos) + 4 QAT Tail Branches ===", flush=True)
            s0_res = {}
            for key in ("Legacy_Spinor_8M", "C_FlatGDN_8M"):
                s0_res[key] = train_r22_arm(
                    "Stage0", specs[key], 42, tr_gpu_i16, val_sets, device, amp_ctx, scaler,
                    steps_lm, eff_B, micro_B, T_seq, args.out_dir, args.mirror_dir, args.ckpt_every,
                    args.smoke_test, lr_mult=1.0, stop_at_90_for_stage0=True,
                )
                print(f"  [Stage0 {key}] ID_probe={s0_res[key]['block2_token_identity_probe']} | QAT_4br={s0_res[key]['qat_4branch_audit']}", flush=True)
            _atomic_write_json(os.path.join(args.out_dir, "stage0_results.json"), s0_res)
            _mirror_file(os.path.join(args.out_dir, "stage0_results.json"), args.mirror_dir)
        payload["stage_0"] = s0_res

    # --- STAGE 1: Full-Horizon LR Calibration of A* (Rescued Spinor) across {0.25, 0.3536, 0.50, 0.7071} ---
    s1_res = _load_prog("stage1_a_star_cal.json")
    if 1 in stages and s1_res is None:
        print("\n=== STAGE 1: Full-Horizon LR Calibration of Arm A* (Rescued Spinor, BF16 Tail + PTQ D4) ===", flush=True)
        grid = [0.3536, 0.50] if args.smoke_test else [0.25, 0.3536, 0.50, 0.7071]
        cal_runs: Dict[float, Dict[str, Any]] = {}
        for lm in grid:
            r = train_r22_arm(
                "Stage1Cal", specs["A_star_RescuedSpinor_8M"], 42, tr_gpu_i16, val_sets, device, amp_ctx, scaler,
                steps_lm, eff_B, micro_B, T_seq, args.out_dir, args.mirror_dir, args.ckpt_every,
                args.smoke_test, lr_mult=lm, use_ste_tail=False, run_id_probe=True, run_tag_extra=f"_lm{lm:.4f}",
            )
            cal_runs[lm] = r
        finite_lms = [k for k, v in cal_runs.items() if (not v["any_nan"]) and v["final_d4"] is not None]
        best_lm = min(finite_lms, key=lambda k: cal_runs[k]["final_d4"]) if finite_lms else grid[0]
        # Outer sqrt(2) edge check if winner lands on boundary (matching FlatGDN interior-bracket rule!)
        if (not args.smoke_test) and finite_lms and (best_lm == min(grid) or best_lm == max(grid)):
            outer_lm = round(best_lm / math.sqrt(2.0) if best_lm == min(grid) else best_lm * math.sqrt(2.0), 4)
            cal_runs[outer_lm] = train_r22_arm(
                "Stage1CalEdge", specs["A_star_RescuedSpinor_8M"], 42, tr_gpu_i16, val_sets, device, amp_ctx, scaler,
                steps_lm, eff_B, micro_B, T_seq, args.out_dir, args.mirror_dir, args.ckpt_every,
                args.smoke_test, lr_mult=outer_lm, use_ste_tail=False, run_id_probe=True, run_tag_extra=f"_lm{outer_lm:.4f}",
            )
            finite_lms = [k for k, v in cal_runs.items() if (not v["any_nan"]) and v["final_d4"] is not None]
            best_lm = min(finite_lms, key=lambda k: cal_runs[k]["final_d4"]) if finite_lms else best_lm
        scores = {str(k): v["final_d4"] for k, v in sorted(cal_runs.items())}
        s1_res = {"locked_lr_mult": float(best_lm), "scores_d4_by_lr_mult": scores, "winning_s42_run": cal_runs[best_lm]}
        _atomic_write_json(os.path.join(args.out_dir, "stage1_a_star_cal.json"), s1_res)
        _mirror_file(os.path.join(args.out_dir, "stage1_a_star_cal.json"), args.mirror_dir)
        print(f"  [Stage1 A* Cal] scores={scores} -> LOCKED {best_lm}x", flush=True)
    if s1_res is not None:
        payload["stage_1_a_star_cal"] = {k: v for k, v in s1_res.items() if k != "winning_s42_run"}

    # --- STAGE 2: 3-Seed A* Decision + B S_3 Gate First -> B 3-Seed Decision ---
    if 2 in stages:
        print("\n=== STAGE 2: 3-Seed Decision (A* Rescued Spinor vs B Pre-Norm Hybrid vs C Reference) ===", flush=True)
        a_lm = float(s1_res["locked_lr_mult"]) if s1_res is not None else 0.50
        sds = [42] if args.smoke_test else [42, 43, 44]
        a_runs: List[Dict[str, Any]] = _load_prog("stage2_a_star_runs.json") or []
        done_a = {int(r["seed"]) for r in a_runs}
        if (42 not in done_a) and s1_res is not None and "winning_s42_run" in s1_res:
            a_runs.append(s1_res["winning_s42_run"]); done_a.add(42)
            _atomic_write_json(os.path.join(args.out_dir, "stage2_a_star_runs.json"), a_runs)
            _mirror_file(os.path.join(args.out_dir, "stage2_a_star_runs.json"), args.mirror_dir)
        for sd in sds:
            if sd in done_a:
                continue
            r = train_r22_arm(
                "Stage2A", specs["A_star_RescuedSpinor_8M"], sd, tr_gpu_i16, val_sets, device, amp_ctx, scaler,
                steps_lm, eff_B, micro_B, T_seq, args.out_dir, args.mirror_dir, args.ckpt_every,
                args.smoke_test, lr_mult=a_lm, use_ste_tail=False, run_id_probe=(sd == 42),
            )
            a_runs.append(r); done_a.add(sd)
            _atomic_write_json(os.path.join(args.out_dir, "stage2_a_star_runs.json"), a_runs)
            _mirror_file(os.path.join(args.out_dir, "stage2_a_star_runs.json"), args.mirror_dir)

        # S_3 8-seed test for A* and B (B's S_3 runs BEFORE spending any LM compute on B!)
        s3_prog = _load_prog("stage2_s3_results.json") or {}
        if "A_star_S3" not in s3_prog:
            cfg_a_s3 = dict(
                arch="spinor_a_star", arm_id="A_star_S3", n_layers=4, n_heads=(16 if args.smoke_test else 32),
                n_ewald=(4 if args.smoke_test else 8), n_delta=(12 if args.smoke_test else 24),
                cluster_g=(4 if args.smoke_test else 8), d_k=(16 if args.smoke_test else 24),
                d_ff=(48 if args.smoke_test else 96), d_ff_special=(48 if args.smoke_test else 96),
                base_n_heads=(16 if args.smoke_test else 32), depth_scale=1.0,
                special_idx=2, special_type="win_sink_id", n_copy_heads=(4 if args.smoke_test else 8),
                window_size=(32 if args.smoke_test else 512), win_qh=4, win_kvh=2, win_d_hd=(16 if args.smoke_test else 24),
            )
            s3_prog["A_star_S3"] = run_s3_8seed_test("A_star_S3", cfg_a_s3, device, amp_ctx, scaler, args.smoke_test, lr_mult=a_lm)
            _atomic_write_json(os.path.join(args.out_dir, "stage2_s3_results.json"), s3_prog)
            _mirror_file(os.path.join(args.out_dir, "stage2_s3_results.json"), args.mirror_dir)
        if "B_Hybrid_S3" not in s3_prog:
            cfg_b_s3 = dict(
                arch="hybrid_b", arm_id="B_Hybrid_S3", n_layers=4, d_model=(48 if args.smoke_test else 96),
                base_d_model=(48 if args.smoke_test else 96), flat_heads=(2 if args.smoke_test else 3),
                d_k=(16 if args.smoke_test else 24), d_v=(16 if args.smoke_test else 24),
                spinor_heads=(8 if args.smoke_test else 16), spinor_ewald=(4 if args.smoke_test else 8),
                spinor_delta=(4 if args.smoke_test else 8), spinor_g=(4 if args.smoke_test else 8),
                d_ff=(64 if args.smoke_test else 128), d_ff_special=(64 if args.smoke_test else 128),
                depth_scale=1.0, special_idx=2, special_type="win_sink",
                window_size=(32 if args.smoke_test else 512), win_qh=4, win_kvh=2, win_d_hd=(16 if args.smoke_test else 24),
                calibrated_lr_mult=(1.0 if args.smoke_test else 1.4142),
            )
            s3_prog["B_Hybrid_S3"] = run_s3_8seed_test("B_Hybrid_S3", cfg_b_s3, device, amp_ctx, scaler, args.smoke_test, lr_mult=1.0)
            _atomic_write_json(os.path.join(args.out_dir, "stage2_s3_results.json"), s3_prog)
            _mirror_file(os.path.join(args.out_dir, "stage2_s3_results.json"), args.mirror_dir)

        b_runs: List[Dict[str, Any]] = _load_prog("stage2_b_hybrid_runs.json") or []
        done_b = {int(r["seed"]) for r in b_runs}
        b_s3_pass_gate = args.smoke_test or (float(s3_prog["B_Hybrid_S3"]["l128_mean"]) >= 62.0)
        if b_s3_pass_gate:
            for sd in sds:
                if sd in done_b:
                    continue
                r = train_r22_arm(
                    "Stage2B", specs["B_HybridFlatSpinor_8M"], sd, tr_gpu_i16, val_sets, device, amp_ctx, scaler,
                    steps_lm, eff_B, micro_B, T_seq, args.out_dir, args.mirror_dir, args.ckpt_every,
                    args.smoke_test, lr_mult=1.0, use_ste_tail=True, run_id_probe=(sd == 42),
                )
                b_runs.append(r); done_b.add(sd)
                _atomic_write_json(os.path.join(args.out_dir, "stage2_b_hybrid_runs.json"), b_runs)
                _mirror_file(os.path.join(args.out_dir, "stage2_b_hybrid_runs.json"), args.mirror_dir)
        else:
            print(f"  [Stage2B SKIPPED] B_Hybrid_S3 L128={s3_prog['B_Hybrid_S3']['l128_mean']:.1f}% < 62.0% kill bar!", flush=True)

        gate = evaluate_opus_r22_decision_gate(a_runs, b_runs, s3_prog["B_Hybrid_S3"], c_ref=C_REF_8M)
        payload["stage_2"] = {
            "a_star_runs": a_runs, "b_hybrid_runs": b_runs, "s3_results": s3_prog, "opus_r22_gate": gate,
        }
        print(f"\n=== [OPUS R22 DECISION GATE] A*={gate['a_star_status']} | B={gate['b_status']} -> VERDICT: {gate['verdict']} ===", flush=True)

    wall_tot = round(time.perf_counter() - t_start, 2)
    payload["wall_s"] = wall_tot
    out_json = os.path.join(args.out_dir, "step1_5c_r_rescue_vs_hybrid.json")
    _atomic_write_json(out_json, payload)
    _mirror_file(out_json, args.mirror_dir)

    out_png = os.path.join(args.out_dir, "step1_5c_r_summary.png")
    try:
        render_r22_summary_plot(payload, out_png)
        _mirror_file(out_png, args.mirror_dir)
    except Exception as exc:
        print(f"[Warn] Summary plot skipped: {exc}", flush=True)

    verdict = payload.get("stage_2", {}).get("opus_r22_gate", {}).get("verdict", "PARTIAL_STAGES")
    a_d4 = payload.get("stage_2", {}).get("opus_r22_gate", {}).get("a_star_metrics", {}).get("mean_d4", 0.0) or 0.0
    rec = make_receipt_v2(
        sprint="step1_5c_r_opus_r22_decision",
        experiment=f"step1_5c_r_stages_{'_'.join(str(x) for x in sorted(stages))}",
        env=f"{hw['gpu_name']}_smoke{int(args.smoke_test)}",
        model=verdict,
        seed=42,
        params_neural=int(inv["non_embed_8m"]["A_star_RescuedSpinor_8M"]),
        train_seq_len=T_seq,
        K_train=1,
        steps=steps_lm,
        wall_clock_s=wall_tot,
        tokens_per_sec_train=float(payload.get("stage_2", {}).get("opus_r22_gate", {}).get("a_star_metrics", {}).get("tok_s_mean", 0.0) or 0.0),
        metrics={"val_metric_name": "a_star_mean_d4_bpb", "val_1x": float(a_d4), "c_ref_d4_bpb": C_REF_8M["mean_d4"]},
        physics_audit=inv,
    )
    ok_r, err_r = validate_receipt_v2(rec)
    assert ok_r and err_r == [], f"Receipt invalid: {err_r}"
    out_rec = os.path.join(args.out_dir, "step1_5c_r_rescue_vs_hybrid.result_v2.json")
    _atomic_write_json(out_rec, rec)
    _mirror_file(out_rec, args.mirror_dir)
    print(f"\n=== [STEP 1.5c-R DONE in {wall_tot:.1f}s] VERDICT={verdict} | Receipt VALID={ok_r} ===", flush=True)


if __name__ == "__main__":
    main()
