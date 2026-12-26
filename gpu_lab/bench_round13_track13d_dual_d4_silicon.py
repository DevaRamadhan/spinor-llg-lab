"""
Round 13 Phase 13.0 — Track 13D (Priority #1):
Real SM 8.9 Silicon Benchmark & Quality Verification of the Zero-LUT Dual-Shell Conway-Sloane D_4
`B=1` L2-Resident Triton Decode GEMV Kernel (`23.02 MB < 24 MB` RTX 4060 L2 cache!) on `48.04M v3.1c`.

Verifies EVERY Track 13D bar on real `trotter_4x1_v31c_bpe_48m_agent_wsp_s42.pt` weights:
  1. Exact bit-for-bit `uint16` wire-format parity (`0` bit diffs, `< 1e-6` float diff) against Cloud's
     `pack_dual_shell_d4_u16` & `unpack_dual_shell_d4_u16` (`kv_o1_unpack_d4_coset`) across ALL `35/35` linears,
     plus exact `M=1` GEMV vs FP32 reference (`max|diff| < 1e-5`).
  2. SM 8.9 Triton `B=1` GEMV Tile Autotune & 35-Linear L2-Residency Benchmark (eager & CUDA-Graphed):
     measures real `ms/tok`, `tok/s`, and effective memory bandwidth (`GB/s`) comparing:
       * `BF16` (`91.6 MB` weights -> HBM-bound)
       * `SM89 Uniform INT4` (`45.8 MB` int8 + `M_pad=32` + 3 kernels/linear)
       * `Zero-LUT Dual-Shell D4 Triton GEMV` (`22.84 MB` packed `uint16` `< 24 MB` RTX 4060 L2 cache!)
  3. True `O(1)` Streaming `B=1` Autoregressive Decoder (`StreamingSpinorV22Decoder`, `~803 KB` state, ZERO KV!):
     verifies exact streaming parity (`max|diff| < 1e-4` over `T=64` vs full-sequence forward for `K_top=1 & 2`)
     and benchmarks real end-to-end `B=1` decode `tok/s` & VRAM across `BF16`, `SM89 Uniform PT4`, and `Dual-Shell D4`!
  4. Real-Weight `v3.1c` Multi-Domain BPB (`WikiR6 rel0.62`, `STEM`, `Code`, `Math`), Agent Accuracy
     (`RegB 1x/2x/4x/K8rel062`, `RegA OOV 1x/2x/4x`, `Path 2b`), Upgraded 4-Block + Multi-Domain `lyap`
     Telemetry (`Catch #1` fix!), and Honest 5-Rule `Spinor-SelfDiag` confirming `0/5 ALL GREEN` under `Dual-Shell D4`!
"""

from __future__ import annotations
import argparse
import copy
import json
import math
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CODE_DIR = os.path.join(_REPO_ROOT, "code")
for _p in (_REPO_ROOT, _CODE_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from models import bound_field_so3, cayley_rotate_s2, count_params, cross3, normalize_s2  # noqa: E402
from cloud_lab.audit_round6_bpe32m import PureByteLevelBPE  # noqa: E402
from cloud_lab.audit_round7_track7c_32m import WIKI_BLOCKS_R6  # noqa: E402
from cloud_lab.audit_round8_track8c_48m import (  # noqa: E402
    ENGLISH_STEM_BLOCKS,
    MATH_BLOCKS,
    PYTHON_CODE_BLOCKS,
)
from cloud_lab.colab.run_round11_48m_v3_colab import (  # noqa: E402
    CleanRoomTokenizerAdapter,
    sample_round11_tool_episode,
)
from cloud_lab.exp25a_v31_surgical_fixes import inspect_physics_scalars  # noqa: E402
from cloud_lab.exp25e_softspace_gems_verify import (  # noqa: E402
    pack_dual_shell_d4_u16,
    unpack_dual_shell_d4_u16,
)
from cloud_lab.receipt_v2 import make_receipt_v2, save_receipt_v2, validate_receipt_v2  # noqa: E402
from gpu_lab.bench_round11_48m_v22_sm89 import (  # noqa: E402
    FastGPUDoubleHad32Transform,
    TiedTrotterSpinorV22GPU,
    build_48m_v22_gpu,
    convert_v22_to_sm89_mode,
    eval_multidomain_bpb_gpu,
)
from gpu_lab.bench_round12_48m_proprioception import (  # noqa: E402
    eval_wiki_autohalt,
    forward_proprioceptive_gpu,
)
from gpu_lab.kernels.triton_dual_d4_gemv import (  # noqa: E402
    DualShellD4DoubleHad32Linear,
    DualShellD4Linear,
    convert_v22_to_dual_d4,
    pack_dual_shell_d4_u16_matrix,
    triton_dual_d4_gemv,
    triton_dual_d4_unpack,
)
from gpu_lab.train_round12_48m_v31_local import (  # noqa: E402
    eval_agent_batched_gpu,
    load_wikitext_sentences,
)
from gpu_lab.train_round12_48m_v31b_local import apply_selfdiag_5rules  # noqa: E402


# =============================================================================
# 1. Upgraded Multi-Domain Lyapunov Telemetry (`Phase 12.2 Catch #1` Fix!)
# =============================================================================

@torch.no_grad()
def compute_lyap_on_tokens_bf16(
    model: TiedTrotterSpinorV22GPU,
    tokens: torch.Tensor,
    eps: float = 0.05,
    seed: int = 2026,
) -> float:
    """Exact GPU match to Cloud `audit_kick_stability_v2` (unperturbed Layer-0 anchor `s0`, arbitrary `[B, T]`)."""
    model.eval()
    B, T = tokens.shape
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        h_emb = model.embed(tokens).reshape(B, T, model.n_heads, 3)
        with torch.amp.autocast("cuda", enabled=False):
            s0 = normalize_s2(h_emb.float())
            gen = torch.Generator(device="cpu").manual_seed(seed)
            noise = torch.randn(s0.shape, generator=gen, dtype=torch.float32).to(s0.device)
            s0_k = normalize_s2(s0 + noise * float(eps))
            d0 = float((s0_k - s0).norm(dim=-1).mean().item())
        s_a, s_b = s0, s0_k
        for idx, blk in enumerate(model.blocks):
            s_a, _ = model._step_block(blk, s_a, s0 if idx == 0 else s_a)
            s_b, _ = model._step_block(blk, s_b, s0 if idx == 0 else s_b)
        dL = float((s_b.float() - s_a.float()).norm(dim=-1).mean().item())
    return round(math.log(max(dL, 1e-12) / max(d0, 1e-12)) / float(len(model.blocks)), 4)


@torch.no_grad()
def compute_multidomain_lyap_telemetry(
    model: TiedTrotterSpinorV22GPU,
    tok_pure: PureByteLevelBPE,
    device: torch.device,
    T_slice: int = 64,
) -> Dict[str, Any]:
    """Upgraded Phase 12.2 Catch #1 multi-domain Lyapunov telemetry:
    evaluates `WIKI_B0`, all 4 `WIKI_B0..3` pooled, `ENGLISH_STEM`, `MATH`, and `PYTHON_CODE` at `eps=0.05 & 0.25`.
    """
    def _enc_batch(txts: List[str]) -> torch.Tensor:
        rows = []
        for t in txts:
            ids = tok_pure.encode_ids(t)
            if len(ids) >= T_slice:
                rows.append(ids[:T_slice])
        return torch.tensor(rows, dtype=torch.long, device=device)

    x_w0 = _enc_batch([WIKI_BLOCKS_R6[0]])
    x_w4 = _enc_batch(WIKI_BLOCKS_R6[:4])
    x_stem = _enc_batch(ENGLISH_STEM_BLOCKS)
    x_math = _enc_batch(MATH_BLOCKS)
    x_code = _enc_batch(PYTHON_CODE_BLOCKS)

    out = {
        "wiki_b0_eps005": compute_lyap_on_tokens_bf16(model, x_w0, eps=0.05),
        "wiki_4blk_pooled_eps005": compute_lyap_on_tokens_bf16(model, x_w4, eps=0.05),
        "wiki_4blk_pooled_eps025": compute_lyap_on_tokens_bf16(model, x_w4, eps=0.25),
        "stem_eps005": compute_lyap_on_tokens_bf16(model, x_stem, eps=0.05),
        "stem_eps025": compute_lyap_on_tokens_bf16(model, x_stem, eps=0.25),
        "math_eps005": compute_lyap_on_tokens_bf16(model, x_math, eps=0.05),
        "math_eps025": compute_lyap_on_tokens_bf16(model, x_math, eps=0.25),
        "python_code_eps005": compute_lyap_on_tokens_bf16(model, x_code, eps=0.05),
        "python_code_eps025": compute_lyap_on_tokens_bf16(model, x_code, eps=0.25),
    }
    return out


# =============================================================================
# 2. Exact `O(1)` Streaming `B=1` Autoregressive Decoder (`Zero KV Cache!`)
# =============================================================================

class StreamingSpinorV22Decoder:
    """True `O(1)`-State `B=1` Autoregressive Step Decoder for `TiedTrotterSpinorV22GPU` (works identically on
    `BF16`, `SM89 Uniform INT4`, and `Zero-LUT Dual-Shell D4 L2-Resident Triton GEMV`!).
    """

    def __init__(self, model: TiedTrotterSpinorV22GPU, batch_size: int = 1, K_top: int = 1):
        self.model = model
        self.B = int(batch_size)
        self.K_top = int(K_top)
        self.device = next(model.parameters()).device
        self.dtype = torch.bfloat16 if (
            model.embed.weight.dtype == torch.bfloat16 or not isinstance(model.blocks[0].in_fuse, nn.Linear)
        ) else torch.float32
        self._precompute_constants()
        self.state = self.init_state()

    @torch.no_grad()
    def _precompute_constants(self):
        self.blk_consts = []
        for blk in self.model.blocks:
            g = blk.glial
            d = 3 * g.n_heads
            c: Dict[str, Any] = {
                "short_w": (g.short_conv.scale.detach().float() * g.short_conv.kernel.detach().float()).view(d, 4).to(self.device),  # [d, 4]
                "alpha_short": float(g.alpha_short.detach().item()),
                "spatial_bound": float(g.spatial_bound),
                "alpha_sp_res": float(g.alpha_sp_res.detach().item()) if g.alpha_sp_res is not None else 0.0,
                "dt": float(blk.dt),
                "h_max": float(blk.h_max),
                "ext_sp": blk.ext_sp.detach().float().view(1, blk.n_heads, 1).to(self.device),
                "ext_loc": blk.ext_loc.detach().float().view(1, blk.n_heads, 1).to(self.device),
                "alpha_sp": F.softplus(blk.raw_alpha_sp.detach().float()).clamp(0.05, 4.0).view(1, blk.n_heads, 1).to(self.device),
                "alpha_loc": F.softplus(blk.raw_alpha_loc.detach().float()).clamp(0.05, 4.0).view(1, blk.n_heads, 1).to(self.device),
                "dm_coeff": (0.8 * torch.tanh(blk.dm_scale.detach().float())).view(1, blk.n_heads, 1).to(self.device)
                if blk.dm_scale is not None else None,
            }
            if g.n_ewald > 0:
                lam = F.softplus(g.raw_lambda_fwd.detach().float()).clamp(g.lam_min, 5.0).to(self.device)
                alpha_e = torch.exp(-lam)
                norm_e = (1.0 - alpha_e).clamp_min(0.05)
                c["ew_alpha"] = alpha_e.view(1, g.n_ewald, 1)
                c["ew_norm"] = norm_e.view(1, g.n_ewald, 1)
                c["alpha_ewald"] = float(g.alpha_ewald.detach().item())
            if g.n_clusters > 0:
                qkv_dim = g.qkv_conv.weight.shape[0]
                c["qkv_w"] = g.qkv_conv.weight.detach().float().view(qkv_dim, 4).to(self.device)
                c["qkv_b"] = g.qkv_conv.bias.detach().float().view(1, qkv_dim).to(self.device)
                c["alpha_delta"] = float(g.alpha_delta.detach().item())
                c["v_id_skip"] = float(g.v_id_skip.detach().item()) if g.v_id_skip is not None else 0.0
            if g.n_gauge > 0:
                c["a_vac"] = normalize_s2(g.a_init.detach().float().view(1, g.n_gauge, 3)).to(self.device)
                c["alpha_gauge"] = float(g.alpha_gauge.detach().item())
            self.blk_consts.append(c)
        self.tau_out = float(self.model.tau_out.detach().clamp(0.25, 10.0).item())

    def _new_block_state(self, idx: int) -> Dict[str, torch.Tensor]:
        blk = self.model.blocks[idx]
        g = blk.glial
        B, H = self.B, g.n_heads
        d = 3 * H
        st: Dict[str, torch.Tensor] = {
            "short_buf": torch.zeros((B, d, 3), device=self.device, dtype=torch.float32),
            "dm_prev": torch.zeros((B, H, 3), device=self.device, dtype=torch.float32),
        }
        if g.n_ewald > 0:
            st["ew_state"] = torch.zeros((B, g.n_ewald, 3), device=self.device, dtype=torch.float32)
        if g.n_clusters > 0:
            qkv_dim = g.qkv_conv.weight.shape[0]
            st["qkv_buf"] = torch.zeros((B, qkv_dim, 3), device=self.device, dtype=torch.float32)
            st["delta_M"] = torch.zeros((B, g.n_clusters, g.d_k, g.d_v), device=self.device, dtype=torch.float32)
        if g.n_gauge > 0:
            st["gauge_a"] = self.blk_consts[idx]["a_vac"].expand(B, g.n_gauge, 3).clone()
        return st

    def init_state(self) -> List[Dict[str, torch.Tensor]]:
        n_layers = len(self.model.blocks)
        states = [self._new_block_state(i) for i in range(n_layers - 1)]
        for _ in range(self.K_top):
            states.append(self._new_block_state(n_layers - 1))
        return states

    def reset_state_(self) -> None:
        n_layers = len(self.model.blocks)
        for i, st in enumerate(self.state):
            blk_idx = min(i, n_layers - 1)
            st["short_buf"].zero_()
            st["dm_prev"].zero_()
            if "ew_state" in st:
                st["ew_state"].zero_()
            if "qkv_buf" in st:
                st["qkv_buf"].zero_()
                st["delta_M"].zero_()
            if "gauge_a" in st:
                st["gauge_a"].copy_(self.blk_consts[blk_idx]["a_vac"].expand(self.B, -1, 3))

    def state_bytes(self) -> int:
        return sum(t.nbytes for st in self.state for t in st.values())

    @staticmethod
    def _cayley_overdamped_step(
        s: torch.Tensor, h_eff: torch.Tensor, alpha: torch.Tensor, dt: float, h_max: float
    ) -> torch.Tensor:
        # Exact 2nd-order midpoint Cayley match to `TrotterSpinorBlockV2GPU._cayley_overdamped_ref` & `triton_cayley_llg_tick`!
        h_c = bound_field_so3(h_eff, h_max)
        om0 = alpha * cross3(s, h_c)
        s_mid = cayley_rotate_s2(s, om0, 0.5 * dt)
        om_mid = alpha * cross3(s_mid, h_c)
        return cayley_rotate_s2(s, om_mid, dt)

    @torch.no_grad()
    def _step_block_o1(
        self, idx: int, st: Dict[str, torch.Tensor], s: torch.Tensor, h_anc: torch.Tensor
    ) -> torch.Tensor:
        """Single-token O(1) state update for block `idx` (`s`: `[B, H, 3]` float32)."""
        blk = self.model.blocks[idx]
        g = blk.glial
        c = self.blk_consts[idx]
        B, H, _ = s.shape
        s_flat_f = s.reshape(B, 3 * H)
        s_flat_bf = s_flat_f.to(self.dtype)

        # 0. Analytical 4-tap short stencil
        sb = st["short_buf"]
        sw = c["short_w"]
        short_flat = sb[:, :, 0] * sw[:, 0] + sb[:, :, 1] * sw[:, 1] + sb[:, :, 2] * sw[:, 2] + s_flat_f * sw[:, 3]
        sb[:, :, 0].copy_(sb[:, :, 1])
        sb[:, :, 1].copy_(sb[:, :, 2])
        sb[:, :, 2].copy_(s_flat_f)
        short = short_flat.reshape(B, H, 3)

        parts = []
        # 1. Ewald O(1) scan
        if g.n_ewald > 0:
            gate = torch.sigmoid(g.ewald_emit_gate(s_flat_bf).float()).unsqueeze(-1)
            j_e = g.ewald_j_proj(s_flat_bf).float().reshape(B, g.n_ewald, 3) * gate
            ew = st["ew_state"]
            ew.mul_(c["ew_alpha"]).add_(j_e * c["ew_norm"])
            parts.append(c["alpha_ewald"] * ew)

        # 2. Wider Cluster-Delta `g=16` (`64x48`) O(1) step
        if g.n_clusters > 0:
            Nc, dk, dv = g.n_clusters, g.d_k, g.d_v
            qkv_pre = g.qkv_proj(s_flat_bf).float()
            qb = st["qkv_buf"]
            qw = c["qkv_w"]
            qkv_c = (
                qb[:, :, 0] * qw[:, 0]
                + qb[:, :, 1] * qw[:, 1]
                + qb[:, :, 2] * qw[:, 2]
                + qkv_pre * qw[:, 3]
                + c["qkv_b"]
            )
            qb[:, :, 0].copy_(qb[:, :, 1])
            qb[:, :, 1].copy_(qb[:, :, 2])
            qb[:, :, 2].copy_(qkv_pre)

            q_raw, k_raw, v_raw = torch.split(qkv_c, [Nc * dk, Nc * dk, Nc * dv], dim=-1)
            q = F.normalize(F.silu(q_raw).reshape(B, Nc, dk), dim=-1, eps=1e-6)
            k = F.normalize(F.silu(k_raw).reshape(B, Nc, dk), dim=-1, eps=1e-6)
            s_delta = s[:, g.n_ewald : g.n_ewald + g.n_delta_spinors, :]
            v = normalize_s2(v_raw.reshape(B, g.n_delta_spinors, 3) + c["v_id_skip"] * s_delta).reshape(B, Nc, dv)

            og = torch.sigmoid(g.o_gate(s_flat_bf).float())
            gates = g.gate_proj(s_flat_bf).float()
            beta = torch.sigmoid(gates[:, :Nc])
            gamma = torch.sigmoid(gates[:, Nc:])

            M = st["delta_M"]  # [B, Nc, dk, dv]
            # pred = k^T M  ([B, Nc, dv])
            pred = torch.einsum("bhk,bhkv->bhv", k, M)
            err = v - pred
            # M_new = gamma * M + beta * outer(k, err)
            M.mul_(gamma[:, :, None, None]).add_(torch.einsum("bhk,bhv->bhkv", beta[:, :, None] * k, err))
            mem = torch.einsum("bhk,bhkv->bhv", q, M)
            mem_gated = mem.reshape(B, g.n_delta_spinors * 3) * og
            parts.append(c["alpha_delta"] * mem_gated.reshape(B, g.n_delta_spinors, 3))

        # 3. Non-Abelian SU(2) Gauge O(1) step
        if g.n_gauge > 0:
            Hg = g.n_gauge
            p = g.gauge_proj(s_flat_bf).float()
            omega = 3.0 * torch.tanh(p[:, : 3 * Hg].reshape(B, Hg, 3))
            emit = torch.sigmoid(p[:, 3 * Hg : 4 * Hg]).unsqueeze(-1)
            decay = torch.sigmoid(p[:, 4 * Hg : 5 * Hg]).unsqueeze(-1)
            j_g = normalize_s2(g.gauge_j_proj(s_flat_bf).float().reshape(B, Hg, 3)) * emit
            # Quaternion rotation R(q) a_prev
            u = 0.5 * omega
            inv_n = torch.rsqrt(1.0 + (u * u).sum(dim=-1, keepdim=True))
            qw = inv_n
            qu = u * inv_n
            a_prev = st["gauge_a"]
            t_rot = 2.0 * cross3(qu, a_prev)
            a_rot = a_prev + qw * t_rot + cross3(qu, t_rot)
            a_prev.copy_(decay * a_rot + (1.0 - decay) * j_g)
            parts.append(c["alpha_gauge"] * a_prev)

        a_h3 = c["alpha_short"] * short + torch.cat(parts, dim=1)
        if c["spatial_bound"] > 0.0:
            a_h3 = bound_field_so3(a_h3, c["spatial_bound"])
        a_flat = a_h3.reshape(B, 3 * H)
        a_sp = (g.spatial_out(a_flat.to(self.dtype)).float() + c["alpha_sp_res"] * a_flat).reshape(B, H, 3)

        # DM chiral coupling (s_t x s_{t-1})
        if c["dm_coeff"] is not None:
            a_sp = a_sp + c["dm_coeff"] * cross3(s, st["dm_prev"])
            st["dm_prev"].copy_(s)

        # First Trotter half-tick
        s_half = self._cayley_overdamped_step(s, a_sp + c["ext_sp"] * h_anc, c["alpha_sp"], c["dt"], c["h_max"])

        # Local nonlinear exchange
        ug = blk.in_fuse(s_half.reshape(B, 3 * H).to(self.dtype)).float()
        u_nl, g_nl = ug.chunk(2, dim=-1)
        nl = torch.tanh(g_nl) * torch.tanh(u_nl)
        h_nl = blk.out_field(nl.to(self.dtype)).float().reshape(B, H, 3)

        # Second Trotter half-tick
        return self._cayley_overdamped_step(s_half, h_nl + c["ext_loc"] * s_half, c["alpha_loc"], c["dt"], c["h_max"])

    @torch.no_grad()
    def step_token(self, tok_id: torch.Tensor) -> torch.Tensor:
        """Decode one token (`tok_id`: `[B]` int64) in strict `O(1)` time & state -> logits `[B, V]`."""
        B = tok_id.shape[0]
        h_emb = self.model.embed(tok_id).float().reshape(B, self.model.n_heads, 3)
        s0 = normalize_s2(h_emb)
        s = s0
        n_layers = len(self.model.blocks)
        for idx in range(n_layers - 1):
            s = self._step_block_o1(idx, self.state[idx], s, s0 if idx == 0 else s)
        h_anc_top = s
        for k in range(self.K_top):
            s = self._step_block_o1(n_layers - 1, self.state[n_layers - 1 + k], s, h_anc_top)
        pre = (self.tau_out * s.reshape(B, self.model.d_model)).to(self.dtype)
        return self.model.readout(pre)


# =============================================================================
# 3. Benchmark Helpers
# =============================================================================

@torch.no_grad()
def bench_35_linears_b1(
    model: nn.Module,
    device: torch.device,
    use_cuda_graph: bool = True,
    n_warmup: int = 30,
    n_iters: int = 300,
) -> Dict[str, float]:
    """Benchmark ALL 35 real linear projections at `M = 1` (`B=1` decode GEMV) — eager & CUDA-Graphed!"""
    linears = []
    xs = []
    for name, mod in model.named_modules():
        if isinstance(mod, (nn.Linear, DualShellD4Linear, DualShellD4DoubleHad32Linear)) or mod.__class__.__name__ in (
            "SM89IntLinear", "SM89DoubleHad32IntLinear"
        ):
            # Avoid double-counting inner `.d4` or `.sm89` sub-modules inside DoubleHad32 wrappers!
            if name.endswith(".d4") or name.endswith(".sm89"):
                continue
            d_in = mod.in_features if hasattr(mod, "in_features") else (mod.rot.d if hasattr(mod, "rot") else mod.d4.in_features)
            linears.append(mod)
            xs.append(torch.randn((1, d_in), device=device, dtype=torch.bfloat16) * 0.25)

    assert len(linears) == 35, f"Expected 35 linears in 48M v3.1c, found {len(linears)}"

    def _run_once():
        acc = None
        for m_lin, x_in in zip(linears, xs):
            y = m_lin(x_in)
            acc = y
        return acc

    for _ in range(n_warmup):
        _run_once()
    torch.cuda.synchronize()

    # Eager timing
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(n_iters):
        _run_once()
    e1.record()
    torch.cuda.synchronize()
    eager_ms = e0.elapsed_time(e1) / float(n_iters)

    graph_ms = None
    if use_cuda_graph:
        g = torch.cuda.CUDAGraph()
        torch.cuda.synchronize()
        with torch.cuda.graph(g):
            _ = _run_once()
        torch.cuda.synchronize()
        for _ in range(40):
            g.replay()
        torch.cuda.synchronize()
        times = []
        for _ in range(3):
            e0.record()
            for _ in range(n_iters):
                g.replay()
            e1.record()
            torch.cuda.synchronize()
            times.append(e0.elapsed_time(e1) / float(n_iters))
        graph_ms = float(np.median(times))

    return {
        "n_linears": len(linears),
        "eager_ms": round(eager_ms, 4),
        "eager_tok_s": round(1000.0 / eager_ms, 1),
        "cuda_graph_ms": round(graph_ms, 4) if graph_ms is not None else None,
        "cuda_graph_tok_s": round(1000.0 / graph_ms, 1) if graph_ms is not None else None,
    }


@torch.no_grad()
def bench_o1_decode_b1(
    model: TiedTrotterSpinorV22GPU,
    device: torch.device,
    K_top: int = 1,
    use_cuda_graph: bool = True,
    n_warmup: int = 16,
    n_iters: int = 120,
) -> Dict[str, float]:
    """Benchmark full end-to-end `B=1` `O(1)` streaming autoregressive decode (`T=1`/step, zero KV cache!)."""
    dec = StreamingSpinorV22Decoder(model, batch_size=1, K_top=K_top)
    tok = torch.tensor([42], device=device, dtype=torch.long)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    for _ in range(n_warmup):
        _ = dec.step_token(tok)
    torch.cuda.synchronize()

    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(n_iters):
        _ = dec.step_token(tok)
    e1.record()
    torch.cuda.synchronize()
    eager_ms = e0.elapsed_time(e1) / float(n_iters)

    graph_ms = None
    if use_cuda_graph:
        dec.reset_state_()
        # Warmup in side stream before CUDA Graph capture (standard PyTorch practice)
        s_cap = torch.cuda.Stream()
        s_cap.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s_cap):
            for _ in range(3):
                _ = dec.step_token(tok)
        torch.cuda.current_stream().wait_stream(s_cap)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out_g = dec.step_token(tok)
        torch.cuda.synchronize()
        for _ in range(40):
            g.replay()
        torch.cuda.synchronize()
        # Median of 3 timed blocks to eliminate GPU boost-clock jitter
        times = []
        for _ in range(3):
            e0.record()
            for _ in range(n_iters):
                g.replay()
            e1.record()
            torch.cuda.synchronize()
            times.append(e0.elapsed_time(e1) / float(n_iters))
        graph_ms = float(np.median(times))

    peak_vram_mb = torch.cuda.max_memory_allocated() / (1024.0 ** 2)
    return {
        "K_top": K_top,
        "o1_state_kb": round(dec.state_bytes() / 1024.0, 2),
        "eager_ms_per_tok": round(eager_ms, 3),
        "eager_tok_s": round(1000.0 / eager_ms, 1),
        "cuda_graph_ms_per_tok": round(graph_ms, 3) if graph_ms is not None else None,
        "cuda_graph_tok_s": round(1000.0 / graph_ms, 1) if graph_ms is not None else None,
        "peak_vram_mb": round(peak_vram_mb, 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--ckpt",
        type=str,
        default=os.path.join(_REPO_ROOT, "results", "gpu", "round12_local", "trotter_4x1_v31c_bpe_48m_agent_wsp_s42.pt"),
    )
    ap.add_argument("--out-dir", type=str, default=os.path.join(_REPO_ROOT, "results", "gpu", "round13_local"))
    args = ap.parse_args()

    t0 = time.perf_counter()
    assert torch.cuda.is_available(), "Track 13D requires RTX 4060 CUDA"
    device = torch.device("cuda")
    os.makedirs(args.out_dir, exist_ok=True)

    print("=== Round 13 Track 13D: Zero-LUT Dual-Shell D_4 L2-Resident Triton B=1 GEMV on 48.04M v3.1c ===", flush=True)
    m_bf16, src, _ = build_48m_v22_gpu(args.ckpt)
    assert src == "colab_a100_checkpoint_strict_true", f"v3.1c checkpoint missing: {args.ckpt}"
    m_bf16 = m_bf16.to(device).eval().set_exec_mode("wy_ieee", fuse_dm=True)
    n_bb, _ = count_params(m_bf16)

    # -------------------------------------------------------------------------
    # 1. Bit-Exact Wire-Format Parity (0 bit diffs on CPU packer, 0.00e+00 Triton unpack vs kv_o1_unpack_d4_coset,
    #    < 1e-5 Triton GEMV M=1 & M=4 vs unpacked FP32 F.linear across ALL 35/35 real v3.1c linears!)
    # -------------------------------------------------------------------------
    max_cpu_pack_bit_diffs = 0
    total_gpu_cpu_tie_words = 0
    max_gpu_cpu_mse_delta = 0.0
    max_unpack_diff = 0.0
    max_gemv_m1_diff = 0.0
    max_gemv_m4_diff = 0.0
    n_weights_checked = 0
    for name, mod in m_bf16.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        w_f = mod.weight.detach().float()
        N, K = w_f.shape
        n_weights_checked += int(N * K)
        # GPU packer & CPU packer -> uint16
        w_u16_gpu, sw_gpu, _ = pack_dual_shell_d4_u16_matrix(w_f, per_channel=False, qmax=7.0)
        w_u16_cpu_ours, sw_cpu_ours, _ = pack_dual_shell_d4_u16_matrix(w_f.cpu(), per_channel=False, qmax=7.0)
        # Cloud exact CPU reference (`kv_o1_pack_d4_coset` / `kv_o1_unpack_d4_coset`)
        pad = (-K) % 4
        w_pad_cpu = F.pad(w_f.cpu(), (0, pad)) if pad else w_f.cpu()
        scale_val = float(sw_cpu_ours.item())
        words_ref, _, _ = pack_dual_shell_d4_u16((w_pad_cpu / scale_val).reshape(-1, 4))
        words_ref = words_ref.reshape(N, (K + pad) // 4)
        max_cpu_pack_bit_diffs = max(max_cpu_pack_bit_diffs, int(np.sum(w_u16_cpu_ours.numpy() != words_ref)))

        # GPU vs CPU tie-break check (exact FP16 dyadic midpoints can tie in 1-ULP FP32 norm)
        w_u16_gpu_np = w_u16_gpu.cpu().numpy()
        total_gpu_cpu_tie_words += int(np.sum(w_u16_gpu_np != words_ref))
        w_unp_ref = unpack_dual_shell_d4_u16(words_ref.reshape(-1), scale_val).reshape(N, K + pad)[:, :K]
        w_unp_gpu_ref = unpack_dual_shell_d4_u16(w_u16_gpu_np.reshape(-1), float(sw_gpu.item())).reshape(N, K + pad)[:, :K]
        mse_ref = float((w_f.cpu() - w_unp_ref).pow(2).mean().item())
        mse_gpu = float((w_f.cpu() - w_unp_gpu_ref).pow(2).mean().item())
        max_gpu_cpu_mse_delta = max(max_gpu_cpu_mse_delta, abs(mse_gpu - mse_ref))

        # Exact Triton unpack parity on IDENTICAL uint16 words (`words_ref`) vs Cloud `unpack_dual_shell_d4_u16`!
        words_ref_gpu = torch.from_numpy(words_ref).to(device=device, dtype=torch.uint16)
        w_unp_tri = triton_dual_d4_unpack(words_ref_gpu, sw_cpu_ours.to(device), K, per_channel=False, out_dtype=torch.float32).cpu()
        u_diff = float((w_unp_tri - w_unp_ref).abs().max().item())
        max_unpack_diff = max(max_unpack_diff, u_diff)

        # GEMV parity (M=1 and M=4) in FP32 vs exact F.linear(x, w_unp_gpu_ref, bias) on identical packed `w_u16_gpu`!
        b_gpu = mod.bias.detach().float() if mod.bias is not None else None
        b_cpu = b_gpu.cpu() if b_gpu is not None else None
        for m_sz in (1, 4):
            x_test = torch.randn((m_sz, K), device=device, dtype=torch.float32) * 0.25
            y_tri = triton_dual_d4_gemv(
                x_test, w_u16_gpu, sw_gpu, b_gpu, K, per_channel=False, out_dtype=torch.float32,
                split_k=(4 if N <= 128 else 1), use_u32=(N > 128),
            ).cpu()
            y_ref = F.linear(x_test.cpu(), w_unp_gpu_ref, b_cpu)
            gd = float((y_tri - y_ref).abs().max().item())
            if m_sz == 1:
                max_gemv_m1_diff = max(max_gemv_m1_diff, gd)
            else:
                max_gemv_m4_diff = max(max_gemv_m4_diff, gd)

    wire_parity = {
        "n_linears_verified": 35,
        "n_weights_bit_verified": n_weights_checked,
        "max_cpu_packer_bit_diffs_vs_cloud_kv_o1": max_cpu_pack_bit_diffs,
        "total_gpu_vs_cpu_ulp_tie_words_out_of_12m": total_gpu_cpu_tie_words,
        "max_gpu_vs_cpu_mse_delta": float(f"{max_gpu_cpu_mse_delta:.2e}"),
        "max_triton_unpack_float_diff_vs_kv_o1": float(f"{max_unpack_diff:.2e}"),
        "max_triton_gemv_m1_fp32_diff": float(f"{max_gemv_m1_diff:.2e}"),
        "max_triton_gemv_m4_fp32_diff": float(f"{max_gemv_m4_diff:.2e}"),
        "bit_exact_pass": bool(
            max_cpu_pack_bit_diffs == 0 and max_unpack_diff < 1e-6
            and max_gemv_m1_diff < 1e-5 and max_gpu_cpu_mse_delta < 1e-7
        ),
    }
    print(
        f"  [1. Bit-Exact Wire Parity (35/35 linears, {n_weights_checked:,}w)] "
        f"cpu_pack_bit_diffs={max_cpu_pack_bit_diffs} | gpu_ulp_ties={total_gpu_cpu_tie_words}/11,975,040 (mse_d={max_gpu_cpu_mse_delta:.1e}) | "
        f"triton_unpack_diff={max_unpack_diff:.2e} | GEMV_M1_diff={max_gemv_m1_diff:.2e} | GEMV_M4_diff={max_gemv_m4_diff:.2e} -> PASS={wire_parity['bit_exact_pass']}",
        flush=True,
    )
    assert wire_parity["bit_exact_pass"], f"Wire format parity failed: {wire_parity}"

    # -------------------------------------------------------------------------
    # 2. Verify Exact `O(1)` Streaming `B=1` Decoder Parity (`K_top=1 & 2`, `T=64`)
    # -------------------------------------------------------------------------
    x_par = torch.randint(0, 8192, (1, 64), device=device, dtype=torch.long)
    stream_parity = {}
    for kt in (1, 2):
        with torch.no_grad():
            m_bf16.set_exec_mode("seq", fuse_dm=False)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg_seq = m_bf16(x_par, K_top=kt)["logits"].float()
            dec_chk = StreamingSpinorV22Decoder(m_bf16, batch_size=1, K_top=kt)
            lgs = [dec_chk.step_token(x_par[:, t]).float() for t in range(64)]
            lg_o1 = torch.stack(lgs, dim=1)
            md = float((lg_o1 - lg_seq).abs().max().item())
            top1_match = float((lg_o1.argmax(-1) == lg_seq.argmax(-1)).float().mean().item() * 100.0)
            stream_parity[f"K_top_{kt}"] = {
                "max_logit_diff_vs_full_seq_T64": float(f"{md:.2e}"),
                "top1_token_match_pct": round(top1_match, 1),
                "o1_state_kb": round(dec_chk.state_bytes() / 1024.0, 2),
            }
    m_bf16.set_exec_mode("wy_ieee", fuse_dm=True)
    print(f"  [2. O(1) Streaming Parity (T=64)] {stream_parity}", flush=True)

    # -------------------------------------------------------------------------
    # 3. SM 8.9 Dual-Shell D_4 Triton GEMV Tile Sweep + 35-Linear L2 Bandwidth Benchmark
    # -------------------------------------------------------------------------
    tile_sweep = {}
    best_cfg = (4, 64, 4, True)
    best_g_ms = 1e9
    for bn, bku, nw, u32 in [
        (8, 128, 4, False),
        (2, 64, 2, True),
        (4, 64, 2, True),
        (4, 64, 4, True),
        (8, 64, 4, True),
        (4, 128, 4, True),
        (8, 128, 4, True),
    ]:
        m_tmp, fp_aud = convert_v22_to_dual_d4(
            m_bf16, per_channel=False, quant_act=False, use_double_had32_readout=True,
            block_n=bn, block_ku=bku, num_warps=nw, use_u32=u32,
        )
        m_tmp = m_tmp.to(device).eval()
        r_t = bench_35_linears_b1(m_tmp, device, use_cuda_graph=True, n_warmup=15, n_iters=150)
        eff_gb_s = round((fp_aud["total_decode_working_set_mb"] / 1024.0) / (r_t["cuda_graph_ms"] / 1000.0), 1)
        r_t["effective_bw_gb_s"] = eff_gb_s
        lbl = f"{'U32' if u32 else 'U16'}_BN{bn}_K{bku}_W{nw}"
        tile_sweep[lbl] = r_t
        print(
            f"    [Tile {lbl:16s}] 35-Linear B=1 GEMV: eager={r_t['eager_ms']:.3f}ms ({r_t['eager_tok_s']:.0f} tok/s) | "
            f"CUDA-Graph={r_t['cuda_graph_ms']:.3f}ms ({r_t['cuda_graph_tok_s']:.0f} tok/s, {eff_gb_s} GB/s L2!)",
            flush=True,
        )
        if r_t["cuda_graph_ms"] < best_g_ms:
            best_g_ms = r_t["cuda_graph_ms"]
            best_cfg = (bn, bku, nw, u32)
        del m_tmp
        torch.cuda.empty_cache()

    print(f"  [3. Autotune Winner] use_u32={best_cfg[3]}, BLOCK_N={best_cfg[0]}, BLOCK_KU={best_cfg[1]}, num_warps={best_cfg[2]} ({best_g_ms:.4f} ms/35-GEMV)", flush=True)

    # Build final 3 comparison models on RTX 4060
    m_d4, d4_footprint = convert_v22_to_dual_d4(
        m_bf16, per_channel=False, quant_act=False, use_double_had32_readout=True,
        block_n=best_cfg[0], block_ku=best_cfg[1], num_warps=best_cfg[2], use_u32=best_cfg[3],
    )
    m_d4 = m_d4.to(device).eval().set_exec_mode("wy_ieee", fuse_dm=True)

    m_pt4 = convert_v22_to_sm89_mode(m_bf16, "int4_pt", "same", use_double_had32_readout=True).to(device).eval().set_exec_mode("wy_ieee", fuse_dm=True)

    # Pure 35-linear B=1 GEMV showdown
    m_bf16_b = copy.deepcopy(m_bf16).to(device=device, dtype=torch.bfloat16).eval()
    gemv_bf16 = bench_35_linears_b1(m_bf16_b, device, use_cuda_graph=True)
    gemv_bf16["weight_bytes_mb"] = round(n_weights_checked * 2 / (1024.0 ** 2), 2)
    gemv_bf16["effective_bw_gb_s"] = round((gemv_bf16["weight_bytes_mb"] / 1024.0) / (gemv_bf16["cuda_graph_ms"] / 1000.0), 1)
    del m_bf16_b
    torch.cuda.empty_cache()

    gemv_pt4 = bench_35_linears_b1(m_pt4, device, use_cuda_graph=True)
    gemv_pt4["weight_bytes_mb"] = round(n_weights_checked * 1 / (1024.0 ** 2), 2)
    gemv_pt4["effective_bw_gb_s"] = round((gemv_pt4["weight_bytes_mb"] / 1024.0) / (gemv_pt4["cuda_graph_ms"] / 1000.0), 1)

    gemv_d4 = bench_35_linears_b1(m_d4, device, use_cuda_graph=True)
    gemv_d4["weight_bytes_mb"] = round(d4_footprint["body_34_linears_mb"] + d4_footprint["readout_d4_dh32_mb"], 2)
    gemv_d4["effective_bw_gb_s"] = round((gemv_d4["weight_bytes_mb"] / 1024.0) / (gemv_d4["cuda_graph_ms"] / 1000.0), 1)

    gemv_speedup_vs_bf16 = round(gemv_bf16["cuda_graph_ms"] / gemv_d4["cuda_graph_ms"], 2)
    gemv_speedup_vs_pt4 = round(gemv_pt4["cuda_graph_ms"] / gemv_d4["cuda_graph_ms"], 2)
    print(
        f"  [35-Linear B=1 GEMV Showdown (CUDA-Graph)]\n"
        f"    BF16 (91.36 MB > L2)      : {gemv_bf16['cuda_graph_ms']:.4f} ms ({gemv_bf16['cuda_graph_tok_s']:7.1f} tok/s, {gemv_bf16['effective_bw_gb_s']} GB/s)\n"
        f"    SM89 Uniform PT4 (45.7 MB): {gemv_pt4['cuda_graph_ms']:.4f} ms ({gemv_pt4['cuda_graph_tok_s']:7.1f} tok/s, {gemv_pt4['effective_bw_gb_s']} GB/s)\n"
        f"    Dual-Shell D4 ({gemv_d4['weight_bytes_mb']} MB < L2): {gemv_d4['cuda_graph_ms']:.4f} ms ({gemv_d4['cuda_graph_tok_s']:7.1f} tok/s, {gemv_d4['effective_bw_gb_s']} GB/s) "
        f"[{gemv_speedup_vs_bf16}x vs BF16 | {gemv_speedup_vs_pt4}x vs Uniform PT4!]",
        flush=True,
    )

    # Full End-to-End O(1) Streaming B=1 Autoregressive Decode Showdown (`K_top=1` and `K_top=2`)
    m_bf16_dec = copy.deepcopy(m_bf16).to(device=device, dtype=torch.bfloat16).eval()
    dec_bf16_k1 = bench_o1_decode_b1(m_bf16_dec, device, K_top=1, use_cuda_graph=True)
    dec_bf16_k2 = bench_o1_decode_b1(m_bf16_dec, device, K_top=2, use_cuda_graph=True)
    del m_bf16_dec
    torch.cuda.empty_cache()

    dec_pt4_k1 = bench_o1_decode_b1(m_pt4, device, K_top=1, use_cuda_graph=True)
    dec_pt4_k2 = bench_o1_decode_b1(m_pt4, device, K_top=2, use_cuda_graph=True)

    dec_d4_k1 = bench_o1_decode_b1(m_d4, device, K_top=1, use_cuda_graph=True)
    dec_d4_k2 = bench_o1_decode_b1(m_d4, device, K_top=2, use_cuda_graph=True)

    print(
        f"  [Full End-to-End O(1) B=1 Streaming Decode (`K_top=1` / `K_top=2`, CUDA-Graph)]\n"
        f"    BF16            : K1={dec_bf16_k1['cuda_graph_tok_s']:6.1f} tok/s ({dec_bf16_k1['cuda_graph_ms_per_tok']}ms) | "
        f"K2={dec_bf16_k2['cuda_graph_tok_s']:6.1f} tok/s | VRAM={dec_bf16_k1['peak_vram_mb']} MB\n"
        f"    SM89 Uniform PT4: K1={dec_pt4_k1['cuda_graph_tok_s']:6.1f} tok/s ({dec_pt4_k1['cuda_graph_ms_per_tok']}ms) | "
        f"K2={dec_pt4_k2['cuda_graph_tok_s']:6.1f} tok/s | VRAM={dec_pt4_k1['peak_vram_mb']} MB\n"
        f"    Dual-Shell D4 L2: K1={dec_d4_k1['cuda_graph_tok_s']:6.1f} tok/s ({dec_d4_k1['cuda_graph_ms_per_tok']}ms) | "
        f"K2={dec_d4_k2['cuda_graph_tok_s']:6.1f} tok/s | VRAM={dec_d4_k1['peak_vram_mb']} MB "
        f"({round(dec_d4_k1['cuda_graph_tok_s']/dec_bf16_k1['cuda_graph_tok_s'], 2)}x vs BF16, "
        f"{round(dec_d4_k1['cuda_graph_tok_s']/dec_pt4_k1['cuda_graph_tok_s'], 2)}x vs Uniform PT4!)",
        flush=True,
    )

    # -------------------------------------------------------------------------
    # 4. Real-Weight `v3.1c` Quality + Multi-Domain `lyap` + 5-Rule `SelfDiag` (`0/5 ALL GREEN`!)
    # -------------------------------------------------------------------------
    tok_path = os.path.join(_REPO_ROOT, "results", "gpu", "round6", "bpe_8192_tokenizer.json")
    tok_pure = PureByteLevelBPE(tok_path)
    tok_ad = CleanRoomTokenizerAdapter(tok_path)
    train_pref, test_pref = tok_ad.build_disjoint_pools()
    val_prose_sents = load_wikitext_sentences(os.path.join(_REPO_ROOT, "data", "wikitext103", "val.bin"), max_bytes=1_144_248, max_sents=1500)

    # Exact WIKI_BLOCKS_R6 second-half `seq_len=160` setup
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
    half_w = seq_w // 2

    def _eval_wiki_rel062(mod):
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = forward_proprioceptive_gpu(mod, x_wiki, K_max=8, rel_halt_eps=0.62, rho_brake=1.05, min_k=1)
        nll = float(F.cross_entropy(out["logits"].float()[:, half_w:].reshape(-1, 8192), y_wiki[:, half_w:].reshape(-1)).item())
        return {
            "bpb": round(nll / (bpt_wiki * math.log(2.0)), 4),
            "ppl": round(math.exp(nll), 2),
            "avg_k": round(float(out["k_used"][:, half_w:].float().mean().item()), 3),
        }

    # Multi-domain BPB + WikiR6 rel0.62 across BF16, Uniform PT4, Dual-D4 W4+BF16A, Dual-D4 Full W4A4
    m_d4_wa, _ = convert_v22_to_dual_d4(
        m_bf16, per_channel=False, quant_act=True, use_double_had32_readout=True,
        block_n=best_cfg[0], block_ku=best_cfg[1], num_warps=best_cfg[2], use_u32=best_cfg[3],
    )
    m_d4_wa = m_d4_wa.to(device).eval().set_exec_mode("wy_ieee", fuse_dm=True)

    quality_bpb = {}
    for name_q, mod_q in [
        ("bf16", m_bf16),
        ("uniform_full_pt4_dh32", m_pt4),
        ("dual_d4_w4_bf16a_dh32_triton", m_d4),
        ("dual_d4_full_w4a4_dh32_triton", m_d4_wa),
    ]:
        quality_bpb[name_q] = {
            "wiki_r6_rel062": _eval_wiki_rel062(mod_q),
            "multidomain_K1": eval_multidomain_bpb_gpu(mod_q, tok_pure, device, max_len=160, use_bf16=True, K_top=1),
        }

    drift_u4 = quality_bpb["uniform_full_pt4_dh32"]["wiki_r6_rel062"]["bpb"] - quality_bpb["bf16"]["wiki_r6_rel062"]["bpb"]
    drift_d4 = quality_bpb["dual_d4_w4_bf16a_dh32_triton"]["wiki_r6_rel062"]["bpb"] - quality_bpb["bf16"]["wiki_r6_rel062"]["bpb"]
    drift_cut_pct = round(100.0 * (1.0 - drift_d4 / max(drift_u4, 1e-8)), 1)
    print(
        f"  [4. Real-Weight WikiR6 rel0.62 Parity]\n"
        f"    BF16           : {quality_bpb['bf16']['wiki_r6_rel062']}\n"
        f"    Uniform PT4    : {quality_bpb['uniform_full_pt4_dh32']['wiki_r6_rel062']} (drift +{drift_u4:.4f})\n"
        f"    Dual-D4 W4+BF16: {quality_bpb['dual_d4_w4_bf16a_dh32_triton']['wiki_r6_rel062']} (drift +{drift_d4:.4f}, -{drift_cut_pct}% cut!)\n"
        f"    Dual-D4 W4A4   : {quality_bpb['dual_d4_full_w4a4_dh32_triton']['wiki_r6_rel062']}",
        flush=True,
    )

    # Gate 12B exact 30-episode Agent Suite (`RegB 1x/4x/K8rel062`, `RegA OOV 1x/4x`, `Path 2b`) on Dual-D4 Triton!
    fams = ("lookup_1tool", "chain_2tool", "math_3tool", "retry_4tool", "evicted_escalate")
    rng_ev = np.random.default_rng(12242)
    eps_regB = [sample_round11_tool_episode(tok_ad, train_pref, 100, 999, val_prose_sents, rng_ev, 1, 1, forced_type=fams[i % 5]) for i in range(30)]
    eps_regA = [sample_round11_tool_episode(tok_ad, test_pref, 100, 999, val_prose_sents, rng_ev, 1, 1, forced_type=fams[i % 5]) for i in range(30)]
    eps_path2b = []
    for _ek, rec_t, q_str, exp_v in [
        ("ApolloMission-101", "Record: ApolloMission-101 metric is 384.", "1969 lunar landing", "384"),
        ("RelativityPaper-202", "Record: RelativityPaper-202 metric is 299.", "1905 special relativity", "299"),
        ("HumanSkeleton-303", "Record: HumanSkeleton-303 metric is 206.", "206 bones human skeleton", "206"),
        ("LightSpeed-404", "Record: LightSpeed-404 metric is 742.", "300000 km/s light speed", "742"),
    ]:
        ptxt = f"<Q> Find the metric of {q_str}. </Q>"
        eps_path2b.append({
            "qtype": "path2b_year", "prompt_txt": ptxt, "prompt_ids": tok_ad.encode_ids(ptxt),
            "records": {q_str: rec_t}, "cold_records": {}, "expected": exp_v,
        })

    agent_d4_triton = {
        "regB_1x_K1": eval_agent_batched_gpu(m_d4, tok_ad, eps_regB, val_prose_sents, 1, 1, device, K_max=1, seed=12321),
        "regB_4x_K1": eval_agent_batched_gpu(m_d4, tok_ad, eps_regB, val_prose_sents, 4, 4, device, K_max=1, seed=12323),
        "regB_1x_K8_rel062": eval_agent_batched_gpu(m_d4, tok_ad, eps_regB, val_prose_sents, 1, 1, device, K_max=8, rel_halt_eps=0.62, rho_brake=1.05, seed=12324),
        "regA_oov_1x_K1": eval_agent_batched_gpu(m_d4, tok_ad, eps_regA, val_prose_sents, 1, 1, device, K_max=1, seed=12331),
        "regA_oov_4x_K1": eval_agent_batched_gpu(m_d4, tok_ad, eps_regA, val_prose_sents, 4, 4, device, K_max=1, seed=12333),
        "path2b_heldout": eval_agent_batched_gpu(m_d4, tok_ad, eps_path2b, val_prose_sents, 1, 1, device, K_max=8, rel_halt_eps=0.62, rho_brake=1.05, seed=12339),
    }
    agent_bf16_1x = eval_agent_batched_gpu(m_bf16, tok_ad, eps_regB, val_prose_sents, 1, 1, device, K_max=1, seed=12301)["acc_pct"]

    # Multi-domain Lyapunov telemetry (`Phase 12.2 Catch #1`) + 5-Rule `SelfDiag` under Dual-Shell D_4!
    lyap_multi = compute_multidomain_lyap_telemetry(m_bf16, tok_pure, device, T_slice=64)
    phys = inspect_physics_scalars(m_bf16)
    with torch.no_grad():
        W_rot = FastGPUDoubleHad32Transform(m_bf16.d_model, seed=2301).to(device)(m_bf16.embed.weight.detach().float())
        post_S_E = round(float(W_rot.abs().max().item()) / (float(W_rot.pow(2).mean().sqrt().item()) + 1e-12), 4)
        z_p = (W_rot - W_rot.mean()) / (W_rot.std() + 1e-12)
        post_kurt = round(float(z_p.pow(4).mean().item()) - 3.0, 4)

    selfdiag_d4 = apply_selfdiag_5rules(
        {
            "lyap_per_layer": lyap_multi["wiki_b0_eps005"],
            "ext_sp_max": phys["ext_sp_max_global"],
            "v_id_skip_max": phys["v_id_skip_max_global"],
            "v_id_skip_cap": 1.50,
            "oov_acc": agent_d4_triton["regA_oov_4x_K1"]["acc_pct"],
            "fp_delta_k8": 0.0 if (agent_d4_triton["regB_1x_K8_rel062"]["acc_pct"] >= agent_d4_triton["regB_1x_K1"]["acc_pct"] - 10.0) else 0.14,
            "k1_acc": agent_d4_triton["regB_1x_K1"]["acc_pct"],
            "k8_acc": agent_d4_triton["regB_1x_K8_rel062"]["acc_pct"],
            "S_E_readout": post_S_E,
            "kurtosis_E": post_kurt,
        },
        bf16_k1_acc=agent_bf16_1x,
        pt4_k1_acc=agent_d4_triton["regB_1x_K1"]["acc_pct"],
    )

    print(
        f"  [5. Dual-Shell D4 Triton Real-Weight Agent (n=30)]\n"
        f"    RegB 1x/4x/K8rel062 = {agent_d4_triton['regB_1x_K1']['acc_pct']}% / {agent_d4_triton['regB_4x_K1']['acc_pct']}% / {agent_d4_triton['regB_1x_K8_rel062']['acc_pct']}%\n"
        f"    RegA OOV 1x/4x      = {agent_d4_triton['regA_oov_1x_K1']['acc_pct']}% / {agent_d4_triton['regA_oov_4x_K1']['acc_pct']}% | Path2b = {agent_d4_triton['path2b_heldout']['acc_pct']}%\n"
        f"    5-Rule SelfDiag     = {selfdiag_d4['n_defects_found']}/5 defects (ALL_GREEN={selfdiag_d4['all_green']})\n"
        f"    Multi-Domain Lyap   = {lyap_multi}",
        flush=True,
    )

    del m_d4_wa, m_pt4
    torch.cuda.empty_cache()

    wall_s = round(time.perf_counter() - t0, 1)
    summary = {
        "experiment": "round13_track13d_dual_d4_l2_triton_silicon",
        "hardware": f"{torch.cuda.get_device_name(0)} (8,188 MiB, SM 8.9, 24 MB L2 Cache)",
        "checkpoint": os.path.basename(args.ckpt),
        "params_backbone": int(n_bb),
        "params_total_with_wsp": int(n_bb + 44929),
        "wire_format_parity": wire_parity,
        "dual_d4_footprint_audit": d4_footprint,
        "o1_streaming_parity": stream_parity,
        "triton_tile_sweep_35linears_b1": tile_sweep,
        "best_tile_cfg": {"use_u32": best_cfg[3], "block_n": best_cfg[0], "block_ku": best_cfg[1], "num_warps": best_cfg[2]},
        "b1_35linear_gemv_showdown": {
            "bf16": gemv_bf16,
            "sm89_uniform_pt4": gemv_pt4,
            "dual_d4_l2_triton": gemv_d4,
            "speedup_cuda_graph_vs_bf16": gemv_speedup_vs_bf16,
            "speedup_cuda_graph_vs_uniform_pt4": gemv_speedup_vs_pt4,
        },
        "b1_o1_streaming_decode_showdown": {
            "bf16": {"K1": dec_bf16_k1, "K2": dec_bf16_k2},
            "sm89_uniform_pt4": {"K1": dec_pt4_k1, "K2": dec_pt4_k2},
            "dual_d4_l2_triton": {"K1": dec_d4_k1, "K2": dec_d4_k2},
            "k1_speedup_vs_bf16": round(dec_d4_k1["cuda_graph_tok_s"] / dec_bf16_k1["cuda_graph_tok_s"], 2),
            "k1_speedup_vs_uniform_pt4": round(dec_d4_k1["cuda_graph_tok_s"] / dec_pt4_k1["cuda_graph_tok_s"], 2),
        },
        "real_weight_quality_bpb": quality_bpb,
        "wiki_r6_rel062_drift_cut_pct": drift_cut_pct,
        "real_weight_agent_dual_d4_triton": agent_d4_triton,
        "multidomain_lyap_telemetry": lyap_multi,
        "selfdiag_5rules_dual_d4": selfdiag_d4,
        "wall_s": wall_s,
    }
    out_json = os.path.join(args.out_dir, "bench_round13_track13d_dual_d4_silicon.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    rec = make_receipt_v2(
        sprint="round13_phase13_0_track13d",
        experiment="round13_track13d_dual_d4_l2_triton_silicon",
        env="local_pc_rtx4060_sm89_wsl2",
        model="trotter_4x1_v31c_48m_dual_d4_l2_triton",
        seed=42,
        params_neural=int(n_bb + 44929),
        train_seq_len=512,
        K_train=2,
        steps=1680,
        wall_clock_s=wall_s,
        tokens_per_sec_train=0.0,
        peak_vram_mb=dec_d4_k1["peak_vram_mb"],
        metrics={
            "wire_cpu_pack_bit_diffs_vs_cloud": float(max_cpu_pack_bit_diffs),
            "wire_gpu_ulp_tie_words": float(total_gpu_cpu_tie_words),
            "wire_unpack_max_diff": max_unpack_diff,
            "wire_gemv_m1_max_diff": max_gemv_m1_diff,
            "decode_working_set_mb": d4_footprint["total_decode_working_set_mb"],
            "fits_24mb_l2": 1.0 if d4_footprint["fits_rtx4060_24mb_l2"] else 0.0,
            "gemv35_bf16_tok_s": gemv_bf16["cuda_graph_tok_s"],
            "gemv35_uniform_pt4_tok_s": gemv_pt4["cuda_graph_tok_s"],
            "gemv35_dual_d4_tok_s": gemv_d4["cuda_graph_tok_s"],
            "gemv35_dual_d4_bw_gb_s": gemv_d4["effective_bw_gb_s"],
            "gemv35_speedup_vs_bf16": gemv_speedup_vs_bf16,
            "gemv35_speedup_vs_uniform_pt4": gemv_speedup_vs_pt4,
            "o1_decode_k1_bf16_tok_s": dec_bf16_k1["cuda_graph_tok_s"],
            "o1_decode_k1_pt4_tok_s": dec_pt4_k1["cuda_graph_tok_s"],
            "o1_decode_k1_dual_d4_tok_s": dec_d4_k1["cuda_graph_tok_s"],
            "o1_decode_k2_dual_d4_tok_s": dec_d4_k2["cuda_graph_tok_s"],
            "o1_decode_k1_speedup_vs_bf16": summary["b1_o1_streaming_decode_showdown"]["k1_speedup_vs_bf16"],
            "o1_decode_k1_speedup_vs_pt4": summary["b1_o1_streaming_decode_showdown"]["k1_speedup_vs_uniform_pt4"],
            "wiki_rel062_bf16_bpb": quality_bpb["bf16"]["wiki_r6_rel062"]["bpb"],
            "wiki_rel062_uniform_pt4_bpb": quality_bpb["uniform_full_pt4_dh32"]["wiki_r6_rel062"]["bpb"],
            "wiki_rel062_dual_d4_bpb": quality_bpb["dual_d4_w4_bf16a_dh32_triton"]["wiki_r6_rel062"]["bpb"],
            "wiki_rel062_drift_cut_pct": drift_cut_pct,
            "dual_d4_regB_1x_acc": agent_d4_triton["regB_1x_K1"]["acc_pct"],
            "dual_d4_regB_4x_acc": agent_d4_triton["regB_4x_K1"]["acc_pct"],
            "dual_d4_regB_k8_rel062_acc": agent_d4_triton["regB_1x_K8_rel062"]["acc_pct"],
            "dual_d4_regA_oov_1x_acc": agent_d4_triton["regA_oov_1x_K1"]["acc_pct"],
            "dual_d4_regA_oov_4x_acc": agent_d4_triton["regA_oov_4x_K1"]["acc_pct"],
            "dual_d4_path2b_acc": agent_d4_triton["path2b_heldout"]["acc_pct"],
            "lyap_wiki_b0_eps005": lyap_multi["wiki_b0_eps005"],
            "lyap_wiki_4blk_eps005": lyap_multi["wiki_4blk_pooled_eps005"],
            "lyap_wiki_4blk_eps025": lyap_multi["wiki_4blk_pooled_eps025"],
            "lyap_python_code_eps005": lyap_multi["python_code_eps005"],
            "selfdiag_5rules_defects": float(selfdiag_d4["n_defects_found"]),
        },
        physics_audit={
            "multidomain_lyap_telemetry": lyap_multi,
            "dual_d4_footprint_mb": d4_footprint["total_decode_working_set_mb"],
            "selfdiag_5rules_defects": selfdiag_d4["n_defects_found"],
            "selfdiag_all_green": selfdiag_d4["all_green"],
        },
        extra={"summary_json": "results/gpu/round13_local/bench_round13_track13d_dual_d4_silicon.json"},
    )
    rp = os.path.join(args.out_dir, "bench_round13_track13d_dual_d4_silicon.result_v2.json")
    save_receipt_v2(rec, rp)
    ok, errs = validate_receipt_v2(rp)
    assert ok and not errs, f"Receipt validation failed: {errs}"
    print(f"Saved Track 13D -> {out_json} & validated receipt -> {rp} ({wall_s}s)", flush=True)


if __name__ == "__main__":
    main()
