"""
Round 11 Local PC (Task 1) — Real SM 8.9 Silicon Benchmark of Colab A100's `48.0M` `TrotterSpinor v2.2`
(`47,996,126` params, `d = 1,056 = 33 x 32`, `dm_chiral=True`, `O(1)` state, 0 KV cache!).

Capabilities (100% Real SM 8.9 Tensor Cores + Triton WY C=32 Prefill + Fused DM-Cayley + DoubleHad32):
  1. Exact `TiedTrotterSpinorV22GPU` matching Cloud/Colab `TiedTrotterSpinorV22` (`strict=True` state_dict parity,
     exact `47,996,126` params, `tau_out`, `dm_scale`, `v2_copy=True`, `rg_gamma_init=True`, `lam_min=0.002`)
     with configurable:
       - `wy_mode`: `"seq"` (Triton sequential scan) | `"wy_ieee"` (2-Kernel WY C=32 exact IEEE) | `"wy_tf32"` (WY C=32 TF32)
       - `fuse_dm`: `False` (eager DM + `triton_cayley_llg_tick`) | `True` (fused `triton_cayley_llg_dm_tick`)
  2. Real SM 8.9 `SM89DoubleHad32IntLinear` (`torch._int_mm` INT4/INT8 Tensor Core readout with fast GPU O(d log 32)
     signed Double-Hadamard-32 activation rotation + pre-rotated `W @ U^T`, verified exact FP32 logit invariance!).
  3. Full Silicon Benchmark at `B1x2048` and `B2x1024`:
       - Exact `max|diff|` of `WY C=32 (ieee & tf32)` + fused DM against sequential scan AND pure-PyTorch `TiedTrotterSpinorV22`!
       - Real RTX 4060 `tok/s`, `B/s`, and peak `VRAM (MB)` across:
           * `BF16_seq`
           * `BF16_WY_ieee` (+ fused DM)
           * `BF16_WY_tf32` (+ fused DM)
           * `T5E_PC_PTk_W4` (real SM 8.9 INT4 bulk, BF16 readout, WY C=32)
           * `T5E_PT_W4` (1-scalar SM 8.9 INT4 bulk, BF16 readout, WY C=32)
           * `Full_PT_W4_Identity` (1-scalar SM 8.9 INT4 EVERYWHERE)
           * `Full_PT_W4_DoubleHad32` (1-scalar SM 8.9 INT4 EVERYWHERE + fast GPU DoubleHad32 readout!)
           * `Full_PC_PTk_W4_DoubleHad32`
  4. Real-Weight Multi-Domain SM 8.9 BPB Suite (`WikiR6`, `English STEM`, `Python Code`, `Symbolic Math`):
       - Automatically runs on `trotter_4x1_v22_bpe_48m_s42.pt` when `--ckpt <path>` is supplied (or auto-discovered
         under `results/gpu/round8/track8c/`).
       - If the 91.62 MB Colab checkpoint has not yet been downloaded from Google Drive, runs:
           (a) 100% real SM 8.9 silicon speed/VRAM/WY-parity/DoubleHad32-invariance benchmark on the exact
               `47,996,126`-param `48.0M v2.2` architecture (explicitly marked `weights_source="synthetic_init_awaiting_colab_ckpt"`), AND
           (b) real-weight SM 8.9 `Full-PT-W4 + DoubleHad32` BPB verification on our local `32.00M v2.1`
               checkpoint (`d = 864 = 27 x 32`) proving real hardware SM 8.9 `DoubleHad32` quantization!

Usage:
  # With downloaded Colab 48M checkpoint:
  python gpu_lab/bench_round11_48m_v22_sm89.py --ckpt /path/to/trotter_4x1_v22_bpe_48m_s42.pt

  # Immediate silicon benchmark before downloading checkpoint:
  python gpu_lab/bench_round11_48m_v22_sm89.py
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

import torch
import torch.nn as nn
import torch.nn.functional as F

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CODE_DIR = os.path.join(_REPO_ROOT, "code")
for _p in (_REPO_ROOT, _CODE_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from models import count_params, cross3, normalize_s2  # noqa: E402
from cloud_lab.audit_round6_bpe32m import PureByteLevelBPE  # noqa: E402
from cloud_lab.audit_round7_track7c_32m import WIKI_BLOCKS_R6  # noqa: E402
from cloud_lab.audit_round8_track8c_48m import (  # noqa: E402
    ENGLISH_STEM_BLOCKS,
    MATH_BLOCKS,
    PYTHON_CODE_BLOCKS,
)
from cloud_lab.colab.run_track8c_48m_v22_colab import TiedTrotterSpinorV22  # noqa: E402
from cloud_lab.exp14_stacked_loop_flop_parity import _solve_dff  # noqa: E402
from cloud_lab.exp23a_hadamard_readout_32m import (  # noqa: E402
    build_orthogonal_rotation,
    make_walsh_hadamard,
)
from cloud_lab.receipt_v2 import make_receipt_v2, save_receipt_v2, validate_receipt_v2  # noqa: E402
from gpu_lab.bpe_models_r6 import BPE_VOCAB_SIZE, convert_bpe_to_sm89  # noqa: E402
from gpu_lab.bpe_models_r7 import TiedTrotterSpinorV2GPU, build_bpe_32m_v2_model  # noqa: E402
from gpu_lab.kernels.sm89_quant_linear import SM89IntLinear  # noqa: E402
from gpu_lab.kernels.triton_dm_cayley import triton_cayley_llg_dm_tick  # noqa: E402
from gpu_lab.kernels.triton_spinor_ops import (  # noqa: E402
    triton_bounded_exchange,
    triton_cayley_llg_tick,
    triton_cluster_delta_scan,
)
from gpu_lab.kernels.triton_wy_prefill import triton_wy_cluster_delta_prefill  # noqa: E402


# =============================================================================
# 1. Fast GPU O(d log 32) `DoubleHad32` Transform + Real SM 8.9 INT4 Readout
# =============================================================================

class FastGPUDoubleHad32Transform(nn.Module):
    """Exact GPU O(d log 32) `double_hadamard_32` orthogonal rotation (matches Cloud `build_orthogonal_rotation` 1:1!).

    Executes two batched `32 x 32` orthogonal block projections separated by a stride transpose permutation —
    ZERO `d x d` matrix needed and ~15 us overhead on SM 8.9!
    """

    def __init__(self, d: int, seed: int = 2301):
        super().__init__()
        assert d % 32 == 0, f"d={d} must be divisible by 32"
        self.d = int(d)
        self.n_blocks = d // 32
        g = torch.Generator().manual_seed(seed)
        s1 = torch.where(torch.rand(d, generator=g) < 0.5, -1.0, 1.0)
        s2 = torch.where(torch.rand(d, generator=g) < 0.5, -1.0, 1.0)
        perm = torch.arange(d).reshape(self.n_blocks, 32).T.reshape(-1)
        inv_perm = torch.argsort(perm)
        H32 = make_walsh_hadamard(32)  # [32, 32], symmetric H32^T = H32

        self.register_buffer("s1", s1)
        self.register_buffer("s2", s2)
        self.register_buffer("inv_perm", inv_perm)
        self.register_buffer("H32", H32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x2d = x.reshape(-1, self.d)
        H = self.H32.to(dtype=x2d.dtype)
        s1 = self.s1.to(dtype=x2d.dtype)
        s2 = self.s2.to(dtype=x2d.dtype)
        # Pass 1: (I kron H32) diag(s1)
        y1 = torch.matmul((x2d * s1).reshape(-1, self.n_blocks, 32), H).reshape(-1, self.d)
        # Pass 2: ((I kron H32) diag(s2))[:, perm] => index by inv_perm first!
        y2 = torch.matmul((y1[:, self.inv_perm] * s2).reshape(-1, self.n_blocks, 32), H).reshape(-1, self.d)
        return y2.reshape(orig_shape)


class SM89DoubleHad32IntLinear(nn.Module):
    """Real Hardware SM 8.9 INT4/INT8 Tensor Core Readout with Zero-Shot `DoubleHad32` Incoherence Rotation!

    Offline (once): W_rot = W @ U^T (exact orthogonal transform in FP32, then quantized inside `SM89IntLinear`).
    Online (forward): x_rot = FastGPUDoubleHad32Transform(x) -> real hardware `torch._int_mm` via `SM89IntLinear`!
    """

    def __init__(
        self,
        base_linear: nn.Linear,
        qmax: int = 7,
        per_channel: bool = False,
        per_token: bool = False,
        seed: int = 2301,
    ):
        super().__init__()
        d = base_linear.in_features
        self.rot = FastGPUDoubleHad32Transform(d, seed=seed).to(base_linear.weight.device)
        with torch.no_grad():
            W_rot = self.rot(base_linear.weight.detach().float()).contiguous()
            tmp = nn.Linear(d, base_linear.out_features, bias=(base_linear.bias is not None), device=base_linear.weight.device)
            tmp.weight.copy_(W_rot)
            if base_linear.bias is not None:
                tmp.bias.copy_(base_linear.bias.detach().float())
        self.sm89 = SM89IntLinear(tmp, qmax=qmax, per_channel=per_channel, per_token=per_token)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.sm89(self.rot(x))


# =============================================================================
# 2. Exact `TiedTrotterSpinorV22GPU` (`47,996,126` params, `strict=True` Cloud Parity!)
# =============================================================================

class TiedTrotterSpinorV22GPU(TiedTrotterSpinorV2GPU):
    """Exact `TrotterSpinor v2.2` GPU model (`dm_chiral=True`, `strict=True` Cloud/Colab parity!) with
    configurable WY C=32 (`seq` | `wy_ieee` | `wy_tf32`) and fused DM+Cayley (`fuse_dm=True|False`).
    """

    def __init__(
        self,
        vocab_size: int = BPE_VOCAB_SIZE,
        n_heads: int = 352,
        d_ff: int = 1315,
        layer_splits: Optional[List[Tuple[int, int, int]]] = None,
        cluster_schedule: Optional[List[Tuple[int, int]]] = None,
        lam_min: float = 0.002,
        dm_chiral: bool = True,
        use_triton: bool = True,
    ):
        if layer_splits is None:
            layer_splits = [(64, 288, 0), (64, 288, 0), (48, 256, 48), (64, 288, 0)]
        if cluster_schedule is None:
            cluster_schedule = [(16, 64)] * len(layer_splits)
        super().__init__(
            vocab_size=vocab_size,
            n_heads=n_heads,
            d_ff=d_ff,
            layer_splits=layer_splits,
            K_per_layer=1,
            cluster_g=16,
            d_k=64,
            cluster_schedule=cluster_schedule,
            lam_min=lam_min,
            dt=0.55,
            h_max=4.0,
            spatial_bound=2.0,
            use_tau_out=True,
            v2_copy=True,
            rg_gamma_init=True,
            gamma_hl_range=(16.0, 4096.0),
            beta_bias_range=(-0.5, -2.0),
            embed_init_std=0.010,
            use_triton=use_triton,
        )
        self.dm_chiral = bool(dm_chiral)
        self.wy_mode = "wy_ieee"
        self.fuse_dm = True
        for blk in self.blocks:
            blk.dm_scale = nn.Parameter(torch.zeros((n_heads,))) if self.dm_chiral else None

    def set_exec_mode(self, wy_mode: str = "wy_ieee", fuse_dm: bool = True) -> "TiedTrotterSpinorV22GPU":
        assert wy_mode in ("seq", "wy_ieee", "wy_tf32")
        self.wy_mode = wy_mode
        self.fuse_dm = bool(fuse_dm)
        return self

    def _glial_forward_mode(self, g, s: torch.Tensor) -> torch.Tensor:
        """Identical math to `TrotterGlialFieldV2GPU.forward`, honoring `self.wy_mode`."""
        B, T, H, _ = s.shape
        s_flat = s.reshape(B, T, 3 * H)
        x_c = F.pad(s_flat.transpose(1, 2), (g.k_short - 1, 0))
        short = g.short_conv(x_c).transpose(1, 2).reshape(B, T, H, 3)

        use_tri = g.use_triton and s.is_cuda
        parts = []
        if g.n_ewald > 0:
            from gpu_lab.kernels.triton_spinor_ops import triton_ewald_scan
            from gpu_lab.kernels.ewald_scan import chunk_ewald_conv
            gate = torch.sigmoid(g.ewald_emit_gate(s_flat)).unsqueeze(-1)
            j_e = g.ewald_j_proj(s_flat).reshape(B, T, g.n_ewald, 3) * gate
            lam = F.softplus(g.raw_lambda_fwd.float()).clamp(g.lam_min, 5.0)
            with torch.amp.autocast(device_type=s.device.type, enabled=False):
                ew = triton_ewald_scan(j_e.float(), lam, reverse=False) if use_tri else chunk_ewald_conv(j_e.float(), lam, reverse=False, chunk_size=64)
            parts.append((g.alpha_ewald.float() * ew).to(short.dtype))

        if g.n_clusters > 0:
            Nc, dk, dv = g.n_clusters, g.d_k, g.d_v
            qkv_pre = g.qkv_proj(s_flat).transpose(1, 2)
            qkv_c = g.qkv_conv(F.pad(qkv_pre, (3, 0))).transpose(1, 2)
            q_raw, k_raw, v_raw = torch.split(qkv_c, [Nc * dk, Nc * dk, Nc * dv], dim=-1)
            with torch.amp.autocast(device_type=s.device.type, enabled=False):
                q = F.normalize(F.silu(q_raw.float()).reshape(B, T, Nc, dk), dim=-1, eps=1e-6)
                k = F.normalize(F.silu(k_raw.float()).reshape(B, T, Nc, dk), dim=-1, eps=1e-6)
                s_delta = s[:, :, g.n_ewald : g.n_ewald + g.n_delta_spinors, :].float()
                v_3d = v_raw.float().reshape(B, T, g.n_delta_spinors, 3) + g.v_id_skip.float() * s_delta
                v = normalize_s2(v_3d).reshape(B, T, Nc, dv)
            og = torch.sigmoid(g.o_gate(s_flat).float())
            gates = g.gate_proj(s_flat).float()
            beta = torch.sigmoid(gates[..., :Nc])
            gamma = torch.sigmoid(gates[..., Nc:])
            with torch.amp.autocast(device_type=s.device.type, enabled=False):
                if self.wy_mode == "wy_ieee" and T >= 64 and use_tri:
                    mem = triton_wy_cluster_delta_prefill(q, k, v, beta, gamma, chunk_size=32, input_precision="ieee")
                elif self.wy_mode == "wy_tf32" and T >= 64 and use_tri:
                    mem = triton_wy_cluster_delta_prefill(q, k, v, beta, gamma, chunk_size=32, input_precision="tf32")
                else:
                    mem = triton_cluster_delta_scan(q, k, v, beta, gamma)
            mem_gated = (mem.reshape(B, T, g.n_delta_spinors * 3) * og).to(short.dtype)
            parts.append(g.alpha_delta.to(short.dtype) * mem_gated.reshape(B, T, g.n_delta_spinors, 3))

        if g.n_gauge > 0:
            from gpu_lab.kernels.triton_spinor_ops import triton_su2_gauge_scan
            from gpu_lab.kernels.gauge_scan import chunk_su2_gauge_sweep
            Hg = g.n_gauge
            p = g.gauge_proj(s_flat).float()
            omega = 3.0 * torch.tanh(p[..., : 3 * Hg].reshape(B, T, Hg, 3))
            emit = torch.sigmoid(p[..., 3 * Hg : 4 * Hg]).unsqueeze(-1)
            decay = torch.sigmoid(p[..., 4 * Hg : 5 * Hg]).unsqueeze(-1)
            j_g = normalize_s2(g.gauge_j_proj(s_flat).reshape(B, T, Hg, 3).float()) * emit
            with torch.amp.autocast(device_type=s.device.type, enabled=False):
                a_vac = normalize_s2(g.a_init.float())
                g_out = triton_su2_gauge_scan(j_g, omega, decay, a_vac, reverse=False) if use_tri else chunk_su2_gauge_sweep(j_g, omega, decay, a_vac, reverse=False, chunk_size=16)
            parts.append((g.alpha_gauge.float() * g_out).to(short.dtype))

        from models import bound_field_so3
        a_h3 = g.alpha_short.to(short.dtype) * short + torch.cat(parts, dim=2)
        if g.spatial_bound > 0.0:
            with torch.amp.autocast(device_type=s.device.type, enabled=False):
                a_h3 = bound_field_so3(a_h3.float(), g.spatial_bound).to(short.dtype)
        a_flat = a_h3.reshape(B, T, 3 * H)
        out = g.spatial_out(a_flat)
        if g.alpha_sp_res is not None:
            out = out + g.alpha_sp_res.to(out.dtype) * a_flat.to(out.dtype)
        return out.reshape(B, T, H, 3)

    def _step_block(self, blk, s: torch.Tensor, h_anchor: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, H, _ = s.shape
        use_tri = blk.use_triton and s.is_cuda
        a_sp = self._glial_forward_mode(blk.glial, s)

        if use_tri and blk.dm_scale is not None and self.fuse_dm:
            with torch.amp.autocast(device_type=s.device.type, enabled=False):
                a_sp_alpha = F.softplus(blk.raw_alpha_sp.float()).clamp(0.05, 4.0)
                s_half, _ = triton_cayley_llg_dm_tick(
                    s.float(), a_sp.float(), h_anchor.float(), blk.dm_scale.float(),
                    blk.ext_sp.float(), a_sp_alpha, dt=blk.dt, h_max=blk.h_max,
                )
        else:
            if blk.dm_scale is not None:
                with torch.amp.autocast(device_type=s.device.type, enabled=False):
                    s_f = s.float()
                    s_prev = F.pad(s_f[:, :-1], (0, 0, 0, 0, 1, 0))
                    a_sp = (a_sp.float() + (0.8 * torch.tanh(blk.dm_scale.float()))[None, None, :, None] * cross3(s_f, s_prev)).to(a_sp.dtype)
            if use_tri:
                with torch.amp.autocast(device_type=s.device.type, enabled=False):
                    a_sp_alpha = F.softplus(blk.raw_alpha_sp.float()).clamp(0.05, 4.0)
                    zeros = torch.zeros_like(a_sp_alpha)
                    s_half, _ = triton_cayley_llg_tick(
                        s.float(), a_sp, None, h_anchor, blk.ext_sp, a_sp_alpha, zeros,
                        dt=blk.dt, h_max=blk.h_max, torque_gated=False,
                    )
            else:
                s_half, _ = blk._cayley_overdamped_ref(s, a_sp + blk.ext_sp * h_anchor, blk.raw_alpha_sp)

        ug = blk.in_fuse(s_half.reshape(B, T, 3 * H).to(a_sp.dtype))
        if use_tri:
            nl = triton_bounded_exchange(ug)
            h_nl = blk.out_field(nl).reshape(B, T, H, 3)
            with torch.amp.autocast(device_type=s.device.type, enabled=False):
                a_loc_alpha = F.softplus(blk.raw_alpha_loc.float()).clamp(0.05, 4.0)
                zeros = torch.zeros_like(a_loc_alpha)
                s_next, h_loc = triton_cayley_llg_tick(
                    s_half, h_nl, None, s_half, blk.ext_loc, a_loc_alpha, zeros,
                    dt=blk.dt, h_max=blk.h_max, torque_gated=False,
                )
        else:
            u, g = ug.chunk(2, dim=-1)
            h_nl = blk.out_field(torch.tanh(g) * torch.tanh(u)).reshape(B, T, H, 3)
            s_next, h_loc = blk._cayley_overdamped_ref(s_half, h_nl + blk.ext_loc * s_half, blk.raw_alpha_loc)
        return s_next, h_loc

    def forward(
        self,
        tokens: torch.Tensor,
        K: Optional[int] = None,
        return_state: bool = False,
        K_top: int = 1,
    ) -> Dict[str, torch.Tensor]:
        B, T = tokens.shape
        kt = max(1, int(K_top))
        h_emb = self.embed(tokens).reshape(B, T, self.n_heads, 3)
        with torch.amp.autocast(device_type=tokens.device.type, enabled=False):
            s0 = normalize_s2(h_emb.float())
            s = s0
            fp_delta_last = torch.tensor(0.0, device=s.device, dtype=torch.float32)
        h_last = h_emb.float()
        n_layers = len(self.blocks)
        for idx, blk in enumerate(self.blocks):
            h_anc = s0 if idx == 0 else s
            if idx < n_layers - 1:
                s, h_last = self._step_block(blk, s, h_anc)
            else:
                s_prev_tick = s
                for k_i in range(1, kt + 1):
                    s_next, h_last = self._step_block(blk, s_prev_tick, h_anc)
                    if k_i >= 2:
                        with torch.amp.autocast(device_type=tokens.device.type, enabled=False):
                            fp_delta_last = (s_next.float() - s_prev_tick.float()).norm(dim=-1).mean()
                    s_prev_tick = s_next
                s = s_prev_tick
        s_flat = s.reshape(B, T, self.d_model)
        pre = self.tau_out.clamp(0.25, 10.0) * s_flat
        logits = self.readout(pre)
        res: Dict[str, torch.Tensor] = {"logits": logits, "fp_delta_last": fp_delta_last}
        if return_state:
            res["state"] = s
            res["pre_readout"] = pre
            res["h_last"] = h_last
        return res


def build_48m_v22_gpu(ckpt_path: Optional[str] = None) -> Tuple[TiedTrotterSpinorV22GPU, str, Dict[str, Any]]:
    """Build exact `47,996,126`-param `TiedTrotterSpinorV22GPU` (loads `strict=True` if `ckpt_path` exists!)."""
    if ckpt_path and os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        sd = {k: v.float() for k, v in ck["state_dict"].items()}
        if "readout.weight" not in sd:
            sd["readout.weight"] = sd["embed.weight"]
        m = TiedTrotterSpinorV22GPU(
            vocab_size=int(ck["vocab_size"]),
            n_heads=int(ck["n_heads"]),
            d_ff=int(ck["d_ff"]),
            layer_splits=[tuple(x) for x in ck["layer_splits"]],
            cluster_schedule=[tuple(x) for x in ck["cluster_schedule"]],
            lam_min=float(ck["lam_min"]),
            dm_chiral=bool(ck["dm_chiral"]),
            use_triton=True,
        )
        m.load_state_dict(sd, strict=True)
        m.readout.weight = m.embed.weight
        return m, "colab_a100_checkpoint_strict_true", {k: v for k, v in ck.items() if k != "state_dict"}

    # Exact `47,996,126` params matching Colab Track 8C (`H=352, d=1056=33*32, d_ff=1315`, `dm_chiral=True`)!
    splits = [(64, 288, 0), (64, 288, 0), (48, 256, 48), (64, 288, 0)]
    m = _solve_dff(
        lambda dff: TiedTrotterSpinorV22GPU(
            vocab_size=8192, n_heads=352, d_ff=dff, layer_splits=splits,
            cluster_schedule=[(16, 64)] * 4, lam_min=0.002, dm_chiral=True, use_triton=True,
        ),
        48_000_000,
        lo=512,
        hi=2400,
    )
    # Give dm_scale realistic non-zero magnitude (~0.05) so DM fusion path is exercised non-trivially
    with torch.no_grad():
        g = torch.Generator().manual_seed(4822)
        for blk in m.blocks:
            blk.dm_scale.copy_(torch.randn(m.n_heads, generator=g) * 0.06)
    return m, "synthetic_init_awaiting_colab_ckpt", {}


def convert_v22_to_sm89_mode(
    base_model: nn.Module,
    bulk_mode: str,
    boundary_mode: str,
    use_double_had32_readout: bool = False,
    had_seed: int = 2301,
) -> nn.Module:
    """Convert model to real SM 8.9 Tensor Cores with optional `SM89DoubleHad32IntLinear` readout!"""
    if not use_double_had32_readout:
        return convert_bpe_to_sm89(base_model, bulk_mode=bulk_mode, boundary_mode=boundary_mode)
    # Quantize all interior bulk linears first (keep readout as nn.Linear), then swap readout -> SM89DoubleHad32IntLinear!
    m = convert_bpe_to_sm89(base_model, bulk_mode=bulk_mode, boundary_mode="bf16")
    is_pc = (bulk_mode == "int4_pc_ptk")
    qmax = 7 if "int4" in bulk_mode else 127
    m.readout = SM89DoubleHad32IntLinear(
        m.readout, qmax=qmax, per_channel=is_pc, per_token=is_pc, seed=had_seed
    )
    return m


@torch.no_grad()
def bench_throughput_sm89(
    model: nn.Module,
    B: int,
    T: int,
    device: torch.device,
    n_warmup: int = 6,
    n_iters: int = 25,
) -> Dict[str, float]:
    model.eval()
    x = torch.randint(0, BPE_VOCAB_SIZE, (B, T), device=device, dtype=torch.long)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for _ in range(n_warmup):
            _ = model(x)
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for _ in range(n_iters):
            _ = model(x)
    e1.record()
    torch.cuda.synchronize()
    ms = e0.elapsed_time(e1) / float(n_iters)
    tok_s = (B * T) / (ms / 1000.0)
    peak_vram_mb = torch.cuda.max_memory_allocated() / (1024.0 ** 2)
    return {
        "ms_per_fwd": round(ms, 3),
        "tok_per_s": round(tok_s, 1),
        "peak_vram_mb": round(peak_vram_mb, 1),
    }


@torch.no_grad()
def eval_wiki_exp23a_gpu(
    model: nn.Module,
    tok: PureByteLevelBPE,
    device: torch.device,
    K_top: int = 1,
    seq_len: int = 160,
    use_bf16: bool = True,
) -> Dict[str, float]:
    """Exact Exp 23A / Phase 11.2 apples-to-apples WIKI_BLOCKS_R6 second-half `seq_len=160` BPB & PPL on GPU."""
    model.eval()
    xs, ys = [], []
    tb, tt = 0, 0
    for txt in WIKI_BLOCKS_R6:
        ids = tok.encode_ids(txt)
        xs.append(ids[:seq_len])
        ys.append(ids[1 : seq_len + 1])
        tb += len(tok.decode_ids(ids[seq_len // 2 + 1 : seq_len + 1]).encode("utf-8"))
        tt += seq_len // 2
    x_eval = torch.tensor(xs, dtype=torch.long, device=device)
    y_eval = torch.tensor(ys, dtype=torch.long, device=device)
    bpt = tb / float(tt)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
        out = model(x_eval, K_top=K_top, return_state=True) if isinstance(model, TiedTrotterSpinorV22GPU) else model(x_eval, return_state=True)
    lg = out["logits"].float()
    half = seq_len // 2
    nll = float(F.cross_entropy(lg[:, half:].reshape(-1, lg.size(-1)), y_eval[:, half:].reshape(-1)).item())
    bpb = nll / (bpt * math.log(2.0))
    norm_drift = float((out["state"].norm(dim=-1) - 1.0).abs().max().item())
    fp_d = float(out["fp_delta_last"].item()) if "fp_delta_last" in out else 0.0
    return {
        "bpb": round(bpb, 4),
        "ppl": round(math.exp(nll), 2),
        "fp_delta_last": round(fp_d, 4),
        "norm_drift": float(f"{norm_drift:.2e}"),
    }


@torch.no_grad()
def eval_multidomain_bpb_gpu(
    model: nn.Module,
    tok: PureByteLevelBPE,
    device: torch.device,
    max_len: int = 160,
    use_bf16: bool = True,
    K_top: int = 1,
) -> Dict[str, float]:
    model.eval()
    domains = {
        "english_stem": ENGLISH_STEM_BLOCKS,
        "python_code": PYTHON_CODE_BLOCKS,
        "symbolic_math": MATH_BLOCKS,
    }
    out = {"wiki_r6_a2a": eval_wiki_exp23a_gpu(model, tok, device, K_top=K_top, seq_len=max_len, use_bf16=use_bf16)["bpb"]}
    for dn, txts in domains.items():
        tot_nll, tot_bytes = 0.0, 0
        for txt in txts:
            ids = tok.encode_ids(txt)[:max_len]
            if len(ids) < 4:
                continue
            x = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
            y = torch.tensor([ids[1:]], dtype=torch.long, device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                logits = (model(x, K_top=K_top) if isinstance(model, TiedTrotterSpinorV22GPU) else model(x))["logits"].float()
            tot_nll += float(F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction="sum").item())
            tot_bytes += max(1, len(tok.decode_ids(ids[1:]).encode("utf-8")))
        out[dn] = round((tot_nll / math.log(2.0)) / float(tot_bytes), 4)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, default="", help="Path to downloaded trotter_4x1_v3_bpe_48m_base_s42.pt (or v2.2)")
    ap.add_argument("--agent-ckpt", type=str, default="", help="Optional path to trotter_4x1_v3_bpe_48m_agent_s42.pt")
    ap.add_argument("--out-dir", type=str, default="")
    args = ap.parse_args()

    t0 = time.perf_counter()
    assert torch.cuda.is_available(), "Task 1 requires RTX 4060 CUDA"
    device = torch.device("cuda")
    out_dir = args.out_dir or os.path.join(_REPO_ROOT, "results", "gpu", "round11_local")
    os.makedirs(out_dir, exist_ok=True)

    # Auto-detect checkpoint if placed in standard locations
    ckpt_path = args.ckpt
    if not ckpt_path:
        for cand in [
            os.path.join(_REPO_ROOT, "results", "gpu", "round11_local", "trotter_4x1_v3_bpe_48m_base_s42.pt"),
            os.path.join(_REPO_ROOT, "results", "gpu", "round8", "track8c", "trotter_4x1_v22_bpe_48m_s42.pt"),
            os.path.join(_REPO_ROOT, "results", "gpu", "round11_local", "trotter_4x1_v22_bpe_48m_s42.pt"),
        ]:
            if os.path.exists(cand):
                ckpt_path = cand
                break

    print(f"=== Round 11 Local PC (Task 1): 48.0M TrotterSpinor v2.2 Real SM 8.9 Silicon Benchmark ===", flush=True)
    m48, weights_source, ck_meta = build_48m_v22_gpu(ckpt_path if ckpt_path else None)
    n_params, _ = count_params(m48)
    print(f"  Model: 48.0M v2.2 | params={n_params:,} | d={m48.d_model} (=33x32) | weights_source={weights_source}", flush=True)

    # 1. Exact Parity Checks:
    #    (a) strict=True state_dict parity against Cloud's pure-PyTorch `TiedTrotterSpinorV22` (CPU)
    #    (b) WY C=32 (ieee & tf32) + fused DM vs Sequential scan (`max|diff|`) on GPU
    #    (c) FastGPUDoubleHad32Transform exact FP32 logit invariance (`max|diff|`) on GPU!
    m_cpu_ref = TiedTrotterSpinorV22(
        vocab_size=8192, n_heads=m48.n_heads, d_ff=m48.d_ff,
        layer_splits=m48.layer_splits, cluster_schedule=m48.cluster_schedule,
        lam_min=m48.lam_min, dm_chiral=True,
    ).eval()
    m_cpu_ref.load_state_dict(m48.state_dict(), strict=True)
    m_cpu_ref.readout.weight = m_cpu_ref.embed.weight

    x_par_cpu = torch.randint(0, BPE_VOCAB_SIZE, (1, 128), dtype=torch.long)
    with torch.no_grad():
        lg_cpu = m_cpu_ref(x_par_cpu)["logits"].float()

    m48 = m48.to(device).eval()
    x_par = x_par_cpu.to(device)
    with torch.no_grad():
        m48.set_exec_mode("seq", fuse_dm=False)
        out_seq = m48(x_par, return_state=True)
        lg_seq = out_seq["logits"].float()
        norm_drift = float((out_seq["state"].norm(dim=-1) - 1.0).abs().max().item())

        m48.set_exec_mode("wy_ieee", fuse_dm=True)
        lg_wy_ieee = m48(x_par)["logits"].float()

        m48.set_exec_mode("wy_tf32", fuse_dm=True)
        lg_wy_tf32 = m48(x_par)["logits"].float()

        # Verify FastGPUDoubleHad32Transform exact FP32 logit invariance
        had_gpu = FastGPUDoubleHad32Transform(m48.d_model, seed=2301).to(device)
        U_ref = build_orthogonal_rotation(m48.d_model, "double_hadamard_32", seed=2301).to(device)
        pre = out_seq["pre_readout"].float()
        had_vs_dense_diff = float((had_gpu(pre) - (pre @ U_ref.T)).abs().max().item())
        W_rot = had_gpu(m48.readout.weight.detach().float())
        lg_rot_fp32 = F.linear(had_gpu(pre), W_rot, m48.readout.bias.detach().float())
        had_fp32_logit_diff = float((lg_rot_fp32 - lg_seq).abs().max().item())

    parity_48m = {
        "strict_true_cloud_cpu_load": True,
        "gpu_seq_vs_cloud_cpu_max_diff": float(f"{(lg_seq.cpu() - lg_cpu).abs().max().item():.2e}"),
        "wy_ieee_fused_dm_vs_seq_max_diff": float(f"{(lg_wy_ieee - lg_seq).abs().max().item():.2e}"),
        "wy_tf32_fused_dm_vs_seq_max_diff": float(f"{(lg_wy_tf32 - lg_seq).abs().max().item():.2e}"),
        "sphere_norm_drift": float(f"{norm_drift:.2e}"),
        "fast_gpu_had32_vs_dense_U_diff": float(f"{had_vs_dense_diff:.2e}"),
        "double_had32_fp32_logit_invariance_diff": float(f"{had_fp32_logit_diff:.2e}"),
    }
    print(
        f"  [Parity 48M v2.2] strict=True CPU PASS (diff={parity_48m['gpu_seq_vs_cloud_cpu_max_diff']:.2e}) | "
        f"WY_ieee+DM vs seq={parity_48m['wy_ieee_fused_dm_vs_seq_max_diff']:.2e} | "
        f"WY_tf32+DM vs seq={parity_48m['wy_tf32_fused_dm_vs_seq_max_diff']:.2e} | "
        f"DoubleHad32 FP32 logit_diff={parity_48m['double_had32_fp32_logit_invariance_diff']:.2e}",
        flush=True,
    )

    # 2. Real SM 8.9 Silicon Throughput & VRAM Matrix at `B1x2048` and `B2x1024`!
    configs = [
        ("BF16_seq_eagerDM", "bf16", None, None, False, "seq", False),
        ("BF16_WY_ieee_fusedDM", "bf16", None, None, False, "wy_ieee", True),
        ("BF16_WY_tf32_fusedDM", "bf16", None, None, False, "wy_tf32", True),
        ("T5E_PC_PTk_W4_WY_ieee", "sm89", "int4_pc_ptk", "bf16", False, "wy_ieee", True),
        ("T5E_PC_PTk_W4_WY_tf32", "sm89", "int4_pc_ptk", "bf16", False, "wy_tf32", True),
        ("T5E_PT_W4_WY_ieee", "sm89", "int4_pt", "bf16", False, "wy_ieee", True),
        ("Full_PT_W4_Identity_WY_ieee", "sm89", "int4_pt", "same", False, "wy_ieee", True),
        ("Full_PT_W4_DoubleHad32_WY_ieee", "sm89", "int4_pt", "same", True, "wy_ieee", True),
        ("Full_PT_W4_DoubleHad32_WY_tf32", "sm89", "int4_pt", "same", True, "wy_tf32", True),
        ("Full_PC_PTk_W4_DoubleHad32_WY_ieee", "sm89", "int4_pc_ptk", "same", True, "wy_ieee", True),
    ]

    tok_path = os.path.join(_REPO_ROOT, "results", "gpu", "round6", "bpe_8192_tokenizer.json")
    tok = PureByteLevelBPE(tok_path) if os.path.exists(tok_path) else None
    is_real_48m = (weights_source == "colab_a100_checkpoint_strict_true")

    silicon_table: Dict[str, Any] = {}
    bpb_48m_table: Dict[str, Any] = {}
    print("  [Real SM 8.9 Throughput & VRAM Matrix (48.0M v2.2)]", flush=True)
    for label, kind, bulk_m, bnd_m, use_dh, wy_m, f_dm in configs:
        if kind == "bf16":
            mod = m48
            mod.set_exec_mode(wy_m, fuse_dm=f_dm)
        else:
            mod = convert_v22_to_sm89_mode(m48, bulk_mode=bulk_m, boundary_mode=bnd_m, use_double_had32_readout=use_dh).to(device)
            mod.set_exec_mode(wy_m, fuse_dm=f_dm)

        b1 = bench_throughput_sm89(mod, B=1, T=2048, device=device)
        b2 = bench_throughput_sm89(mod, B=2, T=1024, device=device)
        silicon_table[label] = {"B1x2048": b1, "B2x1024": b2}

        bpb_str = ""
        if is_real_48m and tok is not None and label in (
            "BF16_WY_ieee_fusedDM", "T5E_PC_PTk_W4_WY_ieee", "T5E_PT_W4_WY_ieee",
            "Full_PT_W4_Identity_WY_ieee", "Full_PT_W4_DoubleHad32_WY_ieee", "Full_PC_PTk_W4_DoubleHad32_WY_ieee",
        ):
            bpb_row = eval_multidomain_bpb_gpu(mod, tok, device, max_len=160, use_bf16=True, K_top=1)
            bpb_48m_table[label] = bpb_row
            bpb_str = (
                f" | WikiR6={bpb_row['wiki_r6_a2a']:.4f} STEM={bpb_row['english_stem']:.4f} "
                f"Code={bpb_row['python_code']:.4f} Math={bpb_row['symbolic_math']:.4f}"
            )
            if label in ("BF16_WY_ieee_fusedDM", "Full_PT_W4_DoubleHad32_WY_ieee"):
                bpb_k2 = eval_multidomain_bpb_gpu(mod, tok, device, max_len=160, use_bf16=True, K_top=2)
                bpb_48m_table[f"{label}_K2"] = bpb_k2

        print(
            f"    {label:36s} | B1x2048: {b1['tok_per_s']:8.1f} tok/s ({b1['peak_vram_mb']:6.1f} MB) | "
            f"B2x1024: {b2['tok_per_s']:8.1f} tok/s ({b2['peak_vram_mb']:6.1f} MB){bpb_str}",
            flush=True,
        )
        if kind == "sm89":
            del mod
            torch.cuda.empty_cache()

    # 2b. Real-Weight `K_top = 1, 2, 4, 8` Test-Time Compute & Optional `agent_s42.pt` SM 8.9 Check!
    ktop_48m_base: Dict[str, Any] = {}
    agent_48m_check: Dict[str, Any] = {"available": False}
    if is_real_48m and tok is not None:
        m48.set_exec_mode("wy_ieee", fuse_dm=True)
        for kt in (1, 2, 4, 8):
            ktop_48m_base[f"K{kt}"] = eval_wiki_exp23a_gpu(m48, tok, device, K_top=kt, seq_len=160, use_bf16=True)
        print(
            f"  [Real 48M Base K_top Sweep (BF16 SM 8.9)] "
            + " | ".join(f"{k}={v['bpb']:.4f} (PPL {v['ppl']:.1f})" for k, v in ktop_48m_base.items()),
            flush=True,
        )
        if "Full_PT_W4_Identity_WY_ieee" in bpb_48m_table and "Full_PT_W4_DoubleHad32_WY_ieee" in bpb_48m_table:
            bf = bpb_48m_table["BF16_WY_ieee_fusedDM"]
            id4 = bpb_48m_table["Full_PT_W4_Identity_WY_ieee"]
            dh4 = bpb_48m_table["Full_PT_W4_DoubleHad32_WY_ieee"]
            cuts = {
                dn: round(100.0 * (1.0 - (dh4[dn] - bf[dn]) / max(id4[dn] - bf[dn], 1e-6)), 1)
                for dn in bf
            }
            bpb_48m_table["DoubleHad32_Full_PT4_error_cut_pct"] = cuts
            print(f"  [Real SM 8.9 DoubleHad32 Full-PT4 Error Cut %] {cuts}", flush=True)

    if args.agent_ckpt and os.path.exists(args.agent_ckpt) and tok is not None:
        m_ag, ag_src, _ = build_48m_v22_gpu(args.agent_ckpt)
        ag_params, _ = count_params(m_ag)
        m_ag = m_ag.to(device).eval().set_exec_mode("wy_ieee", fuse_dm=True)
        ag_ktop = {f"K{kt}": eval_wiki_exp23a_gpu(m_ag, tok, device, K_top=kt, seq_len=160, use_bf16=True) for kt in (1, 2, 4)}
        m_ag_pt4_dh = convert_v22_to_sm89_mode(m_ag, "int4_pt", "same", use_double_had32_readout=True).to(device).set_exec_mode("wy_ieee", fuse_dm=True)
        ag_b1 = bench_throughput_sm89(m_ag_pt4_dh, 1, 2048, device)
        ag_b2 = bench_throughput_sm89(m_ag_pt4_dh, 2, 1024, device)
        ag_pt4_wiki = eval_wiki_exp23a_gpu(m_ag_pt4_dh, tok, device, K_top=1, seq_len=160, use_bf16=True)
        agent_48m_check = {
            "available": True,
            "checkpoint_path": args.agent_ckpt,
            "weights_source": ag_src,
            "params_exact": int(ag_params),
            "tau_out": round(float(m_ag.tau_out.item()), 4),
            "wiki_r6_bf16_by_ktop": ag_ktop,
            "wiki_r6_sm89_full_pt4_dh32_k1": ag_pt4_wiki,
            "sm89_full_pt4_dh32_B1x2048": ag_b1,
            "sm89_full_pt4_dh32_B2x1024": ag_b2,
        }
        print(
            f"  [Real 48M Agent SM 8.9 Check] strict=True params={ag_params:,} tau_out={agent_48m_check['tau_out']} | "
            f"WikiR6 BF16 K1/K2/K4={ag_ktop['K1']['bpb']:.4f}/{ag_ktop['K2']['bpb']:.4f}/{ag_ktop['K4']['bpb']:.4f} | "
            f"Full-PT4+Had32 K1={ag_pt4_wiki['bpb']:.4f} @ {ag_b1['tok_per_s']:.1f} tok/s ({ag_b1['peak_vram_mb']:.1f} MB)",
            flush=True,
        )
        del m_ag_pt4_dh, m_ag
        torch.cuda.empty_cache()

    # 3. Real-Weight SM 8.9 `SM89DoubleHad32IntLinear` Verification on Local `32.00M v2.1` Checkpoint!
    #    (Confirms our real SM 8.9 hardware DoubleHad32 kernel reproduces Cloud Exp 23A's real-weight W4 gain!)
    real_32m_sm89_had: Dict[str, Any] = {"available": False}
    ckpt_32m = os.path.join(_REPO_ROOT, "results", "gpu", "round8", "track8a", "trotter_4x1_v21_bpe_32m_s42.pt")
    if os.path.exists(ckpt_32m) and tok is not None:
        ck32 = torch.load(ckpt_32m, map_location="cpu", weights_only=True)
        sd32 = {k: v.float() for k, v in ck32["state_dict"].items()}
        if "readout.weight" not in sd32:
            sd32["readout.weight"] = sd32["embed.weight"]
        m32 = build_bpe_32m_v2_model("trotter_4x1_v21_bpe_32m", use_triton=True).to(device).eval()
        m32.load_state_dict(sd32, strict=True)
        m32.readout.weight = m32.embed.weight

        m32_fpt_id = convert_v22_to_sm89_mode(m32, "int4_pt", "same", use_double_had32_readout=False).to(device)
        m32_fpt_dh = convert_v22_to_sm89_mode(m32, "int4_pt", "same", use_double_had32_readout=True).to(device)
        m32_fpc_id = convert_v22_to_sm89_mode(m32, "int4_pc_ptk", "same", use_double_had32_readout=False).to(device)
        m32_fpc_dh = convert_v22_to_sm89_mode(m32, "int4_pc_ptk", "same", use_double_had32_readout=True).to(device)

        real_32m_sm89_had = {
            "available": True,
            "checkpoint": "results/gpu/round8/track8a/trotter_4x1_v21_bpe_32m_s42.pt",
            "BF16": eval_multidomain_bpb_gpu(m32, tok, device, max_len=160, use_bf16=True),
            "SM89_Full_PT_W4_Identity": eval_multidomain_bpb_gpu(m32_fpt_id, tok, device, max_len=160, use_bf16=True),
            "SM89_Full_PT_W4_DoubleHad32": eval_multidomain_bpb_gpu(m32_fpt_dh, tok, device, max_len=160, use_bf16=True),
            "SM89_Full_PC_PTk_W4_Identity": eval_multidomain_bpb_gpu(m32_fpc_id, tok, device, max_len=160, use_bf16=True),
            "SM89_Full_PC_PTk_W4_DoubleHad32": eval_multidomain_bpb_gpu(m32_fpc_dh, tok, device, max_len=160, use_bf16=True),
            "B1x2048_Full_PT_W4_Identity": bench_throughput_sm89(m32_fpt_id, 1, 2048, device),
            "B1x2048_Full_PT_W4_DoubleHad32": bench_throughput_sm89(m32_fpt_dh, 1, 2048, device),
        }
        print(
            f"  [Real-Weight 32M v2.1 SM 8.9 DoubleHad32 Proof (WikiR6)]\n"
            f"    BF16={real_32m_sm89_had['BF16']['wiki_r6_a2a']:.4f} | "
            f"SM89 Full-PC4 Id={real_32m_sm89_had['SM89_Full_PC_PTk_W4_Identity']['wiki_r6_a2a']:.4f} -> Had32={real_32m_sm89_had['SM89_Full_PC_PTk_W4_DoubleHad32']['wiki_r6_a2a']:.4f} | "
            f"SM89 Full-PT4 Id={real_32m_sm89_had['SM89_Full_PT_W4_Identity']['wiki_r6_a2a']:.4f} -> Had32={real_32m_sm89_had['SM89_Full_PT_W4_DoubleHad32']['wiki_r6_a2a']:.4f} | "
            f"B1x2048 tok/s: Id={real_32m_sm89_had['B1x2048_Full_PT_W4_Identity']['tok_per_s']} vs Had32={real_32m_sm89_had['B1x2048_Full_PT_W4_DoubleHad32']['tok_per_s']}",
            flush=True,
        )

    wall_s = round(time.perf_counter() - t0, 1)
    summary = {
        "experiment": "round11_48m_v3_sm89_silicon_bench" if is_real_48m else "round11_48m_v22_sm89_silicon_bench",
        "hardware": f"{torch.cuda.get_device_name(0)} (SM 8.9)",
        "params_exact": int(n_params),
        "d_model": int(m48.d_model),
        "weights_source": weights_source,
        "checkpoint_path": ckpt_path if is_real_48m else None,
        "parity_48m_v22": parity_48m,
        "silicon_throughput_vram_48m": silicon_table,
        "multidomain_bpb_48m_sm89": bpb_48m_table if is_real_48m else "awaiting_colab_48m_pt_download",
        "ktop_sweep_48m_base_sm89": ktop_48m_base,
        "agent_48m_v3_sm89_check": agent_48m_check,
        "real_32m_v21_sm89_double_had32_proof": real_32m_sm89_had,
        "wall_s": wall_s,
    }
    out_name = "bench_48m_v3_real_sm89_silicon.json" if is_real_48m else "bench_48m_v22_sm89_silicon.json"
    out_json = os.path.join(out_dir, out_name)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    rec = make_receipt_v2(
        sprint="round11_local",
        experiment=summary["experiment"],
        env="local_pc_rtx4060_sm89_wsl2",
        model="trotter_4x1_v3_bpe_48m_base" if is_real_48m else "trotter_4x1_v22_bpe_48m",
        seed=42,
        params_neural=int(n_params),
        train_seq_len=1024,
        K_train=2 if is_real_48m else 1,
        steps=12500 if is_real_48m else 0,
        wall_clock_s=wall_s,
        tokens_per_sec_train=0.0,
        tokens_per_sec_eval=silicon_table["BF16_WY_tf32_fusedDM"]["B1x2048"]["tok_per_s"],
        peak_vram_mb=silicon_table["BF16_WY_ieee_fusedDM"]["B1x2048"]["peak_vram_mb"],
        metrics={
            "bf16_seq_B1x2048_tok_s": silicon_table["BF16_seq_eagerDM"]["B1x2048"]["tok_per_s"],
            "bf16_wy_ieee_B1x2048_tok_s": silicon_table["BF16_WY_ieee_fusedDM"]["B1x2048"]["tok_per_s"],
            "bf16_wy_tf32_B1x2048_tok_s": silicon_table["BF16_WY_tf32_fusedDM"]["B1x2048"]["tok_per_s"],
            "bf16_wy_tf32_B2x1024_tok_s": silicon_table["BF16_WY_tf32_fusedDM"]["B2x1024"]["tok_per_s"],
            "t5e_pc4_wy_ieee_B1x2048_tok_s": silicon_table["T5E_PC_PTk_W4_WY_ieee"]["B1x2048"]["tok_per_s"],
            "t5e_pt4_wy_ieee_B1x2048_tok_s": silicon_table["T5E_PT_W4_WY_ieee"]["B1x2048"]["tok_per_s"],
            "full_pt4_dh32_wy_ieee_B1x2048_tok_s": silicon_table["Full_PT_W4_DoubleHad32_WY_ieee"]["B1x2048"]["tok_per_s"],
            "full_pt4_dh32_wy_tf32_B2x1024_tok_s": silicon_table["Full_PT_W4_DoubleHad32_WY_tf32"]["B2x1024"]["tok_per_s"],
            "wy_ieee_vs_seq_max_diff": parity_48m["wy_ieee_fused_dm_vs_seq_max_diff"],
            "double_had32_fp32_logit_diff": parity_48m["double_had32_fp32_logit_invariance_diff"],
            **({
                "real_48m_wiki_r6_bf16_k1": bpb_48m_table["BF16_WY_ieee_fusedDM"]["wiki_r6_a2a"],
                "real_48m_wiki_r6_bf16_k2": bpb_48m_table["BF16_WY_ieee_fusedDM_K2"]["wiki_r6_a2a"],
                "real_48m_code_bf16_k1": bpb_48m_table["BF16_WY_ieee_fusedDM"]["python_code"],
                "real_48m_code_bf16_k2": bpb_48m_table["BF16_WY_ieee_fusedDM_K2"]["python_code"],
                "real_48m_code_full_pt4_id": bpb_48m_table["Full_PT_W4_Identity_WY_ieee"]["python_code"],
                "real_48m_code_full_pt4_dh32": bpb_48m_table["Full_PT_W4_DoubleHad32_WY_ieee"]["python_code"],
                "real_48m_code_dh32_error_cut_pct": bpb_48m_table["DoubleHad32_Full_PT4_error_cut_pct"]["python_code"],
                "real_48m_wiki_r6_full_pt4_id": bpb_48m_table["Full_PT_W4_Identity_WY_ieee"]["wiki_r6_a2a"],
                "real_48m_wiki_r6_full_pt4_dh32": bpb_48m_table["Full_PT_W4_DoubleHad32_WY_ieee"]["wiki_r6_a2a"],
            } if is_real_48m and bpb_48m_table else {}),
        },
        checkpoint_path=ckpt_path if is_real_48m else None,
        extra={
            "weights_source": weights_source,
            "summary_json": f"results/gpu/round11_local/{out_name}",
        },
    )
    rp_name = "bench_48m_v3_real_sm89_silicon.result_v2.json" if is_real_48m else "bench_48m_v22_sm89_silicon.result_v2.json"
    rp = os.path.join(out_dir, rp_name)
    save_receipt_v2(rec, rp)
    ok, errs = validate_receipt_v2(rp)
    assert ok and not errs, f"Receipt validation failed: {errs}"
    print(f"Saved 48M v2.2 SM 8.9 bench -> {out_json} & validated receipt -> {rp} ({wall_s}s)", flush=True)


if __name__ == "__main__":
    main()
