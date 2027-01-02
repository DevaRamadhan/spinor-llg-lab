"""
Hardened C + C-Loop Unified Architecture, Iso-Param Shapes & Optimizer Router
=============================================================================

Wires C's real `FlatGDN-DP2` and `BandedSinkSharedKVWindow` blocks into `cloud_lab/cloop_kit`
(v1.2.1) with ALL Round-24 & Round-25 Stage 0 / 0b locked decisions applied:

  1. Decay-first `gated_deltanet` DP2 kernels (`triton_wy_gated_deltanet.py`):
     - Strict non-expansive check `gamma * (1 - beta) < C.EXPANSIVE_EIG` (`< -1.0` in fp32),
     - Automatic forward-only Triton prefill dispatch under `torch.no_grad()` (`r_pre` passes),
     - Keeps C's exact `o_proj(mem * sigmoid(o_gate))` output path (Round 24 Decision 3).
  2. Elementwise `2 * tanh(x / 2)` window output cap (`C.WINDOW_CAP = 2.0`, Round 25 Decision 1):
     - Matches legacy C's `spatial_bound = 2.0` applied on `alpha_short * short + alpha_win * spatial_out(ctx)`,
       while removing the legacy `d % 3 == 0` Spinor reshape so `L12 (480)`, `L16 (416)`, and `L24 (352)`
       all build cleanly and match `23.81M` non-embedding parameters within `< 0.4%`.
  3. v1.2 `BRANCH_NORM` + step-0 `choose_gamma` + learnable `exit_log_scale` (Round 25 Decision 3):
     - Every block keeps C24's exact initialization (no core redraw by default; tiny twins share every weight),
     - Arms with a coda calibrate `exit_log_scale` at `log(rho)` from real calibration tokens (`calib_idx` or `rho`).
  4. Exact `FRESH` vs `None` state protocol (Audit Finding 3B):
     - `state is None`: stateless parallel forward (fast WY / banded attention; returns `None`),
     - `state is FRESH` or state dict: stateful chunked/token decode (always returns updated dict).
  5. Exact `NameRoutedMuPHybridMuonAdamW` routing for C-Loop (Audit Findings 5A, 5B & Opus Catch #1):
     - Uses `L_C24` (`ds = sqrt(4 / L_C24)`) for EVERY arm at a shape (`L-compute` included),
     - Routes `loop_param_names(model)` (`core.g_a_raw`, `core.g_m_raw`, `core.lam_raw`, `core.bridge.A`,
       and `exit_log_scale`) to zero-WD Adam at `loop_param_lr(base_lr, L_C24)`,
     - Keeps `gate_proj.weight` strictly in `adam_gate2d` (NEVER Muon) and `prelude.`/`coda.`/`core.blocks.`
       1-D parameters in `adam_block1d`.

Strictly inside `cloud_lab/colab/`.
"""
from __future__ import annotations

import math
import os
import sys
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_CLOUD_DIR = os.path.abspath(os.path.join(_THIS_DIR, ".."))
_REPO_ROOT = os.path.abspath(os.path.join(_CLOUD_DIR, ".."))
_CLOOP_KIT_DIR = os.path.join(_CLOUD_DIR, "cloop_kit")
for _p in (_REPO_ROOT, _CLOOP_KIT_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from cloop import config as C  # noqa: E402
from cloop.loop import (  # noqa: E402
    FRESH,
    LoopedLM,
    PlainLM,
    loop_param_lr,
    loop_param_names,
)
from cloop.models import (  # noqa: E402
    RefSpec,
    build_l_compute,
    build_l_param,
    build_plain,
    build_tiny_twins,
    check_param_budget,
    non_embedding_params,
)
from cloud_lab.colab.triton_wy_gated_deltanet import (  # noqa: E402
    compute_gdn_dp2,
    stream_gdn_dp2_with_state,
)


# =============================================================================
# 1. Iso-Param 24M Candidate Shapes (All within < 0.4% of 23.81M non-embed!)
# =============================================================================

HARDENED_C24_SHAPES: Dict[str, Dict[str, Any]] = {
    "L12": dict(
        n_layers=12, d_model=480, n_heads=7, d_k=48, d_v=48,
        d_ff_d=624, d_ff_w=904, window_size=512, win_qh=8, win_kvh=4, win_d_hd=32,
        dp_steps=2, base_d_model=384,
    ),
    "L16": dict(
        n_layers=16, d_model=416, n_heads=6, d_k=48, d_v=48,
        d_ff_d=536, d_ff_w=784, window_size=512, win_qh=8, win_kvh=4, win_d_hd=32,
        dp_steps=2, base_d_model=384,
    ),
    "L24": dict(
        n_layers=24, d_model=352, n_heads=4, d_k=48, d_v=48,
        d_ff_d=480, d_ff_w=600, window_size=512, win_qh=8, win_kvh=4, win_d_hd=32,
        dp_steps=2, base_d_model=384,
    ),
}

# Exact Suite 4B S_3 353K non-embed FlatGDN-DP2 spec (from run_step1_5c_crucible.py:2847)
HARDENED_C_S3_SPEC: Dict[str, Any] = dict(
    n_layers=4, d_model=96, n_heads=4, d_k=16, d_v=24,
    d_ff_d=104, d_ff_w=104, window_size=512, win_qh=4, win_kvh=2, win_d_hd=16,
    dp_steps=2, base_d_model=96, pattern="DDDD",
)


# =============================================================================
# 2. Core Modules: RMSNorm, HardenedFlatGDNDP2Mixer, HardenedFlatWindow, Block
# =============================================================================

class HardenedRMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        wd = torch.promote_types(x.dtype, torch.float32)
        xf = x.to(wd)
        y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return y.to(x.dtype) * self.weight.to(x.dtype)


class HardenedSwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int, n_layers: int):
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)
        with torch.no_grad():
            nn.init.normal_(self.w_down.weight, std=0.02 / math.sqrt(2.0 * n_layers))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class HardenedFlatGDNDP2Mixer(nn.Module):
    """Hardened Flat Gated DeltaNet DP2 mixer with decay-first GDN kernels & FRESH state protocol."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_k: int = 48,
        d_v: int = 48,
        dp_steps: int = 2,
        n_layers: int = 12,
        chunk_size: int = 32,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.d_k = int(d_k)
        self.d_v = int(d_v)
        self.dm_v = self.n_heads * self.d_v
        self.dp_steps = int(dp_steps)
        self.chunk_size = int(chunk_size)
        self.wy_mode: str = "wy_train"
        self.track_stats: bool = False
        self.last_stats: Optional[Dict[str, float]] = None

        qkv_dim = self.n_heads * ((3 * self.d_k + 2 * self.d_v) if self.dp_steps == 2 else (2 * self.d_k + self.d_v))
        n_g = (3 * self.n_heads) if self.dp_steps == 2 else (2 * self.n_heads)
        self.qkv_dim = qkv_dim
        self.qkv_proj = nn.Linear(d_model, qkv_dim, bias=False)
        self.qkv_conv = nn.Conv1d(qkv_dim, qkv_dim, kernel_size=4, groups=qkv_dim, bias=False)
        self.gate_proj = nn.Linear(d_model, n_g, bias=True)
        self.o_gate = nn.Linear(d_model, self.dm_v, bias=True)
        self.o_proj = nn.Linear(self.dm_v, d_model, bias=False)

        with torch.no_grad():
            hls = torch.logspace(math.log10(16.0), math.log10(4096.0), self.n_heads)
            gam_t = torch.exp(-math.log(2.0) / hls).clamp(0.05, 0.9995)
            gam_b = torch.log(gam_t / (1.0 - gam_t))
            bet_b = torch.linspace(-0.7, -2.0, self.n_heads)
            if self.dp_steps == 2:
                self.gate_proj.bias[: self.n_heads].copy_(bet_b)
                self.gate_proj.bias[self.n_heads : 2 * self.n_heads].copy_(bet_b - 0.3)
                self.gate_proj.bias[2 * self.n_heads :].copy_(gam_b)
            else:
                self.gate_proj.bias[: self.n_heads].copy_(bet_b)
                self.gate_proj.bias[self.n_heads :].copy_(gam_b)
            nn.init.zeros_(self.o_gate.weight)
            nn.init.constant_(self.o_gate.bias, 1.0)
            nn.init.normal_(self.o_proj.weight, std=0.02 / math.sqrt(2.0 * n_layers))

    def _init_state(self, B: int, device: torch.device, dtype: torch.dtype) -> Dict[str, torch.Tensor]:
        wd = torch.promote_types(dtype, torch.float32)
        return {
            "qkv_tail": torch.zeros((B, self.qkv_dim, 3), device=device, dtype=wd),
            "dp2_M": torch.zeros((B, self.n_heads, self.d_k, self.d_v), device=device, dtype=wd),
        }

    def forward(self, h: torch.Tensor, state: Any = None) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        B, T, _ = h.shape
        Nc, dk, dv = self.n_heads, self.d_k, self.d_v
        wd = torch.promote_types(h.dtype, torch.float32)

        if state is None:
            # Stateless whole-sequence forward (training & parallel eval)
            qkv_c = self.qkv_conv(F.pad(self.qkv_proj(h).transpose(1, 2), (3, 0))).transpose(1, 2)
            gates = self.gate_proj(h).to(wd)
            og = torch.sigmoid(self.o_gate(h).to(wd))
            with torch.amp.autocast(device_type=h.device.type, enabled=False):
                if self.dp_steps == 2:
                    q_r, k1_r, k2_r, v1_r, v2_r = torch.split(qkv_c, [Nc * dk, Nc * dk, Nc * dk, Nc * dv, Nc * dv], dim=-1)
                    q = F.normalize(F.silu(q_r.to(wd)).reshape(B, T, Nc, dk), dim=-1, eps=1e-6)
                    k1 = F.normalize(F.silu(k1_r.to(wd)).reshape(B, T, Nc, dk), dim=-1, eps=1e-6)
                    k2 = F.normalize(F.silu(k2_r.to(wd)).reshape(B, T, Nc, dk), dim=-1, eps=1e-6)
                    v1 = F.silu(v1_r.to(wd)).reshape(B, T, Nc, dv)
                    v2 = F.silu(v2_r.to(wd)).reshape(B, T, Nc, dv)
                    b1 = 2.0 * torch.sigmoid(gates[..., :Nc])
                    b2 = 2.0 * torch.sigmoid(gates[..., Nc : 2 * Nc])
                    gam = torch.sigmoid(gates[..., 2 * Nc :])
                    mem = compute_gdn_dp2(q, k1, v1, b1, k2, v2, b2, gam, dp_steps=2, wy_mode=self.wy_mode, chunk_size=self.chunk_size)
                    if self.track_stats:
                        exp_cnt = int(((gam * (1.0 - b1)) < C.EXPANSIVE_EIG).sum().item() + ((gam * (1.0 - b2)) < C.EXPANSIVE_EIG).sum().item())
                        self.last_stats = {
                            "dp2_state_norm": float(mem.detach().norm(dim=-1).mean().item()),
                            "expansive_eig_count": float(exp_cnt),
                        }
                else:
                    q_r, k1_r, v1_r = torch.split(qkv_c, [Nc * dk, Nc * dk, Nc * dv], dim=-1)
                    q = F.normalize(F.silu(q_r.to(wd)).reshape(B, T, Nc, dk), dim=-1, eps=1e-6)
                    k1 = F.normalize(F.silu(k1_r.to(wd)).reshape(B, T, Nc, dk), dim=-1, eps=1e-6)
                    v1 = F.silu(v1_r.to(wd)).reshape(B, T, Nc, dv)
                    b1 = 2.0 * torch.sigmoid(gates[..., :Nc])
                    gam = torch.sigmoid(gates[..., Nc:])
                    mem = compute_gdn_dp2(q, k1, v1, b1, None, None, None, gam, dp_steps=1, wy_mode=self.wy_mode, chunk_size=self.chunk_size)
                    if self.track_stats:
                        exp_cnt = int(((gam * (1.0 - b1)) < C.EXPANSIVE_EIG).sum().item())
                        self.last_stats = {
                            "dp2_state_norm": float(mem.detach().norm(dim=-1).mean().item()),
                            "expansive_eig_count": float(exp_cnt),
                        }
            y = self.o_proj((mem.reshape(B, T, self.dm_v) * og).to(h.dtype))
            return y, None

        # Stateful mode: FRESH or continuation dict
        st = self._init_state(B, h.device, h.dtype) if state is FRESH else {k: v.clone() for k, v in state.items()}
        with torch.amp.autocast(device_type=h.device.type, enabled=False):
            qp = self.qkv_proj(h.to(self.qkv_proj.weight.dtype)).to(wd).transpose(1, 2)
            qv_in = torch.cat([st["qkv_tail"].to(wd), qp], dim=-1)
            st["qkv_tail"] = qv_in[:, :, -3:].contiguous()
            qkv_c = F.conv1d(qv_in, self.qkv_conv.weight.to(wd), groups=self.qkv_dim).transpose(1, 2)
            gates = self.gate_proj(h.to(self.gate_proj.weight.dtype)).to(wd)
            og = torch.sigmoid(self.o_gate(h.to(self.o_gate.weight.dtype)).to(wd))
            if self.dp_steps == 2:
                q_r, k1_r, k2_r, v1_r, v2_r = torch.split(qkv_c, [Nc * dk, Nc * dk, Nc * dk, Nc * dv, Nc * dv], dim=-1)
                q = F.normalize(F.silu(q_r).reshape(B, T, Nc, dk), dim=-1, eps=1e-6)
                k1 = F.normalize(F.silu(k1_r).reshape(B, T, Nc, dk), dim=-1, eps=1e-6)
                k2 = F.normalize(F.silu(k2_r).reshape(B, T, Nc, dk), dim=-1, eps=1e-6)
                v1 = F.silu(v1_r).reshape(B, T, Nc, dv)
                v2 = F.silu(v2_r).reshape(B, T, Nc, dv)
                b1 = 2.0 * torch.sigmoid(gates[..., :Nc])
                b2 = 2.0 * torch.sigmoid(gates[..., Nc : 2 * Nc])
                gam = torch.sigmoid(gates[..., 2 * Nc :])
                mem, M_end = stream_gdn_dp2_with_state(
                    q, k1, v1, b1, k2, v2, b2, gam, st["dp2_M"], dp_steps=2, chunk_tok=max(1, self.chunk_size // 2)
                )
            else:
                q_r, k1_r, v1_r = torch.split(qkv_c, [Nc * dk, Nc * dk, Nc * dv], dim=-1)
                q = F.normalize(F.silu(q_r).reshape(B, T, Nc, dk), dim=-1, eps=1e-6)
                k1 = F.normalize(F.silu(k1_r).reshape(B, T, Nc, dk), dim=-1, eps=1e-6)
                v1 = F.silu(v1_r).reshape(B, T, Nc, dv)
                b1 = 2.0 * torch.sigmoid(gates[..., :Nc])
                gam = torch.sigmoid(gates[..., Nc:])
                mem, M_end = stream_gdn_dp2_with_state(q, k1, v1, b1, None, None, None, gam, st["dp2_M"], dp_steps=1, chunk_tok=self.chunk_size)
            st["dp2_M"] = M_end.contiguous()
            if self.track_stats:
                self.last_stats = {"dp2_state_norm": float(M_end.detach().norm(dim=(-2, -1)).mean().item())}
        y = self.o_proj((mem.reshape(B, T, self.dm_v) * og).to(self.o_proj.weight.dtype)).to(h.dtype)
        return y, st


class HardenedFlatWindow(nn.Module):
    """Hardened C banded sliding-window attention with elementwise 2*tanh(x/2) output cap (any d).

    Matches legacy BandedSinkSharedKVWindow's exact cap placement on
    `alpha_short * short + alpha_win * spatial_out(ctx)` with `spatial_bound = C.WINDOW_CAP = 2.0`,
    removing the legacy `d % 3 == 0` 3-vector reshape so L12/L16/L24 all build cleanly.
    """

    def __init__(
        self,
        d_model: int,
        window_size: int = 512,
        n_qh: int = 8,
        n_kvh: int = 4,
        d_hd: int = 32,
        n_layers: int = 12,
        sink_init: float = 0.0,
        spatial_bound: float = C.WINDOW_CAP,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.window_size = int(window_size)
        self.n_qh = int(n_qh)
        self.n_kvh = int(n_kvh)
        self.d_hd = int(d_hd)
        assert self.n_qh % self.n_kvh == 0
        self.gqa_rep = self.n_qh // self.n_kvh
        self.d_q = self.n_qh * self.d_hd
        self.d_kv = self.n_kvh * self.d_hd
        self.spatial_bound = float(spatial_bound)
        self.track_stats: bool = False
        self.last_stats: Optional[Dict[str, float]] = None
        self._mask_cache: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]] = {}

        self.short_conv = nn.Conv1d(d_model, d_model, kernel_size=3, groups=d_model, bias=False)
        self.qkv_proj = nn.Linear(d_model, self.d_q + 2 * self.d_kv, bias=False)
        self.qkv_conv = nn.Conv1d(self.d_q + 2 * self.d_kv, self.d_q + 2 * self.d_kv, kernel_size=4, groups=self.d_q + 2 * self.d_kv, bias=False)
        self.o_gate = nn.Linear(d_model, self.d_q, bias=True)
        self.spatial_out = nn.Linear(self.d_q, d_model, bias=False)

        self.raw_beta = nn.Parameter(torch.linspace(6.0, 14.0, self.n_qh) if self.n_qh > 1 else torch.full((1,), 12.0))
        self.raw_decay = nn.Parameter(torch.full((self.n_qh,), -2.0))
        self.sink_logit = nn.Parameter(torch.full((self.n_qh,), float(sink_init)))
        self.alpha_short = nn.Parameter(torch.tensor(0.30))
        self.alpha_win = nn.Parameter(torch.tensor(0.55))

        with torch.no_grad():
            nn.init.zeros_(self.o_gate.weight)
            nn.init.constant_(self.o_gate.bias, 1.0)
            self.spatial_out.weight.mul_(0.4 / math.sqrt(max(1.0, float(n_layers) / 4.0)))

    def _get_window_masks(self, T: int, device: torch.device, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        key = (T, f"{device}:{dtype}")
        cached = self._mask_cache.get(key)
        if cached is not None:
            return cached
        pos = torch.arange(T, device=device)
        dist = pos.unsqueeze(1) - pos.unsqueeze(0)
        inv = ~((dist >= 0) & (dist < self.window_size))
        dist_f = dist.clamp_min(0).to(dtype).view(1, 1, T, T)
        inv_m = inv.view(1, 1, T, T)
        if len(self._mask_cache) < 8:
            self._mask_cache[key] = (dist_f, inv_m)
        return dist_f, inv_m

    def _banded_attn(
        self,
        qf: torch.Tensor,  # [B, n_qh, T, d_hd]
        kf: torch.Tensor,  # [B, n_kvh, L_tot, d_hd]
        vf: torch.Tensor,  # [B, n_kvh, L_tot, d_hd]
        L_pre: int,
    ) -> Tuple[torch.Tensor, Optional[float]]:
        B, n_qh, T, _ = qf.shape
        wd = qf.dtype
        W = self.window_size
        beta = F.softplus(self.raw_beta.to(wd)).clamp(0.1, 32.0).view(1, n_qh, 1, 1)
        dec = F.softplus(self.raw_decay.to(wd)).clamp(0.0, 1.0).view(1, n_qh, 1, 1)
        sink_base = self.sink_logit.to(wd).view(1, n_qh, 1, 1)
        k_rep = torch.repeat_interleave(kf, repeats=self.gqa_rep, dim=1)
        v_rep = torch.repeat_interleave(vf, repeats=self.gqa_rep, dim=1)
        ctxs: List[torch.Tensor] = []
        max_logit: Optional[float] = None
        for qs in range(0, T, W):
            qe = min(T, qs + W)
            blk_len = qe - qs
            ks = max(0, L_pre + qs - (W - 1))
            ke = L_pre + qe
            q_b = qf[:, :, qs:qe, :]
            k_b = k_rep[:, :, ks:ke, :]
            v_b = v_rep[:, :, ks:ke, :]
            pos_q = torch.arange(L_pre + qs, L_pre + qe, device=qf.device).unsqueeze(1)
            pos_k = torch.arange(ks, ke, device=qf.device).unsqueeze(0)
            dist = pos_q - pos_k
            invalid = ~((dist >= 0) & (dist < W))
            scores = torch.matmul(q_b, k_b.transpose(-2, -1)) * beta - dec * dist.clamp_min(0).to(wd).view(1, 1, blk_len, ke - ks)
            scores = scores.masked_fill(invalid.view(1, 1, blk_len, ke - ks), -1e9)
            if self.track_stats:
                ml = float(scores.detach().masked_fill(invalid.view(1, 1, blk_len, ke - ks), float("-inf")).max().item())
                max_logit = ml if max_logit is None else max(max_logit, ml)
            sink = sink_base.expand(B, n_qh, blk_len, 1)
            attn = F.softmax(torch.cat([scores, sink], dim=-1), dim=-1)[..., :-1]
            ctxs.append(torch.matmul(attn, v_b))
        return torch.cat(ctxs, dim=2), max_logit

    def _cap(self, x: torch.Tensor) -> torch.Tensor:
        return self.spatial_bound * torch.tanh(x / self.spatial_bound)

    def _init_state(self, B: int, device: torch.device, dtype: torch.dtype) -> Dict[str, torch.Tensor]:
        wd = torch.promote_types(dtype, torch.float32)
        return {
            "short_tail": torch.zeros((B, self.d_model, 2), device=device, dtype=wd),
            "qkv_tail": torch.zeros((B, self.d_q + 2 * self.d_kv, 3), device=device, dtype=wd),
            "k_tail": torch.zeros((B, self.n_kvh, 0, self.d_hd), device=device, dtype=wd),
            "v_tail": torch.zeros((B, self.n_kvh, 0, self.d_hd), device=device, dtype=wd),
        }

    def forward(self, h: torch.Tensor, state: Any = None) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        B, T, D = h.shape
        wd = torch.promote_types(h.dtype, torch.float32)

        if state is None:
            short = self.short_conv(F.pad(h.transpose(1, 2), (2, 0))).transpose(1, 2)
            qkv_c = self.qkv_conv(F.pad(self.qkv_proj(h).transpose(1, 2), (3, 0))).transpose(1, 2)
            q_r, k_r, v_r = torch.split(qkv_c, [self.d_q, self.d_kv, self.d_kv], dim=-1)
            og = torch.sigmoid(self.o_gate(h).to(wd))
            max_logit: Optional[float] = None
            with torch.amp.autocast(device_type=h.device.type, enabled=False):
                q = F.normalize(q_r.to(wd).reshape(B, T, self.n_qh, self.d_hd), dim=-1, eps=1e-6).transpose(1, 2)
                k = F.normalize(k_r.to(wd).reshape(B, T, self.n_kvh, self.d_hd), dim=-1, eps=1e-6).transpose(1, 2)
                v = v_r.to(wd).reshape(B, T, self.n_kvh, self.d_hd).transpose(1, 2)
                if T <= 2 * self.window_size:
                    k_rep = torch.repeat_interleave(k, repeats=self.gqa_rep, dim=1)
                    v_rep = torch.repeat_interleave(v, repeats=self.gqa_rep, dim=1)
                    beta = F.softplus(self.raw_beta.to(wd)).clamp(0.1, 32.0).view(1, self.n_qh, 1, 1)
                    dec = F.softplus(self.raw_decay.to(wd)).clamp(0.0, 1.0).view(1, self.n_qh, 1, 1)
                    dist_f, inv_m = self._get_window_masks(T, h.device, wd)
                    scores = torch.matmul(q, k_rep.transpose(-2, -1)) * beta - dec * dist_f
                    scores = scores.masked_fill(inv_m, -1e9)
                    if self.track_stats:
                        max_logit = float(scores.detach().masked_fill(inv_m, float("-inf")).max().item())
                    sink = self.sink_logit.to(wd).view(1, self.n_qh, 1, 1).expand(B, self.n_qh, T, 1)
                    attn = F.softmax(torch.cat([scores, sink], dim=-1), dim=-1)[..., :-1]
                    ctx_h = torch.matmul(attn, v_rep)
                else:
                    ctx_h, max_logit = self._banded_attn(q, k, v, L_pre=0)
                ctx = ctx_h.transpose(1, 2).reshape(B, T, self.d_q) * og
            out_w = self.spatial_out(ctx.to(short.dtype))
            raw_y = (self.alpha_short.to(wd) * short.to(wd) + self.alpha_win.to(wd) * out_w.to(wd))
            y_out = self._cap(raw_y)
            if self.track_stats:
                win_rms = float((self.alpha_win.to(wd) * out_w.to(wd)).detach().pow(2).mean().sqrt().item())
                mix_rms = float(y_out.detach().pow(2).mean().sqrt().item())
                self.last_stats = {
                    "window_max_logit": float(max_logit) if max_logit is not None else 0.0,
                    "window_gt4_frac": float((raw_y.detach().abs() > 4.0).float().mean().item()),
                    "window_attn_share": win_rms / max(mix_rms, 1e-12),
                }
            return y_out.to(h.dtype), None

        # Stateful mode: FRESH or continuation dict
        st = self._init_state(B, h.device, h.dtype) if state is FRESH else {k: v.clone() for k, v in state.items()}
        with torch.amp.autocast(device_type=h.device.type, enabled=False):
            hf = h.to(wd)
            sh_in = torch.cat([st["short_tail"].to(wd), hf.transpose(1, 2)], dim=-1)
            st["short_tail"] = sh_in[:, :, -2:].contiguous()
            short = F.conv1d(sh_in, self.short_conv.weight.to(wd), groups=D).transpose(1, 2)

            qp = self.qkv_proj(h.to(self.qkv_proj.weight.dtype)).to(wd).transpose(1, 2)
            qv_in = torch.cat([st["qkv_tail"].to(wd), qp], dim=-1)
            st["qkv_tail"] = qv_in[:, :, -3:].contiguous()
            qkv_c = F.conv1d(qv_in, self.qkv_conv.weight.to(wd), groups=self.d_q + 2 * self.d_kv).transpose(1, 2)
            q_r, k_r, v_r = torch.split(qkv_c, [self.d_q, self.d_kv, self.d_kv], dim=-1)
            og = torch.sigmoid(self.o_gate(h.to(self.o_gate.weight.dtype)).to(wd))

            q = F.normalize(q_r.reshape(B, T, self.n_qh, self.d_hd), dim=-1, eps=1e-6).transpose(1, 2)
            k_cur = F.normalize(k_r.reshape(B, T, self.n_kvh, self.d_hd), dim=-1, eps=1e-6).transpose(1, 2)
            v_cur = v_r.reshape(B, T, self.n_kvh, self.d_hd).transpose(1, 2)
            L_pre = int(st["k_tail"].shape[2])
            k_full = torch.cat([st["k_tail"].to(wd), k_cur], dim=2) if L_pre > 0 else k_cur
            v_full = torch.cat([st["v_tail"].to(wd), v_cur], dim=2) if L_pre > 0 else v_cur
            keep = max(0, self.window_size - 1)
            st["k_tail"] = k_full[:, :, -keep:].contiguous() if keep > 0 else k_full[:, :, :0]
            st["v_tail"] = v_full[:, :, -keep:].contiguous() if keep > 0 else v_full[:, :, :0]

            ctx_h, max_logit = self._banded_attn(q, k_full, v_full, L_pre=L_pre)
            ctx = ctx_h.transpose(1, 2).reshape(B, T, self.d_q) * og
            out_w = self.spatial_out(ctx.to(self.spatial_out.weight.dtype)).to(wd)
            raw_y = self.alpha_short.to(wd) * short + self.alpha_win.to(wd) * out_w
            if self.track_stats:
                self.last_stats = {
                    "window_max_logit": float(max_logit) if max_logit is not None else 0.0,
                    "window_gt4_frac": float((raw_y.detach().abs() > 4.0).float().mean().item()),
                }
            y = self._cap(raw_y).to(h.dtype)
        return y, st


class HardenedFlatGDNBlock(nn.Module):
    """C pre-norm residual block implementing cloop's exact protocol (.norm1, .norm2, .mixer, .ffn)."""

    def __init__(self, kind: str, cfg: Dict[str, Any]):
        super().__init__()
        self.kind = str(kind)
        d = int(cfg["d_model"])
        n_layers = int(cfg["n_layers"])
        self.norm1 = HardenedRMSNorm(d)
        self.norm2 = HardenedRMSNorm(d)
        if self.kind == "D":
            self.mixer: nn.Module = HardenedFlatGDNDP2Mixer(
                d_model=d,
                n_heads=int(cfg["n_heads"]),
                d_k=int(cfg["d_k"]),
                d_v=int(cfg["d_v"]),
                dp_steps=int(cfg.get("dp_steps", 2)),
                n_layers=n_layers,
                chunk_size=int(cfg.get("chunk_size", 32)),
            )
            d_ff = int(cfg["d_ff_d"])
        elif self.kind == "W":
            self.mixer = HardenedFlatWindow(
                d_model=d,
                window_size=int(cfg.get("window_size", 512)),
                n_qh=int(cfg.get("win_qh", 8)),
                n_kvh=int(cfg.get("win_kvh", 4)),
                d_hd=int(cfg.get("win_d_hd", 32)),
                n_layers=n_layers,
            )
            d_ff = int(cfg["d_ff_w"])
        else:
            raise ValueError(f"Unknown block kind {kind!r}; expected 'D' or 'W'")
        self.ffn = HardenedSwiGLU(d, d_ff, n_layers=n_layers)

    def forward(self, x: torch.Tensor, state: Any = None) -> Tuple[torch.Tensor, Any]:
        m, new_state = self.mixer(self.norm1(x), state)
        x = x + m
        x = x + self.ffn(self.norm2(x))
        return x, new_state


# =============================================================================
# 3. Builders & Utility Controls (wy_mode, track_stats, param budget)
# =============================================================================

def make_hardened_c_block_factory(cfg: Dict[str, Any]) -> Callable[[str, int], nn.Module]:
    def _factory(kind: str, d: int) -> nn.Module:
        assert int(d) == int(cfg["d_model"]), f"Expected d={cfg['d_model']}, got {d}"
        return HardenedFlatGDNBlock(kind, cfg)
    return _factory


def make_hardened_c_stack_factory(
    cfg: Dict[str, Any],
    device: Optional[torch.device] = None,
) -> Callable[[RefSpec, int], Tuple[nn.Embedding, List[nn.Module], nn.Module]]:
    """Builds C's exact embedding (std=0.02), L blocks, and HardenedRMSNorm from `seed` on CPU,
    then optionally moves the stack to `device` so weights stay bit-identical across CPU/GPU
    while `measure_rho` runs natively on `device`."""
    def _stack(spec: RefSpec, seed: int) -> Tuple[nn.Embedding, List[nn.Module], nn.Module]:
        torch.manual_seed(seed)
        embed = nn.Embedding(spec.vocab, spec.d)
        nn.init.normal_(embed.weight, std=0.02)
        pat = cfg.get("pattern", spec.pattern)
        blocks = [HardenedFlatGDNBlock(pat[i % len(pat)], cfg) for i in range(spec.n_blocks)]
        final_norm = HardenedRMSNorm(spec.d)
        if device is not None:
            embed = embed.to(device)
            blocks = [b.to(device) for b in blocks]
            final_norm = final_norm.to(device)
        return embed, blocks, final_norm
    return _stack


def set_model_wy_mode(model: nn.Module, wy_mode: str) -> None:
    for m in model.modules():
        if isinstance(m, HardenedFlatGDNDP2Mixer):
            m.wy_mode = str(wy_mode)


def set_model_track_stats(model: nn.Module, enabled: bool) -> None:
    for m in model.modules():
        if isinstance(m, (HardenedFlatGDNDP2Mixer, HardenedFlatWindow)):
            m.track_stats = bool(enabled)
            if not enabled:
                m.last_stats = None


def build_hardened_c_arm(
    shape_name: str,
    arm: str,
    seed: int,
    vocab: int = 8192,
    cfg_override: Optional[Dict[str, Any]] = None,
    calib_idx: Optional[torch.Tensor] = None,
    rho: Optional[float] = None,
    init_gamma: float = C.INIT_GAMMA,
    init_lambda: Optional[float] = None,
    branch_norm: bool = C.BRANCH_NORM,
    exit_rescale: bool = True,
    core_out_std: Optional[float] = None,
    device: Optional[torch.device] = None,
) -> nn.Module:
    """Build C24 (`plain`), `l_param`, or `l_compute` for a candidate shape using cloop v1.2.1."""
    cfg = dict(HARDENED_C24_SHAPES[shape_name] if cfg_override is None else cfg_override)
    L = int(cfg["n_layers"])
    d = int(cfg["d_model"])
    base_d = float(cfg.get("base_d_model", 384.0))
    spec = RefSpec(vocab=vocab, d=d, n_blocks=L, pattern=cfg.get("pattern", "DDWD"))
    s_fac = make_hardened_c_stack_factory(cfg, device=device)
    readout_scale = base_d / float(d)

    core_kw: Dict[str, Any] = dict(
        init_gamma=float(init_gamma),
        init_lambda=init_lambda,
        branch_norm=bool(branch_norm),
    )
    if core_out_std is not None:
        core_kw["core_out_std"] = float(core_out_std)
        core_kw["core_out_suffixes"] = C.C_CORE_OUT_SUFFIXES

    if arm in ("c24", "plain"):
        mdl: nn.Module = build_plain(spec, seed=seed, stack_factory=s_fac, readout_scale=readout_scale)
    elif arm == "l_param":
        mdl = build_l_param(
            spec, seed=seed, stack_factory=s_fac, readout_scale=readout_scale,
            calib_idx=calib_idx, rho=rho, exit_rescale=exit_rescale, **core_kw,
        )
    elif arm == "l_compute":
        mdl = build_l_compute(
            spec, seed=seed, stack_factory=s_fac, readout_scale=readout_scale,
            calib_idx=calib_idx, rho=rho, exit_rescale=exit_rescale, **core_kw,
        )
    else:
        raise ValueError(f"Unknown arm {arm!r}; expected 'c24', 'l_param', or 'l_compute'")

    if device is not None:
        mdl = mdl.to(device)

    # Opus Catch #1: EVERY arm at a shape stores C24's block count L so depth_scale = sqrt(4 / L_C24)!
    mdl.c24_n_layers = L
    mdl.width_mult = float(d) / base_d
    mdl.depth_scale = math.sqrt(4.0 / float(L))
    mdl.shape_name = shape_name
    mdl.arm_name = arm
    return mdl


def build_hardened_c_s3_twins(
    seed: int,
    vocab: int = 16,
    smoke_test: bool = False,
    init_gamma: float = C.INIT_GAMMA,
    init_lambda: Optional[float] = None,
    branch_norm: bool = C.BRANCH_NORM,
    plain_out_std: Optional[float] = C.TINY_PLAIN_OUT_STD,
    core_out_std: Optional[float] = None,
    device: Optional[torch.device] = None,
) -> Tuple[PlainLM, LoopedLM]:
    """Build exact Suite 4B 353K FlatGDN-DP2 tiny twins (v1.2.2).

    Each twin runs its validated configuration:
      - Unlooped twin (`base`): output projections redrawn at `plain_out_std` (default `0.02`,
        Stage 0b A2's init); pass `plain_out_std=None` to keep C's depth-shrunk `0.00707`.
      - Loop twin (`loop`): keeps C's own init (`core_out_std=None`, Stage 0c 5B).
      - Every other weight is shared bit-for-bit at step 0.
    """
    cfg = dict(HARDENED_C_S3_SPEC)
    if smoke_test:
        cfg.update(d_model=64, base_d_model=64, n_heads=2, d_ff_d=64, d_ff_w=64)
    L = int(cfg["n_layers"])
    d = int(cfg["d_model"])
    spec = RefSpec(vocab=vocab, d=d, n_blocks=L, pattern="DDDD")
    s_fac = make_hardened_c_stack_factory(cfg, device=device)
    core_kw: Dict[str, Any] = dict(
        init_gamma=float(init_gamma),
        init_lambda=init_lambda,
        branch_norm=bool(branch_norm),
        core_out_suffixes=C.C_CORE_OUT_SUFFIXES,
    )
    if core_out_std is not None:
        core_kw["core_out_std"] = float(core_out_std)
    base, loop = build_tiny_twins(
        spec, seed=seed, stack_factory=s_fac, readout_scale=1.0,
        plain_out_std=plain_out_std, **core_kw,
    )
    if device is not None:
        base, loop = base.to(device), loop.to(device)
    for mdl in (base, loop):
        mdl.c24_n_layers = L
        mdl.width_mult = 1.0
        mdl.depth_scale = math.sqrt(4.0 / float(L))
    return base, loop


def build_hardened_c_khop_twins(
    seed: int,
    vocab: int = 232,
    smoke_test: bool = False,
    init_gamma: float = C.INIT_GAMMA,
    init_lambda: Optional[float] = None,
    branch_norm: bool = C.BRANCH_NORM,
    plain_out_std: Optional[float] = C.TINY_PLAIN_OUT_STD,
    core_out_std: Optional[float] = None,
    device: Optional[torch.device] = None,
) -> Tuple[PlainLM, LoopedLM]:
    """Build C's tiny 4-block `DDWD` k-hop twins (Opus R27 F6: C's own DDWD unit)."""
    cfg = dict(HARDENED_C_S3_SPEC)
    cfg.update(
        pattern="DDWD",
        d_ff_w=152,
        win_qh=4,
        win_kvh=2,
        win_d_hd=16,
        window_size=512,
    )
    if smoke_test:
        cfg.update(d_model=64, base_d_model=64, n_heads=2, d_k=16, d_v=24, d_ff_d=64, d_ff_w=96, win_qh=2, win_kvh=1, win_d_hd=16)
    L = int(cfg["n_layers"])
    d = int(cfg["d_model"])
    spec = RefSpec(vocab=vocab, d=d, n_blocks=L, pattern="DDWD")
    s_fac = make_hardened_c_stack_factory(cfg, device=device)
    core_kw: Dict[str, Any] = dict(
        init_gamma=float(init_gamma),
        init_lambda=init_lambda,
        branch_norm=bool(branch_norm),
        core_out_suffixes=C.C_CORE_OUT_SUFFIXES,
    )
    if core_out_std is not None:
        core_kw["core_out_std"] = float(core_out_std)
    base, loop = build_tiny_twins(
        spec, seed=seed, stack_factory=s_fac, readout_scale=1.0,
        plain_out_std=plain_out_std, **core_kw,
    )
    if device is not None:
        base, loop = base.to(device), loop.to(device)
    for mdl in (base, loop):
        mdl.c24_n_layers = L
        mdl.width_mult = 1.0
        mdl.depth_scale = math.sqrt(4.0 / float(L))
    return base, loop


# =============================================================================
# 4. Name-Routed Width+Depth muP Hybrid Muon+AdamW (C24 + Loop Arms)
# =============================================================================

_EMBED_SUFFIXES = ("embed.weight", "readout.weight")
_GATE_2D_SUFFIXES = ("gate_proj.weight", "ewald_emit_gate.weight", "copy_gate.weight")


def classify_hardened_c_param(name: str, p: nn.Parameter, loop_names: Sequence[str]) -> str:
    """Deterministic parameter router for both C24 and C-Loop (Audit Findings 5A & 5B)."""
    if name in loop_names:
        return "adam_loop_nodecay"
    if any(name.endswith(s) or (s in name) for s in _EMBED_SUFFIXES):
        return "adam_embed"
    if any(name.endswith(s) for s in _GATE_2D_SUFFIXES):
        return "adam_gate2d"
    if p.ndim == 2 and name.endswith(".weight"):
        return "muon_2d"
    if any(name.startswith(pref) or (f".{pref}" in name) for pref in C.C_ROUTER_BLOCK_PREFIXES):
        return "adam_block1d"
    return "adam_root1d"


@torch.no_grad()
def _newton_schulz5(G: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16() if G.is_cuda else G.float()
    transposed = X.shape[0] > X.shape[1]
    if transposed:
        X = X.transpose(-2, -1)
    X = X / (X.norm() + eps)
    for _ in range(steps):
        A = X @ X.transpose(-2, -1)
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.transpose(-2, -1)
    return X.to(G.dtype)


class HardenedCNameRoutedOptimizer:
    """Hardened C width+depth muP Hybrid Muon+AdamW enforcing C24's L across all arms."""

    def __init__(
        self,
        model: nn.Module,
        c24_n_layers: Optional[int] = None,
        base_lr: float = 0.004,
        muon_lr: float = 0.028,
        lr_mult: float = 1.0,
        wd: float = 0.05,
        momentum: float = 0.95,
    ):
        L_c24 = int(c24_n_layers if c24_n_layers is not None else getattr(model, "c24_n_layers", 12))
        ds = math.sqrt(4.0 / float(L_c24))
        m = max(1e-6, float(getattr(model, "width_mult", 1.0)))

        self.c24_n_layers = L_c24
        self.depth_scale = ds
        self.width_mult = m
        self.base_lr = float(base_lr) * float(lr_mult)
        self.muon_lr_base = float(muon_lr) * float(lr_mult) * ds
        self.wd = float(wd)
        self.muon_momentum = float(momentum)
        self.cur_lr_scale = 1.0

        loop_names = set(loop_param_names(model))
        self.route_map: Dict[str, str] = {}
        self.muon_params: List[Tuple[str, nn.Parameter, float]] = []
        self.muon_bufs: List[torch.Tensor] = []

        buckets: Dict[str, List[nn.Parameter]] = {
            "adam_embed": [],
            "adam_gate2d": [],
            "adam_block1d": [],
            "adam_loop_nodecay": [],
            "adam_root1d": [],
        }

        seen = set()
        for name, p in model.named_parameters():
            if not p.requires_grad or id(p) in seen:
                continue
            seen.add(id(p))
            route = classify_hardened_c_param(name, p, loop_names)
            self.route_map[name] = route
            if route == "muon_2d":
                assert p.ndim == 2, f"Non-2D tensor {name} routed to Muon!"
                assert not any(name.endswith(s) for s in _GATE_2D_SUFFIXES), f"Gate {name} leaked to Muon!"
                assert name not in loop_names, f"Loop param {name} leaked to Muon!"
                d_out, d_in = p.shape
                self.muon_params.append((name, p, math.sqrt(float(d_out) / float(d_in))))
                self.muon_bufs.append(torch.zeros_like(p.data, dtype=torch.float32))
            else:
                buckets[route].append(p)

        gate_wd = 0.01 * (m / max(ds, 1e-6))
        loop_lr = loop_param_lr(self.base_lr, L_c24)
        groups = []
        if buckets["adam_embed"]:
            groups.append({"name": "adam_embed", "params": buckets["adam_embed"], "lr": self.base_lr, "base_mult": 1.0, "weight_decay": 0.0})
        if buckets["adam_gate2d"]:
            groups.append({"name": "adam_gate2d", "params": buckets["adam_gate2d"], "lr": self.base_lr * ds / m, "base_mult": ds / m, "weight_decay": gate_wd})
        if buckets["adam_block1d"]:
            groups.append({"name": "adam_block1d", "params": buckets["adam_block1d"], "lr": self.base_lr * ds, "base_mult": ds, "weight_decay": 0.0})
        if buckets["adam_loop_nodecay"]:
            groups.append({"name": "adam_loop_nodecay", "params": buckets["adam_loop_nodecay"], "lr": loop_lr, "base_mult": ds, "weight_decay": 0.0})
        if buckets["adam_root1d"]:
            groups.append({"name": "adam_root1d", "params": buckets["adam_root1d"], "lr": self.base_lr, "base_mult": 1.0, "weight_decay": 0.0})

        use_cuda_fused = any(p.is_cuda for g in groups for p in g["params"])
        if use_cuda_fused:
            try:
                self.adam = torch.optim.AdamW(groups, betas=(0.9, 0.95), fused=True)
            except (TypeError, RuntimeError):
                self.adam = torch.optim.AdamW(groups, betas=(0.9, 0.95))
        else:
            self.adam = torch.optim.AdamW(groups, betas=(0.9, 0.95))

    def set_lr_factor(self, factor: float) -> None:
        self.cur_lr_scale = float(factor)
        for g in self.adam.param_groups:
            g["lr"] = self.base_lr * float(g["base_mult"]) * self.cur_lr_scale

    def zero_grad(self, set_to_none: bool = True) -> None:
        self.adam.zero_grad(set_to_none=set_to_none)
        for _, p, _ in self.muon_params:
            if set_to_none:
                p.grad = None
            elif p.grad is not None:
                p.grad.zero_()

    @torch.no_grad()
    def step(self, scaler=None) -> None:
        if scaler is not None and scaler.is_enabled():
            scaler.step(self.adam)
        else:
            self.adam.step()
        lr_m = self.muon_lr_base * self.cur_lr_scale
        if lr_m <= 0.0:
            return
        wd_mul = 1.0 - self.wd * lr_m
        mom = self.muon_momentum
        for (_, p, sp_scale), buf in zip(self.muon_params, self.muon_bufs):
            if p.grad is None:
                continue
            g = p.grad.float()
            buf.mul_(mom).add_(g)
            upd = g + mom * buf
            orth = _newton_schulz5(upd)
            p.data.mul_(wd_mul).add_(orth.to(p.dtype), alpha=-lr_m * sp_scale)

    def state_dict(self) -> Dict[str, Any]:
        return {
            "adam": self.adam.state_dict(),
            "muon_bufs": [b.detach().cpu() for b in self.muon_bufs],
            "cur_lr_scale": self.cur_lr_scale,
        }

    def load_state_dict(self, sd: Dict[str, Any]) -> None:
        self.adam.load_state_dict(sd["adam"])
        for buf, src in zip(self.muon_bufs, sd["muon_bufs"]):
            buf.copy_(src.to(buf.device, dtype=buf.dtype))
        self.cur_lr_scale = float(sd.get("cur_lr_scale", 1.0))
