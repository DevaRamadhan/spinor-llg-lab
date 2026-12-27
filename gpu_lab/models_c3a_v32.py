"""
Round 14 Canonical `SpinorC3aV32GPU` Architecture (`Spinor-48M v3.2` Production Model!):
  - Gemini Carbon's Part-2 Champion **`C3a: Carbon-LLB-Zeeman`**:
      * Recurrent state strictly on $(S^2)^H$ (`||s|| == 1.000000`) + S^3-purified longitudinal purity `p in [0.02, 1.0]`
        (passes `m = p * s` into all linear layers & readout; normalized `s_delta` inside DeltaNet `v_id_skip`)
      * Persistent Multi-Depth Zeeman Pinning (`+ zeta_sp/loc * s0_boundary`)
      * Einstein Celestial-Sphere Aberration (`beta_max = 0.84`)
      * Tripartite Fast-Astrocyte (`eta_f = 0.30`) / Slow-Microglia (`eta_s = 0.04`) Frustration Homeostasis (`+2.75 KB` at 48M)
      * Cirno `DM Chiral` + Cloud `Loxo-Ewald` (`ewald_omega0`) + Wider `Cluster-Delta g=16` (`WY C=32` prefill!)
      * Cloud `Unclamped Tied Spinor-μP` (`embed_std = 0.04`, `out_field/spatial_out = 0.05/sqrt(m)`, `tau_out.clamp_min(0.25) / m`)
  - Executes via our fused SM 8.9 Triton kernels (`triton_dm_tripartite_ema` + `triton_c3a_llb_zeeman_tick`
    + `triton_bounded_exchange` + `triton_cluster_delta_scan` / `triton_wy_cluster_delta_prefill`) with a clean
    `use_fused_c3a=False` eager PyTorch reference path for exact parity testing!
"""

from __future__ import annotations
import math
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from models import bound_field_so3, cayley_rotate_s2, cross3, normalize_s2
from cloud_lab.audit_round13_part2_triparty_verdict import (
    cpu_einstein_aberration_s2,
    cpu_llb_purity_step,
)
from cloud_lab.exp26a_loxo_rel_so3_filter import rodrigues_so3
from gpu_lab.bench_round11_48m_v22_sm89 import TiedTrotterSpinorV22GPU
from gpu_lab.kernels.triton_c3a_llb_zeeman import (
    triton_c3a_llb_zeeman_tick,
    triton_dm_tripartite_ema,
    triton_loxo_ewald_scan,
)
from gpu_lab.kernels.triton_spinor_ops import (
    triton_bounded_exchange,
    triton_cluster_delta_scan,
    triton_ewald_scan,
)
from gpu_lab.kernels.triton_wy_prefill import (
    triton_wy_cluster_delta_prefill,
    triton_wy_cluster_delta_train,
)


def loxo_ewald_gpu_fast(j_e: torch.Tensor, lam: torch.Tensor, omega: torch.Tensor) -> torch.Tensor:
    """Exact O(T) parallel gauge-frame reduction for Loxo-Ewald using `triton_ewald_scan`."""
    B, T, He, _ = j_e.shape
    t_idx = torch.arange(T, device=j_e.device, dtype=torch.float32).view(T, 1, 1)
    R_pos = rodrigues_so3(t_idx * omega.float().unsqueeze(0))  # [T, He, 3, 3]
    j_tilde = torch.einsum("thji,bthj->bthi", R_pos, j_e.float()).contiguous()
    if j_e.is_cuda:
        m_tilde = triton_ewald_scan(j_tilde, lam.float(), reverse=False)
    else:
        from cloud_lab.exp10_fast_hybrid_filter import FastHybridGlialField
        m_tilde = FastHybridGlialField._causal_ewald_conv(j_tilde, lam.float())
    return torch.einsum("thij,bthj->bthi", R_pos, m_tilde)


def eager_tripartite_ema_gpu(
    s: torch.Tensor, a_dm: torch.Tensor, eta_f: float = 0.30, eta_s: float = 0.04
) -> torch.Tensor:
    """Exact eager PyTorch mirror of `cpu_tripartite_ema` on CUDA (uses `triton_ewald_scan`)."""
    B, T, H, _ = s.shape
    af = a_dm.float()
    a_norm = af.norm(dim=-1)
    a_hat = af / (a_norm.unsqueeze(-1) + 1e-6)
    phi = a_norm * (1.0 + F.relu(-(s.float() * a_hat).sum(dim=-1)))
    lam_2h = torch.cat([
        torch.full((H,), -math.log(1.0 - eta_f), device=s.device, dtype=torch.float32),
        torch.full((H,), -math.log(1.0 - eta_s), device=s.device, dtype=torch.float32),
    ], dim=0)
    j_2h = torch.zeros((B, T, 2 * H, 3), device=s.device, dtype=torch.float32)
    j_2h[:, :, :H, 0] = phi
    j_2h[:, :, H:, 0] = phi
    if s.is_cuda:
        e_2h = triton_ewald_scan(j_2h, lam_2h, reverse=False)
    else:
        from cloud_lab.exp10_fast_hybrid_filter import FastHybridGlialField
        e_2h = FastHybridGlialField._causal_ewald_conv(j_2h, lam_2h)
    return 0.65 * e_2h[:, :, :H, 0] + 0.35 * e_2h[:, :, H:, 0]


def make_v32_layout(n_heads: int, n_layers: int = 4, cluster_g: int = 16) -> Tuple[List[Tuple[int, int, int]], int]:
    """Canonical `Spinor v3.2` layer splits & `d_ff` for `H=96 (5.15M)`, `H=128 (8.0M)`, `H=352 (48.0M)`."""
    if n_heads == 352:
        # Exact `Spinor-48M v3.2`: 64 Ewald + 288 Delta (Nc=18, g=16) across all 4 layers (0 gauge -> fast WY!), d_ff=1312
        return [(64, 288, 0)] * n_layers, 1312
    ne = n_heads // 3
    nd = ((n_heads - ne) // cluster_g) * cluster_g
    ne = n_heads - nd
    d_ff = int(round(3.75 * n_heads / 8.0)) * 8
    return [(ne, nd, 0)] * n_layers, d_ff


class SpinorC3aV32GPU(TiedTrotterSpinorV22GPU):
    """Canonical `Spinor-48M v3.2` (`C3a: Carbon-LLB-Zeeman + Loxo-Ewald + Unclamped Spinor-μP`) GPU Model."""

    def __init__(
        self,
        vocab_size: int = 8192,
        n_heads: int = 96,
        n_layers: int = 4,
        d_ff: Optional[int] = None,
        layer_splits: Optional[List[Tuple[int, int, int]]] = None,
        cluster_g: int = 16,
        d_k: int = 64,
        base_n_heads: int = 48,
        mup_mode: str = "unclamped_mup",  # "sp" | "unclamped_mup"
        beta_max: float = 0.84,
        use_fused_c3a: bool = True,
        use_triton: bool = True,
    ):
        if layer_splits is None or d_ff is None:
            auto_splits, auto_dff = make_v32_layout(n_heads, n_layers=n_layers, cluster_g=cluster_g)
            layer_splits = auto_splits if layer_splits is None else layer_splits
            d_ff = auto_dff if d_ff is None else d_ff

        self.mup_mode = str(mup_mode)
        self.is_mup = (self.mup_mode != "sp")
        self.width_mult = (float(n_heads) / float(base_n_heads)) if self.is_mup else 1.0
        self.beta_max = float(beta_max)
        self.use_fused_c3a = bool(use_fused_c3a)

        super().__init__(
            vocab_size=vocab_size,
            n_heads=n_heads,
            d_ff=d_ff,
            layer_splits=layer_splits,
            cluster_schedule=[(cluster_g, d_k)] * len(layer_splits),
            lam_min=0.002,
            dm_chiral=True,
            use_triton=use_triton,
        )

        with torch.no_grad():
            if self.is_mup:
                nn.init.normal_(self.embed.weight, std=0.04)
                for blk in self.blocks:
                    nn.init.normal_(blk.out_field.weight, std=0.05 / math.sqrt(self.width_mult))
                    nn.init.normal_(blk.glial.spatial_out.weight, std=0.05 / math.sqrt(self.width_mult))

        # Attach `Loxo-Ewald` + exact `C3a` physics scalars (+12*H scalars/block = 0.03% at 48M!)
        for blk in self.blocks:
            g = blk.glial
            if g.n_ewald > 0:
                g.ewald_omega0 = nn.Parameter(torch.randn(g.n_ewald, 3) * 0.05)
            else:
                g.ewald_omega0 = None
            blk.raw_zeta_sp = nn.Parameter(torch.full((n_heads,), -1.8))
            blk.raw_zeta_loc = nn.Parameter(torch.full((n_heads,), -2.0))
            blk.raw_rap_sp = nn.Parameter(torch.full((n_heads,), -1.0))
            blk.raw_rap_loc = nn.Parameter(torch.full((n_heads,), -0.8))
            blk.tri_th_sp = nn.Parameter(torch.full((n_heads,), 1.10))
            blk.tri_rk_sp = nn.Parameter(torch.full((n_heads,), -0.9))
            blk.tri_th_loc = nn.Parameter(torch.full((n_heads,), 1.20))
            blk.tri_rk_loc = nn.Parameter(torch.full((n_heads,), -1.1))
            blk.llb_g1_sp = nn.Parameter(torch.full((n_heads,), -1.4))
            blk.llb_gp_sp = nn.Parameter(torch.full((n_heads,), -2.4))
            blk.llb_g1_loc = nn.Parameter(torch.full((n_heads,), -1.4))
            blk.llb_gp_loc = nn.Parameter(torch.full((n_heads,), -2.4))

    def set_c3a_exec_mode(self, wy_mode: str = "wy_ieee", use_fused_c3a: bool = True) -> "SpinorC3aV32GPU":
        self.wy_mode = str(wy_mode)
        self.use_fused_c3a = bool(use_fused_c3a)
        return self

    def _glial_forward_c3a(self, g, s_dir: torch.Tensor, m_obs: torch.Tensor) -> torch.Tensor:
        """Exact `C3a` Glial Field: linear projections read `m_obs = p * s`, while DeltaNet's `v_id_skip`
        reads pure unit direction `s_dir` (exact `||s_dir|| == 1.0`, zero radial attenuation of KV copy!).
        """
        B, T, H, _ = s_dir.shape
        m_flat = m_obs.reshape(B, T, 3 * H)
        x_c = F.pad(m_flat.transpose(1, 2), (g.k_short - 1, 0))
        short = g.short_conv(x_c).transpose(1, 2).reshape(B, T, H, 3)

        use_tri = g.use_triton and s_dir.is_cuda
        parts = []
        if g.n_ewald > 0:
            gate = torch.sigmoid(g.ewald_emit_gate(m_flat)).unsqueeze(-1)
            j_e = g.ewald_j_proj(m_flat).reshape(B, T, g.n_ewald, 3) * gate
            lam = F.softplus(g.raw_lambda_fwd.float()).clamp(g.lam_min, 5.0)
            with torch.amp.autocast(device_type=s_dir.device.type, enabled=False):
                if getattr(g, "ewald_omega0", None) is not None:
                    if self.use_fused_c3a and use_tri:
                        ew = triton_loxo_ewald_scan(j_e.float(), lam, g.ewald_omega0.float())
                    else:
                        ew = loxo_ewald_gpu_fast(j_e.float(), lam, g.ewald_omega0.float())
                elif use_tri:
                    ew = triton_ewald_scan(j_e.float(), lam, reverse=False)
                else:
                    from cloud_lab.exp10_fast_hybrid_filter import FastHybridGlialField
                    ew = FastHybridGlialField._causal_ewald_conv(j_e.float(), lam)
            parts.append((g.alpha_ewald.float() * ew).to(short.dtype))

        if g.n_clusters > 0:
            Nc, dk, dv = g.n_clusters, g.d_k, g.d_v
            qkv_pre = g.qkv_proj(m_flat).transpose(1, 2)
            qkv_c = g.qkv_conv(F.pad(qkv_pre, (3, 0))).transpose(1, 2)
            q_raw, k_raw, v_raw = torch.split(qkv_c, [Nc * dk, Nc * dk, Nc * dv], dim=-1)
            with torch.amp.autocast(device_type=s_dir.device.type, enabled=False):
                q = F.normalize(F.silu(q_raw.float()).reshape(B, T, Nc, dk), dim=-1, eps=1e-6)
                k = F.normalize(F.silu(k_raw.float()).reshape(B, T, Nc, dk), dim=-1, eps=1e-6)
                s_delta = normalize_s2(s_dir[:, :, g.n_ewald : g.n_ewald + g.n_delta_spinors, :].float())
                v_3d = v_raw.float().reshape(B, T, g.n_delta_spinors, 3) + g.v_id_skip.float() * s_delta
                v = normalize_s2(v_3d).reshape(B, T, Nc, dv)
            og = torch.sigmoid(g.o_gate(m_flat).float())
            gates = g.gate_proj(m_flat).float()
            beta = torch.sigmoid(gates[..., :Nc])
            gamma = torch.sigmoid(gates[..., Nc:])
            with torch.amp.autocast(device_type=s_dir.device.type, enabled=False):
                if (not torch.is_grad_enabled()) and self.wy_mode == "wy_ieee" and T >= 64 and use_tri:
                    mem = triton_wy_cluster_delta_prefill(q, k, v, beta, gamma, chunk_size=32, input_precision="ieee")
                elif (not torch.is_grad_enabled()) and self.wy_mode == "wy_tf32" and T >= 64 and use_tri:
                    mem = triton_wy_cluster_delta_prefill(q, k, v, beta, gamma, chunk_size=32, input_precision="tf32")
                elif self.wy_mode == "wy_train" and T >= 64 and (T % 32 == 0) and use_tri:
                    mem = triton_wy_cluster_delta_train(q, k, v, beta, gamma, chunk_size=32, input_precision="ieee")
                else:
                    mem = triton_cluster_delta_scan(q, k, v, beta, gamma)
            mem_gated = (mem.reshape(B, T, g.n_delta_spinors * 3) * og).to(short.dtype)
            parts.append(g.alpha_delta.to(short.dtype) * mem_gated.reshape(B, T, g.n_delta_spinors, 3))

        a_h3 = g.alpha_short.to(short.dtype) * short + torch.cat(parts, dim=2)
        if g.spatial_bound > 0.0:
            with torch.amp.autocast(device_type=s_dir.device.type, enabled=False):
                a_h3 = bound_field_so3(a_h3.float(), g.spatial_bound).to(short.dtype)
        a_flat = a_h3.reshape(B, T, 3 * H)
        out = g.spatial_out(a_flat)
        if g.alpha_sp_res is not None:
            out = out + g.alpha_sp_res.to(out.dtype) * a_flat.to(out.dtype)
        return out.reshape(B, T, H, 3)

    def _step_block_c3a(
        self,
        blk,
        s: torch.Tensor,
        p: torch.Tensor,
        m_in: torch.Tensor,
        h_anc: torch.Tensor,
        s0_bnd: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Execute one full `C3a` block (`s, p, m_in -> s_out, p_out, m_out`), either fused Triton or eager PyTorch."""
        B, T, H, _ = s.shape
        use_tri = blk.use_triton and s.is_cuda
        a_sp = self._glial_forward_c3a(blk.glial, s, m_in)

        if self.use_fused_c3a and use_tri:
            with torch.amp.autocast(device_type=s.device.type, enabled=False):
                a_dm, e_tri = triton_dm_tripartite_ema(s.float(), a_sp.float(), blk.dm_scale.float(), eta_f=0.30, eta_s=0.04)
                s_half, p_half, m_half = triton_c3a_llb_zeeman_tick(
                    s.float(), p.float(), a_dm, e_tri, h_anc.float(), s0_bnd.float(),
                    blk.ext_sp.float(), blk.raw_alpha_sp, blk.raw_zeta_sp, blk.raw_rap_sp,
                    blk.tri_th_sp, blk.tri_rk_sp, blk.llb_g1_sp, blk.llb_gp_sp,
                    dt=blk.dt, h_max=blk.h_max, beta_max=self.beta_max,
                )
            ug = blk.in_fuse(m_half.reshape(B, T, 3 * H).to(a_sp.dtype))
            nl = triton_bounded_exchange(ug)
            h_nl = blk.out_field(nl).reshape(B, T, H, 3)
            with torch.amp.autocast(device_type=s.device.type, enabled=False):
                s_out, p_out, m_out = triton_c3a_llb_zeeman_tick(
                    s_half, p_half, h_nl.float(), e_tri, s_half, s0_bnd.float(),
                    blk.ext_loc.float(), blk.raw_alpha_loc, blk.raw_zeta_loc, blk.raw_rap_loc,
                    blk.tri_th_loc, blk.tri_rk_loc, blk.llb_g1_loc, blk.llb_gp_loc,
                    dt=blk.dt, h_max=blk.h_max, beta_max=self.beta_max,
                )
            return s_out, p_out, m_out

        # Exact eager PyTorch reference path (1:1 mirror of Cloud `TriPartyCPUMiniModel`!)
        with torch.amp.autocast(device_type=s.device.type, enabled=False):
            sf = s.float()
            pf = p.float()
            s_prev = F.pad(sf[:, :-1], (0, 0, 0, 0, 1, 0))
            a_dm = a_sp.float() + (0.8 * torch.tanh(blk.dm_scale.float()))[None, None, :, None] * cross3(sf, s_prev)
            e_tri = eager_tripartite_ema_gpu(sf, a_dm, eta_f=0.30, eta_s=0.04)

            g_sp = torch.rsqrt(1.0 + F.softplus(blk.tri_rk_sp.float()).clamp(0.0, 3.0).view(1, 1, H) * F.relu(e_tri - blk.tri_th_sp.float().clamp(0.2, 3.0).view(1, 1, H)))
            z_sp = F.softplus(blk.raw_zeta_sp.float()).clamp(0.01, 1.50).view(1, 1, H, 1)
            h_sp = bound_field_so3(a_dm * g_sp.unsqueeze(-1) + z_sp * s0_bnd.float() + blk.ext_sp.float().view(1, 1, H, 1) * h_anc.float(), blk.h_max)
            al = F.softplus(blk.raw_alpha_sp.float()).clamp(0.05, 4.0).view(1, 1, H, 1)
            sm = cayley_rotate_s2(sf, al * cross3(sf, h_sp), 0.5 * blk.dt)
            s_half = cayley_rotate_s2(sf, al * cross3(sm, h_sp), blk.dt)
            s_half = cpu_einstein_aberration_s2(s_half, h_sp, blk.raw_rap_sp, beta_max=self.beta_max)
            p_half = cpu_llb_purity_step(pf, sf, s_half, h_sp, blk.llb_g1_sp, blk.llb_gp_sp, dt=blk.dt)
            m_half = p_half * s_half

        ug = blk.in_fuse(m_half.reshape(B, T, 3 * H).to(a_sp.dtype))
        u, gg = ug.chunk(2, dim=-1)
        h_nl = blk.out_field(torch.tanh(gg) * torch.tanh(u)).reshape(B, T, H, 3)

        with torch.amp.autocast(device_type=s.device.type, enabled=False):
            g_loc = torch.rsqrt(1.0 + F.softplus(blk.tri_rk_loc.float()).clamp(0.0, 3.0).view(1, 1, H) * F.relu(e_tri - blk.tri_th_loc.float().clamp(0.2, 3.0).view(1, 1, H)))
            z_loc = F.softplus(blk.raw_zeta_loc.float()).clamp(0.01, 1.50).view(1, 1, H, 1)
            h_loc = bound_field_so3(h_nl.float() * g_loc.unsqueeze(-1) + z_loc * s0_bnd.float() + blk.ext_loc.float().view(1, 1, H, 1) * s_half, blk.h_max)
            al2 = F.softplus(blk.raw_alpha_loc.float()).clamp(0.05, 4.0).view(1, 1, H, 1)
            sm2 = cayley_rotate_s2(s_half, al2 * cross3(s_half, h_loc), 0.5 * blk.dt)
            s_out = cayley_rotate_s2(s_half, al2 * cross3(sm2, h_loc), blk.dt)
            s_out = cpu_einstein_aberration_s2(s_out, h_loc, blk.raw_rap_loc, beta_max=self.beta_max)
            p_out = cpu_llb_purity_step(p_half, s_half, s_out, h_loc, blk.llb_g1_loc, blk.llb_gp_loc, dt=blk.dt)
            m_out = p_out * s_out
        return s_out, p_out, m_out

    def rollout_states(
        self,
        s0: torch.Tensor,
        s0_bnd: torch.Tensor,
        K_top: int = 1,
        return_block_purities: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[torch.Tensor]]:
        B, T, H, _ = s0.shape
        s = s0
        p = torch.ones((B, T, H, 1), device=s0.device, dtype=torch.float32)
        m = s0
        n_layers = len(self.blocks)
        kt = max(1, int(K_top))
        p_blocks: List[torch.Tensor] = []

        for idx, blk in enumerate(self.blocks):
            h_anc = s0_bnd if idx == 0 else s
            if idx < n_layers - 1:
                s, p, m = self._step_block_c3a(blk, s, p, m, h_anc, s0_bnd)
                if return_block_purities:
                    p_blocks.append(p.detach())
            else:
                for _k in range(kt):
                    s, p, m = self._step_block_c3a(blk, s, p, m, h_anc, s0_bnd)
                if return_block_purities:
                    p_blocks.append(p.detach())
        return s, p, m, p_blocks

    def forward(
        self,
        tokens: torch.Tensor,
        K: Optional[int] = None,
        return_state: bool = False,
        K_top: int = 1,
    ) -> Dict[str, torch.Tensor]:
        B, T = tokens.shape
        h_emb = self.embed(tokens).reshape(B, T, self.n_heads, 3)
        with torch.amp.autocast(device_type=tokens.device.type, enabled=False):
            s0 = normalize_s2(h_emb.float())
        s, p, m, p_blocks = self.rollout_states(s0, s0, K_top=K_top, return_block_purities=return_state)
        m_flat = m.reshape(B, T, self.d_model)
        # Unclamped Spinor-μP readout (no upper 10.0 clamp; lower floor 0.25)
        scale_ro = self.tau_out.clamp_min(0.25) / float(self.width_mult)
        pre = scale_ro * m_flat
        logits = self.readout(pre)
        out: Dict[str, torch.Tensor] = {"logits": logits}
        if return_state:
            out["state"] = s
            out["purity"] = p
            out["observable"] = m
            out["block_purities"] = p_blocks
        return out
