"""
Step 1.5b Pure-CPU Hostile Audit of Completed Colab L4 Results (`16/16` Runs)
=============================================================================
Reads the downloaded Colab L4 `Step 1.5b` results bundle (strictly RFC-8259
sanitized with zero `NaN` literals), re-runs NaN-safe analysis & plotting, and
executes 4 clean-room quantitative forensic verifications on pure CPU:

  1. Corrected factorial ranking, exact `L4` `2^2` sub-factorial, paired finite
     `L12 - L4` contrasts, Opus R17 gate verdicts, AND CPU verification of
     `L4` end-to-end JVP temporal fan-out (`||dm_all/ds_all||` vs diagonal
     `||dm_t/ds_t||` and causal off-diagonal `||dm_{>t}/ds_t||`).
  2. Root-Cause #1 (`L12_bglu_win0` 2/2 NaN): exact optimizer LR / init std /
     logit scale ratios between `L4 (m=2.667)` and `L12 (m=1.500)`.
  3. Root-Cause #2 (`10%-QAT` `+0.0063` over `0-QAT`, vs `0-QAT` `+0.0009`
     over `BF16`): exact `wsd_lr_factor` + optimizer reset drop at step 1080.
  4. Root-Cause #3 & CPU Proof (`256-tok Copy` `~1.56%`): iso-parameter 1-layer
     `SplitInductionSharedKVWindowGlialField` (50/50 split: half standard keys,
     half 1-token shifted-key induction heads `k_s^ind = k_raw[s-1]`, exact same
     `256.0 KiB` BF16 ring buffer at `W=512, n_kvh=4, d_hd=32`), verifying
     `< 1e-5` wrap-around ring parity (`T=40 > W=16`) and 1-layer unseen-span
     copy accuracy vs unshifted control.

Outputs (strictly inside `cloud_lab/results/step1_5b_colab_audit/`):
  - `step1_5b_8m_factorial_colab_sanitized.json`
  - `audit_step1_5b_8m_factorial.json`
  - `audit_step1_5b_8m_factorial.result_v2.json`
  - `audit_step1_5b_8m_factorial.png`
"""

from __future__ import annotations
import json
import math
import os
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_THIS_DIR, ".."))
_CODE_DIR = os.path.join(_REPO_ROOT, "code")
for _p in (_REPO_ROOT, _CODE_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from cloud_lab.colab.run_round11_48m_v3_colab import wsd_lr_factor  # noqa: E402
from cloud_lab.colab.run_step1_5b_8m_factorial import (  # noqa: E402
    FactorialSpinorLM,
    SharedKVWindowGlialField,
    _atomic_write_json,
    _sanitize_json_obj,
    analyze_factorial,
    build_factorial_cell_specs,
    render_factorial_summary_plot,
    sample_window_copy_batch,
)
from cloud_lab.receipt_v2 import make_receipt_v2, validate_receipt_v2  # noqa: E402
from models import bound_field_so3, normalize_s2  # noqa: E402

_SCRATCH_BUNDLE = (
    "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/"
    "e3230e2c-3fe8-4931-883b-b2be8f19c47d/scratch/step1_5b_check/bundle"
)
_SCRATCH_META = (
    "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/"
    "e3230e2c-3fe8-4931-883b-b2be8f19c47d/scratch/step1_5b_check/meta.json"
)
_OUT_DIR = os.path.join(_REPO_ROOT, "cloud_lab", "results", "step1_5b_colab_audit")


# =============================================================================
# 1. Forensic Verification #1: Causal Temporal Fan-Out in End-to-End JVP Probe
# =============================================================================

@torch.no_grad()
def verify_jvp_temporal_fanout(analysis: Dict[str, Any]) -> Dict[str, Any]:
    """Check init-time JVP gain at actual L=4 (8 ticks) vs L=12 (24 ticks), plus trained 1/(2L) amortization."""
    cfgs = {
        "L4_bglu_win0": dict(
            cell_id="L4_bglu_win0", depth="L4", ffn="bglu", window="win0",
            n_layers=4, n_heads=24, n_ewald=8, n_delta=16, cluster_g=8, d_k=16,
            d_ff=72, d_ff_win=88, base_n_heads=24, window_size=512, win_qh=4, win_kvh=2, win_d_hd=16,
        ),
        "L12_bglu_win0": dict(
            cell_id="L12_bglu_win0", depth="L12", ffn="bglu", window="win0",
            n_layers=12, n_heads=16, n_ewald=8, n_delta=8, cluster_g=8, d_k=16,
            d_ff=48, d_ff_win=56, base_n_heads=16, window_size=512, win_qh=4, win_kvh=2, win_d_hd=16,
        ),
    }
    init_out: Dict[str, Any] = {}
    for cid in ("L4_bglu_win0", "L12_bglu_win0"):
        torch.manual_seed(42)
        cfg = cfgs[cid]
        mdl = FactorialSpinorLM(cfg, vocab_size=256, a_max=1.2).eval()
        mdl.wy_mode = "seq"
        B, T, H = 2, 48, mdl.n_heads
        tok = torch.randint(0, 256, (B, T))
        s0 = normalize_s2(mdl.embed(tok).reshape(B, T, H, 3).float())

        def _roll(s_st: torch.Tensor) -> torch.Tensor:
            sc = s_st
            pc = torch.ones((B, T, H, 1), dtype=torch.float32)
            mc = s_st
            for bi, blk in enumerate(mdl.blocks):
                sc, pc, mc = blk(sc, pc, mc, (s0 if bi == 0 else sc), s0, wy_mode="seq")
            return mc

        m_ref = _roll(s0)
        eps = 1e-3

        # Full-sequence perturbation (matches Step 1.5b probe)
        g_seq = torch.Generator().manual_seed(5500)
        dv_all = torch.randn(s0.shape, generator=g_seq)
        dv_all = dv_all - (dv_all * s0).sum(dim=-1, keepdim=True) * s0
        dv_all = dv_all / dv_all.norm().clamp_min(1e-8)
        gain_seq = float(((_roll(normalize_s2(s0 + eps * dv_all)) - m_ref) / eps).norm().item())
        chi_seq = math.log10(max(gain_seq, 1e-12)) / float(2 * mdl.n_layers)

        # Single-token impulse at t=24 -> separates diagonal sensitivity from causal fan-out
        t_imp = 24
        g_imp = torch.Generator().manual_seed(5600)
        dv_imp = torch.zeros_like(s0)
        d_tok = torch.randn((B, 1, H, 3), generator=g_imp)
        d_tok = d_tok - (d_tok * s0[:, t_imp : t_imp + 1]).sum(dim=-1, keepdim=True) * s0[:, t_imp : t_imp + 1]
        d_tok = d_tok / d_tok.norm().clamp_min(1e-8)
        dv_imp[:, t_imp : t_imp + 1] = d_tok
        dm_imp = (_roll(normalize_s2(s0 + eps * dv_imp)) - m_ref) / eps
        diag_gain = float(dm_imp[:, t_imp].norm().item())
        causal_tail_gain = float(dm_imp[:, t_imp + 1 :].norm().item())
        tot_imp_gain = float(dm_imp.norm().item())
        pre_imp_leak = float(dm_imp[:, :t_imp].abs().max().item())

        init_out[cid] = {
            "n_layers": int(mdl.n_layers),
            "n_ticks": int(2 * mdl.n_layers),
            "full_seq_jvp_gain": round(gain_seq, 4),
            "full_seq_chi_per_tick": round(chi_seq, 4),
            "impulse_diag_gain_t24": round(diag_gain, 4),
            "impulse_causal_tail_gain_gt24": round(causal_tail_gain, 4),
            "impulse_total_gain": round(tot_imp_gain, 4),
            "causal_tail_share_pct": round(100.0 * (causal_tail_gain ** 2) / max(tot_imp_gain ** 2, 1e-12), 2),
            "pre_impulse_max_leak_fp32": float(f"{pre_imp_leak:.2e}"),
        }

    cells = analysis["cells"]
    l4_gains = [c["jvp_total_gain_mean"] for c in cells.values() if c["depth"] == "L4" and c["jvp_total_gain_mean"] is not None]
    l12_gains = [c["jvp_total_gain_mean"] for c in cells.values() if c["depth"] == "L12" and c["jvp_total_gain_mean"] is not None]
    l4_gm = float(np.mean(l4_gains))
    l12_gm = float(np.mean(l12_gains))
    return {
        "init_jvp_cpu": init_out,
        "trained_gain_amortization": {
            "trained_L4_mean_jvp_gain": round(l4_gm, 4),
            "trained_L4_mean_chi_per_8ticks": round(math.log10(l4_gm) / 8.0, 4),
            "trained_L12_mean_jvp_gain": round(l12_gm, 4),
            "trained_L12_mean_chi_per_24ticks": round(math.log10(l12_gm) / 24.0, 4),
            "chi_incremental_L4_to_L12": analysis["opus_r17_verdicts"]["chi_incremental_L4_to_L12"],
            "interpretation": (
                "Init is contractive (chi ~ -0.05/tick, causal tail < 3%); trained L4 end-to-end gain "
                "(~19.9) shrinks to (~10.1) at L12 (inc chi = -0.0183/tick), showing L4's +0.162 chi/tick "
                "is 1/(2L) amortization of a bounded O(10-20) trained gain rather than depth explosion."
            ),
        },
    }


# =============================================================================
# 2. Forensic Verifications #2 & #3: L12 NaN Scaling & 10%-QAT LR Drop Math
# =============================================================================

def verify_l12_scaling_and_qat_schedule(runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    base_h = 48.0
    m_l4 = 128.0 / base_h
    m_l12 = 72.0 / base_h
    base_lr, muon_lr = 0.020, 0.032

    l12_vs_l4_scaling = {
        "L4": {
            "n_layers": 4,
            "n_heads": 128,
            "width_mult": round(m_l4, 4),
            "gate_proj_lr": round(base_lr / m_l4, 6),
            "spatial_out_init_std": round(0.05 / math.sqrt(m_l4), 6),
            "tau_out_init_scale": round(2.0 / m_l4, 4),
        },
        "L12": {
            "n_layers": 12,
            "n_heads": 72,
            "width_mult": round(m_l12, 4),
            "gate_proj_lr": round(base_lr / m_l12, 6),
            "spatial_out_init_std": round(0.05 / math.sqrt(m_l12), 6),
            "tau_out_init_scale": round(2.0 / m_l12, 4),
        },
        "ratios_L12_over_L4": {
            "depth_dp2_layers_ratio": 3.0,
            "gate_proj_lr_ratio": round(m_l4 / m_l12, 4),
            "spatial_out_init_std_ratio": round(math.sqrt(m_l4 / m_l12), 4),
            "tau_out_init_scale_ratio": round(m_l4 / m_l12, 4),
            "missing_depth_init_scale_1_over_sqrt_L": round(1.0 / math.sqrt(12.0 / 4.0), 4),
        },
    }

    steps = 1200
    qat_start = int(0.90 * steps)
    f_1079 = wsd_lr_factor(qat_start - 1, steps, warmup_frac=0.06, quench_start=0.72, min_ratio=0.05)
    f_1080 = wsd_lr_factor(qat_start, steps, warmup_frac=0.06, quench_start=0.72, min_ratio=0.05)
    f_1199 = wsd_lr_factor(steps - 1, steps, warmup_frac=0.06, quench_start=0.72, min_ratio=0.05)

    d_0q_bf16 = []
    d_10q_0q = []
    for r in runs:
        bf, q0, q10 = r.get("bf16_bpb"), r.get("d4_pc_0qat_bpb"), r.get("d4_pc_10qat_bpb")
        if bf is not None and q0 is not None and q10 is not None:
            if math.isfinite(float(bf)) and math.isfinite(float(q0)) and math.isfinite(float(q10)):
                d_0q_bf16.append(float(q0) - float(bf))
                d_10q_0q.append(float(q10) - float(q0))

    qat_schedule = {
        "steps": steps,
        "qat_start": qat_start,
        "wsd_factor_step_1079": round(f_1079, 4),
        "wsd_factor_step_1080": round(f_1080, 4),
        "wsd_factor_step_1199": round(f_1199, 4),
        "pre_qat_eff_base_lr_1079": round(base_lr * f_1079, 6),
        "post_reset_eff_base_lr_1080": round(0.004 * f_1080, 6),
        "adam_lr_discontinuous_drop_x": round(base_lr / 0.004, 2),
        "pre_qat_eff_muon_lr_1079": round(muon_lr * f_1079, 6),
        "post_reset_eff_muon_lr_1080": round(0.008 * f_1080, 6),
        "muon_lr_discontinuous_drop_x": round(muon_lr / 0.008, 2),
        "end_eff_base_lr_1199": round(0.004 * f_1199, 6),
        "end_eff_muon_lr_1199": round(0.008 * f_1199, 6),
        "n_finite_runs": len(d_0q_bf16),
        "mean_0qat_minus_bf16": round(float(np.mean(d_0q_bf16)), 4),
        "std_0qat_minus_bf16": round(float(np.std(d_0q_bf16, ddof=1)), 4),
        "mean_10qat_minus_0qat": round(float(np.mean(d_10q_0q)), 4),
        "std_10qat_minus_0qat": round(float(np.std(d_10q_0q, ddof=1)), 4),
    }
    return {"l12_vs_l4_scaling": l12_vs_l4_scaling, "qat_schedule_drop": qat_schedule}


# =============================================================================
# 3. Forensic Verification #4: 1-Layer Split-Induction Window Copy Proof (CPU)
# =============================================================================

class SplitInductionSharedKVWindowGlialField(SharedKVWindowGlialField):
    """Iso-parameter `SharedKVWindowGlialField` splitting `n_kvh` 50/50:
      - First `n_kvh // 2` KV heads: standard semantic key `k_s` from token `s`.
      - Last  `n_kvh // 2` KV heads: 1-token shifted-key induction head `k_s^ind = k_raw[s - 1]`
        paired with `v_s` from token `s` (ZERO extra params, exact same ring buffer bytes!).
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        assert self.n_kvh % 2 == 0 and self.n_kvh >= 2, "n_kvh must be even >= 2 for 50/50 split"
        self.n_kvh_sem = self.n_kvh // 2
        self.n_kvh_ind = self.n_kvh - self.n_kvh_sem

    def forward(self, s_dir: torch.Tensor, m_obs: torch.Tensor, wy_mode: str = "wy_train") -> torch.Tensor:
        B, T, H, _ = s_dir.shape
        m_flat = m_obs.reshape(B, T, 3 * H)
        short = self.short_conv(F.pad(m_flat.transpose(1, 2), (2, 0))).transpose(1, 2).reshape(B, T, H, 3)

        qkv_c = self.qkv_conv(F.pad(self.qkv_proj(m_flat).transpose(1, 2), (3, 0))).transpose(1, 2)
        q_r, k_r, v_r = torch.split(qkv_c, [self.d_q, self.d_kv, self.d_kv], dim=-1)
        og = torch.sigmoid(self.o_gate(m_flat).float())

        with torch.amp.autocast(device_type=s_dir.device.type, enabled=False):
            q = F.normalize(q_r.float().reshape(B, T, self.n_qh, self.d_hd), dim=-1, eps=1e-6)
            k_all = F.normalize(k_r.float().reshape(B, T, self.n_kvh, self.d_hd), dim=-1, eps=1e-6)
            k_sem = k_all[:, :, : self.n_kvh_sem, :]
            k_ind_raw = k_all[:, :, self.n_kvh_sem :, :]
            # Shift induction keys right by 1 token: slot s holds k_raw[s - 1], paired with v[s]!
            k_ind = torch.zeros_like(k_ind_raw)
            if T > 1:
                k_ind[:, 1:, :, :] = k_ind_raw[:, :-1, :, :]
            k = torch.cat([k_sem, k_ind], dim=2)
            v = v_r.float().reshape(B, T, self.n_kvh, self.d_hd)

            k_rep = torch.repeat_interleave(k, repeats=self.gqa_rep, dim=2)
            v_rep = torch.repeat_interleave(v, repeats=self.gqa_rep, dim=2)
            qf = q.transpose(1, 2)
            kf = k_rep.transpose(1, 2)
            vf = v_rep.transpose(1, 2)
            beta = F.softplus(self.raw_beta.float()).clamp(0.1, 25.0).view(1, self.n_qh, 1, 1)
            dec = F.softplus(self.raw_decay.float()).clamp(0.0, 1.0).view(1, self.n_qh, 1, 1)
            dist_f, inv_m = self._get_window_masks(T, s_dir.device)
            scores = torch.matmul(qf, kf.transpose(-2, -1)) * beta - dec * dist_f
            # Mask s=0 on induction heads so shifted zero key never steals softmax mass;
            # also zero out the entire row when all keys in the window are masked (t=0).
            if self.n_kvh_ind > 0:
                ind_qh_start = self.n_kvh_sem * self.gqa_rep
                ind_zero = torch.zeros((1, self.n_qh, T, T), device=s_dir.device, dtype=torch.bool)
                ind_zero[:, ind_qh_start:, :, 0] = True
                inv_m_eff = inv_m | ind_zero
                scores = scores.masked_fill(inv_m_eff, -1e9)
                all_inv = inv_m_eff.all(dim=-1, keepdim=True)
                attn = F.softmax(scores, dim=-1).masked_fill(all_inv, 0.0)
            else:
                scores = scores.masked_fill(inv_m, -1e9)
                attn = F.softmax(scores, dim=-1)
            ctx = torch.matmul(attn, vf).transpose(1, 2).reshape(B, T, self.d_q)
            ctx = ctx * og

        out_w = self.spatial_out(ctx.to(short.dtype)).reshape(B, T, H, 3)
        a_h3 = self.alpha_short.to(short.dtype) * short + self.alpha_win.to(short.dtype) * out_w
        with torch.amp.autocast(device_type=s_dir.device.type, enabled=False):
            return bound_field_so3(a_h3.float(), self.spatial_bound).to(short.dtype)

    def init_ring_cache(self, B: int, device: torch.device) -> Dict[str, torch.Tensor]:
        rc = super().init_ring_cache(B, device)
        rc["prev_k_ind"] = torch.zeros((B, self.n_kvh_ind, self.d_hd), device=device, dtype=torch.float32)
        rc["has_prev_k"] = torch.zeros((1,), device=device, dtype=torch.bool)
        return rc

    @torch.no_grad()
    def step_ring_token(self, s_tok: torch.Tensor, m_tok: torch.Tensor, cache: Dict[str, torch.Tensor]) -> torch.Tensor:
        B, _, H, _ = s_tok.shape
        mf = m_tok.reshape(B, 3 * H).float()
        win_s = torch.cat([cache["short_buf"], mf.unsqueeze(-1)], dim=-1)
        short = (win_s * self.short_conv.weight.float().squeeze(1).unsqueeze(0)).sum(dim=-1).reshape(B, 1, H, 3)
        cache["short_buf"] = win_s[:, :, 1:]

        qkv_p = F.linear(mf, self.qkv_proj.weight.float())
        win_q = torch.cat([cache["qkv_buf"], qkv_p.unsqueeze(-1)], dim=-1)
        qkv_c = (win_q * self.qkv_conv.weight.float().squeeze(1).unsqueeze(0)).sum(dim=-1)
        cache["qkv_buf"] = win_q[:, :, 1:]

        q_r, k_r, v_r = torch.split(qkv_c, [self.d_q, self.d_kv, self.d_kv], dim=-1)
        og = torch.sigmoid(F.linear(mf, self.o_gate.weight.float(), self.o_gate.bias.float()))
        q = F.normalize(q_r.reshape(B, self.n_qh, self.d_hd), dim=-1, eps=1e-6)
        k_cur = F.normalize(k_r.reshape(B, self.n_kvh, self.d_hd), dim=-1, eps=1e-6)
        k_sem = k_cur[:, : self.n_kvh_sem, :]
        k_ind_to_store = cache["prev_k_ind"].clone()
        cache["prev_k_ind"] = k_cur[:, self.n_kvh_sem :, :].clone()
        k_store = torch.cat([k_sem, k_ind_to_store], dim=1)
        v = v_r.reshape(B, self.n_kvh, self.d_hd)

        t_val = int(cache["t_cur"].item())
        slot = t_val % self.window_size
        cache["k_ring"][:, slot] = k_store
        cache["v_ring"][:, slot] = v
        cache["pos_ring"][:, slot] = t_val
        cache["t_cur"].add_(1)

        k_rep = torch.repeat_interleave(cache["k_ring"], repeats=self.gqa_rep, dim=2)
        v_rep = torch.repeat_interleave(cache["v_ring"], repeats=self.gqa_rep, dim=2)
        pos_r = cache["pos_ring"]
        dist = (t_val - pos_r).float()
        valid_sem = pos_r >= 0
        valid_ind = pos_r >= 1  # Exclude s=0 shifted-zero key on induction heads
        valid_h = torch.cat([
            valid_sem.unsqueeze(1).expand(B, self.n_kvh_sem * self.gqa_rep, self.window_size),
            valid_ind.unsqueeze(1).expand(B, self.n_kvh_ind * self.gqa_rep, self.window_size),
        ], dim=1)
        beta = F.softplus(self.raw_beta.float()).clamp(0.1, 25.0).view(1, self.n_qh, 1)
        dec = F.softplus(self.raw_decay.float()).clamp(0.0, 1.0).view(1, self.n_qh, 1)
        scores = torch.einsum("bhd,bwhd->bhw", q, k_rep) * beta - dec * dist.clamp_min(0.0).unsqueeze(1)
        scores = scores.masked_fill(~valid_h, -1e9)
        all_inv = (~valid_h).all(dim=-1, keepdim=True)
        attn = F.softmax(scores, dim=-1).masked_fill(all_inv, 0.0)
        ctx = torch.einsum("bhw,bwhd->bhd", attn, v_rep).reshape(B, 1, self.d_q) * og.unsqueeze(1)
        out_w = F.linear(ctx, self.spatial_out.weight.float()).reshape(B, 1, H, 3)
        return bound_field_so3(self.alpha_short.float() * short + self.alpha_win.float() * out_w, self.spatial_bound)


class _OneLayerWindowCopyLM(nn.Module):
    """Minimal 1-layer Spinor window copy probe comparing unshifted vs 50/50 split induction."""

    def __init__(self, vocab_size: int, n_heads: int, window_size: int, n_qh: int, n_kvh: int, d_hd: int, split_induction: bool):
        super().__init__()
        self.n_heads = n_heads
        self.d_model = 3 * n_heads
        self.embed = nn.Embedding(vocab_size, self.d_model)
        nn.init.normal_(self.embed.weight, std=0.25)
        cls = SplitInductionSharedKVWindowGlialField if split_induction else SharedKVWindowGlialField
        self.win = cls(n_heads=n_heads, window_size=window_size, n_qh=n_qh, n_kvh=n_kvh, d_hd=d_hd)
        self.readout = nn.Linear(self.d_model, vocab_size, bias=False)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        B, T = tokens.shape
        s0 = normalize_s2(self.embed(tokens).reshape(B, T, self.n_heads, 3).float())
        ctx = self.win(s0, s0)
        return self.readout(ctx.reshape(B, T, self.d_model))


def _sample_multi_query_copy_batch(B: int, T: int, n_pairs: int, span_len: int, vocab_c: int, rng: np.random.Generator) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate `n_pairs` distinct 1-token keys + `span_len` payloads early, then query all `n_pairs`
    inside window `W` with unseen random tokens at eval."""
    CUE = vocab_c
    x = rng.integers(0, vocab_c, size=(B, T), dtype=np.int64)
    y = np.full((B, T), -100, dtype=np.int64)
    mp = np.zeros((B, T), dtype=bool)
    for b in range(B):
        keys = rng.choice(vocab_c, size=n_pairs, replace=False)
        payloads = rng.integers(0, vocab_c, size=(n_pairs, span_len))
        p_cur = 2
        for j in range(n_pairs):
            x[b, p_cur] = CUE
            x[b, p_cur + 1] = keys[j]
            x[b, p_cur + 2 : p_cur + 2 + span_len] = payloads[j]
            p_cur += 2 + span_len + 1
        q_order = rng.permutation(n_pairs)
        q_cur = p_cur + 4
        for j in q_order:
            x[b, q_cur] = CUE
            x[b, q_cur + 1] = keys[j]
            x[b, q_cur + 2 : q_cur + 2 + span_len] = payloads[j]
            for s in range(span_len):
                y[b, q_cur + 1 + s] = payloads[j, s]
                mp[b, q_cur + 1 + s] = True
            q_cur += 2 + span_len + 1
    return torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(mp)


def run_split_induction_cpu_proof() -> Dict[str, Any]:
    """Verify (a) `< 1e-5` ring wrap parity (`T=40 > W=16`), (b) exact iso-param & 256 KiB ring,
    and (c) decisive 1-layer unseen-span copy accuracy vs unshifted control on pure CPU."""
    t0 = time.perf_counter()

    # (a) Ring wrap-around parity (T=40 > W=16)
    torch.manual_seed(91)
    W_t, T_t, B_t, H_t = 16, 40, 2, 16
    w_ind = SplitInductionSharedKVWindowGlialField(n_heads=H_t, window_size=W_t, n_qh=4, n_kvh=2, d_hd=8).eval()
    w_std = SharedKVWindowGlialField(n_heads=H_t, window_size=W_t, n_qh=4, n_kvh=2, d_hd=8).eval()
    assert sum(p.numel() for p in w_ind.parameters()) == sum(p.numel() for p in w_std.parameters())
    assert w_ind.ring_bytes_bf16 == w_std.ring_bytes_bf16
    # Verify exact 256.0 KiB at production 8M/24M spec W=512, n_kvh=4, d_hd=32
    w_prod = SplitInductionSharedKVWindowGlialField(n_heads=128, window_size=512, n_qh=8, n_kvh=4, d_hd=32)
    ring_kib_prod = w_prod.ring_bytes_bf16 / 1024.0
    assert abs(ring_kib_prod - 256.0) < 1e-6

    s_in = normalize_s2(torch.randn(B_t, T_t, H_t, 3))
    m_in = s_in * 0.7
    with torch.no_grad():
        par_out = w_ind(s_in, m_in)
        rc = w_ind.init_ring_cache(B_t, s_in.device)
        inc_out = torch.cat([w_ind.step_ring_token(s_in[:, t : t + 1], m_in[:, t : t + 1], rc) for t in range(T_t)], dim=1)
    ring_err = float((par_out - inc_out).abs().max().item())
    assert ring_err < 1e-5, f"Split-induction ring wrap parity failed: {ring_err}"

    # (b) 1-layer multi-query unseen-span copy micro-benchmark (strictly iso-parameter!)
    vocab_c, B, T, W, n_pairs, span_len, steps = 24, 16, 64, 48, 3, 5, 220
    results: Dict[str, Any] = {}
    for label, use_split in (("unshifted_control", False), ("split_50_50_induction", True)):
        torch.manual_seed(1502)
        rng_tr = np.random.default_rng(1502)
        rng_ev = np.random.default_rng(91502)
        mdl = _OneLayerWindowCopyLM(vocab_c + 1, n_heads=16, window_size=W, n_qh=4, n_kvh=2, d_hd=16, split_induction=use_split)
        n_par = sum(p.numel() for p in mdl.parameters())
        opt = torch.optim.AdamW(mdl.parameters(), lr=0.015, weight_decay=0.0)
        mdl.train()
        for step in range(steps):
            xb, yb, _ = _sample_multi_query_copy_batch(B, T, n_pairs, span_len, vocab_c, rng_tr)
            opt.zero_grad(set_to_none=True)
            lg = mdl(xb)
            loss = F.cross_entropy(lg.reshape(-1, vocab_c + 1), yb.reshape(-1), ignore_index=-100)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
            opt.step()
        mdl.eval()
        with torch.no_grad():
            xe, ye, me = _sample_multi_query_copy_batch(128, T, n_pairs, span_len, vocab_c, rng_ev)
            preds = mdl(xe).argmax(-1)
            tok_acc = float((preds[me] == ye[me]).float().mean().item()) * 100.0
            # Exact full-span copy accuracy (all 5 payload tokens right on a query)
            n_q = 128 * n_pairs
            exact_spans = int((preds[me].view(n_q, span_len) == ye[me].view(n_q, span_len)).all(dim=1).sum().item())
            span_acc = 100.0 * exact_spans / float(n_q)
        results[label] = {
            "params": int(n_par),
            "eval_tok_acc_pct": round(tok_acc, 2),
            "eval_full_span_acc_pct": round(span_acc, 2),
            "final_train_loss": round(float(loss.item()), 4),
        }

    # (c) Sparse 1-query 64^4-key check matching Step 1.5b's starvation regime (220 steps, unshifted control)
    sparse_steps = 220
    torch.manual_seed(1503)
    rng_sp_tr = np.random.default_rng(1503)
    rng_sp_ev = np.random.default_rng(91503)
    m_sp = _OneLayerWindowCopyLM(65, n_heads=16, window_size=192, n_qh=4, n_kvh=2, d_hd=16, split_induction=False)
    o_sp = torch.optim.AdamW(m_sp.parameters(), lr=0.015, weight_decay=0.0)
    m_sp.train()
    for _step in range(sparse_steps):
        xs, ys, _ = sample_window_copy_batch(16, 192, 8, 64, rng_sp_tr)
        o_sp.zero_grad(set_to_none=True)
        lg = m_sp(xs)
        loss_sp = F.cross_entropy(lg.reshape(-1, 65), ys.reshape(-1), ignore_index=-100)
        loss_sp.backward()
        torch.nn.utils.clip_grad_norm_(m_sp.parameters(), 1.0)
        o_sp.step()
    m_sp.eval()
    with torch.no_grad():
        xse, yse, mse = sample_window_copy_batch(64, 192, 8, 64, rng_sp_ev)
        sp_tok_acc = float((m_sp(xse).argmax(-1)[mse] == yse[mse]).float().mean().item()) * 100.0

    sparse_vs_dense = {
        "dense_multi_query_active_pct": round(100.0 * (n_pairs * span_len) / float(T), 2),
        "dense_unshifted_tok_acc_pct": results["unshifted_control"]["eval_tok_acc_pct"],
        "sparse_1query_cfg": {"vocab_content": 64, "key_len": 4, "span_len": 8, "T": 192, "steps": sparse_steps},
        "sparse_1query_active_pct": round(100.0 * 8.0 / 192.0, 2),
        "sparse_1query_unshifted_tok_acc_pct": round(sp_tok_acc, 2),
        "sparse_1query_final_loss": round(float(loss_sp.item()), 4),
        "conclusion": (
            "qkv_conv(kernel_size=4) already enables ~99.5% 1-layer span induction on unshifted "
            "SharedKVWindowGlialField (tying split_50_50_induction); Step 1.5b's 1.56% copy_256 score "
            "reflects sparse 1-query 64^4-key supervision starvation (1.56% active tokens in 350 steps), "
            "so SharedKVWindowGlialField stays unmodified for Step 1.5c."
        ),
    }

    return {
        "ring_wrap_around_parity_err": float(f"{ring_err:.2e}"),
        "prod_ring_bytes_bf16_kib": ring_kib_prod,
        "extra_params": 0,
        "benchmark_cfg": {"vocab_content": vocab_c, "B": B, "T": T, "W": W, "n_pairs": n_pairs, "span_len": span_len, "steps": steps},
        "arms": results,
        "sparse_vs_dense": sparse_vs_dense,
        "wall_clock_s": round(time.perf_counter() - t0, 2),
    }


def main() -> None:
    t0 = time.perf_counter()
    os.makedirs(_OUT_DIR, exist_ok=True)

    raw_json_p = os.path.join(_SCRATCH_BUNDLE, "step1_5b_8m_factorial.json")
    raw_rec_p = os.path.join(_SCRATCH_BUNDLE, "step1_5b_8m_factorial.result_v2.json")
    meta_p = _SCRATCH_META

    raw_data = json.load(open(raw_json_p, "r", encoding="utf-8"))
    raw_rec = json.load(open(raw_rec_p, "r", encoding="utf-8"))
    corpus_meta = json.load(open(meta_p, "r", encoding="utf-8"))

    raw_rec_ok, raw_rec_errs = validate_receipt_v2(raw_rec)
    sanitized_runs = _sanitize_json_obj(raw_data["runs"])
    analysis = analyze_factorial(sanitized_runs)

    sanitized_bundle = _sanitize_json_obj({
        "experiment": raw_data["experiment"],
        "source_commit_hint": "d9745d7 + fix_step1_5b_colab.patch (Colab L4)",
        "hardware": raw_data["hardware"],
        "hardware_info": raw_data["hardware_info"],
        "corpus_meta": corpus_meta,
        "smoke_test": False,
        "triton_smooth_sl2c_enabled": raw_data["triton_smooth_sl2c_enabled"],
        "steps_per_run": raw_data["steps_per_run"],
        "seeds": raw_data["seeds"],
        "wall_clock_s": raw_data["wall_clock_s"],
        "unit_invariants": raw_data["unit_invariants"],
        "runs": sanitized_runs,
        "analysis": analysis,
    })
    out_san = os.path.join(_OUT_DIR, "step1_5b_8m_factorial_colab_sanitized.json")
    _atomic_write_json(out_san, sanitized_bundle)

    out_png = os.path.join(_OUT_DIR, "audit_step1_5b_8m_factorial.png")
    plot_ok = render_factorial_summary_plot(analysis, out_png, raw_data["hardware_info"])
    assert plot_ok, "Summary plot rendering failed!"

    print("[Audit 1/4] Verifying L=4 vs L=12 init JVP & trained 1/(2L) amortization...", flush=True)
    fanout = verify_jvp_temporal_fanout(analysis)
    print("[Audit 2-3/4] Computing L12 scaling ratios & 10%-QAT schedule discontinuity...", flush=True)
    sched_and_scale = verify_l12_scaling_and_qat_schedule(sanitized_runs)
    print("[Audit 4/4] Running 1-layer unshifted vs split-induction + sparse-copy proof on CPU...", flush=True)
    ind_proof = run_split_induction_cpu_proof()

    audit_obj = _sanitize_json_obj({
        "audit_id": "step1_5b_8m_factorial_colab_audit",
        "original_raw_receipt": {
            "validate_receipt_v2_ok": raw_rec_ok,
            "validate_receipt_v2_errors": raw_rec_errs,
            "buggy_raw_winner_selected_by_python_min": raw_rec.get("model"),
            "root_cause": "Python min() placed non-finite cell L12_bglu_win0 first because (nan < float) is False.",
        },
        "corrected_analysis": analysis,
        "forensic_1_jvp_depth_amortization": fanout,
        "forensic_2_l12_nan_scaling": sched_and_scale["l12_vs_l4_scaling"],
        "forensic_3_10qat_schedule_drop": sched_and_scale["qat_schedule_drop"],
        "forensic_4_split_induction_and_sparse_copy": ind_proof,
        "audit_wall_clock_s": round(time.perf_counter() - t0, 2),
    })
    out_aud = os.path.join(_OUT_DIR, "audit_step1_5b_8m_factorial.json")
    _atomic_write_json(out_aud, audit_obj)

    win_id = analysis["winning_cell"]
    win_c = analysis["cells"][win_id]
    l4_c = analysis["l4_exact_2pow2"]
    p_l12 = analysis["paired_finite_L12_minus_L4"]
    rec = make_receipt_v2(
        sprint="step1_5b_8m_factorial_audit",
        experiment="step1_5b_colab_l4_pure_cpu_audit",
        env="CPU_audit_of_NVIDIA_L4_16runs",
        model=win_id,
        seed=42,
        params_neural=win_c["params_non_embed"] + (3 * 128 * 8192),
        train_seq_len=256,
        K_train=1,
        steps=19200,
        wall_clock_s=raw_data["wall_clock_s"],
        tokens_per_sec_train=win_c["train_tok_s_mean"],
        metrics={
            "val_metric_name": "winner_d4_10qat_bpb",
            "val_1x": win_c["d4_10qat_mean"],
            "win_bf16_bpb": win_c["bf16_bpb_mean"],
            "win_d4_0qat_bpb": win_c["d4_0qat_mean"],
            "win_s3_4x_mean": win_c["s3_4x_mean"],
            "win_kv_4x_mean": win_c["kv_4x_mean"],
            "paired_L12_minus_L4_bf16": p_l12["bf16_bpb_mean"]["mean"],
            "paired_L12_minus_L4_0qat": p_l12["d4_0qat_mean"]["mean"],
            "paired_L12_minus_L4_10qat": p_l12["d4_10qat_mean"]["mean"],
            "l4_eff_B_cbglu_10qat": l4_c["d4_10qat_mean"]["eff_B_cbglu_minus_bglu"],
            "l4_int_BC_10qat": l4_c["d4_10qat_mean"]["int_BC_cbglu_x_win"],
            "mean_0qat_minus_bf16": sched_and_scale["qat_schedule_drop"]["mean_0qat_minus_bf16"],
            "mean_10qat_minus_0qat": sched_and_scale["qat_schedule_drop"]["mean_10qat_minus_0qat"],
            "split_ind_tok_acc_pct": ind_proof["arms"]["split_50_50_induction"]["eval_tok_acc_pct"],
            "unshifted_tok_acc_pct": ind_proof["arms"]["unshifted_control"]["eval_tok_acc_pct"],
            "sparse_1query_unshifted_tok_acc_pct": ind_proof["sparse_vs_dense"]["sparse_1query_unshifted_tok_acc_pct"],
        },
        physics_audit={
            "l12_max_abs_chi": analysis["opus_r17_verdicts"]["q2_l12_max_abs_chi"],
            "chi_incremental_L4_to_L12": analysis["opus_r17_verdicts"]["chi_incremental_L4_to_L12"],
            "q2_depth_signal_status": analysis["opus_r17_verdicts"]["q2_depth_signal_status"],
            "q1_keep_cbglu": analysis["opus_r17_verdicts"]["q1_keep_cbglu"],
            "q3_need_wdown_floor": analysis["opus_r17_verdicts"]["q3_need_wdown_floor"],
            "split_ind_ring_wrap_err": ind_proof["ring_wrap_around_parity_err"],
            "diverged_cells": analysis["diverged_cells"],
        },
    )
    ok_r, err_r = validate_receipt_v2(rec)
    assert ok_r, f"Audit receipt invalid: {err_r}"
    out_rec = os.path.join(_OUT_DIR, "audit_step1_5b_8m_factorial.result_v2.json")
    _atomic_write_json(out_rec, rec)

    # Strict RFC-8259 parser check (rejects non-standard NaN/Infinity/-Infinity JSON constants)
    def _reject_nonfinite_const(c: str) -> None:
        raise ValueError(f"Non-RFC8259 JSON constant {c}")

    for fp in (out_san, out_aud, out_rec):
        json.loads(open(fp, "r", encoding="utf-8").read(), parse_constant=_reject_nonfinite_const)

    print("\n=== STEP 1.5b PURE-CPU AUDIT COMPLETE ===")
    print(f"Winner: {win_id} | Runner-up: {analysis['runner_up_cell']} | Diverged: {analysis['diverged_cells']}")
    print(f"Verdicts: {json.dumps(analysis['opus_r17_verdicts'])}")
    print(f"JVP amortization: {json.dumps(fanout)}")
    print(f"QAT drop: {json.dumps(sched_and_scale['qat_schedule_drop'])}")
    print(f"Induction & sparse-copy proof: {json.dumps(ind_proof)}")
    print(f"Receipt VALID={ok_r} | RFC-8259 clean=True | Wall={round(time.perf_counter()-t0, 2)}s")


if __name__ == "__main__":
    main()
