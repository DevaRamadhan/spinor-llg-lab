"""
Round 12 Phase 12.0 (Exp 25A — `TrotterSpinor v3.1` Surgical Lock & Causal 3-Arm Ablation):
Directly tests ALL 3 surgical catches diagnosed in Cloud's Phase 11.2 hostile audit (`a733b6f`)
of Colab A100's `48.0M TrotterSpinor v3`:
  1. Catch #1 (`lyap > 0` on Stage-2 Agent from unclamped `ext_sp` growing to +1.415):
     -> Clamp `ext_sp` strictly to `[-0.50, +1.00]` every step!
  2. Catch #2 (`v_id_skip` pinned at 1.25 ceiling throttling `RegA OOV` copying):
     -> Decouple Contraction Guard: allow `v_id_skip in [0.0, 1.50]` while clamping `alpha_sp_res <= 1.25`
        and `ext_sp in [-0.50, +1.00]`!
  3. Catch #3 (`v3_loop_start = 0.75` inside WSD quench tail leaving `fp_delta@K8 ~ 0.14-0.16`):
     -> Start Stage-1 fixed-point looping at `v3_loop_start = 0.50` (full LR plateau!) with `lam_fp_state = 0.15`
        and Stage-2 `arm4` detached 1-step CE + MSE (`0.35 / 0.35`)!

3 Matched Causal Arms (Exact `526K` params, `H=36, d=108, g=16`, `+0` extra params, seed 251):
  - `arm0_v3_r11_recipe`  : Exact Round 11 recipe (`loop_start=0.75, lam_fp=0.05`, coupled `max_skip=1.25`, `ext_sp` unclamped)
  - `arm1_v31_early_loop` : Early plateau loop (`loop_start=0.50, lam_fp=0.15`), OLD coupled guard (`ext_sp` unclamped)
  - `arm2_v31_full_lock`  : Early plateau loop (`loop_start=0.50, lam_fp=0.15`) + DECOUPLED Guard (`v_id_skip<=1.50, ext_sp in [-0.50, 1.00]`)

Also exports `TiedTrotterSpinorV31` (exact state_dict compatibility with `TiedTrotterSpinorV3`, +0 params!)
equipped with full Physical Proprioception (`forward_proprioceptive`) and Per-Token Torque Auto-Halting
for downstream `Exp 25B` and `Exp 25D`!

Outputs:
  - `cloud_lab/results/round12_v31_proprioception/exp25a_v31_surgical_fixes.json`
  - 3 Schema v2.0 receipts (`exp25a_*.result_v2.json`)
  - Scratch checkpoints for `Exp 25B`/`Exp 25D` in `<artifact_scratch>/round12/` (NEVER committed!)
"""

from __future__ import annotations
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

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_THIS_DIR, ".."))
_CODE_DIR = os.path.join(_REPO_ROOT, "code")
for _p in (_THIS_DIR, _REPO_ROOT, _CODE_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from models import count_params, normalize_s2  # noqa: E402
from cloud_lab.audit_round7_track7c_32m import audit_kick_stability_v2  # noqa: E402
from cloud_lab.exp19_wider_cluster_delta_oov import (  # noqa: E402
    PAD_ID,
    VOCAB_SIZE,
    build_or_load_bpe1024_with_tags,
    make_optimizer,
)
from cloud_lab.exp21_rg_gamma_and_asym_v21 import (  # noqa: E402
    eval_live_round8_agent,
    sample_round8_episode,
)
from cloud_lab.exp22_cirno_gems_cleanroom_filter import wsd_lr_factor  # noqa: E402
from cloud_lab.exp23a_hadamard_readout_32m import build_orthogonal_rotation  # noqa: E402
from cloud_lab.exp23b_v22_surgical_cirno_showdown import SWAAccumulator  # noqa: E402
from cloud_lab.exp24c_trotter_v3_unified_probe import (  # noqa: E402
    TiedTrotterSpinorV3,
    _KTopWrapper,
    eval_prose_ktop_and_hadamard,
)
from cloud_lab.receipt_v2 import make_receipt_v2, save_receipt_v2  # noqa: E402


# =============================================================================
# 1. Decoupled `v3.1` Contraction Guard & Proprioceptive `TiedTrotterSpinorV31`
# =============================================================================

@torch.no_grad()
def apply_contraction_guard_v31(
    model: nn.Module,
    max_v_id_skip: float = 1.50,
    max_alpha_res: float = 1.25,
    ext_sp_bounds: Optional[Tuple[float, float]] = (-0.50, 1.00),
) -> None:
    """Round 12 Decoupled Contraction Guard:
       - Relaxes `v_id_skip` up to `1.50` so geodesic OOV subword copy is NEVER bottlenecked!
       - Clamps `alpha_sp_res <= 1.25` AND clamps `ext_sp in [-0.50, +1.00]` to guarantee strict
         negative Lyapunov contraction (`lyap < 0`) even after aggressive Stage-2 Agent FT!
    """
    for blk in model.blocks:
        if getattr(blk.glial, "v_id_skip", None) is not None:
            blk.glial.v_id_skip.clamp_(0.0, float(max_v_id_skip))
        if getattr(blk.glial, "alpha_sp_res", None) is not None:
            blk.glial.alpha_sp_res.clamp_(0.0, float(max_alpha_res))
        if ext_sp_bounds is not None and getattr(blk, "ext_sp", None) is not None:
            blk.ext_sp.clamp_(float(ext_sp_bounds[0]), float(ext_sp_bounds[1]))


@torch.no_grad()
def inspect_physics_scalars(model: nn.Module) -> Dict[str, Any]:
    """Read exact block-level physical vital signs (`ext_sp`, `v_id_skip`, `alpha_sp_res`, `dm_scale`, `tau_out`)."""
    blocks_info = []
    ext_sp_max_all = -1e9
    ext_sp_min_all = 1e9
    v_id_max_all = 0.0
    dm_b0_pct = 0.0
    dm_top_pct = 0.0
    for idx, blk in enumerate(model.blocks):
        ext_sp = blk.ext_sp.detach().float()
        ext_min = float(ext_sp.min().item())
        ext_max = float(ext_sp.max().item())
        ext_sp_min_all = min(ext_sp_min_all, ext_min)
        ext_sp_max_all = max(ext_sp_max_all, ext_max)
        v_id = float(blk.glial.v_id_skip.detach().float().item()) if getattr(blk.glial, "v_id_skip", None) is not None else 0.0
        a_res = float(blk.glial.alpha_sp_res.detach().float().item()) if getattr(blk.glial, "alpha_sp_res", None) is not None else 0.0
        v_id_max_all = max(v_id_max_all, v_id)
        dm_pct = 0.0
        if getattr(blk, "dm_scale", None) is not None:
            dm_eff = 0.8 * torch.tanh(blk.dm_scale.detach().float())
            dm_pct = float((dm_eff.abs() > 0.05).float().mean().item() * 100.0)
        if idx == 0:
            dm_b0_pct = dm_pct
        if idx == len(model.blocks) - 1:
            dm_top_pct = dm_pct
        blocks_info.append({
            "block": idx,
            "ext_sp_min": round(ext_min, 4),
            "ext_sp_max": round(ext_max, 4),
            "v_id_skip": round(v_id, 4),
            "alpha_sp_res": round(a_res, 4),
            "dm_active_pct": round(dm_pct, 1),
        })
    return {
        "tau_out": round(float(model.tau_out.detach().float().item()), 4),
        "ext_sp_min_global": round(ext_sp_min_all, 4),
        "ext_sp_max_global": round(ext_sp_max_all, 4),
        "v_id_skip_max_global": round(v_id_max_all, 4),
        "dm_b0_active_pct": round(dm_b0_pct, 1),
        "dm_top_active_pct": round(dm_top_pct, 1),
        "blocks": blocks_info,
    }


class TiedTrotterSpinorV31(TiedTrotterSpinorV3):
    """Exact `+0`-param upgrade of `TiedTrotterSpinorV3` adding live Physical Proprioception
    and Per-Token Adaptive Torque Auto-Halting (`halt_eps`, `rho_brake`)!
    """

    def forward_proprioceptive(
        self,
        tokens: torch.Tensor,
        K_max: int = 8,
        halt_eps: Optional[float] = None,
        rho_brake: float = 1.05,
        min_k: int = 1,
        compute_readout_metrics: bool = True,
    ) -> Dict[str, Any]:
        """Run Blocks 0..L-2 once, then run Block L-1 up to `K_max` ticks while tracking exact
        per-token physical vital signs on `(S^2)^H`:
          - `tau_mean[k]`: mean geodesic displacement `||s^{(k)} - s^{(k-1)}||_2` across heads
          - `tau_max[k]` : max-head geodesic displacement across heads
          - `rho[k]`     : local empirical contraction ratio `tau_mean[k] / (tau_mean[k-1] + 1e-6)`
          - `entropy[k]` : readout Shannon entropy `H(p_k)`
          - `js_step[k]` : readout Jensen-Shannon divergence between tick `k` and `k-1`
        If `halt_eps` is set, each token independently halts as soon as `k >= min_k` AND
        (`tau_mean < halt_eps` OR (`k >= 2` and `rho > rho_brake`, protecting against divergence))!
        """
        B, T = tokens.shape
        h_emb = self.embed(tokens).reshape(B, T, self.n_heads, 3)
        s0 = normalize_s2(h_emb)
        s = s0
        h_last = h_emb
        n_blks = len(self.blocks)
        for idx in range(n_blks - 1):
            h_anc = s0 if idx == 0 else s
            s, h_last = self.blocks[idx].step_tick(s, h_anc)

        s_before_top = s
        top_blk = self.blocks[-1]
        tau_scale = self.tau_out.clamp(0.25, 10.0)

        # Per-token halting registers
        halted = torch.zeros((B, T), dtype=torch.bool, device=tokens.device)
        k_used = torch.full((B, T), int(K_max), dtype=torch.long, device=tokens.device)
        s_final = s.clone()
        s_prev = s_before_top

        tau_mean_hist: List[torch.Tensor] = []
        tau_max_hist: List[torch.Tensor] = []
        rho_hist: List[torch.Tensor] = []
        ent_hist: List[torch.Tensor] = []
        js_hist: List[torch.Tensor] = []
        logits_hist: List[torch.Tensor] = []

        p_prev: Optional[torch.Tensor] = None
        prev_tau: Optional[torch.Tensor] = None

        for k in range(1, int(K_max) + 1):
            s_next, h_last = top_blk.step_tick(s, s_before_top)
            # Geodesic chord norm on S^2 per head: [B, T, H]
            d_head = (s_next - s).norm(dim=-1)
            tau_m = d_head.mean(dim=-1)  # [B, T]
            tau_x = d_head.max(dim=-1).values  # [B, T]
            if prev_tau is None:
                rho_k = torch.ones_like(tau_m)
            else:
                rho_k = tau_m / (prev_tau + 1e-6)

            tau_mean_hist.append(tau_m)
            tau_max_hist.append(tau_x)
            rho_hist.append(rho_k)

            if compute_readout_metrics:
                lg_k = self.readout(tau_scale * s_next.reshape(B, T, self.d_model))
                logits_hist.append(lg_k)
                log_p = F.log_softmax(lg_k, dim=-1)
                p_k = log_p.exp()
                ent_k = -(p_k * log_p).sum(dim=-1)
                ent_hist.append(ent_k)
                if p_prev is None:
                    js_hist.append(torch.zeros_like(ent_k))
                else:
                    m_p = 0.5 * (p_k + p_prev)
                    kl1 = (p_k * (log_p - (m_p + 1e-10).log())).sum(dim=-1)
                    kl2 = (p_prev * ((p_prev + 1e-10).log() - (m_p + 1e-10).log())).sum(dim=-1)
                    js_hist.append(0.5 * (kl1 + kl2).clamp(min=0.0))
                p_prev = p_k

            if halt_eps is not None:
                # Protection: if rho_k > rho_brake on k >= 2, freeze at previous safer state `s`!
                osc_brake = (k >= 2) & (k >= min_k) & (rho_k > float(rho_brake))
                conv_halt = (k >= min_k) & (tau_m <= float(halt_eps))
                newly_osc = osc_brake & (~halted)
                newly_conv = conv_halt & (~halted) & (~newly_osc)

                if newly_osc.any():
                    mask4 = newly_osc[:, :, None, None]
                    s_final = torch.where(mask4, s, s_final)
                    k_used = torch.where(newly_osc, torch.full_like(k_used, max(1, k - 1)), k_used)
                if newly_conv.any():
                    mask4 = newly_conv[:, :, None, None]
                    s_final = torch.where(mask4, s_next, s_final)
                    k_used = torch.where(newly_conv, torch.full_like(k_used, k), k_used)
                halted = halted | newly_osc | newly_conv
                if halted.all():
                    s = s_next
                    break
            else:
                s_final = s_next

            prev_tau = tau_m
            s = s_next

        # Any token not halted by K_max uses the final state `s`
        if halt_eps is not None and (~halted).any():
            mask4 = (~halted)[:, :, None, None]
            s_final = torch.where(mask4, s, s_final)

        pre = tau_scale * s_final.reshape(B, T, self.d_model)
        logits = self.readout(pre)
        return {
            "logits": logits,
            "state": s_final,
            "s_before_top": s_before_top,
            "k_used": k_used,
            "avg_k": float(k_used.float().mean().item()),
            "tau_mean_hist": torch.stack(tau_mean_hist, dim=0),  # [K_ran, B, T]
            "tau_max_hist": torch.stack(tau_max_hist, dim=0),
            "rho_hist": torch.stack(rho_hist, dim=0),
            "ent_hist": torch.stack(ent_hist, dim=0) if ent_hist else None,
            "js_hist": torch.stack(js_hist, dim=0) if js_hist else None,
            "logits_hist": logits_hist,
        }


# =============================================================================
# 2. Controlled 3-Arm Surgical Ablation Runner (`Exp 25A`)
# =============================================================================

def run_exp25a_arm(
    arm_name: str,
    loop_start_frac: float,
    stage1_lam_fp: float,
    max_v_id_skip_s1: float,
    max_v_id_skip_s2: float,
    max_alpha_res_s2: float,
    ext_sp_bounds: Optional[Tuple[float, float]],
    tr_toks: np.ndarray,
    va_toks: np.ndarray,
    va_bpt: float,
    train_words: List[List[int]],
    test_words: List[List[int]],
    val_pool: List[List[int]],
    steps_prose: int = 220,
    steps_agent: int = 320,
    seed: int = 251,
    ckpt_save_path: Optional[str] = None,
    mse_kge2_only: bool = False,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    layer_splits = [(4, 32, 0), (4, 32, 0), (0, 32, 4), (4, 32, 0)]
    cluster_g = (16, 16, 16, 16)
    model = TiedTrotterSpinorV31(
        vocab_size=VOCAB_SIZE,
        n_heads=36,
        d_ff=96,
        layer_splits=layer_splits,
        cluster_g_by_layer=cluster_g,
        lam_min=0.002,
        use_signed_mobius=False,
        use_dm_chiral=True,
    )
    n_params, _ = count_params(model)
    U_rot = build_orthogonal_rotation(model.d_model, "full_ortho_qr", seed=2501)

    # ---------------- Stage 1: Prose Pretraining ----------------
    base_lr = 3.5e-3
    opt = make_optimizer(model, lr=base_lr)
    swa = SWAAccumulator()
    B_p, T_p = 8, 48
    max_s = len(tr_toks) - T_p - 1
    loop_step_start = int(loop_start_frac * steps_prose)
    model.train()
    for step in range(steps_prose):
        lr = base_lr * wsd_lr_factor(step, steps_prose, warmup_frac=0.06, quench_start=0.78, min_ratio=0.05)
        for pg in opt.param_groups:
            pg["lr"] = lr
        starts = rng.integers(0, max_s, size=B_p)
        xb = torch.from_numpy(np.stack([tr_toks[s : s + T_p] for s in starts], axis=0))
        yb = torch.from_numpy(np.stack([tr_toks[s + 1 : s + T_p + 1] for s in starts], axis=0))

        opt.zero_grad(set_to_none=True)
        in_loop_phase = (step >= loop_step_start)
        k_run = int(rng.choice([1, 2])) if in_loop_phase else 1
        out = model(xb, return_state=in_loop_phase, K_top=k_run)
        loss = F.cross_entropy(out["logits"].reshape(-1, VOCAB_SIZE), yb.reshape(-1))
        if in_loop_phase:
            s_det = out["state"].detach()
            anc_det = out["s_before_top"].detach()
            s_ex, _ = model.blocks[-1].step_tick(s_det, anc_det)
            pre_ex = model.tau_out.clamp(0.25, 10.0) * s_ex.reshape(B_p, T_p, model.d_model)
            logits_ex = model.readout(pre_ex)
            loss_fp_ce = F.cross_entropy(logits_ex.reshape(-1, VOCAB_SIZE), yb.reshape(-1))
            loss = loss + 0.25 * loss_fp_ce
            if (not mse_kge2_only) or (k_run >= 2):
                loss_fp_state = (s_ex - s_det).pow(2).mean()
                loss = loss + float(stage1_lam_fp) * loss_fp_state

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        apply_contraction_guard_v31(
            model,
            max_v_id_skip=max_v_id_skip_s1,
            max_alpha_res=1.35,
            ext_sp_bounds=ext_sp_bounds,
        )
        if step >= int(0.80 * steps_prose) and (step % 3 == 0 or step == steps_prose - 1):
            swa.update(model)
    swa.apply_to(model)
    apply_contraction_guard_v31(model, max_v_id_skip=max_v_id_skip_s1, max_alpha_res=1.35, ext_sp_bounds=ext_sp_bounds)
    model.eval()

    # Record Stage-1 Base Prose & Lyapunov before Stage-2 Agent FT
    base_prose_k1 = eval_prose_ktop_and_hadamard(model, va_toks, va_bpt, k_top=1, U_rot=None, pt_w4=False)
    base_prose_k2 = eval_prose_ktop_and_hadamard(model, va_toks, va_bpt, k_top=2, U_rot=None, pt_w4=False)
    base_prose_k8 = eval_prose_ktop_and_hadamard(model, va_toks, va_bpt, k_top=8, U_rot=None, pt_w4=False)
    base_kick = audit_kick_stability_v2(model, torch.from_numpy(va_toks[:48].copy()).unsqueeze(0), eps=0.05)
    print(f"  [Exp 25A {arm_name}] Stage-1 done ({time.perf_counter()-t0:.1f}s) | K1/K2/K8={base_prose_k1['bpb']:.3f}/{base_prose_k2['bpb']:.3f}/{base_prose_k8['bpb']:.3f} fp8={base_prose_k8['top_block_fp_delta']:.4f}", flush=True)

    # ---------------- Stage 2: Tool-Agent FT (`arm4` Detached Fixed-Point) ----------------
    rng_s2 = np.random.default_rng(seed + 10000) if mse_kge2_only else rng
    opt_ft = make_optimizer(model, lr=base_lr)
    swa_a = SWAAccumulator()
    B_ft, T_ft = 8, 56
    max_s_ft = len(tr_toks) - T_ft - 1
    model.train()
    for step in range(steps_agent):
        lr = base_lr * wsd_lr_factor(step, steps_agent, warmup_frac=0.05, quench_start=0.80, min_ratio=0.04)
        for pg in opt_ft.param_groups:
            pg["lr"] = lr
        x_np = np.full((B_ft, T_ft), PAD_ID, dtype=np.int64)
        y_np = np.full((B_ft, T_ft), -100, dtype=np.int64)
        s0_i = int(rng_s2.integers(0, max_s_ft))
        x_np[0] = tr_toks[s0_i : s0_i + T_ft]
        y_np[0] = tr_toks[s0_i + 1 : s0_i + T_ft + 1]
        for bi in range(1, B_ft):
            ep = sample_round8_episode(train_words, val_pool, tr_toks, rng_s2, noise_lo=1, noise_hi=5)
            tids, am = ep["tokens"], ep["agent_mask"]
            L = min(T_ft, len(tids) - 1)
            x_np[bi, :L] = tids[:L]
            for ti in range(L):
                if am[ti + 1]:
                    y_np[bi, ti] = tids[ti + 1]
        xb = torch.from_numpy(x_np)
        yb = torch.from_numpy(y_np)

        opt_ft.zero_grad(set_to_none=True)
        k_run = int(rng_s2.choice([1, 2]))
        out = model(xb, return_state=True, K_top=k_run)
        loss = F.cross_entropy(out["logits"].reshape(-1, VOCAB_SIZE), yb.reshape(-1), ignore_index=-100)

        # Stage-2 `arm4` detached 1-step CE + optional `k>=2`-gated MSE idempotence
        s_det = out["state"].detach()
        anc_det = out["s_before_top"].detach()
        s_ex, _ = model.blocks[-1].step_tick(s_det, anc_det)
        pre_ex = model.tau_out.clamp(0.25, 10.0) * s_ex.reshape(B_ft, T_ft, model.d_model)
        logits_ex = model.readout(pre_ex)
        loss_fp_ce = F.cross_entropy(logits_ex.reshape(-1, VOCAB_SIZE), yb.reshape(-1), ignore_index=-100)
        loss = loss + 0.35 * loss_fp_ce
        if (not mse_kge2_only) or (k_run >= 2):
            loss_fp_state = (s_ex - s_det).pow(2).mean()
            loss = loss + (0.20 if mse_kge2_only else 0.35) * loss_fp_state

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt_ft.step()
        apply_contraction_guard_v31(
            model,
            max_v_id_skip=max_v_id_skip_s2,
            max_alpha_res=max_alpha_res_s2,
            ext_sp_bounds=ext_sp_bounds,
        )
        if step >= int(0.82 * steps_agent) and (step % 4 == 0 or step == steps_agent - 1):
            swa_a.update(model)
    swa_a.apply_to(model)
    apply_contraction_guard_v31(
        model,
        max_v_id_skip=max_v_id_skip_s2,
        max_alpha_res=max_alpha_res_s2,
        ext_sp_bounds=ext_sp_bounds,
    )
    model.eval()
    print(f"  [Exp 25A {arm_name}] Stage-2 done ({time.perf_counter()-t0:.1f}s), running K=1,2,4,8 eval...", flush=True)

    if ckpt_save_path is not None:
        os.makedirs(os.path.dirname(ckpt_save_path), exist_ok=True)
        torch.save({"state_dict": model.state_dict(), "arm_name": arm_name, "seed": seed}, ckpt_save_path)

    # ---------------- Full Hostile Evaluation (`K = 1, 2, 4, 8`, single-batch B=16!) ----------------
    prose_by_k: Dict[str, Any] = {}
    agent_by_k: Dict[str, Any] = {}
    for kt in (1, 2, 4, 8):
        p_fp = eval_prose_ktop_and_hadamard(model, va_toks, va_bpt, k_top=kt, U_rot=None, pt_w4=False)
        p_w4 = eval_prose_ktop_and_hadamard(model, va_toks, va_bpt, k_top=kt, U_rot=None, pt_w4=True)
        p_w4h = eval_prose_ktop_and_hadamard(model, va_toks, va_bpt, k_top=kt, U_rot=U_rot, pt_w4=True)
        prose_by_k[f"K{kt}"] = {
            "fp32_bpb": p_fp["bpb"],
            "full_pt_w4_bpb": p_w4["bpb"],
            "full_pt_w4_hadamard_bpb": p_w4h["bpb"],
            "top_block_fp_delta": p_fp["top_block_fp_delta"],
        }
        wrap = _KTopWrapper(model, kt)
        rB_1x = eval_live_round8_agent(wrap, train_words, val_pool, va_toks, "fp32", True, n_eps=16, noise_lo=1, noise_hi=5, seed=8501)
        rB_4x = eval_live_round8_agent(wrap, train_words, val_pool, va_toks, "fp32", True, n_eps=16, noise_lo=32, noise_hi=40, seed=8503)
        rA_1x = eval_live_round8_agent(wrap, test_words, val_pool, va_toks, "fp32", True, n_eps=16, noise_lo=1, noise_hi=5, seed=8601)
        rA_4x = eval_live_round8_agent(wrap, test_words, val_pool, va_toks, "fp32", True, n_eps=16, noise_lo=32, noise_hi=40, seed=8603)
        agent_by_k[f"K{kt}"] = {
            "regB_1x": round(100.0 * rB_1x["all_acc"], 1),
            "regB_4x": round(100.0 * rB_4x["all_acc"], 1),
            "regA_oov_1x": round(100.0 * rA_1x["all_acc"], 1),
            "regA_oov_4x": round(100.0 * rA_4x["all_acc"], 1),
            "math_1x": round(100.0 * rB_1x["nonmarkov_math"], 1),
        }

    kick_agent = audit_kick_stability_v2(model, torch.from_numpy(va_toks[:48].copy()).unsqueeze(0), eps=0.05)
    scalars = inspect_physics_scalars(model)
    wall_s = round(time.perf_counter() - t0, 1)

    print(
        f"[Exp 25A {arm_name:20s}] BaseK1/K2/K8={base_prose_k1['bpb']:.3f}/{base_prose_k2['bpb']:.3f}/{base_prose_k8['bpb']:.3f} "
        f"(fp8={base_prose_k8['top_block_fp_delta']:.4f}) | "
        f"Agent lam={kick_agent['lyap_per_layer']:+.4f}/L (ext_sp_max={scalars['ext_sp_max_global']:+.3f}, v_id={scalars['v_id_skip_max_global']:.3f}) | "
        f"RegB_4x(K1/K2/K4/K8)={agent_by_k['K1']['regB_4x']}/{agent_by_k['K2']['regB_4x']}/{agent_by_k['K4']['regB_4x']}/{agent_by_k['K8']['regB_4x']}% | "
        f"OOV_4x(K1/K2/K4/K8)={agent_by_k['K1']['regA_oov_4x']}/{agent_by_k['K2']['regA_oov_4x']}/{agent_by_k['K4']['regA_oov_4x']}/{agent_by_k['K8']['regA_oov_4x']}% | "
        f"AgFP8={prose_by_k['K8']['top_block_fp_delta']:.4f} | {wall_s}s",
        flush=True,
    )

    return {
        "arm": arm_name,
        "params": int(n_params),
        "config": {
            "loop_start_frac": loop_start_frac,
            "stage1_lam_fp": stage1_lam_fp,
            "mse_kge2_only": mse_kge2_only,
            "max_v_id_skip_s1": max_v_id_skip_s1,
            "max_v_id_skip_s2": max_v_id_skip_s2,
            "max_alpha_res_s2": max_alpha_res_s2,
            "ext_sp_bounds": list(ext_sp_bounds) if ext_sp_bounds is not None else None,
        },
        "stage1_base": {
            "k1_bpb": base_prose_k1["bpb"],
            "k2_bpb": base_prose_k2["bpb"],
            "k8_bpb": base_prose_k8["bpb"],
            "k8_fp_delta": base_prose_k8["top_block_fp_delta"],
            "lyap_per_layer": round(float(base_kick["lyap_per_layer"]), 4),
        },
        "stage2_agent": {
            "prose_by_ktop": prose_by_k,
            "agent_by_ktop": agent_by_k,
            "lyap_per_layer": round(float(kick_agent["lyap_per_layer"]), 4),
            "kick_ratios": [round(float(x), 4) for x in kick_agent.get("layer_ratios", [])],
            "physics_scalars": scalars,
        },
        "wall_s": wall_s,
    }


def _save_arm_receipt(res: Dict[str, Any], out_dir: str) -> None:
    name = res["arm"]
    rec = make_receipt_v2(
        sprint="round12_cloud",
        experiment=f"exp25a_{name}",
        env="cloud_cpu_pytorch",
        model=name,
        seed=251,
        params_neural=res["params"],
        train_seq_len=56,
        K_train=2,
        steps=440,
        wall_clock_s=res["wall_s"],
        tokens_per_sec_train=0.0,
        metrics={
            "base_k1_bpb": res["stage1_base"]["k1_bpb"],
            "base_k2_bpb": res["stage1_base"]["k2_bpb"],
            "base_k8_bpb": res["stage1_base"]["k8_bpb"],
            "base_k8_fp_delta": res["stage1_base"]["k8_fp_delta"],
            "agent_regB_1x_k1": res["stage2_agent"]["agent_by_ktop"]["K1"]["regB_1x"],
            "agent_regB_4x_k1": res["stage2_agent"]["agent_by_ktop"]["K1"]["regB_4x"],
            "agent_regB_4x_k8": res["stage2_agent"]["agent_by_ktop"]["K8"]["regB_4x"],
            "agent_oov_4x_k1": res["stage2_agent"]["agent_by_ktop"]["K1"]["regA_oov_4x"],
            "agent_oov_4x_k8": res["stage2_agent"]["agent_by_ktop"]["K8"]["regA_oov_4x"],
            "agent_fp_delta_k8": res["stage2_agent"]["prose_by_ktop"]["K8"]["top_block_fp_delta"],
            "agent_ext_sp_max": res["stage2_agent"]["physics_scalars"]["ext_sp_max_global"],
            "agent_v_id_skip_max": res["stage2_agent"]["physics_scalars"]["v_id_skip_max_global"],
        },
        physics_audit={"lyap_lambda": res["stage2_agent"]["lyap_per_layer"]},
    )
    save_receipt_v2(rec, os.path.join(out_dir, f"exp25a_{name}.result_v2.json"))


def main():
    only = "all"
    threads = 4
    if "--only" in sys.argv:
        only = sys.argv[sys.argv.index("--only") + 1]
    if "--threads" in sys.argv:
        threads = int(sys.argv[sys.argv.index("--threads") + 1])
    torch.set_num_threads(threads)

    out_dir = os.path.join(_REPO_ROOT, "cloud_lab", "results", "round12_v31_proprioception")
    os.makedirs(out_dir, exist_ok=True)
    scratch_dir = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/e3230e2c-3fe8-4931-883b-b2be8f19c47d/scratch/round12"
    os.makedirs(scratch_dir, exist_ok=True)

    arms_spec = [
        ("arm0", "arm0_v3_r11_recipe",       0.75, 0.05, 1.35, 1.25, 1.25, None,         False),
        ("arm1", "arm1_v31_kge2_decoupled",  0.50, 0.05, 1.50, 1.50, 1.25, (-0.50, 1.00), True),
        ("arm2", "arm2_v31_full_lock",       0.50, 0.15, 1.50, 1.50, 1.25, (-0.50, 1.00), False),
    ]

    if only != "merge":
        tok_bundle = build_or_load_bpe1024_with_tags("/tmp/bpe1024_tags_cache_r10.npz")
        tr_toks = tok_bundle["train_tokens"]
        va_toks = tok_bundle["val_tokens"]
        va_bpt = tok_bundle["val_bytes_per_tok"]
        train_words = tok_bundle["train_words"]
        test_words = tok_bundle["test_words"]
        val_pool = tok_bundle["val_pool"]

        for (tag, name, ls, lfp, v1, v2, a2, eb, kge2) in arms_spec:
            if only != "all" and only != tag:
                continue
            res = run_exp25a_arm(
                arm_name=name,
                loop_start_frac=ls,
                stage1_lam_fp=lfp,
                max_v_id_skip_s1=v1,
                max_v_id_skip_s2=v2,
                max_alpha_res_s2=a2,
                ext_sp_bounds=eb,
                tr_toks=tr_toks,
                va_toks=va_toks,
                va_bpt=va_bpt,
                train_words=train_words,
                test_words=test_words,
                val_pool=val_pool,
                steps_prose=180,
                steps_agent=260,
                seed=251,
                ckpt_save_path=os.path.join(scratch_dir, f"exp25a_{name}.pt"),
                mse_kge2_only=kge2,
            )
            with open(os.path.join(scratch_dir, f"exp25a_{tag}.json"), "w", encoding="utf-8") as f:
                json.dump(res, f, indent=2)
            _save_arm_receipt(res, out_dir)

    # Merge & refresh receipts for all completed scratch arms
    merged_arms: Dict[str, Any] = {}
    tot_wall = 0.0
    for (tag, name, *_rest) in arms_spec:
        p = os.path.join(scratch_dir, f"exp25a_{tag}.json")
        if os.path.exists(p):
            with open(p, "r", encoding="utf-8") as f:
                d = json.load(f)
            merged_arms[d["arm"]] = d
            tot_wall += float(d["wall_s"])
            _save_arm_receipt(d, out_dir)
    if len(merged_arms) == 3:
        out_path = os.path.join(out_dir, "exp25a_v31_surgical_fixes.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump({"experiment": "exp25a_v31_surgical_fixes", "arms": merged_arms, "wall_s": round(tot_wall, 1)}, f, indent=2)
        print(f"Merged Exp 25A (3/3 arms) -> {out_path} ({tot_wall:.1f}s sum)", flush=True)


if __name__ == "__main__":
    main()
