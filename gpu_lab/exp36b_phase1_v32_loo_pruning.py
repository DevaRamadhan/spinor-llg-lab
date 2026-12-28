"""
Round 15 (`Exp 36B` Phase 1) — Ruthless Leave-One-Out (LOO) Pruning of Locked `Spinor v3.2`
=============================================================================================
Starts from locked `C0` (`SpinorC3aV32GPU`, `H=96, L=4`, `5.16M` params) and runs 8 arms
across 3 independent seeds (`42, 43, 44`) under identical 3-domain (`Wiki + Python 3.12 + SymPy Math`)
step/token budgets, `V32HybridMuonAdamW`, `4x OOD S_3`, `4x OOD KV`, 4-domain `Dual-Lyapunov`,
and Per-Channel `Dual-Shell D_4` (`per_channel=True`, plus Per-Tensor check for `-doublehad32`):

  1. `C0`           : Full locked `v3.2` baseline
  2. `-dm_chiral`   : Remove DM cross-product (`dm_scale = 0`)
  3. `-tripartite`  : Remove astrocyte/microglia EMA (`0.30/0.04` -> `e_tri = 0`, `g = 1`)
  4. `-aberration`  : Remove Einstein aberration (`beta_max = 0.0`)
  5. `-eq7_purity`  : Fix `p === 1.0`, pure unit sphere `(S^2)^H`
  6. `-lyap_hinge`  : Remove `--hinge-weight 1.50` contraction penalty (`hinge_weight = 0.0`)
  7. `-doublehad32` : Identity readout on `Dual-D_4` eval (exact paired eval on `C0` checkpoints!)
  8. `-loxo_ewald`  : Replace Loxo-Ewald rotation with plain scalar Ewald decay (`triton_ewald_scan`)

Reports `mean +/- std` across 3 seeds and flags for deletion any component whose removal
does NOT hurt by `> 2*sigma`!

Outputs (strictly inside `results/gpu/round15_v4_local/`):
  - `results/gpu/round15_v4_local/exp36b_phase1_v32_loo_pruning.json`
  - `results/gpu/round15_v4_local/exp36b_phase1_v32_loo_pruning.result_v2.json`
"""

from __future__ import annotations
import argparse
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

from models import bound_field_so3, count_params, normalize_s2  # noqa: E402
from cloud_lab.audit_round6_bpe32m import PureByteLevelBPE  # noqa: E402
from cloud_lab.colab.run_round11_48m_v3_colab import SWAAccumulator, wsd_lr_factor  # noqa: E402
from cloud_lab.exp25a_v31_surgical_fixes import apply_contraction_guard_v31  # noqa: E402
from cloud_lab.exp26a_loxo_rel_so3_filter import sample_kv_recall_batch, sample_s3_batch  # noqa: E402
from cloud_lab.receipt_v2 import make_receipt_v2, save_receipt_v2, validate_receipt_v2  # noqa: E402
from gpu_lab.exp28_round14_track14c_c3a_gate import (  # noqa: E402
    V32HybridMuonAdamW,
    audit_dual_lyap_all4_domains,
    audit_purity_quantiles,
    compute_diff_perturbed_s0_lyap,
    forward_c3a_proprioceptive_autohalt,
)
from gpu_lab.exp32_fullprec_quantum_tiebreaker import (  # noqa: E402
    _val_windows,
    build_or_load_local_multidomain_corpus,
    eval_3domain_suite,
)
from gpu_lab.kernels.triton_c3a_llb_zeeman import (  # noqa: E402
    triton_c3a_llb_zeeman_tick,
    triton_dm_tripartite_ema,
    triton_loxo_ewald_scan,
)
from gpu_lab.kernels.triton_dual_d4_gemv import convert_v22_to_dual_d4  # noqa: E402
from gpu_lab.kernels.triton_spinor_ops import (  # noqa: E402
    triton_bounded_exchange,
    triton_cluster_delta_scan,
    triton_ewald_scan,
)
from gpu_lab.kernels.triton_wy_prefill import (  # noqa: E402
    triton_wy_cluster_delta_prefill,
    triton_wy_cluster_delta_train,
)
from gpu_lab.models_c3a_v32 import SpinorC3aV32GPU  # noqa: E402


class SpinorV32LOOArm(SpinorC3aV32GPU):
    """Exact locked `SpinorC3aV32GPU` with clean surgical single-component leave-one-out switches."""

    def __init__(
        self,
        vocab_size: int = 8192,
        n_heads: int = 96,
        n_layers: int = 4,
        cluster_g: int = 16,
        d_k: int = 64,
        base_n_heads: int = 48,
        use_dm: bool = True,
        use_tripartite: bool = True,
        use_aberration: bool = True,
        use_purity: bool = True,
        use_loxo_ewald: bool = True,
    ):
        super().__init__(
            vocab_size=vocab_size,
            n_heads=n_heads,
            n_layers=n_layers,
            cluster_g=cluster_g,
            d_k=d_k,
            base_n_heads=base_n_heads,
            mup_mode="unclamped_mup",
            beta_max=0.84 if use_aberration else 0.0,
            use_fused_c3a=True,
            use_triton=True,
        )
        self.use_dm = bool(use_dm)
        self.use_tripartite = bool(use_tripartite)
        self.use_aberration = bool(use_aberration)
        self.use_purity = bool(use_purity)
        self.use_loxo_ewald = bool(use_loxo_ewald)

        # Cleanly remove pruned module parameters so param counts & AdamW/Muon state reflect exact ablation
        for blk in self.blocks:
            if not self.use_loxo_ewald:
                blk.glial.ewald_omega0 = None
            if not self.use_dm:
                blk.dm_scale.requires_grad_(False)
                with torch.no_grad():
                    blk.dm_scale.zero_()
            if not self.use_tripartite:
                for nm in ("tri_th_sp", "tri_rk_sp", "tri_th_loc", "tri_rk_loc"):
                    getattr(blk, nm).requires_grad_(False)
            if not self.use_aberration:
                for nm in ("raw_rap_sp", "raw_rap_loc"):
                    getattr(blk, nm).requires_grad_(False)
            if not self.use_purity:
                for nm in ("llb_g1_sp", "llb_gp_sp", "llb_g1_loc", "llb_gp_loc"):
                    getattr(blk, nm).requires_grad_(False)

    def _step_block_c3a(self, blk, s, p, m_in, h_anc, s0_bnd):
        B, T, H, _ = s.shape
        sf = s.float()
        pf = p.float() if self.use_purity else torch.ones((B, T, H, 1), device=s.device, dtype=torch.float32)
        m_eff = m_in if self.use_purity else sf.to(m_in.dtype)

        a_sp = self._glial_forward_c3a(blk.glial, sf, m_eff)
        with torch.amp.autocast(device_type=s.device.type, enabled=False):
            if self.use_dm or self.use_tripartite:
                dm_sc = blk.dm_scale.float() if self.use_dm else torch.zeros_like(blk.dm_scale.float())
                a_dm, e_tri_raw = triton_dm_tripartite_ema(sf, a_sp.float(), dm_sc, eta_f=0.30, eta_s=0.04)
                e_tri = e_tri_raw if self.use_tripartite else torch.zeros_like(e_tri_raw)
            else:
                a_dm = a_sp.float()
                e_tri = torch.zeros((B, T, H), device=s.device, dtype=torch.float32)

            s_half, p_half, m_half = triton_c3a_llb_zeeman_tick(
                sf, pf, a_dm, e_tri, h_anc.float(), s0_bnd.float(),
                blk.ext_sp.float(), blk.raw_alpha_sp.float(), blk.raw_zeta_sp.float(), blk.raw_rap_sp.float(),
                blk.tri_th_sp.float(), blk.tri_rk_sp.float(), blk.llb_g1_sp.float(), blk.llb_gp_sp.float(),
                dt=float(blk.dt), h_max=float(blk.h_max), beta_max=float(self.beta_max),
            )
            if not self.use_purity:
                p_half = torch.ones_like(p_half)
                m_half = s_half

        ug = blk.in_fuse(m_half.reshape(B, T, 3 * H).to(a_sp.dtype))
        nl = triton_bounded_exchange(ug)
        h_nl = blk.out_field(nl).reshape(B, T, H, 3).float()

        with torch.amp.autocast(device_type=s.device.type, enabled=False):
            s_out, p_out, m_out = triton_c3a_llb_zeeman_tick(
                s_half, p_half, h_nl, e_tri, s_half, s0_bnd.float(),
                blk.ext_loc.float(), blk.raw_alpha_loc.float(), blk.raw_zeta_loc.float(), blk.raw_rap_loc.float(),
                blk.tri_th_loc.float(), blk.tri_rk_loc.float(), blk.llb_g1_loc.float(), blk.llb_gp_loc.float(),
                dt=float(blk.dt), h_max=float(blk.h_max), beta_max=float(self.beta_max),
            )
            if not self.use_purity:
                p_out = torch.ones_like(p_out)
                m_out = s_out
        return s_out, p_out, m_out

    def rollout_states(self, s0, s0_bnd, K_top: int = 1, return_block_purities: bool = False):
        B, T, H, _ = s0.shape
        s = s0
        p = torch.ones((B, T, H, 1), device=s0.device, dtype=torch.float32)
        m = s0
        nL = len(self.blocks)
        kt = max(1, int(K_top))
        p_blocks: List[torch.Tensor] = []
        ticks_s, ticks_m = [], []
        for idx, blk in enumerate(self.blocks):
            h_anc = s0_bnd if idx == 0 else s
            if idx < nL - 1:
                s, p, m = self._step_block_c3a(blk, s, p, m, h_anc, s0_bnd)
                if return_block_purities:
                    p_blocks.append(p.detach())
            else:
                for _k in range(kt):
                    s, p, m = self._step_block_c3a(blk, s, p, m, h_anc, s0_bnd)
                    ticks_s.append(s)
                    ticks_m.append(m)
                if return_block_purities:
                    p_blocks.append(p.detach())
        self._last_ticks_s = ticks_s if (kt >= 2 and torch.is_grad_enabled()) else []
        self._last_ticks_m = ticks_m if (kt >= 2 and torch.is_grad_enabled()) else []
        return s, p, m, p_blocks


ARM_SPECS: List[Tuple[str, str, Dict[str, Any]]] = [
    ("C0", "Full locked Spinor v3.2 baseline", dict(use_dm=True, use_tripartite=True, use_aberration=True, use_purity=True, use_loxo_ewald=True, hinge_w=1.50)),
    ("-dm_chiral", "Remove DM cross-product", dict(use_dm=False, use_tripartite=True, use_aberration=True, use_purity=True, use_loxo_ewald=True, hinge_w=1.50)),
    ("-tripartite", "Remove astrocyte/microglia EMA (0.30/0.04)", dict(use_dm=True, use_tripartite=False, use_aberration=True, use_purity=True, use_loxo_ewald=True, hinge_w=1.50)),
    ("-aberration", "Remove Einstein aberration (beta_max=0.0)", dict(use_dm=True, use_tripartite=True, use_aberration=False, use_purity=True, use_loxo_ewald=True, hinge_w=1.50)),
    ("-eq7_purity", "Fix p === 1.0 (pure unit sphere S^2)", dict(use_dm=True, use_tripartite=True, use_aberration=True, use_purity=False, use_loxo_ewald=True, hinge_w=1.50)),
    ("-lyap_hinge", "Remove --hinge-weight 1.50 penalty", dict(use_dm=True, use_tripartite=True, use_aberration=True, use_purity=True, use_loxo_ewald=True, hinge_w=0.0)),
    ("-loxo_ewald", "Plain scalar Ewald decay (no SO(3) Loxo)", dict(use_dm=True, use_tripartite=True, use_aberration=True, use_purity=True, use_loxo_ewald=False, hinge_w=1.50)),
]


def run_one_arm_seed(
    arm_key: str,
    cfg: Dict[str, Any],
    seed: int,
    tr_ids: np.ndarray,
    val_sets: Dict[str, Tuple[torch.Tensor, torch.Tensor, float]],
    lyap_pool: List[torch.Tensor],
    tok_pure: PureByteLevelBPE,
    device: torch.device,
    steps: int = 600,
    s3_steps: int = 380,
    kv_steps: int = 340,
    wy_mode: str = "wy_train",
) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed + 1000)

    mdl_kw = {k: v for k, v in cfg.items() if k != "hinge_w"}
    hinge_w = float(cfg["hinge_w"])

    mdl = SpinorV32LOOArm(vocab_size=8192, n_heads=96, n_layers=4, cluster_g=16, d_k=64, base_n_heads=48, **mdl_kw).to(device)
    mdl.set_c3a_exec_mode(wy_mode, use_fused_c3a=True)
    n_p_active = sum(p.numel() for p in mdl.parameters() if p.requires_grad)
    n_p_total, _ = count_params(mdl)

    opt = V32HybridMuonAdamW(mdl, base_lr=0.020, muon_lr=0.032, wd=0.05)
    swa = SWAAccumulator()

    B_tr, T_tr = 16, 256  # 4,096 tok/step
    max_s = len(tr_ids) - T_tr - 1

    mdl.train()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for step in range(steps):
        opt.set_lr_factor(wsd_lr_factor(step, steps, warmup_frac=0.08, quench_start=0.75, min_ratio=0.05))
        starts = rng.integers(0, max_s, size=B_tr)
        xb = torch.from_numpy(np.stack([tr_ids[s : s + T_tr].astype(np.int64) for s in starts], axis=0)).to(device)
        yb = torch.from_numpy(np.stack([tr_ids[s + 1 : s + T_tr + 1].astype(np.int64) for s in starts], axis=0)).to(device)
        kt = 2 if (step >= int(0.50 * steps) and (step % 2 == 1)) else 1

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            o = mdl(xb, K_top=kt)
            loss = F.cross_entropy(o["logits"].reshape(-1, 8192), yb.reshape(-1))
            if kt >= 2:
                scale_ro = mdl.tau_out.clamp_min(0.25) / float(mdl.width_mult)
                lg1 = mdl.readout((scale_ro * mdl._last_ticks_m[0].reshape(B_tr, T_tr, mdl.d_model)).to(mdl.readout.weight.dtype))
                loss = loss + 0.25 * F.cross_entropy(lg1.reshape(-1, 8192), yb.reshape(-1)) + 0.05 * (mdl._last_ticks_s[1].float() - mdl._last_ticks_s[0].float().detach()).pow(2).mean()
        loss.backward()

        if hinge_w > 0.0 and step >= 40 and (step % 10 == 0):
            xh = lyap_pool[(step // 10) % len(lyap_pool)]
            ly_p = compute_diff_perturbed_s0_lyap(mdl, xh, eps=0.05)
            h_loss = hinge_w * F.relu(ly_p - (-0.055)).pow(2)
            if h_loss.requires_grad and float(h_loss.item()) > 0.0:
                h_loss.backward()

        torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
        opt.step()
        apply_contraction_guard_v31(mdl, max_v_id_skip=1.50, max_alpha_res=1.25, ext_sp_bounds=(-0.50, 1.00))
        if step >= int(0.82 * steps) and (step % 10 == 0 or step == steps - 1):
            swa.update(mdl)

    torch.cuda.synchronize()
    train_s = round(time.perf_counter() - t0, 2)
    train_tok_s = round((steps * B_tr * T_tr) / train_s, 1)

    swa.apply_to(mdl)
    apply_contraction_guard_v31(mdl, max_v_id_skip=1.50, max_alpha_res=1.25, ext_sp_bounds=(-0.50, 1.00))
    mdl._last_ticks_s = []
    mdl._last_ticks_m = []
    mdl.eval()
    mdl.set_c3a_exec_mode("wy_ieee", use_fused_c3a=True)

    # Evaluate BF16 + Per-Channel Dual-Shell D_4 (`Dual-D_4 PC`)!
    bf16_3d = eval_3domain_suite(mdl, val_sets)
    m_d4_pc, _ = convert_v22_to_dual_d4(mdl, per_channel=True, quant_act=False, use_double_had32_readout=True)
    m_d4_pc = m_d4_pc.to(device).eval()
    d4_pc_3d = eval_3domain_suite(m_d4_pc, val_sets)
    del m_d4_pc

    # Paired `-doublehad32` eval directly on C0 checkpoint (both PC and PT for full forensic clarity!)
    no_had_out: Optional[Dict[str, Any]] = None
    if arm_key == "C0":
        m_d4_pc_nohad, _ = convert_v22_to_dual_d4(mdl, per_channel=True, quant_act=False, use_double_had32_readout=False)
        m_d4_pc_nohad = m_d4_pc_nohad.to(device).eval()
        d4_pc_nohad_3d = eval_3domain_suite(m_d4_pc_nohad, val_sets)
        del m_d4_pc_nohad

        m_d4_pt_had, _ = convert_v22_to_dual_d4(mdl, per_channel=False, quant_act=False, use_double_had32_readout=True)
        m_d4_pt_had = m_d4_pt_had.to(device).eval()
        d4_pt_had_3d = eval_3domain_suite(m_d4_pt_had, val_sets)
        del m_d4_pt_had

        m_d4_pt_nohad, _ = convert_v22_to_dual_d4(mdl, per_channel=False, quant_act=False, use_double_had32_readout=False)
        m_d4_pt_nohad = m_d4_pt_nohad.to(device).eval()
        d4_pt_nohad_3d = eval_3domain_suite(m_d4_pt_nohad, val_sets)
        del m_d4_pt_nohad

        no_had_out = {
            "d4_pc_nohad_3d": d4_pc_nohad_3d,
            "d4_pt_had_mean": d4_pt_had_3d["mean_3dom"]["mean_k1_k2_ah"],
            "d4_pt_nohad_mean": d4_pt_nohad_3d["mean_3dom"]["mean_k1_k2_ah"],
        }

    dual_lyap = audit_dual_lyap_all4_domains(mdl, tok_pure, device, T_slice=64)
    pur = audit_purity_quantiles(mdl, val_sets["wiki"][0][:8])
    del mdl, opt
    torch.cuda.empty_cache()

    # Matched 4x OOD Non-Abelian S_3 (T=16 -> 64) & 4x OOD KV Overwrite (8 -> 32 pairs)
    torch.manual_seed(seed + 540); rng_s3 = np.random.default_rng(seed + 540)
    m_s3 = SpinorV32LOOArm(vocab_size=16, n_heads=32, n_layers=4, cluster_g=8, d_k=16, base_n_heads=32, **mdl_kw).to(device)
    m_s3.set_c3a_exec_mode("seq", use_fused_c3a=True)
    opt_s3 = V32HybridMuonAdamW(m_s3, base_lr=0.018, muon_lr=0.034, wd=0.02)
    m_s3.train()
    for step in range(s3_steps):
        opt_s3.set_lr_factor(wsd_lr_factor(step, s3_steps, warmup_frac=0.08, quench_start=0.75, min_ratio=0.05))
        xb, yb = sample_s3_batch(32, 16, rng_s3); xb, yb = xb.to(device), yb.to(device)
        opt_s3.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss = F.cross_entropy(m_s3(xb, K_top=1)["logits"][:, :, :6].reshape(-1, 6), yb.reshape(-1))
        loss.backward(); torch.nn.utils.clip_grad_norm_(m_s3.parameters(), 1.0); opt_s3.step()
    m_s3.eval(); rng_ev = np.random.default_rng(99000 + seed)
    with torch.no_grad():
        x1, y1 = sample_s3_batch(128, 16, rng_ev); x4, y4 = sample_s3_batch(128, 64, rng_ev)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            s3_1x = round(100.0 * (m_s3(x1.to(device))["logits"][:, :, :6].argmax(-1) == y1.to(device)).float().mean().item(), 2)
            s3_4x = round(100.0 * (m_s3(x4.to(device))["logits"][:, :, :6].argmax(-1) == y4.to(device)).float().mean().item(), 2)
    del m_s3, opt_s3

    torch.manual_seed(seed + 541); rng_kv = np.random.default_rng(seed + 541)
    m_kv = SpinorV32LOOArm(vocab_size=40, n_heads=32, n_layers=4, cluster_g=8, d_k=16, base_n_heads=32, **mdl_kw).to(device)
    m_kv.set_c3a_exec_mode("seq", use_fused_c3a=True)
    opt_kv = V32HybridMuonAdamW(m_kv, base_lr=0.015, muon_lr=0.030, wd=0.02)
    m_kv.train()
    for step in range(kv_steps):
        opt_kv.set_lr_factor(wsd_lr_factor(step, kv_steps, warmup_frac=0.08, quench_start=0.75, min_ratio=0.05))
        xb, yb = sample_kv_recall_batch(32, n_pairs=8, n_keys=16, n_vals=16, rng=rng_kv); xb, yb = xb.to(device), yb.to(device)
        opt_kv.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss = F.cross_entropy(m_kv(xb, K_top=1)["logits"][:, -1, :], yb)
        loss.backward(); torch.nn.utils.clip_grad_norm_(m_kv.parameters(), 1.0); opt_kv.step()
    m_kv.eval(); rng_kev = np.random.default_rng(99100 + seed)
    with torch.no_grad():
        xk1, yk1 = sample_kv_recall_batch(256, n_pairs=8, n_keys=16, n_vals=16, rng=rng_kev)
        xk4, yk4 = sample_kv_recall_batch(256, n_pairs=32, n_keys=16, n_vals=16, rng=rng_kev)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            kv_1x = round(100.0 * (m_kv(xk1.to(device))["logits"][:, -1, :].argmax(-1) == yk1.to(device)).float().mean().item(), 2)
            kv_4x = round(100.0 * (m_kv(xk4.to(device))["logits"][:, -1, :].argmax(-1) == yk4.to(device)).float().mean().item(), 2)
    del m_kv, opt_kv
    torch.cuda.empty_cache()

    bf_m = bf16_3d["mean_3dom"]["mean_k1_k2_ah"]
    d4_m = d4_pc_3d["mean_3dom"]["mean_k1_k2_ah"]
    res = {
        "seed": seed,
        "params_active": int(n_p_active),
        "params_total": int(n_p_total),
        "train_wall_s": train_s,
        "train_tok_s": train_tok_s,
        "bf16_bpb_mean": bf_m,
        "bf16_k1": bf16_3d["mean_3dom"]["K1"],
        "bf16_k2": bf16_3d["mean_3dom"]["K2"],
        "bf16_k8": bf16_3d["mean_3dom"]["K8"],
        "bf16_ah": bf16_3d["mean_3dom"]["AH"],
        "d4_pc_bpb_mean": d4_m,
        "d4_pc_drift": round(d4_m - bf_m, 4),
        "d4_pc_wiki_ah": d4_pc_3d["per_domain"]["wiki"]["AH"],
        "d4_pc_code_ah": d4_pc_3d["per_domain"]["code"]["AH"],
        "d4_pc_math_ah": d4_pc_3d["per_domain"]["math"]["AH"],
        "s3_1x_pct": s3_1x,
        "s3_4x_pct": s3_4x,
        "kv_1x_pct": kv_1x,
        "kv_4x_pct": kv_4x,
        "worst_fixed_lyap": dual_lyap["worst_fixed_s0_eps005"],
        "worst_pert_lyap": dual_lyap["worst_perturbed_s0_eps005"],
        "worst_l1_lyap": dual_lyap["worst_layer1_kick_eps005"],
        "s2_norm_max_err": pur["s2_norm_max_err"],
    }
    if no_had_out is not None:
        res["c0_d4_pt_had_mean"] = no_had_out["d4_pt_had_mean"]
        res["c0_d4_pt_nohad_mean"] = no_had_out["d4_pt_nohad_mean"]
        nh_m = no_had_out["d4_pc_nohad_3d"]["mean_3dom"]["mean_k1_k2_ah"]
        no_had_record = dict(res)
        no_had_record["d4_pc_bpb_mean"] = nh_m
        no_had_record["d4_pc_drift"] = round(nh_m - bf_m, 4)
        no_had_record["d4_pc_wiki_ah"] = no_had_out["d4_pc_nohad_3d"]["per_domain"]["wiki"]["AH"]
        no_had_record["d4_pc_code_ah"] = no_had_out["d4_pc_nohad_3d"]["per_domain"]["code"]["AH"]
        no_had_record["d4_pc_math_ah"] = no_had_out["d4_pc_nohad_3d"]["per_domain"]["math"]["AH"]
        no_had_record["eval_only_from_c0"] = True
    else:
        no_had_record = None

    print(
        f"  [{arm_key:12s} s{seed}] {train_tok_s:7.0f} tok/s | "
        f"BF16={bf_m:.4f} (K8={bf16_3d['mean_3dom']['K8']:.4f}) | "
        f"D4_PC={d4_m:.4f} ({d4_m - bf_m:+.4f}) | "
        f"S3_4x={s3_4x:5.1f}% KV_4x={kv_4x:5.1f}% | "
        f"Lyap={dual_lyap['worst_fixed_s0_eps005']:+.3f}/{dual_lyap['worst_perturbed_s0_eps005']:+.3f}",
        flush=True,
    )
    return res, no_had_record


def summarize_arm(runs: List[Dict[str, Any]], c0_runs: List[Dict[str, Any]], arm_key: str, desc: str) -> Dict[str, Any]:
    metrics = [
        ("bf16_bpb_mean", "lower"),
        ("d4_pc_bpb_mean", "lower"),
        ("d4_pc_drift", "lower"),
        ("bf16_k8", "lower"),
        ("s3_4x_pct", "higher"),
        ("kv_4x_pct", "higher"),
        ("worst_pert_lyap", "lower"),
        ("worst_fixed_lyap", "lower"),
        ("train_tok_s", "higher"),
    ]
    stats: Dict[str, Any] = {"arm": arm_key, "description": desc, "n_seeds": len(runs), "params_active": runs[0]["params_active"]}
    hurt_gt_2sigma: List[str] = []

    for m, direction in metrics:
        vals = np.array([float(r[m]) for r in runs], dtype=np.float64)
        c0_v = np.array([float(r[m]) for r in c0_runs], dtype=np.float64)
        mu, sd = float(vals.mean()), float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
        c0_mu, c0_sd = float(c0_v.mean()), float(c0_v.std(ddof=1)) if len(c0_v) > 1 else 0.0
        diffs = vals - c0_v
        d_mu = float(diffs.mean())
        d_sd_pooled = math.sqrt(sd * sd + c0_sd * c0_sd)
        z_pooled = (d_mu / d_sd_pooled) if d_sd_pooled > 1e-9 else (0.0 if abs(d_mu) < 1e-9 else math.copysign(99.0, d_mu))
        # Hurt sign: positive `hurt_z` means removing this component HURT the model vs C0!
        hurt_z = z_pooled if direction == "lower" else -z_pooled
        if arm_key != "C0" and m in ("bf16_bpb_mean", "d4_pc_bpb_mean", "s3_4x_pct", "kv_4x_pct", "worst_pert_lyap"):
            # Require both > 2*sigma AND practical minimum effect size (avoid flagging 0.0001 floating noise)
            min_eff = {"bf16_bpb_mean": 0.002, "d4_pc_bpb_mean": 0.002, "s3_4x_pct": 1.5, "kv_4x_pct": 1.5, "worst_pert_lyap": 0.015}[m]
            hurt_mag = d_mu if direction == "lower" else -d_mu
            # Special stability gate for worst_pert_lyap: only "hurt" if removing it pushes worst_pert_lyap > 0 or adds > 0.015
            if hurt_z > 2.0 and hurt_mag >= min_eff:
                hurt_gt_2sigma.append(f"{m} (delta={d_mu:+.4f}, z={hurt_z:+.2f})")

        stats[m] = {
            "mean": round(mu, 4),
            "std": round(sd, 4),
            "delta_vs_c0": round(d_mu, 4),
            "z_pooled": round(z_pooled, 2),
            "hurt_z": round(hurt_z, 2),
        }

    if arm_key == "C0":
        verdict = "BASELINE"
    elif hurt_gt_2sigma:
        verdict = "KEEP (>2sigma)"
    else:
        verdict = "FLAG_FOR_DELETION (<2sigma)"
    stats["hurt_metrics_gt_2sigma"] = hurt_gt_2sigma
    stats["verdict"] = verdict
    stats["seed_runs"] = runs
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--s3-steps", type=int, default=380)
    ap.add_argument("--kv-steps", type=int, default=340)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--wy-mode", type=str, default="wy_train")
    ap.add_argument("--cache-dir", type=str, default="/tmp/spinor_r15_v4_multidomain")
    ap.add_argument("--out-dir", type=str, default=os.path.join(_REPO_ROOT, "results", "gpu", "round15_v4_local"))
    args = ap.parse_args()

    t_all = time.perf_counter()
    assert torch.cuda.is_available()
    device = torch.device("cuda")
    os.makedirs(args.out_dir, exist_ok=True)
    jp = os.path.join(args.out_dir, "exp36b_phase1_v32_loo_pruning.json")

    print(f"=== Exp 36B Phase 1: Ruthless LOO Pruning of Locked v3.2 (8 Arms x {len(args.seeds)} Seeds, {args.steps} steps/seed) ===", flush=True)
    tok_path = os.path.join(_REPO_ROOT, "results", "gpu", "round6", "bpe_8192_tokenizer.json")
    tok_pure = PureByteLevelBPE(tok_path)
    meta = build_or_load_local_multidomain_corpus(args.cache_dir, tok_path, seed=14599)

    tr_ids = np.memmap(os.path.join(args.cache_dir, "train_mixed_ids.bin"), dtype=np.uint16, mode="r")
    val_wiki = np.memmap(os.path.join(args.cache_dir, "val_wiki_ids.bin"), dtype=np.uint16, mode="r")
    val_code = np.memmap(os.path.join(args.cache_dir, "val_code_ids.bin"), dtype=np.uint16, mode="r")
    val_math = np.memmap(os.path.join(args.cache_dir, "val_math_ids.bin"), dtype=np.uint16, mode="r")

    val_sets = {
        "wiki": (*_val_windows(val_wiki, device, n_win=16, T_v=256), float(meta["wiki"]["val_bpt"])),
        "code": (*_val_windows(val_code, device, n_win=16, T_v=256), float(meta["code"]["val_bpt"])),
        "math": (*_val_windows(val_math, device, n_win=16, T_v=256), float(meta["math"]["val_bpt"])),
    }
    lyap_pool = [
        torch.tensor(tr_ids[i * 1024 : i * 1024 + 48].astype(np.int64), dtype=torch.long, device=device).unsqueeze(0)
        for i in range(12)
    ]

    raw_runs: Dict[str, List[Dict[str, Any]]] = {}
    no_had_runs: List[Dict[str, Any]] = []
    descs: Dict[str, str] = {k: d for k, d, _ in ARM_SPECS}
    descs["-doublehad32"] = "Identity readout on Dual-D_4 eval (paired on C0 checkpoints)"

    for arm_key, desc, cfg in ARM_SPECS:
        print(f"\n--- Arm `{arm_key}`: {desc} ---", flush=True)
        arm_list = []
        for sd in args.seeds:
            r, nh = run_one_arm_seed(
                arm_key, cfg, sd, tr_ids, val_sets, lyap_pool, tok_pure, device,
                steps=args.steps, s3_steps=args.s3_steps, kv_steps=args.kv_steps, wy_mode=args.wy_mode,
            )
            arm_list.append(r)
            if nh is not None:
                no_had_runs.append(nh)
                print(
                    f"  [-doublehad32 s{sd}] D4_PC={nh['d4_pc_bpb_mean']:.4f} ({nh['d4_pc_drift']:+.4f}) | "
                    f"D4_PT(Had->NoHad)={r['c0_d4_pt_had_mean']:.4f}->{r['c0_d4_pt_nohad_mean']:.4f}",
                    flush=True,
                )
        raw_runs[arm_key] = arm_list
        if arm_key == "C0":
            raw_runs["-doublehad32"] = no_had_runs

        # Crash-safe incremental checkpoint JSON
        partial = {
            "status": "running",
            "completed_arms": list(raw_runs.keys()),
            "raw_runs": raw_runs,
        }
        with open(jp, "w", encoding="utf-8") as f:
            json.dump(partial, f, indent=2)

    arm_order = ["C0", "-dm_chiral", "-tripartite", "-aberration", "-eq7_purity", "-lyap_hinge", "-doublehad32", "-loxo_ewald"]
    summaries = {k: summarize_arm(raw_runs[k], raw_runs["C0"], k, descs[k]) for k in arm_order}
    flagged_delete = [k for k in arm_order if k != "C0" and summaries[k]["verdict"].startswith("FLAG")]
    kept = [k for k in arm_order if k != "C0" and summaries[k]["verdict"].startswith("KEEP")]

    wall_s = round(time.perf_counter() - t_all, 1)
    peak_vram = round(torch.cuda.max_memory_allocated() / (1024.0 ** 2), 1)

    print("\n================ PHASE 36B-1 LOO PRUNING TABLE (3-Seed Mean +/- Std) ================", flush=True)
    print(f"{'Arm':13s} | {'BF16 BPB':15s} | {'Dual-D4 PC':15s} | {'4x S3 %':13s} | {'4x KV %':13s} | {'Worst Pert Lyap':15s} | {'tok/s':8s} | Verdict", flush=True)
    for k in arm_order:
        s = summaries[k]
        print(
            f"{k:13s} | "
            f"{s['bf16_bpb_mean']['mean']:.4f}+/-{s['bf16_bpb_mean']['std']:.4f} | "
            f"{s['d4_pc_bpb_mean']['mean']:.4f}+/-{s['d4_pc_bpb_mean']['std']:.4f} | "
            f"{s['s3_4x_pct']['mean']:5.1f}+/-{s['s3_4x_pct']['std']:4.1f}% | "
            f"{s['kv_4x_pct']['mean']:5.1f}+/-{s['kv_4x_pct']['std']:4.1f}% | "
            f"{s['worst_pert_lyap']['mean']:+.3f}+/-{s['worst_pert_lyap']['std']:.3f}  | "
            f"{s['train_tok_s']['mean']:8.0f} | {s['verdict']}",
            flush=True,
        )
    print(f"FLAGGED FOR DELETION (<2sigma): {flagged_delete}", flush=True)
    print(f"EARNED KEEP (>2sigma):          {kept}", flush=True)

    # Extra Per-Tensor DoubleHad32 paired diagnostic
    pt_had = np.array([r["c0_d4_pt_had_mean"] for r in raw_runs["C0"]])
    pt_nohad = np.array([r["c0_d4_pt_nohad_mean"] for r in raw_runs["C0"]])
    dh_pt_diag = {
        "d4_pt_with_doublehad32": {"mean": round(float(pt_had.mean()), 4), "std": round(float(pt_had.std(ddof=1)), 4)},
        "d4_pt_without_doublehad32": {"mean": round(float(pt_nohad.mean()), 4), "std": round(float(pt_nohad.std(ddof=1)), 4)},
        "delta_nohad_minus_had_pt": round(float((pt_nohad - pt_had).mean()), 4),
    }

    summary = {
        "experiment": "round15_exp36b_phase1_v32_loo_pruning",
        "hardware": f"{torch.cuda.get_device_name(0)} (SM 8.9)",
        "seeds": args.seeds,
        "steps_per_seed": args.steps,
        "tokens_per_seed": int(args.steps * 16 * 256),
        "tokens_per_arm_3seed": int(len(args.seeds) * args.steps * 16 * 256),
        "wy_mode": args.wy_mode,
        "corpus_meta": meta,
        "summaries": summaries,
        "doublehad32_per_tensor_diagnostic": dh_pt_diag,
        "flagged_for_deletion": flagged_delete,
        "kept_gt_2sigma": kept,
        "peak_vram_mb": peak_vram,
        "wall_s": wall_s,
    }
    with open(jp, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    rec = make_receipt_v2(
        sprint="round15_exp36b_v4_local",
        experiment="round15_exp36b_phase1_v32_loo_pruning",
        env="local_pc_rtx4060_sm89_5m_3seed_loo",
        model="spinor_v32_loo_8arms_3seeds",
        seed=int(args.seeds[0]),
        params_neural=summaries["C0"]["params_active"],
        train_seq_len=256,
        K_train=2,
        steps=args.steps,
        wall_clock_s=wall_s,
        tokens_per_sec_train=summaries["C0"]["train_tok_s"]["mean"],
        peak_vram_mb=peak_vram,
        metrics={
            "c0_bf16_bpb_mean": summaries["C0"]["bf16_bpb_mean"]["mean"],
            "c0_d4_pc_bpb_mean": summaries["C0"]["d4_pc_bpb_mean"]["mean"],
            "c0_s3_4x_pct": summaries["C0"]["s3_4x_pct"]["mean"],
            "c0_kv_4x_pct": summaries["C0"]["kv_4x_pct"]["mean"],
            "c0_worst_pert_lyap": summaries["C0"]["worst_pert_lyap"]["mean"],
            **{
                f"delta_d4pc_{k.lstrip('-')}": summaries[k]["d4_pc_bpb_mean"]["delta_vs_c0"]
                for k in arm_order if k != "C0"
            },
            **{
                f"delta_bf16_{k.lstrip('-')}": summaries[k]["bf16_bpb_mean"]["delta_vs_c0"]
                for k in arm_order if k != "C0"
            },
            "n_flagged_for_deletion": len(flagged_delete),
            "n_kept_gt_2sigma": len(kept),
            "doublehad32_pt_delta": dh_pt_diag["delta_nohad_minus_had_pt"],
        },
        physics_audit={
            "flagged_for_deletion": flagged_delete,
            "kept_gt_2sigma": kept,
            "c0_worst_pert_lyap": summaries["C0"]["worst_pert_lyap"]["mean"],
            "no_hinge_worst_pert_lyap": summaries["-lyap_hinge"]["worst_pert_lyap"]["mean"],
            "no_purity_worst_pert_lyap": summaries["-eq7_purity"]["worst_pert_lyap"]["mean"],
        },
        extra={
            "summary_json": "results/gpu/round15_v4_local/exp36b_phase1_v32_loo_pruning.json",
            "seeds": args.seeds,
            "flagged_for_deletion": flagged_delete,
            "kept_gt_2sigma": kept,
        },
    )
    rp = os.path.join(args.out_dir, "exp36b_phase1_v32_loo_pruning.result_v2.json")
    save_receipt_v2(rec, rp)
    ok, errs = validate_receipt_v2(rp)
    assert ok and not errs, f"Phase 36B-1 receipt invalid: {errs}"
    print(f"\n=== [Phase 36B-1 DONE in {wall_s}s] Receipt VALID -> {rp} ===", flush=True)


if __name__ == "__main__":
    main()
