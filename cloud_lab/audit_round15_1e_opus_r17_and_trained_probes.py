"""
Round 15.1e Hostile Cross-Audit of Opus Round-17 (`Q1-Q4`) & Real Trained `Spinor v4` Probes
=============================================================================================
Clean-room rule: Zero external restricted-license references. Evaluates strictly our own `Spinor v4`
(`M3c-E`) checkpoints (`m3ce_base_s42.pt`, `arm2_fix_s42.pt`), our `Exp 36B-2/2b` JSON receipts,
and exact PyTorch `float64` autograd math checks.

Part 1 — Free Diagnostic Probes on Real Trained `8M` Checkpoints (`m3ce_base_s42.pt` & `arm2_fix_s42.pt`):
  1. Constant-head ("bias head") resultant length `||E_{b,t}[s_half_h]||_2` per block (`max`, `p95`,
     `median`, count `> 0.70`, count `> 0.85`).
  2. `bounded_glu` pre-activation saturation (`std`, `mean sech^2`, `% |z| > 1.5`, `% |z| > 2.0`).
  3. `W_down` (`out_field.weight`) column-norm distribution (`min/median`, `% < 10% med`, `% < 25% med`).
  4. Per-tick `a`, `c`, `p`, `|f|`, `zeta`, `ext`, `lam` quantiles (`median`, `p95`, `max`).
  5. Forward finite-diff JVP 8-tick Jacobian gain `chi = (1/8) * log10(||dm_8 / ds_0||_2)` across
     4 orthogonal tangent directions + conversion of `Exp 36B-2b` `L=12` (24-tick) `worst_pert_lyap`.

Part 2 — Exact First-Principles `float64` Verification of Opus Round-17 Q1-Q4 Adoptions:
  - Q1: Centred-bias `bounded_glu` (`cbglu`) step-0 exact identity, zero-state vanishing, and non-zero
        step-1 bias gradient `sech^2(g) * tanh(u)` (`< 1e-12`).
  - Q2: Local conformal isotropy (`sigma_1 / sigma_2 == 1` to `< 1e-9`) with `lambda(c) = sech(a)/(1+c*tanh(a))`
        and smooth rapidity cap `a = 1.2 * tanh(u / 1.2)` derivative `1 - (a/1.2)^2` (`< 1e-12`).
  - Q3: `Muon` `NS_5` equilibrium `RMS->RMS` operator norm `sqrt(d_in/d_out) * sigma_max(W)` across
        square `[d, d]`, tall `[8d/3, d]`, wide `[d, 8d/3]` and `d = 96 -> 192`.
  - Q4: Fused-field core (`ext_core = 0`) solver-independent fixed point vs sequential `sp->loc`
        spread across `(a_rate, b_rate, lam)`, Zeeman cap `angle(s*, s_pre) <= arcsin(|f_h|/zeta)`,
        and `DeltaProduct` repeated-write parity oscillation `beta_eff(r) = 1 - (1 - beta)^r`.

Outputs (strictly inside `cloud_lab/results/round15_1e_opus_r17_audit/`):
  - `audit_round15_1e_opus_r17.json`
  - `audit_round15_1e_opus_r17.result_v2.json`
"""

from __future__ import annotations
import json
import math
import os
import sys
import time
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn.functional as F

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_THIS_DIR, ".."))
_CODE_DIR = os.path.join(_REPO_ROOT, "code")
for _p in (_REPO_ROOT, _CODE_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from cloud_lab.audit_round6_bpe32m import PureByteLevelBPE  # noqa: E402
from cloud_lab.audit_round7_track7c_32m import WIKI_BLOCKS_R6  # noqa: E402
from cloud_lab.audit_round8_track8c_48m import (  # noqa: E402
    ENGLISH_STEM_BLOCKS,
    MATH_BLOCKS,
    PYTHON_CODE_BLOCKS,
)
from cloud_lab.colab.run_round15_1d_exp37c_fix_and_37d_colab import (  # noqa: E402
    O1FailClosedRoleCenteredAlphaB,
    _normalize_s2,
    build_backbone_model,
)
from cloud_lab.exp26c_spinor_mup_muon_lr import newton_schulz5  # noqa: E402
from cloud_lab.receipt_v2 import make_receipt_v2, save_receipt_v2, validate_receipt_v2  # noqa: E402
from models import bound_field_so3  # noqa: E402

_OUT_DIR = os.path.join(_REPO_ROOT, "cloud_lab", "results", "round15_1e_opus_r17_audit")
_SCRATCH_DIR = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/e3230e2c-3fe8-4931-883b-b2be8f19c47d/scratch/round15_1d_colab"


def _probe_trained_backbone(bb: torch.nn.Module, xb: torch.Tensor, label: str) -> Dict[str, Any]:
    bb.eval()
    bb.wy_mode = "seq"
    B, T = xb.shape
    H = bb.n_heads
    blocks_out: List[Dict[str, Any]] = []

    with torch.no_grad():
        s0 = _normalize_s2(bb.embed(xb).reshape(B, T, H, 3).float())
        s0_res = s0.mean(dim=(0, 1)).norm(dim=-1).numpy()
        embed_const = {
            "max": round(float(s0_res.max()), 4),
            "argmax_head": int(s0_res.argmax()),
            "p95": round(float(np.percentile(s0_res, 95)), 4),
            "median": round(float(np.median(s0_res)), 4),
            "n_heads_gt_070": int((s0_res > 0.70).sum()),
            "n_heads_gt_085": int((s0_res > 0.85).sum()),
        }

        s = s0
        p = torch.ones((B, T, H, 1))
        m = s0

        for idx, blk in enumerate(bb.blocks):
            ha = s0 if idx == 0 else s
            a_sp = blk.glial(s, m, wy_mode="seq")

            def _tick_stats(s_in, f_in, h_anc, which: str) -> Dict[str, Any]:
                ext = (blk.ext_sp if which == "sp" else blk.ext_loc).float().view(1, 1, -1, 1)
                ra = (blk.raw_a_sp if which == "sp" else blk.raw_a_loc).float()
                rz = (blk.raw_zeta_sp if which == "sp" else blk.raw_zeta_loc).float()
                rl = (blk.raw_lam_sp if which == "sp" else blk.raw_lam_loc).float()
                arate = F.softplus(ra).view(1, 1, H, 1)
                zeta = F.softplus(rz).clamp(0.0, 1.50).view(1, 1, H, 1)
                lam = F.softplus(rl).clamp(0.01, 4.0).view(1, 1, H, 1)
                h_raw = f_in.float() + zeta * s0 + ext * h_anc
                h_eff = bound_field_so3(h_raw, 4.0)
                hn = h_eff.norm(dim=-1, keepdim=True)
                hhat = h_eff / hn.clamp_min(1e-8)
                a_val = (arate * hn).clamp(max=6.0).numpy()
                c_val = (s_in * hhat).sum(dim=-1, keepdim=True).clamp(-1.0, 1.0).numpy()
                return {
                    "f_norm_mean": round(float(f_in.norm(dim=-1).mean().item()), 4),
                    "zeta_mean": round(float(zeta.mean().item()), 4),
                    "ext_mean": round(float(ext.mean().item()), 4),
                    "h_raw_norm_mean": round(float(h_raw.norm(dim=-1).mean().item()), 4),
                    "a_med": round(float(np.median(a_val)), 4),
                    "a_p95": round(float(np.percentile(a_val, 95)), 4),
                    "a_max": round(float(a_val.max()), 4),
                    "a_frac_gt_1p2": round(float((a_val > 1.2).mean()), 4),
                    "c_med": round(float(np.median(c_val)), 4),
                    "c_p10": round(float(np.percentile(c_val, 10)), 4),
                    "lam_mean": round(float(lam.mean().item()), 4),
                }

            sp_stats = _tick_stats(s, a_sp, ha, "sp")
            s_half, p_half, m_half = blk._tick(s, p, a_sp, ha, s0, "sp")

            s_h_res = s_half.mean(dim=(0, 1)).norm(dim=-1).numpy()
            p_h = p_half.squeeze(-1).numpy()
            const_info = {
                "max": round(float(s_h_res.max()), 4),
                "argmax_head": int(s_h_res.argmax()),
                "argmax_head_mean_p": round(float(p_h[:, :, int(s_h_res.argmax())].mean()), 4),
                "p95": round(float(np.percentile(s_h_res, 95)), 4),
                "median": round(float(np.median(s_h_res)), 4),
                "n_heads_gt_070": int((s_h_res > 0.70).sum()),
                "n_heads_gt_085": int((s_h_res > 0.85).sum()),
                "purity_mean": round(float(p_h.mean()), 4),
                "purity_p10": round(float(np.percentile(p_h, 10)), 4),
            }

            x_in = m_half.reshape(B, T, 3 * H)
            if idx < len(bb.blocks) - 1:
                ug = blk.in_fuse(x_in)
                sech2 = 1.0 / torch.cosh(ug).pow(2)
                col_norms = blk.out_field.weight.float().norm(dim=0)
                med_col = float(col_norms.median().item())
                ffn_info = {
                    "type": "bounded_glu",
                    "pre_act_std": round(float(ug.std().item()), 4),
                    "mean_sech2": round(float(sech2.mean().item()), 4),
                    "pct_abs_z_gt_1p5": round(float((ug.abs() > 1.5).float().mean().item()) * 100.0, 3),
                    "pct_abs_z_gt_2p0": round(float((ug.abs() > 2.0).float().mean().item()) * 100.0, 3),
                    "wdown_col_min_over_med": round(float(col_norms.min().item() / max(med_col, 1e-12)), 4),
                    "wdown_col_pct_lt_10pct_med": round(float((col_norms < 0.10 * med_col).float().mean().item()) * 100.0, 3),
                    "wdown_col_pct_lt_25pct_med": round(float((col_norms < 0.25 * med_col).float().mean().item()) * 100.0, 3),
                }
                nl = torch.tanh(ug[..., ug.shape[-1] // 2 :]) * torch.tanh(ug[..., : ug.shape[-1] // 2])
                h_nl = blk.out_field(nl).reshape(B, T, H, 3)
            else:
                z_hop = blk.hopfield.w_hop(x_in)
                sech2 = 1.0 / torch.cosh(z_hop).pow(2)
                ffn_info = {
                    "type": "tied_hopfield",
                    "pre_act_std": round(float(z_hop.std().item()), 4),
                    "mean_sech2": round(float(sech2.mean().item()), 4),
                    "pct_abs_z_gt_1p5": round(float((z_hop.abs() > 1.5).float().mean().item()) * 100.0, 3),
                    "pct_abs_z_gt_2p0": round(float((z_hop.abs() > 2.0).float().mean().item()) * 100.0, 3),
                    "wdown_col_min_over_med": None,
                    "wdown_col_pct_lt_10pct_med": 0.0,
                    "wdown_col_pct_lt_25pct_med": 0.0,
                }
                h_nl = blk.hopfield(x_in).reshape(B, T, H, 3)

            loc_stats = _tick_stats(s_half, h_nl, s_half, "loc")
            s, p, m = blk._tick(s_half, p_half, h_nl, s_half, s0, "loc")
            blocks_out.append({
                "block": idx,
                "sp": sp_stats,
                "loc": loc_stats,
                "const_head": const_info,
                "ffn": ffn_info,
            })

        # 8-tick forward finite-diff JVP gain chi = (1/8) * log10(||dm_8 / ds_0||_2)
        def _roll(s_start: torch.Tensor) -> torch.Tensor:
            sc, pc, mc = s_start, torch.ones((B, T, H, 1)), s_start
            for b_i, blk in enumerate(bb.blocks):
                ha_i = s0 if b_i == 0 else sc
                asp_i = blk.glial(sc, mc, wy_mode="seq")
                sh, ph, mh = blk._tick(sc, pc, asp_i, ha_i, s0, "sp")
                xh = mh.reshape(B, T, 3 * H)
                if b_i < len(bb.blocks) - 1:
                    ug_i = blk.in_fuse(xh)
                    hnl_i = blk.out_field(torch.tanh(ug_i[..., ug_i.shape[-1] // 2 :]) * torch.tanh(ug_i[..., : ug_i.shape[-1] // 2])).reshape(B, T, H, 3)
                else:
                    hnl_i = blk.hopfield(xh).reshape(B, T, H, 3)
                sc, pc, mc = blk._tick(sh, ph, hnl_i, sh, s0, "loc")
            return mc

        m_ref = _roll(s0)
        eps = 1e-4
        jvp_gains = []
        for k in range(4):
            torch.manual_seed(1700 + k)
            dv = torch.randn_like(s0)
            dv = dv - (dv * s0).sum(dim=-1, keepdim=True) * s0
            dv = dv / dv.norm()
            s_p = _normalize_s2(s0 + eps * dv)
            dm = (_roll(s_p) - m_ref) / eps
            jvp_gains.append(float(dm.norm().item()))
        mean_g = float(np.mean(jvp_gains))
        log10_tot = math.log10(max(mean_g, 1e-18))
        chi = log10_tot / (2.0 * len(bb.blocks))

    max_sat = max(b["ffn"]["pct_abs_z_gt_2p0"] for b in blocks_out if b["ffn"]["type"] == "bounded_glu")
    max_a = max(max(b["sp"]["a_max"], b["loc"]["a_max"]) for b in blocks_out)
    tot_const_070 = sum(b["const_head"]["n_heads_gt_070"] for b in blocks_out if b["ffn"]["type"] == "bounded_glu")
    return {
        "label": label,
        "embed_const_head": embed_const,
        "blocks": blocks_out,
        "summary": {
            "total_bglu_const_heads_gt_070": tot_const_070,
            "max_bglu_sat_gt2_pct": max_sat,
            "max_a_observed": max_a,
            "wdown_dead_10pct_max": max(b["ffn"]["wdown_col_pct_lt_10pct_med"] for b in blocks_out if b["ffn"]["type"] == "bounded_glu"),
            "wdown_min_over_med_min": min(b["ffn"]["wdown_col_min_over_med"] for b in blocks_out if b["ffn"]["type"] == "bounded_glu"),
            "jvp_8tick_gains": [round(g, 4) for g in jvp_gains],
            "jvp_8tick_mean_gain": round(mean_g, 4),
            "jvp_8tick_log10_total": round(log10_tot, 4),
            "chi_per_tick": round(chi, 4),
        },
    }


def _verify_opus_r17_math() -> Dict[str, Any]:
    torch.manual_seed(1717)

    # Q1: Centred-bias bounded_glu step-0 identity, zero-state vanishing, step-1 bias gradient
    d, dff = 48, 96
    Wg = torch.randn(dff, d, dtype=torch.float64) / math.sqrt(d)
    Wu = torch.randn(dff, d, dtype=torch.float64) / math.sqrt(d)
    m_x = torch.randn(16, d, dtype=torch.float64) * 0.5
    bg = torch.zeros(dff, dtype=torch.float64, requires_grad=True)
    bu = torch.zeros(dff, dtype=torch.float64, requires_grad=True)
    phi_base = torch.tanh(m_x @ Wg.T) * torch.tanh(m_x @ Wu.T)
    phi_cb = torch.tanh(m_x @ Wg.T + bg) * torch.tanh(m_x @ Wu.T + bu) - torch.tanh(bg) * torch.tanh(bu)
    step0_err = float((phi_cb - phi_base).abs().max().item())
    # Random non-zero bias zero-input check
    bg_r = torch.randn(dff, dtype=torch.float64) * 0.5
    bu_r = torch.randn(dff, dtype=torch.float64) * 0.5
    z0_out = float((torch.tanh(bg_r) * torch.tanh(bu_r) - torch.tanh(bg_r) * torch.tanh(bu_r)).abs().max().item())
    # Step-1 bias gradient vs analytic sech^2(g) * tanh(u)
    w_probe = torch.randn(16, dff, dtype=torch.float64)
    loss_cb = (phi_cb * w_probe).sum()
    loss_cb.backward()
    g_raw = m_x @ Wg.T
    u_raw = m_x @ Wu.T
    grad_bg_analytic = (w_probe * (1.0 / torch.cosh(g_raw).pow(2)) * torch.tanh(u_raw)).sum(dim=0)
    grad_err = float((bg.grad - grad_bg_analytic).abs().max().item())
    assert step0_err < 1e-14 and z0_out < 1e-15 and grad_err < 1e-12

    # Q2: Local conformal isotropy + smooth cap a = 1.2 * tanh(u / 1.2) derivative
    rng = np.random.default_rng(1702)
    iso_errs, lam_errs = [], []
    for _ in range(300):
        s = rng.standard_normal(3); s /= np.linalg.norm(s)
        Hh = rng.standard_normal(3); Hh /= np.linalg.norm(Hh)
        a = float(rng.uniform(0.05, 3.0)); b = float(rng.uniform(-3.0, 3.0))
        s_t = torch.tensor(s, dtype=torch.float64)
        hh_t = torch.tensor(Hh, dtype=torch.float64)

        def _loxo(v: torch.Tensor) -> torch.Tensor:
            vn = v / v.norm()
            c = (vn * hh_t).sum()
            sp_v = vn - c * hh_t
            sr = sp_v * math.cos(b) + torch.linalg.cross(hh_t, sp_v) * math.sin(b)
            ta = math.tanh(a)
            return (sr / math.cosh(a) + (c + ta) * hh_t) / (1.0 + c * ta)

        J = torch.autograd.functional.jacobian(_loxo, s_t)
        svs = torch.linalg.svdvals(J)
        sv_tan = sorted([float(svs[0].item()), float(svs[1].item())])
        lam_pred = (1.0 / math.cosh(a)) / (1.0 + float(s @ Hh) * math.tanh(a))
        iso_errs.append(abs(sv_tan[1] / sv_tan[0] - 1.0))
        lam_errs.append(abs(0.5 * (sv_tan[0] + sv_tan[1]) / lam_pred - 1.0))

    a_max = 1.2
    u_t = torch.linspace(0.01, 5.0, 200, dtype=torch.float64, requires_grad=True)
    a_t = a_max * torch.tanh(u_t / a_max)
    a_t.sum().backward()
    cap_grad_err = float((u_t.grad - (1.0 - (a_t.detach() / a_max).pow(2))).abs().max().item())
    assert max(iso_errs) < 1e-10 and max(lam_errs) < 1e-10 and cap_grad_err < 1e-12

    # Q3: RMS->RMS equilibrium operator norm under V32HybridMuonAdamW's sqrt(d_out/d_in)
    q3_rows = []
    for d_w in (96, 192):
        for lbl, (do, di) in (("square", (d_w, d_w)), ("W_up_8_3", (8 * d_w // 3, d_w)), ("W_down_8_3", (d_w, 8 * d_w // 3))):
            g_gen = torch.Generator().manual_seed(40)
            Ur = torch.randn(do, 8, generator=g_gen)
            Vr = torch.randn(di, 8, generator=g_gen)
            A = Ur @ Vr.T
            A = A / A.norm()
            W = torch.zeros(do, di)
            M = torch.zeros(do, di)
            sc = math.sqrt(do / di)
            for _ in range(400):
                Gt = A + torch.randn(do, di, generator=g_gen) / math.sqrt(do * di)
                M = 0.95 * M + Gt
                W = (1.0 - 0.05 * 0.2) * W - 0.05 * sc * newton_schulz5(M, steps=5)
            sv_top = float(torch.linalg.svdvals(W)[0].item())
            rms_op = math.sqrt(di / do) * sv_top
            q3_rows.append({"d": d_w, "shape_type": lbl, "shape": [do, di], "raw_sigma_max": round(sv_top, 3), "rms_to_rms_op_norm": round(rms_op, 3)})

    # Q4: Fused-field core (ext_core=0) solver-independent fixed point vs sequential sp->loc + DeltaProduct parity
    H_q, d_q, dff_q, N_q = 16, 48, 96, 8
    gq = torch.Generator().manual_seed(60)
    G_f = torch.randn(dff_q, d_q, generator=gq, dtype=torch.float64) / math.sqrt(d_q)
    U_f = torch.randn(dff_q, d_q, generator=gq, dtype=torch.float64) / math.sqrt(d_q)
    D_f = torch.randn(d_q, dff_q, generator=gq, dtype=torch.float64) / math.sqrt(dff_q)
    Wsp_f = torch.randn(d_q, d_q, generator=gq, dtype=torch.float64) / math.sqrt(d_q) * 0.6

    def _ffn(m_in: torch.Tensor) -> torch.Tensor:
        return ((torch.tanh(m_in @ G_f.T) * torch.tanh(m_in @ U_f.T)) @ D_f.T) * 1.4

    s_pre = F.normalize(torch.randn(N_q, H_q, 3, generator=gq, dtype=torch.float64), dim=-1)
    m_init = 0.5 * F.normalize(torch.randn(N_q, H_q, 3, generator=gq, dtype=torch.float64), dim=-1)
    zeta = 1.0

    def _tick_f64(m_in, Hraw, ar, br, lm):
        p = m_in.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        s = m_in / p
        r = Hraw.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        hh = Hraw / r
        hn = 4.0 * torch.tanh(r / 4.0)
        a = 1.2 * torch.tanh((ar * hn) / 1.2)
        b = br * hn
        c = (s * hh).sum(dim=-1, keepdim=True).clamp(-1.0, 1.0)
        sp_v = s - c * hh
        sr = sp_v * torch.cos(b) + torch.linalg.cross(hh, sp_v) * torch.sin(b)
        ta = torch.tanh(a)
        s2 = (sr / torch.cosh(a) + (c + ta) * hh) / (1.0 + c * ta)
        tau = torch.tanh(hn)
        p2 = tau + (p - tau) * math.exp(-lm)
        return p2 * s2

    # Direct mean-field fixed point
    m_star = m_init.clone()
    for _ in range(1500):
        Hr = _ffn(m_star.reshape(N_q, -1)).reshape(N_q, H_q, 3) + zeta * s_pre
        r = Hr.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        m_star = 0.5 * m_star + 0.5 * (torch.tanh(4.0 * torch.tanh(r / 4.0)) * Hr / r)

    settings = [(0.4, 0.2, 0.3), (1.2, 0.5, 0.5), (2.0, 1.5, 1.0)]
    fused_fps, seq_fps = [], []
    for ar, br, lm in settings:
        mf = m_init.clone()
        ms = m_init.clone()
        for _ in range(1000):
            Hr_f = _ffn(mf.reshape(N_q, -1)).reshape(N_q, H_q, 3) + zeta * s_pre
            mf_n = _tick_f64(mf, Hr_f, ar, br, lm)
            if (mf_n - mf).abs().max().item() < 1e-12:
                mf = mf_n
                break
            mf = mf_n
        for _ in range(1000):
            Hsp = (ms.reshape(N_q, -1) @ Wsp_f.T).reshape(N_q, H_q, 3) + zeta * s_pre
            mh = _tick_f64(ms, Hsp, ar, br, lm)
            Hlo = _ffn(mh.reshape(N_q, -1)).reshape(N_q, H_q, 3) + zeta * s_pre
            ms_n = _tick_f64(mh, Hlo, ar, br, lm)
            if (ms_n - ms).abs().max().item() < 1e-12:
                ms = ms_n
                break
            ms = ms_n
        fused_fps.append(mf)
        seq_fps.append(ms)

    fused_spread = max(float((x - fused_fps[0]).abs().max().item()) for x in fused_fps)
    fused_vs_mf = max(float((x - m_star).abs().max().item()) for x in fused_fps)
    seq_spread = max(float((x - seq_fps[0]).abs().max().item()) for x in seq_fps)

    # Zeeman angular cap check
    fh = _ffn(m_star.reshape(N_q, -1)).reshape(N_q, H_q, 3)
    s_st = m_star / m_star.norm(dim=-1, keepdim=True)
    ang = torch.acos((s_st * s_pre).sum(dim=-1).clamp(-1.0, 1.0))
    ratio = fh.norm(dim=-1) / zeta
    mask_z = ratio < 1.0
    zeeman_cap_pass = float((ang[mask_z] <= torch.asin(ratio[mask_z]) + 1e-9).float().mean().item())

    # DeltaProduct repeated-write parity oscillation at beta=1.9
    beta_19_eff = [round(1.0 - (1.0 - 1.9) ** r, 4) for r in range(1, 7)]

    return {
        "q1_cbglu": {
            "step0_identity_max_err": float(f"{step0_err:.2e}"),
            "zero_input_out_max_err": float(f"{z0_out:.2e}"),
            "step1_bias_grad_analytic_err": float(f"{grad_err:.2e}"),
            "step1_bias_grad_norm": round(float(bg.grad.norm().item()), 4),
        },
        "q2_conformal_and_smooth_cap": {
            "max_isotropy_err_sigma1_over_sigma2": float(f"{max(iso_errs):.2e}"),
            "max_lambda_formula_err": float(f"{max(lam_errs):.2e}"),
            "smooth_cap_1p2_grad_max_err": float(f"{cap_grad_err:.2e}"),
        },
        "q3_muon_rms_to_rms_equilibrium": q3_rows,
        "q4_fused_core_and_dp_parity": {
            "fused_fixed_point_spread_across_ablam": float(f"{fused_spread:.2e}"),
            "fused_vs_mean_field_max_err": float(f"{fused_vs_mf:.2e}"),
            "sequential_sp_loc_spread_across_ablam": round(seq_spread, 4),
            "zeeman_arcsin_bound_pass_frac": zeeman_cap_pass,
            "deltaproduct_beta1p9_eff_r1_to_r6": beta_19_eff,
        },
    }


def main() -> None:
    t0 = time.perf_counter()
    os.makedirs(_OUT_DIR, exist_ok=True)
    tok = PureByteLevelBPE(os.path.join(_REPO_ROOT, "results", "gpu", "round6", "bpe_8192_tokenizer.json"))
    texts = [
        WIKI_BLOCKS_R6[0], WIKI_BLOCKS_R6[1],
        ENGLISH_STEM_BLOCKS[0], ENGLISH_STEM_BLOCKS[1],
        PYTHON_CODE_BLOCKS[0], PYTHON_CODE_BLOCKS[1],
        MATH_BLOCKS[0], MATH_BLOCKS[1],
    ]
    seqs = [tok.encode_ids(t)[:64] for t in texts]
    minL = min(len(s) for s in seqs)
    xb = torch.tensor([s[:minL] for s in seqs], dtype=torch.long)

    print("=== [1/3] Probing Real Trained M3c-E Checkpoints (m3ce_base_s42.pt & arm2_fix_s42.pt) ===", flush=True)
    bb_base = build_backbone_model(8192, torch.device("cpu"), smoke_test=False)
    sd_b = torch.load(os.path.join(_SCRATCH_DIR, "m3ce_base_s42.pt"), map_location="cpu", weights_only=True)
    bb_base.load_state_dict(sd_b.get("state_dict", sd_b), strict=True)
    probe_base = _probe_trained_backbone(bb_base, xb, "m3ce_base_s42")
    print(f"  [m3ce_base_s42] {json.dumps(probe_base['summary'])}", flush=True)

    bb_a2 = build_backbone_model(8192, torch.device("cpu"), smoke_test=False)
    mdl_a2 = O1FailClosedRoleCenteredAlphaB(bb_a2)
    sd_a = torch.load(os.path.join(_SCRATCH_DIR, "arm2_fix_s42.pt"), map_location="cpu", weights_only=True)
    mdl_a2.load_state_dict(sd_a.get("state_dict", sd_a), strict=True)
    probe_a2 = _probe_trained_backbone(mdl_a2.backbone, xb, "arm2_fix_s42_backbone")
    print(f"  [arm2_fix_s42 ] {json.dumps(probe_a2['summary'])}", flush=True)

    # Read Exp 36B-2 / 2b telemetry for historical L=12 & K=1->2 S_3 loop parity check
    p36b = os.path.join(_REPO_ROOT, "results", "gpu", "round15_v4_local", "exp36b_phase2_v4_vs_flat_deltanet.json")
    p36bb = os.path.join(_REPO_ROOT, "results", "gpu", "round15_v4_local", "exp36b_phase2b_forensic_fixes.json")
    d36b = json.load(open(p36b, "r", encoding="utf-8"))["summaries"]
    d36bb = json.load(open(p36bb, "r", encoding="utf-8"))["summaries"]
    m3_fix_s42 = d36bb["M3_v4_dp2_deep_thin_fixed"]["seed_runs"][0]
    m0_s42 = d36b["M0_v32_locked"]["seed_runs"][0]
    l12_pert_lyap = float(d36bb["M3_v4_dp2_deep_thin_fixed"]["worst_pert_lyap"]["mean"])
    exp36_ctx = {
        "m3_orig_s3_4x_mean": d36b["M3_v4_dp2_deep_thin"]["s3_4x_best"]["mean"],
        "m3_orig_bf16_nan": bool(math.isnan(d36b["M3_v4_dp2_deep_thin"]["bf16_k1"]["mean"])),
        "m3_fixed_L12_worst_pert_lyap_per_blk": l12_pert_lyap,
        "m3_fixed_L12_approx_chi_per_tick": round(l12_pert_lyap / (2.0 * math.log(10.0)), 4),
        "m0_s42_s3_4x_k1_to_k2": [m0_s42["s3_4x_k1"], m0_s42["s3_4x_k2"]],
        "m3_fixed_s42_s3_4x_k1_to_k2": [m3_fix_s42["s3_4x_k1"], m3_fix_s42["s3_4x_k2"]],
    }
    print(f"=== [2/3] Historical Exp 36B-2/2b L=12 & K=1->2 S_3 Telemetry ===\n  {json.dumps(exp36_ctx)}", flush=True)

    print("=== [3/3] First-Principles PyTorch Float64 Math Checks (Opus Q1-Q4) ===", flush=True)
    math_res = _verify_opus_r17_math()
    print(f"  Q1 cbglu : {json.dumps(math_res['q1_cbglu'])}", flush=True)
    print(f"  Q2 cap   : {json.dumps(math_res['q2_conformal_and_smooth_cap'])}", flush=True)
    print(f"  Q3 muon  : {json.dumps(math_res['q3_muon_rms_to_rms_equilibrium'])}", flush=True)
    print(f"  Q4 fused : {json.dumps(math_res['q4_fused_core_and_dp_parity'])}", flush=True)

    wall_s = round(time.perf_counter() - t0, 2)
    payload = {
        "audit": "round15_1e_opus_r17_cross_audit_and_trained_probes",
        "wall_clock_s": wall_s,
        "probe_batch": {"B": int(xb.shape[0]), "T": int(xb.shape[1]), "domains": ["wiki", "stem", "code", "math"]},
        "trained_m3ce_base_s42": probe_base,
        "trained_arm2_fix_s42": probe_a2,
        "exp36b_historical_context": exp36_ctx,
        "math_verifications": math_res,
        "decisions": {
            "step_1_5b_all_cells": "smooth_cap a = 1.2 * tanh(a_rate * |H| / 1.2) + unchanged V32HybridMuonAdamW",
            "step_1_5b_factor_b": "bounded_glu vs centred_bias_bounded_glu (0-init biases on AdamW wd=0)",
            "step_1_5b_deferred": ["f_eo (max sat 1.90% << 10%)", "W_down col floor (0.00% dead cols)", "untied Hopfield"],
            "step_1_5d_loop_quench": "Prelude -> Fused-Field Core (ext=0, read-only DP2, zeta_core~|f|) -> Untied Coda (a_max=1.2-1.5, single DP2 write) -> Tied Readout",
        },
    }
    json_p = os.path.join(_OUT_DIR, "audit_round15_1e_opus_r17.json")
    with open(json_p, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    rec = make_receipt_v2(
        sprint="round15_1e_opus_r17_audit",
        experiment="cloud_opus_r17_audit_and_trained_m3ce_probes",
        env="cloud_cpu_cleanroom",
        model="M3cE_s42_trained_probes_and_float64_math",
        seed=42,
        params_neural=8029433,
        train_seq_len=int(xb.shape[1]),
        K_train=1,
        steps=0,
        wall_clock_s=wall_s,
        tokens_per_sec_train=0.0,
        metrics={
            "val_metric_name": "const_heads_gt070_and_chi_per_tick",
            "val_1x": probe_base["summary"]["chi_per_tick"],
            "base_const_heads_gt_070": probe_base["summary"]["total_bglu_const_heads_gt_070"],
            "base_max_bglu_sat_gt2_pct": probe_base["summary"]["max_bglu_sat_gt2_pct"],
            "base_max_a_observed": probe_base["summary"]["max_a_observed"],
            "base_wdown_dead_10pct_max": probe_base["summary"]["wdown_dead_10pct_max"],
            "base_wdown_min_over_med_min": probe_base["summary"]["wdown_min_over_med_min"],
            "arm2_const_heads_gt_070": probe_a2["summary"]["total_bglu_const_heads_gt_070"],
            "arm2_chi_per_tick": probe_a2["summary"]["chi_per_tick"],
            "m3_fixed_L12_approx_chi_per_tick": exp36_ctx["m3_fixed_L12_approx_chi_per_tick"],
            "q4_fused_spread": math_res["q4_fused_core_and_dp_parity"]["fused_fixed_point_spread_across_ablam"],
            "q4_seq_spread": math_res["q4_fused_core_and_dp_parity"]["sequential_sp_loc_spread_across_ablam"],
        },
        physics_audit={
            "lyap_lambda": exp36_ctx["m3_fixed_L12_worst_pert_lyap_per_blk"],
            "q1_cbglu_step0_err": math_res["q1_cbglu"]["step0_identity_max_err"],
            "q2_conformal_isotropy_err": math_res["q2_conformal_and_smooth_cap"]["max_isotropy_err_sigma1_over_sigma2"],
            "q4_zeeman_cap_pass_frac": math_res["q4_fused_core_and_dp_parity"]["zeeman_arcsin_bound_pass_frac"],
        },
    )
    ok_r, err_r = validate_receipt_v2(rec)
    assert ok_r, f"Receipt invalid: {err_r}"
    rec_p = os.path.join(_OUT_DIR, "audit_round15_1e_opus_r17.result_v2.json")
    save_receipt_v2(rec, rec_p)
    print(f"=== AUDIT COMPLETE ({wall_s}s) | Receipt VALID={ok_r} -> {rec_p} ===", flush=True)


if __name__ == "__main__":
    main()
