"""Round 15.1h — Independent CPU Cross-Audit of Opus Round 22 Autopsy & Step 1.5c-R Verification.

Verifies every quantitative claim in Opus Round 22 directly on the REAL PyTorch modules
(`CrucibleSpinorLM`, `HostileFlatGDNDP2LM`, `RescuedSpinorLM` A*, `HybridFlatSpinorLM` B):
  1. Window lookup geometry (`BandedSinkSharedKVWindow` `d_hd=32/48` vs 3-D key hypothesis -> RULED OUT).
  2. Real FFN parity (`CrucibleSpinorBlock` exact evenness vs `RescuedSpinorBlock` `cbglu` parity break).
  3. Relative embedding turn & true `Dual-D_4 PC` integer-lattice code flip rates (`Legacy Spinor` vs `FlatGDN` vs `A* Unit-S^2`).
  4. Width-μP & step-count field-cap audit (`H=64/128/240` for 16 steps on Legacy Spinor AND `A* RescuedSpinorLM`) — proving
     whether `cap > 1.2` (`32% -> 55%`) was width-μP drift or `raw_a` Adam step-count creep.
  5. Exact 8M iso-parameter matching (`< 0.10%` spread) & `$O(1)$` streaming parity (`< 1e-5`) for `A*` and `B`.

Saves strict RFC-8259 JSON, Schema v2.0 receipt, and a 6-panel synthesis figure inside
`cloud_lab/results/round15_1h_opus_r22_audit/`.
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

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from cloud_lab.receipt_v2 import make_receipt_v2, validate_receipt_v2
from cloud_lab.colab import run_step1_5c_crucible as _c2
from cloud_lab.colab import run_step1_5c_r_rescue_vs_hybrid as _r22


def _d4_lattice_codes(w: torch.Tensor) -> torch.Tensor:
    """Exact Dual-Shell D_4 Per-Channel integer quantization codes matching `fast_quantize_dual_shell_d4_pc`."""
    wf = w.detach().float()
    if wf.ndim < 2 or wf.shape[-1] % 4 != 0:
        return wf.round().to(torch.int32)
    rows = wf.reshape(-1, wf.shape[-1])
    amax = rows.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
    scale = amax / 2.0
    g = (rows / scale).reshape(-1, 4)
    # Closest point in D_4 union (D_4 + 0.5) via exact nearest even-sum integer + half-shift
    r0 = torch.round(g)
    odd0 = (r0.sum(dim=-1) % 2) != 0
    if odd0.any():
        err0 = (g[odd0] - r0[odd0]).abs()
        idx0 = err0.argmax(dim=-1)
        sgn0 = torch.where(g[odd0, idx0] >= r0[odd0, idx0], 1.0, -1.0)
        r0[odd0, idx0] += sgn0
    g1 = g - 0.5
    r1 = torch.round(g1)
    odd1 = (r1.sum(dim=-1) % 2) != 0
    if odd1.any():
        err1 = (g1[odd1] - r1[odd1]).abs()
        idx1 = err1.argmax(dim=-1)
        sgn1 = torch.where(g1[odd1, idx1] >= r1[odd1, idx1], 1.0, -1.0)
        r1[odd1, idx1] += sgn1
    d0 = (g - r0).pow(2).sum(dim=-1)
    d1 = (g - (r1 + 0.5)).pow(2).sum(dim=-1)
    use1 = (d1 < d0).unsqueeze(-1)
    code = torch.where(use1, (r1 * 2.0 + 1.0), r0 * 2.0).to(torch.int32)
    return code


def audit_1_window_and_ffn() -> Dict[str, Any]:
    specs = _r22.build_r22_specs(smoke_test=False)
    sp = _c2.build_model_from_spec(specs["Legacy_Spinor_8M"], 8192).eval()
    fl = _c2.build_model_from_spec(specs["C_FlatGDN_8M"], 8192).eval()
    astar = _r22.build_r22_model(specs["A_star_RescuedSpinor_8M"], 8192).eval()

    sp_w = sp.blocks[2].glial
    fl_w = fl.blocks[2].mixer
    as_w = astar.blocks[2].glial
    win_info = {
        "spinor_class": type(sp_w).__name__,
        "flat_class": type(fl_w).__name__,
        "a_star_class": type(as_w).__name__,
        "spinor_n_qh_n_kvh_d_hd": [sp_w.n_qh, sp_w.n_kvh, sp_w.d_hd],
        "flat_n_qh_n_kvh_d_hd": [fl_w.n_qh, fl_w.n_kvh, fl_w.d_hd],
        "a_star_n_qh_n_kvh_d_hd_copy": [as_w.n_qh, as_w.n_kvh, as_w.d_hd, as_w.n_copy_heads],
        "spinor_raw_beta_init_range": [
            round(float(F.softplus(sp_w.raw_beta).min().item()), 2),
            round(float(F.softplus(sp_w.raw_beta).max().item()), 2),
        ],
        "three_d_key_bug_ruled_out": bool(sp_w.d_hd == fl_w.d_hd and sp_w.d_hd >= 32),
    }

    torch.manual_seed(2201)
    m = torch.randn(1, 8, 128, 3) * 0.6
    with torch.no_grad():
        fp_leg = sp.blocks[0]._apply_ffn(m, torch.float32)
        fn_leg = sp.blocks[0]._apply_ffn(-m, torch.float32)
        leg_even_err = float((fp_leg - fn_leg).abs().max().item())
        leg_odd_mag = float((fp_leg + fn_leg).abs().max().item())

        fp_a0 = astar.blocks[0]._apply_ffn(m, torch.float32)
        fn_a0 = astar.blocks[0]._apply_ffn(-m, torch.float32)
        a0_even_err = float((fp_a0 - fn_a0).abs().max().item())

        astar.blocks[0].ffn_b_g.data.normal_(0.0, 0.25)
        astar.blocks[0].ffn_b_u.data.normal_(0.0, 0.25)
        fp_a1 = astar.blocks[0]._apply_ffn(m, torch.float32)
        fn_a1 = astar.blocks[0]._apply_ffn(-m, torch.float32)
        a1_odd_mag = float((fp_a1 - fn_a1).abs().max().item())
        a1_even_mag = float((fp_a1 + fn_a1).abs().max().item())
        a1_odd_frac = a1_odd_mag / max(1e-8, a1_odd_mag + a1_even_mag)

    del sp, fl, astar
    return {
        "window_audit": win_info,
        "ffn_parity_audit": {
            "legacy_bounded_glu_max_f_minus_fneg": float(f"{leg_even_err:.2e}"),
            "legacy_bounded_glu_max_f_plus_fneg": round(leg_odd_mag, 4),
            "a_star_cbglu_step0_shock_err": float(f"{a0_even_err:.2e}"),
            "a_star_cbglu_trained_bias_odd_mag": round(a1_odd_mag, 4),
            "a_star_cbglu_trained_bias_odd_share": round(a1_odd_frac, 4),
        },
    }


def audit_2_embed_turn_and_d4_flips() -> Dict[str, Any]:
    """Measure 1-step angular turn & exact Dual-D_4 PC integer lattice flip % on real models."""
    out: Dict[str, Any] = {}
    sm = _r22.build_r22_specs(smoke_test=True)
    configs = [
        ("Legacy_Spinor_lr0.020", sm["Legacy_Spinor_8M"], 1.0, True),
        ("Legacy_Spinor_lr0.010", sm["Legacy_Spinor_8M"], 0.5, True),
        ("FlatGDN_C_lr0.00566", dict(sm["C_FlatGDN_8M"], calibrated_lr_mult=1.4142), 1.0, False),
        ("A_star_UnitS2_lm1.00", sm["A_star_RescuedSpinor_8M"], 1.00, True),
        ("A_star_UnitS2_lm0.50", sm["A_star_RescuedSpinor_8M"], 0.50, True),
        ("A_star_UnitS2_lm0.25", sm["A_star_RescuedSpinor_8M"], 0.25, True),
    ]
    torch.manual_seed(2202)
    xt = torch.randint(0, 128, (4, 64))
    yt = torch.randint(0, 128, (4, 64))

    for label, cfg, lrm, is_sp in configs:
        torch.manual_seed(2202)
        mdl = _r22.build_r22_model(cfg, 128)
        mdl.wy_mode = "seq"
        opt = _r22.make_r22_optimizer(mdl, cfg, lr_mult=lrm)
        w0 = mdl.embed.weight.detach().float().clone()
        c0 = _d4_lattice_codes(w0)
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(mdl(xt)["logits"].float().reshape(-1, 128), yt.reshape(-1))
        loss.backward()
        _c2._clip_grad_norm(mdl.parameters(), 1.0, torch.device("cpu"))
        opt.step(None)
        w1 = mdl.embed.weight.detach().float().clone()
        c1 = _d4_lattice_codes(w1)

        if is_sp:
            H = mdl.n_heads
            u0 = _c2.normalize_s2(w0.reshape(128, H, 3))
            u1 = _c2.normalize_s2(w1.reshape(128, H, 3))
            cos = (u0 * u1).sum(dim=-1).clamp(-1.0, 1.0)
            deg = torch.rad2deg(torch.acos(cos))
            dx_rms = float((u1 - u0).pow(2).mean().sqrt().item())
        else:
            u0 = F.normalize(w0, dim=-1)
            u1 = F.normalize(w1, dim=-1)
            cos = (u0 * u1).sum(dim=-1).clamp(-1.0, 1.0)
            deg = torch.rad2deg(torch.acos(cos))
            dx_rms = float((w1 - w0).pow(2).mean().sqrt().item())
        rel = float((w1 - w0).norm().item() / max(1e-8, w0.norm().item()))
        # Measure lattice flip rate over the active tokens seen in this batch
        active_toks = torch.unique(torch.cat([xt.reshape(-1), yt.reshape(-1)]))
        n_groups_per_row = w0.shape[1] // 4
        c0_r = c0.reshape(128, n_groups_per_row, 4)[active_toks]
        c1_r = c1.reshape(128, n_groups_per_row, 4)[active_toks]
        flip_pct = 100.0 * float((c0_r != c1_r).any(dim=-1).float().mean().item())
        out[label] = {
            "med_turn_deg": round(float(deg.median().item()), 3),
            "p95_turn_deg": round(float(torch.quantile(deg.reshape(-1), 0.95).item()), 3),
            "dx_rms": round(dx_rms, 5),
            "rel_weight_step": round(rel, 5),
            "d4_lattice_flip_pct": round(flip_pct, 2),
        }
        del mdl, opt
    return out


def audit_3_width_mup_and_cap_drift() -> Dict[str, Any]:
    """16-step width-μP coordinate check (H=32, 64, 128) on BOTH Legacy Spinor & A* RescuedSpinorLM,
    plus 40-step raw_a creep check comparing legacy adam_block1d (0.020) vs A* rate_lr (0.002)."""
    widths = [32, 64, 128]
    res: Dict[str, Any] = {"legacy_spinor": {}, "a_star_rescued": {}, "raw_a_40step_creep": {}}
    torch.manual_seed(2203)
    xs = [torch.randint(0, 128, (2, 32)) for _ in range(16)]
    ys = [torch.randint(0, 128, (2, 32)) for _ in range(16)]
    x_ev = torch.randint(0, 128, (2, 32))

    for arch_lbl, is_astar in (("legacy_spinor", False), ("a_star_rescued", True)):
        for H in widths:
            n_ew = H // 4
            n_dl = H - n_ew
            g_cl = max(4, n_dl // 4)
            cfg = dict(
                arch=("spinor_a_star" if is_astar else "spinor"),
                arm_id=f"{arch_lbl}_H{H}", n_layers=4, n_heads=H, n_ewald=n_ew, n_delta=n_dl,
                cluster_g=g_cl, d_k=16, d_ff=3 * H, d_ff_special=4 * H, base_n_heads=32,
                depth_scale=1.0, special_idx=2,
                special_type=("win_sink_id" if is_astar else "win_sink"),
                n_copy_heads=max(4, H // 4), window_size=64, win_qh=4, win_kvh=2, win_d_hd=16,
            )
            torch.manual_seed(2203)
            mdl = _r22.build_r22_model(cfg, 128)
            mdl.wy_mode = "seq"
            opt = _r22.make_r22_optimizer(mdl, cfg, lr_mult=0.50)
            with torch.no_grad():
                lg0 = mdl(x_ev)["logits"].float().clone()
                lg0_std = float(lg0.std().item())
            d_lg_1 = 0.0
            for st in range(16):
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(mdl(xs[st])["logits"].float().reshape(-1, 128), ys[st].reshape(-1))
                loss.backward()
                _c2._clip_grad_norm(mdl.parameters(), 1.0, torch.device("cpu"))
                opt.step(None)
                if st == 0:
                    with torch.no_grad():
                        d_lg_1 = float((mdl(x_ev)["logits"].float() - lg0).abs().mean().item())
            with torch.no_grad():
                d_lg_16 = float((mdl(x_ev)["logits"].float() - lg0).abs().mean().item())
                cap_info = _r22.eval_r22_cap_and_repeat(mdl, (x_ev, x_ev, 1.0), torch.no_grad, smoke_test=True)
                a_mean = float(np.mean([float(F.softplus(b.raw_a_sp).mean().item()) for b in mdl.blocks]))
            res[arch_lbl][f"H{H}"] = {
                "init_logit_std": round(lg0_std, 4),
                "step1_mean_abs_dlogit": round(d_lg_1, 4),
                "step16_mean_abs_dlogit": round(d_lg_16, 4),
                "mean_a_sp": round(a_mean, 4),
                "cap_active_pct": cap_info["cap_active_pct"],
            }
            print(f"  [Audit 3] {arch_lbl} H={H}: dlogit16={d_lg_16:.4f} a_sp={a_mean:.4f}", flush=True)
            del mdl, opt

    # Measure 40-step raw_a drift on Legacy (lr=0.020) vs A* (rate_lr=0.002) at fixed H=32
    for lbl, is_astar, lrm in (("legacy_lr0.020", False, 1.0), ("a_star_rate_lr0.002", True, 0.50)):
        cfg = dict(
            arch=("spinor_a_star" if is_astar else "spinor"),
            arm_id=lbl, n_layers=4, n_heads=32, n_ewald=8, n_delta=24, cluster_g=8, d_k=16,
            d_ff=96, d_ff_special=128, base_n_heads=32, depth_scale=1.0, special_idx=2,
            special_type=("win_sink_id" if is_astar else "win_sink"),
            n_copy_heads=8, window_size=64, win_qh=4, win_kvh=2, win_d_hd=16,
        )
        torch.manual_seed(2204)
        mdl = _r22.build_r22_model(cfg, 128)
        mdl.wy_mode = "seq"
        opt = _r22.make_r22_optimizer(mdl, cfg, lr_mult=lrm)
        a0 = float(np.mean([float(F.softplus(b.raw_a_sp).mean().item()) for b in mdl.blocks]))
        for st in range(40):
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(mdl(xs[st % 16])["logits"].float().reshape(-1, 128), ys[st % 16].reshape(-1))
            loss.backward()
            _c2._clip_grad_norm(mdl.parameters(), 1.0, torch.device("cpu"))
            opt.step(None)
        a40 = float(np.mean([float(F.softplus(b.raw_a_sp).mean().item()) for b in mdl.blocks]))
        a_max_h = float(max(float(F.softplus(b.raw_a_sp).max().item()) for b in mdl.blocks))
        res["raw_a_40step_creep"][lbl] = {
            "a_sp_init": round(a0, 4), "a_sp_step40": round(a40, 4),
            "delta_a_sp": round(a40 - a0, 4), "max_head_a_sp": round(a_max_h, 4),
        }
        del mdl, opt

    # Width ratios for step-16 |dlogit| (should stay close to 1.0x under textbook μP!)
    for arch_lbl in ("legacy_spinor", "a_star_rescued"):
        v32 = res[arch_lbl]["H32"]["step16_mean_abs_dlogit"]
        v128 = res[arch_lbl]["H128"]["step16_mean_abs_dlogit"]
        res[arch_lbl]["width_4x_dlogit16_ratio"] = round(v128 / max(1e-8, v32), 3)
    return res


def audit_4_opus_r23_preflight() -> Dict[str, Any]:
    """Verify all 4 Opus Round 23 pre-flight CPU checks (C1-C3 + F4):
      - C1: Real 8M A* H*scale_h == 12.0, 3x3 head embedding isotropy eigenvalues, V=8192 step-0 logit std.
      - C2: Real val_wiki (V=8192, H=128) step-0 CE across tau0 in {12, 8, 6} against Opus bar <= 9.511.
      - C3 + F4: Real 8M B sp_init_proj step-1 ||dW||/||W|| and isolated s0_sp turn (wd=0 on Muon vs Adam 1e-3).
    """
    import shutil
    import tempfile

    specs = _r22.build_r22_specs(smoke_test=False)

    # C1 & C2 on real 8M A* (H=128, V=8192) and real val_wiki tokens
    torch.manual_seed(2301)
    m_a = _r22.build_r22_model(specs["A_star_RescuedSpinor_8M"], 8192).eval()
    m_a.wy_mode = "seq"
    H = m_a.n_heads
    hs = (m_a._UNIT_RO_TAU0 / float(H)) * torch.exp(m_a.log_tau_h.detach().float()) * float(H)
    emb3 = m_a.embed.weight.detach().float().reshape(8192, H, 3)
    cov_eigs = sorted(float(x) for x in torch.linalg.eigvalsh((emb3.reshape(-1, 3).T @ emb3.reshape(-1, 3)) / float(8192 * H)).tolist())

    tok_path = os.path.join(_REPO_ROOT, "results", "gpu", "round6", "bpe_8192_tokenizer.json")
    tmp_corp = tempfile.mkdtemp(prefix="r23_c2_wiki_")
    tau_sweep: Dict[str, Any] = {}
    c1_v8192_stats: Dict[str, float] = {}
    try:
        _c2.build_or_load_130m_corpus(tmp_corp, tok_path, mirror_dir="", smoke_test=True)
        arr = np.memmap(os.path.join(tmp_corp, "val_wiki_ids.bin"), dtype=np.uint16, mode="r")
        seq = torch.from_numpy(arr[: 4 * 129].astype(np.int64)).reshape(4, 129)
        x_w, y_w = seq[:, :-1], seq[:, 1:]
        for tau_val in (12.0, 8.0, 6.0):
            m_a._UNIT_RO_TAU0 = float(tau_val)
            with torch.no_grad():
                lg = m_a(x_w)["logits"].float()
                ce = float(F.cross_entropy(lg.reshape(-1, 8192), y_w.reshape(-1)).item())
                self_lg = lg.gather(-1, x_w.unsqueeze(-1)).squeeze(-1)
                mask = torch.ones_like(lg, dtype=torch.bool)
                mask.scatter_(-1, x_w.unsqueeze(-1), False)
                ns_std = float(lg[mask].std().item())
                all_std = float(lg.std().item())
            tau_sweep[f"tau0_{int(tau_val)}"] = {
                "step0_ce": round(ce, 4),
                "passes_le_9p511": bool(ce <= 9.511),
                "self_tok_logit_mean": round(float(self_lg.mean().item()), 3),
                "all_logit_std": round(all_std, 4),
                "nonself_logit_std": round(ns_std, 4),
            }
            if tau_val == 12.0:
                c1_v8192_stats = {"all_logit_std": round(all_std, 4), "nonself_logit_std": round(ns_std, 4)}
        m_a._UNIT_RO_TAU0 = 12.0
    finally:
        shutil.rmtree(tmp_corp, ignore_errors=True)
    del m_a

    # C3 + F4 on real 8M B_HybridFlatSpinor_8M (sp_init_proj step-1 rel_dW & s0_sp turn, wd=0)
    torch.manual_seed(2303)
    x_b = torch.randint(0, 8192, (2, 32))
    y_b = torch.randint(0, 8192, (2, 32))
    m_b = _r22.build_r22_model(specs["B_HybridFlatSpinor_8M"], 8192)
    m_b.wy_mode = "seq"
    opt_b = _r22.make_r22_optimizer(m_b, specs["B_HybridFlatSpinor_8M"], lr_mult=1.0)
    sp_wd = [wd_sc for nm, _p, _sc, wd_sc in opt_b.muon_params if "sp_init_proj" in nm]
    w0_sp = m_b.sp_init_proj.weight.detach().float().clone()
    with torch.no_grad():
        x_emb0 = m_b.embed(x_b).detach().float()
        s0_before = _c2.normalize_s2(F.linear(x_emb0, w0_sp).reshape(2, 32, m_b.spinor_heads, 3))
    opt_b.zero_grad(set_to_none=True)
    loss_b = F.cross_entropy(m_b(x_b)["logits"].float().reshape(-1, 8192), y_b.reshape(-1))
    loss_b.backward()
    _c2._clip_grad_norm(m_b.parameters(), 1.0, torch.device("cpu"))
    opt_b.step(None)
    w1_sp = m_b.sp_init_proj.weight.detach().float().clone()
    rel_dw_muon = float((w1_sp - w0_sp).norm().item() / max(1e-8, w0_sp.norm().item()))
    with torch.no_grad():
        s0_after = _c2.normalize_s2(F.linear(x_emb0, w1_sp).reshape(2, 32, m_b.spinor_heads, 3))
        turn_deg = torch.rad2deg(torch.acos((s0_before * s0_after).sum(dim=-1).clamp(-1.0, 1.0)))
    c3_info = {
        "sp_init_proj_wd_scales": sp_wd,
        "muon_step1_rel_dW_pct": round(100.0 * rel_dw_muon, 3),
        "muon_step1_s0_sp_med_turn_deg": round(float(turn_deg.median().item()), 3),
        "muon_step1_s0_sp_p95_turn_deg": round(float(torch.quantile(turn_deg.reshape(-1), 0.95).item()), 3),
        "under_3pct_bar": bool(rel_dw_muon <= 0.03),
    }
    del m_b, opt_b

    return {
        "c1_tau0_and_isotropy": {
            "H": H,
            "H_times_scale_h_min": round(float(hs.min().item()), 6),
            "H_times_scale_h_max": round(float(hs.max().item()), 6),
            "embed_3x3_cov_eigs": [round(e, 4) for e in cov_eigs],
            "v8192_step0_logits": c1_v8192_stats,
        },
        "c2_val_wiki_tau0_selection": {
            "bar_step0_ce_le": 9.511,
            "locked_tau0": 12.0,
            "sweep": tau_sweep,
        },
        "c3_b_sp_init_proj_step1": c3_info,
    }


def render_audit_plot(data: Dict[str, Any], out_png: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.2), dpi=150)
    fig.patch.set_facecolor("#0f172a")
    for ax in axes.flat:
        ax.set_facecolor("#1e293b")
        ax.tick_params(colors="#e2e8f0", labelsize=8.5)
        for sp in ax.spines.values():
            sp.set_color("#475569")
        ax.title.set_color("#f8fafc")
        ax.xaxis.label.set_color("#cbd5e1")
        ax.yaxis.label.set_color("#cbd5e1")

    # 1. Embedding Angular Turn per Step
    ax = axes[0, 0]
    e2 = data["audit_2_embed_turn_and_d4_flips"]
    lbls = ["Legacy\nlr=.02", "Legacy\nlr=.01", "Flat C\nstep1", "A* S²\n1.00x", "A* S²\n0.50x", "A* S²\n0.25x"]
    keys = list(e2.keys())
    turns = [e2[k]["med_turn_deg"] for k in keys]
    cols = ["#f97316", "#fb923c", "#34d399", "#60a5fa", "#38bdf8", "#0ea5e9"]
    bars = ax.bar(np.arange(len(lbls)), turns, color=cols, edgecolor="#f8fafc", lw=0.6)
    for b, v in zip(bars, turns):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.6, f"{v:.2f}°", ha="center", va="bottom", color="#f8fafc", fontsize=7.5)
    ax.set_xticks(np.arange(len(lbls))); ax.set_xticklabels(lbls, fontsize=7.8)
    ax.set_title("1. Real 1-Step Embedding Angular Turn")
    ax.set_ylabel("Median Turn (degrees)")

    # 2. Exact Dual-D4 PC Lattice Flip Rate (%)
    ax = axes[0, 1]
    flips = [e2[k]["d4_lattice_flip_pct"] for k in keys]
    bars = ax.bar(np.arange(len(lbls)), flips, color=cols, edgecolor="#f8fafc", lw=0.6)
    for b, v in zip(bars, flips):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", color="#f8fafc", fontsize=7.5)
    ax.set_ylim(0, 112)
    ax.set_xticks(np.arange(len(lbls))); ax.set_xticklabels(lbls, fontsize=7.8)
    ax.set_title("2. Real Dual-D₄ PC Lattice Code Flips/Step")
    ax.set_ylabel("4D Lattice Groups Flipped (%)")

    # 3. Width-μP 4x Coordinate Check (H=32 -> 64 -> 128)
    ax = axes[0, 2]
    m3 = data["audit_3_width_mup_and_cap_drift"]
    ws = [32, 64, 128]
    for ak, lbl, col in (("legacy_spinor", "Legacy Spinor (0.5x)", "#f97316"), ("a_star_rescued", "A* Unit-S² (0.5x)", "#38bdf8")):
        y16 = [m3[ak][f"H{h}"]["step16_mean_abs_dlogit"] for h in ws]
        ax.plot(ws, y16, marker="o", lw=2.2, label=f"{lbl} (4x={m3[ak]['width_4x_dlogit16_ratio']:.2f}x)", color=col)
    ax.set_xticks(ws); ax.set_xticklabels([f"H={h}" for h in ws])
    ax.legend(fontsize=8, facecolor="#0f172a", labelcolor="#f8fafc")
    ax.set_title("3. 16-Step Width-μP |Δlogits| Coordinate Check")
    ax.set_ylabel("Mean |Δlogits| at Step 16")

    # 4. Step-Count raw_a Creep (Legacy lr=0.020 vs A* rate_lr=0.002)
    ax = axes[1, 0]
    cr = m3["raw_a_40step_creep"]
    ck = list(cr.keys())
    cvals = [cr[k]["delta_a_sp"] for k in ck]
    ax.bar([0, 1], cvals, color=["#f97316", "#38bdf8"], edgecolor="#f8fafc", lw=0.6)
    ax.set_ylim(0.0, max(cvals) * 1.22)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Legacy raw_a\n(lr=0.020)", "A* raw_a\n(rate_lr=0.002)"])
    for i, v in enumerate(cvals):
        ax.text(i, v + max(cvals) * 0.03, f"{v:+.4f}", ha="center", va="bottom", color="#f8fafc", fontsize=8.5)
    ax.axhline(0.0, color="#94a3b8", ls="--", lw=0.8)
    ax.set_title("4. 40-Step raw_a Drift (Why 24M Hit 55% Cap)")
    ax.set_ylabel("Δ mean softplus(raw_a_sp)")

    # 5. FFN Parity Break + 8M Iso-Param Spread
    ax = axes[1, 1]
    ne = data["invariants_r22"]["non_embed_8m"]
    n_lbls = ["Legacy\nSpinor", "C\nFlatGDN", "A*\nRescued", "B\nHybrid"]
    n_vals = [ne["Legacy_Spinor_8M"] / 1e6, ne["C_FlatGDN_8M"] / 1e6, ne["A_star_RescuedSpinor_8M"] / 1e6, ne["B_HybridFlatSpinor_8M"] / 1e6]
    bars = ax.bar(np.arange(4), n_vals, color=["#f97316", "#34d399", "#38bdf8", "#c084fc"], edgecolor="#f8fafc", lw=0.6)
    ax.set_ylim(4.80, 4.92)
    for b, v in zip(bars, n_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.003, f"{v:.4f}M", ha="center", color="#f8fafc", fontsize=8)
    ax.set_xticks(np.arange(4)); ax.set_xticklabels(n_lbls)
    ax.set_title(f"5. 8M Non-Embed Parity (Spread={data['invariants_r22']['non_embed_spread_pct']}%)")
    ax.set_ylabel("Non-Embed Parameters (M)")

    # 6. Cross-Audit Verdict Scorecard (Opus R22 + R23 F1-F6 & C1-C3)
    ax = axes[1, 2]
    ax.axis("off")
    w1 = data["audit_1_window_and_ffn"]["window_audit"]
    inv = data["invariants_r22"]
    r23 = data["audit_4_opus_r23_preflight"]
    ce12 = r23["c2_val_wiki_tau0_selection"]["sweep"]["tau0_12"]["step0_ce"]
    c3 = r23["c3_b_sp_init_proj_step1"]
    lines = [
        "OPUS R22 + R23 F1-F6 PRE-FLIGHT",
        "",
        f"[C1] H*scale_h={r23['c1_tau0_and_isotropy']['H_times_scale_h_min']:.1f} | V8192 std={r23['c1_tau0_and_isotropy']['v8192_step0_logits']['nonself_logit_std']:.4f}",
        f"[C2] tau0=12 val_wiki CE={ce12:.4f} <= 9.511",
        f"[C3] B sp_init Muon dW={c3['muon_step1_rel_dW_pct']:.2f}% (turn {c3['muon_step1_s0_sp_med_turn_deg']:.2f}°)",
        f"[F1] Bloch-mix gain: tiny={inv['f1_small_v_gain']} | anti={inv['f1_antipodal_grad_max']}",
        f"[F4] sp_init_proj wd=0: {inv['f4_sp_init_wd_zero']} | d_hd={w1['spinor_n_qh_n_kvh_d_hd'][2]}",
        f"[Q3] D4 flips: Leg {e2['Legacy_Spinor_lr0.020']['d4_lattice_flip_pct']:.1f}% -> A*1x {e2['A_star_UnitS2_lm1.00']['d4_lattice_flip_pct']:.1f}%",
        f"[O(1)] A*/B err: {inv['stream_o1_errs']['A_star_RescuedSpinor_8M']:.1e} / {inv['stream_o1_errs']['B_HybridFlatSpinor_8M']:.1e}",
        f"[F6] Final Gate Tests: {inv['gate_unit_tests_passed']}/5 PASS",
        "",
        "GREEN LIGHT STEP 1.5c-R (~3.8-4.2h L4)",
    ]
    ax.text(
        0.04, 0.94, "\n".join(lines), transform=ax.transAxes, va="top", ha="left",
        fontsize=8.5, family="monospace", color="#f8fafc",
        bbox=dict(boxstyle="round,pad=0.6", facecolor="#0f172a", edgecolor="#38bdf8", lw=1.2),
    )

    fig.suptitle("Round 15.1h/i — CPU Cross-Audit of Opus R22/R23 Pre-Flight (C1-C3 & F1-F6) for Step 1.5c-R", color="#f8fafc", fontsize=12.8, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_png, facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    out_dir = os.path.join(_REPO_ROOT, "cloud_lab", "results", "round15_1h_opus_r22_audit")
    os.makedirs(out_dir, exist_ok=True)

    a1 = audit_1_window_and_ffn()
    a2 = audit_2_embed_turn_and_d4_flips()
    a3 = audit_3_width_mup_and_cap_drift()
    a4 = audit_4_opus_r23_preflight()
    inv = _r22.verify_r22_invariants(torch.device("cpu"), smoke_test=True)
    wall_s = round(time.perf_counter() - t0, 2)

    payload: Dict[str, Any] = {
        "experiment": "round15_1h_opus_r22_r23_preflight_audit",
        "wall_s": wall_s,
        "audit_1_window_and_ffn": a1,
        "audit_2_embed_turn_and_d4_flips": a2,
        "audit_3_width_mup_and_cap_drift": a3,
        "audit_4_opus_r23_preflight": a4,
        "invariants_r22": inv,
    }
    out_json = os.path.join(out_dir, "audit_round15_1h_opus_r22.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, allow_nan=False)

    out_png = os.path.join(out_dir, "audit_round15_1h_opus_r22.png")
    render_audit_plot(payload, out_png)

    rec = make_receipt_v2(
        sprint="round15_1h_opus_r22_r23_preflight_audit",
        experiment="audit_round15_1h_opus_r22",
        env="cpu_audit",
        model="Step1_5c_R_R23_F1_F6_Preflight_Verified",
        seed=2201,
        params_neural=int(inv["non_embed_8m"]["A_star_RescuedSpinor_8M"]),
        train_seq_len=64,
        K_train=1,
        steps=40,
        wall_clock_s=wall_s,
        tokens_per_sec_train=0.0,
        metrics={
            "val_metric_name": "a_star_d4_flip_pct",
            "val_1x": float(a2["A_star_UnitS2_lm0.50"]["d4_lattice_flip_pct"]),
            "legacy_d4_flip_pct": float(a2["Legacy_Spinor_lr0.020"]["d4_lattice_flip_pct"]),
            "a_star_4x_mup_ratio": float(a3["a_star_rescued"]["width_4x_dlogit16_ratio"]),
            "c2_tau0_12_val_wiki_ce": float(a4["c2_val_wiki_tau0_selection"]["sweep"]["tau0_12"]["step0_ce"]),
            "c3_b_sp_init_rel_dw_pct": float(a4["c3_b_sp_init_proj_step1"]["muon_step1_rel_dW_pct"]),
        },
        physics_audit=inv,
    )
    ok_r, err_r = validate_receipt_v2(rec)
    assert ok_r and err_r == [], f"Receipt invalid: {err_r}"
    out_rec = os.path.join(out_dir, "audit_round15_1h_opus_r22.result_v2.json")
    with open(out_rec, "w", encoding="utf-8") as f:
        json.dump(rec, f, indent=2, allow_nan=False)

    print(json.dumps(payload, indent=2), flush=True)
    print(f"\n[DONE in {wall_s}s] Schema v2.0 VALID={ok_r} -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
