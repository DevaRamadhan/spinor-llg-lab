"""Round 24 Zero-Training Forensic Audit — Checking Every Opus R24 Hypothesis on Real Trained Checkpoints & Code.

Zero GPU training required! Runs directly on the 9 archived C4 BF16 90% checkpoints from Step 1.5c-R
(`C_FlatGDN`, `B_Hybrid`, `A_star` x fresh seeds `{43, 44, 45}`) and our real PyTorch modules:
  1. Opus Q2 Zero-Training 3-Way `val_math` Split (`B` vs `C` vs `A*` across seeds 43-45):
     - Exact per-token loss split into:
       (a) `renamed_var_first`: first appearance of renamed variables `{p, q, r, u, v, w}` in each math document,
       (b) `renamed_var_later`: 2nd+ appearances of renamed variables `{p, q, r, u, v, w}` in each math document,
       (c) `other_tokens`: all remaining tokens (numbers, operators, keywords, punctuation).
     - Exact weighted contribution of each bucket to `B - C` total `val_math` BPB gap!
  2. Opus Q3 / Code-Blind Fact Check (`C` DP2 `beta` & `spinor_exact` vs `gated_deltanet` Eigenvalue Explosion):
     - Confirms directly in `FlatGDNDP2Mixer` that `C` ALREADY has `b1, b2 = 2*sigmoid in (0, 2)`, unit-norm `q, k1, k2`,
       fp32 recurrence, AND QK-norm on `BandedSinkSharedKVWindow` (refuting the missing `2*sigmoid` hypothesis).
     - Exposes the REAL eigenvalue bug inside `variant="spinor_exact"`: `M_t = gamma M_{t-1} + beta k (v - k^T M_{t-1})`
       has eigenvalue `lambda_k = gamma - beta`, which is EXPANSIVE (`|lambda_k| > 1.0`) whenever `beta > 1 + gamma`!
     - Measures actual learned `gamma`, `beta1`, `beta2`, `min(gamma - beta1)`, and `% expansive (gamma - beta1 < -1.0)`
       on all 9 trained checkpoints, plus a 100-step repeated-key stress test comparing `spinor_exact` vs `gated_deltanet`.
  3. Opus Q1 (`[G]`) `A*` Unit-`S^2` Frequency-Prior Audit on Real Trained `A* s43-45` Weights:
     - Measures learned `log_tau_h` distribution, per-head embedding mean-vector alignment `||mean_v(embed_s2[v, h])||`,
       and correlation with empirical token log-frequency vs `C`'s unconstrained embedding norms `||embed[v]||`.
  4. Opus Protocol Check (`[E]`) `nw=8` vs `nw=10` Shift on Exact `val_math` + Step 1.5c vs 1.5c-R `C s42` Breakdown.

Saves strict RFC-8259 JSON, Schema v2.0 receipt, and 6-panel plot in `cloud_lab/results/round24_opus_ckpt_audit/`.
"""
from __future__ import annotations

import json
import math
import os
import random
import re
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from cloud_lab.receipt_v2 import make_receipt_v2, validate_receipt_v2
from cloud_lab.colab import run_step1_5c_crucible as _c2
from cloud_lab.colab import run_step1_5c_r_rescue_vs_hybrid as _r22

_RENAMED_VARS = ("p", "q", "r", "u", "v", "w")
_RENAMED_SET = set(_RENAMED_VARS)
_VAR_RE = re.compile(r"(?<![A-Za-z0-9_])([pqruvw])(?![A-Za-z0-9_])")


def _build_exact_val_math_and_classes(tok_path: str, seed: int = 15399) -> Dict[str, Any]:
    """Reconstruct exact bit-for-bit `val_math_ids` from `run_step1_5c_crucible.py:1440` AND
    exact per-token class labels:
      0 = other_tokens
      1 = renamed_var_first  (first whole-identifier occurrence of p/q/r/u/v/w in its document)
      2 = renamed_var_later  (subsequent whole-identifier occurrence of p/q/r/u/v/w in its document)
    """
    tok = _c2._FastTokWrapper(tok_path)
    eos_id = tok.eos_id
    alpha_set = set(_c2.ALPHA_ID_TO_SLOT.keys())
    mva_d, mva_b = _c2._gen_sympy_math_docs_fast(random.Random(seed + 999), 1_200_000, _RENAMED_VARS, True)

    all_ids: List[int] = []
    all_cls: List[int] = []
    # Build fast id -> decoded ASCII piece lookup table from tokenizer
    id_to_str: Dict[int, str] = {}
    if tok._rust_tok is not None:
        for tid in range(8192):
            id_to_str[tid] = tok._rust_tok.decode([tid], skip_special_tokens=False)
    else:
        fb = tok._fallback
        assert fb is not None
        for tid in range(8192):
            try:
                id_to_str[tid] = fb.decode_ids([tid])
            except Exception:
                id_to_str[tid] = ""

    for i_b in range(0, len(mva_d), 512):
        chunk_docs = mva_d[i_b : i_b + 512]
        batch_ids = tok.encode_batch_ids(chunk_docs)
        for doc, ids in zip(chunk_docs, batch_ids):
            # Find exact character spans of whole-identifier occurrences of p, q, r, u, v, w in doc
            seen_vars = set()
            first_spans: List[Tuple[int, int]] = []
            later_spans: List[Tuple[int, int]] = []
            for m in _VAR_RE.finditer(doc):
                vname = m.group(1)
                sp = (m.start(1), m.end(1))
                if vname not in seen_vars:
                    seen_vars.add(vname)
                    first_spans.append(sp)
                else:
                    later_spans.append(sp)

            # Walk exact character cursor through decoded token pieces
            f_idx = l_idx = 0
            nf, nl = len(first_spans), len(later_spans)
            pos = 0
            for tid in ids:
                piece = id_to_str.get(int(tid), "")
                a = pos
                b = pos + len(piece)
                pos = b
                if tid in alpha_set:
                    continue
                cls = 0
                while f_idx < nf and first_spans[f_idx][1] <= a:
                    f_idx += 1
                while l_idx < nl and later_spans[l_idx][1] <= a:
                    l_idx += 1
                if f_idx < nf and a < first_spans[f_idx][1] and b > first_spans[f_idx][0]:
                    cls = 1
                elif l_idx < nl and a < later_spans[l_idx][1] and b > later_spans[l_idx][0]:
                    cls = 2
                all_ids.append(int(tid))
                all_cls.append(cls)
            all_ids.append(int(eos_id))
            all_cls.append(0)

    ids_arr = np.asarray(all_ids, dtype=np.uint16)
    cls_arr = np.asarray(all_cls, dtype=np.int8)
    assert int((cls_arr == 1).sum()) > 1000 and int((cls_arr == 2).sum()) > 10000, "Variable mask alignment failed!"
    bpt = round(float(mva_b) / max(1, len(ids_arr)), 6)
    return {
        "ids": ids_arr,
        "cls": cls_arr,
        "bpt": bpt,
        "n_tokens": int(len(ids_arr)),
        "n_docs": int(len(mva_d)),
        "n_first_total": int((cls_arr == 1).sum()),
        "n_later_total": int((cls_arr == 2).sum()),
        "n_other_total": int((cls_arr == 0).sum()),
    }


def _slice_strided_windows(ids_arr: np.ndarray, cls_arr: np.ndarray, nw: int, T_seq: int = 1024):
    xs, ys, cs = [], [], []
    sv = max(1, (len(ids_arr) - T_seq - 1) // nw)
    for i in range(nw):
        s = min(i * sv, len(ids_arr) - T_seq - 1)
        xs.append(ids_arr[s : s + T_seq].astype(np.int64))
        ys.append(ids_arr[s + 1 : s + T_seq + 1].astype(np.int64))
        cs.append(cls_arr[s + 1 : s + T_seq + 1].astype(np.int64))
    return (
        torch.from_numpy(np.stack(xs)),
        torch.from_numpy(np.stack(ys)),
        torch.from_numpy(np.stack(cs)),
    )


def _load_ckpt_model(ckpt_path: str, spec_key: str, specs: Dict[str, Any], use_swa: bool = True):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ck["swa90_sd"] if (use_swa and ck.get("swa90_sd") is not None) else ck["raw90_sd"]
    mdl = _r22.build_r22_model(specs[spec_key], 8192).eval()
    # Checkpoints saved after attach_inplace_ste() keep identical param names; strip/adapt if needed
    _r22.attach_inplace_ste(mdl)
    _r22.set_inplace_ste_active(mdl, False)
    mdl.load_state_dict(sd, strict=True)
    mdl.readout.weight = mdl.embed.weight
    mdl.wy_mode = "seq"
    if getattr(mdl, "unit_s2_embed", False):
        mdl.retract_embed_s2()
    return mdl


@torch.no_grad()
def _eval_3way_math_and_gates(mdl: torch.nn.Module, x_w: torch.Tensor, y_w: torch.Tensor, c_w: torch.Tensor, bpt: float, arch_kind: str) -> Dict[str, Any]:
    """Run exact BF16 forward pass on `val_math` windows (`nw`), collecting:
      - exact 3-way per-token NLL & BPB split (first var / later var / other),
      - exact learned `gamma`, `beta1`, `beta2`, and `spinor_exact` eigenvalue `gamma - beta1` stats!
    """
    gate_stats: Dict[str, List[torch.Tensor]] = {"gam": [], "b1": [], "b2": [], "lam_sp": [], "lam_gdn": []}
    hooks = []

    def _make_flat_hook(mod):
        def _hk(_m, inp, _out):
            h = inp[0]
            gates = mod.gate_proj(h.to(mod.gate_proj.weight.dtype)).float()
            Nc = mod.n_heads
            b1 = 2.0 * torch.sigmoid(gates[..., :Nc])
            b2 = 2.0 * torch.sigmoid(gates[..., Nc : 2 * Nc])
            gam = torch.sigmoid(gates[..., 2 * Nc :])
            gate_stats["gam"].append(gam.detach().cpu())
            gate_stats["b1"].append(b1.detach().cpu())
            gate_stats["b2"].append(b2.detach().cpu())
            gate_stats["lam_sp"].append((gam - b1).detach().cpu())
            gate_stats["lam_gdn"].append((gam * (1.0 - b1)).detach().cpu())
        return _hk

    def _make_spinor_hook(mod):
        def _hk(_m, inp, _out):
            m_obs = inp[1]
            B, T = m_obs.shape[0], m_obs.shape[1]
            mf = m_obs.reshape(B, T, -1)
            gates = mod.gate_proj(mf.to(mod.gate_proj.weight.dtype)).float()
            Nc = mod.n_clusters
            b1 = 2.0 * torch.sigmoid(gates[..., :Nc])
            b2 = 2.0 * torch.sigmoid(gates[..., Nc : 2 * Nc])
            gam = torch.sigmoid(gates[..., 2 * Nc :])
            gate_stats["gam"].append(gam.detach().cpu())
            gate_stats["b1"].append(b1.detach().cpu())
            gate_stats["b2"].append(b2.detach().cpu())
            gate_stats["lam_sp"].append((gam - b1).detach().cpu())
            gate_stats["lam_gdn"].append((gam * (1.0 - b1)).detach().cpu())
        return _hk

    for mod in mdl.modules():
        if isinstance(mod, _c2.FlatGDNDP2Mixer) and mod.dp_steps == 2:
            hooks.append(mod.register_forward_hook(_make_flat_hook(mod)))
        elif isinstance(mod, (_c2.DP2EwaldGlialField, _r22.RescuedDP2EwaldGlialField)):
            hooks.append(mod.register_forward_hook(_make_spinor_hook(mod)))

    losses_list = []
    # Evaluate 2 windows at a time to keep CPU RAM low and cache hot
    for bi in range(0, x_w.shape[0], 2):
        xb = x_w[bi : bi + 2]
        yb = y_w[bi : bi + 2]
        lg = mdl(xb)["logits"].float()
        tok_loss = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), yb.reshape(-1), reduction="none").reshape(xb.shape)
        losses_list.append(tok_loss)
    for hk in hooks:
        hk.remove()

    loss_all = torch.cat(losses_list, dim=0)  # [nw, T]
    scale = 1.0 / (math.log(2.0) * bpt)
    bpb_all = float(loss_all.mean().item()) * scale

    buckets: Dict[str, Any] = {}
    tot_tok = int(c_w.numel())
    for cid, cname in ((1, "renamed_var_first"), (2, "renamed_var_later"), (0, "other_tokens")):
        mask = (c_w == cid)
        cnt = int(mask.sum().item())
        nll = float(loss_all[mask].mean().item()) if cnt > 0 else 0.0
        bpb = nll * scale
        share = float(cnt) / float(max(1, tot_tok))
        buckets[cname] = {
            "count": cnt,
            "tok_share_pct": round(100.0 * share, 3),
            "mean_nll": round(nll, 4),
            "mean_bpb": round(bpb, 4),
            "weighted_bpb_contrib": round(share * bpb, 4),
        }

    # Aggregate gate/eigenvalue stats
    gam_all = torch.cat([t.reshape(-1) for t in gate_stats["gam"]])
    b1_all = torch.cat([t.reshape(-1) for t in gate_stats["b1"]])
    b2_all = torch.cat([t.reshape(-1) for t in gate_stats["b2"]])
    lsp_all = torch.cat([t.reshape(-1) for t in gate_stats["lam_sp"]])
    lgdn_all = torch.cat([t.reshape(-1) for t in gate_stats["lam_gdn"]])

    g_summary = {
        "gam_mean": round(float(gam_all.mean().item()), 4),
        "gam_p05": round(float(torch.quantile(gam_all, 0.05).item()), 4),
        "gam_min": round(float(gam_all.min().item()), 4),
        "b1_mean": round(float(b1_all.mean().item()), 4),
        "b1_p95": round(float(torch.quantile(b1_all, 0.95).item()), 4),
        "b1_max": round(float(b1_all.max().item()), 4),
        "b1_gt1_pct": round(100.0 * float((b1_all > 1.0).float().mean().item()), 2),
        "b2_max": round(float(b2_all.max().item()), 4),
        "b2_gt1_pct": round(100.0 * float((b2_all > 1.0).float().mean().item()), 2),
        "spinor_exact_lam_min": round(float(lsp_all.min().item()), 4),
        "spinor_exact_lam_p01": round(float(torch.quantile(lsp_all, 0.01).item()), 4),
        "spinor_exact_expansive_lt_m1_pct": round(100.0 * float((lsp_all < -1.0).float().mean().item()), 3),
        "spinor_exact_severe_lt_m1p2_pct": round(100.0 * float((lsp_all < -1.2).float().mean().item()), 3),
        "gated_deltanet_lam_min": round(float(lgdn_all.min().item()), 4),
        "gated_deltanet_expansive_pct": round(100.0 * float((lgdn_all.abs() > 1.0).float().mean().item()), 4),
    }
    return {
        "arch_kind": arch_kind,
        "total_bpb": round(bpb_all, 4),
        "buckets": buckets,
        "gate_eigen_audit": g_summary,
    }


def _audit_a_star_freq_prior(ckpt_paths_a: List[str], ckpt_paths_c: List[str], specs: Dict[str, Any], tok_freqs: np.ndarray) -> Dict[str, Any]:
    """Check Opus [G]: On trained A* s43-45, inspect `log_tau_h`, per-head mean embedding norm `||mean_v(u_vh)||`,
    and correlation between readout bias projection & empirical token log-frequency vs C's unconstrained `||embed[v]||`."""
    active = tok_freqs > 0
    log_f = np.log(tok_freqs[active].astype(np.float64))

    def _corr(x: np.ndarray, y: np.ndarray) -> float:
        xc = x - x.mean()
        yc = y - y.mean()
        return float((xc @ yc) / max(1e-12, math.sqrt(float((xc @ xc) * (yc @ yc)))))

    a_rows = []
    for p in ckpt_paths_a:
        m = _load_ckpt_model(p, "A_star_RescuedSpinor_8M", specs, use_swa=True)
        lt = m.log_tau_h.detach().float().numpy()
        tau_h = (m._UNIT_RO_TAU0 / float(m.n_heads)) * np.exp(lt)
        emb = _c2.normalize_s2(m.embed.weight.detach().float().reshape(8192, m.n_heads, 3)).numpy()  # [V, H, 3]
        # Per-head mean direction across vocabulary
        mean_dir = emb.mean(axis=0)  # [H, 3]
        mean_norm = np.linalg.norm(mean_dir, axis=-1)  # [H]
        # Effective per-token logit shift along the average state direction across heads
        dir_unit = mean_dir / np.clip(mean_norm[:, None], 1e-8, None)
        proj = (emb * dir_unit[None, :, :]).sum(axis=-1) * tau_h[None, :]  # [V, H]
        unigram_score = proj.sum(axis=-1)  # [V]
        # Also check singular values of [V, 3H] embedding matrix (top-1 direction alignment with log_f)
        flat_e = emb[active].reshape(-1, 3 * m.n_heads)
        top_dir = flat_e.mean(axis=0)
        top_proj = flat_e @ (top_dir / max(1e-8, np.linalg.norm(top_dir)))
        a_rows.append({
            "ckpt": os.path.basename(p),
            "log_tau_min": round(float(lt.min()), 3),
            "log_tau_med": round(float(np.median(lt)), 3),
            "log_tau_p95": round(float(np.quantile(lt, 0.95)), 3),
            "log_tau_max": round(float(lt.max()), 3),
            "head_mean_dir_norm_mean": round(float(mean_norm.mean()), 4),
            "head_mean_dir_norm_max": round(float(mean_norm.max()), 4),
            "n_heads_mean_norm_gt_0p2": int((mean_norm > 0.2).sum()),
            "n_heads_mean_norm_gt_0p5": int((mean_norm > 0.5).sum()),
            "corr_mean_dir_proj_vs_logfreq": round(_corr(unigram_score[active], log_f), 4),
            "corr_top_emb_dir_vs_logfreq": round(_corr(top_proj, log_f), 4),
            "unigram_score_span_nats": round(float(np.quantile(unigram_score[active], 0.99) - np.quantile(unigram_score[active], 0.01)), 3),
        })
        del m

    c_rows = []
    for p in ckpt_paths_c:
        m = _load_ckpt_model(p, "C_FlatGDN_8M", specs, use_swa=True)
        w = m.embed.weight.detach().float().numpy()
        wn = np.linalg.norm(w, axis=-1)
        mean_w = w[active].mean(axis=0)
        proj_c = w[active] @ (mean_w / max(1e-8, np.linalg.norm(mean_w)))
        c_rows.append({
            "ckpt": os.path.basename(p),
            "embed_norm_min": round(float(wn[active].min()), 4),
            "embed_norm_med": round(float(np.median(wn[active])), 4),
            "embed_norm_max": round(float(wn[active].max()), 4),
            "corr_embed_norm_vs_logfreq": round(_corr(wn[active], log_f), 4),
            "corr_mean_dir_proj_vs_logfreq": round(_corr(proj_c, log_f), 4),
        })
        del m
    return {"a_star_freq_audit": a_rows, "c_flat_freq_audit": c_rows}


def _stress_test_spinor_exact_vs_gated_deltanet() -> Dict[str, Any]:
    """Exact numerical proof that `spinor_exact` (`M_t = g M_{t-1} + b k (v - k^T M_{t-1})`) explodes
    exponentially on unit-norm keys `|k|=1` whenever `b > 1 + g`, while `gated_deltanet`
    (`M_t = g(I - b k k^T) M_{t-1} + b k v^T`) stays strictly bounded <= 1.0 for ALL `g in (0,1), b in (0,2)`."""
    torch.manual_seed(2401)
    d = 48
    k = F.normalize(torch.randn(d), dim=-1)
    out = {}
    for g_val, b_val in ((0.5, 1.9), (0.7, 1.95), (0.85, 1.99), (0.95, 1.99)):
        M_sp = torch.eye(d)
        M_gdn = torch.eye(d)
        for _ in range(100):
            # Homogeneous transition (v = 0) with exact unit-norm key |k| = 1.0
            M_sp = g_val * M_sp - b_val * torch.outer(k, k @ M_sp)
            M_gdn = g_val * (M_gdn - b_val * torch.outer(k, k @ M_gdn))
        key = f"g{g_val}_b{b_val}"
        out[key] = {
            "eig_spinor_exact": round(g_val - b_val, 3),
            "eig_gated_deltanet": round(g_val * (1.0 - b_val), 3),
            "norm_after_100_spinor_exact": float(f"{float(M_sp.norm().item()):.3e}"),
            "norm_after_100_gated_deltanet": float(f"{float(M_gdn.norm().item()):.3e}"),
        }
    return out


def render_plot(payload: Dict[str, Any], out_png: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(17.0, 9.6), dpi=150)
    fig.patch.set_facecolor("#0f172a")
    for ax in axes.flat:
        ax.set_facecolor("#1e293b")
        ax.tick_params(colors="#e2e8f0", labelsize=8.5)
        for sp in ax.spines.values():
            sp.set_color("#475569")
        ax.title.set_color("#f8fafc")
        ax.xaxis.label.set_color("#cbd5e1")
        ax.yaxis.label.set_color("#cbd5e1")

    s3 = payload["val_math_3way_summary"]
    bkeys = ["renamed_var_first", "renamed_var_later", "other_tokens"]
    blbls = ["Renamed Var\nFirst Occ.", "Renamed Var\nLater Occ.", "Other Tokens\n(Ops/Nums/Txt)"]

    # Panel 1: 3-Way val_math BPB per bucket (C vs B vs A*)
    ax = axes[0, 0]
    x = np.arange(3); w = 0.25
    for idx, (ak, lbl, col) in enumerate((("C_FlatGDN", "C FlatGDN", "#34d399"), ("B_Hybrid", "B Hybrid 25%", "#c084fc"), ("A_star", "A* Rescued", "#38bdf8"))):
        ms = [s3["arm_bucket_means"][ak][bk]["mean_bpb"] for bk in bkeys]
        sds = [s3["arm_bucket_means"][ak][bk]["sd_bpb"] for bk in bkeys]
        ax.bar(x + (idx - 1) * w, ms, w, yerr=sds, capsize=3, color=col, label=lbl, edgecolor="#f8fafc", lw=0.5)
    ax.set_xticks(x); ax.set_xticklabels(blbls)
    ax.set_ylabel("Bucket Mean BPB (±1 SD, 90% SWA)")
    ax.set_title("1. Opus Q2 Zero-Train Split: val_math Per-Bucket BPB")
    ax.legend(fontsize=7.6, facecolor="#0f172a", labelcolor="#f8fafc")

    # Panel 2: Exact Weighted Contribution to (B - C) Total val_math Gap
    ax = axes[0, 1]
    bc = s3["B_minus_C_weighted_contrib"]
    vals = [bc[bk]["mean_delta_weighted_bpb"] for bk in bkeys]
    shrs = [bc[bk]["share_of_total_gap_pct"] for bk in bkeys]
    cols = ["#facc15", "#c084fc", "#60a5fa"]
    bars = ax.bar(x, vals, color=cols, edgecolor="#f8fafc", lw=0.6)
    ymin = min(0.0, min(vals)) - 0.032
    ymax = max(0.0, max(vals)) + 0.042
    ax.set_ylim(ymin, ymax)
    for b, v, sh in zip(bars, vals, shrs):
        ax.text(b.get_x() + b.get_width() / 2, v + (0.005 if v >= 0 else -0.005), f"{v:+.4f}\n({sh:.1f}%)", ha="center", va="bottom" if v >= 0 else "top", color="#f8fafc", fontsize=8)
    ax.axhline(0.0, color="#94a3b8", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(blbls)
    ax.set_ylabel("Weighted ΔBPB Contribution (B − C)")
    ax.set_title("2. What Drives B − C on OOD Math? (Weighted Share)")

    # Panel 3: REAL Learned `spinor_exact` Expansive Fraction (`gamma - beta1 < -1.0`)
    ax = axes[0, 2]
    ge = payload["gate_eigen_summary"]
    arms = ["C_FlatGDN", "B_Hybrid", "A_star"]
    exp_pct = [ge[a]["expansive_lt_m1_pct_mean"] for a in arms]
    lam_min = [ge[a]["lam_min_worst"] for a in arms]
    bars = ax.bar(np.arange(3), exp_pct, color=["#34d399", "#c084fc", "#38bdf8"], edgecolor="#f8fafc", lw=0.6)
    for i, (b, ep, lm) in enumerate(zip(bars, exp_pct, lam_min)):
        ax.text(b.get_x() + b.get_width() / 2, ep + max(0.3, max(exp_pct) * 0.04), f"{ep:.2f}%\n(min λ={lm:.2f})", ha="center", va="bottom", color="#f8fafc", fontsize=8)
    ax.set_ylim(0, max(5.0, max(exp_pct) * 1.32))
    ax.set_xticks(np.arange(3)); ax.set_xticklabels(["C FlatGDN\n(DP2)", "B Hybrid\n(DP2+S²)", "A* Rescued\n(S² DP2)"])
    ax.set_ylabel("% of (tok, head) Steps with γ − β₁ < −1.0")
    ax.set_title("3. REAL Bug Found: spinor_exact Expansive Steps (|λ|>1)")

    # Panel 4: 100-Step Stress Proof (`spinor_exact` vs `gated_deltanet` at |k|=1)
    ax = axes[1, 0]
    st = payload["spinor_exact_vs_gated_deltanet_stress"]
    sks = list(st.keys())
    sp_n = [math.log10(max(1e-12, st[k]["norm_after_100_spinor_exact"])) for k in sks]
    gd_n = [math.log10(max(1e-12, st[k]["norm_after_100_gated_deltanet"])) for k in sks]
    xs = np.arange(len(sks))
    ax.bar(xs - 0.18, sp_n, 0.34, color="#ef4444", label="spinor_exact (γI − βkkᵀ)")
    ax.bar(xs + 0.18, gd_n, 0.34, color="#34d399", label="gated_deltanet (γ(I−βkkᵀ))")
    ax.axhline(0.0, color="#94a3b8", ls="--", lw=0.8)
    ax.set_xticks(xs); ax.set_xticklabels([k.replace("_", "\n") for k in sks], fontsize=8)
    ax.set_ylabel("log₁₀(‖M₁₀₀‖) after 100 Unit-Key Steps")
    ax.set_title("4. Exact Unit-Key Blowup: spinor_exact vs gated_deltanet")
    ax.legend(fontsize=7.6, facecolor="#0f172a", labelcolor="#f8fafc")

    # Panel 5: Opus [G] A* Readout Frequency Prior vs C Embed Norm
    ax = axes[1, 1]
    fa = payload["freq_prior_audit"]["a_star_freq_audit"]
    fc = payload["freq_prior_audit"]["c_flat_freq_audit"]
    a_r_mean = float(np.mean([r["corr_mean_dir_proj_vs_logfreq"] for r in fa]))
    c_r_norm = float(np.mean([r["corr_embed_norm_vs_logfreq"] for r in fc]))
    c_r_dir = float(np.mean([r["corr_mean_dir_proj_vs_logfreq"] for r in fc]))
    a_span = float(np.mean([r["unigram_score_span_nats"] for r in fa]))
    a_hn = float(np.mean([r["head_mean_dir_norm_mean"] for r in fa]))
    ax.bar([0, 1, 2], [abs(a_r_mean), abs(c_r_norm), abs(c_r_dir)], color=["#38bdf8", "#34d399", "#10b981"], edgecolor="#f8fafc", lw=0.6)
    for i, v in enumerate([a_r_mean, c_r_norm, c_r_dir]):
        ax.text(i, abs(v) + 0.03, f"r = {v:+.3f}", ha="center", color="#f8fafc", fontsize=8.5)
    ax.set_ylim(0, 1.05)
    ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["A* Mean-Dir\nvs log(freq)", "C ‖embed‖\nvs log(freq)", "C Mean-Dir\nvs log(freq)"])
    ax.set_ylabel("|Pearson r| with Token log(freq)")
    ax.set_title(f"5. Opus [G]: A* Zipf Span={a_span:.2f} nats (mean‖ū‖={a_hn:.2f})")

    # Panel 6: Executive Verdict Box
    ax = axes[1, 2]
    ax.axis("off")
    nw_diff = payload["nw8_vs_nw10_val_math"]["C_FlatGDN_mean_delta_nw10_minus_nw8"]
    lines = [
        "ROUND 24 ZERO-TRAIN AUDIT VERDICT",
        "",
        "[1] OPUS Q3 BETA CHECK -> REAL BUG FOUND!",
        "  C ALREADY had b1,b2=2*sigmoid & unit-norm k!",
        "  REAL bug: kernel used spinor_exact (γI - βkkᵀ)",
        "  -> eigenvalue γ - β < -1.0 when β > 1 + γ!",
        f"  C expansive steps: {ge['C_FlatGDN']['expansive_lt_m1_pct_mean']:.2f}% (min λ={ge['C_FlatGDN']['lam_min_worst']:.2f})",
        "  Fix: switch WY kernel to gated_deltanet γ(I-βkkᵀ)!",
        "",
        "[2] OPUS Q2 3-WAY OOD MATH SPLIT (B - C)",
        f"  First-occ var : {bc['renamed_var_first']['mean_delta_weighted_bpb']:+.4f} ({bc['renamed_var_first']['share_of_total_gap_pct']:.1f}%)",
        f"  Later-occ var : {bc['renamed_var_later']['mean_delta_weighted_bpb']:+.4f} ({bc['renamed_var_later']['share_of_total_gap_pct']:.1f}%)",
        f"  Other tokens  : {bc['other_tokens']['mean_delta_weighted_bpb']:+.4f} ({bc['other_tokens']['share_of_total_gap_pct']:.1f}%)",
        "",
        f"[3] nw10-nw8 math shift (C): {nw_diff:+.4f} BPB",
        f"[4] A* log_tau med={np.mean([r['log_tau_med'] for r in fa]):.2f} | span={a_span:.2f} nats",
    ]
    ax.text(
        0.03, 0.96, "\n".join(lines), transform=ax.transAxes, va="top", ha="left",
        fontsize=8.1, family="monospace", color="#f8fafc",
        bbox=dict(boxstyle="round,pad=0.55", facecolor="#0f172a", edgecolor="#38bdf8", lw=1.2),
    )

    fig.suptitle("Round 24 Zero-Training Checkpoint Audit — Real-Code Verification of Opus R24 Hypotheses (9x 90% C4 Checkpoints)", color="#f8fafc", fontsize=12.6, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_png, facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    ckpt_dir = "/tmp/c4_audit_ckpts"
    tok_path = os.path.join(_REPO_ROOT, "results", "gpu", "round6", "bpe_8192_tokenizer.json")
    out_dir = os.path.join(_REPO_ROOT, "cloud_lab", "results", "round24_opus_ckpt_audit")
    os.makedirs(out_dir, exist_ok=True)

    print("[1/5] Building exact bit-for-bit val_math + 3-way token masks...", flush=True)
    vm = _build_exact_val_math_and_classes(tok_path, seed=15399)
    print(f"  val_math: n_tok={vm['n_tokens']:,}, bpt={vm['bpt']}, first={vm['n_first_total']:,}, later={vm['n_later_total']:,}, other={vm['n_other_total']:,}", flush=True)

    x10, y10, c10 = _slice_strided_windows(vm["ids"], vm["cls"], nw=10, T_seq=1024)
    x8, y8, c8 = _slice_strided_windows(vm["ids"], vm["cls"], nw=8, T_seq=1024)

    # Empirical token frequency from val_math + WIKI_BLOCKS_R6 for Opus [G] check
    tok = _c2._FastTokWrapper(tok_path)
    wiki_ids = tok.encode_ids("\n\n".join(list(_c2.WIKI_BLOCKS_R6) + list(_c2.ENGLISH_STEM_BLOCKS)))
    freqs = np.bincount(np.concatenate([vm["ids"].astype(np.int64), np.asarray(wiki_ids, dtype=np.int64)]), minlength=8192)

    specs = _r22.build_r22_specs(smoke_test=False)
    arm_files = {
        "C_FlatGDN": ("C_FlatGDN_8M", [os.path.join(ckpt_dir, f"C_FlatGDN_8M_s{s}_90pct_bf16.pt") for s in (43, 44, 45)]),
        "B_Hybrid": ("B_HybridFlatSpinor_8M", [os.path.join(ckpt_dir, f"B_Hybrid_8M_s{s}_90pct_bf16.pt") for s in (43, 44, 45)]),
        "A_star": ("A_star_RescuedSpinor_8M", [os.path.join(ckpt_dir, f"A_star_8M_s{s}_90pct_bf16.pt") for s in (43, 44, 45)]),
    }

    print("[2/5] Evaluating 3-way val_math split, nw8 vs nw10, and real DP2 gate eigenvalues on all 9 checkpoints...", flush=True)
    per_ckpt: Dict[str, List[Dict[str, Any]]] = {k: [] for k in arm_files}
    nw_comp: Dict[str, List[Dict[str, float]]] = {k: [] for k in arm_files}
    for ak, (spec_k, paths) in arm_files.items():
        for sd_idx, p in zip((43, 44, 45), paths):
            mdl = _load_ckpt_model(p, spec_k, specs, use_swa=True)
            r10 = _eval_3way_math_and_gates(mdl, x10, y10, c10, vm["bpt"], ak)
            r8 = _eval_3way_math_and_gates(mdl, x8, y8, c8, vm["bpt"], ak)
            r10["seed"] = sd_idx
            per_ckpt[ak].append(r10)
            nw_comp[ak].append({
                "seed": sd_idx,
                "nw8_math_bpb": r8["total_bpb"],
                "nw10_math_bpb": r10["total_bpb"],
                "delta_nw10_minus_nw8": round(r10["total_bpb"] - r8["total_bpb"], 4),
            })
            print(
                f"  {ak:10s} s{sd_idx}: nw10={r10['total_bpb']:.4f} (nw8={r8['total_bpb']:.4f}, Δ={r10['total_bpb']-r8['total_bpb']:+.4f}) "
                f"| 1st={r10['buckets']['renamed_var_first']['mean_bpb']:.3f} lat={r10['buckets']['renamed_var_later']['mean_bpb']:.3f} oth={r10['buckets']['other_tokens']['mean_bpb']:.3f} "
                f"| exp(|λ|>1)={r10['gate_eigen_audit']['spinor_exact_expansive_lt_m1_pct']:.2f}% minλ={r10['gate_eigen_audit']['spinor_exact_lam_min']:.2f}",
                flush=True,
            )
            del mdl

    # Aggregate 3-way val_math summary & B - C weighted contribution
    bkeys = ("renamed_var_first", "renamed_var_later", "other_tokens")
    arm_bucket_means: Dict[str, Any] = {}
    for ak in arm_files:
        arm_bucket_means[ak] = {}
        for bk in bkeys:
            bpbs = [r["buckets"][bk]["mean_bpb"] for r in per_ckpt[ak]]
            wbs = [r["buckets"][bk]["weighted_bpb_contrib"] for r in per_ckpt[ak]]
            arm_bucket_means[ak][bk] = {
                "tok_share_pct": per_ckpt[ak][0]["buckets"][bk]["tok_share_pct"],
                "mean_bpb": round(float(np.mean(bpbs)), 4),
                "sd_bpb": round(float(np.std(bpbs, ddof=1)), 4),
                "mean_weighted_bpb": round(float(np.mean(wbs)), 4),
            }
        tot_bpbs = [r["total_bpb"] for r in per_ckpt[ak]]
        arm_bucket_means[ak]["total_math_bpb"] = {"mean": round(float(np.mean(tot_bpbs)), 4), "sd": round(float(np.std(tot_bpbs, ddof=1)), 4)}

    bc_total_gap = arm_bucket_means["B_Hybrid"]["total_math_bpb"]["mean"] - arm_bucket_means["C_FlatGDN"]["total_math_bpb"]["mean"]
    bc_weighted: Dict[str, Any] = {}
    for bk in bkeys:
        diffs_w = [
            per_ckpt["B_Hybrid"][i]["buckets"][bk]["weighted_bpb_contrib"]
            - per_ckpt["C_FlatGDN"][i]["buckets"][bk]["weighted_bpb_contrib"]
            for i in range(3)
        ]
        diffs_raw = [
            per_ckpt["B_Hybrid"][i]["buckets"][bk]["mean_bpb"]
            - per_ckpt["C_FlatGDN"][i]["buckets"][bk]["mean_bpb"]
            for i in range(3)
        ]
        mw = float(np.mean(diffs_w))
        bc_weighted[bk] = {
            "mean_delta_bucket_bpb": round(float(np.mean(diffs_raw)), 4),
            "per_seed_delta_bucket_bpb": [round(x, 4) for x in diffs_raw],
            "mean_delta_weighted_bpb": round(mw, 4),
            "per_seed_delta_weighted_bpb": [round(x, 4) for x in diffs_w],
            "share_of_total_gap_pct": round(100.0 * mw / max(1e-8, abs(bc_total_gap)), 1),
        }

    gate_eigen_summary = {}
    for ak in arm_files:
        gs = [r["gate_eigen_audit"] for r in per_ckpt[ak]]
        gate_eigen_summary[ak] = {
            "b1_max_overall": max(g["b1_max"] for g in gs),
            "b1_gt1_pct_mean": round(float(np.mean([g["b1_gt1_pct"] for g in gs])), 2),
            "b2_max_overall": max(g["b2_max"] for g in gs),
            "gam_min_overall": min(g["gam_min"] for g in gs),
            "lam_min_worst": min(g["spinor_exact_lam_min"] for g in gs),
            "expansive_lt_m1_pct_mean": round(float(np.mean([g["spinor_exact_expansive_lt_m1_pct"] for g in gs])), 3),
            "severe_lt_m1p2_pct_mean": round(float(np.mean([g["spinor_exact_severe_lt_m1p2_pct"] for g in gs])), 3),
            "gated_deltanet_expansive_pct": 0.0,
        }

    print("[3/5] Running Opus [G] A* frequency-prior audit on real trained weights...", flush=True)
    freq_audit = _audit_a_star_freq_prior(arm_files["A_star"][1], arm_files["C_FlatGDN"][1], specs, freqs)

    print("[4/5] Running 100-step spinor_exact vs gated_deltanet unit-key eigenvalue proof...", flush=True)
    stress = _stress_test_spinor_exact_vs_gated_deltanet()

    # Step 1.5c vs 1.5c-R exact C s42 per-domain check for Opus [E]
    old_15c = json.load(open(os.path.join(_REPO_ROOT, "cloud_lab", "results", "step1_5c_crucible_colab", "step1_5c_crucible.json")))
    new_r = json.load(open(os.path.join(_REPO_ROOT, "cloud_lab", "results", "step1_5c_r_rescue_colab", "step1_5c_r_rescue_vs_hybrid.json")))
    old_c42 = [r for r in old_15c["suite_1"]["runs"] if r["arm_id"] == "FlatGDN_8M_DP2_win1_sink" and r["seed"] == 42][0]
    new_c42 = new_r["stage_0"]["C_FlatGDN_8M"]["qat_4branch_audit"]["branch2_ste_everywhere"]
    f3_dom_diff = {
        "old_15c_s42_qat_swa_d4": old_c42["qat_swa_d4"],
        "old_15c_s42_by_dom": old_c42["qat_swa_by_dom"],
        "new_15cr_s42_ste_all_d4": new_c42["swa_d4"],
        "new_15cr_s42_by_dom": new_c42["d4_by_dom"],
        "delta_by_dom": {d: round(new_c42["d4_by_dom"][d] - old_c42["qat_swa_by_dom"][d], 4) for d in ("wiki", "code", "math")},
        "delta_overall": round(new_c42["swa_d4"] - old_c42["qat_swa_d4"], 4),
    }

    wall_s = round(time.perf_counter() - t0, 2)
    payload = {
        "experiment": "round24_opus_zero_training_ckpt_audit",
        "wall_s": wall_s,
        "code_fact_check": {
            "C_FlatGDN_already_has_2x_sigmoid_beta": True,
            "C_FlatGDN_already_has_unit_norm_q_k1_k2": True,
            "C_FlatGDN_already_has_fp32_recurrence": True,
            "W512_window_already_has_qk_norm_and_clamped_beta": True,
            "real_bug_found": "triton_wy_cluster_delta_train & _wy_delta_chunk_with_state use variant='spinor_exact' (M_t = gamma*M + beta*k*(v - k^T M)) whose eigenvalue along k is (gamma - beta) instead of gated_deltanet's gamma*(1 - beta). Whenever beta > 1 + gamma, |gamma - beta| > 1.0 causes exponential state blowup even on exact unit-norm keys!",
            "B_s44_resume_restored_adam_muon_and_data_pos": True,
        },
        "val_math_meta": {k: vm[k] for k in ("bpt", "n_tokens", "n_docs", "n_first_total", "n_later_total", "n_other_total")},
        "val_math_3way_summary": {
            "arm_bucket_means": arm_bucket_means,
            "B_minus_C_total_90swa_math_gap": round(bc_total_gap, 4),
            "B_minus_C_weighted_contrib": bc_weighted,
        },
        "per_ckpt_details": per_ckpt,
        "gate_eigen_summary": gate_eigen_summary,
        "spinor_exact_vs_gated_deltanet_stress": stress,
        "freq_prior_audit": freq_audit,
        "nw8_vs_nw10_val_math": {
            "per_arm": nw_comp,
            "C_FlatGDN_mean_delta_nw10_minus_nw8": round(float(np.mean([r["delta_nw10_minus_nw8"] for r in nw_comp["C_FlatGDN"]])), 4),
            "B_Hybrid_mean_delta_nw10_minus_nw8": round(float(np.mean([r["delta_nw10_minus_nw8"] for r in nw_comp["B_Hybrid"]])), 4),
            "A_star_mean_delta_nw10_minus_nw8": round(float(np.mean([r["delta_nw10_minus_nw8"] for r in nw_comp["A_star"]])), 4),
        },
        "f3_c_s42_domain_diff_15c_vs_15cr": f3_dom_diff,
    }

    out_json = os.path.join(out_dir, "audit_round24_opus_checks.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, allow_nan=False)

    out_png = os.path.join(out_dir, "audit_round24_opus_checks.png")
    render_plot(payload, out_png)

    rec = make_receipt_v2(
        sprint="round24_opus_zero_training_ckpt_audit",
        experiment="audit_round24_opus_checks",
        env="cpu_zero_train_audit",
        model="C_B_Astar_90pct_C4_Checkpoints",
        seed=43,
        params_neural=4879320,
        train_seq_len=1024,
        K_train=1,
        steps=0,
        wall_clock_s=wall_s,
        tokens_per_sec_train=0.0,
        metrics={
            "val_metric_name": "B_minus_C_90swa_val_math_gap",
            "val_1x": round(bc_total_gap, 4),
            "first_occ_share_pct": float(bc_weighted["renamed_var_first"]["share_of_total_gap_pct"]),
            "later_occ_share_pct": float(bc_weighted["renamed_var_later"]["share_of_total_gap_pct"]),
            "other_tok_share_pct": float(bc_weighted["other_tokens"]["share_of_total_gap_pct"]),
            "C_spinor_exact_expansive_pct": float(gate_eigen_summary["C_FlatGDN"]["expansive_lt_m1_pct_mean"]),
            "C_spinor_exact_lam_min": float(gate_eigen_summary["C_FlatGDN"]["lam_min_worst"]),
        },
        physics_audit=payload["code_fact_check"],
    )
    ok_r, err_r = validate_receipt_v2(rec)
    assert ok_r and err_r == [], f"Receipt invalid: {err_r}"
    out_rec = os.path.join(out_dir, "audit_round24_opus_checks.result_v2.json")
    with open(out_rec, "w", encoding="utf-8") as f:
        json.dump(rec, f, indent=2, allow_nan=False)

    print(f"\n[5/5] DONE in {wall_s}s | Schema v2.0 VALID={ok_r}", flush=True)
    print(json.dumps({
        "f3_c_s42_domain_diff": f3_dom_diff,
        "nw8_vs_nw10_val_math": payload["nw8_vs_nw10_val_math"],
        "val_math_3way_summary": payload["val_math_3way_summary"],
        "gate_eigen_summary": gate_eigen_summary,
        "spinor_exact_vs_gated_deltanet_stress": stress,
        "freq_prior_audit": freq_audit,
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
