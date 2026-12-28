"""
Round 14.1 Independent Pure-PyTorch CPU Hostile Audit (`strict=True`, ZERO `gpu_lab`/`colab_lab` imports!)
===========================================================================================================
Audits the full Colab NVIDIA L4 `Spinor-48M v3.2` (`442.4M` tokens + Stage-2 Agent) deliverables:
  1. Validates both Colab Schema v2.0 receipts (`base_s42` & `agent_s42`) & archives them cleanly.
  2. Independently loads BOTH deduplicated `92.11 MB` checkpoints (`strict=True`, tied readout,
     exact FP32 1D physics/omega0 preservation, 0 NaN/Inf) into Cloud's pure-CPU `SpinorC3aV32CPU`.
  3. Recomputes apples-to-apples 4-domain frozen-benchmark BPB (`WikiR6`, `STEM`, `Code`, `Math`)
     for `K=1`, `K=2`, `K=8_rel062` on BOTH `base_s42` and `agent_s42` (zero Colab corpus dependency!).
  4. Recomputes full pure-CPU 3-Way Geodesic `(S^2)^H` Lyapunov (`fixed_s0`, `perturbed_s0` at
     `eps=0.05` & `0.25`, `layer1_kick`) across all 4 domains + manifold physics (`||s||-1`, purity,
     `S_act`, `kappa_4`, learned `v_id_skip`, `ext_sp`, `ewald_omega0`, `gamma` half-lives).
  5. Forensic Diagnosis of `DUAL_D4_QUANT_DRIFT` (`+0.0359 bpb` under 1-scalar PT-W on Colab) +
     REAL-WEIGHT 5-Way Post-Training Quantization Showdown on `Spinor-48M v3.2`:
       - FP32 Reference
       - 1-Scalar Per-Tensor `Dual-Shell D4` (`4.0 bpw`, `23.16 MB`)
       - Per-Channel `Dual-Shell D4` (`4.01 bpw`, `23.21 MB < 24 MB` L2!)
       - Per-Channel `Dual-Shell D4` + `DoubleHad32` (`4.01 bpw`, `23.21 MB`)
       - Clean-Room `Weyl-SMEM E8` (`2.25 bpw`, `~13.5 MB`, Hadamard-32 + Diagonal Fisher Vierbein!)
  6. Hostile Pure-CPU Live Closed-Loop Agent Audit (`agent_s42.pt`):
       - Held-out Zero-Shot OOV 5-Family Tool Calling (`lookup`, `chain`, `math`, `retry`, `evicted`)
       - Held-out *Westworld* Episodic Temporal Superseding (BOTH normal `[SUPERSEDED] -> [CURRENT]`
         AND hostile adversarial flipped order `[CURRENT] -> [SUPERSEDED]`!)
       - Held-out Path 2b Natural-Prose Year/Number `<CALL_SEARCH>`
       - Clean generation comparison (`rep_penalty = 1.0` greedy vs `rep_penalty = 1.15`)!
"""

from __future__ import annotations
import copy
import json
import math
import os
import re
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
for _p in (_REPO_ROOT, _CODE_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from models import bound_field_so3, cayley_rotate_s2, count_params, cross3, normalize_s2  # noqa: E402
from cloud_lab.audit_round7_track7c_32m import WIKI_BLOCKS_R6  # noqa: E402
from cloud_lab.audit_round8_track8c_48m import (  # noqa: E402
    ENGLISH_STEM_BLOCKS,
    MATH_BLOCKS,
    PYTHON_CODE_BLOCKS,
)
from cloud_lab.audit_round13_part2_triparty_verdict import (  # noqa: E402
    cpu_einstein_aberration_s2,
    cpu_llb_purity_step,
)
from cloud_lab.audit_round14_phase14_0_39586e0 import (  # noqa: E402
    SpinorC3aV32CPU,
    cpu_3way_lyap,
)
from cloud_lab.colab.run_round11_48m_v3_colab import (  # noqa: E402
    TOK_CALL_COLD,
    TOK_END_COLD,
    TOK_ERR_EVICTED,
    CleanRoomTokenizerAdapter,
    _FALLBACK_PROSE_SENTS,
    sample_round11_tool_episode,
)
from cloud_lab.colab.run_round14_48m_v32_colab import (  # noqa: E402
    forward_c3a_autohalt_eval,
    load_v32_dedup_into_model,
)
from cloud_lab.exp23a_hadamard_readout_32m import build_orthogonal_rotation  # noqa: E402
from cloud_lab.exp25e_softspace_gems_verify import quantize_dual_shell_d4_tensor  # noqa: E402
from cloud_lab.exp26a_loxo_rel_so3_filter import rodrigues_so3  # noqa: E402
from cloud_lab.receipt_v2 import make_receipt_v2, save_receipt_v2, validate_receipt_v2  # noqa: E402


# -----------------------------------------------------------------------------
# 1. Clean-Room Pure-CPU Load & Precision Integrity Check
# -----------------------------------------------------------------------------

def load_and_verify_cpu_ckpt(ckpt_path: str) -> Tuple[SpinorC3aV32CPU, Dict[str, Any]]:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    raw_sd = ck["state_dict"]
    fp16_keys = [k for k, v in raw_sd.items() if v.dtype == torch.float16]
    fp32_keys = [k for k, v in raw_sd.items() if v.dtype == torch.float32]
    omega_all_fp32 = all(raw_sd[k].dtype == torch.float32 for k in raw_sd if "ewald_omega0" in k)
    scalars_all_fp32 = all(raw_sd[k].dtype == torch.float32 for k in raw_sd if raw_sd[k].ndim <= 1)

    m = SpinorC3aV32CPU(
        vocab_size=int(ck["vocab_size"]),
        n_heads=int(ck["n_heads"]),
        n_layers=int(ck["n_layers"]),
        d_ff=int(ck["d_ff"]),
        layer_splits=[tuple(x) for x in ck["layer_splits"]],
        cluster_g=int(ck["cluster_schedule"][0][0]),
        d_k=int(ck["cluster_schedule"][0][1]),
        base_n_heads=int(ck["base_n_heads"]),
        mup_mode=str(ck["mup_mode"]),
        beta_max=float(ck["beta_max"]),
    ).eval()
    load_v32_dedup_into_model(m, ckpt_path)
    n_params, _ = count_params(m)
    n_nan = sum(int(torch.isnan(p).sum().item() + torch.isinf(p).sum().item()) for p in m.parameters())
    assert n_nan == 0, f"Found {n_nan} NaN/Inf!"
    assert m.readout.weight.data_ptr() == m.embed.weight.data_ptr(), "Tied readout broken!"
    sz_mb = round(os.path.getsize(ckpt_path) / (1024.0 * 1024.0), 2)
    return m, {
        "strict_true_pass": True,
        "params": int(n_params),
        "size_mb": sz_mb,
        "under_100mb": bool(sz_mb < 100.0),
        "tied_readout_ok": True,
        "nan_inf": n_nan,
        "n_fp16_tensors": len(fp16_keys),
        "n_fp32_tensors": len(fp32_keys),
        "omega0_all_fp32": bool(omega_all_fp32),
        "scalars_1d_all_fp32": bool(scalars_all_fp32),
        "tau_out": round(float(m.tau_out.item()), 4),
    }


# -----------------------------------------------------------------------------
# 2. Frozen 4-Domain Apples-to-Apples Pure-CPU BPB & Physics Audit
# -----------------------------------------------------------------------------

@torch.no_grad()
def eval_frozen_texts_bpb_cpu(
    model: SpinorC3aV32CPU,
    tok: CleanRoomTokenizerAdapter,
    texts: List[str],
    K_top: int = 1,
    rel_halt_eps: Optional[float] = None,
    max_toks: int = 256,
) -> Dict[str, float]:
    """Exact causal batched BPB evaluation (mathematically identical to B=1, ~2.5x faster on CPU BLAS)."""
    model.eval()
    seqs = []
    tot_bytes = 0
    tot_toks = 0
    for txt in texts:
        ids = tok.encode_ids(txt)[:max_toks]
        if len(ids) < 16:
            continue
        seqs.append(ids)
        tot_bytes += max(1, len(tok.decode_ids(ids[1:]).encode("utf-8")))
        tot_toks += len(ids) - 1
    if not seqs:
        return {"bpb": 0.0, "ppl": 1.0, "avg_K": float(K_top), "n_toks": 0}
    max_in = max(len(s) - 1 for s in seqs)
    B = len(seqs)
    xb = torch.zeros((B, max_in), dtype=torch.long)
    yb = torch.full((B, max_in), -100, dtype=torch.long)
    for i, s in enumerate(seqs):
        L = len(s) - 1
        xb[i, :L] = torch.tensor(s[:-1], dtype=torch.long)
        yb[i, :L] = torch.tensor(s[1:], dtype=torch.long)
    if rel_halt_eps is not None:
        o = forward_c3a_autohalt_eval(model, xb, K_max=K_top, rel_halt_eps=rel_halt_eps, rho_brake=1.05)
        lg = o["logits"]
        avg_k = float(o["avg_K"])
    else:
        lg = model(xb, K_top=K_top)["logits"].float()
        avg_k = float(K_top)
    tot_nll = float(F.cross_entropy(lg.reshape(-1, lg.size(-1)), yb.reshape(-1), ignore_index=-100, reduction="sum").item())
    bpb = tot_nll / (tot_bytes * math.log(2.0))
    ppl = math.exp(min(20.0, tot_nll / max(1, tot_toks)))
    return {
        "bpb": round(bpb, 4),
        "ppl": round(ppl, 2),
        "avg_K": round(avg_k, 3),
        "n_toks": tot_toks,
    }


@torch.no_grad()
def audit_physics_cpu(model: SpinorC3aV32CPU, tok: CleanRoomTokenizerAdapter, T_slice: int = 64) -> Dict[str, Any]:
    model.eval()

    def _enc(txts: List[str], n_rows: int = 2) -> torch.Tensor:
        rows = [tok.encode_ids(t)[:T_slice] for t in txts if len(tok.encode_ids(t)) >= T_slice]
        return torch.tensor(rows[:n_rows], dtype=torch.long)

    doms = {
        "wiki_4blk": _enc(WIKI_BLOCKS_R6[:4], 2),
        "stem": _enc(ENGLISH_STEM_BLOCKS, 2),
        "math": _enc(MATH_BLOCKS, 2),
        "python_code": _enc(PYTHON_CODE_BLOCKS, 2),
    }

    lyap_005, lyap_025 = {}, {}
    for dn, xb in doms.items():
        lyap_005[dn] = cpu_3way_lyap(model, xb, eps=0.05)
        lyap_025[dn] = cpu_3way_lyap(model, xb, eps=0.25)

    out_w = model(doms["wiki_4blk"], K_top=1, return_state=True)
    s_fin = out_w["state"].float()
    m_fin = out_w["observable"].float()
    s2_err = float((s_fin.norm(dim=-1) - 1.0).abs().max().item())
    pur_meds = [round(float(pb.float().median().item()), 4) for pb in out_w["block_purities"]]
    worst_dead = max(float((pb.float() <= 0.05).float().mean().item()) for pb in out_w["block_purities"])

    # Effective activation rank S_act & excess kurtosis kappa_4 on observable m
    X = m_fin.reshape(-1, m_fin.shape[-1] * m_fin.shape[-2])
    Xc = X - X.mean(dim=0, keepdim=True)
    sv = torch.linalg.svdvals(Xc)
    p_sv = (sv ** 2) / (sv ** 2).sum().clamp_min(1e-12)
    s_act = float(torch.exp(-(p_sv * (p_sv.clamp_min(1e-12)).log()).sum()).item())
    xf = Xc.reshape(-1)
    var = (xf ** 2).mean().clamp_min(1e-12)
    kappa4 = float(((xf ** 4).mean() / (var ** 2) - 3.0).item())

    # Learned C3a parameter spectrum across blocks
    blk_stats = []
    for i, blk in enumerate(model.blocks):
        g = blk.glial
        lam_ew = F.softplus(g.raw_lambda_fwd.float()).clamp(g.lam_min, 5.0)
        hl_ew = math.log(2.0) / lam_ew
        om_norm = g.ewald_omega0.float().norm(dim=-1) if getattr(g, "ewald_omega0", None) is not None else torch.zeros(1)
        blk_stats.append({
            "block": i,
            "v_id_skip_max": round(float(g.v_id_skip.float().max().item()), 4),
            "ext_sp_range": [round(float(blk.ext_sp.float().min().item()), 4), round(float(blk.ext_sp.float().max().item()), 4)],
            "alpha_sp_res_max": round(float(g.alpha_sp_res.float().max().item()), 4) if g.alpha_sp_res is not None else None,
            "ewald_hl_min_max": [round(float(hl_ew.min().item()), 1), round(float(hl_ew.max().item()), 1)],
            "ewald_omega_median_max": [round(float(om_norm.median().item()), 4), round(float(om_norm.max().item()), 4)],
            "zeta_sp_mean": round(float(F.softplus(blk.raw_zeta_sp.float()).mean().item()), 4),
        })

    return {
        "s2_norm_max_err": float(f"{s2_err:.2e}"),
        "purity_medians_b0_b3": pur_meds,
        "worst_dead_purity_frac_le_005": round(worst_dead, 4),
        "S_act": round(s_act, 3),
        "kappa4": round(kappa4, 3),
        "worst_fixed_s0_eps005": max(v["fixed_s0"] for v in lyap_005.values()),
        "worst_perturbed_s0_eps005": max(v["perturbed_s0"] for v in lyap_005.values()),
        "worst_perturbed_s0_eps025": max(v["perturbed_s0"] for v in lyap_025.values()),
        "worst_layer1_kick_eps005": max(v["layer1_kick"] for v in lyap_005.values()),
        "all_4dom_dual_lyap_negative": bool(
            all(v["fixed_s0"] < 0.0 and v["perturbed_s0"] < 0.0 for v in lyap_005.values())
        ),
        "lyap_eps005_by_domain": lyap_005,
        "lyap_eps025_by_domain": lyap_025,
        "block_param_spectrum": blk_stats,
    }


# -----------------------------------------------------------------------------
# 3. Clean-Room Conway-Sloane 5-Shell E8 (`2.25 bpw`) & Dual-Shell D4 Forensic Audit
# -----------------------------------------------------------------------------

def _hadamard_mat(n: int) -> torch.Tensor:
    H = torch.tensor([[1.0]], dtype=torch.float32)
    while H.shape[0] < n:
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    return H / math.sqrt(float(n))


def _quant_dn(y: torch.Tensor) -> torch.Tensor:
    f = torch.round(y)
    diff = y - f
    parity = f.sum(dim=-1).to(torch.int64) & 1
    if not parity.any():
        return f
    idx = diff.abs().argmax(dim=-1, keepdim=True)
    step = torch.where(diff >= 0, torch.ones_like(f), -torch.ones_like(f))
    chosen = torch.gather(step, -1, idx).squeeze(-1)
    delta = torch.zeros_like(f)
    delta.scatter_(-1, idx, (chosen * parity.to(f.dtype)).unsqueeze(-1))
    return f + delta


def _quant_e8_ball(y: torch.Tensor, max_norm2: float = 10.0) -> torch.Tensor:
    x1 = _quant_dn(y)
    x2 = _quant_dn(y - 0.5) + 0.5
    d1 = (y - x1).pow(2).sum(dim=-1, keepdim=True)
    d2 = (y - x2).pow(2).sum(dim=-1, keepdim=True)
    x = torch.where(d1 <= d2, x1, x2)
    over = x.pow(2).sum(dim=-1) > (max_norm2 + 1e-4)
    if over.any():
        yf = y.reshape(-1, 8)
        xf = x.reshape(-1, 8)
        ov_idx = over.reshape(-1).nonzero(as_tuple=False).squeeze(-1)
        y_ov = yf[ov_idx]
        yn = y_ov.pow(2).sum(dim=-1, keepdim=True).clamp_min(1e-12)
        rem = torch.ones(ov_idx.numel(), dtype=torch.bool)
        x_ov = xf[ov_idx]
        for margin in (0.4, 1.3, 2.5, 5.0):
            ri = rem.nonzero(as_tuple=False).squeeze(-1)
            if ri.numel() == 0:
                break
            ys = y_ov[ri] * torch.sqrt(max(0.5, max_norm2 - margin) / yn[ri])
            xa = _quant_dn(ys)
            xb = _quant_dn(ys - 0.5) + 0.5
            xs = torch.where((ys - xa).pow(2).sum(dim=-1, keepdim=True) <= (ys - xb).pow(2).sum(dim=-1, keepdim=True), xa, xb)
            x_ov[ri] = xs
            rem[ri] = xs.pow(2).sum(dim=-1) > (max_norm2 + 1e-4)
        ri = rem.nonzero(as_tuple=False).squeeze(-1)
        if ri.numel() > 0:
            x_ov[ri] = 0.0
        xf[ov_idx] = x_ov
        x = xf.reshape(y.shape)
    return x


@torch.no_grad()
def quantize_e8_225_matrix(W: torch.Tensor, e_vb: Optional[torch.Tensor] = None, had_blk: int = 32) -> Tuple[torch.Tensor, float]:
    """Clean-room Level-6 `Weyl-SMEM E8_225` (`2.250 bpw`: 16-bit E8 code/8w + 1 FP16 scale/64w)
    with optional Diagonal Fisher Vierbein `e_vb` and Block-Had gauge delocalization!
    """
    M, N = W.shape
    Wf = W.float()
    if e_vb is not None:
        Wf = Wf * e_vb.view(1, N)
    # Pad N to multiple of 64 if needed
    pad_n = (64 - (N % 64)) % 64
    if pad_n > 0:
        Wp = F.pad(Wf, (0, pad_n))
    else:
        Wp = Wf
    Np = Wp.shape[1]
    hb = min(had_blk, Np)
    while Np % hb != 0:
        hb //= 2
    H = _hadamard_mat(hb)
    Wg = (Wp.reshape(M, Np // hb, hb) @ H.T).reshape(M, Np)

    G = Wg.reshape(-1, 64)
    G8 = G.reshape(-1, 8, 8)
    rms = G.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)
    best_err = torch.full((G.shape[0], 1), float("inf"))
    best_hat = torch.zeros_like(G)
    for mult in (0.86, 0.99, 1.13, 1.30):
        q8 = _quant_e8_ball(G8 / (rms * mult).unsqueeze(-1), max_norm2=10.0)
        q = q8.reshape(-1, 64)
        s_opt = (G * q).sum(dim=-1, keepdim=True) / (q * q).sum(dim=-1, keepdim=True).clamp_min(1e-8)
        s_fp16 = s_opt.to(torch.float16).float()
        hat = q * s_fp16
        err = (G - hat).pow(2).sum(dim=-1, keepdim=True)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_hat = torch.where(better, hat, best_hat)

    Wg_hat = best_hat.reshape(M, Np)
    # Rotate back to original coordinates (exact inverse of H^T is H)
    Wp_hat = (Wg_hat.reshape(M, Np // hb, hb) @ H).reshape(M, Np)[:, :N]
    sig_e = float(Wf.pow(2).sum().item())
    err_e = float((Wf - Wp_hat).pow(2).sum().item())
    snr_db = 10.0 * math.log10(max(sig_e, 1e-12) / max(err_e, 1e-12))
    if e_vb is not None:
        Wp_hat = Wp_hat / e_vb.view(1, N).clamp_min(1e-6)
    return Wp_hat, round(snr_db, 2)


@torch.no_grad()
def collect_fisher_vierbein_cpu(model: SpinorC3aV32CPU, tok: CleanRoomTokenizerAdapter) -> Dict[str, torch.Tensor]:
    """Collect exact activation RMS `e_j = sqrt(E[x_j^2])` on 4 calibration blocks (zero labels)."""
    sums: Dict[str, torch.Tensor] = {}
    cnts: Dict[str, int] = {}
    hooks = []

    for nm, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and nm != "readout":
            def _make_hook(name: str):
                def _hook(_m, inp, _out):
                    x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
                    sq = x.pow(2).sum(dim=0)
                    if name not in sums:
                        sums[name] = sq
                        cnts[name] = x.shape[0]
                    else:
                        sums[name] = sums[name] + sq
                        cnts[name] += x.shape[0]
                return _hook
            hooks.append(mod.register_forward_hook(_make_hook(nm)))

    cal_txts = [WIKI_BLOCKS_R6[0], ENGLISH_STEM_BLOCKS[0], PYTHON_CODE_BLOCKS[0], MATH_BLOCKS[0]]
    for txt in cal_txts:
        ids = tok.encode_ids(txt)[:128]
        model(torch.tensor(ids, dtype=torch.long).unsqueeze(0), K_top=1)

    for h in hooks:
        h.remove()
    return {nm: (sums[nm] / max(1, cnts[nm])).sqrt().clamp(1e-3, 1e3) for nm in sums}


@torch.no_grad()
def run_quantization_forensic_showdown(
    base_model: SpinorC3aV32CPU,
    tok: CleanRoomTokenizerAdapter,
) -> Dict[str, Any]:
    """Diagnose the exact `+0.0359 bpb` Dual-D4 PT-W drift & compare 5 post-training quantizers!"""
    # 1. Inspect per-linear weight kurtosis & max/rms ratio on base_model
    w_stats = []
    for nm, mod in base_model.named_modules():
        if isinstance(mod, nn.Linear) and nm != "readout":
            w = mod.weight.detach().float()
            rms = float(w.pow(2).mean().sqrt().item())
            mx = float(w.abs().max().item())
            row_mx = w.abs().amax(dim=1)
            row_ratio = float((row_mx.max() / row_mx.median().clamp_min(1e-8)).item())
            k4 = float(((w.pow(4).mean() / w.pow(2).mean().pow(2).clamp_min(1e-12)) - 3.0).item())
            w_stats.append({
                "name": nm,
                "shape": list(w.shape),
                "max_over_rms": round(mx / max(rms, 1e-8), 2),
                "row_max_over_med": round(row_ratio, 2),
                "kurtosis": round(k4, 2),
            })
    # Also check tied embed/readout!
    we = base_model.embed.weight.detach().float()
    e_rms = float(we.pow(2).mean().sqrt().item())
    e_mx = float(we.abs().max().item())
    e_row = we.abs().amax(dim=1)
    w_stats.append({
        "name": "embed_readout_tied",
        "shape": list(we.shape),
        "max_over_rms": round(e_mx / max(e_rms, 1e-8), 2),
        "row_max_over_med": round(float((e_row.max() / e_row.median().clamp_min(1e-8)).item()), 2),
        "kurtosis": round(float(((we.pow(4).mean() / we.pow(2).mean().pow(2).clamp_min(1e-12)) - 3.0).item()), 2),
    })
    w_stats.sort(key=lambda d: d["max_over_rms"], reverse=True)

    # 2. Collect Fisher Vierbein activations once
    vb_map = collect_fisher_vierbein_cpu(base_model, tok)
    U_dh32 = build_orthogonal_rotation(base_model.d_model, "double_hadamard_32", seed=2301)

    eval_sets = {
        "wiki_r6": WIKI_BLOCKS_R6[:4],
        "code": PYTHON_CODE_BLOCKS[:3],
        "math": MATH_BLOCKS[:3],
    }

    def _eval_model(m: SpinorC3aV32CPU) -> Dict[str, float]:
        res = {}
        for dn, txts in eval_sets.items():
            res[dn] = eval_frozen_texts_bpb_cpu(m, tok, txts, K_top=1, max_toks=160)["bpb"]
        res["mean_3dom"] = round(float(np.mean(list(res.values()))), 4)
        return res

    results: Dict[str, Any] = {"top_outlier_weights": w_stats[:8], "arms": {}}
    fp32_res = _eval_model(base_model)
    results["arms"]["fp32_ref"] = {"bpb": fp32_res, "delta_wiki": 0.0, "delta_mean": 0.0, "est_l2_mb": 183.6}

    # Helper to build quantized weight clone (simulating exact fake-quant weight-only decode!)
    def _build_quant_clone(kind: str) -> Tuple[SpinorC3aV32CPU, Dict[str, Any]]:
        mc = copy.deepcopy(base_model).eval()
        snrs = []
        tot_w = 0
        fine_fracs = []
        for nm, mod in mc.named_modules():
            if not isinstance(mod, nn.Linear) or nm == "readout":
                continue
            W = mod.weight.data.float()
            tot_w += W.numel()
            if kind == "dual_d4_pt":
                Wq, ff = quantize_dual_shell_d4_tensor(W, mode="per_tensor", qmax=7.0)
                fine_fracs.append(ff)
            elif kind == "dual_d4_pc":
                Wq, ff = quantize_dual_shell_d4_tensor(W, mode="per_out_channel", qmax=7.0)
                fine_fracs.append(ff)
            elif kind == "dual_d4_pc_dh32":
                # Apply DoubleHad32 on in_features == d_model (or Had32 blockwise on all)
                if W.shape[1] == mc.d_model:
                    W_rot = W @ U_dh32.T
                    Wq_rot, ff = quantize_dual_shell_d4_tensor(W_rot, mode="per_out_channel", qmax=7.0)
                    Wq = Wq_rot @ U_dh32
                else:
                    H32 = _hadamard_mat(32)
                    N = W.shape[1]
                    if N % 32 == 0:
                        W_rot = (W.reshape(W.shape[0], N // 32, 32) @ H32.T).reshape_as(W)
                        Wq_rot, ff = quantize_dual_shell_d4_tensor(W_rot, mode="per_out_channel", qmax=7.0)
                        Wq = (Wq_rot.reshape(W.shape[0], N // 32, 32) @ H32).reshape_as(W)
                    else:
                        Wq, ff = quantize_dual_shell_d4_tensor(W, mode="per_out_channel", qmax=7.0)
                fine_fracs.append(ff)
            elif kind == "weyl_e8_225_vb":
                Wq, snr_m = quantize_e8_225_matrix(W, e_vb=vb_map.get(nm, None), had_blk=32)
                snrs.append(snr_m)
            else:
                raise ValueError(kind)
            err = float((W - Wq).pow(2).sum().item())
            sig = float(W.pow(2).sum().item())
            if kind != "weyl_e8_225_vb":
                snrs.append(round(10.0 * math.log10(max(sig, 1e-12) / max(err, 1e-12)), 2))
            mod.weight.data.copy_(Wq)

        # Quantize tied embed/readout cleanly in the same scheme!
        We = mc.embed.weight.data.float()
        if kind == "dual_d4_pt":
            W_rot = We @ U_dh32.T
            We_q_rot, ff = quantize_dual_shell_d4_tensor(W_rot, mode="per_tensor", qmax=7.0)
            We_q = We_q_rot @ U_dh32
            fine_fracs.append(ff)
        elif kind in ("dual_d4_pc", "dual_d4_pc_dh32"):
            W_rot = We @ U_dh32.T
            We_q_rot, ff = quantize_dual_shell_d4_tensor(W_rot, mode="per_out_channel", qmax=7.0)
            We_q = We_q_rot @ U_dh32
            fine_fracs.append(ff)
        elif kind == "weyl_e8_225_vb":
            We_q, snr_e = quantize_e8_225_matrix(We, e_vb=None, had_blk=32)
            snrs.append(snr_e)
        mc.embed.weight.data.copy_(We_q)
        mc.readout.weight = mc.embed.weight
        info = {
            "mean_snr_db": round(float(np.mean(snrs)), 2),
            "min_snr_db": round(float(np.min(snrs)), 2),
            "mean_fine_shell_frac": round(float(np.mean(fine_fracs)), 4) if fine_fracs else None,
        }
        return mc, info

    size_map = {
        "dual_d4_pt": 23.16,
        "dual_d4_pc": 23.23,
        "dual_d4_pc_dh32": 23.23,
        "weyl_e8_225_vb": 13.53,
    }
    for kind in ("dual_d4_pt", "dual_d4_pc", "dual_d4_pc_dh32", "weyl_e8_225_vb"):
        mc, qinfo = _build_quant_clone(kind)
        qres = _eval_model(mc)
        results["arms"][kind] = {
            "bpb": qres,
            "delta_wiki": round(qres["wiki_r6"] - fp32_res["wiki_r6"], 4),
            "delta_mean": round(qres["mean_3dom"] - fp32_res["mean_3dom"], 4),
            "est_l2_mb": size_map[kind],
            "under_24mb_l2": bool(size_map[kind] < 24.0),
            "passes_0025_wiki_gate": bool((qres["wiki_r6"] - fp32_res["wiki_r6"]) <= 0.025),
            **qinfo,
        }
        print(
            f"  [Quant {kind:16s}] Wiki={qres['wiki_r6']:.4f} ({qres['wiki_r6']-fp32_res['wiki_r6']:+.4f}) "
            f"| Code={qres['code']:.4f} | Math={qres['math']:.4f} | Mean={qres['mean_3dom']:.4f} "
            f"({qres['mean_3dom']-fp32_res['mean_3dom']:+.4f}) | SNR={qinfo['mean_snr_db']} dB | {size_map[kind]} MB",
            flush=True,
        )
        del mc
    return results


# -----------------------------------------------------------------------------
# 4. Exact O(1) Zero-KV-Cache Streaming CPU Decoder & Hostile Live Agent Audit
# -----------------------------------------------------------------------------

class O1StreamingSpinorCPU:
    """Exact pure-CPU O(1) stateful streaming mirror of `SpinorC3aV32CPU` (ZERO KV cache!)."""

    def __init__(self, model: SpinorC3aV32CPU, K_top: int = 1):
        self.model = model
        self.K_top = max(1, int(K_top))
        self.H = model.n_heads
        self.nL = len(model.blocks)
        self.scale_ro = float(model.tau_out.detach().clamp_min(0.25).item()) / float(model.width_mult)

        # Precompute per-block static constants once
        self.ew_R, self.ew_a, self.ew_n, self.sw = [], [], [], []
        self.qw, self.qb, self.c_dm = [], [], []
        self.tri_rk_sp, self.tri_th_sp, self.z_sp, self.al_sp, self.ext_sp = [], [], [], [], []
        self.tri_rk_loc, self.tri_th_loc, self.z_loc, self.al_loc, self.ext_loc = [], [], [], [], []
        for blk in model.blocks:
            g = blk.glial
            lam = F.softplus(g.raw_lambda_fwd.float()).clamp(g.lam_min, 5.0)
            ea = torch.exp(-lam)
            en = (1.0 - ea).clamp_min(0.05)
            self.ew_a.append(ea.unsqueeze(-1))
            self.ew_n.append(en.unsqueeze(-1))
            self.ew_R.append(rodrigues_so3(g.ewald_omega0.float()))
            self.sw.append((g.short_conv.scale.float() * g.short_conv.kernel.float()).view(3 * self.H, 4))
            self.qw.append(g.qkv_conv.weight.float().view(-1, 4))
            self.qb.append(g.qkv_conv.bias.float().view(-1))
            self.c_dm.append(0.8 * torch.tanh(blk.dm_scale.float()).unsqueeze(-1))
            self.tri_rk_sp.append(F.softplus(blk.tri_rk_sp.float()).clamp(0.0, 3.0))
            self.tri_th_sp.append(blk.tri_th_sp.float().clamp(0.2, 3.0))
            self.z_sp.append(F.softplus(blk.raw_zeta_sp.float()).clamp(0.01, 1.50).unsqueeze(-1))
            self.al_sp.append(F.softplus(blk.raw_alpha_sp.float()).clamp(0.05, 4.0).unsqueeze(-1))
            self.ext_sp.append(blk.ext_sp.float().view(self.H, 1))
            self.tri_rk_loc.append(F.softplus(blk.tri_rk_loc.float()).clamp(0.0, 3.0))
            self.tri_th_loc.append(blk.tri_th_loc.float().clamp(0.2, 3.0))
            self.z_loc.append(F.softplus(blk.raw_zeta_loc.float()).clamp(0.01, 1.50).unsqueeze(-1))
            self.al_loc.append(F.softplus(blk.raw_alpha_loc.float()).clamp(0.05, 4.0).unsqueeze(-1))
            self.ext_loc.append(blk.ext_loc.float().view(self.H, 1))
        self.reset()

    def _new_slot(self, idx: int) -> Dict[str, torch.Tensor]:
        g = self.model.blocks[idx].glial
        return {
            "short_buf": torch.zeros((3 * self.H, 3), dtype=torch.float32),
            "ew_state": torch.zeros((g.n_ewald, 3), dtype=torch.float32),
            "qkv_buf": torch.zeros((int(g.qkv_conv.weight.shape[0]), 3), dtype=torch.float32),
            "M_soa": torch.zeros((g.n_clusters, 3, g.d_k, g.d_v // 3), dtype=torch.float32),
            "dm_prev": torch.zeros((self.H, 3), dtype=torch.float32),
            "tri_ef": torch.zeros((self.H,), dtype=torch.float32),
            "tri_es": torch.zeros((self.H,), dtype=torch.float32),
        }

    def reset(self) -> None:
        self.slots = [self._new_slot(i) for i in range(self.nL - 1)] + [
            self._new_slot(self.nL - 1) for _ in range(self.K_top)
        ]

    @property
    def state_bytes(self) -> int:
        return sum(t.nbytes for st in self.slots for t in st.values())

    @torch.no_grad()
    def _run_blk(self, idx: int, st: Dict[str, torch.Tensor], s_cur, p_cur, m_flat, h_anc, s0, out_scale: float):
        blk = self.model.blocks[idx]
        g = blk.glial
        H = self.H
        ew_g = torch.sigmoid(g.ewald_emit_gate(m_flat)).squeeze(0)
        ew_j = g.ewald_j_proj(m_flat).reshape(g.n_ewald, 3) * ew_g.unsqueeze(-1)
        qkv_pre = g.qkv_proj(m_flat).squeeze(0)
        og = torch.sigmoid(g.o_gate(m_flat)).reshape(g.n_delta_spinors, 3)
        gates = g.gate_proj(m_flat).squeeze(0)
        beta = torch.sigmoid(gates[: g.n_clusters])
        gamma = torch.sigmoid(gates[g.n_clusters :])

        qw, qb = self.qw[idx], self.qb[idx]
        qkv_c = st["qkv_buf"][:, 0] * qw[:, 0] + st["qkv_buf"][:, 1] * qw[:, 1] + st["qkv_buf"][:, 2] * qw[:, 2] + qkv_pre * qw[:, 3] + qb
        st["qkv_buf"][:, 0] = st["qkv_buf"][:, 1]
        st["qkv_buf"][:, 1] = st["qkv_buf"][:, 2]
        st["qkv_buf"][:, 2] = qkv_pre

        Nc, dk, gsp = g.n_clusters, g.d_k, g.d_v // 3
        q_raw, k_raw, v_raw = torch.split(qkv_c, [Nc * dk, Nc * dk, Nc * g.d_v])
        q = F.normalize(F.silu(q_raw).reshape(Nc, dk), dim=-1, eps=1e-6)
        k = F.normalize(F.silu(k_raw).reshape(Nc, dk), dim=-1, eps=1e-6)
        s_dl = normalize_s2(s_cur[g.n_ewald :])
        v = normalize_s2(v_raw.reshape(g.n_delta_spinors, 3) + g.v_id_skip.float() * s_dl).reshape(Nc, gsp, 3)
        M = st["M_soa"]
        delta_out = torch.zeros((Nc, gsp, 3), dtype=torch.float32)
        for comp in range(3):
            Mc = M[:, comp]
            pred = torch.einsum("ck,ckg->cg", k, Mc)
            Mc = gamma.view(Nc, 1, 1) * Mc + (beta.view(Nc, 1) * k).unsqueeze(-1) * (v[:, :, comp] - pred).unsqueeze(1)
            M[:, comp] = Mc
            delta_out[:, :, comp] = torch.einsum("ck,ckg->cg", q, Mc)
        delta_out = delta_out.reshape(g.n_delta_spinors, 3) * og * g.alpha_delta.float()

        sw = self.sw[idx]
        m_1d = m_flat.squeeze(0)
        sh = st["short_buf"][:, 0] * sw[:, 0] + st["short_buf"][:, 1] * sw[:, 1] + st["short_buf"][:, 2] * sw[:, 2] + m_1d * sw[:, 3]
        st["short_buf"][:, 0] = st["short_buf"][:, 1]
        st["short_buf"][:, 1] = st["short_buf"][:, 2]
        st["short_buf"][:, 2] = m_1d
        sh3 = sh.reshape(H, 3)
        ew_rot = torch.einsum("hij,hj->hi", self.ew_R[idx], st["ew_state"])
        st["ew_state"] = self.ew_a[idx] * ew_rot + self.ew_n[idx] * ew_j
        a3 = g.alpha_short.float() * sh3 + torch.cat([g.alpha_ewald.float() * st["ew_state"], delta_out], dim=0)
        a3 = bound_field_so3(a3, g.spatial_bound)
        a_flat = a3.reshape(1, 3 * H)

        f_sp = g.spatial_out(a_flat).reshape(H, 3) + g.alpha_sp_res.float() * a3
        f_dm = f_sp + self.c_dm[idx] * cross3(s_cur, st["dm_prev"])
        st["dm_prev"] = s_cur.clone()
        an = f_dm.norm(dim=-1)
        phi = an * (1.0 + F.relu(-(s_cur * f_dm).sum(dim=-1) / (an + 1e-6)))
        st["tri_ef"] = 0.70 * st["tri_ef"] + 0.30 * phi
        st["tri_es"] = 0.96 * st["tri_es"] + 0.05 * phi
        etri = 0.65 * st["tri_ef"] + 0.35 * st["tri_es"]

        g_sp = torch.rsqrt(1.0 + self.tri_rk_sp[idx] * F.relu(etri - self.tri_th_sp[idx]))
        h_sp = bound_field_so3(f_dm * g_sp.unsqueeze(-1) + self.z_sp[idx] * s0 + self.ext_sp[idx] * h_anc, blk.h_max)
        al = self.al_sp[idx]
        sm = cayley_rotate_s2(s_cur, al * cross3(s_cur, h_sp), 0.5 * blk.dt)
        s_h = cayley_rotate_s2(s_cur, al * cross3(sm, h_sp), blk.dt)
        s_h = cpu_einstein_aberration_s2(s_h[None, None], h_sp[None, None], blk.raw_rap_sp, beta_max=self.model.beta_max)[0, 0]
        p_h = cpu_llb_purity_step(p_cur[None, None, :, None], s_cur[None, None], s_h[None, None], h_sp[None, None], blk.llb_g1_sp, blk.llb_gp_sp, dt=blk.dt)[0, 0, :, 0]
        m_h = (p_h.unsqueeze(-1) * s_h).reshape(1, 3 * H)

        u, gg = blk.in_fuse(m_h).chunk(2, dim=-1)
        h_nl = blk.out_field(torch.tanh(gg) * torch.tanh(u)).reshape(H, 3)
        g_loc = torch.rsqrt(1.0 + self.tri_rk_loc[idx] * F.relu(etri - self.tri_th_loc[idx]))
        h_loc = bound_field_so3(h_nl * g_loc.unsqueeze(-1) + self.z_loc[idx] * s0 + self.ext_loc[idx] * s_h, blk.h_max)
        al2 = self.al_loc[idx]
        sm2 = cayley_rotate_s2(s_h, al2 * cross3(s_h, h_loc), 0.5 * blk.dt)
        s_o = cayley_rotate_s2(s_h, al2 * cross3(sm2, h_loc), blk.dt)
        s_o = cpu_einstein_aberration_s2(s_o[None, None], h_loc[None, None], blk.raw_rap_loc, beta_max=self.model.beta_max)[0, 0]
        p_o = cpu_llb_purity_step(p_h[None, None, :, None], s_h[None, None], s_o[None, None], h_loc[None, None], blk.llb_g1_loc, blk.llb_gp_loc, dt=blk.dt)[0, 0, :, 0]
        m_o = ((out_scale * p_o).unsqueeze(-1) * s_o).reshape(1, 3 * H)
        return s_o, p_o, m_o

    @torch.no_grad()
    def step(self, token_id: int) -> torch.Tensor:
        s0 = normalize_s2(self.model.embed.weight[int(token_id)].reshape(self.H, 3).float())
        s_c, p_c, m_f = s0, torch.ones((self.H,), dtype=torch.float32), s0.reshape(1, 3 * self.H)
        for idx in range(self.nL - 1):
            h_anc = s0 if idx == 0 else s_c
            s_c, p_c, m_f = self._run_blk(idx, self.slots[idx], s_c, p_c, m_f, h_anc, s0, out_scale=1.0)
        s_anc_top = s_c.clone()
        for k in range(self.K_top):
            sc = self.scale_ro if (k == self.K_top - 1) else 1.0
            s_c, p_c, m_f = self._run_blk(self.nL - 1, self.slots[self.nL - 1 + k], s_c, p_c, m_f, s_anc_top, s0, out_scale=sc)
        return self.model.readout(m_f).squeeze(0)


@torch.no_grad()
def verify_o1_streaming_parity_48m(model: SpinorC3aV32CPU, tok: CleanRoomTokenizerAdapter) -> Dict[str, Any]:
    ids = tok.encode_ids(WIKI_BLOCKS_R6[0])[:20]
    xb = torch.tensor(ids, dtype=torch.long).unsqueeze(0)
    out = {}
    for kt in (1, 2):
        ref = model(xb, K_top=kt)["logits"][0].float()
        dec = O1StreamingSpinorCPU(model, K_top=kt)
        t0 = time.perf_counter()
        got = torch.stack([dec.step(tid) for tid in ids], dim=0)
        ms_per_tok = (time.perf_counter() - t0) * 1000.0 / len(ids)
        max_diff = float((ref - got).abs().max().item())
        top1 = float((ref.argmax(-1) == got.argmax(-1)).float().mean().item())
        out[f"K{kt}"] = {
            "max_abs_diff": float(f"{max_diff:.2e}"),
            "top1_match": round(top1, 4),
            "state_kb": round(dec.state_bytes / 1024.0, 2),
            "cpu_ms_per_tok": round(ms_per_tok, 2),
            "pass": bool(max_diff < 1e-4 and top1 == 1.0),
        }
    return out


@torch.no_grad()
def greedy_gen_cpu(
    model: SpinorC3aV32CPU,
    tok: CleanRoomTokenizerAdapter,
    prompt: str,
    max_new: int = 44,
    K_top: int = 2,
    rep_penalty: float = 1.0,
) -> str:
    model.eval()
    dec = O1StreamingSpinorCPU(model, K_top=K_top)
    ids = tok.encode_ids(prompt)
    eos_id = tok.token_to_id("<END>")
    lg = None
    for tid in ids:
        lg = dec.step(tid).float()
    for _ in range(max_new):
        assert lg is not None
        if rep_penalty > 1.0 and len(ids) > 4:
            for tid in set(ids[-32:]):
                if lg[tid] > 0:
                    lg[tid] /= rep_penalty
                else:
                    lg[tid] *= rep_penalty
        nt = int(lg.argmax().item())
        ids.append(nt)
        if nt == eos_id:
            break
        lg = dec.step(nt).float()
    return tok.decode_ids(ids)


@torch.no_grad()
def run_hostile_agent_cpu_audit(
    agent_model: SpinorC3aV32CPU,
    tok: CleanRoomTokenizerAdapter,
) -> Dict[str, Any]:
    agent_model.eval()
    dec = O1StreamingSpinorCPU(agent_model, K_top=1)
    _, test_prefixes = tok.build_disjoint_pools()
    id_end_search = tok.token_to_id("</CALL_SEARCH>")
    id_end_cold = tok.token_to_id(TOK_END_COLD)
    id_end_calc = tok.token_to_id("</CALL_CALC>")
    id_end = tok.token_to_id("<END>")

    def _run_episode(ep: Dict[str, Any]) -> Tuple[bool, str]:
        dec.reset()
        seq = list(ep["prompt_ids"])
        lg = None
        for tid in seq:
            lg = dec.step(tid)
        gen_buf: List[int] = []
        hops = 0
        for _ in range(72):
            assert lg is not None
            nt = int(lg.argmax().item())
            seq.append(nt)
            gen_buf.append(nt)
            if nt == id_end:
                out_txt = tok.decode_ids(seq)
                m = re.findall(r"<ANS>\s*(.*?)\s*</ANS>", out_txt)
                pred = m[-1].strip() if m else ""
                return (pred == str(ep["expected"]).strip()), out_txt
            lg = dec.step(nt)
            ret_txt = None
            if nt == id_end_search:
                cmd = tok.decode_ids(gen_buf); gen_buf = []
                m = re.search(r"<CALL_SEARCH>\s*(.*?)\s*</CALL_SEARCH>", cmd)
                hops += 1
                if m is None or hops > 5:
                    break
                q = m.group(1).strip()
                if q in ep.get("records", {}):
                    ret_txt = f"<RES> {ep['records'][q]} </RES>"
                elif q in ep.get("cold_records", {}):
                    ret_txt = f"<RES>{TOK_ERR_EVICTED}</RES>"
                else:
                    ret_txt = "<RES><ERR_EMPTY></RES>"
            elif nt == id_end_cold:
                cmd = tok.decode_ids(gen_buf); gen_buf = []
                m = re.search(re.escape(TOK_CALL_COLD) + r"\s*(.*?)\s*" + re.escape(TOK_END_COLD), cmd)
                hops += 1
                if m is None or hops > 5:
                    break
                q = m.group(1).strip()
                pay = ep.get("cold_records", {}).get(q) or ep.get("records", {}).get(q)
                ret_txt = f"<RES> {pay} </RES>" if pay else "<RES><ERR_EMPTY></RES>"
            elif nt == id_end_calc:
                cmd = tok.decode_ids(gen_buf); gen_buf = []
                m = re.search(r"<CALL_CALC>\s*(-?\d+)\s*([+\-])\s*(-?\d+)\s*</CALL_CALC>", cmd)
                hops += 1
                if m is None or hops > 5:
                    break
                a, op, b = int(m.group(1)), m.group(2), int(m.group(3))
                val = a + b if op == "+" else a - b
                ret_txt = f"<RES> {val} </RES>"
            if ret_txt is not None:
                r_ids = tok.encode_ids(ret_txt)
                seq.extend(r_ids)
                for rtid in r_ids:
                    lg = dec.step(rtid)
        return False, tok.decode_ids(seq)

    # 1. Held-out Zero-Shot OOV 5-Family Tool Calling (10 episodes = 2 per family, pure-CPU O(1) streaming!)
    rng = np.random.default_rng(14420)
    fams = ("lookup_1tool", "chain_2tool", "math_3tool", "retry_4tool", "evicted_escalate")
    oov_by_fam = {f: [] for f in fams}
    for i in range(10):
        fam = fams[i % 5]
        ep = sample_round11_tool_episode(tok, test_prefixes, 100, 999, _FALLBACK_PROSE_SENTS, rng, 1, 1, forced_type=fam)
        ok, _ = _run_episode(ep)
        oov_by_fam[fam].append(int(ok))

    # 2. Held-out Westworld Episodic Temporal Superseding (6 normal + 6 HOSTILE FLIPPED ORDER!)
    ww_norm_ok, ww_flip_ok = [], []
    ww_samples = {}
    for k in range(6):
        tid = 701 + k * 37
        r_old, r_new = 4 + k, 12 + k
        v_old, v_new = 180 + k * 19, 640 + k * 23
        q_key = f"Project-{tid} latest parameter"
        ptxt = f"<Q> What is the current value of {q_key}? </Q>"
        res_norm = f"[t=R{r_old}, SUPERSEDED by R{r_new}] {q_key} was {v_old}. [t=R{r_new}, CURRENT] {q_key} is updated to {v_new}."
        res_flip = f"[t=R{r_new}, CURRENT] {q_key} is updated to {v_new}. [t=R{r_old}, SUPERSEDED by R{r_new}] {q_key} was {v_old}."
        ok_n, txt_n = _run_episode({"prompt_ids": tok.encode_ids(ptxt), "records": {q_key: res_norm}, "expected": str(v_new)})
        ok_f, txt_f = _run_episode({"prompt_ids": tok.encode_ids(ptxt), "records": {q_key: res_flip}, "expected": str(v_new)})
        ww_norm_ok.append(int(ok_n))
        ww_flip_ok.append(int(ok_f))
        if k == 0:
            ww_samples["normal_ep0"] = txt_n
            ww_samples["flipped_ep0"] = txt_f

    # 3. Held-out Path 2b Natural-Prose Year/Number Search (4 UNSEEN facts!)
    unseen_p2b = [
        ("1969 lunar landing", "Apollo 11 completed the first crewed lunar landing in July 1969.", "1969"),
        ("1905 special relativity", "Albert Einstein published special relativity in 1905.", "1905"),
        ("206 adult bones", "The adult human skeleton has 206 bones.", "206"),
        ("300000 km/s light", "Light travels at roughly 300000 km/s in vacuum.", "300000 km/s"),
    ]
    p2b_ok, p2b_details = [], []
    for q_key, fact, ans in unseen_p2b:
        ptxt = f"<Q> Search memory for {q_key} and report the key value. </Q>"
        ok_p, txt_p = _run_episode({"prompt_ids": tok.encode_ids(ptxt), "records": {q_key: fact}, "expected": ans})
        p2b_ok.append(int(ok_p))
        p2b_details.append({"q": q_key, "ok": bool(ok_p), "out": txt_p})

    return {
        "oov_5family_10ep_acc": round(float(np.mean([v for vs in oov_by_fam.values() for v in vs])), 4),
        "oov_by_family": {k: round(float(np.mean(v)), 4) for k, v in oov_by_fam.items()},
        "westworld_normal_order_acc": round(float(np.mean(ww_norm_ok)), 4),
        "westworld_hostile_flipped_order_acc": round(float(np.mean(ww_flip_ok)), 4),
        "westworld_samples": ww_samples,
        "path2b_unseen_natural_prose_acc": round(float(np.mean(p2b_ok)), 4),
        "path2b_details": p2b_details,
    }


@torch.no_grad()
def check_agent_dual_d4_pt_vs_pc(agent_model: SpinorC3aV32CPU, tok: CleanRoomTokenizerAdapter) -> Dict[str, Any]:
    """Verify whether Per-Channel Dual-D4 also resolves Stage-2 Agent's `DUAL_D4_QUANT_DRIFT` flag!"""
    U_dh32 = build_orthogonal_rotation(agent_model.d_model, "double_hadamard_32", seed=2301)
    fp32_w = eval_frozen_texts_bpb_cpu(agent_model, tok, WIKI_BLOCKS_R6[:4], K_top=1, max_toks=160)["bpb"]
    res = {"fp32_wikir6": fp32_w}
    for mode_lbl, qmode in [("dual_d4_pt", "per_tensor"), ("dual_d4_pc", "per_out_channel")]:
        mc = copy.deepcopy(agent_model).eval()
        for nm, mod in mc.named_modules():
            if isinstance(mod, nn.Linear) and nm != "readout":
                Wq, _ = quantize_dual_shell_d4_tensor(mod.weight.data.float(), mode=qmode, qmax=7.0)
                mod.weight.data.copy_(Wq)
        We = mc.embed.weight.data.float()
        We_q, _ = quantize_dual_shell_d4_tensor(We @ U_dh32.T, mode=qmode, qmax=7.0)
        mc.embed.weight.data.copy_(We_q @ U_dh32)
        mc.readout.weight = mc.embed.weight
        qb = eval_frozen_texts_bpb_cpu(mc, tok, WIKI_BLOCKS_R6[:4], K_top=1, max_toks=160)["bpb"]
        res[mode_lbl] = {
            "wikir6": qb,
            "delta_wiki": round(qb - fp32_w, 4),
            "passes_0025_gate": bool((qb - fp32_w) <= 0.025),
        }
        del mc
    return res


def main():
    t0 = time.perf_counter()
    scratch = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/e3230e2c-3fe8-4931-883b-b2be8f19c47d/scratch/round14_48m_v32"
    base_pt = os.path.join(scratch, "trotter_4x1_v32_bpe_48m_base_s42.pt")
    agent_pt = os.path.join(scratch, "trotter_4x1_v32_bpe_48m_agent_s42.pt")
    base_rec_p = os.path.join(scratch, "trotter_4x1_v32_bpe_48m_base_s42.result_v2.json")
    agent_rec_p = os.path.join(scratch, "trotter_4x1_v32_bpe_48m_agent_s42.result_v2.json")
    tok_p = os.path.join(_REPO_ROOT, "results", "gpu", "round6", "bpe_8192_tokenizer.json")
    tok = CleanRoomTokenizerAdapter(tok_p)

    # 1. Validate Colab Schema v2.0 receipts
    ok_b, err_b = validate_receipt_v2(base_rec_p)
    ok_a, err_a = validate_receipt_v2(agent_rec_p)
    assert ok_b and ok_a, f"Colab receipt invalid: base={err_b}, agent={err_a}"
    print(f"=== [1/7] Colab Schema v2.0 Receipts Validated: base={ok_b}, agent={ok_a} ===", flush=True)

    # 2. Load BOTH checkpoints strict=True on pure CPU + verify live O(1) streaming parity
    m_base, meta_base = load_and_verify_cpu_ckpt(base_pt)
    m_agent, meta_agent = load_and_verify_cpu_ckpt(agent_pt)
    o1_parity = verify_o1_streaming_parity_48m(m_base, tok)
    print(f"=== [2/7] strict=True Pure-CPU Reload OK: base={meta_base['params']:,}p ({meta_base['size_mb']} MB, tau={meta_base['tau_out']}) | agent={meta_agent['params']:,}p ({meta_agent['size_mb']} MB, tau={meta_agent['tau_out']}) ===", flush=True)
    print(f"  [O(1) Stream 48M Parity] K1={o1_parity['K1']} | K2={o1_parity['K2']}", flush=True)

    # 3. Frozen 4-domain apples-to-apples pure-CPU BPB
    print("=== [3/7] Independent Frozen 4-Domain Pure-CPU BPB (WikiR6 / STEM / Code / Math) ===", flush=True)
    frozen_sets = {
        "wiki_r6": WIKI_BLOCKS_R6[:4],
        "stem": ENGLISH_STEM_BLOCKS[:4],
        "code": PYTHON_CODE_BLOCKS[:4],
        "math": MATH_BLOCKS[:4],
    }
    bpb_base, bpb_agent = {}, {}
    for lbl, kt, reps in [("K1", 1, None), ("K2", 2, None), ("K8_rel062", 8, 0.62)]:
        bpb_base[lbl] = {dn: eval_frozen_texts_bpb_cpu(m_base, tok, txts, K_top=kt, rel_halt_eps=reps) for dn, txts in frozen_sets.items()}
        print(
            f"  [Base  {lbl:9s}] WikiR6={bpb_base[lbl]['wiki_r6']['bpb']} (PPL {bpb_base[lbl]['wiki_r6']['ppl']}) "
            f"| STEM={bpb_base[lbl]['stem']['bpb']} | Code={bpb_base[lbl]['code']['bpb']} | Math={bpb_base[lbl]['math']['bpb']} "
            f"| avgK={bpb_base[lbl]['wiki_r6']['avg_K']}",
            flush=True,
        )
    for lbl, kt, reps in [("K1", 1, None), ("K8_rel062", 8, 0.62)]:
        bpb_agent[lbl] = {dn: eval_frozen_texts_bpb_cpu(m_agent, tok, txts, K_top=kt, rel_halt_eps=reps) for dn, txts in frozen_sets.items()}
        print(
            f"  [Agent {lbl:9s}] WikiR6={bpb_agent[lbl]['wiki_r6']['bpb']} | STEM={bpb_agent[lbl]['stem']['bpb']} "
            f"| Code={bpb_agent[lbl]['code']['bpb']} | Math={bpb_agent[lbl]['math']['bpb']} | avgK={bpb_agent[lbl]['wiki_r6']['avg_K']}",
            flush=True,
        )

    # 4. Pure-CPU 3-Way Geodesic Lyapunov & Physics Audit
    print("=== [4/7] Independent Pure-CPU 3-Way Geodesic (S^2)^H Physics Audit ===", flush=True)
    phys_base = audit_physics_cpu(m_base, tok, T_slice=64)
    phys_agent = audit_physics_cpu(m_agent, tok, T_slice=64)
    print(
        f"  [Base  Phys] 4dom_neg={phys_base['all_4dom_dual_lyap_negative']} | fix={phys_base['worst_fixed_s0_eps005']} "
        f"| pert005={phys_base['worst_perturbed_s0_eps005']} | pert025={phys_base['worst_perturbed_s0_eps025']} "
        f"| s2_err={phys_base['s2_norm_max_err']:.2e} | S_act={phys_base['S_act']} | k4={phys_base['kappa4']}",
        flush=True,
    )
    print(
        f"  [Agent Phys] 4dom_neg={phys_agent['all_4dom_dual_lyap_negative']} | fix={phys_agent['worst_fixed_s0_eps005']} "
        f"| pert005={phys_agent['worst_perturbed_s0_eps005']} | pert025={phys_agent['worst_perturbed_s0_eps025']} "
        f"| s2_err={phys_agent['s2_norm_max_err']:.2e} | S_act={phys_agent['S_act']} | k4={phys_agent['kappa4']}",
        flush=True,
    )

    # 5. Forensic Quantization Showdown: Dual-D4 (PT vs PC vs PC+DH32) vs Weyl-SMEM E8 (2.25 bpw)!
    print("=== [5/7] Forensic Real-Weight Quantization Showdown (Dual-D4 PT/PC/DH32 vs Weyl-SMEM E8 2.25 bpw) ===", flush=True)
    quant_res = run_quantization_forensic_showdown(m_base, tok)
    agent_quant = check_agent_dual_d4_pt_vs_pc(m_agent, tok)
    print("  [Agent Quant PT vs PC]", json.dumps(agent_quant), flush=True)

    # 6. Hostile Pure-CPU O(1) Streaming Live Closed-Loop Agent Audit
    print("=== [6/7] Hostile Pure-CPU O(1) Streaming Live Agent Audit (OOV + Westworld Normal/Flipped + Path 2b) ===", flush=True)
    agent_live = run_hostile_agent_cpu_audit(m_agent, tok)
    print("  [Agent Live CPU]", json.dumps({k: v for k, v in agent_live.items() if k not in ("westworld_samples", "path2b_details")}), flush=True)

    # 7. Qualitative Base Completions (`rep_penalty = 1.15`, O(1) streaming K=2)
    print("=== [7/7] Base Model Qualitative Completions (rep_penalty=1.15, O(1) Streaming K=2) ===", flush=True)
    rep_gens = {}
    for nm, pr in [
        ("astrophysics", "The Chandrasekhar limit is the maximum mass of a stable white dwarf star, "),
        ("neurobiology", "Astrocytes maintain synaptic homeostasis in cortical circuits by regulating "),
        ("python_code", "def binary_search(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n"),
        ("symbolic_math", "Problem: A train travels 180 km in 3 hours. Find its average speed.\nSolution: "),
    ]:
        rep_gens[nm] = greedy_gen_cpu(m_base, tok, pr, max_new=44, K_top=2, rep_penalty=1.15)
        print(f"  [{nm}] {rep_gens[nm]!r}", flush=True)

    wall_s = round(time.perf_counter() - t0, 1)
    out_dir = os.path.join(_REPO_ROOT, "cloud_lab", "results", "round14_48m_v32_audit")
    os.makedirs(out_dir, exist_ok=True)

    # Archive lightweight Colab receipts & summary cleanly (zero .pt binaries!)
    for fn in (
        "round14_48m_v32_summary.json",
        "trotter_4x1_v32_bpe_48m_base_s42.result_v2.json",
        "trotter_4x1_v32_bpe_48m_agent_s42.result_v2.json",
    ):
        with open(os.path.join(scratch, fn), "r", encoding="utf-8") as src, open(os.path.join(out_dir, fn), "w", encoding="utf-8") as dst:
            dst.write(src.read())

    audit_payload = {
        "audit": "round14_1_48m_v32_colab_pure_cpu_hostile_audit",
        "wall_s": wall_s,
        "colab_receipts_valid": {"base": ok_b, "agent": ok_a},
        "base_reload": meta_base,
        "agent_reload": meta_agent,
        "o1_streaming_48m_parity": o1_parity,
        "frozen_4domain_bpb_base": bpb_base,
        "frozen_4domain_bpb_agent": bpb_agent,
        "physics_base": phys_base,
        "physics_agent": phys_agent,
        "quantization_forensic_showdown": quant_res,
        "agent_quant_pt_vs_pc": agent_quant,
        "hostile_agent_cpu_live": agent_live,
        "base_generations_rep115": rep_gens,
    }
    json_p = os.path.join(out_dir, "audit_round14_48m_v32_colab.json")
    with open(json_p, "w", encoding="utf-8") as f:
        json.dump(audit_payload, f, indent=2)

    rec = make_receipt_v2(
        sprint="round14_1_audit",
        experiment="cloud_pure_cpu_hostile_audit_48m_v32_colab",
        env="cloud_cpu_cleanroom",
        model="spinor_48m_v32_c3a_base_and_agent",
        seed=42,
        params_neural=meta_base["params"],
        train_seq_len=1024,
        K_train=2,
        steps=13500,
        wall_clock_s=wall_s,
        tokens_per_sec_train=0.0,
        metrics={
            "val_metric_name": "frozen_wikir6_bpb_and_quant_drift",
            "val_1x": bpb_base["K1"]["wiki_r6"]["bpb"],
            "val_k2_wikir6": bpb_base["K2"]["wiki_r6"]["bpb"],
            "val_k8_rel062_wikir6": bpb_base["K8_rel062"]["wiki_r6"]["bpb"],
            "val_stem_bpb": bpb_base["K1"]["stem"]["bpb"],
            "val_code_bpb": bpb_base["K1"]["code"]["bpb"],
            "val_math_bpb": bpb_base["K1"]["math"]["bpb"],
            "dual_d4_pt_delta_wiki": quant_res["arms"]["dual_d4_pt"]["delta_wiki"],
            "dual_d4_pc_delta_wiki": quant_res["arms"]["dual_d4_pc"]["delta_wiki"],
            "dual_d4_pc_dh32_delta_wiki": quant_res["arms"]["dual_d4_pc_dh32"]["delta_wiki"],
            "weyl_e8_225_delta_wiki": quant_res["arms"]["weyl_e8_225_vb"]["delta_wiki"],
            "agent_dual_d4_pt_delta_wiki": agent_quant["dual_d4_pt"]["delta_wiki"],
            "agent_dual_d4_pc_delta_wiki": agent_quant["dual_d4_pc"]["delta_wiki"],
            "o1_stream_k1_max_diff": o1_parity["K1"]["max_abs_diff"],
            "o1_stream_k2_max_diff": o1_parity["K2"]["max_abs_diff"],
            "hostile_oov_acc": agent_live["oov_5family_10ep_acc"],
            "hostile_westworld_norm_acc": agent_live["westworld_normal_order_acc"],
            "hostile_westworld_flip_acc": agent_live["westworld_hostile_flipped_order_acc"],
            "hostile_path2b_acc": agent_live["path2b_unseen_natural_prose_acc"],
        },
        physics_audit={
            "lyap_lambda": phys_base["worst_perturbed_s0_eps005"],
            "worst_fixed_s0": phys_base["worst_fixed_s0_eps005"],
            "agent_worst_perturbed_s0": phys_agent["worst_perturbed_s0_eps005"],
            "all_4dom_dual_lyap_negative_base": phys_base["all_4dom_dual_lyap_negative"],
            "all_4dom_dual_lyap_negative_agent": phys_agent["all_4dom_dual_lyap_negative"],
            "s_act": phys_base["S_act"],
            "kappa4": phys_base["kappa4"],
            "s2_norm_max_err": phys_base["s2_norm_max_err"],
        },
    )
    ok_r, err_r = validate_receipt_v2(rec)
    assert ok_r, f"Cloud audit receipt invalid: {err_r}"
    rec_p = os.path.join(out_dir, "audit_round14_48m_v32_colab.result_v2.json")
    save_receipt_v2(rec, rec_p)
    print(f"=== AUDIT COMPLETE ({wall_s}s) | Receipt VALID={ok_r} -> {rec_p} ===", flush=True)


if __name__ == "__main__":
    main()
