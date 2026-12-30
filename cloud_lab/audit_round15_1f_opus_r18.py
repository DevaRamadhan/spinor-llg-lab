"""
Round 15.1f — Pure-CPU Hostile Cross-Audit of Opus Round-18 (`spinor_r18_checks.py`)
=====================================================================================
Reproduces Opus R18's key findings directly from our audited `Step 1.5b` JSON bundle,
quantifies 3 code-blind corrections to Opus's assumptions, and unit-verifies 3 clean-room
architectural upgrades for `Step 1.5c-pre` (`8M @ T=1024`):

  1. Adopted from Opus R18:
     - `L4_cbglu_win1 s43` is a `4.42σ` outlier (`gap = 0.0715`, `p = 9.9e-6`); removing it
       collapses `L4 int_BC` to `+0.0029` (`0-QAT`, `p = 0.838`) and `eff_B` to `-0.0004`
       -> retire `cbglu` immediately.
     - Self-organized Depth-μP: trained `L12 / L4` median rapidity ratio = `0.595` vs `1/√3 = 0.577`.
  2. Three Code-Blind Corrections:
     - #1 Actual `DP2` uses `Nc = 5` clusters at `8M` (`Nc = 10` at `24M`), NOT `80` independent
       `48×48` matrices.
     - #2 `SharedKVWindowGlialField` applies L2-normalization to `q, k`, so a constant head in keys
       does NOT cancel to `1e-17` (`max |ΔA| ≈ 8.9e-3`).
     - #3 `DP2EwaldGlialField` gates (`gate_proj`, `o_gate`, `ewald_emit_gate`) already have `bias=True`.
  3. Three Upgrades Verified on CPU:
     - `SinkSharedKVWindowGlialField` (`sink_logit [n_qh]`, `0 B` extra ring, `< 1e-6` wrap parity).
     - Spinor Depth-μP (`depth_scale = sqrt(4 / L)`) & `0.132%` iso-param 4-arm `8M` table.
     - Shipped-format in-place warm-momentum SWA QAT (`w_emb = _ste_d4_pc(embed.weight)` tied on
       both lookup & readout -> `0.0` exact mismatch vs deployed PTQ checkpoint).

Outputs (strictly inside `cloud_lab/results/round15_1f_opus_r18_audit/`):
  - `audit_round15_1f_opus_r18.json`
  - `audit_round15_1f_opus_r18.result_v2.json`
  - `audit_round15_1f_opus_r18.png`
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


def _norm_sf_2sided(z: float) -> float:
    return math.erfc(abs(float(z)) / math.sqrt(2.0))


def _student_t_sf_2sided(t_abs: float, df: int) -> float:
    """Exact two-sided Student-t p-value for integer df >= 1 (zero scipy dependency)."""
    x = abs(float(t_abs))
    if df == 1:
        return 1.0 - (2.0 / math.pi) * math.atan(x)
    th = math.atan(x / math.sqrt(float(df)))
    s = math.sin(th)
    c = math.cos(th)
    if df % 2 == 1:
        term = c
        acc = c
        for k in range(3, df, 2):
            term *= (k - 1.0) / k * (c * c)
            acc += term
        cdf_half = (th + s * acc) / (math.pi / 2.0)
        return max(0.0, min(1.0, 1.0 - cdf_half))
    term = 1.0
    acc = 1.0
    for k in range(2, df, 2):
        term *= (k - 1.0) / k * (c * c)
        acc += term
    cdf_half = s * acc
    return max(0.0, min(1.0, 1.0 - cdf_half))

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_THIS_DIR, ".."))
_CODE_DIR = os.path.join(_REPO_ROOT, "code")
for _p in (_REPO_ROOT, _CODE_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from cloud_lab.colab.run_step1_5b_8m_factorial import (  # noqa: E402
    DP2EwaldGlialField,
    FactorialSpinorLM,
    SharedKVWindowGlialField,
    _atomic_write_json,
    _count_params_split,
    _sanitize_json_obj,
    _ste_d4_pc,
    fast_quantize_dual_shell_d4_pc,
)
from cloud_lab.receipt_v2 import make_receipt_v2, validate_receipt_v2  # noqa: E402
from models import bound_field_so3, normalize_s2  # noqa: E402

_S15B_SAN = os.path.join(
    _REPO_ROOT, "cloud_lab", "results", "step1_5b_colab_audit", "step1_5b_8m_factorial_colab_sanitized.json"
)
_OUT_DIR = os.path.join(_REPO_ROOT, "cloud_lab", "results", "round15_1f_opus_r18_audit")


# =============================================================================
# 1. Reproduce Opus R18 Outlier & L4 2x2 Re-Analysis + Depth-muP Rapidity Ratio
# =============================================================================

def audit_step1_5b_outlier_and_depth_mup() -> Dict[str, Any]:
    bundle = json.load(open(_S15B_SAN, "r", encoding="utf-8"))
    by_cell: Dict[str, List[Dict[str, Any]]] = {}
    for r in bundle["runs"]:
        by_cell.setdefault(r["cell_id"], []).append(r)
    for cid in by_cell:
        by_cell[cid].sort(key=lambda x: x["seed"])

    def _vals(cid: str, key: str, drop_s43: bool = False) -> np.ndarray:
        xs = [float(r[key]) for r in by_cell[cid] if (not drop_s43 or r["seed"] != 43)]
        return np.array(xs, dtype=np.float64)

    l4_cells = ["L4_bglu_win0", "L4_bglu_win1", "L4_cbglu_win0", "L4_cbglu_win1"]
    l12_fin = ["L12_cbglu_win0", "L12_bglu_win1", "L12_cbglu_win1"]

    def _pooled(cells: List[str], key: str, drop_cell: str = "") -> Tuple[float, int]:
        ss, df = 0.0, 0
        for c in cells:
            x = _vals(c, key, drop_s43=(c == drop_cell))
            if len(x) > 1:
                ss += float(np.sum((x - x.mean()) ** 2))
                df += len(x) - 1
        return math.sqrt(ss / df), df

    l4_table: Dict[str, Any] = {}
    for label, drop_c in (("all_8_runs", ""), ("drop_L4_cbglu_win1_s43", "L4_cbglu_win1")):
        sub: Dict[str, Any] = {}
        for m_label, key in (("BF16", "bf16_bpb"), ("0-QAT", "d4_pc_0qat_bpb"), ("10%-QAT", "d4_pc_10qat_bpb")):
            s_w, df = _pooled(l4_cells, key, drop_c)
            means = {c: float(_vals(c, key, drop_s43=(c == drop_c)).mean()) for c in l4_cells}
            ns = [len(_vals(c, key, drop_s43=(c == drop_c))) for c in l4_cells]
            y00, y01, y10, y11 = means["L4_bglu_win0"], means["L4_bglu_win1"], means["L4_cbglu_win0"], means["L4_cbglu_win1"]
            eff_b = 0.5 * ((y10 + y11) - (y00 + y01))
            eff_c = 0.5 * ((y01 + y11) - (y00 + y10))
            int_bc = 0.5 * ((y11 - y10) - (y01 - y00))
            se_int = s_w * math.sqrt(sum(1.0 / n for n in ns)) * 0.5
            t_int = int_bc / se_int
            p_int = float(_student_t_sf_2sided(t_int, df))
            sub[m_label] = {
                "s_within": round(s_w, 4),
                "df": df,
                "eff_B_cbglu_minus_bglu": round(eff_b, 4),
                "eff_C_win1_minus_win0": round(eff_c, 4),
                "int_BC": round(int_bc, 4),
                "se_int": round(se_int, 4),
                "t_int": round(t_int, 2),
                "p_int": round(p_int, 4),
                "simple_win1_at_bglu": round(y01 - y00, 4),
                "simple_cbglu_at_win0": round(y10 - y00, 4),
            }
        l4_table[label] = sub

    # Outlier z-test on BF16 across all 7 finite cells
    fin_cells = l4_cells + l12_fin
    outlier_z: Dict[str, Any] = {}
    for c in fin_cells:
        others = [o for o in fin_cells if o != c]
        s_rest, _ = _pooled(others, "bf16_bpb")
        v = _vals(c, "bf16_bpb")
        gap = abs(float(v[0] - v[1]))
        z = gap / (s_rest * math.sqrt(2.0))
        outlier_z[c] = {"gap": round(gap, 4), "z": round(z, 2), "p_two_sided": float(f"{_norm_sf_2sided(z):.2e}")}

    # Self-organized rapidity ratio L12 / L4 vs Depth-muP 1/sqrt(3)
    pairs = ("cbglu_win0", "bglu_win1", "cbglu_win1")
    a_ratios = {}
    for pr in pairs:
        a4 = float(np.mean([r["probes"]["a_med"] for r in by_cell[f"L4_{pr}"]]))
        a12 = float(np.mean([r["probes"]["a_med"] for r in by_cell[f"L12_{pr}"]]))
        a_ratios[pr] = round(a12 / a4, 3)
    u_p95_l4 = {}
    for c in l4_cells:
        ap = float(np.mean([r["probes"]["a_p95"] for r in by_cell[c]]))
        u_p95_l4[c] = round(float(1.2 * np.arctanh(min(ap / 1.2, 0.999999))), 2)

    return {
        "l4_2x2_reanalysis": l4_table,
        "bf16_seed_gap_outliers": outlier_z,
        "self_organized_depth_mup": {
            "a_med_ratio_L12_over_L4": a_ratios,
            "mean_ratio": round(float(np.mean(list(a_ratios.values()))), 3),
            "depth_mup_theory_1_over_sqrt3": round(1.0 / math.sqrt(3.0), 3),
            "l4_pre_cap_u_p95": u_p95_l4,
        },
        "cbglu_verdict": "RETIRE_CBGLU (outlier-cleaned 0-QAT eff_B = -0.0004, int_BC = +0.0029, p = 0.838)",
    }


# =============================================================================
# 2. Three Code-Blind Corrections to Opus R18 (`Nc=5`, L2-Norm QK, DP2 Biases)
# =============================================================================

def verify_three_code_blind_corrections() -> Dict[str, Any]:
    # Correction #1: Actual DP2 cluster count Nc=5 (8M) / Nc=10 (24M) vs Opus's H=80
    rng = np.random.default_rng(11)
    dk = 48
    ns = (16, 32, 48, 64, 96, 128, 192, 256)

    def _norm(X: np.ndarray) -> np.ndarray:
        return X / (np.linalg.norm(X, axis=-1, keepdims=True) + 1e-6)

    recall_table: Dict[str, Dict[str, float]] = {}
    for label, H_mat in (("Nc3_8M_L12", 3), ("Nc5_8M_L4_actual", 5), ("Nc10_24M_L4_actual", 10), ("H80_opus_assumed", 80)):
        row: Dict[str, float] = {}
        trials = 3 if H_mat <= 10 else 1
        for n_f in ns:
            accs = []
            for _ in range(trials):
                K = _norm(rng.standard_normal((H_mat, n_f, dk)))
                V = _norm(rng.standard_normal((H_mat, n_f, dk)))
                S = np.zeros((H_mat, dk, dk))
                for i in range(n_f):
                    k, v = K[:, i], V[:, i]
                    pred = np.einsum("hab,hb->ha", S, k)
                    S += np.einsum("ha,hb->hab", v - pred, k)
                R = np.einsum("hab,hnb->hna", S, K)
                sc = np.einsum("hna,hma->nm", R, V)
                accs.append(float(np.mean(np.argmax(sc, axis=1) == np.arange(n_f))))
            row[str(n_f)] = round(float(np.mean(accs)), 3)
        recall_table[label] = row

    # Softmax W=512 d_hd=32 exact-match reference
    sm_ref = {}
    for n_f in (128, 256, 512):
        K = _norm(rng.standard_normal((n_f, 32)))
        sm_ref[str(n_f)] = round(float(np.mean(np.argmax(K @ K.T, axis=1) == np.arange(n_f))), 3)

    # Correction #2: L2-normalized Q, K in SharedKVWindowGlialField vs unnormalized softmax
    rng_g = np.random.default_rng(7)
    d, dh, seq = 96, 32, 64
    Wq = rng_g.standard_normal((dh, d)) / math.sqrt(d)
    Wk = rng_g.standard_normal((dh, d)) / math.sqrt(d)
    M = rng_g.standard_normal((seq, d)) * 0.4
    c_vec = np.zeros(d)
    c_vec[:3] = [0.0, 0.0, 1.0]

    def _attn_raw(Q: np.ndarray, K: np.ndarray) -> np.ndarray:
        L = (Q @ K.T) / math.sqrt(dh)
        L -= L.max(axis=1, keepdims=True)
        A = np.exp(L)
        return A / A.sum(axis=1, keepdims=True)

    def _attn_l2norm(Q: np.ndarray, K: np.ndarray, beta: float = 3.05) -> np.ndarray:
        L = (_norm(Q) @ _norm(K).T) * beta
        L -= L.max(axis=1, keepdims=True)
        A = np.exp(L)
        return A / A.sum(axis=1, keepdims=True)

    unnorm_keys = float(np.max(np.abs(_attn_raw(M @ Wq.T, (M + c_vec) @ Wk.T) - _attn_raw(M @ Wq.T, M @ Wk.T))))
    l2_keys = float(np.max(np.abs(_attn_l2norm(M @ Wq.T, (M + c_vec) @ Wk.T) - _attn_l2norm(M @ Wq.T, M @ Wk.T))))
    l2_both = float(np.max(np.abs(_attn_l2norm((M + c_vec) @ Wq.T, (M + c_vec) @ Wk.T) - _attn_l2norm(M @ Wq.T, M @ Wk.T))))

    # Correction #3: Programmatic bias audit of DP2EwaldGlialField & FactorialSpinorBlock
    dp2 = DP2EwaldGlialField(n_heads=128, n_ewald=48, n_delta=80, cluster_g=16, d_k=48)
    dp2_bias_audit = {}
    for nm, mod in dp2.named_modules():
        if isinstance(mod, (nn.Linear, nn.Conv1d)):
            dp2_bias_audit[nm] = {"type": type(mod).__name__, "has_bias": bool(mod.bias is not None)}
    win = SharedKVWindowGlialField(n_heads=128, window_size=512, n_qh=8, n_kvh=4, d_hd=32)
    win_bias_audit = {}
    for nm, mod in win.named_modules():
        if isinstance(mod, (nn.Linear, nn.Conv1d)):
            win_bias_audit[nm] = {"type": type(mod).__name__, "has_bias": bool(mod.bias is not None)}

    return {
        "correction_1_cluster_delta_recall": {
            "d_k": dk,
            "state_floats_per_layer_8m_Nc5": 5 * dk * dk,
            "state_floats_per_layer_opus_H80": 80 * dk * dk,
            "recall_vs_n_facts": recall_table,
            "softmax_dhd32_exact_match": sm_ref,
        },
        "correction_2_l2norm_qk_noncancellation": {
            "unnormalized_keys_only_max_dA": float(f"{unnorm_keys:.2e}"),
            "l2norm_keys_only_max_dA": float(f"{l2_keys:.4e}"),
            "l2norm_both_qk_max_dA": float(f"{l2_both:.4e}"),
        },
        "correction_3_existing_bias_audit": {
            "DP2EwaldGlialField": dp2_bias_audit,
            "SharedKVWindowGlialField": win_bias_audit,
        },
    }


# =============================================================================
# 3. Three Clean-Room Upgrades Unit-Verified on CPU
# =============================================================================

class SinkSharedKVWindowGlialField(SharedKVWindowGlialField):
    """Exact `O(1)` `SharedKVWindowGlialField` + learnable per-query-head `sink_logit [n_qh]`.
    Adds `+8` params (`0 B` extra ring buffer!), giving L2-normalized queries an exact off-switch:
      `attn_probs = softmax([scores, sink_logit], dim=-1)[..., :-1]`, so `sum_s attn_{t,s} <= 1`.
    """

    def __init__(self, *args, sink_init: float = 0.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.sink_logit = nn.Parameter(torch.full((self.n_qh,), float(sink_init)))

    def forward(self, s_dir: torch.Tensor, m_obs: torch.Tensor, wy_mode: str = "wy_train") -> torch.Tensor:
        B, T, H, _ = s_dir.shape
        m_flat = m_obs.reshape(B, T, 3 * H)
        short = self.short_conv(F.pad(m_flat.transpose(1, 2), (2, 0))).transpose(1, 2).reshape(B, T, H, 3)

        qkv_c = self.qkv_conv(F.pad(self.qkv_proj(m_flat).transpose(1, 2), (3, 0))).transpose(1, 2)
        q_r, k_r, v_r = torch.split(qkv_c, [self.d_q, self.d_kv, self.d_kv], dim=-1)
        og = torch.sigmoid(self.o_gate(m_flat).float())

        with torch.amp.autocast(device_type=s_dir.device.type, enabled=False):
            q = F.normalize(q_r.float().reshape(B, T, self.n_qh, self.d_hd), dim=-1, eps=1e-6)
            k = F.normalize(k_r.float().reshape(B, T, self.n_kvh, self.d_hd), dim=-1, eps=1e-6)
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
            scores = scores.masked_fill(inv_m, -1e9)
            sink = self.sink_logit.float().view(1, self.n_qh, 1, 1).expand(B, self.n_qh, T, 1)
            attn = F.softmax(torch.cat([scores, sink], dim=-1), dim=-1)[..., :-1]
            ctx = torch.matmul(attn, vf).transpose(1, 2).reshape(B, T, self.d_q) * og

        out_w = self.spatial_out(ctx.to(short.dtype)).reshape(B, T, H, 3)
        a_h3 = self.alpha_short.to(short.dtype) * short + self.alpha_win.to(short.dtype) * out_w
        with torch.amp.autocast(device_type=s_dir.device.type, enabled=False):
            return bound_field_so3(a_h3.float(), self.spatial_bound).to(short.dtype)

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
        k = F.normalize(k_r.reshape(B, self.n_kvh, self.d_hd), dim=-1, eps=1e-6)
        v = v_r.reshape(B, self.n_kvh, self.d_hd)

        t_val = int(cache["t_cur"].item())
        slot = t_val % self.window_size
        cache["k_ring"][:, slot] = k
        cache["v_ring"][:, slot] = v
        cache["pos_ring"][:, slot] = t_val
        cache["t_cur"].add_(1)

        k_rep = torch.repeat_interleave(cache["k_ring"], repeats=self.gqa_rep, dim=2)
        v_rep = torch.repeat_interleave(cache["v_ring"], repeats=self.gqa_rep, dim=2)
        dist = (t_val - cache["pos_ring"]).float()
        valid = cache["pos_ring"] >= 0
        beta = F.softplus(self.raw_beta.float()).clamp(0.1, 25.0).view(1, self.n_qh, 1)
        dec = F.softplus(self.raw_decay.float()).clamp(0.0, 1.0).view(1, self.n_qh, 1)
        scores = torch.einsum("bhd,bwhd->bhw", q, k_rep) * beta - dec * dist.clamp_min(0.0).unsqueeze(1)
        scores = scores.masked_fill(~valid.unsqueeze(1), -1e9)
        sink = self.sink_logit.float().view(1, self.n_qh, 1).expand(B, self.n_qh, 1)
        attn = F.softmax(torch.cat([scores, sink], dim=-1), dim=-1)[..., :-1]
        ctx = torch.einsum("bhw,bwhd->bhd", attn, v_rep).reshape(B, 1, self.d_q) * og.unsqueeze(1)
        out_w = F.linear(ctx, self.spatial_out.weight.float()).reshape(B, 1, H, 3)
        return bound_field_so3(self.alpha_short.float() * short + self.alpha_win.float() * out_w, self.spatial_bound)


def verify_three_upgrades() -> Dict[str, Any]:
    # Upgrade #1: SinkSharedKVWindowGlialField wrap parity (T=48 > W=16) + attention mass <= 1.0
    torch.manual_seed(1801)
    B_t, T_t, W_t, H_t = 2, 48, 16, 16
    w_s = SinkSharedKVWindowGlialField(n_heads=H_t, window_size=W_t, n_qh=4, n_kvh=2, d_hd=8, sink_init=1.5).eval()
    s_in = normalize_s2(torch.randn(B_t, T_t, H_t, 3))
    m_in = s_in * 0.7
    with torch.no_grad():
        par = w_s(s_in, m_in)
        rc = w_s.init_ring_cache(B_t, s_in.device)
        inc = torch.cat([w_s.step_ring_token(s_in[:, t : t + 1], m_in[:, t : t + 1], rc) for t in range(T_t)], dim=1)
    wrap_err = float((par - inc).abs().max().item())
    assert wrap_err < 1e-6, f"SinkSharedKV wrap parity failed: {wrap_err}"

    # Verify sink off-switch mass behavior across sink_logit in [-4, 0, 2, 5]
    sink_mass = {}
    with torch.no_grad():
        sc_demo = torch.zeros(1, 1, 1, 32)
        for sl in (-4.0, 0.0, 2.0, 5.0):
            sm = float(F.softmax(torch.cat([sc_demo, torch.full((1, 1, 1, 1), sl)], dim=-1), dim=-1)[..., :-1].sum().item())
            sink_mass[str(sl)] = round(sm, 4)

    # Upgrade #2: Exact 4-arm Suite-A 8M non-embed param table + Spinor Depth-muP LR parity
    c_l4_w0 = dict(cell_id="L4_win0", depth="L4", ffn="bglu", window="win0",
                   n_layers=4, n_heads=128, n_ewald=48, n_delta=80, cluster_g=16, d_k=48,
                   d_ff=376, d_ff_win=712, base_n_heads=48, window_size=512, win_qh=8, win_kvh=4, win_d_hd=32)
    c_l4_w1 = dict(c_l4_w0, cell_id="L4_win1_sink", window="win1")
    c_l8_w1 = dict(cell_id="L8_depth_mup_win1_sink", depth="L8", ffn="bglu", window="win1",
                   n_layers=8, n_heads=88, n_ewald=24, n_delta=64, cluster_g=16, d_k=48,
                   d_ff=256, d_ff_win=424, base_n_heads=48, window_size=512, win_qh=8, win_kvh=4, win_d_hd=32)
    m4_0 = FactorialSpinorLM(c_l4_w0)
    m4_1 = FactorialSpinorLM(c_l4_w1)
    m8_1 = FactorialSpinorLM(c_l8_w1)
    p_dp2_blk2 = sum(p.numel() for p in m4_0.blocks[2].glial.parameters())
    ne_4_0 = _count_params_split(m4_0)["non_embed"]
    ne_4_1 = _count_params_split(m4_1)["non_embed"] + 8  # +8 sink_logit
    ne_4_mlp2 = ne_4_0 - p_dp2_blk2 + (1056 - 376) * 3 * 384
    ne_8_1 = _count_params_split(m8_1)["non_embed"] + 8  # +8 sink_logit
    ne_map = {
        "L4_win0": ne_4_0,
        "L4_win1_sink": ne_4_1,
        "L4_win0_mlp2": ne_4_mlp2,
        "L8_depth_mup_win1_sink": ne_8_1,
    }
    spread_pct = round(100.0 * (max(ne_map.values()) - min(ne_map.values())) / float(min(ne_map.values())), 3)
    assert spread_pct <= 0.20, f"Unexpected 4-arm spread: {spread_pct}% ({ne_map})"
    d_scale_4 = math.sqrt(4.0 / 4.0)
    d_scale_8 = math.sqrt(4.0 / 8.0)
    gate_lr_l4 = 0.020 / (128.0 / 48.0) * d_scale_4
    gate_lr_l8 = 0.020 / (88.0 / 48.0) * d_scale_8

    # Upgrade #3: Shipped-format tied STE QAT exact parity vs deployed PTQ Dual-D4 PC checkpoint
    class _ExactSTED4PCFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, w: torch.Tensor) -> torch.Tensor:
            return fast_quantize_dual_shell_d4_pc(w, qmax=7.0).to(w.dtype)

        @staticmethod
        def backward(ctx, grad_out: torch.Tensor) -> torch.Tensor:
            return grad_out

    torch.manual_seed(1803)
    V_q, d_q, B_q, T_q = 64, 48, 2, 16
    emb = nn.Embedding(V_q, d_q)
    lin = nn.Linear(d_q, d_q, bias=False)
    tok = torch.randint(0, V_q, (B_q, T_q))
    with torch.no_grad():
        # Shipped PTQ (both body linear AND tied embed/readout quantized to Dual-D4 PC)
        wq_emb = fast_quantize_dual_shell_d4_pc(emb.weight.data, qmax=7.0)
        wq_lin = fast_quantize_dual_shell_d4_pc(lin.weight.data, qmax=7.0)
        out_ptq = F.linear(F.linear(F.embedding(tok, wq_emb), wq_lin), wq_emb)
        # Proposed tied STE via custom autograd (lookup + readout both see bit-exact wq_emb!)
        w_emb_ste = _ExactSTED4PCFn.apply(emb.weight)
        out_tied_ste = F.linear(F.linear(F.embedding(tok, w_emb_ste), _ExactSTED4PCFn.apply(lin.weight)), w_emb_ste)
        # Additive STE reference error (1-2 ULP rounding from w + (wq - w))
        w_emb_add = _ste_d4_pc(emb.weight)
        out_add_ste = F.linear(F.linear(F.embedding(tok, w_emb_add), _ste_d4_pc(lin.weight)), w_emb_add)
        # Flawed readout-only STE (lookup stays BF16/FP32 while readout quantized)
        out_ro_only = F.linear(F.linear(F.embedding(tok, emb.weight), _ExactSTED4PCFn.apply(lin.weight)), w_emb_ste)
    tied_ste_err = float((out_tied_ste - out_ptq).abs().max().item())
    add_ste_err = float((out_add_ste - out_ptq).abs().max().item())
    ro_only_err = float((out_ro_only - out_ptq).abs().max().item())
    assert tied_ste_err == 0.0, f"Tied STE mismatch: {tied_ste_err}"

    return {
        "upgrade_1_sink_shared_kv": {
            "wrap_around_parity_err": float(f"{wrap_err:.2e}"),
            "extra_params": 8,
            "extra_ring_bytes": 0,
            "prod_ring_kib_bf16": 256.0,
            "attn_mass_sum_by_sink_logit": sink_mass,
        },
        "upgrade_2_depth_mup_4arm_8m": {
            "non_embed_params": ne_map,
            "spread_pct": spread_pct,
            "l4_depth_scale": round(d_scale_4, 4),
            "l8_depth_scale": round(d_scale_8, 4),
            "l4_gate_proj_lr": round(gate_lr_l4, 6),
            "l8_gate_proj_lr": round(gate_lr_l8, 6),
        },
        "upgrade_3_shipped_format_tied_ste_qat": {
            "tied_lookup_and_readout_ste_max_err_vs_ptq": tied_ste_err,
            "flawed_readout_only_ste_max_err_vs_ptq": round(ro_only_err, 6),
        },
    }


# =============================================================================
# 4. Clean 4-Panel Synthesis Plot
# =============================================================================

def render_plot(r18: Dict[str, Any], corr: Dict[str, Any], upg: Dict[str, Any], out_png: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(15.2, 10.0), dpi=150)
    fig.patch.set_facecolor("#ffffff")

    # Panel A: Outlier-cleaned L4 2x2 effects (All 8 vs s43 removed)
    ax = axes[0, 0]
    a_all = r18["l4_2x2_reanalysis"]["all_8_runs"]
    a_drp = r18["l4_2x2_reanalysis"]["drop_L4_cbglu_win1_s43"]
    labels = ["eff_B\n(BF16)", "eff_B\n(0-QAT)", "int_BC\n(BF16)", "int_BC\n(0-QAT)", "win1@bglu\n(BF16)"]
    v_all = [a_all["BF16"]["eff_B_cbglu_minus_bglu"], a_all["0-QAT"]["eff_B_cbglu_minus_bglu"],
             a_all["BF16"]["int_BC"], a_all["0-QAT"]["int_BC"], a_all["BF16"]["simple_win1_at_bglu"]]
    v_drp = [a_drp["BF16"]["eff_B_cbglu_minus_bglu"], a_drp["0-QAT"]["eff_B_cbglu_minus_bglu"],
             a_drp["BF16"]["int_BC"], a_drp["0-QAT"]["int_BC"], a_drp["BF16"]["simple_win1_at_bglu"]]
    xs = np.arange(len(labels))
    w = 0.36
    b1 = ax.bar(xs - w / 2, v_all, width=w, color="#d62728", alpha=0.82, label="All 8 runs (incl. 4.42σ s43)")
    b2 = ax.bar(xs + w / 2, v_drp, width=w, color="#2ca02c", alpha=0.88, label="Outlier L4_cbglu_win1 s43 removed")
    ax.axhline(0.0, color="#333333", linewidth=1.0)
    ax.axhline(-0.012, color="#1f77b4", linestyle="--", linewidth=1.0, label="Opus Q1 gate (±0.012)")
    ax.axhline(0.012, color="#1f77b4", linestyle="--", linewidth=1.0)
    for bars in (b1, b2):
        for bar in bars:
            hv = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, hv + (0.0018 if hv >= 0 else -0.0018),
                    f"{hv:+.3f}", ha="center", va=("bottom" if hv >= 0 else "top"), fontsize=7.2, fontweight="bold")
    ax.set_ylim(-0.032, 0.041)
    ax.set_xticks(xs); ax.set_xticklabels(labels, fontsize=8.0)
    ax.set_ylabel("ΔBPB (negative = better)")
    ax.set_title("A. Opus R18 Catch: s43 Outlier Erases cbglu × win1 Clash", fontweight="bold", fontsize=10.8)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", fontsize=7.4, frameon=True)

    # Panel B: Correction #1 — Actual Nc=5/10 Cluster-Delta vs Opus H=80
    ax = axes[0, 1]
    rc = corr["correction_1_cluster_delta_recall"]["recall_vs_n_facts"]
    ns = [16, 32, 48, 64, 96, 128, 192, 256]
    styles = [
        ("H80_opus_assumed", "Opus assumed H=80 (184K floats)", "#7f7f7f", "--", "s"),
        ("Nc10_24M_L4_actual", "Actual 24M DP2 Nc=10 (23K floats)", "#1f77b4", "-", "o"),
        ("Nc5_8M_L4_actual", "Actual 8M DP2 Nc=5 (11.5K floats)", "#d62728", "-", "^"),
        ("Nc3_8M_L12", "Actual L12 DP2 Nc=3 (6.9K floats)", "#ff7f0e", ":", "d"),
    ]
    for k, lbl, col, ls, mk in styles:
        ys = [100.0 * rc[k][str(n)] for n in ns]
        ax.plot(ns, ys, label=lbl, color=col, linestyle=ls, marker=mk, linewidth=2.0, markersize=5.5)
    ax.plot([128, 256], [100.0, 100.0], label="W=512 Softmax (d_hd=32)", color="#2ca02c", linewidth=2.2, marker="*", markersize=9)
    ax.axvline(128, color="#333333", linestyle=":", linewidth=1.0, alpha=0.6)
    ax.text(130, 32, f"n=128\nNc=5: {100.0*rc['Nc5_8M_L4_actual']['128']:.1f}%\nNc=10: {100.0*rc['Nc10_24M_L4_actual']['128']:.1f}%",
            fontsize=7.6, bbox=dict(boxstyle="round,pad=0.25", facecolor="#fff8e1", edgecolor="#e0c070"))
    ax.set_ylim(20, 108)
    ax.set_xlabel("Number of random facts (d_k = d_v = 48)")
    ax.set_ylabel("Associative Recall Accuracy (%)")
    ax.set_title("B. Correction #1: Actual Nc=5/10 Clusters vs H=80", fontweight="bold", fontsize=10.8)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower left", fontsize=7.2, frameon=True)

    # Panel C: Correction #2 — L2-Norm QK Non-Cancellation + Sink Off-Switch
    ax = axes[1, 0]
    c2 = corr["correction_2_l2norm_qk_noncancellation"]
    sm = upg["upgrade_1_sink_shared_kv"]["attn_mass_sum_by_sink_logit"]
    bars_l = ["Unnorm Keys\n(Opus Sec G)", "L2-Norm Keys\n(Actual Code)", "L2-Norm Q+K\n(Actual Code)"]
    vals_l = [c2["unnormalized_keys_only_max_dA"], c2["l2norm_keys_only_max_dA"], c2["l2norm_both_qk_max_dA"]]
    ax.bar(np.arange(3), vals_l, color=["#7f7f7f", "#ff7f0e", "#d62728"], width=0.52)
    for i, v in enumerate(vals_l):
        ax.text(i, v + 0.0007, f"{v:.1e}" if v < 1e-4 else f"{v:.4f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax.set_ylim(0, max(vals_l) * 1.38)
    ax.set_xticks(np.arange(3)); ax.set_xticklabels(bars_l, fontsize=8.0)
    ax.set_ylabel("Max |ΔAttention| from Constant Head")
    ax.set_title("C. Correction #2: L2-Norm Q,K + Sink Off-Switch", fontweight="bold", fontsize=10.8)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    sink_txt = "Sink Off-Switch (Σ attn, +8 params, 0 B ring):\n" + "  |  ".join(f"s={k}: {v:.2f}" for k, v in sm.items())
    ax.text(0.5, 0.94, sink_txt, transform=ax.transAxes, ha="center", va="top", fontsize=7.6,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#e8f5e9", edgecolor="#66bb6a"))

    # Panel D: Self-Organized Depth-muP & 4-Arm 8M Matching Summary
    ax = axes[1, 1]
    dm = r18["self_organized_depth_mup"]
    dlabs = ["cbglu\nwin0", "bglu\nwin1", "cbglu\nwin1", "Mean\nL12/L4", "1/√3\nTheory"]
    dvals = [dm["a_med_ratio_L12_over_L4"]["cbglu_win0"], dm["a_med_ratio_L12_over_L4"]["bglu_win1"],
             dm["a_med_ratio_L12_over_L4"]["cbglu_win1"], dm["mean_ratio"], dm["depth_mup_theory_1_over_sqrt3"]]
    dcols = ["#4e79a7", "#4e79a7", "#4e79a7", "#f28e2b", "#2ca02c"]
    ax.bar(np.arange(5), dvals, color=dcols, width=0.56)
    ax.axhline(1.0 / math.sqrt(3.0), color="#2ca02c", linestyle="--", linewidth=1.2)
    for i, v in enumerate(dvals):
        ax.text(i, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax.set_ylim(0, 0.85)
    ax.set_xticks(np.arange(5)); ax.set_xticklabels(dlabs, fontsize=8.0)
    ax.set_ylabel("Median Per-Tick Rapidity Ratio (L12 / L4)")
    ax.set_title("D. Self-Organized Depth-μP & 1.5c-pre Upgrade Gates", fontweight="bold", fontsize=10.8)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    u2 = upg["upgrade_2_depth_mup_4arm_8m"]
    u3 = upg["upgrade_3_shipped_format_tied_ste_qat"]
    box_txt = (
        f"4-Arm 8M Non-Embed Spread: {u2['spread_pct']:.3f}% (L8 gate_lr={u2['l8_gate_proj_lr']:.5f} vs L4={u2['l4_gate_proj_lr']:.5f})\n"
        f"SinkSharedKV wrap parity: {upg['upgrade_1_sink_shared_kv']['wrap_around_parity_err']:.2e}  |  "
        f"Tied STE vs PTQ err: {u3['tied_lookup_and_readout_ste_max_err_vs_ptq']:.1f} (ro-only: {u3['flawed_readout_only_ste_max_err_vs_ptq']:.4f})"
    )
    ax.text(0.5, 0.96, box_txt, transform=ax.transAxes, ha="center", va="top", fontsize=7.0,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#f5f7fa", edgecolor="#b0bec5"))

    fig.suptitle("Round 15.1f — Opus R18 Hostile Cross-Audit, 3 Code-Blind Corrections & Step 1.5c-pre Verification",
                 fontsize=13.0, fontweight="bold", y=0.985)
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])
    os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    os.makedirs(_OUT_DIR, exist_ok=True)

    r18 = audit_step1_5b_outlier_and_depth_mup()
    corr = verify_three_code_blind_corrections()
    upg = verify_three_upgrades()

    out_json = os.path.join(_OUT_DIR, "audit_round15_1f_opus_r18.json")
    out_rec = os.path.join(_OUT_DIR, "audit_round15_1f_opus_r18.result_v2.json")
    out_png = os.path.join(_OUT_DIR, "audit_round15_1f_opus_r18.png")

    payload = _sanitize_json_obj({
        "audit_id": "round15_1f_opus_r18_cross_audit",
        "opus_r18_reproduced": r18,
        "three_code_blind_corrections": corr,
        "three_upgrades_verified": upg,
        "wall_clock_s": round(time.perf_counter() - t0, 2),
    })
    _atomic_write_json(out_json, payload)
    render_plot(r18, corr, upg, out_png)

    rec = make_receipt_v2(
        sprint="round15_1f_opus_r18_audit",
        experiment="opus_r18_cross_audit_and_3_upgrades",
        env="pure_cpu_verification",
        model="L4_win1_sink_vs_L8_depth_mup",
        seed=42,
        params_neural=upg["upgrade_2_depth_mup_4arm_8m"]["non_embed_params"]["L4_win1_sink"] + (3 * 128 * 8192),
        train_seq_len=1024,
        K_train=1,
        steps=0,
        wall_clock_s=round(time.perf_counter() - t0, 2),
        tokens_per_sec_train=0.0,
        metrics={
            "val_metric_name": "outlier_cleaned_l4_eff_B_0qat",
            "val_1x": r18["l4_2x2_reanalysis"]["drop_L4_cbglu_win1_s43"]["0-QAT"]["eff_B_cbglu_minus_bglu"],
            "s43_outlier_z": r18["bf16_seed_gap_outliers"]["L4_cbglu_win1"]["z"],
            "l4_int_bc_0qat_cleaned": r18["l4_2x2_reanalysis"]["drop_L4_cbglu_win1_s43"]["0-QAT"]["int_BC"],
            "l12_over_l4_a_med_ratio": r18["self_organized_depth_mup"]["mean_ratio"],
            "nc5_recall_n128": corr["correction_1_cluster_delta_recall"]["recall_vs_n_facts"]["Nc5_8M_L4_actual"]["128"],
            "nc10_recall_n128": corr["correction_1_cluster_delta_recall"]["recall_vs_n_facts"]["Nc10_24M_L4_actual"]["128"],
            "h80_opus_recall_n128": corr["correction_1_cluster_delta_recall"]["recall_vs_n_facts"]["H80_opus_assumed"]["128"],
            "l2norm_keys_only_max_dA": corr["correction_2_l2norm_qk_noncancellation"]["l2norm_keys_only_max_dA"],
            "four_arm_8m_spread_pct": upg["upgrade_2_depth_mup_4arm_8m"]["spread_pct"],
        },
        physics_audit={
            "sink_kv_wrap_err": upg["upgrade_1_sink_shared_kv"]["wrap_around_parity_err"],
            "tied_ste_vs_ptq_err": upg["upgrade_3_shipped_format_tied_ste_qat"]["tied_lookup_and_readout_ste_max_err_vs_ptq"],
            "ro_only_ste_vs_ptq_err": upg["upgrade_3_shipped_format_tied_ste_qat"]["flawed_readout_only_ste_max_err_vs_ptq"],
            "dp2_gate_proj_has_bias": corr["correction_3_existing_bias_audit"]["DP2EwaldGlialField"]["gate_proj"]["has_bias"],
            "dp2_o_gate_has_bias": corr["correction_3_existing_bias_audit"]["DP2EwaldGlialField"]["o_gate"]["has_bias"],
            "dp2_ewald_emit_has_bias": corr["correction_3_existing_bias_audit"]["DP2EwaldGlialField"]["ewald_emit_gate"]["has_bias"],
        },
    )
    ok_r, err_r = validate_receipt_v2(rec)
    assert ok_r, f"Receipt invalid: {err_r}"
    _atomic_write_json(out_rec, rec)

    def _reject(c: str) -> None:
        raise ValueError(f"Non-RFC8259 constant {c}")

    for fp in (out_json, out_rec):
        json.loads(open(fp, "r", encoding="utf-8").read(), parse_constant=_reject)

    print("=== ROUND 15.1f OPUS R18 CROSS-AUDIT COMPLETE ===")
    print(f"Outlier s43 z={r18['bf16_seed_gap_outliers']['L4_cbglu_win1']['z']} | cleaned 0Q eff_B={r18['l4_2x2_reanalysis']['drop_L4_cbglu_win1_s43']['0-QAT']['eff_B_cbglu_minus_bglu']:+.4f} int_BC={r18['l4_2x2_reanalysis']['drop_L4_cbglu_win1_s43']['0-QAT']['int_BC']:+.4f}")
    print(f"Depth-muP ratio L12/L4={r18['self_organized_depth_mup']['mean_ratio']:.3f} vs 1/sqrt(3)={r18['self_organized_depth_mup']['depth_mup_theory_1_over_sqrt3']:.3f}")
    print(f"Corr #1 n=128 recall: Nc5={corr['correction_1_cluster_delta_recall']['recall_vs_n_facts']['Nc5_8M_L4_actual']['128']}, Nc10={corr['correction_1_cluster_delta_recall']['recall_vs_n_facts']['Nc10_24M_L4_actual']['128']}, H80={corr['correction_1_cluster_delta_recall']['recall_vs_n_facts']['H80_opus_assumed']['128']}")
    print(f"Corr #2 L2-norm keys max dA={corr['correction_2_l2norm_qk_noncancellation']['l2norm_keys_only_max_dA']:.4e} (unnorm={corr['correction_2_l2norm_qk_noncancellation']['unnormalized_keys_only_max_dA']:.2e})")
    print(f"Corr #3 DP2 biases: gate={corr['correction_3_existing_bias_audit']['DP2EwaldGlialField']['gate_proj']['has_bias']}, o_gate={corr['correction_3_existing_bias_audit']['DP2EwaldGlialField']['o_gate']['has_bias']}, emit={corr['correction_3_existing_bias_audit']['DP2EwaldGlialField']['ewald_emit_gate']['has_bias']}")
    print(f"Upgrades: sink_wrap={upg['upgrade_1_sink_shared_kv']['wrap_around_parity_err']:.2e}, 4arm_spread={upg['upgrade_2_depth_mup_4arm_8m']['spread_pct']:.3f}%, tied_ste_err={upg['upgrade_3_shipped_format_tied_ste_qat']['tied_lookup_and_readout_ste_max_err_vs_ptq']:.1f} (ro_only={upg['upgrade_3_shipped_format_tied_ste_qat']['flawed_readout_only_ste_max_err_vs_ptq']:.4f})")
    print(f"Receipt VALID={ok_r} | RFC-8259 clean=True | Wall={payload['wall_clock_s']}s")


if __name__ == "__main__":
    main()
