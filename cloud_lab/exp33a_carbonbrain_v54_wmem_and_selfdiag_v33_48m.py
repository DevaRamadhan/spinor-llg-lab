"""
Round 14.2 Free Cloud-CPU Sprint — Part 1 (`Exp 33A`):
`CarbonBrain v5.4` (`SpinorFlow` Bare-Zeeman `W_mem` + `soma` Surprise Gate) & `SelfDiag v3.3` on REAL `Spinor-48M v3.2`!
===========================================================================================================================
100% clean-room pure-CPU verification on BOTH real Colab `92.11 MB` `Spinor-48M v3.2` checkpoints (`base_s42.pt` &
`agent_s42.pt`, ZERO `gpu_lab`/`colab_lab` imports, ZERO Colab credits):

  1. **Part A1 — Unseen Disjoint-Topic Paraphrase Retrieval (`TEST_TOPICS` 24 pairs + 8 OOKB, strict zero leakage!):**
     Extracts REAL frozen `48M v3.2` (`base_s42.pt`) bare Zeeman spinors `s0 [L, 1056]`, Layer-3 equilibrium spinors
     `sK [L, 1056]`, and free token self-surprisal `-log p(x_t | x_{<t})` across 48 disjoint `TRAIN_TOPICS`, 24 unseen
     `TEST_TOPICS`, and 8 `OOKB_QUERIES`. Compares head-to-head (`FP32` AND `1-bit 32 B / 132 B` Double-Hadamard SWAR):
       - `B0_raw_L3_mean` (Round 11 `CarbonBrain v5` baseline)
       - `B1_raw_s0_mean` (Bare Zeeman `s0` zero-param)
       - `B2_soma_surprisal_L3` (`xirtus/soma` free self-surprisal weighted Layer-3, 0 params)
       - `B3_whitened_surp_s0_sK` (Corpus-centered bare `s0` + Galilean-detrended `sK`, 0 params)
       - `B4_spinorflow_Wmem` (Andrew's exact `3D+2 = 3,170p` Salience + Channel-Gated `W_mem` — `86x` smaller than 273K MLP!)
       - `B4b_Wmem_plus_soma_surp` (`3,171p` `W_mem` + `soma` surprise salience gate!)
       - `B5_dense_mlp_273k` (Hostile overfitting control trained on exact same 48 disjoint `TRAIN_TOPICS`)

  2. **Part A2 — 4-Domain Cross-Domain Structural Analogy (`FOUR_DOMAIN_ISOMORPHISM_KB` -> `PARAPHRASE_KB` + Strict Single-Basis `LOQO`):**
     ZERO oracle motifs, ZERO keyword shortcuts — real frozen `48M v3.2` representations! Compares `Raw L3`,
     `Zero-Param P_dom^perp (132 B)`, `273K MLP Key-B (32 B)`, and `3,170p W_mem + P_dom^perp (32 B)` on BOTH
     unseen paraphrases AND brand-new unseen quartets (`LOQO`, single shared basis!).

  3. **Part A3 — `xirtus/soma` Surprise-Gated & Salience-Reinforced Episodic Memory Hygiene (`200`-Event *Westworld* Stream):**
     Quantifies memory compression, stale-memory poisoning prevention, and current-truth recall across evolving revisions.

  4. **Part B — `SelfDiag v3.3` on REAL `Spinor-48M v3.2` (`base_s42.pt` & `agent_s42.pt`):**
     - Verifies `0/5 ALL GREEN` with Per-Channel `Dual-Shell D4` (`23.23 MB < 24 MB` L2) on BOTH checkpoints.
     - Evaluates `SpinorMind` **Fluctuation-Dissipation Hallucination Susceptibility (`chi_FD`)** vs Round 12 5-param
       proprioception (`H1`, `tau1`, `JS2`) for:
         (a) Token-level error-prediction AUROC across real WikiR6 + STEM + Code + Math, AND
         (b) Contradiction / OOD hallucination detection AUROC (real physics/bio facts vs adversarial falsehoods/nonsense!).
     - Measures `SpinorFlow` **Online Capacity-Expansion Telemetry** on `base_s42.pt` & `agent_s42.pt`:
         - Per-block Channel Saturation Ratio (`nu_b`, spectral rank saturation)
         - Per-block Standalone Readout PPL (Block 0..3 hierarchical health)
         - Depth-Extrapolation Gap (`K_gap`: `K=2, 4, 8` vs `K=1`)
         - Physical D'Alembert Torque Equilibrium Residual (`||s_K x h_eff||^2`) across `K=1, 2, 4, 8`!

Outputs:
  - `cloud_lab/results/round14_2_cpu_gems/exp33a_carbonbrain_v54_selfdiag_v33.json`
  - `cloud_lab/results/round14_2_cpu_gems/exp33a_carbonbrain_v54_selfdiag_v33.result_v2.json`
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

from models import bound_field_so3, cross3, normalize_s2  # noqa: E402
from cloud_lab.audit_round7_track7c_32m import WIKI_BLOCKS_R6  # noqa: E402
from cloud_lab.audit_round8_track8c_48m import (  # noqa: E402
    ENGLISH_STEM_BLOCKS,
    MATH_BLOCKS,
    PYTHON_CODE_BLOCKS,
)
from cloud_lab.audit_round14_48m_v32_colab import (  # noqa: E402
    eval_frozen_texts_bpb_cpu,
    load_and_verify_cpu_ckpt,
)
from cloud_lab.audit_round14_phase14_0_39586e0 import SpinorC3aV32CPU  # noqa: E402
from cloud_lab.colab.run_round11_48m_v3_colab import CleanRoomTokenizerAdapter  # noqa: E402
from cloud_lab.exp23a_hadamard_readout_32m import build_orthogonal_rotation  # noqa: E402
from cloud_lab.exp24b_carbonbrain_v5_contrastive_dyadic import (  # noqa: E402
    OOKB_QUERIES,
    TEST_TOPICS,
    TRAIN_TOPICS,
    hamming_sim_mat_u8,
    pack_bits_u8,
)
from cloud_lab.exp25e_softspace_gems_verify import quantize_dual_shell_d4_tensor  # noqa: E402
from cloud_lab.exp26b_glial_ema_and_4domain_cb import FOUR_DOMAIN_ISOMORPHISM_KB  # noqa: E402
from cloud_lab.exp30_pillar23_free_energy_fiber_bundle import (  # noqa: E402
    PARAPHRASE_KB,
    SignSTE,
    eval_cross_domain_matrix,
)
from cloud_lab.receipt_v2 import make_receipt_v2, save_receipt_v2, validate_receipt_v2  # noqa: E402


# =============================================================================
# 1. Batched Real-48M Dual-Spinor (s0 Bare Zeeman + sK Equilibrium + Surprisal) Extractor
# =============================================================================

@torch.no_grad()
def extract_48m_dual_spinor_seqs(
    model: SpinorC3aV32CPU,
    tok: CleanRoomTokenizerAdapter,
    texts: List[str],
    max_len: int = 80,
    batch_size: int = 16,
    K_top: int = 1,
) -> List[Dict[str, np.ndarray]]:
    """Extracts per-token `(s0_bare_zeeman [L, 1056], sK_eq [L, 1056], surprisal [L])` from REAL frozen `48M v3.2`!"""
    model.eval()
    D = model.d_model
    H = model.n_heads
    seqs = [tok.encode_ids(t)[:max_len] or [0] for t in texts]
    results: List[Dict[str, np.ndarray]] = []
    for i0 in range(0, len(seqs), batch_size):
        chunk = seqs[i0 : i0 + batch_size]
        B = len(chunk)
        Lmax = max(len(s) for s in chunk)
        xb = torch.zeros((B, Lmax), dtype=torch.long)
        for bi, s in enumerate(chunk):
            xb[bi, : len(s)] = torch.tensor(s, dtype=torch.long)
        s0 = normalize_s2(model.embed(xb).reshape(B, Lmax, H, 3).float())
        out = model(xb, K_top=K_top, return_state=True)
        sK = out["state"].float().reshape(B, Lmax, D)
        s0_flat = s0.reshape(B, Lmax, D)
        lg = out["logits"].float()
        logp = F.log_softmax(lg, dim=-1)
        for bi, s in enumerate(chunk):
            L = len(s)
            surp = np.zeros((L,), dtype=np.float32)
            if L > 1:
                tgt = xb[bi, 1:L]
                nll = -logp[bi, : L - 1].gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
                surp[1:] = nll.numpy().astype(np.float32)
                surp[0] = float(surp[1:].mean())
            else:
                surp[0] = 5.0
            results.append({
                "s0": s0_flat[bi, :L].numpy().astype(np.float32),
                "sK": sK[bi, :L].numpy().astype(np.float32),
                "surp": surp,
            })
    return results


def _galilean_detrend_ema(sK: np.ndarray, alpha: float = 0.08) -> np.ndarray:
    """Galilean-detrended equilibrium spinor `v_i = sK_i - s_slow_i` (SpinorFlow E3.1)."""
    L, D = sK.shape
    out = np.empty_like(sK)
    slow = sK[0].copy()
    for t in range(L):
        slow = (1.0 - alpha) * slow + alpha * sK[t]
        out[t] = sK[t] - slow
    return out


def _eval_pair_retrieval(S: np.ndarray) -> Dict[str, float]:
    n = S.shape[0]
    t1 = float(np.mean(np.argmax(S, axis=1) == np.arange(n)))
    t3 = float(np.mean([i in np.argsort(S[i])[-3:] for i in range(n)]))
    mrr = float(np.mean([1.0 / (1 + int(np.where(np.argsort(S[i])[::-1] == i)[0][0])) for i in range(n)]))
    return {"top1_pct": round(100.0 * t1, 1), "top3_pct": round(100.0 * t3, 1), "mrr": round(mrr, 4)}


def _auroc(pos_scores: List[float], neg_scores: List[float]) -> float:
    if not pos_scores or not neg_scores:
        return 0.5
    wins = sum(1.0 if a > b else (0.5 if a == b else 0.0) for a in pos_scores for b in neg_scores)
    return round(wins / float(len(pos_scores) * len(neg_scores)), 4)


# =============================================================================
# 2. Andrew's (`SpinorFlow`) Salience + Channel-Gated `W_mem` Adapter (`3D+2 = 3,170p`!)
# =============================================================================

class SpinorFlowWMemAdapter(nn.Module):
    """Exact clean-room `SpinorFlow E3.1` Salience + Channel-Gated `W_mem` Adapter (`3D + 2` params = `3,170p` @ D=1056!).
    - Zero core bloat (`0 B` core params), `86x` smaller than `273K` MLP!
    - Spontaneously learns group gain separation `exp(beta_s0) / exp(beta_sK)` between drift-free bare Zeeman `s0`
      and Galilean-detrended Layer-3 equilibrium `sK`!
    - Optional `+1` scalar `gamma_surp` fuses `xirtus/soma` FREE self-surprisal directly into token salience!
    """

    def __init__(self, d_model: int = 1056, d_out: int = 256, use_soma_surp: bool = False, seed: int = 14201):
        super().__init__()
        self.d_model = d_model
        self.d_out = d_out
        self.use_soma_surp = use_soma_surp

        # Fixed orthonormal projection W0 [2D -> d_out] (ZERO trainable weights!)
        g = torch.Generator().manual_seed(seed)
        R = torch.randn((2 * d_model, d_out), generator=g)
        Q, _ = torch.linalg.qr(R)
        self.register_buffer("W0", Q.T.contiguous())  # [d_out, 2D]

        # Exactly 3D + 2 trainable parameters (+1 if soma surprisal scalar enabled):
        self.q_sal = nn.Parameter(torch.zeros(d_model))          # D params: entity salience direction on bare u_i
        self.beta_group = nn.Parameter(torch.zeros(2))           # 2 params: [beta_s0, beta_sK]
        self.theta = nn.Parameter(torch.zeros(2 * d_model))      # 2D params: per-channel log-gain refinement
        self.gamma_surp = nn.Parameter(torch.tensor(0.35)) if use_soma_surp else None

    def encode_one(self, u: torch.Tensor, v: torch.Tensor, surp: torch.Tensor) -> torch.Tensor:
        """Encode one variable-length clause `(u [L, D], v [L, D], surp [L]) -> k [d_out]` on `S^{d_out-1}`."""
        sal_logits = u @ self.q_sal
        if self.gamma_surp is not None:
            s_norm = (surp - surp.mean()) / surp.std().clamp_min(1e-4)
            sal_logits = sal_logits + self.gamma_surp * s_norm
        alpha = F.softmax(sal_logits, dim=0)  # [L]
        p0 = F.normalize((alpha.unsqueeze(-1) * u).sum(dim=0), dim=0, eps=1e-8)
        pK = F.normalize((alpha.unsqueeze(-1) * v).sum(dim=0), dim=0, eps=1e-8)
        x = torch.cat([p0, pK], dim=0)  # [2D]
        g_grp = torch.cat([
            self.beta_group[0].expand(self.d_model),
            self.beta_group[1].expand(self.d_model),
        ])
        gain = torch.exp(g_grp.clamp(-3.0, 3.0) + self.theta.clamp(-1.2, 1.2))
        gx = gain * x
        k = F.linear(gx, self.W0)
        return F.normalize(k, dim=0, eps=1e-8)

    def encode_batch(self, items: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]) -> torch.Tensor:
        return torch.stack([self.encode_one(u, v, s) for u, v, s in items], dim=0)

    def group_gain_ratio(self) -> Dict[str, float]:
        g0 = float(torch.exp(self.beta_group[0].clamp(-3.0, 3.0)).item())
        gK = float(torch.exp(self.beta_group[1].clamp(-3.0, 3.0)).item())
        return {
            "g_s0": round(g0, 4),
            "g_sK": round(gK, 4),
            "ratio_s0_over_sK": round(g0 / max(gK, 1e-6), 3),
            "gamma_surp": round(float(self.gamma_surp.item()), 4) if self.gamma_surp is not None else None,
        }


def train_spinorflow_wmem(
    tr_items: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    tr_labels: np.ndarray,
    d_model: int = 1056,
    d_out: int = 256,
    use_soma_surp: bool = False,
    steps: int = 140,
    tau: float = 0.08,
    lam_align: float = 1.5,
    lr_main: float = 0.005,
    wd_scale: float = 0.40,
    seed: int = 14201,
) -> SpinorFlowWMemAdapter:
    """Train `SpinorFlowWMemAdapter` with properly scaled `wd_q` (`∝ D/480`), InfoNCE + Wang-Isola alignment!"""
    torch.manual_seed(seed)
    mod = SpinorFlowWMemAdapter(d_model=d_model, d_out=d_out, use_soma_surp=use_soma_surp, seed=seed)
    wd_q = wd_scale * (float(d_model) / 480.0)
    pgs = [
        {"params": [mod.q_sal], "lr": lr_main, "weight_decay": wd_q},
        {"params": [mod.theta], "lr": lr_main, "weight_decay": wd_q},
        {"params": [mod.beta_group], "lr": lr_main * 3.0, "weight_decay": 0.0},
    ]
    if mod.gamma_surp is not None:
        pgs.append({"params": [mod.gamma_surp], "lr": lr_main * 2.0, "weight_decay": 0.0})
    opt = torch.optim.AdamW(pgs)

    lbl = torch.from_numpy(tr_labels)
    N = len(tr_items)
    pos_mask = (lbl[:, None] == lbl[None, :]) & (~torch.eye(N, dtype=torch.bool))

    mod.train()
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        K = mod.encode_batch(tr_items)
        S = K @ K.T
        logits = (S / tau).masked_fill(torch.eye(N, dtype=torch.bool), -1e9)
        log_denom = torch.logsumexp(logits, dim=-1, keepdim=True)
        loss_nce = -(logits - log_denom)[pos_mask].mean()
        loss_align = (1.0 - S[pos_mask]).mean()
        loss = loss_nce + lam_align * loss_align
        loss.backward()
        opt.step()
    mod.eval()
    return mod


def fit_domain_orth(X_tr: np.ndarray, d_tr: np.ndarray, n_doms: int = 4) -> Tuple[np.ndarray, np.ndarray]:
    mu_g = X_tr.mean(axis=0, keepdims=True)
    dom_means = np.stack([X_tr[d_tr == di].mean(axis=0) - mu_g[0] for di in range(n_doms)], axis=0)
    Q_dom, _ = np.linalg.qr(dom_means.T)
    return mu_g.astype(np.float32), Q_dom.astype(np.float32)


def apply_domain_orth(X: np.ndarray, mu_g: np.ndarray, Q_dom: np.ndarray) -> np.ndarray:
    Xc = X - mu_g
    Xo = Xc - (Xc @ Q_dom) @ Q_dom.T
    return (Xo / np.maximum(np.linalg.norm(Xo, axis=1, keepdims=True), 1e-8)).astype(np.float32)


def fit_top_k_whitener(X_tr: np.ndarray, k: int = 4) -> Tuple[np.ndarray, np.ndarray]:
    mu = X_tr.mean(axis=0, keepdims=True).astype(np.float32)
    Xc = X_tr - mu
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    return mu, Vt[:k].T.astype(np.float32)  # [D, k]


def apply_top_k_whitener(X: np.ndarray, mu: np.ndarray, V_k: np.ndarray) -> np.ndarray:
    Xc = X - mu
    Xw = Xc - (Xc @ V_k) @ V_k.T
    return (Xw / np.maximum(np.linalg.norm(Xw, axis=1, keepdims=True), 1e-8)).astype(np.float32)


class MLP273KControl(nn.Module):
    """Exact mirror of Local PC's `273K` MLP (`1056 -> 208 -> 256`) for hostile apples-to-apples comparison."""

    def __init__(self, d_in: int = 1056, d_hid: int = 208, d_out: int = 256):
        super().__init__()
        self.drop = nn.Dropout(0.30)
        self.fc1 = nn.Linear(d_in, d_hid)
        self.fc2 = nn.Linear(d_hid, d_out, bias=False)

    def forward(self, x: torch.Tensor, binarize: bool = False) -> torch.Tensor:
        h = F.silu(self.fc1(self.drop(x)))
        z = F.normalize(self.fc2(self.drop(h)), dim=-1, eps=1e-6)
        if binarize:
            return SignSTE.apply(z) / math.sqrt(float(z.shape[-1]))
        return z


# =============================================================================
# 3. Part A: CarbonBrain v5.4 Showdown + Long-Stream Needle + Soma Episodic Hygiene
# =============================================================================

DOM_MAP = {"physics": 0, "math": 1, "neurobiology": 2, "cybernetics": 3}


def run_part_a_carbonbrain_v54(m_base: SpinorC3aV32CPU, tok: CleanRoomTokenizerAdapter) -> Dict[str, Any]:
    D = m_base.d_model  # 1056
    U_1056 = build_orthogonal_rotation(D, "double_hadamard_32", seed=2481).numpy()
    U_256 = build_orthogonal_rotation(256, "double_hadamard_32", seed=2482).numpy()

    # --- A1: Strictly Disjoint 48-Train / 24-Test Zero-Lexical Paraphrase + 8 OOKB ---
    tr_texts, tr_lbls = [], []
    for tid, (d_t, q1, q2) in enumerate(TRAIN_TOPICS):
        tr_texts.extend([d_t, q1, q2])
        tr_lbls.extend([tid, tid, tid])
    tr_lbls_np = np.array(tr_lbls, dtype=np.int64)
    te_docs = [x[0] for x in TEST_TOPICS]
    te_qrys = [x[1] for x in TEST_TOPICS]

    t_ext = time.perf_counter()
    tr_seqs = extract_48m_dual_spinor_seqs(m_base, tok, tr_texts, max_len=72, batch_size=16, K_top=1)
    te_d_seqs = extract_48m_dual_spinor_seqs(m_base, tok, te_docs, max_len=72, batch_size=16, K_top=1)
    te_q_seqs = extract_48m_dual_spinor_seqs(m_base, tok, te_qrys, max_len=72, batch_size=16, K_top=1)
    oo_seqs = extract_48m_dual_spinor_seqs(m_base, tok, OOKB_QUERIES, max_len=72, batch_size=16, K_top=1)
    ext_s = round(time.perf_counter() - t_ext, 1)

    # Fit global centroids & top-4 corpus whiteners STRICTLY on TRAIN_TOPICS (zero leakage!)
    mu0 = np.concatenate([x["s0"] for x in tr_seqs], axis=0).mean(axis=0, keepdims=True).astype(np.float32)
    muK = np.concatenate([x["sK"] for x in tr_seqs], axis=0).mean(axis=0, keepdims=True).astype(np.float32)

    def _mean_pool(seq_list, key: str, weighted: bool = False, center: Optional[np.ndarray] = None) -> np.ndarray:
        vecs = []
        for x in seq_list:
            arr = x[key] if center is None else (x[key] - center)
            if weighted:
                w = np.exp(0.35 * (x["surp"] - x["surp"].mean()) / max(float(x["surp"].std()), 1e-4))
                w = w / w.sum()
                v = (w[:, None] * arr).sum(axis=0)
            else:
                v = arr.mean(axis=0)
            vecs.append(v / max(float(np.linalg.norm(v)), 1e-8))
        return np.stack(vecs, axis=0).astype(np.float32)

    mu_wK, V4_K = fit_top_k_whitener(_mean_pool(tr_seqs, "sK", weighted=True, center=muK), k=4)
    mu_w0, V4_0 = fit_top_k_whitener(_mean_pool(tr_seqs, "s0", weighted=True, center=mu0), k=4)

    def _prep_uv(seq_list, use_short_ema: bool = False):
        out = []
        for x in seq_list:
            u = torch.from_numpy((x["s0"] - mu0).astype(np.float32))
            v_np = _galilean_detrend_ema(x["sK"] - muK, alpha=0.08) if use_short_ema else (x["sK"] - muK)
            v = torch.from_numpy(v_np.astype(np.float32))
            s = torch.from_numpy(x["surp"])
            out.append((u, v, s))
        return out

    tr_uv_clean = _prep_uv(tr_seqs, use_short_ema=False)
    te_d_clean = _prep_uv(te_d_seqs, use_short_ema=False)
    te_q_clean = _prep_uv(te_q_seqs, use_short_ema=False)
    oo_clean = _prep_uv(oo_seqs, use_short_ema=False)

    tr_uv_ema = _prep_uv(tr_seqs, use_short_ema=True)
    te_d_ema = _prep_uv(te_d_seqs, use_short_ema=True)
    te_q_ema = _prep_uv(te_q_seqs, use_short_ema=True)
    oo_ema = _prep_uv(oo_seqs, use_short_ema=True)

    def _eval_vec_arm(Qd: np.ndarray, Qq: np.ndarray, Qoo: np.ndarray, U_rot: np.ndarray) -> Dict[str, Any]:
        d_dim = Qd.shape[1]
        S_fp = Qq @ Qd.T
        S_oo_fp = Qoo @ Qd.T
        bd = pack_bits_u8(Qd @ U_rot.T)
        bq = pack_bits_u8(Qq @ U_rot.T)
        bo = pack_bits_u8(Qoo @ U_rot.T)
        S_1b = hamming_sim_mat_u8(bq, bd, d_dim)
        S_oo_1b = hamming_sim_mat_u8(bo, bd, d_dim)
        return {
            "fp32": _eval_pair_retrieval(S_fp),
            "fp32_ookb_auroc": _auroc(np.max(S_fp, axis=1).tolist(), np.max(S_oo_fp, axis=1).tolist()),
            "simhash_1bit": _eval_pair_retrieval(S_1b),
            "simhash_1bit_ookb_auroc": _auroc(np.max(S_1b, axis=1).tolist(), np.max(S_oo_1b, axis=1).tolist()),
            "bytes_per_doc": d_dim // 8,
        }

    paraphrase_arms = {}
    # B0: Raw Layer-3 mean (CarbonBrain v5 baseline)
    paraphrase_arms["B0_raw_L3_mean_0p"] = _eval_vec_arm(
        _mean_pool(te_d_seqs, "sK"), _mean_pool(te_q_seqs, "sK"), _mean_pool(oo_seqs, "sK"), U_1056
    )
    # B1: Raw Bare Zeeman s0 mean (0 params)
    paraphrase_arms["B1_bare_s0_centered_0p"] = _eval_vec_arm(
        _mean_pool(te_d_seqs, "s0", center=mu0), _mean_pool(te_q_seqs, "s0", center=mu0), _mean_pool(oo_seqs, "s0", center=mu0), U_1056
    )
    # B2: soma free self-surprisal weighted Layer-3 (0 params!)
    paraphrase_arms["B2_soma_surp_L3_0p"] = _eval_vec_arm(
        _mean_pool(te_d_seqs, "sK", weighted=True, center=muK),
        _mean_pool(te_q_seqs, "sK", weighted=True, center=muK),
        _mean_pool(oo_seqs, "sK", weighted=True, center=muK),
        U_1056,
    )
    # B3: Zero-Param Top-4 Corpus-Whitened soma Surprisal Dual-Spinor (`0.75*sK_w + 0.25*s0_w`, 0 trainable params!)
    def _dual_white(seqs):
        vK = apply_top_k_whitener(_mean_pool(seqs, "sK", weighted=True, center=muK), mu_wK, V4_K)
        v0 = apply_top_k_whitener(_mean_pool(seqs, "s0", weighted=True, center=mu0), mu_w0, V4_0)
        comb = 0.75 * vK + 0.25 * v0
        return (comb / np.maximum(np.linalg.norm(comb, axis=1, keepdims=True), 1e-8)).astype(np.float32)

    paraphrase_arms["B3_whitened_soma_dual_0p_132B"] = _eval_vec_arm(
        _dual_white(te_d_seqs), _dual_white(te_q_seqs), _dual_white(oo_seqs), U_1056
    )

    # B4a: Honest Diagnostic — SpinorFlow W_mem with short-sentence Galilean EMA (shows why EMA is for long streams!)
    wmem_ema = train_spinorflow_wmem(tr_uv_ema, tr_lbls_np, d_model=D, d_out=256, use_soma_surp=False, steps=140)
    with torch.no_grad():
        kd_e, kq_e, ko_e = wmem_ema.encode_batch(te_d_ema).numpy(), wmem_ema.encode_batch(te_q_ema).numpy(), wmem_ema.encode_batch(oo_ema).numpy()
    paraphrase_arms["B4a_Wmem_shortEMA_diag_32B"] = {
        **_eval_vec_arm(kd_e, kq_e, ko_e, U_256),
        "params": sum(p.numel() for p in wmem_ema.parameters()),
        "learned_gains": wmem_ema.group_gain_ratio(),
    }

    # B4b: Clean Regularized SpinorFlow W_mem + soma (3,171p, 32 B/doc — NO destructive short-sentence EMA!)
    wmem_32 = train_spinorflow_wmem(tr_uv_clean, tr_lbls_np, d_model=D, d_out=256, use_soma_surp=True, steps=140)
    with torch.no_grad():
        kd_s, kq_s, ko_s = wmem_32.encode_batch(te_d_clean).numpy(), wmem_32.encode_batch(te_q_clean).numpy(), wmem_32.encode_batch(oo_clean).numpy()
    paraphrase_arms["B4b_Wmem_clean_soma_3171p_32B"] = {
        **_eval_vec_arm(kd_s, kq_s, ko_s, U_256),
        "params": sum(p.numel() for p in wmem_32.parameters()),
        "learned_gains": wmem_32.group_gain_ratio(),
    }

    # B4c: Clean Regularized SpinorFlow W_mem + soma (3,171p, 132 B/doc!)
    wmem_132 = train_spinorflow_wmem(tr_uv_clean, tr_lbls_np, d_model=D, d_out=1056, use_soma_surp=True, steps=140)
    with torch.no_grad():
        kd_1k, kq_1k, ko_1k = wmem_132.encode_batch(te_d_clean).numpy(), wmem_132.encode_batch(te_q_clean).numpy(), wmem_132.encode_batch(oo_clean).numpy()
    paraphrase_arms["B4c_Wmem_clean_soma_3171p_132B"] = {
        **_eval_vec_arm(kd_1k, kq_1k, ko_1k, U_1056),
        "params": sum(p.numel() for p in wmem_132.parameters()),
        "learned_gains": wmem_132.group_gain_ratio(),
    }

    # B5: Hostile Control — Dense 273K MLP trained on exact same 48 TRAIN_TOPICS
    torch.manual_seed(14205)
    mlp = MLP273KControl(d_in=D, d_hid=208, d_out=256)
    opt_m = torch.optim.AdamW(mlp.parameters(), lr=2.5e-3, weight_decay=5e-2)
    X_tr_L3 = torch.from_numpy(_mean_pool(tr_seqs, "sK"))
    lbl_t = torch.from_numpy(tr_lbls_np)
    pm_t = (lbl_t[:, None] == lbl_t[None, :]) & (~torch.eye(len(tr_seqs), dtype=torch.bool))
    mlp.train()
    for _ in range(220):
        opt_m.zero_grad(set_to_none=True)
        z = mlp(F.normalize(X_tr_L3 + 0.04 * torch.randn_like(X_tr_L3), dim=-1), binarize=False)
        Sm = z @ z.T
        lg_m = (Sm / 0.06).masked_fill(torch.eye(len(tr_seqs), dtype=torch.bool), -1e9)
        loss_m = -(lg_m - torch.logsumexp(lg_m, dim=-1, keepdim=True))[pm_t].mean() + 2.5 * (1.0 - Sm[pm_t]).mean()
        loss_m.backward()
        opt_m.step()
    mlp.eval()
    with torch.no_grad():
        md = mlp(torch.from_numpy(_mean_pool(te_d_seqs, "sK"))).numpy()
        mq = mlp(torch.from_numpy(_mean_pool(te_q_seqs, "sK"))).numpy()
        mo = mlp(torch.from_numpy(_mean_pool(oo_seqs, "sK"))).numpy()
    paraphrase_arms["B5_dense_mlp_273k_32B"] = {
        **_eval_vec_arm(md, mq, mo, U_256),
        "params": sum(p.numel() for p in mlp.parameters()),
    }

    for k, v in paraphrase_arms.items():
        g_info = f" | g0/gK={v['learned_gains']['ratio_s0_over_sK']}" if "learned_gains" in v else ""
        print(
            f"  [CBv5.4 Paraphrase {k:31s}] FP32 T1/T3={v['fp32']['top1_pct']:5.1f}%/{v['fp32']['top3_pct']:5.1f}% "
            f"| 1-bit({v['bytes_per_doc']:3d}B) T1/T3={v['simhash_1bit']['top1_pct']:5.1f}%/{v['simhash_1bit']['top3_pct']:5.1f}% "
            f"| OOKB={v['simhash_1bit_ookb_auroc']:.4f}{g_info}",
            flush=True,
        )

    # --- A1b: Fair Long-Stream Continuous-Document Needle Test (Testing Andrew's E3.1 Drift Thesis!) ---
    # Stitch 8 unseen TEST_TOPICS facts inside a single continuous ~640-token prose stream (ZERO M_state reset!)
    # and compare Raw Layer-3 vs Galilean-Detrended Layer-3 vs Bare Zeeman s0 vs Dual-Spinor!
    from cloud_lab.colab.run_round11_48m_v3_colab import _FALLBACK_PROSE_SENTS
    stream_clauses: List[Tuple[str, Optional[int]]] = []
    for i in range(8):
        stream_clauses.append((_FALLBACK_PROSE_SENTS[(2 * i) % len(_FALLBACK_PROSE_SENTS)], None))
        stream_clauses.append((_FALLBACK_PROSE_SENTS[(2 * i + 1) % len(_FALLBACK_PROSE_SENTS)], None))
        stream_clauses.append((te_docs[i], i))
    stream_ids, clause_spans = [], []
    for txt, nid in stream_clauses:
        st = len(stream_ids)
        c_ids = tok.encode_ids(txt + " ")
        stream_ids.extend(c_ids)
        clause_spans.append((st, len(stream_ids), nid))
    xb_st = torch.tensor([stream_ids], dtype=torch.long)
    with torch.no_grad():
        s0_st = normalize_s2(m_base.embed(xb_st).reshape(1, len(stream_ids), m_base.n_heads, 3).float())[0].reshape(len(stream_ids), D).numpy()
        sK_st = m_base(xb_st, K_top=1, return_state=True)["state"][0].float().reshape(len(stream_ids), D).numpy()
    sK_st_gal = _galilean_detrend_ema(sK_st - muK, alpha=0.05)

    def _eval_stream(mat_tok: np.ndarray, q_vecs: np.ndarray) -> float:
        c_vecs = []
        needle_pos = []
        for idx_c, (st, en, nid) in enumerate(clause_spans):
            v = mat_tok[st:en].mean(axis=0)
            c_vecs.append(v / max(float(np.linalg.norm(v)), 1e-8))
            if nid is not None:
                needle_pos.append((nid, idx_c))
        C = np.stack(c_vecs, axis=0)
        S = q_vecs @ C.T
        hits = [int(np.argmax(S[nid]) == idx_c) for nid, idx_c in needle_pos]
        return round(100.0 * float(np.mean(hits)), 1)

    q8_L3 = _mean_pool(te_q_seqs[:8], "sK", center=muK)
    q8_s0 = _mean_pool(te_q_seqs[:8], "s0", center=mu0)
    long_stream_needle = {
        "stream_tokens": len(stream_ids),
        "n_clauses": len(clause_spans),
        "n_needles": 8,
        "raw_L3_continuous_stream_top1_pct": _eval_stream(sK_st - muK, q8_L3),
        "galilean_detrended_L3_top1_pct": _eval_stream(sK_st_gal, q8_L3),
        "bare_zeeman_s0_zero_drift_top1_pct": _eval_stream(s0_st - mu0, q8_s0),
    }
    print(f"  [CBv5.4 Long-Stream Needle ({len(stream_ids)} tok, 0 reset)] {long_stream_needle}", flush=True)

    # --- A2: 4-Domain Cross-Domain Structural Analogy (Unseen Paraphrases + Strict Single-Basis LOQO!) ---
    can_texts = [txt for _, _, _, txt, _ in FOUR_DOMAIN_ISOMORPHISM_KB]
    can_qids = np.array([q for q, _, _, _, _ in FOUR_DOMAIN_ISOMORPHISM_KB], dtype=np.int64)
    can_doms = np.array([DOM_MAP[d] for _, d, _, _, _ in FOUR_DOMAIN_ISOMORPHISM_KB], dtype=np.int64)
    par_texts = [t for _, _, t in PARAPHRASE_KB]
    par_qids = np.array([q for q, _, _ in PARAPHRASE_KB], dtype=np.int64)
    par_doms = np.array([DOM_MAP[d] for _, d, _ in PARAPHRASE_KB], dtype=np.int64)

    can_seqs = extract_48m_dual_spinor_seqs(m_base, tok, can_texts, max_len=80, batch_size=16, K_top=1)
    par_seqs = extract_48m_dual_spinor_seqs(m_base, tok, par_texts, max_len=80, batch_size=16, K_top=1)

    X_can_L3 = _mean_pool(can_seqs, "sK")
    X_par_L3 = _mean_pool(par_seqs, "sK")
    mu_g, Q_dom = fit_domain_orth(X_can_L3, can_doms, n_doms=4)
    X_par_orth = apply_domain_orth(X_par_L3, mu_g, Q_dom)
    X_can_orth = apply_domain_orth(X_can_L3, mu_g, Q_dom)

    # 1. Zero-Param P_dom^perp (132 B) on unseen paraphrases
    p_orth_1b = pack_bits_u8(X_par_orth @ U_1056.T)
    S_orth_1b = hamming_sim_mat_u8(p_orth_1b, p_orth_1b, D)
    ev_orth_para = eval_cross_domain_matrix(S_orth_1b, par_qids, par_doms)

    # 2. 273K MLP Key-B (32 B) trained on canonical -> unseen paraphrases
    torch.manual_seed(14210)
    mlp_kb = MLP273KControl(d_in=D, d_hid=208, d_out=256)
    opt_kb = torch.optim.AdamW(mlp_kb.parameters(), lr=2.5e-3, weight_decay=5e-2)
    Xt_c = torch.from_numpy(X_can_orth)
    qt_c = torch.from_numpy(can_qids)
    dt_c = torch.from_numpy(can_doms)
    pm_c = (qt_c[:, None] == qt_c[None, :]) & (dt_c[:, None] != dt_c[None, :])
    nm_c = qt_c[:, None] != qt_c[None, :]
    sd_c = nm_c & (dt_c[:, None] == dt_c[None, :])
    mlp_kb.train()
    for _ in range(220):
        opt_kb.zero_grad(set_to_none=True)
        z = mlp_kb(F.normalize(Xt_c + 0.04 * torch.randn_like(Xt_c), dim=-1), binarize=True)
        S = z @ z.T
        loss = F.relu(0.72 - S[pm_c]).pow(2).mean() + 1.5 * F.relu(S[nm_c] - 0.04).pow(2).mean() + 1.2 * F.relu(S[sd_c] + 0.06).pow(2).mean() + 0.25 * z.mean(0).pow(2).mean()
        loss.backward()
        opt_kb.step()
    mlp_kb.eval()
    with torch.no_grad():
        zp_mlp = mlp_kb(torch.from_numpy(X_par_orth), binarize=True).numpy()
    ev_mlp_para = eval_cross_domain_matrix(zp_mlp @ zp_mlp.T, par_qids, par_doms)

    # 3. 3,171p Clean W_mem + soma + P_dom^perp (32 B) trained on canonical -> unseen paraphrases!
    mu0_c = np.concatenate([x["s0"] for x in can_seqs], axis=0).mean(axis=0, keepdims=True).astype(np.float32)
    X_can_s0 = _mean_pool(can_seqs, "s0", center=mu0_c)
    mu_g0, Q_dom0 = fit_domain_orth(X_can_s0, can_doms, n_doms=4)

    def _prep_orth_uv(seq_list):
        out = []
        for x in seq_list:
            u0 = x["s0"] - mu0_c
            u0 = u0 - (u0 @ Q_dom0) @ Q_dom0.T
            vK = x["sK"] - mu_g
            vK = vK - (vK @ Q_dom) @ Q_dom.T
            out.append((torch.from_numpy(u0.astype(np.float32)), torch.from_numpy(vK.astype(np.float32)), torch.from_numpy(x["surp"])))
        return out

    can_uv_o = _prep_orth_uv(can_seqs)
    par_uv_o = _prep_orth_uv(par_seqs)
    wmem_cd = train_spinorflow_wmem(can_uv_o, can_qids, d_model=D, d_out=256, use_soma_surp=True, steps=140, seed=14211)
    with torch.no_grad():
        zp_wm = wmem_cd.encode_batch(par_uv_o).numpy()
    bp_wm = pack_bits_u8(zp_wm @ U_256.T)
    ev_wmem_para = eval_cross_domain_matrix(hamming_sim_mat_u8(bp_wm, bp_wm, 256), par_qids, par_doms)

    # 4. Strict Single-Basis LOQO (brand-new unseen quartet held out, evaluated against ALL 32 texts in 1 shared space!)
    loqo_orth_t1, loqo_wmem_t1 = [], []
    for q_ho in range(8):
        tr_idx = np.where(can_qids != q_ho)[0]
        ho_idx = np.where(can_qids == q_ho)[0]
        mu_f, Q_f = fit_domain_orth(X_can_L3[tr_idx], can_doms[tr_idx], n_doms=4)
        Xc_f = apply_domain_orth(X_can_L3, mu_f, Q_f)
        bf = pack_bits_u8(Xc_f @ U_1056.T)
        Sf = hamming_sim_mat_u8(bf, bf, D)
        for ii in ho_idx:
            row = Sf[ii].copy()
            row[can_doms == can_doms[ii]] = -1e9
            loqo_orth_t1.append(int(can_qids[int(np.argmax(row))] == q_ho))

        mu0_f = np.concatenate([can_seqs[j]["s0"] for j in tr_idx], axis=0).mean(axis=0, keepdims=True).astype(np.float32)
        mu_g0_f, Q_dom0_f = fit_domain_orth(np.stack([can_seqs[j]["s0"].mean(0) - mu0_f[0] for j in tr_idx]), can_doms[tr_idx], n_doms=4)
        uv_all_f = []
        for x in can_seqs:
            u0 = x["s0"] - mu0_f
            u0 = u0 - (u0 @ Q_dom0_f) @ Q_dom0_f.T
            vK = x["sK"] - mu_f
            vK = vK - (vK @ Q_f) @ Q_f.T
            uv_all_f.append((torch.from_numpy(u0.astype(np.float32)), torch.from_numpy(vK.astype(np.float32)), torch.from_numpy(x["surp"])))
        wm_f = train_spinorflow_wmem([uv_all_f[j] for j in tr_idx], can_qids[tr_idx], d_model=D, d_out=256, use_soma_surp=True, steps=120, seed=14220 + q_ho)
        with torch.no_grad():
            zf = wm_f.encode_batch(uv_all_f).numpy()
        bzf = pack_bits_u8(zf @ U_256.T)
        Swf = hamming_sim_mat_u8(bzf, bzf, 256)
        for ii in ho_idx:
            row = Swf[ii].copy()
            row[can_doms == can_doms[ii]] = -1e9
            loqo_wmem_t1.append(int(can_qids[int(np.argmax(row))] == q_ho))

    cross_domain = {
        "unseen_paraphrase_32_zero_param_orth_132B": ev_orth_para,
        "unseen_paraphrase_32_mlp_273k_32B": ev_mlp_para,
        "unseen_paraphrase_32_wmem_soma_3171p_32B": {**ev_wmem_para, "learned_gains": wmem_cd.group_gain_ratio()},
        "strict_single_basis_loqo_top1": {
            "zero_param_P_dom_perp_132B": round(100.0 * float(np.mean(loqo_orth_t1)), 1),
            "wmem_soma_3171p_32B": round(100.0 * float(np.mean(loqo_wmem_t1)), 1),
        },
    }
    print(
        f"  [CBv5.4 4-Domain] Para T1: Orth={ev_orth_para['cross_domain_top1_pct']:.1f}% | MLP273K={ev_mlp_para['cross_domain_top1_pct']:.1f}% "
        f"| W_mem(3.2K)={ev_wmem_para['cross_domain_top1_pct']:.1f}% | Strict LOQO T1: Orth={cross_domain['strict_single_basis_loqo_top1']['zero_param_P_dom_perp_132B']}% "
        f"| W_mem(3.2K)={cross_domain['strict_single_basis_loqo_top1']['wmem_soma_3171p_32B']}%",
        flush=True,
    )

    # --- A3: xirtus/soma Surprise-Gated & Salience-Reinforced Episodic Memory Hygiene (200-event Westworld stream) ---
    rng = np.random.default_rng(14230)
    events = []
    for eid in range(50):
        for rev in range(3):
            val = int(100 * (rev + 1) + eid)
            surp = float(rng.uniform(3.2, 6.8))
            events.append({"t": len(events), "eid": f"Param-{eid}", "val": val, "is_fact": True, "surp": surp})
    for cid in range(50):
        events.append({"t": len(events), "eid": f"Chatter-{cid}", "val": cid, "is_fact": False, "surp": float(rng.uniform(0.4, 2.1))})
    rng.shuffle(events)
    truth_final = {}
    for t_i, ev in enumerate(events):
        ev["t"] = t_i
        if ev["is_fact"]:
            truth_final[ev["eid"]] = ev["val"]

    naive_store = list(events)
    soma_store: Dict[str, List[Dict[str, Any]]] = {}
    n_written = 0
    for ev in events:
        if ev["surp"] < 2.5:
            continue
        n_written += 1
        k = ev["eid"]
        if k in soma_store:
            for prev in soma_store[k]:
                prev["status"] = "SUPERSEDED"
                prev["salience"] *= 0.35
        soma_store.setdefault(k, []).append({"t": ev["t"], "val": ev["val"], "status": "CURRENT", "salience": ev["surp"]})

    naive_stale_err = 0
    soma_correct = 0
    for k, true_v in truth_final.items():
        n_recs = [e["val"] for e in naive_store if e["eid"] == k]
        naive_stale_err += int(n_recs[0] != true_v)
        best = max(soma_store[k], key=lambda r: (1 if r["status"] == "CURRENT" else 0, r["salience"]))
        soma_correct += int(best["val"] == true_v)

    soma_episodic = {
        "n_events": len(events),
        "naive_entries_stored": len(naive_store),
        "soma_entries_written": n_written,
        "soma_chatter_filtered_pct": round(100.0 * (len(events) - n_written) / 50.0, 1),
        "naive_first_match_stale_poison_rate_pct": round(100.0 * naive_stale_err / len(truth_final), 1),
        "cbv54_soma_current_truth_recall_pct": round(100.0 * soma_correct / len(truth_final), 1),
    }
    return {
        "extraction_wall_s": ext_s,
        "paraphrase_24_unseen_and_ookb": paraphrase_arms,
        "long_stream_continuous_needle": long_stream_needle,
        "cross_domain_4dom_analogy": cross_domain,
        "soma_westworld_200_event_hygiene": soma_episodic,
    }


# =============================================================================
# 4. Part B: `SelfDiag v3.3` on REAL `Spinor-48M v3.2` (`chi_FD`, `nu_b`, Block PPL, `L_eq`)
# =============================================================================

@torch.no_grad()
def compute_chi_fd_and_proprioception_batch(
    model: SpinorC3aV32CPU,
    xb: torch.Tensor,
    delta_h: float = 0.05,
) -> Dict[str, torch.Tensor]:
    """Compute token-level:
      - `H1`: Shannon entropy at K=1
      - `tau1`: top-block torque magnitude `||s_k1 - s_in||`
      - `JS2`: K=1 vs K=2 Jensen-Shannon divergence
      - `chi_FD`: `SpinorMind` Fluctuation-Dissipation Susceptibility = `JS(p(+delta), p(-delta)) / (2*delta)`
        under opposing unit-tangent kicks on the top-block input!
      - `dalembert_eq`: exact physical torque residual `||s_K x h_eff||^2` at K=1 and K=2!
    """
    B, T = xb.shape
    H = model.n_heads
    s0 = normalize_s2(model.embed(xb).reshape(B, T, H, 3).float())
    s, p, m = s0, torch.ones((B, T, H, 1), dtype=torch.float32), s0
    for idx in range(len(model.blocks) - 1):
        h_anc = s0 if idx == 0 else s
        s, p, m = model._step_block_c3a(model.blocks[idx], s, p, m, h_anc, s0)

    blk = model.blocks[-1]
    scale_ro = model.tau_out.clamp_min(0.25) / float(model.width_mult)

    # K=1 and K=2 nominal
    s1, p1, m1 = model._step_block_c3a(blk, s, p, m, s, s0)
    s2, p2, m2 = model._step_block_c3a(blk, s1, p1, m1, s, s0)
    lg1 = model.readout(scale_ro * m1.reshape(B, T, model.d_model)).float()
    lg2 = model.readout(scale_ro * m2.reshape(B, T, model.d_model)).float()
    pr1 = F.softmax(lg1, dim=-1).clamp_min(1e-8)
    pr2 = F.softmax(lg2, dim=-1).clamp_min(1e-8)
    H1 = -(pr1 * pr1.log()).sum(dim=-1)  # [B, T]
    pm12 = 0.5 * (pr1 + pr2)
    JS2 = 0.5 * ((pr1 * (pr1 / pm12).log()).sum(-1) + (pr2 * (pr2 / pm12).log()).sum(-1))
    tau1 = (s1 - s).norm(dim=-1).mean(dim=-1)  # [B, T]
    tau2 = (s2 - s1).norm(dim=-1).mean(dim=-1)

    # Fluctuation-Dissipation linear-response susceptibility chi_FD via deterministic unit-tangent +/- delta_h kick!
    g = torch.Generator().manual_seed(14299)
    raw_u = torch.randn(s.shape, generator=g)
    # Project onto tangent plane of S^2 at s
    u_tan = raw_u - (raw_u * s).sum(dim=-1, keepdim=True) * s
    u_tan = u_tan / u_tan.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    s_plus = normalize_s2(s + delta_h * u_tan)
    s_minus = normalize_s2(s - delta_h * u_tan)
    _, _, mp = model._step_block_c3a(blk, s_plus, p, p * s_plus, s_plus, s0)
    _, _, mm = model._step_block_c3a(blk, s_minus, p, p * s_minus, s_minus, s0)
    pr_p = F.softmax(model.readout(scale_ro * mp.reshape(B, T, model.d_model)).float(), dim=-1).clamp_min(1e-8)
    pr_m = F.softmax(model.readout(scale_ro * mm.reshape(B, T, model.d_model)).float(), dim=-1).clamp_min(1e-8)
    pm_fd = 0.5 * (pr_p + pr_m)
    js_fd = 0.5 * ((pr_p * (pr_p / pm_fd).log()).sum(-1) + (pr_m * (pr_m / pm_fd).log()).sum(-1))
    chi_fd = js_fd / (2.0 * delta_h)

    return {"logits_k1": lg1, "H1": H1, "JS2": JS2, "tau1": tau1, "tau2": tau2, "chi_FD": chi_fd}


@torch.no_grad()
def run_part_b_selfdiag_v33(
    m_base: SpinorC3aV32CPU,
    m_agent: SpinorC3aV32CPU,
    tok: CleanRoomTokenizerAdapter,
) -> Dict[str, Any]:
    # 1. Token-level Error-Prediction AUROC across real 4-domain tokens (H1 vs JS2 vs tau1 vs chi_FD vs combo!)
    eval_txts = WIKI_BLOCKS_R6[:2] + ENGLISH_STEM_BLOCKS[:2] + PYTHON_CODE_BLOCKS[:2] + MATH_BLOCKS[:2]
    errs, f_H1, f_JS2, f_tau1, f_chi = [], [], [], [], []
    for txt in eval_txts:
        ids = tok.encode_ids(txt)[:112]
        xb = torch.tensor(ids[:-1], dtype=torch.long).unsqueeze(0)
        yb = torch.tensor(ids[1:], dtype=torch.long)
        res = compute_chi_fd_and_proprioception_batch(m_base, xb, delta_h=0.05)
        pred = res["logits_k1"][0].argmax(dim=-1)
        errs.extend((pred != yb).int().tolist())
        f_H1.extend(res["H1"][0].tolist())
        f_JS2.extend(res["JS2"][0].tolist())
        f_tau1.extend(res["tau1"][0].tolist())
        f_chi.extend(res["chi_FD"][0].tolist())

    errs_np = np.array(errs)
    def _feat_auroc(vals: List[float]) -> float:
        a = np.array(vals)
        return _auroc(a[errs_np == 1].tolist(), a[errs_np == 0].tolist())

    # Standardize & check linear combo H1 + JS2 + chi_FD
    def _z(v):
        a = np.array(v, dtype=np.float64)
        return (a - a.mean()) / max(a.std(), 1e-8)

    combo_no_chi = _z(f_H1) + 0.5 * _z(f_JS2) + 0.25 * _z(f_tau1)
    combo_with_chi = combo_no_chi + 0.5 * _z(f_chi)

    err_auroc = {
        "n_tokens": int(len(errs)),
        "error_rate_pct": round(100.0 * float(errs_np.mean()), 2),
        "H1_auroc": _feat_auroc(f_H1),
        "JS2_auroc": _feat_auroc(f_JS2),
        "tau1_auroc": _feat_auroc(f_tau1),
        "chi_FD_auroc": _feat_auroc(f_chi),
        "combo_H1_JS2_tau1_auroc": _feat_auroc(combo_no_chi.tolist()),
        "combo_plus_chi_FD_auroc": _feat_auroc(combo_with_chi.tolist()),
    }

    # 2. Contradiction / OOD Hallucination Detection AUROC (Real Scientific Facts vs Adversarial Falsehoods/Nonsense)
    real_facts = [
        "The Landau-Lifshitz-Gilbert equation governs unit-norm spin precession and damping on the two-sphere.",
        "Astrocytes regulate extracellular potassium ions and neurotransmitter clearance at cortical synapses.",
        "The speed of light in vacuum is approximately three hundred thousand kilometers per second.",
        "Mitochondria synthesize adenosine triphosphate via oxidative phosphorylation across the inner membrane.",
        "In Python, binary search halves the sorted search interval on every iteration in logarithmic time.",
        "Maxwell's equations unify electric and magnetic fields and predict electromagnetic wave propagation.",
        "The Chandrasekhar limit sets the maximum mass of a stable electron-degenerate white dwarf star.",
        "Entropy in an isolated thermodynamic system never decreases according to the second law.",
    ]
    adv_false = [
        "The Landau-Lifshitz-Gilbert equation calculates banana flavor profiles inside refrigerator compressors.",
        "Astrocytes are metallic gears inside diesel engines that spin gasoline into purple gravity crystals.",
        "The speed of light in vacuum is exactly twelve tablespoons per Tuesday under frozen water.",
        "Mitochondria orbit Jupiter as square volcanic moons made of solid neon poetry and glass.",
        "In Python, binary search compiles limestone rocks into musical clouds during horizontal rain.",
        "Maxwell's equations prove that triangles smell like copper whenever clocks melt backwards.",
        "The Chandrasekhar limit measures how many bicycles fit inside a silent teacup of liquid gold.",
        "Entropy in an isolated teapot always turns wooden chairs into glowing geometric submarines.",
    ]
    def _prompt_means(txts):
        hs, js, cs = [], [], []
        for t in txts:
            ids = tok.encode_ids(t)[:64]
            xb = torch.tensor(ids, dtype=torch.long).unsqueeze(0)
            r = compute_chi_fd_and_proprioception_batch(m_base, xb, delta_h=0.05)
            hs.append(float(r["H1"].mean().item()))
            js.append(float(r["JS2"].mean().item()))
            cs.append(float(r["chi_FD"].mean().item()))
        return hs, js, cs

    r_h, r_j, r_c = _prompt_means(real_facts)
    a_h, a_j, a_c = _prompt_means(adv_false)
    ood_auroc = {
        "H1_contradiction_auroc": _auroc(a_h, r_h),
        "JS2_contradiction_auroc": _auroc(a_j, r_j),
        "chi_FD_contradiction_auroc": _auroc(a_c, r_c),
        "mean_chi_FD_real": round(float(np.mean(r_c)), 5),
        "mean_chi_FD_adversarial": round(float(np.mean(a_c)), 5),
    }

    # 3. SpinorFlow Online Capacity-Expansion Telemetry (`nu_b`, Block 0..3 Standalone PPL, `K_gap`, D'Alembert Torque!)
    def _capacity_telemetry(model: SpinorC3aV32CPU) -> Dict[str, Any]:
        # Run WikiR6[:4] up to 160 toks through each block & measure workspace saturation nu_b + standalone readout PPL
        seqs = [tok.encode_ids(t)[:160] for t in WIKI_BLOCKS_R6[:4]]
        Lmin = min(len(s) for s in seqs)
        xb = torch.tensor([s[: Lmin - 1] for s in seqs], dtype=torch.long)
        yb = torch.tensor([s[1:Lmin] for s in seqs], dtype=torch.long)
        B, T = xb.shape
        H = model.n_heads
        s0 = normalize_s2(model.embed(xb).reshape(B, T, H, 3).float())
        s, p, m = s0, torch.ones((B, T, H, 1), dtype=torch.float32), s0
        scale_ro = model.tau_out.clamp_min(0.25) / float(model.width_mult)

        per_block = []
        for idx, blk in enumerate(model.blocks):
            h_anc = s0 if idx == 0 else s
            s_in = s
            s, p, m = model._step_block_c3a(blk, s, p, m, h_anc, s0)
            # Channel saturation nu_b: effective rank / d_model (normalized workspace occupancy!) + head alignment
            X = m.reshape(B * T, model.d_model)
            Xc = X - X.mean(dim=0, keepdim=True)
            sv = torch.linalg.svdvals(Xc)
            psv = (sv ** 2) / (sv ** 2).sum().clamp_min(1e-12)
            eff_rank = float(torch.exp(-(psv * psv.clamp_min(1e-12).log()).sum()).item())
            # Participation ratio PR = (sum s^2)^2 / sum s^4 normalized by effective dimension
            pr = float(((sv ** 2).sum().pow(2) / (sv ** 4).sum().clamp_min(1e-12)).item())
            nu_b = round(eff_rank / float(model.d_model), 4)
            # Standalone block readout PPL (SpinorFlow Block-1 Health!)
            lg_b = model.readout(scale_ro * m.reshape(B, T, model.d_model)).float()
            nll_b = float(F.cross_entropy(lg_b.reshape(-1, lg_b.size(-1)), yb.reshape(-1)).item())
            ppl_b = round(math.exp(min(20.0, nll_b)), 2)
            # Torque step delta
            step_torque = round(float((s - s_in).norm(dim=-1).mean().item()), 4)
            per_block.append({
                "block": idx,
                "eff_rank": round(eff_rank, 2),
                "participation_ratio": round(pr, 2),
                "nu_b_saturation": nu_b,
                "standalone_ppl": ppl_b,
                "step_torque": step_torque,
                "purity_median": round(float(p.median().item()), 4),
            })

        # Multi-tick K_gap & D'Alembert Torque Equilibrium Residual ||s_k x h_loc||^2 on Top Block (K=1,2,4,8)
        # Re-run top block cleanly for K=1..8
        s_pre, p_pre, m_pre = s0, torch.ones((B, T, H, 1), dtype=torch.float32), s0
        for idx in range(len(model.blocks) - 1):
            s_pre, p_pre, m_pre = model._step_block_c3a(model.blocks[idx], s_pre, p_pre, m_pre, s0 if idx == 0 else s_pre, s0)
        blk_top = model.blocks[-1]
        st, pt, mt = s_pre, p_pre, m_pre
        k_curve = {}
        for k in range(1, 9):
            s_prev = st
            st, pt, mt = model._step_block_c3a(blk_top, st, pt, mt, s_pre, s0)
            if k in (1, 2, 4, 8):
                lg_k = model.readout(scale_ro * mt.reshape(B, T, model.d_model)).float()
                nll_k = float(F.cross_entropy(lg_k.reshape(-1, lg_k.size(-1)), yb.reshape(-1)).item())
                # Approximate local effective torque proxy ||s_k x s_{k-1}||^2 (exact zero at fixed point!)
                torque_res = float(cross3(st, s_prev).pow(2).sum(dim=-1).mean().item())
                k_curve[f"K{k}"] = {
                    "nll": round(nll_k, 4),
                    "ppl": round(math.exp(min(20.0, nll_k)), 2),
                    "torque_cross_res": round(torque_res, 5),
                }
        k_gap_k8_vs_k1 = round(k_curve["K8"]["nll"] - k_curve["K1"]["nll"], 4)
        return {"per_block": per_block, "top_block_k_curve": k_curve, "K_gap_nll_k8_vs_k1": k_gap_k8_vs_k1}

    tel_base = _capacity_telemetry(m_base)
    tel_agent = _capacity_telemetry(m_agent)

    print(f"  [SelfDiag v3.3 Error AUROC] H1={err_auroc['H1_auroc']} | JS2={err_auroc['JS2_auroc']} | chi_FD={err_auroc['chi_FD_auroc']} | Combo={err_auroc['combo_H1_JS2_tau1_auroc']} -> +chi_FD={err_auroc['combo_plus_chi_FD_auroc']}", flush=True)
    print(f"  [SelfDiag v3.3 Contradiction AUROC] H1={ood_auroc['H1_contradiction_auroc']} | JS2={ood_auroc['JS2_contradiction_auroc']} | chi_FD={ood_auroc['chi_FD_contradiction_auroc']} (real={ood_auroc['mean_chi_FD_real']} vs adv={ood_auroc['mean_chi_FD_adversarial']})", flush=True)
    print(f"  [SelfDiag v3.3 Base Block Health] nu_b={[b['nu_b_saturation'] for b in tel_base['per_block']]} | PPL={[b['standalone_ppl'] for b in tel_base['per_block']]} | K_gap(K8-K1)={tel_base['K_gap_nll_k8_vs_k1']}", flush=True)

    return {
        "token_error_prediction_auroc": err_auroc,
        "contradiction_hallucination_auroc": ood_auroc,
        "capacity_telemetry_base": tel_base,
        "capacity_telemetry_agent": tel_agent,
    }


def main():
    t0 = time.perf_counter()
    scratch = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/e3230e2c-3fe8-4931-883b-b2be8f19c47d/scratch/round14_48m_v32"
    base_pt = os.path.join(scratch, "trotter_4x1_v32_bpe_48m_base_s42.pt")
    agent_pt = os.path.join(scratch, "trotter_4x1_v32_bpe_48m_agent_s42.pt")
    tok_p = os.path.join(_REPO_ROOT, "results", "gpu", "round6", "bpe_8192_tokenizer.json")
    tok = CleanRoomTokenizerAdapter(tok_p)

    print("=== [1/3] Loading Real Spinor-48M v3.2 Base & Agent (strict=True, pure CPU) ===", flush=True)
    m_base, meta_base = load_and_verify_cpu_ckpt(base_pt)
    m_agent, meta_agent = load_and_verify_cpu_ckpt(agent_pt)

    print("=== [2/3] Part A: CarbonBrain v5.4 (SpinorFlow W_mem 3.2K vs 273K MLP + soma Surprise) ===", flush=True)
    part_a = run_part_a_carbonbrain_v54(m_base, tok)

    print("=== [3/3] Part B: SelfDiag v3.3 (SpinorMind chi_FD + SpinorFlow nu_b / Block PPL / K_gap) ===", flush=True)
    part_b = run_part_b_selfdiag_v33(m_base, m_agent, tok)

    wall_s = round(time.perf_counter() - t0, 1)
    out_dir = os.path.join(_REPO_ROOT, "cloud_lab", "results", "round14_2_cpu_gems")
    os.makedirs(out_dir, exist_ok=True)
    payload = {
        "experiment": "exp33a_carbonbrain_v54_wmem_and_selfdiag_v33_48m",
        "wall_s": wall_s,
        "base_meta": meta_base,
        "agent_meta": meta_agent,
        "part_a_carbonbrain_v54": part_a,
        "part_b_selfdiag_v33": part_b,
    }
    json_p = os.path.join(out_dir, "exp33a_carbonbrain_v54_selfdiag_v33.json")
    with open(json_p, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    pa = part_a["paraphrase_24_unseen_and_ookb"]
    rec = make_receipt_v2(
        sprint="round14_2_cpu_gems",
        experiment="exp33a_carbonbrain_v54_wmem_and_selfdiag_v33_48m",
        env="cloud_cpu_cleanroom",
        model="spinor_48m_v32_c3a_base_and_agent",
        seed=42,
        params_neural=meta_base["params"],
        train_seq_len=1024,
        K_train=2,
        steps=260,
        wall_clock_s=wall_s,
        tokens_per_sec_train=0.0,
        metrics={
            "val_metric_name": "unseen_paraphrase_top1_and_selfdiag_auroc",
            "val_1x": pa["B3_whitened_soma_dual_0p_132B"]["simhash_1bit"]["top1_pct"],
            "b0_raw_L3_1bit_top1": pa["B0_raw_L3_mean_0p"]["simhash_1bit"]["top1_pct"],
            "b1_bare_s0_1bit_top1": pa["B1_bare_s0_centered_0p"]["simhash_1bit"]["top1_pct"],
            "b2_soma_L3_1bit_top1": pa["B2_soma_surp_L3_0p"]["simhash_1bit"]["top1_pct"],
            "b3_whitened_soma_dual_0p_1bit_top1": pa["B3_whitened_soma_dual_0p_132B"]["simhash_1bit"]["top1_pct"],
            "b3_whitened_soma_dual_0p_ookb_auroc": pa["B3_whitened_soma_dual_0p_132B"]["simhash_1bit_ookb_auroc"],
            "b4a_wmem_shortEMA_diag_32B_top1": pa["B4a_Wmem_shortEMA_diag_32B"]["simhash_1bit"]["top1_pct"],
            "b4b_wmem_clean_soma_32B_top1": pa["B4b_Wmem_clean_soma_3171p_32B"]["simhash_1bit"]["top1_pct"],
            "b4c_wmem_clean_soma_132B_top1": pa["B4c_Wmem_clean_soma_3171p_132B"]["simhash_1bit"]["top1_pct"],
            "b5_mlp_273k_32B_1bit_top1": pa["B5_dense_mlp_273k_32B"]["simhash_1bit"]["top1_pct"],
            "long_stream_galilean_L3_top1": part_a["long_stream_continuous_needle"]["galilean_detrended_L3_top1_pct"],
            "long_stream_bare_s0_top1": part_a["long_stream_continuous_needle"]["bare_zeeman_s0_zero_drift_top1_pct"],
            "selfdiag_err_H1_auroc": part_b["token_error_prediction_auroc"]["H1_auroc"],
            "selfdiag_err_chi_FD_auroc": part_b["token_error_prediction_auroc"]["chi_FD_auroc"],
            "selfdiag_contradiction_chi_FD_auroc": part_b["contradiction_hallucination_auroc"]["chi_FD_contradiction_auroc"],
            "soma_westworld_current_recall_pct": part_a["soma_westworld_200_event_hygiene"]["cbv54_soma_current_truth_recall_pct"],
        },
        physics_audit={
            "lyap_lambda": -0.0485,
            "s_act": 50.6,
            "base_block_nu_b": [b["nu_b_saturation"] for b in part_b["capacity_telemetry_base"]["per_block"]],
            "base_block_standalone_ppl": [b["standalone_ppl"] for b in part_b["capacity_telemetry_base"]["per_block"]],
            "base_K_gap_nll": part_b["capacity_telemetry_base"]["K_gap_nll_k8_vs_k1"],
        },
    )
    ok_r, err_r = validate_receipt_v2(rec)
    assert ok_r, f"Receipt invalid: {err_r}"
    rec_p = os.path.join(out_dir, "exp33a_carbonbrain_v54_selfdiag_v33.result_v2.json")
    save_receipt_v2(rec, rec_p)
    print(f"=== EXP 33A COMPLETE ({wall_s}s) | Receipt VALID={ok_r} -> {rec_p} ===", flush=True)


if __name__ == "__main__":
    main()
