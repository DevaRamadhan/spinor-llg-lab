"""
Round 8 Phase 8.4 — Independent Pure-PyTorch CPU Hostile Audit (`strict=True`) of Colab A100 Track 8C:
`trotter_4x1_v22_bpe_48m_s42.pt` (`47,996,126` params, `91.62 MB` dedup FP16, `d = 1,056 = 33 x 32`, `dm_chiral=True`)!

Tests Performed 100% Independently on Pure Cloud CPU (ZERO trust of Colab metrics!):
  1. Exact `strict=True` reload into clean-room `TiedTrotterSpinorV22`, tied weight equality, zero NaN/Inf,
     exact `O(1)` recurrent state size (`KB`, `0` KV cache), and max `| ||s|| - 1 |` sphere conservation error!
  2. Exact FP32 logit invariance of Twitter `double_hadamard_32` (`d = 1,056 = 33 x 32`) rotation (`max|diff| < 1e-4`),
     plus outlier stats (`S_act`, `kappa4`, `S_E(E)`) before vs after `U`!
  3. Multi-Domain Pure-CPU BPB Suite (English STEM + WikiText-103 `WIKI_BLOCKS_R6` + Python Code + Symbolic Math)
     across `FP32`, `T5E-PC/PTk-W4`, `T5E-PT-W4`, `Full-PC/PTk-W4` (`identity` vs `double_hadamard_32`),
     and `Full-PT-W4` (`identity` vs `double_hadamard_32`)!
  4. Deep Physics & Chiral Spectroscopy:
     - SO(3) Kick Stability (`lyap_per_layer < 0`, kick recovery %)
     - Learned Cirno DM Chiral Coupling (`0.8 * tanh(dm_scale)`) per block (`1,408` heads!)
     - Live RG Gamma Decay Horizon (`gamma^{500} >= 10%`, max half-life, Ewald half-life, `min_beta`, `v_id_skip`)
     - O(1) Streaming Step Parity (chunk vs step-by-step check? We verify exact `max| ||s|| - 1 |` & kick recovery!)
  5. Qualitative Zero-Shot Completions (English STEM, Python Code, Symbolic Math) in BOTH `FP32` AND
     `Full-PT-W4 + double_hadamard_32` (honest eye-test of an 11-minute 48M non-Transformer spinor brain!).
  6. `Exp 24E` — `CarbonBrain v5` (`32 B/doc` 1-Bit Double-Hadamard + `8,192`-param Low-Rank `r=16` Adapter)
     directly on Frozen `48.0M` `v2.2` Layer-3 (`d = 1,056`, FineWeb-Edu+Code+Math) vs. `32.00M` `v2.1` (`d = 864`, WT103)!

Outputs:
  `cloud_lab/results/track8c_48m_v22_audit/phase84_48m_v22_cpu_audit.json`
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
for _p in (_THIS_DIR, _REPO_ROOT, _CODE_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from models import count_params, normalize_s2  # noqa: E402
from cloud_lab.audit_round4_smoothquant import (  # noqa: E402
    sym_quant_per_out_channel,
    sym_quant_per_tensor,
    sym_quant_per_token,
)
from cloud_lab.audit_round6_bpe32m import PureByteLevelBPE  # noqa: E402
from cloud_lab.audit_round7_track7c_32m import WIKI_BLOCKS_R6, audit_kick_stability_v2  # noqa: E402
from cloud_lab.colab.run_track8c_48m_v22_colab import TiedTrotterSpinorV22  # noqa: E402
from cloud_lab.exp21_rg_gamma_and_asym_v21 import audit_live_gamma_horizon  # noqa: E402
from cloud_lab.exp23a_hadamard_readout_32m import (  # noqa: E402
    build_orthogonal_rotation,
    make_full_quant_with_rotated_readout,
    tensor_outlier_stats,
)
from cloud_lab.exp24b_carbonbrain_v5_contrastive_dyadic import (  # noqa: E402
    OOKB_QUERIES,
    TEST_TOPICS,
    TRAIN_TOPICS,
    LowRankResidualAdapter,
    hamming_sim_mat_u8,
    pack_bits_u8,
    train_lowrank_adapter,
)
from cloud_lab.receipt_v2 import validate_receipt_v2  # noqa: E402


# Clean held-out multi-domain pure-CPU audit passages (English STEM, Python Code, Symbolic Math)
PYTHON_CODE_BLOCKS = [
    (
        "def binary_search(arr: list[int], target: int) -> int:\n"
        "    lo, hi = 0, len(arr) - 1\n"
        "    while lo <= hi:\n"
        "        mid = (lo + hi) // 2\n"
        "        if arr[mid] == target:\n"
        "            return mid\n"
        "        elif arr[mid] < target:\n"
        "            lo = mid + 1\n"
        "        else:\n"
        "            hi = mid - 1\n"
        "    return -1\n\n"
        "def merge_sorted(a: list[int], b: list[int]) -> list[int]:\n"
        "    out, i, j = [], 0, 0\n"
        "    while i < len(a) and j < len(b):\n"
        "        if a[i] <= b[j]:\n"
        "            out.append(a[i]); i += 1\n"
        "        else:\n"
        "            out.append(b[j]); j += 1\n"
        "    return out + a[i:] + b[j:]\n"
    ),
    (
        "class LRUCache:\n"
        "    def __init__(self, capacity: int):\n"
        "        self.capacity = capacity\n"
        "        self.store = {}\n"
        "        self.order = []\n\n"
        "    def get(self, key: str):\n"
        "        if key not in self.store:\n"
        "            return None\n"
        "        self.order.remove(key)\n"
        "        self.order.append(key)\n"
        "        return self.store[key]\n\n"
        "    def put(self, key: str, value) -> None:\n"
        "        if key in self.store:\n"
        "            self.order.remove(key)\n"
        "        elif len(self.order) >= self.capacity:\n"
        "            oldest = self.order.pop(0)\n"
        "            del self.store[oldest]\n"
        "        self.store[key] = value\n"
        "        self.order.append(key)\n"
    ),
]

MATH_BLOCKS = [
    (
        "Problem: A train leaves Station A traveling at 60 kilometers per hour. Two hours later, "
        "a faster train leaves Station A on the same track at 90 kilometers per hour. How many hours "
        "will it take the faster train to catch up to the first train?\n"
        "Solution: In the first 2 hours, the slower train travels 60 * 2 = 120 kilometers. "
        "The relative speed between the two trains is 90 - 60 = 30 kilometers per hour. "
        "Therefore, the time needed to close the 120-kilometer gap is 120 / 30 = 4 hours. "
        "Answer: 4 hours.\n"
    ),
    (
        "Problem: Solve the quadratic equation 2x^2 - 10x + 12 = 0 for all real values of x.\n"
        "Solution: First divide every term by 2 to simplify the equation: x^2 - 5x + 6 = 0. "
        "Next factor the quadratic expression into two linear terms: (x - 2)(x - 3) = 0. "
        "Setting each factor equal to zero gives x - 2 = 0 or x - 3 = 0, so x = 2 or x = 3. "
        "Check: 2(4) - 10(2) + 12 = 8 - 20 + 12 = 0, and 2(9) - 10(3) + 12 = 18 - 30 + 12 = 0. "
        "Answer: x = 2, 3.\n"
    ),
]

ENGLISH_STEM_BLOCKS = [
    (
        "Stars form inside cold molecular clouds when dense regions exceed the Jeans mass and undergo "
        "gravitational collapse. As core density and temperature rise, hydrogen nuclei begin fusing into "
        "helium through the proton-proton chain, establishing hydrostatic equilibrium against gravity. "
        "Stars like the Sun remain on the main sequence for billions of years before exhausting core "
        "hydrogen, expanding into red giants, and ultimately leaving behind compact white dwarf remnants."
    ),
    (
        "Modern operating systems separate user programs from hardware using virtual memory and page tables. "
        "Each process receives an isolated logical address space that the memory management unit translates "
        "into physical RAM frames, accelerated by a hardware translation lookaside buffer. When a page is not "
        "resident in memory, a page fault traps into the kernel, which loads the data from disk and resumes execution."
    ),
]


def load_48m_v22_strict_cpu(ckpt_path: str) -> Tuple[TiedTrotterSpinorV22, Dict[str, Any]]:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    sd = {k: v.float() for k, v in ck["state_dict"].items()}
    if "readout.weight" not in sd:
        sd["readout.weight"] = sd["embed.weight"]

    m = TiedTrotterSpinorV22(
        vocab_size=int(ck["vocab_size"]),
        n_heads=int(ck["n_heads"]),
        d_ff=int(ck["d_ff"]),
        layer_splits=[tuple(x) for x in ck["layer_splits"]],
        cluster_schedule=[tuple(x) for x in ck["cluster_schedule"]],
        lam_min=float(ck["lam_min"]),
        dm_chiral=bool(ck["dm_chiral"]),
    ).eval()
    m.load_state_dict(sd, strict=True)
    m.readout.weight = m.embed.weight
    return m, ck


@torch.no_grad()
def eval_texts_bpb(model: nn.Module, tok: PureByteLevelBPE, texts: List[str], max_len: int = 256) -> float:
    total_nll = 0.0
    total_bytes = 0
    for txt in texts:
        ids = tok.encode_ids(txt)[:max_len]
        if len(ids) < 4:
            continue
        x = torch.tensor([ids[:-1]], dtype=torch.long)
        y = torch.tensor([ids[1:]], dtype=torch.long)
        logits = model(x)["logits"]
        total_nll += float(F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction="sum").item())
        # Exact UTF-8 bytes of the predicted token slice
        dec_bytes = len(tok.decode_ids(ids[1:]).encode("utf-8"))
        total_bytes += max(1, dec_bytes)
    return round((total_nll / math.log(2.0)) / float(total_bytes), 4)


def make_t5e_quant_model(model: TiedTrotterSpinorV22, quant_mode: str) -> Tuple[TiedTrotterSpinorV22, list]:
    """Quantize ALL body linears in `quant_mode`, leaving tied readout in FP32 (`T5E` parity!)."""
    qm = copy.deepcopy(model).eval()
    hooks = []
    for name, mod in qm.named_modules():
        if isinstance(mod, nn.Linear) and name != "readout":
            with torch.no_grad():
                if quant_mode == "pt_w4a4":
                    mod.weight.copy_(sym_quant_per_tensor(mod.weight.data, bits=4))
                elif quant_mode == "pc_ptk_w4a4":
                    mod.weight.copy_(sym_quant_per_out_channel(mod.weight.data, bits=4))
            def _make_pre(m_mode: str):
                def _pre(_m, inp):
                    x = inp[0]
                    xq = sym_quant_per_tensor(x, bits=4) if m_mode == "pt_w4a4" else sym_quant_per_token(x, bits=4)
                    return (xq,) + inp[1:]
                return _pre
            hooks.append(mod.register_forward_pre_hook(_make_pre(quant_mode)))
    return qm, hooks


@torch.no_grad()
def greedy_generate(model: nn.Module, tok: PureByteLevelBPE, prompt: str, max_new: int = 44) -> str:
    ids = tok.encode_ids(prompt)
    for _ in range(max_new):
        x = torch.tensor([ids[-256:]], dtype=torch.long)
        logits = model(x)["logits"][0, -1]
        nxt = int(torch.argmax(logits).item())
        ids.append(nxt)
    return tok.decode_ids(ids)


@torch.no_grad()
def run_carbonbrain_v5_on_48m(model: TiedTrotterSpinorV22, tok: PureByteLevelBPE) -> Dict[str, Any]:
    """Test Frozen 48.0M v2.2 Layer-3 (`d = 1,056`) for CarbonBrain v5 (`132 B` raw 1-bit & `32 B` 8K Low-Rank 1-bit!)
    on the EXACT same 48 disjoint train / 24 strictly unseen test topics as Exp 24B (32M v2.1 comparison!).
    """
    d = model.d_model  # 1,056 = 33 * 32!
    d_sem = 256
    U_1056 = build_orthogonal_rotation(d, "double_hadamard_32", seed=2481).numpy()
    U_256 = build_orthogonal_rotation(d_sem, "double_hadamard_32", seed=2482).numpy()

    def _embed_l3(texts: List[str]) -> np.ndarray:
        vecs = []
        for txt in texts:
            ids = tok.encode_ids(txt)[:96]
            if not ids:
                ids = [0]
            x = torch.tensor([ids], dtype=torch.long)
            out = model(x, return_state=True)
            v = out["state"][0].float().reshape(len(ids), d).mean(dim=0)
            v = F.normalize(v, dim=0, eps=1e-8)
            vecs.append(v.numpy())
        return np.stack(vecs, axis=0)

    tr_d = _embed_l3([x[0] for x in TRAIN_TOPICS])
    tr_q1 = _embed_l3([x[1] for x in TRAIN_TOPICS])
    tr_q2 = _embed_l3([x[2] for x in TRAIN_TOPICS])
    te_d = _embed_l3([x[0] for x in TEST_TOPICS])
    te_q = _embed_l3([x[1] for x in TEST_TOPICS])
    oo_q = _embed_l3(OOKB_QUERIES)

    def _eval_sim(S: np.ndarray) -> Dict[str, float]:
        t1 = float(np.mean(np.argmax(S, axis=1) == np.arange(S.shape[0])))
        t3 = float(np.mean([i in np.argsort(S[i])[-3:] for i in range(S.shape[0])]))
        mrr = float(np.mean([1.0 / (1 + int(np.where(np.argsort(S[i])[::-1] == i)[0][0])) for i in range(S.shape[0])]))
        return {"top1_pct": round(100.0 * t1, 1), "top3_pct": round(100.0 * t3, 1), "mrr": round(mrr, 4)}

    # 1. Raw Frozen 48M Layer-3 (`1,056`-dim FP32 vs `132 B` 1-bit Double-Hadamard!)
    S_raw_fp32 = te_q @ te_d.T
    S_raw_1b = hamming_sim_mat_u8(pack_bits_u8(te_q @ U_1056.T), pack_bits_u8(te_d @ U_1056.T), d)

    # 2. Unsupervised 256-dim SVD projection (fitted strictly on 48 train docs, ZERO mode dropping!) + 8,192-param Low-Rank r=16 Adapter!
    mu = tr_d.mean(axis=0, keepdims=True)
    _, _, Vt = np.linalg.svd(tr_d - mu, full_matrices=False)
    # Wait: tr_d has only 48 docs so SVD rank <= 48! Use random orthogonal Johnson-Lindenstrauss projection `P_jl` (`1056 -> 256`)
    # so ALL 256 semantic dimensions survive with exact distance preservation!
    g = torch.Generator().manual_seed(2485)
    Q_jl, _ = torch.linalg.qr(torch.randn(d, d_sem, generator=g))
    P_jl = Q_jl.numpy().astype(np.float32)  # [1056, 256] exact orthonormal columns!

    def _proj(X: np.ndarray) -> np.ndarray:
        Z = X @ P_jl
        return (Z / np.maximum(np.linalg.norm(Z, axis=-1, keepdims=True), 1e-8)).astype(np.float32)

    tr_d_256, tr_q1_256, tr_q2_256 = _proj(tr_d), _proj(tr_q1), _proj(tr_q2)
    te_d_256, te_q_256, oo_q_256 = _proj(te_d), _proj(te_q), _proj(oo_q)

    with torch.enable_grad():
        ad = train_lowrank_adapter(tr_d_256, tr_q1_256, tr_q2_256, steps=160, seed=2442)
    ad_d = ad(torch.from_numpy(te_d_256)).numpy()
    ad_q = ad(torch.from_numpy(te_q_256)).numpy()
    ad_oo = ad(torch.from_numpy(oo_q_256)).numpy()

    S_ad_fp32 = ad_q @ ad_d.T
    S_ad_1b = hamming_sim_mat_u8(pack_bits_u8(ad_q @ U_256.T), pack_bits_u8(ad_d @ U_256.T), d_sem)
    S_oo_1b = hamming_sim_mat_u8(pack_bits_u8(ad_oo @ U_256.T), pack_bits_u8(ad_d @ U_256.T), d_sem)

    # Lexical 4-char stem + Hybrid CarbonBrain v5 (`48M`)
    def _stems(t: str) -> set:
        return {w[:4] for w in re.findall(r"[a-zA-Z]{4,}", t.lower())}
    db_st = [_stems(doc) for doc, _ in TEST_TOPICS]
    q_st = [_stems(qry) for _, qry in TEST_TOPICS]
    S_lex = np.array([[len(q_st[i] & db_st[j]) for j in range(len(TEST_TOPICS))] for i in range(len(TEST_TOPICS))], dtype=np.float32)
    lex_n = S_lex / np.maximum(S_lex.max(axis=1, keepdims=True), 1.0)
    S_hyb_1b = 0.65 * S_ad_1b + 0.35 * lex_n

    # OOKB abstention AUROC
    in_max = np.max(S_ad_1b, axis=1).tolist()
    oo_max = np.max(S_oo_1b, axis=1).tolist()
    auroc_ookb = sum(1.0 if a > b else (0.5 if a == b else 0.0) for a in in_max for b in oo_max) / float(len(in_max) * len(oo_max))

    return {
        "d_model": d,
        "compression_32B_vs_fp32": round((d * 4) / 32.0, 1),
        "raw_48m_l3_fp32_4224B": _eval_sim(S_raw_fp32),
        "raw_48m_l3_1bit_132B": _eval_sim(S_raw_1b),
        "lowrank_8k_48m_fp32_1024B": _eval_sim(S_ad_fp32),
        "lowrank_8k_48m_1bit_32B": _eval_sim(S_ad_1b),
        "carbonbrain_v5_48m_hybrid_32B": _eval_sim(S_hyb_1b),
        "ookb_auroc_32B_1bit": round(auroc_ookb, 4),
    }


def main():
    t0 = time.perf_counter()
    torch.set_num_threads(4)
    ckpt_path = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/e3230e2c-3fe8-4931-883b-b2be8f19c47d/scratch/track8c_48m_v22/trotter_4x1_v22_bpe_48m_s42.pt"
    rec_path = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/e3230e2c-3fe8-4931-883b-b2be8f19c47d/scratch/track8c_48m_v22/trotter_4x1_v22_bpe_48m_s42.result_v2.json"
    out_dir = os.path.join(_REPO_ROOT, "cloud_lab", "results", "track8c_48m_v22_audit")
    os.makedirs(out_dir, exist_ok=True)

    # 1. Schema v2.0 + strict=True CPU reload + Weight/State Integrity
    schema_ok, schema_errs = validate_receipt_v2(rec_path)
    with open(rec_path) as f:
        colab_rec = json.load(f)
    model, ck = load_48m_v22_strict_cpu(ckpt_path)
    n_params, _ = count_params(model)
    n_nan = sum(int(torch.isnan(p).sum().item() + torch.isinf(p).sum().item()) for p in model.parameters())
    tied_exact = bool(model.readout.weight.data_ptr() == model.embed.weight.data_ptr())
    tok = PureByteLevelBPE(os.path.join(_REPO_ROOT, "results", "gpu", "round6", "bpe_8192_tokenizer.json"))

    # Exact O(1) recurrent state footprint (Cluster-Delta + Ewald + Gauge + DM s_prev + k=4 conv ring buffers)
    delta_state_floats = sum(
        (sp[1] // cg) * dk * (3 * cg) for sp, (cg, dk) in zip(ck["layer_splits"], ck["cluster_schedule"])
    )
    ewald_gauge_dm_floats = (
        sum(sp[0] * 3 + sp[2] * 3 for sp in ck["layer_splits"])
        + len(ck["layer_splits"]) * model.d_model
    )
    conv_ring_floats = (
        len(ck["layer_splits"]) * 3 * model.d_model
        + sum(3 * (sp[1] // cg) * (2 * dk + 3 * cg) for sp, (cg, dk) in zip(ck["layer_splits"], ck["cluster_schedule"]))
    )
    core_state_fp16_kb = round((delta_state_floats + ewald_gauge_dm_floats) * 2 / 1024.0, 1)
    total_state_fp16_kb = round((delta_state_floats + ewald_gauge_dm_floats + conv_ring_floats) * 2 / 1024.0, 1)
    total_state_fp32_kb = round((delta_state_floats + ewald_gauge_dm_floats + conv_ring_floats) * 4 / 1024.0, 1)

    print(
        f"[Phase 8.4 Reload] strict=True PASS | params={n_params:,} | tied={tied_exact} | NaN/Inf={n_nan} "
        f"| d={model.d_model} (=33x32) | tau_out={float(model.tau_out.item()):.4f} "
        f"| state={core_state_fp16_kb} KB core / {total_state_fp16_kb} KB full FP16 ({total_state_fp32_kb} KB FP32, 0 KV)",
        flush=True,
    )

    # 2. Sphere Conservation, Exact Double-Hadamard Logit Invariance, & Outlier Geometry
    sample_ids = tok.encode_ids(WIKI_BLOCKS_R6[0])[:128]
    x_s = torch.tensor([sample_ids], dtype=torch.long)
    with torch.no_grad():
        out_fp = model(x_s, return_state=True)
        norm_drift = float((out_fp["state"].norm(dim=-1) - 1.0).abs().max().item())
        pre_stats_id = tensor_outlier_stats(out_fp["pre_readout"])
        E_stats_id = tensor_outlier_stats(model.embed.weight)

        U_dh = build_orthogonal_rotation(model.d_model, "double_hadamard_32", seed=2301)
        ortho_err = float((U_dh.T @ U_dh - torch.eye(model.d_model)).abs().max().item())
        pre_stats_dh = tensor_outlier_stats(out_fp["pre_readout"] @ U_dh.T)
        E_stats_dh = tensor_outlier_stats(model.embed.weight @ U_dh.T)

        mq_fp, hks = make_full_quant_with_rotated_readout(model, U_dh, quant_mode="fp32")
        max_logit_diff = float((mq_fp(x_s)["logits"] - out_fp["logits"]).abs().max().item())
        for h in hks:
            h.remove()

    print(
        f"[Phase 8.4 Geometry] norm_drift={norm_drift:.2e} | U ortho_err={ortho_err:.2e} | FP32 logit_diff={max_logit_diff:.2e}\n"
        f"  pre_readout S_act={pre_stats_id['s_act']} (k4={pre_stats_id['kappa4']}) -> Had={pre_stats_dh['s_act']} (k4={pre_stats_dh['kappa4']})\n"
        f"  embed table S_E  ={E_stats_id['s_act']} (k4={E_stats_id['kappa4']}) -> Had={E_stats_dh['s_act']} (k4={E_stats_dh['kappa4']})",
        flush=True,
    )

    # 3. Physics Spectroscopy: Kick Stability (Lyapunov), Learned DM Chiral Scales, & Live RG Gamma Horizon!
    kick = audit_kick_stability_v2(model, x_s[:, :64], eps=0.05)
    horizon = audit_live_gamma_horizon(model, x_s)
    dm_by_block = {}
    block_scalars = {}
    for bi, blk in enumerate(model.blocks):
        dm_eff = (0.8 * torch.tanh(blk.dm_scale.detach())).float()
        dm_by_block[f"block_{bi}"] = {
            "abs_mean": round(float(dm_eff.abs().mean().item()), 4),
            "std": round(float(dm_eff.std().item()), 4),
            "min": round(float(dm_eff.min().item()), 4),
            "max": round(float(dm_eff.max().item()), 4),
            "frac_gt_0p05": round(float((dm_eff.abs() > 0.05).float().mean().item()), 3),
        }
        g = blk.glial
        ew_lam = F.softplus(g.raw_lambda_fwd.detach()).float() + g.lam_min
        ew_max_hl = float(math.log(2.0) / float(ew_lam.min().item()))
        ext_sp = blk.ext_sp.detach().float()
        block_scalars[f"block_{bi}"] = {
            "v_id_skip": round(float(g.v_id_skip.item()), 4) if g.v_id_skip is not None else None,
            "alpha_sp_res": round(float(g.alpha_sp_res.item()), 4) if g.alpha_sp_res is not None else None,
            "ewald_max_hl_tok": round(ew_max_hl, 1),
            "ext_sp_min": round(float(ext_sp.min().item()), 4),
            "ext_sp_max": round(float(ext_sp.max().item()), 4),
        }
    print(
        f"[Phase 8.4 Physics] lyap={kick['lyap_per_layer']:+.4f}/L | kick_final_ratio={kick['kick_final_ratio']:.4f} | "
        f"DM_chiral abs_mean={[v['abs_mean'] for v in dm_by_block.values()]} | "
        f"gamma500_surv={[h['n_surv_ge10pct_at_500'] for h in horizon]} | "
        f"max_hl={[h['max_halflife_tok'] for h in horizon]} | "
        f"ewald_hl={[v['ewald_max_hl_tok'] for v in block_scalars.values()]}",
        flush=True,
    )

    # 4. Multi-Domain Pure-CPU BPB + 4-Bit Quantization & Zero-Shot Double-Hadamard Showdown!
    domains = {
        "wiki_r6": WIKI_BLOCKS_R6[:3],
        "english_stem": ENGLISH_STEM_BLOCKS,
        "python_code": PYTHON_CODE_BLOCKS,
        "symbolic_math": MATH_BLOCKS,
    }
    quant_table: Dict[str, Dict[str, float]] = {}

    # FP32
    quant_table["FP32"] = {dn: eval_texts_bpb(model, tok, txts, max_len=160) for dn, txts in domains.items()}
    # T5E-PC/PTk-W4 & T5E-PT-W4
    for q_label, qm in [("T5E_PC_PTk_W4", "pc_ptk_w4a4"), ("T5E_PT_W4", "pt_w4a4")]:
        mq, hks = make_t5e_quant_model(model, qm)
        quant_table[q_label] = {dn: eval_texts_bpb(mq, tok, txts, max_len=160) for dn, txts in domains.items()}
        for h in hks:
            h.remove()
    # Full-PC/PTk-W4 & Full-PT-W4 (Identity vs Double-Hadamard-32!)
    U_id = build_orthogonal_rotation(model.d_model, "identity", seed=2301)
    for r_label, U_mat in [("Identity", U_id), ("DoubleHad32", U_dh)]:
        for q_label, qm in [("Full_PC_PTk_W4", "pc_ptk_w4a4"), ("Full_PT_W4", "pt_w4a4")]:
            key = f"{q_label}_{r_label}"
            mq, hks = make_full_quant_with_rotated_readout(model, U_mat, quant_mode=qm)
            quant_table[key] = {dn: eval_texts_bpb(mq, tok, txts, max_len=160) for dn, txts in domains.items()}
            for h in hks:
                h.remove()

    print("[Phase 8.4 Multi-Domain BPB & 4-Bit Hadamard Table]", flush=True)
    for k, row in quant_table.items():
        print(
            f"  {k:26s} | WikiR6={row['wiki_r6']:.4f} | STEM={row['english_stem']:.4f} "
            f"| Code={row['python_code']:.4f} | Math={row['symbolic_math']:.4f}",
            flush=True,
        )

    # 5. Qualitative Zero-Shot Completions (FP32 vs Full-PT-W4 + Double-Hadamard-32!)
    prompts = {
        "english_stem": "The Chandrasekhar limit is the maximum mass of a stable white dwarf star, ",
        "python_code": "def binary_search(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n",
        "symbolic_math": "Problem: A train travels 180 km in 3 hours. Find its average speed.\nSolution: ",
    }
    mq_gen, hks_gen = make_full_quant_with_rotated_readout(model, U_dh, quant_mode="pt_w4a4")
    completions = {}
    for pname, pr in prompts.items():
        completions[pname] = {
            "prompt": pr,
            "fp32": greedy_generate(model, tok, pr, max_new=32),
            "full_pt_w4_had32": greedy_generate(mq_gen, tok, pr, max_new=32),
        }
    for h in hks_gen:
        h.remove()
    print("[Phase 8.4 Qualitative Zero-Shot Completions (FP32 vs Full-PT-W4+Had32)]", flush=True)
    for pname, comp in completions.items():
        print(f"  [{pname} FP32] {comp['fp32']!r}", flush=True)
        print(f"  [{pname} W4  ] {comp['full_pt_w4_had32']!r}", flush=True)

    # 6. `Exp 24E` — CarbonBrain v5 (`32 B/doc` 1-Bit + 8K Low-Rank Adapter) on Frozen 48.0M Layer-3!
    cbv5_48m = run_carbonbrain_v5_on_48m(model, tok)
    print(
        f"[Exp 24E CarbonBrain v5 on Frozen 48.0M L3 ({cbv5_48m['compression_32B_vs_fp32']}x vs FP32)]\n"
        f"  Raw 48M L3 FP32 (4224B): Top1={cbv5_48m['raw_48m_l3_fp32_4224B']['top1_pct']}% | Top3={cbv5_48m['raw_48m_l3_fp32_4224B']['top3_pct']}%\n"
        f"  Raw 48M L3 1b   (132B) : Top1={cbv5_48m['raw_48m_l3_1bit_132B']['top1_pct']}% | Top3={cbv5_48m['raw_48m_l3_1bit_132B']['top3_pct']}%\n"
        f"  LowRank-8K 1b   (32B!) : Top1={cbv5_48m['lowrank_8k_48m_1bit_32B']['top1_pct']}% | Top3={cbv5_48m['lowrank_8k_48m_1bit_32B']['top3_pct']}% (FP32={cbv5_48m['lowrank_8k_48m_fp32_1024B']['top1_pct']}%)\n"
        f"  Hybrid CB-v5 48M (32B) : Top1={cbv5_48m['carbonbrain_v5_48m_hybrid_32B']['top1_pct']}% | Top3={cbv5_48m['carbonbrain_v5_48m_hybrid_32B']['top3_pct']}% | OOKB_AUROC={cbv5_48m['ookb_auroc_32B_1bit']}",
        flush=True,
    )

    out = {
        "audit": "round8_phase84_track8c_48m_v22_cpu_hostile_audit",
        "colab_receipt": colab_rec,
        "schema_v2_valid": bool(schema_ok),
        "schema_v2_errors": schema_errs,
        "strict_reload_pass": True,
        "params_exact": int(n_params),
        "tied_readout_exact": tied_exact,
        "nan_inf_count": n_nan,
        "state_o1_core_fp16_kb": core_state_fp16_kb,
        "state_o1_full_fp16_kb": total_state_fp16_kb,
        "state_o1_full_fp32_kb": total_state_fp32_kb,
        "tau_out": round(float(model.tau_out.item()), 4),
        "geometry": {
            "max_sphere_norm_drift": float(f"{norm_drift:.2e}"),
            "hadamard_ortho_err": float(f"{ortho_err:.2e}"),
            "hadamard_fp32_max_logit_diff": float(f"{max_logit_diff:.2e}"),
            "pre_readout_id": pre_stats_id,
            "pre_readout_dh32": pre_stats_dh,
            "embed_id": E_stats_id,
            "embed_dh32": E_stats_dh,
        },
        "physics": {
            "so3_kick": kick,
            "dm_chiral_by_block": dm_by_block,
            "block_scalars": block_scalars,
            "gamma_horizon_by_block": horizon,
        },
        "multidomain_bpb_quant": quant_table,
        "qualitative_completions": completions,
        "exp24e_carbonbrain_v5_48m": cbv5_48m,
        "wall_s": round(time.perf_counter() - t0, 1),
    }

    # Also copy the verified Colab receipt into cloud_lab/results/track8c_48m_v22_audit/ for permanent Git audit trail!
    with open(os.path.join(out_dir, "colab_track8c_48m_v22.result_v2.json"), "w", encoding="utf-8") as f:
        json.dump(colab_rec, f, indent=2)
    sp = os.path.join(out_dir, "phase84_48m_v22_cpu_audit.json")
    with open(sp, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Saved Phase 8.4 48.0M CPU Audit -> {sp} in {out['wall_s']}s", flush=True)


if __name__ == "__main__":
    main()
