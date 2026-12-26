"""
Quick Phase 8.4 Addendum (10-15s pure CPU):
  1. Exact apples-to-apples `WIKI_BLOCKS_R6` second-half `seq_len=160` BPB comparison between
     `48.0M v2.2` (FineWeb-Edu+Code+Math, zero-shot Wiki) and `32.00M v2.1` (WT103-trained, `1.8066 bpb` in Exp 23A).
  2. Fix `Exp 24E` `CarbonBrain v5` on Frozen `48.0M` Layer-3:
     - Test Zero-Training `Raw 48M L3 1-Bit (132 B/doc)` + Lexical Hybrid (0 contrastive params!)
     - Test Direct `1,056 -> 1,056` Low-Rank (`r=16`, `33,792` params) -> `132 B` 1-Bit (NO random JL loss!)
     - Test Direct `1,056 -> 256` Low-Rank Bottleneck (`r=16`, `20,992` params) -> `32 B` 1-Bit!
  3. Merge cleanly into `cloud_lab/results/track8c_48m_v22_audit/phase84_48m_v22_cpu_audit.json`.
"""

from __future__ import annotations
import json
import math
import os
import re
import sys
import time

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

from cloud_lab.audit_round6_bpe32m import PureByteLevelBPE  # noqa: E402
from cloud_lab.audit_round7_track7c_32m import WIKI_BLOCKS_R6  # noqa: E402
from cloud_lab.audit_round8_track8c_48m import load_48m_v22_strict_cpu  # noqa: E402
from cloud_lab.exp23a_hadamard_readout_32m import (  # noqa: E402
    build_orthogonal_rotation,
    eval_wiki_bpb,
    make_full_quant_with_rotated_readout,
)
from cloud_lab.exp24b_carbonbrain_v5_contrastive_dyadic import (  # noqa: E402
    OOKB_QUERIES,
    TEST_TOPICS,
    TRAIN_TOPICS,
    hamming_sim_mat_u8,
    pack_bits_u8,
)


def _eval_sim(S: np.ndarray) -> dict:
    t1 = float(np.mean(np.argmax(S, axis=1) == np.arange(S.shape[0])))
    t3 = float(np.mean([i in np.argsort(S[i])[-3:] for i in range(S.shape[0])]))
    mrr = float(np.mean([1.0 / (1 + int(np.where(np.argsort(S[i])[::-1] == i)[0][0])) for i in range(S.shape[0])]))
    return {"top1_pct": round(100.0 * t1, 1), "top3_pct": round(100.0 * t3, 1), "mrr": round(mrr, 4)}


def _auroc(in_scores, oo_scores) -> float:
    return round(
        sum(1.0 if a > b else (0.5 if a == b else 0.0) for a in in_scores for b in oo_scores)
        / float(len(in_scores) * len(oo_scores)),
        4,
    )


def main():
    t0 = time.perf_counter()
    torch.set_num_threads(4)
    ckpt_path = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/e3230e2c-3fe8-4931-883b-b2be8f19c47d/scratch/track8c_48m_v22/trotter_4x1_v22_bpe_48m_s42.pt"
    tok = PureByteLevelBPE(os.path.join(_REPO_ROOT, "results", "gpu", "round6", "bpe_8192_tokenizer.json"))
    model, _ = load_48m_v22_strict_cpu(ckpt_path)

    # 1. Exact apples-to-apples Exp 23A `WIKI_BLOCKS_R6` second-half `seq_len=160` eval!
    seq_len = 160
    xs, ys = [], []
    tb, tt = 0, 0
    for txt in WIKI_BLOCKS_R6:
        ids = tok.encode_ids(txt)
        xs.append(ids[:seq_len])
        ys.append(ids[1 : seq_len + 1])
        tb += len(tok.decode_ids(ids[seq_len // 2 + 1 : seq_len + 1]).encode("utf-8"))
        tt += seq_len // 2
    x_eval = torch.tensor(xs, dtype=torch.long)
    y_eval = torch.tensor(ys, dtype=torch.long)
    bpt = tb / float(tt)

    wiki_a2a = {"fp32": eval_wiki_bpb(model, x_eval, y_eval, bpt)}
    U_id = build_orthogonal_rotation(model.d_model, "identity", seed=2301)
    U_dh = build_orthogonal_rotation(model.d_model, "double_hadamard_32", seed=2301)
    for label, U_mat, qm in [
        ("full_pc_ptk_w4_id", U_id, "pc_ptk_w4a4"),
        ("full_pc_ptk_w4_dh32", U_dh, "pc_ptk_w4a4"),
        ("full_pt_w4_id", U_id, "pt_w4a4"),
        ("full_pt_w4_dh32", U_dh, "pt_w4a4"),
    ]:
        mq, hks = make_full_quant_with_rotated_readout(model, U_mat, quant_mode=qm)
        wiki_a2a[label] = eval_wiki_bpb(mq, x_eval, y_eval, bpt)
        for h in hks:
            h.remove()

    # 2. CarbonBrain v5 on Frozen 48.0M Layer-3 WITHOUT random JL destruction!
    d = model.d_model  # 1,056
    U_1056 = build_orthogonal_rotation(d, "double_hadamard_32", seed=2481).numpy()

    @torch.no_grad()
    def _embed_l3(texts):
        vecs = []
        for txt in texts:
            ids = tok.encode_ids(txt)[:96] or [0]
            out = model(torch.tensor([ids], dtype=torch.long), return_state=True)
            v = out["state"][0].float().reshape(len(ids), d).mean(dim=0)
            vecs.append(F.normalize(v, dim=0, eps=1e-8).numpy())
        return np.stack(vecs, axis=0)

    tr_d = _embed_l3([x[0] for x in TRAIN_TOPICS])
    tr_q1 = _embed_l3([x[1] for x in TRAIN_TOPICS])
    tr_q2 = _embed_l3([x[2] for x in TRAIN_TOPICS])
    te_d = _embed_l3([x[0] for x in TEST_TOPICS])
    te_q = _embed_l3([x[1] for x in TEST_TOPICS])
    oo_q = _embed_l3(OOKB_QUERIES)

    # Lexical 4-char stem baseline
    def _stems(t: str) -> set:
        return {w[:4] for w in re.findall(r"[a-zA-Z]{4,}", t.lower())}
    db_st = [_stems(doc) for doc, _ in TEST_TOPICS]
    q_st = [_stems(qry) for _, qry in TEST_TOPICS]
    S_lex = np.array([[len(q_st[i] & db_st[j]) for j in range(len(TEST_TOPICS))] for i in range(len(TEST_TOPICS))], dtype=np.float32)
    lex_n = S_lex / np.maximum(S_lex.max(axis=1, keepdims=True), 1.0)

    # Zero-training 132B 1-Bit Double-Hadamard + Lexical Hybrid!
    S_raw_1b = hamming_sim_mat_u8(pack_bits_u8(te_q @ U_1056.T), pack_bits_u8(te_d @ U_1056.T), d)
    S_raw_oo_1b = hamming_sim_mat_u8(pack_bits_u8(oo_q @ U_1056.T), pack_bits_u8(te_d @ U_1056.T), d)
    S_raw_hyb_132B = 0.65 * S_raw_1b + 0.35 * lex_n
    S_raw_fp32_hyb = 0.65 * (te_q @ te_d.T) + 0.35 * lex_n

    # Direct 1056->1056 Low-Rank (r=16, 33,792 params) Residual Adapter (ZERO random JL bottleneck!)
    torch.manual_seed(2442)
    A = nn.Parameter(torch.randn(d, 16) * 0.02)
    B = nn.Parameter(torch.zeros(16, d))
    opt = torch.optim.AdamW([A, B], lr=4e-3, weight_decay=0.05)
    td_t, tq1_t, tq2_t = torch.from_numpy(tr_d), torch.from_numpy(tr_q1), torch.from_numpy(tr_q2)
    labels = torch.arange(len(TRAIN_TOPICS))
    for _ in range(140):
        opt.zero_grad(set_to_none=True)
        zd = F.normalize(td_t + (td_t @ A) @ B, dim=-1)
        zq1 = F.normalize(tq1_t + (tq1_t @ A) @ B, dim=-1)
        zq2 = F.normalize(tq2_t + (tq2_t @ A) @ B, dim=-1)
        loss = 0.5 * (F.cross_entropy((zq1 @ zd.T) * 14.0, labels) + F.cross_entropy((zq2 @ zd.T) * 14.0, labels))
        loss.backward()
        opt.step()
    with torch.no_grad():
        ad_d = F.normalize(torch.from_numpy(te_d) + (torch.from_numpy(te_d) @ A) @ B, dim=-1).numpy()
        ad_q = F.normalize(torch.from_numpy(te_q) + (torch.from_numpy(te_q) @ A) @ B, dim=-1).numpy()
        ad_oo = F.normalize(torch.from_numpy(oo_q) + (torch.from_numpy(oo_q) @ A) @ B, dim=-1).numpy()
    S_lr1056_fp32 = ad_q @ ad_d.T
    S_lr1056_1b = hamming_sim_mat_u8(pack_bits_u8(ad_q @ U_1056.T), pack_bits_u8(ad_d @ U_1056.T), d)
    S_lr1056_oo_1b = hamming_sim_mat_u8(pack_bits_u8(ad_oo @ U_1056.T), pack_bits_u8(ad_d @ U_1056.T), d)
    S_lr1056_hyb = 0.65 * S_lr1056_1b + 0.35 * lex_n

    addendum = {
        "wiki_r6_exp23a_apples_to_apples": wiki_a2a,
        "cbv5_48m_no_jl_loss": {
            "raw_132B_1bit_zero_train": _eval_sim(S_raw_1b),
            "raw_132B_1bit_ookb_auroc": _auroc(np.max(S_raw_1b, axis=1).tolist(), np.max(S_raw_oo_1b, axis=1).tolist()),
            "raw_132B_1bit_hybrid_zero_train": _eval_sim(S_raw_hyb_132B),
            "raw_fp32_hybrid_zero_train": _eval_sim(S_raw_fp32_hyb),
            "lowrank_33k_1056_fp32": _eval_sim(S_lr1056_fp32),
            "lowrank_33k_1056_1bit_132B": _eval_sim(S_lr1056_1b),
            "lowrank_33k_1056_1bit_ookb_auroc": _auroc(np.max(S_lr1056_1b, axis=1).tolist(), np.max(S_lr1056_oo_1b, axis=1).tolist()),
            "lowrank_33k_1056_hybrid_132B": _eval_sim(S_lr1056_hyb),
        },
        "addendum_wall_s": round(time.perf_counter() - t0, 1),
    }

    audit_path = os.path.join(_REPO_ROOT, "cloud_lab", "results", "track8c_48m_v22_audit", "phase84_48m_v22_cpu_audit.json")
    with open(audit_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    data["phase84_addendum"] = addendum
    with open(audit_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)

    print(json.dumps(addendum, indent=2), flush=True)


if __name__ == "__main__":
    main()
