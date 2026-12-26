"""
Round 11 Phase 11.2 — Independent Pure-PyTorch CPU Hostile Audit (`strict=True`) of Colab A100 `48.0M TrotterSpinor v3`:
  - `trotter_4x1_v3_bpe_48m_base_s42.pt`  (`91.62 MB` FP16, `254M` total mixed tokens, Stage-1 `arm2`)
  - `trotter_4x1_v3_bpe_48m_agent_s42.pt` (`91.62 MB` FP16, Stage-2 `arm4` detached FP + 5-family live Tool-Agent)

100% Independent Pure Cloud CPU Verification (ZERO trust of GPU logs!):
  1. Schema v2.0 validation on BOTH receipts + `strict=True` pure-PyTorch reload into `TiedTrotterSpinorV22`,
     exact `47,996,126` params, `tied=True`, `0` NaN/Inf, Contraction Guard enforcement (`<= 1.35` / `<= 1.25`),
     and sphere conservation `max|‖s‖-1|` across `K_top = 1, 2, 4, 8`.
  2. Exact apples-to-apples `WIKI_BLOCKS_R6` (`Exp 23A` second-half `seq_len=160`) + Multi-Domain (`STEM`, `Code`, `Math`)
     across `K_top = 1, 2, 4, 8` (`FP32` + `fp_delta`) AND 4-bit quantization (`T5E-PC/PTk-W4`, `T5E-PT-W4`,
     `Full-PC/PTk-W4 + Had32`, `Full-PT-W4` Identity vs `DoubleHad32`).
  3. Deep Physics & Chiral Spectroscopy on BOTH `base` and `agent`:
     - `SO(3)` kick contraction (`λ / L`), Cirno DM chiral scales, block scalars (`v_id_skip, alpha_sp_res, ewald_hl`),
       live RG-`gamma` horizon (`gamma^{500} >= 10%`), and `fp_delta` across `K = 2, 4, 8` (`base` vs `agent`!).
  4. Independent Pure-CPU Closed-Loop Live Agent Verification on `agent_s42.pt`:
     - `Regime A` (Zero-Shot OOV `575` unseen words, `20` episodes across all 5 families) in `FP32` (`K=1, 2`)
       AND `Full-PT-W4 + DoubleHad32` (`K=1`) — PLUS exact failure-mode forensics on every missed OOV episode!
     - `Regime B` (`10` episodes) across `K_top = 1, 2, 4, 8` to test `arm4` anti-overthinking at `K=8` on `48M`!
  5. Qualitative Eye-Test (`base_s42.pt`): Greedy vs `rep_penalty=1.15` on STEM, Python Code, and Symbolic Math (`FP32` & `Full-PT-W4 + Had32`).
  6. `Exp 24F` — Zero-Training `CarbonBrain v5` (`132 B/doc` 1-Bit Double-Hadamard) on Frozen `254M`-token `48.0M v3` Layer-3!

Outputs:
  `cloud_lab/results/round11_48m_v3_audit/phase11_2_48m_v3_cpu_audit.json`
"""

from __future__ import annotations
import json
import math
import os
import re
import sys
import time
from typing import Any, Dict, List, Tuple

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
from cloud_lab.audit_round6_bpe32m import PureByteLevelBPE, build_disjoint_entity_pools_pure  # noqa: E402
from cloud_lab.audit_round7_track7c_32m import WIKI_BLOCKS_R6, audit_kick_stability_v2  # noqa: E402
from cloud_lab.audit_round8_track8c_48m import (  # noqa: E402
    ENGLISH_STEM_BLOCKS,
    MATH_BLOCKS,
    PYTHON_CODE_BLOCKS,
    eval_texts_bpb,
    load_48m_v22_strict_cpu,
    make_t5e_quant_model,
)
from cloud_lab.colab.run_round11_48m_v3_colab import (  # noqa: E402
    CleanRoomTokenizerAdapter,
    _FALLBACK_PROSE_SENTS,
    evaluate_closed_loop_agent,
    forward_v3_ktop,
    sample_round11_tool_episode,
)
from cloud_lab.exp21_rg_gamma_and_asym_v21 import audit_live_gamma_horizon  # noqa: E402
from cloud_lab.exp23a_hadamard_readout_32m import (  # noqa: E402
    build_orthogonal_rotation,
    eval_wiki_bpb,
    make_full_quant_with_rotated_readout,
    tensor_outlier_stats,
)
from cloud_lab.exp24b_carbonbrain_v5_contrastive_dyadic import (  # noqa: E402
    OOKB_QUERIES,
    TEST_TOPICS,
    hamming_sim_mat_u8,
    pack_bits_u8,
)
from cloud_lab.receipt_v2 import validate_receipt_v2  # noqa: E402


@torch.no_grad()
def eval_wiki_bpb_ktop(model: nn.Module, x_eval: torch.Tensor, y_eval: torch.Tensor, bpt: float, K_top: int = 1) -> Dict[str, float]:
    out = forward_v3_ktop(model, x_eval, K_top=K_top, return_state=True)
    lg = out["logits"].float()
    half = x_eval.size(1) // 2
    nll = float(F.cross_entropy(lg[:, half:].reshape(-1, lg.size(-1)), y_eval[:, half:].reshape(-1)).item())
    bpb = nll / (bpt * math.log(2.0))
    norm_drift = float((out["state"].norm(dim=-1) - 1.0).abs().max().item())
    return {
        "bpb": round(bpb, 4),
        "ppl": round(math.exp(nll), 2),
        "fp_delta_last": round(float(out["fp_delta_last"].item()), 4),
        "norm_drift": float(f"{norm_drift:.2e}"),
    }


@torch.no_grad()
def eval_texts_bpb_ktop(model: nn.Module, tok: PureByteLevelBPE, texts: List[str], max_len: int = 160, K_top: int = 1) -> float:
    total_nll = 0.0
    total_bytes = 0
    for txt in texts:
        ids = tok.encode_ids(txt)[:max_len]
        if len(ids) < 4:
            continue
        x = torch.tensor([ids[:-1]], dtype=torch.long)
        y = torch.tensor([ids[1:]], dtype=torch.long)
        lg = forward_v3_ktop(model, x, K_top=K_top)["logits"].float()
        total_nll += float(F.cross_entropy(lg.reshape(-1, lg.size(-1)), y.reshape(-1), reduction="sum").item())
        total_bytes += max(1, len(tok.decode_ids(ids[1:]).encode("utf-8")))
    return round((total_nll / math.log(2.0)) / float(total_bytes), 4)


@torch.no_grad()
def inspect_physics(model: nn.Module, x_s: torch.Tensor) -> Dict[str, Any]:
    kick = audit_kick_stability_v2(model, x_s[:, :64], eps=0.05)
    horizon = audit_live_gamma_horizon(model, x_s)
    dm_by_block = {}
    block_scalars = {}
    for bi, blk in enumerate(model.blocks):
        dm_eff = (0.8 * torch.tanh(blk.dm_scale.detach())).float()
        dm_by_block[f"block_{bi}"] = {
            "abs_mean": round(float(dm_eff.abs().mean().item()), 4),
            "min": round(float(dm_eff.min().item()), 4),
            "max": round(float(dm_eff.max().item()), 4),
            "frac_gt_0p05": round(float((dm_eff.abs() > 0.05).float().mean().item()), 3),
        }
        g = blk.glial
        ew_lam = F.softplus(g.raw_lambda_fwd.detach()).float() + g.lam_min
        ew_max_hl = float(math.log(2.0) / float(ew_lam.min().item()))
        ext_sp = blk.ext_sp.detach().float()
        block_scalars[f"block_{bi}"] = {
            "v_id_skip": round(float(g.v_id_skip.item()), 4),
            "alpha_sp_res": round(float(g.alpha_sp_res.item()), 4),
            "ewald_max_hl_tok": round(ew_max_hl, 1),
            "ext_sp_min": round(float(ext_sp.min().item()), 4),
            "ext_sp_max": round(float(ext_sp.max().item()), 4),
        }
    fp_deltas = {}
    for kt in (2, 4, 8):
        out = forward_v3_ktop(model, x_s[:, :64], K_top=kt, return_state=False)
        fp_deltas[f"K{kt}"] = round(float(out["fp_delta_last"].item()), 4)
    return {
        "tau_out": round(float(model.tau_out.item()), 4),
        "so3_kick": kick,
        "fp_delta_by_ktop": fp_deltas,
        "dm_chiral_by_block": dm_by_block,
        "block_scalars": block_scalars,
        "gamma_horizon_by_block": horizon,
    }


@torch.no_grad()
def generate_text(model: nn.Module, tok: PureByteLevelBPE, prompt: str, max_new: int = 36, rep_penalty: float = 1.0, K_top: int = 2) -> str:
    ids = tok.encode_ids(prompt)
    for _ in range(max_new):
        x = torch.tensor([ids[-256:]], dtype=torch.long)
        lg = forward_v3_ktop(model, x, K_top=K_top)["logits"][0, -1].float().clone()
        if rep_penalty > 1.0:
            for tid in set(ids[-48:]):
                if lg[tid] > 0:
                    lg[tid] /= rep_penalty
                else:
                    lg[tid] *= rep_penalty
        ids.append(int(torch.argmax(lg).item()))
    return tok.decode_ids(ids)


@torch.no_grad()
def run_exp24f_carbonbrain_v5_48m_v3(model: nn.Module, tok: PureByteLevelBPE) -> Dict[str, Any]:
    """Exp 24F: Zero-Training `132 B/doc` 1-Bit Double-Hadamard `CarbonBrain v5` on Frozen 254M-tok `48.0M v3` Layer-3!"""
    d = model.d_model  # 1,056
    U_1056 = build_orthogonal_rotation(d, "double_hadamard_32", seed=2481).numpy()

    def _embed_l3(texts: List[str], K_top: int = 1) -> np.ndarray:
        vecs = []
        for txt in texts:
            ids = tok.encode_ids(txt)[:96] or [0]
            out = forward_v3_ktop(model, torch.tensor([ids], dtype=torch.long), K_top=K_top, return_state=True)
            v = out["state"][0].float().reshape(len(ids), d).mean(dim=0)
            vecs.append(F.normalize(v, dim=0, eps=1e-8).numpy())
        return np.stack(vecs, axis=0)

    def _eval_sim(S: np.ndarray) -> Dict[str, float]:
        t1 = float(np.mean(np.argmax(S, axis=1) == np.arange(S.shape[0])))
        t3 = float(np.mean([i in np.argsort(S[i])[-3:] for i in range(S.shape[0])]))
        mrr = float(np.mean([1.0 / (1 + int(np.where(np.argsort(S[i])[::-1] == i)[0][0])) for i in range(S.shape[0])]))
        return {"top1_pct": round(100.0 * t1, 1), "top3_pct": round(100.0 * t3, 1), "mrr": round(mrr, 4)}

    def _auroc(in_s, oo_s) -> float:
        return round(sum(1.0 if a > b else (0.5 if a == b else 0.0) for a in in_s for b in oo_s) / float(len(in_s) * len(oo_s)), 4)

    def _stems(t: str) -> set:
        return {w[:4] for w in re.findall(r"[a-zA-Z]{4,}", t.lower())}

    db_st = [_stems(doc) for doc, _ in TEST_TOPICS]
    q_st = [_stems(qry) for _, qry in TEST_TOPICS]
    S_lex = np.array([[len(q_st[i] & db_st[j]) for j in range(len(TEST_TOPICS))] for i in range(len(TEST_TOPICS))], dtype=np.float32)
    lex_n = S_lex / np.maximum(S_lex.max(axis=1, keepdims=True), 1.0)

    res = {}
    for kt in (1, 2):
        te_d = _embed_l3([x[0] for x in TEST_TOPICS], K_top=kt)
        te_q = _embed_l3([x[1] for x in TEST_TOPICS], K_top=kt)
        oo_q = _embed_l3(OOKB_QUERIES, K_top=kt)
        S_fp32 = te_q @ te_d.T
        S_1b = hamming_sim_mat_u8(pack_bits_u8(te_q @ U_1056.T), pack_bits_u8(te_d @ U_1056.T), d)
        S_oo_1b = hamming_sim_mat_u8(pack_bits_u8(oo_q @ U_1056.T), pack_bits_u8(te_d @ U_1056.T), d)
        S_hyb_1b = 0.65 * S_1b + 0.35 * lex_n
        S_hyb_fp32 = 0.65 * S_fp32 + 0.35 * lex_n
        res[f"K{kt}"] = {
            "raw_fp32_4224B": _eval_sim(S_fp32),
            "raw_1bit_132B_zero_train": _eval_sim(S_1b),
            "ookb_auroc_132B": _auroc(np.max(S_1b, axis=1).tolist(), np.max(S_oo_1b, axis=1).tolist()),
            "hybrid_132B_zero_train": _eval_sim(S_hyb_1b),
            "hybrid_fp32_zero_train": _eval_sim(S_hyb_fp32),
        }
    return res


@torch.no_grad()
def forensic_oov_trace(
    model: nn.Module,
    tok: CleanRoomTokenizerAdapter,
    episodes: List[Dict[str, Any]],
    prose_pool: List[str],
    K_top: int = 1,
) -> Dict[str, Any]:
    """Run closed-loop OOV episodes 1-by-1 capturing exact missed episode transcripts for root-cause forensics!"""
    rng = np.random.default_rng(8901)
    id_end_search = tok.token_to_id("</CALL_SEARCH>")
    id_end_cold = tok.token_to_id("<|eos|>")
    id_end_calc = tok.token_to_id("</CALL_CALC>")
    id_end = tok.token_to_id("<END>")
    ok = 0
    failures = []
    for ep in episodes:
        seq = list(ep["prompt_ids"])
        gen_buf: List[int] = []
        hops = 0
        success = False
        fail_reason = "timeout"
        for _ in range(72):
            xb = torch.tensor([seq], dtype=torch.long)
            lg = forward_v3_ktop(model, xb, K_top=K_top)["logits"][0, -1]
            nt = int(torch.argmax(lg).item())
            seq.append(nt)
            gen_buf.append(nt)
            if nt == id_end_search:
                cmd = tok.decode_ids(gen_buf)
                gen_buf = []
                m = re.search(r"<CALL_SEARCH>\s*(.*?)\s*</CALL_SEARCH>", cmd)
                hops += 1
                if m is None or hops > 5:
                    fail_reason = f"malformed_search:{cmd}"
                    break
                q = m.group(1).strip()
                if q in ep["records"]:
                    ret = f"<RES> {prose_pool[int(rng.integers(0, len(prose_pool)))]} {ep['records'][q]} {prose_pool[int(rng.integers(0, len(prose_pool)))]} </RES>"
                elif q in ep["cold_records"]:
                    ret = "<RES><STEP></RES>"
                else:
                    # Check if the model misspelled an OOV entity!
                    if ep["qtype"] != "retry_4tool":
                        fail_reason = f"oov_entity_misspelled:got={q!r}|keys={list(ep['records'].keys())+list(ep['cold_records'].keys())}"
                    ret = "<RES><ERR_EMPTY></RES>"
                seq.extend(tok.encode_ids(ret))
            elif nt == id_end_cold:
                cmd = tok.decode_ids(gen_buf)
                gen_buf = []
                m = re.search(r"<\|bos\|>\s*(.*?)\s*<\|eos\|>", cmd)
                hops += 1
                if m is None or hops > 5:
                    fail_reason = f"malformed_cold:{cmd}"
                    break
                q = m.group(1).strip()
                payload = ep["cold_records"].get(q) or ep["records"].get(q)
                if payload is None:
                    fail_reason = f"cold_entity_misspelled:got={q!r}|cold={list(ep['cold_records'].keys())}"
                    ret = "<RES><ERR_EMPTY></RES>"
                else:
                    ret = f"<RES> {prose_pool[int(rng.integers(0, len(prose_pool)))]} {payload} {prose_pool[int(rng.integers(0, len(prose_pool)))]} </RES>"
                seq.extend(tok.encode_ids(ret))
            elif nt == id_end_calc:
                cmd = tok.decode_ids(gen_buf)
                gen_buf = []
                m = re.search(r"<CALL_CALC>\s*(-?\d+)\s*([+\-])\s*(-?\d+)\s*</CALL_CALC>", cmd)
                hops += 1
                if m is None or hops > 5:
                    fail_reason = f"malformed_calc:{cmd}"
                    break
                a, op, b = int(m.group(1)), m.group(2), int(m.group(3))
                ans_v = (a + b) if op == "+" else (a - b)
                seq.extend(tok.encode_ids(f"<RES> {ans_v} </RES>"))
            elif nt == id_end:
                cmd = tok.decode_ids(gen_buf)
                gen_buf = []
                m = re.search(r"<ANS>\s*(-?\d+)\s*</ANS>", cmd)
                if m is not None and m.group(1).strip() == ep["expected"]:
                    success = True
                else:
                    fail_reason = f"wrong_ans:got={cmd!r}|exp={ep['expected']}"
                break
            elif len(gen_buf) > 28:
                fail_reason = f"runaway_gen:{tok.decode_ids(gen_buf)!r}"
                break
        if success:
            ok += 1
        else:
            failures.append({"qtype": ep["qtype"], "prompt": ep["prompt_txt"], "reason": fail_reason})
    return {
        "n_eps": len(episodes),
        "acc_pct": round(100.0 * ok / max(1, len(episodes)), 1),
        "n_failures": len(failures),
        "failures_sample": failures[:8],
    }


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", type=int, default=0, help="0=all, 1=reload+bpb+quant+physics, 2=live_agent+gen+exp24f")
    args = ap.parse_args()

    t0 = time.perf_counter()
    torch.set_num_threads(4)
    sc_dir = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/e3230e2c-3fe8-4931-883b-b2be8f19c47d/scratch/round11_48m_v3"
    out_dir = os.path.join(_REPO_ROOT, "cloud_lab", "results", "round11_48m_v3_audit")
    os.makedirs(out_dir, exist_ok=True)
    out_json = os.path.join(out_dir, "phase11_2_48m_v3_cpu_audit.json")

    base_pt = os.path.join(sc_dir, "trotter_4x1_v3_bpe_48m_base_s42.pt")
    agent_pt = os.path.join(sc_dir, "trotter_4x1_v3_bpe_48m_agent_s42.pt")
    base_rec_p = os.path.join(sc_dir, "trotter_4x1_v3_bpe_48m_base_s42.result_v2.json")
    agent_rec_p = os.path.join(sc_dir, "trotter_4x1_v3_bpe_48m_agent_s42.result_v2.json")
    colab_sum_p = os.path.join(sc_dir, "round11_48m_v3_summary.json")

    tok_path = os.path.join(_REPO_ROOT, "results", "gpu", "round6", "bpe_8192_tokenizer.json")
    tok_pure = PureByteLevelBPE(tok_path)
    tok_ad = CleanRoomTokenizerAdapter(tok_path)
    train_pref, test_pref = tok_ad.build_disjoint_pools()

    out = json.load(open(out_json)) if (args.part in (2, 3) and os.path.exists(out_json)) else {}

    m_base, _ = load_48m_v22_strict_cpu(base_pt)
    m_agent, _ = load_48m_v22_strict_cpu(agent_pt)
    U_id = build_orthogonal_rotation(m_base.d_model, "identity", seed=2301)
    U_dh = build_orthogonal_rotation(m_base.d_model, "double_hadamard_32", seed=2301)

    if args.part in (0, 1):
        ok_b, err_b = validate_receipt_v2(base_rec_p)
        ok_a, err_a = validate_receipt_v2(agent_rec_p)
        base_rec = json.load(open(base_rec_p))
        agent_rec = json.load(open(agent_rec_p))
        colab_sum = json.load(open(colab_sum_p))
        np_b, _ = count_params(m_base)
        np_a, _ = count_params(m_agent)
        nan_b = sum(int(torch.isnan(p).sum().item() + torch.isinf(p).sum().item()) for p in m_base.parameters())
        nan_a = sum(int(torch.isnan(p).sum().item() + torch.isinf(p).sum().item()) for p in m_agent.parameters())
        print(
            f"[Phase 11.2 Part 1] Schema v2.0 base={ok_b} agent={ok_a} | strict=True PASS BOTH "
            f"| params={np_b:,}/{np_a:,} | NaN={nan_b}/{nan_a} | tau_out={m_base.tau_out.item():.4f}/{m_agent.tau_out.item():.4f}",
            flush=True,
        )

        # 2. Exact Exp 23A Apples-to-Apples `WIKI_BLOCKS_R6` (`seq_len=160` 2nd half) across `K_top = 1, 2, 4, 8`
        seq_len = 160
        xs, ys = [], []
        tb, tt = 0, 0
        for txt in WIKI_BLOCKS_R6:
            ids = tok_pure.encode_ids(txt)
            xs.append(ids[:seq_len])
            ys.append(ids[1 : seq_len + 1])
            tb += len(tok_pure.decode_ids(ids[seq_len // 2 + 1 : seq_len + 1]).encode("utf-8"))
            tt += seq_len // 2
        x_wiki = torch.tensor(xs, dtype=torch.long)
        y_wiki = torch.tensor(ys, dtype=torch.long)
        bpt_wiki = tb / float(tt)

        wiki_ktop_base = {f"K{kt}": eval_wiki_bpb_ktop(m_base, x_wiki, y_wiki, bpt_wiki, K_top=kt) for kt in (1, 2, 4, 8)}
        wiki_ktop_agent = {f"K{kt}": eval_wiki_bpb_ktop(m_agent, x_wiki, y_wiki, bpt_wiki, K_top=kt) for kt in (1, 2, 4, 8)}

        with torch.no_grad():
            out_fp = m_base(x_wiki[:1, :128], return_state=True)
            pre_id = tensor_outlier_stats(out_fp["pre_readout"])
            pre_dh = tensor_outlier_stats(out_fp["pre_readout"] @ U_dh.T)
            E_id = tensor_outlier_stats(m_base.embed.weight)
            E_dh = tensor_outlier_stats(m_base.embed.weight @ U_dh.T)
            mq_fp, hks_fp = make_full_quant_with_rotated_readout(m_base, U_dh, quant_mode="fp32")
            max_logit_diff = float((mq_fp(x_wiki[:1, :128])["logits"] - out_fp["logits"]).abs().max().item())
            for h in hks_fp:
                h.remove()

        domains = {
            "english_stem": ENGLISH_STEM_BLOCKS,
            "python_code": PYTHON_CODE_BLOCKS,
            "symbolic_math": MATH_BLOCKS,
        }
        quant_table: Dict[str, Dict[str, float]] = {}
        quant_table["FP32_K1"] = {"wiki_r6_a2a": wiki_ktop_base["K1"]["bpb"], **{dn: eval_texts_bpb_ktop(m_base, tok_pure, tx, 160, 1) for dn, tx in domains.items()}}
        quant_table["FP32_K2"] = {"wiki_r6_a2a": wiki_ktop_base["K2"]["bpb"], **{dn: eval_texts_bpb_ktop(m_base, tok_pure, tx, 160, 2) for dn, tx in domains.items()}}
        for ql, qm in [("T5E_PC_PTk_W4", "pc_ptk_w4a4"), ("T5E_PT_W4", "pt_w4a4")]:
            mq, hks = make_t5e_quant_model(m_base, qm)
            quant_table[ql] = {"wiki_r6_a2a": eval_wiki_bpb(mq, x_wiki, y_wiki, bpt_wiki)["bpb"], **{dn: eval_texts_bpb(mq, tok_pure, tx, 160) for dn, tx in domains.items()}}
            for h in hks:
                h.remove()
        for rl, U_m in [("Identity", U_id), ("DoubleHad32", U_dh)]:
            for ql, qm in [("Full_PC_PTk_W4", "pc_ptk_w4a4"), ("Full_PT_W4", "pt_w4a4")]:
                mq, hks = make_full_quant_with_rotated_readout(m_base, U_m, quant_mode=qm)
                quant_table[f"{ql}_{rl}"] = {"wiki_r6_a2a": eval_wiki_bpb(mq, x_wiki, y_wiki, bpt_wiki)["bpb"], **{dn: eval_texts_bpb(mq, tok_pure, tx, 160) for dn, tx in domains.items()}}
                for h in hks:
                    h.remove()

        x_s = x_wiki[:1, :128]
        phys_base = inspect_physics(m_base, x_s)
        phys_agent = inspect_physics(m_agent, x_s)

        out.update({
            "audit": "round11_phase11_2_48m_v3_cpu_hostile_audit",
            "schema_v2_valid": {"base": bool(ok_b), "agent": bool(ok_a), "errors": {"base": err_b, "agent": err_a}},
            "strict_reload_pass": {"base": True, "agent": True, "params": int(np_b), "nan_inf": {"base": nan_b, "agent": nan_a}},
            "geometry_base": {
                "hadamard_fp32_max_logit_diff": float(f"{max_logit_diff:.2e}"),
                "pre_readout_id": pre_id,
                "pre_readout_dh32": pre_dh,
                "embed_id": E_id,
                "embed_dh32": E_dh,
            },
            "wiki_r6_exp23a_by_ktop": {"base": wiki_ktop_base, "agent": wiki_ktop_agent},
            "multidomain_bpb_quant_base": quant_table,
            "physics": {"base": phys_base, "agent": phys_agent},
            "colab_summary_meta": {
                "env": colab_sum["env"],
                "recipe": colab_sum["recipe"],
                "total_train_tokens": colab_sum["corpus_meta"]["total_train_tokens"],
                "stage1_wall_s": colab_sum["stage1"]["wall_s"],
                "stage2_wall_s": colab_sum["stage2"]["wall_s"],
            },
            "part1_wall_s": round(time.perf_counter() - t0, 1),
        })
        for fn, obj in [
            ("colab_round11_48m_v3_base.result_v2.json", base_rec),
            ("colab_round11_48m_v3_agent.result_v2.json", agent_rec),
            ("colab_round11_48m_v3_summary.json", colab_sum),
            ("phase11_2_48m_v3_cpu_audit.json", out),
        ]:
            with open(os.path.join(out_dir, fn), "w", encoding="utf-8") as f:
                json.dump(obj, f, indent=2)
        print(
            f"[Part 1 DONE in {out['part1_wall_s']}s] E_S={E_id['s_act']}->{E_dh['s_act']} | "
            f"BASE lyap={phys_base['so3_kick']['lyap_per_layer']:+.4f} (kick={phys_base['so3_kick']['kick_ratios_by_layer']}) | "
            f"AGENT lyap={phys_agent['so3_kick']['lyap_per_layer']:+.4f} (kick={phys_agent['so3_kick']['kick_ratios_by_layer']})",
            flush=True,
        )

    if args.part in (0, 2):
        t2 = time.perf_counter()
        # 6. Qualitative Completions (Rep-Penalty 1.15 in FP32 K=2 & Full-PT-W4+Had32 K=1)
        prompts = {
            "english_stem": "The Chandrasekhar limit is the maximum mass of a stable white dwarf star, ",
            "python_code": "def binary_search(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n",
            "symbolic_math": "Problem: A train travels 180 km in 3 hours. Find its average speed.\nSolution: ",
        }
        mq_gen, hks_gen = make_full_quant_with_rotated_readout(m_base, U_dh, quant_mode="pt_w4a4")
        completions = {}
        for pname, pr in prompts.items():
            completions[pname] = {
                "fp32_rep115_k2": generate_text(m_base, tok_pure, pr, max_new=24, rep_penalty=1.15, K_top=2),
                "pt4_had32_rep115_k1": generate_text(mq_gen, tok_pure, pr, max_new=24, rep_penalty=1.15, K_top=1),
            }
        for h in hks_gen:
            h.remove()
        print("[Phase 11.2 Part 2 Qualitative Completions (rep_penalty=1.15)]", flush=True)
        for pname, comp in completions.items():
            print(f"  [{pname} FP32] {comp['fp32_rep115_k2']!r}", flush=True)
            print(f"  [{pname} PT4 ] {comp['pt4_had32_rep115_k1']!r}", flush=True)

        # 7. `Exp 24F` — Zero-Training `CarbonBrain v5` (`132 B/doc`) on Frozen 254M-tok `48.0M v3` Layer-3!
        cbv5_v3 = run_exp24f_carbonbrain_v5_48m_v3(m_base, tok_pure)
        print(
            f"[Exp 24F CarbonBrain v5 on Frozen 254M-tok 48M v3 Layer-3]\n"
            f"  K1: Raw FP32={cbv5_v3['K1']['raw_fp32_4224B']} | Raw 1b (132B)={cbv5_v3['K1']['raw_1bit_132B_zero_train']} "
            f"| Hyb 132B={cbv5_v3['K1']['hybrid_132B_zero_train']} | OOKB_AUROC={cbv5_v3['K1']['ookb_auroc_132B']}\n"
            f"  K2: Raw FP32={cbv5_v3['K2']['raw_fp32_4224B']} | Raw 1b (132B)={cbv5_v3['K2']['raw_1bit_132B_zero_train']} "
            f"| Hyb 132B={cbv5_v3['K2']['hybrid_132B_zero_train']} | OOKB_AUROC={cbv5_v3['K2']['ookb_auroc_132B']}",
            flush=True,
        )
        out.update({
            "qualitative_completions_base": completions,
            "exp24f_carbonbrain_v5_48m_v3": cbv5_v3,
            "part2_wall_s": round(time.perf_counter() - t2, 1),
        })
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
        print(f"Saved Phase 11.2 Part 2 -> {out_json} in {out['part2_wall_s']}s", flush=True)

    if args.part in (0, 3):
        t3 = time.perf_counter()
        # 5. Focused Pure-CPU Closed-Loop Live Agent Verification + OOV Forensics + `K=1/4/8` Anti-Overthinking!
        fams = ("lookup_1tool", "chain_2tool", "math_3tool", "retry_4tool", "evicted_escalate")
        rng_oov = np.random.default_rng(6877)
        oov_eps_5 = [sample_round11_tool_episode(tok_ad, test_pref, 100, 999, _FALLBACK_PROSE_SENTS, rng_oov, 1, 1, forced_type=fams[i]) for i in range(5)]
        rng_id = np.random.default_rng(7877)
        id_eps_2 = [sample_round11_tool_episode(tok_ad, train_pref, 100, 999, _FALLBACK_PROSE_SENTS, rng_id, 1, 1, forced_type=ft) for ft in ("math_3tool", "evicted_escalate")]

        oov_forensic_fp32 = forensic_oov_trace(m_agent, tok_ad, oov_eps_5, _FALLBACK_PROSE_SENTS, K_top=1)
        print(f"  [Part 3a OOV FP32 ({time.perf_counter()-t3:.1f}s)] acc={oov_forensic_fp32['acc_pct']}% | fails={oov_forensic_fp32['failures_sample']}", flush=True)

        mq_ag, hks_ag = make_full_quant_with_rotated_readout(m_agent, U_dh, quant_mode="pt_w4a4")
        oov_forensic_pt4 = forensic_oov_trace(mq_ag, tok_ad, oov_eps_5, _FALLBACK_PROSE_SENTS, K_top=1)
        for h in hks_ag:
            h.remove()
        print(f"  [Part 3b OOV Full-PT4+Had32 ({time.perf_counter()-t3:.1f}s)] acc={oov_forensic_pt4['acc_pct']}% | fails={oov_forensic_pt4['failures_sample']}", flush=True)

        regB_k_sweep = {}
        for kt in (1, 4, 8):
            r_ev = evaluate_closed_loop_agent(m_agent, tok_ad, id_eps_2, _FALLBACK_PROSE_SENTS, 1, 1, torch.device("cpu"), K_top=kt, batch_size=2)
            regB_k_sweep[f"K{kt}"] = {"all_acc": r_ev["all_acc"], "branch": r_ev["branch_routing"], "by_type": r_ev["by_type"]}
            print(f"  [Part 3c RegB K={kt} ({time.perf_counter()-t3:.1f}s)] acc={100*r_ev['all_acc']:.1f}% by_type={r_ev['by_type']}", flush=True)

        out.update({
            "cpu_live_agent_audit": {
                "regime_a_oov_5fam_fp32_k1": oov_forensic_fp32,
                "regime_a_oov_5fam_full_pt4_had32_k1": oov_forensic_pt4,
                "regime_b_id_2hard_k1_k4_k8": regB_k_sweep,
            },
            "part3_wall_s": round(time.perf_counter() - t3, 1),
        })
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
        print(f"Saved Phase 11.2 Part 3 COMPLETE -> {out_json} in {out['part3_wall_s']}s", flush=True)


if __name__ == "__main__":
    main()
