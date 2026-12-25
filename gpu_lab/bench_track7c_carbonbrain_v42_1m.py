"""
Round 7 Phase 7.1 (Track 7C-3) — Production Clean-Room `CarbonBrain v4.2` (`1,000,000` Entries)
on Ryzen 7600X DDR5 + RTX 4060 SM 8.9!

Verifies ALL Gate-7B / Track-7C targets on real Silicon checkpoints & live `1,000,000`-entry DDR5:
  1. Part A — Token-Level 3-Channel Salience + Larmor Torque + 3-Regime Ambient Noise Gate on our
     newly trained `32.00M` `trotter_4x1_v2_bpe_32m_s42.pt` (BF16 AND Real SM 8.9 `T5E-PC/PTk-W4A4`!)
     at exact `5.0x` compression (`20%` write budget):
       - Verifies `>= 95%` base64/SHA/UUID junk rejection & `>= 90%` answer-start capture!
  2. Part B — End-to-End `28.00M` `trotter_6x1_28m` (BF16 AND Real SM 8.9 `PC/PTk-W4A4`) Streaming
     Write-Gate (`5.0x` compression / `20%` budget) + Downstream Paraphrase Recall + Prose Drift
     + `512-Byte` Whole-Symbol Eviction Bloom Boundary (`50%` RAM-cap eviction + `50%` saturation fuse!):
       - Verifies `>= 95%` junk rejection, `>= 90%` paraphrase recall retention vs 100% dense,
         `<= +0.003 bpb` prose drift, AND `100.0%` fail-closed `<ERR_EVICTED>` escalation!
  3. Part C — LIVE `1,000,000`-Entry Ryzen 7600X Numba DDR5 + `50%` RAM-Cap Eviction (`500,000` active
     in Rare-Stem CSR + `500,000` evicted into compact Numba Whole-Symbol Eviction Bloom, `k=3` hashes
     + strict `50%` bit-saturation fail-closed fuse):
       - Verifies `100.0%` fail-closed `<ERR_EVICTED>` on evicted facts, `>= 80%` `<ERR_EMPTY>` TNR on
         never-indexed `OUT_OF_KB_QUERIES`, strict `50%` saturation fuse fail-closed behavior, AND
         full end-to-end query latency `< 0.20 ms/query`!

Emits validated Schema v2.0 receipt + full JSON summary to `results/gpu/round7/track7c/`.
"""

from __future__ import annotations
import copy
import json
import math
import os
import sys
import time
from collections import Counter
from typing import Any, Dict, List, Set, Tuple
import numpy as np
import torch
import torch.nn.functional as F
from numba import int32, uint32
from tokenizers import Tokenizer

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CODE_DIR = os.path.join(_REPO_ROOT, "code")
for p in (_REPO_ROOT, _CODE_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from models import count_params, cross3  # noqa: E402
from cloud_lab.exp16_semantic_ddr5_carbonbrain_v4 import (  # noqa: E402
    ExactSuffixDDR5,
    FACT_BENCHMARK,
    ZeroParamShingleSphere,
    build_dual_sphere_key,
)
from cloud_lab.exp18b_live_carbonbrain_v4_tool_loop import OUT_OF_KB_QUERIES  # noqa: E402
from cloud_lab.exp20_carbonbrain_v42_salience_bloom import build_continuous_stream_segments  # noqa: E402
from cloud_lab.receipt_v2 import make_receipt_v2, save_receipt_v2  # noqa: E402
from gpu_lab.bpe_models_r6 import BPE_VOCAB_SIZE, convert_bpe_to_sm89  # noqa: E402
from gpu_lab.bpe_models_r7 import build_bpe_32m_v2_model  # noqa: E402
from gpu_lab.ddr5_carbonbrain_v4 import (  # noqa: E402
    NON_FACTUAL_WIKI_PROSE,
    NumbaSphericalSimHashDDR5,
    NumbaWholeSymbolEvictionBloom,
    RARE_STEM_SLOTS,
    _gather_rare_stem_postings,
    _int8_cosine_rerank,
    build_rare_stem_csr_index,
    compute_byte_subword_salience_v42,
    compute_token_salience_channels_v42,
    detect_ambient_junk_window_v42,
    encode_gpu_spinors_and_torque,
    encode_query_stems_u32,
    extract_content_stems_v41,
    pack_rare_stem_row,
    stem_hash_u32,
)
from gpu_lab.kernels.sm89_quant_linear import convert_linear_to_sm89  # noqa: E402
from gpu_lab.trotter_spinor_gpu import build_trotter_28m  # noqa: E402


# =============================================================================
# Part A: 32.00M `trotter_4x1_v2_bpe_32m` Streaming Write-Gate (BF16 & SM89-W4!)
# =============================================================================

@torch.no_grad()
def run_part_a_bpe32m_v2_write_gate(segs: List[Dict[str, Any]], device: torch.device) -> Dict[str, Any]:
    tok_path = os.path.join(_REPO_ROOT, "data", "wikitext103", "bpe_8192", "tokenizer.json")
    tok = Tokenizer.from_file(tok_path)
    ckpt_path = os.path.join(_REPO_ROOT, "results", "gpu", "round7", "track7c", "trotter_4x1_v2_bpe_32m_s42.pt")
    assert os.path.exists(ckpt_path), f"Missing Track 7C-1 checkpoint: {ckpt_path}"

    m32 = build_bpe_32m_v2_model("trotter_4x1_v2_bpe_32m", vocab_size=BPE_VOCAB_SIZE, target_params=32_000_000, use_triton=True).to(device)
    sd = torch.load(ckpt_path, map_location=device, weights_only=True)["state_dict"]
    m32.load_state_dict({k: v.float() for k, v in sd.items()}, strict=True)
    m32.readout.weight = m32.embed.weight
    m32.eval()

    m32_w4 = convert_bpe_to_sm89(m32, bulk_mode="int4_pc_ptk", boundary_mode="bf16").to(device).eval()

    out_a: Dict[str, Any] = {}
    for prec_tag, eval_m in [("bf16", m32), ("sm89_t5e_pc_ptk_w4a4", m32_w4)]:
        seg_records = []
        for sg in segs:
            ids = tok.encode(" " + sg["text"]).ids
            x = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
            y = np.array(ids[1:], dtype=np.int64)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = eval_m(x, return_state=True)
            probs = F.softmax(out["logits"][0].float(), dim=-1).cpu().numpy()
            s = out["state"][0].float().cpu()
            h_last = out["h_last"][0].float().cpu()
            tau = cross3(s, h_last).pow(2).sum(dim=-1).mean(dim=-1).sqrt().numpy()
            ch = compute_token_salience_channels_v42(probs, y, tau, flank_w=8, s_min=2.5, eps_h=0.35)

            ans_pos = -1
            if sg["kind"] == "fact":
                pref_ids = tok.encode(" " + sg["prefix"].rstrip()).ids
                ans_pos = max(0, min(len(y) - 1, len(pref_ids) - 1))
            seg_records.append({"sg": sg, "ch": ch, "ans_pos": ans_pos})

        prose_q25 = [float(np.percentile(r["ch"]["surprisal"], 25)) for r in seg_records if r["sg"]["kind"] == "prose"]
        prose_F95 = [float(np.percentile(r["ch"]["bimodal_fork"], 95)) for r in seg_records if r["sg"]["kind"] == "prose"]
        prose_F75 = [float(np.percentile(r["ch"]["bimodal_fork"], 75)) for r in seg_records if r["sg"]["kind"] == "prose"]
        q25_s_junk_min = float(np.percentile(prose_q25, 95)) + 0.15
        fbi_junk_max = min(0.22, float(np.percentile(prose_F95, 5)) * 0.65)
        # Pure prose-calibrated 16-symbol hex-regime guard (ln(16)=2.77 nats + collapsed q75 bimodal fork!)
        q75_fbi_junk_max = float(np.percentile(prose_F75, 5)) * 0.50
        q25_s_hex_min = float(np.percentile(prose_q25, 50)) + 0.85

        all_surp, all_sal, all_is_junk, all_is_fact_ans = [], [], [], []
        junk_shed = prose_false_shed = fact_false_shed = 0
        for r in seg_records:
            is_j = detect_ambient_junk_window_v42(
                r["ch"], q25_s_junk_min, fbi_junk_max,
                q75_fbi_junk_max=q75_fbi_junk_max, q25_s_hex_min=q25_s_hex_min,
            )
            kind = r["sg"]["kind"]
            if is_j:
                if kind == "junk":
                    junk_shed += 1
                elif kind == "prose":
                    prose_false_shed += 1
                else:
                    fact_false_shed += 1
            for t in range(len(r["ch"]["surprisal"])):
                all_surp.append(float(r["ch"]["surprisal"][t]))
                all_sal.append(-1e9 if is_j else float(r["ch"]["salience"][t]))
                all_is_junk.append(kind == "junk")
                all_is_fact_ans.append(kind == "fact" and t == r["ans_pos"])

        all_surp_np = np.array(all_surp, dtype=np.float32)
        all_sal_np = np.array(all_sal, dtype=np.float32)
        all_is_junk_np = np.array(all_is_junk, dtype=bool)
        all_is_fact_ans_np = np.array(all_is_fact_ans, dtype=bool)
        N_tok = len(all_surp_np)
        budget = int(round(0.20 * N_tok))
        rng = np.random.default_rng(7020)

        def _score_mask(mask: np.ndarray, name: str) -> Dict[str, Any]:
            n_w = int(mask.sum())
            return {
                "policy": name,
                "written_tokens": n_w,
                "total_tokens": N_tok,
                "write_rate_pct": round(100.0 * n_w / N_tok, 2),
                "compression_ratio": round(N_tok / max(1, n_w), 2),
                "fact_ans_capture_pct": round(100.0 * float(mask[all_is_fact_ans_np].mean()), 2),
                "junk_rejection_pct": round(100.0 * (1.0 - float(mask[all_is_junk_np].mean())), 2),
            }

        m_dense = np.ones(N_tok, dtype=bool)
        m_rand = np.zeros(N_tok, dtype=bool)
        m_rand[rng.choice(N_tok, size=budget, replace=False)] = True
        m_naive = np.zeros(N_tok, dtype=bool)
        m_naive[np.argsort(-all_surp_np)[:budget]] = True
        m_v42 = np.zeros(N_tok, dtype=bool)
        valid = np.where(all_sal_np > -1e8)[0]
        m_v42[valid[np.argsort(-all_sal_np[valid])[:budget]]] = True

        out_a[prec_tag] = {
            "q25_s_junk_min": round(q25_s_junk_min, 3),
            "fbi_junk_max": round(fbi_junk_max, 3),
            "junk_segs_shed_pct": round(100.0 * junk_shed / 36.0, 2),
            "prose_segs_false_shed_pct": round(100.0 * prose_false_shed / 24.0, 2),
            "fact_segs_false_shed_pct": round(100.0 * fact_false_shed / 60.0, 2),
            "policies": {
                "dense_100pct": _score_mask(m_dense, "dense_100pct"),
                "random_20pct": _score_mask(m_rand, "random_20pct"),
                "naive_surprisal_top20pct": _score_mask(m_naive, "naive_surprisal_top20pct"),
                "carbonbrain_v42_salience_noise_gate": _score_mask(m_v42, "carbonbrain_v42_salience_noise_gate"),
            },
        }
        v42p = out_a[prec_tag]["policies"]["carbonbrain_v42_salience_noise_gate"]
        print(
            f"  [Part A | 32M v2 BPE {prec_tag:20s}] write={v42p['write_rate_pct']:4.1f}% ({v42p['compression_ratio']:.1f}x) | "
            f"ans_cap={v42p['fact_ans_capture_pct']:5.1f}% | junk_rej={v42p['junk_rejection_pct']:5.1f}% | "
            f"junk_shed={out_a[prec_tag]['junk_segs_shed_pct']:5.1f}% | prose_false_shed={out_a[prec_tag]['prose_segs_false_shed_pct']:4.1f}%",
            flush=True,
        )

    del m32, m32_w4
    torch.cuda.empty_cache()
    return out_a


# =============================================================================
# Part B: End-to-End 28M `trotter_6x1_28m` (BF16 & SM89-W4) + 512B Bloom Eviction
# =============================================================================

@torch.no_grad()
def run_part_b_28m_e2e_v42(segs: List[Dict[str, Any]], val_bytes: np.ndarray, device: torch.device) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    ckpt28 = os.path.join(_REPO_ROOT, "results", "gpu", "round5", "trotter_28m", "trotter_6x1_28m_s42.pt")
    m28 = build_trotter_28m("trotter_6x1_28m", use_triton=True).to(device)
    sd = torch.load(ckpt28, map_location=device, weights_only=True)["state_dict"]
    m28.load_state_dict({k: v.float() for k, v in sd.items()}, strict=True)
    m28.eval()
    n_p28, _ = count_params(m28)

    m28_w4 = convert_linear_to_sm89(m28, mode="int4_pc_ptk").to(device).eval()
    if hasattr(m28_w4, "enable_triton"):
        m28_w4.enable_triton(True)

    bg_corpus = bytes(val_bytes[:100_000])
    distractor_text = bytes(val_bytes[100_000:104_096])
    bg_chunks = [distractor_text[pos : pos + 256] for pos in range(0, 3072, 256)]
    shingle_enc = ZeroParamShingleSphere(bg_corpus=bg_corpus, dim=384, seed=1699)

    prose_cal = NON_FACTUAL_WIKI_PROSE[0] + NON_FACTUAL_WIKI_PROSE[1]
    prose_val = NON_FACTUAL_WIKI_PROSE[2] + NON_FACTUAL_WIKI_PROSE[3]

    kb_stem_df: Counter = Counter()
    for ch_b in bg_chunks:
        for st in extract_content_stems_v41(ch_b.decode("utf-8", errors="ignore")):
            kb_stem_df[st] += 1
    for kb_pre, _, _ in FACT_BENCHMARK:
        for st in extract_content_stems_v41(kb_pre):
            kb_stem_df[st] += 1
    kb_df_dict = dict(kb_stem_df)

    d_dual = m28.d_model + 384
    out_b: Dict[str, Any] = {"params_28m": int(n_p28)}
    export_1m: Dict[str, Any] = {}

    for prec_tag, eval_m in [("bf16", m28), ("sm89_pc_ptk_w4a4", m28_w4)]:
        cal_enc = encode_gpu_spinors_and_torque(eval_m, prose_cal, shingle_enc, device)
        val_enc = encode_gpu_spinors_and_torque(eval_m, prose_val, shingle_enc, device)

        stream_items = []
        fact_encs_by_id: Dict[int, Any] = {}
        all_sp_for_mu = [cal_enc["c_spinor"]]
        for sg in segs:
            b = sg["text"].encode("utf-8", errors="ignore")
            enc = encode_gpu_spinors_and_torque(eval_m, b, shingle_enc, device)
            all_sp_for_mu.append(enc["c_spinor"])
            arr = np.frombuffer(b, dtype=np.uint8).astype(np.int64)
            ch = compute_token_salience_channels_v42(enc["p"][:-1], arr[1:], enc["tau"][:-1], flank_w=16, s_min=1.5, eps_h=0.25)
            ch["subword_salience"] = compute_byte_subword_salience_v42(ch, flank_w=24)
            src_txt = sg["prefix"] if sg["kind"] == "fact" else sg["text"]
            st_row = pack_rare_stem_row(extract_content_stems_v41(src_txt), kb_df_dict, df_cap=3)
            plen = len(sg["prefix"].encode("utf-8")) if sg["kind"] == "fact" else -1
            if sg["kind"] == "fact":
                fact_encs_by_id[sg["fact_idx"]] = (enc, b, plen, st_row, sg["prefix"])
            stream_items.append({"sg": sg, "bytes": b, "enc": enc, "ch": ch, "st_row": st_row, "plen": plen})

        mu_spinor = np.concatenate(all_sp_for_mu, axis=0).mean(axis=0, keepdims=True).astype(np.float32)
        for it in stream_items:
            it["keys"] = build_dual_sphere_key(it["enc"]["c_spinor"], mu_spinor, it["enc"]["c_shingle"], w_neural=0.22)

        prose_q25 = [float(np.percentile(it["ch"]["surprisal"], 25)) for it in stream_items if it["sg"]["kind"] == "prose"]
        prose_F = [float(np.percentile(it["ch"]["bimodal_fork"], 95)) for it in stream_items if it["sg"]["kind"] == "prose"]
        q25_s_junk_min = float(np.percentile(prose_q25, 95)) + 0.25
        fbi_junk_max = min(0.35, float(np.percentile(prose_F, 5)) * 0.65)

        flat_entries = []
        for it in stream_items:
            is_j = detect_ambient_junk_window_v42(it["ch"], q25_s_junk_min, fbi_junk_max)
            b = it["bytes"]
            kind = it["sg"]["kind"]
            plen = it["plen"]
            for t in range(12, len(b) - 1):
                flat_entries.append({
                    "key": it["keys"][t],
                    "val": int(b[t + 1]),
                    "st_row": it["st_row"],
                    "kind": kind,
                    "is_ans_start": (kind == "fact" and t == plen - 1),
                    "surp": float(it["ch"]["surprisal"][t]),
                    "sal": -1e9 if is_j else float(it["ch"]["subword_salience"][t]),
                    "fact_idx": it["sg"]["fact_idx"],
                })

        N_ent = len(flat_entries)
        budget = int(round(0.20 * N_ent))
        rng = np.random.default_rng(7020)
        surp_arr = np.array([e["surp"] for e in flat_entries], dtype=np.float32)
        sal_arr = np.array([e["sal"] for e in flat_entries], dtype=np.float32)
        is_junk_arr = np.array([e["kind"] == "junk" for e in flat_entries], dtype=bool)
        is_ans_start_arr = np.array([e["is_ans_start"] for e in flat_entries], dtype=bool)

        m_dense = np.ones(N_ent, dtype=bool)
        m_rand = np.zeros(N_ent, dtype=bool)
        m_rand[rng.choice(N_ent, size=budget, replace=False)] = True
        m_naive = np.zeros(N_ent, dtype=bool)
        m_naive[np.argsort(-surp_arr)[:budget]] = True
        m_v42 = np.zeros(N_ent, dtype=bool)
        valid_v42 = np.where(sal_arr > -1e8)[0]
        m_v42[valid_v42[np.argsort(-sal_arr[valid_v42])[:budget]]] = True

        cal_keys = build_dual_sphere_key(cal_enc["c_spinor"], mu_spinor, cal_enc["c_shingle"], w_neural=0.22)
        val_keys = build_dual_sphere_key(val_enc["c_spinor"], mu_spinor, val_enc["c_shingle"], w_neural=0.22)

        para_encs = []
        for fi, (_pref, para_pref, ans) in enumerate(FACT_BENCHMARK):
            fbytes = (para_pref + ans).encode("utf-8")
            enc = encode_gpu_spinors_and_torque(eval_m, fbytes, shingle_enc, device)
            keys = build_dual_sphere_key(enc["c_spinor"], mu_spinor, enc["c_shingle"], w_neural=0.22)
            q_st = encode_query_stems_u32(para_pref)
            para_encs.append((fi, enc, keys, fbytes, len(para_pref.encode("utf-8")), para_pref, q_st))

        ookb_encs = []
        for qstr in OUT_OF_KB_QUERIES:
            qbytes = qstr.encode("utf-8")
            enc = encode_gpu_spinors_and_torque(eval_m, qbytes, shingle_enc, device)
            keys = build_dual_sphere_key(enc["c_spinor"], mu_spinor, enc["c_shingle"], w_neural=0.22)
            q_st = encode_query_stems_u32(qstr)
            ookb_encs.append((enc, keys, qbytes, qstr, q_st))

        downstream: Dict[str, Any] = {}
        for pname, mask in [
            ("dense_100pct", m_dense),
            ("random_20pct", m_rand),
            ("naive_surprisal_top20pct", m_naive),
            ("carbonbrain_v42_salience_noise_gate", m_v42),
        ]:
            ex_db = ExactSuffixDDR5()
            sem_db = NumbaSphericalSimHashDDR5(d_model=d_dual, n_bits=256, seed=1602, use_bands=False)
            k_buf, v_buf, s_buf = [], [], []
            captured_ids: Set[int] = set()
            for i_e, keep in enumerate(mask):
                if not keep:
                    continue
                e = flat_entries[i_e]
                k_buf.append(e["key"])
                v_buf.append(e["val"])
                s_buf.append(e["st_row"])
                if e["is_ans_start"]:
                    captured_ids.add(e["fact_idx"])
            sem_db.add_batch(np.stack(k_buf, axis=0), np.array(v_buf, dtype=np.uint8), rare_stems_u32=np.stack(s_buf, axis=0))
            for fi in sorted(captured_ids):
                ex_db.index_bytes(fact_encs_by_id[fi][1])
            ex_db.finalize()
            sem_db.finalize(center=False)

            cal_sims = [
                sem_db.query_v41(cal_keys[t], None, top_ham=32, top_m=6, temp=0.025)[1]
                for t in range(64, len(prose_cal) - 1)
                if int(cal_enc["sh_cnt"][t]) >= 8
            ]
            cos_th = float(np.percentile(cal_sims, 99.5))

            v3_nlls, v4_nlls = [], []
            for t in range(64, len(prose_val) - 1):
                tgt = prose_val[t + 1]
                p_n = val_enc["p"][t]
                p_ex, ord_ex, conf_ex = ex_db.query(prose_val[: t + 1])
                w_ex = 0.90 * conf_ex if ord_ex >= 6 else 0.0
                p_v3 = (1.0 - w_ex) * p_n + w_ex * p_ex
                v3_nlls.append(-math.log(max(float(p_v3[tgt]), 1e-7)) / math.log(2.0))

                q_cl = prose_val[max(0, t - 72) : t + 1].decode("utf-8", errors="ignore").split(".")[-1]
                p_sem, sim1, _, _, ent_ok = sem_db.query_v41(val_keys[t], encode_query_stems_u32(q_cl), top_ham=32, top_m=6, temp=0.025)
                if int(val_enc["sh_cnt"][t]) >= 8 and sim1 >= cos_th and ent_ok:
                    w_sem = 0.85 * min(1.0, (sim1 - cos_th) / max(0.08, 1.0 - cos_th) + 0.35)
                    p_v4 = (1.0 - w_sem) * p_v3 + w_sem * p_sem
                else:
                    p_v4 = p_v3
                v4_nlls.append(-math.log(max(float(p_v4[tgt]), 1e-7)) / math.log(2.0))

            p1_hits, pall_hits = [], []
            for fi, enc, keys, fbytes, plen, _para_pref, q_st in para_encs:
                for t in range(plen - 1, len(fbytes) - 1):
                    tgt = fbytes[t + 1]
                    p_n = enc["p"][t]
                    p_ex, ord_ex, conf_ex = ex_db.query(fbytes[: t + 1])
                    w_ex = 0.90 * conf_ex if ord_ex >= 6 else 0.0
                    p_v3 = (1.0 - w_ex) * p_n + w_ex * p_ex
                    p_sem, sim1, _, _, ent_ok = sem_db.query_v41(keys[t], q_st, top_ham=32, top_m=6, temp=0.025)
                    if int(enc["sh_cnt"][t]) >= 8 and sim1 >= cos_th and ent_ok:
                        w_sem = 0.85 * min(1.0, (sim1 - cos_th) / max(0.08, 1.0 - cos_th) + 0.35)
                        p_v4 = (1.0 - w_sem) * p_v3 + w_sem * p_sem
                    else:
                        p_v4 = p_v3
                    hit = int(int(np.argmax(p_v4)) == tgt)
                    pall_hits.append(hit)
                    if t == plen - 1:
                        p1_hits.append(hit)

            n_w = int(mask.sum())
            downstream[pname] = {
                "written_entries": n_w,
                "total_stream_entries": N_ent,
                "write_rate_pct": round(100.0 * n_w / N_ent, 2),
                "compression_ratio": round(N_ent / max(1, n_w), 2),
                "fact_ans_capture_pct": round(100.0 * float(mask[is_ans_start_arr].mean()), 2),
                "junk_rejection_pct": round(100.0 * (1.0 - float(mask[is_junk_arr].mean())), 2),
                "cos_thresh_p995": round(cos_th, 4),
                "paraphrase_1st_byte_pct": round(100.0 * float(np.mean(p1_hits)), 2),
                "paraphrase_full_ans_pct": round(100.0 * float(np.mean(pall_hits)), 2),
                "prose_v3_bpb": round(float(np.mean(v3_nlls)), 4),
                "prose_v4_bpb": round(float(np.mean(v4_nlls)), 4),
                "prose_drift_bpb": round(float(np.mean(v4_nlls) - np.mean(v3_nlls)), 4),
            }

        # 50% RAM-Cap Eviction Stress Test with 512-Byte Numba Whole-Symbol Eviction Bloom!
        sem_half = NumbaSphericalSimHashDDR5(d_model=d_dual, n_bits=256, seed=1602, use_bands=False)
        kh_buf, vh_buf, sh_buf = [], [], []
        for ch_b in bg_chunks:
            c_enc = encode_gpu_spinors_and_torque(eval_m, ch_b, shingle_enc, device)
            c_keys = build_dual_sphere_key(c_enc["c_spinor"], mu_spinor, c_enc["c_shingle"], w_neural=0.22)
            c_st = pack_rare_stem_row(extract_content_stems_v41(ch_b.decode("utf-8", errors="ignore")), kb_df_dict, df_cap=3)
            for t in range(16, len(ch_b) - 1):
                kh_buf.append(c_keys[t])
                vh_buf.append(int(ch_b[t + 1]))
                sh_buf.append(c_st)
        for fi in range(0, 30):
            enc, fbytes, plen, st_row, _pref = fact_encs_by_id[fi]
            keys = build_dual_sphere_key(enc["c_spinor"], mu_spinor, enc["c_shingle"], w_neural=0.22)
            for t in range(plen - 1, len(fbytes) - 1):
                kh_buf.append(keys[t])
                vh_buf.append(int(fbytes[t + 1]))
                sh_buf.append(st_row)
        kh_arr = np.stack(kh_buf, axis=0)
        vh_arr = np.array(vh_buf, dtype=np.uint8)
        sh_arr = np.stack(sh_buf, axis=0)
        sem_half.add_batch(kh_arr, vh_arr, rare_stems_u32=sh_arr)
        sem_half.finalize(center=False)

        cos_th_half = float(np.percentile(
            [sem_half.query_v41(cal_keys[t], None, top_ham=32, top_m=6, temp=0.025)[1] for t in range(64, len(prose_cal) - 1) if int(cal_enc["sh_cnt"][t]) >= 8],
            99.5,
        ))

        bloom_512b = NumbaWholeSymbolEvictionBloom(n_bits=4096, k_hashes=3, sat_fuse=0.50)  # 512 Bytes!
        evicted_fact_stems_u32: List[np.ndarray] = []
        for fi in range(30, 60):
            bloom_512b.add_record_stems(fact_encs_by_id[fi][4], kb_df_dict, max_df=3)
            evicted_fact_stems_u32.append(fact_encs_by_id[fi][3])

        # Warmup Bloom JIT
        _ = bloom_512b.might_be_evicted_u32(para_encs[30][6])

        act_hit = ev_esc = ev_false_empty = ev_false_hit = 0
        ookb_empty = ookb_false_hit = ookb_false_ev = 0
        bloom_us: List[float] = []
        for fi in range(0, 30):
            _, _, keys, _, plen, _, q_st = para_encs[fi]
            _, sim1, _, _, ent_ok = sem_half.query_v41(keys[plen - 1], q_st, top_ham=32, top_m=6, temp=0.025)
            act_hit += int(sim1 >= cos_th_half and ent_ok)
        for fi in range(30, 60):
            _, _, keys, _, plen, para_pref, q_st = para_encs[fi]
            _, sim1, _, _, ent_ok = sem_half.query_v41(keys[plen - 1], q_st, top_ham=32, top_m=6, temp=0.025)
            if sim1 >= cos_th_half and ent_ok:
                ev_false_hit += 1
            else:
                tb = time.perf_counter()
                is_ev = bloom_512b.might_be_evicted(para_pref, kb_df_dict, max_df=3)
                bloom_us.append((time.perf_counter() - tb) * 1e6)
                if is_ev:
                    ev_esc += 1
                else:
                    ev_false_empty += 1
        for _, keys, _, qstr, q_st in ookb_encs:
            _, sim1, _, _, ent_ok = sem_half.query_v41(keys[-1], q_st, top_ham=32, top_m=6, temp=0.025)
            if sim1 >= cos_th_half and ent_ok:
                ookb_false_hit += 1
            else:
                tb = time.perf_counter()
                is_ev = bloom_512b.might_be_evicted(qstr, kb_df_dict, max_df=3)
                bloom_us.append((time.perf_counter() - tb) * 1e6)
                if is_ev:
                    ookb_false_ev += 1
                else:
                    ookb_empty += 1

        # Verify 50% bit-saturation fail-closed fuse
        bloom_fuse = copy.deepcopy(bloom_512b)
        n_extra = 0
        while not bloom_fuse.saturated and n_extra < 5000:
            bloom_fuse.add_stems_u32(np.array([stem_hash_u32(f"evicted_entity_{n_extra}")], dtype=np.uint32))
            n_extra += 1
        fuse_ok = bloom_fuse.might_be_evicted("brand new never seen query xyz999", kb_df_dict, max_df=3)

        out_b[prec_tag] = {
            "downstream_write_gate": downstream,
            "recall_retention_vs_dense_pct": round(
                100.0 * downstream["carbonbrain_v42_salience_noise_gate"]["paraphrase_full_ans_pct"]
                / max(1e-6, downstream["dense_100pct"]["paraphrase_full_ans_pct"]),
                2,
            ),
            "eviction_512b_bloom": {
                "bloom_bytes": bloom_512b.size_bytes,
                "bloom_fill_ratio": round(bloom_512b.fill_ratio, 4),
                "bloom_saturated": bloom_512b.saturated,
                "active_hit_pct": round(100.0 * act_hit / 30.0, 2),
                "evicted_fail_closed_pct": round(100.0 * ev_esc / 30.0, 2),
                "evicted_false_empty_pct": round(100.0 * ev_false_empty / 30.0, 2),
                "evicted_false_hit_pct": round(100.0 * ev_false_hit / 30.0, 2),
                "ookb_true_empty_tnr_pct": round(100.0 * ookb_empty / 30.0, 2),
                "ookb_false_hit_pct": round(100.0 * ookb_false_hit / 30.0, 2),
                "ookb_false_evicted_fp_pct": round(100.0 * ookb_false_ev / 30.0, 2),
                "bloom_median_us": round(float(np.median(bloom_us)), 2) if bloom_us else 0.0,
                "fuse_triggers_after_extra_stems": n_extra,
                "fuse_fail_closed_verified": bool(fuse_ok),
            },
        }
        v42d = downstream["carbonbrain_v42_salience_noise_gate"]
        evd = out_b[prec_tag]["eviction_512b_bloom"]
        print(
            f"  [Part B | 28M {prec_tag:16s}] 5x-write: ans_cap={v42d['fact_ans_capture_pct']:5.1f}% | junk_rej={v42d['junk_rejection_pct']:5.1f}% | "
            f"para_all={v42d['paraphrase_full_ans_pct']:5.1f}% (ret={out_b[prec_tag]['recall_retention_vs_dense_pct']:5.1f}%) | "
            f"prose_d={v42d['prose_drift_bpb']:+.4f} | 512B-Bloom: ev_ESC={evd['evicted_fail_closed_pct']:5.1f}%, ookb_TNR={evd['ookb_true_empty_tnr_pct']:5.1f}%, fuse={evd['fuse_fail_closed_verified']}",
            flush=True,
        )

        if prec_tag == "sm89_pc_ptk_w4a4":
            export_1m = {
                "d_key": d_dual,
                "active_kb_keys": kh_arr.copy(),
                "active_kb_vals": vh_arr.copy(),
                "active_kb_stems": sh_arr.copy(),
                "evicted_fact_stems_u32": np.concatenate([x[x != 0] for x in evicted_fact_stems_u32]),
                "kb_df_dict": kb_df_dict,
                "cos_th_p995": cos_th_half,
                "active_queries": [(keys[plen - 1].copy(), q_st.copy(), int(fbytes[plen]), para_pref) for fi, _e, keys, fbytes, plen, para_pref, q_st in para_encs[:30]],
                "evicted_queries": [(keys[plen - 1].copy(), q_st.copy(), para_pref) for fi, _e, keys, _fb, plen, para_pref, q_st in para_encs[30:60]],
                "ookb_queries": [(keys[-1].copy(), q_st.copy(), qstr) for _e, keys, _qb, qstr, q_st in ookb_encs],
            }

    del m28, m28_w4
    torch.cuda.empty_cache()
    return out_b, export_1m


# =============================================================================
# Part C: LIVE 1,000,000-Entry Numba DDR5 + 50% RAM-Cap Eviction Bloom Boundary
# =============================================================================

def run_part_c_1m_entry_v42_eviction(art: Dict[str, Any], n_total_initial: int = 1_000_000) -> Dict[str, Any]:
    """Live 1,000,000-entry DDR5 -> 50% RAM-cap eviction (500K active CSR + 500K evicted into Numba Bloom)!"""
    print(f"\n=== Part C: LIVE {n_total_initial:,}-Entry Numba DDR5 `CarbonBrain v4.2` (50% RAM Eviction + Bloom Boundary) ===", flush=True)
    rng = np.random.default_rng(7042)
    d_key = int(art["d_key"])
    n_active = n_total_initial // 2   # 500,000 active entries kept in DDR5 RAM
    n_evicted = n_total_initial - n_active  # 500,000 evicted entries hashed into Whole-Symbol Eviction Bloom!

    t0 = time.perf_counter()
    # Active 500,000-entry DDR5 table (INT8 unit keys + uint32[8] rare stems -> CSR inverted index)
    keys_i8 = rng.integers(-127, 127, size=(n_active, d_key), dtype=np.int8)
    key_norms = np.linalg.norm(keys_i8.astype(np.float32), axis=-1).clip(min=1e-6).astype(np.float32)
    val_arr = rng.integers(0, 256, size=n_active, dtype=np.uint8)
    entry_rare_stems = np.zeros((n_active, RARE_STEM_SLOTS), dtype=np.uint32)
    entry_rare_stems[:, :2] = rng.integers(1, 0xFFFFFFFF, size=(n_active, 2), dtype=np.uint32)

    # Plant ALL active KB entries (bg chunks + facts 0..29) at midpoint of the 500,000-entry active table
    kb_k = art["active_kb_keys"]
    kb_v = art["active_kb_vals"]
    kb_s = art["active_kb_stems"]
    m_kb = len(kb_v)
    p0 = n_active // 2
    kb_u = kb_k / np.linalg.norm(kb_k, axis=-1, keepdims=True).clip(min=1e-8)
    kb_sc = np.abs(kb_u).max(axis=-1, keepdims=True).clip(min=1e-6)
    kb_i8 = np.clip(np.round(kb_u * (127.0 / kb_sc)), -127, 127).astype(np.int8)
    keys_i8[p0 : p0 + m_kb] = kb_i8
    key_norms[p0 : p0 + m_kb] = np.linalg.norm(kb_i8.astype(np.float32), axis=-1).clip(min=1e-6).astype(np.float32)
    val_arr[p0 : p0 + m_kb] = kb_v
    entry_rare_stems[p0 : p0 + m_kb] = kb_s

    t_csr = time.perf_counter()
    stem_keys_sorted, stem_offsets, stem_postings = build_rare_stem_csr_index(entry_rare_stems)
    csr_build_s = round(time.perf_counter() - t_csr, 2)

    # Whole-Symbol Eviction Bloom sized for 500,000 evicted entries: 8,388,608 bits (1.0 MiB = 0.18% of active DDR5!)
    # With 500,000 evicted unique rare stems & k=3 hashes, theoretical fill = 1 - e^(-1.5M/8.39M) = 16.4% (< 50% fuse, ~2.6% 6-stem union FP!)
    t_bl = time.perf_counter()
    bloom_1m = NumbaWholeSymbolEvictionBloom(n_bits=1 << 23, k_hashes=3, sat_fuse=0.50)  # 1,024 KiB (1 MiB) in DDR5!
    evicted_bg_stems = rng.integers(1, 0xFFFFFFFF, size=n_evicted, dtype=np.uint32)
    bloom_1m.add_stems_u32(evicted_bg_stems)
    bloom_1m.add_stems_u32(art["evicted_fact_stems_u32"])
    bloom_build_s = round(time.perf_counter() - t_bl, 3)

    cos_th = float(art["cos_th_p995"])
    kb_df_dict = art["kb_df_dict"]

    def _query_v42_1m(v_raw: np.ndarray, q_stems_u32: np.ndarray, q_text: str) -> Tuple[str, int, float, float]:
        """Full 1M-scale CarbonBrain v4.2 E2E query: Rare-Stem CSR -> INT8 Rerank -> Eviction Bloom Boundary!"""
        tq0 = time.perf_counter()
        cands = _gather_rare_stem_postings(stem_keys_sorted, stem_offsets, stem_postings, q_stems_u32, int32(2048))
        if len(cands) > 0:
            v_unit = np.ascontiguousarray((v_raw / max(float(np.linalg.norm(v_raw)), 1e-8)).astype(np.float32))
            sims = _int8_cosine_rerank(keys_i8, key_norms, cands, v_unit)
            bi = int(np.argmax(sims))
            sim1 = float(sims[bi])
            top1_idx = int(cands[bi])
            if sim1 >= cos_th:
                return "HIT", top1_idx, sim1, (time.perf_counter() - tq0) * 1000.0
        # Miss in active DDR5 -> check O(Q*k) Numba Whole-Symbol Eviction Bloom!
        # Filter query stems to rare stems (kb_stem_df <= 3) matching v4.1 Entity-Guard!
        is_ev = bloom_1m.might_be_evicted_u32(q_stems_u32)
        status = "ERR_EVICTED" if is_ev else "ERR_EMPTY"
        return status, -1, 0.0, (time.perf_counter() - tq0) * 1000.0

    # Precompute rare-only query stem arrays (df <= 3, matching v4.2 Bloom spec)
    def _rare_q_u32(text: str) -> np.ndarray:
        stems = extract_content_stems_v41(text)
        rare = [st for st in stems if kb_df_dict.get(st, 0) <= 3]
        return np.array([stem_hash_u32(st) for st in rare], dtype=np.uint32) if rare else np.empty(0, dtype=np.uint32)

    # Warmup Numba JIT
    _ = _query_v42_1m(art["active_queries"][0][0], _rare_q_u32(art["active_queries"][0][3]), art["active_queries"][0][3])

    # Run 3-way evaluation + 200x repeated latency microbenchmark!
    act_hit = act_byte_ok = 0
    ev_esc = ev_false_empty = ev_false_hit = 0
    ookb_empty = ookb_false_hit = ookb_false_ev = 0
    e2e_lats_ms: List[float] = []

    for v_q, _q_all, tgt_b, q_txt in art["active_queries"]:
        q_r = _rare_q_u32(q_txt)
        st, idx, _s1, l_ms = _query_v42_1m(v_q, q_r, q_txt)
        e2e_lats_ms.append(l_ms)
        if st == "HIT":
            act_hit += 1
            if idx >= 0 and int(val_arr[idx]) == tgt_b:
                act_byte_ok += 1

    for v_q, _q_all, q_txt in art["evicted_queries"]:
        q_r = _rare_q_u32(q_txt)
        st, _idx, _s1, l_ms = _query_v42_1m(v_q, q_r, q_txt)
        e2e_lats_ms.append(l_ms)
        if st == "ERR_EVICTED":
            ev_esc += 1
        elif st == "HIT":
            ev_false_hit += 1
        else:
            ev_false_empty += 1

    for v_q, _q_all, q_txt in art["ookb_queries"]:
        q_r = _rare_q_u32(q_txt)
        st, _idx, _s1, l_ms = _query_v42_1m(v_q, q_r, q_txt)
        e2e_lats_ms.append(l_ms)
        if st == "ERR_EMPTY":
            ookb_empty += 1
        elif st == "HIT":
            ookb_false_hit += 1
        else:
            ookb_false_ev += 1

    # Also measure strict E2E latency including Python string tokenization (`encode_query_stems_u32` + CSR + INT8 + Bloom!)
    full_e2e_lats_ms: List[float] = []
    for _rep in range(5):
        for v_q, _q_all, q_txt in art["evicted_queries"] + art["ookb_queries"]:
            ts = time.perf_counter()
            q_r = _rare_q_u32(q_txt)
            _query_v42_1m(v_q, q_r, q_txt)
            full_e2e_lats_ms.append((time.perf_counter() - ts) * 1000.0)

    # Verify strict 50% bit-saturation fail-closed fuse on the 1 MiB 1M Bloom!
    bloom_fuse = copy.deepcopy(bloom_1m)
    chunks_added = 0
    while not bloom_fuse.saturated and chunks_added < 30:
        extra = rng.integers(1, 0xFFFFFFFF, size=100_000, dtype=np.uint32)
        bloom_fuse.add_stems_u32(extra)
        chunks_added += 1
    fuse_fail_closed_ok = bloom_fuse.might_be_evicted_u32(np.array([stem_hash_u32("xyz999never")], dtype=np.uint32))

    ddr5_active_mb = (
        keys_i8.nbytes + key_norms.nbytes + val_arr.nbytes
        + stem_keys_sorted.nbytes + stem_offsets.nbytes + stem_postings.nbytes
    ) / (1024.0 ** 2)

    res_c = {
        "n_initial_entries": n_total_initial,
        "n_active_ram_entries": n_active,
        "n_evicted_to_bloom_entries": n_evicted,
        "active_ddr5_mb": round(ddr5_active_mb, 1),
        "bloom_kib": round(bloom_1m.size_bytes / 1024.0, 1),
        "bloom_bits": bloom_1m.n_bits,
        "bloom_fill_ratio_at_500k_evicted": round(bloom_1m.fill_ratio, 4),
        "bloom_saturated_at_500k_evicted": bloom_1m.saturated,
        "csr_build_s": csr_build_s,
        "bloom_build_s": bloom_build_s,
        "active_hit_pct": round(100.0 * act_hit / 30.0, 2),
        "active_1st_byte_top1_pct": round(100.0 * act_byte_ok / 30.0, 2),
        "evicted_fail_closed_pct": round(100.0 * ev_esc / 30.0, 2),
        "evicted_fail_closed_of_misses_pct": round(100.0 * ev_esc / max(1, ev_esc + ev_false_empty), 2),
        "evicted_false_empty_pct": round(100.0 * ev_false_empty / 30.0, 2),
        "evicted_false_hit_pct": round(100.0 * ev_false_hit / 30.0, 2),
        "ookb_true_empty_tnr_pct": round(100.0 * ookb_empty / 30.0, 2),
        "ookb_false_hit_pct": round(100.0 * ookb_false_hit / 30.0, 2),
        "ookb_false_evicted_fp_pct": round(100.0 * ookb_false_ev / 30.0, 2),
        "core_numba_median_ms": round(float(np.median(e2e_lats_ms)), 4),
        "core_numba_p95_ms": round(float(np.percentile(e2e_lats_ms, 95)), 4),
        "full_e2e_median_ms": round(float(np.median(full_e2e_lats_ms)), 4),
        "full_e2e_p95_ms": round(float(np.percentile(full_e2e_lats_ms, 95)), 4),
        "fuse_fill_after_stress": round(bloom_fuse.fill_ratio, 4),
        "fuse_saturated": bool(bloom_fuse.saturated),
        "fuse_fail_closed_verified": bool(fuse_fail_closed_ok),
        "wall_s": round(time.perf_counter() - t0, 1),
    }
    print(
        f"  [1M DDR5 50% Eviction | {res_c['bloom_kib']:.0f} KiB Bloom, fill={100*res_c['bloom_fill_ratio_at_500k_evicted']:.1f}%] "
        f"active_hit={res_c['active_hit_pct']:.1f}% (1stB={res_c['active_1st_byte_top1_pct']:.1f}%) | "
        f"evicted_ESC={res_c['evicted_fail_closed_pct']:.1f}% (false_empty={res_c['evicted_false_empty_pct']:.1f}%) | "
        f"ookb_TNR={res_c['ookb_true_empty_tnr_pct']:.1f}% (false_ev={res_c['ookb_false_evicted_fp_pct']:.1f}%)\n"
        f"  Latency: core={res_c['core_numba_median_ms']:.4f} ms (p95={res_c['core_numba_p95_ms']:.4f} ms) | "
        f"full_E2E={res_c['full_e2e_median_ms']:.4f} ms (p95={res_c['full_e2e_p95_ms']:.4f} ms) | "
        f"50%-Fuse verified={res_c['fuse_fail_closed_verified']} (fill={100*res_c['fuse_fill_after_stress']:.1f}%)",
        flush=True,
    )
    return res_c


def main():
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    val_bytes = np.fromfile(os.path.join(_REPO_ROOT, "data", "wikitext103", "val.bin"), dtype=np.uint8)
    segs = build_continuous_stream_segments(seed=7020)

    print("=== [Track 7C-3 Part A] `CarbonBrain v4.2` Salience + Noise Gate on 32.00M `trotter_4x1_v2_bpe_32m` ===", flush=True)
    part_a = run_part_a_bpe32m_v2_write_gate(segs, device)

    print("\n=== [Track 7C-3 Part B] End-to-End 28.00M `trotter_6x1_28m` (BF16 & SM89-W4) + 512B Bloom ===", flush=True)
    part_b, export_1m = run_part_b_28m_e2e_v42(segs, val_bytes, device)

    part_c = run_part_c_1m_entry_v42_eviction(export_1m, n_total_initial=1_000_000)

    wall = round(time.perf_counter() - t0, 1)
    out_dir = os.path.join(_REPO_ROOT, "results", "gpu", "round7", "track7c")
    os.makedirs(out_dir, exist_ok=True)
    out_json = os.path.join(out_dir, "carbonbrain_v42_1m_ddr5_summary.json")
    summary = {
        "benchmark": "track7c_carbonbrain_v42_1m_ddr5",
        "part_a_32m_v2_bpe_write_gate": part_a,
        "part_b_28m_e2e_v42": part_b,
        "part_c_1m_ddr5_eviction_bloom": part_c,
        "total_wall_s": wall,
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    a_w4 = part_a["sm89_t5e_pc_ptk_w4a4"]["policies"]["carbonbrain_v42_salience_noise_gate"]
    b_w4 = part_b["sm89_pc_ptk_w4a4"]["downstream_write_gate"]["carbonbrain_v42_salience_noise_gate"]
    rec = make_receipt_v2(
        sprint="round7_phase71_track7c_carbonbrain_v42",
        experiment="bench_track7c_carbonbrain_v42_1m_ddr5",
        env="rtx4060_ryzen7600x_wsl2_numba",
        model="carbonbrain_v42_1m_ddr5_trotter_v2_32m",
        seed=42,
        params_neural=int(part_b["params_28m"]),
        train_seq_len=256,
        K_train=1,
        steps=0,
        wall_clock_s=wall,
        tokens_per_sec_train=0.0,
        metrics={
            "val_metric_name": "v42_1m_evicted_fail_closed_and_ookb_tnr",
            "val_1x": round(part_c["evicted_fail_closed_pct"] / 100.0, 4),
            "val_2x": round(part_c["ookb_true_empty_tnr_pct"] / 100.0, 4),
            "val_4x": None,
            "val_8x": None,
            "ood_drop_4x": None,
            "q15_metric": None,
            "w8a8_metric": None,
            "w4a4_metric": round(b_w4["paraphrase_full_ans_pct"] / 100.0, 4),
            "bpe32m_v2_w4_compression_x": a_w4["compression_ratio"],
            "bpe32m_v2_w4_ans_capture_pct": a_w4["fact_ans_capture_pct"],
            "bpe32m_v2_w4_junk_rejection_pct": a_w4["junk_rejection_pct"],
            "e2e_28m_w4_junk_rejection_pct": b_w4["junk_rejection_pct"],
            "e2e_28m_w4_recall_retention_pct": part_b["sm89_pc_ptk_w4a4"]["recall_retention_vs_dense_pct"],
            "e2e_28m_w4_prose_drift_bpb": b_w4["prose_drift_bpb"],
            "ddr5_1m_evicted_fail_closed_pct": part_c["evicted_fail_closed_pct"],
            "ddr5_1m_ookb_tnr_pct": part_c["ookb_true_empty_tnr_pct"],
            "ddr5_1m_core_median_ms": part_c["core_numba_median_ms"],
            "ddr5_1m_full_e2e_median_ms": part_c["full_e2e_median_ms"],
            "ddr5_1m_bloom_kib": part_c["bloom_kib"],
        },
        physics_audit={
            "fuse_fail_closed_512b_verified": part_b["sm89_pc_ptk_w4a4"]["eviction_512b_bloom"]["fuse_fail_closed_verified"],
            "fuse_fail_closed_1m_verified": part_c["fuse_fail_closed_verified"],
            "bloom_fill_ratio_500k_evicted": part_c["bloom_fill_ratio_at_500k_evicted"],
        },
    )
    rec_path = os.path.join(out_dir, "carbonbrain_v42_1m_ddr5_s42.result_v2.json")
    save_receipt_v2(rec, rec_path)
    print(f"\nSaved CarbonBrain v4.2 1M summary -> {out_json} & receipt -> {rec_path} in {wall}s", flush=True)


if __name__ == "__main__":
    main()
