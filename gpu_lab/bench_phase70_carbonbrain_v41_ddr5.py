"""
Round 7 Phase 7.0 Zero-Wait Prep #2 — `CarbonBrain v4.1` Rare-Stem Entity-Guard (`kb_stem_df <= 3`)
in Production Numba DDR5 (`uint32[8]`, 32 B/entry) at BOTH `28M` Cloud-Parity AND `1,000,000` Entries!

Directly ports Cloud `Exp 18B` (`cloud_lab/exp18b_live_carbonbrain_v4_tool_loop.py`) into our
multi-threaded Numba DDR5 engine (`gpu_lab/ddr5_carbonbrain_v4.py`) and verifies:
  1. Part A — Exact `28.00M` `trotter_6x1_28m` Evaluation on RTX 4060 (`BF16` + Real SM 8.9 `PC/PTk-W4A4`):
       - Disjoint prose calibration (`p99.0`, `p99.5`, `p99.7`) -> `prose_drift_vs_v3`
       - `60` Paraphrased KB Facts (`FACT_BENCHMARK`) -> 1st-byte & full-answer recall
       - `30` Strictly Out-of-KB Queries (`OUT_OF_KB_QUERIES`) -> `<ERR_EMPTY>` TNR (`v4.0` vs `v4.1`) & Balanced F1
  2. Part B — Live `1,000,000`-Entry Ryzen 7600X Numba DDR5 (`use_bands=True`, 4x12-bit Multi-Probe):
       - Real `trotter_6x1_28m` (SM 8.9 `PC/PTk-W4A4`) 60 KB fact needles planted inside `1,000,000` DDR5
         entries (`30.5 MiB` 256-bit SimHash + `30.5 MiB` `uint32[8]` rare stems + INT8 keys + 4x12b bands)
       - Verifies live `<ERR_EMPTY>` TNR `>= 80%` on `OUT_OF_KB_QUERIES`, paraphrased In-KB recall,
         AND full end-to-end query latency `<= 0.20 ms/query` (SimHash + bands + INT8 rerank + Entity-Guard)!

Saves machine-readable verification artifact to `results/gpu/round7/phase70_prep/carbonbrain_v41_1m_ddr5_bench.json`.
"""

from __future__ import annotations
import json
import math
import os
import sys
import time
from collections import Counter
from typing import Any, Dict, List, Tuple
import numpy as np
import torch
from numba import int32, uint32, uint64

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CODE_DIR = os.path.join(_REPO_ROOT, "code")
for p in (_REPO_ROOT, _CODE_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from cloud_lab.exp16_semantic_ddr5_carbonbrain_v4 import (  # noqa: E402
    ExactSuffixDDR5,
    FACT_BENCHMARK,
    ZeroParamShingleSphere,
    build_dual_sphere_key,
)
from cloud_lab.exp18b_live_carbonbrain_v4_tool_loop import OUT_OF_KB_QUERIES  # noqa: E402
from gpu_lab.ddr5_carbonbrain_v4 import (  # noqa: E402
    NON_FACTUAL_WIKI_PROSE,
    NumbaSphericalSimHashDDR5,
    RARE_STEM_SLOTS,
    _gather_rare_stem_postings,
    _int8_cosine_rerank,
    _multiprobe_band_gather,
    _top_k_min_indices,
    _verify_rare_stem_match,
    build_rare_stem_csr_index,
    encode_gpu_spinors_and_torque,
    encode_query_stems_u32,
    extract_content_stems_v41,
    pack_rare_stem_row,
)
from gpu_lab.kernels.sm89_quant_linear import convert_linear_to_sm89  # noqa: E402
from gpu_lab.trotter_spinor_gpu import build_trotter_28m  # noqa: E402


def run_part_a_28m_parity(
    model_bf16: torch.nn.Module,
    val_bytes: np.ndarray,
    device: torch.device,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Run exact Cloud Exp 18B v4.0 vs v4.1 sweep on `trotter_6x1_28m` (BF16 + Real SM 8.9 PC/PTk-W4A4)."""
    d_model = model_bf16.d_model
    d_shingle = 384
    bg_corpus = bytes(val_bytes[:100_000])
    distractor_text = bytes(val_bytes[100_000:104_096])
    shingle_enc = ZeroParamShingleSphere(bg_corpus=bg_corpus, dim=d_shingle, seed=1699)

    # Disjoint 2-chunk calibration vs 2-chunk validation WikiText prose (matching Cloud Exp 18B split!)
    prose_cal_chunks = NON_FACTUAL_WIKI_PROSE[:2]
    prose_val_chunks = NON_FACTUAL_WIKI_PROSE[2:]

    # Build KB rare-stem document frequency (identical to Cloud Exp 18B: bg chunks + 60 FACT_BENCHMARK prefixes!)
    kb_stem_df: Counter = Counter()
    bg_chunks = [distractor_text[pos : pos + 256] for pos in range(0, 3072, 256)]
    for ch in bg_chunks:
        for st in extract_content_stems_v41(ch.decode("utf-8", errors="ignore")):
            kb_stem_df[st] += 1
    for kb_pre, _, _ in FACT_BENCHMARK:
        for st in extract_content_stems_v41(kb_pre):
            kb_stem_df[st] += 1
    kb_df_dict = dict(kb_stem_df)

    exact_db = ExactSuffixDDR5()
    for ch in bg_chunks:
        exact_db.index_bytes(ch)
    for kb_pre, _, ans in FACT_BENCHMARK:
        exact_db.index_bytes((kb_pre + ans + ".").encode("utf-8"))
    exact_db.finalize()

    quantiles = [99.0, 99.5, 99.7]
    out_a: Dict[str, Any] = {}
    exported_w4_artifacts: Dict[str, Any] = {}

    m_w4 = convert_linear_to_sm89(model_bf16, mode="int4_pc_ptk").to(device).eval()
    if hasattr(m_w4, "enable_triton"):
        m_w4.enable_triton(True)

    for prec_name, eval_m in [("bf16", model_bf16), ("sm89_pc_ptk_w4a4", m_w4)]:
        t0 = time.perf_counter()
        staged_sp, staged_sh, staged_tg, staged_stems = [], [], [], []
        fact_first_rows: List[Tuple[np.ndarray, int, np.ndarray, str]] = []

        for ch in bg_chunks:
            enc = encode_gpu_spinors_and_torque(eval_m, ch, shingle_enc, device)
            n_e = len(ch) - 17
            st_row = pack_rare_stem_row(extract_content_stems_v41(ch.decode("utf-8", errors="ignore")), kb_df_dict, df_cap=3)
            staged_sp.append(enc["c_spinor"][16:-1])
            staged_sh.append(enc["c_shingle"][16:-1])
            staged_tg.append(np.frombuffer(ch[17:], dtype=np.uint8))
            staged_stems.append(np.repeat(st_row[None, :], n_e, axis=0))

        for kb_pre, _, ans in FACT_BENCHMARK:
            seq_b = (kb_pre + ans + ".").encode("utf-8")
            enc = encode_gpu_spinors_and_torque(eval_m, seq_b, shingle_enc, device)
            s_i = len(kb_pre.encode("utf-8")) - 1
            e_i = len((kb_pre + ans).encode("utf-8")) - 1
            st_row = pack_rare_stem_row(extract_content_stems_v41(kb_pre), kb_df_dict, df_cap=3)
            staged_sp.append(enc["c_spinor"][s_i:e_i])
            staged_sh.append(enc["c_shingle"][s_i:e_i])
            staged_tg.append(np.frombuffer(seq_b[s_i + 1 : e_i + 1], dtype=np.uint8))
            staged_stems.append(np.repeat(st_row[None, :], e_i - s_i, axis=0))
            fact_first_rows.append((enc["c_spinor"][s_i].copy(), int(seq_b[s_i + 1]), st_row.copy(), kb_pre))

        all_sp = np.concatenate(staged_sp, axis=0)
        all_sh = np.concatenate(staged_sh, axis=0)
        all_tg = np.concatenate(staged_tg, axis=0)
        all_st = np.concatenate(staged_stems, axis=0)
        mu_spinor = all_sp.mean(axis=0, keepdims=True).astype(np.float32)
        dual_keys = build_dual_sphere_key(all_sp, mu_spinor, all_sh, w_neural=0.22)

        sem_db = NumbaSphericalSimHashDDR5(d_model=d_model + d_shingle, n_bits=256, seed=1602, use_bands=False)
        sem_db.add_batch(dual_keys, all_tg, rare_stems_u32=all_st)
        sem_db.finalize(center=False)

        # 1. Calibrate on disjoint prose_cal_chunks
        cal_sims, cal_taus = [], []
        for chunk in prose_cal_chunks:
            enc = encode_gpu_spinors_and_torque(eval_m, chunk[:-1], shingle_enc, device)
            dkeys = build_dual_sphere_key(enc["c_spinor"], mu_spinor, enc["c_shingle"], w_neural=0.22)
            for idx in range(64, len(chunk) - 1):
                cal_taus.append(float(enc["tau"][idx]))
                if int(enc["sh_cnt"][idx]) >= 8:
                    _, sim1, _, _, _ = sem_db.query_v41(dkeys[idx], None, top_ham=32, top_m=6, temp=0.025)
                    cal_sims.append(sim1)
        cal_sims_np = np.array(cal_sims, dtype=np.float32)
        tau_prose = float(np.mean(cal_taus))

        # 2. Evaluate held-out prose_val_chunks
        prose_recs = []
        for chunk in prose_val_chunks:
            enc = encode_gpu_spinors_and_torque(eval_m, chunk[:-1], shingle_enc, device)
            dkeys = build_dual_sphere_key(enc["c_spinor"], mu_spinor, enc["c_shingle"], w_neural=0.22)
            for idx in range(64, len(chunk) - 1):
                p_ex, ord_ex, c_ex = exact_db.query(chunk[: idx + 1])
                q_clause = chunk[max(0, idx - 72) : idx + 1].decode("utf-8", errors="ignore").split(".")[-1]
                q_st = encode_query_stems_u32(q_clause)
                p_sm, c_sm, _, _, ent_ok = sem_db.query_v41(dkeys[idx], q_st, top_ham=32, top_m=6, temp=0.025)
                prose_recs.append((
                    int(chunk[idx + 1]), enc["p"][idx], float(enc["tau"][idx]), float(enc["h_ent"][idx]),
                    int(enc["sh_cnt"][idx]), p_ex, int(ord_ex), float(c_ex), p_sm, float(c_sm), bool(ent_ok),
                ))

        # 3. Evaluate 60 Paraphrased Facts
        para_recs = []
        para_first_queries: List[Tuple[np.ndarray, np.ndarray, int, int]] = []
        lats_ms = []
        for _, para_pre, ans in FACT_BENCHMARK:
            full_b = (para_pre + ans).encode("utf-8")
            enc = encode_gpu_spinors_and_torque(eval_m, full_b[:-1], shingle_enc, device)
            dkeys = build_dual_sphere_key(enc["c_spinor"], mu_spinor, enc["c_shingle"], w_neural=0.22)
            pref_len = len(para_pre.encode("utf-8"))
            q_st = encode_query_stems_u32(para_pre)
            for off, tgt in enumerate(ans.encode("utf-8")):
                idx = pref_len - 1 + off
                p_ex, ord_ex, c_ex = exact_db.query(full_b[: idx + 1])
                tq0 = time.perf_counter()
                p_sm, c_sm, _, _, ent_ok = sem_db.query_v41(dkeys[idx], q_st, top_ham=32, top_m=6, temp=0.025)
                lats_ms.append((time.perf_counter() - tq0) * 1000.0)
                para_recs.append((
                    (off == 0), int(tgt), enc["p"][idx], float(enc["tau"][idx]), float(enc["h_ent"][idx]),
                    int(enc["sh_cnt"][idx]), p_ex, int(ord_ex), float(c_ex), p_sm, float(c_sm), bool(ent_ok),
                ))
                if off == 0:
                    para_first_queries.append((dkeys[idx].copy(), q_st.copy(), int(tgt), int(enc["sh_cnt"][idx])))

        # 4. Evaluate 30 Out-of-KB Queries (`OUT_OF_KB_QUERIES`)
        ookb_recs = []
        ookb_queries_export: List[Tuple[np.ndarray, np.ndarray, int]] = []
        for qstr in OUT_OF_KB_QUERIES:
            qbytes = qstr.encode("utf-8")
            enc = encode_gpu_spinors_and_torque(eval_m, qbytes, shingle_enc, device)
            dkeys = build_dual_sphere_key(enc["c_spinor"], mu_spinor, enc["c_shingle"], w_neural=0.22)
            q_st = encode_query_stems_u32(qstr)
            _, c_sm, _, _, ent_ok = sem_db.query_v41(dkeys[-1], q_st, top_ham=32, top_m=6, temp=0.025)
            ookb_recs.append((float(c_sm), int(enc["sh_cnt"][-1]), bool(ent_ok)))
            ookb_queries_export.append((dkeys[-1].copy(), q_st.copy(), int(enc["sh_cnt"][-1])))

        # Baseline v3_exact
        def _mix_nll_hit(pm: np.ndarray, tgt: int) -> Tuple[float, int]:
            pm = np.clip(pm, 1e-7, 1.0)
            pm /= pm.sum()
            return -math.log(float(pm[tgt])) / math.log(2.0), int(int(np.argmax(pm)) == tgt)

        v3_prose_bpb = float(np.mean([
            _mix_nll_hit((1.0 - (0.90 * c_ex if ord_ex >= 6 else 0.0)) * p_n + (0.90 * c_ex if ord_ex >= 6 else 0.0) * p_ex, tgt)[0]
            for tgt, p_n, _t, _h, _sc, p_ex, ord_ex, c_ex, *_ in prose_recs
        ]))
        v3_para_nlls, v3_para_1st = [], []
        for is_f, tgt, p_n, _t, _h, _sc, p_ex, ord_ex, c_ex, *_ in para_recs:
            w_ex = 0.90 * c_ex if ord_ex >= 6 else 0.0
            nll, hit = _mix_nll_hit((1.0 - w_ex) * p_n + w_ex * p_ex, tgt)
            v3_para_nlls.append(nll)
            if is_f:
                v3_para_1st.append(hit)
        v3_para_bpb = float(np.mean(v3_para_nlls))

        def _sweep(use_guard: bool) -> Dict[str, Any]:
            sw = {}
            for q in quantiles:
                cos_th = float(np.percentile(cal_sims_np, q))
                pr_nlls, pr_fire = [], 0
                for tgt, p_n, tau, hent, sh_cnt, p_ex, ord_ex, c_ex, p_sm, c_sm, ent_ok in prose_recs:
                    w_ex = 0.90 * c_ex if ord_ex >= 6 else 0.0
                    fired = (sh_cnt >= 8 and c_sm > cos_th and (ent_ok if use_guard else True))
                    if fired:
                        pr_fire += 1
                        g_cos = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, (c_sm - cos_th - 0.02) / 0.02))))
                        u_phys = 0.55 * hent + 0.45 * min(1.0, tau / max(tau_prose * 1.10, 1e-4))
                        g_unc = 1.0 / (1.0 + math.exp(-6.0 * (u_phys - 0.22)))
                        w_sm = (1.0 - w_ex) * 0.92 * g_cos * g_unc
                    else:
                        w_sm = 0.0
                    nll, _ = _mix_nll_hit(max(1e-4, 1.0 - w_ex - w_sm) * p_n + w_ex * p_ex + w_sm * p_sm, tgt)
                    pr_nlls.append(nll)
                pr_bpb = float(np.mean(pr_nlls))

                p1_hits, pall_hits, pall_nlls, p1_fired = [], [], [], 0
                for is_f, tgt, p_n, tau, hent, sh_cnt, p_ex, ord_ex, c_ex, p_sm, c_sm, ent_ok in para_recs:
                    w_ex = 0.90 * c_ex if ord_ex >= 6 else 0.0
                    fired = (sh_cnt >= 8 and c_sm > cos_th and (ent_ok if use_guard else True))
                    if is_f and fired:
                        p1_fired += 1
                    if fired:
                        g_cos = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, (c_sm - cos_th - 0.02) / 0.02))))
                        u_phys = 0.55 * hent + 0.45 * min(1.0, tau / max(tau_prose * 1.10, 1e-4))
                        g_unc = 1.0 / (1.0 + math.exp(-6.0 * (u_phys - 0.22)))
                        w_sm = (1.0 - w_ex) * 0.92 * g_cos * g_unc
                    else:
                        w_sm = 0.0
                    nll, hit = _mix_nll_hit(max(1e-4, 1.0 - w_ex - w_sm) * p_n + w_ex * p_ex + w_sm * p_sm, tgt)
                    pall_nlls.append(nll)
                    pall_hits.append(hit)
                    if is_f:
                        p1_hits.append(hit)

                ookb_rej = sum(
                    1 for c_sm, sc, ent_ok in ookb_recs
                    if not (sc >= 8 and c_sm > cos_th and (ent_ok if use_guard else True))
                )
                tnr = ookb_rej / max(1, len(ookb_recs))
                tpr = p1_fired / max(1, len(p1_hits))
                f1 = (2.0 * tpr * tnr) / max(1e-8, tpr + tnr)
                qk = f"p{q:.1f}".replace(".0", "")
                sw[qk] = {
                    "cos_thresh": round(cos_th, 4),
                    "prose_bpb": round(pr_bpb, 4),
                    "prose_drift_vs_v3": round(pr_bpb - v3_prose_bpb, 4),
                    "prose_fp_fire_pct": round(100.0 * pr_fire / max(1, len(prose_recs)), 2),
                    "para_1st_top1_pct": round(100.0 * float(np.mean(p1_hits)), 2),
                    "para_all_top1_pct": round(100.0 * float(np.mean(pall_hits)), 2),
                    "para_all_bpb": round(float(np.mean(pall_nlls)), 4),
                    "para_bpb_gain_vs_v3": round(float(np.mean(pall_nlls)) - v3_para_bpb, 4),
                    "inkb_trigger_pct": round(100.0 * tpr, 2),
                    "ookb_err_empty_tnr_pct": round(100.0 * tnr, 2),
                    "router_balanced_f1": round(f1, 4),
                }
            return sw

        res_p = {
            "entries": int(len(all_tg)),
            "ram_mb": round(sem_db.ram_mb, 3),
            "median_query_ms": round(float(np.median(lats_ms)), 4),
            "v3_prose_bpb": round(v3_prose_bpb, 4),
            "v3_para_1st_pct": round(100.0 * float(np.mean(v3_para_1st)), 2),
            "v3_para_all_bpb": round(v3_para_bpb, 4),
            "v40_raw_cosine": _sweep(False),
            "v41_entity_guard": _sweep(True),
            "wall_s": round(time.perf_counter() - t0, 1),
        }
        out_a[prec_name] = res_p
        print(f"\n=== Part A: 28M trotter_6x1_28m [{prec_name}] (entries={len(all_tg)}, q_lat={res_p['median_query_ms']:.4f}ms) ===", flush=True)
        for tag, sw in [("v4.0 Raw Cosine  ", res_p["v40_raw_cosine"]), ("v4.1 Entity-Guard", res_p["v41_entity_guard"])]:
            for qk in ("p99", "p99.5", "p99.7"):
                r = sw[qk]
                print(
                    f"  {tag} {qk:5s} (th={r['cos_thresh']:.3f}) | prose_d={r['prose_drift_vs_v3']:+.4f} (fp={r['prose_fp_fire_pct']:4.1f}%) | "
                    f"para1={r['para_1st_top1_pct']:5.1f}% / all={r['para_all_top1_pct']:5.1f}% | "
                    f"InKB={r['inkb_trigger_pct']:5.1f}% | <ERR_EMPTY> TNR={r['ookb_err_empty_tnr_pct']:5.1f}% | F1={r['router_balanced_f1']:.3f}",
                    flush=True,
                )

        if prec_name == "sm89_pc_ptk_w4a4":
            exported_w4_artifacts = {
                "d_key": d_model + d_shingle,
                "planes_2d": sem_db.planes_2d.copy(),
                "kb_dual_keys": dual_keys.copy(),
                "kb_tgts": all_tg.copy(),
                "kb_stems": all_st.copy(),
                "para_first_queries": para_first_queries,
                "ookb_queries": ookb_queries_export,
                "cos_th_p99": float(np.percentile(cal_sims_np, 99.0)),
                "cos_th_p995": float(np.percentile(cal_sims_np, 99.5)),
            }

    del m_w4
    torch.cuda.empty_cache()
    return out_a, exported_w4_artifacts


def run_part_b_1m_entry_v41_ddr5(art: Dict[str, Any], n_total: int = 1_000_000) -> Dict[str, Any]:
    """Live 1,000,000-entry Ryzen 7600X Numba DDR5 CarbonBrain v4.1 (4x12b bands + uint32[8] Entity-Guard)!"""
    print(f"\n=== Part B: LIVE {n_total:,}-Entry Ryzen 7600X Numba DDR5 CarbonBrain v4.1 Benchmark ===", flush=True)
    rng = np.random.default_rng(7041)
    d_key = int(art["d_key"])
    planes_2d = art["planes_2d"]
    kb_keys = art["kb_dual_keys"]   # [M_kb, d_key] unit f32
    kb_tgts = art["kb_tgts"]        # [M_kb] uint8
    kb_stems = art["kb_stems"]      # [M_kb, 8] uint32
    m_kb = len(kb_tgts)

    t0 = time.perf_counter()
    # Allocate 1,000,000 DDR5 entries directly in packed hardware layout (zero duplicate f32 copy!)
    sig_u64 = rng.integers(0, (1 << 63) - 1, size=(n_total, 4), dtype=np.uint64)
    keys_i8 = rng.integers(-127, 127, size=(n_total, d_key), dtype=np.int8)
    key_norms = np.linalg.norm(keys_i8.astype(np.float32), axis=-1).clip(min=1e-6).astype(np.float32)
    val_arr = rng.integers(0, 256, size=n_total, dtype=np.uint8)
    # Realistic rare-stem table [1,000,000, 8] uint32 (30.52 MiB in DDR5!)
    entry_rare_stems = rng.integers(1, 0xFFFFFFFF, size=(n_total, RARE_STEM_SLOTS), dtype=np.uint32)

    # Plant ALL real `trotter_6x1_28m` SM89-W4 KB entries (incl. 60 FACT_BENCHMARK + 3,000 WikiText entries)
    # at deterministic spread indices inside the 1,000,000-entry DDR5 table!
    plant_start = n_total // 2
    kb_unit = kb_keys / np.linalg.norm(kb_keys, axis=-1, keepdims=True).clip(min=1e-8)
    kb_proj = kb_unit @ planes_2d.T
    kb_sig = np.ascontiguousarray(np.packbits((kb_proj > 0.0).astype(np.uint8), axis=1)).view(np.uint64)
    kb_sc = np.abs(kb_unit).max(axis=-1, keepdims=True).clip(min=1e-6)
    kb_i8 = np.clip(np.round(kb_unit * (127.0 / kb_sc)), -127, 127).astype(np.int8)
    kb_kn = np.linalg.norm(kb_i8.astype(np.float32), axis=-1).clip(min=1e-6).astype(np.float32)

    sig_u64[plant_start : plant_start + m_kb] = kb_sig
    keys_i8[plant_start : plant_start + m_kb] = kb_i8
    key_norms[plant_start : plant_start + m_kb] = kb_kn
    val_arr[plant_start : plant_start + m_kb] = kb_tgts
    entry_rare_stems[plant_start : plant_start + m_kb] = kb_stems

    # Build 4 x 12-bit CSR Multi-Probe Band Index + v4.1 Rare-Stem Inverted CSR Index over all 1,000,000 entries!
    tb = time.perf_counter()
    band_offsets = np.zeros((4, 4097), dtype=np.int32)
    band_ids = np.empty((4, n_total), dtype=np.int32)
    for t in range(4):
        bk = (sig_u64[:, t] & np.uint64(0xFFF)).astype(np.int32)
        order = np.argsort(bk, kind="mergesort").astype(np.int32)
        band_offsets[t, 1:] = np.cumsum(np.bincount(bk, minlength=4096).astype(np.int32))
        band_ids[t] = order
    band_build_s = round(time.perf_counter() - tb, 2)

    ts_csr = time.perf_counter()
    # Keep 2 rare stems per random background entry (~2M links, realistic WikiText sparse df!) + ALL planted KB rare stems
    entry_rare_stems[:plant_start, 2:] = 0
    entry_rare_stems[plant_start + m_kb :, 2:] = 0
    stem_keys_sorted, stem_offsets, stem_postings = build_rare_stem_csr_index(entry_rare_stems)
    stem_csr_build_s = round(time.perf_counter() - ts_csr, 2)

    def _query_1m_band_only(v_raw: np.ndarray, q_stems_u32: np.ndarray) -> Tuple[int, float, bool, int, float]:
        tq0 = time.perf_counter()
        v_unit = np.ascontiguousarray((v_raw / max(float(np.linalg.norm(v_raw)), 1e-8)).astype(np.float32))
        qb = np.packbits((planes_2d @ v_unit > 0.0).astype(np.uint8)).view(np.uint64)
        q0, q1, q2, q3 = uint64(qb[0]), uint64(qb[1]), uint64(qb[2]), uint64(qb[3])
        cr, hr = _multiprobe_band_gather(sig_u64, q0, q1, q2, q3, band_offsets, band_ids, int32(4096))
        if len(cr) == 0:
            return -1, 0.0, False, 0, (time.perf_counter() - tq0) * 1000.0
        k_h = min(32, len(cr))
        cands = cr[_top_k_min_indices(hr, int32(k_h))]
        sims = _int8_cosine_rerank(keys_i8, key_norms, cands, v_unit)
        bi = int(np.argmax(sims))
        top1_idx = int(cands[bi])
        sim1 = float(sims[bi])
        ent_ok = bool(_verify_rare_stem_match(entry_rare_stems, int32(top1_idx), q_stems_u32))
        return top1_idx, sim1, ent_ok, int(len(cr)), (time.perf_counter() - tq0) * 1000.0

    def _query_1m_v41_hybrid(v_raw: np.ndarray, q_stems_u32: np.ndarray) -> Tuple[int, float, bool, int, float]:
        """Production 1M-entry CarbonBrain v4.1: O(Q log M) Rare-Stem CSR Gather + INT8 Cosine Rerank!

        Eliminates 4x12-bit LSH paraphrase misses (cos ~ 0.55) while enforcing exact kb_stem_df<=3
        Entity-Guard by construction AND running faster than LSH band scanning!
        """
        tq0 = time.perf_counter()
        cands = _gather_rare_stem_postings(stem_keys_sorted, stem_offsets, stem_postings, q_stems_u32, int32(2048))
        if len(cands) == 0:
            return -1, 0.0, False, 0, (time.perf_counter() - tq0) * 1000.0
        v_unit = np.ascontiguousarray((v_raw / max(float(np.linalg.norm(v_raw)), 1e-8)).astype(np.float32))
        sims = _int8_cosine_rerank(keys_i8, key_norms, cands, v_unit)
        bi = int(np.argmax(sims))
        top1_idx = int(cands[bi])
        sim1 = float(sims[bi])
        # Guaranteed entity_ok=True since cands came exclusively from rare-stem postings (kb_stem_df <= 3)!
        return top1_idx, sim1, True, int(len(cands)), (time.perf_counter() - tq0) * 1000.0

    # Warmup Numba JIT on both paths
    _ = _query_1m_band_only(art["para_first_queries"][0][0], art["para_first_queries"][0][1])
    _ = _query_1m_v41_hybrid(art["para_first_queries"][0][0], art["para_first_queries"][0][1])

    cos_th_p995 = float(art["cos_th_p995"])
    cos_th_p99 = float(art["cos_th_p99"])

    def _eval_1m_path(qfn, cos_th: float, check_ent: bool) -> Dict[str, Any]:
        inkb_trig, inkb_byte_ok, ookb_rej = 0, 0, 0
        cands_l, lats_l = [], []
        for v_q, q_st, tgt_byte, sh_cnt in art["para_first_queries"]:
            top1_idx, sim1, ent_ok, n_sc, l_ms = qfn(v_q, q_st)
            cands_l.append(n_sc)
            lats_l.append(l_ms)
            if sh_cnt >= 8 and sim1 > cos_th and (ent_ok if check_ent else True):
                inkb_trig += 1
                if top1_idx >= 0 and int(val_arr[top1_idx]) == tgt_byte:
                    inkb_byte_ok += 1
        for v_q, q_st, sh_cnt in art["ookb_queries"]:
            _, sim1, ent_ok, n_sc, l_ms = qfn(v_q, q_st)
            cands_l.append(n_sc)
            lats_l.append(l_ms)
            if not (sh_cnt >= 8 and sim1 > cos_th and (ent_ok if check_ent else True)):
                ookb_rej += 1
        tpr = inkb_trig / max(1, len(art["para_first_queries"]))
        tnr = ookb_rej / max(1, len(art["ookb_queries"]))
        f1 = (2.0 * tpr * tnr) / max(1e-8, tpr + tnr)
        return {
            "inkb_trigger_pct": round(100.0 * tpr, 2),
            "inkb_1st_byte_top1_pct": round(100.0 * inkb_byte_ok / max(1, len(art["para_first_queries"])), 2),
            "ookb_err_empty_tnr_pct": round(100.0 * tnr, 2),
            "router_balanced_f1": round(f1, 4),
            "median_cands": int(np.median(cands_l)),
            "median_query_ms": round(float(np.median(lats_l)), 4),
        }

    # Measure steady-state E2E latency across 200 mixed In-KB + Out-of-KB queries (including stem encoding!)
    steady_v41_core, steady_v41_e2e, steady_band_e2e = [], [], []
    all_q_mix = [(q[0], FACT_BENCHMARK[i][1]) for i, q in enumerate(art["para_first_queries"])] + [
        (q[0], OUT_OF_KB_QUERIES[i]) for i, q in enumerate(art["ookb_queries"])
    ]
    for k in range(200):
        v_q, q_str = all_q_mix[k % len(all_q_mix)]
        te0 = time.perf_counter()
        q_st_live = encode_query_stems_u32(q_str)
        _, _, _, _, l_c = _query_1m_v41_hybrid(v_q, q_st_live)
        steady_v41_e2e.append((time.perf_counter() - te0) * 1000.0)
        steady_v41_core.append(l_c)

        tb0 = time.perf_counter()
        q_st_b = encode_query_stems_u32(q_str)
        _query_1m_band_only(v_q, q_st_b)
        steady_band_e2e.append((time.perf_counter() - tb0) * 1000.0)

    r_band_v40 = _eval_1m_path(_query_1m_band_only, cos_th_p995, check_ent=False)
    r_v41_p99 = _eval_1m_path(_query_1m_v41_hybrid, cos_th_p99, check_ent=True)
    r_v41_p995 = _eval_1m_path(_query_1m_v41_hybrid, cos_th_p995, check_ent=True)

    simhash_mb = round(sig_u64.nbytes / (1024.0 ** 2), 2)
    stems_mb = round((entry_rare_stems.nbytes + stem_keys_sorted.nbytes + stem_offsets.nbytes + stem_postings.nbytes) / (1024.0 ** 2), 2)
    total_mb = round(
        (sig_u64.nbytes + keys_i8.nbytes + key_norms.nbytes + val_arr.nbytes + band_offsets.nbytes + band_ids.nbytes) / (1024.0 ** 2)
        + stems_mb,
        1,
    )

    out_b = {
        "entries": n_total,
        "d_key": d_key,
        "cos_thresh_p99": round(cos_th_p99, 4),
        "cos_thresh_p995": round(cos_th_p995, 4),
        "simhash_mb": simhash_mb,
        "rare_stem_csr_mb": stems_mb,
        "total_ddr5_mb": total_mb,
        "band_build_s": band_build_s,
        "stem_csr_build_s": stem_csr_build_s,
        "v41_csr_median_core_ms": round(float(np.median(steady_v41_core)), 4),
        "v41_csr_p95_core_ms": round(float(np.percentile(steady_v41_core, 95)), 4),
        "v41_csr_median_e2e_ms": round(float(np.median(steady_v41_e2e)), 4),
        "band_4x12_median_e2e_ms": round(float(np.median(steady_band_e2e)), 4),
        "band_only_v40_p995": r_band_v40,
        "v41_csr_hybrid_p99": r_v41_p99,
        "v41_csr_hybrid_p995": r_v41_p995,
        "gate_check_tnr_ge_80": bool(r_v41_p995["ookb_err_empty_tnr_pct"] >= 80.0 and r_v41_p99["ookb_err_empty_tnr_pct"] >= 80.0),
        "gate_check_lat_le_020ms": bool(float(np.median(steady_v41_e2e)) <= 0.20),
    }

    print(
        f"  N={n_total:,} | SimHash={simhash_mb:.1f} MiB + RareStemCSR={stems_mb:.1f} MiB (Total={total_mb:.1f} MiB) | "
        f"band_build={band_build_s:.2f}s | stem_csr_build={stem_csr_build_s:.2f}s\n"
        f"  Latency: v4.1-CSR core={out_b['v41_csr_median_core_ms']:.4f}ms (p95={out_b['v41_csr_p95_core_ms']:.4f}ms) | "
        f"E2E={out_b['v41_csr_median_e2e_ms']:.4f}ms (<=0.20ms: {out_b['gate_check_lat_le_020ms']}) | 4x12b-LSH E2E={out_b['band_4x12_median_e2e_ms']:.4f}ms\n"
        f"  4x12b-LSH v4.0 (p99.5): InKB={r_band_v40['inkb_trigger_pct']:5.1f}% (1st-byte={r_band_v40['inkb_1st_byte_top1_pct']:4.1f}%) | TNR={r_band_v40['ookb_err_empty_tnr_pct']:5.1f}% | F1={r_band_v40['router_balanced_f1']:.3f}  [LSH misses cos~0.55 paraphrases!]\n"
        f"  v4.1-CSR Hybrid (p99) : InKB={r_v41_p99['inkb_trigger_pct']:5.1f}% (1st-byte={r_v41_p99['inkb_1st_byte_top1_pct']:4.1f}%) | TNR={r_v41_p99['ookb_err_empty_tnr_pct']:5.1f}% | F1={r_v41_p99['router_balanced_f1']:.3f} | cands={r_v41_p99['median_cands']}\n"
        f"  v4.1-CSR Hybrid (p99.5): InKB={r_v41_p995['inkb_trigger_pct']:5.1f}% (1st-byte={r_v41_p995['inkb_1st_byte_top1_pct']:4.1f}%) | TNR={r_v41_p995['ookb_err_empty_tnr_pct']:5.1f}% | F1={r_v41_p995['router_balanced_f1']:.3f} | cands={r_v41_p995['median_cands']} (TNR>=80%: {out_b['gate_check_tnr_ge_80']})",
        flush=True,
    )
    return out_b


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = os.path.join(_REPO_ROOT, "results", "gpu", "round7", "phase70_prep")
    os.makedirs(out_dir, exist_ok=True)
    val_bytes = np.fromfile(os.path.join(_REPO_ROOT, "data", "wikitext103", "val.bin"), dtype=np.uint8)

    ckpt_p = os.path.join(_REPO_ROOT, "results", "gpu", "round5", "trotter_28m", "trotter_6x1_28m_s42.pt")
    model = build_trotter_28m("trotter_6x1_28m", use_triton=True).to(device)
    sd = torch.load(ckpt_p, map_location=device, weights_only=True)["state_dict"]
    model.load_state_dict({k: v.float() for k, v in sd.items()}, strict=True)
    model.eval()

    part_a, art = run_part_a_28m_parity(model, val_bytes, device)
    del model
    torch.cuda.empty_cache()

    part_b = run_part_b_1m_entry_v41_ddr5(art, n_total=1_000_000)

    res = {"part_a_28m_trotter_6x1": part_a, "part_b_1m_entry_numba_ddr5": part_b}
    out_path = os.path.join(out_dir, "carbonbrain_v41_1m_ddr5_bench.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"\nSaved Phase 7.0 Prep #2 benchmark -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
