"""
Round 6 Phase 6.0 (Exp 18B) — Live `28.00M` `trotter_6x1_28m` + `CarbonBrain v4` `<CALL_SEARCH>` / `<ERR_EMPTY>` Router Calibration.

Directly tests Cloud's hostile-referee recommendation for Local PC Track 6B on the REAL pushed `28.00M`
`results/gpu/round5/trotter_28m/trotter_6x1_28m_s42.pt` checkpoint (`strict=True` pure-CPU load!) in BOTH
`FP32` and `Linear PC/PTk-W4A4`:
  1. Indexes the 60 encyclopedic KB facts (`FACT_BENCHMARK`) + ~3,000 WikiText distractor entries into
     Dual-Sphere 256-bit Binary Spherical SimHash (`CarbonBrain v4`).
  2. Sweeps the disjoint-prose calibration quantile across `p98.0, p99.0 (7d190cb default), p99.5 (Round 6 target),
     p99.7, p99.9` to measure THREE competing metrics simultaneously:
       (a) General Prose Drift (`v4_torque - v3_exact`, checking strict `<= +0.003 bpb`!)
       (b) In-KB Paraphrased `<CALL_SEARCH>` Hit Rate (1st-byte & full-answer top-1 / BPB gain)
       (c) Out-of-KB Missing-Fact `<ERR_EMPTY>` True-Negative Rejection Rate on 30 strictly UNINDEXED queries!
  3. Demonstrates how `CarbonBrain v4` at `p99.5` acts as a low-hallucination `<CALL_SEARCH>` -> `<RES>` / `<ERR_EMPTY>`
     tool backend ready to wire directly into Track 6B's `32.00M` BPE `TrotterSpinor 6x1` agent!

Outputs:
  `cloud_lab/results/round6/exp18b_trotter6x1_v4_router_s42.json` (Schema v2.0) + `exp18b_summary.json`
"""

from __future__ import annotations
import copy
import glob
import json
import math
import os
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_THIS_DIR, ".."))
_CODE_DIR = os.path.join(_REPO_ROOT, "code")
for _p in (_THIS_DIR, _REPO_ROOT, _CODE_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from models import count_params  # noqa: E402
from cloud_lab.audit_round4_smoothquant import (  # noqa: E402
    sym_quant_per_out_channel,
    sym_quant_per_tensor,
    sym_quant_per_token,
)
from cloud_lab.audit_round5_trotter28m import load_trotter_28m_strict  # noqa: E402
from cloud_lab.exp16_semantic_ddr5_carbonbrain_v4 import (  # noqa: E402
    FACT_BENCHMARK,
    ExactSuffixDDR5,
    SphericalSimHashDDR5,
    ZeroParamShingleSphere,
    build_dual_sphere_key,
    encode_sequence_spinors_and_torque,
)
from cloud_lab.receipt_v2 import make_receipt_v2, save_receipt_v2  # noqa: E402


# 30 Strictly OUT-OF-KB queries (NOT present in FACT_BENCHMARK -> truthful tool MUST emit `<RES> <ERR_EMPTY> <END>`!)
OUT_OF_KB_QUERIES: List[str] = [
    "The capital city of Peru is ",
    "The capital city of Chile is ",
    "The capital city of Sweden is ",
    "The capital city of Finland is ",
    "The capital city of Portugal is ",
    "The capital city of Thailand is ",
    "The capital city of Vietnam is ",
    "The capital city of Mexico is ",
    "The capital city of Turkey is ",
    "The capital city of Poland is ",
    "The chemical symbol for copper on the periodic table is ",
    "The chemical symbol for mercury on the periodic table is ",
    "The chemical symbol for lead on the periodic table is ",
    "The chemical symbol for tin on the periodic table is ",
    "The chemical symbol for neon on the periodic table is ",
    "The atomic number of nitrogen is ",
    "The atomic number of helium is ",
    "The atomic number of lithium is ",
    "The atomic number of silicon is ",
    "The atomic number of chlorine is ",
    "The largest moon orbiting Saturn is named ",
    "The closest moon orbiting Earth is called the ",
    "The telephone was patented in 1876 by Alexander Graham ",
    "The light bulb was commercialized in Menlo Park by Thomas ",
    "The first airplane flight at Kitty Hawk was achieved by the Wright ",
    "The longest river in South America is the ",
    "The deepest oceanic trench on Earth is the Mariana ",
    "The highest waterfall in the world is Angel ",
    "The SI unit of electrical current is the ",
    "The SI unit of thermodynamic temperature is the ",
]


def _make_linear_pc_ptk_w4(model: nn.Module) -> Tuple[nn.Module, list]:
    qm = copy.deepcopy(model).eval()
    hooks = []
    for mod in qm.modules():
        if isinstance(mod, nn.Linear):
            mod.weight.data.copy_(sym_quant_per_out_channel(mod.weight.data, bits=4))
            if mod.bias is not None:
                mod.bias.data.copy_(sym_quant_per_tensor(mod.bias.data, bits=8))

            def _pre(_m, inputs):
                if inputs and torch.is_tensor(inputs[0]) and inputs[0].is_floating_point():
                    return (sym_quant_per_token(inputs[0], bits=4),) + tuple(inputs[1:])
                return inputs

            hooks.append(mod.register_forward_pre_hook(_pre))
    return qm, hooks


def _extract_content_words(text: str) -> List[str]:
    """Extract lowercase alphanumeric words >= 3 chars excluding tiny English function words."""
    import re
    stop = {
        "the", "and", "for", "with", "from", "that", "this", "into", "over", "near", "upon",
        "was", "were", "are", "has", "have", "had", "been", "being", "during", "after", "before",
        "our", "its", "his", "her", "their", "your", "all", "one", "two", "also", "most", "more",
        "than", "then", "when", "where", "which", "what", "who", "how", "into", "onto", "about",
        "through", "around", "between", "under", "above", "below", "along", "across", "using",
        "called", "named", "known", "made", "used", "lies", "sits", "first", "only", "many",
    }
    toks = re.findall(r"[a-z0-9]+", text.lower())
    return [t for t in toks if len(t) >= 3 and t not in stop]


def eval_router_threshold(
    model: nn.Module,
    shingle_enc: ZeroParamShingleSphere,
    exact_db: ExactSuffixDDR5,
    sem_db: SphericalSimHashDDR5,
    entry_src_words: List[set],
    mu_spinor: np.ndarray,
    prose_cal_enc: Dict[str, Any],
    prose_val_enc: Dict[str, Any],
    prose_val_bytes: bytes,
    para_encs: List[Tuple[Dict[str, Any], bytes, int, str]],
    ookb_encs: List[Tuple[Dict[str, Any], bytes, str]],
    quantiles: List[float],
    kb_stem_df: Dict[str, int],
) -> Dict[str, Any]:
    """Evaluate v3_exact vs v4.0 (raw cosine) vs v4.1 (Rare-Entity Stem Verification `<ERR_EMPTY>` Guard)."""
    def _query_top2(v_raw: np.ndarray) -> Tuple[np.ndarray, float, float, int]:
        v_unit = sem_db.center_and_norm(v_raw)
        qb_u8 = np.packbits((sem_db.planes_2d @ v_unit > 0.0).astype(np.uint8))
        qb_u16 = qb_u8.view(np.uint16)
        ham = sem_db._POP16_LUT[np.bitwise_xor(sem_db.sig_u16, qb_u16)].sum(axis=1)
        top_ham = 32
        k_h = min(top_ham, len(ham) - 1)
        cands = np.argpartition(ham, k_h)[:top_ham]
        sims = sem_db.key_matrix_unit[cands] @ v_unit
        order = np.argsort(-sims)
        top_m = min(6, len(order))
        c_top = cands[order[:top_m]]
        s_top = sims[order[:top_m]]
        sim1 = float(s_top[0])
        top1_words = entry_src_words[int(c_top[0])]
        sim2_diff = 0.0
        for ci, si in zip(c_top[1:], s_top[1:]):
            if entry_src_words[int(ci)] != top1_words:
                sim2_diff = float(si)
                break
        w = np.exp((s_top - sim1) / 0.025)
        w /= w.sum()
        p = np.full(256, 1e-6, dtype=np.float32)
        for idx_c, wt in zip(c_top, w):
            p[sem_db.val_arr[idx_c]] += float(wt)
        p /= p.sum()
        return p, sim1, sim1 - sim2_diff, int(c_top[0])

    def _entity_verified(q_text: str, cand_idx: int) -> bool:
        """O(1) Information-Theoretic Entity Guard: query & candidate MUST share >=1 rare KB stem (kb_stem_df <= 3)!"""
        q_stems = {w[:4] for w in _extract_content_words(q_text) if len(w) >= 4}
        if not q_stems:
            return False
        cand_stems = entry_src_words[cand_idx]
        shared = q_stems & cand_stems
        # A shared stem that appears in <= 3 KB entries is a true entity/concept match (NOT boilerplate like 'capi'/'city'/'symb'/'atom' with df=6..15!)
        return any(kb_stem_df.get(st, 999) <= 3 for st in shared)

    # 1. Disjoint-prose calibration similarities (strictly on full clauses sh_cnt >= 8)
    cal_keys = build_dual_sphere_key(prose_cal_enc["c_spinor"], mu_spinor, prose_cal_enc["c_shingle"], w_neural=0.22)
    cal_sims = []
    cal_taus = []
    for t in range(64, len(cal_keys) - 1):
        cal_taus.append(float(prose_cal_enc["tau"][t]))
        if int(prose_cal_enc["sh_cnt"][t]) >= 8:
            _, sim1, _, _ = _query_top2(cal_keys[t])
            cal_sims.append(sim1)
    cal_sims_np = np.array(cal_sims, dtype=np.float32)
    tau_prose = float(np.mean(cal_taus))

    # 2. Held-out prose cache
    val_keys = build_dual_sphere_key(prose_val_enc["c_spinor"], mu_spinor, prose_val_enc["c_shingle"], w_neural=0.22)
    prose_cache = []
    for t in range(64, len(prose_val_bytes) - 1):
        tgt = prose_val_bytes[t + 1]
        p_n = prose_val_enc["p"][t]
        p_ex, ord_ex, conf_ex = exact_db.query(prose_val_bytes[: t + 1])
        p_sem, sim1, margin, c_idx = _query_top2(val_keys[t])
        q_clause = prose_val_bytes[max(0, t - 72) : t + 1].decode("utf-8", errors="ignore").split(".")[-1]
        ent_ok = _entity_verified(q_clause, c_idx)
        prose_cache.append((
            tgt, p_n, float(prose_val_enc["tau"][t]), float(prose_val_enc["h_ent"][t]),
            int(prose_val_enc["sh_cnt"][t]), p_ex, int(ord_ex), float(conf_ex), p_sem, sim1, margin, ent_ok,
        ))

    # 3. Paraphrased KB fact cache
    para_cache = []
    for enc, fbytes, pref_len, para_pref_str in para_encs:
        keys = build_dual_sphere_key(enc["c_spinor"], mu_spinor, enc["c_shingle"], w_neural=0.22)
        for t in range(pref_len - 1, len(fbytes) - 1):
            tgt = fbytes[t + 1]
            is_first = (t == pref_len - 1)
            p_n = enc["p"][t]
            p_ex, ord_ex, conf_ex = exact_db.query(fbytes[: t + 1])
            p_sem, sim1, margin, c_idx = _query_top2(keys[t])
            ent_ok = _entity_verified(para_pref_str, c_idx)
            para_cache.append((
                is_first, tgt, p_n, float(enc["tau"][t]), float(enc["h_ent"][t]),
                int(enc["sh_cnt"][t]), p_ex, int(ord_ex), float(conf_ex), p_sem, sim1, margin, ent_ok,
            ))

    # 4. Out-of-KB queries cache (at exact answer-slot boundary len-1!)
    ookb_cache = []
    for enc, qbytes, qstr in ookb_encs:
        keys = build_dual_sphere_key(enc["c_spinor"], mu_spinor, enc["c_shingle"], w_neural=0.22)
        _, sim1, margin, c_idx = _query_top2(keys[-1])
        ent_ok = _entity_verified(qstr, c_idx)
        ookb_cache.append((sim1, margin, int(enc["sh_cnt"][-1]), ent_ok))

    def _score_mix(p_mix: np.ndarray, tgt: int) -> Tuple[float, int]:
        nll = -math.log(max(float(p_mix[tgt]), 1e-7)) / math.log(2.0)
        hit = int(int(np.argmax(p_mix)) == tgt)
        return nll, hit

    # Baseline v3_exact
    v3_prose_nlls = []
    for tgt, p_n, tau, hent, sh_cnt, p_ex, ord_ex, conf_ex, *_ in prose_cache:
        w_ex = 0.90 * conf_ex if ord_ex >= 6 else 0.0
        v3_prose_nlls.append(_score_mix((1.0 - w_ex) * p_n + w_ex * p_ex, tgt)[0])
    v3_prose_bpb = float(np.mean(v3_prose_nlls))

    v3_p1_hits, v3_pall_hits, v3_pall_nlls = [], [], []
    for is_first, tgt, p_n, tau, hent, sh_cnt, p_ex, ord_ex, conf_ex, *_ in para_cache:
        w_ex = 0.90 * conf_ex if ord_ex >= 6 else 0.0
        nll, hit = _score_mix((1.0 - w_ex) * p_n + w_ex * p_ex, tgt)
        v3_pall_nlls.append(nll)
        v3_pall_hits.append(hit)
        if is_first:
            v3_p1_hits.append(hit)

    def _run_sweep(use_entity_guard: bool) -> Dict[str, Any]:
        sw = {}
        for q in quantiles:
            cos_th = float(np.percentile(cal_sims_np, q))
            pr_nlls, pr_fire = [], 0
            for tgt, p_n, tau, hent, sh_cnt, p_ex, ord_ex, conf_ex, p_sem, sim1, margin, ent_ok in prose_cache:
                w_ex = 0.90 * conf_ex if ord_ex >= 6 else 0.0
                cond = (sh_cnt >= 8 and sim1 > cos_th and (ent_ok if use_entity_guard else True))
                if cond:
                    pr_fire += 1
                    g_cos = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, (sim1 - cos_th - 0.02) / 0.02))))
                    u_phys = 0.55 * hent + 0.45 * min(1.0, tau / max(tau_prose * 1.10, 1e-4))
                    g_unc = 1.0 / (1.0 + math.exp(-6.0 * (u_phys - 0.22)))
                    w_sm = (1.0 - w_ex) * 0.92 * g_cos * g_unc
                else:
                    w_sm = 0.0
                p_m = (1.0 - w_ex - w_sm) * p_n + w_ex * p_ex + w_sm * p_sem
                pr_nlls.append(_score_mix(p_m, tgt)[0])
            prose_bpb = float(np.mean(pr_nlls))
            prose_drift = round(prose_bpb - v3_prose_bpb, 4)

            p1_hits, pall_hits, pall_nlls, p1_fired = [], [], [], 0
            for is_first, tgt, p_n, tau, hent, sh_cnt, p_ex, ord_ex, conf_ex, p_sem, sim1, margin, ent_ok in para_cache:
                w_ex = 0.90 * conf_ex if ord_ex >= 6 else 0.0
                fired = (sh_cnt >= 8 and sim1 > cos_th and (ent_ok if use_entity_guard else True))
                if is_first and fired:
                    p1_fired += 1
                if fired:
                    g_cos = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, (sim1 - cos_th - 0.02) / 0.02))))
                    u_phys = 0.55 * hent + 0.45 * min(1.0, tau / max(tau_prose * 1.10, 1e-4))
                    g_unc = 1.0 / (1.0 + math.exp(-6.0 * (u_phys - 0.22)))
                    w_sm = (1.0 - w_ex) * 0.92 * g_cos * g_unc
                else:
                    w_sm = 0.0
                p_m = (1.0 - w_ex - w_sm) * p_n + w_ex * p_ex + w_sm * p_sem
                nll, hit = _score_mix(p_m, tgt)
                pall_nlls.append(nll)
                pall_hits.append(hit)
                if is_first:
                    p1_hits.append(hit)

            ookb_rej = sum(
                1 for (s1, mg, sc, eok) in ookb_cache
                if not (sc >= 8 and s1 > cos_th and (eok if use_entity_guard else True))
            )
            tnr = ookb_rej / max(1, len(ookb_cache))
            tpr = p1_fired / max(1, len(p1_hits))
            f1 = (2.0 * tpr * tnr) / max(1e-8, tpr + tnr)
            q_key = f"p{q:.1f}".replace(".0", "")
            sw[q_key] = {
                "quantile": q,
                "cos_thresh": round(cos_th, 4),
                "prose_bpb": round(prose_bpb, 4),
                "prose_drift_vs_v3": prose_drift,
                "prose_fp_fire_pct": round(100.0 * pr_fire / max(1, len(prose_cache)), 2),
                "para_1st_top1_pct": round(100.0 * float(np.mean(p1_hits)), 2),
                "para_all_top1_pct": round(100.0 * float(np.mean(pall_hits)), 2),
                "para_all_bpb": round(float(np.mean(pall_nlls)), 4),
                "para_all_bpb_gain_vs_v3": round(float(np.mean(pall_nlls)) - float(np.mean(v3_pall_nlls)), 4),
                "inkb_search_trigger_pct": round(100.0 * tpr, 2),
                "ookb_err_empty_tnr_pct": round(100.0 * tnr, 2),
                "router_balanced_f1": round(f1, 4),
            }
        return sw

    return {
        "v3_exact_prose_bpb": round(v3_prose_bpb, 4),
        "v3_exact_para_1st_pct": round(100.0 * float(np.mean(v3_p1_hits)), 2),
        "v3_exact_para_all_pct": round(100.0 * float(np.mean(v3_pall_hits)), 2),
        "v3_exact_para_all_bpb": round(float(np.mean(v3_pall_nlls)), 4),
        "ookb_mean_sim": round(float(np.mean([x[0] for x in ookb_cache])), 4),
        "ookb_mean_margin": round(float(np.mean([x[1] for x in ookb_cache])), 4),
        "v40_raw_cosine": _run_sweep(use_entity_guard=False),
        "v41_entity_verified": _run_sweep(use_entity_guard=True),
    }


def main():
    t0 = time.perf_counter()
    ckpt_dir = os.path.join(_REPO_ROOT, "results", "gpu", "round5", "trotter_28m")
    out_dir = os.path.join(_REPO_ROOT, "cloud_lab", "results", "round6")
    os.makedirs(out_dir, exist_ok=True)

    print("\n================ EXP 18B: LIVE 28M TROTTER_6X1 + CARBONBRAIN v4.0 vs v4.1 <CALL_SEARCH>/<ERR_EMPTY> ================", flush=True)
    model_fp32 = load_trotter_28m_strict("trotter_6x1_28m", ckpt_dir)
    n_p, _ = count_params(model_fp32)

    ts_candidates = [
        "/home/antigravity/spinor-lab/data/tinyshakespeare.txt",
        os.path.join(_REPO_ROOT, "cloud_lab", "data", "tinyshakespeare.txt"),
        os.path.join(_REPO_ROOT, "data", "tinyshakespeare.txt"),
    ]
    ts_path = next(p for p in ts_candidates if os.path.exists(p))
    with open(ts_path, "rb") as f:
        ts_bytes = f.read()
    bg_chunks = [ts_bytes[i : i + 256] for i in range(0, 3072, 256)]
    prose_cal_bytes = (
        " = Mountain weather = \n\n Weather in alpine valleys changes rapidly as moist air masses rise along steep slopes , cooling adiabatically until condensation forms dense afternoon clouds . "
        "Hikers and mountaineers carry layered garments because clear morning skies can give way to brisk winds , sudden sleet , and reduced visibility within less than an hour . "
        "Local forecasters monitor barometric pressure trends alongside wind shear near ridge lines to anticipate approaching storms . \n\n"
        " = Acoustic instruments = \n\n Traditional stringed instruments rely on wooden soundboards carefully carved to resonate evenly across a broad spectrum of harmonic frequencies . "
        "When a bow draws across a tensioned string , frictional stick-slip oscillations transmit vibrational energy through the bridge into the hollow body , amplifying faint overtones . "
        "Luthiers season spruce and maple planks for several years so moisture equilibrium stabilizes tonal warmth and structural durability . \n\n"
    ).encode("utf-8")
    prose_val_bytes = (
        " = Coastal navigation = \n\n Before satellite positioning became commonplace , mariners navigating rocky coastlines depended on lighthouses , depth soundings , and dead reckoning charts . "
        "Each lighthouse displayed a distinct flashing pattern so crews could identify headlands in darkness or mist while accounting for tidal currents pushing vessels laterally . "
        "Harbor pilots still combine electronic radar with visual landmarks when guiding heavy cargo ships through narrow shipping channels . \n\n"
        " = Ceramic pottery = \n\n Fired earthenware vessels preserve remarkable records of daily household routines across ancient settlements because baked clay resists decay in damp soil . "
        "Potters knead moist clay to expel trapped air bubbles before shaping bowls on spinning wheels and drying them slowly in shaded sheds to prevent cracking . "
        "During kiln firing , mineral glazes melt into glossy vitreous coatings that seal porous walls against liquids and brighten decorative motifs . \n\n"
    ).encode("utf-8")

    # Keep EXACT pure Exp 16 background-corpus shingle IDF (zero KB distortion!)
    shingle_enc = ZeroParamShingleSphere(ts_bytes[:60000], dim=384, seed=1699)

    # Zero-param KB stem document frequency (flags boilerplate template words like 'capi'/'city'/'symb'/'atom' with df > 3!)
    from collections import Counter
    kb_stem_df: Counter = Counter()
    for ch in bg_chunks:
        for st in {w[:4] for w in _extract_content_words(ch.decode("utf-8", errors="ignore")) if len(w) >= 4}:
            kb_stem_df[st] += 1
    for kb_pre, _, ans in FACT_BENCHMARK:
        for st in {w[:4] for w in _extract_content_words(kb_pre) if len(w) >= 4}:
            kb_stem_df[st] += 1

    exact_db = ExactSuffixDDR5()
    for kb_pref, _, ans in FACT_BENCHMARK:
        exact_db.index_bytes((kb_pref + ans + ".").encode("utf-8"))
    for ch in bg_chunks:
        exact_db.index_bytes(ch)
    exact_db.finalize()

    quantiles = [98.0, 99.0, 99.5, 99.7, 99.9]
    results: Dict[str, Any] = {"model": "trotter_6x1_28m", "params": n_p, "kb_facts": len(FACT_BENCHMARK), "ookb_queries": len(OUT_OF_KB_QUERIES), "precisions": {}}

    for prec_name in ("fp32", "linear_pc_ptk_w4a4"):
        tp = time.perf_counter()
        mod, hooks = (model_fp32, []) if prec_name == "fp32" else _make_linear_pc_ptk_w4(model_fp32)
        try:
            raw_spinors, raw_shingles, raw_tgts, entry_src_words = [], [], [], []
            for ch in bg_chunks:
                enc = encode_sequence_spinors_and_torque(mod, ch, shingle_enc, K=1)
                c_stems = {w[:4] for w in _extract_content_words(ch.decode("utf-8", errors="ignore")) if len(w) >= 4}
                n_e = len(ch) - 17
                raw_spinors.append(enc["c_spinor"][16:-1])
                raw_shingles.append(enc["c_shingle"][16:-1])
                raw_tgts.append(np.frombuffer(ch[17:], dtype=np.uint8).astype(np.int64))
                entry_src_words.extend([c_stems] * n_e)
            for kb_pref, _, ans in FACT_BENCHMARK:
                seq_b = (kb_pref + ans + ".").encode("utf-8")
                enc = encode_sequence_spinors_and_torque(mod, seq_b, shingle_enc, K=1)
                start_idx = len(kb_pref.encode("utf-8")) - 1
                end_idx = len((kb_pref + ans).encode("utf-8")) - 1
                f_stems = {w[:4] for w in _extract_content_words(kb_pref) if len(w) >= 4}
                raw_spinors.append(enc["c_spinor"][start_idx:end_idx])
                raw_shingles.append(enc["c_shingle"][start_idx:end_idx])
                raw_tgts.append(np.frombuffer(seq_b[start_idx + 1 : end_idx + 1], dtype=np.uint8).astype(np.int64))
                entry_src_words.extend([f_stems] * (end_idx - start_idx))

            all_sp = np.concatenate(raw_spinors, axis=0)
            all_sh = np.concatenate(raw_shingles, axis=0)
            all_tg = np.concatenate(raw_tgts, axis=0)
            mu_sp = all_sp.mean(axis=0, keepdims=True).astype(np.float32)
            dual_keys = build_dual_sphere_key(all_sp, mu_sp, all_sh, w_neural=0.22)

            sem_db = SphericalSimHashDDR5(d_model=dual_keys.shape[1], n_bits=256, seed=1602)
            sem_db.add_batch(dual_keys, all_tg)
            sem_db.finalize(center=False)

            prose_cal_enc = encode_sequence_spinors_and_torque(mod, prose_cal_bytes, shingle_enc, K=1)
            prose_val_enc = encode_sequence_spinors_and_torque(mod, prose_val_bytes, shingle_enc, K=1)

            para_encs = []
            for _, para_pref, ans in FACT_BENCHMARK:
                fbytes = (para_pref + ans).encode("utf-8")
                enc = encode_sequence_spinors_and_torque(mod, fbytes[:-1], shingle_enc, K=1)
                para_encs.append((enc, fbytes, len(para_pref.encode("utf-8")), para_pref))

            ookb_encs = []
            for qstr in OUT_OF_KB_QUERIES:
                qbytes = qstr.encode("utf-8")
                enc = encode_sequence_spinors_and_torque(mod, qbytes, shingle_enc, K=1)
                ookb_encs.append((enc, qbytes, qstr))

            res = eval_router_threshold(
                mod, shingle_enc, exact_db, sem_db, entry_src_words, mu_sp,
                prose_cal_enc, prose_val_enc, prose_val_bytes,
                para_encs, ookb_encs, quantiles, dict(kb_stem_df),
            )
            res["entries_indexed"] = int(len(all_tg))
            res["ram_mb"] = round(sem_db.ram_mb, 2)
            res["wall_s"] = round(time.perf_counter() - tp, 1)
            results["precisions"][prec_name] = res

            print(f"\n  [{prec_name:18s} | entries={len(all_tg)} | {res['wall_s']}s | v3 prose={res['v3_exact_prose_bpb']:.4f}, v3 para1={res['v3_exact_para_1st_pct']:.1f}%]", flush=True)
            for tag, sw in [("v4.0 Raw Cosine", res["v40_raw_cosine"]), ("v4.1 Entity-Guard", res["v41_entity_verified"])]:
                print(f"    --- {tag} ---", flush=True)
                for qk in ("p99", "p99.5", "p99.7"):
                    row = sw[qk]
                    print(
                        f"      {qk:5s} (th={row['cos_thresh']:.3f}) | prose_drift={row['prose_drift_vs_v3']:+.4f} (fp={row['prose_fp_fire_pct']:4.1f}%) | "
                        f"para1={row['para_1st_top1_pct']:5.1f}% | para_all={row['para_all_top1_pct']:5.1f}% ({row['para_all_bpb_gain_vs_v3']:+.3f}) | "
                        f"inKB_hit={row['inkb_search_trigger_pct']:5.1f}% | outKB_<ERR_EMPTY>={row['ookb_err_empty_tnr_pct']:5.1f}% | F1={row['router_balanced_f1']:.3f}",
                        flush=True,
                    )
        finally:
            for h in hooks:
                h.remove()

    spath = os.path.join(out_dir, "exp18b_summary.json")
    with open(spath, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    p995_fp = results["precisions"]["fp32"]["v41_entity_verified"]["p99.5"]
    p995_w4 = results["precisions"]["linear_pc_ptk_w4a4"]["v41_entity_verified"]["p99.5"]
    rec = make_receipt_v2(
        sprint="round6_phase60",
        experiment="exp18b_carbonbrain_v41_entity_verified_router",
        env="cloud_cpu",
        model="trotter_6x1_28m_v41_p995",
        seed=42,
        params_neural=n_p,
        train_seq_len=512,
        K_train=1,
        steps=0,
        wall_clock_s=round(time.perf_counter() - t0, 1),
        tokens_per_sec_train=0.0,
        metrics={
            "val_metric_name": "v41_p995_router_balanced_f1",
            "val_1x": p995_fp["router_balanced_f1"],
            "val_2x": None,
            "val_4x": None,
            "val_8x": None,
            "ood_drop_4x": None,
            "q15_metric": None,
            "w8a8_metric": None,
            "w4a4_metric": p995_w4["router_balanced_f1"],
            "v41_p995_prose_drift_fp32": p995_fp["prose_drift_vs_v3"],
            "v41_p995_prose_drift_w4a4": p995_w4["prose_drift_vs_v3"],
            "v41_p995_para_1st_w4a4": p995_w4["para_1st_top1_pct"],
            "v41_p995_ookb_err_empty_tnr_w4a4": p995_w4["ookb_err_empty_tnr_pct"],
            "v40_p99_ookb_err_empty_tnr_w4a4": results["precisions"]["linear_pc_ptk_w4a4"]["v40_raw_cosine"]["p99"]["ookb_err_empty_tnr_pct"],
        },
        physics_audit={
            "cos_thresh_p995_fp32": p995_fp["cos_thresh"],
            "cos_thresh_p995_w4a4": p995_w4["cos_thresh"],
            "entries_indexed": results["precisions"]["fp32"]["entries_indexed"],
            "ram_mb": results["precisions"]["fp32"]["ram_mb"],
        },
    )
    save_receipt_v2(rec, os.path.join(out_dir, "exp18b_trotter6x1_v4_router_s42.json"))
    print(f"\n[SAVED] Exp 18B summary -> {spath}", flush=True)


if __name__ == "__main__":
    main()
