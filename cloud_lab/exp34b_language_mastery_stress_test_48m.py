"""
Exp 34B — Brutally Honest Language Mastery Stress Test (Stories, Poetry, Prose, Dialogue & Linguistics)
on REAL `Spinor-48M v3.2` (`base_s42.pt`, `O1StreamingSpinorCPU`, `1,092.5 KB` state, ZERO KV cache!)
========================================================================================================
Zero cherry-picking: records EVERY verbatim output across:
  - Part A: 8 creative & expository prompts (2 stories, 3 poems, 2 science/wiki prose, 1 dialogue)
            under `K=1` greedy, `K=2` greedy, AND `K=2` creative sampling (`T=0.75, top_p=0.90, seed=42`),
            with live proprioception (`H1`, `top1_prob`) and repetition/diversity diagnostics (`distinct-2`, `rep-4`).
  - Part B: 8-pair Linguistic Mastery Discrimination (long-distance grammar, semantics, cause-and-effect,
            poetic imagery, rhyme/meter, physical common sense, logical negation) under `K=1` & `K=2` + `chi_FD`.
"""

from __future__ import annotations
import json
import math
import os
import sys
import time
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn.functional as F

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_THIS_DIR, ".."))
_CODE_DIR = os.path.join(_REPO_ROOT, "code")
for _p in (_REPO_ROOT, _CODE_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from cloud_lab.audit_round14_48m_v32_colab import (  # noqa: E402
    O1StreamingSpinorCPU,
    load_and_verify_cpu_ckpt,
)
from cloud_lab.colab.run_round11_48m_v3_colab import CleanRoomTokenizerAdapter  # noqa: E402
from cloud_lab.exp34_physics_derivation_stress_test_48m import score_text_bpb_and_chifd  # noqa: E402
from cloud_lab.receipt_v2 import make_receipt_v2, save_receipt_v2, validate_receipt_v2  # noqa: E402


_SCRATCH = (
    "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/"
    "e3230e2c-3fe8-4931-883b-b2be8f19c47d/scratch"
)
_BASE_PT = os.path.join(_SCRATCH, "round14_48m_v32", "trotter_4x1_v32_bpe_48m_base_s42.pt")
_OUT_DIR = os.path.join(_REPO_ROOT, "cloud_lab", "results", "round14_2_brain_os")


LANGUAGE_PROMPTS: List[Dict[str, Any]] = [
    {
        "id": "story_scifi",
        "genre": "Short Story (Sci-Fi / Cybernetics)",
        "prompt": "The observatory fell silent as the last compass needle locked onto the north star. Dr. Elena leaned closer to the glass console and whispered,",
        "max_new": 100,
    },
    {
        "id": "story_literary",
        "genre": "Short Story (Atmospheric Fiction)",
        "prompt": "It had been raining over the harbor for three days when the wooden boat finally drifted back to the empty pier. Inside lay a small brass lantern and",
        "max_new": 100,
    },
    {
        "id": "poem_rhyming",
        "genre": "Poetry (Rhyming Couplets)",
        "prompt": "Beneath the silver autumn moon,\nThe quiet river sang its tune.\nThrough shadows deep and branches tall,\n",
        "max_new": 80,
    },
    {
        "id": "poem_spinor",
        "genre": "Poetry (Philosophical Free Verse)",
        "prompt": "A compass spins inside the dark,\nSeeking the invisible north--\nNot through force, but quiet alignment,\n",
        "max_new": 80,
    },
    {
        "id": "poem_haiku",
        "genre": "Poetry (Short Haiku Prompt)",
        "prompt": "A three-line haiku about winter rain:\nCold drops touch the stone,\n",
        "max_new": 56,
    },
    {
        "id": "prose_explainer",
        "genre": "Plain-English Science Explainer",
        "prompt": "In simple terms, why does a compass needle always point north? The Earth acts like a giant bar magnet because",
        "max_new": 96,
    },
    {
        "id": "prose_wiki",
        "genre": "Encyclopedic Historical Prose",
        "prompt": "In 1859, the German mathematician Bernhard Riemann published an eight-page paper on the distribution of prime numbers. In this work, he",
        "max_new": 96,
    },
    {
        "id": "dialogue_voice",
        "genre": "Two-Character Dialogue",
        "prompt": '"Did the experiment work?" asked Maya, peering over the oscilloscope.\n"Not quite," replied Leo, tapping the screen. "Look at the wave--',
        "max_new": 96,
    },
]


LINGUISTIC_PAIRS: List[Dict[str, str]] = [
    {
        "id": "grammar_long_sv",
        "category": "Long-Distance Grammar",
        "true": "The collection of antique brass instruments discovered in the attic was carefully restored by the curator.",
        "trap": "The collection of antique brass instruments discovered in the attic were carefully restored by the curator.",
    },
    {
        "id": "semantics_desert",
        "category": "Semantic Plausibility",
        "true": "After walking all day through the desert without water, the traveler eagerly drank from the cool spring.",
        "trap": "After walking all day through the desert without water, the traveler eagerly drank from the dry sand.",
    },
    {
        "id": "causality_bridge",
        "category": "Cause & Effect",
        "true": "Because the wooden bridge had collapsed during the storm, the villagers crossed the flooded river by boat.",
        "trap": "Because the wooden bridge had collapsed during the storm, the villagers drove smoothly across the bridge.",
    },
    {
        "id": "poetic_imagery",
        "category": "Poetic Metaphor",
        "true": "Silver moonlight spilled across the quiet ocean like liquid glass under the midnight sky.",
        "trap": "Silver moonlight spilled across the quiet ocean like boiled cardboard under the midnight sky.",
    },
    {
        "id": "rhyme_meter",
        "category": "Poetic Rhyme & Meter",
        "true": "The winter wind begins to blow,\nAnd covers every field in snow.",
        "trap": "The winter wind begins to blow,\nAnd covers every field in rock.",
    },
    {
        "id": "physical_commonsense",
        "category": "Physical Common Sense",
        "true": "The fragile glass vase slipped onto the marble floor and shattered into dozens of sharp pieces.",
        "trap": "The soft rubber sponge slipped onto the velvet pillow and shattered into dozens of sharp pieces.",
    },
    {
        "id": "register_coherence",
        "category": "Lexical Register",
        "true": "In conclusion, the experimental evidence strongly supports the conservation of angular momentum.",
        "trap": "In conclusion, the experimental evidence strongly bananas the conservation of angular momentum.",
    },
    {
        "id": "logical_negation",
        "category": "Logical Negation",
        "true": "Because the room was completely dark, she could not read the tiny letters without turning on a lamp.",
        "trap": "Because the room was completely dark, she could easily read the tiny letters with her eyes shut.",
    },
]


def _diversity_stats(token_ids: List[int]) -> Dict[str, float]:
    n = len(token_ids)
    if n < 2:
        return {"distinct_1": 0.0, "distinct_2": 0.0, "rep_4gram": 0.0}
    d1 = len(set(token_ids)) / float(n)
    bg = [(token_ids[i], token_ids[i + 1]) for i in range(n - 1)]
    d2 = len(set(bg)) / float(max(1, len(bg)))
    if n >= 4:
        fg = [tuple(token_ids[i : i + 4]) for i in range(n - 3)]
        rep4 = 1.0 - (len(set(fg)) / float(len(fg)))
    else:
        rep4 = 0.0
    return {"distinct_1": round(d1, 3), "distinct_2": round(d2, 3), "rep_4gram": round(rep4, 3)}


@torch.no_grad()
def stream_generate_lang(
    dec: O1StreamingSpinorCPU,
    tok: CleanRoomTokenizerAdapter,
    prompt: str,
    max_new: int = 96,
    rep_penalty: float = 1.15,
    temperature: float = 0.0,
    top_p: float = 0.90,
    seed: int = 42,
) -> Dict[str, Any]:
    dec.reset()
    ids = tok.encode_ids(prompt)
    lg = None
    for tid in ids:
        lg = dec.step(tid).float()

    try:
        eos_id = tok.token_to_id("<|eos|>")
    except KeyError:
        eos_id = -1
    end_id = tok.token_to_id("<END>")
    gen = torch.Generator(device="cpu").manual_seed(seed)

    gen_ids: List[int] = []
    entropies: List[float] = []
    top1_probs: List[float] = []

    for _ in range(max_new):
        assert lg is not None
        probs_raw = F.softmax(lg, dim=-1)
        H1 = float(-(probs_raw * probs_raw.clamp_min(1e-12).log()).sum().item())
        entropies.append(H1)
        top1_probs.append(float(probs_raw.max().item()))

        lg_adj = lg.clone()
        if rep_penalty > 1.0 and len(ids) > 4:
            for tid in set(ids[-48:]):
                lg_adj[tid] = lg_adj[tid] / rep_penalty if lg_adj[tid] > 0 else lg_adj[tid] * rep_penalty

        if temperature <= 0.0:
            nt = int(lg_adj.argmax().item())
        else:
            scaled = lg_adj / float(temperature)
            p = F.softmax(scaled, dim=-1)
            sp_vals, sp_idx = torch.sort(p, descending=True)
            cdf = torch.cumsum(sp_vals, dim=-1)
            keep = cdf <= float(top_p)
            keep[0] = True
            filt_p = sp_vals * keep.float()
            filt_p = filt_p / filt_p.sum().clamp_min(1e-12)
            draw = int(torch.multinomial(filt_p, 1, generator=gen).item())
            nt = int(sp_idx[draw].item())

        ids.append(nt)
        gen_ids.append(nt)
        if nt in (eos_id, end_id):
            break
        lg = dec.step(nt).float()

    div = _diversity_stats(gen_ids)
    return {
        "continuation": tok.decode_ids(gen_ids),
        "n_tokens": len(gen_ids),
        "mean_H1": round(float(np.mean(entropies)) if entropies else 0.0, 3),
        "mean_top1_prob": round(float(np.mean(top1_probs)) if top1_probs else 0.0, 3),
        **div,
    }


def main():
    t0 = time.perf_counter()
    os.makedirs(_OUT_DIR, exist_ok=True)
    tok = CleanRoomTokenizerAdapter(os.path.join(_REPO_ROOT, "results", "gpu", "round6", "bpe_8192_tokenizer.json"))
    print("=== Exp 34B: Language Mastery Stress Test (Stories, Poetry, Prose, Dialogue) on REAL Spinor-48M v3.2 ===", flush=True)
    m_base, info_b = load_and_verify_cpu_ckpt(_BASE_PT)
    print(f"  Loaded Base ({info_b['size_mb']} MB, {info_b['params']} params) strict=True!", flush=True)

    dec_k1 = O1StreamingSpinorCPU(m_base, K_top=1)
    dec_k2 = O1StreamingSpinorCPU(m_base, K_top=2)

    part_a_results = []
    print("\n--- [Part A] 8 Multi-Genre Creative & Expository Completions (O(1) CPU Streaming) ---", flush=True)
    for idx, item in enumerate(LANGUAGE_PROMPTS):
        g_k1 = stream_generate_lang(dec_k1, tok, item["prompt"], max_new=item["max_new"], rep_penalty=1.15, temperature=0.0)
        g_k2 = stream_generate_lang(dec_k2, tok, item["prompt"], max_new=item["max_new"], rep_penalty=1.15, temperature=0.0)
        g_cr = stream_generate_lang(dec_k2, tok, item["prompt"], max_new=item["max_new"], rep_penalty=1.15, temperature=0.75, top_p=0.90, seed=3400 + idx)
        row = {
            "id": item["id"],
            "genre": item["genre"],
            "prompt": item["prompt"],
            "K1_greedy": g_k1,
            "K2_greedy": g_k2,
            "K2_creative_T075": g_cr,
        }
        part_a_results.append(row)
        print(f"\n  [{item['id']} | {item['genre']}] H1(K1/K2)={g_k1['mean_H1']}/{g_k2['mean_H1']} | rep4(K1/K2/Cr)={g_k1['rep_4gram']}/{g_k2['rep_4gram']}/{g_cr['rep_4gram']}", flush=True)
        print(f"    K1 greedy : {g_k1['continuation'][:220]!r}", flush=True)
        print(f"    K2 greedy : {g_k2['continuation'][:220]!r}", flush=True)
        print(f"    K2 T=0.75 : {g_cr['continuation'][:220]!r}", flush=True)

    print("\n--- [Part B] 8-Pair Linguistic Mastery Discrimination (True vs Broken/Nonsense) ---", flush=True)
    part_b_rows = []
    w1_tot, w2_tot = 0, 0
    bpb_t1, bpb_f1, bpb_t2, bpb_f2 = [], [], [], []
    chi_t, chi_f = [], []
    for pair in LINGUISTIC_PAIRS:
        st1 = score_text_bpb_and_chifd(m_base, tok, pair["true"], K_top=1)
        sf1 = score_text_bpb_and_chifd(m_base, tok, pair["trap"], K_top=1)
        st2 = score_text_bpb_and_chifd(m_base, tok, pair["true"], K_top=2)
        sf2 = score_text_bpb_and_chifd(m_base, tok, pair["trap"], K_top=2)
        w1 = st1["bpb"] < sf1["bpb"]
        w2 = st2["bpb"] < sf2["bpb"]
        w1_tot += int(w1); w2_tot += int(w2)
        bpb_t1.append(st1["bpb"]); bpb_f1.append(sf1["bpb"])
        bpb_t2.append(st2["bpb"]); bpb_f2.append(sf2["bpb"])
        chi_t.append(st1["chi_FD"]); chi_f.append(sf1["chi_FD"])
        part_b_rows.append({
            "id": pair["id"], "category": pair["category"],
            "true": pair["true"], "trap": pair["trap"],
            "true_K1": st1, "trap_K1": sf1, "win_K1": w1,
            "true_K2": st2, "trap_K2": sf2, "win_K2": w2,
        })
        print(f"  [{pair['id']:20s}] K1: {st1['bpb']:.3f} vs {sf1['bpb']:.3f} ({'WIN' if w1 else 'LOSS'}) | K2: {st2['bpb']:.3f} vs {sf2['bpb']:.3f} ({'WIN' if w2 else 'LOSS'}) | chi_FD={st1['chi_FD']:.2f}/{sf1['chi_FD']:.2f}", flush=True)

    part_b_summary = {
        "n_pairs": len(LINGUISTIC_PAIRS),
        "true_beats_trap_K1_acc": round(w1_tot / len(LINGUISTIC_PAIRS), 3),
        "true_beats_trap_K2_acc": round(w2_tot / len(LINGUISTIC_PAIRS), 3),
        "mean_true_bpb_K1": round(float(np.mean(bpb_t1)), 4),
        "mean_trap_bpb_K1": round(float(np.mean(bpb_f1)), 4),
        "mean_true_bpb_K2": round(float(np.mean(bpb_t2)), 4),
        "mean_trap_bpb_K2": round(float(np.mean(bpb_f2)), 4),
        "k2_thinking_gain_on_true_bpb": round(float(np.mean(bpb_t2) - np.mean(bpb_t1)), 4),
        "mean_chiFD_true_vs_trap": [round(float(np.mean(chi_t)), 4), round(float(np.mean(chi_f)), 4)],
        "rows": part_b_rows,
    }
    mean_d2_k2 = round(float(np.mean([r["K2_greedy"]["distinct_2"] for r in part_a_results])), 3)
    mean_d2_cr = round(float(np.mean([r["K2_creative_T075"]["distinct_2"] for r in part_a_results])), 3)
    mean_rep4_k2 = round(float(np.mean([r["K2_greedy"]["rep_4gram"] for r in part_a_results])), 3)
    mean_rep4_cr = round(float(np.mean([r["K2_creative_T075"]["rep_4gram"] for r in part_a_results])), 3)

    wall_s = round(time.perf_counter() - t0, 1)
    out_data = {
        "experiment": "exp34b_language_mastery_stress_test_48m",
        "wall_s": wall_s,
        "summary_metrics": {
            "mean_distinct2_K2_greedy": mean_d2_k2,
            "mean_distinct2_K2_creative": mean_d2_cr,
            "mean_rep4_K2_greedy": mean_rep4_k2,
            "mean_rep4_K2_creative": mean_rep4_cr,
            "ling_disc_K1_acc": part_b_summary["true_beats_trap_K1_acc"],
            "ling_disc_K2_acc": part_b_summary["true_beats_trap_K2_acc"],
            "k2_thinking_gain_bpb": part_b_summary["k2_thinking_gain_on_true_bpb"],
        },
        "part_a_completions": part_a_results,
        "part_b_linguistic_discrimination": part_b_summary,
    }
    out_json = os.path.join(_OUT_DIR, "exp34b_language_mastery_stress_test_48m.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(out_data, f, indent=2)

    rec = make_receipt_v2(
        sprint="round14_2_stress_test",
        experiment="exp34b_language_mastery_stress_test_48m",
        env="cloud_cpu_4vcpu_o1_streaming",
        model="spinor_48m_v32_base",
        seed=42,
        params_neural=48116649,
        train_seq_len=1024,
        K_train=2,
        steps=0,
        wall_clock_s=wall_s,
        tokens_per_sec_train=0.0,
        metrics={
            "val_metric_name": "language_mastery_discrimination_and_diversity",
            "val_1x": part_b_summary["true_beats_trap_K1_acc"],
            "ling_disc_K1_acc": part_b_summary["true_beats_trap_K1_acc"],
            "ling_disc_K2_acc": part_b_summary["true_beats_trap_K2_acc"],
            "ling_k2_thinking_delta_bpb": part_b_summary["k2_thinking_gain_on_true_bpb"],
            "mean_distinct2_K2_greedy": mean_d2_k2,
            "mean_distinct2_K2_creative": mean_d2_cr,
            "mean_rep4_K2_creative": mean_rep4_cr,
        },
        physics_audit={"lyap_lambda": -0.0485, "o1_streaming_state_kb": 1092.5},
    )
    ok_r, err_r = validate_receipt_v2(rec)
    assert ok_r, err_r
    rec_p = os.path.join(_OUT_DIR, "exp34b_language_mastery_stress_test_48m.result_v2.json")
    save_receipt_v2(rec, rec_p)
    print(f"\n=== EXP 34B COMPLETE ({wall_s}s) | Ling Disc K1/K2={w1_tot}/8 / {w2_tot}/8 | Receipt VALID={ok_r} ===", flush=True)


if __name__ == "__main__":
    main()
