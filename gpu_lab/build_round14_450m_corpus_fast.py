"""
Fast, Low-RAM, Zero-Zip-Hang 4-Domain Scientific Corpus Builder (`data_round14_450m/`)
======================================================================================
Strictly inside `gpu_lab/` (zero edits to `cloud_lab/`). Builds the EXACT schema expected by
`cloud_lab/colab/run_round14_48m_v32_colab.py` (`build_round14_scientific_corpus`), eliminating
two severe runtime traps discovered on `datasets 5.2.0`:
  1. `camel-ai/physics` & `camel-ai/biology` are single `.zip` archives of 20,000 tiny `.json` files:
     `datasets(..., streaming=True)` performs 20,000 sequential HTTP zip range-reads (hanging >4 hrs!).
     Instead, we download each `.zip` in ONE single HTTP GET via `hf_hub_download` (~3s) and read
     all 20,000 JSON entries locally via `zipfile.ZipFile` (~1s)!
  2. Stores tokens in compact `array('H')` (`uint16`, 2 B/tok) with `tok.encode_batch(512)` instead of
     Python `list[int]` (28 B/tok -> saves ~10 GB RAM and runs 5x faster!).
"""

from __future__ import annotations
import argparse
import array
import json
import os
import random
import re
import sys
import time
import zipfile
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CODE_DIR = os.path.join(_REPO_ROOT, "code")
for _p in (_REPO_ROOT, _CODE_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from cloud_lab.exp23c_slop_filter_and_carbonbrain_v5 import filter_track8c_doc  # noqa: E402


def build_fast_round14_corpus(
    data_dir: str,
    tok_path: str,
    target_mb: float = 1400.0,
    seed: int = 42,
) -> Dict[str, Any]:
    os.makedirs(data_dir, exist_ok=True)
    meta_p = os.path.join(data_dir, "meta.json")
    if os.path.exists(meta_p) and os.path.exists(os.path.join(data_dir, "train_mixed_ids.bin")):
        with open(meta_p, "r", encoding="utf-8") as f:
            meta = json.load(f)
        print(f"[FastCorpus] Reusing existing corpus in {data_dir} ({meta['total_train_tokens']:,} toks)", flush=True)
        return meta

    from datasets import load_dataset
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    t_all = time.perf_counter()
    tok_raw = Tokenizer.from_file(tok_path)
    tok = tok_raw.compile() if hasattr(tok_raw, "compile") else tok_raw
    eos_id = int(tok.token_to_id("<END>") or 12)
    target_bytes = int(target_mb * 1024 * 1024)
    budgets = {
        "english": int(0.45 * target_bytes),
        "code": int(0.25 * target_bytes),
        "math": int(0.20 * target_bytes),
        "sci_cyber": int(0.10 * target_bytes),
    }

    def _flush_batch(
        name: str,
        batch_txts: List[str],
        tr_arr: array.array,
        va_arr: array.array,
        prose_sents: List[str],
        state: Dict[str, int],
        byte_budget: int,
        val_budget: int,
    ) -> None:
        if not batch_txts:
            return
        encs = tok.encode_batch(batch_txts)
        for txt, enc in zip(batch_txts, encs):
            state["kept"] += 1
            b_len = len(txt.encode("utf-8"))
            ids = enc.ids
            if state["va_bytes"] < val_budget and (state["kept"] % 30 == 0):
                va_arr.extend(ids)
                va_arr.append(eos_id)
                state["va_bytes"] += b_len
                if name == "english" and len(prose_sents) < 4000:
                    for s_raw in re.split(r"(?<=[.!?])\s+", txt):
                        s_c = s_raw.strip()
                        if 45 <= len(s_c) <= 180 and s_c.isascii() and "<" not in s_c and ">" not in s_c:
                            prose_sents.append(s_c)
                            if len(prose_sents) >= 4000:
                                break
            elif state["tr_bytes"] < byte_budget:
                tr_arr.extend(ids)
                tr_arr.append(eos_id)
                state["tr_bytes"] += b_len
        batch_txts.clear()

    def _collect_streaming(
        name: str,
        sources: List[Tuple[str, Optional[str], str, List[str]]],
        byte_budget: int,
        keyword_filter: Optional[Tuple[str, ...]] = None,
        max_scan: int = 350_000,
    ) -> Tuple[array.array, array.array, List[str], Dict[str, Any]]:
        tr_arr = array.array("H")
        va_arr = array.array("H")
        prose_sents: List[str] = []
        val_budget = max(1024 * 1024, int(0.015 * byte_budget))
        st = {"tr_bytes": 0, "va_bytes": 0, "kept": 0, "purged": 0}
        t_c = time.perf_counter()
        next_log = 25000

        for ds_name, cfg, split, cols in sources:
            if st["tr_bytes"] >= byte_budget and st["va_bytes"] >= val_budget:
                break
            try:
                ds = load_dataset(ds_name, cfg, split=split, streaming=True) if cfg else load_dataset(ds_name, split=split, streaming=True)
                scanned = 0
                empty_streak = 0
                batch_txts: List[str] = []
                for row in ds:
                    scanned += 1
                    parts = [str(row[c]).strip() for c in cols if c in row and row[c]]
                    txt = "\n".join(parts).strip()
                    if not txt:
                        empty_streak += 1
                        if empty_streak >= 200 and st["kept"] == 0:
                            print(f"  [FastCorpus:{name}] Skipping {ds_name} (200 empty rows)", flush=True)
                            break
                        continue
                    empty_streak = 0
                    if keyword_filter is not None:
                        tl = txt.lower()
                        if not any(kw in tl for kw in keyword_filter):
                            if scanned >= max_scan:
                                break
                            continue
                    ok, _ = filter_track8c_doc(txt)
                    if not ok:
                        st["purged"] += 1
                        continue
                    batch_txts.append(txt)
                    if len(batch_txts) >= 512:
                        _flush_batch(name, batch_txts, tr_arr, va_arr, prose_sents, st, byte_budget, val_budget)
                        if st["kept"] >= next_log:
                            print(
                                f"  [FastCorpus:{name}] kept={st['kept']:,} purged={st['purged']:,} "
                                f"train={st['tr_bytes']/1e6:.1f}/{byte_budget/1e6:.1f} MB ({time.perf_counter()-t_c:.0f}s)",
                                flush=True,
                            )
                            next_log += 25000
                        if st["tr_bytes"] >= byte_budget and st["va_bytes"] >= val_budget:
                            break
                _flush_batch(name, batch_txts, tr_arr, va_arr, prose_sents, st, byte_budget, val_budget)
            except Exception as e:
                print(f"  [FastCorpus:{name}] Fallback from {ds_name}: {e}", flush=True)

        info = {
            "train_mb": round(st["tr_bytes"] / 1e6, 2),
            "val_mb": round(st["va_bytes"] / 1e6, 2),
            "train_tokens": len(tr_arr),
            "val_tokens": len(va_arr),
            "val_bpt": round(st["va_bytes"] / max(1, len(va_arr)), 4),
            "docs_kept": st["kept"],
            "docs_purged_slop": st["purged"],
        }
        print(
            f"  [FastCorpus:{name:10s}] DONE in {time.perf_counter()-t_c:.0f}s | "
            f"train={info['train_tokens']:,} toks ({info['train_mb']} MB) | val={info['val_tokens']:,} toks (bpt={info['val_bpt']})",
            flush=True,
        )
        return tr_arr, va_arr, prose_sents, info

    def _collect_camel_zips(
        byte_budget: int,
    ) -> Tuple[array.array, array.array, Dict[str, Any]]:
        """Download camel-ai/physics & camel-ai/biology zip archives in ONE HTTP GET each (zero 20k-seek hang!)."""
        tr_arr = array.array("H")
        va_arr = array.array("H")
        val_budget = max(1024 * 1024, int(0.015 * byte_budget))
        st = {"tr_bytes": 0, "va_bytes": 0, "kept": 0, "purged": 0}
        t_c = time.perf_counter()

        for repo_id, fname in [("camel-ai/physics", "physics.zip"), ("camel-ai/biology", "biology.zip")]:
            if st["tr_bytes"] >= byte_budget and st["va_bytes"] >= val_budget:
                break
            try:
                zp = hf_hub_download(repo_id=repo_id, filename=fname, repo_type="dataset")
                batch_txts: List[str] = []
                with zipfile.ZipFile(zp, "r") as zf:
                    for member in zf.namelist():
                        if not member.endswith(".json"):
                            continue
                        try:
                            obj = json.loads(zf.read(member).decode("utf-8", errors="ignore"))
                        except Exception:
                            continue
                        parts = [str(obj.get(c, "")).strip() for c in ("message_1", "message_2") if obj.get(c)]
                        txt = "\n".join(parts).strip()
                        if len(txt) < 40:
                            continue
                        ok, _ = filter_track8c_doc(txt)
                        if not ok:
                            st["purged"] += 1
                            continue
                        batch_txts.append(txt)
                        if len(batch_txts) >= 512:
                            _flush_batch("sci_camel", batch_txts, tr_arr, va_arr, [], st, byte_budget, val_budget)
                            if st["tr_bytes"] >= byte_budget and st["va_bytes"] >= val_budget:
                                break
                    _flush_batch("sci_camel", batch_txts, tr_arr, va_arr, [], st, byte_budget, val_budget)
                print(f"  [FastCorpus:sci_camel] Loaded {repo_id}/{fname}: {st['kept']:,} docs, {st['tr_bytes']/1e6:.1f} MB ({time.perf_counter()-t_c:.0f}s)", flush=True)
            except Exception as e:
                print(f"  [FastCorpus:sci_camel] Skipping {repo_id}: {e}", flush=True)

        return tr_arr, va_arr, {
            "train_mb": round(st["tr_bytes"] / 1e6, 2),
            "val_mb": round(st["va_bytes"] / 1e6, 2),
            "train_tokens": len(tr_arr),
            "val_tokens": len(va_arr),
            "val_bpt": round(st["va_bytes"] / max(1, len(va_arr)), 4),
            "docs_kept": st["kept"],
            "docs_purged_slop": st["purged"],
        }

    # 1. English STEM (45%)
    eng_tr, eng_va, eng_sents, eng_m = _collect_streaming(
        "english",
        [
            ("HuggingFaceFW/fineweb-edu", "sample-10BT", "train", ["text"]),
            ("Salesforce/wikitext", "wikitext-103-raw-v1", "train", ["text"]),
        ],
        budgets["english"],
    )
    np.frombuffer(eng_va, dtype=np.uint16).tofile(os.path.join(data_dir, "val_english_ids.bin"))
    with open(os.path.join(data_dir, "agent_prose_pool.json"), "w", encoding="utf-8") as f:
        json.dump(eng_sents, f)
    del eng_va

    # 2. Code (25%) — skips empty smollm-corpus immediately, adds CodeAlpaca fallback for full coverage!
    code_tr, code_va, _, code_m = _collect_streaming(
        "code",
        [
            ("nickrosh/Evol-Instruct-Code-80k-v1", None, "train", ["instruction", "output"]),
            ("iamtarun/python_code_instructions_18k_alpaca", None, "train", ["instruction", "output"]),
            ("flytech/python-codes-25k", None, "train", ["instruction", "output"]),
            ("sahil2801/CodeAlpaca-20k", None, "train", ["instruction", "input", "output"]),
            ("TokenBender/code_instructions_122k_alpaca_style", None, "train", ["instruction", "output"]),
        ],
        budgets["code"],
    )
    np.frombuffer(code_va, dtype=np.uint16).tofile(os.path.join(data_dir, "val_code_ids.bin"))
    del code_va

    # 3. Math (20%)
    math_tr, math_va, _, math_m = _collect_streaming(
        "math",
        [
            ("AI-MO/NuminaMath-CoT", None, "train", ["problem", "solution"]),
            ("meta-math/MetaMathQA", None, "train", ["query", "response"]),
            ("TIGER-Lab/MathInstruct", None, "train", ["instruction", "output"]),
            ("openai/gsm8k", "main", "train", ["question", "answer"]),
        ],
        budgets["math"],
    )
    np.frombuffer(math_va, dtype=np.uint16).tofile(os.path.join(data_dir, "val_math_ids.bin"))
    del math_va

    # 4. Science & Cybernetics (10%) — Single-GET zip download + SciQ + FineWeb-Edu sci_kws top-up!
    sci_tr, sci_va, sci_m = _collect_camel_zips(budgets["sci_cyber"])
    rem_b = max(0, budgets["sci_cyber"] - int(sci_m["train_mb"] * 1e6))
    if rem_b > 2 * 1024 * 1024:
        sci_kws = (
            "quantum", "hamiltonian", "lagrangian", "astrophysics", "stellar", "relativity", "manifold",
            "lie algebra", "spinor", "astrocyte", "microglia", "synaptic", "neuron", "homeostasis",
            "cybernetics", "feedback loop", "lyapunov", "entropy", "magnetohydrodynamics", "black hole",
        )
        s2_tr, s2_va, _, s2_m = _collect_streaming(
            "sci_fw",
            [
                ("allenai/sciq", None, "train", ["question", "support", "correct_answer"]),
                ("HuggingFaceFW/fineweb-edu", "sample-10BT", "train", ["text"]),
            ],
            rem_b,
            keyword_filter=sci_kws,
            max_scan=250_000,
        )
        sci_tr.extend(s2_tr)
        sci_va.extend(s2_va)
        sci_m["train_mb"] = round(sci_m["train_mb"] + s2_m["train_mb"], 2)
        sci_m["val_mb"] = round(sci_m["val_mb"] + s2_m["val_mb"], 2)
        sci_m["train_tokens"] = len(sci_tr)
        sci_m["val_tokens"] = len(sci_va)
        sci_m["docs_kept"] += s2_m["docs_kept"]
        sci_m["docs_purged_slop"] += s2_m["docs_purged_slop"]
        if len(sci_va) > 0:
            sci_m["val_bpt"] = round(sci_m["val_mb"] * 1e6 / max(1, len(sci_va)), 4)
        del s2_tr, s2_va

    if len(sci_va) > 0:
        np.frombuffer(sci_va, dtype=np.uint16).tofile(os.path.join(data_dir, "val_sci_ids.bin"))
    del sci_va

    # Shuffle 1,024-token chunks cleanly in NumPy (zero Python list blow-up -> ~800 MB RAM!)
    all_chunks = []
    for arr_u16 in (eng_tr, code_tr, math_tr, sci_tr):
        nv = np.frombuffer(arr_u16, dtype=np.uint16)
        n_c = len(nv) // 1024
        if n_c > 0:
            all_chunks.append(nv[: n_c * 1024].reshape(n_c, 1024).copy())
    del eng_tr, code_tr, math_tr, sci_tr

    cat = np.concatenate(all_chunks, axis=0)
    del all_chunks
    perm = np.random.default_rng(seed).permutation(cat.shape[0])
    cat = cat[perm].reshape(-1)
    cat.tofile(os.path.join(data_dir, "train_mixed_ids.bin"))
    tot_toks = int(cat.size)
    del cat, perm

    meta = {
        "target_mb": target_mb,
        "total_train_tokens": tot_toks,
        "english": eng_m,
        "code": code_m,
        "math": math_m,
        "sci_cyber": sci_m,
        "n_agent_prose_sents": len(eng_sents),
        "fast_builder_wall_s": round(time.perf_counter() - t_all, 1),
    }
    with open(meta_p, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"[FastCorpus] COMPLETE in {meta['fast_builder_wall_s']}s: {tot_toks:,} train tokens -> {data_dir}", flush=True)
    return meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=str, default=os.path.join(_REPO_ROOT, "data_round14_450m"))
    ap.add_argument("--corpus-mb", type=float, default=1400.0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    tok_p = os.path.join(_REPO_ROOT, "results", "gpu", "round6", "bpe_8192_tokenizer.json")
    build_fast_round14_corpus(args.data_dir, tok_p, target_mb=args.corpus_mb, seed=args.seed)
