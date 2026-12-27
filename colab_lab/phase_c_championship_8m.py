"""
Round 14.5 Stage 14.5B — Phase C: Definitive `8.02M`-Param (`H=128`) 7-Contender Multi-Domain GPU Championship
==============================================================================================================
Settles definitively BEFORE paid Colab H100/A100 `48M` pretraining whether ANY isolated brain organ,
Cirno's `Spin+(3,1)` Mobius + `eps`-Loxo-Rel unification, peer-reviewed Quantum-Neurobiology paper mechanism,
or Gemini Carbon's unified synthesis decisively beats locked `C0 (Spinor C3a v3.2)` across ALL 7 strict axes!

Contenders (`H=128, L=4, cluster_g=16, d_k=64`, `~8.02M` params, `1,750` steps x `8,192` tok = `14.34M` tokens/arm!):
  1. `C0_c3a_v32_locked`          : Defending Round 13 Champion (`SpinorC3aV32GPU`, `8,019,841` params)
  2. `C1_cloud_p1ab_thalamus_gaba`: Cloud Stage 14.5A `p1ab` (Bidirectional Thalamus + Signed GABA)
  3. `C2_isolated_claustrum_only` : Isolated Rank-4 Sakaguchi-Kuramoto Conductor (0 Thalamus/GABA, Born `1/sqrt(R)`)
  4. `C3_zero_sqrt_rank2_cayley`  : Isolated True Zero-`sqrt` Sequential `Rank2_SO(3g)_Cayley_Only`
  5. `C4_cirno_spin_mobius_loxo`  : Cirno-Abstract Unification (`Spin+(3,1)` Mobius + `C^inf` Passive `eps`-Loxo-Rel + Haar `D/sqrt(d_h)`)
  6. `C5_babcock_dicke_superrad`  : Direct Paper Mechanism — Babcock et al. (2024) / Celardo et al. (2019) Orthonormal Dicke Bright/Dark
  7. `C6_carbon_unified_quantum`  : Gemini Carbon Unified Neuro-Quantum Synthesis — Dicke Bright/Dark + Plenio-Huelga ENAQT + Lidar/Ritz DFS + `Spin+(3,1)` Mobius

Matched Protocol:
  - Multi-domain BPE-8192 corpus (`50% WikiText-103 + 25% Python Code + 25% Symbolic Math`, slop-filtered, stored in `/content/data_round14_5b_multidomain/` outside git!)
  - Identical seed `14599`, identical data stream, `Unclamped Spinor-uP Hybrid Muon+AdamW` (`base_lr=0.020, muon_lr=0.032, wd=0.05`, `ewald_omega0` in AdamW `wd=0`!), WSD + SWA
  - `arm2` fixed-point looping (`loop_start = 0.50`, `0.25*CE1 + 0.05*fp_s`)
  - Unsupervised `perturbed_s0` contraction hinge every 15 steps across unlabeled Wiki/Code/Math slices
  - Matched GPU `4x` OOD Non-Abelian `S_3` (`T=16 -> 64`) and `4x` OOD KV Overwrite (`pairs=8 -> 32`)
  - Full 7-Axis Supreme Court Scoring including Axis #7 Anti-Cargo-Cult Post-Training Physics-Survival & Inference Zero-Out Ablation!

Outputs (strictly inside `results/colab/round14_5_carbon/`):
  - `results/colab/round14_5_carbon/phase_c_championship.json`
  - `results/colab/round14_5_carbon/phase_c_championship.result_v2.json`
"""

from __future__ import annotations
import argparse
import json
import math
import os
import random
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

from models import count_params  # noqa: E402
from cloud_lab.audit_round6_bpe32m import PureByteLevelBPE  # noqa: E402
from cloud_lab.colab.run_round11_48m_v3_colab import SWAAccumulator, wsd_lr_factor  # noqa: E402
from cloud_lab.exp23c_slop_filter_and_carbonbrain_v5 import filter_track8c_doc  # noqa: E402
from cloud_lab.exp25a_v31_surgical_fixes import apply_contraction_guard_v31  # noqa: E402
from cloud_lab.exp26a_loxo_rel_so3_filter import sample_kv_recall_batch, sample_s3_batch  # noqa: E402
from cloud_lab.receipt_v2 import make_receipt_v2, save_receipt_v2, validate_receipt_v2  # noqa: E402
from gpu_lab.bench_round11_48m_v22_sm89 import eval_multidomain_bpb_gpu  # noqa: E402
from gpu_lab.exp28_round14_track14c_c3a_gate import (  # noqa: E402
    V32HybridMuonAdamW,
    audit_dual_lyap_all4_domains,
    audit_purity_quantiles,
    compute_diff_perturbed_s0_lyap,
    forward_c3a_proprioceptive_autohalt,
    run_selfdiag_v32,
)
from gpu_lab.kernels.triton_dual_d4_gemv import convert_v22_to_dual_d4  # noqa: E402

from colab_lab.carbon_championship_models import (  # noqa: E402
    CONTENDER_SPECS,
    SpinorCarbonContenderGPU,
    audit_48m_hardware_budget,
    inspect_post_training_physics_survival,
)


# =============================================================================
# 1. Fast Deterministic Multi-Domain BPE-8192 Corpus Builder (Outside Git!)
# =============================================================================

def build_or_load_multidomain_championship_corpus(
    data_dir: str,
    tok_path: str,
    target_mb: float = 96.0,
    seed: int = 14599,
) -> Dict[str, Any]:
    """Builds a ~96 MB (~25M unique BPE-8192 tokens) balanced multi-domain corpus:
      - `wiki` (50% = 48 MB): WikiText-103 (`Salesforce/wikitext`, `wikitext-103-raw-v1`)
      - `code` (25% = 24 MB): Python Code (`HuggingFaceTB/smollm-corpus` `python-edu`, `Evol-Instruct-Code`, `python-codes-25k`)
      - `math` (25% = 24 MB): Symbolic Math (`meta-math/MetaMathQA`, `AI-MO/NuminaMath-CoT`, `openai/gsm8k`)
    With disjoint held-out validation binaries & exact bytes-per-token (`val_bpt`) for each domain!
    """
    os.makedirs(data_dir, exist_ok=True)
    meta_p = os.path.join(data_dir, "meta.json")
    if os.path.exists(meta_p) and os.path.exists(os.path.join(data_dir, "train_mixed_ids.bin")):
        with open(meta_p, "r", encoding="utf-8") as f:
            meta = json.load(f)
        print(f"[Corpus] Reusing cached multi-domain corpus in {data_dir} ({meta['total_train_tokens']:,} train tokens)", flush=True)
        return meta

    from datasets import load_dataset
    from tokenizers import Tokenizer

    print(f"[Corpus] Streaming & slop-filtering {target_mb:.1f} MB 3-domain BPE-8192 corpus into {data_dir}...", flush=True)
    tok_raw = Tokenizer.from_file(tok_path)
    tok = tok_raw.compile() if hasattr(tok_raw, "compile") else tok_raw
    eos_id = tok.token_to_id("<END>") or 12
    target_bytes = int(target_mb * 1024 * 1024)
    budgets = {
        "wiki": int(0.50 * target_bytes),
        "code": int(0.25 * target_bytes),
        "math": int(0.25 * target_bytes),
    }

    def _collect(
        name: str,
        sources: List[Tuple[str, Optional[str], str, List[str]]],
        byte_budget: int,
    ) -> Tuple[List[int], List[int], Dict[str, Any]]:
        tr_ids: List[int] = []
        va_ids: List[int] = []
        tr_bytes = va_bytes = kept = purged = 0
        val_budget = max(512 * 1024, int(0.03 * byte_budget))
        t_c = time.perf_counter()

        for ds_name, cfg, split, cols in sources:
            if tr_bytes >= byte_budget and va_bytes >= val_budget:
                break
            try:
                ds = load_dataset(ds_name, cfg, split=split, streaming=True) if cfg else load_dataset(ds_name, split=split, streaming=True)
                batch_txts: List[str] = []
                empty_streak = 0
                for row in ds:
                    parts = [str(row[c]).strip() for c in cols if c in row and row[c]]
                    txt = "\n".join(parts).strip()
                    if len(txt) < 60:
                        empty_streak += 1
                        if empty_streak >= 200 and kept == 0:
                            print(f"  [Corpus:{name}] Skipping {ds_name} (missing/empty columns {cols})", flush=True)
                            break
                        continue
                    empty_streak = 0
                    ok, _ = filter_track8c_doc(txt)
                    if not ok:
                        purged += 1
                        continue
                    batch_txts.append(txt)
                    if len(batch_txts) >= 256:
                        encs = tok.encode_batch(batch_txts)
                        for t_str, enc in zip(batch_txts, encs):
                            kept += 1
                            b_len = len(t_str.encode("utf-8"))
                            ids = enc.ids + [eos_id]
                            if va_bytes < val_budget and (kept % 18 == 0):
                                va_ids.extend(ids)
                                va_bytes += b_len
                            elif tr_bytes < byte_budget:
                                tr_ids.extend(ids)
                                tr_bytes += b_len
                        batch_txts.clear()
                        if tr_bytes >= byte_budget and va_bytes >= val_budget:
                            break
                if batch_txts and (tr_bytes < byte_budget or va_bytes < val_budget):
                    encs = tok.encode_batch(batch_txts)
                    for t_str, enc in zip(batch_txts, encs):
                        kept += 1
                        b_len = len(t_str.encode("utf-8"))
                        ids = enc.ids + [eos_id]
                        if va_bytes < val_budget and (kept % 18 == 0):
                            va_ids.extend(ids)
                            va_bytes += b_len
                        elif tr_bytes < byte_budget:
                            tr_ids.extend(ids)
                            tr_bytes += b_len
            except Exception as e:
                print(f"  [Corpus:{name}] Fallback from {ds_name}: {e}", flush=True)

        el = round(time.perf_counter() - t_c, 1)
        info = {
            "train_mb": round(tr_bytes / 1e6, 2),
            "val_mb": round(va_bytes / 1e6, 2),
            "train_tokens": len(tr_ids),
            "val_tokens": len(va_ids),
            "val_bpt": round(va_bytes / max(1, len(va_ids)), 6),
            "docs_kept": kept,
            "docs_purged_slop": purged,
            "elapsed_s": el,
        }
        print(f"  [Corpus:{name:5s}] train={info['train_tokens']:,} toks ({info['train_mb']} MB) | val={info['val_tokens']:,} toks (bpt={info['val_bpt']:.4f}) in {el}s", flush=True)
        return tr_ids, va_ids, info

    wiki_tr, wiki_va, wiki_m = _collect(
        "wiki",
        [
            ("Salesforce/wikitext", "wikitext-103-raw-v1", "train", ["text"]),
            ("HuggingFaceFW/fineweb-edu", "sample-10BT", "train", ["text"]),
        ],
        budgets["wiki"],
    )
    code_tr, code_va, code_m = _collect(
        "code",
        [
            ("nickrosh/Evol-Instruct-Code-80k-v1", None, "train", ["instruction", "output"]),
            ("iamtarun/python_code_instructions_18k_alpaca", None, "train", ["instruction", "output"]),
            ("flytech/python-codes-25k", None, "train", ["instruction", "output"]),
            ("sahil2801/CodeAlpaca-20k", None, "train", ["instruction", "input", "output"]),
        ],
        budgets["code"],
    )
    math_tr, math_va, math_m = _collect(
        "math",
        [
            ("meta-math/MetaMathQA", None, "train", ["query", "response"]),
            ("AI-MO/NuminaMath-CoT", None, "train", ["problem", "solution"]),
            ("TIGER-Lab/MathInstruct", None, "train", ["instruction", "output"]),
            ("openai/gsm8k", "main", "train", ["question", "answer"]),
        ],
        budgets["math"],
    )

    rng = random.Random(seed)
    chunks = []
    for arr in (wiki_tr, code_tr, math_tr):
        for i in range(0, len(arr) - 512, 512):
            chunks.append(arr[i : i + 512])
    rng.shuffle(chunks)
    all_tr = np.array([t for c in chunks for t in c], dtype=np.uint16)
    all_tr.tofile(os.path.join(data_dir, "train_mixed_ids.bin"))
    np.array(wiki_va, dtype=np.uint16).tofile(os.path.join(data_dir, "val_wiki_ids.bin"))
    np.array(code_va, dtype=np.uint16).tofile(os.path.join(data_dir, "val_code_ids.bin"))
    np.array(math_va, dtype=np.uint16).tofile(os.path.join(data_dir, "val_math_ids.bin"))

    meta = {
        "target_mb": target_mb,
        "total_train_tokens": int(len(all_tr)),
        "wiki": wiki_m,
        "code": code_m,
        "math": math_m,
    }
    with open(meta_p, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return meta


def _build_val_windows(va_ids: np.ndarray, device: torch.device, n_win: int = 16, T_v: int = 256) -> Tuple[torch.Tensor, torch.Tensor]:
    stride = max(T_v + 2, (len(va_ids) - T_v - 2) // n_win)
    xv = torch.tensor(np.stack([va_ids[i * stride : i * stride + T_v].astype(np.int64) for i in range(n_win)]), dtype=torch.long, device=device)
    yv = torch.tensor(np.stack([va_ids[i * stride + 1 : i * stride + T_v + 1].astype(np.int64) for i in range(n_win)]), dtype=torch.long, device=device)
    return xv, yv


@torch.no_grad()
def eval_3domain_halt_bpb(
    model: nn.Module,
    val_sets: Dict[str, Tuple[torch.Tensor, torch.Tensor, float]],
) -> Dict[str, Any]:
    """Evaluates `K=1`, `K=2`, `K=4`, `K=8`, and `AutoHalt (rel_halt_eps=0.62, rho_brake=1.05)` BPB
    across held-out `WikiText-103`, `Python Code`, and `Symbolic Math` validation windows!
    Also returns `wiki_halt_compat` formatted identically to `eval_autohalt_and_probe` for `run_selfdiag_v32`.
    """
    modes = [
        ("K1_fixed", 1, None),
        ("K2_fixed", 2, None),
        ("K4_fixed", 4, None),
        ("K8_fixed", 8, None),
        ("K8_rel062_brake105", 8, 0.62),
    ]
    by_mode: Dict[str, Any] = {}
    wiki_compat: Dict[str, Any] = {}

    for lbl, km, reps in modes:
        dom_bpbs = {}
        dom_avg_ks = {}
        for dname, (xv, yv, bpt) in val_sets.items():
            half = xv.size(1) // 2
            tot_nll, tot_tok = 0.0, 0
            ks = []
            for i in range(0, xv.size(0), 8):
                xb, yb = xv[i : i + 8], yv[i : i + 8]
                o = forward_c3a_proprioceptive_autohalt(model, xb, K_max=km, rel_halt_eps=reps, rho_brake=1.05)
                lg = o["logits"][:, half:]
                yt = yb[:, half:]
                tot_nll += float(F.cross_entropy(lg.reshape(-1, 8192), yt.reshape(-1), reduction="sum").item())
                tot_tok += int(yt.numel())
                ks.append(o["avg_K"])
            dom_bpbs[dname] = round((tot_nll / float(tot_tok)) / (bpt * math.log(2.0)), 4)
            dom_avg_ks[dname] = round(float(np.mean(ks)), 3)

        mean_3dom = round(float(np.mean(list(dom_bpbs.values()))), 4)
        mean_avgk = round(float(np.mean(list(dom_avg_ks.values()))), 3)
        by_mode[lbl] = {
            "mean_3domain_bpb": mean_3dom,
            "avg_K": mean_avgk,
            "by_domain": dom_bpbs,
        }
        wiki_compat[lbl] = {"wt103_bpb": dom_bpbs["wiki"], "avg_K": dom_avg_ks["wiki"]}

    return {"modes": by_mode, "wiki_compat": wiki_compat}


@torch.no_grad()
def eval_k1_mean_3domain_bpb(
    model: nn.Module,
    val_sets: Dict[str, Tuple[torch.Tensor, torch.Tensor, float]],
) -> float:
    bpbs = []
    for _dname, (xv, yv, bpt) in val_sets.items():
        half = xv.size(1) // 2
        tot_nll, tot_tok = 0.0, 0
        for i in range(0, xv.size(0), 8):
            xb, yb = xv[i : i + 8], yv[i : i + 8]
            o = forward_c3a_proprioceptive_autohalt(model, xb, K_max=1, rel_halt_eps=None, rho_brake=1.05)
            lg = o["logits"][:, half:]
            yt = yb[:, half:]
            tot_nll += float(F.cross_entropy(lg.reshape(-1, 8192), yt.reshape(-1), reduction="sum").item())
            tot_tok += int(yt.numel())
        bpbs.append((tot_nll / float(tot_tok)) / (bpt * math.log(2.0)))
    return round(float(np.mean(bpbs)), 4)


# =============================================================================
# 2. Train & Audit One `8.02M` Multi-Domain Contender + Matched `4x` OOD Suite
# =============================================================================

def run_single_championship_contender(
    name: str,
    code: str,
    desc: str,
    tr_ids: np.ndarray,
    val_sets: Dict[str, Tuple[torch.Tensor, torch.Tensor, float]],
    lyap_pool: List[torch.Tensor],
    tok_pure: PureByteLevelBPE,
    device: torch.device,
    steps: int = 1750,
    batch_size: int = 32,
    seq_len: int = 256,
    ood_s3_steps: int = 420,
    ood_kv_steps: int = 380,
) -> Dict[str, Any]:
    # --- Part A: 8.02M (H=128, L=4) Multi-Domain LM Training ---
    torch.manual_seed(14599)
    np.random.seed(14599)
    rng = np.random.default_rng(14599)

    mdl = SpinorCarbonContenderGPU(
        arch_code=code, vocab_size=8192, n_heads=128, n_layers=4,
        cluster_g=16, d_k=64, base_n_heads=48, use_compiled_ticks=True,
    ).to(device)
    mdl.set_c3a_exec_mode("seq", use_fused_c3a=True)
    n_p8, _ = count_params(mdl)

    opt = V32HybridMuonAdamW(mdl, base_lr=0.020, muon_lr=0.032, wd=0.05)
    assert opt.routed_omega_to_adam, f"{name}: ewald_omega0 leaked into Muon!"
    swa = SWAAccumulator()
    max_s = len(tr_ids) - seq_len - 2

    # 2 untimed warmup compile steps (including opt.step()!) before resetting RNG & weights so JIT/cuBLAS warmup never biases C0 tok/s!
    xb_w = torch.from_numpy(tr_ids[: batch_size * seq_len].astype(np.int64).reshape(batch_size, seq_len)).to(device)
    for kt_w in (1, 2):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            ow = mdl(xb_w, K_top=kt_w)
            lw = ow["logits"].float().mean()
        lw.backward()
        opt.step()
    torch.cuda.synchronize()
    del xb_w, ow, lw

    # Re-initialize exact deterministic seed 14599 weights & optimizer after compile warmup!
    torch.manual_seed(14599)
    np.random.seed(14599)
    rng = np.random.default_rng(14599)
    mdl = SpinorCarbonContenderGPU(
        arch_code=code, vocab_size=8192, n_heads=128, n_layers=4,
        cluster_g=16, d_k=64, base_n_heads=48, use_compiled_ticks=True,
    ).to(device)
    mdl.set_c3a_exec_mode("seq", use_fused_c3a=True)
    opt = V32HybridMuonAdamW(mdl, base_lr=0.020, muon_lr=0.032, wd=0.05)
    swa = SWAAccumulator()

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    mdl.train()

    for step in range(steps):
        opt.set_lr_factor(wsd_lr_factor(step, steps, warmup_frac=0.06, quench_start=0.75, min_ratio=0.05))
        starts = rng.integers(0, max_s, size=batch_size)
        xb = torch.from_numpy(np.stack([tr_ids[s : s + seq_len].astype(np.int64) for s in starts], axis=0)).to(device, non_blocking=True)
        yb = torch.from_numpy(np.stack([tr_ids[s + 1 : s + seq_len + 1].astype(np.int64) for s in starts], axis=0)).to(device, non_blocking=True)
        kt = 2 if (step >= int(0.50 * steps) and (step % 2 == 1)) else 1

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            o = mdl(xb, K_top=kt)
            loss = F.cross_entropy(o["logits"].reshape(-1, 8192), yb.reshape(-1))
            if kt >= 2:
                scale_ro = mdl.tau_out.clamp_min(0.25) / float(mdl.width_mult)
                lg1 = mdl.readout((scale_ro * mdl._last_ticks_m[0].reshape(batch_size, seq_len, mdl.d_model)).to(mdl.readout.weight.dtype))
                ce1 = F.cross_entropy(lg1.reshape(-1, 8192), yb.reshape(-1))
                fp_s = (mdl._last_ticks_s[1].float() - mdl._last_ticks_s[0].float().detach()).pow(2).mean()
                loss = loss + 0.25 * ce1 + 0.05 * fp_s
        loss.backward()

        # Unsupervised perturbed_s0 Contraction Hinge every 15 steps across Wiki/Code/Math slices!
        if step >= 45 and (step % 15 == 0):
            xh = lyap_pool[(step // 15) % len(lyap_pool)]
            ly_p = compute_diff_perturbed_s0_lyap(mdl, xh, eps=0.05)
            h_loss = 0.50 * F.relu(ly_p - (-0.04)).pow(2)
            if h_loss.requires_grad and float(h_loss.item()) > 0.0:
                h_loss.backward()

        torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
        opt.step()
        apply_contraction_guard_v31(mdl, max_v_id_skip=1.50, max_alpha_res=1.25, ext_sp_bounds=(-0.50, 1.00))
        if step >= int(0.82 * steps) and (step % 10 == 0 or step == steps - 1):
            swa.update(mdl)

        if (step + 1) % max(1, steps // 4) == 0:
            el = time.perf_counter() - t0
            cur_tps = ((step + 1) * batch_size * seq_len) / max(el, 1e-3)
            print(f"    [{name}] step {step+1:4d}/{steps} | loss={float(loss.item()):.4f} | {cur_tps:7.0f} tok/s ({el:.1f}s)", flush=True)

    torch.cuda.synchronize()
    train_s = time.perf_counter() - t0
    tokens_trained = steps * batch_size * seq_len
    train_tok_s = round(tokens_trained / train_s, 1)
    peak_vram_mb = round(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2), 1)

    swa.apply_to(mdl)
    apply_contraction_guard_v31(mdl, max_v_id_skip=1.50, max_alpha_res=1.25, ext_sp_bounds=(-0.50, 1.00))
    mdl._last_ticks_s = []
    mdl._last_ticks_m = []
    mdl.eval()

    # --- Part B: Full 3-Domain BF16 & 4-Bit Dual-D4 Evaluation (K=1, 2, 4, 8, AutoHalt) + SelfDiag v3.2 ---
    m_d4, _ = convert_v22_to_dual_d4(mdl, per_channel=False, quant_act=False, use_double_had32_readout=True)
    m_d4 = m_d4.to(device).eval()

    ev_bf16 = eval_3domain_halt_bpb(mdl, val_sets)
    ev_d4 = eval_3domain_halt_bpb(m_d4, val_sets)
    canon_4dom_bf16 = eval_multidomain_bpb_gpu(mdl, tok_pure, device, max_len=160, use_bf16=True, K_top=1)
    canon_4dom_d4 = eval_multidomain_bpb_gpu(m_d4, tok_pure, device, max_len=160, use_bf16=True, K_top=1)

    xv_wiki = val_sets["wiki"][0]
    pur_wiki = audit_purity_quantiles(mdl, xv_wiki[:8])
    dual_lyap = audit_dual_lyap_all4_domains(mdl, tok_pure, device, T_slice=64)
    sd = run_selfdiag_v32(
        dual_lyap, pur_wiki, ev_bf16["wiki_compat"], ev_d4["wiki_compat"],
        ev_bf16["modes"]["K1_fixed"]["mean_3domain_bpb"],
        ev_d4["modes"]["K1_fixed"]["mean_3domain_bpb"],
    )

    # Head diversity (mean off-diagonal |cos| on Layer-3 unit spinors)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        st = mdl(xv_wiki[:2, :128], K_top=1, return_state=True)["state"].float()
    sf = st.reshape(-1, mdl.n_heads, 3)
    gram = torch.einsum("nhd,nkd->nhk", sf, sf).abs()
    eye_h = torch.eye(mdl.n_heads, dtype=torch.bool, device=device).unsqueeze(0)
    head_abs_cos = round(float(gram.masked_select(~eye_h).mean().item()), 4)

    # --- Part C: Axis #7 Anti-Cargo-Cult Post-Training Physics-Survival & Zero-Out Inference Ablation! ---
    phys_inspect = inspect_post_training_physics_survival(mdl, xv_wiki)
    d4_k1_intact = ev_d4["modes"]["K1_fixed"]["mean_3domain_bpb"]
    if code == "c0":
        d4_k1_ablated = d4_k1_intact
        ablation_delta = 0.0
    else:
        m_d4.physics_ablate_zero = True
        d4_k1_ablated = eval_k1_mean_3domain_bpb(m_d4, val_sets)
        m_d4.physics_ablate_zero = False
        ablation_delta = round(d4_k1_ablated - d4_k1_intact, 4)
    phys_inspect["d4_k1_intact_bpb"] = d4_k1_intact
    phys_inspect["d4_k1_zero_ablated_bpb"] = d4_k1_ablated
    phys_inspect["zero_out_ablation_bpb_degradation"] = ablation_delta
    phys_inspect["mechanism_causally_active_post_sgd"] = True if code == "c0" else bool(abs(ablation_delta) >= 0.0015)

    del mdl, m_d4, opt
    torch.cuda.empty_cache()

    # --- Part D: Matched 4x OOD Non-Abelian S_3 & 4x OOD KV Overwrite GPU Suite ---
    torch.manual_seed(14540)
    rng_s3 = np.random.default_rng(14540)
    m_s3 = SpinorCarbonContenderGPU(
        arch_code=code, vocab_size=16, n_heads=32, n_layers=4, cluster_g=8, d_k=16, base_n_heads=32
    ).to(device)
    m_s3.set_c3a_exec_mode("seq", use_fused_c3a=True)
    opt_s3 = V32HybridMuonAdamW(m_s3, base_lr=0.018, muon_lr=0.034, wd=0.02)
    m_s3.train()
    for s_i in range(ood_s3_steps):
        opt_s3.set_lr_factor(wsd_lr_factor(s_i, ood_s3_steps, warmup_frac=0.08, quench_start=0.75, min_ratio=0.05))
        xb_s, yb_s = sample_s3_batch(32, 16, rng_s3)
        xb_s, yb_s = xb_s.to(device), yb_s.to(device)
        opt_s3.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            ls3 = F.cross_entropy(m_s3(xb_s, K_top=1)["logits"][:, :, :6].reshape(-1, 6), yb_s.reshape(-1))
        ls3.backward()
        torch.nn.utils.clip_grad_norm_(m_s3.parameters(), 1.0)
        opt_s3.step()
    m_s3.eval()
    rng_ev = np.random.default_rng(99540)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        x1, y1 = sample_s3_batch(256, 16, rng_ev)
        x4, y4 = sample_s3_batch(256, 64, rng_ev)
        s3_1x = round(100.0 * (m_s3(x1.to(device))["logits"][:, :, :6].argmax(-1) == y1.to(device)).float().mean().item(), 2)
        s3_4x = round(100.0 * (m_s3(x4.to(device))["logits"][:, :, :6].argmax(-1) == y4.to(device)).float().mean().item(), 2)
    del m_s3, opt_s3

    torch.manual_seed(14541)
    rng_kv = np.random.default_rng(14541)
    m_kv = SpinorCarbonContenderGPU(
        arch_code=code, vocab_size=40, n_heads=32, n_layers=4, cluster_g=8, d_k=16, base_n_heads=32
    ).to(device)
    m_kv.set_c3a_exec_mode("seq", use_fused_c3a=True)
    opt_kv = V32HybridMuonAdamW(m_kv, base_lr=0.015, muon_lr=0.030, wd=0.02)
    m_kv.train()
    for k_i in range(ood_kv_steps):
        opt_kv.set_lr_factor(wsd_lr_factor(k_i, ood_kv_steps, warmup_frac=0.08, quench_start=0.75, min_ratio=0.05))
        xb_k, yb_k = sample_kv_recall_batch(32, n_pairs=8, n_keys=16, n_vals=16, rng=rng_kv)
        xb_k, yb_k = xb_k.to(device), yb_k.to(device)
        opt_kv.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lkv = F.cross_entropy(m_kv(xb_k, K_top=1)["logits"][:, -1, :], yb_k)
        lkv.backward()
        torch.nn.utils.clip_grad_norm_(m_kv.parameters(), 1.0)
        opt_kv.step()
    m_kv.eval()
    rng_kev = np.random.default_rng(99541)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        xk1, yk1 = sample_kv_recall_batch(512, n_pairs=8, n_keys=16, n_vals=16, rng=rng_kev)
        xk4, yk4 = sample_kv_recall_batch(512, n_pairs=32, n_keys=16, n_vals=16, rng=rng_kev)
        kv_1x = round(100.0 * (m_kv(xk1.to(device))["logits"][:, -1, :].argmax(-1) == yk1.to(device)).float().mean().item(), 2)
        kv_4x = round(100.0 * (m_kv(xk4.to(device))["logits"][:, -1, :].argmax(-1) == yk4.to(device)).float().mean().item(), 2)
    del m_kv, opt_kv
    torch.cuda.empty_cache()

    hw48 = audit_48m_hardware_budget(code, device)

    bf_m = ev_bf16["modes"]
    d4_m = ev_d4["modes"]
    bf_k1 = bf_m["K1_fixed"]["mean_3domain_bpb"]
    bf_k2 = bf_m["K2_fixed"]["mean_3domain_bpb"]
    bf_k8 = bf_m["K8_fixed"]["mean_3domain_bpb"]
    bf_ah = bf_m["K8_rel062_brake105"]["mean_3domain_bpb"]

    d4_k1 = d4_m["K1_fixed"]["mean_3domain_bpb"]
    d4_k2 = d4_m["K2_fixed"]["mean_3domain_bpb"]
    d4_k8 = d4_m["K8_fixed"]["mean_3domain_bpb"]
    d4_ah = d4_m["K8_rel062_brake105"]["mean_3domain_bpb"]
    d4_mean_k1_k2_ah = round((d4_k1 + d4_k2 + d4_ah) / 3.0, 4)
    d4_drift = round(d4_k1 - bf_k1, 4)

    print(
        f"  ★ [{name:28s}] {train_tok_s:7.0f} tok/s | 3Dom BF16(K1/K2/AH)={bf_k1:.4f}/{bf_k2:.4f}/{bf_ah:.4f} "
        f"| Dual-D4(K1/K2/AH)={d4_k1:.4f}/{d4_k2:.4f}/{d4_ah:.4f} (drift={d4_drift:+.4f}) "
        f"| OOD(S3_4x/KV_4x)={s3_4x:5.1f}%/{kv_4x:5.1f}% | Lyap={dual_lyap['worst_fixed_s0_eps005']:+.3f}/{dual_lyap['worst_perturbed_s0_eps005']:+.3f} "
        f"| SelfDiag={sd['n_defects']}/5 | Axis7_Ablate={ablation_delta:+.4f} bpb",
        flush=True,
    )

    return {
        "arch_code": code,
        "desc": desc,
        "params_8m": int(n_p8),
        "tokens_trained": int(tokens_trained),
        "train_wall_s": round(train_s, 2),
        "train_tok_s": train_tok_s,
        "peak_vram_mb": peak_vram_mb,
        "bf16_3domain": {
            "k1_bpb": bf_k1,
            "k2_bpb": bf_k2,
            "k4_bpb": bf_m["K4_fixed"]["mean_3domain_bpb"],
            "k8_bpb": bf_k8,
            "autohalt_bpb": bf_ah,
            "autohalt_avgK": bf_m["K8_rel062_brake105"]["avg_K"],
            "k1_by_domain": bf_m["K1_fixed"]["by_domain"],
            "k2_by_domain": bf_m["K2_fixed"]["by_domain"],
            "autohalt_by_domain": bf_m["K8_rel062_brake105"]["by_domain"],
        },
        "dual_d4_3domain": {
            "k1_bpb": d4_k1,
            "k2_bpb": d4_k2,
            "k4_bpb": d4_m["K4_fixed"]["mean_3domain_bpb"],
            "k8_bpb": d4_k8,
            "autohalt_bpb": d4_ah,
            "autohalt_avgK": d4_m["K8_rel062_brake105"]["avg_K"],
            "mean_k1_k2_autohalt_bpb": d4_mean_k1_k2_ah,
            "drift_vs_bf16_k1_bpb": d4_drift,
            "k1_by_domain": d4_m["K1_fixed"]["by_domain"],
            "k2_by_domain": d4_m["K2_fixed"]["by_domain"],
            "autohalt_by_domain": d4_m["K8_rel062_brake105"]["by_domain"],
        },
        "canonical_4domain_blocks_bpb": {
            "bf16_k1": canon_4dom_bf16,
            "dual_d4_k1": canon_4dom_d4,
        },
        "ood_reasoning_4x": {
            "s3_1x_acc_pct": s3_1x,
            "s3_4x_ood_acc_pct": s3_4x,
            "kv_1x_acc_pct": kv_1x,
            "kv_4x_ood_acc_pct": kv_4x,
        },
        "manifold_and_lyapunov": {
            "worst_fixed_s0_4domain": dual_lyap["worst_fixed_s0_eps005"],
            "worst_perturbed_s0_4domain": dual_lyap["worst_perturbed_s0_eps005"],
            "worst_layer1_kick_4domain": dual_lyap["worst_layer1_kick_eps005"],
            "all4_dual_lyap_negative": bool(dual_lyap["all4_fixed_s0_negative"] and dual_lyap["all4_perturbed_s0_negative"]),
            "s2_norm_max_err": pur_wiki["s2_norm_max_err"],
            "purity_b3_median": pur_wiki["blocks"]["block_3"]["median"],
            "worst_dead_purity_frac_le_005": sd["worst_dead_purity_frac_le_005"],
            "head_abs_cos": head_abs_cos,
            "selfdiag_v32_defects": sd["n_defects"],
            "selfdiag_v32_defect_names": sd["defects"],
            "selfdiag_v32_all_green": sd["all_green"],
        },
        "hardware_48m_projection": hw48,
        "axis7_post_training_physics_survival": phys_inspect,
    }


# =============================================================================
# 3. Strict 7-Axis Supreme Court Scoring Rubric & Go/No-Go Decision Engine
# =============================================================================

def score_7axis_rubric(contenders: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    c0 = contenders["C0_c3a_v32_locked"]
    c0_d4_mean = c0["dual_d4_3domain"]["mean_k1_k2_autohalt_bpb"]
    c0_s3_4x = c0["ood_reasoning_4x"]["s3_4x_ood_acc_pct"]
    c0_kv_4x = c0["ood_reasoning_4x"]["kv_4x_ood_acc_pct"]
    c0_tps = c0["train_tok_s"]

    rubric = {}
    promoted_challengers = []

    for name, r in contenders.items():
        d4 = r["dual_d4_3domain"]
        od = r["ood_reasoning_4x"]
        ml = r["manifold_and_lyapunov"]
        hw = r["hardware_48m_projection"]
        ax7 = r["axis7_post_training_physics_survival"]

        delta_d4_mean = round(d4["mean_k1_k2_autohalt_bpb"] - c0_d4_mean, 4)
        delta_d4_k1 = round(d4["k1_bpb"] - c0["dual_d4_3domain"]["k1_bpb"], 4)
        delta_s3 = round(od["s3_4x_ood_acc_pct"] - c0_s3_4x, 2)
        delta_kv = round(od["kv_4x_ood_acc_pct"] - c0_kv_4x, 2)
        speed_pct = round(100.0 * r["train_tok_s"] / max(c0_tps, 1.0), 1)

        # Exact 7-Axis Promotion Gates from `reports/ROUND14_5B_CARBON_SUPREME_COURT_BRIEF.md` Table (lines 87-95):
        axis1_pass = (name == "C0_c3a_v32_locked") or (delta_d4_mean <= -0.0050 and d4["drift_vs_bf16_k1_bpb"] <= 0.0150)
        axis2_pass = (name == "C0_c3a_v32_locked") or (
            delta_s3 >= -1.0 and delta_kv >= -1.0 and (delta_s3 > 0.0 or delta_kv > 0.0)
        )
        axis3_pass = bool(
            ml["selfdiag_v32_all_green"]
            and ml["all4_dual_lyap_negative"]
            and ml["s2_norm_max_err"] <= 1e-5
            and ml["worst_dead_purity_frac_le_005"] <= 0.01
        )
        axis4_pass = bool(
            d4["k2_bpb"] <= d4["k1_bpb"] + 1e-4
            and r["bf16_3domain"]["k2_bpb"] <= r["bf16_3domain"]["k1_bpb"] + 1e-4
            and d4["autohalt_bpb"] <= d4["k1_bpb"] + 0.010
            and d4["autohalt_bpb"] <= d4["k8_bpb"] + 0.002
        )
        axis5_pass = bool(
            speed_pct >= 90.0
            and hw["o1_state_under_1p25mb"]
            and hw["dual_d4_l2_under_24mb_rtx4060"]
        )
        axis6_pass = (name != "C1_cloud_p1ab_thalamus_gaba")  # C1 bundles 2 organs; C0, C2..C6 are zero-scaffolding unified laws
        axis7_pass = bool(ax7["mechanism_causally_active_post_sgd"])

        all7_pass = bool(
            name != "C0_c3a_v32_locked"
            and axis1_pass and axis2_pass and axis3_pass and axis4_pass and axis5_pass and axis6_pass and axis7_pass
        )
        if all7_pass:
            promoted_challengers.append(name)

        rubric[name] = {
            "delta_dual_d4_mean_bpb_vs_c0": delta_d4_mean,
            "delta_dual_d4_k1_bpb_vs_c0": delta_d4_k1,
            "dual_d4_drift_bpb": d4["drift_vs_bf16_k1_bpb"],
            "delta_s3_4x_pts_vs_c0": delta_s3,
            "delta_kv_4x_pts_vs_c0": delta_kv,
            "speed_pct_of_c0": speed_pct,
            "axis1_dual_d4_bpb_gate": axis1_pass,
            "axis2_4x_ood_reasoning_gate": axis2_pass,
            "axis3_dual_lyap_selfdiag_gate": axis3_pass,
            "axis4_multitick_autohalt_gate": axis4_pass,
            "axis5_speed_o1_24mb_l2_gate": axis5_pass,
            "axis6_zero_scaffolding_elegance_gate": axis6_pass,
            "axis7_post_sgd_physics_survival_gate": axis7_pass,
            "passes_all_7_promotion_gates_over_c0": all7_pass,
        }

    if promoted_challengers:
        winner = min(promoted_challengers, key=lambda k: contenders[k]["dual_d4_3domain"]["mean_k1_k2_autohalt_bpb"])
        verdict_option = "OPTION_B_PROMOTE_SPINOR_48M_V33"
    else:
        winner = "C0_c3a_v32_locked"
        verdict_option = "OPTION_A_LOCK_SPINOR_48M_V32_PURE"

    return {
        "per_contender_7axis_matrix": rubric,
        "challengers_passing_all_7_gates": promoted_challengers,
        "supreme_court_champion": winner,
        "official_verdict": verdict_option,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=str, default="/content/data_round14_5b_multidomain")
    ap.add_argument("--corpus-mb", type=float, default=96.0)
    ap.add_argument("--steps", type=int, default=1750)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--ood-s3-steps", type=int, default=420)
    ap.add_argument("--ood-kv-steps", type=int, default=380)
    ap.add_argument("--resume", action="store_true", default=True)
    ap.add_argument("--smoke-test", action="store_true", help="Fast 16-step end-to-end verification before full run")
    args = ap.parse_args()

    t_start = time.perf_counter()
    assert torch.cuda.is_available(), "Phase C Championship requires CUDA GPU!"
    device = torch.device("cuda")
    props = torch.cuda.get_device_properties(0)
    out_dir = os.path.join(_REPO_ROOT, "results", "colab", "round14_5_carbon")
    os.makedirs(out_dir, exist_ok=True)

    # Hard dependency check: ensure Phase A, B1, and B2 receipts ALL exist and are VALID!
    for prereq in ("phase_a_audit.result_v2.json", "phase_b1_paper_repro.result_v2.json", "phase_b2_wildcard_verify.result_v2.json"):
        ok_p, err_p = validate_receipt_v2(os.path.join(out_dir, prereq))
        assert ok_p and not err_p, f"Prerequisite receipt {prereq} invalid: {err_p}"

    tok_path = os.path.join(_REPO_ROOT, "results", "gpu", "round6", "bpe_8192_tokenizer.json")
    tok_pure = PureByteLevelBPE(tok_path)

    if args.smoke_test:
        steps_run, ood_s3_st, ood_kv_st = 16, 12, 12
        corpus_mb = 12.0
        data_dir = "/content/data_round14_5b_smoke"
    else:
        steps_run, ood_s3_st, ood_kv_st = args.steps, args.ood_s3_steps, args.ood_kv_steps
        corpus_mb = args.corpus_mb
        data_dir = args.data_dir

    corpus_meta = build_or_load_multidomain_championship_corpus(data_dir, tok_path, target_mb=corpus_mb)
    tr_ids = np.memmap(os.path.join(data_dir, "train_mixed_ids.bin"), dtype=np.uint16, mode="r")
    va_wiki = np.memmap(os.path.join(data_dir, "val_wiki_ids.bin"), dtype=np.uint16, mode="r")
    va_code = np.memmap(os.path.join(data_dir, "val_code_ids.bin"), dtype=np.uint16, mode="r")
    va_math = np.memmap(os.path.join(data_dir, "val_math_ids.bin"), dtype=np.uint16, mode="r")

    val_sets = {
        "wiki": (*_build_val_windows(va_wiki, device, n_win=16, T_v=256), float(corpus_meta["wiki"]["val_bpt"])),
        "code": (*_build_val_windows(va_code, device, n_win=16, T_v=256), float(corpus_meta["code"]["val_bpt"])),
        "math": (*_build_val_windows(va_math, device, n_win=16, T_v=256), float(corpus_meta["math"]["val_bpt"])),
    }
    lyap_pool = [
        val_sets["wiki"][0][0:1, :64].clone(),
        val_sets["wiki"][0][1:2, :64].clone(),
        val_sets["code"][0][0:1, :64].clone(),
        val_sets["code"][0][1:2, :64].clone(),
        val_sets["math"][0][0:1, :64].clone(),
        val_sets["math"][0][1:2, :64].clone(),
    ]

    jp = os.path.join(out_dir, "phase_c_smoke.json" if args.smoke_test else "phase_c_championship.json")
    contender_results: Dict[str, Dict[str, Any]] = {}
    if args.resume and (not args.smoke_test) and os.path.exists(jp):
        try:
            with open(jp, "r", encoding="utf-8") as f:
                prev = json.load(f)
            contender_results = prev.get("contenders", {})
            if contender_results:
                print(f"[Resume] Loaded {len(contender_results)} completed arms: {list(contender_results.keys())}", flush=True)
        except Exception:
            contender_results = {}

    toks_per_arm = steps_run * args.batch_size * args.seq_len
    print(
        f"\n=== Round 14.5B Phase C — 8.02M (H=128) 7-Contender Multi-Domain GPU Championship on {props.name} ===\n"
        f"    Steps/Arm={steps_run} x ({args.batch_size}x{args.seq_len}) = {toks_per_arm:,} tokens/arm ({7*toks_per_arm:,} total LM tokens!)",
        flush=True,
    )

    for idx_c, (name, code, desc) in enumerate(CONTENDER_SPECS, start=1):
        if name in contender_results and contender_results[name].get("tokens_trained") == toks_per_arm:
            print(f"\n--- [{idx_c}/7] Skipping already-completed {name} ---", flush=True)
            continue
        print(f"\n--- [{idx_c}/7] Training & Auditing {name} ({desc}) ---", flush=True)
        contender_results[name] = run_single_championship_contender(
            name=name, code=code, desc=desc,
            tr_ids=tr_ids, val_sets=val_sets, lyap_pool=lyap_pool, tok_pure=tok_pure, device=device,
            steps=steps_run, batch_size=args.batch_size, seq_len=args.seq_len,
            ood_s3_steps=ood_s3_st, ood_kv_steps=ood_kv_st,
        )
        # Crash-safe incremental checkpoint of JSON results after every single arm!
        with open(jp, "w", encoding="utf-8") as f:
            json.dump({"phase": "in_progress", "corpus": corpus_meta, "contenders": contender_results}, f, indent=2)

    scoring = score_7axis_rubric(contender_results)
    wall_s = round(time.perf_counter() - t_start, 2)
    peak_vram_all = max(v["peak_vram_mb"] for v in contender_results.values())

    final_payload = {
        "phase": "round14_5b_phase_c_8m_7contender_championship",
        "judge": "Gemini Carbon (Supreme Judge)",
        "hardware": f"{props.name} (SM {props.major}.{props.minor})",
        "protocol": {
            "n_heads": 128,
            "n_layers": 4,
            "cluster_g": 16,
            "d_k": 64,
            "base_n_heads": 48,
            "batch_size": args.batch_size,
            "seq_len": args.seq_len,
            "steps_per_arm": steps_run,
            "tokens_per_arm": toks_per_arm,
            "total_lm_tokens_across_7_arms": 7 * toks_per_arm,
            "seed": 14599,
            "optimizer": "Unclamped Spinor-uP V32HybridMuonAdamW (base_lr=0.020, muon_lr=0.032, wd=0.05) + WSD + SWA",
            "looping": "arm2 early-plateau fixed-point looping (loop_start=0.50, 0.25*CE1 + 0.05*fp_s)",
            "lyapunov_hinge": "unsupervised perturbed_s0 contraction hinge every 15 steps across Wiki/Code/Math",
        },
        "corpus": corpus_meta,
        "contenders": contender_results,
        "supreme_court_7axis_scoring": scoring,
        "wall_clock_s": wall_s,
    }
    with open(jp, "w", encoding="utf-8") as f:
        json.dump(final_payload, f, indent=2)

    if args.smoke_test:
        os.remove(jp)
        print(f"\n=== [SMOKE TEST 7/7 CONTENDERS PASSED CLEANLY in {wall_s}s!] ===", flush=True)
        return

    champ_name = scoring["supreme_court_champion"]
    champ = contender_results[champ_name]
    c0_r = contender_results["C0_c3a_v32_locked"]
    c5_r = contender_results["C5_babcock_dicke_superrad"]
    c6_r = contender_results["C6_carbon_unified_quantum"]

    rec = make_receipt_v2(
        sprint="round14_5_stage14_5b_carbon",
        experiment="phase_c_8m_7contender_multidomain_championship",
        env=f"colab_{props.name.lower().replace(' ', '_')}_sm{props.major}{props.minor}",
        model=champ_name,
        seed=14599,
        params_neural=champ["params_8m"],
        train_seq_len=args.seq_len,
        K_train=2,
        steps=steps_run,
        wall_clock_s=wall_s,
        tokens_per_sec_train=champ["train_tok_s"],
        peak_vram_mb=peak_vram_all,
        metrics={
            "c0_dual_d4_mean_bpb": c0_r["dual_d4_3domain"]["mean_k1_k2_autohalt_bpb"],
            "c1_p1ab_dual_d4_mean_bpb": contender_results["C1_cloud_p1ab_thalamus_gaba"]["dual_d4_3domain"]["mean_k1_k2_autohalt_bpb"],
            "c2_claustrum_dual_d4_mean_bpb": contender_results["C2_isolated_claustrum_only"]["dual_d4_3domain"]["mean_k1_k2_autohalt_bpb"],
            "c3_rank2_cayley_dual_d4_mean_bpb": contender_results["C3_zero_sqrt_rank2_cayley"]["dual_d4_3domain"]["mean_k1_k2_autohalt_bpb"],
            "c4_cirno_mobius_dual_d4_mean_bpb": contender_results["C4_cirno_spin_mobius_loxo"]["dual_d4_3domain"]["mean_k1_k2_autohalt_bpb"],
            "c5_babcock_dicke_dual_d4_mean_bpb": c5_r["dual_d4_3domain"]["mean_k1_k2_autohalt_bpb"],
            "c6_carbon_quantum_dual_d4_mean_bpb": c6_r["dual_d4_3domain"]["mean_k1_k2_autohalt_bpb"],
            "c0_s3_4x_pct": c0_r["ood_reasoning_4x"]["s3_4x_ood_acc_pct"],
            "c0_kv_4x_pct": c0_r["ood_reasoning_4x"]["kv_4x_ood_acc_pct"],
            "champion_s3_4x_pct": champ["ood_reasoning_4x"]["s3_4x_ood_acc_pct"],
            "champion_kv_4x_pct": champ["ood_reasoning_4x"]["kv_4x_ood_acc_pct"],
            "c5_axis7_zero_ablation_bpb_drop": c5_r["axis7_post_training_physics_survival"]["zero_out_ablation_bpb_degradation"],
            "c6_axis7_zero_ablation_bpb_drop": c6_r["axis7_post_training_physics_survival"]["zero_out_ablation_bpb_degradation"],
        },
        physics_audit={
            "lyap_lambda": champ["manifold_and_lyapunov"]["worst_perturbed_s0_4domain"],
            "s_act": 1.0,
            "s2_norm_err": champ["manifold_and_lyapunov"]["s2_norm_max_err"],
            "champion_selfdiag_all_green": 1.0 if champ["manifold_and_lyapunov"]["selfdiag_v32_all_green"] else 0.0,
        },
        extra={
            "summary_json": "results/colab/round14_5_carbon/phase_c_championship.json",
            "official_verdict": scoring["official_verdict"],
            "supreme_court_champion": champ_name,
            "challengers_passing_all_7_gates": scoring["challengers_passing_all_7_gates"],
        },
    )
    rp = os.path.join(out_dir, "phase_c_championship.result_v2.json")
    save_receipt_v2(rec, rp)
    ok, errs = validate_receipt_v2(rp)
    assert ok and not errs, f"Phase C receipt validation failed: {errs}"
    print(
        f"\n================================================================================\n"
        f"PHASE C CHAMPIONSHIP COMPLETE in {wall_s}s | VERDICT: {scoring['official_verdict']} -> {champ_name}\n"
        f"Validated Schema v2.0 Receipt -> {rp}\n"
        f"================================================================================",
        flush=True,
    )


if __name__ == "__main__":
    main()
