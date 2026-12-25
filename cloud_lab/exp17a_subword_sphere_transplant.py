"""
Round 5 Phase 5.2 (Exp 17A) — Subword BPE + Geometry-Preserving "Sphere Transplant" Distillation (Track 5D / Gate 5D).

Tests Gate 5D (`reports/ROUND5_BOTTLENECK_PLAN.md` §4):
  1. Trains a clean deterministic `1,024`-vocab BPE subword tokenizer strictly on the train split of
     TinyShakespeare, logging exact byte-compression ratio (~3.0x fewer steps than raw UTF-8 bytes!).
  2. Trains a `2.4x` larger `~600K` 4-layer Flat Transformer Teacher (`ALiBi-GPT`, RMSNorm + SwiGLU, tied emb).
  3. Compares FOUR parameter-matched `~250K` `TrotterSpinor 4x1` Students (0.9x FLOP parity, ZERO LayerNorm!):
       - `student_scratch`           : Cross-entropy from scratch
       - `student_kl_only`           : CE + Temperature-scaled Logit KL (`T=2.0`)
       - `student_naive_mse`         : CE + Logit KL + Raw unnormalized hidden MSE (Theorem 2 control!)
       - `student_sphere_transplant` : CE + Logit KL + Normalized-Direction Geometric Alignment (strips Teacher outliers!)
  4. Evaluates EVERY model on BOTH Subword PPL AND exact Byte-Equivalent BPB (`nll / (ln(2) * bytes_per_tok)`),
     plus zero-calibration `PT-W4A4`, `PC/PTk-W4A4`, and Activation Geometry (`S_act`, `S_resid`, `κ₄`).

Outputs:
  `cloud_lab/results/round5/exp17a_*_s42.json` (Schema v2.0) + `exp17a_summary.json`
"""

from __future__ import annotations
import argparse
import copy
import json
import math
import os
import sys
import time
from collections import Counter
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

from models import count_params, cross3, normalize_s2  # noqa: E402
from cloud_lab.audit_round4_smoothquant import eval_quant_mode  # noqa: E402
from cloud_lab.baselines_spec import ALiBiNoPETransformerModel  # noqa: E402
from cloud_lab.exp12_quant_lyapunov_theory import analyze_activation_geometry  # noqa: E402
from cloud_lab.exp14_stacked_loop_flop_parity import _solve_dff, profile_flops_per_token  # noqa: E402
from cloud_lab.exp14c_trotter_spinor import TrotterSpinorModel  # noqa: E402
from cloud_lab.receipt_v2 import make_receipt_v2, save_receipt_v2  # noqa: E402


# =============================================================================
# 1. Deterministic Byte-Pair Encoding (BPE) Subword Tokenizer (Cached!)
# =============================================================================

def build_or_load_bpe_dataset(vocab_size: int = 1024, cache_path: str = "") -> Dict[str, Any]:
    """Train fast deterministic GPT-2-style Byte-Level BPE strictly on train split (zero val leakage!)."""
    if cache_path and os.path.exists(cache_path):
        z = np.load(cache_path)
        return {
            "vocab_size": int(z["vocab_size"]),
            "train_tokens": z["train_tokens"].astype(np.int64),
            "val_tokens": z["val_tokens"].astype(np.int64),
            "train_bytes_per_tok": float(z["train_bytes_per_tok"]),
            "val_bytes_per_tok": float(z["val_bytes_per_tok"]),
        }

    import re
    t0 = time.perf_counter()
    with open("/home/antigravity/spinor-lab/data/tinyshakespeare.txt", "rb") as f:
        raw = f.read()
    split = int(0.9 * len(raw))
    tr_raw, va_raw = raw[:split], raw[split:]

    # GPT-2-style pre-tokenization (words with attached leading space / punctuation / newlines) -> 50x faster exact BPE!
    pat = re.compile(rb" ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+")
    tr_chunks = pat.findall(tr_raw)
    va_chunks = pat.findall(va_raw)

    word_freq = Counter(tuple(c) for c in tr_chunks)
    vocab_words: Dict[Tuple[int, ...], int] = dict(word_freq)
    merges: List[Tuple[int, int, int]] = []
    n_merges = vocab_size - 256

    for m_i in range(n_merges):
        pair_counts: Dict[Tuple[int, int], int] = Counter()
        for w, freq in vocab_words.items():
            for i in range(len(w) - 1):
                pair_counts[(w[i], w[i + 1])] += freq
        if not pair_counts:
            break
        best, cnt = max(pair_counts.items(), key=lambda kv: kv[1])
        if cnt < 4:
            break
        nid = 256 + m_i
        a, b = best
        merges.append((a, b, nid))
        new_vw: Dict[Tuple[int, ...], int] = {}
        for w, freq in vocab_words.items():
            if len(w) < 2:
                new_vw[w] = freq
                continue
            out = []
            i, nw = 0, len(w)
            while i < nw:
                if i + 1 < nw and w[i] == a and w[i + 1] == b:
                    out.append(nid)
                    i += 2
                else:
                    out.append(w[i])
                    i += 1
            new_vw[tuple(out)] = freq
        vocab_words = new_vw

    # Fast cached word encoder using learned merge rank table
    rank_map = {(a, b): (r, nid) for r, (a, b, nid) in enumerate(merges)}
    word_cache: Dict[bytes, List[int]] = {}

    def _encode_word(wb: bytes) -> List[int]:
        cached = word_cache.get(wb)
        if cached is not None:
            return cached
        toks = list(wb)
        while len(toks) >= 2:
            best_r = 10**9
            best_p = None
            for i in range(len(toks) - 1):
                hit = rank_map.get((toks[i], toks[i + 1]))
                if hit is not None and hit[0] < best_r:
                    best_r = hit[0]
                    best_p = (toks[i], toks[i + 1], hit[1])
            if best_p is None:
                break
            a, b, nid = best_p
            out = []
            i, n = 0, len(toks)
            while i < n:
                if i + 1 < n and toks[i] == a and toks[i + 1] == b:
                    out.append(nid)
                    i += 2
                else:
                    out.append(toks[i])
                    i += 1
            toks = out
        word_cache[wb] = toks
        return toks

    tr_toks = np.array([t for c in tr_chunks for t in _encode_word(c)], dtype=np.int32)
    va_toks = np.array([t for c in va_chunks for t in _encode_word(c)], dtype=np.int32)
    tr_bpt = len(tr_raw) / float(len(tr_toks))
    va_bpt = len(va_raw) / float(len(va_toks))
    print(
        f"[BPE vocab={256+len(merges)}] built in {time.perf_counter()-t0:.1f}s | "
        f"train={len(tr_toks)} tok ({tr_bpt:.2f} B/tok) | val={len(va_toks)} tok ({va_bpt:.2f} B/tok)",
        flush=True,
    )
    if cache_path:
        np.savez_compressed(
            cache_path,
            vocab_size=256 + len(merges),
            train_tokens=tr_toks,
            val_tokens=va_toks,
            train_bytes_per_tok=tr_bpt,
            val_bytes_per_tok=va_bpt,
        )
    return {
        "vocab_size": 256 + len(merges),
        "train_tokens": tr_toks.astype(np.int64),
        "val_tokens": va_toks.astype(np.int64),
        "train_bytes_per_tok": tr_bpt,
        "val_bytes_per_tok": va_bpt,
    }


# =============================================================================
# 2. Weight-Tied Teacher (`600K` ALiBi-GPT) & Student (`250K` TrotterSpinor 4x1)
# =============================================================================

class TiedALiBiTeacher(ALiBiNoPETransformerModel):
    """600K 4-layer Flat Transformer Teacher with tied embed/readout + intermediate layer capture."""

    def __init__(self, vocab_size: int, d_model: int, n_heads: int, d_ff: int, K: int = 4):
        super().__init__(vocab_size, vocab_size, d_model=d_model, n_heads=n_heads, d_ff=d_ff, K=K, looped=False, causal=True, pool_mode="seq")
        self.readout.weight = self.embed.weight  # standard modern LLM tied embeddings!

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None, K: Optional[int] = None, return_layers: bool = False) -> Dict[str, Any]:
        h = self.embed(x)
        h_layers = []
        for layer in self.layers:
            h = layer(h, mask=mask)
            if return_layers:
                h_layers.append(h)
        logits = self.readout(self.final_norm(h))
        out: Dict[str, Any] = {"logits": logits}
        if return_layers:
            out["layers"] = h_layers
        return out


class TiedTrotterStudent(TrotterSpinorModel):
    """250K 4-layer TrotterSpinor 4x1 Student with tied embed/readout + intermediate (S^2)^H layer capture."""

    def __init__(self, vocab_size: int, n_heads: int, d_ff: int, layer_splits: List[Tuple[int, int, int]]):
        super().__init__(vocab_size, vocab_size, n_heads, d_ff, layer_splits, K_per_layer=1, cluster_g=4, d_k=16, lam_min=0.06)
        nn.init.normal_(self.embed.weight, std=0.25)
        self.readout.weight = self.embed.weight  # exact same weight tying as Teacher!

    def forward(self, tokens: torch.Tensor, K: Optional[int] = None, return_layers: bool = False) -> Dict[str, Any]:
        B, T = tokens.shape
        h_emb = self.embed(tokens).reshape(B, T, self.n_heads, 3)
        s = normalize_s2(h_emb)
        rho_sum = torch.tensor(0.0, device=s.device, dtype=s.dtype)
        s_layers = []
        for idx, blk in enumerate(self.blocks):
            h_anc = h_emb if idx == 0 else s
            s, h_last = blk.step_tick(s, h_anc)
            rho_sum = rho_sum + (cross3(s, h_last) ** 2).mean()
            if return_layers:
                s_layers.append(s.reshape(B, T, self.d_model))
        out: Dict[str, Any] = {
            "logits": self.readout(s.reshape(B, T, self.d_model)),
            "rho_term": rho_sum / float(self.n_layers),
        }
        if return_layers:
            out["layers"] = s_layers
        return out


def build_teacher(vocab_size: int = 1024, target_params: int = 600000) -> TiedALiBiTeacher:
    return _solve_dff(lambda dff: TiedALiBiTeacher(vocab_size, d_model=128, n_heads=4, d_ff=dff, K=4), target_params)


def build_student(vocab_size: int = 1024, target_params: int = 250000) -> TiedTrotterStudent:
    splits = [(4, 16, 0), (4, 16, 0), (4, 12, 4), (4, 16, 0)]
    return _solve_dff(lambda dff: TiedTrotterStudent(vocab_size, n_heads=20, d_ff=dff, layer_splits=splits), target_params)


# =============================================================================
# 3. Training & Evaluation Suite (FP32 + Zero-Cal PT-W4A4 + PC/PTk-W4A4 + Geometry)
# =============================================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--vocab", type=int, default=1024)
    parser.add_argument("--teacher-steps", type=int, default=320)
    parser.add_argument("--student-steps", type=int, default=260)
    parser.add_argument("--model", choices=["all", "teacher", "student_scratch", "student_kl_only", "student_naive_mse", "student_sphere_transplant"], default="all")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = os.path.join(_REPO_ROOT, "cloud_lab", "results", "round5")
    os.makedirs(out_dir, exist_ok=True)
    cache_p = os.path.join(out_dir, f"bpe_{args.vocab}_cache.npz")
    teacher_ckpt = os.path.join(out_dir, f"exp17a_teacher_alibi_600k_s{args.seed}.pt")
    spath = os.path.join(out_dir, "exp17a_summary.json")
    full = json.load(open(spath)) if os.path.exists(spath) else {"models": {}}

    ds = build_or_load_bpe_dataset(vocab_size=args.vocab, cache_path=cache_p)
    tr_toks, va_toks = ds["train_tokens"], ds["val_tokens"]
    va_bpt = ds["val_bytes_per_tok"]
    full["bpe_stats"] = {
        "vocab_size": ds["vocab_size"],
        "train_bytes_per_tok": round(ds["train_bytes_per_tok"], 3),
        "val_bytes_per_tok": round(va_bpt, 3),
    }

    def _sample(arr: np.ndarray, B: int, L: int, rng: np.random.Generator) -> Tuple[torch.Tensor, torch.Tensor]:
        st = rng.integers(0, len(arr) - L - 1, size=B)
        return (
            torch.from_numpy(np.stack([arr[s : s + L] for s in st], axis=0)),
            torch.from_numpy(np.stack([arr[s + 1 : s + L + 1] for s in st], axis=0)),
        )

    erng = np.random.default_rng(1701)
    vx1, vy1 = _sample(va_toks, 28, 64, erng)   # 64 subwords ~= 190 UTF-8 bytes!
    vx2, vy2 = _sample(va_toks, 14, 128, erng)  # 128 subwords ~= 380 UTF-8 bytes!

    def _eval_nll(mod: nn.Module, x: torch.Tensor, y: torch.Tensor) -> float:
        mod.eval()
        with torch.no_grad():
            lg = mod(x)["logits"]
            return float(F.cross_entropy(lg.reshape(-1, args.vocab), y.reshape(-1)).item())

    def _nll_to_bpb(nll: float) -> float:
        return round(nll / (math.log(2.0) * va_bpt), 4)

    def _nll_to_ppl(nll: float) -> float:
        return round(math.exp(min(nll, 20.0)), 2)

    def _full_eval_and_save(mname: str, model: nn.Module, steps: int, wall: float, is_teacher: bool):
        n_p, _ = count_params(model)
        flops = profile_flops_per_token(model, vx1[:2])
        nll1, nll2 = _eval_nll(model, vx1, vy1), _eval_nll(model, vx2, vy2)
        bpb1, bpb2 = _nll_to_bpb(nll1), _nll_to_bpb(nll2)
        ppl1, ppl2 = _nll_to_ppl(nll1), _nll_to_ppl(nll2)

        # Quantization evaluation (converting NLL -> Byte-Equivalent BPB!)
        pt_bpb = round(eval_quant_mode(model, lambda m: _eval_nll(m, vx1, vy1) / (math.log(2.0) * va_bpt), mode="per_tensor_w4a4")["bpb"], 4)
        pc_bpb = round(eval_quant_mode(model, lambda m: _eval_nll(m, vx1, vy1) / (math.log(2.0) * va_bpt), mode="per_ch_w4_per_tok_a4")["bpb"], 4)
        geom = analyze_activation_geometry(model, vx1[:8], K=None if is_teacher else 1)
        s_act = geom["peak_s_act"]["s_act"]
        s_res = geom["peak_s_resid_lower_bound"]["s_resid_sq_lower_bound"]
        k4 = geom["peak_excess_kurtosis"]["excess_kurtosis"]

        row = {
            "params": n_p,
            **flops,
            "wall_s": wall,
            "fp32_ppl_1x": ppl1, "fp32_ppl_2x": ppl2,
            "fp32_bpb_1x": bpb1, "fp32_bpb_2x": bpb2,
            "pt_w4a4_bpb_1x": pt_bpb, "delta_pt_w4": round(pt_bpb - bpb1, 4),
            "pc_ptk_w4a4_bpb_1x": pc_bpb, "delta_pc_ptk_w4": round(pc_bpb - bpb1, 4),
            "peak_s_act": s_act, "peak_s_resid": s_res, "peak_kappa4": k4,
        }
        full["models"][mname] = row

        rec = make_receipt_v2(
            sprint="round5_track5d",
            experiment="exp17a_subword_sphere_transplant",
            env="cloud_cpu",
            model=mname,
            seed=args.seed,
            params_neural=n_p,
            train_seq_len=64,
            K_train=4 if is_teacher else 1,
            steps=steps,
            wall_clock_s=wall,
            tokens_per_sec_train=(steps * 24 * 64) / max(0.1, wall),
            metrics={
                "val_metric_name": "byte_equiv_bpb",
                "val_1x": bpb1, "val_2x": bpb2, "val_4x": None, "val_8x": None,
                "ood_drop_4x": round(bpb2 - bpb1, 4),
                "q15_metric": None, "w8a8_metric": None,
                "w4a4_metric": pt_bpb,
                "pc_ptk_w4a4_1x": pc_bpb,
                "fp32_subword_ppl_1x": ppl1,
            },
            physics_audit={
                "s_act": s_act, "s_resid_lower_bound": s_res, "peak_excess_kurtosis": k4,
                "flops_per_tok_k": flops["flops_per_tok_k"], "effective_reuse": flops["effective_reuse"],
                "bpe_bytes_per_tok": round(va_bpt, 3),
            },
        )
        save_receipt_v2(rec, os.path.join(out_dir, f"exp17a_{mname}_s{args.seed}.json"))
        print(
            f"  [{mname:26s} | {n_p:6d}p | {flops['flops_per_tok_k']:6.1f}kF ({flops['effective_reuse']:.2f}x) | {wall:5.1f}s]\n"
            f"    FP32: PPL={ppl1:5.1f} | BPB(1x/2x)={bpb1:.4f}/{bpb2:.4f} | "
            f"PT-W4={pt_bpb:.4f}({pt_bpb-bpb1:+.4f}) | PC/PTk={pc_bpb:.4f}({pc_bpb-bpb1:+.4f}) | "
            f"S={s_act:4.1f}, S_res={s_res:3.1f}, k4={k4:+6.1f}",
            flush=True,
        )

    # 1. Train or load 600K Flat ALiBi-GPT Teacher
    teacher = build_teacher(args.vocab, target_params=600000)
    if args.model in ("all", "teacher") or not os.path.exists(teacher_ckpt):
        print("\n================ EXP 17A (1/2): TRAINING 600K FLAT ALiBi-GPT SUBWORD TEACHER ================", flush=True)
        torch.manual_seed(args.seed)
        rng = np.random.default_rng(args.seed)
        opt = torch.optim.AdamW(teacher.parameters(), lr=3.5e-3, weight_decay=1e-4)
        warmup = max(25, args.teacher_steps // 10)
        t0 = time.perf_counter()
        for step in range(1, args.teacher_steps + 1):
            teacher.train()
            xb, yb = _sample(tr_toks, 24, 64, rng)
            lr_s = step / warmup if step < warmup else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, args.teacher_steps - warmup)))
            for g in opt.param_groups:
                g["lr"] = 3.5e-3 * lr_s
            loss = F.cross_entropy(teacher(xb)["logits"].reshape(-1, args.vocab), yb.reshape(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(teacher.parameters(), 1.0)
            opt.step()
        wall_t = round(time.perf_counter() - t0, 1)
        torch.save(teacher.state_dict(), teacher_ckpt)
        _full_eval_and_save("teacher_alibi_600k", teacher, args.teacher_steps, wall_t, is_teacher=True)
    else:
        teacher.load_state_dict(torch.load(teacher_ckpt, map_location="cpu", weights_only=True))
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    # 2. Train 250K TrotterSpinor 4x1 Students!
    student_modes = (
        ["student_scratch", "student_kl_only", "student_naive_mse", "student_sphere_transplant"]
        if args.model == "all"
        else ([] if args.model == "teacher" else [args.model])
    )
    if student_modes:
        print("\n================ EXP 17A (2/2): 250K TROTTERSPINOR 4x1 SPHERE-TRANSPLANT DISTILLATION ================", flush=True)

    for smode in student_modes:
        torch.manual_seed(args.seed)
        rng = np.random.default_rng(args.seed)
        student = build_student(args.vocab, target_params=250000)
        # Training-only alignment heads (discarded completely at inference -> zero runtime params!)
        align_projs = nn.ModuleList([nn.Linear(student.d_model, teacher.d_model, bias=False) for _ in range(4)])
        params_opt = list(student.parameters()) + (list(align_projs.parameters()) if smode in ("student_naive_mse", "student_sphere_transplant") else [])
        opt = torch.optim.AdamW(params_opt, lr=4.0e-3, weight_decay=1e-4)
        warmup = max(25, args.student_steps // 10)
        T_temp = 2.0
        t0 = time.perf_counter()

        for step in range(1, args.student_steps + 1):
            student.train()
            xb, yb = _sample(tr_toks, 24, 64, rng)
            lr_s = step / warmup if step < warmup else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, args.student_steps - warmup)))
            for g in opt.param_groups:
                g["lr"] = 4.0e-3 * lr_s

            need_layers = smode in ("student_naive_mse", "student_sphere_transplant")
            s_out = student(xb, return_layers=need_layers)
            s_lg = s_out["logits"]
            ce_loss = F.cross_entropy(s_lg.reshape(-1, args.vocab), yb.reshape(-1))
            loss = ce_loss + 0.02 * s_out["rho_term"]

            if smode != "student_scratch":
                with torch.no_grad():
                    t_out = teacher(xb, return_layers=need_layers)
                t_lg = t_out["logits"]
                # Exact per-token temperature-scaled Logit KL distillation
                kl_loss = F.kl_div(
                    F.log_softmax(s_lg.reshape(-1, args.vocab) / T_temp, dim=-1),
                    F.softmax(t_lg.reshape(-1, args.vocab) / T_temp, dim=-1),
                    reduction="batchmean",
                ) * (T_temp * T_temp)
                loss = 0.25 * ce_loss + 0.75 * kl_loss + 0.02 * s_out["rho_term"]

                if smode == "student_naive_mse":
                    # Raw Euclidean MSE against outlier-ridden Teacher hidden states (Theorem 2 control!)
                    mse_l = torch.tensor(0.0, device=xb.device)
                    for l_idx in range(4):
                        mse_l = mse_l + F.mse_loss(align_projs[l_idx](s_out["layers"][l_idx]), t_out["layers"][l_idx])
                    loss = loss + 0.15 * (mse_l / 4.0)
                elif smode == "student_sphere_transplant":
                    # Geometry-Preserving Sphere Transplant: strip Teacher outlier norms BEFORE cosine alignment!
                    geo_l = torch.tensor(0.0, device=xb.device)
                    for l_idx in range(4):
                        h_t_unit = F.normalize(t_out["layers"][l_idx], dim=-1, eps=1e-6)
                        h_s_unit = F.normalize(align_projs[l_idx](s_out["layers"][l_idx]), dim=-1, eps=1e-6)
                        geo_l = geo_l + (1.0 - (h_t_unit * h_s_unit).sum(dim=-1)).mean()
                    loss = loss + 0.40 * (geo_l / 4.0)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params_opt, 1.0)
            opt.step()

        wall_s = round(time.perf_counter() - t0, 1)
        _full_eval_and_save(smode, student, args.student_steps, wall_s, is_teacher=False)

    # Save summary & delete temporary teacher .pt checkpoint only after all students run? Keep inside results/round5 (tiny 2.4 MB) or remove in git add!
    with open(spath, "w", encoding="utf-8") as f:
        json.dump(full, f, indent=2)
    print(f"\n[SAVED] Exp 17A summary -> {spath}", flush=True)


if __name__ == "__main__":
    main()
