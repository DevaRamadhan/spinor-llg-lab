"""
Exp 35 — The Data-vs-Capacity Crucible (Cheap Pre-Round-15 Test on Existing 48M + Matched 48M RoPE Transformer!)
================================================================================================================
Directly tests the scientific question BEFORE scaling to 150M:
  Was `Spinor-48M v3.2`'s `0/6` freehand derivation score in Exp 34 caused by:
    (A) Missing step-by-step SymPy derivation data & format, OR
    (B) A genuine 48M capacity limit or Spinor architectural limitation?

Runs 3 controlled arms on the exact same `4,000` 100%-SymPy-verified derivations across 4 physics families
(`work_energy`, `euler_lagrange`, `energy_conserv`, `cross_llg`) and evaluates via exact SymPy symbolic
equivalence on 3 strictly disjoint held-out test splits:
  1. `id_val`      : Held-out instances (same symbol pool & potential templates)
  2. `ood_symbols` : Strictly DISJOINT unseen variable & constant names (`y, u, w, xi, mu, kap, lam, psi, phi...`)
  3. `ood_combos`  : Strictly UNSEEN potentials & 2-term/3-term combinations (Duffing `a q^2 + b q^4`, `x^4`,
                     non-zero `E0 + gravity`, mixed 3-term LLG + parallel + Zeeman dot products!)

Arms (`--preset 48m_crucible`, ~10–15 min on Colab T4, ~5–7 min on L4):
  - Arm 1 (`spinor_48m_pretrained_sft`): Existing `base_s42.pt` (`48.12M`) fine-tuned on SymPy derivations
  - Arm 2 (`spinor_48m_scratch`)       : From-scratch `Spinor-48M v3.2` (`48.12M`) on the exact same data
  - Arm 3 (`transformer_48m_scratch`)  : From-scratch matched Pre-LN RoPE + SwiGLU Transformer (`48.33M`, `0.4%` match!)

Presets:
  - `--preset cpu_pilot`    : Free Cloud-CPU mini-crucible (`~1.8M` Spinor vs `~1.8M` RoPE Transformer, ~2 min)
  - `--preset smoke_48m`    : 2-step live end-to-end 48M verification on CPU (loads real `base_s42.pt`, verifies all 3 arms!)
  - `--preset 48m_crucible` : Full 3-arm 48M Colab T4/L4 crucible!
"""

from __future__ import annotations
import argparse
import json
import math
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_THIS_DIR, "..", ".."))
_CODE_DIR = os.path.join(_REPO_ROOT, "code")
for _p in (_REPO_ROOT, _CODE_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from models import count_params  # noqa: E402
from cloud_lab.audit_round14_phase14_0_39586e0 import SpinorC3aV32CPU  # noqa: E402
from cloud_lab.colab.run_round11_48m_v3_colab import CleanRoomTokenizerAdapter  # noqa: E402
from cloud_lab.colab.run_round14_2_brain_os_colab import (  # noqa: E402
    _amp_dtype_for_device,
    build_v32_model_for_device,
    eval_frozen_4dom_gpu,
)
from cloud_lab.colab.run_round14_48m_v32_colab import (  # noqa: E402
    V32HybridMuonAdamW,
    load_v32_dedup_into_model,
    save_v32_dedup_checkpoint,
)
from cloud_lab.exp25a_v31_surgical_fixes import apply_contraction_guard_v31  # noqa: E402
from cloud_lab.exp35_sympy_derivation_dataset import (  # noqa: E402
    FAMILIES,
    build_exp35_dataset,
    grade_derivation_sympy,
)
from cloud_lab.receipt_v2 import make_receipt_v2, save_receipt_v2, validate_receipt_v2  # noqa: E402


# -----------------------------------------------------------------------------
# 1. Matched Pre-LN RoPE + SwiGLU Causal Transformer Control (48.33M @ 48M preset!)
# -----------------------------------------------------------------------------

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps).to(x.dtype) * self.weight


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, T, D_h], cos/sin: [1, 1, T, D_h//2]
    d2 = x.shape[-1] // 2
    x1, x2 = x[..., :d2], x[..., d2:]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


class RoPEBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = RMSNorm(d_model)
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        h = self.norm1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)
        att = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        att = att.transpose(1, 2).contiguous().view(B, T, D)
        x = x + self.o_proj(att)
        h2 = self.norm2(x)
        x = x + self.w_down(F.silu(self.w_gate(h2)) * self.w_up(h2))
        return x


class MatchedRoPETransformerLM(nn.Module):
    """Standard modern Pre-RMSNorm + RoPE + SwiGLU Transformer with tied embed/readout (exact matched parameter count!)."""

    def __init__(self, vocab_size: int = 8192, d_model: int = 768, n_heads: int = 12, n_layers: int = 6, d_ff: int = 2016, max_len: int = 1024):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.embed = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([RoPEBlock(d_model, n_heads, d_ff) for _ in range(n_layers)])
        self.norm_f = RMSNorm(d_model)
        self.readout = nn.Linear(d_model, vocab_size, bias=False)
        self.readout.weight = self.embed.weight  # tied like Spinor-48M v3.2!

        d_h = d_model // n_heads
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, d_h, 2, dtype=torch.float32) / float(d_h)))
        t = torch.arange(max_len, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        self.register_buffer("rope_cos", freqs.cos()[None, None, :, :], persistent=False)
        self.register_buffer("rope_sin", freqs.sin()[None, None, :, :], persistent=False)
        self._init_weights(n_layers)

    def _init_weights(self, n_layers: int):
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
        for blk in self.blocks:
            nn.init.normal_(blk.o_proj.weight, mean=0.0, std=0.02 / math.sqrt(2.0 * n_layers))
            nn.init.normal_(blk.w_down.weight, mean=0.0, std=0.02 / math.sqrt(2.0 * n_layers))

    def forward(self, tokens: torch.Tensor, K_top: int = 1) -> Dict[str, torch.Tensor]:
        T = tokens.size(1)
        x = self.embed(tokens)
        cos = self.rope_cos[:, :, :T, :].to(dtype=x.dtype, device=x.device)
        sin = self.rope_sin[:, :, :T, :].to(dtype=x.dtype, device=x.device)
        for blk in self.blocks:
            x = blk(x, cos, sin)
        logits = self.readout(self.norm_f(x))
        return {"logits": logits}


# -----------------------------------------------------------------------------
# 2. Tokenized Solution-Masked Training Loop & Batched SymPy Evaluation
# -----------------------------------------------------------------------------

def encode_derivation_rows(rows: List[Dict[str, Any]], tok: CleanRoomTokenizerAdapter, max_len: int = 224) -> List[Tuple[List[int], List[int]]]:
    encoded: List[Tuple[List[int], List[int]]] = []
    for r in rows:
        p_ids = tok.encode_ids(r["prompt"])
        s_ids = tok.encode_ids(r["solution"])
        full = (p_ids + s_ids)[:max_len]
        mask = ([0] * len(p_ids) + [1] * len(s_ids))[:max_len]
        if sum(mask[1:]) > 0:
            encoded.append((full, mask))
    return encoded


def train_derivation_arm(
    model: nn.Module,
    train_enc: List[Tuple[List[int], List[int]]],
    device: torch.device,
    steps: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    is_spinor: bool,
    arm_name: str,
    muon_lr: Optional[float] = None,
    seed: int = 3542,
) -> Dict[str, Any]:
    model.train()
    use_v32_opt = bool(is_spinor and muon_lr is not None)
    if use_v32_opt:
        opt = V32HybridMuonAdamW(model, base_lr=lr, muon_lr=float(muon_lr), wd=weight_decay)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay, betas=(0.9, 0.95))
    use_bf16 = (device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8)
    rng = np.random.default_rng(seed)
    n_data = len(train_enc)
    warmup = max(12, int(0.06 * steps))
    t0 = time.perf_counter()
    losses: List[float] = []
    tot_toks = 0

    for st in range(1, steps + 1):
        # Warmup + cosine decay to 0.05
        if st <= warmup:
            factor = st / float(warmup)
        else:
            prog = (st - warmup) / float(max(1, steps - warmup))
            factor = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))
        if use_v32_opt:
            opt.set_lr_factor(factor)
        else:
            for pg in opt.param_groups:
                pg["lr"] = lr * factor

        idxs = rng.integers(0, n_data, size=batch_size)
        b_seqs = [train_enc[int(i)][0] for i in idxs]
        b_msks = [train_enc[int(i)][1] for i in idxs]
        Lmax = max(len(s) for s in b_seqs)
        xb = torch.zeros((batch_size, Lmax - 1), dtype=torch.long, device=device)
        yb = torch.full((batch_size, Lmax - 1), -100, dtype=torch.long, device=device)
        for bi, (seq, msk) in enumerate(zip(b_seqs, b_msks)):
            L = len(seq) - 1
            xb[bi, :L] = torch.tensor(seq[:-1], dtype=torch.long, device=device)
            tgt = torch.tensor(seq[1:], dtype=torch.long, device=device)
            am = torch.tensor(msk[1:], dtype=torch.bool, device=device)
            yb[bi, :L] = torch.where(am, tgt, torch.full_like(tgt, -100))
            tot_toks += L

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            lg = model(xb, K_top=1)["logits"].float()
            loss = F.cross_entropy(lg.reshape(-1, lg.size(-1)), yb.reshape(-1), ignore_index=-100)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if is_spinor:
            apply_contraction_guard_v31(model)

        lv = float(loss.item())
        losses.append(lv)
        if st == 1 or st % max(1, steps // 8) == 0 or st == steps:
            el = time.perf_counter() - t0
            print(f"    [{arm_name} step {st:4d}/{steps}] loss={lv:.4f} lr_f={factor:.2f} tok/s={tot_toks/max(el,1e-3):.0f} ({el:.1f}s)", flush=True)

    wall = round(time.perf_counter() - t0, 1)
    return {
        "steps": steps,
        "wall_s": wall,
        "tok_per_s": round(tot_toks / max(wall, 0.1), 1),
        "init_loss": round(losses[0], 4),
        "final_loss_avg20": round(float(np.mean(losses[-20:])), 4),
    }


@torch.no_grad()
def evaluate_derivation_split(
    model: nn.Module,
    rows: List[Dict[str, Any]],
    tok: CleanRoomTokenizerAdapter,
    device: torch.device,
    max_new: int = 112,
    batch_size: int = 16,
    K_top: int = 1,
) -> Dict[str, Any]:
    """Batched greedy autoregressive generation + exact SymPy symbolic equivalence grading."""
    model.eval()
    amp_dt = _amp_dtype_for_device(device)
    id_pad = tok.token_to_id("<|pad|>")
    id_end = tok.token_to_id("<END>")

    all_preds: List[str] = [""] * len(rows)
    for start in range(0, len(rows), batch_size):
        chunk = rows[start : start + batch_size]
        seqs = [tok.encode_ids(r["prompt"]) for r in chunk]
        gen_only: List[List[int]] = [[] for _ in chunk]
        done = [False] * len(chunk)

        for _ in range(max_new):
            active = [i for i, d in enumerate(done) if not d]
            if not active:
                break
            max_l = max(len(seqs[i]) for i in active)
            x_np = np.full((len(active), max_l), id_pad, dtype=np.int64)
            lens = []
            for r_i, idx in enumerate(active):
                x_np[r_i, : len(seqs[idx])] = seqs[idx]
                lens.append(len(seqs[idx]) - 1)
            xb = torch.from_numpy(x_np).to(device)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dt, enabled=(device.type == "cuda")):
                lg = model(xb, K_top=K_top)["logits"]
            next_toks = lg[torch.arange(len(active), device=device), torch.tensor(lens, device=device)].argmax(dim=-1).cpu().tolist()
            for r_i, idx in enumerate(active):
                nt = int(next_toks[r_i])
                seqs[idx].append(nt)
                gen_only[idx].append(nt)
                if nt == id_end:
                    done[idx] = True

        for i in range(len(chunk)):
            all_preds[start + i] = tok.decode_ids(gen_only[i])

    # Grade EVERY generated derivation with SymPy!
    n_ok, n_parsed = 0, 0
    by_fam: Dict[str, List[int]] = {f: [] for f in FAMILIES}
    samples_ok: List[Dict[str, Any]] = []
    samples_fail: List[Dict[str, Any]] = []
    for r, raw in zip(rows, all_preds):
        g = grade_derivation_sympy(raw, r["final_expr"], r["symbols"])
        n_ok += int(g["ok"])
        n_parsed += int(g["parsed"])
        by_fam[r["family"]].append(int(g["ok"]))
        sample_rec = {
            "family": r["family"],
            "prompt": r["prompt"],
            "expected": r["final_expr"],
            "pred": g["pred_str"],
            "reason": g["reason"],
            "raw_gen": raw[:260],
        }
        if g["ok"] and len(samples_ok) < 4:
            samples_ok.append(sample_rec)
        elif (not g["ok"]) and len(samples_fail) < 4:
            samples_fail.append(sample_rec)

    n_tot = max(1, len(rows))
    return {
        "n": len(rows),
        "sympy_acc": round(100.0 * n_ok / n_tot, 1),
        "parse_rate": round(100.0 * n_parsed / n_tot, 1),
        "by_family_pct": {f: round(100.0 * float(np.mean(v)), 1) if v else 0.0 for f, v in by_fam.items()},
        "samples_ok": samples_ok,
        "samples_fail": samples_fail,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", type=str, default="48m_crucible", choices=["48m_crucible", "cpu_pilot", "smoke_48m"])
    ap.add_argument("--base-ckpt", type=str, default="/content/drive/MyDrive/Spinor-LLG-Lab/round14_48m_v32/trotter_4x1_v32_bpe_48m_base_s42.pt")
    ap.add_argument("--out-dir", type=str, default="/content/drive/MyDrive/Spinor-LLG-Lab/round15_exp35_crucible")
    ap.add_argument("--sft-steps", type=int, default=1200)
    ap.add_argument("--scratch-steps", type=int, default=1600)
    ap.add_argument("--eval-per-split", type=int, default=64)
    ap.add_argument("--save-sft-ckpt", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    t0 = time.perf_counter()

    tok = CleanRoomTokenizerAdapter(os.path.join(_REPO_ROOT, "results", "gpu", "round6", "bpe_8192_tokenizer.json"))
    print(f"=== Exp 35 Data-vs-Capacity Crucible | preset={args.preset} | dev={gpu_name} ===", flush=True)

    # Preset sizing
    if args.preset == "cpu_pilot":
        n_tr, n_ev = 1200, 16
        sft_steps, scr_steps = 200, 200
        bs_tr, bs_ev = 8, 16
    elif args.preset == "smoke_48m":
        n_tr, n_ev = 80, 4
        sft_steps, scr_steps = 2, 2
        bs_tr, bs_ev = 2, 4
    else:
        n_tr, n_ev = 4000, int(args.eval_per_split)
        sft_steps, scr_steps = int(args.sft_steps), int(args.scratch_steps)
        bs_tr, bs_ev = 8, 16

    print(f"  Building 100%-SymPy-verified dataset (train={n_tr}, eval={n_ev}x3 splits)...", flush=True)
    ds = build_exp35_dataset(n_train=n_tr, n_id_val=n_ev, n_ood_sym=n_ev, n_ood_combo=n_ev, seed=3500)
    train_enc = encode_derivation_rows(ds["train"], tok, max_len=224)
    print(f"  Dataset ready! Encoded {len(train_enc)} train examples.", flush=True)

    arms_results: Dict[str, Any] = {}

    if args.preset == "cpu_pilot":
        # Matched ~1.05M Spinor-C3a (calibrated V32HybridMuonAdamW) vs ~1.05M Pre-LN RoPE Transformer (AdamW) on CPU!
        m_sp = SpinorC3aV32CPU(
            vocab_size=8192, n_heads=32, n_layers=2, cluster_g=8, d_k=16, base_n_heads=32, mup_mode="unclamped_mup", beta_max=0.84
        ).to(device)
        m_tf = MatchedRoPETransformerLM(vocab_size=8192, d_model=96, n_heads=4, n_layers=2, d_ff=384, max_len=512).to(device)
        arm_specs = [
            ("spinor_1m_scratch", m_sp, True, scr_steps, 0.015, 0.025, 0.05),
            ("transformer_1m_scratch", m_tf, False, scr_steps, 2.0e-3, None, 0.05),
        ]
    else:
        # 48M Crucible: Pretrained Spinor-48M SFT + From-Scratch Spinor-48M + From-Scratch Matched 48.3M RoPE Transformer!
        m_sp_pre = build_v32_model_for_device(device, scale_preset="48m")
        load_v32_dedup_into_model(m_sp_pre, args.base_ckpt)
        arm_specs = [
            ("spinor_48m_pretrained_sft", m_sp_pre, True, sft_steps, 0.004, 0.008, 0.02),
            ("spinor_48m_scratch", None, True, scr_steps, 0.015, 0.028, 0.05),
            ("transformer_48m_scratch", None, False, scr_steps, 6.0e-4, None, 0.05),
        ]

    for arm_name, model_obj, is_spinor, n_steps, lr, muon_lr, wd in arm_specs:
        print(f"\n=== Running Arm: {arm_name} ===", flush=True)
        torch.manual_seed(3542)
        if model_obj is None:
            if is_spinor:
                model_obj = build_v32_model_for_device(device, scale_preset="48m")
            else:
                model_obj = MatchedRoPETransformerLM(vocab_size=8192, d_model=768, n_heads=12, n_layers=6, d_ff=2016, max_len=512).to(device)

        n_params = int(count_params(model_obj)[0])
        print(f"  [{arm_name}] params={n_params:,}", flush=True)

        wiki_pre = None
        if arm_name == "spinor_48m_pretrained_sft" and args.preset == "48m_crucible":
            wiki_pre = eval_frozen_4dom_gpu(model_obj, tok, device, K_top=1)["wiki_r6"]

        tr_meta = train_derivation_arm(
            model_obj, train_enc, device, steps=n_steps, batch_size=bs_tr, lr=lr, weight_decay=wd,
            is_spinor=is_spinor, arm_name=arm_name, muon_lr=muon_lr,
        )

        # Evaluate ALL 3 strict splits with SymPy symbolic grading!
        eval_res: Dict[str, Any] = {}
        eval_max_new = 8 if args.preset == "smoke_48m" else 160
        for split_nm in ("id_val", "ood_symbols", "ood_combos"):
            ev = evaluate_derivation_split(model_obj, ds[split_nm], tok, device, max_new=eval_max_new, batch_size=bs_ev, K_top=1)
            eval_res[split_nm] = ev
            print(f"  [{arm_name} | {split_nm:11s}] SymPy Acc = {ev['sympy_acc']:5.1f}% (parse={ev['parse_rate']:5.1f}%) | by_fam={ev['by_family_pct']}", flush=True)

        wiki_post = None
        if arm_name == "spinor_48m_pretrained_sft" and args.preset == "48m_crucible":
            wiki_post = eval_frozen_4dom_gpu(model_obj, tok, device, K_top=1)["wiki_r6"]
            print(f"  [{arm_name}] Prose retention WikiR6: {wiki_pre} -> {wiki_post} (Δ={wiki_post - wiki_pre:+.4f})", flush=True)
            if args.save_sft_ckpt:
                ck_p = os.path.join(args.out_dir, "spinor_48m_v32_exp35_derivation_sft_s42.pt")
                save_v32_dedup_checkpoint(model_obj, ck_p, {"stage": "exp35_derivation_sft"})

        arms_results[arm_name] = {
            "params": n_params,
            "train": tr_meta,
            "eval": eval_res,
            "wiki_r6_pre": wiki_pre,
            "wiki_r6_post": wiki_post,
        }
        del model_obj
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Automatic Scientific Verdict
    verdict = "PILOT_OR_SMOKE_COMPLETE"
    if args.preset == "48m_crucible":
        sp_pre = arms_results["spinor_48m_pretrained_sft"]["eval"]
        sp_scr = arms_results["spinor_48m_scratch"]["eval"]
        tf_scr = arms_results["transformer_48m_scratch"]["eval"]
        if sp_pre["id_val"]["sympy_acc"] >= 75.0 and sp_pre["ood_symbols"]["sympy_acc"] >= 60.0:
            verdict = "DATA_AND_FORMAT_BOTTLENECK_CONFIRMED_48M_CAN_DERIVE"
        elif tf_scr["ood_symbols"]["sympy_acc"] >= sp_scr["ood_symbols"]["sympy_acc"] + 15.0:
            verdict = "ARCHITECTURE_GAP_TRANSFORMER_BEATS_SPINOR_ON_SYMBOLIC_DERIVATION"
        else:
            verdict = "SHARED_48M_CAPACITY_LIMIT_BOTH_ARCHITECTURES_STRUGGLE"

    wall_s = round(time.perf_counter() - t0, 1)
    summary = {
        "experiment": "exp35_48m_derivation_crucible",
        "preset": args.preset,
        "gpu": gpu_name,
        "wall_s": wall_s,
        "verdict": verdict,
        "arms": arms_results,
    }
    sum_p = os.path.join(args.out_dir, f"exp35_{args.preset}_summary.json")
    with open(sum_p, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Compact receipt metrics
    rec_metrics: Dict[str, Any] = {"val_metric_name": f"exp35_{args.preset}_sympy_acc"}
    first_arm = next(iter(arms_results.values()))
    rec_metrics["val_1x"] = first_arm["eval"]["id_val"]["sympy_acc"]
    for aname, adata in arms_results.items():
        short = aname.replace("spinor_", "sp_").replace("transformer_", "tf_")
        rec_metrics[f"{short}_id"] = adata["eval"]["id_val"]["sympy_acc"]
        rec_metrics[f"{short}_ood_sym"] = adata["eval"]["ood_symbols"]["sympy_acc"]
        rec_metrics[f"{short}_ood_combo"] = adata["eval"]["ood_combos"]["sympy_acc"]

    rec = make_receipt_v2(
        sprint="round15_pre_crucible",
        experiment=f"exp35_{args.preset}",
        env=f"{'colab_' if device.type == 'cuda' else 'cloud_cpu_'}{gpu_name}",
        model=f"spinor_vs_rope_transformer_{args.preset}",
        seed=3542,
        params_neural=int(first_arm["params"]),
        train_seq_len=224,
        K_train=1,
        steps=int(first_arm["train"]["steps"]),
        wall_clock_s=wall_s,
        tokens_per_sec_train=float(first_arm["train"]["tok_per_s"]),
        metrics=rec_metrics,
        physics_audit={"verdict": verdict},
    )
    ok_r, err_r = validate_receipt_v2(rec)
    assert ok_r, f"Receipt invalid: {err_r}"
    rec_p = os.path.join(args.out_dir, f"exp35_{args.preset}.result_v2.json")
    save_receipt_v2(rec, rec_p)
    print(f"\n=== EXP 35 ({args.preset}) COMPLETE ({wall_s}s) | Verdict={verdict} | Receipt VALID={ok_r} ===", flush=True)


if __name__ == "__main__":
    main()
