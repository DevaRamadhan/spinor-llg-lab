"""
Sprint 0 — Leave-One-Out (LOO) Convex Log-Prob Cold Hash Fusion & 160K Fair Baseline Validation.

Fixes the Round 2 Exp 5 "Hash Laziness" trap (where 100%-on train-split additive hash logits
caused tr_bpb=1.81 vs val_bpb=2.39, collapsed rho_term 0.088 -> 0.014, and blurred English SVD):

  1. LOOColdNgramHashTier:
       Stores exact integer counts on the 90% train split. During training queries, performs
       exact Leave-One-Out (LOO) count subtraction for the ground-truth next byte so train-time
       hash entropy matches true held-out generalization entropy (zero memorization leak!).
  2. ConvexHashFusionWrapper:
       Combines neural and cold-hash distributions via numerically stable convex log-prob mixture:
           log p_mix(y|x) = log((1 - w_t) * p_neural(y|x) + w_t * p_hash(y|x))
       trained with an unburied auxiliary loss:
           L = (1 - eta) * NLL(p_mix, y) + eta * NLL(p_neural, y) + lam_fp * rho_term
       Never double-counts unigram/bigram priors and guarantees the neural core stays unburied!
  3. Full `result_v2.json` Receipt Output:
       Evaluates 1x (64B), 2x (128B), 4x (256B) BPB, standalone neural-only BPB (hash unplugged),
       zero-calibration Q1.15 / W8A8 / W4A4 BPB at 4x, tok/s, Lyapunov lambda_L, kick recovery,
       S_act outliers, and English SVD spectroscopy — saving schema-validated receipts into
       `cloud_lab/results/sprint0/`.
"""

from __future__ import annotations
import argparse
import json
import math
import os
import sys
import time
from collections import defaultdict
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
_CODE_DIR = os.path.join(_REPO_ROOT, "code")
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from models import SpinorLLGModel, count_params  # noqa: E402
from cloud_lab.baselines_spec import build_fair_model  # noqa: E402
from cloud_lab.receipt_v2 import (  # noqa: E402
    evaluate_quantized_wXaX,
    make_receipt_v2,
    quantize_weights_copy,
    run_physics_audit,
    save_receipt_v2,
)


class LOOColdNgramHashTier:
    """Tier-2 Cold Streaming N-gram Hash Table with exact Leave-One-Out (LOO) training queries."""

    def __init__(self, train_bytes: np.ndarray, max_entries: int = 80000):
        t0 = time.perf_counter()
        raw_tables = {
            2: defaultdict(lambda: defaultdict(int)),
            3: defaultdict(lambda: defaultdict(int)),
            4: defaultdict(lambda: defaultdict(int)),
        }
        uni = np.bincount(train_bytes, minlength=256).astype(np.float32) + 1.0
        self.uni_p = uni / uni.sum()
        self.uni_logp = np.log(self.uni_p)

        arr = train_bytes.tolist()
        n = len(arr)
        for i in range(4, n):
            nxt = arr[i]
            b1 = arr[i - 1]
            b2 = (arr[i - 2] << 8) | b1
            b3 = (arr[i - 3] << 16) | b2
            b4 = (arr[i - 4] << 24) | b3
            raw_tables[2][b2][nxt] += 1
            raw_tables[3][b3][nxt] += 1
            raw_tables[4][b4][nxt] += 1

        self.compact: Dict[int, Dict[int, Tuple[np.ndarray, np.ndarray, float]]] = {}
        ram_bytes = 0
        for order in (4, 3, 2):
            items = sorted(raw_tables[order].items(), key=lambda kv: sum(kv[1].values()), reverse=True)[:max_entries]
            c = {}
            for k, cnts in items:
                tot = float(sum(cnts.values()))
                if tot < 2.0:
                    continue
                ks = np.fromiter(cnts.keys(), dtype=np.uint8)
                cs = np.fromiter(cnts.values(), dtype=np.float32)
                c[k] = (ks, cs, tot)
                ram_bytes += 8 + len(ks) * 5
            self.compact[order] = c
        self.ram_mb = ram_bytes / (1024.0 * 1024.0)
        print(f"[LOO Cold Hash] built in {time.perf_counter()-t0:.1f}s | {self.ram_mb:.2f} MiB RAM", flush=True)

    def _lookup_dist(
        self,
        row: list,
        t: int,
        loo_target: Optional[int],
    ) -> Optional[np.ndarray]:
        c4, c3, c2 = self.compact[4], self.compact[3], self.compact[2]
        candidates = []
        if t >= 3:
            candidates.append(c4.get((row[t - 3] << 24) | (row[t - 2] << 16) | (row[t - 1] << 8) | row[t]))
        if t >= 2:
            candidates.append(c3.get((row[t - 2] << 16) | (row[t - 1] << 8) | row[t]))
        candidates.append(c2.get((row[t - 1] << 8) | row[t]))

        for hit in candidates:
            if hit is None:
                continue
            ks, cs, tot = hit
            if loo_target is not None:
                tot_eff = tot - 1.0
                if tot_eff < 1.0:
                    continue  # Fall back to lower-order n-gram when LOO empties singleton context!
                cs_eff = cs.copy()
                idx = np.where(ks == loo_target)[0]
                if len(idx) > 0:
                    cs_eff[idx[0]] = max(0.0, cs_eff[idx[0]] - 1.0)
                s_eff = float(cs_eff.sum())
                if s_eff < 1.0:
                    continue
                probs = cs_eff / s_eff
                tot_use = s_eff
            else:
                probs = cs / tot
                tot_use = tot

            # Dirichlet / confidence-weighted interpolation with unigram floor
            w = tot_use / (tot_use + 2.5)
            p = self.uni_p * (1.0 - w)
            p[ks] += w * probs
            p = np.clip(p, 1e-6, 1.0)
            p /= p.sum()
            return np.log(p)
        return None

    def query_batch(
        self,
        x_np: np.ndarray,
        y_np: Optional[np.ndarray] = None,
        leave_one_out: bool = False,
    ) -> torch.Tensor:
        """Return exact normalized log-probabilities [B, T, 256] (strictly causal)."""
        B, T = x_np.shape
        out = np.broadcast_to(self.uni_logp[None, None, :], (B, T, 256)).copy()
        for b in range(B):
            row = x_np[b].tolist()
            y_row = y_np[b].tolist() if (leave_one_out and y_np is not None) else None
            for t in range(1, T):
                lp = self._lookup_dist(row, t, y_row[t] if y_row is not None else None)
                if lp is not None:
                    out[b, t] = lp
        return torch.from_numpy(out)


class ConvexHashFusionWrapper(nn.Module):
    """Wraps a neural core with exact Convex Log-Probability Mixture against Tier-2 Cold Hash.

        log p_mix = log((1 - w_t) * p_neural + w_t * p_hash)

    Supports:
      - fusion_mode="none"          : pure neural LM
      - fusion_mode="additive"      : Round-2 baseline (logits + g_h * log_p_hash)
      - fusion_mode="convex_scalar" : exact convex mixture with single learnable scalar w = sigmoid(g_0)
      - fusion_mode="convex_gated"  : exact convex mixture with confidence-gated w_t = sigmoid(g_0 + u^T s_t + a * H_hash)
    """

    def __init__(self, core: nn.Module, fusion_mode: str = "convex_gated"):
        super().__init__()
        self.core = core
        self.fusion_mode = fusion_mode
        if fusion_mode == "additive":
            self.g_hash = nn.Parameter(torch.tensor(0.35))
        elif fusion_mode == "convex_scalar":
            self.gate_bias = nn.Parameter(torch.tensor(-0.5))  # init w ~ 0.38
        elif fusion_mode == "convex_gated":
            d_in = core.d_model
            self.gate_proj = nn.Linear(d_in + 1, 1, bias=True)
            nn.init.zeros_(self.gate_proj.weight)
            nn.init.constant_(self.gate_proj.bias, -0.5)
        elif fusion_mode != "none":
            raise ValueError(f"Unknown fusion_mode: {fusion_mode}")

    def forward(
        self,
        x: torch.Tensor,
        hash_logp: Optional[torch.Tensor] = None,
        K: Optional[int] = None,
        return_state: bool = False,
        **kwargs,
    ) -> Dict[str, torch.Tensor]:
        need_state = return_state or (self.fusion_mode == "convex_gated" and hash_logp is not None)
        out = self.core(x, K=K, return_state=need_state, **kwargs)
        logits_neural = out["logits"]
        log_p_neural = F.log_softmax(logits_neural, dim=-1)
        out["log_p_neural"] = log_p_neural

        if self.fusion_mode == "none" or hash_logp is None:
            out["log_p_mix"] = log_p_neural
            out["mean_w"] = torch.tensor(0.0, device=x.device)
            return out

        if self.fusion_mode == "additive":
            g = F.softplus(self.g_hash)
            out["logits"] = logits_neural + g * hash_logp
            out["log_p_mix"] = F.log_softmax(out["logits"], dim=-1)
            out["mean_w"] = g.detach()
            return out

        # Exact normalized convex log-prob mixture: log((1-w) p_neural + w p_hash)
        if self.fusion_mode == "convex_scalar":
            w = torch.sigmoid(self.gate_bias).view(1, 1, 1)
        else:
            st = out["state"]
            if st.ndim == 4:
                st = st.reshape(st.size(0), st.size(1), -1)
            # Hash distribution entropy (lower entropy = confident n-gram match!)
            p_h = hash_logp.exp()
            h_ent = -(p_h * hash_logp).sum(dim=-1, keepdim=True) / math.log(256.0)
            w = torch.sigmoid(self.gate_proj(torch.cat([st, h_ent], dim=-1)))  # [B, T, 1]

        w_c = w.clamp(1e-4, 1.0 - 1e-4)
        log_p_mix = torch.logaddexp(
            torch.log(1.0 - w_c) + log_p_neural,
            torch.log(w_c) + hash_logp,
        )
        out["log_p_mix"] = log_p_mix
        out["logits"] = log_p_mix  # valid log-probabilities for downstream CE/sampling
        out["mean_w"] = w_c.mean().detach()
        return out


@torch.no_grad()
def eval_bpb(
    model: ConvexHashFusionWrapper,
    val_bytes: np.ndarray,
    seq_len: int,
    n_seqs: int,
    hash_tier: Optional[LOOColdNgramHashTier] = None,
    use_hash: bool = False,
    K: int = 4,
    batch_size: int = 16,
    force_neural_only: bool = False,
) -> Tuple[float, float]:
    """Return (bpb, eval_tokens_per_sec) on the second half of held-out windows."""
    model.eval()
    stride = max(1, (len(val_bytes) - seq_len - 1) // n_seqs)
    xs, ys = [], []
    for i in range(n_seqs):
        s = i * stride
        if s + seq_len + 1 > len(val_bytes):
            break
        xs.append(val_bytes[s : s + seq_len])
        ys.append(val_bytes[s + 1 : s + seq_len + 1])
    x_all = np.stack(xs, axis=0)
    y_all = np.stack(ys, axis=0)

    total_nll = 0.0
    total_tok = 0
    total_all_tok = 0
    t0 = time.perf_counter()
    for i in range(0, len(x_all), batch_size):
        xb_np = x_all[i : i + batch_size]
        yb = torch.from_numpy(y_all[i : i + batch_size].astype(np.int64))
        xb = torch.from_numpy(xb_np.astype(np.int64))
        h_lp = None if (force_neural_only or not use_hash or hash_tier is None) else hash_tier.query_batch(xb_np, leave_one_out=False)
        out = model(xb, hash_logp=h_lp, K=K)
        log_p = out["log_p_neural"] if force_neural_only else out["log_p_mix"]
        half = seq_len // 2
        nll = F.nll_loss(log_p[:, half:].reshape(-1, 256), yb[:, half:].reshape(-1), reduction="sum").item()
        total_nll += nll
        total_tok += yb[:, half:].numel()
        total_all_tok += xb.numel()
    dt = max(1e-6, time.perf_counter() - t0)
    bpb = (total_nll / max(1, total_tok)) / math.log(2.0)
    return bpb, total_all_tok / dt


def run_sprint0_byte_lm(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    raw = np.fromfile(args.data_path, dtype=np.uint8)
    split = int(0.9 * len(raw))
    train_bytes = raw[:split]
    val_bytes = raw[split:]

    core = build_fair_model(args.scale, args.model, vocab_size=256, num_classes=256, causal=True, pool_mode="seq")
    model = ConvexHashFusionWrapper(core, fusion_mode=args.fusion)
    n_params, kb_q15 = count_params(model)
    use_hash = args.fusion != "none"
    hash_tier = LOOColdNgramHashTier(train_bytes) if use_hash else None

    is_spinor = isinstance(core, SpinorLLGModel)
    lam_fp = args.lambda_fp if is_spinor else 0.0
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    tag = f"{args.model}_{args.fusion}" if args.fusion != "none" else args.model
    if args.fusion.startswith("convex") and not args.loo:
        tag += "_noloo"
    print(
        f"[SPRINT0 | {tag}] params={n_params:,} ({kb_q15:.1f} KB) | fusion={args.fusion} "
        f"loo={args.loo} eta={args.eta} | steps={args.steps}",
        flush=True,
    )

    t0 = time.perf_counter()
    warmup = max(30, args.steps // 12)
    max_start = len(train_bytes) - args.seq_len - 1
    train_toks_total = 0
    last_rho = 0.0
    last_w = 0.0

    for step in range(1, args.steps + 1):
        model.train()
        starts = rng.integers(0, max_start, size=args.batch_size)
        xb_np = np.stack([train_bytes[s : s + args.seq_len] for s in starts], axis=0)
        yb_np = np.stack([train_bytes[s + 1 : s + args.seq_len + 1] for s in starts], axis=0)
        xb = torch.from_numpy(xb_np.astype(np.int64))
        yb = torch.from_numpy(yb_np.astype(np.int64))
        train_toks_total += xb.numel()

        h_lp = hash_tier.query_batch(xb_np, y_np=yb_np, leave_one_out=args.loo) if use_hash else None

        lr_scale = step / warmup if step < warmup else 0.05 + 0.95 * 0.5 * (
            1.0 + math.cos(math.pi * (step - warmup) / max(1, args.steps - warmup))
        )
        for g in opt.param_groups:
            g["lr"] = args.lr * lr_scale

        opt.zero_grad(set_to_none=True)
        out = model(xb, hash_logp=h_lp, K=args.K)
        nll_mix = F.nll_loss(out["log_p_mix"].reshape(-1, 256), yb.reshape(-1))
        nll_neu = F.nll_loss(out["log_p_neural"].reshape(-1, 256), yb.reshape(-1))
        if use_hash and args.fusion.startswith("convex"):
            ce = (1.0 - args.eta) * nll_mix + args.eta * nll_neu
        else:
            ce = nll_mix
        loss = ce + lam_fp * out["rho_term"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        last_rho = float(out["rho_term"].item())
        last_w = float(out["mean_w"].item())

        if step % max(100, args.steps // 4) == 0 or step == args.steps:
            b1, _ = eval_bpb(model, val_bytes, 64, 48, hash_tier, use_hash, K=args.K)
            b4, _ = eval_bpb(model, val_bytes, 256, 24, hash_tier, use_hash, K=args.K)
            b1_n, _ = eval_bpb(model, val_bytes, 64, 48, hash_tier, use_hash, K=args.K, force_neural_only=True) if use_hash else (b1, 0.0)
            print(
                f"[{tag:30s}] step {step:3d}/{args.steps} ({time.perf_counter()-t0:5.1f}s) | "
                f"tr_mix={nll_mix.item()/math.log(2):.3f} | 1x={b1:.3f} (neu={b1_n:.3f}) | 4x={b4:.3f} | "
                f"rho={last_rho:.3f} w={last_w:.3f}",
                flush=True,
            )

    train_wall = time.perf_counter() - t0
    toks_per_sec_train = train_toks_total / max(1e-6, train_wall)

    # Held-out evaluation (1x, 2x, 4x) + standalone neural-only check
    b1, _ = eval_bpb(model, val_bytes, 64, 96, hash_tier, use_hash, K=args.K)
    b2, _ = eval_bpb(model, val_bytes, 128, 64, hash_tier, use_hash, K=args.K)
    b4, tok_eval = eval_bpb(model, val_bytes, 256, 48, hash_tier, use_hash, K=args.K)
    b1_neu, _ = eval_bpb(model, val_bytes, 64, 96, hash_tier, use_hash, K=args.K, force_neural_only=True)
    b4_neu, _ = eval_bpb(model, val_bytes, 256, 48, hash_tier, use_hash, K=args.K, force_neural_only=True)

    # Zero-calibration quantization at 4x (256 B): Q1.15, W8A8, W4A4
    def _eval4x(m_core):
        w_wrap = ConvexHashFusionWrapper(m_core, fusion_mode=args.fusion)
        if args.fusion == "additive":
            w_wrap.g_hash.data.copy_(model.g_hash.data)
        elif args.fusion == "convex_scalar":
            w_wrap.gate_bias.data.copy_(model.gate_bias.data)
        elif args.fusion == "convex_gated":
            w_wrap.gate_proj.load_state_dict(model.gate_proj.state_dict())
        b, _ = eval_bpb(w_wrap, val_bytes, 256, 48, hash_tier, use_hash, K=args.K)
        return b

    b4_q15 = _eval4x(quantize_weights_copy(model.core, bits=16))
    b4_w8a8 = evaluate_quantized_wXaX(model.core, _eval4x, w_bits=8, a_bits=8)
    b4_w4a4 = evaluate_quantized_wXaX(model.core, _eval4x, w_bits=4, a_bits=4)

    # Universal physics & SVD audit
    x_aud = torch.from_numpy(np.stack([val_bytes[i * 64 : (i + 1) * 64] for i in range(16)], axis=0).astype(np.int64))
    pa_full = run_physics_audit(model, x_aud, K_base=args.K, K_extra=4)

    metrics = {
        "bpb_1x": round(b1, 4),
        "bpb_2x": round(b2, 4),
        "bpb_4x": round(b4, 4),
        "extrap_delta_4x_1x": round(b4 - b1, 4),
        "bpb_1x_neural_only": round(b1_neu, 4),
        "bpb_4x_neural_only": round(b4_neu, 4),
        "bpb_4x_q15": round(b4_q15, 4),
        "bpb_4x_w8a8": round(b4_w8a8, 4),
        "bpb_4x_w4a4": round(b4_w4a4, 4),
        "delta_w8a8": round(b4_w8a8 - b4, 4),
        "delta_w4a4": round(b4_w4a4 - b4, 4),
        "rho_term_final": round(last_rho, 4),
        "mean_hash_weight": round(last_w, 4),
    }
    receipt = make_receipt_v2(
        sprint="sprint0",
        experiment="sprint0_convex_hash_and_fair_baselines",
        env="cloud_cpu",
        model=tag,
        seed=args.seed,
        params_neural=n_params,
        train_seq_len=args.seq_len,
        K_train=args.K,
        steps=args.steps,
        wall_clock_s=train_wall,
        tokens_per_sec_train=toks_per_sec_train,
        tokens_per_sec_eval=tok_eval,
        peak_vram_mb=0.0,
        external_ram_mb=hash_tier.ram_mb if hash_tier else 0.0,
        metrics=metrics,
        physics_audit={
            "lyap_lambda": pa_full["lyap_lambda"],
            "kick_recovery_pct": pa_full["kick_recovery_pct"],
            "s_act": pa_full["s_act"],
            "probe_r2": pa_full["probe_r2"],
        },
        checkpoint_path=None,
        extra={
            "scale": args.scale,
            "fusion_mode": args.fusion,
            "leave_one_out": args.loo,
            "eta_unburied": args.eta,
            "s2_norm_err": pa_full["s2_norm_err"],
            "core_r_norm": pa_full["core_r_norm"],
            "stencil_mode0": pa_full["stencil_mode0"],
        },
    )
    out_fn = os.path.join(args.out_dir, f"{tag}_s{args.seed}.result_v2.json")
    save_receipt_v2(receipt, out_fn)
    print(
        f"=== DONE [{tag}] 1x={b1:.3f} (neu={b1_neu:.3f}) 2x={b2:.3f} 4x={b4:.3f} (d4-1={b4-b1:+.3f}) | "
        f"Q15={b4_q15:.3f} W8A8={b4_w8a8:.3f} W4A4={b4_w4a4:.3f} | "
        f"rho={last_rho:.3f} S_act={pa_full['s_act']:.2f} lyap={pa_full['lyap_lambda']} ===",
        flush=True,
    )
    if pa_full["stencil_mode0"]:
        print(f"  SVD Mode 0: {pa_full['stencil_mode0']}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scale", type=str, default="160k")
    p.add_argument("--model", type=str, required=True)
    p.add_argument("--fusion", type=str, default="none", choices=["none", "additive", "convex_scalar", "convex_gated"])
    p.add_argument("--loo", action="store_true", help="Use exact Leave-One-Out count subtraction on train batches")
    p.add_argument("--eta", type=float, default=0.35, help="Unburied auxiliary neural-only CE weight for convex fusion")
    p.add_argument("--data_path", type=str, default="/home/antigravity/spinor-lab/data/tinyshakespeare.txt")
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--seq_len", type=int, default=64)
    p.add_argument("--K", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--lambda_fp", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--out_dir", type=str, default="/home/antigravity/DevaRamadhan/spinor-llg-lab/cloud_lab/results/sprint0")
    args = p.parse_args()
    run_sprint0_byte_lm(args)


if __name__ == "__main__":
    main()
