"""
Experiment 5 (#2): Raw Byte-Level Language Modeling Showdown (TinyShakespeare).

Compares strictly parameter-matched (~160K neural params, raw 256-byte vocab, ZERO tokenizer)
causal architectures trained at T_train=64 and evaluated for length extrapolation at
1x (T=64), 2x (T=128), and 4x (T=256), plus SVD Spectroscopy of English byte propagators:

  1. byte_gpt             : Modern Pre-RMSNorm + RoPE + SwiGLU Looped Transformer (~160K)
  2. byte_su2_ewald       : Korobochka's raw SU(2)+Ewald neural core (zero Norm/RoPE, ~160K)
  3. byte_carbonbrain     : Faithful 3-Tier CarbonBrain replica (SU(2)+Ewald + Tier-2 Cold
                            Streaming N-gram Hash Table + Tier-3 Episodic Copy Radar)
  4. byte_su2_hybrid      : Our native SU(2)+Hybrid (Non-Abelian SU(2) Gauge + Dipole Delta
                            Polarizability, ZERO external copy/hash hack, ~160K)
  5. byte_su2_hybrid_hash : Our SU(2)+Hybrid + Tier-2 Cold Streaming N-gram Hash Table

Metrics:
  - Held-out Bits-Per-Byte (BPB = CE / ln 2) at 1x (64B), 2x (128B), 4x (256B)
  - Extrapolation drift: BPB(4x) - BPB(1x) (negative = improves with longer context!)
  - Physics audit: Lyapunov lambda_L, S_act outliers, Q1.15 quantization BPB delta
  - English SVD Spectroscopy on learned causal spatial propagator (testing S0Comp!)
  - Live generated text sample from each model
"""

from __future__ import annotations
import argparse
import json
import math
import os
import time
from collections import defaultdict
from typing import Dict, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from models import SpinorLLGModel, LoopedTransformerModel, count_params
from diagnostics import measure_dynamical_stability, quantize_model_copy


class ColdNgramHashTier:
    """Tier-2 Cold Streaming N-gram Byte Hash Table (strictly fit on train split only).

    Mimics CarbonBrain's non-parametric cold hash table (stored in host RAM, 0 neural params).
    Uses compact backoff over 4-gram -> 3-gram -> 2-gram byte suffixes with Laplace smoothing.
    """
    def __init__(self, train_bytes: np.ndarray, max_entries: int = 80000):
        t0 = time.perf_counter()
        self.tables = {2: defaultdict(lambda: defaultdict(int)),
                       3: defaultdict(lambda: defaultdict(int)),
                       4: defaultdict(lambda: defaultdict(int))}
        # Unigram prior
        uni = np.bincount(train_bytes, minlength=256).astype(np.float32) + 1.0
        self.uni_logp = np.log(uni / uni.sum())

        arr = train_bytes.tolist()
        n = len(arr)
        for i in range(4, n):
            nxt = arr[i]
            b1 = arr[i - 1]
            b2 = (arr[i - 2] << 8) | b1
            b3 = (arr[i - 3] << 16) | b2
            b4 = (arr[i - 4] << 24) | b3
            self.tables[2][b2][nxt] += 1
            self.tables[3][b3][nxt] += 1
            self.tables[4][b4][nxt] += 1

        # Compact into top-K frequent contexts -> dict[key] = (bytes_arr, probs_arr, total)
        self.compact = {}
        total_bytes_ram = 0
        for order in (4, 3, 2):
            items = sorted(self.tables[order].items(), key=lambda kv: sum(kv[1].values()), reverse=True)[:max_entries]
            c = {}
            for k, cnts in items:
                tot = float(sum(cnts.values()))
                if tot < 2:
                    continue
                ks = np.fromiter(cnts.keys(), dtype=np.uint8)
                vs = np.fromiter(cnts.values(), dtype=np.float32) / tot
                c[k] = (ks, vs, tot)
                total_bytes_ram += 8 + len(ks) * 5
            self.compact[order] = c
        self.tables = None
        self.ram_mb = total_bytes_ram / (1024.0 * 1024.0)
        print(f"[Tier-2 Cold Hash] built in {time.perf_counter()-t0:.1f}s | {self.ram_mb:.2f} MiB RAM", flush=True)

    def query_batch(self, x_np: np.ndarray) -> torch.Tensor:
        """Return smoothed log-prob bias [B, T, 256] strictly causal for predicting x[:, t+1]."""
        B, T = x_np.shape
        out = np.broadcast_to(self.uni_logp[None, None, :], (B, T, 256)).copy()
        c4, c3, c2 = self.compact[4], self.compact[3], self.compact[2]
        for b in range(B):
            row = x_np[b].tolist()
            for t in range(1, T):
                hit = None
                if t >= 3:
                    k4 = (row[t - 3] << 24) | (row[t - 2] << 16) | (row[t - 1] << 8) | row[t]
                    hit = c4.get(k4)
                if hit is None and t >= 2:
                    k3 = (row[t - 2] << 16) | (row[t - 1] << 8) | row[t]
                    hit = c3.get(k3)
                if hit is None:
                    k2 = (row[t - 1] << 8) | row[t]
                    hit = c2.get(k2)
                if hit is not None:
                    ks, vs, tot = hit
                    # Smooth mixture with unigram floor proportional to confidence tot/(tot+2)
                    w = tot / (tot + 2.0)
                    p = np.exp(self.uni_logp) * (1.0 - w)
                    p[ks] += w * vs
                    out[b, t] = np.log(np.clip(p, 1e-6, 1.0))
        return torch.from_numpy(out)


def compute_episodic_copy_radar(x_np: np.ndarray) -> torch.Tensor:
    """Tier-3 Episodic Copy Radar (strictly causal in-context 2-byte/3-byte match bonus).

    At each position t, scans earlier positions s < t in the SAME context window for matching
    2-byte or 3-byte suffixes and boosts the byte x[s+1] that followed (weighted by recency).
    Returns [B, T, 256] zero-mean-ish copy bonus tensor.
    """
    B, T = x_np.shape
    bonus = np.zeros((B, T, 256), dtype=np.float32)
    for b in range(B):
        row = x_np[b].tolist()
        seen2 = defaultdict(list)
        seen3 = defaultdict(list)
        for t in range(T):
            # Query matches BEFORE inserting position t-1 -> t (strictly causal!)
            if t >= 2:
                k3 = (row[t - 2] << 16) | (row[t - 1] << 8) | row[t]
                hits3 = seen3.get(k3)
                if hits3:
                    for nxt, pos in hits3[-4:]:
                        bonus[b, t, nxt] += 1.0 / (1.0 + 0.01 * (t - pos))
            if t >= 1:
                k2 = (row[t - 1] << 8) | row[t]
                hits2 = seen2.get(k2)
                if hits2:
                    for nxt, pos in hits2[-4:]:
                        bonus[b, t, nxt] += 0.35 / (1.0 + 0.02 * (t - pos))
            # Now record what followed earlier suffixes (up to predicting row[t])
            if t >= 2:
                pk2 = (row[t - 2] << 8) | row[t - 1]
                seen2[pk2].append((row[t], t - 1))
            if t >= 3:
                pk3 = (row[t - 3] << 16) | (row[t - 2] << 8) | row[t - 1]
                seen3[pk3].append((row[t], t - 1))
    return torch.from_numpy(np.log1p(bonus))


class CarbonBrainWrapper(nn.Module):
    """Wraps a neural byte LM with optional Tier-2 Cold Hash gate (g_hash) and Tier-3 Copy Radar (g_copy)."""
    def __init__(self, core: nn.Module, use_hash: bool = False, use_copy: bool = False):
        super().__init__()
        self.core = core
        self.use_hash = use_hash
        self.use_copy = use_copy
        self.g_hash = nn.Parameter(torch.tensor(0.35)) if use_hash else None
        self.g_copy = nn.Parameter(torch.tensor(0.50)) if use_copy else None

    def forward(
        self,
        x: torch.Tensor,
        hash_logp: torch.Tensor = None,
        copy_bonus: torch.Tensor = None,
        K: int = None,
        **kwargs,
    ):
        out = self.core(x, K=K, **kwargs)
        logits = out["logits"]
        if self.use_hash and hash_logp is not None:
            logits = logits + F.softplus(self.g_hash) * hash_logp
        if self.use_copy and copy_bonus is not None:
            logits = logits + F.softplus(self.g_copy) * copy_bonus
        out["logits"] = logits
        return out


def build_byte_model(name: str, K: int = 4) -> Tuple[CarbonBrainWrapper, bool, bool]:
    """Exact ~160K neural parameter parity across all raw byte-level models (vocab=256)."""
    if name == "byte_gpt":
        core = LoopedTransformerModel(256, 256, d_model=96, n_heads=4, d_ff=256, K=K, causal=True, pool_mode="seq")
        return CarbonBrainWrapper(core, False, False), False, False
    elif name == "byte_su2_ewald":
        core = SpinorLLGModel(256, 256, n_heads=32, d_ff=166, K=K, use_precession=True, glial_type="ewald", causal=True, pool_mode="seq")
        return CarbonBrainWrapper(core, False, False), False, False
    elif name == "byte_carbonbrain":
        core = SpinorLLGModel(256, 256, n_heads=32, d_ff=166, K=K, use_precession=True, glial_type="ewald", causal=True, pool_mode="seq")
        return CarbonBrainWrapper(core, True, True), True, True
    elif name == "byte_su2_hybrid":
        core = SpinorLLGModel(256, 256, n_heads=32, d_ff=118, K=K, use_precession=True, glial_type="hybrid", causal=True, pool_mode="seq", d_k_delta=8)
        return CarbonBrainWrapper(core, False, False), False, False
    elif name == "byte_su2_hybrid_hash":
        core = SpinorLLGModel(256, 256, n_heads=32, d_ff=118, K=K, use_precession=True, glial_type="hybrid", causal=True, pool_mode="seq", d_k_delta=8)
        return CarbonBrainWrapper(core, True, False), True, False
    else:
        raise ValueError(f"Unknown byte LM model: {name}")


@torch.no_grad()
def eval_bpb(
    model: CarbonBrainWrapper,
    val_bytes: np.ndarray,
    seq_len: int,
    n_seqs: int,
    hash_tier: ColdNgramHashTier = None,
    use_hash: bool = False,
    use_copy: bool = False,
    K: int = 4,
    batch_size: int = 16,
) -> float:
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
    for i in range(0, len(x_all), batch_size):
        xb_np = x_all[i : i + batch_size]
        yb = torch.from_numpy(y_all[i : i + batch_size].astype(np.int64))
        xb = torch.from_numpy(xb_np.astype(np.int64))
        h_lp = hash_tier.query_batch(xb_np) if (use_hash and hash_tier is not None) else None
        c_bn = compute_episodic_copy_radar(xb_np) if use_copy else None
        logits = model(xb, hash_logp=h_lp, copy_bonus=c_bn, K=K)["logits"]
        # Evaluate on second half of window so long-range context genuinely matters!
        half = seq_len // 2
        nll = F.cross_entropy(logits[:, half:].reshape(-1, 256), yb[:, half:].reshape(-1), reduction="sum").item()
        total_nll += nll
        total_tok += yb[:, half:].numel()
    return (total_nll / max(1, total_tok)) / math.log(2.0)


@torch.no_grad()
def sample_text(
    model: CarbonBrainWrapper,
    prompt: str,
    max_new: int = 160,
    hash_tier: ColdNgramHashTier = None,
    use_hash: bool = False,
    use_copy: bool = False,
    K: int = 4,
    temp: float = 0.75,
) -> str:
    model.eval()
    seq = list(prompt.encode("utf-8"))
    for _ in range(max_new):
        ctx = np.array([seq[-128:]], dtype=np.int64)
        xb = torch.from_numpy(ctx)
        h_lp = hash_tier.query_batch(ctx) if (use_hash and hash_tier is not None) else None
        c_bn = compute_episodic_copy_radar(ctx) if use_copy else None
        logits = model(xb, hash_logp=h_lp, copy_bonus=c_bn, K=K)["logits"][0, -1]
        probs = F.softmax(logits / temp, dim=-1)
        # Top-p / top-k clean sampling
        topv, topi = torch.topk(probs, 20)
        topv = topv / topv.sum()
        nxt = topi[torch.multinomial(topv, 1)].item()
        seq.append(nxt)
    return bytes(seq).decode("utf-8", errors="replace")


def english_svd_spectroscopy(core: nn.Module):
    """Run SVD spectroscopy on the learned causal English byte spatial stencil (testing S0Comp!)."""
    if not hasattr(core, "glial") or core.glial is None or not hasattr(core.glial, "short_conv"):
        return None
    W = core.glial.short_conv.weight.squeeze(1).detach().cpu().float()  # [3H, 4]
    U, S, Vh = torch.linalg.svd(W, full_matrices=False)
    var = (S ** 2) / (S ** 2).sum().clamp_min(1e-12)
    p = var.clamp_min(1e-12)
    r_eff = math.exp(-(p * p.log()).sum().item())
    modes = []
    for i in range(min(3, Vh.size(0))):
        v = Vh[i]
        if v[v.abs().argmax()] < 0:
            v = -v
        modes.append({
            "mode": i,
            "var_pct": round(100.0 * var[i].item(), 2),
            "vec_t_minus_3_to_0": [round(float(x), 4) for x in v.tolist()],
        })
    return {"r_eff": round(r_eff, 3), "top2_var_pct": round(100.0 * var[:2].sum().item(), 2), "modes": modes}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=str, required=True,
                   choices=["byte_gpt", "byte_su2_ewald", "byte_carbonbrain", "byte_su2_hybrid", "byte_su2_hybrid_hash"])
    p.add_argument("--data_path", type=str, default="/home/antigravity/spinor-lab/data/tinyshakespeare.txt")
    p.add_argument("--steps", type=int, default=450)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--seq_len", type=int, default=64)
    p.add_argument("--K", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--lambda_fp", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--hash_dropout", type=float, default=0.0)
    p.add_argument("--out_dir", type=str, default="/home/antigravity/spinor-lab/results/exp5_lm")
    args = p.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    raw = np.fromfile(args.data_path, dtype=np.uint8)
    split = int(0.9 * len(raw))
    train_bytes = raw[:split]
    val_bytes = raw[split:]

    model, use_hash, use_copy = build_byte_model(args.model, K=args.K)
    n_params, kb_q15 = count_params(model)
    hash_tier = ColdNgramHashTier(train_bytes) if use_hash else None
    lam_fp = 0.0 if args.model == "byte_gpt" else args.lambda_fp
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    tag = f"{args.model}_hdrop{int(args.hash_dropout*100)}" if args.hash_dropout > 0 else args.model
    print(f"[BYTE-LM | {tag}] neural_params={n_params:,} ({kb_q15:.1f} KB Q1.15) | hash={use_hash} (drop={args.hash_dropout}) copy={use_copy} | steps={args.steps}", flush=True)
    t0 = time.perf_counter()
    warmup = max(30, args.steps // 12)
    max_start = len(train_bytes) - args.seq_len - 1

    for step in range(1, args.steps + 1):
        model.train()
        starts = rng.integers(0, max_start, size=args.batch_size)
        xb_np = np.stack([train_bytes[s : s + args.seq_len] for s in starts], axis=0)
        yb_np = np.stack([train_bytes[s + 1 : s + args.seq_len + 1] for s in starts], axis=0)
        xb = torch.from_numpy(xb_np.astype(np.int64))
        yb = torch.from_numpy(yb_np.astype(np.int64))
        drop_h = use_hash and (args.hash_dropout > 0.0) and (rng.random() < args.hash_dropout)
        h_lp = None if (not use_hash or drop_h) else hash_tier.query_batch(xb_np)
        c_bn = compute_episodic_copy_radar(xb_np) if use_copy else None

        lr_scale = step / warmup if step < warmup else 0.05 + 0.95 * 0.5 * (
            1.0 + math.cos(math.pi * (step - warmup) / max(1, args.steps - warmup))
        )
        for g in opt.param_groups:
            g["lr"] = args.lr * lr_scale

        opt.zero_grad(set_to_none=True)
        out = model(xb, hash_logp=h_lp, copy_bonus=c_bn, K=args.K)
        ce = F.cross_entropy(out["logits"].reshape(-1, 256), yb.reshape(-1))
        loss = ce + lam_fp * out["rho_term"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % max(90, args.steps // 5) == 0 or step == args.steps:
            b1 = eval_bpb(model, val_bytes, 64, 48, hash_tier, use_hash, use_copy, K=args.K)
            b2 = eval_bpb(model, val_bytes, 128, 32, hash_tier, use_hash, use_copy, K=args.K)
            b4 = eval_bpb(model, val_bytes, 256, 24, hash_tier, use_hash, use_copy, K=args.K)
            gh = f" g_h={F.softplus(model.g_hash).item():.2f}" if use_hash else ""
            gc = f" g_c={F.softplus(model.g_copy).item():.2f}" if use_copy else ""
            print(
                f"[{tag:24s}] step {step:3d}/{args.steps} ({time.perf_counter()-t0:5.1f}s) | "
                f"tr_bpb={ce.item()/math.log(2):.3f} | 1x(64)={b1:.3f} | 2x(128)={b2:.3f} | 4x(256)={b4:.3f} | "
                f"rho={out['rho_term'].item():.3f}{gh}{gc}",
                flush=True,
            )

    # Final evaluation on larger held-out slice
    b1 = eval_bpb(model, val_bytes, 64, 96, hash_tier, use_hash, use_copy, K=args.K)
    b2 = eval_bpb(model, val_bytes, 128, 64, hash_tier, use_hash, use_copy, K=args.K)
    b4 = eval_bpb(model, val_bytes, 256, 48, hash_tier, use_hash, use_copy, K=args.K)

    # Q1.15 quantization check on core
    q15_wrap = CarbonBrainWrapper(quantize_model_copy(model.core, bits=16), use_hash, use_copy)
    if use_hash:
        q15_wrap.g_hash.data.copy_(model.g_hash.data)
    if use_copy:
        q15_wrap.g_copy.data.copy_(model.g_copy.data)
    b4_q15 = eval_bpb(q15_wrap, val_bytes, 256, 48, hash_tier, use_hash, use_copy, K=args.K)

    # Dynamical stability on core
    sample_x = torch.from_numpy(np.stack([val_bytes[i * 64 : (i + 1) * 64] for i in range(16)], axis=0).astype(np.int64))
    dyn = measure_dynamical_stability(model.core, sample_x, None, K_base=args.K, K_extra=4)
    svd_en = english_svd_spectroscopy(model.core)
    gen = sample_text(model, "ROMEO:\nO, she doth teach the torches to burn bright!\nJULIET:\n", 140, hash_tier, use_hash, use_copy, K=args.K)

    res = {
        "model": tag,
        "neural_params": n_params,
        "q15_kb": round(kb_q15, 2),
        "hash_ram_mb": round(hash_tier.ram_mb, 2) if hash_tier else 0.0,
        "use_hash": use_hash,
        "use_copy": use_copy,
        "hash_dropout": args.hash_dropout,
        "g_hash": round(F.softplus(model.g_hash).item(), 3) if use_hash else 0.0,
        "g_copy": round(F.softplus(model.g_copy).item(), 3) if use_copy else 0.0,
        "train_time_s": round(time.perf_counter() - t0, 1),
        "bpb_1x_64": round(b1, 4),
        "bpb_2x_128": round(b2, 4),
        "bpb_4x_256": round(b4, 4),
        "extrap_delta_4x_1x": round(b4 - b1, 4),
        "bpb_4x_q15": round(b4_q15, 4),
        "q15_bpb_drop": round(b4_q15 - b4, 4),
        "lyap_lambda": round(dyn["lyap_lambda"], 4),
        "kick_recovery_pct": round(dyn["kick_recovery_pct"], 2),
        "s_act": round(dyn["s_act"], 3),
        "english_svd": svd_en,
        "sample": gen,
    }
    out_fn = os.path.join(args.out_dir, f"{tag}_s{args.seed}.json")
    with open(out_fn, "w") as f:
        json.dump(res, f, indent=2)
    print(f"=== DONE [{tag}] 1x={b1:.3f} 2x={b2:.3f} 4x={b4:.3f} (d4-1={b4-b1:+.3f}) Q15={b4_q15:.3f} Lyap={dyn['lyap_lambda']:+.3f} S={dyn['s_act']:.2f} ===", flush=True)
    if svd_en:
        print(f"  English SVD r_eff={svd_en['r_eff']} top2={svd_en['top2_var_pct']}% | m0={svd_en['modes'][0]}", flush=True)
    print("  SAMPLE:", repr(gen[:180]), flush=True)


if __name__ == "__main__":
    main()
