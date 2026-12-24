"""
Experiment 2: Hostile-Reviewer Stress Tests & Mad-Scientist Upgrades.

Tests the two regimes where flat/Abelian Ewald fields have theoretical limits:
  - Task 2A: Non-Abelian Group Word Problem (S_3 running product)
      Train L=16 -> Test ID L=16, OOD 2x L=32, OOD 4x L=64
      Tests Upgrade #1: Non-Abelian SU(2) Quaternion Gauge Holonomy Glial Field!
  - Task 2B: Long-Range Key-Value Associative Recall (4 pairs + long distractor gap)
      Train gap 6..18 -> Test ID gap 6..18, OOD 2x gap 32..48, OOD 4x gap 64..96
      Tests Upgrade #2: Spinor Polarizability Tensor Medium with Delta-Rule Screening!

All models are strictly parameter-matched (~45K params, ~88 KB Q1.15) and strictly causal.
"""

from __future__ import annotations
import argparse
import json
import math
import os
import time
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from benchmarks import S3WordProblemDataset, AssociativeRecallDataset
from models import SpinorLLGModel, LoopedTransformerModel, count_params
from diagnostics import measure_dynamical_stability, quantize_model_copy


def build_causal_model(name: str, vocab_size: int, num_classes: int, pool_mode: str, K: int = 4):
    """Strict ~45K parameter parity across all causal sequence models."""
    if name == "looped_tf":
        return LoopedTransformerModel(
            vocab_size, num_classes, d_model=64, n_heads=4, d_ff=144, K=K, causal=True, pool_mode=pool_mode
        )
    elif name == "su2_ewald":
        return SpinorLLGModel(
            vocab_size, num_classes, n_heads=20, d_ff=120, K=K, use_precession=True,
            glial_type="ewald", causal=True, pool_mode=pool_mode
        )
    elif name == "su2_gauge":
        return SpinorLLGModel(
            vocab_size, num_classes, n_heads=20, d_ff=96, K=K, use_precession=True,
            glial_type="gauge", causal=True, pool_mode=pool_mode
        )
    elif name == "su2_delta":
        return SpinorLLGModel(
            vocab_size, num_classes, n_heads=20, d_ff=94, K=K, use_precession=True,
            glial_type="delta", causal=True, pool_mode=pool_mode, d_k_delta=8
        )
    elif name == "su2_hybrid":
        return SpinorLLGModel(
            vocab_size, num_classes, n_heads=20, d_ff=72, K=K, use_precession=True,
            glial_type="hybrid", causal=True, pool_mode=pool_mode, d_k_delta=8
        )
    else:
        raise ValueError(f"Unknown causal model {name}")


@torch.no_grad()
def eval_s3(model, loader, K=None):
    model.eval()
    correct_all = 0
    total_all = 0
    correct_last = 0
    total_last = 0
    for x, y in loader:
        logits = model(x, K=K)["logits"]  # [B, T, 6]
        preds = logits.argmax(dim=-1)
        correct_all += (preds == y).sum().item()
        total_all += y.numel()
        correct_last += (preds[:, -1] == y[:, -1]).sum().item()
        total_last += y.size(0)
    return 100.0 * correct_all / max(1, total_all), 100.0 * correct_last / max(1, total_last)


@torch.no_grad()
def eval_recall(model, loader, K=None):
    model.eval()
    correct = 0
    total = 0
    for x, q_pos, y in loader:
        logits_seq = model(x, K=K)["logits"]  # [B, T, V]
        B, Q = q_pos.shape
        b_idx = torch.arange(B, device=x.device)[:, None].expand(B, Q)
        q_logits = logits_seq[b_idx, q_pos]   # [B, Q, V]
        preds = q_logits.argmax(dim=-1)
        correct += (preds == y).sum().item()
        total += y.numel()
    return 100.0 * correct / max(1, total)


def run_s3(args):
    train_ds = S3WordProblemDataset(16000, seq_len=16, seed=100 + args.seed)
    val_1x = S3WordProblemDataset(512, seq_len=16, seed=2001)
    val_2x = S3WordProblemDataset(512, seq_len=32, seed=2002)
    val_4x = S3WordProblemDataset(512, seq_len=64, seed=2003)

    tr_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True)
    l1x = DataLoader(val_1x, batch_size=128)
    l2x = DataLoader(val_2x, batch_size=128)
    l4x = DataLoader(val_4x, batch_size=128)

    model = build_causal_model(args.model, vocab_size=6, num_classes=6, pool_mode="seq", K=args.K)
    n_params, kb_q15 = count_params(model)
    lam_fp = 0.0 if args.model == "looped_tf" else args.lambda_fp
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    print(f"[S3 | {args.model}] params={n_params:,} ({kb_q15:.1f} KB) | steps={args.steps}", flush=True)
    t0 = time.perf_counter()
    it = iter(tr_loader)
    warmup = max(30, args.steps // 15)

    for step in range(1, args.steps + 1):
        model.train()
        try:
            x, y = next(it)
        except StopIteration:
            it = iter(tr_loader)
            x, y = next(it)

        lr_scale = step / warmup if step < warmup else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, args.steps - warmup)))
        for g in opt.param_groups:
            g["lr"] = args.lr * lr_scale

        opt.zero_grad(set_to_none=True)
        out = model(x, K=args.K)
        ce = F.cross_entropy(out["logits"].reshape(-1, 6), y.reshape(-1))
        loss = ce + lam_fp * out["rho_term"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % max(100, args.steps // 5) == 0 or step == args.steps:
            a1, l1 = eval_s3(model, l1x, K=args.K)
            a2, l2 = eval_s3(model, l2x, K=args.K)
            a4, l4 = eval_s3(model, l4x, K=args.K)
            print(
                f"[S3 | {args.model}] step {step:4d}/{args.steps} ({time.perf_counter()-t0:5.1f}s) | "
                f"ce={ce.item():.3f} | 1x(16)={a1:5.1f}% (last {l1:5.1f}%) | "
                f"2x(32)={a2:5.1f}% (last {l2:5.1f}%) | 4x(64)={a4:5.1f}% (last {l4:5.1f}%)",
                flush=True,
            )

    a1, l1 = eval_s3(model, l1x, K=args.K)
    a2, l2 = eval_s3(model, l2x, K=args.K)
    a4, l4 = eval_s3(model, l4x, K=args.K)
    q15 = quantize_model_copy(model, bits=16)
    a4_q15, _ = eval_s3(q15, l4x, K=args.K)
    dyn = measure_dynamical_stability(model, val_2x.xs[:32], None, K_base=args.K, K_extra=4)

    res = {
        "task": "s3",
        "model": args.model,
        "params": n_params,
        "q15_kb": round(kb_q15, 2),
        "train_time_s": round(time.perf_counter() - t0, 1),
        "acc_1x_all": round(a1, 2), "acc_1x_last": round(l1, 2),
        "acc_2x_all": round(a2, 2), "acc_2x_last": round(l2, 2),
        "acc_4x_all": round(a4, 2), "acc_4x_last": round(l4, 2),
        "acc_4x_q15": round(a4_q15, 2),
        "lyap_lambda": round(dyn["lyap_lambda"], 4),
        "kick_recovery_pct": round(dyn["kick_recovery_pct"], 2),
        "s_act": round(dyn["s_act"], 3),
    }
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, f"s3_{args.model}_s{args.seed}.json"), "w") as f:
        json.dump(res, f, indent=2)
    print(f"=== DONE [S3 | {args.model}] {res} ===", flush=True)


def run_recall(args):
    train_ds = AssociativeRecallDataset(20000, num_pairs=4, gap_min=6, gap_max=18, seed=100 + args.seed)
    val_1x = AssociativeRecallDataset(512, num_pairs=4, gap_min=6, gap_max=18, seed=3001)
    val_2x = AssociativeRecallDataset(512, num_pairs=4, gap_min=32, gap_max=48, seed=3002)
    val_4x = AssociativeRecallDataset(512, num_pairs=4, gap_min=64, gap_max=96, seed=3003)

    tr_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True)
    l1x = DataLoader(val_1x, batch_size=128)
    l2x = DataLoader(val_2x, batch_size=128)
    l4x = DataLoader(val_4x, batch_size=128)

    model = build_causal_model(
        args.model, vocab_size=train_ds.vocab_size, num_classes=train_ds.num_vals, pool_mode="seq", K=args.K
    )
    n_params, kb_q15 = count_params(model)
    lam_fp = 0.0 if args.model == "looped_tf" else args.lambda_fp
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    print(f"[RECALL | {args.model}] params={n_params:,} ({kb_q15:.1f} KB) | steps={args.steps}", flush=True)
    t0 = time.perf_counter()
    it = iter(tr_loader)
    warmup = max(30, args.steps // 15)

    for step in range(1, args.steps + 1):
        model.train()
        try:
            x, q_pos, y = next(it)
        except StopIteration:
            it = iter(tr_loader)
            x, q_pos, y = next(it)

        lr_scale = step / warmup if step < warmup else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, args.steps - warmup)))
        for g in opt.param_groups:
            g["lr"] = args.lr * lr_scale

        opt.zero_grad(set_to_none=True)
        out = model(x, K=args.K)
        logits_seq = out["logits"]  # [B, T, V]
        B, Q = q_pos.shape
        b_idx = torch.arange(B, device=x.device)[:, None].expand(B, Q)
        q_logits = logits_seq[b_idx, q_pos]
        ce = F.cross_entropy(q_logits.reshape(-1, train_ds.num_vals), y.reshape(-1))
        loss = ce + lam_fp * out["rho_term"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % max(100, args.steps // 5) == 0 or step == args.steps:
            a1 = eval_recall(model, l1x, K=args.K)
            a2 = eval_recall(model, l2x, K=args.K)
            a4 = eval_recall(model, l4x, K=args.K)
            print(
                f"[RECALL | {args.model}] step {step:4d}/{args.steps} ({time.perf_counter()-t0:5.1f}s) | "
                f"ce={ce.item():.3f} | ID(6-18)={a1:5.1f}% | 2x(32-48)={a2:5.1f}% | 4x(64-96)={a4:5.1f}%",
                flush=True,
            )

    a1 = eval_recall(model, l1x, K=args.K)
    a2 = eval_recall(model, l2x, K=args.K)
    a4 = eval_recall(model, l4x, K=args.K)
    q15 = quantize_model_copy(model, bits=16)
    a4_q15 = eval_recall(q15, l4x, K=args.K)
    dyn = measure_dynamical_stability(model, val_1x.xs[:32], None, K_base=args.K, K_extra=4)

    res = {
        "task": "recall",
        "model": args.model,
        "params": n_params,
        "q15_kb": round(kb_q15, 2),
        "train_time_s": round(time.perf_counter() - t0, 1),
        "acc_1x": round(a1, 2),
        "acc_2x": round(a2, 2),
        "acc_4x": round(a4, 2),
        "acc_4x_q15": round(a4_q15, 2),
        "lyap_lambda": round(dyn["lyap_lambda"], 4),
        "kick_recovery_pct": round(dyn["kick_recovery_pct"], 2),
        "s_act": round(dyn["s_act"], 3),
    }
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, f"recall_{args.model}_s{args.seed}.json"), "w") as f:
        json.dump(res, f, indent=2)
    print(f"=== DONE [RECALL | {args.model}] {res} ===", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", type=str, choices=["s3", "recall"], required=True)
    p.add_argument("--model", type=str, required=True)
    p.add_argument("--steps", type=int, default=800)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--K", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--lambda_fp", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--out_dir", type=str, default="/home/antigravity/spinor-lab/results/exp2")
    args = p.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    if args.task == "s3":
        run_s3(args)
    else:
        run_recall(args)


if __name__ == "__main__":
    main()
