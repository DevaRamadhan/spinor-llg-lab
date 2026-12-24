"""
Sprint 1 — Exp 6A: Fair Algorithmic Recheck (~46K params, 3 seeds, RTX 4060).

Re-runs Track 1's two decisive non-Abelian / long-range algorithmic stress tests:
  - Task 6A-1: S_3 Non-Abelian Group Word Problem (train L=16 -> eval 1x=16, 2x=32, 4x=64)
  - Task 6A-2: 4-Query Long-Range Associative Recall (train gap 6..18 -> eval ID, 2x=32..48, 4x=64..96)

Adds modern fair flat-R^D rivals from `cloud_lab/baselines_spec.py` (SPEC_PRESETS["45k"]):
  - alibi_gpt             (Pre-RMSNorm + SwiGLU + ALiBi length-extrapolating attention)
  - nope_gpt              (Pre-RMSNorm + SwiGLU + pure NoPE causal attention)
  - flat_deltanet_looped  (Primary rival: Flat-R^D Gated DeltaNet + RMSNorm, weight-tied K=4)
  - su2_ewald             (Abelian screened-Poisson S^2 baseline)
  - su2_hybrid_overdamped ((S^2)^H Gauge + Delta, gamma=0)
  - su2_hybrid_gated      ((S^2)^H Gauge + Delta, torque-gated Larmor precession gamma>0)

Also runs zero-calibration Q1.15, W8A8, and W4A4 quantization at 4x OOD length and full
universal physics audit (lyap_lambda, kick_recovery_pct, s_act) via `cloud_lab/receipt_v2.py`.
"""

from __future__ import annotations
import argparse
import json
import math
import os
import sys
import time
from typing import Dict, List
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CODE_DIR = os.path.join(_REPO_ROOT, "code")
for p in (_REPO_ROOT, _CODE_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from benchmarks import AssociativeRecallDataset, S3WordProblemDataset  # noqa: E402
from models import count_params  # noqa: E402
from cloud_lab.receipt_v2 import (  # noqa: E402
    evaluate_quantized_wXaX,
    make_receipt_v2,
    quantize_weights_copy,
    run_physics_audit,
    save_receipt_v2,
)
from gpu_lab.factory import build_gpu_fair_model, to_cloud_reference_copy  # noqa: E402


MODELS_6A = [
    "alibi_gpt",
    "nope_gpt",
    "flat_deltanet_looped",
    "su2_ewald",
    "su2_hybrid_overdamped",
    "su2_hybrid_gated",
]


@torch.no_grad()
def eval_s3(model, loader, device: torch.device, K: int = 4) -> tuple[float, float]:
    model.eval()
    c_all = t_all = c_last = t_last = 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        preds = model(x, K=K)["logits"].argmax(dim=-1)
        c_all += (preds == y).sum().item()
        t_all += y.numel()
        c_last += (preds[:, -1] == y[:, -1]).sum().item()
        t_last += y.size(0)
    return 100.0 * c_all / max(1, t_all), 100.0 * c_last / max(1, t_last)


@torch.no_grad()
def eval_recall(model, loader, device: torch.device, K: int = 4) -> float:
    model.eval()
    correct = total = 0
    for x, q_pos, y in loader:
        x = x.to(device, non_blocking=True)
        q_pos = q_pos.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits_seq = model(x, K=K)["logits"]
        B, Q = q_pos.shape
        b_idx = torch.arange(B, device=device)[:, None].expand(B, Q)
        preds = logits_seq[b_idx, q_pos].argmax(dim=-1)
        correct += (preds == y).sum().item()
        total += y.numel()
    return 100.0 * correct / max(1, total)


def run_one(task: str, model_name: str, seed: int, steps: int, batch_size: int, lr: float, out_dir: str, device: torch.device) -> dict:
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.cuda.reset_peak_memory_stats()

    K = 4
    if task == "s3":
        train_ds = S3WordProblemDataset(24000, seq_len=16, seed=100 + seed)
        val_1x = S3WordProblemDataset(512, seq_len=16, seed=2001)
        val_2x = S3WordProblemDataset(512, seq_len=32, seed=2002)
        val_4x = S3WordProblemDataset(512, seq_len=64, seed=2003)
        vocab_size, num_classes, train_seq_len = 6, 6, 16
        audit_x = val_2x.xs[:32].to(device)
    else:
        train_ds = AssociativeRecallDataset(24000, num_pairs=4, gap_min=6, gap_max=18, seed=100 + seed)
        val_1x = AssociativeRecallDataset(512, num_pairs=4, gap_min=6, gap_max=18, seed=3001)
        val_2x = AssociativeRecallDataset(512, num_pairs=4, gap_min=32, gap_max=48, seed=3002)
        val_4x = AssociativeRecallDataset(512, num_pairs=4, gap_min=64, gap_max=96, seed=3003)
        vocab_size, num_classes, train_seq_len = train_ds.vocab_size, train_ds.num_vals, int(train_ds.xs.shape[1])
        audit_x = val_1x.xs[:32].to(device)

    tr_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True)
    l1x = DataLoader(val_1x, batch_size=128)
    l2x = DataLoader(val_2x, batch_size=128)
    l4x = DataLoader(val_4x, batch_size=128)

    model = build_gpu_fair_model("45k", model_name, vocab_size=vocab_size, num_classes=num_classes, causal=True, pool_mode="seq", chunk_size=16).to(device)
    n_params, _ = count_params(model)
    lam_fp = 0.05 if model_name.startswith("su2_") else 0.0
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    warmup = max(30, steps // 15)
    it = iter(tr_loader)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    total_tok = 0

    for step in range(1, steps + 1):
        model.train()
        try:
            batch = next(it)
        except StopIteration:
            it = iter(tr_loader)
            batch = next(it)

        lr_scale = step / warmup if step < warmup else 0.05 + 0.95 * 0.5 * (
            1.0 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup))
        )
        for g in opt.param_groups:
            g["lr"] = lr * lr_scale

        opt.zero_grad(set_to_none=True)
        if task == "s3":
            x, y = batch[0].to(device, non_blocking=True), batch[1].to(device, non_blocking=True)
            out = model(x, K=K)
            ce = F.cross_entropy(out["logits"].reshape(-1, 6), y.reshape(-1))
        else:
            x = batch[0].to(device, non_blocking=True)
            q_pos = batch[1].to(device, non_blocking=True)
            y = batch[2].to(device, non_blocking=True)
            out = model(x, K=K)
            B, Q = q_pos.shape
            b_idx = torch.arange(B, device=device)[:, None].expand(B, Q)
            ce = F.cross_entropy(out["logits"][b_idx, q_pos].reshape(-1, num_classes), y.reshape(-1))

        loss = ce + lam_fp * out["rho_term"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        total_tok += x.numel()

    if device.type == "cuda":
        torch.cuda.synchronize()
    wall_s = time.perf_counter() - t0
    peak_vram = (torch.cuda.max_memory_allocated() / (1024.0 ** 2)) if device.type == "cuda" else 0.0

    # Strict FP32 evaluation + zero-calibration Q1.15 / W8A8 / W4A4 at 4x OOD
    if task == "s3":
        a1, l1 = eval_s3(model, l1x, device, K=K)
        a2, l2 = eval_s3(model, l2x, device, K=K)
        a4, l4 = eval_s3(model, l4x, device, K=K)
        a4_q15, _ = eval_s3(quantize_weights_copy(model, bits=16), l4x, device, K=K)
        a4_w8 = evaluate_quantized_wXaX(model, lambda m: eval_s3(m, l4x, device, K=K)[0], w_bits=8, a_bits=8)
        a4_w4 = evaluate_quantized_wXaX(model, lambda m: eval_s3(m, l4x, device, K=K)[0], w_bits=4, a_bits=4)
        metrics = {
            "acc_1x": round(a1, 2), "acc_1x_last": round(l1, 2),
            "acc_2x": round(a2, 2), "acc_2x_last": round(l2, 2),
            "acc_4x": round(a4, 2), "acc_4x_last": round(l4, 2),
            "acc_4x_q15": round(a4_q15, 2),
            "acc_4x_w8a8": round(a4_w8, 2),
            "acc_4x_w4a4": round(a4_w4, 2),
        }
    else:
        a1 = eval_recall(model, l1x, device, K=K)
        a2 = eval_recall(model, l2x, device, K=K)
        a4 = eval_recall(model, l4x, device, K=K)
        a4_q15 = eval_recall(quantize_weights_copy(model, bits=16), l4x, device, K=K)
        a4_w8 = evaluate_quantized_wXaX(model, lambda m: eval_recall(m, l4x, device, K=K), w_bits=8, a_bits=8)
        a4_w4 = evaluate_quantized_wXaX(model, lambda m: eval_recall(m, l4x, device, K=K), w_bits=4, a_bits=4)
        metrics = {
            "acc_1x": round(a1, 2),
            "acc_2x": round(a2, 2),
            "acc_4x": round(a4, 2),
            "acc_4x_q15": round(a4_q15, 2),
            "acc_4x_w8a8": round(a4_w8, 2),
            "acc_4x_w4a4": round(a4_w4, 2),
        }

    # Universal physics audit via exact Cloud reference class (also verifies strict state_dict handoff!)
    ref_m = to_cloud_reference_copy(model, "45k", model_name, vocab_size=vocab_size, num_classes=num_classes, causal=True, pool_mode="seq", device=device)
    pa = run_physics_audit(ref_m, audit_x, K_base=K, K_extra=4)

    rec = make_receipt_v2(
        sprint="sprint1",
        experiment=f"exp6a_{task}",
        env="local_rtx4060" if device.type == "cuda" else "cpu",
        model=model_name,
        seed=seed,
        params_neural=n_params,
        train_seq_len=train_seq_len,
        K_train=K,
        steps=steps,
        wall_clock_s=wall_s,
        tokens_per_sec_train=total_tok / max(1e-6, wall_s),
        peak_vram_mb=peak_vram,
        metrics=metrics,
        physics_audit=pa,
        checkpoint_path=None,
    )
    rfp = os.path.join(out_dir, f"{task}_{model_name}_s{seed}.result_v2.json")
    save_receipt_v2(rec, rfp)
    print(
        f"  [{task:6s} | {model_name:21s} | s={seed:4d}] ({wall_s:5.1f}s) | "
        f"1x={metrics['acc_1x']:5.1f}% 2x={metrics['acc_2x']:5.1f}% 4x={metrics['acc_4x']:5.1f}% | "
        f"W8A8={metrics['acc_4x_w8a8']:5.1f}% W4A4={metrics['acc_4x_w4a4']:5.1f}% | "
        f"S_act={pa['s_act']:.2f} lyap={pa['lyap_lambda']}",
        flush=True,
    )
    return rec


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tasks", nargs="+", default=["s3", "recall"])
    p.add_argument("--models", nargs="+", default=MODELS_6A)
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 137, 2026])
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--out_dir", type=str, default=os.path.join(_REPO_ROOT, "results", "gpu", "exp6a"))
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out_dir, exist_ok=True)
    print(f"=== Sprint 1 Exp 6A Fair Algorithmic Shootout on {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}) ===", flush=True)

    all_recs: List[dict] = []
    t_all = time.perf_counter()
    for task in args.tasks:
        print(f"\n--- TASK: {task.upper()} ---", flush=True)
        for mname in args.models:
            for sd in args.seeds:
                rec = run_one(task, mname, sd, args.steps, args.batch_size, args.lr, args.out_dir, device)
                all_recs.append(rec)

    # Aggregate mean +/- std across seeds
    summary: Dict[str, Dict[str, dict]] = {}
    for task in args.tasks:
        summary[task] = {}
        print(f"\n================ SUMMARY: {task.upper()} (3-seed mean +/- std) ================", flush=True)
        for mname in args.models:
            sub = [r for r in all_recs if r["experiment"] == f"exp6a_{task}" and r["model"] == mname]
            agg = {"params": sub[0]["params_neural"]}
            for mk in ("acc_1x", "acc_2x", "acc_4x", "acc_4x_q15", "acc_4x_w8a8", "acc_4x_w4a4"):
                vals = [r["metrics"][mk] for r in sub]
                agg[mk] = {"mean": round(float(np.mean(vals)), 2), "std": round(float(np.std(vals)), 2)}
            s_acts = [r["physics_audit"]["s_act"] for r in sub]
            lyaps = [r["physics_audit"]["lyap_lambda"] for r in sub if r["physics_audit"]["lyap_lambda"] is not None]
            agg["s_act_mean"] = round(float(np.mean(s_acts)), 3)
            agg["lyap_mean"] = round(float(np.mean(lyaps)), 4) if lyaps else None
            summary[task][mname] = agg
            print(
                f"  {mname:22s} ({agg['params']:6,d}p) | "
                f"1x={agg['acc_1x']['mean']:5.1f}±{agg['acc_1x']['std']:4.1f} | "
                f"2x={agg['acc_2x']['mean']:5.1f}±{agg['acc_2x']['std']:4.1f} | "
                f"4x={agg['acc_4x']['mean']:5.1f}±{agg['acc_4x']['std']:4.1f} | "
                f"W8A8={agg['acc_4x_w8a8']['mean']:5.1f} | W4A4={agg['acc_4x_w4a4']['mean']:5.1f}±{agg['acc_4x_w4a4']['std']:4.1f} | "
                f"S_act={agg['s_act_mean']:.2f}",
                flush=True,
            )

    sum_fp = os.path.join(args.out_dir, "exp6a_summary.json")
    with open(sum_fp, "w", encoding="utf-8") as f:
        json.dump({"elapsed_s": round(time.perf_counter() - t_all, 1), "summary": summary}, f, indent=2)
    print(f"\nSaved Exp 6A summary -> {sum_fp} (total {time.perf_counter()-t_all:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
