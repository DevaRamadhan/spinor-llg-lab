"""
Sprint 1 — Exp 6B: 1.50M Raw Byte-Level LM Shootout on WikiText-103 (RTX 4060).

Decisive Gate-1 falsification test at exact 1.50M neural parameter parity (< 0.09% spread,
using Cloud's `cloud_lab.baselines_spec.SPEC_PRESETS["1p5m"]`):
  - alibi_gpt_stacked      (Pre-RMSNorm + SwiGLU + ALiBi, 4 stacked layers)
  - nope_gpt_stacked       (Pre-RMSNorm + SwiGLU + FlashAttention NoPE, 4 stacked layers)
  - flat_deltanet_stacked  (Modern flat-R^D Gated DeltaNet + RMSNorm, 4 stacked layers)
  - flat_deltanet_looped   (Primary rival: weight-tied K=4 flat-R^D Gated DeltaNet + RMSNorm)
  - su2_ewald              ((S^2)^H Abelian Ewald ablation, K=4)
  - su2_hybrid_overdamped  ((S^2)^H Non-Abelian Gauge + Delta, gamma=0, K=4)
  - su2_hybrid_gated       ((S^2)^H Non-Abelian Gauge + Delta, torque-gated precession, K=4)

For every model:
  1. Trains on 100M raw UTF-8 WikiText-103 train bytes (T_train=256, B=16, steps=3000 -> 12.29M bytes).
  2. Evaluates held-out official WikiText-103 validation split in strict FP32 at
     1x (256 B), 2x (512 B), 4x (1024 B), and 8x (2048 B).
  3. Runs Cloud's exact zero-calibration Q1.15, W8A8, and W4A4 evaluators at 4x (and W4A4 at 1x).
  4. Verifies strict=True state_dict handoff into Cloud's reference class and runs `run_physics_audit`.
  5. Saves compact fp32 checkpoint (.pt, ~6 MB) and validated `result_v2.json` receipt.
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
import torch.nn as nn
import torch.nn.functional as F

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CODE_DIR = os.path.join(_REPO_ROOT, "code")
for p in (_REPO_ROOT, _CODE_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from models import count_params  # noqa: E402
from cloud_lab.receipt_v2 import (  # noqa: E402
    evaluate_quantized_wXaX,
    make_receipt_v2,
    quantize_weights_copy,
    run_physics_audit,
    save_receipt_v2,
)
from gpu_lab.factory import build_gpu_fair_model, to_cloud_reference_copy  # noqa: E402


MODELS_6B = [
    "alibi_gpt_stacked",
    "nope_gpt_stacked",
    "flat_deltanet_stacked",
    "flat_deltanet_looped",
    "su2_ewald",
    "su2_hybrid_overdamped",
    "su2_hybrid_gated",
]


@torch.no_grad()
def eval_byte_bpb(
    model: nn.Module,
    val_bytes: np.ndarray,
    seq_len: int,
    n_seqs: int,
    device: torch.device,
    K: int = 4,
    batch_size: int = 16,
    amp_bf16: bool = False,
) -> tuple[float, float]:
    """Evaluate held-out bits-per-byte (second half of each window) in exact FP32 by default."""
    model.eval()
    stride = max(1, (len(val_bytes) - seq_len - 1) // max(1, n_seqs))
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
    total_eval_tok = 0
    total_proc_tok = 0
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    for i in range(0, len(x_all), batch_size):
        xb = torch.from_numpy(x_all[i : i + batch_size].astype(np.int64)).to(device, non_blocking=True)
        yb = torch.from_numpy(y_all[i : i + batch_size].astype(np.int64)).to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_bf16 and device.type == "cuda"):
            logits = model(xb, K=K)["logits"]
        half = seq_len // 2
        nll = F.cross_entropy(
            logits[:, half:].float().reshape(-1, 256), yb[:, half:].reshape(-1), reduction="sum"
        ).item()
        total_nll += nll
        total_eval_tok += yb[:, half:].numel()
        total_proc_tok += xb.numel()

    if device.type == "cuda":
        torch.cuda.synchronize()
    dt = max(1e-6, time.perf_counter() - t0)
    bpb = (total_nll / max(1, total_eval_tok)) / math.log(2.0)
    return bpb, total_proc_tok / dt


def run_one_model(
    model_name: str,
    train_bytes: np.ndarray,
    val_bytes: np.ndarray,
    scale: str,
    steps: int,
    batch_size: int,
    seq_len: int,
    lr: float,
    seed: int,
    out_dir: str,
    device: torch.device,
) -> dict:
    K = 4
    amp_bf16 = (device.type == "cuda")
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    rng = np.random.default_rng(seed)

    model = build_gpu_fair_model(scale, model_name, vocab_size=256, num_classes=256, causal=True, pool_mode="seq", chunk_size=32).to(device)
    n_params, kb_q15 = count_params(model)
    lam_fp = 0.05 if model_name.startswith("su2_") else 0.0
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)

    print(f"\n=== [Exp 6B | {model_name} | {scale}] params={n_params:,} ({kb_q15:.1f} KB Q1.15) ===", flush=True)
    warmup = max(50, steps // 20)
    max_start = len(train_bytes) - seq_len - 1
    curve = []

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    total_train_tok = 0

    for step in range(1, steps + 1):
        model.train()
        starts = rng.integers(0, max_start, size=batch_size)
        xb_np = np.stack([train_bytes[s : s + seq_len] for s in starts], axis=0)
        yb_np = np.stack([train_bytes[s + 1 : s + seq_len + 1] for s in starts], axis=0)
        xb = torch.from_numpy(xb_np.astype(np.int64)).to(device, non_blocking=True)
        yb = torch.from_numpy(yb_np.astype(np.int64)).to(device, non_blocking=True)

        lr_scale = step / warmup if step < warmup else 0.05 + 0.95 * 0.5 * (
            1.0 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup))
        )
        for g in opt.param_groups:
            g["lr"] = lr * lr_scale

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_bf16):
            out = model(xb, K=K)
            ce = F.cross_entropy(out["logits"].float().reshape(-1, 256), yb.reshape(-1))
            fp_w = lam_fp * min(1.0, max(0.0, (step - int(0.15 * steps)) / max(1, int(0.20 * steps))))
            loss = ce + fp_w * out["rho_term"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        total_train_tok += xb.numel()

        if step % max(500, steps // 6) == 0 or step == steps:
            if device.type == "cuda":
                torch.cuda.synchronize()
            el = time.perf_counter() - t0
            b1_chk, _ = eval_byte_bpb(model, val_bytes, seq_len, 32, device, K=K, batch_size=16, amp_bf16=False)
            curve.append({"step": step, "elapsed_s": round(el, 1), "val_1x_bpb": round(b1_chk, 4)})
            print(
                f"  [{model_name:22s}] step {step:4d}/{steps} ({el:6.1f}s, {total_train_tok/el:8.0f} tok/s) | "
                f"tr={ce.item()/math.log(2):.3f} | val_1x={b1_chk:.4f} | rho={out['rho_term'].item():.4f}",
                flush=True,
            )

    if device.type == "cuda":
        torch.cuda.synchronize()
    wall_s = time.perf_counter() - t0
    peak_vram_mb = (torch.cuda.max_memory_allocated() / (1024.0 ** 2)) if device.type == "cuda" else 0.0

    # Strict FP32 held-out multi-scale extrapolation 1x -> 2x -> 4x -> 8x
    b1, tok_ev1 = eval_byte_bpb(model, val_bytes, seq_len, 64, device, K=K, batch_size=16, amp_bf16=False)
    b2, _ = eval_byte_bpb(model, val_bytes, seq_len * 2, 48, device, K=K, batch_size=8, amp_bf16=False)
    b4, _ = eval_byte_bpb(model, val_bytes, seq_len * 4, 32, device, K=K, batch_size=4, amp_bf16=False)
    b8, _ = eval_byte_bpb(model, val_bytes, seq_len * 8, 16, device, K=K, batch_size=2, amp_bf16=False)

    # Exact Cloud zero-calibration quantization audit at 4x (1024 B) + W4A4 sanity at 1x (256 B)
    b4_q15, _ = eval_byte_bpb(quantize_weights_copy(model, bits=16), val_bytes, seq_len * 4, 32, device, K=K, batch_size=4, amp_bf16=False)
    b4_w8 = evaluate_quantized_wXaX(
        model, lambda m: eval_byte_bpb(m, val_bytes, seq_len * 4, 32, device, K=K, batch_size=4, amp_bf16=False)[0],
        w_bits=8, a_bits=8,
    )
    b4_w4 = evaluate_quantized_wXaX(
        model, lambda m: eval_byte_bpb(m, val_bytes, seq_len * 4, 32, device, K=K, batch_size=4, amp_bf16=False)[0],
        w_bits=4, a_bits=4,
    )
    b1_w4 = evaluate_quantized_wXaX(
        model, lambda m: eval_byte_bpb(m, val_bytes, seq_len, 64, device, K=K, batch_size=16, amp_bf16=False)[0],
        w_bits=4, a_bits=4,
    )

    # Strict Cloud reference handoff verification + universal physics audit (small [4, 64] sample)
    ref_m = to_cloud_reference_copy(model, scale, model_name, vocab_size=256, num_classes=256, causal=True, pool_mode="seq", device=device)
    audit_x = torch.from_numpy(
        np.stack([val_bytes[i * 256 : i * 256 + 64] for i in range(4)], axis=0).astype(np.int64)
    ).to(device)
    pa = run_physics_audit(ref_m, audit_x, K_base=K, K_extra=4)
    del ref_m

    # Save compact fp32 checkpoint (~6 MB) for Cloud Gemini SVD / probe diagnostics
    ckpt_name = f"{model_name}_{scale}_s{seed}.pt"
    ckpt_abs = os.path.join(out_dir, ckpt_name)
    torch.save(
        {
            "scale": scale,
            "model": model_name,
            "seed": seed,
            "K": K,
            "train_seq_len": seq_len,
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        },
        ckpt_abs,
    )

    metrics = {
        "bpb_1x": round(b1, 4),
        "bpb_2x": round(b2, 4),
        "bpb_4x": round(b4, 4),
        "bpb_8x": round(b8, 4),
        "bpb_4x_q15": round(b4_q15, 4),
        "bpb_4x_w8a8": round(b4_w8, 4),
        "bpb_4x_w4a4": round(b4_w4, 4),
        "bpb_1x_w4a4": round(b1_w4, 4),
        "delta_4x_w4a4": round(b4_w4 - b4, 4),
    }

    rec = make_receipt_v2(
        sprint="sprint1",
        experiment="exp6b_wikitext103_byte_lm",
        env="local_rtx4060" if device.type == "cuda" else "cpu",
        model=model_name,
        seed=seed,
        params_neural=n_params,
        train_seq_len=seq_len,
        K_train=K,
        steps=steps,
        wall_clock_s=wall_s,
        tokens_per_sec_train=total_train_tok / max(1e-6, wall_s),
        tokens_per_sec_eval=tok_ev1,
        peak_vram_mb=peak_vram_mb,
        metrics=metrics,
        physics_audit=pa,
        checkpoint_path=os.path.relpath(ckpt_abs, _REPO_ROOT).replace("\\", "/"),
        extra={"scale": scale, "batch_size": batch_size, "lr": lr, "curve": curve},
    )
    rfp = os.path.join(out_dir, f"{model_name}_{scale}_s{seed}.result_v2.json")
    save_receipt_v2(rec, rfp)
    print(
        f"  DONE [{model_name:22s}] 1x={b1:.4f} 2x={b2:.4f} 4x={b4:.4f} 8x={b8:.4f} | "
        f"Q1.15={b4_q15:.4f} W8A8={b4_w8:.4f} W4A4={b4_w4:.4f} (dW4={b4_w4-b4:+.4f}) | "
        f"S_act={pa['s_act']:.2f} lyap={pa['lyap_lambda']} | {total_train_tok/wall_s:.0f} tok/s",
        flush=True,
    )
    return rec


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=MODELS_6B)
    p.add_argument("--scale", type=str, default="1p5m", choices=["160k", "1p5m", "3m"])
    p.add_argument("--train_bin", type=str, default=os.path.join(_REPO_ROOT, "data", "wikitext103", "train_100m.bin"))
    p.add_argument("--val_bin", type=str, default=os.path.join(_REPO_ROOT, "data", "wikitext103", "val.bin"))
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--seq_len", type=int, default=256)
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out_dir", type=str, default=os.path.join(_REPO_ROOT, "results", "gpu", "exp6b"))
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out_dir, exist_ok=True)
    train_bytes = np.fromfile(args.train_bin, dtype=np.uint8)
    val_bytes = np.fromfile(args.val_bin, dtype=np.uint8)
    print(
        f"=== Sprint 1 Exp 6B ({args.scale}) on {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}) ===\n"
        f"    train={len(train_bytes):,} B | val={len(val_bytes):,} B | steps={args.steps} x B={args.batch_size} x T={args.seq_len} = {args.steps*args.batch_size*args.seq_len:,} B/model",
        flush=True,
    )

    recs: List[dict] = []
    t_all = time.perf_counter()
    for mname in args.models:
        rec = run_one_model(
            mname, train_bytes, val_bytes, args.scale, args.steps, args.batch_size,
            args.seq_len, args.lr, args.seed, args.out_dir, device,
        )
        recs.append(rec)

    print("\n================ EXP 6B SUMMARY (WikiText-103 Raw Bytes, 1.50M Params) ================", flush=True)
    for r in recs:
        m = r["metrics"]
        pa = r["physics_audit"]
        print(
            f"  {r['model']:22s} ({r['params_neural']:9,d}p) | "
            f"1x={m['bpb_1x']:.4f} 2x={m['bpb_2x']:.4f} 4x={m['bpb_4x']:.4f} 8x={m['bpb_8x']:.4f} | "
            f"W8A8={m['bpb_4x_w8a8']:.4f} W4A4={m['bpb_4x_w4a4']:.4f} ({m['delta_4x_w4a4']:+.4f}) | "
            f"S_act={pa['s_act']:.2f} | {r['tokens_per_sec_train']:8.0f} tok/s",
            flush=True,
        )

    sum_fp = os.path.join(args.out_dir, f"exp6b_{args.scale}_s{args.seed}_summary.json")
    with open(sum_fp, "w", encoding="utf-8") as f:
        json.dump({"elapsed_s": round(time.perf_counter() - t_all, 1), "runs": recs}, f, indent=2)
    print(f"\nSaved Exp 6B summary -> {sum_fp} (total {time.perf_counter()-t_all:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
