"""
GPU-Native Byte-Level Language Modeling Harness (result_v2.json compliant).

Supports:
  - CUDA execution with optional bf16 mixed precision (exact fp32 Cayley/quaternion geometry)
  - Optional torch.compile
  - Fair rivals: su2_hybrid, su2_ewald, flat_deltanet, gpt_alibi, gpt_nope, gpt_rope
  - Zero-calibration quantization audit: Q1.15 (16-bit), W8A8 (8-bit), W4A4 (4-bit)
  - Standardized result_v2.json receipt + compact .pt checkpoint handoff for Cloud Gemini
"""

from __future__ import annotations
import argparse
import copy
import json
import math
import os
import sys
import time
from typing import Dict, Optional
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from gpu_lab.models_gpu import (  # noqa: E402
    FlatGatedDeltaNetGPU,
    LoopedTransformerGPU,
    SpinorLLGGPU,
    count_params,
)


def _sym_fake_quant(t: torch.Tensor, bits: int) -> torch.Tensor:
    qmax = (1 << (bits - 1)) - 1
    amax = t.abs().amax().clamp_min(1e-8)
    scale = amax / qmax
    return torch.clamp(torch.round(t / scale), -qmax, qmax) * scale


def quantize_model_copy(model: nn.Module, w_bits: int = 8, a_bits: Optional[int] = None) -> nn.Module:
    """Zero-calibration per-tensor symmetric quantization (Q1.15 weights, or true W8A8 / W4A4).

    When `a_bits` is set, registers forward pre-hooks on all Linear & Conv1d layers to symmetrically
    fake-quantize input activations per-tensor, directly exposing outlier/crest-factor fragility.
    """
    qmodel = copy.deepcopy(model)
    with torch.no_grad():
        for p in qmodel.parameters():
            if p.ndim >= 2:
                p.data.copy_(_sym_fake_quant(p.data, w_bits))
    if a_bits is not None:
        def _act_hook(_mod, inputs):
            x = inputs[0]
            if isinstance(x, torch.Tensor) and x.is_floating_point():
                return (_sym_fake_quant(x.float(), a_bits).to(x.dtype),) + inputs[1:]
            return inputs
        for mod in qmodel.modules():
            if isinstance(mod, (nn.Linear, nn.Conv1d)):
                mod.register_forward_pre_hook(_act_hook)
    return qmodel


def build_lm_model(
    model_name: str,
    scale: str = "1m",
    K: int = 4,
    chunk_size: int = 32,
) -> nn.Module:
    """Construct parameter-matched raw byte-level LM (vocab=256)."""
    if scale == "160k":
        # Exact ~160K params across all architectures (<0.4% spread)
        cfg = {
            "su2_n_heads": 32, "su2_d_ff_hybrid": 118, "su2_d_ff_ewald": 165, "su2_dk": 8,
            "tf_d": 96, "tf_h": 4, "tf_ff": 256,
            "dn_d": 96, "dn_h": 6, "dn_ff": 216,
        }
    elif scale == "1m":
        # Exact ~1.10M params across all architectures (<0.3% spread, Tensor-Core friendly)
        cfg = {
            "su2_n_heads": 96, "su2_d_ff_hybrid": 256, "su2_d_ff_ewald": 468, "su2_dk": 16,
            "tf_d": 288, "tf_h": 6, "tf_ff": 720,
            "dn_d": 256, "dn_h": 8, "dn_ff": 824,
        }
    elif scale == "3m":
        # Exact ~3.05M params across all architectures (<0.2% spread, Tensor-Core friendly)
        cfg = {
            "su2_n_heads": 160, "su2_d_ff_hybrid": 496, "su2_d_ff_ewald": 848, "su2_dk": 16,
            "tf_d": 480, "tf_h": 8, "tf_ff": 1312,
            "dn_d": 448, "dn_h": 8, "dn_ff": 1344,
        }
    else:
        raise ValueError(f"Unknown scale preset: {scale}")

    if model_name == "su2_hybrid":
        return SpinorLLGGPU(
            256, 256, n_heads=cfg["su2_n_heads"], d_ff=cfg["su2_d_ff_hybrid"], K=K,
            use_precession=True, torque_gated=True, glial_type="hybrid", causal=True,
            pool_mode="seq", d_k_delta=cfg["su2_dk"], chunk_size=chunk_size,
        )
    elif model_name == "su2_hybrid_overdamped":
        return SpinorLLGGPU(
            256, 256, n_heads=cfg["su2_n_heads"], d_ff=cfg["su2_d_ff_hybrid"], K=K,
            use_precession=False, torque_gated=False, glial_type="hybrid", causal=True,
            pool_mode="seq", d_k_delta=cfg["su2_dk"], chunk_size=chunk_size,
        )
    elif model_name == "su2_ewald":
        return SpinorLLGGPU(
            256, 256, n_heads=cfg["su2_n_heads"], d_ff=cfg["su2_d_ff_ewald"], K=K,
            use_precession=False, glial_type="ewald", causal=True, pool_mode="seq",
        )
    elif model_name == "flat_deltanet":
        return FlatGatedDeltaNetGPU(
            256, 256, d_model=cfg["dn_d"], n_heads=cfg["dn_h"], d_ff=cfg["dn_ff"],
            K=K, n_layers=1, pool_mode="seq", chunk_size=chunk_size,
        )
    elif model_name in ("gpt_alibi", "gpt_nope", "gpt_rope"):
        pm = model_name.split("_")[1]
        return LoopedTransformerGPU(
            256, 256, d_model=cfg["tf_d"], n_heads=cfg["tf_h"], d_ff=cfg["tf_ff"],
            K=K, causal=True, pool_mode="seq", pos_mode=pm,
        )
    else:
        raise ValueError(f"Unknown model: {model_name}")


@torch.no_grad()
def eval_byte_bpb(
    model: nn.Module,
    val_bytes: np.ndarray,
    seq_len: int,
    n_seqs: int,
    device: torch.device,
    amp_bf16: bool = True,
    K: int = 4,
    batch_size: int = 16,
) -> tuple[float, float]:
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
        nll = F.cross_entropy(logits[:, half:].float().reshape(-1, 256), yb[:, half:].reshape(-1), reduction="sum").item()
        total_nll += nll
        total_eval_tok += yb[:, half:].numel()
        total_proc_tok += xb.numel()

    if device.type == "cuda":
        torch.cuda.synchronize()
    dt = max(1e-6, time.perf_counter() - t0)
    bpb = (total_nll / max(1, total_eval_tok)) / math.log(2.0)
    tok_s = total_proc_tok / dt
    return bpb, tok_s


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=str, required=True,
                   choices=["su2_hybrid", "su2_hybrid_overdamped", "su2_ewald", "flat_deltanet", "gpt_alibi", "gpt_nope", "gpt_rope"])
    p.add_argument("--scale", type=str, default="1m", choices=["160k", "1m", "3m"])
    p.add_argument("--data_path", type=str, required=True)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--seq_len", type=int, default=256)
    p.add_argument("--K", type=int, default=4)
    p.add_argument("--chunk_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--lambda_fp", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no_bf16", action="store_true")
    p.add_argument("--sprint", type=str, default="sprint1")
    p.add_argument("--experiment", type=str, default="exp6b_byte_lm")
    p.add_argument("--out_dir", type=str, default=os.path.join(_REPO_ROOT, "results", "gpu", "exp6b"))
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_bf16 = (not args.no_bf16) and (device.type == "cuda")
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
        torch.cuda.reset_peak_memory_stats()
    rng = np.random.default_rng(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    raw = np.fromfile(args.data_path, dtype=np.uint8)
    split = int(0.9 * len(raw))
    train_bytes, val_bytes = raw[:split], raw[split:]

    model = build_lm_model(args.model, scale=args.scale, K=args.K, chunk_size=args.chunk_size).to(device)
    n_params, kb_q15 = count_params(model)
    lam_fp = args.lambda_fp if args.model.startswith("su2_") else 0.0
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)

    print(f"[{args.model} | {args.scale}] device={device} bf16={amp_bf16} params={n_params:,} ({kb_q15:.1f} KB Q1.15)", flush=True)
    warmup = max(50, args.steps // 15)
    max_start = len(train_bytes) - args.seq_len - 1
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    total_train_tok = 0

    for step in range(1, args.steps + 1):
        model.train()
        starts = rng.integers(0, max_start, size=args.batch_size)
        xb_np = np.stack([train_bytes[s : s + args.seq_len] for s in starts], axis=0)
        yb_np = np.stack([train_bytes[s + 1 : s + args.seq_len + 1] for s in starts], axis=0)
        xb = torch.from_numpy(xb_np.astype(np.int64)).to(device, non_blocking=True)
        yb = torch.from_numpy(yb_np.astype(np.int64)).to(device, non_blocking=True)

        lr_scale = step / warmup if step < warmup else 0.05 + 0.95 * 0.5 * (
            1.0 + math.cos(math.pi * (step - warmup) / max(1, args.steps - warmup))
        )
        for g in opt.param_groups:
            g["lr"] = args.lr * lr_scale

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_bf16):
            out = model(xb, K=args.K)
            ce = F.cross_entropy(out["logits"].float().reshape(-1, 256), yb.reshape(-1))
            fp_w = lam_fp * min(1.0, max(0.0, (step - int(0.15 * args.steps)) / max(1, int(0.2 * args.steps))))
            loss = ce + fp_w * out["rho_term"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        total_train_tok += xb.numel()

        if step % max(100, args.steps // 5) == 0 or step == args.steps:
            if device.type == "cuda":
                torch.cuda.synchronize()
            el = time.perf_counter() - t0
            b1, _ = eval_byte_bpb(model, val_bytes, args.seq_len, 32, device, amp_bf16, K=args.K)
            print(
                f"[{args.model:22s}] step {step:4d}/{args.steps} ({el:6.1f}s, {total_train_tok/el:8.0f} tok/s) | "
                f"tr_bpb={ce.item()/math.log(2):.3f} | val_1x={b1:.3f} | rho={out['rho_term'].item():.4f}",
                flush=True,
            )

    if device.type == "cuda":
        torch.cuda.synchronize()
    wall_s = time.perf_counter() - t0
    peak_vram_mb = (torch.cuda.max_memory_allocated() / (1024.0 ** 2)) if device.type == "cuda" else 0.0

    # Multi-scale extrapolation 1x -> 2x -> 4x -> 8x
    b1, tok_ev1 = eval_byte_bpb(model, val_bytes, args.seq_len, 64, device, amp_bf16, K=args.K, batch_size=16)
    b2, _ = eval_byte_bpb(model, val_bytes, args.seq_len * 2, 48, device, amp_bf16, K=args.K, batch_size=8)
    b4, _ = eval_byte_bpb(model, val_bytes, args.seq_len * 4, 32, device, amp_bf16, K=args.K, batch_size=4)
    b8, _ = eval_byte_bpb(model, val_bytes, args.seq_len * 8, 16, device, amp_bf16, K=args.K, batch_size=2)

    # Zero-calibration quantization at 4x context: Q1.15 (16-bit weights), true W8A8, true W4A4
    b4_q15, _ = eval_byte_bpb(quantize_model_copy(model, w_bits=16, a_bits=None), val_bytes, args.seq_len * 4, 32, device, amp_bf16, K=args.K, batch_size=4)
    b4_w8, _ = eval_byte_bpb(quantize_model_copy(model, w_bits=8, a_bits=8), val_bytes, args.seq_len * 4, 32, device, amp_bf16, K=args.K, batch_size=4)
    b4_w4, _ = eval_byte_bpb(quantize_model_copy(model, w_bits=4, a_bits=4), val_bytes, args.seq_len * 4, 32, device, amp_bf16, K=args.K, batch_size=4)

    ckpt_name = f"{args.model}_{args.scale}_s{args.seed}.pt"
    ckpt_abs = os.path.join(args.out_dir, ckpt_name)
    torch.save({"model": args.model, "scale": args.scale, "K": args.K, "state_dict": model.state_dict()}, ckpt_abs)

    receipt = {
        "schema_version": "2.0",
        "sprint": args.sprint,
        "experiment": args.experiment,
        "env": "local_rtx4060" if device.type == "cuda" else "cpu",
        "model": args.model,
        "seed": args.seed,
        "params_neural": n_params,
        "params_q15_kb": round(kb_q15, 2),
        "external_ram_mb": 0.0,
        "train_seq_len": args.seq_len,
        "K_train": args.K,
        "steps": args.steps,
        "wall_clock_s": round(wall_s, 2),
        "tokens_per_sec_train": round(total_train_tok / max(1e-6, wall_s), 1),
        "tokens_per_sec_eval": round(tok_ev1, 1),
        "peak_vram_mb": round(peak_vram_mb, 2),
        "metrics": {
            "bpb_1x": round(b1, 4),
            "bpb_2x": round(b2, 4),
            "bpb_4x": round(b4, 4),
            "bpb_8x": round(b8, 4),
            "bpb_4x_q15": round(b4_q15, 4),
            "bpb_4x_w8a8": round(b4_w8, 4),
            "bpb_4x_w4a4": round(b4_w4, 4),
        },
        "physics_audit": {
            "lyap_lambda": None,
            "kick_recovery_pct": None,
            "s_act": None,
            "probe_r2": None,
        },
        "checkpoint_path": os.path.relpath(ckpt_abs, _REPO_ROOT).replace("\\", "/"),
    }
    json_abs = os.path.join(args.out_dir, f"{args.model}_{args.scale}_s{args.seed}_result_v2.json")
    with open(json_abs, "w", encoding="utf-8") as f:
        json.dump(receipt, f, indent=2)
    print(f"Saved receipt -> {json_abs}", flush=True)


if __name__ == "__main__":
    main()
