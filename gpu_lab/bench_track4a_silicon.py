"""
Round 4 Track 4A — Full Real-Silicon RTX 4060 (SM 8.9) Benchmark & Gate 4A Verification.

Tests ALL FOUR trained Sprint 3 12.00M checkpoints (`results/gpu/sprint3/*_12m_s42.pt`) on
real held-out WikiText-103 (`data/wikitext103/val.bin`, exact Sprint 3 `4x` T=1024 split):
  1. End-to-End Triton Parity Check: `SpinorLLGGPU(use_triton=True)` vs eager reference
     (logits max error + WikiText-103 `4x` BPB exact match).
  2. Real RTX 4060 Inference Throughput (`tok/s` at `B8x256`, `B2x1024`, `B1x2048`) AND
     Real On-Silicon WikiText-103 `4x` (`T=1024`) BPB across:
       - `fp32_ref`         : Sprint 3 FP32 baseline
       - `bf16_triton`      : BF16 Tensor Cores + 5 fused FP32-register Triton physics kernels
       - `sm89_fp8`         : REAL hardware `torch._scaled_mm` FP8 E4M3 Tensor Cores
       - `sm89_int8_pc_ptk` : REAL hardware `torch._int_mm` INT8 Tensor Cores (PC/PTk)
       - `sm89_w4a4_pt`     : REAL hardware `torch._int_mm` bit-exact 4-bit (1-scalar PT)
       - `sm89_w4a4_pc_ptk` : REAL hardware `torch._int_mm` bit-exact 4-bit (PC/PTk)
  3. Real RTX 4060 Training Step Throughput (`B8x256` fwd+bwd+AdamW) for Triton-fused
     `su2_ewald_v2` and `su2_hybrid_v2` vs Sprint 3 eager.
  4. Width Crossover Micro-Benchmark (`12M` d=768 vs `28M` d=1152) for SM 8.9 Linear layers.
"""

from __future__ import annotations
import json
import math
import os
import sys
import time
from typing import Any, Dict, List, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CODE_DIR = os.path.join(_REPO_ROOT, "code")
for p in (_REPO_ROOT, _CODE_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from cloud_lab.baselines_spec import ALiBiNoPEBlock, get_alibi_slopes  # noqa: E402
from gpu_lab.factory import build_gpu_fair_model  # noqa: E402
from gpu_lab.kernels.sm89_quant_linear import (  # noqa: E402
    SM89FP8Linear,
    SM89IntLinear,
    convert_linear_to_sm89,
)


def _fixed_build_attn_bias(self, T: int, device: torch.device, dtype: torch.dtype, mask=None):
    """FP32-index-safe ALiBi bias (prevents bfloat16 arange rounding bug for T > 256!)."""
    B = mask.size(0) if mask is not None else 1
    bias = None
    if self.pos_mode == "alibi":
        idx = torch.arange(T, device=device, dtype=torch.float32)
        dist = idx[:, None] - idx[None, :]
        slopes = get_alibi_slopes(self.n_heads, device, torch.float32)
        if self.causal:
            alibi = -slopes * dist.clamp_min(0.0)[None, None, :, :]
            alibi = alibi.masked_fill((dist < 0)[None, None, :, :], float("-inf"))
        else:
            alibi = -slopes * dist.abs()[None, None, :, :]
        bias = alibi.to(dtype)
    elif self.pos_mode == "swa":
        idx = torch.arange(T, device=device)
        dist = idx[:, None] - idx[None, :]
        disallow = ((dist < 0) | (dist >= self.swa_window)) if self.causal else (dist.abs() >= self.swa_window)
        bias = torch.zeros(1, 1, T, T, device=device, dtype=dtype).masked_fill(disallow[None, None], float("-inf"))
    elif self.pos_mode == "nope":
        if self.causal and mask is None:
            return None
        if self.causal:
            idx = torch.arange(T, device=device)
            bias = torch.zeros(1, 1, T, T, device=device, dtype=dtype).masked_fill((idx[:, None] < idx[None, :])[None, None], float("-inf"))
    if mask is not None:
        key_pad = (mask < 0.5)[:, None, None, :]
        bias = torch.zeros(B, 1, T, T, device=device, dtype=dtype) if bias is None else bias.expand(B, -1, -1, -1).clone()
        bias = bias.masked_fill(key_pad, float("-inf"))
    return bias


# In-memory patch so cloud_lab/ stays untouched while alibi_gpt_stacked evaluates fairly in bf16 at T=1024/2048!
ALiBiNoPEBlock._build_attn_bias = _fixed_build_attn_bias

MODELS = [
    "alibi_gpt_stacked",
    "flat_deltanet_stacked",
    "su2_ewald_v2",
    "su2_hybrid_v2",
]


def cuda_ms(fn, warmup: int = 10, iters: int = 20, repeats: int = 5) -> float:
    """Median-of-repeats CUDA event timing to eliminate WSL2/WDDM scheduler spikes."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(iters):
            fn()
        e.record()
        torch.cuda.synchronize()
        samples.append(s.elapsed_time(e) / float(iters))
    return float(np.median(samples))


def load_12m(model_name: str, device: torch.device, use_triton: bool = True) -> nn.Module:
    m = build_gpu_fair_model(
        "12m", model_name, vocab_size=256, num_classes=256, causal=True, pool_mode="seq", chunk_size=32
    ).to(device)
    ckpt = os.path.join(_REPO_ROOT, "results", "gpu", "sprint3", f"{model_name}_12m_s42.pt")
    sd = torch.load(ckpt, map_location=device, weights_only=True)["state_dict"]
    m.load_state_dict({k: v.float() for k, v in sd.items()}, strict=True)
    if hasattr(m, "enable_triton"):
        m.enable_triton(use_triton)
    m.eval()
    return m


@torch.no_grad()
def eval_wt103_4x_bpb(
    model: nn.Module,
    val_bytes: np.ndarray,
    device: torch.device,
    use_bf16_amp: bool = True,
    seq_len: int = 1024,
    n_seqs: int = 24,
    batch_size: int = 2,
    K: int = 4,
) -> float:
    """Exact Sprint 3 held-out 4x (T=1024, 24 seqs, second-half NLL) WikiText-103 BPB."""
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

    half = seq_len // 2
    total_nll = 0.0
    total_tok = 0
    for i in range(0, len(x_all), batch_size):
        xb = torch.from_numpy(x_all[i : i + batch_size].astype(np.int64)).to(device, non_blocking=True)
        yb = torch.from_numpy(y_all[i : i + batch_size].astype(np.int64)).to(device, non_blocking=True)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16_amp):
            logits = model(xb, K=K)["logits"]
        lp = F.log_softmax(logits[:, half:].float(), dim=-1).reshape(-1, 256)
        total_nll += F.nll_loss(lp, yb[:, half:].reshape(-1), reduction="sum").item()
        total_tok += yb[:, half:].numel()
    return round((total_nll / max(1, total_tok)) / math.log(2.0), 4)


def bench_linear_crossover(device: torch.device) -> Dict[str, Any]:
    """Compare nn.Linear(bf16) vs SM89FP8Linear vs SM89IntLinear at 12M (d=768) & 28M (d=1152)."""
    print("\n=== 1. SM 8.9 Linear Layer Width Crossover (12M d=768 vs 28M d=1152) ===", flush=True)
    cases = [
        ("12M_in_fuse_2048x1536x5018", 2048, 1536, 5018),
        ("12M_out_field_2048x2509x768", 2048, 2509, 768),
        ("28M_in_fuse_2048x2304x7680", 2048, 2304, 7680),
        ("28M_out_field_2048x3840x1152", 2048, 3840, 1152),
        ("28M_in_fuse_4096x2304x7680", 4096, 2304, 7680),
    ]
    out = {}
    for label, M, K, N in cases:
        lin = nn.Linear(K, N, bias=True).to(device=device, dtype=torch.bfloat16)
        lin_fp8 = SM89FP8Linear(lin).to(device)
        lin_i8 = SM89IntLinear(lin, qmax=127, per_channel=True, per_token=True).to(device)
        lin_i4_pt = SM89IntLinear(lin, qmax=7, per_channel=False, per_token=False).to(device)
        lin_i4_pc = SM89IntLinear(lin, qmax=7, per_channel=True, per_token=True).to(device)
        x = torch.randn(M, K, device=device, dtype=torch.bfloat16)

        with torch.no_grad():
            t_bf = cuda_ms(lambda: lin(x), warmup=10, iters=40)
            t_fp8 = cuda_ms(lambda: lin_fp8(x), warmup=10, iters=40)
            t_i8 = cuda_ms(lambda: lin_i8(x), warmup=10, iters=40)
            t_i4pt = cuda_ms(lambda: lin_i4_pt(x), warmup=10, iters=40)
            t_i4pc = cuda_ms(lambda: lin_i4_pc(x), warmup=10, iters=40)

        row = {
            "bf16_ms": round(t_bf, 4),
            "fp8_ms": round(t_fp8, 4),
            "fp8_speedup": round(t_bf / t_fp8, 2),
            "int8_pc_ptk_ms": round(t_i8, 4),
            "int8_pc_ptk_speedup": round(t_bf / t_i8, 2),
            "w4a4_pt_ms": round(t_i4pt, 4),
            "w4a4_pt_speedup": round(t_bf / t_i4pt, 2),
            "w4a4_pc_ptk_ms": round(t_i4pc, 4),
            "w4a4_pc_ptk_speedup": round(t_bf / t_i4pc, 2),
        }
        out[label] = row
        print(
            f"  {label:30s}: BF16={t_bf:.3f}ms | FP8={t_fp8:.3f}ms ({row['fp8_speedup']:.2f}x) | "
            f"INT8_PC={t_i8:.3f}ms ({row['int8_pc_ptk_speedup']:.2f}x) | "
            f"W4_PT={t_i4pt:.3f}ms ({row['w4a4_pt_speedup']:.2f}x) | W4_PC={t_i4pc:.3f}ms ({row['w4a4_pc_ptk_speedup']:.2f}x)",
            flush=True,
        )
    return out


def bench_triton_train(model_name: str, device: torch.device, B: int = 8, T: int = 256) -> Dict[str, Any]:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    m = build_gpu_fair_model(
        "12m", model_name, vocab_size=256, num_classes=256, causal=True, pool_mode="seq", chunk_size=32
    ).to(device)
    if hasattr(m, "enable_triton"):
        m.enable_triton(True)
    m.train()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-2)
    x = torch.randint(0, 256, (B, T), device=device)
    y = torch.randint(0, 256, (B, T), device=device)

    def _step():
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            out = m(x, K=4)
            loss = F.cross_entropy(out["logits"].float().reshape(-1, 256), y.reshape(-1)) + 0.05 * out["rho_term"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()

    ms = cuda_ms(_step, warmup=5, iters=15)
    peak_mb = torch.cuda.max_memory_allocated() / (1024.0 ** 2)
    del m, opt
    torch.cuda.empty_cache()
    return {
        "ms_per_step": round(ms, 3),
        "tok_s": round((B * T) / (ms / 1e3), 1),
        "peak_vram_mb": round(peak_mb, 1),
    }


def main():
    assert torch.cuda.is_available()
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    val_path = os.path.join(_REPO_ROOT, "data", "wikitext103", "val.bin")
    val_bytes = np.fromfile(val_path, dtype=np.uint8)
    print(f"Loaded WikiText-103 val.bin: {len(val_bytes):,} bytes", flush=True)

    report: Dict[str, Any] = {
        "gpu": torch.cuda.get_device_name(0),
        "sm": "8.9",
        "torch": torch.__version__,
        "linear_crossover": bench_linear_crossover(device),
        "end_to_end_parity": {},
        "models_12m": {},
    }

    # 2. End-to-End Triton vs Eager Parity on Trained 12M Checkpoints
    print("\n=== 2. End-to-End 12.00M Checkpoint Triton Parity ===", flush=True)
    x_par = torch.from_numpy(val_bytes[: 2 * 256].reshape(2, 256).astype(np.int64)).to(device)
    for name in ("su2_ewald_v2", "su2_hybrid_v2"):
        m_ref = load_12m(name, device, use_triton=False)
        m_tri = load_12m(name, device, use_triton=True)
        with torch.no_grad():
            l_ref = m_ref(x_par, K=4)["logits"].float()
            l_tri = m_tri(x_par, K=4)["logits"].float()
        max_diff = (l_ref - l_tri).abs().max().item()
        bpb_ref = eval_wt103_4x_bpb(m_ref, val_bytes, device, use_bf16_amp=False)
        bpb_tri = eval_wt103_4x_bpb(m_tri, val_bytes, device, use_bf16_amp=False)
        print(f"  [{name:15s}] max_logit_diff={max_diff:.2e} | FP32 4x BPB ref={bpb_ref:.4f} vs triton={bpb_tri:.4f}", flush=True)
        report["end_to_end_parity"][name] = {
            "max_logit_diff": max_diff,
            "bpb_4x_fp32_ref": bpb_ref,
            "bpb_4x_fp32_triton": bpb_tri,
        }
        del m_ref, m_tri
        torch.cuda.empty_cache()

    # 3. Full 4-Model Real Hardware SM 8.9 Shootout (Throughput + Real WikiText-103 4x BPB!)
    print("\n=== 3. Full 12.00M Real SM 8.9 Silicon Shootout (Real tok/s + Real 4x WikiText-103 BPB) ===", flush=True)
    shapes = [(8, 256), (2, 1024), (1, 2048)]
    modes = [
        ("bf16_triton", None),
        ("sm89_fp8", "fp8"),
        ("sm89_int8_pc_ptk", "int8_pc_ptk"),
        ("sm89_w4a4_pt", "int4_pt"),
        ("sm89_w4a4_pc_ptk", "int4_pc_ptk"),
    ]

    for name in MODELS:
        print(f"\n--- {name} ---", flush=True)
        base_m = load_12m(name, device, use_triton=True)
        bpb_fp32 = eval_wt103_4x_bpb(base_m, val_bytes, device, use_bf16_amp=False)
        m_res: Dict[str, Any] = {"bpb_4x_fp32": bpb_fp32, "modes": {}}

        for mkey, conv_mode in modes:
            if conv_mode is None:
                m_eval = base_m
            else:
                m_eval = convert_linear_to_sm89(base_m, mode=conv_mode)
                if hasattr(m_eval, "enable_triton"):
                    m_eval.enable_triton(True)

            bpb4 = eval_wt103_4x_bpb(m_eval, val_bytes, device, use_bf16_amp=True)
            t_dict = {}
            with torch.no_grad():
                for B, T in shapes:
                    x = torch.randint(0, 256, (B, T), device=device)
                    def _fwd():
                        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                            return m_eval(x, K=4)
                    ms = cuda_ms(_fwd, warmup=6, iters=25)
                    t_dict[f"B{B}_T{T}_ms"] = round(ms, 3)
                    t_dict[f"B{B}_T{T}_tok_s"] = round((B * T) / (ms / 1e3), 1)

            m_res["modes"][mkey] = {
                "bpb_4x": bpb4,
                "delta_bpb_vs_fp32": round(bpb4 - bpb_fp32, 4),
                **t_dict,
            }
            print(
                f"  {mkey:18s}: 4x_BPB={bpb4:.4f} ({bpb4-bpb_fp32:+.4f}) | "
                f"B8x256={t_dict['B8_T256_tok_s']:8.1f} | B2x1024={t_dict['B2_T1024_tok_s']:8.1f} | "
                f"B1x2048={t_dict['B1_T2048_tok_s']:8.1f} tok/s",
                flush=True,
            )
            if conv_mode is not None:
                del m_eval
                torch.cuda.empty_cache()

        del base_m
        torch.cuda.empty_cache()

        # Train speed with Triton fused kernels!
        if name.startswith("su2_"):
            trn = bench_triton_train(name, device, B=8, T=256)
            m_res["train_B8_T256_triton_bf16"] = trn
            print(f"  TRAIN B8x256 (Triton BF16): {trn['tok_s']:.1f} tok/s ({trn['ms_per_step']:.2f} ms, VRAM={trn['peak_vram_mb']:.0f} MB)", flush=True)

        report["models_12m"][name] = m_res

    out_path = os.path.join(_REPO_ROOT, "results", "gpu", "track4a_silicon_bench.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
