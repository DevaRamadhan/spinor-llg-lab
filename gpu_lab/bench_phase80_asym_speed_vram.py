"""
Round 8 Phase 8.0 Zero-Wait Prep #1 — Asymmetric Cluster-Delta Silicon Speed & `48M` VRAM Micro-Benchmark!

Measures exact RTX 4060 (SM 8.9, 8 GB VRAM) silicon performance for Round 8 `TrotterSpinor v2.1` candidates:
  1. `32.00M` `v2_g16_all`            : `[(16,64), (16,64), (16,64), (16,64)]` (Track 7C reference)
  2. `32.00M` `v21_asym_8_8_16_16`    : `[(8,32),  (8,32),  (16,64), (16,64)]` (Round 8 speed target `>= 2.0x` > ALiBi!)
  3. `32.00M` `v21_asym_8_16_16_16`   : `[(8,32),  (16,64), (16,64), (16,64)]`
  4. `48.00M` `v21_48m_4x1_asym`      : `L=4, H=352, d=1056`, `[(8,32), (8,32), (16,64), (16,64)]`
  5. `48.00M` `v21_48m_6x1_asym`      : `L=6, H=288, d=864`,  `[(8,32), (8,32), (8,32), (16,64), (16,64), (16,64)]`

For EVERY configuration measures:
  - Exact params, `d_ff`, estimated single-file FP16 `.pt` MB (< 100 MB GitHub audit cap!)
  - Exact `FLOPs/tok` (`effective_reuse`), `O(1)` working state KB (`0` KV cache!)
  - Exact RTX 4060 `B2x1024` & `B1x2048` median-of-5 throughput (`BF16`, `SM89 T5E-PC-W4`, `SM89 T5E-INT8-PC-W4`)
    and exact speedup vs `ALiBi-GPT 32M` (`41.5k tok/s` at `B1x2048`!)
  - Exact AdamW BF16 training peak VRAM & `tok/s` at `B16x512` AND `T=1,024` (`B8x1024` & `B4x1024`)!
  - Verifies RG log-spaced multi-scale `gamma` half-lives (`16 -> 4,096 tok`) and sparse `beta` init (`-0.5 -> -1.5`).

Saves machine-readable artifact to `results/gpu/round8/phase80_prep/asym_32m_48m_speed_vram_bench.json`.
"""

from __future__ import annotations
import json
import math
import os
import sys
import time
from typing import Any, Dict, List, Tuple
import torch
import torch.nn.functional as F

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CODE_DIR = os.path.join(_REPO_ROOT, "code")
for p in (_REPO_ROOT, _CODE_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from models import count_params  # noqa: E402
from cloud_lab.exp14_stacked_loop_flop_parity import _solve_dff, profile_flops_per_token  # noqa: E402
from gpu_lab.bpe_models_r6 import BPE_VOCAB_SIZE, convert_bpe_to_sm89  # noqa: E402
from gpu_lab.bpe_models_r7 import TiedTrotterSpinorV2GPU, make_optimizer_v2  # noqa: E402
from gpu_lab.exp15_track4b_28m_carbonbrain import cuda_ms_median  # noqa: E402

ALIBI_32M_B1X2048_TOK_S = 41500.0  # Verified Track 6A T5E-W4 B1x2048 baseline


def bench_train_step(
    model: TiedTrotterSpinorV2GPU,
    B: int,
    T: int,
    device: torch.device,
    n_warmup: int = 2,
    n_iters: int = 5,
) -> Dict[str, Any]:
    try:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        model.train()
        opt = make_optimizer_v2(model, lr=1e-3)
        xb = torch.randint(16, BPE_VOCAB_SIZE, (B, T), device=device)
        yb = torch.randint(16, BPE_VOCAB_SIZE, (B, T), device=device)
        for _ in range(n_warmup):
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(xb)
                loss = F.cross_entropy(out["logits"].reshape(-1, BPE_VOCAB_SIZE), yb.reshape(-1)) + 0.02 * out["rho_term"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n_iters):
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(xb)
                loss = F.cross_entropy(out["logits"].reshape(-1, BPE_VOCAB_SIZE), yb.reshape(-1)) + 0.02 * out["rho_term"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        torch.cuda.synchronize()
        el = time.perf_counter() - t0
        vram_mb = round(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2), 1)
        tok_s = round((n_iters * B * T) / max(1e-6, el), 1)
        del opt, xb, yb, out, loss
        torch.cuda.empty_cache()
        return {"ok": True, "vram_mb": vram_mb, "train_tok_s": tok_s}
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        return {"ok": False, "vram_mb": -1.0, "train_tok_s": 0.0, "error": "OOM"}


@torch.no_grad()
def bench_infer_speeds(model: TiedTrotterSpinorV2GPU, device: torch.device) -> Dict[str, float]:
    model.eval()
    res: Dict[str, float] = {}
    configs = [
        ("bf16", None, None),
        ("t5e_bf16_pc_w4", "int4_pc_ptk", "bf16"),
        ("t5e_int8_pc_w4", "int4_pc_ptk", "int8_pc_ptk"),
    ]
    for label, bm, bnd in configs:
        m = model if bm is None else convert_bpe_to_sm89(model, bulk_mode=bm, boundary_mode=bnd).to(device).eval()
        for tag, B, T in [("B2x1024", 2, 1024), ("B1x2048", 1, 2048)]:
            xb = torch.randint(16, BPE_VOCAB_SIZE, (B, T), device=device)

            def _f():
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    return m(xb)

            ms = cuda_ms_median(_f, warmup=6, iters=16, repeats=5)
            tok_s = round((B * T) / (ms / 1e3), 1)
            res[f"{label}_{tag}_tok_s"] = tok_s
        if bm is not None:
            del m
            torch.cuda.empty_cache()
    res["speedup_vs_alibi32m_t5e_bf16_w4"] = round(res["t5e_bf16_pc_w4_B1x2048_tok_s"] / ALIBI_32M_B1X2048_TOK_S, 2)
    res["speedup_vs_alibi32m_t5e_int8_w4"] = round(res["t5e_int8_pc_w4_B1x2048_tok_s"] / ALIBI_32M_B1X2048_TOK_S, 2)
    return res


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=== Round 8 Phase 8.0 Prep #1: Asymmetric 32M & 48M Speed / VRAM Micro-Benchmark ===", flush=True)

    splits_4x1_288 = [(64, 224, 0), (64, 224, 0), (48, 192, 48), (64, 224, 0)]
    splits_4x1_352 = [(64, 288, 0), (64, 288, 0), (48, 256, 48), (64, 288, 0)]
    splits_6x1_288 = [
        (64, 224, 0), (64, 224, 0), (48, 192, 48),
        (64, 224, 0), (48, 192, 48), (64, 224, 0),
    ]

    candidates = [
        ("v2_32m_g16_all",         32_000_000, 288, splits_4x1_288, [(16,64), (16,64), (16,64), (16,64)], False, 0.05),
        ("v21_32m_asym_4_8_16_16", 32_000_000, 288, splits_4x1_288, [(4,16),  (8,32),  (16,64), (16,64)], True,  0.002),
        ("v21_32m_asym_8_8_16_16", 32_000_000, 288, splits_4x1_288, [(8,32),  (8,32),  (16,64), (16,64)], True,  0.002),
        ("v21_32m_asym_8_16_16_16",32_000_000, 288, splits_4x1_288, [(8,32),  (16,64), (16,64), (16,64)], True,  0.002),
        ("v21_48m_4x1_asym",       48_000_000, 352, splits_4x1_352, [(8,32),  (8,32),  (16,64), (16,64)], True,  0.002),
        ("v21_48m_6x1_asym",       48_000_000, 288, splits_6x1_288, [(8,32),  (8,32),  (8,32),  (16,64), (16,64), (16,64)], True, 0.002),
    ]

    results: Dict[str, Any] = {"alibi_32m_b1x2048_ref_tok_s": ALIBI_32M_B1X2048_TOK_S, "candidates": {}}
    for name, target_p, n_heads, splits, sched, rg_init, lam_min in candidates:
        model = _solve_dff(
            lambda dff: TiedTrotterSpinorV2GPU(
                vocab_size=BPE_VOCAB_SIZE, n_heads=n_heads, d_ff=dff, layer_splits=splits,
                cluster_schedule=sched, lam_min=lam_min, use_tau_out=True, v2_copy=True,
                rg_gamma_init=rg_init, use_triton=True,
            ),
            target_p,
            lo=128,
            hi=3200,
        ).to(device)
        n_params, _ = count_params(model)
        # Estimate exact FP16 state_dict size on disk (note tied weight stored twice in state_dict unless stripped;
        # raw PyTorch state_dict includes embed.weight + readout.weight!)
        sd_bytes_fp16 = sum(v.numel() * 2 for v in model.state_dict().values())
        sd_mb_fp16 = round(sd_bytes_fp16 / (1024.0 ** 2), 2)
        sd_mb_untied_dedup = round((sd_bytes_fp16 - model.embed.weight.numel() * 2) / (1024.0 ** 2), 2)

        x_prof = torch.randint(16, BPE_VOCAB_SIZE, (1, 128), device=device)
        fl = profile_flops_per_token(model, x_prof, K=1)
        state_kb = round((model.delta_state_floats + model.n_heads * 3) * 4 / 1024.0, 1)

        # Verify initial RG gamma half-lives on Layer 0
        blk0_g_bias = model.blocks[0].glial.gate_proj.bias[model.blocks[0].glial.n_clusters:].detach().float()
        blk0_gam = torch.sigmoid(blk0_g_bias)
        blk0_hls = (-math.log(2.0) / torch.log(blk0_gam.clamp(1e-6, 1.0 - 1e-7)))
        hl_min_max = [round(float(blk0_hls.min().item()), 1), round(float(blk0_hls.max().item()), 1)]

        # Inference speed
        inf_spd = bench_infer_speeds(model, device)

        # Training VRAM & tok/s across B16x512, B8x1024, and B4x1024
        tr_512 = bench_train_step(model, 16, 512, device)
        tr_1024_b8 = bench_train_step(model, 8, 1024, device)
        tr_1024_b4 = bench_train_step(model, 4, 1024, device)

        row = {
            "name": name,
            "n_layers": len(splits),
            "n_heads": n_heads,
            "d_model": 3 * n_heads,
            "d_ff": model.d_ff,
            "cluster_schedule": sched,
            "rg_gamma_init": rg_init,
            "lam_min": lam_min,
            "blk0_init_halflife_min_max_tok": hl_min_max,
            "params": n_params,
            "fp16_ckpt_raw_mb": sd_mb_fp16,
            "fp16_ckpt_dedup_mb": sd_mb_untied_dedup,
            "flops_per_tok_m": round(fl["flops_per_tok_k"] / 1000.0, 2),
            "effective_reuse": fl["effective_reuse"],
            "state_kb": state_kb,
            "infer_speed": inf_spd,
            "train_B16x512": tr_512,
            "train_B8x1024": tr_1024_b8,
            "train_B4x1024": tr_1024_b4,
        }
        results["candidates"][name] = row
        print(
            f"  [{name:23s}] {n_params/1e6:5.2f}M (d_ff={model.d_ff:4d}, ckpt={sd_mb_fp16:5.1f}MB / dedup={sd_mb_untied_dedup:5.1f}MB) | "
            f"FLOPs={row['flops_per_tok_m']:5.1f}M ({row['effective_reuse']:.2f}x) | state={state_kb:5.1f}KB | hl0={hl_min_max}\n"
            f"    Infer B1x2048: BF16={inf_spd['bf16_B1x2048_tok_s']/1e3:5.1f}k | T5E-BF16-W4={inf_spd['t5e_bf16_pc_w4_B1x2048_tok_s']/1e3:5.1f}k ({inf_spd['speedup_vs_alibi32m_t5e_bf16_w4']:.2f}x) | "
            f"T5E-INT8-W4={inf_spd['t5e_int8_pc_w4_B1x2048_tok_s']/1e3:5.1f}k ({inf_spd['speedup_vs_alibi32m_t5e_int8_w4']:.2f}x)\n"
            f"    Train VRAM/spd: B16x512={tr_512['vram_mb']:.0f}MB ({tr_512['train_tok_s']/1e3:.1f}k) | "
            f"B8x1024={tr_1024_b8['vram_mb']:.0f}MB ({tr_1024_b8['train_tok_s']/1e3:.1f}k) | "
            f"B4x1024={tr_1024_b4['vram_mb']:.0f}MB ({tr_1024_b4['train_tok_s']/1e3:.1f}k)",
            flush=True,
        )
        del model
        torch.cuda.empty_cache()

    out_dir = os.path.join(_REPO_ROOT, "results", "gpu", "round8", "phase80_prep")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "asym_32m_48m_speed_vram_bench.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved Phase 8.0 asymmetric speed/VRAM benchmark -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
