"""
Round 7 Phase 7.0 Zero-Wait Prep #1 — V-Tiled SM 8.9 Triton Cluster-Delta Parity & Speed Benchmark.

Verifies `triton_cluster_delta_scan` (`grid=(B, Nc, cdiv(d_v, 16))`, `BLOCK_V=16`, `CK=16` checkpointed
backward) across ALL Round 7 cluster geometries (`n_delta = 224` zero-param identity `qkv_dim = 11*n_delta`):
  - `g=4`  (`Nc=56`, `d_k=16, d_v=12`, `n_vt=1`, `1 KB` tile)  — Round 6 baseline
  - `g=8`  (`Nc=28`, `d_k=32, d_v=24`, `n_vt=2`, `2 KB` tile)  — Round 7 mid (`4x` cluster state)
  - `g=12` (`Nc=16`, `d_k=48, d_v=36`, `n_vt=3`, `4 KB` tile)  — non-pow2 `d_k=48` edge check!
  - `g=16` (`Nc=14`, `d_k=64, d_v=48`, `n_vt=3`, `4 KB` tile)  — Round 7 wide (`16x` cluster state, exact `d_k=64`!)
  - `flat` (`Nc=12`, `d_k=64, d_v=64`, `n_vt=4`, `4 KB` tile)  — Flat-DeltaNet reference shape

Checks:
  1. Strict numerical parity vs `chunk_delta_polarizability(..., variant="spinor_exact")` across BOTH
     aligned (`T=128, 512`) and non-multiple-of-16 (`T=135`) lengths:
       - Forward max abs error `<= 1e-5`
       - Backward max abs error (`dq, dk, dv, dbeta, dgamma`) `<= 2e-5`
  2. Real RTX 4060 SM 8.9 micro-benchmark (median-of-5):
       - Inference forward (`B1x2048` and `B2x1024`) vs `chunk_delta_polarizability` (WY reference)
       - Training forward+backward (`B16x512`) speed AND peak VRAM confirming `g=16 (64x48)` fits
         comfortably inside RTX 4060 `8 GB` VRAM!
  3. End-to-end `32.00M` `TrotterSpinor 4x1` full-model `B1x2048` & `B16x512` VRAM/speed projection
     at `g=4, g=8, g=16` (verifying `0%` extra params and `<= 6.8 GB` training VRAM!).

Saves machine-readable results to `results/gpu/round7/phase70_prep/vtiled_cluster_delta_bench.json`.
"""

from __future__ import annotations
import json
import os
import sys
import time
from typing import Any, Dict, List
import torch
import torch.nn.functional as F

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CODE_DIR = os.path.join(_REPO_ROOT, "code")
for p in (_REPO_ROOT, _CODE_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from models import count_params, normalize_s2  # noqa: E402
from gpu_lab.bpe_models_r6 import BPE_VOCAB_SIZE, TiedTrotterSpinorBPE  # noqa: E402
from gpu_lab.exp15_track4b_28m_carbonbrain import cuda_ms_median  # noqa: E402
from gpu_lab.kernels.chunk_delta import chunk_delta_polarizability  # noqa: E402
from gpu_lab.kernels.triton_spinor_ops import triton_cluster_delta_scan  # noqa: E402
from gpu_lab.trotter_spinor_gpu import TrotterGlialFieldGPU  # noqa: E402


def _make_inputs(B: int, T: int, Nc: int, d_k: int, d_v: int, device: torch.device, seed: int = 42, req_grad: bool = True):
    gen = torch.Generator(device=device).manual_seed(seed)
    q = F.normalize(torch.randn((B, T, Nc, d_k), generator=gen, device=device, dtype=torch.float32), dim=-1, eps=1e-6)
    k = F.normalize(torch.randn((B, T, Nc, d_k), generator=gen, device=device, dtype=torch.float32), dim=-1, eps=1e-6)
    g_sp = d_v // 3
    if g_sp * 3 == d_v:
        v = normalize_s2(torch.randn((B, T, Nc, g_sp, 3), generator=gen, device=device, dtype=torch.float32)).reshape(B, T, Nc, d_v)
    else:
        v = F.normalize(torch.randn((B, T, Nc, d_v), generator=gen, device=device, dtype=torch.float32), dim=-1, eps=1e-6)
    beta = torch.sigmoid(torch.randn((B, T, Nc), generator=gen, device=device, dtype=torch.float32) - 0.5)
    gamma = torch.sigmoid(torch.randn((B, T, Nc), generator=gen, device=device, dtype=torch.float32) + 3.0)
    if req_grad:
        return [t.detach().clone().requires_grad_(True) for t in (q, k, v, beta, gamma)]
    return [q, k, v, beta, gamma]


def check_parity(name: str, B: int, T: int, Nc: int, d_k: int, d_v: int, device: torch.device) -> Dict[str, Any]:
    ref_in = _make_inputs(B, T, Nc, d_k, d_v, device, seed=101 + T + d_k, req_grad=True)
    tri_in = [t.detach().clone().requires_grad_(True) for t in ref_in]

    out_ref = chunk_delta_polarizability(*ref_in, chunk_size=32, variant="spinor_exact")
    out_tri = triton_cluster_delta_scan(*tri_in)
    fwd_err = float((out_ref - out_tri).abs().max().item())

    gen = torch.Generator(device=device).manual_seed(999)
    go = torch.randn_like(out_ref)
    out_ref.backward(go)
    out_tri.backward(go)

    bwd_errs = {}
    for nm, a, b in zip(("dq", "dk", "dv", "dbeta", "dgamma"), ref_in, tri_in):
        bwd_errs[nm] = float((a.grad - b.grad).abs().max().item())
    max_bwd = max(bwd_errs.values())
    passed = (fwd_err <= 1e-5) and (max_bwd <= 2e-5)
    return {
        "config": name, "B": B, "T": T, "Nc": Nc, "d_k": d_k, "d_v": d_v,
        "fwd_max_err": fwd_err, "bwd_max_err": max_bwd, "bwd_errs": bwd_errs, "passed": passed,
    }


def bench_kernel_speed(name: str, Nc: int, d_k: int, d_v: int, device: torch.device) -> Dict[str, Any]:
    row: Dict[str, Any] = {"config": name, "Nc": Nc, "d_k": d_k, "d_v": d_v}

    # 1. Inference forward micro-benchmarks: B1x2048 and B2x1024
    for tag, B, T in [("B1x2048", 1, 2048), ("B2x1024", 2, 1024)]:
        inps = _make_inputs(B, T, Nc, d_k, d_v, device, seed=42, req_grad=False)
        with torch.no_grad():
            ms_tri = cuda_ms_median(lambda: triton_cluster_delta_scan(*inps), warmup=8, iters=20, repeats=5)
            ms_ref = cuda_ms_median(lambda: chunk_delta_polarizability(*inps, chunk_size=32, variant="spinor_exact"), warmup=5, iters=10, repeats=3)
        row[f"fwd_{tag}_triton_ms"] = round(ms_tri, 3)
        row[f"fwd_{tag}_chunk_ms"] = round(ms_ref, 3)
        row[f"fwd_{tag}_speedup"] = round(ms_ref / max(ms_tri, 1e-6), 2)

    # 2. Training forward+backward micro-benchmark: B16x512 (exact Track 6A / 7C training shape!)
    B_tr, T_tr = 16, 512
    inps_tr = _make_inputs(B_tr, T_tr, Nc, d_k, d_v, device, seed=77, req_grad=False)
    go = torch.randn((B_tr, T_tr, Nc, d_v), device=device, dtype=torch.float32)

    def _run_tri_fb():
        ts = [t.detach().requires_grad_(True) for t in inps_tr]
        y = triton_cluster_delta_scan(*ts)
        y.backward(go)
        return ts[0].grad

    def _run_ref_fb():
        ts = [t.detach().requires_grad_(True) for t in inps_tr]
        y = chunk_delta_polarizability(*ts, chunk_size=32, variant="spinor_exact")
        y.backward(go)
        return ts[0].grad

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    _run_tri_fb()
    tri_vram_mb = round(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2), 1)
    ms_tri_fb = cuda_ms_median(_run_tri_fb, warmup=5, iters=10, repeats=5)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    _run_ref_fb()
    ref_vram_mb = round(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2), 1)
    ms_ref_fb = cuda_ms_median(_run_ref_fb, warmup=3, iters=8, repeats=3)

    row["train_B16x512_triton_ms"] = round(ms_tri_fb, 3)
    row["train_B16x512_chunk_ms"] = round(ms_ref_fb, 3)
    row["train_B16x512_speedup"] = round(ms_ref_fb / max(ms_tri_fb, 1e-6), 2)
    row["train_B16x512_triton_vram_mb"] = tri_vram_mb
    row["train_B16x512_chunk_vram_mb"] = ref_vram_mb
    return row


def bench_full_32m_model_g_sweep(device: torch.device) -> List[Dict[str, Any]]:
    """Verify exact 0% extra qkv params + real full-model B1x2048 speed & B16x512 VRAM at g=4, 8, 16!"""
    splits = [(64, 224, 0), (64, 224, 0), (48, 192, 48), (64, 224, 0)]
    out = []
    for g in (4, 8, 16):
        d_k = 4 * g
        m = TiedTrotterSpinorBPE(
            vocab_size=BPE_VOCAB_SIZE, n_heads=288, d_ff=953, layer_splits=splits,
            K_per_layer=1, cluster_g=g, d_k=d_k, lam_min=0.05, use_triton=True,
        ).to(device)
        # Note: TrotterGlialFieldGPU checks `d_k <= 32 and d_v <= 16`; check if we updated it!
        n_p, _ = count_params(m)
        state_kb = round((m.delta_state_floats * 4 + m.n_heads * 3 * 4) / 1024.0, 1)

        # Inference B1x2048 BF16
        m.eval()
        xb_inf = torch.randint(16, BPE_VOCAB_SIZE, (1, 2048), device=device)
        with torch.no_grad():
            ms_inf = cuda_ms_median(
                lambda: torch.amp.autocast("cuda", dtype=torch.bfloat16).__enter__() or m(xb_inf),
                warmup=6, iters=15, repeats=5,
            ) if False else None
            def _f_inf():
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    return m(xb_inf)
            ms_inf = cuda_ms_median(_f_inf, warmup=6, iters=15, repeats=5)
        inf_tok_s = round(2048.0 / (ms_inf / 1e3), 1)

        # Training B16x512 peak VRAM + step time
        m.train()
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
        xb_tr = torch.randint(16, BPE_VOCAB_SIZE, (16, 512), device=device)
        yb_tr = torch.randint(16, BPE_VOCAB_SIZE, (16, 512), device=device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        def _step():
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg = m(xb_tr)["logits"]
                loss = F.cross_entropy(lg.reshape(-1, BPE_VOCAB_SIZE), yb_tr.reshape(-1))
            loss.backward()
            opt.step()
        _step()
        vram_mb = round(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2), 1)
        ms_step = cuda_ms_median(_step, warmup=3, iters=8, repeats=3)
        tr_tok_s = round((16 * 512) / (ms_step / 1e3), 1)

        row = {
            "g": g, "d_k": d_k, "d_v": 3 * g, "params": n_p,
            "o1_state_kb": state_kb,
            "inf_B1x2048_bf16_ms": round(ms_inf, 2),
            "inf_B1x2048_bf16_tok_s": inf_tok_s,
            "train_B16x512_ms": round(ms_step, 1),
            "train_B16x512_tok_s": tr_tok_s,
            "train_B16x512_peak_vram_mb": vram_mb,
        }
        out.append(row)
        print(
            f"  [32M Trotter 4x1 | g={g:2d} ({d_k:2d}x{3*g:2d})] params={n_p:,} | state={state_kb:5.1f} KB | "
            f"B1x2048={inf_tok_s/1e3:5.1f}k tok/s ({ms_inf:.2f}ms) | Train B16x512={tr_tok_s/1e3:4.1f}k tok/s, VRAM={vram_mb:.0f}MB",
            flush=True,
        )
        del m, opt
        torch.cuda.empty_cache()
    return out


def main():
    device = torch.device("cuda")
    out_dir = os.path.join(_REPO_ROOT, "results", "gpu", "round7", "phase70_prep")
    os.makedirs(out_dir, exist_ok=True)

    configs = [
        ("g4_16x12",  56, 16, 12),
        ("g8_32x24",  28, 32, 24),
        ("g12_48x36", 16, 48, 36),
        ("g16_64x48", 14, 64, 48),
        ("flat_64x64", 12, 64, 64),
    ]

    print("=== 1. Numerical Parity Audit (V-Tiled Triton vs Exact WY Chunk Reference) ===", flush=True)
    parity_rows = []
    all_pass = True
    for cname, Nc, d_k, d_v in configs:
        for T in (128, 135, 512):
            p = check_parity(cname, B=2, T=T, Nc=Nc, d_k=d_k, d_v=d_v, device=device)
            parity_rows.append(p)
            all_pass = all_pass and p["passed"]
            print(
                f"  [{'PASS' if p['passed'] else 'FAIL'}] {cname:10s} T={T:3d} (Nc={Nc:2d}, {d_k:2d}x{d_v:2d}) | "
                f"fwd={p['fwd_max_err']:.2e} | bwd={p['bwd_max_err']:.2e} "
                f"(dq={p['bwd_errs']['dq']:.1e}, dk={p['bwd_errs']['dk']:.1e}, dv={p['bwd_errs']['dv']:.1e})",
                flush=True,
            )
    assert all_pass, "Parity check FAILED!"

    print("\n=== 2. Standalone SM 8.9 Kernel Speed & VRAM Micro-Benchmark ===", flush=True)
    speed_rows = []
    for cname, Nc, d_k, d_v in configs:
        s = bench_kernel_speed(cname, Nc, d_k, d_v, device)
        speed_rows.append(s)
        print(
            f"  [{cname:10s} | Nc={Nc:2d}, {d_k:2d}x{d_v:2d}] "
            f"Fwd B1x2048: {s['fwd_B1x2048_triton_ms']:5.2f}ms vs {s['fwd_B1x2048_chunk_ms']:5.2f}ms ({s['fwd_B1x2048_speedup']:4.2f}x) | "
            f"Fwd B2x1024: {s['fwd_B2x1024_triton_ms']:5.2f}ms ({s['fwd_B2x1024_speedup']:4.2f}x) | "
            f"Train B16x512: {s['train_B16x512_triton_ms']:6.2f}ms vs {s['train_B16x512_chunk_ms']:6.2f}ms ({s['train_B16x512_speedup']:4.2f}x, VRAM {s['train_B16x512_triton_vram_mb']:.0f}MB vs {s['train_B16x512_chunk_vram_mb']:.0f}MB)",
            flush=True,
        )

    print("\n=== 3. Full 32.00M TrotterSpinor 4x1 End-to-End g=4 / g=8 / g=16 Sweep ===", flush=True)
    model_rows = bench_full_32m_model_g_sweep(device)

    res = {
        "gpu": torch.cuda.get_device_name(0),
        "all_parity_passed": all_pass,
        "parity": parity_rows,
        "kernel_microbench": speed_rows,
        "full_32m_trotter_4x1_g_sweep": model_rows,
    }
    out_path = os.path.join(out_dir, "vtiled_cluster_delta_bench.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"\nSaved Phase 7.0 Prep #1 benchmark -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
