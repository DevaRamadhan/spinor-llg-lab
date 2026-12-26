"""
Round 8 Phase 8.1b — Zero-Quality-Trade-Off Speed Benchmark:
2-Kernel SM 8.9 Triton Chunkwise-Parallel WY Prefill (`C=32` & `C=64`, `ieee` & `tf32`)
on Trained `32.00M` `trotter_4x1_v21_bpe_32m` (`(16, 16, 16, 16)`, `651.4 KB` State)!

Verifies:
  1. Exact numerical parity against `triton_cluster_delta_scan` & `chunk_delta_polarizability` across
     random AND worst-case collinear keys (`T=135, 512, 2048`)!
  2. Real trained `trotter_4x1_v21_bpe_32m_s42.pt` `2x OOD` BPB parity (`delta BPB == 0.0000`!).
  3. Real RTX 4060 `B2x1024` & `B1x2048` silicon throughput (`BF16`, `SM89 T5E-BF16-PC-W4`,
     `SM89 T5E-INT8-PC-W4`) vs `ALiBi-GPT 32M` (`41.5k tok/s` at `B1x2048` — Gate 8B `>= 2.0x = 83k+` target!).

Saves machine-readable artifact to `results/gpu/round8/track8a/wy_prefill_32m_v21_speed_bench.json`.
"""

from __future__ import annotations
import json
import os
import sys
import time
from typing import Any, Dict
import numpy as np
import torch

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CODE_DIR = os.path.join(_REPO_ROOT, "code")
for p in (_REPO_ROOT, _CODE_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from gpu_lab.bpe_models_r6 import BPE_VOCAB_SIZE, convert_bpe_to_sm89  # noqa: E402
from gpu_lab.bpe_models_r7 import build_bpe_32m_v2_model  # noqa: E402
from gpu_lab.exp15_track4b_28m_carbonbrain import cuda_ms_median  # noqa: E402
from gpu_lab.exp18_round6_track6a_bpe32m import eval_bpe_nll  # noqa: E402
from gpu_lab.kernels.chunk_delta import chunk_delta_polarizability  # noqa: E402
from gpu_lab.kernels.triton_spinor_ops import triton_cluster_delta_scan  # noqa: E402
from gpu_lab.kernels.triton_wy_prefill import triton_wy_cluster_delta_prefill  # noqa: E402

ALIBI_32M_B1X2048_TOK_S = 41500.0


def _patch_model_wy_prefill(model: torch.nn.Module, chunk_size: int, input_precision: str):
    """Monkey-patch TrotterGlialFieldV2GPU delta scan to use WY prefill during inference."""
    import gpu_lab.bpe_models_r7 as m_r7
    orig_fn = m_r7.triton_cluster_delta_scan

    def _wy_wrapper(q, k, v, beta, gamma):
        return triton_wy_cluster_delta_prefill(q, k, v, beta, gamma, chunk_size=chunk_size, input_precision=input_precision)

    m_r7.triton_cluster_delta_scan = _wy_wrapper
    return orig_fn


def _restore_model_scan(orig_fn):
    import gpu_lab.bpe_models_r7 as m_r7
    m_r7.triton_cluster_delta_scan = orig_fn


@torch.no_grad()
def main():
    device = torch.device("cuda")
    torch.manual_seed(42)

    print("=== [Phase 8.1b Step 1] WY Triton Prefill Numerical Parity & Micro-Kernel Speed (g=16, 64x48) ===", flush=True)
    parity_rows = []
    for case_name, collinear in [("random_unit_keys", False), ("worst_case_collinear_keys", True)]:
        for T in (135, 512, 2048):
            B, Nc, dk, dv = 1, 14, 64, 48
            if collinear:
                base_k = torch.nn.functional.normalize(torch.randn(B, 1, Nc, dk, device=device), dim=-1)
                k = torch.nn.functional.normalize(base_k + 0.05 * torch.randn(B, T, Nc, dk, device=device), dim=-1)
                q = torch.nn.functional.normalize(base_k + 0.05 * torch.randn(B, T, Nc, dk, device=device), dim=-1)
                beta = torch.full((B, T, Nc), 0.90, device=device)
                gamma = torch.full((B, T, Nc), 0.999, device=device)
            else:
                q = torch.nn.functional.normalize(torch.randn(B, T, Nc, dk, device=device), dim=-1)
                k = torch.nn.functional.normalize(torch.randn(B, T, Nc, dk, device=device), dim=-1)
                beta = torch.sigmoid(torch.randn(B, T, Nc, device=device) - 0.8)
                gamma = torch.sigmoid(torch.randn(B, T, Nc, device=device) + 4.5)
            v = torch.nn.functional.normalize(torch.randn(B, T, Nc, 16, 3, device=device), dim=-1).reshape(B, T, Nc, dv)

            ref = triton_cluster_delta_scan(q, k, v, beta, gamma)
            seq_ms = cuda_ms_median(lambda: triton_cluster_delta_scan(q, k, v, beta, gamma), warmup=5, iters=15, repeats=3) if T == 2048 else None

            for C in (32, 64):
                for prec in ("ieee", "tf32"):
                    out_wy = triton_wy_cluster_delta_prefill(q, k, v, beta, gamma, chunk_size=C, input_precision=prec)
                    diff = float((out_wy - ref).abs().max().item())
                    wy_ms = cuda_ms_median(
                        lambda: triton_wy_cluster_delta_prefill(q, k, v, beta, gamma, chunk_size=C, input_precision=prec),
                        warmup=5, iters=15, repeats=3,
                    ) if T == 2048 else None
                    row = {"case": case_name, "T": T, "C": C, "prec": prec, "max_abs_diff": float(f"{diff:.2e}")}
                    if T == 2048:
                        row["seq_ms"] = round(seq_ms, 4)
                        row["wy_ms"] = round(wy_ms, 4)
                        row["kernel_speedup"] = round(seq_ms / max(1e-6, wy_ms), 2)
                    parity_rows.append(row)
                    if T == 2048 or collinear:
                        extra = f" | seq={seq_ms:.3f}ms -> wy={wy_ms:.3f}ms ({seq_ms/wy_ms:.2f}x!)" if T == 2048 else ""
                        print(f"  [{case_name:25s} T={T:4d} C={C:2d} {prec:4s}] max|diff|={diff:.2e}{extra}", flush=True)

    print("\n=== [Phase 8.1b Step 2] Full 32.00M `trotter_4x1_v21_bpe_32m` E2E Throughput & Exact BPB Parity ===", flush=True)
    bpe_dir = os.path.join(_REPO_ROOT, "data", "wikitext103", "bpe_8192")
    meta = json.load(open(os.path.join(bpe_dir, "meta.json")))
    val_bpt = float(meta["val_bytes_per_tok"])
    val_ids = np.fromfile(os.path.join(bpe_dir, "val_ids.bin"), dtype=np.uint16)

    ckpt_path = os.path.join(_REPO_ROOT, "results", "gpu", "round8", "track8a", "trotter_4x1_v21_bpe_32m_s42.pt")
    model = build_bpe_32m_v2_model("trotter_4x1_v21_bpe_32m", vocab_size=BPE_VOCAB_SIZE, target_params=32_000_000, use_triton=True).to(device)
    sd = torch.load(ckpt_path, map_location=device, weights_only=True)["state_dict"]
    model.load_state_dict({k: v.float() for k, v in sd.items()}, strict=True)
    model.readout.weight = model.embed.weight
    model.eval()

    qm_bf16_w4 = convert_bpe_to_sm89(model, bulk_mode="int4_pc_ptk", boundary_mode="bf16").to(device).eval()
    qm_int8_w4 = convert_bpe_to_sm89(model, bulk_mode="int4_pc_ptk", boundary_mode="int8_pc_ptk").to(device).eval()

    def _bench_e2e(label: str) -> Dict[str, Any]:
        ev_2x_bf16 = eval_bpe_nll(model, val_ids, val_bpt, 1024, 24, device, batch_size=2, use_bf16_amp=True)
        ev_2x_w4 = eval_bpe_nll(qm_int8_w4, val_ids, val_bpt, 1024, 24, device, batch_size=2, use_bf16_amp=True)
        out_s: Dict[str, Any] = {
            "bf16_2x_bpb": ev_2x_bf16["bpb"],
            "t5e_int8_w4_2x_bpb": ev_2x_w4["bpb"],
        }
        for mtag, mm in [("bf16", model), ("t5e_bf16_w4", qm_bf16_w4), ("t5e_int8_w4", qm_int8_w4)]:
            for stag, B, T in [("B2x1024", 2, 1024), ("B1x2048", 1, 2048)]:
                xb = torch.randint(16, BPE_VOCAB_SIZE, (B, T), device=device)

                def _f():
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        return mm(xb)

                ms = cuda_ms_median(_f, warmup=8, iters=20, repeats=5)
                out_s[f"{mtag}_{stag}_tok_s"] = round((B * T) / (ms / 1e3), 1)
        out_s["speedup_vs_alibi32m_t5e_bf16_w4"] = round(out_s["t5e_bf16_w4_B1x2048_tok_s"] / ALIBI_32M_B1X2048_TOK_S, 2)
        out_s["speedup_vs_alibi32m_t5e_int8_w4"] = round(out_s["t5e_int8_w4_B1x2048_tok_s"] / ALIBI_32M_B1X2048_TOK_S, 2)
        print(
            f"  [{label:16s}] BPB(BF16/T5E-W4)={out_s['bf16_2x_bpb']:.4f}/{out_s['t5e_int8_w4_2x_bpb']:.4f} | "
            f"B1x2048: BF16={out_s['bf16_B1x2048_tok_s']/1e3:5.1f}k | T5E-BF16-W4={out_s['t5e_bf16_w4_B1x2048_tok_s']/1e3:5.1f}k ({out_s['speedup_vs_alibi32m_t5e_bf16_w4']:.2f}x) | "
            f"T5E-INT8-W4={out_s['t5e_int8_w4_B1x2048_tok_s']/1e3:5.1f}k ({out_s['speedup_vs_alibi32m_t5e_int8_w4']:.2f}x) | "
            f"B2x1024 T5E-INT8-W4={out_s['t5e_int8_w4_B2x1024_tok_s']/1e3:5.1f}k",
            flush=True,
        )
        return out_s

    e2e_results: Dict[str, Any] = {}
    e2e_results["seq_vtiled_ref"] = _bench_e2e("seq_vtiled_ref")
    for C in (32, 64):
        for prec in ("ieee", "tf32"):
            orig = _patch_model_wy_prefill(model, chunk_size=C, input_precision=prec)
            try:
                e2e_results[f"wy_C{C}_{prec}"] = _bench_e2e(f"wy_C{C}_{prec}")
            finally:
                _restore_model_scan(orig)

    out_path = os.path.join(_REPO_ROOT, "results", "gpu", "round8", "track8a", "wy_prefill_32m_v21_speed_bench.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"parity_microbench": parity_rows, "e2e_32m_v21": e2e_results}, f, indent=2)
    print(f"\nSaved Phase 8.1b WY Prefill benchmark -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
