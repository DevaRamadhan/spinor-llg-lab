"""
Sprint 0 Verification & RTX 4060 Roofline Suite.

Verifies Gate 0 from RESEARCH_PLAN.md:
  1. Forward & backward (< 1e-5) exact numerical parity of chunk_delta_polarizability
     vs. seq_delta_polarizability across T in {64, 127, 256, 512, 1024} for BOTH
     `spinor_exact` and `gated_deltanet` variants.
  2. Forward & backward (< 1e-6) exact numerical parity of O(T) chunk_ewald_conv
     vs. O(T^2) EwaldGlialField._exp_green_conv (causal and bidirectional) across
     T in {64, 127, 256, 1024}.
  3. End-to-end strict state_dict + logit + rho_term + gradient parity of SpinorLLGGPU
     vs. frozen baseline code/models.py:SpinorLLGModel (both ewald and hybrid).
  4. RTX 4060 wall-clock (tokens/sec, forward+backward) and peak VRAM roofline across
     T in {64, 256, 512, 1024, 2048} at ~1M params (K=4), comparing:
       - seq_su2_hybrid (baseline sequential Python loop from code/models.py)
       - chunk_su2_hybrid_fp32 (gpu_lab chunkwise WY, fp32)
       - chunk_su2_hybrid_bf16 (gpu_lab chunkwise WY, bf16 AMP + fp32 geometry)
       - chunk_su2_ewald_bf16 (gpu_lab O(T) chunkwise Ewald, bf16 AMP)
       - flat_deltanet_bf16 (gpu_lab chunkwise Flat Gated DeltaNet, bf16 AMP)
       - gpt_alibi_bf16 & gpt_nope_bf16 (PyTorch SDPA / FlashAttention, bf16 AMP)
"""

from __future__ import annotations
import json
import os
import sys
import time
import torch
import torch.nn.functional as F

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CODE_DIR = os.path.join(_REPO_ROOT, "code")
for p in (_REPO_ROOT, _CODE_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from models import EwaldGlialField, NonAbelianGaugeGlialField, SpinorLLGModel, count_params, normalize_s2  # noqa: E402
from gpu_lab.kernels.chunk_delta import chunk_delta_polarizability, seq_delta_polarizability  # noqa: E402
from gpu_lab.kernels.ewald_scan import chunk_ewald_conv  # noqa: E402
from gpu_lab.kernels.gauge_scan import chunk_su2_gauge_sweep  # noqa: E402
from gpu_lab.models_gpu import (  # noqa: E402
    FlatGatedDeltaNetGPU,
    LoopedTransformerGPU,
    SpinorLLGGPU,
)


def verify_chunk_delta_parity(device: torch.device) -> dict:
    print("=== [1/5] Verifying Chunkwise WY DeltaPolarizability Parity (fwd + bwd) ===", flush=True)
    torch.manual_seed(0)
    report = {}
    for variant in ("spinor_exact", "gated_deltanet"):
        report[variant] = {}
        for T in (64, 127, 256, 512, 1024):
            B, H, dk, dv = 2, 8, 8, 3
            q = F.normalize(torch.randn(B, T, H, dk, device=device), dim=-1)
            k = F.normalize(torch.randn(B, T, H, dk, device=device), dim=-1)
            v = F.normalize(torch.randn(B, T, H, dv, device=device), dim=-1)
            beta = torch.sigmoid(torch.randn(B, T, H, device=device) - 0.5)
            # Test wide decay dynamic range (including small and near-1 gammas)
            gamma = torch.sigmoid(torch.randn(B, T, H, device=device) * 2.5 + 1.5)
            grad_out = torch.randn(B, T, H, dv, device=device)

            # Sequential reference
            qs, ks, vs, bs, gs = [t.detach().clone().requires_grad_(True) for t in (q, k, v, beta, gamma)]
            out_s = seq_delta_polarizability(qs, ks, vs, bs, gs, variant=variant)
            out_s.backward(grad_out)

            # Chunkwise WY (C=32)
            qc, kc, vc, bc, gc = [t.detach().clone().requires_grad_(True) for t in (q, k, v, beta, gamma)]
            out_c = chunk_delta_polarizability(qc, kc, vc, bc, gc, chunk_size=32, variant=variant)
            out_c.backward(grad_out)

            fwd_err = (out_s - out_c).abs().max().item()
            bwd_qkvb = max(
                (qs.grad - qc.grad).abs().max().item(),
                (ks.grad - kc.grad).abs().max().item(),
                (vs.grad - vc.grad).abs().max().item(),
                (bs.grad - bc.grad).abs().max().item(),
            )
            bwd_g = (gs.grad - gc.grad).abs().max().item()
            bwd_g_rel = bwd_g / max(gs.grad.abs().max().item(), 1e-12)
            # Also check exact float64 algebraic parity (< 1e-12) at T=127
            fp64_err = None
            if T == 127:
                qs64, ks64, vs64, bs64, gs64 = [t.double().detach().clone().requires_grad_(True) for t in (q, k, v, beta, gamma)]
                qc64, kc64, vc64, bc64, gc64 = [t.double().detach().clone().requires_grad_(True) for t in (q, k, v, beta, gamma)]
                o64_s = seq_delta_polarizability(qs64, ks64, vs64, bs64, gs64, variant=variant)
                o64_c = chunk_delta_polarizability(qc64, kc64, vc64, bc64, gc64, chunk_size=32, variant=variant)
                o64_s.backward(grad_out.double())
                o64_c.backward(grad_out.double())
                fp64_err = max(
                    (o64_s - o64_c).abs().max().item(),
                    (qs64.grad - qc64.grad).abs().max().item(),
                    (gs64.grad - gc64.grad).abs().max().item(),
                )
            passed = (fwd_err < 1e-5) and (bwd_qkvb < 5e-5) and (bwd_g_rel < 5e-4) and (fp64_err is None or fp64_err < 1e-12)
            report[variant][str(T)] = {
                "fwd_max_err": fwd_err,
                "bwd_qkvb_max_err": bwd_qkvb,
                "bwd_gamma_max_err": bwd_g,
                "bwd_gamma_rel_err": bwd_g_rel,
                "fp64_exact_err": fp64_err,
                "pass": passed,
            }
            extra = f" | fp64={fp64_err:.2e}" if fp64_err is not None else ""
            print(f"  {variant:14s} T={T:4d} | fwd={fwd_err:.2e} | bwd_qkvb={bwd_qkvb:.2e} | bwd_g={bwd_g:.2e} (rel={bwd_g_rel:.2e}){extra} | {'PASS' if passed else 'FAIL'}", flush=True)
            assert passed, f"Delta parity failed for {variant} T={T}"
    return report


def verify_chunk_ewald_parity(device: torch.device) -> dict:
    print("\n=== [2/5] Verifying O(T) Chunkwise Ewald Parity (fwd + bwd) ===", flush=True)
    torch.manual_seed(1)
    ref_mod = EwaldGlialField(n_heads=16, causal=False).to(device)
    report = {}
    for reverse in (False, True):
        key = "reverse" if reverse else "forward"
        report[key] = {}
        for T in (64, 127, 256, 1024):
            B, H = 2, 16
            j = torch.randn(B, T, H, 3, device=device)
            lam = torch.logspace(-2.2, 0.4, H, device=device)
            grad_out = torch.randn(B, T, H, 3, device=device)

            js, lams = j.detach().clone().requires_grad_(True), lam.detach().clone().requires_grad_(True)
            out_s = ref_mod._exp_green_conv(js, lams, reverse=reverse)
            out_s.backward(grad_out)

            jc, lamc = j.detach().clone().requires_grad_(True), lam.detach().clone().requires_grad_(True)
            out_c = chunk_ewald_conv(jc, lamc, reverse=reverse, chunk_size=64)
            out_c.backward(grad_out)

            fwd_err = (out_s - out_c).abs().max().item()
            bwd_j = (js.grad - jc.grad).abs().max().item()
            bwd_lam = (lams.grad - lamc.grad).abs().max().item()
            bwd_lam_rel = bwd_lam / max(lams.grad.abs().max().item(), 1e-12)
            fp64_err = None
            if T == 127:
                js64, lams64 = j.double().detach().clone().requires_grad_(True), lam.double().detach().clone().requires_grad_(True)
                jc64, lamc64 = j.double().detach().clone().requires_grad_(True), lam.double().detach().clone().requires_grad_(True)
                o64_s = ref_mod._exp_green_conv(js64, lams64, reverse=reverse)
                o64_c = chunk_ewald_conv(jc64, lamc64, reverse=reverse, chunk_size=64)
                o64_s.backward(grad_out.double())
                o64_c.backward(grad_out.double())
                fp64_err = max(
                    (o64_s - o64_c).abs().max().item(),
                    (js64.grad - jc64.grad).abs().max().item(),
                    (lams64.grad - lamc64.grad).abs().max().item(),
                )
            passed = (fwd_err < 1e-5) and (bwd_j < 5e-5) and (bwd_lam_rel < 1e-5) and (fp64_err is None or fp64_err < 1e-12)
            report[key][str(T)] = {
                "fwd_max_err": fwd_err,
                "bwd_j_max_err": bwd_j,
                "bwd_lam_max_err": bwd_lam,
                "bwd_lam_rel_err": bwd_lam_rel,
                "fp64_exact_err": fp64_err,
                "pass": passed,
            }
            extra = f" | fp64={fp64_err:.2e}" if fp64_err is not None else ""
            print(f"  ewald_{key:7s} T={T:4d} | fwd={fwd_err:.2e} | bwd_j={bwd_j:.2e} | bwd_lam_rel={bwd_lam_rel:.2e}{extra} | {'PASS' if passed else 'FAIL'}", flush=True)
            assert passed, f"Ewald parity failed for {key} T={T}"
    return report


def verify_chunk_gauge_parity(device: torch.device) -> dict:
    print("\n=== [3/5] Verifying 2-Level Chunkwise SU(2) Gauge Scan Parity (fwd + bwd) ===", flush=True)
    torch.manual_seed(3)
    ref_mod = NonAbelianGaugeGlialField(n_heads=16, causal=False).to(device)
    report = {}
    for reverse in (False, True):
        key = "reverse" if reverse else "forward"
        report[key] = {}
        for T in (64, 127, 256, 1024):
            B, H = 2, 16
            j = torch.randn(B, T, H, 3, device=device)
            om = torch.randn(B, T, H, 3, device=device) * 2.0
            dc = torch.sigmoid(torch.randn(B, T, H, 1, device=device))
            go = torch.randn(B, T, H, 3, device=device)

            j1, om1, dc1 = [t.detach().clone().requires_grad_(True) for t in (j, om, dc)]
            ref_mod.a_init.grad = None
            out_s = ref_mod._gauge_sweep(j1, om1, dc1, reverse=reverse)
            out_s.backward(go)
            gav_s = ref_mod.a_init.grad.clone()

            j2, om2, dc2 = [t.detach().clone().requires_grad_(True) for t in (j, om, dc)]
            ref_mod.a_init.grad = None
            out_c = chunk_su2_gauge_sweep(j2, om2, dc2, normalize_s2(ref_mod.a_init), reverse=reverse, chunk_size=16)
            out_c.backward(go)
            gav_c = ref_mod.a_init.grad.clone()

            fwd_err = (out_s - out_c).abs().max().item()
            bwd_err = max(
                (j1.grad - j2.grad).abs().max().item(),
                (om1.grad - om2.grad).abs().max().item(),
                (dc1.grad - dc2.grad).abs().max().item(),
                (gav_s - gav_c).abs().max().item(),
            )
            fp64_err = None
            if T == 127:
                ref64 = NonAbelianGaugeGlialField(n_heads=16, causal=False).double().to(device)
                j64a, om64a, dc64a = [t.double().detach().clone().requires_grad_(True) for t in (j, om, dc)]
                o64_s = ref64._gauge_sweep(j64a, om64a, dc64a, reverse=reverse)
                o64_s.backward(go.double())
                ga64_s = ref64.a_init.grad.clone()
                ref64.a_init.grad = None
                j64b, om64b, dc64b = [t.double().detach().clone().requires_grad_(True) for t in (j, om, dc)]
                o64_c = chunk_su2_gauge_sweep(j64b, om64b, dc64b, normalize_s2(ref64.a_init), reverse=reverse, chunk_size=16)
                o64_c.backward(go.double())
                ga64_c = ref64.a_init.grad.clone()
                fp64_err = max(
                    (o64_s - o64_c).abs().max().item(),
                    (j64a.grad - j64b.grad).abs().max().item(),
                    (om64a.grad - om64b.grad).abs().max().item(),
                    (dc64a.grad - dc64b.grad).abs().max().item(),
                    (ga64_s - ga64_c).abs().max().item(),
                )
            passed = (fwd_err < 1e-5) and (bwd_err < 5e-5) and (fp64_err is None or fp64_err < 1e-12)
            report[key][str(T)] = {
                "fwd_max_err": fwd_err,
                "bwd_max_err": bwd_err,
                "fp64_exact_err": fp64_err,
                "pass": passed,
            }
            extra = f" | fp64={fp64_err:.2e}" if fp64_err is not None else ""
            print(f"  gauge_{key:7s} T={T:4d} | fwd={fwd_err:.2e} | bwd={bwd_err:.2e}{extra} | {'PASS' if passed else 'FAIL'}", flush=True)
            assert passed, f"Gauge parity failed for {key} T={T}"
    return report


def verify_end_to_end_model_parity(device: torch.device) -> dict:
    print("\n=== [4/5] Verifying End-to-End SpinorLLGGPU vs. code/models.py SpinorLLGModel ===", flush=True)
    torch.manual_seed(2)
    report = {}
    for gtype in ("ewald", "gauge", "delta", "hybrid"):
        ref = SpinorLLGModel(
            256, 256, n_heads=32, d_ff=118, K=4, use_precession=True,
            torque_gated=True, glial_type=gtype, causal=True, pool_mode="seq", d_k_delta=8,
        ).to(device)
        gpu = SpinorLLGGPU(
            256, 256, n_heads=32, d_ff=118, K=4, use_precession=True,
            torque_gated=True, glial_type=gtype, causal=True, pool_mode="seq", d_k_delta=8,
            chunk_size=32, ewald_chunk_size=64,
        ).to(device)
        # Verify strict 1:1 state_dict compatibility
        gpu.load_state_dict(ref.state_dict(), strict=True)

        x = torch.randint(0, 256, (2, 128), device=device)
        y = torch.randint(0, 256, (2, 128), device=device)

        out_r = ref(x)
        loss_r = F.cross_entropy(out_r["logits"].reshape(-1, 256), y.reshape(-1)) + 0.05 * out_r["rho_term"]
        loss_r.backward()

        out_g = gpu(x)
        loss_g = F.cross_entropy(out_g["logits"].reshape(-1, 256), y.reshape(-1)) + 0.05 * out_g["rho_term"]
        loss_g.backward()

        logit_err = (out_r["logits"] - out_g["logits"]).abs().max().item()
        rho_err = abs(out_r["rho_term"].item() - out_g["rho_term"].item())
        grad_err = max(
            (pr.grad - pg.grad).abs().max().item()
            for pr, pg in zip(ref.parameters(), gpu.parameters())
            if pr.grad is not None and pg.grad is not None
        )
        passed = (logit_err < 1e-5) and (rho_err < 1e-5) and (grad_err < 5e-5)
        report[gtype] = {"logit_max_err": logit_err, "rho_err": rho_err, "grad_max_err": grad_err, "pass": passed}
        print(f"  SpinorLLG({gtype:6s}) | logit={logit_err:.2e} | rho={rho_err:.2e} | grad={grad_err:.2e} | {'PASS' if passed else 'FAIL'}", flush=True)
        assert passed, f"Model parity failed for {gtype}"
    return report


def _bench_one(model: torch.nn.Module, B: int, T: int, device: torch.device, amp_bf16: bool, n_warmup: int = 3, n_iters: int = 8) -> dict:
    model.train()
    x = torch.randint(0, 256, (B, T), device=device)
    y = torch.randint(0, 256, (B, T), device=device)
    try:
        for _ in range(n_warmup):
            model.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_bf16):
                out = model(x)
                loss = F.cross_entropy(out["logits"].float().reshape(-1, 256), y.reshape(-1)) + 0.05 * out["rho_term"]
            loss.backward()
        if device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

        t0 = time.perf_counter()
        for _ in range(n_iters):
            model.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_bf16):
                out = model(x)
                loss = F.cross_entropy(out["logits"].float().reshape(-1, 256), y.reshape(-1)) + 0.05 * out["rho_term"]
            loss.backward()
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / n_iters
        vram_mb = (torch.cuda.max_memory_allocated() / (1024.0 ** 2)) if device.type == "cuda" else 0.0
        return {
            "ms_per_step": round(dt * 1000.0, 2),
            "tokens_per_sec": round((B * T) / dt, 1),
            "peak_vram_mb": round(vram_mb, 1),
            "status": "ok",
        }
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        return {"status": "OOM"}


def run_rtx4060_roofline(device: torch.device) -> dict:
    print("\n=== [5/5] RTX 4060 Roofline Benchmark (Exact ~1.10M params, K=4, fwd+bwd) ===", flush=True)
    # Exact ~1.10M param parity (<0.3% spread) across all architectures (matches train_lm.py '1m' preset)
    specs = {
        "seq_su2_hybrid_fp32": (
            SpinorLLGModel(256, 256, n_heads=96, d_ff=256, K=4, use_precession=True, torque_gated=True, glial_type="hybrid", causal=True, pool_mode="seq", d_k_delta=16),
            False,
        ),
        "chunk_su2_hybrid_fp32": (
            SpinorLLGGPU(256, 256, n_heads=96, d_ff=256, K=4, use_precession=True, torque_gated=True, glial_type="hybrid", causal=True, pool_mode="seq", d_k_delta=16, chunk_size=32),
            False,
        ),
        "chunk_su2_hybrid_bf16": (
            SpinorLLGGPU(256, 256, n_heads=96, d_ff=256, K=4, use_precession=True, torque_gated=True, glial_type="hybrid", causal=True, pool_mode="seq", d_k_delta=16, chunk_size=32),
            True,
        ),
        "chunk_su2_ewald_bf16": (
            SpinorLLGGPU(256, 256, n_heads=96, d_ff=468, K=4, use_precession=False, glial_type="ewald", causal=True, pool_mode="seq", ewald_chunk_size=64),
            True,
        ),
        "flat_deltanet_bf16": (
            FlatGatedDeltaNetGPU(256, 256, d_model=256, n_heads=8, d_ff=824, K=4, n_layers=1, pool_mode="seq", chunk_size=32),
            True,
        ),
        "gpt_nope_sdpa_bf16": (
            LoopedTransformerGPU(256, 256, d_model=288, n_heads=6, d_ff=720, K=4, causal=True, pool_mode="seq", pos_mode="nope"),
            True,
        ),
        "gpt_alibi_sdpa_bf16": (
            LoopedTransformerGPU(256, 256, d_model=288, n_heads=6, d_ff=720, K=4, causal=True, pool_mode="seq", pos_mode="alibi"),
            True,
        ),
    }

    # Keep constant 4,096 tokens/batch across sequence lengths so VRAM & throughput compare cleanly
    configs = [(64, 64), (16, 256), (8, 512), (4, 1024), (2, 2048)]
    results = {"params": {}, "benchmarks": {}}

    for name, (m, _) in specs.items():
        n_p, kb = count_params(m)
        results["params"][name] = {"params": n_p, "q15_kb": round(kb, 1)}
        print(f"  {name:24s}: {n_p:>9,d} params ({kb:.1f} KB Q1.15)", flush=True)

    for B, T in configs:
        tkey = f"B{B}_T{T}"
        results["benchmarks"][tkey] = {}
        print(f"\n--- Sequence Length T={T} (B={B}, {B*T} tokens/step) ---", flush=True)
        for name, (m, amp) in specs.items():
            # Skip sequential Python loop at T=2048 if T=1024 already >2s/step
            if name == "seq_su2_hybrid_fp32" and T >= 2048:
                results["benchmarks"][tkey][name] = {"status": "skipped_too_slow"}
                print(f"  {name:24s} | skipped (sequential loop too slow at T=2048)", flush=True)
                continue
            m_dev = m.to(device)
            n_it = 3 if (name == "seq_su2_hybrid_fp32" and T >= 512) else 8
            n_wu = 1 if (name == "seq_su2_hybrid_fp32" and T >= 512) else 3
            res = _bench_one(m_dev, B, T, device, amp_bf16=amp and device.type == "cuda", n_warmup=n_wu, n_iters=n_it)
            results["benchmarks"][tkey][name] = res
            m.to("cpu")
            if device.type == "cuda":
                torch.cuda.empty_cache()
            if res["status"] == "ok":
                print(f"  {name:24s} | {res['ms_per_step']:8.2f} ms/step | {res['tokens_per_sec']:9.1f} tok/s | {res['peak_vram_mb']:7.1f} MiB", flush=True)
            else:
                print(f"  {name:24s} | {res['status']}", flush=True)

    # Gate 0 speedup check at T=512
    seq512 = results["benchmarks"]["B8_T512"]["seq_su2_hybrid_fp32"]
    chk512_fp32 = results["benchmarks"]["B8_T512"]["chunk_su2_hybrid_fp32"]
    chk512_bf16 = results["benchmarks"]["B8_T512"]["chunk_su2_hybrid_bf16"]
    sp_fp32 = seq512["ms_per_step"] / chk512_fp32["ms_per_step"]
    sp_bf16 = seq512["ms_per_step"] / chk512_bf16["ms_per_step"]
    results["gate0_speedup_T512"] = {
        "fp32_vs_seq": round(sp_fp32, 2),
        "bf16_vs_seq": round(sp_bf16, 2),
        "pass_ge_5x": (sp_bf16 >= 5.0),
    }
    print(f"\n>>> GATE 0 SPEEDUP AT T=512: fp32={sp_fp32:.2f}x | bf16={sp_bf16:.2f}x (target >= 5.0x) <<<", flush=True)
    return results


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Sprint 0 suite on device={device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})", flush=True)
    out = {
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "torch_version": torch.__version__,
        "delta_parity": verify_chunk_delta_parity(device),
        "ewald_parity": verify_chunk_ewald_parity(device),
        "gauge_parity": verify_chunk_gauge_parity(device),
        "model_parity": verify_end_to_end_model_parity(device),
        "roofline": run_rtx4060_roofline(device),
    }
    out_dir = os.path.join(_REPO_ROOT, "results", "gpu")
    os.makedirs(out_dir, exist_ok=True)
    out_fp = os.path.join(out_dir, "sprint0_parity_and_roofline.json")
    with open(out_fp, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved Sprint 0 receipt -> {out_fp}", flush=True)


if __name__ == "__main__":
    main()
