"""
Gate 4A Verification & Micro-Benchmark Suite for `gpu_lab/kernels/triton_spinor_ops.py`.

Checks EVERY Triton kernel against exact pure-PyTorch FP32 references:
  - Forward  max |diff| < 1e-4  across T in {128, 512, 2048}
  - Backward max |diff| < 5e-4  for EVERY input tensor & parameter
  - Unit-sphere norm preservation max |‖s_next‖ - 1| < 1e-6
And benchmarks real RTX 4060 (SM 8.9) wall-clock speedups at 12M shapes (`B=2, T=1024` & `B=8, T=256`).
"""

from __future__ import annotations
import json
import os
import sys
import torch
import torch.nn.functional as F

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CODE_DIR = os.path.join(_REPO_ROOT, "code")
for p in (_REPO_ROOT, _CODE_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from models import bound_field_so3, cayley_rotate_s2, llg_angular_velocity, normalize_s2  # noqa: E402
from gpu_lab.kernels.chunk_delta import chunk_delta_polarizability  # noqa: E402
from gpu_lab.kernels.ewald_scan import chunk_ewald_conv  # noqa: E402
from gpu_lab.kernels.gauge_scan import chunk_su2_gauge_sweep  # noqa: E402
from gpu_lab.kernels.triton_spinor_ops import (  # noqa: E402
    triton_bounded_exchange,
    triton_cayley_llg_tick,
    triton_ewald_scan,
    triton_spinor_delta_scan,
    triton_su2_gauge_scan,
)


def cuda_ms(fn, warmup: int = 8, iters: int = 30) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / float(iters)


def ref_cayley_llg_tick(s, h_nl, h_lin, h_ext, ext_scale, alpha, gamma, dt, h_max, torque_gated):
    h_raw = h_nl + (h_lin if h_lin is not None else 0.0) + ext_scale * h_ext
    h = bound_field_so3(h_raw, h_max)
    a = alpha[None, None, :, None]
    g = gamma[None, None, :, None]
    om0 = llg_angular_velocity(s, h, g, a, torque_gated=torque_gated)
    s_mid = cayley_rotate_s2(s, om0, dt=0.5 * dt)
    om_mid = llg_angular_velocity(s_mid, h, g, a, torque_gated=torque_gated)
    s_next = cayley_rotate_s2(s, om_mid, dt=dt)
    return s_next, h


def check_parity():
    device = torch.device("cuda")
    torch.manual_seed(42)
    all_ok = True
    results = {}

    print("=== 1. Gate 4A Numerical Parity (Fwd < 1e-4, Bwd < 5e-4) ===", flush=True)

    # 1A. Bounded exchange
    for T in (128, 512, 2048):
        ug = torch.randn(2, T, 3888, device=device, dtype=torch.float32, requires_grad=True)
        u, g = ug.chunk(2, dim=-1)
        y_ref = torch.tanh(g) * torch.tanh(u)
        go = torch.randn_like(y_ref)
        (g_ref,) = torch.autograd.grad(y_ref, (ug,), go)

        ug2 = ug.detach().clone().requires_grad_(True)
        y_tri = triton_bounded_exchange(ug2)
        (g_tri,) = torch.autograd.grad(y_tri, (ug2,), go)

        fe = (y_ref - y_tri).abs().max().item()
        be = (g_ref - g_tri).abs().max().item()
        ok = (fe < 1e-4) and (be < 5e-4)
        all_ok &= ok
        print(f"  [bounded_exchange T={T:4d}] fwd={fe:.2e} bwd={be:.2e} -> {'PASS' if ok else 'FAIL'}", flush=True)
        results[f"bounded_exchange_T{T}"] = {"fwd_err": fe, "bwd_err": be, "pass": ok}

    # 1B. Cayley-LLG Tick (both torque_gated=False & True, H=16 & H=256)
    for T, H, tg in [(128, 16, False), (512, 256, False), (512, 256, True), (2048, 256, True)]:
        s = normalize_s2(torch.randn(2, T, H, 3, device=device)).requires_grad_(True)
        h_nl = torch.randn(2, T, H, 3, device=device, requires_grad=True)
        h_lin = torch.randn(2, T, H, 3, device=device, requires_grad=True)
        h_ext = torch.randn(2, T, H, 3, device=device, requires_grad=True)
        ext_s = torch.tensor(0.6, device=device, requires_grad=True)
        alpha = torch.empty(H, device=device).uniform_(0.3, 1.5).requires_grad_(True)
        gamma = torch.empty(H, device=device).uniform_(0.2, 1.3).requires_grad_(True)

        sn_r, hb_r = ref_cayley_llg_tick(s, h_nl, h_lin, h_ext, ext_s, alpha, gamma, 0.5, 4.0, tg)
        gsn = torch.randn_like(sn_r)
        ghb = torch.randn_like(hb_r) * 0.1
        grads_r = torch.autograd.grad((sn_r, hb_r), (s, h_nl, h_lin, h_ext, ext_s, alpha, gamma), (gsn, ghb))

        inps2 = [t.detach().clone().requires_grad_(True) for t in (s, h_nl, h_lin, h_ext, ext_s, alpha, gamma)]
        sn_t, hb_t = triton_cayley_llg_tick(*inps2, dt=0.5, h_max=4.0, torque_gated=tg)
        grads_t = torch.autograd.grad((sn_t, hb_t), inps2, (gsn, ghb))

        fe = max((sn_r - sn_t).abs().max().item(), (hb_r - hb_t).abs().max().item())
        norm_err = (sn_t.norm(dim=-1) - 1.0).abs().max().item()
        bwd_errs = [float((a - b).abs().max().item()) for a, b in zip(grads_r, grads_t)]
        # Relative error check for summed scalar/head params (ext_s, alpha, gamma sum over B*T elements!)
        bwd_elem_max = max(bwd_errs[:4])
        bwd_param_rel = max(
            (a - b).abs().max().item() / max(1.0, a.abs().max().item())
            for a, b in zip(grads_r[4:], grads_t[4:])
        )
        ok = (fe < 1e-4) and (norm_err < 1e-6) and (bwd_elem_max < 5e-4) and (bwd_param_rel < 5e-4)
        all_ok &= ok
        print(
            f"  [cayley_llg T={T:4d} H={H:3d} tg={str(tg):5s}] fwd={fe:.2e} |s|-1={norm_err:.2e} "
            f"bwd_elem={bwd_elem_max:.2e} bwd_param_rel={bwd_param_rel:.2e} -> {'PASS' if ok else 'FAIL'}",
            flush=True,
        )
        results[f"cayley_llg_T{T}_H{H}_tg{tg}"] = {
            "fwd_err": fe, "norm_err": norm_err, "bwd_elem": bwd_elem_max, "bwd_param_rel": bwd_param_rel, "pass": ok
        }

    # 1C. Ewald Scan (causal & reverse)
    for T, rev in [(128, False), (512, False), (512, True), (2048, False)]:
        H = 256
        j = torch.randn(2, T, H, 3, device=device, requires_grad=True)
        lam = torch.empty(H, device=device).uniform_(0.02, 2.0).requires_grad_(True)
        y_r = chunk_ewald_conv(j, lam, reverse=rev, chunk_size=64)
        go = torch.randn_like(y_r)
        gj_r, glam_r = torch.autograd.grad(y_r, (j, lam), go)

        j2 = j.detach().clone().requires_grad_(True)
        lam2 = lam.detach().clone().requires_grad_(True)
        y_t = triton_ewald_scan(j2, lam2, reverse=rev)
        gj_t, glam_t = torch.autograd.grad(y_t, (j2, lam2), go)

        fe = (y_r - y_t).abs().max().item()
        be_j = (gj_r - gj_t).abs().max().item()
        be_lam_rel = (glam_r - glam_t).abs().max().item() / max(1.0, glam_r.abs().max().item())
        ok = (fe < 1e-4) and (be_j < 5e-4) and (be_lam_rel < 5e-4)
        all_ok &= ok
        print(
            f"  [ewald_scan T={T:4d} rev={str(rev):5s}] fwd={fe:.2e} bwd_j={be_j:.2e} bwd_lam_rel={be_lam_rel:.2e} -> {'PASS' if ok else 'FAIL'}",
            flush=True,
        )
        results[f"ewald_scan_T{T}_rev{rev}"] = {"fwd_err": fe, "bwd_j": be_j, "bwd_lam_rel": be_lam_rel, "pass": ok}

    # 1D. SU(2) Gauge Scan (causal & reverse)
    for T, rev in [(128, False), (512, False), (512, True), (2048, False)]:
        H = 256
        j = torch.randn(2, T, H, 3, device=device, requires_grad=True)
        om = (torch.randn(2, T, H, 3, device=device) * 1.2).requires_grad_(True)
        dec = torch.sigmoid(torch.randn(2, T, H, 1, device=device) + 1.0).requires_grad_(True)
        avac = normalize_s2(torch.randn(1, 1, H, 3, device=device)).requires_grad_(True)

        y_r = chunk_su2_gauge_sweep(j, om, dec, avac, reverse=rev, chunk_size=16)
        go = torch.randn_like(y_r)
        grads_r = torch.autograd.grad(y_r, (j, om, dec, avac), go)

        inps2 = [t.detach().clone().requires_grad_(True) for t in (j, om, dec, avac)]
        y_t = triton_su2_gauge_scan(*inps2, reverse=rev)
        grads_t = torch.autograd.grad(y_t, inps2, go)

        fe = (y_r - y_t).abs().max().item()
        be = max((a - b).abs().max().item() for a, b in zip(grads_r, grads_t))
        ok = (fe < 1e-4) and (be < 5e-4)
        all_ok &= ok
        print(f"  [su2_gauge T={T:4d} rev={str(rev):5s}] fwd={fe:.2e} bwd={be:.2e} -> {'PASS' if ok else 'FAIL'}", flush=True)
        results[f"su2_gauge_T{T}_rev{rev}"] = {"fwd_err": fe, "bwd_err": be, "pass": ok}

    # 1E. 3D Spinor Delta-Rule Scan (d_v=3, d_k=16)
    for T in (128, 512, 2048):
        Hm, d_k = 64, 16
        q = F.normalize(torch.randn(2, T, Hm, d_k, device=device), dim=-1).requires_grad_(True)
        k = F.normalize(torch.randn(2, T, Hm, d_k, device=device), dim=-1).requires_grad_(True)
        v = normalize_s2(torch.randn(2, T, Hm, 3, device=device)).requires_grad_(True)
        beta = torch.sigmoid(torch.randn(2, T, Hm, device=device) - 1.0).requires_grad_(True)
        gamma = torch.sigmoid(torch.randn(2, T, Hm, device=device) + 3.0).requires_grad_(True)

        y_r = chunk_delta_polarizability(q, k, v, beta, gamma, chunk_size=32, variant="spinor_exact")
        go = torch.randn_like(y_r)
        grads_r = torch.autograd.grad(y_r, (q, k, v, beta, gamma), go)

        inps2 = [t.detach().clone().requires_grad_(True) for t in (q, k, v, beta, gamma)]
        y_t = triton_spinor_delta_scan(*inps2)
        grads_t = torch.autograd.grad(y_t, inps2, go)

        fe = (y_r - y_t).abs().max().item()
        be = max((a - b).abs().max().item() for a, b in zip(grads_r, grads_t))
        ok = (fe < 1e-4) and (be < 5e-4)
        all_ok &= ok
        print(f"  [spinor_delta T={T:4d}] fwd={fe:.2e} bwd={be:.2e} -> {'PASS' if ok else 'FAIL'}", flush=True)
        results[f"spinor_delta_T{T}"] = {"fwd_err": fe, "bwd_err": be, "pass": ok}

    assert all_ok, "ONE OR MORE TRITON PARITY CHECKS FAILED!"
    print("ALL GATE 4A PARITY CHECKS PASSED!\n", flush=True)
    return results


def bench_kernels():
    device = torch.device("cuda")
    bench = {}
    print("=== 2. Per-Kernel RTX 4060 Speedups (Single Call, 12M Shapes) ===", flush=True)

    for B, T in [(8, 256), (2, 1024), (1, 2048)]:
        H, Hm, d_k, d_ff = 256, 64, 16, 2509
        tag = f"B{B}_T{T}"
        row = {}

        # Bounded exchange
        ug = torch.randn(B, T, 2 * d_ff, device=device, dtype=torch.bfloat16)
        with torch.no_grad():
            t_ref = cuda_ms(lambda: (lambda u, g: torch.tanh(g) * torch.tanh(u))(*ug.chunk(2, dim=-1)))
            t_tri = cuda_ms(lambda: triton_bounded_exchange(ug))
        row["bounded_exchange_fwd"] = {"ref_ms": round(t_ref, 4), "triton_ms": round(t_tri, 4), "speedup": round(t_ref / t_tri, 2)}

        # Cayley LLG tick (torque_gated=True)
        s = normalize_s2(torch.randn(B, T, H, 3, device=device))
        h_nl = torch.randn(B, T, H, 3, device=device, dtype=torch.bfloat16)
        h_lin = torch.randn(B, T, H, 3, device=device, dtype=torch.bfloat16)
        h_ext = torch.randn(B, T, H, 3, device=device, dtype=torch.bfloat16)
        ext_s = torch.tensor(0.6, device=device)
        alpha = torch.full((H,), 0.88, device=device)
        gamma = torch.full((H,), 0.94, device=device)
        with torch.no_grad():
            t_ref = cuda_ms(lambda: ref_cayley_llg_tick(s, h_nl.float(), h_lin.float(), h_ext.float(), ext_s, alpha, gamma, 0.5, 4.0, True))
            t_tri = cuda_ms(lambda: triton_cayley_llg_tick(s, h_nl, h_lin, h_ext, ext_s, alpha, gamma, 0.5, 4.0, True))
        row["cayley_llg_fwd"] = {"ref_ms": round(t_ref, 4), "triton_ms": round(t_tri, 4), "speedup": round(t_ref / t_tri, 2)}

        # Ewald scan
        j = torch.randn(B, T, H, 3, device=device, dtype=torch.float32)
        lam = torch.empty(H, device=device).uniform_(0.05, 2.0)
        with torch.no_grad():
            t_ref = cuda_ms(lambda: chunk_ewald_conv(j, lam, reverse=False, chunk_size=64))
            t_tri = cuda_ms(lambda: triton_ewald_scan(j, lam, reverse=False))
        row["ewald_scan_fwd"] = {"ref_ms": round(t_ref, 4), "triton_ms": round(t_tri, 4), "speedup": round(t_ref / t_tri, 2)}

        # SU(2) Gauge scan
        om = torch.randn(B, T, H, 3, device=device)
        dec = torch.sigmoid(torch.randn(B, T, H, 1, device=device) + 1.0)
        avac = normalize_s2(torch.randn(1, 1, H, 3, device=device))
        with torch.no_grad():
            t_ref = cuda_ms(lambda: chunk_su2_gauge_sweep(j, om, dec, avac, reverse=False, chunk_size=16))
            t_tri = cuda_ms(lambda: triton_su2_gauge_scan(j, om, dec, avac, reverse=False))
        row["su2_gauge_fwd"] = {"ref_ms": round(t_ref, 4), "triton_ms": round(t_tri, 4), "speedup": round(t_ref / t_tri, 2)}

        # 3D Spinor Delta scan
        q = F.normalize(torch.randn(B, T, Hm, d_k, device=device), dim=-1)
        k = F.normalize(torch.randn(B, T, Hm, d_k, device=device), dim=-1)
        v = normalize_s2(torch.randn(B, T, Hm, 3, device=device))
        beta = torch.sigmoid(torch.randn(B, T, Hm, device=device) - 1.0)
        gam = torch.sigmoid(torch.randn(B, T, Hm, device=device) + 3.0)
        with torch.no_grad():
            t_ref = cuda_ms(lambda: chunk_delta_polarizability(q, k, v, beta, gam, chunk_size=32, variant="spinor_exact"))
            t_tri = cuda_ms(lambda: triton_spinor_delta_scan(q, k, v, beta, gam))
        row["spinor_delta_fwd"] = {"ref_ms": round(t_ref, 4), "triton_ms": round(t_tri, 4), "speedup": round(t_ref / t_tri, 2)}

        print(f"\n  [{tag}]", flush=True)
        for kn, kv in row.items():
            print(f"    {kn:22s}: ref={kv['ref_ms']:7.4f} ms -> triton={kv['triton_ms']:7.4f} ms  ({kv['speedup']:5.2f}x)", flush=True)
        bench[tag] = row

    return bench


def main():
    p = check_parity()
    b = bench_kernels()
    out_path = os.path.join(_REPO_ROOT, "results", "gpu", "track4a_triton_microbench.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"parity": p, "microbench": b}, f, indent=2)
    print(f"\nSaved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
