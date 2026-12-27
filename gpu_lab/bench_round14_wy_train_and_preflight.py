"""
Round 14 Pre-Flight (Steps 1 & 2):
  1. Verifies `triton_wy_cluster_delta_train` (`C=32` analytical 2-kernel WY forward + backward) against
     `triton_cluster_delta_scan` across ALL 5 grads (`dQ, dK, dV, d_beta, d_gamma`) in FP32 (`ieee` & `tf32`),
     plus collinear slow-gamma corner case.
  2. Benchmarks exact `48.12M` (`H=352, L=4`) end-to-end 2-step `V32HybridMuonAdamW + arm2 K=2 + hinge`
     speed (`tok/s`) & peak VRAM (`< 7.3 GB` safety bar on RTX 4060 8 GB) at BOTH:
       - `B=8, T=512, K=2` (T-warmup phase)
       - `B=4, T=1024, K=2` (final 35% full-T phase)
     comparing `--train-wy-mode seq` vs `--train-wy-mode wy_train`!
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
for _p in (_REPO_ROOT, _CODE_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from gpu_lab.kernels.triton_spinor_ops import triton_cluster_delta_scan  # noqa: E402
from gpu_lab.kernels.triton_wy_prefill import triton_wy_cluster_delta_train  # noqa: E402
from gpu_lab.models_c3a_v32 import SpinorC3aV32GPU  # noqa: E402
from cloud_lab.colab.run_round14_48m_v32_colab import (  # noqa: E402
    V32HybridMuonAdamW,
    compute_diff_perturbed_s0_lyap_v32,
    forward_c3a_v32_train,
)


def test_wy_parity(device: torch.device) -> dict:
    torch.manual_seed(14001)
    B, T, Nc, dk, dv = 2, 256, 4, 64, 48
    out = {}
    for prec in ("ieee", "tf32"):
        q1 = F.normalize(torch.randn(B, T, Nc, dk, device=device), dim=-1).requires_grad_(True)
        k1 = F.normalize(torch.randn(B, T, Nc, dk, device=device), dim=-1).requires_grad_(True)
        v1 = F.normalize(torch.randn(B, T, Nc, dv, device=device), dim=-1).requires_grad_(True)
        b1 = torch.sigmoid(torch.randn(B, T, Nc, device=device)).requires_grad_(True)
        g1 = (0.15 + 0.84 * torch.sigmoid(torch.randn(B, T, Nc, device=device))).requires_grad_(True)
        q2, k2, v2, b2, g2 = [x.detach().clone().requires_grad_(True) for x in (q1, k1, v1, b1, g1)]
        go = torch.randn(B, T, Nc, dv, device=device)

        o_seq = triton_cluster_delta_scan(q1, k1, v1, b1, g1)
        o_wy = triton_wy_cluster_delta_train(q2, k2, v2, b2, g2, chunk_size=32, input_precision=prec)
        fwd_err = float((o_seq - o_wy).abs().max().item())

        (o_seq * go).sum().backward()
        (o_wy * go).sum().backward()
        g_errs = {
            nm: float(f"{(a.grad - b.grad).abs().max().item():.2e}")
            for nm, a, b in [("dQ", q1, q2), ("dK", k1, k2), ("dV", v1, v2), ("d_beta", b1, b2), ("d_gamma", g1, g2)]
        }
        out[prec] = {"fwd_err": float(f"{fwd_err:.2e}"), "grad_errs": g_errs, "max_grad_err": max(g_errs.values())}

    # Collinear slow-gamma corner test (ieee)
    q3 = F.normalize(torch.randn(1, 128, 2, 64, device=device), dim=-1).requires_grad_(True)
    k3_base = F.normalize(torch.randn(1, 1, 2, 64, device=device), dim=-1).expand(1, 128, 2, 64).clone().requires_grad_(True)
    v3 = F.normalize(torch.randn(1, 128, 2, 48, device=device), dim=-1).requires_grad_(True)
    b3 = torch.full((1, 128, 2), 0.7, device=device, requires_grad=True)
    g3 = torch.full((1, 128, 2), 0.995, device=device, requires_grad=True)
    q4, k4, v4, b4, g4 = [x.detach().clone().requires_grad_(True) for x in (q3, k3_base, v3, b3, g3)]
    go3 = torch.randn(1, 128, 2, 48, device=device)
    os3 = triton_cluster_delta_scan(q3, k3_base, v3, b3, g3)
    ow3 = triton_wy_cluster_delta_train(q4, k4, v4, b4, g4, chunk_size=32, input_precision="ieee")
    (os3 * go3).sum().backward()
    (ow3 * go3).sum().backward()
    out["collinear_ieee"] = {
        "fwd_err": float(f"{(os3 - ow3).abs().max().item():.2e}"),
        "max_grad_err": float(f"{max((a.grad - b.grad).abs().max().item() for a, b in [(q3, q4), (k3_base, k4), (v3, v4), (b3, b4), (g3, g4)]):.2e}"),
    }
    out["ieee_pass"] = bool(out["ieee"]["fwd_err"] < 1e-4 and out["ieee"]["max_grad_err"] < 1e-4 and out["collinear_ieee"]["max_grad_err"] < 2e-4)
    return out


def bench_48m_mode(wy_mode: str, B: int, T: int, device: torch.device, K_top: int = 2) -> dict:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    m = SpinorC3aV32GPU(vocab_size=8192, n_heads=352, n_layers=4, cluster_g=16, d_k=64, base_n_heads=48, use_fused_c3a=True, use_triton=True).to(device)
    m.set_c3a_exec_mode(wy_mode, use_fused_c3a=True)
    opt = V32HybridMuonAdamW(m, base_lr=0.020, muon_lr=0.032, wd=0.05)
    m.train()

    xb = torch.randint(16, 8192, (B, T), device=device)
    yb = torch.randint(16, 8192, (B, T), device=device)

    def _one_step(with_hinge: bool):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            o = forward_c3a_v32_train(m, xb, K_top=K_top, return_ticks=(K_top >= 2))
            ce = F.cross_entropy(o["logits"].reshape(-1, 8192), yb.reshape(-1))
            loss = ce
            if K_top >= 2:
                scale_ro = m.tau_out.clamp_min(0.25) / float(m.width_mult)
                lg1 = m.readout((scale_ro * o["ticks_m"][0].reshape(B, T, m.d_model)).to(m.readout.weight.dtype))
                loss = loss + 0.25 * F.cross_entropy(lg1.reshape(-1, 8192), yb.reshape(-1)) + 0.05 * (o["ticks_s"][1].float() - o["ticks_s"][0].float().detach()).pow(2).mean()
        loss.backward()
        if with_hinge:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                ly_p = compute_diff_perturbed_s0_lyap_v32(m, xb[:2, :64], eps=0.05)
                hl = 1.50 * F.relu(ly_p - (-0.055)).pow(2)
            if hl.requires_grad:
                hl.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()

    # Warmup 2 steps (including hinge to capture true peak VRAM!)
    _one_step(with_hinge=False)
    _one_step(with_hinge=True)
    torch.cuda.synchronize()
    peak_mb = round(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2), 1)

    t0 = time.perf_counter()
    for _ in range(4):
        _one_step(with_hinge=False)
    torch.cuda.synchronize()
    el = time.perf_counter() - t0
    tok_s = round((4 * B * T) / el, 1)

    del m, opt, xb, yb
    torch.cuda.empty_cache()
    return {"wy_mode": wy_mode, "B": B, "T": T, "K_top": K_top, "tok_s": tok_s, "peak_vram_mb": peak_mb, "under_7p3gb": bool(peak_mb < 7300.0)}


def main():
    assert torch.cuda.is_available()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")

    print("=== Step 1: WY C=32 Analytical Backward Parity Check ===", flush=True)
    par = test_wy_parity(device)
    print(json.dumps(par, indent=2), flush=True)

    print("\n=== Step 1 & 2: Exact 48.12M (H=352, K=2, Hybrid Muon + Hinge) Speed & VRAM Probe ===", flush=True)
    results = {"parity": par, "bench_48m": {}}
    for mode in ("seq", "wy_train"):
        for lbl, B, T in [("T512_B8_K2", 8, 512), ("T1024_B4_K2", 4, 1024)]:
            try:
                r = bench_48m_mode(mode, B, T, device, K_top=2)
                results["bench_48m"][f"{mode}_{lbl}"] = r
                print(f"  [{mode:8s} {lbl:12s}] {r['tok_s']:7.1f} tok/s | peak VRAM = {r['peak_vram_mb']:6.1f} MB (<7.3GB={r['under_7p3gb']})", flush=True)
            except Exception as e:
                results["bench_48m"][f"{mode}_{lbl}"] = {"error": str(e)}
                print(f"  [{mode:8s} {lbl:12s}] ERROR: {e}", flush=True)

    # Also test datasets + tokenizers live streaming sanity check (3 rows!)
    from datasets import load_dataset
    from tokenizers import Tokenizer
    tok_p = os.path.join(_REPO_ROOT, "results", "gpu", "round6", "bpe_8192_tokenizer.json")
    t_raw = Tokenizer.from_file(tok_p)
    tok = t_raw.compile() if hasattr(t_raw, "compile") else t_raw
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train", streaming=True)
    got = 0
    for row in ds:
        if len(row.get("text", "").strip()) > 50:
            enc = tok.encode(row["text"])
            assert len(enc.ids) > 5
            got += 1
            if got >= 3:
                break
    print(f"\n=== HuggingFace datasets + tokenizers live stream check: OK ({got}/3 rows tokenized) ===", flush=True)


def run_iso_profile():
    assert torch.cuda.is_available()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    dev = torch.device("cuda")
    for B, T in [(8, 512), (4, 1024)]:
        q = F.normalize(torch.randn(B, T, 18, 64, device=dev), dim=-1).requires_grad_(True)
        k = F.normalize(torch.randn(B, T, 18, 64, device=dev), dim=-1).requires_grad_(True)
        v = F.normalize(torch.randn(B, T, 18, 48, device=dev), dim=-1).requires_grad_(True)
        b = torch.sigmoid(torch.randn(B, T, 18, device=dev)).requires_grad_(True)
        g = (0.2 + 0.79 * torch.sigmoid(torch.randn(B, T, 18, device=dev))).requires_grad_(True)
        go = torch.randn(B, T, 18, 48, device=dev)
        for nm, fn in [
            ("seq", lambda: triton_cluster_delta_scan(q, k, v, b, g)),
            ("wy_ieee", lambda: triton_wy_cluster_delta_train(q, k, v, b, g, 32, "ieee")),
            ("wy_tf32", lambda: triton_wy_cluster_delta_train(q, k, v, b, g, 32, "tf32")),
        ]:
            for _ in range(3):
                (fn() * go).sum().backward()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(10):
                (fn() * go).sum().backward()
            torch.cuda.synchronize()
            print(f"  [Isolated B={B} T={T} {nm:8s}] {(time.perf_counter()-t0)*100:.2f} ms/layer fwd+bwd", flush=True)
    for mode in ("seq", "wy_train"):
        for B, T in [(8, 512), (4, 1024)]:
            r = bench_48m_mode(mode, B, T, dev, K_top=1)
            print(f"  [48M K=1 {mode:8s} B={B} T={T}] {r['tok_s']:7.1f} tok/s | VRAM={r['peak_vram_mb']:.1f} MB", flush=True)


if __name__ == "__main__":
    if "--iso" in sys.argv:
        run_iso_profile()
    else:
        main()
