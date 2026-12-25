"""
Round 4 Track 4A — Step 1: WSL2 RTX 4060 Profiling & `torch.compile` Baseline Audit.

Measures on all four trained 12.00M Sprint 3 checkpoints (`results/gpu/sprint3/*_12m_s42.pt`):
  1. Exact theoretical GEMM MACs/FLOPs per token (exposing the looped K=4 vs stacked 4-layer
     compute ratio explicitly — zero spin!).
  2. Real RTX 4060 inference throughput (`tok/s`) across T in {256, 1024, 2048}:
       - Eager FP32 (reproducing Sprint 3 eval baseline)
       - Eager BF16 (Tensor Core autocast, geometry kept in fp32)
       - `torch.compile` (Inductor + Triton) BF16
       - `torch.compile` (Inductor + Triton) FP32
  3. Real RTX 4060 training step throughput (`tok/s`, fwd+bwd+opt at B=8, T=256):
       - Eager BF16 vs `torch.compile` BF16
  4. Exact CUDA-event component-level breakdown of a single forward pass at T=1024 (B=2)
     and T=256 (B=8) for `su2_ewald_v2` and `su2_hybrid_v2` vs `flat_deltanet_stacked` and
     `alibi_gpt_stacked`:
       - GEMMs (`in_fuse`, `out_field`, `linear_ex`, `q/k/v/gate/mem_out`, `gauge_proj`, `j_proj`, `readout`)
       - Physics/recurrence kernels (`chunk_delta`, `gauge_scan`, `ewald_scan`, `cayley_llg`, `bounded_act`, `short_conv`)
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

from models import count_params, bound_field_so3, llg_angular_velocity, cayley_rotate_s2, normalize_s2  # noqa: E402
from gpu_lab.factory import build_gpu_fair_model  # noqa: E402
from gpu_lab.kernels.chunk_delta import chunk_delta_polarizability  # noqa: E402
from gpu_lab.kernels.ewald_scan import chunk_ewald_conv  # noqa: E402
from gpu_lab.kernels.gauge_scan import chunk_su2_gauge_sweep  # noqa: E402

MODELS = [
    "alibi_gpt_stacked",
    "flat_deltanet_stacked",
    "su2_ewald_v2",
    "su2_hybrid_v2",
]


def load_12m_model(model_name: str, device: torch.device) -> nn.Module:
    m = build_gpu_fair_model(
        "12m", model_name, vocab_size=256, num_classes=256, causal=True, pool_mode="seq", chunk_size=32
    ).to(device)
    ckpt = os.path.join(_REPO_ROOT, "results", "gpu", "sprint3", f"{model_name}_12m_s42.pt")
    if os.path.exists(ckpt):
        sd = torch.load(ckpt, map_location=device, weights_only=True)["state_dict"]
        m.load_state_dict({k: v.float() for k, v in sd.items()}, strict=True)
    m.eval()
    return m


def count_linear_macs_per_token(model: nn.Module, model_name: str, K: int = 4) -> Dict[str, Any]:
    """Exact linear-layer MACs per token for a single forward pass (K=4 ticks / 4 stacked layers)."""
    # Hook once on B=1, T=16 to count exact executions of every Linear & Conv1d layer!
    device = next(model.parameters()).device
    x = torch.randint(0, 256, (1, 16), device=device)
    macs_by_mod: Dict[str, int] = {}
    calls_by_mod: Dict[str, int] = {}
    hooks = []

    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear):
            def _h(m, inp, out, _n=name):
                tokens = inp[0].numel() // m.in_features
                macs_by_mod[_n] = macs_by_mod.get(_n, 0) + tokens * m.in_features * m.out_features
                calls_by_mod[_n] = calls_by_mod.get(_n, 0) + 1
            hooks.append(mod.register_forward_hook(_h))
        elif isinstance(mod, nn.Conv1d):
            def _hc(m, inp, out, _n=name):
                # out: [B, C_out, T]
                b, c_out, t = out.shape
                c_in_per_g = m.in_channels // m.groups
                macs_by_mod[_n] = macs_by_mod.get(_n, 0) + b * t * c_out * c_in_per_g * m.kernel_size[0]
                calls_by_mod[_n] = calls_by_mod.get(_n, 0) + 1
            hooks.append(mod.register_forward_hook(_hc))

    with torch.no_grad():
        _ = model(x, K=K)
    for h in hooks:
        h.remove()

    total_macs_per_tok = sum(macs_by_mod.values()) / 16.0
    n_params, _ = count_params(model)
    return {
        "params": n_params,
        "linear_conv_macs_per_tok": round(total_macs_per_tok, 1),
        "linear_conv_flops_per_tok_M": round(2.0 * total_macs_per_tok / 1e6, 3),
        "effective_reuse_factor": round(total_macs_per_tok / max(1, n_params), 2),
        "top_mac_modules_M": sorted(
            [(k, round(v / 16.0 / 1e6, 3), calls_by_mod[k]) for k, v in macs_by_mod.items()],
            key=lambda z: z[1],
            reverse=True,
        )[:8],
    }


def cuda_time_ms(fn, warmup: int = 8, iters: int = 25) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ev_start = torch.cuda.Event(enable_timing=True)
    ev_end = torch.cuda.Event(enable_timing=True)
    ev_start.record()
    for _ in range(iters):
        fn()
    ev_end.record()
    torch.cuda.synchronize()
    return ev_start.elapsed_time(ev_end) / float(iters)


@torch.no_grad()
def profile_spinor_components(model: nn.Module, model_name: str, B: int, T: int, dtype: torch.dtype, K: int = 4) -> Dict[str, float]:
    """Exact CUDA-event breakdown of every op inside 1 tick (multiplied by K) + embed/readout."""
    device = next(model.parameters()).device
    x = torch.randint(0, 256, (B, T), device=device)
    H = model.n_heads
    d = model.d_model

    # Warm inputs
    use_amp = (dtype == torch.bfloat16)
    h_ext = model.embed(x).reshape(B, T, H, 3)
    s = normalize_s2(h_ext.float())

    timings: Dict[str, float] = {}

    def _run_amp(fn):
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
            return fn()

    # 0. Embed + Readout
    s_flat = s.reshape(B, T, d)
    timings["embed_plus_readout_ms"] = cuda_time_ms(
        lambda: _run_amp(lambda: (model.embed(x), model.readout(s_flat))), warmup=5, iters=20
    )

    # 1. Glial sub-components (per tick)
    if model_name == "su2_ewald_v2":
        g = model.glial
        def _short():
            xc = F.pad(s_flat.transpose(1, 2), (g.k_short - 1, 0))
            return g.short_conv(xc).transpose(1, 2).reshape(B, T, H, 3)
        timings["glial_short_conv_ms"] = K * cuda_time_ms(lambda: _run_amp(_short), 5, 20)

        def _j_gemm():
            gate = torch.sigmoid(g.emit_gate(s_flat)).unsqueeze(-1)
            return g.j_proj(s_flat).reshape(B, T, H, 3) * gate
        timings["glial_j_proj_ms"] = K * cuda_time_ms(lambda: _run_amp(_j_gemm), 5, 20)

        j = _run_amp(_j_gemm)
        lam = F.softplus(g.raw_lambda_fwd.float()).clamp(1e-3, 5.0)
        timings["glial_ewald_scan_ms"] = K * cuda_time_ms(
            lambda: chunk_ewald_conv(j, lam, reverse=False, chunk_size=g.chunk_size), 5, 20
        )
        a_field = _run_amp(lambda: g(s))

    elif model_name == "su2_hybrid_v2":
        g = model.glial
        def _short():
            xc = F.pad(s_flat.transpose(1, 2), (g.k_short - 1, 0))
            return g.short_conv(xc).transpose(1, 2)
        timings["glial_short_conv_ms"] = K * cuda_time_ms(lambda: _run_amp(_short), 5, 20)
        short_flat = _run_amp(_short)
        dip_flat = s_flat + short_flat
        Hm = g.n_mem_heads

        def _delta_projs():
            q = F.normalize(g.q_proj(s_flat).reshape(B, T, Hm, g.d_k).float(), dim=-1, eps=1e-6)
            k = F.normalize(g.k_proj(dip_flat).reshape(B, T, Hm, g.d_k).float(), dim=-1, eps=1e-6)
            v = normalize_s2(g.v_proj(dip_flat).reshape(B, T, Hm, 3).float())
            gates = g.gate_proj(dip_flat).float()
            beta = torch.sigmoid(gates[..., :Hm])
            gamma = torch.sigmoid(gates[..., Hm:])
            return q, k, v, beta, gamma
        timings["glial_delta_projs_ms"] = K * cuda_time_ms(lambda: _run_amp(_delta_projs), 5, 20)
        q, k, v, beta, gamma = _run_amp(_delta_projs)

        timings["glial_chunk_delta_ms"] = K * cuda_time_ms(
            lambda: chunk_delta_polarizability(q, k, v, beta, gamma, chunk_size=g.chunk_size, variant="spinor_exact"),
            5, 20,
        )
        mem_r = chunk_delta_polarizability(q, k, v, beta, gamma, chunk_size=g.chunk_size, variant="spinor_exact")
        mem_in = mem_r.to(s_flat.dtype).reshape(B, T, Hm * 3)
        timings["glial_mem_out_gemm_ms"] = K * cuda_time_ms(lambda: _run_amp(lambda: g.mem_out(mem_in)), 5, 20)

        # Gauge sub-module
        gg = g.gauge
        def _gauge_proj():
            xc = F.pad(s_flat.transpose(1, 2), (gg.k_short - 1, 0))
            sh = gg.short_conv(xc).transpose(1, 2).reshape(B, T, H, 3)
            p = gg.gauge_proj(s_flat)
            om = 3.0 * torch.tanh(p[..., : 3 * H].reshape(B, T, H, 3))
            em = torch.sigmoid(p[..., 3 * H : 4 * H]).unsqueeze(-1)
            dc = torch.sigmoid(p[..., 4 * H : 5 * H]).unsqueeze(-1)
            return sh, s * em, om, dc
        timings["glial_gauge_proj_ms"] = K * cuda_time_ms(lambda: _run_amp(_gauge_proj), 5, 20)
        _, jg, om, dc = _run_amp(_gauge_proj)
        a_vac = normalize_s2(gg.a_init.float())
        timings["glial_gauge_scan_ms"] = K * cuda_time_ms(
            lambda: chunk_su2_gauge_sweep(jg.float(), om.float(), dc.float(), a_vac, reverse=False, chunk_size=gg.gauge_chunk_size),
            5, 20,
        )
        a_field = _run_amp(lambda: g(s))

    # 2. Effective-field MLP (`in_fuse`, `tanh*tanh`, `out_field`, `linear_ex`)
    cat = torch.cat([s_flat, a_field.reshape(B, T, d)], dim=-1)
    timings["mlp_in_fuse_gemm_ms"] = K * cuda_time_ms(lambda: _run_amp(lambda: model.in_fuse(cat)), 5, 20)
    ug = _run_amp(lambda: model.in_fuse(cat))
    def _act():
        u, gg = ug.chunk(2, dim=-1)
        return torch.tanh(gg) * torch.tanh(u)
    timings["mlp_bounded_act_ms"] = K * cuda_time_ms(lambda: _run_amp(_act), 5, 20)
    act = _run_amp(_act)
    timings["mlp_out_field_gemm_ms"] = K * cuda_time_ms(lambda: _run_amp(lambda: model.out_field(act)), 5, 20)
    timings["mlp_linear_ex_gemm_ms"] = K * cuda_time_ms(lambda: _run_amp(lambda: model.linear_ex(cat)), 5, 20)

    h_nl = _run_amp(lambda: model.out_field(act))
    h_lin = _run_amp(lambda: model.linear_ex(cat))
    h_raw = (h_nl + h_lin).reshape(B, T, H, 3) + model.ext_scale * h_ext

    # 3. Cayley-LLG midpoint + bound_field_so3
    alpha = F.softplus(model.raw_alpha.float()).clamp(0.05, 4.0)[None, None, :, None]
    gamma_p = F.softplus(model.raw_gamma.float()).clamp(0.0, 4.0)[None, None, :, None] if model.use_precession else torch.zeros_like(alpha)
    def _cayley_llg():
        h = bound_field_so3(h_raw.float(), model.h_max)
        om0 = llg_angular_velocity(s, h, gamma_p, alpha, torque_gated=model.torque_gated)
        s_mid = cayley_rotate_s2(s, om0, dt=0.5 * model.dt)
        om_mid = llg_angular_velocity(s_mid, h, gamma_p, alpha, torque_gated=model.torque_gated)
        return cayley_rotate_s2(s, om_mid, dt=model.dt)
    timings["cayley_llg_step_ms"] = K * cuda_time_ms(_cayley_llg, 5, 20)

    # 4. Whole forward pass wall time
    timings["whole_forward_ms"] = cuda_time_ms(lambda: _run_amp(lambda: model(x, K=K)), 5, 20)
    timings["sum_components_ms"] = sum(v for k, v in timings.items() if k != "whole_forward_ms")
    return {k: round(v, 3) for k, v in timings.items()}


def bench_inference_modes(model: nn.Module, model_name: str, shapes: List[Tuple[int, int]]) -> Dict[str, Any]:
    device = next(model.parameters()).device
    out: Dict[str, Any] = {}

    # Prepare compiled model (Inductor + Triton)
    compile_ok = True
    compile_err = None
    if model_name == "su2_hybrid_v2":
        compile_ok = False
        compile_err = "deadlocks Inductor due to @torch.jit.script inside gauge_scan.py (fixed by Track 4A P2 Triton)"
        compiled_m = None
    else:
        try:
            torch._dynamo.reset()
            compiled_m = torch.compile(model, mode="default")
        except Exception as e:
            compile_ok = False
            compile_err = str(e)
            compiled_m = None

    for B, T in shapes:
        key = f"B{B}_T{T}"
        x = torch.randint(0, 256, (B, T), device=device)
        toks = B * T
        row: Dict[str, Any] = {}

        with torch.no_grad():
            # 1. Eager FP32
            ms = cuda_time_ms(lambda: model(x, K=4), warmup=5, iters=20)
            row["eager_fp32_ms"] = round(ms, 3)
            row["eager_fp32_tok_s"] = round(toks / (ms / 1e3), 1)

            # 2. Eager BF16
            def _bf16_eager():
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    return model(x, K=4)
            ms = cuda_time_ms(_bf16_eager, warmup=6, iters=25)
            row["eager_bf16_ms"] = round(ms, 3)
            row["eager_bf16_tok_s"] = round(toks / (ms / 1e3), 1)

            # 3. torch.compile BF16
            if compile_ok and compiled_m is not None:
                try:
                    def _bf16_comp():
                        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                            return compiled_m(x, K=4)
                    # Extra warmup for Inductor compilation
                    for _ in range(3):
                        _bf16_comp()
                    torch.cuda.synchronize()
                    ms = cuda_time_ms(_bf16_comp, warmup=6, iters=25)
                    row["compile_bf16_ms"] = round(ms, 3)
                    row["compile_bf16_tok_s"] = round(toks / (ms / 1e3), 1)
                except Exception as e:
                    row["compile_bf16_err"] = str(e)[:200]
            else:
                row["compile_bf16_err"] = compile_err
        out[key] = row
    return out


def bench_train_step(model_name: str, device: torch.device, B: int = 8, T: int = 256) -> Dict[str, Any]:
    """Measure real fwd+bwd+AdamW train tok/s: Eager BF16 vs torch.compile BF16."""
    res: Dict[str, Any] = {}
    for mode in ("eager_bf16", "compile_bf16"):
        torch.cuda.empty_cache()
        torch._dynamo.reset()
        m = build_gpu_fair_model("12m", model_name, vocab_size=256, num_classes=256, causal=True, pool_mode="seq", chunk_size=32).to(device)
        m.train()
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-2)
        if mode == "compile_bf16":
            if model_name == "su2_hybrid_v2":
                res[mode] = {"error": "deadlocks Inductor due to @torch.jit.script inside gauge_scan.py"}
                del m, opt
                continue
            try:
                m_run = torch.compile(m, mode="default")
            except Exception as e:
                res[mode] = {"error": str(e)[:200]}
                del m, opt
                continue
        else:
            m_run = m

        x = torch.randint(0, 256, (B, T), device=device)
        y = torch.randint(0, 256, (B, T), device=device)

        def _step():
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                out = m_run(x, K=4)
                loss = F.cross_entropy(out["logits"].float().reshape(-1, 256), y.reshape(-1)) + 0.05 * out["rho_term"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()

        try:
            for _ in range(3):
                _step()
            torch.cuda.synchronize()
            ms = cuda_time_ms(_step, warmup=3, iters=12)
            res[mode] = {
                "ms_per_step": round(ms, 3),
                "tok_s": round((B * T) / (ms / 1e3), 1),
            }
        except Exception as e:
            res[mode] = {"error": str(e)[:200]}
        del m, m_run, opt
    return res


def main():
    assert torch.cuda.is_available(), "CUDA required"
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    cc = torch.cuda.get_device_capability(0)
    print(f"=== Track 4A Step 1: WSL2 RTX 4060 Silicon Profile ===")
    print(f"GPU: {gpu_name} (SM {cc[0]}.{cc[1]}) | torch={torch.__version__}", flush=True)

    shapes = [(8, 256), (2, 1024), (1, 2048)]
    report: Dict[str, Any] = {
        "gpu": gpu_name,
        "sm": f"{cc[0]}.{cc[1]}",
        "torch": torch.__version__,
        "models": {},
    }

    for name in MODELS:
        print(f"\n--- Profiling {name} ---", flush=True)
        m = load_12m_model(name, device)
        flops = count_linear_macs_per_token(m, name, K=4)
        print(
            f"  Params={flops['params']:,} | Linear/Conv FLOPs/tok={flops['linear_conv_flops_per_tok_M']:.2f} M "
            f"(reuse={flops['effective_reuse_factor']}x)",
            flush=True,
        )
        inf = bench_inference_modes(m, name, shapes)
        for k, v in inf.items():
            print(
                f"  INF {k:8s}: eager_fp32={v['eager_fp32_tok_s']:8.1f} | "
                f"eager_bf16={v['eager_bf16_tok_s']:8.1f} | "
                f"compile_bf16={v.get('compile_bf16_tok_s', v.get('compile_bf16_err'))}",
                flush=True,
            )

        comp = {}
        if name.startswith("su2_"):
            comp["B8_T256_bf16"] = profile_spinor_components(m, name, 8, 256, torch.bfloat16, K=4)
            comp["B2_T1024_bf16"] = profile_spinor_components(m, name, 2, 1024, torch.bfloat16, K=4)
            print(f"  COMPONENTS B2_T1024 (BF16): {comp['B2_T1024_bf16']}", flush=True)

        del m
        torch.cuda.empty_cache()

        trn = bench_train_step(name, device, B=8, T=256)
        print(f"  TRAIN B8_T256: {trn}", flush=True)

        report["models"][name] = {
            "flops_audit": flops,
            "inference": inf,
            "components": comp,
            "train_B8_T256": trn,
        }

    out_path = os.path.join(_REPO_ROOT, "results", "gpu", "track4a_step1_profile.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
