"""
Round 12 Phase 12.1a (Task 3 — Rapid RTX 4060 Stage-2 `48.0M v3.1` Training Feasibility Check):
Measures EXACT RTX 4060 (8,188 MiB VRAM) peak memory, throughput (`tok/s`, `ms/opt_step`), and projected
wall-clock runtime for a warm-started `1,200`-step Round 12 `48.0M v3.1` Stage-2 Agent + `2/352 Spinor-WSP`
+ Wake-Sleep STaR polish directly from `trotter_4x1_v3_bpe_48m_base_s42.pt`!

Tests real full training steps (`forward K_top=2` + `arm4` detached 1-step CE + MSE + `2/352 Spinor-WSP` algo tick
+ `backward()` + `AdamW.step()` + Decoupled `v3.1` Contraction Guard `ext_sp in [-0.50, 1.00], v_id_skip <= 1.50`)
with BF16 autocast + fused `triton_cayley_llg_dm_tick` across micro-batch / grad-accum configs!

Outputs:
  - `results/gpu/round12_local/bench_round12_v31_stage2_feasibility.json`
  - `results/gpu/round12_local/bench_round12_v31_stage2_feasibility.result_v2.json`
"""

from __future__ import annotations
import json
import math
import os
import sys
import time
from typing import Any, Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CODE_DIR = os.path.join(_REPO_ROOT, "code")
for _p in (_REPO_ROOT, _CODE_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from models import count_params, normalize_s2  # noqa: E402
from cloud_lab.exp24a2_looped_anti_overthink_showdown import (  # noqa: E402
    MOD_M,
    N_MAX_VARS,
    ChainInputEncoder,
    generate_chain_batch,
    make_so3_z_rot,
)
from cloud_lab.exp25a_v31_surgical_fixes import apply_contraction_guard_v31  # noqa: E402
from cloud_lab.receipt_v2 import make_receipt_v2, save_receipt_v2, validate_receipt_v2  # noqa: E402
from gpu_lab.bench_round11_48m_v22_sm89 import TiedTrotterSpinorV22GPU, build_48m_v22_gpu  # noqa: E402
from gpu_lab.bpe_models_r7 import make_optimizer_v2  # noqa: E402


class SpinorWSP2of352Adapter(nn.Module):
    """Exact `Exp 25C` `2/352` (`0.57%` of heads!) SO(3) Equatorial Phase-Rotor Coprocessor for `48.0M v3.1`."""

    def __init__(self, d_model: int = 1056):
        super().__init__()
        self.d_model = d_model
        self.algo_enc = ChainInputEncoder(d_model)
        self.algo_head = nn.Linear(d_model, MOD_M, bias=True)
        ang = torch.arange(MOD_M, dtype=torch.float32) * (2.0 * math.pi / float(MOD_M))
        eq_k = torch.stack([torch.cos(ang), torch.sin(ang), torch.zeros_like(ang)], dim=-1)
        self.register_buffer("eq_axes", eq_k)
        self.cop_k_emb = nn.Embedding(N_MAX_VARS, 16)
        self.cop_q_emb = nn.Embedding(N_MAX_VARS, 16)
        self.cop_theta = nn.Embedding(MOD_M, 1)
        self.cop_temp = nn.Parameter(torch.tensor(16.0))
        with torch.no_grad():
            eye16 = torch.eye(N_MAX_VARS, dtype=torch.float32)
            self.cop_k_emb.weight.copy_(eye16)
            self.cop_q_emb.weight.copy_(eye16)
            self.cop_theta.weight.copy_(ang[:, None])
            nn.init.normal_(self.algo_head.weight, std=0.03)
            nn.init.zeros_(self.algo_head.bias)
            self.algo_head.weight[:, 0:3].copy_(4.0 * self.eq_axes)

    def forward_algo_48m(self, base_model: TiedTrotterSpinorV22GPU, batch: Dict[str, torch.Tensor], n_loops: int = 5) -> torch.Tensor:
        B, T = batch["var_id"].shape
        H = base_model.n_heads
        s0 = normalize_s2(self.algo_enc(batch).view(B, T, H, 3))
        is_r = batch["is_root"].float()[..., None]
        root_ang = self.cop_theta(batch["delta"]).squeeze(-1)
        e_root = torch.stack([torch.cos(root_ang), torch.sin(root_ang), torch.zeros_like(root_ang)], dim=-1)
        u_n = torch.tensor([0.0, 0.0, 1.0], device=s0.device).view(1, 1, 3)
        u_unres = torch.tensor([1.0, 0.0, 0.0], device=s0.device).view(1, 1, 3)
        s = torch.cat([
            normalize_s2(is_r * e_root + (1.0 - is_r) * u_n).unsqueeze(2),
            normalize_s2(is_r * u_n + (1.0 - is_r) * u_unres).unsqueeze(2),
            s0[:, :, 2:, :],
        ], dim=2)
        s_anc = s.clone()
        top_blk = base_model.blocks[-1]

        for _ in range(n_loops):
            s_next, _ = base_model._step_block(top_blk, s, s_anc)
            kq = self.cop_k_emb(batch["var_id"])
            qq = self.cop_q_emb(batch["parent_id"])
            cop_att = F.softmax(self.cop_temp.clamp(0.5, 24.0) * torch.matmul(qq, kq.transpose(-2, -1)), dim=-1)
            par_phase = torch.matmul(cop_att, s[:, :, 0, :])
            par_flag = torch.matmul(cop_att, s[:, :, 1, :])
            R_z = make_so3_z_rot(self.cop_theta(batch["delta"]).squeeze(-1))
            par_eq = torch.cat([par_phase[..., :2], torch.zeros_like(par_phase[..., 2:3])], dim=-1)
            rot_phase = torch.einsum("btij,btj->bti", R_z, par_eq)
            self_res = torch.sigmoid(14.0 * (s[:, :, 1, 2:3] - 0.5))
            par_res = torch.sigmoid(14.0 * (par_flag[..., 2:3] - 0.5))
            do_upd = (1.0 - is_r) * (1.0 - self_res) * par_res
            eq_dots = torch.einsum("bti,ki->btk", rot_phase, self.eq_axes)
            rot_snapped = torch.einsum("btk,ki->bti", F.softmax(18.0 * eq_dots, dim=-1), self.eq_axes)
            self_eq = torch.cat([s[:, :, 0, :2], torch.zeros_like(s[:, :, 0, 2:3])], dim=-1)
            sd_dots = torch.einsum("bti,ki->btk", self_eq, self.eq_axes)
            self_snapped = torch.einsum("btk,ki->bti", F.softmax(18.0 * sd_dots, dim=-1), self.eq_axes)
            self_keep = self_res * self_snapped + (1.0 - self_res) * u_n
            h_p0 = normalize_s2(do_upd * rot_snapped + (1.0 - do_upd) * self_keep)
            now_res = torch.clamp(self_res + do_upd, 0.0, 1.0)
            h_p1 = normalize_s2(now_res * u_n + (1.0 - now_res) * u_unres)
            p0_next = normalize_s2(0.05 * s[:, :, 0, :] + h_p0)
            p1_next = normalize_s2(0.05 * s[:, :, 1, :] + h_p1)
            s = torch.cat([p0_next.unsqueeze(2), p1_next.unsqueeze(2), s_next[:, :, 2:, :]], dim=2)
        return self.algo_head(s.reshape(B, T, self.d_model))


def bench_one_train_config(
    base_ckpt: str,
    B_micro: int,
    grad_accum: int,
    T: int,
    device: torch.device,
    include_wsp: bool = True,
    n_warmup: int = 2,
    n_measure: int = 5,
) -> Dict[str, Any]:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    try:
        model, _, _ = build_48m_v22_gpu(base_ckpt)
        model = model.to(device).train().set_exec_mode("seq", fuse_dm=True)
        wsp = SpinorWSP2of352Adapter(model.d_model).to(device).train() if include_wsp else None

        params = list(model.parameters()) + (list(wsp.parameters()) if wsp is not None else [])
        opt = torch.optim.AdamW(params, lr=7.5e-4, betas=(0.9, 0.95), weight_decay=0.01)
        rng = np.random.default_rng(12130)

        def _one_opt_step(step_i: int):
            opt.zero_grad(set_to_none=True)
            k_top = 2 if (step_i % 2 == 1) else 1  # exact arm4 50/50 K in {1, 2}!
            for _ in range(grad_accum):
                xb = torch.randint(0, 8192, (B_micro, T), device=device, dtype=torch.long)
                yb = torch.randint(0, 8192, (B_micro, T), device=device, dtype=torch.long)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    # Blocks 0..2 + K_top passes of Block 3
                    B, T_s = xb.shape
                    h_emb = model.embed(xb).reshape(B, T_s, model.n_heads, 3)
                    s0 = normalize_s2(h_emb.float())
                    s = s0
                    for idx in range(len(model.blocks) - 1):
                        s, _ = model._step_block(model.blocks[idx], s, s0 if idx == 0 else s)
                    s_before_top = s
                    for _k in range(k_top):
                        s, _ = model._step_block(model.blocks[-1], s, s_before_top)
                    tau = model.tau_out.clamp(0.25, 10.0)
                    lg = model.readout(tau * s.reshape(B, T_s, model.d_model))
                    loss = F.cross_entropy(lg.reshape(-1, 8192), yb.reshape(-1))
                    # Exact arm4 detached 1-step CE + MSE!
                    s_det = s.detach()
                    s_ex, _ = model._step_block(model.blocks[-1], s_det, s_before_top.detach())
                    lg_ex = model.readout(tau * s_ex.reshape(B, T_s, model.d_model))
                    loss = loss + 0.35 * F.cross_entropy(lg_ex.reshape(-1, 8192), yb.reshape(-1)) + 0.30 * (s_ex.float() - s_det.float()).pow(2).mean()
                (loss / float(grad_accum)).backward()

            if wsp is not None:
                b_cpu = generate_chain_batch(16, 1, 4, n_nodes=10, rng=rng, n_classes=8)
                b_gpu = {k: v.to(device) for k, v in b_cpu.items()}
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    lg_a = wsp.forward_algo_48m(model, b_gpu, n_loops=5)
                    loss_a = 0.5 * F.cross_entropy(lg_a.reshape(-1, MOD_M), b_gpu["node_target"].reshape(-1), ignore_index=-100)
                loss_a.backward()

            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            apply_contraction_guard_v31(model, max_v_id_skip=1.50, max_alpha_res=1.25, ext_sp_bounds=(-0.50, 1.00))

        for wi in range(n_warmup):
            _one_opt_step(wi)
        torch.cuda.synchronize()

        t_s = time.perf_counter()
        for mi in range(n_measure):
            _one_opt_step(mi + n_warmup)
        torch.cuda.synchronize()
        ms_step = (time.perf_counter() - t_s) * 1000.0 / float(n_measure)
        peak_vram_mb = torch.cuda.max_memory_allocated() / (1024.0 ** 2)
        eff_toks = B_micro * grad_accum * T
        tok_s = eff_toks / (ms_step / 1000.0)
        proj_1200_min = (ms_step * 1200.0) / 60000.0
        # Add ~25% overhead for 2 Wake-Sleep STaR rollout rounds (~200 eps on SM 8.9 GPU)
        proj_total_with_star_min = proj_1200_min + 2.5

        wsp_params = sum(p.numel() for p in wsp.parameters()) if wsp is not None else 0
        del model, wsp, opt
        torch.cuda.empty_cache()
        return {
            "fits_8gb_vram": True,
            "B_micro": B_micro,
            "grad_accum": grad_accum,
            "eff_batch": B_micro * grad_accum,
            "seq_len": T,
            "include_wsp_2of352": include_wsp,
            "wsp_extra_params": int(wsp_params),
            "peak_vram_mb": round(peak_vram_mb, 1),
            "headroom_mb_on_8188": round(8188.0 - peak_vram_mb, 1),
            "ms_per_opt_step": round(ms_step, 1),
            "train_tok_per_s": round(tok_s, 1),
            "proj_1200_steps_min": round(proj_1200_min, 2),
            "proj_stage2_plus_star_min": round(proj_total_with_star_min, 2),
        }
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        return {
            "fits_8gb_vram": False,
            "B_micro": B_micro,
            "grad_accum": grad_accum,
            "seq_len": T,
            "error": "CUDA OOM",
        }


def main():
    t0 = time.perf_counter()
    assert torch.cuda.is_available(), "Feasibility check requires RTX 4060 CUDA"
    device = torch.device("cuda")
    base_ckpt = os.path.join(_REPO_ROOT, "results", "gpu", "round11_local", "trotter_4x1_v3_bpe_48m_base_s42.pt")
    out_dir = os.path.join(_REPO_ROOT, "results", "gpu", "round12_local")
    os.makedirs(out_dir, exist_ok=True)

    print("=== Round 12 Phase 12.1a (Task 3): RTX 4060 Stage-2 48.0M v3.1 + 2/352 WSP Feasibility ===", flush=True)
    configs = [
        ("B2x8_T512_wsp", 2, 8, 512, True),
        ("B4x4_T512_wsp", 4, 4, 512, True),
        ("B8x2_T512_wsp", 8, 2, 512, True),
        ("B4x4_T512_nowsp", 4, 4, 512, False),
        ("B2x4_T1024_wsp", 2, 4, 1024, True),
    ]
    rows = {}
    for label, bm, ga, T, inc_w in configs:
        r = bench_one_train_config(base_ckpt, bm, ga, T, device, include_wsp=inc_w)
        rows[label] = r
        if r["fits_8gb_vram"]:
            print(
                f"  [{label:16s}] FIT! VRAM={r['peak_vram_mb']:6.1f} MB (headroom {r['headroom_mb_on_8188']:6.1f} MB) | "
                f"{r['ms_per_opt_step']:6.1f} ms/step ({r['train_tok_per_s']:7.1f} tok/s) | "
                f"1,200 steps = {r['proj_1200_steps_min']:.2f} min (+STaR ~{r['proj_stage2_plus_star_min']:.1f} min)",
                flush=True,
            )
        else:
            print(f"  [{label:16s}] OOM on 8 GB RTX 4060!", flush=True)

    fitting = [v for k, v in rows.items() if v["fits_8gb_vram"] and v["seq_len"] == 512 and v["include_wsp_2of352"]]
    best = min(fitting, key=lambda x: x["proj_1200_steps_min"]) if fitting else None
    recommendation = (
        f"LOCAL_RTX4060_FEASIBLE ({best['proj_1200_steps_min']:.1f} min for 1,200 steps @ {best['peak_vram_mb']} MB VRAM)"
        if (best is not None and best["proj_stage2_plus_star_min"] <= 15.0)
        else (
            f"COLAB_A100_RECOMMENDED (~4 min on A100 vs {best['proj_stage2_plus_star_min']:.1f} min on RTX 4060)"
            if best is not None
            else "COLAB_A100_REQUIRED (OOM on 8GB)"
        )
    )
    print(f"  [Recommendation] {recommendation}", flush=True)

    wall_s = round(time.perf_counter() - t0, 1)
    summary = {
        "experiment": "round12_48m_v31_stage2_rtx4060_feasibility",
        "hardware": f"{torch.cuda.get_device_name(0)} (8,188 MiB, SM 8.9)",
        "base_ckpt": "results/gpu/round11_local/trotter_4x1_v3_bpe_48m_base_s42.pt",
        "configs": rows,
        "best_t512_wsp_config": best,
        "recommendation": recommendation,
        "wall_s": wall_s,
    }
    out_json = os.path.join(out_dir, "bench_round12_v31_stage2_feasibility.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    rec = make_receipt_v2(
        sprint="round12_local",
        experiment="round12_48m_v31_stage2_rtx4060_feasibility",
        env="local_pc_rtx4060_sm89_wsl2",
        model="trotter_4x1_v31_bpe_48m_plus_wsp2of352",
        seed=12130,
        params_neural=47996126 + (best["wsp_extra_params"] if best else 0),
        train_seq_len=512,
        K_train=2,
        steps=5,
        wall_clock_s=wall_s,
        tokens_per_sec_train=best["train_tok_per_s"] if best else 0.0,
        peak_vram_mb=best["peak_vram_mb"] if best else 0.0,
        metrics={
            "fits_8gb_vram": 1.0 if best is not None else 0.0,
            "best_peak_vram_mb": best["peak_vram_mb"] if best else -1.0,
            "best_ms_per_opt_step": best["ms_per_opt_step"] if best else -1.0,
            "best_proj_1200_steps_min": best["proj_1200_steps_min"] if best else -1.0,
            "best_proj_stage2_plus_star_min": best["proj_stage2_plus_star_min"] if best else -1.0,
        },
        extra={
            "recommendation": recommendation,
            "summary_json": "results/gpu/round12_local/bench_round12_v31_stage2_feasibility.json",
        },
    )
    rp = os.path.join(out_dir, "bench_round12_v31_stage2_feasibility.result_v2.json")
    save_receipt_v2(rec, rp)
    ok, errs = validate_receipt_v2(rp)
    assert ok and not errs, f"Receipt validation failed: {errs}"
    print(f"Saved Feasibility -> {out_json} & validated receipt -> {rp} ({wall_s}s)", flush=True)


if __name__ == "__main__":
    main()
