"""
Round 8 Phase 8.1 (Track 8A) — `32.00M` `trotter_4x1_v21_bpe_32m` Exact Causal Silicon Proof.

Exact 1:1 parameter (`31,994,814`), FLOP (`63.92M/tok = 1.00x`), state (`651.4 KB`), and training
parity (`2,000` steps x `16 x 512` on full `539.3 MB` WikiText-103 `V=8,192` BPE, seed 42) vs Round 7
`trotter_4x1_v2_bpe_32m` (`3982d7c`) — isolating ONLY Cloud's Gate-8A winning RG multi-scale physics init:
  - `cluster_schedule = [(16,64), (16,64), (16,64), (16,64)]` (zero lower-layer capacity trade-off!)
  - `rg_gamma_init = True`, `gamma_hl_range = (16.0, 4096.0)`
  - `beta_bias_range = (-0.5, -2.0)` (sparse write-gate on slowest clusters to block distractor overwrite!)
  - `lam_min = 0.002` (346-tok Ewald ceiling vs 13.9-tok in v2)
  - Zero weight-decay AdamW param group for `tau_out`, `gate_proj.bias`, biases, tethers, & skips.

Also runs a live 900-token WikiText per-block `gamma_t` & `beta_t` horizon audit (`surv@500`, `max_hl`,
`n_clusters_surv_ge10pct_at_500tok`, `ewald_max_hl`) alongside the full Track 6A/7C SM 8.9 quantization
& silicon speed sweep!

Emits FP16 checkpoint + Schema v2.0 receipt + summary JSON to `results/gpu/round8/track8a/`.
"""

from __future__ import annotations
import argparse
import json
import math
import os
import sys
import time
from typing import Any, Dict, List
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CODE_DIR = os.path.join(_REPO_ROOT, "code")
for p in (_REPO_ROOT, _CODE_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from models import count_params  # noqa: E402
from cloud_lab.exp14_stacked_loop_flop_parity import profile_flops_per_token  # noqa: E402
from cloud_lab.receipt_v2 import make_receipt_v2, save_receipt_v2  # noqa: E402
from gpu_lab.bpe_models_r6 import BPE_VOCAB_SIZE  # noqa: E402
from gpu_lab.bpe_models_r7 import build_bpe_32m_v2_model, make_optimizer_v2  # noqa: E402
from gpu_lab.exp18_round6_track6a_bpe32m import bench_silicon_speed, eval_bpe_nll  # noqa: E402
from gpu_lab.exp20_round7_track7c_bpe32m import eval_sm89_full_1x2x4x, run_bpe_v2_physics_audit  # noqa: E402


@torch.no_grad()
def audit_live_horizon_spectrum(model: nn.Module, x_stream: torch.Tensor) -> List[Dict[str, Any]]:
    """Measure live per-block `gamma_t` & `beta_t` horizon spectrum on a real 900-token WikiText stream."""
    model.eval()
    B, T = x_stream.shape
    h_emb = model.embed(x_stream).reshape(B, T, model.n_heads, 3).float()
    from models import normalize_s2
    s0 = normalize_s2(h_emb)
    s = s0
    out_blocks: List[Dict[str, Any]] = []

    for idx, blk in enumerate(model.blocks):
        gl = blk.glial
        s_flat = s.reshape(B, T, 3 * model.n_heads)
        Nc = gl.n_clusters
        gates = gl.gate_proj(s_flat).float()
        beta = torch.sigmoid(gates[..., :Nc])    # [B, T, Nc]
        gamma = torch.sigmoid(gates[..., Nc:])   # [B, T, Nc]

        # Geometric mean gamma over time per cluster (exact effective decay per token!)
        log_g_mean = torch.log(gamma.clamp(1e-6, 1.0 - 1e-7)).mean(dim=(0, 1))  # [Nc]
        g_eff = torch.exp(log_g_mean)
        hls = -math.log(2.0) / log_g_mean.clamp(max=-1e-7)
        surv500 = torch.exp(500.0 * log_g_mean)
        surv900 = torch.exp(900.0 * log_g_mean)
        b_mean = beta.mean(dim=(0, 1))

        ew_hl = None
        if gl.n_ewald > 0 and gl.raw_lambda_fwd is not None:
            lam = F.softplus(gl.raw_lambda_fwd.float()).clamp(gl.lam_min, 5.0)
            ew_hl = round(float((math.log(2.0) / lam.min()).item()), 1)

        out_blocks.append({
            "block": idx,
            "n_clusters": Nc,
            "live_gamma_min_med_max": [
                round(float(g_eff.min().item()), 5),
                round(float(g_eff.median().item()), 5),
                round(float(g_eff.max().item()), 5),
            ],
            "live_beta_min_med_max": [
                round(float(b_mean.min().item()), 4),
                round(float(b_mean.median().item()), 4),
                round(float(b_mean.max().item()), 4),
            ],
            "median_halflife_tok": round(float(hls.median().item()), 1),
            "longest_halflife_tok": round(float(hls.max().item()), 1),
            "longest_surv_at_500tok": round(float(surv500.max().item()), 4),
            "longest_surv_at_900tok": round(float(surv900.max().item()), 4),
            "n_clusters_surv_ge10pct_at_500tok": int((surv500 >= 0.10).sum().item()),
            "ewald_max_halflife_tok": ew_hl,
        })
        h_anc = s0 if idx == 0 else s
        s, _ = blk.step_tick(s, h_anc)

    return out_blocks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1.0e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bpe_dir = os.path.join(_REPO_ROOT, "data", "wikitext103", "bpe_8192")
    meta = json.load(open(os.path.join(bpe_dir, "meta.json")))
    val_bpt = float(meta["val_bytes_per_tok"])
    train_ids = np.memmap(os.path.join(bpe_dir, "train_full_ids.bin"), dtype=np.uint16, mode="r")
    val_ids = np.fromfile(os.path.join(bpe_dir, "val_ids.bin"), dtype=np.uint16)

    out_dir = os.path.join(_REPO_ROOT, "results", "gpu", "round8", "track8a")
    os.makedirs(out_dir, exist_ok=True)

    model_name = "trotter_4x1_v21_bpe_32m"
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)

    model = build_bpe_32m_v2_model(model_name, vocab_size=BPE_VOCAB_SIZE, target_params=32_000_000, use_triton=True).to(device)
    n_params, _ = count_params(model)
    n_emb = model.embed.weight.numel()
    n_body = n_params - n_emb

    x_prof = torch.randint(16, BPE_VOCAB_SIZE, (1, 128), device=device)
    flops_info = profile_flops_per_token(model, x_prof, K=1)

    opt = make_optimizer_v2(model, lr=args.lr, weight_decay=0.01)
    # Explicit assertion: tau_out & all gate_proj.bias are in zero-WD group!
    no_wd_ids = {id(p) for p in opt.param_groups[1]["params"]}
    assert id(model.tau_out) in no_wd_ids
    for blk in model.blocks:
        assert id(blk.glial.gate_proj.bias) in no_wd_ids

    warmup = max(20, min(100, args.steps // 10))
    max_start = len(train_ids) - args.seq_len - 1

    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    step0_ce = None
    last_ce = None

    print(
        f"\n>>> [Track 8A | {model_name}] d_ff={model.d_ff} | params={n_params:,} (body={n_body:,}, tied_emb={n_emb:,}) | "
        f"FLOPs={flops_info['flops_per_tok_k']/1000.0:.2f}M/tok ({flops_info['effective_reuse']:.2f}x) | "
        f"sched={model.cluster_schedule} | RG gamma [16..4096t], sparse beta [-0.5..-2.0], lam_min={model.lam_min} | "
        f"state={(model.delta_state_floats + model.n_heads*3)*4/1024:.1f} KB | steps={args.steps} x {args.batch_size}x{args.seq_len}",
        flush=True,
    )

    model.train()
    for step in range(1, args.steps + 1):
        lr_s = (
            step / float(warmup)
            if step < warmup
            else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, args.steps - warmup)))
        )
        for pg in opt.param_groups:
            pg["lr"] = args.lr * lr_s

        starts = rng.integers(0, max_start, size=args.batch_size)
        x_np = np.stack([train_ids[s : s + args.seq_len] for s in starts], axis=0).astype(np.int64)
        y_np = np.stack([train_ids[s + 1 : s + args.seq_len + 1] for s in starts], axis=0).astype(np.int64)
        xb = torch.from_numpy(x_np).to(device, non_blocking=True)
        yb = torch.from_numpy(y_np).to(device, non_blocking=True)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            out = model(xb)
            ce = F.cross_entropy(out["logits"].reshape(-1, BPE_VOCAB_SIZE), yb.reshape(-1))
            loss = ce + 0.02 * out["rho_term"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        ce_val = float(ce.detach().item())
        if step == 1:
            step0_ce = round(ce_val, 4)
        last_ce = ce_val
        if step in (1, 20, 250, 500, 1000, 1500, args.steps):
            torch.cuda.synchronize()
            el = time.perf_counter() - t0
            tok_s = (step * args.batch_size * args.seq_len) / max(1e-3, el)
            print(
                f"  step {step:4d}/{args.steps} | ce={ce_val:.4f} (bpb~={ce_val/(math.log(2)*val_bpt):.4f}) | "
                f"tau={model.tau_out.item():.3f} | lr={args.lr*lr_s:.2e} | {tok_s/1e3:5.1f}k tok/s | {el:5.1f}s",
                flush=True,
            )

    torch.cuda.synchronize()
    train_wall_s = round(time.perf_counter() - t0, 2)
    peak_vram_mb = round(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2), 1)
    train_tok_s = round((args.steps * args.batch_size * args.seq_len) / max(0.1, train_wall_s), 1)
    model.eval()

    ckpt_path = os.path.join(out_dir, f"{model_name}_s{args.seed}.pt")
    torch.save(
        {
            "model_name": model_name,
            "vocab_size": BPE_VOCAB_SIZE,
            "n_heads": model.n_heads,
            "d_ff": model.d_ff,
            "layer_splits": model.layer_splits,
            "cluster_g": model.cluster_g,
            "d_k": model.d_k,
            "cluster_g_by_layer": [cg for cg, _ in model.cluster_schedule],
            "cluster_schedule": model.cluster_schedule,
            "lam_min": model.lam_min,
            "rg_gamma_init": True,
            "gamma_hl_range": [16.0, 4096.0],
            "beta_bias_range": [-0.5, -2.0],
            "use_tau_out": model.use_tau_out,
            "v2_copy": model.v2_copy,
            "seed": args.seed,
            "params": n_params,
            "val_bytes_per_tok": val_bpt,
            "state_dict": {k: v.detach().half().cpu() for k, v in model.state_dict().items()},
        },
        ckpt_path,
    )

    ev_1x = eval_bpe_nll(model, val_ids, val_bpt, 512, 32, device, batch_size=4, use_bf16_amp=True)
    ev_2x = eval_bpe_nll(model, val_ids, val_bpt, 1024, 24, device, batch_size=2, use_bf16_amp=True)
    ev_4x = eval_bpe_nll(model, val_ids, val_bpt, 2048, 12, device, batch_size=1, use_bf16_amp=True)
    ev_1x_fp32 = eval_bpe_nll(model, val_ids, val_bpt, 512, 32, device, batch_size=4, use_bf16_amp=False)
    ev_2x_fp32 = eval_bpe_nll(model, val_ids, val_bpt, 1024, 24, device, batch_size=2, use_bf16_amp=False)
    ev_4x_fp32 = eval_bpe_nll(model, val_ids, val_bpt, 2048, 12, device, batch_size=1, use_bf16_amp=False)
    bf16_spd = bench_silicon_speed(model, val_bpt, device, use_bf16_amp=True)

    c_rng = np.random.default_rng(6000 + args.seed)
    c_starts = c_rng.integers(max(0, len(train_ids) - 2_000_000), max_start, size=4)
    calib_x = torch.from_numpy(
        np.stack([train_ids[s : s + 512] for s in c_starts], axis=0).astype(np.int64)
    ).to(device)
    phys = run_bpe_v2_physics_audit(model, calib_x[:2])

    # Live 900-token WikiText per-block gamma/beta horizon audit!
    x_hor = torch.from_numpy(val_ids[:900].astype(np.int64)).unsqueeze(0).to(device)
    horizon_by_block = audit_live_horizon_spectrum(model, x_hor)

    quant = eval_sm89_full_1x2x4x(model, val_ids, val_bpt, calib_x, device)
    state_bytes_fp32 = int((model.delta_state_floats + model.n_heads * 3) * 4)

    row = {
        "model": model_name,
        "d_ff": model.d_ff,
        "cluster_schedule": model.cluster_schedule,
        "rg_gamma_init": True,
        "gamma_hl_range": [16.0, 4096.0],
        "beta_bias_range": [-0.5, -2.0],
        "lam_min": model.lam_min,
        "params": n_params,
        "params_body": n_body,
        "params_tied_embed": n_emb,
        "flops_per_tok_m": round(flops_info["flops_per_tok_k"] / 1000.0, 2),
        "effective_reuse": flops_info["effective_reuse"],
        "state_bytes_at_2048": state_bytes_fp32,
        "state_kb": round(state_bytes_fp32 / 1024.0, 2),
        "kv_cache_2048_mb": 0.0,
        "train_steps": args.steps,
        "train_tokens": args.steps * args.batch_size * args.seq_len,
        "train_wall_s": train_wall_s,
        "train_tok_s": train_tok_s,
        "peak_vram_mb": peak_vram_mb,
        "step0_ce": step0_ce,
        "final_train_ce": round(last_ce or 0.0, 4),
        "bf16_1x": ev_1x,
        "bf16_2x": ev_2x,
        "bf16_4x": ev_4x,
        "fp32_1x": ev_1x_fp32,
        "fp32_2x": ev_2x_fp32,
        "fp32_4x": ev_4x_fp32,
        "bf16_silicon_speed": bf16_spd,
        "physics_audit": phys,
        "horizon_by_block": horizon_by_block,
        "sm89_quant": quant,
        "ckpt_path": os.path.relpath(ckpt_path, _REPO_ROOT).replace("\\", "/"),
    }

    summary_path = os.path.join(out_dir, "track8a_bpe32m_v21_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(row, f, indent=2)

    rec = make_receipt_v2(
        sprint="round8_phase81_track8a",
        experiment="exp22_track8a_bpe32m_v21_rg_g16",
        env="rtx4060_wsl2_sm89",
        model=model_name,
        seed=args.seed,
        params_neural=n_params,
        train_seq_len=args.seq_len,
        K_train=1,
        steps=args.steps,
        wall_clock_s=train_wall_s,
        tokens_per_sec_train=train_tok_s,
        metrics={
            "val_metric_name": "bpb_subword_bpe8192",
            "val_1x": ev_1x["bpb"],
            "val_2x": ev_2x["bpb"],
            "val_4x": ev_4x["bpb"],
            "val_8x": None,
            "ood_drop_4x": round(ev_4x["bpb"] - ev_1x["bpb"], 4),
            "ppl_1x": ev_1x["ppl"],
            "ppl_2x": ev_2x["ppl"],
            "ppl_4x": ev_4x["ppl"],
            "fp32_2x_bpb": ev_2x_fp32["bpb"],
            "q15_metric": None,
            "w8a8_metric": quant["sm89_int8_pc_ptk"]["bpb"],
            "w4a4_metric": quant["sm89_t5e_bf16_pc_ptk_w4a4"]["bpb"],
            "sm89_fp8_bpb": quant["sm89_fp8"]["bpb"],
            "sm89_full_pt_w4a4_bpb": quant["sm89_full_pt_w4a4"]["bpb"],
            "sm89_t5e_bf16_pt_w4a4_bpb": quant["sm89_t5e_bf16_pt_w4a4"]["bpb"],
            "sm89_t5e_int8_pc_ptk_w4a4_bpb": quant["sm89_t5e_int8_pc_ptk_w4a4"]["bpb"],
            "silicon_bf16_B1x2048_tok_s": bf16_spd["silicon_B1x2048_tok_s"],
            "silicon_t5e_w4_B1x2048_tok_s": quant["sm89_t5e_bf16_pc_ptk_w4a4"]["silicon_B1x2048_tok_s"],
            "flops_per_tok_m": row["flops_per_tok_m"],
            "effective_reuse": row["effective_reuse"],
            "state_kb": row["state_kb"],
            "kv_cache_2048_mb": 0.0,
        },
        physics_audit={
            "s_act": phys["peak_linear_s_act"],
            "peak_bulk_s_act": phys["peak_bulk_s_act"],
            "s_resid_lower_bound": phys["peak_s_resid"],
            "peak_excess_kurtosis": phys["peak_kappa4"],
            "lyapunov_per_layer": phys["lyap_per_layer"],
            "sphere_norm_drift": phys["sphere_norm_drift"],
            "tau_out": phys["tau_out"],
            "blk0_2_surv_ge10pct_at_500tok": [hb["n_clusters_surv_ge10pct_at_500tok"] for hb in horizon_by_block[:3]],
            "blk0_3_max_halflife_tok": [hb["longest_halflife_tok"] for hb in horizon_by_block],
            "peak_vram_mb": peak_vram_mb,
        },
    )
    rec_path = os.path.join(out_dir, f"{model_name}_s{args.seed}.result_v2.json")
    save_receipt_v2(rec, rec_path)

    print(
        f"\n[DONE TRACK 8A | {model_name}] "
        f"BF16 (1x/2x/4x) = {ev_1x['bpb']:.4f}/{ev_2x['bpb']:.4f}/{ev_4x['bpb']:.4f} (PPL@2x={ev_2x['ppl']:.2f})\n"
        f"  SM89 FP8={quant['sm89_fp8']['bpb']:.4f} | INT8={quant['sm89_int8_pc_ptk']['bpb']:.4f} | "
        f"T5E-PT-W4={quant['sm89_t5e_bf16_pt_w4a4']['bpb']:.4f} | T5E-PC-W4={quant['sm89_t5e_bf16_pc_ptk_w4a4']['bpb']:.4f} | "
        f"Full-PT-W4={quant['sm89_full_pt_w4a4']['bpb']:.4f}\n"
        f"  Physics: tau={phys['tau_out']:.4f} | S_act={phys['peak_linear_s_act']:.2f} | k4={phys['peak_kappa4']:+.2f} | "
        f"lyap={phys['lyap_per_layer']}/L | norm_drift={phys['sphere_norm_drift']:.2e} | VRAM={peak_vram_mb:.1f} MB",
        flush=True,
    )
    for hb in horizon_by_block:
        print(
            f"  Horizon Blk {hb['block']} (Nc={hb['n_clusters']}): max_hl={hb['longest_halflife_tok']:7.1f}t "
            f"(surv@500={hb['longest_surv_at_500tok']:.3f}, n>=10%@500={hb['n_clusters_surv_ge10pct_at_500tok']}/{hb['n_clusters']}) | "
            f"beta={hb['live_beta_min_med_max']} | ew_hl={hb['ewald_max_halflife_tok']}t",
            flush=True,
        )
    print(f"Saved Track 8A summary -> {summary_path} & receipt -> {rec_path}", flush=True)


if __name__ == "__main__":
    main()
