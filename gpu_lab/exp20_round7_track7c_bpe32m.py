"""
Round 7 Phase 7.1 (Track 7C-1) — `32.00M` `trotter_4x1_v2_bpe_32m` Exact Track 6A Parity Shootout.

Trains & audits `trotter_4x1_v2_bpe_32m` (`g=16` `64x48` V-tiled SM 8.9 Triton Cluster-Delta +
zero-WD `tau_out` + Geodesic Identity-Transport Copy Path + Per-Head Geodesic Tethers) under
EXACT Track 6A parity (`2,000` steps x `16 x 512` on full `539.3 MB` WikiText-103 `V=8,192` BPE, seed 42):
  - `BF16` & `FP32` BPB/PPL at `1x (512)`, `2x OOD (1024)`, `4x OOD (2048)`
  - Full SM 8.9 Tensor Core quantization sweep (`FP8`, `INT8`, `T5E-PT-W4A4`, `T5E-PC/PTk-W4A4`,
    `T5E-INT8-PC-W4A4`, `Full-PT-W4A4`, `Full-PC-W4A4`, SmoothQuant `0.5/0.75`) across `1x / 2x / 4x` OOD
  - Exact `B2x1024` & `B1x2048` silicon throughput (`tok/s`, `B/s`), `651.4 KB` `O(1)` state,
    `S_act`, `S_res`, `kappa_4`, `SO(3)` kick `lambda`, `max |‖s‖-1|`, learned `tau_out`, and per-head tether stats.

Emits FP16 checkpoint + Schema v2.0 receipt + summary JSON to `results/gpu/round7/track7c/`.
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

from models import count_params, normalize_s2  # noqa: E402
from cloud_lab.audit_round4_smoothquant import calibrate_linear_act_absmax  # noqa: E402
from cloud_lab.exp14_stacked_loop_flop_parity import profile_flops_per_token  # noqa: E402
from cloud_lab.receipt_v2 import make_receipt_v2, save_receipt_v2  # noqa: E402
from gpu_lab.bpe_models_r6 import BPE_VOCAB_SIZE, convert_bpe_to_sm89  # noqa: E402
from gpu_lab.bpe_models_r7 import build_bpe_32m_v2_model, make_optimizer_v2  # noqa: E402
from gpu_lab.exp18_round6_track6a_bpe32m import (  # noqa: E402
    _eval_sq_bpe,
    bench_silicon_speed,
    eval_bpe_nll,
)


@torch.no_grad()
def run_bpe_v2_physics_audit(model: nn.Module, x_sample: torch.Tensor) -> Dict[str, Any]:
    """Measure peak S_act, SmoothQuant floor S_resid, excess kurtosis kappa_4, exact v2 SO(3) kick, and v2 params."""
    model.eval()
    stats: Dict[str, Dict[str, float]] = {}
    hooks = []

    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear):
            def _h(_m, inp, _n=name):
                if inp and torch.is_tensor(inp[0]) and inp[0].is_floating_point():
                    xf = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
                    rms = float(xf.pow(2).mean().sqrt().clamp_min(1e-8).item())
                    s_act = float(xf.abs().amax().item() / rms)
                    col_max = xf.abs().amax(dim=0).clamp_min(1e-8)
                    s_resid = float((xf / col_max[None, :]).pow(2).mean().clamp_min(1e-12).rsqrt().item())
                    xc = xf - xf.mean()
                    var = float(xc.pow(2).mean().clamp_min(1e-8).item())
                    kurt = float((xc.pow(4).mean().item() / (var * var)) - 3.0)
                    prev = stats.get(_n)
                    if prev is None or s_act > prev["s_act"]:
                        stats[_n] = {"s_act": round(s_act, 3), "s_resid": round(s_resid, 3), "kurtosis": round(kurt, 2)}
            hooks.append(mod.register_forward_pre_hook(_h))
    try:
        out = model(x_sample, return_state=True)
    finally:
        for h in hooks:
            h.remove()

    worst_sact = max(stats.items(), key=lambda kv: kv[1]["s_act"])
    worst_sresid = max(stats.items(), key=lambda kv: kv[1]["s_resid"])
    worst_kurt = max(stats.items(), key=lambda kv: kv[1]["kurtosis"])
    bulk_items = [(k, v) for k, v in stats.items() if k != "readout"]
    worst_bulk_sact = max(bulk_items, key=lambda kv: kv[1]["s_act"])
    worst_bulk_kurt = max(bulk_items, key=lambda kv: kv[1]["kurtosis"])

    state = out["state"].float()
    st_rms = float(state.pow(2).mean().sqrt().clamp_min(1e-8).item())
    state_s_act = round(float(state.abs().amax().item() / st_rms), 3)

    # Exact SO(3) tangent kick (eps=0.05) using v2's exact Layer-0 anchor s0 = normalize_s2(h_emb)!
    B, T = x_sample.shape
    h_emb = model.embed(x_sample).reshape(B, T, model.n_heads, 3).float()
    s0 = normalize_s2(h_emb)
    gen = torch.Generator(device=s0.device).manual_seed(42)
    noise = torch.randn(s0.shape, generator=gen, device=s0.device)
    noise = noise - (noise * s0).sum(dim=-1, keepdim=True) * s0
    noise = noise / noise.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    s_a = s0.clone()
    s_b = normalize_s2(s0 + 0.05 * noise)
    d0 = max(1e-9, float(torch.acos((s_b * s_a).sum(dim=-1).clamp(-1.0, 1.0)).mean().item()))
    kick_ratios = []
    max_norm_drift = 0.0
    for idx, blk in enumerate(model.blocks):
        h_anc_a = s0 if idx == 0 else s_a
        h_anc_b = s0 if idx == 0 else s_b
        s_a, _ = blk.step_tick(s_a, h_anc_a)
        s_b, _ = blk.step_tick(s_b, h_anc_b)
        max_norm_drift = max(max_norm_drift, float((s_a.norm(dim=-1) - 1.0).abs().max().item()))
        dl = max(1e-9, float(torch.acos((s_b * s_a).sum(dim=-1).clamp(-1.0, 1.0)).mean().item()))
        kick_ratios.append(round(dl / d0, 4))
    lyap_per_layer = round(math.log(max(1e-9, kick_ratios[-1])) / float(len(model.blocks)), 4)

    # Collect learned v2 physics parameters (tau_out, per-head ext_sp/ext_loc, v_id_skip, alpha_sp_res)
    tau_out_val = round(float(model.tau_out.item()), 4) if model.tau_out is not None else 1.0
    layer_v2_params = []
    for idx, blk in enumerate(model.blocks):
        esp = blk.ext_sp.detach().float().reshape(-1)
        eloc = blk.ext_loc.detach().float().reshape(-1)
        layer_v2_params.append({
            "layer": idx,
            "ext_sp_min": round(float(esp.min().item()), 4),
            "ext_sp_mean": round(float(esp.mean().item()), 4),
            "ext_sp_max": round(float(esp.max().item()), 4),
            "ext_loc_min": round(float(eloc.min().item()), 4),
            "ext_loc_mean": round(float(eloc.mean().item()), 4),
            "ext_loc_max": round(float(eloc.max().item()), 4),
            "v_id_skip": round(float(blk.glial.v_id_skip.item()), 4) if blk.glial.v_id_skip is not None else None,
            "alpha_sp_res": round(float(blk.glial.alpha_sp_res.item()), 4) if blk.glial.alpha_sp_res is not None else None,
        })

    return {
        "state_s_act": state_s_act,
        "peak_linear_s_act": worst_sact[1]["s_act"],
        "peak_linear_s_act_layer": worst_sact[0],
        "peak_bulk_s_act": worst_bulk_sact[1]["s_act"],
        "peak_bulk_s_act_layer": worst_bulk_sact[0],
        "peak_s_resid": worst_sresid[1]["s_resid"],
        "peak_s_resid_layer": worst_sresid[0],
        "peak_kappa4": worst_kurt[1]["kurtosis"],
        "peak_kappa4_layer": worst_kurt[0],
        "peak_bulk_kappa4": worst_bulk_kurt[1]["kurtosis"],
        "lyap_per_layer": lyap_per_layer,
        "kick_ratios_by_layer": kick_ratios,
        "sphere_norm_drift": max_norm_drift,
        "tau_out": tau_out_val,
        "layer_v2_params": layer_v2_params,
    }


def eval_sm89_full_1x2x4x(
    model: nn.Module,
    val_ids: np.ndarray,
    val_bpt: float,
    calib_x: torch.Tensor,
    device: torch.device,
) -> Dict[str, Any]:
    """Complete SM 8.9 quantization sweep across 1x (512), 2x OOD (1024), and 4x OOD (2048) + SmoothQuant!"""
    res: Dict[str, Any] = {}
    modes = [
        ("sm89_fp8",                  "fp8",         "same",        True),
        ("sm89_int8_pc_ptk",          "int8_pc_ptk", "same",        True),
        ("sm89_full_pt_w4a4",         "int4_pt",     "same",        True),
        ("sm89_full_pc_ptk_w4a4",     "int4_pc_ptk", "same",        False),
        ("sm89_t5e_bf16_pt_w4a4",     "int4_pt",     "bf16",        True),
        ("sm89_t5e_bf16_pc_ptk_w4a4", "int4_pc_ptk", "bf16",        True),
        ("sm89_t5e_int8_pc_ptk_w4a4", "int4_pc_ptk", "int8_pc_ptk", False),
    ]
    for label, bulk_mode, bnd_mode, eval_all_ctx in modes:
        qm = convert_bpe_to_sm89(model, bulk_mode=bulk_mode, boundary_mode=bnd_mode).to(device).eval()
        ev_2x = eval_bpe_nll(qm, val_ids, val_bpt, 1024, 24, device, batch_size=2, use_bf16_amp=True)
        spd = bench_silicon_speed(qm, val_bpt, device, use_bf16_amp=True)
        row: Dict[str, Any] = {**ev_2x, **spd}
        if eval_all_ctx:
            ev_1x = eval_bpe_nll(qm, val_ids, val_bpt, 512, 32, device, batch_size=4, use_bf16_amp=True)
            ev_4x = eval_bpe_nll(qm, val_ids, val_bpt, 2048, 12, device, batch_size=1, use_bf16_amp=True)
            row["bpb_1x"] = ev_1x["bpb"]
            row["ppl_1x"] = ev_1x["ppl"]
            row["bpb_2x"] = ev_2x["bpb"]
            row["ppl_2x"] = ev_2x["ppl"]
            row["bpb_4x"] = ev_4x["bpb"]
            row["ppl_4x"] = ev_4x["ppl"]
        res[label] = row
        del qm
        torch.cuda.empty_cache()

    act_max = calibrate_linear_act_absmax(model, calib_x, K=1)
    for sq_a, tag in [(0.5, "sq05"), (0.75, "sq075")]:
        res[f"{tag}_full_pc_ptk_w4a4"] = _eval_sq_bpe(
            model, val_ids, val_bpt, act_max, sq_a, False, device, seq_len_eval=1024, n_seqs=24, batch_size=2
        )
        res[f"{tag}_t5e_bf16_pc_ptk_w4a4"] = _eval_sq_bpe(
            model, val_ids, val_bpt, act_max, sq_a, True, device, seq_len_eval=1024, n_seqs=24, batch_size=2
        )
        torch.cuda.empty_cache()
    return res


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

    out_dir = os.path.join(_REPO_ROOT, "results", "gpu", "round7", "track7c")
    os.makedirs(out_dir, exist_ok=True)

    model_name = "trotter_4x1_v2_bpe_32m"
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
    warmup = max(20, min(100, args.steps // 10))
    max_start = len(train_ids) - args.seq_len - 1

    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    step0_ce = None
    last_ce = None

    print(
        f"\n>>> [Track 7C-1 | {model_name}] d_ff={model.d_ff} | params={n_params:,} (body={n_body:,}, tied_emb={n_emb:,}) | "
        f"FLOPs={flops_info['flops_per_tok_k']/1000.0:.2f}M/tok ({flops_info['effective_reuse']:.2f}x) | "
        f"g={model.cluster_g} (dk={model.d_k}, dv={3*model.cluster_g}, state={(model.delta_state_floats + model.n_heads*3)*4/1024:.1f} KB) | "
        f"steps={args.steps} x {args.batch_size}x{args.seq_len}",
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
            "use_tau_out": model.use_tau_out,
            "v2_copy": model.v2_copy,
            "seed": args.seed,
            "params": n_params,
            "val_bytes_per_tok": val_bpt,
            "state_dict": {k: v.detach().half().cpu() for k, v in model.state_dict().items()},
        },
        ckpt_path,
    )

    # Full 1x / 2x / 4x OOD evaluation in BF16 AND FP32!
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

    quant = eval_sm89_full_1x2x4x(model, val_ids, val_bpt, calib_x, device)
    state_bytes_fp32 = int((model.delta_state_floats + model.n_heads * 3) * 4)

    row = {
        "model": model_name,
        "d_ff": model.d_ff,
        "cluster_g": model.cluster_g,
        "d_k": model.d_k,
        "d_v": 3 * model.cluster_g,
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
        "train_bytes_s": round(train_tok_s * val_bpt, 1),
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
        "sm89_quant": quant,
        "ckpt_path": os.path.relpath(ckpt_path, _REPO_ROOT).replace("\\", "/"),
    }

    summary_path = os.path.join(out_dir, "track7c_bpe32m_v2_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(row, f, indent=2)

    rec = make_receipt_v2(
        sprint="round7_phase71_track7c",
        experiment="exp20_track7c_bpe32m_v2_trotter_g16",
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
            "sm89_full_pt_w4a4_1x": quant["sm89_full_pt_w4a4"]["bpb_1x"],
            "sm89_full_pt_w4a4_4x": quant["sm89_full_pt_w4a4"]["bpb_4x"],
            "sm89_full_pc_ptk_w4a4_bpb": quant["sm89_full_pc_ptk_w4a4"]["bpb"],
            "sm89_t5e_bf16_pt_w4a4_bpb": quant["sm89_t5e_bf16_pt_w4a4"]["bpb"],
            "sm89_t5e_bf16_pt_w4a4_1x": quant["sm89_t5e_bf16_pt_w4a4"]["bpb_1x"],
            "sm89_t5e_bf16_pt_w4a4_4x": quant["sm89_t5e_bf16_pt_w4a4"]["bpb_4x"],
            "sm89_t5e_bf16_pc_ptk_w4a4_1x": quant["sm89_t5e_bf16_pc_ptk_w4a4"]["bpb_1x"],
            "sm89_t5e_bf16_pc_ptk_w4a4_4x": quant["sm89_t5e_bf16_pc_ptk_w4a4"]["bpb_4x"],
            "sm89_t5e_int8_pc_ptk_w4a4_bpb": quant["sm89_t5e_int8_pc_ptk_w4a4"]["bpb"],
            "sq05_t5e_bf16_w4a4_bpb": quant["sq05_t5e_bf16_pc_ptk_w4a4"]["bpb"],
            "silicon_bf16_B1x2048_tok_s": bf16_spd["silicon_B1x2048_tok_s"],
            "silicon_bf16_B1x2048_bytes_s": bf16_spd["silicon_B1x2048_bytes_s"],
            "silicon_t5e_w4_B1x2048_tok_s": quant["sm89_t5e_bf16_pc_ptk_w4a4"]["silicon_B1x2048_tok_s"],
            "silicon_t5e_w4_B1x2048_bytes_s": quant["sm89_t5e_bf16_pc_ptk_w4a4"]["silicon_B1x2048_bytes_s"],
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
            "peak_vram_mb": peak_vram_mb,
        },
    )
    rec_path = os.path.join(out_dir, f"{model_name}_s{args.seed}.result_v2.json")
    save_receipt_v2(rec, rec_path)

    print(
        f"\n[DONE TRACK 7C-1 | {model_name}] "
        f"BF16 (1x/2x/4x) = {ev_1x['bpb']:.4f}/{ev_2x['bpb']:.4f}/{ev_4x['bpb']:.4f} (PPL@2x={ev_2x['ppl']:.2f}) | "
        f"FP32 (1x/2x/4x) = {ev_1x_fp32['bpb']:.4f}/{ev_2x_fp32['bpb']:.4f}/{ev_4x_fp32['bpb']:.4f}\n"
        f"  SM89 FP8={quant['sm89_fp8']['bpb']:.4f} | INT8={quant['sm89_int8_pc_ptk']['bpb']:.4f} | "
        f"T5E-PT-W4 (1x/2x/4x)={quant['sm89_t5e_bf16_pt_w4a4']['bpb_1x']:.4f}/{quant['sm89_t5e_bf16_pt_w4a4']['bpb']:.4f}/{quant['sm89_t5e_bf16_pt_w4a4']['bpb_4x']:.4f} | "
        f"T5E-PC-W4 (1x/2x/4x)={quant['sm89_t5e_bf16_pc_ptk_w4a4']['bpb_1x']:.4f}/{quant['sm89_t5e_bf16_pc_ptk_w4a4']['bpb']:.4f}/{quant['sm89_t5e_bf16_pc_ptk_w4a4']['bpb_4x']:.4f} | "
        f"Full-PT-W4 (1x/2x/4x)={quant['sm89_full_pt_w4a4']['bpb_1x']:.4f}/{quant['sm89_full_pt_w4a4']['bpb']:.4f}/{quant['sm89_full_pt_w4a4']['bpb_4x']:.4f}\n"
        f"  Speed B1x2048: BF16={bf16_spd['silicon_B1x2048_tok_s']/1e3:.1f}k tok/s | T5E-W4={quant['sm89_t5e_bf16_pc_ptk_w4a4']['silicon_B1x2048_tok_s']/1e3:.1f}k tok/s ({quant['sm89_t5e_bf16_pc_ptk_w4a4']['silicon_B1x2048_bytes_s']/1e3:.1f}k B/s)\n"
        f"  Physics: tau_out={phys['tau_out']:.4f} | S_act={phys['peak_linear_s_act']:.2f} (bulk={phys['peak_bulk_s_act']:.2f}) | "
        f"k4={phys['peak_kappa4']:+.2f} | lyap={phys['lyap_per_layer']}/L | norm_drift={phys['sphere_norm_drift']:.2e} | state={row['state_kb']:.1f} KB | VRAM={peak_vram_mb:.1f} MB",
        flush=True,
    )
    print(f"Saved Track 7C-1 summary -> {summary_path} & receipt -> {rec_path}", flush=True)


if __name__ == "__main__":
    main()
