"""
Experiment 1: Hierarchical EVAL mod 5 (Replication of Exp 01c + Ablations + Upgrade #1).

Runs a single model config with strict ~101K parameter parity, logs training curve,
and evaluates full diagnostics:
  - Val ID (1-5 ops)
  - OOD (7-10 ops) at K=6 and K-extrapolated (K=8, 10, 12)
  - Depth-10 (exact depth 9-10) at K=6 and K-extrapolated (K=8, 10, 12)
  - Lyapunov exponent lambda_L, Geodesic kick recovery %, Activation outliers S_act
  - Linear readout probe R^2
  - Q1.15 and per-tensor W8A8 quantization parity
"""

from __future__ import annotations
import argparse
import json
import math
import os
import time
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from benchmarks import EVAL_VOCAB_SIZE, HierarchicalEvalDataset
from models import SpinorLLGModel, LoopedTransformerModel, count_params
from optimizers import MuonHybridOptimizer
from diagnostics import (
    evaluate_eval_task,
    measure_dynamical_stability,
    quantize_model_copy,
    evaluate_w8a8,
    measure_linear_probe_r2,
)


def build_model(name: str, K: int = 6):
    """Exact ~101K parameter parity across all models (~198 KB Q1.15)."""
    if name == "looped_tf":
        return LoopedTransformerModel(EVAL_VOCAB_SIZE, 5, d_model=96, n_heads=4, d_ff=216, K=K, causal=False, pool_mode="seq")
    elif name == "looped_tf_fixpt":
        return LoopedTransformerModel(EVAL_VOCAB_SIZE, 5, d_model=96, n_heads=4, d_ff=216, K=K, causal=False, pool_mode="seq")
    elif name == "su2_local_llg":
        return SpinorLLGModel(EVAL_VOCAB_SIZE, 5, n_heads=32, d_ff=168, K=K, use_precession=True, glial_type="local", causal=False, pool_mode="seq")
    elif name == "su2_overdamped_ewald":
        return SpinorLLGModel(EVAL_VOCAB_SIZE, 5, n_heads=32, d_ff=142, K=K, use_precession=False, glial_type="ewald", causal=False, pool_mode="seq")
    elif name == "su2_sympllg_ewald":
        return SpinorLLGModel(EVAL_VOCAB_SIZE, 5, n_heads=32, d_ff=142, K=K, use_precession=True, glial_type="ewald", causal=False, pool_mode="seq")
    elif name == "su2_sympllg_nofixpt":
        return SpinorLLGModel(EVAL_VOCAB_SIZE, 5, n_heads=32, d_ff=142, K=K, use_precession=True, glial_type="ewald", causal=False, pool_mode="seq")
    elif name == "su2_sympllg_buried":
        return SpinorLLGModel(EVAL_VOCAB_SIZE, 5, n_heads=24, d_ff=96, K=K, use_precession=True, glial_type="ewald", causal=False, buried_mlp=True, buried_hidden=176, pool_mode="seq")
    elif name == "su2_sympllg_gauge":
        return SpinorLLGModel(EVAL_VOCAB_SIZE, 5, n_heads=32, d_ff=104, K=K, use_precession=True, glial_type="gauge", causal=False, pool_mode="seq")
    elif name == "su2_sympllg_ewald_muon":
        return SpinorLLGModel(EVAL_VOCAB_SIZE, 5, n_heads=32, d_ff=142, K=K, use_precession=True, glial_type="ewald", causal=False, pool_mode="seq")
    elif name == "su2_gated_llg":
        return SpinorLLGModel(EVAL_VOCAB_SIZE, 5, n_heads=32, d_ff=142, K=K, use_precession=True, torque_gated=True, glial_type="ewald", causal=False, pool_mode="seq")
    else:
        raise ValueError(f"Unknown model name: {name}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=str, required=True)
    p.add_argument("--steps", type=int, default=1200)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--K", type=int, default=6)
    p.add_argument("--lr", type=float, default=4e-3)
    p.add_argument("--lambda_fp", type=float, default=0.08)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--out_dir", type=str, default="/home/antigravity/spinor-lab/results/exp1")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--chunk_steps", type=int, default=0, help="If >0, stop & save ckpt after this many steps in this invocation.")
    args = p.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    ckpt_dir = os.path.join(args.out_dir, "ckpts")
    os.makedirs(ckpt_dir, exist_ok=True)
    ckpt_path = os.path.join(ckpt_dir, f"{args.model}_s{args.seed}.pt")

    lam_fp_target = args.lambda_fp
    if args.model in ("looped_tf", "su2_sympllg_nofixpt"):
        lam_fp_target = 0.0

    # Build datasets: ID (1-5 ops, len<=24), OOD (7-10 ops, len<=48), Depth-10 (exact depth 9-10, len<=48)
    train_ds = HierarchicalEvalDataset(50000, mode="id", max_len=24, seed=100 + args.seed)
    val_id_ds = HierarchicalEvalDataset(1000, mode="id", max_len=24, seed=2000)
    ood_ds = HierarchicalEvalDataset(1000, mode="ood_7_10", max_len=48, seed=3000)
    d10_ds = HierarchicalEvalDataset(1000, mode="depth_10", max_len=48, seed=4000)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True)
    val_id_loader = DataLoader(val_id_ds, batch_size=256, shuffle=False)
    ood_loader = DataLoader(ood_ds, batch_size=256, shuffle=False)
    d10_loader = DataLoader(d10_ds, batch_size=256, shuffle=False)

    model = build_model(args.model, K=args.K)
    n_params, kb_q15 = count_params(model)

    use_muon = (args.model == "su2_sympllg_ewald_muon")
    if use_muon:
        opt = MuonHybridOptimizer(model, lr_muon=0.02, lr_adam=args.lr, weight_decay=1e-4)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    step = 0
    history = []
    elapsed_prev = 0.0
    if args.resume and os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, weights_only=False)
        model.load_state_dict(ck["model"])
        if use_muon:
            for b, sb in zip(opt._muon_bufs, ck["muon_bufs"]):
                b.copy_(sb)
            if opt.adam_opt is not None and ck["adam_opt"] is not None:
                opt.adam_opt.load_state_dict(ck["adam_opt"])
        else:
            opt.load_state_dict(ck["opt"])
        step = ck["step"]
        history = ck["history"]
        elapsed_prev = ck["elapsed_s"]
        print(f"[{args.model}] RESUMED from step {step}/{args.steps} ({elapsed_prev:.1f}s elapsed)", flush=True)
    else:
        print(f"[{args.model}] params={n_params:,} ({kb_q15:.2f} KB Q1.15) | steps={args.steps} | lam_fp={lam_fp_target} | muon={use_muon}", flush=True)

    t_start = time.perf_counter()
    train_iter = iter(train_loader)
    warmup_steps = max(50, args.steps // 15)
    stop_step = args.steps if args.chunk_steps <= 0 else min(args.steps, step + args.chunk_steps)

    def _ce_ast(lgt, op_t, r_idx, y_root):
        b_i = torch.arange(lgt.size(0), device=lgt.device)
        c_n = F.cross_entropy(lgt.reshape(-1, 5), op_t.reshape(-1), ignore_index=-100)
        c_r = F.cross_entropy(lgt[b_i, r_idx], y_root)
        return 0.7 * c_n + 0.3 * c_r

    def _save_ckpt(cur_step: int, cur_elapsed: float):
        payload = {
            "model": model.state_dict(),
            "step": cur_step,
            "history": history,
            "elapsed_s": cur_elapsed,
        }
        if use_muon:
            payload["muon_bufs"] = [b.clone() for b in opt._muon_bufs]
            payload["adam_opt"] = opt.adam_opt.state_dict() if opt.adam_opt is not None else None
        else:
            payload["opt"] = opt.state_dict()
        torch.save(payload, ckpt_path)

    model.train()
    while step < stop_step:
        try:
            x, mask, op_targets, root_idx, y = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            x, mask, op_targets, root_idx, y = next(train_iter)

        if step < warmup_steps:
            lr_scale = float(step + 1) / float(warmup_steps)
        else:
            prog = float(step - warmup_steps) / max(1, args.steps - warmup_steps)
            lr_scale = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

        if not use_muon:
            for g in opt.param_groups:
                g["lr"] = args.lr * lr_scale

        # Anneal fixed-point contraction loss after 15% warmup so dynamics aren't pinned at step 0
        fp_ramp = min(1.0, max(0.0, (step - 0.15 * args.steps) / max(1.0, 0.25 * args.steps)))
        lam_fp = lam_fp_target * fp_ramp

        opt.zero_grad(set_to_none=True)
        out = model(x, mask=mask, K=args.K)
        ce_k = _ce_ast(out["logits"], op_targets, root_idx, y)
        ce_prev = _ce_ast(out["logits_prev"], op_targets, root_idx, y)
        ce_loss = 0.8 * ce_k + 0.2 * ce_prev
        loss = ce_loss + lam_fp * out["rho_term"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

        if use_muon:
            opt.step(lr_scale=lr_scale)
        else:
            opt.step()

        step += 1
        if step % max(300, args.steps // 4) == 0 or step == stop_step:
            elapsed = elapsed_prev + (time.perf_counter() - t_start)
            id_m = evaluate_eval_task(model, val_id_loader, K=args.K)
            ood_m = evaluate_eval_task(model, ood_loader, K=args.K)
            d10_m = evaluate_eval_task(model, d10_loader, K=args.K)
            print(
                f"[{args.model}] step {step:4d}/{args.steps} ({elapsed:5.1f}s) | "
                f"ce={ce_k.item():.3f} rho={out['rho_term'].item():.3f} | "
                f"ID={id_m['acc']:5.1f}% OOD={ood_m['acc']:5.1f}% (nd {ood_m['node_acc']:4.1f}%) "
                f"D10={d10_m['acc']:5.1f}% (nd {d10_m['node_acc']:4.1f}%)",
                flush=True,
            )
            history.append({
                "step": step,
                "elapsed_s": round(elapsed, 2),
                "train_ce": round(ce_k.item(), 4),
                "rho_term": round(out["rho_term"].item(), 5),
                "val_id_acc": round(id_m["acc"], 2),
                "ood_acc": round(ood_m["acc"], 2),
                "ood_node_acc": round(ood_m["node_acc"], 2),
                "d10_acc": round(d10_m["acc"], 2),
                "d10_node_acc": round(d10_m["node_acc"], 2),
            })
            _save_ckpt(step, elapsed)
            model.train()

    if step < args.steps:
        print(f"[{args.model}] Saved chunk checkpoint at step {step}/{args.steps}.", flush=True)
        return

    # Final Comprehensive Physics & Engineering Audit
    total_time = elapsed_prev + (time.perf_counter() - t_start)
    k_sweep = {}
    for k_eval in [4, 6, 8, 10, 12, 16]:
        id_k = evaluate_eval_task(model, val_id_loader, K=k_eval)
        ood_k = evaluate_eval_task(model, ood_loader, K=k_eval)
        d10_k = evaluate_eval_task(model, d10_loader, K=k_eval)
        k_sweep[str(k_eval)] = {
            "id_acc": round(id_k["acc"], 2),
            "ood_acc": round(ood_k["acc"], 2),
            "ood_node_acc": round(ood_k["node_acc"], 2),
            "d10_acc": round(d10_k["acc"], 2),
            "d10_node_acc": round(d10_k["node_acc"], 2),
            "rho_term": round(ood_k["rho_term"], 5),
        }

    sample_x = ood_ds.xs[:64]
    sample_mask = ood_ds.masks[:64]
    dyn = measure_dynamical_stability(model, sample_x, sample_mask, K_base=args.K, K_extra=4)
    probe_r2 = measure_linear_probe_r2(model, ood_loader, K=args.K, num_classes=5)
    q15_model = quantize_model_copy(model, bits=16)
    q15_id = evaluate_eval_task(q15_model, val_id_loader, K=args.K)["acc"]
    q15_ood = evaluate_eval_task(q15_model, ood_loader, K=args.K)["acc"]
    w8a8_ood = evaluate_w8a8(model, ood_loader, K=args.K)

    best_ood_k = max(k_sweep.items(), key=lambda kv: kv[1]["ood_acc"])
    best_d10_k = max(k_sweep.items(), key=lambda kv: kv[1]["d10_acc"])

    summary = {
        "model": args.model,
        "seed": args.seed,
        "params": n_params,
        "q15_kb": round(kb_q15, 2),
        "steps": args.steps,
        "lambda_fp": lam_fp_target,
        "train_time_s": round(total_time, 1),
        "val_id_k6": k_sweep["6"]["id_acc"],
        "ood_k6": k_sweep["6"]["ood_acc"],
        "d10_k6": k_sweep["6"]["d10_acc"],
        "ood_best_k": int(best_ood_k[0]),
        "ood_best_acc": best_ood_k[1]["ood_acc"],
        "d10_best_k": int(best_d10_k[0]),
        "d10_best_acc": best_d10_k[1]["d10_acc"],
        "k_sweep": k_sweep,
        "lyap_lambda": round(dyn["lyap_lambda"], 4),
        "kick_recovery_pct": round(dyn["kick_recovery_pct"], 2),
        "s_act": round(dyn["s_act"], 3),
        "step_delta": round(dyn["step_delta"], 5),
        "s2_norm_err": dyn["s2_norm_err"],
        "linear_probe_r2": round(probe_r2, 4),
        "q15_id_acc": round(q15_id, 2),
        "q15_ood_acc": round(q15_ood, 2),
        "delta_q15_ood": round(q15_ood - k_sweep["6"]["ood_acc"], 2),
        "w8a8_ood_acc": round(w8a8_ood, 2),
        "delta_w8a8_ood": round(w8a8_ood - k_sweep["6"]["ood_acc"], 2),
        "history": history,
    }

    out_path = os.path.join(args.out_dir, f"{args.model}_s{args.seed}.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(
        f"=== DONE [{args.model}] | ID={summary['val_id_k6']:.1f}% | "
        f"OOD@6={summary['ood_k6']:.1f}% (best@{summary['ood_best_k']}={summary['ood_best_acc']:.1f}%) | "
        f"D10@6={summary['d10_k6']:.1f}% (best@{summary['d10_best_k']}={summary['d10_best_acc']:.1f}%) | "
        f"Lyap={summary['lyap_lambda']:+.3f} Kick={summary['kick_recovery_pct']:.1f}% "
        f"S_act={summary['s_act']:.2f} R2={summary['linear_probe_r2']:.3f} "
        f"dQ15={summary['delta_q15_ood']:+.2f}% dW8A8={summary['delta_w8a8_ood']:+.2f}% ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
