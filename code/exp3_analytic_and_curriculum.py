"""
Experiments 3B (#1) & 4 (#3):
  - Mode 'analytic_f0': Replaces learned spatial stencils & Ewald decay rates with
      analytical physics basis f0_frozen (0-param D_1-parity J1-J2 star, 2-hop bridge,
      antisymmetric d/dx + frozen log-spaced continuum Green's functions) + tiny
      scalar-weighted raw_delta_ residual, testing Cirnosad's analytical layer stripping!
  - Mode 'curriculum': Runs Cirnosad's exact Dec-23 "Train to Stiffness Before
      Crystallising" 4-way controlled experiment on Hierarchical EVAL mod 5:
        * control         : uniform 1-5 ops throughout (no crystallization)
        * varA_before     : easy (1-2 ops) -> ramp to hard (1-5 ops) BEFORE crystallizing
                            micro glial core at stiffness point (step 600), warm top layer!
        * varA_after      : easy (1-2 ops) until crystallization (step 600), THEN hard (1-5 ops)
                            AFTER crystallization (direct falsification test of his warning!)
        * varB_sprinkled  : easy->hard ramp with hardest (5-op) examples sprinkled throughout
                            before crystallization at step 600
        * varC_hard_only  : hardest (4-5 ops) from step 0 -> crystallize at step 600

All variants use SU(2)-Overdamped+Ewald at identical ~101K parameter parity and
identical evaluation suites (ID 1-5 ops, OOD 7-10 ops, Depth-10, K=4..16, physics audit).
"""

from __future__ import annotations
import argparse
import json
import math
import os
import random
import time
from typing import Dict, List
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from benchmarks import EVAL_VOCAB_SIZE, HierarchicalEvalDataset, generate_expr_by_ops, EVAL_VOCAB
from models import SpinorLLGModel, EwaldGlialField, count_params
from diagnostics import (
    evaluate_eval_task,
    measure_dynamical_stability,
    quantize_model_copy,
    evaluate_w8a8,
    measure_linear_probe_r2,
)


class AnalyticStrippedEwaldField(nn.Module):
    """Zero-parameter analytical physics propagator f0_frozen + optional tiny raw_delta_ residual.

    Replaces the learned 5-tap depthwise conv (480 params) and learned Ewald decay
    rates (64 params) with:
      1. f0_frozen: fixed analytical 1D D_1-parity physics stencils:
           b0 = J1-J2 frustrated star   [-0.25, +0.65, 0.0, +0.65, -0.25] (norm)
           b1 = 2-hop symmetric bridge  [+0.65, +0.25, 0.0, +0.25, +0.65] (norm)
           b2 = antisymmetric d/dx      [+0.45, +0.55, 0.0, -0.55, -0.45] (norm)
         Each head picks ONE fixed analytical mode (0 spatial params) scaled by a
         single learnable scalar per mode (3 scalars total!) + optional tiny raw_delta_.
      2. Frozen continuum Ewald Green's function rates lambda_h = logspace(-2.2, 0.2, H).
    """
    def __init__(self, n_heads: int, use_raw_delta: bool = True):
        super().__init__()
        self.n_heads = n_heads
        self.use_raw_delta = use_raw_delta
        d = 3 * n_heads

        # Construct orthonormalized analytical 3-mode 1D physics basis [3, 5]
        raw_b = torch.tensor([
            [-0.25, 0.65, 0.0, 0.65, -0.25],   # Mode 0: J1-J2 star (even)
            [0.65, 0.25, 0.0, 0.25, 0.65],     # Mode 1: 2-hop bridge (even)
            [0.45, 0.55, 0.0, -0.55, -0.45],   # Mode 2: antisymmetric d/dx (odd)
        ], dtype=torch.float32)
        Q, _ = torch.linalg.qr(raw_b.T)
        basis = Q.T  # [3, 5] orthonormal

        # Assign analytical basis cyclically across channels as f0_frozen [3H, 1, 5]
        f0 = torch.stack([basis[c % 3] for c in range(d)], dim=0).unsqueeze(1)
        self.register_buffer("f0_frozen", f0)  # ZERO learned parameters!
        # Single scalar gain per mode (only 3 parameters total!)
        self.mode_gain = nn.Parameter(torch.full((3,), 0.35))
        # Optional tiny residual raw_delta_ (initialized at 0)
        if use_raw_delta:
            self.raw_delta_ = nn.Parameter(torch.zeros(d, 1, 5))
        else:
            self.register_buffer("raw_delta_", torch.zeros(d, 1, 5))

        # Frozen log-spaced continuum Green's function rates (0 learned decay params!)
        rates = torch.logspace(-2.2, 0.2, n_heads)
        self.register_buffer("lambda_fwd", rates.clone())
        self.register_buffer("lambda_bwd", rates.clone())

        # Input-gated current emission (kept same as EwaldGlialField for fair core comparison)
        self.j_proj = nn.Linear(d, d, bias=False)
        self.emit_gate = nn.Linear(d, n_heads, bias=True)
        nn.init.zeros_(self.emit_gate.bias)
        self.branch_mix = nn.Parameter(torch.full((n_heads, 3), 1.0 / 3.0))

    def _exp_green_conv(self, j: torch.Tensor, lam: torch.Tensor, reverse: bool = False) -> torch.Tensor:
        B, T, H, _ = j.shape
        idx = torch.arange(T, device=j.device, dtype=j.dtype)
        dist = idx[:, None] - idx[None, :]
        mask_tril = (dist >= 0).to(j.dtype)
        dist_pos = dist.clamp_min(0.0)
        G = torch.exp(-lam[:, None, None] * dist_pos[None, :, :]) * mask_tril[None, :, :]
        j_use = torch.flip(j, dims=[1]) if reverse else j
        j_hb = j_use.permute(2, 1, 0, 3).reshape(H, T, B * 3)
        out_hb = torch.bmm(G, j_hb)
        out = out_hb.reshape(H, T, B, 3).permute(2, 1, 0, 3)
        return torch.flip(out, dims=[1]) if reverse else out

    def forward(self, s: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        B, T, H, _ = s.shape
        d = 3 * H
        s_m = s * mask[:, :, None, None] if mask is not None else s
        s_flat = s_m.reshape(B, T, d)

        # Effective spatial kernel: f0_frozen * mode_gain + 0.1 * raw_delta_
        gains = self.mode_gain[torch.arange(d, device=s.device) % 3][:, None, None]
        w_eff = gains * self.f0_frozen + 0.1 * self.raw_delta_
        x_c = F.pad(s_flat.transpose(1, 2), (2, 2))
        short = F.conv1d(x_c, w_eff, groups=d).transpose(1, 2).reshape(B, T, H, 3)

        emit = torch.sigmoid(self.emit_gate(s_flat))
        j = (self.j_proj(s_flat).reshape(B, T, H, 3)) * emit.unsqueeze(-1)
        if mask is not None:
            j = j * mask[:, :, None, None]

        fwd = self._exp_green_conv(j, self.lambda_fwd, reverse=False)
        bwd = self._exp_green_conv(j, self.lambda_bwd, reverse=True)
        out = (
            self.branch_mix[None, None, :, 0:1] * short
            + self.branch_mix[None, None, :, 1:2] * fwd
            + self.branch_mix[None, None, :, 2:3] * bwd
        )
        if mask is not None:
            out = out * mask[:, :, None, None]
        return out


class OpsPoolDataset(Dataset):
    """Generates Hierarchical EVAL mod 5 trees with exact specified op-count pool."""
    def __init__(self, n_samples: int, ops_choices: List[int], max_len: int = 24, seed: int = 42):
        rng = random.Random(seed)
        xs, masks, op_t, r_idx, ys = [], [], [], [], []
        for _ in range(n_samples):
            n_ops = rng.choice(ops_choices)
            toks, targets, root_i, val, _ = generate_expr_by_ops(rng, n_ops)
            while len(toks) > max_len:
                toks, targets, root_i, val, _ = generate_expr_by_ops(rng, n_ops)
            ids = [EVAL_VOCAB[t] for t in toks]
            L = len(ids)
            pad = max_len - L
            xs.append(ids + [0] * pad)
            masks.append([1.0] * L + [0.0] * pad)
            op_t.append(targets + [-100] * pad)
            r_idx.append(root_i)
            ys.append(val)
        self.xs = torch.tensor(xs, dtype=torch.long)
        self.masks = torch.tensor(masks, dtype=torch.float32)
        self.op_targets = torch.tensor(op_t, dtype=torch.long)
        self.root_idx = torch.tensor(r_idx, dtype=torch.long)
        self.ys = torch.tensor(ys, dtype=torch.long)

    def __len__(self):
        return len(self.ys)

    def __getitem__(self, i):
        return self.xs[i], self.masks[i], self.op_targets[i], self.root_idx[i], self.ys[i]


def crystallize_micro_layer(model: SpinorLLGModel):
    """Cirnosad's 'stacked crystallisation with warm layer on top':
    Crystallizes the learned spatial micro propagator (short_conv -> top-3 SVD f0_frozen
    and freezes micro glial propagator weights & Ewald decay spectrum), while leaving
    the top spin-exchange + readout layer warm and trainable!
    """
    with torch.no_grad():
        if hasattr(model.glial, "short_conv"):
            W = model.glial.short_conv.weight.data.squeeze(1)
            U, S, Vh = torch.linalg.svd(W.float(), full_matrices=False)
            # Snap stencil onto its clean rank-3 crystallized eigenmodes!
            W_cryst = (U[:, :3] * S[:3]) @ Vh[:3, :]
            model.glial.short_conv.weight.data.copy_(W_cryst.unsqueeze(1))
            model.glial.short_conv.weight.requires_grad_(False)
        for pname in ("raw_lambda_fwd", "raw_lambda_bwd"):
            if hasattr(model.glial, pname):
                getattr(model.glial, pname).requires_grad_(False)
        # Keep top exchange (in_fuse, out_field, linear_ex), readout, and alpha warm!


def run_experiment(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    # Identical validation suites to Exp 1!
    val_id_ds = HierarchicalEvalDataset(1000, mode="id", max_len=24, seed=2000)
    ood_ds = HierarchicalEvalDataset(1000, mode="ood_7_10", max_len=48, seed=3000)
    d10_ds = HierarchicalEvalDataset(1000, mode="depth_10", max_len=48, seed=4000)
    val_id_loader = DataLoader(val_id_ds, batch_size=256, shuffle=False)
    ood_loader = DataLoader(ood_ds, batch_size=256, shuffle=False)
    d10_loader = DataLoader(d10_ds, batch_size=256, shuffle=False)

    # Build SU(2)-Overdamped+Ewald backbone (our Exp 1 champion)
    model = SpinorLLGModel(
        EVAL_VOCAB_SIZE, 5, n_heads=32, d_ff=142, K=args.K,
        use_precession=False, glial_type="ewald", causal=False, pool_mode="seq",
    )
    if args.variant == "analytic_f0_pure":
        model.glial = AnalyticStrippedEwaldField(32, use_raw_delta=False)
    elif args.variant == "analytic_f0_delta":
        model.glial = AnalyticStrippedEwaldField(32, use_raw_delta=True)

    n_params, kb_q15 = count_params(model)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    # Build curriculum pools (all strictly within 1-5 ops ID range!)
    ds_all  = OpsPoolDataset(30000, [1, 2, 3, 4, 5], max_len=24, seed=100 + args.seed)
    ds_easy = OpsPoolDataset(15000, [1, 2], max_len=24, seed=200 + args.seed)
    ds_med  = OpsPoolDataset(15000, [2, 3, 4], max_len=24, seed=300 + args.seed)
    ds_hard = OpsPoolDataset(20000, [4, 5], max_len=24, seed=400 + args.seed)
    ds_spr  = OpsPoolDataset(20000, [1, 2, 2, 5], max_len=24, seed=500 + args.seed)  # easy + sprinkled 5-op

    loaders = {
        "all": DataLoader(ds_all, batch_size=args.batch_size, shuffle=True, drop_last=True),
        "easy": DataLoader(ds_easy, batch_size=args.batch_size, shuffle=True, drop_last=True),
        "med": DataLoader(ds_med, batch_size=args.batch_size, shuffle=True, drop_last=True),
        "hard": DataLoader(ds_hard, batch_size=args.batch_size, shuffle=True, drop_last=True),
        "spr": DataLoader(ds_spr, batch_size=args.batch_size, shuffle=True, drop_last=True),
    }
    iters = {k: iter(v) for k, v in loaders.items()}

    def get_batch(pool_key: str):
        try:
            return next(iters[pool_key])
        except StopIteration:
            iters[pool_key] = iter(loaders[pool_key])
            return next(iters[pool_key])

    cryst_step = args.steps // 2  # step 600
    crystallized = False

    print(f"[{args.variant}] params={n_params:,} ({kb_q15:.1f} KB) | steps={args.steps} | cryst_step={cryst_step}", flush=True)
    t0 = time.perf_counter()
    warmup = max(60, args.steps // 12)
    history = []

    for step in range(1, args.steps + 1):
        # Trigger crystallization at step 600 for curriculum variants
        if step == cryst_step + 1 and args.variant in ("varA_before", "varA_after", "varB_sprinkled", "varC_hard_only"):
            crystallize_micro_layer(model)
            crystallized = True
            print(f"[{args.variant}] *** CRYSTALLIZED micro spatial/Ewald layer at step {step-1} (warm top layer continues) ***", flush=True)

        # Select data difficulty according to variant
        if args.variant in ("control", "analytic_f0_pure", "analytic_f0_delta"):
            pool = "all"
        elif args.variant == "varA_before":
            # Easy -> Med -> Hard BEFORE crystallization (steps 1..600), then full mix 1..5
            if step <= 200:
                pool = "easy"
            elif step <= 400:
                pool = "med"
            elif step <= cryst_step:
                pool = "hard"
            else:
                pool = "all"
        elif args.variant == "varA_after":
            # Cirnosad's anti-pattern: stay Easy until crystallization, ONLY introduce Hard AFTER!
            if step <= cryst_step:
                pool = "easy"
            else:
                pool = "all"
        elif args.variant == "varB_sprinkled":
            # Easy + hardest sprinkled throughout before crystallization, then full mix
            if step <= 300:
                pool = "spr"
            elif step <= cryst_step:
                pool = "all"
            else:
                pool = "all"
        elif args.variant == "varC_hard_only":
            # Hardest (4-5 ops) from step 0 -> crystallize -> continue hard
            pool = "hard"
        else:
            raise ValueError(args.variant)

        model.train()
        x, mask, op_targets, root_idx, y = get_batch(pool)

        lr_scale = step / warmup if step < warmup else 0.05 + 0.95 * 0.5 * (
            1.0 + math.cos(math.pi * (step - warmup) / max(1, args.steps - warmup))
        )
        for g in opt.param_groups:
            g["lr"] = args.lr * lr_scale

        # Ramp fixed-point loss smoothly after 15% of steps
        ramp_start = int(0.15 * args.steps)
        ramp_end = int(0.40 * args.steps)
        fp_mult = 0.0 if step < ramp_start else min(1.0, (step - ramp_start) / max(1, ramp_end - ramp_start))
        lam_fp = args.lambda_fp * fp_mult

        opt.zero_grad(set_to_none=True)
        out = model(x, mask=mask, K=args.K)
        logits = out["logits"]
        ce_k = F.cross_entropy(logits.reshape(-1, 5), op_targets.reshape(-1), ignore_index=-100)
        ce_prev = F.cross_entropy(out["logits_prev"].reshape(-1, 5), op_targets.reshape(-1), ignore_index=-100)
        ce = 0.8 * ce_k + 0.2 * ce_prev
        loss = ce + lam_fp * out["rho_term"]
        if args.variant == "analytic_f0_delta":
            loss = loss + 1e-3 * model.glial.raw_delta_.pow(2).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % 300 == 0 or step == args.steps:
            ev_id = evaluate_eval_task(model, val_id_loader, K=args.K)
            ev_ood = evaluate_eval_task(model, ood_loader, K=args.K)
            ev_d10 = evaluate_eval_task(model, d10_loader, K=args.K)
            rec = {
                "step": step,
                "elapsed_s": round(time.perf_counter() - t0, 1),
                "crystallized": crystallized,
                "rho_term": round(out["rho_term"].item(), 5),
                "val_id_acc": round(ev_id["acc"], 2),
                "ood_acc": round(ev_ood["acc"], 2),
                "ood_node_acc": round(ev_ood["node_acc"], 2),
                "d10_acc": round(ev_d10["acc"], 2),
                "d10_node_acc": round(ev_d10["node_acc"], 2),
            }
            history.append(rec)
            print(
                f"[{args.variant}] step {step:4d}/{args.steps} ({rec['elapsed_s']:5.1f}s) | "
                f"rho={rec['rho_term']:.4f} | ID={rec['val_id_acc']:5.1f}% | "
                f"OOD={rec['ood_acc']:5.1f}% (nd {rec['ood_node_acc']:5.1f}%) | "
                f"D10={rec['d10_acc']:5.1f}% (nd {rec['d10_node_acc']:5.1f}%)",
                flush=True,
            )

    # Full K-sweep & diagnostics
    k_sweep = {}
    for k_eval in [4, 6, 8, 10, 12, 16]:
        ev_id = evaluate_eval_task(model, val_id_loader, K=k_eval)
        ev_ood = evaluate_eval_task(model, ood_loader, K=k_eval)
        ev_d10 = evaluate_eval_task(model, d10_loader, K=k_eval)
        k_sweep[str(k_eval)] = {
            "id_acc": round(ev_id["acc"], 2),
            "ood_acc": round(ev_ood["acc"], 2),
            "ood_node_acc": round(ev_ood["node_acc"], 2),
            "d10_acc": round(ev_d10["acc"], 2),
            "d10_node_acc": round(ev_d10["node_acc"], 2),
        }

    best_ood_k = max([4, 6, 8, 10, 12, 16], key=lambda k: k_sweep[str(k)]["ood_acc"])
    dyn = measure_dynamical_stability(model, ood_ds.xs[:32], ood_ds.masks[:32], K_base=args.K, K_extra=6)
    probe_r2 = measure_linear_probe_r2(model, ood_loader, K=args.K)
    q15 = quantize_model_copy(model, bits=16)
    q15_ood = evaluate_eval_task(q15, ood_loader, K=args.K)["node_acc"]

    res = {
        "variant": args.variant,
        "params": n_params,
        "q15_kb": round(kb_q15, 2),
        "train_time_s": round(time.perf_counter() - t0, 1),
        "val_id_k6": k_sweep["6"]["id_acc"],
        "val_id_k8": k_sweep["8"]["id_acc"],
        "ood_node_k6": k_sweep["6"]["ood_node_acc"],
        "ood_node_k16": k_sweep["16"]["ood_node_acc"],
        "ood_root_k6": k_sweep["6"]["ood_acc"],
        "ood_root_best": k_sweep[str(best_ood_k)]["ood_acc"],
        "ood_root_best_k": best_ood_k,
        "d10_node_k6": k_sweep["6"]["d10_node_acc"],
        "d10_root_k6": k_sweep["6"]["d10_acc"],
        "lyap_lambda": round(dyn["lyap_lambda"], 4),
        "kick_recovery_pct": round(dyn["kick_recovery_pct"], 2),
        "s_act": round(dyn["s_act"], 3),
        "linear_probe_r2": round(probe_r2, 4),
        "delta_q15_ood_node": round(q15_ood - k_sweep["6"]["ood_node_acc"], 2),
        "k_sweep": k_sweep,
        "history": history,
    }
    out_fn = os.path.join(args.out_dir, f"{args.variant}_s{args.seed}.json")
    with open(out_fn, "w") as f:
        json.dump(res, f, indent=2)
    print(
        f"=== DONE [{args.variant}] | ID@6={res['val_id_k6']}% ID@8={res['val_id_k8']}% | "
        f"OODnd@6={res['ood_node_k6']}% @16={res['ood_node_k16']}% | "
        f"OODrt={res['ood_root_best']}%@{best_ood_k} | D10nd={res['d10_node_k6']}% | "
        f"Lyap={res['lyap_lambda']:+.3f} R2={res['linear_probe_r2']:.3f} ===",
        flush=True,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--variant", type=str, required=True,
                   choices=["analytic_f0_pure", "analytic_f0_delta", "control", "varA_before", "varA_after", "varB_sprinkled", "varC_hard_only"])
    p.add_argument("--steps", type=int, default=1200)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--K", type=int, default=6)
    p.add_argument("--lr", type=float, default=4e-3)
    p.add_argument("--lambda_fp", type=float, default=0.08)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--out_dir", type=str, default="/home/antigravity/spinor-lab/results/exp3_4")
    args = p.parse_args()
    run_experiment(args)


if __name__ == "__main__":
    main()
