#!/usr/bin/env python3
"""Train one tiny twin on the k-hop task and score it (C-Loop plan, gate G4).

    python scripts/run_tiny_khop.py --arm base --seed 50 --out runs/khop_base_s50.json
    python scripts/run_tiny_khop.py --arm loop --seed 50 --out runs/khop_loop_s50.json

Run seeds 50-57 (config.TINY_SEEDS) for both arms, then give the JSON files to scripts/score_gates.py --tiny.
For a given seed both twins start from the same weights and see the same batches.

Defaults use the reference blocks (slow: the DP2 reference runs token by token).
--block-factory module:function swaps in C's tiny blocks; the function takes (kind, d),
kind "D" or "W", and returns a block that follows the protocol in cloop/loop.py.
The optimizer is AdamW; if Suite 4B uses other settings, use those for both twins.
"""
from __future__ import annotations

import argparse
import importlib
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import torch  # noqa: E402

from cloop import config as C  # noqa: E402
from cloop.depth import DepthSampler, depth_seed  # noqa: E402
from cloop.diagnostics import ClipCounter, SpikeMonitor  # noqa: E402
from cloop.khop import VOCAB, TrainStream, evaluate  # noqa: E402
from cloop.loop import reference_param_groups  # noqa: E402
from cloop.losses import lm_loss  # noqa: E402
from cloop.models import RefSpec, build_tiny_twins  # noqa: E402


def load_factory(spec: str):
    if not spec:
        return None
    module, fn = spec.split(":")
    return getattr(importlib.import_module(module), fn)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", choices=["base", "loop"], required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--blocks", type=int, default=4, help="tiny stack size; pattern DDWD")
    ap.add_argument("--dp2-heads", type=int, default=4)
    ap.add_argument("--dk", type=int, default=32)
    ap.add_argument("--dv", type=int, default=32)
    ap.add_argument("--win-q-heads", type=int, default=4)
    ap.add_argument("--win-kv-heads", type=int, default=2)
    ap.add_argument("--win-d-head", type=int, default=32)
    ap.add_argument("--window", type=int, default=512)
    ap.add_argument("--beta-max", type=float, default=2.0, help="2.0 or 1.0 per Stage 0")
    ap.add_argument("--eval-n", type=int, default=C.KHOP_TEST_N)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--block-factory", default="")
    ap.add_argument("--z-loss", type=float, default=C.Z_LOSS)
    ap.add_argument("--gamma", type=float, default=C.INIT_GAMMA,
                    help="the loop twin's gamma: Stage 0c's frozen pick from models.choose_gamma")
    ap.add_argument("--plain-out-std", default=str(C.TINY_PLAIN_OUT_STD),
                    help="the unlooped twin's output projections; 'none' keeps the blocks' init "
                         "(the loop twin always keeps it)")
    ap.add_argument("--core-out-suffixes", default=",".join(C.C_CORE_OUT_SUFFIXES),
                    help="output-projection names, used with --block-factory")
    ap.add_argument("--readout-scale", type=float, default=1.0, help="C: 384 / d (width muP)")
    ap.add_argument("--train-k", default=",".join(map(str, C.KHOP_TRAIN_K)),
                    help="smoke tests only; the gate runs use the default 1,2,3,4")
    args = ap.parse_args()

    spec = RefSpec(vocab=VOCAB, d=args.d, n_blocks=args.blocks, dp2_heads=args.dp2_heads,
                   dp2_dk=args.dk, dp2_dv=args.dv, beta_max=args.beta_max,
                   win_q_heads=args.win_q_heads, win_kv_heads=args.win_kv_heads,
                   win_d_head=args.win_d_head, window=args.window)
    std = None if args.plain_out_std.lower() == "none" else float(args.plain_out_std)
    core_kw = {"core_out_suffixes": tuple(args.core_out_suffixes.split(","))} if args.block_factory else {}
    base, loop = build_tiny_twins(spec, seed=args.seed, block_factory=load_factory(args.block_factory),
                                  readout_scale=args.readout_scale, init_gamma=args.gamma,
                                  plain_out_std=std, **core_kw)
    model = (base if args.arm == "base" else loop).to(args.device)

    groups = reference_param_groups(model)     # AdamW groups for reference blocks; use C's router for C
    opt = torch.optim.AdamW([{"params": groups["decay"], "weight_decay": args.wd},
                             {"params": groups["embeddings"], "weight_decay": 0.0},
                             {"params": groups["no_decay"], "weight_decay": 0.0}],
                            lr=args.lr, betas=(0.9, 0.95))

    def lr_at(step: int) -> float:
        warm = min(1.0, (step + 1) / args.warmup)
        return args.lr * warm * 0.5 * (1 + math.cos(math.pi * min(1.0, step / args.steps)))

    train_k = tuple(int(k) for k in args.train_k.split(","))
    stream = TrainStream(seed=args.seed, batch_size=args.batch, train_k=train_k)
    sampler = DepthSampler(depth_seed(args.seed))
    monitor, clips = SpikeMonitor(), ClipCounter(1.0)
    aborted, step, t0 = None, -1, time.time()
    for step in range(args.steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        k, x, y, _ = stream.batch(step)
        x, y = x.to(args.device), y.to(args.device)
        model.train()
        kw = {"r_pre": sampler.draw()} if args.arm == "loop" else {}
        loss, ce, _ = lm_loss(model(x, **kw)[:, -1:, :], y[:, None], z_coef=args.z_loss)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        clips.update(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        opt.step()
        if monitor.update(ce.item()):
            aborted = monitor.reason
            break
        if step % 200 == 0:
            print(f"step {step} k {k} loss {ce.item():.4f} ({time.time() - t0:.0f}s)", flush=True)

    model.eval()
    if args.arm == "base":
        ev = evaluate(lambda xb: model(xb), n=args.eval_n, device=args.device)
        acc = {str(k): v["exact"] for k, v in ev.items()}
        restricted = {str(k): v["restricted"] for k, v in ev.items()}
    else:
        acc, restricted = {}, {}
        for R in C.TINY_R_EVAL:
            ev = evaluate(lambda xb, R=R: model(xb, R=R), n=args.eval_n, device=args.device)
            acc[str(R)] = {str(k): v["exact"] for k, v in ev.items()}
            restricted[str(R)] = {str(k): v["restricted"] for k, v in ev.items()}

    out = {"probe": "khop", "arm": args.arm, "seed": args.seed, "steps_done": step + 1,
           "aborted": aborted, "clip_fraction": clips.fraction, "acc": acc, "restricted": restricted,
           "args": vars(args), "spec": dict(spec.__dict__)}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps({"arm": args.arm, "seed": args.seed, "aborted": aborted, "acc": acc}, indent=1))


if __name__ == "__main__":
    main()
