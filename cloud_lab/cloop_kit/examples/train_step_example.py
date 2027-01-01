#!/usr/bin/env python3
"""How a 24M training loop drives a loop arm, in about a minute on a CPU.

Shows what C's harness must do differently for L-param and L-compute:
  1. draw r_pre once per optimizer step and reuse it for every micro-batch;
  2. keep the depth sampler's state in the checkpoint (and separate from the data RNG);
  3. route the loop parameters (loop_param_names) to Adam at base_lr * ds, no weight decay;
     in C's harness everything else goes through C's own muP router, never this sketch's groups;
  4. train on cross-entropy plus z-loss 1e-4, and count clipped steps;
  5. evaluate at a fixed R (R_EVAL = 4) and sweep R for the stability gate.
Random tokens and the reference blocks stand in for C's data and kernels.
"""
from __future__ import annotations

import io
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import torch  # noqa: E402

from cloop import config as C  # noqa: E402
from cloop.depth import DepthSampler, depth_seed  # noqa: E402
from cloop.diagnostics import ClipCounter, r_sweep, summarize_run  # noqa: E402
from cloop.loop import loop_param_names, reference_param_groups  # noqa: E402
from cloop.losses import lm_loss  # noqa: E402
from cloop.models import RefSpec, build_l_param  # noqa: E402

SEED, V, T, ACCUM, STEPS = 43, 256, 32, 2, 4
spec = RefSpec(vocab=V, d=64, n_blocks=12, dp2_heads=2, dp2_dk=16, dp2_dv=16,
               win_q_heads=2, win_kv_heads=1, win_d_head=16, window=16)


def batch(step: int, micro: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(SEED + C.DATA_ORDER_OFFSET + 1000 * step + micro)
    return torch.randint(0, V, (4, T + 1), generator=g)        # stand-in for C's data order


def make_optimizer(model):
    g = reference_param_groups(model)                          # C: NameRoutedMuPHybridMuonAdamW
    return torch.optim.AdamW([
        {"params": g["decay"], "weight_decay": 0.1},
        {"params": g["embeddings"], "weight_decay": 0.0},
        {"params": g["no_decay"], "weight_decay": 0.0},        # includes gammas, lambdas, bridge A
    ], lr=3e-4)


def train(model, opt, sampler, start: int, stop: int) -> list:
    losses = []
    for step in range(start, stop):
        r_pre = sampler.draw()                                 # once per optimizer step
        opt.zero_grad(set_to_none=True)
        total = 0.0
        for micro in range(ACCUM):
            x = batch(step, micro)
            logits = model(x[:, :-1], r_pre=r_pre)             # same r_pre for every micro-batch
            loss = lm_loss(logits, x[:, 1:])[0] / ACCUM        # cross-entropy + 1e-4 z-loss
            loss.backward()
            total += loss.item()
        clips.update(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        opt.step()
        losses.append(total)
        print(f"step {step}: r_pre {r_pre}, loss {total:.4f}")
    return losses


clips = ClipCounter(1.0)
model = build_l_param(spec, seed=SEED).train()
print("loop-only parameters to route to Adam (base_lr * ds, no weight decay):", loop_param_names(model))
opt = make_optimizer(model)
sampler = DepthSampler(depth_seed(SEED))
train(model, opt, sampler, 0, 2)

buf = io.BytesIO()                                              # checkpoint: depth RNG included
torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
            "depth": sampler.state_dict(), "step": 2}, buf)

uninterrupted = train(model, opt, sampler, 2, STEPS)

buf.seek(0)
ck = torch.load(buf, weights_only=False)
model2 = build_l_param(spec, seed=SEED).train()
model2.load_state_dict(ck["model"])
opt2 = make_optimizer(model2)
opt2.load_state_dict(ck["opt"])
sampler2 = DepthSampler(depth_seed(SEED))
sampler2.load_state_dict(ck["depth"])
resumed = train(model2, opt2, sampler2, ck["step"], STEPS)
print("resume matches:", all(abs(a - b) < 1e-5 for a, b in zip(uninterrupted, resumed)))

val = [batch(10_000, i) for i in range(2)]
n_bytes = sum(v[:, 1:].numel() for v in val)                    # stand-in: 1 byte per token
sweep = r_sweep(model, lambda: [(v[:, :-1], v[:, 1:]) for v in val], n_bytes, Rs=(1, 2, 4, 8))
print("BPB by R:", {R: round(b, 4) for R, b in sweep.items()})
diag = summarize_run(model, val[0][:, :-1], R_max=8, r_sweep_bpb=sweep)
print("diagnostic flags:", diag["flags"] or "none")
print(f"clipped steps: {clips.fraction:.0%}")
print("(After a few steps on random tokens the logits are near uniform, so BPB hardly moves with R\n"
      " and every step clips: both flags are expected here and mean nothing. In real runs compare\n"
      " each loop arm's clip fraction with C24's.)")
