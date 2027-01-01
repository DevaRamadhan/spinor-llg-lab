
"""S3 word problem, tiny twins: plain vs loop variants built with cloop_kit v1.2 (reference blocks,
C-like init: every matrix N(0, 0.02^2)). CPU, float32. Writes per-step logs to a JSON file."""
import os, sys, json, time, itertools, argparse
import torch
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from cloop.models import RefSpec, make_stack, build_tiny_twins, measure_rho
from cloop.losses import lm_loss
from cloop import config as C

PERMS = list(itertools.permutations(range(3)))
def compose(a, b):                      # (a o b)(i) = a[b[i]]
    return tuple(a[b[i]] for i in range(3))
MULT = torch.tensor([[PERMS.index(compose(PERMS[a], PERMS[b])) for b in range(6)] for a in range(6)])

def s3_batch(n, T, g):
    x = torch.randint(0, 6, (n, T), generator=g)
    y = torch.empty_like(x)
    p = x[:, 0].clone(); y[:, 0] = p
    for t in range(1, T):
        p = MULT[p, x[:, t]]; y[:, t] = p
    return x, y

def make_spec(d=64, T=12):
    dh = d // 2
    return RefSpec(vocab=6, d=d, n_blocks=4, dp2_heads=2, dp2_dk=dh, dp2_dv=dh,
                   win_q_heads=2, win_kv_heads=1, win_d_head=dh, window=T,
                   ffn_hidden=int(round(1.294 * d)))
SPEC = make_spec()

def c_like_stack(spec, seed):
    embed, blocks, fnorm = make_stack(spec, seed)
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        embed.weight.copy_(torch.randn(embed.weight.shape, generator=g) * 0.02)
        for blk in blocks:
            for name, p in blk.named_parameters():
                if p.ndim == 2:
                    p.copy_(torch.randn(p.shape, generator=g) * 0.02)
    return embed, blocks, fnorm

class _Gain(torch.nn.Module):
    """Fixed multiplier on a branch's output: reproduces the rejected v1.2 draft's branch_gain."""
    def __init__(self, inner, g):
        super().__init__()
        self.inner, self.g = inner, g
    def forward(self, *a, **k):
        out = self.inner(*a, **k)
        return (out[0] * self.g,) + tuple(out[1:]) if isinstance(out, tuple) else out * self.g


def build(arm, seed, T):
    """plain: unlooped twin. v1.1: kit v1.1 loop. N<g>: kit v1.2 loop (branch normalisation, gamma g,
    anchor gamma*lambda = 0.05). v1.2draft and A: the rejected fixed-gain drafts (gain 1/rho on every
    branch; output projections at 0.004*rho for v1.2draft, C-like init for A). Suffix -fixedR2: r_pre = 0."""
    name = arm.split("-")[0]
    common = dict(stack_factory=c_like_stack, core_out_suffixes=C.REF_CORE_OUT_SUFFIXES)
    if name == "plain":
        return build_tiny_twins(SPEC, seed, **common)[0], None
    if name == "v1.1":
        return build_tiny_twins(SPEC, seed, branch_norm=False, init_gamma=0.2, init_lambda=0.25,
                                core_out_std=0.02, **common)[1], None
    if name.startswith("N"):
        g0 = float(name[1:])
        return build_tiny_twins(SPEC, seed, branch_norm=True, init_gamma=g0, init_lambda=0.05 / g0,
                                **common)[1], None
    if name in ("v1.2draft", "A"):
        calib = s3_batch(64, T, torch.Generator().manual_seed(10_000 + seed))[0]
        base = build_tiny_twins(SPEC, seed, **common)[0]
        rho = measure_rho(base.embed, list(base.blocks), calib, len(base.blocks))
        loop = build_tiny_twins(SPEC, seed, branch_norm=False, init_gamma=1.0, init_lambda=0.05,
                                core_out_std=(0.004 * rho if name == "v1.2draft" else None), **common)[1]
        for blk in loop.core.blocks:
            blk.mixer, blk.ffn = _Gain(blk.mixer, 1.0 / rho), _Gain(blk.ffn, 1.0 / rho)
        return loop, rho
    raise ValueError(arm)


def run(arm, seed, steps, T=12, batch=32, lr=3e-3, warmup=50, log_every=50, eval_n=512, d=64):
    global SPEC
    SPEC = make_spec(d, T)
    torch.manual_seed(seed)
    model, rho = build(arm, seed, T)
    looped = arm != "plain"
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warmup))
    gdata = torch.Generator().manual_seed(seed)
    gdepth = torch.Generator().manual_seed(seed + C.DEPTH_SEED_OFFSET)
    ex, ey = s3_batch(eval_n, T, torch.Generator().manual_seed(999))
    log = {"arm": arm, "seed": seed, "rho": rho, "T": T, "d": d, "batch": batch, "lr": lr,
           "steps": [], "ce": [], "acc": [], "train_ce": []}
    t0 = time.time()
    for step in range(steps + 1):
        if step % log_every == 0:
            model.eval()
            with torch.no_grad():
                lg = model(ex, R=4) if looped else model(ex)
                ce = float(torch.nn.functional.cross_entropy(lg.reshape(-1, 6), ey.reshape(-1)))
                acc = float((lg.argmax(-1) == ey).float().mean())
            log["steps"].append(step); log["ce"].append(ce); log["acc"].append(acc)
            model.train()
        if step == steps:
            break
        x, y = s3_batch(batch, T, gdata)
        if looped:
            r_pre = 0 if arm.endswith("fixedR2") else int(torch.randint(0, C.R_PRE_MAX + 1, (1,), generator=gdepth))
            lg = model(x, r_pre=r_pre)
        else:
            lg = model(x)
        loss, ce_t, _ = lm_loss(lg, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        log["train_ce"].append(float(ce_t.detach()))
    if looped:
        model.eval()
        with torch.no_grad():
            log["final_acc_by_R"] = {R: float((model(ex, R=R).argmax(-1) == ey).float().mean()) for R in (2, 4, 8, 12)}
            log["final_acc_by_pos"] = {R: [round(float(v), 4) for v in (model(ex, R=R).argmax(-1) == ey).float().mean(0)]
                                       for R in (2, 4, 8)}
    if not looped:
        model.eval()
        with torch.no_grad():
            log["final_acc_by_pos"] = {0: [round(float(v), 4) for v in (model(ex).argmax(-1) == ey).float().mean(0)]}
    log["seconds"] = time.time() - t0
    return log

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="plain,v1.1,v1.2,A,v1.2-fixedR2")
    ap.add_argument("--seeds", default="1")
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--out", default="c_loop_r25_demo.json")
    ap.add_argument("--T", type=int, default=12)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--threads", type=int, default=1)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    results = []
    for seed in [int(s) for s in a.seeds.split(",")]:
        for arm in a.arms.split(","):
            lg = run(arm, seed, a.steps, T=a.T, batch=a.batch, d=a.d)
            results.append(lg)
            print(f"{arm:14s} seed {seed}: acc@R4 " + " ".join(f"{s}:{v:.2f}" for s, v in zip(lg["steps"], lg["acc"]) if s % 200 == 0 or s == lg["steps"][-1])
                  + f" | {lg['seconds']:.0f}s" + (f" | by R {lg.get('final_acc_by_R')}" if 'final_acc_by_R' in lg else ""), flush=True)
            with open(a.out, "w") as f:
                json.dump(results, f)
