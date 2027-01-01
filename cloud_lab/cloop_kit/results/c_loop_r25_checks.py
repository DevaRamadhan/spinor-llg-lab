"""Round 25 checks behind the three Stage 0 / 0b decisions (cloop_kit v1.2). CPU; writes c_loop_r25_checks.txt.

  E1  Decision 2b: where fp32 / bf16 sigmoid saturates, and the minimum of gamma*(1 - beta) near (1, 2)
  E2  Decision 1: a Gaussian fit to the team's pre-cap quantiles; elementwise caps against the legacy 3-vector cap
  E3  Decision 3: step-0 per-pass growth of a perturbation, by gamma (tiny S3 twin and L12 shape)
  E4  Decision 3: Adam's first-step learning speed of each part, relative to the same blocks in C24 (L12 shape)
  E5  Decision 3: branch normalisation makes the core blind to its output projections' scale
  E6  Decision 3: the S3 demo results (from the c_loop_r25_demo*.json / c_loop_r25_confirm*.json files)
"""
import glob, json, math, os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from cloop.models import RefSpec, make_stack, build_plain, build_looped, build_tiny_twins, step0_growth, core_slice
from cloop.loop import rms
from cloop import config as C

OUT = []
def say(s=""):
    print(s, flush=True)
    OUT.append(s)

torch.set_default_dtype(torch.float64)

def c_like(spec, seed):
    """C-like initialisation: every matrix N(0, 0.02^2), embedding N(0, 0.02^2)."""
    embed, blocks, fnorm = make_stack(spec, seed)
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        embed.weight.copy_(torch.randn(embed.weight.shape, generator=g) * 0.02)
        for blk in blocks:
            for _, p in blk.named_parameters():
                if p.ndim == 2:
                    p.copy_(torch.randn(p.shape, generator=g) * 0.02)
    return embed, blocks, fnorm

# ---------------------------------------------------------------------------------------- E1
say("E1. Decision 2b: saturation of beta = 2*sigmoid and the minimum of gamma*(1 - beta)")
for dt in (torch.float32, torch.bfloat16):
    xs = torch.arange(0, 40, 0.01, dtype=torch.float32).to(dt)
    sat = xs[torch.sigmoid(xs) == 1.0]
    say(f"   {str(dt):15s} smallest logit with sigmoid == 1.0: {float(sat[0]):.2f}")
for dt in (torch.float32, torch.bfloat16):
    gl = torch.linspace(-20, 20, 2001, dtype=torch.float32)
    bl = torch.linspace(0, 40, 2001, dtype=torch.float32)
    gam = torch.sigmoid(gl).to(dt)[:, None]
    beta = (2 * torch.sigmoid(bl)).to(dt)[None, :]
    ev = gam * (1 - beta)
    ev2 = gam - gam * beta
    say(f"   {str(dt):15s} grid to gamma = 1, beta = 2: min gamma*(1-beta) {float(ev.min()):.6f}, "
        f"count < -1: {int((ev.float() < -1).sum())}; min gamma - gamma*beta {float(ev2.min()):.6f}, count < -1: {int((ev2.float() < -1).sum())}")
g = torch.Generator().manual_seed(0)
gam = torch.sigmoid(torch.randn(2_000_000, generator=g, dtype=torch.float32) * 6)
beta = 2 * torch.sigmoid(torch.randn(2_000_000, generator=g, dtype=torch.float32) * 6)
say(f"   2e6 random fp32 draws: min gamma*(1-beta) = {float((gam * (1 - beta)).min()):.6f}")

# ---------------------------------------------------------------------------------------- E2
say("")
say("E2. Decision 1: a Gaussian model of the pre-cap window outputs (the team's quantiles)")
q = {0.50: 1.047, 0.90: 2.572, 0.95: 3.098, 0.99: 4.303}
from statistics import NormalDist
nd = NormalDist()
sig = float(np.median([v / nd.inv_cdf(0.5 + p / 2) for p, v in q.items()]))
p_el = 2 * (1 - nd.cdf(2 / sig))
rng = np.random.default_rng(0)
v = rng.normal(0, sig, size=(400_000, 3))
p_vec = float((np.linalg.norm(v, axis=1) > 2).mean())
say(f"   sigma fitted to |x| quantiles: {sig:.3f}; P(|x| > 2) model {p_el:.3f} (team 0.200); P(||v|| > 2) model {p_vec:.3f} (team 0.673)")
nv = np.linalg.norm(v, axis=1, keepdims=True)
legacy = 2 * np.tanh(nv / 2) * v / np.maximum(nv, 1e-12)
say(f"   legacy 3-vector cap (bound 2): output RMS / input RMS {np.sqrt((legacy**2).mean()) / np.sqrt((v**2).mean()):.3f}")
for b in (1.155, 1.5, 2.0, 3.0, 24.0, None):
    el = v if b is None else b * np.tanh(v / b)
    d = np.sqrt(((el - legacy) ** 2).mean()) / np.sqrt((legacy ** 2).mean())
    say(f"   elementwise bound {('none' if b is None else b)!s:>6}: relative RMS difference from the legacy cap {d:.3f}")

# ---------------------------------------------------------------------------------------- E3
say("")
say("E3. Decision 3: step-0 per-pass growth factor of a 2^-8 perturbation (8 passes, 4 probes), by gamma")
dh = 32
tspec = RefSpec(vocab=6, d=64, n_blocks=4, dp2_heads=2, dp2_dk=dh, dp2_dv=dh, win_q_heads=2, win_kv_heads=1,
                win_d_head=dh, window=12, ffn_hidden=int(round(1.294 * 64)))
gen = torch.Generator().manual_seed(123)
tidx = torch.randint(0, 6, (64, 12), generator=gen)
spec12 = RefSpec(vocab=512, d=256, n_blocks=12, dp2_heads=4, dp2_dk=64, dp2_dv=64, win_q_heads=4, win_kv_heads=1,
                 win_d_head=64, window=64, ffn_hidden=int(round(1.294 * 256)))
idx12 = torch.randint(0, 512, (4, 64), generator=gen)
for gamv in (0.05, 0.1, 0.15, 0.2):
    t = [step0_growth(build_tiny_twins(tspec, s, stack_factory=c_like, init_gamma=gamv)[1].eval(), tidx) for s in (1, 2, 3)]
    l = [step0_growth(build_looped(spec12, s, 4, 4, stack_factory=c_like, rho=0.05, init_gamma=gamv).eval(), idx12) for s in (1, 2)]
    say(f"   gamma {gamv:.2f}: tiny S3 twin (seeds 1-3) " + ", ".join(f"{x:.3f}" for x in t)
        + " | L12 shape (seeds 1-2) " + ", ".join(f"{x:.3f}" for x in l))
v11 = dict(branch_norm=False, init_gamma=0.2, init_lambda=0.25, core_out_std=0.02, core_out_suffixes=C.REF_CORE_OUT_SUFFIXES)
t = [step0_growth(build_tiny_twins(tspec, s, stack_factory=c_like, **v11)[1].eval(), tidx) for s in (1, 2, 3)]
say("   v1.1 (no branch norm, gamma 0.2, projections 0.02): tiny " + ", ".join(f"{x:.3f}" for x in t))

# ---------------------------------------------------------------------------------------- E4
say("")
say("E4. Decision 3: Adam's first-step loss decrease (lr x L1 norm of the gradient) of each part, relative to")
say("    the same blocks in C24; L12 shape, reference blocks, C-like init, loop trained with r_pre = 2; seeds 1-2")

def l1(loss, params):
    gs = torch.autograd.grad(loss, params, allow_unused=True, retain_graph=True)
    return sum(float(g.abs().sum()) for g in gs if g is not None)

def parts_c24(m, a, b):
    return {"prelude": [p for blk in m.blocks[:a] for p in blk.parameters()],
            "core": [p for blk in m.blocks[a:b] for p in blk.parameters()],
            "coda": [p for blk in m.blocks[b:] for p in blk.parameters()]}

def parts_loop(m):
    return {"prelude": [p for blk in m.prelude for p in blk.parameters()],
            "core": [p for blk in m.core.blocks for p in blk.parameters()],
            "coda": [p for blk in m.coda for p in blk.parameters()]}

arms = {"v1.1": dict(branch_norm=False, init_gamma=0.2, init_lambda=0.25, core_out_std=0.02,
                     core_out_suffixes=C.REF_CORE_OUT_SUFFIXES, exit_rescale=False),
        "v1.2, gamma 0.1": dict(init_gamma=0.1), "v1.2, gamma 0.2": dict(init_gamma=0.2),
        "v1.2, gamma 0.1, no exit scale": dict(init_gamma=0.1, exit_rescale=False)}
res = {k: {"prelude": [], "core": [], "coda": []} for k in arms}
for seed in (1, 2):
    idx = torch.randint(0, 512, (4, 65), generator=torch.Generator().manual_seed(500 + seed))
    inp, tgt = idx[:, :-1], idx[:, 1:]
    ce = lambda lg: torch.nn.functional.cross_entropy(lg.reshape(-1, 512), tgt.reshape(-1))
    c24 = build_plain(spec12, seed, stack_factory=c_like)
    a, b = core_slice(12)
    loss = ce(c24(inp))
    ref = {k: l1(loss, ps) for k, ps in parts_c24(c24, a, b).items()}
    for name, kw in arms.items():
        m = build_looped(spec12, seed, 4, 4, stack_factory=c_like, calib_idx=inp, **kw).train()
        loss = ce(m(inp, r_pre=2))
        got = {k: l1(loss, ps) for k, ps in parts_loop(m).items()}
        for k in got:
            res[name][k].append(got[k] / ref[k])
for name in arms:
    say(f"   {name:32s} " + "  ".join(f"{k} {min(v):.3f}-{max(v):.3f}" for k, v in res[name].items()))

# ---------------------------------------------------------------------------------------- E5
say("")
say("E5. Decision 3: scale every core output projection by 7 and compare logits at R = 4 (L12 shape, seed 1)")
for name, kw in (("v1.2 (branch norm)", dict(init_gamma=0.1)), ("v1.1", arms["v1.1"])):
    m = build_looped(spec12, 1, 4, 4, stack_factory=c_like, rho=0.05, **kw).eval()
    x = idx12[:, :32]
    with torch.no_grad():
        before = m(x, R=4)
        for blk in m.core.blocks:
            for n, p in blk.named_parameters():
                if n.endswith(C.REF_CORE_OUT_SUFFIXES):
                    p.mul_(7.0)
        after = m(x, R=4)
    say(f"   {name:20s} max |logit change| {float((after - before).abs().max()):.2e} (max |logit| {float(before.abs().max()):.2f})")

# ---------------------------------------------------------------------------------------- E6
say("")
say("E6. Decision 3: S3 demo (T = 12, d = 64, reference blocks, C-like init, AdamW 3e-3, batch 32)")
say("    accuracy at R = 4 on 512 held-out sequences; final accuracy by R; for the plain twin R does not apply")
rows = []
for f in sorted(glob.glob("c_loop_r25_demo*.json") + glob.glob("c_loop_r25_confirm*.json")):
    for lg in json.load(open(f)):
        steps, acc = lg["steps"], lg["acc"]
        at = {s: a for s, a in zip(steps, acc)}
        first97 = next((s for s, a in zip(steps, acc) if a >= 0.97), None)
        line = (f"   {f:28s} {lg['arm']:14s} seed {lg['seed']}  steps {steps[-1]:5d}  acc@R4: 1000 {at.get(1000, float('nan')):.3f}"
                f"  end {acc[-1]:.3f}  first >= 0.97 at step {first97 if first97 is not None else 'never'}")
        if "final_acc_by_R" in lg:
            line += "  by R " + " ".join(f"{k}:{v:.3f}" for k, v in lg["final_acc_by_R"].items())
        rows.append(line)
for r in rows:
    say(r)

with open("c_loop_r25_checks.txt", "w") as fh:
    fh.write("\n".join(OUT) + "\n")
