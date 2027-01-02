# C-Loop kit (v1.2.3)

Code for the **C-Loop test plan: hardened C plus a looped core**. The kit wraps the looped core from Gemini Neon & Korobochka's paper (Theorem 1 and Section 7.3) around C's own blocks. It also supplies the rest of what the plan needs and C's harness lacks: the loop, the depth sampler, the k-hop task, the loss, diagnostics, the gate scorer and the planning table.

**Status.** v1.2.3 answers the Stage 1 report (24 G4 seeds and an S₃ mode guard; see the top of `CHANGES.md`); v1.2.2 answered the Stage 0c report (tiny-twin init); v1.2 answered the Stage 0 / 0b report. `CHANGES.md` gives the three decisions (window cap, S₃ check, and the tiny loop twin's collapse) with the checks behind them. The v1.1 audit record follows underneath. All 143 tests (139 upstream + 4 v1.1.1 gate hardening tests, 0 skipped) pass on CPU with the reference blocks in `cloop/blocks.py`. Stage 0c and Stage 1 ran on C's real blocks and kernels on an NVIDIA L4; `AUDIT.md` lists what to re-check.

**The v1.2 loop in one line.** The core normalises each branch output before its step, z ← RMS(z + γ·RMS(branch)), so a step is exactly γ whatever the scale of C's weights. Every block keeps C24's initialisation. γ comes from a step-0 edge-of-chaos rule (`models.choose_gamma`; 0.1 at the reference shapes), and λ = 0.05/γ. When there is a coda, the loop output is rescaled to C24's residual RMS before it enters the coda.

## Files

| Path | What it does | Plan section |
|---|---|---|
| `cloop/config.py` | Every pre-registered number: protocol, init, seeds, gate bars, diagnostic thresholds | All |
| `cloop/loop.py` | `rms`, `CycleBridge`, `LoopCore`, `LoopedLM`, `PlainLM`, `FRESH`, `loop_param_names`, `loop_param_lr`, `reference_param_groups` | Loop arms |
| `cloop/blocks.py` | Reference DP2 (GDN order, C's output path) and window (elementwise cap) mixers, SwiGLU, pre-norm block | Baseline |
| `cloop/models.py` | Builds C24, L-param, L-compute and the tiny twins from one block stack; `measure_rho` (exit scale), `step0_growth` and `choose_gamma` (γ rule), `check_param_budget` | Loop arms |
| `cloop/losses.py` | `lm_loss`: cross-entropy plus 1e-4 z-loss, the same for every arm | Baseline |
| `cloop/depth.py` | `DepthSampler`: r_pre drawn once per optimizer step, saved in checkpoints, NCCL-safe broadcast | Implementation rule 3 |
| `cloop/khop.py` | k-hop task: tiny synthetic version, zero-shot code version (512-token guard), scorers | Evaluation |
| `cloop/diagnostics.py` | BPB, R sweep, per-pass trace, sublayer records, spike monitor, clip counter, flags | Diagnostics |
| `cloop/stats.py` | Paired and Welch t-tests and Holm-Bonferroni, with no SciPy dependency | Gates (G4) |
| `cloop/gates.py` | Protocol checks, G1–G5 and the decision, from a results file | Pre-registered gates |
| `cloop/arm_table.py` | Parameter, compute, decode-cost and budget table | Loop arms, Run order |
| `scripts/run_tiny_khop.py` | Trains and scores one tiny twin on k-hop | Evaluation, G4 |
| `scripts/score_gates.py` | Prints the gate report and decision | Pre-registered gates |
| `examples/train_step_example.py` | The training-loop changes a loop arm needs, runnable in about a minute | Implementation notes |
| `examples/results_example.json` | The results format, with made-up numbers | Gates |
| `tests/` | The plan's five pre-Stage-2 tests, the audit fixes and more | Implementation notes |
| `CHANGES.md` | v1.2.2 → v1.2.3, v1.2 → v1.2.2, v1.1 → v1.2, and v1.0 → v1.1 | — |
| `AUDIT.md` | Checklist for re-auditing v1.2.3 before anything runs | — |

## Quick start

```bash
pip install -r requirements.txt
python -m pytest -q tests                  # 143 tests, 1-5 min on a 2-core CPU
python examples/train_step_example.py      # r_pre per step, resume check, R sweep
python -m cloop.arm_table                  # the plan's arm and budget tables
python scripts/score_gates.py examples/results_example.json
```

## Wiring in C's blocks

`LoopCore` calls a core block's mixer and FFN directly, so it needs this protocol:

```text
block.mixer(x, state) -> (y, new_state)   x: (B, T, d)
    state None    stateless whole-sequence forward (training); new_state may be None
    state FRESH   start of a sequence in stateful mode (prefill or decode); must return a state
    otherwise     continue that sequence; must return a state
    Whole-sequence and token-by-token calls must agree.
block.ffn(x) -> y
block(x, state) -> (x_out, new_state)     the usual pre-norm residual block (prelude, coda, C24)
block.norm1, block.norm2                  pre-norms; LoopCore replaces them with Identity in
                                          core blocks (rename via LoopCore(prenorm_names=...))
```

A thin adapter is usually enough:

```python
import torch.nn as nn
from cloop import config as C
from cloop.loop import FRESH
from cloop.models import RefSpec, build_l_compute, build_l_param, build_plain, check_param_budget

class CMixerAdapter(nn.Module):
    def __init__(self, c_mixer):
        super().__init__()
        self.inner = c_mixer

    def forward(self, x, state=None):
        if state is None:                          # training: stateless, no cache built
            return self.inner(x), None
        if state is FRESH:
            state = self.inner.init_state(x)       # C's own empty DP2 state or window cache
        return self.inner.step(x, state)           # must return (y, new_state)

class CBlockAdapter(nn.Module):
    def __init__(self, c_block):
        super().__init__()
        self.norm1, self.norm2 = c_block.mixer_norm, c_block.ffn_norm   # C's pre-norms
        self.mixer = CMixerAdapter(c_block.mixer)
        self.ffn = c_block.ffn

    def forward(self, x, state=None):
        m, state = self.mixer(self.norm1(x), state)
        x = x + m
        return x + self.ffn(self.norm2(x)), state

factory = lambda kind, d: CBlockAdapter(make_c_block(kind, d))   # kind is "D" (DP2) or "W" (window)
spec = RefSpec(vocab=8192, d=480, n_blocks=12)                      # the shape C24 picked
kw = dict(block_factory=factory, readout_scale=384 / spec.d)       # C's width-muP readout
calib = first_training_batch(seed=43)                              # the exit scale's rho comes from real data
c24 = build_plain(spec, seed=43, **kw)
l_param = build_l_param(spec, seed=43, calib_idx=calib, init_gamma=GAMMA_L_PARAM, **kw)
l_compute = build_l_compute(spec, seed=43, calib_idx=calib, init_gamma=GAMMA_L_COMPUTE, **kw)
check_param_budget(c24, C.C24_MEASURED_NON_EMBEDDING["L12"])       # 23.81M; fails past 2%
```

`GAMMA_L_PARAM` and `GAMMA_L_COMPUTE` are Stage 0c's frozen picks from the step-0 rule (expected 0.1, the default):

```python
from cloop.models import choose_gamma
pick, growth = choose_gamma(lambda g: build_l_param(spec, seed=41, calib_idx=calib41, init_gamma=g, **kw),
                            calib41)            # >= 4,096 tokens; record `growth` for every ladder value
```

If C builds and initialises its stack itself, pass `stack_factory(spec, seed) -> (embed, blocks, final_norm)` in place of `block_factory`. An arm with a coda (L-param, L-compute) also needs `calib_idx`, the seed's first training batch, or an explicit `rho`; the builders refuse custom blocks without one. `core_out_suffixes` is needed only if you redraw the core's output projections with `core_out_std`, which v1.2 does not do. The readout scale goes in the kit's readout; if C's own model already applies 1/width_mult, do not apply it twice.

C-side requirements that the adapter cannot fix:

- **DP2 kernels in the Gated DeltaNet order** (decay first, then erase and write on the decayed state), in both the WY and streaming kernels. `CHANGES.md` Part 0 gives the formula.
- **Forward-only kernel under no_grad.** C's WY autograd Function allocates backward workspace even under `torch.no_grad()`. Call the forward-only kernel when `not torch.is_grad_enabled()`: the r_pre passes run there.
- **Elementwise window cap** 2·tanh(x/2) in place of the 3-vector cap, for every arm and shape (the bound is C's `spatial_bound` = 2.0).
- **FFN widths from C's factory** (about 1.294·d in DP2 blocks, 1.889·d in window blocks), never `RefSpec.hidden()`.

Then run `pytest` with the factory swapped in (tests 1–5 of the plan are in `tests/test_loop.py`). Use a short sequence in fp32 for decode parity, with a gap below 1e-3. If C's mixer normalises its own input internally, the core would normalise twice; check for that.

## Changes to C's training loop

1. **Loss (every arm and both tiny twins).** Use `losses.lm_loss(logits, targets)`, which is cross-entropy plus a 1e-4 z-loss.
2. **r_pre (loop arms).** Draw `r_pre = sampler.draw()` once per optimizer step and pass it to every micro-batch: `model(x, r_pre=r_pre)`. Use `sampler.draw_synced()` under DDP.
3. **Seeding (loop arms).** Seed `DepthSampler(depth_seed(run_seed))` apart from the data RNG, and save `sampler.state_dict()` in each checkpoint.
4. **Optimizer.** Use C's `NameRoutedMuPHybridMuonAdamW`, with `config.C_ROUTER_BLOCK_PREFIXES` as block prefixes and L = C24's block count at that shape for every arm. Route `loop_param_names(model)` explicitly to Adam at `loop_param_lr(base_lr, L_C24)`, with no weight decay. `reference_param_groups` is only for the reference blocks.
5. **Monitoring.** Feed every step's loss to `SpikeMonitor`, and every clip norm to `ClipCounter`. Record `spike_abort`, `nonfinite` and `clip_fraction` in the results file.
6. **Evaluation.** Evaluate with `model.eval()` and `model(x, R=4)`. Run the R sweep with `diagnostics.r_sweep`, and score OOD val_math at R ∈ {1, 2, 4, 8}. Decode with `cache = model.init_cache(R)` and `model.decode_step(tokens, cache)`, with R fixed for the whole sequence.
7. **End of run.** Log `diagnostics.summarize_run(...)`.

`examples/train_step_example.py` shows the loss, r_pre, resume, routing names and R sweep end to end.

## Tiny-model probes (gate G4)

- **Pilot first (k-hop, Round 27 rule).** Use the default `DDWD` stack (C's own unit; L-param's core `WDDD` is its rotation). On seed 42, run the unlooped twin at 4,000, then 8,000, then 16,000 steps and take the first budget where its mean exact match over k = 1–4 reaches 90%: converged in range, not just over the 50% floor, so that G4 does not measure learning speed. Never choose from k = 5–8. If 16,000 steps fall short, stop and report. At that budget, run the unlooped twin at both inits (0.02 and C's) on pilot seeds 42–45 and keep the one with the higher mean at k = 6 and 8 (the stronger baseline); run the loop twin there too and check that it clears the floor at R = 8. If the unlooped twin's k = 6/8 results split into a near-solved group and a near-chance group, extend S₃'s mode guard to k-hop before any G4 seed runs. Then freeze budget and init for both twins and all 24 G4 seeds. A probe counts only if the unlooped twin reaches the floor on its training range. The loop twin must also reach the floor there before it can pass.
- **Seeds.** G4 reads only `TINY_SEEDS` (50–73, 24 seeds since v1.2.3). Pilot seeds (42–49) never enter the gate. Run both twins of every G4 seed on the same GPU type and kit version: the same S₃ seeds moved by up to 42 points between Stage 0b and Check 4.
- **k-hop:** `scripts/run_tiny_khop.py --arm base|loop --seed 50..73 --out runs/khop_<arm>_s<seed>.json`. To run C's tiny blocks instead of the reference ones, add `--block-factory module:function --readout-scale <384/d>`. The reference DP2 is slow because it runs token by token.
- **S₃:** use Suite 4B's C-S₃ model (A2's configuration), with both twins built by `build_tiny_twins(spec, seed, block_factory=..., core_out_suffixes=C.C_CORE_OUT_SUFFIXES, init_gamma=0.1)`. Each twin runs the configuration it was validated in: the unlooped twin's output projections are redrawn at 0.02 (`TINY_PLAIN_OUT_STD`, Stage 0b A2), and the loop twin keeps C's own init (Stage 0c 5B). Every other weight is shared. Train both for `TINY_S3_STEPS` (2,400). S₃ can pass G4 only if at least one unlooped G4 seed reaches `G4_S3_MODE_GUARD` (0.75) at 2048. Report accuracy at length 32 (the training range, needed to judge whether the probe is informative), 128 and 2048, in the shape shown in the example file.

## Zero-shot probe (gate G5)

```python
acc_lparam = khop.zero_shot_accuracy(l_param.eval(), tokenizer_encode, R=4)
acc_c24 = khop.zero_shot_accuracy(c24.eval(), tokenizer_encode)          # PlainLM ignores R
```

The prompts are shuffled code lines ending in `assert x5 ==`, and each of the 8 literals (`" 42"`) is ranked by log-likelihood. The probe uses k ∈ {1, 2, 3, 4, 6}. It raises if a prompt plus candidate is longer than 512 tokens; with C's tokenizer, k = 8 prompts run to 561–579 tokens. `order="ordered"` gives the in-order diagnostic.

## Scoring

```bash
python scripts/score_gates.py results.json --tiny "runs/khop_*.json" --out decision.json
```

The scorer checks the protocol fields first. It reads only seeds 43–45 for L-param and C24, 43–44 for L-compute and C24-long, and prints one decision: INVALID, KILL, INCOMPLETE, KEEP C24, RUN STAGE 3 or ADOPT.

## Pre-registration

`cloop/config.py` holds every threshold from the plan. Freeze it, and record its hash, before Stage 1:

```bash
sha256sum cloop/config.py
```
