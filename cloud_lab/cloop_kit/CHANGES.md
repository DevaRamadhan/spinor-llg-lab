# C-Loop kit v1.2.3: changes after the Stage 1 report

This answers the Round 27 sign-off. Apply `cloop_kit_v1.2.2_to_v1.2.3.patch` on top of your v1.2.2. It touches:

- `config.py`: `TINY_SEEDS` becomes 50–73 (24 seeds) and a new constant `G4_S3_MODE_GUARD` = 0.75 follows `G4_S3_LEN`;
- `gates.gate_g4`: the S₃ guard, the `unlooped_mode_seen` field and the note text;
- three new tests in `tests/test_gates.py`;
- the tiny section of `examples/results_example.json`, extended to the 24 seeds.

Your gates carry the v1.2.1 fixes, so the `gates.py` hunk may not apply as is. It is two lines in the seed loop, one field, one condition and the note; apply it by hand if needed. Expected: 139 tests here, 143 with your 4, and none skipped.

## Why: G4 could pass S₃ on a loop that does not help

Check 4 shows that the unlooped twin's S₃ result at L2048 comes in two modes. One seed in 8 (s42, 99.34%) finds the length-general solution; the other 7 sit at 20.76–40.79%. If the G4 seeds happen to miss that mode (a 34% chance with 8 seeds), a loop twin that merely matches the unlooped twin's mean leads on almost every seed with a small spread, and the paired t-test passes it. I simulated the kit's own rule (two-sided paired t, Holm, ≥ 5 points) on your Check 4 and 5B numbers (`c_loop_r27_checks.txt`, R27-4 and R27-4b). At a true advantage of zero:

| G4 seeds | Guard | False pass, S₃ alone | False pass, S₃ one of 3 | Power at +11.3 / +19.8 points (S₃ alone) |
|---|---|---|---|---|
| 8 | no | 0.209–0.300 | 0.131–0.242 | 0.344 / 0.227 |
| 24 | no | 0.073–0.081 | 0.046–0.048 | 0.566 / 0.633 |
| 24 | yes | 0.033–0.041 | 0.008 | 0.526 / 0.592 |

The test's nominal rate for a pass in the loop's direction is 0.025 (S₃ alone) or 0.0083 (one of 3). With 8 seeds the guard would remove false passes but also all power, so the fix is both changes together. The guard can only block a pass: S₃ still counts towards "not ahead anywhere" (kill) and "neither".

## Round 27 decisions that are not code

- **Tiny twins.** Keep `TINY_S3_STEPS` = 2,400 and `TINY_PLAIN_OUT_STD` = 0.02 frozen. Run both twins of every G4 seed on one GPU type and one kit version: seeds 42–45 moved by −41.83 to +12.69 points between Stage 0b and Check 4.
- **k-hop pilot.** Use the default DDWD stack. On seed 42, take the first budget of 4,000, 8,000 or 16,000 steps at which the unlooped twin reaches a 90% mean exact match over k = 1–4; if none does, stop and report. At that budget, try both unlooped inits on seeds 42–45 and keep the one with the higher mean at k = 6 and 8. Check that the loop twin clears the floor. If the unlooped twin's k = 6/8 results split into two modes, extend the guard to k-hop before any G4 seed runs.
- **Shape.** Lock L16. WDDD looped R times is C24's own DDWD sequence shifted by two blocks.
- **Learning rate.** At the gate horizon and tail, on seed 42, run C24 and L-param each at lr_mult 1.0 and 1.4142. Then run a third point in the direction of each arm's winner (0.7071 or 2.0) and take each arm's best of three; a tie within 0.001 keeps 1.4142. L-compute and C24-long inherit their arm's rate. On the no-SWA column, Stage 1 had 1.0 and 1.4142 only 0.0007 apart, which is a tie, not an optimum.
- **Horizon.** `c24_steps` ≥ 5,000, with 7,500 preferred. At 7,500, C24-long's 10,565 steps use 173.1M of the 185.8M tokens, still inside one pass; the one-pass ceiling is 8,050.
- **Tail.** Lock `tail_mode = "bf16_quench_ptq"` for every Stage 2/3 arm. Before quoting "SWA hurt", confirm that the pre-SWA column is the final weights after PTQ: BF16 + PTQ = ID D4 on every row, and BF16 sits 0.0040–0.0078 below pre-SWA on all 6 rows that report it (R27-9).
- **C24-long's steps.** Set `measured_train_ratio` from Stage 2's own logged throughput before Stage 3. The same C24 ran 4.4% apart in Phase 1A and Phase 1C.

# C-Loop kit v1.2.2: changes after the Stage 0c report

This answers the three sign-off questions from the Stage 0c report. Apply `cloop_kit_v1.2_to_v1.2.2.patch` on top of your v1.2.1. It touches:

- one constant in `config.py`, inserted after `TINY_S3_STEPS`;
- `models.build_tiny_twins`;
- two options in `scripts/run_tiny_khop.py`;
- the tiny-twin tests.

None of those lines is one your five v1.2.1 fixes change: `measure_rho`, `RUN_KEYS`, the gates and the router are untouched. With your 4 gate tests on top, the suite should show 140 tests.

## My error

v1.1 redrew the output projections of both tiny twins at 0.02, from one seed. v1.2 stopped redrawing the unlooped twin's, so it fell back to C's depth-shrunk 0.02/√8 = 0.00707. In v1.2 I wrote that both twins use "A2's configuration, which is C's own". That was wrong: A2 as you ran it in Stage 0b had the kit's 0.02 redraw. Stage 0c's 5A therefore ran a configuration that was never A2, and its STOP_BELOW_75 does not test the configuration Check 4 was registered to confirm. Your forensic reading is right; the cause was my change.

A second process error: v1.2 dropped your v1.1.1 gate and router patches because I built it from my own v1.1. From now on I send patches against your latest version, not a whole kit.

## 1. Tiny twins: neither (a) nor (b). Run each twin in the configuration it was validated in

- **Unlooped twin: output projections at 0.02** (`TINY_PLAIN_OUT_STD`). That is Stage 0b's A2, which calibrated the 2,400-step budget and Check 4.
  - Option (a) leaves the baseline at an init that cost it 16 points at L128 and 25 at L2048 on the same seeds (42–45: 97.02% → 81.39%, and 50.28% → 25.52%).
  - On seeds 42–45 at L2048, the loop twin (33.42% at R = 8) beats the unlooped twin at C's init (25.52%) but not at 0.02 (50.28%). Under (a), G4 would pass on a weakened baseline: a false-GREEN risk.
- **Loop twin: keeps C's own init.** That is its Stage 0c 5B configuration and v1.2's pre-registered default.
  - Option (b) would change the loop twin's training without anyone seeing it. Under branch normalisation its output projections are scale-invariant, so their effective step is update / ‖W‖, and a larger init slows them.
  - CPU check: tiny S₃ twins at C-like init, γ = 0.1, seeds 42–45. The loop / unlooped first-step gradient ratio on the output projections is 1.37–1.66 at 0.00707 and 0.58–0.64 at 0.02, a factor of 0.38–0.43. On real C that would take your 0.37× to about 0.15×.
  - The loop twin has never run at 0.02 on C's blocks.
- **No init is chosen using G4 data.** Seeds 50–57 stay untouched. Every weight other than the output projections stays shared and seed-matched.
- **Check 4.** Rerun the 8-seed confirmation (seeds 42–49) with the unlooped twin at 0.02 (about 12 min on the L4), under the same registered thresholds. Record 5A as a run of C's init, not as Check 4. The loop twin needs no rerun: 5B is its configuration.
- **k-hop.** The kit builds both probes the same way, so the same rule applies, and the unlooped twin's k-hop budget is piloted at 0.02. To make that protection data-driven for k-hop as well, pilot the unlooped twin at both inits on pilot seeds and use the better one. Tuning only the baseline can make G4 harder to pass, never easier.
- **What to expect from G4.** At L2048 the unlooped twin at 0.02 beat the loop twin on every pilot seed: 86.65 / 38.85 / 34.17 / 41.45% against 42.64 / 30.89 / 27.63 / 32.53% at R = 8. I expect the S₃ probe not to favour the loop at L2048. That is the honest comparison.

In the kit, `build_tiny_twins(spec, seed, ..., plain_out_std=C.TINY_PLAIN_OUT_STD)` applies this rule; with C's blocks, pass `core_out_suffixes=C.C_CORE_OUT_SUFFIXES`. `plain_out_std=None` gives the v1.2 twins. The k-hop runner gains `--plain-out-std` and `--core-out-suffixes`. Tests: `test_tiny_twins_share_every_weight_but_the_plain_twins_output_projections`, `test_tiny_twins_with_plain_out_std_none_are_the_v12_twins`, and the custom-blocks test.

## 2. The 2.23× core gradient: no change before Stage 2, but four things to log

- **Gradient size is not update size.** Muon fixes the size of each update by orthogonalising it, and Adam normalises per coordinate. The ratio measures how far the loss moves per unit of update, which is sensitivity in function space.
- **Why o_proj is 8.74×.** C24's DP2 o_proj writes 0.0046 into a residual of 0.18–0.26, a relative step of 0.018–0.026. The loop's normalised DP2 step is γ = 0.1 of the state. That is about 4–5× more movement per unit of weight change, doubled by the two passes with gradient.
- **Why spatial_out is 0.226×.** The window mixer's output is dominated by alpha_short·short_conv, about 0.17 RMS (your 0c-4). Normalising the whole mixer output divides the attention path's gradient by that RMS. So at step 0 the core's window attention learns about 4–5× slower than C24's. alpha_short is learnable and can shift the balance.
- **Not a stability risk.** Each step is capped at γ by construction. 0c-3 found bf16 finite at R = 8 and 16, and the tiny run's clip fraction was lower than the unlooped twin's (0.238 against 0.307).
- **Two real effects for Stage 2:**
  - *Early angular noise.* At L12, C24's o_proj starts at std ≈ 0.004. A Muon step can then be a large fraction of ‖W‖, so the DP2 branches change direction quickly in the first steps. Each step stays bounded at γ per sub-block, and the effect fades as ‖W‖ grows.
  - *Weight decay on scale-invariant weights.* Decay sets where their norm settles, and with it their effective angular learning rate, about √(2·lr·wd). This is the known regime of BatchNorm networks. It makes the core's late training depend on weight decay in a way C24's does not.
- **Stage 2's L-param learning-rate bracket covers both.** Log these and report them with it (no trigger now):
  1. the clip fraction per arm;
  2. ‖W‖ and ‖ΔW‖/‖W‖ for each core output projection (every step for the first 1,000, then every 500);
  3. the core window block's attention share, RMS(alpha_win·spatial_out(ctx)) / RMS(mixer output), against the same block in C24;
  4. the learned γ and λ.

## 3. Stage 1: GO after two short steps

1. Apply v1.2.2 on top of v1.2.1, run the tests, and record config.py's new sha256. The one you quoted predates v1.2.2.
2. Rerun Check 4: 8 seeds, unlooped twin at 0.02. At least 90% passes; 75–90% passes with a note. Below 75% means the init was not the only cause: stop and report.
3. Then freeze config.py, lock γ = 0.1 and λ = 0.5, and launch Stage 1. All three arm families picked 0.1, with growth factors 1.0009, 0.9994 and 1.0392 per pass.

Stage 1 itself uses none of the loop or tiny-twin settings, so nothing in points 1 or 2 changes it.

**Don't freeze `c24_long_steps` yet.** The measured ratio depends on the GPU and the shape: at L12 it is 1.5124 on the RTX PRO 6000 and 1.5495 on the L4. Measure it after Stage 1 picks the shape, on the GPU that will run Stage 3.

## Notes on the Stage 0c results

- **0c-4 resolves my residual-growth flag.** Each window block's short conv adds about 0.17 RMS to the residual, so this is not a bug. It also explains spatial_out's 0.226×.
- **Window cap placement.** Keeping C's placement is right: the cap acts on alpha_short·short_conv + alpha_win·spatial_out(ctx), after the projection. The kit's ReferenceWindow is only a CPU stand-in.
- **5B uses its depth.** Accuracy rises with R at every length, and the loop raised its own step sizes from 0.1: γ_a to 0.22–1.52 and γ_m to 0.20–0.86.

---

# C-Loop kit v1.2: changes after the Stage 0 / 0b report

This answers the three decisions in the Stage 0 / 0b report. The checks behind each answer are in `results/c_loop_r25_checks.txt` and the S₃ demo files. The whole suite passes on CPU (the count is in README.md). None of it has run on C's real blocks or a GPU yet. Stage 0c, below, does that before Stage 1.

## Two errors of mine

1. **The window cap.** In Round 24 I locked 24·tanh(x/24) because the report said C's cap was 24. It is actually 2.0 (`spatial_bound`, inherited from Spinor's glial field). A bound of 24 does almost nothing at these activations: zero-shot, 24·tanh costs +0.0471 BPB and no cap costs +0.0481. So v1.1 had removed the cap in effect. Decision 1 fixes this.
2. **The step-0 scaling.** v1.1 checked that the loop was alive at step 0 (contraction 0.82, Δlogits 0.11 on real C). It never checked how fast the core could learn. Under γ = 0.2, redrawing the core's output projections at std 0.02 made the core's steps 0.003–0.018 of the unit state (your L12 numbers: mixer 0.0032, FFN 0.0178). With a scale-free optimizer that means learning about 50× slower than the same blocks in C24 (0.020–0.021 of C24's pace at the L12 shape, checks E4), which is A9's collapse. My first v1.2 draft used a fixed gain of 1/ρ. It roughly matched C24's step-0 learning speed (0.78 for the core), then diverged in training. The design in decision 3 replaces it.

## Decision 1: window cap → (b) 2·tanh(x/2), elementwise

- **The bound.** 2.0 is C's validated constant, and zero-shot it costs +0.0073 BPB against +0.0471 for 24·tanh(x/24). Keep the elementwise form: it has no d % 3 requirement, so L16 and L24 can still be built.
- **Why elementwise and not the 3-vector cap.** The elementwise cap equals C's 3-vector cap on axis-aligned triples (`test_elementwise_cap_matches_the_legacy_cap_on_axis_aligned_triples`). It differs only on mixed triples, which is where the remaining +0.007 comes from.
- **The bound is not tuned.** A Gaussian model fitted to your pre-cap quantiles (σ = 1.572; it predicts P(|x| > 2) = 0.203 against your 0.200, and P(‖v‖ > 2) = 0.656 against your 0.673) puts an elementwise bound of 1.5 closest to the legacy cap: relative RMS difference 0.190, against 0.256 at 2.0 and 0.740 at 24. But 1.5 would be a fitted number. 2.0 is the constant C was trained with (checks E2).
- **Check 3.** The cap swap failed Check 3's ≤ 0.003 zero-shot bar (0.0073) and is accepted anyway. That bar asks whether old C numbers stay comparable. Fairness does not rest on it, because C24 and every loop arm are retrained with the same cap. Record the check as failed and accepted, with this reason.
- In the kit, `ReferenceWindow` caps with `C.WINDOW_CAP` = 2.0 before the output projection (`test_window_cap_is_elementwise_before_the_output_projection`).

## Decision 2: S₃ → (a) confirm at 2,400 steps; (b) strict `< −1`

**(a)** Check 4 passes if the 8-seed mean L128 accuracy on A2 (unmodified Hardened C, seeds 42–49) is at least 90%. It passes with a note between 75% and 90%, and below 75% you stop and report. From the report:

- The 2,400-step budget is frozen as `TINY_S3_STEPS` for both twins.
- G4 uses fresh seeds 50–57 (`TINY_SEEDS`), none of them used in any Stage 0 or 0b pilot. The gate scorer now reads only those seeds (`test_g4_ignores_pilot_seeds`).
- The S₃ training-range key is L32 (`TINY_IN_RANGE["s3"] = (32,)`).
- Both twins use A2's configuration, which is C's own. A5's linear v is a variant of C and stays out of the gate.

**(b)** The check is strict: `gamma * (1 - beta) < -1.0`, computed in fp32 (`blocks.expansive`).

- **Why −1.0 is not expansive.** In fp32, sigmoid returns exactly 1.0 from logit 16.64 upwards (bf16: 6.25). So β = 2σ reaches exactly 2, and γ(1 − β) reaches exactly −γ ≥ −1. The value −1 is a norm-preserving reflection, which is the mechanism S₃ uses, not expansion.
- **Verified (checks E1).** Near (γ, β) = (1, 2), the minimum of γ(1 − β) is exactly −1.0 in both fp32 and bf16, with no value below it; γ − γβ never goes below it either. Over 2 × 10⁶ random fp32 draws (logits with SD 6, so many saturate), the minimum is exactly −1.0 and no draw goes below it.
- **What each check catches.** `≤ −1` counts your 34,990 saturated reflections, which are legitimate. `< −1` can fire only from a real bug, such as the old update order or β > 2 (`test_strict_expansive_check`).
- **Plan change.** Stage 0's kernel check changes from "≤ −1 count must be 0" to "< −1 count must be 0".

## Decision 3: the tiny loop twin → normalise the branches, set γ at the edge of chaos, rescale on exit

### What went wrong

The paper's core takes post-RMSNorm steps of size γ on the unit sphere. That presumes each branch writes an output at the unit state's scale. C's blocks are initialised for a pre-norm residual of RMS 0.02–0.3, so their raw outputs are about 0.003–0.02. Under γ = 0.2 the core's steps were 0.003–0.018 of the state. Adam and Muon move each weight by about the learning rate whatever the gradient's size, so the function moves in proportion to that multiplier.

The kit reproduces your numbers:

- **A9 on the tiny twins.** Block gradients come out 231–265× smaller than the plain twin's, and the embedding takes 99.995% of the gradient norm.
- **At the L12 shape.** v1.1's core learns at 0.020–0.021 of C24's pace on Adam's first step, the coda at 0.12 and the prelude at 0.16 (checks E4).

### What I tried and rejected: fixed gains

Both of your suggestions for (a), a larger `core_out_std` and separate `init_gamma_a` / `init_gamma_m`, are fixed gains on the branch. I tested the strongest version of each:

- **B:** gain 1/ρ with the output projections at 0.004ρ. Its step-0 forward pass is identical to v1.1's, and its core learns at C24's pace on step 0 (0.78 overall; output projections 1.22).
- **A:** gain 1/ρ with C's own initialisation.

Both diverged in training. On the S₃ demo (T = 12, d = 64, 1,000 steps), B stuck at 23–24% accuracy at every R, with random depth and with R fixed at 2, and A stuck at 24%.

B's trace over its first 200 steps shows why:

- The output projections' RMS grows from 1.1e-4 to 2.45e-2 (220×).
- Each mixer sub-block's step grows from 0.002 to 16.9 times the unit state.
- The cosine between the loop output and the anchor falls from 1.0 to about −0.2.
- The gradient norm is NaN by step 200.

In pre-norm C24 the effective gain on a branch is 1/‖x‖, which falls as the residual grows, so it limits itself. A fixed gain on a unit-sphere state has no such brake.

### The v1.2 loop

```
z ← RMS(z + γ_a · RMS(mixer(z)))
z ← RMS(z + γ_m · (RMS(ffn(z)) + λ·e))
```

- **Branch normalisation (`BRANCH_NORM`).** Each step is exactly γ whatever the scale of the block's weights (`test_each_core_step_is_gamma`). Scaling every core output projection by 7 leaves the forward pass unchanged: the logits move 7e-9, against 0.375 in v1.1 (checks E5; `test_branch_norm_makes_the_core_blind_to_its_output_projections_scale`). The step stays bounded as the optimizer grows the projections, and the effective learning rate of a projection falls as 1/‖W‖, the same self-limiting behaviour as pre-norm. The branch RMS uses its own ε (1e-12 in fp32). The shared 1e-6 would shrink a branch of RMS 0.003, C24's mixer at init, by 4%.
- **C24's initialisation for every block, the core included.** No redraw. The tiny twins share every weight at step 0 (`test_tiny_twins_share_every_weight`, `test_every_block_keeps_c24s_initialisation`).
- **γ by a step-0 rule (`models.choose_gamma`).** With normalised branches, γ alone sets how strongly one pass stretches a small perturbation of the state. The rule takes the value from the ladder {0.2, 0.1, 0.05} (the paper's 0.2, halved) whose step-0 growth factor per pass is closest to 1 on a log scale: the edge of chaos. It is measured once on the arm's real blocks and calibration batch, then frozen. On the reference blocks with C-like init the growth factors are:

  | γ | 0.05 | 0.10 | 0.15 | 0.20 | v1.1 |
  |---|---|---|---|---|---|
  | tiny S₃ twin (3 seeds) | 0.904–0.912 | 1.015–1.025 | 1.123–1.142 | 1.243–1.270 | 0.816–0.819 |
  | L12 shape (2 seeds) | 0.906–0.907 | 1.016–1.017 | 1.121–1.123 | 1.228–1.233 | |

  (Checks E3: 8 passes, 4 probes, 768 tokens for the tiny twin and 256 at the L12 shape. On the test suite's toy shape, with 8-channel heads and a 40-token vocabulary, the curve is steeper (0.946 / 1.098 / 1.44), and the rule picks 0.05 there on some seeds. That is why Stage 0c measures it on C's real blocks.)

  Both shapes pick 0.1, which is now the default (`INIT_GAMMA`).
- **λ follows γ.** λ = `ANCHOR` / γ keeps the anchor γ_m·λ·e at the paper's 0.05 (`test_lambda_follows_gamma_so_the_anchor_stays_at_the_papers_value`).
- **Exit scale.** When an arm has a coda, the loop output is multiplied by a learnable scale that starts at ρ, the RMS of C24's residual where the core ends, measured on the seed's first training batch (`test_exit_scale_hands_the_coda_c24s_scale`). L-param now has 24d + 13 parameters more than C24, against 24d + 12 in v1.1.

**Why γ's verdict reversed from v1.1.** In v1.1 I picked 0.20 over 0.10 because 0.20 settled faster. That was in the old regime, where γ multiplied raw branch outputs of about 0.003–0.02 and the real steps were 0.003–0.018. Now γ is the step itself, and 0.2 makes the map chaotic.

**The cost, and why it is worth paying.** At γ = 0.1 the core learns at about half of C24's pace on the first step: 0.50–0.51 at the L12 shape (checks E4), and 0.48–0.50 for the output projections at the test shape. At γ = 0.2 it is 1.01–1.07. Even so, γ = 0.1 solves S₃ sooner. With random depth, γ = 0.2 sits on a 43–48% plateau for hundreds of steps. Seeds 1 and 2 were still on it at step 1,000, and seed 4 first reached 97% at step 1,000. γ = 0.1 has no plateau: it first reached 97% at steps 600 and 850 (seeds 4 and 3). γ is learnable, so training can raise it.

**How the rule was chosen.** I first ran the paper's γ = 0.2 with normalised branches, and after 1,000 steps it was stuck at 46–48% with random depth. I then measured the growth factors and adopted the edge-of-chaos rule. At that point γ = 0.1 had also done better on one seed. Because the rule came after the demo, I confirmed it on fresh seeds at the full 2,400-step budget (below). Those longer runs also showed that γ = 0.2 is slow rather than stuck. Stage 0c re-runs the rule on C's real blocks rather than trusting my number.

### Answers to your questions

- **(a)** Neither a larger `core_out_std` nor split γ_a / γ_m: both are fixed gains, and fixed gains diverge. Normalise the branch outputs, keep C24's initialisation, and set γ by the step-0 rule.
- **(b)** Yes, rescale on exit. Without the exit scale the coda learns at 0.12 of C24's pace at the L12 shape and the core at 0.37–0.39; with it, the coda is at 1.04 and the core at 0.50–0.51 (checks E4). Your own number was a 4× smaller relative step.
- **(c)** It was the scale first, then the depth protocol. It was not the anchor, and you do not need a 1-block prelude, a larger std or a smaller λ:
  - With the scale fixed (γ = 0.2) and R fixed at 2, the loop twin solves S₃: 99.9% at its trained depth after 1,000 steps, as the plain twin does.
  - With `r_pre ~ U{0..5}` at γ = 0.2, the r_pre passes run under no gradient on a map that stretches perturbations 1.24–1.26× per pass. S₃ then sits on a 43–48% plateau for hundreds of steps before it breaks through (seed 4, near step 1,000).
  - At the edge of chaos (γ = 0.1) the random-depth loop twin first reaches 97% at step 600–850 on two fresh seeds, which is the plain twin's pace (step 650 on seed 3). It then holds 99.8–100% from R = 2 to R = 12.
  - The anchor is 0.05 in every arm, including the fixed-depth arm that solves S₃.

### S₃ demo evidence (CPU; T = 12, d = 64, reference blocks, every matrix N(0, 0.02²), AdamW 3e-3, batch 32)

Accuracy at R = 4 after 1,000 steps (the plain twin has no R):

| Arm | Seed 1 | Seed 2 | Accuracy by R at the end |
|---|---|---|---|
| plain twin | 0.99 | 0.97 | — |
| v1.1 | 0.41 | | 0.40–0.41 at every R |
| v1.2 draft B (gain 1/ρ, projections 0.004ρ) | 0.23 | | 0.227 at every R |
| A (gain 1/ρ, C's init) | 0.24 | | 0.237 at every R |
| B, R fixed at 2 | 0.24 | | 0.236 at every R |
| normalised, γ = 0.2, random depth | 0.48 | 0.46 | R2 0.48, R8 0.46 (seed 1) |
| normalised, γ = 0.2, R fixed at 2 | 0.25 | | **R2 0.999**, R4 0.25 |
| normalised, γ = 0.1, random depth | | 0.75 (rising) | R2 0.61, R4 0.75, R8 0.81, R12 0.72 |

**Confirmation at the frozen 2,400-step budget on fresh seeds.** These runs came after the rule was chosen (checks E6):

| Arm | Seed | First step at ≥ 97% (R = 4) | Final accuracy by R (2 / 4 / 8 / 12) |
|---|---|---|---|
| plain twin | 3 | 650 | 0.999 (no R) |
| normalised, γ = 0.1 | 3 | 850 | 1.000 / 1.000 / 1.000 / 0.998 |
| normalised, γ = 0.1 | 4 | 600 | 1.000 / 1.000 / 1.000 / 1.000 |
| normalised, γ = 0.2 | 4 | 1,000, after a 43–48% plateau | 0.998 / 1.000 / 0.998 / 0.996 |
| normalised, γ = 0.05 | 3 | 1,550 | 0.981 / 0.999 / 0.999 / 0.999 |

- At γ = 0.1 the loop twin learns S₃ at the plain twin's pace.
- It keeps its answer at every depth, including R = 8 and 12, outside the training range of 2–7.
- γ = 0.2 and γ = 0.05 also get there within 2,400 steps, only later. If C's real blocks make the rule pick 0.05, expect a slower climb, not a failure.
- This is a CPU toy: T = 12, not your L32, and reference blocks, not C's. Stage 0c repeats the test on C.

## Other Stage 0 numbers carried into the plan

- **`c24_long_steps`.** 30,248 (measured_train_ratio 1.5124 at c24_steps 20,000). Re-measure it in Stage 0c, because v1.2 adds two RMS norms per core sub-block.
- **Measured C24 non-embedding counts.** L12 23,805,243; L16 23,899,360; L24 23,790,100 (`C24_MEASURED_NON_EMBEDDING`). L-param − C24 is now 24d + 13, because of the exit scale.

## Stage 0c (pre-registered, before Stage 1)

No gate depends on these runs.

1. **Wire in and test.** Wire v1.2 into C's real blocks and rerun the kit's tests on them, as in Check 6.
2. **γ by the rule.** Run `choose_gamma` at step 0 on C's real blocks with a calibration batch of at least 4,096 tokens (the seed's first training batch):
   - L-param and L-compute at L12, seed 41;
   - the tiny loop twin, A2 configuration, seed 42.

   Record every growth factor, then freeze each arm family's pick in `config.py`. I expect 0.1. If real C picks something else, use that value and report it. Do not override it.
3. **Step-0 checks on real C at the picked γ.**
   - The loop is alive: max |Δlogits(R8, R4)| > 1e-3, with a pass-step ratio in (0.6, 1.1).
   - bf16 is finite at R = 8 and R = 16.
   - The core output projections' first-step gradient L1 is at least 0.3 of the same projections in C24 (v1.1 gave under 0.1).
   - The coda's input RMS equals ρ.
4. **Tiny-twin S₃ re-pilot.** This replaces A9. Run the loop twin at the picked γ against the plain twin, A2 configuration, pilot seeds 42–45 (not the G4 seeds), 2,400 steps.
   - Pass: the loop twin reaches at least 50% at L32 (`TINY_FLOOR`) on at least 3 of 4 seeds, so that G4 can be informative.
   - Report L128 and L2048 as well.
   - If it fails, stop and report. Do not tune.
5. **Throughput.** Re-measure the L12 throughput with v1.2 and recompute `c24_long_steps`.
6. **Per-block residual growth.** Measure ‖Δx‖ per block in C24 (see the flags).

## Flags

- **The prelude learns at 0.20–0.21 of the pace of C24's first blocks on step 0, at every γ (checks E4).** This comes from the paper's rule that the start state is detached, so the prelude is trained only through the 0.05 anchor. It belongs to the design under test, so the kit keeps it. Keep it in mind when you read a G3 loss.
- **Your residual growth and branch sizes do not add up.** C24's residual grows from 0.020 (B00) to 0.181 (B04). Adding in quadrature, that is about 0.09 per block. Your reported branch outputs are ‖m‖ = 0.0033 and ‖f‖ = 0.0185, at most about 0.02 per block. Something else writes to the residual, or the branch sizes were measured on other blocks or tokens. Please measure ‖x_out − x_in‖ per block directly. ρ and every relative-step comparison rest on these numbers.
- **The map is mildly expansive at step 0 at γ = 0.1.** Growth is 1.02 per pass, so bf16 error grows slowly with R at step 0. `test_bf16_forward_tracks_fp32` now compares the loop's bf16 error at R = 4 with C24's own at the same shape. After training, depth robustness is what G2 measures.


---

# C-Loop kit v1.1: changes after the Round 24 audit

All eight FIX_BEFORE_RUN findings are fixed in code, each with a test. The five decisions the team asked to lock are set out below, with the numbers behind them. The whole suite passes on CPU (Python 3.13, PyTorch 2.16.0; the count is in README.md). None of it has yet run on C's real blocks, a GPU, bf16 training, Muon or several GPUs.

## Part 0: closing the two zero-training checks

### B vs C on val_math

Agreed: B stays killed. The split adds up: +0.0223 + 0.1632 − 0.0302 = 0.1553 BPB. Later uses of renamed variables carry 105% of that total. On those tokens C scores 3.578 BPB and B scores 5.540, a difference of 1.96 BPB per token. On the other 90% of tokens B is ahead by 0.034 BPB per token. So B's loss is a variable-binding failure, not noise.

This total (0.155) is larger than Round 23's Stage-2 mean (0.105). Record which checkpoints and which slice each number comes from so the two can be reconciled. The difference does not change the verdict.

### DP2: my Round 23 hypothesis was wrong

C already had β = 2σ ∈ (0, 2), with unit q and k, fp32 and QK-norm. I guessed β ∈ [0, 1], and that was wrong. The real fault is the order of operations in C's Triton WY and streaming kernels:

- **C's kernels:** M_t = γ_t M_{t−1} + β_t k_t (v_t − M_{t−1}ᵀ k_t)ᵀ. Along k_t the eigenvalue is γ − β ∈ (−2, 1), which is expansive whenever β > 1 + γ. The team found 0.325% of token-head steps expansive, with a minimum γ − β of −1.786.
- **Fix (the Gated DeltaNet order: decay first):** M_t = γ_t M_{t−1} + β_t k_t (v_t − γ_t M_{t−1}ᵀ k_t)ᵀ. The erase coefficient becomes γβ and the write keeps β. The eigenvalue along k is then γ(1 − β) ∈ (−1, 1). With DeltaProduct's n_h = 2, decay once per token, then run both Householder steps on the decayed state. `ReferenceDP2` does exactly this.
- **Check B** (unit key, v = 0, γ = 0.5, β = 1.9, 100 repeats): ‖M‖ grows to 4.100e14 (= 1.4¹⁰⁰) in C's order and falls to 2.095e-35 (= 0.45¹⁰⁰) in the GDN order. Over the box γ ∈ [0, 1], β ∈ [0, 2], C's order is expansive on 24.9% of the box and the GDN order nowhere.
- Negative eigenvalues survive the fix: γ(1 − β) goes down to −γ as β → 2. So the reflections that state tracking such as S₃ relies on are still available.

## Part 1: findings and fixes

| # | Finding | Fix in v1.1 | Test |
|---|---|---|---|
| 1A | γ = λ = 1 on top of C's depth-shrunk output projections gives a dead loop | `INIT_GAMMA` 0.20, `INIT_LAMBDA` 0.25; the core's output projections are redrawn at std 0.02 (decision 1) | `test_the_loop_is_alive_at_step_0`, `test_core_output_projections_are_redrawn_and_everything_else_is_c24s` |
| 1B | The readout lacks C's 1/width_mult, and there is no z-loss | `readout_scale` on `LoopedLM` and `PlainLM` (pass 384/d); `losses.lm_loss` adds a 1e-4 z-loss for every arm and both tiny twins | `test_readout_scale_multiplies_the_logits`, `test_lm_loss_*` |
| 2 | OK. C's WY Function allocates backward workspace under no_grad | Adapter rule: call the forward-only kernel when `not torch.is_grad_enabled()` (the r_pre passes). Stage 0 adds a memory check | Stage 0 |
| 3A | L16 and L24 crash on C's d % 3 window cap | Elementwise 24·tanh(x/24) cap (decision 2); the reference window uses it | `test_window_cap_is_elementwise_and_works_for_any_width` |
| 3B | `state=None` meant both "stateless" and "start of a decode" | `FRESH` sentinel starts a stateful sequence; `None` stays stateless; decode raises if a stateful call returns no state | `test_fresh_sentinel_*`, `test_a_block_that_returns_no_state_in_decode_is_an_error` |
| 4A | `draw_synced` broadcast a CPU tensor under NCCL | `broadcast_device(backend)` gives this rank's CUDA device for NCCL; the source rank is group-aware | `test_broadcast_device_follows_the_backend` |
| 5A | `param_groups` sent small 2-D gates to Muon and dropped C's μP groups | Renamed `reference_param_groups`: reference blocks only, AdamW, no Muon group. C's runs use C's own router; `loop_param_names` and `loop_param_lr` route the four loop parameters | `test_reference_param_groups_*`, `test_every_parameter_has_a_route` |
| 5B | C's router missed 1-D parameters under `prelude.` and `coda.` | `config.C_ROUTER_BLOCK_PREFIXES` = ("blocks.", "prelude.", "coda.", "core.blocks.") | `test_loop_param_names_are_exactly_the_loop_only_parameters` |
| 6A | Kernels in the spinor_exact order; the reference DP2 output path was not C's | GDN order (Part 0); `ReferenceDP2` defaults to C's `o_proj(mem·sigmoid(o_gate))`; z-loss | `test_reference_dp2_uses_the_gated_deltanet_order`, `test_reference_dp2_output_path_defaults_to_cs` |
| 7A | A dead loop could pass G2 and reach ADOPT | G2 cannot pass when BPB(R=2) − BPB(R=4) < 0.003 | `test_g2_cannot_pass_when_the_loop_ignores_extra_passes` |
| 7B | Missing training-range keys counted as informative; the example lacked S₃ "128", giving a false G4 kill | Missing keys make the probe uninformative (fail closed); the example now has "128" | `test_g4_fails_closed_when_training_range_accuracies_are_missing` |
| 7C | An uninformative probe could pass G4 | G4 passes only on an informative probe whose loop twin also reaches the floor on its training range; paired t-test with Holm; 5-point margin kept | `test_g4_uninformative_probe_can_neither_kill_nor_pass`, `test_g4_pass_needs_the_loop_twin_to_learn_its_training_range`, `test_g4_noisy_gain_does_not_survive_the_paired_test` |
| 7D | G1 passed with L-compute missing; L-compute seeds did not match the plan | G1 needs L-param seeds 43–45 and L-compute seeds 43–44 (`L_COMPUTE_SEEDS`); L-compute is reported only on those seeds | `test_g1_needs_both_l_compute_seeds`, `test_l_compute_on_the_wrong_seeds_is_not_scored` |
| 8 | OK. With C's tokenizer, k = 8 zero-shot prompts run to 561–579 tokens | k = 8 was already outside `KHOP_ZS_K`; the probe now raises if any prompt plus candidate is over 512 tokens | `test_zero_shot_refuses_prompts_longer_than_the_window` |
| 9 | The 8/3·d FFN trap | `RefSpec` documents C's widths; `check_param_budget` and the measured 23.81M for C24-L12; the arm table says its estimate is 4% low | `test_param_budget_check`, `test_block_estimate_is_within_5_percent_of_measured_c24_l12` |
| 10 | Assert the protocol fields; log OOD val_math by R | `check_protocol`: missing fields give INCOMPLETE, contradictions give INVALID; OOD math at R ∈ {1, 2, 4, 8}; G3 clause (decision 5) | `test_protocol_contradictions_are_invalid` and five more |

## The five locked decisions

### 1. Step-0 scaling

**Locked:**

- γ_a = γ_m = 0.20 and λ = 0.25, as softplus initial values, tied across passes as before.
- The core blocks' output projections are redrawn at std 0.02, with no depth shrink. In C these are `o_proj`, `w_down` and `spatial_out`.
- Prelude and coda blocks keep C24's own initialisation. I declined the suggested 0.02/√(2(P+Co)).

Check A used a synthetic core calibrated to the team's real-C branch RMS values (mixer 0.00328, FFN 0.01844 with C's shrunk output projections). The full output is in `c_loop_r24_checks.txt`.

| Setting | Step size: mixer / FFN / anchor | Anchor ÷ branches | Contraction per pass | ‖s8−s4‖/‖s4‖ | ‖s16−s8‖/‖s8‖ |
|---|---|---|---|---|---|
| v1.0: γ=1, λ=1, C's shrunk std | 0.0033 / 0.0184 / 1.0 | 46.0 | 0.062 | 1.8e-7 | 2.9e-12 |
| γ=1, λ=0.25, std 0.02 | 0.0161 / 0.0903 / 0.25 | 2.35 | 0.410 | 7.6e-3 | 4.9e-4 |
| γ=0.10, λ=0.25, std 0.02 | 0.0016 / 0.0090 / 0.025 | 2.35 | 0.906 | 4.0e-2 | 4.5e-2 |
| γ=0.15, λ=0.25, std 0.02 | 0.0024 / 0.0136 / 0.0375 | 2.35 | 0.863 | 4.5e-2 | 4.0e-2 |
| **γ=0.20, λ=0.25, std 0.02 (locked)** | 0.0032 / 0.0181 / 0.050 | 2.35 | 0.823 | 4.5e-2 | 3.2e-2 |
| γ=0.20, λ=0.25, C's shrunk std | 0.0007 / 0.0037 / 0.050 | 11.5 | 0.823 | 9.3e-3 | 6.2e-3 |
| γ=0.20, λ=1.0, std 0.02 | 0.0032 / 0.0181 / 0.20 | 9.4 | 0.482 | 2.4e-3 | 1.5e-4 |

Why these values:

- **What went wrong in v1.0.** The anchor step was 46 times the branch steps, so every pass mostly rewrote the anchor. Steps shrank about 16 times per pass and R stopped mattering. On real C the logits moved 2.62e-6 between R = 4 and R = 8.
- **Why λ = 0.25 with std 0.02.** This brings the anchor down to 2.35 times the branches, whatever γ is. λ = 1 (9.4 times) or C's shrunk init (11.5 times) makes R matter 5 to 19 times less.
- **Why γ = 0.20.** γ sets how fast the passes settle. At 0.20 and at 0.15 the state moves equally from R = 4 to R = 8 (4.5e-2). But 0.20 settles sooner: the change from R = 8 to R = 16 is 3.2e-2, against 4.0e-2 at 0.15. That matters for G2's R = 12 bar. At 0.10 the state is not settling at all (4.5e-2 from 8 to 16, more than the 4.0e-2 from 4 to 8), so R = 12 and 16 would test unsettled dynamics.
- **Why prelude and coda keep C24's init.** Then L-param and C24 are identical at step 0 outside the core, so any gap between them comes from the loop. The suggested 0.02/√(2(P+Co)) would raise those blocks' std relative to C24's 0.02/√24 by 22% for L12 L-param (P+Co = 8) and by 2.4 times for L12 L-compute (P+Co = 2). It would also break the calibration between C's init and its depth-μP learning rates, with no measured benefit to offset that.
- **Reproduced in the kit.** With the reference blocks at step 0, v1.1 gives a contraction of 0.82 per pass and max |logits(R=8) − logits(R=4)| of 1.6e-2 to 2.6e-2. v1.0's settings give 0.063 and 6e-8 to 8e-8.

### 2. Window output cap

**Locked:** an elementwise 24·tanh(x/24) cap for C24 and every arm, at every shape. I rejected a 32-channel cap, which would add new channel coupling with nothing to justify it. I also rejected dropping the cap, which would remove a guard that C was trained with.

- The elementwise cap removes the d % 3 requirement, so L16 (d = 416) and L24 (d = 352) can be built.
- For |x| ≤ 4 the cap is within 1% of the identity, since 6·tanh(1/6) = 0.9908. The 3-vector cap behaves the same way on vectors of norm ≤ 4. So the two caps differ only on outliers, and both bound those at 24.
- **Stage 0 check.** On an archived C checkpoint, swap the cap without retraining. It passes if val BPB moves by at most 0.003. Also report the share of window-output entries with |x| > 4. Fairness does not depend on this check, because every arm is retrained with the same cap. The check tells you whether old C numbers remain comparable.

### 3. DP2 output path

**Locked:** keep C's `o_proj(mem·sigmoid(o_gate))`. Do not add a per-head rms(mem) or a SiLU gate.

- **One change at a time.** The baseline already changes in two ways (the GDN order and the z-loss). A third change would make any Stage 0 regression impossible to attribute.
- `ReferenceDP2` now uses C's output path by default, so the kit's tests exercise the same path. The GDN paper's path remains an option.
- C24 is retrained in Stage 1 anyway. Stage 0 re-runs C's S₃ check with the fixed kernel. Expect at least 90%. Below 75%, stop and investigate before Stage 1.

### 4. Loop-parameter learning rates and the two-pass gradient

**Locked:**

- γ_a, γ_m, λ and the bridge generators go to Adam with lr = base_lr·ds and no weight decay. Here ds = √(4/L_C24), where L_C24 is C24's block count at that shape (12, 16 or 24). The same value applies to every arm at a shape (`loop_param_lr`).
- Build C's router with L = L_C24 for every arm as well. L-compute has only P + 4 + P blocks, 6 at L12; if the router counted those, L-compute's shared blocks would get a larger ds than the same blocks in C24.
- Keep the raw sum of the two BPTT passes' gradients; do not divide it by 2.

Why:

- **Why base_lr·ds.** The loop scalars are 1-D per-block parameters, the same kind as C's `adam_block1d` group, which trains at base_lr·ds.
- **Why not divide the gradient by 2.** Dividing the summed gradient by 2 is an exact constant rescale. Adam divides each parameter's step by that parameter's own gradient RMS, and Muon orthogonalises its update, so the factor cancels in both (up to ε). The one place it matters is global-norm clipping, which sees the larger summed gradient. So log every run's clip fraction (`diagnostics.ClipCounter`, results field `clip_fraction`). The scorer flags a loop arm that clips more than twice as often as C24.
- **L-compute's learning rate.** L-compute uses the LR multiplier chosen for L-param and gets no sweep of its own.

### 5. Gates

**Locked:** all four gates.py patches, plus OOD math as a G3 pass condition. The OOD-math bar is +0.05 BPB; a gap above +0.03 is only flagged.

- **G2 (7A).** On top of the R = 8 and R = 12 bars, a pass needs BPB(R=2) − BPB(R=4) ≥ 0.003, so a loop that ignores its extra passes cannot pass. It lands in the middle band, which gives KEEP C24, never ADOPT.
- **G4, when a probe counts (7B).** A probe is informative only if every seed of the unlooped twin reports all its training-range accuracies (k-hop at k = 1–4, S₃ at length 128) and their mean is at least 50%. A missing key makes the probe uninformative.
- **G4 pass and kill (7C).** A pass needs one informative comparison (k-hop at k = 6 or 8, or S₃ at length 2048) that meets all of these:
  - the loop twin leads by at least 5 points at R = 8;
  - the paired t-test rejects after Holm correction across the informative comparisons, at α = 0.05;
  - the loop twin itself reaches 50% on its training range at R = 8.

  The kill bar is unchanged: the loop twin is never ahead on any informative comparison at any R ∈ {2, 4, 8, 12}. With no informative probe, G4 is "not run" and the decision is INCOMPLETE.
- **G1 (7D).** All three L-param seeds (43–45) and both L-compute seeds (43, 44) must be present. If any is missing, G1 is "not run". A NaN or spike abort in any run is still a kill.
- **G3 (OOD math).** G3 now also needs the paired mean OOD-math gap (L-param at R = 4 minus C24) to be at most +0.05 BPB. Above +0.03 the report flags it. If the math fields are missing, G3 is "not run", but an in-distribution kill still fires. Check C (3 seeds, paired SD 0.0524, SE 0.0303): a +0.05 bar wrongly blocks a truly neutral loop 4.9% of the time and blocks a B-sized gap (+0.105) 96.5% of the time. A +0.03 bar would wrongly block 16.1% of neutral loops, which is why it stays a flag. OOD math is logged at R ∈ {1, 2, 4, 8}.
- **Protocol (item 10).** The results file needs a `protocol` section with these fields:
  - `eval_R`, which must be 4;
  - `tail_mode`;
  - `val_set`;
  - `c24_steps`.

  Every 24M run must carry `tail_mode` and `val_set`, and both must match the protocol. Loop runs may carry `eval_R`, and it must be 4. Each run's `steps` must equal `c24_steps`, or `c24_long_steps` for C24-long. Once C24-long exists, `measured_train_ratio` and `c24_long_steps` are required, and `c24_long_steps` must be within 1% of round(`c24_steps` × ratio). Missing fields give INCOMPLETE. A contradiction gives INVALID, ahead of every other decision.

**Decision order in v1.1:** INVALID → G1 kill → INCOMPLETE (protocol) → any other kill → INCOMPLETE (a gate cannot be scored) → KEEP C24 (no kill, not all of G1–G4 pass) → RUN STAGE 3 → ADOPT or KEEP C24 (G5).

## Stage 0 additions (pre-registered)

1. **DP2 kernel.** Put the GDN order in both the WY and the streaming kernels. WY and streaming must match a sequential reference to within 1e-3 in fp32 at T = 530 (> W). The count of token-head steps with γ(1 − β) ≤ −1 must be 0.
2. **Forward-only dispatch.** A training step's peak memory at r_pre = 5 must be within 10% of the same step at r_pre = 0.
3. **Cap swap** on an archived C checkpoint, without retraining: val BPB must move by at most 0.003. Report the share of |x| > 4.
4. **S₃ with the fixed kernel.** Expect at least 90%. Below 75%, stop and investigate.
5. **All three shapes.** Build L12, L16 and L24 with C's real blocks and record their non-embedding counts. C24-L12 must be within 2% of 23.81M (`check_param_budget`).
6. **The kit's tests on C's blocks.** Rerun them with C's factory (`stack_factory`, or `block_factory` with `core_out_suffixes=C_CORE_OUT_SUFFIXES`, plus `readout_scale=384/d`). Three checks must pass:
   - decode parity within 1e-3 at R = 4 and R = 8;
   - the loop is alive at step 0;
   - every parameter has a route.
7. **Training-compute ratio.** Measure it from tokens per second and record it as `measured_train_ratio`. Then set `c24_long_steps` = round(`c24_steps` × ratio).

## Still untested here

C's real blocks and kernels, a GPU, bf16 training dynamics, Muon, several GPUs or DDP, torch.compile, C's tokenizer with the zero-shot probe, and Suite 4B's S₃ harness.
