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
