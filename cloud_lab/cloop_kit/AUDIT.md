# Audit checklist for the C-Loop kit, v1.2

Please audit v1.2 before any run. As before, the aim is to find any bug that could produce a false green, a false kill, or an unfair handicap for either C24 or the loop arms. The plan it implements is the doc "C-Loop test plan: hardened C plus a looped core". The paper is Gemini Neon & Korobochka, *From Non-Local Open Spinor Dynamics to the Looped Transformer* (101 pages).

v1.2 answers the Stage 0 / 0b report: the window cap, the S₃ check and the tiny loop twin's collapse. Section A0 asks you to confirm the v1.2 changes. Section A is the v1.1 list, with the rows that v1.2 replaced marked. Section B is the v1.0 checklist, updated. Section C lists what was not tested here.

For each item, report "OK" or a concrete problem with file, line and a fix.

## A0. Confirm the v1.2 changes

| # | Confirm that | Where |
|---|---|---|
| 3.1 | Every core branch output is RMS-normalised before its step, with ε = 1e-12 in fp32; a step is then γ whatever the weights' scale, in the whole-sequence and the decode path alike | `LoopCore.one_pass`; `config.BRANCH_NORM`, `BRANCH_RMS_EPS`; `test_each_core_step_is_gamma`, `test_branch_norm_makes_the_core_blind_to_its_output_projections_scale`, the decode-parity tests |
| 3.2 | Every block of every arm keeps C24's initialisation, the core included. The tiny twins share every weight at step 0 except the unlooped twin's output projections, which v1.2.2 redraws at 0.02 (Stage 0b A2's init); the loop twin keeps C's own (Stage 0c 5B) | `build_looped`, `build_tiny_twins`; `test_every_block_keeps_c24s_initialisation`, `test_tiny_twins_share_every_weight_but_the_plain_twins_output_projections` |
| 3.3 | γ comes from `choose_gamma`: the ladder value (0.2, 0.1, 0.05) whose step-0 per-pass growth factor is closest to 1 on a log scale, measured with a calibration batch of at least 4,096 tokens and 4 probes; λ = 0.05/γ unless given | `models.step0_growth`, `choose_gamma`; `LoopCore(init_lambda=None)`; `test_choose_gamma_picks_the_edge_of_chaos`, `test_lambda_follows_gamma_so_the_anchor_stays_at_the_papers_value` |
| 3.4 | An arm with a coda multiplies the loop output by a learnable scale that starts at ρ, the RMS of its unlooped counterpart's residual where the core ends, measured on the seed's first training batch; C's blocks cannot be built without `calib_idx` or `rho` | `build_looped`, `measure_rho`, `LoopedLM.exit`; `test_rho_is_the_unlooped_counterparts_residual_rms_where_the_core_ends`, `test_exit_scale_hands_the_coda_c24s_scale`, `test_custom_blocks_calibrate_the_exit_scale_on_real_data` |
| 3.5 | `exit_log_scale` is routed with the other loop parameters (Adam, base_lr·ds, no weight decay) and L-param − C24 = 24·d + 13 | `config.LOOP_PARAM_NAMES`; `test_parameter_count_against_c24`, `test_loop_param_names_are_exactly_the_loop_only_parameters` |
| 1 | The window cap is elementwise 2·tanh(x/2), applied before the output projection, in C24 and every arm | `config.WINDOW_CAP`; `ReferenceWindow.cap`; `test_window_cap_is_elementwise_before_the_output_projection` |
| 2c | v1.2.3: S₃ can pass G4 only if at least one unlooped G4 seed reaches 0.75 at L2048 (the length-general mode Check 4 found on s42); the guard can only block a pass, never make one, and leaves k-hop alone | `config.G4_S3_MODE_GUARD`; `gates.gate_g4`; `test_g4_s3_cannot_pass_when_no_unlooped_seed_is_in_the_length_general_mode`, `test_g4_s3_can_pass_once_the_sample_holds_the_unlooped_mode`, `test_g4_mode_guard_leaves_khop_alone` |
| 2b | The expansive check is strict, γ(1 − β) < −1.0, in fp32; the Stage 0 kernel check counts `< −1`, not `≤ −1` | `blocks.expansive`, `config.EXPANSIVE_EIG`; `test_strict_expansive_check` |
| 2a | G4 reads only seeds 50–73 (24 since v1.2.3); S₃'s training-range key is L32; `TINY_S3_STEPS` = 2,400 for both twins | `config.TINY_SEEDS`, `TINY_IN_RANGE`, `TINY_S3_STEPS`; `gates._tiny_seed_keys`; `test_g4_ignores_pilot_seeds` |

Decisions to challenge if you disagree (reasons and numbers in `CHANGES.md`):

- Normalised branches instead of a larger `core_out_std` or a fixed gain (fixed gains diverged in the S₃ demo).
- γ at the edge of chaos (0.1 at the reference shapes), trading about half of C24's step-0 learning speed for a map that is not chaotic under the paper's random-depth protocol.
- The prelude keeps the paper's detached start state, so it learns only through the 0.05 anchor (about 0.2 of C24's pace at step 0).
- 2·tanh(x/2), accepted although it fails Check 3's zero-shot bar (+0.0073 against 0.003).

## A. Confirm the v1.1 fixes (rows marked "v1.2" are replaced by A0)

| # | Confirm that | Where |
|---|---|---|
| 1A (v1.2) | Replaced by A0 3.1–3.3: no redraw; γ from the step-0 rule, λ = 0.05/γ | — |
| 1A | The loop is alive at step 0 on C's blocks: pass-step ratio between 0.6 and 1.1 and max \|logits(R=8) − logits(R=4)\| above 1e-3 (v1.1's upper bound of 0.95 assumed near-identity steps) | `test_the_loop_is_alive_at_step_0` with C's factory |
| 1B | `readout_scale = 384/d` is applied exactly once (kit readout or C's, not both); `lm_loss` with z = 1e-4 is used by every arm and both tiny twins | `LoopedLM.readout`, `PlainLM.readout`, `losses.lm_loss` |
| 3A (v1.2) | The cap is elementwise, so L16 (d = 416) and L24 (d = 352) build; its bound is now 2.0 (A0, row 1) | `ReferenceWindow`; C's window block |
| 3B | C's adapter maps `FRESH` to its own empty state and returns a state in every stateful call; `None` stays stateless | `loop.FRESH`, `_require_state`; `test_a_block_that_returns_no_state_in_decode_is_an_error` |
| 4A | `draw_synced` broadcasts a CUDA tensor on this rank's device under NCCL, from the group's first global rank | `depth.broadcast_device`, `DepthSampler.draw_synced` |
| 5A | C's runs never call `reference_param_groups`; C's router handles everything except the four loop parameters, which go to Adam at `loop_param_lr(base_lr, L_C24)` with no weight decay; no 2-D gate and no 3-D bridge tensor reaches Muon | `loop.loop_param_names`, `loop_param_lr`; C's `NameRoutedMuPHybridMuonAdamW` |
| 5A | C's router is built with L = C24's block count for every arm at a shape, L-compute included (6 blocks at L12) | C's optimizer construction |
| 5B | C's router uses the block prefixes ("blocks.", "prelude.", "coda.", "core.blocks.") and every parameter has a route | `config.C_ROUTER_BLOCK_PREFIXES`; `test_every_parameter_has_a_route` with C's names |
| 6A | C's WY and streaming kernels use the Gated DeltaNet order, M_t = γ M + β k (v − γ Mᵀk)ᵀ, and agree with a sequential reference to 1e-3 in fp32 at T = 530 | C's kernels; `blocks.dp2_eigenvalue`; `test_reference_dp2_uses_the_gated_deltanet_order` |
| 6A | The reference DP2's default output path is C's `o_proj(mem·sigmoid(o_gate))`, with no per-head norm | `ReferenceDP2(out_norm=False, gate="sigmoid")` |
| 7A | G2 cannot pass when BPB(R=2) − BPB(R=4) < 0.003 | `gates.gate_g2` |
| 7B | A probe with any missing training-range key is uninformative; the example has S₃ at 128 | `gates._in_range_mean`; `examples/results_example.json` |
| 7C | G4 passes only if a comparison is informative, the loop twin reaches 50% on its own training range at R = 8, leads by ≥ 5 points at R = 8, and survives Holm across the informative comparisons on a paired t-test | `gates.gate_g4`; `stats.paired_t`, `stats.holm` |
| 7D | G1 needs L-param seeds 43–45 and L-compute seeds 43–44; L-compute info uses only those seeds | `gates.gate_g1`, `l_compute_info`; `config.L_COMPUTE_SEEDS` |
| 8 | The zero-shot probe raises if any prompt plus candidate exceeds 512 tokens and uses k ∈ {1, 2, 3, 4, 6} | `khop.score_code_probe`, `config.KHOP_ZS_K`, `ZS_MAX_TOKENS` |
| 9 | C24-L12 built from C's factory has 23.81M non-embedding parameters (within 2%), not the 30.98M that `RefSpec`'s 8/3·d FFN would give | `models.check_param_budget`, `config.C24_MEASURED_NON_EMBEDDING` |
| 10 | Missing protocol fields give INCOMPLETE; contradictions (eval_R ≠ 4, a run's tail or validation set ≠ the protocol's, steps ≠ `c24_steps`, C24-long steps ≠ round(`c24_steps` × measured ratio) by more than 1%) give INVALID | `gates.check_protocol`, `decide` |
| G3 | G3 passes only with the paired mean OOD-math gap ≤ +0.05 BPB (flag above +0.03); missing math fields make G3 "not run", but an in-distribution kill still fires | `gates.gate_g3`; `config.G3_MATH_PASS`, `MATH_FLAG` |

Decisions to challenge if you disagree (reasons and numbers in `CHANGES.md`):

- Prelude and coda keep C24's init (in v1.2 the core does too).
- The summed two-pass gradient is kept, not halved; clipping is watched instead (flag: loop arm's clip fraction > 2 × C24's).
- C's DP2 output path is kept as is.
- OOD math is a G3 pass condition at +0.05, not +0.03.

## B. v1.0 checklist, updated

### 1. Faithfulness to the paper's loop

| Check | Where | Paper |
|---|---|---|
| Each core sublayer is a post-RMSNorm small step, z ← RMS(z + γ·RMS(branch)), with RMS having no gain (the inner RMS is v1.2's) | `loop.py`, `LoopCore.one_pass`, `rms` | Theorem 1, Limit 3 (p12–13) |
| The anchor e is the post-prelude state, added inside every FFN step as γm·(RMS(FFN(z)) + λ·e) | `LoopCore.one_pass`, `LoopedLM.forward` | Limit 4 (p13); §7.3 rule iii (p49) |
| γa, γm and λ are one value per core block, shared by every pass; softplus keeps them positive | `LoopCore.__init__`, `scalars` | rule i (p49) |
| Q is applied at every pass entry, the first included; it is block-orthogonal and starts at I | `CycleBridge`, `one_pass` | rule ii (p49) |
| Training runs r_pre ~ U{0..5} passes under no_grad, detaches s (also when r_pre = 0), then runs 2 passes with gradient; e stays attached | `LoopedLM.forward` | rule iv and eq. 7.7 (p49) |
| The loop starts from s_0 = e | `LoopedLM.forward` | eq. 7.7 |

Deliberate deviations, all stated in the plan:

- The core is C24's middle four C blocks, [D,D,W,D]-type, not the paper's three attention blocks.
- Prelude and coda are C24's own pre-norm blocks, not post-norm blocks.
- The bridge acts on 32-channel blocks of the residual stream. The paper's acts per attention head; C's residual has no head split.
- Each branch output is RMS-normalised before its step (v1.2), because C's blocks write outputs at a pre-norm residual's scale, not the unit state's. γ comes from the step-0 edge-of-chaos rule (0.1 at the reference shapes), with λ = 0.05/γ. The sections of the paper on the loop give no initial value.
- When there is a coda, the loop output is rescaled to C24's residual RMS before it (v1.2).
- Injection is additive (Limit 4), not Huginn's concatenation adapter.

### 2. Gradient path

- `test_start_state_is_detached_so_prelude_learns_only_through_the_anchor`: with λ ≈ 0, the prelude must get no gradient.
- `test_graph_size_does_not_grow_with_r_pre`: the number of saved autograd tensors must be the same for r_pre = 0, 1 and 5. This does not see workspace that a custom autograd Function allocates under no_grad; Stage 0's memory check does.
- `test_training_value_equals_eval_at_r_pre_plus_two`: a training forward with r_pre = r must equal an evaluation forward at R = r + 2.
- With C's blocks: check that no dropout or other train-only randomness makes the r_pre passes differ from evaluation passes in ways the plan does not intend.

### 3. State and decode

- Each pass keeps its own DP2 states and window caches: `init_cache` and `decode_step` in `loop.py`, all starting at `FRESH`.
- R is fixed for a whole sequence.
- Decode parity: the reference blocks match to about 1e-14 in fp64. On real C with v1.0 the gap was 7.15e-7 at R = 4 and 4.77e-7 at R = 8 (T = 530). Re-check after the kernel fix; it must stay below 1e-3.

### 4. RNG, data order and seeds

- `DepthSampler` is seeded from run seed + 777001, never from the data RNG. Loop arms see exactly C24's batches for the same seed.
- r_pre is drawn once per optimizer step, shared by every micro-batch and every GPU.
- The sampler's state is in the checkpoint: `test_resume_reproduces_the_unbroken_run`.
- Seeds 41 and 42 only select the shape and learning rates; the gates read 43–45 (43–44 for L-compute and C24-long).
- k-hop training batches depend only on (seed, step); test sets use a separate fixed seed.

### 5. Optimizer, DDP and parameter count

- `LoopCore` replaces the core blocks' `norm1` and `norm2` with Identity, so no parameter goes unused (DDP). Set `prenorm_names` if C names its pre-norms differently; `test_parameter_count_against_c24` must still show L-param − C24 = 24·d + 13 with the reference blocks (v1.2 adds the exit scale).
- If C's mixer normalises its own input internally, the core normalises twice. Check this.

### 6. Numerics

- `rms`, the reference DP2 recurrence, the bridge's matrix_exp and `lm_loss` run in at least fp32.
- `test_bf16_forward_tracks_fp32` compares the loop's full-bf16 error at R = 4 with C24's at the same shape; at step 0 the v1.2 core map grows perturbations about 1.02× a pass at γ = 0.1 (1.24× at 0.2), so the error grows slowly with R. Check C's kernels in bf16 at R = 8 and 16 for overflow (DP2 state norm, window max logit).

### 7. Gates

| Gate | Pass | Kill |
|---|---|---|
| G1 | No NaN/Inf and no spike abort; all of L-param 43–45 and L-compute 43–44 present | Any failure |
| G2 | mean BPB(R=8) − BPB(R=4) ≤ +0.01, mean BPB(R=12) − BPB(R=4) ≤ +0.03, and mean BPB(R=2) − BPB(R=4) ≥ 0.003 | mean BPB(R=8) − BPB(R=4) > +0.05 |
| G3 | paired mean L-param(R=4) − C24 ≤ +0.01, no seed above +0.02, and paired mean OOD-math gap ≤ +0.05 | mean ≥ +0.03 |
| G4 | on an informative comparison (k-hop at k = 6 or 8, S₃ at 2048): loop twin at R = 8 ahead by ≥ 5 points, paired t-test rejected after Holm at α = 0.05, loop twin ≥ 50% on its training range at R = 8; for S₃, at least one unlooped G4 seed ≥ 0.75 at 2048 (v1.2.3) | not ahead on any informative comparison at any R in {2, 4, 8, 12} |
| G5 | L-param(R=4) − C24-long ≤ +0.01 and either ≤ −0.01, or zero-shot k-hop (mean of k = 3, 4, 6) ahead by ≥ 5 points on both seeds, the probe counting only if C24's k = 1 accuracy ≥ 50% | none |

- Tiny k-hop is scored by exact match over the full vocabulary. The restricted 8-way accuracy is stored too.
- `stats.py` reimplements the t tail; `tests/test_stats.py` checks it, the paired test and Holm against SciPy and statsmodels.

### 8. The k-hop task

- Every prompt has a single right answer, and lines are shuffled across chains.
- The tiny prompt length is 32(k+1) + 2 tokens: 290 at k = 8, inside the 512 window.
- Zero-shot: C's tokenizer gives 0/200 boundary mismatches and one token for each of " 10".." 99" (Round 24, item 8).

### 9. Planning numbers

`cloop/arm_table.py` must reproduce the plan's arm table and budget; `tests/test_arm_table.py` checks them. Parameter counts are estimates (8.27·d² per block, 4% low at C24-L12); Stage 0 replaces them with measured counts and measured speed.

### 10. Ways a false green could still get through

- Evaluating a loop arm at any R other than 4 for G3 or G5 (the scorer checks declared fields, not what the harness actually did).
- Tuning L-param's learning rate on seeds 43–45.
- A tiny loop twin that trains with more steps or a different optimizer than its unlooped twin.
- Old-order DP2 kernels left in any arm, or a cap that differs between arms.
- A γ picked by looking at Stage 1 results instead of by `choose_gamma` at step 0, or a pick that differs between seeds of one arm family.
- Pilot seeds (42–49) or the Stage 0c re-pilot's seeds entering G4.
- A loop arm whose router computes ds from its own block count.

## C. Not tested here

C's real blocks and kernels, GPU execution, bf16 training dynamics, Muon, multi-GPU or DDP, torch.compile, C's tokenizer with the zero-shot probe, and Suite 4B's S₃ harness. The reference blocks are simplified stand-ins.
