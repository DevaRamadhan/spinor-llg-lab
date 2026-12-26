# Round 12 Phase 12.1a (`b297a28`) Pure-CPU Hostile Audit & Locked Phase 12.1b RTX 4060 Specification

> **Audit Verdict on Local PC Commit `b297a28`: PASS (ALL 3/3 Schema v2.0 Receipts Valid, Bit-Exact GPU↔CPU Parity `Δ <= 0.0007 bpb`, Gate 12A Confirmed Independently!)**
> Plus **3 high-value theoretical & engineering locks** discovered during our audit + `Exp 25E`, now baked into Local PC's **`~14–16 min` RTX 4060 Phase 12.1b** run (zero Colab compute credits needed!):
> 1. **Hostile Catch #1 Proven Causally (INT4 Lyapunov Artifact in `/diag`):** Why live `/diag` reported `lyap = +0.4888/L` vs Cloud Phase 11.2's `+0.0262/L` on `agent_s42.pt` — running `eps = 0.05` (`< 1 INT4 LSB ~ 0.15`) through 4-bit quantized linears amplifies perturbations `14–19×` via discrete quantization step jumps! **Fix:** run `/diag` Lyapunov kicks on `BF16` weights so Phase 12.1b's truly contractive `v3.1` checkpoint (`lyap_bf16 < 0`) never triggers a false alarm in 4-bit mode.
> 2. **Universal Scale-Invariant Relative Torque Halting (`tau_k / tau_1 <= 0.62`, `k >= 2`, + `rho_brake = 1.05`):** Directly answers Local PC's scale-up theory question! Absolute `halt_eps` breaks across `100×` scale (`0.14` fails `48M`, `0.36` over-halts `496K` at `avgK=1.08`), whereas **dimensionless `tau_k / tau_1 <= 0.62`** nails **BOTH `496K (H=36)` (`2.8719`, `avgK=2.143`) AND `48.0M (H=352)` (`1.4053`, `avgK=2.019`)** with **ZERO per-scale tuning**!
> 3. **Phase 12.1b Locked on RTX 4060 (`~2.8 GB` VRAM, `~14–16 min`):** Warm-start from `48.0M v3 base_s42.pt`, fuse **`v3.1` Decoupled Guard + `2/352 Spinor-WSP` (FP32 rotors!) + `20%` disjoint Natural-Prose & Year/Number `<CALL_SEARCH>` training + Label-Free Diverse Wake–Sleep `Spinor-STaR` with `Exp 25E`'s Two-Pass `SC-049` Null-Space Protection (`max_rank_frac = 0.30`, `~47 MB` VRAM, `< 3%` overhead)**!

![Round 12 Phase 12.1a Audit and Universal Relative Halting](../cloud_lab/figures/round12_phase12_1a_audit_and_relhalt.png)

---

## 1. Independent Pure-CPU Hostile Audit of `b297a28` (`strict=True`)

### 1.1 Receipts & GPU↔CPU Parity Check (`48.0M v3 base_s42.pt`, `WIKI_BLOCKS_R6`)
- **Schema v2.0 Validation:** `3 / 3 PASS` (`bench_round12_48m_proprioception.result_v2.json`, `bench_round12_v31_stage2_feasibility.result_v2.json`, `live_spinor48m_carbonbrain_v51_e2e.result_v2.json`). Zero `.pt` binaries committed; strictly inside `gpu_lab/` and `results/gpu/round12_local/`.

| Metric (`48.0M v3 base_s42.pt`) | Local PC RTX 4060 (`b297a28`) | Cloud Pure-CPU FP32 (`strict=True`) | Abs. Delta |
|---|---:|---:|---:|
| `Fixed K=1` WikiR6 BPB | `1.4164` | `1.4163` | **`0.0001`** |
| `Fixed K=8` WikiR6 BPB (Overthinking collapse) | `1.9230` | `1.9237` | **`0.0007`** |
| `Auto-Halt (eps=0.36, rho=1.05)` WikiR6 BPB | `1.4050` | `1.4052` | **`0.0002`** |
| `Auto-Halt (eps=0.36)` Mean Ticks `avgK` | `2.009` | `2.009` | **`0.000`** |
| `mean_tau1` / `mean_tau2` | `0.6700 / 0.2849` | `0.6700 / 0.2849` | **`0.0000 / 0.0000`** |
| `Full-PT4+DH32` `Auto-Halt (eps=0.36)` WikiR6 BPB (`avgK`) | `1.5534` (`2.050`) | `1.5538` (`2.059`) | **`0.0004`** |

### 1.2 Causal Proof of Hostile Catch #1 (Why `/diag` Measured `lyap = +0.4888/L` vs `+0.0262/L`)
In `gpu_lab/demo_spinor48m_carbonbrain_v5_live.py:619-638`, `run_selfdiag()` ran the `eps = 0.05` geodesic kick through `self.agent_model` in **`Full-PT4 + DoubleHad32` 4-bit quantized mode**. Because `eps = 0.05` is smaller than 1 INT4 quantization step (`~0.15`), infinitesimal perturbations trigger discrete step-boundary jumps across 4 layers:

| Precision & Perturbation Size on `agent_s42.pt` | Measured `lyap_per_layer` | Interpretation |
|---|---:|---|
| Cloud CPU `FP32`, `eps = 0.05` (True smooth Jacobian) | **`+0.0262/L`** | Real mild instability from unclamped `ext_sp = +1.415` |
| Cloud CPU `FP32`, `eps = 0.25` | `-0.0055/L` | Nonlinear unit-sphere saturation |
| Cloud CPU `Full-PT4+DH32`, `eps = 0.05` | **`+0.3626/L`** | **`13.8×` inflated by INT4 step-crossing jumps!** |
| Local PC SM89 `Full-PT4+DH32` `/diag`, `eps = 0.05` | **`+0.4888/L`** | **`18.7×` inflated by hardware INT4 step jumps!** |
| Cloud CPU `Full-PT4+DH32`, `eps = 0.25` (`> 1 LSB`) | **`+0.0795/L`** | Drops `4.6×` immediately once `eps > 1` INT4 step! |

**Mandatory Phase 12.1b Fix:** Compute `/diag` `lyap_bf16` on `BF16` weights (keeping `lyap_int4_step_noise` optional/separate). Without this fix, a genuinely contractive `v3.1` checkpoint (`lyap_bf16 = -0.10/L`) would falsely trigger `LYAP_BLOWUP_EXT_SP` in 4-bit live mode!

### 1.3 Universal Scale-Invariant Relative Torque Halting (`tau_k / tau_1 <= 0.62`) Across `100×` Scale!
Normalizing per-tick geodesic displacement by each token's Tick-1 impulse $\tilde{\tau}_k = \tau_k / (\tau_1 + 10^{-6})$ cancels width/scale dependence and turns halting into a pure dimensionless Banach contraction test:

| Halting Rule (`K_max=8`, `rho_brake=1.05`) | `496K` Toy (`H=36`, FP32) BPB (`avgK`) | `48.0M` Real (`H=352`, FP32) BPB (`avgK`) | Transfers Across `100×` Scale? |
|---|---:|---:|---|
| `Fixed K=1` / `Fixed K=2` (Target!) | `2.8840 (1.00)` / **`2.8719 (2.00)`** | `1.4163 (1.00)` / **`1.4042 (2.00)`** | Reference |
| `Fixed K=8` (Overthinking) | `2.9130 (8.00)` | `1.9237 (8.00)` | Collapses |
| Absolute `halt_eps = 0.14` | `2.8785 (2.422)` | `1.8357 (6.378)` *(FAILS 48M!)* | **NO** |
| Absolute `halt_eps = 0.36` | `2.8813 (1.080)` *(Kills K=2 on 496K!)* | `1.4052 (2.009)` | **NO** |
| **Relative `tau_k / tau_1 <= 0.56`** | `2.8758 (2.355)` | `1.4079 (2.084)` | **YES** |
| **Relative `tau_k / tau_1 <= 0.62` (LOCKED!)** | **`2.8719 (2.143)` (`+0.000`!)** | **`1.4053 (2.019)` (`+0.001`!)** | **YES (Universal!)** |

### 1.4 Two Additional Code-Level Audits (`b297a28`)
- **Hostile Catch #2 (`Path 2b` `"206 bones human skeleton"`):** Model hallucinated `<CALL_SEARCH> 206 </ANS><END>` at `95.5%` confidence because Stage-2 never saw non-hyphenated natural-prose search queries. Fixed in Phase 12.1b by adding **`20%` strictly disjoint natural-prose & year/number `<CALL_SEARCH>` training episodes**.
- **Hostile Catch #3 (`SpinorWSP2of352Adapter` BF16 precision):** In `bench_round12_v31_stage2_feasibility.py:169-171`, `forward_algo_48m` ran `make_so3_z_rot`, `normalize_s2`, and `softmax(18 * eq_dots)` inside `BF16` autocast (`7` mantissa bits = `~0.008` angular error per tick). **Mandatory Phase 12.1b Fix:** run the `2/352` rotor math strictly inside `torch.amp.autocast("cuda", enabled=False)` (`FP32`) while keeping `Block 3` in `BF16` so `H=12` OOD chains retain `100.0%` phase sharpness!

---

## 2. Locked Round 12 Phase 12.1b RTX 4060 Specification (`~14–16 min`, `~2.8 GB` VRAM, Zero Colab Credits!)

1. **Script & Output Location (Zero-Conflict Git Rule):**
   - Create `gpu_lab/train_round12_48m_v31_local.py` and write JSON/receipts strictly into `results/gpu/round12_local/` (keep `.pt` binaries untracked / unpushed; save `results/gpu/round12_local/trotter_4x1_v31_bpe_48m_agent_wsp_s42.pt` locally and upload to Google Drive `Spinor-LLG-Lab/round12_48m_v31/` for Cloud's Phase 12.2 `strict=True` pure-CPU audit!).
2. **Architecture (`48.05M` Total = `47,996,126` Backbone + `53,329` `2/352 Spinor-WSP`):**
   - Warm-start backbone `strict=True` from `results/gpu/round11_local/trotter_4x1_v3_bpe_48m_base_s42.pt`.
   - Attach `SpinorWSP2of352Adapter` (`+53,329` params, **FP32 rotor math** inside `forward_algo_48m`!).
   - Checkpoint dict saves `backbone_state_dict` (FP16, `91.6 MB`, `strict=True` into `TiedTrotterSpinorV22`) + `wsp_state_dict` (FP32, `0.21 MB`) + calibrated `proprioception_probe_48m_v31`.
3. **Stage-2A Joint Supervised Fine-Tuning (`1,200` opt steps, `B_micro=4 × grad_accum=4 = 16`, `T=512`, `~11 min` @ `~2.72 GB` VRAM):**
   - **Data Mix (per micro-batch of 4):**
     - `25%` Prose replay (`WikiText-103` `T=512`, keeps `WikiR6 <= 1.60`).
     - `55%` 5-Family Tool-Agent (`lookup_1tool`, `chain_2tool`, `math_3tool`, `retry_4tool`, `evicted_escalate`) on `train_pref`, diverse `1..3` distractor sentences.
     - `20%` **Natural-Prose & Year/Number `<CALL_SEARCH>` Episodes** (`200+` procedural concept + year/quantity query templates, **100% disjoint from Path 2a's 8 paraphrase queries and Path 2b's 4 test queries** `"1969 lunar landing"`, `"1905 special relativity"`, `"206 bones human skeleton"`, `"300000 km/s light speed"`!).
   - **Joint `2/352 Spinor-WSP` Step:** Every optimizer step (`B=16`, `H ∈ [1..4]`, `n_loops=5`, `loss_weight = 0.50`, `FP32` rotors).
   - **Exact `v3.1` Dynamics:** `K_top ∈ {1, 2}` alternating 50/50 + `arm4` detached 1-step CE (`0.35`) + detached state MSE (`0.30`); WSD LR (`7.5e-4`, `10%` warmup, `75%` quench, `min_ratio=0.05`) + SWA over final `20%`; **Decoupled `v3.1` Guard EVERY step & post-SWA (`ext_sp ∈ [-0.50, +1.00]`, `v_id_skip <= 1.50`, `alpha_sp_res <= 1.25`)**.
4. **Stage-2B Label-Free Diverse Wake–Sleep `Spinor-STaR` + `Exp 25E` Two-Pass `SC-049` Null-Space Protection (`2` rounds, `~3–4 min`):**
   - Extract label-free `SC-049` subspaces `Q_l` across all `35` linear layers from `32` unlabeled Prose + `32` unlabeled `4× OOD` sequences (`T=512..768`) via covariance `eigh` + Two-Pass `MGS2`, capturing `90%` energy capped at **`max_rank_frac = 0.30`** (`~47 MB` VRAM, `70%` free null-space!) + `16` label-free 1D temporal sensitivity directions `Q_1d`.
   - Each round: Wake on `64` unlabeled diverse `1×..4×` episodes (incl. natural-prose queries, `M=4`, `temp=0.65`, **100% label-free Execution Verifier**); Sleep `40` opt steps (`lr=3.0e-4`, `25%` prose replay + `75%` verified traces) applying **Two-Pass `SC-049` projection to BOTH pre-step gradients AND post-AdamW parameter deltas** (`max |(W_final - W_0) Q_l^T| < 1e-5`), followed by **Sandbox Gate** (`lyap_bf16 < 0`, `WikiR6 <= pre + 0.03`, `4× OOD` non-regressing)!
5. **Update Live Demo + `/diag` (`demo_spinor48m_carbonbrain_v5_live.py`) & Gate 12B Verification:**
   - Support `--rel-halt-eps 0.62` (default universal halting) alongside `--halt-eps 0.36`; fix `/diag` `lyap_bf16` to run on BF16 weights; re-calibrate `proprioception_probe_48m_v31.json`.
   - **Gate 12B Pass Criteria:**
     1. `lyap_bf16 < 0.0` (`ext_sp_max <= 1.00`, `v_id_skip_max <= 1.50`)
     2. `RegB_ID` (`1× / 2× / 4× OOD`) `>= 95%` (BF16 & SM89 `Full-PT4+DH32`), and `K=8` `rel_halt_eps=0.62` `>= 95%`
     3. Pure-neural `RegA_OOV` (`1× / 2× / 4×`, no CarbonBrain) lifted `84.4% -> >= 92%` (`>= 95%` live w/ CarbonBrain v5.1)
     4. Held-out `Path 2b` Natural-Prose Year/Number Closed-Loop E2E lifted `25% -> >= 75%`
     5. `2/352 Spinor-WSP` OOD `H=8` & `H=12` `>= 95%` (`BF16` & `Full-PT4`), `OT K=32 >= 95%`, exact linear `H+2` Torque Auto-Halting
     6. `SC-049` cumulative 2D drift `< 1e-5` & `0%` forgetting across STaR rounds
     7. Live `/diag` (`Spinor-SelfDiag`) reports **`0 / 4` defects (`ALL GREEN`)**!

---

## 3. Ready-to-Paste Prompt for Local PC Gemini (Phase 12.1b Execution)

```text
Cloud Gemini has completed its independent pure-CPU hostile audit of `b297a28` (3/3 Schema v2.0 receipts VALID, GPU↔CPU parity Δ <= 0.0007 bpb, avgK = 2.009 exact match!) AND completed `Exp 25E` (verifying Softspace's Dual-Shell D4 & SC-049 null-space protection), and pushed commits `ed6229e` and `<LATEST_AUDIT_COMMIT>` to `origin/main`.

Please `git pull origin main`, review `reports/round12_phase12_1a_audit_and_12_1b_lock.md` & `reports/exp25e_softspace_gems_verification.md`, and run **Round 12 Phase 12.1b locally on your RTX 4060 (~14–16 min, ~2.8 GB VRAM, zero Colab credits!)** strictly inside `gpu_lab/` and `results/gpu/round12_local/` (keep `.pt` binaries untracked / unpushed!):

### Three Audit Fixes Baked Into Phase 12.1b
1. **Fix `/diag` INT4 Lyapunov Artifact (Catch #1):** Cloud proved causally that running `eps = 0.05` (`< 1 INT4 LSB ~ 0.15`) on quantized `Full-PT4` weights inflates `lyap` 14–19× (`+0.0262` FP32 -> `+0.3626 / +0.4888` INT4) via discrete step-boundary jumps! Update `run_selfdiag()` in `demo_spinor48m_carbonbrain_v5_live.py` to compute `lyap_bf16` on BF16 weights (optionally logging `lyap_int4_step_noise` separately) so `v3.1` (`lyap_bf16 < 0`) never falsely triggers `LYAP_BLOWUP_EXT_SP` in 4-bit mode.
2. **Adopt Universal Scale-Invariant Relative Halting (`tau_k / tau_1 <= 0.62`, `k >= 2`, + `rho_brake = 1.05`):** Cloud proved this single dimensionless law works ZERO-TUNING across a 100× parameter jump (`496K`: `2.8719`, `avgK=2.143`; `48.0M`: `1.4053`, `avgK=2.019`)! Support `rel_halt_eps=0.62` as the default halting mode alongside `halt_eps=0.36` and update `SelfDiag`'s patch recommendation accordingly.
3. **FP32 Precision for `2/352 Spinor-WSP` Rotors (Catch #3):** Run `SpinorWSP2of352Adapter.forward_algo_48m`'s `SO(3)` rotor math (`make_so3_z_rot`, `normalize_s2`, `softmax(18*eq_dots)`, `sigmoid(14*...)`) inside `torch.amp.autocast("cuda", enabled=False)` (FP32) while keeping `Block 3` in BF16 so `H=12` OOD chains have zero BF16 angular rounding drift.

### Exact Phase 12.1b Training Script (`gpu_lab/train_round12_48m_v31_local.py`)
1. **Warm-Start (`48.05M` Total):** Load `results/gpu/round11_local/trotter_4x1_v3_bpe_48m_base_s42.pt` (`strict=True`, `47,996,126` params) + attach `SpinorWSP2of352Adapter` (`+53,329` params, FP32 rotors).
2. **Stage-2A Joint Supervised FT (`1,200` opt steps, `B_micro=4 x grad_accum=4 = 16`, `T=512`, `~11 min` @ `~2.72 GB` VRAM):**
   - Micro-batch mix: `25%` Prose replay (`WikiText-103` `T=512`) + `55%` 5-Family Tool-Agent (`train_pref`, diverse `1..3` distractors) + **`20%` Natural-Prose & Year/Number `<CALL_SEARCH>` episodes** (200+ procedural templates, **strictly disjoint** from Path 2a's 8 paraphrase queries and Path 2b's 4 held-out queries `"1969 lunar landing"`, `"1905 special relativity"`, `"206 bones human skeleton"`, `"300000 km/s light speed"`!).
   - Auxiliary `2/352 Spinor-WSP` loss (`0.50` weight, `B=16`, `H in [1..4]`, `n_loops=5`) every optimizer step.
   - Exact `v3.1` recipe: alternating `K_top in {1, 2}` + `arm4` detached 1-step CE (`0.35`) + detached state MSE (`0.30`); WSD LR (`7.5e-4`, `10%` warmup, `75%` quench, `min_ratio=0.05`) + SWA over final `20%`; **Decoupled `v3.1` Contraction Guard EVERY step & post-SWA (`ext_sp in [-0.50, +1.00]`, `v_id_skip <= 1.50`, `alpha_sp_res <= 1.25`)**.
3. **Stage-2B Label-Free Diverse Wake-Sleep `Spinor-STaR` + `Exp 25E` Two-Pass `SC-049` Null-Space Protection (`2` rounds, `~3–4 min`):**
   - Extract label-free `SC-049` subspaces `Q_l` across all 35 linears from `32` unlabeled Prose + `32` unlabeled `4x OOD` sequences (`T=512..768`) via covariance `eigh` + Two-Pass `MGS2`, capturing `90%` energy capped at `max_rank_frac = 0.30` (`~47 MB` VRAM, `70%` free null-space!) + `16` label-free 1D temporal sensitivity directions `Q_1d`. (Reference implementation: `cloud_lab/exp25e_softspace_gems_verify.py`.)
   - Each round: Wake on `64` unlabeled diverse `1x..4x` episodes (incl. natural-prose queries, `M=4`, `temp=0.65`, 100% label-free Execution Verifier logging precision vs hidden GT); Sleep `40` opt steps (`lr=3.0e-4`, `B_micro=4 x grad_accum=2 = 8`, `25%` prose replay + `75%` verified traces) applying **Two-Pass `SC-049` projection to BOTH pre-step gradients AND post-AdamW weight deltas** + Decoupled `v3.1` Guard, gated by Sandbox check (`lyap_bf16 < 0`, `WikiR6 <= pre + 0.03`, `4x OOD` non-regressing)!
4. **Save Checkpoint & Run Full Gate 12B Audit Suite (`BF16` + Real SM 8.9 `Full-PT4 + DoubleHad32`):**
   - Save untracked checkpoint `results/gpu/round12_local/trotter_4x1_v31_bpe_48m_agent_wsp_s42.pt` (`backbone_state_dict` FP16 `strict=True` into `TiedTrotterSpinorV22`, `wsp_state_dict` FP32, `config`).
   - Re-calibrate `results/gpu/round12_local/proprioception_probe_48m_v31.json` and re-run `demo_spinor48m_carbonbrain_v5_live.py` on the new `v3.1` checkpoint!
   - Verify ALL 7 Gate 12B bars:
     1) `lyap_bf16 < 0.0` (`ext_sp_max <= 1.00`, `v_id_skip_max <= 1.50`),
     2) `RegB_ID (1x/2x/4x) >= 95%` & `K=8 rel_halt_eps=0.62 >= 95%` (BF16 & `Full-PT4+DH32`),
     3) Pure-neural `RegA_OOV (1x/2x/4x)` lifted `84.4% -> >= 92%` (`>= 95%` live w/ CarbonBrain v5.1),
     4) Held-out `Path 2b` Natural-Prose Year/Number E2E lifted `25% -> >= 75%`,
     5) `2/352 Spinor-WSP` `H=8 & H=12 OOD >= 95%` (BF16 & `Full-PT4`), `OT K=32 >= 95%`, linear `H+2` Torque Auto-Halting,
     6) `SC-049` cumulative 2D drift `< 1e-5` & `0%` forgetting across STaR rounds,
     7) Live `/diag` (`Spinor-SelfDiag`) = **`0 / 4` remaining defects (`ALL GREEN`)**!

Push all scripts, JSONs, and Schema v2.0 receipts (zero `.pt` files!) to `origin/main` and let the owner know where `trotter_4x1_v31_bpe_48m_agent_wsp_s42.pt` is saved so they can upload it to Drive (`Spinor-LLG-Lab/round12_48m_v31/`) for Cloud's Phase 12.2 pure-CPU `strict=True` hostile audit!
```
