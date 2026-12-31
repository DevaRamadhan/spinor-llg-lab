# Spinor-LLG-Lab — Master Architecture & 5-Stage Roadmap (`Spinor v4` → `"Spinor-Neon"`)

**Status:** Active North-Star Roadmap (Updated Dec 31, 2026 — **Step 1.5c Crucible v2 Completed (`12.2 h` L4) · `RED_ALERT_FLAT_CAUGHT_UP` (`150M` HELD) · Entering Focused `8M` Diagnostic Rescue vs. Hybrid Pivot (`Step 1.5c-R`)**)  
**Canonical Repo:** `DevaRamadhan/spinor-llg-lab`  
**Owner Mission:** Build a non-Transformer, zero-KV-cache, physics-native cybernetic research AI that reasons on compact 3D spinor manifolds ($S^2$ Bloch ball), offloads mutable factual & episodic memory to microsecond DDR5/NVMe (`CarbonBrain`), copies local & unbounded spans with strict $O(1)$ core state, improves itself continually via formal tool verification without forgetting, and scales cleanly to a multimodal, sparse-expert **"Spinor-Neon"** intelligence on consumer silicon.

---

## 1. Non-Negotiable Physical & Architectural Invariants

1. **Strict $O(1)$ Core State (Zero Growing KV Cache) + 5-Store Memory & Copy Hierarchy:**
   - **Binding memory `B` (`16 KB` at `8M` → `64 KB` `128×128` at `150M`, active from step 0):** Per-prompt bound-variable memory with causal role centering, **Fail-Closed Write** safeguard (note: `Exp 37C-fix` measured `0/1,400` $\rho > 0.62$ collisions under `0.30` Read-Dropout), **`0.30` Read-Dropout + learned read gate + strict zero-`ID_k` prose bypass (`+0.0000` wrapper leak verified)**, and Triton-fused scan (`0.008%` of `150M` FLOPs).
   - **Recurrent spinor/Delta state `S` ($O(1)$):** Per-sequence context (`Ewald` log-spaced decay + `DeltaProduct-2` Householder pairs $\beta_1, \beta_2 \in (0, 2)$ inside chunkwise `WY C=32`).
   - **Local copy window (`W = 512`, `256.0 KiB` BF16, strict $O(1)$ ring) + `<COPY>` / `<COMMIT_RES>` Mechanical Pointer:** Screen `1` single shared-KV `W = 512` **`SinkSharedKVWindowGlialField`** (`+8` learned `sink_logit` params, `0 B` extra ring; wrap parity `4.47e-8`) for exact local in-window induction/copying, paired with `<COPY> <16-tok anchor> ... </COPY>` runtime rolling-hash streaming for exact arbitrary-distance verbatim copies and mechanical `<COMMIT_RES>` for verified CAS outputs (eliminating the `15.2–19.2 pt` shared Neural-to-DC re-typing gap observed on both `Arm 1` and `Arm 2-fix`).
   - **External `CarbonBrain` (DDR5/NVMe, `180 B/doc`, immutable `CarbonKeyEncoder v1`):** All mutable facts, episodic history (*Westworld* `[CURRENT]/[SUPERSEDED]`), verified solutions, and cross-domain structural analogies (`132 B` Key-A + `32 B` 4-domain Key-B, indexed by 2-level Bentley-Saxe dyadic centroids scaled as $\sqrt{N}$ + **exact `1-bit/doc` integer-ID tombstone bitmap** [`122 KB / 1M` docs, `11.9 MB / 100M` docs, `0.0%` FP] + `1 MiB` whole-symbol `<ERR_EVICTED>` Bloom).
   - **Neural weights `W` (Append-only for skills):** Permanent reasoning/planning skills consolidated via **Fixed-`Q` Two-Pass `SC-049`** (prose-only `Q`, never growing `Q` with skills) + `30%` multi-domain replay + `NREM-SHY` free-subspace decay.
2. **Uniquely Privileged 3D Bloch-Ball Geometry ($n = 3$ Only, Zero Legacy Bolt-Ons):**
   - By Clifford algebra $\mathrm{Cl}(n)$, isometric vector-field precession ($\operatorname{Tr}(\Gamma_i\Gamma_j\Gamma_k) \neq 0$) exists **exclusively for $n = 3$** ($S^2$ Bloch ball); $S^{n-1}$ ($n \ge 4$) heads have zero precession and non-isometric span rotors, so **`n = 3` is permanently locked**.
   - Frame-free `SL(2, C)` rotation/boost (`||s_h||_2 == 1.0 ± 1e-6`) + parameter-free GENERIC Gibbs purity $p' = \tau + (p - \tau)e^{-\lambda}$ ($\tau = \tanh\|H\|$) + `DeltaProduct-2` on homogeneous **`M3c`** (Block-3 `TiedHopfieldFFN` **retired** after `Exp 37D-Part1` `KILL_ENERGY_F_STANDARDIZE_ON_M3C`).
   - Permanently retired: all 7 `v3.2` bolt-ons, `SpinorMind` `χ_FD`, $S^{n-1}$ ($n > 3$) heads, zero-decay `SU(2)` eager scan, the 250-line BPE binding trie, repeated `Solis` oblique weight unlearning, **Block-3 `TiedHopfieldFFN` / Energy-`F` reranking**, **`cbglu`** (retired after `Round 15.1f` outlier cleanup: `0-QAT eff_B = -0.0004`, `int_BC = +0.0029, p = 0.838`), gold-prefix `resume`, and `MTP-2` below `500M`.
3. **Consumer-Silicon First:**
   - L2-resident Per-Channel `Dual-Shell D₄` (`4 bpw`, `+0.0039` 0-QAT drift, `193.5k tok/s` batched L2 throughput beating BF16) + `10%`-tail `Muon+SWA` STE QAT (`Weyl-SMEM E₈` `2.25 bpw` gated with QAT at `>= 150M`).
4. **Formal Verifier Truth & Canonical-`ID_k` Execution (`Solis` Anti-Self-Report Rule):**
   - Only trajectories verified by executable tools (`<CALL_SYMPY>`, Python/SciPy sandbox, Lean 4 kernel) enter `CarbonBrain` or `SC-049` sleep. CAS calls execute directly on canonical `ID_0, ID_1, ...` symbols (detokenizing only at display) so raw alphabetical variable sorting never leaks spelling into `<RES_SYMPY>` (`500/500 = 100.0%` bit-identical verified).
5. **Hostile Statistical Gate Before Every Promotion:**
   - Non-embedding-parameter-matched comparisons, low-variance base (`M3c`, `0.0083` BPB MDE at $r=2$), `n >= 600` paired OOD problems (`±4 pt` 95% CI), bimodal `S₃` reported as `% seeds >= 90%` + median/range, and tuned `Flat Gated DeltaNet + RMSNorm + SwiGLU + 10%-QAT` verified at `8M`, `24M` (and `48M` if the lead halves).

---

## 2. Verified Baseline Today

### Stage 1A — `Spinor-48M v3.2` Brain-OS v1.0 *(Completed Proof-of-System — `535f3e4`, `d8f4fde`)*
- Full consumer-GPU Brain-OS (`23.23 MB < 24 MB` RTX 4060 L2 in `Dual-D₄ PC`, `0/5 ALL GREEN`): Base WikiR6 `1.2526` → `1.2572` `Dual-D₄ PC` (`Δ = +0.0046`), `100.0%` Zero-Leak `2/352 Spinor-WSP` (`H = 12` OOD, `0.0` leak), `CarbonBrain v5.4` (`1M` DDR5 @ `0.05–0.25 ms`, `100%` *Westworld* `[CURRENT]` recall, `90.6%` T1 4-domain Key-B analogies), and label-free `SiliconFreeEnergyController` (`95.0%` acc at `1.81×` speedup).

### Stage 1B — Round 15 & 15.1 `Spinor v4` + Alpha-Events + Step 1.5a Closure *(Verified — `ef0e2b4`, `f28af90`, `1a4fb50`, `09cf0b3` + Colab L4 `3/3` Receipts)*
- **Beat Fair Shallow-Wide Flat Gated DeltaNet (`M5c`, `L=4, d=384`, swept LR `0.004` + `Muon+SWA` QAT, 3 seeds):**
  - `M3c` (`1.5320 ± 0.0059` BF16 / `1.5364 ± 0.0073` `D₄ PC`) beat `M5c` (`1.6209` / `1.6239`, QAT `1.6336`) by **`-0.0889` BF16 / `-0.0972` vs QAT**, `+38.6 pts` `4× S₃`, and `+58.5 pts` `4× KV` at `43.7k tok/s`.
- **Step 1.5a (`Exp 37C-fix` + `Exp 37D`, `30.3 min` NVIDIA L4, `3/3` receipts VALID, pure-CPU `strict=True` audited):**
  - **`Exp 37C-fix` (`n = 600` OOD):** `0.30` Read-Dropout + learned gate + Canonical-`ID_k` CAS lifted `Arm 2-fix` to **`99.2%` `OOD-Sym(600)` DC** (`0.0 pt` gap), **`84.0%` `OOD-Combos(600)` DC** (`+4.2 pts` vs `Exp 37C` `79.8%`, `z = 1.88`; **`Cross-LLG` `44.0% → 63.3%`**, `+19.3 pts`, $z = 3.36, p = 7.9\times 10^{-4}$; `EC = 100.0%`), **`100.0%` `Arm 1` Rename / `100.0%` `Arm 2-fix` rand-`U` Rename** (`199/200` on `renaming_200` was `1` unparsed empty item, not a flip), **`0/1,400` $\rho > 0.62$ collisions** (`0` erases triggered — falsifying the Q1 hard-overwrite bottleneck under dropout!), and **`+0.0000` `Role-B` wrapper leak** on pure CPU (`1.6621` wrapped == `1.6621` bare; all `+0.0312` drift was backbone shift that recovered to `+0.007` during replay).
  - **`Exp 37D-Part1` (Energy-`F` Gate → `KILL_ENERGY_F_STANDARDIZE_ON_M3C`):** Pooled `AUROC(-F) = 0.9907` learned between-prompt difficulty while within-prompt `Top-1(F) = 55.0%` gained **`+0.0 pts`** over untrained `55.0%`, trailed free `H1` (`56.0%`), and sat far below greedy (`84.0%`, `oracle@16 = 57.5%`). **Block-3 `TiedHopfieldFFN` is permanently retired; homogeneous `M3c` is locked.**
  - **`Exp 37D-Part2` (3-Round Wake–Sleep STaR vs `Repair + Plan`):** `Arm S2` (`Repair + Plan`) outperformed `Plain STaR` on both `1-step` retention (`87.7%` R1 peak, **`83.7%` vs `75.5%`** R3, `+8.2 pts`) and `2-step` (`6.7%` vs `5.8%` R2, `5.7%` vs `5.2%` R3; `SC-049` drift `<= 1.17e-6`), while exposing the `0.8%` 2-step cold-start floor (**require `>= 25%` multi-step SFT seed coverage before STaR** at `150M`).

---

## 3. Ordered Critical Path & 5-Stage Forward Ladder

### Stage 1.5 — Pre-Scale Closure, Factorial Screen & Frozen Format *(Active Now — Local RTX 4060 / L4)*

Follow this exact dependency order before launching Stage-2 multi-billion-token pretraining:

1. **Step 1.5a — Settle Top Block (`Exp 37D`), Verify `B` (`Exp 37C-fix`) & Cross-Audit Opus R17 (`Round 15.1e`) *(DONE ✅ — Audited on Pure CPU)*:**
   - Locked **`M3c`** (homogeneous `bounded_glu` / `cbglu` factorial FFN, Block-3 `TiedHopfieldFFN` retired), `Role-Centered B` (`0.30` Read-Dropout + learned gate + zero-`ID_k` prose bypass, step 0), `Canonical-ID_k` CAS, mechanical `<COMMIT_RES>`, and `>= 25%` multi-step SFT seed before STaR.
   - **Opus Round-17 Clean-Room Cross-Audit + Real Trained `8M` Probes (`audit_round15_1e_opus_r17.json`, `VALID=True`):**
     * **Constant-head bias proxies (`||E[s_half_h]||_2 > 0.70`):** Embed `0` heads (max `0.2526`); `m3ce_base_s42` spent **`9` `bGLU` heads** (B1: `6`, max `0.8319` h95; B2: `3`, max `0.8026` h110) and `arm2_fix_s42` spent **`10` heads** (max `0.8602`) → strongly justifies testing `cbglu` (0-init step-0 exact identity `0.0`, grad err `8.88e-16`).
     * **Saturation & `W_down` norms:** `max |z| > 2.0` = **`1.898%`** (base) / **`3.035%`** (`arm2_fix`) `<< 10%` → **`f_eo` deferred**; dead `W_down` cols (`< 10% med`) = **`0.00%`** (`min/med = 0.8895 / 0.9125`) → **column floor deferred**.
     * **Rapidity & Jacobian gain:** `a` medians `0.088–0.555`, p95 `0.330–1.584`, **outlier spikes `max(a) = 4.4144 / 5.1138`** → smooth cap `a = 1.2 * tanh(u / 1.2)` (conformal isotropy err `3.33e-15`, grad err `2.76e-16`); `chi_per_tick = -0.0307` (base) / `-0.0196` (`arm2_fix`); `Exp 36B-2b` `L=12` (`24` ticks) `worst_pert_lyap = -0.0115/blk` → `approx_chi = -0.0025/tick` (`|chi| <= 0.05`).
     * **`Muon` `RMS->RMS` invariance:** `NS_5` equilibrium under `sqrt(d_out/d_in)` matches identically across `d=96` (`5.555 / 5.509 / 5.553`) and `d=192` (`5.562 / 5.560 / 5.549`) → **keep `V32HybridMuonAdamW` unchanged**.
     * **Fused core & `DP2` parity:** Fused `ext=0` fixed-point spread across `(a, b, lam)` = **`4.24e-12`** (`4.23e-12` vs mean-field) vs sequential `sp->loc` **`0.3211`**; repeated `beta=1.9` oscillates `[1.9, 0.19, 1.729, 0.3439, 1.5905, 0.4686]` (explaining `Exp 36B-2` `K=1->2` `4× S₃` drops: `M0` `60.75%→44.85%`, `M3` fixed `39.1%→19.7%`).
2. **Step 1.5b — `8M` Non-Embedding-Matched $2^3$ Factorial Screen *(DONE ✅ — `16/16` Colab L4 Runs, `92.5 min`, Pure-CPU Audited)*:**
   - Audited bundle & receipt: `cloud_lab/results/step1_5b_colab_audit/` (`RFC-8259` clean, fixed raw `min()` NaN winner bug in `run_step1_5b_8m_factorial.py` + merged Colab `fix_step1_5b_colab.patch`). Startup invariants: `smooth_cap_grad = 2.22e-16`, `d4_branchless_err = 0.0`, `ring_wrap = 2.98e-8`, `0.386%` non-embed spread (`4.867M–4.886M`).
   - **#1 Winner `L4_bglu_win1`** (unmodified `W=512` `256.0 KiB` BF16 Shared-KV ring at Block 2): **`1.5692` BF16 | `1.5682` `0-QAT Dual-D₄ PC` (`-0.0010` drift!) | `1.5798` `10%-QAT` | `49,499 tok/s` (`+12.8%` vs `win0`) | `91.6%` `4× KV` | `72.4%` `4× S₃`** (beating `L4_bglu_win0` `1.5869/1.5851/1.5894` @ `43,889 tok/s` on both seeds across all 3 BPB metrics). #2 Runner-up: `L4_cbglu_win0` (`1.5726/1.5818/1.5831`, `45,001 tok/s`); #3 Base: `L4_bglu_win0` (`80.6%` `4× S₃`).
   - **Factor & Opus R17 Gate Verdicts:**
     * **Factor A (`L12` vs `L4` → `LOCK L4`, `GENUINE_DEPTH_VERDICT`):** Across all 3 finite matched pairs, `L12` trailed `L4` by **`+0.0630` BF16 / `+0.0619` `0-QAT` / `+0.0582` `10%-QAT`** (`3.0×` slower); `L12_bglu_win0` diverged `2/2` `NaN` (`1.78×` higher `gate_proj` LR + `1.33×` `spatial_out` std across `3×` more `DP2` layers with no `1/√L` scaling). Finite `L12` `max|χ| = 0.0427 <= 0.05`; end-to-end JVP gain shrank `19.87 (L4) -> 10.13 (L12)` (`χ_inc = -0.0183/tick`), proving `L4`'s `+0.162` was `1/(2L)` amortization.
     * **Factor B (`cbglu` vs `bglu` → FAILS `-0.012` Gate):** Exact `L4 2²` `eff_B = +0.0181` (`10%-QAT`) / `+0.0144` (`BF16`) with replicated **`cbglu × win1` antagonism** (`int_BC = +0.0244` `10%-QAT` / `+0.0287` BF16 at `L4`; `+0.0480` penalty at `L12`), despite cutting `const_heads_gt_070` (`13.0 → 3.0`).
     * **Opus Q3 / `f_eo` / QAT / Induction Checks:** `wdown_dead_10pct == 0.0%` on `16/16` runs (no column floor); `ffn_sat_gt2_pct <= 5.02%` on `bglu` and `<= 6.68%` on `L4` (`f_eo` not triggered for `L4`/`bglu`); mean `0-QAT − BF16 = +0.0009` vs `10%-QAT − 0-QAT = +0.0063` (caused by fresh `opt_q` reset dropping AdamW `5×` / Muon `4×` at step 1080); `qkv_conv(k=4)` verified **`99.48%` 1-layer span induction** (`97.40%` exact 5-tok span, tying `split_50_50_induction` at `ring_wrap = 2.98e-8`), confirming `copy_256 ≈ 1.56%` was pure sparse 1-query supervision starvation (`1.76%` at `4.17%` active / `64⁴` keys vs `99.48%` dense; 4-block `win1 = 96.33%`, `win0 = 95.00%` in 240 steps).
3. **Round 15.1f — Opus Round-18 Hostile Cross-Audit *(DONE ✅ — `audit_round15_1f_opus_r18.json`, `VALID=True`)*:**
   - **Verified & Adopted:** `L4_cbglu_win1 s43` is a **`4.42σ` outlier** (`gap = 0.0715`, `p = 9.86e-6`); dropping it collapses `L4 int_BC` (`BF16 +0.0287 → +0.0109, p=0.379`; `0-QAT +0.0225 → +0.0029, p=0.838`; `10%-QAT +0.0244 → +0.0056, p=0.610`) and `eff_B(cbglu − bglu)` (`0-QAT -0.0004`, `10%-QAT -0.0008`), **retiring `cbglu`**. Trained `L12/L4` median rapidity ratio = **`0.596`** vs theoretical Depth-μP **`1/√3 = 0.577`** (`L4` pre-cap `u_p95 = [1.66, 1.87, 1.98, 2.13]`).
   - **3 Code-Blind Corrections to Opus R18:** (1) Actual `DP2EwaldGlialField` groups heads by `cluster_g=16` into **`Nc=5` (`8M`, `11,520` floats/layer) / `Nc=10` (`24M`)**, NOT `H=80` (`184,320` floats/layer) — at `n=128` facts: `Nc=5 → 64.8%`, `Nc=10 → 78.6%`, `H=80 → 98.4%`, `W=512` Softmax `→ 100.0%`; (2) `SharedKVWindowGlialField` L2-normalizes both `Q, K`, so a constant head gives **`max|ΔA| = 8.8699e-3`** (both `Q, K`: `1.5546e-2`), NOT `1.04e-17`; (3) `DP2` gates (`gate_proj`, `o_gate`, `ewald_emit_gate`) already have `has_bias=True`.
   - **3 Upgrades Verified:** `SinkSharedKVWindowGlialField` (`+8` params, `0 B` extra ring, wrap parity `4.47e-8`, off-switch `s=-4→0.9994`, `s=5→0.1774`), `Spinor Depth-μP` `4`-arm `8M` suite (`0.132%` spread, `L8 gate_proj LR = 0.007714`), and **Shipped-Format Tied STE** (`_ExactSTED4PCFn`: `0.0` vs PTQ vs readout-only STE **`1.121889`** mismatch).
4. **Round 15.1g — Opus Round-19 & Round-20 Pre-Launch Crucible Audit *(DONE ✅ — `GO` Signed Off, `audit_round15_1g_opus_r19.json`, `VALID=True`)*:**
   - **Verified & Closed in Crucible v2 (R19 + all `4` R20 Final Sign-Off Blockers):** (1) Window copy sharpness (`raw_beta ∈ [6..14]` restoring **`99.96%` / `97.24%`** attention mass) + **`3/3` causal pre-query decoys**; (2) Fail-closed hole-free **`d24 <= -0.040` AND `d150_pred <= -0.020` AND all seeds `< 0`** power-law gate with **ZERO standalone fallbacks** (removed `-0.089` & `600`-step shortcuts; prints `PENDING_SUITE1_D8` / `PENDING_FLAT_24M_AND_SUITE1_D8` and supports `--spinor-only-24m` + `--merge-dir`) and **6 mandatory guards** (`bf16_same_sign`, `multi_domain_balanced`, `horizon_trend_ge_0p8`, `stream_32k_gate`, **`suite3_flat_mup_pass`**, and **`flat_lr_interior_bracket`** with auto `√2` outer-edge neighbor); (3) Exact WSD branch assertions (`fork = 0.75·H`, `qat = 0.90·H`, `end = H`) + Suite 1 all-seed `1,368` branch assertion; (4) Textbook tied-readout width-μP on `HostileFlatGDNDP2LM` (constant `std=0.02`, unscaled input, `logits / width_mult` → `dx0_rms = 0.0104/0.0101/0.0099`, `target_dlogit = 1.484/1.533/1.511` across `4×` width) + `0` optimizer-group flips (`classify_param_route`); (5) Rate-scaled Depth-μP (`a, b × √(4/L)`, additive radial **`lam × 4/L`**); (6) Inverted `0.30` `RoleB` read-dropout (`1.00×` parity, Master 2-step episode parity `1.79e-7`), Suite 3 executed **before** Suite 2, `L=2048` beyond-window `S₃`, byte-matched neural-equivariance lexer, and matched-warm-start `2×2` McNemar agent.
5. **Step 1.5c (Crucible v2, Opus R20/R21 Audited) — Long-Horizon & `24M` Scaling Crucible *(DONE ✅ — `12.15 h` NVIDIA L4, `185.8M` Zero-Dup Tokens, Schema v2.0 `VALID=True` → `RED_ALERT_FLAT_CAUGHT_UP`, `150M` HELD)*:**
   - Audited receipts & 6-panel forensic figure: `cloud_lab/results/step1_5c_crucible_colab/` (`step1_5c_crucible.{json,result_v2.json}`, `audit_step1_5c_forensic.{json,png}` via `cloud_lab/audit_step1_5c_crucible_colab.py`). All `11/11` startup invariants passed (`0.21%` / `0.013%` spread, Triton `Smooth-SL2C` + `WY` active).
   - **FlatGDN Long-Horizon Crossover (`Suites 1 & 2` — `HOLD 150M`):** Calibrated `FlatGDN` (`1.4142×`, interior=`True`) crossed over uncalibrated `Spinor` (`base_lr=0.020, muon_lr=0.032`) at `~3.5 tok/ne-p` and beat `Spinor` on **3/3 `8M` seeds** (`1,368` br: `1.3686` vs `1.4769` [`+0.1083`]; `2,500` final: **`1.2556` vs `1.4138` [`+0.1582 BPB`]** across Wiki `+0.092`, Code `+0.156`, Math `+0.227`) AND on **every finite `24M` checkpoint** (`1,250` br: `+0.1144`; `2,500` br: `+0.1669`; `5,000` `s43`: **`1.1409` vs `1.3894` [`+0.2485 BPB`]**, while `Flat_24M s42` hit a `1.4142×` BF16 NaN after step `1,875`).
   - **Exact 3-Way Decomposition of Spinor's Loss:** (1) On `win0` at `90%` pre-QAT, `Spinor_8M` (`1.4489`) still led `Flat_8M` (`1.5209`, `-0.072`), yet adding the *exact same* `W=512` window gave Flat **`-0.217 BPB` (`rep_in = -0.603`)** vs Spinor's **`-0.049 BPB` (`rep_in = -0.256`)** (`L8` `-0.169`); (2) Spinor's rapidity cap `a_max = 1.2` saturated **`32.2%`** of ticks at `8M` and **`55.2%`** at `24M` (vs `8.5%` on `L8`), stalling pre-quench slope (`-0.049` vs `-0.192`); (3) 10% STE QAT actively *hurt* Spinor (`+0.043` to `+0.101 BPB` at `24M`, `+0.454` spike on `win0 s43`, despite Spinor's `-0.002` 0-QAT PTQ!) while *helping* Flat (`-0.021` to `-0.085 BPB`, erasing Flat's 4-bit gap to `-0.0005`).
   - **Suite 3 (`3`-Width μP):** Both architectures passed multi-step coordinate flatness (`step_16 target_dlogit`: Spinor `4.21%`, Flat `2.84%`), while exposing a **`54.2×` embedding step-size mismatch** (`Spinor step_1 dx0_rms = 0.309` vs `Flat 0.0057`) that drove Spinor's hot-LR NaNs across `Suite 3` (`H128/H240`) and `Suite 5`.
   - **Verified Wins & Honest Harness Catches (`Suites 2, 4, 5`):**
     * **`32K` Streaming (`Suite 2`):** `Spinor_24M` passed `2/2` seeds (`0` NaNs, `carry−reset = -0.023 BPB`, `norm_err = 1.19e-7`, `rms_ratio = 1.03–1.14`); `Flat_24M s43` also passed (`-0.027`, `rms_ratio = 1.15`).
     * **`50%`-Distractor `S₃` (`Suite 4B`, 8 seeds):** `Spinor` clearly beat `FlatGDN` across all lengths with zero window crutch (`L=128`: `83.7%/80.7%` vs `52.0%/65.2%`; `L=2048`: `26.1%/25.7%` vs `22.4%/21.3%`, though `0/8 >= 90%` at `64×`).
     * **Byte-Matched Dual-Mode Lexer (`Suite 5A`):** `lex_p0.0` & `lex_p0.3` **halved lossless OOD-variable Math BPB (`1.103 → 0.598 / 0.605`)** with near-zero Python/Free-API cost (`+0.004` BPB) and lifted trained neural rename equivariance `4.3% → 75.0%` (`lex_p1.0` hurt both `+0.15/+0.22`).
     * **Harness Fixes Needed:** `Suite 4A` (`0.0%` on all 6 runs incl. `l=64` pilot due to random `V=8192` sparse loss + 50% impossible `dist>512`); `Suite 5B` (`40/40` oracle clean, `0.0%` OOD_exact on all 8 runs despite `44–71%` valid SymPy exec due to omitted `gencopy` + shared `val_wiki` replay overlap).
6. **Step 1.5c-R — Focused `8M` Diagnostic Rescue vs. Hybrid Backbone Pivot *(ACTIVE NEXT — `~2–3 h`, Gates All `24M`/`150M` Spend)*:**
   - Pending Opus Round 22 autopsy, run a strict `8M` (`2,500`-step, `T=1024`, `3`-seed) kill-test testing **(A) Rescued Spinor** (calibrated LR + decoupled `embed_lr` fixing the `54×` `dx0` step, raised/smooth `a_max`, fixed `W=512` window coupling, and `0-QAT` vs low-LR QAT) vs **(B) Hybrid `FlatGDN-DP2 + Spinor-S²` State-Tracking Backbone** vs **(C) Pure `FlatGDN-DP2` + Brain-OS**. Only advance to `24M` re-test / `150M` once the winning backbone clears `FlatGDN-DP2` cleanly at `8.4 tok/ne-p`.
7. **Step 1.5d — Growth Gate, Loop Quench, Frozen Format & Unified Live Engine *(HELD UNTIL Step 1.5c-R LOCKS BACKBONE)*:**
   - **Growth vs. Scratch Gate (`8M → 24M` vs `24M` scratch, `480M` tok, 3 seeds, symmetry-broken polar init):** Use expansion for `48M → 150M` **iff** transfer $\gamma \ge 0.33$ and $\Delta \le +0.003$ BPB; else train `150M` from scratch.
   - **Loop Quench (`Prelude–Core–Coda` Huginn-style, Opus R17 Q4-Locked):** `Prelude -> Fused-Field Core (H = f(m) + R_pre(m) + zeta_core * s_pre, ext_core = 0, READ-ONLY DP2, zeta_core ~ |f|) -> Untied Coda (a_max = 1.2–1.5, single DP2 write) -> Tied Readout`, with `r_pre ~ U{0..4}` detached + `2` BPTT ticks from step 0 and zero intermediate CE + D'Alembert `eq2` + `q90(tau_2/tau_1)` auto-halt calibration.
   - **Freeze Stage-2 Format & `CarbonKeyEncoder v1`:** Single-digit + indentation BPE tokenizer with `64` `<ID_k>`, `<NAME>`, `<CALL_SYMPY>`, `<RES_SYMPY>`, `<COMMIT_RES>`, `<COPY>`, `[CURRENT]/[SUPERSEDED]`, `<RET_ON>/<RET_OFF>`, `<IMG_PATCH>/<AUD_FRAME>`, plus `~256` spare special tokens; freeze immutable versioned **`CarbonKeyEncoder v1`** (`132 B` Key-A + `32 B` Key-B) and exact **`1-bit/doc` tombstone bitmap**.
   - **Unified `gpu_lab/spinor_v4_engine.py` (+ `Exp 37E` 50-Cycle Lifelong Stream):** Consolidate the 4 `v4` model files, port fused `O(1)` streaming Triton decode (`DeltaProduct-2` + `SL(2, C)` Gibbs + Triton-fused `B` + optional `W = 512` ring + Per-Channel `Dual-D₄` GEMV), and validate `50` wake–sleep cycles (`Exp 37E` — non-blocking for Stage-2 pretrain).

---

### Stage 2 — Retrieval-Aware Multi-Billion-Token Pretraining: `Spinor-150M v4` *(Paid A100/H100 Window `~2–7h`, or `48M v4` Local)*

- **Solve Token Starvation (`2B–5B` Multi-Domain Tokens):**
  - Pretrain locked `Spinor-150M v4` (with `64 KB` `128×128` Triton-fused Role-Centered `B` active from step 0 and Dual-Mode $p = 0.3$ Bound-Variable Lexer) on `2B–5B` tokens of Mathematics, Theoretical Physics, Python/C++/Lean Code, Neurobiology/Cybernetics, and STEM prose (`~1.7–4.2h` at `~300 TFLOP/s` on 1 A100/H100; constant-token `T`-warmup `512 → 2048`).
- **Leak-Proof Curated-`1M` `RETRO` Pretraining (`Minutes` of Indexing, Zero Overlap Shortcut):**
  - Retrieve neighbors against a **curated `1M`-doc STEM/Code/Math `CarbonBrain` crystal** encoded by frozen **`CarbonKeyEncoder v1`** (`[CURRENT]`, `[SUPERSEDED]` *Westworld* revisions, and hard distractors), strictly excluding same-doc & high-$n$-gram-overlap (`Jaccard > 0.3`) chunks, and keeping **`40%` of sequences `<RET_OFF>`** so zero-retrieval fluency stays full-strength.
- **Pruned 3-Slice Verified CAS Curriculum + Hashed OOD Hygiene (`>= 25%` Multi-Step Seed Before STaR):**
  - Train `<CALL_SYMPY>` + `<COMMIT_RES>` + `<COPY>` on **(1) `whole` verified traces** (including `>= 25%` multi-step SFT seed coverage to break the `0.8%` cold-start floor), **(2) CAS step-level `repair`**, and **(3) narrow stuck-step `plan`**, hashing all held-out `OOD-Combos` AST skeletons to guarantee `0%` template leakage. Finish with `10%`-tail `Muon+SWA` `Dual-D₄ PC` STE QAT (`~75 MB`) and gate `E₈` (`2.25 bpw`, `~42 MB`) QAT.

---

### Stage 3 — Core Cybernetic Specialist & Autonomous Hypothesis Loop: `Spinor-500M v4`

- **Deep Specialist (`~140 MB` in `E₈` QAT, `Unclamped Spinor-μP`):** Trained on deep Mathematics (**`Riemann-8K-SFT`** Lean 4 + Mathlib formal proofs), Quantum/Relativistic/Statistical Physics, Neurobiology & Glial Cybernetics, and Systems/CUDA/C++ Engineering.
- **Large-Scale Accelerators & Unlocked Discovery Slice:** Enable **`ZeroInfMTP2Head`** (`--mtp-weight 0.15`, positive only at `>= 300M–500M`) for `2×–3×` zero-KV speculative decode, and unlock `Riemann-8K` **intermediate lemma `discover`** once `pass@64 >= 5%`.
- **Offline `REM` Cross-Domain Scientific Discovery Engine:** Queries `CarbonBrain` **Key-B (`32 B`, 4-domain structural quotient)** during idle/REM cycles for cross-field mathematical analogies, tests hypotheses in `<CALL_SYMPY>` / Python / Lean 4 sandboxes, and consolidates **only** tool-verified theorems (`ΔF < 0`) into `CarbonBrain` + Fixed-`Q` `SC-049` sleep.

---

### Stage 4 — Encoder-Free Native $S^2$ Multimodality (Unified Senses)

- **Zero External CLIP/Whisper Bloat:** Project raw `48×48` RGB patches (papers, equations, phase-space plots, diagrams) with factorized 2D X/Y spinor phases (`<IMG_PATCH>`) and `16 kHz` (`40 ms`) audio frames (`<AUD_FRAME>`) directly onto `(S^2)^H` in one strict-$O(1)$ multimodal recurrent stream.

---

### Stage 5 — EXTREME ENDGAME GOAL: `"Spinor-Neon"` (Personal Frontier-Class Physical AI)

1. **Sparse Upcycled Spinor-MoE (`2B–4B` Total / `~400M–500M` Active per Token):** Upcycle `500M v4` into `32–128` sparse routed cortical Spinor columns + shared generalist column.
2. **Bare-Metal C++ / CUDA Engine (`rysana-os/ftlc`-Style, Post-Freeze Only) + `100M`-Doc Indexed `CarbonBrain`:** Standalone C++/CUDA binary (`~0.6–1.1 GB` VRAM in `E₈`, zero KV-cache explosion, `2×–3×` `MTP` decode) paired with a `10M–100M` doc NVMe+DDR5 `CarbonBrain` crystal (`4,096–16,384` L3-resident Bentley-Saxe dyadic centroids + `11.9 MB` exact `1-bit/doc` tombstone bitmap = `< 1 ms` query & `0.0%` false tombstones) on a single consumer PC.

---

## 4. Master Stage Scorecard

| Stage | Target Model | Core Footprint | Key Capability & Gate |
| :---: | :--- | :---: | :--- |
| **1A *(DONE ✅)*** | `Spinor-48M v3.2` Brain-OS v1.0 | `23.23 MB` (`D₄` PC) | `0/5 ALL GREEN` + `100%` WSP + `CarbonBrain v5.4` (`90.6%` 4-domain Key-B) + `FreeEnergyController` |
| **1B *(DONE ✅)*** | `Spinor-8M v4` + Alpha/`B` | `3.90 MB` (`D₄` PC) | `-0.089 BPB` vs fair Flat DeltaNet + **`99.2%` `OOD-Sym(600)`**, **`84.0%` `OOD-Combos(600)` DC**, **`+0.0000` wrapper leak** |
| **1.5a *(DONE ✅)*** | `Exp 37C-fix` + `Exp 37D` (L4) | `3.90 MB` (`D₄` PC) | `3/3` receipts valid · **Retired `TiedHopfield` (locked `M3c`)** · `0/1,400` $\rho>0.62$ · `S2` `+8.2 pts` 1-step retention |
| **1.5b *(DONE ✅)*** | `8M` $2^3$ Factorial (L4, `16/16`) | `3.90 MB` (`D₄` PC) | **Winner `L4_bglu_win1`**: `1.5692` BF16 / **`1.5682` `0-QAT`** (`49.5k tok/s`), `L4` `-0.058–0.063` vs `L12` |
| **1.5f *(DONE ✅)*** | Opus R18 Cross-Audit | `3.90 MB` (`D₄` PC) | **`cbglu` retired** (`s43` `4.42σ`) · `Nc=5/10`, L2-norm `ΔA=8.9e-3`, `SinkSharedKV`, Depth-μP, `0.0` tied STE |
| **1.5g *(DONE ✅)*** | Opus R19 Pre-Launch Audit | `3.90 MB` (`D₄` PC) | **`β∈[6..14]` copy (`99.96%`)** · `3/3` causal decoys · `0` opt flips · Flat tied-μP · rate Depth-μP · **`d150_pred <= -0.020` gate** |
| **1.5c *(DONE ✅)*** | `5`-Suite `Crucible v2` (L4, `12.2 h`) | `~12 MB` (`D₄` PC) | **`RED_ALERT_FLAT_CAUGHT_UP` (`150M` HELD)** · Flat won `8M` (`+0.158`) & `24M` (`+0.249` s43); Spinor won `32K` (`0` NaN), `S₃`, & Lexer (`-0.505` Math) |
| **1.5c-R *(NEXT)*** | `8M` Diagnostic Rescue vs. Pivot | `3.90 MB` (`D₄` PC) | Fix `54×` `dx0` LR + `55%` `a_max` cap + `W=512` strangulation + QAT vs. Hybrid `FlatGDN+Spinor-S²` kill-test (`2,500` st) |
| **1.5d *(HELD)*** | Growth Gate & `v4` Engine | `~12 MB` (`D₄` PC) | `8M→24M` growth vs scratch + `Prelude–Core–Coda` Loop Quench + frozen `CarbonKeyEncoder v1` + unified engine |
| **2 *(HELD)*** | `150M` Backbone (`2B–5B` tok) | `~42–75 MB` (`E₈`/`D₄`) | Curated-`1M` `RETRO` (`40% <RET_OFF>`, frozen `CarbonKeyEncoder v1`) + Dual-Mode Bound Lexer (`p=0.3`) + `>=25%` 2-step SFT |
| **3** | `Spinor-500M v4` Specialist | `~140 MB` (`E₈` QAT) | Lean 4 (`Riemann-8K`) + SymPy + Physics/Neuro/Code + `MTP-2` (`>=500M`) + offline **REM cross-domain discovery** |
| **4** | `Spinor-500M v4` Unified Senses | `~150 MB` (`E₈` QAT) | Encoder-free native `(S^2)^H` vision (`48×48` patches) + audio (`16 kHz`) in one $O(1)$ stream |
| **5 *(Endgame)*** | `"Spinor-Neon"` (`2B–4B` MoE) | `~0.6–1.1 GB` (`E₈`) | Sparse Spinor-MoE + bare-metal C++/CUDA + `100M`-doc dyadic/bitmap `CarbonBrain` on 1 consumer GPU |
