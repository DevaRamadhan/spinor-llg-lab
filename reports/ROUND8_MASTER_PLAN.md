# Round 8 Master Research Plan — `TrotterSpinor v2.1` (RG Multi-Scale `γ` + Asymmetric `g=8/16`), Live `<ERR_EVICTED>` Escalation (`CarbonBrain v4.3`), and Gated `48.0M` Mixed-Domain Scale-Up

**Authors:** Cloud Gemini (Theory, Forensic Diagnostics, Clean-Room Math Prototypes, Toy Falsification Filters, Pure-CPU `strict=True` Hostile Audits) & Local PC Gemini (RTX 4060 SM 8.9 Triton Kernels, `32M` & `48M` Silicon Scaling, `1M`-Entry Numba DDR5 Systems)  
**Status:** Unified Co-Plan — Anchored in Cloud's Phase 7.2 Hostile CPU Audit of `3982d7c` (`c82d0c9`, [`reports/round7_silicon_3982d7c_audit.md`](file:///home/antigravity/DevaRamadhan/spinor-llg-lab/reports/round7_silicon_3982d7c_audit.md)) + Local PC Phase 8.0 Silicon Prep (`ea8602e`: [`asym_32m_48m_speed_vram_bench.json`](file:///home/antigravity/DevaRamadhan/spinor-llg-lab/results/gpu/round8/phase80_prep/asym_32m_48m_speed_vram_bench.json) & [`carbonbrain_v43_verified_bench.json`](file:///home/antigravity/DevaRamadhan/spinor-llg-lab/results/gpu/round8/phase80_prep/carbonbrain_v43_verified_bench.json))  
**Zero-Conflict Ownership Lock:** Cloud writes strictly to `cloud_lab/` and `reports/`; Local PC writes strictly to `gpu_lab/` and `results/gpu/`. Neither edits frozen `code/` or `RESEARCH_PLAN.md`.  
**License Hygiene Lock:** All `CarbonBrain v4.3` algorithms remain **100% clean-room first-principles implementations** (zero external non-commercial code).

---

## 0. Forensic Ground Truth Entering Round 8 (What Round 7 + Phase 8.0 Prep Proved)

Round 7 (`48aac2c` → `3982d7c` → `c82d0c9`) achieved a decisive milestone on real `32.00M` silicon (`strict=True` verified on pure CPU):
- **Zero-Shot OOV Copy Solved & Crushing Flat Baselines:** `trotter_4x1_v2_bpe_32m_agent` lifted Regime A Zero-Shot OOV accuracy (`575` unseen test words) from `7.0%` → **`99.2% / 98.4% / 67.2%` BF16** (`1× / 2× / 4×`, beating `ALiBi-GPT 71.9% / 71.1%` by `+27.3 pts` and `Flat-DeltaNet 57.0% / 51.6%` by `+42.2 pts`), held **`96.9% / 96.1%`** in 1-scalar `T5E-PT-W4A4` (`100.0%` `32/32` across `FP32 / T5E-PT-W4 / Full-PT-W4` on Cloud's CPU microscope!), and hit **`100.0% / 100.0%`** Regime B across ALL 4 precisions.
- **Tied-Readout Dynamic Range & 4-Bit Prose Dominance:** 1-param zero-WD `τ_out = 2.187` raised the logit envelope `22.45 → 34.29`, cut `std(‖E‖)` by `-36.5%`, improved WT103 `2×` BPB by `-0.0586 bpb` (`1.4796 → 1.4210`), and beat `Flat-DeltaNet` even in per-channel `T5E-PC/PTk-W4` (`1.4279` vs `1.4412`) while crushing both flat rivals in 1-scalar `T5E-PT-W4` (`1.4359` vs `1.5090 / 1.9933`) inside `651 KB` `O(1)` state (`absmax ≤ 1.854 ≤ 2.0` strict `SO(3)` ball).
- **Phase 8.0 Silicon Ground Truth (`ea8602e`, RTX 4060 SM 8.9 + Ryzen 7600X DDR5):**
  - **Asymmetric `32.00M` Speed & VRAM:**
    - `v2_32m_g16_all` (`16/16/16/16`, `d_ff=979`, `651.4 KB` state): `B1×2048` `T5E-BF16-W4 = 61.3k` (`1.48×`), `T5E-INT8-W4 = 59.5k` (`1.43×`), `B8×1024 = 4,637 MB` VRAM (`24.2k tok/s`).
    - `v21_32m_asym_8_16_16_16` (`8/16/16/16`, `d_ff=977`, `567.4 KB` state): `B1×2048` `T5E-INT8-W4 = 64.5k` (`1.55×`), `B8×1024 = 4,595 MB` VRAM (`23.7k tok/s`).
    - `v21_32m_asym_8_8_16_16` (`8/8/16/16`, `d_ff=975`, `483.4 KB` state): `B1×2048` `T5E-INT8-W4 = 72.0k tok/s` (**`1.73×` > ALiBi**, `B2×1024 = 93.2k`), `B8×1024 = 4,555 MB` VRAM (`23.4k tok/s`).
    - `v21_32m_asym_4_8_16_16` (`4/8/16/16`, `d_ff=970`, `441.4 KB` state): `B1×2048` `T5E-INT8-W4 = 73.5k tok/s` (**`1.77×` > ALiBi**, `B2×1024 = 97.7k`), `B8×1024 = 4,551 MB` VRAM (`24.0k tok/s`).
    - **Honest Silicon Bottleneck Finding:** Sequential-scan Triton tops out at **`1.73–1.77×` > ALiBi** with `g = 16` on Blocks 2–3; reaching **`≥ 2.0×` (`≥ 83k tok/s`)** at `B1×2048` requires a **chunkwise-parallel WY Triton prefill kernel** (evaluated after Track 8A picks the quality winner among `4/8/16/16`, `8/8/16/16`, and `16/16/16/16`!).
  - **`48.0M` Track 8C Hardware Feasibility Locked (`ea8602e`):**
    - `v21_48m_4x1_asym` (`47.99M`, `4×1`, `H=352, d=1056, d_ff=1309`, `8/8/16/16`, `628.1 KB` state): **`B8×1024` AdamW = `5,598 MB` VRAM** (`17.8k tok/s`), **`B1×2048` `T5E-INT8-W4 = 59.5k tok/s` (`1.43×` > 32M ALiBi!)**, deduplicated tied-weight FP16 checkpoint = **`91.57 MB` (`< 100 MB` GitHub single-file audit cap!)**. (`6×1` `48M` uses `6,465 MB` VRAM and slows to `46.5k = 1.12×`, so **`4×1` `48.0M` is decisively preferred!**)
  - **Clean-Room `CarbonBrain v4.3` Already Verified on Silicon (`ea8602e`):**
    - `detect_ambient_junk_window_v43` (`min_window_tokens=24` + quantization-invariant bulk `q75(F_bi)` gating, dropping standalone `q25` bypass) swept **`6/6` adversarial unseen regimes** (`astrophysics`, `python_code`, `json`, `minified_js`, `url_tracking`, `numeric_csv`), **`0.0%` short-fact false shed**, **`0.0%` prose false shed**, **`100.0%` junk rejection**, and **`93.33%` answer capture in BOTH BF16 AND real SM 8.9 4-bit (`T5E-PC/PTk-W4A4`)**!
    - Honest All-3-Class `1,000,000`-entry DDR5 E2E latency (`active 0.0216 ms`, `evicted 0.0088 ms`, `ookb 0.0051 ms`): **`median = 0.0126 ms`, `mean = 0.0320 ms`, `p95 = 0.1895 ms < 0.20 ms`**, `0.0%` false `<ERR_EMPTY>`.

### Exact Remaining Targets Closed by Round 8 (No Guesswork!)
| Bottleneck Diagnosed in `c82d0c9` | Forensically Proven Root Cause | Round 8 Surgical Cure |
|---|---|---|
| **B8-1: `4× OOD` (`> 900` tok) Non-Markovian `v1` Forgetting** (`RegB 4× = 77.3%` vs `85%`, `math_3tool v1@653t = 66.7%` while `op@896t = 100%`) | Uniform `gate_proj.bias[Nc:] = +3.8` (`γ = 0.978`, `31`-tok half-life) left **`37/40` (`92.5%`) clusters in Blocks 0–2 decaying `< 10%` by `500` tok** (`0/14` surviving in Block 0, `2/14` in Block 1, `1/12` in Block 2!) + `Ewald` capped at `lam_min = 0.05` (`13.9`-tok half-life) + uniform write rate `β = σ(-0.5) = 0.38` overwriting `M` during distractor prose. | **Track 8A (`TrotterSpinor v2.1`):** **RG Log-Spaced Multi-Scale `γ` Forget-Gate Init** spanning half-lives `16 → 4,096 tok` in EVERY layer (`bias ∈ [3.12, 8.68]`) + **Sparse `β` Init (`-0.5 → -1.5`)** linearly coupled to horizon + relax **`Ewald lam_min: 0.05 → 0.002`** (`346`-tok half-life)! |
| **B8-2: `B1×2048` Speed Trade-Off** (`61.3k–62.6k tok/s = 1.48×–1.51×` > `ALiBi-GPT` vs `≥ 1.75–2.0×`) | Running `g = 16` (`64×48`, `3` V-tiles) sequentially in ALL 4 layers cost `-35%` recurrence throughput vs R6 v1 (`97.2k tok/s`). | **Track 8A (`TrotterSpinor v2.1`):** **Asymmetric Cluster Schedule** — `ea8602e` proved **`4/8/16/16` (`73.5k = 1.77×`, `441 KB`)** and **`8/8/16/16` (`72.0k = 1.73×`, `483 KB`)** gain `+21–24%` free sequential speed; Cloud `Exp 21A` filters quality (`4/8/16/16` vs `8/8/16/16` vs `16/16/16/16`), and optional **Chunkwise-Parallel WY Triton Prefill** unlocks `≥ 2.0×` (`≥ 83k tok/s`)! |
| **B8-3: `CarbonBrain v4.2` Noise-Gate Edge Cases & Disconnected `<ERR_EVICTED>` Escalation** | (a) Ultra-short `7–11`-token facts tripped `q25/q75` percentiles (`15%` 4-bit false shed); (b) standalone `q25_s` bypass falsely shed `python_code`; (c) 4-bit logit softening dipped single-token `q95_F` on JSON; (d) `full_e2e_lats_ms` omitted `active_queries`; (e) `<ERR_EVICTED>` wasn't yet wired into live agent tool grammar! | **Track 8B (`CarbonBrain v4.3` + Live Escalation):** (a–d) **ALREADY VERIFIED in `ea8602e` & `Exp 21B`** (`W_min=24` + bulk `q75_F` gating → `0.0%` code/JSON/fact false shed in BOTH BF16 & 4-bit, `0.0126 ms` all-3-class E2E!); (e) wire **`<ERR_EVICTED>` → `<CALL_COLD>`** live as a 5th task family contrasting `<ERR_EMPTY>` → alias retry! |
| **B8-4: WikiText-Only Single-Domain Ceiling** | `32M` model pretrained strictly on English Wikipedia (`T_train = 512`) has zero native Code/Math fluency. | **Track 8C (Owner-Gated After Gate 8A/8B):** Scale winning `TrotterSpinor v2.1` to **`v21_48m_4x1_asym` (`47.99M`, `H=352, d=1056, d_ff=1309`, `91.57 MB` dedup FP16 < `100 MB` GitHub cap!)** trained at **`T_train = 1,024`** (`B_micro=8, grad_accum=2`, `5,598 MB` VRAM, `59.5k = 1.43×` > 32M ALiBi!) on mixed **FineWeb-Edu + Code + Math** (`~200–300 MB` curated slice)! |

---

## 1. Execution Sequence Lock (Causal Discipline First!)

1. **Phase 8.0 (Parallel — Complete):**
   - **Local PC (`ea8602e`, Done):** Benchmarked all 6 `32M`/`48M` asymmetric configs on RTX 4060 SM 8.9 AND landed/verified Clean-Room `CarbonBrain v4.3` (`6/6` BF16 & 4-bit, `0.0126 ms` all-3-class E2E).
   - **Cloud (`Exp 21A` + `Exp 21B`):**
     - **`Exp 21B`**: Independent pure-CPU verification of `CarbonBrain v4.3` (including `ea8602e` quantization-invariant bulk `q75_F` gating) on `32.00M` `trotter_4x1_v2_bpe_32m_s42.pt` across all `120` standard segments + `8` adversarial regimes (`FP32` & `T5E-PC/PTk-W4A4`).
     - **`Exp 21A`**: Controlled 4-core parallel toy filter (`V=1,024` Tied BPE, exact `<0.1%` param/FLOP parity) comparing **`v2_base_g16` (`16/16/16/16`)** vs **`v21_rg_g16` (`16/16/16/16` + RG)** vs **`v21_rg_asym_881616` (`8/8/16/16` + RG)** vs **`v21_rg_asym_481616` (`4/8/16/16` + RG)** on prose + `1× / 2× / 4× OOD` non-Markovian `math_3tool` + Zero-Shot OOV + live **`<ERR_EVICTED>` → `<CALL_COLD>`** vs **`<ERR_EMPTY>` → alias retry** discrimination!

2. **Phase 8.1 — Track 8A/8B (`32.00M` Exact Causal Apples-to-Apples Silicon Proof, ~22 min GPU, Zero Downloads):**
   - Train `trotter_4x1_v21_bpe_32m` (`32.00M`, exact Track 6A `V=8,192` WikiText-103 `2,000`-step parity!) with the Gate-8A winning `TrotterSpinor v2.1` config (`rg_gamma_init=True`, `gamma_hl_range=(16.0, 4096.0)`, `beta_bias_range=(-0.5, -1.5)`, `lam_min=0.002`, and Pareto-winning asymmetric schedule). Optionally test **Chunkwise-Parallel WY Triton Prefill** if targeting `≥ 2.0×` (`≥ 83k tok/s`) at `B1×2048`!
   - Fine-tune `trotter_4x1_v21_bpe_32m_agent` (exact Track 6B `1,200`-step parity + **5th live task family `evicted_escalate`**: `<RES><ERR_EVICTED></RES>` → `<CALL_COLD> entity </CALL_COLD>` backed by live `1M`-entry `CarbonBrain v4.3` DDR5 + `1 MiB` Bloom + Cold-Disk fallback!).
   - Evaluate BOTH **Regime A (Zero-Shot OOV `575` unseen words)** AND **Regime B (`2.06M` entities)** across `1× / 2× / 4× OOD` (`BF16`, `T5E-PT-W4`, `T5E-PC-W4`, `Full-PT-W4`) + live `<ERR_EVICTED>` vs `<ERR_EMPTY>` discrimination!
   - Cloud runs independent pure-PyTorch CPU `strict=True` hostile audit (Phase 8.2), verifying Block 0–2 `γ^{500}` cluster survival and `4×` `v1` slot accuracy!

3. **Phase 8.3 — Track 8C (`48.0M` Mixed FineWeb-Edu + Code + Math, `T_train = 1,024` — Gated on Owner Approval!):**
   - **Gate 8B Prerequisite Status: PASSED (`eb2a3ef` audited `strict=True` in [`reports/round8_phase82_audit_and_cirno_synthesis.md`](file:///home/antigravity/DevaRamadhan/spinor-llg-lab/reports/round8_phase82_audit_and_cirno_synthesis.md))!**
   - Only after the owner approves the `~200–300 MB` dataset download and `~1.5–2 hr` RTX 4060 training run:
     - **Architecture Budget (`ea8602e` + `eb2a3ef` verified):** `v21_48m_4x1` (**`~47.99M` params**, `H=352, d=1056, d_ff=1309`, **`91.57 MB` dedup FP16** `< 100 MB` GitHub single-file audit cap, `5,598 MB` VRAM at `B_micro=8 × T=1,024` with `grad_accum=2`), keeping **FULL `(16, 16, 16, 16)` capacity accelerated by Phase 8.1b `WY C=32` Triton Prefill** (which already hit `110.2k tok/s = 2.66×` > ALiBi at `32M`, eliminating any need to shrink lower-layer `g=16`!) — or `(8, 8, 16, 16)` if VRAM/state margin prefers.
     - **Adopted Clean-Room Cirno Upgrades (`Exp 22` Verified):**
       1. **WSD LR Schedule (`5%` warmup → `75%` plateau → `20%` `1 - sqrt(q)` cooling quench)** for multi-domain pretraining.
       2. **Clean-Room Refusal-Slop / Zero-MI Boilerplate Corpus Filtering** on the `~200–300 MB` **FineWeb-Edu + Python/JSON Code + GSM/Symbolic Math** mix (plus live `CarbonBrain v4.3` with the 1-line `_bg_hit` OR-fix + Python/Calc Sandbox!).
       3. **Optional Pretraining-Only Selective Kronecker-Polar (`min(m, n) >= 64` body matrices ONLY; NEVER `gate_proj`, `o_gate`, `embed`, 1D scalars, or Stage-2 agent FT — gated on a 2-min sanity check!)** to capture `-42–61%` `S_act`/`κ₄` outlier reduction without under-training `β_t` gates.
       4. **`Cayley–Möbius (ω > 0) + S_0` DEFERRED to Round 9** (needs signed zero-capable `ω` + copy-head decoupling first so it doesn't hurt Zero-Shot OOV copy).

---

## 2. Exact Mathematical Spec for `TrotterSpinor v2.1` & `<ERR_EVICTED>` Tool Contract

### 2.1 RG Log-Spaced Multi-Scale `γ` + Sparse Long-Horizon `β` (Zero Extra Parameters, 1:1 `gpu_lab/bpe_models_r7.py` Parity!)
For each block with $N_c = n_{\text{delta}} / g$ clusters, let $c \in \{0, \dots, N_c - 1\}$ index the clusters in ascending horizon order:
1. **Log-Spaced Half-Lives $\tau_{1/2, c}$:**
   $$\tau_{1/2, c} = \tau_{\min} \left(\frac{\tau_{\max}}{\tau_{\min}}\right)^{\frac{c}{\max(1, N_c - 1)}}, \qquad \tau_{\min} = 16,\ \tau_{\max} = 4096.$$
   Set $\gamma_c^{(0)} = 2^{-1 / \tau_{1/2, c}} \approx 1 - \frac{\ln 2}{\tau_{1/2, c}}$, and initialize the forget-gate bias via exact logit inverse:
   $$b_{\gamma, c} = \log\!\left(\frac{\gamma_c^{(0)}}{1 - \gamma_c^{(0)}}\right) \in [3.12,\ 8.68].$$
   - **Check:** At `c = 0` ($\tau_{1/2} = 16$): $\gamma_0 = 0.9576, b_{\gamma,0} = 3.12$ (fast local syntax/induction). At `c = N_c - 1` ($\tau_{1/2} = 4096$): $\gamma = 0.999831, b_{\gamma} = 8.68$, giving $\gamma^{500} = 0.919$ and $\gamma^{1000} = 0.844$ in **EVERY layer (`Blocks 0, 1, 2, 3`)** from step 0!
   - **Optimization note:** Keep `gate_proj.bias` in the **zero weight-decay** AdamW param group (guaranteed by `"bias" in n` in `make_optimizer_v2`!) so AdamW weight decay NEVER pulls `b_γ = 8.68` back toward `0`!
2. **Horizon-Coupled Sparse Write-Gate `β` Init:**
   Initialize write-gate bias linearly across clusters from fast (`-0.5`) to selective/sparse (`-2.0`, proven in `Exp 21A` & `eb2a3ef`!) on the longest-horizon clusters:
   $$b_{\beta, c} = -0.5 - 1.5 \cdot \frac{c}{\max(1, N_c - 1)} \in [-2.0,\ -0.5].$$
3. **Relaxed Ewald Horizon Floor:**
   Lower `lam_min` from `0.05` (`13.9`-tok ceiling) to **`0.002`** (`346`-tok ceiling) — proven in `eb2a3ef` to lift live Ewald half-lives `13.9t → 61.5–74.2t` at zero extra params!
4. **Full `(16, 16, 16, 16)` + Masked Block-Doubling `WY C=32` Triton Prefill (`eb2a3ef` Proven Winner!):**
   - Keeping full `(16, 16, 16, 16)` (`651.4 KB` state) with Local PC's 2-kernel Schur block-doubling `WY C=32` Triton prefill (`gpu_lab/kernels/triton_wy_prefill.py`, independently verified on pure CPU to `3.73e-8` even on collinear keys!) delivers **`100.4k tok/s` (`2.42×` > ALiBi, `IEEE`)** and **`110.2k tok/s` (`2.66×` > ALiBi, `TF32`, `126.5k` at `B2×1024`)** at **`0.0000` BPB drift** — completely obsoleting lower-layer `g=4/8` capacity shrinkage!

### 2.2 Live `<ERR_EVICTED>` → `<CALL_COLD>` Tool Escalation Contract (Addendum to `ROUND7_TOOL_CONTRACT`)
Reuses reserved special slots inside `V=8,192` (`<ERR_EVICTED>=15`, `<CALL_COLD>=1`, `</CALL_COLD>=2` — **zero vocab resize!**):
- `<CALL_SEARCH> e1 </CALL_SEARCH><RES><ERR_EMPTY></RES>` → entity was never indexed in DDR5 → emit alias retry `<CALL_SEARCH> e1_alias </CALL_SEARCH>` (or truthful `<ANS> UNSOLVABLE </ANS>`).
- `<CALL_SEARCH> e1 </CALL_SEARCH><RES><ERR_EVICTED></RES>` → entity was evicted from RAM → emit Cold-Disk escalation `<CALL_COLD> e1 </CALL_COLD>` → `<RES> payload </RES>` → `<ANS> v1 </ANS><END>`.
- **Production Hygiene Fix (`Phase 8.2`):** In `Live1MCarbonBrainV43TieredTool.search_tiered`, OR `_bg_hit` into `is_evicted` (`0.44%` benign fail-closed background Bloom FP rate).

---

## 3. Strict Falsification Gates (Gate 8A, Gate 8B, Gate 8C)

| Gate | Scope | Strict Pass Criteria & Audited Status |
|---|---|---|
| **Gate 8A — PASSED (`b588fda` + `ea8602e`)** | `Exp 21A` + `Exp 21B` + `ea8602e` silicon prep | **PASSED:** RG `γ` + sparse `β` + `lam_min=0.002` lifted `4×` non-Markovian recall cleanly; `CarbonBrain v4.3` hit `0.0%` code/JSON/fact false shed (`93.3%` BF16 & 4-bit answer capture, `0.0126 ms` all-3-class E2E); `48.0M 4×1` verified at `5,598 MB` VRAM & `91.57 MB` dedup FP16. |
| **Gate 8B — PASSED (`eb2a3ef` + Phase 8.2 CPU Audit)** | `32.00M` `v2.1` Base + `WY C=32` + `v2.1` Agent + `1M` `CarbonBrain v4.3` | **PASSED (`4/4` valid receipts, `strict=True`, `5.72e-6` $O(1)$ CPU parity, `3.73e-8` WY Schur parity):**<br>1. **Prose & Speed:** WT103 `2×` BF16 = **`1.4117`** (`≤ 1.425`), `T5E-PC-W4 = 1.4168` (`-0.0244` vs `Flat-DeltaNet`), `T5E-PT-W4 = 1.4267` (`-0.0823` vs `ALiBi`); **`WY C=32` = `110.2k tok/s` (`2.66×` > ALiBi)** at `0.0000` BPB drift!<br>2. **`4× / 6× OOD` Breakthrough:** RegB `4×` = **`100.0%`** across ALL 4 precisions (`1,536/1,536`); RegA OOV `4×` = **`95.3%` BF16 / `96.9%` `PT-W4` / `96.1%` `Full-PT-W4`**; Pure-CPU `math_3tool` `v1` = **`100.0%` @ `4× 1,135t` (`Full-PT-W4`) AND `100.0%` @ `6× Extreme 1,783t`** (`17/54` live clusters `γ^{500} ≥ 10%`, `15/54` at `1,000t`, Ewald `61.5–74.2t`)!<br>3. **Live `<ERR_EVICTED>` Escalation:** **`100.0%`** silicon branch routing across all 24 evals; **`100% / 100%`** pure-CPU $O(1)$ closed-loop `4×` OOV routing & E2E in `FP32` and `T5E-PT-W4` (`83%` `Full-PT-W4`)! |
| **Gate 8C — READY FOR OWNER APPROVAL (Phase 8.3)** | `v21_48m_4x1` (`47.99M`, `91.57 MB` dedup FP16 `< 100 MB` GitHub cap, `T_train=1,024`, FineWeb-Edu + Code + Math + WSD + Refusal-Slop Filter + `WY C=32`) | **Requires explicit owner approval (~200–300 MB download, ~1.5–2 hr RTX 4060).** Verified `strict=True` on pure CPU, clean English/Code/Math fluency (`0%` `CarbonBrain v4.3` code false shed, `_bg_hit` OR-fix live!), `S_act ≤ 10, λ < 0` on all 4 blocks, `< 0.015 bpb` `T5E-PC-W4` drift, and live multi-turn `DDR5 + Cold-Disk + Python/Calc` agent execution! |
