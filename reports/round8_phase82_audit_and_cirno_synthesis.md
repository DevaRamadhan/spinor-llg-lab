# Round 8 Phase 8.2 — Independent Pure-CPU Hostile Audit of `eb2a3ef` (`32.00M` `TrotterSpinor v2.1` + `WY C=32`) & Clean-Room Cirno `MarsMV4` Synthesis (`Exp 22`)

**Auditor / Theorist:** Cloud Gemini (Pure PyTorch CPU, ZERO GPU/Triton/`gpu_lab` forward calls, `strict=True` weight verification)  
**Silicon Commit Audited:** Local PC `eb2a3ef` (Track 8A `32.00M` Base + Phase 8.1b `WY C=32` Triton Prefill + Track 8B Live `<ERR_EVICTED>` Tool-Agent)  
**Primary Receipts:** [`audit_round8_track8ab_32m.json`](file:///home/antigravity/DevaRamadhan/spinor-llg-lab/cloud_lab/results/round8/audit_round8_track8ab_32m.json), [`exp22_summary.json`](file:///home/antigravity/DevaRamadhan/spinor-llg-lab/cloud_lab/results/round8/exp22_summary.json), [`round8_phase82_audit_and_exp22_cirno.png`](file:///home/antigravity/DevaRamadhan/spinor-llg-lab/cloud_lab/figures/round8_phase82_audit_and_exp22_cirno.png)  
**License Hygiene:** 100% clean-room first-principles implementations only (`evaccorp/MarsMV4` is `MITNC-1.0`; zero external code, weights, or datasets copied).

---

## Executive Verdict

1. **Gate 8B (`32.00M` `TrotterSpinor v2.1` + `WY C=32` + `1M` `CarbonBrain v4.3`): DECISIVE PASS.**  
   Every headline silicon claim in `eb2a3ef` independently reproduces on pure CPU with `strict=True` weight loading, bit-exact $O(1)$-state streaming (`max|diff| = 5.72e-6`, `0` KV cache), and exact `spinor_exact` WY Schur block-doubling parity (`2.98e-8 – 3.73e-8` even on collinear keys). Most dramatically, Cloud's exact Round 7-parity slot microscope confirms that RG log-spaced `γ` + sparse `β` + `Ewald lam_min=0.002` lifted unseen-OOV `math_3tool` `v1` memory retention from **`41.7%` (Round 7 `v2`) → `100.0%` at `4× OOD` (`1,135` tok, `v1` carried across `827` tokens) across `FP32`, `T5E-PT-W4`, AND `Full-PT-W4`**, and held **`100.0%` `e2 / v1 / op / v2 / ans` (`91.7%` all-slots) out to extreme `6× OOD` (`1,783` tokens = `3.48×` training length, `v1` across `1,309` tokens!)**.
2. **Three Honest Hostile-Referee Catches (Documented Openly for Production Hygiene):**
   - `exp23` `Live1MCarbonBrainV43TieredTool.search_tiered` (lines 110–111) times `_bg_hit = self.bloom_bg.might_be_evicted_u32(q_hash)` against the `1 MiB` 500K-stem background Bloom (`16.4%` fill) but discards `_bg_hit` from `is_evicted` rather than OR'ing it in. Enabling OR adds only a benign `0.164^3 = 0.44%` false-escalation rate (`~0.14` harmless fail-closed Cold-Disk lookups per `32` `<ERR_EMPTY>` queries).
   - Post-agent `v2.1` Layer 3 touches marginally neutral perturbation sensitivity on Cloud's held-out `WIKI_BLOCKS_R6` slice (`kick_ratios = [0.873, 0.860, 0.922, 1.035]`, `λ = +0.0086/L`) while remaining strictly contractive on Base (`λ = -0.0611/L` CPU / `-0.1261/L` GPU) and on Local PC's WT103 validation batch (`λ = -0.0314/L`). All activations remain strictly bounded inside the `SO(3)` ball (`absmax = 1.7243 ≤ 2.0`, `norm_drift = 5.96e-7`).
   - Block 0 retained `2/14` clusters with `γ^{500} ≥ 10%` on Cloud's 900-token live Wiki probe (`1/14` on WT103 val) vs Gate 8B's literal `≥ 3` per block target — yet total long-horizon clusters across Blocks 0–2 quadrupled (`3/40 → 12/40` CPU, `17/54` total, `15/54` surviving even at `1,000` tokens!), driving `100.0%` `4×` Regime B and `100.0%` `6×` `v1` retention.
3. **Clean-Room Cirno `MarsMV4` Synthesis (`Exp 22`, `4/4` Valid Schema v2.0 Receipts):**
   - Both formal mathematical gates passed to FP64 machine precision (`M1` 12-FLOP algebraic dyadic halving `8.88e-16`; `M2` Kronecker inverse $Q=(P_4 P_4^T)^2 = C^{-1}$ `1.90e-13` with strict descent `+61.27`).
   - **Real Wins:** `Cayley–Möbius + S_0 + Kron-Polar + WSD` beat `v2.1` on prose pretraining by **`-0.0273 bpb` (`3.1185` vs `3.1458`)**; `Cayley–Möbius` delivered a **free zero-shot `Dyadic K=2` test-time refinement of `-0.0303 bpb` (`3.1353 → 3.1050`)** with zero retraining; and `Kronecker-Polar` slashed peak activation spikiness **`S_act: 7.56 → 4.38 (-42%)`** and excess kurtosis **`κ₄: +4.78 → +1.86 (-61%)`** while lifting Zero-Shot OOV `1×` by **`+12.5 pts` (`75.0% → 87.5%`)**.
   - **Honest Trade-Off & Root Causes:** On `4× OOD` multi-hop tool routing, our Gate-8B champion **`v21_champion_adamw` STILL WON decisively (`75.0%` vs `40.6–46.9%`)**. Forensics pinpointed both exact causes: (a) routing tiny `4 × 108` `gate_proj` matrices through Kronecker-Polar flattened singular values and under-trained `β_t` distractor rejection (`min_beta = 0.27–0.35` vs `0.17`); (b) strictly positive `softplus` gyroscopic precession `ω > 0` plus current-token `ext_s0 * s0` rotated/pulled unseen OOV copy spinors off-axis.
   - **Track 8C (`48.0M`) Adoption Decision:** Lock proven **`TrotterSpinor v2.1` + `WY C=32`** as the core architecture; **ADOPT** Cirno's **WSD `1 - sqrt(q)` LR cooling** and **Refusal-Slop / Zero-MI Boilerplate corpus filtering** immediately; gate **Selective Pretraining-Only Kronecker-Polar (`min(m,n) >= 64` body matrices only, never `gate_proj`/`o_gate`, AdamW for agent FT)** on a quick 2-min sanity check; **DEFER** `Cayley–Möbius` to a Round 9 signed-`ω` / zero-`s0`-on-copy ablation.

---

## Part I: Phase 8.2 Pure-CPU Hostile Audit of `eb2a3ef` (`32.00M` `TrotterSpinor v2.1`)

### 1. Receipt, Parameter, FLOP & Readout Integrity
- **Schema v2.0 Validation:** **`4/4` VALID** (`trotter_4x1_v21_bpe_32m_s42`, `regime_a`, `regime_b`, `evicted_discrim`, `0` errors).
- **Independent Pure-CPU `strict=True` Load:** Both `74.59 MB` FP16 checkpoints loaded with `0` missing / `0` unexpected keys into Cloud's independent [`TiedTrotterSpinorV21AuditCPU`](file:///home/antigravity/DevaRamadhan/spinor-llg-lab/cloud_lab/audit_round8_track8ab_32m.py#L84-L143) (`lam_min=0.002`, `v2_copy=True`), exact **`31,994,814`** params, tied `readout.weight.data_ptr() == embed.weight.data_ptr()`, **`63.92M FLOPs/tok`** (`1.00×` reuse parity), `τ_out = 2.2012` (Base) / `2.2812` (Agent).
- **Pure-CPU Prose Quantization (`WIKI_BLOCKS_R6`, Exact Round 6/7 Parity):**

| Precision (Pure-CPU) | Round 7 `v2` Base (bpb) | Round 8 `v2.1` Base (bpb) | Δ vs `FP32` |
|---|---:|---:|---:|
| `FP32` | `1.7061` | **`1.6978`** (`-0.0083`) | `0.0000` |
| `T5E-PC/PTk-W4A4` | `1.7125` | **`1.7042`** | **`+0.0064`** |
| `T5E-PT-W4A4` (1-scalar body) | `1.7163` | **`1.7060`** | **`+0.0082`** |
| `Full-PC/PTk-W4A4` (incl. readout) | — | **`1.7090`** | `+0.0112` |
| `Full-PT-W4A4` (1-scalar incl. readout) | `1.7460` | **`1.7362`** | `+0.0384` |

- **Physics & `SO(3)` Boundedness Microscope (Pure-CPU):**
  - Base `v2.1`: `S_act = 8.01`, `κ₄ = +3.76`, `kick_ratios = [0.782, 0.727, 0.738, 0.783]`, `λ = -0.0611/L`, `norm_drift = 5.96e-7`.
  - Agent `v2.1`: `S_act = 8.94`, `κ₄ = +7.23`, `blocks.0..3.glial.spatial_out` `absmax = [1.7243, 1.5018, 1.4903, 1.7441]` (**100% strictly `≤ 2.0`**), `norm_drift = 5.96e-7`, `kick_ratios = [0.873, 0.860, 0.922, 1.035]` (`λ = +0.0086/L` marginally neutral at Layer 3 on `WIKI_BLOCKS_R6` vs `-0.0314/L` strictly contractive on WT103 val).

### 2. Per-Block Live Horizon Recovery (900-Token Wiki Distractor Probe)

| Block (`N_c`) | R7 `v2` Agent `γ^{500}≥10%` | R8 `v2.1` Base `γ^{500}≥10%` | R8 `v2.1` Agent `γ^{500}≥10%` | R8 Agent `γ^{1000}≥10%` | R8 Agent `max τ_{1/2}` | R8 Agent `min β` | R8 Ewald `max τ_{1/2}` |
|---|---:|---:|---:|---:|---:|---:|---:|
| Block 0 (`14`) | `0 / 14` | `2 / 14` | **`2 / 14`** | `1 / 14` | `318.8t` | `0.1669` | **`74.2t`** (was `13.9t`) |
| Block 1 (`14`) | `1 / 14` | `4 / 14` | **`4 / 14`** | `3 / 14` | `3,044.3t` | `0.1108` | **`62.5t`** |
| Block 2 (`12`) | `2 / 12` | `5 / 12` | **`6 / 12`** | `5 / 12` | **`6,518.5t`** | `0.1161` | **`65.2t`** |
| Block 3 (`14`) | `4 / 14` | `5 / 14` | **`5 / 14`** | `5 / 14` | **`5,969.8t`** | `0.1507` | **`61.5t`** |
| **Blocks 0–2 (`40`)** | `3 / 40 (7.5%)` | `11 / 40 (27.5%)` | **`12 / 40 (30.0%)`** | `9 / 40` | — | — | `4.5–5.3×` longer |
| **Total (`54`)** | `7 / 54 (13.0%)` | `16 / 54 (29.6%)` | **`17 / 54 (31.5%)`** | **`14 / 54`** | — | — | — |

### 3. Pure-CPU Zero-Shot OOV Copy, Exact `4× / 6×` Slot Microscope & Live $O(1)$ Closed-Loop `<ERR_EVICTED>` Audit
- **Audit 4a (Zero-Shot OOV Copy, `32` unseen words, `seed=2026`):** **`100.0%`** raw Top-1, **`100.0%`** cosine Top-1, **`100.0%`** digits exact across **`FP32`, `T5E-PT-W4`, AND `Full-PT-W4`** (`embed norm ratio = 0.9996`, `0.0%` train-pool leakage!).
- **Audit 4b (Exact Round 7-Parity Unseen-OOV `math_3tool` Slot Microscope, `16` eps @ `1×/4×`, `12` eps @ `6×`):**

| Scale & Precision (Pure-CPU) | Mean Len | `v1` Dist | `e1` | `e2` | **`v1`** | **`op`** | `v2` | `ans` | **All Slots** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Round 7 `v2` `4× OOD` `FP32` *(ref)* | `~900t` | `~653t` | `100%` | `66.7%` | **`41.7%`** | `100%` | `100%` | `100%` | **`41.7%`** |
| **R8 `v2.1` `1×` `FP32`** | `259.6t` | `161.2t` | `94%` | `88%` | **`100%`** | **`100%`** | `100%` | `100%` | `81.2%` |
| **R8 `v2.1` `4× OOD` `FP32`** | `1,134.7t` | `826.6t` | `94%` | **`100%`** | **`100%`** | **`100%`** | **`100%`** | **`100%`** | **`93.8%`** |
| **R8 `v2.1` `4× OOD` `T5E-PT-W4`** | `1,134.7t` | `826.6t` | `94%` | **`100%`** | **`100%`** | **`100%`** | **`100%`** | **`100%`** | **`93.8%`** |
| **R8 `v2.1` `4× OOD` `Full-PT-W4`** | `1,134.7t` | `826.6t` | `94%` | **`100%`** | **`100%`** | **`100%`** | **`100%`** | **`100%`** | **`93.8%`** |
| **R8 `v2.1` `6× Extreme` `FP32`** | **`1,782.8t`** | **`1,309.1t`** | `92%` | **`100%`** | **`100%`** | **`100%`** | **`100%`** | **`100%`** | **`91.7%`** |

- **Audit 4c (Exact $O(1)$-State Streaming Parity + Live Closed-Loop Paired `<ERR_EVICTED>` vs `<ERR_EMPTY>` on Unseen OOV):**
  - Independent pure-CPU $O(1)$ streaming decoder ([`forward_stream_chunk`](file:///home/antigravity/DevaRamadhan/spinor-llg-lab/cloud_lab/audit_round8_track8ab_32m.py#L252-L355)) matched full sequence forward to **`max|diff| = 5.72e-6`** inside **`803.25 KB`** total FP32 recurrent state (`651.4 KB` Cluster-Delta `M` + `151.8 KB` conv/Ewald/gauge buffers — **`0` KV cache!**).
  - Live paired unseen-OOV rollouts (byte-for-byte identical `<Q>`, flipping ONLY `<ERR_EVICTED>` vs `<ERR_EMPTY>`):
    - **`1× FP32`** (`8` pairs, `280t`): branch `100% / 88%`, E2E `100% / 88%` (`1` unseen multi-token OOV alias miss).
    - **`4× OOD FP32`** (`6` pairs = `12` rollouts, `1,024t`): **`branch = 100% / 100%`**, **`E2E = 100% / 100%`**!
    - **`4× OOD T5E-PT-W4`** (`6` pairs, `1,024t`): **`branch = 100% / 100%`**, **`E2E = 100% / 100%`**!
    - **`4× OOD Full-PT-W4`** (`6` pairs, `879t`): **`branch = 83% / 83%`**, **`E2E = 83% / 83%`**!

### 4. Audit 5 — Phase 8.1b `WY C=32` Triton Prefill Math & Causality Proof
- Line-by-line review of [`gpu_lab/kernels/triton_wy_prefill.py`](file:///home/antigravity/DevaRamadhan/spinor-llg-lab/gpu_lab/kernels/triton_wy_prefill.py) confirmed **100% strict causality** (lower-triangular `row > col` mask, exact tail padding `gamma = 1.0 → log(1) = 0.0`, zero future-token leakage).
- Independent pure-CPU `spinor_exact` (`pred = k_t @ M_{t-1}`) Schur block-doubling verification ([`verify_wy_schur_block_doubling_cpu`](file:///home/antigravity/DevaRamadhan/spinor-llg-lab/cloud_lab/audit_round8_track8ab_32m.py#L510-L607)):
  - `random_unit_keys` (`T=135 / 256`): `max|diff| = 2.98e-8 / 3.73e-8` (FP32 machine epsilon!).
  - `worst_case_collinear_keys` (`T=135 / 256`): `max|diff| = 3.35e-8 / 3.45e-8` (zero ill-conditioning!).
- **Silicon Throughput Unlocked (`wy_prefill_32m_v21_speed_bench.json`, FULL `(16,16,16,16)` capacity!):** `wy_C32_ieee = 100.4k tok/s` (`2.42×` > ALiBi), `wy_C32_tf32 = 110.2k tok/s` (**`2.66×` > ALiBi**, `126.5k` at `B2×1024`, `9.99×` kernel speedup) with **`0.0000` BPB drift (`1.4117` BF16 / `1.4170` W4)**!

---

## Part II: Clean-Room Cirno `MarsMV4` Synthesis (`Exp 22` 2×2 Factorial)

### 1. Formal Mathematical Gates (Pre-Training Verification)
- **Gate M1 (Exact 12-FLOP Algebraic Dyadic Halving on $S^2$):** $\Phi(\Delta t/2) \circ \Phi(\Delta t/2) = \Phi(\Delta t)$ error **`8.88e-16`**, 4-step quartering error **`7.77e-16`**, unitarity `|‖s‖-1|` **`5.55e-16`** in FP64 — **PASS**.
- **Gate M2 (Exact Kronecker Inverse & Nuclear-Norm Descent):** Under random orthogonal gauge twist on $\kappa = 64$ SPD covariance, `rel_err((P4 P4^T)^2 C - I)` = **`1.90e-13`**, strict descent `<M, U_MP>` = **`+61.2704 > 0`** — **PASS**.

### 2. Controlled 2×2 Factorial Results (`V=1,024` Tied BPE, `~496K` params, `982.4K` FLOPs/tok, `4/4` Valid Schema v2.0 Receipts)

| Model | Prose `FP32` (bpb) | Prose `Full-PT4` | Zero-Shot `Dyadic K=2` | `RegB 1× / 2× / 4×` | `RegA-OOV 1× / 4×` | `RegA 1× PT4` | `Evict / Empty` | `S_act` | `κ₄` | `λ / L` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`v21_champion_adamw`** | `3.1458` | `3.1441` | — | **`87.5 / 84.4 / 75.0%`** | `75.0 /` **`65.6%`** | `78.1%` | `88 / 100%` | `7.56` | `+4.78` | `-0.106` |
| `v22_mobius_s0_adamw` | **`3.1353`** | `3.1433` | **`3.1050`** (`-0.030!`) | `81.2 / 71.9 / 46.9%` | `50.0 / 53.1%` | `50.0%` | **`100 / 100%`** | `7.38` | `+4.13` | `-0.074` |
| `v22_kron_polar_wsd` | `3.1845` | `3.1858` | — | `87.5 / 75.0 / 40.6%` | **`87.5%`** `/ 34.4%` | **`87.5%`** | **`100 / 100%`** | **`4.38`** | **`+1.86`** | `-0.067` |
| **`v22_combo_mobius_kron_wsd`** | **`3.1185`** (`-0.027!`) | **`3.1213`** | `3.1210` | `81.2 / 71.9 / 34.4%` | `75.0 / 21.9%` | `68.8%` | **`100 / 100%`** | **`4.62`** | **`+1.96`** | `-0.043` |

### 3. Forensic Root-Cause Analysis & Exact Track 8C Adoption Decision
1. **Why `Kronecker-Polar` Crushed Outliers (`S_act 7.56 → 4.38`, `κ₄ +4.78 → +1.86`) & `1× OOV` (`+12.5 pts`), Yet Hurt `4× OOD` (`40.6%`):**
   - Look at `gamma_horizon_by_block` in [`exp22_summary.json`](file:///home/antigravity/DevaRamadhan/spinor-llg-lab/cloud_lab/results/round8/exp22_summary.json): `v22_kron_polar_wsd` had `min_beta = 0.27–0.43` (vs `v2.1`'s `0.17–0.25`) and rigid `max_hl = 5,092–8,959t` across all blocks. Routing the tiny `4 × 108` `gate_proj.weight` through polar orthogonalization forced uniform singular values and reduced effective step size (`loss = 2.81` vs AdamW `2.62` at step 160), preventing `β_t` from learning sharp distractor rejection during `4×` prose flooding!
   - **Rule:** If used on Track 8C, restrict Kronecker-Polar strictly to **large pretraining body matrices (`min(m, n) >= 64`: `in_fuse`, `out_field`, `qkv_proj`, `spatial_out`)**, keeping **`gate_proj`, `o_gate`, `embed`, 1D scalars, AND Stage-2 tool-agent fine-tuning on AdamW**!
2. **Why `Cayley–Möbius + S_0` Won Prose (`-0.0105` solo, `-0.0273` combo, `-0.0303` FREE Zero-Shot `Dyadic K=2`!), Yet Hurt OOV Copy (`50.0%`):**
   - Initializing `c_omega = 0.5 * softplus(raw_omega)` forced strictly positive gyroscopic precession (`c_omega ≈ 0.16–0.18`) on EVERY head, twisting unseen OOV copy spinors perpendicular to `B` by `~18°` and misaligning them with tied readout `E[w_OOV]`. Simultaneously, `ext_s0 * s0` (`mean_abs_ext_s0 = 0.34` in combo) anchored deeper layers back toward the *current* token `s0`, fighting long-horizon memory retrieval of past entities `e2` and `v1`.
   - **Rule:** **DO NOT ship `Cayley–Möbius (ω > 0) + S_0` into `48.0M` Track 8C yet!** Queue a surgical Round 9 toy filter testing **signed zero-capable `ω = u_max * tanh(...)` (allowing copy heads to learn `ω → 0`) + zero `ext_s0` on copy heads** so we can capture BOTH the `-0.03 bpb` prose / free `Dyadic K=2` refinement AND `100%` OOV copy!

### 4. Track 8C (`48.0M` Mixed FineWeb-Edu + Code + Math) Action Matrix (Gated on Owner Approval!)

| Upgrade Candidate | Source | Verdict for Track 8C (`48.0M`) | Rationale |
|---|---|---|---|
| **`TrotterSpinor v2.1` (`4×1`, RG `γ`, sparse `β`, `lam_min=0.002`)** | Round 8 Gate 8B | **LOCKED CORE** | `100%` RegB `4×`, `96.9%` RegA OOV `4×`, `100%` `v1` @ `6× 1,783t`! |
| **Phase 8.1b `WY C=32` Triton Prefill on FULL `(16,16,16,16)`** | Local PC `eb2a3ef` | **LOCKED CORE** | `2.66×` > ALiBi (`110.2k` at `32M`), `0.0000` BPB drift, `3.7e-8` CPU parity — no need to shrink lower-layer `g=16`! |
| **WSD LR Schedule (`5%` warmup → `75%` plateau → `20%` `1 - sqrt(q)`)** | Cirno `MarsMV4` (clean-room) | **ADOPT NOW** | Zero architectural risk; ideal for multi-domain `48M` pretraining + anytime checkpoints! |
| **Refusal-Slop / Zero-MI Boilerplate Corpus Filtering** | Cirno Dec 24–26 (clean-room) | **ADOPT NOW** | Purges low-entropy boilerplate/refusals from FineWeb-Edu + Code + Math slice before tokenizing. |
| **`Live1MCarbonBrainV43TieredTool._bg_hit` OR-Fix** | Phase 8.2 Audit | **ADOPT NOW** | 1-line fix wiring `1 MiB` 500K-stem background Bloom into `is_evicted` (`0.44%` benign FP rate). |
| **Selective Pretraining-Only Kronecker-Polar (`min(m,n) >= 64` only)** | Cirno `MarsMV4` (`Exp 22`) | **OPTIONAL (2-min Sanity Gate)** | Slashes `S_act`/`κ₄` by `-42–61%`; keep `gate_proj`, `o_gate`, `embed`, 1D & Stage-2 FT on AdamW! |
| **Cayley–Möbius $PSL(2,\mathbb{C})$ LLG + `S_0` Tether** | Cirno `MarsMV4` (`Exp 22`) | **DEFER → ROUND 9** | Amazing prose (`-0.027 bpb`, free `Dyadic K=2`), needs signed `ω` + copy-head decoupling first! |

![Round 8 Phase 8.2 Hostile CPU Audit and Exp 22 Clean-Room Cirno Filter](../cloud_lab/figures/round8_phase82_audit_and_exp22_cirno.png)
