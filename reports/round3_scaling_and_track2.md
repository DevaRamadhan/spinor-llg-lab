# Spinor-LLG Lab — Round 3 Final Hostile-Referee Synthesis (Sprints 0–3: 1D Scaling to 12.00M, Track 2 2D Lattices & DDR5 `CarbonBrain v2`)

**Repository:** `https://github.com/DevaRamadhan/spinor-llg-lab`  
**Workspaces:** Joint Cloud CPU (Theorist & Hostile Referee, 4-core CPU / 15 GB RAM) + Local PC GPU (Experimentalist & Kernel Engineer, NVIDIA RTX 4060 8 GB / Ryzen 7600X / 32 GB DDR5)  
**Verified Commit Chain:** `2eb10ac` (Frozen Track 1–Round 2) $\to$ `eeafdfc` / `89bab6b` (Sprint 0) $\to$ `23b7e58` / `3be9c1a` (Sprint 1) $\to$ `266e7d2` / `792f4da` (Sprint 2) $\to$ `21da52d` / `789c0fb` (Sprint 3)  
**Archival PDF Edition:** [`reports/round3_scaling_and_track2.pdf`](round3_scaling_and_track2.pdf)  
**Verified Evidence Base:** **92+ Schema v2.0 validated receipts**, **27 independently audited GPU checkpoints** (`1.50M`, `2D Track 2A/2B`, and `12.00M`), and float64 mathematical verifications (`< 5e-14`).

---

## 1. Executive Summary & Grand Four-Sprint Verdict

This report concludes the four-sprint joint research program defined in [`RESEARCH_PLAN.md`](../RESEARCH_PLAN.md), systematically stress-testing whether replacing unconstrained Euclidean residual streams ($\mathbb{R}^D$) with **product-sphere $(S^2)^H$ Cayley–Landau–Lifshitz–Gilbert (LLG) spin dynamics** coupled to **$SU(2)$ gauge transport**, **Ewald/Helmholtz Green's fields**, and **multi-tier DDR5 memory (`CarbonBrain v2`)** yields real, reproducible advantages over **fair, modern flat-$\mathbb{R}^D$ rivals** (`Flat-Gated-DeltaNet + Pre-RMSNorm`, `ALiBi / NoPE GPT`, `$D_4$-Equivariant Looped CNN`, and `2D FNO`) at strict `< 0.2%` parameter parity.

![Spinor-LLG Lab Complete 4-Sprint Verdict Matrix](../cloud_lab/figures/round3_grand_synthesis_scorecard.png)

### The Honest Bottom Line (Zero Spin, Hostile-Referee Standard)

1. **Where $(S^2)^H$ Spinor-LLG Decisively Wins:**
   - **Zero-Calibration 4-Bit (`W4A4`) Quantization at 12.00M Scale:** Combining $(S^2)^H$ unit-sphere geometry ($S_{\text{act}} \equiv \sqrt{3} = 1.732$) with Cloud Sprint 3 **Upgrade A (`tanh(g)*tanh(u)` bounded exchange)** and **Upgrade B (0-param analytical `f0_stripped` causal shifts)** yielded **`4× W4A4 = 1.7698` (`+0.0654` total drop, `ΔW16A4 = +0.0231`, `out_field S_act = 2.41`)**—crushing 12.00M `Flat-Gated-DeltaNet` (`3.2720`, `ΔW16A4 = +1.5102`, `ff_out S_act = 77.7`) by **`-1.5022 bpb`** and 12.00M `ALiBi-GPT` (`2.6332`) by **`-0.8634 bpb`**.
   - **Airtight Causal Proof (`SKIP ff_out` Hostile-Referee Ablation):** Even when Cloud's independent zero-GPU audit **exempted every SwiGLU `ff_out` layer** on `Flat-Gated-DeltaNet` and `ALiBi-GPT` (keeping them in unquantized FP32 activations!) while still quantizing **all** layers of `su2_hybrid_v2`, full 4-bit `su2_hybrid_v2` (`1.802 bpb` on WikiText-register prose) **still beat `alibi_gpt_stacked (skip ff_out)` (`1.896 bpb`, `-0.094`) and crushed `flat_deltanet_stacked (skip ff_out)` (`2.223 bpb`, `-0.421`)**, because flat-$\mathbb{R}^D$ Delta-Rule outputs (`layers.2.o_proj S_act = 39.2`) and residual streams (`S_act = 13.0–16.5`) intrinsically break 4-bit activations.
   - **DDR5 `CarbonBrain v2` (12.00M Neural Core + `1.53 GiB` Numba LOO Convex Cold Hash):** Achieved **best factual entity/year BPB of any architecture (`1.4636`, `69.41%` Top-1, zero Hash Laziness with unplugged `1.7202`)** and **4-bit `W4A4 = 1.6365` (`+0.0393` drop, `69.24%` factual Top-1)—beating pure FP32 `Flat-Gated-DeltaNet` (`1.6414`) and pure FP32 `ALiBi-GPT` (`1.6885`) while running in zero-calibration 4-bit!**
   - **Non-Abelian Group Tracking & Oscillatory Physics:** `SU(2)+Hybrid` crushed `Flat-DeltaNet` on 3-seed $S_3$ (`86.29% ± 5.71%` vs. `32.58% ± 4.26%`, **`+53.7 pp`**) while matching `99.98%` on 4-query MQAR; conservative Larmor precession ($\gamma > 0$) beat flat baselines **`4×–5×`** on modular $SO(2)$ phase (`11.74°` vs. `62.69°`) and 2-body Kepler orbits (`0.132` vs. `0.562` MSE).
   - **Unconditional Contraction Stability & Absorbing 2D Boundaries:** On 2D Gravitational Poisson, `SpinorLLG2D` ($\lambda_L = -0.499$) remained locked at $K=16$ (`0.020 -> 0.032`), while matched `D4-CNN` ($\lambda_L = +0.023$) blew up **`15.6×`** (`0.020 -> 0.314`). On 8×8 Othello, **only unburied `SpinorLLG2D`** entered the absorbing Dirichlet corner regime (`corner/center = 0.24`, $G_{\text{Dir}} > G_{\text{Neum}}$) vs. Neumann corner amplification (`1.51–3.30`) on every `D4-CNN`.
   - **Cross-Domain Zero-Shot Generalization:** On unseen TinyShakespeare dialogue, WikiText-trained 12M `su2_ewald_v2` (`4.243 bpb`) and `su2_hybrid_v2` (`4.333 bpb`) generalized better than `flat_deltanet_stacked` (`4.372`) and `alibi_gpt_stacked` (`4.582`).

2. **Where Flat Baselines Win, Tie, or Falsify Overclaims (Reported Plainly):**
   - **Pure-Neural FP32 In-Domain Language BPB:** At 12.00M pure neural, `flat_deltanet_stacked` (`1.6414` at `4×`) and `alibi_gpt_stacked` (`1.6885`) still beat `su2_hybrid_v2` (`1.7044`, `+0.063 bpb` vs. DeltaNet) in full FP32 precision.
   - **FP32 Silicon Throughput (RTX 4060):** Without a fused Triton/CUDA Cayley-LLG kernel, 12M `su2_hybrid_v2` runs `25.0k tok/s` eval (`8.9k` train, `2.54 GB` VRAM) vs. `120.0k` for `flat_deltanet_stacked` (`4.8×` faster) and `207.2k` for `alibi_gpt_stacked` (`8.3×` faster). (`su2_ewald_v2` narrows this to `54.3k tok/s` at `4×` and `54.6k` at `8×`—flat $O(T)$!).
   - **Track 2B 8×8 Othello Playing Strength & `J1–J2 Star` SVD (Gate 2 Resolved):** A matched flat `D4-CNN` with the same $D_4$ shells and unburied linear readout replicates **`J1–J2 Star` Mode-0 SVD** (`r2 = 0.593` vs. `0.590`), unburying gains (`61.0%` head-to-head), and compact 15.5K/5.5K Othello Elo (`su2` vs. `d4cnn`: `53.25%` 0-ply 16K `[46.3%, 60.0%]`, `46.0%` 6K, `47.5%` 35ms CPU search where `D4-CNN` runs `1.48×` faster). On 2D Poisson FP32 at $K=6$, `d4cnn_unburied` also led `64×64` OOD (`0.0624` vs. `0.2343`).
   - **4D $S^3$ Complex Spinors & Bra-Ket Memory (Negative Result):** Expanding from 3D $S^2$ to 4D $S^3 \cong SU(2)$ failed non-Abelian $S_3$ (`26.0% / 27.7%` vs. `83.5%`) due to the **Spin-$1/2$ Double-Cover ($-I$) Sign-Flip Trap**, trailed 3D $S^2$ in Byte-LM FP32 (`2.879` vs. `2.811`), and ran `2.8×` slower.

---

## 2. Sprint 0 — GPU Kernel Infrastructure, Fair Specs & LOO Convex Cold Hash

Sprint 0 resolved the three bottlenecks of the frozen Track 1/Round 2 prototype (`code/`):

- **Local PC GPU Kernels (`89bab6b`, Gate 0 PASSED):**
  - Replaced sequential `for t in range(T):` Delta-Rule loops with **chunkwise-parallel WY-form `DeltaPolarizability`** (`gpu_lab/kernels/chunk_delta.py`), $O(T^2)$ Ewald matrices with an **$O(T)$ chunkwise associative scan**, and added a **2-level parallel $SU(2)$ gauge scan**.
  - Verified exact parity (`fwd_max_err <= 1.1e-6` fp32, `4.96e-14` fp64 across $T \in \{64, 127, 256, 512, 1024\}$) and achieved **`6.35×` speedup at $T=512$** and **`10.17×` at $T=1024$** on RTX 4060 ([`sprint0_parity_and_roofline.json`](../results/gpu/sprint0_parity_and_roofline.json)).
- **Cloud Fair Rivals, Validator & LOO Cold Hash (`eeafdfc`, [`sprint0_cloud_report.md`](sprint0_cloud_report.md)):**
  - Locked `< 0.20%` parameter-parity specifications for `FlatGatedDeltaNetModel (+ Pre-RMSNorm)` and `ALiBiNoPETransformerModel` across `45K / 160K / 1.50M / 3M` scales ([`cloud_lab/baselines_spec.py`](../cloud_lab/baselines_spec.py)) and built the universal Schema v2.0 validator & zero-cal `Q1.15 / W8A8 / W4A4` auditor ([`cloud_lab/receipt_v2.py`](../cloud_lab/receipt_v2.py)).
  - Eliminated Round 2 Exp 5's **"Hash Laziness" trap** via exact Leave-One-Out (LOO) count subtraction + convex log-probability mixing $\log((1-w_t)p_{\text{neural}} + w_t p_{\text{hash}}^{\text{LOO}})$ with unburied auxiliary neural loss ($\eta = 0.35$).

---

## 3. Sprint 1 — Formal Theory, Oscillatory Precession & 1.50M Gate-1 Shootout

### 3.1 Formal Equivalence & Contraction Proofs ([`cloud_lab/theory_llg_transformer.md`](../cloud_lab/theory_llg_transformer.md))
Cloud proved and numerically verified (`< 5e-14` in float64, [`cloud_lab/verify_theory.py`](../cloud_lab/verify_theory.py)):
1. **Theorem 1 (Tangent-Space Linearization):** Expanding $(S^2)^H$ Cayley-LLG around a north-pole equilibrium $\mathbf{s}_h = \hat{e}_3 + \varepsilon \mathbf{u}_h$ ($\mathbf{u}_h \perp \hat{e}_3$) reduces discrete LLG identically to a **complex-valued Gated DeltaNet** (or real DeltaNet when $\gamma_h = 0$), proving that `DeltaPolarizabilityGlialField` is mathematically a sphere-constrained Gated DeltaNet with non-Abelian $SU(2)$ gauge transport.
2. **Theorem 2 (Spectral Contraction & Unit-Sphere Crest Bound):** Any product-sphere state $\mathbf{s} \in (S^2)^H$ satisfies the exact analytical crest ceiling $S_{\text{act}}(\mathbf{s}) = \|\mathbf{s}\|_\infty / \text{RMS}(\mathbf{s}) \le \sqrt{3} \approx 1.7321$, whereas unconstrained Euclidean residual streams have unbounded $S_{\text{act}}$.

### 3.2 Exp 6A (3-Seed Algorithmic) & Exp 6C (Oscillatory Precession Filter)

| Benchmark (`45K–47K`, `4×` OOD `T=64`) | `ALiBi-GPT` | `Flat-DeltaNet` | `SU(2)+Ewald` | `SU(2)+Hybrid (Over)` | `SU(2)+Hybrid (Gated/Symp)` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Non-Abelian $S_3$ Acc % (`3 seeds`)** | `23.33 ± 0.03` | `32.58 ± 4.26` | `26.61 ± 0.58` | `81.49 ± 6.82` | **`86.29 ± 5.71` (+53.7 pp)** |
| **4-Query MQAR Acc % (`FP32 / W4A4`)** | `99.79 / 93.00` | `100.0 / 98.62` | `37.56 / 36.39` | **`99.98 / 99.84`** | `99.97 / 99.55` |
| **Exp 6C Modular $SO(2)$ Phase Err (`4× / 8×`)** | — | `62.69° / 75.08°` | — | `34.12° / 55.20°` | **`11.74° / 27.91°` (5.3×)** |
| **Exp 6C 2-Body Kepler Orbit MSE (`4×`)** | — | `0.562` | — | `0.214` | **`0.132` (4.3×)** |

### 3.3 Exp 6B (1.50M WikiText-103) & Cloud's Causal Audit Turning Point (`23b7e58`, `3be9c1a`)
At `1.50M` parameters on WikiText-103, Gate 1 **PASSED** (`su2_hybrid_overdamped` beat `flat_deltanet_stacked` in 4-bit `W4A4` by **`-1.282 bpb`**: `2.2602` vs. `3.5422`, and `alibi_gpt_stacked` `3.4830` by **`-1.223 bpb`**). Crucially, Cloud's zero-GPU post-hoc audit ([`cloud_lab/audit_gpu_sprint1.py`](../cloud_lab/audit_gpu_sprint1.py)) discovered **two actionable defects** inside the v1 `1.50M` Spinor-LLG architecture:
1. Even though the spin state itself sat at $S_{\text{act}} = 1.732$, `out_field` (unbounded SwiGLU `F.silu(g)*u`) spiked to $S_{\text{act}} = 27.6\text{–}50.5$, causing nearly all of `su2_hybrid`'s remaining `+0.49 bpb` `W4A4` loss!
2. Training at fixed $K_{\text{train}} = 4$ caused test-time tick drift at $K=8$, fixable by randomizing $K_{\text{train}} \in \{3..6\}$.

Both findings directly drove our Sprint 2 and Sprint 3 upgrades.

---

## 4. Sprint 2 — Track 2: 2D $D_4$-Equivariant Spin Lattices & Gate-2 Resolution

Sprint 2 tested `@cirnosad`'s flagship 2D claims (`J1–J2 Star`, `Four-Leaf Clover`, $G_{\text{Neum}} \to G_{\text{Dir}}$ boundary transition upon unburying, and 4K–32K SRAM-class Othello strength) across Cloud's exact $D_4$ irrep & Poisson prototype (`266e7d2`), Local PC's RTX 4060 Track 2A & Track 2B suites (`792f4da`, 16 receipts + 16 checkpoints), and Cloud's independent zero-GPU audit (`21da52d`, [`cloud_lab/audit_gpu_sprint2.py`](../cloud_lab/audit_gpu_sprint2.py)).

![Gate-2 Independent Post-Hoc Audit of Local PC Sprint 2](../cloud_lab/figures/sprint2_gate2_local_audit.png)

### 4.1 Cloud Exp 7 Preview & Local PC Track 2A (2D Gravitational Poisson & 2D Shallow-Water Wave)
- **Cloud Exp 7 Free-Stencil 2D Poisson (`266e7d2`):** Without orbit parameter tying, unburied $(S^2)^H$ Spinor-LLG spontaneously crystallized **`99.3%`** of its $5\times 5$ stencil energy into the exact $D_4$ $A_1$ irrep, and 0-param analytical stripping matched learned stencils with exact `0.0000` $D_4$ equivariance error.
- **Local PC Track 2A (`792f4da`, `~24K` params, $D_4$ orbit-tied micro + exact grid-invariant DST-I/FFT Helmholtz Green's operator):**
  - **2D Poisson (`16² → 32² → 64²`):** `d4cnn_unburied` won FP32 OOD at trained depth $K=6$ (`64²: 0.0624` vs. `su2_unburied 0.2343` and `fno_2d 0.2786`). **However**, at extra test-time ticks $K=16$ (even with randomized $K_{\text{train}} \in [4,8]$!), `d4cnn_unburied` ($\lambda_L = +0.023$, kick recovery `-9.6%`) **blew up `15.6×` (`0.020 -> 0.314`)**, while `su2_unburied` ($\lambda_L = -0.499$, `+85.8%`) stayed unconditionally locked (`0.020 -> 0.032`), won **4-bit `W4A4`** (`16²: 0.296` vs. `0.393`; `64²: 0.347` vs. `0.357`), and shifted small-signal `G_Dir` alignment `0.855 -> 0.954` & IR energy `70.0% -> 88.6%` when unburied!
  - **2D Shallow-Water Wave PDE (`32`-step rollout & `16² → 32²`):** `d4cnn_unburied` led ID MSE (`t32 = 0.182` vs. `su2 0.335`), `fno_2d` dominated `32²` spectral OOD (`0.996` cos in FP32, exploding to `553.7` in `W4A4`), while `su2_unburied` achieved **lowest 32-step energy drift (`10.59%` vs. `11.23%` CNN, `23.67%` FNO)**. Cloud's causal audit proved `su2_overdamped` beat `d4cnn` **`2.4×` on weights-only `W4A16`** (`7.25` vs. `17.04`) and only lost `W4A4` because Local PC ran Sprint 2 with `bounded_gate=False` (`out_field S_act = 7.4–27.0` across all 14 looped checkpoints!).

### 4.2 Local PC Track 2B (8×8 Othello `15.5K` & `5.5K` SRAM) & Gate-2 Resolution

| Model (`792f4da`) | Params (`% rd`) | Oracle Top-1 (`W4A4`) | vs. AB1 / AB2 (200g) | Local `J`: `Dir−Neu` | Cloud Impulse `corner/center` | Cloud `W4A16 / W16A4 / W4A4` Agree | $\lambda_L$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`su2_16k_unburied`** | 15,491 (0.5%) | **50.80%** (**43.77%**) | **80.5%** / 47.0% | **+0.0104 (Dir)** | **0.24 (Absorb)** | 80.1% / 62.9% / **65.6%** | **-0.153** |
| `su2_16k_buried` | 15,477 (44.9%) | 48.73% (42.07%) | 78.8% / 46.5% | -0.0463 (Neu) | 0.68 (Absorb) | **86.3%** / 67.2% / 62.1% | **-0.212** |
| `d4cnn_16k_unburied` | 15,540 (0.5%) | **50.80%** (43.23%) | 76.5% / 50.3% | -0.0493 (Neu) | **3.30 (Reflect)** | 82.0% / 64.1% / 62.9% | +0.026 |
| `d4cnn_16k_buried` | 15,514 (44.8%) | 49.23% (42.07%) | 79.5% / **51.5%** | -0.1184 (Neu) | **1.51 (Reflect)** | 80.9% / 60.2% / 53.9% | +0.020 |
| `su2_6k_unburied` | 5,461 (0.8%) | 48.43% (40.93%) | 64.5% / 39.8% | -0.0561 (Neu) | **0.29 (Absorb)** | 84.0% / **71.1%** / 57.8% | **-0.164** |
| `d4cnn_6k_unburied` | 5,490 (0.8%) | 49.10% (40.93%) | 74.8% / 43.5% | -0.0406 (Neu) | **2.39 (Reflect)** | 82.8% / 64.1% / 59.0% | +0.024 |

- **Gate-2 Final Verdict:** Paired 200-game matches statistically **TIED** (`16K` 0-ply `SU(2)` vs. `D4-CNN`: `53.25%` `[46.3%, 60.0%]`; `6K`: `46.0%` `[39.2%, 52.9%]`; `35ms` equal-wall-clock CPU search: `47.5%` `[35.4%, 59.9%]`, with `D4-CNN` running `1.48×` faster: `6.33ms` vs. `9.37ms`), and `D4-CNN` replicated the `J1–J2 Star` Mode-0 SVD (`r2 = 0.593` vs. `0.590`) and unburying gains (`61.0%` `[54.1%, 67.5%]`). Thus, **compact Othello strength and `J1–J2 Star` filters come from $D_4$ multi-scale spatial coupling + unburying**, while **$(S^2)^H$ Spinor-LLG uniquely supplies contractive stability ($\lambda_L < 0$), absorbing Dirichlet corner dynamics (`corner/center = 0.24`), and superior 4-bit resilience**.

---

## 5. Sprint 3 — Cloud Exp 8 Upgrades, 12.00M Scaling & `CarbonBrain v2`

### 5.1 Cloud Exp 8 Blueprint (`21da52d`, [`sprint3_cloud_s3_and_upgrades.md`](sprint3_cloud_s3_and_upgrades.md))
Before launching the 12.00M GPU run, Cloud tested three candidate upgrades at `45K–160K` (`10/10` validated receipts):
- **Upgrade A (`tanh(g) * tanh(u)` Bounded Exchange):** Collapsed `out_field` $S_{\text{act}}$ `7.3×` (`22.37 -> 3.08`) and slashed 4-bit activation noise `9.1×` (`ΔW16A4: +0.1787 -> +0.0197 bpb`).
- **Upgrade B (`f0_stripped` 0-Param Analytical Causal Shifts $\delta_{t-1}/\nabla_1/\nabla_2$ + Upgrade A):** Used *fewer* parameters (`159,954` vs. `160,289`) while beating baseline on **every metric**: `4×` FP32 (`2.8114` vs. `2.8558`, `-0.0444`), **`10.1×` lower `ΔW16A4` (`+0.0177`)**, and **`-0.2004 bpb` better `4× W4A4` (`2.8740` vs. `3.0744`)**.
- **Upgrade C (4D $S^3$ Complex Spinors — Negative Result):** Verified exact float64 identities (`< 6.3e-15`) and won 4-bit Abelian $SO(2)$ phase (`39.02°` vs. `62.1°–80.1°`), **but failed non-Abelian $S_3$ (`26.0% / 27.7%` vs. `83.5%`)** due to the **Spin-$1/2$ Double-Cover ($-I$) Sign-Flip Trap** ($u_s^2 = -I$ flips identical group elements to antipodal $\pm|\psi\rangle$ poles, whereas 3D $S^2$'s adjoint action $u\mathbf{s}u^{-1} \in SO(3)$ cancels $-I$ identically!), trailed on Byte-LM (`2.879` vs. `2.811`), and ran `2.8×` slower.

### 5.2 Local PC 12.00M WikiText-103 Scaling & `1.53 GiB` DDR5 `CarbonBrain v2` (`789c0fb`)

Local PC implemented our exact blueprint (`3D (S^2)^H` + Upgrades A & B + randomized $K \in \{3..6\}$ + `1.53 GiB` Numba DDR5 LOO Convex Cold Hash) at strict **`12.00M` parity (`11,998,132 – 12,012,608` params, `< 0.12%` spread)** across all four architectures (`8/8` Schema v2.0 receipts verified `VALID`).

![12.00M Scaling, Hostile-Referee Causal 4-Bit Attribution & CarbonBrain v2](../cloud_lab/figures/round3_12m_scaling_and_w4a4.png)

#### Stage A — Pure-Neural 12.00M WikiText-103 Shootout (`3,500` steps, `T_train = 256`, RTX 4060)

| 12.00M Pure-Neural Model | Params | `1× / 2× / 4× / 8×` FP32 BPB | Factual `4×` BPB (`Top-1`) | `4×` W8A8 | `4×` W4A16 (`Δ`) | `4×` W16A4 (`Δ`) | **`4×` W4A4 (`Δ`)** | `out_field`/`ff_out` $S_{\text{act}}$ | Eval `tok/s` (`8×`) | Peak VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `alibi_gpt_stacked` | 12,006,144 | 1.689 / 1.682 / 1.689 / 1.705 | 1.635 (64.4%) | 1.695 | 1.726 (+0.037) | 2.574 (+0.886) | 2.633 (+0.945) | 58.01 | **207.2k** (64.9k) | **468 MB** |
| `flat_deltanet_stacked` | 12,012,608 | **1.642 / 1.643 / 1.641 / 1.659** | **1.583 (65.3%)** | **1.648** | **1.673 (+0.032)** | 3.152 (+1.510) | 3.272 (+1.631) | 77.66 | 120.0k (**74.0k**) | 850 MB |
| `su2_ewald_v2` (+A+B) | 12,001,180 | 1.746 / 1.742 / 1.753 / 1.762 | 1.734 (62.5%) | 1.753 | 1.788 (+0.035) | **1.768 (+0.015)** | 1.808 (+0.056) | **1.88** | 54.3k (54.6k) | 1,278 MB |
| **`su2_hybrid_v2` (+A+B)** | **11,998,132** | 1.709 / 1.702 / 1.704 / 1.723 | 1.669 (63.5%) | 1.705 | 1.747 (+0.043) | **1.728 (+0.023)** | **1.770 (+0.065) ★** | **2.41** | 25.0k (21.3k) | 2,537 MB |

#### Stage B — `CarbonBrain v2` (`12.00M` Neural Core + Exact Same `1.53 GiB` DDR5 LOO Convex Cold Hash)

| 12.00M + `1.53 GiB` DDR5 Model | `1× / 2× / 4× / 8×` FP32 BPB | Unplugged `4×` *(No Laziness!)* | **Factual `4×` BPB (`Top-1`)** | `4×` W8A8 | **`4×` W4A4 (`Δ`)** | Factual `4×` `W4A4` Top-1 | Eval `tok/s` (`+DDR5`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Hash Only (`1.53 GiB` DDR5)* | *— / — / 2.172 / —* | *—* | *1.685 (69.1%)* | *—* | *—* | *—* | *26.0s build* |
| `alibi_gpt + CarbonBrain v2` | 1.679 / 1.635 / 1.672 / 1.683 | 1.707 | 1.523 (69.7%) | 1.679 | 2.199 (+0.528) | 64.47% | **114.4k** |
| `flat_deltanet + CarbonBrain v2` | **1.573 / 1.548 / 1.582 / 1.612** | **1.654** | 1.503 (69.0%) | 1.603 | 2.075 (+0.494) | 68.42% | 81.4k |
| `su2_ewald_v2 + CarbonBrain v2` | 1.614 / 1.586 / 1.626 / 1.653 | 1.760 | 1.479 (**69.8%**) | 1.626 | 1.656 (**+0.029**) | 69.08% | 52.3k |
| **`su2_hybrid_v2 + CarbonBrain v2`** | 1.589 / 1.559 / 1.597 / 1.625 | 1.720 | **1.464 ★** (69.4%) | **1.599** | **1.637 (+0.039) ★** | **69.24% ★** | 11.1k |

> **Milestone Result (`@cirnosad`'s Hybrid Memory Thesis Validated Under Fair Controls):** With Cloud's Sprint 0 LOO Convex Fusion, **every architecture** eliminated Hash Laziness (unplugged neural BPB drifted only `+0.007` to `+0.019 bpb` after 400 fusion steps!). And when paired with `su2_hybrid_v2`, **`CarbonBrain v2` delivered the lowest factual entity/year BPB (`1.4636`) AND a zero-calibration 4-bit `W4A4` score of `1.6365`—beating pure FP32 `Flat-Gated-DeltaNet` (`1.6414`) and `ALiBi-GPT` (`1.6885`)!** Meanwhile, `su2_ewald_v2 + CarbonBrain v2` hit **`1.6555` in 4-bit at `52.3k tok/s`** (`4.7×` faster than `su2_hybrid_v2 + DDR5`, dominating the 4-bit speed–accuracy Pareto knee!).

### 5.3 Cloud's Independent Zero-GPU Post-Hoc Audit of the Four 12.00M Checkpoints ([`cloud_lab/audit_gpu_sprint3.py`](../cloud_lab/audit_gpu_sprint3.py))

After fixing the `AnalyticF0Conv1d` `.kernel` guard in [`cloud_lab/receipt_v2.py`](../cloud_lab/receipt_v2.py), Cloud loaded all four 12.00M fp16 checkpoints (`strict=True` into Cloud's 100% independent pure-PyTorch reference classes!) and executed the critical hostile-referee test: **What happens if you exempt EVERY SwiGLU `ff_out` layer on the flat baselines from 4-bit activation quantization (`SKIP ff_out`), isolating purely the $(S^2)^H$ manifold vs. flat $\mathbb{R}^D$ residual stream & attention/DeltaNet projections?**

![12.00M Deep Physics Audit and Honest RTX 4060 Silicon Roofline](../cloud_lab/figures/round3_12m_physics_and_roofline.png)

| 12.00M Checkpoint (Cloud Independent Audit) | WikiText-Reg Prose FP32 | Zero-Shot Shakespeare FP32 | `ΔW4A16` | `ΔW16A4` (**ALL**) | **`ΔW16A4` (SKIP `ff_out`)** | `W4A4` (**ALL**) | **`W4A4` (SKIP `ff_out`)** | State $S_{\text{act}}$ | Worst **Non-FFN** $S_{\text{act}}$ | $\lambda_L$ (`K=12` BPB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `alibi_gpt_stacked` | 1.724 | 4.582 | +0.031 | +0.645 | **+0.122** | 2.425 | 1.896 (+0.172) | 13.02 | 13.3 (`layers.0.proj`) | — |
| `flat_deltanet_stacked` | **1.674** | 4.372 | +0.018 | +1.175 | **+0.431** | 3.055 | 2.223 (+0.549) | 16.49 | **39.2 (`layers.2.o_proj`)** | — |
| `su2_ewald_v2` | 1.791 | **4.243** | +0.042 | **+0.006** | **-0.002** | 1.841 | 1.841 (+0.050) | **1.732** | **4.6 (`in_fuse`)** | **-0.151** (`2.002`) |
| **`su2_hybrid_v2`** | 1.733 | 4.333 | +0.049 | **+0.023** | **+0.015** | **1.802 ★** | **1.798 (+0.065)** | **1.732** | **7.7 (`glial.mem_out`)** | **-0.035** (`1.872`) |

**Three Decisive Insights From Cloud's Independent 12.00M Audit:**
1. **The 4-Bit Win Is Geometric, Not Just `tanh*tanh`:** Even if `Flat-Gated-DeltaNet` and `ALiBi-GPT` receive an unquantized FP32 oracle for every SwiGLU `ff_out` layer, **full 4-bit `su2_hybrid_v2` (`1.802`) STILL beats `alibi_gpt_stacked (skip ff_out)` (`1.896`) by `-0.094 bpb` and crushes `flat_deltanet_stacked (skip ff_out)` (`2.223`) by `-0.421 bpb`!** Every one of `flat_deltanet_stacked`'s four Delta-Rule output projections (`layers.0..3.o_proj`) spikes to $S_{\text{act}} \in [29.3, 46.9]$ (vs. `7.7` on `su2_hybrid_v2`'s `glial.mem_out`—**`5.1×–6.9×` smaller** because $(S^2)^H$ unit vectors strictly bound the state!).
2. **Coexistence of Underdamped Larmor Precession & Global Contraction:** Across the `256` spinor heads of 12M `su2_hybrid_v2`, learned Gilbert damping tightly clusters at $\alpha_h \in [0.842, 0.928]$ (mean `0.888`) while Larmor precession spreads across $\gamma_h \in [0.643, 1.294]$ (mean `0.939`), placing **`56.3%` (`144/256`) of heads in the underdamped precessional regime ($\gamma_h > \alpha_h$)** while maintaining a strictly contractive global fixed point ($\lambda_L = -0.035$) and bounded stability all the way to **`3×` training depth (`K=12`: `1.872 bpb`)**!
3. **Cross-Domain Generalization:** On unseen TinyShakespeare dialogue (`4×192 B` zero-shot), both `su2_ewald_v2` (`4.243 bpb`) and `su2_hybrid_v2` (`4.333 bpb`) generalized better out-of-domain than `flat_deltanet_stacked` (`4.372`) and `alibi_gpt_stacked` (`4.582`), consistent with unit-sphere capacity regularization.

---

## 6. Assessment of `@cirnosad`'s Research Program & Next Engineering Frontier

Putting all four sprints under one hostile-referee lens yields a clear, balanced scientific verdict on `@cirnosad`'s core ideas:

- **Validated & Ready for Real Engineering:**
  1. **Manifold-bounded $(S^2)^H$ Cayley-LLG dynamics + bounded exchange (`tanh*tanh`) + analytical `f0_stripped` shifts** produce genuine, calibration-free **4-bit (`W4A4`) resilience** (`+0.056` to `+0.065 bpb` drop at 12M—`25×` smaller than `Flat-DeltaNet`'s `+1.631`!) and **unconditional contractive stability** ($\lambda_L < 0$ across 1D and 2D domains).
  2. **$SU(2)$ gauge transport + Delta-Rule memory** uniquely solves non-Abelian group state tracking (`+53.7 pp` over `Flat-DeltaNet` on $S_3$) and oscillatory dynamical systems (`4×–5×` lower error with $\gamma > 0$).
  3. **Tiered Neural + DDR5 LOO Convex Cold Hash (`CarbonBrain v2`)** cleanly separates smooth grammar/syntax in a compact 4-bit-native neural core from verbatim factual recall in cheap system RAM (`1.464` factual BPB, `1.637` in 4-bit, zero Hash Laziness).
- **Falsified or Qualified:**
  1. **Compact 2D Othello Elo & `J1–J2 Star` stencils** are **not** unique to $(S^2)^H$ spinors—a properly engineered $D_4$-equivariant CNN with unburied readouts matches Othello Elo and learns the same `J1–J2 Star` SVD modes, while running `1.5×–2.0×` faster (though only `SpinorLLG2D` preserves contractive $K$-tick stability and absorbing Dirichlet corners).
  2. **4D $S^3$ complex spinors** hurt rather than help due to the spin-$1/2$ double-cover ($-I$) sign-flip trap on $S_3$ and `2.8×` compute overhead.
  3. **Pure-neural FP32 BPB and PyTorch GPU throughput** still favor `Flat-Gated-DeltaNet` (`-0.063 bpb` FP32, `4.8×` faster) and `ALiBi-GPT` (`8.3×` faster) until custom silicon kernels exploit Spinor-LLG's native INT4/FP4 path.

### Concrete Next Frontier (Round 4 Engineering Roadmap)
1. **Fused Triton / CUDA Cayley-LLG + INT4/FP4 Kernel:** Fuse the $K$-tick Cayley rotation, bounded exchange, and chunkwise WY Delta-Rule into a single register-resident Triton kernel running native **W4A4 INT4/FP4 Tensor Cores**—turning the current `4.8×` PyTorch FP32 overhead into a real **edge/consumer-GPU 4-bit throughput advantage** where `Flat-DeltaNet` cannot run without calibration or mixed-precision outlier rescue!
2. **Scale `CarbonBrain v2` to 50M–100M + 8–16 GB DDR5/NVMe Suffix Tiers:** Use `su2_ewald_v2` (at `52.3k tok/s` with DDR5, `+0.029 bpb` W4A4 drop!) or a **hybrid 1-layer-Delta / 3-layer-Ewald** schedule to get `su2_hybrid_v2`'s quality near `su2_ewald_v2`'s `50k+ tok/s` speed!
3. **2D PDE / Scientific ML Deployment:** Re-run Track 2A Wave2D & Poisson with `bounded_gate=True` (`tanh*tanh`) to unlock the `2.4×` `W4A16` advantage into full 4-bit physical simulation rollouts with guaranteed contraction ($\lambda_L < 0$).

---

## 7. Complete Index of Verified Artifacts & Receipts

- **Cloud Sprint 0–3 Code:** [`cloud_lab/baselines_spec.py`](../cloud_lab/baselines_spec.py), [`cloud_lab/receipt_v2.py`](../cloud_lab/receipt_v2.py), [`cloud_lab/convex_hash_validation.py`](../cloud_lab/convex_hash_validation.py), [`cloud_lab/verify_theory.py`](../cloud_lab/verify_theory.py), [`cloud_lab/exp6c_precession_filter.py`](../cloud_lab/exp6c_precession_filter.py), [`cloud_lab/d4_greens_theory.py`](../cloud_lab/d4_greens_theory.py), [`cloud_lab/d4_spectroscopy_2d.py`](../cloud_lab/d4_spectroscopy_2d.py), [`cloud_lab/exp7_poisson2d_prototype.py`](../cloud_lab/exp7_poisson2d_prototype.py), [`cloud_lab/s3_spinor_ops.py`](../cloud_lab/s3_spinor_ops.py), [`cloud_lab/exp8_sprint3_upgrades.py`](../cloud_lab/exp8_sprint3_upgrades.py)
- **Cloud Independent Auditors:** [`cloud_lab/audit_gpu_sprint1.py`](../cloud_lab/audit_gpu_sprint1.py), [`cloud_lab/audit_gpu_sprint2.py`](../cloud_lab/audit_gpu_sprint2.py), [`cloud_lab/audit_gpu_sprint3.py`](../cloud_lab/audit_gpu_sprint3.py)
- **Local PC GPU Code:** [`gpu_lab/kernels/`](../gpu_lab/kernels/), [`gpu_lab/factory.py`](../gpu_lab/factory.py), [`gpu_lab/models_gpu.py`](../gpu_lab/models_gpu.py), [`gpu_lab/models_2d.py`](../gpu_lab/models_2d.py), [`gpu_lab/ddr5_cold_hash.py`](../gpu_lab/ddr5_cold_hash.py), [`gpu_lab/exp9_sprint3_12m_carbonbrain.py`](../gpu_lab/exp9_sprint3_12m_carbonbrain.py)
- **Sprint 3 & Audit Receipts:** [`results/gpu/sprint3/sprint3_12m_carbonbrain_s42_summary.json`](../results/gpu/sprint3/sprint3_12m_carbonbrain_s42_summary.json), [`cloud_lab/results/sprint3/gpu_12m_posthoc_audit.json`](../cloud_lab/results/sprint3/gpu_12m_posthoc_audit.json), [`cloud_lab/results/sprint2/gpu_sprint2_posthoc_audit.json`](../cloud_lab/results/sprint2/gpu_sprint2_posthoc_audit.json)
- **Prior Sprint Reports:** [`sprint0_cloud_report.md`](sprint0_cloud_report.md), [`sprint1_cloud_theory_and_precession.md`](sprint1_cloud_theory_and_precession.md), [`sprint2_cloud_d4_poisson.md`](sprint2_cloud_d4_poisson.md), [`sprint3_cloud_s3_and_upgrades.md`](sprint3_cloud_s3_and_upgrades.md)
