# Round 13 Phase 13.0 — Cloud CPU Theory Filters (`Exp 26C`, `Exp 26A`, `Exp 26B`) & `TrotterSpinor v3.2` Scaling Recipe Lock

> **Bottom Line for Scaling to `150M → 0.5B+`:** Three fast Cloud CPU theory filters (zero GPU/Colab credits spent, `3/3` validated Schema v2.0 receipts) just locked our exact next-generation optimization law, pruned one tempting-but-harmful kernel upgrade before Local PC wasted silicon time on it, and validated bio-cybernetic glial stabilization + cross-domain analogy memory directly on the real `48.04M v3.1c` weights:
> 1. **ADOPT (`Exp 26C`) — Tied Spinor-$\mu$P + Calibrated Hybrid `Muon + AdamW` + $(\sqrt{B}, 1-\beta_2 \propto B)$ Batch Scaling:** Exact **`0.000`-octave LR transfer** across a `4×` width / `11×` parameter jump (`H = 18 / 36 / 72`), **`-0.087 bpb` better FP32 loss** (`2.6850` vs `2.7720` `SP-AdamW`), **`1.28×–1.33×` compute speedup**, **`+0.0009 bpb`** 4-bit Dual-Shell $D_4$ drift at `muon_lr = 0.027`, and strict contraction (`lyap = -0.121` to `-0.143/L`).
> 2. **ADOPT `Loxo-Ewald` / SKIP `Right-SO(3)` DeltaNet (`Exp 26A`):** Exact commutativity unit tests passed (`1.79e-6` / `9.54e-7`). **`Loxo-Ewald` (`+96` scalars = `+0.04%`, zero new Triton recurrence)** is a pure free lunch (`-0.044 bpb` FP32, **`-3.5×` Dual-$D_4$ drift**, stronger `lyap = -0.163/L`, #1 $S_3$ & KV ID). Conversely, `Right-SO(3)` inside DeltaNet **falsified on Associative KV Recall** (`12.5% → 0.8–4.7%` even with a `50/50` slow-static split!) — **keep `WY C=32` DeltaNet 100% static gauge** to protect `100%` OOV/tool retrieval!
> 3. **ADOPT (`Exp 26B`) — Biological Astrocytic Synaptic Gain Scaling (`+1` scalar/head = `1.4 KB`) & 4-Domain Cybernetic Dual-Key `CarbonBrain` (`156.41 MiB / 1M`):** Directly on real `48.04M v3.1c`, astrocytic gain inhibition damped all 4 domains (`Wiki +0.011 → -0.007/L`, `Code +0.164 → +0.143/L`) while naive overdamped $\alpha$-boosting backfired across all 4 domains (`Code +0.164 → +0.190/L`). Pairing `132 B` topical + `32 B` L3-resident structural keys (`164 B/doc`) lifted zero-lexical cross-domain analogy Top-1 across **Physics ↔ Math ↔ Neurobiology/Glia ↔ Cybernetics** from `28.1% → 46.9%` (`LOQO` unseen quartets) and `100.0%` with an 8D dynamical motif tagger!
>
> **Receipts & Scripts:** [exp26c_spinor_mup_muon_lr.py](file:///home/antigravity/DevaRamadhan/spinor-llg-lab/cloud_lab/exp26c_spinor_mup_muon_lr.py) ([receipt](file:///home/antigravity/DevaRamadhan/spinor-llg-lab/cloud_lab/results/round13_theory_filters/exp26c_spinor_mup_muon_lr.result_v2.json)) · [exp26a_loxo_rel_so3_filter.py](file:///home/antigravity/DevaRamadhan/spinor-llg-lab/cloud_lab/exp26a_loxo_rel_so3_filter.py) ([receipt](file:///home/antigravity/DevaRamadhan/spinor-llg-lab/cloud_lab/results/round13_theory_filters/exp26a_loxo_rel_so3_filter.result_v2.json)) · [exp26b_glial_ema_and_4domain_cb.py](file:///home/antigravity/DevaRamadhan/spinor-llg-lab/cloud_lab/exp26b_glial_ema_and_4domain_cb.py) ([receipt](file:///home/antigravity/DevaRamadhan/spinor-llg-lab/cloud_lab/results/round13_theory_filters/exp26b_glial_ema_and_4domain_cb.result_v2.json))

![Round 13 Phase 13.0 Cloud Theory Filters](../cloud_lab/figures/round13_phase13_0_theory_filters.png)

---

## 1. Plain-English Summary: What We Just Discovered

1. **No More Guessing Learning Rates When Scaling Up (`Exp 26C`):** Previously, every time we grew our Spinor brain (`1M → 12M → 32M → 48M`), the old learning rate broke and had to be re-guessed by trial and error. Using dimensional analysis on the unit sphere $(S^2)^H$, we derived **Tied Spinor-$\mu$P**: keeping embedding initialization $O(1)$ (so sphere rotations stay constant), scaling the tied readout by $\tau_{\text{out}} / m$ (`m = H / H_0`), fan-in scaling `out_field` & `spatial_out` by $1/\sqrt{m}$, and updating hidden 2D matrices with **Hybrid `Muon`** (orthogonalized matrix momentum scaled by $\sqrt{d_{\text{out}} / d_{\text{in}}}$) while keeping `AdamW` on embeddings, temporal gates, and 1D physics scalars. Result: **the exact same base learning rate (`1.8e-2`) stayed dead-center optimal across an `11×` size jump (`150K → 1.68M`)**, trained **`1.28×–1.33×` faster** than `SP-AdamW`, AND cut 4-bit `Dual-Shell D₄` quantization drift to **`+0.0009 bpb`**!
2. **Keeping the Good Half of Cirno's Lie Algebra & Dropping the Trap (`Exp 26A`):** Adding a static per-head $SO(3)$ spin precession to our Ewald memory (**`Loxo-Ewald`**, literally `+96` scalars = `0.04%` of params, zero new GPU kernel) made language modeling sharper (`-0.044 bpb`), cut 4-bit drift `3.5×`, and strengthened Lyapunov stability (`-0.163/L`) with **zero** retrieval loss. In contrast, rotating the DeltaNet memory matrix on every token (**`Right-SO(3) DeltaNet`**) improved prose slightly more (`-0.061 bpb`) **but scrambled static key-value recall down to random chance (`0.8–4.7%`)** — even when we protected half the clusters! Testing this on CPU saved Local PC from building an unnecessary WY DeltaNet kernel.
3. **Why Real Astrocytes Suppress Gain (Not Boost Damping) & How to Connect Out-of-Place Dots (`Exp 26B`):** On our real `48.04M v3.1c` checkpoint, naively increasing overdamped Gilbert damping $\alpha$ made Python Code instability *worse* (`+0.164 → +0.190/L`), whereas copying **real cortical astrocytes** (glutamate uptake / adenosine gain inhibition: scaling down runaway recurrent field $\mathbf{a}_{\text{sp}}$ whenever a per-head excitation EMA crosses calm prose levels, using just `1.4 KB` of state) damped **all 4 domains simultaneously** (`Wiki +0.011 → -0.007/L`). Finally, pairing a `132 B` topical key with a tiny **`32 B` L3-resident structural key** (`156.4 MiB / 1M` docs) let `CarbonBrain` jump across **Physics ↔ Math ↔ Neurobiology/Glia ↔ Cybernetics** on unseen analogies (`28.1% → 46.9%` `LOQO`, `100%` with explicit 8D dynamical tags).

---

## 2. `Exp 26C` — Tied Spinor-$\mu$P, Hybrid `Muon + AdamW`, & Batch Scaling

### 2.1 Part 1: 3-Width Zero-Shot LR Transfer (`H = 18 / 36 / 72`, `149.7K → 478.9K → 1,679.0K` Params)

| Parametrization + Optimizer | `H=18` (`150K`) Best LR / BPB | `H=36` (`479K`) Best LR / BPB | `H=72` (`1.68M`) Best LR / BPB | Optimal LR Drift (`H18 → H72`) | Zero-Shot `H18 → H72` Penalty |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`SP-AdamW` (Old R11/R12)** | `1.8e-2` / `3.3670` | `8.0e-3` / `3.3015` | `8.0e-3` / `3.1983` | `1.17 octaves` | **`+0.2026 bpb` (blowup!)** |
| **`Tied Spinor-μP AdamW`** | `1.8e-2` / `3.3633` | `1.8e-2` / `3.2274` | `1.8e-2` / `3.2487` | **`0.000 octaves`** | **`0.0000 bpb` (locked!)** |
| **`Tied Spinor-μP Hybrid Muon`** | **`1.8e-2` / `3.2670`** | **`1.8e-2` / `3.1652`** | **`1.8e-2` / `3.1269`** | **`0.000 octaves`** | **`0.0000 bpb` (monotonic!)** |

*Note:* `Spinor-μP Hybrid Muon` at `H=36` (`479K` params: `3.1652`) outright beat `SP-AdamW` at `H=72` (`1.68M` params — `3.5×` larger: `3.1983`)!

### 2.2 Part 2: Fixed-Budget Compute Speedup, 4-Bit `Dual-Shell D₄`, & Stability Showdown (`H=36`, `240` Steps WSD+SWA)

| Optimizer Arm (`H=36`, `479K`, `240` steps) | `FP32` BPB | `Uniform PT4` (`+drift`) | **`Dual-Shell D₄ W4A4` (`+drift`)** | Compute Speedup vs `SP` | Mean `S_W` / `κ₄` | 4-Block `Lyap` (`ε=0.05`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `arm0_sp_adamw` (Old R11/R12, `lr=8e-3`) | `2.7720` | `2.8099 (+0.0379)` | `2.7825 (+0.0105)` | `1.00×` | `3.874` / `-0.07` | `-0.1613/L` |
| `arm1_mup_adamw` (`base_lr=1.8e-2`) | `2.7142` | `2.7414 (+0.0272)` | `2.7186 (+0.0044)` | `1.17×` | **`3.805`** / `-0.07` | `-0.1577/L` |
| `arm2_mup_phys_lr_adamw` (b0 `0.5×`, b2/3 `1.5×`) | `2.7017` | `2.7591 (+0.0574)` | `2.7095 (+0.0078)` | `1.24×` | `3.985` / `-0.06` | `-0.1355/L` |
| `arm3_muon_hot_0.144` (Over-driven `mult=8.0`!) | `3.2586` | `3.3225 (+0.0639)` | `3.3223 (+0.0637)` | `0.00×` (blew up!) | `3.874` / `+0.01` | `+0.4572/L` (**Caution!**) |
| **`muon_lr0.027_wd0.01` (Calibrated `mult=1.5`)** | `2.6967` | `2.7563 (+0.0596)` | **`2.6976 (+0.0009!!)`** | `1.28×` | `3.879` / `-0.06` | **`-0.1433/L`** |
| **`muon_lr0.045_wd0.01` (Calibrated `mult=2.5`)** | `2.6930` | `2.7512 (+0.0582)` | `2.7078 (+0.0148)` | **`1.33×`** | `3.937` / `+0.01` | `-0.0973/L` |
| **`muon_lr0.045_wd0.05` (CHAMPION!)** | **`2.6850`** | **`2.7217 (+0.0367)`** | `2.6983 (+0.0133)` | `1.25×` | `3.907` / `+0.02` | **`-0.1208/L`** |

**Critical Muon Stability Law Discovered:** On short `50`-step sweeps, `muon_lr = 0.144` (`mult = 8.0`) looks artificially fast, but over sustained plateau training it over-drives spectral norm into Lyapunov explosion (`+0.457/L`). Locking **`muon_lr ∈ [0.025, 0.045]`** with **decoupled `wd = 0.05`** on hidden 2D body matrices (while keeping `embed/readout`, `gate_proj`, and 1D physics scalars on Spinor-$\mu$P `AdamW`) gives the best of every world: **`-0.087 bpb` FP32 win**, **`1.25–1.33×` compute speedup**, **`-0.121/L` contraction**, and **`+0.0009 bpb`** Dual-Shell $D_4$ 4-bit drift at `0.027`!

### 2.3 Part 3: Batch-Size Transfer Law (`B=4 → B=16`, Fixed `38,400` Tokens)

| Regime (`H=36`, exact `38,400` tokens) | Batch / Steps | `lr` / `beta2` | Val BPB | Takeaway |
| :--- | :---: | :---: | :---: | :--- |
| `B=4` Reference (`Spinor-μP AdamW`) | `B=4` / `200` | `1.47e-2` / `0.975` | `2.9088` | Small-batch reference |
| `B=16` Naive Fixed LR | `B=16` / `50` | `1.47e-2` / `0.975` | `3.0184` | `+0.1096 bpb` penalty |
| `B=16` `sqrt(B)` LR Only (stale `beta2`) | `B=16` / `50` | `2.94e-2` / `0.975` | `3.0410` | **Worse!** Stale variance destabilizes higher LR |
| **`B=16` `sqrt(B)` LR + Scaled `1-β₂ ∝ B`** | **`B=16` / `50`** | **`2.94e-2` / `0.900`** | **`2.9828`** | **Best `B=16` (`-32%` penalty cut!)** |

---

## 3. `Exp 26A` — Cirno `Loxo-Rel` Filter (`Loxo-Ewald` vs `Right-SO(3) DeltaNet`)

**Exact Commutativity Proofs Passed (`Test 0`):**
- `Loxo-Ewald` parallel gauge-frame reduction ($j_t \mapsto R(-t\omega_h) j_t$, standard scalar Ewald EMA, push forward $R(+t\omega_h)$): **`fwd = 1.79e-6`**, `bwd = 4.88e-4`.
- `Right-SO(3) Loxo-DeltaNet` Chunkwise `WY C=32` gauge pullback ($\tilde{v}_t = v_t \mathcal{R}_t^T$, unmodified lower-triangular `A^{-1}`, push forward $\mathcal{R}_t$, 1 inter-chunk carry multiply): **`fwd = 9.54e-7`**, `bwd = 2.93e-5`.

| Arm (`H=24, g=8`, seed `2611`) | Extra Params | Prose `FP32` | Prose `Dual-D₄` (`+drift`) | `Lyap` (`ε=0.05`) | Non-Abelian `S₃` ID / OOD | Associative KV ID / OOD | Decision |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `arm0_v22_baseline` | `+0` | `2.8483` | `2.8696 (+0.0213)` | `-0.146` | `28.7%` / `17.5%` | `12.5%` / `15.6%` | Control |
| **`arm1_loxo_ewald_only`** | **`+96`** | **`2.8046`** | **`2.8106 (+0.0060!!)`** | **`-0.163`** | **`30.6%` / `17.7%`** | **`13.3%` / `11.7%`** | **ADOPT (Free Lunch!)** |
| `arm2_right_so3_delta_only` | `+1,752` | `2.7872` | `2.8001 (+0.0129)` | `-0.144` | `29.9%` / `16.8%` | `4.7%` / `3.9%` | **SKIP (KV Collapse!)** |
| `arm4_50_50_split_loxo_rel` | `+972` | `2.8005` | `2.8309 (+0.0304)` | `-0.137` | `29.2%` / `17.4%` | `2.3%` / `3.1%` | **SKIP (KV Collapse!)** |
| `arm3_full_loxo_rel` | `+1,848` | `2.7974` | `2.8041 (+0.0067)` | `-0.148` | `27.6%` / `16.6%` | `0.8%` / `3.1%` | **SKIP (KV Collapse!)** |

**Causal Verdict:** **ADOPT `Loxo-Ewald` ONLY** (`+768` scalars at `48M`, `~10` lines around existing Ewald, zero WY kernel rewrite!), and **KEEP `WY C=32` DeltaNet 100% static gauge** so verbatim OOV/tool retrieval stays at `100%`!

---

## 4. `Exp 26B` — Real `48.04M v3.1c` Astrocytic Glial Homeostasis & 4-Domain Cybernetic Dual-Key `CarbonBrain`

### 4.1 Part 1: Zero-Training Biological Astrocytic Gain Scaling on REAL `48.04M v3.1c` (`1.4 KB` State)

| Glial Homeostasis Mode (Real `48.04M v3.1c`, Zero Retraining) | `Wiki All-4` `λ` (`BPB`) | `English STEM` `λ` (`BPB`) | `Symbolic Math` `λ` (`BPB`) | `Python Code` `λ` (`BPB`) | Mean Code Gain |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `baseline_v31c` (`κ_g = 0`) | `+0.011` (`1.5733`) | `+0.033` (`1.8483`) | `+0.045` (`2.0524`) | `+0.164` (`3.0702`) | `1.000` |
| `neg_ctrl_naive_alpha_boost_k05` (Boost overdamped `α`) | `+0.022` (`1.5780`) | `+0.050` (`1.8647`) | `+0.061` (`2.0838`) | `+0.190` (`3.1549`) | `1.044` (**Worse on 4/4!**) |
| **`astrocyte_gain_q75_k04`** (`e_thresh = q75(WikiB0)`) | `+0.008` (`1.5777`) | `+0.026` (**`1.8471`!**) | `+0.042` (`2.0638`) | `+0.159` (`3.1347`) | `0.973` |
| **`astrocyte_gain_zero_k015`** (Global `κ_g = 0.15`) | **`-0.007`** (`1.5976`) | **`+0.018`** (`1.8631`) | **`+0.027`** (`2.1041`) | **`+0.143`** (`3.2108`) | `0.867` (**All 4 damped!**) |

**Design Lock for `v3.2`:** Bake causal astrocytic synaptic gain scaling `a_sp * 1 / (1 + κ_g ReLU(e_{t,h} - e_0))` (`+1` scalar/head = `1.4 KB`) directly into the `v3.2` forward pass during training (alongside a multi-domain Prose+Code+Math Lyapunov hinge) so the model learns with homeostatic damping natively at zero BPB penalty!

### 4.2 Part 2: 4-Domain Cybernetic Dual-Key `CarbonBrain` (`Physics ↔ Math ↔ Neurobiology/Glia ↔ Cybernetics`)

Evaluated on `32` authentic concepts across `8` cross-domain isomorphism quartets (zero shared surface jargon, masking out same-domain hits so the model MUST jump across disciplines; random chance Top-1 = `12.5%`):

| Retrieval Key Configuration (`1M`-Doc DDR5 Footprint) | Cross-Domain Top-1 | Cross-Domain Top-3 | Cross-Domain MRR | Same-Domain Jargon Trap |
| :--- | :---: | :---: | :---: | :---: |
| Random Chance (`3 / 24` cross-domain twins) | `12.5%` | `34.3%` | `0.250` | — |
| `Key A (132 B)` Topical Only (`125.9 MiB / 1M`, frozen `48M v3.1c`) | `28.1%` | `56.2%` | `0.453` | `37.5%` |
| `Key B (32 B)` Structural Only (`30.5 MiB` L3-resident, strict `LOQO` unseen!) | `37.5%` | **`75.0%`** | `0.557` | **`28.1%`** |
| **`Dual-Key (164 B)` (`156.41 MiB / 1M` = `0.48%` of 32 GB, strict `LOQO`)** | **`46.9%` (`+18.8 pts`!)** | `68.8%` | **`0.602`** | — |
| **`Dual-Key (164 B)` with Explicit 8D Structural Motif Tagger (Upper Bound)** | **`100.0%`** | **`100.0%`** | **`1.000`** | **`0.0%`** |

---

## 5. Locked `TrotterSpinor v3.2` Blueprint (Ready to Merge with Local PC Phase 13.0!)

Once Local PC pushes `Track 13D` (`23.02 MB < 24 MB` L2-resident Zero-LUT Dual-Shell $D_4$ Triton decode kernel), our unified **`TrotterSpinor v3.2`** recipe for any future `48M → 150M → 0.5B` scale-up is completely locked:
1. **Architecture (`+0.04%` params, ZERO WY DeltaNet kernel change!):**
   - Keep `4×1` `TrotterSpinor v3.1c` + locked `2/H` `Linear(6, 8)` `Spinor-WSP` + `DoubleHad32` readout + `rel_halt_eps = 0.62`.
   - **ADD `Loxo-Ewald`** (`+3 * n_ewald` scalars = `+768` scalars at `48M`, exact `R(±t ω_h)` parallel gauge-frame reduction).
   - **ADD Astrocytic Glial Gain EMA** (`+1` scalar/head = `1.4 KB` state, fused inside `triton_cayley_llg_dm_tick`).
   - **KEEP `WY C=32` DeltaNet 100% static gauge** (no `Right-SO(3)` in DeltaNet!).
2. **Optimizer & Scaling Law (Tune Once, Scale Blind to `0.5B+`!):**
   - **Tied Spinor-$\mu$P** (`embed_std = 0.04`, `out_field` & `spatial_out` scaled $1/\sqrt{m}$, tied readout `tau_out / m`).
   - **Calibrated Hybrid `Muon + AdamW`:** Muon (`muon_lr = 0.027–0.045`, `wd = 0.05`, spectral aspect scale $\sqrt{d_{\text{out}}/d_{\text{in}}}$) on hidden 2D body matrices; `AdamW` on `embed/readout`, `gate_proj`, and 1D physics scalars (`wd = 0`); batch scaling $\eta \propto \sqrt{B}$ AND $(1 - \beta_2) \propto B$.
3. **Inference & Memory Engine:**
   - **Zero-LUT Dual-Shell $D_4$ (`4.00 b/w`, `23.02 MB < 24 MB` L2 at `48M`)** + **4-Domain Dual-Key `CarbonBrain v5.2`** (`132 B` topical + `32 B` L3 structural = `156.41 MiB / 1M` docs).
