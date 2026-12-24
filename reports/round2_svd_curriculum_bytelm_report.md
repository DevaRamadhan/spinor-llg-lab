# Round 2 Experimental Report: SVD Spectroscopy, Analytical `f0_frozen` Stripping, Stiffness Curriculum & Raw Byte-Level Language Modeling

Following our audit of the Dec 24 `@cirnosad` and `@cirnohappy` Drive archives, we executed all three follow-up investigations (**#1**, **#3**, and **#2**) in `/home/antigravity/spinor-lab/`:

1. **Experiment 3 (#1 — SVD Spectroscopy & Zero-Parameter Analytical Layer Stripping):** X-rayed all 10 trained Exp 1 checkpoints, tested zero-shot SVD compression, and replaced all learned spatial conv weights + Ewald decay rates with a **zero-parameter analytical physics layer (`f0_frozen`)** during training.
2. **Experiment 4 (#3 — "Train to Stiffness Before Crystallising" Curriculum):** Ran Cirnosad's Dec 23 controlled 4-way curriculum experiment (comparing Easy→Hard **before** vs. **after** micro-layer crystallization, Sprinkled, and Hard-only) on `Hierarchical EVAL mod 5`.
3. **Experiment 5 (#2 — Raw Byte-Level Language Modeling Showdown):** Trained strictly parameter-matched (~160K neural params, raw 256-byte vocab, zero tokenizer) models on TinyShakespeare at $T_{\text{train}}=64$ and audited $1\times \to 2\times \to 4\times$ context extrapolation, Q1.15 quantization, English byte SVD spectroscopy, and the Tier-2 Cold Hash / Tier-3 Copy Radar mechanics.

---

## Executive Scorecard

| Hypothesis / Claim Tested | Verdict | Headline Quantitative Finding |
|---|---|---|
| **#1A: Unburied Spinor-Ewald spontaneously crystallizes analytical physics propagators under SVD** | **CONFIRMED** | Every unburied `SU(2)+Ewald` model split its 5-tap stencil into exact $D_1$-parity modes: **Mode 0 (43.2% var, 100.0% even)** = 1D $J_1{-}J_2$ frustrated star; **Mode 1 (25.0% var, 97.8% even)** = 2-hop bracket bridge; **Mode 2 (19.1% var, 98.1% odd)** = $\partial_x$ derivative. Unburying shifted IR/UV branch energy from `0.51 → 0.72` and drove core spectral rank to `r/d = 0.290` (lowest of all 10 models). |
| **#1B: Stripping learned spatial/Ewald params into 0-param analytical `f0_frozen` preserves or improves performance** | **STRONGLY CONFIRMED** | Deleting all 480 conv weights + 64 Ewald decay rates (`analytic_f0_pure`, 3 mode scalars) **beat every model in Exp 1**: **`94.6%` ID** (+4.4 pp), **`84.1%` OOD nodes** (+1.3 pp), **`76.9%` at $K=16$** (+5.7 pp), **`39.7%` OOD root** (+2.3 pp), and **+21.7 pp faster** at step 300 with 541 fewer params and 24% faster runtime! |
| **#3: Crystallizing *after* seeing easy-only examples locks the wrong basin (`varA_after` vs `varA_before`)** | **CONFIRMED + REFINED** | `varA_after` crashed across every metric (`86.1%` ID, `62.8%` at $K=16$, `33.9%` OOD root) vs. `varA_before` (`90.5%` ID, `70.9%` at $K=16$, `38.5%` OOD root). **Twist:** `varC_hard_only` (4–5 op trees from step 0) beat `varA_before` (**`93.8%` ID@6 / `94.8%` ID@8 / `60.2%` D10 nodes / `39.0%` OOD root**) because 4–5 op trees already contain 1–3 op subtrees under dense AST supervision! |
| **#2A: Pure-neural `SU(2)+Hybrid` beats `Byte-GPT` (RoPE) and `SU(2)+Ewald` on raw English bytes** | **CONFIRMED** | At ~160K neural params, `Byte-GPT` blew up under $4\times$ context (`2.700 → 4.136 bpb`, `+1.436`), while pure `SU(2)+Hybrid` won at **every** length: **`2.654` (1×) / `2.662` (2×) / `2.680` (4×)** (`+0.026` drift, **-1.456 bpb** ahead of GPT at 4×, `0.000` Q1.15 loss, $S_{\text{act}} = 1.732$). |
| **#2B: English byte SVD reveals a literal analytical propagator (`S0Comp`)** | **CONFIRMED** | Both pure `SU(2)+Ewald` and `SU(2)+Hybrid` crystallized a **99.0–99.8% pure 1-step causal shift operator $\delta_{t-1}$** (`[-0.04, -0.04, +0.998, -0.04]`, 42.5–47.0% variance). |
| **#2C: Native `SU(2)+Hybrid + Cold Hash` replaces external Copy Radar in 3-Tier `CarbonBrain`** | **CONFIRMED + MECHANISM FOUND** | `SU(2)+Hybrid + Cold Hash` (zero external Copy Radar) beat 3-Tier `CarbonBrain` at $4\times$ context (**`2.472` vs. `2.486 bpb`**). Diagnostic discovery: 100%-on train hash causes neural core laziness (`rho: 0.088 → 0.014`); **80% hash dropout** restores unburied dynamics (`rho = 0.069`, 99.6% pure $\delta_{t-1}$ SVD mode), showing hash fusion needs residual or convex-mixture calibration. |

---

## 1. Experiment 3 (#1): SVD Spectroscopy & Zero-Param Analytical `f0_frozen`

Using [exp3_svd_spectroscopy.py](file:///home/antigravity/spinor-lab/exp3_svd_spectroscopy.py) on all 10 saved Exp 1 checkpoints and [exp3_analytic_and_curriculum.py](file:///home/antigravity/spinor-lab/exp3_analytic_and_curriculum.py) (`AnalyticStrippedEwaldField`), we audited the internal spectra of every architecture.

![Experiment 3: SVD X-Ray, Zero-Shot Compression, and Zero-Param Analytical f0_frozen](/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/e3230e2c-3fe8-4931-883b-b2be8f19c47d/exp3_svd_and_analytic.png)

### Key Spectroscopy Findings Across All 10 Exp 1 Checkpoints

| Model | Core Rank $r_{\text{eff}}/d$ | Stencil Mode 0 Parity (% Even) | Stencil Mode 0 Vector `[t-2, t-1, t, t+1, t+2]` | Mean Ewald $\bar{\ell}$ | IR / UV Ratio |
|---|---:|---:|---|---:|---:|
| `Looped-TF` / `+FixPt` | `0.426` / `0.472` | — | *(no spatial stencil)* | — | — |
| `SU(2)-Local` ($\ell \to 0$) | `0.505` | `11%` (asymmetric) | `[+0.41, +0.77, +0.03, -0.31, -0.37]` | — | — |
| `SU(2)-Buried MLP` (40% MLP) | `0.325` | `100%` | `[-0.22, +0.71, -0.04, +0.64, -0.19]` | `32.7` | `0.51` (UV-stuck) |
| `SU(2)-Muon` | `0.617` (inflated) | `99%` | `[-0.12, +0.75, -0.09, +0.63, -0.14]` | `44.1` | `0.83` |
| `SU(2)-SympLLG + Ewald` | `0.335` | `100%` | `[-0.18, +0.64, -0.07, +0.72, -0.18]` | `37.5` | `0.71` |
| `SU(2)-Gated LLG + Ewald` | `0.323` | `100%` | `[-0.18, +0.67, -0.08, +0.66, -0.28]` | `35.4` | `0.72` |
| **`SU(2)-Overdamped + Ewald`** | **`0.290` (lowest!)** | **`100%`** | **`[-0.27, +0.65, -0.08, +0.67, -0.25]`** | **`36.8`** | **`0.68`** |

- **Why Unburying Matters Mechanistically:** Removing the 40% buried readout MLP boosted the IR-to-UV branch ratio by **+33–41%** (`0.51 → 0.68–0.72`). Without the IR Ewald medium (`SU(2)-Local`), the symmetric $J_1{-}J_2$ propagator never forms (`11%` even parity).
- **Exact $D_1$-Parity Mode Separation in `SU(2)-Overdamped`:** `Mode 0` (43.2% var, 100.0% even) is a 1D $J_1{-}J_2$ frustrated star; `Mode 1` (25.0% var, 97.8% even) is a 2-hop bracket-matching bridge; `Mode 2` (19.1% var, 98.1% odd) is an antisymmetric $\partial/\partial x$ operator for non-commutative subtraction (`a - b`). Together they capture **87.3%** of stencil variance (zero-shot SVD Rank-3 keeps `87.7%` ID / `80.1%` OOD nodes).
- **Zero-Param Analytical Stripping (`analytic_f0_pure`) Wins Outright:** Replacing all 480 learned spatial conv weights + 64 learned Ewald decay rates with the fixed orthonormalized 3-mode analytical basis `f0_frozen` (just **3 scalar gains**) + frozen log-spaced continuum Green's spectrum improved **every single metric** over full learned `SU(2)-Overdamped` (**94.6% vs. 90.2%** ID, **84.1% vs. 82.8%** OOD nodes, **76.9% vs. 71.2%** at $K=16$, **39.7% vs. 37.4%** OOD root, **$R^2 = 0.735$ vs. `0.720`**) while running **24% faster**.

---

## 2. Experiment 4 (#3): "Train to Stiffness Before Crystallising" Curriculum

All variants ran on the identical `SU(2)-Overdamped + Ewald` backbone (~101.6K params, 1,200 steps, seed 42, crystallizing the micro spatial/Ewald layer onto its top-3 SVD modes at step 600 while keeping the top exchange/readout layer warm) in [exp3_analytic_and_curriculum.py](file:///home/antigravity/spinor-lab/exp3_analytic_and_curriculum.py).

![Experiment 4: Curriculum Ordering Before vs. After Crystallization](/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/e3230e2c-3fe8-4931-883b-b2be8f19c47d/exp4_stiffness_curriculum.png)

| Variant | Training Schedule (all within 1–5 ops ID) | ID @6 | ID @8 | OOD Nodes @6 | OOD Nodes @16 | OOD Root (Best $K$) | D10 Nodes @6 | $\lambda_L$ | Probe $R^2$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`varA_after`** *(Anti-pattern)* | Easy (1–2) $\to$ Cryst @600 $\to$ Hard (1–5) **AFTER** | 86.1% | 85.9% | 79.5% | 62.8% | 33.9% (@8) | 55.5% | `-0.126` | 0.667 |
| **`varB_sprinkled`** | Easy + 5-op sprinkled $\to$ Cryst @600 $\to$ Full | 89.5% | 89.8% | 81.7% | 75.2% | 35.2% (@8) | 57.5% | `-0.138` | 0.715 |
| **`Control`** *(Exp 1 baseline)* | Uniform 1–5 ops, no crystallization | 90.2% | 92.9% | 82.8% | 71.2% | 37.4% (@8) | 58.1% | `-0.183` | 0.720 |
| **`varA_before`** | Easy $\to$ Med $\to$ Hard **BEFORE** Cryst @600 | 90.5% | 91.3% | 82.7% | 70.9% | 38.5% (@8) | 58.5% | `-0.124` | 0.715 |
| **`varC_hard_only`** | Hard (4–5 ops) from step 0 $\to$ Cryst @600 | 93.8% | **94.8%** | 83.6% | 72.0% | 39.0% (@10) | **60.2%** | `-0.135` | **0.736** |
| **`analytic_f0_pure`** *(Exp 3B)* | **0-param `f0_frozen`** + Uniform 1–5 ops | **94.6%** | 93.6% | **84.1%** | **76.9%** | **39.7% (@8)** | 59.6% | `-0.134` | 0.735 |

> [!TIP]
> **Physical Takeaway:** Cirnosad's warning was dead-on—crystallizing micro propagators on easy examples *before* showing hard multi-hop trees (`varA_after`) trapped the model in a short-range UV basin (**-4.4 pp ID**, **-8.1 pp at $K=16$**). Even better, starting with hard 4–5 op trees (`varC_hard_only`) beat graduated curricula because dense AST supervision already supplies 1–3 op subtrees inside every deep tree, while analytical `f0_frozen` bypasses micro crystallization altogether!

---

## 3. Experiment 5 (#2): Raw Byte-Level TinyShakespeare LM Showdown (`CarbonBrain` vs. `SU(2)+Hybrid`)

All models were trained strictly on raw UTF-8 bytes (`vocab=256`, zero tokenizer, ~160K neural params, $T_{\text{train}}=64$, $K=4$, 400 steps on 90% of TinyShakespeare) and evaluated on the held-out 10% validation split at $1\times$ (64 B), $2\times$ (128 B), and $4\times$ (256 B) context via [exp5_byte_lm.py](file:///home/antigravity/spinor-lab/exp5_byte_lm.py).

![Experiment 5: Raw Byte-Level TinyShakespeare Showdown & English SVD Spectroscopy](/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/e3230e2c-3fe8-4931-883b-b2be8f19c47d/exp5_byte_lm_showdown.png)

| Model (~160K Neural Params) | External Tiers | 1× (64 B) BPB | 2× (128 B) BPB | 4× (256 B) BPB | Extrap. Drift ($4\times{-}1\times$) | Q1.15 $\Delta$BPB | $\lambda_L$ | $S_{\text{act}}$ | Eng. SVD Mode 0 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `Byte-GPT` (RoPE, $O(T^2)$) | None | 2.700 | 2.988 | 4.136 | `+1.436` *(blowup)* | `0.000` | `+0.059` | 5.99 | — |
| `SU(2)+Ewald` (Pure Neural) | None | 2.707 | 2.746 | 2.748 | `+0.041` | `0.000` | `-0.142` | **1.73** | `99.8%` $\delta_{t-1}$ (47.0% var) |
| **`SU(2)+Hybrid*` (Pure Neural)** | **None** | **2.654** | **2.662** | **2.680** | **`+0.026` (best)** | **`0.000`** | **`-0.087`** | **1.73** | `99.0%` $\delta_{t-1}$ (42.5% var) |
| `CarbonBrain` (3-Tier Ewald) | 1.18 MiB Hash + Copy | **2.387** | **2.361** | 2.486 | `+0.099` | `0.000` | `-0.301` | **1.73** | `96.4%` $\delta_{t-1}$ (34.7% var) |
| **`SU(2)+Hybrid* + Cold Hash`** | **1.18 MiB Hash (no Copy)** | 2.392 | **2.361** | **2.472** | **`+0.080`** | **`0.000`** | **`-0.289`** | **1.73** | `87.7%` $\delta_{t-1}$ (31.0% var) |
| `CarbonBrain` *(80% Hash Drop)* | 1.18 MiB Hash + Copy | 2.625 | 2.607 | 2.700 | `+0.075` | `0.000` | `-0.176` | **1.73** | `99.6%` $\delta_{t-1}$ (46.6% var) |

### Key Takeaways from the Byte-Level LM Showdown
1. **RoPE Blowup vs. $O(1)$ Spinor Extrapolation:** `Byte-GPT` matched `SU(2)+Ewald` at $1\times$ (64 B) and then exploded to **`4.136 bpb`** at $4\times$ context (`+1.436`), while pure `SU(2)+Hybrid` held **`2.680 bpb`** (**1.46 bpb better** than RoPE GPT, zero LayerNorm, zero RoPE, $O(1)$ state, lossless Q1.15).
2. **Native `SU(2)+Hybrid` Beats 3-Tier `CarbonBrain` Without an External Copy Radar:** Pairing our `SU(2)+Hybrid` core with only the 1.18 MiB Tier-2 Cold Hash table beat `CarbonBrain` (which additionally bolted on an external Tier-3 Copy Radar) at $4\times$ context (`2.472` vs. `2.486`).
3. **Hidden "Hash Laziness" Trap Discovered:** Turning the training-split Cold Hash table on for 100% of training steps dropped `rho_term` from `0.088 → 0.014` and flattened val BPB after step 90 (the exact analog of the Buried MLP trap!). Applying 80% hash dropout restored full unburied neural dynamics (`rho = 0.069` and the 99.6% pure $\delta_{t-1}$ English SVD mode), revealing that next-gen multi-tier spinor LMs should fuse the cold hash via a **leave-one-out / convex log-probability mixture** rather than unregularized additive training logits.

---

## 4. Reproducibility & New Lab Files

- SVD Spectroscopy & zero-shot compression surgery: [exp3_svd_spectroscopy.py](file:///home/antigravity/spinor-lab/exp3_svd_spectroscopy.py) → `results/exp3_svd/spectroscopy.json`
- Analytical `f0_frozen` & 4-way stiffness curriculum runner: [exp3_analytic_and_curriculum.py](file:///home/antigravity/spinor-lab/exp3_analytic_and_curriculum.py) → `results/exp3_4/*.json`
- Raw byte-level TinyShakespeare LM & 3-tier `CarbonBrain` showdown: [exp5_byte_lm.py](file:///home/antigravity/spinor-lab/exp5_byte_lm.py) → `results/exp5_lm/*.json`
- Round 2 figure generator: [plot_round2_results.py](file:///home/antigravity/spinor-lab/plot_round2_results.py)
