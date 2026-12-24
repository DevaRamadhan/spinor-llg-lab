# Track 1 Experimental Audit & Physics Upgrades: $SU(2)$ Spinor-LLG + Glial Architectures

This report presents a from-scratch implementation, hostile-reviewer ablation audit, and architectural upgrade study of the physics-inspired $SU(2)$ Spinor-LLG + Glial medium framework reverse-engineered from `@cirnosad` (Korobochka)'s public artifacts, paired with **20 controlled training runs** across three algorithmic benchmarks:

1. **Experiment 1 (`Hierarchical EVAL mod 5`, 10 models, ~101K params / ~198 KB Q1.15 parity):** Replicating and stress-testing Korobochka's `Exp 01c` against a fair modern Pre-RMSNorm + RoPE + SwiGLU `Looped-TF`, isolating every physical component (fixed-point contraction, non-local Ewald coupling, 0% buried readout MLP, gyroscopic precession $\gamma$ vs. overdamped $\gamma=0$, Muon vs. AdamW, and our zero-parameter Torque-Gated Adaptive LLG).
2. **Experiment 2A (`Non-Abelian S₃ Word Problem`, 5 causal models, ~45K params / ~88 KB parity, $1\times \to 2\times \to 4\times$ length extrapolation):** Exposing the algebraic wall of Abelian scalar-decay Ewald Green's functions and testing **Upgrade #1 (Non-Abelian $SU(2)$ Quaternion Wilson-Line Gauge Holonomy)** and **Upgrade #3 (`SU(2)+Hybrid`)**.
3. **Experiment 2B (`Long-Range 4-Query MQAR`, 5 causal models, ~45K params / ~88 KB parity, $1\times \to 2\times \to 4\times$ unseen distractor gaps):** Exposing the content-blindness wall of linear Ewald fields and testing **Upgrade #2 (Dipole-First Spinor Polarizability Tensor Medium with Delta-Rule Screening)** and **Upgrade #3 (`SU(2)+Hybrid`)**.

---

## Executive Scorecard: Hostile-Reviewer Verdict

> [!IMPORTANT]
> **Headline Result:** Korobochka's core $S^2$ geometric/attractor mechanisms genuinely work—delivering a **+42.6 pp** ID accuracy jump and **+36.3 pp** OOD all-node jump over a parameter-matched `Looped-TF` on `Hierarchical EVAL mod 5`, with mathematically bounded activations ($S_{\text{act}} = 1.732 \le \sqrt{3}$), zero LayerNorm/RoPE, contracting Lyapunov stability ($\lambda_L = -0.183$), and lossless Q1.15 quantization. However, two claims needed revision or failed under stress: (1) on static tree relaxation, pure overdamped Gilbert flow ($\gamma = 0$) beat fixed Larmor precession at convergence (`90.2%` vs. `87.7%`), and (2) his Abelian Ewald medium hit hard algebraic walls on non-Abelian state tracking ($S_3$: `24.7%` at $4\times$) and content-addressed recall (`MQAR`: `34.7%` at $4\times$). Our unified **`SU(2)+Hybrid`** upgrade (Non-Abelian $SU(2)$ Wilson-Line Gauge + Dipole Delta Polarizability, ~44K params, $O(1)$ state per token) shattered **both** walls simultaneously: **`91.7%`** on $4\times$ $S_3$ (**+67.0 pp** over Ewald) and **`99.95%`** on $4\times$ MQAR (**+65.3 pp** over Ewald and **+18.6 pp** over full $O(T^2)$ `Looped-TF`).

| Claim / Hypothesis Audited | Verdict | Verified Quantitative Evidence |
|---|---|---|
| **Compact $(S^2)^H$ manifold eliminates activation outliers & LayerNorm** | **CONFIRMED** | Every `SU(2)` variant held $\|\mathbf{s}\|_2 = 1$ to `< 8.3e-7`, bounding $S_{\text{act}} = 1.732 = \sqrt{3}$ (vs. `6.93–10.53` in `Looped-TF`) with `0.00%` Q1.15 and `-0.10%` to `+0.80%` W8A8 drop. |
| **Fixed-point torque loss ($\rho_{\text{term}}$) creates contracting attractors** | **CONFIRMED** | Dropping $\lambda_{\text{fp}}$ weakened contraction `4.2x` ($\lambda_L: -0.152 \to -0.036$, kick recovery `48.8% -> 18.2%`). Adding Euclidean fixed-point loss to `Looped-TF+FixPt` boosted ID (`47.6% -> 68.0%`) but **failed to contract** ($\lambda_L = +0.009$, kick `-3.5%`, $S_{\text{act}} = 10.53$). |
| **0% buried readout MLP ("Unburying") prevents lazy dynamics** | **CONFIRMED** | Routing ~40% of params into a 2-layer GELU readout MLP (`su2_sympllg_buried`) crashed ID by **-29.1 pp** (`87.7% -> 58.6%`), OOD all-node by **-15.3 pp**, and linear probe $R^2$ (`0.683 -> 0.403`). |
| **Non-local Ewald glial field beats purely local stencil ($\ell \to 0$)** | **CONFIRMED** | `Ewald` outperformed `Local` ($\ell \to 0$) by **+17.9 to +20.4 pp** ID and **+5.5 to +8.1 pp** OOD all-node. |
| **Larmor precession ($\gamma > 0$) beats Overdamped ($\gamma = 0$) (`@AUser0P` critique)** | **NUANCED / REFINED** | Precession accelerated early saddle escape (step 300 OOD-node: `53.2%` vs. `39.4%`), and our zero-param **Torque-Gated LLG** beat fixed `SympLLG` across all OOD metrics (`80.8%` vs. `80.2%`, $K=16$: `66.2%` vs. `62.9%`). Yet pure **`Overdamped` ($\gamma = 0$)** still won at convergence on static tree eval (`90.2%` ID, `82.8%` OOD-node, $\lambda_L = -0.183$). |
| **Muon polar orthogonalization beats AdamW** | **MIXED** | Muon sped up early training (step 300 ID: `49.3%` vs. `43.6%`) and matched AdamW at step 1,200 (`87.1%` vs. `87.7%`), but weakened contraction ($\lambda_L = -0.049$ vs. `-0.152`, $K=16$ OOD `55.0%` vs. `62.9%`) because orthogonal weight spectra resist contractive damping. |
| **Abelian Ewald handles non-Abelian state tracking ($S_3$)** | **FALSIFIED → SOLVED** | Abelian `SU(2)+Ewald` failed at $4\times$ $S_3$ (`24.7%` all, `15.6%` last = random). **Upgrade #1 (`SU(2)+Gauge`)** hit **`84.6%`** and **Upgrade #3 (`SU(2)+Hybrid`)** hit **`91.7%`** (`70.1%` last token). |
| **Abelian Ewald handles content-addressed associative recall (MQAR)** | **FALSIFIED → SOLVED** | Abelian `SU(2)+Ewald` hit a content-blind wall (`41.6%` ID / `34.7%` $4\times$). **Upgrade #2 (`SU(2)+Delta`)** hit **`99.56%`** $4\times$, and **Upgrade #3 (`SU(2)+Hybrid`)** hit **`99.95%`** $4\times$ (beating $O(T^2)$ `Looped-TF` at `81.4%`). |

---

## 1. Architecture & Implementation Summary

All architectures, benchmarks, optimizers, and physics diagnostics live in `/home/antigravity/spinor-lab/`:

- **Spinor Geometry & Cayley-Midpoint Integrator** ([models.py](file:///home/antigravity/spinor-lab/models.py)):
  - State space is $H$ unit spinors $\mathbf{s}_{t,h} \in S^2 \subset \mathbb{R}^3$ per token, evolved via [`SpinorLLGModel`](file:///home/antigravity/spinor-lab/models.py#L486) with zero LayerNorm/RMSNorm and zero positional embeddings (RoPE).
  - Effective field $\mathbf{H}_{\text{eff}}(\mathbf{s}; \mathbf{A}, \mathbf{h}_{\text{ext}})$ is bounded via smooth $SO(3)$-equivariant saturation [`bound_field_so3`](file:///home/antigravity/spinor-lab/models.py#L36) ($\|\mathbf{H}_{\text{eff}}\| \le H_{\max} = 4.0$).
  - Each recurrent tick integrates the Landau–Lifshitz–Gilbert ODE via [`llg_angular_velocity`](file:///home/antigravity/spinor-lab/models.py#L66) and the exact rational $SO(3)$ Cayley map [`cayley_rotate_s2`](file:///home/antigravity/spinor-lab/models.py#L50), preserving $\|\mathbf{s}\|_2 = 1$ to float32 machine precision (`< 8.3e-7`) across arbitrary tick counts $K$:
    $$\frac{d\mathbf{s}}{dt} = \big(\gamma \mathbf{H}_{\text{eff}} + \alpha (\mathbf{s} \times \mathbf{H}_{\text{eff}})\big) \times \mathbf{s}$$
  - Terminal fixed-point contraction loss minimizes $\rho_{\text{term}} = \mathbb{E}\big[\|\mathbf{s}^{(K)} \times \mathbf{H}_{\text{eff}}^{(K)}\|_2^2\big]$, ramped smoothly after 15% of training to avoid initial Zeeman pinning.
- **Four Glial Medium Operators + Torque-Gated Dynamics:**
  1. **Korobochka Baseline — [`EwaldGlialField`](file:///home/antigravity/spinor-lab/models.py#L92):** Depthwise short-range stencil + multi-scale exponential Green's function $G_h(\Delta t) = e^{-\lambda_h \Delta t}$ over input-gated currents.
  2. **Upgrade #1 — [`NonAbelianGaugeGlialField`](file:///home/antigravity/spinor-lab/models.py#L197):** Lifts scalar Abelian decay to a native $SU(2)$ unit-quaternion parallel transport connection $a_t = d_t (q_t a_{t-1} q_t^*) + (1-d_t) j_t$ with a learnable vacuum spinor $a_{\text{vac}} \in (S^2)^H$ for lossless Wilson-line holonomy, computed via an exact $O(\log T)$-depth associative prefix scan (`< 5e-7` error vs. sequential recurrence).
  3. **Upgrade #2 — [`DeltaPolarizabilityGlialField`](file:///home/antigravity/spinor-lab/models.py#L376):** Dipole-first causal stencil ($\mathbf{d}_t = \mathbf{s}_t + \text{conv}_{\text{short}}(\mathbf{s})_t$, binding adjacent $(K_i, V_i)$ pairs before writing) feeding unit-sphere normalized keys $\mathbf{k}_t \in S^{d_k-1}$ and spinor values $\mathbf{v}_t \in S^2$ into a contractive Delta-Rule polarizability tensor $\mathcal{M}_t \in \mathbb{R}^{H_m \times d_k \times 3}$:
     $$\mathcal{M}_t = \gamma_t \mathcal{M}_{t-1} + \beta_t \mathbf{k}_t (\mathbf{v}_t - \mathcal{M}_{t-1}^\top \mathbf{k}_t)^\top, \qquad \mathbf{h}^{\text{assoc}}_t = \mathcal{M}_t^\top \mathbf{q}_t$$
  4. **Upgrade #3 — `SU(2)+Hybrid` (`glial_type="hybrid"`):** Combines `NonAbelianGaugeGlialField` and `DeltaPolarizabilityGlialField` in parallel inside the same ~45K parameter budget.
  5. **Upgrade #4 — Torque-Gated Adaptive LLG (`torque_gated=True` in [`llg_angular_velocity`](file:///home/antigravity/spinor-lab/models.py#L66)):** Zero-parameter modulation $\gamma_{\text{eff}} = \gamma_0 \tanh(2\|\mathbf{s} \times \mathbf{H}_{\text{eff}}\|_2)$ that retains full Larmor precession far from equilibrium while eliminating linear orbital swirl ($O(\|\delta\mathbf{s}\|^2)$) near attractors.
- **Fair Baseline & Diagnostics:** [`LoopedTransformerModel`](file:///home/antigravity/spinor-lab/models.py#L734) (Pre-[`RMSNorm`](file:///home/antigravity/spinor-lab/models.py#L710) + [`apply_rope`](file:///home/antigravity/spinor-lab/models.py#L721) + SwiGLU + input injection), [`MuonHybridOptimizer`](file:///home/antigravity/spinor-lab/optimizers.py#L33) (5-step Newton–Schulz polar orthogonalization), and full physics/quantization probes in [diagnostics.py](file:///home/antigravity/spinor-lab/diagnostics.py).

---

## 2. Experiment 1: `Hierarchical EVAL mod 5` Replication & Ablations (~101K Parity)

All 10 models were trained on [`HierarchicalEvalDataset`](file:///home/antigravity/spinor-lab/benchmarks.py#L99) (fully-parenthesized mod-5 expressions with `+`, `-`, `*`; 50,000 ID trees of 1–5 ops, `max_len=24`, dense AST operator supervision, 1,200 steps, batch 64, $K=6$) via [run_exp1_eval.py](file:///home/antigravity/spinor-lab/run_exp1_eval.py), and evaluated on ID roots (1–5 ops), OOD trees (7–10 ops, `max_len=48`), and Depth-10 trees (exact depth 9–10, `max_len=48`) across $K \in \{4, 6, 8, 10, 12, 16\}$.

![Experiment 1: Hierarchical EVAL mod 5 Accuracy and K-Tick Depth Extrapolation](/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/e3230e2c-3fe8-4931-883b-b2be8f19c47d/exp1_eval_mod5.png)

![Experiment 1: Dynamical Stability, Activation Outliers, and Top-Manifold Linear Probe R-Squared](/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/e3230e2c-3fe8-4931-883b-b2be8f19c47d/exp1_physics_audit.png)

### Master Table — Experiment 1 (Strict ~101K Param / ~198 KB Q1.15 Parity)

| Model | Params (Q1.15) | ID @6 | ID @8 | OOD Nodes @6 | OOD Nodes @16 | OOD Root (best $K$) | D10 Nodes @6 | $\lambda_L$ | Kick Rec. | $S_{\text{act}}$ | Probe $R^2$ | $\Delta$Q1.15 | $\Delta$W8A8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Looped-TF` (RoPE) | 100,998 (197.3 KB) | 47.6% | 48.0% | 46.5% | 45.4% | 28.3% (@6) | 38.1% | `+0.007` | -3.2% | 6.93 | 0.241 | +0.00% | -0.30% |
| `Looped-TF + FixPt` | 100,998 (197.3 KB) | 68.0% | 68.9% | 56.7% | 50.4% | 27.9% (@6) | 44.0% | `+0.009` | -3.5% | 10.53 | 0.341 | +0.00% | -0.30% |
| `SU(2)-Local` ($\ell \to 0$) | 101,686 (198.6 KB) | 69.8% | 72.6% | 74.7% | 65.4% | 30.6% (@12) | 51.7% | `-0.164` | +51.5% | **1.73** | 0.637 | +0.00% | +0.80% |
| `SU(2)-LLG Buried MLP` | 98,406 (192.2 KB) | 58.6% | 51.2% | 64.9% | 38.8% | 30.8% (@6) | 46.5% | `-0.239` | +64.6% | **1.73** | 0.403 | +0.00% | +0.20% |
| `SU(2)-LLG No FixPt` | 101,634 (198.5 KB) | 83.1% | 81.8% | 78.5% | 61.6% | 31.0% (@8) | 54.9% | `-0.036` | +18.2% | **1.73** | 0.669 | +0.00% | +0.20% |
| `SU(2)-LLG + SU(2)Gauge` | 101,974 (199.2 KB) | 73.1% | 72.0% | 76.2% | 44.8% | 29.4% (@6) | 53.5% | `-0.120` | +38.7% | **1.73** | 0.654 | +0.00% | +0.10% |
| `SU(2)-LLG + Muon` | 101,634 (198.5 KB) | 87.1% | 84.9% | 80.4% | 55.0% | 33.1% (@6) | 55.8% | `-0.049` | +20.5% | **1.73** | 0.677 | +0.00% | -0.10% |
| `SU(2)-LLG + Ewald` | 101,634 (198.5 KB) | 87.7% | 86.8% | 80.2% | 62.9% | 34.5% (@8) | 55.9% | `-0.152` | +48.8% | **1.73** | 0.683 | +0.00% | -0.10% |
| **`SU(2)-Gated* LLG + Ewald`** | 101,634 (198.5 KB) | 87.7% | 88.6% | 80.8% | 66.2% | 35.2% (@8) | 56.7% | `-0.151` | +48.7% | **1.73** | 0.690 | +0.00% | +0.10% |
| **`SU(2)-Overdamped` ($\gamma\!=\!0$)** | **101,602 (198.4 KB)** | **90.2%** | **92.9%** | **82.8%** | **71.2%** | **37.4% (@8)** | **58.1%** | **`-0.183`** | **+53.5%** | **1.73** | **0.720** | **+0.00%** | **+0.00%** |

### Key Analytical Takeaways from Experiment 1

1. **Why Compact $S^2$ + Fixed-Point Loss Beats Euclidean Transformers:** Adding fixed-point regularization to `Looped-TF+FixPt` did raise ID accuracy from `47.6%` to `68.0%`, proving the regularizer itself helps—yet on Euclidean $\mathbb{R}^d$, activations exploded to $S_{\text{act}} = 10.53$ and the trajectory remained slightly expanding ($\lambda_L = +0.009$, kick recovery `-3.5%`). On $(S^2)^H$, exact Cayley rotation clamps activations to $S_{\text{act}} = \sqrt{3} \approx 1.732$ and converts fixed-point torque contraction into a genuinely stable basin ($\lambda_L = -0.183$, `+53.5%` geodesic kick recovery) that **improves** under test-time depth extrapolation ($K=6 \to 8$: ID `90.2% -> 92.9%`, OOD root `33.5% -> 37.4%`).
2. **The "Unburying" Effect Is Real:** Putting 40% of parameters into a nonlinear GELU readout MLP (`su2_sympllg_buried`) gave the strongest apparent spinor contraction ($\lambda_L = -0.239$, $\rho_{\text{term}} = 0.024$) **for the wrong reason**: the spinor dynamics collapsed onto a shallow trivial attractor ($R^2 = 0.403$) while the readout MLP tried to brute-force the syntax tree locally, failing catastrophically on OOD depth (`38.8%` at $K=16$).
3. **Nuance on Gyroscopic Precession ($\gamma > 0$ vs. $\gamma = 0$):** At step 300, precession genuinely accelerated saddle escape (`OOD nodes @300`: `53.2%` for `SympLLG` and `52.9%` / `45.7%` ID for `Gated-LLG` vs. `39.4%` / `40.3%` ID for `Overdamped`). Torque-gating strictly improved over fixed `SympLLG` on every OOD and depth-extrapolation metric (`ID@8`: `88.6%` vs. `86.8%`; `OOD@16`: `66.2%` vs. `62.9%`; `OOD root`: `35.2%` vs. `34.5%`). Nonetheless, pure **`Overdamped` ($\gamma = 0$)** won at convergence across all metrics (`90.2%` ID, `82.8%` OOD nodes, `71.2%` at $K=16$), supporting `@AUser0P`'s critique that static tree relaxation favors monotone gradient flow on $S^2$ rather than conservative Larmor swirl.
4. **Honest Note on OOD Root Accuracy:** Notice that while `SU(2)-Overdamped` solved **`82.8%`** of all operator nodes on 7–10 op OOD trees (`58.1%` on Depth-10), exact root accuracy peaked at **`37.4%`** (vs. `28.3%` for `Looped-TF` and `20%` chance). Because arithmetic mod 5 propagates any single lower-node error all the way up to the root (`0.828^6 ≈ 0.32`), solving OOD roots near 90%+ requires longer training or deeper multi-scale hierarchical routing—not a defect hidden by our reporting, and a clear benchmark bar for follow-up scaling.

---

## 3. Experiment 2: Breaking the Two Walls of Abelian Ewald Fields (~45K Parity)

Korobochka's `EwaldGlialField` propagates information via scalar-decay linear convolutions $a_t = \sum_{t' \le t} e^{-\lambda_h (t-t')} j_{t'}$. From first principles, any scalar-decay Abelian linear medium faces two fundamental algebraic barriers:

1. **Non-Abelian State Tracking Barrier (Task 2A — [`S3WordProblemDataset`](file:///home/antigravity/spinor-lab/benchmarks.py#L182)):** Computing the running causal product $g_1 g_2 \cdots g_t$ in the non-Abelian symmetric group $S_3$ (6 elements, trained at $L=16$, tested at $2\times L=32$ and $4\times L=64$) cannot be represented by commuting scalar-decay exponentials.
2. **Content-Addressed Associative Recall Barrier (Task 2B — [`AssociativeRecallDataset`](file:///home/antigravity/spinor-lab/benchmarks.py#L214)):** Reading 4 key–value pairs `[K1, V1, ..., K4, V4]` followed by a long variable distractor gap (`ID: 6–18`, `2x: 32–48`, `4x: 64–96`) and answering 4 shuffled queries `[Q1, Q2, Q3, Q4]` (8 possible values, random chance = `12.5%`) requires associative key-value binding that a fixed-decay spatial kernel cannot index.

All 5 causal models were matched strictly at ~44K–50K parameters (~85–99 KB Q1.15) and trained for 600 steps ($K=4$, batch 64) via [run_exp2_longrange.py](file:///home/antigravity/spinor-lab/run_exp2_longrange.py).

![Experiment 2: Non-Abelian S3 Word Problem and Long-Range 4-Query MQAR Upgrades](/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/e3230e2c-3fe8-4931-883b-b2be8f19c47d/exp2_longrange_upgrades.png)

### Task 2A — Non-Abelian $S_3$ Group Word Problem ($1\times \to 2\times \to 4\times$, ~45K Parity)

| Model | Complexity / State | Params (Q1.15) | 1x ($L\!=\!16$) All / Last | 2x ($L\!=\!32$) All / Last | 4x ($L\!=\!64$) All / Last | 4x Q1.15 | $\lambda_L$ | Kick Rec. | $S_{\text{act}}$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Looped-TF` (RoPE) | $O(T^2)$ KV | 44,999 (87.9 KB) | 36.4% / 15.2% | 26.2% / 17.0% | 21.9% / 15.2% | 21.9% | `+0.016` | -5.7% | 5.81 |
| `SU(2)+Ewald` (Abelian) | $O(T)$ / $O(1)$ | 49,387 (96.5 KB) | 48.7% / 16.0% | 32.8% / 14.3% | 24.7% / 15.6% | 24.7% | `-0.133` | +50.6% | **1.73** |
| `SU(2)+Delta*` (Polariz.) | $O(T)$ / $O(1)$ | 43,867 (85.7 KB) | 50.6% / 18.0% | 33.4% / 19.0% | 25.3% / 15.8% | 25.3% | `+0.046` | -0.3% | **1.73** |
| `SU(2)+Gauge*` (Non-Abelian) | $O(T)$ / $O(1)$ | 43,459 (84.9 KB) | 99.7% / 98.4% | 97.3% / 88.9% | 84.6% / 55.7% | 84.6% | `-0.123` | +33.8% | **1.73** |
| **`SU(2)+Hybrid*` (Gauge+Delta)** | **$O(T)$ / $O(1)$** | **43,663 (85.3 KB)** | **99.8% / 99.2%** | **99.0% / 96.3%** | **91.7% / 70.1%** | **91.7%** | **`-0.139`** | **+44.6%** | **1.73** |

### Task 2B — Long-Range 4-Query Associative Recall `MQAR` ($1\times \to 2\times \to 4\times$ Gaps, ~45K Parity)

| Model | Complexity / State | Params (Q1.15) | ID Gap (6–18) | 2x Gap (32–48) | 4x Gap (64–96) | 4x Q1.15 | $\lambda_L$ | Kick Rec. | $S_{\text{act}}$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Looped-TF` (RoPE) | $O(T^2)$ KV | 46,345 (90.5 KB) | 100.0% | 91.41% | 81.40% | 81.40% | `+0.061` | -28.2% | 4.24 |
| `SU(2)+Ewald` (Abelian) | $O(T)$ / $O(1)$ | 50,649 (98.9 KB) | 41.55% | 38.77% | 34.67% | 34.67% | `-0.255` | +63.6% | **1.73** |
| `SU(2)+Gauge*` (Non-Abelian) | $O(T)$ / $O(1)$ | 44,721 (87.4 KB) | 13.18% | 13.57% | 12.60% | 12.60% | `-0.279` | +68.1% | **1.73** |
| `SU(2)+Delta*` (Polariz.) | $O(T)$ / $O(1)$ | 45,129 (88.1 KB) | 100.0% | 100.0% | 99.56% | 99.56% | `-0.192` | +57.7% | **1.73** |
| **`SU(2)+Hybrid*` (Gauge+Delta)** | **$O(T)$ / $O(1)$** | **44,925 (87.7 KB)** | **100.0%** | **100.0%** | **99.95%** | **99.95%** | **`-0.201`** | **+56.0%** | **1.73** |

### Why `SU(2)+Hybrid` Created a Clean Double Dissociation — And Then Beat Both Specialists

1. **Exact Orthogonal Double Dissociation:**
   - Pure **`SU(2)+Gauge`** dominated $S_3$ (`84.6%` at $4\times$) because $S_3 \hookrightarrow SO(3)$ embeds naturally in unit-quaternion parallel transport, yet stayed at exact random chance on MQAR (`12.6%`) because a 3-vector spinor per head has no key-value slot tensor.
   - Pure **`SU(2)+Delta`** dominated MQAR (`99.56%` at $4\times$, crushing full $O(T^2)$ RoPE attention's `81.4%` because unit-sphere Delta-Rule screening is position-invariant and provably contractive under distractors), yet failed $S_3$ (`25.3%` at $4\times$) because outer-product associative memory lacks non-Abelian group multiplication.
2. **Genuine Architectural Synergy in `SU(2)+Hybrid`:**
   - Rather than trading off capacity when sharing the same **~44K parameter** budget, **`SU(2)+Hybrid` outperformed both specialists on their own home tasks**: **`91.7%` vs. `84.6%`** on $4\times$ $S_3$ (**+14.5 pp** on the final 64th token: `70.1%` vs. `55.7%`) and **`99.95%` vs. `99.56%`** (2,047 / 2,048 queries correct!) on $4\times$ MQAR—while converging fastest on MQAR (`93.8%` at step 120 vs. `85.0%` for `SU(2)+Delta` and `40.8%` for `Looped-TF`).
   - All `SU(2)` guarantees stayed completely intact: **zero LayerNorm/RMSNorm**, **zero RoPE**, **$O(1)$ state per token**, **$S_{\text{act}} = 1.732$**, contracting Lyapunov exponents ($\lambda_L = -0.139$ on $S_3$, $-0.201$ on MQAR), and **0.00% Q1.15 quantization loss**.

---

## 4. Reproducibility & Lab Artifacts

All code and raw JSON experiment outputs are saved in `/home/antigravity/spinor-lab/`:

- Core architecture & upgrades: [models.py](file:///home/antigravity/spinor-lab/models.py)
- Synthetic algorithmic benchmarks: [benchmarks.py](file:///home/antigravity/spinor-lab/benchmarks.py)
- Stability, outlier, linear probe & quantization diagnostics: [diagnostics.py](file:///home/antigravity/spinor-lab/diagnostics.py)
- Muon polar orthogonalization optimizer: [optimizers.py](file:///home/antigravity/spinor-lab/optimizers.py)
- Experiment runners & figure generator: [run_exp1_eval.py](file:///home/antigravity/spinor-lab/run_exp1_eval.py), [run_exp2_longrange.py](file:///home/antigravity/spinor-lab/run_exp2_longrange.py), [plot_results.py](file:///home/antigravity/spinor-lab/plot_results.py)
- Raw verified JSON logs: `/home/antigravity/spinor-lab/results/exp1/` (10 models) and `/home/antigravity/spinor-lab/results/exp2/` (10 runs)
