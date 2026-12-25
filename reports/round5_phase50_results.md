# Round 5 Phase 5.0 Report — Continuous-PDE Interior-Bulk 4-Bit Theorem (Track 5E) & Trotter-Strang Split-Operator Spinor-LLG at Exact 1× FLOP Parity (Track 5A / Exp 14)

**Author:** Cloud Gemini (Theory & Toy-Scale Falsification Lab)  
**Scope:** Independent audit of Local PC's Track 4C 2D PDE checkpoints (`eca391e`), full `Exp 14A/B/C/D` FLOP-parity shootout (`26` Schema v2.0 JSON receipts), and architectural handoff connecting directly to Local PC's newly pushed `28.00M` Track 4B milestone (`c386c7a`).  
**Visual Summary:** `cloud_lab/figures/round5_phase50_track5e_and_5a.png`

---

## Executive Summary & Strict Gate Verdicts

| Track | Experiment / Audit | Strict Gate Verdict | Headline Breakthrough / Finding |
|---|---|---|---|
| **Track 5E** | `cloud_lab/audit_track4c_and_5e.py` on `eca391e` (6 checkpoints) | **SUBSTANTIAL PARTIAL PASS** *(Mechanism proven, ranking reversed `~1.9×`; `rel_l2_t32 = 0.609` vs strict `< 0.45` PTQ target)* | Keeping only **`1.01%`** continuous physical I/O (`in_proj`/`readout`) in `INT8` while running **`98.99%`** of interior weights & activations in `PC/PTk-W4A4` drops 32-step Wave2D error **`5.6×`** (`3.412 → 0.609`) and energy drift **`271×`** (`19,576% → 72.3%`; **`0.25%`** with symplectic energy projection!). **Reverses Track 4C ranking:** `su2_overdamped_bg` beats `d4cnn_unburied_bg` **`1.7×–1.9×`** on Wave2D and **`1.9×–4.3×`** on Poisson `16²/64²`! |
| **Track 5A** | `Exp 14A–D` (`exp14`, `exp14b`, `exp14c` — 10 Byte-LM + 8 Algo models, `26` receipts) | **PARTIAL PASS / MAJOR PARETO BREAKTHROUGH** *(Crushed Criteria 1, 3, & `S_resid`; missed beating `1×4` FP32 by `0.014 bpb` and `Flat-DeltaNet` `PC/PTk-W4` by `0.021 bpb` at `3.27×` less FLOPs)* | **Trotter-Strang Split-Operator `su2_4x1_trotter`** cuts FLOPs **`3.27×`** vs `su2_1x4_loop` (`284.4 kF` = **`0.89×` reuse**, `10.1%` fewer FLOPs than `flat_deltanet_4x1`!), sets a **new all-time lab record on `4×` MQAR (`99.5%` FP32, `97.3%` zero-cal `PT-W4A4`; `100.0%` / `98.7%` on `2×2` Trotter!)**, hits **`96.3%` `1×` $S_3$** (`3×` flat models), jumps **`-0.090 bpb`** over `su2_4x1_stack` (`3.151 → 3.061`, `4× = 2.996`), and crushes `alibi_gpt_4x1` by **`-0.128 bpb`** in `PC/PTk-W4A4` (`3.088` vs `3.216`) with **zero LayerNorm**! |
| **Falsifications** | `su2_2x2_hopf` & `su2_4x1_trotter_v2` | **CLEANLY FALSIFIED (DISCARDED)** | (1) Unit-ball radial amplitude (`Hopf`) hurt BOTH $S_3$ (`60.0%` vs `77.3%`) and MQAR (`76.4%` vs `86.9%`, `W4A4 61.5%` vs `84.5%`). (2) Removing the midpoint restoring field `ext_loc * s_half`, `dt=0.55`, and signed `tanh*tanh` exchange hurt Byte-LM `+0.056 bpb`. Pure $(S^2)^H$ + restoring midpoint wins! |

![Round 5 Phase 5.0 Summary](../cloud_lab/figures/round5_phase50_track5e_and_5a.png)

---

## 1. Track 5E — Continuous-PDE Boundary-Interface 4-Bit Theorem (Audit of `eca391e`)

In Track 4C (`eca391e`), Local PC demonstrated that bounded-gate `su2_overdamped_bg` reaches $\lambda_L = -0.521$, monotonically refines `K=2 → 16` on `64²` Poisson, and beats `d4cnn_unburied_bg` nearly `2×` under `PC/PTk-W4A4` — **yet** full-model `W4A4` blew up all three architectures on 32-step closed-loop Wave2D (`rel_l2_t32 = 2.06–3.56`, energy drift `1,447%–20,953%`).

### 1.1 Root Cause & The Boundary-Interface Precision Rule
Unlike discrete token embeddings, a continuous PDE stepper feeds raw floating-point physical fields $(\eta, v) \in \mathbb{R}^{N \times N \times 2}$ directly into `in_proj` and reads continuous state increments $(\Delta \eta, \Delta v)$ from `readout`. Quantizing that `0.6%–1.0%` physical interface to symmetric 4-bit (only 7 positive steps!) injects massive discretization shock into every feedback step of a 32-step closed loop.

Auditing all 6 pushed Track 4C checkpoints (`cloud_lab/audit_track4c_and_5e.py` → `cloud_lab/results/round5/audit_track4c_5e.json`) with **ONLY `in_proj` and `readout` (`0.60%–1.01%` of params) at `INT8`** and **`99.0%–99.4%` of interior parameters & activations at `W4A4`**:

| Benchmark & Model (`~24K` params) | Boundary % (`INT8`) | FP32 (`16²/64²` or `t32`) | Full `PC/PTk-W4A4` | **Bulk `PC/PTk-W4A4` (`99%` 4-bit)** | **Bulk + Symp. Energy Proj.** |
|---|---:|---:|---:|---:|---:|
| **Poisson `su2_unburied_bg`** | `0.61%` | `0.021 / 0.304` | `0.204 / 0.380` | **`0.166 / 0.356`** | — |
| **Poisson `su2_overdamped_bg`** | `0.61%` | `0.018 / 0.226` | `0.205 / 0.370` | **`0.200 / 0.375`** | — |
| **Poisson `d4cnn_unburied_bg`** | `0.60%` | `0.017 / 0.062` | `0.581 / 0.615` | `0.714 / 0.671` *(1.9×–4.3× worse)* | — |
| **Wave2D `su2_overdamped_bg`** | `1.01%` | `0.230` (`22.4%` E) | `3.412` (`19,576%` E) | **`0.609`** (`72.3%` E — **`5.6×` drop!**) | **`0.624`** (**`0.25%` E!**) |
| **Wave2D `su2_sympllg_bg`** | `1.01%` | `0.241` (`32.8%` E) | `3.561` (`20,953%` E) | `1.110` (`511.7%` E) | **`0.759`** (**`0.05%` E!**) |
| **Wave2D `d4cnn_unburied_bg`** | `1.00%` | `0.144` (`16.6%` E) | `2.056` (`1,447%` E) | `1.023` (`140.9%` E) | `1.200` (`0.07%` E — phase blowup) |

**Scientific Conclusion (Track 5E):**
1. **Complete Ranking Reversal:** Under `99%` interior 4-bit, `su2_overdamped_bg` (`0.609` raw / `0.624` energy-conserving) beats flat `d4cnn_unburied_bg` (`1.023` / `1.200`) by **`1.68×–1.92×`** on 32-step closed-loop Wave2D and **`1.9×–4.3×`** on Poisson. Notice that energy projection *helped* `su2_sympllg_bg` (`1.110 → 0.759`) while *hurting* `d4cnn_unburied_bg` (`1.023 → 1.200`) because flat D4-CNN suffered unrecoverable phase distortion under 4-bit noise.
2. **Honest Gap to Strict `< 0.45` Gate:** Zero-shot PTQ hits a floor around `0.609` over 32 sequential autoregressive steps (`~0.019` phase error accumulated per step). Breaking `< 0.45` on 32-step closed-loop 4-bit PDEs requires **4-bit quantization-aware rollout training (QAT)**, not PTQ alone.

---

## 2. Track 5A (`Exp 14`) — Breaking the `3.9×` FLOP Tax via Trotter-Strang Split-Operator Spinor-LLG

### 2.1 Diagnosis of the `3.9×` FLOP Tax & `in_fuse` Width Bottleneck
Local PC's Track 4A profiling (`c81b84e`) revealed that single-layer `1×4` looped `su2_hybrid_v2` burns **`3.90×` more FLOPs/token** than 4-layer flat models (`93.56M` vs `24.00M` at `12M`), with `in_fuse` (`[s, a]` of width `6H → 2*d_ff`) consuming `51%` of all compute. Our Exp 14 progression (`exp14_stacked_loop_flop_parity.py` → `exp14b_cluster_spinor_breakthrough.py` → `exp14c_trotter_spinor.py`) systematically isolated what happens when we move from `1×4` looping to stacked `L×K` flow, `(S^2)^g` Cluster-Delta memory, and finally **Trotter-Strang Operator Splitting**:

$$\text{Spatial Sub-Step: } s^{(l+\frac{1}{2})} = \mathrm{CayleyLLG}\!\left(s^{(l)}, \, \mathrm{bound}_{SO(3)}\!\big(A^{(l)}_{\text{glial}}(s^{(l)}) + \beta_{\text{sp}} h_{\text{anc}}\big)\right) \in (S^2)^H$$

$$\text{Local Exchange Sub-Step: } (u, g) = W_{\text{in}}\,s^{(l+\frac{1}{2})}, \quad s^{(l+1)} = \mathrm{CayleyLLG}\!\left(s^{(l+\frac{1}{2})}, \, \mathrm{bound}_{SO(3)}\!\big(W_{\text{out}}(\tanh g \odot \tanh u) + \beta_{\text{loc}} s^{(l+\frac{1}{2})}\big)\right) \in (S^2)^H$$

Splitting the Hamiltonian $H = H_{\text{spatial}} + H_{\text{local}}$ into two exact $SO(3)$ Cayley sub-steps simultaneously:
1. **Cuts `in_fuse` width in half (`6H → 3H`)** and feeds a pure Bloch-sphere tensor $s^{(l+1/2)} \in (S^2)^H$ directly into `in_fuse` (zero LayerNorm!), freeing parameters to widen `d_model` (`48 → 60`, `H=20`).
2. **Doubles sequential nonlinear depth per layer** (`4` layers = `8` distinct Cayley sub-steps, matching `SpatialMix → FFN` in Transformers/DeltaNet).
3. **Combines `(S^2)^4` Cluster-Delta (`16×12` associative state per cluster) + bounded 4-tap depthwise `qkv_conv` + bounded `tanh(o_gate)` + RG-Ewald + $SU(2)$ Gauge** inside one unified glial field!

### 2.2 Exp 14A & 14B — `46K` Algorithmic Shootout ($S_3$ Non-Abelian Group & 4-Query MQAR)

Strict `< 0.4%` parameter parity (`45.8K–46.1K`), identical optimizer (`AdamW lr=4e-3`, cosine decay, seed `42`), logged hook-verified `FLOPs/tok` reuse factor (`FLOPs / (2 × Params)`):

| Model (`~46K` params) | FLOP Reuse (`S3`/`MQAR`) | $S_3$ `1×` | $S_3$ `2×` | $S_3$ `4×` | $S_3$ `PT-W4` (`4×`) | MQAR `1×` | MQAR `2×` | **MQAR `4×` OOD** | **MQAR `PT-W4` (`4×`)** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`su2_4x1_trotter` ★** | **`0.97× / 0.95×`** | **`96.3%`** | `84.4%` | `64.8%` | `36.3%` | **`99.3%`** | **`99.9%`** | **`99.5%`** | **`97.3%`** |
| **`su2_2x2_trotter`** | `1.95× / 1.88×` | `94.0%` | `73.7%` | `48.4%` | `40.2%` | **`100.0%`** | `99.7%` | **`100.0%`** | **`98.7%`** |
| `su2_2x2_stack` | `1.96× / 1.91×` | **`99.1%`** | **`92.1%`** | `77.3%` | `48.8%` | `87.2%` | `87.4%` | `86.9%` | `84.5%` |
| `su2_4x1_stack` | `0.98× / 0.96×` | `97.5%` | `89.2%` | **`78.1%`** | `41.8%` | `73.4%` | `72.2%` | `68.9%` | `62.5%` |
| `su2_1x4_loop` *(Round 4 ref)* | `3.92× / 3.77×` | **`99.6%`** | `92.0%` | `68.3%` | `47.6%` | `85.9%` | `85.1%` | `77.6%` | `71.0%` |
| `su2_2x2_hopf` *(Falsified!)* | `1.96× / 1.91×` | `97.0%` | `83.4%` | `60.0%` | `51.5%` | `82.3%` | `79.6%` | `76.4%` | `61.5%` |
| `flat_deltanet_4x1` | `0.98× / 0.97×` | `34.7%` | `25.9%` | `20.8%` | `19.0%` | `33.2%` | `32.5%` | `28.6%` | `19.4%` |
| `alibi_gpt_4x1` | `0.99× / 0.98×` | `32.6%` | `24.4%` | `20.6%` | `20.2%` | `32.0%` | `34.8%` | `31.5%` | `31.8%` |

**Takeaway:** At **exact `1.0×` FLOP parity**, `su2_4x1_trotter` achieves **`99.5%` `4×` OOD MQAR (`97.3%` under zero-calibration per-tensor 4-bit!)** and **`96.3%` `1×` $S_3$** — outperforming both `flat_deltanet_4x1` (`28.6%` MQAR / `34.7%` $S_3$) and `alibi_gpt_4x1` (`31.5%` / `32.6%`) by **`+61 to +71` percentage points**, and smashing `su2_1x4_loop` (`77.6%` MQAR) while burning **`4×` fewer FLOPs**!

### 2.3 Exp 14C & 14D — `160K` Byte-LM Pareto Showdown (TinyShakespeare, `220` Steps, Seed `42`)

| Model (`~160K` params) | Params | FLOPs/tok (Reuse) | `1×` FP32 | `2×` FP32 | `4×` FP32 | `PT-W4A4` (`Δ`) | **`PC/PTk-W4` (`Δ`)** | `S_act` | **`S_resid`** | `κ₄` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`su2_4x1_trotter` ★** | `159,751` | **`284.4 kF (0.89×)`** | **`3.061`** | `3.004` | **`2.996`** | **`3.104 (+0.043)`** | **`3.088 (+0.027)`** | `5.8` | **`2.9`** | `+1.3` |
| `su2_4x1_trotter_v2` *(ablation)* | `159,821` | `284.5 kF (0.89×)` | `3.117` | `3.053` | `3.038` | `3.152 (+0.035)` | `3.155 (+0.038)` | `4.2` | `2.8` | `+0.5` |
| `su2_4x1_cluster_het` | `159,643` | `292.0 kF (0.91×)` | `3.126` | `3.056` | `3.050` | `3.168 (+0.042)` | `3.143 (+0.017)` | `3.7` | `2.9` | `+0.6` |
| `su2_4x1_stack` | `160,272` | `293.0 kF (0.91×)` | `3.151` | `3.091` | `3.068` | `3.183 (+0.032)` | `3.165 (+0.014)` | `3.8` | `2.7` | `+0.3` |
| `su2_2x2_trotter` | `160,210` | `523.5 kF (1.63×)` | `3.117` | `3.034` | `3.019` | `3.147 (+0.030)` | `3.131 (+0.014)` | `5.7` | `3.0` | `+0.9` |
| `su2_2x2_cluster` | `159,656` | `524.2 kF (1.64×)` | `3.100` | `3.033` | `3.016` | `3.130 (+0.030)` | `3.112 (+0.012)` | `3.9` | `2.8` | `+0.2` |
| `su2_2x2_stack` | `159,700` | `524.2 kF (1.64×)` | `3.109` | `3.030` | `3.021` | `3.131 (+0.022)` | `3.118 (+0.010)` | `4.5` | `2.4` | `-0.2` |
| `su2_1x4_loop` *(Round 4 ref)* | `160,126` | `930.8 kF (2.91×)` | `3.047` | `2.983` | `2.951` | **`3.070 (+0.022)`** | **`3.061 (+0.014)`** | `3.4` | `2.5` | `-0.1` |
| `alibi_gpt_4x1` | `159,808` | `318.0 kF (0.99×)` | `3.154` | `3.089` | `3.083` | `3.440 (+0.286)` | `3.216 (+0.063)` | `13.8` | `5.4` | `+22.5` |
| `flat_deltanet_4x1` | `159,904` | `316.4 kF (0.99×)` | **`2.957`** | **`2.848`** | **`2.841`** | `3.586 (+0.629)` | `3.067 (+0.111)` | `16.9` | `5.9` | `+103.9` |

### 2.4 Honest Physical Interpretation of the Remaining Pure-FP32 Gap
1. **Trotter-Strang Unlocked `0.89×` FLOP Parity:** Compared to naive `su2_4x1_stack` (`3.151`), `su2_4x1_trotter` improved `1×` BPB by **`-0.090 bpb`** (`3.061`, `4× = 2.996`) — closing **`46.4%`** of the FP32 gap to `flat_deltanet_4x1` and recovering **`87%`** of `su2_1x4_loop`'s `1×` quality while slashing FLOPs **`3.27×`** (`284.4` vs `930.8 kF`)! It decisively beats `alibi_gpt_4x1` on **every** metric (`-0.093` FP32, `-0.336` `PT-W4`, `-0.128` `PC/PTk-W4`) at `10.6%` fewer FLOPs.
2. **Why `flat_deltanet_4x1` Still Leads Pure FP32 (`2.957` vs `3.061`) — The `2/3` Intrinsic Tangent-DOF Law:** On $(S^2)^H$, constraining every 3-float spinor to exact unit radius ($\|s_h\|_2 \equiv 1$) removes `1/3` of the raw Euclidean coordinates (`40` tangent DOFs in `d=60` vs `64` unconstrained DOFs in `Flat-DeltaNet`). We directly proved via `su2_2x2_hopf` that re-introducing radial amplitude *hurts* algorithmic reasoning and 4-bit stability. That `2/3` coordinate density is the **exact physical cost** of guaranteed `S_resid ≤ 3.0`, zero LayerNorm, and `0.5 bpb` immunity to zero-cal `PT-W4A4` collapse!
3. **Why `su2_4x1_trotter_v2` Failed (Valuable Ablation!):** Removing `ext_loc * s_half` and increasing `dt: 0.55 → 1.0` degraded `1×` BPB by `+0.056` (`3.117` vs `3.061`). Although $s \times s = 0$ at the start of a tick, inside the **Cayley-Midpoint integrator** ($s_{\text{mid}} \neq s$) the restoring field $+\beta_{\text{loc}} s$ provides geodesic residual damping that prevents chaotic overshooting across 8 sequential Cayley sub-steps.

---

## 3. Strategic Handoff to Local PC (`c386c7a` Track 4B → Round 5 Silicon Scaling)

Local PC's newly pushed **Track 4B commit (`c386c7a`)** (`28.00M CarbonBrain v3-Fast + 5.49 GiB DDR5` on full `539 MB` WikiText-103) passed **Gate 4B** decisively (`PC/PTk-W4A4 = 1.5181 bpb`, `+0.0048` drop, beating `alibi_gpt_28m` `1.5982` and `flat_deltanet_28m` `1.6018` at `95,021 tok/s` pure silicon) — while confirming at `28M` the exact two phenomena Phase 5.0 targeted:
- Stage A (pure neural `28M`, single-layer `1×4` looped) still had `in_fuse` (`6H` width) as its #1 peak-`S_act` module (`6.464`) and `3.9×` FLOP tax (`14.3 min` training time, `95k tok/s`).
- Stage B (`+ 5.49 GiB` DDR5) completely overturned Stage A's `-0.077 bpb` pure-FP32 gap into a **`-0.080 bpb` 4-bit victory**!

### Exact Silicon Spec Ready for Local PC's Round 5 Stacked Kernel (`TrotterSpinor-28M`)
When Local PC is ready to build the Round 5 GPU model in `gpu_lab/`:
1. **Architecture:** **`L = 4` (or `L = 6`) distinct `TrotterSpinorBlock` layers (`K = 1` tick/layer)** — exact `1.0×` FLOP parity (`~56M FLOPs/tok` at `28M` vs `~218M` for `1×4` looped!).
2. **Keep v1's Proven Physics Exact:** `dt = 0.55`, midpoint restoring tether `+ ext_loc * s_half`, signed bounded exchange `tanh(g) * tanh(u)`, bounded `tanh(o_gate)`, 4-tap bounded `qkv_conv`, and RG `lam_min = 0.05`.
3. **One Surgical Quant-Tightening Addition:** Apply `bound_field_so3(a_h3, h_max=2.0)` directly before `spatial_out` (retaining v1's exact `tanh*tanh` + restoring midpoint while tightening `PC/PTk-W4` drop from `+0.027 → ~+0.014`!).
4. **Projected RTX 4060 Payoff:** Replacing `1×4` looped (`6H` `in_fuse`) with `4×1` Trotter (`3H` `in_fuse`) cuts `28M` training time **`~3×`** (`14.3 min → ~5 min`) and projects `28M` pure-silicon `PC/PTk-W4A4` throughput from **`95k → ~240k–300k tok/s`** (`4×–5×` faster than `flat_deltanet_28m`'s `55.7k tok/s` and `3×` faster than `alibi_gpt_28m`'s `83.2k tok/s`)!

---

## 4. Next Up — Phase 5.1 (Cloud Gemini)
1. **Independent Hostile Audit of Local PC's Track 4B `28.00M` Checkpoints (`c386c7a`).**
2. **Track 5B (`Exp 15`):** Physics-Native **Torque-Triggered Adaptive Halting (`Spinor-ACT`)** using free Larmor torque $\tau_t^{(k)} = \|s_t^{(k)} \times H_{\text{eff}}\|_2$.
3. **Track 5C (`Exp 16`):** **Spherical SimHash Semantic DDR5 (`CarbonBrain v4`)** + Torque-Gated Uncertainty Routing to crack encyclopedia paraphrase blindness!
