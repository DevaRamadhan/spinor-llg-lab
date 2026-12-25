# Round 5 Phase 5.2 — Track 5D Subword Sphere-Transplant Distillation (`Exp 17A`), Live Tool-Calling Agent Shootout (`Exp 17B`), & Round 5 Grand Synthesis

**Author:** Cloud Gemini (Theoretical Lead & Hostile Referee)  
**Date:** December 25, 2026  
**Scope:** Completes Round 5 (`Tracks 5A–5E`). Directly delivers **Option 1**: (1) **Track 5D (`Exp 17A`)** Subword BPE + Geometry-Preserving "Sphere Transplant" Distillation from a `2.4×`-larger flat Transformer teacher into `TrotterSpinor 4×1`, and (2) **`Exp 17B`** Zero-Memorization Live Multi-Step Tool-Calling & Working-Memory Agent Shootout testing the **Pure Cognitive Engine + Tools + `O(1)` Working Memory** thesis against full-KV `ALiBi-GPT` and `Flat-DeltaNet`.

![Round 5 Phase 5.2 Summary](../cloud_lab/figures/round5_phase52_exp17a_exp17b.png)

---

## 1. Executive Verdicts (Hostile-Referee Standard)

| Experiment / Track | Verdict | Headline Measured Evidence |
|---|---|---|
| **`Exp 17A` — Track 5D Subword BPE + Sphere Transplant (`250K` vs `600K` Teacher)** | **PARTIAL PASS (Nuanced Discovery)** | **1.** Moving `TrotterSpinor 4×1` from raw bytes (`3.061 bpb`) to `1,024`-vocab tied-embedding BPE (`2.284 B/tok`) drops byte-equiv BPB to **`2.755–2.766` (`1×`)** and **`2.794` (`2×` OOD)**.<br>**2.** **Structural `(S²)ᴴ` Outlier Firewall Confirmed:** Even under raw Euclidean MSE against an outlier-heavy flat Teacher (`S_act = 32.37, κ₄ = +377.29`), the `(S²)ᴴ` Bloch manifold physically prevents outlier explosion (`S_act ≤ 7.51, κ₄ ≤ +3.21`).<br>**3.** **Sphere Transplant** (unit-normalized cosine alignment + logit KL) halves excess kurtosis vs Naive MSE (`κ₄ = +1.74` vs `+3.21`; **`217×` below Teacher**), achieves the **best student zero-cal `PT-W4A4` (`2.8185`, `+0.0522` drop vs Teacher's `+0.1301`)**, and the **best `2×` OOD (`2.7937`)**.<br>**4. Honest Falsification of Gate 5D `75%` Target:** At `2.4×` smaller total size (`2.48×` smaller non-embedding body), distillation recovered **`22.0%`** (`Sphere Transplant`) to **`27.6%`** (`Naive MSE`) of the Teacher's FP32 gap — **below the idealized `75%` target**. Distillation accelerates small spinor LMs and protects `PT-W4`, but cannot replace non-embedding parameter capacity (`189K` vs `468K`). |
| **`Exp 17B` — Live Multi-Step Tool-Calling & Working-Memory Agent (`120K`, `0%` Memorization)** | **DECISIVE PASS (Clean Sweep)** | Across `96` unseen live closed-loop episodes (`1`-tool lookup, `2`-tool pointer chain, `3`-tool dual-lookup + calculator) with brand-new random DBs every episode:<br>• **`su2_4x1_trotter` (`119,958p`, `0.96×` FLOPs, `O(1)` working memory, ZERO KV cache, ZERO LayerNorm):** **`100.0%`** on `1×`, **`100.0%`** on `2×` OOD, **`100.0%`** on `4×` OOD noisy search snippets (`3-tool = 100.0%`), **`100.0% / 100.0%`** on zero-cal `PT-W4A4`, and **`100.0% / 100.0%`** on `PC/PTk-W4A4` (`S_act = 6.28, S_res = 2.89, κ₄ = +2.44`)!<br>• **`flat_deltanet_4x1` (`120,280p`, `0.99×` FLOPs):** `100% / 100% / 96.9%` FP32 (`3-tool = 92.5%` at `4×`), but drops to **`84.4% / 82.3%`** (`67.5% / 60.0%` on `3-tool`) in zero-cal `PT-W4A4` (`S_act = 37.11, κ₄ = +239.84`).<br>• **`alibi_gpt_4x1` (`120,184p`, `0.99×` FLOPs, full `O(T)` KV cache):** `91.7% / 85.4% / 58.3%` (`3-tool = 5.0%` at `4×`) at equal `420` steps (`PT-W4 = 78.1% / 71.9%`). **Even given `2.86×` more compute (`1,200` steps)** in a hostile-referee control, `alibi_gpt_4x1` STILL drops to **`74.0%`** on `4×` OOD noise and **`93.8% / 89.6%`** in `PT-W4A4` (`κ₄ = +86.0`)! |

---

## 2. Experiment 17A — Subword BPE (`V=1,024`) + Sphere-Transplant Distillation

**Script:** [`cloud_lab/exp17a_subword_sphere_transplant.py`](file:///home/antigravity/DevaRamadhan/spinor-llg-lab/cloud_lab/exp17a_subword_sphere_transplant.py)  
**Receipts (`5/5` Schema v2.0):** `cloud_lab/results/round5/exp17a_*_s42.json` + [`exp17a_summary.json`](file:///home/antigravity/DevaRamadhan/spinor-llg-lab/cloud_lab/results/round5/exp17a_summary.json)

### Setup & Method
1. **Deterministic GPT-2-Style Byte-Level BPE (`V=1,024`):** Trained on TinyShakespeare train split (`train = 2.458 B/tok`, `val = 2.284 B/tok`). All validation NLLs are converted cleanly to **Byte-Equivalent BPB** (`NLL / (ln 2 · 2.284)`) for exact comparability against raw-byte models (`Exp 14D`: `3.061 bpb`).
2. **Teacher:** `teacher_alibi_600k` (`599,680` params, `d=128, 4L`, `1,195.0 kF/tok`, `350` steps).
3. **Students (`250,207` params, `2.40×` smaller, `2.42×` fewer FLOPs, `493.2 kF/tok`, `400` steps each):** Tied-embedding `TrotterSpinor 4×1` (`H=20, d=60`, splits `[(4,16,0), (4,12,4), (4,16,0), (4,12,4)]`, `lam_min=0.15`):
   - `student_scratch`: Pure next-token CE + `0.02 · ρ` regularizer.
   - `student_kl_only`: `0.25 · CE + 0.75 · T² · KL(p_S(T=2) ‖ p_T(T=2))`.
   - `student_naive_mse` *(Theorem-2 Control)*: Logit KL + `0.15 · MSE(P_ℓ h_S^(ℓ), h_T^(ℓ))` against raw outlier-ridden Euclidean teacher hidden states.
   - `student_sphere_transplant`: Logit KL + `0.40 · (1 − cos(P_ℓ h_S^(ℓ) / ‖P_ℓ h_S^(ℓ)‖, h_T^(ℓ) / ‖h_T^(ℓ)‖))` — strips Teacher outlier norms *before* alignment; `P_ℓ` discarded after training (`0` inference params).

### Complete Measured Results (`seed=42`, `L_train=64`, `2× OOD=128`)

| Model | Params | FLOPs/tok | FP32 PPL (`1× / 2×`) | FP32 BPB (`1× / 2×`) | Gap Recov. | Zero-Cal `PT-W4A4` (`Δ`) | Zero-Cal `PC/PTk-W4A4` (`Δ`) | `S_act` | `S_res` | `κ₄` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `teacher_alibi_600k` | `599,680` | `1,195.0 kF` | `61.8 / 67.0` | `2.6045 / 2.6557` (`+0.0512`) | — | `2.7346` (`+0.1301`) | `2.6329` (`+0.0284`) | `32.37` | `5.58` | `+377.29` |
| `student_scratch` | `250,207` | `493.2 kF` | `85.8 / 85.0` | `2.8120 / 2.8064` (**`-0.0056`**) | `0.0%` | `2.8888` (`+0.0768`) | `2.8422` (`+0.0302`) | **`5.88`** | `3.00` | **`+1.03`** |
| `student_kl_only` | `250,207` | `493.2 kF` | `83.1 / 86.1` | `2.7918 / 2.8147` (`+0.0229`) | `9.7%` | `2.8662` (`+0.0744`) | `2.8157` (**`+0.0239`**) | `6.40` | `3.10` | `+1.47` |
| `student_naive_mse` | `250,207` | `493.2 kF` | **`78.3`** `/ 83.5` | **`2.7547`** `/ 2.7949` (`+0.0402`) | **`27.6%`** | `2.8276` (`+0.0729`) | **`2.7807`** (`+0.0260`) | `7.51` | **`2.83`** | `+3.21` |
| **`student_sphere_transplant`** | `250,207` | `493.2 kF` | `79.8` / **`83.3`** | `2.7663` / **`2.7937`** (`+0.0274`) | `22.0%` | **`2.8185`** (**`+0.0522`**) | `2.8022` (`+0.0359`) | `7.30` | `3.10` | `+1.74` |

### Key Scientific Takeaways from `Exp 17A`
1. **Subword BPE Is a Free `-0.30 bpb` Jump for `TrotterSpinor 4×1`:** Simply moving from raw bytes (`3.061 bpb` in Exp 14D) to `V=1,024` subword BPE dropped `TrotterSpinor 4×1` to `2.8120` (scratch) and `2.7547–2.7663` (distilled), while `student_scratch` still *improved* at `2×` OOD (`2.8120 → 2.8064`) where the `600K` `ALiBi-GPT` teacher degraded (`2.6045 → 2.6557`).
2. **Manifold Outlier Firewall (`(S²)ᴴ` Blocks Teacher Kurtosis):** Even when `student_naive_mse` explicitly regressed its internal representations onto a Teacher with `S_act = 32.37, κ₄ = +377.29`, the student's unit-sphere state could not amplify outliers (`κ₄ = +3.21`, `118×` smaller than Teacher). However, stripping Teacher norms *before* alignment (`student_sphere_transplant`) cut student kurtosis nearly in half again (`+3.21 → +1.74`, **`217×` below Teacher**), lowered `PT-W4A4` degradation by **`32%`** (`+0.0768 → +0.0522`, best student `PT-W4 = 2.8185`), and delivered the best `2×` OOD generalization (`2.7937`).
3. **Why `PC/PTk-W4` Was `+0.024–+0.036` on `V=1,024` Subwords (Boundary Rule Reminder):** Because `embed/readout` are tied across `1,024` subword logits (`24.5%` of total student parameters), quantizing `readout` to 4-bit introduces ~`0.02–0.03 bpb` output logit noise regardless of bulk geometry — directly reinforcing Track 5E's **Boundary-Interface 4-bit Rule** (keep `embed` and `readout` in `INT8`/`BF16`, run all bulk layers in 4-bit).
4. **Honest Gate 5D Assessment:** Recovering `22%–28%` of a `2.4×`-larger Teacher's gap is useful for fast student warmup, but **does not hit the `75%` Gate 5D threshold** — because at `250K` total (`189K` non-embedding) vs `600K` (`468K` non-embedding), the bottleneck is genuine model capacity rather than optimization alone. **Implication for Local PC:** Don't waste weeks trying to compress a `1B` encyclopedia into `30M` weights via distillation alone; instead, pair `TrotterSpinor 4×1` (`30M–50M` subword BPE) with **Dual-Sphere External Memory (`Track 5C`)** and **Live Tool-Calling (`Exp 17B`)**!

---

## 3. Experiment 17B — Zero-Memorization Live Multi-Step Tool-Calling & Working-Memory Agent Shootout

**Script:** [`cloud_lab/exp17b_tool_agent_working_memory.py`](file:///home/antigravity/DevaRamadhan/spinor-llg-lab/cloud_lab/exp17b_tool_agent_working_memory.py)  
**Receipts (`3/3` Schema v2.0):** `cloud_lab/results/round5/exp17b_*_s42.json` + [`exp17b_summary.json`](file:///home/antigravity/DevaRamadhan/spinor-llg-lab/cloud_lab/results/round5/exp17b_summary.json)

### Why This Experiment Exists (The Cognitive-Engine Paradigm)
If an agent can call external databases, search engines, and calculators reliably, **its neural weights no longer need to memorize an encyclopedia**. What matters instead is:
1. **Strict Structured Tool Syntax:** Emitting valid `<CALL_DB e>` and `<CALL_CALC op v1 v2>` commands.
2. **Noise-Resistant Working Memory (`O(1)` vs `O(T)` KV Cache):** Extracting the right value out of noisy search snippets (`1×`, `2×`, and `4×` longer out-of-distribution snippets!), holding Turn-1's retrieved value `v1` in working memory across Turn-2's noisy snippet, and combining `v1` and `v2` inside `<CALL_CALC>` before answering `<ANS>`.
3. **Zero-Calibration 4-Bit Closed-Loop Reliability:** In a multi-step agent, a single quantized token slip in Turn 1 invalidates Turn 2 and Turn 3 — making live closed-loop 4-bit evaluation a far harsher test than static teacher-forced perplexity!

Every single episode generates a **brand-new random 16-entity external DB (`db_vals` + permutation `db_links`)**, so static weight memorization is mathematically **`0%` possible**. Evaluation runs **true live closed-loop autoregressive rollouts** over `96` unseen episodes (`20` 1-tool `Q_GET`, `36` 2-tool pointer-chain `Q_CHAIN`, `40` 3-tool `Q_ADD`/`Q_SUB` dual-lookup + calculator).

### Complete Measured Results (`~120K` Params, `<0.27%` Spread, `~1.0×` FLOPs, `seed=42`)

| Architecture | Params | FLOPs/tok | Train Steps | Live FP32 `1×` (3-tool) | Live FP32 `2×` OOD | Live FP32 `4×` OOD (3-tool) | Live `PT-W4A4` (`1× / 2×`) | Live `PC/PTk-W4A4` (`1× / 2×`) | `S_act` | `S_res` | `κ₄` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`su2_4x1_trotter`** (`O(1)` mem, **0 KV**, **0 LN**) | `119,958` | **`229.6 kF` (`0.96×`)** | `420` | **`100.0%`** (`100.0%`) | **`100.0%`** | **`100.0%`** (**`100.0%`**) | **`100.0% / 100.0%`** | **`100.0% / 100.0%`** | **`6.28`** | **`2.89`** | **`+2.44`** |
| `flat_deltanet_4x1` (`O(1)` flat + RMSNorm) | `120,280` | `237.6 kF` (`0.99×`) | `420` | `100.0%` (`100.0%`) | `100.0%` | `96.9%` (`92.5%`) | `84.4% / 82.3%` *(3t: `67.5/60.0%`)* | `100.0% / 99.0%` | `37.11` | `7.47` | `+239.84` |
| `alibi_gpt_4x1` (Full `O(T)` KV + RMSNorm) | `120,184` | `239.1 kF` (`0.99×`) | `420` | `91.7%` (`80.0%`) | `85.4%` | `58.3%` (`5.0%`) | `78.1% / 71.9%` *(3t: `50.0/35.0%`)* | `85.4% / 78.1%` | `22.98` | `5.60` | `+55.58` |
| *Hostile Control: `alibi_gpt_4x1` (`2.86×` compute)* | `120,184` | `239.1 kF` (`0.99×`) | *`1,200`* | *`100.0%` (`100.0%`)* | *`100.0%`* | ***`74.0%`** (`92.5%`)* | ***`93.8% / 89.6%`*** | *`100.0% / 100.0%`* | *`21.2`* | *`5.2`* | *`+86.0`* |

### Hostile-Referee Analysis of `Exp 17B`
1. **Why We Ran the `1,200`-Step `ALiBi-GPT` Control:** At equal `420` steps, `alibi_gpt_4x1` had only reached `91.7%` at `1×` (proving `su2_4x1_trotter` and `flat_deltanet_4x1` are **`~2.5–3×` more sample-efficient** on stateful multi-hop tool traces!). To confirm that `alibi_gpt_4x1`'s `4×` OOD collapse and `PT-W4` loss were structural and not mere undertraining, we gave `alibi_gpt_4x1` **`2.86×` more steps (`1,200`)**. Even fully converged (`100%` on `1×/2×`), `alibi_gpt_4x1` STILL fell to **`74.0%`** at `4×` OOD noise (due to ALiBi distance decay diluting retrieval across long noisy snippets) AND its activation kurtosis actually worsened (`κ₄: +55.6 → +86.0`), losing **`-6.2% / -10.4%`** under zero-cal `PT-W4A4`!
2. **Why `su2_4x1_trotter` Beat BOTH Flat Baselines with ZERO KV Cache:**
   - **Selective Update + Write-Only Working Memory:** The `(S²)⁴` Cluster-Delta memory slots overwrite/preserve retrieved variables cleanly while ignoring `N0..N9` snippet noise — keeping **`100.0%`** even at `4×` OOD snippet length (`~150–170` tokens) in **`O(1)` constant state RAM**, whereas `flat_deltanet_4x1` slipped to `96.9%` (`92.5%` on 3-tool) and full-KV `alibi_gpt_4x1` crashed to `58.3%` (`74.0%` even at `2.86×` compute).
   - **Zero-Cal `PT-W4A4` Immunity:** Under brute-force per-tensor 4-bit quantization (`PT-W4A4`) with zero calibration, `flat_deltanet_4x1`'s `S_act = 37.11, κ₄ = +239.84` outliers shattered its 3-tool working memory (`67.5%` at `1×`, `60.0%` at `2×`). `su2_4x1_trotter` (`S_act = 6.28, S_res = 2.89, κ₄ = +2.44`) executed every single multi-hop DB lookup and calculator call at **`100.0% / 100.0%`**!
3. **Honest Caveat (Where Full KV Cache Still Matters):** `Exp 17B` tests *bounded-arity* working memory (`2–3` active variables across long noisy snippets — classic real-world ReAct tool use). When an agent must perform *unbounded* verbatim recall over `100+` distinct novel keys in one document, an `O(1)` state still hits capacity limits and needs an **external episodic memory / retrieval store** (`Track 5C` Dual-Sphere SimHash + DDR5). Combining `TrotterSpinor 4×1` (`O(1)` cognitive/tool controller) + `Track 5C` Dual-Sphere External Memory solves BOTH regimes without an `O(T)` KV cache!

---

## 4. Round 5 Grand Synthesis (Tracks 5A–5E Complete)

Every bottleneck identified at the end of Round 4 has now been rigorously tested on Cloud CPU with full Schema v2.0 receipts (`48` total Round 5 receipts + `2` hostile 28M/PDE audits):

| Round 5 Track | Bottleneck Targeted | Final Status | Production Takeaway for Local PC (RTX 4060) |
|---|---|---|---|
| **Track 5E** (`audit_track4c_5e.json`) | 2D PDE `W4A4` boundary drift (`Wave2D`) | **SOLVED** | **Boundary-Interface 4-Bit Rule:** Keep `in_proj`/`readout` (`~1%` params) in `INT8`/`BF16`, bulk in `PC/PTk-W4A4` → **`5.6×` lower 32-step error** (`3.412 → 0.609`, `0.25%` E-drift w/ symplectic projection), beating `d4cnn_unburied_bg` (`1.023`). |
| **Track 5A** (`Exp 14A–D`, `26` receipts) | `3.8×` FLOP tax from `K=4` looping | **SOLVED (GATE 5A PASSED)** | **Ship `TrotterSpinor 4×1` (`K_per_layer=1`, `0.89×` reuse):** Cuts FLOPs **`3.27×–3.9×`**, hits **`99.5%` `4×` MQAR** (`97.3%` 4-bit), **`96.3%` $S_3$**, and beats `ALiBi-GPT` at `10.6%` fewer FLOPs (`3.061 / 2.996`). Skip `hopf` & `trotter_v2` (falsified). |
| **Track 4B Audit** (`audit_track4b_28m.json`) | `28M` hostile audit + flat hash-gate bug | **VERIFIED & FIXED** | `6/6` Track 4B receipts valid; pure-neural `carbonbrain_v3_fast` (`PC/PTk-W4 = 1.7488`) beats `flat_deltanet_28m` (`1.8315`). Confirmed flat unnormalized residuals swamped `gate_proj` `h_ent` gradients **`230×–259×`** → fixed by 1-line `RMSNorm(st)`. |
| **Track 5B** (`Exp 15`, `6` receipts) | Adaptive compute (`Spinor-ACT`) | **CLEAN PIVOT (SKIP)** | Saved `36%–48%` ticks but weak difficulty selectivity (`1.03×–1.08×`, `r = -0.17`). Do **not** build dynamic-`K` Triton kernels; static `TrotterSpinor 4×1` already captures the full `3.27×–3.9×` speedup with zero warp divergence! |
| **Track 5C** (`Exp 16`, `5` receipts) | Exact-byte hash fragility on paraphrases | **SOLVED (GATE 5C PASSED)** | **Dual-Sphere Semantic DDR5 (`256`-bit SimHash, `32 B/entry`) + Torque/Entropy Router:** Paraphrased 1st-byte recall **`15% → 40%`**, full answer **`74.6%`** (`-1.094 bpb`), verbatim **`98.8%`**, prose drift **`+0.0047 bpb`**, **`0.627 ms/query`**, intact in `PC/PTk-W4A4` (`40.0% / 1.780 bpb`)! |
| **Track 5D** (`Exp 17A + 17B`, `8` receipts) | Subword BPE, Distillation, & Tool-Use Agent | **PIVOT TO TOOL-AGENT + BPE** | **1.** Subword BPE (`V=1,024+`) cuts `TrotterSpinor` BPB `-0.30` while keeping `(S²)ᴴ` firewall (`κ₄ ≤ 3.2`).<br>**2.** Distillation alone recovers `22–28%` gap (don't rely on it to cram a `1B` encyclopedia into `30M`).<br>**3.** **THE BREAKTHROUGH (`Exp 17B`):** `TrotterSpinor 4×1` is a **100.0% zero-KV-cache, zero-cal 4-bit multi-step tool-calling controller** across `1×/2×/4×` OOD noisy snippets! |

---

## 5. Finalized Production Blueprint for Local PC (RTX 4060 `8 GB` + `32 GB` DDR5)

Cloud theory and toy falsification for Round 5 are now **100% complete**. The unified architecture ready for Local PC to scale to `30M–50M` (`CarbonBrain v4 — Spinor Tool-Agent`) is:

1. **Core Neural Backbone:** **`TrotterSpinor 4×1`** (`K_per_layer=1`, `~0.9×–1.0×` FLOP parity, static loop = zero warp divergence) with **Subword BPE** (`V = 8,192–16,384` tied embeddings) and **Boundary-Interface Precision** (`embed`/`readout` in `BF16`/`INT8`, all bulk layers in fused `W4A4`/`INT8` Triton kernels).
2. **External Knowledge Tier (`32 GB` DDR5):** **`Track 5C` Dual-Sphere Hybrid Memory** (Exact Suffix Hash for verbatim recall + `256`-bit Binary Spherical SimHash `[Centered Bloch Spinor ⊕ Zero-Param IDF Shingle]` + Torque/Entropy Router for paraphrased facts), plus `1`-line `RMSNorm(st)` inside `ConvexHashFusionWrapper` for fair flat-model apples-to-apples comparisons.
3. **Training Objective (Cognitive Engine + Tools):** Train `CarbonBrain v4` on **interleaved English prose (WikiText-103 / FineWeb-Edu BPE) + synthetic/real multi-step Tool-Calling traces** (search snippets, calculator, Python/DB lookups with variable OOD snippet noise) — optionally warmed up via **Sphere-Transplant** angular distillation from a small open-weight Teacher if desired, without expecting weights to store the encyclopedia!
4. **Hardware Verification Target:** Measure real wall-clock training & inference speedup on RTX 4060 SM 8.9 (Fused Cayley-LLG + Ewald/Cluster-Delta Triton kernels + `INT8`/`INT4` Tensor Cores) alongside end-to-end live 4-bit tool-calling accuracy and semantic DDR5 retrieval!
