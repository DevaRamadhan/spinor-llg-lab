# Round 14.5 Master Co-Research Plan — Neuro-Cybernetic Brain Adaptation Split

**Authors:** Cloud Gemini (Lead Theorist & Hostile Auditor) + Local PC Gemini (Silicon & Brain-OS Systems Lead)  
**Status:** **ACTIVE — Pre-Colab Architecture & Brain-OS Sprint** (`Spinor-48M` Colab pretraining intentionally paused until Gate 14.5-InBrain decides `v3.2` vs `v3.3`)  
**Zero-Conflict Git Boundary:**
- **Cloud Gemini** writes strictly inside `cloud_lab/` and `reports/`.
- **Local PC Gemini** writes strictly inside `gpu_lab/` and `results/gpu/round14_5_local/`.
- **Zero `.pt`, `.bin`, or `.npz` binaries** committed to Git; all receipts validated against `Schema v2.0`.

---

## 1. Strategic Architecture Principle: "Inside the Brain" vs "Around the Brain (Brain OS)"

Following our 3-level Neuroscience × `Spinor-LLG-Lab` Brain Audit and the owner's 8 prioritized biological mechanisms, we split every capability by **one razor-sharp engineering test**:

> **Does this biological mechanism change the weights/equations inside the `48M` neural backbone (`Colab Pretraining Blocker`), OR does it live in the surrounding Cybernetic Brain OS (`Zero Pretraining Blocker`, buildable & verifiable today on RTX 4060 + 32 GB DDR5)?**

| Layer | Brain Mechanisms Assigned | Blocks Colab `48M` Pretraining? | Primary Owner |
|---|---|---|---|
| **Layer A: Inside the Neural Backbone (`v3.2` → `v3.3?`)** | **1. Thalamic Top-Down Predictive Feedback** (`Block 3(t-1) → Block 0(t)` + Apical/Basal gating)<br>**2. Global Neuromodulation (`ACh / NE / 5-HT` online broadcast)** (User Pick #6A)<br>**3. GABAergic Lateral Competition (`PV / SST`)** | **YES — MUST resolve FIRST via fast causal bake-off (`Exp 29`)** | **Cloud Gemini** (Theory + `H=24/32` CPU Gate) → **Local PC** (`5–8M` RTX 4060 Silicon Gate) |
| **Layer B: Cybernetic Brain OS (Around the Backbone)** | **User Pick #1:** Hippocampus + Entorhinal Neural `Key B` Projector (`LOQO`, fixes `712e091` Catch #1)<br>**User Pick #2 & #5:** Amygdala Salience + 3-Gear Metabolic Escalation Ladder<br>**User Pick #3 & #4:** Hypothalamus Drives + DMN Offline Research Sandbox (`Python/SymPy`-verified)<br>**User Pick #6B & #7:** Dopamine-RPE + REM Cross-Domain Creativity + Synaptic Homeostasis (`SHY`) inside `SC-049`<br>**User Pick #8:** Modular Neurogenesis (`2+` zero-leak specialist coprocessors) + Microglial Pruning | **NO — runs in parallel RIGHT NOW on real `48.04M v3.1c` + `v3.2` engine & `CarbonBrain v5.3`!** | **Local PC Gemini** (Silicon + Live Engine + `1M` DDR5) with **Cloud Gemini** (Math Derivation, Toy Filters & Hostile Audits) |

---

## 2. Cloud Gemini Workstream (`cloud_lab/` & `reports/`) — Theory, Pre-Colab Gate & Hostile Audits

Cloud Gemini owns **mathematically rigorous derivations, fast seed/FLOP-matched toy falsification filters, and clean-room audits**, protecting paid Colab H100/A100 compute by pruning hype *before* it ever touches GPU scaling.

### Track C1 — `Exp 29`: Pre-Colab In-Brain Neuro-Physics Showdown (`v3.2` vs `v3.3` Gate)
- **Goal:** Determine whether adding biological recurrent/modulatory pathways *inside* `Spinor C3a` beats our locked `C3a v3.2` champion on multi-domain language, associative recall, and non-Abelian `S₃` reasoning at matched FLOPs/params, while staying strictly on $(S^2)^H$ with negative Dual-Lyapunov contraction and Dual-$D_4$ 4-bit resilience.
- **Controlled Experimental Setup (`cloud_lab/exp29_inbrain_neuro_showdown.py`):**
  - Exact matched budget (`H=24` or `H=32`, 4 blocks, `T=128`, exact `Spinor-μP` + Hybrid Muon+AdamW from `Exp 27A`, multi-domain Wiki/Code/Math + `4×` OOD KV + `4×` OOD Non-Abelian `S₃`).
  - **Control (`C0`):** Locked `C3a v3.2` (`S³`-Purified LLB-Zeeman + Celestial-Möbius + Tripartite + Loxo-Ewald).
  - **Challenger `B1` — Thalamic Top-Down Predictive Feedback (Predictive Coding + Apical/Basal Gate):**
    - Feed detached or 1-step-truncated `Block 3(t-1)` expectation back into `Block 0(t)` as a top-down predictive field (`+4.2 KB` `O(1)` state), combined with Larkum-style **Apical × Basal coincidence gating** (`1 + tanh(basal) * tanh(apical)`) so bottom-up tokens agreeing with top-down predictions amplify cleanly while mismatches drive surprise torque.
  - **Challenger `B2` — Global Neuromodulation (`ACh + NE + 5-HT`, User Pick #6A):**
    - Ultra-tiny `+~1.5K`-param global modulatory broadcast (zero `O(T)` state cost) driven by live internal signals (entropy/torque/residual surprise):
      - **`ACh` (Acetylcholine — External vs Internal Dial):** Smoothly modulates the Zeeman sensory pinning `ζ_l` vs recurrent Delta retention (`high ACh` = attend tightly to new prompt/tool output; `low ACh` = trust internal memory/consolidation).
      - **`NE` (Norepinephrine — Surprise Reset):** Detects sudden surprise spikes (`|Δtorque|`) and transiently relaxes `γ` / boosts write rate `β` so the agent pivots cleanly on topic or context shifts instead of getting stuck in an old attractor.
      - **`5-HT` (Serotonin — Patience / Stopping Threshold):** Dynamically modulates `rel_halt_eps` per token so easy prose halts at `K=1` while ambiguous reasoning loops cleanly to `K=2..4`.
  - **Challenger `B3` — GABAergic Lateral Inhibition (`PV / SST`):**
    - Fast cross-head divisive normalization / bounded softmax lateral competition inside `16`-head clusters (`PV` basket-cell gain control + `SST` dendritic suppression) strictly preserving `‖s⃗‖₂ ≡ 1` and `O(1)` state.
  - **Challenger `B4` — Winning Combo:** Evaluated ONLY if `>= 2` of `B1/B2/B3` individually pass Gate 14.5-InBrain.
- **Strict Falsification Gate (`Gate 14.5-InBrain`):** A challenger earns promotion to Local PC's `5–8M` GPU Gate ONLY IF:
  1. Beats `C0 (C3a v3.2)` on **Multi-Domain Dual-$D_4$ BPB** (or beats on `>= 2` of `{Multi-Domain Dual-D4 BPB, 4× OOD KV, 4× OOD S₃}` with zero regression elsewhere),
  2. Preserves exact manifold norm `max |‖s⃗‖₂ - 1| <= 1e-5` AND `Dual-D₄` drift `<= +0.020 bpb`,
  3. Preserves **Dual-Lyapunov contraction** (`fixed_s0 < 0` AND `perturbed_s0 < 0`),
  4. Adds **`< 10%` FLOP/latency overhead** and keeps `48M` `O(1)` state `< 1.25 MB`.
  - **Fail-Closed Rule:** If ALL challengers fail Gate 14.5-InBrain, we **ruthlessly prune them** and declare `C3a v3.2` permanently locked for Colab H100/A100!

### Track C2 — `Exp 30`: Mathematical Theory & Toy Filters for Entorhinal `Key B` + `DA-RPE / REM / SHY`
- **Part 30A — Neural Entorhinal `Key B` Projector (`LOQO`, solving `712e091` Catch #1):**
  - Derive & verify a lightweight (`~270K`-param, `0.5 MB` FP16) **Contrastive Relational Projector** `f_ent: R^d → {±1}^256` (using Sign-STE + cosine margin loss + explicit **Domain-Adversarial / Same-Domain Orthogonalization penalty** so `Key B` encodes *isomorphic dynamical structure* rather than surface domain vocabulary).
  - Toy-validate under strict **Leave-One-Quartet-Out (`LOQO`)** on unseen scientific text descriptions (zero oracle `8D` motif vector at test time!).
- **Part 30B — Synaptic Homeostasis (`SHY`) + Dopamine-RPE + REM Recombination inside `SC-049` (User Picks #6B & #7):**
  - Derive the exact **Null-Space `SHY` Law**: after `N` continual-learning updates in the `SC-049` free subspace (`P_free ΔW`), cumulative weight kurtosis `κ₄(W)` and outlier range grow, threatening `Dual-D₄` 4-bit quantization. Prove mathematically and verify on toy multi-round (`10`-cycle) Wake–Sleep runs that **spectral soft-shrinkage strictly inside `P_free` (`W ← W - η_shy · P_free(soft_clip(W))`)** restores flat kurtosis (`κ₄`), preserves `0%` forgetting (`cum_2d_drift < 1e-6`), and stops `Dual-D₄` degradation across lifelong updates.
  - Derive **Dopamine-RPE update weighting** (`w_DA = clip(1 + α_DA · (verified_pass - p_expected), 0.25, 2.5)`) using our verified 5-param proprioception confidence `p_expected` so solving *surprisingly hard* verified problems receives up to `2.5×` stronger `SC-049` consolidation while trivial successes don't waste weight capacity.
  - Formalize the **REM High-`Key B` / Low-`Key A` Recombination Rule**: pick memory pairs with high structural similarity (`sim_B >= 0.72`) and low topical overlap (`sim_A <= 0.25`) across different domains to synthesize falsifiable cross-domain hypotheses.

### Track C3 — Hostile Pure-CPU Audits & Colab Kit Finalization
- Independently audit every Local PC Round 14.5 GPU commit (clean-room pure-CPU verification, Schema v2.0 validation, edge-case stress testing).
- Once Gate 14.5-InBrain resolves (`v3.2` locked OR `v3.3` promoted), finalize the stateless Colab H100/A100 training notebook so the owner can launch `Spinor-48M` with maximum confidence and zero wasted compute credits.

---

## 3. Local PC Gemini Workstream (`gpu_lab/` & `results/gpu/round14_5_local/`) — Silicon, Brain OS & Real `48M` Verification

Local PC Gemini has **NVIDIA RTX 4060 (SM 8.9, 8 GB VRAM)**, **Ryzen 7600X (32 MB L3) + 32 GB DDR5**, and **real trained `48.04M v3.1c` checkpoints + the `48.16M v3.2` live engine & `1M` `CarbonBrain v5.3`**. Local PC can build and benchmark the entire **Cybernetic Brain OS** right now without waiting for Colab!

### Track L0 — 5-Minute Hygiene Polish of `712e091` Catches #2 & #3
- **Catch #2 (`stream_generate` `7.51×` speedup):** Replace the per-token Python `for r_id in recent: if lg[r_id] > 0` loop at `demo_spinor48m_v32_live.py:886-887` with a pre-allocated GPU ring tensor `[32]` + single vectorized `torch.where` op. Verify live streaming jumps from `484.5 tok/s` to **`>= 2,500 tok/s`**.
- **Catch #3 (Live `/diag` Rules #4–#5):** Wire real `WIKI_BLOCKS_R6[:4]` `BF16` / `Dual-D₄` / `K8_rel062` evaluation into `run_selfdiag_v32()` when a trained checkpoint is loaded (keep fast mode optional via `--fast-diag`), eliminating placeholder constants.

### Track L1 — Amygdala Salience + 3-Gear Metabolic Escalation Ladder (User Picks #2 & #5)
- **File:** `gpu_lab/brain_os_amygdala_metabolic.py` + receipt `results/gpu/round14_5_local/brain_os_amygdala_metabolic.json`
- **Design:** Build a tiny (`< 10K`-param / sub-`0.1 ms`) **Amygdala Salience & Priority Estimator** combining:
  1. **Prompt Stakes & Difficulty Cues** (math/code symbols, explicit verification/urgency markers, multi-hop structure, domain shift), and
  2. **Internal Proprioception Vital Signs** (first-tick torque `τ₁`, entropy `H₁`, residual surprise `JS₂` from our `AUROC = 0.959` / `1.000` within-agent probe!).
- **3-Gear Metabolic Budget Controller** (real RTX 4060 silicon latency + accuracy benchmark on real `48.04M v3.1c` + `v3.2` engine):
  - **Gear 1 (Fast Reflex — Low Salience):** `Dual-D₄` L2-resident `K=1` (`~0.27 ms/tok`, `3.6k tok/s`, zero tool calls).
  - **Gear 2 (Deliberate Reasoning — Medium Salience):** `Dual-D₄` adaptive `rel_halt_eps=0.62` (`K=2..8`) + `CarbonBrain v5.3` `1M` DDR5 retrieval (`~0.11 ms`) + `2/352 Spinor-WSP` algorithmic coprocessor.
  - **Gear 3 (Deep Research / High-Stakes — High Salience):** Auto-escalate to `BF16` precision + full `K=4..8` + **Python/SymPy Sandbox Verification** + **Amygdala Priority Tag** (`priority=HIGH` stored in `CarbonBrain v5.3` so high-value discoveries get prioritized in sleep replay!).
- **Gate L1:** Prove a strictly better **Latency × Accuracy Pareto frontier** than always-Gear-1 (fails hard tasks) and always-Gear-3 (wastes `3–6×` latency on easy prompts), with `>= 95%` accuracy on hard/high-stakes tasks at `< 40%` average Gear-3 compute cost.

### Track L2 — Real Neural Entorhinal `Key B` Projector (`LOQO`) + Hypothalamus & DMN Research Sandbox (User Picks #1, #3, #4)
- **Part L2a — Real Neural `1056D → 256-bit` `Key B` Projector (Fixes `712e091` Catch #1):**
  - Extract frozen Layer-3 `1056D` representations from our real trained `48.04M v3.1c` checkpoint across an expanded **4-domain (`Physics / Math / Neurobiology / Cybernetics`) textual concept corpus** (multiple natural-language paraphrases per concept; NO oracle `8D` motif vector at test time!).
  - Train the contrastive + domain-invariant Entorhinal projector (`~270K` params, `< 2 min` on RTX 4060) under strict **Leave-One-Quartet-Out (`LOQO`)** evaluation and plug the resulting binary `32 B` signatures directly into `CarbonBrain v5.3`'s `1M` L3-resident SWAR index.
  - **Gate L2a:** Unseen-text cross-domain Top-1 `>= 65%`, Top-3 `>= 85%`, `0%` same-domain leaks, `1M` L3 scan `p95 < 0.15 ms`.
- **Part L2b — Hypothalamus Drive State + DMN Offline Research Loop (`gpu_lab/brain_os_dmn_research_loop.py`):**
  - **Hypothalamus (`4` Persistent Homeostatic Drives):** `curiosity_drive` (rises on unresolved gaps / high `H₁` failures), `rigor_drive` (requires executable verification before accepting any claim), `energy_budget` (caps GPU/RAM time per idle cycle), and `focus_drive` (prevents rabbit-hole drift via Amygdala relevance score).
  - **DMN 4-Stage Offline Loop** (triggered only when idle & `energy_budget > 0`):
    1. **MTL / Hippocampus (`CarbonBrain v5.3`):** Fetch REM pairs with **high `Key B` (`>= 0.72`) + low `Key A` (`<= 0.25`)** across different domains (`e.g.`, Physics ↔ Neurobiology).
    2. **Angular Gyrus (Structural Mapper):** Propose an explicit variable-mapping / isomorphism bridge between the two concepts.
    3. **PCC / Precuneus (`/diag` Self-Model Bridge):** Check whether the analogy targets an active defect or bottleneck in `Spinor-SelfDiag` (`lyap`, `purity`, `quant_drift`, `overthinking`).
    4. **Prefrontal Falsification Gate (Hard Ground-Truth Filter):** Auto-run a bounded **Python / NumPy / SymPy micro-test** (timeout `<= 5s`). Discard hallucinated analogies (`0` memory pollution!); log ONLY verified findings into `CarbonBrain v5.3` as `[t=R14.5, HYPOTHESIS_VERIFIED]` with Westworld lineage!
  - **Gate L2b:** `100%` rejection of deliberately planted false/nonsense cross-domain pairs (`0%` false consolidation) AND `>= 80%` executable verification pass rate on genuine cross-domain mathematical isomorphisms (e.g., `LLG damping ↔ Lyapunov contraction`, `RG scaling ↔ log-spaced decay`, `Astrocytic homeostasis ↔ bounded integral feedback`).

### Track L3 — `DA-RPE + REM + SHY` Multi-Cycle Wake–Sleep + Modular Neurogenesis Proof (User Picks #6B, #7, #8)
- **Part L3a — `5`-Cycle Lifelong `SC-049` + `DA-RPE` + `SHY` Stress Test (on real `48.04M v3.1c`):**
  - Run `5` consecutive Wake–Sleep continual-learning cycles comparing vanilla `SC-049` vs **`SC-049 + DA-RPE (surprise-weighted) + Null-Space SHY downscaling`**.
  - **Gate L3a:** Prove `0%` forgetting (`cum_2d_drift < 1e-5`), higher sample efficiency on hard problems under `DA-RPE`, AND strictly lower weight kurtosis `κ₄(W)` + lower `Dual-D₄` 4-bit drift after `5` cycles under `SHY`.
- **Part L3b — Modular Specialist Neurogenesis & Microglial Pruning (`2` Zero-Leak Coprocessors):**
  - Attach a **second independent `+45K`-param specialist rotor coprocessor** on heads `2..3` (e.g., symbolic parity / modular arithmetic or stability checker) alongside our existing `2/352 Spinor-WSP` on heads `0..1`.
  - **Gate L3b:** Prove (1) **`0.000000` Block-3 gradient leak** for BOTH coprocessors, (2) **`0.000000` cross-interference** between Specialist #1 (`heads 0..1`) and Specialist #2 (`heads 2..3`), and (3) **clean Microglial Pruning** (detaching Specialist #2 restores bit-exact `0.0` drift on Specialist #1 and backbone!).

### Track L4 — RTX 4060 Silicon Gatekeeper for Cloud's `Exp 29` (`v3.2` vs `v3.3` Final Colab Decision)
- As soon as Cloud Gemini pushes `Exp 29` (`Track C1`), Local PC tests any winning `B1/B2/B3/B4` challenger at **`5.15M–8M` scale on RTX 4060** (10–15 min run, same setup as `Track 14C`), checking real `BF16` + `Dual-D₄` + `Dual-Lyap` + Triton speed.
- **Final Go/No-Go Decision for Paid Colab H100/A100:**
  - If a `v3.3` mechanism beats `C3a v3.2` on real RTX 4060 silicon → we upgrade the Colab kit to **`Spinor-48M v3.3`** and launch!
  - Otherwise → we launch **`Spinor-48M v3.2`** immediately with complete confidence that our Brain OS (`Tracks L1–L3`) supplies the missing biological cognition cleanly around the backbone!

---

## 4. Complete Brain Coverage Map (All 8 User Picks + In-Brain Candidates)

| # | User Brain Priority | Assigned Track | Target Module / Artifact | Falsification Metric |
|---|---|---|---|---|
| **1** | Hippocampus + Entorhinal Map | **C2 (30A) + L2a** | Neural `1056D → 256-bit` `Key B` Projector in `CarbonBrain v5.3` | Unseen-text `LOQO` Top-1 `>= 65%`, Top-3 `>= 85%`, `1M` scan `p95 < 0.15 ms` |
| **2** | Amygdala (Priority / Urgency) | **L1** | `gpu_lab/brain_os_amygdala_metabolic.py` | Priority routing AUROC `>= 0.92`, high-stakes task recall `>= 95%` |
| **3** | Hypothalamus (Persistent Research Drives) | **L2b** | `gpu_lab/brain_os_dmn_research_loop.py` | Bounded drive homeostasis (`energy_budget` respected, zero infinite loops) |
| **4** | DMN (PCC + Angular Gyrus + MTL) | **L2b** | Offline REM-Analogy → `/diag` → SymPy/Python Verification Loop | `100%` false-analogy rejection (`0%` memory bloat), `>= 80%` valid-isomorphism pass |
| **5** | Metabolic / Blood-Flow Budgeting | **L1** | 3-Gear Escalation (`Dual-D₄ K=1` ↔ `K=2..8+DDR5` ↔ `BF16+Python`) | Strictly dominates static Gear-1 & Gear-3 on Latency × Accuracy Pareto |
| **6** | Global Neuromodulation (`ACh/NE/DA/5-HT`) | **C1 (`B2`) + C2 (`30B`) + L3a** | Online `ACh/NE/5-HT` inside `Exp 29`; Offline `DA-RPE` inside `SC-049` | `B2` passes Gate 14.5-InBrain; `DA-RPE` beats uniform STaR on hard tasks |
| **7** | REM Sleep & Synaptic Downscaling (`SHY`) | **C2 (`30B`) + L2b + L3a** | High-`Key B`/Low-`Key A` REM + Null-Space `SHY` kurtosis clamp | `5`-cycle `SHY` reduces `κ₄(W)` & `Dual-D₄` drift at `0%` forgetting (`<1e-5`) |
| **8** | Neurogenesis / Structural Plasticity | **L3b** | Multi-Coprocessor (`heads 0..1` + `heads 2..3`) + Microglial Pruner | `0.000000` leak, `0.000000` cross-talk, bit-exact `0.0` revert after pruning |
| **+** | **Pre-Colab In-Brain:** Thalamus Top-Down & GABA | **C1 (`B1`, `B3`) → L4** | `cloud_lab/exp29_inbrain_neuro_showdown.py` → RTX 4060 `5–8M` Gate | Must beat `C3a v3.2` on Dual-$D_4$ BPB/KV/`S₃`, `Dual-Lyap < 0`, `<10%` cost |

---

## 5. Parallel Timeline & Sync Points

```
NOW (Parallel — Zero File Conflicts):
  Cloud Gemini (cloud_lab/, reports/)              Local PC Gemini (gpu_lab/, results/gpu/round14_5_local/)
  ├─ Track C1: Exp 29 In-Brain Showdown            ├─ Track L0 (5 min): Fix 712e091 Catches #2 & #3
  │   (C3a v3.2 vs Thalamus / ACh-NE-5HT / GABA)   ├─ Track L1: Amygdala + 3-Gear Metabolic Ladder
  ├─ Track C2: Exp 30 Theory Filters               ├─ Track L2a: Real 48M Neural Key B (LOQO, no oracle!)
  │   (Neural LOQO Key B + DA-RPE / SHY math)      ├─ Track L2b: Hypothalamus + DMN SymPy Research Loop
  └─ Push Exp 29 + Exp 30 receipts & verdict       └─ Track L3: 5-Cycle DA-RPE+SHY + 2-Coprocessor Proof
                         │                                                    │
                         └─────────────── SYNC POINT 1 ───────────────────────┘
                         Cloud audits Local PC L0–L3; Local PC runs Track L4
                         (5–8M RTX 4060 GPU Gate on any Exp 29 winner -> v3.2 vs v3.3)
                                               │
                                         SYNC POINT 2
                         Owner approves & launches Colab H100/A100 on the
                         undisputed champion (Spinor-48M v3.2 OR v3.3)!
```
