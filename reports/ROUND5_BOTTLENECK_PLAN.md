# Round 5 Master Research Plan — Theoretical & Architectural Breakthroughs to Eliminate All Remaining Bottlenecks

**Authors:** Cloud Gemini (Theory, New Physics/Math, Toy-Scale Falsification Filters) & Local PC (RTX 4060 SM 8.9 Triton Kernels, GPU Scaling, DDR5 Systems)  
**Status:** Proposed Master Plan — Written & Pushed Ahead of Round 5 Execution  
**Repo Ownership Lock:** Cloud writes strictly to `cloud_lab/` and `reports/`; Local PC writes strictly to `gpu_lab/` and `results/gpu/`.  
**Coordination Lock:** Local PC finishes **Round 4 Track 4B** (`28M CarbonBrain v3-Fast + ~5 GiB DDR5`) first so Round 4 closes cleanly; Cloud immediately begins executing Round 5 theoretical filters (`Exp 14 → Exp 17`) in parallel and hands off **only Gate-passed breakthroughs** for Local PC to scale on silicon.

---

## 0. Post-Track-4A/4C Ground Truth: What Is Solved vs. What Bottlenecks Remain

Local PC's Track 4A (`c81b84e`) and Track 4C (`eca391e`) commits fundamentally changed the landscape of this project:

- **Solved (Track 4A Gate PASSED):** Five custom register-resident SM 8.9 Triton kernels (`19×–52×` micro-speedups; `fwd ≤ 1.25e-6`, `bwd ≤ 1.05e-5`, `|‖s‖ - 1| ≤ 3.6e-7`) slashed `12M su2_hybrid_v2` training VRAM `2.72×` (`2,537 MB → 932 MB`) and made real on-silicon 4-bit (`PC/PTk-W4A4`) **`su2_ewald_v2` (`254.9k tok/s`) `2.7×–3.3×` faster** and **`su2_hybrid_v2` (`128.6k tok/s`) `1.37×–1.67×` faster** than both `ALiBi-GPT` (`93.8k`) and `Flat-Gated-DeltaNet` (`77.2k`) at `T=2048`!
- **Solved (Cloud Theory `7cf19ab`):** Proved exact Bloch-sphere uniformity ($S_{\text{act}}=\sqrt{3}=1.73$, $\kappa_4=-1.20$, `22.9 dB` 4-bit SQNR), the SmoothQuant channel-migration impossibility floor ($S_{\text{resid}}=10.7–11.2$ on flat models), the multi-tick $K=1 \to 32$ 4-bit contraction tube, and **Renormalization-Group (RG) Timescale Separation** ($\lambda \ge \lambda_{\min}$ curing `4×` MQAR from `13.5% → 87.4%` with zero extra FLOPs).

### The Five Concrete Bottlenecks Round 5 Attacks Directly

| ID | Bottleneck (Verified by Track 4A & 4C Data) | Root Cause | Round 5 Theoretical Attack |
|---|---|---|---|
| **B1** | **`3.9×` FLOP Tax + Pure-FP32 Gap (`1.704` vs `1.641`)** | `su2_hybrid_v2` loops `1` `12M` layer `K=4` times (`93.56M FLOPs/tok` vs `24.00M` for 4-layer flat models — `3.90×` reuse!) and lacks multi-layer abstraction (`in_fuse` alone is `51%` of FLOPs!). On `T=1024` linear-only `PC/PTk-W4A4`, flat's FP32 lead nearly tied Spinor (`1.725` vs `1.726`). | **Track 5A (`Exp 14`):** Stacked-Loop Gauge-Equivariant Manifolds (`L×K` blocks, `1.0×–2.0×` FLOPs, sphere-to-sphere transport, zero LayerNorm) + Hopf-Amplitude ($S^2 \times [-1,1]$) expressivity test. |
| **B2** | **Fixed Thinking Cost (`K=4` on Every Token)** | Spends identical compute on filler bytes (`"the"`, `" "`) and hard reasoning/entity steps. | **Track 5B (`Exp 15`):** Physics-Native **Torque-Triggered Adaptive Halting (`Spinor-ACT`)** using free Larmor torque $\tau_t^{(k)} = \|s_t^{(k)} \times H_{\text{eff},t}^{(k)}\|_2$. |
| **B3** | **Encyclopedia Paraphrase Blindness (`CarbonBrain`)** | Exact suffix hash in DDR5 acts like ultra-fast `Ctrl+F`: `0%` recall when facts are paraphrased, plus static neural/DDR5 blending weight. | **Track 5C (`Exp 16`):** **Spherical SimHash Semantic DDR5 (`CarbonBrain v4`)** (`64`-bit Goemans-Williamson LSH on native unit spinors $s_t \in (S^2)^H$) + **Torque-Gated Uncertainty Routing**. |
| **B4** | **`~4×` Byte-Reading Tax & Path to Fluent Open Models** | Raw UTF-8 byte prediction burns `~4×` more steps than subword tokens and lacks a bridge to real `135M–1B` open-weight knowledge. | **Track 5D (`Exp 17`):** Subword BPE tokenization + **Geometry-Preserving "Sphere Transplant" Distillation** (KL + normalized-direction CKA/Cosine alignment from flat Teacher → Stacked 4-bit Spinor Student). |
| **B5** | **Continuous-PDE Closed-Loop 4-Bit Blowup (Track 4C Wave2D)** | Track 4C proved `su2_overdamped_bg` hits $\lambda_L = -0.521$, monotonically refines `K=2 → 16` on `64²` Poisson, and beats `D4-CNN` `2×` in 4-bit (`0.328` vs `0.616`), **but** all models blew up on 32-step closed-loop Wave2D `W4A4` (`rel_l2 = 1.7–3.5`) when the 2-channel continuous input/output boundary `(eta, vel)` was quantized to 15 discrete 4-bit levels. | **Track 5E (`Exp 14b` / Track 4C Audit):** Formalize & audit the **Boundary-Interface Precision Rule** (`< 0.5%` continuous `in_proj`/`readout` in `FP16/INT8`, `99.5%` interior spinor bulk in `W4A4`) + **Discrete Symplectic Energy Projection**. |

---

## 1. Track 5A — Breaking the `3.9×` FLOP Tax & Pure-FP32 Expressivity Gap (`Exp 14`)

### 1.1 Mathematical Formulation: Stacked-Loop Fiber-Bundle Flow (`Zero LayerNorm`)
A single-layer `12M` model looped `K=4` times executes $K \approx 4\times$ the MACs/token of an $L=4$ stacked baseline (`93.56M` vs `24.00M` FLOPs/tok in `results/gpu/track4a_step1_profile.json`) while forcing one shared weight set to handle low-level syntax, mid-level phrases, and high-level semantics simultaneously, always tethered to raw `h_ext = embed(x)`.

Instead, partition the exact same parameter budget $P$ into **$L$ distinct Spinor-LLG blocks**, each relaxed for **$K$ contractive ticks** (`total depth D = L × K`, `FLOP reuse ≈ K` instead of `4`!):

- **Linking Geometry A — Geodesic Parallel-Transport Flow (`geo_chain`):**
  Block $l \in \{1, \dots, L\}$ inherits the exact Bloch-sphere state $s^{(l,0)} = s^{(l-1,K)} \in (S^2)^H$ from block $l-1$ and relaxes under its own distinct effective Hamiltonian $H_{\text{eff}}^{(l)}(s; A^{(l)}(s), h_{\text{ext}}^{(l)})$, where $h_{\text{ext}}^{(l)} = \mathrm{Linear}_{\text{anchor}}^{(l)}(s^{(l-1,K)})$ (or zero-param residual tether $s^{(l-1,K)}$!).
  - **Zero LayerNorm / RMSNorm between blocks:** Every inter-block boundary tensor is ALREADY on $(S^2)^H$, preserving exact Theorem 2 Bloch-sphere moments ($S_{\text{act}} = \sqrt{3} = 1.73$, $\kappa_4 = -1.20$, `22.9 dB` 4-bit SQNR) at EVERY layer $l = 1 \dots L$!
  - **Hierarchical Specialization + RG Multi-Scale Allocation:** Early blocks (`l=0,1`) can emphasize fast UV/mesoscopic Ewald + local syntax (`lam_min = 0.15`), while deep blocks (`l=2,3`) emphasize IR Delta-Rule + $SU(2)$ Gauge state tracking!
- **Linking Geometry B — Compact Hopf-Amplitude Modulation (`hopf_amp`, Falsifiable Hypothesis!):**
  In Sprint 3 (`Exp 8`), naive 4D $S^3$ complex spinors lost to 3D $S^2$ at param parity. Could the remaining `-0.06 bpb` FP32 gap vs. flat models come from pure $S^2$ forcing every head to have identical amplitude $\|s_h\| = 1$ (no soft feature-gating / "off" state per head)?
  Test equipping each spinor with a **bounded scalar amplitude** $r_h \in [0, 1]$ ($m_h = r_h s_h \in \mathbb{B}^3$, the closed unit 3-ball: $\|m_h\|_2 \le 1$, strictly sub-Gaussian compact support!) vs. pure $S^2$ (`r_h ≡ 1`). If it helps FP32 *without* raising `S_resid` above `3.5`, keep it; if it adds nothing or hurts 4-bit, discard it ruthlessly!

### 1.2 Cloud CPU Toy Experiment (`cloud_lab/exp14_stacked_loop_flop_parity.py`)
At strict **`< 0.4%` parameter parity** (`160K` Byte-LM + `46K` $S_3$ & 4-Query MQAR) AND exact logged **MACs/token** (`1.0×` vs `2.0×` vs `3.9×` reuse), compare:
1. `su2_1x4_loop` — Current `fast_50_25_25` + RG `lam_min` (`L=1, K=4`, `~3.9×` FLOPs — Round 4 reference)
2. `su2_2x2_stack` — **`L=2` distinct blocks × `K=2` ticks** (`~2.0×` FLOPs — hybrid stacked + contractive loop!)
3. `su2_4x1_stack` — **`L=4` distinct blocks × `K=1` tick** (`~1.0×` FLOPs — **EXACT FLOP parity** with 4-layer `Flat-DeltaNet` & `ALiBi-GPT`!)
4. `su2_2x2_hopf` — `L=2, K=2` with compact unit-ball amplitude $m_h = r_h s_h \in \mathbb{B}^3$ (ablation!)
5. `flat_deltanet_4x1` & `alibi_gpt_4x1` — Exact `160K` / `46K` flat rivals (`1.0×` FLOPs) under identical training recipe!

### 1.3 Gate 5A — Strict Falsification Criteria
- **Pass:** Either `su2_2x2_stack` (`2.0×` FLOPs) or `su2_4x1_stack` (`1.0×` FLOPs) must:
  1. Cut MACs/token by **`>= 1.8×`** vs. `su2_1x4_loop`,
  2. Beat `su2_1x4_loop` on `160K` Byte-LM `4×` FP32 BPB AND close **`>= 40%`** of the FP32 gap against `flat_deltanet_4x1`,
  3. Preserve **`>= 95%`** `1×` $S_3$ and **`>= 85%`** `4×` MQAR (with RG `lam_min`), AND
  4. Beat `flat_deltanet_4x1` outright on zero-calibration `PC/PTk-W4A4` (`ΔBPB <= +0.015`, SmoothQuant lower bound $S_{\text{resid}} \le 3.5$)!
- **Projected Silicon Payoff (Local PC RTX 4060):** If `su2_2x2_stack` or `su2_4x1_stack` passes Gate 5A, combining it with Local PC's Track 4A Triton kernels immediately lifts `12M` `su2_hybrid` `PC/PTk-W4A4` from `128.6k` → **`~230k–380k tok/s`** (`3×–5×` faster than `Flat-DeltaNet` on real silicon!) AND halves `28M` training time!

---

## 2. Track 5B — Breaking Fixed Thinking Cost via Torque-Triggered Adaptive Halting (`Exp 15`)

### 2.1 Mathematical Formulation: Physics-Native `Spinor-ACT`
Standard Adaptive Computation Time (ACT) adds an ad-hoc sigmoid pondering head that has to learn from scratch when to stop. In overdamped Cayley-LLG, every token $t$ at every tick $k$ ALREADY obeys a physical equilibrium condition:

$$\tau_t^{(k)} := \left(\frac{1}{H}\sum_{h=1}^{H} \left\|s_{t,h}^{(k)} \times H_{\text{eff},t,h}^{(k)}\right\|_2^2\right)^{1/2} \to 0 \iff s_t^{(k)} \text{ has converged to its fixed point!}$$

Define the **physics-native halting probability** directly from torque equilibrium:

$$h_t^{(k)} = \sigma\!\left(\kappa_{\text{halt}}\,(\theta_{\text{halt}} - \log(\tau_t^{(k)} + \epsilon))\right), \qquad R_t^{(k)} = 1 - \sum_{j=1}^{k-1} p_t^{(j)}, \qquad p_t^{(k)} = \min\!\left(h_t^{(k)}, R_t^{(k)}\right),$$

with total loss $\mathcal{L} = \mathcal{L}_{\text{task}} + \lambda_{\text{ponder}}\,\mathbb{E}_t[K_t] + \lambda_{\text{fp}}\,\mathbb{E}[\tau^2]$. At inference, token $t$ **hard-exits** (freezes $s_t$ and skips `in_fuse`/`out_field`/`linear_ex` GEMMs!) the instant $\tau_t^{(k)} < \tau_{\text{thresh}}$!

### 2.2 Cloud CPU Toy Experiment (`cloud_lab/exp15_torque_adaptive_halting.py`)
Test on two benchmarks designed to separate easy vs. hard tokens:
1. **Mixed-Difficulty Algorithmic Stream:** Sequences interleaving trivial filler/copy spans with hard $S_3$ non-Abelian resets & MQAR query tokens — verifying whether torque $\tau_t^{(k)}$ *automatically* halts filler tokens at `K=1–2` while holding query/group tokens to `K=4–6`!
2. **160K Byte-LM Adaptive Depth Curve:** Sweep $\tau_{\text{thresh}}$ to plot the exact **BPB vs. Average Ticks $\bar{K}$ Pareto frontier** (`K=1..6`), measuring Pearson correlation $r(\text{token cross-entropy}, K_t)$!

### 2.3 Gate 5B — Strict Falsification Criteria
- **Pass:** Hard torque-threshold early-exit achieves **`>= 30%` average tick reduction** (e.g., $\bar{K} \le 2.8$ vs fixed $K=4$) at **`<= +0.010 bpb`** Byte-LM cost (or `<= 1%` accuracy drop on mixed algo), AND hard/high-entropy tokens provably consume **`>= 1.5×` more ticks** than easy filler tokens ($r > 0.35$)!
- **Fail / Pivot:** If per-token torque correlates poorly with linguistic difficulty (e.g., all tokens settle at the same rate), document honestly and test a 1-linear-head learned halt gate on $s_t$ as a control before asking Local PC to write a dynamic-`K` Triton mask kernel.

---

## 3. Track 5C — Breaking Encyclopedia Paraphrase Blindness (`Exp 16`: Spherical SimHash Semantic DDR5 `CarbonBrain v4`)

### 3.1 Mathematical Formulation: Zero-Overhead Unit-Sphere Semantic Memory + Torque Routing
`CarbonBrain v2/v3`'s Numba suffix hash in DDR5 achieves `~5M B/s` exact-match retrieval with zero hallucination, **but** fails completely whenever a query paraphrases the indexed text (*"Albert Einstein published general relativity in 1915"* vs. *"What year did Einstein release his gravity theory?"*).

Because every `Spinor-LLG` state $s_t \in (S^2)^H$ ALREADY lives on a unit hypersphere of exact radius $\sqrt{H}$ (zero outlier channels, uniform angular distribution!), it is **natively compatible with Spherical Locality-Sensitive Hashing (Goemans–Williamson SimHash)**:

1. **64-Bit Spherical Concept Key (Zero Learned Params!):** Fix an orthogonal random projection matrix $P \in \mathbb{R}^{B \times 3H}$ ($B = 64$ or $4 \times 16$-bit multi-probe tables!). Compute $k_t = \mathrm{packbits}(\mathbf{1}[P s_t > 0]) \in \mathrm{uint64}$ (or `4` independent `uint16` band keys for multi-probe LSH with `O(1)` array lookup in DDR5!).
   - Collision probability depends purely on geodesic angle on the spinor manifold:
     $$\Pr[b_i(s_1) = b_i(s_2)] = 1 - \frac{1}{\pi}\arccos\!\left(\frac{\langle s_1, s_2 \rangle}{H}\right).$$
2. **Two-Tier Hybrid DDR5 Index (`CarbonBrain v4`):**
   - **Tier 2A (Exact Suffix Hash):** Existing multi-order exact match (verbatim quoting, numbers, rare proper nouns).
   - **Tier 2B (Spherical Multi-Probe LSH Index):** Maps `4 × 16-bit` spherical hash bands → compact quantized spinor keys + next-token/value distributions stored in DDR5; top-$m$ bucket hits are cosine-reranked in CPU RAM (`< 0.5 ms` in Numba/C++!) to produce a semantic continuation distribution $p_{\text{sem}}$.
3. **Physics-Native Torque-Triggered Routing Gate:**
   Instead of a constant interpolation weight $\lambda_{\text{mem}}$, gate memory dynamically by the neural core's own **physical uncertainty** (Larmor torque $\tau_t$ + predictive entropy $H_{\text{ent}}$):
   $$\lambda_{\text{exact}}(t), \, \lambda_{\text{sem}}(t) = \mathrm{Gate}\!\left(\log(\tau_t + \epsilon), \, H_{\text{ent}}(p_{\text{neural}}), \, c_{\text{exact}}, \, c_{\text{sem}}\right).$$
   When the brain is confident ($\tau_t \to 0$, low entropy), it trusts neural reasoning; when unsettled (high torque, high entropy, unfamiliar entity), it leans heavily on Tier 2A/2B DDR5!

### 3.2 Cloud CPU Toy Experiment (`cloud_lab/exp16_semantic_ddr5_carbonbrain_v4.py`)
Construct a controlled **Exact + Paraphrased Factual QA / Continuation Benchmark** (100% reproducible, zero data leakage!):
- Index a synthetic + WikiText-register knowledge base of facts (entities, dates, formulas, capitals, astrophysical constants) into BOTH Tier 2A (Exact Suffix) and Tier 2B (Spherical SimHash LSH using a trained `160K` `Spinor-LLG` encoder's $s_t$ states).
- Evaluate **4 systems** on (i) verbatim factual prompts, (ii) **paraphrased factual prompts** (where exact suffix overlap is deliberately broken!), and (iii) general non-factual prose (checking zero false-positive degradation!):
  1. Pure Neural `Spinor-LLG`
  2. `CarbonBrain v3` (Neural + Exact Suffix DDR5 only)
  3. `CarbonBrain v4-Static` (Neural + Exact + Spherical SimHash DDR5, static blend)
  4. **`CarbonBrain v4-Torque`** (Neural + Exact + Spherical SimHash DDR5 + Torque-Triggered Routing Gate!)

### 3.3 Gate 5C — Strict Falsification Criteria
- **Pass:** On paraphrased factual prompts where Exact-Suffix `CarbonBrain v3` gains `< 5%` over Pure Neural, `CarbonBrain v4-Torque` achieves **`>= +25%` Top-1 recall** (or `>= -0.25 bpb`), preserves `>= 98%` of Exact-Suffix accuracy on verbatim prompts, causes **`<= +0.005 bpb`** false-positive drift on non-factual prose, and runs in **`< 1 ms/query`** on CPU!

---

## 4. Track 5D — Breaking the `4×` Byte Tax & Bridging to Open-Weight LLMs (`Exp 17`: Subword Tokenizer + "Sphere Transplant" Distillation)

### 4.1 Mathematical Formulation: Geometry-Preserving Flat→Sphere Knowledge Distillation
Raw UTF-8 byte modeling costs `~3.8×–4.2×` more steps per English sentence than BPE subwords (`vocab = 32K–49K`), and training a `1B` model from scratch takes trillions of tokens (`~\$2k–\$5k` cloud compute). **Distilling an existing open-weight Transformer (`SmolLM2-135M`, `Qwen2.5-0.5B`, or `Llama-3.2-1B`) into a Stacked-Loop `Spinor-LLG` Student** using the Teacher's exact tokenizer is **`~100×–300×` cheaper** — AND we can prototype and prove the exact distillation loss on Cloud CPU first!

**Why Naive Hidden-State MSE Fails (Theorem 2 Corollary!):** A pre-trained flat Teacher has massive Euclidean outlier channels ($S_{\text{act}} = 50–100+$, $\kappa_4 \gg 100$). Minimizing $\|h_T^{(l)} - W s_S^{(l)}\|_2^2$ directly tries to force those outlier spikes into the Student's linear projections, destroying 4-bit immunity!

**The Geometry-Preserving "Sphere Transplant" Loss:** Strip the Teacher's toxic radial outlier magnitude *before* alignment by matching ONLY **unit-normalized representations / relational geometry (Linear CKA + Normalized Cosine Direction)** alongside temperature-scaled logit KL and fixed-point torque regularization:

$$\mathcal{L}_{\text{transplant}} = \alpha_{\text{KL}}\,T_{\text{temp}}^2\,\mathrm{KL}\!\left(\mathrm{softmax}(z_T / T_{\text{temp}}) \,\|\, \mathrm{softmax}(z_S / T_{\text{temp}})\right) + \alpha_{\text{CE}}\,\mathcal{L}_{\text{CE}}(z_S, y) + \alpha_{\text{geo}}\sum_{l=1}^{L}\left(1 - \cos\!\left(\mathrm{Norm}(h_T^{(l)}), \, \mathrm{Proj}(s_S^{(l)})\right)\right) + \lambda_{\text{fp}}\,\mathbb{E}[\tau^2].$$

Because $\mathrm{Norm}(h_T^{(l)})$ has bounded unit geometry and $s_S^{(l)} \in (S^2)^H$ stays strictly on the Bloch sphere, the Student inherits the Teacher's rich semantic/syntactic structure while **retaining `+0.01 bpb` zero-calibration 4-bit `W4A4` immunity**!

### 4.2 Cloud CPU Toy Experiment (`cloud_lab/exp17_subword_sphere_transplant.py`)
1. Train a clean **`4,096`-vocab BPE subword tokenizer** (simple deterministic byte-pair merge table on TinyShakespeare / WikiText prose) and verify `~3.5×` token compression vs. raw UTF-8 bytes!
2. Train a stronger **`600K` 4-layer Flat Transformer Teacher** on subword tokens (`FP32` strong, `PT-W4A4` collapses!).
3. Compare three parameter-matched **`250K` Stacked-Loop `Spinor-LLG` Students** (using Gate-5A winning `L×K` architecture!):
   - `student_scratch` (CE loss only from scratch)
   - `student_kl_only` (CE + Logit KL distillation)
   - **`student_sphere_transplant`** (CE + Logit KL + Normalized-Direction Geometric Alignment!)
4. Evaluate BOTH FP32 perplexity/BPB AND zero-cal `PT-W4A4` / `PC/PTk-W4A4` / `S_resid` — proving whether Sphere Transplant transfers flat-Teacher intelligence onto a `2.4×` smaller, 4-bit-immune Spinor Student!

### 4.3 Gate 5D — Strict Falsification Criteria
- **Pass:** `student_sphere_transplant` recovers **`>= 75%`** of the FP32 quality gap between `student_scratch` and the `2.4×` larger flat Teacher (and beats `student_kl_only` on held-out PPL/BPB), while keeping zero-cal `PC/PTk-W4A4` degradation **`<= +0.020 bpb`** (vs. `> +0.30 bpb` collapse on the Teacher!).
- **Local PC Round 5 Payoff (`\$0` on RTX 4060!):** Passing Gate 5D immediately unlocks distilling real **`SmolLM2-135M`** (or **`Qwen2.5-0.5B`**) into a **`30M–50M` Stacked Subword `Spinor-LLG` + `CarbonBrain v4` DDR5** right on Local PC's RTX 4060 — our first genuinely fluent, chat-capable, native 4-bit Spinor language model!

---

## 5. Track 5E — Continuous-PDE 4-Bit Interface Audit & Symplectic Projection (`Exp 14b` — Immediate Audit of Track 4C `eca391e`)

Local PC's Track 4C commit (`eca391e`) already proved that on 2D Poisson, `su2_overdamped_bg` hits $\lambda_L = -0.521$, monotonically refines `K=2 → 16` on `64×64`, and beats flat `D4-CNN` nearly `2×` in `PC/PTk-W4A4` (`0.328` vs `0.616`) — while revealing that quantizing the **2-channel continuous input/output boundary (`in_proj` & `readout`)** to 4 bits destroys 32-step closed-loop Wave2D rollouts on ALL models (`1.7–3.5`).

**Immediate Zero-GPU Cloud Audit on Local PC's Pushed Track 4C Checkpoints (`results/gpu/round4/track4c/*.pt`):**
1. Audit **Interior-Bulk `W4A4`** (`in_proj` and `readout` — `< 1%` of FLOPs! — kept in `FP16`/`INT8`, while `99%` of interior linear/conv layers run in `PT-W4A4` and `PC/PTk-W4A4`) across all 6 pushed Track 4C checkpoints (both 2D Poisson and 32-step Wave2D!).
2. Test **Discrete Symplectic Energy Projection** (normalizing Wave2D step energy $E(\eta_{t+1}, v_{t+1})$ softly within physical CFL bounds) on `su2_sympllg_bg` vs. `d4cnn_unburied_bg` under Interior-Bulk `W4A4`.
3. **Gate 5E:** Under Interior-Bulk `W4A4` (`99%` 4-bit), `su2_sympllg_bg` / `su2_overdamped_bg` stabilizes 32-step Wave2D rollout (`rel_l2_t32 < 0.45`, energy drift `< 50%` vs `12,478%` full-boundary blowup!) and beats `d4cnn_unburied_bg` on 4-bit long-horizon PDE rollouts!

---

## 6. Phased Execution Schedule & Zero-Conflict Cloud ↔ Local PC Handoff

| Phase | Cloud Gemini (`cloud_lab/`, `reports/`) | Local PC (`gpu_lab/`, `results/gpu/`) |
|---|---|---|
| **Now (Round 4 Closeout + 5.0)** | ✅ Push this plan (`reports/ROUND5_BOTTLENECK_PLAN.md`) first.<br>🔬 Run **Track 5E audit** on Track 4C checkpoints (`eca391e`, ~2 min) + **Exp 14 (`Track 5A` Stacked-Loop `L×K` & FLOP-Parity)**. | Finish **Round 4 Track 4B** (`28M CarbonBrain v3-Fast + ~5 GiB DDR5` on RTX 4060) and push to `origin/main`. |
| **Phase 5.1 (Cloud Audits 4B + Runs 5B/5C)** | 🔬 Independent hostile audit of Local PC's `28M` Track 4B checkpoints.<br>🔬 Run **Exp 15 (`Track 5B` Torque-Triggered `Dynamic K` Halting)** & **Exp 16 (`Track 5C` Spherical SimHash Semantic DDR5 `CarbonBrain v4`)**. | Review Gate 5A winner (`su2_2x2_stack` or `su2_4x1_stack`); implement Triton-fused Stacked `Spinor-LLG` in `gpu_lab/` (`1.0×–2.0×` FLOPs, targeting `250k–400k tok/s`!). |
| **Phase 5.2 (Cloud Runs 5D + Local Builds v4)** | 🔬 Run **Exp 17 (`Track 5D` Subword BPE + Sphere-Transplant Distillation Toy Proof)**.<br>📊 Publish `reports/round5_bottleneck_breakthroughs.md` + figures. | Build **Hybrid Exact + Spherical-SimHash DDR5 (`CarbonBrain v4`)** + optional Torque-Halting Triton kernel, then run **`SmolLM2-135M` / `Qwen2.5-0.5B` → `30M–50M` Subword Stacked `Spinor-LLG` Sphere-Transplant Distillation** on RTX 4060 (`\$0`)! |

---

## 7. Non-Negotiable Scientific Discipline (Carried Over From Rounds 1–4)
1. **Strict Parameter AND FLOP Accounting:** Every Round 5 experiment logs BOTH exact parameter spread (`< 0.5%`) AND exact MACs/token reuse factor (`1.0×` vs `2.0×` vs `3.9×`).
2. **Hostile-Referee Parity:** Every architectural claim is tested head-to-head against parameter-matched `Flat-Gated-DeltaNet` and `ALiBi-GPT` under identical data, steps, optimizer, and quantization modes (`FP32`, `PT-W4A4`, `PC/PTk-W4A4`, `S_resid`).
3. **Kill Bad Ideas Fast:** Any hypothesis that fails its Gate (`5A–5E`) — e.g., if Hopf-Amplitude fails to beat pure $S^2$, or if `4×1` loses too much contractive depth compared to `2×2` — is recorded honestly as a negative result and **never** handed to Local PC to waste GPU hours.
4. **Schema v2.0 Receipts:** Every Cloud & Local PC experiment emits validated `result_v2.json` receipts checked via `cloud_lab/receipt_v2.py --validate`.
