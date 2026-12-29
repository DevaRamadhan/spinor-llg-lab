# Spinor-LLG-Lab — Master Architecture & 5-Stage Roadmap (`Spinor v4` → `"Spinor-Neon"`)

**Status:** Active North-Star Roadmap (Rewritten Dec 29, 2026 — **Round 15 `Spinor v4` (`M3c-E`) + Round 15.1c Alpha-Events + `16 KB` Role-Centered `B` Verified (`1a4fb50`)**)  
**Canonical Repo:** `DevaRamadhan/spinor-llg-lab`  
**Owner Mission:** Build a non-Transformer, zero-KV-cache, physics-native cybernetic research AI that reasons on compact spinor manifolds, offloads all mutable factual & episodic memory to microsecond DDR5/NVMe (`CarbonBrain`), improves itself continually via formal tool verification without forgetting, and scales cleanly to a multimodal, sparse-expert **"Spinor-Neon"** intelligence on consumer silicon.

---

## 1. Non-Negotiable Physical & Architectural Invariants

1. **Strict $O(1)$ Core State (Zero Growing KV Cache) + Clean Memory Hierarchy:**
   - **Binding memory `B` (`16 KB`):** Per-prompt variable/role bindings (`O1RoleCenteredAlphaB`).
   - **Recurrent spinor/Delta state `S` (`O(1)`):** Per-sequence context (`48` Ewald + `80` `DeltaProduct-2` at `8M`, scaled via `Spinor-μP`).
   - **External `CarbonBrain` (DDR5/NVMe, `180 B/doc`):** All mutable facts, episodic history (*Westworld* `[CURRENT]/[SUPERSEDED]`), verified solutions, and surgical deletions (`132 B` `soma` Key-A + `32 B` 4-domain Entorhinal Key-B + `1 MiB` fail-closed Bloom `<ERR_EVICTED>`).
   - **Neural weights `W` (Append-only for skills):** Permanent reasoning/planning skills consolidated via **Fixed-`Q` Two-Pass `SC-049`** (prose-only `Q`, never growing `Q` with skills!) + `30%` multi-domain replay + `NREM-SHY` free-subspace decay.
2. **Compact Geometry Without Unverified Bolt-Ons:**
   - Frame-free `SL(2, C)` stereographic/Bloch flow (`||s_h||_2 == 1.0 ± 1e-6`) + thermodynamic GENERIC Gibbs purity $p' = \tau + (p - \tau)e^{-\lambda}$ ($\tau = \tanh\|H\|$, zero hand-tuned constants) + `DeltaProduct-2` ($\beta_1, \beta_2 \in (0, 2)$ negative eigenvalues for non-Abelian state tracking) + looped top-block `TiedHopfieldFFN` (exact curl-free scalar Free Energy $F(m, H_{\text{ext}})$).
   - All 7 legacy `v3.2` bolt-ons (`DM chiral`, `Einstein aberration`, `tripartite EMA`, `Eq. 7` LLB heuristic, `DoubleHad32`, `Loxo-SO(3)`, `w=1.5` hinge), `SpinorMind` `χ_FD`, zero-decay `SU(2)` associative scan, the 250-line BPE binding trie, and repeated `Solis` oblique weight unlearning are **permanently retired**.
3. **Consumer-Silicon First:**
   - Every stage fits and runs fast on a single consumer GPU (`8 GB` RTX 4060 / `16 GB` laptop) using L2-resident Per-Channel `Dual-Shell D₄` (`4 bpw`, `+0.0039` 0-QAT drift, `193.5k tok/s` batched L2 throughput beating BF16, plus `10%`-tail `Muon+SWA` STE QAT; `Weyl-SMEM E₈` `2.25 bpw` gated with QAT at `>= 150M`).
4. **Formal Verifier Truth Only (`Solis` Anti-Self-Report Rule):**
   - Self-reports and unverified rationalizations are unconditionally rejected. Only trajectories verified by executable tools (`<CALL_SYMPY>`, Python/SciPy sandbox, Lean 4 kernel) enter `CarbonBrain` or `SC-049` sleep consolidation.
5. **Hostile Empirical Gate Before Every Promotion:**
   - Minimum `3` seeds for architecture screens and `n >= 600` paired OOD problems (`±4 pt` 95% CI) for reasoning gates against matched fair modern flat controls (`Flat Gated DeltaNet + RMSNorm + SwiGLU` with tuned LR & matched QAT).

---

## 2. Where We Stand Today (Verified Milestones)

### Stage 1A — `Spinor-48M v3.2` Brain-OS v1.0 *(Completed Proof-of-System — `535f3e4`, `d8f4fde`)*
- Proved full live consumer-GPU Brain-OS integration (`23.23 MB < 24 MB` RTX 4060 L2 in `Dual-D₄ PC`, `0/5 ALL GREEN`):
  - **Prose & Quantization:** Base WikiR6 `1.2526` (`PPL 32.0`) → `1.2572` `Dual-D₄ PC` (`Δ = +0.0046`), 4/4 domains $\lambda < 0$.
  - **Zero-Leak `2/352 Spinor-WSP` (`+44,929p`, `Linear(6,8)`):** `100.0%` across `ID / OT32 / H=8 / H=12 / PT4-H12` (`6/10/14t` auto-halt, `0.0` Block-3 grad leak).
  - **`CarbonBrain v5.4` (`1M` DDR5 @ `0.05–0.25 ms`):** `0`-param `soma` self-surprisal **Key-A (`132 B`)** (`79.2%` T1 / `100.0%` T3 / `0.9583` OOKB, `100%` chatter rejection & `100%` *Westworld* `[CURRENT]` recall) + `273K` Entorhinal **Key-B (`32 B`)** (`90.6%` T1 / `93.8%` T3 / `0.0%` same-domain trap across Physics ↔ Math ↔ Neurobiology ↔ Cybernetics).
  - **Label-Free `SiliconFreeEnergyController` (`0fdefe8`):** Unsupervised `novelty = 1 - max_KeyA_sim` gear-shifting hit `95.0%` overall (`100%` Med/Hard) at `55.2%` of full G2 latency (`1.81×` faster).

### Stage 1B — Round 15 & 15.1 `Spinor v4` (`M3c-E`) + Alpha-Events Clean-Sheet Breakthrough *(Verified — `ef0e2b4`, `f28af90`, `1a4fb50`)*
- **Beat Fair Shallow-Wide Flat Gated DeltaNet (`M5c`, `L=4, d=384`, swept LR + matched `Muon+SWA` QAT, 3 seeds):**
  - `Spinor v4` (`M3c`: `1.5320` BF16 / `1.5364` `D₄ PC`) beat `M5c` (`1.6209` / `1.6239`, QAT `1.6336`) by **`-0.0889` BF16 / `-0.0972` vs QAT**, **`+38.6 pts` `4× S₃`**, and **`+58.5 pts` `4× KV`**; energy-equipped **`M3c-E`** (`1.5468–1.5568` BF16) beat `M5c` by **`-0.064..-0.074` BPB** with **`3/3` strictly monotone Block-3 Free Energy descent** (`-119.8 → -127.6`) and **`1.000000000` EqProp gradient cosine** (even with precession!).
- **Killed the 250-Line BPE Trie via Alpha-Normalized `<ID_k>` Events + `16 KB` Role-Centered `B` (`Exp 37C`, `1a4fb50`):**
  - `2,000 / 2,000` (`100.0%`) bit-identical renamings, `0` prose collisions (`0.0e+00` interference), `11.1×–17.6×` faster training than the BPE trie.
  - On upgraded **`n = 600` OOD eval (`±4 pt` 95% CI)** with `<CALL_SYMPY>` + Fixed-`Q` `SC-049` + `30%` replay: **`100.0%` ID(200)**, **`99.8%` (`599/600`!) `OOD-Symbols(600)` Direct-Commit (`98.8%` Neural)**, **`100.0%` `200`-pair Renaming** (and **`100.0%` `64/64` under independent fresh random codes `U_a ≠ U_b`**), `rcos = 0.0037`, **`OOD-Combos(600) = 79.8%` DC** (`85.0%` DC on orig `n=120`; `100%` WE & `100%` EC), and **`+0.0000` `WikiR6` drift** (`SC-049` drift `7.15e-7`)!

---

## 3. The 5-Stage Forward Ladder (Zero Missing Links)

### Stage 1.5 — Pre-Scale Closure & Unified `Spinor v4` Engine *(Active Now — Zero Cloud Credits)*

1. **Close the Self-Improving Loop at `8M` (`Exp 37D` & `Exp 37E`):**
   - **`Exp 37D` (In Progress):**
     * *Opus Idea #3 Gate:* Contrastive SymPy-verdict training on Block-3 Free Energy $F(m_3, H_{\text{ext},3})$. Keep **only** if `AUROC(F) >= 0.75`, `>= AUROC(H1) + 0.05`, and `+10 pts` Best-of-16 rerank; otherwise **kill** and use free `H1` + CAS!
     * *Opus Idea #2 + Q4 Gate:* `3`-round Wake–Sleep `STaR` vs **`STaR + CAS Step-Level repair` + narrow stuck-step `plan`** on `n = 600` unseen 1-step & 2-step composite derivations (`>= +15 pts` `pass@1`, `>= +5 pts` `repair` over plain `STaR`, `>= 10%` rescue of `pass@16 == 0` problems, `WikiR6` drift `<= +0.02`).
   - **`Exp 37E` (`50`-Cycle Lifelong Streaming Gate — Opus Idea #5 + Q3):**
     * Stream facts (with updates/contradictions) + verified skills over `50` sleep cycles using **one write/consolidate/evict rule**: surprise-gated write (`soma` `-log p` / verifier fail) → `CarbonBrain` surgical superseding/deletion → Fixed-`Q` `SC-049` + `NREM-SHY` free-subspace decay + `DA-RPE` + `30%` replay. Bar: `>= 80%` new, `>= 95%` old retention, `<= +0.02` `WikiR6` drift, `>= 0.30` surviving gradient fraction at Cycle 50.
2. **Consolidate Repo & Build the Unified `Spinor v4` Live Engine (`gpu_lab/spinor_v4_engine.py`):**
   - Collapse the 4 overlapping `v4` model files into **one canonical `Spinor v4` module** (archiving dead BPE-trie/1-tok wrappers and `n_su2` scan).
   - Port fused `O(1)` streaming decode (`triton_o1_decode_step`) to **`Spinor v4`** (`DeltaProduct-2` + `SL(2, C)` Gibbs + Block-3 `TiedHopfield` + **`O(1)` single-step incremental cache for `O1RoleCenteredAlphaB`** + L2-resident Per-Channel `Dual-D₄` GEMV).
   - Upgrade Alpha-Events from `Exp 35` prompt keywords to a **universal AST/delimiter lexer** (prose stays normal BPE; `$...$`, `$$...$$`, code blocks, and `<CALL_SYMPY>` lex identifiers into `<ID_0>..<ID_63>` with external detokenizer table) and adopt **Direct-Commit `<COMMIT_RES>`** for verified CAS outputs.
   - Connect **`CarbonBrain v5.4` + `2/H Spinor-WSP` + `SiliconFreeEnergyController` + `<CALL_SYMPY>`** into one live `Spinor v4` Brain-OS CLI & update root `HANDOFF_README.md`.
3. **Pre-`150M` Cheap Scaling Screen (`8M → 24M`, 3 Seeds Each):**
   - **Shape & Expressiveness Screen:** Test deeper/thinner aspect ratios (`L = 8–12` vs `L = 4`, bringing **Depth-Wise Geodesic Zeeman / `AttnRes`** forward from Stage 5!), sphere group size $S^{n-1}$ (`n = 3` vs `8, 16`), and FFN expansion (`3.7 d²` vs `6–8 d²` SwiGLU) + `10%`-tail `Dual-D₄ PC` STE QAT.
   - **Recurrent-Depth & Auto-Halt Quench:** Last-20% Geiping random loop `K ~ U{1..4}` + D'Alembert `eq2` equilibrium loss + 4-domain `linhinge`, calibrating `v4` torque auto-halt via `q90(tau_2 / tau_1) ≈ 0.90` so `K = 4..8` strictly improves reasoning over `K = 1`.
   - **Long-Prompt (`> 1K` Token) Verbatim Copy Outside Math Spans:** Benchmark **(a)** auto-streaming live prompt chunks into a session-local `CarbonBrain` ring tier vs **(b)** 1 constant-memory (`W = 256–512`, `~0.2 MB`, strict $O(1)$ in $T$) Overdamped-LLG sliding-window layer.
   - **Growth vs. Scratch Compute Gate (`8M → 24M` vs `24M` Scratch, `480M` Tokens, 3 Seeds):** Measure transfer $\gamma$, paired $\Delta$ BPB, head readout symmetry (`|cos| < 0.999`), and first-1,000-step loss excursion. Use guided expansion for `48M v4 → 150M v4` **if and only if** $\gamma \ge 0.33$ and $\Delta \le +0.003$ BPB; otherwise pretrain `150M v4` cleanly from scratch!

---

### Stage 2 — Retrieval-Aware Multi-Billion-Token Pretraining: `Spinor-48M v4` → `Spinor-150M v4`

- **Solve Token Starvation (`2B–5B` Multi-Domain Tokens, up from `442M`):**
  - Pretrain on `2B–5B` high-signal tokens (Mathematics, Theoretical Physics, Python/C++/Lean Code, Neurobiology/Cybernetics, curated STEM prose) with 64 native `<ID_0>..<ID_63>` special tokens in the tokenizer and scale-resistant accelerators (constant-token `T`-warmup `512 → 2048`, inversion-free 2-stage `WY C=32` backward, zero-sync pinned batching, crash-safe Muon+AdamW momentum).
- **In-Context Retrieval Pretraining (`RETRO` / `SILO` Style — Mandatory for `CarbonBrain`):**
  - Prepend retrieved `CarbonBrain` passages (`[CURRENT]`, `[SUPERSEDED]` *Westworld* updates, and hard distractors — excluding exact source-doc duplicates) throughout pretraining so reading, arbitrating, and trusting external `CarbonBrain` context over internal weight priors is innate across billions of tokens.
- **Pruned 3-Slice Verified Derivation Curriculum (`Riemann-8K` Filtered via Opus Q4):**
  - Train Stage-2 reasoning with `<CALL_SYMPY>` + sandboxed Python/SciPy using ONLY the 3 proven high-signal slices: **(1) `whole` verified traces**, **(2) CAS step-level `repair`** (resampling from the last verified step — `O(n/p)` instead of `O(n/p^n)`), and **(3) narrow stuck-step `plan`** (contrasting verified CAS moves against the model's favorite wrong move). Gold-prefix `resume` and premature `discover` are omitted.
- **Quantization:** Finish with `10%`-tail `Muon+SWA` Per-Channel `Dual-D₄` STE QAT (`~75 MB` `150M` core), and gate `Weyl-SMEM E₈` (`2.25 bpw`, `~42 MB`) with QAT against `Dual-D₄`.

---

### Stage 3 — Core Cybernetic Specialist & Autonomous Hypothesis Loop: `Spinor-500M v4`

- **Architecture (`H = 768, L = 12–16` with Depth-Wise Geodesic `AttnRes`, `Unclamped Spinor-μP`):**
  - Trained/grown (per Stage 1.5 Q2 gate) on deep Mathematics (including **`WaltonFuture/Riemann-8K-SFT`** Lean 4 + Mathlib formal proofs), Quantum/Relativistic/Statistical Physics, Neurobiology & Glial Cybernetics, and Systems/CUDA/C++ Engineering.
- **Large-Scale Accelerators & Unlocked Discovery Slice:**
  - Enable **`ZeroInfMTP2Head`** (`--mtp-weight 0.15`, verified positive at `>= 300M–500M`) for `2×–3×` zero-KV speculative `MTP` decode speedup, and `E₈` QAT (`~140 MB` VRAM).
  - Unlock `Riemann-8K` **intermediate lemma `discover`** *only once* measured `pass@64 >= 5%` on unseen multi-step theorems.
- **Offline `REM` Cross-Domain Scientific Discovery Engine:**
  - During idle/REM cycles, `FreeEnergyController` queries `CarbonBrain v5.4` **Key-B (`32 B`, 4-domain structural quotient)** for high-`Key B` / low-`Key A` structural analogies across Physics ↔ Math ↔ Neurobiology ↔ Cybernetics targeting open epistemic or `/diag` gaps, translates variables via `<ID_k>`, tests hypotheses in `<CALL_SYMPY>` / Python / Lean 4 sandboxes, and writes **only** tool-verified discoveries (`ΔF < 0`) into `CarbonBrain` + Fixed-`Q` `SC-049` sleep.

---

### Stage 4 — Encoder-Free Native $S^{n-1}$ Multimodality (Unified Senses)

- **Zero External CLIP/Whisper Bloat:** Project raw `48×48` RGB patches (papers, equations, phase-space plots, diagrams, UI) with factorized 2D X/Y spinor phases and `16 kHz` (`40 ms`) audio frames directly onto the core spinor manifold via `normalize_sphere(proj(patch_or_wav))`.
- **Single $O(1)$-State Multimodal Stream:** Interleave text, math `<ID_k>` spans, code, visual diagrams, and audio in one zero-KV-cache recurrent stream backed by multimodal `CarbonBrain` episodic indexing.

---

### Stage 5 — EXTREME ENDGAME GOAL: `"Spinor-Neon"` (Personal Frontier-Class Physical AI)

1. **Sparse Upcycled Spinor-MoE (`2B–4B` Total / `~400M–500M` Active per Token):**
   - Upcycle the converged `500M v4` dense specialist into `32–128` sparse routed cortical Spinor columns + shared generalist column (Mathematics, Theoretical Physics, Neurobiology, Systems Engineering, Multimodal Vision/Audio, Cybernetic Synthesis).
2. **Bare-Metal C++ / CUDA Engine (`rysana-os/ftlc`-Style, Post-Freeze Only):**
   - Once `Spinor v4` architecture is 100% frozen, port inference & sleep consolidation from Python/PyTorch into a zero-overhead standalone C++/CUDA binary (`~0.6–1.1 GB` VRAM in `E₈` / `~1.0–2.0 GB` in `Dual-D₄` for the entire `2B–4B` MoE, zero KV-cache explosion, `2×–3×` `MTP` speculative decode) paired with a `10M–100M+` doc `CarbonBrain` NVMe+DDR5 crystal on a single consumer PC or laptop.

---

## 4. Master Stage Scorecard

| Stage | Target Model | Core Footprint | Key Capability & Gate |
| :---: | :--- | :---: | :--- |
| **1A *(DONE ✅)*** | `Spinor-48M v3.2` Brain-OS v1.0 | `23.23 MB` (`D₄` PC) | `0/5 ALL GREEN` + `100%` WSP + `CarbonBrain v5.4` (`90.6%` 4-domain Key-B) + `FreeEnergyController` |
| **1B *(DONE ✅)*** | `Spinor-8M v4` (`M3c-E`) + Alpha/`B` | `3.90 MB` (`D₄` PC) | `-0.074..-0.089 BPB` vs fair Flat DeltaNet + **`99.8%` `OOD-Sym(600)`**, **`100%` Rename**, **`+0.0000` WikiR6 drift** |
| **1.5 *(ACTIVE)*** | Unified `Spinor v4` Engine & Screens | `~4–12 MB` (`D₄` PC) | `Exp 37D` (`Energy-F` + CAS `repair` STaR) + `Exp 37E` (50-cycle stream) + `v4` `O(1)` decode + shape/$S^{n-1}$/growth screens |
| **2 *(NEXT)*** | `Spinor-48M v4` → `Spinor-150M v4` | `~42–75 MB` (`E₈`/`D₄`) | `2B–5B` tok **retrieval-aware (`RETRO`) pretraining** + universal `<ID_k>` lexer + `whole/repair/plan` CAS loop |
| **3** | `Spinor-500M v4` Specialist | `~140 MB` (`E₈` QAT) | Deep Lean 4 / SymPy / Physics / Neuro / Code specialist + `MTP-2` drafting + offline **REM cross-domain discovery** |
| **4** | `Spinor-500M v4` Unified Senses | `~150 MB` (`E₈` QAT) | Encoder-free native spinor vision (papers/diagrams/plots) + audio in one $O(1)$ stream |
| **5 *(Endgame)*** | `"Spinor-Neon"` (`2B–4B` MoE, `~500M` act) | `~0.6–1.1 GB` (`E₈`) | Sparse cortical Spinor-MoE + bare-metal C++/CUDA + `100M`-doc `CarbonBrain` autonomous scientist on 1 consumer GPU |
