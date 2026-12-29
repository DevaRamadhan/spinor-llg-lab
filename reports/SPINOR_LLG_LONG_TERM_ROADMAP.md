# Spinor-LLG-Lab — Master Architecture & 5-Stage Roadmap (`Spinor v4` → `"Spinor-Neon"`)

**Status:** Active North-Star Roadmap (Updated Dec 29, 2026 — **Round 15 `Spinor v4` + Round 15.1c Alpha-Events (`1a4fb50`) + Q1–Q5 Hostile Audit Fixes Adopted**)  
**Canonical Repo:** `DevaRamadhan/spinor-llg-lab`  
**Owner Mission:** Build a non-Transformer, zero-KV-cache, physics-native cybernetic research AI that reasons on compact 3D spinor manifolds ($S^2$ Bloch ball), offloads mutable factual & episodic memory to microsecond DDR5/NVMe (`CarbonBrain`), copies local & unbounded spans with strict $O(1)$ core state, improves itself continually via formal tool verification without forgetting, and scales cleanly to a multimodal, sparse-expert **"Spinor-Neon"** intelligence on consumer silicon.

---

## 1. Non-Negotiable Physical & Architectural Invariants

1. **Strict $O(1)$ Core State (Zero Growing KV Cache) + 5-Store Memory & Copy Hierarchy:**
   - **Binding memory `B` (`16 KB` at `8M` → `64 KB` `128×128` at `150M`, active from step 0):** Per-prompt bound-variable memory with causal role centering, **Fail-Closed Write** (when $v = B r_c$ matches a *different* identifier above `0.7`, erase $B \leftarrow B - v r_c^\top$ so `B` abstains rather than overwriting at $\rho > 0.618$), **`0.3` Read-Dropout + learned read gate**, and Triton-fused scan (`0.008%` of `150M` FLOPs).
   - **Recurrent spinor/Delta state `S` ($O(1)$):** Per-sequence context (`Ewald` log-spaced decay + `DeltaProduct-2` Householder pairs $\beta_1, \beta_2 \in (0, 2)$ inside chunkwise `WY C=32`).
   - **Local copy window (`W = 512`, `192–256 KB` BF16, strict $O(1)$ ring) + `<COPY>` Mechanical Pointer:** Screen `1` single shared-KV `W = 512` Overdamped-LLG / modern-Hopfield softmax window layer for exact local in-window induction/copying, paired with `<COPY> <16-tok anchor> ... </COPY>` runtime rolling-hash streaming for exact arbitrary-distance verbatim copies (and `<COMMIT_RES>` for verified CAS outputs).
   - **External `CarbonBrain` (DDR5/NVMe, `180 B/doc`, immutable `CarbonKeyEncoder v1`):** All mutable facts, episodic history (*Westworld* `[CURRENT]/[SUPERSEDED]`), verified solutions, and cross-domain structural analogies (`132 B` Key-A + `32 B` 4-domain Key-B, indexed by 2-level Bentley-Saxe dyadic centroids scaled as $\sqrt{N}$ + **exact `1-bit/doc` integer-ID tombstone bitmap** [`122 KB / 1M` docs, `11.9 MB / 100M` docs, `0.0%` FP] + `1 MiB` whole-symbol `<ERR_EVICTED>` Bloom).
   - **Neural weights `W` (Append-only for skills):** Permanent reasoning/planning skills consolidated via **Fixed-`Q` Two-Pass `SC-049`** (prose-only `Q`, never growing `Q` with skills) + `30%` multi-domain replay + `NREM-SHY` free-subspace decay.
2. **Uniquely Privileged 3D Bloch-Ball Geometry ($n = 3$ Only, Zero Legacy Bolt-Ons):**
   - By Clifford algebra $\mathrm{Cl}(n)$, isometric vector-field precession ($\operatorname{Tr}(\Gamma_i\Gamma_j\Gamma_k) \neq 0$) exists **exclusively for $n = 3$** ($S^2$ Bloch ball); $S^{n-1}$ ($n \ge 4$) heads have zero precession and non-isometric span rotors, so **`n = 3` is permanently locked**.
   - Frame-free `SL(2, C)` rotation/boost (`||s_h||_2 == 1.0 ± 1e-6`) + parameter-free GENERIC Gibbs purity $p' = \tau + (p - \tau)e^{-\lambda}$ ($\tau = \tanh\|H\|$) + `DeltaProduct-2` + optional top-block `TiedHopfieldFFN` (pending `Exp 37D` gate).
   - Permanently retired: all 7 `v3.2` bolt-ons, `SpinorMind` `χ_FD`, $S^{n-1}$ ($n > 3$) heads, zero-decay `SU(2)` eager scan, the 250-line BPE binding trie, repeated `Solis` oblique weight unlearning, gold-prefix `resume`, and `MTP-2` below `500M`.
3. **Consumer-Silicon First:**
   - L2-resident Per-Channel `Dual-Shell D₄` (`4 bpw`, `+0.0039` 0-QAT drift, `193.5k tok/s` batched L2 throughput beating BF16) + `10%`-tail `Muon+SWA` STE QAT (`Weyl-SMEM E₈` `2.25 bpw` gated with QAT at `>= 150M`).
4. **Formal Verifier Truth & Canonical-`ID_k` Execution (`Solis` Anti-Self-Report Rule):**
   - Only trajectories verified by executable tools (`<CALL_SYMPY>`, Python/SciPy sandbox, Lean 4 kernel) enter `CarbonBrain` or `SC-049` sleep. CAS calls execute directly on canonical `ID_0, ID_1, ...` symbols (detokenizing only at display) so raw alphabetical variable sorting never leaks spelling into `<RES_SYMPY>`.
5. **Hostile Statistical Gate Before Every Promotion:**
   - Non-embedding-parameter-matched comparisons, low-variance base (`M3c`, `0.0083` BPB MDE at $r=2$), `n >= 600` paired OOD problems (`±4 pt` 95% CI), bimodal `S₃` reported as `% seeds >= 90%` + median/range, and tuned `Flat Gated DeltaNet + RMSNorm + SwiGLU + 10%-QAT` verified at `8M`, `24M` (and `48M` if the lead halves).

---

## 2. Verified Baseline Today

### Stage 1A — `Spinor-48M v3.2` Brain-OS v1.0 *(Completed Proof-of-System — `535f3e4`, `d8f4fde`)*
- Full consumer-GPU Brain-OS (`23.23 MB < 24 MB` RTX 4060 L2 in `Dual-D₄ PC`, `0/5 ALL GREEN`): Base WikiR6 `1.2526` → `1.2572` `Dual-D₄ PC` (`Δ = +0.0046`), `100.0%` Zero-Leak `2/352 Spinor-WSP` (`H = 12` OOD, `0.0` leak), `CarbonBrain v5.4` (`1M` DDR5 @ `0.05–0.25 ms`, `100%` *Westworld* `[CURRENT]` recall, `90.6%` T1 4-domain Key-B analogies), and label-free `SiliconFreeEnergyController` (`95.0%` acc at `1.81×` speedup).

### Stage 1B — Round 15 & 15.1 `Spinor v4` + Alpha-Events Breakthrough *(Verified — `ef0e2b4`, `f28af90`, `1a4fb50`)*
- **Beat Fair Shallow-Wide Flat Gated DeltaNet (`M5c`, `L=4, d=384`, swept LR `0.004` + `Muon+SWA` QAT, 3 seeds):**
  - `M3c` (`1.5320 ± 0.0059` BF16 / `1.5364 ± 0.0073` `D₄ PC`) beat `M5c` (`1.6209` / `1.6239`, QAT `1.6336`) by **`-0.0889` BF16 / `-0.0972` vs QAT**, `+38.6 pts` `4× S₃`, and `+58.5 pts` `4× KV` at `43.7k tok/s`; `M3c-E` achieved `3/3` strictly monotone Block-3 Free Energy descent (`-119.8 → -127.6`).
- **Killed the 250-Line BPE Trie via Alpha-Events + `16 KB` Role-Centered `B` (`Exp 37C`, `1a4fb50`, `n = 600` OOD):**
  - `17.6×` (`Arm 1`) / `11.1×` (`Arm 2`) faster than the BPE trie; `100.0%` ID(200), **`99.8%` (`599/600`) `OOD-Sym(600)` Direct-Commit**, **`100.0%` `200`-pair & independent-`U` Renaming**, **`79.8%` `OOD-Combos(600)` DC** (`85.0%` on orig `n=120`; `100%` WE & `100%` EC [`+24.0 pts`, $z = +6.40$]), and **`+0.0000` `WikiR6` drift** (`SC-049` drift `7.15e-7`).
  - Hostile Q1–Q2 trace audit pinpointed both remaining artifacts to exact mechanisms: (i) `b = 1` role overwrite at $\rho > 0.618$ (`7/7` two-`sqrt` EC Neural copies & `-20.7 pts` on `Cross-LLG` repeated `<coeff>*<vec>` terms → fixed by **Fail-Closed Write + `0.3` Read-Dropout + `<COMMIT_RES>`**), and (ii) SymPy alphabetical raw-name sorting inside `<RES_SYMPY>` (`1.0%` Neural rename flip → fixed by **Canonical-`ID_k` CAS execution**).

---

## 3. Ordered Critical Path & 5-Stage Forward Ladder

### Stage 1.5 — Pre-Scale Closure, Factorial Screen & Frozen Format *(Active Now — Local RTX 4060 / L4)*

Follow this exact dependency order before launching Stage-2 multi-billion-token pretraining:

1. **Step 1.5a — Settle Top Block (`Exp 37D`) & Verify Fail-Closed `B` (`Exp 37C-fix`):**
   - **`Exp 37D`:** Contrastive SymPy-verdict training on Block-3 `TiedHopfield` Free Energy $F$ (keep **iff** `AUROC(F) >= 0.75`, `>= AUROC(H1) + 0.05`, and `+10 pts` Best-of-16 rerank; otherwise drop `TiedHopfield` and standardize on low-variance `M3c`!), plus `3`-round Wake–Sleep `STaR` vs **`STaR + CAS Step-Level repair` + stuck-step `plan`** on `n = 600` composite derivations (`>= +15 pts` `pass@1`, `WikiR6` drift `<= +0.02`).
   - **`Exp 37C-fix`:** Verify Fail-Closed Write + `0.3` Read-Dropout + Canonical-`ID_k` CAS + `max_distinct_id_role_cos` logging on `Exp 37C` (`EC >= 96%`, `EL >= 83%`, `Cross-LLG >= 52%`, Neural-to-DC gap `<= 6 pts`, Neural Rename `== 100.0%`).
2. **Step 1.5b — `8M` Non-Embedding-Matched $2^3$ Factorial Screen (`16` Runs × `160M` Tokens, $r = 2$ Seeds, on `M3c`):**
   - Match **non-embedding parameters** (`~4.88M` backbone params, e.g. `L=4, H=128, d=384` vs `L=12, H=72, d=216`) so embedding share (`39%` vs `25%`) never biases depth:
     * **Factor A (Depth + Depth-Wise Geodesic Zeeman/`AttnRes`):** `L = 4` vs `L = 12`.
     * **Factor B (FFN):** `bounded_glu` (`3.7 d²`) vs `SwiGLU` (`6–8 d²`), measuring `10%`-tail `Dual-D₄ PC` STE QAT on **every** run.
     * **Factor C (Local Copy Window):** `0` window layers vs `1` `W = 512` (`d_kv = 96–128`, `192–256 KB` fixed ring) Overdamped-LLG/Hopfield softmax layer at block `L // 2`.
   - Select by **winning cell** (preserving interactions), measuring BF16/`Dual-D₄` QAT BPB, `% seeds >= 90%` on `4× S₃`, `4× KV`, and exact `256`-tok copy (`>= 99%`, `<= +0.005` BPB tax, `<= 15%` speed cost).
3. **Step 1.5c — `24M` Confirmation, Flat-Baseline Scaling Gate, `Spinor-μP` `v4` Check & Copy/Length Suite (`3` Seeds):**
   - Run **Best Cell + Runner-Up + Base `M3c` + Tuned `24M` Flat Gated DeltaNet (`RMSNorm + SwiGLU + 10%-QAT`)** at `24M` (`3` seeds). *Scaling Gate:* if `Spinor v4`'s lead over Flat DeltaNet at `24M` drops below half the `8M` gap (`< 0.040` BPB), run a `48M` pair before `150M`.
   - **Re-verify `Spinor-μP` on `v4`:** Coordinate check + LR sweep across 2 widths (`optimal LR shift < 2×`).
   - **Dual-Mode Bound-Variable Lexer Gate (`24M`, 4 arms: plain BPE vs declaration dropout $p \in \{0, 0.3, 1.0\}$):** AST/math lexer renames **bound variables only** (function locals + formal math variables, never free globals/attributes/imports), recycles `<ID_0>..<ID_63>` per scope, links whole-word docstring/prose mentions, attaches `<NAME>ident</NAME>` on first occurrence dropped with probability $p = 0.3$ (wild STEM/code) / $p = 1.0$ (synthetic derivations), and trains a DOBF name-recovery head (`p = 0.3` within `+0.01` BPB of plain BPE on named code/math, within `2 pts` of `p = 1.0` on derivations, `100.0%` declaration-free rename consistency).
   - **3-Tier Copy & `8×–32×` (`16K–64K`) Streaming Length Suite:** Verify `<COPY>` `16`-tok anchor pointer (`>= 99.5%` exact copy at any distance up to `50K` tok) and flat BPB/state norms out to `16K–64K` tokens.
4. **Step 1.5d — Growth Gate, Loop Quench, Frozen Format & Unified `Spinor v4` Live Engine:**
   - **Growth vs. Scratch Gate (`8M → 24M` vs `24M` scratch, `480M` tok, 3 seeds, symmetry-broken polar init):** Use expansion for `48M → 150M` **iff** transfer $\gamma \ge 0.33$ and $\Delta \le +0.003$ BPB; else train `150M` from scratch.
   - **Loop Quench:** Last-20% Geiping `K ~ U{1..4}` + D'Alembert `eq2` + `q90(tau_2/tau_1)` auto-halt calibration.
   - **Freeze Stage-2 Format & `CarbonKeyEncoder v1`:** Single-digit + indentation BPE tokenizer with `64` `<ID_k>`, `<NAME>`, `<CALL_SYMPY>`, `<RES_SYMPY>`, `<COMMIT_RES>`, `<COPY>`, `[CURRENT]/[SUPERSEDED]`, `<RET_ON>/<RET_OFF>`, `<IMG_PATCH>/<AUD_FRAME>`, plus `~256` spare special tokens; freeze immutable versioned **`CarbonKeyEncoder v1`** (`132 B` Key-A + `32 B` Key-B) and exact **`1-bit/doc` tombstone bitmap**.
   - **Unified `gpu_lab/spinor_v4_engine.py` (+ `Exp 37E` 50-Cycle Lifelong Stream):** Consolidate the 4 `v4` model files, port fused `O(1)` streaming Triton decode (`DeltaProduct-2` + `SL(2, C)` Gibbs + Triton-fused Fail-Closed `B` + optional `W = 512` ring + Per-Channel `Dual-D₄` GEMV), and validate `50` wake–sleep cycles (`Exp 37E` — non-blocking for Stage-2 pretrain).

---

### Stage 2 — Retrieval-Aware Multi-Billion-Token Pretraining: `Spinor-150M v4` *(Paid A100/H100 Window `~2–7h`, or `48M v4` Local)*

- **Solve Token Starvation (`2B–5B` Multi-Domain Tokens):**
  - Pretrain locked `Spinor-150M v4` (with `64 KB` `128×128` Triton-fused Fail-Closed `B` active from step 0 and Dual-Mode $p = 0.3$ Bound-Variable Lexer) on `2B–5B` tokens of Mathematics, Theoretical Physics, Python/C++/Lean Code, Neurobiology/Cybernetics, and STEM prose (`~1.7–4.2h` at `~300 TFLOP/s` on 1 A100/H100; constant-token `T`-warmup `512 → 2048`).
- **Leak-Proof Curated-`1M` `RETRO` Pretraining (`Minutes` of Indexing, Zero Overlap Shortcut):**
  - Retrieve neighbors against a **curated `1M`-doc STEM/Code/Math `CarbonBrain` crystal** encoded by frozen **`CarbonKeyEncoder v1`** (`[CURRENT]`, `[SUPERSEDED]` *Westworld* revisions, and hard distractors), strictly excluding same-doc & high-$n$-gram-overlap (`Jaccard > 0.3`) chunks, and keeping **`40%` of sequences `<RET_OFF>`** so zero-retrieval fluency stays full-strength.
- **Pruned 3-Slice Verified CAS Curriculum + Hashed OOD Hygiene:**
  - Train `<CALL_SYMPY>` + `<COMMIT_RES>` + `<COPY>` on **(1) `whole` verified traces**, **(2) CAS step-level `repair`**, and **(3) narrow stuck-step `plan`**, hashing all held-out `OOD-Combos` AST skeletons to guarantee `0%` template leakage. Finish with `10%`-tail `Muon+SWA` `Dual-D₄ PC` STE QAT (`~75 MB`) and gate `E₈` (`2.25 bpw`, `~42 MB`) QAT.

---

### Stage 3 — Core Cybernetic Specialist & Autonomous Hypothesis Loop: `Spinor-500M v4`

- **Deep Specialist (`~140 MB` in `E₈` QAT, `Unclamped Spinor-μP`):** Trained on deep Mathematics (**`Riemann-8K-SFT`** Lean 4 + Mathlib formal proofs), Quantum/Relativistic/Statistical Physics, Neurobiology & Glial Cybernetics, and Systems/CUDA/C++ Engineering.
- **Large-Scale Accelerators & Unlocked Discovery Slice:** Enable **`ZeroInfMTP2Head`** (`--mtp-weight 0.15`, positive only at `>= 300M–500M`) for `2×–3×` zero-KV speculative decode, and unlock `Riemann-8K` **intermediate lemma `discover`** once `pass@64 >= 5%`.
- **Offline `REM` Cross-Domain Scientific Discovery Engine:** Queries `CarbonBrain` **Key-B (`32 B`, 4-domain structural quotient)** during idle/REM cycles for cross-field mathematical analogies, tests hypotheses in `<CALL_SYMPY>` / Python / Lean 4 sandboxes, and consolidates **only** tool-verified theorems (`ΔF < 0`) into `CarbonBrain` + Fixed-`Q` `SC-049` sleep.

---

### Stage 4 — Encoder-Free Native $S^2$ Multimodality (Unified Senses)

- **Zero External CLIP/Whisper Bloat:** Project raw `48×48` RGB patches (papers, equations, phase-space plots, diagrams) with factorized 2D X/Y spinor phases (`<IMG_PATCH>`) and `16 kHz` (`40 ms`) audio frames (`<AUD_FRAME>`) directly onto `(S^2)^H` in one strict-$O(1)$ multimodal recurrent stream.

---

### Stage 5 — EXTREME ENDGAME GOAL: `"Spinor-Neon"` (Personal Frontier-Class Physical AI)

1. **Sparse Upcycled Spinor-MoE (`2B–4B` Total / `~400M–500M` Active per Token):** Upcycle `500M v4` into `32–128` sparse routed cortical Spinor columns + shared generalist column.
2. **Bare-Metal C++ / CUDA Engine (`rysana-os/ftlc`-Style, Post-Freeze Only) + `100M`-Doc Indexed `CarbonBrain`:** Standalone C++/CUDA binary (`~0.6–1.1 GB` VRAM in `E₈`, zero KV-cache explosion, `2×–3×` `MTP` decode) paired with a `10M–100M` doc NVMe+DDR5 `CarbonBrain` crystal (`4,096–16,384` L3-resident Bentley-Saxe dyadic centroids + `11.9 MB` exact `1-bit/doc` tombstone bitmap = `< 1 ms` query & `0.0%` false tombstones) on a single consumer PC.

---

## 4. Master Stage Scorecard

| Stage | Target Model | Core Footprint | Key Capability & Gate |
| :---: | :--- | :---: | :--- |
| **1A *(DONE ✅)*** | `Spinor-48M v3.2` Brain-OS v1.0 | `23.23 MB` (`D₄` PC) | `0/5 ALL GREEN` + `100%` WSP + `CarbonBrain v5.4` (`90.6%` 4-domain Key-B) + `FreeEnergyController` |
| **1B *(DONE ✅)*** | `Spinor-8M v4` + Alpha/`B` | `3.90 MB` (`D₄` PC) | `-0.089 BPB` vs fair Flat DeltaNet + **`99.8%` `OOD-Sym(600)`**, **`100%` Rename**, **`+0.0000` WikiR6 drift** |
| **1.5 *(ACTIVE)*** | `8M` $2^3$ Factorial → `24M` Gate | `~4–12 MB` (`D₄` PC) | `Exp 37D` + Fail-Closed `B` + $2^3$ screen (`n=3` locked!) + `24M` Flat gate + `v4` `μP` + `<COPY>`/`16K–64K` + frozen format |
| **2 *(NEXT)*** | `Spinor-150M v4` (`2B–5B` tok) | `~42–75 MB` (`E₈`/`D₄`) | Curated-`1M` `RETRO` (`40% <RET_OFF>`, frozen `CarbonKeyEncoder v1`) + Dual-Mode Bound Lexer + `64 KB` Fail-Closed `B` |
| **3** | `Spinor-500M v4` Specialist | `~140 MB` (`E₈` QAT) | Lean 4 (`Riemann-8K`) + SymPy + Physics/Neuro/Code + `MTP-2` (`>=500M`) + offline **REM cross-domain discovery** |
| **4** | `Spinor-500M v4` Unified Senses | `~150 MB` (`E₈` QAT) | Encoder-free native `(S^2)^H` vision (`48×48` patches) + audio (`16 kHz`) in one $O(1)$ stream |
| **5 *(Endgame)*** | `"Spinor-Neon"` (`2B–4B` MoE) | `~0.6–1.1 GB` (`E₈`) | Sparse Spinor-MoE + bare-metal C++/CUDA + `100M`-doc dyadic/bitmap `CarbonBrain` on 1 consumer GPU |
