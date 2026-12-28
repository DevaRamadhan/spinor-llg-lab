# Spinor-LLG-Lab — Long-Term Master Goal & 5-Stage Ladder (`Spinor-48M v3.2` → `"Spinor-Neon"`)

**Status:** Active North-Star Roadmap (Locked Dec 28, 2026 — while Stage 1 `Spinor-48M v3.2` pretrains on Colab)  
**Canonical Repo:** `DevaRamadhan/spinor-llg-lab`  
**Owner Mission:** Build a non-Transformer, zero-KV-cache, physics-native cybernetic research AI that thinks on compact $(S^2)^H$ spinor manifolds, stores unlimited factual & episodic memory outside the core in microsecond DDR5/NVMe (`CarbonBrain`), improves itself continually without forgetting, and scales all the way to a multimodal, sparse-expert **"Spinor-Neon"** intelligence running locally on consumer hardware.

---

## 1. Non-Negotiable Physical Invariants (Every Stage Must Obey)

1. **Zero KV Cache / Strict $O(1)$ Core State:** Core recurrent state stays strictly on compact $(S^2)^H$ ($\|s_h\|_2 \equiv 1.000000 \pm 10^{-6}$), separated cleanly from verbatim/factual recall in external `CarbonBrain` DDR5/NVMe memory (Fano capacity wall).
2. **Intrinsic Multi-Domain Contraction (`0/5 ALL GREEN` in `SelfDiag`):** Both `fixed_s0` and `perturbed_s0` true geodesic $(S^2)^H$ Lyapunov exponents strictly `< 0` across prose, STEM, code, and symbolic math, with zero dead-purity collapse.
3. **Consumer-Silicon First:** Every stage must run fast and quantize cleanly (`Dual-Shell D₄` `4 bpw` or `Weyl-SMEM E₈` `2.25 bpw`) on a single consumer GPU (e.g., `8 GB` RTX 4060 / `16 GB` laptop GPU) or modern CPU.
4. **Zero-Forgetting Continual Plasticity & Cybernetic Self-Awareness:** Built-in proprioception (`Spinor-SelfDiag` + `SiliconFreeEnergyController`), `SC-049` orthogonal null-space lifelong updates, oblique null-space forgetting, and tool-verified truth (never trusting unverified self-reports).
5. **Empirical Gate Before Promotion:** No new physics law, brain organ, or accelerator enters the locked backbone unless it beats the current champion on controlled multi-domain benchmarks and survives post-SGD ablation.

---

## 2. The 5-Stage Master Ladder

### Stage 1 — Foundation Specialist Seed: `Spinor-48M v3.2` *(IN PROGRESS — Colab)*
- **Locked Core (`0fdefe8`, `689ef14`, `6c2bd3f`):** Exact `48,116,649`-param `SpinorC3aV32` (`C3a: Carbon-LLB-Zeeman` + `Loxo-Ewald` + Cirno `DM Chiral` + `Unclamped Spinor-μP Hybrid Muon` + `WY C=32` inversion-free analytical backward `wy_train` + constant-token `T=512→1024` warmup + `--hinge-weight 1.50`), `1,092.5 KB` $O(1)$ state, `23.16 MB < 24 MB` RTX 4060 L2 working set (`Dual-Shell D₄`).
- **Training:** `442.4M` tokens across 4 scientific/cybernetic buckets (English STEM 45%, Python Code 25%, Symbolic Math 20%, Physics/Neurobiology/Cybernetics 10%) + Stage-2 Live 5-Family + Path 2b + *Westworld* Episodic Superseding Tool-Agent.
- **Immediate Post-Run Deliverables (Round 14.2):**
  1. Independent pure-CPU `strict=True` hostile audit of `base_s42.pt` and `agent_s42.pt`.
  2. Wire **`CarbonBrain v5.4`**: test Andrew's (`SpinorFlow`) `1,442`-param Bare-Zeeman + Galilean-detrended Layer-3 `W_mem` adapter (`[s0 - mu0 ; s_L3 - s_slow]`, scaling `wd_q ∝ D/480`) to lift unseen paraphrase recall (`75% → ~94%`) with `190×` fewer params and `0 B` core bloat.
  3. Benchmark **`Weyl-SMEM E₈` (`2.25 bpw`, `10.71 KB` on-chip SMEM)** (`SpinorMind` Theorem 6: Fisher Vierbein + Hadamard + 5-shell $E_8$) vs **`Dual-Shell D₄` (`4 bpw`)** on real `48M v3.2` weights (`~13.5 MB` vs `23.16 MB`).
  4. Upgrade `SelfDiag v3.3` & `SiliconFreeEnergyController` with Fluctuation-Dissipation hallucination susceptibility ($\chi_{\text{FD}}$), per-block saturation ($\nu_b$), `K_gap`, and Block-1 standalone `PPL`.

---

### Stage 2 — Zero-Shock Guided Capacity Expansion: `48M v3.2` → `150M v3.3` *(Round 15)*
- **Core Idea ("Bucket-to-Ocean", Never Discard Trained Seeds):** Instead of training `150M` from random weights, expand our converged `Spinor-48M v3.2` (`H=352, L=4`) → **`Spinor-150M v3.3` (`H=512, L=6`)** online via:
  - **One-Way Active Isometric Channels** ($O(1)$ incoming init, exact `0` outgoing/readout init → $|\Delta\mathcal{L}_0| < 10^{-5}$ zero shock + immediate step-1 gradients, breaking the wake-up saddle).
  - **Whole-System Recalibration** (never freeze old blocks: Bessel $\rho = 0.35$ stiffness melt + temporary D'Alembert equilibrium boost + **Differential-LR Birth Schedule** giving newly born heads full peak LR while old heads recalibrate at `0.35 × lr_peak`).
  - **CPU-Staged Zero-Peak-VRAM Resize** so growth runs cleanly inside consumer VRAM.
- **Physics & Brain-OS Upgrades to Gate on Toy Filters First (`Exp 33`):**
  - Test conservative **CFL Variational Top Block / D'Alembert Equilibrium** ($\|\mathbf{s}_K \times \mathbf{h}_{\text{eff}}\|^2$) for native `K=48` curl-free thinking & zero-label adaptive compute (`H4`).
  - Respect the **Non-Abelian Percolation Threshold** (`>= 4` coupled rotor heads per `L3b` Neurogenesis sprout).
  - Connect **Live Self-Research Loop**: agent runs `/diag`, proposes verifiable math/physics hypotheses, tests them in an isolated Python/SymPy sandbox, and writes verified insights to `CarbonBrain` + `SC-049` sleep consolidation.

---

### Stage 3 — Core Cybernetic Specialist Brain: `150M` → `500M` Dense Spinor Core
- **Target Architecture (`SCALE_PRESETS["500m"]`):** `H=768, L=10` (`Unclamped Spinor-μP` exact LR transfer from `base_n_heads=48`), trained via zero-shock guided expansion from `150M` on deep Mathematics, Theoretical Physics (QM, GR, Lie Algebras, Statistical Mechanics, Astrophysics), Neurobiology / Glial Cybernetics, Systems/CUDA/C++ Engineering, and Tool-Verified Reasoning.
- **Activating Large-Scale Accelerators:**
  - Enable **`ZeroInfMTP2Head`** (`--mtp-weight 0.15`, honestly kept OFF at `48M` per `Exp 32`, flips positive at `>= 300M–500M`) + speculative `MTP-2/4` drafting for `2×–3×` lossless decode speedup.
  - Deploy **`Weyl-SMEM E₈` (`2.25 bpw`)** so the entire `500M` dense brain fits in **`~140 MB` VRAM** (ultrafast on consumer RTX GPUs and laptops).
- **Capability Milestone:** Strong innate reasoning in math, physics, neurobiology, code, and **self-architecture introspection** (able to read its own `SelfDiag` telemetry, propose non-obvious cross-domain physical hypotheses, and verify them experimentally via tools), while delegating encyclopedic world knowledge to multi-million-entry `CarbonBrain` + live search/code tools.

---

### Stage 4 — Encoder-Free Native $(S^2)^H$ Multimodality (Unified Senses)
- **Inspired by `Gemma 4 Unified` / `Open-Neon`, Built Spinor-Native:** Drop heavy external vision/audio encoders (no bolted-on CLIP or Whisper!).
- **Unified Bloch-Sphere Sensory Stream:**
  - **Vision:** Project raw `48×48` RGB patches (scientific papers, physics diagrams, equations, plots, UI screenshots) + factorized 2D X/Y embeddings directly onto $(S^2)^H$ via `normalize_s2(patch_proj(rgb))`.
  - **Audio:** Project raw `16 kHz` (`40 ms`) audio waveform frames directly onto the exact same $(S^2)^H$ manifold via `normalize_s2(audio_proj(wav))`.
  - **Unified Processing:** Interleave text, code, visual patches, and audio frames in a single zero-KV-cache $O(1)$-state stream, using the same `C3a` spinor dynamics and `CarbonBrain` episodic memory across all modalities.

---

### Stage 5 — EXTREME ENDGAME GOAL: `"Spinor-Neon"` (Personal Frontier-Class Physical AI)
*Our long-term North Star — the zero-KV-cache, consumer-hardware Spinor counterpart to frontier sparse multimodal models (`Open-Neon` / Gemini 4 Neon class capabilities, without datacenter KV-cache dependency):*

1. **Sparse Upcycled Spinor-MoE (`2B–4B` Total / `~400M–500M` Active per Token):**
   - **Upcycle** the converged `500M` dense Stage-3/4 specialist into specialized cortical columns (`32–128` sparse routed Spinor experts + shared generalist column) covering Mathematics, Theoretical Physics, Neurobiology, Systems Engineering, Multimodal Vision/Audio, and Cybernetic Synthesis — avoiding multi-million-dollar from-scratch pretraining.
2. **Depth-Wise Geodesic `AttnRes` (Multi-Depth Field Coupling):**
   - Generalize `C3a`'s Persistent Multi-Depth Zeeman Pinning ($\zeta_l \vec{s}_0$) into learned softmax-weighted magnetic fields over preceding block states (`Block AttnRes` on $(S^2)^H$, zero KV cache) for rock-solid `L = 16–24` deep stacks.
3. **`Weyl-SMEM E₈` (`2.25 bpw`) + Bare-Metal C++/CUDA/Triton Engine:**
   - Fits a **`4B` Sparse Spinor-MoE in `~1.1 GB` VRAM** (comfortably inside an `8 GB` RTX 4060 or `16 GB` laptop with `0` KV-cache explosion!) running at `500M`-active-param speed, accelerated `2×–3×` by zero-KV speculative `MTP` drafting.
4. **Lifelong Cybernetic Memory & Autonomous Discovery Loop:**
   - Coupled to a **10M–100M+ entry `CarbonBrain` DDR5/NVMe episodic & semantic crystal** (`W_mem` + Westworld temporal superseding + Bloom fail-closed routing), REM cross-domain hypothesis synthesis, sandbox verification, and `SC-049` zero-forgetting sleep consolidation.

---

## 3. Summary Milestone Table

| Stage | Target Model | Core Size (Quantized) | Key New Capability Unlocked |
|---|---|---|---|
| **1 *(Now)*** | **`Spinor-48M v3.2`** | `23.2 MB` (`D₄`) / `~13.5 MB` (`E₈`) | Locked 4-domain physics backbone + `CarbonBrain v5.4` + `0/5 ALL GREEN` |
| **2** | **`Spinor-150M v3.3`** | `~42 MB` (`E₈`) | Zero-shock *Bucket-to-Ocean* growth + `CFL` curl-free thinking + self-research loop |
| **3** | **`Spinor-500M`** | `~140 MB` (`E₈`) | Deep math/physics/neuro/cybernetics specialist + speculative `MTP` drafting |
| **4** | **`Spinor-500M Unified`** | `~150 MB` (`E₈`) | Encoder-free native $(S^2)^H$ vision (diagrams/papers) + audio senses |
| **5 *(Endgame)*** | **`"Spinor-Neon"` (`2B–4B` MoE, `~500M` active)** | **`~0.6–1.1 GB` (`E₈`)** | Sparse cortical MoE + depth-wise `AttnRes` + multimodal + lifelong autonomous scientist on 1 consumer GPU! |
