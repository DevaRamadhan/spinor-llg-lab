# Spinor-LLG Lab — Joint Cloud + Local PC Research Plan (Round 3+)

**Repository:** `https://github.com/DevaRamadhan/spinor-llg-lab`  
**Status:** Frozen baseline at Track 1 + Round 2 (`code/`, 31 controlled runs). Ready for Sprint 0.

---

## 1. Environment Roles & Ownership

| Dimension | Cloud Workspace | Local PC Workspace |
| :--- | :--- | :--- |
| **Hardware** | 4-core CPU, 15 GB RAM, always-on | RTX 4060 (8 GB VRAM, `coqui-env`, PyTorch `2.7.1+cu118`) + Ryzen 7600X + 32 GB DDR5 |
| **Core Mission** | Theorist, Hostile Referee, Diagnostics & Toy-Scale Prototype Designer | Heavy-Duty Experimentalist, Scaling & GPU Kernel Engineer |
| **Sweet-Spot Scale** | 10K – 200K params (1–6 min CPU runs) | 200K – 15M params + 2D lattices + DDR5 multi-tier memory |
| **Owned Paths** | `cloud_lab/`, `reports/` | `gpu_lab/`, `results/gpu/` |
| **Frozen Baseline** | `code/` (Track 1 & Round 2 reference — do not break backward compatibility) | `code/` (read-only reference; GPU extensions live in `gpu_lab/`) |

### Git & Artifact Handoff Protocol
1. **Zero-conflict ownership:** Cloud writes only to `cloud_lab/` and `reports/`; Local PC writes only to `gpu_lab/` and `results/gpu/`.
2. **Pull before work:** Always `git pull --rebase origin main` before starting a sprint task.
3. **Checkpoint handoff:** Local PC saves compact `.pt` checkpoints ($\le 20$ MB per champion/ablation) alongside a `result_v2.json` receipt so Cloud Gemini can pull and run zero-GPU SVD spectroscopy, Lyapunov $\lambda_L$, geodesic kick recovery, linear probes, and quantization audits without re-training.
4. **Hostile-Referee Contract (mandatory for every new claim):**
   - Report **Parameter parity** *and* **FLOP / Wall-Clock parity** (real tokens/sec on RTX 4060).
   - Compare against **fair modern flat-$\mathbb{R}^D$ rivals** (`Flat-Gated-DeltaNet + RMSNorm`, `ALiBi / NoPE / Sliding-Window GPT`, `$D_4$-equivariant CNN`), never only a strawman vanilla-RoPE baseline.
   - Measure **$1\times \to 2\times \to 4\times \to 8\times$ extrapolation** and **zero-calibration quantization** (Q1.15, W8A8, W4A4).
   - Report negative results plainly; do not re-tune on validation/test splits after seeing numbers.

### Standardized Receipt Schema (`result_v2.json`)
```json
{
  "schema_version": "2.0",
  "sprint": "sprint1",
  "experiment": "exp6b_wikitext103_byte_lm",
  "env": "local_rtx4060",
  "model": "su2_hybrid_overdamped",
  "seed": 42,
  "params_neural": 1500000,
  "params_q15_kb": 2929.7,
  "external_ram_mb": 0.0,
  "train_seq_len": 256,
  "K_train": 4,
  "steps": 5000,
  "wall_clock_s": 0.0,
  "tokens_per_sec_train": 0.0,
  "tokens_per_sec_eval": 0.0,
  "peak_vram_mb": 0.0,
  "metrics": {
    "bpb_1x": 0.0,
    "bpb_2x": 0.0,
    "bpb_4x": 0.0,
    "bpb_8x": 0.0,
    "bpb_4x_q15": 0.0,
    "bpb_4x_w8a8": 0.0,
    "bpb_4x_w4a4": 0.0
  },
  "physics_audit": {
    "lyap_lambda": null,
    "kick_recovery_pct": null,
    "s_act": null,
    "probe_r2": null
  },
  "checkpoint_path": "results/gpu/exp6b/su2_hybrid_s42.pt"
}
```

---

## 2. Four-Sprint Roadmap

### Sprint 0 — GPU Kernel Infrastructure & Fair-Baseline Specs *(Prerequisite)*

**Bottlenecks identified in baseline `code/models.py` & `code/exp5_byte_lm.py`:**
- `DeltaPolarizabilityGlialField.forward` (line 442) loops sequentially over `for t in range(T):` inside every tick $k$ (chokes GPU throughput at $T \ge 256$).
- `EwaldGlialField._exp_green_conv` (line 138) materializes an $O(T^2)$ `[H, T, T]` matrix.
- `exp5_byte_lm.py` runs CPU-only and queries `ColdNgramHashTier` in nested Python loops.

| Cloud Workspace (CPU) | Local PC Workspace (RTX 4060) |
| :--- | :--- |
| 1. Write exact architectural & parameter-parity specs for **`Flat-Gated-DeltaNet (+ RMSNorm)`** and **`ALiBi / NoPE GPT`** in `cloud_lab/baselines_spec.py`.<br>2. Formulate & validate **Convex Log-Prob / Leave-One-Out Cold Hash fusion** (`log((1-w) p_neural + w p_hash)`) at 160K on TinyShakespeare to confirm the Exp 5 "Hash Laziness" trap is eliminated ($\rho_{\text{term}}$ stays healthy, val BPB improves).<br>3. Finalize `result_v2.json` validator & shared diagnostics loader. | 1. Implement **chunkwise-parallel WY-form `DeltaPolarizability`** (chunk size $C \in \{32, 64\}$, dense Tensor-Core `bmm` intra-chunk) in `gpu_lab/kernels/chunk_delta.py` and verify `< 1e-5` parity vs. sequential `code/models.py`.<br>2. Replace $O(T^2)$ Ewald matrix with an **$O(T)$ chunkwise / associative-scan** Green's operator.<br>3. Build GPU training harness (`gpu_lab/train_lm.py`, `cuda`, `bf16` matmuls + `fp32` Cayley/quaternion geometry) and benchmark **tok/s & peak VRAM** vs. `Looped-TF` (`F.scaled_dot_product_attention`). |

- **Gate 0:** Chunkwise `SU(2)+Hybrid` matches sequential recurrence to `< 1e-5` across $T \in \{64, 256, 1024\}$ and delivers $\ge 5\times$ speedup on RTX 4060 at $T = 512$.

---

### Sprint 1 — Decisive Falsification Shootout *(Does $(S^2)^H$ LLG Beat Flat Gated DeltaNet?)*

**Core Question:** `DeltaPolarizabilityGlialField` is mathematically a unit-sphere Gated DeltaNet. Does $(S^2)^H$ Cayley-LLG + $SU(2)$ non-Abelian gauge geometry genuinely outperform a matched **flat $\mathbb{R}^D$ Gated DeltaNet (+ RMSNorm)** and **ALiBi / NoPE GPT** at 1M–3M params?

| Cloud Workspace (CPU) | Local PC Workspace (RTX 4060) |
| :--- | :--- |
| 1. **Formal Proof (`cloud_lab/theory_llg_transformer.md`):** Derive the small-angle tangent-space linearization (`LLG <=> Transformer* / DeltaNet`) and contraction bounds for `SU(2)+Hybrid`.<br>2. **Oscillatory Precession Filter (30K–80K):** Test $\gamma > 0$ (`SympLLG`, `Torque-Gated`) vs. $\gamma = 0$ (`Overdamped`) on **2-body Kepler orbits**, **1D wave PDE**, and **modular phase tracking** to establish where conservative Larmor precession strictly beats overdamped flow.<br>3. **Post-hoc Checkpoint Audit:** Pull Local's 1M–3M checkpoints and run SVD spectroscopy, $\lambda_L$, kick recovery, $S_{\text{act}}$, and quantization diagnostics. | 1. **Exp 6A — Fair Algorithmic Recheck (45K–100K, 3 seeds):** Re-run $S_3$ and 4-query MQAR adding **Flat Gated DeltaNet** and **ALiBi-TF** to verify whether `SU(2)+Hybrid`'s double-dissociation synergy holds against modern linear-attention baselines.<br>2. **Exp 6B — 1M–3M Raw Byte-Level LM Shootout** on a clean 50M–100M byte **WikiText-103 / FineWeb-Edu** slice ($T_{\text{train}} = 256 \to$ eval $1\times, 2\times, 4\times, 8\times = 2048$ B):<br>&nbsp;&nbsp;- `Byte-GPT (ALiBi / NoPE)`<br>&nbsp;&nbsp;- `Flat-Gated-DeltaNet (+ RMSNorm)` *(primary rival)*<br>&nbsp;&nbsp;- `SU(2)+Ewald`<br>&nbsp;&nbsp;- `SU(2)+Hybrid` (`Overdamped` vs. `Torque-Gated LLG`)<br>3. Report BPB ($1\times\text{–}8\times$), real tok/s, peak VRAM, and **zero-calibration Q1.15 / W8A8 / W4A4** drop. Push logs & checkpoints. |

- **Gate 1 (Go / Pivot):**
  - **PASS:** `SU(2)+Hybrid` beats `Flat-Gated-DeltaNet` clearly on at least one major axis ($8\times$ extrapolation, non-Abelian state tracking, or dramatically smaller W4A4/W8A8 drop via $S_{\text{act}} \le \sqrt{3}$) at competitive tok/s.
  - **PIVOT:** If `Flat-Gated-DeltaNet` matches or beats `SU(2)+Hybrid` across all axes including W4A4, record the negative result plainly and focus scaling effort on domains where $S^2$/$SU(2)$ geometry provably wins (non-Abelian tracking, ultra-low-bit quantization, and 2D spatial symmetries in Sprint 2).

---

### Sprint 2 — Track 2: 2D $D_4$-Equivariant Spin Lattices *(Othello & 2D Astrophysical PDEs)*

**Core Question:** Test `@cirnosad`'s flagship 2D claims (`J1–J2 Star`, `Four-Leaf Clover`, $G_{\text{Neum}} \to G_{\text{Dir}}$ shift upon "unburying", and 4K–32K SRAM-class Othello strength) against a **strictly parameter- and FLOP-matched $D_4$-equivariant CNN**, plus an exact-ground-truth 2D astrophysics benchmark.

| Cloud Workspace (CPU) | Local PC Workspace (RTX 4060) |
| :--- | :--- |
| 1. **2D Analytical Basis (`cloud_lab/d4_greens_theory.py`):** Construct exact 2D $D_4$ irrep basis ($A_1$ Helmholtz monopole, $B_1/B_2$ four-leaf clovers) and discrete $G_{\text{Neum}}, G_{\text{Dir}}$ Green's functions on $8\times 8$ and $16\times 16$ grids.<br>2. **Toy 2D Poisson Prototype (10K–30K):** Validate 0-param analytical stripping on $\nabla^2\Phi = 4\pi G\rho$ before GPU scaling.<br>3. **2D SVD Spectroscopy Audit:** Inspect Local's trained Othello and 2D PDE checkpoints — specifically checking whether a standard **$D_4$-CNN** learns the *same* Star/Clover/Green's modes or if $S^2$ LLG uniquely shifts UV $\to$ IR. | 1. **Track 2A — 2D Gravitational Poisson ($\nabla^2\Phi = 4\pi G\rho$) & Shallow-Water Wave PDE:** Train 2D $D_4$ Spinor-LLG (unburied vs. 40%-buried MLP) vs. matched **$D_4$-CNN** and **FNO** on $16\times 16$, testing grid-size OOD extrapolation ($16\times 16 \to 64\times 64$) and $K$-tick refinement.<br>2. **Track 2B — 8×8 Othello Shootout (4K–32K params / 8–64 KB Q1.15):** Train 2D $D_4$ Spinor-LLG (0% vs. 40% buried MLP) vs. matched **$D_4$-CNN** on oracle-labeled (Edax/Egaroucid) positions. Benchmark **0-ply raw policy/value AND equal-wall-clock search** vs. Edax / Egaroucid (benchmarking against `@cirnohappy`'s 12 KB table and checking SRAM-resident speed).<br>3. Push checkpoints & paired-game match logs (with Wilson 95% CIs). |

- **Gate 2:** Determine unambiguously whether $G_{\text{Neum}} \to G_{\text{Dir}}$ unburying and compact Othello strength are unique to $S^2$ Spinor-LLG or replicated by a $D_4$-CNN with fixed-point loss.

---

### Sprint 3 — 10M–15M Scaling + Multi-Tier `CarbonBrain v2` *(Conditional on Sprint 1)*

**Core Question:** Test `@cirnosad`'s Dec 24 scaling threshold claim (15M+ neural core + external hash table transitioning from clean syntax to grounded semantics/facts) and measure true silicon throughput vs. FlashAttention.

| Cloud Workspace (CPU) | Local PC Workspace (RTX 4060 + 32 GB DDR5) |
| :--- | :--- |
| 1. **Toy Extensions (160K–400K):** Test 4D $S^3$ quaternion spins and analytical `f0_frozen` English $\delta_{t-1}$ shift-layer stripping.<br>2. **Final Hostile-Referee Synthesis:** Audit all Local 10M–15M checkpoints, generate publication-grade comparative figures, and compile `reports/round3_scaling_and_track2.md` + archival PDF. | 1. **10M–15M Byte-LM Scaling:** Train winning `SU(2)+Hybrid` vs. matched **Flat Gated DeltaNet** & **ALiBi-GPT** on 100M–500M bytes of FineWeb-Edu / WikiText-103 using `torch.compile` (and Triton via WSL2 if profiling justifies it).<br>2. **DDR5 Tier-2 Cold Hash Engine (1–4 GB RAM):** Build a fast vectorized/C-backed suffix hash table with Cloud's validated convex/LOO fusion (zero Hash Laziness) and measure held-out BPB + factual recall.<br>3. **Silicon Roofline Benchmark:** Measure real **tok/s, VRAM, and W4A4/INT8 speed** vs. FlashAttention. |

---

## 3. Current Status Checklist

- [x] Baseline Track 1 & Round 2 pushed to `DevaRamadhan/spinor-llg-lab` (`2eb10ac`)
- [x] Local GPU verified (`RTX 4060 8 GB`, `coqui-env`, PyTorch `2.7.1+cu118`)
- [x] Joint research plan locked (`RESEARCH_PLAN.md`)
- [x] Sprint 0 (Local PC) — Chunkwise WY `DeltaPolarizability`, $O(T)$ Ewald, 2-Level $SU(2)$ Gauge Scan, GPU Harness & RTX 4060 Roofline (`6.35×` at $T=512$, `10.17×` at $T=1024$; Gate 0 PASSED, see `results/gpu/sprint0_parity_and_roofline.json`)
- [x] Sprint 0 (Cloud CPU) — Fair-Baseline Specs (`cloud_lab/baselines_spec.py`), LOO Convex Cold Hash Validation, & `result_v2.json` Auditor (`reports/sprint0_cloud_report.md`)
- [x] Sprint 1 (Local PC) — Exp 6A (46K 3-seed $S_3$ + MQAR) & Exp 6B (1.50M WikiText-103 7-model shootout + checkpoints; Gate 1 PASSED on non-Abelian $S_3$ +53.7 pp & zero-cal 4-bit `W4A4` -1.28 to -1.67 bpb, see `results/gpu/exp6a/` & `results/gpu/exp6b/`)
- [x] Sprint 1 (Cloud CPU) — Formal `LLG <=> Transformer*` Proof, Exp 6C Oscillatory Precession Filter, & Post-Hoc Causal Audit of Local 1.50M Checkpoints (`reports/sprint1_cloud_theory_and_precession.md`, `3be9c1a`)
- [x] Sprint 2 (Local PC) — Track 2A (2D Gravitational Poisson `16×16→64×64` & 2D Shallow-Water Wave) & Track 2B (8×8 Othello `15.5K` 2×2 Unburying Factorial + `5.5K` SRAM Pair, 200g Paired Matches, 35ms Equal-Wall-Clock Search, 2D SVD & $G_{\text{Dir}}/G_{\text{Neum}}$ Audit; Gate 2 RESOLVED: unburying & `J1-J2`/Green's shift replicated by matched `D4-CNN`, while `SU(2)` uniquely preserves $\lambda_L < 0$ contraction & bounded $S_{\text{act}} = 1.73$)
- [x] Sprint 2 (Cloud CPU) — 2D Analytical $D_4$ Basis (`cloud_lab/d4_greens_theory.py`), Toy 2D Poisson Stripping, & Independent Gate-2 Audit of Local Track 2 (`266e7d2`, `21da52d`)
- [x] Sprint 3 (Cloud CPU) — Exp 8 Upgrades A (`tanh*tanh`), B (`f0_stripped`), & 4D $S^3$ Negative Result (`reports/sprint3_cloud_s3_and_upgrades.md`, `21da52d`)
- [x] Sprint 3 (Local PC) — 12.00M WikiText-103 Scaling (`su2_hybrid_v2` W4A4 `1.770` vs `flat_deltanet` `3.272`, `-1.502 bpb`) + `1.53 GiB` Numba DDR5 `CarbonBrain v2` LOO Convex Fusion (`W4A4 = 1.637`, factual `1.464 bpb`) & RTX 4060 Silicon Roofline (`results/gpu/sprint3/`)
- [ ] Sprint 3 (Cloud CPU) — Final Hostile-Referee Synthesis (`reports/round3_scaling_and_track2.md` + archival PDF) of Local 12M Checkpoints & Full 4-Sprint Record
