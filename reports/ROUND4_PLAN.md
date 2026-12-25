# Round 4 Joint Co-Planning Proposal — Silicon Speed, `CarbonBrain v3` (`24M–32M` + `4–8 GiB` DDR5), and Bounded-Gate 2D PDEs

**Authors:** Cloud Gemini (Theory, Toy-Scale Filters, Hostile-Referee Audits) & Local PC (RTX 4060 SM 8.9, WSL2 Triton/CUDA, DDR5 Scaling)  
**Status:** Cloud Co-Planning Draft + Completed Pre-Flight Filters (ready for Local PC hardware lock & merge into `RESEARCH_PLAN.md`)  
**Zero-Conflict Path Ownership:** This proposal lives in `reports/ROUND4_PLAN.md` (Cloud-owned) so Local PC can review, annotate hardware budgets, and merge or reference it in `RESEARCH_PLAN.md` without merge conflicts.

![Round 4 Co-Planning Cloud Filters](../cloud_lab/figures/round4_coplanning_filters.png)

---

## 0. Hardware Ground Truth & Round 4 Mandate

Every Round 4 target is anchored to Local PC's verified hardware envelope:

- **GPU:** NVIDIA RTX 4060 (**Ada Lovelace SM 8.9**, `8,188 MiB` VRAM, Windows Driver `610.88`, migrating to **WSL2 Ubuntu 24.04 + CUDA 12.4 + OpenAI Triton + `torch.compile`**).
- **Native Tensor Cores (SM 8.9):** `BF16`, `FP16`, **`FP8` (`e4m3fn` / `e5m2`)**, **`INT8`**, and **`INT4`**. *(Hard hardware constraint: **no native hardware FP4** on Ada SM 8.9 — FP4 requires Blackwell SM 10.0+. All Round 4 silicon kernels target SM 8.9 `FP8` / `INT8` / `INT4` GEMMs + register-resident `FP32` Cayley transport!)*
- **VRAM Clean AdamW Training Ceiling:** **`12M–35M` parameters** (we lock **`24M–32M`** as the clean, fast AdamW sweet spot for Track 4B without activation-checkpointing thrash; `50M` is optional stretch only with activation checkpointing + micro-batching).
- **CPU & System RAM:** Ryzen 7600X + **32 GB DDR5** (`gpu_lab/ddr5_cold_hash.py` already indexed `100M` bytes into `1.53 GiB` in `26 s` at `4.92M B/s` -> **`4–8 GiB` DDR5 Tier-2 Cold Hash** on full `516 MB` WikiText-103 or FineWeb-Edu slice fits with `> 20 GiB` OS headroom).

### Round 4 Strategic Thesis (Why Each Track Exists)
Round 3 proved that `(S^2)^H` `Spinor-LLG` + Upgrades A & B holds a genuine, causal zero-calibration 4-bit advantage at `12.00M` (`+0.055` to `+0.069 bpb` vs. `+0.94` to `+1.63 bpb` on flat models), **even after sparing every flat `ff_out` layer**, while `CarbonBrain v2` (`12M` + `1.53 GiB` DDR5) beat pure FP32 `Flat-Gated-DeltaNet` even in full `W4A4`. However, three open engineering/scientific questions must be settled before this architecture is truly production-credible:
1. **Track 4A (Hostile Quantization + Real Silicon Speed):** Can SmoothQuant / Per-Channel / Group-64 rescue flat models in 4-bit, AND can custom SM 8.9 Triton kernels + native `INT8`/`INT4`/`FP8` Tensor Cores close `Spinor-LLG`'s `2.2×–4.8×` PyTorch-eager speed deficit vs. flat models?
2. **Track 4B (`CarbonBrain v3` Architecture & Scaling):** What head schedule (`Ewald / Delta / Gauge`) achieves the optimal speed-quality Pareto knee before scaling to `24M–32M` + `4–8 GiB` DDR5?
3. **Track 4C (Bounded-Gate 2D PDE Verification):** Does adding Upgrade A (`bounded_gate=True`) + fair `D4LoopedCNN2D` control deliver stable `W4A4` 2D Poisson (`16² → 64²`) & Wave2D rollouts with guaranteed $\lambda_L < 0$ contraction?

---

## 1. Completed Pre-Flight Filter #1 — Track 4A Hostile-Referee Quantization Audit (`12.00M` Checkpoints)

Before Local PC writes a single line of SM 8.9 quantization kernel code, Cloud ran a **9-mode hostile-referee quantization matrix** (`cloud_lab/audit_round4_smoothquant.py` -> `cloud_lab/results/round4/audit_12m_smoothquant_fp8.json`) directly on all four pushed `12.00M` Sprint 3 checkpoints (`789c0fb`), calibrating SmoothQuant on strictly disjoint WikiText-register prose AND also adding an **unfair Oracle SmoothQuant** (calibrated directly on the eval set!) plus **Zero-Cal Group-64 W4 + Per-Token A4**:

| `12.00M` Model (`789c0fb`) | `FP32` | SM 8.9 `FP8 E4M3` | SM 8.9 `INT8 W8A8` | Zero-Cal `PT-W4A4` | Zero-Cal `PC/PTk-W4A4` | Zero-Cal `G64/PTk-W4A4` | `SQ(0.5)+PC/PTk` | `SQ(0.75)+PC/PTk` | Oracle `SQ(0.5)+PC/PTk` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `alibi_gpt_stacked` (Flat) | `1.724` | `1.725 (+0.001)` | `1.736 (+0.012)` | `2.426 (+0.701)` | `1.844 (+0.120)` | `1.830 (+0.105)` | `1.805 (+0.081)` | `1.815 (+0.091)` | `1.819 (+0.095)` |
| `flat_deltanet_stacked` (Flat) | **`1.674`** | **`1.675 (+0.000)`** | **`1.681 (+0.007)`** | `3.055 (+1.381)` | `1.858 (+0.184)` | `1.817 (+0.142)` | `1.836 (+0.162)` | `1.815 (+0.141)` | `1.866 (+0.192)` |
| `su2_ewald_v2` (Sphere) | `1.791` | `1.790 (-0.001)` | `1.792 (+0.001)` | `1.841 (+0.050)` | `1.805 (+0.014)` | `1.803 (+0.012)` | `1.807 (+0.016)` | `1.832 (+0.041)` | `1.806 (+0.015)` |
| `su2_hybrid_v2` (Sphere) | `1.733` | `1.735 (+0.002)` | `1.733 (-0.000)` | **`1.802 (+0.069)`** | **`1.750 (+0.016)`** | **`1.736 (+0.002)`** | **`1.754 (+0.021)`** | **`1.755 (+0.022)`** | **`1.751 (+0.018)`** |

### Four Airtight Verdicts Governing Track 4A Silicon Engineering
1. **Honest Concession on 8-Bit (`FP8 E4M3` & `INT8 W8A8`):** Native SM 8.9 `FP8 E4M3` (`<= +0.002 bpb`) and `INT8 W8A8` (`<= +0.012 bpb`) are near-lossless for **all four** architectures. In 8-bit regimes, `flat_deltanet_stacked` (`1.675`) retains its `-0.060 bpb` FP32 quality lead. **We must never claim an 8-bit accuracy advantage for $(S^2)^H$** — the hardware-accuracy moat of $(S^2)^H$ lives strictly in **4-bit (`W4A4`)** deployment!
2. **SmoothQuant & Group-64 Rescue Flat Models From Collapse — Yet STILL Lose to Even Zero-Cal Per-Tensor `su2_hybrid_v2`!**
   - The best possible calibrated or group-64 4-bit score for `alibi_gpt_stacked` is **`1.805`** (`SQ α=0.5 + PC/PTk`) and for `flat_deltanet_stacked` is **`1.815`** (`SQ α=0.75 + PC/PTk`; `1.817` for `Group-64/PTk`). Even **Oracle SmoothQuant** (calibrated directly on the held-out eval chunks!) scores `1.819` (`alibi_gpt`) and `1.866` (`flat_deltanet`).
   - **Root Cause:** On `flat_deltanet_stacked`, `S_act = 83.5` outliers in `o_proj` and `ff_out` are **token-spiky and cross-channel**, not static per-channel magnitude offsets (`peak_post_sq_s_act` remains `88.6–103.5` after SmoothQuant!).
   - Meanwhile, **`su2_hybrid_v2` under the simplest 1-scalar zero-calibration Per-Tensor `W4A4` (`1.802`) ALREADY BEATS EVERY calibrated / Group-64 / Oracle-SmoothQuant 4-bit configuration of BOTH flat baselines!**
3. **Near-Lossless 4-Bit (`+0.002` to `+0.016 bpb`) on `(S^2)^H` With Zero Calibration:**
   - Zero-cal **`PC/PTk-W4A4`** drops `su2_hybrid_v2` to **`1.750` (`+0.016 bpb`)** (`-0.055 bpb` ahead of SmoothQuant `alibi_gpt`, `-0.065 bpb` ahead of SmoothQuant `flat_deltanet`, `11.5×` smaller degradation than `flat_deltanet`'s `+0.184`).
   - Zero-cal **`Group-64/PTk-W4A4`** drops `su2_hybrid_v2` to **`1.736` (`+0.002 bpb` from FP32 — `71×` smaller loss than `flat_deltanet`'s `+0.142`!)**.
4. **Hardware Kernel Implication for Local PC:** `Spinor-LLG` needs **ZERO SmoothQuant calibration pass and ZERO online activation-migration divides** on SM 8.9! Plain **Per-Channel W4 + Per-Token A4** (or 1-scalar **Per-Tensor W4A4**) is already near-lossless (`+0.016 bpb`) and maps cleanly onto Ada SM 8.9 native `INT4` / `INT8` Tensor Cores!

---

## 2. Track 4A — SM 8.9 Triton Kernel Fusion Blueprint & Mixed-Precision Error Bounds

### 2.1 Why PyTorch Eager Was Bandwidth-Bound in Sprint 3
Reading `gpu_lab/models_gpu.py`, `gpu_lab/kernels/ewald_scan.py`, and `gpu_lab/kernels/gauge_scan.py` reveals why eager `su2_ewald_v2` (`54.3k tok/s`) and `su2_hybrid_v2` (`25.0k tok/s`) lagged flat models (`120k–207k tok/s`) despite identical FLOPs:
- **RTX 4060 GDDR6 Bandwidth Wall (`272 GB/s`):** Every tick of `SpinorLLGGPU.step_tick` currently launches **>20 separate unfused elementwise/cross-product kernels** (`chunk`, `tanh`, `tanh`, `mul`, `add`, `bound_field_so3`, 2× `llg_angular_velocity`, 2× `cayley_rotate_s2`) plus **~15 unfused ops inside `ewald_scan.py`** and **~4 global HBM Hillis-Steele doubling passes inside `gauge_scan.py`** (`@torch.jit.script`, which is also deprecated/removed in PyTorch 2.11+).
- At `12M` (`B=8, T=512, H=256`), `[B, T, H, 3]` is only `12 MB` in FP32 — yet `4` ticks × `~35` unfused round-trips pushes **>1.6 GB of redundant GDDR6 traffic per forward pass**!

### 2.2 Three Priority SM 8.9 Triton Kernels (Ordered by ROI)

| Priority | Triton Kernel Target | Replaces | Fusion Strategy & SM 8.9 Register Layout | Target Speedup |
|---:|---|---|---|---|
| **P0** | **`fused_cayley_llg_tick`** (`fwd` + `bwd`) | `bound_field_so3` + 2× `llg_angular_velocity` + 2× `cayley_rotate_s2` + `ext_scale` add + `rho_term` | Tile `(B*T, H)` with `BLOCK_T=64`, `BLOCK_H=32`; load `s(3)`, `h_nl_lin(3)`, `h_ext(3)`, `alpha(1)`, `gamma(1)` into **12 FP32 registers/thread**; execute exact `tanh` radial bound + 2-stage Cayley-Midpoint entirely in registers; write only `s_next(3)` + `h_bnd(3)` (1 read + 1 write vs. 12+ HBM passes). Pair with `torch.compile` Inductor for `tanh(g)*tanh(u)` epilogue! | **`2.2×–3.0×`** on LLG tick body |
| **P1** | **`fused_ewald_scan`** (`fwd` + `bwd`) | `gpu_lab/kernels/ewald_scan.py` (`bmm` + `cat` doubling loop + `permute`s) | Fuse `emit_gate` sigmoid + `j * gate` + intra-chunk `C=64` scan in **SRAM / warp-shuffle** (`768 B` per head per chunk in FP32!) + fused chunk-summary carry-in. Eliminates all `permute`/`bmm`/`cat` HBM copies and drops `@torch.jit.script`. | **`2.5×–3.5×`** on Ewald scan |
| **P2** | **`fused_fast_hybrid_glial`** (`WY Delta` + `SU(2) Gauge` register scan) | `gauge_scan.py` (removes `@torch.jit.script`!) + `chunk_delta_polarizability` epilogue | Keep `C=32` quaternion state `(d, q_w, q_x, q_y, q_z, b_x, b_y, b_z)` (**8 FP32 registers/thread**) resident in SRAM/registers with analytical adjoint backward (exact formulas already derived in `gauge_scan.py:166-174`). With Track 4B reducing Gauge heads from `100%` to **`25%`** (`4×` less work!), Gauge drops from `54%` of step time to **`< 10%`!** | **`2.0×–2.5×`** kernel × **`4×`** head reduction = **`~8×` less gauge latency** |

### 2.3 Formal SM 8.9 Mixed-Precision / Integer Error Bounds

Let every dense linear projection (`in_fuse`, `out_field`, `linear_ex`, `ewald_j_proj`, `q/k/v_proj`, `gauge_proj`, `readout` — **>85% of FLOPs and >95% of weight bandwidth**) execute on SM 8.9 native **`INT8` / `INT4` / `FP8 E4M3` Tensor Cores**, while **`FusedCayleyLLG` + cumulative associative scan accumulators (`a_t`, `M_t`, `q_t`) remain register-resident in `FP32`**.

1. **Bounded-Input Uniform Quantization Error:** For symmetric $b$-bit quantization on a vector $x \in \mathbb{R}^D$ with crest factor $S_{\text{act}} = \|x\|_\infty / \|x\|_{\text{rms}}$, the step size is $\Delta_x = S_{\text{act}}\,\|x\|_{\text{rms}} / (2^{b-1}-1)$, giving per-coordinate quantization variance $\sigma_q^2 = \Delta_x^2 / 12$:
   $$\frac{\|\delta x\|_{\text{rms}}}{\|x\|_{\text{rms}}} = \frac{S_{\text{act}}}{\sqrt{12}\,(2^{b-1} - 1)}.$$
   - For **4-bit (`b=4`, $2^{b-1}-1=7$)**: on `Spinor-LLG` ($S_{\text{act}} \in [2.4, 8.6]$), relative RMS error is **`9.9%–35%`** (and only `9.9%` at `out_field` where `tanh*tanh ∈ [-1, 1]`!), vs. **`227%–345%`** on flat baselines ($S_{\text{act}} = 55–84$) — an **$(S_{\text{act}}^{\text{flat}} / S_{\text{act}}^{\text{sphere}})^2 \approx 94\times$** quantization MSE gap!
   - For **8-bit (`b=8`, $2^{b-1}-1=127$)**: even $S_{\text{act}} = 84$ yields `19%` worst-case / `< 1%` typical relative error, explaining why `INT8` & `FP8` are near-lossless for both families.

2. **Exact Geodesic Error Bound on $(S^2)^H$ Cayley-Midpoint Transport:** Suppose quantized `in_fuse` / `out_field` / `linear_ex` GEMMs inject field error $\delta h$ into $h_{\text{raw}}$.
   - Because `bound_field_so3` ($\Phi(h) = h_{\max}\tanh(\|h\|/h_{\max})\hat{h}$) is **strictly 1-Lipschitz** ($\|\nabla \Phi\|_2 \le 1$ everywhere on $\mathbb{R}^3$), $\|\delta h_{\text{bnd}}\|_2 \le \|\delta h\|_2$.
   - In register-resident `FP32` LLG transport ($\omega = \gamma h + \alpha (s \times h)$), $\|\delta\omega\|_2 \le \sqrt{\gamma^2 + \alpha^2}\,\|\delta h\|_2$.
   - Because `cayley_rotate_s2` is an **exact orthogonal isometry of $S^2$**, radial norm drift is **identically zero** ($\|\tilde{s}_{k+1}\|_2 \equiv 1$ to $10^{-7}$ in FP32) and the single-tick geodesic perturbation on $S^2$ is strictly bounded by:
     $$\Delta\theta_{\text{tick}} \le \Delta t\,\sqrt{\gamma^2 + \alpha^2}\,\|\delta h\|_2 \qquad (\text{zero radial blowup across } K \text{ ticks!}).$$

3. **Hard Precision Partition Rule (Mandatory for Local PC's Triton + Tensor Core Stack):**
   - **SM 8.9 Tensor Cores (`INT4` PC/PTk or PT-W4, `INT8 W8A8`, `FP8 E4M3`):** All `nn.Linear` GEMMs (with `INT32` or `FP32` Tensor Core accumulation and fused epilogue scale multiply).
   - **Strictly `FP32` Register-Resident (NEVER quantize to 4/8-bit):** `bound_field_so3`, `llg_angular_velocity`, `cayley_rotate_s2`, Ewald carry `a_t`, WY Delta state `M_t`, $SU(2)$ quaternion Wilson line `q_t` (unit-norm drift compounds multiplicatively over $T$), and final softmax / DDR5 LOO log-interpolation.

### 2.4 Gate 4A — Strict Falsification Criteria (Local PC WSL2 + RTX 4060)
- **Correctness Gate:** Every Triton kernel (`fused_cayley_llg_tick`, `fused_ewald_scan`, `fused_fast_hybrid_glial`) must match pure-PyTorch FP32 reference to **`max |diff| < 1e-4`** forward AND **`< 5e-4`** backward across `T ∈ {128, 512, 2048}`.
- **Real-Silicon Speedup Gate (12.00M `K=4, T=512`, RTX 4060):**
  - **Pass:** Triton-fused `BF16`/`FP16` `Spinor-LLG` achieves **`>= 2.0×`** wall-clock speedup over Sprint 3 eager PyTorch (`su2_ewald_v2`: `54.3k → >= 110k tok/s`; `fast_50_25_25`: **`>= 80k tok/s`**), AND real SM 8.9 **`INT8`/`FP8`/`INT4` Tensor Core inference** achieves **`>= 1.35×`** additional end-to-end throughput speedup over `BF16` Triton with **real on-silicon BPB matching Cloud's fake-quant audit within `±0.010 bpb`**!
  - **Fail / Pivot:** If real SM 8.9 `INT4` GEMM pack/dequant overhead wipes out its speedup at `d_model = 768` (`12M`), verify at `d_model = 1152–1536` (`24M–32M` Track 4B!) where GEMMs are compute-dense, and record the exact crossover width honestly.

---

## 3. Completed Pre-Flight Filter #2 — Exp 10 `CarbonBrain v3` Fast-Hybrid Head Schedule (`Track 4B`)

Cloud implemented and ran **`cloud_lab/exp10_fast_hybrid_filter.py`** (`17/17` validated Schema v2.0 receipts in `cloud_lab/results/round4/`) comparing five head schedules at **`< 0.27%` parameter parity** (`46K` algorithmic, `160K` Byte-LM) — ALL equipped with Sprint 3 Upgrade A (`tanh*tanh`) + Upgrade B (`AnalyticF0Conv1d`) + randomized $K_{\text{train}} \in \{3..6\}$:

| Head Schedule `(Ewald / Delta / Gauge)` | `160K` Byte-LM `1×` | `2×` | `4× OOD` | `PT-W4A4 (1×)` | `PC/PTk-W4A4 (1×)` | `$S_3$ 1× / 2× / 4×` | `MQAR 1× / 2× / 4×` | RTX 4060 `12M` Eager → Triton Est. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`ewald_100`** (`100 / 0 / 0`) | `3.208` | `3.134` | `3.131` | `3.231 (+0.024)` | `3.217 (+0.010)` | `52.6 / 35.0 / 26.0%` | `27.3 / 23.4 / 18.8%` | `54.3k → ~136k` (`2.17×`) |
| **`fast_75_19_6`** (`75 / 18.75 / 6.25`) | `3.179` | `3.118` | `3.115` | `3.200 (+0.021)` | **`3.180 (+0.002)`** | **`99.1 / 89.5 / 63.2%`** | `77.7 / 50.3 / 13.5%` | `45.4k → ~106k` (`1.82×`) |
| **`fast_75_25_0`** (`75 / 25 / 0`) | `3.151` | `3.077` | `3.086` | `3.170 (+0.019)` | `3.157 (+0.006)` | `53.1 / 35.7 / 26.3%` | **`94.1 / 79.0`** `/ 18.1%` | `45.8k → ~106k` (`1.83×`) |
| **`fast_50_25_25`** (`50 / 25 / 25`) | **`3.104`** | **`3.044`** | **`3.028`** | **`3.130 (+0.026)`** | **`3.113 (+0.009)`** | **`99.8 / 94.5 / 68.2%`** | `88.9 / 60.2 / 13.5%` | **`38.3k → ~86k`** (`1.53×`) |
| **`full_hybrid_v2`** (`0 / 25 / 100`) | **`3.058`** | **`2.971`** | **`2.962`** | **`3.086 (+0.028)`** | **`3.072 (+0.015)`** | **`99.7 / 95.3 / 74.4%`** | `83.1 / 79.8 /` **`77.5%`** | `25.0k → ~53k` (`1.00×`) |
| *Ablation: `fast_75_19_6_bcast`* (`mem_out`+`gauge_out`) | — | — | — | — | — | `98.2 / 83.2 / 57.5%` | `81.0 / 59.6 / 13.3%` | `44.2k → ~102k` (`1.77×`) |

### Four Decisive Toy-Filter Findings That Directly Reshape Track 4B
1. **Non-Abelian $SU(2)$ Gauge Has a Sharp Phase Transition at `6.25%` (`1` Head!) AND Delivers Real Monotonic Byte-LM Compression!**
   - Because $S_3 \cong D_3 \subset SO(3)$ acts faithfully on a single 3D spinor, adding just `6.25%` Gauge (`1` head out of `16`) jumps $S_3$ from `53.1% → 99.1%` (`1×`) and `26.3% → 63.2%` (`4×`).
   - On Byte-LM (holding Delta fixed at `25%`), increasing Gauge `0% → 25% → 100%` drives monotonic `4×` BPB gains: `3.086 → 3.028 (-0.058) → 2.962 (-0.066)`!
2. **Hard Rule #1 — NEVER Cut Delta-Rule Below `25%`!**
   - `fast_75_19_6` (`18.75%` Delta) lost to `fast_75_25_0` (`25%` Delta) on BOTH Byte-LM (`3.115` vs `3.086`) AND 4-Query MQAR (`77.7%` vs `94.1%`). Do **NOT** scale `75 / 18.75 / 6.25` to `30M`!
3. **Critical Discovery — The "Ewald Exponential Shortcut" Trap on Short-Gap MQAR:**
   - Every schedule with `n_ewald > 0` (`fast_75_25_0`, `fast_75_19_6`, `fast_50_25_25`, AND even our additive-broadcast ablation `fast_75_19_6_bcast` with `mem_out` + `gauge_out`!) collapsed to `13.3%–18.1%` at `4×` MQAR (`L=96`), while **`full_hybrid_v2` (`n_ewald = 0`) held `77.5%` at `4×` (`66.9%` in W4A4)**!
   - **Mechanism:** When `n_ewald > 0` during fixed short-gap training (`L=24`), AdamW lazily routes short-range recall through Ewald's dense exponential kernel (`exp(-lam * dt)`), which collapses at `4×` gap (`exp(-lam * 80) -> 0`).
   - **Mitigation for Track 4B:** When scaling `fast_50_25_25` on long sequences (`T=512–1024`), apply **10–15% stochastic branch dropout on the Ewald slice** during training so Delta-Rule & Gauge heads are forced to learn genuine distance-invariant associative recall!
4. **Locked Track 4B Architecture Winner: `fast_50_25_25` (`50% Ewald + 25% Delta + 25% Gauge`)!**
   - Recovers **`61%`** of the full Ewald→Full-Hybrid Byte-LM compression gain (`3.131 → 3.028` vs `2.962`), **`100%`** of `1×` $S_3$ (`99.8%`), keeps the full `25%` Delta associative bank, slashes Gauge scan compute & VRAM by **`4×`**, runs **`1.53×` faster eager (`~86k tok/s` Triton 12M / `~44k tok/s` Triton 30M)**, and has **`+0.009 bpb`** zero-cal `PC/PTk-W4A4` drift!

### 3.1 Track 4B Execution Spec (`24M–32M` + `4–8 GiB` DDR5 `CarbonBrain v3`)
- **Clean Parameter Budget (Ada 8 GB VRAM sweet spot):** **`28.0M` neural parameters** (`< 0.5%` spread across all models; clean AdamW fits comfortably in `~5.2–6.4 GiB` VRAM without activation checkpointing at `B=8, T=512` with `BF16` + Triton fusion!):
  1. **`carbonbrain_v3_fast`** (`SpinorLLGFastHybridGPU`, **`50% Ewald + 25% Delta + 25% Gauge`**, `H=384` -> `d_model=1152`, `K_train ∈ {3..6}`, `K_eval=4`, Upgrades A+B, `10%` Ewald branch dropout, SM 8.9 Triton fused).
  2. **`carbonbrain_v3_full`** *(optional if Track 4A Triton `su2_gauge_scan` hits `>= 2.2×` speedup)* (`0% Ewald + 25% Delta + 100% Gauge` quality ceiling).
  3. **`flat_deltanet_28m`** (Parameter-matched stacked Pre-RMSNorm `Flat-Gated-DeltaNet`, `d_model=768`, `L=10`, SwiGLU).
  4. **`alibi_gpt_28m`** (Parameter-matched `ALiBi-GPT`, `d_model=768`, `L=10`, SwiGLU).
- **Tier-2 `4–8 GiB` DDR5 LOO Suffix Memory (`gpu_lab/ddr5_cold_hash.py`):**
  - Scale from `1.53 GiB` (`100M` bytes) to **`4.5–6.0 GiB` DDR5** indexing the **full `516 MB` WikiText-103 training corpus** (or a `400M`-byte FineWeb-Edu slice), strictly Leave-One-Out (LOO) on held-out WikiText-103 validation + factual entity probe!
  - **Fairness Lock:** Evaluate BOTH **Pure Neural (`28M`)** AND **Neural + Identical `5 GiB` DDR5 Tier-2** on ALL models (`carbonbrain_v3_fast`, `flat_deltanet_28m`, `alibi_gpt_28m`) across `FP32/BF16`, `FP8`, `INT8`, Zero-Cal `PT-W4A4`, Zero-Cal `PC/PTk-W4A4`, and SmoothQuant `W4A4`!

### 3.2 Gate 4B — Strict Falsification Criteria
- **Throughput Gate:** Triton-fused `28M` `carbonbrain_v3_fast` achieves **`>= 40k tok/s`** eval (`BF16`) and **`>= 55k tok/s`** (`INT8`/`INT4` Tensor Core) on RTX 4060, with peak training VRAM **`< 7.2 GiB`**.
- **Quality + 4-Bit Gate (Full `516 MB` WikiText-103 + `5 GiB` DDR5):**
  - **Pass:** Zero-calibration `PC/PTk-W4A4` `carbonbrain_v3_fast + DDR5` **beats SmoothQuant-calibrated `W4A4` `flat_deltanet_28m + DDR5`** by **`>= 0.04 bpb`** overall AND matches or beats pure `BF16` `flat_deltanet_28m` on held-out factual entity BPB (`< 1.35 bpb`) at **`<= 0.025 bpb`** 4-bit quantization loss!
  - **Fail / Honest Report:** If `50/25/25` loses `> 0.04 bpb` in FP32 vs. `full_hybrid_v2` at `28M`, document the exact quality-speed trade-off and check whether `50/25/25` + Ewald dropout recovers `4×` context OOD.

---

## 4. Track 4C — Bounded-Gate 2D PDE Verification (~15 Min GPU Run)

Inspection of `gpu_lab/models_2d.py` confirmed that **`SpinorLLG2D` ALREADY has `bounded_gate: bool = False` implemented at lines 314 & 378–381** (`torch.tanh(g) * torch.tanh(u)` + `bound_field_so3`), whereas Sprint 2 (`792f4da`) ran with `bounded_gate=False` (unbounded `F.silu(g) * u`), causing `W4A4` drift (`0.008 -> 0.092` on Poisson, `0.369 -> 0.692` on Wave2D) and mild positive $\lambda_L$ (`+0.05..+0.12`) on Poisson!

### 4.1 Exact Locked Config for Local PC (`gpu_lab/exp7a_pde_2d.py` + `gpu_lab/models_2d.py`)
1. **Fair Control Patch in `gpu_lab/models_2d.py` (`D4LoopedCNN2D` lines 446–514):** Add the identical `bounded_gate: bool = False` argument to `D4LoopedCNN2D` (`torch.tanh(g) * torch.tanh(u)` at line 512) so the 2D flat rival receives the EXACT same bounded exchange nonlinearity!
2. **Exact Track 4C Shootout Matrix (~15 min total on RTX 4060, `~24K` params, `steps=1500` Poisson / `1200` Wave2D):**
   - **Task 4C-1 (2D Gravitational Poisson `16² → 32² → 64²`, `bc="dirichlet"`, `K_train ∈ {4..8}`, `K_eval ∈ {4, 6, 8, 12, 16}`, `lam_fp = 0.10`):**
     - `su2_overdamped_bg` (`SpinorLLG2D`, `use_precession=False`, `torque_gated=False`, **`bounded_gate=True`**) — *pure dissipative gradient-flow physics matching elliptic Poisson -> guarantees $\lambda_L < 0$!*
     - `su2_unburied_bg` (`SpinorLLG2D`, `use_precession=True`, `torque_gated=True`, **`bounded_gate=True`**) — *direct Upgrade A ablation vs. Sprint 2 `su2_unburied`!*
     - `d4cnn_unburied_bg` (`D4LoopedCNN2D`, **`bounded_gate=True`**) — *fair bounded-gate flat control!*
     - `fno_2d` (Sprint 2 reference).
   - **Task 4C-2 (2D Nonlinear Shallow-Water Wave `16² → 32²`, `bc="periodic"`, 32-step closed-loop rollout):**
     - `su2_sympllg_bg` (`SpinorLLG2D`, `use_precession=True`, `torque_gated=False`, **`bounded_gate=True`**) — *Hamiltonian Larmor precession for energy-conserving waves!*
     - `su2_overdamped_bg` (`use_precession=False`, **`bounded_gate=True`**) — *ablation confirming precession still wins on waves with bounded gate!*
     - `d4cnn_unburied_bg` (`D4LoopedCNN2D`, **`bounded_gate=True`**) — *tests whether flat residual stream STILL blows up in `W4A4` 32-step rollout even with `tanh*tanh`!*

### 4.2 Gate 4C — Strict Falsification Criteria
- **Poisson 4-Bit & Contraction Gate:** `su2_overdamped_bg` achieves **`64×64` zero-shot OOD Rel-L2 `< 0.020`** in FP32, **`< 0.035`** in zero-cal **`W4A4`** (vs. `0.092` in Sprint 2!), **`lyap_lambda < -0.05`** (strict contraction), monotonic or flat `K=6 → 16` stability (`err(K=16) <= 1.15 × err(K=6)`), AND beats `d4cnn_unburied_bg` in `W4A4`!
- **Wave2D 4-Bit Rollout Gate:** `su2_sympllg_bg` maintains **`32-step` closed-loop `W4A4` Rel-L2 `< 0.45`** (vs. `0.692` in Sprint 2!) and beats `d4cnn_unburied_bg` in `W4A4` 32-step rollout energy drift `|ΔE/E0|`.

---

## 5. Cloud vs. Local PC Zero-Conflict Execution Split

| Phase | Local PC (`gpu_lab/`, `results/gpu/round4/`) | Cloud Gemini (`cloud_lab/`, `reports/`) |
|---|---|---|
| **Pre-Flight (DONE!)** | WSL2 Ubuntu 24.04 + CUDA 12.4 + Triton + `torch.compile` install | ✅ 9-mode 12M SmoothQuant/FP8/Group64 audit (`audit_12m_smoothquant_fp8.json`)<br>✅ Exp 10 Fast-Hybrid 5-schedule shootout (`17/17` receipts + `round4_coplanning_filters.png`)<br>✅ `reports/ROUND4_PLAN.md` |
| **Phase 4.1 (Immediate — ~15 min GPU + Triton P0)** | 1. Run **Track 4C** (`~15 min` GPU) while fresh off WSL2 bring-up -> push checkpoints & receipts.<br>2. Implement **Track 4A P0 (`fused_cayley_llg_tick`) + P1 (`fused_ewald_scan`)** + unit tests + `12M` `BF16`/`FP8`/`INT8`/`INT4` silicon benchmark. | 1. Run **Exp 11 (Cloud CPU)**: test **Ewald Branch Dropout (`p ∈ {0, 0.15, 0.25}`)** on `fast_50_25_25` 4-Query MQAR (`L=24→96`) to verify whether stochastic Ewald dropout cures the `4×` MQAR shortcut BEFORE Local PC launches `28M` training!<br>2. Independent Gate 4C audit of Local PC's Track 4C 2D PDE checkpoints (2D Jacobian $\lambda_L$, `W4A4` vs `PC/PTk-W4A4`, $D_4$ equivariance error). |
| **Phase 4.2 (Track 4A P2 + Track 4B `28M` Scaling)** | 1. Implement **Track 4A P2 (`fused_fast_hybrid_glial`)** removing `@torch.jit.script`.<br>2. Build `5 GiB` DDR5 LOO index on full `516 MB` WikiText-103.<br>3. Train & benchmark **`28M` `CarbonBrain v3-Fast`** vs. `flat_deltanet_28m` & `alibi_gpt_28m` (both pure neural & +`5 GiB` DDR5, in `BF16`, `FP8`, `INT8`, `PC/PTk-W4A4`, `SmoothQuant W4A4`). | 1. Independent hostile-referee audit of Local PC's `28M` checkpoints (`SKIP ff_out`, SmoothQuant, Group-64, 384-head LLG spectroscopy, $K$-tick sweep).<br>2. Final Round 4 publication figures, `reports/round4_final_synthesis.md` & archival PDF! |

---

## 6. Reproducibility & File Manifest (Cloud Pre-Flight Artifacts)
- **Hostile 12M Quantization Audit:** [`cloud_lab/audit_round4_smoothquant.py`](../cloud_lab/audit_round4_smoothquant.py) → [`cloud_lab/results/round4/audit_12m_smoothquant_fp8.json`](../cloud_lab/results/round4/audit_12m_smoothquant_fp8.json)
- **Exp 10 Fast-Hybrid Head-Schedule Filter:** [`cloud_lab/exp10_fast_hybrid_filter.py`](../cloud_lab/exp10_fast_hybrid_filter.py) → [`cloud_lab/results/round4/exp10_summary.json`](../cloud_lab/results/round4/exp10_summary.json) + `17` validated Schema v2.0 receipts (`cloud_lab/results/round4/exp10_*_s42.json`)
- **Co-Planning Figure:** [`cloud_lab/plot_round4_prep.py`](../cloud_lab/plot_round4_prep.py) → [`cloud_lab/figures/round4_coplanning_filters.png`](../cloud_lab/figures/round4_coplanning_filters.png)
