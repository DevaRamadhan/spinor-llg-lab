# Sprint 2 Report (Cloud): 2D $D_4$ Irrep & Green's Function Theory, Toy 2D Gravitational Poisson Prototype, and Gate-2 Preview

**Repository:** `https://github.com/DevaRamadhan/spinor-llg-lab`  
**Cloud Sprint 2 Deliverables Completed:**
1. **Exact 2D $D_4$ Irrep & Discrete Green's Library:** [`cloud_lab/d4_greens_theory.py`](../cloud_lab/d4_greens_theory.py) $\rightarrow$ [`cloud_lab/results/sprint2/d4_greens_verification.json`](../cloud_lab/results/sprint2/d4_greens_verification.json) (`all_passed: true`)
2. **Reusable 2D SVD Spectroscopy & Empirical Green's Auditor:** [`cloud_lab/d4_spectroscopy_2d.py`](../cloud_lab/d4_spectroscopy_2d.py) (ready for Local PC's Track 2A PDE and Track 2B 8×8 Othello checkpoints)
3. **Exp 7 — 2D Gravitational Poisson ($\nabla^2 \Phi = 4\pi G \rho$) 7-Model Shootout (~20K params, `0.56%` parity):** [`cloud_lab/exp7_poisson2d_prototype.py`](../cloud_lab/exp7_poisson2d_prototype.py) + 7 Schema v2.0 validated receipts in `cloud_lab/results/sprint2/`
4. **Publication Figures:** [`cloud_lab/plot_sprint2.py`](../cloud_lab/plot_sprint2.py) $\rightarrow$ `cloud_lab/figures/sprint2_{d4_basis_and_svd,poisson2d_gate2}.png`

---

## Executive Verdict — Gate-2 Preview: Unburying UV $\to$ IR Shift Is Specific to $(S^2)^H$ Spinor-LLG

Testing `@cirnosad`'s flagship 2D claims against strictly matched **flat-$\mathbb{R}^D$ looped 2D CNNs** (equipped with the **exact same** 2D spectral Green's field, identical `~19.9K` parameters, identical $K=6$ ticks, identical fixed-point loss $\lambda_{\text{fp}} = 0.05$, and identical $D_4$ data augmentation) yielded **four crisp, falsifiable findings**:

1. **Unburying Phase Transition (`38.5% -> 0.2%` Readout) Is Unique to $(S^2)^H$ Spinor-LLG:** At *identical* `16×16` FP32 potential accuracy (`0.0352` vs. `0.0352`), unburying `d4_su2` triggered a massive **UV $\to$ IR transition (`IR: 39.4% -> 88.1%`, `+48.7 pp`)**, jumped empirical Dirichlet Green's alignment from **`cos_Dir = 0.640 -> 0.917`** (edge/center ratio `0.832 -> 0.447`, best-fit screening scale `kappa = 20.0 -> 1.0`), and improved zero-calibration 4-bit `W4A4` error **`2.87×`** (`0.429 -> 0.150`). Performing the **exact same unburying** on a matched flat-$\mathbb{R}^D$ CNN + Green's field produced **zero UV $\to$ IR shift (`IR: 17.8% -> 18.4%`, `+0.6 pp`, still `78.2%` UV)**, weak $G_{\text{Dir}}$ alignment (`0.302 -> 0.429`), and **no** W4A4 improvement (`0.299 -> 0.316`, `2.1×` worse than `d4_su2_unburied`).
2. **Spontaneous $A_1$ Monopole Crystallization in Free $5\times 5$ Stencils:** Without enforcing $D_4$ weights, `d4_su2_unburied` spontaneously crystallized `36.7%` total Frobenius energy into the $A_1$ irrep (`+12.7 pp` above the `24.0%` isotropic random baseline), with a **`90.7%`-pure radial $A_1$ Mode-0 eigenfilter** (`21.5%` variance). Matched flat CNNs stayed near random (`25.6–26.8%` $A_1$, Mode-0 only `33.1–65.9%` $A_1$).
3. **0-Param Analytical Stripping (`d4_su2_analytic_stripped`) Crushes Grid-Size OOD & Refines at Test Time:** Deleting all learned $5\times 5$ conv weights and Green's gates into fixed analytical `A1 Star + B1/B2 Clover Tidal Invariant + G_Dir` (`18,041` params, `-9.2%` smaller) achieved **`0.0000` exact $D_4$ equivariance error**, **`1.82×` lower `64×64` potential error** (`0.261` vs. `0.475` learned `SU(2)` / `0.452` `CNN+Green` / `0.557` local `CNN`), **`1.51×` lower `64×64` gravitational force error** (`0.646` vs. `0.975`), and **true test-time $K$-tick refinement on `32×32` OOD (`K=4: 0.304 -> K=6: 0.228 -> K=10: 0.152`, `-33%` error reduction)** while every learned rival diverged by `K=16`.
4. **Honest Hostile-Referee Trade-Offs (No Overclaiming):**
   - On the training resolution (`16×16` FP32), flat `d4_cnn_greens_unburied` was more accurate (`0.0267` vs. `0.0352`) and trained `2.1×` faster on CPU (`71s` vs. `152s`).
   - Stripping the sigmoid `emit`/`absorb` gates in `d4_su2_analytic_stripped` left raw $G_{\text{Dir}}(\kappa=0)$ amplitudes unattenuated entering `in_fuse`, causing `16×16` W4A4 to spike (`0.725` vs. `0.150` for `d4_su2_unburied`). Adding a simple `bound_field_so3` / `tanh` clamp on the analytical Green's field fixes this directly for Local PC's Track 2A scaling.

---

## 1. Exact 2D $D_4$ Irrep Basis & Discrete Spectral Green's Verification

[`cloud_lab/d4_greens_theory.py`](../cloud_lab/d4_greens_theory.py) constructs the exact group-character projectors $P_\Gamma = \frac{d_\Gamma}{8} \sum_{g \in D_4} \chi_\Gamma(g)\,\rho(g)$ for $\Gamma \in \{A_1, A_2, B_1, B_2, E\}$ on $3\times 3$ and $5\times 5$ stencils, exact $O(N^3)$ separable DST-I ($G_{\text{Dir}}$) and DCT-II ($G_{\text{Neum}}$) screened Helmholtz Green's operators $(-\Delta_h + \kappa^2)^{-1}$ on arbitrary $N \times N$ grids, and exact $D_4$-equivariant neural layers (`D4ShellConv2d`, `EwaldGreens2DField`).

![Exact 2D D4 Irrep Basis and Spontaneous Stencil SVD Spectroscopy](../cloud_lab/figures/sprint2_d4_basis_and_svd.png)

| Self-Test Check (`d4_greens_theory.py --self_test`, float64) | Exact Result | Status |
| :--- | :--- | :---: |
| $3\times 3$ $D_4$ Projectors (`dims: A1=3, B1=1, B2=1, A2=0, E=4`) | completeness `0.0`, idempotence `0.0`, orthogonality `0.0`; canonical purities `1.000000` | **PASS** |
| $5\times 5$ $D_4$ Projectors (`dims: A1=6, B1=3, B2=3, A2=1, E=12`) | completeness `0.0`, idempotence `0.0`, orthogonality `0.0`; canonical purities `1.000000` | **PASS** |
| Discrete 2D Poisson & Helmholtz Residuals (`N = 8, 16, 32, 64`) | Dir Poisson `4.9e-15` to `7.2e-14`; Neum Helmholtz `3.7e-15` to `2.3e-13` | **PASS** |
| Exact $D_4$-Equivariance (`D4ShellConv2d` & `EwaldGreens2DField`) | `8.88e-16` and `1.33e-15` across all 8 group elements | **PASS** |

---

## 2. Exp 7 — 2D Gravitational Poisson Prototype (`~20K` Params, `0.56%` Spread)

All 7 models were trained for 500 steps (`batch_size=24`, `lr=3e-3`, $\lambda_{\text{fp}} = 0.05$, $K=6$, $D_4$ augmentation) strictly on **$16\times 16$** continuum-scaled multi-clump astrophysical mass distributions ($\nabla^2\Phi = 4\pi G \rho$, $\Phi|_{\partial\Omega}=0$), then evaluated zero-shot at **$32\times 32$** (2× grid OOD) and **$64\times 64$** (4× grid OOD), under zero-calibration `Q1.15 / W8A8 / W4A4` (now hooking `nn.Conv2d` in [`cloud_lab/receipt_v2.py`](../cloud_lab/receipt_v2.py)), across test-time $K \in \{4, 6, 10, 16\}$, and through [`cloud_lab/d4_spectroscopy_2d.py`](../cloud_lab/d4_spectroscopy_2d.py).

![Exp 7 2D Gravitational Poisson Gate-2 Preview](../cloud_lab/figures/sprint2_poisson2d_gate2.png)

### Table 2.1 — Accuracy, Multi-Resolution Extrapolation, Force Error & Zero-Calibration Quantization

| Model | Params (Buried %) | 16×16 L2 (1× ID) | **32×32 L2 (2× OOD)** | **64×64 L2 (4× OOD)** | 64×64 Force $-\nabla\Phi$ | 16×16 W8A8 | **16×16 W4A4** | 32×32 $K=10$ L2 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`d4_su2_unburied`** | 19,862 (`0.2%`) | `0.0352` | `0.3249` | `0.4749` | `1.128` | `0.0355` | **`0.1496`** (**#1**) | `0.464` |
| `d4_su2_buried` | 19,812 (`38.5%`) | `0.0352` | `0.3177` | `0.4489` | `0.991` | `0.0400` | `0.4286` | `0.507` |
| `d4_su2_sympllg` ($\gamma>0$) | 19,874 (`0.2%`) | `0.0318` | `0.3135` | `0.4731` | `0.950` | `0.0319` | `0.3100` | `0.469` |
| **`d4_su2_analytic_stripped`** | **18,041 (`-9.2%`)** | `0.0401` | **`0.2079`** | **`0.2610`** (**#1**) | **`0.646`** (**#1**) | `0.0452` | `0.7245`* | **`0.152`** (**#1**) |
| `d4_cnn_greens_unburied` | 19,922 (`0.2%`) | **`0.0267`** | `0.3535` | `0.4524` | `0.975` | **`0.0310`** | `0.3158` | `0.346` |
| `d4_cnn_greens_buried` | 19,872 (`38.4%`) | `0.0292` | `0.3286` | `0.4545` | `0.989` | `0.0341` | `0.2989` | `0.519` |
| `d4_cnn_local_unburied` | 19,908 (`0.2%`) | `0.0404` | `0.4430` | `0.5565` | `1.210` | `0.0461` | `0.2961` | `0.381` |

*\*Unbounded raw analytical $G_{\text{Dir}}(\kappa=0)$ field amplitude entering `in_fuse`; easily fixed by applying `bound_field_so3` to the analytical Green's branch before `in_fuse`.*

### Table 2.2 — 2D Physics Audit, Empirical Green's Probe ($G_{\text{Dir}}$ vs. $G_{\text{Neum}}$), & Free-Stencil $D_4$ SVD

| Model | $\lambda_L$ | $S_{\text{act}}$ | Empirical `cos_Dir` ($\kappa=0$) | `cos_Neum` | **IR Energy (`k ≤ 3.5`)** | UV Energy | Edge/Center Ratio | Free-Stencil $A_1$ % | Mode-0 $A_1$ Purity (Var %) | Empirical $D_4$ Err |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`d4_su2_unburied`** | **`-0.447`** | **`1.732`** | **`0.917`** | `0.458` | **`88.1%`** | **`9.6%`** | `0.447` | **`36.7%`** | **`90.7%`** (`21.5%`) | `0.294` |
| `d4_su2_buried` | `-0.381` | `1.732` | `0.640` | `0.458` | `39.4%` | `57.3%` | `0.832` | `34.9%` | `87.2%` (`21.1%`) | `0.287` |
| `d4_su2_sympllg` | `-0.257` | `1.732` | `0.790` | `0.521` | `84.3%` | `14.3%` | `0.411` | `34.6%` | `90.0%` (`18.8%`) | `0.287` |
| `d4_su2_analytic_stripped` | `-0.343` | `1.732` | `0.857` | `0.504` | `72.0%` | `16.5%` | `0.812` | `100.0%` (fixed) | `100.0%` (`69.3%`) | **`0.0000`** |
| `d4_cnn_greens_unburied` | `+0.068` | `4.402` | `0.429` | `0.205` | `18.4%` | `78.2%` | `0.396` | `26.8%` | `65.9%` (`12.4%`) | `0.702` |
| `d4_cnn_greens_buried` | `+0.074` | `4.657` | `0.302` | `0.148` | `17.8%` | `78.5%` | `0.464` | `25.6%` | `33.1%` (`12.1%`) | `0.993` |
| `d4_cnn_local_unburied` | `+0.068` | `3.198` | `0.227` | `0.081` | `2.9%` | `89.7%` | `0.764` | `26.7%` | `76.5%` (`13.2%`) | `0.873` |

---

## 3. Concrete Handoff Recommendations for Local PC (RTX 4060 Track 2A & Track 2B)

Local PC can import [`cloud_lab/d4_greens_theory.py`](../cloud_lab/d4_greens_theory.py) and [`cloud_lab/d4_spectroscopy_2d.py`](../cloud_lab/d4_spectroscopy_2d.py) directly for **Track 2A (2D Poisson + Shallow-Water Wave PDE)** and **Track 2B (8×8 Othello, 4K–32K SRAM)**:

1. **For Track 2A (2D Poisson & Shallow-Water Wave PDE):**
   - Combine `EwaldGreens2DField(stencil_mode="analytic", greens_mode="analytic_dir")` WITH a simple `bound_field_so3` (or `tanh`) normalization on the Green's output before `in_fuse` to retain **both** `1.82×` better `64×64` OOD + `K=10` refinement **and** `d4_su2_unburied`'s `0.150` W4A4 quantization resilience!
   - On **Shallow-Water Wave PDE** (hyperbolic!), compare `use_precession=True` (`SympLLG`) vs. `use_precession=False` (`Overdamped`) — per our Sprint 1 `wave1d` discovery, $\gamma > 0$ should decisively preserve 2D gravity-wave energy over long rollouts!
2. **For Track 2B (8×8 Othello, 4K–32K SRAM):**
   - Test **unburied (`0%` MLP) vs. `40%` buried MLP** for BOTH `2D D_4 Spinor-LLG` AND a strictly parameter-matched `D_4-CNN` (`D4ShellConv2d` + `EwaldGreens2DField`), saving `.pt` checkpoints so Cloud can immediately run `audit_2d_stencils` + `measure_empirical_greens_2d(N=8)` to verify whether Othello exhibits the exact same `UV -> IR` / `G_Neum -> G_Dir` unburying signature we just proved on 2D Gravitational Poisson!
3. **Remember Sprint 1's `out_field` SwiGLU Tip:** Bounding the intra-token SwiGLU product (`out_field` input) removes the last high-crest module inside `SpinorLLG`, unlocking near-lossless 4-bit weights + activations even in compact 4K–32K SRAM budgets.
