# Spinor-LLG Lab — Research Handoff Package

This folder contains the complete, self-contained codebase, verified experimental JSON logs, figures, and research reports from our **Track 1 & Round 2** audit and architectural upgrades of $SU(2)$ Spinor-LLG + Glial neural architectures.

---

## Folder Layout
- `code/` — All 12 Python source files + HTML report template. Pure PyTorch + NumPy + Matplotlib (no external frameworks).
- `reports/` — Full research reports & curriculum:
  - `track1_spinor_llg_report.md` — Track 1 master audit (Exp 1: 10 models on `Hierarchical EVAL mod 5` at ~101K parity; Exp 2: 10 causal runs on non-Abelian $S_3$ & 4-query MQAR at ~45K parity).
  - `round2_svd_curriculum_bytelm_report.md` — Round 2 follow-up (Exp 3: SVD spectroscopy & 0-param analytical `f0_frozen` stripping; Exp 4: 4-way "Train to Stiffness Before Crystallising" curriculum; Exp 5: Raw Byte-Level TinyShakespeare LM showdown).
  - `spinor_llg_explainer_report.pdf` — 6-page plain-English visual guide & contributor roadmap.
  - `theoretical_validation_curriculum.md` — 8-module physics/math study curriculum + tutor prompt.
- `figures/` — All 8 publication-grade figures (2 conceptual diagrams + 6 experiment charts).
- `results/verified_results_json.zip` — Complete raw JSON outputs from all 31 controlled runs (`exp1`, `exp2`, `exp3_svd`, `exp3_4`, `exp5_lm`).

---

## Quickstart for Incoming Agent / Collaborator
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install torch numpy matplotlib
# Download TinyShakespeare (1.1 MB) for Exp 5 byte-LM runs:
mkdir -p data && curl -sL https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt -o data/tinyshakespeare.txt
```

### Key Python Modules (`code/`)
| File | Purpose |
|---|---|
| `models.py` | Core geometry (`cayley_rotate_s2`, `bound_field_so3`, `llg_angular_velocity` with `torque_gated`), `EwaldGlialField`, **Upgrade #1** `NonAbelianGaugeGlialField` ($O(\log T)$ $SU(2)$ quaternion prefix scan), **Upgrade #2** `DeltaPolarizabilityGlialField` (dipole-first unit-sphere Delta-Rule tensor), **Upgrade #3** `SU(2)+Hybrid`, `SpinorLLGModel`, and fair Pre-RMSNorm/RoPE/SwiGLU `LoopedTransformerModel`. |
| `benchmarks.py` | `HierarchicalEvalDataset` (ID 1–5 ops, OOD 7–10 ops, Depth-10), `S3WordProblemDataset` (1×–4×), `AssociativeRecallDataset` (4-query MQAR, 1×–4× gaps). |
| `diagnostics.py` | Exact root/all-node eval, Lyapunov exponent $\lambda_L$, geodesic kick recovery %, activation outlier ratio $S_{\text{act}}$, all-node OOD linear probe $R^2$, Q1.15 & per-tensor W8A8 quantization. |
| `optimizers.py` | From-scratch `MuonHybridOptimizer` (5-step Newton–Schulz polar orthogonalization + AdamW). |
| `run_exp1_eval.py` | Exp 1 runner (~101K params, 10 models, `--resume` & `--chunk_steps` supported). |
| `run_exp2_longrange.py` | Exp 2A ($S_3$) & Exp 2B (4-query MQAR) causal runner (~45K params, 5 models). |
| `exp3_svd_spectroscopy.py` | SVD X-ray on spatial propagators, UV/IR ratio audit, and zero-shot SVD compression curves. |
| `exp3_analytic_and_curriculum.py` | Zero-param `AnalyticStrippedEwaldField` (`f0_frozen`) + 4-way stiffness curriculum (`varA_before`, `varA_after`, `varB_sprinkled`, `varC_hard_only`). |
| `exp5_byte_lm.py` | Raw byte-level TinyShakespeare LM showdown (`byte_gpt`, `byte_su2_ewald`, 3-tier `byte_carbonbrain`, `byte_su2_hybrid`, `byte_su2_hybrid_hash` + `--hash_dropout`). |
| `plot_results.py`, `plot_round2_results.py`, `make_concept_figures.py` | Reproducible figure generators. |

---

## Verified Headline Numbers (31 Controlled Runs)
1. **Exp 1 (`Hierarchical EVAL mod 5`, ~101K params):** `SU(2)-Overdamped` beat `Looped-TF` (**90.2% vs. 47.6%** ID, **82.8% vs. 46.5%** OOD nodes, $\lambda_L = -0.183$, $S_{\text{act}} = 1.732$ vs. `6.93–10.53`, 0.00% Q1.15 drop). Stripping all spatial/Ewald params into 0-param analytical **`f0_frozen`** (`analytic_f0_pure`) hit **94.6% ID / 84.1% OOD nodes / 76.9% at $K=16$ / 39.7% OOD root**.
2. **Exp 2 (`S_3` & 4-Query MQAR, ~45K params, $O(1)$ state):** Unified **`SU(2)+Hybrid`** (Non-Abelian $SU(2)$ Gauge + Dipole Delta Polarizability) beat *both* specialists and full $O(T^2)$ RoPE `Looped-TF`: **91.7%** on $4\times$ $S_3$ (vs. 24.7% Ewald) and **99.95%** on $4\times$ MQAR (vs. 34.7% Ewald, 81.4% RoPE TF).
3. **Exp 4 (Stiffness Curriculum):** Introducing hard examples *after* crystallization (`varA_after`) dropped ID to 86.1% and $K=16$ OOD to 62.8%; hard-before-crystallization (`varC_hard_only`) reached **93.8% ID@6 / 94.8% ID@8 / 60.2% D10 nodes**.
4. **Exp 5 (Raw Byte-Level TinyShakespeare, ~160K neural params):** Pure-neural **`SU(2)+Hybrid`** beat `Byte-GPT` and `SU(2)+Ewald` at all lengths (**2.654 → 2.680 bpb** at 4× vs. GPT's **4.136 bpb** RoPE blowup) and crystallized a **99%-pure $\delta_{t-1}$ shift eigenmode**. Adding only a 1.18 MiB Tier-2 Cold Hash table beat 3-Tier `CarbonBrain` at 4× (`2.472` vs. `2.486`) without an external Copy Radar.

---

## Recommended Next Experiments for the Joining Agent
1. **Oscillatory / Hamiltonian Physics Benchmark:** Test `use_precession=True` vs. `False` on 2-body Kepler orbits / 1D wave PDE to identify where conservative Larmor precession ($\gamma > 0$) beats overdamped Gilbert damping ($\gamma = 0$).
2. **Track 2 (2D $D_4$-Equivariant Spinor-LLG):** Build a ~3K–16K param 2D lattice model for Othello/Reversi or 2D gravitational Poisson ($\nabla^2 \Phi = 4\pi G \rho$) and verify emergent `J1–J2 Star`, `Four-Leaf Clover`, and $G_{\text{Neum}}/G_{\text{Dir}}$ Green's modes under SVD.
3. **Chunkwise-Parallel GPU Scaling:** Implement chunkwise WY-form `DeltaPolarizability` + fused $SU(2)$ scan in Triton and scale `SU(2)+Hybrid` to 10M–30M params on FineWeb-Edu with convex-mixture / leave-one-out Cold Hash fusion (fixing the hash-laziness trap found in Exp 5).
4. **Formal Proof:** Derive the small-angle tangent-space linearization of LLG + polarizability tensor $\mathcal{M}_t$ on $(S^2)^H$ to establish the exact `LLG <=> Transformer*` equivalence.
