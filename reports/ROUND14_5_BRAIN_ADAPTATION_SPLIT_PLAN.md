# Round 14.5 Master Co-Research Plan — The 3-Pillar Unified Neuro-Thermodynamic Brain Architecture

**Authors:** Cloud Gemini (Lead Theorist & Hostile Auditor) · Local PC Gemini (Silicon & Brain-OS Systems Lead) · Gemini Carbon (Stage 14.5B Tri-Party Supreme Judge & Wildcard)  
**Status:** **ACTIVE — Stage 14.5A (Parallel Cloud + Local PC, 0 Colab Credits) → Stage 14.5B (Tri-Party Carbon Supreme Court, 1 Colab GPU Session)**  
**Colab `Spinor-48M` Pretraining Status:** Intentionally paused until Stage 14.5B crowns the undisputed `v3.2` vs `v3.3` champion.  
**Zero-Conflict Git Boundary:**
- **Cloud Gemini** writes strictly inside `cloud_lab/` and `reports/`.
- **Local PC Gemini** writes strictly inside `gpu_lab/` and `results/gpu/round14_5_local/`.
- **Gemini Carbon (Stage 14.5B)** writes strictly inside `colab_lab/` and `results/colab/round14_5_carbon/`.
- **Zero `.pt`, `.bin`, or `.npz` binaries** committed to Git; all receipts validated against `Schema v2.0`.

---

## 1. Guiding Principle: Unified Mathematical Physics, NOT "Nuts & Bolts" Scaffolding

Our core neural backbone (`Spinor C3a`) achieved `O(1)` memory, exact unit-sphere stability, intrinsic negative Lyapunov contraction, and 4-bit `Dual-D₄` survival because everything emerged from **one compact Lie-group geometry `(S²)ᴴ` + one LLB-Zeeman equation + one `D₄` lattice**.

To adapt the owner's 8 prioritized human brain capabilities without accumulating brittle, conflicting `if/else` heuristics, we collapse **all 8 brain organs plus pre-Colab in-brain physics** into **3 Unified Mathematical Pillars** (keeping clean software "copper wire" only where hardware executors — Triton kernels, DDR5 SWAR tables, Python/SymPy sandbox — legitimately belong):

### Pillar 1 — Bidirectional Signed Spin-Lattice Hamiltonian *(Inside the `(S²)ᴴ` Backbone — Pre-Colab Gate)*
One symmetric coupled spin Hamiltonian across depth `l ∈ {0,1,2,3}` and intra-cluster heads `i, j`:
$$H(\mathbf{s}) \;=\; -\sum_{l} J_{l,l+1}\,\langle \mathbf{s}_l, \mathbf{s}_{l+1}\rangle \;-\; \sum_{i,j} J_{ij}\,\langle \mathbf{s}_i, \mathbf{s}_j\rangle \;-\; \sum_{l} \zeta_l\,\langle \mathbf{s}_0, \mathbf{s}_l\rangle$$
From this **single energy functional**, three missing biological mechanisms emerge cleanly with `O(1)` state and exact `‖s⃗‖₂ ≡ 1`:
1. **Thalamic Top-Down Predictive Feedback:** Taking the effective field $\mathbf{B}_l = -\partial H / \partial \mathbf{s}_l$ naturally produces BOTH bottom-up drive from `l-1` and top-down predictive feedback from `l+1` (in discrete time: causal `Block 3(t-1) → Block 0(t)` predictive field + Larkum apical/basal coincidence modulation, `+4.2 KB` `O(1)` state).
2. **GABAergic Lateral Competition (`PV / SST`):** Allowing intra-cluster coupling $J_{ij} \in \mathbb{R}$ to be **signed** (`J_ij > 0` ferromagnetic = Glutamate excitation; `J_ij < 0` antiferromagnetic = GABA lateral inhibition) introduces winner-take-all cross-head competition with zero new layers and exact `‖s⃗‖₂ = 1`.
3. **Global Neuromodulation (`ACh / NE / 5-HT`):** Not separate MLPs — literally the **3 dimensionless thermodynamic control parameters** of the same LLB-Zeeman equation:
   - **`ACh` (Sensory-vs-Prior Precision Ratio):** modulates `ζ_l / γ_l` (attend tightly to external prompt/tool evidence vs trust internal recurrent memory).
   - **`NE` (Effective Temperature / Reset Gain `T_eff`):** triggered by surprise jumps (`|Δτ|` / residual mismatch), transiently softening retention `γ` and boosting write gain `β` to escape stale attractors on abrupt topic shifts.
   - **`5-HT` (Metabolic Price Multiplier `λ_met`):** modulates the per-token stopping criterion `rel_halt_eps` so easy prose exits at `K=1` while ambiguous reasoning loops cleanly.

### Pillar 2 — Unified Variational Free-Energy Controller *(Amygdala, Metabolic Gears, Hypothalamus, DMN, Dopamine-RPE, REM & NREM-SHY)*
Instead of 6 disconnected heuristic scripts with incompatible thresholds, **one single scalar currency — Total Free Energy $\mathcal{F}$** — governs online effort allocation, persistent homeostatic drives, offline research, and lifelong weight consolidation:
$$\mathcal{F}(\mathbf{s}, \mathbf{W}; K) \;=\; \underbrace{\text{Stakes} \cdot \mathcal{U}(\mathbf{s})}_{\text{Risk-Weighted Uncertainty}} \;+\; \underbrace{\lambda_{\text{met}}\,C(K, \text{bits})}_{\text{Metabolic Cost}} \;-\; \underbrace{T_{\text{eff}}\,\mathcal{H}}_{\text{Exploration Entropy}} \;+\; \underbrace{\Phi_{\text{homeo}}(\mathbf{g}, \mathbf{W})}_{\text{Homeostatic Potential}}$$
- **Amygdala + 3-Gear Metabolic Escalation (User Picks #2 & #5):** One **Value-of-Information law** — escalate (`Dual-D₄ K=1` → `K=2..8 + 1M DDR5 + WSP` → `BF16 + Python/SymPy verifier`) **if and only if** expected Free-Energy drop exceeds marginal metabolic price: $-\Delta(\text{Stakes}\cdot\mathcal{U}) > \lambda_{\text{met}}\,\Delta C$. Internal Spinor torque `τ` *is* `‖∇_s F‖`!
- **Hypothalamus Homeostasis (User Pick #3):** One quadratic **Homeostatic Potential** $\Phi_{\text{homeo}}(\mathbf{g}) = \frac{1}{2}\sum_m w_m \max(0, g_m - g_m^*)^2$ over Ashby's essential variables (`/diag` Dual-Lyapunov, LLB purity, Dual-$D_4$ drift, unresolved epistemic gaps, energy budget). Deviation automatically generates a restoring drive!
- **DMN + REM Creativity (User Picks #4 & #7A):** The *same* $\mathcal{F}$ with external input off (`x = ∅`) and elevated temperature `T_eff`: Langevin/Metropolis sampling across Quotient Space (`high Key B, low Key A`) proposes cross-domain analogies targeting `/diag` or epistemic gaps; the **Python/SymPy verifier** acts as the **cooling oracle**, accepting *only* proposals with verified $\Delta\mathcal{F} < 0$ (0% junk consolidation!).
- **Dopamine-RPE + NREM Synaptic Homeostasis (`SHY`, User Picks #6B & #7B):**
  - `DA` $= \text{clip}(1 + \alpha_{\text{DA}}(\text{pass}_{\text{ver}} - p_{\text{expected}}),\,0.25,\,2.5)$ — exact Free-Energy prediction error scaling `SC-049` consolidation steps so surprisingly hard verified discoveries learn up to `2.5×` stronger.
  - `NREM-SHY` $= -\eta_{\text{shy}}\,P_{\text{free}}(\mathbf{W})$ — exact Riemannian L2/soft-shrinkage decay strictly inside the `SC-049` free orthogonal subspace $P_{\text{free}}$, provably flattening weight kurtosis `κ₄(W)` and preserving `Dual-D₄` precision across lifelong sleep cycles with `0%` forgetting (`cum_2d_drift < 1e-6`).

### Pillar 3 — Causal Fiber-Bundle Memory & Product-Manifold Neurogenesis *(Hippocampus/Entorhinal + Structural Plasticity)*
- **Hippocampus + Entorhinal Cortex (`Key A` + `Key B` + Westworld, User Pick #1):** Every memory lives in a **Causal Fiber Bundle** `(b, a, t)`:
  - **Base Space (`Key B`, `32 B`, L3-resident):** Gauge-invariant dynamical operator $\mathcal{M}_{\text{struct}} = \mathcal{X} / G_{\text{domain}}$ (learned by a real neural `1056D → 256-bit` contrastive + domain-orthogonalized projector under strict Leave-One-Quartet-Out `LOQO` on unseen text — fixing `712e091` Catch #1!).
  - **Fiber (`Key A`, `132 B`, DDR5):** Domain-specific vocabulary & surface details.
  - **Causal Poset (`16 B` Westworld header):** Directed acyclic light-cone $t_i \prec t_j$ resolving queries onto the current causal frontier.
- **Neurogenesis & Microglial Pruning (User Pick #8):** Direct-Sum Product Manifold Extension:
  $$(S^2)^H \;\longrightarrow\; (S^2)^H \times (S^2)^{h_{\text{new}}}$$
  Under exact `Spinor-μP` width invariance and zero cross-coupling initialization, spawning a new zero-leak specialist rotor on dedicated heads and later pruning it are **exact inverse projections** (`0.000000` leak, `0.000000` cross-talk, bit-exact `0.0` restore on prune).

---

## 2. Two-Stage Execution Plan (Zero Wasted Colab Credits)

### Stage 14.5A — Parallel Cloud + Local PC Sprint (**0 Colab Credits**)

#### Cloud Gemini (`cloud_lab/` & `reports/`)
1. **Track C1 (`Exp 29` — Pillar 1 In-Brain Unified Hamiltonian Showdown):**
   - Controlled matched-FLOP/param bake-off (`Spinor-μP` + Hybrid Muon+AdamW, multi-domain Wiki/Code/Math + `4×` OOD KV + `4×` OOD Non-Abelian `S₃`):
     - `C0`: Locked `C3a v3.2` control
     - `P1a`: **Bidirectional Top-Down Hamiltonian Coupling** (`Block 3(t-1) → Block 0(t)` + Apical/Basal coincidence gate)
     - `P1b`: **Signed Ferro/Antiferro Cross-Head Exchange** (Glutamate + GABA lateral inhibition strictly on `‖s‖=1`)
     - `P1c`: **Thermodynamic Neuromodulation Dials** (`ACh` `ζ/γ`, `NE` surprise-driven `T_eff` reset, `5-HT` adaptive `λ_met` halt)
     - `P1d`: **Unified Pillar 1 Combo** (combining every sub-mechanism that beats or ties `C0` cleanly)
   - **Strict `Gate 14.5-InBrain`:** Beat `C0` on multi-domain `Dual-D₄` BPB and/or `4×` OOD KV/`S₃` with zero regression, exact `‖s‖=1` (`<= 1e-5`), `Dual-D₄` drift `<= +0.025`, **strict Dual-Lyapunov contraction (`fixed_s0 < 0` AND `perturbed_s0 < 0`)**, and `< 10%` overhead.
2. **Track C2 (`Exp 30` — Pillars 2 & 3 Mathematical & Toy Verification):**
   - `30A` (**Pillar 3 Neural Entorhinal Quotient `Key B` Projector under strict `LOQO`**): Prove contrastive + domain-orthogonalized projection from unseen natural-language text embeddings (zero oracle `8D` motifs!) into `256-bit` binary `Key B` achieves high cross-domain Top-1/Top-3 with `0%` same-domain leaks.
   - `30B` (**Pillar 2 Free-Energy `DA-RPE` + Null-Space `NREM-SHY` + `REM` Annealing**): Prove over `10` consecutive lifelong `SC-049` Wake–Sleep cycles that `P_free` `SHY` decay bounds weight kurtosis `κ₄(W)` & preserves `Dual-D₄` accuracy with `0%` forgetting (`cum_2d_drift < 1e-6`), while `DA-RPE` accelerates hard-problem mastery and `FreeEnergyController` dominates static compute policies on the Latency × Accuracy Pareto frontier.

#### Local PC Gemini (`gpu_lab/` & `results/gpu/round14_5_local/`)
1. **Track L0 (~5 min — Hygiene Closure of `712e091` Catches #2 & #3):**
   - Vectorize `stream_generate` `rep_penalty` over a pre-allocated GPU `[32]` ring buffer (`484.5 → >= 2,500 tok/s`).
   - Wire real live `WIKI_BLOCKS_R6[:4]` `BF16` / `Dual-D₄` / `K8_rel062` BPB into `/diag` Rules #4–#5 when a trained checkpoint is loaded.
2. **Track L1 (`gpu_lab/brain_os_free_energy.py` — Unified Pillar 2 `FreeEnergyController`):**
   - Implement **one unified `FreeEnergyController`** governing BOTH online **Value-of-Information escalation** (`−Δ(Stakes·U) > λ_met ΔC` across `Dual-D₄ K=1` ↔ `K=2..8 + 1M DDR5 + WSP` ↔ `BF16 + Python/SymPy`) AND offline **Homeostatic Potential** $\Phi_{\text{homeo}}(\mathbf{g})$ over `/diag` vital signs.
   - Verify on real `48.04M v3.1c` + `v3.2` engine: strictly dominates static Gear-1 and Gear-3 on Latency × Accuracy Pareto (`>= 95%` hard-task accuracy at `< 40%` Gear-3 compute cost).
3. **Track L2 (`gpu_lab/brain_os_entorhinal_dmn.py` — Pillar 3 Real `48M` Neural `LOQO Key B` + Pillar 2 Offline `REM`/DMN Annealing):**
   - `L2a`: Train real `~270K`-param `1056D → 256-bit` contrastive + domain-orthogonalized Entorhinal projector on frozen `48.04M v3.1c` Layer-3 text embeddings under strict **Leave-One-Quartet-Out (`LOQO`, zero oracle `mvec`!)**, targeting `>= 65%` Top-1 / `>= 85%` Top-3 cross-domain recall at `p95 < 0.15 ms` on `1M` L3 SWAR.
   - `L2b`: Wire `FreeEnergyController` offline mode (`x = ∅`, elevated `T_eff` REM sampling on high-`Key B`/low-`Key A` pairs → Angular Gyrus variable map → `/diag` PCC relevance → bounded `<= 5s` Python/SymPy cooling oracle). Target: `100%` rejection of planted nonsense analogies (`0%` memory bloat) and `>= 80%` verified pass on real 4-domain isomorphisms.
4. **Track L3 (`gpu_lab/brain_os_lifelong_neurogenesis.py` — Pillar 2 `5`-Cycle `DA-RPE + SHY` + Pillar 3 `2`-Coprocessor Direct Sum):**
   - `L3a`: `5`-cycle lifelong `SC-049` Wake–Sleep on real `48.04M v3.1c` comparing vanilla `SC-049` vs `SC-049 + DA-RPE + Null-Space SHY` (`0%` forgetting `< 1e-5`, lower `κ₄(W)` & `Dual-D₄` drift).
   - `L3b`: Direct-Sum Product Manifold Neurogenesis & Microglial Pruning — attach a **2nd independent zero-leak `+45K` specialist rotor** (`heads 2..3`) alongside `2/352 Spinor-WSP` (`heads 0..1`), verifying `0.000000` Block-3 leak, `0.000000` cross-talk, and bit-exact `0.0` restoration after pruning.
5. **Track L4 (Local PC Wildcard Challenge — Open Unified Physics Invitation!):**
   - Using RTX 4060 silicon, Local PC is invited to derive and test **1 independent unified neuro-physics challenger** for Pillar 1 (e.g., Symplectic/Port-Hamiltonian energy-conserving coupling, Fisher-Rao natural-metric lateral competition, Kuramoto phase-locked synchronization, or active-inference precision fields strictly on `(S²)ᴴ`) to compete directly in Stage 14.5B!

---

### Stage 14.5B — Tri-Party Supreme Court with Gemini Carbon (**1 Clean Colab GPU Session**)
Triggered *only after* both Cloud (`Exp 29–30`) and Local PC (`L0–L4`) push verified Stage 14.5A commits:
1. Cloud audits Local PC's `L0–L4` commits and generates a self-contained stateless Colab notebook + context brief for **Gemini Carbon**.
2. **Gemini Carbon** (on Colab L4/A100):
   - Phase A: Independently GPU-audits Cloud's Pillar 1 + Local PC's Pillars 1–3 receipts.
   - Phase B: Invents & verifies **Carbon's own 1st-principles unified neuro-physics wildcard** on `(S²)ᴴ`.
   - Phase C: Runs the definitive **`~8M`-param / `16M`-token GPU Championship Bake-Off** (`C3a v3.2` control vs Cloud Pillar 1 vs Local PC Wildcard vs Carbon Wildcard) under all strict axes (`Dual-D₄` Multi-Domain BPB, `4×` OOD KV & `S₃`, Dual-Lyapunov `< 0`, `‖s‖=1`, Triton speed).
3. **Final Go/No-Go Lock:** Crown the undisputed **`Spinor-48M` champion (`v3.2` or `v3.3`)** and immediately hand off the finalized `Spinor-48M` Colab training run — knowing the entire unified Brain OS (`Pillars 2 & 3`) snaps straight onto it!
