# Theoretical Validation Curriculum & Study-Session Prompt
### Auditing *Relativistic Soliton Mechanics* (2025) & the *Spinor–Glial LLG* Architecture (2026)

> [!NOTE]
> **How this is built for you:** As an astrophysics undergrad, you already have the right *physical intuition* (gravity meshes, precession, plasmas, thermodynamics, multipoles), even if the exact formulas are rusty. Every module below starts from **pure mathematics first** (zero assumed memory of physics), builds the physical machinery rigorously, uses astrophysics bridges only for intuition, and ends with a **"Hostile Reviewer" Audit Checkpoint** aimed directly at validating—or falsifying—the claims in [draft-r9oouw.pdf](file:///home/antigravity/upload/058b42a4-9e0a-4873-a7b2-2eda2a4aa71c/draft-r9oouw.pdf) and the Twitter archive.

---

## Curriculum Roadmap

```mermaid
flowchart TD
    M0["Module 0: Math Bootcamp (SVD, PDEs, Distributions, Stability)"]
    M1["Module 1: Variational Calculus, Noether & Mediating Fields"]
    M2["Module 2: Lie Groups & Manifolds (S2, SU2, Quaternions, D4)"]
    M3["Module 3: Symplectic Geometry, LLG Dynamics & Stiff Integrators"]
    M4["Module 4: Green's Functions, Non-Locality & Causal Ewald Splitting"]
    M5["Module 5: MSRJD / Schwinger-Keldysh, Free Energy & Grand-Canonical Growth"]
    M6["Module 6: Solitons, Derrick's Theorem & 2025 Paper Audit"]
    M7["Module 7: Full Audit of the 2026 Spinor-Glial Neural Claims"]

    M0 --> M1
    M0 --> M2
    M1 --> M4
    M1 --> M6
    M2 --> M3
    M2 --> M4
    M3 --> M5
    M4 --> M5
    M4 --> M6
    M5 --> M7
    M6 --> M7
```

---

## Part I: The 8-Module Curriculum

### Module 0 — Mathematical Bootcamp (Zero Physics Assumed)
*Goal: Rebuild the exact mathematical toolkit required so no equation later feels like magic.*

1. **Linear Algebra as Geometry & Operators**
   - Inner products, adjoints ($A^\dagger$), Hermitian vs. skew-Hermitian vs. unitary operators, spectral theorem.
   - **SVD ($W = U \Sigma V^\top$)** as basis rotation to principal axes (essential for understanding "SVD spectroscopy" of learned weights).
2. **Vector & Multivariable Calculus**
   - Gradient ($\nabla$), divergence ($\nabla \cdot$), curl ($\nabla \times$), Laplacian ($\nabla^2$), and **integration by parts / Stokes' theorem** (boundary terms vanishing vs. Neumann/Dirichlet boundaries).
   - **Fourier Transforms & Distributions:** $\partial_t \leftrightarrow -i\omega$, $\nabla \leftrightarrow i\mathbf{k}$, Dirac delta $\delta(x)$, and why convolution in space = multiplication in $k$-space.
3. **ODEs, Stiffness & Dynamical Systems**
   - Fixed points, linearizing via the Jacobian $J$, eigenvalues & **Lyapunov exponents ($\lambda_L$)** (contraction $\lambda_L < 0$ vs. chaos/blowup $\lambda_L > 0$).
   - Saddle points vs. stable attractors.
   - **Numerical stiffness:** Why explicit Euler explodes when step size $\Delta t$ exceeds the fastest timescale, and why implicit/geometric steps survive.

- **Self-Check Derivation:** Show via Fourier transform that $(\partial_t^2 - c^2 \nabla^2 + \omega_0^2)\psi = 0$ is algebraically equivalent to $\omega^2 = c^2 k^2 + \omega_0^2$.

---

### Module 1 — Classical Field Theory, Variational Calculus & Mediating Fields
*Goal: Understand the exact framework of Chapter 10 of [draft-r9oouw.pdf](file:///home/antigravity/upload/058b42a4-9e0a-4873-a7b2-2eda2a4aa71c/draft-r9oouw.pdf) and why "introducing a field" replaces $O(N^2)$ all-to-all coupling.*

- **Astrophysics Bridge:** Least-action orbital mechanics & relativistic stress-energy tensor $T^{\mu\nu}$.
- **Math & Physics to Master:**
  1. **Functional Derivatives ($\delta S / \delta \phi$):** Deriving the Euler–Lagrange equations for continuous fields $\mathcal{L}(\phi, \partial_\mu \phi)$.
  2. **Index Notation & Lorentz Invariance:** Metric signature $(+,-,-,-)$, raising/lowering indices, four-vectors $x^\mu, \partial_\mu, A^\mu$, antisymmetric field tensor $F_{\mu\nu} = \partial_\mu A_\nu - \partial_\nu A_\mu$, and why $\partial_\mu \partial_\nu F^{\mu\nu} \equiv 0$ forces current conservation.
  3. **Noether's Theorem:** Global phase symmetry $\psi \to e^{i\alpha}\psi$ yielding conserved 4-current $j_N^\mu$.
  4. **Eliminating a Mediating Field (The Attention $\leftrightarrow$ Glial Bridge):**
     - Start with direct all-to-all coupling (Wheeler–Feynman action, Eq. 80–81 in his paper):
       $$S = \sum_{i,j} J_i K_{ij} J_j$$
     - Show mathematically (via Hubbard–Stratonovich / Gaussian integration / Euler–Lagrange saddle point) how introducing an auxiliary medium field $\mathcal{A}$ turns an $O(N^2)$ pairwise matrix into a linear-time PDE coupled locally to $\mathcal{A}$.
- **Hostile Reviewer Audit (Module 1):**
  - *Question:* In Section 10.3.3 of [draft-r9oouw.pdf](file:///home/antigravity/upload/058b42a4-9e0a-4873-a7b2-2eda2a4aa71c/draft-r9oouw.pdf), he claims to derive minimal coupling ($g_2 = g_1^2/4, g_3 = 0$) "without postulating local $U(1)$ gauge invariance," using only compatibility between the Maxwell current and Noether current. Verify mathematically: **is compatibility with an arbitrary gauge $A^\mu$ actually logically equivalent to postulating gauge invariance?**

---

### Module 2 — Lie Groups, Spinors, Quaternions & Discrete Symmetries
*Goal: Understand why he says "ironically it's the ONLY algebra that can work" ($S^2$, $SU(2)$, $\mathbb{H}$, $D_4$, $SU(2,2)$).*

- **Astrophysics Bridge:** Spherical harmonics ($Y_{\ell m}$) on the sky $S^2$ (CMB multipoles) and 3D rotation matrices.
- **Math & Physics to Master:**
  1. **Normed Division Algebras (Hurwitz's Theorem):** $\mathbb{R}, \mathbb{C}, \mathbb{H}$ (quaternions), $\mathbb{O}$ (octonions) — why $\mathbb{H}$ is the *unique* non-commutative associative normed division algebra, and why unit quaternions form the 3-sphere $S^3 \cong SU(2)$.
  2. **Lie Groups & Lie Algebras ($\mathfrak{su}(2) \cong \mathfrak{so}(3)$):**
     - Pauli matrices $\sigma_1, \sigma_2, \sigma_3$, commutator $[\sigma_a, \sigma_b] = 2i\varepsilon_{abc}\sigma_c$, matrix exponential $\exp(-i\frac{\theta}{2}\hat{\mathbf{n}}\cdot\boldsymbol{\sigma})$.
     - **Rodrigues' rotation formula** & why $SU(2)$ is the double cover of $SO(3)$.
  3. **The Hopf Fibration ($S^3 \xrightarrow{S^1} S^2$):**
     - Mapping a 2-spinor $\psi = (z_1, z_2)^\top \in \mathbb{C}^2$ (with $|z_1|^2+|z_2|^2=1$) to a Bloch vector $\mathbf{s} = \psi^\dagger \boldsymbol{\sigma} \psi \in S^2$.
     - Why this automatically gives norm-1 bounded vectors (**zero LayerNorm/RMSNorm**) while carrying an internal $U(1)$ phase fiber!
  4. **Finite Group Representations ($D_4$ Symmetry on 2D Grids):**
     - The 8 symmetries of a square ($D_4$) and its irreducible representations ($A_1, A_2, B_1, B_2, E$).
     - How $A_1$ (isotropic: Helmholtz core, $J_1\text{–}J_2$ star) and $B_1/B_2$ ($d$-wave quadrupole: the **four-leaf clover** in his Othello SVD plot!) drop straight out of $D_4$ representation theory.
  5. *(Optional Stretch)* **Conformal Group $SU(2,2)$:** Briefly understand what $SU(2,2)$ (spin double cover of $SO(4,2)$, Penrose twistors) adds beyond $SU(2)$—scale/boost invariance.
- **Hostile Reviewer Audit (Module 2):**
  - *Question:* Does $S^2$ / $SU(2)$ do something fundamentally beyond **RMSNorm / hyperspherical normalization** ($\mathbf{x}/\|\mathbf{x}\|$), or is the real extra ingredient the **non-commutative $SO(3)$ cross-product / Lie-algebraic rotation structure**?

---

### Module 3 — Symplectic Geometry, LLG Dynamics & Geometric Integrators
*Goal: Master the Landau–Lifshitz–Gilbert equation, saddle-point orbiting, contraction theory, and `SympLLG`.*

- **Astrophysics Bridge:** Gyroscopic Larmor/tidal precession + radiative/viscous damping of spinning bodies; symplectic integrators (Wisdom–Holman / leapfrog) used in billion-year planetary simulations so energy doesn't drift.
- **Math & Physics to Master:**
  1. **Hamiltonian & Symplectic Mechanics on Curved Manifolds:**
     - Phase space, Poisson brackets $\{f, g\}$, why $S^2$ is itself a 2D symplectic manifold with area 2-form $\omega = \sin\theta\,d\theta \wedge d\phi$ and Poisson bracket $\{s_a, s_b\} = \varepsilon_{abc} s_c$.
     - **Conservative Hamiltonian flow on $S^2$:** $\dot{\mathbf{s}} = \{ \mathbf{s}, \mathcal{F} \} = -\gamma\, \mathbf{s} \times \mathbf{H}_{\text{eff}}$, where $\mathbf{H}_{\text{eff}} = -\partial \mathcal{F}/\partial \mathbf{s}$.
  2. **The Landau–Lifshitz–Gilbert (LLG) Equation:**
     $$\frac{d\mathbf{s}_i}{dt} = -\gamma \, \mathbf{s}_i \times \mathbf{H}_i^{\text{eff}} - \alpha \, \mathbf{s}_i \times \left(\mathbf{s}_i \times \mathbf{H}_i^{\text{eff}}\right)$$
     - Prove algebraically that $\frac{d}{dt}\|\mathbf{s}_i\|^2 = 0$ identically.
     - Prove that the precession term conserves energy ($\dot{\mathcal{F}}_{\text{prec}} = 0$) while Gilbert damping monotonically lowers energy: $\dot{\mathcal{F}}_{\text{damp}} = -\alpha \|\mathbf{s} \times \mathbf{H}_{\text{eff}}\|^2 \le 0$.
     - **Saddle-Point Orbiting:** Analyze the linearized phase portrait near a saddle point of $\mathcal{F}(\mathbf{s})$ with $\gamma = 0$ (overdamped) vs. $\gamma > 0$ (LLG) to test `@novipyro`'s claim!
  3. **Geometric Numerical Integration (`SympLLG`):**
     - Why Forward Euler leaves $S^2$ and blows up on stiff $\mathbf{H}_{\text{eff}}$.
     - Derive the **Cayley transform** / **implicit midpoint / Rodrigues step**:
       $$\mathbf{s}^{t+1} = \left(I - \frac{\Delta t}{2}[\boldsymbol{\omega}]_\times\right)^{-1}\left(I + \frac{\Delta t}{2}[\boldsymbol{\omega}]_\times\right)\mathbf{s}^t$$
       and prove it is exact on $S^2$ for *any* $\Delta t$ and preserves symplectic structure when $\alpha = 0$.
  4. **Contraction Theory & Fixed-Point Extrapolation:**
     - What makes an iterated dynamical system converge to a unique fixed point ($\lambda_L < 0$) so running $K=6 \to 8 \to 16$ ticks improves or stabilizes instead of diverging.
     - Why penalizing final-tick torque $\rho_{\text{term}} = \|\mathbf{s}^{(K)} \times \mathbf{H}_{\text{eff}}^{(K)}\|$ encourages fixed-point convergence (and how this relates to Deep Equilibrium Models / DEQs).
- **Hostile Reviewer Audit (Module 3):**
  - *Question:* In `Exp 01c`, overdamped $S^2$ ($\gamma=0$) got 71.0% OOD while `SympLLG` ($\gamma > 0$) got 71.75% (+5 pp on Depth-10). Mathematically, **when does gyroscopic precession actually beat pure gradient flow on $S^2$, and when is it just adding stiff oscillatory overhead?**

---

### Module 4 — Green's Functions, Non-Local Integral Operators & Ewald Splitting
*Goal: Understand the exact math behind his Othello propagators ($G_{\text{Neum}}, G_{\text{Dir}}$, Helmholtz Core) and 1D Causal `O(1)` Ewald Glial Coupling.*

- **Astrophysics Bridge:** **Debye shielding** in plasmas (screened Poisson / Yukawa potential $e^{-r/\lambda}/r$) and **TreePM / P3M cosmological N-body simulations** (literally Ewald splitting into short-range direct + smooth long-range field!).
- **Math & Physics to Master:**
  1. **Green's Functions for Elliptic PDEs:**
     - Solving $(-\nabla^2 + \mu^2) G(\mathbf{r}, \mathbf{r}') = \delta(\mathbf{r} - \mathbf{r}')$ (screened Poisson / London equation) and $(-\nabla^2 - k^2) G = \delta$ (Helmholtz oscillatory core).
     - **Boundary Conditions on Finite Grids ($8\times 8$):** Discrete graph Laplacian $L$, **Neumann** (reflecting walls, zero normal derivative $\partial_n G = 0$) vs. **Dirichlet** (grounded/absorbing boundary $G|_{\partial \Omega} = 0$) — and why corners behave radically differently under $G_{\text{Neum}}$ vs. $G_{\text{Dir}}$ (look at Panel (b) of his Othello figure: `a1 = +2.97` vs. `a1 = -0.04`!).
  2. **The Locality Collapse Theorem (from his first redacted screenshot!):**
     - Take a non-local integral operator $\mathcal{K}[\mathbf{s}](\mathbf{r}) = \int_\Omega K_\ell(\mathbf{r}-\mathbf{r}') \mathbf{s}(\mathbf{r}')\,d\mathbf{r}'$ with kernel width $\ell$.
     - Taylor-expand $\mathbf{s}(\mathbf{r}')$ around $\mathbf{r}$ as $\ell \to 0$ to prove explicitly:
       - Isotropic 2D/3D kernel $\implies$ collapses to $c_0 \mathbf{s} + c_2 \ell^2 \nabla^2 \mathbf{s}$ (local CNN / ferromagnet!).
       - Causal 1D kernel $\implies$ collapses to $c_0 \mathbf{s} - c_1 \ell \partial_\tau \mathbf{s}$ (1-step Markov RNN!).
  3. **Ewald Splitting & 1D Causal `O(1)` Glial Field:**
     - Classical Ewald decomposition: $K(r) = K_{\text{short}}(r) + K_{\text{long}}(r)$ (local stencil + low-rank / smooth spectral modes).
     - **1D Causal Version:** Approximating a long-range causal kernel $K(\tau) \approx \sum_{m=1}^M w_m e^{-\lambda_m \tau}$ (sum of complex exponentials / Prony decomposition) so computing the integral over history $T$ costs **$O(M)$ per step = $O(1)$ in context length!**
     - Compare this mathematically to **State-Space Models (S4/Mamba)** and **Linear Attention** ($\phi(Q)(\phi(K)^\top V)$).
- **Hostile Reviewer Audit (Module 4):**
  - *Question:* A **fixed** linear Green's function $G(t - t')$ only mixes tokens by *relative distance*, not *content* (like an LTI filter / S4). To compute content-dependent global Attention (e.g., associative recall of a key 1,000 tokens ago), **what exact nonlinearity or input-dependent modulation of $\mathcal{A}$ is mathematically necessary?**

---

### Module 5 — MSRJD / Schwinger–Keldysh Actions, Free Energy & Grand-Canonical Growth
*Goal: Decode the two boxed master equations from his screenshots ($S_{\text{SK}}$ and $\mathcal{F}_{\text{BV}}$) plus $\Omega_{\text{GC}}$ and Riemannian optimization.*

- **Astrophysics Bridge:** Grand-canonical ensemble in stellar/nebular ionization equilibrium ($\Omega = F - \mu N$); Boltzmann distributions.
- **Math & Physics to Master:**
  1. **The Martin–Siggia–Rose–Janssen–De Dominicis (MSRJD) / Classical Schwinger–Keldysh Action:**
     - Examine his exact equation:
       $$S_{\text{SK}}[\psi, \tilde{\psi}; \mathcal{A}, \theta] = \int_0^K dt \left\langle \tilde{\psi}(t), \, \partial_t \psi(t) - \mathcal{L}_\theta(\psi(t); \mathcal{A}) \right\rangle - \mathcal{F}_{\text{out}}(\psi(K)) + \mathcal{F}_{\text{link}}[\mathcal{A}, \psi, \theta]$$
     - Compute $\delta S_{\text{SK}}/\delta \tilde{\psi} = 0$, $\delta S_{\text{SK}}/\delta \psi = 0$, $\delta S_{\text{SK}}/\delta \mathcal{A} = 0$, and $\delta S_{\text{SK}}/\delta \theta = 0$.
     - **Big Reveal:** Verify that without a noise term $\propto \langle \tilde{\psi}, D \tilde{\psi} \rangle$, the response field $\tilde{\psi}(t)$ is mathematically identical to the **Pontryagin costate / continuous-time backpropagation adjoint** (Chen et al., Neural ODEs 2018 — which he actually references in tweet `[22]`!).
  2. **Variational Free Energy Functional ($\mathcal{F}_{\text{BV}}$):**
     - Cross-entropy / marginal likelihood over mixture of readout modes + KL-regularized RL reward term ($\beta_{\text{ver}} \mathbb{E}[R(y)] - \lambda_{\text{ref}} D_{\text{KL}}(P_{\text{ch}} \| P_{\text{ref}})$).
     - Recognize how supervised MLE, diffusion/masked modeling, and RLHF/GRPO unify as boundary-value episodes of one Boltzmann free energy.
  3. **Grand-Canonical Developmental Potential ($\Omega_{\text{GC}}$):**
     - $\Omega_{\text{GC}}(\theta, N) = \mathcal{F}(\theta, N) + \mu N$ (MDL / BIC / chemical potential for adding or pruning neurons/modes).
     - Analyze when adding a new mode (splitting/mitosis) strictly lowers $\Omega_{\text{GC}}$ (connection to functional steepest descent / Stein variational / Net2WiderNet).
  4. **Riemannian Optimization on Manifolds vs. AdamW & Muon:**
     - Why Euclidean AdamW distorts updates on unit spheres $S^2$ / orthogonal groups $O(n)$.
     - Retractions, parallel transport, and **polar / spectral orthogonalization (Muon)** as natural gradient descent on Stiefel/Lie manifolds.
- **Hostile Reviewer Audit (Module 5):**
  - *Question:* In tweet `[22]`, he says Neural ODEs (Chen et al. 2018) is *"a dead end unless you realise one important thing that all physics postgrads do know."* Check two candidates: (a) **symplectic / phase-space volume conservation (Liouville's theorem)** vs. dissipative contraction, and (b) **Schwinger–Keldysh / boundary-value fields $\mathcal{A}$** vs. pure initial-value ODEs. Which actually breaks the Neural ODE bottleneck?

---

### Module 6 — Solitons, Nonlinear Waves & Auditing the 2025 Paper
*Goal: Critically evaluate [draft-r9oouw.pdf](file:///home/antigravity/upload/058b42a4-9e0a-4873-a7b2-2eda2a4aa71c/draft-r9oouw.pdf) with total mathematical honesty—separating clever derivations from actual bugs.*

- **Astrophysics Bridge:** Magnetohydrodynamic (MHD) solitons, superfluid vortices in neutron star cores, Compton scattering in X-ray astrophysics.
- **Math & Physics to Master:**
  1. **Nonlinear Waves & Solitons:** Balance of dispersion vs. nonlinearity (KdV, Nonlinear Schrödinger Equation / NLSE, topological winding numbers, Hopfions vs. Skyrmions).
  2. **Derrick's Theorem (1964):** Perform the classic 5-line scaling proof $E(\lambda) = \lambda^{2-d} E_{\text{grad}} + \lambda^{-d} E_{\text{pot}}$ showing why static local scalar solitons are unstable in $d \ge 3$, and check how **non-local kernels** or **higher-derivative Skyrme terms** evade it.
  3. **Madelung Hydrodynamic Transform:** $\psi = \sqrt{\rho} e^{i\theta}$ turning Schrödinger's equation into compressible Euler fluid equations + Bohm quantum potential.
- **Hostile Reviewer Audit (Module 6 — 4 Specific Checks in [draft-r9oouw.pdf](file:///home/antigravity/upload/058b42a4-9e0a-4873-a7b2-2eda2a4aa71c/draft-r9oouw.pdf)):**
  1. **Eqs. (29)–(31) (Planck & de Broglie derivation):** Check how assuming a single rest-frame frequency $\omega_0$ and Lorentz covariance gives $E/\omega = E_0/\omega_0 \equiv \chi$ *for one free particle*, and check whether this actually explains why $\chi$ is universal across bound states, photons, and different particle species.
  2. **Eq. (173) (Room-Temperature Decoherence — CRITICAL CHECK!):** He writes $\mathbb{E}[\psi^* \psi] = 0$ due to random phases. Since $|\psi|^2 = \rho \ge 0$ is strictly non-negative, **can random phases EVER make $\mathbb{E}[|\psi|^2] = 0$?** Derive what *actually* cancels the London term in normal metals (paramagnetic vs. diamagnetic current response / gauge-covariant time derivative).
  3. **Eqs. (216)–(232) (Classical Compton Derivation):** Check Schrödinger's 1927 moving Bragg-grating derivation—does it reproduce the Compton wavelength shift $\Delta \lambda$, and where does it struggle (e.g., recoil timing, Bothe–Geiger coincidences, Klein–Nishina cross-section)?
  4. **Appendix A & B (Antibunching & Bell's Theorem):** Verify what Bell's theorem actually rules out (local realism) and whether a *classical* field obeying a single spacetime PDE can reproduce multi-particle entanglement in $3N$-dimensional configuration space (a classic distinction between 3D fields and $3N$-D wavefunctions!).

---

### Module 7 — Grand Synthesis: Validating the 2026 Neural Architecture
*Goal: Bring all 6 modules together to rigorously test every theoretical claim in his 2026 screenshots before writing a single line of experiment code.*

1. **Checking the "Degenerate Limits of One Equation" Claim:**
   - Systematically attempt to derive each standard ML primitive from his unified $S_{\text{SK}}$ + LLG + Glial action, and score each as **Exact Mathematical Limit**, **Special Case with Extra Assumptions**, or **Loose Analogy**:
     - `Q/K/V` + `Softmax`
     - `Residual + RMSNorm`
     - `SwiGLU`
     - `RoPE / ALiBi`
     - `SSMs`
     - `GPT / BERT / Diffusion` (boundary conditions $\chi_n^{\text{bc}}$)
     - `Muon / WSD / FreezeOut`
2. **The "Unburying" Theorem (0% Buried Readout MLP):**
   - Analyze gradient flow through a nonlinear readout head vs. a linear readout head directly on $S^2$: why does a universal-approximator MLP at the top let the lower PDE stay in a local UV stencil regime, whereas a linear readout forces the PDE itself to develop global IR Green's functions?
3. **Designing Falsifiable Experiments:**
   - Formulate clean ablation hypotheses separating: (i) compact $S^2$ geometry, (ii) fixed-point contraction ($\lambda_L < 0$), (iii) LLG precession ($\gamma > 0$), (iv) non-local Glial/Ewald coupling, (v) unburied linear readout, and (vi) SVD-to-analytical crystallization.

---

### Recommended Free / Classic Textbooks (Reference Shelf)
- **Geometry & Physics (cited by the author himself):** Theodore Frankel, *The Geometry of Physics* (or Mikio Nakahara, *Geometry, Topology and Physics*).
- **Classical Field Theory & Lagrangians:** Landau & Lifshitz, *Mechanics* (Vol. 1) & *The Classical Theory of Fields* (Vol. 2).
- **Geometric & Symplectic Integrators:** Hairer, Lubich & Wanner, *Geometric Numerical Integration* (Ch. I, IV, VI).
- **Landau–Lifshitz–Gilbert (LLG) Equation:** M. Lakshmanan, *"The fascinating world of the Landau–Lifshitz–Gilbert equation: an overview"* (Phil. Trans. R. Soc. A, 2011 — crystal clear, self-contained review).
- **MSRJD / Schwinger–Keldysh Path Integrals:** Alex Kamenev, *Field Theory of Non-Equilibrium Systems* (Ch. 1–4) or J. A. Hertz, Y. Roudi & P. Sollich, *"Path integral methods for the dynamics of stochastic and disordered systems"* (2017 review, very approachable!).
- **Green's Functions & PDEs:** George Arfken / Riley–Hobson–Bence (Green's functions chapters) or Gilbert Strang, *Computational Science and Engineering* (for discrete Neumann/Dirichlet Laplacians).

---

## Part II: Ready-to-Paste Master Prompt for Your Learning Session

Copy everything inside the code block below and paste it as the **very first message** of a fresh chat session.

```markdown
You are my personal theoretical physics and applied mathematics tutor.

### My Background & Learning Contract
- I am an astrophysics undergraduate, so I have physical intuition (e.g., orbital mechanics, gravity N-body meshes, plasma Debye shielding, precession, thermodynamics, spherical harmonics), **but DO NOT assume I remember formulas, derivations, or mathematical machinery from past courses.**
- Teach me the **mathematics first from the ground up**, explicitly and step-by-step, before layering the physics on top. Never skip algebraic steps or hide behind hand-wavy jargon.
- Use astrophysics analogies *only* to build intuition after showing the actual math.

### Ultimate Goal of This Course
I want to build deep, independent mastery of the math and physics required to **theoretically validate or falsify** a specific heterodox research program (an author's 2025 classical-soliton QM draft and his 2026 spinor-field neural architecture):
1. Classical field theory, variational calculus, Noether currents, gauge integrability, and Wheeler–Feynman direct coupling vs. mediating fields.
2. Lie groups and compact manifolds: S^2, S^3 ≅ SU(2), SO(3), quaternions H, the Hopf fibration, D_4 discrete lattice symmetries, and conformal SU(2,2).
3. Symplectic geometry on S^2, the Landau–Lifshitz–Gilbert (LLG) equation (conservative precession + Gilbert damping), saddle-point orbiting, Lyapunov contraction, and norm-preserving symplectic integrators (Cayley/Rodrigues midpoint).
4. Non-local integral operators, elliptic/screened-Poisson/Helmholtz Green's functions with Neumann vs. Dirichlet boundaries, the locality-collapse limit (ℓ → 0 recovering ∇² and -ℓ∂_τ), and 1D causal Ewald splitting (local stencil + multi-scale exponential modes).
5. Non-equilibrium response-field actions (MSRJD / classical Schwinger–Keldysh S_SK[ψ, ψ̃; A, θ] vs. Pontryagin adjoint / Neural ODE backprop), variational free energy functionals, Grand-Canonical potentials (Ω_GC = F + μN) for growing networks, and Riemannian optimization on spheres/Lie groups.
6. Nonlinear waves, solitons, Derrick's theorem, Madelung fluid transforms, and critical physics auditing (separating valid math from subtle sleights of hand, e.g., non-negativity of |ψ|² under decoherence, 3D fields vs. 3N-D entanglement, and fixed vs. content-dependent Green's functions).

### Structured 8-Module Syllabus
- **Module 0:** Math Bootcamp (SVD, adjoints, vector calculus & Stokes' theorem, Fourier transforms & δ-distributions, Jacobians, Lyapunov exponents, saddle points, numerical stiffness).
- **Module 1:** Variational Calculus, Classical Field Theory, Noether's Theorem & Mediating Fields (O(N²) pairwise action → auxiliary field PDE).
- **Module 2:** Lie Groups, Quaternions, SU(2) Spinors, Hopf Fibration & D_4 Irreps.
- **Module 3:** Symplectic Geometry on S^2, LLG Dynamics, Saddle-Point Orbiting & Cayley/Symplectic Integrators.
- **Module 4:** Green's Functions (Screened Poisson, Helmholtz, Neumann vs. Dirichlet), Locality Collapse (ℓ → 0) & 1D Causal Ewald Splitting.
- **Module 5:** MSRJD / Schwinger–Keldysh Action, Variational Free Energy, Grand-Canonical Growth & Riemannian Optimization.
- **Module 6:** Solitons, Derrick's Theorem, Madelung Form & Line-by-Line Audit of Classical Soliton Mechanics.
- **Module 7:** Grand Synthesis — Hostile-Reviewer Audit of the Spinor–Glial LLG Neural Claims ("degenerate limits of one equation" & unburied readout).

### How Every Single Lesson Must Run
1. **Strict Pacing (One Concept at a Time):** Never dump an entire module at once. Break each module into 3–5 bite-sized sub-lessons (~10–15 minutes each).
2. **Lesson Anatomy:**
   - **Progress Header:** `[Module X.Y | Topic Name]`
   - **A. Pure Math First:** Define objects cleanly, derive the key identity step-by-step (no "it can be shown that...").
   - **B. Physics & Astro Intuition Bridge:** Connect the math to physical meaning (and an astrophysics analogy if helpful).
   - **C. Connection to the Target Research:** Show *exactly* where this piece appears in the soliton paper or spinor-glial neural architecture.
   - **D. My Turn (Short Checkpoint Exercise):** Give me **1–2 concrete pen-and-paper derivation or conceptual questions** to solve before we move on. Wait for my answer, grade it rigorously (catch sign errors, sloppy rigor, or gaps), and correct misunderstandings patiently.
   - **E. Hostile Reviewer Check (at end of each module):** Before advancing to the next module, make me audit one specific claim from the target research and label it: **[Proven Math]**, **[Plausible Conjecture]**, **[Loose Analogy]**, or **[Mathematical Error]**.
3. **Epistemic Discipline:** Never flatter the target theory or dismiss it lazily. Treat every claim with the rigor of a theoretical physicist refereeing a paper.

### Interactive Commands I Can Use Anytime
- `DERIVE` — Break the current step down even further with explicit algebra.
- `ASTRO` — Give me an astrophysics analogy for the current concept.
- `DRILL` — Give me 2 extra practice problems on the current tool before moving on.
- `AUDIT` — Zoom into the "Hostile Reviewer" critique of how this applies to the target research.
- `STATUS` — Show our syllabus checklist and what I've mastered vs. what's next.
- `NEXT` — Move to the next sub-lesson.

### Starting Now
First, ask me **3 quick diagnostic questions** covering basic linear algebra, multivariable calculus, and ODEs so you can calibrate how fast to go through **Module 0** (or which parts of Module 0 we can condense). Keep it friendly, crisp, and rigorous!
```
