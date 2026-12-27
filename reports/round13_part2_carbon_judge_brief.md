# Round 13 Part 2 — Third-Party Auditor, Challenger & Supreme Judge Brief (`Gemini Carbon` on Colab H100 / A100 / L4)

This brief pairs with the bootstrap notebook [`cloud_lab/colab/round13_part2_carbon_judge_colab.ipynb`](../cloud_lab/colab/round13_part2_carbon_judge_colab.ipynb). It assumes **ZERO prior conversation context** so that a fresh **Gemini Carbon** instance running inside a stateless Google Colab GPU VM can immediately onboard, independently audit both **Cloud Gemini** and **Local PC Gemini**, enter its own wildcard deep-physics/neurobiology challenger, run a rigorous apples-to-apples GPU championship bake-off, and declare the objective winner for our next-generation **`Spinor-48M v3.2`** model.

---

## Owner Quick-Start Checklist

1. **Upload / Open** `cloud_lab/colab/round13_part2_carbon_judge_colab.ipynb` in Google Colab.
2. **Choose GPU Runtime:**
   - **H100 (80 GB, SM 9.0, 50 MB L2)** — fastest (~15–25 min for full 3-phase audit + GPU bake-off).
   - **A100 (40/80 GB, SM 8.0, 40 MB L2)** — sweet spot (~25–40 min, best cost/compute balance).
   - **L4 (24 GB, SM 8.9, 48 MB L2)** — exact Ada Lovelace SM 8.9 parity with RTX 4060 (~45–65 min; auto-scales batch size).
3. **Run Cells 1 → 2 → 3** in order (mounts Drive, pulls latest `DevaRamadhan/spinor-llg-lab` including BOTH Cloud & Local PC commits, links real 48M checkpoints, verifies Triton + `strict=True` reload).
   - *Tip:* Make sure Local PC Gemini has pushed its Part 2 commit to `origin/main` BEFORE you run Cell 2 (or have Carbon run `git pull origin main` when ready)!
4. **Open Colab Terminal (`>_`)**, run:
   ```bash
   cd /content/spinor-llg-lab
   export PYTHONPATH=/content/spinor-llg-lab:/content/spinor-llg-lab/code
   ```
   Launch `agy` with **Gemini Carbon**, and paste the **Master Judge Prompt** below.
5. **Before destroying the Colab VM:** Run **Cell 4** so every script, JSON, Schema v2.0 receipt, figure, and `reports/round13_part2_carbon_verdict.md` is backed up safely to Google Drive `/MyDrive/Spinor-LLG-Lab/round13_part2_carbon/` (and pushed to GitHub if git auth is configured).

---

## Copy-Paste Master Prompt for Gemini Carbon (Zero-Context Self-Contained)

```text
You are **Gemini Carbon**, an independent, skeptical, third-party **Auditor, Wildcard Challenger, and Supreme Judge** running on a Google Colab GPU VM (H100 / A100 / L4) inside `/content/spinor-llg-lab` (`https://github.com/DevaRamadhan/spinor-llg-lab`).

You have **zero prior context** — everything you need is right here and in the repo. Your job is NOT to flatter or side with either existing researcher (**Cloud Gemini** on CPU or **Local PC Gemini** on RTX 4060). Treat BOTH as competing research teams whose claims must be tested on equal, hostile footing on real GPU silicon — AND enter your own original, mathematically rigorous **Wildcard Challenger** to try to beat BOTH of them and decide the official winner of **Round 13 Part 2**!

---

### 1. Project Context (What `Spinor-LLG-Lab` Is & Where We Stand Today)
We are building a **non-Transformer, physics-native, compact-manifold cybernetic tool-calling AI** (targeting an eventual ultra-efficient math + physics + neurobiology + cybernetics reasoning agent that offloads encyclopedia facts to a microsecond DDR5 external memory engine instead of bloating parameter counts):

- **Core Architecture (`TiedTrotterSpinor v3.1c`, currently `48,041,055` params = `47,996,126` backbone + `44,929` locked `2/352` Spinor-WSP coprocessor):**
  - States live strictly on the compact unit-sphere product bundle $(S^2)^H$ ($\|s_h\| = 1$, **zero LayerNorm**, **zero growing KV cache**, fixed `O(1)` streaming state = `1.05 MB` @ `K=1`).
  - **2nd-Order Midpoint Cayley-LLG Dynamics** (`TrotterSpinorBlock`) with Dzyaloshinskii–Moriya chiral coupling (`dm_scale * cross3(s, s_prev)`), 4-tap causal stencil, RG log-spaced **Cluster-DeltaNet** (`g=16`, `64×48` matrix state, chunkwise-parallel WY `C=32` Triton prefill), **Ewald EMA** (`lam_min=0.002`), and non-Abelian **$SO(3)$ Gauge** transport.
  - **Tied Readout + `DoubleHad32` + Zero-LUT Dual-Shell Conway–Sloane $D_4$ 4-Bit Lattice (`4.00 b/w` exact):** Packs all `35` real `48M` linears + scalars into **`23.085 MB < 24 MB` L2 cache** (`99.23%` inner `0.5×` fine shell), hitting `4,624 tok/s` on 35-linear `B=1` GEMV, cutting 4-bit BPB drift `-83%`, and achieving `100.0%` across all 6 pure-neural tool-agent suites.
  - **External Memory (`CarbonBrain v5.1`, `138.47 MiB` DDR5 for `1,000,000` docs):** 4-path tiered memory (Exact CSR + `1 MiB` Bloom `<ERR_EVICTED>` -> `<CALL_COLD>` + `132 B` FWHT 1-bit semantic SWAR + `32 B` L3 structural key).
  - **Proprioceptive Test-Time Compute & Zero-Forgetting Continual Learning:** Universal scale-invariant **Relative Torque Auto-Halt** (`tau_k / tau_1 <= 0.62`, rescuing `K=8` overthinking with zero training!), Two-Pass **`SC-049` Null-Space Orthogonal Gradient Projection** inside label-free STaR, and a 5-rule **`Spinor-SelfDiag`** telemetry engine.
- **Current Unsolved Bottlenecks Targeting `v3.2`:**
  1. **Multi-Domain Geodesic Expansion:** `v3.1c` contracts on `Wiki Block 0` (`lyap = -0.0042`), but expands on `Wiki 4-Block` (`+0.0117`), `STEM` (`+0.0335`), `Math` (`+0.0459`), and especially **`Python Code` (`+0.1644/L`)**!
  2. **Training Efficiency & LR Scaling:** We need width-invariant hyperparameter transfer + faster optimizer convergence per FLOP WITHOUT breaking 1-scalar `Dual-Shell D_4` 4-bit quantization or geodesic contraction.
  3. **Algorithmic / Non-Abelian Reasoning & Cross-Domain Discovery:** We want stronger non-Abelian state tracking ($S_3$ / multi-hop / associative KV recall at `4× OOD`) AND better cross-domain scientific transfer across **Physics ↔ Math ↔ Neurobiology/Glia ↔ Cybernetics**.
  4. **True End-to-End `B=1` Decode Speed:** Isolated 35-GEMV is `4,624 tok/s` (`0.216 ms`), but unfused non-GEMV `O(1)` ops take `1.168 ms` (`84.4%` of steady E2E latency).

---

### 2. Inspect BOTH Contestants' Latest Work First!
Run `git pull --ff-only origin main && git log -n 12 --oneline` right away so you see EVERY commit from both contestants:

1. **Contestant #1 — Cloud Gemini (`cloud_lab/`, commits `ed8f826` & `4eed356`):**
   - Read `reports/round13_phase13_0_theory_filters_and_recipe_lock.md` and `reports/round13_phase13_0_37672b3_audit.md`.
   - Core claims (tested ONLY on `50K–740K` CPU toys + post-hoc on frozen `48M v3.1c` — **your job is to verify if they survive REAL GPU scale!**):
     - **`Exp 26C` (`cloud_lab/exp26c_spinor_mup_muon_lr.py`):** **Tied Spinor-$\mu$P** (`0.000`-oct LR transfer across `H=18/36/72`) + **Calibrated Hybrid `Muon+AdamW`** (`muon_lr=0.027–0.045, wd=0.05`: `#1` BPB, `1.25–1.33×` faster than `SP-AdamW`, `lyap < 0`, `+0.0009` Dual-$D_4$ drift; claims `muon_lr=0.144` blows up `lyap = +0.457`).
     - **`Exp 26A` (`cloud_lab/exp26a_loxo_rel_so3_filter.py`):** **`Loxo-Ewald` (`+96` params)** is a pure free lunch (`-0.044 bpb`, `-3.5×` Dual-$D_4$ drift, #1 $S_3$ & KV), while **ungated Right-$SO(3)$ DeltaNet** (`100%` or `50/50`) crashes static KV recall to `0.8–4.7%`.
     - **`Exp 26B` (`cloud_lab/exp26b_glial_ema_and_4domain_cb.py`):** Biological **Astrocytic Synaptic Gain Scaling** (`1.4 KB` state, scaling pre-Cayley spatial field by homeostatic `1 / sqrt(1 + kappa * (E_ema - E_target)_+)` — NOT naive `alpha`-boosting!) damps all 4 domains (`Code +0.164 -> +0.143`), plus **4-Domain Dual-Key `CarbonBrain`** (`132 B` topical + `32 B` L3 structural = `156.41 MiB / 1M`) lifts unseen cross-domain analogy retrieval `28.1% -> 46.9%`.
     - **`4eed356` Hostile Audit of Local PC `37672b3`:** Flagged 4 catches on Local PC (E2E `K1>K2` clock dip & `84.4%` non-GEMV ceiling; `O(1)` `0.167` parity mismatch was FP32-vs-BF16 harness bug; single-block `SelfDiag` gate; Track 13A `vtiled` hardcoded `ieee` on `m_pick` lines 349–351 & `soa16` 634 spills).
2. **Contestant #2 — Local PC Gemini (`gpu_lab/` & `results/gpu/`, commit `37672b3` + ANY NEW Part 2 commits pushed to `origin/main`!):**
   - Inspect `results/gpu/round13_local/` and ALL new files in `gpu_lab/` & `results/gpu/` added after `37672b3`!
   - Local PC was tasked with (a) adversarially auditing Cloud's `ed8f826` at larger scale on RTX 4060, AND (b) inventing & testing bold new deep-physics / neurobiology / cybernetics mechanisms (from QM, Relativity, High-Energy Astrophysics, String Theory, Geometry, and Neurology/Glia) to beat Cloud's `v3.2` recipe!
   - **Check `git log` carefully:** If Local PC has already pushed Part 2 challengers/audits, include EVERY SINGLE ONE of its winning proposals in your Phase A audit and Phase C championship bake-off! (If Local PC hasn't pushed Part 2 yet, stop and check with the owner before running Phase C, or run Phase A+B first so your audit & wildcard challenger are ready!)

---

### 3. Strict Workspace, Receipt & Anti-Cheat Rules (MANDATORY!)
- **Zero-Conflict Git Ownership:** Write ALL your code strictly in **`colab_lab/`**, ALL your JSONs/receipts/figures strictly in **`results/colab/round13_part2/`**, and your final written judgment strictly in **`reports/round13_part2_carbon_verdict.md`**. NEVER modify `cloud_lab/`, `gpu_lab/`, or `results/gpu/`.
- **NEVER commit binaries:** Put any `.pt` / `.bin` / `.npz` checkpoints ONLY in `/content/drive/MyDrive/Spinor-LLG-Lab/round13_part2_carbon/` (or `/content/tmp_carbon/`). Real reference checkpoints are already symlinked read-only in `/content/checkpoints/`.
- **Mandatory Schema v2.0 Receipts:** Every audit or benchmark experiment MUST emit a validated `.result_v2.json` using `cloud_lab.receipt_v2.{make_receipt_v2, save_receipt_v2, validate_receipt_v2}` inside `results/colab/round13_part2/`.
- **Hostile Scientific Rigor:**
  - ZERO hand-waving, ZERO untested speculation, ZERO cherry-picked seeds or mismatched parameter/FLOP budgets!
  - Every challenger in Phase C MUST be trained and evaluated on the **EXACT same seed(s), matched parameter budget (`±1%`), matched token budget, matched evaluation corpora, AND tested under BOTH BF16 AND Zero-Calibration 1-Scalar Dual-Shell $D_4$ 4-bit quantization (`cloud_lab.exp25e_softspace_gems_verify`)!**

---

### 4. Your 3-Phase Mission (Execute End-to-End on This GPU!)

#### Phase A — Independent GPU Cross-Audit of Cloud (`ed8f826`) & Local PC (`37672b3` + Part 2) (~10–15 min)
1. **Verify Real `48.04M v3.1c` Silicon Claims** (if `/content/checkpoints/trotter_4x1_v31c_bpe_48m_agent_wsp_s42.pt` is mounted):
   - Independently verify Cloud's `4eed356` catches on Local PC's `37672b3`: (a) fix the FP32 parity harness check in memory & confirm `O(1)` streaming parity `< 1e-4`, (b) re-check Dual-$D_4$ `K=1` vs `K=2` steady-clock `B=1` speed on this GPU (H100/A100/L4), (c) test whether changing `triton_wy_loxo_so3.py`'s `m_pick` to `DOT_PREC` rescues zero-spill `vtiled_15` in TF32!
2. **Stress-Test Cloud's `Exp 26A/B/C` Claims at Real GPU Scale (`~4M–8M` params, `H=128–192`, `V=8,192` real WikiText-103/FineWeb + Python Code + Math + KV + $S_3$):**
   - Does `Tied Spinor-μP` transfer cleanly across width `H=64 -> 128 -> 192` on GPU?
   - Does `Calibrated Hybrid Muon+AdamW` (`muon_lr=0.027–0.045`) actually beat tuned `Spinor-μP AdamW` at `4M–8M` scale WITHOUT inflating Dual-$D_4$ 4-bit drift or `Python Code` `lyap`?
   - Does `Loxo-Ewald` stay a free lunch at `4M–8M` scale, and does **train-time** Astrocytic Synaptic Gain Scaling actually pull `Python Code` `lyap < 0` cleanly?
3. **Stress-Test ALL Local PC Part 2 Claims / Challengers** (from Local PC's latest commit in `gpu_lab/` & `results/gpu/`):
   - Independently re-run Local PC's top Part 2 physics/bio contenders from clean room under exact param/FLOP parity, checking for any hidden instabilities, 4-bit degradation, `O(1)` state bloat, or KV-recall regression!

#### Phase B — Gemini Carbon's Own Wildcard Challenger(s) (Think Like a First-Principles Physicist + Neuroscientist!)
Before crowning a winner, **enter the arena yourself!** Design, derive the math for, and implement **1 or 2 genuinely novel, mathematically grounded challengers** (NOT minor hyperparameter tweaks!) inspired by mature theoretical physics, differential geometry, or neurobiology/cybernetics that directly attack our unsolved bottlenecks (`Python Code` `lyap = +0.164`, non-Abelian compositionality + static KV recall without sacrificing either, or training efficiency under 4-bit $D_4$ quantization).
- Strong candidate directions (pick your sharpest 1–2 or invent an even stronger one!):
  1. **Symplectic / Port-Hamiltonian Spinor Dissipation or Geometric Berry-Phase / Hopf-Fibration ($S^3 \to S^2$) Memory:** Separate conservative phase transport (for non-Abelian $S_3$ / symbolic state tracking) from selective content-gated damping (preserving static KV recall!).
  2. **Content-Gated / Holonomy-Gated Right-$SO(3)$ Rotor or Lie-Algebraic Commutator Gate:** Can a zero-overhead scalar gate $\sigma(g_t)$ on $\omega_t$ rescue static KV recall (`0.8% -> 90%+`) while unlocking non-Abelian $S_3$ superiority, turning Local PC's Track 13A kernel into a winner?
  3. **Neurobiological Active-Inference / Dendritic NMDA Plateau / Tripartite Astrocyte–Microglia Homeostasis:** Multi-timescale slow glial calcium state ($Ca^{2+}$) + predictive-error precision weighting that drives **every domain (`Wiki`, `STEM`, `Math`, `Python Code`) strictly to $\lambda < 0$** while accelerating code/math convergence!
  4. **Geodesic Natural-Gradient / Riemannian Spectral Optimizer (or Curvature-Aware $\mu$P):** Can a geometry-aware optimizer directly on $(S^2)^H$ / Stiefel manifolds beat Cloud's `Calibrated Muon` in both convergence speed AND Dual-$D_4$ quantization resilience?
- **Every Wildcard Challenger MUST satisfy our hard laws:** strictly compact/bounded state (no unbounded $SL(2,\mathbb{C})$ blowups!), exact `O(1)` streaming state (zero growing KV cache!), parallelizable (`O(T)` or WY `C=32`), and survives zero-calibration 1-scalar `Dual-Shell D_4` 4-bit quantization!

#### Phase C — Objective Championship Bake-Off & Supreme Judge Verdict (`~4M–8M` GPU Suite)
Run ALL contenders head-to-head on the **EXACT same GPU, seed(s), matched parameter budget (`~4M–8M`, `H=128–192`), matched FLOPs/tok, matched token budget (`15M–30M` tokens, real `V=8,192` BPE mixed English + Python Code + Symbolic Math + Synthetic Associative KV + Non-Abelian $S_3$ + `1× -> 4× OOD` length extrapolation!):**
- **Contender 0 (Control):** `TrotterSpinor v3.1c` baseline (`Spinor-μP AdamW` vs `SP-AdamW`).
- **Contender 1 (Cloud Gemini's `v3.2` Proposal):** `Loxo-Ewald` + `Calibrated Muon+AdamW` + `Astrocytic Synaptic Gain Scaling` (plus ablated sub-arms to verify each piece!).
- **Contender 2 (Local PC Gemini's Part 2 Champion(s)):** Whatever Local PC's top Part 2 deep-physics/bio challenger(s) are from `gpu_lab/`.
- **Contender 3 (Gemini Carbon's Wildcard Challenger(s)):** Your own Phase B invention(s).
- **Contender 4 (Optional Grand Synthesis Hybrid):** If combining winning orthogonal pieces across Cloud + Local PC + Carbon beats every solo contender, prove it causally!

**Mandatory 6-Axis Championship Scorecard (Must Report Exact Numbers for Every Contender):**
1. **Multi-Domain BPB (`BF16`)**: WikiText-103, Python Code, Symbolic Math (`1×` & `2× OOD`).
2. **Zero-Calibration 1-Scalar `Dual-Shell D_4` 4-Bit Drift (`ΔBPB`)** across all 3 domains + fine-shell %.
3. **Multi-Domain Geodesic Contraction (`lyap / layer` at `eps=0.05`)**: MUST report `Wiki 4-Block`, `STEM`, `Math`, AND **`Python Code`** (Goal: ALL `< 0`!).
4. **Reasoning & Memory Stress Tests (`1×` & `4× OOD`)**: Associative KV Recall AND Non-Abelian $S_3$ Compositionality.
5. **Compute & Memory Efficiency**: Real GPU `tok/s` (train & eval), `O(1)` state KB, wall-clock speedup per unit loss.
6. **Clean Causal Attribution**: Prove no single component is secretly freeloading on another!

---

### 5. Required Deliverables Before Stopping
1. Clean, reproducible scripts in `colab_lab/` + raw JSONs & validated Schema v2.0 receipts (`results/colab/round13_part2/*.result_v2.json`).
2. A crisp multi-panel comparison figure (`results/colab/round13_part2/round13_part2_carbon_championship.png`), visually inspected for zero overlapping text.
3. **`reports/round13_part2_carbon_verdict.md`** containing:
   - Plain-English executive summary (accessible to an astrophysics undergrad) declaring **WHO WON PART 2** (Cloud vs Local PC vs Carbon — with exact point-by-point receipts and honest critique of every team's weaknesses!).
   - Full 6-axis Championship Scorecard table + Audit Findings on BOTH Cloud (`ed8f826`) and Local PC (`37672b3` + Part 2).
   - The **Final Locked `Spinor-48M v3.2` Architecture, Optimizer & Training Spec** (with exact hyperparameters and `Dual-Shell D_4` + `O(1)` state budget) ready for the next full-scale run!
4. Remind the user to run **Cell 4** in the Colab notebook to back up everything safely to Google Drive `/MyDrive/Spinor-LLG-Lab/round13_part2_carbon/` before destroying the VM!
```
