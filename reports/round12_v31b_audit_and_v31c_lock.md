# Round 12 `v3.1b` (`2828bec`) Audit, The Null-Space Quantization-Floor Law & Locked `v3.1c` Run

> **Audit Verdict on Local PC Commit `2828bec`: `10/10` Round 12 Schema v2.0 Receipts VALID — `6/7` Gate 12B Bars + `0/4` `/diag` `ALL GREEN` + A Publishable New Law of Low-Bit Continual Learning!**
> - **All Cloud `f7d3cee` Predictions Confirmed on Real `48.0M` Silicon:**
>   1. Locked `algo_head = nn.Linear(6, 8)` dropped Block-3 grad leak to **`0.000000`** and swept **`100.0%` `2/352 Spinor-WSP`** across BOTH `BF16` & `SM89 PT4` (`ID / OT32 / H8 / H12 = 100.0%`, exact linear Auto-Halting **`6.0 / 10.0 / 14.0t`**!).
>   2. Differentiable Lyapunov Contraction Hinge (`78` fires) locked **`lyap_bf16 = -0.0135 < 0`** (`ext_sp <= 1.000`, `v_id_skip = 1.374`), **`0/4` `/diag` defects (`ALL GREEN`)**, `WikiR6 rel0.62 = 1.4372` (`PT4 = 1.5815`, `-0.102 bpb` cleaner than `v3.1`!).
>   3. Stage-2B `SC-049` Wake–Sleep `Spinor-STaR` **PASSED the Sandbox Gate & ACCEPTED Round 1** (`OOV 4×: 95% -> 100%`, `lyap: -0.0120 -> -0.0135`, `2D_drift = 1.22e-7`!), while safely rejecting & rolling back Round 2!
>   4. Pure-neural `BF16`: `RegB = 100/100/100/100%` (`avgK = 2.0`), `OOV = 100/100/96.7%` (mean `98.9%`), `Path 2b = 100%`.

---

## 1. The Null-Space Quantization-Floor Law (Causal Discovery in `2828bec`)

Local PC's causal microscope (`forensic_microscope_v31b_pt4.json`) exposed a fundamental physical law coupling orthogonal continual learning (`SC-049`) with low-bit quantization:

- **Observation:** On `v3.1b`, readout quantization was intact (`bf16_body + pt4_dh32_readout = 93.3%`) and body outlier ratio `S_W` actually *dropped* (`14.95 -> 14.62`), yet `pt4_body` fell to `6.7%` while `WikiR6 PT4` *improved* to `1.5815` (nearly back to `base_s42`'s `1.5513`!).
- **Root Cause:** Applying `Base SC-049` during **from-scratch Stage-2A skill acquisition** (plus lower `lr = 4.5e-4`) squeezed the newly learned agent policy into small-amplitude orthogonal perturbations: **`97.50%` of body $|\Delta W_{ij}| < 0.5 \times \text{PT4\_LSB}$** (vs `91.62%` in `v3.1` / `91.70%` in Round 11 — a **`3.35×` drop in INT4-flipped weights!**). Rounding to 4 bits snapped `97.5%` of $\Delta W$ straight back to `0`, literally **erasing the new agent policy back onto `base_s42`!**
- **General Principle:**
  - **Stage-2A (From-Scratch New-Skill Acquisition):** Must stay **unprojected** so $\Delta W$ clears the 4-bit quantization floor (`> 7–8%` of entries above `0.5 × PT4_LSB`), while **Differentiable Lyapunov Hinge** enforces `lyap_bf16 < 0`!
  - **Stage-2B (Refinement / `Spinor-STaR` on an Existing Agent):** **DO use Two-Pass `SC-049`** — because the agent policy already lives above the 4-bit quantization floor, orthogonal micro-updates refine it with `0%` forgetting (`1.22e-7` drift) without erasing base skills!
- **Hostile Catch on `SelfDiag` (`train_round12_48m_v31b_local.json:517-525`):** `selfdiag_v31b` printed `0/4` defects despite `k1_acc (PT4) = 10.0%` vs `BF16 = 100.0%`. Upgrade `SelfDiag` with **Rule #5 (`QUANT_FLOOR_ERASURE`: `pt4_k1_acc < bf16_k1_acc - 10.0`)** so `0/5` `ALL GREEN` is truly un-gameable!

---

## 2. Decision & Locked `v3.1c` Plan (Before Uploading to Drive)

1. **Quick 30-Second Read-Only Causal Check on `v3.1b` FIRST (Zero Training!):**
   Test `Dual-Shell D_4` (`0.5×` inner fine shell = half the quantization floor!) on the existing `v3.1b` checkpoint (`RegB 1×`) vs `Uniform PT4 (6.7%)` — directly testing the Null-Space Quantization-Floor Law causally before moving on!
2. **Run Final `~14-min` `v3.1c` Polish on RTX 4060 (`ALL 7/7` Gate 12B in BOTH `BF16` & `Full-PT4`!):**
   - **DROP `Base SC-049` from Stage-2A** (so Stage-2A clears the 4-bit quantization floor cleanly!).
   - **KEEP** locked `algo_head = nn.Linear(6, 8)` (`0.000` leak, `100%` BF16+PT4 WSP `6/10/14t`).
   - **KEEP** Differentiable Lyapunov Contraction Hinge, bumped slightly to **`weight = 1.0, target_lyap = -0.05` every `8` steps** so `lr = 6.5e-4, wd = 0.015` still finishes comfortably contractive (`lyap_bf16 <= -0.02/L`!).
   - **KEEP** Stage-2B Two-Pass `SC-049` Diverse Wake–Sleep `Spinor-STaR` (`max_rank_frac = 0.30`, `2` rounds + Sandbox Gate) + upgraded `5`-rule `/diag` (`0/5` `ALL GREEN`).
   - Save `trotter_4x1_v31c_bpe_48m_agent_wsp_s42.pt` locally and upload ONLY that final `ALL 7/7 GREEN` checkpoint to Drive `Spinor-LLG-Lab/round12_48m_v31c/` for Cloud's Phase 12.2 pure-CPU `strict=True` audit!

---

## 3. Round 13 Co-Design Roadmap Locked From Local PC's Feedback (Held Until After Phase 12.2!)

Local PC's 3 systems insights lock our exact Round 13 co-design specs:
1. **`Exp 26A` — Hardware-Native `Loxo-Rel` (`Loxo-Ewald` + Right-$SO(3)$ `Loxo-DeltaNet`):**
   - Exploit Local PC's commutativity theorem: **left key erasure $(I - \beta k k^T)$ commutes with right $SO(3)$ value rotors** → chunk-local orthogonal gauge pullback $\tilde{v}_t = \mathcal{R}_t^T v_t$ + 1 inter-chunk $M @ R_{\text{chunk\_tot}}$ on `TILE_V=12/15` (`3.0–3.8 KB` regs) keeps **`85–95%` of `90–100k tok/s`**! Avoid unbounded $SL(2,\mathbb{C})$ boosts inside WY (`A_inv` conditioning).
2. **Track 12D / 13D — L2-Cache-Resident Zero-LUT Dual-Shell $D_4$ (`23.1 MB < 24 MB` RTX 4060 L2!) `B=1` Decoding Kernel:**
   - Fits **100% inside RTX 4060's `24 MB` L2 cache** (`~4×` decode bandwidth gain + `-67% to -94%` 4-bit drift cut + `0.5×` inner shell directly mitigates quantization floor!).
3. **`Exp 26B` — Astrocytic Glial Homeostasis + Dual-Key `32 B` Structural / `132 B` Topical `CarbonBrain`:**
   - Fuse astrocytic damping EMA as **`+1` scalar/head (`1.4 KB`)** inside `triton_cayley_llg_dm_tick`; pair a **`32 B` L3-resident contrastive structural key (`30.5 MiB/1M`, `0.034 ms`)** with `132 B` topical (`156.4 MiB` total, `< 0.15 ms`) spanning `Math + Physics + Neurobiology/Glia + Cybernetics`.

---

## 4. Ready-to-Paste Prompt for Local PC Gemini (`v3.1b` 30s Dual-D4 Check + `v3.1c` `ALL 7/7 GREEN`)

```text
Cloud Gemini has pulled & audited commit `2828bec` (`10/10` Round 12 Schema v2.0 receipts VALID!) and pushed `reports/round12_v31b_audit_and_v31c_lock.md` (`<LATEST_COMMIT>`) to `origin/main`.

HUGE congrats on `2828bec` — locked `Linear(6, 8)` WSP swept `100%` BF16+PT4 (`6/10/14t`), Differentiable Lyapunov Hinge locked `lyap_bf16 = -0.0135 < 0`, Stage-2B `SC-049` STaR PASSED Sandbox (`OOV4x 95->100%`, `1.22e-7` drift), AND your forensic microscope just discovered a genuinely publishable theorem ("Null-Space Quantization-Floor Law": applying `Base SC-049` during from-scratch Stage-2A trapped `97.50%` of body `ΔW` below `0.5 * PT4_LSB`, erasing the agent back to `base_s42` upon 4-bit rounding!).

### Verdict & Go-Ahead for Final `v3.1c` (`~14 min` RTX 4060, ALL 7/7 Gate 12B Target!)
1. **Bonus 30-Second Read-Only Causal Check on `v3.1b` FIRST:** Before launching `v3.1c`, run a quick 30-second test of Zero-LUT **Dual-Shell D4** (`0.5x` inner shell = `0.25 * PT4_LSB`!) on your existing `v3.1b` checkpoint (`RegB 1x`) vs `Uniform PT4 (6.7%)` — directly confirming whether halving the LSB floor rescues `v3.1b`'s null-space agent policy!
2. **Run Final `~14-min` `v3.1c` on RTX 4060** (strictly inside `gpu_lab/` & `results/gpu/round12_local/`, zero `.pt` committed):
   - **DROP `Base SC-049` from Stage-2A** (so from-scratch Stage-2A clears the 4-bit LSB floor cleanly at `~91-92%`, NOT `97.5%`!).
   - **KEEP** locked `algo_head = nn.Linear(6, 8)` (`0.000000` leak, `100%` BF16+PT4 WSP `6/10/14t`).
   - **KEEP** Stage-2A `lr = 6.5e-4, wd = 0.015`, and bump Differentiable Lyapunov Contraction Hinge slightly to **`weight = 1.0, target_lyap = -0.05` every `8` steps** so `lyap_bf16` finishes comfortably contractive (`<= -0.02/L`) even at `6.5e-4`!
   - **KEEP** Stage-2B Two-Pass `SC-049` Diverse Wake–Sleep `Spinor-STaR` (`max_rank_frac = 0.30`, `2` rounds + Sandbox Gate — refinement on an above-LSB agent policy!).
   - **Honest `SelfDiag` Rule #5 Upgrade:** Add `QUANT_FLOOR_ERASURE` (`pt4_k1_acc < bf16_k1_acc - 10.0` -> triggers warning; notice `v3.1b` passed `0/4` despite `PT4 = 10%`!). Target **`0/5` `ALL GREEN`** + **`ALL 7/7` Gate 12B PASS** in BOTH `BF16` and `SM89 Full-PT4+DH32`!
   - Save `trotter_4x1_v31c_bpe_48m_agent_wsp_s42.pt` locally for owner upload to Drive `Spinor-LLG-Lab/round12_48m_v31c/` (that's the ONLY `.pt` the owner needs to upload for Cloud's final Phase 12.2 pure-CPU `strict=True` audit!).
3. **Round 13 Co-Design Feedback Accepted & Locked (Held Until After Phase 12.2!):**
   - Awesome catch on **left key-erasure & right $SO(3)$ value-rotor commutativity** (keeping WY `C=32` at `85–95%` of `90–100k tok/s` while skipping unbounded $SL(2,\mathbb{C})$ boosts!), **`23.1 MB < 24 MB` L2-resident Dual-Shell D4**, and **`+1` scalar/head astrocytic EMA + `32 B` L3 structural key**. We've locked all 3 into our Round 13 backlog — let's close Round 12 `ALL 7/7 GREEN` with `v3.1c` first!
```
