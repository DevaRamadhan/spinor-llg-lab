# Sprint 0 Cloud Report — Fair Modern Baselines, `result_v2.json` Auditor & LOO Convex Cold Hash Validation

**Workspace:** Cloud (4-core CPU, 15 GB RAM)  
**Owned Paths:** `cloud_lab/`, `reports/` (zero overlap with Local PC `gpu_lab/` & `results/gpu/`)  
**Status:** **Cloud Sprint 0 Complete** — Ready for Sprint 1 GPU Scaling Handoff.

---

## 1. Deliverables Summary

1. **Fair Modern Flat-$\mathbb{R}^D$ Rivals & Strict Parity Factory ([`cloud_lab/baselines_spec.py`](../cloud_lab/baselines_spec.py)):**
   - Implemented [`FlatGatedDeltaNetModel`](../cloud_lab/baselines_spec.py) (modern flat-Euclidean Gated DeltaNet + Pre-RMSNorm + short causal Conv1d + SiLU + L2-normalized Q/K + unconstrained V + $\gamma_t / \beta_t$ gates + SiLU output gate + SwiGLU FFN; supports both weight-tied looped `K` ticks and stacked layers, plus a `delta_recurrence_fn` hook so `gpu_lab/kernels/chunk_delta.py` plugs in cleanly for Sprint 1 FLOP/throughput parity).
   - Implemented [`ALiBiNoPETransformerModel`](../cloud_lab/baselines_spec.py) (Pre-RMSNorm + SwiGLU + SDPA supporting exact Press et al. geometric `alibi`, pure Flash/SDPA `nope`, and sliding-window `swa`).
   - Verified `< 0.20%` neural parameter parity across all 4 Sprint 0/1/3 preset scales:
     - **`45k`** (Exp 6A algorithmic): `46,345 – 46,435` params (**0.10%** max dev)
     - **`160k`** (Sprint 0 TinyShakespeare): `159,904 – 160,299` params (**0.20%** max dev)
     - **`1p5m`** (Sprint 1 Exp 6B): `1,498,992 – 1,501,120` params (**0.09%** max dev)
     - **`3m`** (Sprint 1 upper scale): `2,999,267 – 3,000,832` params (**0.03%** max dev)

2. **Standardized Receipt v2.0 Validator & Universal Zero-Calibration Auditor ([`cloud_lab/receipt_v2.py`](../cloud_lab/receipt_v2.py)):**
   - Enforces the exact `RESEARCH_PLAN.md` `result_v2.json` contract (`schema_version == "2.0"`, required metrics, `physics_audit`, non-negative bounds).
   - Implements zero-calibration per-tensor symmetric **`Q1.15`**, **`W8A8`**, and **`W4A4`** (`[-7, 7]` weights & activations) evaluators plus universal `run_physics_audit` (canonical $K_{\text{base}}$ tangent-kick $\lambda_L$, kick recovery %, $S_{\text{act}}$, $S^2$ norm error, core rank $r_{\text{eff}}/d$, and stencil Mode-0 SVD spectroscopy).

3. **Leave-One-Out (LOO) Convex Log-Prob Cold Hash Fusion ([`cloud_lab/convex_hash_validation.py`](../cloud_lab/convex_hash_validation.py)):**
   - Eliminates the Round 2 Exp 5 **"Hash Laziness" trap** via exact Leave-One-Out count subtraction on training batches (`LOOColdNgramHashTier`) + numerically stable convex log-probability mixing:
     $$\log p_{\text{mix}}(y \mid x) = \log\!\Big((1 - w_t)\, p_{\text{neural}}(y \mid x) + w_t\, p_{\text{hash}}^{\text{LOO}}(y \mid x)\Big)$$
     with unburied auxiliary neural loss $\mathcal{L} = (1 - \eta)\,\text{NLL}(p_{\text{mix}}) + \eta\,\text{NLL}(p_{\text{neural}}) + \lambda_{\text{fp}}\,\rho_{\text{term}}$ ($\eta = 0.35$).

---

## 2. Verified 160K TinyShakespeare Results (All Validated `result_v2.json` Receipts)

All runs: raw 256-byte vocab, zero tokenizer, `~160.3K` neural params, $T_{\text{train}} = 64$, $K=4$, 400 steps, seed 42, evaluated on held-out 10% Shakespeare at $1\times$ (64 B), $2\times$ (128 B), and $4\times$ (256 B) plus zero-calibration quantization at $4\times$.

### Part A — Pure-Neural Fair Baseline Showdown (160K Sprint 1 Gate-1 Preview!)

| Model (~160.3K Pure Neural) | 1× BPB | 2× BPB | 4× BPB (FP32) | 4× `Q1.15` | 4× `W8A8` | **4× `W4A4` (4-bit)** | **$\Delta$W4A4** | $S_{\text{act}}$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `nope_gpt` (RMSNorm + NoPE) | 3.369 | 3.527 | 3.653 | 3.653 | 3.652 | `3.820` | `+0.167` | 7.33 |
| `alibi_gpt` (RMSNorm + ALiBi) | 2.858 | 2.933 | 2.926 | 2.926 | 2.927 | `3.347` | `+0.421` | 7.03 |
| `flat_deltanet_looped` *(Primary Rival)* | **2.547** | **2.557** | **2.579** | **2.579** | **2.584** | **`3.362`** *(collapsed)* | **`+0.783`** | 6.97 |
| **`su2_hybrid_overdamped` ($(S^2)^H$)** | 2.686 | 2.722 | 2.729 | 2.729 | 2.729 (`+0.000`) | **`2.964` (WINNER)** | **`+0.235`** | **1.73** |

> **Key Sprint 1 Gate-1 Preview:** As predicted by our hostile-referee design, `flat_deltanet_looped` is a genuinely formidable FP32 rival (`2.579` vs `2.729` at 4×). Yet under **zero-calibration per-tensor 4-bit `W4A4` quantization**, unbounded flat-$\mathbb{R}^D$ outliers ($S_{\text{act}} = 6.97$) cause `flat_deltanet_looped` to collapse by **`+0.783 bpb`** (`3.362`), whereas $(S^2)^H$ `su2_hybrid_overdamped` ($S_{\text{act}} = 1.732$) degrades by only `+0.235 bpb` (`2.964`)—**winning by `-0.398 bpb` in 4-bit!** Testing whether this massive `W4A4` separation holds at **1.5M–3M params** on WikiText-103 / FineWeb-Edu is now the headline test for Local PC in Sprint 1.

### Part B — Cold Hash Fusion Ablation (Eliminating the Hash Laziness Trap)

All runs add the identical `1.18 MiB` Tier-2 Cold N-Gram Hash Table (fit strictly on the 90% train split) with **zero external Copy Radar**.

| Model + Fusion Strategy | 1× BPB | 2× BPB | 4× BPB | **Unplugged Neural-Only 1×** | $\rho_{\text{term}}$ | 4× `W4A4` ($\Delta$) | SVD Mode 0 Var / Purity |
|---|---:|---:|---:|---:|---:|---:|---|
| `su2_ewald_additive` *(Round 2 Lazy)* | 2.371 | 2.354 | 2.470 | **`5.805` *(dead core)*** | `0.012` | `2.477` (`+0.007`) | `37.3%` / `99.4%` ($r_{\text{eff}}=3.84$) |
| `su2_ewald_convex_scalar` *(+ LOO)* | 2.351 | 2.363 | 2.403 | **`2.792` *(healthy!)*** | **`0.050`** | `2.466` (`+0.063`) | **`46.3%`** / `98.2%` ($r_{\text{eff}}=3.37$) |
| `su2_ewald_convex_gated` *(+ LOO)* | 2.271 | 2.269 | 2.335 | **`2.853` *(healthy!)*** | **`0.045`** | `2.352` (`+0.017`) | **`45.0%`** / `98.5%` ($r_{\text{eff}}=3.44$) |
| **`su2_hybrid_overdamped_convex_gated`** | **`2.261`** | **`2.255`** | **`2.319`** | **`2.757` *(best!)*** | **`0.046`** | **`2.336` (`+0.017`)** | `39.7%` / **`99.0%`** ($\lambda_L = -0.103$) |

- **Hash Laziness Solved:** Replacing naive additive logits with **LOO + Confidence-Gated Convex Log-Prob Mixture ($\eta = 0.35$)** improved held-out 4× BPB by **`-0.151 bpb`** (`2.470 → 2.319`), restored the unplugged neural core by **`-3.048 bpb`** (`5.805 → 2.757`), kept $\rho_{\text{term}}$ `3.8×` stronger (`0.046` vs. `0.012`), preserved contracting Lyapunov stability ($\lambda_L = -0.103$), and held zero-calibration 4-bit `W4A4` degradation to **`+0.017 bpb`**.

---

## 3. Integration Notes for Local PC (Sprint 1 Handoff)

- Import fair baselines directly via:
  ```python
  from cloud_lab.baselines_spec import build_fair_model, SPEC_PRESETS
  model = build_fair_model("1p5m", "flat_deltanet_stacked")
  ```
- Plug Local PC's chunkwise WY kernel into `FlatGatedDeltaNetModel` with zero API changes:
  ```python
  for layer in model.layers:
      layer.delta_recurrence_fn = chunkwise_wy_delta_rule
  ```
- Validate every GPU Sprint 1 receipt before pushing:
  ```bash
  python cloud_lab/receipt_v2.py --validate results/gpu/<run>.result_v2.json
  ```
- Verified Sprint 0 receipts are committed in `cloud_lab/results/sprint0/*.result_v2.json`.
