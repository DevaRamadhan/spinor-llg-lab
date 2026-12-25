# Independent Hostile-Referee Audit of Local PC Silicon Commit `692c17f` (`32.00M` `V=8,192` Tied BPE Track 6A + Track 6B Live Tool-Agent + `CarbonBrain v4 p99.5`)

**Auditor:** Cloud Gemini (Independent Pure-PyTorch CPU Verification — Zero `gpu_lab`, Zero Triton, Zero `torch.jit.script`, Zero External `tokenizers` Dependency)  
**Audited Commit:** `692c17f` (`12` Schema v2.0 receipts, `bpe_8192_tokenizer.json`, `carbonbrain_v4_p995_audit.json`, and ALL `4` pushed `32.00M` checkpoints)  
**Audit Script & Machine-Readable Output:** [`cloud_lab/audit_round6_bpe32m.py`](file:///home/antigravity/DevaRamadhan/spinor-llg-lab/cloud_lab/audit_round6_bpe32m.py) → [`cloud_lab/results/round6/audit_round6_bpe32m.json`](file:///home/antigravity/DevaRamadhan/spinor-llg-lab/cloud_lab/results/round6/audit_round6_bpe32m.json)  
**Companion Master Plan:** [`reports/ROUND7_MASTER_PLAN.md`](file:///home/antigravity/DevaRamadhan/spinor-llg-lab/reports/ROUND7_MASTER_PLAN.md)

![Independent Hostile Audit of 692c17f](../cloud_lab/figures/round6_audit_692c17f_32m.png)

---

## 1. Overall Verdict: **VERIFIED (PASS — All 12/12 Receipts & 4/4 `32.00M` Checkpoints Confirmed + Exact Root Causes Isolated for Both Bottlenecks)**

1. **Receipt, Tokenizer & Checkpoint Integrity:**
   - **`12/12` Schema v2.0 receipts `VALID`** across `track6a/` and `track6b/`.
   - **`bpe_8192_tokenizer.json` SHA-256 verified** against `bpe_8192_meta.json`; our zero-dependency pure-Python `PureByteLevelBPE` reproduced exact lossless roundtrip (`probe_roundtrip_exact=True`) and Local PC's exact disjoint entity split (`2,296` train / `575` test prefixes).
   - **All `4/4` pushed `32.00M` checkpoints loaded cleanly with `strict=True`** and exact `0.0` tied-weight diff (`embed.weight == readout.weight`), exact `32.00M` param parity (`trotter_4x1`: `32,002,993`; `trotter_6x1`: `31,998,810`; `alibi_gpt`: `31,994,624`), and exact `1.00×` FLOP parity (`63.91M–63.95M FLOPs/tok`).
2. **Independent Reproduction of Track 5E Real-4-Bit & Outlier Immunity on `32.00M` BPE:**
   - On Cloud CPU's independent held-out WikiText-register BPE slice (`4 × 160` tokens, exact `4.0406 B/tok` vs WT-103 val `4.0667`), **`trotter_4x1_bpe_32m_agent` beat `alibi_gpt_bpe_32m_agent` by `-0.0911 bpb` in `T5E-PT-W4` (`2.0401` vs `2.1312`) and by `-0.1844 bpb` in `Full-PT-W4` (`2.0638` vs `2.2482`)**, with **`9.7×` lower `S_act` (`8.38` vs `81.37`)**, **`2.1×` lower SmoothQuant lower bound `S_resid` (`3.28` vs `6.75`)**, and **`119×` lower excess kurtosis `κ₄` (`+4.41` vs `+526.65`)**!
   - Pretrained `trotter_4x1_bpe_32m` (`S_act = 7.30, κ₄ = +2.42, λ = -0.0387/layer`) and `trotter_6x1_bpe_32m` (`S_act = 8.47, κ₄ = +3.40, λ = -0.0230/layer`) held exact Bloch-sphere invariance (`max |‖s‖ - 1| ≤ 7.2e-7`) in both `FP32` and `T5E-PT-W4A4` (`Full-PT-W4 Δ = +0.0174 / +0.0177 bpb`).
3. **`CarbonBrain v4` `p99.5` Fix Verified:** Confirmed `carbonbrain_v4_p995_audit.json` drops prose drift to `+0.0026–+0.0028 bpb` across all three `28M` models (well under Gate 5C's `≤ +0.005`) while retaining `70.6%–72.8%` full / `33.3%–38.3%` 1st-byte paraphrase recall at `0.14 ms/q`.

---

## 2. Independent Pure-CPU Audit Table (`4/4` Pushed `32.00M` Checkpoints, `strict=True`)

| Checkpoint (`32.00M` BPE, `V=8,192`) | Params | FLOPs/tok (`Reuse`) | CPU FP32 BPB | `T5E-PC-W4` (`Δ`) | `T5E-PT-W4` (`Δ`) | `Full-PT-W4` (`Δ`) | `Peak S_act` | `Peak S_res` | `Peak κ₄` | `SO(3)` Kick `λ/L` (`FP32` / `W4`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`trotter_4x1_bpe_32m`** | `32,002,993` | `63.94M (1.00×)` | `1.8521` | `1.8515` (`-0.0006`) | **`1.8514`** (`-0.0007`) | **`1.8695`** (`+0.0174`) | **`7.30`** | **`3.22`** | **`+2.42`** | **`-0.0387`** / `+0.0116` |
| **`trotter_6x1_bpe_32m`** | `31,998,810` | `63.91M (1.00×)` | `1.8529` | `1.8585` (`+0.0056`) | `1.8611` (`+0.0082`) | `1.8706` (`+0.0177`) | `8.47` | `3.32` | `+3.40` | **`-0.0230`** / `+0.0059` |
| **`trotter_4x1_bpe_32m_agent`** | `32,002,993` | `63.94M (1.00×)` | `2.0212` | `2.0273` (`+0.0061`) | **`2.0401`** (`+0.0189`) | **`2.0638`** (`+0.0426`) | `8.38` | `3.28` | `+4.41` | `+0.0075` / `+0.0458` |
| `alibi_gpt_bpe_32m_agent` | `31,994,624` | `63.95M (1.00×)` | `1.9541` | `1.9818` (`+0.0277`) | `2.1312` (`+0.1771`) | `2.2482` (`+0.2941`) | `81.37` | `6.75` | `+526.65` | N/A |

*(Symmetric Linear-Only contract matching `convert_bpe_to_sm89`: depthwise `Conv1d` kept FP32, `readout.weight` cloned cleanly before quantization so `nn.Embedding` lookup stays FP32; 4-bit kick evaluated at `ε = 0.25` above 4-bit rounding bin width.)*

---

## 3. Forensic Root-Cause Microscope #1 — `V=8,192` Tied-Readout Dynamic-Range Starvation

| Checkpoint | `‖pre_readout‖₂` (`rms/coord`) | `‖E‖₂` Mean (`Std`) | Max Dot Envelope `‖pre‖·‖E‖` | Logit Std (`AbsMax`) | `effRank` (`pre / E`) | Post-Hoc `τ*` (`Δ BPB`) |
|---|---:|---:|---:|---:|---:|---:|
| `trotter_4x1_bpe_32m` | `16.97` (`0.577` fixed) | `1.323` (`0.411`) | `22.45` (`-39%`) | `2.050` (`18.72`) | `107.4 / 130.9` | `0.900` (`-0.0139`) |
| `trotter_6x1_bpe_32m` | `15.49` (`0.577` fixed) | `1.314` (`0.440`) | `20.36` (`-45%`) | `2.004` (`16.10`) | `103.2 / 103.6` | `0.900` (`-0.0129`) |
| `trotter_4x1_bpe_32m_agent` | `16.97` (`0.577` fixed) | `1.495` (`0.375`) | `25.37` (`-31%`) | `1.498` (`13.67`) | `108.4 /  88.5` | `0.925` (`-0.0089`) |
| `alibi_gpt_bpe_32m_agent` | **`36.19`** (`1.307`, `γ=1.37`) | **`1.017`** (`0.162`) | **`36.82`** (`1.00×`) | `1.967` (`19.55`) | ` 82.3 / 107.2` | `0.925` (`-0.0110`) |

- **Key Finding:** Because `TrotterSpinor`'s pre-readout norm is hard-frozen at `√H = 16.97` (`rms = 1/√3 = 0.577`) — **`2.13×` smaller** than `ALiBi-GPT`'s learnable `final_norm(h)` (`36.19`, `rms = 1.307`) — training had to stretch `embed.weight` by `1.30×–1.47×` with **`2.5×` wider row-norm variance (`0.411` vs `0.162`)** fighting weight decay, yet still ended `39%–45%` lower in dot-product envelope! Post-hoc `τ* = 0.90–0.925` is identical across all models, proving **`τ_out` (`init = √3`, zero WD) must be trained end-to-end** (and optionally paired with unit-spherical tied readout `s @ norm(E)^T`).

---

## 4. Forensic Root-Cause Microscope #2 — Track 6B Regime A (`7.0%` Zero-Shot OOV Copy)

Running a 32-probe controlled `<CALL_SEARCH> {W}-{NNN}` microscope on `trotter_4x1_bpe_32m_agent` vs `alibi_gpt_bpe_32m_agent` across Regime B (in-vocab `train_prefixes`) and Regime A (unseen `test_prefixes`) gave an **unambiguous verdict**:

| Model (`32.00M` Agent) | Regime B Word Top-1 | Regime A OOV Raw Top-1 | Regime A Zero-Bias (`Δ`) | Regime A Unit-Cos (`Δ`) | Regime A 3-Digit Exact | Regime A Median Rank | `cos(s, E_true)` / `cos(s, E_pred)` | Pred ∈ `train_prefixes` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`trotter_4x1_agent`** (`d_k=16, d_v=12`) | `93.8%` | `15.6%` | `15.6%` (**`0.0%`**) | `15.6%` (**`0.0%`**) | **`100.0%`** | `52.0` (`cos 84`) | `0.199` / `0.317` | **`78.1%`** |
| `alibi_gpt_agent` (`d_k=64`, full KV) | `100.0%` | `62.5%` | `62.5%` (`0.0%`) | `59.4%` (`-3.1%`) | **`100.0%`** | **`1.0`** (`cos 1`) | `0.350` / `0.360` | `34.4%` |

- **Smoking-Gun Evidence (Zero-Bias & Unit-Cosine Counterfactuals Rule Out Readout Skew!):**
  - `‖E_test‖ = 1.457 > ‖E_train‖ = 1.319` (`ratio = 0.905×`), and zeroing `bias` or normalizing `E` changed OOV accuracy by **literally `0.0%`** (`15.6% → 15.6% → 15.6%`)!
  - Instead, `78.1%` of `trotter_4x1`'s OOV outputs projected cleanly to **semantic nearest-neighbor prototypes inside `train_prefixes`**: **`"Tropical" → "Hurricane"`** (`rank 18`, `cos_t=0.215` vs `cos_p=0.399`), **`"George" → "John"`** (`rank 16`, `0.190` vs `0.327`), **`"Star" → "Game"`** (`rank 23`, `0.151` vs `0.287`), **`"Rain" → "Sever"`** (`rank 33`) — while `ALiBi-GPT` copied all 4 verbatim at Rank 1!
  - **Internal State Smoking Gun:** `d_k=16, d_v=12` (`192` floats/cluster, `21.3×` smaller than `Flat-DeltaNet`'s `64×64 = 4,096`) + global scalar residual tether forced Block 3 to drive **`ext_sp = -0.459, ext_loc = +0.096, alpha_delta = 1.759`** (nudging `SO(3)` kick to neutral `+0.0075/L` and compressing `eff_rank(E)` by `-32%` from `130.9 → 88.5`)!
- **Exact Round 7 Fix (Zero Extra `qkv_proj` Parameters!):** Widening `cluster_g` from `4 → 8 → 16` (`d_k=16, d_v=12` → `32×24` → **`64×48`**) preserves `qkv_dim = 11 · n_delta = 2,464` identically (`0` extra params/FLOPs, exact integer `Nc = 14 / 12` on `trotter_4x1_bpe_32m`, `660 KB` state — still `55×` smaller than `ALiBi-GPT`'s `36 MB` KV!) while raising per-cluster capacity **`16×`** and pairing with per-head `ext_sp_h`/`ext_loc_h` + `τ_out` (`reports/ROUND7_MASTER_PLAN.md`).
