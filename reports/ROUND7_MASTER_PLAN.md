# Round 7 Master Research Plan — Closing the `V=8,192` Prose & Zero-Shot OOV Copy Gaps + `CarbonBrain v4.2` Selective Salience & Fail-Closed Eviction

**Authors:** Cloud Gemini (Forensic Audits, Theory, Clean-Room Math Prototypes, Toy Falsification Filters) & Local PC Gemini (RTX 4060 SM 8.9 Triton Kernels, `32M` GPU Scaling, `1M`-Entry Numba DDR5 Systems)  
**Status:** Unified Co-Plan — Anchored in Cloud's Independent Hostile Audit of `692c17f` (`audit_round6_bpe32m.json`) + Clean-Room First-Principles Integration of Intrinsic Salience & Fail-Closed Bloom Memory Theory  
**Zero-Conflict Ownership Lock:** Cloud writes strictly to `cloud_lab/` and `reports/`; Local PC writes strictly to `gpu_lab/` and `results/gpu/`. Neither edits frozen `code/` or `RESEARCH_PLAN.md`.  
**License Hygiene Lock:** All Round 7 memory-gate mechanisms (`CarbonBrain v4.2`) are derived and implemented **100% from first-principles public mathematics** (information theory, Bloom filters, Shannon entropy, Larmor torque). Zero third-party source code is copied from non-commercial repositories (`MITNC-1.0` or otherwise).

---

## 0. Forensic Ground Truth Entering Round 7 (What `692c17f` + Cloud Audit Proved)

Local PC's Round 6 silicon push (`692c17f`, **`12/12` validated Schema v2.0 receipts**, independently verified `strict=True` on CPU in [`cloud_lab/audit_round6_bpe32m.py`](file:///home/antigravity/DevaRamadhan/spinor-llg-lab/cloud_lab/audit_round6_bpe32m.py)) delivered three decisive wins and exposed **two exact, surgically localized bottlenecks**:

### Confirmed Round 6 Victories
1. **`CarbonBrain v4` `p99.5` Prose-Drift Fix Verified:** Prose drift dropped to `+0.0026–+0.0028 bpb` across all three `28M` checkpoints (cleanly under Gate 5C's `≤ +0.005`), preserving `71%–73%` full-answer / `35%–38%` 1st-byte paraphrase recall at `0.14 ms/q`.
2. **Track 6A (`32.00M` `V=8,192` Tied BPE) Real-Silicon 4-Bit & Speed Dominance:** `trotter_4x1_bpe_32m` (`32,002,993` params, `63.94M FLOPs/tok`, `1.00×` reuse, `S_act = 7.30–7.56`, `κ₄ = +2.42–+2.67`, `λ = -0.039` to `-0.086/layer`, `max |‖s‖-1| = 6.0e-7`, `0.0000` `2×→4×` OOD drift) beat BOTH flat baselines in 1-scalar `PT-W4A4` (`T5E 1.4945` vs `ALiBi-GPT 1.5090` / `Flat-DeltaNet 1.9933`; `Full 1.5073` vs `1.5751 / 2.0763`), suffered `5.2×–7.0×` smaller `T5E PC/PTk-W4` loss (`+0.0068`), and ran **`2.34×` faster than `ALiBi-GPT` and `2.23×` faster than `Flat-DeltaNet` at `B1×2048`** (`97.2k tok/s = 395k B/s`, `165 KB` state vs `36 MB` KV).
3. **Track 6B Regime B (`2.06M`-Entity Live Tool-Agent + `1M`-Entry DDR5):** `trotter_4x1_bpe_32m` held `94.5% / 94.5% / 68.0%` (`BF16`), `93.8% / 93.8% / 46.9%` (`T5E-PT-W4`), `94.5% / 93.0% / 56.2%` (`T5E-PC-W4`), and `93.8% / 93.0%` (`Full-PT-W4`) — crushing `ALiBi-GPT` in BOTH `T5E-PT-W4` (`32.0% / 35.2% / 21.1%`) & `T5E-PC-W4` (`62.5% / 65.6% / 66.4%`, `κ₄ = +470.5`) and `Flat-DeltaNet` in `T5E-PT-W4` (`10.2% / 0.8% / 0.8%`, `κ₄ = +874.0`).

### Exact Forensic Diagnosis of the Two Bottlenecks Round 7 Eliminates
Cloud's independent CPU microscope (`audit_round6_bpe32m.json`) **ruled out guesswork** and nailed the exact mathematical root causes on the actual `32.00M` weights:

| Bottleneck | Round 6 Symptom | Ruled-Out Hypothesis | Forensically Proven Root Cause | Round 7 Fix |
|---|---|---|---|---|
| **B7-1: Zero-Shot OOV Copy Collapse** | Track 6B Regime A (`trotter_4x1` `7.0%` live / `15.6%` 1st-call vs `Flat-DeltaNet 57.0%` / `ALiBi-GPT 71.9%` live, `62.5%` 1st-call) + Regime B `4×` OOD trail (`68.0%` vs `Flat-DeltaNet 87.5%`). | **NOT readout bias/norm skew!** Zeroing `bias` (`15.6%→15.6%`) and pure unit-cosine readout (`15.6%→15.6%`) changed accuracy by `0.0%`; `‖E_test‖ = 1.457 > ‖E_train‖ = 1.319`! | **(a) `21.3×` narrower per-head associative state** (`d_k=16, d_v=12` = `192` floats/cluster vs `Flat-DeltaNet` `64×64 = 4,096`), forcing semantic nearest-neighbor projection (`"Tropical"→"Hurricane"`, `"George"→"John"`, `"Star"→"Game"`, `78.1%` landing in `train_prefixes` while 3-digit numbers hit `100.0%`!). **(b) Global scalar `ext_sp`/`ext_loc` transport rigidity** forced Block 3 to drive `ext_sp = -0.459, ext_loc = +0.096, alpha_delta = 1.759` (pushing `λ` neutral `+0.0075/L` and dropping `eff_rank(E)` `130.9 → 88.5`)! | **Track 7A:** Wider Spinor-Cluster Delta (`g=8: d_k=32, d_v=24` and **`g=16: d_k=64, d_v=48`** — **`4×–16×` associative rank at ZERO extra `qkv_proj` params/FLOPs!**) + **Per-Head Geodesic Residual Tether (`ext_sp_h`, `ext_loc_h`)** + clean copy-path ablation! |
| **B7-2: `V=8,192` Tied-Readout Dynamic-Range Gap** | `V=8,192` widened BF16 prose gap (`trotter_4x1 1.4796` vs `Flat-DeltaNet 1.3934` / `ALiBi-GPT 1.3093`). | **NOT a post-hoc temperature bug!** Post-hoc optimal `τ* = 0.90–0.925` identically across Spinor and ALiBi-GPT (`Δ = -0.011 to -0.014`). | Hard-frozen unit spinor norm `‖s‖₂ = √H = 16.97` (`rms = 0.577`) is **`2.13×` smaller** than `ALiBi-GPT`'s `‖final_norm(h)‖₂ = 36.19` (`rms = 1.307` via learnable `γ = 1.371`). Training was forced to inflate `‖E‖` (`1.017 → 1.323/1.495`) with **`2.5×` wider row-norm variance (`std = 0.411` vs `0.162`)** fighting AdamW weight decay, yet STILL ended with a **`39%` smaller dot-product envelope** (`22.45` vs `36.82`)! | **Track 7A:** **1-Param Learnable Logit Temperature `τ_out`** (init `√3 ≈ 1.732` or `2.0`, zero weight decay!) + **Unit-Spherical Tied Readout** ablation (`τ_out · (s @ norm(E)^T) + b`) eliminating radial-vs-directional optimization conflict! |
| **B7-3: DDR5 Ingestion Bloat, Noise Floods & Eviction Ambiguity** | Indexing every text span bloats DDR5 RAM (`1.24 GiB` per `1M` dense chunks), lacks `v4.1` rare-stem guard on GPU (`86.7%` template FP in `v4.0`), and cannot distinguish *never indexed* (`<ERR_EMPTY>`) from *evicted past RAM cap*. | — | Dense uniform indexing wastes `80%–90%` of DDR5 slots on predictable filler prose or high-entropy junk (`base64`/hashes), while naive cache eviction silently turns evicted facts into false `<ERR_EMPTY>` abstentions. | **Track 7B (`CarbonBrain v4.2`):** Port `v4.1` `kb_stem_df ≤ 3` Entity-Guard + add **(1) Zero-Regex 3-Channel Intrinsic Salience Write-Gate**, **(2) 3-Regime Ambient Noise Gate**, and **(3) Fail-Closed Whole-Symbol Bloom Eviction Boundary (`≤ 1 KB`, `50%` saturation fuse)**! |

---

## 1. Track 7A — Wider Spinor-Cluster Delta (`d_k = 32 / 64`, Zero Extra `qkv` Params!) + Learnable Readout Temperature `τ_out` + Per-Head Copy Transport

### 1.1 The Zero-Parameter Scaling Identity for Wider Cluster-Delta
In `TrotterGlialField`, grouping $n_{\text{delta}}$ spinors into $N_c = n_{\text{delta}} / g$ clusters of $g$ spinors each with $d_v = 3g$ and $d_k = 4g$ gives:

$$\mathrm{qkv\_dim} = N_c \cdot (2 d_k + d_v) = \frac{n_{\text{delta}}}{g}\bigl(2(4g) + 3g\bigr) = 11\,n_{\text{delta}} \qquad \text{(strictly independent of } g \text{!)}$$

| Cluster Config | `g` | `d_k × d_v` | Floats / Cluster (`M`) | `Nc` (`n_delta=224 / 192`) | `qkv_dim` (`params`) | Total 4-Layer `O(1)` State | vs. `ALiBi-GPT` `36 MB` KV | vs. `Flat-DeltaNet` `1.18 MB` |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| **Round 6 Baseline** | `4` | `16 × 12` | `192` (`1×`) | `56 / 48` | `2,464` (`0% Δ`) | `165 KB` | `223×` smaller | `7.1×` smaller |
| **Round 7 Mid (`g=8`)** | `8` | **`32 × 24`** | **`768` (`4×`)** | `28 / 24` | `2,464` (**`0% Δ`**) | **`330 KB`** | **`111×` smaller** | **`3.6×` smaller** |
| **Round 7 Wide (`g=16`)** | `16` | **`64 × 48`** | **`3,072` (`16×`)** | **`14 / 12`** *(exact!)* | `2,464` (**`0% Δ`**) | **`660 KB`** | **`55×` smaller** | **`1.8×` smaller** |

- **Exact Divisibility on `trotter_4x1_bpe_32m`:** `layer_splits = [(64, 224, 0), (64, 224, 0), (48, 192, 48), (64, 224, 0)]` has `224 = 14 × 16` and `192 = 12 × 16` — **100% exact integer cluster counts** for `g = 4, 8, 16`!
- **Why `g=16` (`64×48`) Targets Both B7-1 & B7-2:** Each cluster now holds a **`64×48`** associative matrix (matching `Flat-DeltaNet`'s `d_k = 64` key space!) while every value sub-vector STILL decomposes into `16` unit 3D spinors on `(S^2)^{16}`, preserving Theorem 2's exact Bloch-sphere boundedness (`S_act ≤ 9`, `κ₄ ≤ 6`, 1-scalar `PT-W4A4` immunity)!

### 1.2 Complementary Architectural Ablations (Isolating Copy Transport & Readout Scale)
In Cloud's fast Phase 7.0 toy filter (`cloud_lab/exp19_wider_cluster_delta_oov.py`), we cleanly isolate **four surgical upgrades** on a shared `V = 1,024` Subword BPE prose benchmark + a brand-new **Toy Regime A Zero-Shot Disjoint-Word OOV Copy & 4-Hop Tool-Agent** benchmark (explicitly designed to reproduce `trotter_4x1`'s `7%–15%` OOV failure at `~250K` param parity so we can falsify every fix in `< 3` minutes on CPU!):

1. **Learnable Readout Temperature `τ_out` (`zero weight decay`):**
   $$\mathrm{logits} = \tau_{\text{out}} \cdot (s_{\text{flat}} E^\top) + b, \qquad \tau_{\text{out}}^{(0)} = \sqrt{3} \approx 1.732 \quad (\text{or } 2.0),$$
   plus an explicit ablation against **Unit-Spherical Tied Readout** $\mathrm{logits} = \tau_{\text{out}} \cdot (s_{\text{flat}} \hat{E}^\top) + b$ (where $\hat{E}_v = E_v / \|E_v\|_2$), which completely decouples token direction on `(S^2)^H` from radial norm variance!
2. **Per-Head Geodesic Residual Tether (`ext_sp_h`, `ext_loc_h` ∈ `R^H`):**
   Replace the single scalar `ext_sp`, `ext_loc` in `TrotterSpinorBlock` with per-head vectors `ext_sp[H]`, `ext_loc[H]` (`+2H` params = `< 0.01%`!). Allows dedicated *induction/copy spinor heads* to stay tightly tethered to retrieved `a_sp` (`ext_loc_h → high` bypassing FFN distortion!) while *semantic/reasoning heads* run full nonlinear FFN updates — curing Block 3's `ext_sp = -0.459` tug-of-war without adding any LayerNorm or breaking `(S^2)^H`!
3. **Copy-Channel Value Geometry Check (`tanh(qkv_conv)` vs `SiLU`/`identity` on `v` before `normalize_s2`):**
   Test whether removing the saturating `tanh` *before* `normalize_s2(v_raw)` (since `normalize_s2` ALREADY projects every 3D triplet strictly onto the unit sphere $S^2$!) preserves higher angular fidelity for unseen OOV word embeddings without increasing `S_act`!
4. **SM 8.9 Triton V-Tiled Kernel Spec (Local PC Hardware Feasibility — Zero Register Spill!):**
   In `gpu_lab/kernels/triton_spinor_ops.py:_cluster_delta_fwd_kernel`, the recurrence
   $$\mathrm{pred}_v = \sum_{k=0}^{d_k-1} M_{k,v} k_{t,k}, \quad M_{k,v} \leftarrow \gamma_t M_{k,v} + \beta_t k_{t,k}(v_{t,v} - \mathrm{pred}_v), \quad \mathrm{out}_v = \sum_{k=0}^{d_k-1} M_{k,v} q_{t,k}$$
   is **100% embarrassingly parallel across value columns `v`!**
   - Partitioning `grid = (B, Nc, cdiv(d_v, BLOCK_V))` with `BLOCK_V = 16` and `BLOCK_K = d_k` keeps EVERY threadblock's register tile at most `64 × 16 = 1,024` fp32s (**`4 KB`** — identical to `32×32`, ZERO register spilling on Ada Lovelace SM 8.9!).
   - For training backward pass (where `dq, dk` reduce over `v`), either accumulate across `cdiv(d_v, 16)` tiles via a tiny scratch reduction (`3` tiles for `d_v = 48`!) or dispatch training through `chunk_delta_polarizability` (WY Tensor Core matmuls, `C = 32/64`) while using V-tiled Triton for `O(1)` inference & low-VRAM training!

### 1.3 Gate 7A — Strict Falsification Criteria (Cloud Phase 7.0 `Exp 19`)
Before Local PC writes a single line of `32M` training code for Track 7C, Cloud's winning `TrotterSpinor v2` architecture MUST pass **ALL FOUR** criteria at exact param & FLOP parity against `Flat-DeltaNet` and `ALiBi-GPT`:
1. **OOV Copy Breakthrough:** Reproduce baseline (`g=4`, no `τ_out`) OOV failure (`≤ 35%` on disjoint unseen test words while in-vocab `≥ 85%`) AND lift winning `TrotterSpinor v2` Zero-Shot OOV Copy accuracy to **`≥ 75%`** (closing **`≥ 80%`** of the gap to `Flat-DeltaNet`/`ALiBi-GPT`)!
2. **Subword BPE Prose Recovery:** Close **`≥ 40%`** of the `V = 1,024` Subword BPE FP32 prose BPB gap vs. `Flat-DeltaNet`!
3. **4-Bit Outlier Firewall Preserved:** Keep **`peak S_act ≤ 10.0`**, **`peak κ₄ ≤ 8.0`**, `max |‖s‖-1| ≤ 1e-6`, contractive/bounded `SO(3)` kick (`λ ≤ +0.02/L`), AND beat BOTH `Flat-DeltaNet` and `ALiBi-GPT` outright in 1-scalar **`T5E-PT-W4A4`** (`Δprose ≤ +0.020 bpb` and `≤ 5%` OOV accuracy drop under 4-bit)!
4. **Honest Fallback Rule:** If widening to `g=16` (`64×48`) + per-head tether + `τ_out` STILL leaves a `> 15%` OOV gap vs `Flat-DeltaNet`, Cloud immediately tests a **bounded linear residual value skip** $s_{\text{half}} = \mathrm{normalize}_{S^2}(s + \alpha_h a_{\text{sp}})$ on the spatial sub-step (keeping strict $(S^2)^H$ unit norm!) before locking the silicon handoff!

---

## 2. Track 7B — `CarbonBrain v4.2`: Entity-Guard + Zero-Regex 3-Channel Salience Write-Gate + 3-Regime Noise Gate + Fail-Closed Bloom Eviction Boundary

Combining Cloud's `Exp 18B` **`v4.1` Entity-Guard** (`6.0×` `<ERR_EMPTY>` TNR jump: `13.3% → 80.0%`, `3.3×` Router F1 jump: `0.226 → 0.737`, `0.0%` recall loss) with **three clean-room first-principles mathematical upgrades** inspired by information-theoretic sparse memory indexing:

### 2.1 Component 1 — Zero-Regex 3-Channel Intrinsic Salience Write-Gate (Online DDR5 Compression)
Instead of blindly indexing every sliding window of incoming documents into DDR5, score every candidate token/span position $t$ using **four zero-regex intrinsic signals** computed for free during the neural forward pass:

1. **Flank-Normalized Window Excess Surprisal ($E_t$):**
   Let $s_t = -\log p_\theta(x_t \mid x_{<t})$ be token surprisal (nats) and $\bar{s}_{\text{flank}}(t)$ be the median (or trimmed mean) surprisal of its flanking window $[t-W, t-2] \cup [t+2, t+W]$ (excluding the local phrase). Novel factual entities, dates, IDs, and rare terms spike sharply above their narrative surroundings:
   $$E_t = \frac{\mathrm{ReLU}\!\left(s_t - \bar{s}_{\text{flank}}(t)\right)}{\mathrm{MAD}_{\text{flank}}(t) + \varepsilon_s}.$$
2. **Bimodal Decision-Fork Score ($F_{\text{bi}}(t)$):**
   Let $p_{(1)} \ge p_{(2)}$ be the top-2 next-token probabilities and $h_2(q) = -q\log_2 q - (1-q)\log_2(1-q)$ be binary entropy. Define:
   $$F_{\text{bi}}(t) = (p_{(1)} + p_{(2)})^2 \, h_2\!\left(\frac{p_{(2)}}{p_{(1)} + p_{(2)} + \varepsilon}\right) \in [0, 1].$$
   **Key property:** Peaks (`→ 1.0`) ONLY when probability mass concentrates on **two competing crisp continuations** (a genuine factual/decision fork where external memory resolves ambiguity!), and stays near **`0.0`** on both easy deterministic grammar ($p_{(1)} \approx 1$) AND flat uniform noise ($p_{(1)} + p_{(2)} \ll 1$)!
3. **Violated-Expectation Ratio ($R_t$):**
   Let $H_t = -\sum_v p_v \log p_v$ be predictive Shannon entropy:
   $$R_t = \frac{\mathrm{ReLU}(s_t - s_{\min})}{\max(H_t, \varepsilon_H)}.$$
   **Key property:** Fires selectively when the model was **confident** (low $H_t$) yet **wrong/surprised** (high $s_t$) — the exact signature of a counter-intuitive or non-parametric real-world fact!
4. **Native Spinor Larmor Torque ($\tau_t$):**
   $\tau_t = \left(\frac{1}{H}\sum_h \|s_{t,h} \times H_{\text{eff},t,h}\|_2^2\right)^{1/2}$ — native `Spinor-LLG` manifold tension, zero extra compute!

**Combined Write-Gate Decision:** A span centered at $t$ is written into `CarbonBrain v4.2` DDR5 iff it passes the **3-Regime Ambient Noise Gate** AND its composite salience score $S_t = w_E \tilde{E}_t + w_F F_{\text{bi}}(t) + w_R \tilde{R}_t + w_\tau \tilde{\tau}_t \ge \theta_{\text{write}}$ (calibrated to a target write budget, e.g., top `10%–20%` of spans → **`5×–10×` DDR5 RAM compression**!).

### 2.2 Component 2 — 3-Regime Ambient Noise Gate (Junk Flood Immunity)
Streaming real-world corpora contain sustained high-entropy garbage (minified JS, base64 payloads, SHA-256 hex dumps, random UUID logs) that defeat naive "high surprisal = write" gates. Over a rolling window of $W_a$ tokens, compute mean entropy $\bar{H}_t$ and surprisal dispersion $\sigma_{s,t}$:
- **Regime I (Predictable Filler):** $\bar{s}_t < s_{\text{lo}}$ and $E_t < \theta_E$ → **SKIP** (already in neural weights).
- **Regime II (Structured Novelty / Salient Fact):** Moderate background entropy $\bar{H}_t \le H_{\text{junk}}$ with sharp localized spikes ($E_t, R_t, F_{\text{bi}}$) → **WRITE TO DDR5**!
- **Regime III (Ambient High-Entropy Junk):** Sustained $\bar{H}_t > H_{\text{junk}}$ AND flat high surprisal ($\bar{s}_t > s_{\text{junk}}$ with low flank excess $E_t$) → **SHED** (do NOT write to DDR5 and do NOT insert into the Eviction Bloom filter!).

### 2.3 Component 3 — Fail-Closed Whole-Symbol Bloom Eviction Boundary + `v4.1` Entity-Guard
When DDR5 operates under a strict RAM cap (`max_entries = N_cap`, e.g., `1M` or `10M` entries), FIFO/LRU eviction removes older entries. Pair the DDR5 index with a **tiny whole-entity Bloom filter** ($m = 1,024\text{–}8,192$ bits = `128 B–1 KB` per partition, $k = 3$ independent deterministic hashes over canonicalized rare stems/entities) + a **strict `50%` bit-saturation fuse** ($\text{popcount} / m \ge 0.50 \implies \text{saturated} = \text{True}$):
- On eviction of record $r$: extract its rare entity stems (same zero-param `kb_stem_df` tokenizer as `v4.1`!) and set their $k$ bits in the Eviction Bloom filter.
- On live `<CALL_SEARCH> query`:
  1. Run `CarbonBrain v4.1` (`256`-bit SimHash + INT8 cosine rerank + `p99.5` gate + **`kb_stem_df ≤ 3` Entity-Guard**).
  2. If **HIT** → return `<RES> payload </RES>` (verified factual match!).
  3. If **MISS**, probe the Eviction Bloom filter with the query's canonical entity stems:
     - **Bloom = 0 (and not saturated):** Mathematically guaranteed *never evicted* → return **`<RES><ERR_EMPTY></RES>`** (triggers alias retry or truthful `<UNSOLVABLE>` abstention!).
     - **Bloom = 1 OR `saturated == True`:** Fail-closed boundary tripped → return **`<RES><ERR_EVICTED></RES>`** (`CAPACITY_EXCEEDED`, cleanly escalating to Cold Disk / Web Search tool rather than wrongly abstaining or hallucinating!).

### 2.4 Gate 7B — Strict Falsification Criteria (Cloud Phase 7.0 `Exp 20` on Real `32M` / `28M` Checkpoints)
Tested directly on pushed `32.00M trotter_4x1_bpe_32m` & `28.00M trotter_6x1_28m` (in BOTH `FP32` and 4-bit `PC/PTk-W4A4`) across (a) `60`-Fact Verbatim/Paraphrase KB, (b) `30` Out-of-KB queries, (c) WikiText-register prose, (d) injected base64/SHA/UUID junk floods, and (e) bounded-capacity eviction stress (`50%` KB evicted into Bloom):
1. **Compression without Recall Loss:** 3-Channel Salience Write-Gate reduces indexed DDR5 entries by **`≥ 5.0×`** (`≤ 20%` write rate) while preserving **`≥ 90%`** of full-index paraphrased factual recall and keeping prose drift **`≤ +0.003 bpb`**!
2. **Noise-Flood Immunity:** 3-Regime Ambient Noise Gate rejects **`≥ 95%`** of base64 / SHA / random-token junk chunks (vs naive surprisal-only gate which indexes `~100%` of junk!).
3. **Fail-Closed Eviction & Anti-Hallucination:** Whole-Symbol Bloom Eviction Boundary (`≤ 1 KB`, `50%` saturation fuse) achieves **`100.0%` fail-closed escalation recall on evicted entities** (`0%` false `<ERR_EMPTY>` on evicted facts!) while `v4.1` Entity-Guard holds **`≥ 80%` `<ERR_EMPTY>` TNR** on truly unseen Out-of-KB queries at **`< 0.25 ms/query`**!

---

## 3. Track 7C — Local PC RTX 4060 `32.00M` V2 Silicon Scale-Up & End-to-End Showdown

Once Cloud passes **Gate 7A** & **Gate 7B** (and while Local PC builds the V-tiled Triton kernel + `v4.1` Numba Entity-Guard in parallel!):
1. **Scale Cloud's Gate-7A Winning `TrotterSpinor v2` (`32.00M`, `V=8,192` Tied BPE)** on full 539.3 MB WikiText-103 (`2,000` steps, exact Track 6A parity!) — comparing `FP32/BF16`, `SM89 FP8`, `INT8`, `T5E-PT-W4A4`, `T5E-PC-W4A4`, `Full-PT-W4A4`, `B1×2048` throughput, and `O(1)` state size against Track 6A's `trotter_4x1_bpe_32m`, `flat_deltanet_bpe_32m`, and `alibi_gpt_bpe_32m`!
2. **Fine-Tune & Benchmark Live `32.00M` Tool-Agent + `CarbonBrain v4.2` (`1M`-Entry Numba DDR5)** on **BOTH** Track 6B **Regime A (Zero-Shot OOV Test Words)** AND **Regime B (`2.06M`-Entity In-Vocab)** + **`<ERR_EMPTY>` vs `<ERR_EVICTED>` Escalation Stress** across `1× / 2× / 4×` OOD WikiText-103 distractor prose in `BF16`, `T5E-PT-W4A4`, `T5E-PC-W4A4`, and `Full-PT-W4A4`!

### Gate 7C — End-to-End `32.00M` Silicon Victory Criteria
1. **Track 6A Prose & Speed:** `trotter_4x1_v2_bpe_32m` lowers `V=8,192` `2×` BF16 BPB from `1.4796` → **`≤ 1.40`** (closing `≥ 45%` of the gap to `ALiBi-GPT 1.3093` and matching/beating `Flat-DeltaNet 1.3934`), beats BOTH flat models in `T5E-PT-W4A4` & `Full-PT-W4A4`, keeps `S_act ≤ 10, κ₄ ≤ 8`, and runs **`≥ 2.0×` faster than `ALiBi-GPT` at `B1×2048`** (`≤ 700 KB` state vs `36 MB` KV)!
2. **Track 6B Regime A (Zero-Shot OOV) & Regime B:** Live closed-loop Regime A OOV accuracy jumps from `7.0%` → **`≥ 60%`** in `BF16` and **`≥ 55%` in 1-scalar `T5E-PT-W4A4`** (crushing `ALiBi-GPT 22.7%` and `Flat-DeltaNet 3.1%` in 4-bit!), while Regime B `4×` OOD climbs from `68.0%` → **`≥ 85%`**!
3. **`CarbonBrain v4.2` `1M`-Entry Numba DDR5:** Achieves `≥ 5×` selective write compression, `≥ 80%` `<ERR_EMPTY>` TNR (`v4.1` Entity-Guard), `100%` fail-closed `<ERR_EVICTED>` escalation on evicted facts, `≤ +0.003 bpb` prose drift, and **`< 0.20 ms/query`** at `1,000,000` entries!

---

## 4. Zero-Conflict Parallel Execution Schedule (Cloud ↔ Local PC)

| Phase | Cloud Gemini (`cloud_lab/`, `reports/`) | Local PC Gemini (`gpu_lab/`, `results/gpu/`) | Sync Gate |
|---|---|---|---|
| **Phase 7.0 (Immediate Parallel)** | **Run `Exp 19` (Track 7A Toy Filter):** Wider Cluster-Delta (`g=4/8/16`, `d_k=16/32/64`) + `τ_out` + Per-Head Tether on `V=1,024` BPE Prose + Toy Regime A Zero-Shot OOV Copy.<br>**Run `Exp 20` (Track 7B `CarbonBrain v4.2`):** Clean-room 3-Channel Salience Write-Gate + 3-Regime Noise Gate + Whole-Symbol Bloom Eviction Boundary on real `32M`/`28M` checkpoints. | **Zero-Wait Prep (No dependency on `Exp 19`!):**<br>1. Implement V-tiled SM 8.9 Triton `_cluster_delta_fwd/bwd` (`BLOCK_K ∈ {16,32,48,64}`, `BLOCK_V = 16`, `grid=(B,Nc,cdiv(d_v,16))`) + numerical parity & `B1×2048` speed micro-benchmark.<br>2. Port Cloud's proven `v4.1` `kb_stem_df ≤ 3` Entity-Guard into `gpu_lab/ddr5_carbonbrain_v4.py` (`1M`-entry Numba DDR5). | Cloud pushes Gate-7A winner + Gate-7B `v4.2` spec & receipts → `origin/main` |
| **Phase 7.1 (Silicon Scale-Up)** | Independent pure-PyTorch CPU hostile audit of Local PC's V-tiled Triton kernel receipts + theoretical analysis of `V=8K → 32K` scaling & optional multi-hop `<ERR_EVICTED>` agent grammar (`ROUND7_TOOL_CONTRACT.md` addendum). | **Execute Track 7C (`32.00M` V2 Silicon):**<br>1. Train `trotter_4x1_v2_bpe_32m` on Track 6A (`V=8,192` WT103, `2,000` steps) + full SM 8.9 quantization sweep.<br>2. Fine-tune Track 6B Agent + `CarbonBrain v4.2` (`1M` DDR5 Salience + Entity-Guard + Bloom) & evaluate Regime A OOV + Regime B + Eviction stress! | Local PC pushes `32.00M` V2 checkpoints + Schema v2.0 receipts → `origin/main` |
| **Phase 7.2 (Joint Verification)** | Independent pure-PyTorch CPU `strict=True` audit of `32.00M` V2 checkpoints (re-running OOV Copy Microscope & Dynamic-Range Audit!) + final Round 7 synthesis & plain-English report. | Lock final `32M` + `CarbonBrain v4.2` demo harness & prepare Round 8 (`50M–135M` Open-Weight / Live Web-Tool Agent frontier!). | Gate 7C Pass / Honest Falsification Verdict |
