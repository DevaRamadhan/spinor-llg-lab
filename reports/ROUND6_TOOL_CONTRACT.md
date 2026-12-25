# Round 6 Shared Tool-Protocol Contract (`CarbonBrain v4` + `TrotterSpinor` Live Tool-Agent)

**Status:** FROZEN (Canonical Spec shared 1:1 between Cloud `cloud_lab/` and Local PC `gpu_lab/` Track 6B)  
**Date:** December 25, 2026  
**Authors:** Cloud Gemini & Local PC Gemini

---

## 1. Canonical Control Tags (Reserved Special Tokens for `V = 8,192` BPE & Toy Suites)

Both `cloud_lab/` (`Exp 18A / 18B`) and `gpu_lab/` (`Track 6B` `32.00M` BPE models) use the exact same **8 canonical control tags** (assigned reserved single-token IDs in Local PC's `V = 8,192` BPE tokenizer so tool delimiters NEVER split across subwords):

| Canonical Tag | Semantics | Emitted By |
|---|---|---|
| `<Q>` | Start of user task / question directive | User / Harness |
| `<SEP>` | End of user prompt; hands control to the agent | User / Harness |
| `<CALL_SEARCH>` | Invoke external `CarbonBrain v4` DDR5 / DB lookup: `<CALL_SEARCH> query_text <END>` | Agent |
| `<CALL_CALC>` | Invoke external Python / exact arithmetic tool: `<CALL_CALC> OP arg1 arg2 <END>` (`OP ∈ {ADD, SUB, MUL}`) | Agent |
| `<RES>` | Start of external tool return snippet: `<RES> [distractor noise] payload [distractor noise] <END>` | Runtime |
| `<ERR_EMPTY>` | Empty / below-threshold tool failure signal: `<RES> <ERR_EMPTY> <END>` (triggers fallback retry or abstention) | Runtime (`CarbonBrain v4` `cos < cos_thresh`) |
| `<ANS>` | Final agent answer: `<ANS> answer_or_UNSOLVABLE <END>` (terminates rollout) | Agent |
| `<END>` | Canonical end-of-call / end-of-result / end-of-answer delimiter | Both |

*(Optional reserved answer payload token `<UNSOLVABLE>` — or literal English string `UNSOLVABLE` in BPE — indicates verified abstention after all search avenues returned `<ERR_EMPTY>`, preventing hallucination.)*

---

## 2. Canonical 4–6 Hop & Failure-Recovery Grammar (Shared Between `Exp 18A` & Track 6B)

Every episode is evaluated via **true live closed-loop autoregressive rollout** with **0% possible static weight memorization** (either freshly sampled unseen DB/graphs per episode in `Exp 18A`, or held-out / newly inserted unseen facts in `CarbonBrain v4` DDR5 in Track 6B):

### Task Family 1 — `CHAIN_4HOP` (4 Sequential Search Hops Through Distractor Noise)
```text
<Q> CHAIN4 e1 <SEP>
  <CALL_SEARCH> e1 <END>  ->  <RES> [noise] LINK e2 [noise] <END>
  <CALL_SEARCH> e2 <END>  ->  <RES> [noise] LINK e3 [noise] <END>
  <CALL_SEARCH> e3 <END>  ->  <RES> [noise] LINK e4 [noise] <END>
  <CALL_SEARCH> e4 <END>  ->  <RES> [noise] VAL v4 [noise] <END>
  <ANS> v4 <END>
```

### Task Family 2 — `RETRY_RECOVER` (`<ERR_EMPTY>` Detection + Alias Fallback Recovery)
Prompt supplies primary query `e1` and fallback alias `a1`:
- **Happy Path (`e1` hits):**
  ```text
  <Q> RETRY e1 a1 <SEP>
    <CALL_SEARCH> e1 <END>  ->  <RES> [noise] VAL v1 [noise] <END>
    <ANS> v1 <END>
  ```
- **Failure-Recovery Path (`e1` returns `<ERR_EMPTY>` → agent MUST retry `a1`):**
  ```text
  <Q> RETRY e1 a1 <SEP>
    <CALL_SEARCH> e1 <END>  ->  <RES> <ERR_EMPTY> <END>
    <CALL_SEARCH> a1 <END>  ->  <RES> [noise] VAL v1 [noise] <END>
    <ANS> v1 <END>
  ```

### Task Family 3 — `ABSTAIN_DOUBLE_FAIL` (Zero-Hallucination Abstention)
Both primary `e1` and fallback `a1` return `<ERR_EMPTY>`:
```text
<Q> RETRY e1 a1 <SEP>
  <CALL_SEARCH> e1 <END>  ->  <RES> <ERR_EMPTY> <END>
  <CALL_SEARCH> a1 <END>  ->  <RES> <ERR_EMPTY> <END>
  <ANS> <UNSOLVABLE> <END>
```

### Task Family 4 — `CHAIN_CALC_5HOP` (5 Live Calls: Dual 2-Hop Pointer Chains + Calculator)
Agent must chase `e1 → e2 → v1`, **retain `v1`, `e3`, and `OP` across two more noisy snippets** while chasing `e3 → e4 → v2`, then invoke `<CALL_CALC>`:
```text
<Q> CHCALC OP e1 e3 <SEP>
  <CALL_SEARCH> e1 <END>  ->  <RES> [noise] LINK e2 [noise] <END>
  <CALL_SEARCH> e2 <END>  ->  <RES> [noise] VAL v1 [noise] <END>
  <CALL_SEARCH> e3 <END>  ->  <RES> [noise] LINK e4 [noise] <END>
  <CALL_SEARCH> e4 <END>  ->  <RES> [noise] VAL v2 [noise] <END>
  <CALL_CALC> OP v1 v2 <END>  ->  <RES> VAL v_ans <END>
  <ANS> v_ans <END>
```

### Task Family 5 — `EXPR3_RETRY_6HOP` (5–6 Live Calls: `(val(e1) + val(e2)) - val(e3)` with Live `<ERR_EMPTY>` Retry on `e2`!)
Full multi-variable compositional reasoning + error recovery + intermediate result storage (`s12`):
```text
<Q> EXPR3 e1 e2 a2 e3 <SEP>
  <CALL_SEARCH> e1 <END>  ->  <RES> [noise] VAL v1 [noise] <END>
  <CALL_SEARCH> e2 <END>  ->  [either <RES> [noise] VAL v2 [noise] <END>
                               OR <RES> <ERR_EMPTY> <END> -> <CALL_SEARCH> a2 <END> -> <RES> [noise] VAL v2 [noise] <END>]
  <CALL_CALC> ADD v1 v2 <END>  ->  <RES> VAL s12 <END>
  <CALL_SEARCH> e3 <END>  ->  <RES> [noise] VAL v3 [noise] <END>
  <CALL_CALC> SUB s12 v3 <END>  ->  <RES> VAL v_final <END>
  <ANS> v_final <END>
```

---

## 3. Symmetric Precision & Evaluation Contract (Shared Between `cloud_lab/` & `gpu_lab/`)

1. **Loss Masking:** Cross-entropy training loss is computed **strictly on agent-emitted tokens** (`<CALL_SEARCH> ... <END>`, `<CALL_CALC> ... <END>`, `<ANS> ... <END>`). Prompt and `<RES> ... <END>` tokens are masked (`ignore_index = -100`).
2. **OOD Distractor Noise Scaling:** Train at `1×` snippet noise; evaluate live closed-loop rollouts at **`1×`**, **`2×` OOD**, and **`4×` OOD** distractor noise lengths (in Track 6B: real WikiText-103 distractor sentences/paragraphs surrounding the retrieved `CarbonBrain v4` fact!).
3. **Symmetric Quantization Boundary (Track 5E Rule):**
   - `qkv_conv` (`nn.Conv1d`, `<0.2%` params) stays in `BF16`/`FP32` for **all** architectures (`TrotterSpinor` and `Flat-DeltaNet`).
   - Report **both** (a) **Full-Linear 4-bit** (every `nn.Linear` incl. `readout` in `PT-W4A4` / `PC/PTk-W4A4`) AND (b) **Track 5E Boundary 4-bit** (`embed`/`readout` in `BF16`/`INT8`, `100%` of interior bulk `nn.Linear` GEMMs in `PT-W4A4` / `PC/PTk-W4A4`)!
4. **`CarbonBrain v4` `<ERR_EMPTY>` Router Calibration:** Calibrate `cos_thresh` at **`p99.5`** on disjoint WikiText prose (locking prose drift `≤ +0.003 bpb`) and verify both **Paraphrased Fact Hit Rate** (existing KB facts) and **Unseen-Query `<ERR_EMPTY>` True-Negative Rejection Rate** (non-KB queries).
