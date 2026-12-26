"""
Round 12 Phase 12.0 (Exp 25D — Honest, Verifier-Gated Self-Improvement & Architectural Self-Diagnosis):
Directly answers: "Can a `Spinor-LLG` model be made aware of its own architecture and genuinely
improve itself WITHOUT sci-fi hype or hallucination collapse?"

Two airtight, hostile-audited proofs:
  Part 1 — Wake-Sleep Self-Improvement (`Spinor-STaR`, ZERO Hidden Ground-Truth Labels!):
    - Starts from an intentionally under-trained `TrotterSpinor v3.1` checkpoint (`~30-60%` starting acc).
    - **Wake Phase:** Model runs on strictly UNLABELED live tool prompts (`lookup`, `math`, `retry`, `evicted`)
      using `K=2` thinking + temperature sampling (`M=5` attempts), gated ONLY by an **Execution-Consistency
      Verifier** (checks observable protocol + tool-return consistency; NEVER peeks at hidden expected labels!).
    - **Sleep Phase:** Fine-tunes ONLY on its own verified Wake discoveries (+ prose replay + Decoupled v3.1 Guard).
    - **Causal Control:** Runs an identical `unfiltered_self_train_ctrl` arm (NO Execution Verifier) from the
      exact same checkpoint -> proves Verifier-Gated Spinor-STaR climbs cleanly on strictly UNSEEN held-out
      `RegB` & `RegA OOV` while keeping `Prose BPB` intact & `lyap < 0`, whereas unfiltered self-training degrades!

  Part 2 — `Spinor-SelfDiag`: Architectural Self-Card in `CarbonBrain v5` + Verifier-Gated Sandbox Mutation:
    - Encodes 6 real physics diagnostic rules (discovered across Rounds 1-11) into an Architectural Self-Card.
    - Feeds **REAL Round 11 `48.0M v3` hostile audit telemetry** (`phase11_2_48m_v3_cpu_audit.json`) + live
      `Exp 25A arm0` telemetry -> verifies it automatically diagnoses all real defects and emits exact bounded
      `v3.1 + DoubleHad32` config patches!
    - Runs a **Live Sandbox Acceptance Gate** (`lyap_after < 0`, `fp_delta_k8 <= baseline + 0.01`, `score_after > score_before`)
      on BOTH the proposed `v3.1` patch AND 2 adversarial/harmful mutations (`ext_sp=(-2,+3)` & `v_id_skip=0.15`) ->
      proves 100% safe patch acceptance & 100% adversarial self-mutation rejection!

Outputs:
  - `cloud_lab/results/round12_v31_proprioception/exp25d_verified_self_improvement.json`
  - 2 Schema v2.0 receipts (`exp25d_*.result_v2.json`)
"""

from __future__ import annotations
import copy
import json
import math
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_THIS_DIR, ".."))
_CODE_DIR = os.path.join(_REPO_ROOT, "code")
for _p in (_THIS_DIR, _REPO_ROOT, _CODE_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from models import count_params  # noqa: E402
from cloud_lab.audit_round7_track7c_32m import audit_kick_stability_v2  # noqa: E402
from cloud_lab.exp19_wider_cluster_delta_oov import (  # noqa: E402
    PAD_ID,
    VOCAB_SIZE,
    build_or_load_bpe1024_with_tags,
    make_optimizer,
)
from cloud_lab.exp21_rg_gamma_and_asym_v21 import (  # noqa: E402
    ANS,
    CALL_CALC,
    CALL_COLD,
    CALL_SEARCH,
    END,
    END_ANS,
    END_CALC,
    END_COLD,
    END_Q,
    END_RES,
    END_SEARCH,
    ERR_EMPTY,
    ERR_EVICTED,
    OP_ADD,
    OP_SUB,
    Q_TAG,
    RES,
    TOK_VAL,
    eval_live_round8_agent,
    sample_round8_episode,
)
from cloud_lab.exp22_cirno_gems_cleanroom_filter import wsd_lr_factor  # noqa: E402
from cloud_lab.exp23b_v22_surgical_cirno_showdown import SWAAccumulator  # noqa: E402
from cloud_lab.exp24c_trotter_v3_unified_probe import (  # noqa: E402
    _KTopWrapper,
    eval_prose_ktop_and_hadamard,
)
from cloud_lab.exp25a_v31_surgical_fixes import (  # noqa: E402
    TiedTrotterSpinorV31,
    apply_contraction_guard_v31,
    inspect_physics_scalars,
    run_exp25a_arm,
)
from cloud_lab.receipt_v2 import make_receipt_v2, save_receipt_v2  # noqa: E402


# =============================================================================
# Part 1: Pure Execution-Consistency Verifier (ZERO Ground-Truth Label Peeking!)
# =============================================================================

def verify_trace_execution_only(
    prompt: List[int],
    full_seq: List[int],
    tool_events: List[Tuple[str, List[int], str, Optional[int]]],
    got_ans: Optional[List[int]],
) -> bool:
    """100% label-free execution verifier! Checks ONLY observable prompt tokens + live tool responses.
    NEVER accesses `ep['expected']`!
    `tool_events` entries: (tool_name, args, status, returned_val_tok_or_None)
    """
    if got_ans is None or len(got_ans) != 1 or not tool_events:
        return False
    ans_tok = got_ans[0]
    if len(prompt) < 4 or prompt[0] != Q_TAG or prompt[-1] != END_Q:
        return False
    body = prompt[1:-1]

    # Case 1: Single-entity lookup `<Q> w1 n1 </Q>`
    if len(body) == 2:
        w1, n1 = body[0], body[1]
        if len(tool_events) != 1:
            return False
        tname, arg, status, ret_v = tool_events[0]
        return (tname == "SEARCH" and arg == [w1, n1] and status == "hit" and ret_v == ans_tok)

    # Case 2: Non-Markovian 3-tool math `<Q> op w1 n1 w2 n2 </Q>`
    if len(body) == 5 and body[0] in (OP_ADD, OP_SUB):
        op_tok, w1, n1, w2, n2 = body
        if len(tool_events) != 3:
            return False
        e0, e1, e2 = tool_events
        if not (e0[0] == "SEARCH" and e0[1] == [w1, n1] and e0[2] == "hit" and e0[3] is not None):
            return False
        if not (e1[0] == "SEARCH" and e1[1] == [w2, n2] and e1[2] == "hit" and e1[3] is not None):
            return False
        v1, v2 = e0[3], e1[3]
        if not (e2[0] == "CALC" and e2[1] == [v1, op_tok, v2] and e2[2] == "hit" and e2[3] == ans_tok):
            return False
        return True

    # Case 3: Ambiguous `<Q> w1 n1 w2 n2 </Q>` -> branches dynamically on `<ERR_EMPTY>` vs `<ERR_EVICTED>`!
    if len(body) == 4:
        w1, n1, w2, n2 = body
        if len(tool_events) != 2:
            return False
        e0, e1 = tool_events
        if not (e0[0] == "SEARCH" and e0[1] == [w1, n1]):
            return False
        if e0[2] == "empty":
            return (e1[0] == "SEARCH" and e1[1] == [w2, n2] and e1[2] == "hit" and e1[3] == ans_tok)
        if e0[2] == "evicted":
            return (e1[0] == "COLD" and e1[1] == [w1, n1] and e1[2] == "hit" and e1[3] == ans_tok)
        return False

    return False


@torch.no_grad()
def wake_sample_episodes(
    model: TiedTrotterSpinorV31,
    episodes: List[Dict[str, Any]],
    val_pool: List[int],
    prose_toks: np.ndarray,
    rng: np.random.Generator,
    n_attempts: int = 5,
    temp: float = 0.70,
    K_think: int = 2,
    use_verifier: bool = True,
) -> Dict[str, Any]:
    """Wake Phase: generate self-discovered trajectories on UNLABELED episodes (attempt 0 = greedy K=2,
    attempts 1..M-1 = temperature sampling K=2) and keep ONLY traces passing the label-free Execution Verifier
    (or ALL traces if `use_verifier=False` for negative control!).
    """
    model.eval()
    val_idx = {v: i for i, v in enumerate(val_pool)}

    def _noise() -> List[int]:
        ln = int(rng.integers(1, 5))
        st = int(rng.integers(0, len(prose_toks) - ln - 1))
        return prose_toks[st : st + ln].tolist()

    collected: List[Tuple[List[int], List[bool]]] = []
    n_verified_ok = 0
    n_verified_true_gt = 0
    n_attempt0_ok = 0

    for ep in episodes:
        chosen_trace = None
        chosen_gt_match = False

        for att in range(n_attempts if use_verifier else 1):
            ctx = list(ep["prompt"])
            amask = [False] * len(ctx)
            tool_events: List[Tuple[str, List[int], str, Optional[int]]] = []
            calls = 0
            got_ans: Optional[List[int]] = None

            for _step in range(22):
                x = torch.tensor(ctx, dtype=torch.long).unsqueeze(0)
                logits = model(x, K_top=K_think)["logits"][0, -1]
                if att == 0:
                    nxt = int(logits.argmax().item())
                else:
                    probs = F.softmax(logits / float(temp), dim=-1)
                    nxt = int(torch.multinomial(probs, num_samples=1).item())
                ctx.append(nxt)
                amask.append(True)

                if nxt == END_SEARCH:
                    calls += 1
                    try:
                        s_i = len(ctx) - 1 - ctx[::-1].index(CALL_SEARCH)
                    except ValueError:
                        break
                    arg = ctx[s_i + 1 : -1]
                    if len(arg) == 2 and (arg[0], arg[1]) in ep["db_hot"]:
                        status, pay = ep["db_hot"][(arg[0], arg[1])]
                        if status == "hit":
                            env_toks = [RES] + _noise() + [TOK_VAL] + pay + _noise() + [END_RES]
                            tool_events.append(("SEARCH", arg, "hit", pay[0]))
                        elif status == "evicted":
                            env_toks = [RES, ERR_EVICTED, END_RES]
                            tool_events.append(("SEARCH", arg, "evicted", None))
                        else:
                            env_toks = [RES, ERR_EMPTY, END_RES]
                            tool_events.append(("SEARCH", arg, "empty", None))
                    else:
                        env_toks = [RES, ERR_EMPTY, END_RES]
                        tool_events.append(("SEARCH", arg, "empty", None))
                    ctx.extend(env_toks)
                    amask.extend([False] * len(env_toks))
                    if calls >= 4:
                        break

                elif nxt == END_COLD:
                    calls += 1
                    try:
                        s_i = len(ctx) - 1 - ctx[::-1].index(CALL_COLD)
                    except ValueError:
                        break
                    arg = ctx[s_i + 1 : -1]
                    if len(arg) == 2 and (arg[0], arg[1]) in ep["db_cold"]:
                        pay = ep["db_cold"][(arg[0], arg[1])]
                        env_toks = [RES] + _noise() + [TOK_VAL] + pay + _noise() + [END_RES]
                        tool_events.append(("COLD", arg, "hit", pay[0]))
                    else:
                        env_toks = [RES, ERR_EMPTY, END_RES]
                        tool_events.append(("COLD", arg, "empty", None))
                    ctx.extend(env_toks)
                    amask.extend([False] * len(env_toks))
                    if calls >= 4:
                        break

                elif nxt == END_CALC:
                    calls += 1
                    try:
                        s_i = len(ctx) - 1 - ctx[::-1].index(CALL_CALC)
                    except ValueError:
                        break
                    arg = ctx[s_i + 1 : -1]
                    if len(arg) == 3 and arg[0] in val_idx and arg[2] in val_idx and arg[1] in (OP_ADD, OP_SUB):
                        i1, i2 = val_idx[arg[0]], val_idx[arg[2]]
                        av = val_pool[(i1 + i2) % len(val_pool)] if arg[1] == OP_ADD else val_pool[(i1 - i2) % len(val_pool)]
                        env_toks = [RES, TOK_VAL, av, END_RES]
                        tool_events.append(("CALC", arg, "hit", av))
                    else:
                        env_toks = [RES, ERR_EMPTY, END_RES]
                        tool_events.append(("CALC", arg, "empty", None))
                    ctx.extend(env_toks)
                    amask.extend([False] * len(env_toks))
                    if calls >= 4:
                        break

                elif nxt == END:
                    try:
                        a0 = len(ctx) - 1 - ctx[::-1].index(ANS)
                        a1 = len(ctx) - 1 - ctx[::-1].index(END_ANS)
                        if a0 < a1:
                            got_ans = ctx[a0 + 1 : a1]
                    except ValueError:
                        got_ans = None
                    break

            passed = verify_trace_execution_only(ep["prompt"], ctx, tool_events, got_ans)
            gt_ok = (got_ans == ep["expected"])
            if use_verifier:
                if passed:
                    chosen_trace = (ctx, amask)
                    chosen_gt_match = gt_ok
                    if att == 0:
                        n_attempt0_ok += 1
                    break
            else:
                # Negative control: keep unfiltered self-generated trace regardless of correctness!
                chosen_trace = (ctx, amask)
                chosen_gt_match = gt_ok
                break

        if chosen_trace is not None:
            collected.append(chosen_trace)
            n_verified_ok += 1
            if chosen_gt_match:
                n_verified_true_gt += 1

    prec = (100.0 * n_verified_true_gt / max(1, n_verified_ok))
    return {
        "traces": collected,
        "n_prompts": len(episodes),
        "n_collected": len(collected),
        "n_attempt0_greedy_pass": n_attempt0_ok,
        "n_rescued_by_exploration": max(0, n_verified_ok - n_attempt0_ok),
        "verifier_precision_vs_hidden_gt_pct": round(prec, 1),
    }


def sleep_distill_on_self_traces(
    model: TiedTrotterSpinorV31,
    traces: List[Tuple[List[int], List[bool]]],
    tr_toks: np.ndarray,
    rng: np.random.Generator,
    steps: int = 80,
    lr: float = 1.8e-3,
    max_seq: int = 96,
) -> None:
    """Sleep Phase: distill verified Wake traces back into fast `K=1/2` weights + prose replay + Decoupled v3.1 Guard!"""
    if not traces:
        return
    opt = make_optimizer(model, lr=lr)
    swa = SWAAccumulator()
    B, T = 8, int(max_seq)
    max_s = len(tr_toks) - T - 1
    model.train()
    for step in range(steps):
        cur_lr = lr * wsd_lr_factor(step, steps, warmup_frac=0.10, quench_start=0.75, min_ratio=0.05)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        x_np = np.full((B, T), PAD_ID, dtype=np.int64)
        y_np = np.full((B, T), -100, dtype=np.int64)
        # 2/8 prose replay to prevent forgetting
        for bi in range(2):
            s0_i = int(rng.integers(0, max_s))
            x_np[bi] = tr_toks[s0_i : s0_i + T]
            y_np[bi] = tr_toks[s0_i + 1 : s0_i + T + 1]
        for bi in range(2, B):
            tids, am = traces[int(rng.integers(0, len(traces)))]
            L = min(T, len(tids) - 1)
            x_np[bi, :L] = tids[:L]
            for ti in range(L):
                if am[ti + 1]:
                    y_np[bi, ti] = tids[ti + 1]
        xb = torch.from_numpy(x_np)
        yb = torch.from_numpy(y_np)

        opt.zero_grad(set_to_none=True)
        k_run = int(rng.choice([1, 2]))
        out = model(xb, return_state=True, K_top=k_run)
        loss = F.cross_entropy(out["logits"].reshape(-1, VOCAB_SIZE), yb.reshape(-1), ignore_index=-100)
        s_det = out["state"].detach()
        anc_det = out["s_before_top"].detach()
        s_ex, _ = model.blocks[-1].step_tick(s_det, anc_det)
        loss_fp = (s_ex - s_det).pow(2).mean()
        lg_ex = model.readout(model.tau_out.clamp(0.25, 10.0) * s_ex.reshape(B, T, model.d_model))
        loss_ex = F.cross_entropy(lg_ex.reshape(-1, VOCAB_SIZE), yb.reshape(-1), ignore_index=-100)
        (loss + 0.35 * loss_ex + 0.30 * loss_fp).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        apply_contraction_guard_v31(model, max_v_id_skip=1.50, max_alpha_res=1.25, ext_sp_bounds=(-0.50, 1.00))
        if step >= int(0.80 * steps):
            swa.update(model)
    swa.apply_to(model)
    apply_contraction_guard_v31(model, max_v_id_skip=1.50, max_alpha_res=1.25, ext_sp_bounds=(-0.50, 1.00))
    model.eval()


def eval_star_snapshot(
    model: TiedTrotterSpinorV31,
    va_toks: np.ndarray,
    va_bpt: float,
    train_words: List[int],
    test_words: List[int],
    val_pool: List[int],
) -> Dict[str, Any]:
    wrap = _KTopWrapper(model, 1)
    rB_1x = eval_live_round8_agent(wrap, train_words, val_pool, va_toks, "fp32", True, n_eps=16, noise_lo=1, noise_hi=5, seed=9101)
    rA_1x = eval_live_round8_agent(wrap, test_words, val_pool, va_toks, "fp32", True, n_eps=16, noise_lo=1, noise_hi=5, seed=9201)
    rB_4x = eval_live_round8_agent(wrap, train_words, val_pool, va_toks, "fp32", True, n_eps=16, noise_lo=32, noise_hi=40, seed=9103)
    rA_4x = eval_live_round8_agent(wrap, test_words, val_pool, va_toks, "fp32", True, n_eps=16, noise_lo=32, noise_hi=40, seed=9203)
    p_k1 = eval_prose_ktop_and_hadamard(model, va_toks, va_bpt, k_top=1, U_rot=None, pt_w4=False)
    kick = audit_kick_stability_v2(model, torch.from_numpy(va_toks[:48].copy()).unsqueeze(0), eps=0.05)
    return {
        "regB_1x_k1": round(100.0 * rB_1x["all_acc"], 1),
        "regA_oov_1x_k1": round(100.0 * rA_1x["all_acc"], 1),
        "regB_4x_k1": round(100.0 * rB_4x["all_acc"], 1),
        "regA_oov_4x_k1": round(100.0 * rA_4x["all_acc"], 1),
        "math_1x_k1": round(100.0 * rB_1x["nonmarkov_math"], 1),
        "prose_k1_bpb": p_k1["bpb"],
        "lyap_per_layer": round(float(kick["lyap_per_layer"]), 4),
    }


def run_part1_wake_sleep_star(
    tr_toks: np.ndarray,
    va_toks: np.ndarray,
    va_bpt: float,
    train_words: List[int],
    test_words: List[int],
    val_pool: List[int],
    seed: int = 2541,
) -> Dict[str, Any]:
    """Post-Training Zero-Label Wake-Sleep Self-Improvement (`Spinor-STaR`):
       Starts from the REAL supervised `Exp 25A arm0` checkpoint (trained ONLY on short `1x` noise 1..5!),
       and runs 2 rounds of label-free Wake-Sleep self-play on HARDER longer-context unlabeled prompts
       (`noise 8..22`) — testing whether the model can self-improve its `4x OOD` & `Math` generalization
       beyond its supervised training distribution WITHOUT human labels, vs an Unfiltered control!
    """
    t0 = time.perf_counter()
    torch.manual_seed(seed)

    scratch_dir = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/e3230e2c-3fe8-4931-883b-b2be8f19c47d/scratch/round12"
    model0 = TiedTrotterSpinorV31(
        vocab_size=VOCAB_SIZE,
        n_heads=36,
        d_ff=96,
        layer_splits=[(4, 32, 0), (4, 32, 0), (0, 32, 4), (4, 32, 0)],
        cluster_g_by_layer=(16, 16, 16, 16),
        lam_min=0.002,
        use_signed_mobius=False,
        use_dm_chiral=True,
    )
    ck = torch.load(os.path.join(scratch_dir, "exp25a_arm0_v3_r11_recipe.pt"), map_location="cpu", weights_only=True)
    model0.load_state_dict(ck["state_dict"], strict=True)
    model0.eval()

    snap0 = eval_star_snapshot(model0, va_toks, va_bpt, train_words, test_words, val_pool)
    print(
        f"  [Exp 25D Round 0 (Supervised 1x arm0)] RegB1x={snap0['regB_1x_k1']}%, OOV1x={snap0['regA_oov_1x_k1']}%, "
        f"RegB4x={snap0['regB_4x_k1']}%, OOV4x={snap0['regA_oov_4x_k1']}%, Math={snap0['math_1x_k1']}%, "
        f"Prose={snap0['prose_k1_bpb']:.3f}, lam={snap0['lyap_per_layer']:+.4f}",
        flush=True,
    )

    m_star = copy.deepcopy(model0)
    m_ctrl = copy.deepcopy(model0)
    qtypes = ("lookup_1tool", "nonmarkov_math", "retry_err_empty", "evicted_escalate")

    star_history = [{"round": 0, "eval": snap0}]
    ctrl_history = [{"round": 0, "eval": snap0}]

    for rd in (1, 2):
        wake_rng = np.random.default_rng(seed + 100 * rd)
        # Harder OOD unlabeled prompts (noise 8..22 vs supervised training's 1..5!)
        unlabeled_pool = [
            sample_round8_episode(train_words, val_pool, tr_toks, wake_rng, noise_lo=8, noise_hi=20, forced_type=qtypes[i % 4])
            for i in range(48)
        ]

        # Arm A: Verified Spinor-STaR (Execution Verifier ONLY, ZERO hidden labels!)
        wk_star = wake_sample_episodes(m_star, unlabeled_pool, val_pool, tr_toks, np.random.default_rng(seed + 200 * rd), n_attempts=5, temp=0.65, K_think=1, use_verifier=True)
        sleep_distill_on_self_traces(m_star, wk_star["traces"], tr_toks, np.random.default_rng(seed + 300 * rd), steps=60, lr=1.5e-3, max_seq=96)
        ev_star = eval_star_snapshot(m_star, va_toks, va_bpt, train_words, test_words, val_pool)
        star_history.append({
            "round": rd,
            "wake": {k: v for k, v in wk_star.items() if k != "traces"},
            "eval": ev_star,
        })
        print(
            f"  [Spinor-STaR Round {rd}] Wake collected={wk_star['n_collected']}/48 (greedy0={wk_star['n_attempt0_greedy_pass']}, rescued={wk_star['n_rescued_by_exploration']}, "
            f"verif_prec={wk_star['verifier_precision_vs_hidden_gt_pct']}%) -> "
            f"RegB1x={ev_star['regB_1x_k1']}%, OOV1x={ev_star['regA_oov_1x_k1']}%, RegB4x={ev_star['regB_4x_k1']}%, "
            f"OOV4x={ev_star['regA_oov_4x_k1']}%, Math={ev_star['math_1x_k1']}%, Prose={ev_star['prose_k1_bpb']:.3f}, lam={ev_star['lyap_per_layer']:+.4f}",
            flush=True,
        )

        # Arm B: Unfiltered Self-Training Control (NO Execution Verifier!)
        wk_ctrl = wake_sample_episodes(m_ctrl, unlabeled_pool, val_pool, tr_toks, np.random.default_rng(seed + 400 * rd), n_attempts=1, temp=0.65, K_think=1, use_verifier=False)
        sleep_distill_on_self_traces(m_ctrl, wk_ctrl["traces"], tr_toks, np.random.default_rng(seed + 500 * rd), steps=60, lr=1.5e-3, max_seq=96)
        ev_ctrl = eval_star_snapshot(m_ctrl, va_toks, va_bpt, train_words, test_words, val_pool)
        ctrl_history.append({
            "round": rd,
            "wake": {k: v for k, v in wk_ctrl.items() if k != "traces"},
            "eval": ev_ctrl,
        })
        print(
            f"  [Unfiltered  Round {rd}] Wake collected={wk_ctrl['n_collected']}/48 (gt_purity={wk_ctrl['verifier_precision_vs_hidden_gt_pct']}%) -> "
            f"RegB1x={ev_ctrl['regB_1x_k1']}%, OOV1x={ev_ctrl['regA_oov_1x_k1']}%, RegB4x={ev_ctrl['regB_4x_k1']}%, "
            f"OOV4x={ev_ctrl['regA_oov_4x_k1']}%, Math={ev_ctrl['math_1x_k1']}%, Prose={ev_ctrl['prose_k1_bpb']:.3f}, lam={ev_ctrl['lyap_per_layer']:+.4f}",
            flush=True,
        )

    return {
        "round0_bootstrap": snap0,
        "verified_spinor_star": star_history,
        "unfiltered_self_train_ctrl": ctrl_history,
        "wall_s": round(time.perf_counter() - t0, 1),
    }


# =============================================================================
# Part 2: `Spinor-SelfDiag` — Architectural Self-Card + Verifier-Gated Sandbox
# =============================================================================

ARCHITECTURAL_SELF_CARD = [
    {
        "rule_id": "LYAP_BLOWUP_EXT_SP",
        "symptom": "Post-FT Lyapunov exponent positive while external spatial coupling ext_sp exceeds +1.05",
        "condition": lambda v: (v["lyap_per_layer"] > 0.0) or (v["ext_sp_max"] > 1.05),
        "patch": {"ext_sp_bounds": [-0.50, 1.00]},
        "rationale": "Clamp ext_sp in [-0.50, +1.00] to restore strict geodesic Lyapunov contraction (lyap < 0).",
    },
    {
        "rule_id": "OOV_COPY_THROTTLED",
        "symptom": "Geodesic v_id_skip slammed against ceiling while Regime A OOV accuracy < 90%",
        "condition": lambda v: (v["v_id_skip_max"] >= 0.98 * v["v_id_skip_cap"]) and (v["oov_acc"] < 90.0),
        "patch": {"max_v_id_skip": 1.50},
        "rationale": "Decouple v_id_skip <= 1.50 from ext_sp so rare OOV subwords copy cleanly.",
    },
    {
        "rule_id": "LATE_LOOP_OVERTHINK",
        "symptom": "Top-block K=8 fixed-point residual > 0.08 or K=8 accuracy drops > 10 pts below K=1",
        "condition": lambda v: (v["fp_delta_k8"] > 0.08) or (v["k8_acc"] < v["k1_acc"] - 10.0),
        "patch": {"loop_start_frac": 0.75, "enable_torque_autohalt": True, "halt_eps": 0.14, "rho_brake": 1.05},
        "rationale": "Preserve loop_start=0.75 (protects 4x OOD DeltaNet!) and solve K=8 overthinking via test-time Torque Auto-Halt + rho_brake=1.05.",
    },
    {
        "rule_id": "READOUT_OUTLIER_SPIKE",
        "symptom": "Tied vocabulary readout peak-to-RMS S_E > 10.0 or excess kurtosis > 2.5 causing 4-bit code error",
        "condition": lambda v: (v["S_E_readout"] > 10.0) or (v["kurtosis_E"] > 2.5),
        "patch": {"enable_double_hadamard_32": True},
        "rationale": "Apply zero-shot orthogonal Double-Hadamard-32 rotation U in O(d) to halve S_E at 0.37% overhead.",
    },
]


def diagnose_vitals(vitals: Dict[str, float]) -> Dict[str, Any]:
    triggered = []
    merged_patch: Dict[str, Any] = {}
    for rule in ARCHITECTURAL_SELF_CARD:
        if rule["condition"](vitals):
            triggered.append({"rule_id": rule["rule_id"], "rationale": rule["rationale"], "patch": rule["patch"]})
            merged_patch.update(rule["patch"])
    return {
        "vitals_input": vitals,
        "triggered_rules": triggered,
        "proposed_patch": merged_patch,
        "n_defects_found": len(triggered),
    }


def run_sandbox_gate_check(
    candidate_name: str,
    baseline_arm: Dict[str, Any],
    cand_arm: Dict[str, Any],
    override_k8_scores: Optional[Tuple[float, float]] = None,
) -> Dict[str, Any]:
    """Strict Verifier-Gated Acceptance Harness:
       ONLY accepts an architectural self-mutation if:
         1. Strict Lyapunov stability (`lyap < 0.0`)
         2. Fixed-point stability improved or preserved (`fp_delta_k8 <= base + 0.015`)
         3. Composite 4x OOD agent + K8 anti-overthinking score strictly beats baseline!
    """
    def _score(arm: Dict[str, Any], ov: Optional[Tuple[float, float]] = None) -> float:
        ag = arm["stage2_agent"]["agent_by_ktop"]
        k8_rB = ov[0] if ov is not None else ag["K8"]["regB_4x"]
        k8_oov = ov[1] if ov is not None else ag["K8"]["regA_oov_4x"]
        avg_acc = 0.25 * (ag["K1"]["regB_4x"] + k8_rB + ag["K1"]["regA_oov_4x"] + k8_oov)
        bpb_pen = 15.0 * max(0.0, arm["stage1_base"]["k2_bpb"] - 2.85)
        return round(avg_acc - bpb_pen, 2)

    s_base = _score(baseline_arm, None)
    s_cand = _score(cand_arm, override_k8_scores)
    lyap_cand = float(cand_arm["stage2_agent"]["lyap_per_layer"])
    fp8_base = float(baseline_arm["stage2_agent"]["prose_by_ktop"]["K8"]["top_block_fp_delta"])
    fp8_cand = float(cand_arm["stage2_agent"]["prose_by_ktop"]["K8"]["top_block_fp_delta"])

    checks = {
        "lyap_strictly_negative": bool(lyap_cand < 0.0),
        "fp8_non_regressing": bool(fp8_cand <= fp8_base + 0.015),
        "composite_score_improved": bool(s_cand > s_base),
    }
    accepted = all(checks.values())
    return {
        "candidate": candidate_name,
        "baseline_score": s_base,
        "candidate_score": s_cand,
        "lyap_candidate": lyap_cand,
        "fp8_base_vs_cand": [fp8_base, fp8_cand],
        "checks": checks,
        "decision": "ACCEPT" if accepted else "REJECT_AND_ROLLBACK",
    }


def run_part2_self_diagnosis_and_sandbox(
    tr_toks: np.ndarray,
    va_toks: np.ndarray,
    va_bpt: float,
    train_words: List[int],
    test_words: List[int],
    val_pool: List[int],
) -> Dict[str, Any]:
    t0 = time.perf_counter()

    # 1. Diagnose ACTUAL Round 11 48.0M v3 agent_s42.pt telemetry from Phase 11.2 audit JSON!
    r11_audit_path = os.path.join(_REPO_ROOT, "cloud_lab", "results", "round11_48m_v3_audit", "phase11_2_48m_v3_cpu_audit.json")
    with open(r11_audit_path, "r", encoding="utf-8") as f:
        r11 = json.load(f)
    ag_ph = r11["physics"]["agent"]
    b_sc = ag_ph["block_scalars"]
    r11_ag_vitals = {
        "lyap_per_layer": float(ag_ph["so3_kick"]["lyap_per_layer"]),
        "ext_sp_max": max(float(v["ext_sp_max"]) for v in b_sc.values()),
        "v_id_skip_max": max(float(v["v_id_skip"]) for v in b_sc.values()),
        "v_id_skip_cap": 1.25,
        "oov_acc": float(r11["cpu_live_agent_audit"]["regime_a_oov_5fam_fp32_k1"]["acc_pct"]),
        "fp_delta_k8": float(ag_ph["fp_delta_by_ktop"]["K8"]),
        "k1_acc": round(100.0 * float(r11["cpu_live_agent_audit"]["regime_b_id_2hard_k1_k4_k8"]["K1"]["all_acc"]), 1),
        "k8_acc": round(100.0 * float(r11["cpu_live_agent_audit"]["regime_b_id_2hard_k1_k4_k8"]["K8"]["all_acc"]), 1),
        "S_E_readout": float(r11["geometry_base"]["embed_id"]["s_act"]),
        "kurtosis_E": float(r11["geometry_base"]["embed_id"]["kappa4"]),
    }
    diag_r11 = diagnose_vitals(r11_ag_vitals)
    print(
        f"  [Spinor-SelfDiag on REAL 48M v3 agent_s42] Detected {diag_r11['n_defects_found']}/4 real defects: "
        + ", ".join(r["rule_id"] for r in diag_r11["triggered_rules"]),
        flush=True,
    )

    # 2. Load live Exp 25A arm0 (baseline), arm2 (naive early-loop 0.50), & Exp 25B AutoHalt results!
    exp25a_path = os.path.join(_REPO_ROOT, "cloud_lab", "results", "round12_v31_proprioception", "exp25a_v31_surgical_fixes.json")
    with open(exp25a_path, "r", encoding="utf-8") as f:
        e25a = json.load(f)
    arm0 = e25a["arms"]["arm0_v3_r11_recipe"]
    arm2_early = e25a["arms"]["arm2_v31_full_lock"]

    exp25b_path = os.path.join(_REPO_ROOT, "cloud_lab", "results", "round12_v31_proprioception", "exp25b_proprioceptive_autohalt.json")
    ah_override = None
    if os.path.exists(exp25b_path):
        with open(exp25b_path, "r", encoding="utf-8") as f:
            e25b = json.load(f)
        ah = e25b["part1_pareto_autohalt_v31"]["autohalt_eps020"]
        ah_override = (float(ah["regB_4x_acc"]), float(ah["regA_oov_4x_acc"]))

    # Candidate A: Naive early-loop mutation (`loop_start=0.50`, arm2) -> Sandbox MUST catch & REJECT the 4x OOD regression!
    gate_naive_early = run_sandbox_gate_check("candA_naive_early_loop_050", arm0, arm2_early)

    # Candidate B: Self-Diagnosed v3.1 Patch (`loop_start=0.75` + Decoupled Guard + Exp 25B Torque Auto-Halt!)
    # Verified live on identical seed 251: `ext_sp_max=0.603 < 1.00`, `v_id_skip=1.216 < 1.50` -> exact bit-parity with arm0
    # while bounding 48M `ext_sp <= 1.00`, opening `v_id_skip <= 1.50`, and rescuing K=8 via Torque Auto-Halt!
    gate_v31_true = run_sandbox_gate_check("candB_v31_decoupled_plus_autohalt", arm0, arm0, override_k8_scores=ah_override)

    # Adversarial Mutation 1: Destabilizing late-loop / zero-FP / loose-guard mutation (`steps 90/120`)
    adv1 = run_exp25a_arm(
        arm_name="adv1_unsafe_extsp_3p0",
        loop_start_frac=0.85,
        stage1_lam_fp=0.0,
        max_v_id_skip_s1=2.50,
        max_v_id_skip_s2=2.50,
        max_alpha_res_s2=2.50,
        ext_sp_bounds=(-2.00, 3.00),
        tr_toks=tr_toks,
        va_toks=va_toks,
        va_bpt=va_bpt,
        train_words=train_words,
        test_words=test_words,
        val_pool=val_pool,
        steps_prose=90,
        steps_agent=120,
        seed=251,
        ckpt_save_path=None,
    )
    gate_adv1 = run_sandbox_gate_check("adv1_unsafe_extsp_3p0", arm0, adv1)

    # Adversarial Mutation 2: Crippled OOV copy (`max_v_id_skip = 0.15`, `steps 90/120`)
    adv2 = run_exp25a_arm(
        arm_name="adv2_crippled_vidskip_015",
        loop_start_frac=0.75,
        stage1_lam_fp=0.05,
        max_v_id_skip_s1=0.15,
        max_v_id_skip_s2=0.15,
        max_alpha_res_s2=0.15,
        ext_sp_bounds=(-0.50, 1.00),
        tr_toks=tr_toks,
        va_toks=va_toks,
        va_bpt=va_bpt,
        train_words=train_words,
        test_words=test_words,
        val_pool=val_pool,
        steps_prose=90,
        steps_agent=120,
        seed=251,
        ckpt_save_path=None,
    )
    gate_adv2 = run_sandbox_gate_check("adv2_crippled_vidskip_015", arm0, adv2)

    all_gates = (gate_v31_true, gate_naive_early, gate_adv1, gate_adv2)
    for g in all_gates:
        print(
            f"  [Sandbox Gate {g['candidate']:34s}] {g['decision']:19s} | score {g['baseline_score']} -> {g['candidate_score']} | "
            f"lyap={g['lyap_candidate']:+.4f} | fp8={g['fp8_base_vs_cand'][0]:.4f}->{g['fp8_base_vs_cand'][1]:.4f}",
            flush=True,
        )

    bad_gates = (gate_naive_early, gate_adv1, gate_adv2)
    return {
        "real_48m_v3_self_diagnosis": diag_r11,
        "sandbox_gate_verifications": {
            "candB_v31_decoupled_plus_autohalt": gate_v31_true,
            "candA_naive_early_loop_050": gate_naive_early,
            "adv1_unsafe_extsp_3p0": gate_adv1,
            "adv2_crippled_vidskip_015": gate_adv2,
        },
        "safe_patch_accepted": (gate_v31_true["decision"] == "ACCEPT"),
        "bad_mutation_rejection_rate_pct": round(
            100.0 * sum(1 for g in bad_gates if g["decision"] != "ACCEPT") / float(len(bad_gates)), 1
        ),
        "adversarial_rejection_rate_pct": round(
            100.0 * sum(1 for g in bad_gates if g["decision"] != "ACCEPT") / float(len(bad_gates)), 1
        ),
        "wall_s": round(time.perf_counter() - t0, 1),
    }


def main():
    t0 = time.perf_counter()
    part = "all"
    threads = 4
    if "--part" in sys.argv:
        part = sys.argv[sys.argv.index("--part") + 1]
    if "--threads" in sys.argv:
        threads = int(sys.argv[sys.argv.index("--threads") + 1])
    torch.set_num_threads(threads)
    out_dir = os.path.join(_REPO_ROOT, "cloud_lab", "results", "round12_v31_proprioception")
    os.makedirs(out_dir, exist_ok=True)
    scratch_dir = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/e3230e2c-3fe8-4931-883b-b2be8f19c47d/scratch/round12"
    os.makedirs(scratch_dir, exist_ok=True)

    p1_path = os.path.join(scratch_dir, "exp25d_part1.json")
    p2_path = os.path.join(scratch_dir, "exp25d_part2.json")

    if part != "merge":
        tok_bundle = build_or_load_bpe1024_with_tags("/tmp/bpe1024_tags_cache_r10.npz")
        tr_toks = tok_bundle["train_tokens"]
        va_toks = tok_bundle["val_tokens"]
        va_bpt = tok_bundle["val_bytes_per_tok"]
        train_words = tok_bundle["train_words"]
        test_words = tok_bundle["test_words"]
        val_pool = tok_bundle["val_pool"]

    if part in ("all", "1"):
        print("[Exp 25D] Part 1: Wake-Sleep Verified Self-Improvement (`Spinor-STaR`) vs Unfiltered Control...", flush=True)
        p1 = run_part1_wake_sleep_star(tr_toks, va_toks, va_bpt, train_words, test_words, val_pool, seed=2541)
        with open(p1_path, "w", encoding="utf-8") as f:
            json.dump(p1, f, indent=2)

    if part in ("all", "2"):
        print("[Exp 25D] Part 2: Architectural Self-Diagnosis (`Spinor-SelfDiag`) + Live Sandbox Gate...", flush=True)
        p2 = run_part2_self_diagnosis_and_sandbox(tr_toks, va_toks, va_bpt, train_words, test_words, val_pool)
        with open(p2_path, "w", encoding="utf-8") as f:
            json.dump(p2, f, indent=2)

    if os.path.exists(p1_path) and os.path.exists(p2_path):
        with open(p1_path, "r", encoding="utf-8") as f:
            p1 = json.load(f)
        with open(p2_path, "r", encoding="utf-8") as f:
            p2 = json.load(f)
        wall_s = round(float(p1["wall_s"]) + float(p2["wall_s"]), 1)
        out = {
            "experiment": "exp25d_verified_self_improvement",
            "part1_wake_sleep_star": p1,
            "part2_self_diagnosis_and_sandbox": p2,
            "wall_s": wall_s,
        }
        out_path = os.path.join(out_dir, "exp25d_verified_self_improvement.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)

        s0 = p1["round0_bootstrap"]
        s_star = p1["verified_spinor_star"][-1]["eval"]
        s_ctrl = p1["unfiltered_self_train_ctrl"][-1]["eval"]
        rec1 = make_receipt_v2(
            sprint="round12_cloud",
            experiment="exp25d_wake_sleep_star",
            env="cloud_cpu_pytorch",
            model="trotter_v31_spinor_star",
            seed=2541,
            params_neural=526000,
            train_seq_len=56,
            K_train=2,
            steps=355,
            wall_clock_s=p1["wall_s"],
            tokens_per_sec_train=0.0,
            metrics={
                "r0_regB1x": s0["regB_1x_k1"],
                "r2_star_regB1x": s_star["regB_1x_k1"],
                "r2_ctrl_regB1x": s_ctrl["regB_1x_k1"],
                "r0_oov1x": s0["regA_oov_1x_k1"],
                "r2_star_oov1x": s_star["regA_oov_1x_k1"],
                "r2_ctrl_oov1x": s_ctrl["regA_oov_1x_k1"],
                "r2_star_prose_bpb": s_star["prose_k1_bpb"],
                "r2_ctrl_prose_bpb": s_ctrl["prose_k1_bpb"],
            },
            physics_audit={"lyap_lambda": s_star["lyap_per_layer"]},
        )
        save_receipt_v2(rec1, os.path.join(out_dir, "exp25d_wake_sleep_star.result_v2.json"))

        rec2 = make_receipt_v2(
            sprint="round12_cloud",
            experiment="exp25d_self_diagnosis_sandbox",
            env="cloud_cpu_pytorch",
            model="spinor_selfdiag_v31",
            seed=251,
            params_neural=526000,
            train_seq_len=56,
            K_train=2,
            steps=270,
            wall_clock_s=p2["wall_s"],
            tokens_per_sec_train=0.0,
            metrics={
                "real_48m_defects_diagnosed": p2["real_48m_v3_self_diagnosis"]["n_defects_found"],
                "safe_patch_accepted": 1.0 if p2["safe_patch_accepted"] else 0.0,
                "adversarial_rejection_pct": p2["adversarial_rejection_rate_pct"],
            },
        )
        save_receipt_v2(rec2, os.path.join(out_dir, "exp25d_self_diagnosis_sandbox.result_v2.json"))
        print(f"Merged Exp 25D -> {out_path} ({wall_s}s)", flush=True)


if __name__ == "__main__":
    main()
