"""
Round 15.1b (`Exp 37B`) — Fixed `32 KB B_span_det` + First-Class General `<CALL_SYMPY>` Crucible (Opus Idea #4)
===============================================================================================================
Clean 3-arm causal ablation warm-started from locked `M3c-E` (`m3ce_base_s42.pt`, `1,600` steps each) on `Exp 35`
(`4,000` train, `120` `id_val`, `120` `ood_symbols`, `120` `ood_combos`, plus `64`-pair bijective renaming):

  - **Arm 1 (`M3c-E + B_span_det`, NO tool):** Pure neural derivation (isolates exact gain from fixing the `53%`
    operator-merge bug + stateful occupancy-driven read cursor vs Exp 36C Task 3's `0.0%` multi-token OOD!).
  - **Arm 2 (`M3c-E + B_span_det + <CALL_SYMPY>`):** First-class general CAS tool (`integrate`, `diff`/`simplify`,
    `solve_pos`, `vec3_dot_simplify` — ZERO family-named cheat wrappers!) with live closed-loop sandbox execution
    (`<= 1.0s` AST sandbox) pausing at `</CALL_SYMPY>`, injecting `<RES_SYMPY> {result} </RES_SYMPY>`, and finishing
    `<FINAL> ... </FINAL><END>`.
  - **Arm 3 (`M3c-E` WITHOUT `B_span_det` + `<CALL_SYMPY>`):** Causal control proving whether `B_span_det` drives
    unseen-symbol argument binding inside `<CALL_SYMPY>` vs plain `M3c-E`!

Saves best Arm 2 checkpoint locally (untracked!) to `/tmp/m3ce_bspan_sympy_s42.pt` and
`results/gpu/round15_1_local/m3ce_bspan_sympy_s42.pt` (NEVER git-added!).

Outputs (strictly inside `results/gpu/round15_1_local/`):
  - `results/gpu/round15_1_local/exp37b_bspan_det_and_sympy_tool.json`
  - `results/gpu/round15_1_local/exp37b_bspan_det_and_sympy_tool.result_v2.json`
"""

from __future__ import annotations
import argparse
import json
import math
import os
import re
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import sympy as sp
import torch
import torch.nn as nn
import torch.nn.functional as F

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CODE_DIR = os.path.join(_REPO_ROOT, "code")
for _p in (_REPO_ROOT, _CODE_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from models import count_params  # noqa: E402
from cloud_lab.audit_round6_bpe32m import PureByteLevelBPE  # noqa: E402
from cloud_lab.audit_round7_track7c_32m import WIKI_BLOCKS_R6  # noqa: E402
from cloud_lab.colab.run_round11_48m_v3_colab import CleanRoomTokenizerAdapter, SWAAccumulator, wsd_lr_factor  # noqa: E402
from cloud_lab.exp35_sympy_derivation_dataset import grade_derivation_sympy  # noqa: E402
from cloud_lab.receipt_v2 import make_receipt_v2, save_receipt_v2, validate_receipt_v2  # noqa: E402
from gpu_lab.exp28_round14_track14c_c3a_gate import V32HybridMuonAdamW  # noqa: E402
from gpu_lab.exp36b_phase3_ood_binding_crucible import (  # noqa: E402
    encode_derivation_rows_with_sym_slots,
    load_or_build_exp35_cached,
)
from gpu_lab.exp36c_task3_span_fock_binding import (  # noqa: E402
    _build_renamed_ood_pairs,
    _row_is_multitoken_ood,
)
from gpu_lab.models_spinor_v4_r15_1 import (  # noqa: E402
    O1SpanDetBinding,
    build_general_sympy_tool_target,
    build_m3ce_model,
    build_vocab_id_and_space_flags,
    check_call_arg_binding_exact,
    clamp_m3ce_ext_sp,
    compute_universal_2tok_is_cont,
    execute_sympy_cas_call,
)


# =============================================================================
# 1. Tokenization & Symbol-Slot Alignment for General `<CALL_SYMPY>` Format
# =============================================================================

def _mark_symbol_spans(txt: str, offsets: List[Tuple[int, int]], row_syms: List[str]) -> List[int]:
    pats = []
    for sy in sorted(set(row_syms), key=len, reverse=True):
        esc = re.escape(sy)
        pats.append(re.compile(rf"(?<![A-Za-z0-9_]){esc}(?![A-Za-z0-9_])"))
        pats.append(re.compile(rf"(?<![A-Za-z0-9_])d({esc})(?![A-Za-z0-9_])"))
    char_spans: List[Tuple[int, int]] = []
    for p_i, pat in enumerate(pats):
        for m in pat.finditer(txt):
            if p_i % 2 == 1:
                char_spans.append((m.start(1), m.end(1)))
            else:
                char_spans.append((m.start(), m.end()))
    out_m = [0] * len(offsets)
    for ti, (a, b) in enumerate(offsets):
        if b <= a:
            continue
        a_s = a
        while a_s < b and txt[a_s] == " ":
            a_s += 1
        if a_s >= b:
            continue
        for sa, sb in char_spans:
            if a_s < sb and b > sa:
                out_m[ti] = 1
                break
    return out_m


def encode_sympy_tool_rows_with_sym_slots(
    rows: List[Dict[str, Any]],
    tok_path: str,
    max_len: int = 288,
) -> List[Tuple[List[int], List[int], List[int]]]:
    """Encode `(prompt + prefix_solution + res_block + suffix_solution)` with:
      - `sol_mask = 1` ONLY on `prefix_solution` (`<STEP>...</STEP><CALL_SYMPY>...</CALL_SYMPY>`) and
        `suffix_solution` (`<FINAL>...</FINAL><END>`); `sol_mask = 0` on `prompt` and injected `res_block`!
      - `sym_slot_mask = 1` on exact whole-word variable tokens across all 4 segments!
    """
    from tokenizers import Tokenizer
    raw_tok = Tokenizer.from_file(tok_path)
    encoded: List[Tuple[List[int], List[int], List[int]]] = []
    for r in rows:
        tgt = build_general_sympy_tool_target(r)
        segs = [
            (r["prompt"], 0),
            (tgt["prefix_solution"], 1),
            (tgt["res_block"], 0),
            (tgt["suffix_solution"], 1),
        ]
        row_syms = [str(sy) for sy in r.get("symbols", []) if str(sy) not in ("S2", "sdotH")]
        full_ids: List[int] = []
        sol_mask: List[int] = []
        sym_pos: List[int] = []
        for txt, sm_val in segs:
            enc = raw_tok.encode(txt)
            ids = list(enc.ids)
            full_ids.extend(ids)
            sol_mask.extend([sm_val] * len(ids))
            sym_pos.extend(_mark_symbol_spans(txt, list(enc.offsets), row_syms))
        full_ids = full_ids[:max_len]
        sol_mask = sol_mask[:max_len]
        sym_pos = sym_pos[:max_len]
        if sum(sol_mask[1:]) > 0:
            encoded.append((full_ids, sol_mask, sym_pos))
    return encoded


# =============================================================================
# 2. WikiR6 Prose BPB Retention Evaluator (Works on both `M3c-E` and `O1SpanDetBinding`)
# =============================================================================

@torch.no_grad()
def eval_wikir6_bpb(model: nn.Module, tok_pure: PureByteLevelBPE, device: torch.device, T_seq: int = 256) -> float:
    """Measure exact WikiR6 prose BPB (`WIKI_BLOCKS_R6[:4]`) to quantify catastrophic forgetting before Round 15.1c SC-049!"""
    model.eval()
    tot_nll = 0.0
    tot_bytes = 0
    for txt in WIKI_BLOCKS_R6[:4]:
        ids = tok_pure.encode_ids(txt)[: T_seq + 1]
        if len(ids) < 32:
            continue
        xb = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
        yb = torch.tensor([ids[1:]], dtype=torch.long, device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lg = model(xb, K_top=1)["logits"].float()
            nll = float(F.cross_entropy(lg.reshape(-1, lg.shape[-1]), yb.reshape(-1), reduction="sum").item())
        tot_nll += nll
        # Exact UTF-8 bytes of the evaluated target span
        sub_txt = tok_pure.decode_ids(ids[1:])
        tot_bytes += max(1, len(sub_txt.encode("utf-8")))
    return round(tot_nll / (math.log(2.0) * max(1, tot_bytes)), 4)


# =============================================================================
# 3. Live Closed-Loop Autoregressive Generator (Both Pure-Neural AND `<CALL_SYMPY>` Sandbox!)
# =============================================================================

@torch.no_grad()
def _generate_batch_until(
    model: nn.Module,
    seqs: List[List[int]],
    tok: CleanRoomTokenizerAdapter,
    device: torch.device,
    stop_substrs: Tuple[str, ...],
    id_pad: int,
    id_end: int,
    max_new: int,
) -> List[List[int]]:
    """Greedy batched autoregressive generation stopping each sequence upon `<END>` or any string in `stop_substrs`.
    When `model` is `O1SpanDetBinding`, groups equal-length prefixes (ZERO padding!) and uses the exact incremental
    `B_span` step cache (`< 1e-5` parity, `~30x` faster eval!).
    """
    n = len(seqs)
    gen_only: List[List[int]] = [[] for _ in range(n)]

    if isinstance(model, O1SpanDetBinding):
        # Group by exact starting length -> zero padding tokens + exact O(1) B_span step cache!
        by_len: Dict[int, List[int]] = {}
        for i, s in enumerate(seqs):
            by_len.setdefault(len(s), []).append(i)
        for _L, idxs in by_len.items():
            # Process in sub-batches of up to 32
            for st in range(0, len(idxs), 32):
                sub = idxs[st : st + 32]
                cur = torch.tensor([seqs[i] for i in sub], dtype=torch.long, device=device)
                done = [False] * len(sub)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    lg, cache = model.init_eval_bspan_cache(cur)
                for step_i in range(max_new):
                    nts = lg.argmax(dim=-1).cpu().tolist()
                    nxt_col = []
                    all_done = True
                    for bi, orig_i in enumerate(sub):
                        if done[bi]:
                            nxt_col.append(id_end)
                            continue
                        nt = int(nts[bi])
                        seqs[orig_i].append(nt)
                        gen_only[orig_i].append(nt)
                        nxt_col.append(nt)
                        if nt == id_end:
                            done[bi] = True
                        elif stop_substrs and len(gen_only[orig_i]) >= 6:
                            tail_txt = tok.decode_ids(gen_only[orig_i][-16:])
                            for ss in stop_substrs:
                                if ss in tail_txt:
                                    done[bi] = True
                                    break
                        if not done[bi]:
                            all_done = False
                    if all_done or step_i == max_new - 1:
                        break
                    nxt_t = torch.tensor(nxt_col, dtype=torch.long, device=device).unsqueeze(1)
                    cur = torch.cat([cur, nxt_t], dim=1)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        lg, cache = model.step_eval_bspan_cache(cur, cache)
        return gen_only

    done = [False] * n
    for _ in range(max_new):
        act = [i for i, d in enumerate(done) if not d]
        if not act:
            break
        ml = max(len(seqs[i]) for i in act)
        x_np = np.full((len(act), ml), id_pad, dtype=np.int64)
        lens = []
        for ri, idx in enumerate(act):
            x_np[ri, : len(seqs[idx])] = seqs[idx]
            lens.append(len(seqs[idx]) - 1)
        xb = torch.from_numpy(x_np).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lg = model(xb, K_top=1)["logits"]
        nts = lg[torch.arange(len(act), device=device), torch.tensor(lens, device=device)].argmax(dim=-1).cpu().tolist()
        for ri, idx in enumerate(act):
            nt = int(nts[ri])
            seqs[idx].append(nt)
            gen_only[idx].append(nt)
            if nt == id_end:
                done[idx] = True
            elif stop_substrs and len(gen_only[idx]) >= 6:
                tail_txt = tok.decode_ids(gen_only[idx][-16:])
                for ss in stop_substrs:
                    if ss in tail_txt:
                        done[idx] = True
                        break
    return gen_only


@torch.no_grad()
def evaluate_arm_split(
    model: nn.Module,
    rows: List[Dict[str, Any]],
    tok: CleanRoomTokenizerAdapter,
    device: torch.device,
    use_sympy_tool: bool,
    batch_size: int = 32,
    max_new_pure: int = 128,
    max_new_pre: int = 144,
    max_new_post: int = 88,
    track_ood_breakdowns: bool = False,
) -> Dict[str, Any]:
    """Evaluate a split in either pure-neural mode (Arm 1) OR live closed-loop `<CALL_SYMPY>` sandbox mode (Arms 2 & 3)!"""
    model.eval()
    id_pad = tok.token_to_id("<|pad|>")
    id_end = tok.token_to_id("<END>")

    raw_outputs: List[str] = [""] * len(rows)
    call_records: List[Dict[str, Any]] = [{} for _ in range(len(rows))]

    for st in range(0, len(rows), batch_size):
        ch = rows[st : st + batch_size]
        seqs = [tok.encode_ids(r["prompt"]) for r in ch]

        if not use_sympy_tool:
            gen = _generate_batch_until(model, seqs, tok, device, (), id_pad, id_end, max_new=max_new_pure)
            for i in range(len(ch)):
                raw_outputs[st + i] = tok.decode_ids(gen[i])
        else:
            # Phase 1: generate until `</CALL_SYMPY>` (or `<END>`)
            gen1 = _generate_batch_until(model, seqs, tok, device, ("</CALL_SYMPY>",), id_pad, id_end, max_new=max_new_pre)
            phase2_idxs: List[int] = []
            phase2_seqs: List[List[int]] = []
            pre_texts: List[str] = []
            res_texts: List[str] = []

            for i, r in enumerate(ch):
                t1 = tok.decode_ids(gen1[i])
                pre_texts.append(t1)
                m_call = re.search(r"<CALL_SYMPY>\s*(.*?)\s*</CALL_SYMPY>", t1, flags=re.DOTALL)
                gt_tgt = build_general_sympy_tool_target(r)
                if m_call:
                    c_str = m_call.group(1).strip()
                    chk = check_call_arg_binding_exact(c_str, gt_tgt["call_str"], r["symbols"])
                    res_block = f"<RES_SYMPY> {chk['result']} </RES_SYMPY>"
                    res_texts.append(res_block)
                    call_records[st + i] = {
                        "has_call_tag": True,
                        "pred_call": c_str,
                        "gt_call": gt_tgt["call_str"],
                        **chk,
                    }
                    # Re-encode per segment (exact match to training segment boundaries — prevents `><` BPE merge drift!)
                    cut_pos = t1.find("</CALL_SYMPY>") + len("</CALL_SYMPY>")
                    clean_pre = t1[:cut_pos]
                    pre_texts[-1] = clean_pre
                    phase2_idxs.append(i)
                    phase2_seqs.append(tok.encode_ids(r["prompt"]) + tok.encode_ids(clean_pre) + tok.encode_ids(res_block))
                else:
                    res_texts.append("")
                    call_records[st + i] = {
                        "has_call_tag": False,
                        "pred_call": "",
                        "gt_call": gt_tgt["call_str"],
                        "arg_bind_ok": False,
                        "syms_present_ok": False,
                        "exec_ok": False,
                        "result": "",
                        "error": "no_call_tag",
                    }
                    raw_outputs[st + i] = t1

            if phase2_idxs:
                gen2 = _generate_batch_until(model, phase2_seqs, tok, device, (), id_pad, id_end, max_new=max_new_post)
                for k_i, orig_i in enumerate(phase2_idxs):
                    t2 = tok.decode_ids(gen2[k_i])
                    raw_outputs[st + orig_i] = pre_texts[orig_i] + res_texts[orig_i] + t2

    # Grade all rows with exact SymPy equivalence
    n_ok = 0
    n_parsed = 0
    fam_ok: Dict[str, int] = {}
    fam_tot: Dict[str, int] = {}
    ok_samples: List[Dict[str, Any]] = []
    fail_samples: List[Dict[str, Any]] = []

    # Optional breakdowns (1-tok vs multi-tok AND non-zero answer!)
    sub_stats = {
        "1tok": {"n": 0, "ok": 0, "arg_ok": 0},
        "multitok": {"n": 0, "ok": 0, "arg_ok": 0},
        "non_zero": {"n": 0, "ok": 0, "arg_ok": 0},
        "zero_ans": {"n": 0, "ok": 0, "arg_ok": 0},
    }
    n_call_tag = 0
    n_exec_ok = 0
    n_syms_ok = 0
    n_arg_ok = 0

    for i, r in enumerate(rows):
        raw = raw_outputs[i]
        gr = grade_derivation_sympy(raw, r["final_expr"], r["symbols"])
        fam = r["family"]
        fam_tot[fam] = fam_tot.get(fam, 0) + 1
        if gr["ok"]:
            n_ok += 1
            fam_ok[fam] = fam_ok.get(fam, 0) + 1
        if gr["parsed"]:
            n_parsed += 1

        cr = call_records[i]
        arg_ok_i = bool(cr.get("arg_bind_ok", False))
        if use_sympy_tool:
            n_call_tag += int(bool(cr.get("has_call_tag", False)))
            n_exec_ok += int(bool(cr.get("exec_ok", False)))
            n_syms_ok += int(bool(cr.get("syms_present_ok", False)))
            n_arg_ok += int(arg_ok_i)

        if track_ood_breakdowns:
            is_m, _ = _row_is_multitoken_ood(r, tok)
            k_tok = "multitok" if is_m else "1tok"
            sub_stats[k_tok]["n"] += 1
            sub_stats[k_tok]["ok"] += int(gr["ok"])
            sub_stats[k_tok]["arg_ok"] += int(arg_ok_i)

            k_nz = "zero_ans" if str(r["final_expr"]).strip() == "0" else "non_zero"
            sub_stats[k_nz]["n"] += 1
            sub_stats[k_nz]["ok"] += int(gr["ok"])
            sub_stats[k_nz]["arg_ok"] += int(arg_ok_i)

        rec_s = {
            "family": fam,
            "prompt": r["prompt"],
            "expected": r["final_expr"],
            "pred": gr["pred_str"],
            "reason": gr["reason"],
            "raw_gen": raw,
        }
        if use_sympy_tool:
            rec_s["pred_call"] = cr.get("pred_call", "")
            rec_s["gt_call"] = cr.get("gt_call", "")
            rec_s["arg_bind_ok"] = arg_ok_i
            rec_s["exec_ok"] = bool(cr.get("exec_ok", False))
            rec_s["sandbox_result"] = cr.get("result", "")
        if gr["ok"] and len(ok_samples) < 4:
            ok_samples.append(rec_s)
        elif (not gr["ok"]) and len(fail_samples) < 10:
            fail_samples.append(rec_s)

    n = max(1, len(rows))
    out: Dict[str, Any] = {
        "n": len(rows),
        "sympy_acc": round(100.0 * n_ok / n, 1),
        "parse_rate": round(100.0 * n_parsed / n, 1),
        "by_family_pct": {f: round(100.0 * fam_ok.get(f, 0) / max(1, fam_tot[f]), 1) for f in fam_tot},
        "samples_ok": ok_samples,
        "samples_fail": fail_samples,
    }
    if use_sympy_tool:
        out["tool_metrics"] = {
            "call_tag_rate_pct": round(100.0 * n_call_tag / n, 1),
            "sandbox_exec_ok_pct": round(100.0 * n_exec_ok / n, 1),
            "syms_present_ok_pct": round(100.0 * n_syms_ok / n, 1),
            "arg_bind_exact_pct": round(100.0 * n_arg_ok / n, 1),
        }
    if track_ood_breakdowns:
        out["breakdowns"] = {
            k: {
                "n": v["n"],
                "sympy_acc": round(100.0 * v["ok"] / max(1, v["n"]), 1),
                "arg_bind_exact_pct": round(100.0 * v["arg_ok"] / max(1, v["n"]), 1) if use_sympy_tool else None,
            }
            for k, v in sub_stats.items()
        }
    return out


@torch.no_grad()
def evaluate_renaming_consistency_arm(
    model: nn.Module,
    ood_rows: List[Dict[str, Any]],
    tok: CleanRoomTokenizerAdapter,
    device: torch.device,
    use_sympy_tool: bool,
    n_pairs: int = 64,
) -> Dict[str, Any]:
    """Exact 64-pair bijective renaming equivariance `f(pi(x)) == pi(f(x))` across unseen OOD permutations."""
    pairs = _build_renamed_ood_pairs(ood_rows, n_pairs=n_pairs)
    rows_a = [p[0] for p in pairs]
    rows_b = [p[1] for p in pairs]

    def _run_raw(rows: List[Dict[str, Any]]) -> List[str]:
        id_pad = tok.token_to_id("<|pad|>")
        id_end = tok.token_to_id("<END>")
        outs = [""] * len(rows)
        for st in range(0, len(rows), 32):
            ch = rows[st : st + 32]
            seqs = [tok.encode_ids(r["prompt"]) for r in ch]
            if not use_sympy_tool:
                gen = _generate_batch_until(model, seqs, tok, device, (), id_pad, id_end, max_new=128)
                for i in range(len(ch)):
                    outs[st + i] = tok.decode_ids(gen[i])
            else:
                gen1 = _generate_batch_until(model, seqs, tok, device, ("</CALL_SYMPY>",), id_pad, id_end, max_new=144)
                p2_i, p2_s, pre_t, res_t = [], [], [], []
                for i, r in enumerate(ch):
                    t1 = tok.decode_ids(gen1[i])
                    m = re.search(r"<CALL_SYMPY>\s*(.*?)\s*</CALL_SYMPY>", t1, flags=re.DOTALL)
                    if m:
                        ev = execute_sympy_cas_call(m.group(1).strip(), timeout_s=1.0)
                        rb = f"<RES_SYMPY> {ev['result']} </RES_SYMPY>"
                        cut = t1.find("</CALL_SYMPY>") + len("</CALL_SYMPY>")
                        cp = t1[:cut]
                        pre_t.append(cp); res_t.append(rb); p2_i.append(i)
                        p2_s.append(tok.encode_ids(r["prompt"]) + tok.encode_ids(cp) + tok.encode_ids(rb))
                    else:
                        pre_t.append(t1); res_t.append(""); outs[st + i] = t1
                if p2_i:
                    gen2 = _generate_batch_until(model, p2_s, tok, device, (), id_pad, id_end, max_new=88)
                    for k_i, oi in enumerate(p2_i):
                        outs[st + oi] = pre_t[oi] + res_t[oi] + tok.decode_ids(gen2[k_i])
        return outs

    model.eval()
    pa = _run_raw(rows_a)
    pb = _run_raw(rows_b)

    eq_ok = both_correct = n_parsed_both = 0
    for (ra, rb, pi_map), ga, gb in zip(pairs, pa, pb):
        gra = grade_derivation_sympy(ga, ra["final_expr"], ra["symbols"])
        grb = grade_derivation_sympy(gb, rb["final_expr"], rb["symbols"])
        if gra["ok"] and grb["ok"]:
            both_correct += 1
        if gra["parsed"] and grb["parsed"] and gra["pred_str"] and grb["pred_str"]:
            n_parsed_both += 1
            try:
                all_syms = set(ra["symbols"]) | set(rb["symbols"]) | {"S2", "sdotH"}
                loc = {s: sp.Symbol(s, positive=True, real=True) for s in all_syms}
                loc["sqrt"] = sp.sqrt
                ea = sp.sympify(gra["pred_str"].replace("^", "**"), locals=loc)
                eb = sp.sympify(grb["pred_str"].replace("^", "**"), locals=loc)
                sub_d = {loc[k]: loc[v] for k, v in pi_map.items() if k in loc and v in loc}
                ea_pi = ea.xreplace(sub_d)
                ok_eq = bool(sp.simplify(sp.expand(ea_pi - eb)) == 0)
                if not ok_eq and (ea_pi.has(sp.sqrt) or eb.has(sp.sqrt)):
                    ok_eq = bool(sp.simplify(sp.expand(ea_pi**2 - eb**2)) == 0)
                if ok_eq:
                    eq_ok += 1
            except Exception:
                pass

    n_tot = max(1, len(pairs))
    return {
        "n_pairs": len(pairs),
        "parsed_both_pct": round(100.0 * n_parsed_both / n_tot, 1),
        "equivariant_f_pi_eq_pi_f_pct": round(100.0 * eq_ok / n_tot, 1),
        "both_sympy_correct_pct": round(100.0 * both_correct / n_tot, 1),
    }


# =============================================================================
# 4. Arm Training & End-to-End Orchestrator
# =============================================================================

def train_and_eval_arm(
    arm_id: str,
    use_bspan: bool,
    use_sympy_tool: bool,
    base_state: Dict[str, torch.Tensor],
    train_enc: List[Tuple[List[int], List[int], List[int]]],
    ds: Dict[str, List[Dict[str, Any]]],
    vocab_strings: List[str],
    tok: CleanRoomTokenizerAdapter,
    tok_pure: PureByteLevelBPE,
    device: torch.device,
    steps: int = 1600,
    batch_size: int = 16,
    sym_drop_p: float = 0.85,
    eval_n: int = 120,
    rename_n: int = 64,
    seed: int = 3710,
    save_ckpt_paths: Optional[List[str]] = None,
) -> Dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    bb = build_m3ce_model(8192, algo_small=False)
    bb.load_state_dict(base_state, strict=True)
    bb.wy_mode = "seq"

    if use_bspan:
        mdl: nn.Module = O1SpanDetBinding(bb, vocab_strings=vocab_strings, d_u=128, n_slots=16, n_offs=4, code_seed=15371).to(device)
    else:
        mdl = bb.to(device)
    n_p, _ = count_params(mdl)

    # Calibrated smooth warm-start LR + SWA (prevents claim_thresh slot-shift spikes!)
    opt = V32HybridMuonAdamW(mdl, base_lr=0.004 if not use_bspan else 0.005, muon_lr=0.012, wd=0.02)
    opt.muon_params = [(n, p, 1.0 if "w_hop" in n else sc) for (n, p, sc) in opt.muon_params]
    swa = SWAAccumulator()

    # Length-bucketed uniform sampling: sorts indices into 4 length quartiles so short batches avoid pad overhead!
    n_data = len(train_enc)
    sorted_idx = np.argsort([len(x[0]) for x in train_enc])
    buckets = np.array_split(sorted_idx, 4)
    t0 = time.perf_counter()
    tot_toks = 0
    losses: List[float] = []

    print(
        f"\n--- [{arm_id}] params={n_p/1e6:.3f}M | B_span_det={use_bspan} | <CALL_SYMPY>={use_sympy_tool} | "
        f"sym_drop_p={sym_drop_p if use_bspan else 0.0} | steps={steps} ---",
        flush=True,
    )
    mdl.train()
    for step in range(1, steps + 1):
        opt.set_lr_factor(wsd_lr_factor(step - 1, steps, warmup_frac=0.06, quench_start=0.75, min_ratio=0.05))
        bkt = buckets[int(rng.integers(0, len(buckets)))]
        idxs = bkt[rng.integers(0, len(bkt), size=batch_size)]
        b_seqs = [train_enc[int(i)][0] for i in idxs]
        b_msks = [train_enc[int(i)][1] for i in idxs]
        b_syms = [train_enc[int(i)][2] for i in idxs]
        Lmax = max(len(s) for s in b_seqs)

        xb = torch.zeros((batch_size, Lmax - 1), dtype=torch.long, device=device)
        yb = torch.full((batch_size, Lmax - 1), -100, dtype=torch.long, device=device)
        sdrop_in = torch.zeros((batch_size, Lmax - 1), dtype=torch.float32, device=device)
        sdrop_tgt = torch.zeros((batch_size, Lmax - 1), dtype=torch.float32, device=device)

        for bi, (seq, msk, sym_m) in enumerate(zip(b_seqs, b_msks, b_syms)):
            L = len(seq) - 1
            xb[bi, :L] = torch.tensor(seq[:-1], dtype=torch.long, device=device)
            tgt = torch.tensor(seq[1:], dtype=torch.long, device=device)
            am = torch.tensor(msk[1:], dtype=torch.bool, device=device)
            yb[bi, :L] = torch.where(am, tgt, torch.full_like(tgt, -100))
            if use_bspan and sym_drop_p > 0.0 and float(rng.random()) < sym_drop_p:
                sdrop_in[bi, :L] = torch.tensor(sym_m[:-1], dtype=torch.float32, device=device)
                sdrop_tgt[bi, :L] = torch.tensor(sym_m[1:], dtype=torch.float32, device=device) * am.float()
            tot_toks += L

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            if use_bspan:
                out = mdl(xb, K_top=1, sym_drop_mask=sdrop_in, sym_tgt_drop_mask=sdrop_tgt)
                ce = F.cross_entropy(out["logits"].reshape(-1, 8192), yb.reshape(-1), ignore_index=-100)
                loss = ce + 0.50 * out["base_var_pen"] + 0.02 * out["orth_pen"] + 0.08 * out["write_sparse_pen"]
            else:
                out = mdl(xb, K_top=1)
                ce = F.cross_entropy(out["logits"].float().reshape(-1, 8192), yb.reshape(-1), ignore_index=-100)
                loss = ce
        loss.backward()
        torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
        opt.step()
        clamp_m3ce_ext_sp(mdl.backbone if use_bspan else mdl, max_ext_sp=1.0)
        if step >= int(0.85 * steps) and (step % 10 == 0 or step == steps):
            swa.update(mdl)

        lv = float(ce.item())
        losses.append(lv)
        if step == 1 or step % max(1, steps // 8) == 0 or step == steps:
            el = time.perf_counter() - t0
            extra_s = (
                f" pen={float(out['base_var_pen']):.4f} sp={float(out['write_sparse_pen']):.3f} cg={out['copy_gate_mean']:.2f}"
                if use_bspan
                else ""
            )
            print(
                f"    [{arm_id:24s} step {step:4d}/{steps}] ce={lv:.4f}{extra_s} tok/s={tot_toks/max(el,1e-3):.0f} ({el:.1f}s)",
                flush=True,
            )

    # Safe SWA apply (works for both plain `M3c-E` and wrapped `O1SpanDetBinding`, preserving tied embed/readout!)
    if swa.n > 0:
        with torch.no_grad():
            for nm, p in mdl.named_parameters():
                if nm in swa.acc:
                    p.data.copy_((swa.acc[nm] / float(swa.n)).to(device=p.device, dtype=p.dtype))
        bb_ref = mdl.backbone if use_bspan else mdl
        bb_ref.readout.weight = bb_ref.embed.weight
    clamp_m3ce_ext_sp(mdl.backbone if use_bspan else mdl, max_ext_sp=1.0)
    train_wall = round(time.perf_counter() - t0, 1)
    if save_ckpt_paths:
        payload = {"state_dict": {k: v.detach().cpu() for k, v in mdl.state_dict().items()}, "params": int(n_p), "arm_id": arm_id, "seed": seed}
        for cp in save_ckpt_paths:
            os.makedirs(os.path.dirname(os.path.abspath(cp)), exist_ok=True)
            torch.save(payload, cp)
            print(f"  [Saved untracked checkpoint -> {cp}]", flush=True)

    mdl.eval()
    t_ev = time.perf_counter()
    ev_id = evaluate_arm_split(mdl, ds["id_val"][:eval_n], tok, device, use_sympy_tool=use_sympy_tool, batch_size=32, track_ood_breakdowns=False)
    ev_ood_sym = evaluate_arm_split(mdl, ds["ood_symbols"][:eval_n], tok, device, use_sympy_tool=use_sympy_tool, batch_size=32, track_ood_breakdowns=True)
    ev_ood_cmb = evaluate_arm_split(mdl, ds["ood_combos"][:eval_n], tok, device, use_sympy_tool=use_sympy_tool, batch_size=32, track_ood_breakdowns=False)
    ev_rename = evaluate_renaming_consistency_arm(mdl, ds["ood_symbols"], tok, device, use_sympy_tool=use_sympy_tool, n_pairs=rename_n)
    wikir6_after = eval_wikir6_bpb(mdl, tok_pure, device, T_seq=256)
    eval_wall = round(time.perf_counter() - t_ev, 1)

    bd = ev_ood_sym["breakdowns"]
    tm_s = ""
    if use_sympy_tool:
        tm_o = ev_ood_sym["tool_metrics"]
        tm_c = ev_ood_cmb["tool_metrics"]
        tm_s = f" | OOD-ArgBind={tm_o['arg_bind_exact_pct']:.1f}% (exec={tm_o['sandbox_exec_ok_pct']:.1f}%) Combo-ArgBind={tm_c['arg_bind_exact_pct']:.1f}%"
    print(
        f"  ==> [{arm_id}] ID={ev_id['sympy_acc']:.1f}% | OOD-Sym={ev_ood_sym['sympy_acc']:.1f}% "
        f"(1tok={bd['1tok']['sympy_acc']:.1f}%, mtok={bd['multitok']['sympy_acc']:.1f}%, nonZero={bd['non_zero']['sympy_acc']:.1f}%) | "
        f"OOD-Combos={ev_ood_cmb['sympy_acc']:.1f}% | Rename={ev_rename['equivariant_f_pi_eq_pi_f_pct']:.1f}%{tm_s} | "
        f"WikiR6={wikir6_after:.4f} (eval {eval_wall}s)",
        flush=True,
    )

    del mdl, opt
    torch.cuda.empty_cache()

    return {
        "arm_id": arm_id,
        "use_bspan_det": use_bspan,
        "use_sympy_tool": use_sympy_tool,
        "params": int(n_p),
        "readout_tied": True,
        "binding_state_bytes": 32768 if use_bspan else 0,
        "steps": steps,
        "train_wall_s": train_wall,
        "eval_wall_s": eval_wall,
        "train_tok_s": round(tot_toks / max(train_wall, 0.1), 1),
        "final_ce_avg20": round(float(np.mean(losses[-20:])), 4),
        "wikir6_bpb_after": wikir6_after,
        "id_val": ev_id,
        "ood_symbols": ev_ood_sym,
        "ood_combos": ev_ood_cmb,
        "renaming_consistency_64pairs": ev_rename,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-ckpt", type=str, default="")
    ap.add_argument("--steps", type=int, default=1600)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--eval-n", type=int, default=120)
    ap.add_argument("--sym-drop-p", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=3710)
    ap.add_argument("--only-arm2-smoke", action="store_true", help="Quick diagnostic smoke check on Arm 2 only (no overwrite of final JSON)")
    ap.add_argument("--out-dir", type=str, default=os.path.join(_REPO_ROOT, "results", "gpu", "round15_1_local"))
    args = ap.parse_args()

    assert torch.cuda.is_available()
    device = torch.device("cuda")
    os.makedirs(args.out_dir, exist_ok=True)
    t_all = time.perf_counter()

    # Resolve warm-start M3c-E seed-42 checkpoint
    ckpt_candidates = [
        args.base_ckpt,
        os.path.join(args.out_dir, "m3ce_base_s42.pt"),
        "/tmp/m3ce_base_s42.pt",
    ]
    ckpt_path = next((p for p in ckpt_candidates if p and os.path.exists(p)), "")
    assert ckpt_path, f"Missing M3c-E seed-42 base checkpoint! Checked: {ckpt_candidates}"
    base_payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    base_state = base_payload["state_dict"]
    print(f"=== Exp 37B: Fixed `32 KB B_span_det` + General `<CALL_SYMPY>` 3-Arm Ablation | Warm-start: {ckpt_path} ===", flush=True)

    tok_path = os.path.join(_REPO_ROOT, "results", "gpu", "round6", "bpe_8192_tokenizer.json")
    tok = CleanRoomTokenizerAdapter(tok_path)
    tok_pure = PureByteLevelBPE(tok_path)
    vocab_strings = [tok.decode_ids([i]) for i in range(8192)]
    ds = load_or_build_exp35_cached("/tmp/exp35_dataset_4000.json")

    # Programmatic pre-check: 0 false operator-merges on ALL 120 Exp 35 ood_symbols prompts!
    is_id_l, has_sp_l = build_vocab_id_and_space_flags(vocab_strings)
    is_id_t = torch.tensor(is_id_l, dtype=torch.float32)
    has_sp_t = torch.tensor(has_sp_l, dtype=torch.float32)
    false_merges = total_occ = 0
    for row in ds["ood_symbols"]:
        ids = tok.encode_ids(row["prompt"])
        strs = [vocab_strings[i] for i in ids]
        ic = compute_universal_2tok_is_cont(torch.tensor([ids], dtype=torch.long), is_id_t, has_sp_t)[0].tolist()
        syms = set(row["symbols"])
        i = 0
        while i < len(ids):
            if is_id_l[ids[i]] > 0.5:
                j = i + 1
                while j < len(ids) and ic[j] > 0.5:
                    j += 1
                if "".join(strs[i:j]).lstrip(" ") in syms:
                    total_occ += 1
                    if ic[i] > 0.5:
                        false_merges += 1
                i = j
            else:
                i += 1
    print(f"  [Pre-Check] Universal 2-token rule on Exp 35 OOD-Symbols: false operator-merges = {false_merges}/{total_occ}", flush=True)
    assert false_merges == 0, f"False operator merges must be 0, got {false_merges}/{total_occ}"

    # Baseline WikiR6 BPB BEFORE Exp 37B fine-tuning
    bb_chk = build_m3ce_model(8192, algo_small=False).to(device)
    bb_chk.load_state_dict(base_state, strict=True)
    bb_chk.wy_mode = "wy_ieee"
    wikir6_before = eval_wikir6_bpb(bb_chk, tok_pure, device, T_seq=256)
    del bb_chk
    torch.cuda.empty_cache()
    print(f"  [Baseline] Pre-FT `M3c-E` WikiR6 Prose BPB = {wikir6_before:.4f}", flush=True)

    # Encode both datasets once
    train_enc_pure = encode_derivation_rows_with_sym_slots(ds["train"], tok_path, max_len=240)
    train_enc_tool = encode_sympy_tool_rows_with_sym_slots(ds["train"], tok_path, max_len=288)
    print(f"  Encoded Exp 35 train: pure={len(train_enc_pure)} rows | <CALL_SYMPY>={len(train_enc_tool)} rows", flush=True)

    if args.only_arm2_smoke:
        arm2 = train_and_eval_arm(
            "Smoke_Arm2_BspanSymPy", use_bspan=True, use_sympy_tool=True,
            base_state=base_state, train_enc=train_enc_tool, ds=ds,
            vocab_strings=vocab_strings, tok=tok, tok_pure=tok_pure, device=device,
            steps=args.steps, batch_size=args.batch_size, sym_drop_p=args.sym_drop_p,
            eval_n=args.eval_n, rename_n=16, seed=args.seed + 2, save_ckpt_paths=None,
        )
        print("\n[Smoke Arm2 OOD-Sym OK samples]:")
        for s in arm2["ood_symbols"]["samples_ok"][:3]:
            print("  OK:", s["family"], "| call:", s.get("pred_call"), "| pred:", s["pred"], "| exp:", s["expected"])
        print("[Smoke Arm2 OOD-Sym FAIL samples]:")
        for s in arm2["ood_symbols"]["samples_fail"][:5]:
            print("  FAIL:", s["family"], "| call:", s.get("pred_call"), "| gt_call:", s.get("gt_call"), "| res:", s.get("sandbox_result"), "| pred:", s["pred"])
        print("[Smoke Arm2 OOD-Combos FAIL samples]:")
        for s in arm2["ood_combos"]["samples_fail"][:3]:
            print("  C-FAIL:", s["family"], "| call:", s.get("pred_call"), "| gt_call:", s.get("gt_call"))
        return

    # Run all 3 causal arms!
    arm1 = train_and_eval_arm(
        "Arm1_M3cE_BspanDet_NoTool", use_bspan=True, use_sympy_tool=False,
        base_state=base_state, train_enc=train_enc_pure, ds=ds,
        vocab_strings=vocab_strings, tok=tok, tok_pure=tok_pure, device=device,
        steps=args.steps, batch_size=args.batch_size, sym_drop_p=args.sym_drop_p,
        eval_n=args.eval_n, seed=args.seed + 1, save_ckpt_paths=None,
    )
    arm2_ckpts = [
        "/tmp/m3ce_bspan_sympy_s42.pt",
        os.path.join(args.out_dir, "m3ce_bspan_sympy_s42.pt"),
    ]
    arm2 = train_and_eval_arm(
        "Arm2_M3cE_BspanDet_SymPy", use_bspan=True, use_sympy_tool=True,
        base_state=base_state, train_enc=train_enc_tool, ds=ds,
        vocab_strings=vocab_strings, tok=tok, tok_pure=tok_pure, device=device,
        steps=args.steps, batch_size=args.batch_size, sym_drop_p=args.sym_drop_p,
        eval_n=args.eval_n, seed=args.seed + 2, save_ckpt_paths=arm2_ckpts,
    )
    arm3 = train_and_eval_arm(
        "Arm3_M3cE_NoBspan_SymPy", use_bspan=False, use_sympy_tool=True,
        base_state=base_state, train_enc=train_enc_tool, ds=ds,
        vocab_strings=vocab_strings, tok=tok, tok_pure=tok_pure, device=device,
        steps=args.steps, batch_size=args.batch_size, sym_drop_p=0.0,
        eval_n=args.eval_n, seed=args.seed + 3, save_ckpt_paths=None,
    )

    # Opus Idea #4 Pass / Kill Gate (on Arm 2)
    a2_ood_combos = arm2["ood_combos"]["sympy_acc"]
    a2_ood_argbind = arm2["ood_symbols"]["tool_metrics"]["arg_bind_exact_pct"]
    a2_ood_e2e = arm2["ood_symbols"]["sympy_acc"]
    a2_rename = arm2["renaming_consistency_64pairs"]["equivariant_f_pi_eq_pi_f_pct"]
    opus_bars = {
        "ood_combos_ge_90": bool(a2_ood_combos >= 90.0),
        "ood_sym_arg_bind_ge_95": bool(a2_ood_argbind >= 95.0),
        "ood_sym_e2e_ge_85": bool(a2_ood_e2e >= 85.0),
        "rename_equiv_ge_90": bool(a2_rename >= 90.0),
    }
    if all(opus_bars.values()):
        verdict = "PASS_ALL_4_OPUS_IDEA4_BARS"
    elif a2_ood_combos < 70.0 or a2_ood_argbind < 70.0:
        verdict = "KILL_OR_DIAGNOSE (<70% OOD-Combos or <70% OOD-ArgBind; inspect 10 failure traces)"
    else:
        verdict = f"PARTIAL_PASS ({sum(opus_bars.values())}/4 bars; inspect failure traces before Round 15.1c)"

    wall_s = round(time.perf_counter() - t_all, 1)
    peak_vram = round(torch.cuda.max_memory_allocated() / (1024.0 ** 2), 1)

    print("\n================ EXP 37B 3-ARM CAUSAL ABLATION SUMMARY ================", flush=True)
    for a in (arm1, arm2, arm3):
        bd = a["ood_symbols"]["breakdowns"]
        ab = a["ood_symbols"]["tool_metrics"]["arg_bind_exact_pct"] if a["use_sympy_tool"] else None
        ex = a["ood_symbols"]["tool_metrics"]["sandbox_exec_ok_pct"] if a["use_sympy_tool"] else None
        ab_s = f" | ArgBind={ab:5.1f}% Exec={ex:5.1f}%" if ab is not None else " | (no tool)"
        print(
            f"  {a['arm_id']:26s} | ID={a['id_val']['sympy_acc']:5.1f}% | "
            f"OOD-Sym={a['ood_symbols']['sympy_acc']:5.1f}% (1t={bd['1tok']['sympy_acc']:5.1f}%, mt={bd['multitok']['sympy_acc']:5.1f}%, nz={bd['non_zero']['sympy_acc']:5.1f}%) | "
            f"Combos={a['ood_combos']['sympy_acc']:5.1f}% | Rename={a['renaming_consistency_64pairs']['equivariant_f_pi_eq_pi_f_pct']:5.1f}%{ab_s} | "
            f"WikiR6={wikir6_before:.4f}->{a['wikir6_bpb_after']:.4f}",
            flush=True,
        )
    print(f"  Opus Idea #4 Bars: {opus_bars} -> {verdict}", flush=True)

    summary = {
        "experiment": "round15_1b_exp37b_bspan_det_and_sympy_tool",
        "hardware": f"{torch.cuda.get_device_name(0)} (SM 8.9)",
        "base_ckpt_used": os.path.basename(ckpt_path),
        "universal_2tok_audit": {"false_operator_merges": false_merges, "total_ood_occurrences": total_occ},
        "wikir6_bpb_before_ft": wikir6_before,
        "arms": {
            "arm1_bspan_no_tool": arm1,
            "arm2_bspan_sympy_tool": arm2,
            "arm3_no_bspan_sympy_tool": arm3,
        },
        "causal_deltas": {
            "arm2_minus_arm3_ood_sym_e2e_pts": round(arm2["ood_symbols"]["sympy_acc"] - arm3["ood_symbols"]["sympy_acc"], 1),
            "arm2_minus_arm3_ood_sym_argbind_pts": round(
                arm2["ood_symbols"]["tool_metrics"]["arg_bind_exact_pct"] - arm3["ood_symbols"]["tool_metrics"]["arg_bind_exact_pct"], 1
            ),
            "arm2_minus_arm3_ood_sym_multitok_pts": round(
                arm2["ood_symbols"]["breakdowns"]["multitok"]["sympy_acc"] - arm3["ood_symbols"]["breakdowns"]["multitok"]["sympy_acc"], 1
            ),
            "arm2_minus_arm1_ood_combos_pts": round(arm2["ood_combos"]["sympy_acc"] - arm1["ood_combos"]["sympy_acc"], 1),
        },
        "opus_idea4_bars": opus_bars,
        "opus_idea4_verdict": verdict,
        "peak_vram_mb": peak_vram,
        "wall_s": wall_s,
    }
    jp = os.path.join(args.out_dir, "exp37b_bspan_det_and_sympy_tool.json")
    with open(jp, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    rec = make_receipt_v2(
        sprint="round15_1_v4_lock_and_sympy_cas",
        experiment="round15_1b_exp37b_bspan_det_and_sympy_tool",
        env="local_pc_rtx4060_sm89_8m_bspan_det_sympy_3arm",
        model="M3c-E_O1SpanDetBinding_32KB_SymPyCAS",
        seed=args.seed,
        params_neural=arm2["params"],
        train_seq_len=256,
        K_train=1,
        steps=args.steps,
        wall_clock_s=wall_s,
        tokens_per_sec_train=arm2["train_tok_s"],
        peak_vram_mb=peak_vram,
        metrics={
            "wikir6_bpb_before_ft": wikir6_before,
            "arm1_id_val_acc": arm1["id_val"]["sympy_acc"],
            "arm1_ood_sym_acc": arm1["ood_symbols"]["sympy_acc"],
            "arm1_ood_sym_multitok_acc": arm1["ood_symbols"]["breakdowns"]["multitok"]["sympy_acc"],
            "arm1_ood_sym_nonzero_acc": arm1["ood_symbols"]["breakdowns"]["non_zero"]["sympy_acc"],
            "arm1_ood_combos_acc": arm1["ood_combos"]["sympy_acc"],
            "arm1_rename_equiv_pct": arm1["renaming_consistency_64pairs"]["equivariant_f_pi_eq_pi_f_pct"],
            "arm1_wikir6_bpb_after": arm1["wikir6_bpb_after"],
            "arm2_id_val_acc": arm2["id_val"]["sympy_acc"],
            "arm2_ood_sym_acc": arm2["ood_symbols"]["sympy_acc"],
            "arm2_ood_sym_1tok_acc": arm2["ood_symbols"]["breakdowns"]["1tok"]["sympy_acc"],
            "arm2_ood_sym_multitok_acc": arm2["ood_symbols"]["breakdowns"]["multitok"]["sympy_acc"],
            "arm2_ood_sym_nonzero_acc": arm2["ood_symbols"]["breakdowns"]["non_zero"]["sympy_acc"],
            "arm2_ood_sym_argbind_pct": arm2["ood_symbols"]["tool_metrics"]["arg_bind_exact_pct"],
            "arm2_ood_sym_exec_ok_pct": arm2["ood_symbols"]["tool_metrics"]["sandbox_exec_ok_pct"],
            "arm2_ood_combos_acc": arm2["ood_combos"]["sympy_acc"],
            "arm2_rename_equiv_pct": arm2["renaming_consistency_64pairs"]["equivariant_f_pi_eq_pi_f_pct"],
            "arm2_wikir6_bpb_after": arm2["wikir6_bpb_after"],
            "arm3_id_val_acc": arm3["id_val"]["sympy_acc"],
            "arm3_ood_sym_acc": arm3["ood_symbols"]["sympy_acc"],
            "arm3_ood_sym_multitok_acc": arm3["ood_symbols"]["breakdowns"]["multitok"]["sympy_acc"],
            "arm3_ood_sym_nonzero_acc": arm3["ood_symbols"]["breakdowns"]["non_zero"]["sympy_acc"],
            "arm3_ood_sym_argbind_pct": arm3["ood_symbols"]["tool_metrics"]["arg_bind_exact_pct"],
            "arm3_ood_combos_acc": arm3["ood_combos"]["sympy_acc"],
            "arm3_rename_equiv_pct": arm3["renaming_consistency_64pairs"]["equivariant_f_pi_eq_pi_f_pct"],
            "arm3_wikir6_bpb_after": arm3["wikir6_bpb_after"],
        },
        physics_audit={
            "binding_state_bytes": 32768,
            "readout_tied": True,
            "zero_sigma_mask_at_inference": True,
            "universal_2tok_false_merges": false_merges,
            "opus_idea4_bars_passed": f"{sum(opus_bars.values())}/{len(opus_bars)}",
            "opus_idea4_verdict": verdict,
        },
        extra={"summary_json": "results/gpu/round15_1_local/exp37b_bspan_det_and_sympy_tool.json"},
    )
    rp = os.path.join(args.out_dir, "exp37b_bspan_det_and_sympy_tool.result_v2.json")
    save_receipt_v2(rec, rp)
    ok, errs = validate_receipt_v2(rp)
    assert ok and not errs, f"Exp 37B receipt invalid: {errs}"
    print(f"\n=== [Exp 37B DONE in {wall_s}s] Receipt VALID -> {rp} ===", flush=True)


if __name__ == "__main__":
    main()
