"""
Round 15 (`Exp 36C` Task 3) — Unified `32 KB` Multi-Token `(role, offset)` Span + Fock Binding (`B_span`) on `Exp 35`
=====================================================================================================================
Tests `O1SpanFockBinding` (`B_span`, `32 KB` `O(1)` state = `256 x 32` FP32 = `8` role/Fock slots x `4` subword offsets,
TIED readout `~8.053M` params, ZERO `Sigma` mask at inference!) on `M3d_v4_final` across the exact `4,000` `Exp 35`
SymPy derivations (`cloud_lab/exp35_sympy_derivation_dataset.py`):

  - Evaluates `id_val (120)`, `ood_symbols (120)` WITH explicit **`1-token` vs `multi-token` BPE symbol breakdown**,
    `ood_combos (120)`, AND **`64`-pair Renaming Consistency `f(pi(x)) == pi(f(x))`** across strictly unseen
    OOD variable permutations!
  - Saves untracked trained checkpoint to `/tmp/m3d_bspan_s42.pt` (NEVER git-added!) for Task 36C-4 (`Best-of-N`!).

Outputs (strictly inside `results/gpu/round15_v4_local/`):
  - `results/gpu/round15_v4_local/exp36c_task3_span_fock_binding.json`
  - `results/gpu/round15_v4_local/exp36c_task3_span_fock_binding.result_v2.json`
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
from cloud_lab.colab.run_exp35_48m_derivation_crucible_colab import evaluate_derivation_split  # noqa: E402
from cloud_lab.colab.run_round11_48m_v3_colab import CleanRoomTokenizerAdapter, wsd_lr_factor  # noqa: E402
from cloud_lab.exp35_sympy_derivation_dataset import (  # noqa: E402
    OOD_COEFF,
    OOD_COORD,
    OOD_MASS,
    OOD_VECS,
    grade_derivation_sympy,
)
from cloud_lab.receipt_v2 import make_receipt_v2, save_receipt_v2, validate_receipt_v2  # noqa: E402
from gpu_lab.exp28_round14_track14c_c3a_gate import V32HybridMuonAdamW  # noqa: E402
from gpu_lab.exp36b_phase3_ood_binding_crucible import (  # noqa: E402
    encode_derivation_rows_with_sym_slots,
    load_or_build_exp35_cached,
)
from gpu_lab.models_spinor_v4_r15c import (  # noqa: E402
    O1SpanFockBinding,
    build_m3d_model,
)


def _row_is_multitoken_ood(row: Dict[str, Any], tok: CleanRoomTokenizerAdapter) -> Tuple[bool, int]:
    """Classify whether an `ood_symbols` row's answer contains any multi-token BPE variable symbol."""
    ans_txt = str(row["final_expr"])
    max_sub = 1
    for sy in row.get("symbols", []):
        sy_s = str(sy)
        if sy_s in ("S2", "sdotH"):
            continue
        if re.search(rf"(?<![A-Za-z0-9_]){re.escape(sy_s)}(?![A-Za-z0-9_])", ans_txt):
            n_sub = len(tok.encode_ids(sy_s))
            if n_sub > max_sub:
                max_sub = n_sub
    return (max_sub > 1), max_sub


@torch.no_grad()
def evaluate_ood_with_token_breakdown(
    model: nn.Module,
    rows: List[Dict[str, Any]],
    tok: CleanRoomTokenizerAdapter,
    device: torch.device,
    max_new: int = 112,
    batch_size: int = 24,
) -> Dict[str, Any]:
    """Evaluate `ood_symbols` and split exact SymPy accuracy into `1-token` vs `multi-token` answer symbols!"""
    base_res = evaluate_derivation_split(model, rows, tok, device, max_new=max_new, batch_size=batch_size, K_top=1)

    # Re-generate/grade per-row? Avoid double compute: run quick split-partitioned eval on 1-tok vs multi-tok subsets!
    rows_1tok, rows_mtok = [], []
    for r in rows:
        is_m, _ = _row_is_multitoken_ood(r, tok)
        if is_m:
            rows_mtok.append(r)
        else:
            rows_1tok.append(r)
    ev_1 = evaluate_derivation_split(model, rows_1tok, tok, device, max_new=max_new, batch_size=batch_size, K_top=1) if rows_1tok else {"n": 0, "sympy_acc": 0.0, "by_family_pct": {}}
    ev_m = evaluate_derivation_split(model, rows_mtok, tok, device, max_new=max_new, batch_size=batch_size, K_top=1) if rows_mtok else {"n": 0, "sympy_acc": 0.0, "by_family_pct": {}}
    base_res["breakdown_1tok_vs_multitok"] = {
        "n_1tok": ev_1["n"],
        "sympy_acc_1tok": ev_1["sympy_acc"],
        "by_fam_1tok": ev_1.get("by_family_pct", {}),
        "n_multitok": ev_m["n"],
        "sympy_acc_multitok": ev_m["sympy_acc"],
        "by_fam_multitok": ev_m.get("by_family_pct", {}),
    }
    return base_res


def _build_renamed_ood_pairs(ood_rows: List[Dict[str, Any]], n_pairs: int = 64, seed: int = 3639) -> List[Tuple[Dict[str, Any], Dict[str, Any], Dict[str, str]]]:
    """Create `64` exact bijective symbol-renaming pairs `(row_a, row_b = pi(row_a), pi_map)` strictly inside
    unseen OOD symbol alphabets to test exact equivariance `f(pi(x)) == pi(f(x))`!
    """
    rng = np.random.default_rng(seed)
    pairs = []
    # Disjoint bijective swap pools within OOD symbols
    swap_tables = {
        "y": "w", "w": "y", "u": "xi", "xi": "u",
        "ydot": "wdot", "wdot": "ydot", "ydd": "wdd", "wdd": "ydd",
        "mu": "m0", "m0": "mu",
        "kap": "lam", "lam": "gam", "gam": "kap",
        "D": "Q", "Q": "D", "K0": "eta", "eta": "zeta", "zeta": "K0",
        "L0": "X0", "X0": "R0", "R0": "L0", "H0": "D0", "D0": "H0",
        "E0": "W0", "W0": "E0", "u_s": "w_s", "w_s": "u_s",
        "u_vec": "w_vec", "w_vec": "psi", "psi": "phi", "phi": "u_vec",
        "J": "K", "K": "W", "W": "J",
    }
    for r in ood_rows[:n_pairs]:
        syms = [str(s) for s in r["symbols"] if str(s) not in ("S2", "sdotH")]
        pi_map = {s: swap_tables.get(s, s) for s in syms}
        # Avoid collisions within same problem
        if len(set(pi_map.values())) != len(pi_map):
            continue

        def _apply_pi(txt: str) -> str:
            # Simultaneous whole-word + differential `d{s}` substitution via single-pass regex!
            keys = sorted(pi_map.keys(), key=len, reverse=True)
            pat = re.compile(r"(?<![A-Za-z0-9_])(d?)(" + "|".join(re.escape(k) for k in keys) + r")(?![A-Za-z0-9_])")
            return pat.sub(lambda m: m.group(1) + pi_map[m.group(2)], txt)

        r2 = dict(r)
        r2["prompt"] = _apply_pi(r["prompt"])
        r2["final_expr"] = _apply_pi(r["final_expr"])
        r2["symbols"] = [pi_map.get(str(s), str(s)) for s in r["symbols"]]
        pairs.append((r, r2, pi_map))
    return pairs[:n_pairs]


@torch.no_grad()
def evaluate_renaming_consistency(
    model: nn.Module,
    ood_rows: List[Dict[str, Any]],
    tok: CleanRoomTokenizerAdapter,
    device: torch.device,
    n_pairs: int = 64,
    max_new: int = 112,
) -> Dict[str, Any]:
    """Measure exact renaming equivariance `f(pi(x)) == pi(f(x))` across `64` unseen OOD pairs!"""
    pairs = _build_renamed_ood_pairs(ood_rows, n_pairs=n_pairs)
    rows_a = [p[0] for p in pairs]
    rows_b = [p[1] for p in pairs]

    def _gen_all(rows: List[Dict[str, Any]]) -> List[str]:
        id_pad = tok.token_to_id("<|pad|>")
        id_end = tok.token_to_id("<END>")
        preds = [""] * len(rows)
        for st in range(0, len(rows), 24):
            ch = rows[st : st + 24]
            seqs = [tok.encode_ids(r["prompt"]) for r in ch]
            gen_only = [[] for _ in ch]
            done = [False] * len(ch)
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
            for i in range(len(ch)):
                preds[st + i] = tok.decode_ids(gen_only[i])
        return preds

    model.eval()
    pa = _gen_all(rows_a)
    pb = _gen_all(rows_b)

    eq_ok = 0
    both_correct = 0
    n_parsed_both = 0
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
                ea = sp.sympify(gra["pred_str"].replace("^", "**"), locals=loc)
                eb = sp.sympify(grb["pred_str"].replace("^", "**"), locals=loc)
                # Apply pi_map to ea and check symbolic equality with eb!
                sub_d = {loc[k]: loc[v] for k, v in pi_map.items() if k in loc and v in loc}
                ea_pi = ea.xreplace(sub_d)
                if sp.simplify(ea_pi - eb) == 0:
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1600)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--eval-n", type=int, default=120)
    ap.add_argument("--sym-drop-p", type=float, default=0.90)
    ap.add_argument("--seed", type=int, default=3632)
    ap.add_argument("--save-ckpt", type=str, default="/tmp/m3d_bspan_s42.pt")
    ap.add_argument("--out-dir", type=str, default=os.path.join(_REPO_ROOT, "results", "gpu", "round15_v4_local"))
    args = ap.parse_args()

    assert torch.cuda.is_available()
    device = torch.device("cuda")
    os.makedirs(args.out_dir, exist_ok=True)
    t_all = time.perf_counter()

    tok_path = os.path.join(_REPO_ROOT, "results", "gpu", "round6", "bpe_8192_tokenizer.json")
    tok = CleanRoomTokenizerAdapter(tok_path)
    vocab_strings = [tok.decode_ids([i]) for i in range(8192)]
    ds = load_or_build_exp35_cached("/tmp/exp35_dataset_4000.json")
    train_enc = encode_derivation_rows_with_sym_slots(ds["train"], tok_path, max_len=224)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    bb = build_m3d_model(8192, algo_small=False)
    bb.wy_mode = "seq"
    mdl = O1SpanFockBinding(bb, vocab_strings=vocab_strings, d_u=256, n_slots=8, n_offs=4, code_seed=15367).to(device)
    n_p, _ = count_params(mdl)

    opt = V32HybridMuonAdamW(mdl, base_lr=0.012, muon_lr=0.025, wd=0.02)
    opt.muon_params = [(n, p, 1.0 if "w_hop" in n else sc) for (n, p, sc) in opt.muon_params]
    rng = np.random.default_rng(args.seed)
    n_data = len(train_enc)
    t0 = time.perf_counter()
    tot_toks = 0
    losses: List[float] = []

    print(
        f"=== Exp 36C Task 3: 32 KB `O1SpanFockBinding` (`B_span`, 8x4 slots, TIED readout, ZERO Sigma mask) "
        f"on `M3d_v4_final` ({n_p/1e6:.3f}M, {args.steps} steps) ===",
        flush=True,
    )
    mdl.train()
    for step in range(1, args.steps + 1):
        opt.set_lr_factor(wsd_lr_factor(step - 1, args.steps, warmup_frac=0.06, quench_start=0.75, min_ratio=0.05))
        idxs = rng.integers(0, n_data, size=args.batch_size)
        b_seqs = [train_enc[int(i)][0] for i in idxs]
        b_msks = [train_enc[int(i)][1] for i in idxs]
        b_syms = [train_enc[int(i)][2] for i in idxs]
        Lmax = max(len(s) for s in b_seqs)

        xb = torch.zeros((args.batch_size, Lmax - 1), dtype=torch.long, device=device)
        yb = torch.full((args.batch_size, Lmax - 1), -100, dtype=torch.long, device=device)
        sdrop_in = torch.zeros((args.batch_size, Lmax - 1), dtype=torch.float32, device=device)
        sdrop_tgt = torch.zeros((args.batch_size, Lmax - 1), dtype=torch.float32, device=device)

        for bi, (seq, msk, sym_m) in enumerate(zip(b_seqs, b_msks, b_syms)):
            L = len(seq) - 1
            xb[bi, :L] = torch.tensor(seq[:-1], dtype=torch.long, device=device)
            tgt = torch.tensor(seq[1:], dtype=torch.long, device=device)
            am = torch.tensor(msk[1:], dtype=torch.bool, device=device)
            yb[bi, :L] = torch.where(am, tgt, torch.full_like(tgt, -100))
            if float(rng.random()) < args.sym_drop_p:
                sdrop_in[bi, :L] = torch.tensor(sym_m[:-1], dtype=torch.float32, device=device)
                sdrop_tgt[bi, :L] = torch.tensor(sym_m[1:], dtype=torch.float32, device=device) * am.float()
            tot_toks += L

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = mdl(xb, K_top=1, sym_drop_mask=sdrop_in, sym_tgt_drop_mask=sdrop_tgt)
            ce = F.cross_entropy(out["logits"].reshape(-1, 8192), yb.reshape(-1), ignore_index=-100)
            loss = ce + 0.50 * out["base_var_pen"] + 0.02 * out["orth_pen"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
        opt.step()

        lv = float(ce.item())
        losses.append(lv)
        if step == 1 or step % max(1, args.steps // 8) == 0 or step == args.steps:
            el = time.perf_counter() - t0
            print(
                f"    [M3d+B_span step {step:4d}/{args.steps}] ce={lv:.4f} pen={float(out['base_var_pen']):.4f} "
                f"orth={float(out['orth_pen']):.4f} copy_g={out['copy_gate_mean']:.2f} tok/s={tot_toks/max(el,1e-3):.0f} ({el:.1f}s)",
                flush=True,
            )

    train_wall = round(time.perf_counter() - t0, 1)
    # Save UNTRACKED checkpoint locally in /tmp for Task 36C-4 (NEVER git-added!)
    torch.save({"state_dict": mdl.state_dict(), "params": int(n_p), "seed": args.seed}, args.save_ckpt)
    print(f"  [Saved untracked local checkpoint -> {args.save_ckpt}]", flush=True)

    mdl.eval()
    ev_id = evaluate_derivation_split(mdl, ds["id_val"][: args.eval_n], tok, device, max_new=112, batch_size=24, K_top=1)
    ev_ood_sym = evaluate_ood_with_token_breakdown(mdl, ds["ood_symbols"][: args.eval_n], tok, device, max_new=112, batch_size=24)
    ev_ood_cmb = evaluate_derivation_split(mdl, ds["ood_combos"][: args.eval_n], tok, device, max_new=112, batch_size=24, K_top=1)
    ev_rename = evaluate_renaming_consistency(mdl, ds["ood_symbols"], tok, device, n_pairs=64, max_new=112)

    wall_s = round(time.perf_counter() - t_all, 1)
    peak_vram = round(torch.cuda.max_memory_allocated() / (1024.0 ** 2), 1)
    bd = ev_ood_sym["breakdown_1tok_vs_multitok"]

    print(
        f"\n  [M3d + 32KB B_span] params={n_p/1e6:.3f}M (TIED!) | "
        f"ID={ev_id['sympy_acc']:5.1f}% | OOD-Sym={ev_ood_sym['sympy_acc']:5.1f}% "
        f"(1-tok={bd['sympy_acc_1tok']:5.1f}% [n={bd['n_1tok']}], multi-tok={bd['sympy_acc_multitok']:5.1f}% [n={bd['n_multitok']}]) | "
        f"OOD-Combos={ev_ood_cmb['sympy_acc']:5.1f}% | Rename f(pi x)=pi f(x)={ev_rename['equivariant_f_pi_eq_pi_f_pct']:5.1f}%",
        flush=True,
    )
    print(f"  OOD-Sym by family: {ev_ood_sym['by_family_pct']}", flush=True)

    summary = {
        "experiment": "round15_exp36c_task3_span_fock_binding",
        "hardware": f"{torch.cuda.get_device_name(0)} (SM 8.9)",
        "backbone": "M3d_v4_final",
        "readout_tied": True,
        "params": int(n_p),
        "binding_state_bytes": 32768,
        "slots_x_offsets": "8x4",
        "zero_sigma_mask_at_inference": True,
        "sym_drop_p_train": args.sym_drop_p,
        "steps": args.steps,
        "train_wall_s": train_wall,
        "train_tok_s": round(tot_toks / max(train_wall, 0.1), 1),
        "id_val": ev_id,
        "ood_symbols": ev_ood_sym,
        "ood_combos": ev_ood_cmb,
        "renaming_consistency_64pairs": ev_rename,
        "peak_vram_mb": peak_vram,
        "wall_s": wall_s,
    }
    jp = os.path.join(args.out_dir, "exp36c_task3_span_fock_binding.json")
    with open(jp, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    rec = make_receipt_v2(
        sprint="round15_exp36c_v4_lock",
        experiment="round15_exp36c_task3_span_fock_binding",
        env="local_pc_rtx4060_sm89_8m_bspan_32kb",
        model="M3d_v4_final_O1SpanFockBinding_32KB_tied",
        seed=args.seed,
        params_neural=int(n_p),
        train_seq_len=224,
        K_train=1,
        steps=args.steps,
        wall_clock_s=wall_s,
        tokens_per_sec_train=summary["train_tok_s"],
        peak_vram_mb=peak_vram,
        metrics={
            "id_val_sympy_acc": ev_id["sympy_acc"],
            "ood_symbols_sympy_acc": ev_ood_sym["sympy_acc"],
            "ood_symbols_1tok_acc": bd["sympy_acc_1tok"],
            "ood_symbols_multitok_acc": bd["sympy_acc_multitok"],
            "ood_combos_sympy_acc": ev_ood_cmb["sympy_acc"],
            "rename_equivariance_pct": ev_rename["equivariant_f_pi_eq_pi_f_pct"],
            "rename_both_correct_pct": ev_rename["both_sympy_correct_pct"],
            "ood_work_energy_pct": ev_ood_sym["by_family_pct"]["work_energy"],
            "ood_euler_lagrange_pct": ev_ood_sym["by_family_pct"]["euler_lagrange"],
            "ood_energy_conserv_pct": ev_ood_sym["by_family_pct"]["energy_conserv"],
            "ood_cross_llg_pct": ev_ood_sym["by_family_pct"]["cross_llg"],
        },
        physics_audit={
            "binding_state_bytes": 32768,
            "readout_tied": True,
            "zero_sigma_mask_at_inference": True,
            "breaks_14p1_exp35_bar": bool(ev_ood_sym["sympy_acc"] > 14.1),
        },
        extra={"summary_json": "results/gpu/round15_v4_local/exp36c_task3_span_fock_binding.json"},
    )
    rp = os.path.join(args.out_dir, "exp36c_task3_span_fock_binding.result_v2.json")
    save_receipt_v2(rec, rp)
    ok, errs = validate_receipt_v2(rp)
    assert ok and not errs, f"Task 36C-3 receipt invalid: {errs}"
    print(f"\n=== [Task 36C-3 DONE in {wall_s}s] Receipt VALID -> {rp} ===", flush=True)


if __name__ == "__main__":
    main()
