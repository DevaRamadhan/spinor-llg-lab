"""
Round 15 (`Exp 36B` Phase 3) — `8M` OOD Variable-Binding Crucible on `Exp 35` (`4,000` SymPy Derivations)
===========================================================================================================
Tests whether our Full-Vocab `O(1)` Role-Filler Binding Memory `B` (`16 KB` state, ZERO `Sigma` mask at
inference!) breaks the `14.1%` `Exp 35` `OOD-Symbols` ceiling on the winning `~8.0M` `Spinor v4` backbone:

  - **Arm (A) `v4_no_B`**           : Winning `~8.0M` `Spinor v4` backbone without binding memory `B`
  - **Arm (B) `v4_fullvocab_B`**    : `Spinor v4` + Full-Vocab `O(1)` Role-Filler Binding Memory `B`
                                      (`U in R^{8192 x 256}`, `B in R^{256 x 16}`, `16 KB` state, ZERO `Sigma`
                                      mask at inference! Trained with stochastic variable-slot embedding dropout
                                      so the backbone learns to route arbitrary variables through `B` while
                                      keeping full embeddings/semantics at inference!)
  - **Arm (C) `v4_hard_sigma_B`**   : Opus Hard-`Sigma`-Mask `B` ceiling (writes/copies restricted to explicit
                                      symbol token set `Sigma` covering single/subword symbol tokens)

Dataset & Grader: EXACT `cloud_lab/exp35_sympy_derivation_dataset.py` (`build_exp35_dataset(4000, 120, 120, 120)`
+ exact SymPy symbolic equivalence `grade_derivation_sympy`) across `id_val`, `ood_symbols`, and `ood_combos`!

Outputs (strictly inside `results/gpu/round15_v4_local/`):
  - `results/gpu/round15_v4_local/exp36b_phase3_ood_binding_crucible.json`
  - `results/gpu/round15_v4_local/exp36b_phase3_ood_binding_crucible.result_v2.json`
"""

from __future__ import annotations
import argparse
import json
import math
import os
import re
import sys
import time
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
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
    OOD_ACC,
    OOD_COEFF,
    OOD_COORD,
    OOD_MASS,
    OOD_VECS,
    OOD_VEL,
    TRAIN_ACC,
    TRAIN_COEFF,
    TRAIN_COORD,
    TRAIN_MASS,
    TRAIN_VECS,
    TRAIN_VEL,
    build_exp35_dataset,
)
from cloud_lab.receipt_v2 import make_receipt_v2, save_receipt_v2, validate_receipt_v2  # noqa: E402
from gpu_lab.exp28_round14_track14c_c3a_gate import V32HybridMuonAdamW  # noqa: E402
from gpu_lab.models_spinor_v4 import (  # noqa: E402
    O1RoleFillerBindingWrapper,
    SpinorV4LM,
    build_phase2_model,
)


def _find_subseq_positions(seq: List[int], sub: List[int]) -> List[int]:
    if not sub or len(sub) > len(seq):
        return []
    out: List[int] = []
    n = len(sub)
    for i in range(len(seq) - n + 1):
        if seq[i : i + n] == sub:
            out.extend(range(i, i + n))
    return out


def encode_derivation_rows_with_sym_slots(
    rows: List[Dict[str, Any]],
    tok_path: str,
    max_len: int = 224,
) -> List[Tuple[List[int], List[int], List[int]]]:
    """Encode `(prompt + solution)` into `(token_ids, sol_mask, sym_slot_mask)` using EXACT character-offset
    word-boundary alignment (`\\b{sym}\\b` and differential `d{sym}`) so English words like 'derive' are NEVER
    falsely masked!
    """
    from tokenizers import Tokenizer
    raw_tok = Tokenizer.from_file(tok_path)
    encoded: List[Tuple[List[int], List[int], List[int]]] = []
    for r in rows:
        p_txt = r["prompt"]
        s_txt = r["solution"]
        p_enc = raw_tok.encode(p_txt)
        s_enc = raw_tok.encode(s_txt)
        p_ids = list(p_enc.ids)
        s_ids = list(s_enc.ids)
        full = (p_ids + s_ids)[:max_len]
        sol_mask = ([0] * len(p_ids) + [1] * len(s_ids))[:max_len]

        # Exact character-span matching in prompt & solution separately (matches token boundary cleanly!)
        row_syms = [str(sy) for sy in r.get("symbols", []) if str(sy) not in ("S2", "sdotH")]
        pats = []
        for sy in sorted(set(row_syms), key=len, reverse=True):
            esc = re.escape(sy)
            # Match whole-word variable `sy` OR differential `d{sy}` (e.g. `dx`, `dy`, `dL/dv`, `dL/dq`)
            pats.append(re.compile(rf"(?<![A-Za-z0-9_]){esc}(?![A-Za-z0-9_])"))
            pats.append(re.compile(rf"(?<![A-Za-z0-9_])d({esc})(?![A-Za-z0-9_])"))

        def _mark_text_spans(txt: str, offsets: List[Tuple[int, int]]) -> List[int]:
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
                # Strip leading whitespace from BPE token span before checking overlap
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

        sym_pos = (_mark_text_spans(p_txt, list(p_enc.offsets)) + _mark_text_spans(s_txt, list(s_enc.offsets)))[:max_len]
        if sum(sol_mask[1:]) > 0:
            encoded.append((full, sol_mask, sym_pos))
    return encoded


def load_or_build_exp35_cached(cache_path: str = "/tmp/exp35_dataset_4000.json") -> Dict[str, List[Dict[str, Any]]]:
    if os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8") as f:
            return json.load(f)
    ds = build_exp35_dataset(n_train=4000, n_id_val=120, n_ood_sym=120, n_ood_combo=120, seed=3500)
    # Convert numpy string scalars cleanly before JSON dump
    clean = {
        sp_k: [
            {k: ([str(x) for x in v] if k == "symbols" else v) for k, v in row.items()}
            for row in rows
        ]
        for sp_k, rows in ds.items()
    }
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(clean, f)
    return clean


def collect_hard_sigma_token_ids(tok: CleanRoomTokenizerAdapter) -> List[int]:
    """Collect explicit `Sigma` symbol token IDs (Train + OOD physics symbol alphabets) for Arm C ceiling."""
    all_syms: Set[str] = set(
        TRAIN_COORD + OOD_COORD + TRAIN_MASS + OOD_MASS + TRAIN_VEL + OOD_VEL
        + TRAIN_ACC + OOD_ACC + TRAIN_COEFF + OOD_COEFF
        + ["X", "L", "d", "L0", "X0", "R0", "R", "h", "H0", "D0", "E", "U0", "E0", "W0", "v_e", "u_s", "w_s"]
    )
    for a, b in list(TRAIN_VECS) + list(OOD_VECS):
        all_syms.add(a); all_syms.add(b)
    tids: Set[int] = set()
    for sy in all_syms:
        for v in (sy, " " + sy):
            for tid in tok.encode_ids(v):
                tids.add(int(tid))
    return sorted(tids)


def train_crucible_arm(
    model: nn.Module,
    train_enc: List[Tuple[List[int], List[int], List[int]]],
    device: torch.device,
    steps: int,
    batch_size: int,
    base_lr: float,
    muon_lr: float,
    arm_name: str,
    sym_drop_p: float = 0.0,
    seed: int = 3630,
) -> Dict[str, Any]:
    model.train()
    opt = V32HybridMuonAdamW(model, base_lr=base_lr, muon_lr=muon_lr, wd=0.02)
    rng = np.random.default_rng(seed)
    n_data = len(train_enc)
    t0 = time.perf_counter()
    losses: List[float] = []
    tot_toks = 0

    for step in range(1, steps + 1):
        factor = wsd_lr_factor(step - 1, steps, warmup_frac=0.06, quench_start=0.75, min_ratio=0.05)
        opt.set_lr_factor(factor)

        idxs = rng.integers(0, n_data, size=batch_size)
        b_seqs = [train_enc[int(i)][0] for i in idxs]
        b_msks = [train_enc[int(i)][1] for i in idxs]
        b_syms = [train_enc[int(i)][2] for i in idxs]
        Lmax = max(len(s) for s in b_seqs)

        xb = torch.zeros((batch_size, Lmax - 1), dtype=torch.long, device=device)
        yb = torch.full((batch_size, Lmax - 1), -100, dtype=torch.long, device=device)
        sdrop = torch.zeros((batch_size, Lmax - 1), dtype=torch.float32, device=device)

        for bi, (seq, msk, sym_m) in enumerate(zip(b_seqs, b_msks, b_syms)):
            L = len(seq) - 1
            xb[bi, :L] = torch.tensor(seq[:-1], dtype=torch.long, device=device)
            tgt = torch.tensor(seq[1:], dtype=torch.long, device=device)
            am = torch.tensor(msk[1:], dtype=torch.bool, device=device)
            yb[bi, :L] = torch.where(am, tgt, torch.full_like(tgt, -100))
            if sym_drop_p > 0.0 and float(rng.random()) < sym_drop_p:
                sdrop[bi, :L] = torch.tensor(sym_m[:-1], dtype=torch.float32, device=device)
            tot_toks += L

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            if isinstance(model, O1RoleFillerBindingWrapper):
                out = model(xb, K_top=1, sym_drop_mask=sdrop if sym_drop_p > 0.0 else None)
            else:
                out = model(xb, K_top=1)
            lg = out["logits"].float()
            loss = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), yb.reshape(-1), ignore_index=-100)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        lv = float(loss.item())
        losses.append(lv)
        if step == 1 or step % max(1, steps // 6) == 0 or step == steps:
            el = time.perf_counter() - t0
            cg = f" copy_g={out.get('copy_gate_mean', 0.0):.2f}" if isinstance(model, O1RoleFillerBindingWrapper) else ""
            print(f"    [{arm_name:18s} step {step:4d}/{steps}] loss={lv:.4f}{cg} tok/s={tot_toks/max(el,1e-3):.0f} ({el:.1f}s)", flush=True)

    wall = round(time.perf_counter() - t0, 1)
    return {
        "steps": steps,
        "wall_s": wall,
        "tok_per_s": round(tot_toks / max(wall, 0.1), 1),
        "init_loss": round(losses[0], 4),
        "final_loss_avg20": round(float(np.mean(losses[-20:])), 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", type=str, default="auto", help="Phase 2 winning builder_id or 'auto' (reads Phase 2 JSON)")
    ap.add_argument("--steps", type=int, default=1400)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--eval-n", type=int, default=120)
    ap.add_argument("--sym-drop-p", type=float, default=0.75)
    ap.add_argument("--seed", type=int, default=3630)
    ap.add_argument("--inspect-tok", action="store_true")
    ap.add_argument("--out-dir", type=str, default=os.path.join(_REPO_ROOT, "results", "gpu", "round15_v4_local"))
    args = ap.parse_args()

    tok_path = os.path.join(_REPO_ROOT, "results", "gpu", "round6", "bpe_8192_tokenizer.json")
    tok = CleanRoomTokenizerAdapter(tok_path)
    vocab_strings = [tok.decode_ids([i]) for i in range(8192)]
    ds = load_or_build_exp35_cached("/tmp/exp35_dataset_4000.json")

    if args.inspect_tok:
        tr_enc = encode_derivation_rows_with_sym_slots(ds["train"][:8], tok_path)
        sigma_ids = collect_hard_sigma_token_ids(tok)
        print(f"Hard Sigma token count: {len(sigma_ids)}")
        for i in range(4):
            ids, sm, symm = tr_enc[i]
            masked_toks = [tok.decode_ids([ids[j]]) for j in range(len(ids)) if symm[j] == 1]
            print(f"  Row {i} ({ds['train'][i]['family']}): syms={ds['train'][i]['symbols']} | sym_mask_cnt={sum(symm)} | sample_masked={masked_toks[:12]}")
        return

    assert torch.cuda.is_available()
    device = torch.device("cuda")
    os.makedirs(args.out_dir, exist_ok=True)
    t_all = time.perf_counter()

    # Resolve winning Spinor v4 backbone from Phase 2 if --backbone auto
    backbone_id = args.backbone
    if backbone_id == "auto":
        p2_json = os.path.join(args.out_dir, "exp36b_phase2_v4_vs_flat_deltanet.json")
        if os.path.exists(p2_json):
            with open(p2_json, "r", encoding="utf-8") as f:
                p2 = json.load(f)
            backbone_id = p2.get("best_v4_builder", "M3_v4_dp2_deep_thin")
        else:
            backbone_id = "M3_v4_dp2_deep_thin"

    print(f"=== Exp 36B Phase 3: 8M OOD Variable-Binding Crucible (Exp 35, 4000 SymPy Derivations) | backbone=`{backbone_id}` ===", flush=True)
    train_enc = encode_derivation_rows_with_sym_slots(ds["train"], tok_path, max_len=224)
    sigma_ids = collect_hard_sigma_token_ids(tok)
    print(f"  Encoded {len(train_enc)} train derivations | Hard-Sigma vocab size={len(sigma_ids)} | eval_n={args.eval_n}/split", flush=True)

    arms_cfg = [
        ("A_v4_no_B", "Spinor v4 without Binding Memory B", False, False, 0.0),
        ("B_v4_fullvocab_B", "Spinor v4 + Full-Vocab O(1) Role-Filler B (16 KB, ZERO Sigma mask!)", True, False, args.sym_drop_p),
        ("C_v4_hard_sigma_B", "Spinor v4 + Opus Hard-Sigma-Mask B Ceiling", True, True, args.sym_drop_p),
    ]

    arms_res: Dict[str, Any] = {}
    for arm_key, desc, use_b, hard_sigma, drop_p in arms_cfg:
        print(f"\n--- Arm `{arm_key}`: {desc} ---", flush=True)
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)

        bb = build_phase2_model(backbone_id, vocab_size=8192, algo_small=False)
        bb.wy_mode = "seq"  # variable derivation lengths <= 224
        if use_b:
            mdl: nn.Module = O1RoleFillerBindingWrapper(
                bb, d_u=256, n_roles=16,
                hard_sigma_token_ids=(sigma_ids if hard_sigma else None),
                vocab_strings=vocab_strings,
                code_seed=15363,
            ).to(device)
            mdl.width_mult = bb.width_mult
        else:
            mdl = bb.to(device)

        n_p, _ = count_params(mdl)
        tr_stats = train_crucible_arm(
            mdl, train_enc, device,
            steps=args.steps, batch_size=args.batch_size,
            base_lr=0.012, muon_lr=0.025,
            arm_name=arm_key, sym_drop_p=drop_p, seed=args.seed,
        )

        # Evaluate on all 3 strictly disjoint Exp 35 splits via exact SymPy symbolic equivalence!
        mdl.eval()
        ev_id = evaluate_derivation_split(mdl, ds["id_val"][: args.eval_n], tok, device, max_new=112, batch_size=24, K_top=1)
        ev_ood_sym = evaluate_derivation_split(mdl, ds["ood_symbols"][: args.eval_n], tok, device, max_new=112, batch_size=24, K_top=1)
        ev_ood_cmb = evaluate_derivation_split(mdl, ds["ood_combos"][: args.eval_n], tok, device, max_new=112, batch_size=24, K_top=1)

        arms_res[arm_key] = {
            "arm": arm_key,
            "description": desc,
            "backbone": backbone_id,
            "params": int(n_p),
            "binding_state_bytes": 16384 if use_b else 0,
            "zero_sigma_mask_at_inference": bool(not hard_sigma),
            "sym_drop_p_train": drop_p,
            "train_stats": tr_stats,
            "id_val": ev_id,
            "ood_symbols": ev_ood_sym,
            "ood_combos": ev_ood_cmb,
        }
        print(
            f"  [{arm_key:18s}] params={n_p/1e6:.3f}M | "
            f"ID={ev_id['sympy_acc']:5.1f}% | OOD-Symbols={ev_ood_sym['sympy_acc']:5.1f}% | OOD-Combos={ev_ood_cmb['sympy_acc']:5.1f}% "
            f"(OOD-Sym by fam: {ev_ood_sym['by_family_pct']})",
            flush=True,
        )
        del mdl
        torch.cuda.empty_cache()

    wall_s = round(time.perf_counter() - t_all, 1)
    peak_vram = round(torch.cuda.max_memory_allocated() / (1024.0 ** 2), 1)
    a_ood = arms_res["A_v4_no_B"]["ood_symbols"]["sympy_acc"]
    b_ood = arms_res["B_v4_fullvocab_B"]["ood_symbols"]["sympy_acc"]
    c_ood = arms_res["C_v4_hard_sigma_B"]["ood_symbols"]["sympy_acc"]
    breaks_14p1 = bool(b_ood > 14.1)

    summary = {
        "experiment": "round15_exp36b_phase3_ood_binding_crucible",
        "hardware": f"{torch.cuda.get_device_name(0)} (SM 8.9)",
        "backbone": backbone_id,
        "steps": args.steps,
        "eval_per_split": args.eval_n,
        "sym_drop_p_train": args.sym_drop_p,
        "exp35_reference_ood_symbols_pct": 14.1,
        "arm_b_breaks_14p1_exp35_bar": breaks_14p1,
        "arm_b_gain_over_arm_a_ood_symbols_pts": round(b_ood - a_ood, 2),
        "arms": arms_res,
        "peak_vram_mb": peak_vram,
        "wall_s": wall_s,
    }
    jp = os.path.join(args.out_dir, "exp36b_phase3_ood_binding_crucible.json")
    with open(jp, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    rec = make_receipt_v2(
        sprint="round15_exp36b_v4_local",
        experiment="round15_exp36b_phase3_ood_binding_crucible",
        env="local_pc_rtx4060_sm89_8m_exp35_binding",
        model=f"{backbone_id}_o1_role_filler_B",
        seed=args.seed,
        params_neural=arms_res["B_v4_fullvocab_B"]["params"],
        train_seq_len=224,
        K_train=1,
        steps=args.steps,
        wall_clock_s=wall_s,
        tokens_per_sec_train=arms_res["B_v4_fullvocab_B"]["train_stats"]["tok_per_s"],
        peak_vram_mb=peak_vram,
        metrics={
            "arm_a_id_val_pct": arms_res["A_v4_no_B"]["id_val"]["sympy_acc"],
            "arm_a_ood_symbols_pct": a_ood,
            "arm_a_ood_combos_pct": arms_res["A_v4_no_B"]["ood_combos"]["sympy_acc"],
            "arm_b_id_val_pct": arms_res["B_v4_fullvocab_B"]["id_val"]["sympy_acc"],
            "arm_b_ood_symbols_pct": b_ood,
            "arm_b_ood_combos_pct": arms_res["B_v4_fullvocab_B"]["ood_combos"]["sympy_acc"],
            "arm_c_id_val_pct": arms_res["C_v4_hard_sigma_B"]["id_val"]["sympy_acc"],
            "arm_c_ood_symbols_pct": c_ood,
            "arm_c_ood_combos_pct": arms_res["C_v4_hard_sigma_B"]["ood_combos"]["sympy_acc"],
            "arm_b_gain_over_a_ood_sym_pts": round(b_ood - a_ood, 2),
        },
        physics_audit={
            "binding_state_bytes": 16384,
            "arm_b_zero_sigma_mask_at_inference": True,
            "arm_b_breaks_14p1_exp35_bar": breaks_14p1,
        },
        extra={
            "summary_json": "results/gpu/round15_v4_local/exp36b_phase3_ood_binding_crucible.json",
            "backbone": backbone_id,
        },
    )
    rp = os.path.join(args.out_dir, "exp36b_phase3_ood_binding_crucible.result_v2.json")
    save_receipt_v2(rec, rp)
    ok, errs = validate_receipt_v2(rp)
    assert ok and not errs, f"Phase 36B-3 receipt invalid: {errs}"
    print(f"\n=== [Phase 36B-3 DONE in {wall_s}s] A={a_ood:.1f}% | B(Full-Vocab)={b_ood:.1f}% | C(Hard-Sigma)={c_ood:.1f}% | Receipt VALID -> {rp} ===", flush=True)


if __name__ == "__main__":
    main()
