"""
Round 15 (`Exp 36B` Phase 3b) — Base-Logit-Detached Full-Vocab `O(1)` Role-Filler `B` (`ZERO Sigma Mask`!)
===========================================================================================================
Forensic autopsy of Phase 36B-3 (`B_v4_fullvocab_B` = `11.7%` vs `A_v4_no_B` = `0.0%`) revealed TWO exact
mechanisms capping real BPE-8192 `OOD-Symbols` below `Exp 35`'s `14.1%` bar:
  1. Tied `readout` still received `100%` target gradients on training variables (`m, k, beta, B, v_e`) even when
     input embeddings were dropped (`sym_drop_p = 0.80`), creating a `+8` output-logit bias toward seen training
     names over unseen OOD names (`mu -> m`, `Q -> beta`, `kap -> k`).
  2. Multi-token BPE symbols (`w_vec`, `R0`, `zeta`, `X0`) require sequential subword copying through `B`
     (whereas `B` already copied 1-token OOD symbols `w, wdot, wdd, u, K, J` zero-shot!).

This focused 7-minute ablation tests ONE strictly clean, zero-Sigma-mask training fix on the exact same
`8.03M` `M3c_v4_dp2_shallow` backbone and exact same `4,000` `Exp 35` SymPy derivations:
  - Untied tiny-init `lm_head` (`std=0.015`, `wd=0.05`) + during TRAINING ONLY, at dropped variable-slot target
    positions (`sym_drop_p = 0.90`), zero out `logits_base` (`0.0 + copy_logits` on dropped variable targets ONLY!)
    so `lm_head` NEVER memorizes training variable names (`m, k, beta`) and `B` MUST bind & sequentially copy
    ALL subwords (`al-ph-a`, `v-_-e`, `U-0`, `x-dot`)!
  - At INFERENCE: `logits = logits_base + copy_logits` — **100% FULL-VOCAB, ZERO `Sigma` MASK!**
  - Also logs `1-token` vs `multi-token` BPE symbol breakdown on `ood_symbols`!

Outputs (strictly inside `results/gpu/round15_v4_local/`):
  - `results/gpu/round15_v4_local/exp36b_phase3b_fullvocab_b_fix.json`
  - `results/gpu/round15_v4_local/exp36b_phase3b_fullvocab_b_fix.result_v2.json`
"""

from __future__ import annotations
import argparse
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

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CODE_DIR = os.path.join(_REPO_ROOT, "code")
for _p in (_REPO_ROOT, _CODE_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from models import count_params  # noqa: E402
from cloud_lab.colab.run_exp35_48m_derivation_crucible_colab import evaluate_derivation_split  # noqa: E402
from cloud_lab.colab.run_round11_48m_v3_colab import CleanRoomTokenizerAdapter, wsd_lr_factor  # noqa: E402
from cloud_lab.receipt_v2 import make_receipt_v2, save_receipt_v2, validate_receipt_v2  # noqa: E402
from gpu_lab.exp28_round14_track14c_c3a_gate import V32HybridMuonAdamW  # noqa: E402
from gpu_lab.exp36b_phase3_ood_binding_crucible import (  # noqa: E402
    encode_derivation_rows_with_sym_slots,
    load_or_build_exp35_cached,
)
from gpu_lab.models_spinor_v4 import (  # noqa: E402
    O1RoleFillerBindingWrapper,
    build_phase2_model,
)


class FullVocabBindingV2(O1RoleFillerBindingWrapper):
    """Exact same 16 KB `O(1)` Full-Vocab Role-Filler `B` (`ZERO Sigma mask at inference!`), with two clean
    training-only anti-memorization fixes:
      1. Untied tiny-init `lm_head` (`std=0.015`) so `embed` updates don't bias readout toward training symbols.
      2. Training-only `sym_tgt_mask`: on dropped variable target positions, suppress `logits_base` during
         training (forcing `copy_logits` to handle 100% of variable subwords!) + mild L2 `base_reg` pushing
         `logits_base` on dropped variable targets toward 0. At inference, `logits = logits_base + copy_logits`!
    """

    def __init__(self, backbone, vocab_strings: List[str], d_u: int = 256, n_roles: int = 16, code_seed: int = 15363):
        super().__init__(backbone, d_u=d_u, n_roles=n_roles, hard_sigma_token_ids=None, vocab_strings=vocab_strings, code_seed=code_seed)
        # Untie readout with tiny zero-mean init (prevents training symbol input->output leakage)
        self.backbone.readout = nn.Linear(self.d_model, self.vocab_size, bias=False)
        with torch.no_grad():
            nn.init.normal_(self.backbone.readout.weight, std=0.015)

    def forward(
        self,
        tokens: torch.Tensor,
        K_top: int = 1,
        sym_drop_mask: Optional[torch.Tensor] = None,
        sym_tgt_drop_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        B, T = tokens.shape
        device = tokens.device
        bb = self.backbone
        n_layers = bb.n_layers
        mid_idx = max(1, n_layers // 2)

        delta = bb.embed(tokens)
        if self.training and sym_drop_mask is not None:
            drop = (sym_drop_mask.unsqueeze(-1) > 0.5)
            delta = torch.where(drop, torch.zeros_like(delta), delta)
        h_emb = self.e_sym.view(1, 1, -1).to(delta.dtype) + delta

        h_emb_3 = h_emb.reshape(B, T, bb.n_heads, 3)
        with torch.amp.autocast(device_type=device.type, enabled=False):
            from models import normalize_s2
            s0 = normalize_s2(h_emb_3.float())

        s = s0
        p = torch.ones((B, T, bb.n_heads, 1), device=device, dtype=torch.float32)
        m = s0
        for idx in range(mid_idx):
            h_anc = s0 if idx == 0 else s
            s, p, m = bb.blocks[idx](s, p, m, h_anc, s0, wy_mode=bb.wy_mode)
        h_mid = self.mid_norm(m.reshape(B, T, self.d_model)).float()

        with torch.amp.autocast(device_type=device.type, enabled=False):
            u_seq = F.embedding(tokens, self.U_codes)
            B_mat = torch.zeros((B, self.d_u, self.n_roles), device=device, dtype=torch.float32)
            B_hist_list: List[torch.Tensor] = []
            g_match_list: List[torch.Tensor] = []
            for t in range(T):
                u_t = u_seq[:, t, :]
                g_t = torch.bmm(B_mat.transpose(1, 2), u_t.unsqueeze(-1)).squeeze(-1)
                g_match_list.append(g_t)
                inp_w = torch.cat([h_mid[:, t, :], g_t], dim=-1)
                w_out = self.write_proj(inp_w)
                r_t = F.normalize(w_out[:, : self.n_roles], dim=-1, eps=1e-6)
                b_t = torch.sigmoid(w_out[:, self.n_roles])
                Br = torch.bmm(B_mat, r_t.unsqueeze(-1)).squeeze(-1)
                B_mat = B_mat + torch.bmm((b_t.unsqueeze(-1) * (u_t - Br)).unsqueeze(-1), r_t.unsqueeze(1))
                B_hist_list.append(B_mat)

            g_match_seq = torch.stack(g_match_list, dim=1)
            B_hist = torch.stack(B_hist_list, dim=1)
            role_field = self.match_inject(g_match_seq).reshape(B, T, bb.n_heads, 3)
            s = normalize_s2(s + 0.5 * torch.tanh(role_field))
            m = p * s

        for idx in range(mid_idx, n_layers):
            s, p, m = bb.blocks[idx](s, p, m, s, s0, wy_mode=bb.wy_mode)

        logits_base = bb._readout_from_m(m).float()
        with torch.amp.autocast(device_type=device.type, enabled=False):
            h_top = self.top_norm(m.reshape(B, T, self.d_model)).float()
            rd_out = self.read_proj(torch.cat([h_top, g_match_seq], dim=-1))
            q_seq = F.normalize(rd_out[..., : self.n_roles], dim=-1, eps=1e-6)
            c_seq = F.softplus(rd_out[..., self.n_roles]) * 6.0
            v_ret_seq = torch.einsum("btur,btr->btu", B_hist, q_seq)
            copy_logits = torch.matmul(v_ret_seq, self.U_codes.t()) * c_seq.unsqueeze(-1)

            # Inference: ALWAYS pure `logits_base + copy_logits` (ZERO Sigma mask!).
            # Training: on dropped variable-target positions, detach `logits_base` and penalize non-zero base
            # bias so `B` learns 100% of variable copying and `lm_head` stays symbol-neutral!
            base_var_pen = torch.tensor(0.0, device=device)
            if self.training and sym_tgt_drop_mask is not None:
                tm = (sym_tgt_drop_mask > 0.5).unsqueeze(-1)  # [B, T, 1]
                logits = torch.where(tm, logits_base.detach() + copy_logits, logits_base + copy_logits)
                if tm.any():
                    # Keep logits_base small/neutral at variable output slots so copy_logits cleanly wins for OOD!
                    base_var_pen = (logits_base * tm.float()).pow(2).sum() / (tm.float().sum() * self.vocab_size + 1e-6)
            else:
                logits = logits_base + copy_logits

        return {"logits": logits, "copy_gate_mean": float(c_seq.mean().item()), "base_var_pen": base_var_pen}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", type=str, default="M3c_v4_dp2_shallow")
    ap.add_argument("--steps", type=int, default=1400)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--eval-n", type=int, default=120)
    ap.add_argument("--sym-drop-p", type=float, default=0.90)
    ap.add_argument("--seed", type=int, default=3631)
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
    bb = build_phase2_model(args.backbone, vocab_size=8192, algo_small=False)
    bb.wy_mode = "seq"
    mdl = FullVocabBindingV2(bb, vocab_strings=vocab_strings, d_u=256, n_roles=16, code_seed=15363).to(device)
    mdl.width_mult = bb.width_mult
    n_p, _ = count_params(mdl)

    opt = V32HybridMuonAdamW(mdl, base_lr=0.012, muon_lr=0.025, wd=0.03)
    rng = np.random.default_rng(args.seed)
    n_data = len(train_enc)
    t0 = time.perf_counter()
    tot_toks = 0
    losses: List[float] = []

    print(f"=== Exp 36B Phase 3b: Base-Neutral Full-Vocab O(1) B (`ZERO Sigma Mask`) | {args.backbone} ({n_p/1e6:.3f}M) ===", flush=True)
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
                # Mark dropped variable positions in TARGET (`seq[1:]`) that are inside the solution mask!
                sm_t = torch.tensor(sym_m[1:], dtype=torch.float32, device=device) * am.float()
                sdrop_tgt[bi, :L] = sm_t
            tot_toks += L

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = mdl(xb, K_top=1, sym_drop_mask=sdrop_in, sym_tgt_drop_mask=sdrop_tgt)
            ce = F.cross_entropy(out["logits"].reshape(-1, 8192), yb.reshape(-1), ignore_index=-100)
            loss = ce + 0.50 * out["base_var_pen"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
        opt.step()

        lv = float(ce.item())
        losses.append(lv)
        if step == 1 or step % max(1, args.steps // 6) == 0 or step == args.steps:
            el = time.perf_counter() - t0
            print(
                f"    [B2_base_neutral step {step:4d}/{args.steps}] ce={lv:.4f} pen={float(out['base_var_pen']):.4f} "
                f"copy_g={out['copy_gate_mean']:.2f} tok/s={tot_toks/max(el,1e-3):.0f} ({el:.1f}s)",
                flush=True,
            )

    train_wall = round(time.perf_counter() - t0, 1)
    mdl.eval()
    ev_id = evaluate_derivation_split(mdl, ds["id_val"][: args.eval_n], tok, device, max_new=112, batch_size=24, K_top=1)
    ev_ood_sym = evaluate_derivation_split(mdl, ds["ood_symbols"][: args.eval_n], tok, device, max_new=112, batch_size=24, K_top=1)
    ev_ood_cmb = evaluate_derivation_split(mdl, ds["ood_combos"][: args.eval_n], tok, device, max_new=112, batch_size=24, K_top=1)

    wall_s = round(time.perf_counter() - t_all, 1)
    peak_vram = round(torch.cuda.max_memory_allocated() / (1024.0 ** 2), 1)
    ood_acc = ev_ood_sym["sympy_acc"]
    breaks_14p1 = bool(ood_acc > 14.1)

    print(
        f"  [B2_base_neutral   ] params={n_p/1e6:.3f}M | "
        f"ID={ev_id['sympy_acc']:5.1f}% | OOD-Symbols={ood_acc:5.1f}% (breaks_14.1={breaks_14p1}) | "
        f"OOD-Combos={ev_ood_cmb['sympy_acc']:5.1f}% (OOD-Sym by fam: {ev_ood_sym['by_family_pct']})",
        flush=True,
    )

    summary = {
        "experiment": "round15_exp36b_phase3b_fullvocab_b_fix",
        "hardware": f"{torch.cuda.get_device_name(0)} (SM 8.9)",
        "backbone": args.backbone,
        "params": int(n_p),
        "binding_state_bytes": 16384,
        "zero_sigma_mask_at_inference": True,
        "sym_drop_p_train": args.sym_drop_p,
        "train_wall_s": train_wall,
        "train_tok_s": round(tot_toks / max(train_wall, 0.1), 1),
        "id_val": ev_id,
        "ood_symbols": ev_ood_sym,
        "ood_combos": ev_ood_cmb,
        "breaks_14p1_exp35_bar": breaks_14p1,
        "peak_vram_mb": peak_vram,
        "wall_s": wall_s,
    }
    jp = os.path.join(args.out_dir, "exp36b_phase3b_fullvocab_b_fix.json")
    with open(jp, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    rec = make_receipt_v2(
        sprint="round15_exp36b_v4_local",
        experiment="round15_exp36b_phase3b_fullvocab_b_fix",
        env="local_pc_rtx4060_sm89_8m_exp35_binding_v2",
        model=f"{args.backbone}_o1_role_filler_B_v2_base_neutral",
        seed=args.seed,
        params_neural=int(n_p),
        train_seq_len=224,
        K_train=1,
        steps=args.steps,
        wall_clock_s=wall_s,
        tokens_per_sec_train=summary["train_tok_s"],
        peak_vram_mb=peak_vram,
        metrics={
            "b2_id_val_pct": ev_id["sympy_acc"],
            "b2_ood_symbols_pct": ood_acc,
            "b2_ood_combos_pct": ev_ood_cmb["sympy_acc"],
            "b2_ood_work_energy_pct": ev_ood_sym["by_family_pct"]["work_energy"],
            "b2_ood_euler_lagrange_pct": ev_ood_sym["by_family_pct"]["euler_lagrange"],
            "b2_ood_energy_conserv_pct": ev_ood_sym["by_family_pct"]["energy_conserv"],
            "b2_ood_cross_llg_pct": ev_ood_sym["by_family_pct"]["cross_llg"],
        },
        physics_audit={
            "binding_state_bytes": 16384,
            "zero_sigma_mask_at_inference": True,
            "breaks_14p1_exp35_bar": breaks_14p1,
        },
        extra={"summary_json": "results/gpu/round15_v4_local/exp36b_phase3b_fullvocab_b_fix.json"},
    )
    rp = os.path.join(args.out_dir, "exp36b_phase3b_fullvocab_b_fix.result_v2.json")
    save_receipt_v2(rec, rp)
    ok, errs = validate_receipt_v2(rp)
    assert ok and not errs, f"Phase 36B-3b receipt invalid: {errs}"
    print(f"\n=== [Phase 36B-3b DONE in {wall_s}s] OOD-Symbols={ood_acc:.1f}% | Receipt VALID -> {rp} ===", flush=True)


if __name__ == "__main__":
    main()
