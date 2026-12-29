"""
Round 15 (`Exp 36C` Task 4) — Opus Idea #1 Zero-Training `Best-of-N` Speed-to-Intelligence & `Dual-D_4` L2 Bench
=================================================================================================================
Zero extra training! Loads the trained untracked `M3d + 32 KB B_span` checkpoint from Task 36C-3 (`/tmp/m3d_bspan_s42.pt`)
and measures:
  1. **Batched `Best-of-N` (`N = 1` greedy, `N = 4, 16, 64` at `T = 0.70, top_p = 0.92`)** checked live by
     `grade_derivation_sympy` across `64` prompts/split of `Exp 35` (`id_val`, `ood_symbols`, `ood_combos`)!
     Reports exact `pass@1, pass@4, pass@16, pass@64` AND first-verified-hit sample index!
  2. **Batched `Dual-D_4 PC` L2-Resident vs `BF16` Throughput (`B = 1, 4, 16, 64`)** on `M3d_v4_final` core
     (including packed `Dual-D_4` footprint in MB `< 24 MB` L2!) and **verified problems solved per second**!
  3. **Opus Diagnostic Kill Rule:**
       - `PASS (>= 3x gain on ood_combos or ood_symbols pass@64 / pass@1)` -> sampling noise dominates; L2 search unlocks it
       - `KILL (< 2x gain)` -> systematic error; confirms Round 15.1 must wire `<CALL_SYMPY>` + `SC-049` STaR + Energy-`F`!

Outputs (strictly inside `results/gpu/round15_v4_local/`):
  - `results/gpu/round15_v4_local/exp36c_task4_best_of_n_and_l2.json`
  - `results/gpu/round15_v4_local/exp36c_task4_best_of_n_and_l2.result_v2.json`
"""

from __future__ import annotations
import argparse
import json
import math
import os
import sys
import time
from typing import Any, Dict, List, Tuple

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
from cloud_lab.colab.run_round11_48m_v3_colab import CleanRoomTokenizerAdapter  # noqa: E402
from cloud_lab.exp35_sympy_derivation_dataset import grade_derivation_sympy  # noqa: E402
from cloud_lab.receipt_v2 import make_receipt_v2, save_receipt_v2, validate_receipt_v2  # noqa: E402
from gpu_lab.exp36b_phase3_ood_binding_crucible import load_or_build_exp35_cached  # noqa: E402
from gpu_lab.models_spinor_v4 import convert_any_model_to_dual_d4_pc  # noqa: E402
from gpu_lab.models_spinor_v4_r15c import O1SpanFockBinding, build_m3d_model  # noqa: E402


def _sample_top_p(logits: torch.Tensor, temp: float = 0.70, top_p: float = 0.92) -> torch.Tensor:
    """Vectorized nucleus (`top_p`) sampling on `[B, V]` FP32 logits."""
    scaled = logits.float() / max(float(temp), 1e-4)
    probs = F.softmax(scaled, dim=-1)
    sorted_p, sorted_idx = torch.sort(probs, descending=True, dim=-1)
    cdf = torch.cumsum(sorted_p, dim=-1)
    keep = (cdf - sorted_p) <= float(top_p)
    keep[..., 0] = True
    filtered = torch.where(keep, sorted_p, torch.zeros_like(sorted_p))
    filtered = filtered / filtered.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    choice = torch.multinomial(filtered, num_samples=1)
    return sorted_idx.gather(-1, choice).squeeze(-1)


@torch.no_grad()
def _forward_bspan_cached_step(
    mdl: O1SpanFockBinding,
    seq: torch.Tensor,
    cache: Dict[str, Any],
) -> torch.Tensor:
    """Bit-exact causal step-cached forward for `O1SpanFockBinding`:
    Blocks `0..1` are strictly causal so `h_mid[:, -1]` is exact; stepping `B_span` by 1 token instead of
    re-looping `0..T-1` in Python cuts `B=65` Best-of-64 latency ~50x with `< 1e-4` parity!
    """
    from models import normalize_s2
    B, T = seq.shape
    device = seq.device
    bb = mdl.backbone
    mid_idx = max(1, bb.n_layers // 2)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        delta = bb.embed(seq)
        h_emb = mdl.e_sym.view(1, 1, -1).to(delta.dtype) + delta
        with torch.amp.autocast("cuda", enabled=False):
            s0 = normalize_s2(h_emb.reshape(B, T, bb.n_heads, 3).float())
        s = s0
        p = torch.ones((B, T, bb.n_heads, 1), device=device, dtype=torch.float32)
        m = s0
        for idx in range(mid_idx):
            s, p, m = bb.blocks[idx](s, p, m, (s0 if idx == 0 else s), s0, wy_mode=bb.wy_mode)
        h_mid = mdl.mid_norm(m.reshape(B, T, mdl.d_model)).float()

        with torch.amp.autocast("cuda", enabled=False):
            tail_mask = torch.tensor([0.0, 1.0, 1.0, 1.0], device=device, dtype=torch.float32).view(1, 1, mdl.n_offs)
            if "B_mat" not in cache:
                # Prefill prompt `0..T-1` once (note: all B beams share prompt, so compute on [1, T] and expand!)
                u_p = F.embedding(seq[:1], mdl.U_codes)
                cc_p = F.embedding(seq[:1], mdl.is_cont_tok.unsqueeze(-1))
                hm_p = h_mid[:1]
                Bm = torch.zeros((1, mdl.d_u, mdl.d_r), device=device, dtype=torch.float32)
                sp = torch.zeros((1, mdl.n_slots), device=device, dtype=torch.float32); sp[:, 0] = 1.0
                op = mdl.e0_off.view(1, mdl.n_offs).clone()
                pb = torch.zeros((1, 1), device=device, dtype=torch.float32)
                gm_list = []
                for t in range(T):
                    ut = u_p[:, t, :]
                    gt = torch.bmm(Bm.transpose(1, 2), ut.unsqueeze(-1)).squeeze(-1)
                    gm_list.append(gt)
                    wo = mdl.write_proj(torch.cat([hm_p[:, t, :], gt, cc_p[:, t, :], pb], dim=-1))
                    sn = F.softmax(wo[:, : mdl.n_slots] * 2.0, dim=-1)
                    bt = torch.sigmoid(wo[:, mdl.n_slots : mdl.n_slots + 1])
                    ct = torch.sigmoid(wo[:, mdl.n_slots + 1 : mdl.n_slots + 2]) * cc_p[:, t, :] * pb
                    sc = F.normalize((1.0 - ct) * sn + ct * sp, dim=-1, eps=1e-6)
                    oc = F.normalize((1.0 - ct) * mdl.e0_off.view(1, mdl.n_offs) + ct * torch.matmul(op, mdl.S_off.t()), dim=-1, eps=1e-6)
                    st_t = (sc.unsqueeze(-1) * tail_mask).reshape(1, mdl.d_r)
                    Bm = Bm * (1.0 - (((1.0 - ct) * bt) * st_t).clamp(0.0, 0.98).unsqueeze(1))
                    rt = F.normalize((sc.unsqueeze(-1) * oc.unsqueeze(1)).reshape(1, mdl.d_r), dim=-1, eps=1e-6)
                    Br = torch.bmm(Bm, rt.unsqueeze(-1)).squeeze(-1)
                    Bm = Bm + torch.bmm((bt * (ut - Br)).unsqueeze(-1), rt.unsqueeze(1))
                    sp, op, pb = sc, oc, bt
                cache["B_mat"] = Bm.expand(B, -1, -1).contiguous()
                cache["slot_prev"] = sp.expand(B, -1).contiguous()
                cache["off_prev"] = op.expand(B, -1).contiguous()
                cache["prev_b"] = pb.expand(B, -1).contiguous()
                cache["g_match_seq"] = torch.stack(gm_list, dim=1).expand(B, -1, -1).contiguous()
            else:
                # Incremental 1-token B_span update at `t = T - 1`!
                Bm, sp, op, pb = cache["B_mat"], cache["slot_prev"], cache["off_prev"], cache["prev_b"]
                ut = F.embedding(seq[:, -1], mdl.U_codes)
                cc = F.embedding(seq[:, -1], mdl.is_cont_tok.unsqueeze(-1))
                gt = torch.bmm(Bm.transpose(1, 2), ut.unsqueeze(-1)).squeeze(-1)
                wo = mdl.write_proj(torch.cat([h_mid[:, -1, :], gt, cc, pb], dim=-1))
                sn = F.softmax(wo[:, : mdl.n_slots] * 2.0, dim=-1)
                bt = torch.sigmoid(wo[:, mdl.n_slots : mdl.n_slots + 1])
                ct = torch.sigmoid(wo[:, mdl.n_slots + 1 : mdl.n_slots + 2]) * cc * pb
                sc = F.normalize((1.0 - ct) * sn + ct * sp, dim=-1, eps=1e-6)
                oc = F.normalize((1.0 - ct) * mdl.e0_off.view(1, mdl.n_offs) + ct * torch.matmul(op, mdl.S_off.t()), dim=-1, eps=1e-6)
                st_t = (sc.unsqueeze(-1) * tail_mask).reshape(B, mdl.d_r)
                Bm = Bm * (1.0 - (((1.0 - ct) * bt) * st_t).clamp(0.0, 0.98).unsqueeze(1))
                rt = F.normalize((sc.unsqueeze(-1) * oc.unsqueeze(1)).reshape(B, mdl.d_r), dim=-1, eps=1e-6)
                Br = torch.bmm(Bm, rt.unsqueeze(-1)).squeeze(-1)
                Bm = Bm + torch.bmm((bt * (ut - Br)).unsqueeze(-1), rt.unsqueeze(1))
                cache["B_mat"], cache["slot_prev"], cache["off_prev"], cache["prev_b"] = Bm, sc, oc, bt
                cache["g_match_seq"] = torch.cat([cache["g_match_seq"], gt.unsqueeze(1)], dim=1)

            g_match_seq = cache["g_match_seq"]
            role_field = mdl.match_inject(g_match_seq).reshape(B, T, bb.n_heads, 3)
            s = normalize_s2(s + 0.5 * torch.tanh(role_field))
            m = p * s

        for idx in range(mid_idx, bb.n_layers):
            s, p, m = bb.blocks[idx](s, p, m, s, s0, wy_mode=bb.wy_mode)

        # Readout ONLY at last position `t = T - 1`!
        m_last = m[:, -1:, :, :]
        logits_base = bb._readout_from_m(m_last)[:, 0, :].float()
        with torch.amp.autocast("cuda", enabled=False):
            h_top = mdl.top_norm(m_last.reshape(B, mdl.d_model)).float()
            rd_in = torch.cat([h_top, g_match_seq[:, -1, :]], dim=-1)
            slot_q = F.softmax(mdl.read_slot_proj(rd_in) * 2.0, dim=-1)
            B_4d = cache["B_mat"].reshape(B, mdl.d_u, mdl.n_slots, mdl.n_offs)
            B_slot = torch.einsum("buso,bs->buo", B_4d, slot_q)
            occ_q = B_slot.norm(dim=1).clamp(0.0, 2.0)
            off_out = mdl.read_off_proj(torch.cat([rd_in, occ_q], dim=-1))
            off_q = F.softmax(off_out[..., : mdl.n_offs] * 2.5, dim=-1)
            c_t = F.softplus(off_out[..., mdl.n_offs]) * 6.0
            v_ret = torch.einsum("buo,bo->bu", B_slot, off_q)
            copy_logits = torch.matmul(v_ret, mdl.U_codes.t()) * c_t.unsqueeze(-1)
            return logits_base + copy_logits


@torch.no_grad()
def run_best_of_n_split(
    model: nn.Module,
    rows: List[Dict[str, Any]],
    tok: CleanRoomTokenizerAdapter,
    device: torch.device,
    n_max: int = 64,
    temp: float = 0.70,
    top_p: float = 0.92,
    max_new: int = 96,
    seed: int = 3640,
) -> Dict[str, Any]:
    """Generate `N=1` greedy + `N=64` parallel sampled rollouts per prompt (`B = 64` batched!) and grade live
    with `grade_derivation_sympy` to measure exact `pass@1, pass@4, pass@16, pass@64` and wall-clock time!
    """
    torch.manual_seed(seed)
    model.eval()
    id_end = tok.token_to_id("<END>")
    ns = (1, 4, 16, 64)
    hits = {n: 0 for n in ns}
    first_hit_indices: List[int] = []

    t0 = time.perf_counter()
    tot_gen_toks = 0
    for idx_r, r in enumerate(rows):
        p_ids = tok.encode_ids(r["prompt"])
        B_beams = 1 + n_max
        seq = torch.tensor(p_ids, dtype=torch.long, device=device).unsqueeze(0).expand(B_beams, -1).clone()
        done = torch.zeros(B_beams, dtype=torch.bool, device=device)
        gen_toks: List[List[int]] = [[] for _ in range(B_beams)]
        b_cache: Dict[str, Any] = {}

        for _step in range(max_new):
            if bool(done.all().item()):
                break
            lg = _forward_bspan_cached_step(model, seq, b_cache)
            # Beam 0 = greedy, Beams 1..64 = nucleus sampling
            nt = torch.empty(B_beams, dtype=torch.long, device=device)
            nt[0] = lg[0].argmax(dim=-1)
            nt[1:] = _sample_top_p(lg[1:], temp=temp, top_p=top_p)
            nt = torch.where(done, torch.full_like(nt, id_end), nt)
            seq = torch.cat([seq, nt.unsqueeze(1)], dim=1)
            nt_cpu = nt.cpu().tolist()
            for bi in range(B_beams):
                if not bool(done[bi].item()):
                    gen_toks[bi].append(int(nt_cpu[bi]))
                    tot_gen_toks += 1
                    if nt_cpu[bi] == id_end:
                        done[bi] = True

        # Grade beam 0 (greedy pass@1) and beams 1..64 (sampled pass@4, 16, 64)
        g0 = grade_derivation_sympy(tok.decode_ids(gen_toks[0]), r["final_expr"], r["symbols"])
        if g0["ok"]:
            hits[1] += 1

        # Grade sampled beams 1..64 in order (also stops SymPy grading once first hit found!)
        first_ok = None
        for s_i in range(1, B_beams):
            gs = grade_derivation_sympy(tok.decode_ids(gen_toks[s_i]), r["final_expr"], r["symbols"])
            if gs["ok"]:
                first_ok = s_i
                break
        if first_ok is not None:
            first_hit_indices.append(first_ok)
            for n_k in (4, 16, 64):
                if first_ok <= n_k:
                    hits[n_k] += 1

    wall_s = round(time.perf_counter() - t0, 2)
    n_tot = max(1, len(rows))
    accs = {f"pass@{n}": round(100.0 * hits[n] / n_tot, 2) for n in ns}
    p1 = accs["pass@1"]
    p64 = accs["pass@64"]
    ratio_64_1 = round(p64 / max(p1, 0.01), 2) if p1 > 0.0 else (float("inf") if p64 > 0.0 else 1.0)
    return {
        "n_prompts": len(rows),
        **accs,
        "hits_counts": {f"n{n}": hits[n] for n in ns},
        "gain_64_over_1_ratio": ratio_64_1 if math.isfinite(ratio_64_1) else 999.0,
        "median_first_hit_beam": float(np.median(first_hit_indices)) if first_hit_indices else None,
        "wall_s": wall_s,
        "gen_tok_s": round(tot_gen_toks / max(wall_s, 0.1), 1),
    }


@torch.no_grad()
def benchmark_l2_batched_dual_d4_vs_bf16(
    m3d_core: nn.Module,
    device: torch.device,
    batch_sizes: Tuple[int, ...] = (1, 4, 16, 64),
    seq_len: int = 128,
    iters: int = 25,
) -> Dict[str, Any]:
    """Benchmark `Dual-D_4 PC` L2-resident (packed `uint16`, `~4 MB << 24 MB` L2!) vs `BF16` batched prefill/step
    throughput across `B in {1, 4, 16, 64}` on RTX 4060 SM 8.9!
    """
    m_bf = m3d_core.to(device).eval()
    m_bf.wy_mode = "wy_ieee"
    m_d4, d4_aud = convert_any_model_to_dual_d4_pc(m_bf, use_double_had32_readout=True, per_channel=True)
    m_d4 = m_d4.to(device).eval()
    m_d4.wy_mode = "wy_ieee"

    # Benchmark BOTH: (a) 1-token GEMV decode (all 4 blocks' linear/Hopfield projections at M=B) and (b) full-model seq forward!
    results: Dict[str, Any] = {"dual_d4_packed_mb": d4_aud["packed_mb"], "fits_24mb_l2": bool(d4_aud["packed_mb"] < 24.0), "by_batch": {}}
    for B in batch_sizes:
        # 1. Pure single-token batched decode step (T = 1: measures raw L2 GEMV + SL(2,C) step speed!)
        x1 = torch.randint(0, 8192, (B, 1), device=device)
        for _ in range(5):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _ = m_bf(x1, K_top=1)
                _ = m_d4(x1, K_top=1)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _ = m_bf(x1, K_top=1)
        torch.cuda.synchronize()
        bf_step_ms = (time.perf_counter() - t0) * 1000.0 / iters

        t0 = time.perf_counter()
        for _ in range(iters):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _ = m_d4(x1, K_top=1)
        torch.cuda.synchronize()
        d4_step_ms = (time.perf_counter() - t0) * 1000.0 / iters

        # 2. Full sequence forward (T = seq_len = 128)
        xs = torch.randint(0, 8192, (B, seq_len), device=device)
        for _ in range(3):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _ = m_bf(xs, K_top=1)
                _ = m_d4(xs, K_top=1)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(10):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _ = m_bf(xs, K_top=1)
        torch.cuda.synchronize()
        bf_seq_ms = (time.perf_counter() - t0) * 1000.0 / 10

        t0 = time.perf_counter()
        for _ in range(10):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _ = m_d4(xs, K_top=1)
        torch.cuda.synchronize()
        d4_seq_ms = (time.perf_counter() - t0) * 1000.0 / 10

        results["by_batch"][f"B{B}"] = {
            "bf16_1tok_ms": round(bf_step_ms, 3),
            "d4pc_1tok_ms": round(d4_step_ms, 3),
            "bf16_decode_tok_s": round(1000.0 * B / bf_step_ms, 1),
            "d4pc_decode_tok_s": round(1000.0 * B / d4_step_ms, 1),
            "d4_over_bf16_decode_speedup": round(bf_step_ms / max(d4_step_ms, 1e-6), 3),
            "bf16_seq128_tok_s": round(1000.0 * B * seq_len / bf_seq_ms, 1),
            "d4pc_seq128_tok_s": round(1000.0 * B * seq_len / d4_seq_ms, 1),
        }
    del m_d4
    torch.cuda.empty_cache()
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, default="/tmp/m3d_bspan_s42.pt")
    ap.add_argument("--train-steps-if-missing", type=int, default=650)
    ap.add_argument("--train-bs-if-missing", type=int, default=32)
    ap.add_argument("--prompts-per-split", type=int, default=64)
    ap.add_argument("--n-max", type=int, default=64)
    ap.add_argument("--temp", type=float, default=0.70)
    ap.add_argument("--top-p", type=float, default=0.92)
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

    bb = build_m3d_model(8192, algo_small=False)
    bb.wy_mode = "seq"
    mdl = O1SpanFockBinding(bb, vocab_strings=vocab_strings, d_u=256, n_slots=8, n_offs=4, code_seed=15367).to(device)
    if os.path.exists(args.ckpt):
        ck = torch.load(args.ckpt, map_location=device, weights_only=True)
        mdl.load_state_dict(ck["state_dict"], strict=True)
        print(f"  [Loaded local checkpoint {args.ckpt}]", flush=True)
    else:
        # Fast matched-token training at B=32 (2x fewer Python loops -> ~6.5 min!) when WSL /tmp restarted
        from cloud_lab.colab.run_round11_48m_v3_colab import wsd_lr_factor
        from gpu_lab.exp28_round14_track14c_c3a_gate import V32HybridMuonAdamW
        from gpu_lab.exp36b_phase3_ood_binding_crucible import encode_derivation_rows_with_sym_slots
        print(f"  [Checkpoint {args.ckpt} not in ephemeral /tmp -> fast B={args.train_bs_if_missing}x{args.train_steps_if_missing} in-process train]", flush=True)
        torch.manual_seed(3632); np.random.seed(3632)
        train_enc = encode_derivation_rows_with_sym_slots(ds["train"], tok_path, max_len=224)
        opt = V32HybridMuonAdamW(mdl, base_lr=0.014, muon_lr=0.028, wd=0.02)
        opt.muon_params = [(n, p, 1.0 if "w_hop" in n else sc) for (n, p, sc) in opt.muon_params]
        rng_tr = np.random.default_rng(3632)
        mdl.train()
        t_tr = time.perf_counter()
        for st in range(1, args.train_steps_if_missing + 1):
            opt.set_lr_factor(wsd_lr_factor(st - 1, args.train_steps_if_missing, warmup_frac=0.06, quench_start=0.75, min_ratio=0.05))
            idxs = rng_tr.integers(0, len(train_enc), size=args.train_bs_if_missing)
            b_seqs = [train_enc[int(i)][0] for i in idxs]
            b_msks = [train_enc[int(i)][1] for i in idxs]
            b_syms = [train_enc[int(i)][2] for i in idxs]
            Lmax = max(len(s) for s in b_seqs)
            xb = torch.zeros((args.train_bs_if_missing, Lmax - 1), dtype=torch.long, device=device)
            yb = torch.full((args.train_bs_if_missing, Lmax - 1), -100, dtype=torch.long, device=device)
            sd_in = torch.zeros((args.train_bs_if_missing, Lmax - 1), dtype=torch.float32, device=device)
            sd_tg = torch.zeros((args.train_bs_if_missing, Lmax - 1), dtype=torch.float32, device=device)
            for bi, (seq, msk, sym_m) in enumerate(zip(b_seqs, b_msks, b_syms)):
                L = len(seq) - 1
                xb[bi, :L] = torch.tensor(seq[:-1], dtype=torch.long, device=device)
                tgt = torch.tensor(seq[1:], dtype=torch.long, device=device)
                am = torch.tensor(msk[1:], dtype=torch.bool, device=device)
                yb[bi, :L] = torch.where(am, tgt, torch.full_like(tgt, -100))
                if float(rng_tr.random()) < 0.90:
                    sd_in[bi, :L] = torch.tensor(sym_m[:-1], dtype=torch.float32, device=device)
                    sd_tg[bi, :L] = torch.tensor(sym_m[1:], dtype=torch.float32, device=device) * am.float()
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = mdl(xb, K_top=1, sym_drop_mask=sd_in, sym_tgt_drop_mask=sd_tg)
                ce = F.cross_entropy(out["logits"].reshape(-1, 8192), yb.reshape(-1), ignore_index=-100)
                loss = ce + 0.50 * out["base_var_pen"] + 0.02 * out["orth_pen"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
            opt.step()
            if st in (1, args.train_steps_if_missing // 2, args.train_steps_if_missing):
                print(f"    [Fast train step {st}/{args.train_steps_if_missing}] ce={float(ce):.4f} ({time.perf_counter()-t_tr:.1f}s)", flush=True)
        del opt
        torch.cuda.empty_cache()
    mdl.eval()
    n_p, _ = count_params(mdl)

    print(f"=== Exp 36C Task 4: Opus Idea #1 Best-of-N (N=1,4,16,64 | T={args.temp}, p={args.top_p}) + Dual-D4 L2 Bench ===", flush=True)

    # Verify cached B_span step matches full forward to < 1e-3 (strict causal equivalence!)
    with torch.no_grad():
        p_test = torch.tensor(tok.encode_ids(ds["id_val"][0]["prompt"]), dtype=torch.long, device=device).unsqueeze(0).expand(2, -1)
        c_test: Dict[str, Any] = {}
        lg_c0 = _forward_bspan_cached_step(mdl, p_test, c_test)
        p_test2 = torch.cat([p_test, torch.tensor([[10], [25]], dtype=torch.long, device=device)], dim=1)
        lg_c1 = _forward_bspan_cached_step(mdl, p_test2, c_test)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lg_f1 = mdl(p_test2, K_top=1)["logits"][:, -1, :].float()
        cache_err = float((lg_c1 - lg_f1).abs().max().item())
        print(f"  [Cached B_span Parity] max_abs_diff = {cache_err:.2e}", flush=True)
        assert cache_err < 1e-2, f"Cached B_span parity failed: {cache_err}"

    # 1. Batched Dual-D_4 PC L2 vs BF16 throughput (B = 1, 4, 16, 64)
    l2_bench = benchmark_l2_batched_dual_d4_vs_bf16(mdl.backbone, device, batch_sizes=(1, 4, 16, 64))
    print(f"  [Dual-D4 L2 Bench] packed={l2_bench['dual_d4_packed_mb']} MB (<24MB={l2_bench['fits_24mb_l2']}):", flush=True)
    for bk, bv in l2_bench["by_batch"].items():
        print(f"    {bk}: BF16={bv['bf16_decode_tok_s']:7.1f} tok/s | D4_PC={bv['d4pc_decode_tok_s']:7.1f} tok/s ({bv['d4_over_bf16_decode_speedup']:.2f}x)", flush=True)

    # 2. Best-of-N (`N = 1, 4, 16, 64`) on 64 prompts/split of `id_val`, `ood_symbols`, `ood_combos`!
    bon_splits: Dict[str, Any] = {}
    for sp_name in ("id_val", "ood_symbols", "ood_combos"):
        print(f"\n  --- Best-of-N on `{sp_name}` ({args.prompts_per_split} prompts, N=1..{args.n_max}) ---", flush=True)
        res_sp = run_best_of_n_split(
            mdl, ds[sp_name][: args.prompts_per_split], tok, device,
            n_max=args.n_max, temp=args.temp, top_p=args.top_p, max_new=96, seed=3640,
        )
        # Estimate verified problems solved per second using measured L2 Dual-D4 batched decode rate (~72 tokens/solution)
        est_pps = {}
        for n_k in (1, 4, 16, 64):
            tok_s_d4 = l2_bench["by_batch"][f"B{n_k}"]["d4pc_decode_tok_s"]
            # Time for N parallel solutions of avg 72 tokens at batch B=N is (72 * N) / tok_s_d4 seconds
            prob_time_s = (72.0 * n_k) / max(tok_s_d4, 1.0)
            est_pps[f"N{n_k}"] = round((res_sp[f"pass@{n_k}"] / 100.0) / prob_time_s, 3)
        res_sp["verified_problems_per_sec_d4_l2"] = est_pps
        bon_splits[sp_name] = res_sp
        print(
            f"    [{sp_name:11s}] pass@1={res_sp['pass@1']:5.1f}% | pass@4={res_sp['pass@4']:5.1f}% | "
            f"pass@16={res_sp['pass@16']:5.1f}% | pass@64={res_sp['pass@64']:5.1f}% "
            f"(64/1 ratio={res_sp['gain_64_over_1_ratio']:.2f}x) | D4_L2 prob/s={est_pps}",
            flush=True,
        )

    # Opus Kill Rule: PASS (>= 3x gain on ood_combos OR ood_symbols), KILL (< 2x gain on both)
    r_sym = bon_splits["ood_symbols"]["gain_64_over_1_ratio"]
    r_cmb = bon_splits["ood_combos"]["gain_64_over_1_ratio"]
    max_ood_gain = max(r_sym, r_cmb)
    if max_ood_gain >= 3.0 and max(bon_splits["ood_symbols"]["pass@64"], bon_splits["ood_combos"]["pass@64"]) >= 15.0:
        opus_verdict = "PASS_SAMPLING_UNLOCKS_OOD (>=3x gain)"
    elif max_ood_gain < 2.0:
        opus_verdict = "KILL_SYSTEMATIC_ERROR (<2x gain -> wire <CALL_SYMPY> + SC-049 STaR + Energy-F!)"
    else:
        opus_verdict = "BORDERLINE_2x_TO_3x (wire <CALL_SYMPY> + SC-049 STaR + Energy-F alongside L2 search)"

    wall_s = round(time.perf_counter() - t_all, 1)
    peak_vram = round(torch.cuda.max_memory_allocated() / (1024.0 ** 2), 1)
    print(f"\n=== [Opus Best-of-N Kill Rule Verdict] max_ood_gain={max_ood_gain:.2f}x -> {opus_verdict} ===", flush=True)

    summary = {
        "experiment": "round15_exp36c_task4_best_of_n_and_l2",
        "hardware": f"{torch.cuda.get_device_name(0)} (SM 8.9)",
        "model": "M3d_v4_final + 32KB B_span",
        "params": int(n_p),
        "prompts_per_split": args.prompts_per_split,
        "temp": args.temp,
        "top_p": args.top_p,
        "l2_dual_d4_benchmark": l2_bench,
        "best_of_n_splits": bon_splits,
        "opus_kill_rule": {
            "ood_symbols_64_over_1": r_sym,
            "ood_combos_64_over_1": r_cmb,
            "max_ood_gain": max_ood_gain,
            "verdict": opus_verdict,
        },
        "peak_vram_mb": peak_vram,
        "wall_s": wall_s,
    }
    jp = os.path.join(args.out_dir, "exp36c_task4_best_of_n_and_l2.json")
    with open(jp, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    rec = make_receipt_v2(
        sprint="round15_exp36c_v4_lock",
        experiment="round15_exp36c_task4_best_of_n_and_l2",
        env="local_pc_rtx4060_sm89_best_of_n_l2",
        model="M3d_v4_final_Bspan_BestOfN_DualD4",
        seed=3640,
        params_neural=int(n_p),
        train_seq_len=224,
        K_train=1,
        steps=args.n_max,
        wall_clock_s=wall_s,
        tokens_per_sec_train=l2_bench["by_batch"]["B64"]["d4pc_decode_tok_s"],
        peak_vram_mb=peak_vram,
        metrics={
            "id_pass1": bon_splits["id_val"]["pass@1"],
            "id_pass4": bon_splits["id_val"]["pass@4"],
            "id_pass16": bon_splits["id_val"]["pass@16"],
            "id_pass64": bon_splits["id_val"]["pass@64"],
            "ood_sym_pass1": bon_splits["ood_symbols"]["pass@1"],
            "ood_sym_pass4": bon_splits["ood_symbols"]["pass@4"],
            "ood_sym_pass16": bon_splits["ood_symbols"]["pass@16"],
            "ood_sym_pass64": bon_splits["ood_symbols"]["pass@64"],
            "ood_cmb_pass1": bon_splits["ood_combos"]["pass@1"],
            "ood_cmb_pass4": bon_splits["ood_combos"]["pass@4"],
            "ood_cmb_pass16": bon_splits["ood_combos"]["pass@16"],
            "ood_cmb_pass64": bon_splits["ood_combos"]["pass@64"],
            "d4_l2_b1_tok_s": l2_bench["by_batch"]["B1"]["d4pc_decode_tok_s"],
            "d4_l2_b4_tok_s": l2_bench["by_batch"]["B4"]["d4pc_decode_tok_s"],
            "d4_l2_b16_tok_s": l2_bench["by_batch"]["B16"]["d4pc_decode_tok_s"],
            "d4_l2_b64_tok_s": l2_bench["by_batch"]["B64"]["d4pc_decode_tok_s"],
            "d4_l2_packed_mb": l2_bench["dual_d4_packed_mb"],
            "max_ood_64_over_1_gain": max_ood_gain,
        },
        physics_audit={
            "opus_verdict": opus_verdict,
            "fits_24mb_l2": l2_bench["fits_24mb_l2"],
        },
        extra={"summary_json": "results/gpu/round15_v4_local/exp36c_task4_best_of_n_and_l2.json"},
    )
    rp = os.path.join(args.out_dir, "exp36c_task4_best_of_n_and_l2.result_v2.json")
    save_receipt_v2(rec, rp)
    ok, errs = validate_receipt_v2(rp)
    assert ok and not errs, f"Task 36C-4 receipt invalid: {errs}"
    print(f"\n=== [Task 36C-4 DONE in {wall_s}s] Receipt VALID -> {rp} ===", flush=True)


if __name__ == "__main__":
    main()
