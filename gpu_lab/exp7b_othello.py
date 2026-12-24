"""
Sprint 2 — Track 2B: 8x8 Othello Shootout (RTX 4060) & Gate-2 Unburying Audit.

Tests Korobochka's `43713.jpg` & `@cirnohappy`'s 12 KB claims via a strict 2x2 factorial + 6K SRAM scale:
  - 16K Scale (~16.1K params = 31.4 KB Q1.15, < 0.5% spread):
      su2_16k_unburied   (0.5% readout)   vs.  su2_16k_buried   (~43% readout MLP)
      d4cnn_16k_unburied (0.5% readout)   vs.  d4cnn_16k_buried (~43% readout MLP)
  - 6K SRAM Scale (~6.0K params = 11.7 KB Q1.15, matching @cirnohappy's 12 KB table!):
      su2_6k_unburied    (0.8% readout)   vs.  d4cnn_6k_unburied (0.8% readout)

Measures on every model:
  1. Unseen 3,000-position Oracle Test: Top-1 accuracy, mean move regret (centi-discs), value MSE,
     and exact zero-calibration Q1.15 / W8A8 / W4A4 Top-1 accuracy!
  2. 200-Game Paired Matches (100 distinct 4-ply openings x 2 color swaps, exact Wilson 95% CIs):
     - 0-ply raw policy vs. Random, AB(d=1), AB(d=2)
     - Direct 0-ply head-to-head: su2_16k_unburied vs. d4cnn_16k_unburied (and 6K pair!)
     - Direct equal-wall-clock search head-to-head (fixed 4 ms/move iterative-deepening alpha-beta
       using each model's neural value + policy move ordering on CPU so FLOP speed differences count!).
  3. 2D SVD Spectroscopy (7x7 Micro & 15x15 Macro vs. Helmholtz/J1-J2/Cross/Clover + IR/UV ratio)
     AND empirical 64x64 Jacobian G_Neum vs. G_Dir + corner `a1` boundary amplification audit!
"""

from __future__ import annotations
import argparse
import json
import math
import os
import sys
import time
from typing import Callable, Dict, List, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CODE_DIR = os.path.join(_REPO_ROOT, "code")
for p in (_REPO_ROOT, _CODE_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from models import count_params  # noqa: E402
from cloud_lab.receipt_v2 import (  # noqa: E402
    evaluate_quantized_wXaX,
    make_receipt_v2,
    quantize_weights_copy,
    save_receipt_v2,
)
from gpu_lab.models_2d import (  # noqa: E402
    D4LoopedCNN2D,
    SpinorLLG2D,
    readout_param_fraction,
)
from gpu_lab.audit_2d import audit_2d_physics, audit_othello_greens_bc  # noqa: E402
from gpu_lab.othello_engine import (  # noqa: E402
    apply_move_bb,
    bb_to_planes,
    generate_random_openings,
    legal_moves_bb,
    make_ab_player,
    make_random_player,
    play_paired_match,
    popcount64,
)


MODELS_2B = [
    "su2_16k_unburied",
    "su2_16k_buried",
    "d4cnn_16k_unburied",
    "d4cnn_16k_buried",
    "su2_6k_unburied",
    "d4cnn_6k_unburied",
]


def build_othello_model(name: str) -> nn.Module:
    if name == "su2_16k_unburied":
        return SpinorLLG2D(4, 1, n_heads=12, d_ff=52, K=6, use_precession=True, torque_gated=True,
                           spatial_mode="othello", k_micro=7, k_macro=15, task_type="othello", buried_mlp=False)
    elif name == "su2_16k_buried":
        return SpinorLLG2D(4, 1, n_heads=9, d_ff=35, K=6, use_precession=True, torque_gated=True,
                           spatial_mode="othello", k_micro=7, k_macro=15, task_type="othello", buried_mlp=True, buried_hidden=64)
    elif name == "d4cnn_16k_unburied":
        return D4LoopedCNN2D(4, 1, d_model=36, n_groups=12, d_ff=52, K=6,
                             spatial_mode="othello", k_micro=7, k_macro=15, task_type="othello", buried_mlp=False)
    elif name == "d4cnn_16k_buried":
        return D4LoopedCNN2D(4, 1, d_model=27, n_groups=9, d_ff=35, K=6,
                             spatial_mode="othello", k_micro=7, k_macro=15, task_type="othello", buried_mlp=True, buried_hidden=64)
    elif name == "su2_6k_unburied":
        return SpinorLLG2D(4, 1, n_heads=7, d_ff=27, K=6, use_precession=True, torque_gated=True,
                           spatial_mode="othello", k_micro=7, k_macro=15, task_type="othello", buried_mlp=False)
    elif name == "d4cnn_6k_unburied":
        return D4LoopedCNN2D(4, 1, d_model=21, n_groups=7, d_ff=27, K=6,
                             spatial_mode="othello", k_micro=7, k_macro=15, task_type="othello", buried_mlp=False)
    raise ValueError(name)


def _scores_to_soft_policy(scores: torch.Tensor, temp: float = 25.0) -> Tuple[torch.Tensor, torch.Tensor]:
    """Convert raw oracle scores [N, 64] (-1e9 illegal) -> (soft_probs [N, 64], legal_mask [N, 64])."""
    legal = scores > -1e8
    max_s = scores.masked_fill(~legal, -1e9).amax(dim=-1, keepdim=True)
    scaled = ((scores - max_s) / temp).masked_fill(~legal, -1e9)
    probs = F.softmax(scaled, dim=-1)
    return probs, legal


@torch.no_grad()
def eval_othello_oracle(
    model: nn.Module,
    x: torch.Tensor,
    scores: torch.Tensor,
    vals: torch.Tensor,
    K: int = 6,
    batch_size: int = 256,
) -> Dict[str, float]:
    model.eval()
    n = len(x)
    top1_hits = 0
    regrets = []
    val_sq_errs = []

    for i in range(0, n, batch_size):
        xb = x[i : i + batch_size]
        sc = scores[i : i + batch_size]
        vb = vals[i : i + batch_size]
        legal = sc > -1e8
        out = model(xb, K=K)
        logits = out["policy_logits"].float().masked_fill(~legal, -1e9)
        pred_sq = logits.argmax(dim=-1)
        best_sc = sc.masked_fill(~legal, -1e9).amax(dim=-1)
        chosen_sc = sc[torch.arange(len(xb), device=xb.device), pred_sq]
        # Exact tie-aware top-1 accuracy (credit if chosen move achieves oracle's max score!)
        top1_hits += (chosen_sc >= best_sc - 1e-4).sum().item()
        regrets.append((best_sc - chosen_sc).clamp_min(0.0).cpu().numpy())
        val_sq_errs.append((out["value"].float() - vb).pow(2).cpu().numpy())

    return {
        "top1_pct": round(100.0 * top1_hits / max(1, n), 2),
        "mean_regret": round(float(np.concatenate(regrets).mean()), 2),
        "value_mse": round(float(np.concatenate(val_sq_errs).mean()), 5),
    }


def make_0ply_neural_player(model: nn.Module, device: torch.device, K: int = 6) -> Callable[[int, int], int]:
    """Pure 0-ply raw policy neural player (single forward pass, zero lookahead!)."""
    model.eval()

    @torch.no_grad()
    def _play(me: int, opp: int) -> int:
        mv = int(legal_moves_bb(np.uint64(me), np.uint64(opp)))
        if mv == 0:
            return -1
        planes = bb_to_planes(np.array([me], dtype=np.uint64), np.array([opp], dtype=np.uint64))
        xb = torch.from_numpy(planes).to(device)
        logits = model(xb, K=K)["policy_logits"][0].float().cpu().numpy()
        best_sq = -1
        best_l = -1e18
        for sq in range(64):
            if (mv >> sq) & 1:
                if logits[sq] > best_l:
                    best_l = logits[sq]
                    best_sq = sq
        return best_sq

    return _play


def make_timed_search_neural_player(
    model_cpu: nn.Module,
    time_budget_ms: float = 5.0,
    K: int = 6,
) -> Tuple[Callable[[int, int], int], Dict[str, float]]:
    """Equal-wall-clock iterative-deepening alpha-beta search using the neural model on CPU!

    Using CPU single-threaded execution gives a crystal-clear, hardware-authentic SRAM/edge
    equal-wall-clock comparison: faster models genuinely search more nodes & deeper plies
    within the identical `time_budget_ms` per move!
    """
    model_cpu.eval()
    stats = {"nodes": 0, "moves": 0, "depth_sum": 0}
    budget_s = time_budget_ms / 1000.0

    @torch.no_grad()
    def _eval_leaf(me: int, opp: int) -> Tuple[float, np.ndarray]:
        stats["nodes"] += 1
        planes = bb_to_planes(np.array([me], dtype=np.uint64), np.array([opp], dtype=np.uint64))
        out = model_cpu(torch.from_numpy(planes), K=K)
        return float(out["value"][0].item()), out["policy_logits"][0].float().numpy()

    def _ab(me: int, opp: int, depth: int, alpha: float, beta: float, deadline: float, passed: int) -> Tuple[float, bool]:
        if time.perf_counter() >= deadline:
            return 0.0, True
        mv = int(legal_moves_bb(np.uint64(me), np.uint64(opp)))
        if mv == 0:
            if passed:
                diff = int(popcount64(np.uint64(me))) - int(popcount64(np.uint64(opp)))
                return (1.0 if diff > 0 else (-1.0 if diff < 0 else 0.0)), False
            v, timed_out = _ab(opp, me, depth, -beta, -alpha, deadline, 1)
            return -v, timed_out
        if depth <= 0:
            v, _ = _eval_leaf(me, opp)
            return v, False

        # Order moves by policy logits for sharp alpha-beta cutoffs
        _, logits = _eval_leaf(me, opp)
        legals = [sq for sq in range(64) if (mv >> sq) & 1]
        legals.sort(key=lambda s: logits[s], reverse=True)
        best = -2.0
        for sq in legals:
            n_me, n_opp = apply_move_bb(np.uint64(me), np.uint64(opp), np.int32(sq))
            v, timed_out = _ab(int(n_me), int(n_opp), depth - 1, -beta, -alpha, deadline, 0)
            if timed_out:
                return 0.0, True
            v = -v
            if v > best:
                best = v
            if v > alpha:
                alpha = v
            if alpha >= beta:
                break
        return best, False

    def _play(me: int, opp: int) -> int:
        mv = int(legal_moves_bb(np.uint64(me), np.uint64(opp)))
        if mv == 0:
            return -1
        legals = [sq for sq in range(64) if (mv >> sq) & 1]
        if len(legals) == 1:
            return legals[0]
        t0 = time.perf_counter()
        deadline = t0 + budget_s
        _, root_logits = _eval_leaf(me, opp)
        legals.sort(key=lambda s: root_logits[s], reverse=True)
        best_move = legals[0]
        completed_d = 0
        for d in range(1, 6):
            if time.perf_counter() >= deadline:
                break
            alpha = -2.0
            cand_move = best_move
            aborted = False
            for sq in legals:
                n_me, n_opp = apply_move_bb(np.uint64(me), np.uint64(opp), np.int32(sq))
                v, timed_out = _ab(int(n_me), int(n_opp), d - 1, -2.0, -alpha, deadline, 0)
                if timed_out:
                    aborted = True
                    break
                v = -v
                if v > alpha:
                    alpha = v
                    cand_move = sq
            if not aborted:
                best_move = cand_move
                completed_d = d
            else:
                break
        stats["moves"] += 1
        stats["depth_sum"] += completed_d
        return best_move

    return _play, stats


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_npz", type=str, default=os.path.join(_REPO_ROOT, "data", "othello", "othello_d5_30k.npz"))
    p.add_argument("--models", nargs="+", default=MODELS_2B)
    p.add_argument("--steps", type=int, default=2500)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--match_openings", type=int, default=100, help="100 openings x 2 colors = 200 paired games")
    p.add_argument("--out_dir", type=str, default=os.path.join(_REPO_ROOT, "results", "gpu", "track2b"))
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out_dir, exist_ok=True)
    t_all = time.perf_counter()

    print(f"=== Sprint 2 Track 2B: 8x8 Othello Shootout on {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}) ===", flush=True)
    dat = np.load(args.data_npz)
    tr_x = torch.from_numpy(bb_to_planes(dat["train_me"], dat["train_opp"])).to(device)
    tr_sc = torch.from_numpy(dat["train_scores"]).to(device)
    tr_v = torch.tanh(torch.from_numpy(dat["train_val"]).to(device) / 250.0)
    tr_probs, tr_leg = _scores_to_soft_policy(tr_sc, temp=25.0)

    va_x = torch.from_numpy(bb_to_planes(dat["val_me"], dat["val_opp"])).to(device)
    va_sc = torch.from_numpy(dat["val_scores"]).to(device)
    va_v = torch.tanh(torch.from_numpy(dat["val_val"]).to(device) / 250.0)

    te_x = torch.from_numpy(bb_to_planes(dat["test_me"], dat["test_opp"])).to(device)
    te_sc = torch.from_numpy(dat["test_scores"]).to(device)
    te_v = torch.tanh(torch.from_numpy(dat["test_val"]).to(device) / 250.0)

    openings_200 = generate_random_openings(args.match_openings, n_plies=4, seed=999)
    openings_100 = openings_200[:50]  # 50 openings x 2 colors = 100 paired games for timed search
    ab1 = make_ab_player(1)
    ab2 = make_ab_player(2)
    rand_p = make_random_player(seed=777)

    trained_models: Dict[str, nn.Module] = {}
    recs: List[dict] = []

    for mname in args.models:
        torch.manual_seed(args.seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(args.seed)
            torch.cuda.reset_peak_memory_stats()
        rng = np.random.default_rng(args.seed)

        model = build_othello_model(mname).to(device)
        n_p, kb = count_params(model)
        buried_pct = readout_param_fraction(model)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        warmup = max(50, args.steps // 15)
        lam_fp = 0.05

        print(f"\n--- Training [{mname}] params={n_p:,} ({kb:.1f} KB Q1.15, buried={buried_pct:.1f}%) ---", flush=True)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        for step in range(1, args.steps + 1):
            model.train()
            idx = torch.from_numpy(rng.integers(0, len(tr_x), size=args.batch_size)).to(device)
            xb, pb, legb, vb = tr_x[idx], tr_probs[idx], tr_leg[idx], tr_v[idx]
            K_step = int(rng.integers(4, 9))

            lr_s = step / warmup if step < warmup else 0.05 + 0.95 * 0.5 * (
                1.0 + math.cos(math.pi * (step - warmup) / max(1, args.steps - warmup))
            )
            for g in opt.param_groups:
                g["lr"] = args.lr * lr_s

            opt.zero_grad(set_to_none=True)
            out = model(xb, K=K_step)
            logits = out["policy_logits"].masked_fill(~legb, -1e9)
            log_p = F.log_softmax(logits, dim=-1)
            # Soft policy cross-entropy over legal moves
            pol_loss = -(pb * log_p.masked_fill(~legb, 0.0)).sum(dim=-1).mean()
            val_loss = F.mse_loss(out["value"], vb)
            fp_w = lam_fp * min(1.0, max(0.0, (step - int(0.15 * args.steps)) / max(1, int(0.2 * args.steps))))
            loss = pol_loss + 0.5 * val_loss + fp_w * out["rho_term"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            if step % max(500, args.steps // 5) == 0 or step == args.steps:
                ev = eval_othello_oracle(model, va_x, va_sc, va_v, K=6)
                print(
                    f"  [{mname:18s}] step {step:4d}/{args.steps} ({time.perf_counter()-t0:5.1f}s) | "
                    f"pol={pol_loss.item():.3f} | val_top1={ev['top1_pct']:5.1f}% regret={ev['mean_regret']:5.1f} vmse={ev['value_mse']:.4f}",
                    flush=True,
                )

        if device.type == "cuda":
            torch.cuda.synchronize()
        wall_s = time.perf_counter() - t0
        peak_vram = (torch.cuda.max_memory_allocated() / (1024.0 ** 2)) if device.type == "cuda" else 0.0

        # 1. Test Oracle Accuracy + Zero-Calibration Q1.15 / W8A8 / W4A4
        te_fp32 = eval_othello_oracle(model, te_x, te_sc, te_v, K=6)
        te_q15 = eval_othello_oracle(quantize_weights_copy(model, bits=16), te_x, te_sc, te_v, K=6)
        te_w8 = evaluate_quantized_wXaX(model, lambda m: eval_othello_oracle(m, te_x, te_sc, te_v, K=6)["top1_pct"], w_bits=8, a_bits=8)
        te_w4 = evaluate_quantized_wXaX(model, lambda m: eval_othello_oracle(m, te_x, te_sc, te_v, K=6)["top1_pct"], w_bits=4, a_bits=4)

        # 2. 0-Ply Paired Matches (200 games each vs Random, AB-d1, AB-d2)
        p0 = make_0ply_neural_player(model, device=device, K=6)
        m_rand = play_paired_match(p0, rand_p, openings_200)
        m_ab1 = play_paired_match(p0, ab1, openings_200)
        m_ab2 = play_paired_match(p0, ab2, openings_200)

        # 3. 2D SVD Spectroscopy + Corner `a1` G_Neum vs G_Dir Green's Audit!
        pa = audit_2d_physics(model, te_x[:16], K_base=6, K_extra=4)
        greens_bc = audit_othello_greens_bc(model, te_x[:8])

        ckpt_abs = os.path.join(args.out_dir, f"othello_{mname}_s{args.seed}.pt")
        torch.save({"task": "othello_8x8", "model": mname, "seed": args.seed, "state_dict": {k: v.cpu() for k, v in model.state_dict().items()}}, ckpt_abs)

        metrics = {
            "test_top1_pct": te_fp32["top1_pct"],
            "test_regret": te_fp32["mean_regret"],
            "test_value_mse": te_fp32["value_mse"],
            "test_top1_q15": te_q15["top1_pct"],
            "test_top1_w8a8": round(te_w8, 2),
            "test_top1_w4a4": round(te_w4, 2),
            "buried_readout_pct": round(buried_pct, 2),
            "win_vs_random_pct": m_rand["score_pct"],
            "win_vs_ab1_pct": m_ab1["score_pct"],
            "win_vs_ab2_pct": m_ab2["score_pct"],
        }
        rec = make_receipt_v2(
            sprint="sprint2",
            experiment="track2b_othello_8x8",
            env="local_rtx4060" if device.type == "cuda" else "cpu",
            model=mname,
            seed=args.seed,
            params_neural=n_p,
            train_seq_len=64,
            K_train=6,
            steps=args.steps,
            wall_clock_s=wall_s,
            tokens_per_sec_train=(args.steps * args.batch_size * 64) / max(1e-6, wall_s),
            peak_vram_mb=peak_vram,
            metrics=metrics,
            physics_audit=pa,
            checkpoint_path=os.path.relpath(ckpt_abs, _REPO_ROOT).replace("\\", "/"),
            extra={
                "matches_200g": {"vs_random": m_rand, "vs_ab1": m_ab1, "vs_ab2": m_ab2},
                "greens_bc_audit": greens_bc,
            },
        )
        save_receipt_v2(rec, os.path.join(args.out_dir, f"othello_{mname}_s{args.seed}.result_v2.json"))
        recs.append(rec)
        trained_models[mname] = model
        mic_ir = pa["svd_2d"]["micro"]["ir_energy_frac"]
        mac_ir = pa["svd_2d"]["macro"]["ir_energy_frac"]
        print(
            f"  DONE [{mname:18s}] Top1={te_fp32['top1_pct']:5.1f}% (W8={te_w8:5.1f}% W4={te_w4:5.1f}%) | "
            f"vsRand={m_rand['score_pct']:5.1f}% vsAB1={m_ab1['score_pct']:5.1f}% vsAB2={m_ab2['score_pct']:5.1f}% | "
            f"G_Dir={greens_bc['r2_g_dir']:.3f} G_Neu={greens_bc['r2_g_neum']:.3f} a1/d4={greens_bc['a1_to_d4_self_ratio']:.2f} | "
            f"IR(mic/mac)={mic_ir:.2f}/{mac_ir:.2f} | S_act={pa['s_act']:.2f}",
            flush=True,
        )

    # 4. Direct Head-to-Head Paired Matches (0-ply raw + Equal-Wall-Clock Search!)
    h2h = {}
    print("\n================ DIRECT HEAD-TO-HEAD MATCHES (Wilson 95% CI) ================", flush=True)
    for pair_name, a_name, b_name in [
        ("0ply_16k_su2_vs_d4cnn", "su2_16k_unburied", "d4cnn_16k_unburied"),
        ("0ply_16k_su2_unburied_vs_buried", "su2_16k_unburied", "su2_16k_buried"),
        ("0ply_16k_d4cnn_unburied_vs_buried", "d4cnn_16k_unburied", "d4cnn_16k_buried"),
        ("0ply_6k_su2_vs_d4cnn", "su2_6k_unburied", "d4cnn_6k_unburied"),
    ]:
        if a_name in trained_models and b_name in trained_models:
            res_m = play_paired_match(
                make_0ply_neural_player(trained_models[a_name], device, K=6),
                make_0ply_neural_player(trained_models[b_name], device, K=6),
                openings_200,
            )
            h2h[pair_name] = res_m
            print(f"  {pair_name:36s}: {res_m['score_pct']:5.1f}% [{res_m['wilson95_lo']:.1f}%, {res_m['wilson95_hi']:.1f}%] ({res_m['wins']}W-{res_m['draws']}D-{res_m['losses']}L, d={res_m['mean_disc_diff']:+.2f})", flush=True)

    # Equal-wall-clock search (4.0 ms/move on CPU, 100 paired games): tests true SRAM/edge search parity!
    if "su2_16k_unburied" in trained_models and "d4cnn_16k_unburied" in trained_models:
        torch.set_num_threads(1)
        m_a_cpu = build_othello_model("su2_16k_unburied").cpu()
        m_a_cpu.load_state_dict({k: v.cpu() for k, v in trained_models["su2_16k_unburied"].state_dict().items()})
        m_b_cpu = build_othello_model("d4cnn_16k_unburied").cpu()
        m_b_cpu.load_state_dict({k: v.cpu() for k, v in trained_models["d4cnn_16k_unburied"].state_dict().items()})
        pa_t, sa_t = make_timed_search_neural_player(m_a_cpu, time_budget_ms=4.0, K=6)
        pb_t, sb_t = make_timed_search_neural_player(m_b_cpu, time_budget_ms=4.0, K=6)
        res_eq = play_paired_match(pa_t, pb_t, openings_100)
        res_eq["su2_avg_nodes_per_move"] = round(sa_t["nodes"] / max(1, sa_t["moves"]), 1)
        res_eq["d4cnn_avg_nodes_per_move"] = round(sb_t["nodes"] / max(1, sb_t["moves"]), 1)
        res_eq["su2_avg_depth"] = round(sa_t["depth_sum"] / max(1, sa_t["moves"]), 2)
        res_eq["d4cnn_avg_depth"] = round(sb_t["depth_sum"] / max(1, sb_t["moves"]), 2)
        h2h["equal_wallclock_4ms_cpu_16k_su2_vs_d4cnn"] = res_eq
        print(
            f"  {'equal_wallclock_4ms_16k_su2_vs_d4cnn':36s}: {res_eq['score_pct']:5.1f}% [{res_eq['wilson95_lo']:.1f}%, {res_eq['wilson95_hi']:.1f}%] "
            f"| nodes/mv: su2={res_eq['su2_avg_nodes_per_move']} vs d4cnn={res_eq['d4cnn_avg_nodes_per_move']} "
            f"| depth: {res_eq['su2_avg_depth']} vs {res_eq['d4cnn_avg_depth']}",
            flush=True,
        )

    sum_fp = os.path.join(args.out_dir, f"track2b_summary_s{args.seed}.json")
    with open(sum_fp, "w", encoding="utf-8") as f:
        json.dump({"elapsed_s": round(time.perf_counter() - t_all, 1), "models": recs, "head_to_head": h2h}, f, indent=2)
    print(f"\nSaved Track 2B summary -> {sum_fp} (total {time.perf_counter()-t_all:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
