#!/usr/bin/env python3
"""
C-Loop Gate G4 Tiny-Probes Runner (cloop_kit v1.2.3, Opus Round 27 F1/F6/Q1)
============================================================================
Supports all 3 G4 tiny-probe stages with per-seed Drive-mirrored crash-safe resume
and direct `cloop.gates.gate_g4` scoring (including v1.2.3's 24 seeds `50..73` and
`G4_S3_MODE_GUARD = 0.75`):

  1. `--mode s3_g4` (~55-75 min on L4):
     - Trains all 24 G4 seed pairs (`50..73 = C.TINY_SEEDS`) on the SAME GPU & v1.2.3 kit
       (`base` @ `plain_out_std = 0.02`, `loop` @ C's init `~0.00707`, `γ = 0.1`,
       `TINY_S3_STEPS = 2,400`, `L_tr = 32`, `50%` distractors, `lr_mult = 1.4142`, `z = 1e-4`).
     - Evaluates `base` at `L in {32, 128, 512, 2048}` and `loop` at `R in {2, 4, 8, 12}` x `L`.
     - Stores accuracies as fractions in `[0, 1]` matching `examples/results_example.json`.

  2. `--mode khop_pilot` (Opus R27 F6 convergence pilot on `DDWD` tiny stack):
     - Step 1 (seed 42, in-range ONLY `k = 1..4`): runs unlooped `base` (`plain_out_std = 0.02`)
       at `4,000`, `8,000`, `16,000` steps (continuing cleanly!) and selects the FIRST budget
       where mean exact match over `k = 1..4` reaches `>= 90%`. Stops & reports if `16,000` falls short.
     - Step 2 (pilot seeds `42..45` at locked budget): runs unlooped `base` at BOTH inits
       (`0.02` and `None` [C's init]) and keeps the higher mean on `k = 6, 8` (stronger baseline);
       also runs `loop` (`γ = 0.1`, C's init) to verify it clears the `50%` floor at `R = 8`
       and checks whether unlooped `k = 6/8` splits into two modes.

  3. `--mode khop_g4 --khop-steps <B> --khop-plain-std <0.02|none>`:
     - Trains all 24 G4 seed pairs (`50..73`) on C's tiny `DDWD` stack at the frozen pilot
       budget and winning baseline init, scores `k = 1..8` (`exact` & `restricted`), and runs `gate_g4`.

  4. `--mode all_g4` (runs `s3_g4` + `khop_pilot`; if `khop_pilot` passes without bimodal split,
     optionally continues straight into `khop_g4` when `--auto-khop-g4` is passed!).

Outputs (mirrored to `--mirror-dir`):
  - `cloop_g4_tiny_results.json` (ready to pass to `run_cloop_stage2_lm.py --tiny-json` or `score_gates.py`)
  - `cloop_g4_tiny_report.json` + `cloop_g4_tiny_report.result_v2.json` (validated Schema v2.0 receipt)
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import shutil
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_CLOUD_DIR = os.path.abspath(os.path.join(_THIS_DIR, ".."))
_REPO_ROOT = os.path.abspath(os.path.join(_CLOUD_DIR, ".."))
_CLOOP_ROOT = os.path.join(_CLOUD_DIR, "cloop_kit")
for _p in (_REPO_ROOT, _CLOOP_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from cloop import config as C, diagnostics, gates, khop  # noqa: E402
from cloop.depth import DepthSampler, depth_seed  # noqa: E402
from cloop.diagnostics import ClipCounter, SpikeMonitor  # noqa: E402
from cloop.losses import lm_loss  # noqa: E402
from cloop.models import non_embedding_params  # noqa: E402

from cloud_lab.colab.hardened_c_cloop import (  # noqa: E402
    HardenedCNameRoutedOptimizer,
    build_hardened_c_khop_twins,
    build_hardened_c_s3_twins,
    set_model_track_stats,
    set_model_wy_mode,
)
from cloud_lab.colab.run_cloop_stage0c import _train_one_s3_seed  # noqa: E402
from cloud_lab.colab.run_round11_48m_v3_colab import wsd_lr_factor  # noqa: E402
from cloud_lab.colab.run_round15_1d_exp37c_fix_and_37d_colab import get_amp_ctx_and_scaler  # noqa: E402
from cloud_lab.colab.run_step1_5b_8m_factorial import (  # noqa: E402
    _atomic_write_json,
    _mirror_file,
    _sanitize_json_obj,
    configure_vm_max_power,
)
from cloud_lab.colab.run_step1_5c_r_rescue_vs_hybrid import sample_distractor_s3_batch  # noqa: E402
from cloud_lab.receipt_v2 import make_receipt_v2, save_receipt_v2, validate_receipt_v2  # noqa: E402

EXPECTED_CONFIG_SHA256 = "b4665d1e25d2668eb8ca0af85133c50ada4480008aefd5fbe63b141fe3728f93"


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _restore_file_from_mirror(local_path: str, mirror_dir: str) -> bool:
    if os.path.isfile(local_path):
        return True
    if not mirror_dir:
        return False
    mp = os.path.join(mirror_dir, os.path.basename(local_path))
    if os.path.isfile(mp):
        os.makedirs(os.path.dirname(local_path), exist_ok=True)
        shutil.copy2(mp, local_path)
        return True
    return False


# =============================================================================
# 1. Mode A — G4 S_3 24-Seed Paired Evaluation (`50..73`)
# =============================================================================

def run_s3_g4(
    device: torch.device,
    amp_ctx,
    scaler,
    out_dir: str,
    mirror_dir: str,
    smoke_test: bool,
    gpu_name: str,
) -> Dict[str, Any]:
    print("\n=== [G4 S_3] 24-Seed Paired Evaluation (seeds 50..73, v1.2.3 mode guard >= 0.75 @ L2048) ===", flush=True)
    # Verify exact v1.2.3 tiny-twin init invariant before training
    b_chk, l_chk = build_hardened_c_s3_twins(
        seed=50, vocab=16, smoke_test=smoke_test, plain_out_std=C.TINY_PLAIN_OUT_STD, device=torch.device("cpu")
    )
    p_std = float(np.mean([p.detach().float().std().item() for n, p in b_chk.named_parameters() if n.endswith(C.C_CORE_OUT_SUFFIXES)]))
    l_std = float(np.mean([p.detach().float().std().item() for n, p in l_chk.named_parameters() if n.endswith(C.C_CORE_OUT_SUFFIXES)]))
    assert 0.015 <= p_std <= 0.025 and l_std < 0.012, f"Bad S3 twin init stds: plain={p_std}, loop={l_std}"
    del b_chk, l_chk

    steps = 12 if smoke_test else C.TINY_S3_STEPS
    B_s3 = 16 if smoke_test else 32
    L_tr = 16 if smoke_test else 32
    eval_Ls = (16, 64, 128, 256) if smoke_test else (32, 128, 512, 2048)
    seeds = [50, 51] if smoke_test else list(C.TINY_SEEDS)  # 50..73 (24 seeds!)

    rng_fx = np.random.default_rng(78000)
    tr_x_all, tr_y_all = sample_distractor_s3_batch(steps * B_s3, L_tr, rng_fx, 0.5)
    tr_x_all = tr_x_all.view(steps, B_s3, L_tr).to(device)
    tr_y_all = tr_y_all.view(steps, B_s3, L_tr).to(device)
    ev_sets = {
        L: tuple(t.to(device) for t in sample_distractor_s3_batch(16 if smoke_test else 64, L, np.random.default_rng(79000 + L), 0.5))
        for L in eval_Ls
    }

    prog_path = os.path.join(out_dir, "g4_s3_progress.json")
    if not smoke_test:
        _restore_file_from_mirror(prog_path, mirror_dir)
    prog: Dict[str, Any] = {
        "kit_version": "v1.2.3",
        "gpu_name": gpu_name,
        "steps": int(steps),
        "plain_out_std": float(C.TINY_PLAIN_OUT_STD),
        "base_raw": {},
        "loop_raw": {},
    }
    if os.path.isfile(prog_path) and not smoke_test:
        try:
            loaded = json.load(open(prog_path, "r", encoding="utf-8"))
            if loaded.get("kit_version") == "v1.2.3" and loaded.get("steps") == int(steps):
                if loaded.get("gpu_name") and loaded.get("gpu_name") != gpu_name:
                    print(
                        f"  [WARN] Resumed S3 progress came from {loaded['gpu_name']} vs current {gpu_name}! "
                        f"Opus R27 Q1 requires both twins of every G4 seed on the SAME GPU type.",
                        flush=True,
                    )
                prog = loaded
        except Exception:
            pass

    for sd in seeds:
        sk = str(sd)
        if sk not in prog["base_raw"]:
            r_b = _train_one_s3_seed(
                sd, False, C.INIT_GAMMA, steps, tr_x_all, tr_y_all, ev_sets,
                device, amp_ctx, scaler, smoke_test, lr_mult=1.4142,
            )
            r_b["gpu_name"] = gpu_name
            prog["base_raw"][sk] = r_b
            _atomic_write_json(prog_path, _sanitize_json_obj(prog))
            if mirror_dir:
                _mirror_file(prog_path, mirror_dir)
        else:
            r_b = prog["base_raw"][sk]

        if sk not in prog["loop_raw"]:
            r_l = _train_one_s3_seed(
                sd, True, C.INIT_GAMMA, steps, tr_x_all, tr_y_all, ev_sets,
                device, amp_ctx, scaler, smoke_test, lr_mult=1.4142,
            )
            r_l["gpu_name"] = gpu_name
            prog["loop_raw"][sk] = r_l
            _atomic_write_json(prog_path, _sanitize_json_obj(prog))
            if mirror_dir:
                _mirror_file(prog_path, mirror_dir)
        else:
            r_l = prog["loop_raw"][sk]

        lmax_k = f"L{eval_Ls[-1]}"
        print(
            f"  [G4 S_3 s{sd}] base({lmax_k})={r_b[lmax_k]:5.1f}% (L{eval_Ls[0]}={r_b[f'L{eval_Ls[0]}']:5.1f}%) | "
            f"loop R8({lmax_k})={r_l['by_R']['R8'][lmax_k]:5.1f}% (L{eval_Ls[0]}={r_l['by_R']['R8'][f'L{eval_Ls[0]}']:5.1f}%) | "
            f"exp=({r_b['strict_expansive_eigs']},{r_l['strict_expansive_eigs']})",
            flush=True,
        )

    # Convert percent [0..100] -> cloop_kit fraction [0..1] in `results_example.json` schema
    tiny_s3: Dict[str, Dict[str, Any]] = {"base": {}, "loop": {}}
    for sd in seeds:
        sk = str(sd)
        rb = prog["base_raw"][sk]
        rl = prog["loop_raw"][sk]
        tiny_s3["base"][sk] = {str(L): round(float(rb[f"L{L}"]) / 100.0, 4) for L in eval_Ls}
        tiny_s3["loop"][sk] = {
            str(R): {str(L): round(float(rl["by_R"][f"R{R}"][f"L{L}"]) / 100.0, 4) for L in eval_Ls}
            for R in C.TINY_R_EVAL
        }

    del tr_x_all, tr_y_all, ev_sets
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    base_lmax = [tiny_s3["base"][str(s)][str(eval_Ls[-1])] for s in seeds]
    loop_lmax = [tiny_s3["loop"][str(s)][str(C.TINY_R_GATE)][str(eval_Ls[-1])] for s in seeds]
    mode_count = sum(1 for v in base_lmax if v >= C.G4_S3_MODE_GUARD)
    summary = {
        "n_seeds": len(seeds),
        "eval_Ls": list(eval_Ls),
        "base_Lmax_mean": round(float(np.mean(base_lmax)), 4),
        "loop_R8_Lmax_mean": round(float(np.mean(loop_lmax)), 4),
        "diff_points_R8_Lmax": round(100.0 * (float(np.mean(loop_lmax)) - float(np.mean(base_lmax))), 2),
        "unlooped_mode_ge75_count": int(mode_count),
        "unlooped_mode_seen": bool(mode_count >= 1),
        "total_strict_expansive_eigs": sum(
            int(prog["base_raw"][str(s)]["strict_expansive_eigs"]) + int(prog["loop_raw"][str(s)]["strict_expansive_eigs"])
            for s in seeds
        ),
    }
    print(f"  [G4 S_3 SUMMARY] {summary}", flush=True)
    return {"tiny_s3": tiny_s3, "summary": summary, "raw": prog}


# =============================================================================
# 2. Tiny k-Hop Training Primitive (`DDWD` Hardened C Stack)
# =============================================================================

def _train_one_khop_seed(
    seed: int,
    is_loop: bool,
    steps: int,
    plain_out_std: Optional[float],
    batch_size: int,
    eval_n: int,
    eval_ks: Sequence[int],
    device: torch.device,
    amp_ctx,
    scaler,
    smoke_test: bool,
    lr_mult: float = 1.4142,
    milestones: Sequence[int] = (),
) -> Dict[str, Any]:
    """Train one `DDWD` Hardened C tiny twin on `khop.TrainStream` with `HardenedCNameRoutedOptimizer`."""
    t0 = time.time()
    base, loop = build_hardened_c_khop_twins(
        seed=seed, vocab=khop.VOCAB, smoke_test=smoke_test,
        init_gamma=C.INIT_GAMMA, plain_out_std=plain_out_std, device=device,
    )
    mdl = loop if is_loop else base
    set_model_wy_mode(mdl, "wy_train" if device.type == "cuda" else "seq")
    set_model_track_stats(mdl, False)
    opt = HardenedCNameRoutedOptimizer(
        mdl, c24_n_layers=4, base_lr=0.004, muon_lr=0.028, lr_mult=lr_mult, wd=0.05
    )
    stream = khop.TrainStream(seed=seed, batch_size=batch_size, train_k=C.KHOP_TRAIN_K)
    sampler = DepthSampler(depth_seed(seed)) if is_loop else None
    monitor = SpikeMonitor(factor=C.SPIKE_FACTOR, steps=C.SPIKE_STEPS)
    clips = ClipCounter(1.0)
    ms_set = set(int(m) for m in milestones if 1 <= int(m) <= steps)

    def _eval_current(ks_ev: Sequence[int]) -> Dict[str, Any]:
        mdl.eval()
        set_model_wy_mode(mdl, "wy_ieee" if device.type == "cuda" else "seq")
        if is_loop:
            by_R: Dict[str, Dict[str, float]] = {}
            by_R_rest: Dict[str, Dict[str, float]] = {}
            for R_ev in C.TINY_R_EVAL:
                with amp_ctx():
                    ev = khop.evaluate(
                        lambda x, _R=R_ev: mdl(x, R=_R), ks=ks_ev, n=eval_n, batch_size=64, device=device
                    )
                by_R[str(R_ev)] = {str(k): round(float(v["exact"]), 4) for k, v in ev.items()}
                by_R_rest[str(R_ev)] = {str(k): round(float(v["restricted"]), 4) for k, v in ev.items()}
            mdl.train()
            set_model_wy_mode(mdl, "wy_train" if device.type == "cuda" else "seq")
            return {"exact_by_R": by_R, "restricted_by_R": by_R_rest}
        with amp_ctx():
            ev = khop.evaluate(mdl, ks=ks_ev, n=eval_n, batch_size=64, device=device)
        mdl.train()
        set_model_wy_mode(mdl, "wy_train" if device.type == "cuda" else "seq")
        return {
            "exact": {str(k): round(float(v["exact"]), 4) for k, v in ev.items()},
            "restricted": {str(k): round(float(v["restricted"]), 4) for k, v in ev.items()},
        }

    nonfinite = False
    spike_abort = False
    last_ce = 0.0
    milestone_evals: Dict[str, Any] = {}
    mdl.train()
    for step in range(steps):
        opt.set_lr_factor(wsd_lr_factor(step, steps, warmup_frac=0.05, quench_start=0.75, min_ratio=0.05))
        opt.zero_grad(set_to_none=True)
        _, x, y, _ = stream.batch(step)
        x, y = x.to(device), y.to(device)
        with amp_ctx():
            if is_loop:
                logits = mdl(x, r_pre=sampler.draw())
            else:
                logits = mdl(x)
            loss, ce, _ = lm_loss(logits[:, -1:, :], y[:, None], z_coef=C.Z_LOSS)
        if not torch.isfinite(loss):
            nonfinite = True
            break
        last_ce = float(ce.detach().item())
        scaler.scale(loss).backward()
        if scaler.is_enabled():
            scaler.unscale_(opt.adam)
        gn = torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
        clips.update(float(gn))
        opt.step(scaler)
        if monitor.update(last_ce):
            spike_abort = True
            break
        if (step + 1) in ms_set and (step + 1) < steps:
            milestone_evals[str(step + 1)] = _eval_current(C.KHOP_TRAIN_K)

    final_ev = _eval_current(eval_ks) if (not nonfinite and not spike_abort) else {}
    row: Dict[str, Any] = {
        "seed": int(seed),
        "arm": "loop" if is_loop else "base",
        "plain_out_std": plain_out_std if not is_loop else None,
        "steps": int(steps),
        "non_embed_params": int(non_embedding_params(mdl)),
        "wall_s": round(time.time() - t0, 2),
        "final_ce": round(last_ce, 4),
        "clip_fraction": round(float(clips.fraction), 4),
        "nonfinite": bool(nonfinite),
        "spike_abort": bool(spike_abort),
        "eval": final_ev,
        "milestones": milestone_evals,
    }
    if is_loop and not nonfinite and not spike_abort:
        row["learned_scalars"] = diagnostics.loop_scalars(mdl)
    del mdl, base, loop, opt
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return row


# =============================================================================
# 3. Mode B — Opus R27 F6 k-Hop Convergence Pilot (Seeds 42..45 ONLY)
# =============================================================================

def run_khop_pilot(
    device: torch.device,
    amp_ctx,
    scaler,
    out_dir: str,
    mirror_dir: str,
    smoke_test: bool,
) -> Dict[str, Any]:
    print("\n=== [G4 k-Hop Pilot (Opus R27 F6)] DDWD Convergence Budget & Init Calibration ===", flush=True)
    budgets = (10, 20) if smoke_test else (4000, 8000, 16000)
    batch_size = 16 if smoke_test else 64
    eval_n = 32 if smoke_test else C.KHOP_TEST_N
    eval_ks = (1, 2, 3, 4, 6, 8) if smoke_test else C.KHOP_TEST_K
    pilot_seeds = [42, 43] if smoke_test else [42, 43, 44, 45]

    prog_path = os.path.join(out_dir, "g4_khop_pilot_progress.json")
    if not smoke_test:
        _restore_file_from_mirror(prog_path, mirror_dir)
    prog: Dict[str, Any] = {"step1_budget_sweep": {}, "step2_init_compare": {"std002": {}, "c_init": {}, "loop": {}}}
    if os.path.isfile(prog_path) and not smoke_test:
        try:
            prog = json.load(open(prog_path, "r", encoding="utf-8"))
        except Exception:
            pass

    def _save() -> None:
        _atomic_write_json(prog_path, _sanitize_json_obj(prog))
        if mirror_dir:
            _mirror_file(prog_path, mirror_dir)

    # Step 1: seed 42 unlooped at 4k, 8k, 16k — judge IN-RANGE ONLY (k=1..4 >= 0.90)
    locked_steps: Optional[int] = None
    for b_st in budgets:
        bk = str(b_st)
        if bk not in prog["step1_budget_sweep"]:
            r = _train_one_khop_seed(
                seed=42, is_loop=False, steps=b_st, plain_out_std=C.TINY_PLAIN_OUT_STD,
                batch_size=batch_size, eval_n=eval_n, eval_ks=C.KHOP_TRAIN_K,
                device=device, amp_ctx=amp_ctx, scaler=scaler, smoke_test=smoke_test,
            )
            prog["step1_budget_sweep"][bk] = r
            _save()
        else:
            r = prog["step1_budget_sweep"][bk]
        ir_vals = [float(r["eval"]["exact"][str(k)]) for k in C.KHOP_TRAIN_K] if r.get("eval") else [0.0]
        ir_mean = float(np.mean(ir_vals))
        print(f"  [Pilot Step 1 s42 steps={b_st}] in-range k=1..4 exact={ir_mean:.4f} ({r['eval'].get('exact')}) wall={r['wall_s']}s", flush=True)
        if smoke_test or ir_mean >= 0.90:
            locked_steps = int(b_st)
            break

    if locked_steps is None:
        print("  [PILOT STOP] Unlooped DDWD did not reach 90% in-range mean by 16,000 steps; stopping & reporting.", flush=True)
        return {
            "status": "STOP_PILOT_BELOW_90",
            "locked_steps": None,
            "step1_budget_sweep": prog["step1_budget_sweep"],
        }

    # Step 2: pilot seeds 42..45 at locked_steps — compare plain init (0.02 vs C's) on k=6,8 + check loop floor
    print(f"  [Pilot Step 2] Locked budget={locked_steps}; comparing plain inits (0.02 vs C's) & checking loop floor on {pilot_seeds}", flush=True)
    for sd in pilot_seeds:
        sk = str(sd)
        for tag, is_lp, pstd in (
            ("std002", False, C.TINY_PLAIN_OUT_STD),
            ("c_init", False, None),
            ("loop", True, C.TINY_PLAIN_OUT_STD),
        ):
            if sk not in prog["step2_init_compare"][tag]:
                prog["step2_init_compare"][tag][sk] = _train_one_khop_seed(
                    seed=sd, is_loop=is_lp, steps=locked_steps, plain_out_std=pstd,
                    batch_size=batch_size, eval_n=eval_n, eval_ks=eval_ks,
                    device=device, amp_ctx=amp_ctx, scaler=scaler, smoke_test=smoke_test,
                )
                _save()

    def _mean_k68(tag: str) -> float:
        vs = []
        for sd in pilot_seeds:
            ev = prog["step2_init_compare"][tag][str(sd)].get("eval", {})
            if "exact" in ev:
                vs.extend([float(ev["exact"][str(k)]) for k in C.G4_KHOP_K if str(k) in ev["exact"]])
        return round(float(np.mean(vs)), 4) if vs else 0.0

    m_002 = _mean_k68("std002")
    m_c = _mean_k68("c_init")
    best_init_tag = "std002" if m_002 >= m_c else "c_init"
    best_plain_out_std: Optional[float] = C.TINY_PLAIN_OUT_STD if best_init_tag == "std002" else None

    # Check if winning unlooped init splits into two modes (high >= 0.75 vs low <= 0.35 on k=6 or k=8)
    win_k68_per_seed = [
        float(np.mean([float(prog["step2_init_compare"][best_init_tag][str(sd)]["eval"]["exact"][str(k)]) for k in C.G4_KHOP_K]))
        for sd in pilot_seeds
    ]
    bimodal_flag = (max(win_k68_per_seed) >= 0.75 and min(win_k68_per_seed) <= 0.35)

    # Check loop clears 50% floor on k=1..4 at R=8
    loop_ir_r8 = float(np.mean([
        float(prog["step2_init_compare"]["loop"][str(sd)]["eval"]["exact_by_R"][str(C.TINY_R_GATE)][str(k)])
        for sd in pilot_seeds for k in C.KHOP_TRAIN_K
    ]))
    loop_clears_floor = bool(smoke_test or loop_ir_r8 >= C.TINY_FLOOR)
    est_24_h = round(
        (24.0 * (float(prog["step2_init_compare"][best_init_tag][str(pilot_seeds[0])]["wall_s"])
                 + float(prog["step2_init_compare"]["loop"][str(pilot_seeds[0])]["wall_s"]))) / 3600.0,
        2,
    )
    status = "PILOT_READY_FOR_24_SEEDS" if (loop_clears_floor and not bimodal_flag) else (
        "PILOT_BIMODAL_EXTEND_GUARD_FIRST" if bimodal_flag else "PILOT_LOOP_BELOW_FLOOR"
    )
    print(
        f"  [Pilot SUMMARY] locked_steps={locked_steps} | k68(0.02)={m_002} vs k68(C)={m_c} -> winner={best_init_tag} | "
        f"loop_R8_in_range={loop_ir_r8:.4f} | bimodal={bimodal_flag} | est_24_pairs={est_24_h}h | status={status}",
        flush=True,
    )
    return {
        "status": status,
        "locked_steps": locked_steps,
        "mean_k68_std002": m_002,
        "mean_k68_c_init": m_c,
        "winning_plain_init_tag": best_init_tag,
        "winning_plain_out_std": best_plain_out_std,
        "winning_plain_k68_by_seed": {str(s): round(v, 4) for s, v in zip(pilot_seeds, win_k68_per_seed)},
        "bimodal_split_detected": bimodal_flag,
        "loop_R8_in_range_mean": round(loop_ir_r8, 4),
        "loop_clears_floor": loop_clears_floor,
        "est_24_seed_pairs_hours": est_24_h,
        "raw": prog,
    }


# =============================================================================
# 4. Mode C — G4 k-Hop 24-Seed Paired Evaluation (`50..73`)
# =============================================================================

def run_khop_g4(
    steps: int,
    plain_out_std: Optional[float],
    device: torch.device,
    amp_ctx,
    scaler,
    out_dir: str,
    mirror_dir: str,
    smoke_test: bool,
    gpu_name: str,
) -> Dict[str, Any]:
    print(f"\n=== [G4 k-Hop] 24-Seed Paired Evaluation (seeds 50..73, steps={steps}, plain_out_std={plain_out_std}) ===", flush=True)
    batch_size = 16 if smoke_test else 64
    eval_n = 32 if smoke_test else C.KHOP_TEST_N
    eval_ks = (1, 2, 3, 4, 6, 8) if smoke_test else C.KHOP_TEST_K
    seeds = [50, 51] if smoke_test else list(C.TINY_SEEDS)

    prog_path = os.path.join(out_dir, "g4_khop_progress.json")
    if not smoke_test:
        _restore_file_from_mirror(prog_path, mirror_dir)
    prog: Dict[str, Any] = {
        "kit_version": "v1.2.3",
        "gpu_name": gpu_name,
        "steps": int(steps),
        "plain_out_std": plain_out_std,
        "base_raw": {},
        "loop_raw": {},
    }
    if os.path.isfile(prog_path) and not smoke_test:
        try:
            loaded = json.load(open(prog_path, "r", encoding="utf-8"))
            if loaded.get("steps") == int(steps) and loaded.get("plain_out_std") == plain_out_std:
                prog = loaded
        except Exception:
            pass

    for sd in seeds:
        sk = str(sd)
        if sk not in prog["base_raw"]:
            r_b = _train_one_khop_seed(
                sd, False, steps, plain_out_std, batch_size, eval_n, eval_ks,
                device, amp_ctx, scaler, smoke_test,
            )
            r_b["gpu_name"] = gpu_name
            prog["base_raw"][sk] = r_b
            _atomic_write_json(prog_path, _sanitize_json_obj(prog))
            if mirror_dir:
                _mirror_file(prog_path, mirror_dir)
        else:
            r_b = prog["base_raw"][sk]

        if sk not in prog["loop_raw"]:
            r_l = _train_one_khop_seed(
                sd, True, steps, plain_out_std, batch_size, eval_n, eval_ks,
                device, amp_ctx, scaler, smoke_test,
            )
            r_l["gpu_name"] = gpu_name
            prog["loop_raw"][sk] = r_l
            _atomic_write_json(prog_path, _sanitize_json_obj(prog))
            if mirror_dir:
                _mirror_file(prog_path, mirror_dir)
        else:
            r_l = prog["loop_raw"][sk]

        b6 = r_b["eval"].get("exact", {}).get("6", 0.0)
        l6 = r_l["eval"].get("exact_by_R", {}).get("8", {}).get("6", 0.0)
        b8 = r_b["eval"].get("exact", {}).get("8", 0.0)
        l8 = r_l["eval"].get("exact_by_R", {}).get("8", {}).get("8", 0.0)
        print(f"  [G4 k-Hop s{sd}] base(k6={b6:.3f}, k8={b8:.3f}) | loop R8(k6={l6:.3f}, k8={l8:.3f})", flush=True)

    tiny_khop: Dict[str, Dict[str, Any]] = {"base": {}, "loop": {}}
    for sd in seeds:
        sk = str(sd)
        tiny_khop["base"][sk] = prog["base_raw"][sk]["eval"].get("exact", {})
        tiny_khop["loop"][sk] = prog["loop_raw"][sk]["eval"].get("exact_by_R", {})
    return {"tiny_khop": tiny_khop, "raw": prog}


# =============================================================================
# 5. Main Orchestrator
# =============================================================================

def main() -> None:
    p = argparse.ArgumentParser(description="C-Loop G4 Tiny Probes Runner (v1.2.3, 24 seeds 50..73)")
    p.add_argument("--mode", choices=("s3_g4", "khop_pilot", "khop_g4", "all_g4"), default="s3_g4")
    p.add_argument("--out-dir", type=str, default=os.path.join(_CLOUD_DIR, "results", "cloop_g4_tiny"))
    p.add_argument("--mirror-dir", type=str, default="")
    p.add_argument("--khop-steps", type=int, default=4000, help="Frozen k-hop budget from --mode khop_pilot.")
    p.add_argument("--khop-plain-std", type=str, default="0.02", help="Winning plain init from pilot ('0.02' or 'none').")
    p.add_argument("--auto-khop-g4", action="store_true", help="In all_g4 mode, run khop_g4 automatically if pilot passes cleanly.")
    p.add_argument("--smoke-test", action="store_true")
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    if args.mirror_dir:
        os.makedirs(args.mirror_dir, exist_ok=True)

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hw = configure_vm_max_power(device)
    gpu_name = str(hw.get("gpu_name", "CPU"))
    amp_ctx, scaler, use_fp16, is_sm80_plus = get_amp_ctx_and_scaler(device)
    amp_dtype = "float16" if use_fp16 else ("bfloat16" if is_sm80_plus else "float32")
    cfg_sha = sha256_file(os.path.join(_CLOOP_ROOT, "cloop", "config.py"))
    sha_ok = (cfg_sha == EXPECTED_CONFIG_SHA256)

    print(
        f"=== C-Loop G4 Tiny Probes Runner (cloop_kit v1.2.3) ===\n"
        f"  mode={args.mode} | device={device} | gpu={gpu_name} | amp={amp_dtype} | "
        f"TINY_SEEDS={len(C.TINY_SEEDS)} ({C.TINY_SEEDS[0]}..{C.TINY_SEEDS[-1]}) | "
        f"config_sha_matches_v123={sha_ok}",
        flush=True,
    )

    tiny_path = os.path.join(args.out_dir, "cloop_g4_tiny_results.json")
    if not args.smoke_test:
        _restore_file_from_mirror(tiny_path, args.mirror_dir)
    tiny_bundle: Dict[str, Any] = {"tiny": {}}
    if os.path.isfile(tiny_path) and not args.smoke_test:
        try:
            tiny_bundle = json.load(open(tiny_path, "r", encoding="utf-8"))
        except Exception:
            pass

    s3_out = None
    pilot_out = None
    khop_out = None

    if args.mode in ("s3_g4", "all_g4"):
        s3_out = run_s3_g4(device, amp_ctx, scaler, args.out_dir, args.mirror_dir, args.smoke_test, gpu_name)
        tiny_bundle["tiny"]["s3"] = s3_out["tiny_s3"]
        _atomic_write_json(tiny_path, _sanitize_json_obj(tiny_bundle))
        if args.mirror_dir:
            _mirror_file(tiny_path, args.mirror_dir)

    if args.mode in ("khop_pilot", "all_g4"):
        pilot_out = run_khop_pilot(device, amp_ctx, scaler, args.out_dir, args.mirror_dir, args.smoke_test)
        if args.mode == "all_g4" and args.auto_khop_g4 and pilot_out["status"] == "PILOT_READY_FOR_24_SEEDS":
            khop_out = run_khop_g4(
                steps=int(pilot_out["locked_steps"]),
                plain_out_std=pilot_out["winning_plain_out_std"],
                device=device, amp_ctx=amp_ctx, scaler=scaler,
                out_dir=args.out_dir, mirror_dir=args.mirror_dir,
                smoke_test=args.smoke_test, gpu_name=gpu_name,
            )
            tiny_bundle["tiny"]["khop"] = khop_out["tiny_khop"]

    if args.mode == "khop_g4":
        pstd = None if args.khop_plain_std.lower() == "none" else float(args.khop_plain_std)
        k_steps = 12 if args.smoke_test else int(args.khop_steps)
        khop_out = run_khop_g4(
            steps=k_steps, plain_out_std=pstd, device=device, amp_ctx=amp_ctx, scaler=scaler,
            out_dir=args.out_dir, mirror_dir=args.mirror_dir, smoke_test=args.smoke_test, gpu_name=gpu_name,
        )
        tiny_bundle["tiny"]["khop"] = khop_out["tiny_khop"]

    _atomic_write_json(tiny_path, _sanitize_json_obj(tiny_bundle))
    if args.mirror_dir:
        _mirror_file(tiny_path, args.mirror_dir)

    g4_verdict = gates.gate_g4(tiny_bundle)
    wall_total = round(time.perf_counter() - t0, 1)

    report = {
        "experiment": "cloop_g4_tiny_probes_v1_2_3",
        "kit_version": "v1.2.3",
        "config_py_sha256": cfg_sha,
        "config_sha_matches_v123": sha_ok,
        "mode": args.mode,
        "hardware": hw,
        "amp_dtype": amp_dtype,
        "smoke_test": bool(args.smoke_test),
        "s3_g4": s3_out["summary"] if s3_out else None,
        "khop_pilot": {k: v for k, v in pilot_out.items() if k != "raw"} if pilot_out else None,
        "g4_gate_result": g4_verdict,
        "total_wall_s": wall_total,
    }
    rep_path = os.path.join(args.out_dir, "cloop_g4_tiny_report.json")
    _atomic_write_json(rep_path, _sanitize_json_obj(report))
    if args.mirror_dir:
        _mirror_file(rep_path, args.mirror_dir)

    rec = make_receipt_v2(
        sprint="step1_5d_cloop_g4_tiny",
        experiment="cloop_g4_tiny_probes_v1_2_3",
        env="colab_gpu" if device.type == "cuda" else "cloud_cpu_smoke",
        model="HardenedC_Tiny_Twins_v1_2_3",
        seed=50,
        params_neural=353040,
        train_seq_len=32,
        K_train=int(C.TINY_R_GATE),
        steps=int(C.TINY_S3_STEPS),
        wall_clock_s=wall_total,
        tokens_per_sec_train=0.0,
        peak_vram_mb=round(float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 2), 1) if device.type == "cuda" else 0.0,
        metrics={
            "mode": args.mode,
            "g4_verdict": g4_verdict["verdict"],
            "g4_passed_on": g4_verdict.get("passed_on", []),
            "config_sha_matches_v123": sha_ok,
            "s3_unlooped_mode_seen": s3_out["summary"]["unlooped_mode_seen"] if s3_out else None,
            "s3_diff_points_R8_Lmax": s3_out["summary"]["diff_points_R8_Lmax"] if s3_out else None,
            "khop_pilot_status": pilot_out["status"] if pilot_out else None,
            "total_wall_s": wall_total,
        },
        extra={
            "kit_version": "v1.2.3",
            "config_py_sha256": cfg_sha,
            "gpu": gpu_name,
            "smoke_test": bool(args.smoke_test),
        },
    )
    v2_path = os.path.join(args.out_dir, "cloop_g4_tiny_report.result_v2.json")
    save_receipt_v2(rec, v2_path)
    ok_v2, errs_v2 = validate_receipt_v2(v2_path)
    assert ok_v2, f"Receipt v2 validation failed: {errs_v2}"
    if args.mirror_dir:
        _mirror_file(v2_path, args.mirror_dir)

    print(f"\n[DONE G4] verdict={g4_verdict['verdict']} | note={g4_verdict.get('note')} | v2_valid={ok_v2} | wall={wall_total:.1f}s", flush=True)


if __name__ == "__main__":
    main()
