#!/usr/bin/env python3
"""
C-Loop Stage 1 Runner (cloop_kit v1.2.2) — Check 4 Gate + C24 Shape & LR Selection
==================================================================================
Runs on Google Colab NVIDIA L4 / A100 / T4 (or CPU `--smoke-test`) with full
per-seed / per-run + rolling checkpoint resume mirrored to Google Drive.

Execution flow (pre-registered in `cloud_lab/cloop_kit/cloop/config.py` v1.2.2):
  0. Pre-registration check:
     - Records `sha256sum` of `cloud_lab/cloop_kit/cloop/config.py` (expected frozen
       v1.2.2 hash: `378fed7464ac1c37c795188a6a3db2511433df393c656a5c6af27796c653f3d0`).
     - Verifies `L12`, `L16`, `L24` C24 non-embedding budgets via `check_param_budget`.
  1. Phase 0 — Check 4 Gate (~12 min on L4):
     - Trains 8 seeds (`42..49`, `C.S3_PILOT_SEEDS`, NEVER G4 seeds `50..57`) of the
       unlooped Suite 4B `A2` plain twin (`plain_out_std = 0.02 = C.TINY_PLAIN_OUT_STD`,
       `2,400` steps, `L_tr = 32`, `50%` distractors, `lr_mult = 1.4142`, `z_coef = 1e-4`).
     - Asserts `o_proj`/`w_down` init std ≈ `0.02` before training.
     - Fail-closed gate:
         * `L128 mean >= 90.0%` & `strict_expansive_eigs == 0` & finite -> `PASS`
         * `75.0% <= L128 mean < 90.0%` & `strict_expansive_eigs == 0` & finite -> `PASS_WITH_NOTE`
         * Otherwise -> `STOP_CHECK4_BELOW_75` (writes report & stops BEFORE Stage 1!).
  2. Phase 1A — C24 Shape Selection (`L12` vs `L16` vs `L24`, `SELECT_SEEDS = (41, 42)`):
     - Trains `C24` (`PlainLM`) on `L12 (d=480)`, `L16 (d=416)`, `L24 (d=352)` with
       `seed = 41` at `lr_mult = 1.4142`, `lm_loss` (`z = 1e-4`), `bf16_tail_ptq`
       (WSD + final-10% SWA + Dual-D4 PC PTQ), exact `DATA_ORDER_OFFSET = 15300`.
     - If top-2 shapes are within `0.010` ID BPB (mean of Wiki + Code D4 PC PTQ),
       runs `seed = 42` tie-breaker on the top-2 shapes and picks lowest 2-seed mean.
  3. Phase 1B — C24 LR Bracket on Winning Shape (`seed = 42`):
     - Tests `lr_mult in (1.0, 1.4142, 2.0)` (reuses `seed 42 @ 1.4142` if already run
       in Phase 1A tie-breaker).
     - If an outer edge (`1.0` or `2.0`) beats `1.4142` by `> 0.005` ID BPB, tests one
       adjacent step (`0.7071` or `2.8284`) to verify an interior optimum.
  4. Phase 1C — Winning-Shape `choose_gamma` & Throughput Calibration:
     - Runs v1.2 `choose_gamma` on `4,096` real tokens (`train_mixed_ids.bin`) for
       `L-param` and `L-compute` at the winning shape (locks `γ, λ, ρ` for Stage 2).
     - Benchmarks `C24`, `L-param`, `L-compute` tok/s on the winning shape and records
       `measured_train_ratio` + `recommended_c24_long_steps`.

Outputs (strictly inside `cloud_lab/` and `--mirror-dir`, zero `.pt` committed):
  - `cloop_stage1_report.json` (RFC-8259 compliant, zero NaN/Inf)
  - `cloop_stage1_report.result_v2.json` (validated Schema v2.0 receipt)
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
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_CLOUD_DIR = os.path.abspath(os.path.join(_THIS_DIR, ".."))
_REPO_ROOT = os.path.abspath(os.path.join(_CLOUD_DIR, ".."))
_CLOOP_ROOT = os.path.join(_CLOUD_DIR, "cloop_kit")
for _p in (_REPO_ROOT, _CLOOP_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from cloop import arm_table, config as C  # noqa: E402
from cloop.depth import DepthSampler, depth_seed  # noqa: E402
from cloop.diagnostics import ClipCounter, SpikeMonitor  # noqa: E402
from cloop.losses import lm_loss  # noqa: E402
from cloop.models import check_param_budget, choose_gamma, non_embedding_params  # noqa: E402

from cloud_lab.colab.hardened_c_cloop import (  # noqa: E402
    HARDENED_C24_SHAPES,
    HardenedCNameRoutedOptimizer,
    build_hardened_c_arm,
    build_hardened_c_s3_twins,
    set_model_track_stats,
    set_model_wy_mode,
)
from cloud_lab.colab.run_cloop_stage0c import _train_one_s3_seed  # noqa: E402
from cloud_lab.colab.run_round11_48m_v3_colab import wsd_lr_factor  # noqa: E402
from cloud_lab.colab.run_round15_1d_exp37c_fix_and_37d_colab import get_amp_ctx_and_scaler  # noqa: E402
from cloud_lab.colab.run_step1_5b_8m_factorial import (  # noqa: E402
    _atomic_write_json,
    _clip_grad_norm,
    _mirror_file,
    _sanitize_json_obj,
    configure_vm_max_power,
    fast_quantize_dual_shell_d4_pc,
)
from cloud_lab.colab.run_step1_5c_crucible import build_or_load_130m_corpus  # noqa: E402
from cloud_lab.colab.run_step1_5c_r_rescue_vs_hybrid import sample_distractor_s3_batch  # noqa: E402
from cloud_lab.receipt_v2 import make_receipt_v2, save_receipt_v2, validate_receipt_v2  # noqa: E402

EXPECTED_CONFIG_SHA256 = "378fed7464ac1c37c795188a6a3db2511433df393c656a5c6af27796c653f3d0"
TAIL_MODE = "bf16_tail_ptq"
VAL_SET_NAME = "wiki_code_val_v1"
SHAPE_ORDER = ("L12", "L16", "L24")
TIE_MARGIN_BPB = 0.010
BASE_LR_MULT = 1.4142
BRACKET_LR_MULTS = (1.0, 1.4142, 2.0)
EDGE_EXTEND_MARGIN_BPB = 0.005


# =============================================================================
# 1. Utilities: Config Hash, CPU-Backed SWA, Dual-D4 PC PTQ Eval, Checkpointing
# =============================================================================

def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class CloopSWAAccumulator:
    """Zero-VRAM CPU float32 SWA accumulator safe for cloop `PlainLM` and `LoopedLM`."""

    def __init__(self) -> None:
        self.acc: Optional[Dict[str, torch.Tensor]] = None
        self.n: int = 0

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        sd = model.state_dict()
        if self.acc is None:
            self.acc = {k: v.detach().float().cpu().clone() for k, v in sd.items()}
            self.n = 1
        else:
            for k, v in sd.items():
                self.acc[k].add_(v.detach().float().cpu())
            self.n += 1

    @torch.no_grad()
    def apply_to(self, model: nn.Module) -> None:
        if self.acc is None or self.n == 0:
            return
        cur_sd = model.state_dict()
        avg = {k: (v / float(self.n)).to(device=cur_sd[k].device, dtype=cur_sd[k].dtype) for k, v in self.acc.items()}
        model.load_state_dict(avg, strict=True)
        ro = getattr(model, "readout", None)
        if isinstance(ro, nn.Linear) and hasattr(model, "embed"):
            ro.weight = model.embed.weight

    def state_dict(self) -> Dict[str, Any]:
        return {"n": int(self.n), "acc": self.acc}

    def load_state_dict(self, state: Optional[Dict[str, Any]]) -> None:
        if not state:
            self.acc = None
            self.n = 0
            return
        self.n = int(state.get("n", 0))
        acc = state.get("acc")
        self.acc = {k: v.detach().float().cpu().clone() for k, v in acc.items()} if acc else None


@torch.no_grad()
def eval_c24_val_and_ptq(
    model: nn.Module,
    val_sets: Dict[str, Tuple[torch.Tensor, torch.Tensor, float]],
    amp_ctx: Callable[[], Any],
    do_ptq: bool = True,
) -> Dict[str, Any]:
    """Evaluate `PlainLM` (or `LoopedLM` at `R=4`) in BF16 and Dual-D4 PC PTQ across wiki/code/math."""
    model.eval()
    prev_wy = None
    for m in model.modules():
        if hasattr(m, "wy_mode"):
            prev_wy = m.wy_mode
            break
    set_model_wy_mode(model, "wy_ieee" if next(model.parameters()).is_cuda else "seq")

    def _score_doms() -> Dict[str, float]:
        out_d: Dict[str, float] = {}
        with amp_ctx():
            for dom, (xv, yv, bpt) in val_sets.items():
                lg = model(xv).float()
                ce = float(F.cross_entropy(lg.reshape(-1, lg.shape[-1]), yv.reshape(-1)).item())
                out_d[dom] = round(ce / (math.log(2.0) * float(bpt)), 4)
        return out_d

    bf16_by_dom = _score_doms()
    bf16_id = round(0.5 * (bf16_by_dom["wiki"] + bf16_by_dom["code"]), 4)
    res: Dict[str, Any] = {
        "bf16_id_bpb": bf16_id,
        "bf16_by_dom": bf16_by_dom,
        "bf16_ood_math_bpb": bf16_by_dom["math"],
    }
    if do_ptq:
        sd_orig = {k: v.detach().clone() for k, v in model.state_dict().items()}
        for nm, mod in model.named_modules():
            if isinstance(mod, nn.Linear) and nm != "readout":
                mod.weight.data.copy_(fast_quantize_dual_shell_d4_pc(mod.weight.data, qmax=7.0).to(mod.weight.dtype))
        if hasattr(model, "embed") and isinstance(model.embed, nn.Embedding):
            model.embed.weight.data.copy_(
                fast_quantize_dual_shell_d4_pc(model.embed.weight.data, qmax=7.0).to(model.embed.weight.dtype)
            )
        d4_by_dom = _score_doms()
        model.load_state_dict(sd_orig, strict=True)
        ro = getattr(model, "readout", None)
        if isinstance(ro, nn.Linear) and hasattr(model, "embed"):
            ro.weight = model.embed.weight
        d4_id = round(0.5 * (d4_by_dom["wiki"] + d4_by_dom["code"]), 4)
        res.update({
            "id_bpb": d4_id,
            "d4_by_dom": d4_by_dom,
            "ood_math_bpb": d4_by_dom["math"],
            "ptq_drift": round(d4_id - bf16_id, 4),
        })
    if prev_wy is not None:
        set_model_wy_mode(model, prev_wy)
    return res


def _save_rolling_ckpt(
    ck_path: str,
    mirror_dir: str,
    run_key: str,
    step_done: int,
    model: nn.Module,
    opt: HardenedCNameRoutedOptimizer,
    swa: CloopSWAAccumulator,
    spike_mon: SpikeMonitor,
    clips: ClipCounter,
    curve: Dict[str, Any],
    elapsed_s: float,
) -> None:
    adam_sd = opt.adam.state_dict()
    adam_cpu = {
        "param_groups": [dict(pg) for pg in adam_sd["param_groups"]],
        "state": {
            pk: {sk: (sv.detach().cpu() if isinstance(sv, torch.Tensor) else sv) for sk, sv in pv.items()}
            for pk, pv in adam_sd["state"].items()
        },
    }
    payload = {
        "run_key": run_key,
        "step_done": int(step_done),
        "model_sd": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "adam_sd": adam_cpu,
        "muon_bufs": [b.detach().cpu() for b in opt.muon_bufs],
        "swa_sd": swa.state_dict(),
        "spike_state": spike_mon.state_dict(),
        "clip_state": {"clipped": int(clips.clipped), "steps": int(clips.steps)},
        "curve": curve,
        "elapsed_s": float(elapsed_s),
    }
    tmp = ck_path + ".tmp"
    torch.save(payload, tmp)
    os.replace(tmp, ck_path)
    if mirror_dir:
        _mirror_file(ck_path, mirror_dir)


def _clear_rolling_ckpt(ck_path: str, mirror_dir: str) -> None:
    for p in (ck_path, os.path.join(mirror_dir, os.path.basename(ck_path)) if mirror_dir else ""):
        if p and os.path.isfile(p):
            try:
                os.remove(p)
            except OSError:
                pass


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
# 2. Pre-Registration Check: Config Hash + Shape Parameter Budgets
# =============================================================================

def run_prereg_checks(smoke_test: bool) -> Dict[str, Any]:
    cfg_path = os.path.join(_CLOOP_ROOT, "cloop", "config.py")
    cfg_sha = sha256_file(cfg_path)
    sha_match = (cfg_sha == EXPECTED_CONFIG_SHA256)
    shape_budgets: Dict[str, Any] = {}
    if not smoke_test:
        for sh in SHAPE_ORDER:
            m = build_hardened_c_arm(sh, "c24", seed=41, vocab=8192)
            ne = int(non_embedding_params(m))
            ref = int(C.C24_MEASURED_NON_EMBEDDING[sh])
            check_param_budget(m, ref, tol=0.02)
            shape_budgets[sh] = {
                "non_embed_params": ne,
                "expected_ref": ref,
                "rel_diff": round(abs(ne - ref) / float(ref), 6),
                "d_model": int(HARDENED_C24_SHAPES[sh]["d_model"]),
                "n_layers": int(HARDENED_C24_SHAPES[sh]["n_layers"]),
            }
            del m
        gc.collect()
    print(
        f"[Pre-Reg] config.py sha256={cfg_sha[:16]}... (matches_v1.2.2={sha_match}) | "
        f"TINY_PLAIN_OUT_STD={C.TINY_PLAIN_OUT_STD} | WINDOW_CAP={C.WINDOW_CAP} | Z_LOSS={C.Z_LOSS}",
        flush=True,
    )
    if not sha_match:
        print(f"  [WARN] config.py sha256 differs from locked v1.2.2 ({EXPECTED_CONFIG_SHA256})!", flush=True)
    return {
        "config_py_sha256": cfg_sha,
        "expected_v122_sha256": EXPECTED_CONFIG_SHA256,
        "config_sha_matches_v122": sha_match,
        "tiny_plain_out_std": float(C.TINY_PLAIN_OUT_STD),
        "window_cap": float(C.WINDOW_CAP),
        "z_loss": float(C.Z_LOSS),
        "init_gamma": float(C.INIT_GAMMA),
        "init_lambda": float(C.INIT_LAMBDA),
        "shape_budgets": shape_budgets,
    }


# =============================================================================
# 3. Phase 0 — Check 4 Gate (8-Seed A2 Plain Twin @ plain_out_std = 0.02)
# =============================================================================

def run_phase0_check4(
    device: torch.device,
    amp_ctx,
    scaler,
    out_dir: str,
    mirror_dir: str,
    smoke_test: bool,
) -> Dict[str, Any]:
    print("\n=== [Phase 0 — Check 4 Gate] 8-Seed A2 Plain Twin (plain_out_std=0.02, seeds 42..49) ===", flush=True)
    # Explicit v1.2.2 init verification before spending GPU minutes
    b_chk, l_chk = build_hardened_c_s3_twins(
        seed=42, vocab=16, smoke_test=smoke_test, plain_out_std=C.TINY_PLAIN_OUT_STD, device=torch.device("cpu")
    )
    plain_stds = [
        float(p.detach().float().std().item())
        for n, p in b_chk.named_parameters()
        if n.endswith(C.C_CORE_OUT_SUFFIXES)
    ]
    loop_stds = [
        float(p.detach().float().std().item())
        for n, p in l_chk.named_parameters()
        if n.endswith(C.C_CORE_OUT_SUFFIXES)
    ]
    mean_plain_std = float(np.mean(plain_stds))
    mean_loop_std = float(np.mean(loop_stds))
    assert 0.015 <= mean_plain_std <= 0.025, (
        f"Check 4 init bug: plain out-proj std={mean_plain_std:.5f} not near {C.TINY_PLAIN_OUT_STD}!"
    )
    assert mean_loop_std < 0.012, (
        f"Check 4 init bug: loop out-proj std={mean_loop_std:.5f} should stay at C's init (~0.00707)!"
    )
    print(
        f"  [Check 4 Init Verify] plain_out_std={mean_plain_std:.5f} (target {C.TINY_PLAIN_OUT_STD}) | "
        f"loop_out_std={mean_loop_std:.5f} (C init ~0.00707) -> OK",
        flush=True,
    )
    del b_chk, l_chk

    steps = 12 if smoke_test else C.TINY_S3_STEPS  # 2,400 frozen
    B_s3 = 16 if smoke_test else 32
    L_tr = 16 if smoke_test else 32
    eval_Ls = (16, 64, 128) if smoke_test else (32, 128, 256, 512, 1024, 2048)
    seeds = [42, 43] if smoke_test else list(C.S3_PILOT_SEEDS)  # 42..49 ONLY

    rng_fx = np.random.default_rng(78000)
    tr_x_all, tr_y_all = sample_distractor_s3_batch(steps * B_s3, L_tr, rng_fx, 0.5)
    tr_x_all = tr_x_all.view(steps, B_s3, L_tr).to(device)
    tr_y_all = tr_y_all.view(steps, B_s3, L_tr).to(device)
    ev_sets = {
        L: tuple(t.to(device) for t in sample_distractor_s3_batch(16 if smoke_test else 64, L, np.random.default_rng(79000 + L), 0.5))
        for L in eval_Ls
    }

    prog_path = os.path.join(out_dir, "stage1_check4_progress.json")
    if not smoke_test:
        _restore_file_from_mirror(prog_path, mirror_dir)
    prog: Dict[str, Any] = {
        "kit_version": "v1.2.2",
        "plain_out_std": float(C.TINY_PLAIN_OUT_STD),
        "steps": int(steps),
        "runs": {},
    }
    if os.path.isfile(prog_path) and not smoke_test:
        try:
            loaded = json.load(open(prog_path, "r", encoding="utf-8"))
            if (
                loaded.get("kit_version") == "v1.2.2"
                and loaded.get("plain_out_std") == float(C.TINY_PLAIN_OUT_STD)
                and loaded.get("steps") == int(steps)
            ):
                prog = loaded
        except Exception:
            pass

    for sd in seeds:
        k = str(sd)
        if k in prog["runs"] and not smoke_test:
            r = prog["runs"][k]
            print(
                f"  [Check 4 A2 s{sd}] RESUMED | L{eval_Ls[0]}={r[f'L{eval_Ls[0]}']:.1f}% | "
                f"L128={r['L128']:.1f}% | L{eval_Ls[-1]}={r[f'L{eval_Ls[-1]}']:.1f}%",
                flush=True,
            )
            continue
        r = _train_one_s3_seed(
            seed=sd,
            is_loop=False,
            init_gamma=C.INIT_GAMMA,
            steps=steps,
            tr_x_all=tr_x_all,
            tr_y_all=tr_y_all,
            ev_sets=ev_sets,
            device=device,
            amp_ctx=amp_ctx,
            scaler=scaler,
            smoke_test=smoke_test,
            lr_mult=BASE_LR_MULT,
        )
        r["plain_out_std"] = float(C.TINY_PLAIN_OUT_STD)
        prog["runs"][k] = r
        print(
            f"  [Check 4 A2 s{sd}] ({r['wall_s']:5.1f}s) | ce={r['final_ce']:.4f} | "
            f"L{eval_Ls[0]}={r[f'L{eval_Ls[0]}']:5.1f}% | L128={r['L128']:5.1f}% | "
            f"L{eval_Ls[-1]}={r[f'L{eval_Ls[-1]}']:5.1f}% | clip={r['clip_fraction']:.3f} | "
            f"exp(< -1)={r['strict_expansive_eigs']}",
            flush=True,
        )
        _atomic_write_json(prog_path, _sanitize_json_obj(prog))
        if mirror_dir:
            _mirror_file(prog_path, mirror_dir)

    runs = [prog["runs"][str(s)] for s in seeds]

    def _stats(key: str) -> Dict[str, Any]:
        vs = [float(r[key]) for r in runs]
        se = float(np.std(vs, ddof=1) / math.sqrt(len(vs))) if len(vs) >= 2 else 0.0
        return {
            "mean": round(float(np.mean(vs)), 2),
            "se": round(se, 2),
            "median": round(float(np.median(vs)), 2),
            "min": round(float(min(vs)), 2),
            "max": round(float(max(vs)), 2),
        }

    l_id = _stats(f"L{eval_Ls[0]}")
    l128 = _stats("L128")
    lmax = _stats(f"L{eval_Ls[-1]}")
    tot_exp = sum(int(r["strict_expansive_eigs"]) for r in runs)
    any_nf = any(bool(r["nonfinite"]) for r in runs)

    if any_nf or tot_exp > 0:
        status = "STOP_INSTABILITY"
    elif smoke_test or l128["mean"] >= 90.0:
        status = "PASS"
    elif l128["mean"] >= 75.0:
        status = "PASS_WITH_NOTE"
    else:
        status = "STOP_CHECK4_BELOW_75"

    passed = status in ("PASS", "PASS_WITH_NOTE")
    print(
        f"  [Check 4 SUMMARY] L{eval_Ls[0]}={l_id['mean']}±{l_id['se']}% | "
        f"L128={l128['mean']}±{l128['se']}% (median={l128['median']}%, min={l128['min']}%) | "
        f"L{eval_Ls[-1]}={lmax['mean']}±{lmax['se']}% | exp={tot_exp} | status={status} | PASS={passed}",
        flush=True,
    )
    del tr_x_all, tr_y_all, ev_sets
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "kit_version": "v1.2.2",
        "plain_out_std": float(C.TINY_PLAIN_OUT_STD),
        "verified_plain_out_std": round(mean_plain_std, 6),
        "verified_loop_out_std": round(mean_loop_std, 6),
        "steps": int(steps),
        "seeds": seeds,
        "eval_Ls": list(eval_Ls),
        "L_id": l_id,
        "L128": l128,
        "Lmax": lmax,
        "L128_ge90": sum(1 for r in runs if float(r["L128"]) >= 90.0),
        "total_strict_expansive_eigs": int(tot_exp),
        "any_nonfinite": bool(any_nf),
        "mean_clip_fraction": round(float(np.mean([float(r["clip_fraction"]) for r in runs])), 4),
        "status": status,
        "pass": bool(passed),
        "runs": runs,
    }


# =============================================================================
# 4. C24 Single Training Run (Hardened C PlainLM + WSD + bf16_tail_ptq + Resume)
# =============================================================================

def train_c24_run(
    shape_name: str,
    seed: int,
    lr_mult: float,
    steps: int,
    eff_B: int,
    micro_B: int,
    T_seq: int,
    tr_gpu_i16: torch.Tensor,
    val_sets: Dict[str, Tuple[torch.Tensor, torch.Tensor, float]],
    device: torch.device,
    amp_ctx,
    scaler,
    out_dir: str,
    mirror_dir: str,
    ckpt_every: int,
    smoke_test: bool,
) -> Dict[str, Any]:
    run_key = f"C24:{shape_name}:s{seed}:st{steps}:T{T_seq}:lrm{lr_mult:.4f}"
    ck_path = os.path.join(out_dir, "active_stage1_ckpt.pt")
    if not smoke_test:
        _restore_file_from_mirror(ck_path, mirror_dir)

    cfg = dict(HARDENED_C24_SHAPES[shape_name])
    if smoke_test and device.type == "cpu":
        # Tiny 4/6/8-layer proxy shapes for fast CPU smoke-test only
        L_sm = {"L12": 4, "L16": 6, "L24": 8}[shape_name]
        cfg.update(
            n_layers=L_sm, d_model=96, base_d_model=96, n_heads=4, d_k=16, d_v=24,
            d_ff_d=128, d_ff_w=160, win_qh=4, win_kvh=2, win_d_hd=16,
        )
    L_c24 = int(cfg["n_layers"])
    vocab = 8192

    torch.manual_seed(seed)
    np.random.seed(seed)
    mdl = build_hardened_c_arm(shape_name, "c24", seed=seed, vocab=vocab, cfg_override=cfg, device=device)
    set_model_wy_mode(mdl, "wy_train" if device.type == "cuda" else "seq")
    set_model_track_stats(mdl, False)
    ne_params = int(non_embedding_params(mdl))
    tot_params = int(sum(p.numel() for p in mdl.parameters()))

    opt = HardenedCNameRoutedOptimizer(
        mdl, c24_n_layers=L_c24, base_lr=0.004, muon_lr=0.028, lr_mult=lr_mult, wd=0.05
    )
    swa = CloopSWAAccumulator()
    spike_mon = SpikeMonitor(factor=C.SPIKE_FACTOR, steps=C.SPIKE_STEPS)
    clips = ClipCounter(1.0)

    warmup_steps = 1 if smoke_test else min(125, max(10, int(0.05 * steps)))
    quench_start = max(warmup_steps + 1, int(0.75 * steps))
    tail_start = max(1, int(0.90 * steps))
    tail_len = max(1, steps - tail_start)
    swa_every = max(1, tail_len // 5)
    grad_accum = max(1, eff_B // micro_B)
    assert eff_B == grad_accum * micro_B, f"eff_B={eff_B} must be divisible by micro_B={micro_B}"

    # Deterministic per-seed data stream matching Step 1.5c-R (`DATA_ORDER_OFFSET = 15300`)
    rng = np.random.default_rng(seed + C.DATA_ORDER_OFFSET)
    max_start = int(tr_gpu_i16.shape[0]) - (T_seq + 1) - 1
    assert max_start > 1, f"Training corpus too short ({tr_gpu_i16.shape[0]}) for T_seq={T_seq}"
    all_starts = rng.integers(0, max_start, size=(steps, eff_B), dtype=np.int64)
    offs = torch.arange(T_seq + 1, device=device, dtype=torch.long).unsqueeze(0)

    eval_pts: Dict[int, str] = {}
    for frac, lbl in ((0.25, "25%"), (0.50, "50%"), (0.75, "75%"), (0.90, "90%")):
        eval_pts[min(steps - 1, max(0, int(round(frac * steps)) - 1))] = lbl

    start_step = 0
    elapsed_prev = 0.0
    curve: Dict[str, Any] = {}
    if os.path.isfile(ck_path) and not smoke_test:
        try:
            ck = torch.load(ck_path, map_location="cpu", weights_only=False)
            if ck.get("run_key") == run_key and int(ck.get("step_done", 0)) < steps:
                mdl.load_state_dict({k: v.to(device) for k, v in ck["model_sd"].items()}, strict=True)
                opt.adam.load_state_dict(ck["adam_sd"])
                for i, b in enumerate(ck["muon_bufs"]):
                    opt.muon_bufs[i].copy_(b.to(device))
                swa.load_state_dict(ck.get("swa_sd"))
                sp_st = ck.get("spike_state", {})
                spike_mon.mean = sp_st.get("mean")
                spike_mon.run = int(sp_st.get("run", 0))
                spike_mon.n = int(sp_st.get("n", 0))
                cl_st = ck.get("clip_state", {})
                clips.clipped = int(cl_st.get("clipped", 0))
                clips.steps = int(cl_st.get("steps", 0))
                curve = dict(ck.get("curve", {}))
                start_step = int(ck["step_done"])
                elapsed_prev = float(ck.get("elapsed_s", 0.0))
                print(f"  [{run_key}] RESUMED from rolling ckpt @ step {start_step}/{steps}", flush=True)
        except Exception as exc:
            print(f"  [{run_key}] Rolling ckpt reload ignored ({exc}); starting fresh.", flush=True)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    nonfinite = False
    spike_abort = False
    last_ce = 0.0
    steps_completed = start_step
    mdl.train()

    for step in range(start_step, steps):
        lr_fac = wsd_lr_factor(
            step, steps,
            warmup_frac=float(warmup_steps) / float(max(1, steps)),
            quench_start=float(quench_start) / float(max(1, steps)),
            min_ratio=0.05,
        )
        opt.set_lr_factor(lr_fac)
        opt.zero_grad(set_to_none=True)

        step_loss_val = 0.0
        step_ce_val = 0.0
        for ga in range(grad_accum):
            st_sl = torch.from_numpy(all_starts[step, ga * micro_B : (ga + 1) * micro_B]).to(device)
            seq = (tr_gpu_i16[st_sl.unsqueeze(1) + offs].to(torch.int64) & 0xFFFF)
            xb, yb = seq[:, :-1], seq[:, 1:]
            with amp_ctx():
                logits = mdl(xb)
                loss, ce, _ = lm_loss(logits, yb, z_coef=C.Z_LOSS)
                loss_scaled = loss / float(grad_accum)
            if not torch.isfinite(loss):
                nonfinite = True
                break
            step_loss_val += float(loss.detach().item()) / float(grad_accum)
            step_ce_val += float(ce.detach().item()) / float(grad_accum)
            scaler.scale(loss_scaled).backward()

        if nonfinite:
            print(f"  [{run_key}] NON-FINITE loss at step {step + 1}; aborting run.", flush=True)
            break

        if scaler.is_enabled():
            scaler.unscale_(opt.adam)
        gn = torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
        if not math.isfinite(float(gn)):
            nonfinite = True
            print(f"  [{run_key}] NON-FINITE grad norm at step {step + 1}; aborting run.", flush=True)
            break
        clips.update(float(gn))
        opt.step(scaler)

        last_ce = step_ce_val
        steps_completed = step + 1
        if spike_mon.update(step_loss_val):
            spike_abort = True
            print(f"  [{run_key}] SPIKE ABORT at step {steps_completed} (loss={step_loss_val:.4f}).", flush=True)
            break

        if step >= tail_start and (((step - tail_start) % swa_every == 0) or (step == steps - 1)):
            swa.update(mdl)

        if step in eval_pts:
            lbl = eval_pts[step]
            ev_mid = eval_c24_val_and_ptq(mdl, val_sets, amp_ctx, do_ptq=(lbl == "90%"))
            curve[lbl] = ev_mid
            mdl.train()
            print(
                f"    [{run_key} @ {lbl} ({steps_completed}/{steps})] ce={last_ce:.4f} | "
                f"BF16_ID={ev_mid['bf16_id_bpb']:.4f} | math={ev_mid['bf16_ood_math_bpb']:.4f} | "
                f"clip={clips.fraction:.3f}",
                flush=True,
            )

        if (not smoke_test) and ckpt_every > 0 and (steps_completed % ckpt_every == 0) and (steps_completed < steps):
            _save_rolling_ckpt(
                ck_path, mirror_dir, run_key, steps_completed, mdl, opt, swa,
                spike_mon, clips, curve, elapsed_prev + (time.perf_counter() - t0),
            )
            print(f"  [{run_key}] Rolling ckpt @ {steps_completed}/{steps} saved.", flush=True)

    if device.type == "cuda":
        torch.cuda.synchronize()
    wall_s = round(elapsed_prev + (time.perf_counter() - t0), 2)
    toks_done = int(steps_completed * eff_B * T_seq)
    tok_s = round(toks_done / max(wall_s, 1e-6), 1)
    peak_vram_mb = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1) if device.type == "cuda" else 0.0

    ev_final: Dict[str, Any] = {}
    ev_swa: Dict[str, Any] = {}
    if not nonfinite and not spike_abort:
        ev_final = eval_c24_val_and_ptq(mdl, val_sets, amp_ctx, do_ptq=True)
        if swa.n > 0:
            swa.apply_to(mdl)
            ev_swa = eval_c24_val_and_ptq(mdl, val_sets, amp_ctx, do_ptq=True)
        else:
            ev_swa = ev_final

    _clear_rolling_ckpt(ck_path, mirror_dir)
    del mdl, opt, swa
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    rec: Dict[str, Any] = {
        "run_key": run_key,
        "shape": shape_name,
        "seed": int(seed),
        "lr_mult": round(float(lr_mult), 4),
        "steps": int(steps),
        "steps_completed": int(steps_completed),
        "tail_mode": TAIL_MODE,
        "val_set": VAL_SET_NAME,
        "non_embed_params": ne_params,
        "total_params": tot_params,
        "tokens_trained": toks_done,
        "tok_per_non_embed": round(toks_done / max(1.0, float(ne_params)), 2),
        "wall_s": wall_s,
        "tok_s": tok_s,
        "peak_vram_mb": peak_vram_mb,
        "final_train_ce": round(last_ce, 4),
        "clip_fraction": round(float(clips.fraction), 4),
        "nonfinite": bool(nonfinite),
        "spike_abort": bool(spike_abort),
        "id_bpb": ev_swa.get("id_bpb") if ev_swa else None,
        "bf16_id_bpb": ev_swa.get("bf16_id_bpb") if ev_swa else None,
        "ptq_drift": ev_swa.get("ptq_drift") if ev_swa else None,
        "ood_math_bpb": ev_swa.get("ood_math_bpb") if ev_swa else None,
        "d4_by_dom": ev_swa.get("d4_by_dom") if ev_swa else None,
        "bf16_by_dom": ev_swa.get("bf16_by_dom") if ev_swa else None,
        "pre_swa_id_bpb": ev_final.get("id_bpb") if ev_final else None,
        "curve": curve,
    }
    print(
        f"  [DONE {run_key}] {tok_s:6.0f} tok/s | VRAM={peak_vram_mb:.0f} MB | "
        f"ID_D4={rec['id_bpb']} (BF16={rec['bf16_id_bpb']}, PTQ={rec['ptq_drift']}) | "
        f"OOD_Math={rec['ood_math_bpb']} | clip={rec['clip_fraction']:.3f}",
        flush=True,
    )
    return rec


# =============================================================================
# 5. Phase 1C — Winning-Shape `choose_gamma` & Throughput Calibration
# =============================================================================

def run_phase1c_winning_shape_calibration(
    winning_shape: str,
    c24_steps: int,
    tr_gpu_i16: torch.Tensor,
    device: torch.device,
    amp_ctx,
    scaler,
    micro_B: int,
    eff_B: int,
    T_seq: int,
    smoke_test: bool,
) -> Dict[str, Any]:
    print(f"\n=== [Phase 1C] Winning Shape ({winning_shape}) choose_gamma + Throughput Calibration ===", flush=True)
    cfg = dict(HARDENED_C24_SHAPES[winning_shape])
    if smoke_test and device.type == "cpu":
        L_sm = {"L12": 4, "L16": 6, "L24": 8}[winning_shape]
        cfg.update(
            n_layers=L_sm, d_model=96, base_d_model=96, n_heads=4, d_k=16, d_v=24,
            d_ff_d=128, d_ff_w=160, win_qh=4, win_kvh=2, win_d_hd=16,
        )
    V = 8192
    # 4,096 real tokens from train_mixed_ids.bin (or 128 in smoke)
    cal_B = 2 if smoke_test else 8
    cal_T = 64 if smoke_test else 512
    cal_raw = tr_gpu_i16[: cal_B * cal_T].to(torch.int64) & 0xFFFF
    idx_cal = cal_raw.view(cal_B, cal_T).to(device)

    rhos: Dict[str, float] = {}
    picks: Dict[str, Any] = {}
    for arm in ("l_param", "l_compute"):
        def _mk(g: float, _arm: str = arm):
            m = build_hardened_c_arm(
                winning_shape, _arm, seed=41, vocab=V, cfg_override=cfg,
                calib_idx=idx_cal, init_gamma=g, device=device,
            )
            set_model_wy_mode(m, "wy_ieee" if device.type == "cuda" else "seq")
            rhos[_arm] = float(m.rho)
            return m

        pk, gr = choose_gamma(_mk, idx_cal)
        picks[arm] = {
            "pick": float(pk),
            "init_lambda": float(C.ANCHOR / pk),
            "rho": round(rhos[arm], 6),
            "growth": {str(k): round(float(v), 6) for k, v in gr.items()},
        }
        print(f"  [1C choose_gamma {winning_shape} {arm:9s}] pick={pk} | growth={gr} | rho={rhos[arm]:.5f}", flush=True)
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Throughput benchmark for C24, L-param, L-compute at winning shape
    mb = 1 if smoke_test else micro_B
    accum = 1 if smoke_test else max(1, eff_B // mb)
    Tm = 64 if smoke_test else T_seq
    n_warm = 1 if smoke_test else 3
    n_meas = 2 if smoke_test else 10
    xb = (tr_gpu_i16[: mb * Tm].to(torch.int64) & 0xFFFF).view(mb, Tm).to(device)
    yb = (tr_gpu_i16[1 : mb * Tm + 1].to(torch.int64) & 0xFFFF).view(mb, Tm).to(device)

    arm_tok_s: Dict[str, float] = {}
    for arm in ("c24", "l_param", "l_compute"):
        g_init = C.INIT_GAMMA if arm == "c24" else float(picks[arm]["pick"])
        mdl = build_hardened_c_arm(
            winning_shape, arm, seed=43, vocab=V, cfg_override=cfg,
            calib_idx=xb, init_gamma=g_init, device=device,
        )
        set_model_wy_mode(mdl, "wy_train" if device.type == "cuda" else "seq")
        set_model_track_stats(mdl, False)
        opt = HardenedCNameRoutedOptimizer(mdl, c24_n_layers=int(cfg["n_layers"]))
        sampler = DepthSampler(depth_seed(43))
        mdl.train()
        for step_i in range(n_warm + n_meas):
            if step_i == n_warm:
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            rp = sampler.draw() if arm != "c24" else None
            for _ in range(accum):
                with amp_ctx():
                    lg = mdl(xb, r_pre=rp) if arm != "c24" else mdl(xb)
                    loss, _, _ = lm_loss(lg, yb, z_coef=C.Z_LOSS)
                    loss = loss / float(accum)
                scaler.scale(loss).backward()
            _clip_grad_norm(mdl.parameters(), 1.0, device)
            opt.step(scaler)
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt = max(1e-6, time.perf_counter() - t0)
        arm_tok_s[arm] = round(float(n_meas * mb * accum * Tm) / dt, 1)
        del mdl, opt
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    ratio_lp = arm_tok_s["c24"] / max(1e-6, arm_tok_s["l_param"])
    ratio_lc = arm_tok_s["c24"] / max(1e-6, arm_tok_s["l_compute"])
    rows = arm_table.arm_rows()
    plan_lp = next(r["train"] for r in rows if r["shape"] == winning_shape and r["arm"] == "L-param")
    plan_lc = next(r["train"] for r in rows if r["shape"] == winning_shape and r["arm"] == "L-compute")
    c24_long_steps = round(int(c24_steps) * ratio_lp)
    print(
        f"  [1C Throughput {winning_shape}] tok/s={arm_tok_s} | ratio_lp={ratio_lp:.4f} (plan={plan_lp:.4f}) | "
        f"c24_long_steps(@{c24_steps})={c24_long_steps}",
        flush=True,
    )
    return {
        "winning_shape": winning_shape,
        "calib_tokens": int(idx_cal.numel()),
        "choose_gamma": picks,
        "micro_batch": mb,
        "grad_accum": accum,
        "seq_len": Tm,
        "tok_s": arm_tok_s,
        "measured_train_ratio": round(ratio_lp, 4),
        "measured_l_compute_ratio": round(ratio_lc, 4),
        "plan_table_train_ratio": round(plan_lp, 4),
        "plan_table_l_compute_ratio": round(plan_lc, 4),
        "c24_steps_ref": int(c24_steps),
        "recommended_c24_long_steps_this_gpu": int(c24_long_steps),
        "note": "Re-measure measured_train_ratio on the Stage 3 GPU before freezing c24_long_steps if GPU changes.",
    }


# =============================================================================
# 6. Main Orchestrator
# =============================================================================

def main() -> None:
    p = argparse.ArgumentParser(description="C-Loop Stage 1 Runner (v1.2.2): Check 4 Gate + C24 Shape & LR Selection")
    p.add_argument("--out-dir", type=str, default=os.path.join(_CLOUD_DIR, "results", "cloop_stage1"))
    p.add_argument("--data-dir", type=str, default="/content/cloop_stage1_data")
    p.add_argument("--mirror-dir", type=str, default="")
    p.add_argument("--c24-steps", type=int, default=2500, help="Steps per Stage 1 C24 run (eff_B=16, T=1024 -> 16,384 tok/step).")
    p.add_argument("--eff-batch", type=int, default=16)
    p.add_argument("--micro-batch", type=int, default=0, help="0 = auto (4 on >=18GB GPU, 2 on smaller GPU, 1 on CPU/smoke).")
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--ckpt-every", type=int, default=250, help="Rolling checkpoint cadence in steps.")
    p.add_argument("--only-check4", action="store_true", help="Run ONLY Phase 0 (Check 4 8-seed gate) and exit.")
    p.add_argument("--skip-check4", action="store_true", help="Reuse completed Check 4 progress if PASS; fails closed otherwise.")
    p.add_argument("--smoke-test", action="store_true", help="Fast end-to-end CPU/GPU verification.")
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    if args.mirror_dir:
        os.makedirs(args.mirror_dir, exist_ok=True)

    t_all = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hw = configure_vm_max_power(device)
    amp_ctx, scaler, use_fp16, is_sm80_plus = get_amp_ctx_and_scaler(device)
    amp_dtype = "float16" if use_fp16 else ("bfloat16" if is_sm80_plus else "float32")

    eff_B = 4 if args.smoke_test else int(args.eff_batch)
    T_seq = 64 if args.smoke_test else int(args.seq_len)
    c24_steps = 8 if args.smoke_test else int(args.c24_steps)
    if args.micro_batch > 0:
        micro_B = int(args.micro_batch)
    elif args.smoke_test or device.type != "cuda":
        micro_B = 1 if device.type != "cuda" else 2
    else:
        vram_gb = float(torch.cuda.get_device_properties(device).total_memory) / (1024 ** 3)
        micro_B = 4 if vram_gb >= 18.0 else 2
    while eff_B % micro_B != 0 and micro_B > 1:
        micro_B -= 1

    print(
        f"=== C-Loop Stage 1 Runner (cloop_kit v1.2.2) ===\n"
        f"  device={device} | gpu={hw.get('gpu_name', 'CPU')} | amp={amp_dtype} | "
        f"c24_steps={c24_steps} | eff_B={eff_B} | micro_B={micro_B} | T={T_seq} | smoke={args.smoke_test}",
        flush=True,
    )

    prereg = run_prereg_checks(args.smoke_test)

    # --- Phase 0: Check 4 Gate ---
    if args.skip_check4:
        ck4_prog = os.path.join(args.out_dir, "stage1_check4_progress.json")
        _restore_file_from_mirror(ck4_prog, args.mirror_dir)
        assert os.path.isfile(ck4_prog), "--skip-check4 requires an existing completed stage1_check4_progress.json!"
        check4 = run_phase0_check4(device, amp_ctx, scaler, args.out_dir, args.mirror_dir, args.smoke_test)
    else:
        check4 = run_phase0_check4(device, amp_ctx, scaler, args.out_dir, args.mirror_dir, args.smoke_test)

    def _emit_report(
        verdict: str,
        stage1a: Optional[Dict[str, Any]] = None,
        stage1b: Optional[Dict[str, Any]] = None,
        stage1c: Optional[Dict[str, Any]] = None,
    ) -> None:
        wall_total = round(time.perf_counter() - t_all, 1)
        report = {
            "experiment": "cloop_stage1_check4_shape_and_lr_v1_2_2",
            "kit_version": "v1.2.2",
            "hardware": hw,
            "amp_dtype": str(amp_dtype),
            "smoke_test": bool(args.smoke_test),
            "protocol": {
                "tail_mode": TAIL_MODE,
                "val_set": VAL_SET_NAME,
                "c24_steps": int(c24_steps),
                "eff_batch": int(eff_B),
                "micro_batch": int(micro_B),
                "seq_len": int(T_seq),
                "tokens_per_c24_run": int(c24_steps * eff_B * T_seq),
                "select_seeds": list(C.SELECT_SEEDS),
                "data_order_offset": int(C.DATA_ORDER_OFFSET),
            },
            "prereg": prereg,
            "phase0_check4": check4,
            "phase1a_shape_selection": stage1a,
            "phase1b_lr_bracket": stage1b,
            "phase1c_winning_shape_calibration": stage1c,
            "verdict": verdict,
            "total_wall_s": wall_total,
        }
        rep_path = os.path.join(args.out_dir, "cloop_stage1_report.json")
        _atomic_write_json(rep_path, _sanitize_json_obj(report))
        if args.mirror_dir:
            _mirror_file(rep_path, args.mirror_dir)

        rec_metrics: Dict[str, Any] = {
            "verdict": verdict,
            "config_sha_matches_v122": prereg["config_sha_matches_v122"],
            "check4_status": check4["status"],
            "check4_l128_mean": check4["L128"]["mean"],
            "check4_l2048_mean": check4["Lmax"]["mean"],
            "check4_expansive_eigs": check4["total_strict_expansive_eigs"],
            "total_wall_s": wall_total,
        }
        if stage1a:
            rec_metrics["winning_shape"] = stage1a["winning_shape"]
            rec_metrics["winning_shape_id_bpb"] = stage1a["winning_shape_id_bpb"]
        if stage1b:
            rec_metrics["locked_c24_lr_mult"] = stage1b["locked_c24_lr_mult"]
            rec_metrics["locked_c24_id_bpb"] = stage1b["locked_c24_id_bpb"]
            rec_metrics["lr_interior_confirmed"] = stage1b["interior_confirmed"]
        if stage1c:
            rec_metrics["measured_train_ratio"] = stage1c["measured_train_ratio"]
            rec_metrics["winning_shape_gamma_lp"] = stage1c["choose_gamma"]["l_param"]["pick"]

        win_sh = stage1a["winning_shape"] if stage1a else "L12"
        params_ne = int(C.C24_MEASURED_NON_EMBEDDING.get(win_sh, 23_805_243))
        tok_s_ref = float(stage1c["tok_s"]["c24"]) if stage1c else 0.0
        peak_vram = (
            round(float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 2), 1)
            if device.type == "cuda" else 0.0
        )
        rec = make_receipt_v2(
            sprint="step1_5d_cloop_stage1",
            experiment="cloop_stage1_check4_shape_and_lr_v1_2_2",
            env="colab_gpu" if device.type == "cuda" else "cloud_cpu_smoke",
            model=f"HardenedC_FlatGDN_DP2_C24_{win_sh}_24M",
            seed=41,
            params_neural=params_ne,
            train_seq_len=int(T_seq),
            K_train=1,
            steps=int(c24_steps),
            wall_clock_s=wall_total,
            tokens_per_sec_train=tok_s_ref,
            peak_vram_mb=peak_vram,
            metrics=rec_metrics,
            extra={
                "kit_version": "v1.2.2",
                "config_py_sha256": prereg["config_py_sha256"],
                "eff_batch": int(eff_B),
                "micro_batch": int(micro_B),
                "tail_mode": TAIL_MODE,
                "val_set": VAL_SET_NAME,
                "gpu": hw.get("gpu_name", "CPU"),
                "amp_dtype": str(amp_dtype),
                "smoke_test": bool(args.smoke_test),
            },
        )
        v2_path = os.path.join(args.out_dir, "cloop_stage1_report.result_v2.json")
        save_receipt_v2(rec, v2_path)
        ok_v2, errs_v2 = validate_receipt_v2(v2_path)
        assert ok_v2, f"Receipt v2 validation failed: {errs_v2}"
        if args.mirror_dir:
            _mirror_file(v2_path, args.mirror_dir)
        print(f"\n[DONE] Verdict={verdict} | Saved {rep_path} & {v2_path} (v2_valid={ok_v2}, wall={wall_total:.1f}s)", flush=True)

    if not check4["pass"]:
        print("\n[FAIL-CLOSED STOP] Check 4 did NOT pass; halting before Stage 1.", flush=True)
        _emit_report(verdict=str(check4["status"]))
        return

    if args.only_check4:
        _emit_report(verdict=f"CHECK4_ONLY_{check4['status']}")
        return

    # --- Load 130M Zero-Duplicate Corpus (reusing Drive cache if present) ---
    tok_path = os.path.join(_REPO_ROOT, "results", "gpu", "round6", "bpe_8192_tokenizer.json")
    corp_dir = os.path.join(args.data_dir, "corpus_130m")
    meta = build_or_load_130m_corpus(corp_dir, tok_path, mirror_dir=args.mirror_dir, smoke_test=args.smoke_test)

    tr_mm = np.memmap(os.path.join(corp_dir, "train_mixed_ids.bin"), dtype=np.uint16, mode="r")
    tr_gpu_i16 = torch.from_numpy(np.asarray(tr_mm, dtype=np.int16)).to(device)

    def _mk_val(fn: str, bpt: float) -> Tuple[torch.Tensor, torch.Tensor, float]:
        arr = np.memmap(os.path.join(corp_dir, fn), dtype=np.uint16, mode="r")
        nw = 2 if args.smoke_test else 8
        xs, ys = [], []
        sv = max(1, (len(arr) - T_seq - 1) // nw)
        for i in range(nw):
            s = min(i * sv, len(arr) - T_seq - 1)
            xs.append(arr[s : s + T_seq].astype(np.int64))
            ys.append(arr[s + 1 : s + T_seq + 1].astype(np.int64))
        return (torch.from_numpy(np.stack(xs)).to(device), torch.from_numpy(np.stack(ys)).to(device), float(bpt))

    val_sets = {
        "wiki": _mk_val("val_wiki_ids.bin", meta["wiki"]["val_bpt"]),
        "code": _mk_val("val_code_ids.bin", meta["code"]["val_bpt"]),
        "math": _mk_val("val_math_ids.bin", meta["math"]["val_bpt"]),
    }

    # Persistent Stage 1 progress store (all C24 runs keyed by run_key)
    s1_prog_path = os.path.join(args.out_dir, "stage1_c24_progress.json")
    if not args.smoke_test:
        _restore_file_from_mirror(s1_prog_path, args.mirror_dir)
    s1_prog: Dict[str, Any] = {"c24_steps": int(c24_steps), "eff_B": int(eff_B), "T_seq": int(T_seq), "runs": {}}
    if os.path.isfile(s1_prog_path) and not args.smoke_test:
        try:
            loaded = json.load(open(s1_prog_path, "r", encoding="utf-8"))
            if (
                loaded.get("c24_steps") == int(c24_steps)
                and loaded.get("eff_B") == int(eff_B)
                and loaded.get("T_seq") == int(T_seq)
            ):
                s1_prog = loaded
        except Exception:
            pass

    def _get_or_run_c24(shape_name: str, seed: int, lr_mult: float) -> Dict[str, Any]:
        rk = f"C24:{shape_name}:s{seed}:st{c24_steps}:T{T_seq}:lrm{lr_mult:.4f}"
        if rk in s1_prog["runs"]:
            r = s1_prog["runs"][rk]
            print(f"  [RESUMED {rk}] ID_D4={r['id_bpb']} | OOD_Math={r['ood_math_bpb']}", flush=True)
            return r
        r = train_c24_run(
            shape_name=shape_name,
            seed=seed,
            lr_mult=lr_mult,
            steps=c24_steps,
            eff_B=eff_B,
            micro_B=micro_B,
            T_seq=T_seq,
            tr_gpu_i16=tr_gpu_i16,
            val_sets=val_sets,
            device=device,
            amp_ctx=amp_ctx,
            scaler=scaler,
            out_dir=args.out_dir,
            mirror_dir=args.mirror_dir,
            ckpt_every=args.ckpt_every,
            smoke_test=args.smoke_test,
        )
        s1_prog["runs"][rk] = r
        _atomic_write_json(s1_prog_path, _sanitize_json_obj(s1_prog))
        if args.mirror_dir:
            _mirror_file(s1_prog_path, args.mirror_dir)
        return r

    # --- Phase 1A: C24 Shape Selection (L12, L16, L24 on seed 41 + optional seed 42 tie-break) ---
    print("\n=== [Phase 1A] C24 Shape Selection (L12 vs L16 vs L24, seed=41 @ lr_mult=1.4142) ===", flush=True)
    s41_runs: Dict[str, Dict[str, Any]] = {}
    for sh in SHAPE_ORDER:
        s41_runs[sh] = _get_or_run_c24(sh, seed=41, lr_mult=BASE_LR_MULT)

    valid_s41 = [
        (sh, float(r["id_bpb"]))
        for sh, r in s41_runs.items()
        if (r["id_bpb"] is not None) and (not r["nonfinite"]) and (not r["spike_abort"])
    ]
    assert valid_s41, "All 3 C24 shapes failed (nonfinite or spike_abort) on seed 41!"
    valid_s41.sort(key=lambda kv: kv[1])

    tie_triggered = (len(valid_s41) >= 2) and (abs(valid_s41[1][1] - valid_s41[0][1]) <= TIE_MARGIN_BPB)
    s42_tie_runs: Dict[str, Dict[str, Any]] = {}
    shape_scores: Dict[str, float] = {sh: round(sc, 4) for sh, sc in valid_s41}

    if tie_triggered:
        top2 = [valid_s41[0][0], valid_s41[1][0]]
        print(
            f"  [Phase 1A TIE-BREAKER] Top-2 shapes {top2} within {TIE_MARGIN_BPB:.3f} BPB "
            f"({valid_s41[0][1]:.4f} vs {valid_s41[1][1]:.4f}); running seed=42 on both.",
            flush=True,
        )
        for sh in top2:
            r42 = _get_or_run_c24(sh, seed=42, lr_mult=BASE_LR_MULT)
            s42_tie_runs[sh] = r42
            if r42["id_bpb"] is not None and (not r42["nonfinite"]) and (not r42["spike_abort"]):
                shape_scores[sh] = round(0.5 * (float(s41_runs[sh]["id_bpb"]) + float(r42["id_bpb"])), 4)
            else:
                shape_scores[sh] = 999.0
        winning_shape = min(top2, key=lambda sh: shape_scores[sh])
    else:
        winning_shape = valid_s41[0][0]

    winning_shape_id_bpb = float(shape_scores[winning_shape])
    stage1a = {
        "base_lr_mult": BASE_LR_MULT,
        "tie_margin_bpb": TIE_MARGIN_BPB,
        "tie_breaker_triggered": bool(tie_triggered),
        "seed41_runs": s41_runs,
        "seed42_tie_runs": s42_tie_runs,
        "shape_scores_id_bpb": shape_scores,
        "winning_shape": winning_shape,
        "winning_shape_id_bpb": winning_shape_id_bpb,
    }
    print(
        f"  [Phase 1A WINNER] shape={winning_shape} (score={winning_shape_id_bpb:.4f} | "
        f"all={shape_scores} | tie_breaker={tie_triggered})",
        flush=True,
    )

    # --- Phase 1B: C24 LR Bracket on Winning Shape (seed 42) ---
    print(f"\n=== [Phase 1B] C24 LR Bracket on {winning_shape} (seed=42, lr_mult in {BRACKET_LR_MULTS}) ===", flush=True)
    bracket_runs: Dict[str, Dict[str, Any]] = {}
    tested_mults: List[float] = list(BRACKET_LR_MULTS)
    for lrm in BRACKET_LR_MULTS:
        bracket_runs[f"{lrm:.4f}"] = _get_or_run_c24(winning_shape, seed=42, lr_mult=lrm)

    def _valid_bracket() -> List[Tuple[float, float]]:
        out = []
        for lrm in tested_mults:
            r = bracket_runs[f"{lrm:.4f}"]
            if (r["id_bpb"] is not None) and (not r["nonfinite"]) and (not r["spike_abort"]):
                out.append((lrm, float(r["id_bpb"])))
        return out

    vb = _valid_bracket()
    assert vb, f"All LR bracket runs failed on {winning_shape}!"
    best_lrm, best_bpb = min(vb, key=lambda kv: kv[1])
    base_bpb = float(bracket_runs[f"{BASE_LR_MULT:.4f}"]["id_bpb"] or 999.0)

    # Optional 1-step outer extension if an edge wins by > 0.005 BPB
    extended_lrm: Optional[float] = None
    if (not args.smoke_test) and (best_bpb < base_bpb - EDGE_EXTEND_MARGIN_BPB):
        if abs(best_lrm - min(BRACKET_LR_MULTS)) < 1e-6:
            extended_lrm = 0.7071
        elif abs(best_lrm - max(BRACKET_LR_MULTS)) < 1e-6:
            extended_lrm = 2.8284
        if extended_lrm is not None:
            print(
                f"  [Phase 1B EDGE EXTEND] lr_mult={best_lrm} beat {BASE_LR_MULT} by "
                f"{base_bpb - best_bpb:.4f} BPB (> {EDGE_EXTEND_MARGIN_BPB}); testing {extended_lrm}.",
                flush=True,
            )
            tested_mults.append(extended_lrm)
            bracket_runs[f"{extended_lrm:.4f}"] = _get_or_run_c24(winning_shape, seed=42, lr_mult=extended_lrm)
            vb = _valid_bracket()
            best_lrm, best_bpb = min(vb, key=lambda kv: kv[1])

    sorted_mults = sorted(tested_mults)
    interior_confirmed = (best_lrm > sorted_mults[0]) and (best_lrm < sorted_mults[-1])
    stage1b = {
        "winning_shape": winning_shape,
        "seed": 42,
        "tested_lr_mults": sorted_mults,
        "extended_lr_mult": extended_lrm,
        "runs": bracket_runs,
        "locked_c24_lr_mult": float(best_lrm),
        "locked_c24_id_bpb": round(float(best_bpb), 4),
        "interior_confirmed": bool(interior_confirmed),
    }
    print(
        f"  [Phase 1B LOCKED] shape={winning_shape} | c24_lr_mult={best_lrm} "
        f"(ID_D4={best_bpb:.4f} | interior={interior_confirmed})",
        flush=True,
    )

    # --- Phase 1C: Winning-Shape `choose_gamma` & Throughput ---
    stage1c = run_phase1c_winning_shape_calibration(
        winning_shape=winning_shape,
        c24_steps=c24_steps,
        tr_gpu_i16=tr_gpu_i16,
        device=device,
        amp_ctx=amp_ctx,
        scaler=scaler,
        micro_B=micro_B,
        eff_B=eff_B,
        T_seq=T_seq,
        smoke_test=args.smoke_test,
    )

    verdict = "STAGE1_COMPLETE_STAGE2_GO" if interior_confirmed else "STAGE1_COMPLETE_LR_ON_EDGE"
    _emit_report(verdict=verdict, stage1a=stage1a, stage1b=stage1b, stage1c=stage1c)


if __name__ == "__main__":
    main()
