#!/usr/bin/env python3
"""
C-Loop Stage 2 LM Runner (cloop_kit v1.2.3, Opus Round 27 F2/F3/F4/Q2/Q3/Q4)
===========================================================================
Locked shape: `L16` (`d=416`, `C24: 23,899,360` non-embed, `L-param: DDWDDD . WDDD . WDDDWD`,
`L-compute: DD . WDDD . WD`), `init_gamma = 0.1`, `init_lambda = 0.5`,
`tail_mode = "bf16_quench_ptq"` (pure WSD cosine quench + Dual-D4 PC PTQ, NO SWA),
`val_set = "wiki_code_val_v1"`, `z_coef = 1e-4`.

Execution phases (`--phase all|lr_brackets|c24_gates|lparam_gates|lcompute_gates|assemble`):
  1. Pre-registration check:
     - Verifies frozen v1.2.3 `cloop/config.py` SHA-256
       (`b4665d1e25d2668eb8ca0af85133c50ada4480008aefd5fbe63b141fe3728f93`).
  2. Phase 2A — Symmetric 3-Point LR Brackets at Gate Horizon (Opus F2 & Q4, `seed = 42`):
     - For BOTH `C24` and `L-param`:
         * Run `lr_mult = 1.0` and `1.4142`.
         * Run mandatory 3rd point in winner's direction (`0.7071` if `1.0` wins, `2.0` if `1.4142` wins).
         * Pick best of 3 (`id_bpb` Dual-D4 PC, `R = 4` for `L-param`); tie within `0.001` keeps `1.4142`.
     - Logs Opus R26/R27 4 diagnostics:
         (1) `clip_fraction` per arm,
         (2) core out-proj `||W||` & `||dW||/||W||` at steps `1, 10, 50, 100, 250, 500, 1000, quench_start, end`
             (and on C24 counterpart blocks `B06..B09` for `L-param`, `B02..B05` for `L-compute`),
         (3) core window block attention share `RMS(alpha_win*spatial_out(ctx))/RMS(mixer_out)` vs C24 `B06`/`B02`,
         (4) learned `gamma_a, gamma_m, lambda`, `exit_log_scale`, `bridge_deviation`, plus final `step0_growth`.
  3. Phase 2B — Pre-Registered Gate Runs:
     - `C24` (`GATE_SEEDS = 43, 44, 45`) @ locked `c24_lr_mult`, plus zero-shot k-hop (`k=1,2,3,4,6`).
     - `L-param` (`GATE_SEEDS = 43, 44, 45`) @ locked `l_param_lr_mult`, full `R_SWEEP` (`1..16`),
       `MATH_SWEEP` (`1,2,4,8`), `ptq_drift_R4`, `ptq_drift_R8`, `summarize_run`, final `step0_growth`,
       plus zero-shot k-hop at `R = 4` on `43, 44`.
     - `L-compute` (`L_COMPUTE_SEEDS = 43, 44`) inheriting `l_param_lr_mult`, full `R_SWEEP` & `MATH_SWEEP`.
  4. Phase 2C — Assemble & Gate Scoring:
     - Computes `measured_train_ratio` directly from Stage 2's own logged `C24`/`L-param` `tok_s`
       (Opus "Before Stage 3"), plus paired seed SDs for G3 ID & OOD-math.
     - Optionally merges G4 tiny results (`--tiny-json`) if present.
     - Writes `cloop_stage2_results.json` (exact `cloop_kit` `results_example.json` schema),
       `cloop_stage2_report.json` (full diagnostics + `cloop.gates.decide` verdict), and
       `cloop_stage2_report.result_v2.json` (validated Schema v2.0 receipt), all mirrored to `--mirror-dir`.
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

from cloop import config as C, diagnostics, gates, khop  # noqa: E402
from cloop.depth import DepthSampler, depth_seed  # noqa: E402
from cloop.diagnostics import ClipCounter, SpikeMonitor  # noqa: E402
from cloop.losses import lm_loss  # noqa: E402
from cloop.models import check_param_budget, non_embedding_params, step0_growth  # noqa: E402

from cloud_lab.colab.hardened_c_cloop import (  # noqa: E402
    HARDENED_C24_SHAPES,
    HardenedCNameRoutedOptimizer,
    HardenedFlatWindow,
    build_hardened_c_arm,
    set_model_track_stats,
    set_model_wy_mode,
)
from cloud_lab.colab.run_round11_48m_v3_colab import wsd_lr_factor  # noqa: E402
from cloud_lab.colab.run_round15_1d_exp37c_fix_and_37d_colab import get_amp_ctx_and_scaler  # noqa: E402
from cloud_lab.colab.run_step1_5b_8m_factorial import (  # noqa: E402
    _FastTokWrapper,
    _atomic_write_json,
    _mirror_file,
    _sanitize_json_obj,
    configure_vm_max_power,
    fast_quantize_dual_shell_d4_pc,
)
from cloud_lab.colab.run_step1_5c_crucible import build_or_load_130m_corpus  # noqa: E402
from cloud_lab.receipt_v2 import make_receipt_v2, save_receipt_v2, validate_receipt_v2  # noqa: E402

EXPECTED_CONFIG_SHA256 = "b4665d1e25d2668eb8ca0af85133c50ada4480008aefd5fbe63b141fe3728f93"
LOCKED_SHAPE = "L16"
TAIL_MODE = "bf16_quench_ptq"
VAL_SET_NAME = "wiki_code_val_v1"
LR_TIE_TOL = 0.001


# =============================================================================
# 1. Utilities: SHA-256, Mirroring, PTQ Helper, Diagnostics Probes
# =============================================================================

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


def _apply_dual_d4_pc_inplace(model: nn.Module) -> Dict[str, torch.Tensor]:
    sd_orig = {k: v.detach().clone() for k, v in model.state_dict().items()}
    for nm, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and nm != "readout":
            mod.weight.data.copy_(fast_quantize_dual_shell_d4_pc(mod.weight.data, qmax=7.0).to(mod.weight.dtype))
    if hasattr(model, "embed") and isinstance(model.embed, nn.Embedding):
        model.embed.weight.data.copy_(
            fast_quantize_dual_shell_d4_pc(model.embed.weight.data, qmax=7.0).to(model.embed.weight.dtype)
        )
    return sd_orig


def _restore_sd(model: nn.Module, sd_orig: Dict[str, torch.Tensor]) -> None:
    model.load_state_dict(sd_orig, strict=True)
    ro = getattr(model, "readout", None)
    if isinstance(ro, nn.Linear) and hasattr(model, "embed"):
        ro.weight = model.embed.weight


def _tracked_out_proj_params(model: nn.Module, arm: str) -> List[Tuple[str, nn.Parameter]]:
    """Return core output projections for loop arms, and C24's exact counterpart blocks
    (B06..B09 for L-param, B02..B05 for L-compute) for C24 (Opus R26/R27 Diag #2)."""
    out: List[Tuple[str, nn.Parameter]] = []
    if arm in ("l_param", "l_compute"):
        for bi, blk in enumerate(model.core.blocks):
            for n, p in blk.named_parameters():
                if n.endswith(C.C_CORE_OUT_SUFFIXES):
                    out.append((f"core.b{bi}.{n}", p))
    else:
        n_blk = len(model.blocks)
        idx_set = set()
        if n_blk >= 10:
            idx_set.update([2, 3, 4, 5, 6, 7, 8, 9])
        else:
            idx_set.update(range(n_blk))
        for bi in sorted(idx_set):
            for n, p in model.blocks[bi].named_parameters():
                if n.endswith(C.C_CORE_OUT_SUFFIXES):
                    out.append((f"B{bi:02d}.{n}", p))
    return out


@torch.no_grad()
def measure_window_attn_shares(
    model: nn.Module, arm: str, x_probe: torch.Tensor, amp_ctx: Callable[[], Any]
) -> Dict[str, float]:
    """Measure Opus R26/R27 Diag #3: RMS(alpha_win*spatial_out(ctx))/RMS(mixer_out)
    on core W block (`core.b0` at L16) vs C24's B06 (L-param) and B02 (L-compute)."""
    model.eval()
    prev_wy = None
    for m in model.modules():
        if hasattr(m, "wy_mode"):
            prev_wy = m.wy_mode
            break
    set_model_wy_mode(model, "wy_ieee" if next(model.parameters()).is_cuda else "seq")
    set_model_track_stats(model, True)
    with amp_ctx():
        if arm in ("l_param", "l_compute"):
            _ = model(x_probe, R=C.R_EVAL)
        else:
            _ = model(x_probe)
    shares: Dict[str, float] = {}
    for nm, mod in model.named_modules():
        if isinstance(mod, HardenedFlatWindow) and mod.last_stats and "window_attn_share" in mod.last_stats:
            shares[nm] = round(float(mod.last_stats["window_attn_share"]), 5)
    set_model_track_stats(model, False)
    if prev_wy is not None:
        set_model_wy_mode(model, prev_wy)
    return shares


@torch.no_grad()
def eval_arm_val_and_ptq(
    model: nn.Module,
    arm: str,
    val_sets: Dict[str, Tuple[torch.Tensor, torch.Tensor, float]],
    amp_ctx: Callable[[], Any],
    do_ptq: bool = True,
    full_r_sweep: bool = False,
) -> Dict[str, Any]:
    """Evaluate `PlainLM` or `LoopedLM` in BF16 and Dual-D4 PC PTQ.
    For loop arms with `full_r_sweep=True`, computes full `R_SWEEP` (`1..16`) ID BPB,
    `MATH_SWEEP` (`1,2,4,8`) OOD-math BPB, `ptq_drift_R4`, and `ptq_drift_R8`."""
    model.eval()
    prev_wy = None
    for m in model.modules():
        if hasattr(m, "wy_mode"):
            prev_wy = m.wy_mode
            break
    set_model_wy_mode(model, "wy_ieee" if next(model.parameters()).is_cuda else "seq")
    is_loop = arm in ("l_param", "l_compute")

    def _score_doms(R_val: Optional[int], doms: Sequence[str]) -> Dict[str, float]:
        out_d: Dict[str, float] = {}
        with amp_ctx():
            for dom in doms:
                xv, yv, bpt = val_sets[dom]
                lg = (model(xv, R=R_val) if is_loop else model(xv)).float()
                ce = float(F.cross_entropy(lg.reshape(-1, lg.shape[-1]), yv.reshape(-1)).item())
                out_d[dom] = round(ce / (math.log(2.0) * float(bpt)), 4)
        return out_d

    if not is_loop:
        bf16_dom = _score_doms(None, ("wiki", "code", "math"))
        bf16_id = round(0.5 * (bf16_dom["wiki"] + bf16_dom["code"]), 4)
        res: Dict[str, Any] = {
            "bf16_id_bpb": bf16_id,
            "bf16_by_dom": bf16_dom,
            "bf16_ood_math_bpb": bf16_dom["math"],
        }
        if do_ptq:
            sd_orig = _apply_dual_d4_pc_inplace(model)
            d4_dom = _score_doms(None, ("wiki", "code", "math"))
            _restore_sd(model, sd_orig)
            d4_id = round(0.5 * (d4_dom["wiki"] + d4_dom["code"]), 4)
            res.update({
                "id_bpb": d4_id,
                "d4_by_dom": d4_dom,
                "ood_math_bpb": d4_dom["math"],
                "ptq_drift": round(d4_id - bf16_id, 4),
            })
        if prev_wy is not None:
            set_model_wy_mode(model, prev_wy)
        return res

    # Loop arm (`l_param` / `l_compute`)
    bf16_r4 = _score_doms(C.R_EVAL, ("wiki", "code", "math"))
    bf16_id_r4 = round(0.5 * (bf16_r4["wiki"] + bf16_r4["code"]), 4)
    bf16_id_r8: Optional[float] = None
    if full_r_sweep:
        bf16_r8 = _score_doms(8, ("wiki", "code"))
        bf16_id_r8 = round(0.5 * (bf16_r8["wiki"] + bf16_r8["code"]), 4)
    res = {
        "bf16_id_bpb_R4": bf16_id_r4,
        "bf16_by_dom_R4": bf16_r4,
        "bf16_ood_math_bpb_R4": bf16_r4["math"],
    }
    if bf16_id_r8 is not None:
        res["bf16_id_bpb_R8"] = bf16_id_r8

    if do_ptq:
        sd_orig = _apply_dual_d4_pc_inplace(model)
        if full_r_sweep:
            id_by_R: Dict[str, float] = {}
            d4_dom_r4: Dict[str, float] = {}
            for Rv in C.R_SWEEP:
                dm = _score_doms(Rv, ("wiki", "code"))
                id_by_R[str(Rv)] = round(0.5 * (dm["wiki"] + dm["code"]), 4)
                if Rv == C.R_EVAL:
                    d4_dom_r4 = dict(dm)
            math_by_R: Dict[str, float] = {}
            for Rv in C.MATH_SWEEP:
                dm_m = _score_doms(Rv, ("math",))
                math_by_R[str(Rv)] = dm_m["math"]
            d4_dom_r4["math"] = math_by_R[str(C.R_EVAL)]
            _restore_sd(model, sd_orig)
            d4_id_r4 = id_by_R[str(C.R_EVAL)]
            d4_id_r8 = id_by_R["8"]
            res.update({
                "id_bpb": d4_id_r4,
                "id_bpb_by_R": id_by_R,
                "ood_math_bpb": math_by_R[str(C.R_EVAL)],
                "ood_math_bpb_by_R": math_by_R,
                "d4_by_dom_R4": d4_dom_r4,
                "ptq_drift_R4": round(d4_id_r4 - bf16_id_r4, 4),
                "ptq_drift_R8": round(d4_id_r8 - float(bf16_id_r8), 4),
            })
        else:
            d4_r4 = _score_doms(C.R_EVAL, ("wiki", "code", "math"))
            _restore_sd(model, sd_orig)
            d4_id_r4 = round(0.5 * (d4_r4["wiki"] + d4_r4["code"]), 4)
            res.update({
                "id_bpb": d4_id_r4,
                "d4_by_dom_R4": d4_r4,
                "ood_math_bpb": d4_r4["math"],
                "ptq_drift_R4": round(d4_id_r4 - bf16_id_r4, 4),
            })

    if prev_wy is not None:
        set_model_wy_mode(model, prev_wy)
    return res


@torch.no_grad()
def eval_zero_shot_khop_ptq(
    model: nn.Module,
    arm: str,
    tok_path: str,
    device: torch.device,
    smoke_test: bool,
) -> Dict[str, Any]:
    """Evaluate zero-shot k-hop (`k in {1,2,3,4,6}`) on the shipped Dual-D4 PC model
    (and BF16 for reference) using C's exact BPE-8192 tokenizer."""
    model.eval()
    set_model_wy_mode(model, "wy_ieee" if device.type == "cuda" else "seq")
    tok = _FastTokWrapper(tok_path)
    n_eval = 4 if smoke_test else C.KHOP_TEST_N
    ks = (1, 2) if smoke_test else C.KHOP_ZS_K
    R_val = C.R_EVAL if arm in ("l_param", "l_compute") else None

    sd_orig = _apply_dual_d4_pc_inplace(model)
    shuf_d4 = khop.zero_shot_accuracy(
        model, tok.encode_ids, ks=ks, n=n_eval, R=R_val, order="shuffled",
        device=device, max_tokens=C.ZS_MAX_TOKENS,
    )
    ord_d4 = khop.zero_shot_accuracy(
        model, tok.encode_ids, ks=ks, n=min(200, n_eval), R=R_val, order="ordered",
        device=device, max_tokens=C.ZS_MAX_TOKENS,
    )
    _restore_sd(model, sd_orig)
    return {
        "n_shuffled": int(n_eval),
        "shuffled_d4": {str(k): round(float(v), 4) for k, v in shuf_d4.items()},
        "ordered_d4_diag": {str(k): round(float(v), 4) for k, v in ord_d4.items()},
    }


def _save_rolling_ckpt(
    ck_path: str,
    mirror_dir: str,
    run_key: str,
    step_done: int,
    model: nn.Module,
    opt: HardenedCNameRoutedOptimizer,
    sampler: Optional[DepthSampler],
    spike_mon: SpikeMonitor,
    clips: ClipCounter,
    curve: Dict[str, Any],
    w_diag: Dict[str, Any],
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
        "sampler_sd": sampler.state_dict() if sampler is not None else None,
        "spike_state": spike_mon.state_dict(),
        "clip_state": {"clipped": int(clips.clipped), "steps": int(clips.steps)},
        "curve": curve,
        "w_diag": w_diag,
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


# =============================================================================
# 2. Single 24M Training Run (`c24`, `l_param`, `l_compute`) on Locked `L16`
# =============================================================================

def train_stage2_arm(
    arm: str,
    seed: int,
    lr_mult: float,
    steps: int,
    eff_B: int,
    micro_B: int,
    T_seq: int,
    tr_gpu_i16: torch.Tensor,
    val_sets: Dict[str, Tuple[torch.Tensor, torch.Tensor, float]],
    tok_path: str,
    device: torch.device,
    amp_ctx,
    scaler,
    out_dir: str,
    mirror_dir: str,
    ckpt_every: int,
    smoke_test: bool,
    is_gate_run: bool,
    run_zero_shot: bool,
) -> Dict[str, Any]:
    run_key = f"S2:{LOCKED_SHAPE}:{arm}:s{seed}:st{steps}:T{T_seq}:lrm{lr_mult:.4f}"
    ck_path = os.path.join(out_dir, "active_stage2_ckpt.pt")
    if not smoke_test:
        _restore_file_from_mirror(ck_path, mirror_dir)

    cfg = dict(HARDENED_C24_SHAPES[LOCKED_SHAPE])
    if smoke_test and device.type == "cpu":
        cfg.update(
            n_layers=8, d_model=96, base_d_model=96, n_heads=4, d_k=16, d_v=24,
            d_ff_d=128, d_ff_w=160, win_qh=4, win_kvh=2, win_d_hd=16,
        )
    L_c24 = int(cfg["n_layers"])
    vocab = 8192
    is_loop = arm in ("l_param", "l_compute")

    # Exact deterministic per-seed data stream (`DATA_ORDER_OFFSET = 15300`)
    rng = np.random.default_rng(seed + C.DATA_ORDER_OFFSET)
    max_start = int(tr_gpu_i16.shape[0]) - (T_seq + 1) - 1
    assert max_start > 1, f"Training corpus too short ({tr_gpu_i16.shape[0]}) for T_seq={T_seq}"
    all_starts = rng.integers(0, max_start, size=(steps, eff_B), dtype=np.int64)
    offs = torch.arange(T_seq + 1, device=device, dtype=torch.long).unsqueeze(0)

    # Calibration batch for `measure_rho`: seed's OWN first training batch (4,096 real tokens on GPU)!
    cal_b = min(4, eff_B) if not smoke_test else min(2, eff_B)
    cal_st = torch.from_numpy(all_starts[0, :cal_b]).to(device)
    calib_idx = (tr_gpu_i16[cal_st.unsqueeze(1) + offs[:, :-1]].to(torch.int64) & 0xFFFF)

    torch.manual_seed(seed)
    np.random.seed(seed)
    mdl = build_hardened_c_arm(
        LOCKED_SHAPE, arm, seed=seed, vocab=vocab, cfg_override=cfg,
        calib_idx=(calib_idx if is_loop else None),
        init_gamma=C.INIT_GAMMA, init_lambda=C.INIT_LAMBDA,
        branch_norm=C.BRANCH_NORM, exit_rescale=True, device=device,
    )
    set_model_wy_mode(mdl, "wy_train" if device.type == "cuda" else "seq")
    set_model_track_stats(mdl, False)
    ne_params = int(non_embedding_params(mdl))
    tot_params = int(sum(p.numel() for p in mdl.parameters()))
    init_rho = float(getattr(mdl, "rho", 0.0)) if is_loop else None

    opt = HardenedCNameRoutedOptimizer(
        mdl, c24_n_layers=L_c24, base_lr=0.004, muon_lr=0.028, lr_mult=lr_mult, wd=0.05
    )
    sampler = DepthSampler(depth_seed(seed)) if is_loop else None
    spike_mon = SpikeMonitor(factor=C.SPIKE_FACTOR, steps=C.SPIKE_STEPS)
    clips = ClipCounter(1.0)

    warmup_steps = 1 if smoke_test else min(250, max(10, int(0.05 * steps)))
    quench_start = max(warmup_steps + 1, int(0.75 * steps))
    grad_accum = max(1, eff_B // micro_B)
    assert eff_B == grad_accum * micro_B

    # Opus R26/R27 Diag #2 step snapshots: 1, 10, 50, 100, 250, 500, 1000, quench_start, end
    diag_steps = sorted(set(
        s for s in (1, 10, 50, 100, 250, 500, 1000, quench_start, steps) if 1 <= s <= steps
    ))
    if smoke_test:
        diag_steps = sorted(set([1, max(1, steps // 2), steps]))
    diag_step_set = set(diag_steps)
    tracked_params = _tracked_out_proj_params(mdl, arm)

    eval_pts: Dict[int, str] = {}
    for frac, lbl in ((0.25, "25%"), (0.50, "50%"), (0.75, "75%")):
        eval_pts[min(steps - 1, max(0, int(round(frac * steps)) - 1))] = lbl

    start_step = 0
    elapsed_prev = 0.0
    curve: Dict[str, Any] = {}
    w_diag: Dict[str, Any] = {}

    if os.path.isfile(ck_path) and not smoke_test:
        try:
            ck = torch.load(ck_path, map_location="cpu", weights_only=False)
            if ck.get("run_key") == run_key and int(ck.get("step_done", 0)) < steps:
                mdl.load_state_dict({k: v.to(device) for k, v in ck["model_sd"].items()}, strict=True)
                opt.adam.load_state_dict(ck["adam_sd"])
                for i, b in enumerate(ck["muon_bufs"]):
                    opt.muon_bufs[i].copy_(b.to(device))
                if sampler is not None and ck.get("sampler_sd") is not None:
                    sampler.load_state_dict(ck["sampler_sd"])
                sp_st = ck.get("spike_state", {})
                spike_mon.mean = sp_st.get("mean")
                spike_mon.run = int(sp_st.get("run", 0))
                spike_mon.n = int(sp_st.get("n", 0))
                cl_st = ck.get("clip_state", {})
                clips.clipped = int(cl_st.get("clipped", 0))
                clips.steps = int(cl_st.get("steps", 0))
                curve = dict(ck.get("curve", {}))
                w_diag = dict(ck.get("w_diag", {}))
                start_step = int(ck["step_done"])
                elapsed_prev = float(ck.get("elapsed_s", 0.0))
                print(f"  [{run_key}] RESUMED from rolling ckpt @ step {start_step}/{steps}", flush=True)
        except Exception as exc:
            print(f"  [{run_key}] Rolling ckpt ignored ({exc}); starting fresh.", flush=True)

    # Step-0 window attention share diagnostic
    x_diag = val_sets["wiki"][0][:2, : min(256, T_seq)]
    win_share_step0 = measure_window_attn_shares(mdl, arm, x_diag, amp_ctx) if start_step == 0 else None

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
        step_num = step + 1
        lr_fac = wsd_lr_factor(
            step, steps,
            warmup_frac=float(warmup_steps) / float(max(1, steps)),
            quench_start=float(quench_start) / float(max(1, steps)),
            min_ratio=0.05,
        )
        opt.set_lr_factor(lr_fac)
        opt.zero_grad(set_to_none=True)

        # Draw r_pre ONCE per optimizer step (rule iv) and pass to every micro-batch
        r_pre = sampler.draw() if sampler is not None else None

        pre_snap: Optional[Dict[str, torch.Tensor]] = None
        if step_num in diag_step_set:
            pre_snap = {nm: p.detach().float().clone() for nm, p in tracked_params}

        step_loss_val = 0.0
        step_ce_val = 0.0
        for ga in range(grad_accum):
            st_sl = torch.from_numpy(all_starts[step, ga * micro_B : (ga + 1) * micro_B]).to(device)
            seq = (tr_gpu_i16[st_sl.unsqueeze(1) + offs].to(torch.int64) & 0xFFFF)
            xb, yb = seq[:, :-1], seq[:, 1:]
            with amp_ctx():
                logits = mdl(xb, r_pre=r_pre) if is_loop else mdl(xb)
                loss, ce, _ = lm_loss(logits, yb, z_coef=C.Z_LOSS)
                loss_scaled = loss / float(grad_accum)
            if not torch.isfinite(loss):
                nonfinite = True
                break
            step_loss_val += float(loss.detach().item()) / float(grad_accum)
            step_ce_val += float(ce.detach().item()) / float(grad_accum)
            scaler.scale(loss_scaled).backward()

        if nonfinite:
            print(f"  [{run_key}] NON-FINITE loss at step {step_num}; aborting run.", flush=True)
            break

        if scaler.is_enabled():
            scaler.unscale_(opt.adam)
        gn = torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
        if not math.isfinite(float(gn)):
            nonfinite = True
            print(f"  [{run_key}] NON-FINITE grad norm at step {step_num}; aborting run.", flush=True)
            break
        clips.update(float(gn))
        opt.step(scaler)

        if pre_snap is not None:
            snap_row: Dict[str, Dict[str, float]] = {}
            for nm, p in tracked_params:
                w_old = pre_snap[nm]
                w_new = p.detach().float()
                wn = float(w_new.norm().item())
                dw = float((w_new - w_old).norm().item())
                snap_row[nm] = {"norm": round(wn, 5), "rel_step": round(dw / max(wn, 1e-12), 5)}
            w_diag[str(step_num)] = snap_row
            del pre_snap

        last_ce = step_ce_val
        steps_completed = step_num
        if spike_mon.update(step_loss_val):
            spike_abort = True
            print(f"  [{run_key}] SPIKE ABORT at step {steps_completed}: {spike_mon.reason}", flush=True)
            break

        if step in eval_pts:
            lbl = eval_pts[step]
            ev_mid = eval_arm_val_and_ptq(mdl, arm, val_sets, amp_ctx, do_ptq=False, full_r_sweep=False)
            curve[lbl] = ev_mid
            mdl.train()
            b_id = ev_mid["bf16_id_bpb_R4"] if is_loop else ev_mid["bf16_id_bpb"]
            b_ma = ev_mid["bf16_ood_math_bpb_R4"] if is_loop else ev_mid["bf16_ood_math_bpb"]
            print(
                f"    [{run_key} @ {lbl} ({steps_completed}/{steps})] ce={last_ce:.4f} | "
                f"BF16_ID={b_id:.4f} | math={b_ma:.4f} | clip={clips.fraction:.3f}",
                flush=True,
            )

        if (not smoke_test) and ckpt_every > 0 and (steps_completed % ckpt_every == 0) and (steps_completed < steps):
            _save_rolling_ckpt(
                ck_path, mirror_dir, run_key, steps_completed, mdl, opt, sampler,
                spike_mon, clips, curve, w_diag, elapsed_prev + (time.perf_counter() - t0),
            )
            print(f"  [{run_key}] Rolling ckpt @ {steps_completed}/{steps} saved.", flush=True)

    if device.type == "cuda":
        torch.cuda.synchronize()
    wall_s = round(elapsed_prev + (time.perf_counter() - t0), 2)
    toks_done = int(steps_completed * eff_B * T_seq)
    tok_s = round(toks_done / max(wall_s, 1e-6), 1)
    peak_vram_mb = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1) if device.type == "cuda" else 0.0

    # Pure `bf16_quench_ptq` evaluation (NO SWA!)
    ev: Dict[str, Any] = {}
    win_share_end: Dict[str, float] = {}
    loop_diag: Optional[Dict[str, Any]] = None
    final_growth: Optional[float] = None
    zs_res: Optional[Dict[str, Any]] = None

    if not nonfinite and not spike_abort:
        ev = eval_arm_val_and_ptq(mdl, arm, val_sets, amp_ctx, do_ptq=True, full_r_sweep=(is_loop and is_gate_run))
        win_share_end = measure_window_attn_shares(mdl, arm, x_diag, amp_ctx)
        if is_loop:
            set_model_wy_mode(mdl, "wy_ieee" if device.type == "cuda" else "seq")
            set_model_track_stats(mdl, True)
            rs_map = {int(k): float(v) for k, v in ev["id_bpb_by_R"].items()} if "id_bpb_by_R" in ev else None
            loop_diag = diagnostics.summarize_run(
                mdl, x_diag, R_eval=C.R_EVAL, R_max=16, r_sweep_bpb=rs_map,
            )
            loop_diag["exit_log_scale"] = round(float(mdl.exit_log_scale.detach().item()), 5)
            loop_diag["exit_scale_exp"] = round(float(math.exp(float(mdl.exit_log_scale.detach().item()))), 5)
            set_model_track_stats(mdl, False)
            # Opus Q4 optional free G2 explainer: step0_growth on final loop checkpoint!
            final_growth = round(float(step0_growth(mdl.eval(), calib_idx)), 5)
        if run_zero_shot:
            zs_res = eval_zero_shot_khop_ptq(mdl, arm, tok_path, device, smoke_test)

    _clear_rolling_ckpt(ck_path, mirror_dir)
    del mdl, opt, sampler
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    rec: Dict[str, Any] = {
        "run_key": run_key,
        "shape": LOCKED_SHAPE,
        "arm": arm,
        "seed": int(seed),
        "lr_mult": round(float(lr_mult), 4),
        "steps": int(steps),
        "steps_completed": int(steps_completed),
        "tail_mode": TAIL_MODE,
        "val_set": VAL_SET_NAME,
        "non_embed_params": ne_params,
        "total_params": tot_params,
        "init_rho": round(init_rho, 6) if init_rho is not None else None,
        "tokens_trained": toks_done,
        "tok_per_non_embed": round(toks_done / max(1.0, float(ne_params)), 2),
        "wall_s": wall_s,
        "tok_s": tok_s,
        "peak_vram_mb": peak_vram_mb,
        "final_train_ce": round(last_ce, 4),
        "clip_fraction": round(float(clips.fraction), 4),
        "nonfinite": bool(nonfinite),
        "spike_abort": bool(spike_abort),
        "eval": ev,
        "id_bpb": ev.get("id_bpb"),
        "ood_math_bpb": ev.get("ood_math_bpb"),
        "window_attn_share_step0": win_share_step0,
        "window_attn_share_end": win_share_end,
        "core_out_proj_traj": w_diag,
        "loop_diagnostics": loop_diag,
        "final_step0_growth": final_growth,
        "zero_shot_khop": zs_res,
        "curve": curve,
    }
    print(
        f"  [DONE {run_key}] {tok_s:6.0f} tok/s | VRAM={peak_vram_mb:.0f} MB | "
        f"ID_D4={rec['id_bpb']} | Math_D4={rec['ood_math_bpb']} | "
        f"clip={rec['clip_fraction']:.3f} | growth={final_growth}",
        flush=True,
    )
    return rec


# =============================================================================
# 3. Opus F2 Symmetric 3-Point LR Bracket Picker
# =============================================================================

def pick_f2_lr_winner(runs_by_lrm: Dict[str, Dict[str, Any]]) -> Tuple[float, Dict[str, Any]]:
    """Opus R27 F2 rule: take lowest ID D4 BPB among the 3 points; tie within 0.001 keeps 1.4142."""
    valid = []
    for k, r in runs_by_lrm.items():
        if (r["id_bpb"] is not None) and (not r["nonfinite"]) and (not r["spike_abort"]):
            valid.append((float(k), float(r["id_bpb"])))
    assert valid, f"All LR bracket runs failed: {list(runs_by_lrm.keys())}"
    best_lrm, best_bpb = min(valid, key=lambda kv: kv[1])
    b_141 = next((b for m, b in valid if abs(m - 1.4142) < 1e-3), None)
    tie_to_14142 = False
    if b_141 is not None and abs(best_lrm - 1.4142) > 1e-3 and (b_141 - best_bpb) <= LR_TIE_TOL:
        best_lrm = 1.4142
        best_bpb = b_141
        tie_to_14142 = True
    return best_lrm, {
        "best_lr_mult": best_lrm,
        "best_id_bpb": round(best_bpb, 4),
        "tie_rule_kept_14142": tie_to_14142,
        "scores": {k: r["id_bpb"] for k, r in runs_by_lrm.items()},
    }


# =============================================================================
# 4. Assemble Exact `cloop_kit` Results Dict + Score Gates
# =============================================================================

def assemble_cloop_results(
    prog: Dict[str, Any],
    c24_steps: int,
    tiny_json_path: str = "",
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Build exact `cloop_kit` `results_example.json` schema and score G1-G5 via `gates.decide`."""
    c24_runs = prog.get("c24_gates", {})
    lp_runs = prog.get("lparam_gates", {})
    lc_runs = prog.get("lcompute_gates", {})

    # Measured train ratio from Stage 2's OWN logged throughput (Opus R27 "Before Stage 3")
    c24_toks = [float(r["tok_s"]) for r in c24_runs.values() if r.get("tok_s")]
    lp_toks = [float(r["tok_s"]) for r in lp_runs.values() if r.get("tok_s")]
    measured_ratio: Optional[float] = None
    if c24_toks and lp_toks:
        measured_ratio = round(float(np.mean(c24_toks)) / max(1e-6, float(np.mean(lp_toks))), 4)

    res: Dict[str, Any] = {
        "protocol": {
            "eval_R": int(C.R_EVAL),
            "tail_mode": TAIL_MODE,
            "val_set": VAL_SET_NAME,
            "c24_steps": int(c24_steps),
        },
        "meta": {
            "shape": LOCKED_SHAPE,
            "kit_version": "v1.2.3",
            "config_py_sha256": EXPECTED_CONFIG_SHA256,
            "c24_lr_multiplier": prog.get("locked_c24_lr_mult"),
            "l_param_lr_multiplier": prog.get("locked_lparam_lr_mult"),
            "loop_param_lr": "Adam, base_lr * ds, no weight decay",
            "stage2_measured_train_ratio": measured_ratio,
            "stage3_recommended_c24_long_steps": round(c24_steps * measured_ratio) if measured_ratio else None,
        },
        "c24": {},
        "l_param": {},
        "l_compute": {},
    }
    if measured_ratio is not None:
        res["protocol"]["measured_train_ratio"] = measured_ratio

    for sd, r in sorted(c24_runs.items()):
        ev = r.get("eval", {})
        res["c24"][str(sd)] = {
            "id_bpb": r["id_bpb"],
            "ptq_drift": ev.get("ptq_drift", 0.0),
            "ood_math_bpb": r["ood_math_bpb"],
            "clip_fraction": r["clip_fraction"],
            "nonfinite": r["nonfinite"],
            "spike_abort": r["spike_abort"],
            "steps": r["steps"],
            "tail_mode": r["tail_mode"],
            "val_set": r["val_set"],
        }

    for sd, r in sorted(lp_runs.items()):
        ev = r.get("eval", {})
        res["l_param"][str(sd)] = {
            "id_bpb_by_R": ev.get("id_bpb_by_R", {}),
            "nonfinite": r["nonfinite"],
            "spike_abort": r["spike_abort"],
            "ptq_drift_R4": ev.get("ptq_drift_R4", 0.0),
            "ptq_drift_R8": ev.get("ptq_drift_R8", 0.0),
            "ood_math_bpb_by_R": ev.get("ood_math_bpb_by_R", {}),
            "clip_fraction": r["clip_fraction"],
            "eval_R": int(C.R_EVAL),
            "steps": r["steps"],
            "tail_mode": r["tail_mode"],
            "val_set": r["val_set"],
        }

    for sd, r in sorted(lc_runs.items()):
        ev = r.get("eval", {})
        res["l_compute"][str(sd)] = {
            "id_bpb_by_R": ev.get("id_bpb_by_R", {}),
            "nonfinite": r["nonfinite"],
            "spike_abort": r["spike_abort"],
            "ood_math_bpb_by_R": ev.get("ood_math_bpb_by_R", {}),
            "clip_fraction": r["clip_fraction"],
            "eval_R": int(C.R_EVAL),
            "steps": r["steps"],
            "tail_mode": r["tail_mode"],
            "val_set": r["val_set"],
        }

    # Zero-shot k-hop scores (for Stage 3 G5!)
    zs: Dict[str, Dict[str, Any]] = {"c24": {}, "l_param": {}}
    for sd, r in sorted(c24_runs.items()):
        if r.get("zero_shot_khop"):
            zs["c24"][str(sd)] = r["zero_shot_khop"]["shuffled_d4"]
    for sd, r in sorted(lp_runs.items()):
        if r.get("zero_shot_khop"):
            zs["l_param"][str(sd)] = r["zero_shot_khop"]["shuffled_d4"]
    if zs["c24"] or zs["l_param"]:
        res["zero_shot"] = zs

    # Optional merge of G4 tiny probes (`cloop_g4_tiny_results.json`)
    if tiny_json_path and os.path.isfile(tiny_json_path):
        tj = json.load(open(tiny_json_path, "r", encoding="utf-8"))
        res["tiny"] = tj.get("tiny", tj)

    # Paired seed SDs for G3 (Opus R27 "Before Stage 3")
    paired_stats: Dict[str, Any] = {}
    common_seeds = [str(s) for s in C.GATE_SEEDS if str(s) in res["c24"] and str(s) in res["l_param"]]
    if len(common_seeds) >= 2:
        id_diffs = [
            float(res["l_param"][s]["id_bpb_by_R"][str(C.R_EVAL)]) - float(res["c24"][s]["id_bpb"])
            for s in common_seeds
            if str(C.R_EVAL) in res["l_param"][s].get("id_bpb_by_R", {}) and res["c24"][s].get("id_bpb") is not None
        ]
        math_diffs = [
            float(res["l_param"][s]["ood_math_bpb_by_R"][str(C.R_EVAL)]) - float(res["c24"][s]["ood_math_bpb"])
            for s in common_seeds
            if str(C.R_EVAL) in res["l_param"][s].get("ood_math_bpb_by_R", {}) and res["c24"][s].get("ood_math_bpb") is not None
        ]
        if len(id_diffs) >= 2:
            paired_stats["g3_id_paired_mean"] = round(float(np.mean(id_diffs)), 5)
            paired_stats["g3_id_paired_sd"] = round(float(np.std(id_diffs, ddof=1)), 5)
            paired_stats["g3_id_paired_se"] = round(float(np.std(id_diffs, ddof=1) / math.sqrt(len(id_diffs))), 5)
        if len(math_diffs) >= 2:
            paired_stats["g3_math_paired_mean"] = round(float(np.mean(math_diffs)), 5)
            paired_stats["g3_math_paired_sd"] = round(float(np.std(math_diffs, ddof=1)), 5)
            paired_stats["g3_math_paired_se"] = round(float(np.std(math_diffs, ddof=1) / math.sqrt(len(math_diffs))), 5)

    decision = gates.decide(res)
    decision["paired_seed_diagnostics"] = paired_stats
    return res, decision


# =============================================================================
# 5. Main Orchestrator
# =============================================================================

def main() -> None:
    p = argparse.ArgumentParser(description="C-Loop Stage 2 LM Runner (v1.2.3, L16, bf16_quench_ptq)")
    p.add_argument("--out-dir", type=str, default=os.path.join(_CLOUD_DIR, "results", "cloop_stage2_lm"))
    p.add_argument("--data-dir", type=str, default="/content/cloop_stage2_data")
    p.add_argument("--mirror-dir", type=str, default="")
    p.add_argument("--tiny-json", type=str, default="", help="Optional cloop_g4_tiny_results.json to merge for G1-G4 scoring.")
    p.add_argument(
        "--phase",
        choices=("all", "lr_brackets", "c24_gates", "lparam_gates", "lcompute_gates", "assemble"),
        default="all",
        help="Run all phases sequentially or chunk by phase across Colab sessions.",
    )
    p.add_argument("--c24-steps", type=int, default=5000, help="Locked gate horizon (Opus F3: >= 5000, 7500 preferred).")
    p.add_argument("--eff-batch", type=int, default=16)
    p.add_argument("--micro-batch", type=int, default=0)
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--ckpt-every", type=int, default=250)
    p.add_argument("--smoke-test", action="store_true")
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
    c24_steps = 4 if args.smoke_test else int(args.c24_steps)
    if args.micro_batch > 0:
        micro_B = int(args.micro_batch)
    elif args.smoke_test or device.type != "cuda":
        micro_B = 1 if device.type != "cuda" else 2
    else:
        vram_gb = float(torch.cuda.get_device_properties(device).total_memory) / (1024 ** 3)
        micro_B = 4 if vram_gb >= 18.0 else 2
    while eff_B % micro_B != 0 and micro_B > 1:
        micro_B -= 1

    cfg_sha = sha256_file(os.path.join(_CLOOP_ROOT, "cloop", "config.py"))
    sha_ok = (cfg_sha == EXPECTED_CONFIG_SHA256)
    print(
        f"=== C-Loop Stage 2 LM Runner (cloop_kit v1.2.3, shape={LOCKED_SHAPE}, tail={TAIL_MODE}) ===\n"
        f"  device={device} | gpu={hw.get('gpu_name', 'CPU')} | amp={amp_dtype} | phase={args.phase}\n"
        f"  c24_steps={c24_steps} ({c24_steps * eff_B * T_seq / 1e6:.2f}M tok) | eff_B={eff_B} | micro_B={micro_B} | T={T_seq}\n"
        f"  config.py sha256={cfg_sha[:16]}... (matches_v1.2.3={sha_ok})",
        flush=True,
    )
    if not sha_ok:
        print(f"  [WARN] config.py sha256 mismatch! Expected {EXPECTED_CONFIG_SHA256}", flush=True)
    if (not args.smoke_test) and c24_steps < 5000:
        print(f"  [WARN] Opus F3 requires c24_steps >= 5000 (7500 preferred); running {c24_steps}.", flush=True)

    if not args.smoke_test:
        m_chk = build_hardened_c_arm(LOCKED_SHAPE, "c24", seed=41, vocab=8192)
        check_param_budget(m_chk, C.C24_MEASURED_NON_EMBEDDING[LOCKED_SHAPE], tol=0.02)
        del m_chk
        gc.collect()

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

    prog_path = os.path.join(args.out_dir, "stage2_lm_progress.json")
    if not args.smoke_test:
        _restore_file_from_mirror(prog_path, args.mirror_dir)
    prog: Dict[str, Any] = {
        "kit_version": "v1.2.3",
        "shape": LOCKED_SHAPE,
        "tail_mode": TAIL_MODE,
        "c24_steps": int(c24_steps),
        "eff_B": int(eff_B),
        "T_seq": int(T_seq),
        "lr_brackets": {"c24": {}, "l_param": {}},
        "locked_c24_lr_mult": None,
        "locked_lparam_lr_mult": None,
        "lr_bracket_summary": {},
        "c24_gates": {},
        "lparam_gates": {},
        "lcompute_gates": {},
    }
    if os.path.isfile(prog_path) and not args.smoke_test:
        try:
            loaded = json.load(open(prog_path, "r", encoding="utf-8"))
            if (
                loaded.get("shape") == LOCKED_SHAPE
                and loaded.get("tail_mode") == TAIL_MODE
                and loaded.get("c24_steps") == int(c24_steps)
                and loaded.get("eff_B") == int(eff_B)
                and loaded.get("T_seq") == int(T_seq)
            ):
                prog = loaded
        except Exception:
            pass

    def _save_prog() -> None:
        _atomic_write_json(prog_path, _sanitize_json_obj(prog))
        if args.mirror_dir:
            _mirror_file(prog_path, args.mirror_dir)

    want_phases = (
        {"lr_brackets", "c24_gates", "lparam_gates", "lcompute_gates", "assemble"}
        if args.phase == "all"
        else {args.phase, "assemble"}
    )

    # --- Phase 2A: Symmetric 3-Point LR Brackets on seed=42 (Opus F2 & Q4) ---
    if "lr_brackets" in want_phases:
        print("\n=== [Phase 2A] Symmetric 3-Point LR Brackets on L16 (seed=42, bf16_quench_ptq) ===", flush=True)
        for arm_name in ("c24", "l_param"):
            arm_map = prog["lr_brackets"][arm_name]
            for lrm in (1.0, 1.4142):
                lk = f"{lrm:.4f}"
                if lk not in arm_map:
                    arm_map[lk] = train_stage2_arm(
                        arm=arm_name, seed=42, lr_mult=lrm, steps=c24_steps,
                        eff_B=eff_B, micro_B=micro_B, T_seq=T_seq, tr_gpu_i16=tr_gpu_i16,
                        val_sets=val_sets, tok_path=tok_path, device=device, amp_ctx=amp_ctx,
                        scaler=scaler, out_dir=args.out_dir, mirror_dir=args.mirror_dir,
                        ckpt_every=args.ckpt_every, smoke_test=args.smoke_test,
                        is_gate_run=False, run_zero_shot=False,
                    )
                    _save_prog()
                else:
                    print(f"  [RESUMED LR {arm_name} s42 lrm={lk}] ID_D4={arm_map[lk]['id_bpb']}", flush=True)

            b10 = arm_map["1.0000"]["id_bpb"] if (arm_map["1.0000"]["id_bpb"] is not None and not arm_map["1.0000"]["nonfinite"]) else 999.0
            b14 = arm_map["1.4142"]["id_bpb"] if (arm_map["1.4142"]["id_bpb"] is not None and not arm_map["1.4142"]["nonfinite"]) else 999.0
            third_lrm = 0.7071 if float(b10) < float(b14) else 2.0
            lk3 = f"{third_lrm:.4f}"
            if lk3 not in arm_map:
                print(
                    f"  [Phase 2A {arm_name} 3rd point] 1.0={b10} vs 1.4142={b14} -> running mandatory 3rd point lrm={third_lrm}",
                    flush=True,
                )
                arm_map[lk3] = train_stage2_arm(
                    arm=arm_name, seed=42, lr_mult=third_lrm, steps=c24_steps,
                    eff_B=eff_B, micro_B=micro_B, T_seq=T_seq, tr_gpu_i16=tr_gpu_i16,
                    val_sets=val_sets, tok_path=tok_path, device=device, amp_ctx=amp_ctx,
                    scaler=scaler, out_dir=args.out_dir, mirror_dir=args.mirror_dir,
                    ckpt_every=args.ckpt_every, smoke_test=args.smoke_test,
                    is_gate_run=False, run_zero_shot=False,
                )
                _save_prog()
            else:
                print(f"  [RESUMED LR {arm_name} s42 lrm={lk3}] ID_D4={arm_map[lk3]['id_bpb']}", flush=True)

            winner, summ = pick_f2_lr_winner(arm_map)
            prog["lr_bracket_summary"][arm_name] = summ
            if arm_name == "c24":
                prog["locked_c24_lr_mult"] = winner
            else:
                prog["locked_lparam_lr_mult"] = winner
            _save_prog()
            print(f"  [Phase 2A LOCKED {arm_name}] lr_mult={winner} | summary={summ}", flush=True)

    # --- Phase 2B-1: C24 Gate Seeds (43, 44, 45) ---
    if "c24_gates" in want_phases:
        assert prog["locked_c24_lr_mult"] is not None, "Run --phase lr_brackets first to lock c24_lr_mult!"
        c24_lrm = float(prog["locked_c24_lr_mult"])
        seeds_c24 = [43, 44] if args.smoke_test else list(C.GATE_SEEDS)
        print(f"\n=== [Phase 2B-1] C24 Gate Runs (seeds={seeds_c24}, lr_mult={c24_lrm}) ===", flush=True)
        for sd in seeds_c24:
            sk = str(sd)
            if sk in prog["c24_gates"]:
                print(f"  [RESUMED C24 s{sd}] ID_D4={prog['c24_gates'][sk]['id_bpb']}", flush=True)
                continue
            prog["c24_gates"][sk] = train_stage2_arm(
                arm="c24", seed=sd, lr_mult=c24_lrm, steps=c24_steps,
                eff_B=eff_B, micro_B=micro_B, T_seq=T_seq, tr_gpu_i16=tr_gpu_i16,
                val_sets=val_sets, tok_path=tok_path, device=device, amp_ctx=amp_ctx,
                scaler=scaler, out_dir=args.out_dir, mirror_dir=args.mirror_dir,
                ckpt_every=args.ckpt_every, smoke_test=args.smoke_test,
                is_gate_run=True, run_zero_shot=True,
            )
            _save_prog()

    # --- Phase 2B-2: L-param Gate Seeds (43, 44, 45) ---
    if "lparam_gates" in want_phases:
        assert prog["locked_lparam_lr_mult"] is not None, "Run --phase lr_brackets first to lock l_param_lr_mult!"
        lp_lrm = float(prog["locked_lparam_lr_mult"])
        seeds_lp = [43, 44] if args.smoke_test else list(C.GATE_SEEDS)
        print(f"\n=== [Phase 2B-2] L-param Gate Runs (seeds={seeds_lp}, lr_mult={lp_lrm}) ===", flush=True)
        for sd in seeds_lp:
            sk = str(sd)
            if sk in prog["lparam_gates"]:
                print(f"  [RESUMED L-param s{sd}] ID_D4={prog['lparam_gates'][sk]['id_bpb']}", flush=True)
                continue
            prog["lparam_gates"][sk] = train_stage2_arm(
                arm="l_param", seed=sd, lr_mult=lp_lrm, steps=c24_steps,
                eff_B=eff_B, micro_B=micro_B, T_seq=T_seq, tr_gpu_i16=tr_gpu_i16,
                val_sets=val_sets, tok_path=tok_path, device=device, amp_ctx=amp_ctx,
                scaler=scaler, out_dir=args.out_dir, mirror_dir=args.mirror_dir,
                ckpt_every=args.ckpt_every, smoke_test=args.smoke_test,
                is_gate_run=True, run_zero_shot=(sd in C.C24_LONG_SEEDS),
            )
            _save_prog()

    # --- Phase 2B-3: L-compute Runs (43, 44; inherits L-param's locked LR per Opus Q4) ---
    if "lcompute_gates" in want_phases:
        assert prog["locked_lparam_lr_mult"] is not None, "Run --phase lr_brackets first to lock l_param_lr_mult!"
        lc_lrm = float(prog["locked_lparam_lr_mult"])
        seeds_lc = [43] if args.smoke_test else list(C.L_COMPUTE_SEEDS)
        print(f"\n=== [Phase 2B-3] L-compute Runs (seeds={seeds_lc}, inherited lr_mult={lc_lrm}) ===", flush=True)
        for sd in seeds_lc:
            sk = str(sd)
            if sk in prog["lcompute_gates"]:
                print(f"  [RESUMED L-compute s{sd}] ID_D4={prog['lcompute_gates'][sk]['id_bpb']}", flush=True)
                continue
            prog["lcompute_gates"][sk] = train_stage2_arm(
                arm="l_compute", seed=sd, lr_mult=lc_lrm, steps=c24_steps,
                eff_B=eff_B, micro_B=micro_B, T_seq=T_seq, tr_gpu_i16=tr_gpu_i16,
                val_sets=val_sets, tok_path=tok_path, device=device, amp_ctx=amp_ctx,
                scaler=scaler, out_dir=args.out_dir, mirror_dir=args.mirror_dir,
                ckpt_every=args.ckpt_every, smoke_test=args.smoke_test,
                is_gate_run=True, run_zero_shot=False,
            )
            _save_prog()

    # --- Phase 2C: Assemble cloop_kit results + Score Gates + Receipt v2 ---
    cloop_res, gate_dec = assemble_cloop_results(prog, c24_steps, tiny_json_path=args.tiny_json)
    wall_total = round(time.perf_counter() - t_all, 1)

    res_path = os.path.join(args.out_dir, "cloop_stage2_results.json")
    _atomic_write_json(res_path, _sanitize_json_obj(cloop_res))
    if args.mirror_dir:
        _mirror_file(res_path, args.mirror_dir)

    report = {
        "experiment": "cloop_stage2_lm_l16_v1_2_3",
        "kit_version": "v1.2.3",
        "config_py_sha256": cfg_sha,
        "config_sha_matches_v123": sha_ok,
        "hardware": hw,
        "amp_dtype": amp_dtype,
        "smoke_test": bool(args.smoke_test),
        "phase_requested": args.phase,
        "cloop_results": cloop_res,
        "gate_decision": gate_dec,
        "progress": prog,
        "total_wall_s": wall_total,
    }
    rep_path = os.path.join(args.out_dir, "cloop_stage2_report.json")
    _atomic_write_json(rep_path, _sanitize_json_obj(report))
    if args.mirror_dir:
        _mirror_file(rep_path, args.mirror_dir)

    c24_tok_s = float(np.mean([r["tok_s"] for r in prog["c24_gates"].values()])) if prog["c24_gates"] else 0.0
    peak_vram = (
        round(float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 2), 1)
        if device.type == "cuda" else 0.0
    )
    rec = make_receipt_v2(
        sprint="step1_5d_cloop_stage2_lm",
        experiment="cloop_stage2_lm_l16_v1_2_3",
        env="colab_gpu" if device.type == "cuda" else "cloud_cpu_smoke",
        model="HardenedC_FlatGDN_DP2_CLoop_L16_24M",
        seed=43,
        params_neural=int(C.C24_MEASURED_NON_EMBEDDING[LOCKED_SHAPE]),
        train_seq_len=int(T_seq),
        K_train=int(C.R_EVAL),
        steps=int(c24_steps),
        wall_clock_s=wall_total,
        tokens_per_sec_train=round(c24_tok_s, 1),
        peak_vram_mb=peak_vram,
        metrics={
            "decision": gate_dec["decision"],
            "config_sha_matches_v123": sha_ok,
            "locked_c24_lr_mult": prog.get("locked_c24_lr_mult"),
            "locked_lparam_lr_mult": prog.get("locked_lparam_lr_mult"),
            "g1_verdict": gate_dec["gates"]["G1"]["verdict"],
            "g2_verdict": gate_dec["gates"]["G2"]["verdict"],
            "g3_verdict": gate_dec["gates"]["G3"]["verdict"],
            "g4_verdict": gate_dec["gates"]["G4"]["verdict"],
            "stage2_measured_train_ratio": cloop_res["meta"].get("stage2_measured_train_ratio"),
            "total_wall_s": wall_total,
        },
        extra={
            "kit_version": "v1.2.3",
            "config_py_sha256": cfg_sha,
            "shape": LOCKED_SHAPE,
            "tail_mode": TAIL_MODE,
            "phase": args.phase,
            "eff_batch": int(eff_B),
            "micro_batch": int(micro_B),
            "gpu": hw.get("gpu_name", "CPU"),
            "smoke_test": bool(args.smoke_test),
        },
    )
    v2_path = os.path.join(args.out_dir, "cloop_stage2_report.result_v2.json")
    save_receipt_v2(rec, v2_path)
    ok_v2, errs_v2 = validate_receipt_v2(v2_path)
    assert ok_v2, f"Receipt v2 validation failed: {errs_v2}"
    if args.mirror_dir:
        _mirror_file(v2_path, args.mirror_dir)

    print("\n" + gates.report_markdown(gate_dec), flush=True)
    print(f"\n[DONE] Saved {res_path}, {rep_path}, {v2_path} (v2_valid={ok_v2}, wall={wall_total:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
