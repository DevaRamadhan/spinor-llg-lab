"""
C-Loop Stage 0c — Real-C v1.2.1 Verification, choose_gamma Calibration, S_3 Confirmation & Re-Pilot
====================================================================================================

Executes ALL 6 pre-registered Stage 0c checks from `cloud_lab/cloop_kit/CHANGES.md` (v1.2.1)
plus Decision 2a's 8-seed `A2` Check 4 confirmation on Blackwell G4 / L4 / CPU smoke test:

  Check 0c-1 — Real-C v1.2.1 Kit Verification Battery:
    - T=530 (> W=512) decode parity at R=4 and R=8 (IEEE FP32 <= 1e-3, BRANCH_NORM + WINDOW_CAP=2.0),
    - Iso-param L12/L16/L24 shapes (`L-param - C24 == 24*d + 13`, `reinit_params == []`, C24-L12 <= 2% of 23.81M),
    - Strict expansive eigenvalue check (`gamma*(1-beta) < -1.0` == 0, including saturated logit=20 reflections),
    - Full `HardenedCNameRoutedOptimizer` routing (`exit_log_scale -> adam_loop_nodecay`, L_C24 on L-compute,
      zero gates/bridge in Muon) + Step-1 finite Muon+AdamW check,
    - `BRANCH_NORM` scale-invariance check (7x scaling core `o_proj` & `w_down`),
    - Tiny twins bit-exact weight sharing (`build_hardened_c_s3_twins`),
    - Records `sha256(cloud_lab/cloop_kit/cloop/config.py)`.

  Check 0c-2 — Step-0 `choose_gamma` Edge-of-Chaos Calibration (>= 4,096 Real Tokens):
    - Runs `cloop.models.choose_gamma` over `GAMMA_LADDER = (0.2, 0.1, 0.05)` on:
        * L12 L-param   (seed 41, real >= 4,096-token calibration batch),
        * L12 L-compute (seed 41, real >= 4,096-token calibration batch),
        * Tiny S_3 A2   (seed 42, 4,096 real S_3 tokens: B=128, L=32).
    - Records every per-pass growth factor & rho without overriding the rule's pick.

  Check 0c-3 — Step-0 Checks on Real C at the Picked Gammas:
    - Loop alive: `0.6 < pass_step_ratio < 1.1` AND `max |Δlogits(R=8, R=4)| > 1e-3`,
    - BF16 finite at R=8 and R=16 (`dp2_state_norm_max`, `window_max_logit_max`),
    - Core output-projection first-step grad L1 (`r_pre=2`) >= 0.30x C24 (total + per-suffix breakdown),
    - Coda input RMS equals `rho` (`rel_err < 1e-4`).

  Check 0c-4 — Opus Flag #1 Per-Block Residual Growth on C24-L12 (B00..B11):
    - Logs `kind`, `rms(x_in)`, `rms(m)`, `rms(f)`, `rms(x_out - x_in)`, `rms(x_out)` for all 12 blocks
      (plus `alpha_short * short_conv` RMS on window blocks B02, B06, B10).

  Check 0c-5 — Check 4 8-Seed A2 Confirmation (Seeds 42..49) + Tiny-Twin S_3 Re-Pilot (Seeds 42..45):
    - Bit-exact Suite 4B 50%-distractor S_3 (`L_tr=32`, `TINY_S3_STEPS=2400`, `lm_loss` z=1e-4, `lr_mult=1.4142`):
      * Part 5A: Unmodified Hardened C plain twin on all 8 pilot seeds `42..49` (Check 4 bar: L128 >= 90%),
      * Part 5B: v1.2 BRANCH_NORM loop twin at picked `gamma_tiny_s3` on pilot seeds `42..45` (NOT G4 seeds 50..57!),
        evaluated at `R in (2, 4, 8, 12)` across `L in (32, 128, 256, 512, 1024, 2048)`
        (Stage 0c bar: >= 50% at L32 on >= 3/4 seeds).
    - Crash-safe per-seed JSON persistence + Drive mirroring.

  Check 0c-6 — v1.2 Throughput & `c24_long_steps` Re-Measurement (L12):
    - Measures steady-state BF16 `tok/s` for C24, L-param (v1.2 BRANCH_NORM), and L-compute,
      and recomputes `measured_train_ratio` & `c24_long_steps = round(c24_steps * ratio)`.

Writes RFC-8259 JSON + Schema v2.0 validated receipt strictly inside `--out-dir` (zero leftover `.pt`).
"""
from __future__ import annotations

import argparse
import gc
import hashlib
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
_CLOUD_DIR = os.path.abspath(os.path.join(_THIS_DIR, ".."))
_REPO_ROOT = os.path.abspath(os.path.join(_CLOUD_DIR, ".."))
_CLOOP_KIT_DIR = os.path.join(_CLOUD_DIR, "cloop_kit")
for _p in (_REPO_ROOT, _CLOOP_KIT_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from cloop import arm_table, config as C, diagnostics  # noqa: E402
from cloop.depth import DepthSampler, depth_seed  # noqa: E402
from cloop.diagnostics import ClipCounter  # noqa: E402
from cloop.loop import loop_param_names  # noqa: E402
from cloop.losses import lm_loss  # noqa: E402
from cloop.models import (  # noqa: E402
    check_param_budget,
    choose_gamma,
    core_slice,
    non_embedding_params,
)
from cloud_lab.receipt_v2 import make_receipt_v2, validate_receipt_v2  # noqa: E402
from cloud_lab.colab.hardened_c_cloop import (  # noqa: E402
    HARDENED_C24_SHAPES,
    HARDENED_C_S3_SPEC,
    HardenedCNameRoutedOptimizer,
    HardenedFlatWindow,
    build_hardened_c_arm,
    build_hardened_c_s3_twins,
    set_model_track_stats,
    set_model_wy_mode,
)
from cloud_lab.colab.triton_wy_gated_deltanet import _HAS_TRITON  # noqa: E402
from cloud_lab.colab.run_cloop_stage0 import _ieee_fp32_matmul, _sha256_file  # noqa: E402
from cloud_lab.colab.run_round11_48m_v3_colab import wsd_lr_factor  # noqa: E402
from cloud_lab.colab.run_round15_1d_exp37c_fix_and_37d_colab import get_amp_ctx_and_scaler  # noqa: E402
from cloud_lab.colab.run_step1_5b_8m_factorial import (  # noqa: E402
    _FastTokWrapper,
    _atomic_write_json,
    _clip_grad_norm,
    _mirror_file,
    _sanitize_json_obj,
    configure_vm_max_power,
)
from cloud_lab.colab.run_step1_5c_crucible import sample_distractor_s3_batch  # noqa: E402


# =============================================================================
# Real Calibration Batch Loader (>= 4,096 real BPE tokens from seed 41)
# =============================================================================

def _find_train_mixed_bin(search_dirs: List[str]) -> Optional[str]:
    seen = set()
    cands: List[str] = []
    for d in search_dirs:
        if not d or not os.path.isdir(d):
            continue
        rd = os.path.realpath(d)
        if rd in seen:
            continue
        seen.add(rd)
        for rel in (
            "train_mixed_ids.bin",
            os.path.join("corpus_cache_130m", "train_mixed_ids.bin"),
            os.path.join("corpus_130m", "train_mixed_ids.bin"),
            os.path.join("step1_5c_crucible", "corpus_cache_130m", "train_mixed_ids.bin"),
            os.path.join("step1_5c_crucible", "corpus_130m", "train_mixed_ids.bin"),
            os.path.join("step1_5c_data", "corpus_130m", "train_mixed_ids.bin"),
        ):
            cand = os.path.join(rd, rel)
            if os.path.isfile(cand):
                cands.append(cand)
        if not cands:
            for root, _, files in os.walk(rd):
                if "train_mixed_ids.bin" in files:
                    cands.append(os.path.join(root, "train_mixed_ids.bin"))
    if not cands:
        return None
    return max(set(cands), key=lambda p: os.path.getsize(p))


def load_real_calibration_batch(
    seed: int,
    device: torch.device,
    search_dirs: List[str],
    smoke_test: bool,
) -> Tuple[torch.Tensor, torch.Tensor, str]:
    """Load real >= 4,096-token calibration batch (x, y) on `device` for `seed`.

    Prefers `train_mixed_ids.bin` using the exact Stage 1/2 data-order RNG (`seed + 15300`).
    Falls back cleanly to the repo's real BPE-8192 `WIKI_BLOCKS_R6` + `PYTHON_CODE_BLOCKS` corpus.
    """
    B = 2 if smoke_test else 4
    T = 128 if smoke_test else 1024  # 4 * 1024 = 4,096 tokens on full run

    bin_path = _find_train_mixed_bin(search_dirs) if not smoke_test else None
    if bin_path is not None:
        mm = np.memmap(bin_path, dtype=np.uint16, mode="r")
        max_ps = len(mm) - T - 1
        if max_ps > B:
            rng = np.random.default_rng(int(seed) + C.DATA_ORDER_OFFSET)
            starts = rng.integers(0, max_ps, size=(B,))
            seqs = np.stack([mm[int(s) : int(s) + T + 1].astype(np.int64) for s in starts])
            seq_t = torch.from_numpy(seqs).to(device)
            return seq_t[:, :-1].contiguous(), seq_t[:, 1:].contiguous(), f"train_mixed_ids.bin:{os.path.basename(os.path.dirname(bin_path))}"

    from cloud_lab.audit_round7_track7c_32m import WIKI_BLOCKS_R6
    from cloud_lab.audit_round8_track8c_48m import PYTHON_CODE_BLOCKS

    tok = _FastTokWrapper(os.path.join(_REPO_ROOT, "results", "gpu", "round6", "bpe_8192_tokenizer.json"))
    ids: List[int] = []
    for txt in list(WIKI_BLOCKS_R6) + list(PYTHON_CODE_BLOCKS):
        ids.extend(tok.encode_ids(txt) + [tok.eos_id])
    need = B * (T + 1)
    arr = np.asarray(ids, dtype=np.int64)
    if len(arr) < need:
        reps = (need // len(arr)) + 1
        arr = np.tile(arr, reps)
    rng = np.random.default_rng(int(seed) + C.DATA_ORDER_OFFSET)
    max_ps = max(1, len(arr) - T - 1)
    starts = rng.integers(0, max_ps, size=(B,))
    seqs = np.stack([arr[int(s) : int(s) + T + 1] for s in starts])
    seq_t = torch.from_numpy(seqs).to(device)
    return seq_t[:, :-1].contiguous(), seq_t[:, 1:].contiguous(), f"repo_wiki_code_bpe8192(pool={len(ids)})"


# =============================================================================
# Check 0c-1: Real-C v1.2.1 Kit Verification Battery
# =============================================================================

def run_check0c_1_real_c_battery(device: torch.device, smoke_test: bool) -> Dict[str, Any]:
    print("\n=== [Stage 0c — Check 1/6] Real-C v1.2.1 Kit Verification Battery ===", flush=True)
    cfg_path = os.path.join(_CLOOP_KIT_DIR, "cloop", "config.py")
    cfg_sha = _sha256_file(cfg_path)

    # 1a. Decode parity past W=512 (T=530, R=4 & R=8, IEEE FP32, BRANCH_NORM=True, WINDOW_CAP=2.0)
    small_cfg = dict(
        n_layers=6, d_model=96, n_heads=4, d_k=16, d_v=24, d_ff_d=128, d_ff_w=160,
        window_size=512, win_qh=4, win_kvh=2, win_d_hd=16, dp_steps=2, base_d_model=96,
    )
    torch.manual_seed(7)
    x_long = torch.randint(0, 256, (1, 530), device=device)
    lp_s = build_hardened_c_arm(
        "S6", "l_param", seed=43, vocab=256, cfg_override=small_cfg, calib_idx=x_long[:, :64], device=device
    ).eval()
    set_model_wy_mode(lp_s, "wy_ieee")
    set_model_track_stats(lp_s, False)
    decode_errs: Dict[str, float] = {}
    with torch.no_grad(), _ieee_fp32_matmul():
        for R_val in (4, 8):
            par = lp_s(x_long, R=R_val)
            cache = lp_s.init_cache(R_val)
            o0, cache = lp_s.decode_step(x_long[:, :510], cache)
            outs = [o0]
            for t in range(510, 530):
                ot, cache = lp_s.decode_step(x_long[:, t : t + 1], cache)
                outs.append(ot)
            dec = torch.cat(outs, dim=1)
            decode_errs[f"R{R_val}_max_diff"] = float((par - dec).abs().max().item())
            decode_errs[f"R{R_val}_past_W512"] = float((par[:, 512:] - dec[:, 512:]).abs().max().item())
    del lp_s

    # 1b. Shapes & parameter counts (L12, L16, L24: L-param - C24 == 24*d + 13, zero core reinit, WINDOW_CAP=2.0)
    shapes_out: Dict[str, Any] = {}
    shapes_ok = True
    for sh in ("L12", "L16", "L24"):
        d = HARDENED_C24_SHAPES[sh]["d_model"]
        c24 = build_hardened_c_arm(sh, "c24", seed=43)
        lp = build_hardened_c_arm(sh, "l_param", seed=43, rho=0.25)
        lc = build_hardened_c_arm(sh, "l_compute", seed=43, rho=0.25)
        ne_c = non_embedding_params(c24)
        ne_lp = non_embedding_params(lp)
        ne_lc = non_embedding_params(lc)
        diff_lp = sum(p.numel() for p in lp.parameters()) - sum(p.numel() for p in c24.parameters())
        expected_diff = 24 * d + 13
        win_caps = [m.spatial_bound for m in lp.modules() if isinstance(m, HardenedFlatWindow)]
        budget_ok = True
        try:
            check_param_budget(c24, C.C24_MEASURED_NON_EMBEDDING["L12"], tol=0.02)
        except ValueError:
            budget_ok = False
        sh_ok = bool(
            budget_ok
            and diff_lp == expected_diff
            and lp.core.reinit_params == []
            and lp.core.branch_norm is True
            and all(abs(wc - C.WINDOW_CAP) < 1e-12 for wc in win_caps)
        )
        shapes_ok = shapes_ok and sh_ok
        shapes_out[sh] = {
            "c24_non_embed": ne_c,
            "l_param_non_embed": ne_lp,
            "l_compute_non_embed": ne_lc,
            "l_param_minus_c24": diff_lp,
            "expected_24d_plus_13": expected_diff,
            "window_caps": win_caps,
            "core_reinit_params": list(lp.core.reinit_params),
            "pass": sh_ok,
        }
        del c24, lp, lc

    # 1c. Strict expansive check (< -1.0) on saturated fp32 logits
    sat_g = torch.sigmoid(torch.tensor([16.0, 18.0, 25.0, 40.0], dtype=torch.float32, device=device))
    sat_b = 2.0 * torch.sigmoid(torch.tensor([16.0, 18.0, 25.0, 40.0], dtype=torch.float32, device=device))
    sat_lam = sat_g[:, None] * (1.0 - sat_b[None, :])
    strict_exp_sat = int((sat_lam < C.EXPANSIVE_EIG).sum().item())
    exact_neg1_sat = int((sat_lam == -1.0).sum().item())

    # 1d. Tiny twins v1.2.2 weight sharing (plain out-proj redrawn at 0.02, loop keeps C init, all other weights exact)
    tb, tl = build_hardened_c_s3_twins(seed=42, smoke_test=smoke_test)
    twins_shared = bool(
        torch.equal(tb.embed.weight, tl.embed.weight)
        and tl.core.reinit_params == []
        and tl.exit_log_scale is None
        and all(
            (abs(pb.std().item() / C.TINY_PLAIN_OUT_STD - 1.0) < 0.15)
            if f"{part}.{nb}".endswith(C.C_CORE_OUT_SUFFIXES)
            else torch.equal(pb, pl)
            for b, l in zip(tb.blocks, tl.core.blocks)
            for part in ("mixer", "ffn")
            for (nb, pb), (_, pl) in zip(getattr(b, part).named_parameters(), getattr(l, part).named_parameters())
        )
    )
    del tb, tl

    # 1e. Optimizer router + BRANCH_NORM scale invariance + Muon Step-1 finite check on L12 L-param
    torch.manual_seed(0)
    x_tiny = torch.randint(0, 8192, (2, 32), device=device)
    lp12 = build_hardened_c_arm("L12", "l_param", seed=43, calib_idx=x_tiny, device=device)
    lc12 = build_hardened_c_arm("L12", "l_compute", seed=43, calib_idx=x_tiny, device=device)
    set_model_wy_mode(lp12, "wy_ieee")
    opt_lp = HardenedCNameRoutedOptimizer(lp12)
    opt_lc = HardenedCNameRoutedOptimizer(lc12)
    router_ok = bool(
        len(opt_lp.route_map) == sum(1 for p in lp12.parameters() if p.requires_grad)
        and opt_lp.route_map.get("exit_log_scale") == "adam_loop_nodecay"
        and sorted(loop_param_names(lp12)) == sorted(C.LOOP_PARAM_NAMES)
        and all("gate_proj" not in n and "bridge" not in n for n, _, _ in opt_lp.muon_params)
        and opt_lc.c24_n_layers == 12
        and abs(opt_lc.depth_scale - math.sqrt(4.0 / 12.0)) < 1e-12
    )
    del lc12, opt_lc

    # 7x scaling of core linear output projections (o_proj & w_down) must leave logits unchanged under BRANCH_NORM
    lp12.eval()
    with torch.no_grad(), _ieee_fp32_matmul():
        lg_before = lp12(x_tiny, R=4)
        saved_w = []
        for blk in lp12.core.blocks:
            for n, p in blk.named_parameters():
                if n.endswith(("o_proj.weight", "w_down.weight")):
                    saved_w.append((p, p.detach().clone()))
                    p.mul_(7.0)
        lg_after = lp12(x_tiny, R=4)
        scale_inv_diff = float((lg_after - lg_before).abs().max().item())
        for p, w0 in saved_w:
            p.copy_(w0)

    # Muon + AdamW Step-1 finite update check
    lp12.train()
    opt_lp.zero_grad(set_to_none=True)
    loss_s1, _, _ = lm_loss(lp12(x_tiny[:, :-1], r_pre=1), x_tiny[:, 1:])
    loss_s1.backward()
    _clip_grad_norm(lp12.parameters(), 1.0, device)
    opt_lp.step()
    muon_step1_finite = bool(all(torch.isfinite(p).all().item() for p in lp12.parameters()))
    del lp12, opt_lp
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    decode_ok = all(v <= 1e-3 for v in decode_errs.values())
    passed = bool(
        decode_ok
        and shapes_ok
        and strict_exp_sat == 0
        and exact_neg1_sat >= 1
        and twins_shared
        and router_ok
        and scale_inv_diff < 1e-4
        and muon_step1_finite
    )
    res = {
        "config_py_sha256": cfg_sha,
        "decode_parity_t530": decode_errs,
        "shapes": shapes_out,
        "strict_expansive_sat_count": strict_exp_sat,
        "exact_neg1_reflection_sat_count": exact_neg1_sat,
        "tiny_twins_bit_exact_weights": twins_shared,
        "router_ok": router_ok,
        "branch_norm_7x_o_proj_w_down_max_diff": scale_inv_diff,
        "muon_step1_finite": muon_step1_finite,
        "pass": passed,
    }
    print(
        f"  [0c-1] decode_R8={decode_errs['R8_max_diff']:.2e} | shapes={shapes_ok} | "
        f"twins_exact={twins_shared} | router={router_ok} | 7x_inv={scale_inv_diff:.2e} | "
        f"muon_fin={muon_step1_finite} | PASS={passed}",
        flush=True,
    )
    return res


# =============================================================================
# Check 0c-2: Step-0 choose_gamma Calibration (>= 4,096 Real Tokens)
# =============================================================================

def run_check0c_2_choose_gamma(
    device: torch.device,
    calib_x: torch.Tensor,
    calib_source: str,
    smoke_test: bool,
) -> Dict[str, Any]:
    print("\n=== [Stage 0c — Check 2/6] Step-0 choose_gamma Calibration on Real C ===", flush=True)
    cfg12 = dict(HARDENED_C24_SHAPES["L12"])
    if smoke_test and device.type == "cpu":
        cfg12.update(n_layers=6, d_model=96, n_heads=4, d_k=16, d_v=24, d_ff_d=128, d_ff_w=160, win_qh=4, win_kvh=2, win_d_hd=16, base_d_model=96)
    V_cal = 256 if (smoke_test and device.type == "cpu") else 8192
    idx_lm = (calib_x % V_cal).to(device)

    rhos: Dict[str, float] = {}

    def _build_lp(g: float):
        m = build_hardened_c_arm("L12", "l_param", seed=41, vocab=V_cal, cfg_override=cfg12, calib_idx=idx_lm, init_gamma=g, device=device)
        set_model_wy_mode(m, "wy_ieee")
        rhos["l_param"] = float(m.rho)
        return m

    def _build_lc(g: float):
        m = build_hardened_c_arm("L12", "l_compute", seed=41, vocab=V_cal, cfg_override=cfg12, calib_idx=idx_lm, init_gamma=g, device=device)
        set_model_wy_mode(m, "wy_ieee")
        rhos["l_compute"] = float(m.rho)
        return m

    pick_lp, growth_lp = choose_gamma(_build_lp, idx_lm)
    print(f"  [0c-2] L12 L-param   (seed 41, {idx_lm.numel()} toks): pick={pick_lp} | growth={growth_lp} | rho={rhos['l_param']:.5f}", flush=True)
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    pick_lc, growth_lc = choose_gamma(_build_lc, idx_lm)
    print(f"  [0c-2] L12 L-compute (seed 41, {idx_lm.numel()} toks): pick={pick_lc} | growth={growth_lc} | rho={rhos['l_compute']:.5f}", flush=True)
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Tiny S_3 A2 calibration on 4,096 real S_3 tokens (B=128, L=32)
    B_s3_cal = 16 if smoke_test else 128
    L_s3_cal = 16 if smoke_test else 32
    s3_cal_x, _ = sample_distractor_s3_batch(B_s3_cal, L_s3_cal, np.random.default_rng(78000), 0.5)
    s3_cal_x = s3_cal_x.to(device)

    def _build_s3(g: float):
        _, lp = build_hardened_c_s3_twins(seed=42, vocab=16, smoke_test=smoke_test, init_gamma=g, device=device)
        set_model_wy_mode(lp, "wy_ieee" if device.type == "cuda" else "seq")
        return lp

    pick_s3, growth_s3 = choose_gamma(_build_s3, s3_cal_x)
    print(f"  [0c-2] Tiny S_3 A2   (seed 42, {s3_cal_x.numel()} toks): pick={pick_s3} | growth={growth_s3}", flush=True)

    tokens_ok = bool(smoke_test or (idx_lm.numel() >= 4096 and s3_cal_x.numel() >= 4096))
    picks_valid = all(p in C.GAMMA_LADDER for p in (pick_lp, pick_lc, pick_s3))
    passed = bool(tokens_ok and picks_valid)
    return {
        "calib_source": calib_source,
        "lm_calib_shape": list(idx_lm.shape),
        "lm_calib_tokens": int(idx_lm.numel()),
        "s3_calib_shape": list(s3_cal_x.shape),
        "s3_calib_tokens": int(s3_cal_x.numel()),
        "ladder": list(C.GAMMA_LADDER),
        "l12_l_param": {
            "seed": 41,
            "pick": float(pick_lp),
            "init_lambda": float(C.ANCHOR / pick_lp),
            "rho": round(rhos["l_param"], 6),
            "growth": {str(k): round(float(v), 6) for k, v in growth_lp.items()},
        },
        "l12_l_compute": {
            "seed": 41,
            "pick": float(pick_lc),
            "init_lambda": float(C.ANCHOR / pick_lc),
            "rho": round(rhos["l_compute"], 6),
            "growth": {str(k): round(float(v), 6) for k, v in growth_lc.items()},
        },
        "tiny_s3_a2": {
            "seed": 42,
            "pick": float(pick_s3),
            "init_lambda": float(C.ANCHOR / pick_s3),
            "growth": {str(k): round(float(v), 6) for k, v in growth_s3.items()},
        },
        "pass": passed,
    }


# =============================================================================
# Check 0c-3: Step-0 Checks on Real C at the Picked Gammas
# =============================================================================

def run_check0c_3_step0_checks(
    device: torch.device,
    amp_ctx,
    calib_x: torch.Tensor,
    calib_y: torch.Tensor,
    picks: Dict[str, Any],
    smoke_test: bool,
) -> Dict[str, Any]:
    print("\n=== [Stage 0c — Check 3/6] Step-0 Checks on Real C at Picked Gammas ===", flush=True)
    cfg12 = dict(HARDENED_C24_SHAPES["L12"])
    if smoke_test and device.type == "cpu":
        cfg12.update(n_layers=6, d_model=96, n_heads=4, d_k=16, d_v=24, d_ff_d=128, d_ff_w=160, win_qh=4, win_kvh=2, win_d_hd=16, base_d_model=96)
    V_cal = 256 if (smoke_test and device.type == "cpu") else 8192
    idx_lm = (calib_x % V_cal).to(device)
    tgt_lm = (calib_y % V_cal).to(device)
    x_probe = idx_lm[:2, :64]
    x_grad = idx_lm[:2, :128]
    y_grad = tgt_lm[:2, :128]

    pick_lp = float(picks["l12_l_param"]["pick"])
    pick_lc = float(picks["l12_l_compute"]["pick"])
    pick_s3 = float(picks["tiny_s3_a2"]["pick"])

    c24 = build_hardened_c_arm("L12", "c24", seed=41, vocab=V_cal, cfg_override=cfg12, device=device)
    lp = build_hardened_c_arm(
        "L12", "l_param", seed=41, vocab=V_cal, cfg_override=cfg12, calib_idx=idx_lm, init_gamma=pick_lp, device=device
    )
    lc = build_hardened_c_arm(
        "L12", "l_compute", seed=41, vocab=V_cal, cfg_override=cfg12, calib_idx=idx_lm, init_gamma=pick_lc, device=device
    )
    for m in (c24, lp, lc):
        set_model_wy_mode(m, "wy_ieee")

    def _check_lm_arm(mdl, name: str, pick_g: float) -> Dict[str, Any]:
        mdl.eval()
        set_model_track_stats(mdl, True)
        seen: Dict[str, torch.Tensor] = {}

        def _pre_hook(mod, args):
            if "x" not in seen:
                seen["x"] = args[0].detach()
            return None  # CRITICAL: return None so subsequent forwards are never overwritten!

        h_hook = mdl.coda[0].register_forward_pre_hook(_pre_hook)
        with torch.no_grad():
            tr = diagnostics.pass_trace(mdl, x_probe, 8)
            steps_t = [t["step"] for t in tr]
            pass_step_ratio = (steps_t[-1] / steps_t[1]) ** (1.0 / (len(steps_t) - 2))
            dlog_8_4 = float((mdl(x_probe, R=8) - mdl(x_probe, R=4)).abs().max().item())
            bf16_stats: Dict[str, Any] = {}
            for R_bf in (8, 16):
                with amp_ctx():
                    lg_bf = mdl(x_probe, R=R_bf)
                rec = diagnostics.sublayer_record(mdl, x_probe, R=R_bf)
                st_list = rec.get("mixer_stats", [])
                dp2_max = max((s["dp2_state_norm"] for s in st_list if "dp2_state_norm" in s), default=0.0)
                win_max = max((s["window_max_logit"] for s in st_list if "window_max_logit" in s), default=0.0)
                bf16_stats[f"R{R_bf}"] = {
                    "all_finite": bool(torch.isfinite(lg_bf).all().item()),
                    "dp2_state_norm_max": round(float(dp2_max), 4),
                    "window_max_logit_max": round(float(win_max), 4),
                }
        h_hook.remove()
        coda_rms = float(seen["x"].float().pow(2).mean().sqrt().item())
        rho_rel_err = abs(coda_rms - float(mdl.rho)) / max(float(mdl.rho), 1e-12)

        # First-step core output-projection grad L1 vs C24's corresponding middle 4 blocks (r_pre=2)
        c24.train()
        mdl.train()
        set_model_wy_mode(c24, "wy_train")
        set_model_wy_mode(mdl, "wy_train")
        a, b = core_slice(int(cfg12["n_layers"]))
        loss_c, _, _ = lm_loss(c24(x_grad), y_grad)
        loss_l, _, _ = lm_loss(mdl(x_grad, r_pre=2), y_grad)
        c_params = [(n, p) for blk in c24.blocks[a:b] for n, p in blk.named_parameters() if n.endswith(C.C_CORE_OUT_SUFFIXES)]
        l_params = [(n, p) for blk in mdl.core.blocks for n, p in blk.named_parameters() if n.endswith(C.C_CORE_OUT_SUFFIXES)]
        g_c = torch.autograd.grad(loss_c, [p for _, p in c_params])
        g_l = torch.autograd.grad(loss_l, [p for _, p in l_params])
        tot_c = sum(float(g.abs().sum().item()) for g in g_c)
        tot_l = sum(float(g.abs().sum().item()) for g in g_l)
        grad_ratio = tot_l / max(tot_c, 1e-30)
        per_sfx: Dict[str, float] = {}
        for sfx in C.C_CORE_OUT_SUFFIXES:
            sc = sum(float(g.abs().sum().item()) for (n, _), g in zip(c_params, g_c) if n.endswith(sfx))
            sl = sum(float(g.abs().sum().item()) for (n, _), g in zip(l_params, g_l) if n.endswith(sfx))
            if sc > 0:
                per_sfx[sfx] = round(sl / sc, 4)

        alive_ok = bool(0.60 < pass_step_ratio < 1.10 and dlog_8_4 > 1e-3)
        bf16_ok = all(v["all_finite"] for v in bf16_stats.values())
        grad_ok = bool(grad_ratio >= 0.30)
        coda_ok = bool(rho_rel_err < 1e-4)
        ok = bool(alive_ok and bf16_ok and grad_ok and coda_ok)
        print(
            f"  [0c-3 {name:9s} γ={pick_g}] ratio={pass_step_ratio:.4f} | Δlg(8,4)={dlog_8_4:.4f} | "
            f"bf16={bf16_ok} | grad_L1/C24={grad_ratio:.3f} (bar>=0.30) | coda_rms={coda_rms:.5f}==rho({mdl.rho:.5f}) | PASS={ok}",
            flush=True,
        )
        return {
            "gamma": pick_g,
            "pass_step_ratio": round(float(pass_step_ratio), 4),
            "pass_steps": [round(float(s), 5) for s in steps_t],
            "max_abs_logits_R8_minus_R4": round(float(dlog_8_4), 6),
            "bf16_deep_pass_stats": bf16_stats,
            "core_out_grad_l1_ratio_vs_c24": round(float(grad_ratio), 4),
            "core_out_grad_l1_ratio_by_suffix": per_sfx,
            "coda_input_rms": round(coda_rms, 6),
            "rho": round(float(mdl.rho), 6),
            "coda_rho_rel_err": float(rho_rel_err),
            "alive_ok": alive_ok,
            "bf16_ok": bf16_ok,
            "grad_ok": grad_ok,
            "coda_ok": coda_ok,
            "pass": ok,
        }

    res_lp = _check_lm_arm(lp, "L-param", pick_lp)
    res_lc = _check_lm_arm(lc, "L-compute", pick_lc)
    del c24, lp, lc

    # Tiny S_3 A2 step-0 check
    s3_b, s3_l = build_hardened_c_s3_twins(seed=42, vocab=16, smoke_test=smoke_test, init_gamma=pick_s3, device=device)
    set_model_wy_mode(s3_b, "wy_ieee" if device.type == "cuda" else "seq")
    set_model_wy_mode(s3_l, "wy_ieee" if device.type == "cuda" else "seq")
    s3_x, s3_y = sample_distractor_s3_batch(16 if smoke_test else 32, 16 if smoke_test else 32, np.random.default_rng(78000), 0.5)
    s3_x, s3_y = s3_x.to(device), s3_y.to(device)
    s3_l.eval()
    with torch.no_grad():
        tr_s3 = diagnostics.pass_trace(s3_l, s3_x, 8)
        st_s3 = [t["step"] for t in tr_s3]
        ratio_s3 = (st_s3[-1] / st_s3[1]) ** (1.0 / (len(st_s3) - 2))
        dlog_s3 = float((s3_l(s3_x, R=8) - s3_l(s3_x, R=4)).abs().max().item())
        with amp_ctx():
            fin_s3 = bool(torch.isfinite(s3_l(s3_x, R=8)).all().item() and torch.isfinite(s3_l(s3_x, R=16)).all().item())
    s3_b.train(); s3_l.train()
    lb, _, _ = lm_loss(s3_b(s3_x)[:, :, :6], s3_y)
    ll, _, _ = lm_loss(s3_l(s3_x, r_pre=2)[:, :, :6], s3_y)
    pb = [p for blk in s3_b.blocks for n, p in blk.named_parameters() if n.endswith(C.C_CORE_OUT_SUFFIXES)]
    pl = [p for blk in s3_l.core.blocks for n, p in blk.named_parameters() if n.endswith(C.C_CORE_OUT_SUFFIXES)]
    s3_grad_ratio = sum(float(g.abs().sum().item()) for g in torch.autograd.grad(ll, pl)) / max(
        sum(float(g.abs().sum().item()) for g in torch.autograd.grad(lb, pb)), 1e-30
    )
    s3_ok = bool(0.60 < ratio_s3 < 1.10 and dlog_s3 > 1e-3 and fin_s3 and s3_grad_ratio >= 0.30)
    print(
        f"  [0c-3 Tiny-S3   γ={pick_s3}] ratio={ratio_s3:.4f} | Δlg(8,4)={dlog_s3:.4f} | "
        f"bf16={fin_s3} | grad_L1/plain={s3_grad_ratio:.3f} (bar>=0.30) | PASS={s3_ok}",
        flush=True,
    )
    del s3_b, s3_l
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    res_s3 = {
        "gamma": pick_s3,
        "pass_step_ratio": round(float(ratio_s3), 4),
        "max_abs_logits_R8_minus_R4": round(float(dlog_s3), 6),
        "bf16_R8_R16_finite": fin_s3,
        "core_out_grad_l1_ratio_vs_plain": round(float(s3_grad_ratio), 4),
        "pass": s3_ok,
    }
    return {
        "l12_l_param": res_lp,
        "l12_l_compute": res_lc,
        "tiny_s3_a2": res_s3,
        "pass": bool(res_lp["pass"] and res_lc["pass"] and res_s3["pass"]),
    }


# =============================================================================
# Check 0c-4: Per-Block Residual Growth ||x_out - x_in|| on C24-L12 (Opus Flag #1)
# =============================================================================

def run_check0c_4_residual_growth(device: torch.device, calib_x: torch.Tensor, smoke_test: bool) -> Dict[str, Any]:
    print("\n=== [Stage 0c — Check 4/6] Per-Block Residual Growth on C24-L12 (Opus Flag #1) ===", flush=True)
    cfg12 = dict(HARDENED_C24_SHAPES["L12"])
    if smoke_test and device.type == "cpu":
        cfg12.update(n_layers=6, d_model=96, n_heads=4, d_k=16, d_v=24, d_ff_d=128, d_ff_w=160, win_qh=4, win_kvh=2, win_d_hd=16, base_d_model=96)
    V_cal = 256 if (smoke_test and device.type == "cpu") else 8192
    idx_lm = (calib_x % V_cal).to(device)

    c24 = build_hardened_c_arm("L12", "c24", seed=41, vocab=V_cal, cfg_override=cfg12, device=device).eval()
    set_model_wy_mode(c24, "wy_ieee")
    rows: List[Dict[str, Any]] = []
    with torch.no_grad():
        x = c24.embed(idx_lm)
        embed_rms = float(x.float().pow(2).mean().sqrt().item())
        for i, blk in enumerate(c24.blocks):
            xin = x
            m, _ = blk.mixer(blk.norm1(xin), None)
            x1 = xin + m
            f = blk.ffn(blk.norm2(x1))
            xout = x1 + f
            dx = xout - xin
            r = lambda t: round(float(t.float().pow(2).mean().sqrt().item()), 6)
            row: Dict[str, Any] = {
                "block": f"B{i:02d}",
                "kind": blk.kind,
                "rms_x_in": r(xin),
                "rms_mixer": r(m),
                "rms_ffn": r(f),
                "rms_dx": r(dx),
                "rms_x_out": r(xout),
            }
            if isinstance(blk.mixer, HardenedFlatWindow):
                h1 = blk.norm1(xin)
                sh = blk.mixer.short_conv(F.pad(h1.transpose(1, 2), (2, 0))).transpose(1, 2)
                row["rms_alpha_short_conv"] = r(blk.mixer.alpha_short * sh)
            rows.append(row)
            print(
                f"  {row['block']} ({row['kind']}): x_in={row['rms_x_in']:.5f} | m={row['rms_mixer']:.5f} | "
                f"f={row['rms_ffn']:.5f} | dx={row['rms_dx']:.5f} | x_out={row['rms_x_out']:.5f}"
                + (f" | short_conv={row['rms_alpha_short_conv']:.5f}" if "rms_alpha_short_conv" in row else ""),
                flush=True,
            )
            x = xout
    del c24
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {"seed": 41, "window_cap": float(C.WINDOW_CAP), "embed_rms": round(embed_rms, 6), "blocks": rows, "pass": True}


# =============================================================================
# Check 0c-5: Check 4 8-Seed A2 Confirmation (42..49) + Tiny-Twin S_3 Re-Pilot (42..45)
# =============================================================================

def _train_one_s3_seed(
    seed: int,
    is_loop: bool,
    init_gamma: float,
    steps: int,
    tr_x_all: torch.Tensor,
    tr_y_all: torch.Tensor,
    ev_sets: Dict[int, Tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
    amp_ctx,
    scaler,
    smoke_test: bool,
    lr_mult: float = 1.4142,
) -> Dict[str, Any]:
    t0 = time.time()
    L_tr = int(tr_x_all.shape[2])
    eval_Ls = sorted(ev_sets.keys())

    base, loop = build_hardened_c_s3_twins(
        seed=seed, vocab=16, smoke_test=smoke_test, init_gamma=init_gamma, device=device
    )
    mdl = loop if is_loop else base
    set_model_wy_mode(mdl, "wy_train" if (device.type == "cuda" and L_tr >= 32) else "seq")
    set_model_track_stats(mdl, False)
    opt = HardenedCNameRoutedOptimizer(
        mdl, c24_n_layers=4, base_lr=0.004, muon_lr=0.028, lr_mult=lr_mult, wd=0.05
    )
    sampler = DepthSampler(depth_seed(seed)) if is_loop else None
    clips = ClipCounter(1.0)

    mdl.train()
    last_ce = 0.0
    nonfinite = False
    for step in range(steps):
        opt.set_lr_factor(wsd_lr_factor(step, steps, warmup_frac=0.06, quench_start=0.75, min_ratio=0.05))
        opt.zero_grad(set_to_none=True)
        with amp_ctx():
            if is_loop:
                r_pre = sampler.draw()
                logits = mdl(tr_x_all[step], r_pre=r_pre)[:, :, :6]
            else:
                logits = mdl(tr_x_all[step])[:, :, :6]
            loss, ce, _ = lm_loss(logits, tr_y_all[step], z_coef=C.Z_LOSS)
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

    mdl.eval()
    set_model_wy_mode(mdl, "wy_ieee" if device.type == "cuda" else "seq")
    set_model_track_stats(mdl, True)
    strict_exp_eigs = 0
    row: Dict[str, Any] = {
        "seed": int(seed),
        "arm": "loop" if is_loop else "plain",
        "init_gamma": float(init_gamma) if is_loop else None,
        "steps": int(steps),
        "non_embed_params": int(non_embedding_params(mdl)),
        "wall_s": round(time.time() - t0, 2),
        "final_ce": round(last_ce, 4),
        "nonfinite": bool(nonfinite),
        "clip_fraction": round(float(clips.fraction), 4),
    }

    with torch.no_grad():
        if is_loop:
            by_R: Dict[str, Dict[str, float]] = {}
            for R_ev in C.TINY_R_EVAL:
                r_acc: Dict[str, float] = {}
                for L_ev in eval_Ls:
                    xe, ye = ev_sets[L_ev]
                    with amp_ctx():
                        pr = mdl(xe, R=R_ev)[:, :, :6].argmax(-1)
                    r_acc[f"L{L_ev}"] = round(100.0 * float((pr == ye).float().mean().item()), 2)
                    for m in mdl.modules():
                        st = getattr(m, "last_stats", None)
                        if st and "expansive_eig_count" in st:
                            strict_exp_eigs += int(st["expansive_eig_count"])
                by_R[f"R{R_ev}"] = r_acc
            row["by_R"] = by_R
            for L_ev in eval_Ls:
                row[f"L{L_ev}"] = by_R[f"R{C.TINY_R_GATE}"][f"L{L_ev}"]
            row["learned_scalars"] = diagnostics.loop_scalars(mdl)
            row["bridge_deviation"] = [round(v, 4) for v in diagnostics.bridge_deviation(mdl)]
        else:
            for L_ev in eval_Ls:
                xe, ye = ev_sets[L_ev]
                with amp_ctx():
                    pr = mdl(xe)[:, :, :6].argmax(-1)
                row[f"L{L_ev}"] = round(100.0 * float((pr == ye).float().mean().item()), 2)
                for m in mdl.modules():
                    st = getattr(m, "last_stats", None)
                    if st and "expansive_eig_count" in st:
                        strict_exp_eigs += int(st["expansive_eig_count"])

    row["strict_expansive_eigs"] = int(strict_exp_eigs)
    del mdl, base, loop, opt
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return row


def run_check0c_5_s3_confirm_and_repilot(
    device: torch.device,
    amp_ctx,
    scaler,
    gamma_s3: float,
    out_dir: str,
    mirror_dir: str,
    smoke_test: bool,
) -> Dict[str, Any]:
    print("\n=== [Stage 0c — Check 5/6] Check 4 8-Seed A2 Confirmation (42..49) + v1.2 S_3 Re-Pilot (42..45) ===", flush=True)
    steps = 12 if smoke_test else C.TINY_S3_STEPS  # 2,400 frozen
    B_s3 = 16 if smoke_test else 32
    L_tr = 16 if smoke_test else 32
    eval_Ls = (16, 64, 128) if smoke_test else (32, 128, 256, 512, 1024, 2048)
    plain_seeds = [42, 43] if smoke_test else list(C.S3_PILOT_SEEDS)  # 42..49
    loop_seeds = [42, 43] if smoke_test else [42, 43, 44, 45]         # pilot seeds ONLY (NOT G4 50..57!)

    rng_fx = np.random.default_rng(78000)
    tr_x_all, tr_y_all = sample_distractor_s3_batch(steps * B_s3, L_tr, rng_fx, 0.5)
    tr_x_all = tr_x_all.view(steps, B_s3, L_tr).to(device)
    tr_y_all = tr_y_all.view(steps, B_s3, L_tr).to(device)
    ev_sets = {
        L: tuple(t.to(device) for t in sample_distractor_s3_batch(16 if smoke_test else 64, L, np.random.default_rng(79000 + L), 0.5))
        for L in eval_Ls
    }

    prog_path = os.path.join(out_dir, "stage0c_s3_progress.json")
    prog: Dict[str, Any] = {"plain_a2": {}, "loop_v12": {}}
    if os.path.isfile(prog_path) and not smoke_test:
        try:
            loaded = json.load(open(prog_path))
            if loaded.get("gamma_s3") == float(gamma_s3) and loaded.get("steps") == int(steps):
                prog = loaded
        except Exception:
            pass
    prog["gamma_s3"] = float(gamma_s3)
    prog["steps"] = int(steps)

    # Part 5A: 8-seed A2 plain confirmation (seeds 42..49)
    for sd in plain_seeds:
        k = str(sd)
        if k in prog["plain_a2"] and not smoke_test:
            r = prog["plain_a2"][k]
            print(f"  [5A A2-plain s{sd}] RESUMED | L{eval_Ls[0]}={r[f'L{eval_Ls[0]}']:.1f}% | L128={r['L128']:.1f}% | L{eval_Ls[-1]}={r[f'L{eval_Ls[-1]}']:.1f}%", flush=True)
            continue
        r = _train_one_s3_seed(sd, False, gamma_s3, steps, tr_x_all, tr_y_all, ev_sets, device, amp_ctx, scaler, smoke_test)
        prog["plain_a2"][k] = r
        print(
            f"  [5A A2-plain s{sd}] ({r['wall_s']:4.1f}s) | ce={r['final_ce']:.4f} | "
            f"L{eval_Ls[0]}={r[f'L{eval_Ls[0]}']:5.1f}% | L128={r['L128']:5.1f}% | L{eval_Ls[-1]}={r[f'L{eval_Ls[-1]}']:5.1f}% | "
            f"clip={r['clip_fraction']:.3f} | exp(< -1)={r['strict_expansive_eigs']}",
            flush=True,
        )
        _atomic_write_json(prog_path, _sanitize_json_obj(prog))
        if mirror_dir:
            _mirror_file(prog_path, mirror_dir)

    # Part 5B: 4-seed v1.2 loop twin re-pilot (pilot seeds 42..45, NOT G4 50..57!)
    for sd in loop_seeds:
        k = str(sd)
        if k in prog["loop_v12"] and not smoke_test:
            r = prog["loop_v12"][k]
            print(f"  [5B v1.2-loop s{sd}] RESUMED | R4 L{eval_Ls[0]}={r['by_R']['R4'][f'L{eval_Ls[0]}']:.1f}% | R8 L{eval_Ls[0]}={r['by_R']['R8'][f'L{eval_Ls[0]}']:.1f}% | R8 L128={r['L128']:.1f}%", flush=True)
            continue
        r = _train_one_s3_seed(sd, True, gamma_s3, steps, tr_x_all, tr_y_all, ev_sets, device, amp_ctx, scaler, smoke_test)
        prog["loop_v12"][k] = r
        l_id = f"L{eval_Ls[0]}"
        l_max = f"L{eval_Ls[-1]}"
        print(
            f"  [5B v1.2-loop s{sd} γ={gamma_s3}] ({r['wall_s']:4.1f}s) | ce={r['final_ce']:.4f} | "
            f"R4:{l_id}={r['by_R']['R4'][l_id]:5.1f}%,L128={r['by_R']['R4']['L128']:5.1f}% | "
            f"R8:{l_id}={r['by_R']['R8'][l_id]:5.1f}%,L128={r['by_R']['R8']['L128']:5.1f}%,{l_max}={r['by_R']['R8'][l_max]:5.1f}% | "
            f"R12:L128={r['by_R']['R12']['L128']:5.1f}% | clip={r['clip_fraction']:.3f} | exp={r['strict_expansive_eigs']}",
            flush=True,
        )
        _atomic_write_json(prog_path, _sanitize_json_obj(prog))
        if mirror_dir:
            _mirror_file(prog_path, mirror_dir)

    plain_runs = [prog["plain_a2"][str(s)] for s in plain_seeds]
    loop_runs = [prog["loop_v12"][str(s)] for s in loop_seeds]
    l_id_key = f"L{eval_Ls[0]}"
    l_max_key = f"L{eval_Ls[-1]}"

    def _stats(runs: List[Dict[str, Any]], key: str) -> Dict[str, Any]:
        vs = [r[key] for r in runs]
        se = float(np.std(vs, ddof=1) / math.sqrt(len(vs))) if len(vs) >= 2 else 0.0
        return {"mean": round(float(np.mean(vs)), 2), "se": round(se, 2), "median": round(float(np.median(vs)), 2), "min": round(float(min(vs)), 2), "max": round(float(max(vs)), 2)}

    a2_l128 = _stats(plain_runs, "L128")
    a2_lmax = _stats(plain_runs, l_max_key)
    a2_lid = _stats(plain_runs, l_id_key)
    a2_exp = sum(int(r["strict_expansive_eigs"]) for r in plain_runs)
    if a2_l128["mean"] >= 90.0:
        check4_status = "PASS"
    elif a2_l128["mean"] >= 75.0:
        check4_status = "PASS_WITH_NOTE"
    else:
        check4_status = "STOP_BELOW_75"

    loop_by_R_summary: Dict[str, Any] = {}
    for R_ev in C.TINY_R_EVAL:
        rk = f"R{R_ev}"
        loop_by_R_summary[rk] = {}
        for L_ev in (eval_Ls[0], 128, eval_Ls[-1]):
            lk = f"L{L_ev}"
            vs = [r["by_R"][rk][lk] for r in loop_runs]
            loop_by_R_summary[rk][lk] = {
                "mean": round(float(np.mean(vs)), 2),
                "median": round(float(np.median(vs)), 2),
                "ge50": sum(1 for v in vs if v >= 50.0),
                "ge90": sum(1 for v in vs if v >= 90.0),
            }

    loop_ge50_r8 = loop_by_R_summary[f"R{C.TINY_R_GATE}"][l_id_key]["ge50"]
    loop_ge50_r4 = loop_by_R_summary["R4"][l_id_key]["ge50"]
    loop_exp = sum(int(r["strict_expansive_eigs"]) for r in loop_runs)
    loop_nonfin = any(r["nonfinite"] for r in loop_runs)
    plain_nonfin = any(r["nonfinite"] for r in plain_runs)
    req_seeds_pass = 1 if smoke_test else 3
    repilot_pass = bool(not loop_nonfin and loop_exp == 0 and (smoke_test or (loop_ge50_r8 >= req_seeds_pass and loop_ge50_r4 >= req_seeds_pass)))
    check4_pass = bool(not plain_nonfin and a2_exp == 0 and (smoke_test or a2_l128["mean"] >= 75.0))

    print(
        f"  [0c-5 SUMMARY] Check 4 A2 8-seed: L128={a2_l128['mean']}±{a2_l128['se']}% ({check4_status}), Lmax={a2_lmax['mean']}%, exp={a2_exp} | "
        f"Re-pilot v1.2 loop (γ={gamma_s3}): R4 {l_id_key}={loop_by_R_summary['R4'][l_id_key]['mean']}% ({loop_ge50_r4}/{len(loop_runs)}>=50%), "
        f"R8 {l_id_key}={loop_by_R_summary['R8'][l_id_key]['mean']}% ({loop_ge50_r8}/{len(loop_runs)}>=50%), "
        f"R8 L128={loop_by_R_summary['R8']['L128']['mean']}%, R8 {l_max_key}={loop_by_R_summary['R8'][l_max_key]['mean']}% | "
        f"PASS={check4_pass and repilot_pass}",
        flush=True,
    )
    return {
        "steps": int(steps),
        "gamma_s3": float(gamma_s3),
        "eval_Ls": list(eval_Ls),
        "part5a_check4_a2_8seed": {
            "seeds": plain_seeds,
            "status": check4_status,
            "L_id": a2_lid,
            "L128": a2_l128,
            "Lmax": a2_lmax,
            "L128_ge90": sum(1 for r in plain_runs if r["L128"] >= 90.0),
            "total_strict_expansive_eigs": a2_exp,
            "any_nonfinite": plain_nonfin,
            "mean_clip_fraction": round(float(np.mean([r["clip_fraction"] for r in plain_runs])), 4),
            "runs": plain_runs,
            "pass": check4_pass,
        },
        "part5b_v12_loop_repilot": {
            "seeds": loop_seeds,
            "note": "Pilot seeds 42..45 ONLY; G4 uses fresh seeds 50..57 (config.TINY_SEEDS).",
            "by_R_summary": loop_by_R_summary,
            "r4_lid_ge50_count": loop_ge50_r4,
            "r8_lid_ge50_count": loop_ge50_r8,
            "total_strict_expansive_eigs": loop_exp,
            "any_nonfinite": loop_nonfin,
            "mean_clip_fraction": round(float(np.mean([r["clip_fraction"] for r in loop_runs])), 4),
            "runs": loop_runs,
            "pass": repilot_pass,
        },
        "pass": bool(check4_pass and repilot_pass),
    }


# =============================================================================
# Check 0c-6: v1.2 Throughput & c24_long_steps Re-Measurement (L12)
# =============================================================================

def run_check0c_6_throughput(
    device: torch.device,
    amp_ctx,
    scaler,
    picks: Dict[str, Any],
    smoke_test: bool,
    c24_steps: int = 20000,
) -> Dict[str, Any]:
    print("\n=== [Stage 0c — Check 6/6] v1.2 Throughput & c24_long_steps Calibration (L12) ===", flush=True)
    cfg = dict(HARDENED_C24_SHAPES["L12"])
    if smoke_test and device.type == "cpu":
        cfg.update(n_layers=6, d_model=96, n_heads=4, d_k=16, d_v=24, d_ff_d=128, d_ff_w=160, win_qh=4, win_kvh=2, win_d_hd=16, base_d_model=96)
    V = 256 if (smoke_test and device.type == "cpu") else 8192
    mb = 1 if smoke_test else (4 if device.type == "cuda" else 1)
    accum = 1 if smoke_test else (4 if device.type == "cuda" else 1)
    T = 64 if (smoke_test and device.type == "cpu") else (256 if smoke_test else 1024)
    n_warm = 1 if smoke_test else 3
    n_meas = 3 if smoke_test else 12

    xb = torch.randint(0, V, (mb, T), device=device)
    yb = torch.randint(0, V, (mb, T), device=device)
    arm_gamma = {
        "c24": C.INIT_GAMMA,
        "l_param": float(picks["l12_l_param"]["pick"]),
        "l_compute": float(picks["l12_l_compute"]["pick"]),
    }

    arm_tok_s: Dict[str, float] = {}
    for arm in ("c24", "l_param", "l_compute"):
        mdl = build_hardened_c_arm(
            "L12", arm, seed=43, vocab=V, cfg_override=cfg, calib_idx=xb, init_gamma=arm_gamma[arm], device=device
        )
        set_model_wy_mode(mdl, "wy_train")
        set_model_track_stats(mdl, False)
        opt = HardenedCNameRoutedOptimizer(mdl, c24_n_layers=cfg["n_layers"])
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
                    loss, _, _ = lm_loss(lg, yb)
                    loss = loss / float(accum)
                scaler.scale(loss).backward()
            _clip_grad_norm(mdl.parameters(), 1.0, device)
            opt.step(scaler)
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt = max(1e-6, time.perf_counter() - t0)
        toks = float(n_meas * mb * accum * T)
        arm_tok_s[arm] = round(toks / dt, 1)
        del mdl, opt
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    ratio_lp = arm_tok_s["c24"] / max(1e-6, arm_tok_s["l_param"])
    ratio_lc = arm_tok_s["c24"] / max(1e-6, arm_tok_s["l_compute"])
    rows = arm_table.arm_rows()
    plan_lp = next(r["train"] for r in rows if r["shape"] == "L12" and r["arm"] == "L-param")
    plan_lc = next(r["train"] for r in rows if r["shape"] == "L12" and r["arm"] == "L-compute")
    drift_lp = abs(ratio_lp - plan_lp) / plan_lp
    c24_long_steps = round(int(c24_steps) * ratio_lp)
    res = {
        "micro_batch": mb,
        "grad_accum": accum,
        "seq_len": T,
        "tok_s": arm_tok_s,
        "measured_train_ratio": round(ratio_lp, 4),
        "measured_l_compute_ratio": round(ratio_lc, 4),
        "plan_table_train_ratio": round(plan_lp, 4),
        "plan_table_l_compute_ratio": round(plan_lc, 4),
        "rel_drift_vs_plan_table": round(drift_lp, 4),
        "update_arm_table_flag": bool(drift_lp > C.THROUGHPUT_TOL),
        "c24_steps_ref": int(c24_steps),
        "recommended_c24_long_steps": int(c24_long_steps),
        "pass": True,
    }
    print(
        f"  [0c-6] tok/s={arm_tok_s} | measured_train_ratio={ratio_lp:.4f} (plan={plan_lp:.4f}) | "
        f"c24_long_steps={c24_long_steps}",
        flush=True,
    )
    return res


# =============================================================================
# Main
# =============================================================================

def main() -> None:
    ap = argparse.ArgumentParser(description="C-Loop Stage 0c — v1.2.1 Real-C Verification & S_3 Re-Pilot")
    ap.add_argument("--out-dir", default=os.path.join(_CLOUD_DIR, "results", "cloop_stage0c"))
    ap.add_argument("--mirror-dir", default="")
    ap.add_argument("--data-dir", default="")
    ap.add_argument("--c24-steps", type=int, default=20000)
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    if args.mirror_dir:
        os.makedirs(args.mirror_dir, exist_ok=True)

    t_start = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        configure_vm_max_power()
    amp_ctx, scaler, use_fp16, is_sm80_plus = get_amp_ctx_and_scaler(device)
    amp_name = "bf16" if is_sm80_plus else ("fp16" if use_fp16 else "fp32")
    print(
        f"=== C-Loop Stage 0c (cloop v1.2.1) on {device} (amp={amp_name}, triton={_HAS_TRITON}, smoke={args.smoke_test}) ===",
        flush=True,
    )

    search_dirs = [
        d for d in (
            args.data_dir,
            args.mirror_dir,
            os.path.dirname(args.mirror_dir) if args.mirror_dir else "",
            "/content/drive/MyDrive/Spinor-LLG-Lab",
            "/content",
        ) if d
    ]
    calib_x, calib_y, calib_src = load_real_calibration_batch(41, device, search_dirs, args.smoke_test)
    print(f"  [Calib] source={calib_src} | shape={list(calib_x.shape)} ({calib_x.numel()} tokens)", flush=True)

    c1 = run_check0c_1_real_c_battery(device, args.smoke_test)
    c2 = run_check0c_2_choose_gamma(device, calib_x, calib_src, args.smoke_test)
    c3 = run_check0c_3_step0_checks(device, amp_ctx, calib_x, calib_y, c2, args.smoke_test)
    c4 = run_check0c_4_residual_growth(device, calib_x, args.smoke_test)
    c5 = run_check0c_5_s3_confirm_and_repilot(
        device, amp_ctx, scaler, float(c2["tiny_s3_a2"]["pick"]), args.out_dir, args.mirror_dir, args.smoke_test
    )
    c6 = run_check0c_6_throughput(device, amp_ctx, scaler, c2, args.smoke_test, c24_steps=args.c24_steps)

    checks = {
        "check0c_1_real_c_battery": c1,
        "check0c_2_choose_gamma": c2,
        "check0c_3_step0_checks": c3,
        "check0c_4_residual_growth": c4,
        "check0c_5_s3_confirm_and_repilot": c5,
        "check0c_6_throughput": c6,
    }
    failed = [k for k, v in checks.items() if not v.get("pass", False)]
    verdict = "GO_FOR_STAGE_1" if not failed else f"HOLD_FIX_REQUIRED ({', '.join(failed)})"
    wall_s = round(time.time() - t_start, 2)

    report = _sanitize_json_obj({
        "experiment": "cloop_stage0c_v12_verification",
        "cloop_kit_version": "v1.2.1",
        "smoke_test": bool(args.smoke_test),
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "amp_mode": amp_name,
        "wall_s": wall_s,
        "verdict": verdict,
        "failed_checks": failed,
        "check3_stage0b_accepted_note": "Elementwise 2*tanh(x/2) failed Check 3 zero-shot bar (+0.00725 vs <=0.003) and is formally recorded as failed-and-accepted per Opus v1.2 Decision 1 because all Stage 1-3 arms retrain from scratch with WINDOW_CAP=2.0.",
        "checks": checks,
    })

    out_json = os.path.join(args.out_dir, "cloop_stage0c_report.json")
    _atomic_write_json(out_json, report)

    receipt = make_receipt_v2(
        sprint="step1_5d_cloop_stage0c",
        experiment="cloop_stage0c_v12_verification",
        env="colab_gpu" if device.type == "cuda" else "cloud_cpu_smoke",
        model="HardenedC_FlatGDN_DP2_CLoop_v12_L12_24M",
        seed=41,
        params_neural=int(c1["shapes"]["L12"]["c24_non_embed"]),
        train_seq_len=int(c6["seq_len"]),
        K_train=int(C.R_EVAL),
        steps=int(c5["steps"]),
        wall_clock_s=wall_s,
        tokens_per_sec_train=float(c6["tok_s"]["l_param"]),
        peak_vram_mb=float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)) if device.type == "cuda" else 0.0,
        metrics={
            "verdict": verdict,
            "gamma_l12_l_param": c2["l12_l_param"]["pick"],
            "gamma_l12_l_compute": c2["l12_l_compute"]["pick"],
            "gamma_tiny_s3": c2["tiny_s3_a2"]["pick"],
            "l_param_core_grad_l1_ratio": c3["l12_l_param"]["core_out_grad_l1_ratio_vs_c24"],
            "a2_8seed_s3_l128_mean": c5["part5a_check4_a2_8seed"]["L128"]["mean"],
            "v12_loop_repilot_r8_l32_mean": c5["part5b_v12_loop_repilot"]["by_R_summary"]["R8"][f"L{c5['eval_Ls'][0]}"]["mean"],
            "v12_loop_repilot_r8_l128_mean": c5["part5b_v12_loop_repilot"]["by_R_summary"]["R8"]["L128"]["mean"],
            "measured_train_ratio": c6["measured_train_ratio"],
            "recommended_c24_long_steps": c6["recommended_c24_long_steps"],
        },
        extra={
            "config_py_sha256": c1["config_py_sha256"],
            "failed_checks": failed,
            "report_path": out_json,
        },
    )
    ok_v2, errs_v2 = validate_receipt_v2(receipt)
    assert ok_v2, f"Schema v2.0 validation failed: {errs_v2}"
    out_v2 = os.path.join(args.out_dir, "cloop_stage0c_report.result_v2.json")
    _atomic_write_json(out_v2, receipt)

    if args.mirror_dir:
        _mirror_file(out_json, args.mirror_dir)
        _mirror_file(out_v2, args.mirror_dir)

    print(f"\n=== STAGE 0c COMPLETE ({wall_s:.1f}s) | VERDICT: {verdict} | Receipt v2 VALID={ok_v2} ===", flush=True)


if __name__ == "__main__":
    main()
