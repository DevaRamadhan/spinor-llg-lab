"""
Sprint 2 (Cloud Checkpoint) — Automated Zero-GPU Post-Hoc Auditor for Local PC's Sprint 2 Checkpoints.

Run this single command as soon as Local PC pushes Sprint 2 (Track 2A 2D PDEs & Track 2B 8x8 Othello):
    git pull --rebase origin main
    PYTHONPATH=. python cloud_lab/audit_gpu_sprint2.py

Behavior:
  - Scans `results/gpu/` for any Sprint 2 receipts (`track2a`, `track2b`) and `.pt` checkpoints.
  - If Local PC has not pushed Sprint 2 yet, exits cleanly (code 0) with a `PENDING` manifest.
  - Once Sprint 2 receipts/checkpoints are present:
      1. Validates every Sprint 2 GPU `result_v2.json` against `cloud_lab/receipt_v2.py`.
      2. Loads EVERY `.pt` checkpoint into its exact `gpu_lab/models_2d.py` architecture (`strict=True`).
      3. Runs Cloud's independent `measure_empirical_greens_2d` (central-difference linear impulse
         response against exact analytical G_Dir vs. G_Neum, edge/center & corner/center ratios,
         DST-I IR/UV energy %, and exact 8-element D_4 equivariance error) on all 16 checkpoints.
      4. Runs Cloud's independent D_4 irrep & stencil spectroscopy (`k=5` via `decompose_stencils_d4`,
         plus exact D_4 symmetry & `bc_mix` verification on `k=7, 15`).
      5. Runs Per-Module Activation Crest Factor (S_act) profiling (pinpointing whether unbounded
         SwiGLU `out_field` is the 4-bit activation bottleneck!) AND Causal `W4A16 / W16A4 / W4A4`
         quantization breakdown on Track 2A Poisson, Track 2A Wave2D, and Track 2B 8x8 Othello.
      6. Saves `cloud_lab/results/sprint2/gpu_sprint2_posthoc_audit.json` and updates
         `cloud_lab/results/sprint2/gpu_sprint2_audit_status.json` to `AUDITED`.
"""

from __future__ import annotations
import json
import math
import os
import sys
import time
from typing import Any, Callable, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_THIS_DIR, ".."))
for _p in (_THIS_DIR, _REPO_ROOT, os.path.join(_REPO_ROOT, "code")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from d4_greens_theory import D4_ELEMENTS, apply_d4_tensor, decompose_stencils_d4  # noqa: E402
from d4_spectroscopy_2d import measure_empirical_greens_2d  # noqa: E402
from receipt_v2 import evaluate_quantized_wXaX, validate_receipt_v2  # noqa: E402


def discover_sprint2_gpu_artifacts() -> Dict[str, List[str]]:
    gpu_res = os.path.join(_REPO_ROOT, "results", "gpu")
    receipts: List[str] = []
    ckpts: List[str] = []
    if not os.path.isdir(gpu_res):
        return {"receipts": [], "checkpoints": []}

    for root, _, files in os.walk(gpu_res):
        for fn in sorted(files):
            fp = os.path.join(root, fn)
            rel = os.path.relpath(fp, _REPO_ROOT).replace("\\", "/")
            low = rel.lower()
            if any(x in low for x in ("sprint0", "exp6a", "exp6b")):
                continue
            if fn.endswith(".result_v2.json"):
                receipts.append(fp)
            elif fn.endswith(".pt"):
                ckpts.append(fp)
    return {"receipts": receipts, "checkpoints": ckpts}


class BHWCWrapperForCloudAudit(nn.Module):
    """Thin adapter translating Cloud's [B, C, H, W] probe convention to Local PC's [B, H, W, C] models."""
    def __init__(self, model: nn.Module, task: str):
        super().__init__()
        self.model = model
        self.task = task

    def forward(self, x_bchw: torch.Tensor) -> torch.Tensor:
        x_bhwc = x_bchw.permute(0, 2, 3, 1).contiguous()
        out = self.model(x_bhwc)
        if self.task == "othello_8x8":
            B, _, H, W = x_bchw.shape
            return out["policy_logits"].reshape(B, 1, H, W)
        pred = out["pred"]  # [B, H, W, C_out]
        return pred.permute(0, 3, 1, 2).contiguous()


@torch.no_grad()
def profile_module_crest_factors(model: nn.Module, x_bhwc: torch.Tensor) -> Dict[str, Any]:
    """Measure per-Linear/Conv2d input activation crest factor S_act = max|x| / RMS(x)."""
    model.eval()
    stats: Dict[str, List[float]] = {}
    hooks = []

    def _make_hook(name: str):
        def _pre(mod, inputs):
            if not inputs or not torch.is_tensor(inputs[0]):
                return
            t = inputs[0].detach().float()
            rms = float(t.pow(2).mean().sqrt().clamp_min(1e-8).item())
            mx = float(t.abs().amax().item())
            stats.setdefault(name, []).append(mx / rms)
        return _pre

    for name, mod in model.named_modules():
        if isinstance(mod, (nn.Linear, nn.Conv2d)):
            hooks.append(mod.register_forward_pre_hook(_make_hook(name)))

    try:
        out = model(x_bhwc, return_state=True)
    finally:
        for h in hooks:
            h.remove()

    per_mod = {k: round(float(max(v)), 3) for k, v in stats.items()}
    top_mod = max(per_mod.items(), key=lambda kv: kv[1]) if per_mod else ("none", 0.0)
    st = out["state"].detach().float()
    state_s_act = round(float((st.abs().amax() / st.pow(2).mean().sqrt().clamp_min(1e-8)).item()), 4)
    return {
        "state_s_act": state_s_act,
        "peak_module": top_mod[0],
        "peak_module_s_act": top_mod[1],
        "out_field_s_act": per_mod.get("out_field", None),
        "in_fuse_s_act": per_mod.get("in_fuse", None),
        "j_proj_s_act": per_mod.get("spatial.j_proj", None),
        "per_module_s_act": per_mod,
    }


def _othello_legal_moves_py(me: int, opp: int) -> int:
    """Pure-Python 64-bit bitboard legal move generator matching gpu_lab/othello_engine.py."""
    full = 0xFFFFFFFFFFFFFFFF
    not_a = 0xFEFEFEFEFEFEFEFE
    not_h = 0x7F7F7F7F7F7F7F7F
    empty = (~(me | opp)) & full
    moves = 0
    # 8 directions: (shift, mask_before_shift, is_left)
    dirs = (
        (1, not_h, True),   # East
        (1, not_a, False),  # West
        (8, full, True),    # South
        (8, full, False),   # North
        (9, not_h, True),   # SE
        (9, not_a, False),  # NW
        (7, not_a, True),   # SW
        (7, not_h, False),  # NE
    )
    for sh, m, is_left in dirs:
        t = (((me & m) << sh) if is_left else ((me & m) >> sh)) & opp
        for _ in range(5):
            t |= ((((t & m) << sh) if is_left else ((t & m) >> sh)) & opp)
        moves |= ((((t & m) << sh) if is_left else ((t & m) >> sh)) & empty)
    return moves & full


def _othello_apply_move_py(me: int, opp: int, sq: int) -> Tuple[int, int]:
    """Apply move at square `sq` and return (next_me, next_opp) from the NEXT side-to-move's view."""
    full = 0xFFFFFFFFFFFFFFFF
    not_a = 0xFEFEFEFEFEFEFEFE
    not_h = 0x7F7F7F7F7F7F7F7F
    bit = 1 << sq
    flips = 0
    dirs = (
        (1, not_h, True), (1, not_a, False),
        (8, full, True),  (8, full, False),
        (9, not_h, True), (9, not_a, False),
        (7, not_a, True), (7, not_h, False),
    )
    for sh, m, is_left in dirs:
        cur = (((bit & m) << sh) if is_left else ((bit & m) >> sh)) & opp
        ray = 0
        while cur:
            ray |= cur
            nxt = (((cur & m) << sh) if is_left else ((cur & m) >> sh)) & full
            if nxt & me:
                flips |= ray
                break
            cur = nxt & opp
    new_me = (me | bit | flips) & full
    new_opp = (opp & ~flips) & full
    return new_opp, new_me


@torch.no_grad()
def generate_midgame_othello_boards(n_boards: int = 256, seed: int = 2026) -> Tuple[torch.Tensor, torch.Tensor]:
    """Generate deterministic legal midgame 8x8 Othello boards [N, 8, 8, 4] and legal masks [N, 64]."""
    rng = np.random.default_rng(seed)
    planes_list = []
    masks_list = []
    while len(planes_list) < n_boards:
        me = (1 << 28) | (1 << 35)
        opp = (1 << 27) | (1 << 36)
        target_plies = int(rng.integers(10, 42))
        ok = True
        for _ in range(target_plies):
            mv = _othello_legal_moves_py(me, opp)
            if mv == 0:
                me, opp = opp, me
                mv = _othello_legal_moves_py(me, opp)
                if mv == 0:
                    ok = False
                    break
            legals = [sq for sq in range(64) if (mv >> sq) & 1]
            sq = legals[int(rng.integers(0, len(legals)))]
            me, opp = _othello_apply_move_py(me, opp, sq)
        if not ok:
            continue
        mv = _othello_legal_moves_py(me, opp)
        if mv == 0:
            continue
        emp = (~(me | opp)) & 0xFFFFFFFFFFFFFFFF
        board = np.zeros((64, 4), dtype=np.float32)
        mask = np.zeros(64, dtype=np.bool_)
        for sq in range(64):
            board[sq, 0] = 1.0 if ((me >> sq) & 1) else 0.0
            board[sq, 1] = 1.0 if ((opp >> sq) & 1) else 0.0
            board[sq, 2] = 1.0 if ((mv >> sq) & 1) else 0.0
            board[sq, 3] = 1.0 if ((emp >> sq) & 1) else 0.0
            mask[sq] = bool((mv >> sq) & 1)
        planes_list.append(board.reshape(8, 8, 4))
        masks_list.append(mask)

    return torch.from_numpy(np.stack(planes_list, axis=0)), torch.from_numpy(np.stack(masks_list, axis=0))


@torch.no_grad()
def audit_othello_d4_equivariance_real_boards(model: nn.Module, x_boards: torch.Tensor) -> float:
    """Exact 8-element D_4 equivariance error of policy_logits on real 8x8 Othello boards."""
    model.eval()
    xb = x_boards[:16]  # [B, 8, 8, 4]
    xb_bchw = xb.permute(0, 3, 1, 2).contiguous()
    y_base = model(xb)["policy_logits"].float().reshape(-1, 1, 8, 8)
    y_rms = float(y_base.pow(2).mean().sqrt().clamp_min(1e-8).item())
    max_rel = 0.0
    for g in D4_ELEMENTS:
        xg = apply_d4_tensor(xb_bchw, g).permute(0, 2, 3, 1).contiguous()
        yg = model(xg)["policy_logits"].float().reshape(-1, 1, 8, 8)
        y_rot = apply_d4_tensor(y_base, g)
        rel = float((yg - y_rot).pow(2).mean().sqrt().item() / y_rms)
        max_rel = max(max_rel, rel)
    return round(max_rel, 6)


def audit_d4_kernels_from_model(model: nn.Module) -> Dict[str, Any]:
    """Extract effective kernels from Local PC's D4SymmetricConv2d modules & run Cloud D_4 verification."""
    from gpu_lab.models_2d import D4SymmetricConv2d

    out: Dict[str, Any] = {}
    for name, mod in model.named_modules():
        if not isinstance(mod, D4SymmetricConv2d):
            continue
        w = mod.effective_kernel().detach().float().cpu()  # [C_out, C_in//g, k, k]
        k = int(w.shape[-1])
        # Verify exact D_4 invariance of every materialized kernel
        w_n = float(w.pow(2).mean().sqrt().clamp_min(1e-12).item())
        max_sym_err = 0.0
        for g in D4_ELEMENTS:
            wg = apply_d4_tensor(w, g)
            max_sym_err = max(max_sym_err, float((wg - w).pow(2).mean().sqrt().item() / w_n))

        entry: Dict[str, Any] = {
            "kernel_size": k,
            "n_channels": int(w.shape[0]),
            "d4_kernel_sym_rel_err": float(f"{max_sym_err:.2e}"),
        }
        if k in (3, 5):
            entry["d4_irrep_svd"] = decompose_stencils_d4(w.reshape(-1, k, k).numpy())
        else:
            # For k=7, 15, record spectral effective rank & exact IR/UV fraction
            W = w.reshape(-1, k * k).numpy().astype(np.float64)
            _, S, _ = np.linalg.svd(W, full_matrices=False)
            p = (S * S) / max(float(np.sum(S * S)), 1e-12)
            r_eff = float(math.exp(-np.sum(p * np.log(np.clip(p, 1e-12, 1.0)))))
            entry["r_eff"] = round(r_eff, 3)
            entry["top4_var_pct"] = [round(float(x * 100.0), 2) for x in p[:4]]
        if mod.bc_mix is not None:
            bm = mod.bc_mix.detach().float().cpu()
            d_abs = float(bm[:, 0].abs().mean().item())
            n_abs = float(bm[:, 1].abs().mean().item())
            entry["bc_mix_dir_frac"] = round(d_abs / max(1e-8, d_abs + n_abs), 4)
            entry["bc_mix_neu_frac"] = round(n_abs / max(1e-8, d_abs + n_abs), 4)
        out[name] = entry
    return out


def _build_othello_model_local(name: str) -> nn.Module:
    from gpu_lab.models_2d import D4LoopedCNN2D, SpinorLLG2D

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


def instantiate_local_pc_checkpoint(cfp: str) -> Tuple[str, str, nn.Module]:
    """Instantiate the exact gpu_lab/models_2d.py model for a Local PC Sprint 2 checkpoint."""
    from gpu_lab.exp7a_pde_2d import build_pde_model

    raw = torch.load(cfp, map_location="cpu", weights_only=True)
    task = raw["task"]
    mname = raw["model"]
    sd = raw["state_dict"]

    if task == "poisson_2d":
        model = build_pde_model(mname, in_dim=1, out_dim=1, bc="dirichlet")
    elif task == "wave_2d":
        model = build_pde_model(mname, in_dim=2, out_dim=2, bc="periodic")
    elif task == "othello_8x8":
        model = _build_othello_model_local(mname)
    else:
        raise ValueError(f"Unknown task in checkpoint {cfp}: {task}")

    model.load_state_dict(sd, strict=True)
    model.eval()
    return task, mname, model


def main():
    out_dir = os.path.join(_REPO_ROOT, "cloud_lab", "results", "sprint2")
    os.makedirs(out_dir, exist_ok=True)
    found = discover_sprint2_gpu_artifacts()

    if not found["receipts"] and not found["checkpoints"]:
        status = {
            "status": "PENDING_LOCAL_PC_SPRINT2_PUSH",
            "checked_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "expected_paths": [
                "results/gpu/track2a/* (2D Gravitational Poisson & Shallow-Water Wave PDE)",
                "results/gpu/track2b/* (8x8 Othello 4K-32K SRAM vs matched D4-CNN)",
            ],
            "next_action": "Run `git pull --rebase origin main && PYTHONPATH=. python cloud_lab/audit_gpu_sprint2.py` once Local PC pushes Sprint 2.",
        }
        st_path = os.path.join(out_dir, "gpu_sprint2_audit_status.json")
        with open(st_path, "w", encoding="utf-8") as f:
            json.dump(status, f, indent=2)
        print(f"[CHECKPOINT ARMED] Local PC Sprint 2 artifacts not yet pushed. Saved status to {st_path}")
        return

    t0_all = time.perf_counter()
    print(f"=== Cloud Independent Zero-GPU Audit of Local PC Sprint 2 ({len(found['receipts'])} receipts, {len(found['checkpoints'])} checkpoints) ===", flush=True)

    # 1. Validate all 16 Schema v2.0 receipts
    receipt_checks = {}
    n_valid = 0
    for rfp in found["receipts"]:
        rel = os.path.relpath(rfp, _REPO_ROOT).replace("\\", "/")
        ok, errs = validate_receipt_v2(rfp)
        n_valid += int(ok)
        rec = json.load(open(rfp, "r", encoding="utf-8"))
        receipt_checks[rel] = {
            "valid": ok,
            "errors": errs,
            "model": rec.get("model"),
            "experiment": rec.get("experiment"),
            "params_neural": rec.get("params_neural"),
            "metrics": rec.get("metrics"),
            "physics_audit": {
                k: v for k, v in (rec.get("physics_audit") or {}).items() if k != "svd_2d"
            },
        }
        print(f"  Receipt [{('VALID' if ok else 'INVALID')}] {rel} | model={rec.get('model')} | params={rec.get('params_neural')}", flush=True)

    # 2. Deterministic CPU evaluation sets matching Local PC's exact test seeds!
    from gpu_lab.exp7a_pde_2d import generate_poisson_batch, generate_wave2d_trajectories, rel_l2_error

    cpu = torch.device("cpu")
    p16_x, p16_y = generate_poisson_batch(64, 16, seed=2001, device=cpu)
    p64_x, p64_y = generate_poisson_batch(16, 64, seed=2003, device=cpu)
    w16_traj = generate_wave2d_trajectories(16, 16, n_steps=16, dt=0.04, seed=4001, device=cpu)
    oth_x, oth_legal = generate_midgame_othello_boards(n_boards=256, seed=2026)

    @torch.no_grad()
    def _eval_wave_t16(m: nn.Module) -> float:
        m.eval()
        cur = w16_traj[:, 0].clone()
        for _ in range(16):
            cur = cur + m(cur, K=6)["pred"]
        return float(F.mse_loss(cur, w16_traj[:, 16]).item())

    # 3. Deep zero-GPU audit of every single checkpoint
    ckpt_audits: Dict[str, Any] = {}
    for cfp in found["checkpoints"]:
        rel = os.path.relpath(cfp, _REPO_ROOT).replace("\\", "/")
        task, mname, model = instantiate_local_pc_checkpoint(cfp)
        n_params = sum(p.numel() for p in model.parameters())
        wrapper = BHWCWrapperForCloudAudit(model, task)
        kernels = audit_d4_kernels_from_model(model)

        if task == "poisson_2d":
            greens = measure_empirical_greens_2d(wrapper, N=16, in_ch=1, eps=0.05)
            crest = profile_module_crest_factors(model, p16_x[:16])

            @torch.no_grad()
            def _eval_p16(m: nn.Module) -> float:
                m.eval()
                return rel_l2_error(m(p16_x, K=6)["pred"], p16_y)

            @torch.no_grad()
            def _eval_p64(m: nn.Module) -> float:
                m.eval()
                return rel_l2_error(m(p64_x, K=6)["pred"], p64_y)

            fp32_16 = _eval_p16(model)
            w4a16_16 = evaluate_quantized_wXaX(model, _eval_p16, w_bits=4, a_bits=16)
            w16a4_16 = evaluate_quantized_wXaX(model, _eval_p16, w_bits=16, a_bits=4)
            w4a4_16 = evaluate_quantized_wXaX(model, _eval_p16, w_bits=4, a_bits=4)
            fp32_64 = _eval_p64(model)
            w4a16_64 = evaluate_quantized_wXaX(model, _eval_p64, w_bits=4, a_bits=16)
            w16a4_64 = evaluate_quantized_wXaX(model, _eval_p64, w_bits=16, a_bits=4)
            w4a4_64 = evaluate_quantized_wXaX(model, _eval_p64, w_bits=4, a_bits=4)

            causal_q = {
                "rel_l2_16_fp32": round(fp32_16, 5),
                "rel_l2_16_w4a16": round(w4a16_16, 5),
                "rel_l2_16_w16a4": round(w16a4_16, 5),
                "rel_l2_16_w4a4": round(w4a4_16, 5),
                "rel_l2_64_fp32": round(fp32_64, 5),
                "rel_l2_64_w4a16": round(w4a16_64, 5),
                "rel_l2_64_w16a4": round(w16a4_64, 5),
                "rel_l2_64_w4a4": round(w4a4_64, 5),
            }
            print(
                f"  [AUDIT POISSON | {mname:15s}] G_Dir={greens['cos_g_dir_poisson_k0']:.3f} G_Neu={greens['cos_g_neum_poisson_k0']:.3f} "
                f"IR={greens['ir_spectral_energy_pct']:5.1f}% e/c={greens['edge_over_center_ratio']:.2f} D4err={greens['d4_equivariance_rel_err']:.1e} | "
                f"peak={crest['peak_module']}({crest['peak_module_s_act']:.1f}) | "
                f"16x16 FP32={fp32_16:.4f} W4A16={w4a16_16:.4f} W16A4={w16a4_16:.4f} W4A4={w4a4_16:.4f}",
                flush=True,
            )

        elif task == "wave_2d":
            greens = measure_empirical_greens_2d(wrapper, N=16, in_ch=2, eps=0.05)
            crest = profile_module_crest_factors(model, w16_traj[:8, 0])
            fp32_t16 = _eval_wave_t16(model)
            w4a16_t16 = evaluate_quantized_wXaX(model, _eval_wave_t16, w_bits=4, a_bits=16)
            w16a4_t16 = evaluate_quantized_wXaX(model, _eval_wave_t16, w_bits=16, a_bits=4)
            w4a4_t16 = evaluate_quantized_wXaX(model, _eval_wave_t16, w_bits=4, a_bits=4)
            causal_q = {
                "mse_t16_fp32": round(fp32_t16, 5),
                "mse_t16_w4a16": round(w4a16_t16, 5),
                "mse_t16_w16a4": round(w16a4_t16, 5),
                "mse_t16_w4a4": round(w4a4_t16, 5),
            }
            print(
                f"  [AUDIT WAVE2D  | {mname:15s}] IR={greens['ir_spectral_energy_pct']:5.1f}% D4err={greens['d4_equivariance_rel_err']:.1e} | "
                f"peak={crest['peak_module']}({crest['peak_module_s_act']:.1f}) out_field={crest['out_field_s_act']} | "
                f"t16 FP32={fp32_t16:.4f} W4A16={w4a16_t16:.4f} W16A4={w16a4_t16:.4f} W4A4={w4a4_t16:.4f}",
                flush=True,
            )

        else:  # othello_8x8
            greens = measure_empirical_greens_2d(wrapper, N=8, in_ch=4, eps=0.05)
            greens["real_board_d4_equiv_rel_err"] = audit_othello_d4_equivariance_real_boards(model, oth_x)
            crest = profile_module_crest_factors(model, oth_x[:32])

            with torch.no_grad():
                ref_logits = model(oth_x, K=6)["policy_logits"].float()
                ref_masked = ref_logits.masked_fill(~oth_legal, -1e9)
                ref_moves = ref_masked.argmax(dim=-1)
                ref_val = model(oth_x, K=6)["value"].float()

            @torch.no_grad()
            def _eval_oth_agree(m: nn.Module) -> float:
                m.eval()
                out = m(oth_x, K=6)
                pl = out["policy_logits"].float().masked_fill(~oth_legal, -1e9)
                moves = pl.argmax(dim=-1)
                return float((moves == ref_moves).float().mean().item() * 100.0)

            @torch.no_grad()
            def _eval_oth_val_mae(m: nn.Module) -> float:
                m.eval()
                v = m(oth_x, K=6)["value"].float()
                return float((v - ref_val).abs().mean().item())

            w4a16_agr = evaluate_quantized_wXaX(model, _eval_oth_agree, w_bits=4, a_bits=16)
            w16a4_agr = evaluate_quantized_wXaX(model, _eval_oth_agree, w_bits=16, a_bits=4)
            w4a4_agr = evaluate_quantized_wXaX(model, _eval_oth_agree, w_bits=4, a_bits=4)
            w4a16_vmae = evaluate_quantized_wXaX(model, _eval_oth_val_mae, w_bits=4, a_bits=16)
            w16a4_vmae = evaluate_quantized_wXaX(model, _eval_oth_val_mae, w_bits=16, a_bits=4)
            w4a4_vmae = evaluate_quantized_wXaX(model, _eval_oth_val_mae, w_bits=4, a_bits=4)

            causal_q = {
                "policy_agree_w4a16_pct": round(w4a16_agr, 2),
                "policy_agree_w16a4_pct": round(w16a4_agr, 2),
                "policy_agree_w4a4_pct": round(w4a4_agr, 2),
                "value_mae_w4a16": round(w4a16_vmae, 5),
                "value_mae_w16a4": round(w16a4_vmae, 5),
                "value_mae_w4a4": round(w4a4_vmae, 5),
            }
            print(
                f"  [AUDIT OTHELLO | {mname:18s}] G_Dir={greens['best_g_dir_cos']:.3f} G_Neu={greens['best_g_neum_cos']:.3f} "
                f"c/c={greens['corner_over_center_ratio']:.2f} IR={greens['ir_spectral_energy_pct']:5.1f}% D4={greens['real_board_d4_equiv_rel_err']:.1e} | "
                f"peak={crest['peak_module']}({crest['peak_module_s_act']:.1f}) | "
                f"Agree W4A16={w4a16_agr:5.1f}% W16A4={w16a4_agr:5.1f}% W4A4={w4a4_agr:5.1f}%",
                flush=True,
            )

        ckpt_audits[rel] = {
            "task": task,
            "model": mname,
            "params": n_params,
            "empirical_greens_cloud": greens,
            "crest_profile": crest,
            "causal_quant_4bit": causal_q,
            "d4_kernels": kernels,
        }

    elapsed = round(time.perf_counter() - t0_all, 1)
    report = {
        "status": "AUDITED",
        "audited_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_s": elapsed,
        "n_receipts": len(receipt_checks),
        "n_receipts_valid": n_valid,
        "n_checkpoints": len(ckpt_audits),
        "receipts": receipt_checks,
        "checkpoints": ckpt_audits,
    }
    out_path = os.path.join(out_dir, "gpu_sprint2_posthoc_audit.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    st_path = os.path.join(out_dir, "gpu_sprint2_audit_status.json")
    with open(st_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "status": "AUDITED",
                "audited_at_utc": report["audited_at_utc"],
                "n_receipts_valid": f"{n_valid}/{len(receipt_checks)}",
                "n_checkpoints_audited": len(ckpt_audits),
                "report_path": "cloud_lab/results/sprint2/gpu_sprint2_posthoc_audit.json",
            },
            f,
            indent=2,
        )
    print(f"\n[DONE in {elapsed}s] Saved full Sprint 2 Local PC post-hoc audit to {out_path}", flush=True)


if __name__ == "__main__":
    main()
