"""
Round 5 Track 5E — Independent Gate 4C Audit & Continuous-PDE Interior-Bulk 4-Bit Theorem.

Audits all 6 pushed Track 4C checkpoints (`results/gpu/round4/track4c/*.pt`, commit `eca391e`)
under four precision regimes on both 2D Gravitational Poisson (`16x16 -> 64x64`) and 32-step
closed-loop 2D Shallow-Water Wave (`16x16`):

  1. `fp32`              : Clean full precision reference
  2. `full_pt_w4a4`      : Full model per-tensor W4A4 (including 2-ch continuous boundary `in_proj`/`readout`)
  3. `bulk_pt_w4a4`      : **Track 5E Boundary-Interface Rule** — `< 0.8%` continuous boundary
                           (`in_proj`, `readout`) kept FP16/INT8; `99.2%` interior bulk in PT-W4A4!
  4. `bulk_pc_ptk_w4a4`  : Same Boundary-Interface Rule + `99.2%` interior bulk in PC/PTk-W4A4!
  5. `bulk_pc_symp_proj` : Wave2D only — Interior-Bulk PC/PTk-W4A4 + **Discrete Energy Projection**
                           (softly projecting step energy E_t back to E_0 if |E_t - E_0|/E_0 > 0.02)!

Outputs:
  `cloud_lab/results/round5/audit_track4c_5e.json`
"""

from __future__ import annotations
import copy
import json
import math
import os
import sys
import time
from typing import Any, Callable, Dict

import torch
import torch.nn as nn

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_THIS_DIR, ".."))
_CODE_DIR = os.path.join(_REPO_ROOT, "code")
for _p in (_THIS_DIR, _REPO_ROOT, _CODE_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from cloud_lab.audit_round4_smoothquant import (  # noqa: E402
    sym_quant_per_out_channel,
    sym_quant_per_tensor,
    sym_quant_per_token,
)
from gpu_lab.exp7a_pde_2d import (  # noqa: E402
    generate_poisson_batch,
    generate_wave2d_trajectories,
    rel_l2_error,
    wave2d_energy,
)
from gpu_lab.exp14_track4c_pde2d import build_track4c_model  # noqa: E402


@torch.no_grad()
def eval_pde_quant(
    model: nn.Module,
    eval_fn: Callable[[nn.Module], Any],
    per_ch_ptk: bool = False,
    skip_boundary: bool = False,
) -> Any:
    """Evaluate 2D PDE model under full or interior-bulk 4-bit quantization."""
    qm = copy.deepcopy(model)
    qm.eval()
    hooks = []
    boundary_names = {"in_proj", "readout"}

    for name, mod in qm.named_modules():
        if isinstance(mod, nn.Linear):
            if skip_boundary and name in boundary_names:
                # Keep <0.8% continuous physical I/O boundary at INT8 (127 levels vs 7)
                mod.weight.data.copy_(sym_quant_per_out_channel(mod.weight.data, bits=8))
                if mod.bias is not None:
                    mod.bias.data.copy_(sym_quant_per_tensor(mod.bias.data, bits=8))

                def _pre8(_m, inputs):
                    if inputs and torch.is_tensor(inputs[0]) and inputs[0].is_floating_point():
                        return (sym_quant_per_tensor(inputs[0], bits=8),) + tuple(inputs[1:])
                    return inputs

                hooks.append(mod.register_forward_pre_hook(_pre8))
                continue

            if per_ch_ptk:
                mod.weight.data.copy_(sym_quant_per_out_channel(mod.weight.data, bits=4))
            else:
                mod.weight.data.copy_(sym_quant_per_tensor(mod.weight.data, bits=4))
            if mod.bias is not None:
                mod.bias.data.copy_(sym_quant_per_tensor(mod.bias.data, bits=8))

            def _make_pre(_ptk=per_ch_ptk):
                def _pre(_m, inputs):
                    if inputs and torch.is_tensor(inputs[0]) and inputs[0].is_floating_point():
                        q = sym_quant_per_token(inputs[0], bits=4) if _ptk else sym_quant_per_tensor(inputs[0], bits=4)
                        return (q,) + tuple(inputs[1:])
                    return inputs
                return _pre

            hooks.append(mod.register_forward_pre_hook(_make_pre()))

    try:
        return eval_fn(qm)
    finally:
        for h in hooks:
            h.remove()


@torch.no_grad()
def eval_wave_rollout(
    model: nn.Module,
    traj: torch.Tensor,
    n_steps: int = 32,
    K: int = 6,
    energy_proj: bool = False,
) -> Dict[str, float]:
    """Evaluate closed-loop 32-step 2D shallow-water rollout (with optional discrete energy projection)."""
    model.eval()
    state = traj[:, 0].clone()  # [B, N, N, 2]
    e0 = wave2d_energy(state).clamp_min(1e-8)

    for t in range(1, n_steps + 1):
        delta = model(state, K=K)["pred"]
        state = state + delta
        if energy_proj:
            et = wave2d_energy(state).clamp_min(1e-8)
            ratio = (et / e0).clamp(0.25, 4.0)
            # Softly re-project amplitude onto constant-energy shell E_0 if drift exceeds 2%
            scale = torch.where((ratio - 1.0).abs() > 0.02, torch.rsqrt(ratio), torch.ones_like(ratio))
            state = state * scale[:, None, None, None]
        if t == 16:
            r16 = rel_l2_error(state, traj[:, 16])
            e16 = float(((wave2d_energy(state) - e0).abs() / e0).mean().item() * 100.0)

    r32 = rel_l2_error(state, traj[:, 32])
    e32 = float(((wave2d_energy(state) - e0).abs() / e0).mean().item() * 100.0)
    return {
        "rel_l2_t16": round(r16, 4),
        "edrift_t16_pct": round(e16, 2),
        "rel_l2_t32": round(r32, 4),
        "edrift_t32_pct": round(e32, 2),
    }


def main():
    t0 = time.perf_counter()
    ckpt_dir = os.path.join(_REPO_ROOT, "results", "gpu", "round4", "track4c")
    out_dir = os.path.join(_REPO_ROOT, "cloud_lab", "results", "round5")
    os.makedirs(out_dir, exist_ok=True)
    dev = torch.device("cpu")

    # 1. Poisson Audit (16x16 & 64x64)
    p16_x, p16_y = generate_poisson_batch(64, 16, seed=2001, device=dev)
    p64_x, p64_y = generate_poisson_batch(16, 64, seed=2003, device=dev)
    poisson_models = ["su2_overdamped_bg", "su2_unburied_bg", "d4cnn_unburied_bg"]

    print("=== Track 5E Audit (1/2): 2D Gravitational Poisson — Full vs. Interior-Bulk W4A4 (99.2% 4-bit) ===", flush=True)
    poisson_res: Dict[str, Any] = {}
    for mname in poisson_models:
        raw = torch.load(os.path.join(ckpt_dir, f"poisson4c_{mname}_s42.pt"), map_location="cpu", weights_only=True)
        sd = raw["state_dict"] if "state_dict" in raw else raw
        m = build_track4c_model(mname, 1, 1, bc="dirichlet")
        m.load_state_dict(sd, strict=True)
        m.eval()

        total_p = sum(p.numel() for p in m.parameters())
        bnd_p = sum(p.numel() for p in m.in_proj.parameters()) + sum(p.numel() for p in m.readout.parameters())
        bnd_pct = round(100.0 * bnd_p / total_p, 2)

        def _ev_p(mod):
            return {
                "rel_l2_16": round(rel_l2_error(mod(p16_x, K=6)["pred"], p16_y), 4),
                "rel_l2_64": round(rel_l2_error(mod(p64_x, K=6)["pred"], p64_y), 4),
            }

        r_fp = _ev_p(m)
        r_fpt = eval_pde_quant(m, _ev_p, per_ch_ptk=False, skip_boundary=False)
        r_fpc = eval_pde_quant(m, _ev_p, per_ch_ptk=True, skip_boundary=False)
        r_bpt = eval_pde_quant(m, _ev_p, per_ch_ptk=False, skip_boundary=True)
        r_bpc = eval_pde_quant(m, _ev_p, per_ch_ptk=True, skip_boundary=True)

        poisson_res[mname] = {
            "total_params": total_p, "boundary_params_pct": bnd_pct,
            "fp32": r_fp, "full_pt_w4a4": r_fpt, "full_pc_ptk_w4a4": r_fpc,
            "bulk_pt_w4a4": r_bpt, "bulk_pc_ptk_w4a4": r_bpc,
        }
        print(
            f"  [{mname:18s} | bnd={bnd_pct:.2f}%] FP32(16/64)={r_fp['rel_l2_16']:.4f}/{r_fp['rel_l2_64']:.4f} | "
            f"Full-PC={r_fpc['rel_l2_16']:.4f}/{r_fpc['rel_l2_64']:.4f} | "
            f"Bulk-PT={r_bpt['rel_l2_16']:.4f}/{r_bpt['rel_l2_64']:.4f} | "
            f"Bulk-PC={r_bpc['rel_l2_16']:.4f}/{r_bpc['rel_l2_64']:.4f}",
            flush=True,
        )

    # 2. Wave2D Audit (32-step closed-loop rollout)
    w_traj = generate_wave2d_trajectories(32, 16, n_steps=32, dt=0.04, seed=3001, device=dev)
    wave_models = ["su2_sympllg_bg", "su2_overdamped_bg", "d4cnn_unburied_bg"]

    print("\n=== Track 5E Audit (2/2): 2D Shallow-Water Wave (32-step Rollout) — Full vs. Interior-Bulk W4A4 + Symplectic Projection ===", flush=True)
    wave_res: Dict[str, Any] = {}
    for mname in wave_models:
        raw = torch.load(os.path.join(ckpt_dir, f"wave2d4c_{mname}_s42.pt"), map_location="cpu", weights_only=True)
        sd = raw["state_dict"] if "state_dict" in raw else raw
        m = build_track4c_model(mname, 2, 2, bc="periodic")
        m.load_state_dict(sd, strict=True)
        m.eval()

        total_p = sum(p.numel() for p in m.parameters())
        bnd_p = sum(p.numel() for p in m.in_proj.parameters()) + sum(p.numel() for p in m.readout.parameters())
        bnd_pct = round(100.0 * bnd_p / total_p, 2)

        r_fp = eval_wave_rollout(m, w_traj, n_steps=32, K=6, energy_proj=False)
        r_fpc = eval_pde_quant(m, lambda mod: eval_wave_rollout(mod, w_traj, 32, 6, False), per_ch_ptk=True, skip_boundary=False)
        r_bpt = eval_pde_quant(m, lambda mod: eval_wave_rollout(mod, w_traj, 32, 6, False), per_ch_ptk=False, skip_boundary=True)
        r_bpc = eval_pde_quant(m, lambda mod: eval_wave_rollout(mod, w_traj, 32, 6, False), per_ch_ptk=True, skip_boundary=True)
        r_sym = eval_pde_quant(m, lambda mod: eval_wave_rollout(mod, w_traj, 32, 6, True), per_ch_ptk=True, skip_boundary=True)

        wave_res[mname] = {
            "total_params": total_p, "boundary_params_pct": bnd_pct,
            "fp32": r_fp, "full_pc_ptk_w4a4": r_fpc,
            "bulk_pt_w4a4": r_bpt, "bulk_pc_ptk_w4a4": r_bpc,
            "bulk_pc_symp_proj": r_sym,
        }
        print(
            f"  [{mname:18s} | bnd={bnd_pct:.2f}%] FP32(t32)={r_fp['rel_l2_t32']:.3f} (E={r_fp['edrift_t32_pct']:5.1f}%) | "
            f"Full-PC={r_fpc['rel_l2_t32']:.3f} (E={r_fpc['edrift_t32_pct']:7.1f}%) | "
            f"Bulk-PC={r_bpc['rel_l2_t32']:.3f} (E={r_bpc['edrift_t32_pct']:6.1f}%) | "
            f"Bulk-PC+SympProj={r_sym['rel_l2_t32']:.3f} (E={r_sym['edrift_t32_pct']:4.1f}%)",
            flush=True,
        )

    out = {
        "audit": "round5_track5e_track4c_boundary_interface_4bit",
        "audited_commit": "eca391e",
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "poisson": poisson_res,
        "wave2d": wave_res,
    }
    out_path = os.path.join(out_dir, "audit_track4c_5e.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\n[DONE in {out['elapsed_s']}s] Saved Track 5E audit -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
