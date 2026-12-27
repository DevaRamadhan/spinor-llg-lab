"""
Round 13 Phase 13.0 (Exp 26C — Spinor-μP Zero-Shot LR Transfer, Hybrid Muon+AdamW, Physics-Group LR, & Batch Scaling):

First-principles optimization & scaling-law research for Riemannian `(S^2)^H` `TrotterSpinor v2.2/v3.1`:
  - Derives & tests **Tied Spinor-μP**:
      * Keeps `embed` init std `O(1)` (`0.04`) so `normalize_s2(embed)` sphere rotations stay `O(1)`.
      * Scales tied readout as `(tau_out / m) * (s @ E^T)` where `m = H / H_0` so output logit updates stay `O(1)`.
      * Scales `out_field` init as `0.05 / sqrt(m)` (fixing Round 11-12's width-invariant `0.05` init!).
      * Under `Spinor-μP AdamW`: `embed` & 1D physics scalars use `lr = base_lr`, hidden 2D matrices use `lr = base_lr / m`.
      * Under `Spinor-μP Hybrid Muon`: hidden 2D body matrices (`in_fuse`, `out_field`, `qkv_proj`, `spatial_out`, `o_gate`,
        `ewald_j_proj`, `ewald_emit_gate`) use exact 5-step Newton-Schulz orthogonalized Nesterov momentum with spectral-μP
        aspect scaling `sqrt(d_out / d_in)` (width-invariant `O(1)` LR!), keeping `AdamW` ONLY on `embed/readout`,
        skinny RG-`gamma/beta` `gate_proj`, and 1D physics scalars (`wd=0`).

Three Clean Falsifiable Parts (Pure Cloud CPU, local cached BPE-1024 WikiText-103):
  1. Part 1 (3-Width Zero-Shot LR Transfer: `H = 24, 48, 96`, `m = 1, 2, 4`, `~210K -> ~650K -> ~2.2M` params):
     - Sweeps 6 log-spaced LRs `[5e-4, 1.2e-3, 3e-3, 7e-3, 1.6e-2, 3.5e-2]` across `SP-AdamW`, `Spinor-μP AdamW`,
       and `Spinor-μP Hybrid Muon` -> measures optimal LR drift `|log2(lr*(H=96) / lr*(H=24))|` and best val BPB!
  2. Part 2 (Fixed-Budget Compute Speedup, Weight Kurtosis, Dual-Shell D_4 4-Bit & Multi-Block Lyapunov Showdown at `H=48`):
     - `arm0_sp_adamw`           : Current Round 11-12 Standard Parametrization AdamW + WSD + SWA
     - `arm1_mup_adamw`          : Spinor-μP AdamW + WSD + SWA
     - `arm2_mup_phys_lr_adamw`  : Spinor-μP AdamW + Physics-Group LR multipliers (`0.5x` b0/embed Lyap drivers, `1.5x` upper `spatial_out`)
     - `arm3_mup_hybrid_muon`    : Spinor-μP Hybrid Muon (body 2D) + AdamW (embed/gate_proj/1D scalars) + WSD + SWA
     - Measures exact **Steps/Tokens-to-Target Speedup**, `FP32` / `Uniform-PT4+DH32` / `Dual-Shell D_4 W4A4` BPB,
       hidden weight outlier/kurtosis (`mean S_W`, `mean κ_4`), and 4-block `SO(3)` Lyapunov exponent!
  3. Part 3 (Batch-Size Scaling Verification `B=4 -> B=16` at fixed `160K` tokens):
     - Tests `fixed_lr` vs `sqrt_B_lr` vs `sqrt_B_lr + scaled_beta2` (`1 - beta2 ∝ B`) for clean RTX 4060 <-> Colab transfer.

Outputs:
  - `cloud_lab/results/round13_theory_filters/exp26c_spinor_mup_muon_lr.json`
  - `cloud_lab/results/round13_theory_filters/exp26c_spinor_mup_muon_lr.result_v2.json`
"""

from __future__ import annotations
import copy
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
_REPO_ROOT = os.path.abspath(os.path.join(_THIS_DIR, ".."))
_CODE_DIR = os.path.join(_REPO_ROOT, "code")
for _p in (_THIS_DIR, _REPO_ROOT, _CODE_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from models import count_params, normalize_s2  # noqa: E402
from cloud_lab.audit_round7_track7c_32m import audit_kick_stability_v2  # noqa: E402
from cloud_lab.colab.run_track8c_48m_v22_colab import TiedTrotterSpinorV22  # noqa: E402
from cloud_lab.exp19_wider_cluster_delta_oov import VOCAB_SIZE, build_or_load_bpe1024_with_tags  # noqa: E402
from cloud_lab.exp22_cirno_gems_cleanroom_filter import wsd_lr_factor  # noqa: E402
from cloud_lab.exp23a_hadamard_readout_32m import (  # noqa: E402
    build_orthogonal_rotation,
    tensor_outlier_stats,
)
from cloud_lab.exp23b_v22_surgical_cirno_showdown import SWAAccumulator  # noqa: E402
from cloud_lab.exp25a_v31_surgical_fixes import apply_contraction_guard_v31  # noqa: E402
from cloud_lab.exp25e_softspace_gems_verify import build_quantized_48m_model  # noqa: E402
from cloud_lab.receipt_v2 import make_receipt_v2, save_receipt_v2, validate_receipt_v2  # noqa: E402


# =============================================================================
# 1. Spinor-μP Model Wrapper & Exact 5-Step Newton-Schulz Hybrid Muon Optimizer
# =============================================================================

class SpinorMuPModel(TiedTrotterSpinorV22):
    """Exact `TiedTrotterSpinorV22` supporting Standard Parametrization (`mup=False`) OR
    Tied Spinor-μP (`mup=True`):
      - `embed_init_std = 0.04` (`O(1)` -> `normalize_s2(embed)` rotations stay `O(1)`)
      - `out_field.weight` init `std = 0.05 / sqrt(m)` (fan-in scaled!)
      - Readout logit scaling `(tau_out / m) * (s @ E^T)` -> keeps tied readout updates `O(1)`!
    """

    def __init__(
        self,
        vocab_size: int,
        n_heads: int,
        base_n_heads: int = 24,
        mup: bool = True,
        cluster_g: int = 8,
        d_k: int = 16,
    ):
        assert n_heads % 3 == 0 and (2 * n_heads // 3) % cluster_g == 0
        ne = n_heads // 3
        nd = n_heads - ne
        d_ff = 4 * n_heads
        splits = [(ne, nd, 0)] * 4
        sched = [(cluster_g, d_k)] * 4
        self.mup = bool(mup)
        self.width_mult = float(n_heads) / float(base_n_heads) if mup else 1.0
        super().__init__(
            vocab_size=vocab_size,
            n_heads=n_heads,
            d_ff=d_ff,
            layer_splits=splits,
            cluster_schedule=sched,
            lam_min=0.002,
            dm_chiral=True,
            embed_init_std=(0.04 if mup else 0.01),
        )
        if self.mup:
            with torch.no_grad():
                for blk in self.blocks:
                    nn.init.normal_(blk.out_field.weight, std=0.05 / math.sqrt(self.width_mult))
                    nn.init.normal_(blk.glial.spatial_out.weight, std=0.05 / math.sqrt(self.width_mult))

    def forward(self, tokens: torch.Tensor, K: Optional[int] = None, return_state: bool = False) -> Dict[str, torch.Tensor]:
        B, T = tokens.shape
        kt = self.K_per_layer if K is None else int(K)
        h_emb = self.embed(tokens).reshape(B, T, self.n_heads, 3)
        s0 = normalize_s2(h_emb)
        s = s0
        h_last = h_emb
        for idx, blk in enumerate(self.blocks):
            h_anc = s0 if idx == 0 else s
            for _ in range(kt):
                s, h_last = blk.step_tick(s, h_anc)
        s_flat = s.reshape(B, T, self.d_model)
        scale_ro = self.tau_out.clamp(0.25, 10.0) / float(self.width_mult)
        logits = self.readout(scale_ro * s_flat)
        out: Dict[str, torch.Tensor] = {"logits": logits}
        if return_state:
            out["state"] = s
            out["h_last"] = h_last
        return out


def newton_schulz5(G: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """Exact Keller Jordan / Moonlight quintic Newton-Schulz polar factor `U V^T`."""
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.float()
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.T
    X = X / (X.norm() + eps)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    return X.T if transposed else X


class HybridSpinorMuonAdamW:
    """Surgical Hybrid Optimizer for `TrotterSpinor`:
      - **Muon** (5-step Newton-Schulz orthogonalized Nesterov momentum + spectral-μP `sqrt(d_out / d_in)` scale)
        on major hidden 2D body matrices (`in_fuse`, `out_field`, `qkv_proj`, `spatial_out`, `o_gate`, `ewald_*`).
      - **AdamW** on tied `embed/readout`, skinny temporal `gate_proj`, and all 1D/physics scalars (`wd=0`).
    """

    def __init__(
        self,
        model: SpinorMuPModel,
        base_lr: float,
        muon_lr_mult: float = 8.0,
        muon_momentum: float = 0.95,
        wd: float = 0.01,
        betas: Tuple[float, float] = (0.9, 0.95),
    ):
        self.muon_params: List[Tuple[str, nn.Parameter, float]] = []
        self.muon_bufs: List[torch.Tensor] = []
        self.muon_lr_mult = float(muon_lr_mult)
        self.muon_momentum = float(muon_momentum)
        self.wd = float(wd)
        self.base_lr = float(base_lr)
        self.cur_lr_scale = 1.0

        m = float(model.width_mult)
        adam_embed, adam_gate2d, adam_1d = [], [], []
        seen = set()
        for name, p in model.named_parameters():
            if not p.requires_grad or id(p) in seen:
                continue
            seen.add(id(p))
            is_embed = ("embed" in name) or ("readout.weight" in name)
            is_gate_proj = "gate_proj.weight" in name
            if p.ndim == 2 and (not is_embed) and (not is_gate_proj):
                d_out, d_in = p.shape
                spec_scale = math.sqrt(float(d_out) / float(d_in))
                self.muon_params.append((name, p, spec_scale))
                self.muon_bufs.append(torch.zeros_like(p.data, dtype=torch.float32))
            elif is_embed:
                adam_embed.append(p)
            elif is_gate_proj:
                adam_gate2d.append(p)
            else:
                adam_1d.append(p)

        groups = []
        if adam_embed:
            groups.append({"params": adam_embed, "lr": base_lr, "base_mult": 1.0, "weight_decay": 0.0})
        if adam_gate2d:
            groups.append({"params": adam_gate2d, "lr": base_lr / m, "base_mult": 1.0 / m, "weight_decay": wd})
        if adam_1d:
            groups.append({"params": adam_1d, "lr": base_lr, "base_mult": 1.0, "weight_decay": 0.0})
        self.adam = torch.optim.AdamW(groups, betas=betas)

    def zero_grad(self, set_to_none: bool = True):
        self.adam.zero_grad(set_to_none=set_to_none)
        for _, p, _ in self.muon_params:
            if set_to_none:
                p.grad = None
            elif p.grad is not None:
                p.grad.zero_()

    def set_lr_factor(self, factor: float):
        self.cur_lr_scale = float(factor)
        for pg in self.adam.param_groups:
            pg["lr"] = self.base_lr * pg["base_mult"] * self.cur_lr_scale

    @torch.no_grad()
    def step(self):
        self.adam.step()
        lr_m = self.base_lr * self.muon_lr_mult * self.cur_lr_scale
        mu = self.muon_momentum
        for idx, (_name, p, spec_scale) in enumerate(self.muon_params):
            if p.grad is None:
                continue
            g = p.grad.detach().float()
            buf = self.muon_bufs[idx]
            buf.mul_(mu).add_(g)
            u = g.add(buf, alpha=mu)  # Nesterov lookahead
            orth = newton_schulz5(u, steps=5)
            if self.wd > 0.0:
                p.data.mul_(1.0 - lr_m * self.wd)
            p.data.add_(orth.to(p.dtype), alpha=-(lr_m * spec_scale))


def build_adamw_optimizer(
    model: SpinorMuPModel,
    base_lr: float,
    mup: bool,
    phys_group_lr: bool = False,
    wd: float = 0.01,
    betas: Tuple[float, float] = (0.9, 0.95),
) -> torch.optim.AdamW:
    m = float(model.width_mult) if mup else 1.0
    groups_map: Dict[Tuple[float, float], List[nn.Parameter]] = {}
    seen = set()
    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        is_embed = ("embed" in name) or ("readout.weight" in name)
        if p.ndim >= 2 and not is_embed:
            mult = 1.0 / m
            wdec = wd
            if phys_group_lr:
                # Dampen Block-0 Lyapunov drivers (0.5x), accelerate slow upper spatial_out (1.5x)
                if name.startswith("blocks.0.") and ("in_fuse" in name or "out_field" in name):
                    mult *= 0.50
                elif ("blocks.2." in name or "blocks.3." in name) and ("spatial_out" in name or "o_gate" in name):
                    mult *= 1.50
        elif is_embed:
            mult = (0.65 if phys_group_lr else 1.0)
            wdec = 0.0 if mup else wd
        else:
            mult = 1.0
            wdec = 0.0
        key = (round(mult, 6), round(wdec, 6))
        groups_map.setdefault(key, []).append(p)

    param_groups = [
        {"params": plist, "lr": base_lr * mult, "base_mult": mult, "weight_decay": wdec}
        for (mult, wdec), plist in groups_map.items()
    ]
    return torch.optim.AdamW(param_groups, betas=betas)


# =============================================================================
# 2. Data Batching & Evaluation Helpers
# =============================================================================

def sample_prose_batch(toks: np.ndarray, B: int, T: int, rng: np.random.Generator) -> Tuple[torch.Tensor, torch.Tensor]:
    max_s = len(toks) - T - 2
    starts = rng.integers(0, max_s, size=B)
    x = np.stack([toks[s : s + T] for s in starts], axis=0).astype(np.int64)
    y = np.stack([toks[s + 1 : s + T + 1] for s in starts], axis=0).astype(np.int64)
    return torch.from_numpy(x), torch.from_numpy(y)


def build_val_blocks(va_toks: np.ndarray, n_blocks: int = 8, T: int = 96) -> Tuple[torch.Tensor, torch.Tensor]:
    xs, ys = [], []
    stride = max(T + 2, (len(va_toks) - T - 2) // max(1, n_blocks))
    for i in range(n_blocks):
        st = i * stride
        xs.append(va_toks[st : st + T])
        ys.append(va_toks[st + 1 : st + T + 1])
    return torch.tensor(np.stack(xs), dtype=torch.long), torch.tensor(np.stack(ys), dtype=torch.long)


@torch.no_grad()
def eval_val_bpb(model: nn.Module, xv: torch.Tensor, yv: torch.Tensor, bpt: float) -> float:
    model.eval()
    lg = model(xv)["logits"].float()
    half = xv.size(1) // 2
    nll = float(F.cross_entropy(lg[:, half:].reshape(-1, lg.size(-1)), yv[:, half:].reshape(-1)).item())
    return round(nll / (bpt * math.log(2.0)), 4)


@torch.no_grad()
def weight_kurtosis_audit(model: nn.Module) -> Dict[str, float]:
    s_vals, k4_vals = [], []
    for name, p in model.named_parameters():
        if p.ndim == 2 and ("embed" not in name) and ("readout" not in name):
            st = tensor_outlier_stats(p)
            s_vals.append(st["s_act"])
            k4_vals.append(st["kappa4"])
    return {
        "mean_hidden_S_W": round(float(np.mean(s_vals)), 3),
        "max_hidden_S_W": round(float(np.max(s_vals)), 3),
        "mean_hidden_kappa4": round(float(np.mean(k4_vals)), 2),
    }


def train_short_run(
    n_heads: int,
    mode: str,  # "sp_adamw", "mup_adamw", "mup_phys_adamw", "mup_muon"
    base_lr: float,
    tr_toks: np.ndarray,
    xv: torch.Tensor,
    yv: torch.Tensor,
    bpt: float,
    steps: int = 70,
    B: int = 8,
    T: int = 64,
    seed: int = 2601,
    betas: Tuple[float, float] = (0.9, 0.95),
    use_swa: bool = False,
    eval_every: int = 0,
) -> Dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed + 17)
    is_mup = mode != "sp_adamw"
    model = SpinorMuPModel(vocab_size=VOCAB_SIZE, n_heads=n_heads, base_n_heads=18, mup=is_mup, cluster_g=6, d_k=12)

    if mode == "mup_muon":
        opt: Any = HybridSpinorMuonAdamW(model, base_lr=base_lr, muon_lr_mult=8.0, wd=0.01, betas=betas)
    else:
        opt = build_adamw_optimizer(
            model, base_lr=base_lr, mup=is_mup, phys_group_lr=(mode == "mup_phys_adamw"), wd=0.01, betas=betas
        )

    swa = SWAAccumulator() if use_swa else None
    curve = []
    diverged = False
    model.train()

    for step in range(steps):
        fac = wsd_lr_factor(step, steps, warmup_frac=0.10, quench_start=0.75, min_ratio=0.05)
        if mode == "mup_muon":
            opt.set_lr_factor(fac)
        else:
            for pg in opt.param_groups:
                pg["lr"] = base_lr * pg["base_mult"] * fac

        xb, yb = sample_prose_batch(tr_toks, B=B, T=T, rng=rng)
        opt.zero_grad(set_to_none=True)
        lg = model(xb)["logits"]
        loss = F.cross_entropy(lg.reshape(-1, VOCAB_SIZE), yb.reshape(-1))
        if not torch.isfinite(loss):
            diverged = True
            break
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        apply_contraction_guard_v31(model, max_v_id_skip=1.50, max_alpha_res=1.25, ext_sp_bounds=(-0.50, 1.00))

        if swa is not None and step >= int(0.80 * steps):
            swa.update(model)

        if eval_every > 0 and ((step + 1) % eval_every == 0 or (step + 1) == steps):
            vb = eval_val_bpb(model, xv, yv, bpt)
            curve.append({"step": step + 1, "tokens": int((step + 1) * B * T), "val_bpb": vb})
            model.train()

    if swa is not None and not diverged:
        swa.apply_to(model)
        apply_contraction_guard_v31(model, max_v_id_skip=1.50, max_alpha_res=1.25, ext_sp_bounds=(-0.50, 1.00))

    val_bpb = 9.9999 if diverged else eval_val_bpb(model, xv, yv, bpt)
    n_p, _ = count_params(model)
    return {"model": model, "params": int(n_p), "val_bpb": val_bpb, "diverged": diverged, "curve": curve}


# =============================================================================
# 3. Main Runner (`Part 1` 3-Width Transfer + `Part 2` Showdown + `Part 3` Batch)
# =============================================================================

def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=str, default="all", choices=["all", "p1_adamw", "p1_muon", "p2_p3"])
    args = ap.parse_args()

    t0 = time.perf_counter()
    torch.set_num_threads(4)
    out_dir = os.path.join(_REPO_ROOT, "cloud_lab", "results", "round13_theory_filters")
    os.makedirs(out_dir, exist_ok=True)
    out_json = os.path.join(out_dir, "exp26c_spinor_mup_muon_lr.json")

    tok_bundle = build_or_load_bpe1024_with_tags("/tmp/bpe1024_tags_cache_r10.npz")
    tr_toks = tok_bundle["train_tokens"]
    va_toks = tok_bundle["val_tokens"]
    bpt = float(tok_bundle["val_bytes_per_tok"])
    xv48, yv48 = build_val_blocks(va_toks, n_blocks=8, T=48)
    xv64, yv64 = build_val_blocks(va_toks, n_blocks=8, T=64)

    summary: Dict[str, Any] = {}
    if os.path.isfile(out_json) and args.stage != "p1_adamw":
        with open(out_json, "r", encoding="utf-8") as f:
            summary = json.load(f)

    widths = [18, 36, 72]
    lr_grid = [6e-4, 1.5e-3, 3.5e-3, 8.0e-3, 1.8e-2, 4.0e-2]
    p1_res: Dict[str, Any] = summary.get("part1_3width_lr_transfer", {})
    p1_summary: Dict[str, Any] = summary.get("part1_summary", {})

    def _run_p1_modes(mode_list: List[str]):
        for mode in mode_list:
            p1_res[mode] = {}
            best_lrs = {}
            best_bpbs = {}
            for H in widths:
                row = {}
                best_lr_h, best_bpb_h = None, 99.0
                n_p_h = 0
                for lr in lr_grid:
                    r = train_short_run(H, mode, lr, tr_toks, xv48, yv48, bpt, steps=50, B=6, T=48, seed=2601)
                    n_p_h = r["params"]
                    row[f"{lr:.1e}"] = {"val_bpb": r["val_bpb"], "diverged": r["diverged"]}
                    if r["val_bpb"] < best_bpb_h:
                        best_bpb_h = r["val_bpb"]
                        best_lr_h = lr
                p1_res[mode][f"H{H}"] = {
                    "n_heads": H, "params": n_p_h, "best_lr": best_lr_h, "best_val_bpb": best_bpb_h, "sweep": row
                }
                best_lrs[H] = best_lr_h
                best_bpbs[H] = best_bpb_h
                print(
                    f"  [P1 {mode:10s} H={H:2d} ({n_p_h/1e3:6.1f}K)] best_lr={best_lr_h:.1e} | best_bpb={best_bpb_h:.4f} | "
                    + " ".join(f"{lr:.0e}:{row[f'{lr:.1e}']['val_bpb']:.3f}" for lr in lr_grid),
                    flush=True,
                )
            lr_drift_octaves = round(abs(math.log2(best_lrs[72] / best_lrs[18])), 3)
            zs_lr = best_lrs[18]
            zs_bpb_72 = p1_res[mode]["H72"]["sweep"][f"{zs_lr:.1e}"]["val_bpb"]
            zs_gap_72 = round(zs_bpb_72 - best_bpbs[72], 4)
            p1_summary[mode] = {
                "best_lr_by_width": {f"H{h}": best_lrs[h] for h in widths},
                "best_bpb_by_width": {f"H{h}": best_bpbs[h] for h in widths},
                "opt_lr_drift_octaves_H18_to_H72": lr_drift_octaves,
                "zero_shot_H18_lr_on_H72_bpb": zs_bpb_72,
                "zero_shot_transfer_gap_bpb": zs_gap_72,
            }

    if args.stage in ("all", "p1_adamw"):
        print("=== Exp 26C [Stage p1_adamw]: SP-AdamW & Tied Spinor-μP AdamW (H=18/36/72) ===", flush=True)
        _run_p1_modes(["sp_adamw", "mup_adamw"])
        summary["experiment"] = "round13_exp26c_spinor_mup_muon_lr"
        summary["part1_3width_lr_transfer"] = p1_res
        summary["part1_summary"] = p1_summary
        summary["p1_adamw_wall_s"] = round(time.perf_counter() - t0, 1)
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print(f"  [p1_adamw DONE in {summary['p1_adamw_wall_s']}s]", flush=True)
        if args.stage == "p1_adamw":
            return

    if args.stage in ("all", "p1_muon"):
        print("=== Exp 26C [Stage p1_muon]: Spinor-μP Hybrid Muon+AdamW (H=18/36/72) ===", flush=True)
        t_m = time.perf_counter()
        _run_p1_modes(["mup_muon"])
        summary["part1_3width_lr_transfer"] = p1_res
        summary["part1_summary"] = p1_summary
        summary["p1_muon_wall_s"] = round(time.perf_counter() - t_m, 1)
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print(f"  [p1_muon DONE in {summary['p1_muon_wall_s']}s] P1 Summary: " + json.dumps(p1_summary), flush=True)
        if args.stage == "p1_muon":
            return

    # -------------------------------------------------------------------------
    # Part 2 & Part 3 + Final Schema v2.0 Receipt
    # -------------------------------------------------------------------------
    print("=== Exp 26C [Stage p2_p3]: Fixed-Budget Showdown (H=36) & Batch Scaling (B=4->16) ===", flush=True)
    t_p2 = time.perf_counter()
    lr_sp = p1_summary["sp_adamw"]["best_lr_by_width"]["H36"]
    lr_mup = p1_summary["mup_adamw"]["best_lr_by_width"]["H36"]
    lr_muon = p1_summary["mup_muon"]["best_lr_by_width"]["H36"]

    p2_arms = [
        ("arm0_sp_adamw", "sp_adamw", lr_sp),
        ("arm1_mup_adamw", "mup_adamw", lr_mup),
        ("arm2_mup_phys_lr_adamw", "mup_phys_adamw", lr_mup),
        ("arm3_mup_hybrid_muon", "mup_muon", lr_muon),
    ]
    p2_res: Dict[str, Any] = {}
    baseline_final_bpb = None

    for arm_name, mode, lr in p2_arms:
        r = train_short_run(
            36, mode, lr, tr_toks, xv64, yv64, bpt, steps=240, B=6, T=64, seed=2620, use_swa=True, eval_every=30
        )
        mdl = r["model"]
        U1 = build_orthogonal_rotation(mdl.d_model, "block_hadamard_4", seed=2301)
        U2 = build_orthogonal_rotation(mdl.d_model, "block_hadamard_4", seed=2302)
        perm = torch.arange(mdl.d_model).reshape(mdl.d_model // 4, 4).T.reshape(-1)
        U_dh = U2[:, perm] @ U1
        m_u4, _ = build_quantized_48m_model(mdl, "pt_u4", "pt_a4", U_readout=U_dh, quantize_embed_shared=False)
        m_d4, _ = build_quantized_48m_model(mdl, "pt_d4", "pt_d4_a4", U_readout=U_dh, quantize_embed_shared=False)

        bpb_fp32 = r["val_bpb"]
        bpb_u4 = eval_val_bpb(m_u4, xv64, yv64, bpt)
        bpb_d4 = eval_val_bpb(m_d4, xv64, yv64, bpt)
        kurt = weight_kurtosis_audit(mdl)
        lyap_4blk = audit_kick_stability_v2(mdl, xv64[:4, :48], eps=0.05)

        if arm_name == "arm0_sp_adamw":
            baseline_final_bpb = bpb_fp32

        steps_to_base = 240.0
        if baseline_final_bpb is not None:
            prev_s, prev_b = 0.0, 9.99
            for pt in r["curve"]:
                if pt["val_bpb"] <= baseline_final_bpb:
                    if prev_s > 0 and prev_b > pt["val_bpb"]:
                        frac = (prev_b - baseline_final_bpb) / (prev_b - pt["val_bpb"])
                        steps_to_base = round(prev_s + frac * (pt["step"] - prev_s), 1)
                    else:
                        steps_to_base = float(pt["step"])
                    break
                prev_s, prev_b = float(pt["step"]), float(pt["val_bpb"])
            else:
                steps_to_base = 240.0 if bpb_fp32 <= baseline_final_bpb else 999.0

        speedup = round(240.0 / steps_to_base, 2) if steps_to_base < 900.0 else 0.0
        p2_res[arm_name] = {
            "mode": mode,
            "base_lr": lr,
            "params": r["params"],
            "val_bpb_fp32": bpb_fp32,
            "val_bpb_uniform_pt4_dh32": bpb_u4,
            "val_bpb_dual_d4_w4a4_dh32": bpb_d4,
            "pt4_drift_bpb": round(bpb_u4 - bpb_fp32, 4),
            "dual_d4_drift_bpb": round(bpb_d4 - bpb_fp32, 4),
            "steps_to_baseline_bpb": steps_to_base,
            "compute_speedup_vs_sp_adamw": speedup,
            "weight_kurtosis": kurt,
            "lyap_4blk_eps005": lyap_4blk["lyap_per_layer"],
            "curve": r["curve"],
        }
        print(
            f"  [P2 {arm_name:22s}] FP32={bpb_fp32:.4f} | PT4={bpb_u4:.4f} (+{bpb_u4-bpb_fp32:.4f}) | "
            f"DualD4={bpb_d4:.4f} (+{bpb_d4-bpb_fp32:.4f}) | speedup={speedup:.2f}x | "
            f"S_W={kurt['mean_hidden_S_W']} κ4={kurt['mean_hidden_kappa4']} | lyap={lyap_4blk['lyap_per_layer']:+.4f}",
            flush=True,
        )
    p2_wall = round(time.perf_counter() - t_p2, 1)

    t_p3 = time.perf_counter()
    b4_lr = lr_mup * math.sqrt(4.0 / 6.0)
    b4_ref = train_short_run(36, "mup_adamw", b4_lr, tr_toks, xv48, yv48, bpt, steps=200, B=4, T=48, seed=2650, betas=(0.9, 0.975))
    b16_fixed = train_short_run(36, "mup_adamw", b4_lr, tr_toks, xv48, yv48, bpt, steps=50, B=16, T=48, seed=2650, betas=(0.9, 0.975))
    b16_sqrt = train_short_run(36, "mup_adamw", b4_lr * 2.0, tr_toks, xv48, yv48, bpt, steps=50, B=16, T=48, seed=2650, betas=(0.9, 0.975))
    b16_sqrt_b2 = train_short_run(36, "mup_adamw", b4_lr * 2.0, tr_toks, xv48, yv48, bpt, steps=50, B=16, T=48, seed=2650, betas=(0.9, 0.90))
    b16_muon_sqrt = train_short_run(36, "mup_muon", lr_muon * math.sqrt(16.0 / 6.0), tr_toks, xv48, yv48, bpt, steps=50, B=16, T=48, seed=2650, betas=(0.9, 0.90))

    p3_res = {
        "fixed_tokens": 200 * 4 * 48,
        "b4_ref_mup_adamw": {"B": 4, "steps": 200, "lr": round(b4_lr, 6), "beta2": 0.975, "val_bpb": b4_ref["val_bpb"]},
        "b16_naive_fixed_lr": {"B": 16, "steps": 50, "lr": round(b4_lr, 6), "beta2": 0.975, "val_bpb": b16_fixed["val_bpb"]},
        "b16_sqrtB_lr_only": {"B": 16, "steps": 50, "lr": round(b4_lr * 2.0, 6), "beta2": 0.975, "val_bpb": b16_sqrt["val_bpb"]},
        "b16_sqrtB_lr_and_scaled_beta2": {"B": 16, "steps": 50, "lr": round(b4_lr * 2.0, 6), "beta2": 0.90, "val_bpb": b16_sqrt_b2["val_bpb"]},
        "b16_mup_hybrid_muon_sqrtB": {"B": 16, "steps": 50, "lr": round(lr_muon * math.sqrt(16.0 / 6.0), 6), "beta2": 0.90, "val_bpb": b16_muon_sqrt["val_bpb"]},
    }
    p3_wall = round(time.perf_counter() - t_p3, 1)
    print(f"  [Part 3 Batch Scaling ({p3_wall}s)] " + json.dumps({k: v["val_bpb"] for k, v in p3_res.items() if isinstance(v, dict)}), flush=True)

    tot_wall = round(
        float(summary.get("p1_adamw_wall_s", 0.0)) + float(summary.get("p1_muon_wall_s", 0.0)) + (time.perf_counter() - t0), 1
    )
    best_arm_name = min(p2_res, key=lambda k: p2_res[k]["val_bpb_fp32"])

    summary.update({
        "experiment": "round13_exp26c_spinor_mup_muon_lr",
        "part2_fixed_budget_showdown_H36": p2_res,
        "part2_winner": best_arm_name,
        "part3_batch_scaling_B4_to_B16": p3_res,
        "p2_p3_wall_s": round(time.perf_counter() - t0, 1),
        "wall_s": tot_wall,
    })
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    rec = make_receipt_v2(
        sprint="round13_phase13_0",
        experiment="round13_exp26c_spinor_mup_muon_lr",
        env="cloud_cpu_4core_pytorch_fp32",
        model="spinor_mup_v22_H18_H36_H72_muon_vs_adamw",
        seed=2601,
        params_neural=int(p2_res["arm0_sp_adamw"]["params"]),
        train_seq_len=64,
        K_train=1,
        steps=240,
        wall_clock_s=tot_wall,
        tokens_per_sec_train=round((240 * 6 * 64) / max(p2_wall / 4.0, 1.0), 1),
        metrics={
            "p1_sp_adamw_lr_drift_octaves": p1_summary["sp_adamw"]["opt_lr_drift_octaves_H18_to_H72"],
            "p1_mup_adamw_lr_drift_octaves": p1_summary["mup_adamw"]["opt_lr_drift_octaves_H18_to_H72"],
            "p1_mup_muon_lr_drift_octaves": p1_summary["mup_muon"]["opt_lr_drift_octaves_H18_to_H72"],
            "p1_sp_adamw_H72_bpb": p1_summary["sp_adamw"]["best_bpb_by_width"]["H72"],
            "p1_mup_adamw_H72_bpb": p1_summary["mup_adamw"]["best_bpb_by_width"]["H72"],
            "p1_mup_muon_H72_bpb": p1_summary["mup_muon"]["best_bpb_by_width"]["H72"],
            "p1_sp_zs_gap_bpb": p1_summary["sp_adamw"]["zero_shot_transfer_gap_bpb"],
            "p1_mup_adamw_zs_gap_bpb": p1_summary["mup_adamw"]["zero_shot_transfer_gap_bpb"],
            "p1_mup_muon_zs_gap_bpb": p1_summary["mup_muon"]["zero_shot_transfer_gap_bpb"],
            "p2_sp_adamw_fp32_bpb": p2_res["arm0_sp_adamw"]["val_bpb_fp32"],
            "p2_mup_adamw_fp32_bpb": p2_res["arm1_mup_adamw"]["val_bpb_fp32"],
            "p2_mup_phys_adamw_fp32_bpb": p2_res["arm2_mup_phys_lr_adamw"]["val_bpb_fp32"],
            "p2_mup_muon_fp32_bpb": p2_res["arm3_mup_hybrid_muon"]["val_bpb_fp32"],
            "p2_mup_muon_speedup_x": p2_res["arm3_mup_hybrid_muon"]["compute_speedup_vs_sp_adamw"],
            "p2_sp_adamw_dual_d4_bpb": p2_res["arm0_sp_adamw"]["val_bpb_dual_d4_w4a4_dh32"],
            "p2_mup_muon_dual_d4_bpb": p2_res["arm3_mup_hybrid_muon"]["val_bpb_dual_d4_w4a4_dh32"],
            "p2_sp_adamw_mean_S_W": p2_res["arm0_sp_adamw"]["weight_kurtosis"]["mean_hidden_S_W"],
            "p2_mup_muon_mean_S_W": p2_res["arm3_mup_hybrid_muon"]["weight_kurtosis"]["mean_hidden_S_W"],
            "p3_b4_ref_bpb": p3_res["b4_ref_mup_adamw"]["val_bpb"],
            "p3_b16_naive_bpb": p3_res["b16_naive_fixed_lr"]["val_bpb"],
            "p3_b16_sqrtB_b2_bpb": p3_res["b16_sqrtB_lr_and_scaled_beta2"]["val_bpb"],
            "p3_b16_muon_bpb": p3_res["b16_mup_hybrid_muon_sqrtB"]["val_bpb"],
        },
        physics_audit={
            "lyap_sp_adamw": p2_res["arm0_sp_adamw"]["lyap_4blk_eps005"],
            "lyap_mup_adamw": p2_res["arm1_mup_adamw"]["lyap_4blk_eps005"],
            "lyap_mup_phys_adamw": p2_res["arm2_mup_phys_lr_adamw"]["lyap_4blk_eps005"],
            "lyap_mup_muon": p2_res["arm3_mup_hybrid_muon"]["lyap_4blk_eps005"],
        },
        extra={
            "part2_winner": best_arm_name,
            "summary_json": "cloud_lab/results/round13_theory_filters/exp26c_spinor_mup_muon_lr.json",
        },
    )
    rp = os.path.join(out_dir, "exp26c_spinor_mup_muon_lr.result_v2.json")
    save_receipt_v2(rec, rp)
    ok, errs = validate_receipt_v2(rp)
    assert ok and not errs, f"Receipt validation failed: {errs}"
    print(f"\n=== [Exp 26C DONE in {tot_wall}s] Winner={best_arm_name} | Receipt VALID -> {rp} ===", flush=True)


if __name__ == "__main__":
    main()
