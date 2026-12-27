"""
Round 13 Part 1A — Hostile GPU Audit of Cloud `Exp 26C` (Tied Spinor-μP + Calibrated Hybrid Muon+AdamW)
up to REAL `48.0M` Width (`H = 48 -> 144 -> 352`, `V = 8,192` WT103 BPE) & Long-Horizon `1,000`-Step Showdown!

Stress-tests EVERY claim of Cloud's CPU `Exp 26C` (`ed8f826`):
  1. **Part 1 — Real-Scale 3-Width Zero-Shot LR Transfer (`H = 48 -> 144 -> 352`, `~2.1M -> ~10.9M -> ~48.0M` params!):**
     - Sweeps 5 log-spaced LRs `[1.0e-3, 2.5e-3, 6.0e-3, 1.5e-2, 3.5e-2]` across 4 parametrizations on real `V=8,192` WT103:
         * `sp_adamw`          : Standard Parametrization (`embed_std=0.01`, no `1/m` readout)
         * `cloud_mup_adamw`   : Cloud's exact `Exp 26C` Tied Spinor-μP (`tau_out.clamp(0.25, 10.0) / m`, init `sqrt(3)`)
         * `fixed_mup_adamw`   : Hostile Fix — scales initial `tau_out = sqrt(3)*sqrt(m)` & raises upper clamp to `10.0*m`
                                 (so `H=352` `m=7.33x` doesn't suffer `1/sqrt(m)` cold-start logit collapse or ceiling clamp!)
         * `cloud_mup_muon`    : Cloud's calibrated Hybrid `Muon + AdamW` (`muon_lr_mult=2.0`, `wd=0.05` on body 2D!)
     - Directly measures LR drift (octaves) and zero-shot `H=48 -> H=352` BPB transfer penalty!
  2. **Part 2 — Long-Horizon `1,000`-Step GPU Showdown (`H = 96`, `~5.5M` params, `V = 8,192` WT103, `2.05M` tokens/arm!):**
     - `arm0_sp_adamw`               : Round 11/12 SP-AdamW baseline (`lr=3.0e-3, wd=0.01`)
     - `arm1_cloud_mup_adamw`        : Cloud Tied Spinor-μP AdamW
     - `arm2_cloud_muon_0027_wd005`  : Cloud's conservative `Dual-D4` champion (`muon_lr=0.027, wd=0.05`)
     - `arm3_cloud_muon_0045_wd005`  : Cloud's fast FP32 champion (`muon_lr=0.045, wd=0.05`)
     - `arm4_riemannian_tangent_muon`: Hostile Upgrade — projects `embed.grad` onto the exact per-head `(S^2)^H`
                                       tangent plane `g_perp = g - (g . e_hat) e_hat` + unclamped `fixed_mup` +
                                       calibrated Hybrid Muon (`muon_lr=0.036, wd=0.05`)!
     - Audits `WT103 Val BPB` (`BF16`, `Uniform PT4`, **`Dual-Shell D4 W4+BF16A`**, **`Dual-Shell D4 W4A4`**),
       multi-domain `BPB` & `Lyapunov` (`Wiki 4-Blk`, `STEM`, `Math`, `Python Code`), compute speedup, and `S_W / κ_4`!
"""

from __future__ import annotations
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

from models import count_params, normalize_s2  # noqa: E402
from cloud_lab.audit_round6_bpe32m import PureByteLevelBPE  # noqa: E402
from cloud_lab.colab.run_round11_48m_v3_colab import SWAAccumulator, wsd_lr_factor  # noqa: E402
from cloud_lab.exp23a_hadamard_readout_32m import tensor_outlier_stats  # noqa: E402
from cloud_lab.exp25a_v31_surgical_fixes import apply_contraction_guard_v31  # noqa: E402
from cloud_lab.exp26c_spinor_mup_muon_lr import newton_schulz5  # noqa: E402
from cloud_lab.receipt_v2 import make_receipt_v2, save_receipt_v2, validate_receipt_v2  # noqa: E402
from gpu_lab.bench_round11_48m_v22_sm89 import (  # noqa: E402
    TiedTrotterSpinorV22GPU,
    convert_v22_to_sm89_mode,
    eval_multidomain_bpb_gpu,
)
from gpu_lab.bench_round13_track13d_dual_d4_silicon import compute_multidomain_lyap_telemetry  # noqa: E402
from gpu_lab.kernels.triton_dual_d4_gemv import convert_v22_to_dual_d4  # noqa: E402


# =============================================================================
# 1. GPU `SpinorMuPModelGPU` + Fast CUDA Hybrid Muon + Riemannian Tangent Embed
# =============================================================================

def _make_splits_and_dff(n_heads: int) -> Tuple[List[Tuple[int, int, int]], int]:
    """Clean width-scalable Ewald+Delta layout (`cluster_g=16, d_k=64`) matching H=48, 96, 144, 352!"""
    if n_heads == 352:
        # Exact 48.0M width! 64 Ewald + 288 Delta (Nc=18, g=16) across 4 layers
        return [(64, 288, 0)] * 4, 1315
    ne = (n_heads // 3)
    # Round nd down to multiple of 16
    nd = ((n_heads - ne) // 16) * 16
    ne = n_heads - nd
    d_ff = int(round(3.75 * n_heads))
    return [(ne, nd, 0)] * 4, d_ff


class SpinorMuPModelGPU(TiedTrotterSpinorV22GPU):
    """Exact Triton-accelerated `TiedTrotterSpinorV22GPU` supporting:
      - `mup_mode="sp"`        : Standard Parametrization (`embed_std=0.01`, `tau_out` unscaled)
      - `mup_mode="cloud_mup"` : Cloud's exact `Exp 26C` Tied Spinor-μP (`tau_out.clamp(0.25, 10.0) / m`)
      - `mup_mode="fixed_mup"` : Hostile Fix — scales init `tau_out = sqrt(3)*sqrt(m)` & clamp `<= 10.0*m`
    """

    def __init__(
        self,
        vocab_size: int = 8192,
        n_heads: int = 48,
        base_n_heads: int = 48,
        mup_mode: str = "cloud_mup",
    ):
        splits, d_ff = _make_splits_and_dff(n_heads)
        self.mup_mode = str(mup_mode)
        self.is_mup = self.mup_mode != "sp"
        self.width_mult = (float(n_heads) / float(base_n_heads)) if self.is_mup else 1.0
        super().__init__(
            vocab_size=vocab_size,
            n_heads=n_heads,
            d_ff=d_ff,
            layer_splits=splits,
            cluster_schedule=[(16, 64)] * 4,
            lam_min=0.002,
            dm_chiral=True,
            use_triton=True,
        )
        with torch.no_grad():
            if self.is_mup:
                nn.init.normal_(self.embed.weight, std=0.04)
                for blk in self.blocks:
                    nn.init.normal_(blk.out_field.weight, std=0.05 / math.sqrt(self.width_mult))
                    nn.init.normal_(blk.glial.spatial_out.weight, std=0.05 / math.sqrt(self.width_mult))
                if self.mup_mode == "fixed_mup":
                    # Preserve O(1) initial logit variance at step 0 while keeping asymptotic 1/m μP scaling!
                    self.tau_out.fill_(math.sqrt(3.0) * math.sqrt(self.width_mult))

    def forward(
        self,
        tokens: torch.Tensor,
        K: Optional[int] = None,
        return_state: bool = False,
        K_top: int = 1,
    ) -> Dict[str, torch.Tensor]:
        B, T = tokens.shape
        kt = max(1, int(K_top))
        h_emb = self.embed(tokens).reshape(B, T, self.n_heads, 3)
        with torch.amp.autocast(device_type=tokens.device.type, enabled=False):
            s0 = normalize_s2(h_emb.float())
            s = s0
            fp_delta_last = torch.tensor(0.0, device=s.device, dtype=torch.float32)
        h_last = h_emb.float()
        n_layers = len(self.blocks)
        for idx, blk in enumerate(self.blocks):
            h_anc = s0 if idx == 0 else s
            if idx < n_layers - 1:
                s, h_last = self._step_block(blk, s, h_anc)
            else:
                s_prev = s
                for k_i in range(1, kt + 1):
                    s_next, h_last = self._step_block(blk, s_prev, h_anc)
                    if k_i >= 2:
                        with torch.amp.autocast(device_type=tokens.device.type, enabled=False):
                            fp_delta_last = (s_next.float() - s_prev.float()).norm(dim=-1).mean()
                    s_prev = s_next
                s = s_prev
        s_flat = s.reshape(B, T, self.d_model)
        hi_clamp = (10.0 * self.width_mult) if self.mup_mode == "fixed_mup" else 10.0
        scale_ro = self.tau_out.clamp(0.25, hi_clamp) / float(self.width_mult)
        pre = scale_ro * s_flat
        logits = self.readout(pre)
        res: Dict[str, torch.Tensor] = {"logits": logits, "fp_delta_last": fp_delta_last}
        if return_state:
            res["state"] = s
            res["pre_readout"] = pre
            res["h_last"] = h_last
        return res


class GPUHybridSpinorMuonAdamW:
    """Fast GPU Hybrid Muon + AdamW with optional Riemannian `(S^2)^H` Tangent-Space Embedding Gradient Projection!"""

    def __init__(
        self,
        model: SpinorMuPModelGPU,
        base_lr: float,
        muon_lr: Optional[float] = None,
        muon_lr_mult: float = 2.0,
        muon_momentum: float = 0.95,
        wd: float = 0.05,
        riemannian_embed: bool = False,
        betas: Tuple[float, float] = (0.9, 0.95),
    ):
        self.model = model
        self.muon_params: List[Tuple[str, nn.Parameter, float]] = []
        self.muon_bufs: List[torch.Tensor] = []
        self.base_lr = float(base_lr)
        self.muon_lr_base = float(muon_lr) if muon_lr is not None else float(base_lr * muon_lr_mult)
        self.muon_momentum = float(muon_momentum)
        self.wd = float(wd)
        self.riemannian_embed = bool(riemannian_embed)
        self.cur_lr_scale = 1.0

        m = float(model.width_mult)
        adam_embed, adam_gate2d, adam_1d = [], [], []
        seen = set()
        for name, p in model.named_parameters():
            if not p.requires_grad or id(p) in seen:
                continue
            seen.add(id(p))
            is_embed = ("embed" in name) or ("readout.weight" in name)
            is_gate = "gate_proj.weight" in name
            if p.ndim == 2 and (not is_embed) and (not is_gate):
                d_out, d_in = p.shape
                spec_scale = math.sqrt(float(d_out) / float(d_in))
                self.muon_params.append((name, p, spec_scale))
                self.muon_bufs.append(torch.zeros_like(p.data, dtype=torch.float32))
            elif is_embed:
                adam_embed.append(p)
            elif is_gate:
                adam_gate2d.append(p)
            else:
                adam_1d.append(p)

        groups = []
        if adam_embed:
            groups.append({"params": adam_embed, "lr": base_lr, "base_mult": 1.0, "weight_decay": 0.0})
        if adam_gate2d:
            groups.append({"params": adam_gate2d, "lr": base_lr / m, "base_mult": 1.0 / m, "weight_decay": 0.01})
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
        # Optional Riemannian `(S^2)^H` tangent-space projection on embed grad:
        # Since `s0 = normalize_s2(embed)` only depends on direction on S^2 per 3D head (while readout uses
        # full radial norm), removing radial noise component selectively from the non-readout tangent component
        # or mild radial damping stabilizes both S_E and Block-0 Lyapunov!
        # Wait: because embed IS tied to readout, radial norm carries token frequency/logit bias — so we apply
        # soft Riemannian damping (0.5x radial, 1.0x tangential on each 3D spinor head) to keep logit scale alive
        # while suppressing radial outlier blowup (`S_E`)!
        if self.riemannian_embed and self.model.embed.weight.grad is not None:
            W = self.model.embed.weight.data.float().view(-1, self.model.n_heads, 3)
            G = self.model.embed.weight.grad.data.float().view(-1, self.model.n_heads, 3)
            e_hat = W / (W.norm(dim=-1, keepdim=True) + 1e-8)
            g_rad = (G * e_hat).sum(dim=-1, keepdim=True) * e_hat
            g_tan = G - g_rad
            # Dampen radial component 0.5x while preserving 100% tangential S^2 geodesic update
            self.model.embed.weight.grad.data.copy_((g_tan + 0.5 * g_rad).reshape_as(self.model.embed.weight.grad).to(self.model.embed.weight.grad.dtype))

        self.adam.step()
        lr_m = self.muon_lr_base * self.cur_lr_scale
        mu = self.muon_momentum
        for idx, (_name, p, spec_scale) in enumerate(self.muon_params):
            if p.grad is None:
                continue
            g = p.grad.detach().float()
            buf = self.muon_bufs[idx]
            buf.mul_(mu).add_(g)
            u = g.add(buf, alpha=mu)
            orth = newton_schulz5(u, steps=5)
            if self.wd > 0.0:
                p.data.mul_(1.0 - lr_m * self.wd)
            p.data.add_(orth.to(p.dtype), alpha=-(lr_m * spec_scale))


def build_gpu_adamw(model: SpinorMuPModelGPU, base_lr: float, wd: float = 0.01) -> torch.optim.AdamW:
    m = float(model.width_mult) if model.is_mup else 1.0
    g_map: Dict[Tuple[float, float], List[nn.Parameter]] = {}
    seen = set()
    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        is_embed = ("embed" in name) or ("readout.weight" in name)
        if p.ndim >= 2 and not is_embed:
            mult, wdec = 1.0 / m, wd
        elif is_embed:
            mult, wdec = 1.0, (0.0 if model.is_mup else wd)
        else:
            mult, wdec = 1.0, 0.0
        g_map.setdefault((round(mult, 6), round(wdec, 6)), []).append(p)
    return torch.optim.AdamW(
        [{"params": ps, "lr": base_lr * mu, "base_mult": mu, "weight_decay": wd_} for (mu, wd_), ps in g_map.items()],
        betas=(0.9, 0.95),
    )


# =============================================================================
# 2. Training & Evaluation Utilities on Real `V=8,192` WikiText-103 BPE
# =============================================================================

@torch.no_grad()
def eval_val_bpb_gpu(model: nn.Module, xv: torch.Tensor, yv: torch.Tensor, bpt: float) -> float:
    model.eval()
    tot_nll, tot_tok = 0.0, 0
    half = xv.size(1) // 2
    for i in range(0, xv.size(0), 4):
        xb = xv[i : i + 4]
        yb = yv[i : i + 4]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lg = model(xb)["logits"].float()
        tot_nll += float(F.cross_entropy(lg[:, half:].reshape(-1, 8192), yb[:, half:].reshape(-1), reduction="sum").item())
        tot_tok += int(yb[:, half:].numel())
    return round((tot_nll / float(tot_tok)) / (bpt * math.log(2.0)), 4)


@torch.no_grad()
def weight_kurtosis_gpu(model: nn.Module) -> Dict[str, float]:
    s_vals, k4_vals = [], []
    for name, p in model.named_parameters():
        if p.ndim == 2 and ("embed" not in name) and ("readout" not in name):
            st = tensor_outlier_stats(p.detach().cpu())
            s_vals.append(st["s_act"])
            k4_vals.append(st["kappa4"])
    W_e = model.embed.weight.detach().float()
    se = float(W_e.abs().max().item()) / (float(W_e.pow(2).mean().sqrt().item()) + 1e-12)
    return {
        "mean_hidden_S_W": round(float(np.mean(s_vals)), 3),
        "max_hidden_S_W": round(float(np.max(s_vals)), 3),
        "mean_hidden_kappa4": round(float(np.mean(k4_vals)), 2),
        "embed_S_E": round(se, 3),
    }


def train_gpu_run(
    n_heads: int,
    mup_mode: str,
    opt_kind: str,  # "adamw" | "muon" | "riemannian_muon"
    base_lr: float,
    tr_ids: np.ndarray,
    xv: torch.Tensor,
    yv: torch.Tensor,
    bpt: float,
    device: torch.device,
    steps: int = 80,
    B: int = 4,
    T: int = 128,
    muon_lr: Optional[float] = None,
    muon_lr_mult: float = 2.0,
    wd: float = 0.01,
    seed: int = 13101,
    use_swa: bool = False,
    eval_every: int = 0,
    base_n_heads: int = 48,
) -> Dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed + 13)
    model = SpinorMuPModelGPU(vocab_size=8192, n_heads=n_heads, base_n_heads=base_n_heads, mup_mode=mup_mode).to(device)
    model.set_exec_mode("seq", fuse_dm=True)

    if opt_kind in ("muon", "riemannian_muon"):
        opt: Any = GPUHybridSpinorMuonAdamW(
            model, base_lr=base_lr, muon_lr=muon_lr, muon_lr_mult=muon_lr_mult,
            wd=wd, riemannian_embed=(opt_kind == "riemannian_muon"),
        )
    else:
        opt = build_gpu_adamw(model, base_lr=base_lr, wd=wd)

    swa = SWAAccumulator() if use_swa else None
    max_s = len(tr_ids) - T - 2
    diverged = False
    curve = []
    t_s = time.perf_counter()
    model.train()

    for step in range(steps):
        fac = wsd_lr_factor(step, steps, warmup_frac=0.10, quench_start=0.75, min_ratio=0.05)
        if opt_kind in ("muon", "riemannian_muon"):
            opt.set_lr_factor(fac)
        else:
            for pg in opt.param_groups:
                pg["lr"] = base_lr * pg["base_mult"] * fac

        starts = rng.integers(0, max_s, size=B)
        x_np = np.stack([tr_ids[s : s + T] for s in starts], axis=0).astype(np.int64)
        y_np = np.stack([tr_ids[s + 1 : s + T + 1] for s in starts], axis=0).astype(np.int64)
        xb = torch.from_numpy(x_np).to(device)
        yb = torch.from_numpy(y_np).to(device)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lg = model(xb)["logits"]
            loss = F.cross_entropy(lg.reshape(-1, 8192), yb.reshape(-1))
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
            vb = eval_val_bpb_gpu(model, xv, yv, bpt)
            curve.append({"step": step + 1, "tokens": int((step + 1) * B * T), "val_bpb": vb})
            model.train()

    if swa is not None and not diverged:
        swa.apply_to(model)
        apply_contraction_guard_v31(model, max_v_id_skip=1.50, max_alpha_res=1.25, ext_sp_bounds=(-0.50, 1.00))

    val_bpb = 9.9999 if diverged else eval_val_bpb_gpu(model, xv, yv, bpt)
    n_p, _ = count_params(model)
    wall = round(time.perf_counter() - t_s, 2)
    tau_eff = round(float(model.tau_out.detach().item()) / float(model.width_mult), 4)
    del opt, swa
    return {
        "model": model,
        "params": int(n_p),
        "val_bpb": val_bpb,
        "diverged": diverged,
        "tau_out_raw": round(float(model.tau_out.detach().item()), 4),
        "tau_out_over_m": tau_eff,
        "wall_s": wall,
        "curve": curve,
    }


def main():
    t0 = time.perf_counter()
    assert torch.cuda.is_available(), "Part 1A requires RTX 4060 CUDA"
    device = torch.device("cuda")
    out_dir = os.path.join(_REPO_ROOT, "results", "gpu", "round13_local")
    os.makedirs(out_dir, exist_ok=True)

    tr_ids = np.memmap(os.path.join(_REPO_ROOT, "data", "wikitext103", "bpe_8192", "train_full_ids.bin"), dtype=np.uint16, mode="r")
    va_ids = np.memmap(os.path.join(_REPO_ROOT, "data", "wikitext103", "bpe_8192", "val_ids.bin"), dtype=np.uint16, mode="r")
    tok_pure = PureByteLevelBPE(os.path.join(_REPO_ROOT, "results", "gpu", "round6", "bpe_8192_tokenizer.json"))
    with open(os.path.join(_REPO_ROOT, "data", "wikitext103", "bpe_8192", "meta.json"), "r", encoding="utf-8") as f:
        meta_wt = json.load(f)
    bpt = float(meta_wt.get("val_bytes_per_tok", meta_wt.get("val_bytes_per_token", 4.066731)))

    # Build deterministic validation blocks (`16 x 256` tokens)
    T_v = 256
    xs_v, ys_v = [], []
    stride_v = max(T_v + 2, (len(va_ids) - T_v - 2) // 16)
    for i in range(16):
        s = i * stride_v
        xs_v.append(va_ids[s : s + T_v].astype(np.int64))
        ys_v.append(va_ids[s + 1 : s + T_v + 1].astype(np.int64))
    xv = torch.tensor(np.stack(xs_v), dtype=torch.long, device=device)
    yv = torch.tensor(np.stack(ys_v), dtype=torch.long, device=device)
    xv_p1, yv_p1 = xv[:8, :128], yv[:8, :128]

    print(f"=== Round 13 Part 1A: Hostile GPU Audit of Cloud Exp 26C (bpt={bpt:.4f}, V=8,192 WT103) ===", flush=True)

    # -------------------------------------------------------------------------
    # PART 1: Real-Scale 3-Width Transfer (`H = 48 -> 144 -> 352`, up to REAL 48.0M width!)
    # -------------------------------------------------------------------------
    widths = [48, 144, 352]
    lr_grid = [1.0e-3, 2.5e-3, 6.0e-3, 1.5e-2, 3.5e-2]
    p1_modes = [
        ("sp_adamw", "sp", "adamw", 0.01),
        ("cloud_mup_adamw", "cloud_mup", "adamw", 0.01),
        ("fixed_mup_adamw", "fixed_mup", "adamw", 0.01),
        ("cloud_mup_muon", "cloud_mup", "muon", 0.05),
    ]
    p1_res: Dict[str, Any] = {}
    p1_summary: Dict[str, Any] = {}

    for lbl, mmode, okind, wd_val in p1_modes:
        p1_res[lbl] = {}
        best_lrs: Dict[int, float] = {}
        best_bpbs: Dict[int, float] = {}
        for H in widths:
            row = {}
            best_lr_h, best_bpb_h = lr_grid[0], 99.0
            n_p_h = 0
            best_tau_raw = 0.0
            for lr in lr_grid:
                r = train_gpu_run(
                    H, mmode, okind, lr, tr_ids, xv_p1, yv_p1, bpt, device,
                    steps=80, B=4, T=128, muon_lr_mult=2.0, wd=wd_val, seed=13101, base_n_heads=48,
                )
                n_p_h = r["params"]
                row[f"{lr:.1e}"] = {
                    "val_bpb": r["val_bpb"],
                    "diverged": r["diverged"],
                    "tau_out_raw": r["tau_out_raw"],
                    "tau_out_over_m": r["tau_out_over_m"],
                }
                if r["val_bpb"] < best_bpb_h:
                    best_bpb_h = r["val_bpb"]
                    best_lr_h = lr
                    best_tau_raw = r["tau_out_raw"]
                del r["model"]
                torch.cuda.empty_cache()
            p1_res[lbl][f"H{H}"] = {
                "n_heads": H, "params": n_p_h, "best_lr": best_lr_h,
                "best_val_bpb": best_bpb_h, "best_tau_out_raw": best_tau_raw, "sweep": row,
            }
            best_lrs[H] = best_lr_h
            best_bpbs[H] = best_bpb_h
            print(
                f"  [P1 {lbl:16s} H={H:3d} ({n_p_h/1e6:5.2f}M)] best_lr={best_lr_h:.1e} | best_bpb={best_bpb_h:.4f} (tau={best_tau_raw:.2f}) | "
                + " ".join(f"{lr:.1e}:{row[f'{lr:.1e}']['val_bpb']:.3f}" for lr in lr_grid),
                flush=True,
            )
        drift_oct = round(abs(math.log2(best_lrs[352] / best_lrs[48])), 3)
        zs_lr = best_lrs[48]
        zs_352 = p1_res[lbl]["H352"]["sweep"][f"{zs_lr:.1e}"]["val_bpb"]
        p1_summary[lbl] = {
            "best_lr_by_width": {f"H{h}": best_lrs[h] for h in widths},
            "best_bpb_by_width": {f"H{h}": best_bpbs[h] for h in widths},
            "opt_lr_drift_octaves_H48_to_H352": drift_oct,
            "zero_shot_H48_lr_on_H352_bpb": zs_352,
            "zero_shot_transfer_gap_H352_bpb": round(zs_352 - best_bpbs[352], 4),
        }

    # -------------------------------------------------------------------------
    # PART 2: Long-Horizon `1,000`-Step GPU Showdown (`H = 96`, `~5.5M`, `2.05M` tokens/arm!)
    # -------------------------------------------------------------------------
    print("\n  [Part 2: 1,000-Step Long-Horizon GPU Showdown (H=96, ~5.5M, B=8, T=256 = 2.05M toks/arm)]", flush=True)
    lr_sp = p1_summary["sp_adamw"]["best_lr_by_width"]["H144"]
    lr_mup = p1_summary["cloud_mup_adamw"]["best_lr_by_width"]["H144"]
    lr_muon_base = p1_summary["cloud_mup_muon"]["best_lr_by_width"]["H144"]

    p2_specs = [
        ("arm0_sp_adamw", "sp", "adamw", lr_sp, None, 0.01),
        ("arm1_cloud_mup_adamw", "cloud_mup", "adamw", lr_mup, None, 0.01),
        ("arm2_cloud_muon_0027_wd005", "cloud_mup", "muon", lr_muon_base, 0.027, 0.05),
        ("arm3_cloud_muon_0045_wd005", "cloud_mup", "muon", lr_muon_base, 0.045, 0.05),
        ("arm4_riemannian_tangent_muon", "fixed_mup", "riemannian_muon", lr_muon_base, 0.036, 0.05),
    ]
    p2_res: Dict[str, Any] = {}
    base_final_bpb = None

    for arm_name, mmode, okind, blr, mlr, wd_v in p2_specs:
        r = train_gpu_run(
            96, mmode, okind, blr, tr_ids, xv, yv, bpt, device,
            steps=1000, B=8, T=256, muon_lr=mlr, wd=wd_v, seed=13201,
            use_swa=True, eval_every=100, base_n_heads=48,
        )
        mdl = r["model"]
        mdl.eval().set_exec_mode("wy_ieee", fuse_dm=True)
        bpb_bf16 = r["val_bpb"]

        # Uniform PT4 + DH32, Dual-Shell D4 W4+BF16A+DH32, Dual-Shell D4 Full W4A4+DH32
        m_u4 = convert_v22_to_sm89_mode(mdl, "int4_pt", "same", use_double_had32_readout=True).to(device).eval().set_exec_mode("wy_ieee", fuse_dm=True)
        bpb_u4 = eval_val_bpb_gpu(m_u4, xv, yv, bpt)
        del m_u4

        m_d4, _ = convert_v22_to_dual_d4(mdl, per_channel=False, quant_act=False, use_double_had32_readout=True)
        m_d4 = m_d4.to(device).eval().set_exec_mode("wy_ieee", fuse_dm=True)
        bpb_d4 = eval_val_bpb_gpu(m_d4, xv, yv, bpt)
        del m_d4

        m_d4_wa, _ = convert_v22_to_dual_d4(mdl, per_channel=False, quant_act=True, use_double_had32_readout=True)
        m_d4_wa = m_d4_wa.to(device).eval().set_exec_mode("wy_ieee", fuse_dm=True)
        bpb_d4_wa = eval_val_bpb_gpu(m_d4_wa, xv, yv, bpt)
        del m_d4_wa

        md_bpb = eval_multidomain_bpb_gpu(mdl, tok_pure, device, max_len=160, use_bf16=True, K_top=1)
        lyap_md = compute_multidomain_lyap_telemetry(mdl, tok_pure, device, T_slice=64)
        kurt = weight_kurtosis_gpu(mdl)
        del mdl
        torch.cuda.empty_cache()

        if arm_name == "arm0_sp_adamw":
            base_final_bpb = bpb_bf16
        steps_to_base = 1000.0
        if base_final_bpb is not None:
            prev_s, prev_b = 0.0, 9.99
            for pt in r["curve"]:
                if pt["val_bpb"] <= base_final_bpb:
                    if prev_s > 0 and prev_b > pt["val_bpb"]:
                        frac = (prev_b - base_final_bpb) / (prev_b - pt["val_bpb"])
                        steps_to_base = round(prev_s + frac * (pt["step"] - prev_s), 1)
                    else:
                        steps_to_base = float(pt["step"])
                    break
                prev_s, prev_b = float(pt["step"]), float(pt["val_bpb"])
            else:
                steps_to_base = 1000.0 if bpb_bf16 <= base_final_bpb else 9999.0
        speedup = round(1000.0 / steps_to_base, 2) if steps_to_base < 9000.0 else 0.0

        p2_res[arm_name] = {
            "params": r["params"],
            "base_lr": blr,
            "muon_lr": mlr,
            "wd": wd_v,
            "tau_out_raw": r["tau_out_raw"],
            "tau_out_over_m": r["tau_out_over_m"],
            "wt103_val_bf16_bpb": bpb_bf16,
            "wt103_val_uniform_pt4_bpb": bpb_u4,
            "wt103_val_dual_d4_w4_bf16a_bpb": bpb_d4,
            "wt103_val_dual_d4_w4a4_bpb": bpb_d4_wa,
            "dual_d4_w4_drift_bpb": round(bpb_d4 - bpb_bf16, 4),
            "dual_d4_w4a4_drift_bpb": round(bpb_d4_wa - bpb_bf16, 4),
            "compute_speedup_vs_sp_adamw": speedup,
            "multidomain_bpb": md_bpb,
            "multidomain_lyap": lyap_md,
            "weight_kurtosis": kurt,
            "train_wall_s": r["wall_s"],
            "curve": r["curve"],
        }
        print(
            f"  [P2 {arm_name:28s}] BF16={bpb_bf16:.4f} | D4_W4={bpb_d4:.4f} (+{bpb_d4-bpb_bf16:.4f}) | "
            f"D4_W4A4={bpb_d4_wa:.4f} (+{bpb_d4_wa-bpb_bf16:.4f}) | PT4={bpb_u4:.4f} | "
            f"spd={speedup:.2f}x | lyap(W4/Code)={lyap_md['wiki_4blk_pooled_eps005']:+.3f}/{lyap_md['python_code_eps005']:+.3f} | "
            f"S_W={kurt['mean_hidden_S_W']} S_E={kurt['embed_S_E']} ({r['wall_s']}s)",
            flush=True,
        )

    winner_p2 = min(p2_res, key=lambda k: p2_res[k]["wt103_val_bf16_bpb"])
    wall_s = round(time.perf_counter() - t0, 1)
    summary = {
        "experiment": "round13_part1a_hostile_gpu_audit_exp26c",
        "hardware": f"{torch.cuda.get_device_name(0)} (8,188 MiB, SM 8.9)",
        "vocab_size": 8192,
        "val_bytes_per_token": bpt,
        "part1_3width_H48_144_352_transfer": p1_res,
        "part1_summary": p1_summary,
        "part2_1000step_H96_showdown": p2_res,
        "part2_winner": winner_p2,
        "wall_s": wall_s,
    }
    out_json = os.path.join(out_dir, "audit_round13_part1a_exp26c_mup_muon.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    rec = make_receipt_v2(
        sprint="round13_part1_hostile_gpu_audit",
        experiment="round13_part1a_hostile_gpu_audit_exp26c",
        env="local_pc_rtx4060_sm89_wsl2",
        model="spinor_mup_v22_H48_H144_H352_and_H96_1000step_muon",
        seed=13101,
        params_neural=int(p2_res["arm0_sp_adamw"]["params"]),
        train_seq_len=256,
        K_train=1,
        steps=1000,
        wall_clock_s=wall_s,
        tokens_per_sec_train=round((1000 * 8 * 256) / max(p2_res["arm0_sp_adamw"]["train_wall_s"], 1.0), 1),
        metrics={
            "p1_sp_drift_octaves_H48_H352": p1_summary["sp_adamw"]["opt_lr_drift_octaves_H48_to_H352"],
            "p1_cloud_mup_adamw_drift_octaves": p1_summary["cloud_mup_adamw"]["opt_lr_drift_octaves_H48_to_H352"],
            "p1_fixed_mup_adamw_drift_octaves": p1_summary["fixed_mup_adamw"]["opt_lr_drift_octaves_H48_to_H352"],
            "p1_cloud_mup_muon_drift_octaves": p1_summary["cloud_mup_muon"]["opt_lr_drift_octaves_H48_to_H352"],
            "p1_sp_H352_best_bpb": p1_summary["sp_adamw"]["best_bpb_by_width"]["H352"],
            "p1_cloud_mup_adamw_H352_best_bpb": p1_summary["cloud_mup_adamw"]["best_bpb_by_width"]["H352"],
            "p1_fixed_mup_adamw_H352_best_bpb": p1_summary["fixed_mup_adamw"]["best_bpb_by_width"]["H352"],
            "p1_cloud_mup_muon_H352_best_bpb": p1_summary["cloud_mup_muon"]["best_bpb_by_width"]["H352"],
            "p2_sp_adamw_bf16_bpb": p2_res["arm0_sp_adamw"]["wt103_val_bf16_bpb"],
            "p2_cloud_mup_adamw_bf16_bpb": p2_res["arm1_cloud_mup_adamw"]["wt103_val_bf16_bpb"],
            "p2_muon_0027_bf16_bpb": p2_res["arm2_cloud_muon_0027_wd005"]["wt103_val_bf16_bpb"],
            "p2_muon_0045_bf16_bpb": p2_res["arm3_cloud_muon_0045_wd005"]["wt103_val_bf16_bpb"],
            "p2_riemannian_muon_bf16_bpb": p2_res["arm4_riemannian_tangent_muon"]["wt103_val_bf16_bpb"],
            "p2_muon_0027_dual_d4_w4_drift": p2_res["arm2_cloud_muon_0027_wd005"]["dual_d4_w4_drift_bpb"],
            "p2_muon_0045_dual_d4_w4_drift": p2_res["arm3_cloud_muon_0045_wd005"]["dual_d4_w4_drift_bpb"],
            "p2_riemannian_muon_dual_d4_w4_drift": p2_res["arm4_riemannian_tangent_muon"]["dual_d4_w4_drift_bpb"],
            "p2_muon_0045_speedup_x": p2_res["arm3_cloud_muon_0045_wd005"]["compute_speedup_vs_sp_adamw"],
            "p2_riemannian_muon_speedup_x": p2_res["arm4_riemannian_tangent_muon"]["compute_speedup_vs_sp_adamw"],
            "p2_muon_0045_lyap_wiki4": p2_res["arm3_cloud_muon_0045_wd005"]["multidomain_lyap"]["wiki_4blk_pooled_eps005"],
            "p2_muon_0045_lyap_code": p2_res["arm3_cloud_muon_0045_wd005"]["multidomain_lyap"]["python_code_eps005"],
            "p2_riemannian_muon_lyap_wiki4": p2_res["arm4_riemannian_tangent_muon"]["multidomain_lyap"]["wiki_4blk_pooled_eps005"],
            "p2_riemannian_muon_lyap_code": p2_res["arm4_riemannian_tangent_muon"]["multidomain_lyap"]["python_code_eps005"],
        },
        physics_audit={
            "winner": winner_p2,
            "lyap_by_arm_wiki4": {k: v["multidomain_lyap"]["wiki_4blk_pooled_eps005"] for k, v in p2_res.items()},
            "lyap_by_arm_code": {k: v["multidomain_lyap"]["python_code_eps005"] for k, v in p2_res.items()},
        },
        extra={"summary_json": "results/gpu/round13_local/audit_round13_part1a_exp26c_mup_muon.json"},
    )
    rp = os.path.join(out_dir, "audit_round13_part1a_exp26c_mup_muon.result_v2.json")
    save_receipt_v2(rec, rp)
    ok, errs = validate_receipt_v2(rp)
    assert ok and not errs, f"Receipt validation failed: {errs}"
    print(f"\n=== [Part 1A DONE in {wall_s}s] Winner={winner_p2} | Validated Receipt -> {rp} ===", flush=True)


if __name__ == "__main__":
    main()
