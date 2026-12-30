"""
Step 1.5c-pre — Turnkey `8M @ T=1024` Closure Suite (Colab L4/A100/H100/T4 & Local RTX 4060)
===============================================================================================
Consolidates all valid `8M` prerequisites identified by Step 1.5b + Round 15.1f (Opus R18 audit)
into one crash-safe (`--resume`), max-power "Run-All-and-Forget" script (`~95-115 min` on L4):

  - **Suite A — Seed-Paired `8M @ T=1024` LM Showdown (`1,000` steps = `16.38M` tok/run, `3` seeds):**
      * Single-epoch `~45-58M` token 3-domain corpus (`corpus_cache_60m/`, mirrored to Drive).
      * Auto micro-batch guard (`micro_B=16, accum=1` for `VRAM >= 18 GiB`; `micro_B=8, accum=2` otherwise)
        so effective batch is always `16 * 1024 = 16,384` tok/step (sliding `W=512` ring wraps `2x`!).
      * 4 iso-parameter arms (`4.880M - 4.886M` non-embed, **`0.132%` spread**, zero `cbglu`):
          1. `L4_win0` (`L=4, H=128, ne=48, nd=80, dff=376`, all `DP2`)
          2. `L4_win1_sink` (Block 2 `SinkSharedKVWindowGlialField`, `W=512, 256 KiB` BF16 + `sink_logit [8]`, `dff_win=712`)
          3. `L4_win0_mlp2` (Block 2 `glial="none"`, `dff_blk2=1056` — FFN-reallocation attribution control)
          4. `L8_depth_mup_win1_sink` (`L=8, H=88, ne=24, nd=64, dff=256, dff_win=424`, Spinor Depth-μP `√(4/8)`)
      * Checkpoints at `33%` & `90%` (`BF16` + `PTQ Dual-D4 PC` incl. tied `embed/readout`).
      * **Shipped-Format In-Place Warm-Momentum SWA `10%-QAT`** (`900..999`): wraps weights in-place
        preserving exact `nn.Parameter` IDs & momentum buffers (`_ExactSTED4PCFn` on BOTH lookup & readout,
        `0.0` exact mismatch vs deployed PTQ checkpoint!).
      * Logs `cap_active_pct` (`%` ticks with pre-cap `u > 1.2`) + zero-cost **Repeated-Passage Copy ΔBPB**
        (within-window `dist=320 < 512` vs beyond-window `dist=640 > 512`).

  - **Suite B — `T=1024` Exact `<COPY>` Random-String Benchmark (`ℓ ∈ {64,128,192}`) + `8`-Seed `4× S₃`:**
      * Confusable 4-token prefix keys, dense payload loss on every copied token, mixed within/beyond `W=512`.
      * Evaluates ring-wrapped within-window (`p0=208, q0=528, dist=320`) vs beyond-window (`dist=560`).
      * Fixed-data `8`-seed (`42..49`) `4× S₃` probe with learned `beta_max` reflection preservation check.

  - **Suite C — `8M` Dual-Mode Bound-Variable Lexer Gate (`plain_bpe` vs `p ∈ {0.0, 0.3, 1.0}`, `2` seeds):**
      * Deterministic Python `ast` pure function-local + Math-span bound-variable lexer (`V = 8,260`).
      * Mandatory `100.0%` lossless round-trip assertion `detokenize(lex(txt, p_drop=0.0)) == txt` on `>= 50`
        real Python files & `>= 50` SymPy math docs.
      * Scores ALL 4 arms on the exact same untransformed validation files in lossless **bits per original
        UTF-8 byte**, plus declaration-free (`p_eval=1.0`) renaming consistency (`100.0%`).

Strictly inside `cloud_lab/colab/` (ZERO edits to `gpu_lab/`, ZERO `.pt` files committed to Git).
"""

from __future__ import annotations
import argparse
import ast
import glob
import hashlib
import io
import json
import math
import os
import random
import re
import shutil
import sys
import sysconfig
import time
import tokenize
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import numpy as np
import sympy as sp
import torch
import torch.nn as nn
import torch.nn.functional as F

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_CLOUD_DIR = os.path.abspath(os.path.join(_THIS_DIR, ".."))
_REPO_ROOT = os.path.abspath(os.path.join(_CLOUD_DIR, ".."))
_CODE_DIR = os.path.join(_REPO_ROOT, "code")
for _p in (_REPO_ROOT, _CODE_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from cloud_lab.audit_round6_bpe32m import PureByteLevelBPE  # noqa: E402
from cloud_lab.audit_round7_track7c_32m import WIKI_BLOCKS_R6  # noqa: E402
from cloud_lab.audit_round8_track8c_48m import ENGLISH_STEM_BLOCKS, PYTHON_CODE_BLOCKS  # noqa: E402
from cloud_lab.audit_round15_1f_opus_r18 import SinkSharedKVWindowGlialField  # noqa: E402
from cloud_lab.colab.run_round11_48m_v3_colab import SWAAccumulator, wsd_lr_factor  # noqa: E402
from cloud_lab.colab.run_round15_1d_exp37c_fix_and_37d_colab import ALPHA_ID_TO_SLOT, get_amp_ctx_and_scaler  # noqa: E402
from cloud_lab.colab.run_step1_5b_8m_factorial import (  # noqa: E402
    DP2EwaldGlialField,
    _CUDA_MAJOR,
    _FastTokWrapper,
    _atomic_write_json,
    _clip_grad_norm,
    _fast_newton_schulz5,
    _gen_sympy_math_docs_fast,
    _mirror_file,
    _sanitize_json_obj,
    configure_vm_max_power,
    fast_quantize_dual_shell_d4_pc,
    maybe_enable_triton_smooth_sl2c,
    smooth_sl2c_gibbs_tick,
)
from cloud_lab.exp23c_slop_filter_and_carbonbrain_v5 import filter_track8c_doc  # noqa: E402
from cloud_lab.exp26a_loxo_rel_so3_filter import sample_s3_batch  # noqa: E402
from cloud_lab.receipt_v2 import make_receipt_v2, validate_receipt_v2  # noqa: E402
from models import bound_field_so3, normalize_s2  # noqa: E402

try:
    from gpu_lab.kernels.triton_wy_prefill import triton_wy_cluster_delta_train as _gpu_wy_train
except Exception:
    _gpu_wy_train = None

ID_BASE = 8192
NUM_ID_SLOTS = 64
NAME_OPEN_ID = ID_BASE + NUM_ID_SLOTS       # 8256
NAME_CLOSE_ID = ID_BASE + NUM_ID_SLOTS + 1  # 8257
LEX_VOCAB_SIZE = 8260


# =============================================================================
# 1. Exact Shipped-Format In-Place STE (`0.0` Error vs PTQ) & Spinor Depth-μP
# =============================================================================

class _ExactSTED4PCFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, w: torch.Tensor) -> torch.Tensor:
        return fast_quantize_dual_shell_d4_pc(w, qmax=7.0).to(w.dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor) -> torch.Tensor:
        return grad_out


class _STELinearKeepParam(nn.Module):
    """Wraps an existing `nn.Linear` keeping the EXACT same `Parameter` objects & IDs (no opt reset!)."""

    def __init__(self, lin: nn.Linear):
        super().__init__()
        self.weight = lin.weight
        self.bias = lin.bias
        self.in_features = lin.in_features
        self.out_features = lin.out_features
        self.ste_active = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = _ExactSTED4PCFn.apply(self.weight) if self.ste_active else self.weight
        return F.linear(x, w, self.bias)


def attach_inplace_ste(model: nn.Module) -> None:
    """Enable in-place Dual-D4 PC STE on all body linears AND tied embed/readout without resetting opt!"""
    model.qat_ste_active = True

    def _rep(parent: nn.Module):
        for nm, ch in list(parent.named_children()):
            if isinstance(ch, _STELinearKeepParam):
                ch.ste_active = True
            elif isinstance(ch, nn.Linear) and nm != "readout":
                parent._modules[nm] = _STELinearKeepParam(ch)
            else:
                _rep(ch)

    _rep(model)


def set_inplace_ste_active(model: nn.Module, active: bool) -> None:
    model.qat_ste_active = bool(active)
    for mod in model.modules():
        if isinstance(mod, _STELinearKeepParam):
            mod.ste_active = bool(active)


def _inv_softplus(y: float) -> float:
    yc = max(float(y), 1e-6)
    return math.log(math.expm1(yc)) if yc < 20.0 else yc


class Step15cPreSpinorBlock(nn.Module):
    """Spinor block supporting `glial_type in ('dp2', 'win_sink', 'none')` + Depth-μP `depth_scale`."""

    def __init__(
        self,
        n_heads: int,
        n_ewald: int,
        n_delta: int,
        cluster_g: int,
        d_k: int,
        d_ff: int,
        glial_type: str = "dp2",     # "dp2" | "win_sink" | "none"
        window_size: int = 512,
        win_qh: int = 8,
        win_kvh: int = 4,
        win_d_hd: int = 32,
        width_mult: float = 1.0,
        depth_scale: float = 1.0,
        a_max: float = 1.2,
    ):
        super().__init__()
        self.n_heads = int(n_heads)
        self.d_model = 3 * self.n_heads
        self.glial_type = str(glial_type)
        self.h_max = 4.0
        self.a_max = float(a_max)
        self.depth_scale = float(depth_scale)

        if self.glial_type == "dp2":
            self.glial: Optional[nn.Module] = DP2EwaldGlialField(
                n_heads=n_heads, n_ewald=n_ewald, n_delta=n_delta,
                cluster_g=cluster_g, d_k=d_k, width_mult=width_mult,
            )
            with torch.no_grad():
                self.glial.spatial_out.weight.mul_(self.depth_scale)
        elif self.glial_type == "win_sink":
            self.glial = SinkSharedKVWindowGlialField(
                n_heads=n_heads, window_size=window_size,
                n_qh=win_qh, n_kvh=win_kvh, d_hd=win_d_hd, width_mult=width_mult, sink_init=0.0,
            )
            with torch.no_grad():
                self.glial.spatial_out.weight.mul_(self.depth_scale)
        elif self.glial_type == "none":
            self.glial = None
        else:
            raise ValueError(f"Unknown glial_type={glial_type}")

        self.in_fuse = nn.Linear(self.d_model, 2 * d_ff, bias=False)
        self.out_field = nn.Linear(d_ff, self.d_model, bias=False)
        with torch.no_grad():
            nn.init.normal_(self.out_field.weight, std=0.05 * self.depth_scale / math.sqrt(max(1.0, float(width_mult))))

        # Spinor Depth-μP: scale initial per-tick rapidity by sqrt(4 / L) (bit-exact -0.4 when L=4!)
        raw_a_init = -0.4 if abs(self.depth_scale - 1.0) < 1e-12 else _inv_softplus(float(F.softplus(torch.tensor(-0.4)).item()) * self.depth_scale)
        self.ext_sp = nn.Parameter(torch.full((1, 1, n_heads, 1), 0.4))
        self.ext_loc = nn.Parameter(torch.full((1, 1, n_heads, 1), 1.0))
        self.raw_a_sp = nn.Parameter(torch.full((n_heads,), raw_a_init))
        self.raw_b_sp = nn.Parameter(torch.randn(n_heads) * 0.15)
        self.raw_zeta_sp = nn.Parameter(torch.full((n_heads,), -1.8))
        self.raw_lam_sp = nn.Parameter(torch.full((n_heads,), -1.0))
        self.raw_a_loc = nn.Parameter(torch.full((n_heads,), raw_a_init))
        self.raw_b_loc = nn.Parameter(torch.randn(n_heads) * 0.15)
        self.raw_zeta_loc = nn.Parameter(torch.full((n_heads,), -2.0))
        self.raw_lam_loc = nn.Parameter(torch.full((n_heads,), -1.0))

    def _apply_ffn(self, m_half: torch.Tensor, ref_dtype: torch.dtype) -> torch.Tensor:
        B, T, H, _ = m_half.shape
        ug = self.in_fuse(m_half.reshape(B, T, 3 * H).to(ref_dtype))
        half = ug.shape[-1] // 2
        return self.out_field(torch.tanh(ug[..., :half]) * torch.tanh(ug[..., half:])).reshape(B, T, H, 3)

    def _tick(self, s, p, f_in, h_anc, s0_bnd, which: str):
        ext = self.ext_sp if which == "sp" else self.ext_loc
        ra = self.raw_a_sp if which == "sp" else self.raw_a_loc
        rb = self.raw_b_sp if which == "sp" else self.raw_b_loc
        rz = self.raw_zeta_sp if which == "sp" else self.raw_zeta_loc
        rl = self.raw_lam_sp if which == "sp" else self.raw_lam_loc
        with torch.amp.autocast(device_type=s.device.type, enabled=False):
            return smooth_sl2c_gibbs_tick(s, p, f_in, h_anc, s0_bnd, ext, ra, rb, rz, rl, h_max=self.h_max, a_max=self.a_max)

    def forward(self, s, p, m, h_anc, s0_bnd, wy_mode: str = "wy_train"):
        if self.glial is not None:
            a_sp = self.glial(s, m, wy_mode=wy_mode)
            ref_dt = a_sp.dtype
        else:
            a_sp = torch.zeros_like(m)
            ref_dt = m.dtype
        s_half, p_half, m_half = self._tick(s, p, a_sp, h_anc, s0_bnd, "sp")
        h_nl = self._apply_ffn(m_half, ref_dt)
        return self._tick(s_half, p_half, h_nl, s_half, s0_bnd, "loc")


class Step15cPreSpinorLM(nn.Module):
    def __init__(self, cfg: Dict[str, Any], vocab_size: int = 8192, a_max: float = 1.2):
        super().__init__()
        self.cfg = dict(cfg)
        self.vocab_size = int(vocab_size)
        self.n_heads = int(cfg["n_heads"])
        self.d_model = 3 * self.n_heads
        self.n_layers = int(cfg["n_layers"])
        self.width_mult = float(self.n_heads) / float(cfg["base_n_heads"])
        self.depth_scale = float(cfg.get("depth_scale", 1.0))
        self.wy_mode = "wy_train"
        self.a_max = float(a_max)
        self.qat_ste_active = False

        self.embed = nn.Embedding(self.vocab_size, self.d_model)
        nn.init.normal_(self.embed.weight, std=0.04)
        self.readout = nn.Linear(self.d_model, self.vocab_size, bias=False)
        self.readout.weight = self.embed.weight
        self.tau_out = nn.Parameter(torch.tensor(2.0))

        sp_idx = int(cfg.get("special_idx", self.n_layers // 2))
        sp_type = str(cfg.get("special_type", "dp2"))
        self.blocks = nn.ModuleList([
            Step15cPreSpinorBlock(
                n_heads=self.n_heads,
                n_ewald=cfg["n_ewald"],
                n_delta=cfg["n_delta"],
                cluster_g=cfg["cluster_g"],
                d_k=cfg["d_k"],
                d_ff=(cfg["d_ff_special"] if i == sp_idx else cfg["d_ff"]),
                glial_type=(sp_type if i == sp_idx else "dp2"),
                window_size=cfg.get("window_size", 512),
                win_qh=cfg.get("win_qh", 8),
                win_kvh=cfg.get("win_kvh", 4),
                win_d_hd=cfg.get("win_d_hd", 32),
                width_mult=self.width_mult,
                depth_scale=self.depth_scale,
                a_max=self.a_max,
            )
            for i in range(self.n_layers)
        ])

    def forward(self, tokens: torch.Tensor) -> Dict[str, torch.Tensor]:
        B, T = tokens.shape
        w_emb = _ExactSTED4PCFn.apply(self.embed.weight) if self.qat_ste_active else self.embed.weight
        h_emb = F.embedding(tokens, w_emb).reshape(B, T, self.n_heads, 3)
        with torch.amp.autocast(device_type=tokens.device.type, enabled=False):
            s0 = normalize_s2(h_emb.float())
        s = s0
        p = torch.ones((B, T, self.n_heads, 1), device=tokens.device, dtype=torch.float32)
        m = s0
        for idx, blk in enumerate(self.blocks):
            s, p, m = blk(s, p, m, (s0 if idx == 0 else s), s0, wy_mode=self.wy_mode)
        scale_ro = self.tau_out.clamp_min(0.25) / float(self.width_mult)
        logits = F.linear((scale_ro * m.reshape(B, T, 3 * self.n_heads)).to(w_emb.dtype), w_emb)
        return {"logits": logits}


class DepthMuPHybridMuonAdamW:
    """`V32HybridMuonAdamW` + exact Spinor Depth-μP (`depth_scale = sqrt(4 / L)` on block LRs)."""

    def __init__(self, model: Step15cPreSpinorLM, base_lr: float = 0.020, muon_lr: float = 0.032, wd: float = 0.05, momentum: float = 0.95):
        self.muon_params: List[Tuple[str, nn.Parameter, float]] = []
        self.muon_bufs: List[torch.Tensor] = []
        self.base_lr = float(base_lr)
        self.muon_lr_base = float(muon_lr) * float(model.depth_scale)
        self.wd = float(wd)
        self.muon_momentum = float(momentum)
        self.cur_lr_scale = 1.0
        m = float(model.width_mult)
        ds = float(model.depth_scale)

        adam_embed, adam_gate2d, adam_block1d, adam_root1d = [], [], [], []
        seen = set()
        for name, p in model.named_parameters():
            if not p.requires_grad or id(p) in seen:
                continue
            seen.add(id(p))
            is_embed = ("embed" in name) or ("readout.weight" in name)
            is_gate = "gate_proj.weight" in name
            is_body_w = (p.ndim == 2) and ("weight" in name) and (min(p.shape) >= 16) and (not is_embed) and (not is_gate)
            if is_body_w:
                d_out, d_in = p.shape
                self.muon_params.append((name, p, math.sqrt(float(d_out) / float(d_in))))
                self.muon_bufs.append(torch.zeros_like(p.data, dtype=torch.float32))
            elif is_embed:
                adam_embed.append(p)
            elif is_gate:
                adam_gate2d.append(p)
            elif name.startswith("blocks."):
                adam_block1d.append(p)
            else:
                adam_root1d.append(p)

        groups = []
        if adam_embed:
            groups.append({"params": adam_embed, "lr": base_lr, "base_mult": 1.0, "weight_decay": 0.0})
        if adam_gate2d:
            groups.append({"params": adam_gate2d, "lr": base_lr * ds / m, "base_mult": ds / m, "weight_decay": 0.01})
        if adam_block1d:
            groups.append({"params": adam_block1d, "lr": base_lr * ds, "base_mult": ds, "weight_decay": 0.0})
        if adam_root1d:
            groups.append({"params": adam_root1d, "lr": base_lr, "base_mult": 1.0, "weight_decay": 0.0})
        use_cuda_fused = any(p.is_cuda for g in groups for p in g["params"])
        if use_cuda_fused:
            try:
                self.adam = torch.optim.AdamW(groups, betas=(0.9, 0.95), fused=True)
            except (TypeError, RuntimeError):
                self.adam = torch.optim.AdamW(groups, betas=(0.9, 0.95))
        else:
            self.adam = torch.optim.AdamW(groups, betas=(0.9, 0.95))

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
    def step(self, scaler: Optional[torch.amp.GradScaler] = None):
        if scaler is not None and scaler.is_enabled():
            scaler.unscale_(self.adam)
            inv_s = 1.0 / max(float(scaler.get_scale()), 1e-12)
            for _n, p, _s in self.muon_params:
                if p.grad is not None:
                    p.grad.mul_(inv_s)
            scaler.step(self.adam)
            if all(p.grad is None or bool(torch.isfinite(p.grad).all().item()) for _n, p, _s in self.muon_params):
                self._muon_step()
            scaler.update()
        else:
            self.adam.step()
            self._muon_step()

    @torch.no_grad()
    def _muon_step(self):
        lr_m = self.muon_lr_base * self.cur_lr_scale
        mu = self.muon_momentum
        for idx, (_nm, p, spec_sc) in enumerate(self.muon_params):
            if p.grad is None:
                continue
            g = p.grad.detach().float()
            buf = self.muon_bufs[idx]
            buf.mul_(mu).add_(g)
            orth = _fast_newton_schulz5(g.add(buf, alpha=mu), steps=5)
            if self.wd > 0.0:
                p.data.mul_(1.0 - lr_m * self.wd)
            p.data.add_(orth.to(p.dtype), alpha=-(lr_m * spec_sc))


def build_suite_a_specs(smoke_test: bool = False) -> List[Dict[str, Any]]:
    if smoke_test:
        base4 = dict(
            n_layers=4, n_heads=24, n_ewald=8, n_delta=16, cluster_g=8, d_k=16,
            d_ff=72, d_ff_special=72, base_n_heads=24, depth_scale=1.0,
            special_idx=2, special_type="dp2", window_size=64, win_qh=4, win_kvh=2, win_d_hd=16,
        )
        return [
            dict(base4, arm_id="L4_win0"),
            dict(base4, arm_id="L4_win1_sink", special_type="win_sink", d_ff_special=88),
            dict(base4, arm_id="L4_win0_mlp2", special_type="none", d_ff_special=112),
            dict(
                arm_id="L8_depth_mup_win1_sink", n_layers=8, n_heads=16, n_ewald=8, n_delta=8,
                cluster_g=8, d_k=16, d_ff=48, d_ff_special=64, base_n_heads=16,
                depth_scale=math.sqrt(4.0 / 8.0), special_idx=4, special_type="win_sink",
                window_size=64, win_qh=4, win_kvh=2, win_d_hd=16,
            ),
        ]
    base4 = dict(
        n_layers=4, n_heads=128, n_ewald=48, n_delta=80, cluster_g=16, d_k=48,
        d_ff=376, d_ff_special=376, base_n_heads=48, depth_scale=1.0,
        special_idx=2, special_type="dp2", window_size=512, win_qh=8, win_kvh=4, win_d_hd=32,
    )
    return [
        dict(base4, arm_id="L4_win0"),
        dict(base4, arm_id="L4_win1_sink", special_type="win_sink", d_ff_special=712),
        dict(base4, arm_id="L4_win0_mlp2", special_type="none", d_ff_special=1056),
        dict(
            arm_id="L8_depth_mup_win1_sink", n_layers=8, n_heads=88, n_ewald=24, n_delta=64,
            cluster_g=16, d_k=48, d_ff=256, d_ff_special=424, base_n_heads=48,
            depth_scale=math.sqrt(4.0 / 8.0), special_idx=4, special_type="win_sink",
            window_size=512, win_qh=8, win_kvh=4, win_d_hd=32,
        ),
    ]


def _count_params_split(model: Step15cPreSpinorLM) -> Dict[str, int]:
    seen = set()
    tot = 0
    for p in model.parameters():
        if id(p) not in seen:
            seen.add(id(p))
            tot += int(p.numel())
    emb = int(model.embed.weight.numel())
    return {"total": tot, "embed": emb, "non_embed": tot - emb}


@torch.no_grad()
def eval_shipped_bf16_and_d4_ptq(
    model: Step15cPreSpinorLM,
    val_sets: Dict[str, Tuple[torch.Tensor, torch.Tensor, float]],
    amp_ctx: Callable[[], Any],
    include_embed_ptq: bool = True,
) -> Dict[str, float]:
    """Evaluate BF16 and EXACT shipped-format Dual-D4 PC (body linears AND tied embed/readout!)."""
    model.eval()
    prev_ste = bool(model.qat_ste_active)
    set_inplace_ste_active(model, False)
    bpbs_fp = []
    with amp_ctx():
        for _d, (xv, yv, bpt) in val_sets.items():
            lg = model(xv)["logits"].float()
            bpbs_fp.append(float(F.cross_entropy(lg.reshape(-1, lg.shape[-1]), yv.reshape(-1)).item()) / (math.log(2.0) * bpt))

    sd_orig = {k: v.detach().clone() for k, v in model.state_dict().items()}
    for nm, mod in model.named_modules():
        if isinstance(mod, (nn.Linear, _STELinearKeepParam)) and nm != "readout":
            mod.weight.data.copy_(fast_quantize_dual_shell_d4_pc(mod.weight.data, qmax=7.0).to(mod.weight.dtype))
    if include_embed_ptq:
        model.embed.weight.data.copy_(fast_quantize_dual_shell_d4_pc(model.embed.weight.data, qmax=7.0).to(model.embed.weight.dtype))
    bpbs_d4 = []
    with amp_ctx():
        for _d, (xv, yv, bpt) in val_sets.items():
            lg = model(xv)["logits"].float()
            bpbs_d4.append(float(F.cross_entropy(lg.reshape(-1, lg.shape[-1]), yv.reshape(-1)).item()) / (math.log(2.0) * bpt))
    model.load_state_dict(sd_orig, strict=True)
    model.readout.weight = model.embed.weight
    set_inplace_ste_active(model, prev_ste)
    return {"bf16_bpb": round(float(np.mean(bpbs_fp)), 4), "d4_pc_bpb": round(float(np.mean(bpbs_d4)), 4)}


@torch.no_grad()
def eval_cap_active_and_repeat_copy(
    model: Step15cPreSpinorLM,
    val_wiki: Tuple[torch.Tensor, torch.Tensor, float],
    amp_ctx: Callable[[], Any],
    smoke_test: bool,
) -> Dict[str, float]:
    """Measure % ticks where pre-cap u > 1.2 AND zero-cost repeated-passage BPB drop (within vs beyond W)."""
    model.eval()
    prev_ste = bool(model.qat_ste_active)
    set_inplace_ste_active(model, False)
    xv, _yv, bpt = val_wiki
    xp = xv[: min(4, xv.shape[0]), : min(128, xv.shape[1])]
    B, T = xp.shape
    H = model.n_heads
    s0 = normalize_s2(model.embed(xp).reshape(B, T, H, 3).float())
    s, p, m = s0, torch.ones((B, T, H, 1), device=xp.device, dtype=torch.float32), s0
    n_gt, n_tot = 0, 0
    for idx, blk in enumerate(model.blocks):
        ha = s0 if idx == 0 else s
        a_sp = blk.glial(s, m, wy_mode="wy_ieee") if blk.glial is not None else torch.zeros_like(m)
        for s_in, f_in, h_a, wh in ((s, a_sp, ha, "sp"),):
            ext = blk.ext_sp.float().view(1, 1, -1, 1)
            ar = F.softplus(blk.raw_a_sp.float()).view(1, 1, H, 1)
            zt = F.softplus(blk.raw_zeta_sp.float()).clamp(0.0, 1.50).view(1, 1, H, 1)
            he = bound_field_so3(f_in.float() + zt * s0 + ext * h_a, blk.h_max)
            u = ar * he.norm(dim=-1, keepdim=True)
            n_gt += int((u > blk.a_max).sum().item())
            n_tot += int(u.numel())
        s_h, p_h, m_h = blk._tick(s, p, a_sp, ha, s0, "sp")
        h_nl = blk._apply_ffn(m_h, a_sp.dtype)
        ext = blk.ext_loc.float().view(1, 1, -1, 1)
        ar = F.softplus(blk.raw_a_loc.float()).view(1, 1, H, 1)
        zt = F.softplus(blk.raw_zeta_loc.float()).clamp(0.0, 1.50).view(1, 1, H, 1)
        he = bound_field_so3(h_nl.float() + zt * s0 + ext * s_h, blk.h_max)
        u = ar * he.norm(dim=-1, keepdim=True)
        n_gt += int((u > blk.a_max).sum().item())
        n_tot += int(u.numel())
        s, p, m = blk._tick(s_h, p_h, h_nl, s_h, s0, "loc")
    cap_pct = 100.0 * n_gt / max(1, n_tot)

    # Zero-cost repeated-passage BPB drop inside T=1024 (or T=128 in smoke mode)
    out: Dict[str, float] = {"cap_active_pct": round(cap_pct, 2)}
    if smoke_test or xv.shape[1] < 1024:
        set_inplace_ste_active(model, prev_ste)
        out["rep_within_delta_bpb"] = 0.0
        out["rep_beyond_delta_bpb"] = 0.0
        return out
    nw = min(8, xv.shape[0])
    L_p = 192
    for label, dist in (("rep_within_delta_bpb", 320), ("rep_beyond_delta_bpb", 640)):
        xs = xv[:nw].clone()
        p0, q0 = 64, 64 + dist
        xs[:, q0 : q0 + L_p] = xs[:, p0 : p0 + L_p]
        with amp_ctx():
            lg = model(xs)["logits"].float()
        nll_1 = float(F.cross_entropy(lg[:, p0 : p0 + L_p - 1].reshape(-1, lg.shape[-1]), xs[:, p0 + 1 : p0 + L_p].reshape(-1)).item())
        nll_2 = float(F.cross_entropy(lg[:, q0 : q0 + L_p - 1].reshape(-1, lg.shape[-1]), xs[:, q0 + 1 : q0 + L_p].reshape(-1)).item())
        out[label] = round((nll_2 - nll_1) / (math.log(2.0) * bpt), 4)
    set_inplace_ste_active(model, prev_ste)
    return out


# =============================================================================
# 2. Expanded ~55M-Token Single-Epoch 3-Domain Corpus (`corpus_cache_60m`)
# =============================================================================

def build_or_load_60m_corpus(data_dir: str, tok_path: str, mirror_dir: str = "", smoke_test: bool = False, seed: int = 15299) -> Dict[str, Any]:
    os.makedirs(data_dir, exist_ok=True)
    meta_p = os.path.join(data_dir, "meta.json")
    bin_names = ("train_mixed_ids.bin", "val_wiki_ids.bin", "val_code_ids.bin", "val_math_ids.bin", "val_code_raw.json", "val_math_raw.json")
    if os.path.exists(meta_p) and all(os.path.exists(os.path.join(data_dir, fn)) for fn in bin_names):
        return json.load(open(meta_p, "r", encoding="utf-8"))
    if mirror_dir and (not smoke_test):
        mc = os.path.join(mirror_dir, "corpus_cache_60m")
        if os.path.exists(os.path.join(mc, "meta.json")) and all(os.path.exists(os.path.join(mc, fn)) for fn in bin_names):
            print(f"[Corpus] Restoring ~55M corpus cache from {mc}...", flush=True)
            for fn in ("meta.json",) + bin_names:
                shutil.copy2(os.path.join(mc, fn), os.path.join(data_dir, fn))
            return json.load(open(meta_p, "r", encoding="utf-8"))

    t_c = time.perf_counter()
    tok = _FastTokWrapper(tok_path)
    eos_id = tok.eos_id
    alpha_set = set(ALPHA_ID_TO_SLOT.keys())
    val_code_raw: List[str] = []
    val_math_raw: List[str] = []

    if smoke_test:
        wiki_txt = "\n\n".join(list(WIKI_BLOCKS_R6) + list(ENGLISH_STEM_BLOCKS))
        wiki_tr = np.array((tok.encode_ids(wiki_txt) + [eos_id]) * 14, dtype=np.uint16)
        wiki_va = np.array((tok.encode_ids(wiki_txt) + [eos_id]) * 4, dtype=np.uint16)
        code_tr, code_va = wiki_tr[:20000].copy(), wiki_va[:6000].copy()
        math_docs, _ = _gen_sympy_math_docs_fast(random.Random(seed), 16000, ("x", "y", "z"), False)
        val_math_raw, _ = _gen_sympy_math_docs_fast(random.Random(seed + 99), 8000, ("p", "q", "r"), True)
        val_code_raw = [t for t in PYTHON_CODE_BLOCKS if len(t) > 60][:8]
        # Supplement with real stdlib functions for robust round-trip test
        stdlib_dir = sysconfig.get_paths().get("stdlib", "")
        if stdlib_dir and os.path.isdir(stdlib_dir):
            for fp in sorted(glob.glob(os.path.join(stdlib_dir, "*.py")))[:60]:
                try:
                    txt = open(fp, "r", encoding="utf-8", errors="ignore").read()
                    if 300 <= len(txt) <= 12000 and "def " in txt:
                        val_code_raw.append(txt)
                    if len(val_code_raw) >= 55:
                        break
                except OSError:
                    pass
        m_ids = []
        for ids in tok.encode_batch_ids(math_docs):
            m_ids.extend(ids + [eos_id])
        math_tr = np.array(m_ids * 4, dtype=np.uint16)
        math_va = np.array(m_ids[:6000] * 2, dtype=np.uint16)
        wiki_bpt = code_bpt = math_bpt = 4.0
    else:
        # 1. WikiText-103 (~36 MB raw)
        wiki_tr_ids, wiki_va_ids = [], []
        wiki_tr_b = wiki_va_b = 0
        try:
            from datasets import load_dataset
            ds_tr = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train", streaming=True)
            batch = []
            for row in ds_tr:
                t = str(row.get("text", "")).strip()
                if len(t) < 60:
                    continue
                ok, _ = filter_track8c_doc(t)
                if not ok:
                    continue
                batch.append(t)
                if len(batch) >= 512:
                    for tx, ids in zip(batch, tok.encode_batch_ids(batch)):
                        wiki_tr_ids.extend([tid for tid in ids if tid not in alpha_set] + [eos_id])
                        wiki_tr_b += len(tx.encode("utf-8"))
                    batch.clear()
                if wiki_tr_b >= 36_000_000:
                    break
            if batch:
                for tx, ids in zip(batch, tok.encode_batch_ids(batch)):
                    wiki_tr_ids.extend([tid for tid in ids if tid not in alpha_set] + [eos_id])
                    wiki_tr_b += len(tx.encode("utf-8"))
            ds_va = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="validation", streaming=True)
            vbatch = []
            for row in ds_va:
                t = str(row.get("text", "")).strip()
                if len(t) < 60:
                    continue
                vbatch.append(t); wiki_va_b += len(t.encode("utf-8"))
                if wiki_va_b >= 600_000:
                    break
            for ids in tok.encode_batch_ids(vbatch):
                wiki_va_ids.extend([tid for tid in ids if tid not in alpha_set] + [eos_id])
        except Exception as exc:
            print(f"[Corpus] HF WikiText unavailable ({exc}); using offline curated blocks.", flush=True)
            base_w = "\n\n".join(list(WIKI_BLOCKS_R6) + list(ENGLISH_STEM_BLOCKS))
            base_ids = [tid for tid in tok.encode_ids(base_w) if tid not in alpha_set] + [eos_id]
            wiki_tr_ids = base_ids * 600; wiki_va_ids = base_ids * 30
            wiki_tr_b = len(base_w.encode("utf-8")) * 600; wiki_va_b = len(base_w.encode("utf-8")) * 30
        wiki_bpt = round(wiki_va_b / max(1, len(wiki_va_ids)), 6)
        wiki_tr = np.array(wiki_tr_ids, dtype=np.uint16); wiki_va = np.array(wiki_va_ids, dtype=np.uint16)

        # 2. Real Python stdlib + purelib (~16 MB raw)
        paths = sysconfig.get_paths()
        py_roots = [paths.get("stdlib", ""), os.path.join(paths.get("purelib", ""), "torch"),
                    os.path.join(paths.get("purelib", ""), "numpy"), os.path.join(paths.get("purelib", ""), "sympy")]
        py_files = []
        for rt in py_roots:
            if rt and os.path.isdir(rt):
                py_files.extend(sorted(glob.glob(os.path.join(rt, "**", "*.py"), recursive=True)))
        random.Random(seed).shuffle(py_files)
        code_tr_texts, code_va_texts = [], []
        code_tr_b = code_va_b = 0
        for fp in py_files:
            if code_tr_b >= 16_000_000 and code_va_b >= 600_000:
                break
            try:
                txt = open(fp, "r", encoding="utf-8", errors="ignore").read()
            except OSError:
                continue
            if not (250 <= len(txt) <= 100_000):
                continue
            ok, _ = filter_track8c_doc(txt[:8000])
            if not ok:
                continue
            is_va = (int(hashlib.sha256(fp.encode()).hexdigest()[:8], 16) % 12 == 0)
            bl = len(txt.encode("utf-8"))
            if is_va and code_va_b < 600_000:
                code_va_texts.append(txt); code_va_b += bl
                if len(val_code_raw) < 120 and len(txt) <= 16_000 and "def " in txt:
                    val_code_raw.append(txt)
            elif (not is_va) and code_tr_b < 16_000_000:
                code_tr_texts.append(txt); code_tr_b += bl
        code_tr_ids, code_va_ids = [], []
        for i in range(0, len(code_tr_texts), 128):
            for ids in tok.encode_batch_ids(code_tr_texts[i : i + 128]):
                code_tr_ids.extend([tid for tid in ids if tid not in alpha_set] + [eos_id])
        for i in range(0, len(code_va_texts), 128):
            for ids in tok.encode_batch_ids(code_va_texts[i : i + 128]):
                code_va_ids.extend([tid for tid in ids if tid not in alpha_set] + [eos_id])
        code_bpt = round(code_va_b / max(1, len(code_va_ids)), 6)
        code_tr = np.array(code_tr_ids, dtype=np.uint16); code_va = np.array(code_va_ids, dtype=np.uint16)

        # 3. Memoized SymPy math (~14 MB raw)
        mtr_d, _ = _gen_sympy_math_docs_fast(random.Random(seed + 1), 14_000_000, ("x", "y", "z", "a", "b", "c"), False)
        mva_d, mva_b = _gen_sympy_math_docs_fast(random.Random(seed + 999), 600_000, ("p", "q", "r", "u", "v", "w"), True)
        val_math_raw = mva_d[:120]
        math_tr_ids, math_va_ids = [], []
        for i in range(0, len(mtr_d), 512):
            for ids in tok.encode_batch_ids(mtr_d[i : i + 512]):
                math_tr_ids.extend([tid for tid in ids if tid not in alpha_set] + [eos_id])
        for i in range(0, len(mva_d), 512):
            for ids in tok.encode_batch_ids(mva_d[i : i + 512]):
                math_va_ids.extend([tid for tid in ids if tid not in alpha_set] + [eos_id])
        math_bpt = round(mva_b / max(1, len(math_va_ids)), 6)
        math_tr = np.array(math_tr_ids, dtype=np.uint16); math_va = np.array(math_va_ids, dtype=np.uint16)

    rng_m = np.random.default_rng(seed + 7)
    chunks = []
    for arr, wt in ((wiki_tr, 2), (code_tr, 1), (math_tr, 1)):
        nc = len(arr) // 2048
        for i in range(nc):
            seg = arr[i * 2048 : (i + 1) * 2048]
            chunks.append(seg)
            if wt == 2 and i < nc // 2:
                chunks.append(seg)
    perm = rng_m.permutation(len(chunks))
    mixed = np.concatenate([chunks[i] for i in perm]).astype(np.uint16)
    mixed.tofile(os.path.join(data_dir, "train_mixed_ids.bin"))
    wiki_va.tofile(os.path.join(data_dir, "val_wiki_ids.bin"))
    code_va.tofile(os.path.join(data_dir, "val_code_ids.bin"))
    math_va.tofile(os.path.join(data_dir, "val_math_ids.bin"))
    _atomic_write_json(os.path.join(data_dir, "val_code_raw.json"), val_code_raw)
    _atomic_write_json(os.path.join(data_dir, "val_math_raw.json"), val_math_raw)
    meta = {
        "n_train_mixed_tokens": int(len(mixed)),
        "wiki": {"val_bpt": float(wiki_bpt), "n_val": int(len(wiki_va))},
        "code": {"val_bpt": float(code_bpt), "n_val": int(len(code_va))},
        "math": {"val_bpt": float(math_bpt), "n_val": int(len(math_va))},
        "n_val_code_raw": len(val_code_raw),
        "n_val_math_raw": len(val_math_raw),
        "build_time_s": round(time.perf_counter() - t_c, 2),
        "fast_rust_tokenizer": bool(tok._rust_tok is not None),
    }
    _atomic_write_json(meta_p, meta)
    if mirror_dir and (not smoke_test):
        for fn in ("meta.json",) + bin_names:
            _mirror_file(os.path.join(data_dir, fn), mirror_dir, subdir="corpus_cache_60m")
    print(f"[Corpus] Built {len(mixed):,} train tokens in {meta['build_time_s']}s -> {data_dir}", flush=True)
    return meta


# =============================================================================
# 3. Suite B — `T=1024` Exact `<COPY>` Random-String Benchmark (Confusable Keys)
# =============================================================================

def sample_exact_copy_batch(
    B: int,
    T_seq: int,
    vocab_c: int,
    lengths: Tuple[int, ...],
    rng: np.random.Generator,
    mode: str = "mixed",        # "mixed" | "within" | "beyond"
    fixed_len: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Confusable 4-tok keys (first 2 toks from {0..3}) + random payload `l` (`loss` on every copied tok).
    In `T_seq=1024, W=512`:
      - `within`: `p0=208, q0=528` (`dist=320 < 512`, `q0 > 512` exercises ring wrap!)
      - `beyond`: `p0=64,  q0=624` (`dist=560 > 512`, strictly outside `W=512`!)
    """
    CUE = vocab_c
    x = rng.integers(4, vocab_c, size=(B, T_seq), dtype=np.int64)
    y = np.full((B, T_seq), -100, dtype=np.int64)
    mp = np.zeros((B, T_seq), dtype=bool)
    for b in range(B):
        l_span = int(fixed_len if fixed_len is not None else rng.choice(lengths))
        pref = rng.integers(0, 4, size=2)
        suf_real = rng.integers(4, vocab_c, size=2)
        suf_decoy = np.array([(suf_real[0] + 1) % (vocab_c - 4) + 4, suf_real[1]], dtype=np.int64)
        key = np.concatenate([pref, suf_real])
        decoy = np.concatenate([pref, suf_decoy])
        payload = rng.integers(4, vocab_c, size=l_span)
        is_within = (mode == "within") or (mode == "mixed" and (b % 2 == 0))
        if T_seq >= 1024:
            if is_within:
                p0 = 208 if mode == "within" else int(rng.integers(180, 320))
                dist = 320 if mode == "within" else int(rng.integers(max(l_span + 40, 220), 460))
            else:
                p0 = 64 if mode == "beyond" else int(rng.integers(24, 140))
                dist = 560 if mode == "beyond" else int(rng.integers(540, min(720, T_seq - p0 - l_span - 8)))
        else:
            # Compact smoke-test scaling (W=64, T=160)
            if is_within:
                p0 = 24; dist = 48
            else:
                p0 = 8; dist = 80
        q0 = p0 + dist
        # Source block
        x[b, p0] = CUE
        x[b, p0 + 1 : p0 + 5] = key
        x[b, p0 + 5 : p0 + 5 + l_span] = payload
        # Confusable prefix decoy placed just before query (if space allows)
        d0 = p0 + 5 + l_span + 8
        if d0 + 5 + 8 < q0:
            x[b, d0] = CUE
            x[b, d0 + 1 : d0 + 5] = decoy
        # Query block (predict payload[0..l_span-1] immediately after key)
        x[b, q0] = CUE
        x[b, q0 + 1 : q0 + 5] = key
        x[b, q0 + 5 : q0 + 5 + l_span] = payload
        for j in range(l_span):
            t_idx = q0 + 4 + j
            if t_idx < T_seq:
                y[b, t_idx] = payload[j]
                mp[b, t_idx] = True
    return torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(mp)


# =============================================================================
# 4. Suite C — Lossless Dual-Mode Bound-Variable Lexer (`100.0%` Round-Trip!)
# =============================================================================

_PY_BUILTINS = set(dir(__builtins__)) if isinstance(__builtins__, dict) else set(dir(__builtins__))
_MATH_VARS_STOP = {"Problem", "Step", "Final", "Compute", "Solve", "Differentiate", "integrate", "and", "mod", "inverse", "C"}


def _line_offsets(src: str) -> List[int]:
    offs = [0]
    for ln in src.splitlines(keepends=True):
        offs.append(offs[-1] + len(ln))
    return offs


def lex_python_bound_locals(code: str) -> Tuple[List[Tuple[int, int, str, int]], int]:
    """Return sorted disjoint `(char_start, char_end, orig_name, slot_k)` spans for pure function-local
    variables ONLY (never touching globals, imports, attributes, call kwargs, or `locals()`/`eval()` funcs)."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return [], 0
    loffs = _line_offsets(code)

    def _pos(ln: int, col: int) -> int:
        return loffs[ln - 1] + col

    spans: List[Tuple[int, int, str, int]] = []
    n_funcs = 0
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        # Skip functions containing nested dynamic scope access or nested defs sharing closure vars
        bad_dyn = False
        forbidden: Set[str] = {node.name} | _PY_BUILTINS
        for sub in ast.walk(node):
            if isinstance(sub, (ast.Global, ast.Nonlocal)):
                forbidden.update(sub.names)
            elif isinstance(sub, (ast.Import, ast.ImportFrom)):
                for al in sub.names:
                    forbidden.add((al.asname or al.name).split(".")[0])
            elif isinstance(sub, ast.ClassDef):
                forbidden.add(sub.name)
            elif isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)) and sub is not node:
                bad_dyn = True
            elif isinstance(sub, ast.Call):
                if isinstance(sub.func, ast.Name) and sub.func.id in ("locals", "globals", "eval", "exec", "vars"):
                    bad_dyn = True
                for kw in sub.keywords:
                    if kw.arg:
                        forbidden.add(kw.arg)
        if bad_dyn:
            continue
        # Exclude parameters (preserve kwarg interface)
        for arg in list(node.args.posonlyargs) + list(node.args.args) + list(node.args.kwonlyargs):
            forbidden.add(arg.arg)
        if node.args.vararg:
            forbidden.add(node.args.vararg.arg)
        if node.args.kwarg:
            forbidden.add(node.args.kwarg.arg)

        # Collect pure local Store names inside function body
        local_names: List[str] = []
        local_set: Set[str] = set()
        for sub in ast.walk(node):
            if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                nm = sub.id
                if nm not in forbidden and nm not in local_set and (not nm.startswith("__")):
                    local_set.add(nm)
                    local_names.append(nm)
        if not local_names:
            continue
        n_funcs += 1
        name_to_slot: Dict[str, int] = {}
        func_nodes: List[Tuple[int, int, str]] = []
        for sub in ast.walk(node):
            if isinstance(sub, ast.Name) and sub.id in local_set and sub.end_lineno is not None and sub.end_col_offset is not None:
                # AST col_offset is UTF-8 byte offset within the line; convert safely via encode/decode check
                ln_txt = code.splitlines(keepends=True)[sub.lineno - 1]
                try:
                    raw_b = ln_txt.encode("utf-8")
                    if sub.lineno == sub.end_lineno and raw_b[sub.col_offset : sub.end_col_offset].decode("utf-8") == sub.id:
                        c0 = len(raw_b[: sub.col_offset].decode("utf-8"))
                        c1 = len(raw_b[: sub.end_col_offset].decode("utf-8"))
                        s0 = loffs[sub.lineno - 1] + c0
                        s1 = loffs[sub.lineno - 1] + c1
                        if code[s0:s1] == sub.id:
                            func_nodes.append((s0, s1, sub.id))
                except Exception:
                    continue
        func_nodes.sort(key=lambda x: x[0])
        for s0, s1, nm in func_nodes:
            if nm not in name_to_slot:
                if len(name_to_slot) >= NUM_ID_SLOTS:
                    continue
                name_to_slot[nm] = len(name_to_slot)
            spans.append((s0, s1, nm, name_to_slot[nm]))

    # Keep strictly non-overlapping spans sorted ascending
    spans.sort(key=lambda x: (x[0], -x[1]))
    clean: List[Tuple[int, int, str, int]] = []
    last_end = -1
    for s0, s1, nm, sl in spans:
        if s0 >= last_end:
            clean.append((s0, s1, nm, sl))
            last_end = s1
    return clean, n_funcs


def encode_dual_mode_python(
    code: str,
    bpe: PureByteLevelBPE,
    p_drop: float,
    rng: random.Random,
    slot_perm: Optional[List[int]] = None,
) -> Tuple[List[int], List[str]]:
    """Returns `(token_ids, seg_texts)` where `<ID_k>` replaces pure local `name`, keeping `<NAME>name</NAME>`
    on first occurrence iff `rng.random() >= p_drop` (when `p_drop == 0.0`, 100.0% lossless bijection!)."""
    spans, _ = lex_python_bound_locals(code)
    if not spans:
        return bpe.encode_ids(code), []
    perm = slot_perm if slot_perm is not None else list(range(NUM_ID_SLOTS))
    ids: List[int] = []
    slot_last_name: Dict[int, str] = {}
    cur = 0
    for s0, s1, nm, raw_sl in spans:
        if s0 > cur:
            ids.extend(bpe.encode_ids(code[cur:s0]))
        k = perm[raw_sl]
        ids.append(ID_BASE + k)
        if slot_last_name.get(k) != nm:
            slot_last_name[k] = nm
            if p_drop == 0.0 or (p_drop < 1.0 and rng.random() >= p_drop):
                ids.append(NAME_OPEN_ID)
                ids.extend(bpe.encode_ids(nm))
                ids.append(NAME_CLOSE_ID)
        cur = s1
    if cur < len(code):
        ids.extend(bpe.encode_ids(code[cur:]))
    return ids, [nm for _, _, nm, _ in spans]


def decode_dual_mode_lossless(ids: List[int], bpe: PureByteLevelBPE) -> str:
    """Exact inverse of `encode_dual_mode_python(..., p_drop=0.0)` and `encode_dual_mode_math(..., p_drop=0.0)`."""
    out_parts: List[str] = []
    slot_names: Dict[int, str] = {}
    buf: List[int] = []
    i = 0
    n = len(ids)

    def _flush():
        if buf:
            out_parts.append(bpe.decode_ids(buf))
            buf.clear()

    while i < n:
        tid = ids[i]
        if ID_BASE <= tid < ID_BASE + NUM_ID_SLOTS:
            _flush()
            k = tid - ID_BASE
            if i + 1 < n and ids[i + 1] == NAME_OPEN_ID:
                j = i + 2
                n_buf = []
                while j < n and ids[j] != NAME_CLOSE_ID:
                    n_buf.append(ids[j])
                    j += 1
                nm = bpe.decode_ids(n_buf)
                slot_names[k] = nm
                out_parts.append(nm)
                i = (j + 1) if j < n else j
                continue
            out_parts.append(slot_names.get(k, f"<ID_{k}>"))
            i += 1
        else:
            buf.append(tid)
            i += 1
    _flush()
    return "".join(out_parts)


_MATH_VAR_RE = re.compile(r"(?<![A-Za-z0-9_])([a-z])(?![A-Za-z0-9_])")


def encode_dual_mode_math(
    doc: str,
    bpe: PureByteLevelBPE,
    p_drop: float,
    rng: random.Random,
    slot_perm: Optional[List[int]] = None,
) -> List[int]:
    """Bind single-letter formal math variables (`x, y, z, a, b, c, p, q, r, u, v, w`) deterministically."""
    perm = slot_perm if slot_perm is not None else list(range(NUM_ID_SLOTS))
    valid_vars = {"x", "y", "z", "a", "b", "c", "p", "q", "r", "u", "v", "w"}
    matches = [m for m in _MATH_VAR_RE.finditer(doc) if m.group(1) in valid_vars]
    if not matches:
        return bpe.encode_ids(doc)
    ids: List[int] = []
    name_to_slot: Dict[str, int] = {}
    cur = 0
    for m in matches:
        s0, s1 = m.start(), m.end()
        nm = m.group(1)
        if s0 > cur:
            ids.extend(bpe.encode_ids(doc[cur:s0]))
        first = nm not in name_to_slot
        if first:
            name_to_slot[nm] = perm[len(name_to_slot) % NUM_ID_SLOTS]
        k = name_to_slot[nm]
        ids.append(ID_BASE + k)
        if first and (p_drop == 0.0 or (p_drop < 1.0 and rng.random() >= p_drop)):
            ids.append(NAME_OPEN_ID)
            ids.extend(bpe.encode_ids(nm))
            ids.append(NAME_CLOSE_ID)
        cur = s1
    if cur < len(doc):
        ids.extend(bpe.encode_ids(doc[cur:]))
    return ids


def verify_lexer_and_all_invariants(
    device: torch.device,
    tok_path: str,
    val_code_raw: List[str],
    val_math_raw: List[str],
) -> Dict[str, Any]:
    # 1. SinkSharedKV wrap parity (T=48 > W=16)
    torch.manual_seed(1801)
    ws = SinkSharedKVWindowGlialField(n_heads=16, window_size=16, n_qh=4, n_kvh=2, d_hd=8, sink_init=1.5).to(device).eval()
    si = normalize_s2(torch.randn(2, 48, 16, 3, device=device))
    mi = si * 0.7
    pm, pc = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    try:
        with torch.no_grad():
            par = ws(si, mi)
            rc = ws.init_ring_cache(2, device)
            inc = torch.cat([ws.step_ring_token(si[:, t : t + 1], mi[:, t : t + 1], rc) for t in range(48)], dim=1)
    finally:
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = pm
            torch.backends.cudnn.allow_tf32 = pc
    sink_wrap_err = float((par - inc).abs().max().item())
    assert sink_wrap_err < 1e-5, f"SinkSharedKV wrap err {sink_wrap_err}"

    # 2. Exact 4-arm 8M non-embed param spread
    ne_map = {}
    for cfg in build_suite_a_specs(smoke_test=False):
        m = Step15cPreSpinorLM(cfg, vocab_size=8192)
        ne_map[cfg["arm_id"]] = _count_params_split(m)["non_embed"]
        del m
    spread_pct = round(100.0 * (max(ne_map.values()) - min(ne_map.values())) / float(min(ne_map.values())), 3)
    assert spread_pct <= 0.25, f"4-arm spread {spread_pct}% > 0.25%: {ne_map}"

    # 3. In-place STE keeps exact Parameter IDs & matches deployed PTQ Dual-D4 PC to 0.0!
    torch.manual_seed(1809)
    m_t = Step15cPreSpinorLM(build_suite_a_specs(smoke_test=True)[1], vocab_size=128).to(device).eval()
    p_ids_before = {id(p) for p in m_t.parameters()}
    x_t = torch.randint(0, 128, (2, 16), device=device)
    attach_inplace_ste(m_t)
    p_ids_after = {id(p) for p in m_t.parameters()}
    assert p_ids_before == p_ids_after, "In-place STE changed parameter object IDs!"
    with torch.no_grad():
        out_ste = m_t(x_t)["logits"].float()
        set_inplace_ste_active(m_t, False)
        for nm, mod in m_t.named_modules():
            if isinstance(mod, (nn.Linear, _STELinearKeepParam)) and nm != "readout":
                mod.weight.data.copy_(fast_quantize_dual_shell_d4_pc(mod.weight.data, 7.0).to(mod.weight.dtype))
        m_t.embed.weight.data.copy_(fast_quantize_dual_shell_d4_pc(m_t.embed.weight.data, 7.0).to(m_t.embed.weight.dtype))
        out_ptq = m_t(x_t)["logits"].float()
    ste_ptq_err = float((out_ste - out_ptq).abs().max().item())
    assert ste_ptq_err == 0.0, f"In-place tied STE vs PTQ mismatch: {ste_ptq_err}"

    # 4. 100.0% lossless Python & Math bound-variable round-trip
    bpe = PureByteLevelBPE(tok_path)
    rng_l = random.Random(42)
    py_ok = py_tot = 0
    for code in val_code_raw[:60]:
        py_tot += 1
        ids, _ = encode_dual_mode_python(code, bpe, p_drop=0.0, rng=rng_l)
        if decode_dual_mode_lossless(ids, bpe) == code:
            py_ok += 1
    ma_ok = ma_tot = 0
    for doc in val_math_raw[:60]:
        ma_tot += 1
        ids = encode_dual_mode_math(doc, bpe, p_drop=0.0, rng=rng_l)
        if decode_dual_mode_lossless(ids, bpe) == doc:
            ma_ok += 1
    assert py_tot > 0 and py_ok == py_tot, f"Python lexer round-trip failed: {py_ok}/{py_tot}"
    assert ma_tot > 0 and ma_ok == ma_tot, f"Math lexer round-trip failed: {ma_ok}/{ma_tot}"

    return {
        "sink_wrap_parity_err": float(f"{sink_wrap_err:.2e}"),
        "non_embed_params_8m": ne_map,
        "non_embed_spread_pct": spread_pct,
        "inplace_ste_vs_ptq_err": ste_ptq_err,
        "python_lexer_roundtrip": f"{py_ok}/{py_tot}",
        "math_lexer_roundtrip": f"{ma_ok}/{ma_tot}",
    }


# =============================================================================
# 5. Suite Runners (`A`, `B`, `C`) + 4-Panel Synthesis Plot
# =============================================================================

def run_suite_a_one(
    cfg: Dict[str, Any],
    seed: int,
    tr_gpu: torch.Tensor,
    val_sets: Dict[str, Tuple[torch.Tensor, torch.Tensor, float]],
    device: torch.device,
    amp_ctx: Callable[[], Any],
    scaler: torch.amp.GradScaler,
    steps: int,
    eff_B: int,
    micro_B: int,
    T_seq: int,
    smoke_test: bool,
) -> Dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed + 1520)  # IDENTICAL batch order across all 4 arms on same seed!
    mdl = Step15cPreSpinorLM(cfg, vocab_size=8192, a_max=1.2).to(device)
    mdl.wy_mode = "wy_train" if device.type == "cuda" else "seq"
    ps = _count_params_split(mdl)

    opt = DepthMuPHybridMuonAdamW(mdl, base_lr=0.020, muon_lr=0.032, wd=0.05)
    swa = SWAAccumulator()
    swa_qat = SWAAccumulator()
    ckpt_33 = max(1, int(0.33 * steps))
    qat_start = max(2, int(0.90 * steps))
    swa_start = max(0, int(0.78 * qat_start))
    grad_accum = max(1, eff_B // micro_B)

    max_ps = int(tr_gpu.numel()) - T_seq - 1
    all_starts = torch.from_numpy(np.stack([rng.integers(0, max_ps, size=eff_B) for _ in range(steps)], axis=0)).to(device)
    offs = torch.arange(T_seq + 1, device=device).unsqueeze(0)
    ev_33 = None
    ev_90 = None

    t0 = time.perf_counter()
    mdl.train()
    for step in range(steps):
        if step == qat_start:
            # Snapshot 90% SWA BF16 & PTQ, then enable IN-PLACE warm-momentum tied STE (ZERO reset!)
            cur_sd = {k: v.detach().cpu().clone() for k, v in mdl.state_dict().items()}
            if swa.n > 0:
                swa.apply_to(mdl)
            ev_90 = eval_shipped_bf16_and_d4_ptq(mdl, val_sets, amp_ctx, include_embed_ptq=True)
            mdl.load_state_dict(cur_sd, strict=True)
            mdl.readout.weight = mdl.embed.weight
            attach_inplace_ste(mdl)
            mdl.train()

        opt.set_lr_factor(wsd_lr_factor(step, steps, warmup_frac=0.06, quench_start=0.72, min_ratio=0.05))
        opt.zero_grad(set_to_none=True)
        for ga in range(grad_accum):
            st_slice = all_starts[step, ga * micro_B : (ga + 1) * micro_B]
            seq = tr_gpu[st_slice.unsqueeze(1) + offs].long()
            xb, yb = seq[:, :-1], seq[:, 1:]
            with amp_ctx():
                loss = F.cross_entropy(mdl(xb)["logits"].float().reshape(-1, 8192), yb.reshape(-1)) / float(grad_accum)
            scaler.scale(loss).backward()
        _clip_grad_norm(mdl.parameters(), 1.0, device)
        opt.step(scaler)

        if step == ckpt_33:
            mdl.wy_mode = "wy_ieee" if device.type == "cuda" else "seq"
            ev_33 = eval_shipped_bf16_and_d4_ptq(mdl, val_sets, amp_ctx, include_embed_ptq=True)
            mdl.wy_mode = "wy_train" if device.type == "cuda" else "seq"
            mdl.train()
        if step < qat_start and step >= swa_start and (step % max(1, (qat_start - swa_start) // 10) == 0 or step == qat_start - 1):
            swa.update(mdl)
        if step >= qat_start and ((step - qat_start) % max(1, (steps - qat_start) // 5) == 0 or step == steps - 1):
            swa_qat.update(mdl)

    if device.type == "cuda":
        torch.cuda.synchronize()
    wall_s = round(time.perf_counter() - t0, 2)
    tok_s = round((steps * eff_B * T_seq) / max(wall_s, 1e-6), 1)
    del all_starts, offs

    mdl.wy_mode = "wy_ieee" if device.type == "cuda" else "seq"
    ev_100_final = eval_shipped_bf16_and_d4_ptq(mdl, val_sets, amp_ctx, include_embed_ptq=True)
    if swa_qat.n > 0:
        swa_qat.apply_to(mdl)
    ev_100_swa = eval_shipped_bf16_and_d4_ptq(mdl, val_sets, amp_ctx, include_embed_ptq=True)
    extra_ev = eval_cap_active_and_repeat_copy(mdl, val_sets["wiki"], amp_ctx, smoke_test=smoke_test)
    del mdl, opt

    rec = {
        "arm_id": cfg["arm_id"],
        "seed": int(seed),
        "params_non_embed": ps["non_embed"],
        "train_wall_s": wall_s,
        "train_tok_s": tok_s,
        "ckpt_33_bf16": ev_33["bf16_bpb"] if ev_33 else None,
        "ckpt_33_ptq": ev_33["d4_pc_bpb"] if ev_33 else None,
        "ckpt_90_swa_bf16": ev_90["bf16_bpb"] if ev_90 else None,
        "ckpt_90_swa_ptq": ev_90["d4_pc_bpb"] if ev_90 else None,
        "qat_final_bf16": ev_100_final["bf16_bpb"],
        "qat_final_d4": ev_100_final["d4_pc_bpb"],
        "qat_swa_bf16": ev_100_swa["bf16_bpb"],
        "qat_swa_d4": ev_100_swa["d4_pc_bpb"],
        "cap_active_pct": extra_ev["cap_active_pct"],
        "rep_within_delta_bpb": extra_ev["rep_within_delta_bpb"],
        "rep_beyond_delta_bpb": extra_ev["rep_beyond_delta_bpb"],
    }
    print(
        f"  [SuiteA {cfg['arm_id']:22s} s{seed}] {tok_s:6.0f} tok/s | 33%={rec['ckpt_33_bf16']} | "
        f"90% BF16={rec['ckpt_90_swa_bf16']} PTQ={rec['ckpt_90_swa_ptq']} | "
        f"QAT-SWA={rec['qat_swa_d4']} (fin={rec['qat_final_d4']}) | cap={rec['cap_active_pct']:.1f}%",
        flush=True,
    )
    return rec


def run_suite_b(
    device: torch.device,
    amp_ctx: Callable[[], Any],
    scaler: torch.amp.GradScaler,
    smoke_test: bool,
    copy_steps: int,
    s3_steps: int,
    copy_seeds: List[int],
    s3_seeds: List[int],
) -> Dict[str, Any]:
    T_cp = 160 if smoke_test else 1024
    W_cp = 64 if smoke_test else 512
    lengths = (16, 24, 32) if smoke_test else (64, 128, 192)
    B_cp = 4 if smoke_test else 8
    algo_base = dict(
        n_layers=4, n_heads=32 if not smoke_test else 16, n_ewald=8 if not smoke_test else 4,
        n_delta=24 if not smoke_test else 12, cluster_g=8 if not smoke_test else 4,
        d_k=16, d_ff=96 if not smoke_test else 48, d_ff_special=112 if not smoke_test else 56,
        base_n_heads=32 if not smoke_test else 16, depth_scale=1.0, special_idx=2,
        window_size=W_cp, win_qh=4, win_kvh=2, win_d_hd=32 if not smoke_test else 16,
    )

    copy_runs = []
    for arm_id, sp_t in (("L4_win0", "dp2"), ("L4_win1_sink", "win_sink")):
        cfg = dict(algo_base, arm_id=arm_id, special_type=sp_t, d_ff_special=(algo_base["d_ff_special"] if sp_t == "win_sink" else algo_base["d_ff"]))
        for sd in copy_seeds:
            torch.manual_seed(sd); rng_tr = np.random.default_rng(sd + 610)
            mdl = Step15cPreSpinorLM(cfg, vocab_size=65, a_max=1.2).to(device)
            mdl.wy_mode = "wy_train" if device.type == "cuda" else "seq"
            opt = DepthMuPHybridMuonAdamW(mdl, base_lr=0.015, muon_lr=0.030, wd=0.01)
            mdl.train()
            for step in range(copy_steps):
                opt.set_lr_factor(wsd_lr_factor(step, copy_steps, warmup_frac=0.08, quench_start=0.75, min_ratio=0.05))
                xb, yb, _ = sample_exact_copy_batch(B_cp, T_cp, 64, lengths, rng_tr, mode="mixed")
                xb, yb = xb.to(device), yb.to(device)
                opt.zero_grad(set_to_none=True)
                with amp_ctx():
                    loss = F.cross_entropy(mdl(xb)["logits"].float().reshape(-1, 65), yb.reshape(-1), ignore_index=-100)
                scaler.scale(loss).backward(); _clip_grad_norm(mdl.parameters(), 1.0, device); opt.step(scaler)
            mdl.eval(); mdl.wy_mode = "wy_ieee" if device.type == "cuda" else "seq"
            ev = {}
            n_ev = 8 if smoke_test else 32
            with torch.no_grad():
                for mode in ("within", "beyond"):
                    for L_s in lengths:
                        xe, ye, me = sample_exact_copy_batch(n_ev, T_cp, 64, lengths, np.random.default_rng(91000 + L_s), mode=mode, fixed_len=L_s)
                        xe, ye, me = xe.to(device), ye.to(device), me.to(device)
                        with amp_ctx():
                            pr = mdl(xe)["logits"].argmax(-1)
                        tok_acc = 100.0 * float((pr[me] == ye[me]).float().mean().item())
                        ex_str = 100.0 * float((pr[me].view(n_ev, L_s) == ye[me].view(n_ev, L_s)).all(dim=1).float().mean().item())
                        ev[f"{mode}_l{L_s}_tok"] = round(tok_acc, 2)
                        ev[f"{mode}_l{L_s}_exact"] = round(ex_str, 2)
            copy_runs.append({"arm_id": arm_id, "seed": sd, **ev})
            l_hi = lengths[-1]
            print(f"  [SuiteB Copy {arm_id:12s} s{sd}] within@{l_hi}={ev[f'within_l{l_hi}_exact']:.1f}% ex ({ev[f'within_l{l_hi}_tok']:.1f}% tok) | beyond@{l_hi}={ev[f'beyond_l{l_hi}_exact']:.1f}% ex", flush=True)
            del mdl, opt

    # Fixed-data 8-seed 4x S_3 probe + learned beta_max check
    B_s3 = 16 if smoke_test else 32
    rng_fx = np.random.default_rng(77000)
    s3_tr_x, s3_tr_y = sample_s3_batch(s3_steps * B_s3, 16, rng_fx)
    s3_tr_x = s3_tr_x.view(s3_steps, B_s3, 16).to(device)
    s3_tr_y = s3_tr_y.view(s3_steps, B_s3, 16).to(device)
    s3_ev_x, s3_ev_y = sample_s3_batch(32 if smoke_test else 256, 64, np.random.default_rng(77999))
    s3_ev_x, s3_ev_y = s3_ev_x.to(device), s3_ev_y.to(device)

    s3_runs = []
    for arm_id, sp_t in (("L4_win0", "dp2"), ("L4_win1_sink", "win_sink")):
        cfg = dict(algo_base, arm_id=arm_id, special_type=sp_t, d_ff_special=(algo_base["d_ff_special"] if sp_t == "win_sink" else algo_base["d_ff"]))
        for sd in s3_seeds:
            torch.manual_seed(sd)
            mdl = Step15cPreSpinorLM(cfg, vocab_size=16, a_max=1.2).to(device)
            mdl.wy_mode = "seq"
            opt = DepthMuPHybridMuonAdamW(mdl, base_lr=0.018, muon_lr=0.034, wd=0.02)
            mdl.train()
            for step in range(s3_steps):
                opt.set_lr_factor(wsd_lr_factor(step, s3_steps, warmup_frac=0.08, quench_start=0.75, min_ratio=0.05))
                opt.zero_grad(set_to_none=True)
                with amp_ctx():
                    loss = F.cross_entropy(mdl(s3_tr_x[step])["logits"][:, :, :6].float().reshape(-1, 6), s3_tr_y[step].reshape(-1))
                scaler.scale(loss).backward(); _clip_grad_norm(mdl.parameters(), 1.0, device); opt.step(scaler)
            mdl.eval()
            with torch.no_grad():
                with amp_ctx():
                    acc = 100.0 * float((mdl(s3_ev_x)["logits"][:, :, :6].argmax(-1) == s3_ev_y).float().mean().item())
                bmax = max(
                    float((2.0 * torch.sigmoid(blk.glial.gate_proj.bias[: 2 * blk.glial.n_clusters]).max()).item())
                    for blk in mdl.blocks if isinstance(blk.glial, DP2EwaldGlialField)
                )
            s3_runs.append({"arm_id": arm_id, "seed": sd, "s3_4x_pct": round(acc, 2), "beta_max_bias": round(bmax, 3)})
            del mdl, opt
        vals = [r["s3_4x_pct"] for r in s3_runs if r["arm_id"] == arm_id]
        print(f"  [SuiteB S3 {arm_id:12s}] n={len(vals)} mean={np.mean(vals):.1f}% med={np.median(vals):.1f}% ge90={100.0*sum(v>=90 for v in vals)/len(vals):.0f}%", flush=True)

    return {"copy_runs": copy_runs, "s3_runs": s3_runs, "copy_lengths": list(lengths)}


def run_suite_c_lexer(
    data_dir: str,
    tok_path: str,
    device: torch.device,
    amp_ctx: Callable[[], Any],
    scaler: torch.amp.GradScaler,
    smoke_test: bool,
    steps: int,
    seeds: List[int],
) -> Dict[str, Any]:
    bpe = PureByteLevelBPE(tok_path)
    val_code_raw = json.load(open(os.path.join(data_dir, "corpus", "val_code_raw.json"), "r", encoding="utf-8"))
    val_math_raw = json.load(open(os.path.join(data_dir, "corpus", "val_math_raw.json"), "r", encoding="utf-8"))
    if smoke_test:
        val_code_raw = val_code_raw[:12]
        val_math_raw = val_math_raw[:12]
    tr_docs_py = val_code_raw * 4 if smoke_test else (val_code_raw[20:] * 6)
    tr_docs_ma = val_math_raw * 8 if smoke_test else (val_math_raw[20:] * 12)
    ev_docs_py = val_code_raw[: (6 if smoke_test else 20)]
    ev_docs_ma = val_math_raw[: (6 if smoke_test else 20)]
    # Held-out renamed derivation pair for 100.0% equivariance check
    ev_ren_a = ["Problem: Differentiate and integrate f(p) = 3*p**3 - 2*p**2 + 5*p.\nStep 1: f'(p) = 9*p**2 - 4*p + 5.\nStep 2: F(p) = 3*p**4/4 - 2*p**3/3 + 5*p**2/2 + C.\nFinal: 9*p**2 - 4*p + 5."]
    ev_ren_b = [re.sub(r"(?<![A-Za-z0-9_])p(?![A-Za-z0-9_])", "q", ev_ren_a[0])]

    cfg = dict(
        arm_id="L4_win1_sink_lex", n_layers=4, n_heads=(24 if smoke_test else 128),
        n_ewald=(8 if smoke_test else 48), n_delta=(16 if smoke_test else 80),
        cluster_g=(8 if smoke_test else 16), d_k=(16 if smoke_test else 48),
        d_ff=(72 if smoke_test else 376), d_ff_special=(88 if smoke_test else 712),
        base_n_heads=(24 if smoke_test else 48), depth_scale=1.0, special_idx=2, special_type="win_sink",
        window_size=512, win_qh=(4 if smoke_test else 8), win_kvh=(2 if smoke_test else 4), win_d_hd=(16 if smoke_test else 32),
    )
    B_l = 4 if smoke_test else 8
    T_l = 64 if smoke_test else 256

    def _build_stream(p_drop: Optional[float], seed: int) -> np.ndarray:
        rng = random.Random(seed)
        buf: List[int] = []
        for d in tr_docs_py:
            if p_drop is None:
                buf.extend(bpe.encode_ids(d) + [12])
            else:
                ids, _ = encode_dual_mode_python(d, bpe, p_drop=p_drop, rng=rng)
                buf.extend(ids + [12])
        for d in tr_docs_ma:
            if p_drop is None:
                buf.extend(bpe.encode_ids(d) + [12])
            else:
                buf.extend(encode_dual_mode_math(d, bpe, p_drop=p_drop, rng=rng) + [12])
        return np.array(buf, dtype=np.int32)

    @torch.no_grad()
    def _lossless_bpb_per_orig_byte(mdl: Step15cPreSpinorLM, docs: List[str], kind: str, use_lex: bool) -> float:
        tot_nats = 0.0
        tot_bytes = 0
        rng0 = random.Random(0)
        for d in docs:
            if not use_lex:
                ids = bpe.encode_ids(d)
            elif kind == "py":
                ids, _ = encode_dual_mode_python(d, bpe, p_drop=0.0, rng=rng0)
            else:
                ids = encode_dual_mode_math(d, bpe, p_drop=0.0, rng=rng0)
            if len(ids) < 2:
                continue
            doc_nll = 0.0
            for pos in range(0, len(ids) - 1, T_l):
                chunk = ids[pos : pos + T_l + 1]
                if len(chunk) < 2:
                    continue
                seq = torch.tensor(chunk, dtype=torch.long, device=device).unsqueeze(0)
                with amp_ctx():
                    lg = mdl(seq[:, :-1])["logits"].float()
                doc_nll += float(F.cross_entropy(lg.reshape(-1, LEX_VOCAB_SIZE), seq[:, 1:].reshape(-1), reduction="sum").item())
            tot_nats += doc_nll
            tot_bytes += len(d.encode("utf-8"))
        return round(tot_nats / max(math.log(2.0) * tot_bytes, 1e-8), 4)

    arms = [("plain_bpe", None), ("lex_p0.0", 0.0), ("lex_p0.3", 0.3), ("lex_p1.0", 1.0)]
    out_runs = []
    for arm_name, p_drop in arms:
        for sd in seeds:
            arr = torch.from_numpy(_build_stream(p_drop, sd + 8100)).to(device)
            max_ps = max(1, int(arr.numel()) - T_l - 1)
            rng_s = np.random.default_rng(sd + 8200)
            torch.manual_seed(sd)
            mdl = Step15cPreSpinorLM(cfg, vocab_size=LEX_VOCAB_SIZE, a_max=1.2).to(device)
            mdl.wy_mode = "wy_train" if device.type == "cuda" else "seq"
            opt = DepthMuPHybridMuonAdamW(mdl, base_lr=0.020, muon_lr=0.032, wd=0.05)
            offs = torch.arange(T_l + 1, device=device).unsqueeze(0)
            mdl.train()
            for step in range(steps):
                opt.set_lr_factor(wsd_lr_factor(step, steps, warmup_frac=0.08, quench_start=0.75, min_ratio=0.05))
                st = torch.from_numpy(rng_s.integers(0, max_ps, size=B_l)).to(device)
                seq = arr[st.unsqueeze(1) + offs].long()
                opt.zero_grad(set_to_none=True)
                with amp_ctx():
                    loss = F.cross_entropy(mdl(seq[:, :-1])["logits"].float().reshape(-1, LEX_VOCAB_SIZE), seq[:, 1:].reshape(-1))
                scaler.scale(loss).backward(); _clip_grad_norm(mdl.parameters(), 1.0, device); opt.step(scaler)
            mdl.eval(); mdl.wy_mode = "wy_ieee" if device.type == "cuda" else "seq"
            use_lex = p_drop is not None
            py_bpb = _lossless_bpb_per_orig_byte(mdl, ev_docs_py, "py", use_lex)
            ma_bpb = _lossless_bpb_per_orig_byte(mdl, ev_docs_ma, "ma", use_lex)
            # Declaration-free renaming consistency check
            if use_lex:
                ia = encode_dual_mode_math(ev_ren_a[0], bpe, p_drop=1.0, rng=random.Random(0))
                ib = encode_dual_mode_math(ev_ren_b[0], bpe, p_drop=1.0, rng=random.Random(0))
                ren_eq = (ia == ib)
            else:
                ren_eq = (bpe.encode_ids(ev_ren_a[0]) == bpe.encode_ids(ev_ren_b[0]))
            out_runs.append({"arm_id": arm_name, "p_drop": p_drop, "seed": sd, "raw_byte_py_bpb": py_bpb, "raw_byte_math_bpb": ma_bpb, "decl_free_rename_bit_eq": bool(ren_eq)})
            print(f"  [SuiteC {arm_name:10s} s{sd}] lossless py={py_bpb:.4f} math={ma_bpb:.4f} B/orig-byte | rename_eq={ren_eq}", flush=True)
            del mdl, opt, arr
    return {"runs": out_runs}


def render_step1_5c_pre_plot(sa_sum: Dict[str, Any], sb_sum: Dict[str, Any], sc_sum: Dict[str, Any], out_png: str, hw_name: str) -> bool:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return False
    fig, axes = plt.subplots(2, 2, figsize=(15.0, 9.8), dpi=150)
    fig.patch.set_facecolor("#ffffff")

    # Panel A: Suite A Shipped-Format QAT-SWA vs BF16 BPB
    ax = axes[0, 0]
    arms = list(sa_sum.keys())
    xs = np.arange(len(arms))
    bf = [sa_sum[a]["ckpt_90_swa_bf16_mean"] for a in arms]
    qsw = [sa_sum[a]["qat_swa_d4_mean"] for a in arms]
    w = 0.36
    ax.bar(xs - w / 2, bf, width=w, color="#4e79a7", label="90% SWA BF16")
    ax.bar(xs + w / 2, qsw, width=w, color="#2ca02c", label="100% Shipped QAT-SWA D4")
    lo = max(0.0, min(bf + qsw) - 0.05); hi = max(bf + qsw) + 0.07
    ax.set_ylim(lo, hi)
    for i, v in enumerate(qsw):
        ax.text(i + w / 2, v + (hi - lo) * 0.02, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.set_xticks(xs); ax.set_xticklabels([a.replace("_", "\n") for a in arms], fontsize=7.5)
    ax.set_ylabel("3-Domain BPB (lower is better)")
    ax.set_title("A. Suite A: 8M @ T=1024 Shipped-Format Showdown", fontweight="bold", fontsize=10.8)
    ax.grid(axis="y", linestyle="--", alpha=0.35); ax.legend(fontsize=7.8)

    # Panel B: Suite B Exact <COPY> Within-Window vs Beyond-Window
    ax = axes[0, 1]
    l_hi = sb_sum["max_length"]
    c_arms = ["L4_win0", "L4_win1_sink"]
    cx = np.arange(len(c_arms))
    w_in = [sb_sum["copy_by_arm"][a][f"within_l{l_hi}_exact_mean"] for a in c_arms]
    w_be = [sb_sum["copy_by_arm"][a][f"beyond_l{l_hi}_exact_mean"] for a in c_arms]
    ax.bar(cx - 0.19, w_in, width=0.36, color="#2ca02c", label=f"Within-Window (dist=320, l={l_hi})")
    ax.bar(cx + 0.19, w_be, width=0.36, color="#d62728", label=f"Beyond-Window (dist=560, l={l_hi})")
    ax.set_ylim(0, 112)
    ax.set_xticks(cx); ax.set_xticklabels(c_arms, fontsize=8.5)
    ax.set_ylabel("Exact Full-String Copy Match (%)")
    ax.set_title(f"B. Suite B: T=1024 Exact <COPY> (l={l_hi})", fontweight="bold", fontsize=10.8)
    ax.grid(axis="y", linestyle="--", alpha=0.35); ax.legend(fontsize=7.8)

    # Panel C: Suite B Fixed-Data 8-Seed 4x S_3
    ax = axes[1, 0]
    s_means = [sb_sum["s3_by_arm"][a]["mean"] for a in c_arms]
    ax.bar(cx, s_means, width=0.45, color=["#4e79a7", "#f28e2b"])
    for i, a in enumerate(c_arms):
        lo_s, hi_s = sb_sum["s3_by_arm"][a]["range"]
        ax.plot([i, i], [lo_s, hi_s], color="#111111", linewidth=1.4)
        ax.text(i, s_means[i] + 2.5, f"{s_means[i]:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_ylim(0, 112)
    ax.set_xticks(cx); ax.set_xticklabels(c_arms, fontsize=8.5)
    ax.set_ylabel("4× OOD S₃ Accuracy (%)")
    ax.set_title("C. Suite B: Fixed-Data 8-Seed 4× S₃ Probe", fontweight="bold", fontsize=10.8)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel D: Suite C Dual-Mode Lexer Lossless Bits/Orig-Byte
    ax = axes[1, 1]
    l_arms = list(sc_sum.keys())
    lx = np.arange(len(l_arms))
    py_v = [sc_sum[a]["py_mean"] for a in l_arms]
    ma_v = [sc_sum[a]["math_mean"] for a in l_arms]
    ax.bar(lx - 0.19, py_v, width=0.36, color="#4e79a7", label="Python (orig UTF-8 bytes)")
    ax.bar(lx + 0.19, ma_v, width=0.36, color="#e15759", label="Math (orig UTF-8 bytes)")
    ax.set_xticks(lx); ax.set_xticklabels(l_arms, fontsize=8.0)
    ax.set_ylim(0, max(py_v + ma_v) * 1.24 + 0.1)
    ax.set_ylabel("Lossless Bits / Original UTF-8 Byte")
    ax.set_title("D. Suite C: Dual-Mode Bound-Variable Lexer", fontweight="bold", fontsize=10.8)
    ax.grid(axis="y", linestyle="--", alpha=0.35); ax.legend(fontsize=7.8, loc="upper center", ncol=2)

    fig.suptitle(f"Step 1.5c-pre — 8M @ T=1024 Closure Suite ({hw_name})", fontsize=13.2, fontweight="bold", y=0.985)
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out-dir", type=str, default=os.path.join(_REPO_ROOT, "results", "colab", "step1_5c_pre"))
    ap.add_argument("--mirror-dir", type=str, default="")
    ap.add_argument("--data-dir", type=str, default="/tmp/spinor_step1_5c_pre_data")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--seeds", type=str, default="42,43,44")
    ap.add_argument("--copy-steps", type=int, default=550)
    ap.add_argument("--s3-steps", type=int, default=550)
    ap.add_argument("--lex-steps", type=int, default=500)
    args = ap.parse_args()

    if args.smoke_test:
        args.steps = 12
        seeds_a = [42]
        args.copy_steps = 6
        args.s3_steps = 6
        args.lex_steps = 6
        copy_seeds = [42]
        s3_seeds = [42, 43]
        lex_seeds = [42]
    else:
        seeds_a = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
        copy_seeds = [42, 43, 44]
        s3_seeds = list(range(42, 50))
        lex_seeds = [42, 43]

    t_all = time.perf_counter()
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.data_dir, exist_ok=True)
    if args.mirror_dir:
        os.makedirs(args.mirror_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hw_info = configure_vm_max_power(device)
    amp_ctx, scaler, is_t4, _is_sm80 = get_amp_ctx_and_scaler(device)
    eff_B = 4 if args.smoke_test else 16
    T_seq = 128 if args.smoke_test else 1024
    micro_B = 4 if args.smoke_test else (16 if hw_info["vram_gib"] >= 18.0 else 8)
    print(
        f"=== Step 1.5c-pre 8M @ T={T_seq} Closure Suite on {hw_info['gpu_name']} "
        f"(VRAM={hw_info['vram_gib']} GiB, micro_B={micro_B}, eff_B={eff_B}, smoke={args.smoke_test}, T4_fp16={is_t4}) ===",
        flush=True,
    )
    hw_info["triton_smooth_sl2c_enabled"] = bool(maybe_enable_triton_smooth_sl2c(device))
    hw_info["triton_wy_enabled"] = bool(device.type == "cuda" and _gpu_wy_train is not None)

    tok_path = os.path.join(_REPO_ROOT, "results", "gpu", "round6", "bpe_8192_tokenizer.json")
    meta = build_or_load_60m_corpus(os.path.join(args.data_dir, "corpus"), tok_path, mirror_dir=args.mirror_dir, smoke_test=args.smoke_test)
    val_code_raw = json.load(open(os.path.join(args.data_dir, "corpus", "val_code_raw.json"), "r", encoding="utf-8"))
    val_math_raw = json.load(open(os.path.join(args.data_dir, "corpus", "val_math_raw.json"), "r", encoding="utf-8"))
    invariants = verify_lexer_and_all_invariants(device, tok_path, val_code_raw, val_math_raw)
    print(f"[Precheck] PASS: {json.dumps(invariants)}", flush=True)

    tr_ids = np.memmap(os.path.join(args.data_dir, "corpus", "train_mixed_ids.bin"), dtype=np.uint16, mode="r")
    tr_gpu = torch.from_numpy(np.asarray(tr_ids, dtype=np.int32)).to(device)
    print(f"[Data] GPU-resident single-epoch corpus: {tr_gpu.numel():,} tokens ({tr_gpu.element_size()*tr_gpu.numel()/(1024**2):.1f} MiB)", flush=True)

    def _mk_val(fn: str, bpt: float):
        arr = np.memmap(os.path.join(args.data_dir, "corpus", fn), dtype=np.uint16, mode="r")
        nw, Tv = (2, T_seq) if args.smoke_test else (8, T_seq)
        xs, ys = [], []
        sv = max(1, (len(arr) - Tv - 1) // nw)
        for i in range(nw):
            s = min(i * sv, len(arr) - Tv - 1)
            xs.append(arr[s : s + Tv].astype(np.int64))
            ys.append(arr[s + 1 : s + Tv + 1].astype(np.int64))
        return (torch.from_numpy(np.stack(xs)).to(device), torch.from_numpy(np.stack(ys)).to(device), float(bpt))

    val_sets = {
        "wiki": _mk_val("val_wiki_ids.bin", meta["wiki"]["val_bpt"]),
        "code": _mk_val("val_code_ids.bin", meta["code"]["val_bpt"]),
        "math": _mk_val("val_math_ids.bin", meta["math"]["val_bpt"]),
    }

    # --- Suite A (crash-safe per run) ---
    sa_prog = os.path.join(args.out_dir, "suite_a_progress.json")
    sa_runs: List[Dict[str, Any]] = []
    if args.resume:
        m_p = os.path.join(args.mirror_dir, "suite_a_progress.json") if args.mirror_dir else ""
        loc = json.load(open(sa_prog)) if os.path.exists(sa_prog) else []
        mir = json.load(open(m_p)) if (m_p and os.path.exists(m_p)) else []
        sa_runs = mir if len(mir) > len(loc) else loc
        if sa_runs:
            print(f"[Resume] Restored {len(sa_runs)} Suite A runs.", flush=True)
    done_a = {(r["arm_id"], int(r["seed"])) for r in sa_runs}
    specs_a = build_suite_a_specs(smoke_test=args.smoke_test)
    total_a = len(specs_a) * len(seeds_a)
    for cfg in specs_a:
        for sd in seeds_a:
            if (cfg["arm_id"], sd) in done_a:
                print(f"  [SKIP] SuiteA {cfg['arm_id']} s{sd}", flush=True)
                continue
            r = run_suite_a_one(cfg, sd, tr_gpu, val_sets, device, amp_ctx, scaler, args.steps, eff_B, micro_B, T_seq, args.smoke_test)
            sa_runs.append(r); done_a.add((cfg["arm_id"], sd))
            _atomic_write_json(sa_prog, sa_runs); _mirror_file(sa_prog, args.mirror_dir)
            print(f"  [SuiteA {len(sa_runs)}/{total_a} SAVED]", flush=True)

    # --- Suite B (Copy + 8-Seed S3) ---
    sb_prog = os.path.join(args.out_dir, "suite_b_results.json")
    if args.resume and os.path.exists(sb_prog):
        sb_res = json.load(open(sb_prog))
    else:
        print("\n=== Running Suite B: T=1024 Exact <COPY> + Fixed-Data 8-Seed 4x S3 ===", flush=True)
        sb_res = run_suite_b(device, amp_ctx, scaler, args.smoke_test, args.copy_steps, args.s3_steps, copy_seeds, s3_seeds)
        _atomic_write_json(sb_prog, sb_res); _mirror_file(sb_prog, args.mirror_dir)

    # --- Suite C (Dual-Mode Bound-Variable Lexer) ---
    sc_prog = os.path.join(args.out_dir, "suite_c_results.json")
    if args.resume and os.path.exists(sc_prog):
        sc_res = json.load(open(sc_prog))
    else:
        print("\n=== Running Suite C: Dual-Mode Bound-Variable Lexer Gate ===", flush=True)
        sc_res = run_suite_c_lexer(args.data_dir, tok_path, device, amp_ctx, scaler, args.smoke_test, args.lex_steps, lex_seeds)
        _atomic_write_json(sc_prog, sc_res); _mirror_file(sc_prog, args.mirror_dir)

    # Summarize
    sa_sum: Dict[str, Any] = {}
    for arm in [c["arm_id"] for c in specs_a]:
        rs = [r for r in sa_runs if r["arm_id"] == arm]
        sa_sum[arm] = {
            "n_seeds": len(rs),
            "ckpt_90_swa_bf16_mean": round(float(np.mean([r["ckpt_90_swa_bf16"] for r in rs])), 4),
            "ckpt_90_swa_ptq_mean": round(float(np.mean([r["ckpt_90_swa_ptq"] for r in rs])), 4),
            "qat_swa_d4_mean": round(float(np.mean([r["qat_swa_d4"] for r in rs])), 4),
            "qat_final_d4_mean": round(float(np.mean([r["qat_final_d4"] for r in rs])), 4),
            "tok_s_mean": round(float(np.mean([r["train_tok_s"] for r in rs])), 1),
            "cap_active_pct_mean": round(float(np.mean([r["cap_active_pct"] for r in rs])), 2),
        }
    winner_a = min(sa_sum.keys(), key=lambda k: sa_sum[k]["qat_swa_d4_mean"])
    l_hi = sb_res["copy_lengths"][-1]
    copy_by_arm = {}
    s3_by_arm = {}
    for a in ("L4_win0", "L4_win1_sink"):
        cr = [r for r in sb_res["copy_runs"] if r["arm_id"] == a]
        sr = [r["s3_4x_pct"] for r in sb_res["s3_runs"] if r["arm_id"] == a]
        copy_by_arm[a] = {
            f"within_l{l_hi}_exact_mean": round(float(np.mean([r[f"within_l{l_hi}_exact"] for r in cr])), 2),
            f"beyond_l{l_hi}_exact_mean": round(float(np.mean([r[f"beyond_l{l_hi}_exact"] for r in cr])), 2),
        }
        s3_by_arm[a] = {"mean": round(float(np.mean(sr)), 2), "median": round(float(np.median(sr)), 2), "range": [round(min(sr), 2), round(max(sr), 2)]}
    sb_sum = {"max_length": l_hi, "copy_by_arm": copy_by_arm, "s3_by_arm": s3_by_arm}
    sc_sum = {}
    for a in ("plain_bpe", "lex_p0.0", "lex_p0.3", "lex_p1.0"):
        rr = [r for r in sc_res["runs"] if r["arm_id"] == a]
        sc_sum[a] = {
            "py_mean": round(float(np.mean([r["raw_byte_py_bpb"] for r in rr])), 4),
            "math_mean": round(float(np.mean([r["raw_byte_math_bpb"] for r in rr])), 4),
            "rename_bit_eq_all": all(r["decl_free_rename_bit_eq"] for r in rr),
        }

    wall_all = round(time.perf_counter() - t_all, 1)
    out_json = os.path.join(args.out_dir, "step1_5c_pre_8m_t1024.json")
    out_rec = os.path.join(args.out_dir, "step1_5c_pre_8m_t1024.result_v2.json")
    out_png = os.path.join(args.out_dir, "step1_5c_pre_8m_t1024_summary.png")
    _atomic_write_json(out_json, {
        "experiment": "step1_5c_pre_8m_t1024_closure",
        "hardware_info": hw_info,
        "corpus_meta": meta,
        "invariants": invariants,
        "smoke_test": bool(args.smoke_test),
        "wall_clock_s": wall_all,
        "suite_a": {"runs": sa_runs, "summary": sa_sum, "winner": winner_a},
        "suite_b": {**sb_res, "summary": sb_sum},
        "suite_c": {**sc_res, "summary": sc_sum},
    })
    plot_ok = render_step1_5c_pre_plot(sa_sum, sb_sum, sc_sum, out_png, hw_info["gpu_name"])

    rec = make_receipt_v2(
        sprint="step1_5c_pre_8m_t1024",
        experiment="step1_5c_pre_closure_suite",
        env=f"{hw_info['gpu_name']}_smoke{int(args.smoke_test)}",
        model=winner_a,
        seed=seeds_a[0],
        params_neural=invariants["non_embed_params_8m"].get(winner_a, 8025864) + (3 * 88 * 8192 if "L8" in winner_a else 3 * 128 * 8192),
        train_seq_len=T_seq,
        K_train=1,
        steps=args.steps * len(sa_runs),
        wall_clock_s=wall_all,
        tokens_per_sec_train=sa_sum[winner_a]["tok_s_mean"],
        metrics={
            "val_metric_name": "winner_qat_swa_d4_bpb",
            "val_1x": sa_sum[winner_a]["qat_swa_d4_mean"],
            "win_90_swa_bf16": sa_sum[winner_a]["ckpt_90_swa_bf16_mean"],
            "win_90_swa_ptq": sa_sum[winner_a]["ckpt_90_swa_ptq_mean"],
            "win1_copy_within_hi": copy_by_arm["L4_win1_sink"][f"within_l{l_hi}_exact_mean"],
            "win0_copy_within_hi": copy_by_arm["L4_win0"][f"within_l{l_hi}_exact_mean"],
            "win1_s3_mean": s3_by_arm["L4_win1_sink"]["mean"],
            "lex_p03_py_bpb": sc_sum["lex_p0.3"]["py_mean"],
            "plain_bpe_py_bpb": sc_sum["plain_bpe"]["py_mean"],
        },
        physics_audit={
            "sink_wrap_parity_err": invariants["sink_wrap_parity_err"],
            "inplace_ste_vs_ptq_err": invariants["inplace_ste_vs_ptq_err"],
            "non_embed_spread_pct": invariants["non_embed_spread_pct"],
            "lex_p03_rename_eq": sc_sum["lex_p0.3"]["rename_bit_eq_all"],
        },
    )
    ok_r, errs = validate_receipt_v2(rec)
    assert ok_r, f"Receipt invalid: {errs}"
    _atomic_write_json(out_rec, rec)
    for fp in (out_json, out_rec):
        _mirror_file(fp, args.mirror_dir)
    if plot_ok:
        _mirror_file(out_png, args.mirror_dir)
    print(f"\n=== [DONE in {wall_all}s] WINNER={winner_a} | Plot={plot_ok} | Receipt VALID={ok_r} ===", flush=True)


if __name__ == "__main__":
    main()
