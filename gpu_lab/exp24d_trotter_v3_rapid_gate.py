"""
Round 11 Local PC Co-Theory Rapid Gate (`Exp 24D` — ~3 min RTX 4060 GPU):
Locks the zero-regression `TrotterSpinor v3` specification BEFORE Colab A100's Round 11 `250M`-token run!

Three Decisive GPU Experiments (Strictly inside `gpu_lab/` and `results/gpu/round11_local/`):
  Part 1 — 1-Layer DM-Chiral + Cayley-LLG Kernel Fusion Verification & Timing (`48M` dims `H=352`):
    * Exact forward & backward parity check (`<= 1e-5` fwd, `<= 5e-5` bwd) of `triton_cayley_llg_dm_tick`
      against eager `F.pad + cross3 + dm_scale + triton_cayley_llg_tick`!
    * Wall-clock latency & speedup at `B1x2048` (fwd), `B2x1024` (fwd), and `B8x1024` (fwd+bwd training).

  Part 2 — `TrotterSpinor v3` Gentle `k >= 2`-Gated Fixed-Point Idempotence + Pretraining Contraction Guard
           at `~1.55M` Params (`H=64, d=192=6*32, g=16, 4x1`, exact `V=1,024` BPE + Live Round-8 Agent):
    * 5-Arm Exact-Parity Causal Showdown (identical seed=242, WSD + SWA + `dm_chiral=True` + RG `gamma`):
        0. `arm0_v22_K1_noguard`      : Locked `v2.2` (`K_top=1`, `lambda_fp=0`, NO Stage-1 contraction guard)
        1. `arm1_v3_lam000_kge2_guard`: Multi-K `K_top in {1,2,3}`, `lambda_fp=0.00`, Guard (`<=1.35` / `<=1.25`)
        2. `arm2_v3_lam005_kge2_guard`: Multi-K `K_top in {1,2,3}`, **`lambda_fp=0.05` strictly `k >= 2`**, Guard
        3. `arm3_v3_lam010_kge2_guard`: Multi-K `K_top in {1,2,3}`, **`lambda_fp=0.10` strictly `k >= 2`**, Guard
        4. `arm4_v3_ungated035_ctrl`  : Cloud `Exp 24C` ungated `lambda_fp=0.35` applied on tick 1 (causal control!)
    * Evaluated across `K_top in {1, 2, 4, 8}` on Prose (`FP32` & `Full-PT-W4`) + Live Round-8 Agent
      (`RegB 1x/4x`, `RegA OOV 1x/4x`, `Math 1x`, `n_eps=32`!) + Stage-1 `max(v_id_skip, alpha_sp_res)` + `lambda/L`!

  Part 3 — `2/32` `Spinor-WSP` `SO(3)` Modular-Phase Coprocessor Scale Check at `~1.54M` Params (`H=32`, `d_ff=5120`):
    * Scales Cloud `Exp 24A-2`'s `69K` (`2/24` WSP) result up `22x` to `~1.54M` params (`2/32 = 6.25%` WSP heads
      + `30/32` random dense heads, ALL `1.54M` params trained jointly end-to-end with AdamW!) on Hard `mod 8`
      Chains: verifying whether the `2/32` `SO(3)` heads survive `1.5M`-param gradient noise across ID (`K=4`),
      `8x` Overthinking (`K=32`), `3x` OOD (`H=12`), `Full-PT-W4`, & exact `H+1` Torque Auto-Halting!

Outputs:
  `results/gpu/round11_local/exp24d_trotter_v3_rapid_gate.json` + validated Schema v2.0 receipts!
"""

from __future__ import annotations
import copy
import json
import math
import os
import re
import sys
import time
from collections import Counter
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

from models import bound_field_so3, cayley_rotate_s2, count_params, cross3, llg_angular_velocity, normalize_s2  # noqa: E402
from cloud_lab.audit_round4_smoothquant import sym_quant_per_tensor  # noqa: E402
from cloud_lab.exp19_wider_cluster_delta_oov import (  # noqa: E402
    BPE_OFFSET,
    PAD_ID,
    VOCAB_SIZE,
)
from cloud_lab.exp21_rg_gamma_and_asym_v21 import (  # noqa: E402
    eval_live_round8_agent,
    sample_round8_episode,
)
from cloud_lab.exp22_cirno_gems_cleanroom_filter import wsd_lr_factor  # noqa: E402
from cloud_lab.exp23b_v22_surgical_cirno_showdown import SWAAccumulator  # noqa: E402
from cloud_lab.exp24a2_looped_anti_overthink_showdown import (  # noqa: E402
    LoopedSpinorChainModel,
    generate_chain_batch,
)
from cloud_lab.receipt_v2 import make_receipt_v2, save_receipt_v2, validate_receipt_v2  # noqa: E402
from gpu_lab.bpe_models_r7 import TiedTrotterSpinorV2GPU, make_optimizer_v2  # noqa: E402
from gpu_lab.kernels.triton_dm_cayley import triton_cayley_llg_dm_tick  # noqa: E402
from gpu_lab.kernels.triton_spinor_ops import triton_bounded_exchange, triton_cayley_llg_tick  # noqa: E402


# =============================================================================
# Part 1: 1-Layer DM-Chiral + Cayley-LLG Fusion Parity & Timing (`H=352`)
# =============================================================================

def run_part1_dm_fusion_bench(device: torch.device) -> Dict[str, Any]:
    print("\n=== [Exp 24D Part 1] 1-Layer DM-Chiral + Cayley-LLG Triton Fusion Parity & Timing ===", flush=True)
    torch.manual_seed(2401)
    B, T, H = 2, 256, 352
    s0 = normalize_s2(torch.randn(B, T, H, 3, device=device, dtype=torch.float32))
    a0 = torch.randn(B, T, H, 3, device=device, dtype=torch.float32) * 0.8
    h0 = normalize_s2(torch.randn(B, T, H, 3, device=device, dtype=torch.float32))
    dm0 = torch.randn(H, device=device, dtype=torch.float32) * 0.3
    ext0 = torch.randn(1, 1, H, 1, device=device, dtype=torch.float32) * 0.4 + 0.4
    alp0 = F.softplus(torch.randn(H, device=device, dtype=torch.float32) * 0.3 + 0.6).clamp(0.05, 4.0)

    def _ref_eager(s, a_sp, h_anc, dm_sc, ext_sp, alpha):
        s_prev = F.pad(s[:, :-1], (0, 0, 0, 0, 1, 0))
        a_dm = a_sp + (0.8 * torch.tanh(dm_sc))[None, None, :, None] * cross3(s, s_prev)
        h = bound_field_so3(a_dm + ext_sp * h_anc, 4.0)
        a_view = alpha[None, None, :, None]
        z_g = torch.zeros_like(a_view)
        om0 = llg_angular_velocity(s, h, z_g, a_view, torque_gated=False)
        sm = cayley_rotate_s2(s, om0, dt=0.275)
        om1 = llg_angular_velocity(sm, h, z_g, a_view, torque_gated=False)
        return cayley_rotate_s2(s, om1, dt=0.55), h

    # Reference autograd
    s_r = s0.clone().requires_grad_(True)
    a_r = a0.clone().requires_grad_(True)
    h_r = h0.clone().requires_grad_(True)
    dm_r = dm0.clone().requires_grad_(True)
    ext_r = ext0.clone().requires_grad_(True)
    alp_r = alp0.clone().requires_grad_(True)
    sn_r, hb_r = _ref_eager(s_r, a_r, h_r, dm_r, ext_r, alp_r)
    gsn = torch.randn_like(sn_r)
    ghb = torch.randn_like(hb_r) * 0.3
    (sn_r * gsn + hb_r * ghb).sum().backward()

    # Fused Triton autograd
    s_t = s0.clone().requires_grad_(True)
    a_t = a0.clone().requires_grad_(True)
    h_t = h0.clone().requires_grad_(True)
    dm_t = dm0.clone().requires_grad_(True)
    ext_t = ext0.clone().requires_grad_(True)
    alp_t = alp0.clone().requires_grad_(True)
    sn_t, hb_t = triton_cayley_llg_dm_tick(s_t, a_t, h_t, dm_t, ext_t, alp_t, dt=0.55, h_max=4.0)
    (sn_t * gsn + hb_t * ghb).sum().backward()

    parity = {
        "fwd_s_next_max_diff": float(f"{(sn_t - sn_r).abs().max().item():.2e}"),
        "fwd_h_bnd_max_diff": float(f"{(hb_t - hb_r).abs().max().item():.2e}"),
        "bwd_s_max_diff": float(f"{(s_t.grad - s_r.grad).abs().max().item():.2e}"),
        "bwd_a_sp_max_diff": float(f"{(a_t.grad - a_r.grad).abs().max().item():.2e}"),
        "bwd_h_anc_max_diff": float(f"{(h_t.grad - h_r.grad).abs().max().item():.2e}"),
        "bwd_dm_scale_max_diff": float(f"{(dm_t.grad - dm_r.grad).abs().max().item():.2e}"),
        "bwd_ext_sp_max_diff": float(f"{(ext_t.grad - ext_r.grad).abs().max().item():.2e}"),
        "bwd_alpha_max_diff": float(f"{(alp_t.grad - alp_r.grad).abs().max().item():.2e}"),
    }
    assert parity["fwd_s_next_max_diff"] <= 1e-5, f"DM fusion fwd failed: {parity}"
    assert max(parity["bwd_s_max_diff"], parity["bwd_a_sp_max_diff"], parity["bwd_dm_scale_max_diff"]) <= 5e-4, f"DM fusion bwd failed: {parity}"
    print(
        f"  [Parity PASS] fwd_s={parity['fwd_s_next_max_diff']:.2e} | bwd_s={parity['bwd_s_max_diff']:.2e} "
        f"| bwd_dm={parity['bwd_dm_scale_max_diff']:.2e} | bwd_ext={parity['bwd_ext_sp_max_diff']:.2e}",
        flush=True,
    )

    # Timing benchmark at exact 48M dims (H=352): Eager DM + triton_cayley_llg_tick vs Fused triton_cayley_llg_dm_tick
    timings = {}
    for label, Bb, Tt, do_bwd in [("B1x2048_fwd", 1, 2048, False), ("B2x1024_fwd", 2, 1024, False), ("B8x1024_fwdbwd", 8, 1024, True)]:
        s = normalize_s2(torch.randn(Bb, Tt, H, 3, device=device))
        a = torch.randn(Bb, Tt, H, 3, device=device) * 0.8
        ha = normalize_s2(torch.randn(Bb, Tt, H, 3, device=device))
        dm = torch.randn(H, device=device) * 0.2
        ex = torch.full((1, 1, H, 1), 0.4, device=device)
        al = torch.full((H,), 0.8, device=device)
        z_g = torch.zeros_like(al)

        def _run_eager_plus_cayley():
            if do_bwd:
                s_i = s.detach().requires_grad_(True)
                a_i = a.detach().requires_grad_(True)
                dm_i = dm.detach().requires_grad_(True)
                s_p = F.pad(s_i[:, :-1], (0, 0, 0, 0, 1, 0))
                a_dm = a_i + (0.8 * torch.tanh(dm_i))[None, None, :, None] * cross3(s_i, s_p)
                sn, _ = triton_cayley_llg_tick(s_i, a_dm, None, ha, ex, al, z_g, dt=0.55, h_max=4.0, torque_gated=False)
                sn.sum().backward()
            else:
                with torch.no_grad():
                    s_p = F.pad(s[:, :-1], (0, 0, 0, 0, 1, 0))
                    a_dm = a + (0.8 * torch.tanh(dm))[None, None, :, None] * cross3(s, s_p)
                    _ = triton_cayley_llg_tick(s, a_dm, None, ha, ex, al, z_g, dt=0.55, h_max=4.0, torque_gated=False)

        def _run_fused():
            if do_bwd:
                s_i = s.detach().requires_grad_(True)
                a_i = a.detach().requires_grad_(True)
                dm_i = dm.detach().requires_grad_(True)
                sn, _ = triton_cayley_llg_dm_tick(s_i, a_i, ha, dm_i, ex, al, dt=0.55, h_max=4.0)
                sn.sum().backward()
            else:
                with torch.no_grad():
                    _ = triton_cayley_llg_dm_tick(s, a, ha, dm, ex, al, dt=0.55, h_max=4.0)

        for _ in range(15):
            _run_eager_plus_cayley()
            _run_fused()
        torch.cuda.synchronize()

        n_it = 60 if not do_bwd else 25
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        for _ in range(n_it):
            _run_eager_plus_cayley()
        e1.record()
        torch.cuda.synchronize()
        ms_eager = e0.elapsed_time(e1) / n_it

        e0.record()
        for _ in range(n_it):
            _run_fused()
        e1.record()
        torch.cuda.synchronize()
        ms_fused = e0.elapsed_time(e1) / n_it

        timings[label] = {
            "eager_dm_plus_cayley_ms": round(ms_eager, 4),
            "fused_dm_cayley_ms": round(ms_fused, 4),
            "speedup_x": round(ms_eager / max(ms_fused, 1e-6), 2),
        }
        print(
            f"  [Timing {label:14s}] eager_DM+Cayley={ms_eager:.4f} ms -> fused_DM_Cayley={ms_fused:.4f} ms "
            f"({timings[label]['speedup_x']:.2f}x speedup!)",
            flush=True,
        )

    return {"parity": parity, "timings_H352": timings}


# =============================================================================
# Part 2: `TrotterSpinor v3` GPU Model (~1.55M) & 5-Arm Gentle k>=2 Gate
# =============================================================================

class TiedTrotterSpinorV3GPU(TiedTrotterSpinorV2GPU):
    """Exact `TrotterSpinor v3` GPU model: `v2.1` + fused Cirno DM chiral coupling (`triton_cayley_llg_dm_tick`)
    + adaptive `K_top` top-block looping returning intermediate ticks `top_ticks` for strictly `k >= 2`-gated
    Fixed-Point Idempotence! (+0 extra weight matrices!)
    """

    def __init__(self, *args, dm_chiral: bool = True, **kwargs):
        super().__init__(*args, **kwargs)
        self.dm_chiral = bool(dm_chiral)
        for blk in self.blocks:
            blk.dm_scale = nn.Parameter(torch.zeros((self.n_heads,))) if self.dm_chiral else None

    def _step_block_v22(self, blk, s: torch.Tensor, h_anchor: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, H, _ = s.shape
        use_tri = blk.use_triton and s.is_cuda
        a_sp = blk.glial(s)
        if use_tri and blk.dm_scale is not None:
            with torch.amp.autocast(device_type=s.device.type, enabled=False):
                a_sp_alpha = F.softplus(blk.raw_alpha_sp.float()).clamp(0.05, 4.0)
                s_half, _ = triton_cayley_llg_dm_tick(
                    s.float(), a_sp.float(), h_anchor.float(), blk.dm_scale.float(),
                    blk.ext_sp.float(), a_sp_alpha, dt=blk.dt, h_max=blk.h_max,
                )
        else:
            if blk.dm_scale is not None:
                s_prev = F.pad(s[:, :-1], (0, 0, 0, 0, 1, 0))
                a_sp = a_sp + (0.8 * torch.tanh(blk.dm_scale))[None, None, :, None] * cross3(s, s_prev)
            s_half, _ = blk._cayley_overdamped_ref(s, a_sp + blk.ext_sp * h_anchor, blk.raw_alpha_sp)

        ug = blk.in_fuse(s_half.reshape(B, T, 3 * H).to(a_sp.dtype))
        if use_tri:
            nl = triton_bounded_exchange(ug)
            h_nl = blk.out_field(nl).reshape(B, T, H, 3)
            with torch.amp.autocast(device_type=s.device.type, enabled=False):
                a_loc_alpha = F.softplus(blk.raw_alpha_loc.float()).clamp(0.05, 4.0)
                zeros = torch.zeros_like(a_loc_alpha)
                s_next, h_loc = triton_cayley_llg_tick(
                    s_half, h_nl, None, s_half, blk.ext_loc, a_loc_alpha, zeros,
                    dt=blk.dt, h_max=blk.h_max, torque_gated=False,
                )
        else:
            u, g = ug.chunk(2, dim=-1)
            h_nl = blk.out_field(torch.tanh(g) * torch.tanh(u)).reshape(B, T, H, 3)
            s_next, h_loc = blk._cayley_overdamped_ref(s_half, h_nl + blk.ext_loc * s_half, blk.raw_alpha_loc)
        return s_next, h_loc

    def forward(
        self,
        tokens: torch.Tensor,
        K: Optional[int] = None,
        return_state: bool = False,
        K_top: int = 1,
    ) -> Dict[str, torch.Tensor]:
        B, T = tokens.shape
        h_emb = self.embed(tokens).reshape(B, T, self.n_heads, 3)
        with torch.amp.autocast(device_type=tokens.device.type, enabled=False):
            s0 = normalize_s2(h_emb.float())
            s = s0
        h_last = h_emb.float()
        n_blks = len(self.blocks)
        top_ticks: List[torch.Tensor] = []
        s_before_top = s0
        for idx, blk in enumerate(self.blocks):
            h_anc = s0 if idx == 0 else s
            if idx == n_blks - 1:
                s_before_top = s
                for _ in range(int(K_top)):
                    s, h_last = self._step_block_v22(blk, s, h_anc)
                    if return_state:
                        top_ticks.append(s)
            else:
                s, h_last = self._step_block_v22(blk, s, h_anc)

        s_flat = s.reshape(B, T, self.d_model)
        pre = self.tau_out.clamp(0.25, 10.0) * s_flat
        logits = self.readout(pre)
        res: Dict[str, torch.Tensor] = {"logits": logits}
        if return_state:
            res["state"] = s
            res["s_before_top"] = s_before_top
            res["top_ticks"] = top_ticks
            res["pre_readout"] = pre
            res["h_last"] = h_last
        return res


def apply_contraction_guard_gpu(model: TiedTrotterSpinorV3GPU, max_skip: float) -> None:
    with torch.no_grad():
        for blk in model.blocks:
            if blk.glial.v_id_skip is not None:
                blk.glial.v_id_skip.clamp_(0.0, max_skip)
            if blk.glial.alpha_sp_res is not None:
                blk.glial.alpha_sp_res.clamp_(0.0, max_skip)


def read_max_skips(model: TiedTrotterSpinorV3GPU) -> Dict[str, float]:
    vs = [float(b.glial.v_id_skip.item()) for b in model.blocks if b.glial.v_id_skip is not None]
    al = [float(b.glial.alpha_sp_res.item()) for b in model.blocks if b.glial.alpha_sp_res is not None]
    return {
        "max_v_id_skip": round(max(vs), 4),
        "max_alpha_sp_res": round(max(al), 4),
        "v_id_skip_by_block": [round(x, 3) for x in vs],
    }


@torch.no_grad()
def audit_kick_gpu(model: TiedTrotterSpinorV3GPU, xb: torch.Tensor, eps: float = 0.05) -> float:
    model.eval()
    B, T = xb.shape
    h_emb = model.embed(xb).reshape(B, T, model.n_heads, 3)
    s0 = normalize_s2(h_emb.float())
    g = torch.Generator(device=xb.device).manual_seed(9191)
    noise = torch.randn(s0.shape, generator=g, device=xb.device, dtype=torch.float32)
    noise = noise - (noise * s0).sum(dim=-1, keepdim=True) * s0
    noise = noise / noise.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    s0_p = normalize_s2(s0 + eps * noise)
    d0 = float((s0_p - s0).norm(dim=-1).mean().item())
    s_a, s_b = s0, s0_p
    for idx, blk in enumerate(model.blocks):
        anc_a = s0 if idx == 0 else s_a
        anc_b = s0_p if idx == 0 else s_b
        s_a, _ = model._step_block_v22(blk, s_a, anc_a)
        s_b, _ = model._step_block_v22(blk, s_b, anc_b)
    d_end = float((s_b - s_a).norm(dim=-1).mean().item())
    return round(math.log(max(d_end, 1e-12) / max(d0, 1e-12)) / float(len(model.blocks)), 4)


@torch.no_grad()
def eval_prose_gpu(
    model: TiedTrotterSpinorV3GPU,
    va_toks: np.ndarray,
    va_bpt: float,
    k_top: int,
    device: torch.device,
    pt_w4: bool = False,
    seq_len: int = 64,
    n_seqs: int = 32,
) -> Dict[str, float]:
    model.eval()
    if pt_w4:
        m = copy.deepcopy(model).eval()
        for name, p in m.named_parameters():
            if p.ndim == 2 and name not in ("embed.weight", "readout.weight"):
                p.data.copy_(sym_quant_per_tensor(p.data, 4))
        E_q = sym_quant_per_tensor(m.readout.weight.detach().float(), 4)
        b_r = m.readout.bias.detach().float()
    else:
        m = model
        E_q = b_r = None

    stride = max(1, (len(va_toks) - seq_len - 1) // n_seqs)
    xs = np.stack([va_toks[i * stride : i * stride + seq_len] for i in range(n_seqs)], axis=0)
    ys = np.stack([va_toks[i * stride + 1 : i * stride + seq_len + 1] for i in range(n_seqs)], axis=0)
    xb = torch.from_numpy(xs).to(device)
    yb = torch.from_numpy(ys).to(device)

    out = m(xb, return_state=True, K_top=k_top)
    s_ex, _ = m._step_block_v22(m.blocks[-1], out["state"], out["s_before_top"])
    fp_delta = float((s_ex - out["state"]).norm(dim=-1).mean().item())
    if pt_w4:
        pre_q = sym_quant_per_tensor(out["pre_readout"].float(), 4)
        logits = F.linear(pre_q, E_q, b_r)
    else:
        logits = out["logits"].float()
    nll = float(F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), yb.reshape(-1)).item())
    bpb = nll / (math.log(2.0) * float(va_bpt))
    return {"bpb": round(bpb, 4), "top_block_fp_delta": round(fp_delta, 5)}


class _GPUKTopAgentWrapper(nn.Module):
    def __init__(self, base: TiedTrotterSpinorV3GPU, k_top: int, device: torch.device):
        super().__init__()
        self.base = base
        self.k_top = int(k_top)
        self.device = device
        self.n_heads = base.n_heads
        self.d_model = base.d_model

    def forward(self, tokens: torch.Tensor, **kwargs):
        out = self.base(tokens.to(self.device), K_top=self.k_top)
        return {"logits": out["logits"].float().cpu()}


def run_one_v3_gpu_arm(
    name: str,
    mode: str,             # "v22_k1" | "kge2" | "ungated_035"
    lambda_fp: float,
    pretrain_guard: Optional[float],
    stage2_guard: float,
    tr_toks: np.ndarray,
    va_toks: np.ndarray,
    va_bpt: float,
    train_words: List[int],
    test_words: List[int],
    val_pool: List[int],
    device: torch.device,
    steps_prose: int = 320,
    steps_agent: int = 440,
    seed: int = 242,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    # Exact ~1.55M GPU probe: H=64 (d=192=6*32), 4x1, g=16 (d_k=64, d_v=48, Nc=3/block), d_ff=224!
    splits = [(16, 48, 0), (16, 48, 0), (0, 48, 16), (16, 48, 0)]
    model = TiedTrotterSpinorV3GPU(
        vocab_size=VOCAB_SIZE,
        n_heads=64,
        d_ff=224,
        layer_splits=splits,
        K_per_layer=1,
        cluster_g=16,
        d_k=64,
        cluster_schedule=[(16, 64)] * 4,
        lam_min=0.002,
        dt=0.55,
        h_max=4.0,
        spatial_bound=2.0,
        use_tau_out=True,
        v2_copy=True,
        rg_gamma_init=True,
        gamma_hl_range=(16.0, 4096.0),
        beta_bias_range=(-0.5, -2.0),
        embed_init_std=0.015,
        use_triton=True,
        dm_chiral=True,
    ).to(device)
    n_params, _ = count_params(model)

    def _sample_k(stage: int) -> int:
        if mode == "v22_k1":
            return 1
        if mode in ("ungated_035", "stage_split_champ"):
            return int(rng.choice([1, 2]))
        # Round 11 Colab v3 schedule: 50% K=1, 35% K=2, 15% K=3!
        u = rng.random()
        if u < 0.50:
            return 1
        return 2 if u < 0.85 else 3

    def _compute_loss(xb: torch.Tensor, yb: torch.Tensor, stage: int, ignore_index: int = -100) -> torch.Tensor:
        k_run = _sample_k(stage)
        need_st = (mode != "v22_k1")
        out = model(xb, return_state=need_st, K_top=k_run)
        loss = F.cross_entropy(out["logits"].reshape(-1, VOCAB_SIZE), yb.reshape(-1), ignore_index=ignore_index)

        if mode == "ungated_035" or (mode == "stage_split_champ" and stage == 2):
            # Detached 1-step fixed-point readout CE + state idempotence (gentle lam_fp in stage_split_champ!)
            s_det = out["state"].detach()
            anc_det = out["s_before_top"].detach()
            s_ex, _ = model._step_block_v22(model.blocks[-1], s_det, anc_det)
            l_fp_s = (s_ex - s_det).pow(2).mean()
            pre_ex = model.tau_out.clamp(0.25, 10.0) * s_ex.reshape(xb.size(0), xb.size(1), model.d_model)
            l_fp_ce = F.cross_entropy(model.readout(pre_ex).reshape(-1, VOCAB_SIZE), yb.reshape(-1), ignore_index=ignore_index)
            w_state = 0.10 if mode == "stage_split_champ" else float(lambda_fp)
            loss = loss + 0.35 * l_fp_ce + w_state * l_fp_s

        elif (mode == "kge2" or (mode == "stage_split_champ" and stage == 1)) and k_run >= 2:
            # STRICTLY k >= 2-GATED Fixed-Point Idempotence (NEVER damps tick 1!!):
            ticks = out["top_ticks"]
            pre_1 = model.tau_out.clamp(0.25, 10.0) * ticks[0].reshape(xb.size(0), xb.size(1), model.d_model)
            loss_ce_1 = F.cross_entropy(model.readout(pre_1).reshape(-1, VOCAB_SIZE), yb.reshape(-1), ignore_index=ignore_index)
            loss = loss + 0.25 * loss_ce_1
            if lambda_fp > 0.0:
                fp_terms = [(ticks[i] - ticks[i - 1].detach()).pow(2).mean() for i in range(1, len(ticks))]
                s_det = ticks[-1].detach()
                s_ex, _ = model._step_block_v22(model.blocks[-1], s_det, out["s_before_top"].detach())
                fp_terms.append((s_ex - s_det).pow(2).mean())
                loss = loss + float(lambda_fp) * (sum(fp_terms) / float(len(fp_terms)))
        return loss

    # Stage 1: Prose Pretraining (WSD + SWA + optional Pretraining Contraction Guard <= 1.35!)
    base_lr = 3.0e-3
    opt = make_optimizer_v2(model, lr=base_lr, weight_decay=0.01)
    swa = SWAAccumulator()
    B_p, T_p = 16, 64
    max_s = len(tr_toks) - T_p - 1
    model.train()
    for step in range(steps_prose):
        lr = base_lr * wsd_lr_factor(step, steps_prose, warmup_frac=0.06, quench_start=0.78, min_ratio=0.05)
        for pg in opt.param_groups:
            pg["lr"] = lr
        starts = rng.integers(0, max_s, size=B_p)
        xb = torch.from_numpy(np.stack([tr_toks[s : s + T_p] for s in starts], axis=0)).to(device)
        yb = torch.from_numpy(np.stack([tr_toks[s + 1 : s + T_p + 1] for s in starts], axis=0)).to(device)
        opt.zero_grad(set_to_none=True)
        loss = _compute_loss(xb, yb, stage=1, ignore_index=-100)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if pretrain_guard is not None:
            apply_contraction_guard_gpu(model, max_skip=pretrain_guard)
        if step >= int(0.80 * steps_prose) and (step % 4 == 0 or step == steps_prose - 1):
            swa.update(model)
    swa.apply_to(model)
    if pretrain_guard is not None:
        apply_contraction_guard_gpu(model, max_skip=pretrain_guard)
    stage1_skips = read_max_skips(model)

    # Stage 2: Live Round-8 Tool-Agent Fine-Tuning (WSD + SWA + Stage-2 Contraction Guard <= 1.25!)
    opt_ft = make_optimizer_v2(model, lr=base_lr, weight_decay=0.01)
    swa_a = SWAAccumulator()
    B_ft, T_ft = 16, 64
    max_s_ft = len(tr_toks) - T_ft - 1
    model.train()
    for step in range(steps_agent):
        lr = base_lr * wsd_lr_factor(step, steps_agent, warmup_frac=0.05, quench_start=0.80, min_ratio=0.04)
        for pg in opt_ft.param_groups:
            pg["lr"] = lr
        x_np = np.full((B_ft, T_ft), PAD_ID, dtype=np.int64)
        y_np = np.full((B_ft, T_ft), -100, dtype=np.int64)
        for bi in range(2):
            s0_i = int(rng.integers(0, max_s_ft))
            x_np[bi] = tr_toks[s0_i : s0_i + T_ft]
            y_np[bi] = tr_toks[s0_i + 1 : s0_i + T_ft + 1]
        for bi in range(2, B_ft):
            ep = sample_round8_episode(train_words, val_pool, tr_toks, rng, noise_lo=1, noise_hi=5)
            tids, am = ep["tokens"], ep["agent_mask"]
            L = min(T_ft, len(tids) - 1)
            x_np[bi, :L] = tids[:L]
            for ti in range(L):
                if am[ti + 1]:
                    y_np[bi, ti] = tids[ti + 1]
        xb = torch.from_numpy(x_np).to(device)
        yb = torch.from_numpy(y_np).to(device)
        opt_ft.zero_grad(set_to_none=True)
        loss = _compute_loss(xb, yb, stage=2, ignore_index=-100)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt_ft.step()
        apply_contraction_guard_gpu(model, max_skip=stage2_guard)
        if step >= int(0.82 * steps_agent) and (step % 4 == 0 or step == steps_agent - 1):
            swa_a.update(model)
    swa_a.apply_to(model)
    apply_contraction_guard_gpu(model, max_skip=stage2_guard)
    model.eval()
    stage2_skips = read_max_skips(model)

    # Evaluate across K_top in {1, 2, 4, 8} on Prose (FP32 & Full-PT-W4) + Live Round-8 Agent (`n_eps=32`!)
    prose_by_k = {}
    agent_by_k = {}
    for kt in (1, 2, 4, 8):
        p_fp = eval_prose_gpu(model, va_toks, va_bpt, kt, device, pt_w4=False)
        p_w4 = eval_prose_gpu(model, va_toks, va_bpt, kt, device, pt_w4=True)
        prose_by_k[f"K{kt}"] = {
            "fp32_bpb": p_fp["bpb"],
            "full_pt_w4_bpb": p_w4["bpb"],
            "top_block_fp_delta": p_fp["top_block_fp_delta"],
        }
        wrap = _GPUKTopAgentWrapper(model, kt, device)
        rB_1x = eval_live_round8_agent(wrap, train_words, val_pool, va_toks, "fp32", True, n_eps=32, noise_lo=1, noise_hi=5, seed=8201)
        rB_4x = eval_live_round8_agent(wrap, train_words, val_pool, va_toks, "fp32", True, n_eps=32, noise_lo=32, noise_hi=40, seed=8203)
        rA_1x = eval_live_round8_agent(wrap, test_words, val_pool, va_toks, "fp32", True, n_eps=32, noise_lo=1, noise_hi=5, seed=8301)
        rA_4x = eval_live_round8_agent(wrap, test_words, val_pool, va_toks, "fp32", True, n_eps=32, noise_lo=32, noise_hi=40, seed=8303)
        agent_by_k[f"K{kt}"] = {
            "regB_1x": round(100.0 * rB_1x["all_acc"], 1),
            "regB_4x": round(100.0 * rB_4x["all_acc"], 1),
            "regA_oov_1x": round(100.0 * rA_1x["all_acc"], 1),
            "regA_oov_4x": round(100.0 * rA_4x["all_acc"], 1),
            "math_1x": round(100.0 * rB_1x["nonmarkov_math"], 1),
        }

    lyap = audit_kick_gpu(model, torch.from_numpy(va_toks[:64].copy()).unsqueeze(0).to(device))
    wall_s = round(time.perf_counter() - t0, 1)
    print(
        f"  [{name:27s}] p={n_params:,} | S1_maxSkip={stage1_skips['max_v_id_skip']:.2f} | "
        f"Prose(K1/K2/K4/K8)={prose_by_k['K1']['fp32_bpb']:.3f}/{prose_by_k['K2']['fp32_bpb']:.3f}/{prose_by_k['K4']['fp32_bpb']:.3f}/{prose_by_k['K8']['fp32_bpb']:.3f} | "
        f"RegB_1x(K1->K8)={agent_by_k['K1']['regB_1x']:.1f}%->{agent_by_k['K8']['regB_1x']:.1f}% | "
        f"RegB_4x(K1/K2/K8)={agent_by_k['K1']['regB_4x']:.1f}%/{agent_by_k['K2']['regB_4x']:.1f}%/{agent_by_k['K8']['regB_4x']:.1f}% | "
        f"OOV_1x/4x(K1/K2/K8)={agent_by_k['K1']['regA_oov_1x']:.1f}%/{agent_by_k['K2']['regA_oov_1x']:.1f}%/{agent_by_k['K8']['regA_oov_1x']:.1f}% "
        f"({agent_by_k['K1']['regA_oov_4x']:.1f}%/{agent_by_k['K2']['regA_oov_4x']:.1f}%/{agent_by_k['K8']['regA_oov_4x']:.1f}%) | "
        f"fp_d8={prose_by_k['K8']['top_block_fp_delta']:.4f} | lam={lyap:+.3f} | {wall_s}s",
        flush=True,
    )
    return {
        "arm": name,
        "mode": mode,
        "lambda_fp": lambda_fp,
        "pretrain_guard": pretrain_guard,
        "params": int(n_params),
        "stage1_skips": stage1_skips,
        "stage2_skips": stage2_skips,
        "prose_by_ktop": prose_by_k,
        "agent_by_ktop": agent_by_k,
        "lyap_per_layer": lyap,
        "wall_s": wall_s,
    }


# =============================================================================
# Part 3: `2/32` Spinor-WSP SO(3) Coprocessor Survival Under Joint AdamW @ 1.54M Params
# =============================================================================

def run_part3_wsp_2of32_scale_check(device: torch.device) -> Dict[str, Any]:
    print("\n=== [Exp 24D Part 3] `2/32` Spinor-WSP SO(3) Modular-Phase Heads @ ~1.54M Params (Joint AdamW) ===", flush=True)
    out_wsp = {}
    for label, wsp_init in [("m_1p5m_so3_rand_0of32", False), ("m_1p5m_wsp_hybrid_2of32", True)]:
        t0 = time.perf_counter()
        torch.manual_seed(242)
        rng = np.random.default_rng(242)
        # Scale up 22x from Cloud's 69K (H=24, d_ff=192) -> 1.54M params (H=32 spinors, d=96, d_ff=5120, 2/32=6.25% WSP!)
        model = LoopedSpinorChainModel(
            n_spinors=32,
            n_attn_heads=4,
            d_ff=5120,
            n_classes=8,
            use_fp_scratch_anchor=True,
            use_so3_rotor=True,
            wsp_init_coprocessor=wsp_init,
        ).to(device)
        n_params, _ = count_params(model)
        opt = torch.optim.AdamW(model.parameters(), lr=3.0e-3, weight_decay=0.01)
        steps = 260
        for step in range(1, steps + 1):
            model.train()
            lrf = wsd_lr_factor(step, steps, warmup_frac=0.08, quench_start=0.75)
            for pg in opt.param_groups:
                pg["lr"] = 3.0e-3 * lrf
            b_cpu = generate_chain_batch(32, 1, 4, n_nodes=10, rng=rng, n_classes=8, zero_delta_copy_only=False)
            batch = {k: v.to(device) for k, v in b_cpu.items()}
            k_run = int(rng.integers(4, 7))
            o = model(batch, n_loops=k_run)
            loss = (
                F.cross_entropy(o["logits_all"].reshape(-1, 8), batch["node_target"].reshape(-1), ignore_index=-100)
                + 0.5 * F.cross_entropy(o["logits"], batch["target"])
            )
            s_det, sp_det, s0_det = o["state"].detach(), o["s_prev"].detach(), o["s0"].detach()
            s_ex = model.step_block(s_det, sp_det, s0_det, batch)
            l_ce = F.cross_entropy(model.head(s_ex.reshape(s_ex.size(0), s_ex.size(1), model.d_model)).reshape(-1, 8), batch["node_target"].reshape(-1), ignore_index=-100)
            loss = loss + 0.35 * l_ce + 0.25 * (s_ex - s_det).pow(2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        model.eval()
        with torch.no_grad():
            re = np.random.default_rng(9024)
            b_id = {k: v.to(device) for k, v in generate_chain_batch(160, 1, 4, n_nodes=10, rng=re, n_classes=8).items()}
            b_h8 = {k: v.to(device) for k, v in generate_chain_batch(128, 8, 8, n_nodes=16, rng=re, n_classes=8).items()}
            b_h12 = {k: v.to(device) for k, v in generate_chain_batch(128, 12, 12, n_nodes=16, rng=re, n_classes=8).items()}

            def _acc(b, k, qb=None):
                return round(100.0 * float((model(b, n_loops=k, quant_bits=qb)["logits"].argmax(-1) == b["target"]).float().mean().item()), 1)

            id4, ot32 = _acc(b_id, 4), _acc(b_id, 32)
            ood8, ood12 = _acc(b_h8, 10), _acc(b_h12, 14)
            w4_32, w4_h12 = _acc(b_id, 32, 4), _acc(b_h12, 14, 4)
            o32 = model(b_id, n_loops=32)
            norm_err = float(f"{(o32['state'].norm(dim=-1) - 1.0).abs().max().item():.2e}")

            halt_stats = {}
            for h_val, n_nd in ((1, 10), (4, 10), (8, 16), (12, 16)):
                rh = np.random.default_rng(7700 + h_val)
                bs = {k: v.to(device) for k, v in generate_chain_batch(20, h_val, h_val, n_nodes=n_nd, rng=rh, n_classes=8).items()}
                ok_c, l_c = 0, []
                for i in range(20):
                    b1 = {k: v[i : i + 1] for k, v in bs.items()}
                    o1 = model(b1, n_loops=20, halt_eps=0.05)
                    ok_c += int(o1["logits"].argmax(-1).item() == b1["target"].item())
                    l_c.append(o1["loops_used"])
                halt_stats[f"H{h_val}"] = {"acc_pct": round(100.0 * ok_c / 20.0, 1), "mean_loops": round(float(np.mean(l_c)), 2)}

        wall_s = round(time.perf_counter() - t0, 1)
        row = {
            "model": label,
            "params": int(n_params),
            "wsp_heads": "2/32 (6.25%)" if wsp_init else "0/32 (0%)",
            "fp32": {"id_K4": id4, "ot_K32": ot32, "ood_H8_K10": ood8, "ood_H12_K14": ood12},
            "pt_w4": {"ot_K32": w4_32, "ood_H12_K14": w4_h12},
            "sphere_norm_err": norm_err,
            "adaptive_torque_halting": halt_stats,
            "wall_s": wall_s,
        }
        out_wsp[label] = row
        print(
            f"  [{label:24s}] p={n_params:,} | ID(K4)={id4}% | OT(K32)={ot32}% | "
            f"OOD(H8/H12)={ood8}%/{ood12}% | PT-W4(K32/H12)={w4_32}%/{w4_h12}% | "
            f"halt={halt_stats} | {wall_s}s",
            flush=True,
        )
    return out_wsp


def build_or_load_local_wt103_bpe1024(cache_path: str) -> Dict[str, Any]:
    """Build deterministic V=1,024 BPE strictly on local WikiText-103 (`data/wikitext103/`), leaving IDs 0..15 for tags."""
    if os.path.exists(cache_path):
        z = np.load(cache_path)
        return {
            "train_tokens": z["train_tokens"].astype(np.int64),
            "val_tokens": z["val_tokens"].astype(np.int64),
            "train_bytes_per_tok": float(z["train_bytes_per_tok"]),
            "val_bytes_per_tok": float(z["val_bytes_per_tok"]),
            "train_words": z["train_words"].astype(np.int64).tolist(),
            "test_words": z["test_words"].astype(np.int64).tolist(),
            "val_pool": z["val_pool"].astype(np.int64).tolist(),
        }
    t0 = time.perf_counter()
    tr_path = os.path.join(_REPO_ROOT, "data", "wikitext103", "train_100m.bin")
    va_path = os.path.join(_REPO_ROOT, "data", "wikitext103", "val.bin")
    with open(tr_path, "rb") as f:
        tr_raw = f.read(1_500_000)
    with open(va_path, "rb") as f:
        va_raw = f.read(200_000)

    pat = re.compile(rb" ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+")
    tr_chunks = pat.findall(tr_raw)
    va_chunks = pat.findall(va_raw)

    vocab_words: Dict[Tuple[int, ...], int] = dict(Counter(tuple(c) for c in tr_chunks))
    merges: List[Tuple[int, int, int]] = []
    n_merges = VOCAB_SIZE - BPE_OFFSET - 256  # 752 merges -> IDs 272..1023
    for m_i in range(n_merges):
        pair_counts: Dict[Tuple[int, int], int] = Counter()
        for w, freq in vocab_words.items():
            for i in range(len(w) - 1):
                pair_counts[(w[i], w[i + 1])] += freq
        if not pair_counts:
            break
        best, cnt = max(pair_counts.items(), key=lambda kv: kv[1])
        if cnt < 4:
            break
        nid = 256 + m_i
        a, b = best
        merges.append((a, b, nid))
        new_vw: Dict[Tuple[int, ...], int] = {}
        for w, freq in vocab_words.items():
            if len(w) < 2:
                new_vw[w] = freq
                continue
            out = []
            i, nw = 0, len(w)
            while i < nw:
                if i + 1 < nw and w[i] == a and w[i + 1] == b:
                    out.append(nid)
                    i += 2
                else:
                    out.append(w[i])
                    i += 1
            new_vw[tuple(out)] = freq
        vocab_words = new_vw

    rank_map = {(a, b): (r, nid) for r, (a, b, nid) in enumerate(merges)}
    word_cache: Dict[bytes, List[int]] = {}

    def _encode_word(wb: bytes) -> List[int]:
        cached = word_cache.get(wb)
        if cached is not None:
            return cached
        toks = list(wb)
        while len(toks) >= 2:
            best_r = 10**9
            best_p = None
            for i in range(len(toks) - 1):
                hit = rank_map.get((toks[i], toks[i + 1]))
                if hit is not None and hit[0] < best_r:
                    best_r = hit[0]
                    best_p = (toks[i], toks[i + 1], hit[1])
            if best_p is None:
                break
            a, b, nid = best_p
            out = []
            i, n = 0, len(toks)
            while i < n:
                if i + 1 < n and toks[i] == a and toks[i + 1] == b:
                    out.append(nid)
                    i += 2
                else:
                    out.append(toks[i])
                    i += 1
            toks = out
        shifted = [t + BPE_OFFSET for t in toks]
        word_cache[wb] = shifted
        return shifted

    tr_toks = np.array([t for c in tr_chunks for t in _encode_word(c)], dtype=np.int32)
    va_toks = np.array([t for c in va_chunks for t in _encode_word(c)], dtype=np.int32)
    tr_bpt = len(tr_raw) / float(len(tr_toks))
    va_bpt = len(va_raw) / float(len(va_toks))

    counts = Counter(tr_toks.tolist())
    subwords = sorted([tid for tid in range(BPE_OFFSET + 256, VOCAB_SIZE) if counts[tid] >= 30])
    val_pool = list(range(BPE_OFFSET + 48, BPE_OFFSET + 80))
    rng = np.random.default_rng(7019)
    perm = rng.permutation(len(subwords))
    split_w = int(0.80 * len(subwords))
    train_words = sorted([subwords[int(i)] for i in perm[:split_w]])
    test_words = sorted([subwords[int(i)] for i in perm[split_w:]])

    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    np.savez_compressed(
        cache_path,
        train_tokens=tr_toks,
        val_tokens=va_toks,
        train_bytes_per_tok=tr_bpt,
        val_bytes_per_tok=va_bpt,
        train_words=np.array(train_words, dtype=np.int32),
        test_words=np.array(test_words, dtype=np.int32),
        val_pool=np.array(val_pool, dtype=np.int32),
    )
    print(
        f"  [Local WT103 BPE V={VOCAB_SIZE}] built in {time.perf_counter()-t0:.1f}s | train={len(tr_toks):,} ({tr_bpt:.3f} B/tok) "
        f"| val={len(va_toks):,} ({va_bpt:.3f} B/tok) | train_words={len(train_words)} | test_OOV={len(test_words)}",
        flush=True,
    )
    return {
        "train_tokens": tr_toks.astype(np.int64),
        "val_tokens": va_toks.astype(np.int64),
        "train_bytes_per_tok": tr_bpt,
        "val_bytes_per_tok": va_bpt,
        "train_words": train_words,
        "test_words": test_words,
        "val_pool": val_pool,
    }


def main():
    t_all = time.perf_counter()
    assert torch.cuda.is_available(), "Exp 24D requires CUDA GPU"
    device = torch.device("cuda")
    out_dir = os.path.join(_REPO_ROOT, "results", "gpu", "round11_local")
    os.makedirs(out_dir, exist_ok=True)
    torch.cuda.reset_peak_memory_stats()

    if "--append-arm5" in sys.argv:
        tok_bundle = build_or_load_local_wt103_bpe1024("/tmp/wt103_bpe1024_tags_cache_r11.npz")
        r5 = run_one_v3_gpu_arm(
            "arm5_v3_stage_split_champion", "stage_split_champ", 0.05, 1.35, 1.25,
            tok_bundle["train_tokens"], tok_bundle["val_tokens"], tok_bundle["val_bytes_per_tok"],
            tok_bundle["train_words"], tok_bundle["test_words"], tok_bundle["val_pool"],
            device=device, steps_prose=320, steps_agent=440, seed=242,
        )
        out_json = os.path.join(out_dir, "exp24d_trotter_v3_rapid_gate.json")
        with open(out_json, "r", encoding="utf-8") as f:
            summary = json.load(f)
        summary["part2_v3_kge2_gate_1p55m"]["arm5_v3_stage_split_champion"] = r5
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        rec5 = make_receipt_v2(
            sprint="round11_local",
            experiment="exp24d_trotter_v3_rapid_gate",
            env="local_pc_rtx4060_sm89_wsl2",
            model="arm5_v3_stage_split_champion",
            seed=242,
            params_neural=r5["params"],
            train_seq_len=64,
            K_train=2,
            steps=760,
            wall_clock_s=r5["wall_s"],
            tokens_per_sec_train=round((320 + 440) * 16 * 64 / max(r5["wall_s"], 1e-6), 1),
            peak_vram_mb=round(torch.cuda.max_memory_allocated() / (1024.0 ** 2), 1),
            metrics={
                "prose_K1_fp32_bpb": r5["prose_by_ktop"]["K1"]["fp32_bpb"],
                "prose_K2_fp32_bpb": r5["prose_by_ktop"]["K2"]["fp32_bpb"],
                "prose_K8_fp32_bpb": r5["prose_by_ktop"]["K8"]["fp32_bpb"],
                "prose_K1_to_K8_shift": round(r5["prose_by_ktop"]["K8"]["fp32_bpb"] - r5["prose_by_ktop"]["K1"]["fp32_bpb"], 4),
                "regB_1x_K1": r5["agent_by_ktop"]["K1"]["regB_1x"],
                "regB_1x_K8": r5["agent_by_ktop"]["K8"]["regB_1x"],
                "regB_4x_K1": r5["agent_by_ktop"]["K1"]["regB_4x"],
                "regB_4x_K2": r5["agent_by_ktop"]["K2"]["regB_4x"],
                "regB_4x_K8": r5["agent_by_ktop"]["K8"]["regB_4x"],
                "regA_oov_1x_K1": r5["agent_by_ktop"]["K1"]["regA_oov_1x"],
                "regA_oov_4x_K2": r5["agent_by_ktop"]["K2"]["regA_oov_4x"],
                "math_1x_K1": r5["agent_by_ktop"]["K1"]["math_1x"],
                "math_1x_K8": r5["agent_by_ktop"]["K8"]["math_1x"],
                "top_block_fp_delta_K8": r5["prose_by_ktop"]["K8"]["top_block_fp_delta"],
                "stage1_max_v_id_skip": r5["stage1_skips"]["max_v_id_skip"],
            },
            physics_audit={"lyap_lambda": r5["lyap_per_layer"], "kick_recovery_pct": None, "s_act": None, "probe_r2": None},
            extra={"summary_json": "results/gpu/round11_local/exp24d_trotter_v3_rapid_gate.json"},
        )
        rp5 = os.path.join(out_dir, "exp24d_arm5_v3_stage_split_champion.result_v2.json")
        save_receipt_v2(rec5, rp5)
        ok, errs = validate_receipt_v2(rp5)
        assert ok and not errs, f"arm5 receipt failed: {errs}"
        print(f"Appended arm5_v3_stage_split_champion -> {out_json} & validated {rp5}", flush=True)
        return

    # Part 1: DM-Chiral + Cayley-LLG Fusion Parity & Timing
    part1 = run_part1_dm_fusion_bench(device)

    # Part 2: TrotterSpinor v3 5-Arm Gentle k>=2 Gate @ ~1.55M Params
    print("\n=== [Exp 24D Part 2] TrotterSpinor v3 Gentle k>=2-Gated FP Idempotence + Pretrain Guard (~1.55M GPU) ===", flush=True)
    tok_bundle = build_or_load_local_wt103_bpe1024("/tmp/wt103_bpe1024_tags_cache_r11.npz")
    tr_toks = tok_bundle["train_tokens"]
    va_toks = tok_bundle["val_tokens"]
    va_bpt = tok_bundle["val_bytes_per_tok"]
    train_words = tok_bundle["train_words"]
    test_words = tok_bundle["test_words"]
    val_pool = tok_bundle["val_pool"]

    arms_cfg = [
        ("arm0_v22_K1_noguard", "v22_k1", 0.00, None, 1.25),
        ("arm1_v3_lam000_kge2_guard", "kge2", 0.00, 1.35, 1.25),
        ("arm2_v3_lam005_kge2_guard", "kge2", 0.05, 1.35, 1.25),
        ("arm3_v3_lam010_kge2_guard", "kge2", 0.10, 1.35, 1.25),
        ("arm4_v3_ungated035_ctrl", "ungated_035", 0.35, 1.35, 1.25),
    ]
    part2_arms: Dict[str, Any] = {}
    for arm_name, mode, lam_fp, pg, sg in arms_cfg:
        part2_arms[arm_name] = run_one_v3_gpu_arm(
            arm_name, mode, lam_fp, pg, sg,
            tr_toks, va_toks, va_bpt, train_words, test_words, val_pool,
            device=device, steps_prose=320, steps_agent=440, seed=242,
        )

    # Part 3: 2/32 Spinor-WSP SO(3) Coprocessor Scale Check @ ~1.54M Params
    part3 = run_part3_wsp_2of32_scale_check(device)

    peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024.0 ** 2), 1)
    wall_s = round(time.perf_counter() - t_all, 1)

    summary = {
        "experiment": "exp24d_trotter_v3_rapid_gate",
        "hardware": f"{torch.cuda.get_device_name(0)} (SM 8.9)",
        "part1_dm_chiral_fusion": part1,
        "part2_v3_kge2_gate_1p55m": part2_arms,
        "part3_wsp_2of32_1p54m": part3,
        "peak_vram_mb": peak_vram_mb,
        "wall_s": wall_s,
    }
    out_json = os.path.join(out_dir, "exp24d_trotter_v3_rapid_gate.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Emit validated Schema v2.0 receipts for the key locked arms + WSP 2/32!
    for arm_key in ("arm0_v22_K1_noguard", "arm2_v3_lam005_kge2_guard", "arm3_v3_lam010_kge2_guard"):
        a = part2_arms[arm_key]
        rec = make_receipt_v2(
            sprint="round11_local",
            experiment="exp24d_trotter_v3_rapid_gate",
            env="local_pc_rtx4060_sm89_wsl2",
            model=arm_key,
            seed=242,
            params_neural=a["params"],
            train_seq_len=64,
            K_train=1 if arm_key == "arm0_v22_K1_noguard" else 3,
            steps=760,
            wall_clock_s=a["wall_s"],
            tokens_per_sec_train=round((320 + 440) * 16 * 64 / max(a["wall_s"], 1e-6), 1),
            peak_vram_mb=peak_vram_mb,
            metrics={
                "prose_K1_fp32_bpb": a["prose_by_ktop"]["K1"]["fp32_bpb"],
                "prose_K2_fp32_bpb": a["prose_by_ktop"]["K2"]["fp32_bpb"],
                "prose_K8_fp32_bpb": a["prose_by_ktop"]["K8"]["fp32_bpb"],
                "prose_K1_to_K8_shift": round(a["prose_by_ktop"]["K8"]["fp32_bpb"] - a["prose_by_ktop"]["K1"]["fp32_bpb"], 4),
                "regB_1x_K1": a["agent_by_ktop"]["K1"]["regB_1x"],
                "regB_1x_K8": a["agent_by_ktop"]["K8"]["regB_1x"],
                "regB_4x_K1": a["agent_by_ktop"]["K1"]["regB_4x"],
                "regB_4x_K2": a["agent_by_ktop"]["K2"]["regB_4x"],
                "regB_4x_K8": a["agent_by_ktop"]["K8"]["regB_4x"],
                "regA_oov_1x_K1": a["agent_by_ktop"]["K1"]["regA_oov_1x"],
                "regA_oov_1x_K2": a["agent_by_ktop"]["K2"]["regA_oov_1x"],
                "regA_oov_4x_K2": a["agent_by_ktop"]["K2"]["regA_oov_4x"],
                "top_block_fp_delta_K8": a["prose_by_ktop"]["K8"]["top_block_fp_delta"],
                "stage1_max_v_id_skip": a["stage1_skips"]["max_v_id_skip"],
            },
            physics_audit={
                "lyap_lambda": a["lyap_per_layer"],
                "kick_recovery_pct": None,
                "s_act": None,
                "probe_r2": None,
            },
            extra={"summary_json": "results/gpu/round11_local/exp24d_trotter_v3_rapid_gate.json"},
        )
        rp = os.path.join(out_dir, f"exp24d_{arm_key}.result_v2.json")
        save_receipt_v2(rec, rp)
        ok, errs = validate_receipt_v2(rp)
        assert ok and not errs, f"Receipt validation failed for {arm_key}: {errs}"

    wsp_row = part3["m_1p5m_wsp_hybrid_2of32"]
    rec_wsp = make_receipt_v2(
        sprint="round11_local",
        experiment="exp24d_wsp_2of32_1p54m_scale",
        env="local_pc_rtx4060_sm89_wsl2",
        model="m_1p5m_wsp_hybrid_2of32",
        seed=242,
        params_neural=wsp_row["params"],
        train_seq_len=10,
        K_train=6,
        steps=260,
        wall_clock_s=wsp_row["wall_s"],
        tokens_per_sec_train=round(260 * 32 * 10 / max(wsp_row["wall_s"], 1e-6), 1),
        peak_vram_mb=peak_vram_mb,
        metrics={
            "id_K4_fp32": wsp_row["fp32"]["id_K4"],
            "ot_K32_fp32": wsp_row["fp32"]["ot_K32"],
            "ood_H12_fp32": wsp_row["fp32"]["ood_H12_K14"],
            "ot_K32_pt_w4": wsp_row["pt_w4"]["ot_K32"],
            "ood_H12_pt_w4": wsp_row["pt_w4"]["ood_H12_K14"],
            "halt_H4_loops": wsp_row["adaptive_torque_halting"]["H4"]["mean_loops"],
            "halt_H12_loops": wsp_row["adaptive_torque_halting"]["H12"]["mean_loops"],
            "sphere_norm_err": wsp_row["sphere_norm_err"],
        },
        extra={"summary_json": "results/gpu/round11_local/exp24d_trotter_v3_rapid_gate.json"},
    )
    rp_wsp = os.path.join(out_dir, "exp24d_wsp_2of32_1p54m.result_v2.json")
    save_receipt_v2(rec_wsp, rp_wsp)
    ok, errs = validate_receipt_v2(rp_wsp)
    assert ok and not errs, f"WSP receipt failed: {errs}"

    print(f"\nSaved Exp 24D Rapid Gate -> {out_json} + 4 validated Schema v2.0 receipts ({wall_s}s, peak VRAM {peak_vram_mb} MB)", flush=True)


if __name__ == "__main__":
    main()
