"""
Round 9 Pre-Flight (Exp 23A — Zero-Shot Orthogonal Block-Hadamard Readout Rotation on 32.00M v2.1):
100% Clean-Room Implementation inspired by QuIP#/QuaRot & Twitter KV-cache `image_2.png` Hadamard incoherence transform:
  U = (I_{d/r} kron r^{-1/2} H_r) diag(s) in O(d),  s in {+1, -1}^d

Mathematical Identity (ZERO extra parameters, ZERO retraining!):
  logits = pre_readout @ E^T + b
         = (pre_readout @ U^T) @ (E @ U^T)^T + b   (exact since U^T U = I_d!)

Because `pre_readout = tau_out * s_flat` and `E = embed.weight` (`8,192 x 864`, where `864 = 27 * 32`!):
  - Standard `Full-PT-W4` quantizes `pre_readout` and `E` in the axis-aligned basis where rare high-leverage
    coordinates inflate `absmax` -> `+0.0384 bpb` prose drift and `83%` (vs `100%`) on live `4x` OOV evicted rollouts!
  - Rotating BOTH `pre_readout` and `E` by exact orthogonal Block-Hadamard `U` (`r = 32`, `O(d log r)` adds/subs,
    or fast double-pass Hadamard mixing across the 27 blocks!) flattens coordinate kurtosis BEFORE 1-scalar 4-bit
    quantization while keeping FP32 logits IDENTICAL to `< 1e-5`!

Tests on Local PC's pushed `eb2a3ef` 32.00M `v2.1` Base AND Agent checkpoints (`strict=True`):
  1. Exact FP32 logit invariance (`max|diff| < 1e-5`)
  2. Readout activation & weight `S_act / kappa4` before vs after `U` (`r=16, r=32, double-hadamard-32, full-ortho-QR`)
  3. Pure-CPU `WIKI_BLOCKS_R6` Prose BPB under `FP32`, `Full-PT-W4`, and `Full-PC/PTk-W4`
  4. Pure-CPU `32`-word Zero-Shot OOV Copy under `Full-PT-W4`
  5. Pure-CPU Live O(1)-State Closed-Loop `4x OOD` Paired `<ERR_EVICTED>` vs `<ERR_EMPTY>` under `Full-PT-W4`!

Outputs:
  `cloud_lab/results/round9_preflight/exp23a_hadamard_readout_32m.json`
"""

from __future__ import annotations
import copy
import json
import math
import os
import sys
import time
from typing import Any, Dict, List, Tuple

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

from cloud_lab.audit_round4_smoothquant import (  # noqa: E402
    sym_quant_per_out_channel,
    sym_quant_per_tensor,
    sym_quant_per_token,
)
from cloud_lab.audit_round6_bpe32m import (  # noqa: E402
    PureByteLevelBPE,
    build_disjoint_entity_pools_pure,
)
from cloud_lab.audit_round7_track7c_32m import (  # noqa: E402
    WIKI_BLOCKS_R6,
    audit_oov_copy_v2,
)
from cloud_lab.audit_round8_track8ab_32m import (  # noqa: E402
    TiedTrotterSpinorV21AuditCPU,
    audit_evicted_vs_empty_cpu,
    load_v21_32m_strict_cpu,
)


def make_walsh_hadamard(r: int) -> torch.Tensor:
    """Normalized r x r Sylvester Walsh-Hadamard matrix (r = power of 2, exact H^T H = I)."""
    assert r >= 1 and (r & (r - 1)) == 0
    H = torch.tensor([[1.0]], dtype=torch.float32)
    while H.size(0) < r:
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    return H / math.sqrt(float(r))


def build_orthogonal_rotation(d: int, kind: str, seed: int = 2301) -> torch.Tensor:
    """Build exact d x d orthogonal matrix U (U^T U = I_d) for fast readout incoherence rotation."""
    g = torch.Generator().manual_seed(seed)
    if kind == "identity":
        return torch.eye(d, dtype=torch.float32)
    if kind.startswith("block_hadamard_"):
        r = int(kind.split("_")[-1])
        assert d % r == 0, f"d={d} not divisible by r={r}"
        Hr = make_walsh_hadamard(r)
        s = torch.where(torch.rand(d, generator=g) < 0.5, -1.0, 1.0)
        blocks = [Hr for _ in range(d // r)]
        U = torch.block_diag(*blocks) * s[None, :]
        return U
    if kind == "double_hadamard_32":
        # Two fast O(d log 32) block-Hadamard passes separated by a fixed deterministic stride permutation!
        # Mixes ALL 864 coordinates globally in O(d log 32) adds/subs (zero dense matmul needed in hardware!)
        r = 32
        assert d % r == 0
        Hr = make_walsh_hadamard(r)
        B = torch.block_diag(*[Hr for _ in range(d // r)])
        s1 = torch.where(torch.rand(d, generator=g) < 0.5, -1.0, 1.0)
        s2 = torch.where(torch.rand(d, generator=g) < 0.5, -1.0, 1.0)
        # Stride transpose perm across (27, 32) -> (32, 27) flattens cross-block correlations!
        perm = torch.arange(d).reshape(d // r, r).T.reshape(-1)
        U1 = B * s1[None, :]
        U2 = (B * s2[None, :])[:, perm]
        return U2 @ U1
    if kind == "full_ortho_qr":
        A = torch.randn(d, d, generator=g)
        Q, R = torch.linalg.qr(A)
        Q = Q * torch.sign(torch.diag(R))[None, :]
        return Q
    raise ValueError(kind)


def tensor_outlier_stats(x: torch.Tensor) -> Dict[str, float]:
    v = x.detach().float().reshape(-1)
    rms = float(v.pow(2).mean().sqrt().item())
    absmax = float(v.abs().max().item())
    xc = v - v.mean()
    std = xc.std().clamp_min(1e-8)
    k4 = float(((xc / std).pow(4).mean() - 3.0).item())
    return {
        "absmax": round(absmax, 4),
        "rms": round(rms, 4),
        "s_act": round(absmax / max(rms, 1e-8), 3),
        "kappa4": round(k4, 2),
    }


class RotatedReadoutLinear(nn.Module):
    """Drop-in exact rotated readout wrapper: y = (x @ U^T) @ (W @ U^T)^T + b with optional W4A4 quant on rotated domain!"""

    def __init__(self, base_linear: nn.Linear, U: torch.Tensor, quant_mode: str = "fp32"):
        super().__init__()
        self.U_T = U.T.contiguous()  # [d, d]
        W_rot = (base_linear.weight.detach().float() @ self.U_T).contiguous()  # [V, d]
        self.quant_mode = quant_mode
        if quant_mode == "pt_w4a4":
            self.W_q = sym_quant_per_tensor(W_rot, bits=4)
        elif quant_mode == "pc_ptk_w4a4":
            self.W_q = sym_quant_per_out_channel(W_rot, bits=4)
        else:
            self.W_q = W_rot
        self.bias = base_linear.bias.detach().float().clone() if base_linear.bias is not None else None
        self.weight = base_linear.weight  # preserve attribute for any inspection

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xr = x.float() @ self.U_T
        if self.quant_mode == "pt_w4a4":
            xr = sym_quant_per_tensor(xr, bits=4)
        elif self.quant_mode == "pc_ptk_w4a4":
            xr = sym_quant_per_token(xr, bits=4)
        return F.linear(xr, self.W_q, self.bias)


def make_full_quant_with_rotated_readout(
    model: TiedTrotterSpinorV21AuditCPU,
    U: torch.Tensor,
    quant_mode: str = "pt_w4a4",
) -> Tuple[TiedTrotterSpinorV21AuditCPU, list]:
    """Quantize ALL body linears + rotated readout in `quant_mode` (leaving embed lookup exact, exact parity with Full-PT-W4!)."""
    qm = copy.deepcopy(model).eval()
    hooks = []
    if quant_mode != "fp32":
        for name, mod in qm.named_modules():
            if isinstance(mod, nn.Linear) and name != "readout":
                with torch.no_grad():
                    if quant_mode == "pt_w4a4":
                        mod.weight.copy_(sym_quant_per_tensor(mod.weight.data, bits=4))
                    elif quant_mode == "pc_ptk_w4a4":
                        mod.weight.copy_(sym_quant_per_out_channel(mod.weight.data, bits=4))
                def _make_pre(m_mode: str):
                    def _pre(_m, inp):
                        x = inp[0]
                        xq = sym_quant_per_tensor(x, bits=4) if m_mode == "pt_w4a4" else sym_quant_per_token(x, bits=4)
                        return (xq,) + inp[1:]
                    return _pre
                hooks.append(mod.register_forward_pre_hook(_make_pre(quant_mode)))
    qm.readout = RotatedReadoutLinear(qm.readout, U, quant_mode=quant_mode)
    return qm, hooks


@torch.no_grad()
def eval_wiki_bpb(model: nn.Module, x_eval: torch.Tensor, y_eval: torch.Tensor, bpt: float) -> Dict[str, float]:
    lg = model(x_eval)["logits"].float()
    half = x_eval.size(1) // 2
    nll = float(F.cross_entropy(lg[:, half:].reshape(-1, lg.size(-1)), y_eval[:, half:].reshape(-1)).item())
    bpb = nll / (bpt * math.log(2.0))
    return {"bpb": round(bpb, 4), "ppl": round(math.exp(nll), 2)}


def main():
    t0 = time.perf_counter()
    torch.set_num_threads(4)
    out_dir = os.path.join(_REPO_ROOT, "cloud_lab", "results", "round9_preflight")
    os.makedirs(out_dir, exist_ok=True)

    tok = PureByteLevelBPE(os.path.join(_REPO_ROOT, "results", "gpu", "round6", "bpe_8192_tokenizer.json"))
    train_prefixes, test_prefixes = build_disjoint_entity_pools_pure(tok)
    m_base, _ = load_v21_32m_strict_cpu(os.path.join(_REPO_ROOT, "results", "gpu", "round8", "track8a", "trotter_4x1_v21_bpe_32m_s42.pt"))
    m_agent, _ = load_v21_32m_strict_cpu(os.path.join(_REPO_ROOT, "results", "gpu", "round8", "track8b", "trotter_4x1_v21_bpe_32m_agent_s42.pt"))

    # Exact Round 6/7/8 WIKI_BLOCKS_R6 eval slice
    seq_len = 160
    xs, ys = [], []
    tb, tt = 0, 0
    for txt in WIKI_BLOCKS_R6:
        ids = tok.encode_ids(txt)
        xs.append(ids[:seq_len])
        ys.append(ids[1 : seq_len + 1])
        tb += len(tok.decode_ids(ids[seq_len // 2 + 1 : seq_len + 1]).encode("utf-8"))
        tt += seq_len // 2
    x_eval = torch.tensor(xs, dtype=torch.long)
    y_eval = torch.tensor(ys, dtype=torch.long)
    bpt = tb / float(tt)

    with torch.no_grad():
        out_ref = m_base(x_eval, return_state=True)
        lg_ref = out_ref["logits"].float()
        pre_ref = out_ref["pre_readout"].float()
        E_ref = m_base.embed.weight.detach().float()
        base_fp32 = eval_wiki_bpb(m_base, x_eval, y_eval, bpt)

    d = m_base.d_model  # 864 = 27 * 32!
    rot_kinds = ["identity", "block_hadamard_16", "block_hadamard_32", "double_hadamard_32", "full_ortho_qr"]
    rot_results: Dict[str, Any] = {}

    print(f"=== Exp 23A: Zero-Shot Orthogonal Block-Hadamard Readout Rotation on 32.00M v2.1 (d={d}, FP32={base_fp32['bpb']:.4f}) ===", flush=True)
    for rk in rot_kinds:
        U = build_orthogonal_rotation(d, rk, seed=2301)
        ortho_err = float((U.T @ U - torch.eye(d)).abs().max().item())

        # Exact FP32 invariance check
        m_fp, hk_fp = make_full_quant_with_rotated_readout(m_base, U, quant_mode="fp32")
        with torch.no_grad():
            lg_rot = m_fp(x_eval)["logits"].float()
            fp32_logit_diff = float((lg_rot - lg_ref).abs().max().item())
            pre_stats = tensor_outlier_stats(pre_ref @ U.T)
            W_stats = tensor_outlier_stats(E_ref @ U.T)

        # Full-PT-W4 & Full-PC/PTk-W4 Prose BPB
        m_fpt, hk_fpt = make_full_quant_with_rotated_readout(m_base, U, quant_mode="pt_w4a4")
        try:
            bpb_fpt = eval_wiki_bpb(m_fpt, x_eval, y_eval, bpt)
        finally:
            for h in hk_fpt:
                h.remove()

        m_fpc, hk_fpc = make_full_quant_with_rotated_readout(m_base, U, quant_mode="pc_ptk_w4a4")
        try:
            bpb_fpc = eval_wiki_bpb(m_fpc, x_eval, y_eval, bpt)
        finally:
            for h in hk_fpc:
                h.remove()

        rot_results[rk] = {
            "ortho_err": float(f"{ortho_err:.2e}"),
            "fp32_max_logit_diff": float(f"{fp32_logit_diff:.2e}"),
            "pre_readout_stats": pre_stats,
            "embed_weight_stats": W_stats,
            "base_full_pt_w4": bpb_fpt,
            "base_full_pt_w4_delta": round(bpb_fpt["bpb"] - base_fp32["bpb"], 4),
            "base_full_pc_ptk_w4": bpb_fpc,
            "base_full_pc_ptk_w4_delta": round(bpb_fpc["bpb"] - base_fp32["bpb"], 4),
        }
        print(
            f"  [{rk:20s}] FP32_diff={fp32_logit_diff:.2e} | pre S_act={pre_stats['s_act']:.2f} k4={pre_stats['kappa4']:+.2f} "
            f"| E S_act={W_stats['s_act']:.2f} k4={W_stats['kappa4']:+.2f} "
            f"| Full-PT4={bpb_fpt['bpb']:.4f} ({bpb_fpt['bpb']-base_fp32['bpb']:+.4f}) "
            f"| Full-PC4={bpb_fpc['bpb']:.4f} ({bpb_fpc['bpb']-base_fp32['bpb']:+.4f})",
            flush=True,
        )

    # Now test live 32M Agent `Full-PT-W4` 4x OOD Evicted vs Empty (exact Phase 8.2 seed=8902, 6 pairs!) on identity vs double_hadamard_32!
    agent_checks: Dict[str, Any] = {}
    for rk in ("identity", "block_hadamard_32", "double_hadamard_32"):
        U = build_orthogonal_rotation(d, rk, seed=2301)
        ma_fpt, hk_a = make_full_quant_with_rotated_readout(m_agent, U, quant_mode="pt_w4a4")
        try:
            ev_4x = audit_evicted_vs_empty_cpu(ma_fpt, tok, test_prefixes, n_pairs=6, n_sents=5, quant_mode="fp32", seed=8902)
            oov_32 = audit_oov_copy_v2(ma_fpt, tok, train_prefixes, test_prefixes, n_probes=32)
        finally:
            for h in hk_a:
                h.remove()
        agent_checks[rk] = {
            "oov_32_raw_top1": oov_32["regime_a_oov_test"]["word_raw_top1"],
            "evicted_4x_oov_full_pt4": ev_4x,
        }
        print(
            f"  [Agent Full-PT4 | {rk:20s}] OOV32={100*oov_32['regime_a_oov_test']['word_raw_top1']:.1f}% | "
            f"4x Evict/Empty branch={100*ev_4x['evicted_branch_acc']:.0f}%/{100*ev_4x['empty_branch_acc']:.0f}% | "
            f"e2e={100*ev_4x['evicted_e2e_acc']:.0f}%/{100*ev_4x['empty_e2e_acc']:.0f}%",
            flush=True,
        )

    out = {
        "experiment": "exp23a_hadamard_readout_32m",
        "checkpoint_base": "results/gpu/round8/track8a/trotter_4x1_v21_bpe_32m_s42.pt",
        "checkpoint_agent": "results/gpu/round8/track8b/trotter_4x1_v21_bpe_32m_agent_s42.pt",
        "base_fp32_wiki_r6": base_fp32,
        "rotations": rot_results,
        "agent_full_pt4_live": agent_checks,
        "wall_s": round(time.perf_counter() - t0, 1),
    }
    sp = os.path.join(out_dir, "exp23a_hadamard_readout_32m.json")
    with open(sp, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Saved Exp 23A -> {sp} in {out['wall_s']}s", flush=True)


if __name__ == "__main__":
    main()
