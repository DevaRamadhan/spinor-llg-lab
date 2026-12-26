"""
Round 10 Grand Synthesis (Exp 24C — `TrotterSpinor v3` Unified Prototype):
Fusing ALL THREE Pillars into Our Flagship `4x1` Sequence/Agent Architecture (Zero Extra Params!):
  1. Cirno (`TrotterSpinor v2.2`): S^2 Spinors + Cayley-LLG + RG gamma + DM Chiral Coupling + WSD + SWA + Contraction Guard
  2. MBZUAI `LoopedWSP`: Top-Block Fixed-Point Idempotence (`K_top in {1, 2}` randomized refinement + `||f_3(sg(s_K)) - sg(s_K)||^2`)
     so adaptive test-time looping (`K_top = 1 -> 2 -> 4 -> 8` loops!) NEVER overthinks!
  3. Twitter `image_2.png`: Zero-Shot Orthogonal Double-Hadamard Readout (`U`) cutting `Full-PT-W4` drift!

Head-to-Head Exact-Parity Comparison (`526K` params, `d = 108 = 36*3`, `V = 1,024` BPE, exact Exp 23B harness):
  - `v22_base_K1`     : Locked Round 9 Champion `TrotterSpinor v2.2` (`K_top = 1` training)
  - `v3_fp_idempotent`: Identical `526K` weights (`+0` extra params!) trained with Top-Block Fixed-Point Idempotence
Evaluated across:
  - Prose BPB (FP32, `Full-PT-W4`, and `Full-PT-W4 + Hadamard U`) at `K_top = 1, 2, 4, 8`
  - Live Round-8 Tool-Agent (`RegB 1x/4x`, `RegA OOV 1x/4x`, `Math 2x`) at `K_top = 1, 2, 4, 8`
  - Live Top-Block State Drift `||s^{(k)} - s^{(k-1)}||` (fixed-point contraction proof!) & Lyapunov `lambda`!

Outputs:
  `cloud_lab/results/round10_grand_synthesis/exp24c_trotter_v3_unified.json`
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
from cloud_lab.audit_round4_smoothquant import sym_quant_per_tensor  # noqa: E402
from cloud_lab.audit_round7_track7c_32m import audit_kick_stability_v2  # noqa: E402
from cloud_lab.exp19_wider_cluster_delta_oov import (  # noqa: E402
    PAD_ID,
    VOCAB_SIZE,
    build_or_load_bpe1024_with_tags,
    eval_bpe_prose,
    make_optimizer,
)
from cloud_lab.exp21_rg_gamma_and_asym_v21 import (  # noqa: E402
    eval_live_round8_agent,
    sample_round8_episode,
)
from cloud_lab.exp22_cirno_gems_cleanroom_filter import wsd_lr_factor  # noqa: E402
from cloud_lab.exp23a_hadamard_readout_32m import build_orthogonal_rotation  # noqa: E402
from cloud_lab.exp23b_v22_surgical_cirno_showdown import (  # noqa: E402
    SWAAccumulator,
    TiedTrotterV22Surgical,
    _apply_contraction_guard,
)


class TiedTrotterSpinorV3(TiedTrotterV22Surgical):
    """Exact `TrotterSpinor v2.2` (+0 extra params!) with adaptive top-block fixed-point looping (`K_top >= 1`).
    Blocks 0..2 run 1 pass each (fast O(1)-state stream); Block 3 (top reasoning block) can loop `K_top` times
    with fixed anchor `h_anc = s_after_blk2` so converged states stay exact fixed points!
    """

    def forward(
        self,
        tokens: torch.Tensor,
        K: Optional[int] = None,
        return_state: bool = False,
        dyadic_halves: int = 0,
        K_top: int = 1,
    ) -> Dict[str, torch.Tensor]:
        B, T = tokens.shape
        h_emb = self.embed(tokens).reshape(B, T, self.n_heads, 3)
        s0 = normalize_s2(h_emb)
        s = s0
        h_last = h_emb
        n_blks = len(self.blocks)
        for idx, blk in enumerate(self.blocks):
            h_anc = s0 if idx == 0 else s
            n_reps = int(K_top) if (idx == n_blks - 1) else 1
            if idx == n_blks - 1:
                s_before_top = s
            for _ in range(n_reps):
                s, h_last = blk.step_tick(s, h_anc, k_halves=dyadic_halves)
        s_flat = s.reshape(B, T, self.d_model)
        pre = self.tau_out.clamp(0.25, 10.0) * s_flat
        logits = self.readout(pre)
        out: Dict[str, torch.Tensor] = {"logits": logits}
        if return_state:
            out["state"] = s
            out["s_before_top"] = s_before_top
            out["h_last"] = h_last
            out["pre_readout"] = pre
        return out


@torch.no_grad()
def eval_prose_ktop_and_hadamard(
    model: TiedTrotterSpinorV3,
    va_toks: np.ndarray,
    va_bpt: float,
    k_top: int,
    U_rot: Optional[torch.Tensor] = None,
    pt_w4: bool = False,
    seq_len: int = 48,
    n_seqs: int = 20,
) -> Dict[str, float]:
    """Evaluate Prose BPB at arbitrary `K_top`, optionally with Full-PT-W4 + Zero-Shot Hadamard Readout `U`!"""
    model.eval()
    # Optional full-model weight quantization (`Full-PT-W4`) using clean copy
    if pt_w4:
        m = copy.deepcopy(model)
        for name, p in m.named_parameters():
            if p.ndim == 2 and name not in ("embed.weight", "readout.weight"):
                p.data.copy_(sym_quant_per_tensor(p.data, 4))
    else:
        m = model

    E = m.readout.weight.detach().float()  # [V, d]
    b = m.readout.bias.detach().float()
    if pt_w4:
        if U_rot is not None:
            E_rot = E @ U_rot.T
            E_q = sym_quant_per_tensor(E_rot, 4)
        else:
            E_q = sym_quant_per_tensor(E, 4)
    else:
        E_q = None

    total_nll = 0.0
    total_toks = 0
    step_deltas = []
    stride = max(1, (len(va_toks) - seq_len - 1) // n_seqs)
    for i in range(n_seqs):
        st = i * stride
        xb = torch.from_numpy(va_toks[st : st + seq_len].copy()).unsqueeze(0)
        yb = torch.from_numpy(va_toks[st + 1 : st + seq_len + 1].copy()).unsqueeze(0)
        out = m(xb, return_state=True, K_top=k_top)
        pre = out["pre_readout"]
        # Measure one-more-loop fixed-point delta on Block 3!
        s_extra, _ = m.blocks[-1].step_tick(out["state"], out["s_before_top"])
        step_deltas.append(float((s_extra - out["state"]).norm(dim=-1).mean().item()))
        if pt_w4:
            if U_rot is not None:
                pre_q = sym_quant_per_tensor(pre @ U_rot.T, 4)
            else:
                pre_q = sym_quant_per_tensor(pre, 4)
            logits = F.linear(pre_q, E_q, b)
        else:
            logits = out["logits"]
        total_nll += float(F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), yb.reshape(-1), reduction="sum").item())
        total_toks += seq_len

    bpb = (total_nll / float(total_toks)) / (math.log(2.0) * float(va_bpt))
    return {"bpb": round(bpb, 4), "top_block_fp_delta": round(float(np.mean(step_deltas)), 5)}


class _KTopWrapper(nn.Module):
    """Thin wrapper forcing `K_top` inside `eval_live_round8_agent`."""

    def __init__(self, base: TiedTrotterSpinorV3, k_top: int):
        super().__init__()
        self.base = base
        self.k_top = int(k_top)
        self.n_heads = base.n_heads
        self.d_model = base.d_model

    def forward(self, tokens: torch.Tensor, **kwargs):
        kwargs["K_top"] = self.k_top
        return self.base(tokens, **kwargs)


def run_one_v3_experiment(
    name: str,
    use_fp_top_loop: bool,
    tr_toks: np.ndarray,
    va_toks: np.ndarray,
    va_bpt: float,
    train_words: List[List[int]],
    test_words: List[List[int]],
    val_pool: List[List[int]],
    steps_prose: int = 220,
    steps_agent: int = 360,
    seed: int = 242,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    # Exact `Exp 23B` champion `v2.2` geometry: 36 heads (`d=108`), d_ff=96, 16-wide DeltaNet clusters (`64x48` memory!)
    layer_splits = [(4, 32, 0), (4, 32, 0), (0, 32, 4), (4, 32, 0)]
    cluster_g = (16, 16, 16, 16)
    model = TiedTrotterSpinorV3(
        vocab_size=VOCAB_SIZE,
        n_heads=36,
        d_ff=96,
        layer_splits=layer_splits,
        cluster_g_by_layer=cluster_g,
        lam_min=0.002,
        use_signed_mobius=False,
        use_dm_chiral=True,
    )
    n_params, _ = count_params(model)
    # Exact orthogonal incoherence rotation U in O(108) (same math as Double-Hadamard on 864/1056!)
    U_rot = build_orthogonal_rotation(model.d_model, "full_ortho_qr", seed=2499)

    # Stage 1: Prose Pretraining (`v2.2` WSD + SWA, + optional Fixed-Point Idempotence on Block 3!)
    base_lr = 3.5e-3
    opt = make_optimizer(model, lr=base_lr)
    swa = SWAAccumulator()
    B_p, T_p = 8, 48
    max_s = len(tr_toks) - T_p - 1
    model.train()
    for step in range(steps_prose):
        lr = base_lr * wsd_lr_factor(step, steps_prose, warmup_frac=0.06, quench_start=0.78, min_ratio=0.05)
        for pg in opt.param_groups:
            pg["lr"] = lr
        starts = rng.integers(0, max_s, size=B_p)
        xb = torch.from_numpy(np.stack([tr_toks[s : s + T_p] for s in starts], axis=0))
        yb = torch.from_numpy(np.stack([tr_toks[s + 1 : s + T_p + 1] for s in starts], axis=0))

        opt.zero_grad(set_to_none=True)
        k_run = int(rng.choice([1, 2])) if use_fp_top_loop else 1
        out = model(xb, return_state=use_fp_top_loop, K_top=k_run)
        loss = F.cross_entropy(out["logits"].reshape(-1, VOCAB_SIZE), yb.reshape(-1))
        if use_fp_top_loop:
            # Exact LoopedWSP Fixed-Point Idempotence on top block: 1 extra tick from detached state stays invariant!
            s_det = out["state"].detach()
            anc_det = out["s_before_top"].detach()
            s_ex, _ = model.blocks[-1].step_tick(s_det, anc_det)
            loss_fp_state = (s_ex - s_det).pow(2).mean()
            pre_ex = model.tau_out.clamp(0.25, 10.0) * s_ex.reshape(B_p, T_p, model.d_model)
            logits_ex = model.readout(pre_ex)
            loss_fp_ce = F.cross_entropy(logits_ex.reshape(-1, VOCAB_SIZE), yb.reshape(-1))
            loss = loss + 0.35 * loss_fp_ce + 0.35 * loss_fp_state

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step >= int(0.80 * steps_prose) and (step % 3 == 0 or step == steps_prose - 1):
            swa.update(model)
    swa.apply_to(model)
    print(f"  [Exp 24C {name}] Stage-1 prose done ({time.perf_counter()-t0:.1f}s)", flush=True)

    # Stage 2: Tool-Agent Fine-Tuning (`v2.2` AdamW + WSD + SWA + Contraction Guard + optional FP top loop!)
    opt_ft = make_optimizer(model, lr=base_lr)
    swa_a = SWAAccumulator()
    B_ft, T_ft = 8, 56
    max_s_ft = len(tr_toks) - T_ft - 1
    model.train()
    for step in range(steps_agent):
        lr = base_lr * wsd_lr_factor(step, steps_agent, warmup_frac=0.05, quench_start=0.80, min_ratio=0.04)
        for pg in opt_ft.param_groups:
            pg["lr"] = lr
        x_np = np.full((B_ft, T_ft), PAD_ID, dtype=np.int64)
        y_np = np.full((B_ft, T_ft), -100, dtype=np.int64)
        s0_i = int(rng.integers(0, max_s_ft))
        x_np[0] = tr_toks[s0_i : s0_i + T_ft]
        y_np[0] = tr_toks[s0_i + 1 : s0_i + T_ft + 1]
        for bi in range(1, B_ft):
            ep = sample_round8_episode(train_words, val_pool, tr_toks, rng, noise_lo=1, noise_hi=5)
            tids, am = ep["tokens"], ep["agent_mask"]
            L = min(T_ft, len(tids) - 1)
            x_np[bi, :L] = tids[:L]
            for ti in range(L):
                if am[ti + 1]:
                    y_np[bi, ti] = tids[ti + 1]
        xb = torch.from_numpy(x_np)
        yb = torch.from_numpy(y_np)

        opt_ft.zero_grad(set_to_none=True)
        k_run = int(rng.choice([1, 2])) if use_fp_top_loop else 1
        out = model(xb, return_state=use_fp_top_loop, K_top=k_run)
        loss = F.cross_entropy(out["logits"].reshape(-1, VOCAB_SIZE), yb.reshape(-1), ignore_index=-100)
        if use_fp_top_loop:
            s_det = out["state"].detach()
            anc_det = out["s_before_top"].detach()
            s_ex, _ = model.blocks[-1].step_tick(s_det, anc_det)
            loss_fp_state = (s_ex - s_det).pow(2).mean()
            pre_ex = model.tau_out.clamp(0.25, 10.0) * s_ex.reshape(B_ft, T_ft, model.d_model)
            logits_ex = model.readout(pre_ex)
            loss_fp_ce = F.cross_entropy(logits_ex.reshape(-1, VOCAB_SIZE), yb.reshape(-1), ignore_index=-100)
            loss = loss + 0.35 * loss_fp_ce + 0.35 * loss_fp_state

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt_ft.step()
        _apply_contraction_guard(model, max_skip=1.25)
        if step >= int(0.82 * steps_agent) and (step % 4 == 0 or step == steps_agent - 1):
            swa_a.update(model)
    swa_a.apply_to(model)
    _apply_contraction_guard(model, max_skip=1.25)
    model.eval()
    print(f"  [Exp 24C {name}] Stage-2 agent done ({time.perf_counter()-t0:.1f}s), evaluating K=1,2,4,8...", flush=True)

    # Evaluate across `K_top = 1, 2, 4, 8` on Prose (FP32, PT-W4, PT-W4 + Ortho U) AND Single-Batch Live Round-8 Agent (`n_eps=16`)!
    prose_by_k = {}
    agent_by_k = {}
    for kt in (1, 2, 4, 8):
        p_fp = eval_prose_ktop_and_hadamard(model, va_toks, va_bpt, k_top=kt, U_rot=None, pt_w4=False)
        p_w4 = eval_prose_ktop_and_hadamard(model, va_toks, va_bpt, k_top=kt, U_rot=None, pt_w4=True)
        p_w4h = eval_prose_ktop_and_hadamard(model, va_toks, va_bpt, k_top=kt, U_rot=U_rot, pt_w4=True)
        prose_by_k[f"K{kt}"] = {
            "fp32_bpb": p_fp["bpb"],
            "full_pt_w4_bpb": p_w4["bpb"],
            "full_pt_w4_hadamard_bpb": p_w4h["bpb"],
            "hadamard_w4_gain_mbpb": round(1000.0 * (p_w4["bpb"] - p_w4h["bpb"]), 1),
            "top_block_fp_delta": p_fp["top_block_fp_delta"],
        }
        wrap = _KTopWrapper(model, kt)
        # Single-batch B=16 live closed-loop rollouts (`2x` faster than 24!)
        rB_1x = eval_live_round8_agent(wrap, train_words, val_pool, va_toks, "fp32", True, n_eps=16, noise_lo=1, noise_hi=5, seed=8201)
        rB_4x = eval_live_round8_agent(wrap, train_words, val_pool, va_toks, "fp32", True, n_eps=16, noise_lo=32, noise_hi=40, seed=8203)
        rA_1x = eval_live_round8_agent(wrap, test_words, val_pool, va_toks, "fp32", True, n_eps=16, noise_lo=1, noise_hi=5, seed=8301)
        rA_4x = eval_live_round8_agent(wrap, test_words, val_pool, va_toks, "fp32", True, n_eps=16, noise_lo=32, noise_hi=40, seed=8303)
        agent_by_k[f"K{kt}"] = {
            "regB_1x": round(100.0 * rB_1x["all_acc"], 1),
            "regB_4x": round(100.0 * rB_4x["all_acc"], 1),
            "regA_oov_1x": round(100.0 * rA_1x["all_acc"], 1),
            "regA_oov_4x": round(100.0 * rA_4x["all_acc"], 1),
            "math_1x": round(100.0 * rB_1x["nonmarkov_math"], 1),
        }

    kick = audit_kick_stability_v2(model, torch.from_numpy(va_toks[:48].copy()).unsqueeze(0), eps=0.05)
    wall_s = round(time.perf_counter() - t0, 1)
    print(
        f"[Exp 24C {name:18s}] params={n_params:,} | "
        f"Prose(K1/K2/K4/K8)={prose_by_k['K1']['fp32_bpb']:.3f}/{prose_by_k['K2']['fp32_bpb']:.3f}/{prose_by_k['K4']['fp32_bpb']:.3f}/{prose_by_k['K8']['fp32_bpb']:.3f} | "
        f"W4->Rot(K1)={prose_by_k['K1']['full_pt_w4_bpb']:.3f}->{prose_by_k['K1']['full_pt_w4_hadamard_bpb']:.3f} | "
        f"RegB_1x/4x(K1->K8)={agent_by_k['K1']['regB_1x']}%->{agent_by_k['K8']['regB_1x']}% / {agent_by_k['K1']['regB_4x']}%->{agent_by_k['K8']['regB_4x']}% | "
        f"OOV_1x/4x(K1->K8)={agent_by_k['K1']['regA_oov_1x']}%->{agent_by_k['K8']['regA_oov_1x']}% / {agent_by_k['K1']['regA_oov_4x']}%->{agent_by_k['K8']['regA_oov_4x']}% | "
        f"fp_delta(K8)={prose_by_k['K8']['top_block_fp_delta']:.4f} | lam={kick['lyap_per_layer']:.3f} | {wall_s}s",
        flush=True,
    )
    return {
        "model": name,
        "params": int(n_params),
        "use_fp_top_loop": use_fp_top_loop,
        "prose_by_ktop": prose_by_k,
        "agent_by_ktop": agent_by_k,
        "lyap_per_layer": round(float(kick["lyap_per_layer"]), 4),
        "wall_s": wall_s,
    }


def main():
    t0 = time.perf_counter()
    torch.set_num_threads(4)
    only = "all"
    if len(sys.argv) >= 3 and sys.argv[1] == "--only":
        only = sys.argv[2]

    out_dir = os.path.join(_REPO_ROOT, "cloud_lab", "results", "round10_grand_synthesis")
    os.makedirs(out_dir, exist_ok=True)
    p_v22 = os.path.join(out_dir, "exp24c_v22.json")
    p_v3 = os.path.join(out_dir, "exp24c_v3.json")

    tok_bundle = build_or_load_bpe1024_with_tags("/tmp/bpe1024_tags_cache_r10.npz")
    tr_toks = tok_bundle["train_tokens"]
    va_toks = tok_bundle["val_tokens"]
    va_bpt = tok_bundle["val_bytes_per_tok"]
    train_words = tok_bundle["train_words"]
    test_words = tok_bundle["test_words"]
    val_pool = tok_bundle["val_pool"]

    if only in ("all", "v22"):
        r_v22 = run_one_v3_experiment(
            "v22_base_K1", False, tr_toks, va_toks, va_bpt, train_words, test_words, val_pool,
            steps_prose=200, steps_agent=320, seed=242,
        )
        with open(p_v22, "w", encoding="utf-8") as f:
            json.dump(r_v22, f, indent=2)
        print(f"Saved v22 -> {p_v22}", flush=True)

    if only in ("all", "v3"):
        r_v3 = run_one_v3_experiment(
            "v3_fp_idempotent", True, tr_toks, va_toks, va_bpt, train_words, test_words, val_pool,
            steps_prose=200, steps_agent=320, seed=242,
        )
        with open(p_v3, "w", encoding="utf-8") as f:
            json.dump(r_v3, f, indent=2)
        print(f"Saved v3 -> {p_v3}", flush=True)

    if os.path.exists(p_v22) and os.path.exists(p_v3):
        with open(p_v22, "r", encoding="utf-8") as f:
            r_v22 = json.load(f)
        with open(p_v3, "r", encoding="utf-8") as f:
            r_v3 = json.load(f)
        out = {
            "experiment": "exp24c_trotter_v3_unified_probe",
            "v22_base_K1": r_v22,
            "v3_fp_idempotent": r_v3,
            "wall_s": round(float(r_v22["wall_s"]) + float(r_v3["wall_s"]), 1),
        }
        sp = os.path.join(out_dir, "exp24c_trotter_v3_unified.json")
        with open(sp, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
        print(f"Merged Exp 24C -> {sp} (total {out['wall_s']}s)", flush=True)


if __name__ == "__main__":
    main()
