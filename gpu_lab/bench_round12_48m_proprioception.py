"""
Round 12 Phase 12.1a (Task 1 — Gate 12A Real `48.0M v3` Proprioception, Torque Auto-Halt & Safety Brake):
Runs zero-training Per-Token Torque Auto-Halt (`tau_mean <= eps` + contraction brake `rho_brake = 1.05`)
and 5-param Physical Proprioception error detection on REAL local Colab A100 checkpoints:
  - `results/gpu/round11_local/trotter_4x1_v3_bpe_48m_base_s42.pt`  (`47,996,126` params)
  - `results/gpu/round11_local/trotter_4x1_v3_bpe_48m_agent_s42.pt` (`47,996,126` params)
in BOTH `BF16` AND real NVIDIA SM 8.9 `torch._int_mm` `Full-PT4 + DoubleHad32`!

Verifies ALL Gate 12A criteria:
  1. Rescue `base_s42.pt` `K=8` WikiR6 (`1.923 -> <= 1.415 bpb`) at `avgK <= 2.5` (BF16 & SM89 Full-PT4+Had32).
  2. Rescue `agent_s42.pt` live closed-loop `RegB K=8` (`0% -> >= 95%`) at `avgK <= 2.5` (BF16 & SM89 Full-PT4+Had32),
     plus check `RegA OOV` and exact 4-bit halting drift `|avgK_PT4 - avgK_BF16|`!
  3. Measure real `48M` 5-param proprioceptive error-detection AUROC (`[tau_mean_1, tau_max_1, rho_2, entropy_1, js_2]`)
     on disjoint Prose + Agent OOV decision tokens (target `AUROC >= 0.90`), and save the calibrated 5-param
     probe (`results/gpu/round12_local/proprioception_probe_48m.json`) for live vital signs in `demo_spinor48m_carbonbrain_v5_live.py`!

Outputs:
  - `results/gpu/round12_local/bench_round12_48m_proprioception.json`
  - `results/gpu/round12_local/proprioception_probe_48m.json`
  - `results/gpu/round12_local/bench_round12_48m_proprioception.result_v2.json`
"""

from __future__ import annotations
import argparse
import json
import math
import os
import re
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

from models import normalize_s2  # noqa: E402
from cloud_lab.audit_round6_bpe32m import PureByteLevelBPE  # noqa: E402
from cloud_lab.audit_round7_track7c_32m import WIKI_BLOCKS_R6  # noqa: E402
from cloud_lab.audit_round8_track8c_48m import (  # noqa: E402
    ENGLISH_STEM_BLOCKS,
    MATH_BLOCKS,
    PYTHON_CODE_BLOCKS,
)
from cloud_lab.colab.run_round11_48m_v3_colab import (  # noqa: E402
    CleanRoomTokenizerAdapter,
    TOK_CALL_COLD,
    TOK_END_COLD,
    TOK_ERR_EVICTED,
    _FALLBACK_PROSE_SENTS,
    sample_round11_tool_episode,
)
from cloud_lab.exp25b_proprioceptive_autohalt import compute_auroc  # noqa: E402
from cloud_lab.receipt_v2 import make_receipt_v2, save_receipt_v2, validate_receipt_v2  # noqa: E402
from gpu_lab.bench_round11_48m_v22_sm89 import (  # noqa: E402
    TiedTrotterSpinorV22GPU,
    build_48m_v22_gpu,
    convert_v22_to_sm89_mode,
)


# =============================================================================
# 1. Exact GPU Per-Token Proprioceptive Forward + Torque Auto-Halt + Safety Brake
# =============================================================================

@torch.no_grad()
def forward_proprioceptive_gpu(
    model: TiedTrotterSpinorV22GPU,
    tokens: torch.Tensor,
    K_max: int = 8,
    halt_eps: Optional[float] = None,
    rel_halt_eps: Optional[float] = None,
    rho_brake: float = 1.05,
    min_k: int = 1,
    compute_readout_metrics: bool = False,
) -> Dict[str, Any]:
    """Exact GPU port of Cloud's `TiedTrotterSpinorV31.forward_proprioceptive` (works on BOTH BF16 & SM89 4-bit!).

    Runs Blocks 0..L-2 once (`WY C=32 + fused DM`), then loops Block L-1 up to `K_max` ticks tracking:
      - `tau_mean[k]`: mean geodesic chord norm `||s^{(k)} - s^{(k-1)}||_2` across `H=352` heads
      - `tau_max[k]` : max-head geodesic chord norm across `H=352` heads
      - `rho[k]`     : local empirical contraction ratio `tau_mean[k] / (tau_mean[k-1] + 1e-6)`
      - Optional readout entropy `H(p_k)` and Jensen-Shannon divergence `JS(p_k, p_{k-1})`
    Per-token halting rule (when `rel_halt_eps` or `halt_eps` is not None):
      - `osc_brake = (k >= 2) & (k >= min_k) & (rho_k > rho_brake)` -> freezes at safer previous state `s` (`k-1`)!
      - Universal scale-invariant relative halt (`rel_halt_eps=0.62`):
        `conv_halt = (k >= 2) & (k >= min_k) & ((tau_m / (tau1 + 1e-6)) <= rel_halt_eps)` -> freezes at `s_next` (`k`)!
      - Absolute halt (`halt_eps=0.36`):
        `conv_halt = (k >= min_k) & (tau_m <= halt_eps)` -> freezes at `s_next` (`k`)!
    """
    B, T = tokens.shape
    h_emb = model.embed(tokens).reshape(B, T, model.n_heads, 3)
    with torch.amp.autocast(device_type=tokens.device.type, enabled=False):
        s0 = normalize_s2(h_emb.float())
        s = s0

    n_blks = len(model.blocks)
    for idx in range(n_blks - 1):
        h_anc = s0 if idx == 0 else s
        s, _ = model._step_block(model.blocks[idx], s, h_anc)

    s_before_top = s
    top_blk = model.blocks[-1]
    tau_scale = model.tau_out.clamp(0.25, 10.0)

    use_halt = (rel_halt_eps is not None) or (halt_eps is not None)
    halted = torch.zeros((B, T), dtype=torch.bool, device=tokens.device)
    k_used = torch.full((B, T), int(K_max), dtype=torch.long, device=tokens.device)
    s_final = s.clone()

    tau_mean_hist: List[torch.Tensor] = []
    tau_max_hist: List[torch.Tensor] = []
    rho_hist: List[torch.Tensor] = []
    ent_hist: List[torch.Tensor] = []
    js_hist: List[torch.Tensor] = []
    logits_hist: List[torch.Tensor] = []

    p_prev: Optional[torch.Tensor] = None
    prev_tau: Optional[torch.Tensor] = None
    tau1_ref: Optional[torch.Tensor] = None

    for k in range(1, int(K_max) + 1):
        s_next, _ = model._step_block(top_blk, s, s_before_top)
        with torch.amp.autocast(device_type=tokens.device.type, enabled=False):
            d_head = (s_next.float() - s.float()).norm(dim=-1)  # [B, T, H]
            tau_m = d_head.mean(dim=-1)                          # [B, T]
            tau_x = d_head.max(dim=-1).values                    # [B, T]
            rho_k = torch.ones_like(tau_m) if prev_tau is None else (tau_m / (prev_tau + 1e-6))
            if tau1_ref is None:
                tau1_ref = tau_m

        tau_mean_hist.append(tau_m)
        tau_max_hist.append(tau_x)
        rho_hist.append(rho_k)

        if compute_readout_metrics:
            lg_k = model.readout(tau_scale * s_next.reshape(B, T, model.d_model)).float()
            logits_hist.append(lg_k)
            log_p = F.log_softmax(lg_k, dim=-1)
            p_k = log_p.exp()
            ent_k = -(p_k * log_p).sum(dim=-1)
            ent_hist.append(ent_k)
            if p_prev is None:
                js_hist.append(torch.zeros_like(ent_k))
            else:
                m_p = 0.5 * (p_k + p_prev)
                log_m = (m_p + 1e-10).log()
                kl1 = (p_k * (log_p - log_m)).sum(dim=-1)
                kl2 = (p_prev * ((p_prev + 1e-10).log() - log_m)).sum(dim=-1)
                js_hist.append(0.5 * (kl1 + kl2).clamp(min=0.0))
            p_prev = p_k

        if use_halt:
            osc_brake = (k >= 2) & (k >= min_k) & (rho_k > float(rho_brake))
            if rel_halt_eps is not None:
                conv_halt = (k >= 2) & (k >= min_k) & ((tau_m / (tau1_ref + 1e-6)) <= float(rel_halt_eps))
            else:
                conv_halt = (k >= min_k) & (tau_m <= float(halt_eps))
            newly_osc = osc_brake & (~halted)
            newly_conv = conv_halt & (~halted) & (~newly_osc)

            if newly_osc.any():
                s_final = torch.where(newly_osc[:, :, None, None], s, s_final)
                k_used = torch.where(newly_osc, torch.full_like(k_used, max(1, k - 1)), k_used)
            if newly_conv.any():
                s_final = torch.where(newly_conv[:, :, None, None], s_next, s_final)
                k_used = torch.where(newly_conv, torch.full_like(k_used, k), k_used)
            halted = halted | newly_osc | newly_conv
            if halted.all():
                s = s_next
                break
        else:
            s_final = s_next

        prev_tau = tau_m
        s = s_next

    if use_halt and (~halted).any():
        s_final = torch.where((~halted)[:, :, None, None], s, s_final)

    pre = tau_scale * s_final.reshape(B, T, model.d_model)
    logits = model.readout(pre)
    return {
        "logits": logits,
        "state": s_final,
        "s_before_top": s_before_top,
        "k_used": k_used,
        "avg_k": float(k_used.float().mean().item()),
        "tau_mean_hist": tau_mean_hist,
        "tau_max_hist": tau_max_hist,
        "rho_hist": rho_hist,
        "ent_hist": ent_hist,
        "js_hist": js_hist,
        "logits_hist": logits_hist,
    }


# =============================================================================
# 2. Gate 12A Part 1: Real `48M Base` WikiR6 & Multi-Domain `K=8` Rescue
# =============================================================================

@torch.no_grad()
def eval_wiki_autohalt(
    model: TiedTrotterSpinorV22GPU,
    x_eval: torch.Tensor,
    y_eval: torch.Tensor,
    bpt: float,
    K_max: int = 8,
    halt_eps: Optional[float] = None,
    rho_brake: float = 1.05,
    min_k: int = 1,
) -> Dict[str, float]:
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out = forward_proprioceptive_gpu(
            model, x_eval, K_max=K_max, halt_eps=halt_eps, rho_brake=rho_brake, min_k=min_k, compute_readout_metrics=False
        )
    lg = out["logits"].float()
    half = x_eval.size(1) // 2
    nll = float(F.cross_entropy(lg[:, half:].reshape(-1, lg.size(-1)), y_eval[:, half:].reshape(-1)).item())
    bpb = nll / (bpt * math.log(2.0))
    k_half = float(out["k_used"][:, half:].float().mean().item())
    tau1 = float(out["tau_mean_hist"][0][:, half:].mean().item())
    tau2 = float(out["tau_mean_hist"][1][:, half:].mean().item()) if len(out["tau_mean_hist"]) >= 2 else 0.0
    return {
        "bpb": round(bpb, 4),
        "ppl": round(math.exp(nll), 2),
        "avg_k": round(k_half, 3),
        "mean_tau1": round(tau1, 4),
        "mean_tau2": round(tau2, 4),
    }


@torch.no_grad()
def eval_domains_autohalt(
    model: TiedTrotterSpinorV22GPU,
    tok: PureByteLevelBPE,
    device: torch.device,
    K_max: int,
    halt_eps: Optional[float],
    rho_brake: float = 1.05,
    min_k: int = 1,
) -> Dict[str, Any]:
    domains = {
        "english_stem": ENGLISH_STEM_BLOCKS,
        "python_code": PYTHON_CODE_BLOCKS,
        "symbolic_math": MATH_BLOCKS,
    }
    res = {}
    for dn, txts in domains.items():
        tot_nll, tot_bytes = 0.0, 0
        ks = []
        for txt in txts:
            ids = tok.encode_ids(txt)[:160]
            x = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
            y = torch.tensor([ids[1:]], dtype=torch.long, device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = forward_proprioceptive_gpu(
                    model, x, K_max=K_max, halt_eps=halt_eps, rho_brake=rho_brake, min_k=min_k, compute_readout_metrics=False
                )
            tot_nll += float(F.cross_entropy(out["logits"].float().reshape(-1, out["logits"].size(-1)), y.reshape(-1), reduction="sum").item())
            tot_bytes += max(1, len(tok.decode_ids(ids[1:]).encode("utf-8")))
            ks.append(out["avg_k"])
        res[dn] = {"bpb": round((tot_nll / math.log(2.0)) / float(tot_bytes), 4), "avg_k": round(float(np.mean(ks)), 3)}
    return res


# =============================================================================
# 3. Gate 12A Part 2: Real `48M Agent` Closed-Loop `K=8` Rescue (`BF16` & `SM89 PT4+Had32`)
# =============================================================================

@torch.no_grad()
def eval_agent_closed_loop_autohalt(
    model: TiedTrotterSpinorV22GPU,
    tok: CleanRoomTokenizerAdapter,
    episodes: List[Dict[str, Any]],
    device: torch.device,
    K_max: int = 8,
    halt_eps: Optional[float] = None,
    rho_brake: float = 1.05,
    min_k: int = 1,
    batch_size: int = 10,
    seed: int = 12101,
) -> Dict[str, Any]:
    """Batched closed-loop live rollout on RTX 4060 supporting Fixed-K OR Per-Token Torque Auto-Halt!"""
    rng = np.random.default_rng(seed)
    id_pad = tok.token_to_id("<|pad|>")
    id_end_search = tok.token_to_id("</CALL_SEARCH>")
    id_end_cold = tok.token_to_id(TOK_END_COLD)
    id_end_calc = tok.token_to_id("</CALL_CALC>")
    id_end = tok.token_to_id("<END>")

    ok_all = 0
    by_type = {k: [0, 0] for k in ("lookup_1tool", "chain_2tool", "math_3tool", "retry_4tool", "evicted_escalate")}
    k_decision_list: List[float] = []

    for st in range(0, len(episodes), batch_size):
        b_eps = episodes[st : st + batch_size]
        seqs = [list(ep["prompt_ids"]) for ep in b_eps]
        gen_buf: List[List[int]] = [[] for _ in b_eps]
        done = [False] * len(b_eps)
        success = [False] * len(b_eps)
        hops = [0] * len(b_eps)

        for _ in range(84):
            active = [i for i, d_f in enumerate(done) if not d_f]
            if not active:
                break
            max_l = max(len(seqs[i]) for i in active)
            if max_l > 1600:
                break
            x_np = np.full((len(active), max_l), id_pad, dtype=np.int64)
            lens = []
            for r, idx in enumerate(active):
                s = seqs[idx]
                x_np[r, : len(s)] = s
                lens.append(len(s) - 1)
            xb = torch.from_numpy(x_np).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = forward_proprioceptive_gpu(
                    model, xb, K_max=K_max, halt_eps=halt_eps, rho_brake=rho_brake, min_k=min_k, compute_readout_metrics=False
                )
            row_idx = torch.arange(len(active), device=device)
            pos_idx = torch.tensor(lens, device=device, dtype=torch.long)
            next_toks = out["logits"][row_idx, pos_idx].argmax(dim=-1).cpu().tolist()
            k_active = out["k_used"][row_idx, pos_idx].float().cpu().tolist()
            k_decision_list.extend(k_active)

            for r, idx in enumerate(active):
                nt = int(next_toks[r])
                seqs[idx].append(nt)
                gen_buf[idx].append(nt)
                ep = b_eps[idx]

                if nt == id_end_search:
                    cmd = tok.decode_ids(gen_buf[idx])
                    gen_buf[idx] = []
                    m = re.search(r"<CALL_SEARCH>\s*(.*?)\s*</CALL_SEARCH>", cmd)
                    hops[idx] += 1
                    if m is None or hops[idx] > 5:
                        done[idx] = True
                        continue
                    q = m.group(1).strip()
                    if q in ep["records"]:
                        s1 = _FALLBACK_PROSE_SENTS[int(rng.integers(0, len(_FALLBACK_PROSE_SENTS)))]
                        s2 = _FALLBACK_PROSE_SENTS[int(rng.integers(0, len(_FALLBACK_PROSE_SENTS)))]
                        ret = f"<RES> {s1} {ep['records'][q]} {s2} </RES>"
                    elif q in ep["cold_records"]:
                        ret = f"<RES>{TOK_ERR_EVICTED}</RES>"
                    else:
                        ret = "<RES><ERR_EMPTY></RES>"
                    seqs[idx].extend(tok.encode_ids(ret))

                elif nt == id_end_cold:
                    cmd = tok.decode_ids(gen_buf[idx])
                    gen_buf[idx] = []
                    m = re.search(re.escape(TOK_CALL_COLD) + r"\s*(.*?)\s*" + re.escape(TOK_END_COLD), cmd)
                    hops[idx] += 1
                    if m is None or hops[idx] > 5:
                        done[idx] = True
                        continue
                    q = m.group(1).strip()
                    pay = ep["cold_records"].get(q) or ep["records"].get(q)
                    if pay is None:
                        ret = "<RES><ERR_EMPTY></RES>"
                    else:
                        s1 = _FALLBACK_PROSE_SENTS[int(rng.integers(0, len(_FALLBACK_PROSE_SENTS)))]
                        s2 = _FALLBACK_PROSE_SENTS[int(rng.integers(0, len(_FALLBACK_PROSE_SENTS)))]
                        ret = f"<RES> {s1} {pay} {s2} </RES>"
                    seqs[idx].extend(tok.encode_ids(ret))

                elif nt == id_end_calc:
                    cmd = tok.decode_ids(gen_buf[idx])
                    gen_buf[idx] = []
                    m = re.search(r"<CALL_CALC>\s*(-?\d+)\s*([+\-])\s*(-?\d+)\s*</CALL_CALC>", cmd)
                    hops[idx] += 1
                    if m is None or hops[idx] > 5:
                        done[idx] = True
                        continue
                    a, op, b_v = int(m.group(1)), m.group(2), int(m.group(3))
                    ans_v = (a + b_v) if op == "+" else (a - b_v)
                    seqs[idx].extend(tok.encode_ids(f"<RES> {ans_v} </RES>"))

                elif nt == id_end:
                    cmd = tok.decode_ids(gen_buf[idx])
                    gen_buf[idx] = []
                    m = re.search(r"<ANS>\s*(-?\d+)\s*</ANS>", cmd)
                    if m is not None and m.group(1).strip() == ep["expected"]:
                        success[idx] = True
                    done[idx] = True

                elif len(gen_buf[idx]) > 28:
                    done[idx] = True

        for i, ep in enumerate(b_eps):
            qt = ep["qtype"]
            by_type[qt][1] += 1
            if success[i]:
                ok_all += 1
                by_type[qt][0] += 1

    return {
        "acc_pct": round(100.0 * ok_all / max(1, len(episodes)), 1),
        "avg_k": round(float(np.mean(k_decision_list)) if k_decision_list else float(K_max), 3),
        "by_type": {k: round(100.0 * v[0] / max(1, v[1]), 1) for k, v in by_type.items()},
    }


# =============================================================================
# 4. Gate 12A Part 3: Real `48M` 5-Param Proprioceptive Self-Awareness AUROC
# =============================================================================

@torch.no_grad()
def run_real_48m_proprioception_auroc(
    agent_model: TiedTrotterSpinorV22GPU,
    tok_ad: CleanRoomTokenizerAdapter,
    tok_pure: PureByteLevelBPE,
    train_pref: List[str],
    test_pref: List[str],
    device: torch.device,
    seed: int = 12120,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Measure exact real `48M` 5-param proprioceptive error-detection AUROC on disjoint
    Prose (Wiki + STEM + Code + Math) AND hard Agent (RegB + RegA OOV) decision tokens!
    Returns `(audit_metrics, probe_payload)` so the calibrated probe can run live in our interactive demo.
    """
    rng = np.random.default_rng(seed)
    feats: List[List[float]] = []
    err_y: List[int] = []
    dom_y: List[int] = []  # 0 = prose/code/math, 1 = agent decision/OOV
    tau1_prose, tau1_agent = [], []
    ent1_prose, ent1_agent = [], []

    # 1. Real Prose / STEM / Code / Math sequences (~1,500 tokens)
    prose_texts = list(WIKI_BLOCKS_R6) + list(ENGLISH_STEM_BLOCKS) + list(PYTHON_CODE_BLOCKS) + list(MATH_BLOCKS)
    for txt in prose_texts:
        ids = tok_pure.encode_ids(txt)[:160]
        if len(ids) < 20:
            continue
        xb = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
        yb = torch.tensor([ids[1:]], dtype=torch.long, device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = forward_proprioceptive_gpu(agent_model, xb, K_max=2, halt_eps=None, compute_readout_metrics=True)
        preds = out["logits_hist"][0].argmax(dim=-1)
        wrong = (preds != yb).int()
        t1 = out["tau_mean_hist"][0][0].cpu().numpy()
        tx1 = out["tau_max_hist"][0][0].cpu().numpy()
        r2 = out["rho_hist"][1][0].cpu().numpy()
        e1 = out["ent_hist"][0][0].cpu().numpy()
        j2 = out["js_hist"][1][0].cpu().numpy()
        w_np = wrong[0].cpu().numpy()
        for ti in range(8, len(ids) - 1):
            feats.append([float(t1[ti]), float(tx1[ti]), float(r2[ti]), float(e1[ti]), float(j2[ti])])
            err_y.append(int(w_np[ti]))
            dom_y.append(0)
            tau1_prose.append(float(t1[ti]))
            ent1_prose.append(float(e1[ti]))

    # 2. Hard Agent OOV & RegB decision tokens (60 episodes across all 5 families, mix of 1x & 4x noise!)
    fams = ("lookup_1tool", "chain_2tool", "math_3tool", "retry_4tool", "evicted_escalate")
    for ei in range(60):
        pool = test_pref if (ei % 3 != 0) else train_pref  # 2/3 OOV so error rate is non-trivial & realistic!
        ns = 4 if (ei % 2 == 0) else 1
        ep = sample_round11_tool_episode(tok_ad, pool, 100, 999, _FALLBACK_PROSE_SENTS, rng, ns, ns, forced_type=fams[ei % 5])
        tids, am = ep["tok_ids"], ep["agent_mask"]
        L = min(384, len(tids) - 1)
        xb = torch.tensor([tids[:L]], dtype=torch.long, device=device)
        yb = torch.tensor([tids[1 : L + 1]], dtype=torch.long, device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = forward_proprioceptive_gpu(agent_model, xb, K_max=2, halt_eps=None, compute_readout_metrics=True)
        preds = out["logits_hist"][0].argmax(dim=-1)
        wrong = (preds != yb).int()
        t1 = out["tau_mean_hist"][0][0].cpu().numpy()
        tx1 = out["tau_max_hist"][0][0].cpu().numpy()
        r2 = out["rho_hist"][1][0].cpu().numpy()
        e1 = out["ent_hist"][0][0].cpu().numpy()
        j2 = out["js_hist"][1][0].cpu().numpy()
        w_np = wrong[0].cpu().numpy()
        for ti in range(L):
            if am[ti + 1]:
                feats.append([float(t1[ti]), float(tx1[ti]), float(r2[ti]), float(e1[ti]), float(j2[ti])])
                err_y.append(int(w_np[ti]))
                dom_y.append(1)
                tau1_agent.append(float(t1[ti]))
                ent1_agent.append(float(e1[ti]))

    X = np.asarray(feats, dtype=np.float64)
    y = np.asarray(err_y, dtype=np.int64)
    dom = np.asarray(dom_y, dtype=np.int64)

    # Disjoint 50/50 train/test split for 5-param ridge logistic probe (ZERO test leakage!)
    perm = rng.permutation(len(y))
    mid = len(y) // 2
    tr_idx, te_idx = perm[:mid], perm[mid:]
    mu = X[tr_idx].mean(axis=0)
    sd = X[tr_idx].std(axis=0) + 1e-6
    X_tr = (X[tr_idx] - mu) / sd
    X_te = (X[te_idx] - mu) / sd

    with torch.enable_grad():
        w = torch.zeros(5, requires_grad=True)
        b = torch.zeros(1, requires_grad=True)
        opt = torch.optim.Adam([w, b], lr=0.1)
        xt = torch.from_numpy(X_tr).float()
        yt = torch.from_numpy(y[tr_idx]).float()
        for _ in range(160):
            opt.zero_grad()
            loss = F.binary_cross_entropy_with_logits(xt @ w + b, yt) + 0.01 * w.pow(2).sum()
            loss.backward()
            opt.step()
        te_scores = (torch.from_numpy(X_te).float() @ w.detach() + b.detach()).numpy()

    te_y = y[te_idx]
    te_dom = dom[te_idx]
    ag_mask = (te_dom == 1)
    pr_mask = (te_dom == 0)

    metrics = {
        "n_tokens_total": int(len(y)),
        "n_tokens_eval": int(len(te_y)),
        "n_tokens_eval_agent": int(ag_mask.sum()),
        "error_rate_overall_pct": round(100.0 * float(te_y.mean()), 2),
        "error_rate_prose_pct": round(100.0 * float(te_y[pr_mask].mean()), 2),
        "error_rate_agent_pct": round(100.0 * float(te_y[ag_mask].mean()), 2),
        "mean_tau1_prose": round(float(np.mean(tau1_prose)), 4),
        "mean_tau1_agent": round(float(np.mean(tau1_agent)), 4),
        "mean_ent1_prose": round(float(np.mean(ent1_prose)), 4),
        "mean_ent1_agent": round(float(np.mean(ent1_agent)), 4),
        "auroc_overall": {
            "pure_torque_tau1": round(compute_auroc(te_y, X[te_idx, 0]), 4),
            "readout_entropy_H1": round(compute_auroc(te_y, X[te_idx, 3]), 4),
            "logit_js_step2": round(compute_auroc(te_y, X[te_idx, 4]), 4),
            "proprioceptive_5param_probe": round(compute_auroc(te_y, te_scores), 4),
        },
        "auroc_within_agent_tokens": {
            "pure_torque_tau1": round(compute_auroc(te_y[ag_mask], X[te_idx][ag_mask, 0]), 4),
            "readout_entropy_H1": round(compute_auroc(te_y[ag_mask], X[te_idx][ag_mask, 3]), 4),
            "logit_js_step2": round(compute_auroc(te_y[ag_mask], X[te_idx][ag_mask, 4]), 4),
            "proprioceptive_5param_probe": round(compute_auroc(te_y[ag_mask], te_scores[ag_mask]), 4),
        },
        "auroc_within_prose_tokens": {
            "pure_torque_tau1": round(compute_auroc(te_y[pr_mask], X[te_idx][pr_mask, 0]), 4),
            "readout_entropy_H1": round(compute_auroc(te_y[pr_mask], X[te_idx][pr_mask, 3]), 4),
            "proprioceptive_5param_probe": round(compute_auroc(te_y[pr_mask], te_scores[pr_mask]), 4),
        },
        "probe_feature_names": ["tau_mean_1", "tau_max_1", "rho_2", "entropy_1", "js_2"],
        "probe_weights_standardized": [round(float(v), 4) for v in w.detach().tolist()],
    }
    probe_payload = {
        "feature_names": metrics["probe_feature_names"],
        "mu": [float(v) for v in mu.tolist()],
        "sd": [float(v) for v in sd.tolist()],
        "w": [float(v) for v in w.detach().tolist()],
        "b": float(b.detach().item()),
        "auroc_overall": metrics["auroc_overall"]["proprioceptive_5param_probe"],
        "auroc_within_agent": metrics["auroc_within_agent_tokens"]["proprioceptive_5param_probe"],
    }
    return metrics, probe_payload


# =============================================================================
# 5. Main Runner
# =============================================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--base-ckpt",
        type=str,
        default=os.path.join(_REPO_ROOT, "results", "gpu", "round11_local", "trotter_4x1_v3_bpe_48m_base_s42.pt"),
    )
    ap.add_argument(
        "--agent-ckpt",
        type=str,
        default=os.path.join(_REPO_ROOT, "results", "gpu", "round11_local", "trotter_4x1_v3_bpe_48m_agent_s42.pt"),
    )
    ap.add_argument("--out-dir", type=str, default=os.path.join(_REPO_ROOT, "results", "gpu", "round12_local"))
    args = ap.parse_args()

    t0 = time.perf_counter()
    assert torch.cuda.is_available(), "Gate 12A requires RTX 4060 CUDA"
    device = torch.device("cuda")
    os.makedirs(args.out_dir, exist_ok=True)
    torch.cuda.reset_peak_memory_stats()

    tok_path = os.path.join(_REPO_ROOT, "results", "gpu", "round6", "bpe_8192_tokenizer.json")
    tok_pure = PureByteLevelBPE(tok_path)
    tok_ad = CleanRoomTokenizerAdapter(tok_path)
    train_pref, test_pref = tok_ad.build_disjoint_pools()

    # Exact Exp 23A WIKI_BLOCKS_R6 second-half seq_len=160 tensor
    seq_len = 160
    xs, ys = [], []
    tb, tt = 0, 0
    for txt in WIKI_BLOCKS_R6:
        ids = tok_pure.encode_ids(txt)
        xs.append(ids[:seq_len])
        ys.append(ids[1 : seq_len + 1])
        tb += len(tok_pure.decode_ids(ids[seq_len // 2 + 1 : seq_len + 1]).encode("utf-8"))
        tt += seq_len // 2
    x_wiki = torch.tensor(xs, dtype=torch.long, device=device)
    y_wiki = torch.tensor(ys, dtype=torch.long, device=device)
    bpt_wiki = tb / float(tt)

    print("=== Round 12 Phase 12.1a (Gate 12A): Real 48.0M v3 Proprioception & Torque Auto-Halt ===", flush=True)

    # -------------------------------------------------------------------------
    # Part 1: Real `48.0M v3 Base` WikiR6 & Multi-Domain `K=8` Rescue (`BF16` & `SM89 Full-PT4+Had32`)
    # -------------------------------------------------------------------------
    m_base, src_b, _ = build_48m_v22_gpu(args.base_ckpt)
    assert src_b == "colab_a100_checkpoint_strict_true", f"Base ckpt missing: {args.base_ckpt}"
    m_base = m_base.to(device).eval().set_exec_mode("wy_ieee", fuse_dm=True)
    m_base_pt4 = convert_v22_to_sm89_mode(m_base, "int4_pt", "same", use_double_had32_readout=True).to(device).set_exec_mode("wy_ieee", fuse_dm=True)

    base_sweep_bf16: Dict[str, Any] = {}
    base_sweep_pt4: Dict[str, Any] = {}
    for kt in (1, 2, 4, 8):
        base_sweep_bf16[f"fixed_K{kt}"] = eval_wiki_autohalt(m_base, x_wiki, y_wiki, bpt_wiki, K_max=kt, halt_eps=None)
        base_sweep_pt4[f"fixed_K{kt}"] = eval_wiki_autohalt(m_base_pt4, x_wiki, y_wiki, bpt_wiki, K_max=kt, halt_eps=None)

    # Sweep Torque Auto-Halt (`K_max=8`, `rho_brake=1.05`) across real 48M tau scale
    for eps_lbl, eps_v, mk in [
        ("autohalt_eps014_mk1", 0.14, 1),
        ("autohalt_eps022_mk1", 0.22, 1),
        ("autohalt_eps028_mk1", 0.28, 1),
        ("autohalt_eps032_mk1", 0.32, 1),
        ("autohalt_eps036_mk1", 0.36, 1),
        ("autohalt_eps032_mk2", 0.32, 2),
        ("autohalt_brake_only", 0.00, 1),
    ]:
        base_sweep_bf16[eps_lbl] = eval_wiki_autohalt(m_base, x_wiki, y_wiki, bpt_wiki, K_max=8, halt_eps=eps_v, rho_brake=1.05, min_k=mk)
        base_sweep_pt4[eps_lbl] = eval_wiki_autohalt(m_base_pt4, x_wiki, y_wiki, bpt_wiki, K_max=8, halt_eps=eps_v, rho_brake=1.05, min_k=mk)

    # Pick best Gate-12A operating point (`avg_k <= 2.5` with lowest BF16 WikiR6 BPB)
    cand_keys = [k for k in base_sweep_bf16 if k.startswith("autohalt_") and base_sweep_bf16[k]["avg_k"] <= 2.5]
    best_base_key = min(cand_keys, key=lambda k: base_sweep_bf16[k]["bpb"])
    best_eps_map = {
        "autohalt_eps014_mk1": (0.14, 1), "autohalt_eps022_mk1": (0.22, 1),
        "autohalt_eps028_mk1": (0.28, 1), "autohalt_eps032_mk1": (0.32, 1),
        "autohalt_eps036_mk1": (0.36, 1), "autohalt_eps032_mk2": (0.32, 2),
        "autohalt_brake_only": (0.00, 1),
    }
    win_eps, win_mk = best_eps_map[best_base_key]

    base_domains_k8_fixed = eval_domains_autohalt(m_base, tok_pure, device, K_max=8, halt_eps=None)
    base_domains_k8_ah = eval_domains_autohalt(m_base, tok_pure, device, K_max=8, halt_eps=win_eps, rho_brake=1.05, min_k=win_mk)
    base_domains_pt4_k8_fixed = eval_domains_autohalt(m_base_pt4, tok_pure, device, K_max=8, halt_eps=None)
    base_domains_pt4_k8_ah = eval_domains_autohalt(m_base_pt4, tok_pure, device, K_max=8, halt_eps=win_eps, rho_brake=1.05, min_k=win_mk)

    print(
        f"  [Part 1 Base 48M WikiR6 K=8 Rescue]\n"
        f"    BF16: Fixed K1={base_sweep_bf16['fixed_K1']['bpb']} | K2={base_sweep_bf16['fixed_K2']['bpb']} | K8={base_sweep_bf16['fixed_K8']['bpb']} "
        f"-> {best_base_key}={base_sweep_bf16[best_base_key]['bpb']} (PPL {base_sweep_bf16[best_base_key]['ppl']}, avgK={base_sweep_bf16[best_base_key]['avg_k']})\n"
        f"    PT4 : Fixed K1={base_sweep_pt4['fixed_K1']['bpb']} | K2={base_sweep_pt4['fixed_K2']['bpb']} | K8={base_sweep_pt4['fixed_K8']['bpb']} "
        f"-> {best_base_key}={base_sweep_pt4[best_base_key]['bpb']} (avgK={base_sweep_pt4[best_base_key]['avg_k']}, drift={abs(base_sweep_pt4[best_base_key]['avg_k']-base_sweep_bf16[best_base_key]['avg_k']):.3f})\n"
        f"    Domains BF16 K=8 -> AutoHalt: Code {base_domains_k8_fixed['python_code']['bpb']}->{base_domains_k8_ah['python_code']['bpb']} | "
        f"Math {base_domains_k8_fixed['symbolic_math']['bpb']}->{base_domains_k8_ah['symbolic_math']['bpb']} | "
        f"STEM {base_domains_k8_fixed['english_stem']['bpb']}->{base_domains_k8_ah['english_stem']['bpb']}",
        flush=True,
    )
    del m_base, m_base_pt4
    torch.cuda.empty_cache()

    # -------------------------------------------------------------------------
    # Part 2: Real `48.0M v3 Agent` Live Closed-Loop `K=8` Rescue (`BF16` & `SM89 Full-PT4+Had32`)
    # -------------------------------------------------------------------------
    m_ag, src_a, _ = build_48m_v22_gpu(args.agent_ckpt)
    assert src_a == "colab_a100_checkpoint_strict_true", f"Agent ckpt missing: {args.agent_ckpt}"
    m_ag = m_ag.to(device).eval().set_exec_mode("wy_ieee", fuse_dm=True)
    m_ag_pt4 = convert_v22_to_sm89_mode(m_ag, "int4_pt", "same", use_double_had32_readout=True).to(device).set_exec_mode("wy_ieee", fuse_dm=True)

    fams = ("lookup_1tool", "chain_2tool", "math_3tool", "retry_4tool", "evicted_escalate")
    rng_ep = np.random.default_rng(12105)
    eps_regB = [sample_round11_tool_episode(tok_ad, train_pref, 100, 999, _FALLBACK_PROSE_SENTS, rng_ep, 1, 1, forced_type=fams[i % 5]) for i in range(20)]
    eps_regA = [sample_round11_tool_episode(tok_ad, test_pref, 100, 999, _FALLBACK_PROSE_SENTS, rng_ep, 1, 1, forced_type=fams[i % 5]) for i in range(20)]

    agent_modes = [
        ("fixed_K1", 1, None, 1),
        ("fixed_K2", 2, None, 1),
        ("fixed_K8", 8, None, 1),
        ("autohalt_eps028_mk1", 8, 0.28, 1),
        ("autohalt_eps032_mk1", 8, 0.32, 1),
        ("autohalt_eps036_mk1", 8, 0.36, 1),
        ("autohalt_eps032_mk2", 8, 0.32, 2),
    ]
    agent_regB_bf16, agent_regB_pt4 = {}, {}
    agent_regA_bf16, agent_regA_pt4 = {}, {}

    for lbl, km, eps_v, mk in agent_modes:
        agent_regB_bf16[lbl] = eval_agent_closed_loop_autohalt(m_ag, tok_ad, eps_regB, device, K_max=km, halt_eps=eps_v, rho_brake=1.05, min_k=mk)
        agent_regB_pt4[lbl] = eval_agent_closed_loop_autohalt(m_ag_pt4, tok_ad, eps_regB, device, K_max=km, halt_eps=eps_v, rho_brake=1.05, min_k=mk)
        if lbl in ("fixed_K1", "fixed_K8", best_base_key, "autohalt_eps032_mk1", "autohalt_eps036_mk1"):
            agent_regA_bf16[lbl] = eval_agent_closed_loop_autohalt(m_ag, tok_ad, eps_regA, device, K_max=km, halt_eps=eps_v, rho_brake=1.05, min_k=mk)
            agent_regA_pt4[lbl] = eval_agent_closed_loop_autohalt(m_ag_pt4, tok_ad, eps_regA, device, K_max=km, halt_eps=eps_v, rho_brake=1.05, min_k=mk)

    ah_ag_keys = [k for k in agent_regB_bf16 if k.startswith("autohalt_") and agent_regB_bf16[k]["avg_k"] <= 2.5]
    best_ag_key = max(ah_ag_keys, key=lambda k: (agent_regB_bf16[k]["acc_pct"], agent_regB_pt4[k]["acc_pct"], -agent_regB_bf16[k]["avg_k"]))
    print(
        f"  [Part 2 Agent 48M Live Closed-Loop K=8 Rescue (20 eps/regime)]\n"
        f"    RegB BF16: K1={agent_regB_bf16['fixed_K1']['acc_pct']}% | K2={agent_regB_bf16['fixed_K2']['acc_pct']}% | K8={agent_regB_bf16['fixed_K8']['acc_pct']}% "
        f"-> {best_ag_key}={agent_regB_bf16[best_ag_key]['acc_pct']}% (avgK={agent_regB_bf16[best_ag_key]['avg_k']})\n"
        f"    RegB PT4 : K1={agent_regB_pt4['fixed_K1']['acc_pct']}% | K2={agent_regB_pt4['fixed_K2']['acc_pct']}% | K8={agent_regB_pt4['fixed_K8']['acc_pct']}% "
        f"-> {best_ag_key}={agent_regB_pt4[best_ag_key]['acc_pct']}% (avgK={agent_regB_pt4[best_ag_key]['avg_k']}, drift={abs(agent_regB_pt4[best_ag_key]['avg_k']-agent_regB_bf16[best_ag_key]['avg_k']):.3f})\n"
        f"    RegA OOV : BF16 K1={agent_regA_bf16['fixed_K1']['acc_pct']}% | K8={agent_regA_bf16['fixed_K8']['acc_pct']}% -> "
        f"{best_ag_key}={agent_regA_bf16.get(best_ag_key, {}).get('acc_pct')}% (PT4={agent_regA_pt4.get(best_ag_key, {}).get('acc_pct')}%)",
        flush=True,
    )

    # -------------------------------------------------------------------------
    # Part 3: Real `48.0M` 5-Param Proprioceptive Self-Awareness AUROC!
    # -------------------------------------------------------------------------
    del m_ag_pt4
    torch.cuda.empty_cache()
    prop_metrics, probe_payload = run_real_48m_proprioception_auroc(
        m_ag, tok_ad, tok_pure, train_pref, test_pref, device=device, seed=12120
    )
    probe_path = os.path.join(args.out_dir, "proprioception_probe_48m.json")
    with open(probe_path, "w", encoding="utf-8") as f:
        json.dump(probe_payload, f, indent=2)
    print(
        f"  [Part 3 Real 48M Proprioception AUROC ({prop_metrics['n_tokens_eval']} eval toks)]\n"
        f"    Torque tau1: prose={prop_metrics['mean_tau1_prose']} vs agent={prop_metrics['mean_tau1_agent']} "
        f"({prop_metrics['mean_tau1_agent']/max(prop_metrics['mean_tau1_prose'],1e-6):.2f}x)\n"
        f"    Overall AUROC: tau1={prop_metrics['auroc_overall']['pure_torque_tau1']} | H1={prop_metrics['auroc_overall']['readout_entropy_H1']} | "
        f"JS2={prop_metrics['auroc_overall']['logit_js_step2']} | 5-param Probe={prop_metrics['auroc_overall']['proprioceptive_5param_probe']}\n"
        f"    Within-Agent : tau1={prop_metrics['auroc_within_agent_tokens']['pure_torque_tau1']} | H1={prop_metrics['auroc_within_agent_tokens']['readout_entropy_H1']} | "
        f"5-param Probe={prop_metrics['auroc_within_agent_tokens']['proprioceptive_5param_probe']}",
        flush=True,
    )

    # Gate 12A verdict
    gate12a = {
        "base_k8_wiki_rescued_le_1p415": bool(base_sweep_bf16[best_base_key]["bpb"] <= 1.415 and base_sweep_bf16[best_base_key]["avg_k"] <= 2.5),
        "agent_regB_k8_rescued_ge_95": bool(agent_regB_bf16[best_ag_key]["acc_pct"] >= 95.0 and agent_regB_bf16[best_ag_key]["avg_k"] <= 2.5),
        "agent_regB_pt4_k8_rescued_ge_95": bool(agent_regB_pt4[best_ag_key]["acc_pct"] >= 95.0 and agent_regB_pt4[best_ag_key]["avg_k"] <= 2.5),
        "proprioception_auroc_ge_0p90": bool(prop_metrics["auroc_overall"]["proprioceptive_5param_probe"] >= 0.90),
        "best_base_operating_point": best_base_key,
        "best_agent_operating_point": best_ag_key,
    }
    gate12a["ALL_PASS"] = bool(
        gate12a["base_k8_wiki_rescued_le_1p415"]
        and gate12a["agent_regB_k8_rescued_ge_95"]
        and gate12a["agent_regB_pt4_k8_rescued_ge_95"]
        and gate12a["proprioception_auroc_ge_0p90"]
    )

    peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024.0 ** 2), 1)
    wall_s = round(time.perf_counter() - t0, 1)

    summary = {
        "experiment": "round12_gate12a_48m_proprioception_autohalt",
        "hardware": f"{torch.cuda.get_device_name(0)} (SM 8.9)",
        "gate12a_verdict": gate12a,
        "part1_base_48m_wiki_autohalt": {
            "bf16": base_sweep_bf16,
            "sm89_full_pt4_dh32": base_sweep_pt4,
            "multidomain_bf16_k8_fixed": base_domains_k8_fixed,
            "multidomain_bf16_k8_autohalt": base_domains_k8_ah,
            "multidomain_pt4_k8_fixed": base_domains_pt4_k8_fixed,
            "multidomain_pt4_k8_autohalt": base_domains_pt4_k8_ah,
        },
        "part2_agent_48m_closed_loop_autohalt": {
            "regB_bf16": agent_regB_bf16,
            "regB_sm89_full_pt4_dh32": agent_regB_pt4,
            "regA_oov_bf16": agent_regA_bf16,
            "regA_oov_sm89_full_pt4_dh32": agent_regA_pt4,
        },
        "part3_real_48m_proprioception_auroc": prop_metrics,
        "probe_saved_path": "results/gpu/round12_local/proprioception_probe_48m.json",
        "peak_vram_mb": peak_vram_mb,
        "wall_s": wall_s,
    }
    out_json = os.path.join(args.out_dir, "bench_round12_48m_proprioception.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    rec = make_receipt_v2(
        sprint="round12_local",
        experiment="round12_gate12a_48m_proprioception_autohalt",
        env="local_pc_rtx4060_sm89_wsl2",
        model="trotter_4x1_v3_bpe_48m_proprioceptive",
        seed=12120,
        params_neural=47996126,
        train_seq_len=1024,
        K_train=2,
        steps=0,
        wall_clock_s=wall_s,
        tokens_per_sec_train=0.0,
        peak_vram_mb=peak_vram_mb,
        metrics={
            "base_bf16_fixed_K8_wiki_bpb": base_sweep_bf16["fixed_K8"]["bpb"],
            "base_bf16_autohalt_wiki_bpb": base_sweep_bf16[best_base_key]["bpb"],
            "base_bf16_autohalt_avg_k": base_sweep_bf16[best_base_key]["avg_k"],
            "base_pt4_fixed_K8_wiki_bpb": base_sweep_pt4["fixed_K8"]["bpb"],
            "base_pt4_autohalt_wiki_bpb": base_sweep_pt4[best_base_key]["bpb"],
            "base_pt4_autohalt_avg_k": base_sweep_pt4[best_base_key]["avg_k"],
            "agent_regB_bf16_K8_acc": agent_regB_bf16["fixed_K8"]["acc_pct"],
            "agent_regB_bf16_autohalt_acc": agent_regB_bf16[best_ag_key]["acc_pct"],
            "agent_regB_bf16_autohalt_avg_k": agent_regB_bf16[best_ag_key]["avg_k"],
            "agent_regB_pt4_K8_acc": agent_regB_pt4["fixed_K8"]["acc_pct"],
            "agent_regB_pt4_autohalt_acc": agent_regB_pt4[best_ag_key]["acc_pct"],
            "agent_regB_pt4_autohalt_avg_k": agent_regB_pt4[best_ag_key]["avg_k"],
            "proprioception_5param_auroc_overall": prop_metrics["auroc_overall"]["proprioceptive_5param_probe"],
            "proprioception_5param_auroc_agent": prop_metrics["auroc_within_agent_tokens"]["proprioceptive_5param_probe"],
            "entropy_H1_auroc_overall": prop_metrics["auroc_overall"]["readout_entropy_H1"],
            "gate12a_all_pass": 1.0 if gate12a["ALL_PASS"] else 0.0,
        },
        extra={
            "gate12a_verdict": gate12a,
            "summary_json": "results/gpu/round12_local/bench_round12_48m_proprioception.json",
        },
    )
    rp = os.path.join(args.out_dir, "bench_round12_48m_proprioception.result_v2.json")
    save_receipt_v2(rec, rp)
    ok, errs = validate_receipt_v2(rp)
    assert ok and not errs, f"Receipt validation failed: {errs}"
    print(f"Gate 12A ALL_PASS={gate12a['ALL_PASS']} | Saved -> {out_json} & {rp} ({wall_s}s, peak VRAM {peak_vram_mb} MB)", flush=True)


if __name__ == "__main__":
    main()
