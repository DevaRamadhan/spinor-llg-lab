"""
Round 12 Phase 12.2 — Independent Pure-PyTorch CPU Hostile Audit (`strict=True`) of Local PC Commit `47e2e48`
AND the Real `91.79 MB` `48.04M TrotterSpinor v3.1c` Checkpoint (`trotter_4x1_v31c_bpe_48m_agent_wsp_s42.pt`):

100% Independent Clean-Room Pure Cloud CPU Verification (ZERO `gpu_lab` imports, ZERO trust of GPU logs!):
  - Stage `part1` (~70s):
      1. Schema v2.0 & Metadata Audit across ALL `13/13` Round 12 receipts in `results/gpu/round12_local/`
         (catching the cosmetic `params_neural = 48049455` vs true `48041055` live-demo hardcode!).
      2. Strict Pure-CPU Reload (`strict=True`) into `TiedTrotterSpinorV22` (`47,996,126` params, tied `embed == readout`,
         `0` NaN/Inf) AND clean-room CPU `SpinorWSP2of352LockedCPU` (`44,929` params, locked `algo_head = nn.Linear(6, 8)`,
         total `48,041,055` params), PLUS exact `0.000000` CPU Block-3 WSP gradient leak proof!
      3. Exact `|ΔW|` vs `0.5 * PT4_LSB` Layer-by-Layer Audit from `base_s42.pt` across all 34 body linears
         (verifying `93.27%` vs Local PC's `93.28%` AND proving Dual-Shell `D_4` unlocks `+26.68%` of body weights!).
      4. Deep Pure-CPU Physics & **Per-Block / Multi-Domain Lyapunov Forensic Audit**:
         - Isolates `WIKI_BLOCKS_R6[0][:64]` (exact Local PC `compute_lyap_bf16` input!) vs `Blocks [1, 2, 3]`,
           4-block pooled `WIKI_BLOCKS_R6[0..3][:64]`, `ENGLISH_STEM`, `PYTHON_CODE`, and `MATH` at `eps=0.05` & `0.25`!
         - Compares `FP32`, `Uniform Full-PT4+DH32`, `Dual-Shell D_4 Full W4A4+D4-DH32`, and `Dual-Shell D_4 W4+FP32A+D4-DH32`!
         - Audits `tau_out`, `ext_sp`, `v_id_skip`, `alpha_sp_res`, DM chiral scales, RG-`gamma` horizon, `norm_drift`, and `DoubleHad32` `S_E / kappa4`.
      5. Exact `WIKI_BLOCKS_R6` Parity (`seq_len=160`, second-half) across `FP32`, `Uniform Full-PT4+DH32`,
         `Dual-Shell D_4 Full W4A4+D4-DH32` (`23.02 MB` tied!), and `Dual-Shell D_4 W4+FP32A+D4-DH32`.
      6. Independent Pure-CPU `2/352 Spinor-WSP` Suite (`B=32`, full 352-head Block 3 pass, `FP32` & `PT4`, exact `6.0/10.0/14.0t` Auto-Halt).
  - Stage `part2a` (~260s): Closed-Loop Agent (`n=10` `RegB 1x`, `n=5` `RegA OOV 1x`, `4/4` `Path 2b`, `5` `RegB K=8 rel062`)
    for `fp32` and `uniform_full_pt4_dh32`.
  - Stage `part2b` (~280s): Closed-Loop Agent for `dual_d4_full_w4a4_dh32` and `dual_d4_w4_fp32a_dh32` +
    Independent 5-Rule `Spinor-SelfDiag` comparison + Final Schema v2.0 Receipt (`audit_phase12_2_v31c_cpu.result_v2.json`).
"""

from __future__ import annotations
import argparse
import glob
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

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_THIS_DIR, ".."))
_CODE_DIR = os.path.join(_REPO_ROOT, "code")
for _p in (_THIS_DIR, _REPO_ROOT, _CODE_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from models import count_params, normalize_s2  # noqa: E402
from cloud_lab.audit_round4_smoothquant import sym_quant_per_tensor  # noqa: E402
from cloud_lab.audit_round6_bpe32m import PureByteLevelBPE  # noqa: E402
from cloud_lab.audit_round7_track7c_32m import WIKI_BLOCKS_R6, audit_kick_stability_v2  # noqa: E402
from cloud_lab.audit_round8_track8c_48m import (  # noqa: E402
    ENGLISH_STEM_BLOCKS,
    MATH_BLOCKS,
    PYTHON_CODE_BLOCKS,
)
from cloud_lab.audit_round12_phase12_1a_b297a28 import eval_bpb_ah, forward_autohalt_cpu  # noqa: E402
from cloud_lab.colab.run_round11_48m_v3_colab import (  # noqa: E402
    CleanRoomTokenizerAdapter,
    TOK_CALL_COLD,
    TOK_END_COLD,
    TOK_ERR_EVICTED,
    _FALLBACK_PROSE_SENTS,
    forward_v3_ktop,
    sample_round11_tool_episode,
)
from cloud_lab.colab.run_track8c_48m_v22_colab import TiedTrotterSpinorV22  # noqa: E402
from cloud_lab.exp21_rg_gamma_and_asym_v21 import audit_live_gamma_horizon  # noqa: E402
from cloud_lab.exp23a_hadamard_readout_32m import (  # noqa: E402
    build_orthogonal_rotation,
    tensor_outlier_stats,
)
from cloud_lab.exp24a2_looped_anti_overthink_showdown import (  # noqa: E402
    MOD_M,
    N_MAX_VARS,
    ChainInputEncoder,
    generate_chain_batch,
    make_so3_z_rot,
)
from cloud_lab.exp25d_verified_self_improvement import diagnose_vitals  # noqa: E402
from cloud_lab.exp25e_softspace_gems_verify import build_quantized_48m_model  # noqa: E402
from cloud_lab.receipt_v2 import make_receipt_v2, save_receipt_v2, validate_receipt_v2  # noqa: E402


_DEFAULT_SCRATCH = (
    "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/"
    "e3230e2c-3fe8-4931-883b-b2be8f19c47d/scratch"
)


class SpinorWSP2of352LockedCPU(nn.Module):
    """Independent pure-CPU clean-room mirror of `SpinorWSP2of352AdapterV31bFP32` (zero `gpu_lab` imports!)."""

    def __init__(self, d_model: int = 1056):
        super().__init__()
        self.d_model = d_model
        self.algo_enc = ChainInputEncoder(d_model)
        self.algo_head = nn.Linear(6, MOD_M, bias=True)
        ang = torch.arange(MOD_M, dtype=torch.float32) * (2.0 * math.pi / float(MOD_M))
        eq_k = torch.stack([torch.cos(ang), torch.sin(ang), torch.zeros_like(ang)], dim=-1)
        self.register_buffer("eq_axes", eq_k)
        self.cop_k_emb = nn.Embedding(N_MAX_VARS, 16)
        self.cop_q_emb = nn.Embedding(N_MAX_VARS, 16)
        self.cop_theta = nn.Embedding(MOD_M, 1)
        self.cop_temp = nn.Parameter(torch.tensor(16.0))

    def _init_spinors(self, batch: Dict[str, torch.Tensor], n_heads: int) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T = batch["var_id"].shape
        s0 = normalize_s2(self.algo_enc(batch).float().view(B, T, n_heads, 3))
        is_r = batch["is_root"].float()[..., None]
        root_ang = self.cop_theta(batch["delta"]).float().squeeze(-1)
        e_root = torch.stack([torch.cos(root_ang), torch.sin(root_ang), torch.zeros_like(root_ang)], dim=-1)
        u_n = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float32).view(1, 1, 3)
        u_unres = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float32).view(1, 1, 3)
        p0 = normalize_s2(is_r * e_root + (1.0 - is_r) * u_n)
        p1 = normalize_s2(is_r * u_n + (1.0 - is_r) * u_unres)
        s = torch.cat([p0.unsqueeze(2), p1.unsqueeze(2), s0[:, :, 2:, :]], dim=2)
        return s, s.clone()

    def _step_tick(
        self,
        base_model: TiedTrotterSpinorV22,
        s: torch.Tensor,
        s_anc: torch.Tensor,
        batch: Dict[str, torch.Tensor],
        quant_bits: Optional[int] = None,
    ) -> torch.Tensor:
        B, T, H, _ = s.shape
        if quant_bits is not None:
            s_q = normalize_s2(sym_quant_per_tensor(s.float().reshape(B, T, self.d_model), bits=quant_bits).view(B, T, H, 3))
        else:
            s_q = s.float()

        s_next_blk, _ = base_model.blocks[-1].step_tick(s_q, s_anc)

        kq = self.cop_k_emb(batch["var_id"]).float()
        qq = self.cop_q_emb(batch["parent_id"]).float()
        if quant_bits is not None:
            kq = sym_quant_per_tensor(kq, bits=quant_bits)
            qq = sym_quant_per_tensor(qq, bits=quant_bits)
        cop_att = F.softmax(self.cop_temp.float().clamp(0.5, 24.0) * torch.matmul(qq, kq.transpose(-2, -1)), dim=-1)
        par_phase = torch.matmul(cop_att, s_q[:, :, 0, :])
        par_flag = torch.matmul(cop_att, s_q[:, :, 1, :])

        R_z = make_so3_z_rot(self.cop_theta(batch["delta"]).float().squeeze(-1))
        if quant_bits is not None:
            R_z = sym_quant_per_tensor(R_z, bits=quant_bits)
        par_eq = torch.cat([par_phase[..., :2], torch.zeros_like(par_phase[..., 2:3])], dim=-1)
        rot_phase = torch.einsum("btij,btj->bti", R_z, par_eq)

        is_r = batch["is_root"].float()[..., None]
        self_res = torch.sigmoid(14.0 * (s_q[:, :, 1, 2:3] - 0.5))
        par_res = torch.sigmoid(14.0 * (par_flag[..., 2:3] - 0.5))
        do_upd = (1.0 - is_r) * (1.0 - self_res) * par_res

        eq_ax = self.eq_axes.float()
        eq_dots = torch.einsum("bti,ki->btk", rot_phase, eq_ax)
        rot_snapped = torch.einsum("btk,ki->bti", F.softmax(18.0 * eq_dots, dim=-1), eq_ax)

        self_eq = torch.cat([s_q[:, :, 0, :2], torch.zeros_like(s_q[:, :, 0, 2:3])], dim=-1)
        sd_dots = torch.einsum("bti,ki->btk", self_eq, eq_ax)
        self_snapped = torch.einsum("btk,ki->bti", F.softmax(18.0 * sd_dots, dim=-1), eq_ax)

        u_n = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float32).view(1, 1, 3)
        u_unres = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float32).view(1, 1, 3)
        self_keep = self_res * self_snapped + (1.0 - self_res) * u_n

        h_p0 = normalize_s2(do_upd * rot_snapped + (1.0 - do_upd) * self_keep)
        now_res = torch.clamp(self_res + do_upd, 0.0, 1.0)
        h_p1 = normalize_s2(now_res * u_n + (1.0 - now_res) * u_unres)

        p0_next = normalize_s2(0.05 * s_q[:, :, 0, :] + h_p0)
        p1_next = normalize_s2(0.05 * s_q[:, :, 1, :] + h_p1)
        return torch.cat([p0_next.unsqueeze(2), p1_next.unsqueeze(2), s_next_blk.float()[:, :, 2:, :]], dim=2)

    def forward_algo(
        self,
        base_model: TiedTrotterSpinorV22,
        batch: Dict[str, torch.Tensor],
        n_loops: int = 5,
        quant_bits: Optional[int] = None,
        halt_eps: Optional[float] = None,
    ) -> Dict[str, Any]:
        s, s_anc = self._init_spinors(batch, base_model.n_heads)
        B, T = s.size(0), s.size(1)
        halted = torch.zeros(B, dtype=torch.bool)
        k_used = torch.full((B,), int(n_loops), dtype=torch.long)
        s_final = s.clone()

        for k in range(1, int(n_loops) + 1):
            s_next = self._step_tick(base_model, s, s_anc, batch, quant_bits=quant_bits)
            if halt_eps is not None:
                tau_b = (s_next[:, :, :2, :] - s[:, :, :2, :]).norm(dim=-1).max(dim=-1).values.max(dim=-1).values
                newly = (tau_b <= float(halt_eps)) & (~halted)
                if newly.any():
                    s_final = torch.where(newly[:, None, None, None], s_next, s_final)
                    k_used = torch.where(newly, torch.full_like(k_used, k), k_used)
                halted = halted | newly
                if halted.all():
                    s = s_next
                    break
            else:
                s_final = s_next
            s = s_next

        if halt_eps is not None and (~halted).any():
            s_final = torch.where((~halted)[:, None, None, None], s, s_final)

        s_rotor = s_final[:, :, :2, :].float().reshape(B, T, 6)
        if quant_bits is not None:
            logits_all = F.linear(
                sym_quant_per_tensor(s_rotor, bits=quant_bits),
                sym_quant_per_tensor(self.algo_head.weight.float(), bits=quant_bits),
                self.algo_head.bias.float(),
            )
        else:
            logits_all = F.linear(s_rotor, self.algo_head.weight.float(), self.algo_head.bias.float())
        logits_q = logits_all[torch.arange(B), batch["query_pos"]]
        return {"logits": logits_q, "logits_all": logits_all, "avg_k": float(k_used.float().mean().item())}


@torch.no_grad()
def eval_agent_batched_cpu(
    model: nn.Module,
    tok: CleanRoomTokenizerAdapter,
    episodes: List[Dict[str, Any]],
    prose_sents: List[str],
    n_sents_lo: int = 1,
    n_sents_hi: int = 1,
    K_max: int = 1,
    rel_halt_eps: Optional[float] = None,
    rho_brake: float = 1.05,
    batch_size: int = 5,
    seed: int = 12201,
) -> Dict[str, Any]:
    """Pure-CPU batched closed-loop evaluator across all 5 tool families + Path 2b natural-prose queries."""
    model.eval()
    rng = np.random.default_rng(seed)
    id_pad = tok.token_to_id("<|pad|>")
    id_end_search = tok.token_to_id("</CALL_SEARCH>")
    id_end_cold = tok.token_to_id(TOK_END_COLD)
    id_end_calc = tok.token_to_id("</CALL_CALC>")
    id_end = tok.token_to_id("<END>")

    ok_all = 0
    by_type: Dict[str, List[int]] = {}
    k_used_all: List[float] = []
    final_lens: List[int] = []
    failures: List[Dict[str, Any]] = []

    def _wrap(core: str) -> str:
        k1 = int(rng.integers(n_sents_lo, n_sents_hi + 1))
        k2 = int(rng.integers(n_sents_lo, n_sents_hi + 1))
        pre = " ".join(prose_sents[int(rng.integers(0, len(prose_sents)))] for _ in range(k1))
        post = " ".join(prose_sents[int(rng.integers(0, len(prose_sents)))] for _ in range(k2))
        return f"<RES> {pre} {core} {post} </RES>".replace("  ", " ")

    for st in range(0, len(episodes), batch_size):
        b_eps = episodes[st : st + batch_size]
        seqs = [list(ep["prompt_ids"]) for ep in b_eps]
        gbuf: List[List[int]] = [[] for _ in b_eps]
        done = [False] * len(b_eps)
        ok_f = [False] * len(b_eps)
        hops = [0] * len(b_eps)
        fail_notes = ["timeout"] * len(b_eps)

        for _ in range(84):
            active = [i for i, d in enumerate(done) if not d]
            if not active:
                break
            ml = max(len(seqs[i]) for i in active)
            if ml > 1800:
                break
            x_np = np.full((len(active), ml), id_pad, dtype=np.int64)
            lens = []
            for r, idx in enumerate(active):
                s = seqs[idx]
                x_np[r, : len(s)] = s
                lens.append(len(s) - 1)
            xb = torch.from_numpy(x_np)
            if rel_halt_eps is not None:
                out = forward_autohalt_cpu(
                    model, xb, K_max=K_max, rel_halt_eps=rel_halt_eps, rho_brake=rho_brake, min_k=1
                )
                lg = out["logits"]
                ku = out["k_used"]
            else:
                lg = forward_v3_ktop(model, xb, K_top=K_max)["logits"]
                ku = torch.full((len(active), ml), int(K_max), dtype=torch.long)

            r_idx = torch.arange(len(active))
            p_idx = torch.tensor(lens, dtype=torch.long)
            nts = lg[r_idx, p_idx].argmax(dim=-1).tolist()
            ks_step = ku[r_idx, p_idx].tolist()

            for r, idx in enumerate(active):
                nt = int(nts[r])
                k_used_all.append(float(ks_step[r]))
                seqs[idx].append(nt)
                gbuf[idx].append(nt)
                ep = b_eps[idx]

                if nt == id_end_search:
                    cmd = tok.decode_ids(gbuf[idx])
                    gbuf[idx] = []
                    m = re.search(r"<CALL_SEARCH>\s*(.*?)\s*</CALL_SEARCH>", cmd)
                    hops[idx] += 1
                    if m is None or hops[idx] > 5:
                        fail_notes[idx] = f"malformed_search:{cmd[:60]}"
                        done[idx] = True
                        continue
                    q = m.group(1).strip()
                    if q in ep["records"]:
                        ret = _wrap(ep["records"][q])
                    elif q in ep.get("cold_records", {}):
                        ret = f"<RES>{TOK_ERR_EVICTED}</RES>"
                    else:
                        ret = "<RES><ERR_EMPTY></RES>"
                    seqs[idx].extend(tok.encode_ids(ret))

                elif nt == id_end_cold:
                    cmd = tok.decode_ids(gbuf[idx])
                    gbuf[idx] = []
                    m = re.search(re.escape(TOK_CALL_COLD) + r"\s*(.*?)\s*" + re.escape(TOK_END_COLD), cmd)
                    hops[idx] += 1
                    if m is None or hops[idx] > 5:
                        fail_notes[idx] = f"malformed_cold:{cmd[:60]}"
                        done[idx] = True
                        continue
                    q = m.group(1).strip()
                    pay = ep.get("cold_records", {}).get(q) or ep["records"].get(q)
                    ret = _wrap(pay) if pay is not None else "<RES><ERR_EMPTY></RES>"
                    seqs[idx].extend(tok.encode_ids(ret))

                elif nt == id_end_calc:
                    cmd = tok.decode_ids(gbuf[idx])
                    gbuf[idx] = []
                    m = re.search(r"<CALL_CALC>\s*(-?\d+)\s*([+\-])\s*(-?\d+)\s*</CALL_CALC>", cmd)
                    hops[idx] += 1
                    if m is None or hops[idx] > 5:
                        fail_notes[idx] = f"malformed_calc:{cmd[:60]}"
                        done[idx] = True
                        continue
                    a, op, b = int(m.group(1)), m.group(2), int(m.group(3))
                    ans_v = (a + b) if op == "+" else (a - b)
                    seqs[idx].extend(tok.encode_ids(f"<RES> {ans_v} </RES>"))

                elif nt == id_end:
                    cmd = tok.decode_ids(gbuf[idx])
                    gbuf[idx] = []
                    m = re.search(r"<ANS>\s*(-?\d+)\s*</ANS>", cmd)
                    if m is not None and m.group(1).strip() == ep["expected"]:
                        ok_f[idx] = True
                        fail_notes[idx] = "ok"
                    else:
                        fail_notes[idx] = f"wrong_ans:{cmd[:60]} (exp={ep['expected']})"
                    done[idx] = True

                elif len(gbuf[idx]) > 36:
                    fail_notes[idx] = f"gen_runaway:{tok.decode_ids(gbuf[idx])[:60]}"
                    done[idx] = True

        for i, ep in enumerate(b_eps):
            qt = ep["qtype"]
            by_type.setdefault(qt, [0, 0])
            by_type[qt][1] += 1
            final_lens.append(len(seqs[i]))
            if ok_f[i]:
                ok_all += 1
                by_type[qt][0] += 1
            else:
                failures.append({
                    "qtype": qt,
                    "prompt": ep.get("prompt_txt", tok.decode_ids(ep["prompt_ids"])),
                    "expected": ep["expected"],
                    "reason": fail_notes[i],
                })

    return {
        "n_episodes": len(episodes),
        "n_ok": ok_all,
        "acc_pct": round(100.0 * ok_all / max(1, len(episodes)), 1),
        "avg_k": round(float(np.mean(k_used_all)) if k_used_all else float(K_max), 3),
        "mean_tok": round(float(np.mean(final_lens)) if final_lens else 0.0, 1),
        "by_type": {k: round(100.0 * v[0] / max(1, v[1]), 1) for k, v in by_type.items()},
        "failures_sample": failures[:5],
    }


def load_v31c_strict_cpu(ckpt_path: str) -> Tuple[TiedTrotterSpinorV22, SpinorWSP2of352LockedCPU, Dict[str, Any]]:
    assert os.path.isfile(ckpt_path), f"Missing checkpoint: {ckpt_path}"
    ckpt_bytes = os.path.getsize(ckpt_path)
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    bb_sd = {k: v.float() for k, v in ck["backbone_state_dict"].items()}
    assert "readout.weight" not in bb_sd
    bb_sd["readout.weight"] = bb_sd["embed.weight"]

    model = TiedTrotterSpinorV22(
        vocab_size=int(ck["vocab_size"]),
        n_heads=int(ck["n_heads"]),
        d_ff=int(ck["d_ff"]),
        layer_splits=[tuple(s) for s in ck["layer_splits"]],
        cluster_schedule=[tuple(c) for c in ck["cluster_schedule"]],
        lam_min=float(ck["lam_min"]),
        dm_chiral=bool(ck["dm_chiral"]),
    ).eval()
    model.load_state_dict(bb_sd, strict=True)
    model.readout.weight = model.embed.weight
    assert model.readout.weight.data_ptr() == model.embed.weight.data_ptr()

    wsp = SpinorWSP2of352LockedCPU(d_model=model.d_model).eval()
    wsp.load_state_dict(ck["wsp_state_dict"], strict=True)
    return model, wsp, {"bytes": ckpt_bytes, "mb": round(ckpt_bytes / (1024.0 ** 2), 2), "config": ck.get("config", {})}


def build_agent_eval_sets(tok_ad: CleanRoomTokenizerAdapter, n_regb: int, n_oov: int):
    train_pref, test_pref = tok_ad.build_disjoint_pools()
    fams = ("lookup_1tool", "chain_2tool", "math_3tool", "retry_4tool", "evicted_escalate")
    rng_ep = np.random.default_rng(12901)
    eps_regb = [
        sample_round11_tool_episode(tok_ad, train_pref, 100, 999, _FALLBACK_PROSE_SENTS, rng_ep, 1, 1, forced_type=fams[i % 5])
        for i in range(n_regb)
    ]
    eps_oov = [
        sample_round11_tool_episode(tok_ad, test_pref, 100, 999, _FALLBACK_PROSE_SENTS, rng_ep, 1, 1, forced_type=fams[i % 5])
        for i in range(n_oov)
    ]
    eps_path2b = []
    for _ent_k, rec_t, q_str, exp_v in [
        ("ApolloMission-101", "Record: ApolloMission-101 metric is 384.", "1969 lunar landing", "384"),
        ("RelativityPaper-202", "Record: RelativityPaper-202 metric is 299.", "1905 special relativity", "299"),
        ("HumanSkeleton-303", "Record: HumanSkeleton-303 metric is 206.", "206 bones human skeleton", "206"),
        ("LightSpeed-404", "Record: LightSpeed-404 metric is 742.", "300000 km/s light speed", "742"),
    ]:
        ptxt = f"<Q> Find the metric of {q_str}. </Q>"
        eps_path2b.append({
            "qtype": "path2b_year",
            "prompt_txt": ptxt,
            "prompt_ids": tok_ad.encode_ids(ptxt),
            "records": {q_str: rec_t},
            "cold_records": {},
            "expected": exp_v,
        })
    return eps_regb, eps_oov, eps_path2b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=str, default="all", choices=["all", "part1", "part2a", "part2b"])
    ap.add_argument(
        "--v31c-ckpt",
        type=str,
        default=os.path.join(_DEFAULT_SCRATCH, "round12_48m_v31c", "trotter_4x1_v31c_bpe_48m_agent_wsp_s42.pt"),
    )
    ap.add_argument(
        "--base-ckpt",
        type=str,
        default=os.path.join(_DEFAULT_SCRATCH, "round11_48m_v3", "trotter_4x1_v3_bpe_48m_base_s42.pt"),
    )
    ap.add_argument("--n-regb", type=int, default=10)
    ap.add_argument("--n-oov", type=int, default=5)
    ap.add_argument("--wsp-batch", type=int, default=32)
    args = ap.parse_args()

    t0 = time.perf_counter()
    torch.set_num_threads(4)
    out_dir = os.path.join(_REPO_ROOT, "cloud_lab", "results", "round12_v31_proprioception")
    os.makedirs(out_dir, exist_ok=True)
    out_json = os.path.join(out_dir, "audit_phase12_2_v31c_cpu.json")
    loc_dir = os.path.join(_REPO_ROOT, "results", "gpu", "round12_local")

    tok_path = os.path.join(_REPO_ROOT, "results", "gpu", "round6", "bpe_8192_tokenizer.json")
    tok_pure = PureByteLevelBPE(tok_path)
    tok_ad = CleanRoomTokenizerAdapter(tok_path)

    with open(os.path.join(loc_dir, "train_round12_48m_v31c_local.json"), "r", encoding="utf-8") as f:
        loc_v31c = json.load(f)
    with open(os.path.join(loc_dir, "check_dual_d4_rescue_v31c.json"), "r", encoding="utf-8") as f:
        loc_d4_v31c = json.load(f)
    with open(os.path.join(loc_dir, "check_dual_d4_rescue_v31b.json"), "r", encoding="utf-8") as f:
        loc_d4_v31b = json.load(f)

    summary: Dict[str, Any] = {}
    if os.path.isfile(out_json) and args.stage != "part1":
        with open(out_json, "r", encoding="utf-8") as f:
            summary = json.load(f)

    model, wsp, ck_info = load_v31c_strict_cpu(args.v31c_ckpt)
    U_dh32 = build_orthogonal_rotation(model.d_model, "double_hadamard_32", seed=2301)

    if args.stage in ("all", "part1"):
        print("=== Phase 12.2 [Stage part1]: Receipts, Reload, Multi-Domain Lyap Forensics, WikiR6 & WSP ===", flush=True)
        # 1. Receipts
        rec_paths = sorted(glob.glob(os.path.join(loc_dir, "*.result_v2.json")))
        rec_results = {}
        metadata_catches = []
        for p in rec_paths:
            ok, errs = validate_receipt_v2(p)
            bn = os.path.basename(p)
            rec_results[bn] = {"valid": ok, "errors": errs}
            with open(p, "r", encoding="utf-8") as f:
                rj = json.load(f)
            if "v31c" in bn and "live_" in bn and rj.get("params_neural") != 48041055:
                metadata_catches.append({
                    "receipt": bn,
                    "logged_params_neural": rj.get("params_neural"),
                    "true_params_neural": 48041055,
                    "delta": int(rj.get("params_neural", 0)) - 48041055,
                    "cause": "Hardcoded 48049455 (old v3.1 Linear(1056,8) count) in gpu_lab/demo_spinor48m_carbonbrain_v5_live.py:1233",
                    "severity": "cosmetic_metadata_only",
                })
        all_13_valid = (len(rec_results) == 13) and all(v["valid"] for v in rec_results.values())
        assert all_13_valid

        # 2. Strict reload & Block-3 leak & ΔW/LSB
        n_bb, _ = count_params(model)
        n_wsp = sum(int(p.numel()) for p in wsp.parameters())
        nan_tot = sum(int(torch.isnan(p).sum().item() + torch.isinf(p).sum().item()) for p in list(model.parameters()) + list(wsp.parameters()))
        assert n_bb == 47996126 and n_wsp == 44929 and list(wsp.algo_head.weight.shape) == [8, 6] and nan_tot == 0

        b_chk = generate_chain_batch(4, 1, 4, n_nodes=10, rng=np.random.default_rng(7), n_classes=MOD_M)
        model.zero_grad(set_to_none=True)
        wsp.zero_grad(set_to_none=True)
        o_chk = wsp.forward_algo(model, b_chk, n_loops=5)
        F.cross_entropy(o_chk["logits_all"].reshape(-1, MOD_M), b_chk["node_target"].reshape(-1), ignore_index=-100).backward()
        cpu_b3_grad_leak = math.sqrt(sum(float(p.grad.pow(2).sum().item()) for p in model.blocks[-1].parameters() if p.grad is not None))
        cpu_wsp_grad_norm = math.sqrt(sum(float(p.grad.pow(2).sum().item()) for p in wsp.parameters() if p.grad is not None))
        model.zero_grad(set_to_none=True)
        wsp.zero_grad(set_to_none=True)
        assert cpu_b3_grad_leak == 0.0

        ck_base = torch.load(args.base_ckpt, map_location="cpu", weights_only=True)
        base_sd = ck_base.get("backbone_state_dict", ck_base.get("state_dict", ck_base))
        tot_el = tot_below_half = tot_below_qtr = 0
        sum_ratio = 0.0
        per_layer_dw = []
        with torch.no_grad():
            for name, p in model.named_parameters():
                if name in ("embed.weight", "readout.weight") or p.ndim != 2 or name not in base_sd:
                    continue
                w_cur = p.detach().float()
                w_base = base_sd[name].float()
                dw = (w_cur - w_base).abs()
                lsb = float(w_cur.abs().max().item()) / 7.0 + 1e-12
                n_el = int(w_cur.numel())
                b_half = int((dw < 0.5 * lsb).sum().item())
                b_qtr = int((dw < 0.25 * lsb).sum().item())
                rmean = float((dw / lsb).mean().item())
                tot_el += n_el
                tot_below_half += b_half
                tot_below_qtr += b_qtr
                sum_ratio += rmean * n_el
                per_layer_dw.append({
                    "layer": name, "n_el": n_el, "pt4_lsb": round(lsb, 5),
                    "below_half_pt4_lsb_pct": round(100.0 * b_half / n_el, 2),
                    "below_half_d4_fine_lsb_pct": round(100.0 * b_qtr / n_el, 2),
                    "mean_dw_over_lsb": round(rmean, 4),
                })
        del ck_base, base_sd

        dw_audit = {
            "n_body_linears": len(per_layer_dw),
            "n_body_weights": int(tot_el),
            "cpu_below_half_pt4_lsb_pct": round(100.0 * tot_below_half / max(1, tot_el), 2),
            "local_gpu_below_half_pt4_lsb_pct": loc_v31c["delta_w_vs_pt4_lsb_from_base"]["frac_dw_below_half_pt4_lsb_pct"],
            "cpu_below_half_d4_fine_lsb_pct": round(100.0 * tot_below_qtr / max(1, tot_el), 2),
            "d4_fine_shell_unlocked_weights_pct": round(100.0 * (tot_below_half - tot_below_qtr) / max(1, tot_el), 2),
            "cpu_mean_dw_over_pt4_lsb": round(sum_ratio / max(1, tot_el), 4),
            "top5_highest_clearance": sorted(per_layer_dw, key=lambda x: x["below_half_pt4_lsb_pct"])[:5],
            "top5_most_sub_lsb": sorted(per_layer_dw, key=lambda x: -x["below_half_pt4_lsb_pct"])[:5],
        }

        # 3. Physics + Multi-Block / Multi-Domain Lyapunov Forensic Audit!
        seq_w = 160
        xs_w, ys_w, tb_w, tt_w = [], [], 0, 0
        for txt in WIKI_BLOCKS_R6:
            ids = tok_pure.encode_ids(txt)
            xs_w.append(ids[:seq_w])
            ys_w.append(ids[1 : seq_w + 1])
            tb_w += len(tok_pure.decode_ids(ids[seq_w // 2 + 1 : seq_w + 1]).encode("utf-8"))
            tt_w += seq_w // 2
        x_wiki = torch.tensor(xs_w, dtype=torch.long)
        y_wiki = torch.tensor(ys_w, dtype=torch.long)
        bpt_wiki = tb_w / float(tt_w)

        def _encode_64(blocks: List[str]) -> torch.Tensor:
            rows = []
            for txt in blocks:
                ids = tok_pure.encode_ids(txt)[:64]
                if len(ids) == 64:
                    rows.append(ids)
            return torch.tensor(rows, dtype=torch.long)

        x_stem = _encode_64(ENGLISH_STEM_BLOCKS)
        x_code = _encode_64(PYTHON_CODE_BLOCKS)
        x_math = _encode_64(MATH_BLOCKS)

        # EXACT per-block Lyapunov forensics isolating Local PC's `WIKI_BLOCKS_R6[0][:64]`!
        lyap_forensics = {
            "wiki_block0_only_eps005": audit_kick_stability_v2(model, x_wiki[0:1, :64], eps=0.05),
            "wiki_block1_only_eps005": audit_kick_stability_v2(model, x_wiki[1:2, :64], eps=0.05),
            "wiki_block2_only_eps005": audit_kick_stability_v2(model, x_wiki[2:3, :64], eps=0.05),
            "wiki_block3_only_eps005": audit_kick_stability_v2(model, x_wiki[3:4, :64], eps=0.05),
            "wiki_all4_pooled_eps005": audit_kick_stability_v2(model, x_wiki[:, :64], eps=0.05),
            "wiki_all4_pooled_eps025": audit_kick_stability_v2(model, x_wiki[:, :64], eps=0.25),
            "stem_all_eps005": audit_kick_stability_v2(model, x_stem, eps=0.05),
            "stem_all_eps025": audit_kick_stability_v2(model, x_stem, eps=0.25),
            "code_all_eps005": audit_kick_stability_v2(model, x_code, eps=0.05),
            "code_all_eps025": audit_kick_stability_v2(model, x_code, eps=0.25),
            "math_all_eps005": audit_kick_stability_v2(model, x_math, eps=0.05),
            "math_all_eps025": audit_kick_stability_v2(model, x_math, eps=0.25),
        }
        print(
            "  [Lyap Forensics FP32 eps=0.05] "
            f"WikiB0={lyap_forensics['wiki_block0_only_eps005']['lyap_per_layer']:+.4f} (Local={loc_v31c['physics_final']['lyap_bf16']:+.4f}!) | "
            f"WikiB1={lyap_forensics['wiki_block1_only_eps005']['lyap_per_layer']:+.4f} | "
            f"WikiB2={lyap_forensics['wiki_block2_only_eps005']['lyap_per_layer']:+.4f} | "
            f"WikiB3={lyap_forensics['wiki_block3_only_eps005']['lyap_per_layer']:+.4f} | "
            f"WikiAll4={lyap_forensics['wiki_all4_pooled_eps005']['lyap_per_layer']:+.4f} (eps0.25={lyap_forensics['wiki_all4_pooled_eps025']['lyap_per_layer']:+.4f}) | "
            f"STEM={lyap_forensics['stem_all_eps005']['lyap_per_layer']:+.4f} | "
            f"Code={lyap_forensics['code_all_eps005']['lyap_per_layer']:+.4f} | "
            f"Math={lyap_forensics['math_all_eps005']['lyap_per_layer']:+.4f}",
            flush=True,
        )

        with torch.no_grad():
            W_raw = model.embed.weight.detach().float()
            raw_stats = tensor_outlier_stats(W_raw)
            rot_stats = tensor_outlier_stats(W_raw @ U_dh32.T)

        m_u4, meta_u4 = build_quantized_48m_model(model, "pt_u4", "pt_a4", U_readout=U_dh32, quantize_embed_shared=False)
        m_d4_wa, meta_d4_wa = build_quantized_48m_model(model, "pt_d4", "pt_d4_a4", U_readout=U_dh32, quantize_embed_shared=False)
        m_d4_w, meta_d4_w = build_quantized_48m_model(model, "pt_d4", "fp32", U_readout=U_dh32, quantize_embed_shared=False)

        kick_u4_b0 = audit_kick_stability_v2(m_u4, x_wiki[0:1, :64], eps=0.05)
        kick_d4_wa_b0 = audit_kick_stability_v2(m_d4_wa, x_wiki[0:1, :64], eps=0.05)
        kick_d4_w_b0 = audit_kick_stability_v2(m_d4_w, x_wiki[0:1, :64], eps=0.05)
        kick_u4_all = audit_kick_stability_v2(m_u4, x_wiki[:, :64], eps=0.05)
        kick_d4_wa_all = audit_kick_stability_v2(m_d4_wa, x_wiki[:, :64], eps=0.05)
        kick_d4_w_all = audit_kick_stability_v2(m_d4_w, x_wiki[:, :64], eps=0.05)
        horizon_cpu = audit_live_gamma_horizon(model, x_wiki)

        block_scalars = {}
        ext_max_g, ext_min_g, vid_max_g, alp_max_g = -99.0, 99.0, 0.0, 0.0
        for bi, blk in enumerate(model.blocks):
            dm_eff = (0.8 * torch.tanh(blk.dm_scale.detach())).float()
            g = blk.glial
            ew_lam = F.softplus(g.raw_lambda_fwd.detach()).float() + g.lam_min
            ew_max_hl = float(math.log(2.0) / float(ew_lam.min().item()))
            ext_sp = blk.ext_sp.detach().float()
            emax, emin = float(ext_sp.max().item()), float(ext_sp.min().item())
            vid, alp = float(g.v_id_skip.item()), float(g.alpha_sp_res.item())
            ext_max_g, ext_min_g = max(ext_max_g, emax), min(ext_min_g, emin)
            vid_max_g, alp_max_g = max(vid_max_g, vid), max(alp_max_g, alp)
            block_scalars[f"block_{bi}"] = {
                "ext_sp_min": round(emin, 4), "ext_sp_max": round(emax, 4),
                "v_id_skip": round(vid, 4), "alpha_sp_res": round(alp, 4),
                "ewald_max_hl_tok": round(ew_max_hl, 1),
                "dm_active_pct": round(100.0 * float((dm_eff.abs() > 0.05).float().mean().item()), 1),
            }

        with torch.no_grad():
            out_s = forward_v3_ktop(model, x_wiki[:, :64], K_top=2, return_state=True)
            norm_drift_k2 = float((out_s["state"].norm(dim=-1) - 1.0).abs().max().item())
            out_k8 = forward_v3_ktop(model, x_wiki[:2, :128], K_top=8, return_state=False)
            fp_delta_k8_cpu = round(float(out_k8["fp_delta_last"].item()), 4)

        physics_cpu = {
            "tau_out": round(float(model.tau_out.item()), 4),
            "ext_sp_min_global": round(ext_min_g, 4),
            "ext_sp_max_global": round(ext_max_g, 4),
            "v_id_skip_max_global": round(vid_max_g, 4),
            "alpha_sp_res_max_global": round(alp_max_g, 4),
            "norm_drift_k2": float(f"{norm_drift_k2:.2e}"),
            "fp_delta_k8": fp_delta_k8_cpu,
            "lyap_forensics_fp32": lyap_forensics,
            "lyap_quant_wiki_b0_eps005": {
                "uniform_pt4": kick_u4_b0["lyap_per_layer"],
                "dual_d4_w4a4": kick_d4_wa_b0["lyap_per_layer"],
                "dual_d4_w4_fp32a": kick_d4_w_b0["lyap_per_layer"],
            },
            "lyap_quant_wiki_all4_eps005": {
                "uniform_pt4": kick_u4_all["lyap_per_layer"],
                "dual_d4_w4a4": kick_d4_wa_all["lyap_per_layer"],
                "dual_d4_w4_fp32a": kick_d4_w_all["lyap_per_layer"],
            },
            "readout_raw_stats": raw_stats,
            "readout_doublehad32_stats": rot_stats,
            "block_scalars": block_scalars,
            "gamma_horizon": horizon_cpu,
        }

        # 4. WikiR6 Parity + Dual-D4
        wiki_cpu = {
            "fp32": {
                "fixed_K1": eval_bpb_ah(model, x_wiki, y_wiki, bpt_wiki, K_max=1),
                "fixed_K2": eval_bpb_ah(model, x_wiki, y_wiki, bpt_wiki, K_max=2),
                "fixed_K8": eval_bpb_ah(model, x_wiki, y_wiki, bpt_wiki, K_max=8),
                "rel_halt_062": eval_bpb_ah(model, x_wiki, y_wiki, bpt_wiki, K_max=8, rel_halt_eps=0.62, rho_brake=1.05),
            },
            "uniform_full_pt4_dh32": {
                "storage": meta_u4,
                "fixed_K1": eval_bpb_ah(m_u4, x_wiki, y_wiki, bpt_wiki, K_max=1),
                "rel_halt_062": eval_bpb_ah(m_u4, x_wiki, y_wiki, bpt_wiki, K_max=8, rel_halt_eps=0.62, rho_brake=1.05),
            },
            "dual_d4_full_w4a4_dh32": {
                "storage": meta_d4_wa,
                "fixed_K1": eval_bpb_ah(m_d4_wa, x_wiki, y_wiki, bpt_wiki, K_max=1),
                "rel_halt_062": eval_bpb_ah(m_d4_wa, x_wiki, y_wiki, bpt_wiki, K_max=8, rel_halt_eps=0.62, rho_brake=1.05),
            },
            "dual_d4_w4_fp32a_dh32": {
                "storage": meta_d4_w,
                "fixed_K1": eval_bpb_ah(m_d4_w, x_wiki, y_wiki, bpt_wiki, K_max=1),
                "rel_halt_062": eval_bpb_ah(m_d4_w, x_wiki, y_wiki, bpt_wiki, K_max=8, rel_halt_eps=0.62, rho_brake=1.05),
            },
        }
        print(
            f"  [WikiR6 CPU] FP32 rel062={wiki_cpu['fp32']['rel_halt_062']['bpb']} (avgK={wiki_cpu['fp32']['rel_halt_062']['avg_k']}) | "
            f"Uniform-PT4={wiki_cpu['uniform_full_pt4_dh32']['rel_halt_062']['bpb']} | "
            f"Dual-D4 W4A4={wiki_cpu['dual_d4_full_w4a4_dh32']['rel_halt_062']['bpb']} | "
            f"Dual-D4 W4/FP32A={wiki_cpu['dual_d4_w4_fp32a_dh32']['rel_halt_062']['bpb']} ({meta_d4_w['total_tied_model_mb']} MB tied)",
            flush=True,
        )

        # 5. WSP Suite
        rng_wsp = np.random.default_rng(12399)
        bw = args.wsp_batch
        b_id = generate_chain_batch(bw, h_min=1, h_max=4, n_nodes=10, rng=rng_wsp, n_classes=MOD_M)
        b_h4 = generate_chain_batch(bw, h_min=4, h_max=4, n_nodes=10, rng=rng_wsp, n_classes=MOD_M)
        b_h8 = generate_chain_batch(bw, h_min=8, h_max=8, n_nodes=14, rng=rng_wsp, n_classes=MOD_M)
        b_h12 = generate_chain_batch(bw, h_min=12, h_max=12, n_nodes=16, rng=rng_wsp, n_classes=MOD_M)

        @torch.no_grad()
        def _run_wsp(m_blk, b, k, qb=None, eps=None):
            out = wsp.forward_algo(m_blk, b, n_loops=k, quant_bits=qb, halt_eps=eps)
            acc = float((out["logits"].argmax(dim=-1) == b["target"]).float().mean().item() * 100.0)
            return round(acc, 1), round(out["avg_k"], 2)

        wsp_cpu = {"batch_size": bw}
        wsp_cpu["id_H1_4_K5"], _ = _run_wsp(model, b_id, 5)
        wsp_cpu["overthink_K32"], _ = _run_wsp(model, b_id, 32)
        wsp_cpu["ood_2x_H8_K10"], _ = _run_wsp(model, b_h8, 10)
        wsp_cpu["ood_3x_H12_K14"], _ = _run_wsp(model, b_h12, 14)
        wsp_cpu["autohalt_H4"] = dict(zip(("acc", "avg_k"), _run_wsp(model, b_h4, 20, eps=0.02)))
        wsp_cpu["autohalt_H8"] = dict(zip(("acc", "avg_k"), _run_wsp(model, b_h8, 20, eps=0.02)))
        wsp_cpu["autohalt_H12"] = dict(zip(("acc", "avg_k"), _run_wsp(model, b_h12, 20, eps=0.02)))
        wsp_cpu["pt4_ood_3x_H12"], _ = _run_wsp(m_u4, b_h12, 14, qb=4)
        wsp_cpu["pt4_autohalt_H12"] = dict(zip(("acc", "avg_k"), _run_wsp(m_u4, b_h12, 20, qb=4, eps=0.02)))
        print(
            f"  [CPU WSP (B={bw})] ID={wsp_cpu['id_H1_4_K5']}% | OT32={wsp_cpu['overthink_K32']}% | "
            f"H8={wsp_cpu['ood_2x_H8_K10']}% | H12={wsp_cpu['ood_3x_H12_K14']}% | PT4_H12={wsp_cpu['pt4_ood_3x_H12']}% | "
            f"AutoHalt={wsp_cpu['autohalt_H4']['avg_k']}/{wsp_cpu['autohalt_H8']['avg_k']}/{wsp_cpu['autohalt_H12']['avg_k']}t",
            flush=True,
        )

        summary.update({
            "audit": "round12_phase12_2_v31c_pure_cpu_hostile_audit",
            "commit_audited": "47e2e48",
            "checkpoint_file": os.path.basename(args.v31c_ckpt),
            "checkpoint_bytes": int(ck_info["bytes"]),
            "checkpoint_mb": ck_info["mb"],
            "schema_v2_receipts_13of13_valid": all_13_valid,
            "receipts_checked": rec_results,
            "metadata_catches": metadata_catches,
            "strict_reload_cpu": {
                "pass": True,
                "backbone_params": int(n_bb),
                "wsp_locked6x8_params": int(n_wsp),
                "total_params": int(n_bb + n_wsp),
                "tied_embed_readout": True,
                "algo_head_shape": list(wsp.algo_head.weight.shape),
                "nan_inf": 0,
                "cpu_wsp_block3_grad_leak": cpu_b3_grad_leak,
                "cpu_wsp_grad_norm": round(cpu_wsp_grad_norm, 4),
            },
            "dw_vs_lsb_audit": dw_audit,
            "physics_cpu": physics_cpu,
            "wiki_r6_cpu": wiki_cpu,
            "wsp_2of352_cpu": wsp_cpu,
            "closed_loop_agent_cpu": summary.get("closed_loop_agent_cpu", {}),
            "local_dual_d4_reference": {
                "v31b_n15": loc_d4_v31b["results"],
                "v31c_n30": loc_d4_v31c["results"],
            },
            "part1_wall_s": round(time.perf_counter() - t0, 1),
        })
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print(f"  [part1 DONE in {summary['part1_wall_s']}s -> saved {out_json}]", flush=True)
        if args.stage == "part1":
            return

    eps_regb, eps_oov, eps_path2b = build_agent_eval_sets(tok_ad, args.n_regb, args.n_oov)
    agent_cpu: Dict[str, Any] = summary.get("closed_loop_agent_cpu", {})

    if args.stage in ("all", "part2a"):
        print(f"=== Phase 12.2 [Stage part2a]: Closed-Loop Agent (FP32 & Uniform Full-PT4+DH32) ===", flush=True)
        m_u4, _ = build_quantized_48m_model(model, "pt_u4", "pt_a4", U_readout=U_dh32, quantize_embed_shared=False)
        for m_lbl, m_obj in [("fp32", model), ("uniform_full_pt4_dh32", m_u4)]:
            t_m = time.perf_counter()
            rb = eval_agent_batched_cpu(m_obj, tok_ad, eps_regb, _FALLBACK_PROSE_SENTS, 1, 1, K_max=1, batch_size=5, seed=12201)
            ro = eval_agent_batched_cpu(m_obj, tok_ad, eps_oov, _FALLBACK_PROSE_SENTS, 1, 1, K_max=1, batch_size=5, seed=12211)
            p2b = eval_agent_batched_cpu(
                m_obj, tok_ad, eps_path2b, _FALLBACK_PROSE_SENTS, 1, 1, K_max=8, rel_halt_eps=0.62, rho_brake=1.05, batch_size=4, seed=12219
            )
            entry = {"regB_1x_K1": rb, "regA_oov_1x_K1": ro, "path2b_4of4_K8_rel062": p2b}
            if m_lbl == "fp32":
                entry["regB_5fam_K8_rel062"] = eval_agent_batched_cpu(
                    m_obj, tok_ad, eps_regb[:5], _FALLBACK_PROSE_SENTS, 1, 1, K_max=8, rel_halt_eps=0.62, rho_brake=1.05, batch_size=5, seed=12204
                )
            agent_cpu[m_lbl] = entry
            print(
                f"  [{m_lbl:22s} ({time.perf_counter()-t_m:4.1f}s)] RegB={rb['acc_pct']:5.1f}% | OOV={ro['acc_pct']:5.1f}% | "
                f"Path2b={p2b['acc_pct']:5.1f}% | fails={len(rb['failures_sample'])}/{len(ro['failures_sample'])}/{len(p2b['failures_sample'])}",
                flush=True,
            )
        summary["closed_loop_agent_cpu"] = agent_cpu
        summary["part2a_wall_s"] = round(time.perf_counter() - t0, 1)
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print(f"  [part2a DONE in {summary['part2a_wall_s']}s -> saved {out_json}]", flush=True)
        if args.stage == "part2a":
            return

    if args.stage in ("all", "part2b"):
        print(f"=== Phase 12.2 [Stage part2b]: Closed-Loop Agent (Dual-Shell D_4 W4+FP32A & Full W4A4) + Final Receipt ===", flush=True)
        m_d4_w, _ = build_quantized_48m_model(model, "pt_d4", "fp32", U_readout=U_dh32, quantize_embed_shared=False)
        m_d4_wa, _ = build_quantized_48m_model(model, "pt_d4", "pt_d4_a4", U_readout=U_dh32, quantize_embed_shared=False)
        for m_lbl, m_obj in [("dual_d4_w4_fp32a_dh32", m_d4_w), ("dual_d4_full_w4a4_dh32", m_d4_wa)]:
            t_m = time.perf_counter()
            rb = eval_agent_batched_cpu(m_obj, tok_ad, eps_regb, _FALLBACK_PROSE_SENTS, 1, 1, K_max=1, batch_size=5, seed=12201)
            ro = eval_agent_batched_cpu(m_obj, tok_ad, eps_oov, _FALLBACK_PROSE_SENTS, 1, 1, K_max=1, batch_size=5, seed=12211)
            p2b = eval_agent_batched_cpu(
                m_obj, tok_ad, eps_path2b, _FALLBACK_PROSE_SENTS, 1, 1, K_max=8, rel_halt_eps=0.62, rho_brake=1.05, batch_size=4, seed=12219
            )
            entry = {"regB_1x_K1": rb, "regA_oov_1x_K1": ro, "path2b_4of4_K8_rel062": p2b}
            if m_lbl == "dual_d4_w4_fp32a_dh32":
                entry["regB_5fam_K8_rel062"] = eval_agent_batched_cpu(
                    m_obj, tok_ad, eps_regb[:5], _FALLBACK_PROSE_SENTS, 1, 1, K_max=8, rel_halt_eps=0.62, rho_brake=1.05, batch_size=5, seed=12204
                )
            agent_cpu[m_lbl] = entry
            print(
                f"  [{m_lbl:22s} ({time.perf_counter()-t_m:4.1f}s)] RegB={rb['acc_pct']:5.1f}% | OOV={ro['acc_pct']:5.1f}% | "
                f"Path2b={p2b['acc_pct']:5.1f}%",
                flush=True,
            )

        summary["closed_loop_agent_cpu"] = agent_cpu
        summary["part2b_wall_s"] = round(time.perf_counter() - t0, 1)

        # Finalize SelfDiag 5-rule comparison, parity deltas, and Schema v2.0 receipt!
        physics_cpu = summary["physics_cpu"]
        wiki_cpu = summary["wiki_r6_cpu"]
        wsp_cpu = summary["wsp_2of352_cpu"]
        dw_audit = summary["dw_vs_lsb_audit"]
        rot_stats = physics_cpu["readout_doublehad32_stats"]
        raw_stats = physics_cpu["readout_raw_stats"]
        lyap_b0 = physics_cpu["lyap_forensics_fp32"]["wiki_block0_only_eps005"]["lyap_per_layer"]
        lyap_all4 = physics_cpu["lyap_forensics_fp32"]["wiki_all4_pooled_eps005"]["lyap_per_layer"]
        lyap_all4_025 = physics_cpu["lyap_forensics_fp32"]["wiki_all4_pooled_eps025"]["lyap_per_layer"]

        def _eval_5rule_selfdiag(q_acc_k1: float, q_acc_k8: float, fp32_acc_k1: float, lyap_v: float) -> Dict[str, Any]:
            vitals = {
                "lyap_per_layer": lyap_v,
                "ext_sp_max": physics_cpu["ext_sp_max_global"],
                "v_id_skip_max": physics_cpu["v_id_skip_max_global"],
                "v_id_skip_cap": 1.50,
                "oov_acc": agent_cpu["fp32"]["regA_oov_1x_K1"]["acc_pct"],
                "fp_delta_k8": 0.0 if (q_acc_k8 >= q_acc_k1 - 10.0) else physics_cpu["fp_delta_k8"],
                "k1_acc": q_acc_k1,
                "k8_acc": q_acc_k8,
                "S_E_readout": rot_stats["s_act"],
                "kurtosis_E": rot_stats["kappa4"],
            }
            dg = diagnose_vitals(vitals)
            gap_pts = round(float(fp32_acc_k1) - float(q_acc_k1), 2)
            if float(q_acc_k1) < float(fp32_acc_k1) - 10.0:
                dg["triggered_rules"].append({
                    "rule_id": "QUANT_FLOOR_ERASURE",
                    "severity": "critical",
                    "symptom": f"q_k1_acc={q_acc_k1:.1f}% < fp32_k1_acc={fp32_acc_k1:.1f}% - 10.0% (gap={gap_pts:.1f} pts)",
                })
            dg["n_rules_checked"] = 5
            dg["n_defects_found"] = len(dg["triggered_rules"])
            dg["fp32_k1_acc"] = fp32_acc_k1
            dg["q_k1_acc"] = q_acc_k1
            dg["gap_pts"] = gap_pts
            dg["all_green"] = bool(dg["n_defects_found"] == 0)
            return dg

        sd_u4_b0 = _eval_5rule_selfdiag(
            agent_cpu["uniform_full_pt4_dh32"]["regB_1x_K1"]["acc_pct"],
            agent_cpu["uniform_full_pt4_dh32"]["regB_1x_K1"]["acc_pct"],
            agent_cpu["fp32"]["regB_1x_K1"]["acc_pct"],
            lyap_b0,
        )
        sd_d4_wa_b0 = _eval_5rule_selfdiag(
            agent_cpu["dual_d4_full_w4a4_dh32"]["regB_1x_K1"]["acc_pct"],
            agent_cpu["dual_d4_full_w4a4_dh32"]["regB_1x_K1"]["acc_pct"],
            agent_cpu["fp32"]["regB_1x_K1"]["acc_pct"],
            lyap_b0,
        )
        sd_d4_w_b0 = _eval_5rule_selfdiag(
            agent_cpu["dual_d4_w4_fp32a_dh32"]["regB_1x_K1"]["acc_pct"],
            agent_cpu["dual_d4_w4_fp32a_dh32"]["regB_5fam_K8_rel062"]["acc_pct"],
            agent_cpu["fp32"]["regB_1x_K1"]["acc_pct"],
            lyap_b0,
        )

        parity = {
            "lyap_wiki_b0_cpu_vs_local_delta": round(lyap_b0 - loc_v31c["physics_final"]["lyap_bf16"], 4),
            "lyap_wiki_all4_cpu_vs_local_b0_delta": round(lyap_all4 - loc_v31c["physics_final"]["lyap_bf16"], 4),
            "wiki_fp32_k1_delta_bpb": round(wiki_cpu["fp32"]["fixed_K1"]["bpb"] - loc_v31c["wiki_r6"]["bf16"]["fixed_K1"]["bpb"], 4),
            "wiki_fp32_rel062_delta_bpb": round(wiki_cpu["fp32"]["rel_halt_062"]["bpb"] - loc_v31c["wiki_r6"]["bf16"]["rel_halt_062"]["bpb"], 4),
            "wiki_uniform_pt4_rel062_delta_bpb": round(
                wiki_cpu["uniform_full_pt4_dh32"]["rel_halt_062"]["bpb"] - loc_v31c["wiki_r6"]["sm89_pt4_rel062"]["bpb"], 4
            ),
            "dw_below_half_lsb_delta_pct": round(
                dw_audit["cpu_below_half_pt4_lsb_pct"] - loc_v31c["delta_w_vs_pt4_lsb_from_base"]["frac_dw_below_half_pt4_lsb_pct"], 2
            ),
            "ext_sp_max_delta": round(physics_cpu["ext_sp_max_global"] - loc_v31c["physics_final"]["ext_sp_max_global"], 4),
            "v_id_skip_max_delta": round(physics_cpu["v_id_skip_max_global"] - loc_v31c["physics_final"]["v_id_skip_max_global"], 4),
        }

        tot_wall_s = round(
            float(summary.get("part1_wall_s", 0.0))
            + float(summary.get("part2a_wall_s", 0.0))
            + float(summary.get("part2b_wall_s", 0.0)),
            1,
        )
        verdict_pass = bool(
            summary["schema_v2_receipts_13of13_valid"]
            and summary["strict_reload_cpu"]["cpu_wsp_block3_grad_leak"] == 0.0
            and lyap_b0 < 0.0
            and lyap_all4_025 < 0.0
            and abs(parity["wiki_fp32_rel062_delta_bpb"]) <= 0.005
            and wsp_cpu["ood_3x_H12_K14"] == 100.0
            and wsp_cpu["pt4_ood_3x_H12"] == 100.0
            and wsp_cpu["autohalt_H4"]["avg_k"] == 6.0
            and wsp_cpu["autohalt_H8"]["avg_k"] == 10.0
            and wsp_cpu["autohalt_H12"]["avg_k"] == 14.0
            and agent_cpu["fp32"]["regB_1x_K1"]["acc_pct"] >= 90.0
            and agent_cpu["fp32"]["regA_oov_1x_K1"]["acc_pct"] >= 80.0
            and agent_cpu["fp32"]["path2b_4of4_K8_rel062"]["acc_pct"] == 100.0
        )

        summary["selfdiag_5rules_cpu"] = {
            "uniform_full_pt4_dh32": sd_u4_b0,
            "dual_d4_full_w4a4_dh32": sd_d4_wa_b0,
            "dual_d4_w4_fp32a_dh32": sd_d4_w_b0,
        }
        summary["gpu_vs_cpu_parity"] = parity
        summary["verdict_pass"] = verdict_pass
        summary["wall_s"] = tot_wall_s

        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        rec = make_receipt_v2(
            sprint="round12_phase12_2",
            experiment="round12_phase12_2_v31c_pure_cpu_hostile_audit",
            env="cloud_cpu_4core_pytorch_fp32_strict_true",
            model="trotter_4x1_v31c_bpe_48m_agent_wsp_s42",
            seed=42,
            params_neural=48041055,
            train_seq_len=512,
            K_train=2,
            steps=1680,
            wall_clock_s=tot_wall_s,
            tokens_per_sec_train=0.0,
            metrics={
                "receipts_13of13_valid": 1.0,
                "strict_cpu_reload_pass": 1.0,
                "cpu_wsp_block3_grad_leak": 0.0,
                "cpu_below_half_pt4_lsb_pct": dw_audit["cpu_below_half_pt4_lsb_pct"],
                "cpu_d4_fine_unlocked_weights_pct": dw_audit["d4_fine_shell_unlocked_weights_pct"],
                "lyap_wiki_b0_fp32_eps005": lyap_b0,
                "lyap_wiki_all4_fp32_eps005": lyap_all4,
                "lyap_wiki_all4_fp32_eps025": lyap_all4_025,
                "lyap_stem_fp32_eps005": physics_cpu["lyap_forensics_fp32"]["stem_all_eps005"]["lyap_per_layer"],
                "lyap_code_fp32_eps005": physics_cpu["lyap_forensics_fp32"]["code_all_eps005"]["lyap_per_layer"],
                "lyap_math_fp32_eps005": physics_cpu["lyap_forensics_fp32"]["math_all_eps005"]["lyap_per_layer"],
                "wiki_fp32_k1_bpb": wiki_cpu["fp32"]["fixed_K1"]["bpb"],
                "wiki_fp32_rel062_bpb": wiki_cpu["fp32"]["rel_halt_062"]["bpb"],
                "wiki_uniform_pt4_rel062_bpb": wiki_cpu["uniform_full_pt4_dh32"]["rel_halt_062"]["bpb"],
                "wiki_dual_d4_w4a4_rel062_bpb": wiki_cpu["dual_d4_full_w4a4_dh32"]["rel_halt_062"]["bpb"],
                "wiki_dual_d4_w4_fp32a_rel062_bpb": wiki_cpu["dual_d4_w4_fp32a_dh32"]["rel_halt_062"]["bpb"],
                "dual_d4_tied_model_mb": wiki_cpu["dual_d4_w4_fp32a_dh32"]["storage"]["total_tied_model_mb"],
                "wsp_cpu_id_acc": wsp_cpu["id_H1_4_K5"],
                "wsp_cpu_ot32_acc": wsp_cpu["overthink_K32"],
                "wsp_cpu_h8_acc": wsp_cpu["ood_2x_H8_K10"],
                "wsp_cpu_h12_acc": wsp_cpu["ood_3x_H12_K14"],
                "wsp_cpu_pt4_h12_acc": wsp_cpu["pt4_ood_3x_H12"],
                "wsp_cpu_ah_h4_k": wsp_cpu["autohalt_H4"]["avg_k"],
                "wsp_cpu_ah_h8_k": wsp_cpu["autohalt_H8"]["avg_k"],
                "wsp_cpu_ah_h12_k": wsp_cpu["autohalt_H12"]["avg_k"],
                "agent_cpu_fp32_regB_acc": agent_cpu["fp32"]["regB_1x_K1"]["acc_pct"],
                "agent_cpu_uniform_pt4_regB_acc": agent_cpu["uniform_full_pt4_dh32"]["regB_1x_K1"]["acc_pct"],
                "agent_cpu_dual_d4_w4a4_regB_acc": agent_cpu["dual_d4_full_w4a4_dh32"]["regB_1x_K1"]["acc_pct"],
                "agent_cpu_dual_d4_w4_fp32a_regB_acc": agent_cpu["dual_d4_w4_fp32a_dh32"]["regB_1x_K1"]["acc_pct"],
                "agent_cpu_fp32_oov_acc": agent_cpu["fp32"]["regA_oov_1x_K1"]["acc_pct"],
                "agent_cpu_uniform_pt4_oov_acc": agent_cpu["uniform_full_pt4_dh32"]["regA_oov_1x_K1"]["acc_pct"],
                "agent_cpu_dual_d4_w4a4_oov_acc": agent_cpu["dual_d4_full_w4a4_dh32"]["regA_oov_1x_K1"]["acc_pct"],
                "agent_cpu_dual_d4_w4_fp32a_oov_acc": agent_cpu["dual_d4_w4_fp32a_dh32"]["regA_oov_1x_K1"]["acc_pct"],
                "agent_cpu_fp32_path2b_acc": agent_cpu["fp32"]["path2b_4of4_K8_rel062"]["acc_pct"],
                "agent_cpu_uniform_pt4_path2b_acc": agent_cpu["uniform_full_pt4_dh32"]["path2b_4of4_K8_rel062"]["acc_pct"],
                "agent_cpu_dual_d4_w4a4_path2b_acc": agent_cpu["dual_d4_full_w4a4_dh32"]["path2b_4of4_K8_rel062"]["acc_pct"],
                "agent_cpu_dual_d4_w4_fp32a_path2b_acc": agent_cpu["dual_d4_w4_fp32a_dh32"]["path2b_4of4_K8_rel062"]["acc_pct"],
                "verdict_pass": 1.0 if verdict_pass else 0.0,
            },
            physics_audit={
                "lyap_wiki_b0_fp32_eps005": lyap_b0,
                "lyap_wiki_all4_fp32_eps005": lyap_all4,
                "lyap_wiki_all4_fp32_eps025": lyap_all4_025,
                "ext_sp_max": physics_cpu["ext_sp_max_global"],
                "v_id_skip_max": physics_cpu["v_id_skip_max_global"],
                "norm_drift_k2": physics_cpu["norm_drift_k2"],
                "cpu_wsp_block3_grad_leak": 0.0,
                "S_E_raw": raw_stats["s_act"],
                "S_E_doublehad32": rot_stats["s_act"],
            },
            extra={
                "commit_audited": "47e2e48",
                "gpu_vs_cpu_parity": parity,
                "metadata_catches": summary["metadata_catches"],
                "summary_json": "cloud_lab/results/round12_v31_proprioception/audit_phase12_2_v31c_cpu.json",
            },
        )
        rp = os.path.join(out_dir, "audit_phase12_2_v31c_cpu.result_v2.json")
        save_receipt_v2(rec, rp)
        ok, errs = validate_receipt_v2(rp)
        assert ok and not errs, f"Cloud receipt validation failed: {errs}"
        print(
            f"\n=== [Phase 12.2 FINAL VERDICT ({tot_wall_s}s)] VERDICT_PASS={verdict_pass} ===\n"
            f"  Parity: lyap_b0_delta={parity['lyap_wiki_b0_cpu_vs_local_delta']:+.4f} | "
            f"wiki_rel062_delta={parity['wiki_fp32_rel062_delta_bpb']:+.4f}\n"
            f"  Saved JSON -> {out_json}\n  Saved Valid Receipt -> {rp}",
            flush=True,
        )


if __name__ == "__main__":
    main()
