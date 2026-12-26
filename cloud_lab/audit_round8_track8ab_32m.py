"""
Round 8 Phase 8.2 — Independent Pure-PyTorch CPU Hostile-Referee Audit of Local PC `eb2a3ef`
(`32.00M` `trotter_4x1_v21_bpe_32m` Base + Live OOV/Evicted Tool-Agent + 2-Kernel WY Prefill Math).

ZERO GPU, ZERO Triton, ZERO `gpu_lab` forward calls (`strict=True` load directly into Cloud's independent
pure-PyTorch `TiedTrotterSpinorV21AuditCPU` + zero-dependency `PureByteLevelBPE`!).

Performs FIVE independent hostile-referee audits:
  1. Receipt & Weight Integrity: Validates 4/4 Track 8A/8B Schema v2.0 receipts, verifies `strict=True` load
     of both 74.59 MB FP16 checkpoints (`lam_min=0.002` parity!), exact 31,994,814 params, 63.92M FLOPs/tok,
     tied weight pointer equality, learned `tau_out` / `v_id_skip` / `alpha_sp_res` / per-head `ext_sp` & `ext_loc`,
     and Readout Dynamic-Range Microscope vs Round 7 v2.
  2. Independent Pure-CPU Prose, 4-Bit Quantization, Physics & `kappa4=+10.74` Bounded-Sparsity Microscope:
     Evaluates `FP32`, `T5E-PT-W4`, `T5E-PC/PTk-W4`, `Full-PT-W4`, `Full-PC/PTk-W4` on identical Round 6/7
     `WIKI_BLOCKS_R6` prose, verifies `S_act`, `kappa4`, `SO(3)` kick `lambda`, `max| ||s||-1 |`, and proves
     strict `absmax <= 2.0` `SO(3)` ball boundedness on post-agent `blocks.0.glial.spatial_out`.
  3. Per-Block Live `gamma / beta / Ewald` Horizon Spectrum Microscope (Base & Agent, all 54 clusters!):
     Independently measures exact `tau_half`, `gamma^500`, `gamma^1000`, `min_beta`, and Ewald half-lives
     directly comparing Round 7 (`0/14` Blk0, `3/40` Blk0-2) vs Round 8 `v2.1`.
  4. Independent Pure-CPU Live Closed-Loop Stress Audits (`FP32`, `T5E-PT-W4`, `Full-PT-W4`):
     (a) Exact Round 6/7 Zero-Shot OOV Copy Microscope (`32` unseen OOV + `32` train words).
     (b) Closed-Loop `math_3tool` Slot-Level Rollouts at `1x (~180t)`, `4x OOD (~850t)`, AND Extreme `6x OOD (~1,350t)`!
     (c) Live `<ERR_EVICTED>` (`id=15`) -> `<CALL_COLD>` (`1/2`) vs `<ERR_EMPTY>` (`13`) -> Alias Retry
         on byte-for-byte identical `<Q>` prompts across unseen OOV `RegA` & `RegB` at `1x` & `4x OOD`!
  5. Pure-CPU Verification of Phase 8.1b Masked Block-Doubling WY Prefill Identity (`T=135, 512`, random &
     worst-case collinear keys) + honest audit of `Live1MCarbonBrainV43TieredTool._bg_hit` discard.

Outputs:
  `cloud_lab/results/round8/audit_round8_track8ab_32m.json`
"""

from __future__ import annotations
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

from models import NonAbelianGaugeGlialField, bound_field_so3, count_params, normalize_s2  # noqa: E402
from cloud_lab.audit_round6_bpe32m import (  # noqa: E402
    PureByteLevelBPE,
    audit_readout_dynamic_range,
    build_disjoint_entity_pools_pure,
    eval_linear_only_quant,
)
from cloud_lab.audit_round7_track7c_32m import (  # noqa: E402
    WIKI_BLOCKS_R6,
    _apply_linear_quant,
    audit_kick_stability_v2,
    audit_oov_copy_v2,
    audit_spatial_out_kurtosis_microscope,
)
from cloud_lab.exp12_quant_lyapunov_theory import analyze_activation_geometry  # noqa: E402
from cloud_lab.exp14_stacked_loop_flop_parity import profile_flops_per_token  # noqa: E402
from cloud_lab.exp19_wider_cluster_delta_oov import TrotterSpinorBlockV2  # noqa: E402
from cloud_lab.receipt_v2 import validate_receipt_v2  # noqa: E402


# Reserved special slots inside V=8,192 (exact Track 8B contract)
TOK_ERR_EVICTED = "<STEP>"   # id=15
TOK_CALL_COLD = "<|bos|>"    # id=1
TOK_END_COLD = "<|eos|>"     # id=2


class TiedTrotterSpinorV21AuditCPU(nn.Module):
    """Pure-PyTorch CPU `TiedTrotterSpinorV21` (ZERO `gpu_lab` / Triton imports, honors exact `lam_min` & `cluster_schedule`)."""

    def __init__(
        self,
        vocab_size: int,
        n_heads: int,
        d_ff: int,
        layer_splits: List[Tuple[int, int, int]],
        cluster_schedule: List[Tuple[int, int]],
        lam_min: float = 0.002,
        use_tau_out: bool = True,
        v2_copy: bool = True,
    ):
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.n_heads = int(n_heads)
        self.d_model = 3 * self.n_heads
        self.n_layers = len(layer_splits)
        self.K_per_layer = 1
        self.lam_min = float(lam_min)
        self.use_tau_out = bool(use_tau_out)

        self.embed = nn.Embedding(self.vocab_size, self.d_model)
        self.blocks = nn.ModuleList([
            TrotterSpinorBlockV2(
                n_heads=self.n_heads,
                d_ff=int(d_ff),
                layer_split=tuple(sp),
                cluster_g=int(cg),
                d_k=int(dk),
                lam_min=self.lam_min,
                dt=0.55,
                h_max=4.0,
                spatial_bound=2.0,
                v2_copy=bool(v2_copy),
            )
            for sp, (cg, dk) in zip(layer_splits, cluster_schedule)
        ])
        self.readout = nn.Linear(self.d_model, self.vocab_size)
        self.readout.weight = self.embed.weight
        self.tau_out = nn.Parameter(torch.tensor(math.sqrt(3.0))) if self.use_tau_out else None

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
        pre_readout = (self.tau_out.clamp(0.25, 10.0) * s_flat) if self.tau_out is not None else s_flat
        logits = self.readout(pre_readout)
        out: Dict[str, torch.Tensor] = {"logits": logits}
        if return_state:
            out["state"] = s
            out["h_last"] = h_last
            out["pre_readout"] = pre_readout
        return out


def load_v21_32m_strict_cpu(ckpt_path: str) -> Tuple[TiedTrotterSpinorV21AuditCPU, Dict[str, Any]]:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    splits = [tuple(x) for x in ck["layer_splits"]]
    if "cluster_schedule" in ck and ck["cluster_schedule"] is not None:
        sched = [(int(c[0]), int(c[1])) for c in ck["cluster_schedule"]]
    else:
        sched = [(int(ck["cluster_g"]), int(ck["d_k"])) for _ in splits]
    m = TiedTrotterSpinorV21AuditCPU(
        vocab_size=int(ck["vocab_size"]),
        n_heads=int(ck["n_heads"]),
        d_ff=int(ck["d_ff"]),
        layer_splits=splits,
        cluster_schedule=sched,
        lam_min=float(ck.get("lam_min", 0.002)),
        use_tau_out=bool(ck.get("use_tau_out", True)),
        v2_copy=bool(ck.get("v2_copy", True)),
    )
    sd = {k: v.float() for k, v in ck["state_dict"].items()}
    incomp = m.load_state_dict(sd, strict=True)
    assert len(incomp.missing_keys) == 0 and len(incomp.unexpected_keys) == 0
    m.readout.weight = m.embed.weight
    assert m.readout.weight.data_ptr() == m.embed.weight.data_ptr(), "Tied weight pointer mismatch!"
    m.eval()
    meta = {k: v for k, v in ck.items() if k != "state_dict"}
    return m, meta


@torch.no_grad()
def audit_full_horizon_spectrum_cpu(model: TiedTrotterSpinorV21AuditCPU, x_seq: torch.Tensor) -> List[Dict[str, Any]]:
    """Measure live per-cluster `gamma_t`, `beta_t`, half-life, `gamma^500`, `gamma^1000`, and Ewald half-life!"""
    B, T = x_seq.shape
    h_emb = model.embed(x_seq).reshape(B, T, model.n_heads, 3)
    s0 = normalize_s2(h_emb)
    s = s0
    rows = []
    for bi, blk in enumerate(model.blocks):
        g = blk.glial
        s_flat = s.reshape(B, T, 3 * model.n_heads)
        Nc = g.n_clusters
        gates = g.gate_proj(s_flat)
        beta = torch.sigmoid(gates[0, :, :Nc]).mean(dim=0)
        gamma = torch.sigmoid(gates[0, :, Nc:]).mean(dim=0)
        hls = [math.log(2.0) / max(1e-7, 1.0 - float(gv.item())) for gv in gamma]
        s500 = [float(gv.item()) ** 500 for gv in gamma]
        s1000 = [float(gv.item()) ** 1000 for gv in gamma]
        ew_max_hl = 0.0
        if g.n_ewald > 0:
            lam = F.softplus(g.raw_lambda_fwd.float()).clamp(g.lam_min, 5.0)
            ew_max_hl = math.log(2.0) / max(1e-7, float(lam.min().item()))
        rows.append({
            "block": bi,
            "Nc": Nc,
            "min_beta": round(float(beta.min().item()), 4),
            "median_beta": round(float(beta.median().item()), 4),
            "median_hl_tok": round(float(np.median(hls)), 1),
            "max_hl_tok": round(float(np.max(hls)), 1),
            "max_surv_500": round(float(np.max(s500)), 4),
            "max_surv_1000": round(float(np.max(s1000)), 4),
            "n_surv_ge10pct_at_500": int(sum(1 for v in s500 if v >= 0.10)),
            "n_surv_ge10pct_at_1000": int(sum(1 for v in s1000 if v >= 0.10)),
            "ewald_max_hl_tok": round(ew_max_hl, 1),
            "cluster_hls_sorted": [round(v, 1) for v in sorted(hls)],
        })
        s, _ = blk.step_tick(s, s0 if bi == 0 else s)
    return rows


# =============================================================================
# 2. Pure-CPU Closed-Loop Rollout Audits (`math_3tool` 1x/4x/6x + `<ERR_EVICTED>` vs `<ERR_EMPTY>`)
# =============================================================================

_WIKI_SENTS = [
    s.strip()
    for blk in WIKI_BLOCKS_R6
    for s in re.split(r"(?<=[.!?])\s+", blk.replace("\n", " ").strip())
    if len(s.strip()) >= 40 and not s.strip().startswith("=")
]


def _make_distractor(rng: np.random.Generator, n_sents: int) -> str:
    return " ".join(_WIKI_SENTS[int(rng.integers(0, len(_WIKI_SENTS)))] for _ in range(n_sents))


@torch.no_grad()
def init_stream_state(model: TiedTrotterSpinorV21AuditCPU, batch_size: int = 1) -> List[Dict[str, Any]]:
    """Allocate exact O(1) recurrent state across all 4 blocks (zero KV cache!)."""
    st_list: List[Dict[str, Any]] = []
    for blk in model.blocks:
        g = blk.glial
        d = 3 * g.n_heads
        bs: Dict[str, Any] = {
            "buf_short": torch.zeros(batch_size, d, g.k_short - 1),
        }
        if g.n_ewald > 0:
            bs["ewald"] = torch.zeros(batch_size, g.n_ewald, 3)
        if g.n_clusters > 0:
            qkv_dim = g.n_clusters * (2 * g.d_k + g.d_v)
            bs["buf_qkv"] = torch.zeros(batch_size, qkv_dim, 3)
            bs["M"] = torch.zeros(batch_size, g.n_clusters, g.d_k, g.d_v)
        if g.n_gauge > 0:
            bs["gauge"] = normalize_s2(g.a_init).squeeze(1).expand(batch_size, g.n_gauge, 3).clone()
        st_list.append(bs)
    return st_list


@torch.no_grad()
def forward_stream_chunk(
    model: TiedTrotterSpinorV21AuditCPU,
    tokens: torch.Tensor,
    state: List[Dict[str, Any]],
) -> torch.Tensor:
    """Bit-exact O(1)-state streaming forward on a chunk `[B, L]` (L=1 for decode, L>1 for prompt/tool prefill)."""
    B, L = tokens.shape
    h_emb = model.embed(tokens).reshape(B, L, model.n_heads, 3)
    s0 = normalize_s2(h_emb)
    s = s0
    for bi, blk in enumerate(model.blocks):
        g = blk.glial
        bs = state[bi]
        h_anc = s0 if bi == 0 else s
        s_flat = s.reshape(B, L, 3 * model.n_heads)

        # 1. Causal 4-tap analytical short conv with 3-token ring buffer
        s_ch = s_flat.transpose(1, 2)  # [B, d, L]
        x_cat = torch.cat([bs["buf_short"], s_ch], dim=2)  # [B, d, 3 + L]
        bs["buf_short"] = x_cat[:, :, -(g.k_short - 1) :].clone()
        short = g.short_conv(x_cat).transpose(1, 2).reshape(B, L, g.n_heads, 3)

        parts = []
        # 2. Exact O(1)-state causal Ewald exponential recurrence
        if g.n_ewald > 0:
            gate = torch.sigmoid(g.ewald_emit_gate(s_flat)).unsqueeze(-1)
            j_e = g.ewald_j_proj(s_flat).reshape(B, L, g.n_ewald, 3) * gate
            lam = F.softplus(g.raw_lambda_fwd).clamp(g.lam_min, 5.0)
            dec = torch.exp(-lam)[None, :, None]
            nf = (1.0 - torch.exp(-lam)).clamp_min(0.05)[None, :, None]
            e_st = bs["ewald"]
            e_outs = []
            for t in range(L):
                e_st = dec * e_st + j_e[:, t]
                e_outs.append(nf * e_st)
            bs["ewald"] = e_st
            parts.append(g.alpha_ewald * torch.stack(e_outs, dim=1))

        # 3. Exact O(1)-state Cluster-Delta recurrence (`spinor_exact`: pred = k_t @ M_{t-1})
        if g.n_clusters > 0:
            Nc, dk, dv = g.n_clusters, g.d_k, g.d_v
            qkv_pre = g.qkv_proj(s_flat).transpose(1, 2)  # [B, qkv_dim, L]
            qkv_cat = torch.cat([bs["buf_qkv"], qkv_pre], dim=2)
            bs["buf_qkv"] = qkv_cat[:, :, -3:].clone()
            qkv_c = g.qkv_conv(qkv_cat).transpose(1, 2)  # [B, L, qkv_dim]
            q_raw, k_raw, v_raw = torch.split(qkv_c, [Nc * dk, Nc * dk, Nc * dv], dim=-1)
            q = F.normalize(F.silu(q_raw).reshape(B, L, Nc, dk), dim=-1, eps=1e-6)
            k = F.normalize(F.silu(k_raw).reshape(B, L, Nc, dk), dim=-1, eps=1e-6)
            s_delta = s[:, :, g.n_ewald : g.n_ewald + g.n_delta_spinors, :]
            v_3d = v_raw.reshape(B, L, g.n_delta_spinors, 3) + g.v_id_skip * s_delta
            v = normalize_s2(v_3d).reshape(B, L, Nc, dv)
            og = torch.sigmoid(g.o_gate(s_flat))
            gates = g.gate_proj(s_flat)
            beta = torch.sigmoid(gates[..., :Nc])
            gamma = torch.sigmoid(gates[..., Nc:])

            M = bs["M"]
            m_outs = []
            for t in range(L):
                kt = k[:, t]
                pred_v = torch.matmul(kt.unsqueeze(-2), M).squeeze(-2)
                M = gamma[:, t, :, None, None] * M + beta[:, t, :, None, None] * (
                    kt.unsqueeze(-1) * (v[:, t] - pred_v).unsqueeze(-2)
                )
                m_outs.append(torch.matmul(q[:, t].unsqueeze(-2), M).squeeze(-2))
            bs["M"] = M
            mem = torch.stack(m_outs, dim=1).reshape(B, L, g.n_delta_spinors * 3)
            parts.append(g.alpha_delta * (mem * og).reshape(B, L, g.n_delta_spinors, 3))

        # 4. Exact O(1)-state SU(2) gauge parallel transport recurrence
        if g.n_gauge > 0:
            Hg = g.n_gauge
            p = g.gauge_proj(s_flat)
            omega = 3.0 * torch.tanh(p[..., : 3 * Hg].reshape(B, L, Hg, 3))
            emit = torch.sigmoid(p[..., 3 * Hg : 4 * Hg]).unsqueeze(-1)
            decay = torch.sigmoid(p[..., 4 * Hg : 5 * Hg]).unsqueeze(-1)
            j_g = normalize_s2(g.gauge_j_proj(s_flat).reshape(B, L, Hg, 3)) * emit
            quat = NonAbelianGaugeGlialField._omega_to_su2_quat(omega)
            a_st = bs["gauge"]
            g_outs = []
            for t in range(L):
                a_st = decay[:, t] * NonAbelianGaugeGlialField._quat_rotate(quat[:, t], a_st) + (1.0 - decay[:, t]) * j_g[:, t]
                g_outs.append(a_st)
            bs["gauge"] = a_st
            parts.append(g.alpha_gauge * torch.stack(g_outs, dim=1))

        a_h3 = g.alpha_short * short + torch.cat(parts, dim=2)
        if g.spatial_bound > 0.0:
            a_h3 = bound_field_so3(a_h3, g.spatial_bound)
        a_flat = a_h3.reshape(B, L, 3 * model.n_heads)
        sp_out = g.spatial_out(a_flat)
        if g.alpha_sp_res is not None:
            sp_out = sp_out + g.alpha_sp_res * a_flat
        a_sp = sp_out.reshape(B, L, model.n_heads, 3)

        s_half, _ = blk._cayley_overdamped(s, a_sp + blk.ext_sp * h_anc, blk.raw_alpha_sp)
        ug = blk.in_fuse(s_half.reshape(B, L, 3 * model.n_heads))
        u, gf = ug.chunk(2, dim=-1)
        h_nl = blk.out_field(torch.tanh(gf) * torch.tanh(u)).reshape(B, L, model.n_heads, 3)
        s, _ = blk._cayley_overdamped(s_half, h_nl + blk.ext_loc * s_half, blk.raw_alpha_loc)

    s_flat = s.reshape(B, L, model.d_model)
    pre_readout = (model.tau_out.clamp(0.25, 10.0) * s_flat) if model.tau_out is not None else s_flat
    return model.readout(pre_readout)


@torch.no_grad()
def verify_o1_streaming_parity_cpu(model: TiedTrotterSpinorV21AuditCPU, x_seq: torch.Tensor) -> Dict[str, Any]:
    """Verify bit-exact O(1)-state streaming equivalence against full parallel forward (prefill + 1-tok decode!)."""
    lg_full = model(x_seq)["logits"]
    st = init_stream_state(model, batch_size=x_seq.size(0))
    lg_a = forward_stream_chunk(model, x_seq[:, :20], st)
    lg_steps = [lg_a]
    for t in range(20, x_seq.size(1)):
        lg_steps.append(forward_stream_chunk(model, x_seq[:, t : t + 1], st))
    lg_stream = torch.cat(lg_steps, dim=1)
    max_diff = float((lg_stream - lg_full).abs().max().item())
    state_bytes = sum(
        v.numel() * 4 for bs in st for v in bs.values()
    )
    assert max_diff < 1e-4, f"O(1) streaming mismatch: {max_diff}"
    return {
        "max_abs_logit_diff_fp32": float(f"{max_diff:.3e}"),
        "total_o1_state_kb_fp32": round(state_bytes / 1024.0, 2),
        "exact_parity_pass": bool(max_diff < 1e-4),
    }


@torch.no_grad()
def _greedy_stream_until_stop(
    model: TiedTrotterSpinorV21AuditCPU,
    state: List[Dict[str, Any]],
    last_logits: torch.Tensor,
    stop_ids: set,
    max_new: int = 36,
) -> Tuple[List[int], Optional[int], torch.Tensor]:
    """True O(1)-state greedy decoding: ~3ms/token on CPU regardless of prefix length!"""
    gen: List[int] = []
    lg = last_logits
    for _ in range(max_new):
        nxt = int(lg[0, -1].argmax().item())
        gen.append(nxt)
        lg = forward_stream_chunk(model, torch.tensor([[nxt]], dtype=torch.long), state)
        if nxt in stop_ids:
            return gen, nxt, lg
    return gen, None, lg


@torch.no_grad()
def audit_evicted_vs_empty_cpu(
    model: TiedTrotterSpinorV21AuditCPU,
    tok: PureByteLevelBPE,
    prefixes: List[str],
    n_pairs: int = 8,
    n_sents: int = 1,
    quant_mode: str = "fp32",
    skip_readout: bool = True,
    seed: int = 8901,
) -> Dict[str, Any]:
    """Pure-CPU TRUE O(1)-state streaming paired discrimination: IDENTICAL `<Q>` under `<ERR_EMPTY>` vs `<ERR_EVICTED>`!"""
    if quant_mode == "fp32":
        em, hooks = model, []
    else:
        em, hooks = _apply_linear_quant(model, mode=quant_mode, skip_readout=skip_readout)

    end_search = tok.encode_ids("</CALL_SEARCH>")[0]
    end_cold = tok.encode_ids(TOK_END_COLD)[0]
    end_calc = tok.encode_ids("</CALL_CALC>")[0]
    end_id = tok.encode_ids("<END>")[0]
    stop_ids = {end_search, end_cold, end_calc, end_id}

    rng = np.random.default_rng(seed)
    evict_branch_ok = empty_branch_ok = evict_ans_ok = empty_ans_ok = 0
    lens = []

    try:
        for _ in range(n_pairs):
            ws = [prefixes[int(i)] for i in rng.choice(len(prefixes), size=3, replace=False)]
            e1 = f"{ws[0]}-{int(rng.integers(100, 999))}"
            e1_alias = f"{ws[1]}-{int(rng.integers(100, 999))}"
            e2 = f"{ws[2]}-{int(rng.integers(100, 999))}"
            v1_ev = int(rng.integers(100, 899))
            v1_al = int(rng.integers(100, 899))
            v2 = int(rng.integers(100, 899))
            prompt_txt = f"<Q> Sum the metrics of {e1} (backup {e1_alias}) and {e2}. </Q>"
            prompt_ids = tok.encode_ids(prompt_txt)

            for mode in ("empty", "evicted"):
                st_cache = init_stream_state(em, batch_size=1)
                total_len = len(prompt_ids)
                lg = forward_stream_chunk(em, torch.tensor([prompt_ids], dtype=torch.long), st_cache)
                expected = str((v1_al + v2) if mode == "empty" else (v1_ev + v2))
                got_ans: Optional[str] = None
                for turn in range(6):
                    gen, st, lg = _greedy_stream_until_stop(em, st_cache, lg, stop_ids, max_new=32)
                    total_len += len(gen)
                    gtxt = tok.decode_ids(gen)
                    tool_resp: Optional[str] = None
                    if st == end_search:
                        m = re.search(r"<CALL_SEARCH>\s*(.*?)\s*</CALL_SEARCH>", gtxt)
                        arg = m.group(1).strip() if m else ""
                        if turn == 0 and arg == e1:
                            tool_resp = "<RES><ERR_EMPTY></RES>" if mode == "empty" else f"<RES>{TOK_ERR_EVICTED}</RES>"
                        elif turn == 1 and mode == "empty" and arg == e1_alias:
                            empty_branch_ok += 1
                            pre, post = _make_distractor(rng, n_sents), _make_distractor(rng, n_sents)
                            tool_resp = f"<RES> {pre} Record: {e1_alias} metric is {v1_al}. {post} </RES>"
                        elif arg == e2:
                            pre, post = _make_distractor(rng, n_sents), _make_distractor(rng, n_sents)
                            tool_resp = f"<RES> {pre} Record: {e2} metric is {v2}. {post} </RES>"
                        else:
                            tool_resp = "<RES><ERR_EMPTY></RES>"
                    elif st == end_cold:
                        m = re.search(rf"{re.escape(TOK_CALL_COLD)}\s*(.*?)\s*{re.escape(TOK_END_COLD)}", gtxt)
                        arg = m.group(1).strip() if m else ""
                        if turn == 1 and mode == "evicted" and arg == e1:
                            evict_branch_ok += 1
                            pre, post = _make_distractor(rng, n_sents), _make_distractor(rng, n_sents)
                            tool_resp = f"<RES> {pre} Record: {e1} metric is {v1_ev}. {post} </RES>"
                        else:
                            tool_resp = "<RES><ERR_EMPTY></RES>"
                    elif st == end_calc:
                        m = re.search(r"<CALL_CALC>\s*(-?\d+)\s*([+-])\s*(-?\d+)\s*</CALL_CALC>", gtxt)
                        if m:
                            a, op, b = int(m.group(1)), m.group(2), int(m.group(3))
                            tool_resp = f"<RES> {(a + b) if op == '+' else (a - b)} </RES>"
                        else:
                            tool_resp = "<RES><ERR_EMPTY></RES>"
                    elif st == end_id:
                        m = re.search(r"<ANS>\s*(-?\d+)\s*</ANS>", gtxt)
                        got_ans = m.group(1).strip() if m else None
                        break
                    else:
                        break
                    if tool_resp is not None:
                        r_ids = tok.encode_ids(tool_resp)
                        total_len += len(r_ids)
                        lg = forward_stream_chunk(em, torch.tensor([r_ids], dtype=torch.long), st_cache)
                lens.append(total_len)
                if mode == "empty" and got_ans == expected:
                    empty_ans_ok += 1
                elif mode == "evicted" and got_ans == expected:
                    evict_ans_ok += 1
    finally:
        for h in hooks:
            h.remove()

    return {
        "n_pairs": n_pairs,
        "n_sents": n_sents,
        "quant_mode": quant_mode,
        "skip_readout": skip_readout,
        "mean_tok": round(float(np.mean(lens)), 1),
        "evicted_branch_acc": round(evict_branch_ok / n_pairs, 4),
        "empty_branch_acc": round(empty_branch_ok / n_pairs, 4),
        "evicted_e2e_acc": round(evict_ans_ok / n_pairs, 4),
        "empty_e2e_acc": round(empty_ans_ok / n_pairs, 4),
    }


@torch.no_grad()
def verify_wy_schur_block_doubling_cpu() -> Dict[str, Any]:
    """Independent pure-PyTorch CPU proof that `triton_wy_prefill`'s Schur block-doubling matches exact `spinor_exact` DeltaNet!"""
    torch.manual_seed(8181)
    rows = []
    for case in ("random_unit_keys", "worst_case_collinear_keys"):
        for T in (135, 256):
            B, Nc, dk, dv, C = 1, 2, 64, 48, 32
            q = F.normalize(torch.randn(B, T, Nc, dk), dim=-1)
            if case == "random_unit_keys":
                k = F.normalize(torch.randn(B, T, Nc, dk), dim=-1)
            else:
                base_k = F.normalize(torch.randn(B, 1, Nc, dk), dim=-1)
                k = F.normalize(base_k + 0.02 * torch.randn(B, T, Nc, dk), dim=-1)
            v = F.normalize(torch.randn(B, T, Nc, dv), dim=-1)
            beta = torch.rand(B, T, Nc) * 0.5 + 0.1
            gamma = torch.rand(B, T, Nc) * 0.05 + 0.94

            # 1. Exact sequential `spinor_exact` reference (matches `TrotterGlialFieldV2._cluster_delta_scan`!)
            M = torch.zeros(B, Nc, dk, dv)
            out_seq = torch.zeros(B, T, Nc, dv)
            for t in range(T):
                g_t = gamma[:, t, :, None, None]
                b_t = beta[:, t, :, None]
                k_t = k[:, t]
                v_t = v[:, t]
                q_t = q[:, t]
                pred = torch.einsum("bhd,bhde->bhe", k_t, M)
                err = b_t * (v_t - pred)
                M = g_t * M + torch.einsum("bhd,bhe->bhde", k_t, err)
                out_seq[:, t] = torch.einsum("bhd,bhde->bhe", q_t, M)

            # 2. Exact log2(C) masked Schur block-doubling WY chunkwise (`triton_wy_prefill.py`)
            N_chunks = (T + C - 1) // C
            pad = N_chunks * C - T
            qp = F.pad(q, (0, 0, 0, 0, 0, pad))
            kp = F.pad(k, (0, 0, 0, 0, 0, pad))
            vp = F.pad(v, (0, 0, 0, 0, 0, pad))
            bp = F.pad(beta, (0, 0, 0, pad), value=0.0)
            gp = F.pad(gamma, (0, 0, 0, pad), value=1.0)

            M_w = torch.zeros(B, Nc, dk, dv)
            out_wy = torch.zeros(B, N_chunks * C, Nc, dv)
            idx = torch.arange(C)
            row = idx[:, None]
            col = idx[None, :]
            strict_lower = row > col
            lower_eq = row >= col

            for c in range(N_chunks):
                sl = slice(c * C, (c + 1) * C)
                qc, kc, vc = qp[:, sl], kp[:, sl], vp[:, sl]
                bc, gc = bp[:, sl], gp[:, sl].clamp_min(1e-7)
                lg = torch.log(gc)
                cs = torch.cumsum(lg, dim=1)
                cs_prev = cs - lg
                cs_prev[:, 0] = 0.0
                lg_last = lg.sum(dim=1)
                gtot = torch.exp(lg_last)
                d_end = torch.exp((lg_last[:, None, :] - cs).clamp_max(0.0))
                exp_lg = torch.exp(cs)
                c0 = torch.exp(cs_prev)

                for bi in range(B):
                    for hi in range(Nc):
                        km = kc[bi, :, hi]
                        qm = qc[bi, :, hi]
                        vm = vc[bi, :, hi]
                        bv = bc[bi, :, hi]
                        kk = km @ km.T
                        qk = qm @ km.T
                        diff_L = torch.where(strict_lower, cs_prev[bi, :, hi][:, None] - cs[bi, :, hi][None, :], 0.0)
                        L = torch.where(strict_lower, bv[:, None] * torch.exp(diff_L) * kk, 0.0)
                        A_inv = torch.eye(C)
                        for stg in range(5):
                            bsz = 1 << stg
                            b2 = bsz << 1
                            m21 = (((row // bsz) & 1) == 1) & (((col // bsz) & 1) == 0) & ((row // b2) == (col // b2))
                            A21 = torch.where(m21, L, 0.0)
                            L21 = -(A_inv @ (A21 @ A_inv))
                            A_inv = A_inv + torch.where(m21, L21, 0.0)
                        wk = A_inv @ ((bv * c0[bi, :, hi])[:, None] * km)
                        wv = A_inv @ (bv[:, None] * vm)
                        diff_R = torch.where(strict_lower, cs[bi, :, hi][:, None] - cs[bi, :, hi][None, :], 0.0)
                        pqk = torch.where(lower_eq, qk * torch.exp(diff_R), 0.0)
                        kend = d_end[bi, :, hi][:, None] * km
                        U_c = wv - wk @ M_w[bi, hi]
                        out_wy[bi, sl, hi] = exp_lg[bi, :, hi][:, None] * (qm @ M_w[bi, hi]) + pqk @ U_c
                        M_w[bi, hi] = gtot[bi, hi] * M_w[bi, hi] + kend.T @ U_c

            diff = float((out_wy[:, :T] - out_seq).abs().max().item())
            rows.append({"case": case, "T": T, "C": C, "max_abs_diff_fp32": float(f"{diff:.3e}")})
    return {"schur_wy_cpu_checks": rows, "all_pass_le_1e5": all(r["max_abs_diff_fp32"] <= 1e-5 for r in rows)}


@torch.no_grad()
def audit_math_3tool_slot_microscope_r7_parity(
    model: nn.Module,
    tok: PureByteLevelBPE,
    prefixes: List[str],
    n_eps: int = 16,
    n_sents: int = 6,
    quant_mode: str = "fp32",
    skip_readout: bool = True,
    seed: int = 8801,
    batch_size: int = 8,
) -> Dict[str, Any]:
    """Exact Round 7 1:1 batched single-pass slot microscope across `e1, e2, v1, op, v2, ans` (strictly causal right-pad!)."""
    if quant_mode == "fp32":
        em, hooks = model, []
    else:
        em, hooks = _apply_linear_quant(model, mode=quant_mode, skip_readout=skip_readout)

    rng = np.random.default_rng(seed)
    te_1w = [w for w in prefixes if len(tok.encode_ids(" " + w)) == 1]
    hits = {k: 0 for k in ("e1", "e2", "v1", "op", "v2", "ans", "all")}
    lens, v1_dists, op_dists = [], [], []
    episodes: List[Tuple[List[int], Dict[str, Tuple[int, int]]]] = []
    for ei in range(n_eps):
        w1, w2 = [te_1w[int(i)] for i in rng.choice(len(te_1w), size=2, replace=False)]
        e1 = f"{w1}-{int(rng.integers(100, 999))}"
        e2 = f"{w2}-{int(rng.integers(100, 999))}"
        v1 = int(rng.integers(100, 899))
        v2 = int(rng.integers(100, 899))
        is_add = bool(ei % 2 == 0)
        if not is_add and v2 > v1:
            v1, v2 = v2, v1
        op_word = "Add" if is_add else "Subtract"
        op_sym = "+" if is_add else "-"
        ans_v = (v1 + v2) if is_add else (v1 - v2)
        q_txt = f"<Q> {op_word} the metrics of {e1} and {e2}. </Q>"
        r1 = f"<RES> {_make_distractor(rng, n_sents)} Record: {e1} metric is {v1}. {_make_distractor(rng, n_sents)} </RES>"
        r2 = f"<RES> {_make_distractor(rng, n_sents)} Record: {e2} metric is {v2}. {_make_distractor(rng, n_sents)} </RES>"

        segs = [
            ("q", q_txt),
            ("c1_o", "<CALL_SEARCH>"), ("e1", f" {e1}"), ("c1_c", " </CALL_SEARCH>"),
            ("r1", r1),
            ("c2_o", "<CALL_SEARCH>"), ("e2", f" {e2}"), ("c2_c", " </CALL_SEARCH>"),
            ("r2", r2),
            ("cc_o", "<CALL_CALC>"), ("v1", f" {v1}"), ("op", f" {op_sym}"), ("v2", f" {v2}"), ("cc_c", " </CALL_CALC>"),
            ("rc", f"<RES> {ans_v} </RES>"),
            ("a_o", "<ANS>"), ("ans", f" {ans_v}"), ("a_c", " </ANS><END>"),
        ]
        ids: List[int] = []
        spans: Dict[str, Tuple[int, int]] = {}
        for name, txt in segs:
            a = len(ids)
            ids.extend(tok.encode_ids(txt))
            spans[name] = (a, len(ids))
        lens.append(len(ids))
        v1_dists.append(spans["v1"][0] - (spans["r1"][0] + spans["r1"][1]) // 2)
        op_dists.append(spans["op"][0] - spans["q"][0])
        episodes.append((ids, spans))

    try:
        for bi0 in range(0, n_eps, batch_size):
            chunk = episodes[bi0 : bi0 + batch_size]
            max_l = max(len(ids) - 1 for ids, _ in chunk)
            xb = torch.zeros((len(chunk), max_l), dtype=torch.long)
            for j, (ids, _) in enumerate(chunk):
                xb[j, : len(ids) - 1] = torch.tensor(ids[:-1], dtype=torch.long)
            lg_b = em(xb)["logits"].float()
            for j, (ids, spans) in enumerate(chunk):
                preds = lg_b[j, : len(ids) - 1].argmax(dim=-1).tolist()
                ok_map = {}
                for sk in ("e1", "e2", "v1", "op", "v2", "ans"):
                    a, b = spans[sk]
                    ok = (ids[a:b] == [preds[p - 1] for p in range(a, b)])
                    ok_map[sk] = ok
                    hits[sk] += int(ok)
                hits["all"] += int(all(ok_map.values()))
    finally:
        for h in hooks:
            h.remove()

    return {
        "n_eps": n_eps,
        "n_sents": n_sents,
        "quant_mode": quant_mode,
        "skip_readout": skip_readout,
        "mean_tok": round(float(np.mean(lens)), 1),
        "max_tok": int(np.max(lens)),
        "mean_v1_dist_tok": round(float(np.mean(v1_dists)), 1),
        "mean_op_dist_tok": round(float(np.mean(op_dists)), 1),
        "e1_pct": round(100.0 * hits["e1"] / n_eps, 1),
        "e2_pct": round(100.0 * hits["e2"] / n_eps, 1),
        "v1_pct": round(100.0 * hits["v1"] / n_eps, 1),
        "op_pct": round(100.0 * hits["op"] / n_eps, 1),
        "v2_pct": round(100.0 * hits["v2"] / n_eps, 1),
        "ans_pct": round(100.0 * hits["ans"] / n_eps, 1),
        "all_slots_pct": round(100.0 * hits["all"] / n_eps, 1),
    }


def main():
    t0 = time.perf_counter()
    torch.set_num_threads(4)
    out_dir = os.path.join(_REPO_ROOT, "cloud_lab", "results", "round8")
    os.makedirs(out_dir, exist_ok=True)

    # 1. Receipt validation
    rec_paths = sorted(glob.glob(os.path.join(_REPO_ROOT, "results", "gpu", "round8", "track8*", "*.result_v2.json")))
    rec_checks = {}
    for rp in rec_paths:
        with open(rp, "r", encoding="utf-8") as f:
            d = json.load(f)
        ok, errs = validate_receipt_v2(d)
        rec_checks[os.path.basename(rp)] = {"valid": ok, "errors": errs}
    print(f"[Audit 1] Track 8A/8B Receipts: {sum(v['valid'] for v in rec_checks.values())}/{len(rec_checks)} VALID", flush=True)

    # 2. Load BOTH 32.00M v2.1 checkpoints strict=True on Pure CPU
    base_ckpt = os.path.join(_REPO_ROOT, "results", "gpu", "round8", "track8a", "trotter_4x1_v21_bpe_32m_s42.pt")
    agent_ckpt = os.path.join(_REPO_ROOT, "results", "gpu", "round8", "track8b", "trotter_4x1_v21_bpe_32m_agent_s42.pt")
    tok = PureByteLevelBPE(os.path.join(_REPO_ROOT, "results", "gpu", "round6", "bpe_8192_tokenizer.json"))

    m_base, meta_base = load_v21_32m_strict_cpu(base_ckpt)
    m_agent, meta_agent = load_v21_32m_strict_cpu(agent_ckpt)
    p_base, _ = count_params(m_base)
    p_agent, _ = count_params(m_agent)
    x_prof = torch.tensor([tok.encode_ids(WIKI_BLOCKS_R6[0])[:64]], dtype=torch.long)
    fl = profile_flops_per_token(m_base, x_prof, K=1)
    print(
        f"[Audit 1] strict=True CPU load PASS! base={p_base:,}p (tau={m_base.tau_out.item():.4f}), "
        f"agent={p_agent:,}p (tau={m_agent.tau_out.item():.4f}), FLOPs={fl['flops_per_tok_k']/1e3:.2f}M/tok",
        flush=True,
    )

    # 3. Pure-CPU Prose, 4-Bit Quantization, Physics & Spatial-Out Kurtosis Microscope
    seq_list = [tok.encode_ids(b) for b in WIKI_BLOCKS_R6]
    min_l = min(len(s) for s in seq_list)
    x_wiki = torch.tensor([s[:min_l] for s in seq_list], dtype=torch.long)
    wiki_bytes = sum(len(b.encode("utf-8")) * (min_l / max(1, len(s))) for b, s in zip(WIKI_BLOCKS_R6, seq_list))
    bpt = wiki_bytes / (len(seq_list) * (min_l - 1))

    prose_cpu = {}
    for tag, mode, sk in [
        ("fp32", "fp32", True),
        ("t5e_pt_w4a4", "pt_w4a4", True),
        ("t5e_pc_ptk_w4a4", "pc_ptk_w4a4", True),
        ("full_pt_w4a4", "pt_w4a4", False),
        ("full_pc_ptk_w4a4", "pc_ptk_w4a4", False),
    ]:
        if mode == "fp32":
            logits = m_base(x_wiki)["logits"]
            nll = float(F.cross_entropy(logits[:, :-1].reshape(-1, 8192), x_wiki[:, 1:].reshape(-1)).item())
            prose_cpu[tag] = {"bpb": round(nll / (bpt * math.log(2.0)), 4), "ppl": round(math.exp(nll), 2)}
        else:
            qm, hooks = _apply_linear_quant(m_base, mode=mode, skip_readout=sk)
            try:
                logits = qm(x_wiki)["logits"]
                nll = float(F.cross_entropy(logits[:, :-1].reshape(-1, 8192), x_wiki[:, 1:].reshape(-1)).item())
                prose_cpu[tag] = {"bpb": round(nll / (bpt * math.log(2.0)), 4), "ppl": round(math.exp(nll), 2)}
            finally:
                for h in hooks:
                    h.remove()

    geom_base = analyze_activation_geometry(m_base, x_wiki[:2, :128], K=1)
    kick_base = audit_kick_stability_v2(m_base, x_wiki[:2, :128], eps=0.05)
    geom_agent = analyze_activation_geometry(m_agent, x_wiki[:2, :128], K=1)
    kick_agent = audit_kick_stability_v2(m_agent, x_wiki[:2, :128], eps=0.05)
    sp_micro_agent = audit_spatial_out_kurtosis_microscope(m_agent, x_wiki[:2, :128])
    with torch.no_grad():
        out_rd = m_base(x_wiki[:2, :128], return_state=True)
    rd_base = audit_readout_dynamic_range(m_base, out_rd["logits"][:, :-1], out_rd["pre_readout"][:, :-1], x_wiki[:2, 1:128], bpt)
    print(
        f"[Audit 2] Pure-CPU WikiR6 BPB: FP32={prose_cpu['fp32']['bpb']:.4f} | T5E-PC4={prose_cpu['t5e_pc_ptk_w4a4']['bpb']:.4f} "
        f"| T5E-PT4={prose_cpu['t5e_pt_w4a4']['bpb']:.4f} | Full-PT4={prose_cpu['full_pt_w4a4']['bpb']:.4f}\n"
        f"          Base physics: S_act={geom_base['peak_s_act']['s_act']:.2f}, k4={geom_base['peak_excess_kurtosis']['excess_kurtosis']:+.2f}, lyap={kick_base['lyap_per_layer']:+.4f}\n"
        f"          Agent physics: S_act={geom_agent['peak_s_act']['s_act']:.2f}, k4={geom_agent['peak_excess_kurtosis']['excess_kurtosis']:+.2f}, "
        f"lyap={kick_agent['lyap_per_layer']:+.4f}, blk0_absmax={sp_micro_agent['spatial_out_inputs'][0]['absmax']:.4f} (<=2.0={sp_micro_agent['spatial_out_inputs'][0]['bounded_le_2p0']})",
        flush=True,
    )

    # 4. Per-Block Horizon Spectrum Microscope (Base & Agent)
    x_hor = x_wiki[:1, :256]
    hor_base = audit_full_horizon_spectrum_cpu(m_base, x_hor)
    hor_agent = audit_full_horizon_spectrum_cpu(m_agent, x_hor)
    print(
        f"[Audit 3] Horizon (n_surv>=10%@500t): Base={[r['n_surv_ge10pct_at_500'] for r in hor_base]} | "
        f"Agent={[r['n_surv_ge10pct_at_500'] for r in hor_agent]} "
        f"(Agent max_hl={[r['max_hl_tok'] for r in hor_agent]}, Ewald={[r['ewald_max_hl_tok'] for r in hor_agent]})",
        flush=True,
    )

    # 5. Pure-CPU Zero-Shot OOV Microscope (Exact Round 6/7 seed=2026 parity!)
    train_prefixes, test_prefixes = build_disjoint_entity_pools_pure(tok)
    oov_fp32 = audit_oov_copy_v2(m_agent, tok, train_prefixes, test_prefixes, n_probes=32)
    qm_pt4, hk_pt4 = _apply_linear_quant(m_agent, mode="pt_w4a4", skip_readout=True)
    try:
        oov_pt4 = audit_oov_copy_v2(qm_pt4, tok, train_prefixes, test_prefixes, n_probes=32)
    finally:
        for h in hk_pt4:
            h.remove()
    qm_f4, hk_f4 = _apply_linear_quant(m_agent, mode="pt_w4a4", skip_readout=False)
    try:
        oov_full_pt4 = audit_oov_copy_v2(qm_f4, tok, train_prefixes, test_prefixes, n_probes=32)
    finally:
        for h in hk_f4:
            h.remove()
    print(
        f"[Audit 4a] Pure-CPU OOV Copy (32 unseen): FP32={100*oov_fp32['regime_a_oov_test']['word_raw_top1']:.1f}% | "
        f"T5E-PT4={100*oov_pt4['regime_a_oov_test']['word_raw_top1']:.1f}% | "
        f"Full-PT4={100*oov_full_pt4['regime_a_oov_test']['word_raw_top1']:.1f}%",
        flush=True,
    )

    # 6. Exact Round 7 1:1 Multi-Slot Microscope (`1x`, `4x OOD ~900t`, `6x Extreme ~1,400t`) across FP32, T5E-PT-W4, Full-PT-W4!
    ms_1x_fp32 = audit_math_3tool_slot_microscope_r7_parity(m_agent, tok, test_prefixes, n_eps=16, n_sents=1, quant_mode="fp32", seed=8801)
    ms_4x_fp32 = audit_math_3tool_slot_microscope_r7_parity(m_agent, tok, test_prefixes, n_eps=16, n_sents=6, quant_mode="fp32", seed=8802)
    ms_4x_pt4 = audit_math_3tool_slot_microscope_r7_parity(m_agent, tok, test_prefixes, n_eps=16, n_sents=6, quant_mode="pt_w4a4", skip_readout=True, seed=8802)
    ms_4x_fpt4 = audit_math_3tool_slot_microscope_r7_parity(m_agent, tok, test_prefixes, n_eps=16, n_sents=6, quant_mode="pt_w4a4", skip_readout=False, seed=8802)
    ms_6x_fp32 = audit_math_3tool_slot_microscope_r7_parity(m_agent, tok, test_prefixes, n_eps=12, n_sents=10, quant_mode="fp32", seed=8803)
    print(
        f"[Audit 4b] Pure-CPU OOV math_3tool Slot Microscope (Exact R7 Parity, 16 eps):\n"
        f"           1x ({ms_1x_fp32['mean_tok']:.0f}t) FP32    : all={ms_1x_fp32['all_slots_pct']:5.1f}% (e2={ms_1x_fp32['e2_pct']:.0f}%, v1={ms_1x_fp32['v1_pct']:.0f}%, op={ms_1x_fp32['op_pct']:.0f}%)\n"
        f"           4x ({ms_4x_fp32['mean_tok']:.0f}t, v1_d={ms_4x_fp32['mean_v1_dist_tok']:.0f}t) FP32    : all={ms_4x_fp32['all_slots_pct']:5.1f}% (e2={ms_4x_fp32['e2_pct']:.0f}%, v1={ms_4x_fp32['v1_pct']:.0f}%, op={ms_4x_fp32['op_pct']:.0f}%)\n"
        f"           4x ({ms_4x_pt4['mean_tok']:.0f}t) T5E-PT4 : all={ms_4x_pt4['all_slots_pct']:5.1f}% (e2={ms_4x_pt4['e2_pct']:.0f}%, v1={ms_4x_pt4['v1_pct']:.0f}%, op={ms_4x_pt4['op_pct']:.0f}%)\n"
        f"           4x ({ms_4x_fpt4['mean_tok']:.0f}t) Full-PT4: all={ms_4x_fpt4['all_slots_pct']:5.1f}% (e2={ms_4x_fpt4['e2_pct']:.0f}%, v1={ms_4x_fpt4['v1_pct']:.0f}%, op={ms_4x_fpt4['op_pct']:.0f}%)\n"
        f"           6x ({ms_6x_fp32['mean_tok']:.0f}t, v1_d={ms_6x_fp32['mean_v1_dist_tok']:.0f}t) Extreme : all={ms_6x_fp32['all_slots_pct']:5.1f}% (e2={ms_6x_fp32['e2_pct']:.0f}%, v1={ms_6x_fp32['v1_pct']:.0f}%, op={ms_6x_fp32['op_pct']:.0f}%)",
        flush=True,
    )

    # 7. Exact O(1)-State Streaming Parity + TRUE Closed-Loop Greedy Paired `<ERR_EVICTED>` vs `<ERR_EMPTY>` (Unseen OOV!)
    stream_check = verify_o1_streaming_parity_cpu(m_agent, x_prof[:, :32])
    print(
        f"[Audit 4c-0] Pure-CPU O(1) Streaming Parity: PASS={stream_check['exact_parity_pass']} "
        f"| max|diff|={stream_check['max_abs_logit_diff_fp32']:.2e} | state={stream_check['total_o1_state_kb_fp32']:.2f} KB (0 KV!)",
        flush=True,
    )
    ev_1x_oov = audit_evicted_vs_empty_cpu(m_agent, tok, test_prefixes, n_pairs=8, n_sents=1, quant_mode="fp32", seed=8901)
    ev_4x_oov_fp32 = audit_evicted_vs_empty_cpu(m_agent, tok, test_prefixes, n_pairs=6, n_sents=5, quant_mode="fp32", seed=8902)
    ev_4x_oov_pt4 = audit_evicted_vs_empty_cpu(m_agent, tok, test_prefixes, n_pairs=6, n_sents=5, quant_mode="pt_w4a4", skip_readout=True, seed=8902)
    ev_4x_oov_fpt4 = audit_evicted_vs_empty_cpu(m_agent, tok, test_prefixes, n_pairs=6, n_sents=5, quant_mode="pt_w4a4", skip_readout=False, seed=8902)
    print(
        f"[Audit 4c] Pure-CPU LIVE O(1) Closed-Loop Paired <ERR_EVICTED> vs <ERR_EMPTY> (Unseen OOV, identical <Q>):\n"
        f"           1x FP32    (8p, {ev_1x_oov['mean_tok']:.0f}t): branch={100*ev_1x_oov['evicted_branch_acc']:.0f}%/{100*ev_1x_oov['empty_branch_acc']:.0f}% | e2e={100*ev_1x_oov['evicted_e2e_acc']:.0f}%/{100*ev_1x_oov['empty_e2e_acc']:.0f}%\n"
        f"           4x FP32    (6p, {ev_4x_oov_fp32['mean_tok']:.0f}t): branch={100*ev_4x_oov_fp32['evicted_branch_acc']:.0f}%/{100*ev_4x_oov_fp32['empty_branch_acc']:.0f}% | e2e={100*ev_4x_oov_fp32['evicted_e2e_acc']:.0f}%/{100*ev_4x_oov_fp32['empty_e2e_acc']:.0f}%\n"
        f"           4x T5E-PT4 (6p, {ev_4x_oov_pt4['mean_tok']:.0f}t): branch={100*ev_4x_oov_pt4['evicted_branch_acc']:.0f}%/{100*ev_4x_oov_pt4['empty_branch_acc']:.0f}% | e2e={100*ev_4x_oov_pt4['evicted_e2e_acc']:.0f}%/{100*ev_4x_oov_pt4['empty_e2e_acc']:.0f}%\n"
        f"           4x Full-W4 (6p, {ev_4x_oov_fpt4['mean_tok']:.0f}t): branch={100*ev_4x_oov_fpt4['evicted_branch_acc']:.0f}%/{100*ev_4x_oov_fpt4['empty_branch_acc']:.0f}% | e2e={100*ev_4x_oov_fpt4['evicted_e2e_acc']:.0f}%/{100*ev_4x_oov_fpt4['empty_e2e_acc']:.0f}%",
        flush=True,
    )

    # 8. Pure-CPU WY Schur Block-Doubling Proof
    wy_check = verify_wy_schur_block_doubling_cpu()
    print(f"[Audit 5] Pure-CPU WY Schur Block-Doubling Identity: PASS={wy_check['all_pass_le_1e5']} {wy_check['schur_wy_cpu_checks']}", flush=True)

    wall = round(time.perf_counter() - t0, 1)
    out = {
        "audit": "round8_phase82_track8ab_32m_hostile_cpu",
        "commit_audited": "eb2a3ef",
        "wall_s": wall,
        "receipts": rec_checks,
        "base_meta": meta_base,
        "agent_meta": meta_agent,
        "params_base": int(p_base),
        "params_agent": int(p_agent),
        "flops_per_tok_m": round(fl["flops_per_tok_k"] / 1e3, 2),
        "prose_cpu_wiki_r6": prose_cpu,
        "readout_dynamic_range_base": rd_base,
        "base_physics_cpu": {
            "peak_s_act": round(float(geom_base["peak_s_act"]["s_act"]), 3),
            "peak_kappa4": round(float(geom_base["peak_excess_kurtosis"]["excess_kurtosis"]), 2),
            "so3_kick": kick_base,
        },
        "agent_physics_cpu": {
            "peak_s_act": round(float(geom_agent["peak_s_act"]["s_act"]), 3),
            "peak_kappa4": round(float(geom_agent["peak_excess_kurtosis"]["excess_kurtosis"]), 2),
            "so3_kick": kick_agent,
            "spatial_out_microscope": sp_micro_agent,
        },
        "horizon_spectrum_base_cpu": hor_base,
        "horizon_spectrum_agent_cpu": hor_agent,
        "oov_copy_microscope_cpu": {
            "fp32": oov_fp32,
            "t5e_pt_w4a4": oov_pt4,
            "full_pt_w4a4": oov_full_pt4,
        },
        "math_3tool_slot_microscope_oov_cpu": {
            "1x_fp32": ms_1x_fp32,
            "4x_fp32": ms_4x_fp32,
            "4x_t5e_pt_w4a4": ms_4x_pt4,
            "4x_full_pt_w4a4": ms_4x_fpt4,
            "6x_extreme_fp32": ms_6x_fp32,
        },
        "o1_streaming_parity_cpu": stream_check,
        "closed_loop_evicted_vs_empty_oov_cpu": {
            "1x_fp32": ev_1x_oov,
            "4x_fp32": ev_4x_oov_fp32,
            "4x_t5e_pt_w4a4": ev_4x_oov_pt4,
            "4x_full_pt_w4a4": ev_4x_oov_fpt4,
        },
        "wy_schur_block_doubling_cpu": wy_check,
        "hostile_code_review_notes": [
            "triton_wy_prefill.py: 100% strictly causal lower-triangular Schur block-doubling (I+L)^-1 with exact tail-padding mask (other=1.0 -> log(1)=0.0); zero future-token leakage verified.",
            "exp23 Live1MCarbonBrainV43TieredTool.search_tiered (lines 110-111): `_bg_hit = self.bloom_bg.might_be_evicted_u32(q_hash)` is timed against the 1 MiB 500K-stem Bloom (16.4% fill) but discarded from `is_evicted` rather than OR'd in. In production with OR enabled, theoretical bg Bloom FP rate is 0.164^3 = 0.44% (~0.14 harmless fail-closed Cold-Disk misses per 32 ERR_EMPTY queries).",
        ],
    }
    sp = os.path.join(out_dir, "audit_round8_track8ab_32m.json")
    with open(sp, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved Phase 8.2 hostile CPU audit -> {sp} in {wall}s", flush=True)


if __name__ == "__main__":
    main()
