"""
Round 6 Independent Hostile-Referee CPU Audit of Local PC `692c17f` (`32.00M` `V=8,192` Tied BPE
Track 6A + Track 6B Live Tool-Agent + `CarbonBrain v4 p99.5`).

Zero `gpu_lab` imports, zero Triton, zero `torch.jit.script`, zero external `tokenizers` dependency!
Performs five independent pure-PyTorch CPU audits on ALL FOUR pushed `32.00M` checkpoints:
  1. Schema v2.0 validation of all 12 pushed `692c17f` receipts + tokenizer SHA-256 verification.
  2. Exact `strict=True` checkpoint loading, `32.00M` param parity, tied-weight verification, and FLOPs/tok.
  3. Held-out WikiText-register `V=8,192` BPE evaluation (`FP32`, Track 5E Boundary `PT-W4A4` & `PC/PTk-W4A4`,
     Full-Linear `PT-W4A4` & `PC/PTk-W4A4`, symmetric Linear-Only contract), activation geometry (`S_act`,
     `S_resid`, `kappa_4`), and `SO(3)` kick contraction (`eps=0.05`, `lyap/layer`, `sphere_norm_drift`) in
     BOTH `FP32` and `T5E-PT-W4A4`.
  4. Forensic Root-Cause Diagnosis #1 (`V=8,192` Tied-Readout Dynamic-Range Bottleneck):
     - Pre-readout vector norm (`||s||_2 = sqrt(H)` vs `||RMSNorm(h)*gamma||_2`), `embed.weight` row norms,
       logit std/entropy, effective rank, and post-hoc optimal temperature `tau*` sweep.
  5. Forensic Root-Cause Diagnosis #2 (Track 6B Regime A `7.0%` Zero-Shot OOV Copy Bottleneck):
     - Direct side-by-side microscope on `trotter_4x1_bpe_32m_agent` vs `alibi_gpt_bpe_32m_agent` across
       Regime B (in-vocab `train_prefixes`) vs Regime A (zero-shot OOV `test_prefixes`):
       * Exact Top-1 / Top-5 / Mean-Rank on word & 3-digit ID
       * Cosine similarity `cos(s_out, E[w_true])` vs `cos(s_out, E[w_pred])`
       * `||E[w_train]||` vs `||E[w_test]||` and `bias[w_train]` vs `bias[w_test]` fine-tuning skew check
       * Counterfactual bias-zeroing & unit-norm-E cosine readout test (isolating readout skew vs
         body `d_k=16, d_v=12` associative-rank / `tanh` projection loss!)
       * Layer-by-layer Cluster-Delta `beta`/`gamma` gates, `M` state norms, and `qkv_proj` singular spectra.

Outputs:
  `cloud_lab/results/round6/audit_round6_bpe32m.json`
"""

from __future__ import annotations
import copy
import glob
import hashlib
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

from models import (  # noqa: E402
    bound_field_so3,
    cayley_rotate_s2,
    count_params,
    llg_angular_velocity,
    normalize_s2,
)
from cloud_lab.audit_round4_smoothquant import (  # noqa: E402
    sym_quant_per_out_channel,
    sym_quant_per_tensor,
    sym_quant_per_token,
)
from cloud_lab.audit_round5_trotter28m import (  # noqa: E402
    TrotterSpinorBlock28MCPU,
)
from cloud_lab.baselines_spec import ALiBiNoPETransformerModel  # noqa: E402
from cloud_lab.exp12_quant_lyapunov_theory import analyze_activation_geometry  # noqa: E402
from cloud_lab.exp14_stacked_loop_flop_parity import profile_flops_per_token  # noqa: E402
from cloud_lab.receipt_v2 import validate_receipt_v2  # noqa: E402


# =============================================================================
# 1. Pure-Python ByteLevel BPE Loader (exact parity with HF `tokenizers` JSON!)
# =============================================================================

def _gpt2_bytes_to_unicode() -> Tuple[Dict[int, str], Dict[str, int]]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    b2u = {b: chr(c) for b, c in zip(bs, cs)}
    u2b = {v: k for k, v in b2u.items()}
    return b2u, u2b


class PureByteLevelBPE:
    """Zero-dependency pure-Python loader for HuggingFace ByteLevel BPE `tokenizer.json`."""

    # Standard GPT-2 pre-tokenization pattern (ASCII-safe equivalent for English WikiText & tool traces)
    _PAT = re.compile(
        r"""'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-zÀ-ÖØ-öø-ÿ]+| ?[0-9]+| ?[^\sA-Za-zÀ-ÖØ-öø-ÿ0-9]+|\s+(?!\S)|\s+"""
    )

    def __init__(self, json_path: str):
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.vocab: Dict[str, int] = dict(data["model"]["vocab"])
        self.id_to_tok: Dict[int, str] = {int(v): k for k, v in self.vocab.items()}
        self.added_tokens: Dict[str, int] = {}
        for at in data.get("added_tokens", []):
            tok_s = str(at["content"])
            tid = int(at["id"])
            self.added_tokens[tok_s] = tid
            self.vocab[tok_s] = tid
            self.id_to_tok[tid] = tok_s

        # Longest-first special-token regex splitter
        if self.added_tokens:
            escaped = sorted(self.added_tokens.keys(), key=len, reverse=True)
            self._special_re = re.compile("(" + "|".join(re.escape(s) for s in escaped) + ")")
        else:
            self._special_re = None

        self.bpe_ranks: Dict[Tuple[str, str], int] = {}
        for rank, pair in enumerate(data["model"]["merges"]):
            if isinstance(pair, list):
                self.bpe_ranks[(pair[0], pair[1])] = rank
            else:
                a, b = pair.split(" ", 1)
                self.bpe_ranks[(a, b)] = rank

        self.b2u, self.u2b = _gpt2_bytes_to_unicode()
        self._cache: Dict[str, List[str]] = {}

    def get_vocab(self) -> Dict[str, int]:
        return self.vocab

    def token_to_id(self, tok: str) -> int:
        return self.vocab[tok]

    def _bpe(self, token: str) -> List[str]:
        if token in self._cache:
            return self._cache[token]
        word = tuple(token)
        if len(word) <= 1:
            res = list(word)
            self._cache[token] = res
            return res
        while True:
            best_pair = None
            best_rank = 10**9
            for i in range(len(word) - 1):
                p = (word[i], word[i + 1])
                r = self.bpe_ranks.get(p)
                if r is not None and r < best_rank:
                    best_rank = r
                    best_pair = p
            if best_pair is None:
                break
            a, b = best_pair
            new_word = []
            i = 0
            n = len(word)
            while i < n:
                if i < n - 1 and word[i] == a and word[i + 1] == b:
                    new_word.append(a + b)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = tuple(new_word)
            if len(word) == 1:
                break
        res = list(word)
        self._cache[token] = res
        return res

    def encode_ids(self, text: str) -> List[int]:
        parts = self._special_re.split(text) if self._special_re is not None else [text]
        out: List[int] = []
        for part in parts:
            if not part:
                continue
            if part in self.added_tokens:
                out.append(self.added_tokens[part])
                continue
            for m in self._PAT.findall(part):
                u = "".join(self.b2u[b] for b in m.encode("utf-8"))
                for piece in self._bpe(u):
                    out.append(self.vocab[piece])
        return out

    def decode_ids(self, ids: List[int]) -> str:
        chunks: List[str] = []
        byte_buf = bytearray()
        for tid in ids:
            tok = self.id_to_tok[int(tid)]
            if tok in self.added_tokens:
                if byte_buf:
                    chunks.append(byte_buf.decode("utf-8", errors="replace"))
                    byte_buf.clear()
                chunks.append(tok)
            else:
                for ch in tok:
                    byte_buf.append(self.u2b[ch])
        if byte_buf:
            chunks.append(byte_buf.decode("utf-8", errors="replace"))
        return "".join(chunks)


def build_disjoint_entity_pools_pure(tok: PureByteLevelBPE) -> Tuple[List[str], List[str]]:
    """Exact replica of `gpu_lab/exp19_round6_track6b_tool_agent_32m.py:build_disjoint_entity_pools`."""
    vocab = tok.get_vocab()
    words = []
    for t_str, tid in vocab.items():
        if tid < 16:
            continue
        if t_str.startswith("Ġ"):
            w = t_str[1:]
            if 4 <= len(w) <= 10 and w.isascii() and w.isalpha():
                w_cap = w[0].upper() + w[1:].lower()
                if len(tok.encode_ids(" " + w_cap)) <= 2:
                    words.append(w_cap)
    words = sorted(set(words))
    rng = np.random.default_rng(6019)
    perm = rng.permutation(len(words))
    split = int(0.80 * len(words))
    train_w = [words[int(i)] for i in perm[:split]]
    test_w = [words[int(i)] for i in perm[split:]]
    return train_w, test_w


# =============================================================================
# 2. Pure-PyTorch CPU `strict=True` Mirrors of 32.00M BPE Models
# =============================================================================

class TiedTrotterSpinor32MCPU(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        n_heads: int,
        d_ff: int,
        layer_splits: List[Tuple[int, int, int]],
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.n_heads = n_heads
        self.d_model = 3 * n_heads
        self.layer_splits = list(layer_splits)
        self.n_layers = len(layer_splits)
        self.K_per_layer = 1
        self.embed = nn.Embedding(vocab_size, self.d_model)
        self.blocks = nn.ModuleList([
            TrotterSpinorBlock28MCPU(
                n_heads, d_ff, sp, cluster_g=4, d_k=16, lam_min=0.05, dt=0.55, h_max=4.0, spatial_bound=2.0
            )
            for sp in layer_splits
        ])
        self.readout = nn.Linear(self.d_model, vocab_size)
        self.readout.weight = self.embed.weight

    def forward(
        self,
        tokens: torch.Tensor,
        K: Optional[int] = None,
        return_state: bool = False,
    ) -> Dict[str, torch.Tensor]:
        B, T = tokens.shape
        kt = self.K_per_layer if K is None else int(K)
        h_emb = self.embed(tokens).reshape(B, T, self.n_heads, 3)
        s = normalize_s2(h_emb)
        h_last = h_emb
        for idx, blk in enumerate(self.blocks):
            h_anc = h_emb if idx == 0 else s
            for _ in range(kt):
                s, h_last = blk.step_tick(s, h_anc)
        s_flat = s.reshape(B, T, self.d_model)
        out: Dict[str, torch.Tensor] = {"logits": self.readout(s_flat)}
        if return_state:
            out["state"] = s
            out["pre_readout"] = s_flat
            out["h_last"] = h_last
            out["h_ext"] = h_emb
        return out


class TiedALiBiGPT32MCPU(ALiBiNoPETransformerModel):
    def __init__(self, vocab_size: int = 8192, d_model: int = 768, n_heads: int = 12, d_ff: int = 834, K: int = 6):
        super().__init__(
            vocab_size=vocab_size,
            num_classes=vocab_size,
            d_model=d_model,
            n_heads=n_heads,
            d_ff=d_ff,
            K=K,
            pos_mode="alibi",
            looped=False,
            causal=True,
            pool_mode="seq",
        )
        self.readout.weight = self.embed.weight

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        K: Optional[int] = None,
        query_pos: Optional[torch.Tensor] = None,
        return_state: bool = False,
        init_perturb: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        h0 = self.embed(x)
        h = h0 if init_perturb is None else (h0 + init_perturb)
        for layer in self.layers:
            h = layer(h, mask=mask)
        h_norm = self.final_norm(h)
        out: Dict[str, torch.Tensor] = {"logits": self.readout(h_norm)}
        if return_state:
            out["state"] = h
            out["pre_readout"] = h_norm
            out["h_ext"] = h0
        return out


CKPT_SPECS = {
    "trotter_4x1_bpe_32m": dict(
        path="results/gpu/round6/track6a/trotter_4x1_bpe_32m_s42.pt",
        kind="trotter",
        n_heads=288,
        d_ff=953,
        layer_splits=[(64, 224, 0), (64, 224, 0), (48, 192, 48), (64, 224, 0)],
    ),
    "trotter_6x1_bpe_32m": dict(
        path="results/gpu/round6/track6a/trotter_6x1_bpe_32m_s42.pt",
        kind="trotter",
        n_heads=240,
        d_ff=791,
        layer_splits=[(48, 192, 0), (48, 192, 0), (32, 160, 48), (48, 192, 0), (32, 160, 48), (48, 192, 0)],
    ),
    "trotter_4x1_bpe_32m_agent": dict(
        path="results/gpu/round6/track6b/trotter_4x1_bpe_32m_agent_s42.pt",
        kind="trotter",
        n_heads=288,
        d_ff=953,
        layer_splits=[(64, 224, 0), (64, 224, 0), (48, 192, 48), (64, 224, 0)],
    ),
    "alibi_gpt_bpe_32m_agent": dict(
        path="results/gpu/round6/track6b/alibi_gpt_bpe_32m_agent_s42.pt",
        kind="alibi",
        d_model=768,
        n_heads=12,
        d_ff=834,
        K=6,
    ),
}


def load_bpe_32m_strict(name: str) -> Tuple[nn.Module, Dict[str, Any]]:
    spec = CKPT_SPECS[name]
    abs_p = os.path.join(_REPO_ROOT, spec["path"])
    raw = torch.load(abs_p, map_location="cpu", weights_only=True)
    sd = raw["state_dict"]
    sd_fp32 = {k: (v.float() if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in sd.items()}
    tied_diff = float((sd_fp32["embed.weight"] - sd_fp32["readout.weight"]).abs().max().item())

    if spec["kind"] == "trotter":
        model: nn.Module = TiedTrotterSpinor32MCPU(
            vocab_size=8192,
            n_heads=spec["n_heads"],
            d_ff=spec["d_ff"],
            layer_splits=spec["layer_splits"],
        )
    else:
        model = TiedALiBiGPT32MCPU(
            vocab_size=8192,
            d_model=spec["d_model"],
            n_heads=spec["n_heads"],
            d_ff=spec["d_ff"],
            K=spec["K"],
        )
    model.load_state_dict(sd_fp32, strict=True)
    model.readout.weight = model.embed.weight
    model.eval()
    n_params, _ = count_params(model)
    meta = {
        "ckpt_path": spec["path"],
        "strict_load": True,
        "params": int(n_params),
        "ckpt_recorded_params": int(raw.get("params", -1)),
        "tied_weight_max_diff": tied_diff,
    }
    return model, meta


# =============================================================================
# 3. Symmetric Linear-Only W4A4 Simulator (Exact Parity with SM89 `convert_bpe_to_sm89`)
# =============================================================================

@torch.no_grad()
def eval_linear_only_quant(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    bytes_per_tok: float,
    mode: str,
    skip_readout: bool,
) -> Dict[str, Any]:
    """Evaluate exact Linear-Only quantization (keeping depthwise Conv1d in FP32 symmetrically)."""
    m = copy.deepcopy(model).eval()
    hooks = []

    if mode != "fp32":
        for name, mod in m.named_modules():
            if isinstance(mod, nn.Linear):
                is_boundary = (name == "readout" or name.endswith(".readout"))
                if skip_readout and is_boundary:
                    continue
                if mode == "pt_w4a4":
                    mod.weight = nn.Parameter(sym_quant_per_tensor(mod.weight.detach(), bits=4), requires_grad=False)
                    hooks.append(
                        mod.register_forward_pre_hook(
                            lambda _m, inp: (sym_quant_per_tensor(inp[0], bits=4),) + inp[1:]
                        )
                    )
                elif mode == "pc_ptk_w4a4":
                    mod.weight = nn.Parameter(sym_quant_per_out_channel(mod.weight.detach(), bits=4), requires_grad=False)
                    hooks.append(
                        mod.register_forward_pre_hook(
                            lambda _m, inp: (sym_quant_per_token(inp[0], bits=4),) + inp[1:]
                        )
                    )
                else:
                    raise ValueError(mode)

    try:
        out = m(x, return_state=True)
        logits = out["logits"].float()
    finally:
        for h in hooks:
            h.remove()

    half = x.shape[1] // 2
    nll = float(F.cross_entropy(logits[:, half:].reshape(-1, logits.shape[-1]), y[:, half:].reshape(-1)).item())
    bpb = nll / (math.log(2.0) * bytes_per_tok)
    ppl = math.exp(min(nll, 20.0))
    return {
        "nll": round(nll, 5),
        "ppl": round(ppl, 2),
        "bpb": round(bpb, 4),
        "_logits": logits,
        "_pre_readout": out["pre_readout"].float(),
    }


@torch.no_grad()
def audit_kick_stability_bpe(
    model: TiedTrotterSpinor32MCPU,
    tokens: torch.Tensor,
    eps: float = 0.05,
    t5e_pt_w4: bool = False,
) -> Dict[str, Any]:
    """Measure exact (S^2)^H sphere-norm drift and SO(3) kick decay in FP32 or T5E-PT-W4A4."""
    m = copy.deepcopy(model).eval()
    hooks = []
    if t5e_pt_w4:
        for name, mod in m.named_modules():
            if isinstance(mod, nn.Linear) and name != "readout" and not name.endswith(".readout"):
                mod.weight = nn.Parameter(sym_quant_per_tensor(mod.weight.detach(), bits=4), requires_grad=False)
                hooks.append(
                    mod.register_forward_pre_hook(
                        lambda _m, inp: (sym_quant_per_tensor(inp[0], bits=4),) + inp[1:]
                    )
                )
    try:
        B, T = tokens.shape
        h_emb = m.embed(tokens).reshape(B, T, m.n_heads, 3)
        s0 = normalize_s2(h_emb)
        gen = torch.Generator().manual_seed(2026)
        noise = torch.randn(s0.shape, generator=gen) * eps
        s0_k = normalize_s2(s0 + noise)
        d0 = float((s0_k - s0).norm(dim=-1).mean().item())

        s_a, s_b = s0.clone(), s0_k.clone()
        layer_ratios = []
        max_norm_drift = 0.0
        for idx, blk in enumerate(m.blocks):
            h_anc_a = h_emb if idx == 0 else s_a
            h_anc_b = h_emb if idx == 0 else s_b
            s_a, _ = blk.step_tick(s_a, h_anc_a)
            s_b, _ = blk.step_tick(s_b, h_anc_b)
            max_norm_drift = max(max_norm_drift, float((s_a.norm(dim=-1) - 1.0).abs().max().item()))
            dk = float((s_b - s_a).norm(dim=-1).mean().item())
            layer_ratios.append(round(dk / max(d0, 1e-9), 4))
    finally:
        for h in hooks:
            h.remove()

    final_ratio = layer_ratios[-1]
    lyap = math.log(max(final_ratio, 1e-9)) / float(m.n_layers)
    return {
        "sphere_norm_drift": float(f"{max_norm_drift:.3e}"),
        "kick_ratios_by_layer": layer_ratios,
        "kick_final_ratio": round(final_ratio, 4),
        "lyap_per_layer": round(lyap, 4),
    }


# =============================================================================
# 4. Forensic Root-Cause #1: Tied-Readout Dynamic-Range & Temperature Audit
# =============================================================================

@torch.no_grad()
def audit_readout_dynamic_range(
    model: nn.Module,
    logits: torch.Tensor,
    pre_readout: torch.Tensor,
    y: torch.Tensor,
    bytes_per_tok: float,
) -> Dict[str, Any]:
    """Quantify pre-readout norm, embed norm, logit range, effective rank, and post-hoc optimal tau*."""
    half = y.shape[1] // 2
    lg_h = logits[:, half:].reshape(-1, logits.shape[-1])
    y_h = y[:, half:].reshape(-1)
    pr_h = pre_readout[:, half:].reshape(-1, pre_readout.shape[-1])

    E = model.embed.weight.detach().float()
    b = model.readout.bias.detach().float()
    e_norms = E.norm(dim=-1)
    pr_norms = pr_h.norm(dim=-1)

    # Effective rank of pre-readout activations (via centered SVD of sample)
    pr_centered = pr_h - pr_h.mean(dim=0, keepdim=True)
    sv = torch.linalg.svdvals(pr_centered)
    p_sv = (sv.pow(2) / sv.pow(2).sum().clamp_min(1e-12)).clamp_min(1e-12)
    eff_rank_act = float(torch.exp(-(p_sv * p_sv.log()).sum()).item())

    # Effective rank of tied embedding matrix E
    sv_e = torch.linalg.svdvals(E)
    p_e = (sv_e.pow(2) / sv_e.pow(2).sum().clamp_min(1e-12)).clamp_min(1e-12)
    eff_rank_emb = float(torch.exp(-(p_e * p_e.log()).sum()).item())

    # Logit statistics & Shannon entropy
    probs = F.softmax(lg_h, dim=-1)
    ent = float(-(probs * probs.clamp_min(1e-12).log()).sum(dim=-1).mean().item())
    top2 = lg_h.topk(2, dim=-1).values
    margin_12 = float((top2[:, 0] - top2[:, 1]).mean().item())

    # Post-hoc temperature sweep on `dot = s @ E.T` (`logits_tau = tau * (lg_h - b) + b`)
    dot_h = lg_h - b[None, :]
    base_nll = float(F.cross_entropy(lg_h, y_h).item())
    best_tau = 1.0
    best_nll = base_nll
    tau_curve: Dict[str, float] = {}
    for tau in [0.7, 0.85, 1.0, 1.15, 1.3, 1.5, 1.75, 2.0, 2.5]:
        nll_t = float(F.cross_entropy(tau * dot_h + b[None, :], y_h).item())
        tau_curve[f"{tau:.2f}"] = round(nll_t / (math.log(2.0) * bytes_per_tok), 4)
        if nll_t < best_nll:
            best_nll = nll_t
            best_tau = tau
    # Fine grid around best_tau
    for tau in np.linspace(max(0.5, best_tau - 0.25), best_tau + 0.25, 21):
        nll_t = float(F.cross_entropy(float(tau) * dot_h + b[None, :], y_h).item())
        if nll_t < best_nll:
            best_nll = nll_t
            best_tau = float(tau)

    # Also check affine (tau * dot + b_scale * b) vs pure tau
    base_bpb = base_nll / (math.log(2.0) * bytes_per_tok)
    best_bpb = best_nll / (math.log(2.0) * bytes_per_tok)

    return {
        "pre_readout_l2_mean": round(float(pr_norms.mean().item()), 3),
        "pre_readout_rms_per_coord": round(float(pr_h.pow(2).mean().sqrt().item()), 4),
        "embed_row_l2_mean": round(float(e_norms.mean().item()), 4),
        "embed_row_l2_std": round(float(e_norms.std().item()), 4),
        "embed_row_l2_p10_p90": [
            round(float(torch.quantile(e_norms, 0.10).item()), 4),
            round(float(torch.quantile(e_norms, 0.90).item()), 4),
        ],
        "max_dot_envelope": round(float(pr_norms.mean().item() * e_norms.mean().item()), 2),
        "logit_std": round(float(lg_h.std().item()), 3),
        "logit_absmax": round(float(lg_h.abs().max().item()), 3),
        "logit_top1_top2_margin": round(margin_12, 3),
        "pred_entropy_nats": round(ent, 3),
        "eff_rank_pre_readout": round(eff_rank_act, 1),
        "eff_rank_embed": round(eff_rank_emb, 1),
        "base_bpb": round(base_bpb, 4),
        "posthoc_opt_tau": round(best_tau, 3),
        "posthoc_opt_bpb": round(best_bpb, 4),
        "posthoc_tau_delta_bpb": round(best_bpb - base_bpb, 4),
        "tau_bpb_curve": tau_curve,
    }


# =============================================================================
# 5. Forensic Root-Cause #2: Track 6B Regime A (OOV Word) vs Regime B Microscope
# =============================================================================

@torch.no_grad()
def audit_oov_copy_microscope(
    model: nn.Module,
    tok: PureByteLevelBPE,
    train_prefixes: List[str],
    test_prefixes: List[str],
    is_trotter: bool,
    n_probes: int = 32,
) -> Dict[str, Any]:
    """Forensically isolate WHY `trotter_4x1_bpe_32m_agent` got 7.0% on Regime A OOV words vs 94.5% on Regime B!

    Tests THREE exact decompositions at the `<CALL_SEARCH> {W}-{NNN}` copy boundary:
      (1) Raw standard readout: `logits = s @ E.T + b`
      (2) Zero-bias readout: `logits = s @ E.T` (removes any train-vs-test bias skew!)
      (3) Unit-norm cosine readout: `logits = cos(s, E)` (removes BOTH `bias` AND `||E[w]||` row-norm skew!)
    Also measures:
      - `||E[w_train]||` vs `||E[w_test]||` and `bias[w_train]` vs `bias[w_test]`
      - Exact cosine similarity `cos(s_out, E[w_true])` vs `cos(s_out, E[w_pred])`
      - Exact Top-1 / Top-5 / Median-Rank of true word token AND 3-digit ID tokens!
      - On `TrotterSpinor`: Cluster-Delta `beta`/`gamma` gate means & `qkv_proj` singular value rank.
    """
    E = model.embed.weight.detach().float()
    b = model.readout.bias.detach().float()
    E_unit = F.normalize(E, dim=-1, eps=1e-8)

    # First-token IDs for all single-token capitalized train & test prefixes
    def _first_word_tids(words: List[str]) -> Tuple[List[str], List[int]]:
        ws, tids = [], []
        for w in words:
            ids = tok.encode_ids(" " + w)
            if len(ids) == 1:
                ws.append(w)
                tids.append(ids[0])
        return ws, tids

    tr_1w, tr_tids = _first_word_tids(train_prefixes)
    te_1w, te_tids = _first_word_tids(test_prefixes)

    tr_t = torch.tensor(tr_tids, dtype=torch.long)
    te_t = torch.tensor(te_tids, dtype=torch.long)
    emb_skew = {
        "n_single_tok_train": len(tr_1w),
        "n_single_tok_test": len(te_1w),
        "train_embed_norm_mean": round(float(E[tr_t].norm(dim=-1).mean().item()), 4),
        "test_embed_norm_mean": round(float(E[te_t].norm(dim=-1).mean().item()), 4),
        "norm_ratio_train_over_test": round(
            float(E[tr_t].norm(dim=-1).mean().item() / E[te_t].norm(dim=-1).mean().item()), 4
        ),
        "train_bias_mean": round(float(b[tr_t].mean().item()), 4),
        "test_bias_mean": round(float(b[te_t].mean().item()), 4),
        "bias_diff_train_minus_test": round(float((b[tr_t].mean() - b[te_t].mean()).item()), 4),
    }

    rng = np.random.default_rng(2026)

    def _run_regime(words: List[str], label: str) -> Dict[str, Any]:
        idxs = rng.choice(len(words), size=min(n_probes, len(words)), replace=False)
        raw_top1 = raw_top5 = nobias_top1 = cos_top1 = cos_top5 = 0
        digit_exact = 0
        ranks_raw: List[int] = []
        ranks_cos: List[int] = []
        cos_true_list: List[float] = []
        cos_pred_list: List[float] = []
        pred_in_train_pool = 0
        tr_set = set(tr_tids)
        examples: List[Dict[str, Any]] = []

        for k_i, idx in enumerate(idxs):
            w = words[int(idx)]
            num = int(rng.integers(100, 999))
            prefix_txt = f"<Q> Find the metric of {w}-{num}. </Q><CALL_SEARCH>"
            full_target_txt = f" {w}-{num}"
            pref_ids = tok.encode_ids(prefix_txt)
            tgt_ids = tok.encode_ids(full_target_txt)
            w_tid = tgt_ids[0]  # single-token " {w}"

            # Feed full teacher-forced prefix + target[:-1] so we measure BOTH word copy & digit copy!
            seq = pref_ids + tgt_ids[:-1]
            x_t = torch.tensor([seq], dtype=torch.long)
            out = model(x_t, return_state=True)
            lg = out["logits"][0].float()
            pr = out["pre_readout"][0].float()

            pos_w = len(pref_ids) - 1  # position predicting w_tid!
            lg_w = lg[pos_w]
            pr_w = pr[pos_w]
            pr_w_u = F.normalize(pr_w, dim=-1, eps=1e-8)

            # (1) Raw logits
            pred_raw = int(lg_w.argmax().item())
            rank_raw = int((lg_w > lg_w[w_tid]).sum().item()) + 1
            raw_top1 += int(pred_raw == w_tid)
            raw_top5 += int(rank_raw <= 5)
            ranks_raw.append(rank_raw)
            if pred_raw in tr_set:
                pred_in_train_pool += 1

            # (2) Zero-bias logits
            lg_nb = pr_w @ E.T
            pred_nb = int(lg_nb.argmax().item())
            nobias_top1 += int(pred_nb == w_tid)

            # (3) Unit-norm cosine readout (pure representation alignment!)
            cos_all = E_unit @ pr_w_u
            pred_cos = int(cos_all.argmax().item())
            rank_cos = int((cos_all > cos_all[w_tid]).sum().item()) + 1
            cos_top1 += int(pred_cos == w_tid)
            cos_top5 += int(rank_cos <= 5)
            ranks_cos.append(rank_cos)
            cos_true_list.append(float(cos_all[w_tid].item()))
            cos_pred_list.append(float(cos_all[pred_raw].item()))

            # Check 3-digit ID copy exactness (all target tokens after word token!)
            ok_dig = True
            for j in range(1, len(tgt_ids)):
                pos_j = len(pref_ids) - 1 + j
                if int(lg[pos_j].argmax().item()) != tgt_ids[j]:
                    ok_dig = False
                    break
            digit_exact += int(ok_dig)

            if k_i < 5:
                examples.append({
                    "true_word": w,
                    "pred_raw": tok.decode_ids([pred_raw]).strip(),
                    "pred_cos": tok.decode_ids([pred_cos]).strip(),
                    "rank_raw": rank_raw,
                    "rank_cos": rank_cos,
                    "cos_true": round(float(cos_all[w_tid].item()), 4),
                    "cos_pred_raw": round(float(cos_all[pred_raw].item()), 4),
                    "true_e_norm": round(float(E[w_tid].norm().item()), 3),
                    "pred_e_norm": round(float(E[pred_raw].norm().item()), 3),
                    "digits_ok": ok_dig,
                })

        n = len(idxs)
        return {
            "label": label,
            "n_probes": n,
            "word_raw_top1": round(raw_top1 / n, 4),
            "word_raw_top5": round(raw_top5 / n, 4),
            "word_nobias_top1": round(nobias_top1 / n, 4),
            "word_cosine_top1": round(cos_top1 / n, 4),
            "word_cosine_top5": round(cos_top5 / n, 4),
            "digits_exact_acc": round(digit_exact / n, 4),
            "median_rank_raw": round(float(np.median(ranks_raw)), 1),
            "median_rank_cosine": round(float(np.median(ranks_cos)), 1),
            "mean_cos_true": round(float(np.mean(cos_true_list)), 4),
            "mean_cos_pred_raw": round(float(np.mean(cos_pred_list)), 4),
            "pred_raw_in_train_pool_frac": round(pred_in_train_pool / n, 4),
            "examples": examples,
        }

    reg_b = _run_regime(tr_1w, "Regime B (In-Vocab Train Prefixes)")
    reg_a = _run_regime(te_1w, "Regime A (Zero-Shot OOV Test Prefixes)")

    # Extra TrotterSpinor Cluster-Delta internal geometry audit
    internal_diag: Dict[str, Any] = {}
    if is_trotter:
        blk_stats = []
        sample_seq = tok.encode_ids(f"<Q> Find the metric of {te_1w[0]}-417. </Q><CALL_SEARCH>")
        x_s = torch.tensor([sample_seq], dtype=torch.long)
        h_emb = model.embed(x_s).reshape(1, len(sample_seq), model.n_heads, 3)
        s = normalize_s2(h_emb)
        for bi, blk in enumerate(model.blocks):
            g = blk.glial
            s_flat = s.reshape(1, len(sample_seq), 3 * model.n_heads)
            gates = g.gate_proj(s_flat)
            Nc = g.n_clusters
            beta = torch.sigmoid(gates[..., :Nc])
            gamma = torch.sigmoid(gates[..., Nc:])
            # SVD effective rank of qkv_proj (v-slice vs q/k slices)
            W_qkv = g.qkv_proj.weight.detach().float()
            sv_qkv = torch.linalg.svdvals(W_qkv)
            p_sv = (sv_qkv.pow(2) / sv_qkv.pow(2).sum().clamp_min(1e-12)).clamp_min(1e-12)
            eff_r_qkv = float(torch.exp(-(p_sv * p_sv.log()).sum()).item())
            # Also check how much of s_out is anchored vs rotated (ext_sp, ext_loc, alpha_sp, alpha_loc)
            blk_stats.append({
                "block": bi,
                "n_clusters": Nc,
                "d_k": g.d_k,
                "d_v": g.d_v,
                "beta_mean": round(float(beta.mean().item()), 4),
                "gamma_mean": round(float(gamma.mean().item()), 4),
                "qkv_proj_shape": list(W_qkv.shape),
                "qkv_eff_rank": round(eff_r_qkv, 1),
                "alpha_delta": round(float(g.alpha_delta.item()), 4),
                "ext_sp": round(float(blk.ext_sp.item()), 4),
                "ext_loc": round(float(blk.ext_loc.item()), 4),
                "alpha_sp_mean": round(float(F.softplus(blk.raw_alpha_sp).clamp(0.05, 4.0).mean().item()), 4),
                "alpha_loc_mean": round(float(F.softplus(blk.raw_alpha_loc).clamp(0.05, 4.0).mean().item()), 4),
            })
            h_anc = h_emb if bi == 0 else s
            s, _ = blk.step_tick(s, h_anc)
        internal_diag["trotter_blocks"] = blk_stats
    else:
        # Check ALiBi-GPT final_norm.weight + attention o_proj effective rank
        fn_w = model.final_norm.weight.detach().float()
        internal_diag["alibi_final_norm_mean"] = round(float(fn_w.mean().item()), 4)
        internal_diag["alibi_final_norm_max"] = round(float(fn_w.max().item()), 4)
        o_ranks = []
        for li, lyr in enumerate(model.layers):
            sv_o = torch.linalg.svdvals(lyr.proj.weight.detach().float())
            p_sv = (sv_o.pow(2) / sv_o.pow(2).sum().clamp_min(1e-12)).clamp_min(1e-12)
            o_ranks.append({"layer": li, "proj_eff_rank": round(float(torch.exp(-(p_sv * p_sv.log()).sum()).item()), 1)})
        internal_diag["alibi_layers"] = o_ranks

    return {
        "embed_and_bias_skew": emb_skew,
        "regime_b_in_vocab": reg_b,
        "regime_a_oov_zero_shot": reg_a,
        "internal_diag": internal_diag,
    }


# =============================================================================
# 6. Main Hostile-Referee Audit Runner
# =============================================================================

def main():
    t0 = time.perf_counter()
    r6_dir = os.path.join(_REPO_ROOT, "results", "gpu", "round6")
    out_dir = os.path.join(_REPO_ROOT, "cloud_lab", "results", "round6")
    os.makedirs(out_dir, exist_ok=True)

    # 1. Validate all 12 Schema v2.0 receipts + tokenizer SHA-256
    receipt_paths = sorted(glob.glob(os.path.join(r6_dir, "**", "*.result_v2.json"), recursive=True))
    receipt_checks: Dict[str, str] = {}
    for rp in receipt_paths:
        with open(rp, "r", encoding="utf-8") as f:
            rec = json.load(f)
        ok, errs = validate_receipt_v2(rec)
        rel = os.path.relpath(rp, r6_dir)
        receipt_checks[rel] = "VALID" if ok else f"ERRORS: {errs}"
    n_valid = sum(v == "VALID" for v in receipt_checks.values())
    print(f"=== [1] Receipt Schema v2.0 Validation: {n_valid}/{len(receipt_checks)} VALID ===", flush=True)

    tok_path = os.path.join(r6_dir, "bpe_8192_tokenizer.json")
    meta_path = os.path.join(r6_dir, "bpe_8192_meta.json")
    meta_r6 = json.load(open(meta_path, "r", encoding="utf-8"))
    tok_sha = hashlib.sha256(open(tok_path, "rb").read()).hexdigest()
    sha_match = (tok_sha == meta_r6["tokenizer_sha256"])

    tok = PureByteLevelBPE(tok_path)
    probe = "<Q> What is 12 + 34? </Q><CALL_SEARCH> query </CALL_SEARCH><RES> snippet </RES><ERR_EMPTY><CALL_CALC> 12 + 34 </CALL_CALC><ANS> 46 </ANS><END>"
    probe_ids = tok.encode_ids(probe)
    probe_rt = (tok.decode_ids(probe_ids) == probe)
    train_prefixes, test_prefixes = build_disjoint_entity_pools_pure(tok)
    print(
        f"=== [2] PureByteLevelBPE Verified | sha_match={sha_match} | roundtrip={probe_rt} "
        f"| train_prefixes={len(train_prefixes)} | test_prefixes={len(test_prefixes)} ===",
        flush=True,
    )

    # 2. Held-out WikiText-register prose sequences (tokenized cleanly into V=8,192 BPE IDs!)
    wiki_blocks = [
        (
            " = Albert Einstein = \n\n Albert Einstein ( 14 March 1879 – 18 April 1955 ) was a German-born theoretical physicist who is widely held to be one of the greatest and most influential scientists of all time . "
            "Best known for developing the theory of relativity , Einstein also made important contributions to quantum mechanics , and was thus a central figure in the revolutionary reshaping of the scientific understanding of nature that modern physics accomplished in the first decades of the twentieth century . "
            "His mass–energy equivalence formula E = mc2 , which arises from special relativity , has been called the world's most famous equation . "
            "He received the 1921 Nobel Prize in Physics for his services to theoretical physics , and especially for his discovery of the law of the photoelectric effect , a pivotal step in the development of quantum theory . "
            "In 1905 , a year sometimes described as his annus mirabilis , Einstein published four groundbreaking papers . These outlined a theory of the photoelectric effect , explained Brownian motion , introduced special relativity , and demonstrated mass–energy equivalence . "
            "Einstein thought that the laws of classical mechanics could no longer be reconciled with those of the electromagnetic field , which led him to develop his special theory of relativity . "
            "He then extended the theory to gravitational fields ; he published a paper on general relativity in 1916 , introducing his theory of gravitation . \n\n"
        ),
        (
            " = Apollo 11 = \n\n Apollo 11 ( July 16 – 24 , 1969 ) was the American spaceflight that first landed humans on the Moon . "
            "Commander Neil Armstrong and lunar module pilot Buzz Aldrin landed the Apollo Lunar Module Eagle on July 20 , 1969 , at 20:17 UTC , and Armstrong became the first person to step onto the Moon's surface six hours and 39 minutes later , on July 21 at 02:56 UTC . "
            "Aldrin joined him 19 minutes later , and they spent about two and a quarter hours together exploring the site they had named Tranquility Base upon landing . "
            "Armstrong and Aldrin collected 47.5 pounds ( 21.5 kg ) of lunar material to bring back to Earth as pilot Michael Collins flew the Command Module Columbia in lunar orbit , and were on the Moon's surface for 21 hours , 36 minutes before lifting off to rejoin Columbia . "
            "Apollo 11 was launched by a Saturn V rocket from Kennedy Space Center on Merritt Island , Florida , on July 16 at 13:32 UTC , and it was the fifth crewed mission of NASA's Apollo program . "
            "The Apollo spacecraft had three parts : a command module with a cabin for the three astronauts , the only part that returned to Earth ; a service module , which supported the command module with propulsion , electrical power , oxygen , and water ; and a lunar module that had two stages . \n\n"
        ),
        (
            " = Milky Way = \n\n The Milky Way is the galaxy that includes the Solar System , with the name describing the galaxy's appearance from Earth : a hazy band of light seen in the night sky formed from stars that cannot be individually distinguished by the naked eye . "
            "The Milky Way is a barred spiral galaxy with a D25 isophotal diameter estimated at 26.8 kiloparsecs ( 87,400 light-years ) , but only about 1,000 light-years thick at the spiral arms . "
            "Recent simulations suggest that a dark matter area , also containing some visible stars , may extend up to a diameter of almost 2 million light-years . "
            "The Milky Way has several satellite galaxies and is part of the Local Group of galaxies , which form part of the Virgo Supercluster , which is itself a component of the Laniakea Supercluster . "
            "It is estimated to contain 100 to 400 billion stars and at least that number of planets . The Solar System is located at a radius of about 27,000 light-years from the Galactic Center , on the inner edge of the Orion Arm , one of the spiral-shaped concentrations of gas and dust . "
            "The stars in the innermost 10,000 light-years form a bulge and one or more bars that radiate from the bulge . The Galactic Center is an intense radio source known as Sagittarius A* , a supermassive black hole of 4.100 million solar masses . \n\n"
        ),
        (
            " = World Wide Web = \n\n The World Wide Web ( WWW or simply the Web ) is an information system that enables content sharing over the Internet through user-friendly ways meant to appeal to users beyond IT specialists and hobbyists . "
            "It allows documents and other web resources to be accessed over the Internet according to specific rules of the Hypertext Transfer Protocol ( HTTP ) . "
            "The Web was invented by English computer scientist Tim Berners-Lee while at CERN in 1989 and opened to the public in 1991 . "
            "It was conceived as a universal linked information system that linked hypertext documents across distributed computer networks worldwide . "
            "Documents and downloadable media are made available to the network through web servers and can be accessed by programs such as web browsers . "
            "Servers and resources on the World Wide Web are identified and located through character strings called uniform resource locators ( URLs ) . "
            "The original and still very common document type is a web page formatted in Hypertext Markup Language ( HTML ) . This markup language supports plain text , images , embedded video and audio contents , and scripts that implement complex user interaction . \n\n"
        ),
    ]

    seq_len = 160
    xs, ys = [], []
    total_bytes_eval = 0
    total_toks_eval = 0
    for txt in wiki_blocks:
        ids = tok.encode_ids(txt)
        assert len(ids) >= seq_len + 1, f"Article too short: {len(ids)} < {seq_len + 1}"
        xs.append(ids[:seq_len])
        ys.append(ids[1 : seq_len + 1])
        half_txt = tok.decode_ids(ids[seq_len // 2 + 1 : seq_len + 1])
        total_bytes_eval += len(half_txt.encode("utf-8"))
        total_toks_eval += seq_len // 2
    x_val = torch.tensor(xs, dtype=torch.long)
    y_val = torch.tensor(ys, dtype=torch.long)
    eval_bpt = total_bytes_eval / float(total_toks_eval)
    print(f"=== [3] Held-Out WikiText-Register BPE Slice: {tuple(x_val.shape)}, exact B/tok={eval_bpt:.4f} (WT103 val={meta_r6['val_bytes_per_tok']}) ===", flush=True)

    # 3. Audit all 4 pushed 32.00M checkpoints!
    models_report: Dict[str, Any] = {}
    for mname in ["trotter_4x1_bpe_32m", "trotter_6x1_bpe_32m", "trotter_4x1_bpe_32m_agent", "alibi_gpt_bpe_32m_agent"]:
        tm0 = time.perf_counter()
        model, load_meta = load_bpe_32m_strict(mname)
        is_trotter = (CKPT_SPECS[mname]["kind"] == "trotter")

        # Exact FLOPs/tok profile
        fl = profile_flops_per_token(model, x_val[:1, :64], K=1 if is_trotter else None)

        # Activation geometry
        geom = analyze_activation_geometry(model, x_val[:2, :96], K=1)

        # FP32 + Track 5E Boundary & Full-Linear W4A4 evaluations
        r_fp32 = eval_linear_only_quant(model, x_val, y_val, eval_bpt, "fp32", skip_readout=False)
        r_t5e_pt = eval_linear_only_quant(model, x_val, y_val, eval_bpt, "pt_w4a4", skip_readout=True)
        r_t5e_pc = eval_linear_only_quant(model, x_val, y_val, eval_bpt, "pc_ptk_w4a4", skip_readout=True)
        r_full_pt = eval_linear_only_quant(model, x_val, y_val, eval_bpt, "pt_w4a4", skip_readout=False)
        r_full_pc = eval_linear_only_quant(model, x_val, y_val, eval_bpt, "pc_ptk_w4a4", skip_readout=False)

        # Forensic Root-Cause #1: Dynamic-Range & Optimal Temperature tau*
        readout_diag = audit_readout_dynamic_range(
            model, r_fp32["_logits"], r_fp32["_pre_readout"], y_val, eval_bpt
        )

        # SO(3) kick stability (FP32 eps=0.05 & T5E-PT-W4A4 eps=0.25 above 4-bit bin floor)
        kick_fp32 = audit_kick_stability_bpe(model, x_val[:2, :64], eps=0.05, t5e_pt_w4=False) if is_trotter else None
        kick_w4 = audit_kick_stability_bpe(model, x_val[:2, :64], eps=0.25, t5e_pt_w4=True) if is_trotter else None

        # Forensic Root-Cause #2: Regime A vs B OOV Copy Microscope on the 2 Agent checkpoints!
        oov_diag = None
        if mname.endswith("_agent"):
            oov_diag = audit_oov_copy_microscope(
                model, tok, train_prefixes, test_prefixes, is_trotter=is_trotter, n_probes=32
            )

        def _strip(d: Dict[str, Any]) -> Dict[str, Any]:
            return {k: v for k, v in d.items() if not k.startswith("_")}

        top3_mods = sorted(
            ((k, v["s_act"], v["s_resid_sq_lower_bound"], v["excess_kurtosis"]) for k, v in geom["per_module"].items()),
            key=lambda t: t[1],
            reverse=True,
        )[:3]

        row = {
            "load_meta": load_meta,
            "flops_per_tok_M": round(fl["flops_per_tok_k"] / 1e3, 2),
            "effective_reuse": round(fl["effective_reuse"], 2),
            "prose_quant_linear_only": {
                "fp32": _strip(r_fp32),
                "t5e_bf16_pt_w4a4": _strip(r_t5e_pt),
                "t5e_bf16_pc_ptk_w4a4": _strip(r_t5e_pc),
                "full_pt_w4a4": _strip(r_full_pt),
                "full_pc_ptk_w4a4": _strip(r_full_pc),
                "delta_t5e_pt_w4": round(r_t5e_pt["bpb"] - r_fp32["bpb"], 4),
                "delta_t5e_pc_w4": round(r_t5e_pc["bpb"] - r_fp32["bpb"], 4),
                "delta_full_pt_w4": round(r_full_pt["bpb"] - r_fp32["bpb"], 4),
                "delta_full_pc_w4": round(r_full_pc["bpb"] - r_fp32["bpb"], 4),
            },
            "activation_geometry": {
                "peak_s_act": round(float(geom["peak_s_act"]["s_act"]), 3),
                "peak_s_act_layer": geom["peak_s_act"]["module"],
                "peak_s_resid": round(float(geom["peak_s_resid_lower_bound"]["s_resid_sq_lower_bound"]), 3),
                "peak_s_resid_layer": geom["peak_s_resid_lower_bound"]["module"],
                "peak_kappa4": round(float(geom["peak_excess_kurtosis"]["excess_kurtosis"]), 2),
                "peak_kappa4_layer": geom["peak_excess_kurtosis"]["module"],
                "top3_s_act": [
                    {"module": m, "s_act": s, "s_resid": sr, "kappa4": k4} for m, s, sr, k4 in top3_mods
                ],
            },
            "readout_dynamic_range": readout_diag,
            "so3_kick_fp32": kick_fp32,
            "so3_kick_t5e_pt_w4": kick_w4,
            "oov_copy_microscope": oov_diag,
            "audit_wall_s": round(time.perf_counter() - tm0, 1),
        }
        models_report[mname] = row

        print(
            f"\n[{mname}] params={load_meta['params']:,} | FLOPs={row['flops_per_tok_M']}M ({row['effective_reuse']}x) "
            f"| S_act={row['activation_geometry']['peak_s_act']} | k4={row['activation_geometry']['peak_kappa4']}",
            flush=True,
        )
        pq = row["prose_quant_linear_only"]
        print(
            f"  Prose BPB: FP32={pq['fp32']['bpb']:.4f} | T5E-PT-W4={pq['t5e_bf16_pt_w4a4']['bpb']:.4f} ({pq['delta_t5e_pt_w4']:+.4f}) "
            f"| T5E-PC-W4={pq['t5e_bf16_pc_ptk_w4a4']['bpb']:.4f} ({pq['delta_t5e_pc_w4']:+.4f}) "
            f"| Full-PT-W4={pq['full_pt_w4a4']['bpb']:.4f} ({pq['delta_full_pt_w4']:+.4f})",
            flush=True,
        )
        rd = readout_diag
        print(
            f"  Readout Diag: ||pre||={rd['pre_readout_l2_mean']} (rms={rd['pre_readout_rms_per_coord']}) "
            f"| ||E||={rd['embed_row_l2_mean']} | env={rd['max_dot_envelope']} | logit_std={rd['logit_std']} "
            f"| effRank(act/E)={rd['eff_rank_pre_readout']}/{rd['eff_rank_embed']} "
            f"| opt_tau={rd['posthoc_opt_tau']} (delta={rd['posthoc_tau_delta_bpb']:+.4f} bpb)",
            flush=True,
        )
        if kick_fp32 is not None:
            print(
                f"  SO(3) Kick: FP32 lyap={kick_fp32['lyap_per_layer']}/L (drift={kick_fp32['sphere_norm_drift']:.1e}) "
                f"| T5E-PT-W4 lyap={kick_w4['lyap_per_layer']}/L (drift={kick_w4['sphere_norm_drift']:.1e})",
                flush=True,
            )
        if oov_diag is not None:
            sk = oov_diag["embed_and_bias_skew"]
            rb = oov_diag["regime_b_in_vocab"]
            ra = oov_diag["regime_a_oov_zero_shot"]
            print(
                f"  OOV Microscope | E_norm(tr/te)={sk['train_embed_norm_mean']}/{sk['test_embed_norm_mean']} "
                f"(ratio={sk['norm_ratio_train_over_test']}x) | bias(tr/te)={sk['train_bias_mean']}/{sk['test_bias_mean']}",
                flush=True,
            )
            print(
                f"    Regime B (In-Vocab): raw1={100*rb['word_raw_top1']:5.1f}% | nobias1={100*rb['word_nobias_top1']:5.1f}% "
                f"| cos1={100*rb['word_cosine_top1']:5.1f}% (top5={100*rb['word_cosine_top5']:5.1f}%, medRank={rb['median_rank_raw']}/{rb['median_rank_cosine']}) "
                f"| digits={100*rb['digits_exact_acc']:5.1f}% | cos(true/pred)={rb['mean_cos_true']}/{rb['mean_cos_pred_raw']}",
                flush=True,
            )
            print(
                f"    Regime A (OOV Test): raw1={100*ra['word_raw_top1']:5.1f}% | nobias1={100*ra['word_nobias_top1']:5.1f}% "
                f"| cos1={100*ra['word_cosine_top1']:5.1f}% (top5={100*ra['word_cosine_top5']:5.1f}%, medRank={ra['median_rank_raw']}/{ra['median_rank_cosine']}) "
                f"| digits={100*ra['digits_exact_acc']:5.1f}% | cos(true/pred)={ra['mean_cos_true']}/{ra['mean_cos_pred_raw']} "
                f"| pred_in_train_pool={100*ra['pred_raw_in_train_pool_frac']:5.1f}%",
                flush=True,
            )
            for ex in ra["examples"][:3]:
                print(
                    f"      OOV Ex: true='{ex['true_word']}' -> raw='{ex['pred_raw']}' (r={ex['rank_raw']}), "
                    f"cos='{ex['pred_cos']}' (r={ex['rank_cos']}, cos_t={ex['cos_true']}, cos_p={ex['cos_pred_raw']}, "
                    f"||E_t||={ex['true_e_norm']}, ||E_p||={ex['pred_e_norm']}, dig={ex['digits_ok']})",
                    flush=True,
                )

    out = {
        "audited_commit": "692c17f",
        "receipt_validation": {
            "total": len(receipt_checks),
            "valid": n_valid,
            "details": receipt_checks,
        },
        "tokenizer_check": {
            "sha256_match": sha_match,
            "probe_roundtrip_exact": probe_rt,
            "n_train_prefixes": len(train_prefixes),
            "n_test_prefixes": len(test_prefixes),
            "eval_slice_bytes_per_tok": round(eval_bpt, 4),
            "wt103_val_bytes_per_tok": meta_r6["val_bytes_per_tok"],
        },
        "models": models_report,
        "total_wall_s": round(time.perf_counter() - t0, 1),
    }

    out_path = os.path.join(out_dir, "audit_round6_bpe32m.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved independent Round 6 audit -> {out_path} in {out['total_wall_s']}s", flush=True)


if __name__ == "__main__":
    main()
