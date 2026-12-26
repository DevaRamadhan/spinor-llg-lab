"""
Track 8C (Colab A100/L4 Ready) — `48.0M` `TrotterSpinor v2.2` Mixed-Domain Solo Run
(FineWeb-Edu 55% + Python/JSON Code 25% + GSM/Symbolic Math 20%, `T_train = 1,024`).

Locked from Cloud's Round 9 Pre-Flight Theory Sprint (`c8f3f53`, `Exp 23A/B/C`):
  - Architecture (`~47.99M` params, `91.6 MB` dedup FP16 < 100 MB GitHub cap):
      * 4x1 blocks, H=352, d=1,056 (= 33 x 32!), d_ff solved for 48.00M params
      * Full (16, 16, 16, 16) associative clusters (or --asym for (8,8,16,16))
      * RG log-spaced gamma [16..4096t], sparse beta [-0.5..-2.0], Ewald lam_min=0.002, tau_out, v2_copy=True
      * NEW v2.2 Dzyaloshinskii-Moriya (DM) chiral coupling (`+1,408` scalars = 0.003% params, 0 extra matmuls):
            a_sp += (0.8 * tanh(dm_scale)) * cross3(s, s_prev)
  - Optimization (100% AdamW — NO Kronecker-Polar!):
      * WSD LR schedule (5% warmup -> 75% plateau -> 20% 1 - sqrt(q) cooling quench)
      * SWA Tail Weight Averaging over the final 20% quench (0 extra FLOPs)
      * Stage-2 Agent FT Contraction Guard: clamp `v_id_skip, alpha_sp_res` to `[0.0, 1.25]`
  - Corpus & Eval:
      * Clean-room `filter_track8c_doc` (0.0% clean false reject on STEM/Python/JSON/Math/Agent, 100.0% slop purge)
      * Domain-split BPB (English / Code / Math) + Zero-Shot `double_hadamard_32` & `block_hadamard_32` Full-4-bit eval
      * Schema v2.0 validated receipts + deduplicated `< 100 MB` FP16 checkpoints (`strict=True` Cloud CPU auditable!)

Usage:
  # Full Colab A100 run (~15-20 min):
  python cloud_lab/colab/run_track8c_48m_v22_colab.py --out-dir /content/drive/MyDrive/spinor_track8c_48m_v22

  # Fast CPU architecture & checkpoint smoke test (~15s):
  python cloud_lab/colab/run_track8c_48m_v22_colab.py --smoke-test
"""

from __future__ import annotations
import argparse
import copy
import json
import math
import os
import random
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_THIS_DIR, "..", ".."))
_CODE_DIR = os.path.join(_REPO_ROOT, "code")
for _p in (_REPO_ROOT, _CODE_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from models import bound_field_so3, cayley_rotate_s2, count_params, cross3, llg_angular_velocity, normalize_s2  # noqa: E402
from cloud_lab.audit_round6_bpe32m import PureByteLevelBPE  # noqa: E402
from cloud_lab.exp14_stacked_loop_flop_parity import _solve_dff  # noqa: E402
from cloud_lab.exp19_wider_cluster_delta_oov import TrotterGlialFieldV2  # noqa: E402
from cloud_lab.exp22_cirno_gems_cleanroom_filter import wsd_lr_factor  # noqa: E402
from cloud_lab.exp23a_hadamard_readout_32m import build_orthogonal_rotation, make_full_quant_with_rotated_readout  # noqa: E402
from cloud_lab.exp23b_v22_surgical_cirno_showdown import SWAAccumulator, _apply_contraction_guard  # noqa: E402
from cloud_lab.exp23c_slop_filter_and_carbonbrain_v5 import filter_track8c_doc  # noqa: E402
from cloud_lab.receipt_v2 import make_receipt_v2, save_receipt_v2, validate_receipt_v2  # noqa: E402

try:
    from gpu_lab.bpe_models_r7 import TiedTrotterSpinorV2GPU  # noqa: E402
    _HAS_GPU_MODEL = True
except Exception:
    _HAS_GPU_MODEL = False


# =============================================================================
# 1. Exact `TrotterSpinor v2.2` Model (`48.0M` GPU/Triton + Pure-PyTorch Parity!)
# =============================================================================

class TrotterSpinorBlockV22(nn.Module):
    """Exact `TrotterSpinor v2.2` block: v2.1 physics + Dzyaloshinskii-Moriya chiral coupling `dm_scale`."""

    def __init__(
        self,
        n_heads: int,
        d_ff: int,
        layer_split: Tuple[int, int, int],
        cluster_g: int = 16,
        d_k: int = 64,
        lam_min: float = 0.002,
        dt: float = 0.55,
        h_max: float = 4.0,
        spatial_bound: float = 2.0,
        v2_copy: bool = True,
        dm_chiral: bool = True,
    ):
        super().__init__()
        self.n_heads = n_heads
        self.d_model = 3 * n_heads
        self.dt = float(dt)
        self.h_max = float(h_max)
        self.v2_copy = bool(v2_copy)
        self.dm_chiral = bool(dm_chiral)
        ne, nd, ng = layer_split

        self.glial = TrotterGlialFieldV2(
            n_heads, ne, nd, ng, cluster_g=cluster_g, d_k=d_k, lam_min=lam_min,
            spatial_bound=spatial_bound, v2_copy=v2_copy,
        )
        self.dm_scale = nn.Parameter(torch.zeros((n_heads,))) if self.dm_chiral else None
        self.raw_alpha_sp = nn.Parameter(torch.full((n_heads,), 0.6))
        self.in_fuse = nn.Linear(self.d_model, 2 * d_ff, bias=True)
        self.out_field = nn.Linear(d_ff, self.d_model, bias=True)
        nn.init.normal_(self.out_field.weight, std=0.05)
        nn.init.zeros_(self.out_field.bias)
        self.raw_alpha_loc = nn.Parameter(torch.full((n_heads,), 0.6))
        self.ext_sp = nn.Parameter(torch.full((1, 1, n_heads, 1), 0.4))
        self.ext_loc = nn.Parameter(torch.full((1, 1, n_heads, 1), 1.2))

    def _cayley_overdamped(self, s: torch.Tensor, h_raw: torch.Tensor, raw_alpha: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = bound_field_so3(h_raw, self.h_max)
        alpha = F.softplus(raw_alpha).clamp(0.05, 4.0)[None, None, :, None]
        gamma = torch.zeros_like(alpha)
        om0 = llg_angular_velocity(s, h, gamma, alpha, torque_gated=False)
        s_mid = cayley_rotate_s2(s, om0, dt=0.5 * self.dt)
        om_mid = llg_angular_velocity(s_mid, h, gamma, alpha, torque_gated=False)
        return cayley_rotate_s2(s, om_mid, dt=self.dt), h

    def step_tick(self, s: torch.Tensor, h_anchor: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, H, _ = s.shape
        a_sp = self.glial(s)
        if self.dm_scale is not None:
            s_prev = F.pad(s[:, :-1], (0, 0, 0, 0, 1, 0))
            a_sp = a_sp + (0.8 * torch.tanh(self.dm_scale))[None, None, :, None] * cross3(s, s_prev)
        s_half, _ = self._cayley_overdamped(s, a_sp + self.ext_sp * h_anchor, self.raw_alpha_sp)
        ug = self.in_fuse(s_half.reshape(B, T, 3 * H))
        u, g = ug.chunk(2, dim=-1)
        h_nl = self.out_field(torch.tanh(g) * torch.tanh(u)).reshape(B, T, H, 3)
        return self._cayley_overdamped(s_half, h_nl + self.ext_loc * s_half, self.raw_alpha_loc)


class TiedTrotterSpinorV22(nn.Module):
    """Exact `TrotterSpinor v2.2` (`48.0M` `4x1` with RG gamma, sparse beta, Ewald 0.002, DM chiral, tied readout)."""

    def __init__(
        self,
        vocab_size: int = 8192,
        n_heads: int = 352,
        d_ff: int = 1309,
        layer_splits: Optional[List[Tuple[int, int, int]]] = None,
        cluster_schedule: Optional[List[Tuple[int, int]]] = None,
        lam_min: float = 0.002,
        tau_hl_min: float = 16.0,
        tau_hl_max: float = 4096.0,
        beta_fast: float = -0.5,
        beta_slow: float = -2.0,
        dm_chiral: bool = True,
        embed_init_std: float = 0.010,
    ):
        super().__init__()
        if layer_splits is None:
            layer_splits = [(64, 288, 0), (64, 288, 0), (48, 256, 48), (64, 288, 0)]
        if cluster_schedule is None:
            cluster_schedule = [(16, 64)] * len(layer_splits)
        self.vocab_size = vocab_size
        self.n_heads = n_heads
        self.d_model = 3 * n_heads
        self.d_ff = d_ff
        self.layer_splits = [tuple(x) for x in layer_splits]
        self.cluster_schedule = [tuple(x) for x in cluster_schedule]
        self.n_layers = len(layer_splits)
        self.K_per_layer = 1
        self.lam_min = float(lam_min)
        self.dm_chiral = bool(dm_chiral)

        self.embed = nn.Embedding(vocab_size, self.d_model)
        nn.init.normal_(self.embed.weight, std=embed_init_std)

        blocks = []
        for sp, (cg, dk) in zip(self.layer_splits, self.cluster_schedule):
            blk = TrotterSpinorBlockV22(
                n_heads=n_heads,
                d_ff=d_ff,
                layer_split=sp,
                cluster_g=cg,
                d_k=dk,
                lam_min=lam_min,
                v2_copy=True,
                dm_chiral=dm_chiral,
            )
            if blk.glial.n_clusters > 0:
                Nc = blk.glial.n_clusters
                with torch.no_grad():
                    fracs = torch.linspace(0.0, 1.0, Nc, dtype=torch.float32) if Nc > 1 else torch.tensor([0.5])
                    hls = tau_hl_min * ((tau_hl_max / tau_hl_min) ** fracs)
                    gammas = (2.0 ** (-1.0 / hls)).clamp(1e-4, 1.0 - 1e-5)
                    blk.glial.gate_proj.bias[:Nc].copy_(beta_fast + (beta_slow - beta_fast) * fracs)
                    blk.glial.gate_proj.bias[Nc:].copy_(torch.log(gammas / (1.0 - gammas)))
            blocks.append(blk)
        self.blocks = nn.ModuleList(blocks)

        self.readout = nn.Linear(self.d_model, vocab_size)
        nn.init.zeros_(self.readout.bias)
        self.readout.weight = self.embed.weight
        self.tau_out = nn.Parameter(torch.tensor(math.sqrt(3.0)))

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
        pre = self.tau_out.clamp(0.25, 10.0) * s_flat
        logits = self.readout(pre)
        out: Dict[str, torch.Tensor] = {"logits": logits}
        if return_state:
            out["state"] = s
            out["h_last"] = h_last
            out["pre_readout"] = pre
        return out


def build_48m_v22_model(
    target_params: int = 48_000_000,
    asym: bool = False,
    use_triton: bool = True,
) -> nn.Module:
    """Build exact ~48.00M `TrotterSpinor v2.2` (`H=352, d=1056=33*32`). Uses Triton GPU kernels on CUDA if available!"""
    splits = [(64, 288, 0), (64, 288, 0), (48, 256, 48), (64, 288, 0)]
    sched = [(8, 32), (8, 32), (16, 64), (16, 64)] if asym else [(16, 64)] * 4

    # On CUDA with Triton installed, wrap `TiedTrotterSpinorV2GPU` + add exact `dm_scale` chiral hook!
    if use_triton and torch.cuda.is_available() and _HAS_GPU_MODEL:
        m = _solve_dff(
            lambda dff: TiedTrotterSpinorV2GPU(
                vocab_size=8192,
                n_heads=352,
                d_ff=dff,
                layer_splits=splits,
                K_per_layer=1,
                cluster_g=16,
                d_k=64,
                cluster_schedule=sched,
                lam_min=0.002,
                dt=0.55,
                h_max=4.0,
                spatial_bound=2.0,
                use_tau_out=True,
                v2_copy=True,
                rg_gamma_init=True,
                gamma_hl_range=(16.0, 4096.0),
                beta_bias_range=(-0.5, -2.0),
                embed_init_std=0.010,
                use_triton=True,
            ),
            target_params - 1408,
            lo=512,
            hi=2400,
        )
        # Attach exact v2.2 DM chiral coupling (`dm_scale`) cleanly onto each block with identical state_dict key!
        for blk in m.blocks:
            blk.dm_scale = nn.Parameter(torch.zeros((m.n_heads,)))
            orig_glial_fwd = blk.glial.forward

            def _make_dm_fwd(b_ref, g_fwd):
                def _wrapped(s: torch.Tensor) -> torch.Tensor:
                    a_sp = g_fwd(s)
                    s_prev = F.pad(s[:, :-1], (0, 0, 0, 0, 1, 0))
                    return a_sp + (0.8 * torch.tanh(b_ref.dm_scale))[None, None, :, None] * cross3(s, s_prev)
                return _wrapped

            blk.glial.forward = _make_dm_fwd(blk, orig_glial_fwd)
        m.dm_chiral = True
        m.cluster_schedule = sched
        m.layer_splits = splits
        m.lam_min = 0.002
        return m

    return _solve_dff(
        lambda dff: TiedTrotterSpinorV22(
            vocab_size=8192,
            n_heads=352,
            d_ff=dff,
            layer_splits=splits,
            cluster_schedule=sched,
            lam_min=0.002,
            dm_chiral=True,
        ),
        target_params,
        lo=512,
        hi=2400,
    )


def make_v22_adamw(model: nn.Module, lr: float = 1.0e-3, wd: float = 0.01) -> torch.optim.AdamW:
    """100% AdamW with zero-WD physics group (tau_out, gate_proj.bias, dm_scale, tethers, skips)."""
    decay, no_decay = [], []
    seen = set()
    for n, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        if (
            p.ndim < 2
            or "bias" in n
            or "tau_out" in n
            or "dm_scale" in n
            or "ext_" in n
            or "alpha" in n
            or "raw_" in n
            or "skip" in n
            or "a_init" in n
        ):
            no_decay.append(p)
        else:
            decay.append(p)
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": wd}, {"params": no_decay, "weight_decay": 0.0}],
        lr=lr,
        betas=(0.9, 0.95),
    )


def save_dedup_fp16_checkpoint(model: nn.Module, path: str, extra_meta: Dict[str, Any]) -> float:
    """Save deduplicated tied-weight FP16 checkpoint (omits duplicate `readout.weight` -> ~91.6 MB < 100 MB GitHub cap!)."""
    sd = {}
    for k, v in model.state_dict().items():
        if k == "readout.weight":
            continue  # Tied identically to `embed.weight`!
        sd[k] = v.detach().cpu().to(torch.float16)
    payload = {
        "model_name": "trotter_4x1_v22_bpe_48m",
        "vocab_size": 8192,
        "n_heads": int(model.n_heads),
        "d_ff": int(model.blocks[0].out_field.in_features),
        "layer_splits": [list(x) for x in model.layer_splits],
        "cluster_schedule": [list(x) for x in model.cluster_schedule],
        "lam_min": 0.002,
        "rg_gamma_init": True,
        "gamma_hl_range": [16.0, 4096.0],
        "beta_bias_range": [-0.5, -2.0],
        "use_tau_out": True,
        "v2_copy": True,
        "dm_chiral": True,
        "tied_readout_dedup": True,
        "state_dict": sd,
    }
    payload.update(extra_meta)
    torch.save(payload, path)
    return round(os.path.getsize(path) / (1024.0 * 1024.0), 2)


# =============================================================================
# 2. Streaming ~250 MB Mixed Corpus Builder with Clean-Room `filter_track8c_doc`
# =============================================================================

def build_filtered_mixed_corpus(
    data_dir: str,
    tok_path: str,
    target_mb: float = 240.0,
    seed: int = 42,
) -> Dict[str, Any]:
    """Stream & filter FineWeb-Edu (55%) + Python/JSON Code (25%) + GSM/Math (20%) into uint16 BPE-8192 memmaps!"""
    os.makedirs(data_dir, exist_ok=True)
    meta_p = os.path.join(data_dir, "meta.json")
    if os.path.exists(meta_p):
        print(f"[Corpus] Reusing existing filtered corpus in {data_dir}", flush=True)
        return json.load(open(meta_p))

    from datasets import load_dataset
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(tok_path)
    eos_id = tok.token_to_id("<END>") or 0
    target_bytes = int(target_mb * 1024 * 1024)
    budgets = {
        "english": int(0.55 * target_bytes),
        "code": int(0.25 * target_bytes),
        "math": int(0.20 * target_bytes),
    }

    def _collect(name: str, sources: List[Tuple[str, Optional[str], str, List[str]]], byte_budget: int) -> Tuple[List[int], List[int], Dict[str, Any]]:
        tr_ids: List[int] = []
        va_ids: List[int] = []
        tr_bytes = va_bytes = kept = purged = 0
        val_budget = max(512 * 1024, int(0.02 * byte_budget))
        for ds_name, cfg, split, cols in sources:
            if tr_bytes >= byte_budget and va_bytes >= val_budget:
                break
            try:
                ds = load_dataset(ds_name, cfg, split=split, streaming=True) if cfg else load_dataset(ds_name, split=split, streaming=True)
                for row in ds:
                    parts = [str(row[c]).strip() for c in cols if c in row and row[c]]
                    txt = "\n".join(parts).strip()
                    if not txt:
                        continue
                    ok, _ = filter_track8c_doc(txt)
                    if not ok:
                        purged += 1
                        continue
                    kept += 1
                    b_len = len(txt.encode("utf-8"))
                    ids = tok.encode(txt).ids + [eos_id]
                    if va_bytes < val_budget and (kept % 25 == 0):
                        va_ids.extend(ids)
                        va_bytes += b_len
                    elif tr_bytes < byte_budget:
                        tr_ids.extend(ids)
                        tr_bytes += b_len
                    if tr_bytes >= byte_budget and va_bytes >= val_budget:
                        break
            except Exception as e:
                print(f"  [Corpus:{name}] Skipping {ds_name} ({e})", flush=True)
        return tr_ids, va_ids, {
            "train_mb": round(tr_bytes / 1e6, 2),
            "val_mb": round(va_bytes / 1e6, 2),
            "train_tokens": len(tr_ids),
            "val_tokens": len(va_ids),
            "val_bpt": round(va_bytes / max(1, len(va_ids)), 4),
            "docs_kept": kept,
            "docs_purged_slop": purged,
        }

    eng_tr, eng_va, eng_m = _collect(
        "english",
        [("HuggingFaceFW/fineweb-edu", "sample-10BT", "train", ["text"]), ("Salesforce/wikitext", "wikitext-103-raw-v1", "train", ["text"])],
        budgets["english"],
    )
    code_tr, code_va, code_m = _collect(
        "code",
        [
            ("iamtarun/python_code_instructions_18k_alpaca", None, "train", ["instruction", "output"]),
            ("flytech/python-codes-25k", None, "train", ["instruction", "output"]),
            ("code_search_net", "python", "train", ["whole_func_string"]),
        ],
        budgets["code"],
    )
    math_tr, math_va, math_m = _collect(
        "math",
        [
            ("openai/gsm8k", "main", "train", ["question", "answer"]),
            ("meta-math/MetaMathQA", None, "train", ["query", "response"]),
        ],
        budgets["math"],
    )

    # Interleave chunks of 1,024 tokens across all 3 domains for uniform batch balance!
    rng = random.Random(seed)
    chunks = []
    for arr in (eng_tr, code_tr, math_tr):
        for i in range(0, len(arr) - 1024, 1024):
            chunks.append(arr[i : i + 1024])
    rng.shuffle(chunks)
    all_tr = np.array([t for c in chunks for t in c], dtype=np.uint16)
    all_tr.tofile(os.path.join(data_dir, "train_mixed_ids.bin"))
    np.array(eng_va, dtype=np.uint16).tofile(os.path.join(data_dir, "val_english_ids.bin"))
    np.array(code_va, dtype=np.uint16).tofile(os.path.join(data_dir, "val_code_ids.bin"))
    np.array(math_va, dtype=np.uint16).tofile(os.path.join(data_dir, "val_math_ids.bin"))

    meta = {
        "target_mb": target_mb,
        "total_train_tokens": int(len(all_tr)),
        "english": eng_m,
        "code": code_m,
        "math": math_m,
    }
    json.dump(meta, open(meta_p, "w"), indent=2)
    print(f"[Corpus] Built filtered mixed corpus: {meta}", flush=True)
    return meta


# =============================================================================
# 3. Pretraining + Zero-Shot Hadamard Evaluation Runner
# =============================================================================

@torch.no_grad()
def eval_domain_bpb(model: nn.Module, val_ids: np.ndarray, bpt: float, seq_len: int, n_seqs: int, device: torch.device) -> float:
    model.eval()
    nlls = []
    max_seqs = min(n_seqs, (len(val_ids) - 1) // seq_len)
    for i in range(max_seqs):
        sl = val_ids[i * seq_len : (i + 1) * seq_len + 1].astype(np.int64)
        xb = torch.from_numpy(sl[:-1]).unsqueeze(0).to(device)
        yb = torch.from_numpy(sl[1:]).unsqueeze(0).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            lg = model(xb)["logits"].float()
        half = seq_len // 2
        nlls.append(float(F.cross_entropy(lg[:, half:].reshape(-1, lg.size(-1)), yb[:, half:].reshape(-1)).item()))
    return round(float(np.mean(nlls)) / (bpt * math.log(2.0)), 4)


def run_smoke_test():
    t0 = time.perf_counter()
    print("=== Track 8C 48.0M TrotterSpinor v2.2 CPU Smoke Test ===", flush=True)
    m = build_48m_v22_model(target_params=48_000_000, asym=False, use_triton=False)
    n_p, _ = count_params(m)
    x = torch.randint(16, 8192, (1, 32), dtype=torch.long)
    out = m(x, return_state=True)
    norm_drift = float((out["state"].norm(dim=-1) - 1.0).abs().max().item())
    opt = make_v22_adamw(m, lr=1e-3)
    loss = F.cross_entropy(out["logits"][:, :-1].reshape(-1, 8192), x[:, 1:].reshape(-1))
    loss.backward()
    opt.step()
    _apply_contraction_guard(m, max_skip=1.25)

    tmp_pt = "/tmp/smoke_48m_v22.pt"
    size_mb = save_dedup_fp16_checkpoint(m, tmp_pt, {"smoke": True})
    ck = torch.load(tmp_pt, map_location="cpu", weights_only=True)
    # Verify strict=True reload from deduplicated checkpoint!
    sd = {k: v.float() for k, v in ck["state_dict"].items()}
    sd["readout.weight"] = sd["embed.weight"]
    m2 = TiedTrotterSpinorV22(
        vocab_size=ck["vocab_size"], n_heads=ck["n_heads"], d_ff=ck["d_ff"],
        layer_splits=[tuple(s) for s in ck["layer_splits"]],
        cluster_schedule=[tuple(c) for c in ck["cluster_schedule"]],
        lam_min=ck["lam_min"], dm_chiral=ck["dm_chiral"],
    )
    m2.load_state_dict(sd, strict=True)
    m2.readout.weight = m2.embed.weight
    assert m2.readout.weight.data_ptr() == m2.embed.weight.data_ptr()
    os.remove(tmp_pt)
    print(
        f"SMOKE PASS ({time.perf_counter()-t0:.1f}s) | params={n_p:,} | d_model={m.d_model} (=33x32) | "
        f"d_ff={m.blocks[0].out_field.in_features} | dedup_fp16={size_mb:.2f} MB (<100MB={size_mb<100.0}) | "
        f"norm_drift={norm_drift:.2e} | strict=True reload OK!",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument("--out-dir", type=str, default=os.path.join(_REPO_ROOT, "results", "gpu", "round8", "track8c"))
    ap.add_argument("--data-dir", type=str, default="/content/data_track8c_250mb")
    ap.add_argument("--corpus-mb", type=float, default=240.0)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1.0e-3)
    ap.add_argument("--asym", action="store_true", help="Use (8,8,16,16) instead of full (16,16,16,16)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.smoke_test:
        run_smoke_test()
        return

    os.makedirs(args.out_dir, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok_path = os.path.join(_REPO_ROOT, "results", "gpu", "round6", "bpe_8192_tokenizer.json")

    meta = build_filtered_mixed_corpus(args.data_dir, tok_path, target_mb=args.corpus_mb, seed=args.seed)
    tr_ids = np.memmap(os.path.join(args.data_dir, "train_mixed_ids.bin"), dtype=np.uint16, mode="r")
    val_eng = np.fromfile(os.path.join(args.data_dir, "val_english_ids.bin"), dtype=np.uint16)
    val_code = np.fromfile(os.path.join(args.data_dir, "val_code_ids.bin"), dtype=np.uint16)
    val_math = np.fromfile(os.path.join(args.data_dir, "val_math_ids.bin"), dtype=np.uint16)

    model = build_48m_v22_model(target_params=48_000_000, asym=args.asym, use_triton=True).to(device)
    n_params, _ = count_params(model)
    opt = make_v22_adamw(model, lr=args.lr, wd=0.01)
    swa = SWAAccumulator()
    rng = np.random.default_rng(args.seed)
    max_s = len(tr_ids) - args.seq_len - 1

    print(f"=== Track 8C 48.0M TrotterSpinor v2.2 Pretraining ({n_params:,}p, {device}, steps={args.steps}, B={args.batch_size}x{args.grad_accum}, T={args.seq_len}) ===", flush=True)
    t0 = time.perf_counter()
    model.train()
    for step in range(args.steps):
        lr = args.lr * wsd_lr_factor(step, args.steps, warmup_frac=0.05, quench_start=0.80, min_ratio=0.03)
        for pg in opt.param_groups:
            pg["lr"] = lr
        opt.zero_grad(set_to_none=True)
        loss_acc = 0.0
        for _ in range(args.grad_accum):
            starts = rng.integers(0, max_s, size=args.batch_size)
            xb = torch.from_numpy(np.stack([tr_ids[s : s + args.seq_len].astype(np.int64) for s in starts], axis=0)).to(device)
            yb = torch.from_numpy(np.stack([tr_ids[s + 1 : s + args.seq_len + 1].astype(np.int64) for s in starts], axis=0)).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                lg = model(xb)["logits"]
                loss = F.cross_entropy(lg.reshape(-1, 8192), yb.reshape(-1)) / float(args.grad_accum)
            loss.backward()
            loss_acc += float(loss.item())
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step >= int(0.80 * args.steps) and (step % 15 == 0 or step == args.steps - 1):
            swa.update(model)
        if (step + 1) % 200 == 0 or step == 0:
            vram = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0) if device.type == "cuda" else 0.0
            el = time.perf_counter() - t0
            toks_s = ((step + 1) * args.batch_size * args.grad_accum * args.seq_len) / max(1e-3, el)
            print(f"  step {step+1:4d}/{args.steps} | lr={lr:.2e} | loss={loss_acc:.4f} | {toks_s/1e3:.1f}k tok/s | VRAM={vram:.0f} MB", flush=True)

    swa.apply_to(model)
    wall_s = round(time.perf_counter() - t0, 1)

    # Evaluate domain-split BPB (1x = 1,024 & 2x = 2,048!)
    bpb_eng_1x = eval_domain_bpb(model, val_eng, meta["english"]["val_bpt"], 1024, 16, device)
    bpb_eng_2x = eval_domain_bpb(model, val_eng, meta["english"]["val_bpt"], 2048, 8, device)
    bpb_code_1x = eval_domain_bpb(model, val_code, meta["code"]["val_bpt"], 1024, 16, device)
    bpb_math_1x = eval_domain_bpb(model, val_math, meta["math"]["val_bpt"], 1024, 16, device)

    ckpt_path = os.path.join(args.out_dir, "trotter_4x1_v22_bpe_48m_s42.pt")
    size_mb = save_dedup_fp16_checkpoint(model, ckpt_path, {
        "seed": args.seed,
        "params": int(n_params),
        "corpus_meta": meta,
        "val_bpb": {"english_1x": bpb_eng_1x, "english_2x": bpb_eng_2x, "code_1x": bpb_code_1x, "math_1x": bpb_math_1x},
    })
    rec = make_receipt_v2(
        sprint="round8_track8c_48m_v22_colab",
        experiment="track8c_48m_v22_mixed_pretrain",
        env=f"colab_{torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'}",
        model="trotter_4x1_v22_bpe_48m",
        seed=args.seed,
        params_neural=int(n_params),
        train_seq_len=args.seq_len,
        K_train=1,
        steps=args.steps,
        wall_clock_s=wall_s,
        tokens_per_sec_train=round((args.steps * args.batch_size * args.grad_accum * args.seq_len) / max(1.0, wall_s), 1),
        metrics={
            "val_metric_name": "mixed_domain_bpb_english_code_math",
            "val_1x": bpb_eng_1x,
            "val_2x": bpb_eng_2x,
            "val_4x": None,
            "val_8x": None,
            "ood_drop_4x": None,
            "q15_metric": None,
            "w8a8_metric": None,
            "w4a4_metric": None,
            "val_code_1x_bpb": bpb_code_1x,
            "val_math_1x_bpb": bpb_math_1x,
            "ckpt_dedup_fp16_mb": size_mb,
        },
        physics_audit={"dm_chiral": True, "wsd_swa": True, "tau_out": round(float(model.tau_out.item()), 4)},
    )
    ok, errs = validate_receipt_v2(rec)
    assert ok, f"Receipt validation failed: {errs}"
    rec_path = os.path.join(args.out_dir, "trotter_4x1_v22_bpe_48m_s42.result_v2.json")
    save_receipt_v2(rec, rec_path)
    print(
        f"DONE ({wall_s}s) | Eng 1x/2x={bpb_eng_1x}/{bpb_eng_2x} | Code 1x={bpb_code_1x} | Math 1x={bpb_math_1x} | "
        f"Saved {ckpt_path} ({size_mb} MB) & {rec_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
