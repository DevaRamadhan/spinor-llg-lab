"""
Round 6 Track 6A & 6B — Parameter- & FLOP-Matched `32.00M` Subword BPE (`V = 8,192`) Models
+ Track 5E Boundary-Precision Real SM 8.9 Tensor Core Quantization Converter.

Exact `32.00M` (< 0.05% spread, ~1.0x FLOP parity) Tied-Embedding Models:
  1. `trotter_6x1_bpe_32m`   : Stacked 6x1 TrotterSpinor (H=240, d=720, zero LayerNorm, O(1) state, 0 KV cache)
  2. `trotter_4x1_bpe_32m`   : Stacked 4x1 TrotterSpinor (H=288, d=864, zero LayerNorm, O(1) state, 0 KV cache)
  3. `flat_deltanet_bpe_32m` : Stacked 6L Flat-Gated-DeltaNet (d=768, H=12, Pre-RMSNorm + SwiGLU, O(1) state)
  4. `alibi_gpt_bpe_32m`     : Stacked 6L ALiBi-GPT (d=768, H=12, Pre-RMSNorm + SwiGLU, full O(T) KV cache)

Fairness & Audit Safeguards:
  - Tied embeddings (`readout.weight = embed.weight`) across ALL 4 models with matched initial logit std (~0.55-0.62).
  - Flat models override `forward()` to skip the redundant `V=8,192` `logits_prev` GEMM (exact parity with Cloud's
    `TiedALiBiTeacher` in `exp17a_subword_sphere_transplant.py`, preserving 100% `strict=True` state_dict keys!).
  - Symmetric precision contract (Cloud Audit `27a32f2` Note A): tiny `<0.2%` depthwise `Conv1d` (`qkv_conv` on
    TrotterSpinor, `q/k/v_conv` on Flat-DeltaNet) remain in BF16 on CUDA cores while ALL `nn.Linear` bulk GEMMs run
    on real SM 8.9 Tensor Cores (`torch._int_mm` / `torch._scaled_mm`).
  - Track 5E Boundary Precision (`convert_bpe_to_sm89`): supports Full-Model W4A4, Boundary-BF16 (`readout` BF16 +
    100% bulk W4A4), and Boundary-INT8 (`readout` SM89 INT8 + 100% bulk W4A4).
"""

from __future__ import annotations
import copy
import math
import os
import sys
from typing import Any, Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CODE_DIR = os.path.join(_REPO_ROOT, "code")
for p in (_REPO_ROOT, _CODE_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from models import count_params, cross3, normalize_s2  # noqa: E402
from cloud_lab.baselines_spec import ALiBiNoPETransformerModel, FlatGatedDeltaNetModel  # noqa: E402
from cloud_lab.exp14_stacked_loop_flop_parity import _solve_dff  # noqa: E402
from gpu_lab.factory import chunk_delta_spinor_c32  # noqa: E402
from gpu_lab.kernels.sm89_quant_linear import SM89FP8Linear, SM89IntLinear  # noqa: E402
from gpu_lab.trotter_spinor_gpu import TrotterSpinorGPU  # noqa: E402

BPE_VOCAB_SIZE = 8192


class TiedTrotterSpinorBPE(TrotterSpinorGPU):
    """Weight-tied Subword BPE `TrotterSpinorGPU` with calibrated logit-scale embed init."""

    def __init__(
        self,
        vocab_size: int = BPE_VOCAB_SIZE,
        n_heads: int = 240,
        d_ff: int = 850,
        layer_splits: Optional[List[Tuple[int, int, int]]] = None,
        K_per_layer: int = 1,
        cluster_g: int = 4,
        d_k: int = 16,
        lam_min: float = 0.05,
        dt: float = 0.55,
        h_max: float = 4.0,
        spatial_bound: float = 2.0,
        use_triton: bool = True,
    ):
        super().__init__(
            vocab_size=vocab_size,
            num_classes=vocab_size,
            n_heads=n_heads,
            d_ff=d_ff,
            layer_splits=layer_splits,
            K_per_layer=K_per_layer,
            cluster_g=cluster_g,
            d_k=d_k,
            lam_min=lam_min,
            dt=dt,
            h_max=h_max,
            spatial_bound=spatial_bound,
            use_triton=use_triton,
        )
        # Calibrate tied embed std to 0.015: since s_h = h_emb_h / ||h_emb_h||, self-token dot product
        # scales as O(H * std). At H=240..288, std=0.015 keeps initial self-token logit < 6 so step-0 CE ~= ln(8192) = 9.01!
        nn.init.normal_(self.embed.weight, std=0.015)
        nn.init.zeros_(self.readout.bias)
        self.readout.weight = self.embed.weight


class TiedFlatDeltaNetBPE(FlatGatedDeltaNetModel):
    """Weight-tied Subword BPE `FlatGatedDeltaNetModel` (skips unused `V=8192` `logits_prev` GEMM)."""

    def __init__(
        self,
        vocab_size: int = BPE_VOCAB_SIZE,
        d_model: int = 768,
        n_heads: int = 12,
        d_ff: int = 768,
        K: int = 6,
    ):
        super().__init__(
            vocab_size=vocab_size,
            num_classes=vocab_size,
            d_model=d_model,
            n_heads=n_heads,
            d_ff=d_ff,
            K=K,
            looped=False,
            causal=True,
            pool_mode="seq",
        )
        nn.init.normal_(self.embed.weight, std=0.02)
        nn.init.zeros_(self.readout.bias)
        self.readout.weight = self.embed.weight
        for layer in self.layers:
            layer.delta_recurrence_fn = chunk_delta_spinor_c32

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
        h_prev = h
        for layer in self.layers:
            h_prev = h
            h = layer(h, mask=mask)
        denom = h.pow(2).mean().detach().clamp_min(1e-4)
        rho_term = (h - h_prev).pow(2).mean() / denom
        out: Dict[str, torch.Tensor] = {
            "logits": self.readout(self.final_norm(h)),
            "rho_term": rho_term,
        }
        if return_state:
            out["state"] = h
            out["h_ext"] = h0
        return out


class TiedALiBiGPTBPE(ALiBiNoPETransformerModel):
    """Weight-tied Subword BPE `ALiBiNoPETransformerModel` (skips unused `V=8192` `logits_prev` GEMM)."""

    def __init__(
        self,
        vocab_size: int = BPE_VOCAB_SIZE,
        d_model: int = 768,
        n_heads: int = 12,
        d_ff: int = 1024,
        K: int = 6,
        pos_mode: str = "alibi",
    ):
        super().__init__(
            vocab_size=vocab_size,
            num_classes=vocab_size,
            d_model=d_model,
            n_heads=n_heads,
            d_ff=d_ff,
            K=K,
            pos_mode=pos_mode,
            looped=False,
            causal=True,
            pool_mode="seq",
        )
        nn.init.normal_(self.embed.weight, std=0.02)
        nn.init.zeros_(self.readout.bias)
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
        h_prev = h
        for layer in self.layers:
            h_prev = h
            h = layer(h, mask=mask)
        denom = h.pow(2).mean().detach().clamp_min(1e-4)
        rho_term = (h - h_prev).pow(2).mean() / denom
        out: Dict[str, torch.Tensor] = {
            "logits": self.readout(self.final_norm(h)),
            "rho_term": rho_term,
        }
        if return_state:
            out["state"] = h
            out["h_ext"] = h0
        return out


# =============================================================================
# Parameter- & FLOP-Parity 32.00M Factory (`V = 8,192`, Tied Embeddings)
# =============================================================================

BPE_32M_MODELS = [
    "trotter_6x1_bpe_32m",
    "trotter_4x1_bpe_32m",
    "flat_deltanet_bpe_32m",
    "alibi_gpt_bpe_32m",
]


def build_bpe_32m_model(
    name: str,
    vocab_size: int = BPE_VOCAB_SIZE,
    target_params: int = 32_000_000,
    use_triton: bool = True,
) -> nn.Module:
    """Build exact 32.00M tied-embedding BPE model (<0.05% spread across all 4 architectures)."""
    if name == "trotter_6x1_bpe_32m":
        splits = [
            (48, 192, 0), (48, 192, 0), (32, 160, 48),
            (48, 192, 0), (32, 160, 48), (48, 192, 0),
        ]
        return _solve_dff(
            lambda dff: TiedTrotterSpinorBPE(
                vocab_size=vocab_size, n_heads=240, d_ff=dff, layer_splits=splits,
                K_per_layer=1, cluster_g=4, d_k=16, lam_min=0.05, use_triton=use_triton,
            ),
            target_params,
            lo=128,
            hi=2400,
        )
    if name == "trotter_4x1_bpe_32m":
        splits = [(64, 224, 0), (64, 224, 0), (48, 192, 48), (64, 224, 0)]
        return _solve_dff(
            lambda dff: TiedTrotterSpinorBPE(
                vocab_size=vocab_size, n_heads=288, d_ff=dff, layer_splits=splits,
                K_per_layer=1, cluster_g=4, d_k=16, lam_min=0.05, use_triton=use_triton,
            ),
            target_params,
            lo=128,
            hi=2800,
        )
    if name == "flat_deltanet_bpe_32m":
        return _solve_dff(
            lambda dff: TiedFlatDeltaNetBPE(vocab_size=vocab_size, d_model=768, n_heads=12, d_ff=dff, K=6),
            target_params,
            lo=128,
            hi=2800,
        )
    if name == "alibi_gpt_bpe_32m":
        return _solve_dff(
            lambda dff: TiedALiBiGPTBPE(vocab_size=vocab_size, d_model=768, n_heads=12, d_ff=dff, K=6, pos_mode="alibi"),
            target_params,
            lo=128,
            hi=2800,
        )
    raise ValueError(f"Unknown BPE 32M model: {name}")


def convert_bpe_to_sm89(
    model: nn.Module,
    bulk_mode: str = "int4_pc_ptk",
    boundary_mode: str = "bf16",  # "bf16" | "int8_pc_ptk" | "same"
) -> nn.Module:
    """Deep-copy `model` and convert linear layers to real SM 8.9 Tensor Core kernels with Track 5E Boundary control.

    - `boundary_mode="same"`        : quantize `readout` identically to bulk (Full-Model quantization).
    - `boundary_mode="bf16"`        : keep `readout` as BF16 nn.Linear, quantize 100% of interior bulk linears!
    - `boundary_mode="int8_pc_ptk"` : quantize `readout` to SM 8.9 INT8 (`qmax=127`), 100% of bulk to `bulk_mode`!
    Tiny `<0.2%` depthwise `Conv1d` (`qkv_conv` / `q_conv`/`k_conv`/`v_conv`) remain in BF16 symmetrically.
    """
    m = copy.deepcopy(model)
    m.eval()

    def _make_sm89(lin: nn.Linear, mode: str) -> nn.Module:
        if mode == "fp8":
            return SM89FP8Linear(lin)
        if mode == "int8_pc_ptk":
            return SM89IntLinear(lin, qmax=127, per_channel=True, per_token=True)
        if mode == "int8_pt":
            return SM89IntLinear(lin, qmax=127, per_channel=False, per_token=False)
        if mode == "int4_pc_ptk":
            return SM89IntLinear(lin, qmax=7, per_channel=True, per_token=True)
        if mode == "int4_pt":
            return SM89IntLinear(lin, qmax=7, per_channel=False, per_token=False)
        raise ValueError(f"Unknown SM89 mode: {mode}")

    def _replace(parent: nn.Module, prefix: str = ""):
        for name, child in list(parent.named_children()):
            full = f"{prefix}.{name}" if prefix else name
            if isinstance(child, nn.Linear):
                is_boundary = (name == "readout" or full.endswith(".readout"))
                if is_boundary:
                    if boundary_mode == "bf16":
                        continue
                    elif boundary_mode == "int8_pc_ptk":
                        setattr(parent, name, _make_sm89(child, "int8_pc_ptk"))
                    elif boundary_mode == "same":
                        setattr(parent, name, _make_sm89(child, bulk_mode))
                    else:
                        raise ValueError(f"Unknown boundary_mode: {boundary_mode}")
                else:
                    setattr(parent, name, _make_sm89(child, bulk_mode))
            else:
                _replace(child, full)

    _replace(m)
    if hasattr(m, "enable_triton"):
        m.enable_triton(True)
    return m
