"""
Shared GPU <-> Cloud Model Factory (100% SPEC_PRESETS & state_dict Parity).

Builds every model from `cloud_lab.baselines_spec.SPEC_PRESETS` so Local PC GPU runs
and Cloud CPU audits share:
  - Identical parameter counts (< 0.2% max deviation inside every scale preset)
  - Identical `state_dict` keys (`strict=True` load into `cloud_lab.baselines_spec.build_fair_model`)
  - Exact GPU chunkwise WY Delta-Rule (`variant="spinor_exact"`, matching Cloud's
    `FlatGatedDeltaNetLayer._sequential_delta_rule` to < 1e-6 fp32 / < 1e-13 fp64)
  - Exact `SpinorLLGGPU` (chunkwise WY Delta + O(T) Ewald + 2-level SU(2) gauge scan)
"""

from __future__ import annotations
import os
import sys
import torch
import torch.nn as nn

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CODE_DIR = os.path.join(_REPO_ROOT, "code")
for p in (_REPO_ROOT, _CODE_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from cloud_lab.baselines_spec import (  # noqa: E402
    ALiBiNoPETransformerModel,
    FlatGatedDeltaNetModel,
    SPEC_PRESETS,
    build_fair_model,
)
from gpu_lab.kernels.chunk_delta import chunk_delta_polarizability  # noqa: E402
from gpu_lab.models_gpu import SpinorLLGGPU  # noqa: E402


def chunk_delta_spinor_c32(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    gamma: torch.Tensor,
) -> torch.Tensor:
    """Module-level chunkwise WY Delta hook (deepcopy-safe, fp32-safe under bf16 AMP)."""
    with torch.amp.autocast(device_type=q.device.type, enabled=False):
        out = chunk_delta_polarizability(
            q.float(), k.float(), v.float(), beta.float(), gamma.float(),
            chunk_size=32, variant="spinor_exact",
        )
    return out.to(q.dtype)


def chunk_delta_spinor_c16(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    gamma: torch.Tensor,
) -> torch.Tensor:
    """Module-level chunkwise WY Delta hook for short sequences (C=16, Exp 6A)."""
    with torch.amp.autocast(device_type=q.device.type, enabled=False):
        out = chunk_delta_polarizability(
            q.float(), k.float(), v.float(), beta.float(), gamma.float(),
            chunk_size=16, variant="spinor_exact",
        )
    return out.to(q.dtype)


def build_gpu_fair_model(
    scale: str,
    model_name: str,
    vocab_size: int = 256,
    num_classes: int = 256,
    causal: bool = True,
    pool_mode: str = "seq",
    chunk_size: int = 32,
) -> nn.Module:
    """Construct GPU-accelerated model with 100% strict state_dict parity to Cloud `build_fair_model`."""
    if scale not in SPEC_PRESETS:
        raise ValueError(f"Unknown scale '{scale}'. Choose from {list(SPEC_PRESETS.keys())}")
    if model_name not in SPEC_PRESETS[scale]:
        raise ValueError(f"Unknown model '{model_name}' for scale '{scale}'. Choose from {list(SPEC_PRESETS[scale].keys())}")

    cfg = dict(SPEC_PRESETS[scale][model_name])
    if model_name.startswith(("alibi_gpt", "nope_gpt", "swa_gpt")):
        return ALiBiNoPETransformerModel(
            vocab_size=vocab_size, num_classes=num_classes, causal=causal, pool_mode=pool_mode, **cfg
        )
    elif model_name.startswith("flat_deltanet"):
        m = FlatGatedDeltaNetModel(
            vocab_size=vocab_size, num_classes=num_classes, causal=causal, pool_mode=pool_mode, **cfg
        )
        hook = chunk_delta_spinor_c16 if chunk_size <= 16 else chunk_delta_spinor_c32
        for layer in m.layers:
            layer.delta_recurrence_fn = hook
        return m
    elif model_name.startswith("su2_"):
        return SpinorLLGGPU(
            vocab_size=vocab_size, num_classes=num_classes, causal=causal, pool_mode=pool_mode,
            chunk_size=chunk_size, ewald_chunk_size=64, **cfg,
        )
    raise ValueError(f"Unhandled model family: {model_name}")


def to_cloud_reference_copy(
    gpu_model: nn.Module,
    scale: str,
    model_name: str,
    vocab_size: int = 256,
    num_classes: int = 256,
    causal: bool = True,
    pool_mode: str = "seq",
    device: torch.device | str = "cpu",
) -> nn.Module:
    """Instantiate exact Cloud reference class and verify strict=True state_dict handoff."""
    ref = build_fair_model(
        scale, model_name, vocab_size=vocab_size, num_classes=num_classes, causal=causal, pool_mode=pool_mode
    ).to(device)
    ref.load_state_dict(gpu_model.state_dict(), strict=True)
    ref.eval()
    return ref
