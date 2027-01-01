"""Training loss shared by every arm: cross-entropy plus z-loss (hardened C's guard)."""
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn.functional as F

from . import config as C


def lm_loss(logits: torch.Tensor, targets: torch.Tensor, z_coef: float = C.Z_LOSS,
            ignore_index: int = -100) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(total, cross-entropy, z-loss). z-loss = mean over counted tokens of logsumexp(logits)^2,
    computed in at least fp32 (bf16 logits are upcast). Use the same coefficient for C24, the
    loop arms and both tiny twins."""
    wd = torch.promote_types(logits.dtype, torch.float32)
    flat = logits.to(wd).reshape(-1, logits.shape[-1])
    tgt = targets.reshape(-1)
    keep = tgt != ignore_index
    ce = F.cross_entropy(flat, tgt, ignore_index=ignore_index)
    lse = torch.logsumexp(flat[keep], dim=-1)
    z = lse.pow(2).mean() if lse.numel() else flat.new_zeros(())
    return ce + z_coef * z, ce, z
