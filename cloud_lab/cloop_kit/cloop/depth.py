"""r_pre sampling for the loop arms (paper, Section 7.3 rule iv).

Draw r_pre once per optimizer step, not per micro-batch, with the same value on every GPU.
Seed it from the run seed plus DEPTH_SEED_OFFSET, never from the data-order RNG, so the
loop arms see exactly C24's data order. Save its state in every checkpoint.
"""
from __future__ import annotations

import random
from typing import Optional

import torch

from . import config as C


def depth_seed(run_seed: int) -> int:
    return run_seed + C.DEPTH_SEED_OFFSET


def broadcast_device(backend: str) -> torch.device:
    """NCCL broadcasts need a CUDA tensor on this rank's device; other backends use the CPU."""
    if backend == "nccl":
        return torch.device("cuda", torch.cuda.current_device())
    return torch.device("cpu")


class DepthSampler:
    """r_pre ~ U{0..r_pre_max}, reproducible and checkpointable."""

    def __init__(self, seed: int, r_pre_max: int = C.R_PRE_MAX):
        self.r_pre_max = r_pre_max
        self._rng = random.Random(seed)
        self.draws = 0

    def draw(self) -> int:
        self.draws += 1
        return self._rng.randint(0, self.r_pre_max)

    def draw_synced(self, device: Optional[torch.device] = None, group=None) -> int:
        """Draw, then broadcast the group's first rank's value (a guard if ranks ever drift)."""
        r = self.draw()
        dist = torch.distributed
        if dist.is_available() and dist.is_initialized():
            if device is None:
                device = broadcast_device(dist.get_backend(group))   # audit finding 4A
            t = torch.tensor([r], dtype=torch.long, device=device)
            src = 0 if group is None else dist.get_global_rank(group, 0)
            dist.broadcast(t, src=src, group=group)
            r = int(t.item())
        return r

    def state_dict(self) -> dict:
        return {"r_pre_max": self.r_pre_max, "rng": self._rng.getstate(), "draws": self.draws}

    def load_state_dict(self, sd: dict) -> None:
        self.r_pre_max = sd["r_pre_max"]
        self._rng.setstate(sd["rng"])
        self.draws = sd["draws"]
