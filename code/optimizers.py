"""
Riemannian / Spectral Orthogonalized Optimizer (Muon-Hybrid) vs. AdamW.

Applies Newton-Schulz polar orthogonalization (spectral steepest descent on the
orthogonal/Stiefel manifold) to 2D linear weight matrices, and AdamW to 1D
physics scalars (alpha, gamma, lambda, biases) and embeddings.
"""

from __future__ import annotations
import torch
import torch.nn as nn


def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """Compute polar factor U V^T of matrix G via 5th-order Newton-Schulz iteration."""
    assert G.ndim == 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.float()
    transposed = False
    if X.size(0) > X.size(1):
        X = X.T
        transposed = True
    X = X / (X.norm() + eps)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X.to(G.dtype)


class MuonHybridOptimizer(torch.optim.Optimizer):
    """Muon (spectral orthogonalized momentum) on 2D core matrices + AdamW on scalars/embeddings."""
    def __init__(
        self,
        model: nn.Module,
        lr_muon: float = 0.015,
        lr_adam: float = 3e-3,
        momentum: float = 0.9,
        weight_decay: float = 1e-4,
    ):
        muon_params = []
        adam_params = []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if p.ndim == 2 and "embed" not in name and "readout" not in name and min(p.shape) >= 8:
                muon_params.append(p)
            else:
                adam_params.append(p)

        self.muon_opt = (
            torch.optim.SGD(muon_params, lr=lr_muon, momentum=momentum, nesterov=True, weight_decay=weight_decay)
            if muon_params else None
        )
        self.adam_opt = (
            torch.optim.AdamW(adam_params, lr=lr_adam, weight_decay=weight_decay)
            if adam_params else None
        )
        self.lr_muon = lr_muon
        self.lr_adam = lr_adam
        self.momentum = momentum
        self.weight_decay = weight_decay
        self._muon_params = muon_params
        self._muon_bufs = [torch.zeros_like(p) for p in muon_params]
        # Base Optimizer init with dummy empty defaults for scheduler compatibility
        super().__init__(list(model.parameters()), dict(lr=lr_adam))

    def zero_grad(self, set_to_none: bool = True):
        for p in self._muon_params:
            if set_to_none:
                p.grad = None
            elif p.grad is not None:
                p.grad.zero_()
        if self.adam_opt is not None:
            self.adam_opt.zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def step(self, lr_scale: float = 1.0):
        # 1. Spectral orthogonalized Muon step on 2D core matrices
        for p, buf in zip(self._muon_params, self._muon_bufs):
            if p.grad is None:
                continue
            g = p.grad
            buf.mul_(self.momentum).add_(g)
            g_nesterov = g + self.momentum * buf
            ortho = zeropower_via_newtonschulz5(g_nesterov, steps=5)
            # RMS-aligned scale: sqrt(max(m, n)) / sqrt(min(m, n)) or sqrt(m/n)
            scale = max(1.0, (p.size(0) / p.size(1)) ** 0.5)
            if self.weight_decay > 0:
                p.mul_(1.0 - self.lr_muon * lr_scale * self.weight_decay)
            p.add_(ortho, alpha=-self.lr_muon * lr_scale * scale)

        # 2. AdamW step on embeddings, readout, and 1D physics parameters
        if self.adam_opt is not None:
            for group in self.adam_opt.param_groups:
                group["lr"] = self.lr_adam * lr_scale
            self.adam_opt.step()
