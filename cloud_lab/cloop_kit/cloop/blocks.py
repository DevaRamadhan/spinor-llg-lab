"""Reference blocks: simple, exact stand-ins for C's DP2 and window blocks.

They exist to test the loop machinery (decode parity, gradients, resume, parameter count)
and to run the tiny twins when C's own tiny blocks are not wired in. They are not C's
kernels: the DP2 recurrence runs token by token and the window builds a full band mask, so
they are slow beyond a few hundred tokens. Swap in C's blocks through a block factory
(see models.make_stack and README.md).

Kit v1.1 mirrors hardened C where it matters for the audit:
    DP2     Gated DeltaNet ordering (decay, then the Householder erase/write), so every
            factor has eigenvalue gamma(1 - beta) in (-1, 1) along its key; output
            o_proj(mem * sigmoid(o_gate)) with no per-head norm, as in C.
    window  QK-norm, clamped temperature, sink logit; output soft cap 24 tanh(x / 24)
            elementwise (the d % 3 vector cap is gone).
State protocol: None = stateless whole-sequence forward; FRESH = start of a sequence in
stateful mode; anything else continues a sequence. Both stateful kinds return a state.
"""
from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import config as C

from .loop import FRESH, inv_softplus, rms


class RMSNorm(nn.Module):
    """RMSNorm with a learned gain (used as C's pre-norms and final norm)."""

    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return rms(x, self.eps) * self.weight.to(x.dtype)


class SwiGLU(nn.Module):
    def __init__(self, d: int, hidden: int):
        super().__init__()
        self.w1 = nn.Linear(d, hidden, bias=False)
        self.w3 = nn.Linear(d, hidden, bias=False)
        self.w2 = nn.Linear(hidden, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


def dp2_eigenvalue(gamma: float, beta: float, ordering: str = "gated_deltanet") -> float:
    """Eigenvalue of one DP2 factor along its unit key.

    gated_deltanet  S <- gamma S, then S <- S - beta (S k - v) k^T:   gamma (1 - beta)
    spinor_exact    M <- gamma M + beta k (v - M^T k)^T (C's old kernel):  gamma - beta
    """
    if ordering == "gated_deltanet":
        return gamma * (1.0 - beta)
    if ordering == "spinor_exact":
        return gamma - beta
    raise ValueError(f"unknown ordering {ordering!r}")


def expansive(gamma: float, beta: float, ordering: str = "gated_deltanet") -> bool:
    """True only if a DP2 factor is strictly expansive along its key: eigenvalue < -1.

    Exactly -1 (gamma = 1 and beta = 2, which fp32 reaches once the beta logit is about 16.6)
    is a norm-preserving reflection, the way a DP2 head holds S3 state over long sequences.
    With the Gated DeltaNet order, gamma (1 - beta) never goes below -1 in fp32 or bf16, so a
    positive count means a kernel still uses another order or lets beta exceed 2."""
    return dp2_eigenvalue(gamma, beta, ordering) < C.EXPANSIVE_EIG


class ReferenceDP2(nn.Module):
    """Gated DeltaProduct with n_h Householder steps per token (exact, sequential).

    Per head:  S <- alpha_t * S;  for i = 1..n_h:  S <- S - beta_ti (S k_ti - v_ti) k_ti^T;
    output o_t = S q_t, gated by sigmoid(o_gate) and projected (C's output path).
    Keys and queries are SiLU then L2-normalised, so with beta in [0, 2] each factor has
    eigenvalue alpha (1 - beta) in (-1, 1) along its key. The recurrence runs in at least
    fp32. State: (B, H, d_v, d_k).
    out_norm=True and gate="silu" give the Gated DeltaNet paper's output path instead.
    """

    def __init__(self, d: int, n_heads: int, d_k: int, d_v: int, n_h: int = 2,
                 beta_max: float = 2.0, decay_bias: float = 4.0,
                 out_norm: bool = False, gate: str = "sigmoid"):
        super().__init__()
        if gate not in ("sigmoid", "silu"):
            raise ValueError("gate must be 'sigmoid' or 'silu'")
        self.H, self.dk, self.dv, self.nh, self.beta_max = n_heads, d_k, d_v, n_h, beta_max
        self.out_norm, self.gate_kind = out_norm, gate
        self.q = nn.Linear(d, n_heads * d_k, bias=False)
        self.k = nn.Linear(d, n_h * n_heads * d_k, bias=False)
        self.v = nn.Linear(d, n_h * n_heads * d_v, bias=False)
        self.b = nn.Linear(d, n_h * n_heads)        # beta logits
        self.a = nn.Linear(d, n_heads)              # decay logits
        self.g = nn.Linear(d, n_heads * d_v, bias=False)
        self.o = nn.Linear(n_heads * d_v, d, bias=False)
        nn.init.zeros_(self.b.bias)
        nn.init.constant_(self.a.bias, decay_bias)  # alpha starts near 0.98
        self.last_stats: Optional[dict] = None

    def forward(self, x: torch.Tensor, state=None) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, _ = x.shape
        H, dk, dv, nh = self.H, self.dk, self.dv, self.nh
        wd = torch.promote_types(x.dtype, torch.float32)
        q = F.normalize(F.silu(self.q(x)).view(B, T, H, dk), dim=-1).to(wd)
        k = F.normalize(F.silu(self.k(x)).view(B, T, nh, H, dk), dim=-1).to(wd)
        v = self.v(x).view(B, T, nh, H, dv).to(wd)
        beta = (self.beta_max * torch.sigmoid(self.b(x))).view(B, T, nh, H).to(wd)
        alpha = torch.sigmoid(self.a(x)).to(wd)                         # (B, T, H)
        fresh = state is None or state is FRESH
        S = x.new_zeros(B, H, dv, dk, dtype=wd) if fresh else state.to(wd)
        outs = []
        for t in range(T):
            S = S * alpha[:, t, :, None, None]                       # decay first (GDN order)
            for i in range(nh):
                kt, vt, bt = k[:, t, i], v[:, t, i], beta[:, t, i]
                err = torch.einsum("bhvk,bhk->bhv", S, kt) - vt
                S = S - bt[..., None, None] * torch.einsum("bhv,bhk->bhvk", err, kt)
            outs.append(torch.einsum("bhvk,bhk->bhv", S, q[:, t]))
        o = torch.stack(outs, dim=1)                                    # (B, T, H, dv)
        if self.out_norm:
            o = rms(o)
        o = o.to(x.dtype)
        gate_in = self.g(x).view(B, T, H, dv)
        gate = torch.sigmoid(gate_in) if self.gate_kind == "sigmoid" else F.silu(gate_in)
        y = self.o((o * gate).reshape(B, T, H * dv))
        self.last_stats = {"dp2_state_norm": float(S.detach().norm(dim=(-2, -1)).mean())}
        return y, S


def rope(x: torch.Tensor, pos: torch.Tensor, base: float = 10000.0) -> torch.Tensor:
    """Rotary embedding. x: (B, T, H, D) with D even; pos: (T,) absolute positions."""
    D = x.shape[-1]
    half = D // 2
    inv = 1.0 / (base ** (torch.arange(half, device=x.device, dtype=torch.float64) * 2.0 / D))
    ang = pos.to(device=x.device, dtype=torch.float64)[:, None] * inv[None, :]
    cos = ang.cos().to(x.dtype)[None, :, None, :]
    sin = ang.sin().to(x.dtype)[None, :, None, :]
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class ReferenceWindow(nn.Module):
    """Sliding-window attention: GQA, QK-norm, clamped per-head temperature, RoPE, sink.

    The query at position t sees keys at positions t-W+1..t. Queries and keys are
    L2-normalised; logits are tau_h * cos(q, k) with tau_h = min(softplus(raw_h), tau_max),
    raw initialised so tau spans tau_range across heads. A learnable per-head sink logit
    joins the softmax with a zero value. The attention output gets an elementwise soft cap
    out_cap * tanh(a / out_cap) before the output projection, as C's window does with its
    spatial_bound (kit v1.2: out_cap = config.WINDOW_CAP = 2.0; None turns it off).
    State: the last W keys and values.
    """

    def __init__(self, d: int, n_q_heads: int, n_kv_heads: int, d_head: int, window: int,
                 tau_range: Tuple[float, float] = (6.0, 14.0), tau_max: float = 30.0,
                 rope_base: float = 10000.0, out_cap: Optional[float] = C.WINDOW_CAP):
        super().__init__()
        if n_q_heads % n_kv_heads:
            raise ValueError("n_q_heads must be a multiple of n_kv_heads")
        if d_head % 2:
            raise ValueError("d_head must be even for RoPE")
        self.Hq, self.Hk, self.dh, self.W = n_q_heads, n_kv_heads, d_head, window
        self.tau_max, self.rope_base, self.out_cap = tau_max, rope_base, out_cap
        self.q = nn.Linear(d, n_q_heads * d_head, bias=False)
        self.k = nn.Linear(d, n_kv_heads * d_head, bias=False)
        self.v = nn.Linear(d, n_kv_heads * d_head, bias=False)
        self.o = nn.Linear(n_q_heads * d_head, d, bias=False)
        taus = torch.linspace(tau_range[0], tau_range[1], n_q_heads)
        self.tau_raw = nn.Parameter(torch.tensor([inv_softplus(float(t)) for t in taus]))
        self.sink = nn.Parameter(torch.zeros(n_q_heads))
        self.last_stats: Optional[dict] = None

    def tau(self) -> torch.Tensor:
        return F.softplus(self.tau_raw).clamp(max=self.tau_max)

    def forward(self, x: torch.Tensor, state=None):
        B, T, _ = x.shape
        Hq, Hk, dh, W = self.Hq, self.Hk, self.dh, self.W
        fresh = state is None or state is FRESH
        pos0 = 0 if fresh else int(state["pos"])
        pos = torch.arange(pos0, pos0 + T, device=x.device)
        q = rope(F.normalize(self.q(x).view(B, T, Hq, dh), dim=-1), pos, self.rope_base)
        k = rope(F.normalize(self.k(x).view(B, T, Hk, dh), dim=-1), pos, self.rope_base)
        v = self.v(x).view(B, T, Hk, dh)
        if fresh:
            K, V, kpos = k, v, pos
        else:
            K = torch.cat([state["k"], k], dim=1)
            V = torch.cat([state["v"], v], dim=1)
            kpos = torch.cat([state["kpos"], pos])
        rep = Hq // Hk
        Kr, Vr = K.repeat_interleave(rep, dim=2), V.repeat_interleave(rep, dim=2)
        scores = torch.einsum("bthd,bshd->bhts", q, Kr) * self.tau().to(q.dtype)[None, :, None, None]
        allowed = (kpos[None, :] <= pos[:, None]) & (kpos[None, :] > pos[:, None] - W)
        scores = scores.masked_fill(~allowed, float("-inf"))
        sink = self.sink.to(scores.dtype)[None, :, None, None].expand(B, Hq, T, 1)
        p = torch.softmax(torch.cat([scores, sink], dim=-1), dim=-1)[..., :-1]
        out = torch.einsum("bhts,bshd->bthd", p, Vr).reshape(B, T, Hq * dh)
        keep = kpos > pos0 + T - 1 - W
        new_state = {"k": K[:, keep], "v": V[:, keep], "kpos": kpos[keep], "pos": pos0 + T}
        self.last_stats = {"window_max_logit": float(scores.detach().max())}
        return self.o(self.cap(out)), new_state

    def cap(self, a: torch.Tensor) -> torch.Tensor:
        """Elementwise soft cap on the pre-projection attention output."""
        if self.out_cap is None:
            return a
        return self.out_cap * torch.tanh(a / self.out_cap)


class PreNormBlock(nn.Module):
    """C-style block: x + mixer(norm1(x)), then x + ffn(norm2(x))."""

    def __init__(self, d: int, mixer: nn.Module, ffn: nn.Module, kind: str = ""):
        super().__init__()
        self.kind = kind
        self.norm1 = RMSNorm(d)
        self.mixer = mixer
        self.norm2 = RMSNorm(d)
        self.ffn = ffn

    def forward(self, x: torch.Tensor, state=None):
        m, state = self.mixer(self.norm1(x), state)
        x = x + m
        x = x + self.ffn(self.norm2(x))
        return x, state
