"""The paper's loop wrapped around C's own blocks.

Forward pass (paper: Theorem 1, Limits 3-4; Section 7.3, rules i-iv):

    e   = RMS(Prelude(Embed(x)))          anchor: the post-prelude state, never detached
    s_0 = e
    pass r = 1..R:
        z <- Q s_{r-1}                    cycle bridge (rule ii); Q = I at the start
        for core block j = 1..4:
            z <- RMS(z + gamma_a[j] * RMS(mixer_j(z)))
            z <- RMS(z + gamma_m[j] * (RMS(ffn_j(z)) + lambda[j] * e))
        s_r = z
    logits = readout_scale * Readout(FinalNorm(Coda(c * s_R)))   tied embedding readout

RMS has no gain. gamma_a, gamma_m, lambda and Q are shared by every pass (rule i).
Training (rule iv, eq. 7.7): r_pre ~ U{0..5} passes under no_grad, then s is detached
(also when r_pre = 0), then 2 passes with gradient. The prelude still gets a gradient on
every step through the anchor e (rule iii).

Branch normalisation (kit v1.2). Each branch output is RMS-normalised before the step, so a
sub-block moves the unit state by gamma whatever the scale of the block's weights. The paper's
gamma = 0.2 presumes branch outputs at the state's scale; C's blocks, initialised for a
pre-norm residual of RMS ~0.02-0.3, write outputs ~0.01, and without this the core took steps
~50x smaller than the paper's and learned ~40x slower than the same blocks in C24. The
normalisation also keeps the step bounded during training, when the optimizer grows the
output projections (a fixed gain does not: see config.py). gamma is set by the step-0 rule
in models.choose_gamma (edge of chaos; 0.1 at the reference shapes), lambda follows it so the
anchor stays at the paper's 0.05, and every weight keeps C24's initialisation.
branch_norm=False gives the v1.1 loop.

Exit scale (kit v1.2). c is a learnable scale that starts at rho, the RMS of the unlooped
counterpart's residual where the core ends (models.measure_rho), so the coda sees a stream at
C24's scale. It exists only when there is a coda.

Block protocol (what C's blocks must provide; see README.md):
    block.mixer(x, state) -> (y, new_state)   x is (B, T, d).
        state None    stateless whole-sequence forward (training); may return None.
        state FRESH   start of a sequence in stateful mode (prefill or decode);
                      must return the new state.
        other state   continue that sequence; must return the new state.
        Whole-sequence and token-by-token calls must give the same y.
    block.ffn(x) -> y
    block(x, state) -> (x_out, new_state)     the usual pre-norm residual block, used for
                                              the prelude, the coda and C24 itself.
    Pre-norm modules named norm1 / norm2 (configurable) are removed from core blocks.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import config as C

State = Any


class _Fresh:
    """Sentinel state: the start of a sequence in stateful (prefill or decode) mode.

    It is distinct from None, which means a stateless whole-sequence forward. A mixer given
    FRESH must start from an empty state and return the state it ends in (audit finding 3B).
    """
    __slots__ = ()

    def __repr__(self) -> str:
        return "FRESH"

    def __reduce__(self):
        return "FRESH"


FRESH = _Fresh()


def is_fresh(state: Any) -> bool:
    return state is FRESH


def _up(t: torch.Tensor) -> torch.Tensor:
    """Promote bf16 or fp16 to fp32; leave fp32 and fp64 as they are."""
    return t.to(torch.promote_types(t.dtype, torch.float32))


def rms(x: torch.Tensor, eps: float = C.RMS_EPS) -> torch.Tensor:
    """Affine-free RMSNorm computed in at least fp32: each token leaves with mean square 1."""
    x32 = _up(x)
    y = x32 * torch.rsqrt(x32.pow(2).mean(dim=-1, keepdim=True) + eps)
    return y.to(x.dtype)


def inv_softplus(y: float) -> float:
    """The raw value whose softplus is y (y > 0)."""
    if y <= 0:
        raise ValueError("softplus target must be positive")
    return math.log(math.expm1(y))


@torch.no_grad()
def token_cosine(s: torch.Tensor) -> float:
    """Mean cosine between distinct token states of a sequence, averaged over the batch."""
    u = F.normalize(_up(s), dim=-1)
    T = u.shape[-2]
    if T < 2:
        return float("nan")
    tot = u.sum(dim=-2)
    return ((tot.pow(2).sum(-1) - T) / (T * (T - 1))).mean().item()


class CycleBridge(nn.Module):
    """Block-diagonal rotation applied at every pass entry (paper, Section 7.3 rule ii).

    Each block of `block` channels gets Q_b = exp(A_b - A_b^T). A = 0 at the start, so Q = I.
    """

    def __init__(self, d: int, block: int = C.BRIDGE_BLOCK):
        super().__init__()
        if d % block:
            raise ValueError(f"d = {d} is not a multiple of the bridge block {block}")
        self.block = block
        self.A = nn.Parameter(torch.zeros(d // block, block, block))

    def matrix(self) -> torch.Tensor:
        A = _up(self.A)
        return torch.linalg.matrix_exp(A - A.transpose(-1, -2))

    def forward(self, s: torch.Tensor, Q: Optional[torch.Tensor] = None) -> torch.Tensor:
        if Q is None:
            Q = self.matrix()
        shape = s.shape
        z = _up(s).reshape(*shape[:-1], shape[-1] // self.block, self.block)
        z = torch.einsum("...gi,gji->...gj", z, Q.to(z.dtype))
        return z.reshape(shape).to(s.dtype)

    @torch.no_grad()
    def deviation(self) -> torch.Tensor:
        """Frobenius norm of Q_b - I for each block."""
        Q = self.matrix()
        eye = torch.eye(self.block, dtype=Q.dtype, device=Q.device)
        return torch.linalg.matrix_norm(Q - eye)


@torch.no_grad()
def _note(rec: Dict[str, Any], blk: nn.Module, j: int, sub: str,
          u: torch.Tensor, z: torch.Tensor) -> None:
    """Record min ||z + gamma * branch|| / ||z|| over tokens, and the mixer's own stats."""
    ratio = (_up(u).norm(dim=-1) / _up(z).norm(dim=-1).clamp_min(1e-12)).min().item()
    p = rec.get("pass", 0)
    rec.setdefault("near_zero", []).append(
        {"pass": p, "block": j, "sublayer": sub, "min_ratio": ratio})
    if sub == "mixer":
        stats = getattr(blk.mixer, "last_stats", None)
        if stats:
            rec.setdefault("mixer_stats", []).append({"pass": p, "block": j, **stats})


def reinit_out_proj(blocks: Sequence[nn.Module], suffixes: Sequence[str], std: float,
                    seed: int) -> List[str]:
    """Redraw every parameter whose name ends in one of `suffixes` from N(0, std^2), in block
    order, from a generator seeded with `seed` (so the same blocks always get the same values).
    Fails if a block has no such parameter. Returns the names it redrew."""
    g, names = torch.Generator().manual_seed(seed), []
    for j, blk in enumerate(blocks):
        hit = False
        for name, p in blk.named_parameters():
            if any(name.endswith(sfx) for sfx in suffixes):
                with torch.no_grad():
                    p.copy_(torch.randn(p.shape, generator=g, dtype=torch.float64)
                            .mul_(std).to(p.dtype))
                names.append(f"blocks.{j}.{name}")
                hit = True
        if not hit:
            raise ValueError(f"core block {j} has no parameter ending in any of "
                             f"{tuple(suffixes)}; set core_out_suffixes")
    return names


class LoopCore(nn.Module):
    """C24's middle blocks run as small post-RMSNorm steps, with tied scalars and a bridge.

    branch_norm: RMS-normalise each branch output before its step (kit v1.2 default), which
    makes every step exactly gamma; False gives the v1.1 loop.
    init_lambda: None (default) sets lambda = config.ANCHOR / init_gamma, so the anchor
    gamma_m * lambda * e starts at the paper's 0.05 whatever gamma is.
    core_out_suffixes / core_out_std: if core_out_std is a number, parameters whose names end
    in one of the suffixes are redrawn from N(0, core_out_std^2) (C's names are in
    config.C_CORE_OUT_SUFFIXES). The call fails if a block has none of them, so a misnamed
    projection cannot slip through. core_out_std=None keeps the blocks' own initialisation.
    """

    def __init__(self, blocks: Sequence[nn.Module], d: int, *, bridge: bool = True,
                 bridge_block: int = C.BRIDGE_BLOCK, init_gamma: float = C.INIT_GAMMA,
                 init_lambda: Optional[float] = None, branch_norm: bool = C.BRANCH_NORM,
                 prenorm_names: Sequence[str] = ("norm1", "norm2"),
                 core_out_suffixes: Optional[Sequence[str]] = C.REF_CORE_OUT_SUFFIXES,
                 core_out_std: Optional[float] = None, reinit_seed: int = 0):
        super().__init__()
        self.blocks = nn.ModuleList(blocks)
        self.stripped_params = 0
        for blk in self.blocks:
            if not (hasattr(blk, "mixer") and hasattr(blk, "ffn")):
                raise TypeError("core blocks must expose .mixer(x, state) and .ffn(x)")
            for name in prenorm_names:
                mod = getattr(blk, name, None)
                if isinstance(mod, nn.Module) and not isinstance(mod, nn.Identity):
                    self.stripped_params += sum(p.numel() for p in mod.parameters())
                    setattr(blk, name, nn.Identity())   # unused params would break DDP
        self.branch_norm = bool(branch_norm)
        if core_out_std is not None and not core_out_suffixes:
            raise ValueError("core_out_std needs core_out_suffixes to find the output projections")
        self.reinit_params: List[str] = (
            reinit_out_proj(self.blocks, core_out_suffixes, core_out_std, reinit_seed)
            if core_out_std is not None else [])
        n = len(self.blocks)
        if init_lambda is None:                  # keep the anchor gamma_m * lambda at config.ANCHOR
            init_lambda = C.ANCHOR / init_gamma
        self.g_a_raw = nn.Parameter(torch.full((n,), inv_softplus(init_gamma)))
        self.g_m_raw = nn.Parameter(torch.full((n,), inv_softplus(init_gamma)))
        self.lam_raw = nn.Parameter(torch.full((n,), inv_softplus(init_lambda)))
        self.bridge = CycleBridge(d, bridge_block) if bridge else None
        self.record: Optional[Dict[str, Any]] = None   # set to {} to collect diagnostics

    def scalars(self):
        """(gamma_a, gamma_m, lambda), one value per core block, shared by every pass."""
        return F.softplus(self.g_a_raw), F.softplus(self.g_m_raw), F.softplus(self.lam_raw)

    def bridge_matrix(self) -> Optional[torch.Tensor]:
        return None if self.bridge is None else self.bridge.matrix()

    def one_pass(self, s: torch.Tensor, e: torch.Tensor,
                 states: Optional[List[State]] = None,
                 Q: Optional[torch.Tensor] = None):
        """One pass of the core. `states` holds this pass's mixer states (stateful mode only)."""
        ga, gm, lam = self.scalars()
        z = s if self.bridge is None else self.bridge(s, Q)
        rec = self.record
        new_states: List[State] = []
        for j, blk in enumerate(self.blocks):
            st = None if states is None else states[j]
            m, st = blk.mixer(z, st)
            if self.branch_norm:
                m = rms(m, C.BRANCH_RMS_EPS)
            u = z + ga[j].to(z.dtype) * m
            if rec is not None:
                _note(rec, blk, j, "mixer", u, z)
            z = rms(u)
            f = blk.ffn(z)
            if self.branch_norm:
                f = rms(f, C.BRANCH_RMS_EPS)
            u = z + gm[j].to(z.dtype) * (f + lam[j].to(z.dtype) * e)
            if rec is not None:
                _note(rec, blk, j, "ffn", u, z)
            z = rms(u)
            new_states.append(st)
        return z, new_states


def _pass_stats(r: int, prev: torch.Tensor, s: torch.Tensor) -> Dict[str, float]:
    with torch.no_grad():
        p, q = _up(prev), _up(s)
        step = ((q - p).norm(dim=-1) / p.norm(dim=-1).clamp_min(1e-12)).mean().item()
    return {"pass": r, "step": step, "token_cos": token_cosine(s)}


def _require_state(st: Any, where: str) -> Any:
    if st is None:
        raise RuntimeError(f"{where} returned no state in stateful mode; its stateful path is "
                           f"missing (state None is reserved for stateless training forwards)")
    return st


class LoopedLM(nn.Module):
    """Prelude (pre-norm, once) -> LoopCore x R -> exit scale -> coda (pre-norm, once) -> readout.

    readout_scale multiplies the logits; C's width-muP readout is 1 / width_mult = 384 / d.
    exit_scale: the loop output (unit RMS) is multiplied by a learnable scale that starts here
    (rho in kit v1.2) before it enters the coda, so the coda sees C24's residual scale. It is
    stored as exit_log_scale and exists only when there is a coda: with none, the final RMS
    norm would make it a no-op.
    """

    def __init__(self, embed: nn.Embedding, prelude: Sequence[nn.Module],
                 core_blocks: Sequence[nn.Module], coda: Sequence[nn.Module],
                 final_norm: nn.Module, d: int, readout_scale: float = 1.0,
                 exit_scale: Optional[float] = None, **core_kw):
        super().__init__()
        self.embed = embed
        self.prelude = nn.ModuleList(prelude)
        self.core = LoopCore(core_blocks, d, **core_kw)
        self.coda = nn.ModuleList(coda)
        self.final_norm = final_norm
        self.readout_scale = float(readout_scale)
        if exit_scale is not None and len(self.coda) > 0:
            if not (exit_scale > 0 and math.isfinite(exit_scale)):
                raise ValueError(f"exit_scale must be a positive finite number, got {exit_scale}")
            self.exit_log_scale = nn.Parameter(torch.tensor(math.log(exit_scale)))
        else:
            self.exit_log_scale = None

    def exit(self, s: torch.Tensor) -> torch.Tensor:
        if self.exit_log_scale is None:
            return s
        return s * self.exit_log_scale.exp().to(s.dtype)

    def readout(self, h: torch.Tensor) -> torch.Tensor:
        logits = F.linear(h, self.embed.weight)
        return logits * self.readout_scale if self.readout_scale != 1.0 else logits

    def forward(self, idx: torch.Tensor, *, R: Optional[int] = None,
                r_pre: Optional[int] = None, trace: Optional[list] = None) -> torch.Tensor:
        x = self.embed(idx)
        for blk in self.prelude:
            x, _ = blk(x)
        e = rms(x)
        Q = self.core.bridge_matrix()
        rec = self.core.record
        if self.training:
            if r_pre is None or R is not None:
                raise ValueError("training forward takes r_pre (drawn once per optimizer "
                                 "step by DepthSampler), not R")
            if int(r_pre) != r_pre or r_pre < 0:
                raise ValueError("r_pre must be a non-negative integer")
            s = e
            with torch.no_grad():
                Qd = None if Q is None else Q.detach()
                for r in range(int(r_pre)):
                    if rec is not None:
                        rec["pass"] = r + 1
                    s, _ = self.core.one_pass(s, e, Q=Qd)
            s = s.detach()   # eq. 7.7: sg(...) also when r_pre = 0; e stays attached
            for r in range(C.R_BPTT):
                if rec is not None:
                    rec["pass"] = int(r_pre) + r + 1
                s, _ = self.core.one_pass(s, e, Q=Q)
        else:
            if R is None or R < 1:
                raise ValueError("evaluation forward takes R >= 1, fixed for the sequence")
            s = e
            for r in range(R):
                if rec is not None:
                    rec["pass"] = r + 1
                prev = s
                s, _ = self.core.one_pass(s, e, Q=Q)
                if trace is not None:
                    trace.append(_pass_stats(r + 1, prev, s))
        s = self.exit(s)
        for blk in self.coda:
            s, _ = blk(s)
        return self.readout(self.final_norm(s))

    def init_cache(self, R: int) -> Dict[str, Any]:
        """Stateful cache: FRESH per prelude block, per (pass, core block), per coda block."""
        if R < 1:
            raise ValueError("R must be >= 1")
        return {"R": R,
                "prelude": [FRESH] * len(self.prelude),
                "core": [[FRESH] * len(self.core.blocks) for _ in range(R)],
                "coda": [FRESH] * len(self.coda)}

    @torch.no_grad()
    def decode_step(self, idx: torch.Tensor, cache: Dict[str, Any]):
        """Feed the next token(s) of a sequence; R stays fixed for the whole sequence."""
        x = self.embed(idx)
        for i, blk in enumerate(self.prelude):
            x, st = blk(x, cache["prelude"][i])
            cache["prelude"][i] = _require_state(st, f"prelude block {i}")
        e = rms(x)
        s = e
        Q = self.core.bridge_matrix()
        for r in range(cache["R"]):
            s, sts = self.core.one_pass(s, e, states=cache["core"][r], Q=Q)
            cache["core"][r] = [_require_state(st, f"core block {j} (pass {r + 1})")
                                for j, st in enumerate(sts)]
        s = self.exit(s)
        for i, blk in enumerate(self.coda):
            s, st = blk(s, cache["coda"][i])
            cache["coda"][i] = _require_state(st, f"coda block {i}")
        return self.readout(self.final_norm(s)), cache


class PlainLM(nn.Module):
    """C24: the same pre-norm blocks with no loop. Accepts and ignores R and r_pre."""

    def __init__(self, embed: nn.Embedding, blocks: Sequence[nn.Module], final_norm: nn.Module,
                 readout_scale: float = 1.0):
        super().__init__()
        self.embed = embed
        self.blocks = nn.ModuleList(blocks)
        self.final_norm = final_norm
        self.readout_scale = float(readout_scale)

    def readout(self, h: torch.Tensor) -> torch.Tensor:
        logits = F.linear(h, self.embed.weight)
        return logits * self.readout_scale if self.readout_scale != 1.0 else logits

    def forward(self, idx: torch.Tensor, *, R: Optional[int] = None,
                r_pre: Optional[int] = None, trace: Optional[list] = None) -> torch.Tensor:
        x = self.embed(idx)
        for blk in self.blocks:
            x, _ = blk(x)
        return self.readout(self.final_norm(x))

    def init_cache(self, R: Optional[int] = None) -> Dict[str, Any]:
        return {"blocks": [FRESH] * len(self.blocks)}

    @torch.no_grad()
    def decode_step(self, idx: torch.Tensor, cache: Dict[str, Any]):
        x = self.embed(idx)
        for i, blk in enumerate(self.blocks):
            x, st = blk(x, cache["blocks"][i])
            cache["blocks"][i] = _require_state(st, f"block {i}")
        return self.readout(self.final_norm(x)), cache


def loop_param_names(model: nn.Module) -> List[str]:
    """Names of the parameters that exist only in loop arms (for routing in C's optimizer).

    Route them to Adam with lr = base_lr * ds (ds from C24's depth at that shape) and no
    weight decay. Everything else follows C's own router with the block prefixes in
    config.C_ROUTER_BLOCK_PREFIXES.
    """
    names = [n for n, _ in model.named_parameters()]
    return [n for n in names if any(n == p or n.endswith("." + p) for p in C.LOOP_PARAM_NAMES)]


def loop_param_lr(base_lr: float, c24_blocks: int) -> float:
    """Adam learning rate for the loop-only parameters: base_lr * ds with ds = sqrt(4 / L), where
    L is C24's block count at this shape (12, 16 or 24) for every arm, L-compute included. Build
    C's router with the same L for every arm too, not the arm's own block count (L-compute has
    only P + 4 + P blocks), so shared blocks keep C24's init-and-LR calibration."""
    return base_lr * math.sqrt(4.0 / c24_blocks)


def reference_param_groups(model: nn.Module) -> Dict[str, List[nn.Parameter]]:
    """AdamW groups for the reference blocks only (tests and tiny runs with reference blocks).

    Not for C: C's runs must use C's NameRoutedMuPHybridMuonAdamW, which keeps small 2-D gates
    out of Muon and applies the width and depth muP learning rates (audit finding 5A).

    decay     2-D weights inside blocks (AdamW with weight decay)
    embeddings  the tied embedding
    no_decay  norm gains, biases, 1-D params, loop scalars, bridge generators (no weight decay)
    """
    special = {id(p) for n, p in model.named_parameters()
               if n in set(loop_param_names(model)) or n.endswith("gate_proj.weight")}
    emb = {id(p) for m in model.modules() if isinstance(m, nn.Embedding) for p in m.parameters()}
    groups: Dict[str, List[nn.Parameter]] = {"decay": [], "embeddings": [], "no_decay": []}
    seen = set()
    for p in model.parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        if id(p) in special:
            groups["no_decay"].append(p)
        elif id(p) in emb:
            groups["embeddings"].append(p)
        elif p.ndim == 2:
            groups["decay"].append(p)
        else:
            groups["no_decay"].append(p)
    return groups
