"""Build C24, L-param, L-compute and the tiny twins from one block stack.

Every arm is cut from the same stack of blocks in C's [DP2, DP2, W, DP2] pattern:
    C24        all L blocks, pre-norm, no loop
    L-param    C24's own stack with its middle 4 blocks looped (same parameters)
    L-compute  the same core plus C24's first and last p blocks, p chosen so training
               compute is closest to C24's
    tiny twins an unlooped stack and the same stack run as the core (no prelude or coda)

Prelude and coda blocks are C24's blocks with C24's initialisation, identical at step 0.

Kit v1.2: every loop arm keeps C24's initialisation for every block, the core included (the
loop's branch normalisation makes the core's step size independent of the weights' scale).
An arm with a coda measures rho, the RMS of its unlooped counterpart's residual where the
core ends (the same blocks run once as a pre-norm stack, on a fixed batch), and starts its
exit scale at rho. The counterpart is C24 for L-param and its own p + 4 + p blocks for
L-compute. The tiny twins have no coda, so they share every weight and measure nothing.

To use C's real model, pass either
    block_factory(kind, d) -> block      kind "D" or "W", following the protocol in loop.py, or
    stack_factory(spec, seed) -> (embed, blocks, final_norm)   C's own construction and init,
plus readout_scale=384/d (C's width muP) and, for an arm with a coda, calib_idx (the first
training batch of that seed) or an explicit rho. core_out_suffixes=config.C_CORE_OUT_SUFFIXES
is needed only if you redraw the core's output projections (core_out_std, off by default).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from . import config as C
from .blocks import PreNormBlock, ReferenceDP2, ReferenceWindow, RMSNorm, SwiGLU
from .loop import LoopedLM, PlainLM, rms, reinit_out_proj

BlockFactory = Callable[[str, int], nn.Module]
StackFactory = Callable[["RefSpec", int], Tuple[nn.Embedding, List[nn.Module], nn.Module]]


@dataclass
class RefSpec:
    """Sizes for the reference blocks. For C's real blocks only vocab, d, n_blocks and pattern
    matter; C's FFN widths (about 1.294 d in DP2 blocks, 1.889 d in window blocks) come from
    C's own factory, never from ffn_hidden (audit item 9)."""
    vocab: int
    d: int
    n_blocks: int
    pattern: str = "DDWD"     # D = DP2 block, W = window block
    dp2_heads: int = 4
    dp2_dk: int = 32
    dp2_dv: int = 32
    n_h: int = 2
    beta_max: float = 2.0
    win_q_heads: int = 4
    win_kv_heads: int = 2
    win_d_head: int = 32
    window: int = 512
    ffn_hidden: int = 0       # 0 means 8/3 * d rounded to a multiple of 8 (reference only)

    def hidden(self) -> int:
        return self.ffn_hidden or 8 * round((8 / 3) * self.d / 8)


def block_kinds(n_blocks: int, pattern: str = "DDWD") -> List[str]:
    return [pattern[i % len(pattern)] for i in range(n_blocks)]


def make_block(kind: str, spec: RefSpec) -> nn.Module:
    if kind == "D":
        mixer = ReferenceDP2(spec.d, spec.dp2_heads, spec.dp2_dk, spec.dp2_dv,
                             spec.n_h, spec.beta_max)
    elif kind == "W":
        mixer = ReferenceWindow(spec.d, spec.win_q_heads, spec.win_kv_heads,
                                spec.win_d_head, spec.window)
    else:
        raise ValueError(f"unknown block kind {kind!r}")
    return PreNormBlock(spec.d, mixer, SwiGLU(spec.d, spec.hidden()), kind=kind)


def make_stack(spec: RefSpec, seed: int, block_factory: Optional[BlockFactory] = None,
               stack_factory: Optional[StackFactory] = None
               ) -> Tuple[nn.Embedding, List[nn.Module], nn.Module]:
    """Embedding, L blocks and final norm, initialised from `seed` (identical across arms)."""
    if stack_factory is not None:
        embed, blocks, final_norm = stack_factory(spec, seed)
        if len(blocks) != spec.n_blocks:
            raise ValueError(f"stack_factory built {len(blocks)} blocks; spec says {spec.n_blocks}")
        return embed, list(blocks), final_norm
    torch.manual_seed(seed)
    embed = nn.Embedding(spec.vocab, spec.d)
    nn.init.normal_(embed.weight, std=0.02)
    factory = block_factory or (lambda kind, d: make_block(kind, spec))
    blocks = [factory(kind, spec.d) for kind in block_kinds(spec.n_blocks, spec.pattern)]
    return embed, blocks, RMSNorm(spec.d)


def _core_kw(block_factory, stack_factory, core_kw: dict, seed: int) -> dict:
    kw = dict(core_kw)
    custom = block_factory is not None or stack_factory is not None
    if custom and "core_out_suffixes" not in kw and kw.get("core_out_std") is not None:
        raise ValueError("with C's blocks, pass core_out_suffixes (config.C_CORE_OUT_SUFFIXES) "
                         "so the core's output projections can be redrawn")
    kw.setdefault("reinit_seed", seed + 1)
    return kw


def default_calibration_batch(spec: "RefSpec", seed: int, batch: int = 2, T: int = 16) -> torch.Tensor:
    """Deterministic random tokens, for the reference blocks only. With C's blocks pass the
    first real training batch of the seed as calib_idx instead."""
    g = torch.Generator().manual_seed(seed + 2)
    return torch.randint(0, spec.vocab, (batch, T), generator=g)


@torch.no_grad()
def measure_rho(embed: nn.Embedding, blocks: List[nn.Module], idx: torch.Tensor, upto: int) -> float:
    """RMS (over batch, positions and channels) of the residual stream after the first `upto`
    blocks, run as the ordinary pre-norm stack from the embedding. Call it on intact blocks,
    before LoopCore removes the core's pre-norms."""
    idx = idx.to(embed.weight.device)
    x = embed(idx)
    for blk in blocks[:upto]:
        x, _ = blk(x)
    return float(x.float().pow(2).mean().sqrt())


def _get_rho(spec, seed, embed, order, upto, rho, calib_idx, custom) -> float:
    if rho is not None:
        return float(rho)
    if calib_idx is None:
        if custom:
            raise ValueError("with C's blocks pass calib_idx (the first training batch of this seed) "
                             "or rho, so the exit scale comes from real data")
        calib_idx = default_calibration_batch(spec, seed)
    return measure_rho(embed, order, calib_idx, upto)


def core_slice(n_blocks: int, K: int = C.CORE_BLOCKS) -> Tuple[int, int]:
    """Index range of C24's middle K blocks."""
    start = (n_blocks - K) // 2
    return start, start + K


def build_plain(spec: RefSpec, seed: int, block_factory: Optional[BlockFactory] = None,
                stack_factory: Optional[StackFactory] = None, readout_scale: float = 1.0) -> PlainLM:
    embed, blocks, final_norm = make_stack(spec, seed, block_factory, stack_factory)
    return PlainLM(embed, blocks, final_norm, readout_scale=readout_scale)


def build_looped(spec: RefSpec, seed: int, P: int, Co: int, K: int = C.CORE_BLOCKS,
                 block_factory: Optional[BlockFactory] = None,
                 stack_factory: Optional[StackFactory] = None, readout_scale: float = 1.0,
                 rho: Optional[float] = None, calib_idx: Optional[torch.Tensor] = None,
                 exit_rescale: bool = True, **core_kw) -> LoopedLM:
    """Loop C24's middle K blocks; keep its first P and last Co blocks as prelude and coda.

    With a coda and exit_rescale=True (kit v1.2), rho is measured on the arm's own blocks run
    once as a pre-norm stack (prelude, core, coda) at the core's end, and the exit scale starts
    at rho. exit_rescale=False gives the v1.1 arm (no exit scale)."""
    kw = _core_kw(block_factory, stack_factory, core_kw, seed)
    embed, blocks, final_norm = make_stack(spec, seed, block_factory, stack_factory)
    L = len(blocks)
    a, b = core_slice(L, K)
    if P > a or L - Co < b:
        raise ValueError("prelude or coda would overlap the core")
    exit_scale = None
    if exit_rescale and Co > 0:
        order = blocks[:P] + blocks[a:b] + blocks[L - Co:]
        custom = block_factory is not None or stack_factory is not None
        exit_scale = _get_rho(spec, seed, embed, order, P + K, rho, calib_idx, custom)
    model = LoopedLM(embed, blocks[:P], blocks[a:b], blocks[L - Co:], final_norm, spec.d,
                     readout_scale=readout_scale, exit_scale=exit_scale, **kw)
    model.rho = exit_scale
    return model


def l_param_sizes(n_blocks: int, K: int = C.CORE_BLOCKS) -> Tuple[int, int]:
    P = (n_blocks - K) // 2
    return P, n_blocks - K - P


def l_compute_p(n_blocks: int, K: int = C.CORE_BLOCKS, r_pre_max: int = C.R_PRE_MAX,
                r_bptt: int = C.R_BPTT) -> int:
    """Prelude/coda size with training compute closest to C24's (at least 1 block each).

    Compute units: a block costs 1 forward-only and 3 with backward. C24 = 3L.
    Loop arm = 3(P + Co) + K * (3 r_bptt + E[r_pre]).
    """
    e_pre = r_pre_max / 2
    base = 3 * n_blocks
    p_max = (n_blocks - K) // 2
    return min(range(1, p_max + 1),
               key=lambda p: abs((6 * p + K * (3 * r_bptt + e_pre)) / base - 1))


def build_l_param(spec: RefSpec, seed: int, **kw) -> LoopedLM:
    P, Co = l_param_sizes(spec.n_blocks)
    return build_looped(spec, seed, P, Co, **kw)


def build_l_compute(spec: RefSpec, seed: int, **kw) -> LoopedLM:
    p = l_compute_p(spec.n_blocks)
    return build_looped(spec, seed, p, p, **kw)


def build_tiny_twins(spec: RefSpec, seed: int, block_factory: Optional[BlockFactory] = None,
                     stack_factory: Optional[StackFactory] = None, readout_scale: float = 1.0,
                     plain_out_std: Optional[float] = C.TINY_PLAIN_OUT_STD,
                     **core_kw) -> Tuple[PlainLM, LoopedLM]:
    """Unlooped twin and loop twin (the whole stack as the core, no prelude or coda), built
    from the same seed: every weight is shared at step 0 except the output projections.

    Each twin runs the configuration it was validated in (kit v1.2.2). The unlooped twin's
    output projections are redrawn at plain_out_std (config.TINY_PLAIN_OUT_STD = 0.02, Stage 0b
    A2's init); with C's blocks pass core_out_suffixes=config.C_CORE_OUT_SUFFIXES. The loop twin
    keeps the blocks' own initialisation (Stage 0c 5B). plain_out_std=None gives the v1.2 twins,
    identical everywhere. The loop twin has no coda, so it has no exit scale."""
    kw = _core_kw(block_factory, stack_factory, core_kw, seed)
    base = build_plain(spec, seed, block_factory, stack_factory, readout_scale)
    if plain_out_std is not None:
        suffixes = kw.get("core_out_suffixes")
        if suffixes is None:
            if block_factory is not None or stack_factory is not None:
                raise ValueError("with C's blocks, pass core_out_suffixes (config.C_CORE_OUT_SUFFIXES) "
                                 "so the unlooped twin's output projections can be redrawn")
            suffixes = C.REF_CORE_OUT_SUFFIXES
        reinit_out_proj(base.blocks, suffixes, plain_out_std, kw["reinit_seed"])
    embed, blocks, final_norm = make_stack(spec, seed, block_factory, stack_factory)
    loop = LoopedLM(embed, [], blocks, [], final_norm, spec.d, readout_scale=readout_scale, **kw)
    loop.rho = None
    return base, loop


@torch.no_grad()
def step0_growth(model: LoopedLM, idx: torch.Tensor, n_pass: int = 8, eps: float = 2.0 ** -8,
                 n_probe: int = 4, seed: int = 0) -> float:
    """Per-pass growth factor of a small perturbation of the core's start state: run the core
    n_pass times from e and from RMS(e + eps * noise), same weights and anchor, and take
    (gap after n_pass / gap at the start) ** (1 / n_pass); geometric mean over n_probe noise
    draws. Above 1 the map is chaotic. Use a calibration batch of a few thousand tokens."""
    x = model.embed(idx)
    for blk in model.prelude:
        x, _ = blk(x)
    e = rms(x)
    Q = model.core.bridge_matrix()
    s1 = e
    for _ in range(n_pass):
        s1, _ = model.core.one_pass(s1, e, None, Q)
    logs = []
    for k in range(n_probe):
        g = torch.Generator(device=e.device).manual_seed(seed + k)
        s2 = rms(e + eps * torch.randn(e.shape, generator=g, device=e.device, dtype=e.dtype))
        gap0 = float((e - s2).float().pow(2).mean().sqrt())
        for _ in range(n_pass):
            s2, _ = model.core.one_pass(s2, e, None, Q)
        logs.append(math.log(float((s1 - s2).float().pow(2).mean().sqrt()) / gap0) / n_pass)
    return math.exp(sum(logs) / len(logs))


def choose_gamma(build_at: Callable[[float], LoopedLM], idx: torch.Tensor,
                 ladder: Sequence[float] = C.GAMMA_LADDER) -> Tuple[float, Dict[float, float]]:
    """Kit v1.2 step-0 rule: the ladder value whose core map is closest to neutral (per-pass
    growth 1 on a log scale), i.e. the edge of chaos. build_at(gamma) returns the arm built
    with init_gamma=gamma (lambda follows gamma). Run it once per arm family at step 0 on the
    seed's calibration batch, record every growth factor, and freeze the pick."""
    growth = {float(gam): step0_growth(build_at(float(gam)).eval(), idx) for gam in ladder}
    best = min(sorted(growth, reverse=True), key=lambda gam: round(abs(math.log(growth[gam])), 3))
    return best, growth                          # ties (to 1e-3) go to the larger gamma


def non_embedding_params(model: nn.Module) -> int:
    emb = {id(p) for m in model.modules() if isinstance(m, nn.Embedding) for p in m.parameters()}
    return sum(p.numel() for p in model.parameters() if id(p) not in emb)


def check_param_budget(model: nn.Module, expected: float, tol: float = 0.02) -> int:
    """Fail if non-embedding parameters are off the expected count by more than tol (item 9)."""
    n = non_embedding_params(model)
    if abs(n - expected) > tol * expected:
        raise ValueError(f"non-embedding parameters {n:,} differ from the expected "
                         f"{expected:,.0f} by more than {tol:.0%}; check the FFN widths")
    return n
