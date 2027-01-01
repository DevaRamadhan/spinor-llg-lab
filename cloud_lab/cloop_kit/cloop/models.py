"""Build C24, L-param, L-compute and the tiny twins from one block stack.

Every arm is cut from the same stack of blocks in C's [DP2, DP2, W, DP2] pattern:
    C24        all L blocks, pre-norm, no loop
    L-param    C24's own stack with its middle 4 blocks looped (same parameters)
    L-compute  the same core plus C24's first and last p blocks, p chosen so training
               compute is closest to C24's
    tiny twins an unlooped stack and the same stack run as the core (no prelude or coda)

Prelude and coda blocks are C24's blocks with C24's initialisation, identical at step 0.
Only the core's output projections are re-initialised (config.CORE_OUT_STD).

To use C's real model, pass either
    block_factory(kind, d) -> block      kind "D" or "W", following the protocol in loop.py, or
    stack_factory(spec, seed) -> (embed, blocks, final_norm)   C's own construction and init,
plus core_out_suffixes=config.C_CORE_OUT_SUFFIXES and readout_scale=384/d (C's width muP).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

import torch
import torch.nn as nn

from . import config as C
from .blocks import PreNormBlock, ReferenceDP2, ReferenceWindow, RMSNorm, SwiGLU
from .loop import LoopedLM, PlainLM, reinit_out_proj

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
    if custom and "core_out_suffixes" not in kw:
        raise ValueError("with C's blocks, pass core_out_suffixes (config.C_CORE_OUT_SUFFIXES) "
                         "so the core's output projections are re-initialised")
    kw.setdefault("reinit_seed", seed + 1)
    return kw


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
                 **core_kw) -> LoopedLM:
    """Loop C24's middle K blocks; keep its first P and last Co blocks as prelude and coda."""
    kw = _core_kw(block_factory, stack_factory, core_kw, seed)
    embed, blocks, final_norm = make_stack(spec, seed, block_factory, stack_factory)
    L = len(blocks)
    a, b = core_slice(L, K)
    if P > a or L - Co < b:
        raise ValueError("prelude or coda would overlap the core")
    return LoopedLM(embed, blocks[:P], blocks[a:b], blocks[L - Co:], final_norm, spec.d,
                    readout_scale=readout_scale, **kw)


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
                     **core_kw) -> Tuple[PlainLM, LoopedLM]:
    """Unlooped twin and loop twin (the whole stack as the core), from the same initial weights.

    The loop twin's output projections are redrawn at core_out_std; the unlooped twin's get the
    same draw, so at step 0 the twins differ only in the loop (scalars, bridge, post-norm)."""
    kw = _core_kw(block_factory, stack_factory, core_kw, seed)
    base = build_plain(spec, seed, block_factory, stack_factory, readout_scale)
    suffixes = kw.get("core_out_suffixes", C.REF_CORE_OUT_SUFFIXES)
    if suffixes:
        reinit_out_proj(base.blocks, suffixes, kw.get("core_out_std", C.CORE_OUT_STD),
                        kw["reinit_seed"])
    embed, blocks, final_norm = make_stack(spec, seed, block_factory, stack_factory)
    loop = LoopedLM(embed, [], blocks, [], final_norm, spec.d, readout_scale=readout_scale, **kw)
    return base, loop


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
