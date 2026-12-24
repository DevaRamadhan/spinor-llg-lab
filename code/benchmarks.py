"""
Benchmarks for the Spinor-LLG + Glial Ewald Lab (Track 1).

Benchmark 1: Hierarchical EVAL mod 5 (replication of Exp 01c)
  - Nested arithmetic expressions over Z_5 with operators {+, -, *}.
  - ID train/val: 1..5 operators (depth 1..5)
  - OOD (7-10 ops): 7..10 operators (unseen length/complexity)
  - Depth-10: deep nested chains of nesting depth 8..10

Benchmark 2A: Non-Abelian Group Word Problem (S_3 composition, 1x -> 4x length)
  - Tests whether the medium can perform non-commutative state tracking
    over unseen sequence lengths (train L=16, OOD L=64).

Benchmark 2B: Long-Range Key-Value Associative Recall (1x -> 4x gap)
  - Tests true content-addressed retrieval across long distractor gaps
    (train gap 8..20, OOD gap 48..96), exposing the difference between
    "zero drift" local filters and genuine long-range memory.
"""

from __future__ import annotations
import random
from dataclasses import dataclass
from typing import List, Tuple
import torch
from torch.utils.data import Dataset


# =============================================================================
# Benchmark 1: Hierarchical EVAL mod 5
# =============================================================================

EVAL_VOCAB = {
    "<PAD>": 0,
    "0": 1, "1": 2, "2": 3, "3": 4, "4": 5,
    "+": 6, "-": 7, "*": 8,
    "(": 9, ")": 10,
    "<CLS>": 11,
}
EVAL_ID_TO_TOK = {v: k for k, v in EVAL_VOCAB.items()}
EVAL_VOCAB_SIZE = len(EVAL_VOCAB)


def _eval_op(a: int, op: str, b: int) -> int:
    if op == "+":
        return (a + b) % 5
    elif op == "-":
        return (a - b) % 5
    elif op == "*":
        return (a * b) % 5
    raise ValueError(op)


def generate_expr_by_ops(rng: random.Random, num_ops: int) -> Tuple[List[str], List[int], int, int, int]:
    """Generate a random fully-parenthesized expression with exact `num_ops` binary ops.
    Returns (tokens, op_targets, root_idx, value_mod_5, nesting_depth).
    op_targets has value_mod_5 at every operator token position and -100 elsewhere.
    """
    if num_ops == 0:
        d = rng.randint(0, 4)
        return [str(d)], [-100], 0, d, 0
    left_ops = rng.randint(0, num_ops - 1)
    right_ops = num_ops - 1 - left_ops
    l_toks, l_targs, _, l_val, l_depth = generate_expr_by_ops(rng, left_ops)
    r_toks, r_targs, _, r_val, r_depth = generate_expr_by_ops(rng, right_ops)
    op = rng.choice(["+", "-", "*"])
    val = _eval_op(l_val, op, r_val)
    toks = ["("] + l_toks + [op] + r_toks + [")"]
    root_idx = 1 + len(l_toks)
    targs = [-100] + l_targs + [val] + r_targs + [-100]
    return toks, targs, root_idx, val, max(l_depth, r_depth) + 1


def generate_deep_expr(rng: random.Random, target_depth: int) -> Tuple[List[str], List[int], int, int, int]:
    """Generate a deeply nested expression of exact `target_depth`."""
    def rec(d: int) -> Tuple[List[str], List[int], int, int]:
        if d == 0:
            v = rng.randint(0, 4)
            return [str(v)], [-100], 0, v
        op = rng.choice(["+", "-", "*"])
        deep_toks, deep_targs, _, deep_val = rec(d - 1)
        if rng.random() < 0.12 and d >= 3:
            side_toks, side_targs, _, side_val = rec(1)
        else:
            side_toks, side_targs, _, side_val = rec(0)
        if rng.random() < 0.5:
            l_t, l_tg, l_v, r_t, r_tg, r_v = deep_toks, deep_targs, deep_val, side_toks, side_targs, side_val
        else:
            l_t, l_tg, l_v, r_t, r_tg, r_v = side_toks, side_targs, side_val, deep_toks, deep_targs, deep_val
        val = _eval_op(l_v, op, r_v)
        toks = ["("] + l_t + [op] + r_t + [")"]
        root_idx = 1 + len(l_t)
        targs = [-100] + l_tg + [val] + r_tg + [-100]
        return toks, targs, root_idx, val

    toks, targs, root_idx, val = rec(target_depth)
    return toks, targs, root_idx, val, target_depth


class HierarchicalEvalDataset(Dataset):
    def __init__(
        self,
        n_samples: int,
        mode: str = "id",
        max_len: int = 48,
        seed: int = 42,
    ):
        """
        mode:
          - 'id': 1..5 binary ops (random trees)
          - 'ood_7_10': 7..10 binary ops (random trees)
          - 'depth_10': exact nesting depth 9..10
        """
        rng = random.Random(seed)
        self.xs = []
        self.op_targets = []
        self.root_idxs = []
        self.ys = []
        self.masks = []
        self.max_len = max_len

        for _ in range(n_samples):
            if mode == "id":
                n_ops = rng.randint(1, 5)
                toks, targs, r_idx, val, _ = generate_expr_by_ops(rng, n_ops)
            elif mode == "ood_7_10":
                n_ops = rng.randint(7, 10)
                toks, targs, r_idx, val, _ = generate_expr_by_ops(rng, n_ops)
            elif mode == "depth_10":
                d = rng.randint(9, 10)
                toks, targs, r_idx, val, _ = generate_deep_expr(rng, d)
            else:
                raise ValueError(f"Unknown mode {mode}")

            ids = [EVAL_VOCAB[t] for t in toks]
            if len(ids) > max_len:
                continue
            valid_len = len(ids)
            pad_len = max_len - valid_len
            ids = ids + [EVAL_VOCAB["<PAD>"]] * pad_len
            targs = targs + [-100] * pad_len
            mask = [1.0] * valid_len + [0.0] * pad_len
            self.xs.append(ids)
            self.op_targets.append(targs)
            self.root_idxs.append(r_idx)
            self.ys.append(val)
            self.masks.append(mask)

        self.xs = torch.tensor(self.xs, dtype=torch.long)
        self.op_targets = torch.tensor(self.op_targets, dtype=torch.long)
        self.root_idxs = torch.tensor(self.root_idxs, dtype=torch.long)
        self.ys = torch.tensor(self.ys, dtype=torch.long)
        self.masks = torch.tensor(self.masks, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.ys)

    def __getitem__(self, idx: int):
        return self.xs[idx], self.masks[idx], self.op_targets[idx], self.root_idxs[idx], self.ys[idx]


# =============================================================================
# Benchmark 2A: Non-Abelian Group Word Problem (S_3, causal running product)
# =============================================================================

# S_3 permutations of (0, 1, 2):
# 0: e=(0,1,2), 1: (1,0,2), 2: (0,2,1), 3: (2,1,0), 4: (1,2,0), 5: (2,0,1)
_S3_ELEMS = [
    (0, 1, 2),
    (1, 0, 2),
    (0, 2, 1),
    (2, 1, 0),
    (1, 2, 0),
    (2, 0, 1),
]
_S3_IDX = {p: i for i, p in enumerate(_S3_ELEMS)}
S3_MUL = [
    [_S3_IDX[tuple(_S3_ELEMS[a][x] for x in _S3_ELEMS[b])] for b in range(6)]
    for a in range(6)
]


class S3WordProblemDataset(Dataset):
    """Causal running product in the non-Abelian symmetric group S_3.
    Given input sequence g_0, g_1, ..., g_{L-1} in S_3,
    target at step t is the cumulative product g_0 * g_1 * ... * g_t.
    """
    def __init__(self, n_samples: int, seq_len: int = 16, seed: int = 123):
        rng = random.Random(seed)
        xs = []
        ys = []
        for _ in range(n_samples):
            seq = [rng.randint(0, 5) for _ in range(seq_len)]
            acc = 0
            out = []
            for g in seq:
                acc = S3_MUL[acc][g]
                out.append(acc)
            xs.append(seq)
            ys.append(out)
        self.xs = torch.tensor(xs, dtype=torch.long)
        self.ys = torch.tensor(ys, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.xs)

    def __getitem__(self, idx: int):
        return self.xs[idx], self.ys[idx]


# =============================================================================
# Benchmark 2B: Long-Range Key-Value Associative Recall (causal 1x -> 4x gap)
# =============================================================================

class AssociativeRecallDataset(Dataset):
    """Multi-Query Long-Range Key-Value Associative Recall (MQAR, 1x -> 4x gap).
    Format:
      [K1, V1, K2, V2, ..., Kn, Vn, <D>, ..., <D>, <SEP>, Q1, Q2, ..., Qn]
      At each Q_j position, predict the bound value V(Q_j).
    Tests whether the architecture truly retrieves content from far past
    (not just low drift via decaying local filters!).
    """
    def __init__(
        self,
        n_samples: int,
        num_pairs: int = 4,
        gap_min: int = 6,
        gap_max: int = 18,
        num_keys: int = 8,
        num_vals: int = 8,
        num_noise: int = 8,
        seed: int = 456,
    ):
        rng = random.Random(seed)
        self.num_keys = num_keys
        self.num_vals = num_vals
        self.num_pairs = num_pairs
        self.vocab_size = num_keys + num_vals + num_noise + 1
        sep_tok = self.vocab_size - 1
        noise_start = num_keys + num_vals
        max_len = 2 * num_pairs + gap_max + 1 + num_pairs

        xs = []
        ys = []
        q_pos = []

        for _ in range(n_samples):
            keys = rng.sample(range(num_keys), num_pairs)
            vals = [rng.randint(0, num_vals - 1) for _ in range(num_pairs)]
            gap = rng.randint(gap_min, gap_max)

            seq = []
            for k, v in zip(keys, vals):
                seq.append(k)
                seq.append(num_keys + v)
            for _ in range(gap):
                seq.append(noise_start + rng.randint(0, num_noise - 1))
            seq.append(sep_tok)

            order = list(range(num_pairs))
            rng.shuffle(order)
            positions = []
            targets = []
            for idx_p in order:
                positions.append(len(seq))
                seq.append(keys[idx_p])
                targets.append(vals[idx_p])

            while len(seq) < max_len:
                seq.append(noise_start)
            xs.append(seq)
            ys.append(targets)
            q_pos.append(positions)

        self.xs = torch.tensor(xs, dtype=torch.long)
        self.ys = torch.tensor(ys, dtype=torch.long)       # [N, num_pairs]
        self.q_pos = torch.tensor(q_pos, dtype=torch.long) # [N, num_pairs]

    def __len__(self) -> int:
        return len(self.ys)

    def __getitem__(self, idx: int):
        return self.xs[idx], self.q_pos[idx], self.ys[idx]
