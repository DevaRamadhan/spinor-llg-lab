"""k-hop chain-following task (C-Loop plan, Evaluation section).

Tiny-model version (synthetic vocabulary)
    8 chains. Chain c is   v0 = literal ;  v1 = v0 ;  ... ;  vk = v(k-1) ;
    All 8(k+1) lines are shuffled together, then  ? vk  for one chain; the target is that
    chain's literal. Resolving a chain takes k + 1 lookups. Prompt length is 32(k+1) + 2
    tokens (290 at k = 8). The 8 literals are distinct, so a model that picks one of them at
    random scores 12.5%.

Zero-shot version (24M language models)
    The same chains as code lines ("x17 = 42", "x5 = x17"), shuffled by default, ending
    with "assert x5 ==". Each of the 8 literals (" 42", ...) is scored by log-likelihood
    and the top one is the model's answer. An in-order variant ("ordered": valid code,
    each chain's lines in order) is kept as a diagnostic.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch

from . import config as C

PAD, EQ, SEP, QRY = 0, 1, 2, 3
VAR0 = 4
VAL0 = VAR0 + C.KHOP_VARS
VOCAB = VAL0 + C.KHOP_VALUES          # 232 tokens


@dataclass
class KHopExample:
    tokens: List[int]       # prompt: shuffled lines, then QRY, query variable
    answer: int             # value token
    candidates: List[int]   # the 8 literal value tokens, one per chain
    k: int


def prompt_length(k: int, n_chains: int = C.KHOP_CHAINS) -> int:
    return 4 * n_chains * (k + 1) + 2


def make_example(k: int, rng: random.Random, n_chains: int = C.KHOP_CHAINS,
                 n_vars: int = C.KHOP_VARS, n_values: int = C.KHOP_VALUES) -> KHopExample:
    if k < 1:
        raise ValueError("k must be at least 1")
    need = n_chains * (k + 1)
    if need > n_vars:
        raise ValueError(f"k = {k} needs {need} variables; only {n_vars} exist")
    names = rng.sample(range(n_vars), need)
    roots = rng.sample(range(n_values), n_chains)
    chains, lines = [], []
    for c in range(n_chains):
        vs = names[c * (k + 1):(c + 1) * (k + 1)]
        chains.append(vs)
        lines.append((VAR0 + vs[0], VAL0 + roots[c]))
        lines += [(VAR0 + vs[i], VAR0 + vs[i - 1]) for i in range(1, k + 1)]
    rng.shuffle(lines)
    target = rng.randrange(n_chains)
    tokens = [t for lhs, rhs in lines for t in (lhs, EQ, rhs, SEP)]
    tokens += [QRY, VAR0 + chains[target][k]]
    return KHopExample(tokens, VAL0 + roots[target], [VAL0 + r for r in roots], k)


def make_batch(n: int, k: int, rng: random.Random, **kw
               ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(x, y, candidates): x (n, 32(k+1)+2) prompts, y (n,) answers, candidates (n, 8)."""
    exs = [make_example(k, rng, **kw) for _ in range(n)]
    x = torch.tensor([e.tokens for e in exs], dtype=torch.long)
    y = torch.tensor([e.answer for e in exs], dtype=torch.long)
    cand = torch.tensor([e.candidates for e in exs], dtype=torch.long)
    return x, y, cand


def resolve(tokens: Sequence[int]) -> Tuple[int, int]:
    """Follow the query through the assignments: (value token, lookups used). For tests."""
    if tokens[-2] != QRY:
        raise ValueError("prompt must end with QRY, variable")
    table = {}
    body = tokens[:-2]
    for i in range(0, len(body), 4):
        lhs, eq, rhs, sep = body[i:i + 4]
        if eq != EQ or sep != SEP or lhs in table:
            raise ValueError("malformed prompt")
        table[lhs] = rhs
    cur, lookups = tokens[-1], 0
    while VAR0 <= cur < VAL0:
        cur = table[cur]
        lookups += 1
    return cur, lookups


class TrainStream:
    """Training batches: one k per batch, uniform over KHOP_TRAIN_K.

    Each batch depends only on (seed, step), so a resumed run sees the same data with no
    RNG state to save. Test sets use a separate, fixed seed (see eval_set).
    """

    def __init__(self, seed: int, batch_size: int, train_k: Sequence[int] = C.KHOP_TRAIN_K):
        self.seed, self.batch_size, self.train_k = seed, batch_size, tuple(train_k)

    def batch(self, step: int):
        rng = random.Random(f"khop-train-{self.seed}-{step}")
        k = rng.choice(self.train_k)
        return (k, *make_batch(self.batch_size, k, rng))


def eval_set(k: int, n: int = C.KHOP_TEST_N, seed: int = C.KHOP_TEST_SEED):
    """The fixed test set for one k; identical for every arm and every seed."""
    return make_batch(n, k, random.Random(f"khop-test-{seed}-{k}"))


@torch.no_grad()
def evaluate(model_fn: Callable[[torch.Tensor], torch.Tensor],
             ks: Sequence[int] = C.KHOP_TEST_K, n: int = C.KHOP_TEST_N,
             batch_size: int = 100, device="cpu") -> Dict[int, Dict[str, float]]:
    """Accuracy per k. model_fn(x) -> logits (B, T, V); the last position predicts the answer.

    exact       argmax over the whole vocabulary equals the answer (the gate's metric)
    restricted  argmax over the 8 literals equals the answer (chance 12.5%)
    """
    out = {}
    for k in ks:
        x, y, cand = eval_set(k, n)
        exact = restricted = 0
        for i in range(0, n, batch_size):
            xb, yb, cb = (t[i:i + batch_size].to(device) for t in (x, y, cand))
            last = model_fn(xb)[:, -1, :].float()
            exact += (last.argmax(-1) == yb).sum().item()
            pick = cb.gather(1, last.gather(1, cb).argmax(-1, keepdim=True)).squeeze(1)
            restricted += (pick == yb).sum().item()
        out[k] = {"exact": exact / n, "restricted": restricted / n}
    return out


# ---------------------------------------------------------------------------
# Zero-shot code-format probe for the 24M language models
# ---------------------------------------------------------------------------

@dataclass
class CodeProbe:
    prompt: str              # lines, then "assert <var> =="
    candidates: List[str]    # " 42", ... one literal per chain (leading space)
    answer: str
    k: int
    order: str


def make_code_probe(k: int, rng: random.Random, order: str = "shuffled",
                    n_chains: int = C.KHOP_CHAINS, n_names: int = C.KHOP_VARS,
                    values: Tuple[int, int] = C.KHOP_ZS_VALUES) -> CodeProbe:
    need = n_chains * (k + 1)
    if need > n_names:
        raise ValueError(f"k = {k} needs {need} names; only {n_names} exist")
    names = [f"x{i}" for i in rng.sample(range(n_names), need)]
    roots = rng.sample(range(values[0], values[1] + 1), n_chains)
    chains = []
    for c in range(n_chains):
        vs = names[c * (k + 1):(c + 1) * (k + 1)]
        chains.append([f"{vs[0]} = {roots[c]}"] + [f"{vs[i]} = {vs[i - 1]}" for i in range(1, k + 1)])
    if order == "shuffled":
        lines = [ln for ch in chains for ln in ch]
        rng.shuffle(lines)
    elif order == "ordered":
        queues, lines = [list(ch) for ch in chains], []
        while any(queues):
            c = rng.choice([i for i, q in enumerate(queues) if q])
            lines.append(queues[c].pop(0))
    else:
        raise ValueError("order must be 'shuffled' or 'ordered'")
    target = rng.randrange(n_chains)
    query = names[target * (k + 1) + k]
    prompt = "\n".join(lines) + f"\nassert {query} =="
    return CodeProbe(prompt, [f" {r}" for r in roots], f" {roots[target]}", k, order)


def code_probe_set(k: int, n: int = C.KHOP_TEST_N, order: str = "shuffled",
                   seed: int = C.KHOP_TEST_SEED) -> List[CodeProbe]:
    rng = random.Random(f"khop-zs-{seed}-{k}-{order}")
    return [make_code_probe(k, rng, order) for _ in range(n)]


@torch.no_grad()
def score_code_probe(model, encode: Callable[[str], List[int]], probe: CodeProbe,
                     R=None, device="cpu", max_tokens: Optional[int] = None) -> List[float]:
    """Sum log-probability of each candidate after the prompt, all 8 in one batch.

    model(ids, R=R) -> logits (B, T, V), in eval mode. Prompt and candidate are encoded
    separately and concatenated; right padding cannot affect earlier positions.
    """
    p = encode(probe.prompt)
    conts = [encode(c) for c in probe.candidates]
    L = len(p) + max(len(c) for c in conts)
    if max_tokens is not None and L > max_tokens:
        raise ValueError(f"k = {probe.k} prompt plus candidate is {L} tokens, over {max_tokens}; "
                         f"the window would not see the whole prompt")
    ids = torch.zeros(len(conts), L, dtype=torch.long, device=device)
    for i, c in enumerate(conts):
        ids[i, :len(p) + len(c)] = torch.tensor(p + c, dtype=torch.long, device=device)
    logp = torch.log_softmax(model(ids, R=R).float(), dim=-1)
    scores = []
    for i, c in enumerate(conts):
        pos = torch.arange(len(p) - 1, len(p) - 1 + len(c), device=device)
        tgt = torch.tensor(c, dtype=torch.long, device=device)
        scores.append(logp[i, pos, tgt].sum().item())
    return scores


def zero_shot_accuracy(model, encode: Callable[[str], List[int]],
                       ks: Sequence[int] = C.KHOP_ZS_K, n: int = C.KHOP_TEST_N, R=None,
                       order: str = "shuffled", device="cpu",
                       max_tokens: Optional[int] = C.ZS_MAX_TOKENS) -> Dict[int, float]:
    """Fraction of probes where the top-scoring literal is the answer, per k (chance 1/8).

    Fails if any prompt plus candidate is longer than max_tokens (with C's BPE tokenizer,
    k = 8 prompts run 561-579 tokens, over the 512 window)."""
    out = {}
    for k in ks:
        hits = 0
        for pr in code_probe_set(k, n, order):
            s = score_code_probe(model, encode, pr, R, device, max_tokens)
            hits += pr.candidates[max(range(len(s)), key=s.__getitem__)] == pr.answer
        out[k] = hits / n
    return out
