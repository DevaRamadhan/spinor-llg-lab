"""Tests for the k-hop task: every prompt is unambiguous, the right length, deterministic,
and the scorers index the right positions."""
import random
import re

import pytest
import torch

from cloop import config as C
from cloop.khop import (EQ, QRY, SEP, VAL0, VAR0, VOCAB, TrainStream, code_probe_set, evaluate,
                        make_code_probe, make_example, prompt_length, resolve, score_code_probe,
                        eval_set, zero_shot_accuracy)


@pytest.mark.parametrize("k", C.KHOP_TEST_K)
def test_every_prompt_resolves_to_its_answer_in_k_plus_one_lookups(k):
    rng = random.Random(k)
    for _ in range(50):
        ex = make_example(k, rng)
        value, lookups = resolve(ex.tokens)
        assert value == ex.answer and lookups == k + 1
        assert ex.answer in ex.candidates and len(set(ex.candidates)) == C.KHOP_CHAINS


@pytest.mark.parametrize("k", C.KHOP_TEST_K)
def test_prompt_length_and_vocabulary(k):
    ex = make_example(k, random.Random(0))
    assert len(ex.tokens) == prompt_length(k) == 32 * (k + 1) + 2
    assert all(0 <= t < VOCAB for t in ex.tokens + [ex.answer])
    assert ex.tokens[-2] == QRY and VAR0 <= ex.tokens[-1] < VAL0
    assert ex.tokens[1::4][: 8 * (k + 1)] == [EQ] * (8 * (k + 1))
    assert ex.tokens[3::4][: 8 * (k + 1)] == [SEP] * (8 * (k + 1))
    assert prompt_length(8) == 290


def test_each_variable_is_assigned_once():
    ex = make_example(8, random.Random(5))
    lhs = ex.tokens[:-2][0::4]
    assert len(lhs) == len(set(lhs)) == 72


def test_lines_are_shuffled_across_chains():
    # The literal lines should not all sit at the front (they would in a chain-by-chain order).
    positions = []
    for seed in range(200):
        ex = make_example(4, random.Random(seed))
        rhs = ex.tokens[:-2][2::4]
        positions += [i for i, t in enumerate(rhs) if t >= VAL0]
    assert 15 < sum(positions) / len(positions) < 25      # uniform over 40 lines: mean 19.5


def test_sets_are_deterministic_and_train_differs_from_test():
    x1, y1, _ = eval_set(3, n=20)
    x2, y2, _ = eval_set(3, n=20)
    assert torch.equal(x1, x2) and torch.equal(y1, y2)
    s1, s2 = TrainStream(1, 8), TrainStream(1, 8)
    assert all(torch.equal(a, b) for a, b in zip(s1.batch(7)[1:], s2.batch(7)[1:]))
    assert not torch.equal(s1.batch(7)[1], s1.batch(8)[1]) or s1.batch(7)[0] != s1.batch(8)[0]
    k, xt, _, _ = TrainStream(1, 20, train_k=(3,)).batch(0)
    assert not torch.equal(xt, x1)


def test_train_stream_draws_only_training_depths():
    ks = {TrainStream(2, 1).batch(step)[0] for step in range(200)}
    assert ks == set(C.KHOP_TRAIN_K)


def _oracle(xb):
    logits = torch.zeros(xb.shape[0], xb.shape[1], VOCAB)
    for i, row in enumerate(xb.tolist()):
        logits[i, -1, resolve(row)[0]] = 1.0
    return logits


def _first_candidate(xb):
    logits = torch.zeros(xb.shape[0], xb.shape[1], VOCAB)
    logits[:, -1, VAL0:] = torch.linspace(1.0, 0.0, C.KHOP_VALUES)   # prefers low values
    return logits


def test_evaluate_scores_an_oracle_and_a_guesser():
    res = evaluate(_oracle, ks=(1, 6), n=200, batch_size=50)
    assert res[1]["exact"] == res[6]["exact"] == 1.0
    guess = evaluate(_first_candidate, ks=(4,), n=1000)
    assert 0.08 < guess[4]["restricted"] < 0.17                    # chance is 1/8


@pytest.mark.parametrize("k", [1, 3, 6])
def test_ordered_code_probe_is_valid_python_and_has_one_right_answer(k):
    rng = random.Random(k)
    for _ in range(20):
        pr = make_code_probe(k, rng, order="ordered")
        exec(pr.prompt + pr.answer, {})                            # the right literal passes
        wrong = next(c for c in pr.candidates if c != pr.answer)
        with pytest.raises(AssertionError):
            exec(pr.prompt + wrong, {})


def _resolve_code(prompt):
    lines = prompt.split("\n")
    table = dict(re.fullmatch(r"(x\d+) = (\w+)", ln).groups() for ln in lines[:-1])
    cur = re.fullmatch(r"assert (x\d+) ==", lines[-1]).group(1)
    while cur in table:
        cur = table[cur]
    return " " + cur


@pytest.mark.parametrize("k", [1, 4, 6])
def test_shuffled_code_probe_resolves_to_its_answer(k):
    for pr in code_probe_set(k, n=30):
        assert _resolve_code(pr.prompt) == pr.answer
        assert len(set(pr.candidates)) == C.KHOP_CHAINS and pr.answer in pr.candidates


class FivesModel(torch.nn.Module):
    """Fake LM over characters that strongly prefers the character '5' at every position."""

    def forward(self, ids, R=None):
        logits = torch.zeros(ids.shape[0], ids.shape[1], 128)
        logits[..., ord("5")] = 10.0
        return logits


def encode(s):
    return [ord(c) % 128 for c in s]


def test_score_code_probe_indexes_the_candidate_tokens():
    pr = make_code_probe(2, random.Random(1))
    pr.candidates = [" 12", " 55", " 50", " 99", " 15", " 31", " 42", " 57"]
    pr.answer = " 55"
    s = score_code_probe(FivesModel(), encode, pr)
    assert max(range(8), key=s.__getitem__) == 1
    lp5 = torch.log_softmax(torch.tensor([10.0] + [0.0] * 127), 0)[0].item()
    lp_other = torch.log_softmax(torch.tensor([10.0] + [0.0] * 127), 0)[1].item()
    assert s[1] == pytest.approx(lp_other + 2 * lp5)               # " 5 5": space, then two 5s
    assert s[0] == pytest.approx(3 * lp_other)


def test_zero_shot_accuracy_runs_and_is_in_range():
    acc = zero_shot_accuracy(FivesModel(), encode, ks=(1,), n=40)
    assert 0.0 <= acc[1] <= 1.0


def test_zero_shot_refuses_prompts_longer_than_the_window():
    pr = make_code_probe(2, random.Random(1))
    with pytest.raises(ValueError, match="over 16"):
        score_code_probe(FivesModel(), encode, pr, max_tokens=16)
    assert len(score_code_probe(FivesModel(), encode, pr, max_tokens=None)) == 8
    with pytest.raises(ValueError, match="window"):
        zero_shot_accuracy(FivesModel(), encode, ks=(8,), n=2)    # characters: far over 512
    assert C.ZS_MAX_TOKENS == 512
