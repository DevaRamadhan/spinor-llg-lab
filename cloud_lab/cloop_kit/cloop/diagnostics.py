"""Diagnostics for loop runs (C-Loop plan, Diagnostics and failure modes).

None of these is a gate. Each one names a known way loops fail; `summarize_run` turns
them into flags using the thresholds in config.py.
"""
from __future__ import annotations

import math
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from . import config as C


def bpb(total_nll_nats: float, total_bytes: float) -> float:
    """Bits per byte from a summed next-token NLL in nats and the bytes it covers."""
    return total_nll_nats / (math.log(2) * total_bytes)


@torch.no_grad()
def total_nll(model, batches: Iterable[Tuple[torch.Tensor, torch.Tensor]], R=None,
              ignore_index: int = -100) -> Tuple[float, int]:
    """Summed NLL (nats) and token count over (idx, targets) pairs; targets already shifted."""
    tot, n = 0.0, 0
    for idx, tgt in batches:
        logits = model(idx, R=R)
        tot += F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), tgt.reshape(-1),
                               ignore_index=ignore_index, reduction="sum").item()
        n += int((tgt != ignore_index).sum())
    return tot, n


def r_sweep(model, batches_fn: Callable[[], Iterable], total_bytes: float,
            Rs: Sequence[int] = C.R_SWEEP) -> Dict[int, float]:
    """BPB at each R. batches_fn() must return a fresh pass over the same validation batches."""
    model.eval()
    return {R: bpb(total_nll(model, batches_fn(), R=R)[0], total_bytes) for R in Rs}


@torch.no_grad()
def pass_trace(model, idx: torch.Tensor, R_max: int = 16) -> List[dict]:
    """Per pass: mean relative step ||s_r - s_(r-1)|| / ||s_(r-1)|| and mean token cosine."""
    model.eval()
    trace: List[dict] = []
    model(idx, R=R_max, trace=trace)
    return trace


@torch.no_grad()
def sublayer_record(model, idx: torch.Tensor, R: int) -> dict:
    """Near-zero sublayer sums and mixer stats (DP2 state norm, window max logit) per pass."""
    model.eval()
    model.core.record = {}
    try:
        model(idx, R=R)
        return model.core.record
    finally:
        model.core.record = None


def loop_scalars(model) -> Dict[str, List[float]]:
    ga, gm, lam = (t.detach().float().cpu().tolist() for t in model.core.scalars())
    return {"gamma_a": ga, "gamma_m": gm, "lambda": lam}


def bridge_deviation(model) -> List[float]:
    b = model.core.bridge
    return [] if b is None else b.deviation().float().cpu().tolist()


def _per_pass(records: List[dict], key: str, reduce=max) -> Dict[int, float]:
    by: Dict[int, List[float]] = {}
    for r in records:
        if key in r:
            by.setdefault(r["pass"], []).append(r[key])
    return {p: reduce(v) for p, v in sorted(by.items())}


def summarize_run(model, idx: torch.Tensor, R_eval: int = C.R_EVAL, R_max: int = 16,
                  r_sweep_bpb: Optional[Dict[int, float]] = None,
                  ptq_drift: Optional[float] = None,
                  c24_ptq_drift: Optional[float] = None) -> dict:
    """All diagnostics for one loop checkpoint on a batch of validation tokens `idx`."""
    out: dict = {}
    trace = pass_trace(model, idx, R_max)
    steps = [t["step"] for t in trace]
    out["pass_steps"] = steps
    out["ballistic_orbit"] = len(steps) >= 8 and steps[-1] >= steps[6]   # not shrinking after pass 7
    out["token_cos_max"] = max(t["token_cos"] for t in trace)
    out["token_collapse"] = out["token_cos_max"] > C.COLLAPSE_COS
    rec = sublayer_record(model, idx, R_eval)
    out["near_zero_min"] = min(r["min_ratio"] for r in rec.get("near_zero", [{"min_ratio": math.inf}]))
    out["near_zero_flag"] = out["near_zero_min"] < C.NEAR_ZERO_RATIO
    sc = loop_scalars(model)
    out["scalars"] = sc
    out["switched_off"] = any(v < C.SWITCHED_OFF for vals in sc.values() for v in vals)
    out["bridge_deviation"] = bridge_deviation(model)
    deep = sublayer_record(model, idx, R_max)
    stats = deep.get("mixer_stats", [])
    win = _per_pass(stats, "window_max_logit", max)
    dp2 = _per_pass(stats, "dp2_state_norm", lambda v: sum(v) / len(v))
    out["window_max_logit_by_pass"] = win
    out["dp2_state_norm_by_pass"] = dp2
    out["window_logits_rising"] = bool(win) and win[max(win)] > 1.5 * win[min(win)]
    out["dp2_state_rising"] = bool(dp2) and dp2[max(dp2)] > 1.5 * dp2[min(dp2)]
    if r_sweep_bpb is not None and 2 in r_sweep_bpb and C.R_EVAL in r_sweep_bpb:
        out["loop_ignored"] = r_sweep_bpb[2] - r_sweep_bpb[C.R_EVAL] < C.LOOP_IGNORED_BPB
    if ptq_drift is not None and c24_ptq_drift is not None:
        out["ptq_drift_flag"] = (ptq_drift > C.PTQ_DRIFT_FACTOR * c24_ptq_drift
                                 or ptq_drift > C.PTQ_DRIFT_ABS)
    out["flags"] = [k for k in ("ballistic_orbit", "token_collapse", "near_zero_flag",
                                "switched_off", "window_logits_rising", "dp2_state_rising",
                                "loop_ignored", "ptq_drift_flag") if out.get(k)]
    return out


class ClipCounter:
    """Share of optimizer steps on which gradient clipping engaged. Feed it the total norm that
    torch.nn.utils.clip_grad_norm_ returns. Loop arms sum the two passes' gradients on shared
    core weights, so report this for C24 and each loop arm (flag: loop > 2x C24)."""

    def __init__(self, max_norm: float = 1.0):
        self.max_norm, self.steps, self.clipped = max_norm, 0, 0

    def update(self, total_norm: float) -> None:
        self.steps += 1
        self.clipped += int(float(total_norm) > self.max_norm)

    @property
    def fraction(self) -> float:
        return self.clipped / self.steps if self.steps else 0.0


class SpikeMonitor:
    """Abort rule: a non-finite loss at once, or loss above SPIKE_FACTOR x the running mean
    for SPIKE_STEPS consecutive steps. Spiking steps do not update the running mean.
    An abort counts as a G1 failure."""

    def __init__(self, factor: float = C.SPIKE_FACTOR, steps: int = C.SPIKE_STEPS,
                 beta: float = 0.99, warmup: int = 50):
        self.factor, self.steps, self.beta, self.warmup = factor, steps, beta, warmup
        self.mean: Optional[float] = None
        self.run = 0
        self.n = 0
        self.reason: Optional[str] = None

    def update(self, loss: float) -> bool:
        """Feed one step's loss; True means stop the run (see .reason)."""
        self.n += 1
        if not math.isfinite(loss):
            self.reason = f"non-finite loss at step {self.n}"
            return True
        if self.mean is None:
            self.mean = loss
            return False
        if self.n > self.warmup and loss > self.factor * self.mean:
            self.run += 1
            if self.run >= self.steps:
                self.reason = (f"loss above {self.factor}x the running mean for "
                               f"{self.steps} steps (step {self.n})")
                return True
            return False
        self.run = 0
        self.mean = self.beta * self.mean + (1 - self.beta) * loss
        return False

    def state_dict(self) -> dict:
        return {"mean": self.mean, "run": self.run, "n": self.n}

    def load_state_dict(self, sd: dict) -> None:
        self.mean, self.run, self.n = sd["mean"], sd["run"], sd["n"]
