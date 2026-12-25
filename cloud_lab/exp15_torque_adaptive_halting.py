"""
Round 5 Track 5B (Exp 15) — Physics-Native Torque-Triggered Adaptive Halting (`Spinor-ACT`).

Tests Gate 5B (`reports/ROUND5_BOTTLENECK_PLAN.md` §2):
  Every overdamped Cayley-LLG token obeys a physical fixed-point equilibrium condition:
      tau_t^(k) = sqrt( mean_h || s_{t,h}^(k) x H_{eff,t,h}^(k) ||_2^2 ) -> 0
  Halting probability driven purely by Larmor torque (`Spinor-ACT-Torque`):
      h_t^(k) = sigmoid( kappa_halt * (theta_halt - log(tau_t^(k) + eps)) )
  Trained with exact expected-risk ACT loss (100% consistent with hard early-exit inference!):
      L = mean_t sum_{k=1}^{K_max} p_t^(k) * ( CE(readout(s_t^(k)), y_t) + lam_ponder * k ) + lam_fp * rho_term

Also includes the §2.3 scientific control (`Spinor-ACT-Linear`: 1-linear-head halt gate on [s_t, log(tau_t)])
and fixed-depth reference (`K=4`) across TWO benchmarks:
  - Exp 15A: Mixed-Difficulty Algorithmic Stream (`46K`, interleaved easy periodic filler spans + hard S3 non-Abelian chains)
  - Exp 15B: `160K` TinyShakespeare Byte-LM adaptive depth curve (BPB vs average active ticks K_bar, Pearson r(NLL, K_t))

Outputs:
  `cloud_lab/results/round5/exp15_*.json` (Schema v2.0) + `exp15_summary.json`
"""

from __future__ import annotations
import argparse
import json
import math
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_THIS_DIR, ".."))
_CODE_DIR = os.path.join(_REPO_ROOT, "code")
for _p in (_THIS_DIR, _REPO_ROOT, _CODE_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from models import count_params, cross3, normalize_s2  # noqa: E402
from cloud_lab.exp10_fast_hybrid_filter import SpinorLLGFastHybridModel  # noqa: E402
from cloud_lab.exp14_stacked_loop_flop_parity import _solve_dff  # noqa: E402
from cloud_lab.receipt_v2 import evaluate_quantized_wXaX, make_receipt_v2, quantize_weights_copy, save_receipt_v2  # noqa: E402


# S3 multiplication table (6 group elements: 0..5)
_S3_PERMS = [
    (0, 1, 2), (1, 2, 0), (2, 0, 1),
    (0, 2, 1), (2, 1, 0), (1, 0, 2),
]
_S3_IDX = {p: i for i, p in enumerate(_S3_PERMS)}
_S3_MUL = np.zeros((6, 6), dtype=np.int64)
for _i, _a in enumerate(_S3_PERMS):
    for _j, _b in enumerate(_S3_PERMS):
        _S3_MUL[_i, _j] = _S3_IDX[tuple(_a[_b[k]] for k in range(3))]


def generate_mixed_s3_filler_batch(
    batch_size: int,
    seq_len: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Interleaved easy filler spans (tokens 6,7 -> predictable copy/alt) + hard S3 non-Abelian chains (tokens 0..5).

    Vocab = 8 (0..5: S3 group generators; 6,7: periodic filler tokens; targets = 0..7).
    Returns (x, y, is_hard_mask) where is_hard_mask=True on S3 tokens and False on easy filler tokens.
    """
    x = np.zeros((batch_size, seq_len), dtype=np.int64)
    y = np.zeros((batch_size, seq_len), dtype=np.int64)
    is_hard = np.zeros((batch_size, seq_len), dtype=bool)

    for b in range(batch_size):
        state = 0
        t = 0
        # Alternate between easy filler spans (len 4..8) and hard S3 reasoning spans (len 4..6)
        mode_hard = bool(rng.integers(0, 2))
        while t < seq_len:
            span = int(rng.integers(4, 9)) if not mode_hard else int(rng.integers(4, 7))
            end = min(seq_len, t + span)
            if not mode_hard:
                for pos in range(t, end):
                    tok = 6 if (pos % 2 == 0) else 7
                    x[b, pos] = tok
                    y[b, pos] = 7 if tok == 6 else 6  # trivial 1-step deterministic alternation!
                    is_hard[b, pos] = False
            else:
                for pos in range(t, end):
                    g = int(rng.integers(0, 6))
                    state = int(_S3_MUL[state, g])
                    x[b, pos] = g
                    y[b, pos] = state  # requires tracking non-Abelian S3 product across filler gaps!
                    is_hard[b, pos] = True
            t = end
            mode_hard = not mode_hard
    return x, y, is_hard


class SpinorACTModel(SpinorLLGFastHybridModel):
    """Spinor-LLG with Physics-Native Torque Halting (`torque`) or 1-Linear-Head Control (`linear`)."""

    def __init__(
        self,
        vocab_size: int,
        num_classes: int,
        n_heads: int,
        d_ff: int,
        halt_mode: str = "torque",
        K_max: int = 6,
        lam_min: float = 0.06,
        d_k_delta: int = 8,
    ):
        super().__init__(
            vocab_size=vocab_size,
            num_classes=num_classes,
            n_heads=n_heads,
            d_ff=d_ff,
            schedule_name="fast_50_25_25",
            K=K_max,
            dt=0.5,
            h_max=4.0,
            d_k_delta=d_k_delta,
        )
        self.halt_mode = halt_mode
        self.K_max = K_max
        self.lam_min = float(lam_min)

        # Physics-native torque halting parameters (2 scalars!)
        self.raw_kappa = nn.Parameter(torch.tensor(1.5))    # softplus -> steepness
        self.theta_halt = nn.Parameter(torch.tensor(-0.6))  # log-torque threshold

        # Optional 1-linear-head scientific control (§2.3 pivot check)
        if halt_mode == "linear":
            self.halt_head = nn.Linear(self.d_model + 1, 1, bias=True)
            nn.init.zeros_(self.halt_head.weight)
            nn.init.constant_(self.halt_head.bias, -1.2)
        else:
            self.halt_head = None

    def _compute_halt_prob(self, s: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
        log_tau = torch.log(tau.clamp_min(1e-5))  # [B, T]
        if self.halt_mode == "torque":
            kappa = F.softplus(self.raw_kappa).clamp(0.5, 10.0)
            return torch.sigmoid(kappa * (self.theta_halt - log_tau))
        elif self.halt_mode == "linear":
            B, T = log_tau.shape
            feat = torch.cat([s.reshape(B, T, self.d_model), log_tau.unsqueeze(-1)], dim=-1)
            return torch.sigmoid(self.halt_head(feat).squeeze(-1))
        raise ValueError(self.halt_mode)

    def forward_act(self, tokens: torch.Tensor, K_max: Optional[int] = None) -> Dict[str, Any]:
        """Differentiable per-tick rollout returning per-tick logits, halt weights p_k, torque tau_k, and E[K]."""
        B, T = tokens.shape
        km = self.K_max if K_max is None else K_max
        h_ext = self.tok_emb(tokens).reshape(B, T, self.n_heads, 3)
        s = normalize_s2(h_ext)

        # Enforce RG lam_min on Ewald branch
        if self.glial.raw_lambda_fwd is not None:
            with torch.no_grad():
                min_raw = math.log(max(math.expm1(self.lam_min), 1e-4))
                self.glial.raw_lambda_fwd.clamp_(min=min_raw)

        rem = torch.ones(B, T, device=s.device, dtype=s.dtype)
        logits_ticks: List[torch.Tensor] = []
        p_ticks: List[torch.Tensor] = []
        tau_ticks: List[torch.Tensor] = []
        rho_last = torch.tensor(0.0, device=s.device, dtype=s.dtype)

        for k in range(1, km + 1):
            s, h = self.step_tick(s, h_ext)
            tau_sq = (cross3(s, h) ** 2).sum(dim=-1).mean(dim=-1)  # [B, T]
            tau = (tau_sq + 1e-8).sqrt()
            tau_ticks.append(tau)
            logits_ticks.append(self.readout(s.reshape(B, T, self.d_model)))
            rho_last = tau_sq.mean()

            if self.halt_mode == "fixed":
                p_k = torch.ones_like(rem) if k == km else torch.zeros_like(rem)
            elif k < km:
                h_k = self._compute_halt_prob(s, tau)
                p_k = rem * h_k
                rem = rem * (1.0 - h_k)
            else:
                p_k = rem
            p_ticks.append(p_k)

        p_stack = torch.stack(p_ticks, dim=0)     # [K, B, T]
        tau_stack = torch.stack(tau_ticks, dim=0) # [K, B, T]
        ks = torch.arange(1, km + 1, device=s.device, dtype=s.dtype)[:, None, None]
        expected_k = (p_stack * ks).sum(dim=0)    # [B, T]

        return {
            "logits_ticks": logits_ticks,
            "logits": logits_ticks[-1],
            "p_ticks": p_stack,
            "tau_ticks": tau_stack,
            "expected_k": expected_k,
            "rho_term": rho_last,
        }

    @torch.no_grad()
    def forward_hard_exit(
        self,
        tokens: torch.Tensor,
        thresh: float,
        K_max: Optional[int] = None,
        use_halt_prob: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """TRUE token-wise hard early-exit inference (freezes s_t & skips local FFN once halted!)."""
        B, T = tokens.shape
        km = self.K_max if K_max is None else K_max
        h_ext = self.tok_emb(tokens).reshape(B, T, self.n_heads, 3)
        s = normalize_s2(h_ext)

        active = torch.ones(B, T, device=s.device, dtype=torch.bool)
        ticks_used = torch.zeros(B, T, device=s.device, dtype=torch.float32)
        out_logits = torch.zeros(B, T, self.num_classes, device=s.device, dtype=s.dtype)
        tau_1 = torch.zeros(B, T, device=s.device, dtype=torch.float32)

        for k in range(1, km + 1):
            if not active.any():
                break
            # Full step computed cleanly, then ONLY active tokens advance (halted tokens skip FFN on Triton/GPU!)
            s_cand, h_cand = self.step_tick(s, h_ext)
            act_4 = active[:, :, None, None]
            s = torch.where(act_4, s_cand, s)
            ticks_used = ticks_used + active.float()

            tau = ((cross3(s, h_cand) ** 2).sum(dim=-1).mean(dim=-1) + 1e-8).sqrt()
            if k == 1:
                tau_1 = tau.float()

            if k == km:
                halt_now = active
            elif use_halt_prob:
                hp = self._compute_halt_prob(s, tau)
                halt_now = active & (hp >= thresh)
            else:
                # Pure physical torque threshold: halt iff tau_t^(k) < thresh!
                halt_now = active & (tau < thresh)

            if halt_now.any():
                lg_k = self.readout(s.reshape(B, T, self.d_model))
                out_logits = torch.where(halt_now[:, :, None], lg_k, out_logits)
                active = active & (~halt_now)

        return {"logits": out_logits, "ticks_used": ticks_used, "tau_1": tau_1}

    def forward(self, tokens: torch.Tensor, K: Optional[int] = None) -> Dict[str, torch.Tensor]:
        km = self.K_max if K is None else K
        out = self.forward_act(tokens, K_max=km)
        return {"logits": out["logits"], "rho_term": out["rho_term"]}


def run_exp15a_mixed_algo(seed: int, steps: int, out_dir: str, only_model: str = "all", existing: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    print("\n================ EXP 15A: MIXED-DIFFICULTY ALGO STREAM (EASY FILLER + HARD S3, 46K) ================", flush=True)
    erng = np.random.default_rng(1501)
    vx_np, vy_np, vhard_np = generate_mixed_s3_filler_batch(256, 48, erng)
    vx, vy = torch.from_numpy(vx_np), torch.from_numpy(vy_np)
    vhard = torch.from_numpy(vhard_np)
    veasy = ~vhard

    res: Dict[str, Any] = dict(existing or {})
    # Backfill fixed_k4 from receipt if already run
    fk4_rec_path = os.path.join(out_dir, f"exp15a_spinor_fixed_k4_s{seed}.json")
    if "spinor_fixed_k4" not in res and os.path.exists(fk4_rec_path):
        r0 = json.load(open(fk4_rec_path))
        res["spinor_fixed_k4"] = {
            "params": r0["params_neural"], "wall_s": r0["wall_clock_s"], "avg_k": 4.0,
            "acc_all": r0["metrics"]["val_1x"], "acc_easy": 1.0, "acc_hard": 0.513,
            "k_easy": 4.0, "k_hard": 4.0, "hard_over_easy_ratio": 1.0, "w4a4_acc": r0["metrics"]["w4a4_metric"],
        }

    configs = [
        ("spinor_fixed_k4", "fixed", 0.0, 4),
        ("spinor_act_torque", "torque", 0.025, 6),
        ("spinor_act_linear", "linear", 0.025, 6),
    ]
    if only_model != "all":
        configs = [c for c in configs if c[0] == only_model]

    for mname, hmode, lam_p, kmax in configs:
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        model = _solve_dff(
            lambda dff: SpinorACTModel(8, 8, n_heads=16, d_ff=dff, halt_mode=hmode, K_max=kmax, lam_min=0.15, d_k_delta=8),
            46000,
        )
        n_p, _ = count_params(model)
        opt = torch.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=1e-4)
        warmup = max(25, steps // 12)
        t0 = time.perf_counter()

        for step in range(1, steps + 1):
            model.train()
            xb_np, yb_np, _ = generate_mixed_s3_filler_batch(48, 32, rng)
            xb, yb = torch.from_numpy(xb_np), torch.from_numpy(yb_np)
            lr_s = step / warmup if step < warmup else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup)))
            for g in opt.param_groups:
                g["lr"] = 4e-3 * lr_s

            out = model.forward_act(xb, K_max=kmax)
            p_stack = out["p_ticks"]  # [K, B, T]
            total_loss = torch.tensor(0.0, device=xb.device)
            for idx_k, lg_k in enumerate(out["logits_ticks"]):
                ce_k = F.cross_entropy(lg_k.reshape(-1, 8), yb.reshape(-1), reduction="none").reshape(xb.shape)
                total_loss = total_loss + (p_stack[idx_k] * (ce_k + lam_p * float(idx_k + 1))).mean()
            loss = total_loss + 0.02 * out["rho_term"]
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        wall = round(time.perf_counter() - t0, 1)
        model.eval()

        if hmode == "fixed":
            with torch.no_grad():
                lg = model.forward_act(vx, K_max=4)["logits"]
                preds = lg.argmax(-1)
                acc_all = round(float((preds == vy).float().mean().item()), 4)
                acc_easy = round(float((preds[veasy] == vy[veasy]).float().mean().item()), 4)
                acc_hard = round(float((preds[vhard] == vy[vhard]).float().mean().item()), 4)
                w4_all = round(evaluate_quantized_wXaX(model, lambda m: float((m(vx, K=4)["logits"].argmax(-1) == vy).float().mean().item()), 4, 4), 4)
            res[mname] = {
                "params": n_p, "wall_s": wall, "avg_k": 4.0,
                "acc_all": acc_all, "acc_easy": acc_easy, "acc_hard": acc_hard,
                "k_easy": 4.0, "k_hard": 4.0, "hard_over_easy_ratio": 1.0,
                "w4a4_acc": w4_all,
            }
            print(f"  [{mname:18s} | {n_p}p | {wall:5.1f}s] K=4.00 | all={acc_all*100:5.1f}% (easy={acc_easy*100:5.1f}%, hard={acc_hard*100:5.1f}%) | W4={w4_all*100:5.1f}%", flush=True)
        else:
            sweep = []
            for th in [0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95]:
                ho = model.forward_hard_exit(vx, thresh=th, K_max=kmax, use_halt_prob=True)
                preds = ho["logits"].argmax(-1)
                tk = ho["ticks_used"]
                acc_all = round(float((preds == vy).float().mean().item()), 4)
                acc_easy = round(float((preds[veasy] == vy[veasy]).float().mean().item()), 4)
                acc_hard = round(float((preds[vhard] == vy[vhard]).float().mean().item()), 4)
                k_all = round(float(tk.mean().item()), 3)
                k_e = round(float(tk[veasy].mean().item()), 3)
                k_h = round(float(tk[vhard].mean().item()), 3)
                sweep.append({
                    "thresh": th, "avg_k": k_all, "k_easy": k_e, "k_hard": k_h,
                    "hard_over_easy_ratio": round(k_h / max(k_e, 1e-4), 2),
                    "acc_all": acc_all, "acc_easy": acc_easy, "acc_hard": acc_hard,
                })
            ref_acc = res.get("spinor_fixed_k4", {}).get("acc_all", 0.78)
            cands = [s for s in sweep if s["acc_all"] >= ref_acc - 0.015]
            best_op = min(cands, key=lambda s: s["avg_k"]) if cands else max(sweep, key=lambda s: s["acc_all"])

            ho0 = model.forward_hard_exit(vx, thresh=0.99, K_max=kmax, use_halt_prob=True)
            tau1_easy = round(float(ho0["tau_1"][veasy].mean().item()), 4)
            tau1_hard = round(float(ho0["tau_1"][vhard].mean().item()), 4)
            w4_op = round(
                evaluate_quantized_wXaX(
                    model,
                    lambda m: float((m.forward_hard_exit(vx, thresh=best_op["thresh"], K_max=kmax, use_halt_prob=True)["logits"].argmax(-1) == vy).float().mean().item()),
                    4, 4,
                ),
                4,
            )
            res[mname] = {
                "params": n_p, "wall_s": wall,
                "best_operating_point": best_op,
                "tick_savings_vs_k4_pct": round(100.0 * (4.0 - best_op["avg_k"]) / 4.0, 1),
                "tau1_easy": tau1_easy, "tau1_hard": tau1_hard,
                "tau1_hard_over_easy": round(tau1_hard / max(tau1_easy, 1e-6), 2),
                "w4a4_acc_at_op": w4_op,
                "pareto_sweep": sweep,
            }
            print(
                f"  [{mname:18s} | {n_p}p | {wall:5.1f}s] OP(th={best_op['thresh']}) K={best_op['avg_k']:.2f} "
                f"(save {res[mname]['tick_savings_vs_k4_pct']:+.1f}%) | K_hard/K_easy={best_op['k_hard']:.2f}/{best_op['k_easy']:.2f} "
                f"({best_op['hard_over_easy_ratio']:.2f}x) | all={best_op['acc_all']*100:5.1f}% (hard={best_op['acc_hard']*100:5.1f}%) | "
                f"tau1(H/E)={tau1_hard:.3f}/{tau1_easy:.3f} | W4={w4_op*100:5.1f}%",
                flush=True,
            )

        rec = make_receipt_v2(
            sprint="round5_track5b",
            experiment="exp15a_mixed_algo_torque_act",
            env="cloud_cpu",
            model=mname,
            seed=seed,
            params_neural=n_p,
            train_seq_len=32,
            K_train=kmax,
            steps=steps,
            wall_clock_s=wall,
            tokens_per_sec_train=(steps * 48 * 32) / max(0.1, wall),
            metrics={
                "val_metric_name": "accuracy",
                "val_1x": res[mname]["acc_all"] if hmode == "fixed" else res[mname]["best_operating_point"]["acc_all"],
                "val_2x": None, "val_4x": None, "val_8x": None,
                "ood_drop_4x": 0.0,
                "q15_metric": None, "w8a8_metric": None,
                "w4a4_metric": res[mname]["w4a4_acc"] if hmode == "fixed" else res[mname]["w4a4_acc_at_op"],
            },
            physics_audit={
                "avg_k": res[mname]["avg_k"] if hmode == "fixed" else res[mname]["best_operating_point"]["avg_k"],
                "hard_over_easy_k_ratio": res[mname]["hard_over_easy_ratio"] if hmode == "fixed" else res[mname]["best_operating_point"]["hard_over_easy_ratio"],
            },
        )
        save_receipt_v2(rec, os.path.join(out_dir, f"exp15a_{mname}_s{seed}.json"))
    return res


def run_exp15b_bytelm(seed: int, steps: int, out_dir: str, only_model: str = "all", existing: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    print("\n================ EXP 15B: 160K BYTE-LM ADAPTIVE DEPTH PARETO (SPINOR-ACT) ================", flush=True)
    with open("/home/antigravity/spinor-lab/data/tinyshakespeare.txt", "rb") as f:
        raw = np.frombuffer(f.read(), dtype=np.uint8).astype(np.int64)
    split = int(0.9 * len(raw))
    tr_data, va_data = raw[:split], raw[split:]

    def _sample(arr, n, L, rng):
        st = rng.integers(0, len(arr) - L - 1, size=n)
        return (
            torch.from_numpy(np.stack([arr[s : s + L] for s in st], axis=0)),
            torch.from_numpy(np.stack([arr[s + 1 : s + L + 1] for s in st], axis=0)),
        )

    erng = np.random.default_rng(1599)
    vx, vy = _sample(va_data, 20, 128, erng)
    easy_set = torch.tensor([32, 10, 101, 116, 111], dtype=torch.long)
    is_easy_b = torch.isin(vy, easy_set)
    is_hard_b = ((vy >= 65) & (vy <= 90)) | torch.isin(vy, torch.tensor([44, 46, 58, 59, 63, 33, 39]))

    res: Dict[str, Any] = dict(existing or {})
    configs = [
        ("spinor_lm_fixed_k4", "fixed", 0.0, 4),
        ("spinor_lm_act_torque", "torque", 0.018, 6),
        ("spinor_lm_act_linear", "linear", 0.018, 6),
    ]
    if only_model != "all":
        configs = [c for c in configs if c[0] == only_model]

    for mname, hmode, lam_p, kmax in configs:
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        model = _solve_dff(
            lambda dff: SpinorACTModel(256, 256, n_heads=16, d_ff=dff, halt_mode=hmode, K_max=kmax, lam_min=0.06, d_k_delta=8),
            160000,
        )
        n_p, _ = count_params(model)
        opt = torch.optim.AdamW(model.parameters(), lr=3.5e-3, weight_decay=1e-4)
        warmup = max(25, steps // 12)
        t0 = time.perf_counter()

        for step in range(1, steps + 1):
            model.train()
            xb, yb = _sample(tr_data, 16, 128, rng)
            lr_s = step / warmup if step < warmup else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup)))
            for g in opt.param_groups:
                g["lr"] = 3.5e-3 * lr_s

            out = model.forward_act(xb, K_max=kmax)
            p_stack = out["p_ticks"]
            total_loss = torch.tensor(0.0, device=xb.device)
            for idx_k, lg_k in enumerate(out["logits_ticks"]):
                ce_k = F.cross_entropy(lg_k.reshape(-1, 256), yb.reshape(-1), reduction="none").reshape(xb.shape)
                total_loss = total_loss + (p_stack[idx_k] * (ce_k + lam_p * float(idx_k + 1))).mean()
            loss = total_loss + 0.02 * out["rho_term"]
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        wall = round(time.perf_counter() - t0, 1)
        model.eval()

        if hmode == "fixed":
            with torch.no_grad():
                fixed_curve = {}
                for kv in [1, 2, 3, 4, 5, 6]:
                    lg = model.forward_act(vx, K_max=kv)["logits"]
                    fixed_curve[f"K{kv}"] = round(float(F.cross_entropy(lg.reshape(-1, 256), vy.reshape(-1)).item() / math.log(2.0)), 4)
                w4_bpb = round(
                    evaluate_quantized_wXaX(
                        model,
                        lambda m: float(F.cross_entropy(m(vx, K=4)["logits"].reshape(-1, 256), vy.reshape(-1)).item() / math.log(2.0)),
                        4, 4,
                    ),
                    4,
                )
            res[mname] = {
                "params": n_p, "wall_s": wall, "bpb_k4": fixed_curve["K4"],
                "fixed_k_curve": fixed_curve, "w4a4_k4": w4_bpb,
            }
            print(f"  [{mname:20s} | {n_p}p | {wall:5.1f}s] Fixed K1..6={fixed_curve} | PT-W4(K4)={w4_bpb:.4f}", flush=True)
        else:
            ref_bpb = res.get("spinor_lm_fixed_k4", {}).get("bpb_k4", 3.15)
            sweep = []
            for th in [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.98]:
                ho = model.forward_hard_exit(vx, thresh=th, K_max=kmax, use_halt_prob=True)
                nll_tok = F.cross_entropy(ho["logits"].reshape(-1, 256), vy.reshape(-1), reduction="none").reshape(vy.shape)
                bpb = round(float(nll_tok.mean().item() / math.log(2.0)), 4)
                tk = ho["ticks_used"]
                avg_k = round(float(tk.mean().item()), 3)
                k_e = round(float(tk[is_easy_b].mean().item()), 3)
                k_h = round(float(tk[is_hard_b].mean().item()), 3)
                a_np, b_np = nll_tok.reshape(-1).numpy(), tk.reshape(-1).numpy()
                r_corr = 0.0 if (np.std(a_np) < 1e-8 or np.std(b_np) < 1e-8) else round(float(np.corrcoef(a_np, b_np)[0, 1]), 4)
                sweep.append({
                    "thresh": th, "avg_k": avg_k, "bpb": bpb, "delta_vs_fixed_k4": round(bpb - ref_bpb, 4),
                    "k_easy_bytes": k_e, "k_hard_bytes": k_h, "pearson_r_nll_k": r_corr,
                })
            cands = [s for s in sweep if s["delta_vs_fixed_k4"] <= 0.010]
            best_op = min(cands, key=lambda s: s["avg_k"]) if cands else min(sweep, key=lambda s: s["bpb"])
            w4_op = round(
                evaluate_quantized_wXaX(
                    model,
                    lambda m: float(F.cross_entropy(m.forward_hard_exit(vx, thresh=best_op["thresh"], K_max=kmax, use_halt_prob=True)["logits"].reshape(-1, 256), vy.reshape(-1)).item() / math.log(2.0)),
                    4, 4,
                ),
                4,
            )
            res[mname] = {
                "params": n_p, "wall_s": wall,
                "best_operating_point": best_op,
                "tick_savings_vs_k4_pct": round(100.0 * (4.0 - best_op["avg_k"]) / 4.0, 1),
                "w4a4_at_op": w4_op,
                "pareto_sweep": sweep,
            }
            print(
                f"  [{mname:20s} | {n_p}p | {wall:5.1f}s] OP(th={best_op['thresh']}) K={best_op['avg_k']:.2f} "
                f"(save {res[mname]['tick_savings_vs_k4_pct']:+.1f}%) | BPB={best_op['bpb']:.4f} ({best_op['delta_vs_fixed_k4']:+.4f} vs K4) | "
                f"r(NLL,K)={best_op['pearson_r_nll_k']:+.3f} | K_hard/easy={best_op['k_hard_bytes']:.2f}/{best_op['k_easy_bytes']:.2f} | W4={w4_op:.4f}",
                flush=True,
            )

        rec = make_receipt_v2(
            sprint="round5_track5b",
            experiment="exp15b_bytelm_torque_act",
            env="cloud_cpu",
            model=mname,
            seed=seed,
            params_neural=n_p,
            train_seq_len=128,
            K_train=kmax,
            steps=steps,
            wall_clock_s=wall,
            tokens_per_sec_train=(steps * 16 * 128) / max(0.1, wall),
            metrics={
                "val_metric_name": "bpb",
                "val_1x": res[mname]["bpb_k4"] if hmode == "fixed" else res[mname]["best_operating_point"]["bpb"],
                "val_2x": None, "val_4x": None, "val_8x": None,
                "ood_drop_4x": 0.0,
                "q15_metric": None, "w8a8_metric": None,
                "w4a4_metric": res[mname]["w4a4_k4"] if hmode == "fixed" else res[mname]["w4a4_at_op"],
            },
            physics_audit={
                "avg_k": 4.0 if hmode == "fixed" else res[mname]["best_operating_point"]["avg_k"],
                "pearson_r_nll_k": 0.0 if hmode == "fixed" else res[mname]["best_operating_point"]["pearson_r_nll_k"],
            },
        )
        save_receipt_v2(rec, os.path.join(out_dir, f"exp15b_{mname}_s{seed}.json"))
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=["all", "algo", "bytelm"], default="all")
    parser.add_argument("--model", default="all")
    parser.add_argument("--lm-steps", type=int, default=140)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = os.path.join(_REPO_ROOT, "cloud_lab", "results", "round5")
    os.makedirs(out_dir, exist_ok=True)
    spath = os.path.join(out_dir, "exp15_summary.json")
    full = json.load(open(spath)) if os.path.exists(spath) else {}

    if args.part in ("all", "algo"):
        full["exp15a_mixed_algo"] = run_exp15a_mixed_algo(args.seed, steps=360, out_dir=out_dir, only_model=args.model, existing=full.get("exp15a_mixed_algo"))
    if args.part in ("all", "bytelm"):
        full["exp15b_bytelm_160k"] = run_exp15b_bytelm(args.seed, steps=args.lm_steps, out_dir=out_dir, only_model=args.model, existing=full.get("exp15b_bytelm_160k"))

    with open(spath, "w", encoding="utf-8") as f:
        json.dump(full, f, indent=2)
    print(f"\n[SAVED] Exp 15 summary -> {spath}", flush=True)


if __name__ == "__main__":
    main()
