"""
Physics & Engineering Diagnostics Suite for Track 1:
  1. Accuracy & Loss across ID, OOD, and K-tick depth extrapolation (K = 4..16)
  2. Empirical Lyapunov Exponent lambda_L (contraction < 0 vs blowup > 0)
  3. Geodesic Kick Recovery (%) after finite perturbation at tick K
  4. Activation Outlier Ratio S_act = max(|x|) / RMS(x)
  5. Q1.15 Fixed-Point Quantization & Per-Tensor W8A8 Quantization parity
  6. Linear Readout Probe R^2 (measures manifold linearity directly on top state)
"""

from __future__ import annotations
import copy
import math
from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from models import SpinorLLGModel, LoopedTransformerModel, normalize_s2


@torch.no_grad()
def evaluate_eval_task(
    model: nn.Module,
    loader: DataLoader,
    K: Optional[int] = None,
) -> Dict[str, float]:
    """Evaluate exact ROOT operator accuracy and all-node accuracy on Hierarchical EVAL mod 5."""
    model.eval()
    root_correct = 0
    root_total = 0
    node_correct = 0
    node_total = 0
    total_loss = 0.0
    total_rho = 0.0
    n_batches = 0
    for x, mask, op_targets, root_idx, y in loader:
        out = model(x, mask=mask, K=K)
        logits = out["logits"]  # [B, T, 5]
        b_idx = torch.arange(x.size(0), device=x.device)
        root_logits = logits[b_idx, root_idx]  # [B, 5]
        loss = F.cross_entropy(root_logits, y)
        root_preds = root_logits.argmax(dim=-1)
        root_correct += (root_preds == y).sum().item()
        root_total += y.numel()

        valid_ops = op_targets != -100
        if valid_ops.any():
            node_preds = logits[valid_ops].argmax(dim=-1)
            node_correct += (node_preds == op_targets[valid_ops]).sum().item()
            node_total += valid_ops.sum().item()

        total_loss += loss.item()
        total_rho += out["rho_term"].item()
        n_batches += 1
    return {
        "acc": 100.0 * root_correct / max(1, root_total),
        "node_acc": 100.0 * node_correct / max(1, node_total),
        "loss": total_loss / max(1, n_batches),
        "rho_term": total_rho / max(1, n_batches),
    }


@torch.no_grad()
def measure_dynamical_stability(
    model: nn.Module,
    sample_x: torch.Tensor,
    sample_mask: Optional[torch.Tensor] = None,
    K_base: int = 6,
    K_extra: int = 4,
    eps_lyap: float = 1e-3,
    kick_mag: float = 0.25,
) -> Dict[str, float]:
    """Measure Lyapunov exponent lambda_L, geodesic kick recovery %, and S_act."""
    model.eval()
    is_spinor = isinstance(model, SpinorLLGModel)

    # 1. Run unperturbed trajectory to tick K_base
    out0 = model(sample_x, mask=sample_mask, K=K_base, return_state=True)
    s_base = out0["state"]       # [B, T, H, 3] for Spinor, [B, T, D] for TF
    h_ext = out0["h_ext"]
    s_flat = out0["state_flat"]

    # Activation outlier ratio S_act = max(|x|) / RMS(x)
    if sample_mask is not None:
        valid = sample_mask.bool()
        vals = s_flat[valid]
    else:
        vals = s_flat.reshape(-1)
    rms = torch.sqrt((vals ** 2).mean()).clamp_min(1e-8)
    s_act = (vals.abs().max() / rms).item()

    # Check S^2 norm preservation error (for spinor models)
    norm_err = 0.0
    if is_spinor:
        norms = s_base.norm(dim=-1)
        if sample_mask is not None:
            norms = norms[sample_mask.bool()]
        norm_err = (norms - 1.0).abs().max().item()

    # Helper to advance state by n_steps from a given state
    def advance(st: torch.Tensor, n_steps: int) -> torch.Tensor:
        cur = st.clone()
        for _ in range(n_steps):
            if is_spinor:
                cur, _ = model.step_tick(cur, h_ext, mask=sample_mask)
            else:
                cur = model.step_tick(cur, h_ext, mask=sample_mask)
        return cur

    # Helper to create tangent perturbation on S^2 (or Euclidean for TF)
    def perturb(st: torch.Tensor, mag: float, seed: int) -> Tuple[torch.Tensor, torch.Tensor]:
        gen = torch.Generator(device=st.device).manual_seed(seed)
        noise = torch.randn(st.shape, generator=gen, device=st.device, dtype=st.dtype)
        if is_spinor:
            dot = (noise * st).sum(dim=-1, keepdim=True)
            tan = noise - dot * st
            tan = tan / tan.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            st_p = normalize_s2(st + mag * tan)
        else:
            rms_s = torch.sqrt((st ** 2).mean(dim=-1, keepdim=True)).clamp_min(1e-6)
            tan = noise / noise.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            st_p = st + (mag * rms_s) * tan
        if sample_mask is not None:
            m = sample_mask[:, :, None, None] if is_spinor else sample_mask[:, :, None]
            st_p = torch.where(m > 0.5, st_p, st)
        return st_p, (st_p - st)

    def dist(a: torch.Tensor, b: torch.Tensor) -> float:
        if is_spinor:
            cos = (a * b).sum(dim=-1).clamp(-1.0, 1.0)
            ang = torch.acos(cos)
            if sample_mask is not None:
                ang = ang[sample_mask.bool()]
            return ang.mean().item()
        else:
            d = (a - b).norm(dim=-1)
            if sample_mask is not None:
                d = d[sample_mask.bool()]
            return d.mean().item()

    # 2. Lyapunov exponent lambda_L over K_base -> K_base + K_extra
    s_end = advance(s_base, K_extra)
    s_pert_0, _ = perturb(s_base, eps_lyap, seed=999)
    d0 = max(dist(s_pert_0, s_base), 1e-9)
    s_pert_end = advance(s_pert_0, K_extra)
    d_end = max(dist(s_pert_end, s_end), 1e-12)
    lyap_lambda = math.log(d_end / d0) / K_extra

    # 3. Finite geodesic kick recovery (%)
    s_kick_0, _ = perturb(s_base, kick_mag, seed=1337)
    dk0 = max(dist(s_kick_0, s_base), 1e-9)
    s_kick_end = advance(s_kick_0, K_extra)
    dk_end = dist(s_kick_end, s_end)
    kick_recovery_pct = 100.0 * (1.0 - dk_end / dk0)

    # 4. Fixed-point step residual ||s^(K+1) - s^(K)||
    s_plus1 = advance(s_base, 1)
    step_delta = dist(s_plus1, s_base)

    return {
        "lyap_lambda": lyap_lambda,
        "kick_recovery_pct": kick_recovery_pct,
        "s_act": s_act,
        "step_delta": step_delta,
        "s2_norm_err": norm_err,
    }


@torch.no_grad()
def quantize_model_copy(model: nn.Module, bits: int = 16) -> nn.Module:
    """Create a quantized copy simulating Q1.15 (16-bit per-tensor) or W8 (8-bit per-tensor)."""
    qmodel = copy.deepcopy(model)
    qmax = (1 << (bits - 1)) - 1  # 32767 for Q1.15, 127 for W8
    for p in qmodel.parameters():
        max_abs = p.abs().max().clamp_min(1e-8)
        scale = max_abs / float(qmax)
        p.copy_(torch.round(p / scale).clamp(-qmax, qmax) * scale)
    return qmodel


@torch.no_grad()
def evaluate_w8a8(
    model: nn.Module,
    loader: DataLoader,
    K: Optional[int] = None,
) -> float:
    """Evaluate per-tensor W8A8 (8-bit weights + 8-bit quantized readout activations) at root."""
    qmodel = quantize_model_copy(model, bits=8)
    qmodel.eval()
    correct = 0
    total = 0
    for x, mask, op_targets, root_idx, y in loader:
        out = qmodel(x, mask=mask, K=K, return_state=True)
        s_flat = out["state_flat"]
        b_idx = torch.arange(x.size(0), device=x.device)
        feat = s_flat[b_idx, root_idx, :]
        if isinstance(qmodel, LoopedTransformerModel):
            feat = qmodel.final_norm(feat)
        scale = feat.abs().max().clamp_min(1e-8) / 127.0
        feat_q = torch.round(feat / scale).clamp(-127, 127) * scale
        logits = qmodel.readout(feat_q)
        preds = logits.argmax(dim=-1)
        correct += (preds == y).sum().item()
        total += y.numel()
    return 100.0 * correct / max(1, total)


@torch.no_grad()
def measure_linear_probe_r2(
    model: nn.Module,
    loader: DataLoader,
    K: Optional[int] = None,
    num_classes: int = 5,
) -> float:
    """Fit a closed-form ridge linear probe directly on top-manifold operator features -> one-hot target.
    Directly tests whether the top representation is linearly readable (high R^2) vs buried!
    """
    model.eval()
    feats = []
    targets = []
    for x, mask, op_targets, root_idx, y in loader:
        out = model(x, mask=mask, K=K, return_state=True)
        sf = out["state_flat"]
        if isinstance(model, LoopedTransformerModel):
            sf = model.final_norm(sf)
        valid_ops = op_targets != -100
        if valid_ops.any():
            feats.append(sf[valid_ops])
            targets.append(F.one_hot(op_targets[valid_ops], num_classes=num_classes).float())
    X = torch.cat(feats, dim=0)
    Y = torch.cat(targets, dim=0)
    ones = torch.ones(X.size(0), 1, device=X.device)
    Xb = torch.cat([X, ones], dim=1)
    n_half = Xb.size(0) // 2
    X_tr, Y_tr = Xb[:n_half], Y[:n_half]
    X_ev, Y_ev = Xb[n_half:], Y[n_half:]
    reg = 1.0 * torch.eye(Xb.size(1), device=X.device)
    W = torch.linalg.solve(X_tr.T @ X_tr + reg, X_tr.T @ Y_tr)
    Y_pred = X_ev @ W
    ss_res = ((Y_ev - Y_pred) ** 2).sum().item()
    ss_tot = ((Y_ev - Y_ev.mean(dim=0, keepdim=True)) ** 2).sum().item()
    return 1.0 - ss_res / max(ss_tot, 1e-8)
