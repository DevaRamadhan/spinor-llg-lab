"""
Exact O(T) Chunkwise + Parallel-Scan Ewald Exponential Green's Function Operator.

Replaces the O(T^2) explicit [H, T, T] Green's matrix in code/models.py (EwaldGlialField)
with an exact O(T * C) compute / O(T) memory chunkwise formulation + O(log(T/C)) parallel
inter-chunk associative scan:

    a_t = norm_h * sum_{t' <= t} exp(-lam_h * (t - t')) * j_{t'}
        = alpha_h * a_{t-1} + norm_h * j_t,   alpha_h = exp(-lam_h),  norm_h = clamp_min(1 - alpha_h, 0.05)

Exact algebraic match to EwaldGlialField._exp_green_conv (< 1e-6) for both causal and reverse
sweeps, while eliminating the O(T^2) VRAM wall at T = 1024..8192.
"""

from __future__ import annotations
import torch
import torch.nn.functional as F


def chunk_ewald_conv(
    j: torch.Tensor,
    lam: torch.Tensor,
    reverse: bool = False,
    chunk_size: int = 64,
) -> torch.Tensor:
    """Exact O(T) chunkwise exponential Green's function convolution.

    Args:
        j:          [B, T, H, D] (D=3 for S^2 spinors, works for any D)
        lam:        [H] positive screening rates (> 0)
        reverse:    if True, computes anti-causal backward Green's sweep
        chunk_size: intra-chunk block size C (default 64)
    Returns:
        out:        [B, T, H, D]
    """
    B, T, H, D = j.shape
    orig_dtype = j.dtype
    work_dtype = torch.float64 if j.dtype == torch.float64 else torch.float32
    j_f = j.to(work_dtype)
    lam_f = lam.to(work_dtype)

    if reverse:
        j_f = torch.flip(j_f, dims=[1])

    C = min(chunk_size, max(1, T))
    pad = (C - (T % C)) % C
    if pad > 0:
        j_f = F.pad(j_f, (0, 0, 0, 0, 0, pad))

    T_pad = T + pad
    N_c = T_pad // C

    # Reshape to [H, B, N_c, C, D]
    j_c = j_f.permute(2, 0, 1, 3).reshape(H, B * N_c, C, D)

    # Exact C x C lower-triangular exponential decay kernel per head: [H, C, C]
    idx = torch.arange(C, device=j.device, dtype=work_dtype)
    diff = idx[:, None] - idx[None, :]  # [C, C]
    mask = (diff >= 0).to(work_dtype)
    norm_factor = (1.0 - torch.exp(-lam_f)).clamp_min(0.05)  # [H]
    G = torch.exp(-lam_f[:, None, None] * diff.clamp_min(0.0)[None, :, :]) * mask[None, :, :]
    G = G * norm_factor[:, None, None]  # [H, C, C]

    # Phase 1: Parallel intra-chunk convolution across all B * N_c chunks via BLAS bmm
    # [H, C, C] @ [H, C, B * N_c * D] -> [H, C, B * N_c * D]
    j_mat = j_c.permute(0, 2, 1, 3).reshape(H, C, B * N_c * D)
    local_out = torch.bmm(G, j_mat).reshape(H, C, B, N_c, D).permute(2, 0, 3, 1, 4)
    # local_out: [B, H, N_c, C, D]

    if N_c > 1:
        # Phase 2: Exact O(log N_c) parallel prefix scan over chunk-end states
        # s[c] = alpha_chunk * s[c-1] + local_end[c],  alpha_chunk = exp(-lam * C)
        s = local_out[:, :, :, -1, :]  # [B, H, N_c, D]
        a = torch.exp(-lam_f * float(C)).view(1, H, 1, 1).expand(B, H, N_c, 1)

        stride = 1
        while stride < N_c:
            s_prev, s_curr = s[:, :, :-stride], s[:, :, stride:]
            a_prev, a_curr = a[:, :, :-stride], a[:, :, stride:]
            new_s = a_curr * s_prev + s_curr
            new_a = a_curr * a_prev
            s = torch.cat([s[:, :, :stride], new_s], dim=2)
            a = torch.cat([a[:, :, :stride], new_a], dim=2)
            stride *= 2

        # Incoming state entering chunk c is s[c-1] (zeros for chunk 0)
        zeros = torch.zeros(B, H, 1, D, device=j.device, dtype=work_dtype)
        s_prev_chunk = torch.cat([zeros, s[:, :, :-1, :]], dim=2)  # [B, H, N_c, D]

        # Phase 3: Add decayed incoming state across each chunk (step offset t+1 from previous chunk end)
        # decay_in[h, t] = exp(-lam_h * (t + 1))
        decay_in = torch.exp(-lam_f[:, None] * (idx[None, :] + 1.0))  # [H, C]
        out = local_out + decay_in[None, :, None, :, None] * s_prev_chunk.unsqueeze(3)
    else:
        out = local_out

    # Reshape back to [B, T_pad, H, D]
    out = out.reshape(B, H, T_pad, D).permute(0, 2, 1, 3)
    if pad > 0:
        out = out[:, :T, :, :]
    if reverse:
        out = torch.flip(out, dims=[1])
    return out.contiguous().to(orig_dtype)
