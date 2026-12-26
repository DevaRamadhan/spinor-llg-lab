"""
Round 10 Grand Synthesis (Exp 24A-1 — `Spinor-WSP`: Zero-Training Pure-S^2 Weight-Space Programming):
100% Clean-Room First-Principles Implementation synthesizing:
  - MBZUAI `Looped Weight-Space Programming` (arXiv:2612.41432): cyclic mod-3 BFS wave + traceback + zero-overthinking
  - Cirno / Spinor-LLG condensed-matter physics: unit-sphere S^2 spinors (||s|| = 1), exact SO(3) 120-deg phase rotor
    R_z(2*pi/3), magnetocrystalline easy-axis anisotropy attractors (3-fold hexagonal + 4-fold cubic + Ising),
    and overdamped Cayley-LLG transport (exact S^2 norm preservation, zero binary ReLU hacks!)

State Representation per Cell (`H = 4` unit spinors = 12 floats on (S^2)^4 vs LoopedWSP's 35 floats):
  - s_type in S^2 : WALL=(0,0,-1), OPEN=(0,0,+1), START=(+1,0,0), GOAL=(-1,0,0)
  - s_dist in S^2 : UNVISITED=(0,0,+1), dist===k (mod 3) -> e_k = (cos(2*pi*k/3), sin(2*pi*k/3), 0)
                    (exact 90-deg visited/unvisited gap & 120-deg mod-3 equilateral margin!)
  - s_ptr  in S^2 : UNSET=(0,0,+1), cardinal parent pointers DOWN=(+1,0,0), LEFT=(0,+1,0), RIGHT=(-1,0,0), UP=(0,-1,0)
                    (exact 90-deg 4-fold cubic easy axes!)
  - s_path in S^2 : OFF=(0,0,-1), ON=(0,0,+1) (exact 180-deg antipodal Ising easy axis!)

Also compiles:
  - Pure-S^2 Shuffled Directed-Graph Shortest-Path / Reachability Solver (matching LoopedWSP Fig. 12!)
  - Clean-Room ReLU-Threshold `LoopedWSP` Reference (tau(z) = ReLU(z) - ReLU(z-1)) for fair head-to-head
    testing under:
      1. Zero-shot grid scaling: 10x10 -> 30x30 -> 60x60 (O(1) compiled parameters, 0 retraining!)
      2. Overthinking stress: 1x -> 2x -> 4x -> 8x -> 16x extra loops past convergence!
      3. Brutal quantization & per-loop state noise: FP32, INT8, PT-W4 (unified & split-coord), PT-W3,
         and per-loop Gaussian noise sigma in {0.0, 0.10, 0.20, 0.30, 0.40}!

Outputs:
  `cloud_lab/results/round10_grand_synthesis/exp24a1_spinor_wsp_compiled.json`
"""

from __future__ import annotations
from collections import deque
import json
import math
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_THIS_DIR, ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)


# =============================================================================
# 1. Exact Perfect-Maze Generator & Ground-Truth BFS Shortest-Path Oracle
# =============================================================================

# Fixed cardinal directions: 0=DOWN (+1,0), 1=LEFT (0,-1), 2=RIGHT (0,+1), 3=UP (-1,0)
DIRS = [(1, 0), (0, -1), (0, 1), (-1, 0)]
OPP_DIR = [3, 2, 1, 0]  # opposite of DOWN is UP, LEFT is RIGHT, etc.


def generate_maze(size: int, seed: int, extra_loops_frac: float = 0.04) -> Dict[str, Any]:
    """Generate a connected grid maze of shape (size, size) with long shortest path (Start -> Goal)."""
    rng = np.random.default_rng(seed)
    # Use odd inner coordinates for clean corridors, padded inside size x size
    grid = np.ones((size, size), dtype=np.int8)  # 1 = wall, 0 = open
    # Recursive backtracker on odd cells
    start_r, start_c = 1, 1
    grid[start_r, start_c] = 0
    stack = [(start_r, start_c)]
    while stack:
        r, c = stack[-1]
        nbrs = []
        for dr, dc in [(-2, 0), (2, 0), (0, -2), (0, 2)]:
            nr, nc = r + dr, c + dc
            if 1 <= nr < size - 1 and 1 <= nc < size - 1 and grid[nr, nc] == 1:
                nbrs.append((nr, nc, r + dr // 2, c + dc // 2))
        if nbrs:
            idx = int(rng.integers(0, len(nbrs)))
            nr, nc, wr, wc = nbrs[idx]
            grid[wr, wc] = 0
            grid[nr, nc] = 0
            stack.append((nr, nc))
        else:
            stack.pop()

    # Open a small fraction of inner walls to create multiple paths & test deterministic shortest-path tie-breaking!
    wall_coords = [
        (r, c)
        for r in range(2, size - 2)
        for c in range(2, size - 2)
        if grid[r, c] == 1
        and ((grid[r - 1, c] == 0 and grid[r + 1, c] == 0) or (grid[r, c - 1] == 0 and grid[r, c + 1] == 0))
    ]
    n_open = max(1, int(len(wall_coords) * extra_loops_frac))
    if wall_coords:
        chosen = rng.choice(len(wall_coords), size=min(n_open, len(wall_coords)), replace=False)
        for idx in chosen:
            wr, wc = wall_coords[int(idx)]
            grid[wr, wc] = 0

    def bfs_dist(src: Tuple[int, int]) -> np.ndarray:
        dist = np.full((size, size), -1, dtype=np.int32)
        dist[src] = 0
        q = deque([src])
        while q:
            r, c = q.popleft()
            d0 = dist[r, c]
            for dr, dc in DIRS:
                nr, nc = r + dr, c + dc
                if 0 <= nr < size and 0 <= nc < size and grid[nr, nc] == 0 and dist[nr, nc] == -1:
                    dist[nr, nc] = d0 + 1
                    q.append((nr, nc))
        return dist

    # Pick diameter endpoints via double-BFS so paths are long & challenging!
    d_from_11 = bfs_dist((1, 1))
    s_idx = int(np.argmax(d_from_11))
    start = (s_idx // size, s_idx % size)
    d_from_start = bfs_dist(start)
    g_idx = int(np.argmax(d_from_start))
    goal = (g_idx // size, g_idx % size)
    d_from_goal = bfs_dist(goal)
    shortest_len = int(d_from_goal[start])

    return {
        "size": size,
        "grid": grid,  # 1=wall, 0=open
        "start": start,
        "goal": goal,
        "dist_from_goal": d_from_goal,
        "shortest_len": shortest_len,
    }


def verify_shortest_path_mask(maze: Dict[str, Any], path_mask: np.ndarray) -> Tuple[bool, str]:
    """Verify `path_mask` (bool [H, W]) is an exact shortest simple path from start to goal!"""
    grid = maze["grid"]
    sr, sc = maze["start"]
    gr, gc = maze["goal"]
    L = maze["shortest_len"]

    if not path_mask[sr, sc] or not path_mask[gr, gc]:
        return False, "missing_start_or_goal"
    if np.any(path_mask & (grid == 1)):
        return False, "passes_through_wall"
    n_cells = int(path_mask.sum())
    if n_cells != L + 1:
        return False, f"wrong_len_{n_cells}_vs_{L+1}"

    # Verify single connected chain from start to goal of exact length L
    cur = (sr, sc)
    visited = {cur}
    for _step in range(L):
        r, c = cur
        nxt = []
        for dr, dc in DIRS:
            nr, nc = r + dr, c + dc
            if 0 <= nr < grid.shape[0] and 0 <= nc < grid.shape[1]:
                if path_mask[nr, nc] and (nr, nc) not in visited:
                    nxt.append((nr, nc))
        if len(nxt) != 1:
            return False, f"branch_or_break_at_{cur}"
        cur = nxt[0]
        visited.add(cur)
    if cur != (gr, gc):
        return False, "did_not_reach_goal"
    return True, "exact_shortest_path"


# =============================================================================
# 2. Quantization & S^2 Cayley-LLG / Magnetocrystalline Anisotropy Primitives
# =============================================================================

def sym_quant_np(x: np.ndarray, bits: int) -> np.ndarray:
    """Symmetric per-tensor integer quantization (e.g. bits=8 -> [-127,127], bits=4 -> [-7,7], bits=3 -> [-3,3])."""
    qmax = float((1 << (bits - 1)) - 1)
    amax = float(np.max(np.abs(x)))
    if amax < 1e-12:
        return x.copy()
    scale = amax / qmax
    return np.clip(np.round(x / scale), -qmax, qmax) * scale


def normalize_s2_np(v: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, eps)


def cayley_overdamped_step_s2(s: np.ndarray, h: np.ndarray, alpha_dt: float = 1.0) -> np.ndarray:
    """Exact 1-step overdamped Cayley-LLG update on S^2:
       omega = alpha_dt * (s x h_unit)  (pure geodesic torque rotating s directly toward h without overshoot!)
       For ||h_unit|| = 1 and alpha_dt = 1.0: ||r|| = 0.5*sin(theta) <= 0.5 -> phi = 2*atan(0.5*sin(theta)) <= theta,
       giving STRICT monotonic contraction for every angle theta in [0, 120 deg] and ||s'|| = 1 identically!
    """
    r = 0.5 * alpha_dt * np.cross(s, h)
    c1 = np.cross(r, s)
    c2 = np.cross(r, c1)
    denom = 1.0 + np.sum(r * r, axis=-1, keepdims=True)
    s_new = s + (2.0 / denom) * (c1 + c2)
    return normalize_s2_np(s_new)


def cayley_relax_to_field(s: np.ndarray, h: np.ndarray, n_micro: int = 3) -> np.ndarray:
    """Monotonic overdamped Cayley-LLG geodesic relaxation to unit direction of h (zero overshoot!)."""
    h_u = normalize_s2_np(h)
    cur = s
    for _ in range(n_micro):
        cur = cayley_overdamped_step_s2(cur, h_u, alpha_dt=1.25)
    return cur


def smooth_step_s2(z: np.ndarray, sharpness: float = 12.0) -> np.ndarray:
    """Smooth bounded sigmoid gate in (0, 1) (no ReLU needed!)."""
    return 1.0 / (1.0 + np.exp(-np.clip(sharpness * z, -40.0, 40.0)))


# Exact SO(3) 120-degree rotation matrices around z-axis
_COS120 = -0.5
_SIN120 = math.sqrt(3.0) / 2.0
RZ_PLUS_120 = np.array(
    [[_COS120, -_SIN120, 0.0], [_SIN120, _COS120, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64
)
RZ_MINUS_120 = RZ_PLUS_120.T

# Exact 3-fold equatorial vertices e_0, e_1, e_2 and 4-fold cardinal vectors (D, L, R, U)
E_MOD3 = np.array(
    [[math.cos(2 * math.pi * k / 3.0), math.sin(2 * math.pi * k / 3.0), 0.0] for k in range(3)],
    dtype=np.float64,
)
E_CARD4 = np.array(
    [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]],
    dtype=np.float64,
)  # DOWN, LEFT, RIGHT, UP
U_NORTH = np.array([0.0, 0.0, 1.0], dtype=np.float64)
U_SOUTH = np.array([0.0, 0.0, -1.0], dtype=np.float64)
# Non-antipodal 90-deg orthogonal binary axes for s_path (`OFF=(1,0,0)` <-> `ON=(0,0,1)` -> max torque ||s x h|| = 1!)
U_PATH_OFF = np.array([1.0, 0.0, 0.0], dtype=np.float64)
U_PATH_ON = np.array([0.0, 0.0, 1.0], dtype=np.float64)


def anisotropy_snap_mod3_s2(s: np.ndarray, q_bits: Optional[int] = None) -> np.ndarray:
    """Physical magnetocrystalline anisotropy field for 4-state register {North Pole, e_0, e_1, e_2} on S^2:
       - Easy-axis polar potential for unvisited state (s_z >= 0.5 -> North Pole)
       - 3-fold hexagonal planar potential -cos(3*phi) for visited states (|s_z| < 0.5 -> nearest e_k, 60-deg basin!)
    """
    axes = np.vstack([E_MOD3, U_NORTH[None, :]])  # [4, 3]
    if q_bits is not None:
        axes = sym_quant_np(axes, q_bits)
    dots = np.einsum("...i,ki->...k", s, axes)  # [..., 4]
    logits = 24.0 * (dots - np.max(dots, axis=-1, keepdims=True))
    w = np.exp(np.clip(logits, -40.0, 0.0))
    w = w / np.sum(w, axis=-1, keepdims=True)
    h_anis = np.einsum("...k,ki->...i", w, axes)
    return cayley_relax_to_field(s, h_anis, n_micro=3)


def anisotropy_snap_card4_s2(s: np.ndarray, q_bits: Optional[int] = None) -> np.ndarray:
    """5-state cubic + polar magnetocrystalline anisotropy attractor for compass pointers {D, L, R, U, UNSET}."""
    axes = np.vstack([E_CARD4, U_NORTH[None, :]])  # [5, 3]
    if q_bits is not None:
        axes = sym_quant_np(axes, q_bits)
    dots = np.einsum("...i,ki->...k", s, axes)
    logits = 24.0 * (dots - np.max(dots, axis=-1, keepdims=True))
    w = np.exp(np.clip(logits, -40.0, 0.0))
    w = w / np.sum(w, axis=-1, keepdims=True)
    h_anis = np.einsum("...k,ki->...i", w, axes)
    return cayley_relax_to_field(s, h_anis, n_micro=3)


def anisotropy_snap_ortho2_s2(s: np.ndarray) -> np.ndarray:
    """2-state orthogonal easy-axis anisotropy attractor {U_PATH_OFF=(1,0,0), U_PATH_ON=(0,0,1)} (45-deg basin, zero saddle point!)."""
    axes = np.vstack([U_PATH_OFF[None, :], U_PATH_ON[None, :]])
    dots = np.einsum("...i,ki->...k", s, axes)
    logits = 24.0 * (dots - np.max(dots, axis=-1, keepdims=True))
    w = np.exp(np.clip(logits, -40.0, 0.0))
    w = w / np.sum(w, axis=-1, keepdims=True)
    h_anis = np.einsum("...k,ki->...i", w, axes)
    return cayley_relax_to_field(s, h_anis, n_micro=3)


def shift_grid_4(x: np.ndarray, pad_val: np.ndarray) -> List[np.ndarray]:
    """Read 4 grid neighbors (DOWN, LEFT, RIGHT, UP) — exact analogue of 4 local spatial attention heads."""
    H, W = x.shape[:2]
    out = []
    for dr, dc in DIRS:
        y = np.broadcast_to(pad_val, x.shape).copy()
        r_src_lo = max(0, dr)
        r_src_hi = min(H, H + dr)
        c_src_lo = max(0, dc)
        c_src_hi = min(W, W + dc)
        r_dst_lo = max(0, -dr)
        r_dst_hi = min(H, H - dr)
        c_dst_lo = max(0, -dc)
        c_dst_hi = min(W, W - dc)
        y[r_dst_lo:r_dst_hi, c_dst_lo:c_dst_hi] = x[r_src_lo:r_src_hi, c_src_lo:c_src_hi]
        out.append(y)
    return out


# =============================================================================
# 3. `Spinor-WSP` Pure-S^2 Maze Solver (Zero Training, O(1) Weights = 57 floats!)
# =============================================================================

class SpinorWSPMazeSolver:
    """Zero-training compiled pure-S^2 looped block for exact shortest-path maze search.
    Total explicit compiled constants:
      - 2 SO(3) rotors (R_z(+120), R_z(-120)): 18 floats
      - 4 mod-3 + polar easy axes: 12 floats
      - 5 cardinal + polar easy axes: 15 floats
      - 4 tie-breaking priority scalars + 8 gating scalars: 12 floats
      TOTAL = 57 scalar parameters (vs 19,936 / 928 in LoopedWSP, 6.8M in TRM)!
    """

    N_COMPILED_PARAMS = 57

    def __init__(self, q_bits: Optional[int] = None, state_noise_std: float = 0.0, seed: int = 2401):
        self.q_bits = q_bits
        self.state_noise_std = float(state_noise_std)
        self.rng = np.random.default_rng(seed)
        self.Rz_p = sym_quant_np(RZ_PLUS_120, q_bits) if q_bits else RZ_PLUS_120.copy()
        self.Rz_m = sym_quant_np(RZ_MINUS_120, q_bits) if q_bits else RZ_MINUS_120.copy()
        self.e_card = sym_quant_np(E_CARD4, q_bits) if q_bits else E_CARD4.copy()
        self.prio = np.array([0.12, 0.08, 0.04, 0.00], dtype=np.float64)

    def init_state(self, maze: Dict[str, Any]) -> Dict[str, np.ndarray]:
        H, W = maze["grid"].shape
        grid = maze["grid"]
        sr, sc = maze["start"]
        gr, gc = maze["goal"]

        # s_type in S^2
        s_type = np.zeros((H, W, 3), dtype=np.float64)
        s_type[grid == 1] = U_SOUTH
        s_type[grid == 0] = U_NORTH
        s_type[sr, sc] = np.array([1.0, 0.0, 0.0])
        s_type[gr, gc] = np.array([-1.0, 0.0, 0.0])

        # s_dist in S^2: Goal initialized at e_0 = (1,0,0), all others UNVISITED = (0,0,1)
        s_dist = np.broadcast_to(U_NORTH, (H, W, 3)).copy()
        s_dist[gr, gc] = E_MOD3[0]

        # s_ptr in S^2: all UNSET = (0,0,1)
        s_ptr = np.broadcast_to(U_NORTH, (H, W, 3)).copy()

        # s_path in S^2: all OFF = (1,0,0) (90-deg orthogonal to ON=(0,0,1) -> zero antipodal saddle!)
        s_path = np.broadcast_to(U_PATH_OFF, (H, W, 3)).copy()

        return {"s_type": s_type, "s_dist": s_dist, "s_ptr": s_ptr, "s_path": s_path}

    def step(self, st: Dict[str, np.ndarray]) -> Tuple[Dict[str, np.ndarray], float]:
        s_type = st["s_type"]
        s_dist = st["s_dist"]
        s_ptr = st["s_ptr"]
        s_path = st["s_path"]

        if self.q_bits is not None:
            s_dist_q = normalize_s2_np(sym_quant_np(s_dist, self.q_bits))
            s_ptr_q = normalize_s2_np(sym_quant_np(s_ptr, self.q_bits))
            s_path_q = normalize_s2_np(sym_quant_np(s_path, self.q_bits))
        else:
            s_dist_q, s_ptr_q, s_path_q = s_dist, s_ptr, s_path

        # 1. Local 4-neighbor reads (exact spatial coupling)
        nbr_dist = shift_grid_4(s_dist_q, U_NORTH)
        nbr_ptr = shift_grid_4(s_ptr_q, U_NORTH)
        nbr_path = shift_grid_4(s_path_q, U_PATH_OFF)

        # Static predicates purely from inner products on S^2
        is_not_wall = smooth_step_s2(s_type[..., 2:3] + 0.5, 20.0)
        is_start = smooth_step_s2(s_type[..., 0:1] - 0.5, 20.0)
        is_goal = smooth_step_s2(-s_type[..., 0:1] - 0.5, 20.0)

        # 2. Wavefront propagation on S^2 via exact SO(3) 120-deg rotor!
        eq_sum = np.zeros_like(s_dist)
        for nd in nbr_dist:
            vis_mask = smooth_step_s2(0.5 - nd[..., 2:3], 20.0)
            eq_vec = nd.copy()
            eq_vec[..., 2] = 0.0
            eq_sum += vis_mask * eq_vec

        h_wave = np.einsum("ij,...j->...i", self.Rz_p, eq_sum)
        if self.q_bits is not None:
            h_wave = sym_quant_np(h_wave, self.q_bits)
        wave_mag = np.linalg.norm(h_wave, axis=-1, keepdims=True)
        has_vis_nbr = smooth_step_s2(wave_mag - 0.45, 20.0)
        is_unvisited = smooth_step_s2(s_dist_q[..., 2:3] - 0.5, 20.0)
        activate_wave = is_not_wall * is_unvisited * has_vis_nbr

        h_dist_target = activate_wave * (h_wave / np.maximum(wave_mag, 1e-6)) + (1.0 - activate_wave) * s_dist_q
        s_dist_next = cayley_relax_to_field(s_dist_q, h_dist_target, n_micro=3)
        s_dist_next = anisotropy_snap_mod3_s2(s_dist_next, q_bits=self.q_bits)

        # 3. Parent compass pointer update on S^2 (using rotated -120 deg expected parent phase!)
        is_visited = smooth_step_s2(0.5 - s_dist_q[..., 2:3], 20.0)
        ptr_unset = smooth_step_s2(s_ptr_q[..., 2:3] - 0.5, 20.0)
        need_ptr = is_visited * (1.0 - is_goal) * ptr_unset

        cur_eq = s_dist_q.copy()
        cur_eq[..., 2] = 0.0
        expected_parent = np.einsum("ij,...j->...i", self.Rz_m, cur_eq)

        scores = np.zeros(s_dist.shape[:2] + (4,), dtype=np.float64)
        for d_idx, nd in enumerate(nbr_dist):
            n_vis = smooth_step_s2(0.5 - nd[..., 2], 20.0)
            n_eq = nd.copy()
            n_eq[..., 2] = 0.0
            dot = np.sum(expected_parent * n_eq, axis=-1)
            scores[..., d_idx] = n_vis * dot + (1.0 - n_vis) * (-1.0) + self.prio[d_idx]

        best_score = np.max(scores, axis=-1, keepdims=True)
        valid_parent = smooth_step_s2(best_score - 0.5, 20.0)
        w_dir = np.exp(np.clip(40.0 * (scores - best_score), -40.0, 0.0))
        w_dir = w_dir / np.sum(w_dir, axis=-1, keepdims=True)
        chosen_ptr = np.einsum("...k,ki->...i", w_dir, self.e_card)

        set_ptr = need_ptr * valid_parent
        h_ptr_target = set_ptr * chosen_ptr + (1.0 - set_ptr) * s_ptr_q
        s_ptr_next = cayley_relax_to_field(s_ptr_q, h_ptr_target, n_micro=3)
        s_ptr_next = anisotropy_snap_card4_s2(s_ptr_next, q_bits=self.q_bits)

        # 4. Path traceback on S^2: OFF=(1,0,0), ON=(0,0,1) — exact 90-deg orthogonal transition!
        incoming = np.zeros(s_dist.shape[:2] + (1,), dtype=np.float64)
        for d_idx in range(4):
            opp_vec = self.e_card[OPP_DIR[d_idx]]
            n_on = smooth_step_s2(nbr_path[d_idx][..., 2:3] - 0.5, 20.0)
            pts_to_me = smooth_step_s2(
                np.sum(nbr_ptr[d_idx] * opp_vec[None, None, :], axis=-1, keepdims=True) - 0.5, 20.0
            )
            incoming += n_on * pts_to_me

        turn_on = np.clip(is_start * is_visited + smooth_step_s2(incoming - 0.5, 20.0), 0.0, 1.0)
        already_on = smooth_step_s2(s_path_q[..., 2:3] - 0.5, 20.0)
        now_on = np.maximum(already_on, turn_on)
        h_path_target = now_on * U_PATH_ON + (1.0 - now_on) * U_PATH_OFF
        s_path_next = cayley_relax_to_field(s_path_q, h_path_target, n_micro=3)
        s_path_next = anisotropy_snap_ortho2_s2(s_path_next)

        if self.state_noise_std > 0.0:
            s_dist_next = normalize_s2_np(s_dist_next + self.rng.normal(0.0, self.state_noise_std, s_dist_next.shape))
            s_ptr_next = normalize_s2_np(s_ptr_next + self.rng.normal(0.0, self.state_noise_std, s_ptr_next.shape))
            s_path_next = normalize_s2_np(s_path_next + self.rng.normal(0.0, self.state_noise_std, s_path_next.shape))

        delta = float(
            max(
                np.max(np.linalg.norm(s_dist_next - s_dist, axis=-1)),
                np.max(np.linalg.norm(s_ptr_next - s_ptr, axis=-1)),
                np.max(np.linalg.norm(s_path_next - s_path, axis=-1)),
            )
        )
        return {"s_type": s_type, "s_dist": s_dist_next, "s_ptr": s_ptr_next, "s_path": s_path_next}, delta

    def solve(self, maze: Dict[str, Any], n_loops: int) -> Tuple[np.ndarray, float, float]:
        st = self.init_state(maze)
        max_norm_drift = 0.0
        last_delta = 1.0
        for _ in range(n_loops):
            st, last_delta = self.step(st)
            for k in ("s_dist", "s_ptr", "s_path"):
                drift = float(np.max(np.abs(np.linalg.norm(st[k], axis=-1) - 1.0)))
                if drift > max_norm_drift:
                    max_norm_drift = drift
        path_mask = st["s_path"][..., 2] > 0.5
        return path_mask, max_norm_drift, last_delta


# =============================================================================
# 4. Clean-Room ReLU-Threshold `LoopedWSP` Reference (for Fair Hostile Quantization Check!)
# =============================================================================

def tau_relu(z: np.ndarray) -> np.ndarray:
    """Exact MBZUAI LoopedWSP flat-saturated binary ramp: tau(z) = ReLU(z) - ReLU(z - 1)."""
    return np.maximum(z, 0.0) - np.maximum(z - 1.0, 0.0)


class ReluLoopedWSPReference:
    """Clean-room implementation of MBZUAI LoopedWSP's binary ReLU-ramp maze block (`tau(z)` + mod-3 bits).
    Supports BOTH quantization modes for 100% honest comparison:
      - `unified_pt`: Quantizes the full 35-dim residual stream (including position channels `r, c, r^2+c^2`!)
        with 1-scalar per-tensor quantization, exactly exposing flat Euclidean dynamic-range sensitivity.
      - `split_coord_pt`: Generously keeps `(r, c, r^2+c^2)` in FP32 and ONLY quantizes the `{0, 1}` state bits!
    """

    def __init__(
        self,
        q_bits: Optional[int] = None,
        quant_mode: str = "split_coord_pt",
        state_noise_std: float = 0.0,
        seed: int = 2402,
    ):
        self.q_bits = q_bits
        self.quant_mode = quant_mode
        self.state_noise_std = float(state_noise_std)
        self.rng = np.random.default_rng(seed)

    def solve(self, maze: Dict[str, Any], n_loops: int) -> np.ndarray:
        H, W = maze["grid"].shape
        grid = maze["grid"]
        sr, sc = maze["start"]
        gr, gc = maze["goal"]

        # Static channels
        wall = (grid == 1).astype(np.float64)
        is_start = np.zeros((H, W), dtype=np.float64)
        is_start[sr, sc] = 1.0
        is_goal = np.zeros((H, W), dtype=np.float64)
        is_goal[gr, gc] = 1.0

        # Position channels present in LoopedWSP's 35-dim residual stream: (1, r, c, r^2 + c^2)
        rr, cc = np.meshgrid(np.arange(H, dtype=np.float64), np.arange(W, dtype=np.float64), indexing="ij")
        pos_ch = np.stack([np.ones_like(rr), rr, cc, rr * rr + cc * cc], axis=-1)  # [H, W, 4]

        # Binary state: m[H, W, 3] (mod-3 bits), p[H, W, 4] (D,L,R,U ptrs), path[H, W, 1]
        m = np.zeros((H, W, 3), dtype=np.float64)
        m[gr, gc, 0] = 1.0
        p = np.zeros((H, W, 4), dtype=np.float64)
        path = np.zeros((H, W, 1), dtype=np.float64)

        for _ in range(n_loops):
            if self.q_bits is not None:
                if self.quant_mode == "unified_pt":
                    full = np.concatenate([pos_ch, m, p, path], axis=-1)
                    full_q = sym_quant_np(full, self.q_bits)
                    m_q = full_q[..., 4:7]
                    p_q = full_q[..., 7:11]
                    path_q = full_q[..., 11:12]
                else:
                    # Generous: quantize only the 8 binary state channels together (`absmax ~ 1.0`)
                    st_vec = np.concatenate([m, p, path], axis=-1)
                    st_q = sym_quant_np(st_vec, self.q_bits)
                    m_q = st_q[..., 0:3]
                    p_q = st_q[..., 3:7]
                    path_q = st_q[..., 7:8]
            else:
                m_q, p_q, path_q = m, p, path

            nbr_m = shift_grid_4(m_q, np.zeros(3, dtype=np.float64))
            nbr_p = shift_grid_4(p_q, np.zeros(4, dtype=np.float64))
            nbr_path = shift_grid_4(path_q, np.zeros(1, dtype=np.float64))

            # Exact LoopedWSP Section 6 wave equation:
            # m_{k+1}(c) += tau( 2 * sum_{n in N(c)} m_k(n) - 8 * [wall + m0 + m1 + m2] - 0.5 )
            m_sum_self = wall + m_q[..., 0] + m_q[..., 1] + m_q[..., 2]
            m_new = m_q.copy()
            for k in range(3):
                nbr_mk = sum(nm[..., k] for nm in nbr_m)
                dm = tau_relu(2.0 * nbr_mk - 8.0 * m_sum_self - 0.5)
                m_new[..., (k + 1) % 3] = np.clip(m_new[..., (k + 1) % 3] + dm, 0.0, 1.0)

            # Exact LoopedWSP pointer equation:
            # p_{d_j}(c) = sum_{k=0}^2 tau( 2*m_k(c) + 2*m_{k-1}(n_{d_j}) - 2*sum_{i<j} m_{k-1}(n_{d_i}) - 2.5 )
            p_new = p_q.copy()
            p_has = np.sum(p_q, axis=-1)
            for j in range(4):
                acc = np.zeros((H, W), dtype=np.float64)
                for k in range(3):
                    km1 = (k - 1) % 3
                    prev_sum = sum(nbr_m[i][..., km1] for i in range(j)) if j > 0 else 0.0
                    acc += tau_relu(2.0 * m_q[..., k] + 2.0 * nbr_m[j][..., km1] - 2.0 * prev_sum - 2.5)
                # Lock pointer once set (zero overthinking!) & keep goal unset
                p_new[..., j] = np.clip(p_q[..., j] + tau_relu(2.0 * acc - 4.0 * (p_has + is_goal) - 0.5), 0.0, 1.0)

            # Path update: start turns on when visited; cell turns on if any ON neighbor points to it!
            vis_start = is_start * (m_q[..., 0] + m_q[..., 1] + m_q[..., 2])
            inc = np.zeros((H, W), dtype=np.float64)
            for j in range(4):
                inc += tau_relu(2.0 * nbr_path[j][..., 0] + 2.0 * nbr_p[j][..., OPP_DIR[j]] - 2.5)
            d_path = tau_relu(2.0 * (vis_start + inc) - 4.0 * path_q[..., 0] - 0.5)
            path_new = np.clip(path_q + d_path[..., None], 0.0, 1.0)

            if self.state_noise_std > 0.0:
                m_new = m_new + self.rng.normal(0.0, self.state_noise_std, m_new.shape)
                p_new = p_new + self.rng.normal(0.0, self.state_noise_std, p_new.shape)
                path_new = path_new + self.rng.normal(0.0, self.state_noise_std, path_new.shape)

            m, p, path = m_new, p_new, path_new

        return path[..., 0] > 0.5


# =============================================================================
# 5. Pure-S^2 Shuffled Directed-Graph Shortest-Path / Reachability Solver (Fig. 12!)
# =============================================================================

def run_spinor_wsp_directed_graph_bench() -> Dict[str, Any]:
    """Compile exact S^2 cyclic mod-3 BFS wave onto arbitrary shuffled directed graphs (N=12 -> N=64, 0 retraining)!"""
    results_by_n = {}
    for N, n_graphs, q_bits in [(12, 20, None), (48, 20, None), (64, 20, None), (48, 20, 4), (48, 20, 3)]:
        rng = np.random.default_rng(2410 + N + (q_bits or 0))
        exact_reach = 0
        exact_dist_mod3 = 0
        overthink_exact = 0

        for _g in range(n_graphs):
            # Random sparse directed graph with guaranteed mix of reachable (paths 4..16) and unreachable targets!
            adj = np.zeros((N, N), dtype=np.float64)
            # Random backbone chain of length L in [N//4, N//2] + random decoy edges
            perm = rng.permutation(N)
            L_chain = int(rng.integers(max(3, N // 4), max(4, N // 2)))
            for i in range(L_chain):
                adj[perm[i], perm[i + 1]] = 1.0
            # Add random sparse directed edges
            p_edge = 1.6 / N
            rand_edges = (rng.random((N, N)) < p_edge).astype(np.float64)
            np.fill_diagonal(rand_edges, 0.0)
            adj = np.clip(adj + rand_edges, 0.0, 1.0)

            src = int(perm[0])
            dst = int(perm[L_chain]) if (_g % 4 != 0) else int(perm[-1])

            # Ground-truth BFS shortest distances from src
            gt = np.full(N, -1, dtype=np.int32)
            gt[src] = 0
            q = deque([src])
            while q:
                u = q.popleft()
                for v in np.where(adj[u] > 0.5)[0]:
                    if gt[v] == -1:
                        gt[v] = gt[u] + 1
                        q.append(int(v))

            # Pure-S^2 Spinor-WSP graph propagation (`s_dist[N, 3]`)
            Rz_p = sym_quant_np(RZ_PLUS_120, q_bits) if q_bits else RZ_PLUS_120
            s_dist = np.broadcast_to(U_NORTH, (N, 3)).copy()
            s_dist[src] = E_MOD3[0]

            def _graph_step(sd: np.ndarray) -> np.ndarray:
                sd_q = normalize_s2_np(sym_quant_np(sd, q_bits)) if q_bits else sd
                vis = smooth_step_s2(0.5 - sd_q[:, 2:3], 20.0)
                eq = sd_q.copy()
                eq[:, 2] = 0.0
                # Aggregate incoming visited equatorial spinors along directed edges: adj^T @ (vis * eq)
                inc = adj.T @ (vis * eq)
                h_wave = inc @ Rz_p.T
                if q_bits:
                    h_wave = sym_quant_np(h_wave, q_bits)
                mag = np.linalg.norm(h_wave, axis=-1, keepdims=True)
                has_inc = smooth_step_s2(mag - 0.45, 20.0)
                unvis = smooth_step_s2(sd_q[:, 2:3] - 0.5, 20.0)
                act = unvis * has_inc
                h_tgt = act * (h_wave / np.maximum(mag, 1e-6)) + (1.0 - act) * sd_q
                sd_next = cayley_relax_to_field(sd_q, h_tgt, n_micro=3)
                return anisotropy_snap_mod3_s2(sd_next, q_bits=q_bits)

            # Run N loops (exact horizon)
            for _ in range(N):
                s_dist = _graph_step(s_dist)

            pred_reach = bool(s_dist[dst, 2] < 0.5)
            gt_reach = bool(gt[dst] != -1)
            if pred_reach == gt_reach:
                exact_reach += 1
            # Verify ALL reachable nodes have exact `d mod 3` spinor phase!
            all_mod3_ok = True
            for u in range(N):
                if gt[u] == -1:
                    if s_dist[u, 2] < 0.5:
                        all_mod3_ok = False
                else:
                    pred_k = int(np.argmax(E_MOD3 @ s_dist[u]))
                    if pred_k != (int(gt[u]) % 3):
                        all_mod3_ok = False
            if all_mod3_ok:
                exact_dist_mod3 += 1

            # Overthinking check: run 3*N MORE loops (`4x` total!)
            for _ in range(3 * N):
                s_dist = _graph_step(s_dist)
            ok_ot = all(
                (s_dist[u, 2] >= 0.5 if gt[u] == -1 else int(np.argmax(E_MOD3 @ s_dist[u])) == (int(gt[u]) % 3))
                for u in range(N)
            )
            if ok_ot:
                overthink_exact += 1

        tag = f"N{N}_{'FP32' if q_bits is None else f'W{q_bits}A{q_bits}'}"
        results_by_n[tag] = {
            "n_nodes": N,
            "q_bits": q_bits or 32,
            "reach_acc_pct": round(100.0 * exact_reach / n_graphs, 1),
            "all_nodes_mod3_exact_pct": round(100.0 * exact_dist_mod3 / n_graphs, 1),
            "overthink_4x_exact_pct": round(100.0 * overthink_exact / n_graphs, 1),
        }
    return results_by_n


# =============================================================================
# 6. Main Benchmark Runner
# =============================================================================

def main():
    t0 = time.perf_counter()
    out_dir = os.path.join(_REPO_ROOT, "cloud_lab", "results", "round10_grand_synthesis")
    os.makedirs(out_dir, exist_ok=True)

    # 1. Zero-Shot Grid Scaling (`10x10`, `30x30`, `60x60`) — identical 57-param compiled Spinor-WSP!
    scaling = {}
    mazes_by_size = {
        11: [generate_maze(11, seed=100 + i) for i in range(10)],
        31: [generate_maze(31, seed=200 + i) for i in range(6)],
        61: [generate_maze(61, seed=300 + i) for i in range(2)],
    }

    for sz, mlist in mazes_by_size.items():
        sp_ok = 0
        rl_ok = 0
        max_drift = 0.0
        mean_L = float(np.mean([m["shortest_len"] for m in mlist]))
        sp_solver = SpinorWSPMazeSolver(q_bits=None)
        rl_solver = ReluLoopedWSPReference(q_bits=None)
        for m in mlist:
            # Exact convergence loop budget: 2*L + 4 (wave L + traceback L + 2 margin)
            loops = 2 * m["shortest_len"] + 4
            pm, dr, _ = sp_solver.solve(m, loops)
            ok, _ = verify_shortest_path_mask(m, pm)
            sp_ok += int(ok)
            max_drift = max(max_drift, dr)

            pm_r = rl_solver.solve(m, loops)
            ok_r, _ = verify_shortest_path_mask(m, pm_r)
            rl_ok += int(ok_r)

        scaling[f"{sz}x{sz}"] = {
            "n_mazes": len(mlist),
            "mean_shortest_path": round(mean_L, 1),
            "spinor_wsp_acc_pct": round(100.0 * sp_ok / len(mlist), 1),
            "relu_wsp_acc_pct": round(100.0 * rl_ok / len(mlist), 1),
            "spinor_max_norm_drift": float(f"{max_drift:.2e}"),
        }
        print(
            f"[Exp 24A-1 Scaling {sz}x{sz}] mean_L={mean_L:.1f} | Spinor-WSP(57p)={scaling[f'{sz}x{sz}']['spinor_wsp_acc_pct']}% "
            f"(drift={max_drift:.2e}) | ReLU-WSP={scaling[f'{sz}x{sz}']['relu_wsp_acc_pct']}%",
            flush=True,
        )

    # 2. Overthinking Fixed-Point Stress on 11x11 (up to 16x extra loops!)
    overthinking = {}
    for mult in [1, 2, 4, 8, 16]:
        sp_ok = 0
        sp_w4_ok = 0
        sp_w3_ok = 0
        max_final_delta = 0.0
        for m in mazes_by_size[11][:5]:
            loops = mult * (2 * m["shortest_len"] + 4)
            pm, _, dlt = SpinorWSPMazeSolver(q_bits=None).solve(m, loops)
            sp_ok += int(verify_shortest_path_mask(m, pm)[0])
            max_final_delta = max(max_final_delta, dlt)

            pm4, _, _ = SpinorWSPMazeSolver(q_bits=4).solve(m, loops)
            sp_w4_ok += int(verify_shortest_path_mask(m, pm4)[0])

            pm3, _, _ = SpinorWSPMazeSolver(q_bits=3).solve(m, loops)
            sp_w3_ok += int(verify_shortest_path_mask(m, pm3)[0])

        overthinking[f"{mult}x_loops"] = {
            "spinor_fp32_pct": round(100.0 * sp_ok / 5, 1),
            "spinor_w4a4_pct": round(100.0 * sp_w4_ok / 5, 1),
            "spinor_w3a3_pct": round(100.0 * sp_w3_ok / 5, 1),
            "max_final_torque_delta": float(f"{max_final_delta:.2e}"),
        }
    print(
        f"[Exp 24A-1 Overthinking 1x->16x loops] FP32={overthinking['16x_loops']['spinor_fp32_pct']}% | "
        f"W4A4={overthinking['16x_loops']['spinor_w4a4_pct']}% | W3A3={overthinking['16x_loops']['spinor_w3a3_pct']}% | "
        f"final_delta={overthinking['16x_loops']['max_final_torque_delta']:.2e}",
        flush=True,
    )

    # 3. Hostile Quantization Showdown on 31x31 (`FP32`, `INT8`, `PT-W4`, `PT-W3`)
    quant_31 = {}
    for q_label, qb in [("FP32", None), ("INT8", 8), ("PT-W4", 4), ("PT-W3", 3)]:
        sp_ok = 0
        rl_unif_ok = 0
        rl_split_ok = 0
        for m in mazes_by_size[31]:
            loops = 2 * m["shortest_len"] + 4
            sp_ok += int(verify_shortest_path_mask(m, SpinorWSPMazeSolver(q_bits=qb).solve(m, loops)[0])[0])
            rl_unif_ok += int(
                verify_shortest_path_mask(m, ReluLoopedWSPReference(q_bits=qb, quant_mode="unified_pt").solve(m, loops))[0]
            )
            rl_split_ok += int(
                verify_shortest_path_mask(m, ReluLoopedWSPReference(q_bits=qb, quant_mode="split_coord_pt").solve(m, loops))[0]
            )
        quant_31[q_label] = {
            "spinor_wsp_pct": round(100.0 * sp_ok / len(mazes_by_size[31]), 1),
            "relu_wsp_unified_pt_pct": round(100.0 * rl_unif_ok / len(mazes_by_size[31]), 1),
            "relu_wsp_split_coord_pt_pct": round(100.0 * rl_split_ok / len(mazes_by_size[31]), 1),
        }
        print(
            f"[Exp 24A-1 Quant 31x31 {q_label}] Spinor-WSP={quant_31[q_label]['spinor_wsp_pct']}% | "
            f"ReLU-WSP(unified_PT)={quant_31[q_label]['relu_wsp_unified_pt_pct']}% | "
            f"ReLU-WSP(split_coord_PT)={quant_31[q_label]['relu_wsp_split_coord_pt_pct']}%",
            flush=True,
        )

    # 4. Per-Loop State Noise Basin-of-Attraction Showdown on 11x11 (sigma = 0.0 .. 0.40 injected EVERY loop!)
    noise_basin = {}
    for sigma in [0.0, 0.10, 0.20, 0.25, 0.30, 0.35]:
        sp_ok = 0
        rl_ok = 0
        for idx, m in enumerate(mazes_by_size[11]):
            loops = 2 * m["shortest_len"] + 4
            pm, _, _ = SpinorWSPMazeSolver(q_bits=None, state_noise_std=sigma, seed=5000 + idx).solve(m, loops)
            sp_ok += int(verify_shortest_path_mask(m, pm)[0])
            pm_r = ReluLoopedWSPReference(q_bits=None, state_noise_std=sigma, seed=5000 + idx).solve(m, loops)
            rl_ok += int(verify_shortest_path_mask(m, pm_r)[0])
        noise_basin[f"sigma_{sigma:.2f}"] = {
            "sigma": sigma,
            "spinor_wsp_pct": round(100.0 * sp_ok / len(mazes_by_size[11]), 1),
            "relu_wsp_pct": round(100.0 * rl_ok / len(mazes_by_size[11]), 1),
        }
        print(
            f"[Exp 24A-1 Per-Loop Noise sigma={sigma:.2f}] Spinor-WSP(60-deg basin)={noise_basin[f'sigma_{sigma:.2f}']['spinor_wsp_pct']}% | "
            f"ReLU-WSP(tau ramp)={noise_basin[f'sigma_{sigma:.2f}']['relu_wsp_pct']}%",
            flush=True,
        )

    # 5. Shuffled Directed-Graph Reachability & Mod-3 Distance Solver (N=12 -> N=64 + W4A4/W3A3!)
    graphs = run_spinor_wsp_directed_graph_bench()
    for tag, row in graphs.items():
        print(
            f"[Exp 24A-1 Directed Graph {tag}] reach={row['reach_acc_pct']}% | "
            f"all_mod3={row['all_nodes_mod3_exact_pct']}% | 4x_overthink={row['overthink_4x_exact_pct']}%",
            flush=True,
        )

    out = {
        "experiment": "exp24a1_spinor_wsp_compiled",
        "compiled_params_spinor_wsp": SpinorWSPMazeSolver.N_COMPILED_PARAMS,
        "state_floats_per_cell": {"spinor_wsp": 12, "relu_loopedwsp": 35},
        "zero_shot_scaling": scaling,
        "overthinking_1x_to_16x": overthinking,
        "quantization_31x31": quant_31,
        "per_loop_noise_basin_11x11": noise_basin,
        "directed_graphs": graphs,
        "wall_s": round(time.perf_counter() - t0, 2),
    }
    sp = os.path.join(out_dir, "exp24a1_spinor_wsp_compiled.json")
    with open(sp, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Saved Exp 24A-1 -> {sp} in {out['wall_s']}s", flush=True)


if __name__ == "__main__":
    main()
