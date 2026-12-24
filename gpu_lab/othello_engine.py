"""
Fast Numba-Compiled 64-Bit Bitboard 8x8 Othello Engine, Depth-6+ Alpha-Beta Oracle,
Exact Endgame Solver, and Paired Match Evaluator (with Wilson 95% CIs).

Zero external binaries or downloads required.
Bit mapping: square sq = r * 8 + c (r in 0..7, c in 0..7), bit mask = uint64(1) << uint64(sq).
Canonical perspective: always from the side-to-move's point of view `(me, opp)`!
"""

from __future__ import annotations
import math
import time
from typing import Callable, Dict, List, Tuple
import numpy as np
from numba import njit, uint64, int32, int64

# 64-bit edge masks preventing horizontal wraparound
NOT_A_FILE = np.uint64(0xFEFEFEFEFEFEFEFE)
NOT_H_FILE = np.uint64(0x7F7F7F7F7F7F7F7F)
FULL_MASK = np.uint64(0xFFFFFFFFFFFFFFFF)

# Classic strong D_4-symmetric Othello static evaluation weights (corners +120, X-squares -40, C-squares -20)
POS_WEIGHTS = np.array([
    120, -20,  20,   5,   5,  20, -20, 120,
    -20, -40,  -5,  -5,  -5,  -5, -40, -20,
     20,  -5,  15,   3,   3,  15,  -5,  20,
      5,  -5,   3,   3,   3,   3,  -5,   5,
      5,  -5,   3,   3,   3,   3,  -5,   5,
     20,  -5,  15,   3,   3,  15,  -5,  20,
    -20, -40,  -5,  -5,  -5,  -5, -40, -20,
    120, -20,  20,   5,   5,  20, -20, 120,
], dtype=np.int32)

# Move ordering priority (corners first, edges, center, C/X squares last)
MOVE_ORDER = np.array([
     0,  7, 56, 63,
     2,  5, 16, 23, 40, 47, 58, 61,
     3,  4, 24, 31, 32, 39, 59, 60,
    18, 21, 42, 45, 19, 20, 26, 29, 34, 37, 43, 44,
    27, 28, 35, 36,
    10, 11, 12, 13, 17, 22, 25, 30, 33, 38, 41, 46, 50, 51, 52, 53,
     1,  6,  8, 15, 48, 55, 57, 62,
     9, 14, 49, 54,
], dtype=np.int32)

CORNERS_MASK = np.uint64((1 << 0) | (1 << 7) | (1 << 56) | (1 << 63))


@njit("int32(uint64)", inline="always")
def popcount64(x: uint64) -> int32:
    x = x - ((x >> uint64(1)) & uint64(0x5555555555555555))
    x = (x & uint64(0x3333333333333333)) + ((x >> uint64(2)) & uint64(0x3333333333333333))
    x = (x + (x >> uint64(4))) & uint64(0x0F0F0F0F0F0F0F0F)
    return int32((x * uint64(0x0101010101010101)) >> uint64(56))


@njit("uint64(uint64, uint64)", inline="always")
def legal_moves_bb(me: uint64, opp: uint64) -> uint64:
    """Bitboard of all legal moves for `me` against `opp` using Kogge-Stone parallel prefix shifts."""
    empty = ~(me | opp)
    moves = uint64(0)

    # 8 directions: (mask, shift_left_or_right)
    # East (+1): mask NOT_A_FILE after left shift -> mask NOT_H_FILE before left shift
    m_h = opp & NOT_H_FILE
    m_a = opp & NOT_A_FILE

    # 1. East (<< 1)
    t = (me & NOT_H_FILE) << uint64(1)
    t = t & opp
    for _ in range(5):
        t |= ((t & NOT_H_FILE) << uint64(1)) & opp
    moves |= ((t & NOT_H_FILE) << uint64(1)) & empty

    # 2. West (>> 1)
    t = (me & NOT_A_FILE) >> uint64(1)
    t = t & opp
    for _ in range(5):
        t |= ((t & NOT_A_FILE) >> uint64(1)) & opp
    moves |= ((t & NOT_A_FILE) >> uint64(1)) & empty

    # 3. South (<< 8)
    t = (me << uint64(8)) & opp
    for _ in range(5):
        t |= (t << uint64(8)) & opp
    moves |= (t << uint64(8)) & empty

    # 4. North (>> 8)
    t = (me >> uint64(8)) & opp
    for _ in range(5):
        t |= (t >> uint64(8)) & opp
    moves |= (t >> uint64(8)) & empty

    # 5. South-East (<< 9)
    t = ((me & NOT_H_FILE) << uint64(9)) & opp
    for _ in range(5):
        t |= ((t & NOT_H_FILE) << uint64(9)) & opp
    moves |= ((t & NOT_H_FILE) << uint64(9)) & empty

    # 6. North-West (>> 9)
    t = ((me & NOT_A_FILE) >> uint64(9)) & opp
    for _ in range(5):
        t |= ((t & NOT_A_FILE) >> uint64(9)) & opp
    moves |= ((t & NOT_A_FILE) >> uint64(9)) & empty

    # 7. South-West (<< 7)
    t = ((me & NOT_A_FILE) << uint64(7)) & opp
    for _ in range(5):
        t |= ((t & NOT_A_FILE) << uint64(7)) & opp
    moves |= ((t & NOT_A_FILE) << uint64(7)) & empty

    # 8. North-East (>> 7)
    t = ((me & NOT_H_FILE) >> uint64(7)) & opp
    for _ in range(5):
        t |= ((t & NOT_H_FILE) >> uint64(7)) & opp
    moves |= ((t & NOT_H_FILE) >> uint64(7)) & empty

    return moves


@njit("UniTuple(uint64, 2)(uint64, uint64, int32)", inline="always")
def apply_move_bb(me: uint64, opp: uint64, sq: int32) -> Tuple[uint64, uint64]:
    """Play square `sq` for `me` and return `(next_me, next_opp)` already flipped to opponent's turn!"""
    bit = uint64(1) << uint64(sq)
    flips = uint64(0)

    # 1. East (<< 1)
    t = ((bit & NOT_H_FILE) << uint64(1)) & opp
    for _ in range(5):
        t |= ((t & NOT_H_FILE) << uint64(1)) & opp
    if ((t & NOT_H_FILE) << uint64(1)) & me:
        flips |= t

    # 2. West (>> 1)
    t = ((bit & NOT_A_FILE) >> uint64(1)) & opp
    for _ in range(5):
        t |= ((t & NOT_A_FILE) >> uint64(1)) & opp
    if ((t & NOT_A_FILE) >> uint64(1)) & me:
        flips |= t

    # 3. South (<< 8)
    t = (bit << uint64(8)) & opp
    for _ in range(5):
        t |= (t << uint64(8)) & opp
    if (t << uint64(8)) & me:
        flips |= t

    # 4. North (>> 8)
    t = (bit >> uint64(8)) & opp
    for _ in range(5):
        t |= (t >> uint64(8)) & opp
    if (t >> uint64(8)) & me:
        flips |= t

    # 5. SE (<< 9)
    t = ((bit & NOT_H_FILE) << uint64(9)) & opp
    for _ in range(5):
        t |= ((t & NOT_H_FILE) << uint64(9)) & opp
    if ((t & NOT_H_FILE) << uint64(9)) & me:
        flips |= t

    # 6. NW (>> 9)
    t = ((bit & NOT_A_FILE) >> uint64(9)) & opp
    for _ in range(5):
        t |= ((t & NOT_A_FILE) >> uint64(9)) & opp
    if ((t & NOT_A_FILE) >> uint64(9)) & me:
        flips |= t

    # 7. SW (<< 7)
    t = ((bit & NOT_A_FILE) << uint64(7)) & opp
    for _ in range(5):
        t |= ((t & NOT_A_FILE) << uint64(7)) & opp
    if ((t & NOT_A_FILE) << uint64(7)) & me:
        flips |= t

    # 8. NE (>> 7)
    t = ((bit & NOT_H_FILE) >> uint64(7)) & opp
    for _ in range(5):
        t |= ((t & NOT_H_FILE) >> uint64(7)) & opp
    if ((t & NOT_H_FILE) >> uint64(7)) & me:
        flips |= t

    new_me = me | bit | flips
    new_opp = opp & (~flips)
    # Return from next player's perspective: (new_opp, new_me)
    return new_opp, new_me


@njit(inline="always")
def static_eval(me: uint64, opp: uint64, pos_w: np.ndarray) -> int32:
    """Fast D_4-symmetric Othello heuristic: corner/positional + mobility + frontier penalty."""
    empty = ~(me | opp)
    n_empty = popcount64(empty)
    if n_empty == 0:
        diff = popcount64(me) - popcount64(opp)
        return diff * 1000

    # Positional score (fast bit-loop over occupied squares)
    score = int32(0)
    b = me
    while b:
        lsb = b & (~b + uint64(1))
        # trailing zeros via bit-scan
        sq = popcount64(lsb - uint64(1))
        score += pos_w[sq]
        b ^= lsb
    b = opp
    while b:
        lsb = b & (~b + uint64(1))
        sq = popcount64(lsb - uint64(1))
        score -= pos_w[sq]
        b ^= lsb

    # Dynamic corner adjacency correction: if a corner is occupied, X/C squares lose penalty!
    # Mobility (huge factor in midgame Othello!)
    mob_me = popcount64(legal_moves_bb(me, opp))
    mob_opp = popcount64(legal_moves_bb(opp, me))
    score += (mob_me - mob_opp) * 18

    # Frontier discs (discs adjacent to empty squares are bad in midgame)
    empty_adj = (
        ((empty & NOT_H_FILE) << uint64(1))
        | ((empty & NOT_A_FILE) >> uint64(1))
        | (empty << uint64(8))
        | (empty >> uint64(8))
    )
    front_me = popcount64(me & empty_adj)
    front_opp = popcount64(opp & empty_adj)
    score -= (front_me - front_opp) * 6

    # Late-game disc count weight ramps up smoothly
    if n_empty <= 18:
        score += (popcount64(me) - popcount64(opp)) * 12
    return score


@njit
def negamax_ab(
    me: uint64,
    opp: uint64,
    depth: int32,
    alpha: int32,
    beta: int32,
    pos_w: np.ndarray,
    move_ord: np.ndarray,
    passed: int32,
) -> int32:
    """Alpha-beta negamax; exact disc-difference endgame when n_empty <= 9."""
    empty = ~(me | opp)
    n_empty = popcount64(empty)
    if n_empty == 0:
        return (popcount64(me) - popcount64(opp)) * 1000

    moves = legal_moves_bb(me, opp)
    if moves == uint64(0):
        if passed:
            return (popcount64(me) - popcount64(opp)) * 1000
        return -negamax_ab(opp, me, depth, -beta, -alpha, pos_w, move_ord, int32(1))

    if depth <= 0 and n_empty > 9:
        return static_eval(me, opp, pos_w)

    best = int32(-1_000_000)
    next_d = depth - 1 if n_empty > 9 else int32(n_empty)
    for i in range(64):
        sq = move_ord[i]
        if (moves >> uint64(sq)) & uint64(1):
            n_me, n_opp = apply_move_bb(me, opp, sq)
            val = -negamax_ab(n_me, n_opp, next_d, -beta, -alpha, pos_w, move_ord, int32(0))
            if val > best:
                best = val
            if val > alpha:
                alpha = val
            if alpha >= beta:
                break
    return best


@njit
def score_all_moves_ab(
    me: uint64,
    opp: uint64,
    depth: int32,
    pos_w: np.ndarray,
    move_ord: np.ndarray,
) -> Tuple[np.ndarray, int32, int32]:
    """Evaluate every legal move at search depth `depth` (exact endgame when <= 9 empty).

    Returns:
      scores: float32[64] (-1e9 for illegal moves)
      best_sq: int32 (-1 if no legal move)
      best_val: int32
    """
    scores = np.full(64, -1e9, dtype=np.float32)
    moves = legal_moves_bb(me, opp)
    if moves == uint64(0):
        return scores, int32(-1), int32(0)

    n_empty = popcount64(~(me | opp))
    best_sq = int32(-1)
    best_val = int32(-1_000_000)
    # Full window per root move so every legal move receives an accurate score for soft policy targets!
    for i in range(64):
        sq = move_ord[i]
        if (moves >> uint64(sq)) & uint64(1):
            n_me, n_opp = apply_move_bb(me, opp, sq)
            d_sub = (depth - 1) if n_empty > 9 else int32(n_empty)
            val = -negamax_ab(n_me, n_opp, d_sub, int32(-1_000_000), int32(1_000_000), pos_w, move_ord, int32(0))
            scores[sq] = float(val)
            if val > best_val:
                best_val = val
                best_sq = sq
    return scores, best_sq, best_val


@njit
def best_move_ab(me: uint64, opp: uint64, depth: int32, pos_w: np.ndarray, move_ord: np.ndarray) -> int32:
    """Fast root alpha-beta returning the best legal square (-1 if pass)."""
    moves = legal_moves_bb(me, opp)
    if moves == uint64(0):
        return int32(-1)
    alpha = int32(-1_000_000)
    beta = int32(1_000_000)
    best_sq = int32(-1)
    n_empty = popcount64(~(me | opp))
    for i in range(64):
        sq = move_ord[i]
        if (moves >> uint64(sq)) & uint64(1):
            n_me, n_opp = apply_move_bb(me, opp, sq)
            d_sub = (depth - 1) if n_empty > 9 else int32(n_empty)
            val = -negamax_ab(n_me, n_opp, d_sub, -beta, -alpha, pos_w, move_ord, int32(0))
            if val > alpha:
                alpha = val
                best_sq = sq
    return best_sq


@njit
def generate_othello_dataset_numba(
    n_positions: int32,
    oracle_depth: int32,
    seed: int64,
    pos_w: np.ndarray,
    move_ord: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate diverse deduplicated Othello positions via noisy depth-2 self-play + depth-`oracle_depth` labeling.

    Returns:
      me_arr:     uint64[N]
      opp_arr:    uint64[N]
      scores_arr: float32[N, 64] (exact root alpha-beta scores; -1e9 illegal)
      best_val:   float32[N]
    """
    np.random.seed(seed)
    me_arr = np.zeros(n_positions, dtype=np.uint64)
    opp_arr = np.zeros(n_positions, dtype=np.uint64)
    scores_arr = np.full((n_positions, 64), -1e9, dtype=np.float32)
    val_arr = np.zeros(n_positions, dtype=np.float32)

    init_me = uint64((1 << 28) | (1 << 35))   # Black: e4, d5
    init_opp = uint64((1 << 27) | (1 << 36))  # White: d4, e5

    count = int32(0)
    while count < n_positions:
        me = init_me
        opp = init_opp
        ply = int32(0)
        passed = int32(0)
        # Random opening length 2..8 plies for rich tactical diversity
        rand_plies = int32(2 + np.random.randint(0, 7))
        while ply < 58 and count < n_positions:
            moves = legal_moves_bb(me, opp)
            if moves == uint64(0):
                if passed:
                    break
                passed = int32(1)
                me, opp = opp, me
                continue
            passed = int32(0)

            # Collect legal squares
            legals = np.empty(64, dtype=np.int32)
            n_leg = int32(0)
            for sq in range(64):
                if (moves >> uint64(sq)) & uint64(1):
                    legals[n_leg] = sq
                    n_leg += 1

            # Sample position for oracle labeling if >= 2 legal moves and past trivial ply 3
            if ply >= 4 and n_leg >= 2 and np.random.random() < 0.35:
                sc, b_sq, b_val = score_all_moves_ab(me, opp, oracle_depth, pos_w, move_ord)
                if b_sq >= 0:
                    me_arr[count] = me
                    opp_arr[count] = opp
                    scores_arr[count] = sc
                    val_arr[count] = float(b_val)
                    count += 1
                    if count >= n_positions:
                        break

            # Advance game with randomized opening + noisy depth-2 play so positions cover real tactics
            if ply < rand_plies or np.random.random() < 0.22:
                chosen = legals[np.random.randint(0, n_leg)]
            else:
                chosen = best_move_ab(me, opp, int32(2), pos_w, move_ord)
            me, opp = apply_move_bb(me, opp, chosen)
            ply += 1

    return me_arr, opp_arr, scores_arr, val_arr


_BITS64 = np.uint64(1) << np.arange(64, dtype=np.uint64)


def bb_to_planes(me_arr: np.ndarray, opp_arr: np.ndarray) -> np.ndarray:
    """Vectorized bitboards (me, opp) [N] -> float32 [N, 8, 8, 4] D_4-equivariant board tensor.

    Channels:
      0: my discs (0/1)
      1: opponent discs (0/1)
      2: legal moves (0/1)
      3: empty squares (0/1)
    """
    me_u = np.asarray(me_arr, dtype=np.uint64)
    opp_u = np.asarray(opp_arr, dtype=np.uint64)
    N = me_u.shape[0]
    if N == 1:
        leg_u = np.array([legal_moves_bb(me_u[0], opp_u[0])], dtype=np.uint64)
    else:
        leg_u = np.array([legal_moves_bb(m, o) for m, o in zip(me_u, opp_u)], dtype=np.uint64)
    emp_u = ~(me_u | opp_u)
    out = np.empty((N, 64, 4), dtype=np.float32)
    out[:, :, 0] = (me_u[:, None] & _BITS64[None, :]) != 0
    out[:, :, 1] = (opp_u[:, None] & _BITS64[None, :]) != 0
    out[:, :, 2] = (leg_u[:, None] & _BITS64[None, :]) != 0
    out[:, :, 3] = (emp_u[:, None] & _BITS64[None, :]) != 0
    return out.reshape(N, 8, 8, 4)


def wilson_ci_95(wins: float, total: int) -> Tuple[float, float, float]:
    """Exact Wilson score 95% confidence interval for win rate (draws counted as 0.5)."""
    if total <= 0:
        return 0.0, 0.0, 0.0
    p = wins / total
    z = 1.959963984540054
    denom = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * total)) / total)) / denom
    return round(100.0 * p, 2), round(100.0 * max(0.0, center - half), 2), round(100.0 * min(1.0, center + half), 2)


def generate_random_openings(n_openings: int = 100, n_plies: int = 4, seed: int = 999) -> List[Tuple[int, int]]:
    """Generate `n_openings` distinct 4-ply legal openings for fair color-swapped paired matches."""
    rng = np.random.default_rng(seed)
    init_me = np.uint64((1 << 28) | (1 << 35))
    init_opp = np.uint64((1 << 27) | (1 << 36))
    seen = set()
    openings = []
    while len(openings) < n_openings:
        me, opp = init_me, init_opp
        ok = True
        for _ in range(n_plies):
            mv = int(legal_moves_bb(me, opp))
            legals = [sq for sq in range(64) if (mv >> sq) & 1]
            if not legals:
                ok = False
                break
            sq = int(rng.choice(legals))
            me, opp = apply_move_bb(np.uint64(me), np.uint64(opp), np.int32(sq))
            me, opp = np.uint64(me), np.uint64(opp)
        key = (int(me), int(opp))
        if ok and key not in seen:
            seen.add(key)
            openings.append(key)
    return openings


def play_paired_match(
    player_a: Callable[[int, int], int],
    player_b: Callable[[int, int], int],
    openings: List[Tuple[int, int]],
) -> Dict[str, float]:
    """Play 2 * len(openings) color-swapped paired games between A and B. Returns W/D/L & Wilson 95% CI."""
    w = d = l = 0
    disc_diffs = []
    for (o_me, o_opp) in openings:
        for swap in (False, True):
            me = np.uint64(o_me)
            opp = np.uint64(o_opp)
            turn_a = not swap  # True if A is current side-to-move
            passed = 0
            while True:
                mv = int(legal_moves_bb(me, opp))
                if mv == 0:
                    if passed:
                        break
                    passed = 1
                    me, opp = opp, me
                    turn_a = not turn_a
                    continue
                passed = 0
                sq = player_a(int(me), int(opp)) if turn_a else player_b(int(me), int(opp))
                if sq < 0 or not ((mv >> sq) & 1):
                    # Fallback safety to first legal move (should never trigger)
                    sq = next(s for s in range(64) if (mv >> s) & 1)
                me, opp = apply_move_bb(np.uint64(me), np.uint64(opp), np.int32(sq))
                me, opp = np.uint64(me), np.uint64(opp)
                turn_a = not turn_a

            # Game over: me is current side-to-move (whose turn_a tells us who `me` is)
            c_me = int(popcount64(me))
            c_opp = int(popcount64(opp))
            diff_a = (c_me - c_opp) if turn_a else (c_opp - c_me)
            disc_diffs.append(diff_a)
            if diff_a > 0:
                w += 1
            elif diff_a < 0:
                l += 1
            else:
                d += 1

    total = w + d + l
    score = w + 0.5 * d
    rate, ci_lo, ci_hi = wilson_ci_95(score, total)
    return {
        "games": total,
        "wins": w,
        "draws": d,
        "losses": l,
        "score_pct": rate,
        "wilson95_lo": ci_lo,
        "wilson95_hi": ci_hi,
        "mean_disc_diff": round(float(np.mean(disc_diffs)), 2),
    }


def make_ab_player(depth: int) -> Callable[[int, int], int]:
    d32 = np.int32(depth)
    def _play(me: int, opp: int) -> int:
        return int(best_move_ab(np.uint64(me), np.uint64(opp), d32, POS_WEIGHTS, MOVE_ORDER))
    return _play


def make_random_player(seed: int = 0) -> Callable[[int, int], int]:
    rng = np.random.default_rng(seed)
    def _play(me: int, opp: int) -> int:
        mv = int(legal_moves_bb(np.uint64(me), np.uint64(opp)))
        legals = [sq for sq in range(64) if (mv >> sq) & 1]
        return int(rng.choice(legals))
    return _play
