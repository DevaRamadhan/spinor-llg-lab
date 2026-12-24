"""
Generate clean, deduplicated 8x8 Othello oracle dataset using Numba 64-bit bitboard alpha-beta.

Splits (zero overlap by bitboard state):
  - train: 24,000 positions labeled by depth-5 alpha-beta + exact <=9-empty endgame solver
  - val:    3,000 positions (disjoint seeds & states)
  - test:   3,000 positions (disjoint seeds & states)

Saves compressed archive to gitignored `data/othello/othello_d5_30k.npz` + `manifest.json`.
"""

from __future__ import annotations
import hashlib
import json
import multiprocessing as mp
import os
import sys
import time
import numpy as np

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from gpu_lab.othello_engine import MOVE_ORDER, POS_WEIGHTS, generate_othello_dataset_numba  # noqa: E402


def _worker_gen(args):
    n_pos, depth, seed = args
    return generate_othello_dataset_numba(
        np.int32(n_pos), np.int32(depth), np.int64(seed), POS_WEIGHTS, MOVE_ORDER
    )


def main():
    out_dir = os.path.join(_REPO_ROOT, "data", "othello")
    os.makedirs(out_dir, exist_ok=True)
    out_npz = os.path.join(out_dir, "othello_d5_30k.npz")
    manifest_fp = os.path.join(out_dir, "manifest.json")

    if os.path.exists(out_npz) and os.path.exists(manifest_fp):
        print(f"Othello oracle dataset already exists at {out_npz}", flush=True)
        return

    # Over-sample slightly (36,000 raw across 6 workers) then deduplicate strictly into 24k/3k/3k
    n_workers = 6
    per_worker = 6000
    depth = 5
    jobs = [(per_worker, depth, 10000 + i * 777) for i in range(n_workers)]

    print(f"Generating {n_workers * per_worker:,} raw depth-{depth} (+ exact endgame) Othello positions across {n_workers} workers...", flush=True)
    t0 = time.perf_counter()
    with mp.Pool(processes=n_workers) as pool:
        chunks = pool.map(_worker_gen, jobs)
    dt = time.perf_counter() - t0
    print(f"Raw generation done in {dt:.1f}s ({(n_workers * per_worker) / dt:.0f} pos/s)", flush=True)

    me_all = np.concatenate([c[0] for c in chunks], axis=0)
    opp_all = np.concatenate([c[1] for c in chunks], axis=0)
    sc_all = np.concatenate([c[2] for c in chunks], axis=0)
    val_all = np.concatenate([c[3] for c in chunks], axis=0)

    # Strict deduplication by (me, opp) bitboard state
    seen = set()
    keep = []
    for i in range(len(me_all)):
        k = (int(me_all[i]), int(opp_all[i]))
        if k not in seen:
            seen.add(k)
            keep.append(i)
    keep = np.array(keep, dtype=np.int64)
    rng = np.random.default_rng(2026)
    rng.shuffle(keep)
    print(f"Unique positions after deduplication: {len(keep):,}", flush=True)
    assert len(keep) >= 30000, f"Only got {len(keep)} unique positions"

    idx_tr = keep[:24000]
    idx_va = keep[24000:27000]
    idx_te = keep[27000:30000]

    np.savez_compressed(
        out_npz,
        train_me=me_all[idx_tr], train_opp=opp_all[idx_tr], train_scores=sc_all[idx_tr], train_val=val_all[idx_tr],
        val_me=me_all[idx_va],   val_opp=opp_all[idx_va],   val_scores=sc_all[idx_va],   val_val=val_all[idx_va],
        test_me=me_all[idx_te],  test_opp=opp_all[idx_te],  test_scores=sc_all[idx_te],  test_val=val_all[idx_te],
    )
    h = hashlib.sha256(open(out_npz, "rb").read()).hexdigest()
    manifest = {
        "oracle": f"Numba 64-bit bitboard alpha-beta depth={depth} + exact endgame (<=9 empty)",
        "file": "othello_d5_30k.npz",
        "sha256": h,
        "train_n": 24000,
        "val_n": 3000,
        "test_n": 3000,
        "gen_time_s": round(dt, 1),
    }
    with open(manifest_fp, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print("Saved Othello dataset:", json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
