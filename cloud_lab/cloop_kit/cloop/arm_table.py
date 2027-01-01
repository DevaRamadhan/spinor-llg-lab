"""Planning table for the C-Loop arms: parameters, compute, memory, decode cost, budget.

Block-count estimates only: a block costs 1 unit forward-only and 3 with backward, the core
sees E[r_pre] = 2.5 forward-only passes plus 2 with gradient. Stage 0 replaces these ratios
with measured tokens per second.

    python -m cloop.arm_table          prints the arm and budget tables in Markdown
"""
from __future__ import annotations

from typing import Dict, List

from . import config as C
from .models import block_kinds, core_slice, l_compute_p, l_param_sizes

PARAMS_PER_D2 = 4_879_320 / (4 * 384 ** 2)     # C's parameters per block / d^2 at 8M (8.27)
SHAPES = {"L12": (12, 480), "L16": (16, 416), "L24": (24, 352)}


def arm_rows(shapes: Dict[str, tuple] = SHAPES, K: int = C.CORE_BLOCKS,
             r_pre_max: int = C.R_PRE_MAX, r_bptt: int = C.R_BPTT) -> List[dict]:
    e_pre = r_pre_max / 2
    rows = []
    for name, (L, d) in shapes.items():
        blk = PARAMS_PER_D2 * d * d
        kinds = block_kinds(L)
        a, b = core_slice(L, K)
        rows.append({"shape": name, "d": d, "arm": "C24", "layout": "".join(kinds),
                     "params_M": L * blk / 1e6, "params_frac": 1.0, "train": 1.0,
                     "train_act": 1.0, "decode_R4": 1.0, "decode_R8": 1.0})
        extras = C.BRIDGE_BLOCK * d + 3 * K - 2 * d * K + 1   # bridge + tied scalars + exit scale - stripped gains
        for arm, (P, Co) in (("L-param", l_param_sizes(L, K)),
                             ("L-compute", (l_compute_p(L, K, r_pre_max, r_bptt),) * 2)):
            params = (P + K + Co) * blk + extras
            rows.append({
                "shape": name, "d": d, "arm": arm,
                "layout": " . ".join(["".join(kinds[:P]) or "-", "".join(kinds[a:b]),
                                      "".join(kinds[L - Co:]) or "-"]),
                "params_M": params / 1e6, "params_frac": params / (L * blk),
                "train": (3 * (P + Co) + K * (3 * r_bptt + e_pre)) / (3 * L),
                "train_act": (P + Co + K * r_bptt) / L,
                "decode_R4": (P + Co + 4 * K) / L, "decode_R8": (P + Co + 8 * K) / L})
    return rows


def budget(rows: List[dict]) -> Dict[str, dict]:
    """C24-run units per stage, as in the plan's Run order and budget section."""
    out = {}
    for shape in dict.fromkeys(r["shape"] for r in rows):
        lp = next(r["train"] for r in rows if r["shape"] == shape and r["arm"] == "L-param")
        lc = next(r["train"] for r in rows if r["shape"] == shape and r["arm"] == "L-compute")
        stage2 = 3 * 1.0 + 2 * lp + 3 * lp + 2 * lc   # C24 x3, L-param LR check x2, L-param x3, L-compute x2
        stage3 = 2 * lp                                # C24-long x2 at L-param's compute
        out[shape] = {"stage1": (5, 7), "stage2": stage2, "stage3": stage3, "optional_lr": lp,
                      "c24_long_tokens": lp, "total_before_stage3": 5 + stage2,
                      "total_everything": 7 + stage2 + lp + stage3}
    return out


def markdown() -> str:
    rows = arm_rows()
    lines = ["| Shape | Arm | Prelude . core . coda | Parameters | Training compute | "
             "Training activations | Decode R=4 | Decode R=8 |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['shape']} | {r['arm']} | {r['layout']} | {r['params_M']:.1f}M "
                     f"({r['params_frac']:.0%}) | {r['train']:.2f}x | {r['train_act']:.2f}x | "
                     f"{r['decode_R4']:.2f}x | {r['decode_R8']:.2f}x |")
    lines += ["", "Parameters use 8.27 d^2 per block (C at 8M). C24-L12 measured "
              f"{C.C24_MEASURED_NON_EMBEDDING['L12'] / 1e6:.2f}M non-embedding on C's real blocks, "
              "4% above this estimate: check each built model with models.check_param_budget "
              "against measured counts, never against this table."]
    lines += ["", "| Shape | Stage 2 | Stage 3 | Optional 3rd LR | Total before Stage 3 | Everything |",
              "|---|---|---|---|---|---|"]
    for s, b in budget(rows).items():
        lines.append(f"| {s} | {b['stage2']:.2f} | {b['stage3']:.2f} | {b['optional_lr']:.2f} | "
                     f"{b['total_before_stage3']:.1f} | {b['total_everything']:.1f} |")
    return "\n".join(lines)


if __name__ == "__main__":
    print(markdown())
