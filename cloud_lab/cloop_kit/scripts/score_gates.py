#!/usr/bin/env python3
"""Score the C-Loop gates and print the decision.

    python scripts/score_gates.py results.json --tiny "runs/khop_*.json" --out decision.json

results.json follows examples/results_example.json. --tiny adds run_tiny_khop.py outputs
to results["tiny"]["khop"]; Suite 4B's S3 numbers go in results["tiny"]["s3"] by hand.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from cloop.gates import decide, merge_tiny_runs, report_markdown  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results")
    ap.add_argument("--tiny", nargs="*", default=[], help="glob(s) of run_tiny_khop.py outputs")
    ap.add_argument("--out", default="", help="write the full gate details as JSON")
    args = ap.parse_args()

    with open(args.results) as f:
        res = json.load(f)
    files = sorted({p for pat in args.tiny for p in glob.glob(pat)})
    if files:
        runs = []
        for path in files:
            with open(path) as f:
                runs.append(json.load(f))
        res.setdefault("tiny", {}).update(merge_tiny_runs(runs))
    out = decide(res)
    print(report_markdown(out))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(out, f, indent=2, default=str)


if __name__ == "__main__":
    main()
