"""Score the five pre-registered gates and make the decision (C-Loop plan, Pre-registered gates).

Input: a results dict in the format of examples/results_example.json.
    BPB values are in-distribution BPB (mean of Wiki and Code) after the same tail and PTQ
    as C24. OOD-math BPB is reported the same way. Accuracies are fractions in [0, 1].
    Seeds, R values, k values and lengths are string keys.

Decision order (kit v1.1, after the Round 24 audit):
    protocol fields contradict the plan        -> INVALID: fix the runs before scoring
    G1 kill (a NaN or spike abort)             -> KILL
    protocol fields missing                    -> INCOMPLETE
    any other kill bar                         -> KILL
    a gate cannot be scored                    -> INCOMPLETE
    G1-G4 pass, Stage 3 not run                -> RUN STAGE 3 (C24-long), then rescore
    G1-G5 pass                                 -> ADOPT for the 150M build
    anything else                              -> KEEP C24, loop recorded as unproven
Missing data never passes or kills a gate: it makes the gate "not run".
"""
from __future__ import annotations

import json
from statistics import mean
from typing import Any, Dict, Iterable, List, Optional

from . import config as C
from .stats import holm, paired_t

PASS, KILL, NEITHER, NOT_RUN = "pass", "kill", "neither", "not run"
ARMS_24M = ("c24", "l_param", "l_compute", "c24_long")


def _bpb(run: dict, R: int, key: str = "id_bpb_by_R") -> float:
    try:
        return float(run[key][str(R)])
    except KeyError as err:
        raise KeyError(f"a loop run's {key} lacks R = {R}") from err


def _seeds(*arms: dict, wanted: Iterable[int]) -> List[str]:
    return [str(s) for s in wanted if all(str(s) in a for a in arms)]


# ---------------------------------------------------------------------------
# Protocol (audit item 10)
# ---------------------------------------------------------------------------

def check_protocol(res: dict) -> dict:
    proto = res.get("protocol")
    missing: List[str] = []
    problems: List[str] = []
    if not isinstance(proto, dict):
        return {"status": "missing", "missing": ["protocol section"], "problems": []}
    missing += [f"protocol.{k}" for k in C.PROTOCOL_KEYS if k not in proto]
    if "eval_R" in proto and int(proto["eval_R"]) != C.R_EVAL:
        problems.append(f"protocol.eval_R = {proto['eval_R']}, the plan fixes {C.R_EVAL}")
    for arm in ARMS_24M:
        for seed, run in res.get(arm, {}).items():
            for k in C.RUN_KEYS:
                if k not in run:
                    missing.append(f"{arm}[{seed}].{k}")
                elif k != "steps" and k in proto and run[k] != proto[k]:
                    problems.append(f"{arm}[{seed}].{k} = {run[k]!r}, protocol says {proto[k]!r}")
            if arm in ("l_param", "l_compute") and "eval_R" in run and int(run["eval_R"]) != C.R_EVAL:
                problems.append(f"{arm}[{seed}] scored at R = {run['eval_R']}, not {C.R_EVAL}")
            if "steps" in run and "c24_steps" in proto:
                want = proto.get("c24_long_steps") if arm == "c24_long" else proto["c24_steps"]
                if want is not None and int(run["steps"]) != int(want):
                    problems.append(f"{arm}[{seed}] trained {run['steps']} steps, expected {want}")
    if res.get("c24_long"):
        miss3 = [f"protocol.{k}" for k in C.PROTOCOL_KEYS_STAGE3 if k not in proto]
        missing += miss3
        if not miss3 and "c24_steps" in proto:
            want = round(int(proto["c24_steps"]) * float(proto["measured_train_ratio"]))
            got = int(proto["c24_long_steps"])
            if abs(got - want) > C.C24_LONG_STEP_TOL * want:
                problems.append(f"C24-long trained {got} steps; round(C24 steps x measured "
                                f"training-compute ratio) = {want}")
    status = "invalid" if problems else "missing" if missing else "ok"
    return {"status": status, "missing": missing, "problems": problems}


# ---------------------------------------------------------------------------
# Gates
# ---------------------------------------------------------------------------

def gate_g1(res: dict) -> dict:
    lp, lc = res.get("l_param", {}), res.get("l_compute", {})
    planned = (("l_param", lp, C.GATE_SEEDS), ("l_compute", lc, C.L_COMPUTE_SEEDS))
    failed = [f"{arm} seed {s}" for arm, runs, wanted in planned
              for s in wanted if str(s) in runs
              and (runs[str(s)].get("nonfinite") or runs[str(s)].get("spike_abort"))]
    missing = [f"{arm} seed {s}" for arm, runs, wanted in planned
               for s in wanted if str(s) not in runs]
    if failed:
        return {"verdict": KILL, "failed_runs": failed, "missing_runs": missing}
    if missing:
        return {"verdict": NOT_RUN, "missing_runs": missing,
                "note": "G1 needs all three L-param and both L-compute runs"}
    return {"verdict": PASS, "failed_runs": [], "runs_checked": len(C.GATE_SEEDS) + len(C.L_COMPUTE_SEEDS)}


def gate_g2(res: dict) -> dict:
    lp = res.get("l_param", {})
    seeds = _seeds(lp, wanted=C.GATE_SEEDS)
    if len(seeds) < len(C.GATE_SEEDS):
        return {"verdict": NOT_RUN, "note": f"L-param needs seeds {C.GATE_SEEDS}; have {sorted(lp)}"}
    d8 = mean(_bpb(lp[s], 8) - _bpb(lp[s], C.R_EVAL) for s in seeds)
    d12 = mean(_bpb(lp[s], 12) - _bpb(lp[s], C.R_EVAL) for s in seeds)
    d2 = mean(_bpb(lp[s], 2) - _bpb(lp[s], C.R_EVAL) for s in seeds)
    ignored = d2 < C.LOOP_IGNORED_BPB
    if d8 > C.G2_KILL_R8:
        verdict = KILL
    elif d8 <= C.G2_PASS_R8 and d12 <= C.G2_PASS_R12 and not ignored:
        verdict = PASS
    else:
        verdict = NEITHER
    out = {"verdict": verdict, "mean_bpb_R8_minus_R4": d8, "mean_bpb_R12_minus_R4": d12,
           "mean_bpb_R2_minus_R4": d2, "loop_ignored": ignored}
    if ignored:
        out["note"] = ("extra passes barely change BPB (Huginn's second failed run), so G2 "
                       "cannot pass: there is no evidence for claim 2")
    return out


def gate_g3(res: dict) -> dict:
    lp, c24 = res.get("l_param", {}), res.get("c24", {})
    seeds = _seeds(lp, c24, wanted=C.GATE_SEEDS)
    if len(seeds) < len(C.GATE_SEEDS):
        return {"verdict": NOT_RUN, "note": f"need paired seeds {C.GATE_SEEDS} for L-param and C24"}
    diffs = {s: _bpb(lp[s], C.R_EVAL) - float(c24[s]["id_bpb"]) for s in seeds}
    m = mean(diffs.values())
    math_ok = all("ood_math_bpb_by_R" in lp[s] and str(C.R_EVAL) in lp[s]["ood_math_bpb_by_R"]
                  and "ood_math_bpb" in c24[s] for s in seeds)
    if m >= C.G3_KILL_MEAN:
        return {"verdict": KILL, "paired_gap_by_seed": diffs, "mean_gap": m}
    if not math_ok:
        return {"verdict": NOT_RUN, "paired_gap_by_seed": diffs, "mean_gap": m,
                "note": "OOD-math BPB missing (L-param ood_math_bpb_by_R, C24 ood_math_bpb)"}
    math_gaps = {s: _bpb(lp[s], C.R_EVAL, "ood_math_bpb_by_R") - float(c24[s]["ood_math_bpb"])
                 for s in seeds}
    mg = mean(math_gaps.values())
    by_R = {}
    for R in C.MATH_SWEEP:
        if all(str(R) in lp[s]["ood_math_bpb_by_R"] for s in seeds):
            by_R[R] = mean(_bpb(lp[s], R, "ood_math_bpb_by_R") - float(c24[s]["ood_math_bpb"])
                           for s in seeds)
    ok = m <= C.G3_PASS_MEAN and max(diffs.values()) <= C.G3_PASS_MAX_SEED and mg <= C.G3_MATH_PASS
    return {"verdict": PASS if ok else NEITHER, "paired_gap_by_seed": diffs, "mean_gap": m,
            "math_gap_by_seed": math_gaps, "mean_math_gap": mg, "math_flag": mg > C.MATH_FLAG,
            "mean_math_gap_by_R": by_R}


def _tiny_seed_keys() -> List[str]:
    return [str(s) for s in C.TINY_SEEDS]


def _in_range_mean(probe_res: dict, arm: str, probe: str, R: Optional[int] = None,
                   seeds: Optional[Iterable[str]] = None) -> Optional[float]:
    """Mean accuracy on the training range over all planned G4 seeds; None if any seed lacks a key (7B)."""
    keys = C.TINY_IN_RANGE.get(probe)
    arm_map = probe_res.get(arm, {})
    want = list(seeds) if seeds is not None else _tiny_seed_keys()
    if not keys or not want or not all(s in arm_map for s in want):
        return None
    vals = []
    for s in want:
        run = arm_map[s]
        acc = run.get(str(R), {}) if R is not None else run
        if not all(str(k) in acc for k in keys):
            return None
        vals += [float(acc[str(k)]) for k in keys]
    return mean(vals)


def gate_g4(res: dict) -> dict:
    """Only the pre-registered G4 seeds (config.TINY_SEEDS) count; pilot seeds are ignored."""
    tiny, gate_R = res.get("tiny", {}), C.TINY_R_GATE
    want_seeds = _tiny_seed_keys()
    comps = []
    incomplete_probes = []
    for probe, keys in (("khop", C.G4_KHOP_K), ("s3", (C.G4_S3_LEN,))):
        pr = tiny.get(probe)
        if not pr:
            continue
        base_ir = _in_range_mean(pr, "base", probe, seeds=want_seeds)
        loop_ir = _in_range_mean(pr, "loop", probe, gate_R, seeds=want_seeds)
        for key in keys:
            seeds = [s for s in want_seeds if s in pr.get("base", {})
                     and s in pr.get("loop", {}) and str(key) in pr["base"][s]
                     and all(str(key) in pr["loop"][s].get(str(R), {}) for R in C.TINY_R_EVAL)]
            if len(seeds) < len(want_seeds):
                if seeds:
                    incomplete_probes.append(f"{probe}@{key} ({len(seeds)}/{len(want_seeds)} seeds)")
                continue
            mode_seen = (probe != "s3" or                      # Round 27 guard; S3 only
                         any(float(pr["base"][s][str(key)]) >= C.G4_S3_MODE_GUARD for s in seeds))
            per_R = {}
            for R in C.TINY_R_EVAL:
                lo = [float(pr["loop"][s][str(R)][str(key)]) for s in seeds]
                ba = [float(pr["base"][s][str(key)]) for s in seeds]
                per_R[R] = {"diff_points": 100.0 * (mean(lo) - mean(ba)),
                            "paired_p": paired_t(lo, ba)[2]}
            comps.append({"probe": probe, "at": key, "n_pairs": len(seeds), "per_R": per_R,
                          "base_in_range": base_ir, "loop_in_range": loop_ir,
                          "unlooped_mode_seen": mode_seen,
                          "informative": base_ir is not None and base_ir >= C.TINY_FLOOR,
                          "loop_learned": loop_ir is not None and loop_ir >= C.TINY_FLOOR})
    usable = [c for c in comps if c["informative"]]
    if not usable:
        if incomplete_probes:
            note = f"incomplete tiny seeds (need all {len(want_seeds)} pairs): " + ", ".join(incomplete_probes)
        elif not comps:
            note = "no tiny-model results"
        else:
            note = ("uninformative: the unlooped twin missed the floor on its training range, or "
                    "training-range accuracies are missing; raise the tiny budget and rerun")
        return {"verdict": NOT_RUN, "comparisons": comps, "note": note}
    # Directional Holm guard (v1.1.1/v1.2.1): a probe where the loop loses (diff <= 0) gets p_dir = 1.0
    # so a large loss can never step down the Holm denominator for the remaining probes.
    p_dir = [c["per_R"][gate_R]["paired_p"] if c["per_R"][gate_R]["diff_points"] > 0.0 else 1.0
             for c in usable]
    rejected = holm(p_dir, C.G4_ALPHA)
    for c, rej in zip(usable, rejected):
        c["holm_rejected"] = rej
    passed = [c for c in usable if c["holm_rejected"] and c["loop_learned"] and c["unlooped_mode_seen"]
              and c["per_R"][gate_R]["diff_points"] >= C.G4_MIN_POINTS]
    never_ahead = all(c["per_R"][R]["diff_points"] <= 0 for c in usable for R in C.TINY_R_EVAL)
    verdict = PASS if passed else KILL if never_ahead else NEITHER
    out = {"verdict": verdict, "comparisons": comps,
           "passed_on": [f"{c['probe']} at {c['at']}" for c in passed]}
    notes = []
    if incomplete_probes:
        notes.append("some tiny comparisons skipped due to missing seeds: " + ", ".join(incomplete_probes))
    if any(not c["unlooped_mode_seen"] for c in usable):
        notes.append(f"S3 cannot pass: no unlooped G4 seed reached the length-general mode "
                     f"(>= {C.G4_S3_MODE_GUARD:.2f} at {C.G4_S3_LEN})")
    if notes:
        out["note"] = "; ".join(notes)
    return out


def gate_g5(res: dict, first_four_pass: bool) -> dict:
    if not first_four_pass:
        return {"verdict": NOT_RUN, "note": "runs only after G1-G4 pass"}
    long_, lp = res.get("c24_long", {}), res.get("l_param", {})
    seeds = _seeds(long_, lp, wanted=C.C24_LONG_SEEDS)
    if len(seeds) < len(C.C24_LONG_SEEDS):
        return {"verdict": NOT_RUN, "note": "Stage 3 (C24-long) results missing"}
    diffs = {s: _bpb(lp[s], C.R_EVAL) - float(long_[s]["id_bpb"]) for s in seeds}
    m = mean(diffs.values())
    tol_ok, bpb_gain = m <= C.G5_BPB_TOL, m <= -C.G5_BPB_GAIN
    zs = res.get("zero_shot", {})
    probe_counts, gains, khop_gain = None, None, False
    if zs.get("c24"):
        c24_zs_seeds = _seeds(zs["c24"], wanted=C.GATE_SEEDS)
        if len(c24_zs_seeds) == len(C.GATE_SEEDS):
            k1 = [float(zs["c24"][s]["1"]) for s in c24_zs_seeds]
            probe_counts = mean(k1) >= C.KHOP_FLOOR_K1
        if probe_counts and all(s in zs.get("l_param", {}) and s in zs.get("c24_long", {}) for s in seeds):
            gains = {}
            for s in seeds:
                a = mean(float(zs["l_param"][s][str(k)]) for k in C.G5_KHOP_K)
                b = mean(float(zs["c24_long"][s][str(k)]) for k in C.G5_KHOP_K)
                gains[s] = 100.0 * (a - b)
            khop_gain = all(g >= C.G5_KHOP_POINTS for g in gains.values())
    verdict = PASS if tol_ok and (bpb_gain or khop_gain) else NEITHER
    return {"verdict": verdict, "paired_gap_vs_c24_long": diffs, "mean_gap": m,
            "bpb_within_tolerance": tol_ok, "bpb_gain": bpb_gain,
            "zero_shot_probe_counts": probe_counts, "zero_shot_gain_points": gains,
            "zero_shot_gain": khop_gain}


def l_compute_info(res: dict) -> Optional[dict]:
    lc, c24 = res.get("l_compute", {}), res.get("c24", {})
    seeds = _seeds(lc, c24, wanted=C.L_COMPUTE_SEEDS)
    if len(seeds) < len(C.L_COMPUTE_SEEDS):
        return None
    diffs = {s: _bpb(lc[s], C.R_EVAL) - float(c24[s]["id_bpb"]) for s in seeds}
    m = mean(diffs.values())
    return {"paired_gap_by_seed": diffs, "mean_gap": m,
            "supports_claim1_at_equal_compute": m <= C.LCOMPUTE_TOL}


def ptq_info(res: dict) -> Optional[dict]:
    c24, lp = res.get("c24", {}), res.get("l_param", {})
    seeds = [s for s in _seeds(lp, c24, wanted=C.GATE_SEEDS)
             if "ptq_drift" in c24[s] and "ptq_drift_R4" in lp[s]]
    if not seeds:
        return None
    base = mean(float(c24[s]["ptq_drift"]) for s in seeds)
    out = {"c24_mean_drift": base}
    for R in ("R4", "R8"):
        vals = [float(lp[s][f"ptq_drift_{R}"]) for s in seeds if f"ptq_drift_{R}" in lp[s]]
        if vals:
            d = mean(vals)
            out[f"l_param_mean_drift_{R}"] = d
            out[f"flag_{R}"] = d > C.PTQ_DRIFT_FACTOR * base or d > C.PTQ_DRIFT_ABS
    return out


def clip_info(res: dict) -> Optional[dict]:
    c24, lp = res.get("c24", {}), res.get("l_param", {})
    seeds = [s for s in _seeds(lp, c24, wanted=C.GATE_SEEDS)
             if "clip_fraction" in c24[s] and "clip_fraction" in lp[s]]
    if not seeds:
        return None
    a = mean(float(lp[s]["clip_fraction"]) for s in seeds)
    b = mean(float(c24[s]["clip_fraction"]) for s in seeds)
    return {"l_param": a, "c24": b, "flag": a > C.CLIP_FRACTION_FACTOR * b}


def decide(res: dict) -> dict:
    proto = check_protocol(res)
    g = {"G1": gate_g1(res), "G2": gate_g2(res), "G3": gate_g3(res), "G4": gate_g4(res)}
    all_pass = all(x["verdict"] == PASS for x in g.values())
    g["G5"] = gate_g5(res, all_pass and proto["status"] == "ok")
    kills = [name for name, x in g.items() if x["verdict"] == KILL]
    missing = [name for name in ("G1", "G2", "G3", "G4") if g[name]["verdict"] == NOT_RUN]
    if proto["status"] == "invalid":
        decision = "INVALID: runs contradict the pre-registered protocol: " + "; ".join(proto["problems"])
    elif "G1" in kills:
        decision = "KILL: drop the loop at this scale (kill bar hit: G1)"
    elif proto["status"] == "missing":
        decision = "INCOMPLETE: protocol fields missing: " + ", ".join(proto["missing"])
    elif kills:
        decision = f"KILL: drop the loop at this scale (kill bar hit: {', '.join(kills)})"
    elif missing:
        decision = f"INCOMPLETE: cannot score {', '.join(missing)}"
    elif not all_pass:
        decision = "KEEP C24: no kill bar hit, but not all of G1-G4 pass; record the loop as unproven"
    elif g["G5"]["verdict"] == NOT_RUN:
        decision = "RUN STAGE 3: train C24-long (2 seeds), then score again"
    elif g["G5"]["verdict"] == PASS:
        decision = "ADOPT: put the loop in the 150M build"
    else:
        decision = "KEEP C24: the loop did not beat spending the same compute on tokens (G5)"
    return {"decision": decision, "protocol": proto, "gates": g, "l_compute": l_compute_info(res),
            "ptq": ptq_info(res), "clipping": clip_info(res)}


def _fmt(x: Any) -> str:
    if isinstance(x, float):
        return f"{x:+.4f}"
    return str(x)


def report_markdown(out: dict) -> str:
    g = out["gates"]
    g3 = g["G3"]
    rows = [
        ("G1 Training is stable", g["G1"].get("failed_runs") or g["G1"].get("missing_runs") or "-"),
        ("G2 Extra passes are safe",
         f"R8-R4 {_fmt(g['G2'].get('mean_bpb_R8_minus_R4', 'n/a'))}, "
         f"R12-R4 {_fmt(g['G2'].get('mean_bpb_R12_minus_R4', 'n/a'))}, "
         f"R2-R4 {_fmt(g['G2'].get('mean_bpb_R2_minus_R4', 'n/a'))}"),
        ("G3 Language holds at equal size",
         f"ID gap {_fmt(g3.get('mean_gap', 'n/a'))}, OOD-math gap {_fmt(g3.get('mean_math_gap', 'n/a'))}"),
        ("G4 Depth helps multi-step tasks", ", ".join(g["G4"].get("passed_on", [])) or g["G4"].get("note", "-")),
        ("G5 Loop beats more tokens", f"gap vs C24-long {_fmt(g['G5'].get('mean_gap', 'n/a'))}"
         if "mean_gap" in g["G5"] else g["G5"].get("note", "")),
    ]
    lines = ["# C-Loop gate report", "", f"**Decision:** {out['decision']}", "",
             f"Protocol: {out['protocol']['status']}", "",
             "| Gate | Verdict | Key numbers |", "|---|---|---|"]
    for (name, nums), key in zip(rows, ("G1", "G2", "G3", "G4", "G5")):
        lines.append(f"| {name} | {g[key]['verdict']} | {nums} |")
    if out.get("l_compute"):
        lc = out["l_compute"]
        lines += ["", f"L-compute (no gate): mean gap to C24 {_fmt(lc['mean_gap'])}; "
                      f"supports claim 1 at equal compute: {lc['supports_claim1_at_equal_compute']}"]
    for key in ("ptq", "clipping"):
        if out.get(key):
            lines += ["", f"{key}: {json.dumps(out[key])}"]
    notes = [f"{k}: {v['note']}" for k, v in g.items() if v.get("note")]
    if g3.get("math_flag"):
        notes.append(f"G3: OOD-math gap above the +{C.MATH_FLAG} flag")
    if notes:
        lines += ["", "Notes:"] + [f"- {n}" for n in notes]
    return "\n".join(lines) + "\n"


def merge_tiny_runs(runs: Iterable[dict]) -> dict:
    """Build results['tiny'] from run_tiny_khop.py outputs (one dict per run)."""
    tiny: Dict[str, Dict[str, dict]] = {}
    for r in runs:
        probe = tiny.setdefault(r.get("probe", "khop"), {"base": {}, "loop": {}})
        probe[r["arm"]][str(r["seed"])] = r["acc"]
    return tiny
