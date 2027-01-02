"""Tests for the gate scorer: each decision path in the plan, on made-up results, plus the
v1.1 audit fixes (7A loop ignored, 7B fail closed, 7C informative + paired t + Holm,
7D L-compute seeds, the G3 OOD-math clause and the protocol checks)."""
import copy
import json
import os

from cloop import config as C
from cloop.gates import check_protocol, decide, merge_tiny_runs, report_markdown

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PROTO = {"eval_R": 4, "tail_mode": "bf16_tail_ptq", "val_set": "plan_val", "c24_steps": 20000}
TAGS = {"tail_mode": "bf16_tail_ptq", "val_set": "plan_val"}
MATH = 1.950          # made-up OOD-math BPB of C24


def sweep(bpb_r4, r8_gap=0.002, r12_gap=0.01, r2_gap=0.02, math_gap=0.010):
    by_r = {str(R): bpb_r4 + 0.004 for R in C.R_SWEEP}
    by_r.update({"2": bpb_r4 + r2_gap, "4": bpb_r4, "8": bpb_r4 + r8_gap, "12": bpb_r4 + r12_gap})
    math = {"1": MATH + math_gap + 0.08, "2": MATH + math_gap + 0.02, "4": MATH + math_gap,
            "8": MATH + math_gap + 0.003}
    return {"id_bpb_by_R": by_r, "ood_math_bpb_by_R": math, "nonfinite": False,
            "spike_abort": False, "eval_R": 4, "steps": 20000, **TAGS}


def jitter(s):
    """Pair-specific noise, so paired differences are not constant."""
    return 0.01 * ((s % 4) - 1.5) / 1.5


def tiny_block(base_far, loop_far, far_keys, probe="khop", base_in=0.90, loop_in=0.92):
    in_keys = C.TINY_IN_RANGE[probe]
    base = {str(s): {**{str(k): base_in for k in in_keys},
                     **{str(k): base_far + 0.01 * (s % 3) for k in far_keys}} for s in C.TINY_SEEDS}
    loop = {str(s): {str(R): {**{str(k): loop_in for k in in_keys},
                              **{str(k): loop_far + 0.01 * (s % 3) + jitter(s) for k in far_keys}}
                     for R in C.TINY_R_EVAL} for s in C.TINY_SEEDS}
    return {"base": base, "loop": loop}


def passing_results():
    c24 = {"43": 1.360, "44": 1.365, "45": 1.362}
    return {
        "protocol": dict(PROTO),
        "c24": {s: {"id_bpb": v, "ood_math_bpb": MATH, "ptq_drift": 0.006, "steps": 20000, **TAGS}
                for s, v in c24.items()},
        "l_param": {s: sweep(v + 0.004) for s, v in c24.items()},
        "l_compute": {"43": sweep(1.366), "44": sweep(1.371)},
        "tiny": {"khop": tiny_block(0.30, 0.55, C.G4_KHOP_K),
                 "s3": tiny_block(0.60, 0.61, (C.G4_S3_LEN,), probe="s3")},
        "zero_shot": {"c24": {s: {"1": 0.7, "2": 0.5, "3": 0.4, "4": 0.3, "6": 0.2} for s in c24}},
    }


def with_long(res, gap, zs_gain=0.0):
    res = copy.deepcopy(res)
    ratio = 1.61
    res["protocol"].update(measured_train_ratio=ratio, c24_long_steps=round(20000 * ratio))
    res["c24_long"] = {s: {"id_bpb": res["l_param"][s]["id_bpb_by_R"]["4"] - gap,
                           "ood_math_bpb": MATH - 0.01, "steps": round(20000 * ratio), **TAGS}
                       for s in ("43", "44")}
    zs = res["zero_shot"]
    zs["c24_long"] = {s: {"1": 0.7, "2": 0.5, "3": 0.40, "4": 0.30, "6": 0.20} for s in ("43", "44")}
    zs["l_param"] = {s: {"1": 0.7, "2": 0.5, "3": 0.40 + zs_gain, "4": 0.30 + zs_gain, "6": 0.20 + zs_gain}
                     for s in ("43", "44")}
    return res


def verdicts(out):
    return [out["gates"][g]["verdict"] for g in ("G1", "G2", "G3", "G4")]


# --- decision paths -----------------------------------------------------------------------

def test_all_four_pass_asks_for_stage_3():
    out = decide(passing_results())
    assert out["protocol"]["status"] == "ok"
    assert verdicts(out) == ["pass"] * 4
    assert out["decision"].startswith("RUN STAGE 3")


def test_adopt_when_the_loop_beats_more_tokens_on_bpb():
    out = decide(with_long(passing_results(), gap=-0.012))   # L-param 0.012 lower than C24-long
    assert out["gates"]["G5"]["verdict"] == "pass"
    assert out["decision"].startswith("ADOPT")


def test_adopt_through_the_zero_shot_branch_only_if_the_probe_counts():
    res = with_long(passing_results(), gap=0.0, zs_gain=0.06)
    assert decide(res)["decision"].startswith("ADOPT")
    for s in res["zero_shot"]["c24"]:
        res["zero_shot"]["c24"][s]["1"] = 0.40                # below the 50% floor
    out = decide(res)
    assert out["gates"]["G5"]["zero_shot_probe_counts"] is False
    assert out["decision"].startswith("KEEP C24") and "G5" in out["decision"]


def test_g5_fails_when_bpb_is_worse_than_c24_long():
    out = decide(with_long(passing_results(), gap=0.02, zs_gain=0.10))
    assert out["gates"]["G5"]["verdict"] == "neither"
    assert out["decision"].startswith("KEEP C24")


# --- G1 -----------------------------------------------------------------------------------

def test_g1_kill_on_a_nan_run():
    res = passing_results()
    res["l_compute"]["44"]["nonfinite"] = True
    out = decide(res)
    assert out["gates"]["G1"]["verdict"] == "kill" and "l_compute seed 44" in out["gates"]["G1"]["failed_runs"]


def test_g1_needs_both_l_compute_seeds():           # finding 7D
    res = passing_results()
    del res["l_compute"]["44"]
    out = decide(res)
    assert out["gates"]["G1"]["verdict"] == "not run"
    assert "l_compute seed 44" in out["gates"]["G1"]["missing_runs"]
    assert out["decision"].startswith("INCOMPLETE") and out["l_compute"] is None


def test_l_compute_on_the_wrong_seeds_is_not_scored():
    res = passing_results()
    res["l_compute"] = {"44": res["l_compute"]["43"], "45": res["l_compute"]["44"]}
    out = decide(res)
    assert out["gates"]["G1"]["verdict"] == "not run" and out["l_compute"] is None
    assert C.L_COMPUTE_SEEDS == (43, 44)


# --- G2 -----------------------------------------------------------------------------------

def test_g2_kill_on_extrapolation_blow_up():
    res = passing_results()
    for s in res["l_param"]:
        res["l_param"][s] = sweep(res["c24"][s]["id_bpb"], r8_gap=0.06, r12_gap=0.2)
    out = decide(res)
    assert out["gates"]["G2"]["verdict"] == "kill" and out["decision"].startswith("KILL")


def test_g2_cannot_pass_when_the_loop_ignores_extra_passes():     # finding 7A
    res = with_long(passing_results(), gap=-0.012)                # would otherwise ADOPT
    for s in res["l_param"]:
        res["l_param"][s].update(sweep(res["c24"][s]["id_bpb"] - 0.012, r2_gap=0.001))
    out = decide(res)
    g2 = out["gates"]["G2"]
    assert g2["loop_ignored"] and "note" in g2 and g2["verdict"] == "neither"
    assert out["decision"].startswith("KEEP C24")


# --- G3 -----------------------------------------------------------------------------------

def test_g3_kill_and_middle_band():
    res = passing_results()
    for s in res["l_param"]:
        res["l_param"][s] = sweep(res["c24"][s]["id_bpb"] + 0.035)
    out = decide(res)
    assert out["decision"].startswith("KILL") and out["gates"]["G3"]["verdict"] == "kill"
    for s in res["l_param"]:
        res["l_param"][s] = sweep(res["c24"][s]["id_bpb"] + 0.015)
    out = decide(res)
    assert out["gates"]["G3"]["verdict"] == "neither" and out["decision"].startswith("KEEP C24")


def test_g3_single_seed_cap():
    res = passing_results()
    gaps = {"43": -0.004, "44": 0.003, "45": 0.025}           # mean 0.008 but one seed above 0.02
    for s, g in gaps.items():
        res["l_param"][s] = sweep(res["c24"][s]["id_bpb"] + g)
    assert decide(res)["gates"]["G3"]["verdict"] == "neither"


def test_g3_ood_math_clause_and_flag():
    res = passing_results()
    for s in res["l_param"]:
        res["l_param"][s] = sweep(res["c24"][s]["id_bpb"], math_gap=0.06)
    g3 = decide(res)["gates"]["G3"]
    assert g3["verdict"] == "neither" and g3["mean_math_gap"] > C.G3_MATH_PASS == 0.05
    for s in res["l_param"]:
        res["l_param"][s] = sweep(res["c24"][s]["id_bpb"], math_gap=0.04)
    g3 = decide(res)["gates"]["G3"]
    assert g3["verdict"] == "pass" and g3["math_flag"] and C.MATH_FLAG == 0.03
    assert set(g3["mean_math_gap_by_R"]) == set(C.MATH_SWEEP)


def test_g3_without_ood_math_is_not_run():
    res = passing_results()
    del res["c24"]["44"]["ood_math_bpb"]
    out = decide(res)
    assert out["gates"]["G3"]["verdict"] == "not run" and out["decision"].startswith("INCOMPLETE")


def test_g3_kill_still_fires_without_ood_math():
    res = passing_results()
    for s in res["l_param"]:
        res["l_param"][s] = sweep(res["c24"][s]["id_bpb"] + 0.035)
        del res["l_param"][s]["ood_math_bpb_by_R"]
    assert decide(res)["gates"]["G3"]["verdict"] == "kill"


# --- G4 -----------------------------------------------------------------------------------

def test_g4_kill_when_the_loop_twin_is_never_ahead():
    res = passing_results()
    res["tiny"] = {"khop": tiny_block(0.50, 0.44, C.G4_KHOP_K),
                   "s3": tiny_block(0.60, 0.57, (C.G4_S3_LEN,), probe="s3")}
    assert decide(res)["gates"]["G4"]["verdict"] == "kill"


def test_g4_middle_band_when_the_gain_is_small():
    res = passing_results()
    res["tiny"] = {"khop": tiny_block(0.50, 0.53, C.G4_KHOP_K)}
    out = decide(res)
    assert out["gates"]["G4"]["verdict"] == "neither" and out["decision"].startswith("KEEP C24")


def test_g4_fails_closed_when_training_range_accuracies_are_missing():   # finding 7B
    res = passing_results()
    s3 = tiny_block(0.60, 0.50, (C.G4_S3_LEN,), probe="s3")            # loop behind: old kit killed
    key = str(C.TINY_IN_RANGE["s3"][0])
    for arm in ("base", "loop"):
        for run in s3[arm].values():
            for acc in ([run] if arm == "base" else run.values()):
                acc.pop(key)
    res["tiny"] = {"s3": s3}
    out = decide(res)
    assert out["gates"]["G4"]["verdict"] == "not run" and out["decision"].startswith("INCOMPLETE")


def test_g4_uninformative_probe_can_neither_kill_nor_pass():            # finding 7C
    res = passing_results()
    res["tiny"] = {"khop": tiny_block(0.13, 0.12, C.G4_KHOP_K, base_in=0.20)}
    out = decide(res)
    assert out["gates"]["G4"]["verdict"] == "not run" and "uninformative" in out["gates"]["G4"]["note"]
    res["tiny"] = {"khop": tiny_block(0.13, 0.40, C.G4_KHOP_K, base_in=0.20)}
    out = decide(res)
    assert out["gates"]["G4"]["verdict"] == "not run" and out["decision"].startswith("INCOMPLETE")


def test_g4_pass_needs_the_loop_twin_to_learn_its_training_range():
    res = passing_results()
    res["tiny"] = {"khop": tiny_block(0.30, 0.60, C.G4_KHOP_K, loop_in=0.30)}
    g4 = decide(res)["gates"]["G4"]
    assert g4["verdict"] == "neither" and not g4["passed_on"]
    assert all(c["informative"] and not c["loop_learned"] for c in g4["comparisons"])


def test_g4_noisy_gain_does_not_survive_the_paired_test():
    res = passing_results()
    blk = tiny_block(0.30, 0.30, C.G4_KHOP_K)
    for s, run in blk["loop"].items():                     # +0.30 on half the seeds, -0.15 on half
        for acc in run.values():
            for k in C.G4_KHOP_K:
                acc[str(k)] = blk["base"][s][str(k)] + (0.30 if int(s) % 2 else -0.15)
    res["tiny"] = {"khop": blk}
    g4 = decide(res)["gates"]["G4"]
    c = g4["comparisons"][0]
    assert c["per_R"][C.TINY_R_GATE]["diff_points"] >= C.G4_MIN_POINTS
    assert c["per_R"][C.TINY_R_GATE]["paired_p"] > C.G4_ALPHA and not c["holm_rejected"]
    assert g4["verdict"] == "neither"


def test_g4_with_only_one_twin_reported_is_not_scored():
    res = passing_results()
    res["tiny"] = {"khop": {"base": tiny_block(0.3, 0.5, C.G4_KHOP_K)["base"], "loop": {}}}
    out = decide(res)
    assert out["gates"]["G4"]["verdict"] == "not run" and out["decision"].startswith("INCOMPLETE")


def test_g4_s3_cannot_pass_when_no_unlooped_seed_is_in_the_length_general_mode():   # Round 27
    res = passing_results()
    res["tiny"] = {"s3": tiny_block(0.30, 0.60, (C.G4_S3_LEN,), probe="s3")}
    g4 = decide(res)["gates"]["G4"]
    c = g4["comparisons"][0]
    assert c["holm_rejected"] and c["per_R"][C.TINY_R_GATE]["diff_points"] >= C.G4_MIN_POINTS
    assert not c["unlooped_mode_seen"] and g4["verdict"] == "neither" and not g4["passed_on"]
    assert "length-general mode" in g4["note"]


def test_g4_s3_can_pass_once_the_sample_holds_the_unlooped_mode():
    res = passing_results()
    blk = tiny_block(0.30, 0.70, (C.G4_S3_LEN,), probe="s3")
    blk["base"][str(C.TINY_SEEDS[0])][str(C.G4_S3_LEN)] = 0.99    # one seed found the general solution
    res["tiny"] = {"s3": blk}
    g4 = decide(res)["gates"]["G4"]
    assert g4["comparisons"][0]["unlooped_mode_seen"]
    assert g4["verdict"] == "pass" and g4["passed_on"] == [f"s3 at {C.G4_S3_LEN}"]


def test_g4_mode_guard_leaves_khop_alone():
    res = passing_results()
    res["tiny"] = {"khop": tiny_block(0.30, 0.55, C.G4_KHOP_K)}
    g4 = decide(res)["gates"]["G4"]
    assert all(c["unlooped_mode_seen"] for c in g4["comparisons"]) and g4["verdict"] == "pass"
    assert "note" not in g4


# --- protocol (audit item 10) ---------------------------------------------------------------

def test_missing_protocol_section_is_incomplete():
    res = passing_results()
    del res["protocol"]
    assert decide(res)["decision"].startswith("INCOMPLETE: protocol")


def test_a_run_without_its_tags_is_incomplete():
    res = passing_results()
    del res["l_param"]["44"]["tail_mode"]
    out = decide(res)
    assert out["protocol"]["status"] == "missing" and out["decision"].startswith("INCOMPLETE")


def test_protocol_contradictions_are_invalid():
    cases = []
    r = passing_results(); r["protocol"]["eval_R"] = 8; cases.append(r)                 # noqa: E702
    r = passing_results(); r["c24"]["45"]["tail_mode"] = "fp32_tail"; cases.append(r)   # noqa: E702
    r = passing_results(); r["l_compute"]["43"]["eval_R"] = 8; cases.append(r)          # noqa: E702
    r = passing_results(); r["l_param"]["43"]["steps"] = 19000; cases.append(r)         # noqa: E702
    r = with_long(passing_results(), gap=-0.012)
    r["protocol"]["c24_long_steps"] = 28000
    for run in r["c24_long"].values():
        run["steps"] = 28000
    cases.append(r)
    for res in cases:
        out = decide(res)
        assert out["protocol"]["status"] == "invalid" and out["decision"].startswith("INVALID"), \
            out["protocol"]


def test_stage_3_needs_its_protocol_fields():
    res = with_long(passing_results(), gap=-0.012)
    del res["protocol"]["measured_train_ratio"]
    out = decide(res)
    assert out["decision"].startswith("INCOMPLETE") and out["gates"]["G5"]["verdict"] == "not run"


def test_a_nan_run_kills_even_with_protocol_fields_missing():
    res = passing_results()
    del res["protocol"]
    res["l_param"]["43"]["nonfinite"] = True
    assert decide(res)["decision"].startswith("KILL")


def test_check_protocol_accepts_the_tolerance():
    res = with_long(passing_results(), gap=0.0)
    res["protocol"]["c24_long_steps"] += 100                 # within 1% of 32,200
    for run in res["c24_long"].values():
        run["steps"] = res["protocol"]["c24_long_steps"]
    assert check_protocol(res)["status"] == "ok"


# --- other outputs --------------------------------------------------------------------------

def test_incomplete_when_gate_seeds_are_missing():
    res = passing_results()
    del res["l_param"]["45"]
    assert decide(res)["decision"].startswith("INCOMPLETE")


def test_l_compute_ptq_and_clip_info():
    res = passing_results()
    for s in res["l_param"]:
        res["l_param"][s].update(ptq_drift_R4=0.03, ptq_drift_R8=0.05, clip_fraction=0.09)
        res["c24"][s]["clip_fraction"] = 0.03
    out = decide(res)
    assert out["l_compute"]["supports_claim1_at_equal_compute"] is True
    assert out["ptq"]["flag_R4"] and out["ptq"]["flag_R8"]
    assert out["clipping"]["flag"] and C.CLIP_FRACTION_FACTOR == 2.0


def test_merge_tiny_runs_and_report():
    runs = [{"probe": "khop", "arm": "base", "seed": 1, "acc": {"6": 0.3}},
            {"probe": "khop", "arm": "loop", "seed": 1, "acc": {"8": {"6": 0.5}}}]
    tiny = merge_tiny_runs(runs)
    assert tiny["khop"]["base"]["1"] == {"6": 0.3} and tiny["khop"]["loop"]["1"]["8"]["6"] == 0.5
    text = report_markdown(decide(passing_results()))
    assert "**Decision:**" in text and "| G4 Depth helps multi-step tasks | pass |" in text
    assert "OOD-math gap" in text and "Protocol: ok" in text


def test_example_results_file_scores_to_a_final_decision():
    with open(os.path.join(ROOT, "examples", "results_example.json")) as f:
        res = json.load(f)
    out = decide(res)
    assert out["protocol"]["status"] == "ok", out["protocol"]
    assert not out["decision"].startswith(("INVALID", "INCOMPLETE")), out["decision"]
    assert str(C.TINY_IN_RANGE["s3"][0]) in next(iter(res["tiny"]["s3"]["base"].values()))
    assert set(res["tiny"]["s3"]["base"]) == {str(s) for s in C.TINY_SEEDS}
    json.dumps(out, default=str)


def test_g4_ignores_pilot_seeds():
    res = passing_results()
    blk = tiny_block(0.30, 0.55, C.G4_KHOP_K)
    pilot = tiny_block(0.30, 0.10, C.G4_KHOP_K)              # loop far behind on pilot seeds
    for arm in ("base", "loop"):
        for s in C.S3_PILOT_SEEDS:
            blk[arm][str(s)] = pilot[arm][str(C.TINY_SEEDS[0])]
    res["tiny"] = {"khop": blk}
    g4 = decide(res)["gates"]["G4"]
    assert g4["verdict"] == "pass"
    assert all(c["n_pairs"] == len(C.TINY_SEEDS) for c in g4["comparisons"])


def test_v111_directional_holm_loss_cannot_relax_bar_for_other_probe():
    from cloop.stats import paired_t
    res = passing_results()
    n = len(C.TINY_SEEDS)
    # Build s3@2048 with +5.7 pts, unlooped mode seen (>= 0.75), and two-sided paired_p in (0.0167, 0.025)
    base_s3 = [0.85 if i == 0 else 0.45 for i in range(n)]
    diffs_s3 = [0.167 if i % 2 == 0 else -0.053 for i in range(n)]
    loop_s3 = [b + d for b, d in zip(base_s3, diffs_s3)]
    _, _, p_s3 = paired_t(loop_s3, base_s3)
    assert C.G4_ALPHA / 3.0 < p_s3 < C.G4_ALPHA / 2.0, p_s3
    for i, sd in enumerate(map(str, C.TINY_SEEDS)):
        res["tiny"]["khop"]["loop"][sd]["8"]["6"] = res["tiny"]["khop"]["base"][sd]["6"] - 0.25
        res["tiny"]["khop"]["loop"][sd]["8"]["8"] = res["tiny"]["khop"]["base"][sd]["8"] + (0.001 if i % 2 == 0 else -0.001)
        res["tiny"]["s3"]["base"][sd]["2048"] = base_s3[i]
        res["tiny"]["s3"]["loop"][sd]["8"]["2048"] = loop_s3[i]
    g4 = decide(res)["gates"]["G4"]
    s3_c = next(c for c in g4["comparisons"] if c["probe"] == "s3")
    assert s3_c["unlooped_mode_seen"]
    assert g4["verdict"] == "neither" and not g4["passed_on"]


def test_v111_missing_run_steps_is_incomplete():
    res = with_long(passing_results(), gap=-0.012)
    del res["c24_long"]["43"]["steps"]
    out = decide(res)
    assert out["protocol"]["status"] == "missing"
    assert "c24_long[43].steps" in out["protocol"]["missing"]
    assert out["decision"].startswith("INCOMPLETE")


def test_v111_selection_seeds_do_not_leak_into_g1_or_g5():
    res = with_long(passing_results(), gap=0.0, zs_gain=0.06)
    res["l_param"]["42"] = dict(res["l_param"]["43"], spike_abort=True)
    res["zero_shot"]["c24"]["41"] = {"1": 0.05}
    res["zero_shot"]["c24"]["42"] = {"1": 0.05}
    out = decide(res)
    assert out["gates"]["G1"]["verdict"] == "pass"
    assert out["gates"]["G5"]["zero_shot_probe_counts"] is True
    assert out["decision"].startswith("ADOPT")


def test_v111_g4_fails_closed_when_fewer_than_8_tiny_seeds():
    res = passing_results()
    keep = {str(s) for s in C.TINY_SEEDS[:3]}
    for pr in ("khop", "s3"):
        for arm in ("base", "loop"):
            res["tiny"][pr][arm] = {k: v for k, v in res["tiny"][pr][arm].items() if k in keep}
    out = decide(res)
    assert out["gates"]["G4"]["verdict"] == "not run"
    assert out["decision"].startswith("INCOMPLETE")

