"""The planning numbers must match the C-Loop test plan doc."""

from cloop.arm_table import arm_rows, budget, markdown

DOC = {  # (shape, arm): (layout, params %, training compute, activations, decode R=4, decode R=8)
    ("L12", "L-param"): ("DDWD . DDWD . DDWD", 100, 1.61, 1.33, 2.00, 3.33),
    ("L12", "L-compute"): ("D . DDWD . D", 50, 1.11, 0.83, 1.50, 2.83),
    ("L16", "L-param"): ("DDWDDD . WDDD . WDDDWD", 100, 1.46, 1.25, 1.75, 2.75),
    ("L16", "L-compute"): ("DD . WDDD . WD", 50, 0.96, 0.75, 1.25, 2.25),
    ("L24", "L-param"): ("DDWDDDWDDD . WDDD . WDDDWDDDWD", 100, 1.31, 1.17, 1.50, 2.17),
    ("L24", "L-compute"): ("DDWDDD . WDDD . WDDDWD", 67, 0.97, 0.83, 1.17, 1.83),
}


def test_arm_table_matches_the_doc():
    rows = {(r["shape"], r["arm"]): r for r in arm_rows()}
    for key, (layout, pct, train, act, d4, d8) in DOC.items():
        r = rows[key]
        assert r["layout"] == layout
        assert round(100 * r["params_frac"]) == pct
        assert (round(r["train"], 2), round(r["train_act"], 2)) == (train, act)
        assert (round(r["decode_R4"], 2), round(r["decode_R8"], 2)) == (d4, d8)
    assert round(rows[("L12", "C24")]["params_M"], 1) == 22.9
    assert round(rows[("L24", "C24")]["params_M"], 1) == 24.6
    millions = {key: round(rows[key]["params_M"], 1) for key in DOC}
    assert millions == {("L12", "L-param"): 22.9, ("L12", "L-compute"): 11.4,
                        ("L16", "L-param"): 22.9, ("L16", "L-compute"): 11.5,
                        ("L24", "L-param"): 24.6, ("L24", "L-compute"): 16.4}


def test_budget_matches_the_doc():
    b = budget(arm_rows())
    assert [round(b[s]["stage2"], 2) for s in ("L12", "L16", "L24")] == [13.28, 12.21, 11.47]
    assert [round(b[s]["stage3"], 2) for s in ("L12", "L16", "L24")] == [3.22, 2.92, 2.61]
    assert [round(b[s]["total_before_stage3"], 1) for s in ("L12", "L16", "L24")] == [18.3, 17.2, 16.5]
    assert [round(b[s]["total_everything"], 1) for s in ("L12", "L16", "L24")] == [25.1, 23.6, 22.4]
    assert [round(b[s]["c24_long_tokens"], 2) for s in ("L12", "L16", "L24")] == [1.61, 1.46, 1.31]


def test_block_estimate_is_within_5_percent_of_measured_c24_l12():
    from cloop import config as C
    est = next(r["params_M"] for r in arm_rows() if r["shape"] == "L12" and r["arm"] == "C24") * 1e6
    measured = C.C24_MEASURED_NON_EMBEDDING["L12"]
    assert 0.95 < est / measured < 1.0                     # 22.87M vs 23.81M: the estimate is low
    assert "23.81M" in markdown()
