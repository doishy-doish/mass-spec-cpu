"""VAL2X board-proxy grading tests (stdlib-only, no data files).

Covers M.val2x_fuse_rrf (order, dedup, empties, empty input) and
M.val2x_grade_molecule (accepting rr_all, official rr25 cells, violations).
Runs on the GH runner (pytest gate) and in pyodide (stdlib-only).
"""
import sys
sys.path.insert(0, "src")
from mscpu import metric as M


def _eq(got, want, why, tol=1e-12):
    assert abs(float(got) - float(want)) <= tol, "%s: got=%r want=%r" % (why, got, want)


def test_fuse_basic_order():
    fused = M.val2x_fuse_rrf([["a", "b", "c"], ["b", "a", "d"]])
    assert fused[0] == "a" and fused[1] == "b", "fuse-order: got=%r want a,b first" % (fused[:3],)
    assert len(fused) == 4, "fuse-union: got=%d want=4 fused=%r" % (len(fused), fused)


def test_fuse_dedup_empties():
    fused = M.val2x_fuse_rrf([["a", "a", "", None, "b"], ["b", "b"]])
    assert set(fused) == {"a", "b"} and len(fused) == 2, "fuse-dedup: got=%r" % (fused,)
    assert M.val2x_fuse_rrf([]) == [], "fuse-empty: got=%r" % (M.val2x_fuse_rrf([]),)
    assert M.val2x_fuse_rrf([[]]) == [], "fuse-empty-lists: got=%r" % (M.val2x_fuse_rrf([[]]),)


def test_grade_clean_hit():
    smi = {"AAA": "C1", "BBB": "C2", "CCC": "C3"}
    g = M.val2x_grade_molecule("AAA", ["AAA", "BBB", "CCC"], smi, {})
    _eq(g["rr_all"], 1.0, "grade-rr_all@1")
    _eq(g["rr25"], 1.0, "grade-rr25@1")
    assert g["cell"] == "C1;C2;C3", "grade-cell: got=%r" % (g["cell"],)
    assert g["violations"] == [], "grade-viol: got=%r" % (g["violations"],)


def test_grade_depth_and_absent():
    smi = {"D%02d" % i: "S%d" % i for i in range(30)}
    smi["AAA"] = "TA"
    fused = ["D%02d" % i for i in range(5)] + ["AAA"]
    g = M.val2x_grade_molecule("AAA", fused, smi, {})
    _eq(g["rr_all"], 1.0 / 6, "grade-rr_all@6")
    _eq(g["rr25"], 1.0 / 6, "grade-rr25@6")
    assert len(g["cell"].split(";")) <= 25, "grade-cell-cap: got=%d" % len(g["cell"].split(";"))
    g2 = M.val2x_grade_molecule("ZZZ", ["AAA", "BBB"], {"AAA": "C1", "BBB": "C2"}, {})
    _eq(g2["rr_all"], 0.0, "grade-absent-all")
    _eq(g2["rr25"], 0.0, "grade-absent-25")
    g3 = M.val2x_grade_molecule("AAA", [], {}, {})
    _eq(g3["rr_all"], 0.0, "grade-empty-all")
    assert g3["cell"] == "", "grade-empty-cell: got=%r" % (g3["cell"],)


def test_grade_dup_decoy_consumes():
    # official semantics: duplicate decoy SMILES consume rank slots
    smi = {"AAA": "TA", "B1": "DUP", "B2": "DUP"}
    g = M.val2x_grade_molecule("AAA", ["B1", "B2", "AAA"], smi, {})
    _eq(g["rr25"], 1.0 / 3, "grade-dup-consuming: cell=%r" % (g["cell"],))


def test_grade_stress_shape():
    import random as _r
    import time as _t
    rng = _r.Random(20261203)
    t0 = _t.time()
    n = 0
    for _ in range(400):
        keys = ["K%d" % rng.randrange(5000) for _ in range(rng.randrange(1, 6))]
        fused = M.val2x_fuse_rrf([keys])
        smi = {k: "S" + k for k in fused}
        g = M.val2x_grade_molecule(rng.choice(keys), fused, smi, {})
        assert 0.0 <= g["rr_all"] <= 1.0, "stress-range: got=%r" % (g["rr_all"],)
        n += 1
    wall = _t.time() - t0
    assert wall < 10.0, "stress-wall: %.2fs over 10s tripwire" % wall
    assert n == 400, "stress-count: got=%d" % n
