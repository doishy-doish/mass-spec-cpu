import sys
sys.path.insert(0, "src")
from mscpu import metric as M


def test_rr():
    assert M.reciprocal_rank("A", ["A", "B"]) == 1, "rank1"
    assert M.reciprocal_rank("B", ["A", "B"]) == 0.5, "rank2"
    assert M.reciprocal_rank("Q", ["A", "B"]) == 0, "absent must be 0, got %r" % (
        M.reciprocal_rank("Q", ["A", "B"]),)
    assert M.reciprocal_rank("B", ["A", "A", "B"]) == 0.5, "dupes collapse"
    assert M.reciprocal_rank("B", [None, "A", "B"]) == 0.5, "None slots skipped"
    keys = ["K%d" % i for i in range(24)]
    assert M.reciprocal_rank("Z", keys + ["Z"]) == 1 / 25, "rank25 boundary"
    assert M.reciprocal_rank("Z", keys + ["K24", "Z"]) == 0, \
        "past-25 must be 0 (board rule), got %r" % (
            M.reciprocal_rank("Z", keys + ["K24", "Z"]),)


def test_mrr():
    got = M.mrr_at_k({"m1": "A", "m2": "B"}, {"m1": ["A"], "m2": ["C", "B"]})
    assert abs(got - 0.75) < 1e-12, "mrr=%r want 0.75" % (got,)


def test_validate():
    rows = [("m1", "a"), ("m1", "b"), ("m2", ";".join(["x"] * 26))]
    got = M.validate_submission(rows)
    assert len(got) == 2, "violations=%r want 2" % (got,)
