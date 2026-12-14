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
    assert len(got) == 3, "violations=%r want 3" % (got,)


def test_validate_hardened():
    # V6: official score() validation + validator-strict extras.
    assert M.validate_submission([]) != [], "empty file must fail"
    assert M.validate_submission([("m1", "")]) != [], "0 guesses must fail"
    assert M.validate_submission([("m1", "CCO;")]) != [], "trailing ';' must fail"
    assert M.validate_submission([("m1", "CCO;;CCC")]) != [], "';;' must fail"
    assert M.validate_submission([("m1", "nan")]) != [], "NA token must fail"
    assert M.validate_submission([("m1", float("nan"))]) != [], "NaN cell must fail"
    assert M.validate_submission([("m1", None)]) != [], "None cell must fail"
    assert M.validate_submission([("m1", "CCO;CCO")]) != [], "dup in-row must fail"
    assert M.validate_submission([("m1", "CCO;CCC")]) == [], "clean row must pass"


def test_official_verbatim():
    # E92 differential matrix: official strips empties only; dups/invalids
    # consume slots; first canon-match wins 1/rank; cap k=25.
    O = M.reciprocal_rank_official
    gate = lambda g: not g.startswith("INVALID")
    assert O("AAA", "AAA;BBB;CCC", gate=gate) == 1.0, "clean truth@1"
    assert O("CCC", "AAA;BBB;CCC", gate=gate) == 1.0 / 3, "truth@3"
    assert O("AAA", ";AAA;BBB", gate=gate) == 1.0, "empty stripped, not consuming"
    assert O("AAA", "BBB;BBB;AAA", gate=gate) == 1.0 / 3, "dup decoy consumes"
    assert O("AAA", "AAA;AAA", gate=gate) == 1.0, "dup of truth, first match wins"
    assert O("AAA", "INVALID_X;AAA", gate=gate) == 0.5, "invalid consumes, gate skips"
    assert O("AAA", ";BBB;BBB;INVALID_X;AAA", gate=gate) == 0.25, "mixed case"
    deep = ";".join(["D"] * 25 + ["AAA"])
    assert O("AAA", deep, gate=gate) == 0.0, "truth past k=25"
    assert O("AAA", "BBB;CCC", gate=gate) == 0.0, "truth absent"
    assert O("AAA", "", gate=gate) == 0.0, "empty cell"
    assert O("", "AAA;BBB", gate=gate) == 0.0, "no truth"
    # legacy and board reference points (documents the half-wrong directions)
    assert M.reciprocal_rank("AAA", ["", "AAA", "BBB"]) == 1.0, "legacy matches official on empties"
    assert M.reciprocal_rank_board("AAA", ["", "AAA", "BBB"]) == 0.5, "board wrong on empties"
    assert M.reciprocal_rank("AAA", ["BBB", "BBB", "AAA"]) == 0.5, "legacy wrong on dups"
    assert M.reciprocal_rank_board("AAA", ["BBB", "BBB", "AAA"]) == 1.0 / 3, "board matches official on dups"
