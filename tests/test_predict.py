"""Aggregation + submission-format tests (no engine, no data files)."""
from mscpu.metric import validate_submission
from mscpu.predict import aggregate, aggregate_rrf


def test_aggregate_sums_reciprocal_rank():
    top = aggregate([["a", "b"], ["b", "c"]], k=3)
    assert top == ["b", "a", "c"], "aggregate=%r (b: 1/2+1.0=1.5 > a: 1.0 > c: 0.5)" % (top,)  # b: 1/2+1.0=1.5 > a: 1.0 > c: 0.5


def test_aggregate_dedupes_within_list():
    top = aggregate([["a", "a", "b"]], k=2)
    assert top == ["a", "b"], "dedupe=%r" % (top,)


def test_aggregate_rrf_single_equals_order_and_fuses():
    # S=1 monotonic in rank; S=2 agreeing keeps winner.
    assert aggregate_rrf([["a", "b", "c"]]) == ["a", "b", "c"], "rrf single must keep order"
    assert aggregate_rrf([["a", "b"], ["a", "c"]])[0] == "a", "rrf agree-winner"
    assert aggregate_rrf([]) == [], "rrf empty"
    assert aggregate_rrf([["a", "a", "b"]], k=2) == ["a", "b"], "rrf dedupe"


def test_submission_format_ok():
    rows = [["m_1", ";".join(["SMI%02d" % i for i in range(25)])], ["m_2", "CCC;CC"]]
    assert validate_submission(rows) == [], "valid rows flagged: %r" % (validate_submission(rows),)


def test_submission_format_rejects():
    got1 = validate_submission([["m_1", ";".join(["CCO"] * 26)]])
    assert got1 != [], ">25 cells must fail"
    got2 = validate_submission([["m_1", "CCO"], ["m_1", "CCC"]])
    assert got2 != [], "dup mol ids must fail: %r" % (got2,)
