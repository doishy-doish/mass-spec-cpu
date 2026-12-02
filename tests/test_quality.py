"""quality tests: Tanimoto lens (test-side, never retrieval)."""
import sys
sys.path.insert(0, "src")
from mscpu import quality as Q


def test_morgan_deterministic_and_sized():
    a = Q.morgan_bits("CCO")
    b = Q.morgan_bits("CCO")
    assert a == b, "morgan must be deterministic"
    assert len(a) == 32, "fingerprint len=%d want 32" % len(a)
    assert any(w != 0 for w in a), "CCO fingerprint all-zero"
    assert Q.morgan_bits("") == [0] * 32, "empty smiles must be zero vec"


def test_tanimoto_self_one_empty_zero():
    a = Q.morgan_bits("CCO")
    t = Q.tanimoto(a, a)
    assert abs(t - 1.0) < 1e-12, "self-tanimoto=%r want 1" % (t,)
    z = [0] * 32
    assert Q.tanimoto(z, z) == 0.0, "empty/empty must be 0"


def test_similar_outscores_distant():
    cco = Q.morgan_bits("CCO")
    ccc = Q.morgan_bits("CCC")
    benz = Q.morgan_bits("c1ccccc1")
    s_sim = Q.tanimoto(cco, ccc)
    s_far = Q.tanimoto(cco, benz)
    assert s_sim > s_far, "similar=%r far=%r (alcohol pair must win)" % (s_sim, s_far)


def test_row_and_summary():
    row = Q.tanimoto_row(["CCO", "CCC"], "CCO")
    assert row[0] == 1.0 and 0.0 <= row[1] <= 1.0, "row=%r" % (row,)
    assert Q.tanimoto_row(["CCO"], "") == [0.0], "empty query row"
    s = Q.quality_summary({"q1": ["CCO", "CCC"], "q2": ["CCC"]},
                          {"q1": "CCO", "q2": "CCC"})
    assert s["n"] == 2, "summary n=%r" % (s.get("n"),)
    assert abs(s["mean_top1"] - 1.0) < 1e-12, "mean_top1=%r" % (s.get("mean_top1"),)
    assert s["mean_best"] >= s["mean_top1"], "best=%r top1=%r" % (
        s.get("mean_best"), s.get("mean_top1"))
    assert Q.quality_summary({}, {})["n"] == 0, "empty summary"
