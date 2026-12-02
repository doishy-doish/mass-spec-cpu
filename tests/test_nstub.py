"""Unit tests for nstub (N3/N5/LIB_TAU/fp_neural stubs, default-OFF).

Runs under the gates task (pytest tests/, no data, no engine).
"""

import sys
sys.path.insert(0, "src")

from mscpu.nstub import parse_stub_flags, libtau_wouldgate


def test_parse_empty_is_all_off():
    f = parse_stub_flags("")
    assert f == {"lib_tau": 0.0, "prune": "", "fp_neural": False}
    f = parse_stub_flags("-n50q1")
    assert f["lib_tau"] == 0.0 and f["prune"] == "" and not f["fp_neural"]


def test_parse_libtau():
    f = parse_stub_flags("-probe-libtau09")
    assert abs(f["lib_tau"] - 0.9) < 1e-12
    f = parse_stub_flags("libtau00")
    assert f["lib_tau"] == 0.0


def test_parse_prune_modes():
    assert parse_stub_flags("-x-prunewin")["prune"] == "window"
    assert parse_stub_flags("-x-prunefull")["prune"] == "full"


def test_parse_fpneural():
    assert parse_stub_flags("-x-fpneural")["fp_neural"] is True


def test_wouldgate_off_by_default():
    assert libtau_wouldgate([0.99], ["a"], "a", 0.0) == 0


def test_wouldgate_fires_and_misses():
    assert libtau_wouldgate([0.2, 0.95, 0.1], ["a", "b", "c"], "b", 0.9) == 1
    assert libtau_wouldgate([0.2, 0.5, 0.1], ["a", "b", "c"], "b", 0.9) == 0


def test_wouldgate_malformed_is_zero():
    assert libtau_wouldgate(None, ["a"], "a", 0.9) == 0
    assert libtau_wouldgate([0.9], [], "a", 0.9) == 0
    assert libtau_wouldgate(["nan-x"], ["a"], "a", 0.9) == 0
