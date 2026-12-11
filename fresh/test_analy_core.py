"""Tests for analy_core. Every assert carries a first-diff message (GATE 0d).
Run: python -m pytest test_analy_core.py (runner) or via Pyodide (worker check).
"""
from analy_core import parse_formula, exact_mass, dbe, valence_ok, adduct_mz, ppm


def test_parse_caffeine():
    got = parse_formula("C8H10N4O2")
    assert got == {"C": 8, "H": 10, "N": 4, "O": 2}, f"parse mismatch: {got}"


def test_parse_two_letter():
    got = parse_formula("C6H4Cl2")
    assert got == {"C": 6, "H": 4, "Cl": 2}, f"two-letter parse: {got}"


def test_parse_rejects():
    for bad in ["c8h10", "C8H-10", "", "C8X2", "8C", "C0"]:
        try:
            parse_formula(bad)
        except ValueError:
            continue
        raise AssertionError(f"should have rejected {bad!r}")


def test_exact_mass_caffeine():
    m = exact_mass(parse_formula("C8H10N4O2"))
    assert abs(m - 194.080376) < 1e-3, f"caffeine mass {m}"


def test_dbe_values():
    assert dbe(parse_formula("C8H10N4O2")) == 6.0, "caffeine DBE must be 6"
    assert dbe(parse_formula("C6H6")) == 4.0, "benzene DBE must be 4"
    assert dbe(parse_formula("CH4")) == 0.0, "methane DBE must be 0"
    assert dbe(parse_formula("C6H4Cl2")) == 4.0, f"dichlorobenzene DBE, got {dbe(parse_formula('C6H4Cl2'))}"


def test_valence_ok():
    assert valence_ok(parse_formula("C8H10N4O2")), "caffeine feasible"
    assert valence_ok(parse_formula("CH4")), "methane feasible"
    assert not valence_ok(parse_formula("CH5")), "CH5 infeasible"
    assert not valence_ok(parse_formula("C2H8")), "C2H8 infeasible"


def test_adduct_mz():
    m = 194.080376
    assert abs(adduct_mz(m, "[M+H]+") - (m + 1.007276)) < 1e-6, "proton adduct"
    try:
        adduct_mz(m, "[M+XYZ]+")
    except ValueError:
        pass
    else:
        raise AssertionError("unknown adduct must raise")


def test_ppm():
    assert abs(ppm(100.001, 100.0) - 10.0) < 1e-9, f"ppm math: {ppm(100.001, 100.0)}"
