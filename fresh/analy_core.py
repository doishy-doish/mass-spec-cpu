"""analy_core — fresh in-house analytical core (FRESH-1).
Stdlib only. No numpy, no RDKit, no torch. Everything here runs anywhere
CPython 3.10+ runs, so the runner needs only the code itself (one download)
plus data files. Model weights stay external.
Covers the formula-plane primitives the whole stack stands on:
exact mass, DBE, valence feasibility, adduct shifts, ppm math.
"""
from __future__ import annotations

# Monoisotopic masses (IUPAC, 6dp is plenty for ppm work at these masses).
MASS = {
    "C": 12.0,
    "H": 1.007825,
    "N": 14.003074,
    "O": 15.994915,
    "F": 18.998403,
    "P": 30.973762,
    "S": 31.972071,
    "Cl": 34.968853,
    "Br": 78.918338,
    "I": 126.904472,
    "Na": 22.989770,
    "K": 38.963708,
}

# Max valence per element for feasibility checks (organic MS scope).
VALENCE = {
    "C": 4, "H": 1, "N": 3, "O": 2, "F": 1, "P": 5,
    "S": 6, "Cl": 1, "Br": 1, "I": 1, "Na": 1, "K": 1,
}

PROTON = 1.007276  # H+ with electron mass removed (adduct math)
ELECTRON = 0.000549


def parse_formula(formula: str) -> dict:
    """'C8H10N4O2' -> {'C': 8, 'H': 10, 'N': 4, 'O': 2}. Raises on junk."""
    out: dict = {}
    i, n = 0, len(formula)
    while i < n:
        if not formula[i].isupper():
            raise ValueError(f"bad formula at {i}: {formula!r}")
        el = formula[i]
        i += 1
        if i < n and formula[i].islower():
            el += formula[i]
            i += 1
        if el not in MASS:
            raise ValueError(f"unsupported element {el!r} in {formula!r}")
        j = i
        while j < n and formula[j].isdigit():
            j += 1
        count = int(formula[i:j]) if j > i else 1
        if count <= 0:
            raise ValueError(f"non-positive count in {formula!r}")
        out[el] = out.get(el, 0) + count
        i = j
    if not out:
        raise ValueError(f"empty formula {formula!r}")
    return out


def exact_mass(comp: dict) -> float:
    """Monoisotopic neutral mass from a parsed composition."""
    total = 0.0
    for el, c in comp.items():
        total += MASS[el] * c
    return total


def dbe(comp: dict) -> float:
    """Double-bond equivalents. Halogens count as H; Na/K count as H (M+)."""
    c = comp.get("C", 0)
    h = comp.get("H", 0) + comp.get("F", 0) + comp.get("Cl", 0) \
        + comp.get("Br", 0) + comp.get("I", 0) \
        + comp.get("Na", 0) + comp.get("K", 0)
    n = comp.get("N", 0) + comp.get("P", 0)
    return c - h / 2.0 + n / 2.0 + 1.0


def valence_ok(comp: dict) -> bool:
    """Necessary (not sufficient) valence feasibility for a connected graph.
    H-like (terminal) count must fit the saturated-acyclic budget:
    maxH = 2 + sum((v - 2) * cnt) over heavy (non-terminal) elements.
    """
    h_like = sum(cnt for el, cnt in comp.items()
                 if el in ("H", "F", "Cl", "Br", "I", "Na", "K"))
    heavies = {el: cnt for el, cnt in comp.items()
               if el not in ("H", "F", "Cl", "Br", "I", "Na", "K")}
    if not heavies:
        return False
    # parity: sum of all stubs must be even (handshaking); use max valence
    if sum(VALENCE[el] * cnt for el, cnt in comp.items()) % 2:
        return False
    max_h = 2 + sum((VALENCE[el] - 2) * cnt for el, cnt in heavies.items())
    return h_like <= max_h


def adduct_mz(neutral_mass: float, adduct: str) -> float:
    """Precursor m/z for common adducts. Raises on unknown adduct."""
    table = {
        "[M+H]+": neutral_mass + PROTON,
        "[M+Na]+": neutral_mass + MASS["Na"] - ELECTRON,
        "[M+K]+": neutral_mass + MASS["K"] - ELECTRON,
        "[M-H]-": neutral_mass - PROTON,
        "[M]-": neutral_mass + ELECTRON,  # radical anion approx
    }
    if adduct not in table:
        raise ValueError(f"unknown adduct {adduct!r}")
    return table[adduct]


def ppm(obs: float, theo: float) -> float:
    """(obs - theo)/theo * 1e6."""
    return (obs - theo) / theo * 1e6
