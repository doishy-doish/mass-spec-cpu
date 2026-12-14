"""transductive.py -- 1-hop analog belief propagation across test mols (N12).
All-pairs modified cosine on test spectra; boost candidate pairs (cA, cB)
whose formula delta matches biotransformation DELTAS and WL-2 >= 0.65.
"""
DELTAS = {"CH2": 14.01565, "O": 15.994915, "H2": 2.01565, "H2O": 18.010565,
          "CO": 27.994915, "hexose": 162.052823}

def delta_match(dm, tol=0.02):
    return [k for k, v in DELTAS.items() if abs(dm - v) <= tol]
