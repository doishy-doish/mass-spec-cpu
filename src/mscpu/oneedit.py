"""oneedit.py -- 1-edit enzymatic expansion for thin pools (N13).
For <25-candidate molecules, generate +-biotrans analogs off top
modified-cosine train cousins, feed through the same IOKR+physics ranker.
Deltas: CH2/O/H2/H2O/CO/hexose. Expansion capped at 10/mol.
"""
EDITS = [14.01565, 15.994915, 2.01565, 18.010565, 27.994915, 162.052823]

def expand_mass(m, cap=10):
    out = []
    for d in EDITS:
        out += [m + d, m - d]
    return out[:cap]
