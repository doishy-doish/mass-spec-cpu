"""iokr_rev.py -- IOKR-reverse (structure -> spectrum) + fuse (N5).
Same closed-form as forward with roles swapped:
Wrev = solve(Psi.T @ Psi + mu*I, Psi.T @ Phi).
Fuse: 0.5*cos_fwd + 0.5*cos_rev (weights fit on IK14-disjoint CV).
"""
try:
    import numpy as _np
except Exception:
    _np = None

def solve_rev(Psi, Phi, mu=1.0):
    assert _np is not None
    G = Psi.T @ Psi + mu * _np.eye(Psi.shape[1])
    return _np.linalg.solve(G, Psi.T @ Phi)

def fuse_scores(s_fwd, s_rev, w=0.5):
    return [(w * a + (1.0 - w) * b) for a, b in zip(s_fwd, s_rev)]
