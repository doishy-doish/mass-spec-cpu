"""iokr.py -- closed-form IOKR forward (spectrum -> fingerprint) (N3).
CPU-only, numpy at runtime; tables (W float16 zstd) built offline.
This module: streaming accumulate + solve + inference. No torch.
Phi: (N x D) spectral features; Psi: (N x F) WL-2 TF-IDF fingerprints.
W = solve(Phi.T @ Phi + lam*I, Phi.T @ Psi); score = cosine(Phi_q @ W, Psi_c).
"""
try:
    import numpy as _np
except Exception:
    _np = None

def accumulate(Phi_iter, Psi_iter, D, F, lam=1.0):
    assert _np is not None
    FtF = _np.zeros((D, D), dtype=_np.float64)
    FtP = _np.zeros((D, F), dtype=_np.float64)
    for Phi, Psi in zip(Phi_iter, Psi_iter):
        FtF += Phi.T @ Phi
        FtP += Phi.T @ Psi
    FtF += lam * _np.eye(D)
    return FtF, FtP

def solve(FtF, FtP):
    assert _np is not None
    return _np.linalg.solve(FtF, FtP)

def predict(Phi_q, W):
    assert _np is not None
    return Phi_q @ W

def cosine(a, b):
    assert _np is not None
    na = _np.linalg.norm(a, axis=-1, keepdims=True) + 1e-12
    nb = _np.linalg.norm(b, axis=-1, keepdims=True) + 1e-12
    return (a @ b.T) / (na * nb.T)
