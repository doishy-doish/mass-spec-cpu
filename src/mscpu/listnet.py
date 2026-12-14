"""listnet.py -- margin-gated ListNet MLP reranker, pure numpy (N6).
in -> 32 -> 1, softmax ListNet loss over each molecule's candidate list.
Features per row: physics + IOKR + NP + entropy + relative (z, val-max, margin).
Export: W1 (in x 32), b1 (32,), W2 (32,), b2 scalar as float32 arrays.
"""
try:
    import numpy as _np
except Exception:
    _np = None

def forward(X, W1, b1, W2, b2):
    assert _np is not None
    H = _np.maximum(0, X @ W1 + b1)
    return (H @ W2 + b2).ravel()

def listnet_loss(scores, y):
    assert _np is not None
    e = _np.exp(scores - scores.max())
    p = e / e.sum()
    yt = y / (y.sum() + 1e-12)
    return float(-(yt * _np.log(p + 1e-12)).sum())
