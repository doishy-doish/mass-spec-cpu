"""lambdamart.py -- histogram LambdaMART stump tables, numpy inference (N7).
Training offline; kernel inference: vectorized tree walk over
(feat_idx, thresh, left, right, leaf_val) int/float tables.
Delta-MRR@25 pairwise swap gradients at train time.
"""
try:
    import numpy as _np
except Exception:
    _np = None

def predict_trees(X, feat_idx, thresh, left, right, leaf):
    assert _np is not None
    n = X.shape[0]
    out = _np.zeros(n)
    # single-tree walk per tree block; blocks concatenated along axis 0 of tables
    # tables: lists per tree of arrays; here flat single-tree form for the stub
    node = _np.zeros(n, dtype=_np.int64)
    # bounded walk (depth <= 8)
    for _ in range(8):
        go_right = X[_np.arange(n), feat_idx[node]] > thresh[node]
        nxt = _np.where(go_right, right[node], left[node])
        done = nxt < 0
        out += _np.where(done, leaf[node], 0.0)
        node = _np.where(done, 0, nxt)
        if bool(done.all()):
            break
    return out
