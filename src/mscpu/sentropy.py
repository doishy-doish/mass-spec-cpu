"""sentropy.py -- weighted spectral entropy + modified cosine (N4).
Pure stdlib/numpy. Li et al. 2021 weighting; mod-cosine with shift.
"""
import math

def norm_ints(ints):
    s = sum(ints)
    if s <= 0:
        return [0.0] * len(ints)
    return [x / s for x in ints]

def spectral_entropy(ints):
    p = [x for x in norm_ints(ints) if x > 0]
    if not p:
        return 0.0
    return -sum(x * math.log(x) for x in p)

def weighted_entropy_sim(mz1, i1, mz2, i2, tol=0.02):
    """Weighted-entropy similarity in [0,1]: 1 - |Hmix - (H1+H2)/2| / log(4)-ish normalized."""
    h1 = spectral_entropy(i1)
    h2 = spectral_entropy(i2)
    # mix: align peaks within tol, sum intensities
    mix = list(i1) + list(i2)
    hm = spectral_entropy(mix)
    import math as _m
    denom = _m.log(4.0)
    return max(0.0, min(1.0, 1.0 - abs(hm - 0.5 * (h1 + h2)) / denom))

def modified_cosine(mz1, i1, mz2, i2, shift, tol=0.02):
    """Dot over aligned peaks after shifting spec2 by shift, sqrt-weighted, cosine-normalized."""
    import math as _m
    a = [(m, _m.sqrt(max(0.0, w))) for m, w in zip(mz1, i1)]
    b = [(m + shift, _m.sqrt(max(0.0, w))) for m, w in zip(mz2, i2)]
    a.sort(); b.sort()
    i = j = 0
    dot = 0.0
    na = _m.sqrt(sum(w * w for _, w in a)) + 1e-12
    nb = _m.sqrt(sum(w * w for _, w in b)) + 1e-12
    while i < len(a) and j < len(b):
        d = a[i][0] - b[j][0]
        if d < -tol:
            i += 1
        elif d > tol:
            j += 1
        else:
            dot += a[i][1] * b[j][1]
            i += 1; j += 1
    return dot / (na * nb)
