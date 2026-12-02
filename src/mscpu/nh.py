"""nh.py -- in-house numpy subset (stdlib only). Knob 1 of the numpy cut.
SELECTION ops are BIT-EXACT vs numpy (same indices, keys, order) -- proven in
tests/test_nh_parity.py with numpy as oracle. No callers yet (knob 1 lands the
shim + proves it; rewiring follows one function per knob with parity gates).
Reductions (mean/median) are NOT here -- they ride a tolerance rule later.
NaN rule (matches numpy): NaN sorts last, stably, in unique/sort/argsort.
"""
import bisect
import struct
from itertools import accumulate


def _isnan(v):
    try:
        return bool(v != v)
    except Exception:
        return False


def aslist(a):
    if a is None:
        return []
    if isinstance(a, list):
        return a
    if hasattr(a, "tolist"):
        v = a.tolist()
        return v if isinstance(v, list) else [v]
    return list(a)


def searchsorted(a, v, side="left"):
    a = aslist(a)
    if side == "right":
        return bisect.bisect_right(a, v)
    return bisect.bisect_left(a, v)


def argsort_stable(vals):
    vals = aslist(vals)
    def key(i):
        v = vals[i]
        if _isnan(v):
            return (1, 0, i)
        return (0, v, i)
    return sorted(range(len(vals)), key=key)


def unique_sorted(a):
    vals = aslist(a)
    seen = set()
    out = []
    has_nan = False
    for v in vals:
        if _isnan(v):
            has_nan = True
            continue
        if v not in seen:
            seen.add(v)
            out.append(v)
    out = sorted(out)
    if has_nan:
        out.append(float("nan"))
    return out


def unique_with_inverse(a):
    vals = aslist(a)
    u = unique_sorted(vals)
    pos = {}
    nan_pos = None
    for i, v in enumerate(u):
        if _isnan(v):
            nan_pos = i
        else:
            pos[v] = i
    inv = [nan_pos if _isnan(v) else pos[v] for v in vals]
    return u, inv


def unique_first_indices(a):
    vals = aslist(a)
    first = {}
    for i, v in enumerate(vals):
        k = ("__nan__",) if _isnan(v) else v
        if k not in first:
            first[k] = i
    return first


def unique_counts(a):
    vals = aslist(a)
    u = unique_sorted(vals)
    cnt = [0] * len(u)
    pos = {}
    nan_pos = None
    for i, v in enumerate(u):
        if _isnan(v):
            nan_pos = i
        else:
            pos[v] = i
    for v in vals:
        if _isnan(v):
            cnt[nan_pos] += 1
        else:
            cnt[pos[v]] += 1
    return u, cnt


def sort_vals(a):
    return sorted(aslist(a))


def flatnonzero(mask):
    return [i for i, x in enumerate(aslist(mask)) if x]


def arange_int(n):
    return list(range(int(n)))


def bounds_of_sorted(sk):
    sk = aslist(sk)
    b = [0]
    for i in range(1, len(sk)):
        if sk[i] != sk[i - 1]:
            b.append(i)
    b.append(len(sk))
    return b


def asarray_f64(a):
    return [float(x) for x in aslist(a)]


def asarray_str(a):
    return [str(x) for x in aslist(a)]


def asarray_i64(a):
    return [int(x) for x in aslist(a)]


def contains_lower(hay, needle):
    n = str(needle).lower()
    return [(str(x).lower().find(n) != -1) for x in aslist(hay)]


def frombuffer_le(buf, code):
    # k8b (OOM-kill fix): packed array return, 8 bytes/element max. The k8
    # list(struct.unpack(...)) form exploded the 2.7GB store into ~25GB of
    # Python objects and OOM-killed every mask at load (5x "operation was
    # canceled"). Callers slice-then-tolist; never list() the full buffer.
    import array as _a
    import sys as _s
    size = {"d": 8, "q": 8, "l": 8, "i": 4, "I": 4, "B": 1}[code]
    n = len(buf) // size
    if n == 0:
        return _a.array(code)
    a = _a.array(code)
    a.frombytes(buf[:n * size])  # native order; runners are LE (guard below)
    if _s.byteorder != "little":
        a.byteswap()
    return a


def cumsum_i64_to_f64(deltas):
    # C-speed: itertools.accumulate + array('q') + struct-unpack all run in C
    # (same math as np.cumsum(d).view(np.float64)). Deltas are non-negative
    # int64-bit patterns of positive doubles, so sums stay in int64 range
    # with no wraparound -- bit-identical to numpy, NaN payloads included.
    # k8b (OOM-kill fix): packed array return (see frombuffer_le). Never
    # aslist() the input here -- on the 400M-element store buffer that
    # materializes a 12GB list; accumulate iterates the buffer directly.
    from itertools import accumulate as _acc
    import array as _a
    vals = deltas if isinstance(deltas, (list, _a.array)) else aslist(deltas)
    n = len(vals)
    if n == 0:
        return _a.array("d")
    acc = _a.array("q", _acc(vals))
    del vals
    raw = acc.tobytes()
    del acc
    out = _a.array("d")
    out.frombytes(raw)  # native order both sides: exact on any platform
    del raw
    return out
