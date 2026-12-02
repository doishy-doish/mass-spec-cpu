"""test_nh_parity.py -- nh (in-house) vs numpy-oracle, bit-exact on real shapes.
Knob 1 of the numpy cut: proves the shim BEFORE any caller is rewired.
numpy stays as the oracle here; this file is rewritten to banked fixtures
at pip-drop time. Slow-op WARN threshold 2s (correctness gates, perf flags).
"""
import struct
import time

import numpy as np

from mscpu import nh

SLOW = []


def _fd(got, exp, n=3):
    # First-diff debugger: short even on 500k lists (GATE 0d). NaN-aware:
    # same position + both-NaN counts as equal, never a diff.
    try:
        if len(got) != len(exp):
            return "len got=%d exp=%d" % (len(got), len(exp))
        d = []
        for i, (g, e) in enumerate(zip(got, exp)):
            gn = isinstance(g, float) and g != g
            en = isinstance(e, float) and e != e
            if gn and en:
                continue
            if g != e:
                d.append((i, repr(g)[:60], repr(e)[:60]))
                if len(d) >= n:
                    break
        return "ndiff>=%d first=%s" % (len(d), d) if d else "equal"
    except Exception as ex:
        return "dbg-unavailable %r" % (ex,)


def timed(name, fn, *args):
    t0 = time.time()
    out = fn(*args)
    dt = time.time() - t0
    print("%s wall=%.3fs" % (name, dt))
    if dt > 2.0:
        SLOW.append((name, dt))
    return out


def _keys(n, seed=7):
    rng = np.random.default_rng(seed)
    alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    return ["".join(alphabet[rng.integers(0, 26)] for _ in range(14)) for _ in range(n)]


def test_searchsorted_parity():
    rng = np.random.default_rng(0)
    a = sorted(rng.uniform(100.0, 1500.0, 50000).tolist())
    arr = np.array(a)
    qs = rng.uniform(99.0, 1501.0, 2000).tolist()
    got_l = timed("searchsorted-left", lambda: [nh.searchsorted(a, q) for q in qs])
    exp_l = [int(np.searchsorted(arr, q, side="left")) for q in qs]
    assert got_l == exp_l, "searchsorted-left " + _fd(got_l, exp_l)
    got_r = timed("searchsorted-right", lambda: [nh.searchsorted(a, q, "right") for q in qs])
    exp_r = [int(np.searchsorted(arr, q, side="right")) for q in qs]
    assert got_r == exp_r, "searchsorted-right " + _fd(got_r, exp_r)


def test_argsort_parity_with_nan():
    rng = np.random.default_rng(1)
    v = rng.normal(500.0, 200.0, 20000)
    # NOTE: NaN mask drawn once (seed-pinned count ~1000); both sides share v.
    v[rng.random(20000) < 0.05] = np.nan
    vals = v.tolist()
    got = timed("argsort-nan", nh.argsort_stable, vals)
    exp = np.argsort(v, kind="stable").tolist()
    assert got == exp, "argsort-nan len=%d/%d " % (len(got), len(exp)) + _fd(got, exp)
    # order check: sorted values equal with nan last
    sv = [vals[i] for i in got]
    nhead = int(len(sv) * 0.9)
    n_nan_head = sum(1 for x in sv[:nhead] if x != x)
    assert n_nan_head == 0, "nan leaked into sorted head: %d/ %d" % (n_nan_head, nhead)


def test_unique_parity():
    keys = _keys(20000)
    got_u = timed("unique-sorted", nh.unique_sorted, keys)
    exp_u = np.unique(np.array(keys)).tolist()
    assert got_u == exp_u, "unique-sorted n=%d/%d " % (len(got_u), len(exp_u)) + _fd(got_u, exp_u)
    u, inv = timed("unique-inverse", nh.unique_with_inverse, keys)
    assert u == exp_u, "unique-inverse-uniques " + _fd(u, exp_u)
    rec = [u[i] for i in inv]
    assert rec == keys, "unique-inverse-roundtrip " + _fd(rec, keys)
    _, exp_inv = np.unique(np.array(keys), return_inverse=True)
    assert inv == exp_inv.tolist(), "unique-inverse-codes " + _fd(inv, exp_inv.tolist())
    u2, cnt = timed("unique-counts", nh.unique_counts, keys)
    exp_v, exp_c = np.unique(np.array(keys), return_counts=True)
    assert u2 == exp_v.tolist() and cnt == exp_c.tolist(), \
        "unique-counts u:%s c:%s" % (_fd(u2, exp_v.tolist()), _fd(cnt, exp_c.tolist()))
    first = nh.unique_first_indices(keys)
    exp_u3, idx = np.unique(np.array(keys), return_index=True)
    assert sorted(first.values()) == sorted(idx.tolist()), \
        "unique-first-set got=%d exp=%d" % (len(first), len(idx))
    assert [first[v] for v in exp_u3.tolist()] == idx.tolist(), "unique-first-pos"


def test_bounds_parity():
    rng = np.random.default_rng(2)
    sk = sorted(rng.integers(0, 5000, 30000).tolist())
    got = timed("bounds", nh.bounds_of_sorted, sk)
    arr = np.array(sk)
    exp = np.flatnonzero(np.r_[True, arr[1:] != arr[:-1], True]).tolist()
    assert got == exp, "bounds nb=%d/%d " % (len(got), len(exp)) + _fd(got, exp)


def test_grouping_int_parity():
    # mirrors run.py lib grouping, slim branch: stable argsort over int keys
    # + bounds + per-group slices. knob 3 must reproduce the mapping exactly.
    rng = np.random.default_rng(5)
    n, k = 30000, 2000
    ki_np = rng.integers(0, k, n)
    lib_np = np.arange(n, dtype=np.int64)
    srt = np.argsort(ki_np[lib_np], kind="stable")
    sk = ki_np[lib_np][srt]
    bounds = np.flatnonzero(np.r_[True, sk[1:] != sk[:-1], True])
    exp = {}
    for b, e in zip(bounds[:-1], bounds[1:]):
        exp[int(sk[b])] = lib_np[srt[b:e]].tolist()
    lib_arr = timed("grouping-int-nh", nh.asarray_i64, lib_np.tolist())
    kilib = [int(x) for x in ki_np[lib_np].tolist()]
    srt2 = nh.argsort_stable(kilib)
    sk2 = [kilib[i] for i in srt2]
    bounds2 = nh.bounds_of_sorted(sk2)
    got = {}
    for b, e in zip(bounds2[:-1], bounds2[1:]):
        got[sk2[b]] = [lib_arr[srt2[i]] for i in range(b, e)]
    assert got == exp, "grouping-int ngot=%d nexp=%d badkeys=%s" % (
        len(got), len(exp),
        [kk for kk in list(exp)[:5] if got.get(kk) != exp.get(kk)][:3])


def test_grouping_string_parity():
    # mirrors run.py lib grouping, parquet branch: string unique + inverse,
    # stable argsort over inverse codes + bounds. duplicate keys included.
    rng = np.random.default_rng(6)
    base = _keys(2000, seed=8)
    n = 30000
    keys = [base[int(rng.integers(0, 2000))] for _ in range(n)]
    arr = np.array(keys)
    codes_np, inv_np = np.unique(arr, return_inverse=True)
    lib_np = np.arange(n, dtype=np.int64)
    srt = np.argsort(inv_np[lib_np], kind="stable")
    sk = inv_np[lib_np][srt]
    bounds = np.flatnonzero(np.r_[True, sk[1:] != sk[:-1], True])
    exp = {}
    for b, e in zip(bounds[:-1], bounds[1:]):
        exp[str(codes_np[sk[b]])] = lib_np[srt[b:e]].tolist()
    codes, inv = timed("grouping-str-nh", nh.unique_with_inverse, keys)
    assert codes == codes_np.tolist() and inv == inv_np.tolist(), \
        "grouping-str-unique ncodes=%d/%d " % (len(codes), len(codes_np)) + _fd(inv, inv_np.tolist())
    lib_arr = nh.asarray_i64(lib_np.tolist())
    invlib = [inv[int(i)] for i in lib_arr]
    srt2 = nh.argsort_stable(invlib)
    sk2 = [invlib[i] for i in srt2]
    bounds2 = nh.bounds_of_sorted(sk2)
    got = {}
    for b, e in zip(bounds2[:-1], bounds2[1:]):
        got[str(codes[sk2[b]])] = [lib_arr[srt2[i]] for i in range(b, e)]
    assert got == exp, "grouping-str ngot=%d nexp=%d badkeys=%s" % (
        len(got), len(exp),
        [kk for kk in list(exp)[:5] if got.get(kk) != exp.get(kk)][:3])


def test_frombuffer_parity():
    rng = np.random.default_rng(3)
    for code, dt in (("d", np.float64), ("i", np.int32), ("B", np.uint8)):
        n = 200000
        a = (rng.random(n) * 1000).astype(dt) if code == "d" else rng.integers(0, 100, n).astype(dt)
        buf = a.tobytes()
        got = timed("frombuffer-%s" % code, nh.frombuffer_le, buf, code)
        exp = np.frombuffer(buf, dtype=dt).tolist()
        import array as _a
        assert isinstance(got, _a.array), "frombuffer-%s must stay packed (k8b OOM guard), got %s" % (code, type(got))
        assert got.itemsize == {"d": 8, "i": 4, "B": 1}[code], "frombuffer-%s itemsize %d" % (code, got.itemsize)
        assert list(got) == exp, "frombuffer-%s len=%d/%d " % (code, len(got), len(exp)) + _fd(list(got), exp)


def test_cumsum_view_parity():
    rng = np.random.default_rng(4)
    d = rng.integers(-5000, 5000, 500000).astype(np.int64)
    got = timed("cumsum-view", nh.cumsum_i64_to_f64, d.tolist())
    exp = np.cumsum(d).view(np.float64).tolist()
    # NaN-aware compare: list == is NaN-blind (nan != nan), and both sides
    # legitimately contain NaN here (random-walk bits hit NaN payloads).
    # Same position + both-NaN = equal; else bit-exact ==. Short message
    # on purpose: dumping 500k lists cost a 53MB log last round.
    assert len(got) == len(exp), "len %d vs %d" % (len(got), len(exp))
    import array as _a
    assert isinstance(got, _a.array) and got.itemsize == 8, "cumsum must stay packed (k8b OOM guard), got %s" % type(got)
    for i, (g, e) in enumerate(zip(got, exp)):
        if g != g and e != e:
            continue
        assert g == e, "cumsum-view first diff at index %d got=%r exp=%r" % (i, g, e)


def test_char_and_misc_parity():
    hay = _keys(5000)
    got = nh.contains_lower(hay, "abc")
    h = np.asarray(hay)
    exp = (np.char.find(np.char.lower(h), "abc") != -1).tolist()
    assert got == exp, "contains_lower " + _fd(got, exp)
    assert nh.flatnonzero([True, False, True]) == [0, 2], "flatnonzero basic"
    assert nh.arange_int(5) == [0, 1, 2, 3, 4], "arange_int(5)"
    assert nh.asarray_f64([1, 2.5]) == [1.0, 2.5], "asarray_f64 ints+floats"
    assert nh.asarray_str([1, "a"]) == ["1", "a"], "asarray_str int+str"


def test_aslist_numpy_compat():
    a = np.array([1.0, 2.0])
    assert nh.aslist(a) == [1.0, 2.0], "aslist f64 arr"
    assert nh.aslist([3]) == [3], "aslist passthrough"
    assert nh.aslist(None) == [], "aslist None -> []"
    # knob 4: list inputs pass through identical (T-as-lists forward-compat)
    assert nh.asarray_f64([1, 2.5]) == [1.0, 2.5], "asarray_f64 list"
    assert nh.asarray_str(np.array(["a", "b"])) == ["a", "b"], "asarray_str str arr"
    assert nh.aslist(np.array([["x", "y"]])[0]) == ["x", "y"], "aslist row"


def test_no_slow_ops():
    assert not SLOW, "slow ops (correct but >2s, Rust follow-up owed): %s" % (SLOW,)
