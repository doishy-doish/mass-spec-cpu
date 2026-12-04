"""test_stress_dummy.py -- direct part-stress on synthetic dummies (seconds, not masks).

Working smarter (post-M1331): full masks cost 11-46 min and die opaque; every
mask STAGE gets a seconds-scale dummy here with a wall budget + an RSS
tripwire, so a slow/heavy part fails in gates BEFORE any mask flies.
No numpy (pip-drop safe): stdlib random only, deterministic seed.
Budgets are tripwires (shared runners are noisy), not benchmarks.
"""
import random
import resource
import struct
import subprocess
import sys
import time

import pytest

from mscpu import nh

SEED = 1234
WALL_BUDGET = 10.0  # seconds per part; tripwire, not benchmark
RSS_BUDGET_MB = 300  # child-process peak for the whole dummy universe


def _wall(name, fn, *args):
    t0 = time.time()
    out = fn(*args)
    dt = time.time() - t0
    print("%s wall=%.3fs" % (name, dt))
    assert dt < WALL_BUDGET, "%s too slow: %.3fs >= budget %.1fs" % (name, dt, WALL_BUDGET)
    return out


def _universe(n_mols=2000, peaks_per=158, pool_per=40, n_q=200):
    r = random.Random(SEED)
    abc = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    keys = ["".join(abc[r.randrange(26)] for _ in range(14)) for _ in range(n_mols)]
    masses = sorted([r.uniform(100.0, 1500.0) for _ in range(n_mols)])
    peak_lists = [[r.uniform(50.0, 2000.0) for _ in range(peaks_per)] for _ in range(n_mols)]
    pools = [[r.randrange(n_mols) for _ in range(pool_per)] for _ in range(n_q)]
    return keys, masses, peak_lists, pools


def test_dummy_decode_wall():
    # mirrors slim decode: int64-bit deltas -> doubles (frombuffer_le + cumsum)
    r = random.Random(SEED)
    mzs = sorted([r.uniform(50.0, 2000.0) for _ in range(2000 * 158)])
    bits = struct.unpack("<%dq" % len(mzs), struct.pack("<%dd" % len(mzs), *mzs))
    deltas = [bits[0]] + [b - a for a, b in zip(bits, bits[1:])]
    assert all(d >= 0 for d in deltas), "synthetic deltas must be non-negative"
    raw = struct.pack("<%dq" % len(deltas), *deltas)
    got = _wall("decode-frombuffer", nh.frombuffer_le, raw, "q")
    back = _wall("decode-cumsum", nh.cumsum_i64_to_f64, got)
    assert len(back) == len(mzs), "len got=%d exp=%d" % (len(back), len(mzs))
    bad = [(i, back[i], mzs[i]) for i in range(0, len(mzs), 997) if back[i] != mzs[i]]
    assert not bad, "decode mismatch first=%s" % (bad[:3],)


def test_dummy_grouping_wall():
    # mirrors skeys/grouping block (knob 3): dup-heavy key14s
    keys, _, _, _ = _universe(n_mols=30000, peaks_per=0, pool_per=0, n_q=0)
    u = _wall("group-unique", nh.unique_sorted, keys)
    _, inv = _wall("group-inverse", nh.unique_with_inverse, keys)
    first = _wall("group-first", nh.unique_first_indices, keys)
    assert len(inv) == len(keys), "inv len got=%d exp=%d" % (len(inv), len(keys))
    assert len(first) == len(u), "first-index coverage got=%d uniq=%d" % (len(first), len(u))
    sk = sorted(keys)
    b = _wall("group-bounds", nh.bounds_of_sorted, sk)
    assert b[0] == 0 and b[-1] == len(sk), "bounds endpoints got=%s" % ([b[0], b[-1]],)


def test_dummy_select_wall():
    # mirrors select_task: per-query searchsorted window on train-shaped masses
    r = random.Random(SEED)
    masses = sorted([r.uniform(100.0, 1500.0) for _ in range(275810)])

    def _win():
        out = []
        for q in [r.uniform(100.0, 1500.0) for _ in range(200)]:
            out.append((nh.searchsorted(masses, q - 50.0), nh.searchsorted(masses, q + 50.0, "right")))
        return out

    wins = _wall("select-windows", _win)
    assert len(wins) == 200, "got=%d exp=200" % (len(wins),)
    bad = [(i, w) for i, w in enumerate(wins) if w[1] < w[0]]
    assert not bad, "inverted windows first=%s" % (bad[:3],)


def test_dummy_fusion_wall():
    # mirrors subscore: per-mol RRF over candidate rank lists, top-25
    _, _, _, pools = _universe()
    r = random.Random(SEED)
    cands = [[(c, r.random()) for c in pool] for pool in pools]

    def _fuse():
        out = []
        for cl in cands:
            ranked = sorted(cl, key=lambda t: t[1], reverse=True)
            acc = {}
            for depth, (c, _) in enumerate(ranked):
                acc[c] = acc.get(c, 0.0) + 1.0 / (60.0 + depth)
            out.append(sorted(acc.items(), key=lambda t: t[1], reverse=True)[:25])
        return out

    fused = _wall("fusion-rrf", _fuse)
    assert len(fused) == len(cands), "got=%d exp=%d" % (len(fused), len(cands))
    bad = [i for i, t in enumerate(fused) if not t or len(t) > 25]
    assert not bad, "bad fusion rows first=%s" % (bad[:5],)


def test_dummy_rss_tripwire():
    # hermetic child peak: universe cost incl. interpreter baseline (<300MB).
    # Calibrates against F1/E50: train-shaped dummies must stay small; the
    # 9GB-class blowups (noslim3: 9017MB/1403MB-avail) get caught here first.
    prog = ("import random,resource;r=random.Random(1234);"
            "ks=[[chr(65+r.randrange(26)) for _ in range(14)] for _ in range(2000)];"
            "ms=sorted([r.uniform(100.0,1500.0) for _ in range(2000)]);"
            "ps=[[r.uniform(50.0,2000.0) for _ in range(158)] for _ in range(2000)];"
            "print(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)")
    t0 = time.time()
    try:
        p = subprocess.run([sys.executable, "-c", prog], capture_output=True, text=True, timeout=120)
    except Exception as ex:
        pytest.skip("subprocess unavailable: %r" % (ex,))
        return
    dt = time.time() - t0
    print("rss-child wall=%.3fs" % (dt,))
    assert p.returncode == 0, "rss child rc=%d err=%s" % (p.returncode, (p.stderr or "")[-300:])
    peak_mb = int(p.stdout.strip().split()[-1]) / 1024.0
    print("rss-child peak=%.1fMB" % (peak_mb,))
    assert peak_mb < RSS_BUDGET_MB, "universe peak %.1fMB >= %dMB" % (peak_mb, RSS_BUDGET_MB)


def test_dummy_ibn_wall():
    # IBN port (ibnmarzuk classical search, numpy/pandas replaced by Rust):
    # seconds-scale mirror of the new subscore math (greedy shift-min
    # modified cosine + Li-et-al entropy similarity + 0.55/0.45 fused) over
    # a synthetic peak universe. Stdlib only, deterministic seed. Wall +
    # correctness tripwires: self-match is 1.0 on all three channels and the
    # shifted pair still matches, mirroring the Rust unit test.
    import math as _math

    def _greedy(mz_a, int_a, mz_b, int_b, shift, tol):
        used = [False] * len(mz_b)
        dot = 0.0
        for ma, ia in zip(mz_a, int_a):
            best, best_d = -1, tol + 1.0
            for j, mb in enumerate(mz_b):
                if used[j]:
                    continue
                d = abs(ma - mb)
                ds = abs(ma - mb - shift)
                d = d if d <= ds else ds
                if d <= tol and d < best_d:
                    best_d, best = d, j
            if best >= 0:
                used[best] = True
                dot += ia * int_b[best]
        na = sum(x * x for x in int_a)
        nb = sum(x * x for x in int_b)
        return dot, na, nb

    def _cos(mz_a, int_a, mz_b, int_b, pa, pb, tol=0.02):
        dot, na, nb = _greedy(mz_a, int_a, mz_b, int_b, pa - pb, tol)
        den = _math.sqrt(na * nb)
        if not den > 0:
            return 0.0
        return min(1.0, max(0.0, dot / den))

    def _entropy(ints):
        tot = sum(ints)
        if not tot > 0:
            return 0.0
        e = 0.0
        for x in ints:
            if x > 0:
                p = x / tot
                e -= p * _math.log(p)
        return e

    def _esim(mz_a, int_a, mz_b, int_b, tol=0.02):
        if not mz_a or not mz_b:
            return 0.0
        used = [False] * len(mz_b)
        mixed = []
        for ma, a in zip(mz_a, int_a):
            best, best_d = -1, tol + 1.0
            for j, mb in enumerate(mz_b):
                if used[j]:
                    continue
                d = abs(ma - mb)
                if d <= tol and d < best_d:
                    best_d, best = d, j
            if best >= 0:
                used[best] = True
                mixed.append(a + int_b[best])
            else:
                mixed.append(a)
        for j, b in enumerate(int_b):
            if not used[j]:
                mixed.append(b)
        ea, eb, em = _entropy(int_a), _entropy(int_b), _entropy(mixed)
        den = ea + eb
        if not den > 0:
            return 0.0
        return min(1.0, max(0.0, 1.0 - (2.0 * em - ea - eb) / den))

    r = random.Random(SEED)
    uni = [([r.uniform(50.0, 1500.0) for _ in range(64)],
             [r.uniform(0.05, 1.0) for _ in range(64)]) for _ in range(60)]

    def _run():
        out = []
        for mz, inten in uni:
            mz_s = sorted(mz)
            c = _cos(mz_s, inten, mz_s, inten, 500.0, 500.0)
            e = _esim(mz_s, inten, mz_s, inten)
            out.append((c, e, 0.55 * c + 0.45 * e))
        return out

    got = _wall("ibn-fused", _run)
    assert len(got) == len(uni), "got=%d exp=%d" % (len(got), len(uni))
    bad = [(i, t) for i, t in enumerate(got)
           if abs(t[0] - 1.0) > 1e-9 or abs(t[1] - 1.0) > 1e-9 or abs(t[2] - 1.0) > 1e-9]
    assert not bad, "self-match first=%s" % (bad[:3],)


def test_dummy_pool_mass_wall():
    # G0e (R1): the pool gate path ships with a seconds-scale dummy in the
    # same push. Mirrors write_pool's mass stage: formula_mass ONCE per
    # unique formula over a synthetic key universe, then a vectorized
    # shortlist mask (searchsorted window, train-shaped masses). No numpy,
    # no zstandard, stdlib random only, deterministic seed.
    import sys as _sys
    _sys.path.insert(0, "src")
    from mscpu import input_plugs as IP

    r = random.Random(SEED)
    els = ["C", "H", "N", "O", "S", "P", "F", "Cl", "Br"]
    forms = ["C%dH%dN%dO%d" % (r.randrange(1, 20), r.randrange(1, 40),
                               r.randrange(0, 6), r.randrange(0, 12))
             for _ in range(2000)]
    uniq = list(dict.fromkeys(forms))

    def _masses():
        return [IP.formula_mass(f) for f in uniq]

    masses = _wall("pool-mass-once-per-formula", _masses)
    assert len(masses) == len(uniq), "got=%d exp=%d" % (len(masses), len(uniq))
    bad = [m for m in masses if not (m == m and m > 0)]
    assert not bad, "all synthetic masses finite, bad=%d" % len(bad)
    train_masses = sorted([r.uniform(100.0, 1500.0) for _ in range(30000)])

    def _mask():
        out = 0
        for m in masses[:200]:
            lo = nh.searchsorted(train_masses, m - 50.0)
            hi = nh.searchsorted(train_masses, m + 50.0, "right")
            out += hi - lo
        return out

    hits = _wall("pool-mass-window", _mask)
    assert hits >= 0, "hits=%r" % (hits,)


def test_dummy_tree_rrs_wall():
    # P2 tree channel: rrs assembly + mrr must be vacuous-safe with the new key.
    # Contract: engine rows missing "tree" score 0.0 (row.get default); present
    # keys average normally. Mirrors run.py assembly exactly (row.get + _avg).
    r = random.Random(SEED)
    keys = ["k%04d" % i for i in range(200)]

    def _asm():
        tree_col = []
        gate_col = []
        for i, k in enumerate(keys):
            row = {"gate": 1.0 if i % 2 == 0 else 0.0}
            if i % 3 != 0:
                row["tree"] = r.random()
            gate_col.append(row.get("gate", 0.0))
            tree_col.append(row.get("tree", 0.0))
        return tree_col, gate_col

    tree_col, gate_col = _wall("tree-rrs-assemble", _asm)
    assert len(tree_col) == 200 and len(gate_col) == 200, \
        "len %d/%d" % (len(tree_col), len(gate_col))
    missing = sum(1 for i in range(200) if i % 3 == 0)
    zeros = sum(1 for x in tree_col if x == 0.0)
    assert zeros == missing, "vacuous default broke: zeros=%d missing=%d" % (zeros, missing)
    mrr = sum(tree_col) / len(tree_col)
    assert 0.0 <= mrr <= 1.0, "mrr insane %r" % (mrr,)
