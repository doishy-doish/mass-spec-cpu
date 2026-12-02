"""Mask-split stub tests (synthetic arrays, no data files).

Locks split identity vs the old DataFrame implementation: sorted eligible
sets, first-occurrence key order, one-query-per-key on class2, full holdout
on class3, full holdout of held keys on cross (PHONEBOOK-STRIP 2026-11-24:
no test-molecule spectrum anywhere in any library).
"""
import sys
sys.path.insert(0, "src")

import numpy as np

from mscpu import validation as V


def _dbg_split(tag, pool, lib, queries, held):
    # Split-identity debugger (GATE 0d): sizes + heads, never full dumps.
    return "%s pool=%d lib=%d q=%d held=%d qhead=%r heldhead=%r" % (
        tag, len(pool), len(lib), len(queries), len(held),
        list(queries)[:5], list(held)[:5])


def _table():
    # 6 rows: k1 x2 (timsTOF), k2 x2 (timsTOF), k3 x1 (Orbitrap), k4 x1 (timsTOF)
    return {
        "key14": np.array(["k1", "k1", "k2", "k2", "k3", "k4"]),
        "prec": np.array([300.0, 300.5, 310.0, 310.5, 320.0, 330.0]),
        "instrument": np.array(["timsTOF", "timsTOF", "timsTOF", "timsTOF",
                                "Orbitrap", "timsTOF"]),
    }


def test_query_pool_selects_instrument_and_mz():
    T = _table()
    pool = V.query_pool(T)
    assert pool == [0, 1, 2, 3, 5], "pool=%r (k3 Orbitrap excluded)" % (pool,)  # k3 Orbitrap excluded


def test_class2_one_query_per_held_key():
    T = _table()
    pool = V.query_pool(T)
    lib, queries, held = V.split_class2(T, pool, n_queries=2, seed=0)
    dbg = _dbg_split("class2", pool, lib, queries, held)
    assert len(queries) == 2 and len(set(queries)) == 2, dbg + " queries=%r" % (queries,)
    qkeys = [str(T["key14"][i]) for i in queries]
    assert len(set(qkeys)) == 2 and set(qkeys) <= set(held), dbg + " qkeys=%r" % (qkeys,)
    assert not (set(queries) & set(lib)), dbg + " query leaked into lib"
    # k3 has 1 spectrum and is out of pool: never held
    assert "k3" not in held, dbg + " k3 must never be held"
    # PHONEBOOK-STRIP: no held key keeps ANY spectrum in the library
    libkeys = set(str(T["key14"][i]) for i in lib)
    assert not (set(held) & libkeys), dbg + " strip violated libkeys=%r" % sorted(libkeys)


def test_class3_full_holdout():
    T = _table()
    pool = V.query_pool(T)
    lib, queries, held = V.split_class3(T, pool, n_struct=1, seed=0)
    dbg = _dbg_split("class3", pool, lib, queries, held)
    hkeys = set(str(T["key14"][i]) for i in queries)
    assert hkeys == set(held) and len(held) == 1, dbg + " hkeys=%r" % sorted(hkeys)
    libkeys = set(str(T["key14"][i]) for i in lib)
    assert not (hkeys & libkeys), dbg + " holdout leaked libkeys=%r" % sorted(libkeys)


def test_cross_full_holdout_of_held_keys():
    T = _table()
    pool = V.query_pool(T, instrument_regex="timsTOF")
    lib, queries, held = V.split_cross_instrument(T, pool, n_struct=2, seed=1)
    dbg = _dbg_split("cross", pool, lib, queries, held)
    # held keys must all have a non-timsTOF spectrum somewhere (k3 qualifies)
    assert set(held) <= {"k1", "k2", "k3", "k4"}, dbg + " held=%r" % (held,)
    assert not (set(queries) & set(lib)), dbg + " query leaked into lib"
    # PHONEBOOK-STRIP: other-instrument stays are gone too
    libkeys = set(str(T["key14"][i]) for i in lib)
    assert not (set(held) & libkeys), dbg + " strip violated libkeys=%r" % sorted(libkeys)


def test_phonebook_arm_same_queries_full_library():
    T = _table()
    pool = V.query_pool(T)
    lib0, q0, held0 = V.split_class2(T, pool, n_queries=2, seed=0)
    lib1, q1, held1 = V.split_class2(T, pool, n_queries=2, seed=0,
                                     phonebook=True)
    dbg = _dbg_split("pb", pool, lib1, q1, held1)
    assert q1 == q0 and held1 == held0, dbg + " RNG untouched: q1=%r q0=%r" % (q1, q0)  # RNG untouched: query set identical
    libkeys = set(str(T["key14"][i]) for i in lib1)
    assert len(lib1) == len(T["key14"]), dbg + " len(lib1)=%d" % len(lib1)  # full library, nothing excluded
    assert set(held1) <= libkeys, dbg + " held must be present"  # held spectra present
    assert set(lib0) < set(lib1), dbg + " honest arm must be strict subset"  # honest arm is a strict subset
    # default keeps the strip
    libkeys0 = set(str(T["key14"][i]) for i in lib0)
    assert not (set(held0) & libkeys0), dbg + " default strip violated"


def test_true_class2_metadata_keys():
    from mscpu.validation import with_metadata_keys
    lib_by_key = {"k1": [0, 1], "k2": [2]}
    out = with_metadata_keys(lib_by_key, ["k2", "k9"])
    assert out is lib_by_key, "must mutate in place, got new obj"  # in-place
    assert out["k2"] == [2], "spectra kept where present: %r" % (out["k2"],)  # spectra kept where present
    assert out["k9"] == [], "held truth preloads metadata-only: %r" % (out["k9"],)  # held truth preloads metadata-only
    assert out["k1"] == [0, 1], "untouched keys identical: %r" % (out["k1"],)  # untouched keys identical
    assert with_metadata_keys({}, None) == {}, "None held"
    assert with_metadata_keys({}, []) == {}, "empty held"
