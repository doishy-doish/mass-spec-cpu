"""Leakage-safe three-mask splits. Grouping key: inchikey14.
Mirrors the test classes: library-known / structure-known / novel-structure.
Operates on table dicts of python lists (no pandas anywhere in this path; numpy
remains ONLY for the split-defining RNG stream, which is byte-identical).

Split identity vs the old DataFrame implementation is preserved on purpose:
eligible sets are sorted (pandas Index.intersection sorts), unique key order is
first-occurrence (pandas .unique()), group order is sorted (groupby sort=True).
The one deliberate change: struct sorting uses a stable argsort instead of
pandas quicksort, so equal-neutral tie order is deterministic. The +-0.00
parity canary decides whether that (or anything else) moved a score.
"""
from __future__ import annotations

import numpy as np

from . import nh

TEST_MZ = (240.0, 465.0)


def _contains(hay, needle: str) -> list:
    """Case-insensitive substring mask. None-safe: str(None) never matches."""
    return nh.contains_lower(hay, needle)


def _uniq_first(a) -> list:
    """Unique values in first-occurrence order (pandas .unique() semantics)."""
    return list(dict.fromkeys(nh.aslist(a)))


def query_pool(T: dict, instrument_regex: str = "timsTOF",
               mz_range: tuple = TEST_MZ) -> list:
    m = _contains(T["instrument"], instrument_regex)
    p = nh.asarray_f64(T["prec"])
    return [i for i, (mm, pp) in enumerate(zip(m, p))
            if mm and mz_range[0] <= pp <= mz_range[1]]


def split_class2(T: dict, pool_idx, n_queries: int = 400, seed: int = 0,
                 min_count: int = 2, phonebook: bool = False):
    """Structure stays via OTHER spectra; one query spectrum per key (keys with >=2)."""
    rng = np.random.default_rng(seed)
    allk = nh.asarray_str(T["key14"])
    u, cnt = nh.unique_counts(allk)
    big = set(u[i] for i, c in enumerate(cnt) if c >= min_count)
    eligible = sorted(big.intersection(set(allk[int(i)] for i in pool_idx)))
    held = set(list(rng.choice(eligible, size=min(n_queries, len(eligible)),
                          replace=False)))
    qrows, seen = [], set()
    for i in pool_idx:
        k = str(allk[int(i)])
        if k in held and k not in seen:
            seen.add(k)
            qrows.append(int(i))
    # PHONEBOOK-STRIP (user order 2026-11-24): held keys leave the library
    # entirely â every spectrum of a test molecule, not just the query rows.
    # held/qrows use the identical RNG stream as before, so the query set is
    # unchanged; only library composition changes (tin -> 0, exact MRRs -> 0).
    # PHONEBOOK-ARM (-pb suffix): phonebook=True keeps held keys IN the
    # library â measures what the restored lib retrieves on overlap. The RNG
    # stream above is untouched, so the query set is byte-identical to the
    # honest arm; only library composition differs.
    if phonebook:
        library = list(range(len(allk)))
    else:
        heldset = set(held)
        library = [i for i in range(len(allk)) if str(allk[i]) not in heldset]
    return library, qrows, sorted(held)


def with_metadata_keys(lib_by_key: dict, held) -> dict:
    """True-class2 preload: held keys stay candidates with NO spectra.

    Library ROWS are untouched (strip holds â tin stays 0); this only adds
    held keys mapped to [] so preload chunks emit them as metadata-only
    (specs=[], neutral+SMILES kept). The engine already scores empty-spec
    keys gracefully (lib-family 0.0, mass/cleav/fp/gate off neutral+SMILES)
    and ranks cands â so computed channels can rank the true structure with
    no spectra: the actual unseen exact-MRR measurement. M254: slim path
    cannot use this (ensure_key fills spectra from the store for any touched
    key) â run.py refuses -t2 when S is not None, fail fast never leak.
    Pure in-place, returns the same dict.
    """
    for k in held or []:
        lib_by_key.setdefault(str(k), [])
    return lib_by_key


def split_class3(T: dict, pool_idx, n_struct: int = 400, seed: int = 0,
                 phonebook: bool = False):
    """Every spectrum of held structures leaves the library."""
    rng = np.random.default_rng(seed)
    allk = nh.asarray_str(T["key14"])
    keys = _uniq_first([allk[int(i)] for i in pool_idx])
    held = set(list(rng.choice(keys, size=min(n_struct, len(keys)),
                        replace=False)))
    qrows = [int(i) for i in pool_idx if str(allk[int(i)]) in held]
    if phonebook:
        library = list(range(len(allk)))
    else:
        library = [i for i in range(len(allk)) if str(allk[i]) not in held]
    return library, qrows, sorted(held)


def split_cross_instrument(T: dict, pool_idx, n_struct: int = 400, seed: int = 0,
                           instrument_regex: str = "timsTOF",
                           phonebook: bool = False):
    """Harsh class 2: query structure's timsTOF spectra held; stays via other instruments."""
    rng = np.random.default_rng(seed)
    allk = nh.asarray_str(T["key14"])
    is_inst = _contains(T["instrument"], instrument_regex)
    with_other = set(k for k, f in zip(allk, is_inst) if not f)
    keys = [k for k in _uniq_first([allk[int(i)] for i in pool_idx])
            if k in with_other]
    held = set(list(rng.choice(keys, size=min(n_struct, len(keys)),
                          replace=False)))
    qrows = [int(i) for i in pool_idx if str(allk[int(i)]) in held]
    # PHONEBOOK-STRIP (user order 2026-11-24): held keys leave the library
    # entirely â every spectrum of a test molecule, not just the query rows.
    # held/qrows use the identical RNG stream as before, so the query set is
    # unchanged; only library composition changes (tin -> 0, exact MRRs -> 0).
    # PHONEBOOK-ARM (-pb suffix): phonebook=True keeps held keys IN the
    # library (same byte-identical query guarantee as class2).
    if phonebook:
        library = list(range(len(allk)))
    else:
        heldset = set(held)
        library = [i for i in range(len(allk)) if str(allk[i]) not in heldset]
    return library, qrows, sorted(held)


def split_shard_xinstrument(T, pool_idx, n_queries=5, seed=0, phonebook=True):
    """N5b same-molecule cross-instrument pairs (additive, 2026-12-12).

    Held molecules are novel vs pool by construction (caller passes a shard
    table already deduped vs train). Query = first spectrum of instrument A
    (alphabetically first), truth = first spectrum of instrument B (second).
    Library keeps truth staged when phonebook=True (all rows), else held
    keys are stripped (all-negative control). Deterministic: eligible keys
    sorted, RNG stream identical shape to other splits.
    """
    rng = np.random.default_rng(seed)
    allk = nh.asarray_str(T["key14"])
    try:
        insts = nh.aslist(T["instrument"])
    except Exception:
        insts = list(T.get("instrument", []))
    by_key = {}
    for i, k in enumerate(allk):
        kk = str(k)
        iv = str(insts[int(i)]).strip() if i < len(insts) else ""
        d = by_key.setdefault(kk, {})
        d.setdefault(iv, []).append(int(i))
    eligible = sorted([k for k, d in by_key.items() if len([v for v in d if v]) >= 2 or len(d) >= 2])
    # require >=2 distinct non-empty instruments; fall back to >=2 distinct raw values
    if not eligible:
        return [], [], []
    held = set(list(rng.choice(eligible, size=min(n_queries, len(eligible)), replace=False)))
    qrows = []
    for k in sorted(held):
        d = by_key[k]
        ivs = sorted([v for v in d.keys() if v])
        if len(ivs) < 2:
            ivs = sorted(d.keys())
        if len(ivs) < 2:
            continue
        qrows.append(int(d[ivs[0]][0]))
    if phonebook:
        library = list(range(len(allk)))
    else:
        heldset = set(held)
        library = [i for i in range(len(allk)) if str(allk[i]) not in heldset]
    return library, qrows, sorted(held)
