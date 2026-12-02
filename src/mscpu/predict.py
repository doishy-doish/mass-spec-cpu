"""predict.py v3 â thin launcher for test-set inference (submission path).

Same division as run.py: Python owns discovery/load/masks/CSV, the Rust
sengine owns all scoring. Per molecule: narrow pool -> sengine -> top-25;
wide-pool rescue for short lists; per-molecule aggregation by summed
reciprocal rank. No Python backup of any channel math (user order: one code).

v3 changes (bench-gated, default path unchanged unless flagged):
- --variant (default lgbmb): per-spectrum rank variant. lgbmb = method-light
  LightGBM stump (gate-heavy, best novel-lane prior); mass/gate/z/rrf stay
  available for ablations. No learned weights, hand-set stumps only.
- --mol-rrf (default 1 in v3): per-molecule RRF consensus across spectra
  (engine mol path when --erun, else Python RRF over per-spectrum lists).
- Wide rescue unchanged (80ppm default).
"""
from __future__ import annotations

import argparse
import json
import os
from bisect import bisect_left, bisect_right

from . import metric as M
from . import nh
from . import run as R


def aggregate(ranked_lists: list, k: int = 25) -> list:
    """Top-k keys by sum of reciprocal rank across per-spectrum rankings.
    Only ranks <= 25 can score (MRR@25); k caps the output length."""
    score: dict = {}
    for rl in ranked_lists:
        seen = set()
        for i, key in enumerate(rl):
            if i >= 25:
                break
            if not key or key in seen:
                continue
            seen.add(key)
            score[key] = score.get(key, 0.0) + 1.0 / (i + 1)
    return sorted(score, key=lambda kk: -score[kk])[:k]


def aggregate_rrf(ranked_lists: list, k: int = 25, base: float = 60.0) -> list:
    """Q3b per-molecule RRF: rank_s -> 1/(base+rank_s), summed across spectra.
    S=1 equals single-query order (monotonic in rank). Pure, testable.
    """
    score: dict = {}
    for rl in ranked_lists:
        seen = set()
        for i, key in enumerate(rl):
            if i >= 25:
                break
            if not key or key in seen:
                continue
            seen.add(key)
            score[key] = score.get(key, 0.0) + 1.0 / (base + (i + 1))
    return sorted(score, key=lambda kk: -score[kk])[:k]


def rank_spectrum(qrec, cand_keys, pool_keys, engine, qi, qnm=None, variant: str = "lgbmb"):
    """One test spectrum -> top-25 keys by the engine's variant fusion (v3: lgbmb)."""
    out = engine.query(R.build_engine_query(qrec, cand_keys, pool_keys,
                                            qi, qnm))
    ranked = out.get("ranked", {})
    lst = ranked.get(variant, [])
    if not lst:
        lst = ranked.get("rrf", [])
    return lst[:25]


def discover_kaggle():
    """Kaggle kernels-only: locate competition parquet under /kaggle/input."""
    import os
    train = test = None
    for dp, _, fns in os.walk("/kaggle/input"):
        for fn in fns:
            p = os.path.join(dp, fn)
            ln = fn.lower()
            if ln.endswith(".parquet") and "train" in ln and train is None:
                train = p
            if ln.endswith(".parquet") and "test" in ln and test is None:
                test = p
    return train, test


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default=None)
    ap.add_argument("--test", default=None)
    ap.add_argument("--slim-dir", default=None,
                    help="preconverted slim train store (kernel path: no pyarrow, no 3GB load; mirrors run.py --slim-dir)")
    ap.add_argument("--rust-bin", default="rust-bitvec/target/release/binvec")
    ap.add_argument("--qpeak", type=float, default=0.05)
    ap.add_argument("--qloss", type=float, default=0.01)
    ap.add_argument("--ppm", type=float, default=8.5)
    ap.add_argument("--wide", type=float, default=80.0)
    ap.add_argument("--variant", default="lgbmb",
                    help="v3 per-spectrum rank variant (lgbmb default; mass/gate/cleav/fp/entw/lgbma/lgbmc/z/rrf ablations)")
    ap.add_argument("--mol-rrf", type=int, default=1,
                    help="v3 per-molecule RRF consensus (1 = RRF across spectra, 0 = legacy sum-reciprocal)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--csv", default=None,
                    help="also/only write submission.csv (kernel mode)")
    a = ap.parse_args()
    if not a.train or not a.test:
        dtrain, dtest = discover_kaggle()
        a.train = a.train or dtrain
        a.test = a.test or dtest
    if not a.train or not a.test:
        raise SystemExit("no --train/--test and nothing discovered")
    if not a.out and not a.csv:
        if os.path.isdir("/kaggle/input"):
            a.csv = "/kaggle/working/submission.csv"
        else:
            a.out = "results/predict.json"

    S = None
    _slim_manifest = os.path.join(a.slim_dir, "manifest.json") if a.slim_dir else None
    if _slim_manifest and os.path.exists(_slim_manifest):
        from . import slim as SL
        S = SL.load_slim(a.slim_dir)
        print("slim train store rows=" + str(S["n"]) + " keys=" + str(len(S["keys"])), flush=True)
        T = SL.as_table(S)
    else:
        if not a.train:
            raise SystemExit("no --train and no --slim-dir store")
        T = R.load_table(a.train, train=True)
    ukeys = sorted(set(str(k) for k in nh.aslist(T["key14"])))
    kindex = {k: i for i, k in enumerate(ukeys)}
    if S is not None:
        # Kernel path: neutrals ship in the store â structs call is qnm-free
        # (empty ktable), never the 2.5M-row payload. Same shape as the run.py
        # slim branch; the E1-EMPTY-SKEYS class cannot recur (ukeys derive
        # from T, which as_table always fills).
        st = R.structs_call(a.rust_bin, [], [], [], [], [])
        neutrals = S["neutrals"]
    else:
        st = R.structs_call(a.rust_bin, ukeys,
                            [kindex[k] for k in nh.aslist(T["key14"])],
                            nh.asarray_f64(T["prec"]),
                            nh.asarray_str(T["adduct"]), [])
        neutrals = st["neutrals"]
    skeys_all = [str(k) for k in ukeys]
    # M198: structs emits null for keys with no known-adduct spectra â NaN
    # sorts last and matches no ppm window (honest exclusion, never KeyError).
    def _neutral(k):
        nk = neutrals.get(k)
        return float(nk) if (nk is not None and nk == nk) else float("nan")
    sneu_all = [_neutral(k) for k in ukeys]
    sord = nh.argsort_stable(sneu_all)
    skeys = [skeys_all[i] for i in sord]
    masses = [float(sneu_all[i]) for i in sord]
    # PREDICT debugger (E1 family): zero train keys with a loaded store is
    # never legitimate â fail loud, never write a silent empty submission.
    print("train skeys built n=" + str(len(skeys)) + " ukeys=" + str(len(ukeys)), flush=True)
    if len(skeys) == 0:
        raise SystemExit("PREDICT-EMPTY-SKEYS: train side gave zero selection keys")
    codes, inv = nh.unique_with_inverse(nh.aslist(T["key14"]))
    lib_arr = nh.asarray_i64(range(len(T["key14"])))
    _invlib = [inv[int(i)] for i in lib_arr]
    srt = nh.argsort_stable(_invlib)
    sk = [_invlib[i] for i in srt]
    bounds = nh.bounds_of_sorted(sk)
    bounds = nh.bounds_of_sorted(sk)
    lib_by_key = {}
    for b, e in zip(bounds[:-1], bounds[1:]):
        lib_by_key[str(codes[sk[b]])] = [lib_arr[srt[i]] for i in range(b, e)]
    _prec_pairs = [(float(T["prec"][js[0]]), k) for k, js in lib_by_key.items()]
    _prec_pairs.sort(key=lambda t: t[0])
    lib_precs = [p for p, _ in _prec_pairs]
    lib_pkeys = [k for _, k in _prec_pairs]
    if S is not None:
        # as_table carries no per-row smiles (shared refs only) â the store
        # holds first-occurrence smiles per key (same convention, run.py 1085).
        key2smi = {str(k): str(v) for k, v in S["smiles"].items()}
    else:
        _first = nh.unique_first_indices(inv)
        fidx = [_first[v] for v in codes]
        key2smi = {str(codes[inv[int(i)]]): str(T["smiles"][int(i)]) for i in fidx}
    key2neutral = {str(k): float(v) for k, v in zip(nh.aslist(skeys), nh.aslist(masses))}
    # protocol v2: preload the prepared train table once, then key-only
    # queries. Slim the parent afterwards (engine owns train spectra now).
    engine = R._Engine(a.rust_bin, a.qpeak, a.qloss)
    # M207: stream chunk-by-chunk (never hold the whole library as JSON).
    if S is not None:
        R.stream_preload(engine,
                         R.build_preload_chunks_slim(lib_by_key, S, key2smi,
                                                     key2neutral))
    else:
        R.stream_preload(engine,
                         R.build_preload_chunks(lib_by_key, T, key2smi, key2neutral))
    del lib_by_key
    T = {"prec": T["prec"]}
    if S is not None:
        # Parent trim (F1): the engine owns train spectra now; the parent
        # keeps small arrays only. Same cut as run.py erun-trim.
        import gc as _gc
        del S
        _gc.collect()
        print("slim parent trimmed", flush=True)

    def pool(qnm: float, ppm: float):
        tol = qnm * ppm * 1e-6
        lo = nh.searchsorted(masses, qnm - tol)
        hi = nh.searchsorted(masses, qnm + tol, side="right")
        return [str(k) for k in skeys[lo:hi]]

    def pool50(prec_q: float, cand_keys: set):
        lo = bisect_left(lib_precs, prec_q - 50.0)
        hi = bisect_right(lib_precs, prec_q + 50.0, lo=lo)
        near = []
        for i in range(lo, hi):
            k = lib_pkeys[i]
            if k in cand_keys:
                continue
            near.append((abs(lib_precs[i] - prec_q), k))
        near.sort(key=lambda t: t[0])
        return [k for _, k in near[:1500]]

    Q = R.load_table(a.test, train=False)
    rows = []
    for mid in nh.unique_sorted(nh.aslist(Q["mid"])):
        mid = str(mid)
        # one structs round trip for the molecule's neutral masses
        gidx = [i for i, m in enumerate(nh.aslist(Q["mid"])) if str(m) == mid]
        sq = [{"qi": int(pos), "prec": float(Q["prec"][int(i)]),
               "adduct": str(Q["adduct"][int(i)])} for pos, i in enumerate(gidx)]
        st2 = R.structs_call(a.rust_bin, [], [], [], [], sq)
        qnm_map = {int(qi): v for qi, v in st2["qnm"] if v is not None}
        narrow, wide_lists = [], []
        for pos, i in enumerate(gidx):
            i = int(i)
            qnm = qnm_map.get(pos)
            if not qnm:
                continue
            qrec = {"mzs": Q["mzs"][i], "ints": Q["ints"][i],
                    "prec": float(Q["prec"][i])}
            cn = pool(qnm, a.ppm)
            if len(cn):
                narrow.append(rank_spectrum(qrec, cn, pool50(float(Q["prec"][i]),
                                            set(cn)), engine, i, qnm, a.variant))
            cw = pool(qnm, a.wide)
            if len(cw):
                wide_lists.append(rank_spectrum(qrec, cw, pool50(float(Q["prec"][i]),
                                                set(cw)), engine, i, qnm, a.variant))
        agg = aggregate_rrf if int(a.mol_rrf or 0) else aggregate
        top = agg(narrow)
        if len(top) < 25:
            for k_ in agg(wide_lists):
                if k_ not in top:
                    top.append(k_)
                if len(top) >= 25:
                    break
        cells = [key2smi[k_] for k_ in top[:25] if k_ in key2smi]
        rows.append([str(mid), ";".join(cells)])
        print(f"{mid} spectra={len(gidx)} guesses={len(cells)}", flush=True)
    if a.out:
        with open(a.out, "w") as f:
            json.dump({"n": len(rows), "rows": rows}, f)
    print(json.dumps({"n": len(rows), "csv": bool(a.csv)}))
    if a.csv:
        errs = M.validate_submission(rows)
        print(json.dumps({"csv_violations": errs[:5], "n": len(rows)}))
        if errs:
            raise SystemExit(f"submission invalid: {errs[:3]}")
        with open(a.csv, "w") as f:
            f.write("molecule_id,smiles\n")
            for mid, cell in rows:
                f.write(f"{mid},{cell}\n")


if __name__ == "__main__":
    main()
