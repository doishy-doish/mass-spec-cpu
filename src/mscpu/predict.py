"""predict.py v3 -- thin launcher for test-set inference (submission path).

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
- --fuse (default 0): P-fusion (fused 8ch RRF + pool union + intensity weight); 1 enables, 0 keeps legacy path.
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


FUSED_MEMBERS = ["hung", "cleav", "motif", "tree", "mass", "gate", "analog", "lgbmb"]
FUSED_WEIGHTS = {"hung": 4.0, "cleav": 4.0, "motif": 2.0, "tree": 2.0,
                 "mass": 1.0, "gate": 0.5, "analog": 2.0, "lgbmb": 0.5}
# FIT-WEIGHTS (2026-12-14, RATE-COMPASS item 3): learned RRF-blend over the
# same 8 fused members (fit on rankdump seed33, honest seed44). Default off.
FIT_WEIGHTS = {"hung": 2.2236, "cleav": 1.896, "motif": 0.0101, "tree": 1.9393,
               "mass": 0.0102, "gate": 0.0726, "analog": 0.4749, "lgbmb": 1.3732}


# ANCHOR-ON-BEST (salvage of killed hand weights, council-9 #1): lgbmb keeps
# the largest single vote so best-single floor holds; others contribute only
# rescue-level votes (coalition of all 7 others = 3.875 < lgbmb 4.0, so
# lgbmb's top pick wins unless another key has lgbmb support too).
# Same 8 members, same blend_ranked math -- weights only.
ANCHOR_MEMBERS = ["hung", "cleav", "motif", "tree", "mass", "gate", "analog", "lgbmb"]
ANCHOR_WEIGHTS = {"lgbmb": 4.0, "hung": 1.0, "cleav": 1.0, "motif": 0.5,
                  "tree": 0.5, "analog": 0.5, "mass": 0.25, "gate": 0.125}


# DROP-WEAK (item 2 of RATE-COMPASS try-list, 2026-12-14): dilution-is-everything
# test. Only the three members that ever beat 0.47 on the shipped path serve
# here (lgbmb CE 0.5128, hung CE 0.5099/uncut 0.5329, cleav CE 0.4865); the 5
# weak members are dropped, not down-weighted. lgbmb keeps the largest single
# vote (coalition hung+cleav = 2.0 < lgbmb 4.0) so the best-single floor holds.
# Same blend_ranked math, same union-pool + intensity + fill path as P/anchor.
DROP_MEMBERS = ["lgbmb", "hung", "cleav"]
DROP_WEIGHTS = {"lgbmb": 4.0, "hung": 1.0, "cleav": 1.0}


def blend_ranked(ranked, members=None, weights=None, k=25, base=60.0):
    """P-fusion: weighted RRF 1/(base+rank) over member ranked lists.
    Pure, deterministic; empties skipped; output capped at k."""
    ms = list(members) if members else list(FUSED_MEMBERS)
    ws = dict(weights) if weights else dict(FUSED_WEIGHTS)
    sc = {}
    for v in ms:
        w = float(ws.get(v, 1.0))
        lst = (ranked or {}).get(v) or []
        seen = set()
        for i, kk in enumerate(lst):
            if i >= 25 or not kk or kk in seen:
                continue
            seen.add(kk)
            sc[kk] = sc.get(kk, 0.0) + w / (base + (i + 1))
    return sorted(sc, key=lambda kk: -sc[kk])[:k]


def spectrum_weight(n_peaks, base_peak, raw_bpint=None):
    # B1: prefer the instrument-reported raw base-peak counts (test.parquet
    # base_peak_intensity; the computed base_peak is always 1.0 post-normalisation).
    try:
        r = float(raw_bpint) if raw_bpint is not None else None
        if r is not None and r == r and r > 0:
            import math as _m
            return 1.0 + _m.log1p(r / 1000.0)
    except Exception:
        pass
    try:
        b = float(base_peak)
        if b and b == b and b > 0:
            import math as _m
            return 1.0 + _m.log1p(b)
    except Exception:
        pass
    try:
        n = int(n_peaks or 0)
        if n > 0:
            return 1.0 + n / 50.0
    except Exception:
        pass
    return 1.0


def aggregate_rrf_w(ranked_lists, weights=None, k=25, base=60.0):
    """Weighted per-molecule RRF (P3): spectrum s adds w_s/(base+rank_s).
    Uniform weights reproduce aggregate_rrf order exactly. Pure."""
    ws = list(weights) if weights else [1.0] * len(ranked_lists)
    score: dict = {}
    for rl, w in zip(ranked_lists, ws):
        try:
            wv = float(w)
        except Exception:
            wv = 1.0
        if not (wv == wv) or wv < 0:
            wv = 1.0
        seen = set()
        for i, key in enumerate(rl):
            if i >= 25:
                break
            if not key or key in seen:
                continue
            seen.add(key)
            score[key] = score.get(key, 0.0) + wv / (base + (i + 1))
    return sorted(score, key=lambda kk: -score[kk])[:k]


def _spec_hw(mzs, ints):
    """n_peaks + base_peak from test-table spectrum cells (list or str)."""
    try:
        n = len(mzs)
    except Exception:
        n = 0
    b = 0.0
    try:
        vals = ints
        if isinstance(vals, str):
            vals = vals.replace(",", " ").split()
        for v in (vals or []):
            f = float(v)
            if f == f and f > b:
                b = f
    except Exception:
        pass
    return n, b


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
    ap.add_argument("--fuse", type=int, default=0,
                    help="P-fusion: fused 8ch RRF + pool union + intensity weight (1 = on, 0 = legacy path)")
    ap.add_argument("--fuse-anchor", type=int, default=0,
                    help="anchor-on-best salvage: union-pool path with ANCHOR_WEIGHTS (lgbmb-led, 1 = on, 0 = off; suffix -fusea rides this, no new workflow inputs)")
    ap.add_argument("--fuse-weak", type=int, default=0,
                    help="drop-weak fuse: union-pool path with DROP_WEIGHTS over DROP_MEMBERS only (lgbmb/hung/cleav, 1 = on, 0 = off; suffix -fusew rides this, no new workflow inputs)")
    ap.add_argument("--fuse-fit", type=int, default=0,
                    help="fit-weights fuse: union-pool path with FIT_WEIGHTS over all 8 fused members (1 = on, 0 = off; suffix -fusef rides this, no new workflow inputs)")
    ap.add_argument("--bpint-qw", type=int, default=0,
                    help="B1: quality-weight fuse-path spectra by raw base_peak_intensity (1 = on, 0 = computed-only legacy path)")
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
        # Kernel path: neutrals ship in the store -- structs call is qnm-free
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
    # M198: structs emits null for keys with no known-adduct spectra -- NaN
    # sorts last and matches no ppm window (honest exclusion, never KeyError).
    def _neutral(k):
        nk = neutrals.get(k)
        return float(nk) if (nk is not None and nk == nk) else float("nan")
    sneu_all = [_neutral(k) for k in ukeys]
    sord = nh.argsort_stable(sneu_all)
    skeys = [skeys_all[i] for i in sord]
    masses = [float(sneu_all[i]) for i in sord]
    # PREDICT debugger (E1 family): zero train keys with a loaded store is
    # never legitimate -- fail loud, never write a silent empty submission.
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
        # as_table carries no per-row smiles (shared refs only) -- the store
        # holds first-occurrence smiles per key (same convention, run.py 1085).
        key2smi = {str(k): str(v) for k, v in S["smiles"].items()}
    else:
        _first = nh.unique_first_indices(nh.aslist(T["key14"]))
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
        anchor_on = int(getattr(a, "fuse_anchor", 0) or 0) == 1
        weak_on = int(getattr(a, "fuse_weak", 0) or 0) == 1
        fit_on = int(getattr(a, "fuse_fit", 0) or 0) == 1
        bpint_qw_on = int(getattr(a, "bpint_qw", 0) or 0) == 1
        fuse_on = (int(a.fuse or 0) == 1) or anchor_on or weak_on or fit_on
        narrow, wide_lists, spec_ws = [], [], []
        for pos, i in enumerate(gidx):
            i = int(i)
            qnm = qnm_map.get(pos)
            if not qnm:
                continue
            qrec = {"mzs": Q["mzs"][i], "ints": Q["ints"][i],
                    "prec": float(Q["prec"][i])}
            if fuse_on:
                # P-fusion: one union-pool engine call + blended 8ch RRF.
                cn = pool(qnm, a.ppm)
                cw = pool(qnm, a.wide)
                seen_u = set()
                union = []
                for k in list(cn) + list(cw):
                    if k in seen_u:
                        continue
                    seen_u.add(k)
                    union.append(k)
                    if len(union) >= 1500:
                        break
                if len(union):
                    n_pk, b_pk = _spec_hw(qrec.get("mzs"), qrec.get("ints"))
                    _raw_bp = None
                    if bpint_qw_on:
                        try:
                            _raw_bp = (Q.get("bpint") or [None] * len(Q["prec"]))[int(i)]
                        except Exception:
                            _raw_bp = None
                    qout = engine.query(R.build_engine_query(qrec, union, pool50(float(Q["prec"][i]), set(union)), i, qnm))
                    narrow.append(blend_ranked(qout.get("ranked", {}) or {}, DROP_MEMBERS if weak_on else None, DROP_WEIGHTS if weak_on else (FIT_WEIGHTS if fit_on else (ANCHOR_WEIGHTS if anchor_on else None))))
                    spec_ws.append(spectrum_weight(n_pk, b_pk, _raw_bp if bpint_qw_on else None))
            else:
                cn = pool(qnm, a.ppm)
                if len(cn):
                    narrow.append(rank_spectrum(qrec, cn, pool50(float(Q["prec"][i]),
                                                set(cn)), engine, i, qnm, a.variant))
                cw = pool(qnm, a.wide)
                if len(cw):
                    wide_lists.append(rank_spectrum(qrec, cw, pool50(float(Q["prec"][i]),
                                                    set(cw)), engine, i, qnm, a.variant))
        if fuse_on:
            fbase = 60.0 if int(a.mol_rrf or 0) else 0.0
            top = aggregate_rrf_w(narrow, spec_ws, base=fbase)
            if len(top) < 25:
                have = set(top)
                for k in pool50(float(Q["prec"][int(gidx[0])]), have):
                    if k in have:
                        continue
                    have.add(k)
                    top.append(k)
                    if len(top) >= 25:
                        break
        else:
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
