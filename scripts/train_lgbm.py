"""Phase 2: LightGBM ranker on OOF candidate pairs (user override 2026-11-24: weights
unparked for fitting on train.parquet-derived pairs only — 100% competition-legal;
third-party checkpoints stay gated by Rule 2.8: open-source + training code only).

Reads dumped pairs (plaintext JSONs; CI decrypts committed envelopes with
scripts/scramble.mjs first), trains lambdarank grouped by query with GroupKFold,
reports OOF MRR@25 lift vs best single channel. Writes data/lgbm_model.txt ONLY
on acceptance (lift > 0.02) so the weights-commit step has something to commit;
metrics always land (accept:false when starved — job succeeds, nothing ships).

Input pair record (run.py -dump): {"qi","keys","y","s":{channel:[per-cand]}}.
Pairs from -t2 dumps carry y=1 truth labels; strip-dump queries (truth never in
cands) are all-negative and filtered with a logged count.
"""
import argparse
import glob as _glob
import json
import os
import sys

# Fusion/ranked lists are outcomes, not features. Hand-set stumps excluded so
# the ranker learns from channels, not from our own heuristics (no circularity).
EXCLUDE = {"z", "rrf", "cascade", "router", "zw", "rrfw", "rrfb", "binw",
           "lgbma", "lgbmb", "lgbmc", "lgbmr", "nrrf"}
CORE = ["lib", "stein", "mass", "cleav", "fp", "entw", "gate"]
DERIVED = ["covmax", "covmargin", "libxcov", "cleavxnocov"]


def coverage_derived(lib_vals, cleav_vals):
    filt = [x for x in lib_vals if x == x]
    if filt:
        s = sorted(filt, reverse=True)
        covmax = s[0]
        covmargin = s[0] - s[1] if len(s) > 1 else 0.0
    else:
        covmax = 0.0
        covmargin = 0.0
    n = len(lib_vals)
    covmax_v = [covmax] * n
    covmargin_v = [covmargin] * n
    libxcov_v = [((lib_vals[i] if lib_vals[i] == lib_vals[i] else 0.0) * covmax) for i in range(n)]
    cleavxnocov_v = [((cleav_vals[i] if cleav_vals[i] == cleav_vals[i] else 0.0) * (1.0 - covmax)) for i in range(n)]
    return {"covmax": covmax_v, "covmargin": covmargin_v, "libxcov": libxcov_v, "cleavxnocov": cleavxnocov_v}



RANKCHANNELS = ["lib", "cleav", "hung", "motif", "tree", "mass"]


def _rank_norm(vals):
    """1-indexed ranks, NaN-last, normalized by n. Pure; deterministic."""
    n = len(vals)
    idx = sorted(range(n), key=lambda j: (vals[j] != vals[j], -(vals[j] if vals[j] == vals[j] else 0.0)))
    r = [0.0] * n
    for rank, j in enumerate(idx, 1):
        r[j] = rank / n
    return r


def rank_features(s, base_feats, ranknames, n):
    """Phase-A additive-only per-candidate features (M2559ay): scale-free
    ranks + normalized lib top-gap. Returns exactly ranknames keys, each
    length n (NaN-filled when uncomputable -- LightGBM handles NaN natively,
    so this never drops a query). Pure; no engine."""
    out = {}
    lv = None
    if "libtopgap" in ranknames:
        try:
            v = [float(x) for x in s["lib"]]
            lv = v if len(v) == n else None
        except Exception:
            lv = None
    if lv is not None:
        finite = [x for x in lv if x == x]
        if finite:
            hi = max(finite)
            lo = min(finite)
            span = (hi - lo) if (hi - lo) > 0 else 1.0
            out["libtopgap"] = [((hi - x) / span) if x == x else float("nan") for x in lv]
    for c in RANKCHANNELS:
        name = "rank_" + c
        if name not in ranknames:
            continue
        try:
            v = [float(x) for x in s[c]]
            out[name] = _rank_norm(v) if len(v) == n else [float("nan")] * n
        except Exception:
            out[name] = [float("nan")] * n
    for name in ranknames:
        if name not in out:
            out[name] = [float("nan")] * n
    return out


def mrr_at_k(scores, labels, k=25):
    order = sorted(range(len(scores)), key=lambda i: -scores[i])
    for rank, i in enumerate(order[:k], 1):
        if labels[i]:
            return 1.0 / rank
    return 0.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--features", default=None)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--rounds", type=int, default=500)
    a = ap.parse_args()

    files = sorted(_glob.glob(a.glob))
    queries = []  # (file_idx, rec)
    for fi, fp in enumerate(files):
        try:
            doc = json.load(open(fp))
        except Exception as e:
            print("skip %s: %s" % (fp, e), flush=True)
            continue
        if isinstance(doc, dict) and doc.get("enc"):
            print("skip %s: still encrypted (decrypt with scramble.mjs first)" % fp, flush=True)
            continue
        for rec in (doc.get("pairs") or []):
            if rec and rec.get("s"):
                queries.append((fi, rec))
    print("pairs files=%d queries=%d" % (len(files), len(queries)), flush=True)

    feats = None
    rows = []  # (gid, feat_vec, y)
    dropped_allneg = 0
    dropped_channel = 0
    # pass 1: feats = CORE-ordered INTERSECTION over positive recs. First-record
    # feats silently dropped 364/374 queries when dump channels differed (M2551ae).
    posrecs = []
    for fi, rec in queries:
        if any(int(v) for v in rec["y"]):
            posrecs.append((fi, rec))
    common = None
    for fi, rec in posrecs:
        ch = set(c for c in rec["s"] if c not in EXCLUDE)
        common = ch if common is None else (common & ch)
    if common:
        feats = [c for c in CORE if c in common] + sorted(c for c in common if c not in CORE)
    base_feats = list(feats) if feats else []
    use_derived = ("lib" in base_feats and "cleav" in base_feats)
    if use_derived:
        feats = base_feats + [d for d in DERIVED if d not in base_feats]
    # Phase-A (M2559ay): additive-only rank features; EXCLUDE/CORE/DERIVED untouched.
    ranknames = [("rank_" + c) for c in RANKCHANNELS if c in base_feats]
    if "lib" in base_feats:
        ranknames = ranknames + ["libtopgap"]
    if ranknames:
        feats = (feats or []) + [name for name in ranknames if name not in (feats or [])]
    for fi, rec in queries:
        gid = int(rec["qi"])  # raw qi: same query across dump variants stays in one fold (M2551ag)
        if not base_feats or any(c not in rec["s"] for c in base_feats):
            dropped_channel += 1
            continue
        n = len(rec["keys"])
        if any(len(rec["s"][c]) != n for c in base_feats):
            dropped_channel += 1
            continue
        y = [int(v) for v in rec["y"]]
        if not any(y):
            dropped_allneg += 1
            continue
        deriv = None
        if use_derived:
            try:
                deriv = coverage_derived([float(x) for x in rec["s"]["lib"]], [float(x) for x in rec["s"]["cleav"]])
            except Exception:
                deriv = None
            if deriv is None or any(len(deriv[d]) != n for d in DERIVED):
                dropped_channel += 1
                continue
        rankdict = None
        if ranknames:
            try:
                rankdict = rank_features(rec["s"], base_feats, ranknames, n)
            except Exception:
                rankdict = None
            if rankdict is None:
                rankdict = {name: [float("nan")] * n for name in ranknames}
        for j in range(n):
            if deriv is None and rankdict is None:
                rows.append((gid, [float(rec["s"][c][j]) for c in base_feats], y[j]))
            else:
                fv = []
                for c in feats:
                    if deriv is not None and c in deriv:
                        fv.append(float(deriv[c][j]))
                    elif rankdict is not None and c in rankdict:
                        fv.append(float(rankdict[c][j]))
                    else:
                        fv.append(float(rec["s"][c][j]))
                rows.append((gid, fv, y[j]))
    print("feats=%s rows=%d dropped_allneg=%d" % (feats, len(rows), dropped_allneg), flush=True)

    dbg_qi = sorted(set(int(rec["qi"]) for _, rec in queries))
    dbg_gid = sorted(set(fi * 1000000 + int(rec["qi"]) for fi, rec in queries))
    metrics = {"files": len(files), "queries": len(queries), "feats": feats or [], "rankfeats": ranknames if ranknames else [],
               "rows": len(rows), "dropped_allneg": dropped_allneg,
               "dropped_channel": dropped_channel, "accept": False,
               "dbg_distinct_qi": len(dbg_qi), "dbg_distinct_gid": len(dbg_gid),
               "dbg_qi10": dbg_qi[:10], "dbg_gid10": dbg_gid[:10]}
    if not feats or len(rows) < 500:
        metrics["reason"] = "starved (need >=500 labeled rows; use -t2 -dump fleets)"
        json.dump(metrics, open(a.out, "w"), indent=1)
        print("STARVED: " + metrics["reason"], flush=True)
        return 0

    try:
        import lightgbm as lgb
        import numpy as np
        from sklearn.model_selection import GroupKFold
    except ImportError as e:
        metrics["reason"] = "missing dep: %s" % e
        json.dump(metrics, open(a.out, "w"), indent=1)
        print("STARVED: " + metrics["reason"], flush=True)
        return 0

    X = np.array([r[1] for r in rows], dtype=np.float64)
    Y = np.array([r[2] for r in rows], dtype=np.int32)
    G = np.array([r[0] for r in rows])
    oof = np.zeros(len(rows))
    gkf = GroupKFold(n_splits=5)
    for tr, va in gkf.split(X, Y, G):
        gtr = [int((G[tr] == g).sum()) for g in np.unique(G[tr])]
        gva = [int((G[va] == g).sum()) for g in np.unique(G[va])]
        dtr = lgb.Dataset(X[tr], label=Y[tr], group=gtr)
        dva = lgb.Dataset(X[va], label=Y[va], group=gva, reference=dtr)
        b = lgb.train({"objective": "lambdarank", "metric": "ndcg", "ndcg_eval_at": [25],
                       "learning_rate": 0.05, "num_leaves": 31, "seed": a.seed,
                       "min_data_in_leaf": 50, "feature_fraction": 0.8,
                       "bagging_fraction": 0.8, "bagging_freq": 1,
                       "verbose": -1},
                      dtr, num_boost_round=a.rounds, valid_sets=[dva])
        oof[va] = b.predict(X[va])

    # OOF MRR@25, query by query, for lgbm and every single channel.
    qids = sorted(set(r[0] for r in rows))
    by_q = {q: [] for q in qids}
    for i, r in enumerate(rows):
        by_q[r[0]].append(i)
    chan_mrr = {c: [] for c in feats}
    lgb_mrr = []
    for q in qids:
        idx = by_q[q]
        yl = [Y[i] for i in idx]
        lgb_mrr.append(mrr_at_k([oof[i] for i in idx], yl))
        for j, c in enumerate(feats):
            chan_mrr[c].append(mrr_at_k([X[i][j] for i in idx], yl))
    base_c = max(feats, key=lambda c: sum(chan_mrr[c]) / len(chan_mrr[c]))
    base = sum(chan_mrr[base_c]) / len(chan_mrr[base_c])
    oof_mrr = sum(lgb_mrr) / len(lgb_mrr)
    lift = oof_mrr - base
    accept = bool(lift > 0.02)
    print("OOF queries=%d lgbm_mrr=%.4f base_%s=%.4f lift=%+.4f accept=%s"
          % (len(qids), oof_mrr, base_c, base, lift, accept), flush=True)

    metrics.update({"oof_queries": len(qids), "oof_mrr_lgbm": round(oof_mrr, 6),
                    "base_channel": base_c, "oof_mrr_base": round(base, 6),
                    "lift": round(lift, 6), "accept": accept,
                    "chan_mrr": {c: round(sum(v) / len(v), 6) for c, v in chan_mrr.items()}})
    if accept:
        groups = [int((G == g).sum()) for g in np.unique(G)]
        dall = lgb.Dataset(X, label=Y, group=groups)
        final = lgb.train({"objective": "lambdarank", "learning_rate": 0.05,
                           "num_leaves": 31, "seed": a.seed, "verbose": -1,
                           "min_data_in_leaf": 50, "feature_fraction": 0.8,
                           "bagging_fraction": 0.8, "bagging_freq": 1},
                          dall, num_boost_round=a.rounds)
        final.save_model(a.model)
        if a.features:
            json.dump(feats, open(a.features, "w"))
            print("features saved " + a.features, flush=True)
        print("model saved " + a.model, flush=True)
    json.dump(metrics, open(a.out, "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
