"""train_iokr.py -- N3 IOKR-lite: ridge map from spectral binary features (4096)
to WL-2 structure bits (4096). Closed-form (X'X + lI)W = X'Y, IK14-disjoint
holdout, acceptance-gated weights write. numpy + pyarrow (train tasks) + repo
src/mscpu/wl2.py (stdlib, FNV-1a32).

Feature fidelity contract (mirrors engine prepare/clean/qbin/mix bit-exact):
  clean: keep peaks with int/base >= 0.01 and mz <= prec+2; w=sqrt(int/base);
    top-64 by w, mz-sorted. qbin(mz,q) = Rust (mz/q).round() low-32-bits
    (half away from zero; prec-mz can be negative down to -2.0).
  mix(x,salt) = ((x + salt*0x9E3779B9) * 2654435761) mod 2**32.
  bits: peak bins (salt 0, q=qpeak) + loss bins prec-mz (salt 1, q=qloss),
    deduped set, % 4096. Engine inference recomputes the same bits via
    prepare(); W row-major fp32: yhat[i] = sum_j W[i*4096+j] * x[j].
"""
import argparse
import json
import math
import os
import sys

QPEAK = 0.05
QLOSS = 0.01
NBITS = 4096
SALT_K = 0x9E3779B9
KNUTH = 2654435761
M32 = 0xFFFFFFFF


def rust_round_qbin(mz, q):
    x = mz / q
    if not math.isfinite(x):
        return 0
    if x >= 0:
        return int(math.floor(x + 0.5)) & M32
    return -int(math.floor(-x + 0.5)) & M32


def qbin_half_away(mz, q):
    return rust_round_qbin(mz, q)


def mix32(x, salt):
    return (((x + salt * SALT_K) * KNUTH) & M32)


def clean_bits(mzs, ints, prec, qpeak=QPEAK, qloss=QLOSS):
    if not mzs or not ints:
        return []
    n = min(len(mzs), len(ints))
    if n == 0:
        return []
    try:
        base = max(float(ints[i]) for i in range(n))
    except Exception:
        return []
    if not (base > 0.0) or not math.isfinite(base):
        return []
    if prec is None:
        return []
    try:
        precf = float(prec)
    except Exception:
        return []
    if not math.isfinite(precf):
        return []
    scored = []
    for i in range(n):
        try:
            m = float(mzs[i])
            v = float(ints[i])
        except Exception:
            continue
        if not (math.isfinite(m) and math.isfinite(v)):
            continue
        if v / base >= 0.01 and m <= precf + 2.0:
            scored.append((math.sqrt(v / base), m))
    scored.sort(key=lambda t: -t[0])
    scored = scored[:64]
    scored.sort(key=lambda t: t[1])
    out = set()
    for _, m in scored:
        out.add(mix32(qbin_half_away(m, qpeak), 0) % NBITS)
    if precf != 0.0:
        for _, m in scored:
            out.add(mix32(qbin_half_away(precf - m, qloss), 1) % NBITS)
    return sorted(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=33)
    ap.add_argument("--lam-grid", default="100,1000,10000")
    ap.add_argument("--holdout-keys", type=float, default=0.10)
    ap.add_argument("--min-lift", type=float, default=3.0)
    ap.add_argument("--qpeak", type=float, default=QPEAK)
    ap.add_argument("--qloss", type=float, default=QLOSS)
    a = ap.parse_args()

    import numpy as np
    import pyarrow.parquet as pq

    from mscpu.wl2 import wl2_ids

    cols = ["inchikey14", "normalized_smiles", "precursor_mz",
            "ms2_mzs", "ms2_normalized_intensities"]
    pf = pq.ParquetFile(a.train)
    n_all = pf.metadata.num_rows
    # pass 1: keys only (cheap strings) for IK14-disjoint holdout split
    keys_all = []
    for batch in pf.iter_batches(batch_size=65536, columns=["inchikey14"]):
        keys_all.extend(batch.column("inchikey14").to_pylist())

    rng = np.random.default_rng(a.seed)
    ukeys = sorted(set(keys_all))
    n_hold = max(1, int(len(ukeys) * a.holdout_keys))
    hold_keys = set(rng.choice(ukeys, size=n_hold, replace=False).tolist())
    del keys_all
    # pass 2: stream rows; bounded memory (batch 8192). Train rows capped to
    # --n by deterministic stride; holdout capped to 4000.
    tr_rows = []   # list of (x_bits, smi)
    ho_rows = []
    nskip = 0
    for batch in pf.iter_batches(batch_size=8192, columns=cols):
        d = batch.to_pydict()
        for k, smi, pr, mz, it in zip(d["inchikey14"], d["normalized_smiles"],
                                      d["precursor_mz"], d["ms2_mzs"],
                                      d["ms2_normalized_intensities"]):
            try:
                bs = clean_bits(mz, it, pr, qpeak=a.qpeak, qloss=a.qloss)
            except Exception:
                bs = []
            if not bs or not smi:
                nskip += 1
                continue
            if k in hold_keys:
                if len(ho_rows) < 4000:
                    ho_rows.append((bs, smi))
            else:
                tr_rows.append((bs, smi))
    if len(tr_rows) > a.n:
        idx = sorted(rng.choice(len(tr_rows), size=a.n, replace=False).tolist())
        tr_rows = [tr_rows[i] for i in idx]

    def featurize(rows):
        nrows = len(rows)
        X = np.zeros((nrows, NBITS), dtype=np.float32)
        Y = np.zeros((nrows, NBITS), dtype=np.float32)
        nskip = 0
        for r, (bs, smi) in enumerate(rows):
            try:
                X[r, bs] = 1.0
                for b in wl2_ids(smi):
                    Y[r, b % NBITS] = 1.0
            except Exception:
                nskip += 1
        return X, Y, nskip

    Xtr, Ytr, sk0 = featurize(tr_rows)
    sk_tr = nskip + sk0
    Xho, Yho, sk1 = featurize(ho_rows)
    sk_ho = sk1
    del tr_rows, ho_rows
    dens = float(Yho.sum() / Yho.size) if Yho.size else 0.0

    def topk_f1(Yt, Yh, K=100):
        order = np.argsort(-Yh, axis=1)[:, :K]
        hits = np.take_along_axis((Yt > 0.5).astype(np.int32), order, axis=1).sum(axis=1)
        prec_k = hits / K
        rec_k = hits / np.maximum(1, (Yt > 0.5).sum(axis=1))
        f1 = 2 * prec_k * rec_k / np.maximum(1e-9, prec_k + rec_k)
        return float(f1.mean()), float(prec_k.mean()), float(rec_k.mean())

    # Chunked XtX / XtY accumulation (bounds BLAS temporaries on 14GB runners).
    XtX = np.zeros((NBITS, NBITS), dtype=np.float64)
    XtY = np.zeros((NBITS, NBITS), dtype=np.float64)
    CH = 2000
    for s in range(0, Xtr.shape[0], CH):
        e = min(Xtr.shape[0], s + CH)
        Xc = Xtr[s:e].astype(np.float64)
        Yc = Ytr[s:e].astype(np.float64)
        XtX += Xc.T @ Xc
        XtY += Xc.T @ Yc
    n_tr = Xtr.shape[0]
    del Xtr, Ytr

    best = None
    for lam in [float(x) for x in a.lam_grid.split(",")]:
        A = XtX + lam * np.eye(NBITS)
        try:
            W = np.linalg.solve(A, XtY)
        except np.linalg.LinAlgError:
            continue
        Yh = Xho.astype(np.float64) @ W
        f1, pk, rk = topk_f1(Yho, Yh)
        if best is None or f1 > best[0]:
            best = (f1, pk, rk, lam, W)
    met = {"n_all": n_all, "n_train": n_tr, "n_hold": Xho.shape[0],
           "skip_tr": sk_tr, "skip_ho": sk_ho, "density": dens,
           "chance_f1": 0.0, "accept": False}
    if best is not None:
        f1, pk, rk, lam, W = best
        glob = XtY.sum(axis=0)
        topg = np.argsort(-glob)[:100]
        pred = np.zeros_like(Yho)
        pred[:, topg] = 1.0
        cf1, _, _ = topk_f1(Yho, pred)
        met.update({"lam": lam, "f1": f1, "prec100": pk, "rec100": rk,
                    "chance_f1": cf1,
                    "lift": (f1 / cf1) if cf1 > 0 else 0.0})
        if cf1 > 0 and (f1 / cf1) >= a.min_lift:
            W.astype(np.float32).tofile(a.model)
            met["accept"] = True
            met["model"] = a.model
    with open(a.out, "w") as f:
        json.dump(met, f, indent=1)
    print(json.dumps({k: (round(v, 5) if isinstance(v, float) else v)
                      for k, v in met.items() if k != "model"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
