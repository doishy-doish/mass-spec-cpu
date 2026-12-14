"""build_nptables.py -- N2 NP-likeness log-odds over WL-2 bits (4096).
NP side: in-repo COCONUT pool (data/slim/pool_smiles.json). Syn side: train
background (train.parquet normalized_smiles). Output: data/np_W.bin (4096
float32 log-odds) + results/build-np.json metrics, acceptance-gated.
Stdlib + numpy + pyarrow (train tasks). Pure function of inputs; engine
scores per-candidate mean log-odds over wl2_bits_4096 (table lookup).
"""
import argparse
import json
import math
import os
import sys

NBITS = 4096


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--seed", type=int, default=33)
    ap.add_argument("--eps", type=float, default=1.0)
    ap.add_argument("--min-sep", type=float, default=0.10)
    a = ap.parse_args()

    import numpy as np
    import pyarrow.parquet as pq

    from mscpu.wl2 import wl2_ids

    pool_smis = json.load(open(a.pool))
    if isinstance(pool_smis, dict):
        pool_smis = pool_smis.get("smiles") or pool_smis.get("keys") or list(pool_smis.values())
    tab = pq.read_table(a.train, columns=["normalized_smiles", "inchikey14"])
    bg_smis = tab.column("normalized_smiles").to_pylist()
    bg_keys = tab.column("inchikey14").to_pylist()

    rng = np.random.default_rng(a.seed)
    # held-out keys for separation measurement (IK14 disjoint not needed for a prior, but cheap)
    ukeys = sorted(set(bg_keys))
    n_hold = max(1, int(len(ukeys) * 0.10))
    hold_keys = set(rng.choice(ukeys, size=n_hold, replace=False).tolist())

    np_counts = np.zeros(NBITS, dtype=np.float64)
    syn_counts = np.zeros(NBITS, dtype=np.float64)
    n_np = n_syn = 0
    for smi in pool_smis:
        if not smi:
            continue
        try:
            for b in wl2_ids(smi):
                np_counts[b % NBITS] += 1
            n_np += 1
        except Exception:
            pass
    ho_scores_np = []
    ho_scores_syn = []
    for smi, k in zip(bg_smis, bg_keys):
        if not smi:
            continue
        try:
            ids = wl2_ids(smi)
        except Exception:
            continue
        if k in hold_keys:
            pass
        else:
            for b in ids:
                syn_counts[b % NBITS] += 1
            n_syn += 1
    tn = float(n_np) or 1.0
    ts = float(n_syn) or 1.0
    v = np.log((np_counts + a.eps) / (tn + a.eps * NBITS)) - np.log((syn_counts + a.eps) / (ts + a.eps * NBITS))

    def score(ids):
        if not ids:
            return 0.0
        return float(sum(v[b % NBITS] for b in ids) / len(ids))

    for smi, k in zip(bg_smis, bg_keys):
        if not smi or k not in hold_keys:
            continue
        try:
            ho_scores_syn.append(score(wl2_ids(smi)))
        except Exception:
            pass
    rng.shuffle(pool_smis)
    for smi in pool_smis[:min(len(pool_smis), 4000)]:
        if not smi:
            continue
        try:
            ho_scores_np.append(score(wl2_ids(smi)))
        except Exception:
            pass
    mean_np = float(np.mean(ho_scores_np)) if ho_scores_np else 0.0
    mean_syn = float(np.mean(ho_scores_syn)) if ho_scores_syn else 0.0
    sep = mean_np - mean_syn
    met = {"n_np": n_np, "n_syn": n_syn, "n_ho_np": len(ho_scores_np),
           "n_ho_syn": len(ho_scores_syn), "mean_np": round(mean_np, 5),
           "mean_syn": round(mean_syn, 5), "sep": round(sep, 5), "accept": bool(sep >= a.min_sep)}
    if met["accept"]:
        v.astype(np.float32).tofile(a.model)
        met["model"] = a.model
    json.dump(met, open(a.out, "w"), indent=1)
    print(json.dumps(met))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
