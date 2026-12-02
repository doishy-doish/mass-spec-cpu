"""run.py â thin launcher for the single Rust retrieval engine (sengine).

Python owns: parquet load, mask splits, pool shortlists (numpy bisect),
snake-draft sharding, output assembly, heartbeats, submission schema.
ALL compute (clean/channels/fusion/rank/neutrals) lives in rust-bitvec.
There is no Python backup of any channel math (user order: one code).

Usage:
  python -m mscpu.run --data data/train.parquet --mask class2 --n 200 --out results/class2.json
"""
from __future__ import annotations

import argparse
import concurrent.futures as CF
import json
import os
import select
import signal
import subprocess
import sys
import threading
from bisect import bisect_left, bisect_right

import numpy as np

from . import metric as M
from . import validation as V
from . import input_plugs as IP
from . import quality as Q
from . import nh

VARIANTS = ["z", "lib", "analog", "frag", "rrf", "cascade", "bin", "rrfb", "binw", "router", "stein", "mass", "zw", "rrfw", "pure", "libce", "ent", "gate",
            "cleav", "fp", "entw", "lgbma", "lgbmb", "lgbmc"]

# CONSENSUS (parallel poll, 2026-11-25, weighted 2026-12-02): weighted RRF
# across the six orthogonal computed evidence axes. Scoring only â the pool
# is untouched, so U_recall is intact by construction (fusion, never veto).
# Members exclude phonebook spectra (lib/bin/frag), dead fp, legacy fusions
# (z/rrf/...) and the lgbm hand-set blends (their inputs are already members
# â no double count). Weights from -t2c50 bench (cleav .4418 / analog .1696 /
# mass .1019 / gate .0548 / entw .0548 / stein .0154): cleav+analog lead,
# tail members down-weighted so 4 noisy votes cannot outvote cleav 4:1.
# Unweighted RRF scored cons=0.0747 vs cleav=.4418 on the same n=50.
CONS_MEMBERS = ["mass", "gate", "cleav", "entw", "stein", "analog"]
CONS_WEIGHTS = {"cleav": 4.0, "analog": 2.0, "mass": 1.0,
                "gate": 0.5, "entw": 0.5, "stein": 0.25}


def consensus_list(ranked_by_variant):
    """Weighted RRF across member ranked lists. Same 1/(60+rank) rule as the
    per-attempt fuse, times per-member weight. Pure, testable.
    Empty/missing members contribute nothing; output capped at 25."""
    sc = {}
    for v in CONS_MEMBERS:
        w = float(CONS_WEIGHTS.get(v, 1.0))
        lst = (ranked_by_variant or {}).get(v) or []
        seen = set()
        for i, k in enumerate(lst):
            if i >= 25 or not k or k in seen:
                continue
            seen.add(k)
            sc[k] = sc.get(k, 0.0) + w / (60.0 + (i + 1))
    return sorted(sc, key=lambda k: -sc[k])[:25]

# BET-EVOLVE genome defaults (replication queue #3): neutral = legacy behavior
# bit-identically (wl/wa/wf/rl/ra/rf = 1.0, casc_z = 3.0, rout_* = legacy gates).
# The canary fits these on class2 n=50 (never class3); knobs ride --flags below
# and are recorded in every output JSON for traceability (like qpeak/qloss).
FUSION_DEFAULTS = {"wl": 1.0, "wa": 1.0, "wf": 1.0, "rl": 1.0, "ra": 1.0,
                   "rf": 1.0, "casc_z": 3.0, "rout_lib": 0.5,
                   "rout_bin": 0.4, "rout_binw": 0.4,
                   "mass_replace": 0.0, "recall_topk": 0.0,
                   "funnel_off": 0.0, "lossgate": 0.0, "dump_scores": 0.0}


TRAIN_COLS = ["inchikey14", "normalized_smiles", "precursor_mz",
              "adduct", "instrument_type", "ms2_mzs", "ms2_normalized_intensities"]


def load_table(path: str, train: bool = True) -> dict:
    """Parquet -> table dict of python lists (no pandas, no numpy in this path).

    Row order == parquet order, so mask splits stay identical. String columns
    are coerced with str() (None-safe); ragged peak lists stay plain float
    lists (None row -> empty).

    Streams in batches (M197): one pq.read_table(2.5M rows) held the GIL for
    tens of seconds with no heartbeat and died 4x at the same age. Per-batch
    prints land between C calls so the next death has a location.
    """
    try:
        import pyarrow.parquet as pq
    except ImportError:
        raise SystemExit("parquet input needs requirements-train.txt (CI/diagnostic only) -- production runs use the slim store (data/slim)")
    cols = TRAIN_COLS if train else ["molecule_id", "precursor_mz", "adduct",
                                     "ms2_mzs", "ms2_normalized_intensities"]
    pf = pq.ParquetFile(path, memory_map=True)
    nb = pf.num_row_groups
    key14, smiles, instrument, mid = [], [], [], []
    prec, adduct, mzs, ints = [], [], [], []
    seen = 0
    for bi, batch in enumerate(pf.iter_batches(batch_size=250_000, columns=cols)):
        d = batch.to_pydict()
        n = batch.num_rows
        if train:
            key14.extend(str(x) for x in d["inchikey14"])
            smiles.extend(str(x) for x in d["normalized_smiles"])
            instrument.extend(str(x) for x in d["instrument_type"])
        else:
            mid.extend(str(x) for x in d["molecule_id"])
        prec.extend(float(x) for x in d["precursor_mz"])
        adduct.extend(str(x) for x in d["adduct"])
        for v in d["ms2_mzs"]:
            mzs.append([] if v is None else [float(x) for x in v])
        for v in d["ms2_normalized_intensities"]:
            ints.append([] if v is None else [float(x) for x in v])
        seen += n
        print(f"LOAD batch {bi + 1} rows={seen} (+{n})", flush=True)
    n = seen
    T = {}
    if train:
        T["key14"] = [str(k) for k in key14]
        T["smiles"] = smiles
        T["instrument"] = [str(k) for k in instrument]
    else:
        T["mid"] = [str(k) for k in mid]
    T["prec"] = [float(x) for x in prec]
    T["adduct"] = [str(x) for x in adduct]
    T["mzs"] = mzs
    T["ints"] = ints
    _ = nb  # row-group count (log only, batching is by row count above)
    assert len(T["prec"]) == n
    try:
        T["ce"] = _load_ce_column(path, n)
    except Exception:
        T["ce"] = [None] * n
    return T


def _ce_single(v):
    """One CE value in eV, or None when unknown/merged (R2).

    Train/test store single eV, lists (merged ramps like [20,40,60]),
    or nulls. Merged ramps match any band, so they arrive as None and
    the engine falls back to all-specs scoring for them.
    """
    if v is None:
        return None
    if isinstance(v, (list, tuple)):
        vals = []
        for x in v:
            try:
                f = float(x)
            except (TypeError, ValueError):
                continue
            if f == f:
                vals.append(f)
        uniq = sorted(set(vals))
        if len(uniq) == 1:
            return uniq[0]
        return None
    try:
        import numpy as _np
        if isinstance(v, _np.ndarray):
            return _ce_single(v.tolist())
        if isinstance(v, _np.generic):
            v = float(v)
    except Exception:
        pass
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if f == f else None


def _load_ce_column(path, n):
    """Optional collision-energy column (R2 CE band). Never raises: a
    missing/unreadable column degrades to all-None (engine falls back)."""
    try:
        try:
            import pyarrow.parquet as pq
        except ImportError:
            raise SystemExit("parquet input needs requirements-train.txt (CI/diagnostic only) -- production runs use the slim store (data/slim)")
        t = pq.read_table(path, columns=["collision_energy_ev"])
        col = t.column(0).to_pylist()
        if len(col) != n:
            return [None] * n
        return [_ce_single(v) for v in col]
    except Exception:
        return [None] * n


def _mem_state():
    """(rss_mb, memavail_mb) or (None, None). Linux runners only; never raises."""
    try:
        rss = avail = None
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    rss = int(line.split()[1]) // 1024
                    break
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    avail = int(line.split()[1]) // 1024
                    break
        return rss, avail
    except Exception:
        return None, None


def _sigterm_loud(sig