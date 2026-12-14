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
from . import nstub as NST
from . import nh

VARIANTS = ["z", "lib", "analog", "frag", "rrf", "cascade", "bin", "rrfb", "binw", "router", "stein", "mass", "zw", "rrfw", "pure", "libce", "ent", "gate",
            "ibncos", "ibnent", "ibn",
            "cleav", "fp", "entw", "lgbma", "lgbmb", "lgbmc", "lgbmr", "nrrf", "tree", "selmax", "selrank", "hung", "motif", "jhung", "np", "hungce", "tbm", "k1s"]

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


# P-FUSION measurement (2026-12-13): weighted RRF over the eight shipped-path
# members (same set/weights as predict.py P-fusion; predict is the shipping
# vehicle, this is the paired-decision instrument). Suffix-riding ("fusev"),
# default off: off path is byte-identical (no new keys, no new compute).
P_FUSE_MEMBERS = ["hung", "cleav", "motif", "tree", "mass", "gate", "analog", "lgbmb"]
P_FUSE_WEIGHTS = {"hung": 4.0, "cleav": 4.0, "motif": 2.0, "tree": 2.0,
                  "mass": 1.0, "gate": 0.5, "analog": 2.0, "lgbmb": 0.5}


# ANCHOR-ON-BEST measurement (2026-12-13): lgbmb-led weights over the same
# eight shipped-path members; predict.py --fuse-anchor is the shipping
# vehicle, this is the paired-decision instrument. Suffix-riding ("fusea"),
# default off: off path is byte-identical (no new keys, no new compute).
ANCHOR_MEMBERS = ["hung", "cleav", "motif", "tree", "mass", "gate", "analog", "lgbmb"]
ANCHOR_WEIGHTS = {"lgbmb": 4.0, "hung": 1.0, "cleav": 1.0, "motif": 0.5,
                  "tree": 0.5, "analog": 0.5, "mass": 0.25, "gate": 0.125}


# DROP-WEAK measurement (2026-12-14, RATE-COMPASS item 2): dilution-is-
# everything test over the three members that ever beat 0.47 on the shipped
# path (lgbmb/hung/cleav); predict.py --fuse-weak is the shipping vehicle,
# this is the paired-decision instrument. Suffix-riding ("fusew"), default
# off: off path is byte-identical (no new keys, no new compute).
WEAK_MEMBERS = ["lgbmb", "hung", "cleav"]
WEAK_WEIGHTS = {"lgbmb": 4.0, "hung": 1.0, "cleav": 1.0}
# FIT-WEIGHTS (2026-12-14, RATE-COMPASS item 3): learned RRF-blend over all 8
# fused members (fit on rankdump seed33, honest seed44). Suffix-riding
# ("fusef"), default off: off path is byte-identical (no new keys, no compute).
FIT_MEMBERS = ["hung", "cleav", "motif", "tree", "mass", "gate", "analog", "lgbmb"]
FIT_WEIGHTS = {"hung": 2.2236, "cleav": 1.896, "motif": 0.0101, "tree": 1.9393,
               "mass": 0.0102, "gate": 0.0726, "analog": 0.4749, "lgbmb": 1.3732}
FITNP_MEMBERS = FIT_MEMBERS + ["np"]
FITNP_WEIGHTS = dict(FIT_WEIGHTS, **{"np": 0.5})  # N2-fusion: FIT blend + np voice (prior 0.5 ~ analog scale; falsifier decides, fit properly later)


def p_fuse_ranked(ranked_by_variant, members=None, weights=None, k=25, base=60.0):
    """Weighted RRF 1/(base+rank) over member ranked lists. Same rule/shape as
    predict.py P-fusion (one math, two call sites; mirror-tested equal).
    Pure, testable; empties skipped; output capped at k."""
    if members is None:
        members = P_FUSE_MEMBERS
    if weights is None:
        weights = P_FUSE_WEIGHTS
    sc = {}
    for v in members:
        w = float(weights.get(v, 1.0))
        lst = (ranked_by_variant or {}).get(v) or []
        seen = set()
        for i, key in enumerate(lst):
            if i >= 25 or not key or key in seen:
                continue
            seen.add(key)
            sc[key] = sc.get(key, 0.0) + w / (base + (i + 1))
    return sorted(sc, key=lambda kk: -sc[kk])[:k]
def adct_rerank(ranked, qadduct, key2adduct, keep1=True):
    """Adduct-consistency boost (P6-ADCT, 2026-12-14): stable re-rank of an
    already-ranked list; candidates whose first-occurrence train adduct equals
    the query adduct move ahead of non-matching ones. Recall-locked (re-rank
    only, never drops) and KEEP1-strict (rank1 never moves). Missing query
    adduct or empty map -> unchanged list. Pure, testable."""
    ranked = list(ranked or [])
    if len(ranked) < 2:
        return ranked
    if qadduct is None or qadduct in ("", "None"):
        return ranked
    if not key2adduct:
        return ranked
    if keep1:
        head, tail = ranked[0], ranked[1:]
    else:
        head, tail = None, list(ranked)
    order = sorted(range(len(tail)),
                   key=lambda i: (0 if key2adduct.get(str(tail[i])) == qadduct else 1, i))
    boosted = [tail[i] for i in order]
    return ([head] + boosted) if keep1 else boosted

def oracle_aggregates(z_ranks, pool_hits, recall_hits):
    """ORACLE staged-truth aggregates over per-query z truth ranks.

    z_ranks: 1-indexed full-order positions (0 = absent/unranked).
    MRR@All = mean(1/rank) uncapped; MRR@25 = mean(1/rank if rank<=25 else 0).
    median_rank = median over positive ranks (None if none ranked).
    Pure, testable.
    """
    n = len(z_ranks) if z_ranks else 0
    if not n:
        return {"on": True, "n": 0, "mrr_all": 0.0, "mrr25": 0.0,
                "median_rank": None, "frac_absent": 1.0,
                "pool_hit": 0.0, "recall1500": 0.0}
    mrr_all = sum((1.0 / r for r in z_ranks if r and r > 0), 0.0) / n
    mrr25 = sum((1.0 / r for r in z_ranks if r and 0 < r <= 25), 0.0) / n
    pos = sorted(r for r in z_ranks if r and r > 0)
    if pos:
        mid = len(pos) // 2
        median_rank = float(pos[mid]) if len(pos) % 2 else (pos[mid - 1] + pos[mid]) / 2.0
    else:
        median_rank = None
    return {"on": True, "n": int(n), "mrr_all": float(mrr_all), "mrr25": float(mrr25),
            "median_rank": median_rank,
            "frac_absent": float((n - len(pos)) / n),
            "pool_hit": float(sum(pool_hits) / n) if pool_hits else 0.0,
            "recall1500": float(sum(recall_hits) / n) if recall_hits else 0.0}

# BET-EVOLVE genome defaults (replication queue #3): neutral = legacy behavior
# bit-identically (wl/wa/wf/rl/ra/rf = 1.0, casc_z = 3.0, rout_* = legacy gates).
# The canary fits these on class2 n=50 (never class3); knobs ride --flags below
# and are recorded in every output JSON for traceability (like qpeak/qloss).
FUSION_DEFAULTS = {"wl": 1.0, "wa": 1.0, "wf": 1.0, "rl": 1.0, "ra": 1.0,
                   "rf": 1.0, "casc_z": 3.0, "rout_lib": 0.5,
                   "rout_bin": 0.4, "rout_binw": 0.4,
                   "mass_replace": 0.0, "recall_topk": 0.0,
                   "funnel_off": 0.0, "lossgate": 0.0, "dump_scores": 0.0,
                   "prune_window": 0.0, "lib_tau": 0.0, "fp_neural": 0.0}


TRAIN_COLS = ["inchikey14", "normalized_smiles", "precursor_mz",
              "adduct", "instrument_type", "ms2_mzs", "ms2_normalized_intensities"]


def load_table(path: str, train: bool = True) -> dict:
    """Parquet -> table dict (single-pass columnar, no to_pydict ragged).

    Row order == parquet order, so mask splits stay identical. String columns
    are coerced with str() (None-safe). Spectra stay numpy views sharing one
    f64 values buffer per batch (nulls = empty ranges) via nh.aslist paths.

    Single pass (Knob A): strings/prec/adduct + spectra + CE all come from the
    SAME iter_batches window. No batch.to_pydict() call (it materialized the
    ragged ms2 lists at ~36KB/row and OOMed every full load at batch 2).
    CE still rides the proven _load_ce_column helper (scalar/list column,
    tens of MB transient -- not the OOM driver). Wire format unchanged.
    """
    try:
        import pyarrow.parquet as pq
    except ImportError:
        raise SystemExit("parquet input needs requirements-train.txt (CI/diagnostic only) -- production runs use the slim store (data/slim)")
    if train:
        want = ["inchikey14", "normalized_smiles", "precursor_mz",
                "adduct", "instrument_type", "ms2_mzs",
                "ms2_normalized_intensities"]
    else:
        want = ["molecule_id", "precursor_mz", "adduct", "instrument_type",
                "ms2_mzs", "ms2_normalized_intensities"]
    pf = pq.ParquetFile(path, memory_map=True)
    nb = pf.num_row_groups
    key14, smiles, instrument, mid = [], [], [], []
    prec, adduct, mzs, ints = [], [], [], []
    seen = 0
    for bi, batch in enumerate(pf.iter_batches(batch_size=65_536, columns=want)):  # Knob C: 65k batches (slimbuild BATCH), 4x smaller peak batch buffer + tighter heartbeat
        n = batch.num_rows
        _names = batch.schema.names
        _idx = {nm: _names.index(nm) for nm in _names}
        if train:
            key14.extend(str(x) for x in batch.column(_idx["inchikey14"]).to_pylist())
            smiles.extend(str(x) for x in batch.column(_idx["normalized_smiles"]).to_pylist())
            instrument.extend(str(x) for x in batch.column(_idx["instrument_type"]).to_pylist())
        else:
            mid.extend(str(x) for x in batch.column(_idx["molecule_id"]).to_pylist())
            instrument.extend(str(x) for x in batch.column(_idx["instrument_type"]).to_pylist())
        prec.extend(float(x) for x in batch.column(_idx["precursor_mz"]).to_pylist())
        adduct.extend(str(x) for x in batch.column(_idx["adduct"]).to_pylist())
        _mcol = batch.column(_idx["ms2_mzs"])
        _icol = batch.column(_idx["ms2_normalized_intensities"])
        _mv = _mcol.flatten().to_numpy(zero_copy_only=False)
        _mo = _mcol.offsets.to_numpy(zero_copy_only=False)
        _iv = _icol.flatten().to_numpy(zero_copy_only=False)
        _io = _icol.offsets.to_numpy(zero_copy_only=False)
        for _ri in range(n):
            mzs.append(_mv[_mo[_ri]:_mo[_ri + 1]])
            ints.append(_iv[_io[_ri]:_io[_ri + 1]])
        seen += n
        print(f"LOAD batch {bi + 1} rows={seen} (+{n})", flush=True)
    n = seen
    T = {}
    if train:
        T["key14"] = key14
        T["smiles"] = smiles
        T["instrument"] = instrument
    else:
        T["mid"] = mid
        T["instrument"] = instrument
    T["prec"] = prec
    T["adduct"] = adduct
    T["mzs"] = mzs
    T["ints"] = ints
    try:
        T["bpint"] = _load_opt_column(path, "base_peak_intensity", n, kind="float")
    except Exception:
        T["bpint"] = [None] * n
    _ = nb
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
    missing/unreadable column degrades to all-None (engine falls back).

    Knob D: batched read (65k windows, same proven _ce_single per value).
    The old one-shot read_table materialized all 2.5M CE lists at once
    (100s of MB transient for list-type CE); batching keeps peak at one
    window. Length-mismatch still degrades to all-None."""
    try:
        try:
            import pyarrow.parquet as pq
        except ImportError:
            raise SystemExit("parquet input needs requirements-train.txt (CI/diagnostic only) -- production runs use the slim store (data/slim)")
        pf = pq.ParquetFile(path, memory_map=True)
        out = []
        for batch in pf.iter_batches(batch_size=65_536, columns=["collision_energy_ev"]):
            try:
                col = batch.column(0).to_pylist()
            except Exception:
                col = [None] * batch.num_rows
            out.extend(_ce_single(v) for v in col)
        if len(out) != n:
            return [None] * n
        return out
    except Exception:
        return [None] * n


def _load_opt_column(path, col, n, kind="float"):
    """Optional single-value column (B1 base_peak_intensity, B2 ionization_mode).

    Never raises: missing/unreadable column or length mismatch degrades to
    all-None. Batched read (65k windows, same pattern as _load_ce_column).
    kind="float" -> float-or-None per value; kind="str" -> stripped str-or-None.
    """
    try:
        try:
            import pyarrow.parquet as pq
        except ImportError:
            raise SystemExit("parquet input needs requirements-train.txt (CI/diagnostic only) -- production runs use the slim store (data/slim)")
        pf = pq.ParquetFile(path, memory_map=True)
        if col not in pf.schema.names:
            return [None] * n
        out = []
        for batch in pf.iter_batches(batch_size=65_536, columns=[col]):
            try:
                vals = batch.column(0).to_pylist()
            except Exception:
                vals = [None] * batch.num_rows
            for v in vals:
                if kind == "str":
                    try:
                        s = str(v).strip()
                        out.append(s if s and s != "None" else None)
                    except Exception:
                        out.append(None)
                else:
                    try:
                        f = float(v)
                        out.append(f if f == f else None)
                    except (TypeError, ValueError):
                        out.append(None)
        if len(out) != n:
            return [None] * n
        return out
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


def _sigterm_loud(signum, frame):
    """Host asked us to die: kill our child, scream state, then go.

    Bare os._exit orphans the engine + fork workers and pins Complete
    job (the -n10e 39-min UI wall) â terminate the child first so the
    runner can finish cleanup.
    """
    try:
        _eng = globals().get("_ENGINE_REF")
        if _eng is not None and getattr(_eng, "p", None) is not None:
            try:
                _eng.p.terminate()
            except Exception:
                pass
    except Exception:
        pass
    rss, avail = _mem_state()
    try:
        print("LOUD-SIGTERM host shutdown rss_mb=" + str(rss) + " memavail_mb=" + str(avail), flush=True)
    except Exception:
        pass
    try:
        if _STATUS_PATH:
            with open(_STATUS_PATH, "a") as sf:
                sf.write("SIGTERM host shutdown\n")
    except Exception:
        pass
    os._exit(143)


def _mem_watch(stop, interval=20.0):
    while not stop.wait(interval):
        rss, avail = _mem_state()
        print("LOUD-MEM rss_mb=" + str(rss) + " memavail_mb=" + str(avail), flush=True)


class _Engine:
    """Persistent sengine worker: preload once, then one JSON line per query."""

    def __init__(self, bin_path, qpeak=0.05, qloss=0.01, fusion=None, store=None, held=None):
        self.p = subprocess.Popen([bin_path, "sengine"], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, text=True, bufsize=1,
                                  stderr=subprocess.DEVNULL)
        params = {"qpeak": qpeak, "qloss": qloss}
        if store is not None:
            # E1: engine-owned store â the engine resolves library + query
            # spectra from slim itself; no preload chunks cross the pipe.
            params["store"] = str(store)
        if held:
            params["held"] = [str(k) for k in held]
        params.update(FUSION_DEFAULTS)
        params.update(fusion or {})
        self.p.stdin.write(json.dumps({"params": params}) + "\n")
        self.p.stdin.flush()
        ready = self.p.stdout.readline()
        if "ready" not in ready:
            raise RuntimeError("sengine not ready: " + ready[:200])

    def preload(self, chunk_lines):
        """Stream pre-serialized table chunks (protocol v2); no reply yet."""
        for ln in chunk_lines:
            self.p.stdin.write(ln + "\n")
        self.p.stdin.flush()

    def preload_done(self):
        self.p.stdin.write(json.dumps({"preload_done": True}) + "\n")
        self.p.stdin.flush()
        line = self.p.stdout.readline()
        if "ready" not in line:
            raise RuntimeError("sengine table not ready: " + line[:200])

    def query(self, qmsg, timeout=600.0):
        self.p.stdin.write(json.dumps(qmsg) + "\n")
        self.p.stdin.flush()
        # Hang guard: a dead engine fails loud instead of pinning run mask.
        r, _, _ = select.select([self.p.stdout], [], [], timeout)
        if not r:
            raise TimeoutError("sengine query timed out")
        return json.loads(self.p.stdout.readline())

    def close(self):
        try:
            self.p.stdin.close()
            self.p.wait(timeout=10)
        except Exception:
            try:
                self.p.kill()
            except Exception:
                pass


def structs_call(bin_path, ktable, kidx, precs, adducts, queries):
    """One structs round trip: structure neutrals + query neutral masses."""
    p = subprocess.run([bin_path, "structs"],
                       input=json.dumps({"ktable": ktable, "kidx": kidx, "precs": precs,
                                         "adducts": adducts, "queries": queries}),
                       capture_output=True, text=True, timeout=600)  # hung structs fails loud, never pins the mask
    if p.returncode != 0:
        raise RuntimeError("structs failed: " + (p.stderr or "")[-500:])
    return json.loads(p.stdout)


def build_structs_payload(T: dict, queries) -> tuple:
    """Pure builder for one structs round trip (no binary needed, testable)."""
    lib_keys = [str(k) for k in nh.aslist(T["key14"])]
    ukeys = sorted(set(lib_keys))
    kindex = {k: i for i, k in enumerate(ukeys)}
    sq = [{"qi": int(qi), "prec": float(T["prec"][int(qi)]),
           "adduct": str(T["adduct"][int(qi)])} for qi in queries]
    return (ukeys, [kindex[k] for k in lib_keys],
            nh.asarray_f64(T["prec"]),
            nh.asarray_str(T["adduct"]), sq)


def slim_ukeys(S: dict) -> list:
    """Slim-store selection keys: the same sorted-distinct key strings
    build_structs_payload returns as ukeys, so skeys/masses/key2neutral
    build bit-identically on the slim path. Pure; gates-pinned (E1 RED:
    empty ukeys emptied masses -> every select_task None -> union=0)."""
    return sorted(set(str(k) for k in S["keys"]))


def build_preload_chunks(lib_by_key: dict, Tlib: dict, key2smi: dict,
                          key2neutral: dict, per: int = 500):
    """Library table -> pre-serialized JSON chunk lines (protocol v2).

    tolist/J dumps still happen ONCE per run here, not per query:
    per-query messages carry keys only. Sorted key order for determinism.

    GENERATOR (M207): yields one chunk line at a time â build one, send
    one, drop it. Never materialize the full library in the parent.
    """
    keys = sorted(lib_by_key)
    tce = (Tlib.get("ce") if isinstance(Tlib, dict) else []) or []
    for i in range(0, len(keys), per):
        ks = keys[i:i + per]
        specs = []
        for k in ks:
            ss = []
            for j in lib_by_key.get(k, []):
                ce = None
                try:
                    ce = tce[int(j)]
                    ce = None if ce is None else float(ce)
                    if ce != ce:
                        ce = None
                except Exception:
                    ce = None
                ss.append({"mzs": nh.aslist(Tlib["mzs"][int(j)]),
                           "ints": nh.aslist(Tlib["ints"][int(j)]),
                           "prec": float(Tlib["prec"][int(j)]), "ce": ce})
            specs.append(ss)
        nk = []
        for k in ks:
            v = (key2neutral or {}).get(k)
            nk.append(None if (v is None or v != v) else float(v))
        yield json.dumps({"preload": {
            "keys": ks,
            "smiles": [str(key2smi.get(k, "")) for k in ks],
            "neutrals": nk, "specs": specs}})


def build_preload_chunks_slim(lib_by_key: dict, S: dict, key2smi: dict,
                              key2neutral: dict, per: int = 500):
    """Slim-store preload chunks (same wire format as build_preload_chunks).

    Spectra come from the flat mz_all/int_all buffers (views -> tolist per
    touched row only â the full table is never materialized). CE from the
    flat ce array (NaN -> None). Bit-identical JSON to the parquet path for
    the same rows: same floats, same order, same key sort.
    """
    from . import slim as _SLmod
    keys = sorted(lib_by_key)
    for i in range(0, len(keys), per):
        ks = keys[i:i + per]
        specs = []
        for k in ks:
            ss = []
            for j in lib_by_key.get(k, []):
                mzs, ints = _SLmod.row_spec(S, int(j))
                ss.append({"mzs": nh.aslist(mzs),
                           "ints": nh.aslist(ints),
                           "prec": float(S["prec"][int(j)]),
                           "ce": _SLmod.row_ce(S, int(j))})
            specs.append(ss)
        nk = []
        for k in ks:
            v = (key2neutral or {}).get(k)
            nk.append(None if (v is None or v != v) else float(v))
        yield json.dumps({"preload": {
            "keys": ks,
            "smiles": [str(key2smi.get(k, "")) for k in ks],
            "neutrals": nk, "specs": specs}})


def subset_lib(lib_by_key: dict, keys) -> dict:
    """Library rows for exactly these keys (M211).

    Keys absent from lib_by_key stay absent â the engine skips unknown keys,
    so a subset preload scores identically to a full one (tested).
    """
    return {k: lib_by_key[k] for k in keys if k in lib_by_key}


def union_selected_keys(selected) -> list:
    """Union of cand+pool keys over selected queries, sorted (M211).

    Selection is deterministic, so preloading exactly this set is identical
    to preloading everything: every key a query can touch is in the union.
    sel layout: (qpos, qi, total, cand_keys, pool_keys, prec_q, tsel).
    """
    u = set()
    for sel in selected:
        if sel is None:
            continue
        u.update(sel[3])
        u.update(sel[4])
    return sorted(u)


def _proc_rss(pid):
    """RSS of one child process in MB, or None (Linux runners only)."""
    try:
        with open("/proc/%d/status" % pid) as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) // 1024
    except Exception:
        pass
    return None


def stream_preload(engine, chunks) -> int:
    """Send preload chunks as they are built (M207); preload_done at end.

    The engine is spawned BEFORE the build so lines stream straight into
    it; the parent never holds more than one chunk (~500 keys) beyond the
    tables. Returns the chunk count (for the heartbeat line).
    """
    n = 0
    for ln in chunks:
        engine.preload([ln])
        n += 1
    engine.preload_done()
    return n


def build_engine_query(qrec: dict, cand_keys, pool_keys,
                       qi: int, qnm=None, oracle_truth=None) -> dict:
    """Pure builder for one sengine query, protocol v2 (no binary, testable).

    Keys only â the engine owns the prepared library table from preload.
    Same signature shape as v1 minus the table arguments.
    """
    qm = nh.asarray_f64(qrec["mzs"])
    qi_ = nh.asarray_f64(qrec["ints"])
    ce = qrec.get("ce")
    try:
        ce = None if ce is None else float(ce)
        if ce != ce:
            ce = None
    except (TypeError, ValueError):
        ce = None
    _ad = qrec.get("adduct")
    _ad = None if _ad is None else str(_ad)
    _in = qrec.get("inst")
    _in = None if _in is None else str(_in)
    return {"q": {"mzs": qm, "ints": qi_, "prec": float(qrec["prec"]), "ce": ce,
                  "adduct": _ad, "inst": _in},
            "cand_keys": [str(k) for k in cand_keys],
            "pool_keys": [str(k) for k in pool_keys], "qi": int(qi),
            "qnm": (None if qnm is None else float(qnm)),
            "oracle_truth": (None if oracle_truth is None else str(oracle_truth))}


def build_engine_query_erun(qi: int, cand_keys, pool_keys, qnm=None, oracle_truth=None) -> dict:
    """Pure builder for one E1 sengine query: row-ref + keys, zero spectra.

    The engine resolves the query spectrum (slim row qi) and every cand/pool
    key's spectra from its own store (params.store). Bit-identical scoring
    input to build_engine_query for the same rows â the floats never cross
    the pipe, so there is nothing to drift. No binary, testable.
    """
    return {"qrow": int(qi),
            "cand_keys": [str(k) for k in cand_keys],
            "pool_keys": [str(k) for k in pool_keys], "qi": int(qi),
            "qnm": (None if qnm is None else float(qnm)),
            "oracle_truth": (None if oracle_truth is None else str(oracle_truth))}


def build_engine_mol_query(qrecs: list, cand_keys, pool_keys,
                           qis: list, qnms: list) -> dict:
    """Pure builder for one molecule-batch sengine query (microsec lane).

    S spectra of one molecule, one round trip. Shared cand/pool keys (union
    over the molecule's spectra). S=1 must equal build_engine_query rank-wise
    (single RRF term is monotonic in rank). No binary, testable.
    """
    qs = []
    for r in qrecs:
        qm = nh.asarray_f64(r["mzs"])
        qi_ = nh.asarray_f64(r["ints"])
        ce = r.get("ce")
        try:
            ce = None if ce is None else float(ce)
            if ce != ce:
                ce = None
        except (TypeError, ValueError):
            ce = None
        qs.append({"mzs": qm, "ints": qi_, "prec": float(r["prec"]), "ce": ce})
    return {"qs": qs,
            "cand_keys": [str(k) for k in cand_keys],
            "pool_keys": [str(k) for k in pool_keys],
            "qis": [int(x) for x in qis],
            "qnms": [(None if v is None else float(v)) for v in qnms]}


def mol_union_keys(selected: list) -> tuple:
    """Union cand/pool keys over a molecule's selected spectra (pure)."""
    cand, pool = set(), set()
    for sel in selected:
        if sel is None:
            continue
        cand.update(sel[3])
        pool.update(sel[4])
    return (sorted(cand), sorted(pool))


def sword_stage_applies(raw_level, stage) -> bool:
    """SWORD isolation (non-cumulative) arms: raw 11/12/13 = only stage 1/2/3.

    Cumulative 0-3 keep >= semantics; only-modes apply exactly one stage so
    CE-alone (12) and adduct-alone (13) marginals are measurable. Pure,
    testable; the run block calls this per stage.
    """
    try:
        _raw = int(raw_level or 0)
    except (TypeError, ValueError):
        return False
    _only = {11: 1, 12: 2, 13: 3}.get(_raw, 0)
    if _only:
        return _only == int(stage)
    return _raw >= int(stage)


def pool_parity(exp_cand, exp_pool, got) -> tuple:
    """E2-pool parity: engine lists vs Python select_task lists.

    got = parsed pool_check reply (None or dict). Returns (ok, why):
    null = no store / no engine answer; cand/pool = first divergence.
    """
    if not isinstance(got, dict):
        return (False, "null")
    if exp_cand != list(got.get("cand_keys") or []):
        return (False, "cand")
    if exp_pool != list(got.get("pool_keys") or []):
        return (False, "pool")
    return (True, "")


def sword_cut_cands(cand_keys, key2prec, qprec, ppm=8.5) -> tuple:
    """SWORD-1b: pure prec-ppm window over candidate keys (given value 8.5ppm).

    Returns (kept, n0, n1, fb). Empty-after-cut falls back to uncut (recall
    lock); unknown-prec keys (missing/NaN) are never cut. Pure: no _SE, no
    engine â unit-testable. Analog pool untouched (SWORD-1 pool cut collapsed
    analog 0.17->0.08 on -n50s1: the pool IS the analog channel's working set).
    """
    cand_keys = list(cand_keys)
    n0 = len(cand_keys)
    try:
        tol = qprec * ppm * 1e-6
    except TypeError:
        return cand_keys, n0, n0, None
    kept = [k for k in cand_keys
            if (key2prec.get(str(k)) is None
                or abs(key2prec[str(k)] - qprec) <= tol)]
    if kept:
        return kept, n0, len(kept), 0.0
    return cand_keys, n0, n0, 1.0


def ce_band(ce):
    """CE band mirror of the JS stubs (pure_derived_stub.js / r2_stub.js):

    <=25.0 -> 0, <=50.0 -> 1, else 2. None/NaN -> None (unknown, never cut).
    Pure: arithmetic on a system-direct value, no tables, unit-testable.
    """
    try:
        f = float(ce)
    except (TypeError, ValueError):
        return None
    if f != f:
        return None
    if f <= 25.0:
        return 0
    if f <= 50.0:
        return 1
    return 2


def sword_cut_ce(cand_keys, key2ce, qce) -> tuple:
    """SWORD pure cut 2: same-CE-band candidate cut (recall-locked).

    Returns (kept, n0, n1, fb). Unknown query CE -> no-op; unknown key CE
    kept, never cut (same recall-safety rule as unknown-prec); empty-after
    falls back to uncut. Pure: no _SE, no engine â unit-testable.
    """
    cand_keys = list(cand_keys)
    n0 = len(cand_keys)
    qb = ce_band(qce)
    if qb is None:
        return cand_keys, n0, n0, None
    kept = [k for k in cand_keys
            if (key2ce.get(str(k)) is None
                or ce_band(key2ce[str(k)]) == qb)]
    if kept:
        return kept, n0, len(kept), 0.0
    return cand_keys, n0, n0, 1.0


def sword_cut_adduct(cand_keys, key2adduct, qadduct) -> tuple:
    """SWORD pure cut 3: exact-adduct string match (recall-locked).

    Returns (kept, n0, n1, fb). Missing query adduct (None/""/"None" from
    the str() coercion) -> no-op; unknown key adduct kept, never cut;
    empty-after falls back to uncut. Zero mass math. Unit-testable.
    """
    cand_keys = list(cand_keys)
    n0 = len(cand_keys)
    if qadduct is None or qadduct == "" or qadduct == "None":
        return cand_keys, n0, n0, None
    kept = [k for k in cand_keys
            if (key2adduct.get(str(k)) is None
                or key2adduct[str(k)] == qadduct)]
    if kept:
        return kept, n0, len(kept), 0.0
    return cand_keys, n0, n0, 1.0


def fppm_filter(cand_keys, qnm, ppm, fppm_idx, fppm_masses):
    """R2 vectorized formula gate (pure, testable).

    Keeps keys whose precomputed monoisotopic mass is within ppm of qnm, plus
    unknown-formula keys (NaN mass or missing index) which pass open -- exactly
    matching input_plugs.formula_consistent's unknown->True rule. Returns the
    original list when ppm<=0, unfed (empty index/masses), invalid qnm, or when
    the mask would empty the shortlist (non-empty keep). No regex, no per-key
    Python mass math: one dict-index gather + one numpy mask.
    """
    try:
        ck = [str(k) for k in (cand_keys or [])]
        if not ck:
            return list(cand_keys or [])
        try:
            pv = float(ppm or 0.0)
        except Exception:
            return list(cand_keys)
        if not (pv > 0):
            return list(cand_keys)
        try:
            q = float(qnm)
        except Exception:
            return list(cand_keys)
        if q != q or q <= 0:
            return list(cand_keys)
        if not fppm_idx or not fppm_masses:
            return list(cand_keys)
        import numpy as _np
        with _np.errstate(divide="ignore", invalid="ignore"):
            _mm = _np.array(
                [fppm_masses[fppm_idx[k]] if fppm_idx.get(k, -1) >= 0 else _np.nan
                 for k in ck], dtype=_np.float64)
            _ok = _np.isnan(_mm) | (_np.abs(q - _mm) / _mm * 1e6 <= pv)
        _kept = [k for k, ok in zip(ck, _ok.tolist()) if ok]
        return _kept if _kept else list(cand_keys)
    except Exception:
        try:
            return list(cand_keys)
        except Exception:
            return cand_keys


def select_task(task):
    """One query's key selection (engine-free; runs in forked workers).

    task = (qpos, qi, total). Returns (qpos, qi, total, cand_keys, pool_keys,
    prec_q, tsel_ms) or None when the query has no neutral mass.
    """
    import time
    t0 = time.perf_counter()
    qpos, qi, total = task
    qi = int(qi)
    qnm = _SE["qnm"].get(qi)
    if qnm is None:
        return None
    tol = qnm * _SE["ppm"] * 1e-6
    lo = nh.searchsorted(_SE["masses"], qnm - tol)
    hi = nh.searchsorted(_SE["masses"], qnm + tol, side="right")
    if hi <= lo:
        return None
    cand_keys = [str(k) for k in _SE["skeys"][lo:hi]]
    cand_set = set(cand_keys)
    # analog pool: precursor +-50 Da library window, excluding candidates,
    # nearest-first (mirrors the old bisect + dist sort; engine funnels it)
    precs = _SE["lib_precs"]
    pkeys = _SE["lib_pkeys"]
    prec_q = float(_SE["qprec"].get(qi))
    plo = bisect_left(precs, prec_q - 50.0)
    phi = bisect_right(precs, prec_q + 50.0, lo=plo)
    near = []
    for idx in range(plo, phi):
        k = pkeys[idx]
        if k in cand_set:
            continue
        near.append((abs(precs[idx] - prec_q), k))
    near.sort(key=lambda t: t[0])
    pool_keys = [k for _, k in near[:1500]]
    if _SE.get("inst_bonus"):
        try:
            pool_keys = IP.pool_rerank_by_instrument(
                pool_keys, _SE.get("key2inst") or {}, _SE.get("qinst", {}).get(qi, ""))
        except Exception:
            pass
    # FPPM-GATE R2: vectorized formula-mass gate over precomputed pool masses.
    # No per-candidate regex (V1b hot-path fix): masses computed ONCE per unique
    # formula at pool-build time (pool_formula.f64.zst); the gate is a numpy mask
    # over the shortlist. Unfed (no pool files) => honest no-op; unknown formula
    # (NaN mass) passes open; non-empty keep required (never empty the pool).
    # formula_consistent stays as the single-check API in input_plugs (parity oracle).
    _fppm_v = 0.0
    try:
        _fppm_v = float((_SE.get("formula_ppm") or 0.0))
    except Exception:
        _fppm_v = 0.0
    if _fppm_v:
        try:
            _new = fppm_filter(cand_keys, _SE["qnm"].get(qi), _fppm_v,
                               _SE.get("fppm_idx") or {},
                               _SE.get("fppm_masses") or [])
            cand_keys = _new
            cand_set = set(cand_keys)
        except Exception:
            pass
    tsel = (time.perf_counter() - t0) * 1000.0
    return (qpos, qi, total, cand_keys, pool_keys, prec_q, tsel)


def assemble_row(out, truth, qi, row_order):
    """Engine reply + truth -> (row dict, ranked_z, swap). Pure, testable."""
    row = {}
    ranked_z = None
    for v in row_order:
        ranked = out.get("ranked", {}).get(v, [])
        row[v] = M.reciprocal_rank(truth, ranked)
        if v == "z":
            ranked_z = ranked
    ranked_all = out.get("ranked", {}) or {}
    row["cons"] = M.reciprocal_rank(
        truth, consensus_list({m: ranked_all.get(m, []) for m in CONS_MEMBERS}))
    if _SE.get("fuse"):
        row["fused"] = M.reciprocal_rank(
            truth, p_fuse_ranked({m: ranked_all.get(m, []) for m in P_FUSE_MEMBERS}))
    if _SE.get("anchor_on"):
        row["anchor"] = M.reciprocal_rank(
            truth, p_fuse_ranked({m: ranked_all.get(m, []) for m in P_FUSE_MEMBERS}, P_FUSE_MEMBERS, ANCHOR_WEIGHTS))
    if _SE.get("weak_on"):
        row["weak"] = M.reciprocal_rank(
            truth, p_fuse_ranked({m: ranked_all.get(m, []) for m in WEAK_MEMBERS}, WEAK_MEMBERS, WEAK_WEIGHTS))
    if _SE.get("fit_on"):
        row["fit"] = M.reciprocal_rank(
            truth, p_fuse_ranked({m: ranked_all.get(m, []) for m in FIT_MEMBERS}, FIT_MEMBERS, FIT_WEIGHTS))
    if _SE.get("fitnp_on"):
        row["fitnp"] = M.reciprocal_rank(
            truth, p_fuse_ranked({m: ranked_all.get(m, []) for m in FITNP_MEMBERS}, FITNP_MEMBERS, FITNP_WEIGHTS))
    if _SE.get("adct_on"):
        _fitr = p_fuse_ranked({m: ranked_all.get(m, []) for m in FIT_MEMBERS}, FIT_MEMBERS, FIT_WEIGHTS)
        try:
            row["adct"] = M.reciprocal_rank(truth, adct_rerank(_fitr, (_SE.get("qadduct") or {}).get(qi), _SE.get("key2adduct") or {}))
        except Exception:
            row["adct"] = M.reciprocal_rank(truth, _fitr)
    if _SE.get("rankdump_on"):
        try:
            _SE["rankdump_lists"][int(qi)] = {m: list(ranked_all.get(m, []) or [])[:25] for m in P_FUSE_MEMBERS}
            _SE["rankdump_truth"][int(qi)] = truth
        except Exception:
            pass
    return row, ranked_z, bool(out.get("mass_swap", False))


def mol_group_by_key(selected, qkey_map) -> dict:
    """Q3b per-molecule grouping: selected queries -> {molecule_key: [sel]}.
    Groups by truth key (validation proxy for molecule_id grouping on test).
    Pure, testable; grouping uses keys only, never structures.
    """
    groups: dict = {}
    for sel in selected:
        if sel is None:
            continue
        qi = int(sel[1])
        mk = str(qkey_map.get(qi, qi))
        groups.setdefault(mk, []).append(sel)
    return groups


def tta_qnms(qi, qnm_map, adduct, prec) -> list:
    """Q7 test-time augmentation: self qnm + up to 2 neighbor-adduct qnms.
    Pure; neighbor shifts come from input_plugs (Da deltas vs [M+H]+/[M-H]- frames).
    Returns [(label, qnm)] with Nones dropped, self first.
    """
    out = []
    q0 = qnm_map.get(int(qi))
    if q0 is not None:
        out.append(("self", float(q0)))
    try:
        nbs = IP.adduct_neighbors(str(adduct))
        base = str(adduct)
        for alt in nbs[1:3]:
            try:
                p2 = IP.retry_precisions(float(prec), base, str(alt))
                # neighbor qnm = shifted prec under self adduct frame approx:
                # reuse structs shift via prec delta (method-light, no binary).
                if q0 is not None:
                    # shift qnm by the same prec delta (neutral preserved).
                    dq = float(p2) - float(prec)
                    out.append((str(alt), float(q0) + dq))
            except Exception:
                continue
    except Exception:
        pass
    # dedupe near-identical
    uniq = []
    for lab, v in out:
        if v is None or v != v:
            continue
        if all(abs(v - u[1]) > 1e-6 for u in uniq):
            uniq.append((lab, v))
    return uniq[:3]


_SE = {}

_STATUS_PATH = None

_ENGINE_REF = None

_LAST_PHASE = "boot"


def _audit_phase(tag):
    global _LAST_PHASE
    _LAST_PHASE = str(tag)
    try:
        _r, _av = _mem_state()
    except Exception:
        _r, _av = -1, -1
    try:
        print("PHASE " + str(tag) + " rss_mb=" + str(_r), flush=True)
    except Exception:
        pass
    try:
        if _STATUS_PATH:
            with open(_STATUS_PATH, "a") as _sf:
                _sf.write("PHASE " + str(tag) + " rss_mb=" + str(_r) + " memavail_mb=" + str(_av) + "\n")
    except Exception:
        pass


def _cleanup_engine():
    """Best-effort child cleanup on any Python-raised exit (atexit).

    An unclosed engine pipe orphans the rust child and pins the runner's
    Complete job behind a step that already failed (the -n10e 39-min UI
    wall shape). SIGTERM goes through _sigterm_loud instead â atexit
    never runs on os._exit.
    """
    try:
        _eng = globals().get("_ENGINE_REF")
        if _eng is not None:
            try:
                _eng.close()
            except Exception:
                pass
    except Exception:
        pass


def score_one(sel, engine):
    """Score one selected query through the shared preloaded engine (parent).

    sel = select_task output. Returns the standard results tuple
    (qi, row, plen, ranked_z, line, swap); never raises.
    """
    qpos, qi, total, cand_keys, pool_keys, prec_q, tsel = sel
    V_ = _SE["variants"]
    _otruth = None
    if _SE.get("oracle"):
        try:
            _otruth = str((_SE.get("qkey") or {}).get(int(qi), "")) or None
        except Exception:
            _otruth = None
    if _SE.get("erun"):
        # E1: row-ref + keys only â the engine owns the spectra.
        qmsg = build_engine_query_erun(qi, cand_keys, pool_keys,
                                       _SE["qnm"].get(qi), _otruth)
    else:
        qrec = {"mzs": _SE["qmzs"][qi], "ints": _SE["qints"][qi], "prec": prec_q,
                "ce": (_SE.get("qce") or {}).get(qi),
                "adduct": (_SE.get("qadduct") or {}).get(qi),
                "inst": (_SE.get("qinst") or {}).get(qi)}
        # B1: raw base-peak counts ride the qrec (python-side quality weight;
        # engine ignores the extra key). Plain 8sp statement: dict.get never
        # throws, so no try/except (which once stranded qmsg — M1274 class).
        qrec["bpint"] = (_SE.get("qbpint") or {}).get(qi)
        qmsg = build_engine_query(qrec, cand_keys, pool_keys, qi,
                                  _SE["qnm"].get(qi), _otruth)
    try:
        out = engine.query(qmsg)
    except Exception as e:
        print("sengine failed on q=" + str(qi) + " (" + str(e)[:120] + "), skipping", flush=True)
        return None
    truth = str(_SE["qkey"][qi])
    # ORACLE: stash per-variant full-order truth ranks (engine-echoed,
    # measure-only). Keyed by int qi; missing/odd shapes stay absent.
    try:
        if _SE.get("oracle"):
            _or = out.get("oracle_rank")
            if isinstance(_or, dict) and _or:
                _SE.setdefault("oracle_ranks", {})[int(qi)] = {str(_k): int(_v) for _k, _v in _or.items()}
    except Exception:
        pass
    row, ranked_z, swap = assemble_row(out, truth, qi, V_)
    # LGBM pairs: one compact record per query (keys + labels + channel
    # score lists in cand_keys order). TTA multi-attempt path has no cols
    # (ranked-list fusion only) so those queries contribute nothing â noted.
    try:
        _dp = _SE.get("dump_pairs")
        if _dp is not None:
            _sc = out.get("scores") or {}
            _sk = out.get("score_keys")
            _ck = [str(_k) for _k in (list(_sk) if isinstance(_sk, list) and _sk else cand_keys)]
            _rec = {"qi": int(qi), "keys": _ck,
                    "y": [1 if _k == truth else 0 for _k in _ck], "s": {}}
            for _v in V_:
                _col = _sc.get(_v)
                if isinstance(_col, list) and len(_col) == len(_ck):
                    _rec["s"][_v] = [float(_x) for _x in _col]
            for _qn in ("qbpeak", "qion", "qinstfam", "qinstknown", "qadslot"):
                _col = _sc.get(_qn)
                if isinstance(_col, list) and len(_col) == len(_ck):
                    _rec["s"][_qn] = [float(_x) for _x in _col]
            if _rec["s"]:
                _dp.append(_rec)
    except Exception:
        pass
    # N-STUBS measure-only: LIB_TAU would-gate + fp_neural seam probe.
    # Never touches ranked lists; legacy-identical by construction.
    try:
        if _SE.get("stub_flags", {}).get("lib_tau"):
            _lt = _SE["stub_flags"]["lib_tau"]
            _ls = (out.get("scores") or {}).get("lib")
            _ck = [str(_k) for _k in cand_keys]
            _wg = NST.libtau_wouldgate(_ls, _ck, truth, _lt)
            row["libtau_wouldgate"] = _wg
            _SE["libtau_wouldgate_n"] = _SE.get("libtau_wouldgate_n", 0) + _wg
            _SE["libtau_wouldgate_d"] = _SE.get("libtau_wouldgate_d", 0) + 1
        if _SE.get("stub_flags", {}).get("fp_neural"):
            if not _SE.get("fpneural_logged"):
                print("fpneural: matrix not wired, channel absent (stub seam only)", flush=True)
                _SE["fpneural_logged"] = True
            row["fpneural_absent"] = 1
    except Exception:
        pass
    # I6 funnel recall probe: truth in echoed prefilter top-K? (None = probe off)
    try:
        _ptk = out.get("prefilter_topk")
        if isinstance(_ptk, list) and _ptk:
            _SE.setdefault("recall_hits", []).append(1.0 if truth in [str(k) for k in _ptk] else 0.0)
    except Exception:
        pass
    line = ("shard " + str(_SE["shard"]) + " " + str(qpos + 1) + "/" + str(total) + " ("
            + str(int(100 * (qpos + 1) / max(1, total))) + "%) q=" + str(qi) + " pool="
            + str(len(cand_keys)) + " " + " ".join(v + "=" + ("%.2f" % row[v]) for v in V_)
            + " tsel=" + ("%.0f" % tsel)
            + " tm=" + ",".join("%.0f" % t for t in (out.get("timing") or [])))
    print(line, flush=True)  # HEARTBEAT: parent prints as it scores
    # GOOD-PROBE: surface the v8 rank-1-by-mass swap signal (was discarded â
    # old probes could never see the mass channel they were sent to check).
    return (qi, row, len(cand_keys), ranked_z, line, swap)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--mask", choices=["class2", "class3", "cross"], default="class2")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ppm", type=float, default=8.5)
    ap.add_argument("--rust-bin", default="rust-bitvec/target/release/binvec")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--qpeak", type=float, default=0.05)
    ap.add_argument("--qloss", type=float, default=0.01)
    ap.add_argument("--wl", type=float, default=1.0)
    ap.add_argument("--wa", type=float, default=1.0)
    ap.add_argument("--wf", type=float, default=1.0)
    ap.add_argument("--rl", type=float, default=1.0)
    ap.add_argument("--ra", type=float, default=1.0)
    ap.add_argument("--rf", type=float, default=1.0)
    ap.add_argument("--casc-z", type=float, default=3.0)
    ap.add_argument("--rout-lib", type=float, default=0.5)
    ap.add_argument("--rout-bin", type=float, default=0.4)
    ap.add_argument("--rout-binw", type=float, default=0.4)
    # I6 input plugs (all legacy-default OFF: 0 = old path byte-for-byte).
    ap.add_argument("--inst-bonus", type=int, default=0,
                    help="1 = re-rank analog pool with instrument-family matches first")
    ap.add_argument("--adduct-retry", type=int, default=0,
                    help="1 = second structs pass for queries with no neutral mass (neighbor adducts)")
    ap.add_argument("--mass-replace", type=int, default=0,
                    help="1 = v8 rank-1-by-mass replace at assemble (engine follow-up; helper stub-green)")
    ap.add_argument("--recall-topk", type=float, default=0.0,
                    help="0 = off; else engine echoes first-K funnel pool keys for recall scoring (suffix rider 'recall<N>' also sets this; explicit flag wins)")
    ap.add_argument("--arm", default="blind", choices=["blind", "t2", "pb", "sub"],
                    help="validation arm, EXPLICIT (M471: replaces magic -t2/-pb suffix parsing). blind = strict strip (default); t2 = true-class2 (class2 only); pb = phonebook (lift key-exclusion); sub = submission-identical (class3-only: full holdout, per-molecule RRF, top-25 cells, MRR@25 per molecule). Legacy suffix -t2/-pb still honored ONLY when --arm=blind, and logs a LEGACY warning.")
    ap.add_argument("--funnel-off", type=int, default=0,
                    help="1 = disable Jaccard prefilter (I6 A/B: donor-retention question)")
    ap.add_argument("--loss-gate", type=int, default=0,
                    help="1 = demote candidates failing diagnostic-loss/subformula gate (R2)")
    ap.add_argument("--pool-check", type=int, default=0,
                    help="1 = E2-pool parity: engine rebuilds neutral window + analog pool per query, Python compares key-for-key (expects 1.0000; needs slim store, else nulls)")
    ap.add_argument("--dump-scores", type=int, default=0,
                    help="1 = collect per-candidate per-channel pairs for LightGBM OOF training (suffix -dump sets this; no new workflow inputs, M235)")
    ap.add_argument("--sword-prec", type=int, default=0, choices=[0, 1, 2, 3, 11, 12, 13],
                    help="SWORD pure-cut level, cumulative and sequential: 0=off, 1=+prec-ppm, 2=+CE-band, 3=+adduct-exact. Isolation arms (non-cumulative): 11=prec-only, 12=CE-only, 13=adduct-only. Each stage recall-locked (empty->uncut, unknown->kept)")
    ap.add_argument("--formula-ppm", type=float, default=0.0,
                    help="0 = off; else formula-gate primitive ppm (wiring-ready for COCONUT/fingerprint lane)")
    ap.add_argument("--mol-rrf", type=int, default=0,
                    help="Q3b per-molecule RRF: RRF-fuse per-spectrum ranked lists within each truth-key group (validation proxy for molecule_id consensus on test); assigns fused list to every query in the group")
    ap.add_argument("--tta", type=int, default=0,
                    help="Q7 test-time augmentation: self + up to 2 neighbor-adduct qnms per query, RRF-fused per variant (wall x3, off by default)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--out-suffix", default="",
                    help="inserted before the extension of --out, e.g. '-binwprobe'; "
                         "probes must use one so they never clobber fleet shard files")
    ap.add_argument("--slim-dir", default="data/slim",
                    help="preconverted slim store (scripts/build_slim.py). "
                         "Used automatically when its manifest.json exists; "
                         "otherwise the parquet path runs (fallback).")
    ap.add_argument("--erun", type=int, default=1,
                    help="1 = E1 engine-owned store: the engine resolves spectra "
                         "from slim itself (params.store); zero preload chunks, "
                         "zero per-query spectra JSON. Off = protocol v2.")
    a = ap.parse_args()
    if "poolcheck" in (a.out_suffix or ""):
        a.pool_check = 1  # input-cap: workflow_dispatch allows max 25 inputs; bench flag rides the suffix
    if "e2pool" in (a.out_suffix or ""):
        a.pool_check = 1  # E2: parity-verify first, then substitute engine lists
        a.e2pool = 1
    if "r3sel" in (a.out_suffix or ""):
        a.r3sel = 1  # R3: engine rebuilds full selection; exact parity expected, scoring stays Python's
    if "oracle" in str(a.out_suffix or "").lower():
        a.oracle = 1  # ORACLE staged-truth grading: held truths preload metadata-only + engine echoes truth rank (class2-only)
    if "noslim" in (a.out_suffix or ""):
        a.slim_dir = "none"  # force parquet path (sub-arm reference runs; M1259)
    if "-dump" in (a.out_suffix or ""):
        a.dump_scores = 1  # LightGBM pairs ride the suffix (no new workflow inputs, M235)
    # recall-topk rides the suffix too (M471 25-input cap: 'recall<N>' in
    # suffix sets K; explicit --recall-topk flag wins when nonzero).
    if not float(getattr(a, "recall_topk", 0.0) or 0.0):
        import re as _re
        _m = _re.search(r"recall(\d+(?:\.\d+)?)", str(a.out_suffix or ""))
        if _m:
            try:
                a.recall_topk = float(_m.group(1))
            except Exception:
                pass
    # SEED-RIDER (M2559b18, 25-input cap: workflow is at 25 inputs, no new flag;
    # seed<N> in suffix overrides --seed so held-out xinst evals get a disjoint
    # RNG stream without a workflow change; post-hoc qidx overlap must read 0
    # before any train/eval claim, Q1f precedent).
    import re as _re2
    _sm = _re2.search(r"seed(\d+)", str(a.out_suffix or ""))
    if _sm:
        try:
            a.seed = int(_sm.group(1))
        except Exception:
            pass
    # 25-input cap: Q3b/Q7 flags ride the suffix (no new workflow inputs, M235).
    if "molrrf" in (a.out_suffix or ""):
        try:
            a.mol_rrf = 1
        except Exception:
            pass
    if "val2x" in (a.out_suffix or ""):
        try:
            a.val2x = 1  # VAL2X board-proxy: per-molecule official grading (measure-only)
        except Exception:
            pass
    if "tta" in (a.out_suffix or "").lower():
        try:
            a.tta = 1
        except Exception:
            pass
    # FPPM (formula gate live, default-OFF legacy-identical; suffix rider per M235 25-input cap).
    # Bare fppm (any canary tail, e.g. -fppm1) => 8.5ppm; explicit value only as
    # -fppm<ppm>ppm (e.g. -fppm20ppm). Unfed (no pool table) => honest no-op.
    # (V1c: canary digits used to parse as the ppm value; fixed 2026-12-03.)
    _fppm_s = str(a.out_suffix or "").lower()
    _fppm_m = _re.findall(r"fppm(\d+(?:\.\d+)?)ppm", _fppm_s)
    if _fppm_m:
        try:
            a.formula_ppm = float(_fppm_m[0])
        except Exception:
            pass
    elif "fppm" in _fppm_s:
        try:
            a.formula_ppm = 8.5
        except Exception:
            pass
    # N-STUBS (default-OFF, legacy-identical; no new workflow inputs: the
    # 25-input cap forces all new knobs to ride the suffix, M235 pattern).
    _stub = NST.parse_stub_flags(a.out_suffix or "")
    signal.signal(signal.SIGTERM, _sigterm_loud)
    import atexit as _atexit
    _atexit.register(_cleanup_engine)
    _stop = threading.Event()
    threading.Thread(target=_mem_watch, args=(_stop,), daemon=True).start()
    _rss0, _avail0 = _mem_state()
    print("LOUD-START rss_mb=" + str(_rss0) + " memavail_mb=" + str(_avail0), flush=True)
    out_path = a.out
    if a.out_suffix:
        head, sep, tail = out_path.rpartition("/")
        stem, dot, ext = tail.rpartition(".")
        tail2 = stem + a.out_suffix + dot + ext if dot else tail + a.out_suffix
        out_path = head + sep + tail2 if sep else tail2
    global _STATUS_PATH
    _STATUS_PATH = out_path + ".status"
    try:
        _crash_path = os.path.join("results", "crash" + (a.out_suffix or "") + ".txt")
        _hook0 = sys.excepthook
        def _crash_hook(t, v, tb, _p=_crash_path, _h0=_hook0):
            try:
                import traceback as _tb
                with open(_p, "w") as _f:
                    _f.write("".join(_tb.format_exception(t, v, tb)))
                    try:
                        _cr, _cav = _mem_state()
                    except Exception:
                        _cr, _cav = -1, -1
                    _f.write("\nCRASH-PHASE " + str(_LAST_PHASE) + " rss_mb=" + str(_cr) + " memavail_mb=" + str(_cav) + "\n")
            except Exception:
                pass
            _h0(t, v, tb)
        sys.excepthook = _crash_hook
    except Exception:
        pass
    try:
        with open(_STATUS_PATH, "w") as sf:
            sf.write("STARTED mask=" + str(a.mask) + " shard=" + str(a.shard) + "\n")
    except Exception:
        pass
    # FAIL-FAST arm/mask (M318: misuse refused post-LOAD wasted full setup +
    # 6.4GB load; same refusal set, seconds not minutes. Late guards kept below.
    # Writes PHASE preflight + reason: the smart probe grades by sidecar markers,
    # so a marker-less early exit would misgrade INFRA (retry) instead of RED (fix).)
    _ff_arm = str(getattr(a, "arm", "blind") or "blind")
    _ff_msg = None
    if _ff_arm == "t2" and a.mask != "class2":
        _ff_msg = "ARM-MISUSE: --arm=t2 is class2-only (mask=" + str(a.mask) + ") -- refire with mask=class2"
    if _ff_arm == "sub" and a.mask != "class3":
        _ff_msg = "ARM-MISUSE: --arm=sub is class3-only (mask=" + str(a.mask) + ") -- refire with mask=class3"
    if _ff_msg is not None:
        print(_ff_msg, flush=True)
        _audit_phase("preflight")
        try:
            with open(_STATUS_PATH, "a") as _sf:
                _sf.write(_ff_msg + "\n")
        except Exception:
            pass
        raise SystemExit(_ff_msg)
    # PROBE-V2: engine preflight â fail loud in seconds if the build step
    # produced no binary, instead of dying after LOAD with FileNotFoundError.
    _bin_ok = os.path.isfile(a.rust_bin) and os.access(a.rust_bin, os.X_OK)
    try:
        with open(_STATUS_PATH, "a") as sf:
            sf.write("ENGINE-UP ok=" + str(bool(_bin_ok)) + " size="
                     + str(os.path.getsize(a.rust_bin) if _bin_ok else -1)
                     + " path=" + str(a.rust_bin) + "\n")
    except Exception:
        pass
    if not _bin_ok:
        print("BINARY-MISSING " + str(a.rust_bin), flush=True)
        raise SystemExit(10)
    _audit_phase("preflight")

    S = None
    _slim_manifest = os.path.join(a.slim_dir, "manifest.json")
    if os.path.exists(_slim_manifest):
        from . import slim as SL
        # LOADING DEBUGGER (GATE 0d): load_slim reads the whole ~2.7GB store
        # with zero in-between prints — a slow disk looks like a hang and a
        # host kill looks like code silence. START/DONE walls split them.
        try:
            _slim_files = sorted(os.listdir(a.slim_dir))
            _slim_bytes = 0
            for _fn in _slim_files:
                try:
                    _slim_bytes += os.path.getsize(os.path.join(a.slim_dir, _fn))
                except Exception:
                    pass
            _lr0, _ = _mem_state()
            print("SLIM-LOAD-START files=" + str(len(_slim_files))
                  + " bytes=" + str(_slim_bytes) + " rss_mb=" + str(_lr0), flush=True)
        except Exception:
            pass
        _t_slim0 = __import__("time").time()
        S = SL.load_slim(a.slim_dir)
        _lr1, _ = _mem_state()
        print("SLIM-LOAD-DONE wall_s=%.1f" % (__import__("time").time() - _t_slim0,)
              + " rss_mb=" + str(_lr1), flush=True)
        print("slim store rows=" + str(S["n"]) + " keys=" + str(len(S["keys"]))
              + " codec=" + str(S["manifest"].get("codec")), flush=True)
        T = SL.as_table(S)
    else:
        T = load_table(a.data, train=True)
        try:
            with open(_STATUS_PATH, "a") as _sf:
                _sf.write("LOAD-DONE rows=" + str(len(T["prec"])) + "\n")
        except Exception:
            pass
    _audit_phase("load")
    pool = nh.aslist(V.query_pool(T))
    # ARM RESOLUTION (M471: explicit --arm wins; magic suffix is legacy-only).
    # --arm=blind (default) + suffix -pb/-t2 = legacy path, LOUD warning.
    # --arm=t2/pb ignores the suffix for arm purposes (fail loud on misuse).
    _arm = str(getattr(a, "arm", "blind") or "blind")
    _sfx = str(getattr(a, "out_suffix", "") or "")
    _legacy_pb = "-pb" in _sfx
    _legacy_t2 = "-t2" in _sfx
    if _arm == "pb":
        _pb, _t2 = True, False
    elif _arm == "t2":
        _pb, _t2 = False, True
    elif _arm == "sub":
        _pb, _t2 = False, False
    else:
        _pb, _t2 = _legacy_pb, _legacy_t2
        if _legacy_pb or _legacy_t2:
            print("ARM-LEGACY-WARN suffix=" + _sfx + " implies arm="
                  + ("pb" if _legacy_pb else "t2")
                  + " but --arm=blind; honoring suffix this run â "
                  + "pass --arm explicitly next time", flush=True)
    if _arm == "t2" and a.mask != "class2":
        raise SystemExit("ARM-MISUSE: --arm=t2 is class2-only (mask=" + str(a.mask) + ") -- refire with mask=class2")
    if _arm == "sub" and a.mask != "class3":
        raise SystemExit("ARM-MISUSE: --arm=sub is class3-only (mask=" + str(a.mask) + ") -- refire with mask=class3")
    if _pb and _t2:
        raise SystemExit("ARM-MISUSE: -pb and -t2 are exclusive arms (overlap vs true-novelty)")
    print("ARM-RESOLVED arm=" + _arm + " pb=" + str(bool(_pb)) + " t2=" + str(bool(_t2))
          + " suffix=" + _sfx, flush=True)
    # LGBM pairs (-dump in suffix): engine emits per-cand channel scores,
    # collected per query for OOF ranker training. Additive, probe-neutral.
    _dump = "-dump" in str(getattr(a, "out_suffix", "") or "") or bool(getattr(a, "dump_scores", 0))
    _SE["dump_pairs"] = [] if _dump else None
    _SE["stub_flags"] = _stub
    _SE["fuse"] = ("fusev" in str(getattr(a, "out_suffix", "") or ""))  # P-fusion measurement (suffix-riding, default off; no new workflow inputs)
    _SE["anchor_on"] = ("fusea" in str(getattr(a, "out_suffix", "") or ""))  # anchor-on-best measurement (suffix-riding, default off; no new workflow inputs)
    _SE["weak_on"] = ("fusew" in str(getattr(a, "out_suffix", "") or ""))
    _SE["fit_on"] = ("fusef" in str(getattr(a, "out_suffix", "") or ""))
    _SE["fitnp_on"] = ("fusenp" in str(getattr(a, "out_suffix", "") or ""))  # N2-fusion over FIT+np (suffix-riding, default off; no new workflow inputs)  # fit-weights measurement (suffix-riding, default off; no new workflow inputs)
    _SE["adct_on"] = ("adct" in str(getattr(a, "out_suffix", "") or ""))  # P6 adduct-consistency boost over FIT blend (suffix-riding, default off; no new workflow inputs)
    _SE["bpint_on"] = ("bpint" in str(getattr(a, "out_suffix", "") or ""))  # B1 quality weighting (suffix-riding, default off; no new workflow inputs)
    _SE["rankdump_on"] = ("rankdump" in str(getattr(a, "out_suffix", "") or ""))  # ranklist dump for fit (suffix-riding, default off, no new workflow inputs)
    if _SE.get("rankdump_on"):
        _SE["rankdump_lists"] = {}
        _SE["rankdump_truth"] = {}  # drop-weak measurement (suffix-riding, default off; no new workflow inputs)
    if a.mask == "class2":
        library, queries, _held = V.split_class2(T, pool, a.n, a.seed, phonebook=_pb)
    elif a.mask == "class3":
        library, queries, _held = V.split_class3(T, pool, a.n, a.seed, phonebook=_pb)
    else:
        library, queries, _held = V.split_cross_instrument(T, pool, a.n, a.seed, phonebook=_pb)
    # N5b xinst override (suffix-riding, default path untouched; 2026-12-12).
    if "-xinst" in str(getattr(a, "out_suffix", "") or ""):
        library, queries, _held = V.split_shard_xinstrument(T, pool, a.n, a.seed, phonebook=True)
    _audit_phase("split")
    # one structs round trip: neutrals for the pool + qnm per query.
    # Slim path: neutrals ship IN the store (builder ran structs once), so
    # the per-run call is qnm-only (empty ktable, tiny payload). Same qnm
    # math (Rust adduct table), none of the 2.5M-row JSON.
    if S is not None:
        # Slim: qnm needs queries only â never build the 2.5M-row payload
        # lists. (Same sq shape as build_structs_payload; neutrals ship in S.)
        sq = [{"qi": int(qi), "prec": float(T["prec"][int(qi)]),
               "adduct": str(T["adduct"][int(qi)])} for qi in queries]
        # ukeys is NOT payload-only: skeys/masses/key2neutral below derive
        # from it. Empty ukeys emptied masses -> every select_task None ->
        # union=0 -> all-zero JSON (E1 canary RED). Same SET+ORDER as the
        # parquet path (sorted distinct key strings), so selection is
        # bit-identical; only the structs-bound lists stay empty.
        ukeys = slim_ukeys(S)
        kidx, precs, adducts = [], [], []
        st = structs_call(a.rust_bin, [], [], [], [], sq)
        neutrals = S["neutrals"]
        print("slim neutrals from store keys=" + str(len(neutrals)), flush=True)
    else:
        ukeys, kidx, precs, adducts, sq = build_structs_payload(T, queries)
        st = structs_call(a.rust_bin, ukeys, kidx, precs, adducts, sq)
        neutrals = st["neutrals"]
    qnm = {int(qi): v for qi, v in st["qnm"] if v is not None}
    # I6 adduct retry (zero-score-only): one extra structs pass for queries
    # with no neutral mass, using the first neighbor adduct frame. Merges in
    # only where the first pass failed, so the default path is untouched.
    if a.adduct_retry:
        _failed = [int(qi) for qi in queries if qnm.get(int(qi)) is None]
        if _failed:
            try:
                _sq2 = []
                for _qi in _failed:
                    _orig = str(T["adduct"][int(_qi)])
                    _nbs = IP.adduct_neighbors(_orig)
                    _alt = _nbs[1] if len(_nbs) > 1 else _orig
                    _sq2.append({"qi": int(_qi), "prec": float(T["prec"][int(_qi)]),
                                 "adduct": _alt})
                _st2 = structs_call(a.rust_bin, [], [], [], [], _sq2) if S is not None \
                    else structs_call(a.rust_bin, ukeys, kidx, precs, adducts, _sq2)
                for _qi, _v in _st2.get("qnm", []):
                    if qnm.get(int(_qi)) is None and _v is not None:
                        qnm[int(_qi)] = _v
                print("adduct-retry rescued=" + str(sum(1 for _qi in _failed
                      if qnm.get(int(_qi)) is not None)) + "/" + str(len(_failed)),
                      flush=True)
            except Exception as _e:
                print("adduct-retry skipped (" + str(_e)[:120] + ")", flush=True)
    # struct arrays, stable-sorted by neutral (deterministic tie order).
    # M198: structs emits null for keys with no known-adduct spectra â NaN
    # sorts last and matches no ppm window (honest exclusion, never KeyError).
    def _neutral(k):
        nk = neutrals.get(k)
        return float(nk) if (nk is not None and nk == nk) else float("nan")
    skeys_all = [str(k) for k in ukeys]
    sneu_all = [_neutral(k) for k in ukeys]
    sord = nh.argsort_stable(sneu_all)
    skeys = [skeys_all[i] for i in sord]
    masses = [float(sneu_all[i]) for i in sord]
    # E1 debugger: the count line that would have screamed on the RED canary
    # (skeys=0 -> silent all-zero JSON + probe RED). Zero keys with a loaded
    # store is never legitimate â fail loud, never run leaky/empty.
    print("skeys built n=" + str(len(skeys)) + " ukeys=" + str(len(ukeys)), flush=True)
    _audit_phase("skeys")
    if S is not None and len(skeys) == 0:
        raise SystemExit("E1-EMPTY-SKEYS: slim store gave zero selection keys â refusing silent all-zero run")

    # lib_by_key, grouped (no per-row .at loop over ~2.5M rows).
    # Slim path: key_idx ships IN the store (builder assigned it), so no
    # np.unique over 2.5M strings â straight int grouping. Same mapping.
    lib_arr = nh.asarray_i64(library)
    lib_by_key = {}
    if S is not None:
        _ki = S["key_idx"]
        _keys = S["keys"]
        if len(lib_arr):
            _kilib = [int(_ki[int(i)]) for i in lib_arr]
            srt = nh.argsort_stable(_kilib)
            sk = [_kilib[i] for i in srt]
            bounds = nh.bounds_of_sorted(sk)
            for b, e in zip(bounds[:-1], bounds[1:]):
                lib_by_key[_keys[int(sk[b])]] = [lib_arr[srt[i]] for i in range(b, e)]
        # key2smi: first occurrence per key (builder recorded it).
        key2smi = {str(k): str(v) for k, v in S["smiles"].items()}
        # I6: first-occurrence instrument per key (builder recorded it).
        _inst_tab = S["instruments"]
        key2inst = {str(S["keys"][ki]): str(_inst_tab[int(v)])
                    for ki, v in enumerate(nh.aslist(S["key_inst"]))}
    else:
        codes, inv = nh.unique_with_inverse(nh.aslist(T["key14"]))
        if len(lib_arr):
            _invlib = [inv[int(i)] for i in lib_arr]
            srt = nh.argsort_stable(_invlib)
            sk = [_invlib[i] for i in srt]
            bounds = nh.bounds_of_sorted(sk)
            for b, e in zip(bounds[:-1], bounds[1:]):
                lib_by_key[str(codes[sk[b]])] = [lib_arr[srt[i]] for i in range(b, e)]
        # key2smi: first occurrence per key (matches groupby().iloc[0])
        _first = nh.unique_first_indices(inv)
        # codes[i] <-> int i (unique_with_inverse contract), so first rows
        # are _first[0..len(codes)). Indexing by code STRINGS (old line)
        # KeyErrors on every parquet run -- dead since the numpy-cut knobs,
        # never exercised (parquet probes died in load until Knob A-D).
        fidx = [_first[i] for i in range(len(codes))]
        key2smi = {str(codes[inv[i]]): str(T["smiles"][int(i)]) for i in fidx}
        # I6: first-occurrence instrument per key + per-query instrument (pool re-rank only).
        key2inst = {str(codes[inv[i]]): str(T["instrument"][int(i)]) for i in fidx}

    # INST-CENSUS (M1403b): library instrument vocabulary, both stage paths
    # (measure-only; the M1403 block sat in the parquet-only else and stayed
    # silent on slim runs — hoisted to common code).
    if "instcensus" in str(getattr(a, "out_suffix", "") or ""):
        try:
            from collections import Counter as _CC
            _ivc = list(key2inst.values())
            print("INST-CENSUS libkeys=" + str(len(_ivc)) + " " + str(_CC(_ivc).most_common(25)), flush=True)
        except Exception as _ec:
            print("INST-CENSUS skipped (" + str(_ec)[:120] + ")", flush=True)

    # TRUE-CLASS2 (-t2): held keys preload as metadata-only candidates
    # (specs=[], neutral+SMILES kept) â strip holds on rows, tin stays 0.
    # M254: slim path fills spectra for any touched key (ensure_key), which
    # would leak held spectra â refuse fail-fast, never run leaky.
    # B1 (M1259): t2 rides every path now. Held keys preload as metadata-only
    # candidates (specs=[], neutral+SMILES kept); the engine held-set refuses
    # ensure_key fills, so slim matches parquet (absent rows = absent spectra).
    # erun+slim stays refused (engine-owned store cannot stage metadata-only yet â owed v2).
    # M1266: sub stages NO metadata â novelty contract (truth undiscoverable);
    # metadata truth is mass-rankable, which broke the class3 mrr==0 gate.
    _erun_slim = bool(a.erun and S is not None)
    _oracle = bool(getattr(a, "oracle", 0))
    if _t2 and a.mask == "class2":
        if _erun_slim:
            raise SystemExit("true-class2 (-t2) refused on erun+slim (metadata-only staging owed) â erun=0 or parquet path")
        V.with_metadata_keys(lib_by_key, _held)
    # ORACLE staged-truth (class2-only): held truths preload as metadata-only
    # candidates (specs=[], neutral+SMILES kept) - same mechanism as -t2, plus
    # the engine echoes each query truth rank in the full fused order.
    # Ghost game untouched: tin counts spectra only (metadata [] is falsy),
    # neutral/analog windows are unchanged (staging adds spectra nowhere).
    if _oracle:
        if a.mask != "class2":
            raise SystemExit("ORACLE-MISUSE: oracle is class2-only (mask=" + str(a.mask) + ")")
        if _t2 or _pb:
            raise SystemExit("ORACLE-MISUSE: oracle stages held truths itself; -t2/-pb are exclusive with it")
        if _erun_slim:
            raise SystemExit("oracle refused on erun+slim (metadata-only staging owed, same as -t2) - add noslim to the suffix")
        V.with_metadata_keys(lib_by_key, _held)
    _SE["oracle"] = _oracle
    # G-FLIP (M1354): sub rides erun+slim as keys-only+qrow (no bulk spectra, no preload chunks).
    # Sub stages NO metadata (M1266) so the staging refusal never applied to it; t2 refusal above stands.
    # SNAKE-DRAFT: balance shards by ppm pool size (slowest shard = fleet wall)
    if a.shards > 1 and len(queries) > 1:
        qcosts = []
        for qi in queries:
            qn = qnm.get(int(qi))
            if qn is None:
                qcosts.append(0)
                continue
            tol = qn * a.ppm * 1e-6
            lo = nh.searchsorted(masses, qn - tol)
            hi = nh.searchsorted(masses, qn + tol, side="right")
            qcosts.append(int(hi - lo))
        order = sorted(range(len(queries)), key=lambda i: -qcosts[i])
        buckets: list = [[] for _ in range(a.shards)]
        for rank, idx in enumerate(order):
            rnd = rank // a.shards
            pos = rank % a.shards
            b = pos if (rnd % 2 == 0) else (a.shards - 1 - pos)
            buckets[b].append(queries[idx])
        queries = sorted(buckets[a.shard])
    else:
        queries = queries[a.shard::a.shards]

    # analog-pool lookup array: precursor-sorted first-spectrum per library key.
    # M255: true-class2 metadata keys map to [] (no spectra) â skipped here;
    # the pool is spectra-only by definition, truth ranks via cands.
    _prec_pairs = [(float(T["prec"][js[0]]), k) for k, js in lib_by_key.items() if js]
    _prec_pairs.sort(key=lambda t: t[0])
    lib_precs = [p for p, _ in _prec_pairs]
    lib_pkeys = [k for _, k in _prec_pairs]

    key2neutral = {str(k): float(v) for k, v in zip(nh.aslist(skeys), nh.aslist(masses))}
    # SWORD-1b: first-occurrence precursor per key (mirrors key2inst
    # convention; NaN precisions skipped so unknown-prec candidates are
    # never cut). Transient dict, freed with T after precompute.
    _k14s = [str(k) for k in nh.aslist(T["key14"])]
    _kprs = nh.asarray_f64(T["prec"])
    key2prec = {}
    for _kk, _pp in zip(_k14s, _kprs):
        if _kk not in key2prec and _pp == _pp:
            key2prec[_kk] = _pp
    # SWORD pure cuts 2-3: first-occurrence adduct + CE per key (same
    # first-occurrence convention as key2prec/key2inst). Missing adducts
    # (""/"None" from the str() coercion) and None/NaN CEs are skipped so
    # unknown keys are never cut. CE source: slim store when present (the
    # as_table T carries ce=None), else the parquet T["ce"] list.
    _ad_src = T["adduct"]
    _ad_list = [str(x) for x in nh.aslist(_ad_src)]
    key2adduct = {}
    for _kk, _ad in zip(_k14s, _ad_list):
        if _kk not in key2adduct and _ad not in ("", "None"):
            key2adduct[_kk] = _ad
    _SE["key2adduct"] = key2adduct
    if S is not None:
        _ce_list = nh.asarray_f64(S["ce"])
    else:
        _ce_list = list(T["ce"])
    key2ce = {}
    for _kk, _cv in zip(_k14s, _ce_list):
        try:
            _cf = float(_cv)
        except (TypeError, ValueError):
            continue
        if _cf != _cf:
            continue
        if _kk not in key2ce:
            key2ce[_kk] = _cf
    del _k14s, _kprs, _ad_list, _ce_list
    fusion = {"wl": a.wl, "wa": a.wa, "wf": a.wf, "rl": a.rl, "ra": a.ra,
              "rf": a.rf, "casc_z": a.casc_z, "rout_lib": a.rout_lib,
              "rout_bin": a.rout_bin, "rout_binw": a.rout_binw,
              "mass_replace": 1.0 if a.mass_replace else 0.0,
              "recall_topk": float(a.recall_topk or 0.0),
              "funnel_off": 1.0 if a.funnel_off else 0.0,
              "lossgate": 1.0 if a.loss_gate else 0.0,
              "dump_scores": 1.0 if _dump else 0.0,
              "prune_window": 1.0 if _stub.get("prune") else 0.0,
              "lib_tau": float(_stub.get("lib_tau") or 0.0),
              "fp_neural": 1.0 if _stub.get("fp_neural") else 0.0,
              "inv_var": 1.0 if "invvar" in str(getattr(a, "out_suffix", "") or "") else 0.0,
              "raim_drop": 1.0 if "raimdrop" in str(getattr(a, "out_suffix", "") or "") else 0.0,
              "corrob2": 1.0 if "corrob2" in str(getattr(a, "out_suffix", "") or "") else 0.0,
              "xover": 1.0 if "xover" in str(getattr(a, "out_suffix", "") or "") else 0.0,
              "cfar": 1.0 if "cfar" in str(getattr(a, "out_suffix", "") or "") else 0.0}
    # FP-WIRE (M1387): suffix rider fpw serves the accepted Nov-26 MLP weights
    # live (engine fuses fp variant IFF fp_weights loads; default stays None =
    # quarantined zeros, so legacy behavior is byte-identical without the rider).
    # S4 default-on (M1646): accepted Nov-26 weights ship in-repo, so serve
    # live whenever the file exists (fpw rider kept as the explicit form).
    if "fpw" in str(getattr(a, "out_suffix", "") or "") or os.path.exists("data/fp_mlp.bin"):
        fusion["fp_weights"] = "data/fp_mlp.bin"
        fusion["fp_neural"] = 1.0
    # SYS-BCE validation: suffix rider bcew serves the BCE-trained weights
    # from the side path (live file untouched; default-off without the rider).
    if "bcew" in str(getattr(a, "out_suffix", "") or "") and os.path.exists("data/fp_mlp-bce.bin"):
        fusion["fp_weights"] = "data/fp_mlp-bce.bin"
        fusion["fp_neural"] = 1.0
    # LGBMR (Phase 2): accepted ranker weights ship in-repo; serve live
    # whenever the file exists (observation channel, never fused).
    if os.path.exists("data/lgbm_model.txt"):
        fusion["lgbm_model"] = "data/lgbm_model.txt"
    if os.path.exists("data/lgbm_features.json"):
        fusion["lgbm_features"] = "data/lgbm_features.json"
    # M211: select FIRST from small arrays, preload ONLY the union of keys
    # queries touch, slim T BEFORE spawning the engine. Two full in-memory
    # copies (parent tables + engine raw table) exceed the 16GB runner â
    # peak must be one full copy (transient load), steady small + small.
    # R2: pool formula-mass table for the vectorized FPPM gate (best-effort).
    # Absent pool files => empty index/masses => gate is an honest no-op (R1 parity).
    # Present pool_manifest.json => sha-verified inside load_pool, tamper fails loud.
    # M262: masses align to keys BY INDEX via fppm_idx, never by length-guess.
    try:
        from . import slim as _SLpool
        _pool = _SLpool.load_pool(a.slim_dir)
    except Exception:
        _pool = {"keys": [], "masses": []}
    _fppm_keys = [str(k) for k in (_pool.get("keys") or [])]
    try:
        _fppm_masses = [float(v) for v in (_pool.get("masses") or [])]
    except Exception:
        _fppm_masses = []
    _fppm_idx = ({k: i for i, k in enumerate(_fppm_keys)}
                 if _fppm_keys and len(_fppm_keys) == len(_fppm_masses) else {})
    qset = set(int(qi) for qi in queries)
    if S is not None:
        from . import slim as _SLmod
        _SE.update(skeys=[str(k) for k in nh.aslist(skeys)],
                   masses=masses, qnm=qnm, ppm=a.ppm,
                   lib_precs=lib_precs, lib_pkeys=lib_pkeys,
                   qmzs={qi: _SLmod.row_spec(S, int(qi))[0] for qi in qset},
                   qints={qi: _SLmod.row_spec(S, int(qi))[1] for qi in qset},
                   qprec={qi: float(S["prec"][int(qi)]) for qi in qset},
                   qce={qi: _SLmod.row_ce(S, int(qi)) for qi in qset},
                   qkey={qi: str(T["key14"][int(qi)]) for qi in qset},
                   qinst={qi: str(T["instrument"][int(qi)]) for qi in qset},
                   qadduct={qi: str(T["adduct"][int(qi)]) for qi in qset},
                   key2inst=key2inst,
                   inst_bonus=bool(a.inst_bonus),
                   adduct_retry=bool(a.adduct_retry),
                   mass_replace=bool(a.mass_replace),
                   formula_ppm=float(a.formula_ppm or 0.0),
                   fppm_masses=_fppm_masses, fppm_idx=_fppm_idx,
                   shard=a.shard, variants=VARIANTS)
    else:
        _SE.update(skeys=[str(k) for k in nh.aslist(skeys)],
                   masses=masses, qnm=qnm, ppm=a.ppm,
                   lib_precs=lib_precs, lib_pkeys=lib_pkeys,
                   qmzs={qi: T["mzs"][qi] for qi in qset},
                   qints={qi: T["ints"][qi] for qi in qset},
                   qprec={qi: float(T["prec"][qi]) for qi in qset},
                   qce={qi: T["ce"][int(qi)] for qi in qset},
                   qkey={qi: str(T["key14"][qi]) for qi in qset},
                   qinst={qi: str(T["instrument"][qi]) for qi in qset},
                   qadduct={qi: str(T["adduct"][qi]) for qi in qset},
                   key2inst=key2inst,
                   inst_bonus=bool(a.inst_bonus),
                   adduct_retry=bool(a.adduct_retry),
                   mass_replace=bool(a.mass_replace),
                   formula_ppm=float(a.formula_ppm or 0.0),
                   fppm_masses=_fppm_masses, fppm_idx=_fppm_idx,
                   shard=a.shard, variants=VARIANTS)
    # INPUT-ABLATION LADDER (M2559av, eval-only): suffix riders mask query
    # B1 query quality column (raw base-peak counts; graceful all-None when
    # the slim path or an older store has no bpint column).
    try:
        _bpt = T.get("bpint") or []
        _SE["qbpint"] = {qi: (float(_bpt[int(qi)]) if _bpt[int(qi)] is not None else None) for qi in qset}
    except Exception:
        _SE["qbpint"] = {qi: None for qi in qset}
    # inputs at the _SE level (pools/qnm/neutrals already fixed from true
    # values above, so each rung measures RANKING signal only, one variable
    # per run). Riders: ablNoCE / ablNoadduct / ablMzonly / ablMs2only /
    # ablPreconly / ablTop3. No rider = legacy-identical no-op.
    _sfxabl = str(getattr(a, "out_suffix", "") or "")
    _abl = None
    for _tag in ("ablNoCE", "ablNoadduct", "ablMzonly", "ablMs2only",
                 "ablPreconly", "ablTop3"):
        if _tag in _sfxabl:
            if _abl is not None:
                raise SystemExit("ABLATION-MISUSE: one rung per run (got "
                                 + _abl + " + " + _tag + ")")
            _abl = _tag
    if _abl is not None:
        _ablset = set(int(qi) for qi in queries)
        if _abl == "ablNoCE":
            for _qi in _ablset:
                _SE["qce"][_qi] = None
        elif _abl == "ablNoadduct":
            for _qi in _ablset:
                _SE["qadduct"][_qi] = "[M+H]+"
        elif _abl == "ablMzonly":
            for _qi in _ablset:
                _m = _SE["qmzs"].get(_qi)
                try:
                    _abln = len(_m) if _m is not None else 0
                except TypeError:
                    _abln = 0
                if _abln == 0:
                    _iq = _SE["qints"].get(_qi)
                    try:
                        _abln = len(_iq) if _iq is not None else 0
                    except TypeError:
                        _abln = 0
                _SE["qints"][_qi] = [1.0] * _abln
        elif _abl == "ablMs2only":
            for _qi in _ablset:
                _SE["qprec"][_qi] = 400.0
        elif _abl == "ablPreconly":
            for _qi in _ablset:
                _SE["qmzs"][_qi] = []
                _SE["qints"][_qi] = []
        elif _abl == "ablTop3":
            for _qi in _ablset:
                _mq = _SE["qmzs"].get(_qi)
                _iq = _SE["qints"].get(_qi)
                _pairs = sorted(zip(list(_mq) if _mq is not None else [],
                                    list(_iq) if _iq is not None else []),
                                key=lambda t: t[1], reverse=True)[:3]
                _SE["qmzs"][_qi] = [p[0] for p in _pairs]
                _SE["qints"][_qi] = [p[1] for p in _pairs]
        print("ABLATION rung=" + _abl + " queries=" + str(len(_ablset)), flush=True)
    # two-phase selection first: workers pick keys (engine-free pure numpy).
    tasks = [(i, int(qi), len(queries)) for i, qi in enumerate(queries)]
    if a.jobs > 1 and len(tasks) > 1:
        with CF.ProcessPoolExecutor(max_workers=a.jobs) as ex:
            selected = list(ex.map(select_task, tasks))
    else:
        selected = [select_task(t) for t in tasks]
    # SWORD-1b: pure prec-ppm candidate cut (parent-side: needs key2prec).
    # Analog pool untouched (SWORD-1 pool cut killed analog 0.17->0.08).
    # SWORD pure chain: cumulative levels, sequential, mass first. Level 1 =
    # prec-ppm (s2-benched single cut), 2 = +CE-band, 3 = +adduct-exact.
    # Per-query fb = 1.0 if any applied stage fell back, else 0.0; stage
    # counts accumulate in _sword_c[0..3] (pre + post each stage).
    _sword_raw = int(a.sword_prec or 0)
    _sword_only = {11: 1, 12: 2, 13: 3}.get(_sword_raw, 0)
    # Isolation arms (11/12/13): exactly one stage runs; level records it, so
    # sword_cand1 = post-that-stage count and fb/stages stay comparable.
    _sword_level = _sword_only or _sword_raw
    _sword_c = [0, 0, 0, 0]
    # E2-pool parity: pre-sword snapshot (engine mirror has no cuts).
    _sel_pre = list(selected) if (a.pool_check or getattr(a, "r3sel", 0)) else []
    _sword_fb = 0.0
    _sword_fn = 0
    if _sword_level:
        _cut_sel = []
        _qp = _SE.get("qprec") or {}
        _qc = _SE.get("qce") or {}
        _T_ad = T["adduct"]
        _T_ad_list = nh.aslist(_T_ad)
        for _s in selected:
            if _s is None or len(_s) <= 3:
                _cut_sel.append(_s)
                continue
            _kc = list(_s[3])
            _stages = [len(_kc)]
            _fb = 0.0
            if sword_stage_applies(_sword_raw, 1):
                _qq = _qp.get(_s[1])
                if _qq is not None:
                    _kc, _, _n1, _f1 = sword_cut_cands(_kc, key2prec, float(_qq))
                    if _f1:
                        _fb = 1.0
                _stages.append(len(_kc))
            if sword_stage_applies(_sword_raw, 2):
                _qce = _qc.get(_s[1])
                if _qce is not None:
                    _kc, _, _n2, _f2 = sword_cut_ce(_kc, key2ce, _qce)
                    if _f2:
                        _fb = 1.0
                _stages.append(len(_kc))
            if sword_stage_applies(_sword_raw, 3):
                try:
                    _qad = str(_T_ad_list[int(_s[1])])
                except (IndexError, TypeError, ValueError):
                    _qad = "None"
                if _qad not in ("", "None"):
                    _kc, _, _n3, _f3 = sword_cut_adduct(_kc, key2adduct, _qad)
                    if _f3:
                        _fb = 1.0
                _stages.append(len(_kc))
            while len(_stages) < 4:
                _stages.append(_stages[-1])
            for _i, _v in enumerate(_stages):
                _sword_c[_i] += int(_v)
            _sword_fn += 1
            _sword_fb += _fb
            _sl = list(_s)
            _sl[3] = _kc
            _cut_sel.append(tuple(_sl))
        selected = _cut_sel
        del _T_ad_list
    union = union_selected_keys(selected)
    sub = subset_lib(lib_by_key, union)
    # M217: silent-skip coverage heartbeat. The engine SKIPS keys absent from
    # the preload with no error, so a coverage hole reads as MRR 0.00, not a
    # crash (C3-RED: 463/463 zeros, pools non-empty). Count it here, where
    # the keys still exist to be counted. sel layout (qpos,qi,total,cand,pool,
    # prec,tsel) copied from select_task (M212-class: producer is source).
    _subkeys = set(sub)
    _ncand = _npool = _hit = 0
    for _sel in selected:
        if _sel is None:
            continue
        for _k in _sel[3]:
            _ncand += 1
            if _k in _subkeys:
                _hit += 1
        for _k in _sel[4]:
            _npool += 1
            if _k in _subkeys:
                _hit += 1
    # SWORD-1b: candidate cut applied parent-side before union (see above).
    _truths = [str(_SE["qkey"][int(_qi)]) for _, _qi, _ in tasks]
    # M255b: tin counts SPECTRA (keys with >=1 library row), not preload
    # candidacy â metadata-only true-class2 keys ([]) must not count, or the
    # -t2 probe's tin==0 gate reads a correct run as a leak. Strip arms have
    # no [] entries, so their semantics are byte-identical.
    _tin = sum(1 for _t in _truths if sub.get(_t))
    print("coverage truth_in_union=" + str(_tin) + "/" + str(len(_truths))
          + " keys_in_lib=" + str(_hit) + "/" + str(_ncand + _npool)
          + " dropped=" + str(len(union) - len(sub)), flush=True)
    # BOARDKEY-AUDIT (E59: does any cand/pool key share the truth boardkey?
    # suffix-rides (M235 25-input cap): 'bkqaudit' in --out-suffix turns it
    # on; measurement-only — prints + records, never reorders/filters).
    _bkq_on = "bkqaudit" in str(getattr(a, "out_suffix", "") or "")
    if _bkq_on:
        try:
            try:
                with open("data/boardkey_exceptions.json") as _bkqf:
                    _bkq_map = json.load(_bkqf).get("map", {})
            except Exception:
                _bkq_map = {}
            _bq_n = _bq_cand = _bq_pool = 0
            _bq_ex = []
            for _s in selected:
                if _s is None or len(_s) <= 3:
                    continue
                _tk = str(_SE["qkey"][int(_s[1])])
                _tb = str(_bkq_map.get(_tk, _tk))
                _cb = set(str(_bkq_map.get(_k, _k)) for _k in _s[3])
                _pb = set(str(_bkq_map.get(_k, _k)) for _k in _s[4])
                _bq_n += 1
                _hc = 1 if _tb in _cb else 0
                _hp = 1 if _tb in _pb else 0
                _bq_cand += _hc
                _bq_pool += _hp
                if (_hc or _hp) and len(_bq_ex) < 5:
                    _bq_ex.append([int(_s[1]), _tb])
            print("BOARDKEY-AUDIT n=" + str(_bq_n) + " cand_hit=" + str(_bq_cand)
                  + " pool_hit=" + str(_bq_pool) + " ex=" + str(_bq_ex), flush=True)
        except Exception as _bkqe:
            print("BOARDKEY-AUDIT skipped (" + str(_bkqe)[:120] + ")", flush=True)
    _audit_phase("select")
    try:
        _la_cand = set()
        _la_pool = set()
        for _s in selected:
            if _s is None or len(_s) <= 3:
                continue
            _la_cand.update(str(_k) for _k in _s[3])
            _la_pool.update(str(_k) for _k in _s[4])
        _la_sk = _SE.get("skeys")
        _la_skeys = set(str(_k) for _k in nh.aslist(_la_sk)) if _la_sk is not None else set()
        _la_c = {"skeyset": 0, "cand": 0, "pool": 0, "libspec": 0, "libmeta": 0, "subspec": 0, "submeta": 0}
        _la_rows = []
        for _t in _truths:
            _lj = lib_by_key.get(_t, None)
            _ls = sub.get(_t, None)
            _lf = "absent" if _lj is None else ("meta" if len(_lj) == 0 else "spec:" + str(len(_lj)))
            _sf2 = "absent" if _ls is None else ("meta" if len(_ls) == 0 else "spec:" + str(len(_ls)))
            if _t in _la_skeys:
                _la_c["skeyset"] += 1
            if _t in _la_cand:
                _la_c["cand"] += 1
            if _t in _la_pool:
                _la_c["pool"] += 1
            if _lf.startswith("spec"):
                _la_c["libspec"] += 1
            elif _lf == "meta":
                _la_c["libmeta"] += 1
            if _sf2.startswith("spec"):
                _la_c["subspec"] += 1
            elif _sf2 == "meta":
                _la_c["submeta"] += 1
            _la_rows.append(_t + " skeyset=" + str(1 if _t in _la_skeys else 0) + " cand=" + str(1 if _t in _la_cand else 0) + " pool=" + str(1 if _t in _la_pool else 0) + " lib=" + _lf + " sub=" + _sf2)
        del _la_cand, _la_pool, _la_skeys
        print("LEAKAUDIT truths=" + str(len(_truths)) + " skeyset=" + str(_la_c["skeyset"]) + " cand=" + str(_la_c["cand"]) + " pool=" + str(_la_c["pool"]) + " libspec=" + str(_la_c["libspec"]) + " libmeta=" + str(_la_c["libmeta"]) + " subspec=" + str(_la_c["subspec"]) + " submeta=" + str(_la_c["submeta"]), flush=True)
        try:
            with open(_STATUS_PATH, "a") as _sf:
                _sf.write("LEAKAUDIT truths=" + str(len(_truths)) + " skeyset=" + str(_la_c["skeyset"]) + " cand=" + str(_la_c["cand"]) + " pool=" + str(_la_c["pool"]) + " libspec=" + str(_la_c["libspec"]) + " libmeta=" + str(_la_c["libmeta"]) + " subspec=" + str(_la_c["subspec"]) + " submeta=" + str(_la_c["submeta"]) + "\n")
                for _lr in _la_rows:
                    _sf.write("LEAKROW " + _lr + "\n")
        except Exception:
            pass
    except Exception as _lae:
        print("LEAKAUDIT skipped (" + str(_lae)[:120] + ")", flush=True)
    # protocol v2: engine preloads the touched library subset once, then
    # key-only per-query messages. Streamed chunk-by-chunk (M207).
    print("preload build union=" + str(len(union)) + " lib_keys=" + str(len(lib_by_key)), flush=True)
    _SE["erun"] = bool(a.erun and S is not None)
    # ORACLE keeps the own key: it is the staged truth (metadata-only, no
    # spectra, so ghost lib/analog cannot score it - mass/cleav/fp rank it).
    _SE["ownkey_strip"] = bool(a.mask == "class2" and not _pb and not _t2
                               and not _oracle
                               and str(getattr(a, "arm", "blind") or "blind") == "blind")
    print("ownkey-strip=" + str(_SE["ownkey_strip"]), flush=True)
    global _ENGINE_REF
    _held_send = [str(k) for k in _held] if (_t2 or _oracle or str(getattr(a, "arm", "blind") or "blind") == "sub") else []
    engine = _Engine(a.rust_bin, a.qpeak, a.qloss, fusion,
                     store=(a.slim_dir if _SE["erun"] else None),
                     held=_held_send)
    _ENGINE_REF = engine
    if _SE["erun"]:
        # E1: engine resolves spectra from its own store â zero preload
        # chunks, zero per-query spectra JSON. Selection stays Python-side
        # (keys only per query); the swap gate is parity +-0.00 on the bench.
        nchunks = 0
        print("erun: engine-owned store=" + a.slim_dir + " preload_chunks=0 "
              + "union=" + str(len(union)), flush=True)
    elif S is not None:
        nchunks = stream_preload(engine,
                                 build_preload_chunks_slim(sub, S, key2smi,
                                                           key2neutral))
    else:
        nchunks = stream_preload(engine,
                                 build_preload_chunks(sub, T, key2smi,
                                                      key2neutral))
    _rss, _avail = _mem_state()
    _erss = _proc_rss(engine.p.pid)
    _audit_phase("preload")
    print("preload done chunks=" + str(nchunks)
          + " rss_mb=" + str(_rss) + " engine_mb=" + str(_erss)
          + " memavail_mb=" + str(_avail),
          flush=True)  # HEARTBEAT
    # slim the parent: the engine owns the touched spectra now; the parent
    # keeps query spectra + small lookup arrays only.
    # TANIMOTO-LENS: keep SMILES for the touched subset (ranked keys are a
    # subset of sub) + truth keys (held truths are NOT in sub). Strings only;
    # the GBs (spectra arrays) still drop below. Test-side quality only.
    _smi_sub = {str(_k): str(key2smi.get(_k, "")) for _k in sub}
    try:
        _smi_sub.update({str(_t): str(key2smi.get(_t, "")) for _t in set(_truths)})
    except Exception:
        pass
    del sub
    del union
    del lib_by_key
    del key2smi
    del key2neutral
    if not _SE.get("erun"):
        # Knob B: detach the 246 query spectra (views pin whole batch/store
        # buffers past del T/S). aslist copies to plain float lists (KBs);
        # wire format unchanged (consumers aslist either way).
        try:
            _SE["qmzs"] = {qi: nh.aslist(_SE["qmzs"][qi]) for qi in list(_SE["qmzs"])}
            _SE["qints"] = {qi: nh.aslist(_SE["qints"][qi]) for qi in list(_SE["qints"])}
        except Exception:
            pass
    if _SE.get("erun"):
        # E1 SIZE-FIX: queries resolve by row-ref in the engine; qmzs/qints
        # are never read on this path (score_one + TTA both branch on erun)
        # yet their views pin the whole mz_all/int_all GBs past del S/T.
        # Drop them so the deletes below actually free the buffers.
        _SE["qmzs"] = {}
        _SE["qints"] = {}
        import gc as _gc
        _gc.collect()
        _rss, _avail = _mem_state()
        print("erun-trim rss_mb=" + str(_rss) + " memavail_mb=" + str(_avail),
              flush=True)
    del T
    del S
    try:
        import gc as _gc2
        _gc2.collect()
    except Exception:
        pass
    _rss, _avail = _mem_state()
    print("precompute done queries=" + str(len(queries))
          + " jobs=" + str(a.jobs) + " rss_mb=" + str(_rss) + " memavail_mb=" + str(_avail),
          flush=True)  # HEARTBEAT
    try:
        with open(_STATUS_PATH, "a") as sf:
            sf.write("PRECOMPUTE-DONE queries=" + str(len(queries)) + "\n")
    except Exception:
        pass
    results = []
    _hb_every = max(1, len(selected) // 10)
    # E2-pool parity: engine rebuilds each pre-sword selection; exact match
    # expected (1.0000). Needs slim store (erun path); else nulls, logged.
    _pc_hit = _pc_n = _pc_null = 0
    _pc_mis = []
    _pc_got = {}
    _sl_hit = _sl_n = _sl_null = 0
    _sl_mis = []
    _sl_det = []
    if a.pool_check and _sel_pre:
        _pc_qrows = [int(qi) for qi in queries]
        _pc_held = [str(k) for k in _held]
        try:
            _pdb0, _pdbav0 = _mem_state()
            _pdbe0 = _proc_rss(engine.p.pid)
            with open(_STATUS_PATH, "a") as _sf:
                _sf.write("POOLCHECK start n=" + str(len(_sel_pre)) + " rss_mb=" + str(_pdb0) + " engine_mb=" + str(_pdbe0) + " memavail_mb=" + str(_pdbav0) + "\n")
        except Exception:
            pass
        _pc_i = 0
        for _s in _sel_pre:
            _pc_i += 1
            if _pc_i == 1 or _pc_i % 10 == 0:
                try:
                    _pdbr, _pdbav = _mem_state()
                    _pdbe = _proc_rss(engine.p.pid)
                    print("poolcheck progress " + str(_pc_i) + "/" + str(len(_sel_pre)) + " rss_mb=" + str(_pdbr) + " engine_mb=" + str(_pdbe), flush=True)
                    with open(_STATUS_PATH, "a") as _sf:
                        _sf.write("POOLCHECK progress=" + str(_pc_i) + "/" + str(len(_sel_pre)) + " rss_mb=" + str(_pdbr) + " engine_mb=" + str(_pdbe) + " memavail_mb=" + str(_pdbav) + "\n")
                except Exception:
                    pass
            if _s is None or len(_s) <= 3:
                continue
            _pm = {"pool_check": {"qnm": _SE["qnm"].get(int(_s[1])),
                                  "prec_q": float(_s[5]),
                                  "ppm": float(a.ppm or 8.5),
                                  "mask": str(a.mask), "phonebook": bool(_pb),
                                  "qrows": _pc_qrows, "held": _pc_held}}
            try:
                _pr = engine.query(_pm).get("pool_check")
            except Exception:
                _pr = None
            _ok, _why = pool_parity(list(_s[3]), list(_s[4]), _pr)
            if getattr(a, "e2pool", 0) and _pr is not None:
                _pc_got[int(_s[1])] = (list(_pr.get("cand_keys") or []), list(_pr.get("pool_keys") or []))
            _pc_n += 1
            if _pr is None:
                _pc_null += 1
            elif _ok:
                _pc_hit += 1
            else:
                _pc_mis.append((int(_s[1]), _why))
        print("pool-parity hit=" + str(_pc_hit) + "/" + str(_pc_n)
              + " null=" + str(_pc_null) + " mis=" + str(_pc_mis[:8]),
              flush=True)
        try:
            with open(_STATUS_PATH, "a") as _sf:
                _sf.write("POOLCHECK end hit=" + str(_pc_hit) + "/" + str(_pc_n) + " null=" + str(_pc_null) + "\n")
        except Exception:
            pass
    if getattr(a, "e2pool", 0):
        if _sword_level:
            raise SystemExit("E2-pool test needs sword-prec=0 (engine mirror has no cuts) â refusing rather than silently unsyncing")
        if not (_pc_n > 0 and _pc_null == 0 and _pc_hit == _pc_n):
            raise SystemExit("E2-pool refused: parity not exact hit=" + str(_pc_hit) + "/" + str(_pc_n) + " null=" + str(_pc_null) + " mis=" + str(_pc_mis[:8]))
        _e2n = 0
        _e2sel = []
        for _s in selected:
            if _s is None or len(_s) <= 3 or int(_s[1]) not in _pc_got:
                _e2sel.append(_s)
                continue
            _sl2 = list(_s)
            _sl2[3], _sl2[4] = _pc_got[int(_s[1])]
            _e2sel.append(tuple(_sl2))
            _e2n += 1
        selected = _e2sel
        print("e2pool substituted engine lists n=" + str(_e2n) + "/" + str(len(_e2sel)), flush=True)
    # ORACLE refusals: post-hoc fusions/fixups would desync the echoed truth
    # rank from the fused-score order it claims. Refuse rather than unsync.
    # (SWORD/FPPM/inst-bonus stay allowed: they shape the sent lists, and the
    # rank is measured within exactly those lists.)
    if _oracle and getattr(a, "tta", 0):
        raise SystemExit("ORACLE-MISUSE: oracle + tta refused (attempt-fusion reorders post-hoc)")
    if _oracle and getattr(a, "mol_rrf", 0):
        raise SystemExit("ORACLE-MISUSE: oracle + mol-rrf refused (group fusion reorders post-hoc)")
    if _oracle and getattr(a, "mass_replace", 0):
        raise SystemExit("ORACLE-MISUSE: oracle + mass-replace refused (engine rank-1 fixup desyncs truth rank)")
    if _oracle and getattr(a, "loss_gate", 0):
        raise SystemExit("ORACLE-MISUSE: oracle + loss-gate refused (engine partition desyncs truth rank)")
    if _oracle and (getattr(a, "pool_check", 0) or getattr(a, "e2pool", 0) or getattr(a, "r3sel", 0)):
        raise SystemExit("ORACLE-MISUSE: oracle + poolcheck/e2pool/r3sel refused (mirrors need the slim store; oracle needs parquet)")
    if bool(getattr(a, "val2x", 0)) and bool(getattr(a, "oracle", 0)):
        raise SystemExit("VAL2X-MISUSE: val2x + oracle refused (staged ranks are per-query; val2x grades per-molecule cells)")
    if bool(getattr(a, "val2x", 0)) and str(getattr(a, "arm", "blind") or "blind") == "sub":
        raise SystemExit("VAL2X-MISUSE: val2x + sub refused (sub arm already per-molecule)")
    if bool(getattr(a, "val2x", 0)) and bool(getattr(a, "mol_rrf", 0)):
        raise SystemExit("VAL2X-MISUSE: val2x + mol-rrf refused (val2x fuses per-molecule itself; one fusion question at a time)")
    if bool(getattr(a, "val2x", 0)) and str(getattr(a, "mask", "") or "") not in ("cross", "class2"):
        raise SystemExit("VAL2X-MISUSE: val2x is cross/class2-only (mask=" + str(getattr(a, "mask", "")) + ")")
    # R3 select parity: engine rebuilds the FULL pre-sword selection
    # (neutral window + FPPM gate over pool tables + analog pool); exact
    # match expected (1.0000). Scoring stays Python's (no substitution).
    # Needs slim store (erun path); else nulls, logged. Mirror has no
    # SWORD cuts and no instrument data: refuse rather than unsync.
    if getattr(a, "r3sel", 0) and _sel_pre:
        if _sword_level:
            raise SystemExit("R3-select test needs sword-prec=0 (engine mirror has no cuts) — refusing rather than silently unsyncing")
        if _SE.get("inst_bonus"):
            raise SystemExit("R3-select test needs inst-bonus=0 (engine mirror has no instrument data) — refusing rather than silently unsyncing")
        _sl_qrows = [int(qi) for qi in queries]
        _sl_held = [str(k) for k in _held]
        _sl_i = 0
        for _s in _sel_pre:
            _sl_i += 1
            if _s is None or len(_s) <= 3:
                continue
            _sm = {"select": {"qnm": _SE["qnm"].get(int(_s[1])),
                              "prec_q": float(_s[5]),
                              "ppm": float(a.ppm or 8.5),
                              "fppm_ppm": float(getattr(a, "formula_ppm", 0.0) or 0.0),
                              "mask": str(a.mask), "phonebook": bool(_pb),
                              "qrows": _sl_qrows, "held": _sl_held}}
            try:
                _sr = engine.query(_sm).get("select")
            except Exception:
                _sr = None
            _ok, _why = pool_parity(list(_s[3]), list(_s[4]), _sr)
            _sl_n += 1
            if _sr is None:
                _sl_null += 1
            elif _ok:
                _sl_hit += 1
            else:
                _sl_mis.append((int(_s[1]), _why))
                try:
                    _ec, _eg = list(_s[3]), list(_s[4])
                    if isinstance(_sr, dict):
                        _gc = [str(k) for k in (_sr.get("cand_keys") or [])]
                        _gp = [str(k) for k in (_sr.get("pool_keys") or [])]
                    else:
                        _gc, _gp = [], []
                    _fic = next((i for i, (a, b) in enumerate(zip(_ec, _gc)) if a != b), min(len(_ec), len(_gc)))
                    _fip = next((i for i, (a, b) in enumerate(zip(_eg, _gp)) if a != b), min(len(_eg), len(_gp)))
                    _sl_det.append({"qi": int(_s[1]), "why": str(_why), "n_ec": len(_ec), "n_gc": len(_gc),
                        "n_ep": len(_eg), "n_gp": len(_gp), "fi_c": int(_fic), "fi_p": int(_fip),
                        "ec": [str(k) for k in _ec[_fic:_fic + 3]], "gc": [str(k) for k in _gc[_fic:_fic + 3]],
                        "ep": [str(k) for k in _eg[_fip:_fip + 3]], "gp": [str(k) for k in _gp[_fip:_fip + 3]]})
                except Exception:
                    pass
        print("select-parity hit=" + str(_sl_hit) + "/" + str(_sl_n)
              + " null=" + str(_sl_null) + " mis=" + str(_sl_mis[:8]),
              flush=True)
        try:
            with open(_STATUS_PATH, "a") as _sf:
                _sf.write("SELECT end hit=" + str(_sl_hit) + "/" + str(_sl_n) + " null=" + str(_sl_null) + "\n")
        except Exception:
            pass
    for sel in selected:
        if sel is None:
            continue
        # Q7 TTA: self + neighbor-adduct qnms, RRF-fused per variant.
        # OWN-KEY HONESTY (M1260/M1261): strip-blind class2 only. The query own key
        # must not ride as a candidate â erun store / slim ensure_key would fill
        # its spectra and lib self-matches at 1.0 (tin==0 is blind to it).
        # pb/t2/sub/cross keep candidacy (overlap-by-design / metadata-only /
        # unaudited â untouched). Non-erun paths unaffected (absent keys skip).
        if _SE.get("ownkey_strip"):
            _own = str((_SE.get("qkey") or {}).get(int(sel[1]), ""))
            if _own:
                _sl = list(sel)
                _sl[3] = [k for k in _sl[3] if str(k) != _own]
                _sl[4] = [k for k in _sl[4] if str(k) != _own]
                sel = tuple(_sl)
        # Default off (wall x1); on = up to 3 engine queries, fused lists.
        if getattr(a, "tta", 0):
            try:
                _qpos, _qi, _tot, _ck, _pk, _pq, _ts = sel
                # T is freed after precompute (memory); query adduct rides _SE.
                _ad0 = str((_SE.get("qadduct") or {}).get(int(_qi), ""))
                _qnms = tta_qnms(int(_qi), _SE.get("qnm") or {}, _ad0, float(_pq))
            except Exception:
                _qnms = []
            if len(_qnms) > 1:
                # multi-attempt: query each qnm, RRF-fuse ranked lists per variant.
                from collections import defaultdict as _dd
                _fused_ranked = {}
                _ok_any = False
                for _lab, _qv in _qnms:
                    if _SE.get("erun"):
                        _qm = build_engine_query_erun(int(_qi), list(sel[3]), list(sel[4]), float(_qv))
                    else:
                        _qr = {"mzs": _SE["qmzs"][int(_qi)], "ints": _SE["qints"][int(_qi)],
                               "prec": float(sel[5]), "ce": (_SE.get("qce") or {}).get(int(_qi)),
                               "adduct": (_SE.get("qadduct") or {}).get(int(_qi)),
                               "inst": (_SE.get("qinst") or {}).get(int(_qi))}
                        _qm = build_engine_query(_qr, list(sel[3]), list(sel[4]), int(_qi), float(_qv))
                    try:
                        _o = engine.query(_qm)
                    except Exception:
                        continue
                    _ok_any = True
                    for _v in VARIANTS:
                        _lst = (_o.get("ranked") or {}).get(_v, [])
                        _fused_ranked.setdefault(_v, []).append(list(_lst))
                if _ok_any:
                    # RRF fuse across attempts per variant (rank->1/(60+rank)).
                    _rr = {}
                    for _v, _lists in _fused_ranked.items():
                        _sc = {}
                        for _lst in _lists:
                            _seen = set()
                            for _i, _k in enumerate(_lst):
                                if _i >= 25 or not _k or _k in _seen:
                                    continue
                                _seen.add(_k)
                                _sc[_k] = _sc.get(_k, 0.0) + 1.0 / (60.0 + (_i + 1))
                        _rr[_v] = sorted(_sc, key=lambda _k: -_sc[_k])[:25]
                    _rr["cons"] = consensus_list(_rr)
                    _truth = str(_SE["qkey"][int(sel[1])])
                    _row = {}
                    for _v in VARIANTS + ["cons"]:
                        _row[_v] = M.reciprocal_rank(_truth, _rr.get(_v, []))
                    _rz = _rr.get("z", [])
                    _line = ("shard " + str(_SE["shard"]) + " " + str(sel[0] + 1) + "/" + str(sel[2])
                             + " q=" + str(sel[1]) + " pool=" + str(len(sel[3])) + " tta=" + str(len(_qnms)))
                    print(_line, flush=True)
                    results.append((int(sel[1]), _row, len(sel[3]), _rz, _line, False))
                    if len(results) % _hb_every == 0:
                        try:
                            with open(_STATUS_PATH, "a") as sf:
                                sf.write("QUERY done=" + str(len(results)) + " of=" + str(len(selected)) + "\n")
                        except Exception:
                            pass
                    continue
        res = score_one(sel, engine)
        if res is None:
            continue
        results.append(res)
        if len(results) % _hb_every == 0:
            try:
                with open(_STATUS_PATH, "a") as sf:
                    sf.write("QUERY done=" + str(len(results)) + " of=" + str(len(selected)) + "\n")
            except Exception:
                pass

    # Q3b per-molecule RRF consensus (validation proxy for molecule_id grouping).
    # Groups per-spectrum ranked lists by truth key, RRF-fuses within each group,
    # assigns the fused list to every query in the group. Off by default.
    _mol_on = bool(getattr(a, "mol_rrf", 0))
    if _mol_on and results:
        try:
            from collections import defaultdict as _dd2
            # rebuild per-query ranked lists from preds (z-lists saved) + rows for others?
            # We have preds[str(qi)] = z-list only; for full-variant fusion we need
            # per-variant lists. Re-derive: results carry rows, not lists. So fuse
            # at score level: per-group mean RR is NOT RRF. Correct path: store
            # fused z-lists in preds, then re-score rows from fused lists.
            # Here we fuse z-lists (saved) and re-score z only; other variants keep
            # per-spectrum rows (documented limitation, bench compares z/mrr).
            _by_mol: dict = _dd2(list)
            _qi_to_row = {}
            for (_qi, _row, _plen, _ranked, _line, _swap) in results:
                _mk = str(_SE["qkey"][int(_qi)])
                _by_mol[_mk].append((int(_qi), list(_ranked or [])))
                _qi_to_row[int(_qi)] = (_row, _plen, _line, _swap)
            _fused_by_qi = {}
            for _mk, _ql in _by_mol.items():
                _sc = {}
                for (_qi, _lst) in _ql:
                    _seen = set()
                    for _i, _k in enumerate(_lst):
                        if _i >= 25 or not _k or _k in _seen:
                            continue
                        _seen.add(_k)
                        _sc[_k] = _sc.get(_k, 0.0) + 1.0 / (60.0 + (_i + 1))
                _fused = sorted(_sc, key=lambda _k: -_sc[_k])[:25]
                for (_qi, _lst) in _ql:
                    _fused_by_qi[int(_qi)] = _fused
            # rewrite z rows + preds from fused lists
            _new_results = []
            for (_qi, _row, _plen, _ranked, _line, _swap) in results:
                _fl = _fused_by_qi.get(int(_qi), list(_ranked or []))
                _truth = str(_SE["qkey"][int(_qi)])
                _row = dict(_row)
                _row["z"] = M.reciprocal_rank(_truth, _fl)
                _new_results.append((int(_qi), _row, int(_plen), list(_fl), str(_line), bool(_swap)))
            results = _new_results
            print("mol-rrf consensus groups=" + str(len(_by_mol)), flush=True)
        except Exception as _e:
            print("mol-rrf skipped (" + str(_e)[:120] + ")", flush=True)
    # B1 (base-peak quality weighting, 2026-12-14): quality-weighted RRF over
    # the same per-molecule z-lists, weight = 1+log1p(raw base-peak counts).
    # Suffix-riding ("bpint"), default off: off path untouched (no new row key).
    if _SE.get("bpint_on") and results:
        try:
            import math as _b1m
            from collections import defaultdict as _b1dd
            _b1w = {}
            for (_bqi, _brow, _bplen, _branked, _bline, _bswap) in results:
                try:
                    _bv = float((_SE.get("qbpint") or {}).get(int(_bqi)))
                    _b1w[int(_bqi)] = (1.0 + _b1m.log1p(_bv / 1000.0)
                                       if _bv == _bv and _bv > 0 else 1.0)
                except Exception:
                    _b1w[int(_bqi)] = 1.0
            _b1by_mol: dict = _b1dd(list)
            for (_bqi, _brow, _bplen, _branked, _bline, _bswap) in results:
                _b1by_mol[str(_SE["qkey"][int(_bqi)])].append((int(_bqi), list(_branked or [])))
            _b1fused: dict = {}
            for _bmk, _bql in _b1by_mol.items():
                _bsc: dict = {}
                for (_bqi2, _blst) in _bql:
                    _bseen = set()
                    _bw = _b1w.get(int(_bqi2), 1.0)
                    for _bi, _bk in enumerate(_blst):
                        if _bi >= 25 or not _bk or _bk in _bseen:
                            continue
                        _bseen.add(_bk)
                        _bsc[_bk] = _bsc.get(_bk, 0.0) + _bw / (60.0 + (_bi + 1))
                _bfl = sorted(_bsc, key=lambda _k: -_bsc[_k])[:25]
                for (_bqi2, _blst) in _bql:
                    _b1fused[int(_bqi2)] = _bfl
            for (_bqi, _brow, _bplen, _branked, _bline, _bswap) in results:
                _brow["b1"] = M.reciprocal_rank(str(_SE["qkey"][int(_bqi)]),
                                                _b1fused.get(int(_bqi), list(_branked or [])))
            print("b1 quality-weighted groups=" + str(len(_b1by_mol)), flush=True)
        except Exception as _b1e:
            print("b1 skipped (" + str(_b1e)[:120] + ")", flush=True)

    # SUB-ARM (submission-identical hardest test): per-molecule RRF fusion of
    # per-spectrum z-lists grouped by truth key (molecule proxy), top-25 keys
    # -> SMILES cells, submission validation, per-molecule MRR@25. v1 fuses
    # z-lists (the per-query lists saved in results); filing-variant selection
    # rides predict.py --variant. No leak: the truth key is never preloaded
    # (class3 strip, no metadata keys), so it can never appear in a fused
    # list; cells are model output only.
    _sub_mrr = None
    _sub_nmol = 0
    _sub_viol: list = []
    _sub_rows: list = []
    _sub_bkmap: dict = {}
    try:
        import json as _bkjs
        with open("data/boardkey_exceptions.json") as _bkf:
            _sub_bkmap = _bkjs.load(_bkf).get("map", {})
    except Exception:
        _sub_bkmap = {}
    if str(getattr(a, "arm", "blind") or "blind") == "sub" and results:
        try:
            from collections import defaultdict as _dd3
            _sub_by_mol: dict = _dd3(list)
            for (_sqi, _srow, _splen, _sranked, _sline, _sswap) in results:
                _sub_by_mol[str(_SE["qkey"][int(_sqi)])].append(list(_sranked or []))
            _sub_rrs: list = []
            _sub_bbrrs: list = []
            for _smk, _slists in _sub_by_mol.items():
                _ssc: dict = {}
                for _slst in _slists:
                    _sseen = set()
                    for _si, _sk in enumerate(_slst):
                        if _si >= 25 or not _sk or _sk in _sseen:
                            continue
                        _sseen.add(_sk)
                        _ssc[_sk] = _ssc.get(_sk, 0.0) + 1.0 / (60.0 + (_si + 1))
                _sfused = sorted(_ssc, key=lambda _k: -_ssc[_k])[:25]
                _sub_rrs.append(M.reciprocal_rank(_smk, _sfused))
                _sub_bbrrs.append(M.reciprocal_rank_board(str(_sub_bkmap.get(_smk, _smk)), [str(_sub_bkmap.get(_k, _k)) for _k in _sfused]))
                _scells = [str((_smi_sub or {}).get(str(_k), "")) for _k in _sfused]
                _scells = [_c for _c in _scells if _c]
                _sub_rows.append([str(_smk), ";".join(_scells[:25])])
            _sub_mrr = float(np.mean(_sub_rrs)) if _sub_rrs else 0.0
            _sub_mrr_board = float(np.mean(_sub_bbrrs)) if _sub_bbrrs else 0.0
            _sub_nmol = len(_sub_rows)
            _sub_viol = M.validate_submission(_sub_rows)
            print("sub arm molecules=" + str(_sub_nmol) + " mrr_sub_z=" + ("%.4f" % _sub_mrr)
                  + " violations=" + str(len(_sub_viol)), flush=True)
            if _sub_viol:
                raise SystemExit("SUB-ARM submission INVALID violations="+str(len(_sub_viol))+" e.g. "+str(_sub_viol[0])[:160]+" â submission.csv would be rejected; fail loud, never ship blind")
            if _sub_nmol == 0:
                raise SystemExit("SUB-ARM scored 0 molecules â the stage measured nothing; fail loud")
        except Exception as _se:
            print("sub scoring skipped (" + str(_se)[:120] + ")", flush=True)

    # VAL2X (board-proxy: per-molecule RRF fusion of per-spectrum z-lists
    # grouped by truth key, top-25 SMILES cells, official MRR25 + accepting
    # MRRall). Measure-only: reads z-lists, reorders nothing per-query.
    # Truth keys group (molecule_id proxy); no spectra staged, no candidacy
    # change. Honest (no freebies): cross/class2 holdouts keep held spectra
    # out of the library; cells are model output only.
    _val2x_nmol = 0
    _val2x_mrr_all = 0.0
    _val2x_mrr25 = 0.0
    _val2x_hit25 = 0.0
    _val2x_viol: list = []
    if bool(getattr(a, "val2x", 0)) and results:
        try:
            from collections import defaultdict as _ddvx
            _vx_by_mol: dict = _ddvx(list)
            for (_vqi, _vrow, _vplen, _vranked, _vline, _vswap) in results:
                _vx_by_mol[str(_SE["qkey"][int(_vqi)])].append(list(_vranked or []))
            _vx_rr_all: list = []
            _vx_rr25: list = []
            _vx_hit: list = []
            for _vmk, _vlists in _vx_by_mol.items():
                _vfused = M.val2x_fuse_rrf(_vlists)
                _vg = M.val2x_grade_molecule(_vmk, _vfused, _smi_sub, _sub_bkmap)
                _vx_rr_all.append(float(_vg.get("rr_all", 0.0)))
                _vx_rr25.append(float(_vg.get("rr25", 0.0)))
                _vx_hit.append(1.0 if float(_vg.get("rr25", 0.0)) > 0 else 0.0)
                _val2x_viol.extend(list(_vg.get("violations", []) or []))
            _val2x_nmol = len(_vx_by_mol)
            if _vx_rr_all:
                _val2x_mrr_all = float(sum(_vx_rr_all) / len(_vx_rr_all))
                _val2x_mrr25 = float(sum(_vx_rr25) / len(_vx_rr25))
                _val2x_hit25 = float(sum(_vx_hit) / len(_vx_hit))
            print("VAL2X molecules=" + str(_val2x_nmol) + " mrr_all=" + ("%.4f" % _val2x_mrr_all)
                  + " mrr25=" + ("%.4f" % _val2x_mrr25) + " hit25=" + ("%.4f" % _val2x_hit25)
                  + " violations=" + str(len(_val2x_viol)), flush=True)
            if _val2x_nmol == 0:
                raise SystemExit("VAL2X scored 0 molecules -- the stage measured nothing; fail loud")
            if _val2x_viol:
                raise SystemExit("VAL2X submission INVALID violations=" + str(len(_val2x_viol)) + " e.g. " + str(_val2x_viol[0])[:160] + " -- fail loud, never ship blind")
        except SystemExit:
            raise
        except Exception as _ve:
            print("val2x scoring skipped (" + str(_ve)[:120] + ")", flush=True)

    _audit_phase("subscore")
    preds: dict = {}
    _VLIST = VARIANTS + ["cons"] + (["fused"] if _SE.get("fuse") else []) + (["anchor"] if _SE.get("anchor_on") else []) + (["weak"] if _SE.get("weak_on") else []) + (["fit"] if _SE.get("fit_on") else []) + (["fitnp"] if _SE.get("fitnp_on") else []) + (["adct"] if _SE.get("adct_on") else []) + (["b1"] if _SE.get("bpint_on") else [])
    rrs: dict = {v: [] for v in _VLIST}
    pools: list = []
    qidx: list = []
    swaps: list = []
    for qi, row, plen, ranked, line, swap in results:
        pools.append(int(plen))  # M201: searchsorted yields int64 â json can't serialize it
        for v in _VLIST:
            rrs[v].append(row.get(v, 0.0))
        if ranked is not None:
            preds[str(qi)] = ranked
        qidx.append(int(qi))
        swaps.append(1.0 if swap else 0.0)

    def _avg(x):
        return float(np.mean(x)) if x else 0.0

    # TANIMOTO-LENS (test-side only, never retrieval): per-query Tanimoto of
    # z rank-1..25 SMILES vs truth SMILES, via quality.py (same Morgan bits
    # the engine scores). Means only in JSON. Cost ~Âµs-molecule (measured
    # 1.5Âµs fp + 7.4Âµs Tanimoto per pair in mirror harness).
    _tq_top1 = _tq_best = 0.0
    _tq_hit08 = _tq_n = 0
    _tq_cache: dict = {}
    # Per-query rows for outlier hunts (which queries get lucky, and why).
    _tq_top1_rows: list = []
    _tq_best_rows: list = []

    def _tq_bits(_s):
        _b = _tq_cache.get(_s)
        if _b is None:
            try:
                _b = Q.morgan_bits(_s)
            except Exception:
                _b = [0] * 32
            _tq_cache[_s] = _b
        return _b

    # SHUFFLED BASELINE (M13 for the lens): random-over-rankable-pool, same
    # queries, seeded default_rng (deterministic). Adjudication is
    # real-vs-shuffled, never real-vs-rhetoric. Universe = pool keys with
    # known SMILES (what the engine could rank); held non-truth pool keys
    # have no SMILES parent-side and are excluded â documented, not hidden.
    _sel_by_qi: dict = {}
    try:
        for _s in selected:
            if _s is not None and len(_s) > 4:
                _sel_by_qi[int(_s[1])] = (list(_s[3]) + list(_s[4]))
    except Exception:
        _sel_by_qi = {}
    # ORACLE pool-only windows (Recall@1500 = truth in pool_keys).
    _pool_by_qi: dict = {}
    try:
        for _s in selected:
            if _s is not None and len(_s) > 4:
                _pool_by_qi[int(_s[1])] = list(_s[4])
    except Exception:
        _pool_by_qi = {}
    _shuf_rng = np.random.default_rng(20261124)
    _tq_s_top1 = _tq_s_best = 0.0
    _tq_s_n = 0
    for _qi2, _row2, _plen2, _ranked2, _line2, _swap2 in results:
        try:
            _t = str((_SE.get("qkey") or {}).get(int(_qi2), ""))
            _ts = _smi_sub.get(_t, "") if isinstance(_smi_sub, dict) else ""
            if not _ts or not _ranked2:
                continue
            _tb = _tq_bits(_ts)
            _trow = [Q.tanimoto(_tq_bits(_smi_sub.get(str(_k), "")), _tb)
                     for _k in list(_ranked2)[:25]]
            if not _trow:
                continue
            _tq_top1 += _trow[0]
            _bb = max(_trow)
            _tq_best += _bb
            _tq_top1_rows.append(round(float(_trow[0]), 4))
            _tq_best_rows.append(round(float(_bb), 4))
            if _bb >= 0.8:
                _tq_hit08 += 1
            _tq_n += 1
            _pk = [str(_k) for _k in (_sel_by_qi.get(int(_qi2), []) or [])]
            _pk = [_k for _k in _pk if _smi_sub.get(_k, "")]
            if _pk:
                for _ss in range(10):
                    _samp = list(_shuf_rng.choice(_pk, size=min(25, len(_pk)), replace=False))
                    _srow = [Q.tanimoto(_tq_bits(_smi_sub.get(_k, "")), _tb) for _k in _samp]
                    if _srow:
                        _tq_s_top1 += _srow[0]
                        _tq_s_best += max(_srow)
                        _tq_s_n += 1
        except Exception:
            continue
    # ORACLE staged-truth aggregates (measure-only; ghost game untouched).
    # Per query: z-truth rank (1-indexed full-order, 0 = absent), pool_hit
    # (truth in cand+pool windows), recall1500 (truth in pool window).
    # real_pool_hit echoes pool_hit: staging adds spectra nowhere, so the
    # unstaged ghost windows are identical by construction (same lists).
    _or_agg = {"on": bool(_oracle), "n": 0, "mrr_all": 0.0, "mrr25": 0.0,
               "median_rank": None, "frac_absent": 1.0,
               "pool_hit": 0.0, "recall1500": 0.0, "real_pool_hit": 0.0}
    _or_perq = {}
    if _oracle:
        _or_map = _SE.get("oracle_ranks") or {}
        _zranks, _ph, _rc = [], [], []
        for _qi in qidx:
            _tkey = str((_SE.get("qkey") or {}).get(int(_qi), ""))
            _qr = _or_map.get(int(_qi)) or {}
            try:
                _z = int(_qr.get("z", 0) or 0)
            except Exception:
                _z = 0
            _zranks.append(_z)
            try:
                _or_perq[str(int(_qi))] = {str(_k): int(_v) for _k, _v in _qr.items()}
            except Exception:
                _or_perq[str(int(_qi))] = {}
            _candpool = [str(_k) for _k in (_sel_by_qi.get(int(_qi)) or [])]
            _poolonly = [str(_k) for _k in (_pool_by_qi.get(int(_qi)) or [])]
            _ph.append(1.0 if _tkey and _tkey in _candpool else 0.0)
            _rc.append(1.0 if _tkey and _tkey in _poolonly else 0.0)
        _or_agg.update(oracle_aggregates(_zranks, _ph, _rc))
        _or_agg["real_pool_hit"] = float(_or_agg.get("pool_hit", 0.0))
        print("ORACLE n=" + str(_or_agg.get("n")) + " pool_hit=" + ("%.4f" % _or_agg.get("pool_hit", 0.0))
              + " recall1500=" + ("%.4f" % _or_agg.get("recall1500", 0.0))
              + " mrr_all=" + ("%.4f" % _or_agg.get("mrr_all", 0.0))
              + " mrr25=" + ("%.4f" % _or_agg.get("mrr25", 0.0))
              + " med_rank=" + str(_or_agg.get("median_rank"))
              + " absent=" + ("%.3f" % _or_agg.get("frac_absent", 1.0)), flush=True)
    out = {"mask": a.mask, "engine": "rust", "shard": a.shard, "shards": a.shards, "n": len(rrs["z"]), "mrr": _avg(rrs["z"]),
           "mrr_lib": _avg(rrs["lib"]), "mrr_analog": _avg(rrs["analog"]),
           "mrr_frag": _avg(rrs["frag"]), "mrr_rrf": _avg(rrs["rrf"]),
           "mrr_cascade": _avg(rrs["cascade"]),
           "mrr_bin": _avg(rrs["bin"]), "mrr_rrfb": _avg(rrs["rrfb"]),
           "mrr_binw": _avg(rrs["binw"]), "mrr_router": _avg(rrs["router"]), "mrr_stein": _avg(rrs["stein"]),
            "mrr_mass": _avg(rrs["mass"]),
            "mrr_zw": _avg(rrs["zw"]), "mrr_rrfw": _avg(rrs["rrfw"]),
            "mrr_pure": _avg(rrs["pure"]),
            "mrr_libce": _avg(rrs["libce"]), "mrr_ent": _avg(rrs["ent"]),
            "mrr_gate": _avg(rrs["gate"]),
            "mrr_tree": _avg(rrs.get("tree", [])),
            "mrr_selmax": _avg(rrs.get("selmax", [])),
            "mrr_selrank": _avg(rrs.get("selrank", [])),
            "mrr_hung": _avg(rrs.get("hung", [])),
            "mrr_jhung": _avg(rrs.get("jhung", [])),
            "mrr_np": _avg(rrs.get("np", [])),
            "mrr_hungce": _avg(rrs.get("hungce", [])),
            "mrr_tbm": _avg(rrs.get("tbm", [])),
            "mrr_k1s": _avg(rrs.get("k1s", [])),
            "mrr_motif": _avg(rrs.get("motif", [])),
            "mrr_cleav": _avg(rrs.get("cleav", [])),
            "mrr_fp": _avg(rrs.get("fp", [])),
            "mrr_entw": _avg(rrs.get("entw", [])),
            "mrr_lgbma": _avg(rrs.get("lgbma", [])),
            "mrr_lgbmb": _avg(rrs.get("lgbmb", [])),
            "mrr_lgbmc": _avg(rrs.get("lgbmc", [])),
            "mrr_lgbmr": _avg(rrs.get("lgbmr", [])),
            "mrr_cons": _avg(rrs.get("cons", [])),
            "mrr_nrrf": _avg(rrs.get("nrrf", [])),
            "fusion": fusion,
            "recall_topk_k": float(a.recall_topk or 0.0),
            "recall_at_k": _avg(_SE.get("recall_hits") or []),
            "qpeak": a.qpeak, "qloss": a.qloss,
            "mass_swap_rate": _avg(swaps),
            "truth_in_union": _tin, "keys_in_lib": _hit,
            "sword_on": bool(_sword_level),
            "sword_level": int(_sword_level),
            "sword_only": bool(_sword_only),
            "phonebook": bool(_pb),
            "true2": bool(_t2 and a.mask == "class2"),
            "dump": bool(_dump),
            "pairs": (_SE.get("dump_pairs") if _dump else None),
            "sword_cand0": int(_sword_c[0]),
            "sword_cand1": int(_sword_c[_sword_level] if _sword_level else _sword_c[0]),
            "sword_stages": [int(v) for v in _sword_c],
            "sword_fb_rate": (_sword_fb / _sword_fn) if _sword_fn else None,
            "pool_parity_rate": (_pc_hit / _pc_n if _pc_n else None),
            "pool_parity_n": int(_pc_n), "pool_parity_nulls": int(_pc_null),
            "select_parity_hit": int(_sl_hit), "select_parity_n": int(_sl_n), "select_parity_nulls": int(_sl_null),
            "select_parity_detail": _sl_det,
            "oracle": bool(_oracle),
            "oracle_ranks": _or_perq,
            "oracle_mrr_all": float(_or_agg.get("mrr_all", 0.0)),
            "oracle_mrr25": float(_or_agg.get("mrr25", 0.0)),
            "oracle_median_rank": _or_agg.get("median_rank"),
            "oracle_frac_absent": float(_or_agg.get("frac_absent", 1.0)),
            "oracle_pool_hit": float(_or_agg.get("pool_hit", 0.0)),
            "oracle_recall1500": float(_or_agg.get("recall1500", 0.0)),
            "oracle_real_pool_hit": float(_or_agg.get("real_pool_hit", 0.0)),
            "oracle_n": int(_or_agg.get("n", 0)),
            "keys_total": _ncand + _npool, "n_truths": len(_truths),
            "hit1": _avg([r == 1.0 for r in rrs["z"]]),
            "hit25": _avg([r > 0 for r in rrs["z"]]),
            "hit1_cascade": _avg([r == 1.0 for r in rrs["cascade"]]),
            "hit25_cascade": _avg([r > 0 for r in rrs["cascade"]]),
            "mol_rrf": bool(_mol_on),
            "val2x": bool(getattr(a, "val2x", 0)),
            "val2x_nmol": int(_val2x_nmol),
            "val2x_mrr_all": float(_val2x_mrr_all),
            "val2x_mrr25": float(_val2x_mrr25),
            "val2x_hit25": float(_val2x_hit25),
            "val2x_violations": list(_val2x_viol),
            "sub_arm": bool(str(getattr(a, "arm", "blind") or "blind") == "sub"),
            "mrr_sub_z": (float(_sub_mrr) if _sub_mrr is not None else None),
            "mrr_sub_board": (float(_sub_mrr_board) if "_sub_mrr_board" in dir() else None),
            "sub_map_size": int(len(_sub_bkmap)),
            "sub_n_mol": int(_sub_nmol),
            "sub_violations": list(_sub_viol or []),
            "sub_rows": [[str(_m), str(_c)] for _m, _c in _sub_rows],
            "tta": bool(getattr(a, "tta", 0)),
            "formula_ppm": float(getattr(a, "formula_ppm", 0.0) or 0.0),
            "formula_gate_fed": bool(_SE.get("fppm_idx")),
            "rrs": {v: [round(float(x), 6) for x in rrs[v]] for v in _VLIST},
            "pools": pools, "qidx": qidx, "mass_swaps": [int(s) for s in swaps],
            "qhit_lib": "".join("1" if float(x) > 0 else "0" for x in rrs["lib"]),
            "qhit_z": "".join("1" if float(x) > 0 else "0" for x in rrs["z"]),
            "tanimoto_top1": (_tq_top1 / _tq_n) if _tq_n else 0.0,
            "tanimoto_best": (_tq_best / _tq_n) if _tq_n else 0.0,
            "tanimoto_hit08": (_tq_hit08 / _tq_n) if _tq_n else 0.0,
            "tanimoto_n": int(_tq_n),
            "tanimoto_top1_row": _tq_top1_rows,
            "tanimoto_best_row": _tq_best_rows,
            "tanimoto_top1_med": float(np.median(_tq_top1_rows)) if _tq_top1_rows else 0.0,
            "tanimoto_best_med": float(np.median(_tq_best_rows)) if _tq_best_rows else 0.0,
            "tanimoto_shuf_top1": (_tq_s_top1 / _tq_s_n) if _tq_s_n else 0.0,
            "tanimoto_shuf_best": (_tq_s_best / _tq_s_n) if _tq_s_n else 0.0,
            "tanimoto_shuf_n": int(_tq_s_n)}
    if _SE.get("fuse"):
        out["mrr_fused"] = _avg(rrs.get("fused", []))
    if _SE.get("anchor_on"):
        out["mrr_anchor"] = _avg(rrs.get("anchor", []))
    if _SE.get("weak_on"):
        out["mrr_weak"] = _avg(rrs.get("weak", []))
    if _SE.get("fit_on"):
        out["mrr_fit"] = _avg(rrs.get("fit", []))
    if _SE.get("fitnp_on"):
        out["mrr_fitnp"] = _avg(rrs.get("fitnp", []))
    if _SE.get("adct_on"):
        out["mrr_adct"] = _avg(rrs.get("adct", []))
    if _SE.get("bpint_on"):
        out["mrr_b1"] = _avg(rrs.get("b1", []))
    _audit_phase("write")
    with open(out_path, "w") as f:
        json.dump(out, f)
    if _SE.get("rankdump_on"):
        try:
            _rd_lists = _SE.get("rankdump_lists", {}) or {}
            _rd_truth = _SE.get("rankdump_truth", {}) or {}
            _rd_qkeys = _SE.get("qkey", {}) or {}
            _rd_qs = sorted(_rd_lists)
            _rd_out = {"n": len(_rd_qs), "members": list(P_FUSE_MEMBERS),
                       "qidx": [int(q) for q in _rd_qs],
                       "qkeys": [str(_rd_qkeys.get(int(q), int(q))) for q in _rd_qs],
                       "truth": [_rd_truth.get(int(q)) for q in _rd_qs],
                       "lists": {str(q): {m: (_rd_lists[int(q)].get(m, []) if isinstance(_rd_lists[int(q)], dict) else []) for m in P_FUSE_MEMBERS} for q in _rd_qs}}
            with open(out_path.replace(".json", "-ranklists.json"), "w") as _rf:
                json.dump(_rd_out, _rf)
            if not _rd_qs:
                print("RANKDUMP EMPTY (capture never ran)", flush=True)
            print("RANKDUMP n=" + str(len(_rd_qs)), flush=True)
        except Exception as _rde:
            print("rankdump skipped (" + str(_rde)[:120] + ")", flush=True)
    try:
        with open(_STATUS_PATH, "a") as sf:
            sf.write("DONE n=" + str(len(rrs["z"])) + "\n")
    except Exception:
        pass
    try:
        engine.close()
    except Exception:
        pass
    try:
        _stop.set()
    except Exception:
        pass
    print(json.dumps(out))


if __name__ == "__main__":
    main()
