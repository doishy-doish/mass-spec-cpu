"""pool_build.py -- COCONUT pool download + stats + slim pool-table emission.

Attribution (CC-BY-4.0): COCONUT4MetFrag_april.csv, COCONUT Zenodo record 5336447
(https://zenodo.org/records/5336447), licence CC-BY-4.0. Derived key14/formula/smiles
pool (394,632 rows, deduped) re-hosted as coconut_pool.tsv.gz:
https://user.uploads.dev/file/429aaabf359880ee7494fc89ad906a7d.gz

What it does (and does NOT do):
- Downloads the pool tsv.gz, gunzips in-stream, counts rows, validates 3-col
  key14/formula/smiles shape, optionally merges train key14s (when
  data/train.parquet is readable) and reports overlap.
- NEVER touches the scoring pool; cutover is bench-gated on a separate parity run
  (Q5a structures are MetFrag candidate prerequisite on spectra-held-out
  molecules -- facts, not answers, per A12).
- Writes results/pool-build.json + saves the pool to data/coconut_pool.tsv.gz.
- R1 (2026-12-03): ALSO emits the pool table into data/slim/ for the one-download
  kernel bundle (no scoring change -- selection stays unfed until R2):
    pool_keys.json        ordered key14 universe (train keys first, then COCONUT-only)
    pool_smiles.json      first smiles per pool key
    pool_formula.f64.zst  monoisotopic neutral mass per pool key (f64 LE, zstd-3;
                          NaN = unknown formula / parse fail -> gate passes open)
    pool_manifest.json    sha256 file table for the three pool files (the train
                          manifest.json is cached and stays untouched).
  Masses call input_plugs.formula_mass ONCE per unique formula (the per-candidate
  hot-path call dies in R2). Peak bytes are recorded in the out JSON (BLOAT rule).

Usage:
  PYTHONPATH=src python scripts/pool_build.py --out results/pool-build.json
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import shutil
import struct
import time
import urllib.request


def _mem_mb():
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) // 1024
    except Exception:
        pass
    return None


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def parse_pool_lines(lines):
    """Pure: tsv lines -> (keys in first-seen order, formula map, smiles map).

    Dedupes by key14 (first occurrence wins); skips malformed rows (counted
    as bad by the caller). No IO, no deps -- unit-tested.
    """
    keys: list = []
    seen: set = set()
    formula: dict = {}
    smiles: dict = {}
    rows = 0
    bad = 0
    for line in lines:
        parts = line.rstrip("\n").split("\t")
        if len(parts) != 3 or not parts[0]:
            bad += 1
            continue
        k = parts[0][:14]
        if k in seen:
            rows += 1
            continue
        seen.add(k)
        keys.append(k)
        formula[k] = parts[1]
        smiles[k] = parts[2]
        rows += 1
    return keys, formula, smiles, rows, bad


def order_pool_keys(train_keys, coconut_keys):
    """Pure: train keys first (given order), then COCONUT-only (file order).

    M262 order contract: the consumer aligns parallel arrays by index, never
    by length-guess. First-seen order on both sides, deduped.
    """
    seen: set = set()
    out: list = []
    for k in list(train_keys or []):
        if k and k not in seen:
            seen.add(k)
            out.append(k)
    for k in list(coconut_keys or []):
        if k and k not in seen:
            seen.add(k)
            out.append(k)
    return out


def pool_masses(pool_keys, formula_map):
    """Pure-ish: monoisotopic mass per pool key (stdlib only).

    Calls input_plugs.formula_mass ONCE per unique formula string (R1), NaN on
    unknown/parse-fail (gate passes open per formula_consistent). Returns a
    parallel list aligned to pool_keys by index (M262).
    """
    from mscpu.input_plugs import formula_mass

    uniq: dict = {}
    for k in pool_keys:
        f = formula_map.get(k, "")
        if f and f not in uniq:
            uniq[f] = None
    for f in list(uniq):
        try:
            uniq[f] = float(formula_mass(f))
        except Exception:
            uniq[f] = float("nan")
    out: list = []
    for k in pool_keys:
        f = formula_map.get(k, "")
        v = uniq.get(f, float("nan")) if f else float("nan")
        try:
            out.append(float(v))
        except Exception:
            out.append(float("nan"))
    return out


def write_pool(slim_dir, pool_keys, smiles_map, masses):
    """Write the three pool files + pool_manifest.json into slim_dir.

    Returns {files: {name: sha}, bytes: {name: n}, peak_bytes: total}.
    Overwrites only pool_* files; train store files are never touched.
    """
    try:
        import zstandard as zstd
    except ImportError as e:
        raise RuntimeError("pool emission needs zstandard (%s)" % (e,))
    os.makedirs(slim_dir, exist_ok=True)
    files: dict = {}
    nbytes: dict = {}

    def w(name: str, b: bytes):
        with open(os.path.join(slim_dir, name), "wb") as f:
            f.write(b)
        files[name] = _sha(b)
        nbytes[name] = len(b)

    w("pool_keys.json", json.dumps(pool_keys).encode())
    w("pool_smiles.json", json.dumps(
        {k: smiles_map.get(k, "") for k in pool_keys}).encode())
    raw = struct.pack("<%dd" % len(masses), *masses) if masses else b""
    w("pool_formula.f64.zst", zstd.compress(raw, 3))
    man = {"keys": len(pool_keys),
           "codec": "f64le+zstd3",
           "files": files,
           "note": "R1 pool table: train-first key universe + first smiles + "
                   "monoisotopic mass (NaN = unknown). No scoring use (R2)."}
    mb = json.dumps(man, indent=2).encode()
    with open(os.path.join(slim_dir, "pool_manifest.json"), "wb") as f:
        f.write(mb)
    files["pool_manifest.json"] = _sha(mb)
    nbytes["pool_manifest.json"] = len(mb)
    return {"files": files, "bytes": nbytes,
            "peak_bytes": sum(nbytes.values())}


def _train_keys_ordered(slim_dir):
    """Train key14 order for train-first pooling (best-effort, never fails).

    Prefers slim keys.json (ordered, no parquet read); falls back to
    train.parquet via pyarrow; else []. Returns (keys, source).
    """
    kj = os.path.join(slim_dir or "data/slim", "keys.json")
    try:
        if os.path.isfile(kj):
            with open(kj) as f:
                keys = json.load(f)
            if isinstance(keys, list) and keys:
                return [str(k) for k in keys], "slim-keys.json"
    except Exception:
        pass
    try:
        import pyarrow.parquet as pq
        if os.path.exists("data/train.parquet"):
            pf = pq.ParquetFile("data/train.parquet", memory_map=True)
            seen: set = set()
            ordered: list = []
            for batch in pf.iter_batches(batch_size=250_000,
                                         columns=["inchikey14"]):
                for x in batch.to_pydict()["inchikey14"]:
                    k = str(x)
                    if k not in seen:
                        seen.add(k)
                        ordered.append(k)
            if ordered:
                return ordered, "train.parquet"
    except Exception:
        pass
    return [], "none"


def _slim_smiles(slim_dir):
    try:
        p = os.path.join(slim_dir or "data/slim", "smiles.json")
        if os.path.isfile(p):
            with open(p) as f:
                d = json.load(f)
            if isinstance(d, dict):
                return {str(k): str(v) for k, v in d.items()}
    except Exception:
        pass
    return {}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="https://user.uploads.dev/file/429aaabf359880ee7494fc89ad906a7d.gz")
    ap.add_argument("--out", default="results/pool-build.json")
    ap.add_argument("--pool", default="data/coconut_pool.tsv.gz")
    ap.add_argument("--slim-dir", default="data/slim")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--no-emit-pool", action="store_true",
                    help="skip slim pool-table emission (stats only)")
    a = ap.parse_args()
    t0 = time.perf_counter()
    os.makedirs(os.path.dirname(a.pool) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    note = ""
    ok = False
    rows = 0
    bad = 0
    sample = []
    coconut_keys: list = []
    coconut_formula: dict = {}
    coconut_smiles: dict = {}
    try:
        req = urllib.request.Request(a.url, headers={"User-Agent": "mass-spec-cpu-pool-build"})
        with urllib.request.urlopen(req, timeout=600) as resp, open(a.pool, "wb") as f:
            shutil.copyfileobj(resp, f)
        with gzip.open(a.pool, "rt") as f:
            buf: list = []
            for i, line in enumerate(f):
                if a.limit and i >= a.limit:
                    break
                buf.append(line)
                if len(buf) >= 200000:
                    k, fm, sm, r, b = parse_pool_lines(buf)
                    coconut_keys.extend(x for x in k if x not in coconut_formula)
                    coconut_formula.update(fm)
                    coconut_smiles.update(sm)
                    rows += r
                    bad += b
                    buf = []
            if buf:
                k, fm, sm, r, b = parse_pool_lines(buf)
                coconut_keys.extend(x for x in k if x not in coconut_formula)
                coconut_formula.update(fm)
                coconut_smiles.update(sm)
                rows += r
                bad += b
        # parse_pool_lines counts unique-row + dup rows in `rows`; keep shape.
        ok = rows > 0
        note = "download+stats ok" if ok else "empty pool"
        if len(sample) == 0 and coconut_keys:
            for k in coconut_keys[:3]:
                sample.append({"key14": k[:14],
                               "formula": str(coconut_formula.get(k, ""))[:32]})
    except Exception as e:
        note = "failed: %s" % (e,)
        ok = False
    train_keys = None
    overlap = None
    try:
        import pyarrow.parquet as pq
        if os.path.exists("data/train.parquet"):
            pf = pq.ParquetFile("data/train.parquet", memory_map=True)
            seen = set()
            for batch in pf.iter_batches(batch_size=250_000, columns=["inchikey14"]):
                for x in batch.to_pydict()["inchikey14"]:
                    seen.add(str(x))
            train_keys = len(seen)
            overlap = "train-read-ok; pool-vs-train diff in bench step"
    except Exception as e:
        overlap = "train-merge skipped: %s" % (e,)
    # R1 pool-table emission (no scoring change; selection stays unfed).
    emit_ok = False
    emit_note = "skipped (--no-emit-pool)" if a.no_emit_pool else ""
    pool_files: dict = {}
    pool_bytes: dict = {}
    pool_peak = 0
    pool_n = 0
    pool_source = "none"
    formula_known = 0
    if ok and not a.no_emit_pool:
        try:
            tkeys, tsource = _train_keys_ordered(a.slim_dir)
            pool_source = ("slim-keys.json" if tsource == "slim-keys.json"
                           else tsource)
            pool_keys = order_pool_keys(tkeys, coconut_keys)
            sm = dict(coconut_smiles)
            for k, v in _slim_smiles(a.slim_dir).items():
                if k not in sm:
                    sm[k] = v
            masses = pool_masses(pool_keys, coconut_formula)
            formula_known = sum(1 for v in masses if v == v)
            w = write_pool(a.slim_dir, pool_keys, sm, masses)
            pool_files = w["files"]
            pool_bytes = w["bytes"]
            pool_peak = w["peak_bytes"]
            pool_n = len(pool_keys)
            emit_ok = True
            emit_note = "emitted via %s" % (pool_source,)
        except Exception as e:
            emit_ok = False
            emit_note = "emit failed: %s" % (e,)
    wall = time.perf_counter() - t0
    out = {"ok": bool(ok), "rows": int(rows), "bad": int(bad),
           "url": a.url, "pool": a.pool, "sample": sample,
           "train_keys": train_keys, "overlap": overlap, "note": note,
           "wall_s": round(wall, 2), "peak_rss_mb": _mem_mb(),
           "pool_use": "Q5a structures only (facts, not spectra); cutover bench-gated",
           "attribution": "COCONUT Zenodo 5336447 CC-BY-4.0",
           "emit_ok": bool(emit_ok), "emit_note": emit_note,
           "pool_n": int(pool_n), "pool_source": pool_source,
           "pool_formula_known": int(formula_known),
           "pool_files": pool_files, "pool_bytes": pool_bytes,
           "pool_peak_bytes": int(pool_peak)}
    with open(a.out, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out))


if __name__ == "__main__":
    main()
