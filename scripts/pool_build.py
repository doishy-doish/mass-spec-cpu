"""pool_build.py -- COCONUT pool download + stats (background, never scoring path).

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

Usage:
  PYTHONPATH=src python scripts/pool_build.py --out results/pool-build.json
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import shutil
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="https://user.uploads.dev/file/429aaabf359880ee7494fc89ad906a7d.gz")
    ap.add_argument("--out", default="results/pool-build.json")
    ap.add_argument("--pool", default="data/coconut_pool.tsv.gz")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    t0 = time.perf_counter()
    os.makedirs(os.path.dirname(a.pool) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    note = ""
    ok = False
    rows = 0
    bad = 0
    sample = []
    try:
        req = urllib.request.Request(a.url, headers={"User-Agent": "mass-spec-cpu-pool-build"})
        with urllib.request.urlopen(req, timeout=600) as resp, open(a.pool, "wb") as f:
            shutil.copyfileobj(resp, f)
        with gzip.open(a.pool, "rt") as f:
            for i, line in enumerate(f):
                if a.limit and i >= a.limit:
                    break
                parts = line.rstrip("\n").split("\t")
                if len(parts) != 3 or not parts[0]:
                    bad += 1
                    continue
                rows += 1
                if len(sample) < 3:
                    sample.append({"key14": parts[0][:14], "formula": parts[1][:32]})
        ok = rows > 0
        note = "download+stats ok" if ok else "empty pool"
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
    wall = time.perf_counter() - t0
    out = {"ok": bool(ok), "rows": int(rows), "bad": int(bad),
           "url": a.url, "pool": a.pool, "sample": sample,
           "train_keys": train_keys, "overlap": overlap, "note": note,
           "wall_s": round(wall, 2), "peak_rss_mb": _mem_mb(),
           "pool_use": "Q5a structures only (facts, not spectra); cutover bench-gated",
           "attribution": "COCONUT Zenodo 5336447 CC-BY-4.0"}
    with open(a.out, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out))


if __name__ == "__main__":
    main()
