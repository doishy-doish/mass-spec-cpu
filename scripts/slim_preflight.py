"""slim_preflight.py — compatibility probe for `binvec build-slim`.

Runs BEFORE the heavy convert in the slimbuild step and fails LOUD (exit 1)
whenever train.parquet would make the Rust builder panic. Every check below
maps 1:1 to a panic/assert site in rust-bitvec/src/slimbuild.rs — the comment
on each check names it. This is the debugger the 3 dead refires never had:
a 30-second loud verdict instead of a 40-minute mystery panic.

Reads footer statistics (null counts, no data scan) + ONE row-group sample
for type-level checks, so it stays small-RSS by construction — it must never
repeat the whole-table pylist load that killed two runners.

Usage:
  python scripts/slim_preflight.py --train data/train.parquet
"""

from __future__ import annotations

import argparse
import sys

NEED_COLS = ["inchikey14", "normalized_smiles", "precursor_mz",
             "adduct", "instrument_type", "ms2_mzs",
             "ms2_normalized_intensities", "collision_energy_ev"]


def fail(msg: str) -> "NoReturn":  # noqa: F821
    print(f"PREFLIGHT-RED {msg}", flush=True)
    raise SystemExit(1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--sample-rows", type=int, default=65536)
    a = ap.parse_args()

    try:
        import pyarrow.parquet as pq
    except ImportError:
        fail("pyarrow missing (pip install pyarrow)")

    try:
        pf = pq.ParquetFile(a.train)
    except Exception as e:
        fail(f"parquet open failed: {e}")

    md = pf.metadata
    nrows = md.num_rows
    nrg = md.num_row_groups
    print(f"PREFLIGHT rows={nrows} row_groups={nrg}", flush=True)

    schema = pf.schema_arrow
    names = [schema.field(i).name for i in range(len(schema))]
    missing = [c for c in NEED_COLS if c not in names]
    if missing:
        # slimbuild.rs: schema.index_of(name).expect("slimbuild: missing ...")
        fail(f"missing columns (builder .expect panics): {missing}")

    ft = {name: str(schema.field(name).type) for name in NEED_COLS
          if name in names}
    for k, v in ft.items():
        print(f"PREFLIGHT type {k}: {v}", flush=True)

    # ms2 containers: slimbuild.rs list_f64 panics unless List/LargeList.
    for col in ("ms2_mzs", "ms2_normalized_intensities"):
        t = ft.get(col, "")
        if not (t.startswith("list<") or t.startswith("large_list<")):
            # ("slimbuild: ms2 column must be List/LargeList ...")
            fail(f"{col} is {t} — builder only reads List/LargeList")
        item = t.split("element:", 1)[-1].strip(" <>") if "element:" in t else t
        if not any(x in item for x in ("double", "float", "int64", "int32")):
            # ("slimbuild: ms2 list items must be float/int ...")
            fail(f"{col} items are {item} — builder only reads float/int items")

    # CE: slimbuild.rs ce_single_row panics on exotic physical types
    # (bool/decimal/struct/...); NullType (all-null) is accepted (None rows).
    ce_t = ft.get("collision_energy_ev", "")
    ce_ok = (ce_t.startswith(("list<", "large_list<")) or ce_t in (
        "double", "float", "int64", "int32", "string",
        "large_string", "null"))
    ce_item = ""
    if ce_t.startswith(("list<", "large_list<")):
        ce_item = ce_t.split("element:", 1)[-1].strip(" <>") if "element:" in ce_t else ce_t
        ce_ok = ce_ok and (ce_item in ("double", "float", "int64", "int32",
                                       "string", "large_string", "null") or not ce_item)
    if not ce_ok:
        fail(f"collision_energy_ev type {ce_t} (item {ce_item}) — builder panics")

    # Exact full-data null counts from footer stats (no data scan).
    # null key14/smiles: slimbuild.rs str_at panics (fail-loud by design,
    # "null ... fail loud"); a loud count here beats a mid-build panic.
    nulls: dict = {}
    try:
        for rg_i in range(nrg):
            rg = md.row_group(rg_i)
            for ci in range(rg.num_columns):
                cname = pf.schema[ci].name
                if cname not in ("inchikey14", "normalized_smiles",
                                 "ms2_mzs", "precursor_mz"):
                    continue
                try:
                    nc = rg.column(ci).statistics.null_count
                except Exception:
                    nc = None
                if nc is None:
                    nulls[cname] = None
                else:
                    nulls[cname] = (nulls.get(cname) or 0) + nc
    except Exception as e:
        print(f"PREFLIGHT footer-stats unreadable ({e}) — sampling only",
              flush=True)
    for k, v in nulls.items():
        print(f"PREFLIGHT footer-nulls {k}: {v}", flush=True)
    if (nulls.get("inchikey14") or 0) > 0:
        # str_at(..., nullable_none=false) panics on null key14.
        fail(f"null inchikey14 rows={nulls['inchikey14']} — builder fails loud by design; clean the input first")
    if (nulls.get("normalized_smiles") or 0) > 0:
        fail(f"null normalized_smiles rows={nulls['normalized_smiles']} — builder fails loud by design; clean the input first")

    # One row-group sample: enum cardinality (u8 assert in builder) +
    # spot confirmation of the footer null counts.
    try:
        sample = pf.read_row_group(0, columns=["adduct", "instrument_type",
                                               "inchikey14", "normalized_smiles"])
    except Exception as e:
        fail(f"sample read failed: {e}")
    ad = sample.column("adduct").to_pylist()
    it = sample.column("instrument_type").to_pylist()
    ad_u = sorted(set("None" if x is None else str(x) for x in ad))
    it_u = sorted(set("None" if x is None else str(x) for x in it))
    # Builder mirrors Python str(None)="None" then asserts <=256 enums.
    print(f"PREFLIGHT sample-rows={sample.num_rows} adducts={len(ad_u)} "
          f"instruments={len(it_u)}", flush=True)
    if len(ad_u) > 256 or len(it_u) > 256:
        fail("enum overflow (>256) — builder asserts; input outside contract")
    sk = sample.column("inchikey14").to_pylist()
    ss = sample.column("normalized_smiles").to_pylist()
    if any(x is None for x in sk):
        fail("sample has null inchikey14 (footer stats missed it?)")
    if any(x is None for x in ss):
        fail("sample has null normalized_smiles (footer stats missed it?)")

    print(f"PREFLIGHT-GREEN rows={nrows} ms2-ok ce-ok enums-ok "
          f"adducts~{len(ad_u)} instruments~{len(it_u)}", flush=True)


if __name__ == "__main__":
    main()
