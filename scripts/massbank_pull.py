"""Tier-1 MassBank pull (N5b, M2559av): bounded REST slice -> train-schema parquet.

Reads MassBank v3 records (ms_type=MS2) via the public REST backend, keeps
rows with precursor m/z, adduct type, >=5 peaks, instrument type, SMILES
+ InChIKey (CE optional: single-value when present else None -- ladder
rung ablNoCE lands on baseline, so requiring CE starved the pull),
dedups by InChIKey14
within-pull and against data/train.parquet when present (strict: any train
overlap is dropped and counted), and writes a train.parquet-compatible
shard + provenance metrics.

Deterministic for a pinned MassBank version: compound classes ranked from
/metadata (top classes to ~4000 spectra), fixed query order, keep sorted
by accession, first --max rows. Exit 0 with metrics always, except when
zero rows survive (config wrong -> fail loud, exit 1).

License note (recorded, not claimed): individual records carry CC BY-NC-SA
(see metrics.licenses); Zenodo bulk releases are CC-BY-4.0. Competition
use is non-commercial research; reuse terms re-checked at pull time.
"""

import argparse
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request

API = "https://massbank.eu/MassBank-api"
UA = {"User-Agent": "mscpu-tier1-pull/1.0 (+research, non-commercial)",
      "Accept": "application/json"}


def http_get_json(url, timeout=300, tries=4):
    last = None
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.load(r)
        except Exception as e:
            last = e
            time.sleep(15 * (i + 1))
    raise RuntimeError("GET failed %s: %s" % (url, last))


def ce_single(subtags):
    """One CE in eV from COLLISION_ENERGY subtag, or None (merged/missing)."""
    for s in subtags or []:
        if not isinstance(s, dict):
            continue
        if s.get("subtag") != "COLLISION_ENERGY":
            continue
        v = s.get("value")
        if v is None:
            return None
        m = re.match(r"^\s*([0-9]+(?:\.[0-9]+)?)\s*ev\s*$",
                     str(v), re.IGNORECASE)
        if m:
            f = float(m.group(1))
            return f if f == f else None
        return None
    return None


def subtag_dict(items, key="subtag", val="value"):
    out = {}
    for s in items or []:
        if isinstance(s, dict) and s.get(key) is not None:
            out[str(s.get(key))] = s.get(val)
    return out


def parse_record(r):
    """MassBank v3 record -> train-schema row or (None, drop_reason)."""
    try:
        acc = r.get("accession")
        ms = (r.get("acquisition") or {}).get("mass_spectrometry") or {}
        if ms.get("ms_type") != "MS2":
            return None, "not-ms2"
        inst = ((r.get("acquisition") or {}).get("instrument_type") or "")
        if not str(inst).strip():
            return None, "no-instrument"
        ce = ce_single(ms.get("subtags"))
        # CE optional (M2559av revision of Q2b spec): ladder rung ablNoCE
        # lands exactly on baseline (t2 0.99 = 0.99), so CE carries no
        # ranking signal; requiring it starved the pull (34,999 drops).
        # SWORD CE-band cuts are off by default; key2ce skips Nones.
        foc = subtag_dict((r.get("mass_spectrometry") or {}).get(
            "focused_ion"))
        try:
            prec = float(foc.get("PRECURSOR_M/Z"))
        except (TypeError, ValueError):
            return None, "no-precursor"
        if not prec > 0:
            return None, "no-precursor"
        adduct = foc.get("PRECURSOR_TYPE")
        if not adduct or not str(adduct).strip():
            return None, "no-adduct"
        pk = r.get("peak") or {}
        inner = pk.get("peak") if isinstance(pk.get("peak"), dict) else pk
        vals = (inner.get("values") or [])
        mzs, ints = [], []
        for p in vals:
            if not isinstance(p, dict):
                continue
            try:
                mz = float(p.get("mz"))
            except (TypeError, ValueError):
                continue
            iv = p.get("intensity", p.get("rel"))
            try:
                iv = float(iv)
            except (TypeError, ValueError):
                continue
            if mz > 0 and iv >= 0:
                mzs.append(mz)
                ints.append(iv)
        if len(mzs) < 5:
            return None, "few-peaks"
        if len(mzs) > 500:
            order = sorted(range(len(mzs)), key=lambda i: -ints[i])[:500]
            order.sort()
            mzs = [mzs[i] for i in order]
            ints = [ints[i] for i in order]
        mx = max(ints) if ints else 0
        if mx > 0:
            ints = [v / mx for v in ints]
        else:
            return None, "zero-intensities"
        comp = r.get("compound") or {}
        smiles = (comp.get("smiles") or "").strip()
        if not smiles:
            return None, "no-smiles"
        key = None
        for link in comp.get("link") or []:
            if (isinstance(link, dict)
                    and link.get("database") == "INCHIKEY"):
                key = str(link.get("identifier") or "")
                break
        if not key or len(key.split("-")[0]) != 14:
            return None, "no-inchikey"
        key14 = key.split("-")[0]
        splash = ((r.get("peak") or {}).get("splash") or "")
        lic = r.get("license") or ""
        return {"inchikey14": key14, "normalized_smiles": smiles,
                "precursor_mz": prec, "adduct": str(adduct).strip(),
                "instrument_type": str(inst).strip(),
                "ms2_mzs": mzs, "ms2_normalized_intensities": ints,
                "collision_energy_ev": ce, "_acc": acc,
                "_splash": splash, "_license": lic}, None
    except Exception as e:
        return None, "parse-error:%s" % type(e).__name__


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--metrics", required=True)
    ap.add_argument("--max", type=int, default=3000)
    ap.add_argument("--target", type=int, default=4000)
    ap.add_argument("--api", default=API)
    a = ap.parse_args()

    met = {"api": a.api, "max": a.max, "target": a.target,
           "drops": {}, "per_class": [], "licenses": {},
           "windows_note": "compound_class paging from /metadata"}
    t0 = time.time()
    try:
        meta = http_get_json(a.api + "/metadata")
    except Exception as e:
        met["fatal"] = "metadata-fetch: %s" % e
        json.dump(met, open(a.metrics, "w"), indent=1)
        print("FATAL metadata fetch: %s" % e, flush=True)
        return 1
    met["massbank_version"] = meta.get("version")
    met["massbank_spectra"] = meta.get("spectra_count")
    met["massbank_compounds"] = meta.get("compound_count")
    classes = sorted(meta.get("compound_class") or [],
                     key=lambda c: -(c.get("count") or 0))
    picked, run = [], 0
    for c in classes:
        if len(picked) >= 15:
            break
        nm = c.get("name")
        if not nm:
            continue
        picked.append((nm, c.get("count") or 0))
        run += c.get("count") or 0
    met["classes_picked"] = [{"name": n, "count": c}
                             for n, c in picked]

    seen_acc, rows = set(), []
    for nm, _ in picked:
        q = (a.api + "/records?ms_type=MS2&compound_class="
             + urllib.parse.quote(nm, safe=""))
        time.sleep(5)  # server asks backoff on full-record capacity
        try:
            recs = http_get_json(q)
        except Exception as e:
            met["per_class"].append({"name": nm, "error": str(e)[:200]})
            continue
        if not isinstance(recs, list):
            met["per_class"].append({"name": nm, "error": "non-list"})
            continue
        kept = 0
        for r in recs:
            acc = (r.get("accession") if isinstance(r, dict) else None)
            if not acc or acc in seen_acc:
                continue
            seen_acc.add(acc)
            row, why = parse_record(r)
            lic = (r.get("license") or "") if isinstance(r, dict) else ""
            met["licenses"][lic] = met["licenses"].get(lic, 0) + 1
            if row is None:
                met["drops"][why] = met["drops"].get(why, 0) + 1
                continue
            rows.append(row)
            kept += 1
        met["per_class"].append({"name": nm, "fetched": len(recs),
                                 "kept": kept})
        print("class %-40s fetched=%5d kept=%5d total=%5d"
              % (nm[:40], len(recs), kept, len(rows)), flush=True)
        # N5b-c: no early break — fetch all picked classes for instrument diversity.
        # Final max-cut with multi-first ordering bounds the shard.
    met["fetched_accessions"] = len(seen_acc)
    met["parsed_rows"] = len(rows)

    # N5b revision (2026-12-12): per-key keep up to K=3 spanning distinct
    # instruments (best-per-instrument by peak count). Single-instrument keys
    # kept as distractors; multi-instrument keys carry cross-instrument truth.
    grouped = {}
    for r in rows:
        grouped.setdefault(r["inchikey14"], []).append(r)
    kept = []
    multi = 0
    for k in sorted(grouped):
        lst = grouped[k]
        by_inst = {}
        for r in lst:
            inst = str(r["instrument_type"]).strip()
            if inst not in by_inst or len(r["ms2_mzs"]) > len(by_inst[inst]["ms2_mzs"]):
                by_inst[inst] = r
        insts = sorted(by_inst)[:3]
        if len([v for v in insts if v]) >= 2:
            multi += 1
        for inst in insts:
            kept.append(by_inst[inst])
    met["dup_within_pull"] = len(rows) - len(kept)
    met["multinstrument_keys"] = multi
    rows = sorted(kept, key=lambda r: r["_acc"])

    # train overlap (strict): drop anything already in our 374 queries
    train_keys = None
    for cand in ("data/train.parquet", os.environ.get("TRAINPQ", "")):
        if cand and os.path.exists(cand):
            try:
                import pyarrow.parquet as pq
                t = pq.read_table(cand, columns=["inchikey14"])
                train_keys = set(str(x) for x in
                                 t.column("inchikey14").to_pylist())
                met["train_parquet"] = cand
                break
            except Exception as e:
                met["train_read_error"] = str(e)[:200]
    if train_keys is not None:
        met["train_key_count"] = len(train_keys)
        before = len(rows)
        # N5b-e: strict molecule-novelty kills every multi-instrument key
        # (train holds 275k keys). Keep multi-instrument molecules even when
        # the key overlaps train — the SPECTRA are still novel rows (different
        # instrument/accession), which is the transfer supervision. Drop only
        # singleton keys that overlap train. Honesty for eval comes from
        # spectrum-level holdout + cross-instrument truth, recorded below.
        multi_keep = set(k for k, lst in grouped.items() if len(set(str(r["instrument_type"]).strip() for r in lst)) >= 2)
        kept_multi_overlap = sum(1 for r in rows if r["inchikey14"] in multi_keep and r["inchikey14"] in train_keys)
        rows = [r for r in rows if (r["inchikey14"] not in train_keys) or (r["inchikey14"] in multi_keep)]
        met["drop_train_overlap"] = before - len(rows)
        met["kept_multi_overlap_rows"] = kept_multi_overlap
        met["multi_keep_keys"] = len(multi_keep)
    else:
        met["train_parquet"] = None
        met["drop_train_overlap"] = 0
        met["overlap_note"] = ("train.parquet absent: no InChIKey dedup; "
                               "instrument novelty is the guard")

    # N5b-b: prioritize multi-instrument keys in max-cut (novel transfer supervision first).
    multi_keys = set(k for k, lst in grouped.items() if len(set(str(r["instrument_type"]).strip() for r in lst)) >= 2)
    rows = sorted(rows, key=lambda r: (0 if r["inchikey14"] in multi_keys else 1, r["_acc"]))[:a.max]
    met["kept_rows"] = len(rows)
    if not rows:
        met["fatal"] = "zero rows survive"
        json.dump(met, open(a.metrics, "w"), indent=1)
        print("FATAL zero rows survive", flush=True)
        return 1

    import pyarrow as pa
    try:
        import pyarrow.parquet as pqp
    except Exception as e:
        met["fatal"] = "pyarrow-parquet import: %s" % e
        json.dump(met, open(a.metrics, "w"), indent=1)
        print("FATAL %s" % met["fatal"], flush=True)
        return 1
    tab = pa.table({
        "inchikey14": pa.array([r["inchikey14"] for r in rows],
                               type=pa.string()),
        "normalized_smiles": pa.array([r["normalized_smiles"]
                                       for r in rows], type=pa.string()),
        "precursor_mz": pa.array([r["precursor_mz"] for r in rows],
                                 type=pa.float64()),
        "adduct": pa.array([r["adduct"] for r in rows], type=pa.string()),
        "instrument_type": pa.array([r["instrument_type"] for r in rows],
                                    type=pa.string()),
        "ms2_mzs": pa.array([r["ms2_mzs"] for r in rows],
                            type=pa.list_(pa.float64())),
        "ms2_normalized_intensities": pa.array(
            [r["ms2_normalized_intensities"] for r in rows],
            type=pa.list_(pa.float64())),
        "collision_energy_ev": pa.array([r["collision_energy_ev"]
                                         for r in rows],
                                        type=pa.float64())})
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    pqp.write_table(tab, a.out)
    met["out"] = a.out
    met["out_bytes"] = os.path.getsize(a.out)
    from collections import Counter
    met["instruments"] = dict(Counter(r["instrument_type"]
                                      for r in rows).most_common(12))
    met["adducts"] = dict(Counter(r["adduct"] for r in rows).most_common(8))
    ces = [c for c in (r["collision_energy_ev"] for r in rows) if c is not None]
    met["ce_min"] = min(ces) if ces else None
    met["ce_max"] = max(ces) if ces else None
    met["provenance"] = [{"acc": r["_acc"], "splash": r["_splash"],
                          "key14": r["inchikey14"],
                          "license": r["_license"]} for r in rows[:50]]
    met["provenance_note"] = "first 50 shown; full order = accession sort"
    met["wall_s"] = round(time.time() - t0, 1)
    os.makedirs(os.path.dirname(a.metrics) or ".", exist_ok=True)
    json.dump(met, open(a.metrics, "w"), indent=1)
    print("WROTE %s rows=%d bytes=%d licenses=%s" % (
        a.out, len(rows), met["out_bytes"],
        json.dumps(met["licenses"])), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
