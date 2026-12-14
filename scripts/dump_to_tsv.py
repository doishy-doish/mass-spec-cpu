"""dump_to_tsv.py -- stdlib-only shim: dump pairs JSON -> qi-sorted TSV for c-evohead.
No numpy/lightgbm/pyarrow. Reads results/*dump*.json (decrypted), writes TSV:
  qi y f0 f1 ... fD-1   (D = shared channels across all records, sorted)
Drops records missing any channel; drops all-negative queries here (counted).
Usage: python scripts/dump_to_tsv.py --glob 'scratch/pairs/*.json' --out /tmp/pairs.tsv
"""
import argparse
import glob as _glob
import json
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    files = sorted(_glob.glob(a.glob))
    recs = []
    for fp in files:
        try:
            doc = json.load(open(fp))
        except Exception as e:
            print("skip %s: %s" % (fp, e), flush=True)
            continue
        if isinstance(doc, dict) and doc.get("enc"):
            print("skip %s: still encrypted" % fp, flush=True)
            continue
        for rec in (doc.get("pairs") or []):
            if rec and rec.get("s"):
                recs.append(rec)
    if not recs:
        print("no pairs found", flush=True)
        return 1
    # shared channels: intersection, sorted for determinism.
    # M279 fix: drop query-level scalars (qbpeak/qion/qinst*/qadslot/qpeak/qloss...).
    # They are constant per query, so strict-greater rank is vacuously 1 (MRR 1.0)
    # and they inflate mrr_base to 1.0, making the lift gate impossible. Scored
    # channels never start with 'q'; anything starting with 'q' is query-level.
    chans = sorted(set(recs[0]["s"]))
    for rec in recs[1:]:
        chans = [c for c in chans if c in rec["s"]]
    chans = sorted([c for c in chans if not c.startswith("q")])
    if not chans:
        print("no scored channels after q-exclusion", flush=True)
        return 1
    n0 = len(recs)
    recs = [r for r in recs if any(r["y"])]
    print("files=%d queries=%d kept=%d dropped_allneg=%d D=%d" % (
        len(files), n0, len(recs), n0 - len(recs), len(chans)), flush=True)
    recs.sort(key=lambda r: int(r["qi"]))
    with open(a.out, "w") as f:
        for rec in recs:
            n = len(rec["keys"])
            for j in range(n):
                f.write("%d %d" % (int(rec["qi"]), int(rec["y"][j])))
                for c in chans:
                    f.write(" %r" % float(rec["s"][c][j]))
                f.write("\n")
    print("wrote %s channels=%s" % (a.out, ",".join(chans)), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
