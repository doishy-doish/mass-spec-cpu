"""One-off: library key14 -> board-key14 exception map.

Board matching (Overview verbatim): both sides through RDKit tautomer
canonicalization (pinned 2026.03.3), reduced to InChIKey14, then compared.
Key-level local scoring misses tautomer merges (pessimistic, not exact).
This job canonicalizes every library key's first-occurrence SMILES once and
commits ONLY the exceptions (board-key != key14); absent => identity.
Sub-arm scoring maps fused keys through it: local MRR == board MRR.
"""
from __future__ import annotations

import argparse
import json


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--out", default="data/boardkey_exceptions.json")
    ap.add_argument("--metrics", default="results/boardkeymap.json")
    a = ap.parse_args()
    import pyarrow.parquet as pq
    T = pq.read_table(a.train, columns=["inchikey14", "normalized_smiles"]).to_pydict()
    seen: dict = {}
    for k, s in zip(T["inchikey14"], T["normalized_smiles"]):
        ks, ss = str(k), str(s)
        if ks not in seen and ss:
            seen[ks] = ss
    try:
        from rdkit import Chem
        from rdkit.Chem.MolStandardize import rdMolStandardize
        import rdkit as _rk
        rkver = str(getattr(_rk, "__version__", "?"))
        _te = rdMolStandardize.TautomerEnumerator()

        def board_key(smi: str):
            m = Chem.MolFromSmiles(smi)
            if m is None:
                return None
            try:
                c = _te.Canonicalize(m)
            except Exception:
                return None
            try:
                return Chem.MolToInchiKey(c)[:14]
            except Exception:
                return None
    except Exception as e:
        raise SystemExit("rdkit import failed: " + str(e)[:200])
    exc: dict = {}
    bad = 0
    for k, s in seen.items():
        try:
            b = board_key(s)
        except Exception:
            b = None
        if b is None:
            bad += 1
            continue
        if b != k:
            exc[k] = b
    with open(a.out, "w") as f:
        json.dump({"rdkit": rkver, "n_keys": len(seen),
                   "n_exceptions": len(exc), "n_unparseable": bad, "map": exc}, f)
    with open(a.metrics, "w") as f:
        json.dump({"rdkit": rkver, "n_keys": len(seen),
                   "n_exceptions": len(exc), "n_unparseable": bad}, f)
    print(json.dumps({"n_keys": len(seen), "n_exceptions": len(exc),
                      "n_unparseable": bad, "rdkit": rkver}), flush=True)


if __name__ == "__main__":
    main()
