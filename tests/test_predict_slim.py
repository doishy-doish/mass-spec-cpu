"""test_predict_slim -- the kernel train-side contract (predict.py slim branch).

The kernel never loads 3GB train.parquet: with --slim-dir, predict reads
the store (SL.load_slim + as_table) and must derive BIT-IDENTICAL selection
inputs to the parquet path. Each test below pins one derivation on the same
tiny table (pure functions, no engine, no data):
  ukeys SET == sorted-distinct (via R.slim_ukeys, E1-guard family)
  lib_by_key np.unique path == key_idx grouping path (run.py slim lines)
  key2smi from store == first-occurrence from rows
"""
import os
import sys

import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("PYODIDE") == "1",
    reason="needs local files (runner-only gate)",
)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
sys.path.insert(0, "src")

import numpy as np


def _tiny():
    import build_slim as B
    import pyarrow as pa
    table = pa.table({
        "inchikey14": ["K1", "K2", "K1", "K3"],
        "normalized_smiles": ["CCO", "CCC", "CCO-DUP", "c1ccccc1"],
        "precursor_mz": [100.0001, 200.5, 100.0001, 1e-10],
        "adduct": ["[M+H]+", "[M+Na]+", "[M+H]+", "[M-H]-"],
        "instrument_type": ["timsTOF", "Orbitrap", "timsTOF", "timsTOF"],
        "ms2_mzs": [[0.1 + 0.2, 500.25, 1e300], [1.5], [], [5e-320, 999.999]],
        "ms2_normalized_intensities": [[1.0, 0.5, 0.25], [1.0], [], [0.3, 1.0]],
        "collision_energy_ev": [[20], [20, 40, 60], [40.0], None],
    })
    d = B.build_arrays(table)
    return B, d


def test_ukeys_contract(tmp_path):
    B, d = _tiny()
    from mscpu import slim as SL
    from mscpu.run import slim_ukeys

    neutrals = np.array([90.0, float("nan"), 50.0])
    B.write_slim(d, neutrals, str(tmp_path))
    S = SL.load_slim(str(tmp_path))
    T = SL.as_table(S)

    want = sorted(set(str(k) for k in list(T["key14"])))
    got = slim_ukeys(S)
    assert got == want == ["K1", "K2", "K3"], \
        "ukeys contract: got=%r want=%r store_keys=%r" % (got, want, S["keys"])


def test_lib_by_key_paths_agree(tmp_path):
    B, d = _tiny()
    from mscpu import slim as SL

    neutrals = np.array([90.0, float("nan"), 50.0])
    B.write_slim(d, neutrals, str(tmp_path))
    S = SL.load_slim(str(tmp_path))
    T = SL.as_table(S)

    # parquet path: np.unique over per-row keys (predict.py lines 133-140)
    codes, inv = np.unique(T["key14"], return_inverse=True)
    lib_arr = np.arange(len(T["key14"]), dtype=np.int64)
    srt = np.argsort(inv[lib_arr], kind="stable")
    sk = inv[lib_arr][srt]
    bounds = np.flatnonzero(np.r_[True, sk[1:] != sk[:-1], True])
    by_unique = {}
    for b, e in zip(bounds[:-1], bounds[1:]):
        by_unique[str(codes[sk[b]])] = lib_arr[srt[b:e]].tolist()

    # slim path: int grouping over the store key_idx (run.py slim branch, nh)
    from mscpu import nh as NH
    _ki = S["key_idx"]
    _keys = S["keys"]
    _kilib = [int(_ki[int(i)]) for i in NH.asarray_i64(lib_arr.tolist())]
    srt2 = NH.argsort_stable(_kilib)
    sk2 = [_kilib[i] for i in srt2]
    bounds2 = NH.bounds_of_sorted(sk2)
    by_idx = {}
    for b, e in zip(bounds2[:-1], bounds2[1:]):
        by_idx[_keys[int(sk2[b])]] = [int(lib_arr[srt2[i]]) for i in range(b, e)]

    bad = [k for k in by_unique if by_idx.get(k) != by_unique[k]]
    assert by_idx == by_unique, \
        "lib paths disagree: badkeys=%r n_unique=%d n_idx=%d" % (bad[:3], len(by_unique), len(by_idx))


def test_key2smi_first_occurrence(tmp_path):
    B, d = _tiny()
    from mscpu import slim as SL

    neutrals = np.array([90.0, float("nan"), 50.0])
    B.write_slim(d, neutrals, str(tmp_path))
    S = SL.load_slim(str(tmp_path))

    # rows: K1->CCO, K2->CCC, K1->CCO-DUP (ignored), K3->c1ccccc1
    assert S["smiles"] == {"K1": "CCO", "K2": "CCC", "K3": "c1ccccc1"}, \
        "store smiles first-occurrence: %r" % (S["smiles"],)
    got = {str(k): str(v) for k, v in S["smiles"].items()}
    assert got == {"K1": "CCO", "K2": "CCC", "K3": "c1ccccc1"}, "smiles str map: %r" % (got,)
