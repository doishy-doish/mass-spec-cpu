"""test_pack_kernel — the bundle assembly is itself gated (hermetic).

Builds a tiny slim store with the Python oracle, packs it with a fake
binary + dummy wheel, and checks: zip exists, MANIFEST shas verify,
layout exact (binvec/slim/py/mscpu/MANIFEST.json), weights-absent warns
but passes. No network, no data, no engine — runner-only gate like the
other builder tests.
"""
import json
import os
import sys
import zipfile

import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("PYODIDE") == "1",
    reason="needs local files (runner-only gate)",
)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
sys.path.insert(0, "src")

import numpy as np


def _synth_ce_table():
    import pyarrow as pa

    return pa.table({
        "inchikey14": ["K1", "K2", "K1", "K3"],
        "normalized_smiles": ["CCO", "CCC", "CCO-DUP", "c1ccccc1"],
        "precursor_mz": [100.0001, 200.5, 100.0001, 1e-10],
        "adduct": ["[M+H]+", "[M+Na]+", "[M+H]+", "[M-H]-"],
        "instrument_type": ["timsTOF", "Orbitrap", "timsTOF", "timsTOF"],
        "ms2_mzs": [[0.1 + 0.2, 500.25, 1e300], [1.5], [], [5e-320, 999.999]],
        "ms2_normalized_intensities": [[1.0, 0.5, 0.25], [1.0], [], [0.3, 1.0]],
        "collision_energy_ev": [[20], [20, 40, 60], [40.0], None],
    })


def test_pack_kernel_round_trip(tmp_path):
    import build_slim as B
    from mscpu import slim as SL
    import pack_kernel as PK

    d = B.build_arrays(_synth_ce_table())
    neutrals = np.array([90.0, float("nan"), 50.0])
    store = os.path.join(str(tmp_path), "slim")
    B.write_slim(d, neutrals, store)
    S = SL.load_slim(store)
    assert S["n"] == 4, "pack source store n=%r" % (S.get("n"),)

    fake_bin = os.path.join(str(tmp_path), "binvec")
    with open(fake_bin, "wb") as f:
        f.write(b"\x7fELFfake")
    os.chmod(fake_bin, 0o755)

    out = os.path.join(str(tmp_path), "kernel-bundle.zip")
    argv = ["pack_kernel.py", "--bin", fake_bin, "--slim", store,
            "--py", "src/mscpu",
            "--weights", os.path.join(str(tmp_path), "nope.bin"),
            "--out", out, "--git-sha", "testsha"]
    old = sys.argv
    sys.argv = argv
    try:
        PK.main()
    finally:
        sys.argv = old

    assert os.path.isfile(out), "bundle zip missing: %s" % out
    z = zipfile.ZipFile(out)
    names = set(z.namelist())
    for want in ["kernel-bundle/binvec", "kernel-bundle/slim/manifest.json",
                 "kernel-bundle/MANIFEST.json", "kernel-bundle/py/kernel_bootstrap.py",
                 "kernel-bundle/py/mscpu/run.py", "kernel-bundle/py/mscpu/predict.py",
                 "kernel-bundle/py/mscpu/slim.py"]:
        assert want in names, "bundle layout missing %s (have %d files)" % (want, len(names))
    man = json.loads(z.read("kernel-bundle/MANIFEST.json"))
    assert man["git_sha"] == "testsha", "git_sha=%r" % (man.get("git_sha"),)
    assert man["rows"] == 4 and man["keys"] == 3, \
        "manifest rows=%r keys=%r" % (man.get("rows"), man.get("keys"))
    assert man["weights"] == {"nope.bin": False}, "weights=%r" % (man.get("weights"),)
    import hashlib
    for rel, e in man["files"].items():
        data = z.read("kernel-bundle/" + rel)
        assert hashlib.sha256(data).hexdigest() == e["sha256"], \
            "bundle sha mismatch %s bytes=%d" % (rel, len(data))
        assert len(data) == e["bytes"], "bundle size mismatch %s" % rel
