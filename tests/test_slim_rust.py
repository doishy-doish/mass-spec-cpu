"""test_slim_rust — cross-language equivalence gate for the Rust slim port.

PROTOCOL (user order, test-then-swap): the Python builder + loader stay the
reference. This test builds a tiny store with the PYTHON builder, reads it
with BOTH loaders (Python slim.py and `binvec slimcheck`), and compares every
field: sha fingerprints over the same LE bytes, full per-row m/z + intensity
bits, CE values, key order. Bit-exactness is on float BITS, so 1-ulp drift
fails. Bad codec + tampered file must fail loud on BOTH sides.

SKIP, not red, when the Rust binary is absent (local/Pyodide runs): the gate
only binds on the runner, where cpu.yml builds both crates before pytest.
"""
import hashlib
import json
import os
import subprocess
import sys

import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("PYODIDE") == "1",
    reason="needs local files + rust binary (runner-only gate)",
)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
sys.path.insert(0, "src")

import numpy as np

BIN = os.path.join("rust-bitvec", "target", "release", "binvec")


def bits(x):
    return np.ascontiguousarray(x, dtype=np.float64).view(np.int64)


def synth_ce_table():
    import pyarrow as pa
    import build_slim as B  # noqa: F401 (import check only)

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


def need_bin():
    if not os.path.exists(BIN):
        pytest.skip("rust binary absent (local run) — runner-only gate")


def run_slimcheck(store, *extra):
    need_bin()
    p = subprocess.run(
        [BIN, "slimcheck", "--store", str(store), *extra],
        capture_output=True, text=True, timeout=120,
    )
    return p


def test_rust_loader_matches_python(tmp_path):
    import build_slim as B
    from mscpu import slim as SL

    d = B.build_arrays(synth_ce_table())
    neutrals = np.array([90.0, float("nan"), 50.0])
    B.write_slim(d, neutrals, str(tmp_path))
    S = SL.load_slim(str(tmp_path))

    p = run_slimcheck(tmp_path)
    assert p.returncode == 0, f"slimcheck failed: {(p.stderr or '')[-500:]}"
    r = json.loads(p.stdout)
    assert r["n"] == S["n"] == 4, "slimcheck n=%r S n=%r" % (r.get("n"), S.get("n"))
    assert r["keys"] == len(S["keys"]) == 3, "slimcheck keys=%r S=%r" % (
        r.get("keys"), S.get("keys"))
    assert r["codec"] == SL.CODEC == B.CODEC, "codec=%r SL=%r B=%r" % (
        r.get("codec"), SL.CODEC, B.CODEC)
    assert r["keys0"] == S["keys"][:5], "keys0=%r want=%r" % (r.get("keys0"), S["keys"][:5])

    def sha(a):
        return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

    # Same LE bytes both sides (runner is x86_64 LE; noted, not assumed blind:
    # tobytes() is native-order and the Rust side writes LE explicitly).
    assert r["sha"]["prec"] == sha(S["prec"]), "prec bytes differ"
    assert r["sha"]["mz"] == sha(S["mz_all"]), "mz bytes differ"
    assert r["sha"]["ints"] == sha(S["int_all"]), "ints bytes differ"
    assert r["sha"]["ce"] == sha(S["ce"]), "ce bytes differ: py=%r" % (S["ce"][:5].tolist(),)
    assert r["sha"]["key_idx"] == hashlib.sha256(
        np.ascontiguousarray(S["key_idx"], dtype=np.int32).tobytes()).hexdigest(), \
        "key_idx bytes differ"

    want_mz = bits(S["mz_all"][: len(r["row0_mzs_bits"])])
    assert r["row0_mzs_bits"] == want_mz.tolist(), "row0 mzs bits drift"
    assert r["row0_ints_bits"] == bits(
        S["int_all"][: len(r["row0_ints_bits"])]).tolist(), "row0 ints bits drift"
    assert r["ce0"] == SL.row_ce(S, 0) == 20.0, \
        "ce0 rust=%r py=%r" % (r.get("ce0"), SL.row_ce(S, 0))

    # Every row, full bits, both spectra arrays + CE.
    off = S["mz_off"]
    for i in range(S["n"]):
        q = run_slimcheck(tmp_path, "--row", str(i))
        assert q.returncode == 0, f"row {i}: {(q.stderr or '')[-300:]}"
        jr = json.loads(q.stdout)
        mzs, ints = SL.row_spec(S, i)
        assert jr["mzs_bits"] == bits(mzs).tolist(), f"row {i} mzs drift"
        assert jr["ints_bits"] == bits(ints).tolist(), f"row {i} ints drift"
        assert jr["ce"] == SL.row_ce(S, i), f"row {i} ce drift"


def test_rust_loader_rejects_bad_codec(tmp_path):
    import build_slim as B

    need_bin()
    d = B.build_arrays(synth_ce_table())
    B.write_slim(d, np.array([1.0, 2.0, 3.0]), str(tmp_path))
    man_path = os.path.join(str(tmp_path), "manifest.json")
    man = json.load(open(man_path))
    man["codec"] = "bogus"
    json.dump(man, open(man_path, "w"))
    p = run_slimcheck(tmp_path)
    assert p.returncode != 0, "bad codec must fail loud in Rust too"


def test_rust_loader_detects_tamper(tmp_path):
    import build_slim as B

    need_bin()
    d = B.build_arrays(synth_ce_table())
    B.write_slim(d, np.array([1.0, 2.0, 3.0]), str(tmp_path))
    p = os.path.join(str(tmp_path), "prec.f64.zst")
    b = bytearray(open(p, "rb").read())
    b[10] ^= 1
    open(p, "wb").write(bytes(b))
    p = run_slimcheck(tmp_path)
    assert p.returncode != 0, "tampered file must fail loud in Rust too"


def tiny_parquet_table():
    import pyarrow as pa

    return pa.table({
        "inchikey14": ["K1", "K2", "K1", "K3"],
        "normalized_smiles": ["CCO", "CCC", "CCO-DUP", "c1ccccc1"],
        "precursor_mz": [100.0001, 200.5, 100.0001, 300.25],
        "adduct": ["[M+H]+", "[M+Na]+", "[M+H]+", "[M+Unknown]+"],
        "instrument_type": ["timsTOF", "Orbitrap", "timsTOF", "timsTOF"],
        "ms2_mzs": [[0.1 + 0.2, 500.25, 1e300], [1.5], [], [5e-320, 999.999]],
        "ms2_normalized_intensities": [[1.0, 0.5, 0.25], [1.0], [], [0.3, 1.0]],
        "collision_energy_ev": [[20], [20, 40, 60], [40.0], None],
    })


def test_rust_builder_matches_python(tmp_path):
    """Builder equivalence: `binvec build-slim` == python build_arrays +
    write_slim — byte-for-byte on raw files, decode-equal on .zst (python
    zstandard vs rust zstd crate emit different frames for the same bytes;
    the lossless law is same bytes AFTER decode, not same frame).
    Manifest "source" is host-specific, excluded on both sides. The
    unknown-adduct row covers the None -> NaN neutrals path on both sides."""
    import pyarrow.parquet as pq
    import build_slim as B

    need_bin()
    table = tiny_parquet_table()
    pq_path = os.path.join(str(tmp_path), "tiny.parquet")
    pq.write_table(table, pq_path)

    rust_store = os.path.join(str(tmp_path), "rust_store")
    p = subprocess.run(
        [BIN, "build-slim", "--train", pq_path, "--out", rust_store],
        capture_output=True, text=True, timeout=300,
    )
    assert p.returncode == 0, f"build-slim failed: {(p.stderr or '')[-800:]}"
    assert "[hb]" in (p.stderr or ""), "heartbeat lines missing — silent build is the old bug"

    d = B.build_arrays(table)
    payload = {
        "ktable": d["keys"],
        "kidx": [int(x) for x in d["key_idx"]],
        "precs": [float(x) for x in d["prec"]],
        "adducts": d["adduct_str"],
        "queries": [],
    }
    q = subprocess.run(
        [BIN, "structs"], input=json.dumps(payload),
        capture_output=True, text=True, timeout=120,
    )
    assert q.returncode == 0, f"structs failed: {(q.stderr or '')[-300:]}"
    neutrals = json.loads(q.stdout)["neutrals"]
    narr = np.array([
        float(neutrals[k]) if neutrals[k] is not None else float("nan")
        for k in d["keys"]
    ])
    py_store = os.path.join(str(tmp_path), "py_store")
    B.write_slim(d, narr, py_store)

    import struct as _struct

    def _dump_debug(name, a_raw, b_raw, a_dec=None, b_dec=None):
        # Post-mortem bundle: tmp_path vanishes with the test, results/ does
        # not (gates uploads it on failure). Never raises — the debugger must
        # never mask the verdict.
        try:
            dbg = os.path.join("results", "parity-debug")
            os.makedirs(dbg, exist_ok=True)
            with open(os.path.join(dbg, name + ".py.raw"), "wb") as f:
                f.write(a_raw)
            with open(os.path.join(dbg, name + ".rust.raw"), "wb") as f:
                f.write(b_raw)
            with open(os.path.join(dbg, name + ".DECODED.txt"), "w") as f:
                f.write(f"raw py={len(a_raw)}B rust={len(b_raw)}B\n")
                f.write(f"magic py={a_raw[:4].hex()} rust={b_raw[:4].hex()}\n")
                if a_dec is not None:
                    na = len(a_dec) // 8
                    fa = _struct.unpack("<%dd" % na, a_dec[:na * 8]) if na else ()
                    f.write(f"decoded py={len(a_dec)}B [{na} f64]={list(fa)}\n")
                if b_dec is not None:
                    nb = len(b_dec) // 8
                    fb = _struct.unpack("<%dd" % nb, b_dec[:nb * 8]) if nb else ()
                    f.write(f"decoded rust={len(b_dec)}B [{nb} f64]={list(fb)} tail={b_dec[nb*8:].hex()}\n")
        except Exception as e:
            print(f"  [parity] debug-bundle skipped: {e}", flush=True)

    diffs = []
    for name in sorted(os.listdir(py_store)):
        if name == "manifest.json":
            continue
        a = open(os.path.join(py_store, name), "rb").read()
        b = open(os.path.join(rust_store, name), "rb").read()
        if name.endswith(".zst"):
            # Encoder frames differ (python zstandard vs rust zstd crate) —
            # compare AFTER decode; equality there is the lossless guarantee.
            # (Single-shot decompress needs an explicit max size when the
            # frame omits content size — the rust encoder does.)
            import zstandard as zstd
            print(f"  [parity] {name}: raw py={len(a)}B rust={len(b)}B", flush=True)
            print(f"  [parity] {name}: magic py={a[:4].hex()} rust={b[:4].hex()}", flush=True)
            ad = zstd.decompress(a, max_output_size=2 ** 26)
            bd = zstd.decompress(b, max_output_size=2 ** 26)
            print(f"  [parity] {name}: decoded py={len(ad)}B rust={len(bd)}B", flush=True)
            if ad != bd:
                import struct
                na, nb = len(ad) // 8, len(bd) // 8
                fa = struct.unpack("<%dd" % na, ad[:na * 8]) if na else ()
                fb = struct.unpack("<%dd" % nb, bd[:nb * 8]) if nb else ()
                print(f"  [parity] {name}: py[{na}]={list(fa)}", flush=True)
                print(f"  [parity] {name}: rust[{nb}]={list(fb)} tail={bd[nb*8:].hex()}", flush=True)
                _dump_debug(name, a, b, ad, bd)
                diffs.append(name)
        else:
            if a != b:
                print(f"  [parity] {name}: plain differs py={len(a)}B rust={len(b)}B", flush=True)
                _dump_debug(name, a, b)
                diffs.append(name)
    assert not diffs, f"parity files differ: {diffs} (evidence in results/parity-debug/ + gates artifact)"
    ma = json.load(open(os.path.join(py_store, "manifest.json")))
    mb = json.load(open(os.path.join(rust_store, "manifest.json")))
    # "source" (input mtime/bytes) is host-specific by nature and is only
    # stamped by build_slim.main(), not write_slim() — excluded on both sides.
    ma.pop("source", None)
    mb.pop("source", None)
    assert ma == mb, "manifest differs outside source"

    from mscpu import slim as SL

    S = SL.load_slim(rust_store)
    assert S["n"] == d["n"] and S["keys"] == d["keys"], \
        "rust-store load n=%r keys=%r want n=%r keys=%r" % (S.get("n"), S.get("keys"), d["n"], d["keys"])


def test_rust_builder_fails_loud_on_null_key_or_smiles(tmp_path):
    """Fail-loud contract pin (slim_preflight.py mirrors it): null key14 or
    null smiles must exit nonzero with a loud message — never a corrupt
    store. The Python builder would silently emit JSON nulls instead, which
    is exactly why the Rust side refuses."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    need_bin()
    for col, vals in (("inchikey14", [None, "K2"]),
                      ("normalized_smiles", ["CCO", None])):
        base = {
            "inchikey14": ["K1", "K2"],
            "normalized_smiles": ["CCO", "CCC"],
            "precursor_mz": [100.0, 200.0],
            "adduct": ["[M+H]+", "[M+H]+"],
            "instrument_type": ["timsTOF", "timsTOF"],
            "ms2_mzs": [[1.5], [2.5]],
            "ms2_normalized_intensities": [[1.0], [1.0]],
            "collision_energy_ev": [[20], [20]],
        }
        base[col] = vals
        table = pa.table(base)
        pq_path = os.path.join(str(tmp_path), f"null-{col}.parquet")
        pq.write_table(table, pq_path)
        p = subprocess.run(
            [BIN, "build-slim", "--train", pq_path,
             "--out", os.path.join(str(tmp_path), f"null-{col}.out")],
            capture_output=True, text=True, timeout=120,
        )
        assert p.returncode != 0, f"null {col} must fail loud"
        assert "null" in (p.stderr or "").lower(), f"null {col}: no loud message"


def test_slim_ukeys_matches_parquet_ukeys(tmp_path):
    """E1 canary RED pin: the slim path must select from the same key SET as
    the parquet path. Compares slim_ukeys(S) against build_structs_payload
    ukeys on the same tiny table (pure functions, no engine, no data)."""
    import build_slim as B
    from mscpu import slim as SL
    from mscpu.run import build_structs_payload, slim_ukeys

    d = B.build_arrays(synth_ce_table())
    neutrals = np.array([90.0, float("nan"), 50.0])
    B.write_slim(d, neutrals, str(tmp_path))
    S = SL.load_slim(str(tmp_path))

    T = {"key14": np.array([d["keys"][j] for j in d["key_idx"]]),
         "prec": d["prec"],
         "adduct": np.array(d["adduct_str"])}
    want, *_ = build_structs_payload(T, [0, 2])
    got = slim_ukeys(S)
    assert got == want == ["K1", "K2", "K3"], \
        "slim ukeys=%r parquet ukeys=%r" % (got, want)
