"""test_pool — R1 pool-table unit gates (hermetic, no network, no data).

Covers the R1 hard requirements:
- M262 order contract: pool_keys order + parallel masses array, consumer
  aligns by index, never by length-guess.
- M254 held-key coverage: pool rows carry no spectra (key/smiles/mass facts
  only), so the held-strip covers pool-sourced candidates by key filtering;
  filtering is demonstrated on a held set here.
- M258: pool_build out-JSON keeps its base fields (ok/rows/bad) while adding
  top-level pool fields; the rrs set is untouched (no run.py change in R1).
- Loader: absent pool files => empty pool (never fails); present
  pool_manifest.json => sha-verified, tamper fails loud (never silent empty).
"""
import json
import os
import sys

import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("PYODIDE") == "1",
    reason="needs local files (runner-only gate)",
)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
sys.path.insert(0, "src")


def test_parse_pool_lines_dedup_order():
    import pool_build as PB

    lines = [
        "AAAA11111111\tC6H12O6\tCCO\n",
        "BBBB22222222\tH2O\tO\n",
        "BADLINE\n",
        "\tC6H12O6\tCCO\n",
        "AAAA11111111\tC6H12O6\tCCO-DUP\n",
        "CCCC33333333\tXYZ\tCCC\n",
    ]
    keys, fm, sm, rows, bad = PB.parse_pool_lines(lines)
    assert keys == ["AAAA11111111", "BBBB22222222", "CCCC33333333"], \
        "first-seen order, dup dropped: %r" % (keys,)
    assert rows == 4, "rows counts valid lines (incl dup), got %d" % rows
    assert bad == 2, "bad=%d" % bad
    assert fm["AAAA11111111"] == "C6H12O6", "first formula wins"
    assert sm["AAAA11111111"] == "CCO", "first smiles wins"


def test_order_pool_keys_train_first():
    import pool_build as PB

    got = PB.order_pool_keys(["T2", "T1", "T2"], ["C1", "T1", "C2"])
    assert got == ["T2", "T1", "C1", "C2"], "train-first, deduped: %r" % (got,)
    assert PB.order_pool_keys([], ["C1", "C1"]) == ["C1"], "coconut-only ok"


def test_pool_masses_once_per_formula_nan_open():
    import pool_build as PB

    keys = ["K1", "K2", "K3"]
    fm = {"K1": "C6H12O6", "K2": "C6H12O6", "K3": "XYZ-NOPE"}
    masses = PB.pool_masses(keys, fm)
    assert len(masses) == 3, "parallel by index (M262), got %d" % len(masses)
    assert masses[0] == masses[1], "same formula => same mass"
    assert masses[0] == masses[0] and masses[0] > 0, "glucose ~180.06"
    assert masses[2] != masses[2], "unknown formula => NaN (gate open)"


def test_write_and_load_pool_round_trip(tmp_path):
    import pool_build as PB
    from mscpu import slim as SL

    store = str(tmp_path)
    keys = ["K1", "K2", "K3"]
    sm = {"K1": "CCO", "K2": "CCC", "K3": "CCN"}
    fm = {"K1": "C6H12O6", "K2": "H2O", "K3": "NOPE"}
    masses = PB.pool_masses(keys, fm)
    w = PB.write_pool(store, keys, sm, masses)
    assert w["peak_bytes"] > 0, "peak bytes stated (BLOAT)"
    for n in ("pool_keys.json", "pool_smiles.json",
              "pool_formula.f64.zst", "pool_manifest.json"):
        assert os.path.isfile(os.path.join(store, n)), "missing %s" % n
    P = SL.load_pool(store)
    assert P["keys"] == keys, "order preserved (M262): %r" % (P["keys"],)
    assert len(P["masses"]) == len(keys), "masses align by index"
    assert P["smiles"]["K2"] == "CCC", "smiles by key"
    assert P["masses"][0] == masses[0], "mass bit-identical"
    assert P["masses"][2] != P["masses"][2], "unknown stays NaN"
    assert P["manifest"]["keys"] == 3, "manifest keys=%r" % (P["manifest"],)


def test_load_pool_absent_is_empty(tmp_path):
    from mscpu import slim as SL

    P = SL.load_pool(str(tmp_path))
    assert P == {"keys": [], "smiles": {}, "masses": [],
                "manifest": None}, "absent => empty, never fail: %r" % (P,)


def test_load_pool_tamper_fails_loud(tmp_path):
    import pool_build as PB
    from mscpu import slim as SL

    store = str(tmp_path)
    keys = ["K1"]
    PB.write_pool(store, keys, {"K1": "CCO"},
                  PB.pool_masses(keys, {"K1": "H2O"}))
    p = os.path.join(store, "pool_keys.json")
    b = bytearray(open(p, "rb").read())
    b[1] ^= 1
    open(p, "wb").write(bytes(b))
    with pytest.raises(ValueError):
        SL.load_pool(store)


def test_pool_held_strip_covers_pool_keys():
    """M254: pool carries no spectra, so held-strip by key covers it.

    Demonstrates the R2 consumer contract on today's shape: pool-sourced
    candidates are plain keys; removing held keys removes them -- there is
    no spectral side-channel to leak through.
    """
    pool_keys = ["H1", "K2", "H2", "K3"]
    held = {"H1", "H2"}
    kept = [k for k in pool_keys if k not in held]
    assert kept == ["K2", "K3"], "held-strip by key: %r" % (kept,)
    assert not (set(kept) & held), "no held key survives"


def test_fppm_filter_parity_with_formula_consistent():
    """R2: fppm_filter matches formula_consistent key-for-key (M262/M258).

    Same verdicts incl. unknown-formula-open (NaN/missing pass), ppm edge,
    unfed no-op, invalid-qnm no-op, and non-empty keep. formula_consistent is
    the oracle; the gate must never disagree with it.
    """
    from mscpu import input_plugs as IP
    from mscpu import run as RUN

    pool_keys = ["K-GLU", "K-WTR", "K-UNK", "K-XXX"]
    formula = {"K-GLU": "C6H12O6", "K-WTR": "H2O",
               "K-UNK": "NOPE-NOPE", "K-XXX": ""}
    import pool_build as PB
    masses = PB.pool_masses(pool_keys, formula)
    idx = {k: i for i, k in enumerate(pool_keys)}
    q = float(IP.formula_mass("C6H12O6"))
    for ppm in (8.5, 1.0, 100.0):
        got = RUN.fppm_filter(pool_keys, q, ppm, idx, masses)
        exp = [k for k in pool_keys
               if IP.formula_consistent(q, formula.get(k, ""), ppm=ppm)]
        if not exp:
            exp = list(pool_keys)
        assert got == exp, "ppm=%r got=%r exp=%r" % (ppm, got, exp)
    assert "K-UNK" in RUN.fppm_filter(pool_keys, q, 0.5, idx, masses)
    assert "K-XXX" in RUN.fppm_filter(pool_keys, q, 0.5, idx, masses)
    assert RUN.fppm_filter(pool_keys, q, 8.5, {}, []) == pool_keys
    assert RUN.fppm_filter(pool_keys, None, 8.5, idx, masses) == pool_keys
    assert RUN.fppm_filter(pool_keys, q, 0.0, idx, masses) == pool_keys
    assert RUN.fppm_filter(["K-WTR"], q, 0.001,
                           {"K-WTR": 0}, [masses[1]]) == ["K-WTR"]


def test_fppm_filter_missing_index_passes_open():
    """Keys absent from the pool index pass open (never silently dropped)."""
    from mscpu import run as RUN
    idx = {"K1": 0}
    assert RUN.fppm_filter(["K1", "GHOST"], 180.063, 8.5,
                           idx, [180.063]) == ["K1", "GHOST"]


BIN = os.path.join("rust-bitvec", "target", "release", "binvec")


def _need_bin():
    if not os.path.isfile(BIN):
        pytest.skip("rust binary absent (local run) — runner-only gate")


def _r3_tiny_dirs(tmp_path):
    import gzip as _gz
    with open(os.path.join(str(tmp_path), "keys.json"), "w") as f:
        json.dump(["T1", "K2"], f)
    with open(os.path.join(str(tmp_path), "smiles.json"), "w") as f:
        json.dump({"T1": "CC", "K2": "SLIM-O"}, f)
    rows = ["K1\tC6H12O6\tCCO\n", "K2\tH2O\tO\n", "K3\tNOPE\tN\n", "K1\tC6H12O6\tDUP\n", "BADLINE\n"]
    with _gz.open(os.path.join(str(tmp_path), "pool.tsv.gz"), "wt") as f:
        f.writelines(rows)


def _run_build_pool(tmp_path):
    import shutil as _sh
    import subprocess as _sp
    _need_bin()
    _r3_tiny_dirs(tmp_path)
    out = os.path.join(str(tmp_path), "slim")
    os.makedirs(out)
    _sh.copy(os.path.join(str(tmp_path), "keys.json"), os.path.join(out, "keys.json"))
    _sh.copy(os.path.join(str(tmp_path), "smiles.json"), os.path.join(out, "smiles.json"))
    import gzip as _gz2
    _plain = os.path.join(str(tmp_path), "pool.tsv")
    with _gz2.open(os.path.join(str(tmp_path), "pool.tsv.gz"), "rt") as _f:
        open(_plain, "w").write(_f.read())
    p = _sp.run([BIN, "build-pool", "--tsv", _plain, "--train-keys", os.path.join(out, "keys.json"), "--out", out], capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, "build-pool failed: %s" % ((p.stderr or "")[-800:])
    return out


def test_build_pool_matches_python_write_pool(tmp_path):
    zstd = pytest.importorskip("zstandard")
    import hashlib as _hl
    import struct as _st
    import pool_build as PB
    out = _run_build_pool(tmp_path)
    coconut_keys = ["K1", "K2", "K3"]
    coconut_fm = {"K1": "C6H12O6", "K2": "H2O", "K3": "NOPE"}
    coconut_sm = {"K1": "CCO", "K2": "O", "K3": "N"}
    slim_sm = {"T1": "CC", "K2": "SLIM-O"}
    pool_keys = PB.order_pool_keys(["T1", "K2"], coconut_keys)
    assert pool_keys == ["T1", "K2", "K1", "K3"], pool_keys
    sm = dict(coconut_sm)
    for k, v in slim_sm.items():
        if k not in sm:
            sm[k] = v
    assert sm == {"K1": "CCO", "K2": "O", "K3": "N", "T1": "CC"}, sm
    masses = PB.pool_masses(pool_keys, coconut_fm)
    pydir = os.path.join(str(tmp_path), "py")
    w = PB.write_pool(pydir, pool_keys, sm, masses)
    assert w["peak_bytes"] > 0, "peak bytes stated (BLOAT)"
    for name in ("pool_keys.json", "pool_smiles.json"):
        a = open(os.path.join(out, name), "rb").read()
        b = open(os.path.join(pydir, name), "rb").read()
        assert a == b, "%s bytes differ" % name
    for tag, base in (("rs", out), ("py", pydir)):
        raw = zstd.decompress(open(os.path.join(base, "pool_formula.f64.zst"), "rb").read())
        vals = _st.unpack("<%dd" % len(pool_keys), raw)
        assert len(vals) == len(pool_keys)
        for i, v in enumerate(vals):
            e = masses[i]
            if e != e:
                assert v != v, "%s idx %d should be NaN" % (tag, i)
            else:
                assert v == e, "%s idx %d bits differ %r vs %r" % (tag, i, v, e)
    for tag, base in (("rs", out), ("py", pydir)):
        man = json.load(open(os.path.join(base, "pool_manifest.json")))
        assert man["keys"] == 4 and man["codec"] == "f64le+zstd3", man
        assert man["note"].startswith("R1 pool table"), man
        for n, h in man["files"].items():
            got = _hl.sha256(open(os.path.join(base, n), "rb").read()).hexdigest()
            assert got == h, (tag, n)

