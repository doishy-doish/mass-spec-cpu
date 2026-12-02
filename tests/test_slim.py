"""test_slim -- lossless gate for the slim store (synthetic, no data, fast).

Bit-exactness is asserted on float BITS (view int64), not values, so even
1-ulp drift fails. Manifest sha256 is verified, and tampering is detected.
"""
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))

import numpy as np
import pyarrow as pa
import zstandard as zstd

import build_slim as B


def bits(x):
    return np.ascontiguousarray(x, dtype=np.float64).view(np.int64)


def _bits_fd(got, exp, name="bits", n=3):
    # Breakage-prone: decode drift. Reports len + first differing index +
    # hex of both words (GATE 0d: never dump the whole array).
    try:
        if len(got) != len(exp):
            return "%s len got=%d exp=%d" % (name, len(got), len(exp))
        d = []
        for i, (g, e) in enumerate(zip(got.tolist(), exp.tolist())):
            if g != e:
                d.append((i, "%016x" % (int(g) & 0xFFFFFFFFFFFFFFFF),
                          "%016x" % (int(e) & 0xFFFFFFFFFFFFFFFF)))
                if len(d) >= n:
                    break
        return "%s ndiff>=%d first=%s" % (name, len(d), d) if d else "%s equal" % name
    except Exception as ex:
        return "%s dbg-unavailable %r" % (name, ex)


def synth_table():
    # tricky floats: 0.1+0.2-style, subnormals-adjacent, big/small, dup keys
    return pa.table({
        "inchikey14": ["K1", "K2", "K1", "K3"],
        "normalized_smiles": ["CCO", "CCC", "CCO-DUP", "c1ccccc1"],
        "precursor_mz": [100.0001, 200.5, 100.0001, 1e-10],
        "adduct": ["[M+H]+", "[M+Na]+", "[M+H]+", "[M-H]-"],
        "instrument_type": ["timsTOF", "Orbitrap", "timsTOF", "timsTOF"],
        "ms2_mzs": [[0.1 + 0.2, 500.25, 1e300], [1.5], [], [5e-320, 999.999]],
        "ms2_normalized_intensities": [[1.0, 0.5, 0.25], [1.0], [], [0.3, 1.0]],
    })


def test_delta_codec_bit_exact():
    rng = np.random.default_rng(7)
    for x in [np.array([0.1 + 0.2, 500.25, 1e300, 5e-320, 999.999]),
              np.sort(rng.random(1000) * 2000 + 50),
              np.array([150.0])]:
        rt = B.dec_deltas_f64(B.enc_deltas_f64(x), x.shape[0])
        assert (bits(rt) == bits(x)).all(), \
            "delta bit drift n=%d head=%s " % (len(x), x[:3]) + _bits_fd(bits(rt), bits(x))


def test_build_arrays_first_occurrence():
    d = B.build_arrays(synth_table())
    assert d["keys"] == ["K1", "K2", "K3"], "keys first-occurrence: %r" % (d["keys"],)
    assert d["smiles"] == {"K1": "CCO", "K2": "CCC", "K3": "c1ccccc1"}, \
        "smiles first-occurrence: %r" % (d["smiles"],)
    assert d["key_idx"].tolist() == [0, 1, 0, 2], \
        "key_idx: %r" % (d["key_idx"].tolist(),)
    assert d["prec"].tolist() == [100.0001, 200.5, 100.0001, 1e-10], \
        "prec: %r" % (d["prec"].tolist(),)
    assert d["mz_off"].tolist() == [0, 3, 4, 4, 6], \
        "mz_off: %r" % (d["mz_off"].tolist(),)


def test_slim_round_trip_exact(tmp_path):
    d = B.build_arrays(synth_table())
    neutrals = np.array([90.0, 180.0, 50.0])
    man = B.write_slim(d, neutrals, str(tmp_path))
    # manifest sha256 verifies every file
    for name, digest in man["files"].items():
        b = open(os.path.join(str(tmp_path), name), "rb").read()
        assert hashlib.sha256(b).hexdigest() == digest, \
            "sha mismatch %s bytes=%d" % (name, len(b))
    # arrays reload bit-exact
    rt_prec = B.dec_raw(open(os.path.join(str(tmp_path), "prec.f64.zst"), "rb").read(),
                        np.float64)
    assert (bits(rt_prec) == bits(d["prec"])).all(), \
        "prec reload drift " + _bits_fd(bits(rt_prec), bits(d["prec"]), "prec")
    nmz = int(d["mz_all"].shape[0])
    rt_mz = B.dec_deltas_f64(open(os.path.join(str(tmp_path), "mz_data.zst"), "rb").read(), nmz)
    assert (bits(rt_mz) == bits(d["mz_all"])).all(), \
        "mz reload drift nmz=%d " % nmz + _bits_fd(bits(rt_mz), bits(d["mz_all"]), "mz")
    rt_int = B.dec_raw(open(os.path.join(str(tmp_path), "int_data.zst"), "rb").read(), np.float64)
    assert (bits(rt_int) == bits(d["int_all"])).all(), \
        "int reload drift " + _bits_fd(bits(rt_int), bits(d["int_all"]), "int")
    assert json.load(open(os.path.join(str(tmp_path), "keys.json"))) == ["K1", "K2", "K3"]
    # tamper detection: flip a byte, hash must mismatch
    p = os.path.join(str(tmp_path), "prec.f64.zst")
    b = bytearray(open(p, "rb").read())
    b[10] ^= 1
    assert hashlib.sha256(bytes(b)).hexdigest() != man["files"]["prec.f64.zst"], \
        "tamper NOT detected (sha still matches after byte flip)"
    # zstandard is genuinely compressing (not a pass-through) -- on a real-size
    # array; tiny synthetic arrays are smaller raw than the frame overhead.
    big = np.sort(np.random.default_rng(7).random(2000) * 2000 + 50)
    assert len(B.enc_deltas_f64(big)) < len(big.tobytes()), \
        "codec not compressing: enc=%d raw=%d" % (len(B.enc_deltas_f64(big)), len(big.tobytes()))


def synth_table_ce():
    return pa.table({
        "inchikey14": ["K1", "K2", "K1", "K3"],
        "normalized_smiles": ["CCO", "CCC", "CCO-DUP", "c1ccccc1"],
        "precursor_mz": [100.0001, 200.5, 100.0001, 1e-10],
        "adduct": ["[M+H]+", "[M+Na]+", "[M+H]+", "[M-H]-"],
        "instrument_type": ["timsTOF", "Orbitrap", "timsTOF", "timsTOF"],
        "ms2_mzs": [[0.1 + 0.2, 500.25, 1e300], [1.5], [], [5e-320, 999.999]],
        "ms2_normalized_intensities": [[1.0, 0.5, 0.25], [1.0], [], [0.3, 1.0]],
        # list-typed like the real column: singletons, merged ramps, nulls
        "collision_energy_ev": [[20], [20, 40, 60], [40.0], None],
    })


def test_build_arrays_ce_keymeta():
    d = B.build_arrays(synth_table_ce())
    # 20 -> 20, merged ramp -> NaN, scalar float ok, None -> NaN
    assert d["ce"][0] == 20.0, "ce[0]=%r want 20.0" % (d["ce"][0],)
    assert d["ce"][1] != d["ce"][1], "ce[1]=%r want NaN (merged ramp)" % (d["ce"][1],)
    assert d["ce"][2] == 40.0, "ce[2]=%r want 40.0" % (d["ce"][2],)
    assert d["ce"][3] != d["ce"][3], "ce[3]=%r want NaN (null)" % (d["ce"][3],)
    # per-key first-occurrence instrument + first row
    # (instruments sorted: Orbitrap=0, timsTOF=1)
    assert d["instruments"] == ["Orbitrap", "timsTOF"], "instruments %r" % (d["instruments"],)
    assert d["key_inst"].tolist() == [1, 0, 1], "key_inst %r" % (d["key_inst"].tolist(),)
    assert d["key_first"].tolist() == [0, 1, 3], "key_first %r" % (d["key_first"].tolist(),)


def test_ce_matches_run():
    sys.path.insert(0, "src")
    from mscpu import run as R
    for v in [20, 40.0, "60", [40], [20, 40, 60], None, float("nan"),
              "-60", [None], []]:
        want = R._ce_single(v)
        got = B.ce_single(v)
        if want is None:
            assert got is None, "ce_single(%r): got=%r want=None" % (v, got)
        else:
            assert got == want, "ce_single(%r): got=%r want=%r" % (v, got, want)


def test_slim_loader_round_trip(tmp_path):
    sys.path.insert(0, "src")
    from mscpu import slim as SL
    d = B.build_arrays(synth_table_ce())
    neutrals = np.array([90.0, float("nan"), 50.0])
    B.write_slim(d, neutrals, str(tmp_path))
    S = SL.load_slim(str(tmp_path))
    assert S["n"] == 4 and len(S["keys"]) == 3, \
        "loader shape n=%r keys=%r" % (S.get("n"), S.get("keys"))
    assert (bits(S["prec"]) == bits(d["prec"])).all(), \
        "loader prec drift " + _bits_fd(bits(S["prec"]), bits(d["prec"]), "prec")
    assert (bits(S["mz_all"]) == bits(d["mz_all"])).all(), \
        "loader mz drift " + _bits_fd(bits(S["mz_all"]), bits(d["mz_all"]), "mz")
    assert (bits(S["int_all"]) == bits(d["int_all"])).all(), \
        "loader int drift " + _bits_fd(bits(S["int_all"]), bits(d["int_all"]), "int")
    assert (bits(S["ce"]) == bits(d["ce"])).all(), \
        "loader ce drift ce=%r" % (S["ce"].tolist(),)
    assert list(S["key_idx"]) == d["key_idx"].tolist(), \
        "loader key_idx " + _bits_fd(np.array(list(S["key_idx"])), np.array(d["key_idx"].tolist()), "kidx")
    assert list(S["key_inst"]) == d["key_inst"].tolist(), "loader key_inst %r" % (list(S["key_inst"]),)
    assert list(S["key_first"]) == d["key_first"].tolist(), "loader key_first %r" % (list(S["key_first"]),)
    assert S["neutrals"] == {"K1": 90.0, "K2": None, "K3": 50.0}, "neutrals %r" % (S["neutrals"],)
    # row slices bit-exact vs builder arrays
    off = d["mz_off"]
    for i in range(4):
        mzs, ints = SL.row_spec(S, i)
        assert (bits(mzs) == bits(d["mz_all"][off[i]:off[i + 1]])).all(), \
            "row %d mzs drift " % i + _bits_fd(bits(mzs), bits(d["mz_all"][off[i]:off[i + 1]]), "row%d.mz" % i)
        assert (bits(ints) == bits(d["int_all"][off[i]:off[i + 1]])).all(), \
            "row %d ints drift " % i + _bits_fd(bits(ints), bits(d["int_all"][off[i]:off[i + 1]]), "row%d.int" % i)
    assert SL.row_ce(S, 0) == 20.0, "row_ce 0 = %r" % (SL.row_ce(S, 0),)
    assert SL.row_ce(S, 1) is None, "row_ce 1 = %r want None" % (SL.row_ce(S, 1),)
    # as_table adapter: same row order, shared-ref strings, spectra via S
    T = SL.as_table(S)
    assert list(T["key14"]) == ["K1", "K2", "K1", "K3"], "as_table key14 %r" % (list(T["key14"]),)
    assert list(T["adduct"]) == ["[M+H]+", "[M+Na]+", "[M+H]+", "[M-H]-"], \
        "as_table adduct %r" % (list(T["adduct"]),)
    assert T["mzs"] is None and T["ints"] is None and T["ce"] is None, \
        "as_table must be spectra-free (via S): mzs=%r ints=%r ce=%r" % (T["mzs"], T["ints"], T["ce"])
    assert T["_S"] is S, "as_table _S must be the store itself"


def test_slim_loader_rejects_bad_codec(tmp_path):
    sys.path.insert(0, "src")
    from mscpu import slim as SL
    d = B.build_arrays(synth_table_ce())
    B.write_slim(d, np.array([1.0, 2.0, 3.0]), str(tmp_path))
    man_path = os.path.join(str(tmp_path), "manifest.json")
    man = json.load(open(man_path))
    man["codec"] = "bogus"
    json.dump(man, open(man_path, "w"))
    try:
        SL.load_slim(str(tmp_path))
    except ValueError as ex:
        assert "codec" in str(ex).lower(), "bad-codec error must name codec: %r" % (ex,)
    else:
        raise AssertionError("bad codec must fail loud (codec=bogus loaded silently)")
