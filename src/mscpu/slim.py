"""slim.py â run-path loader for the preconverted slim store (no pyarrow).

Converted once by scripts/build_slim.py (train.parquet -> data/slim/ flat
zstd buffers, bit-exact m/z delta codec, sha256 manifest). Workers load the
store directly: flat numeric buffers + shared string refs, no per-row
pyarrow pylist conversion, no 5M tiny float64 arrays.

Not bit-duplicated with build_slim: the two delta/raw codecs below are the
same math (int64-bit deltas, exact cumsum), pinned by tests/test_slim.py on
both sides. manifest codec must match build_slim.CODEC; anything else fails
loud (rebuild the store, do not silently mix codecs).
"""

from __future__ import annotations

import hashlib
import json
import os

from . import nh

try:
    import zstandard as zstd
except ImportError:  # pragma: no cover
    zstd = None

CODEC = "f64bitdelta+zstd3+ce1"


def _read(name: str, store: str) -> bytes:
    with open(os.path.join(store, name), "rb") as f:
        return f.read()


def _verify(manifest: dict, store: str) -> None:
    files = manifest.get("files", {})
    for name, digest in files.items():
        b = _read(name, store)
        if hashlib.sha256(b).hexdigest() != digest:
            raise ValueError(
                "slim store corrupt/tampered: %s sha mismatch "
                "(delete %s and rebuild)" % (name, store))


def _dec_raw(b: bytes, code: str) -> list:
    raw = zstd.decompress(b)
    size = {"d": 8, "q": 8, "i": 4, "I": 4, "B": 1}[code]
    if len(raw) % size:
        raise ValueError("slim buffer len %d not a multiple of %d"
                         % (len(raw), size))
    return nh.frombuffer_le(raw, code)


def _dec_deltas_f64(b: bytes, n: int) -> list:
    d = nh.frombuffer_le(zstd.decompress(b), "q")
    if len(d) != n:
        raise ValueError("slim mz_data len %d != manifest mz_values %d"
                         % (len(d), n))
    return nh.cumsum_i64_to_f64(d)


def load_slim(store: str = "data/slim") -> dict:
    """Load the slim store -> S dict (row order == parquet order).

    S carries flat buffers only. Per-row strings are shared refs
    (keys/adducts/instruments tables indexed by int arrays) â no 2.5M
    duplicated Python strings, no per-row float lists.
    """
    if zstd is None:
        raise RuntimeError("slim loader needs zstandard (pip install zstandard)")
    with open(os.path.join(store, "manifest.json")) as f:
        manifest = json.load(f)
    if manifest.get("codec") != CODEC:
        raise ValueError(
            "slim codec %r != loader %r: rebuild the store "
            "(scripts/build_slim.py) â refusing to mix codecs"
            % (manifest.get("codec"), CODEC))
    _verify(manifest, store)

    keys = json.load(open(os.path.join(store, "keys.json")))
    smiles = json.load(open(os.path.join(store, "smiles.json")))
    adducts = json.load(open(os.path.join(store, "adducts.json")))
    instruments = json.load(open(os.path.join(store, "instruments.json")))
    n = int(manifest["rows"])
    if len(keys) != int(manifest["keys"]):
        raise ValueError("slim keys.json len != manifest keys")

    key_idx = _dec_raw(_read("key_idx.int32.zst", store), "i")
    prec = _dec_raw(_read("prec.f64.zst", store), "d")
    ad = _dec_raw(_read("adduct.u8.zst", store), "B")
    inst = _dec_raw(_read("inst.u8.zst", store), "B")
    mz_off = _dec_raw(_read("mz_off.int64.zst", store), "q")
    ce = _dec_raw(_read("ce.f64.zst", store), "d")
    key_inst = _dec_raw(_read("key_inst.int32.zst", store), "i")
    key_first = _dec_raw(_read("key_first.int32.zst", store), "i")
    neutrals_arr = _dec_raw(_read("neutrals.f64.zst", store), "d")
    mz_all = _dec_deltas_f64(_read("mz_data.zst", store),
                             int(manifest["mz_values"]))
    int_all = _dec_raw(_read("int_data.zst", store), "d")

    if not (len(key_idx) == len(prec) == len(ad) == len(inst)
            == len(ce) == n):
        raise ValueError("slim row-array len mismatch vs manifest rows")
    if len(mz_off) != n + 1:
        raise ValueError("slim mz_off len != rows+1")
    if not (len(key_inst) == len(key_first) == len(keys)):
        raise ValueError("slim per-key array len != keys")
    if len(neutrals_arr) != len(keys):
        raise ValueError("slim neutrals len != keys")

    neutrals = {}
    for ki, k in enumerate(keys):
        v = float(neutrals_arr[ki])
        neutrals[k] = None if v != v else v
    return {
        "n": n,
        "keys": keys,               # per-key, first-appearance order
        "smiles": smiles,           # per-key dict (first occurrence)
        "adducts": adducts,         # enum table
        "instruments": instruments,  # enum table
        "key_idx": key_idx,         # per row -> key position
        "key_inst": key_inst,       # per key -> instrument enum
        "key_first": key_first,     # per key -> first row index
        "prec": prec,               # per row f64
        "ad": ad,                   # per row -> adduct enum
        "inst": inst,               # per row -> instrument enum
        "ce": ce,                   # per row f64, NaN = unknown/merged
        "mz_off": mz_off,           # per row offsets into mz_all/int_all
        "mz_all": mz_all,           # concatenated float64 m/z (bit-exact)
        "int_all": int_all,         # concatenated float64 intensities
        "neutrals": neutrals,       # per key float|None (builder structs)
        "manifest": manifest,
    }


def row_spec(S: dict, i: int) -> tuple:
    """One row's (mzs view, ints view). Views, not copies â tolist at use."""
    s = int(S["mz_off"][int(i)])
    e = int(S["mz_off"][int(i) + 1])
    return (S["mz_all"][s:e], S["int_all"][s:e])


def row_ce(S: dict, i: int):
    """One row's CE in eV, or None when unknown/merged (NaN storage)."""
    v = float(S["ce"][int(i)])
    return None if v != v else v


def as_table(S: dict) -> dict:
    """Slim store -> load_table-shaped T (same row order, same splits).

    Per-row strings are shared refs (no duplicated copies); spectra stay
    in the flat buffers (mzs/ints/smiles are None â use row_spec). Every
    consumer of T["mzs"]/T["ints"]/T["smiles"]/T["ce"] branches on S.
    """
    keys = S["keys"]
    ad_tab = S["adducts"]
    in_tab = S["instruments"]
    n = int(S["n"])
    T = {
        "key14": [keys[int(i)] for i in S["key_idx"]],
        "prec": S["prec"],
        "adduct": [ad_tab[int(i)] for i in S["ad"]],
        "instrument": [in_tab[int(i)] for i in S["inst"]],
        "mzs": None,
        "ints": None,
        "smiles": None,
        "ce": None,
        "_S": S,
    }
    assert len(T["key14"]) == n
    return T


def load_pool(store: str = "data/slim") -> dict:
    """R1 pool table (COCONUT + train keys): optional additive read.

    Returns {"keys", "smiles", "masses", "manifest"} where masses[i] is the
    monoisotopic neutral mass for keys[i] (float, NaN = unknown formula).
    M262 order contract: masses align to keys BY INDEX, never by length-guess.
    M254: pool rows carry no spectra -- only key/smiles/mass facts -- so the
    held-strip (which removes scored structures) covers pool-sourced
    candidates by key filtering; there is nothing spectral to leak.
    Absent pool files => empty pool (never fails). Present pool_manifest.json
    => sha-verified, fail loud on mismatch (tamper/partial write).
    """
    empty: dict = {"keys": [], "smiles": {}, "masses": [],
                   "manifest": None}
    try:
        kp = os.path.join(store, "pool_keys.json")
        sp = os.path.join(store, "pool_smiles.json")
        fp = os.path.join(store, "pool_formula.f64.zst")
        if not (os.path.isfile(kp) and os.path.isfile(sp)
                and os.path.isfile(fp)):
            return empty
        mp = os.path.join(store, "pool_manifest.json")
        manifest = None
        if os.path.isfile(mp):
            with open(mp) as f:
                manifest = json.load(f)
            want = (manifest or {}).get("files", {})
            for name in ("pool_keys.json", "pool_smiles.json",
                         "pool_formula.f64.zst"):
                digest = want.get(name)
                if not digest:
                    continue
                with open(os.path.join(store, name), "rb") as f:
                    got = hashlib.sha256(f.read()).hexdigest()
                if got != digest:
                    raise ValueError(
                        "pool table corrupt/tampered: %s sha mismatch "
                        "(re-run task=pool-build)" % (name,))
        with open(kp) as f:
            keys = json.load(f)
        with open(sp) as f:
            smiles = json.load(f)
        if zstd is None:
            raise RuntimeError("pool loader needs zstandard")
        with open(fp, "rb") as f:
            raw = zstd.decompress(f.read())
        n = len(keys)
        if len(raw) != 8 * n:
            raise ValueError("pool formula len %d != 8*keys %d"
                             % (len(raw), n))
        masses = nh.frombuffer_le(raw, "d")
        if len(masses) != n:
            raise ValueError("pool masses len != keys len")
        if not isinstance(smiles, dict):
            raise ValueError("pool_smiles.json must be a {key: smiles} dict")
        return {"keys": list(keys), "smiles": dict(smiles),
                "masses": list(masses), "manifest": manifest}
    except FileNotFoundError:
        return empty
    # Note: sha-mismatch / shape errors above fail loud on purpose (M254:
    # a half-written pool must never board as an empty pool silently).
