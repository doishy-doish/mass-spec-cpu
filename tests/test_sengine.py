"""sengine launcher tests (no binary, no data files).

Gates the thin launcher: structs/engine message schemas, pool + RR assembly
with a stub engine, metric spec. numpy (+pyarrow for the loader stub) only,
no pandas, no RDKit. Runs on the GH runner (pytest gate before any dispatch).
"""
import os
import sys
sys.path.insert(0, "src")
import json

import numpy as np

from mscpu import run as R


def _fd(got, exp, n=3):
    # First-diff debugger (GATE 0d): lengths + first diffs, truncated.
    try:
        if len(got) != len(exp):
            return "len got=%d exp=%d" % (len(got), len(exp))
        d = []
        for i, (g, e) in enumerate(zip(got, exp)):
            if g != e:
                d.append((i, repr(g)[:60], repr(e)[:60]))
                if len(d) >= n:
                    break
        return "first=%s" % (d,) if d else "equal"
    except Exception as ex:
        return "dbg-unavailable %r" % (ex,)


def _table():
    return {
        "key14": np.array(["k1", "k1", "k2"]),
        "smiles": ["CCO", "CCO", "CCC"],
        "prec": np.array([201.0, 201.5, 251.0]),
        "adduct": np.array(["[M+H]+", "[M+H]+", "[M+H]+"]),
        "instrument": np.array(["timsTOF", "timsTOF", "timsTOF"]),
        "mzs": [np.array([100.0, 200.0]), np.array([100.0]), np.array([150.0])],
        "ints": [np.array([1.0, 1.0]), np.array([1.0]), np.array([1.0])],
    }


def _qrec(T, i):
    return {"mzs": T["mzs"][i], "ints": T["ints"][i], "prec": float(T["prec"][i])}


def test_structs_payload_schema():
    T = _table()
    ukeys, kidx, precs, adducts, sq = R.build_structs_payload(T, [0, 2])
    assert ukeys == ["k1", "k2"] and kidx == [0, 0, 1], \
        "structs keys: ukeys=%r kidx=%r" % (ukeys, kidx)
    assert precs == [201.0, 201.5, 251.0], "structs precs=%r" % (precs,)
    assert adducts == ["[M+H]+"] * 3, "structs adducts=%r" % (adducts,)
    assert sq == [{"qi": 0, "prec": 201.0, "adduct": "[M+H]+"},
                 {"qi": 2, "prec": 251.0, "adduct": "[M+H]+"}], "structs queries=%r" % (sq,)
    json.dumps({"ktable": ukeys, "kidx": kidx, "precs": precs,
                "adducts": adducts, "queries": sq})


def test_preload_chunks_schema():
    T = _table()
    lib_by_key = {"k1": [0, 1], "k2": [2]}
    chunks = list(R.build_preload_chunks(lib_by_key, T, {"k1": "CCO", "k2": "CCC"},
                                        {"k1": 200.0, "k2": None}, per=1))
    assert len(chunks) == 2, "preload nchunks=%d" % len(chunks)
    c0 = json.loads(chunks[0])["preload"]
    assert c0["keys"] == ["k1"] and c0["smiles"] == ["CCO"], "chunk0 keys=%r" % (c0["keys"],)
    assert c0["neutrals"] == [200.0] and len(c0["specs"][0]) == 2, \
        "chunk0 neutrals=%r nspec=%d" % (c0["neutrals"], len(c0["specs"][0]))
    c1 = json.loads(chunks[1])["preload"]
    assert c1["neutrals"] == [None], "chunk1 neutrals=%r (M198: null, never NaN)" % (c1["neutrals"],)


def test_stream_preload_sends_every_chunk_once():
    """M207: chunks stream (build one, send one) -- bytes identical to list."""
    import inspect
    T = _table()
    lib_by_key = {"k1": [0, 1], "k2": [2]}
    gen = R.build_preload_chunks(lib_by_key, T, {"k1": "CCO", "k2": "CCC"},
                                 {"k1": 200.0, "k2": None}, per=1)
    assert inspect.isgenerator(gen), "must stay a generator (no rematerialization)"
    seen = []

    class _Sink:
        def preload(self, lines):
            seen.extend(lines)

        def preload_done(self):
            seen.append("DONE")

    n = R.stream_preload(_Sink(), gen)
    assert n == 2 and seen[-1] == "DONE" and len(seen) == 3, \
        "stream n=%d last=%r total=%d" % (n, seen[-1] if seen else None, len(seen))
    c0 = json.loads(seen[0])["preload"]
    assert c0["keys"] == ["k1"] and len(c0["specs"][0]) == 2, "stream chunk0 %r" % (c0["keys"],)
    assert json.loads(seen[1])["preload"]["neutrals"] == [None], "stream chunk1 neutrals"


def test_union_selected_keys_sorted_deduped():
    """M211: union over selected queries is sorted + deduped, Nones skipped."""
    sel = [(0, 0, 2, ["k2", "k1"], ["k3", "k1"], 201.0, 5.0), None,
           (1, 2, 2, ["k1"], [], 251.0, 6.0)]
    assert R.union_selected_keys(sel) == ["k1", "k2", "k3"], \
        "union=%r" % (R.union_selected_keys(sel),)
    assert R.union_selected_keys([]) == [], "empty union must be []"
    assert R.union_selected_keys([None]) == [], "all-None union must be []"


def test_subset_lib_keeps_missing_missing():
    """M211: subset preload scores identically -- unknown keys stay unknown."""
    lib = {"k1": [0, 1], "k2": [2]}
    sub = R.subset_lib(lib, ["k2", "k9"])
    assert sub == {"k2": [2]}, "subset=%r (k9 must stay missing)" % (sub,)
    T = _table()
    seen = []

    class _Sink:
        def preload(self, lines):
            seen.extend(lines)

        def preload_done(self):
            seen.append("DONE")

    n = R.stream_preload(_Sink(), R.build_preload_chunks(
        sub, T, {"k2": "CCC"}, {"k2": None}, per=500))
    assert n == 1 and seen[-1] == "DONE", "subset stream n=%d" % n
    c0 = json.loads(seen[0])["preload"]
    assert c0["keys"] == ["k2"] and len(c0["specs"][0]) == 1, "subset chunk %r" % (c0["keys"],)
    assert c0["neutrals"] == [None], "subset neutrals %r" % (c0["neutrals"],)


def test_engine_query_schema():
    m = R.build_engine_query(_qrec(_table(), 0), ["k1"], ["k2"], 0)
    assert set(m) == {"q", "cand_keys", "pool_keys", "qi", "qnm", "oracle_truth"}, "query keys=%r" % sorted(m)
    assert m["qi"] == 0 and m["qnm"] is None, "qi=%r qnm=%r" % (m["qi"], m["qnm"])
    assert m["cand_keys"] == ["k1"] and m["pool_keys"] == ["k2"], \
        "cand=%r pool=%r" % (m["cand_keys"], m["pool_keys"])
    assert m["q"]["prec"] == 201.0, "q.prec=%r" % (m["q"]["prec"],)
    json.dumps(m)


def test_engine_query_carries_qnm():
    m = R.build_engine_query(_qrec(_table(), 0), ["k1"], ["k2"], 0, 200.0)
    assert m["qnm"] == 200.0, "qnm=%r want 200.0" % (m["qnm"],)
    json.dumps(m)


def test_ce_single_values_and_merges():
    assert R._ce_single(20.0) == 20.0, "float passthrough"
    assert R._ce_single("40") == 40.0, "str coerce"
    assert R._ce_single([20.0]) == 20.0, "singleton list"
    assert R._ce_single([20, 40, 60]) is None, "merged ramp must be None"
    assert R._ce_single(None) is None, "None stays None"
    assert R._ce_single(float("nan")) is None, "NaN must be None (never a band)"


def test_engine_query_carries_ce():
    qrec = dict(_qrec(_table(), 0))
    qrec["ce"] = 40.0
    m = R.build_engine_query(qrec, ["k1"], ["k2"], 0)
    assert m["q"]["ce"] == 40.0, "q.ce=%r" % (m["q"]["ce"],)
    json.dumps(m)
    m2 = R.build_engine_query(_qrec(_table(), 0), ["k1"], ["k2"], 0)
    assert m2["q"]["ce"] is None, "missing CE must degrade to None, got %r" % (m2["q"]["ce"],)


def test_engine_mol_query_schema_and_union():
    T = _table()
    qrecs = [_qrec(T, 0), _qrec(T, 1)]
    m = R.build_engine_mol_query(qrecs, ["k1"], ["k2"], [0, 1], [200.0, None])
    assert set(m) == {"qs", "cand_keys", "pool_keys", "qis", "qnms"}, "mol keys=%r" % sorted(m)
    assert len(m["qs"]) == 2 and m["qis"] == [0, 1], "mol qs=%d qis=%r" % (len(m["qs"]), m["qis"])
    assert m["qnms"] == [200.0, None], "mol qnms=%r" % (m["qnms"],)
    json.dumps(m)
    sel = [(0, 0, 2, ["k1"], ["k2"], 201.0, 1.0),
           (1, 1, 2, ["k1", "k2"], ["k2"], 201.5, 1.0)]
    ck, pk = R.mol_union_keys(sel)
    assert ck == ["k1", "k2"] and pk == ["k2"], "mol union ck=%r pk=%r" % (ck, pk)
    assert R.mol_union_keys([None]) == ([], []), "all-None mol union"


class _StubEngine:
    def __init__(self, ranked):
        self.ranked = ranked
        self.seen_preload = 0

    def preload(self, chunks):
        self.seen_preload = len(chunks)

    def preload_done(self):
        pass

    def query(self, qmsg):
        assert set(qmsg) == {"q", "cand_keys", "pool_keys", "qi", "qnm", "oracle_truth"}, \
            "stub saw bad query keys=%r" % sorted(qmsg)
        return {"ranked": self.ranked, "pools": len(qmsg["pool_keys"]),
                "mass_swap": True, "timing": [1.0] * 8}


def test_two_phase_select_then_score_with_stub_engine():
    T = _table()
    ranked = {v: (["k1", "k2"] if v != "router" else ["k2", "k1"]) for v in R.VARIANTS}
    R._SE.update(skeys=np.array(["k1", "k2"]),
                 masses=np.array([200.0, 250.0]),
                 qnm={0: 200.0}, qprec={0: 201.0},
                 qmzs={0: T["mzs"][0]}, qints={0: T["ints"][0]},
                 qkey={0: "k1"},
                 lib_precs=[201.0, 201.5, 251.0], lib_pkeys=["k1", "k1", "k2"],
                 ppm=8.5, shard=0, variants=R.VARIANTS)
    sel = R.select_task((0, 0, 1))
    assert sel is not None and sel[1] == 0 and len(sel[3]) == 1, \
        "select=%r (want qi-row 0, 1 cand)" % (sel,)
    qi, row, plen, ranked_z, line, swap = R.score_one(sel, _StubEngine(ranked))
    assert qi == 0 and plen == 1 and ranked_z == ["k1", "k2"], \
        "score qi=%r plen=%r z=%r" % (qi, plen, ranked_z)
    assert row["lib"] == 1.0 and row["router"] == 0.5, \
        "row lib=%r router=%r" % (row.get("lib"), row.get("router"))
    assert "q=0 pool=1" in line and "tm=1,1,1,1,1,1,1,1" in line, "line=%r" % line
    assert swap is True, "mass_swap must propagate"


def test_mol_group_and_tta_helpers():
    sel = [(0, 10, 2, ["k1"], ["k2"], 201.0, 1.0),
           (1, 11, 2, ["k1"], ["k2"], 201.5, 1.0),
           None]
    groups = R.mol_group_by_key(sel, {10: "mk", 11: "mk"})
    assert set(groups) == {"mk"} and len(groups["mk"]) == 2, "groups=%r" % (groups,)
    assert R.mol_group_by_key([None], {}) == {}, "all-None groups"
    qnms = R.tta_qnms(10, {10: 200.0}, "[M+H]+", 201.007)
    assert qnms and qnms[0][0] == "self", "tta qnms=%r" % (qnms,)
    assert R.tta_qnms(99, {}, "[M+H]+", 201.0) == [], "tta missing qrow"


def test_sword_cut_cands_window_with_recall_fallback():
    k2p = {"k1": 200.0, "k2": 200.0005, "k3": 201.0}
    kept, n0, n1, fb = R.sword_cut_cands(["k1", "k2", "k3"], k2p, 200.0)
    assert (kept, n0, n1, fb) == (["k1", "k2"], 3, 2, 0.0), \
        "sword cands kept=%r n0=%d n1=%d fb=%r" % (kept, n0, n1, fb)
    kept2, _, n12, fb2 = R.sword_cut_cands(["k3"], k2p, 200.0)
    assert (kept2, n12, fb2) == (["k3"], 1, 1.0), \
        "sword recall kept=%r n1=%d fb=%r" % (kept2, n12, fb2)
    assert R.sword_cut_cands(["kx"], k2p, 200.0)[0] == ["kx"], "unknown key must pass"


def test_ce_band_thresholds_mirror_stub():
    assert (R.ce_band(20), R.ce_band(25), R.ce_band(25.1), R.ce_band(40),
            R.ce_band(50), R.ce_band(60)) == (0, 0, 1, 1, 1, 2), "ce bands"
    assert R.ce_band(None) is None, "ce None"
    assert R.ce_band(float("nan")) is None, "ce NaN must be None"


def test_sword_cut_ce_same_band_with_recall_fallback():
    k2c = {"k1": 20.0, "k2": 40.0, "k3": 60.0}
    kept, n0, n1, fb = R.sword_cut_ce(["k1", "k2", "k3"], k2c, 21.0)
    assert (kept, n0, n1, fb) == (["k1"], 3, 1, 0.0), \
        "sword ce kept=%r n0=%d n1=%d fb=%r" % (kept, n0, n1, fb)
    assert R.sword_cut_ce(["k1", "k2"], k2c, None)[0] == ["k1", "k2"], "CE None keeps all"
    assert R.sword_cut_ce(["kx", "k2"], k2c, 21.0) == (["kx"], 2, 1, 0.0), "unknown CE key passes"
    assert R.sword_cut_ce(["k2"], k2c, 21.0) == (["k2"], 1, 1, 1.0), "single-cut recall"


def test_sword_cut_adduct_exact_with_recall_fallback():
    k2a = {"k1": "[M+H]+", "k2": "[M+Na]+"}
    assert R.sword_cut_adduct(["k1", "k2", "k3"], k2a, "[M+H]+") == (["k1", "k3"], 3, 2, 0.0), \
        "sword adduct"
    assert R.sword_cut_adduct(["k1", "k2"], k2a, None)[0] == ["k1", "k2"], "adduct None keeps"
    assert R.sword_cut_adduct(["k1", "k2"], k2a, "None")[0] == ["k1", "k2"], "adduct 'None' keeps"
    assert R.sword_cut_adduct(["k2"], k2a, "[M+H]+") == (["k2"], 1, 1, 1.0), "adduct recall"


def test_sword_stage_applies_cumulative_and_only_modes():
    cases = [(0, 1, False), (1, 1, True), (1, 2, False), (3, 3, True),
             (11, 1, True), (11, 2, False), (12, 1, False), (12, 2, True),
             (12, 3, False), (13, 3, True), (13, 1, False)]
    for stage, mode, want in cases:
        got = R.sword_stage_applies(stage, mode)
        assert got is want, "sword_stage(%d, %d)=%r want %r" % (stage, mode, got, want)


def test_pool_parity_exact_and_null():
    assert R.pool_parity(["a"], ["b"], {"cand_keys": ["a"], "pool_keys": ["b"]}) == (True, ""), \
        "exact parity must pass"
    assert R.pool_parity(["a"], ["b"], {"cand_keys": ["x"], "pool_keys": ["b"]}) == (False, "cand"), \
        "cand mismatch"
    assert R.pool_parity(["a"], ["b"], {"cand_keys": ["a"], "pool_keys": ["x"]}) == (False, "pool"), \
        "pool mismatch"
    assert R.pool_parity(["a"], ["b"], None) == (False, "null"), "null reply"


def test_load_table_stub_parquet(tmp_path):
    """Loader stub: tiny real parquet in, table dict out (exercises pyarrow path)."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    p = str(tmp_path / "tiny.parquet")
    pq.write_table(pa.table({
        "inchikey14": ["k1", "k2"],
        "normalized_smiles": ["CCO", "CCC"],
        "precursor_mz": [201.0, 251.0],
        "adduct": ["[M+H]+", "[M+H]+"],
        "instrument_type": ["timsTOF", "Orbitrap"],
        "collision_energy_ev": [[20.0], [20.0, 40.0]],
        "ms2_mzs": [[100.0, 200.0], [150.0]],
        "ms2_normalized_intensities": [[1.0, 0.5], [1.0]],
    }), p)
    T = R.load_table(p, train=True)
    # knob-5 contract: T fields are plain lists (was: numpy arrays + .tolist()).
    assert list(T["key14"]) == ["k1", "k2"], "load key14=%r" % (list(T["key14"]),)
    assert T["smiles"] == ["CCO", "CCC"], "load smiles=%r" % (T["smiles"],)
    assert list(T["prec"]) == [201.0, 251.0], "load prec=%r" % (list(T["prec"]),)
    assert list(T["instrument"]) == ["timsTOF", "Orbitrap"], \
        "load instrument=%r" % (list(T["instrument"]),)
    assert T["ce"] == [20.0, None], "load ce=%r (single passes, ramp->None)" % (T["ce"],)
    assert [list(a) for a in T["mzs"]] == [[100.0, 200.0], [150.0]], "load mzs"


def test_engine_query_erun_schema():
    """E1: row-ref + keys, zero spectra -- engine resolves from its store."""
    m = R.build_engine_query_erun(7, ["k1"], ["k2"], 200.0)
    assert set(m) == {"qrow", "cand_keys", "pool_keys", "qi", "qnm", "oracle_truth"}, "erun keys=%r" % sorted(m)
    assert m["qrow"] == 7 and m["qi"] == 7 and m["qnm"] == 200.0, \
        "erun qrow=%r qi=%r qnm=%r" % (m["qrow"], m["qi"], m["qnm"])
    assert m["cand_keys"] == ["k1"] and m["pool_keys"] == ["k2"], "erun cand/pool"
    assert "mzs" not in m and "ints" not in m and "q" not in m, \
        "erun must carry zero spectra, keys=%r" % sorted(m)
    json.dumps(m)
    m2 = R.build_engine_query_erun(0, [], [], None)
    assert m2["qrow"] == 0 and m2["qnm"] is None, "erun empty"
    json.dumps(m2)
