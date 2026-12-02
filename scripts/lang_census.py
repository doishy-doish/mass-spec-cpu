"""lang_census.py — runner-visible language breakdown (stdlib only, never fails).

Three phases the user asked for:
  [FROZEN]       static bytes/lines per language (py vs rs), Python split into
                 REQUIRED (A3-allowed, stays) vs BLOAT (B-ledger targets) vs
                 TRAIN/CI (not on the run path).
  [LOADING]      import time + RSS delta per Python module (+ numpy/pyarrow/
                 zstandard if present), Rust binary size if built.
  [CONTRIBUTION] microbench wall split: B2 select sort (tuple-sort vs numpy),
                 JSON IPC payload (B3 scale), Rust binary spawn (lower bound).

Legally-required Python (A3 bare minimum, LEGALITY.md) is NEVER mixed with
bloat: every table prints REQUIRED and BLOAT on separate lines, and the
VERDICT names the single biggest bloat target first.

Writes results/lang-census.json (best effort) and always exits 0 so gates
can never go RED on observability.
"""
from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RES_OUT = os.path.join(ROOT, "results", "lang-census.json")


def _rss_mb() -> float:
    try:
        import resource
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if sys.platform == "darwin":
            return rss / (1024 * 1024)
        return rss / 1024.0
    except Exception:
        return -1.0


# ---- bucket maps -----------------------------------------------------------
# Python files: whole-file buckets, except run.py which is split by function.
PY_REQUIRED_FILES = {
    "src/mscpu/metric.py",      # submission-spec (A3)
    "src/mscpu/slim.py",        # slim store adapter, lean (B7, stays)
    "src/mscpu/validation.py",  # mask splits (A3)
    "scripts/heartbeat.py",     # heartbeat logging (A3)
}
PY_LEAN_FILES = {  # bytes-trivial output assembly / grades, stays Python (B5)
    "src/mscpu/predict.py",
    "src/mscpu/quality.py",
    "src/mscpu/tower.py",
    "src/mscpu/input_plugs.py",
}
PY_TRAINCI_FILES = {  # not on the run path
    "scripts/build_slim.py",  # reference oracle, CI-only (Rust owns the build)
    "scripts/build_boardkeymap.py",
    "scripts/coconut_derisk.py",
    "scripts/train_fp.py",
    "scripts/train_lgbm.py",
}
# run.py function-level split (BLOAT = B-ledger targets, rest = REQUIRED).
RUN_BLOAT_FUNCS = {
    "load_table",            # B1 whale: 3GB parquet -> python lists
    "_ce_single",
    "_load_ce_column",       # B6 second parquet pass
    "structs_call",
    "build_structs_payload",  # B4 giant structs JSON
    "build_preload_chunks",   # parquet-path bulk spectra (B3 family)
    "build_engine_query",     # B3 per-query full-spectra JSON
    "build_engine_mol_query",  # B3 mol variant
    "sword_cut_cands",        # SWORD cuts (dormant, parquet path)
    "ce_band",
    "sword_cut_ce",
    "sword_cut_adduct",
    "select_task",            # B2 loop+sort wall
}


def _iter_code_files():
    out = []
    for dirpath, _dirnames, filenames in os.walk(ROOT):
        # skip caches, data, results, vendored bits
        rel_dir = os.path.relpath(dirpath, ROOT)
        if rel_dir.startswith((".git", "data", "results", "__pycache__",
                               "rust-bitvec/target", "rust-chem/target",
                               ".venv", "node_modules")):
            continue
        for fn in filenames:
            if fn.endswith((".py", ".rs")):
                full = os.path.join(dirpath, fn)
                rel = os.path.relpath(full, ROOT)
                if ".git/" in rel:
                    continue
                out.append((full, rel))
    return sorted(out)


def _run_py_split(full: str):
    """Return (req_bytes, bloat_bytes, req_lines, bloat_lines) for run.py."""
    try:
        src = open(full, encoding="utf-8", errors="replace").read()
        tree = ast.parse(src)
        lines = src.splitlines(keepends=True)
        # byte offset per line start
        offs = [0]
        for ln in lines:
            offs.append(offs[-1] + len(ln.encode("utf-8", errors="replace")))
        req_b = blo_b = 0
        req_l = blo_l = 0
        covered = []  # (start, end) 1-based inclusive
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                # only top-level defs (parent == module) — walk gives all;
                # attribute nested ones to the top-level bucket by name match
                # on the leaf name is fine for this census.
                s = getattr(node, "lineno", 1)
                e = getattr(node, "end_lineno", s)
                n = len(lines[s - 1:e])
                b = offs[e] - offs[s - 1]
                covered.append((s, e))
                if node.name in RUN_BLOAT_FUNCS:
                    blo_b += b
                    blo_l += n
                else:
                    req_b += b
                    req_l += n
        total_b = os.path.getsize(full)
        total_l = len(lines)
        cov_b = req_b + blo_b
        cov_l = req_l + blo_l
        # module header/imports outside defs count as REQUIRED orchestration
        req_b += max(0, total_b - cov_b)
        req_l += max(0, total_l - cov_l)
        return req_b, blo_b, req_l, blo_l
    except Exception:
        b = os.path.getsize(full)
        try:
            l = sum(1 for _ in open(full, encoding="utf-8", errors="replace"))
        except Exception:
            l = 0
        return b, 0, l, 0


def frozen():
    py_req_b = py_req_l = 0
    py_lean_b = py_lean_l = 0
    py_bloat_b = py_bloat_l = 0
    py_ci_b = py_ci_l = 0
    rs_comp_b = rs_comp_l = 0
    rs_build_b = rs_build_l = 0
    test_b = test_l = 0
    per_file = []
    for full, rel in _iter_code_files():
        try:
            b = os.path.getsize(full)
            with open(full, encoding="utf-8", errors="replace") as f:
                l = sum(1 for _ in f)
        except Exception:
            continue
        lang = "py" if rel.endswith(".py") else "rs"
        bucket = ""
        if lang == "py":
            if rel == "src/mscpu/run.py":
                rb, bb, rl, bl = _run_py_split(full)
                py_req_b += rb
                py_req_l += rl
                py_bloat_b += bb
                py_bloat_l += bl
                per_file.append((rel, lang, "REQUIRED", rb, rl))
                per_file.append((rel + " [BLOAT funcs]", lang, "BLOAT", bb, bl))
                continue
            elif rel in PY_REQUIRED_FILES:
                py_req_b += b
                py_req_l += l
                bucket = "REQUIRED"
            elif rel in PY_LEAN_FILES:
                py_lean_b += b
                py_lean_l += l
                bucket = "LEAN-STAYS"
            elif rel.startswith("tests/"):
                test_b += b
                test_l += l
                bucket = "TESTS"
            elif rel in PY_TRAINCI_FILES:
                py_ci_b += b
                py_ci_l += l
                bucket = "TRAIN/CI"
            else:
                py_ci_b += b
                py_ci_l += l
                bucket = "TRAIN/CI(other)"
        else:
            if rel == "rust-bitvec/src/slimbuild.rs":
                rs_build_b += b
                rs_build_l += l
                bucket = "BUILDER(CI-only)"
            else:
                rs_comp_b += b
                rs_comp_l += l
                bucket = "COMPUTE"
        per_file.append((rel, lang, bucket, b, l))
    per_file.sort(key=lambda r: r[3], reverse=True)
    return {
        "py_required": (py_req_b, py_req_l),
        "py_lean": (py_lean_b, py_lean_l),
        "py_bloat": (py_bloat_b, py_bloat_l),
        "py_trainci": (py_ci_b, py_ci_l),
        "py_tests": (test_b, test_l),
        "rs_compute": (rs_comp_b, rs_comp_l),
        "rs_builder": (rs_build_b, rs_build_l),
        "per_file": per_file,
    }


def loading():
    rows = []
    base_rss = _rss_mb()
    # Substrate FIRST: whoever imports numpy/pyarrow first pays the load.
    # (Timing modules before numpy hides numpy's cost inside the module.)
    sys.path.insert(0, os.path.join(ROOT, "src"))
    for name in ("numpy", "pyarrow", "zstandard"):
        t0 = time.perf_counter()
        r0 = _rss_mb()
        try:
            m = __import__(name)
            ok = True
            ver = getattr(m, "__version__", "?")
        except Exception as e:
            ok = False
            ver = str(e)[:80]
        dt = (time.perf_counter() - t0) * 1000.0
        r1 = _rss_mb()
        rows.append({"module": name, "why": "SUBSTRATE (paid once, first importer)", "ms": round(dt, 1),
                     "rss_delta_mb": round(r1 - r0, 1) if r0 >= 0 and r1 >= 0 else -1,
                     "ok": ok, "err": "" if ok else ver,
                     "version": ver if ok else ""})
    # run-image truth (pyarrow-cut knob 9): what requirements.txt actually
    # ships. A wheel can be importable in CI (train-reqs) while absent from
    # the run image -- this row tells them apart.
    try:
        _req = open(os.path.join(ROOT, "requirements.txt")).read()
    except Exception:
        _req = ""
    import re as _re
    for _name in ("numpy", "pyarrow", "zstandard"):
        _in_run = _re.search(r"(?m)^%s\s*[>=<]" % _name, _req) is not None
        rows.append({"module": _name + " (run-image)",
                     "why": "requirements.txt: SHIPPED" if _in_run else "requirements.txt: ABSENT (CI-only)",
                     "ms": 0.0, "rss_delta_mb": 0.0, "ok": _in_run, "err": ""})
    # run.py next: heaviest single import (orchestration, pulls the tree in).
    # Modules after it read ~0ms — already resident, which the table shows
    # honestly instead of hiding.
    mods = [
        ("mscpu.run", "ORCHESTRATION mixed REQ+BLOAT"),
        ("mscpu.metric", "REQUIRED submission-spec"),
        ("mscpu.validation", "REQUIRED splits"),
        ("mscpu.slim", "REQUIRED adapter"),
        ("mscpu.input_plugs", "LEAN rerank"),
        ("mscpu.quality", "LEAN grades"),
        ("mscpu.predict", "LEAN aggregate"),
    ]
    for name, why in mods:
        t0 = time.perf_counter()
        r0 = _rss_mb()
        try:
            __import__(name)
            ok = True
            err = ""
        except Exception as e:
            ok = False
            err = str(e)[:160]
        dt = (time.perf_counter() - t0) * 1000.0
        r1 = _rss_mb()
        rows.append({"module": name, "why": why, "ms": round(dt, 1),
                     "rss_delta_mb": round(r1 - r0, 1) if r0 >= 0 and r1 >= 0 else -1,
                     "ok": ok, "err": err})
    # Rust binary size (frozen artifact, loads once at spawn)
    binpath = os.path.join(ROOT, "rust-bitvec", "target", "release", "binvec")
    try:
        bin_b = os.path.getsize(binpath)
        bin_ok = True
    except Exception:
        bin_b = -1
        bin_ok = False
    end_rss = _rss_mb()
    return {"rows": rows, "base_rss_mb": round(base_rss, 1),
            "end_rss_mb": round(end_rss, 1),
            "rust_binvec_bytes": bin_b, "rust_binvec_present": bin_ok}


def contribution():
    out = {}
    # B2: 100k-row window sort — current tuple-sort vs numpy argsort
    try:
        import random
        random.seed(0)
        N = 100000
        precs = [random.uniform(100.0, 1000.0) for _ in range(N)]
        qprec = 550.0
        rows = [(abs(p - qprec), "k%07d" % i) for i, p in enumerate(precs)]

        t0 = time.perf_counter()
        rows.sort(key=lambda t: t[0])
        top = rows[:1500]
        t_sort = (time.perf_counter() - t0) * 1000.0
        out["b2_tuple_sort_ms"] = round(t_sort, 1)
        out["b2_tuple_sort_note"] = "current run.py select_task shape (BLOAT)"

        try:
            import numpy as np
            arr = np.array(precs)
            t0 = time.perf_counter()
            idx = np.abs(arr - qprec).argsort(kind="stable")
            top_idx = idx[:1500]
            t_np = (time.perf_counter() - t0) * 1000.0
            out["b2_numpy_argsort_ms"] = round(t_np, 1)
            out["b2_numpy_note"] = "YOINK-B1 shape (same-set-stable, stays Python)"
            out["b2_speedup"] = round(t_sort / max(t_np, 1e-9), 2)
        except Exception as e:
            out["b2_numpy_argsort_ms"] = -1
            out["b2_numpy_note"] = "numpy unavailable: %s" % str(e)[:100]
    except Exception as e:
        out["b2_tuple_sort_ms"] = -1
        out["b2_tuple_sort_note"] = "bench failed: %s" % str(e)[:120]
    # B3: JSON IPC payload at SPEED_LOOP scale (1500 pool + 40 cand spectra)
    try:
        import json
        import random as _r
        _r.seed(1)
        pool_keys = ["k%07d" % i for i in range(1500)]
        cand = ["k%07d" % i for i in range(40)]
        spectra = {k: {"mzs": [_r.uniform(50, 1500) for _ in range(158)],
                       "ints": [_r.uniform(0, 1) for _ in range(158)]} for k in cand}
        payload = {"pool": pool_keys, "cand": cand, "spectra": spectra,
                   "prec": 550.123, "adduct": "[M+H]+"}
        t0 = time.perf_counter()
        blob = json.dumps(payload)
        t_js = (time.perf_counter() - t0) * 1000.0
        out["b3_json_dumps_ms"] = round(t_js, 1)
        out["b3_json_bytes"] = len(blob.encode("utf-8"))
        out["b3_json_note"] = "parquet-path per-query IPC (BLOAT, slim+erun kills it)"
    except Exception as e:
        out["b3_json_dumps_ms"] = -1
        out["b3_json_note"] = "bench failed: %s" % str(e)[:120]
    # Rust: binary spawn lower bound. The binary has no --help/--version flag
    # (unknown args fall through to usage exit), so spawn with no args and
    # record wall + rc — spawn cost only, real compute lives in-process.
    try:
        binpath = os.path.join(ROOT, "rust-bitvec", "target", "release", "binvec")
        if os.path.exists(binpath):
            t0 = time.perf_counter()
            p = subprocess.run([binpath], capture_output=True, timeout=30)
            t_sp = (time.perf_counter() - t0) * 1000.0
            out["rust_spawn_ms"] = round(t_sp, 1)
            out["rust_spawn_rc"] = p.returncode
            out["rust_note"] = ("spawn cost only (no --help flag; nonzero rc = usage exit, "
                                "expected); cosine ~0.22us/row in-process (F6)")
        else:
            out["rust_spawn_ms"] = -1
            out["rust_note"] = "binary absent (cold cache) — compute cost from F6: ~1% of wall"
    except Exception as e:
        out["rust_spawn_help_ms"] = -1
        out["rust_note"] = "spawn failed: %s" % str(e)[:120]
    return out


def main() -> None:
    fr = frozen()
    ld = loading()
    co = contribution()

    def kb(b):
        return "%7.1fKB" % (b / 1024.0) if b >= 0 else "      n/a"

    print("=" * 72, flush=True)
    print("[FROZEN] static code size — language first, required-vs-bloat second", flush=True)
    print("-" * 72, flush=True)
    for label, key in (("py  REQUIRED  (A3: metric/slim/splits/hb + run orchestration)", "py_required"),
                       ("py  LEAN      (stays: predict/quality/tower/plugs select fns)", "py_lean"),
                       ("py  BLOAT     (B1/B2/B3/B4/B6 targets — port/filter these)", "py_bloat"),
                       ("py  TRAIN/CI  (train_*, boardkey, oracle build_slim, other)", "py_trainci"),
                       ("py  TESTS     (gates-only, never shipped)", "py_tests"),
                       ("rust COMPUTE  (engine+chem: owns ALL compute, stays)", "rs_compute"),
                       ("rust BUILDER  (slimbuild.rs, CI-only converter)", "rs_builder")):
        b, ln = fr[key]
        print("  %-58s %s %6dL" % (label, kb(b), ln), flush=True)
    py_tot_b = sum(fr[k][0] for k in ("py_required", "py_lean", "py_bloat", "py_trainci"))
    rs_tot_b = fr["rs_compute"][0] + fr["rs_builder"][0]
    tot = py_tot_b + rs_tot_b + fr["py_tests"][0]
    if tot > 0:
        print("  %-58s %5.1f%% py / %5.1f%% rs (tests excluded from ship)" % (
            "SHARE (ship code only)", 100.0 * py_tot_b / (py_tot_b + rs_tot_b),
            100.0 * rs_tot_b / (py_tot_b + rs_tot_b)), flush=True)
    print("  top files:", flush=True)
    for rel, lang, bucket, b, ln in fr["per_file"][:12]:
        print("    [%s] %-42s %-14s %s" % (lang, rel[:42], bucket, kb(b)), flush=True)

    print("=" * 72, flush=True)
    print("[LOADING] import time + RSS delta per module (gates runner, no data)", flush=True)
    print("-" * 72, flush=True)
    print("  base rss=%sMB end rss=%sMB" % (ld["base_rss_mb"], ld["end_rss_mb"]), flush=True)
    for r in ld["rows"]:
        if r["ok"]:
            print("  %-18s %-28s %8.1fms rss+%sMB" % (
                r["module"], r["why"][:28], r["ms"], r["rss_delta_mb"]), flush=True)
        else:
            print("  %-18s %-28s FAIL %s" % (r["module"], r["why"][:28], r.get("err", "")[:80]), flush=True)
    if ld["rust_binvec_present"]:
        print("  binvec binary (frozen artifact): %s" % kb(ld["rust_binvec_bytes"]), flush=True)
    else:
        print("  binvec binary: ABSENT (cold cargo cache — build it, loading cost unmeasured)", flush=True)

    print("=" * 72, flush=True)
    print("[CONTRIBUTION] wall split on synthetic microbench (no data, same runner)", flush=True)
    print("-" * 72, flush=True)
    if co.get("b2_tuple_sort_ms", -1) >= 0:
        print("  B2 select sort 100k rows (BLOAT, per query): %sms" % co["b2_tuple_sort_ms"], flush=True)
    if co.get("b2_numpy_argsort_ms", -1) >= 0:
        print("  B2 numpy argsort same set (YOINK shape):     %sms (%.2fx)" % (
            co["b2_numpy_argsort_ms"], co.get("b2_speedup", 0)), flush=True)
    elif "b2_numpy_note" in co:
        print("  B2 numpy: %s" % co["b2_numpy_note"], flush=True)
    if co.get("b3_json_dumps_ms", -1) >= 0:
        print("  B3 JSON IPC 1500pool+40x158peak (BLOAT):      %sms %s" % (
            co["b3_json_dumps_ms"], kb(co.get("b3_json_bytes", -1))), flush=True)
    if co.get("rust_spawn_ms", -1) >= 0:
        print("  Rust binvec spawn no-args (lower bound):            %sms rc=%s" % (
            co["rust_spawn_ms"], co.get("rust_spawn_rc")), flush=True)
    print("  Rust note: %s" % co.get("rust_note", ""), flush=True)

    print("=" * 72, flush=True)
    print("[VERDICT] what to do, in order (required stays, bloat goes first)", flush=True)
    print("-" * 72, flush=True)
    print("  KEEP (legally/structurally required, A3): metric.py, slim.py,", flush=True)
    print("    validation.py splits, heartbeat.py, run.py orchestration core.", flush=True)
    print("  KILL FIRST: B1 parquet full-load (GBs, sub/t2 refuse slim) -> held-row", flush=True)
    print("    filter; B2 select_task sort (wall/query) -> YOINK/E2-pool; B3/B4 JSON", flush=True)
    print("    bulk (follows B1). LEAN/TRAIN/TESTS are not targets.", flush=True)

    try:
        os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
        slim = dict(fr)
        slim.pop("per_file", None)
        with open(RES_OUT, "w") as f:
            json.dump({"frozen": {k: {"bytes": v[0], "lines": v[1]} for k, v in slim.items()},
                       "loading": ld, "contribution": co}, f, indent=1)
        print("wrote %s" % os.path.relpath(RES_OUT, ROOT), flush=True)
    except Exception as e:
        print("results write skipped: %s" % str(e)[:120], flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        # observability never breaks gates
        print("LANG-CENSUS WARN: %s" % str(e)[:200], flush=True)
    sys.exit(0)
