"""Kernel-bundle guard: the offline kernel has no internet, so everything it
touches must be IN the bundle — and the bundle must contain ONLY what we
need (user doctrine: general-public wheels of which we use a sliver do
not ship).

Allowed at kernel runtime (top-level imports in the run path):
  stdlib + numpy + zstandard + our own modules + our binvec binary.
CI-only (train/build/download, never in the kernel bundle):
  pyarrow (parquet fallback, dies with B1 held-row filter), sklearn,
  lightgbm (requirements-train.txt only), rdkit (boardkeymap one-off),
  kaggle CLI, pandas (removed 2026-11-23).

This test fails on any NEW third-party import in the run path — the fix is
to vendor the sliver into our Rust/std, never to add the wheel.
"""
import os

KERNEL_PATH = [
    "src/mscpu/run.py",
    "src/mscpu/slim.py",
    "src/mscpu/validation.py",
    "src/mscpu/metric.py",
    "src/mscpu/predict.py",
    "src/mscpu/quality.py",
    "src/mscpu/tower.py",
    "src/mscpu/input_plugs.py",
    "src/mscpu/kernel_bootstrap.py",
    "scripts/lang_census.py",
]

# top-level third-party imports the kernel is allowed to carry
ALLOWED_TOP = {"numpy", "zstandard"}

# never in the run path, not even function-level (train/CI-only)
BANNED_ANYWHERE = ["sklearn", "lightgbm", "rdkit", "pandas", "kaggle",
                   "AllChem", "GetMorganFingerprint"]

# pyarrow: function-level ONLY, inside the two B1-doomed parquet functions.
# B1 (held-row filter, sub/t2 onto slim) deletes both call sites, and then
# this allowance shrinks to zero — grep B1 in BLOAT.md.
PYARROW_ALLOW_FILES = {"src/mscpu/run.py"}
PYARROW_ALLOW_DEF = ("def load_table", "def _load_ce_column")


def _repo_root():
    here = os.path.abspath(os.path.dirname(__file__))
    return os.path.abspath(os.path.join(here, ".."))


def _stdlib():
    import sys
    names = set(getattr(sys, "stdlib_module_names", ()))
    # fallback for older interpreters + the obvious ones, incl. ours
    names |= {"__future__", "abc", "argparse", "array", "ast", "bisect",
              "collections", "concurrent", "copy", "csv", "dataclasses",
              "enum", "functools", "hashlib", "io", "itertools", "json",
              "math", "numbers", "os", "pathlib", "re", "resource",
              "select", "shutil", "signal", "struct", "subprocess", "sys",
              "threading", "time"}
    return names


def _top_imports(src):
    mods = set()
    for line in src.splitlines():
        if line.startswith("import ") or line.startswith("from "):
            tok = line.split()[1].lstrip(".")
            if not tok:
                continue  # `from . import x` — our own package, not third-party
            mods.add(tok.split(".")[0])
    return mods


def test_kernel_top_level_minimal():
    root = _repo_root()
    stdlib_sample = _stdlib()
    for rel in KERNEL_PATH:
        with open(os.path.join(root, rel)) as f:
            src = f.read()
        third = {m for m in _top_imports(src)
                 if m not in stdlib_sample and not m.startswith("mscpu")
                 and m not in ("scripts",)}
        # our own sibling modules (metric, validation, ...) import as top names
        third -= {"metric", "validation", "input_plugs", "quality", "heartbeat",
                  "build_slim", "slim", "predict", "tower", "run"}
        bad = {m for m in third if m not in ALLOWED_TOP and not m.startswith("_")}
        # relative `from . import x` lines show up as "."-ish tokens; ignore
        bad = {m for m in bad if not m.startswith(".") and m != "from"}
        assert not bad, "%s adds third-party top-level imports %r -- vendor the sliver, don't ship the wheel" % (rel, sorted(bad))


def test_no_banned_wheels_in_run_path():
    import re
    # import/use matches only — prose like "no pandas anywhere" must not trip it
    pats = [r"(?:^|\s)(?:import|from)\s+%s\b" % s for s in BANNED_ANYWHERE]
    pats += [r"[^a-zA-Z0-9_\"']%s\." % s for s in BANNED_ANYWHERE]
    root = _repo_root()
    for rel in KERNEL_PATH:
        with open(os.path.join(root, rel)) as f:
            src = f.read()
        for pat in pats:
            m = re.search(pat, src, re.M)
            assert not m, "%s references banned wheel (%s) -- train/CI-only, never in the kernel bundle" % (
                rel, m.group(0).strip() if m else "?")


def test_pyarrow_quarantined_to_b1():
    root = _repo_root()
    for rel in KERNEL_PATH:
        with open(os.path.join(root, rel)) as f:
            lines = f.read().splitlines()
        for i, line in enumerate(lines):
            s = line.strip()
            if s.startswith("import pyarrow") or s.startswith("from pyarrow"):
                assert rel in PYARROW_ALLOW_FILES, \
                    f"{rel}:{i + 1} imports pyarrow outside run.py — kernel must not grow new parquet uses"
                assert line.startswith(" ") or line.startswith("\t"), \
                    f"{rel}:{i + 1} top-level pyarrow import — must stay function-level until B1 deletes it"
    # both uses must still sit inside the two doomed functions (no sprawl)
    run_src = open(os.path.join(root, "src/mscpu/run.py")).read()
    for fn in PYARROW_ALLOW_DEF:
        assert fn in run_src, f"run.py lost {fn} — B1 landing should delete the test allowance with it"
