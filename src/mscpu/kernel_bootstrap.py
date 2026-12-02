"""kernel_bootstrap — first import in the offline kernel notebook.

Puts the bundle's py/ + wheels/ on sys.path (no pip install, no network)
and exposes BIN / SLIM_DIR / WEIGHTS. stdlib only (guard-pinned by
tests/test_kernel_bundle.py — keep it that way).
"""
import os as _os
import sys as _sys

_HERE = _os.path.dirname(_os.path.abspath(__file__))
ROOT = _os.path.dirname(_HERE)
for _d in ("py", "wheels"):
    _p = _os.path.join(ROOT, _d)
    if _os.path.isdir(_p) and _p not in _sys.path:
        _sys.path.insert(0, _p)

BIN = _os.path.join(ROOT, "binvec")
SLIM_DIR = _os.path.join(ROOT, "slim")
WEIGHTS = _os.path.join(ROOT, "weights")
