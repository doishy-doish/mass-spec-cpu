"""N-stubs: N3 prune + N5-adjacent LIB_TAU gate + fp_neural hook (phase 1).

All default-OFF and legacy-identical:
- parse_stub_flags() reads the --out-suffix only (25-input cap: no new
  workflow inputs, M235 pattern). Absent keywords -> all zeros.
- libtau_wouldgate() is MEASURE-ONLY: it reports whether the lib channel
  would have gated, never changes a ranked list.
- The real N3 window cut lives engine-side (Rust follow-up); the
  prune_window param here is the contract the engine will honor.
Pure stdlib, zero imports, testable anywhere.
"""

import re


def parse_stub_flags(suffix):
    """suffix str -> {lib_tau: float, prune: str, fp_neural: bool}."""
    s = suffix or ""
    flags = {"lib_tau": 0.0, "prune": "", "fp_neural": False}
    m = re.search(r"libtau(\d{2})", s)
    if m:
        try:
            flags["lib_tau"] = int(m.group(1)) / 100.0
        except ValueError:
            pass
    if "prunefull" in s:
        flags["prune"] = "full"
    elif "prunewin" in s:
        flags["prune"] = "window"
    if "fpneural" in s:
        flags["fp_neural"] = True
    return flags


def libtau_wouldgate(lib_scores, keys, truth, tau):
    """1 if lib top score >= tau (measure-only; never reorders)."""
    try:
        if not tau or tau <= 0.0:
            return 0
        if not lib_scores or not keys or len(lib_scores) != len(keys):
            return 0
        top = max(float(x) for x in lib_scores)
        return 1 if top >= float(tau) else 0
    except Exception:
        return 0
