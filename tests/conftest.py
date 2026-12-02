"""tests/conftest.py -- failure debugger: every RED names its exact cause.

On any test failure, prints the innermost frames' locals (truncated) into
the log, so the cause is read off the sidecar without re-running anything.
Prints-only; never changes outcomes. Mandatory gate apparatus (user order),
same class as phase witnesses + LEAKAUDIT + crash hook.

Hook: pytest_runtest_makereport (stable core hook, all modern pytest) with
wrapper=True; hookimpl gains access to call.excinfo frames.

Debugger rules (GATE 0d): truncated values (<=300 chars), big lists show
len + first 3 items only, exception type + message first, never raises.
"""
import pytest


def _short(v, n=300):
    try:
        s = repr(v)
    except Exception:
        return "<unrepresentable:%s>" % type(v).__name__
    if isinstance(v, (list, tuple)) and len(v) > 3:
        try:
            head = ", ".join(repr(x)[:60] for x in list(v)[:3])
            return "<%s len=%d head=[%s]>" % (type(v).__name__, len(v), head)
        except Exception:
            pass
    if len(s) > n:
        return s[:n] + "...<%d chars>" % len(s)
    return s


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(item, call):
    rep = yield  # new-style wrapper (pytest>=7): yield gives the report itself
    if rep.failed and call.excinfo is not None:
        try:
            exc = call.excinfo.value
            print("\n===== TEST-DEBUGGER %s =====" % item.nodeid)
            print("exc: %s: %s" % (type(exc).__name__, str(exc)[:500]))
            tb = call.excinfo.tb
            frames = []
            while tb is not None:
                frames.append(tb)
                tb = tb.tb_next
            # innermost 3 frames: the exact site + values (breakage-prone first)
            for fr in frames[-3:]:
                code = fr.tb_frame.f_code
                print("--- %s:%d in %s" % (code.co_filename.split("/")[-1],
                                           fr.tb_lineno, code.co_name))
                try:
                    items = list(fr.tb_frame.f_locals.items())[:20]
                except Exception:
                    items = []
                for k, v in items:
                    print("    %s = %s" % (k, _short(v)))
        except Exception as dbg_exc:
            # the debugger must never mask the verdict
            print("  [test-debugger degraded: %r]" % (dbg_exc,))
    return rep
