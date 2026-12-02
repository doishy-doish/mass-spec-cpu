"""tests/conftest.py -- failure debugger: every RED names its exact cause.

On any test failure, prints the innermost frames' locals (truncated) into
the log, so the cause is read off the sidecar without re-running anything.
Prints-only; never changes outcomes. Mandatory gate apparatus (user order),
same class as phase witnesses + LEAKAUDIT + crash hook.
"""


def pytest_exception_interaction(node, call, report):
    if not report.failed or call.excinfo is None:
        return
    print("\n===== TEST-DEBUGGER %s =====" % node.nodeid)
    tb = call.excinfo.tb
    frames = []
    while tb is not None:
        frames.append(tb)
        tb = tb.tb_next
    for fr in frames[-3:]:
        code = fr.tb_frame.f_code
        print("--- %s:%d in %s" % (code.co_filename.split("/")[-1],
                                   fr.tb_lineno, code.co_name))
        for k, v in list(fr.tb_frame.f_locals.items())[:20]:
            try:
                s = repr(v)
            except Exception:
                s = "<unrepresentable>"
            if len(s) > 500:
                s = s[:500] + "...<%d chars>" % len(s)
            print("    %s = %s" % (k, s))
