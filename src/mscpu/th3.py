"""th3.py -- TH3 transfer ratio features rc1/rc2 (N14 stub).
rc1 = (cleav * motif) / max(hung, eps); rc2 = tree / max(cleav, eps).
Offline gate PASSED-necessary (rc1 gap +4.42); full train + honest-pair
owed on GitHub (needs rankdump pairs). This stub = pure feature math,
default-off wiring elsewhere. No behavior change until adopted.
"""
def rc1(cleav, motif, hung, eps=1e-9):
    return (cleav * motif) / max(hung, eps)

def rc2(tree, cleav, eps=1e-9):
    return tree / max(cleav, eps)
