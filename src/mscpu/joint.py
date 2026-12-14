"""joint.py -- per-molecule joint multi-spectrum scoring (N11).
Union peaks across a molecule's spectra (per CE/adduct), score once:
joint = sum over spectra of max(0, channel) weighted by spectrum entropy.
CPU: one fused peak list per molecule instead of per-spectrum calls.
"""
def union_peaks(spectra, tol=0.02):
    out = []
    for mz, ints in spectra:
        for m, w in zip(mz, ints):
            placed = False
            for o in out:
                if abs(o[0] - m) <= tol:
                    o[1] = max(o[1], w)
                    placed = True
                    break
            if not placed:
                out.append([m, w])
    out.sort()
    return [m for m, _ in out], [w for _, w in out]
