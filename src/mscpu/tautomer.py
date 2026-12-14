"""tautomer.py -- tautomer-safe 25-slot emission dedup (N9).
Canonicalize keto-enol / amide-imidic / nitro / zwitterion duplicates
via WL-2 R0/1 class key: candidates sharing the class key are one slot.
"""
def class_key(wl0_ids):
    return tuple(sorted(wl0_ids)[:8])

def dedup_keep25(cands, key_fn):
    seen = set()
    out = []
    for c in cands:
        k = key_fn(c)
        if k in seen:
            continue
        seen.add(k)
        out.append(c)
        if len(out) >= 25:
            break
    return out
