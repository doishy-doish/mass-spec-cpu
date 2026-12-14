"""npprior.py -- Ertl-style NP-likeness log-odds over WL-2 bits (N2).
Pure stdlib. Tables built offline (COCONUT/RIKEN/GNPS/np vs enveda-180);
this module scores candidates from precomputed log-odds vector v.
"""
def build_logodds(np_counts, syn_counts, nbits=4096, eps=1.0, total_np=None, total_syn=None):
    tn = float(total_np if total_np else sum(np_counts.values()) or 1.0)
    ts = float(total_syn if total_syn else sum(syn_counts.values()) or 1.0)
    v = [0.0] * nbits
    keys = set(np_counts) | set(syn_counts)
    for k in keys:
        p = (float(np_counts.get(k, 0)) + eps) / (tn + eps * nbits)
        q = (float(syn_counts.get(k, 0)) + eps) / (ts + eps * nbits)
        import math
        v[int(k) % nbits] = math.log(p / q)
    return v

def np_score(wl_ids, v):
    if not wl_ids:
        return 0.0
    s = 0.0
    n = 0
    for i in wl_ids:
        s += v[int(i) % len(v)]
        n += 1
    return s / n if n else 0.0
