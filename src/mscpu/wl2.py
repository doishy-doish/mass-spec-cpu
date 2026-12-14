"""wl2.py -- pure-stdlib multi-radius WL substructure hasher (N1).
Zero RDKit. Deterministic FNV-1a 32-bit hashes into 4096-bit space.
"""
import hashlib

def _fnv1a32(s):
    h = 0x811c9dc5
    for b in s.encode():
        h ^= b
        h = (h * 0x01000193) & 0xffffffff
    return h

def parse_bare(smi):
    """atoms: list of el; bonds: list of (a,b,order). Bare-element only, no branches/rings digits stripped."""
    atoms, bonds = [], []
    i, prev = 0, None
    while i < len(smi):
        c = smi[i]
        if c in '()[]0123456789.+-=#:@/\\':
            i += 1
            continue
        if c == 'c':
            atoms.append('C'); a = len(atoms)-1
        elif c == 'n':
            atoms.append('N'); a = len(atoms)-1
        elif c in 'cno':
            atoms.append(c.upper()); a = len(atoms)-1
        elif c.isupper():
            el = c
            if i+1 < len(smi) and smi[i+1].islower():
                el += smi[i+1]; i += 1
            atoms.append(el); a = len(atoms)-1
        else:
            i += 1
            continue
        if prev is not None:
            bonds.append((prev, a, 1))
        prev = a
        i += 1
    return atoms, bonds

def wl2_ids(smi, radii=(0,1,2), nbits=4096):
    atoms, bonds = parse_bare(smi)
    n = len(atoms)
    if n == 0:
        return []
    adj = [[] for _ in range(n)]
    for a,b,o in bonds:
        adj[a].append(b); adj[b].append(a)
    labels = [a for a in atoms]
    ids = set()
    for r in radii:
        for i in range(n):
            if r == 0:
                s = 'R0:' + labels[i]
            else:
                # 1-hop neighborhood multiset at radius r (BFS ring)
                seen, frontier = {i}, [i]
                for _ in range(r):
                    nxt = []
                    for u in frontier:
                        for v in adj[u]:
                            if v not in seen:
                                seen.add(v); nxt.append(v)
                    frontier = nxt
                env = sorted(labels[v] for v in seen)
                s = 'R%d:' % r + labels[i] + '(' + ','.join(env) + ')'
            ids.add(_fnv1a32(s) % nbits)
    return sorted(ids)
