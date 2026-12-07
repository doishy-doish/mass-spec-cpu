//! seedcon — peak-seeded construction + adaptive-seeding calibration.
//! Zero dependencies (mirrors rust-chem discipline). Deterministic LCG (bit-identical
//! to the JS harness Math.imul-free LCG: state*1664525+1013904223 mod 2^32).
//! Usage: seedcon calib <fixture> <sliceA> <sliceB> <seed> <ng>

const ELS: [&str; 10] = ["C", "H", "N", "O", "F", "Cl", "Br", "I", "S", "P"];
const VAL: [u32; 10] = [4, 1, 3, 2, 1, 1, 1, 1, 2, 3];
const MONO: [f64; 10] = [
    12.0, 1.00782503223, 14.0030740052, 15.99491461957, 18.99840322,
    34.969402203, 78.9183376, 126.904473, 31.9720711744, 30.9737619985,
];
const PROTON: f64 = 1.007276466812;
const HM: f64 = 1.00782503223;
const HALO: [usize; 4] = [4, 5, 6, 7]; // F,Cl,Br,I indices

fn el_idx(e: &str) -> Option<usize> {
    ELS.iter().position(|&x| x == e)
}

struct Rng(u32);
impl Rng {
    fn f64(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(1664525).wrapping_add(1013904223);
        (self.0 as f64) / 4294967296.0
    }
    fn below(&mut self, n: usize) -> usize {
        (self.f64() * (n as f64)) as usize
    }
}

/// Parse formula preserving first-appearance order, dropping H and zeros.
fn parse_f(s: &str) -> Vec<(usize, u32)> {
    let mut out: Vec<(usize, u32)> = Vec::new();
    let b = s.as_bytes();
    let mut i = 0;
    while i < b.len() {
        if b[i].is_ascii_uppercase() {
            let mut e = String::from(b[i] as char);
            i += 1;
            if i < b.len() && b[i].is_ascii_lowercase() {
                e.push(b[i] as char);
                i += 1;
            }
            let mut n: u32 = 0;
            let mut any = false;
            while i < b.len() && b[i].is_ascii_digit() {
                n = n * 10 + (b[i] - b'0') as u32;
                any = true;
                i += 1;
            }
            if !any {
                n = 1;
            }
            if n == 0 {
                continue;
            }
            if let Some(idx) = el_idx(&e) {
                if idx == 1 {
                    continue; // H handled via hmax
                }
                if let Some(slot) = out.iter_mut().find(|(x, _)| *x == idx) {
                    slot.1 += n;
                } else {
                    out.push((idx, n));
                }
            }
        } else {
            i += 1;
        }
    }
    out
}

fn h_max(s: &str) -> u32 {
    let b = s.as_bytes();
    let mut i = 0;
    let mut h = 0;
    while i < b.len() {
        if b[i] == b'H' {
            i += 1;
            if i < b.len() && (b[i] == b'e') {
                // He — not chemistry here; skip as element
                i += 1;
                continue;
            }
            let mut n: u32 = 0;
            let mut any = false;
            while i < b.len() && b[i].is_ascii_digit() {
                n = n * 10 + (b[i] - b'0') as u32;
                any = true;
                i += 1;
            }
            h += if any { n } else { 1 };
        } else {
            i += 1;
        }
    }
    h
}

/// DBE from a packed-order count vector (SUBFORMULA dbe - full-formula dbe here
/// was a port bug: it never filters; caught by parity_subformula_counts).
fn dbe_cc(cc: &[u32; 10]) -> f64 {
    (cc[0] as f64) - ((cc[1] + cc[4] + cc[5] + cc[6] + cc[7]) as f64) / 2.0
        + (cc[2] as f64) / 2.0
        + 1.0
}

fn dbe(counts: &[(usize, u32)], h: u32) -> f64 {
    let mut c = 0u32;
    let mut n = 0u32;
    let mut hx = h;
    for &(e, k) in counts {
        if e == 0 {
            c += k;
        } else if e == 2 {
            n += k;
        } else if HALO.contains(&e) {
            hx += k;
        }
    }
    (c as f64) - (hx as f64) / 2.0 + (n as f64) / 2.0 + 1.0
}

fn clean(mz: &[f64], it: &[f64], prec: f64) -> (Vec<f64>, Vec<f64>) {
    let mut f: Vec<(f64, f64)> = Vec::new();
    for i in 0..mz.len() {
        if (mz[i] - prec).abs() > 2.0 && it[i] > 0.0 {
            f.push((mz[i], it[i]));
        }
    }
    if f.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let mx = f.iter().map(|p| p.1).fold(0.0f64, f64::max);
    let mut g: Vec<(f64, f64)> = f.into_iter().filter(|p| p.1 >= 0.01 * mx).collect();
    if g.is_empty() {
        return (Vec::new(), Vec::new());
    }
    g.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    if g.len() > 64 {
        g.truncate(64);
    }
    g.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    (g.iter().map(|p| p.0).collect(), g.iter().map(|p| p.1).collect())
}

#[derive(Clone)]
struct Graph {
    el: Vec<usize>,
    adj: Vec<Vec<(usize, u8)>>,
    h: Vec<u32>,
}

fn gen_graph(counts: &[(usize, u32)], rng: &mut Rng) -> Graph {
    let mut heavy: Vec<usize> = Vec::new();
    for &(e, k) in counts {
        for _ in 0..k {
            heavy.push(e);
        }
    }
    let n = heavy.len();
    let mut adj: Vec<Vec<(usize, u8)>> = vec![Vec::new(); n];
    let mut deg = vec![0u32; n];
    let mut order = vec![0usize];
    let mut rest: Vec<usize> = (1..n).collect();
    while !rest.is_empty() {
        let a = order[rng.below(order.len())];
        let ri = rng.below(rest.len());
        let b = rest.remove(ri);
        adj[a].push((b, 1));
        adj[b].push((a, 1));
        deg[a] += 1;
        deg[b] += 1;
        order.push(b);
    }
    let up = 2 + rng.below(4);
    for _ in 0..up {
        let a = rng.below(n);
        if adj[a].is_empty() {
            continue;
        }
        let ei = rng.below(adj[a].len());
        let b = adj[a][ei].0;
        if deg[a] < VAL[heavy[a]] && deg[b] < VAL[heavy[b]] {
            adj[a][ei].1 += 1;
            for e in adj[b].iter_mut() {
                if e.0 == a {
                    e.1 += 1;
                }
            }
            deg[a] += 1;
            deg[b] += 1;
        }
    }
    let mut h = vec![0u32; n];
    for a in 0..n {
        h[a] = VAL[heavy[a]].saturating_sub(deg[a]);
    }
    Graph { el: heavy, adj, h }
}

/// 1-break component count-keys (fixed 10-el order, u64 6-bit packed).
/// H slot = sum of implicit-H over component members (matches JS compCounts1).
fn comp_keys(g: &Graph) -> Vec<u64> {
    let n = g.el.len();
    let mut edges: Vec<(usize, usize)> = Vec::new();
    for a in 0..n {
        for &(b, _) in &g.adj[a] {
            if a < b {
                edges.push((a, b));
            }
        }
    }
    let mut out = Vec::new();
    for &(ea, eb) in &edges {
        let mut seen = vec![false; n];
        for s in 0..n {
            if seen[s] {
                continue;
            }
            let mut cc = [0u32; 10];
            let mut stack = vec![s];
            seen[s] = true;
            while let Some(u) = stack.pop() {
                cc[g.el[u]] += 1;
                cc[1] += g.h[u];
                for &(v, _) in &g.adj[u] {
                    if (u == ea && v == eb) || (u == eb && v == ea) {
                        continue;
                    }
                    if !seen[v] {
                        seen[v] = true;
                        stack.push(v);
                    }
                }
            }
            out.push(pack(&cc));
        }
    }
    out
}

fn pack(cc: &[u32; 10]) -> u64 {
    let mut k: u64 = 0;
    for i in 0..10 {
        k |= ((cc[i] & 63) as u64) << (6 * i);
    }
    k
}
fn comp_masses(g: &Graph) -> Vec<f64> {
    // neutral 1-break component masses (protonation applied by caller)
    let n = g.el.len();
    let mut edges: Vec<(usize, usize)> = Vec::new();
    for a in 0..n {
        for &(b, _) in &g.adj[a] {
            if a < b {
                edges.push((a, b));
            }
        }
    }
    let mut out = Vec::new();
    for &(ea, eb) in &edges {
        let mut seen = vec![false; n];
        for s in 0..n {
            if seen[s] {
                continue;
            }
            let mut m = 0.0;
            let mut mh = 0u32;
            let mut stack = vec![s];
            seen[s] = true;
            while let Some(u) = stack.pop() {
                m += MONO[g.el[u]];
                mh += g.h[u];
                for &(v, _) in &g.adj[u] {
                    if (u == ea && v == eb) || (u == eb && v == ea) {
                        continue;
                    }
                    if !seen[v] {
                        seen[v] = true;
                        stack.push(v);
                    }
                }
            }
            out.push(m + (mh as f64) * HM);
        }
    }
    out
}

fn frag_ions(g: &Graph, ion_win: i32, two_break: bool, rng: &mut Rng) -> Vec<f64> {
    let n = g.el.len();
    let mut edges: Vec<(usize, usize)> = Vec::new();
    for a in 0..n {
        for &(b, _) in &g.adj[a] {
            if a < b {
                edges.push((a, b));
            }
        }
    }
    let comps = |skip: &[(usize, usize)]| -> Vec<f64> {
        let mut seen = vec![false; n];
        let mut out = Vec::new();
        for s in 0..n {
            if seen[s] {
                continue;
            }
            let mut m = 0.0;
            let mut mh = 0u32;
            let mut stack = vec![s];
            seen[s] = true;
            while let Some(u) = stack.pop() {
                m += MONO[g.el[u]];
                mh += g.h[u];
                for &(v, _) in &g.adj[u] {
                    let key = if u < v { (u, v) } else { (v, u) };
                    if skip.contains(&key) {
                        continue;
                    }
                    if !seen[v] {
                        seen[v] = true;
                        stack.push(v);
                    }
                }
            }
            out.push(m + (mh as f64) * HM);
        }
        out
    };
    let mut ions = Vec::new();
    for e in &edges {
        for m in comps(&[*e]) {
            for k in -ion_win..=ion_win {
                ions.push(m + PROTON + (k as f64) * HM);
            }
        }
    }
    if two_break {
        let p = edges.len().min(80);
        for _ in 0..p {
            let a = edges[rng.below(edges.len())];
            let b = edges[rng.below(edges.len())];
            if a == b {
                continue;
            }
            for m in comps(&[a, b]) {
                for k in -ion_win..=ion_win {
                    ions.push(m + PROTON + (k as f64) * HM);
                }
            }
        }
    }
    ions
}

fn explained(ions: &[f64], pmz: &[f64], pit: &[f64], tol: f64) -> f64 {
    let mut e = 0.0;
    let mut t = 0.0;
    for i in 0..pmz.len() {
        t += pit[i];
        for f in ions {
            if (pmz[i] - *f).abs() <= tol {
                e += pit[i];
                break;
            }
        }
    }
    if t > 0.0 {
        e / t
    } else {
        0.0
    }
}

/// Distinct subformula count for one peak (DBE>=0, protonated, tol).
fn subformula_count(counts: &[(usize, u32)], hmax: u32, peak: f64, tol: f64) -> usize {
    let mut keys: Vec<u64> = Vec::new();
    // iterative over elements in formula order
    let mut states: Vec<(usize, [u32; 10], f64)> = vec![(0, [0u32; 10], 0.0)];
    while let Some((i, cc, m)) = states.pop() {
        if i == counts.len() {
            for h in 0..=hmax {
                let mut c2 = cc;
                c2[1] = h;
                if (m + (h as f64) * HM + PROTON - peak).abs() <= tol && dbe_cc(&c2) >= 0.0
                {
                    keys.push(pack(&c2));
                }
            }
            continue;
        }
        let (e, k) = counts[i];
        for nn in 0..=k {
            let mut c2 = cc;
            c2[e] = nn;
            states.push((i + 1, c2, m + (nn as f64) * MONO[e]));
        }
    }
    keys.sort_unstable();
    keys.dedup();
    keys.len()
}

fn subformula_keys(counts: &[(usize, u32)], hmax: u32, peak: f64, tol: f64) -> Vec<u64> {
    let mut keys: Vec<u64> = Vec::new();
    let mut states: Vec<(usize, [u32; 10], f64)> = vec![(0, [0u32; 10], 0.0)];
    while let Some((i, cc, m)) = states.pop() {
        if i == counts.len() {
            for h in 0..=hmax {
                let mut c2 = cc;
                c2[1] = h;
                if (m + (h as f64) * HM + PROTON - peak).abs() <= tol && dbe_cc(&c2) >= 0.0
                {
                    keys.push(pack(&c2));
                }
            }
            continue;
        }
        let (e, k) = counts[i];
        for nn in 0..=k {
            let mut c2 = cc;
            c2[e] = nn;
            states.push((i + 1, c2, m + (nn as f64) * MONO[e]));
        }
    }
    keys.sort_unstable();
    keys.dedup();
    keys
}

struct MolRow {
    mol: String,
    formula: String,
    prec: f64,
    mz: Vec<f64>,
    it: Vec<f64>,
}

fn parse_fixture(path: &str) -> Vec<MolRow> {
    let txt = std::fs::read_to_string(path).expect("fixture readable");
    let mut rows = Vec::new();
    for line in txt.lines() {
        if line.trim().is_empty() {
            continue;
        }
        let mut p = line.splitn(4, '|');
        let mol = p.next().unwrap_or("").to_string();
        let formula = p.next().unwrap_or("").to_string();
        let prec: f64 = p.next().unwrap_or("0").parse().unwrap_or(0.0);
        let rest = p.next().unwrap_or("");
        let mut mz = Vec::new();
        let mut it = Vec::new();
        for pk in rest.split(';') {
            if pk.is_empty() {
                continue;
            }
            let mut q = pk.splitn(2, ',');
            mz.push(q.next().unwrap_or("0").parse().unwrap_or(0.0));
            it.push(q.next().unwrap_or("0").parse().unwrap_or(0.0));
        }
        rows.push(MolRow { mol, formula, prec, mz, it });
    }
    rows
}

fn covers_count(g: &Graph, peak_keys: &[Vec<u64>]) -> usize {
    let comps = comp_keys(g);
    let mut hit = 0;
    for pk in peak_keys {
        for c in &comps {
            if pk.contains(c) {
                hit += 1;
                break;
            }
        }
    }
    hit
}

fn unpack(k: u64) -> [u32; 10] {
    let mut c = [0u32; 10];
    for i in 0..10 {
        c[i] = ((k >> (6 * i)) & 63) as u32;
    }
    c
}

/// Merge-constructor (piece 2): build TOWARD peaks. Take subformula blocks from
/// top-3 peaks (random fitting candidates, 20 tries each), realize each as a
/// random tree, connect blocks + leftover atoms (valence-respecting, 20 tries;
/// leftovers stay disconnected if no valence — allowed, salts exist), H-fill.
fn merge_graph(counts: &[(usize, u32)], peak_keys: &[Vec<u64>], rng: &mut Rng) -> Graph {
    let mut budget = [0u32; 10];
    for &(e, k) in counts {
        budget[e] = k;
    }
    let mut blocks: Vec<[u32; 10]> = Vec::new();
    for pk in peak_keys.iter().take(3) {
        if pk.is_empty() {
            continue;
        }
        let mut chosen: Option<[u32; 10]> = None;
        for _ in 0..20 {
            let c = unpack(pk[rng.below(pk.len())]);
            let mut ok = true;
            for i in 0..10 {
                if i == 1 {
                    continue;
                }
                if c[i] > budget[i] {
                    ok = false;
                    break;
                }
            }
            if ok {
                chosen = Some(c);
                break;
            }
        }
        if let Some(c) = chosen {
            for i in 0..10 {
                if i != 1 {
                    budget[i] -= c[i];
                }
            }
            blocks.push(c);
        }
    }
    let mut el: Vec<usize> = Vec::new();
    let mut adj: Vec<Vec<(usize, u8)>> = Vec::new();
    let mut deg: Vec<u32> = Vec::new();
    let mut starts: Vec<usize> = Vec::new();
    for b in &blocks {
        starts.push(el.len());
        for i in 0..10 {
            if i == 1 {
                continue;
            }
            for _ in 0..b[i] {
                el.push(i);
                adj.push(Vec::new());
                deg.push(0);
            }
        }
        let s = starts[starts.len() - 1];
        let e = el.len();
        if e - s > 1 {
            let mut order = vec![s];
            let mut rest: Vec<usize> = (s + 1..e).collect();
            while !rest.is_empty() {
                let a = order[rng.below(order.len())];
                let ri = rng.below(rest.len());
                let bb = rest.remove(ri);
                adj[a].push((bb, 1));
                adj[bb].push((a, 1));
                deg[a] += 1;
                deg[bb] += 1;
                order.push(bb);
            }
        }
    }
    // leftover heavy atoms
    for i in 0..10 {
        if i == 1 {
            continue;
        }
        while budget[i] > 0 {
            el.push(i);
            adj.push(Vec::new());
            deg.push(0);
            budget[i] -= 1;
        }
    }
    // connect: each block after the first attaches one atom to an earlier atom
    for bi in 1..starts.len() {
        let s = starts[bi];
        let e = if bi + 1 < starts.len() { starts[bi + 1] } else { el.len() };
        if s >= e {
            continue;
        }
        for _ in 0..20 {
            let a = s + rng.below(e - s);
            let b = rng.below(s);
            if deg[a] < VAL[el[a]] && deg[b] < VAL[el[b]] {
                adj[a].push((b, 1));
                adj[b].push((a, 1));
                deg[a] += 1;
                deg[b] += 1;
                break;
            }
        }
    }
    // leftover atoms: attach every still-unattached singleton (single-atom blocks,
    // leftover atoms) to a random earlier atom with free valence.
    for idx in 1..el.len() {
        if deg[idx] > 0 {
            continue;
        }
        // only truly unattached atoms (single-atom blocks, leftovers)
        let mut in_multi = false;
        for bi in 0..starts.len() {
            let s = starts[bi];
            let e = if bi + 1 < starts.len() { starts[bi + 1] } else { el.len() };
            if idx >= s && idx < e && e - s > 1 {
                in_multi = true;
                break;
            }
        }
        if in_multi {
            continue;
        }
        for _ in 0..20 {
            let a = rng.below(idx.max(1));
            if a == idx {
                continue;
            }
            if deg[a] < VAL[el[a]] && deg[idx] < VAL[el[idx]] {
                adj[a].push((idx, 1));
                adj[idx].push((a, 1));
                deg[a] += 1;
                deg[idx] += 1;
                break;
            }
        }
    }
    let h: Vec<u32> = (0..el.len()).map(|a| VAL[el[a]].saturating_sub(deg[a])).collect();
    Graph { el, adj, h }
}

/// One seeded-construction graph (rejection sampler toward peak_keys).
fn sample_seed(counts: &[(usize, u32)], peak_keys: &[Vec<u64>], need: usize, rng: &mut Rng) -> Graph {
    let mut gsel: Option<Graph> = None;
    for att in 0..200 {
        let cand = gen_graph(counts, rng);
        let c = covers_count(&cand, peak_keys);
        if c >= need {
            gsel = Some(cand);
            break;
        }
        if c > 0 && gsel.is_none() {
            gsel = Some(cand.clone());
        }
        if att == 199 {
            gsel = Some(cand);
        }
    }
    gsel.unwrap_or_else(|| gen_graph(counts, rng))
}

fn score_graph(g: &Graph, pmz: &[f64], pit: &[f64], shmz: &[f64], rng: &mut Rng) -> (f64, f64) {
    let ions = frag_ions(g, 2, true, rng);
    (explained(&ions, pmz, pit, 0.05), explained(&ions, shmz, pit, 0.05))
}

/// Fingerprint: sorted 1-break protonated component masses rounded to 0.01.
fn fingerprint(g: &Graph) -> Vec<i64> {
    let mut v: Vec<i64> = comp_masses(g).iter().map(|m| (m * 100.0).round() as i64).collect();
    v.sort_unstable();
    v.dedup();
    v
}

fn jaccard(a: &[i64], b: &[i64]) -> f64 {
    let (mut i, mut j, mut inter) = (0usize, 0usize, 0usize);
    while i < a.len() && j < b.len() {
        if a[i] == b[j] {
            inter += 1;
            i += 1;
            j += 1;
        } else if a[i] < b[j] {
            i += 1;
        } else {
            j += 1;
        }
    }
    let u = a.len() + b.len() - inter;
    if u == 0 {
        1.0
    } else {
        inter as f64 / u as f64
    }
}

/// Rewire mutation: remove one random edge, reconnect across the split.
fn mutate_graph(g: &Graph, rng: &mut Rng) -> Graph {
    let n = g.el.len();
    let mut edges: Vec<(usize, usize)> = Vec::new();
    for a in 0..n {
        for &(b, _) in &g.adj[a] {
            if a < b {
                edges.push((a, b));
            }
        }
    }
    if edges.is_empty() {
        return Graph { el: g.el.clone(), adj: g.adj.clone(), h: g.h.clone() };
    }
    let (ea, eb) = edges[rng.below(edges.len())];
    let mut adj: Vec<Vec<(usize, u8)>> = g.adj.clone();
    adj[ea].retain(|&(x, _)| x != eb);
    adj[eb].retain(|&(x, _)| x != ea);
    // components from ea side
    let mut seen = vec![false; n];
    let mut st = vec![ea];
    seen[ea] = true;
    while let Some(u) = st.pop() {
        for &(v, _) in &adj[u] {
            if !seen[v] {
                seen[v] = true;
                st.push(v);
            }
        }
    }
    if seen[eb] {
        // still connected (multi-edge) — just drop the removed bond
        let mut deg = vec![0u32; n];
        for a in 0..n {
            deg[a] = adj[a].len() as u32;
        }
        let h: Vec<u32> = (0..n).map(|a| VAL[g.el[a]].saturating_sub(deg[a])).collect();
        return Graph { el: g.el.clone(), adj, h };
    }
    for _ in 0..20 {
        let a = rng.below(n);
        let b = rng.below(n);
        if seen[a] == seen[b] {
            continue;
        }
        let da = adj[a].len() as u32;
        let db = adj[b].len() as u32;
        if da < VAL[g.el[a]] && db < VAL[g.el[b]] {
            adj[a].push((b, 1));
            adj[b].push((a, 1));
            break;
        }
    }
    let mut deg = vec![0u32; n];
    for a in 0..n {
        deg[a] = adj[a].len() as u32;
    }
    let h: Vec<u32> = (0..n).map(|a| VAL[g.el[a]].saturating_sub(deg[a])).collect();
    Graph { el: g.el.clone(), adj, h }
}

/// QD-evo trial for one mol. init_merge=true: merge init + merge immigration.
/// Returns (finalBest, finalMean, uniq, gen90toFinal, initMean).
fn qd_run(
    counts: &[(usize, u32)],
    peak_keys: &[Vec<u64>],
    need: usize,
    pmz: &[f64],
    pit: &[f64],
    init_merge: bool,
    rng: &mut Rng,
) -> (f64, f64, f64, usize, f64) {
    const POP: usize = 48;
    const GEN: usize = 20;
    const ELITE: usize = 8;
    let fresh = |rng: &mut Rng| -> Graph {
        if init_merge {
            merge_graph(counts, peak_keys, rng)
        } else {
            sample_seed(counts, peak_keys, need, rng)
        }
    };
    let mut pop: Vec<Graph> = (0..POP).map(|_| fresh(rng)).collect();
    let mut archive: Vec<Vec<i64>> = Vec::new();
    let fit = |g: &Graph, rng: &mut Rng| -> f64 {
        let ions = frag_ions(g, 2, true, rng);
        explained(&ions, pmz, pit, 0.05)
    };
    let mut best_ever = 0.0f64;
    let mut final_mean = 0.0;
    let mut means: Vec<f64> = Vec::new();
    let mut init_mean = 0.0;
    for _gen in 0..GEN {
        let mut scored: Vec<(f64, usize)> = Vec::new();
        let mut fs: Vec<f64> = Vec::new();
        for (i, g) in pop.iter().enumerate() {
            let f = fit(g, rng);
            fs.push(f);
            scored.push((f, i));
            if f > best_ever {
                best_ever = f;
            }
        }
        let mean = fs.iter().sum::<f64>() / (fs.len() as f64);
        final_mean = mean;
        if _gen == 0 {
            init_mean = mean;
        }
        means.push(mean);
        // novelty vs archive+pop fingerprints
        let fps: Vec<Vec<i64>> = pop.iter().map(fingerprint).collect();
        let mut pool: Vec<Vec<i64>> = archive.clone();
        pool.extend(fps.clone());
        let mut nov = vec![0.0f64; POP];
        for i in 0..POP {
            let mut ds: Vec<f64> = pool.iter().map(|q| 1.0 - jaccard(&fps[i], q)).collect();
            ds.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let k = ds.len().min(8);
            nov[i] = ds.iter().take(k).sum::<f64>() / (k.max(1) as f64);
        }
        // next gen: elite by fitness, tournament on fitness+0.1*novelty, 50% fresh
        scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
        let mut next: Vec<Graph> = Vec::new();
        for k in 0..ELITE {
            let gi = scored[k].1;
            next.push(Graph { el: pop[gi].el.clone(), adj: pop[gi].adj.clone(), h: pop[gi].h.clone() });
        }
        while next.len() < POP / 2 + ELITE / 2 {
            let mut bi = rng.below(POP);
            for _ in 0..2 {
                let ci = rng.below(POP);
                let sb = scored.iter().find(|s| s.1 == bi).unwrap().0 + 0.1 * nov[bi];
                let sc = scored.iter().find(|s| s.1 == ci).unwrap().0 + 0.1 * nov[ci];
                if sc > sb {
                    bi = ci;
                }
            }
            let child = mutate_graph(&pop[bi], rng);
            next.push(child);
        }
        while next.len() < POP {
            next.push(fresh(rng));
        }
        pop = next;
        for f in fps {
            archive.push(f);
        }
        if archive.len() > 2000 {
            let drop = archive.len() - 2000;
            archive.drain(0..drop);
        }
    }
    // gen90 vs FINAL best (post-hoc, non-ratcheting): first gen reaching 90%.
    let thr = 0.9 * best_ever;
    let mut gen90 = GEN;
    for (gi, m) in means.iter().enumerate() {
        if best_ever > 0.0 && *m >= thr {
            gen90 = gi;
            break;
        }
    }
    // uniqueness: 1 - mean pairwise jaccard of final pop
    let fps: Vec<Vec<i64>> = pop.iter().map(fingerprint).collect();
    let (mut acc, mut cnt) = (0.0, 0usize);
    for i in 0..POP {
        for j in (i + 1)..POP {
            acc += jaccard(&fps[i], &fps[j]);
            cnt += 1;
        }
    }
    let uniq = if cnt > 0 { 1.0 - acc / (cnt as f64) } else { 1.0 };
    (best_ever, final_mean, uniq, gen90, init_mean)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 7 || (args[1] != "calib" && args[1] != "merge" && args[1] != "qd") {
        eprintln!("usage: seedcon <calib|merge|qd> <fixture> <sliceA> <sliceB> <seed> <ng>");
        std::process::exit(2);
    }
    let task = args[1].clone();
    let fixture = args[2].clone();
    let sa: usize = args[3].parse().unwrap();
    let sb: usize = args[4].parse().unwrap();
    let seed0: u32 = args[5].parse().unwrap();
    let ng: usize = args[6].parse().unwrap();
    let mut rng = Rng(seed0);
    let all = parse_fixture(&fixture);
    let rows = &all[sa.min(all.len())..sb.min(all.len())];
    if task == "calib" {
        println!("mol\tformula\tnPk\ttot\tmin\tmed\tseed_sep\trand_sep\tlift\tseed_top\trand_top");
    } else if task == "qd" {
        println!("mol\tformula\tnPk\tmBest\tmMean\tmUniq\tmGen90\tmInit\trBest\trMean\trUniq\trGen90\trInit");
    } else {
        println!("mol\tformula\tnPk\tmerge_sep\tmerge_top\tmerge_ms\tseed_sep\tseed_top\tseed_ms");
    }
    let mut lifts: Vec<f64> = Vec::new();
    let (mut mseed, mut mrand, mut mmerge) = (0.0, 0.0, 0.0);
    let (mut tmerge, mut tseed) = (0u128, 0u128);
    let (mut pos, mut neg) = (0, 0);
    let (mut qm, mut qr, mut qum, mut qur, mut qgm, mut qgr) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    for r in rows {
        let counts = parse_f(&r.formula);
        let hm = h_max(&r.formula);
        let (pmz, pit) = clean(&r.mz, &r.it, r.prec);
        let shmz: Vec<f64> = pmz.iter().map(|v| v + (rng.f64() - 0.5) * 40.0).collect();
        // (intensity, mz): top-5 by INTENSITY desc (JS byI=[it,mz] order; mz-sort here was a port bug)
        let mut byi: Vec<(f64, f64)> = pit.iter().cloned().zip(pmz.iter().cloned()).collect();
        byi.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
        let top: Vec<f64> = byi.iter().take(5).map(|p| p.1).collect();
        let cnts: Vec<usize> = top.iter().map(|p| subformula_count(&counts, hm, *p, 0.05)).collect();
        let tot: usize = cnts.iter().sum();
        let mut srt = cnts.clone();
        srt.sort_unstable();
        let (mn, med) = if srt.is_empty() {
            (0, 0)
        } else {
            (srt[0], srt[(srt.len() - 1) >> 1])
        };
        let peak_keys: Vec<Vec<u64>> =
            top.iter().map(|p| subformula_keys(&counts, hm, *p, 0.05)).collect();
        let need = peak_keys.len().min(2);
        if task == "qd" {
            let (mb, mm, mu, mg, mi) = qd_run(&counts, &peak_keys, need, &pmz, &pit, true, &mut rng);
            let (rb, rm, ru, rg, ri) = qd_run(&counts, &peak_keys, need, &pmz, &pit, false, &mut rng);
            qm += mm;
            qr += rm;
            qum += mu;
            qur += ru;
            qgm += mg as f64;
            qgr += rg as f64;
            println!(
                "{}\t{}\t{}\t{:.4}\t{:.4}\t{:.3}\t{}\t{:.4}\t{:.4}\t{:.4}\t{:.3}\t{}\t{:.4}",
                r.mol, r.formula, pmz.len(), mb, mm, mu, mg, mi, rb, rm, ru, rg, ri
            );
            continue;
        }
        if task == "merge" {
            let t0 = std::time::Instant::now();
            let (mut sms, mut cms, mut bms) = (0.0, 0.0, 0.0);
            for _ in 0..ng {
                let g = merge_graph(&counts, &peak_keys, &mut rng);
                let (s, c) = score_graph(&g, &pmz, &pit, &shmz, &mut rng);
                sms += s;
                cms += c;
                if s > bms {
                    bms = s;
                }
            }
            let mms = t0.elapsed().as_millis();
            let t1 = std::time::Instant::now();
            let (mut ss, mut cs, mut bs) = (0.0, 0.0, 0.0);
            for _ in 0..ng {
                let g = sample_seed(&counts, &peak_keys, need, &mut rng);
                let (s, c) = score_graph(&g, &pmz, &pit, &shmz, &mut rng);
                ss += s;
                cs += c;
                if s > bs {
                    bs = s;
                }
            }
            let sms2 = t1.elapsed().as_millis();
            let sepm = (sms - cms) / (ng as f64);
            let seps = (ss - cs) / (ng as f64);
            mmerge += sepm;
            mseed += seps;
            tmerge += mms;
            tseed += sms2;
            println!(
                "{}\t{}\t{}\t{:.4}\t{:.4}\t{}\t{:.4}\t{:.4}\t{}",
                r.mol, r.formula, pmz.len(), sepm, bms, mms, seps, bs, sms2
            );
            continue;
        }
        let (mut ss, mut cs, mut bs) = (0.0, 0.0, 0.0);
        let (mut sr2, mut cr2, mut br2) = (0.0, 0.0, 0.0);
        for _ in 0..ng {
            let g = sample_seed(&counts, &peak_keys, need, &mut rng);
            let (s, c) = score_graph(&g, &pmz, &pit, &shmz, &mut rng);
            ss += s;
            cs += c;
            if s > bs {
                bs = s;
            }
            let gr = gen_graph(&counts, &mut rng);
            let (s2, c2) = score_graph(&gr, &pmz, &pit, &shmz, &mut rng);
            sr2 += s2;
            cr2 += c2;
            if s2 > br2 {
                br2 = s2;
            }
        }
        let seps = (ss - cs) / (ng as f64);
        let sepr = (sr2 - cr2) / (ng as f64);
        let lift = seps - sepr;
        lifts.push(lift);
        mseed += seps;
        mrand += sepr;
        if lift > 0.005 {
            pos += 1;
        }
        if lift < -0.005 {
            neg += 1;
        }
        println!(
            "{}\t{}\t{}\t{}\t{}\t{}\t{:.4}\t{:.4}\t{:+.4}\t{:.4}\t{:.4}",
            r.mol, r.formula, pmz.len(), tot, mn, med, seps, sepr, lift, bs, br2
        );
    }
    let n = rows.len() as f64;
    if task == "qd" {
        println!(
            "SUMMARY n={} meanMergeMean={:.4} meanRandMean={:.4} meanMergeUniq={:.3} meanRandUniq={:.3} meanMergeGen90={:.1} meanRandGen90={:.1}",
            rows.len(),
            qm / n,
            qr / n,
            qum / n,
            qur / n,
            qgm / n,
            qgr / n
        );
    } else if task == "merge" {
        println!(
            "SUMMARY n={} meanMerge={:.4} meanSeed={:.4} mergeMs={} seedMs={}",
            rows.len(),
            mmerge / n,
            mseed / n,
            tmerge,
            tseed
        );
    } else {
        println!(
            "SUMMARY n={} meanSeed={:.4} meanRand={:.4} meanLift={:.4} pos={} neg={}",
            rows.len(),
            mseed / n,
            mrand / n,
            (mseed - mrand) / n,
            pos,
            neg
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn parity_dbe() {
        assert_eq!(dbe(&parse_f("C18H14N0O9"), 14), 12.0);
        assert_eq!(dbe(&parse_f("C8H19N1O10"), 19), 0.0);
        assert_eq!(dbe(&parse_f("C16H26N2O3"), 26), 5.0);
    }
    #[test]
    fn parity_subformula_counts() {
        let cases = [
            ("C18H14N0O9", [180.965f64, 130.078, 167.082, 129.071, 102.047], [6usize, 4, 7, 4, 4]),
            ("C8H19N1O10", [159.013f64, 100.076, 203.039, 161.01, 185.028], [10usize, 7, 9, 9, 11]),
            ("C16H26N2O3", [91.055f64, 121.066, 77.039, 78.047, 106.042], [12usize, 11, 11, 9, 12]),
        ];
        for (f, peaks, want) in cases {
            let counts = parse_f(f);
            let hm = h_max(f);
            for (i, p) in peaks.iter().enumerate() {
                assert_eq!(subformula_count(&counts, hm, *p, 0.05), want[i], "{} peak {}", f, p);
            }
        }
    }
    #[test]
    fn top5_by_intensity() {
        // pins the (intensity, mz) convention: top-5 must be the most INTENSE,
        // not the highest-m/z (regression: mz-sort port bug gave tot=0).
        let pmz = vec![100.0, 200.0, 300.0, 400.0];
        let pit = vec![0.1, 0.9, 0.5, 0.3];
        let mut byi: Vec<(f64, f64)> = pit.iter().cloned().zip(pmz.iter().cloned()).collect();
        byi.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
        let top: Vec<f64> = byi.iter().take(5).map(|p| p.1).collect();
        assert_eq!(top, vec![200.0, 300.0, 400.0, 100.0]);
    }
    #[test]
    fn hmax_parse() {
        assert_eq!(h_max("C18H14N0O9"), 14);
        assert_eq!(h_max("C8H19N1O10"), 19);
        assert_eq!(h_max("C6H12O6"), 12);
    }
}
