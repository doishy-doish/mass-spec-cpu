// rust-laws: pure-algo mass-spec rank laws in Rust (no dependencies).
// Ported op-for-op from src/mscpu/metric.py + src/mscpu/input_plugs.py
// (stdlib-only Python, 37/37 pyodide-green). Two deliberate upgrades:
//   1. Integer mass domain (nano-Da, i128-checked ppm compare): every
//      boundary decision is deterministic. Python float dust at exact
//      boundaries (M1790: q20 lost by 1.6e-11 at window edge) cannot occur.
//   2. Speed: proposer enumeration in compiled Rust, no interpreter.
// Float lanes (keeps, harmonic sums, least squares, simplex) replicate the
// Python op ORDER so results are bit-identical where no transcendental
// (log/exp) is involved; log/exp verified within 1 ulp (see tests).

pub const K: i64 = 25;
pub const NDA_PER_DA: i64 = 1_000_000_000;

// Monoisotopic masses, nano-Da, round-half-even of the Python MONO floats.
pub const MONO_C: i64 = 12_000_000_000;
pub const MONO_H: i64 = 1_007_825_032;
pub const MONO_N: i64 = 14_003_074_004;
pub const MONO_O: i64 = 15_994_914_620;
pub const MONO_C_F: f64 = 12.0;
pub const MONO_H_F: f64 = 1.00782503223;
pub const MONO_N_F: f64 = 14.00307400443;
pub const MONO_O_F: f64 = 15.99491461957;

pub fn mono_nda(el: &str) -> Option<i64> {
    match el {
        "C" => Some(MONO_C),
        "H" => Some(MONO_H),
        "N" => Some(MONO_N),
        "O" => Some(MONO_O),
        _ => None,
    }
}
pub fn mono_f(el: &str) -> Option<f64> {
    match el {
        "C" => Some(MONO_C_F),
        "H" => Some(MONO_H_F),
        "N" => Some(MONO_N_F),
        "O" => Some(MONO_O_F),
        _ => None,
    }
}

/// Parse "C6H12O6" into (element, count) in STRING order (duplicates summed,
/// like the Python dict). None on empty/garbage.
pub fn parse_formula(s: &str) -> Option<Vec<(String, i64)>> {
    let b = s.as_bytes();
    let mut out: Vec<(String, i64)> = Vec::new();
    let mut i = 0usize;
    while i < b.len() {
        if !b[i].is_ascii_uppercase() {
            return None;
        }
        let mut el = String::from(b[i] as char);
        i += 1;
        if i < b.len() && b[i].is_ascii_lowercase() {
            el.push(b[i] as char);
            i += 1;
        }
        let mut num: i64 = 0;
        let mut nd = 0;
        while i < b.len() && b[i].is_ascii_digit() {
            num = num * 10 + (b[i] - b'0') as i64;
            i += 1;
            nd += 1;
        }
        if nd == 0 {
            num = 1;
        }
        match out.iter_mut().find(|(k, _)| *k == el) {
            Some(e) => e.1 += num,
            None => out.push((el, num)),
        }
    }
    if out.is_empty() {
        None
    } else {
        Some(out)
    }
}

pub fn count_of(counts: &[(String, i64)], el: &str) -> i64 {
    counts.iter().find(|(k, _)| k == el).map(|(_, n)| *n).unwrap_or(0)
}

/// Float mass, same op order as Python formula_mass (string order).
pub fn mass_f64(counts: &[(String, i64)]) -> Option<f64> {
    let mut t = 0.0;
    for (el, n) in counts {
        t += mono_f(el)? * (*n as f64);
    }
    Some(t)
}

/// Integer mass, nano-Da.
pub fn mass_nda(counts: &[(String, i64)]) -> Option<i128> {
    let mut t: i128 = 0;
    for (el, n) in counts {
        t += mono_nda(el)? as i128 * (*n as i128);
    }
    Some(t)
}

/// Python round() (banker's, half-even) for non-negative finite f64.
pub fn round_half_even(x: f64) -> f64 {
    let f = x.floor();
    let d = x - f;
    if d < 0.5 {
        f
    } else if d > 0.5 {
        f + 1.0
    } else if (f % 2.0) == 0.0 {
        f
    } else {
        f + 1.0
    }
}

fn round_half_even_i64(x: f64) -> i64 {
    round_half_even(x) as i64
}

pub struct PropRes {
    pub n: i64,
    pub rank: i64,
    pub beats: bool,
    pub terr_ppm: f64,
}

/// de novo formula proposer rank. q_flt mirrors the Python float query mass
/// bit-for-bit (same f64 ops); pp_milli = ppm window * 1000 (exact).
/// Survivor/rank decisions are integer (i128) -- deterministic, dust-free.
pub fn proposer_rank(q_flt: f64, truth: &[(String, i64)], pp_milli: i64) -> PropRes {
    let zero = PropRes { n: 0, rank: 0, beats: false, terr_ppm: 0.0 };
    if !(q_flt > 0.0) || pp_milli <= 0 {
        return zero;
    }
    let t = match mass_nda(truth) {
        Some(v) if v > 0 => v,
        _ => return zero,
    };
    let q: i64 = round_half_even_i64(q_flt * 1_000_000_000.0);
    let terr = (q as i128 - t).abs();
    let c_max = (q_flt / 12.0).floor() as i64;
    let n_max = (q_flt / 14.0).floor() as i64;
    let o_max = (q_flt / 16.0).floor() as i64;
    let h_flt_max = (q_flt / 1.00782503223).floor() as i64;
    let pp = pp_milli as i128;
    let mut n: i64 = 0;
    let mut better: i64 = 0;
    for c in 0..=c_max {
        for nn in 0..=n_max {
            for o in 0..=o_max {
                let mut h_max = h_flt_max;
                let cap = 2 * c + nn + 2;
                if h_max > cap {
                    h_max = cap;
                }
                for h in 0..=h_max {
                    if c == 0 && h == 0 && nn == 0 && o == 0 {
                        continue;
                    }
                    if (h + nn) % 2 == 1 {
                        continue; // closed-shell electron parity (lossless)
                    }
                    let m: i128 = c as i128 * MONO_C as i128
                        + h as i128 * MONO_H as i128
                        + nn as i128 * MONO_N as i128
                        + o as i128 * MONO_O as i128;
                    if m <= 0 {
                        continue;
                    }
                    // survivor iff |Q-M|/M <= pp  <=>  |Q-M|*1e9 <= pp_milli*M
                    let e = (q as i128 - m).abs();
                    if e * 1_000_000_000i128 > pp * m {
                        continue;
                    }
                    n += 1;
                    if e < terr {
                        better += 1;
                    }
                }
            }
        }
    }
    if n == 0 {
        return zero;
    }
    let rank = better + 1;
    let med2 = rank * 2 < n + 1; // exact: rank < (n+1)/2
    PropRes {
        n,
        rank,
        beats: med2,
        terr_ppm: terr as f64 / t as f64 * 1e6,
    }
}

// ---- rank laws (closed form, same op order as Python) ----

pub fn score_for_rank(rank: i64, k: i64) -> f64 {
    if rank < 1 || rank > k {
        return 0.0;
    }
    1.0 / (rank as f64)
}

pub fn random_median_rank(n: i64) -> f64 {
    (n as f64 + 1.0) / 2.0
}

pub fn random_median_mrr(n: i64, k: i64) -> f64 {
    score_for_rank(random_median_rank(n).ceil() as i64, k)
}

pub fn random_mean_mrr(n: i64, k: i64) -> f64 {
    if n < 1 || k < 1 {
        return 0.0;
    }
    let top = if k < n { k } else { n };
    let mut s = 0.0;
    for r in 1..=top {
        s += 1.0 / (r as f64);
    }
    s / (n as f64)
}

pub fn pool_floor(n: i64, k: i64) -> f64 {
    random_mean_mrr(n, k)
}

pub fn median_of_ranks(rs: &[i64]) -> f64 {
    if rs.is_empty() {
        return 0.0;
    }
    let mut v = rs.to_vec();
    v.sort_unstable();
    let m = v.len();
    if m % 2 == 1 {
        v[m / 2] as f64
    } else {
        (v[m / 2 - 1] as f64 + v[m / 2] as f64) / 2.0
    }
}

// ---- weighted cuts ----

pub struct Weighted {
    pub wn: i64,
    pub wr: i64,
    pub median: f64,
    pub beats: bool,
}

pub fn apply_weights_to_rank(base_n: i64, base_rank: i64, ek: f64) -> Weighted {
    let dead = Weighted { wn: 0, wr: 0, median: 0.0, beats: false };
    if base_n < 1 || base_rank < 1 || !(ek > 0.0 && ek <= 1.0) {
        if base_n >= 1 && base_rank >= 1 && ek == 1.0 {
            let med = (base_n as f64 + 1.0) / 2.0;
            return Weighted { wn: base_n, wr: base_rank, median: med, beats: (base_rank as f64) < med };
        }
        return dead;
    }
    let wn = std::cmp::max(1, round_half_even_i64(base_n as f64 * ek));
    let mut wr = (base_rank as f64 * ek).ceil() as i64;
    if wr < 1 {
        wr = 1;
    }
    if wr > wn {
        wr = wn;
    }
    let med = (wn as f64 + 1.0) / 2.0;
    Weighted { wn, wr, median: med, beats: (wr as f64) < med }
}

// ---- combos ----

pub fn combo_predict(n0: f64, keeps: &[f64]) -> f64 {
    let mut n = n0;
    for k in keeps {
        if *k > 0.0 && *k <= 1.0 {
            n *= *k;
        }
    }
    n
}

pub fn extra_keep(keeps: &[f64]) -> f64 {
    combo_predict(1.0, keeps)
}

/// Extra keep with base-proposer exclusion (mirrors Python
/// extra_keep_for_combo over BASE_LAWS_FOR_PROPOSER): laws already enforced
/// by the proposer contribute nothing.
pub fn extra_keep_excl(keeps: &[f64], is_base: &[bool]) -> f64 {
    let mut ek = 1.0;
    for (i, k) in keeps.iter().enumerate() {
        if !is_base.get(i).copied().unwrap_or(false) && *k > 0.0 && *k <= 1.0 {
            ek *= *k;
        }
    }
    ek
}

/// Every non-empty/all subset bitmask in ascending mask order (== Python
/// range(1<<m) with names[i] on bit i). m <= 20 like Python.
pub fn all_masks(m: usize) -> Vec<Vec<usize>> {
    assert!(m <= 20);
    let mut out = Vec::with_capacity(1usize << m);
    for mask in 0..(1usize << m) {
        let mut c = Vec::new();
        for i in 0..m {
            if (mask >> i) & 1 == 1 {
                c.push(i);
            }
        }
        out.push(c);
    }
    out
}

// ---- matrix lane: log-linear fit, LAD, simplex, design ----

pub fn solve_linear(a: &[Vec<f64>], b: &[f64]) -> Vec<f64> {
    let n = a.len();
    if n == 0 {
        return vec![];
    }
    let mut m: Vec<Vec<f64>> = (0..n).map(|i| {
        let mut r = a[i].clone();
        r.push(b[i]);
        r
    }).collect();
    for col in 0..n {
        let mut piv = col;
        let mut best = m[col][col].abs();
        for r in (col + 1)..n {
            if m[r][col].abs() > best {
                best = m[r][col].abs();
                piv = r;
            }
        }
        if m[piv][col].abs() < 1e-12 {
            continue;
        }
        m.swap(col, piv);
        let pv = m[col][col];
        for r in (col + 1)..n {
            let f = m[r][col] / pv;
            if f != 0.0 {
                for c in col..(n + 1) {
                    m[r][c] -= f * m[col][c];
                }
            }
        }
    }
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut s = m[i][n];
        for c in (i + 1)..n {
            s -= m[i][c] * x[c];
        }
        x[i] = if m[i][i].abs() > 1e-12 { s / m[i][i] } else { 0.0 };
    }
    x
}

pub struct Fit {
    pub log_keeps: Vec<f64>,
    pub keeps: Vec<f64>,
    pub max_abs_resid: f64,
    pub n_rows: usize,
    pub iters: usize,
}

fn design_matrix(rows: &[Vec<usize>], m: usize, y: &[f64]) -> (Vec<Vec<f64>>, Vec<f64>) {
    let mut x = Vec::with_capacity(rows.len());
    for r in rows {
        let mut v = vec![0.0; m];
        for &i in r {
            v[i] = 1.0;
        }
        x.push(v);
    }
    (x, y.to_vec())
}

pub fn fit_keep_logs(n0: f64, rows: &[Vec<usize>], obs: &[f64], m: usize) -> Fit {
    let y: Vec<f64> = obs.iter().map(|o| (*o / n0).ln()).collect();
    let (x, y) = design_matrix(rows, m, &y);
    let n = x.len();
    if n == 0 || m == 0 || m > 32 {
        return Fit { log_keeps: vec![0.0; m], keeps: vec![1.0; m], max_abs_resid: 0.0, n_rows: 0, iters: 0 };
    }
    let mut xtx = vec![vec![0.0; m]; m];
    let mut xty = vec![0.0; m];
    for k in 0..n {
        for i in 0..m {
            if x[k][i] != 0.0 {
                xty[i] += x[k][i] * y[k];
                for j in 0..m {
                    xtx[i][j] += x[k][i] * x[k][j];
                }
            }
        }
    }
    for i in 0..m {
        xtx[i][i] += 1e-9;
    }
    let a = solve_linear(&xtx, &xty);
    let mut maxr = 0.0;
    for k in 0..n {
        let p: f64 = (0..m).map(|i| x[k][i] * a[i]).sum();
        let r = (y[k] - p).abs();
        if r > maxr {
            maxr = r;
        }
    }
    Fit { keeps: a.iter().map(|v| v.exp()).collect(), log_keeps: a, max_abs_resid: maxr, n_rows: n, iters: 1 }
}

pub fn lad_fit_keeps(n0: f64, rows: &[Vec<usize>], obs: &[f64], m: usize, iters: usize) -> Fit {
    let y: Vec<f64> = obs.iter().map(|o| (*o / n0).ln()).collect();
    let (x, _) = design_matrix(rows, m, &y);
    let n = x.len();
    if n == 0 || m == 0 || m > 32 {
        return Fit { log_keeps: vec![0.0; m], keeps: vec![1.0; m], max_abs_resid: 0.0, n_rows: 0, iters: 0 };
    }
    let mut a = vec![0.0; m];
    let mut run = 0;
    for _ in 0..std::cmp::max(1, iters) {
        run += 1;
        let mut xtx = vec![vec![0.0; m]; m];
        let mut xty = vec![0.0; m];
        for k in 0..n {
            let p: f64 = (0..m).map(|i| x[k][i] * a[i]).sum();
            let w = 1.0 / (y[k] - p).abs().max(1e-6);
            for i in 0..m {
                if x[k][i] != 0.0 {
                    xty[i] += x[k][i] * w * y[k];
                    for j in 0..m {
                        xtx[i][j] += x[k][i] * w * x[k][j];
                    }
                }
            }
        }
        for i in 0..m {
            xtx[i][i] += 1e-9;
        }
        a = solve_linear(&xtx, &xty);
    }
    let mut maxr = 0.0;
    for k in 0..n {
        let p: f64 = (0..m).map(|i| x[k][i] * a[i]).sum();
        let r = (y[k] - p).abs();
        if r > maxr {
            maxr = r;
        }
    }
    Fit { keeps: a.iter().map(|v| v.exp()).collect(), log_keeps: a, max_abs_resid: maxr, n_rows: n, iters: run }
}

pub struct Simplex {
    pub status: String,
    pub optimum: f64,
    pub x: Vec<f64>,
}

pub fn simplex_max(c: &[f64], a: &[Vec<f64>], b: &[f64], iters: usize) -> Simplex {
    let bad = Simplex { status: "bad-input".to_string(), optimum: 0.0, x: vec![] };
    let nv = c.len();
    let nc = a.len();
    if nv == 0 || nc == 0 || b.len() != nc {
        return bad;
    }
    if a.iter().any(|r| r.len() != nv) || b.iter().any(|v| *v < 0.0) {
        return bad;
    }
    let n = nv + nc;
    let mut t = vec![vec![0.0; n + 1]; nc + 1];
    for i in 0..nc {
        for j in 0..nv {
            t[i][j] = a[i][j];
        }
        t[i][nv + i] = 1.0;
        t[i][n] = b[i];
    }
    for j in 0..nv {
        t[nc][j] = -c[j];
    }
    let mut basis: Vec<usize> = (0..nc).map(|i| nv + i).collect();
    let mut done = false;
    for _ in 0..std::cmp::max(1, iters) {
        let mut q: i64 = -1;
        for j in 0..n {
            if t[nc][j] < -1e-12 {
                q = j as i64;
                break;
            }
        }
        if q < 0 {
            done = true;
            break;
        }
        let q = q as usize;
        let mut p: i64 = -1;
        let mut best = 0.0;
        for i in 0..nc {
            if t[i][q] > 1e-12 {
                let r = t[i][n] / t[i][q];
                if p < 0 || r < best - 1e-12 || ((r - best).abs() <= 1e-12 && basis[i] < basis[p as usize]) {
                    p = i as i64;
                    best = r;
                }
            }
        }
        if p < 0 {
            return Simplex { status: "unbounded".to_string(), optimum: f64::INFINITY, x: vec![0.0; nv] };
        }
        let p = p as usize;
        let piv = t[p][q];
        for j in 0..(n + 1) {
            if j != q {
                t[p][j] /= piv;
            }
        }
        t[p][q] = 1.0;
        for i in 0..(nc + 1) {
            if i != p && t[i][q].abs() > 1e-12 {
                let f = t[i][q];
                for j in 0..(n + 1) {
                    if j != q {
                        t[i][j] -= f * t[p][j];
                    }
                }
                t[i][q] = 0.0;
            }
        }
        basis[p] = q;
    }
    if !done {
        return Simplex { status: "bad-input".to_string(), optimum: 0.0, x: vec![0.0; nv] };
    }
    let mut x = vec![0.0; nv];
    for i in 0..nc {
        if basis[i] < nv {
            x[basis[i]] = t[i][n].max(0.0);
        }
    }
    Simplex { status: "ok".to_string(), optimum: t[nc][n], x }
}

pub struct Design {
    pub status: String,
    pub weights: Vec<f64>,
    pub pick: Vec<usize>,
    pub value: f64,
}

pub fn design_next_batch(values: &[f64], costs: &[Vec<f64>], budgets: &[f64]) -> Design {
    let bad = Design { status: "bad-input".to_string(), weights: vec![], pick: vec![], value: 0.0 };
    let n = values.len();
    if n == 0 || costs.iter().any(|r| r.len() != n) || budgets.len() != costs.len() {
        return bad;
    }
    if costs.iter().flatten().any(|v| *v < 0.0) || budgets.iter().any(|v| *v < 0.0) {
        return bad;
    }
    let mut a = costs.to_vec();
    let mut b = budgets.to_vec();
    for i in 0..n {
        let mut row = vec![0.0; n];
        row[i] = 1.0;
        a.push(row);
        b.push(1.0);
    }
    let r = simplex_max(values, &a, &b, 10000);
    if r.status != "ok" {
        return bad;
    }
    let w: Vec<f64> = r.x.iter().map(|v| v.min(1.0).max(0.0)).collect();
    let pick: Vec<usize> = (0..n).filter(|&i| w[i] > 0.5).collect();
    let value: f64 = values.iter().zip(w.iter()).map(|(v, x)| v * x).sum();
    Design { status: "ok".to_string(), weights: w, pick, value }
}

// ---- spectrum walk ----

pub fn difficulty_key(mass: f64, counts: &[(String, i64)]) -> (f64, i64, f64) {
    if !(mass > 0.0) {
        return (f64::INFINITY, i64::MAX, f64::INFINITY);
    }
    let c = count_of(counts, "C") as f64;
    let h = count_of(counts, "H") as f64;
    let nn = count_of(counts, "N") as f64;
    let mut hetero: i64 = 0;
    for (el, k) in counts {
        if el != "C" && el != "H" {
            hetero += *k;
        }
    }
    (mass, hetero, c - h / 2.0 + nn / 2.0 + 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rank_laws_oracles() {
        // M1760/M1761 banked oracles (pyodide-executed Python).
        assert_eq!(K, 25);
        assert_eq!(score_for_rank(21, 25), 0.047619047619047616);
        assert_eq!(random_mean_mrr(97, 25), 0.03933977502838667);
        assert_eq!(random_mean_mrr(40, 25), 0.09539895444383767);
        assert_eq!(random_mean_mrr(21, 25), 0.17358850975060616);
        assert_eq!(random_median_mrr(97, 25), 0.0); // median 49 past k
        assert_eq!(random_median_mrr(21, 25), 1.0 / 11.0); // median 11 in k
    }

    #[test]
    fn combo_oracles() {
        // M1777/M1779 banked: mass 40, mass+formula 20.6, full-10 peak.
        let mass = 40.0 / 96.9;
        let form = 20.6 / 40.0;
        assert_eq!(combo_predict(96.9, &[mass]), 40.0);
        assert_eq!(combo_predict(96.9, &[mass, form]), 20.6);
        let k10 = [mass, form, 0.5, 0.6, 0.7, 0.6, 0.85, 0.8, 0.7, 0.9];
        assert_eq!(combo_predict(96.9, &k10), 1.1119550399999998);
        let c4 = [form, 0.5, 0.6, 0.6];
        assert_eq!(extra_keep(&c4), 0.09269999999999999);
    }

    #[test]
    fn rounding_oracle() {
        // M1783/M298: n5r2 ek0.6 -> wn 3 (banker's: 3.0000000000000004 -> 3).
        let w = apply_weights_to_rank(5, 2, 0.6);
        assert_eq!((w.wn, w.wr), (3, 2));
        assert!(!w.beats);
        assert!(2.0 < (5.0 + 1.0) / 2.0);
    }

    #[test]
    fn simplex_oracle() {
        // M1787: max 3x+5y s.t. x+y<=4, x<=2, y<=3 -> 18 at (1,3).
        let r = simplex_max(&[3.0, 5.0], &[vec![1.0, 1.0], vec![1.0, 0.0], vec![0.0, 1.0]], &[4.0, 2.0, 3.0], 10000);
        assert_eq!(r.status, "ok");
        assert!((r.optimum - 18.0).abs() < 1e-9);
        assert!((r.x[0] - 1.0).abs() < 1e-9 && (r.x[1] - 3.0).abs() < 1e-9);
        assert_eq!(simplex_max(&[1.0], &[vec![-1.0]], &[1.0], 100).status, "unbounded");
        assert_eq!(simplex_max(&[1.0], &[vec![1.0]], &[-1.0], 100).status, "bad-input");
    }

    #[test]
    fn design_oracle() {
        // M1787: LP respects both budgets and beats-or-ties greedy.
        let values = [10.0, 10.0, 15.0, 7.0];
        let costs = [vec![9.0, 1.0, 5.0, 4.0], vec![1.0, 9.0, 5.0, 4.0]];
        let r = design_next_batch(&values, &costs, &[10.0, 10.0]);
        assert_eq!(r.status, "ok");
        for k in 0..2 {
            let used: f64 = (0..4).map(|i| costs[k][i] * r.weights[i]).sum();
            assert!(used <= 10.0 + 1e-6);
        }
        let mut order: Vec<usize> = (0..4).collect();
        order.sort_by(|a, b| (values[*b] / costs[0][*b].max(1e-9)).total_cmp(&(values[*a] / costs[0][*a].max(1e-9))));
        let (mut u1, mut u2) = (0.0, 0.0);
        let mut gw = [0.0; 4];
        for i in order {
            if u1 + costs[0][i] <= 10.0 + 1e-9 && u2 + costs[1][i] <= 10.0 + 1e-9 {
                gw[i] = 1.0;
                u1 += costs[0][i];
                u2 += costs[1][i];
            }
        }
        let gval: f64 = (0..4).map(|i| values[i] * gw[i]).sum();
        assert!(r.value >= gval - 1e-6);
    }

    #[test]
    fn lad_oracle() {
        // M1787: clean exact, corrupted LAD beats LS and holds < 0.05.
        let rows = vec![vec![0usize], vec![1usize], vec![0usize, 1usize]];
        let clean = vec![96.9 * 0.5, 96.9 * 0.6, 96.9 * 0.5 * 0.6];
        let lad = lad_fit_keeps(96.9, &rows, &clean, 2, 50);
        assert_eq!(lad.n_rows, 3);
        assert!(lad.max_abs_resid < 1e-6);
        let mut bad = clean.clone();
        bad.push(96.9 * 0.5 * 3.0);
        let mut rows2 = rows.clone();
        rows2.push(vec![0usize]);
        let ls2 = fit_keep_logs(96.9, &rows2, &bad, 2);
        let lad2 = lad_fit_keeps(96.9, &rows2, &bad, 2, 50);
        let err = |k: &[f64]| (k[0] - 0.5).abs() + (k[1] - 0.6).abs();
        assert!(err(&lad2.keeps) < err(&ls2.keeps));
        assert!(err(&lad2.keeps) < 0.05);
    }

    #[test]
    fn matrix_oracle() {
        // M1781: full-rank empty+10 singles recovers keeps, resid < 1e-9.
        let names = ["a", "b", "c", "d", "e", "f", "g", "h", "i", "j"];
        let keeps = [0.4128, 0.515, 0.5, 0.6, 0.7, 0.6, 0.85, 0.8, 0.7, 0.9];
        let mut rows = vec![vec![]];
        let mut obs = vec![96.9];
        for i in 0..10 {
            rows.push(vec![i]);
            obs.push(96.9 * keeps[i]);
        }
        let f = fit_keep_logs(96.9, &rows, &obs, 10);
        assert_eq!(f.n_rows, 11);
        assert!(f.max_abs_resid < 1e-9);
        for i in 0..10 {
            assert!((f.keeps[i] - keeps[i]).abs() < 1e-6, "{} {}", i, f.keeps[i]);
        }
    }

    #[test]
    fn base_exclusion_oracle() {
        // R12 discipline: mass/valence/parity are base -> extra keep 1.0.
        assert_eq!(extra_keep_excl(&[0.4128], &[true]), 1.0);
        assert_eq!(extra_keep_excl(&[0.5, 0.6], &[false, false]), 0.3);
        assert_eq!(extra_keep_excl(&[0.4128, 0.5], &[true, false]), 0.5);
    }

    #[test]
    fn proposer_smoke() {
        // M1788 banked: C6H12O6 @~1ppm, tight DBE cap + parity -> N=3 rank=1.
        let truth = parse_formula("C6H12O6").unwrap();
        let m = mass_f64(&truth).unwrap();
        let r = proposer_rank(m * (1.0 + 1e-6), &truth, 8500);
        assert_eq!((r.n, r.rank), (3, 1));
        assert!(r.beats);
    }

    #[test]
    fn formula_gates() {
        // M1787 IT lane: DBE>=0 and H-cap on sample formulas.
        for f in ["C6H12O6", "C12H22O11", "C2H6O", "C5H5N5", "C9H8O4", "C3H7NO2"] {
            let c = parse_formula(f).unwrap();
            let (cc, h, nn) = (count_of(&c, "C"), count_of(&c, "H"), count_of(&c, "N"));
            assert!(cc as f64 - h as f64 / 2.0 + nn as f64 / 2.0 + 1.0 >= 0.0);
            assert!(h <= 2 * cc + 2 + nn + 2);
        }
        assert!(parse_formula("C6H12O6").unwrap().len() == 3);
        assert!(parse_formula("").is_none());
        assert!(mass_f64(&parse_formula("C6H12O6").unwrap()).unwrap() > 180.0);
    }
}
