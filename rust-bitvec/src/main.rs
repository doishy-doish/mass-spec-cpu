//! sengine — the single Rust retrieval engine.
//!
//! All compute lives here. Python (run.py/predict.py) is a thin launcher:
//! parquet load, mask splits, pool shortlists, output assembly, submission.
//! There is deliberately NO Python backup of any channel math (user order:
//! one code, no duplicates, no backups).
//!
//! Mirrors (moved here, then deleted from Python):
//! spectra.clean/cosine/modified_cosine, binary.encode*/jaccard/wjaccard,
//! chem.morgan/tanimoto/key-less parts, score_query channels + funnel,
//! z/rrf/rrfb/cascade/router fusion + ranking, structure neutrals, medians.
//!
//! Known non-identical edges (functional MRR parity is the gate, A3/A9):
//! - round-half-away (Rust .round()) vs Python banker's round() in 2dp loss
//!   sets and quantization — exact-.5 cases are measure-zero in float mz data
//!   (0/2000 sampled); the cheap-mask canary decides.
//! - top-64/peaksort ties: numpy argpartition order is unspecified, Rust takes
//!   a full descending sort — same SET except adversarial ties.
//! - ranked-list ties: pandas quicksort (unstable) vs Rust stable sort that
//!   preserves candidate order. Deterministic; chance-level ties only.
//!
//! Protocols (JSON lines, fail loud on schema drift):
//!   argv `structs`: one stdin line
//!     {"ktable": [keys], "kidx": [per-spectrum key idx],
//!      "precs": [f64], "adducts": [str],
//!      "queries": [{"qi": i64, "prec": f64, "adduct": str}]}
//!     -> one stdout line {"neutrals": {key: f64}, "qnm": [[qi, f64|null]]}
//!   argv `sengine`: line 1 {"params": {"qpeak": f64, "qloss": f64}}
//!     -> {"ready": true}; then per query
//!     {"q": {"mzs","ints","prec"}, "cands": [{key,smiles,specs:[{mzs,ints,prec}]}],
//!      "pool": [{key,smiles,mzs,ints,prec}]}
//!     -> {"ranked": {variant: [keys<=25]}, "pools": n}
//! Progress heartbeats go to stderr (the launcher forwards them).

use chem::{cleavage_masses, entropy_grade, explained_frac, fp_predict_bits, lgbm_scores, morgan_bits_2048, parse_smiles, spectral_entropy_info, tanimoto as chem_tanimoto, tree_score, KNOWLEDGE_LOSSES, MOTIF_LOSS_GAPS, MOTIF_SINGLES};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::io::{BufRead, Write};
// PARITY-RULE (standing, user-ordered 2026-12-12): no push or send without an in-worker parity receipt (here-proof + falsifier + serving proof). Enforcement lives in the send path, never in the compile: no intentional breakage, no tripwire tokens. A comment documents; the pre-send check refuses.

#[allow(dead_code)]
mod boundary;
#[allow(dead_code)]
mod slim;
mod fp_feats;
mod np;
mod lgbm;
mod bits;
mod slimbuild;
mod train_fp;

// spectrum binary channel (unchanged math, validated bit-exact vs Python)
const QNBITS: u64 = 4096;
const KNUTH: u64 = 2654435761;
const SALT_K: u64 = 0x9E3779B9;

// channel + fusion constants (moved from run.py; single definition)
const TOL: f64 = 0.02;
const MS_THRESH: f64 = 0.3;
const TOP_N_ANALOG: usize = 12;
const FUNNEL_MIN: usize = 400;
const FUNNEL_K: usize = 300;
const POOL_CAP: usize = 1500;
const RRF_BASE: f64 = 60.0;
const MASS_CENTER: f64 = -1.5;
const MASS_FREE: f64 = 3.0;
const MASS_FULL: f64 = 8.0;
const MASS_LEAD_OFF: f64 = 5.0;
const MASS_LIB_TAU: f64 = 0.9;
const ROUTER_LIB: f64 = 0.5;
const ROUTER_BIN: f64 = 0.4;
const ROUTER_BINW: f64 = 0.4;
const CASCADE_Z: f64 = 3.0;
const TOP_K_OUT: usize = 25;
/// Preloaded library table (protocol v2): raw spectra + smiles per key,
/// prepared on first use and cached (M209). prepare() and morgan are pure
/// functions of these inputs, so lazy values equal eager ones bit-for-bit.
/// Pool takes position 0. Replaces the old eager preload (prepared all 275k
/// keys, 7.3min, before query 1 — most keys are never touched).
/// LIB-RESTORED 2026-11-24 (user: money first): 18 library-recall + computed
/// names live again (key-exclusion in validation keeps them honest) + 6 new
/// computed (S2 cleavage, quarantined fp, Q6 entw, 3x hand-set stumps) + 1
/// cross-channel neural consensus (nrrf, E64 port). 25 total, append-only.
const VARIANTS: [&str; 38] = [
    "lib", "analog", "frag", "bin", "binw", "stein", "mass", "z", "rrf", "rrfb", "cascade", "router",
    "zw", "rrfw", "pure", "libce", "ent", "gate", "cleav", "fp", "entw", "lgbma", "lgbmb", "lgbmc",
    "nrrf", "ibncos", "ibnent", "ibn", "tree", "selmax", "selrank", "hung", "motif", "lgbmr",
    "jhung",
    "np",
    "hungce",
    "tbm",
];

fn mix(x: u64, salt: u64) -> u64 {
    x.wrapping_add(salt.wrapping_mul(SALT_K))
        .wrapping_mul(KNUTH)
        & 0xFFFF_FFFF
}

fn jaccard(a: &[u64; 64], b: &[u64; 64]) -> f64 {
    let (mut inter, mut union) = (0u32, 0u32);
    for k in 0..64 {
        inter += (a[k] & b[k]).count_ones();
        union += (a[k] | b[k]).count_ones();
    }
    if inter == 0 {
        0.0
    } else {
        inter as f64 / (union as f64).max(1.0)
    }
}

fn build_w(p: &[u64], pw: &[f32], l: &[u64], lw: &[f32]) -> Vec<(u16, f32)> {
    // sort+max-combine — identical output to the old HashMap fold,
    // 2.15x faster in the JS mirror (n<=128, HashMap overhead dominates).
    let mut v: Vec<(u16, f32)> = Vec::with_capacity(p.len() + l.len());
    for (i, &b) in p.iter().enumerate() {
        let w = pw.get(i).copied().unwrap_or(0.0);
        if w > 0.0 {
            v.push(((mix(b, 0) % QNBITS) as u16, w));
        }
    }
    for (i, &b) in l.iter().enumerate() {
        let w = lw.get(i).copied().unwrap_or(0.0);
        if w > 0.0 {
            v.push(((mix(b, 1) % QNBITS) as u16, w));
        }
    }
    v.sort_by_key(|e| e.0);
    let mut out: Vec<(u16, f32)> = Vec::with_capacity(v.len());
    for (b, w) in v {
        if let Some(last) = out.last_mut() {
            if last.0 == b {
                if w > last.1 {
                    last.1 = w;
                }
                continue;
            }
        }
        out.push((b, w));
    }
    out
}

fn wjaccard(a: &[(u16, f32)], b: &[(u16, f32)]) -> f64 {
    let (mut i, mut j) = (0usize, 0usize);
    let (mut inter, mut union) = (0.0f64, 0.0f64);
    while i < a.len() && j < b.len() {
        let (ka, va) = (a[i].0, a[i].1 as f64);
        let (kb, vb) = (b[j].0, b[j].1 as f64);
        if ka == kb {
            inter += va.min(vb);
            union += va.max(vb);
            i += 1;
            j += 1;
        } else if ka < kb {
            union += va;
            i += 1;
        } else {
            union += vb;
            j += 1;
        }
    }
    while i < a.len() {
        union += a[i].1 as f64;
        i += 1;
    }
    while j < b.len() {
        union += b[j].1 as f64;
        j += 1;
    }
    if inter <= 0.0 || union <= 0.0 {
        0.0
    } else {
        inter / union
    }
}

pub(crate) fn adduct_shift(a: &str) -> Option<f64> {
    match a {
        "[M+H]+" => Some(1.007276),
        "[M+Na]+" => Some(22.989218),
        "[M+NH4]+" => Some(18.033823),
        "[M+K]+" => Some(38.963158),
        "[M-H]-" => Some(-1.007276),
        "[M+Cl]-" => Some(34.968853),
        "[M-H2O+H]+" => Some(-17.003289),
        // M198: test-set adducts missing from the table dropped whole keys.
        // [M-2H2O+H]+ = 1.007276 - 2*18.010565; [M-H2O-H]- = -1.007276 - 18.010565.
        "[M-2H2O+H]+" => Some(-35.013854),
        "[M-H2O-H]-" => Some(-19.017841),
        // formate: M + CH2O2 - H (46.005479 - 1.007276). Was 43.990901
        // (double-subtracted proton): formate neutrals off by ~1 Da.
        "[M+CH2O2-H]-" => Some(44.998203),
        // Q1: formate alias as written in data ([M+HCOO]- == [M+CH2O2-H]-).
        "[M+HCOO]-" => Some(44.998203),
        "[M]+" => Some(0.0),
        _ => None,
    }
}

/// ION-FIX (CPU-big-idea 2026-12-14): adduct-correct fragment set.
/// cleavage_masses returns NEUTRAL frags; observed peaks are IONIZED
/// (frag_neutral + adduct_shift). Legacy matched neutral-vs-mz directly,
/// so protonated frags missed by ~1.007 Da and only prec-loss scored.
/// Union = neutral (charge-loss frags) + ionized (charge-retained) +
/// prec-loss (already ionized, correct). shift=None = legacy byte-identical.
fn ionized_all(smiles: &str, prec: f64, ashift: Option<f64>) -> Vec<f64> {
    let mut all = cleavage_masses(smiles);
    if let Some(sh) = ashift {
        if sh == sh {
            let n0 = all.len();
            for i in 0..n0 {
                let m = all[i] + sh;
                if m > 0.0 {
                    all.push(m);
                }
            }
        }
    }
    if prec > 0.0 {
        for (_, lm) in KNOWLEDGE_LOSSES {
            let m = prec - lm;
            if m > 0.0 {
                all.push(m);
            }
        }
    }
    all
}

/// spectra.clean port: floor 0.01 rel, prec+2 filter, sqrt weights,
/// top-64 by intensity, mz-sorted. Returns (mz, w).
fn clean(mzs: &[f64], ints: &[f64], prec: f64) -> (Vec<f64>, Vec<f64>) {
    if mzs.is_empty() || ints.is_empty() {
        return (vec![], vec![]);
    }
    let base = ints.iter().cloned().fold(0.0f64, f64::max);
    if !(base > 0.0) {
        return (vec![], vec![]);
    }
    let n = mzs.len().min(ints.len());
    let mut w0 = vec![0.0f64; n];
    let mut idx: Vec<usize> = Vec::new();
    for i in 0..n {
        if ints[i] / base >= 0.01 && mzs[i] <= prec + 2.0 {
            w0[i] = (ints[i] / base).sqrt();
            idx.push(i);
        }
    }
    idx.sort_by(|&a, &b| w0[b].partial_cmp(&w0[a]).unwrap());
    idx.truncate(64);
    idx.sort_by(|&a, &b| mzs[a].partial_cmp(&mzs[b]).unwrap());
    (
        idx.iter().map(|&i| mzs[i]).collect(),
        idx.iter().map(|&i| (ints[i] / base).sqrt()).collect(),
    )
}

fn qbin(mz: f64, q: f64) -> u64 {
    ((mz / q).round() as i64 as u64) & 0xFFFF_FFFF
}

/// Cleaned spectrum + every derived layer.
#[derive(Clone)]
struct CSpectra {
    mz: Vec<f64>,
    w: Vec<f64>,
    prec: f64,
    norm: f64,
    sw: Vec<f64>,
    snorm: f64,
    bits: [u64; 64],
    wb: Vec<(u16, f32)>,
    /// Neutral-loss set, precomputed once per spectrum (the frag channel used
    /// to rebuild it per candidate spec per query — same inputs, same output).
    floss: Vec<f64>,
    /// Collision-energy band source (None = unknown/merged ramp).
    ce: Option<f64>,
    /// P-In2/P-In4: adduct slot (17 = unknown) + instrument family (8 = unknown),
    /// mapped at prepare() time so bin_feats stays a pure function of the struct.
    adduct_slot: u8,
    inst_fam: u8,
}

/// M2559 query-scalar channels (qbpeak/qion/qinstfam/qinstknown/qadslot).
/// Single definition used by both scoring sites; the JS parity-here prototype
/// (9/9 + order) is the cross-language twin. All values have unknown sentinels
/// (bpeak 0.0, ion 0.0, fam -1/known 0, slot 17) so train/serve never skew.
fn qscalar_vals(q: &RawSpec) -> (f64, f64, f64, f64, f64) {
    let bpeak = q.ints.iter().copied().filter(|x| *x == *x).fold(0.0f64, f64::max);
    let ad = q.adduct.as_deref().unwrap_or("");
    let ion = if ad.trim_end().ends_with('+') {
        1.0
    } else if ad.trim_end().ends_with('-') {
        -1.0
    } else {
        0.0
    };
    let slot = adduct_slot(ad) as f64;
    let (ff, fk) = inst_feat(inst_fam_id(q.inst.as_deref().unwrap_or("")));
    (bpeak, ion, ff as f64, fk as f64, slot)
}

fn prepare(mzs: &[f64], ints: &[f64], prec: f64, qpeak: f64, qloss: f64, ce: Option<f64>, adduct: Option<&str>, inst: Option<&str>) -> CSpectra {
    let (mz, w) = clean(mzs, ints, prec);
    let norm = w.iter().map(|x| x * x).sum();
    // Stein-Scott-lite mass weights (mass-linear, mz/1000 scale): same peaks, high-mass
    // peaks count more. snorm precomputed once per spectrum (fixed per run).
    let sw: Vec<f64> = mz.iter().zip(w.iter()).map(|(m, x)| m / 1000.0 * x).collect();
    let snorm: f64 = sw.iter().map(|x| x * x).sum();
    let pb: Vec<u64> = mz.iter().map(|m| qbin(*m, qpeak)).collect();
    let pw: Vec<f32> = w.iter().map(|x| *x as f32).collect();
    let (lb, lw) = if prec != 0.0 {
        (
            mz.iter().map(|m| qbin(prec - m, qloss)).collect(),
            pw.clone(),
        )
    } else {
        (vec![], vec![])
    };
    let mut bits = [0u64; 64];
    for &b in &pb {
        let i = (mix(b, 0) % QNBITS) as usize;
        bits[i / 64] |= 1u64 << (i % 64);
    }
    for &b in &lb {
        let i = (mix(b, 1) % QNBITS) as usize;
        bits[i / 64] |= 1u64 << (i % 64);
    }
    let wb = build_w(&pb, &pw, &lb, &lw);
    let floss = loss_set(&mz, prec);
    CSpectra {
        mz,
        w,
        prec,
        norm,
        sw,
        snorm,
        bits,
        wb,
        floss,
        ce,
        adduct_slot: adduct_slot(adduct.unwrap_or("")),
        inst_fam: inst_fam_id(inst.unwrap_or("")),
    }
}

fn match_dot(amz: &[f64], ai: &[f64], bmz: &[f64], bi: &[f64], delta: f64, tol: f64) -> f64 {
    let (mut i, mut j) = (0usize, 0usize);
    let mut dot = 0.0f64;
    while i < amz.len() && j < bmz.len() {
        let d = amz[i] - bmz[j] - delta;
        if d < -tol {
            i += 1;
        } else if d > tol {
            j += 1;
        } else {
            dot += ai[i] * bi[j];
            i += 1;
            j += 1;
        }
    }
    dot
}

fn cosine_row(q: &CSpectra, s: &CSpectra, tol: f64) -> f64 {
    if q.mz.is_empty() || s.mz.is_empty() {
        return 0.0;
    }
    let den = (q.norm * s.norm).sqrt();
    if !(den > 0.0) {
        return 0.0;
    }
    match_dot(&q.mz, &q.w, &s.mz, &s.w, 0.0, tol) / den
}

fn modified_row(q: &CSpectra, s: &CSpectra, tol: f64) -> f64 {
    if q.mz.is_empty() || s.mz.is_empty() {
        return 0.0;
    }
    let den = (q.norm * s.norm).sqrt();
    if !(den > 0.0) {
        return 0.0;
    }
    match_dot(&q.mz, &q.w, &s.mz, &s.w, 0.0, tol)
        .max(match_dot(&q.mz, &q.w, &s.mz, &s.w, q.prec - s.prec, tol))
        / den
}

/// Stein-Scott-lite: mass-weighted cosine. Same two-pointer matches as cosine,
/// weights folded with mz/1000 so high-mass peaks dominate. Self = 1.0, far = 0.0.
/// Pure-algo replication (akmalkhaniub Stein-Scott + neutral-loss hybrid): no chemistry,
/// no learning, one more two-pointer per candidate — standalone channel, NOT fused yet.
fn stein_row(q: &CSpectra, s: &CSpectra, tol: f64) -> f64 {
    if q.mz.is_empty() || s.mz.is_empty() {
        return 0.0;
    }
    let den = (q.snorm * s.snorm).sqrt();
    if !(den > 0.0) {
        return 0.0;
    }
    match_dot(&q.mz, &q.sw, &s.mz, &s.sw, 0.0, tol) / den
}

/// v8-mass-lite (romanrozen Version-22 numbers): graded neutral-mass error.
/// ppm = (cand_neutral - qnm)/qnm * 1e6. 1.0 inside |ppm-CENTER|<=FREE,
/// linear decay to 0.0 at FULL. Missing neutrals -> 0.0 for all (honest tie).
/// Standalone replication: ranked, NOT fused yet (existing fusions bit-identical).
fn mass_score(qnm: Option<f64>, neutral: Option<f64>) -> f64 {
    match (qnm, neutral) {
        (Some(q), Some(c)) if q > 0.0 => {
            let ppm = (c - q) / q * 1e6;
            let dev = (ppm - MASS_CENTER).abs();
            if dev <= MASS_FREE {
                1.0
            } else if dev >= MASS_FULL {
                0.0
            } else {
                1.0 - (dev - MASS_FREE) / (MASS_FULL - MASS_FREE)
            }
        }
        _ => 0.0,
    }
}

/// N10 isotope-envelope veto (measure-only): M+1 intensity check.
/// pred from formula counts (C*0.01108+N*0.00366+S*0.0076+O*0.00038+H*0.00015);
/// obs = max weight of query peaks within 0.02 of prec+1.00335 (13C peak).
/// Returns agreement in [0,1]: 1 when no observed isotope peak (no evidence),
/// else 1-min(1,|pred-obs|/0.10). Vacuous (no formula) -> 1.0 (never demotes blind).
fn iso_score(qmz: &[f64], qw: &[f64], prec: f64, smiles: &str) -> f64 {
    let counts = match formula_counts(smiles) {
        Some(c) => c,
        None => return 1.0,
    };
    let g = |el: &str| *counts.get(el).unwrap_or(&0) as f64;
    let pred = g("C") * 0.01108 + g("N") * 0.00366 + g("S") * 0.0076 + g("O") * 0.00038 + g("H") * 0.00015;
    let target = prec + 1.00335;
    let mut obs = 0.0f64;
    for (m, w) in qmz.iter().zip(qw.iter()) {
        if (*m - target).abs() <= 0.02 && *w > obs {
            obs = *w;
        }
    }
    if !(obs > 0.0) {
        return 1.0;
    }
    let obs_lin = obs * obs;
    (1.0 - ((pred - obs_lin).abs() / 0.10).min(1.0)).max(0.0).min(1.0)
}

/// N11 joint union (2026-12-14): union peak lists across spectra (tol-merge
/// 0.02, max intensity, mz-sorted). Pure. Scoring use: the jhung variant
/// scores hungarian assignment ONCE on the union query peaks per molecule
/// instead of per-spectrum + RRF. Parity: scratch/send/joint.py +
/// scratch/logs/n11-union-parity.json 4/4 PASS.
/// N2 NP-likeness per-candidate score: mean log-odds over WL-2 bits.
/// None table or empty SMILES -> 0.0 (quarantined, never demotes).
fn np_score_smi(smi: &str, w: Option<&Vec<f32>>) -> f64 {
    let t = match w {
        Some(t) if !smi.is_empty() => t,
        _ => return 0.0,
    };
    let words = wl2_bits_4096(smi);
    let mut bits: Vec<u16> = Vec::new();
    for (wi, word) in words.iter().enumerate() {
        let mut b = *word;
        while b != 0 {
            bits.push((wi * 64 + b.trailing_zeros() as usize) as u16);
            b &= b - 1;
        }
    }
    np::np_score_bits(&bits, t) as f64
}

fn joint_union_peaks(spectra: &[(&[f64], &[f64])]) -> (Vec<f64>, Vec<f64>) {
    let mut out: Vec<(f64, f64)> = Vec::new();
    for (mzs, ints) in spectra.iter() {
        let n = mzs.len().min(ints.len());
        for i in 0..n {
            let m = mzs[i];
            let w = ints[i];
            let mut placed = false;
            for o in out.iter_mut() {
                if (o.0 - m).abs() <= 0.02 {
                    if w > o.1 {
                        o.1 = w;
                    }
                    placed = true;
                    break;
                }
            }
            if !placed {
                out.push((m, w));
            }
        }
    }
    out.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    let (mz, w): (Vec<f64>, Vec<f64>) = out.into_iter().unzip();
    (mz, w)
}

#[allow(dead_code)]
/// N1 WL-2 substructure hash (2026-12-14, measure-only first): pure-stdlib
/// multi-radius Weisfeiler-Lehman fingerprint into 4096 bits, mirroring
/// scratch/send/wl2.py exactly (bare-element parse, all-single chain bonds,
/// radii 0/1/2, FNV-1a 32, bit = hash % 4096). No call sites yet (dead code).
/// Scoring use (Phi map for IOKR N3, wl2 channel N1b) owed separately.
/// Parity: JS mirror scratch/logs/n1-wl2-jsmirror.json (CCO 7-bit spot) +
/// cargo test wl2_determinism_and_spot below.
fn wl2_fnv1a32(s: &str) -> u32 {
    let mut h: u32 = 0x811c9dc5;
    for b in s.as_bytes().iter() {
        h ^= *b as u32;
        h = h.wrapping_mul(0x01000193);
    }
    h
}

#[allow(dead_code)]
fn wl2_bits_4096(smi: &str) -> [u64; 64] {
    let mut atoms: Vec<String> = Vec::new();
    let mut bonds: Vec<(usize, usize)> = Vec::new();
    let mut prev: Option<usize> = None;
    let mut it = smi.chars().peekable();
    while let Some(c) = it.next() {
        if "()[]0123456789.+-=#:@/\\".contains(c) {
            continue;
        }
        let lab: Option<String> = if c == 'c' {
            Some("C".to_string())
        } else if c == 'n' {
            Some("N".to_string())
        } else if c == 'o' {
            Some("O".to_string())
        } else if c.is_ascii_uppercase() {
            let mut el = String::new();
            el.push(c);
            if let Some(&nx) = it.peek() {
                if nx.is_ascii_lowercase() {
                    el.push(nx);
                    it.next();
                }
            }
            Some(el)
        } else {
            None
        };
        if let Some(l) = lab {
            let a = atoms.len();
            atoms.push(l);
            if let Some(p) = prev {
                bonds.push((p, a));
            }
            prev = Some(a);
        }
    }
    let n = atoms.len();
    let mut out = [0u64; 64];
    if n == 0 {
        return out;
    }
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (a, b) in bonds.iter() {
        adj[*a].push(*b);
        adj[*b].push(*a);
    }
    for r in [0usize, 1, 2].iter() {
        for k in 0..n {
            let s = if *r == 0 {
                format!("R0:{}", atoms[k])
            } else {
                let mut seen = vec![false; n];
                seen[k] = true;
                let mut frontier = vec![k];
                for _ in 0..*r {
                    let mut nxt = Vec::new();
                    for u in frontier.iter() {
                        for v in adj[*u].iter() {
                            if !seen[*v] {
                                seen[*v] = true;
                                nxt.push(*v);
                            }
                        }
                    }
                    frontier = nxt;
                }
                let mut env: Vec<&str> = Vec::new();
                for (idx, on) in seen.iter().enumerate() {
                    if *on {
                        env.push(atoms[idx].as_str());
                    }
                }
                env.sort();
                format!("R{}:{}({})", r, atoms[k], env.join(","))
            };
            let bit = (wl2_fnv1a32(&s) % 4096) as usize;
            out[bit / 64] |= 1u64 << (bit % 64);
        }
    }
    out
}

fn r2(x: f64) -> f64 {
    (x * 100.0).round() / 100.0
}

fn loss_set(mz: &[f64], prec: f64) -> Vec<f64> {
    let mut v: Vec<f64> = mz.iter().take(32).map(|m| r2(prec - m)).collect();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v.dedup();
    v
}

fn overlap_count(a: &[f64], b: &[f64]) -> usize {
    let (mut i, mut j, mut n) = (0usize, 0usize, 0usize);
    while i < a.len() && j < b.len() {
        if a[i] < b[j] {
            i += 1;
        } else if a[i] > b[j] {
            j += 1;
        } else {
            n += 1;
            i += 1;
            j += 1;
        }
    }
    n
}

pub(crate) fn median(mut v: Vec<f64>) -> Option<f64> {
    if v.is_empty() {
        return None;
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = v.len();
    if n % 2 == 1 {
        Some(v[n / 2])
    } else {
        Some((v[n / 2 - 1] + v[n / 2]) / 2.0)
    }
}

/// pandas Series.std(): sample std, ddof=1; n<2 -> NaN.
fn sample_std(xs: &[f64], mean: f64) -> f64 {
    if xs.len() < 2 {
        return f64::NAN;
    }
    (xs.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / (xs.len() - 1) as f64).sqrt()
}

/// pandas rank(ascending=False, method="min"): 1 + #(strictly greater).
/// O(n log n) sort-based — bit-identical to the old O(n^2) count
/// (JS mirror: 30x at n=1500, same output incl. NaN + tie handling).
fn rank_min_desc(vals: &[f64]) -> Vec<f64> {
    let mut idx: Vec<usize> = (0..vals.len()).filter(|&i| !vals[i].is_nan()).collect();
    idx.sort_by(|&a, &b| vals[b].partial_cmp(&vals[a]).unwrap());
    let mut out = vec![f64::NAN; vals.len()];
    let mut i = 0;
    while i < idx.len() {
        let mut j = i + 1;
        while j < idx.len() && vals[idx[j]] == vals[idx[i]] {
            j += 1;
        }
        let rank = (1 + i) as f64;
        for k in i..j {
            out[idx[k]] = rank;
        }
        i = j;
    }
    out
}

/// Strict "a ranks before b" (NaN last, ties false so equal scores keep
/// candidate order). Exactly the comparator inside order_desc, factored out.
fn less_desc(a: f64, b: f64) -> bool {
    match (a.is_nan(), b.is_nan()) {
        (true, true) => false,
        (true, false) => false,
        (false, true) => true,
        (false, false) => a > b,
    }
}

/// Stable order by score desc, NaN last, ties keep candidate order
/// (documents the pandas-quicksort tie difference; gate absorbs).
fn order_desc(vals: &[f64]) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..vals.len()).collect();
    if vals.len() <= 32 {
        // insertion sort: at tiny n it beats the general sort's setup cost,
        // and with a strict comparator it is stable — same order, bit for bit.
        for i in 1..idx.len() {
            let mut j = i;
            while j > 0 && less_desc(vals[idx[j]], vals[idx[j - 1]]) {
                idx.swap(j, j - 1);
                j -= 1;
            }
        }
        return idx;
    }
    idx.sort_by(|&a, &b| {
        let (va, vb) = (vals[a], vals[b]);
        match (va.is_nan(), vb.is_nan()) {
            (true, true) => std::cmp::Ordering::Equal,
            (true, false) => std::cmp::Ordering::Greater,
            (false, true) => std::cmp::Ordering::Less,
            (false, false) => vb.partial_cmp(&va).unwrap(),
        }
    });
    idx
}

// ---------- structs mode ----------

#[derive(Deserialize)]
struct StructsIn {
    ktable: Vec<String>,
    kidx: Vec<usize>,
    precs: Vec<f64>,
    adducts: Vec<String>,
    queries: Vec<QNm>,
}

#[derive(Deserialize)]
struct QNm {
    qi: i64,
    prec: f64,
    adduct: String,
}

#[derive(Serialize)]
struct StructsOut {
    // M198: every ktable key gets an entry (None = no known-adduct spectra).
    // Omitting keys crashed the launcher with KeyError downstream.
    neutrals: HashMap<String, Option<f64>>,
    qnm: Vec<(i64, Option<f64>)>,
}

/// Grouped neutral masses per key (structs grouping + median), shared by the
/// `structs` protocol and the in-process slim builder (single definition).
pub(crate) fn compute_neutrals(
    nkeys: usize,
    kidx: &[usize],
    precs: &[f64],
    adducts: &[String],
) -> Vec<Option<f64>> {
    let mut by_key: HashMap<usize, Vec<f64>> = HashMap::new();
    for (i, ki) in kidx.iter().enumerate() {
        if let (Some(&prec), Some(ad)) = (precs.get(i), adducts.get(i)) {
            if let Some(sh) = adduct_shift(ad.as_str()) {
                let e = prec - sh;
                if e > 50.0 && e < 3000.0 {
                    by_key.entry(*ki).or_default().push(e);
                }
            }
        }
    }
    (0..nkeys)
        .map(|ki| by_key.remove(&ki).and_then(median))
        .collect()
}

fn structs_main() {
    let stdin = std::io::stdin();
    let mut buf = String::new();
    stdin
        .read_line(&mut buf)
        .expect("structs: read stdin");
    let inp: StructsIn = serde_json::from_str(&buf).expect("structs: parse");
    let out = compute_neutrals(inp.ktable.len(), &inp.kidx, &inp.precs, &inp.adducts);
    let mut neutrals: HashMap<String, Option<f64>> = HashMap::new();
    for (ki, v) in out.into_iter().enumerate() {
        neutrals.insert(inp.ktable[ki].clone(), v);
    }
    let qnm = inp
        .queries
        .iter()
        .map(|q| {
            (
                q.qi,
                adduct_shift(&q.adduct).map(|sh| q.prec - sh),
            )
        })
        .collect();
    println!(
        "{}",
        serde_json::to_string(&StructsOut { neutrals, qnm }).expect("structs: serialize")
    );
}

// ---------- sengine mode ----------

fn def1() -> f64 {
    1.0
}
fn def0() -> f64 {
    0.0
}
fn def_cascz() -> f64 {
    3.0
}
fn def_rlib() -> f64 {
    0.5
}
fn def_rbin() -> f64 {
    0.4
}

/// BET-EVOLVE genome (replication queue #3): tunable fusion weights + gates.
/// Every default reproduces the old behavior bit-identically (neutral = 1.0,
/// casc_z = CASCADE_Z, rout_* = ROUTER_*): machinery lands MRR-neutral, the
/// canary fits the values on class2 n=50 (never class3). Missing keys in the
/// params JSON (old launchers) also default neutral — backward compatible.
#[derive(Deserialize)]
struct EngineParams {
    qpeak: f64,
    qloss: f64,
    #[serde(default = "def1")]
    wl: f64,
    #[serde(default = "def1")]
    wa: f64,
    #[serde(default = "def1")]
    wf: f64,
    #[serde(default = "def1")]
    rl: f64,
    #[serde(default = "def1")]
    ra: f64,
    #[serde(default = "def1")]
    rf: f64,
    #[serde(default = "def_cascz")]
    casc_z: f64,
    #[serde(default = "def_rlib")]
    rout_lib: f64,
    #[serde(default = "def_rbin")]
    rout_bin: f64,
    #[serde(default = "def_rbin")]
    rout_binw: f64,
    /// I6: v8 rank-1-by-mass replace on every ranked list (0 = off, 1 = on).
    #[serde(default = "def0")]
    mass_replace: f64,
    /// I6: funnel recall probe — echo first-K pool keys (0 = off).
    #[serde(default = "def0")]
    recall_topk: f64,
    /// I6: funnel A/B — disable the Jaccard prefilter (0 = funnel on, 1 = off).
    #[serde(default = "def0")]
    funnel_off: f64,
    /// R2: diagnostic-loss demotion — stable-partition ranked lists so
    /// candidates failing the loss/subformula gate sink below passing ones.
    /// 0 = off (bit-identical lists), 1 = on.
    #[serde(default = "def0")]
    lossgate: f64,
    /// LGBM pairs: emit per-candidate per-channel scores in the reply
    /// (channel -> per-cand floats in cand_keys order) for OOF ranker
    /// training. Observation only — never touches scoring. 0 = off.
    #[serde(default = "def0")]
    dump_scores: f64,
    /// N3: candidate prune window contract (0 = off; engine honors it
    /// once the window cut is implemented; ignored until then).
    #[serde(default = "def0")]
    prune_window: f64,
    /// N5-adjacent: lib strong-hit gate threshold (0 = off; the Python
    /// side currently measures would-gate only, never gates).
    #[serde(default = "def0")]
    lib_tau: f64,
    /// fp_neural hook: additive neural channel weight (0 = off).
    #[serde(default = "def0")]
    fp_neural: f64,
    /// SYS-1 inv-var: weight nrrf/selmax members by coverage*(1-tie_frac)
    /// (0 = off, legacy fixed weights bit-identical).
    #[serde(default = "def0")]
    inv_var: f64,
    /// SYS-2 RAIM: drop the lowest-agreement member from selmax/nrrf
    /// (0 = off).
    #[serde(default = "def0")]
    raim_drop: f64,
    /// SYS-3 2oo3: selmax requires the candidate in >=2 members top-5
    /// (0 = off).
    #[serde(default = "def0")]
    corrob2: f64,
    /// SYS-4 xover: router overlap gate on hung instead of lib (0 = off).
    #[serde(default = "def0")]
    xover: f64,
    /// SYS-5 CFAR: adaptive analog shortlist from the noise floor
    /// (0 = off, fixed TOP_N_ANALOG).
    #[serde(default = "def0")]
    cfar: f64,
    /// E1: engine-owned store. Slim dir path; when set, the engine loads it
    /// at startup and resolves library + query spectra from it on demand —
    /// no preload chunks, no per-query spectra JSON. Python sends keys +
    /// row refs only. None = protocol v2 (preload chunks) as before.
    #[serde(default)]
    store: Option<String>,
    /// B1 held-row filter (M1259): keys that must never receive spectra.
    /// t2/sub held molecules ride as metadata-only candidates; the parquet
    /// path has no store to fill from, so slim fills nothing either.
    #[serde(default)]
    held: Vec<String>,
    /// WIN-FIRST Phase 1: trained spectrum->Morgan MLP weights file
    /// (data/fp_mlp.bin layout, TRAIN_PLAN). None = fp channel stays
    /// quarantined at 0.0 (safe default until weights land).
    #[serde(default)]
    fp_weights: Option<String>,
    /// N2 NP log-odds table (data/np_W.bin layout, written by
    /// scripts/build_nptables.py on acceptance). None = np channel stays
    /// quarantined at 0.0 (safe default until tables land).
    #[serde(default)]
    np_weights: Option<String>,
    /// Phase 2: trained LightGBM ranker (data/lgbm_model.txt layout,
    /// written by scripts/train_lgbm.py on acceptance). None = lgbmr
    /// channel stays quarantined at 0.0 (safe default until weights land).
    #[serde(default)]
    lgbm_model: Option<String>,
    /// Trainer-emitted feature order for the ranker (data/lgbm_features.json,
    /// written by scripts/train_lgbm.py on acceptance). Preferred over the
    /// replica rule when present and width-consistent.
    #[serde(default)]
    lgbm_features: Option<String>,
}

impl EngineParams {
    fn neutral(qpeak: f64, qloss: f64) -> Self {
        Self {
            qpeak,
            qloss,
            wl: 1.0,
            wa: 1.0,
            wf: 1.0,
            rl: 1.0,
            ra: 1.0,
            rf: 1.0,
            casc_z: CASCADE_Z,
            rout_lib: ROUTER_LIB,
            rout_bin: ROUTER_BIN,
            rout_binw: ROUTER_BINW,
            mass_replace: 0.0,
            recall_topk: 0.0,
            funnel_off: 0.0,
            lossgate: 0.0,
            dump_scores: 0.0,
            prune_window: 0.0,
            lib_tau: 0.0,
            fp_neural: 0.0,
            inv_var: 0.0,
            raim_drop: 0.0,
            corrob2: 0.0,
            xover: 0.0,
            cfar: 0.0,
            store: None,
            held: Vec::new(),
            fp_weights: None,
            np_weights: None,
            lgbm_model: None,
            lgbm_features: None,
        }
    }
}

/// WIN-FIRST Phase 1: trained spectrum->Morgan MLP (TRAIN_PLAN).
/// Feature layout is single-defined in fp_feats (INDIM=1561): bins 0..1535,
/// prec, CE med/known/spread, defect/collide, adduct one-hot [1542..1559],
/// inst fam/known [1559..1561]. v3 .bin headers carry the trained feature
/// mask + output keep-list: untrained slots stay 0 (inst-fam keeps its -1
/// sentinel, as in training), and forward + tanimoto use only kept bits.
/// v2 files (INDIM=1542, 16-byte header) load as mask F_V2 + identity keep.
use crate::fp_feats::{
    adduct_slot, ce_tail, defect_collide, inst_fam_id, inst_feat, F_ADDUCT,
    F_CE, F_DEFECT, F_INST, F_V2, FEAT_ADDUCT, FEAT_CE_KNOWN, FEAT_CE_MED,
    FEAT_CE_SPREAD, FEAT_COLLIDE, FEAT_DEFECT, FEAT_INST_FAM, FEAT_INST_KNOWN,
    FEAT_PREC, FP_INDIM, FP_NBIN,
};
use crate::lgbm::{coverage_derived, lgbm_feature_order, lgbm_score, load_lgbm_model, load_lgbm_order, LgbmModel};
struct FpModel {
    hid: usize,
    mask: u32,
    keep: Vec<u32>,
    w1: Vec<f32>,
    b1: Vec<f32>,
    w2: Vec<f32>,
    b2: Vec<f32>,
}

fn bin_feats(mz: &[f64], w: &[f64], prec: f64, ce: Option<f64>, adduct_slot: u8, inst_fam: u8, mask: u32) -> Vec<f32> {
    let mut x = vec![0f32; FP_INDIM];
    let (defect, collide) = defect_collide(mz, w);
    for (&m, &ww) in mz.iter().zip(w.iter()) {
        if m >= 0.0 && m < FP_NBIN as f64 && ww > 0.0 {
            let b = m as usize;
            let v = ww as f32; // w is already sqrt (clean); train_fp.rs sqrts raw once
            if v > x[b] {
                x[b] = v;
            }
        }
    }
    x[FEAT_PREC] = (prec as f32) / 2000.0;
    // P-In1: single-spectrum CE; train pools medians over the key's rows.
    // A2 (mask without F_CE) zeroes these — the .bin never shipped that way
    // unless the ablation wins, in which case train zeroed identically.
    let ct = ce_tail(&ce.map(|c| vec![c as f32]).unwrap_or_default(), if ce.is_some() { 1.0 } else { 0.0 });
    if mask & F_CE != 0 {
        x[FEAT_CE_MED] = ct[0];
        x[FEAT_CE_KNOWN] = ct[1];
        x[FEAT_CE_SPREAD] = ct[2];
    }
    // P-In3: defect + collision from the same peaks (train pools over rows).
    if mask & F_DEFECT != 0 {
        x[FEAT_DEFECT] = defect;
        x[FEAT_COLLIDE] = collide;
    }
    // P-In2: adduct one-hot (17 = other; unknown slot leaves zeros).
    if mask & F_ADDUCT != 0 && adduct_slot < 17 {
        x[FEAT_ADDUCT + adduct_slot as usize] = 1.0;
    }
    // P-In4: instrument family (sentinel preserved: train used the same).
    if mask & F_INST != 0 {
        let (fam, known) = inst_feat(inst_fam);
        x[FEAT_INST_FAM] = fam;
        x[FEAT_INST_KNOWN] = known;
    } else {
        x[FEAT_INST_FAM] = -1.0;
        x[FEAT_INST_KNOWN] = 0.0;
    }
    x
}

fn load_fp_model(path: &str) -> Option<FpModel> {
    let b = std::fs::read(path).ok()?;
    if b.len() < 24 {
        return None;
    }
    let u = |i: usize| u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]]) as usize;
    if u(0) != 0x314D5046 {
        return None;
    }
    let indim = u(4);
    let (hid, out) = (u(8), u(12));
    // v2 files always carry out=2048; v3 train writes pruned out=keep.len().
    if out == 0 || out > 2048 || hid == 0 || hid > 4096 {
        return None;
    }
    let f = |off: usize, n: usize| -> Option<Vec<f32>> {
        let end = off.checked_add(n.checked_mul(4)?)?;
        b.get(off..end).map(|s| {
            s.chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        })
    };
    // v2 (shipped data/fp_mlp.bin): 16-byte header, INDIM=1542 rows. The
    // first 1542 slots match the v3 layout exactly (adduct/inst rows were
    // appended in v3), so expansion is zero-pad + mask F_V2 + identity keep.
    if indim == 1542 {
        if b.len() != 16 + (indim * hid + hid + hid * 2048 + 2048) * 4 {
            return None;
        }
        let mut off = 16;
        let w1v = f(off, indim * hid)?;
        off += indim * hid * 4;
        let b1 = f(off, hid)?;
        off += hid * 4;
        let w2 = f(off, hid * 2048)?;
        off += hid * 2048 * 4;
        let b2 = f(off, 2048)?;
        let mut w1 = vec![0f32; FP_INDIM * hid];
        for i in 0..indim {
            w1[i * hid..(i + 1) * hid].copy_from_slice(&w1v[i * hid..(i + 1) * hid]);
        }
        return Some(FpModel { hid, mask: F_V2, keep: (0..2048u32).collect(), w1, b1, w2, b2 });
    }
    // v3: [MAGIC, INDIM=1561, hid, out, mask, keep_len, keep..., weights...].
    // Weights are PRUNED: w1 [INDIM*hid], b1 [hid], w2 [hid*out], b2 [out]
    // with out == keep_len (train writes keep.len() into both words).
    if indim != FP_INDIM {
        return None;
    }
    let mask = u(16) as u32;
    let keep_len = u(20);
    if keep_len == 0 || keep_len > 2048 || keep_len != out {
        return None;
    }
    let mut keep = Vec::with_capacity(keep_len);
    for n in 0..keep_len {
        let k = u(24 + n * 4);
        if k >= 2048 {
            return None;
        }
        keep.push(k as u32);
    }
    let mut off = 24 + keep_len * 4;
    let w1 = f(off, FP_INDIM * hid)?;
    off += FP_INDIM * hid * 4;
    let b1 = f(off, hid)?;
    off += hid * 4;
    let w2 = f(off, hid * keep_len)?;
    off += hid * keep_len * 4;
    let b2 = f(off, keep_len)?;
    off += keep_len * 4;
    if off != b.len() {
        return None;
    }
    Some(FpModel { hid, mask, keep, w1, b1, w2, b2 })
}

fn fp_forward(m: &FpModel, x: &[f32]) -> Vec<u64> {
    let mut h = vec![0f32; m.hid];
    for j in 0..m.hid {
        let mut s = m.b1[j];
        for i in 0..x.len().min(FP_INDIM) {
            s += x[i] * m.w1[i * m.hid + j];
        }
        h[j] = if s > 0.0 { s } else { 0.0 };
    }
    // Pruned output: pred bit n <-> head bit keep[n] (identity when unpruned).
    // w2/b2 are pruned [hid*O]/[O]: row n holds head bit keep[n].
    let o = m.keep.len();
    let mut out = vec![0u64; (o + 63) / 64];
    for n in 0..o {
        let mut s = m.b2[n];
        for j in 0..m.hid {
            s += h[j] * m.w2[j * o + n];
        }
        // strict >0.5 matches train_fp.rs (P = predict > 0.5): zero-evidence
        // (sigmoid(0)=0.5) predicts 0, not 1.
        if 1.0 / (1.0 + (-s).exp()) > 0.5 {
            out[n / 64] |= 1u64 << (n % 64);
        }
    }
    out
}

/// Tanimoto of a pruned prediction against a full-width candidate truth:
/// both sides mapped through the model's keep-list (mirrors the train
/// holdout, which maps trues through keep before comparing).
fn pruned_tanimoto(q: &[u64], cf: &[u64; 32], keep: &[u32]) -> f64 {
    let (mut inter, mut union) = (0u32, 0u32);
    for (n, &bit) in keep.iter().enumerate() {
        let p = (q[n / 64] >> (n % 64)) & 1;
        let b = bit as usize;
        let c = (cf[b / 64] >> (b % 64)) & 1;
        inter += (p & c) as u32;
        union += (p | c) as u32;
    }
    if union == 0 {
        0.0
    } else {
        inter as f64 / union as f64
    }
}

/// dump-fp: stdin {"keys":[],"smiles":[]} -> stdout {"bits":{key:hex512},"n":N}.
/// Labels for train_fp.rs — same rust-chem Morgan code that scores candidates.
fn dump_fp_main() {
    let mut buf = String::new();
    std::io::Read::read_to_string(&mut std::io::stdin(), &mut buf).expect("dump-fp: read stdin");
    #[derive(serde::Deserialize)]
    struct In {
        keys: Vec<String>,
        smiles: Vec<String>,
    }
    let inp: In = serde_json::from_str(&buf).expect("dump-fp: parse");
    let mut bits: HashMap<String, String> = HashMap::with_capacity(inp.keys.len());
    for (k, s) in inp.keys.iter().zip(inp.smiles.iter()) {
        let w = chem::morgan_bits_2048(s);
        let mut hx = String::with_capacity(512);
        for word in w {
            hx.push_str(&format!("{:016x}", word));
        }
        bits.insert(k.clone(), hx);
    }
    let n = bits.len();
    println!("{}", serde_json::json!({"bits": bits, "n": n}));
}

#[derive(Deserialize)]
struct RawSpec {
    mzs: Vec<f64>,
    ints: Vec<f64>,
    prec: f64,
    /// Single collision energy in eV (None = unknown or merged ramp).
    #[serde(default)]
    ce: Option<f64>,
    /// Raw adduct string (None = unknown; mapped to a slot in prepare()).
    #[serde(default)]
    adduct: Option<String>,
    /// Raw instrument-type string (None = unknown; mapped in prepare()).
    #[serde(default)]
    inst: Option<String>,
}

/// One library table chunk (preload protocol v2): per-query messages carry
/// keys only, so the ~1MB/query JSON transfer+parse+re-prepare — ~70% of
/// per-query time on the profile — happens exactly once per engine.
#[derive(Deserialize)]
struct PreloadChunk {
    keys: Vec<String>,
    smiles: Vec<String>,
    neutrals: Vec<Option<f64>>,
    specs: Vec<Vec<RawSpec>>,
}

#[derive(Deserialize)]
struct EngineIn {
    #[serde(default)]
    q: Option<RawSpec>,
    #[serde(default)]
    qs: Option<Vec<RawSpec>>,
    #[serde(default)]
    qnms: Option<Vec<Option<f64>>>,
    #[serde(default)]
    qis: Option<Vec<i64>>,
    #[serde(default)]
    cand_keys: Option<Vec<String>>,
    #[serde(default)]
    pool_keys: Option<Vec<String>>,
    #[serde(default)]
    qi: Option<i64>,
    #[serde(default)]
    qnm: Option<f64>,
    /// E1: query as a slim store row index. The engine resolves
    /// (mzs, ints, prec, ce) from its own store — zero query-spectra JSON.
    /// None = full `q` RawSpec as before.
    #[serde(default)]
    qrow: Option<usize>,
    #[serde(default)]
    preload: Option<PreloadChunk>,
    #[serde(default)]
    preload_done: Option<bool>,
    /// E2-pool parity: engine-side mirror of run.py select_task selection.
    /// Python sends one per selected query; the engine rebuilds the neutral
    /// window + analog pool from its slim store and returns both lists.
    /// qrows (class2/cross) or held keys (class3) define the library split.
    /// ORACLE staged-truth: this query's truth key. When present, the engine
    /// echoes the key's 1-indexed position in each variant's FULL fused-score
    /// order (0 = absent/unranked) as oracle_rank. Measure-only: never
    /// reorders, never filters (post-fixups apply to top-25 lists only, so
    /// oracle runs refuse mass-replace/lossgate).
    #[serde(default)]
    oracle_truth: Option<String>,
    #[serde(default)]
    pool_check: Option<PoolCheck>,
    /// R3 select parity: engine rebuilds the FULL select_task output
    /// (neutral window + FPPM gate over pool tables + analog pool).
    /// Python compares key-for-key (r3sel rider); selection stays Python's.
    #[serde(default)]
    select: Option<SelectIn>,
}

#[derive(Deserialize)]
struct PoolCheck {
    qnm: Option<f64>,
    prec_q: f64,
    ppm: f64,
    mask: String,
    qrows: Vec<usize>,
    held: Vec<String>,
    #[serde(default)]
    phonebook: bool,
}

/// R3 select parity: full-selection mirror (pool_check + FPPM gate).
/// fppm_ppm mirrors run.py formula_ppm (0 = gate off, like fppm_filter).
#[derive(Deserialize)]
struct SelectIn {
    qnm: Option<f64>,
    prec_q: f64,
    ppm: f64,
    fppm_ppm: f64,
    mask: String,
    qrows: Vec<usize>,
    held: Vec<String>,
    #[serde(default)]
    phonebook: bool,
}

#[derive(Serialize)]
struct SelectOut {
    cand_keys: Vec<String>,
    pool_keys: Vec<String>,
}

#[derive(Serialize)]
struct SelectReply {
    select: Option<SelectOut>,
}

#[derive(Serialize)]
struct PoolCheckOut {
    cand_keys: Vec<String>,
    pool_keys: Vec<String>,
}

#[derive(Serialize)]
struct PoolCheckReply {
    pool_check: Option<PoolCheckOut>,
}

#[derive(Serialize)]
struct EngineReply {
    ranked: HashMap<String, Vec<String>>,
    pools: usize,
    /// v8 rank-1-by-mass: lib-leader |ppm-CENTER|>5.0 && lib<0.9 would swap. Info only.
    mass_swap: bool,
    /// I6 funnel recall probe: first-K pool keys in funnel output order.
    /// None unless recall_topk > 0. Python scores truth retention offline.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    prefilter_topk: Option<Vec<String>>,
    /// LGBM pairs: per-candidate channel scores, present only when
    /// params.dump_scores > 0.5. Keys = channel, values = per-cand floats
    /// in the query's cand_keys order. Zero extra math (cols clone).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    scores: Option<HashMap<String, Vec<f64>>>,
    /// LGBM pairs: engine-side column order for scores (B1 held-strip +
    /// missing-slim keys shorten columns vs sent cand_keys; Python aligns
    /// by this order instead of length-guessing). Dump-only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    score_keys: Option<Vec<String>>,
    /// ORACLE staged-truth rank echo (variant -> 1-indexed full-order rank,
    /// 0 = absent/unranked). Present only when the query carried oracle_truth;
    /// skipped otherwise, so legacy JSON is byte-identical.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    oracle_rank: Option<HashMap<String, u64>>,
    /// per-query stage timings ms (measure-first: worker stderr is DEVNULLed
    /// by the launcher, so timings ride home in the reply and land in logs
    /// via the Python heartbeat line). 8 stages: parse,qprep,cands,pool,
    /// funnel,analog,chan,fuse. Observation only — never touches scoring.
    timing: Vec<f64>,
}

#[derive(Serialize)]
struct Ready {
    ready: bool,
}

struct CandData {
    key: String,
    specs: Vec<CSpectra>,
    fp: Option<[u64; 32]>,
    neutral: Option<f64>,
    formula: Option<BTreeMap<String, u32>>,
}

/// Preloaded library table entry (protocol v2): raw spectra + smiles stored
/// at preload; prepared CSpectra + fingerprint computed on first use and
/// cached (M209). Pool uses specs[0]; candidates use all specs.
struct TableEntry {
    raw: Vec<RawSpec>,
    specs: Option<Vec<CSpectra>>,
    smiles: String,
    fp: Option<[u64; 32]>,
    neutral: Option<f64>,
    formula: Option<BTreeMap<String, u32>>,
}

/// M209: prepare-on-first-use. prepare() is a pure function of (raw spectra,
/// qpeak, qloss) and morgan_bits_2048 a pure function of smiles, so cached
/// values equal the old eager-preload values bit-for-bit — only the WHEN
/// changes. Raw is dropped after preparing to bound engine memory:
/// raw(untouched keys) + prepared(touched keys).
fn ensure_prepared(e: &mut TableEntry, qpeak: f64, qloss: f64) {
    if e.specs.is_none() {
        let specs: Vec<CSpectra> = e
            .raw
            .iter()
            .map(|s| prepare(&s.mzs, &s.ints, s.prec, qpeak, qloss, s.ce, s.adduct.as_deref(), s.inst.as_deref()))
            .collect();
        e.specs = Some(specs);
        e.raw = Vec::new();
        // parsed once with the spectra (None = unparseable, not retried).
        e.formula = formula_counts(&e.smiles);
    }
    if e.fp.is_none() {
        e.fp = Some(morgan_bits_2048(&e.smiles));
    }
}

/// E1: key -> slim row indices + key position (ints only; spectra resolve
/// lazily per touched key, M209 pattern — untouched keys cost indices only).
fn build_key_maps(
    s: &slim::SlimStore,
) -> (HashMap<String, Vec<usize>>, HashMap<String, usize>) {
    let mut rows: HashMap<String, Vec<usize>> = HashMap::with_capacity(s.keys.len());
    let mut pos: HashMap<String, usize> = HashMap::with_capacity(s.keys.len());
    for (i, k) in s.keys.iter().enumerate() {
        pos.insert(k.clone(), i);
        rows.insert(k.clone(), Vec::new());
    }
    for (r, ki) in s.key_idx.iter().enumerate() {
        if let Some(v) = s.keys.get(*ki as usize).and_then(|k| rows.get_mut(k)) {
            v.push(r);
        }
    }
    (rows, pos)
}

/// E2-pool: neutral-sorted + prec-sorted library views, built once per split.
/// Mirrors run.py select_task inputs: neutral arrays cover ALL store keys
/// (byte-sorted, stable NaN-last = numpy stable argsort over sorted ukeys);
/// prec arrays cover LIBRARY keys only (first library-row prec per key,
/// stable sort by prec, ties in key-index order = Python key_idx grouping).
/// ASSUMPTIONS (bench-arbitrated, pool parity key-for-key): store keys ==
/// table keys; builder per-key neutral == structs median; slim row order ==
/// parquet row order; slim prec bit-identical to parquet prec.
struct PoolArrays {
    masses: Vec<f64>,
    skeys: Vec<String>,
    precs: Vec<f64>,
    pkeys: Vec<String>,
}

fn build_pool_arrays(
    st: &slim::SlimStore,
    pos: &std::collections::HashMap<String, usize>,
    _mask: &str,
    _qrows: &[usize],
    held: &[String],
    phonebook: bool,
) -> PoolArrays {
    // neutral view: all keys.
    let mut keys_sorted: Vec<String> = st.keys.clone();
    keys_sorted.sort();
    let mut neut: Vec<(f64, String)> = keys_sorted
        .into_iter()
        .map(|k| {
            let n = pos
                .get(&k)
                .and_then(|&p| st.neutrals[p])
                .filter(|v| *v == *v);
            (n.unwrap_or(f64::NAN), k)
        })
        .collect();
    neut.sort_by(|a, b| match (a.0.is_nan(), b.0.is_nan()) {
        (false, false) => a
            .0
            .partial_cmp(&b.0)
            .unwrap_or(std::cmp::Ordering::Equal),
        (false, true) => std::cmp::Ordering::Less,
        (true, false) => std::cmp::Ordering::Greater,
        (true, true) => std::cmp::Ordering::Equal,
    });
    // stable: equal/NaN keep byte-sorted key order = numpy stable semantics.
    let masses: Vec<f64> = neut.iter().map(|(n, _)| *n).collect();
    let skeys: Vec<String> = neut.into_iter().map(|(_, k)| k).collect();
    // prec view: library keys only. Non-phonebook arms exclude held KEYS
    // (PHONEBOOK-STRIP 2026-11-24: every spectrum of a test molecule leaves
    // the library — mirrors validation.split_* exactly; query rows' keys are
    // in held, so row exclusion is subsumed. qrows stay in the cache key).
    // Phonebook arm lifts the exclusion (split phonebook=True keeps held keys
    // IN the library); without this the engine pool drops held truths that
    // Python keeps, and parity fails pool-only by exactly those keys.
    let key_excl: std::collections::HashSet<&str> =
        held.iter().map(|x| x.as_str()).collect();
    let mut first: std::collections::HashMap<usize, (f64, String)> =
        std::collections::HashMap::new();
    for (r, ki) in st.key_idx.iter().enumerate() {
        let ki = *ki as usize;
        let k = match st.keys.get(ki) {
            Some(k) => k,
            None => continue,
        };
        let excluded = !phonebook && key_excl.contains(k.as_str());
        if excluded {
            continue;
        }
        first.entry(ki).or_insert((st.prec[r], k.clone()));
    }
    let mut pairs: Vec<(usize, f64, String)> = first
        .into_iter()
        .map(|(ki, (p, k))| (ki, p, k))
        .collect();
    pairs.sort_by_key(|(ki, _, _)| *ki);
    pairs.sort_by(|a, b| {
        a.1.partial_cmp(&b.1)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    // stable: prec ties keep key-index order = Python key_idx grouping order.
    let precs: Vec<f64> = pairs.iter().map(|(_, p, _)| *p).collect();
    let pkeys: Vec<String> = pairs.into_iter().map(|(_, _, k)| k).collect();
    PoolArrays {
        masses,
        skeys,
        precs,
        pkeys,
    }
}

/// E1: build one TableEntry straight from the slim store (same floats the
/// preload path would have carried — bit-identical input to
/// ensure_prepared, so scoring is unchanged).
fn entry_from_slim(
    s: &slim::SlimStore,
    pos: &HashMap<String, usize>,
    rows: &[usize],
    key: &str,
) -> TableEntry {
    let mut raw = Vec::with_capacity(rows.len());
    for &r in rows {
        let (m, ii) = slim::row_spec(s, r);
        raw.push(RawSpec {
            mzs: m.to_vec(),
            ints: ii.to_vec(),
            prec: s.prec[r],
            ce: slim::row_ce(s, r),
            adduct: slim::row_adduct(s, r).map(|x| x.to_string()),
            inst: slim::row_instrument(s, r).map(|x| x.to_string()),
        });
    }
    TableEntry {
        raw,
        specs: None,
        smiles: s.smiles.get(key).cloned().unwrap_or_default(),
        fp: None,
        neutral: pos.get(key).and_then(|&p| s.neutrals[p]),
        formula: None,
    }
}

/// E1: resolve one key, filling the table from slim on first touch.
/// Unknown keys (absent from the store) stay absent — same skip semantics
/// as the preload path (M217), so coverage behavior is unchanged.
fn ensure_key(
    table: &mut HashMap<String, TableEntry>,
    store: Option<&slim::SlimStore>,
    rows: &HashMap<String, Vec<usize>>,
    pos: &HashMap<String, usize>,
    held: &std::collections::HashSet<String>,
    key: &str,
) {
    if table.contains_key(key) {
        return;
    }
    // B1 held-row filter: held keys stay metadata-only (specs empty).
    if held.contains(key) {
        return;
    }
    if let (Some(st), Some(rr)) = (store, rows.get(key)) {
        table.insert(key.to_string(), entry_from_slim(st, pos, rr, key));
    }
}

/// R2: collision-energy band. Query and library CE are single eV values
/// (merged ramps arrive as None from the launcher); bands split the three
/// acquisition energies the test set uses (20 / 40 / 60 eV).
fn ce_band(ce: f64) -> u8 {
    if ce <= 25.0 {
        0
    } else if ce <= 50.0 {
        1
    } else {
        2
    }
}

/// R2: diagnostic neutral losses (exact monoisotopic masses, verified by
/// arithmetic 2026-11-23): water, ammonia, CO, CO2, formic acid, hexose,
/// glucuronide, deoxyhexose. Match tolerance is absolute Da (fragment side).
const DIAG_LOSSES: [(f64, &[(&str, u32)]); 8] = [
    (18.010565, &[("H", 2), ("O", 1)]),
    (17.026549, &[("N", 1), ("H", 3)]),
    (27.994915, &[("C", 1), ("O", 1)]),
    (43.989829, &[("C", 1), ("O", 2)]),
    (46.005479, &[("C", 1), ("H", 2), ("O", 2)]),
    (162.052823, &[("C", 6), ("H", 10), ("O", 5)]),
    (176.032088, &[("C", 6), ("H", 8), ("O", 6)]),
    (146.057909, &[("C", 6), ("H", 10), ("O", 4)]),
];
const LOSS_TOL_DA: f64 = 0.02;

fn el_norm(el: &str) -> String {
    let mut c = el.chars();
    match c.next() {
        None => "C".to_string(),
        Some(f) => {
            let mut s = f.to_ascii_uppercase().to_string();
            for ch in c {
                s.push(ch.to_ascii_lowercase());
            }
            s
        }
    }
}

/// R2: atom counts from a SMILES via the chem parser. The parser stores
/// implicit H as 0 on unbracketed atoms, so implicit H is reconstructed from
/// standard organic valences minus bond-order sums (bracket/charged atoms
/// carry their own explicit h and are trusted as-is). The rule errs toward
/// OVERCOUNTING H, which is the fail-safe direction for a demotion gate
/// (extra H never wrongly demotes; missing H could).
pub(crate) fn formula_counts(smiles: &str) -> Option<BTreeMap<String, u32>> {
    let mol = parse_smiles(smiles)?;
    if mol.atoms.is_empty() {
        return None;
    }
    let mut bond_sum = vec![0u32; mol.atoms.len()];
    for &(a, b, o) in &mol.bonds {
        if a < bond_sum.len() && b < bond_sum.len() {
            bond_sum[a] += o as u32;
            bond_sum[b] += o as u32;
        }
    }
    let mut m = BTreeMap::new();
    for (i, a) in mol.atoms.iter().enumerate() {
        let e = el_norm(&a.el);
        *m.entry(e.clone()).or_insert(0) += 1;
        let h = if a.h > 0 || a.charge != 0 {
            a.h
        } else if a.aromatic && e == "N" {
            0 // bare aromatic n is pyridine-like (pyrrole arrives bracketed)
        } else {
            let v: u32 = match e.as_str() {
                "C" => {
                    if a.aromatic {
                        3
                    } else {
                        4
                    }
                }
                "N" => 3,
                "O" | "S" => 2,
                "P" => 3,
                "F" | "Cl" | "Br" | "I" => 1,
                _ => 4,
            };
            v.saturating_sub(bond_sum[i])
        };
        if h > 0 {
            *m.entry("H".to_string()).or_insert(0) += h;
        }
    }
    Some(m)
}

/// R2: diagnostic-loss gate fraction for one candidate: of the diagnostic
/// neutral losses observed in the query (prec - frag within LOSS_TOL_DA),
/// how many have atoms ⊆ candidate formula. Vacuous (no losses observed or
/// no formula) scores 1.0 — the gate only demotes, never promotes.
fn gate_frac(qmz: &[f64], qprec: f64, formula: Option<&BTreeMap<String, u32>>) -> f64 {
    let mut observed = 0u32;
    let mut explained = 0u32;
    for &(lmass, atoms) in DIAG_LOSSES.iter() {
        let mut seen = false;
        for &m in qmz {
            if m < qprec && (qprec - m - lmass).abs() <= LOSS_TOL_DA {
                seen = true;
                break;
            }
        }
        if !seen {
            continue;
        }
        observed += 1;
        match formula {
            None => explained += 1,
            Some(f) => {
                let mut ok = true;
                for &(el, n) in atoms.iter() {
                    if f.get(el).copied().unwrap_or(0) < n {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    explained += 1;
                }
            }
        }
    }
    if observed == 0 {
        1.0
    } else {
        explained as f64 / observed as f64
    }
}

/// R2: loss-gate demotion — stable-partition one ranked list so gate-passing
/// keys keep their relative order ahead of failing ones. Passing = gate
/// fraction 1.0 (fully explained or vacuous).
fn partition_by_gate(list: &mut Vec<String>, gate_of: &HashMap<String, f64>) {
    if list.is_empty() {
        return;
    }
    let mut pass = Vec::with_capacity(list.len());
    let mut fail = Vec::with_capacity(list.len());
    for k in list.drain(..) {
        if gate_of.get(&k).copied().unwrap_or(1.0) >= 1.0 - 1e-12 {
            pass.push(k);
        } else {
            fail.push(k);
        }
    }
    list.extend(pass);
    list.extend(fail);
}

/// R2: dynamic spectral-entropy weight exponent (Li & Fiehn shape): sparse
/// spectra (S < 3 nats) boost minor peaks, busy spectra stay linear.
fn entropy_exp(rel: &[f64]) -> f64 {
    let sum: f64 = rel.iter().sum();
    if !(sum > 0.0) {
        return 1.0;
    }
    let mut s = 0.0;
    for &x in rel {
        if x > 0.0 {
            let p = x / sum;
            s -= p * p.ln();
        }
    }
    if s < 3.0 {
        0.25 + 0.25 * s
    } else {
        1.0
    }
}

/// R2: entropy-weighted cosine. Relative intensities recovered as w^2
/// (clean stores sqrt), raised to the dynamic exponent, cosine-normalized.
/// Self-match is exactly 1.0 (same accumulation order both sides).
/// Restored with lib (library-recall channel).
fn ent_row(qmz: &[f64], qw: &[f64], smz: &[f64], sw: &[f64], tol: f64) -> f64 {
    if qmz.is_empty() || smz.is_empty() {
        return 0.0;
    }
    let qe = entropy_exp(&qw.iter().map(|x| x * x).collect::<Vec<f64>>());
    let se = entropy_exp(&sw.iter().map(|x| x * x).collect::<Vec<f64>>());
    let qew: Vec<f64> = qw.iter().map(|x| (x * x).powf(qe)).collect();
    let sew: Vec<f64> = sw.iter().map(|x| (x * x).powf(se)).collect();
    let qn: f64 = qew.iter().map(|x| x * x).sum();
    let sn: f64 = sew.iter().map(|x| x * x).sum();
    let den = (qn * sn).sqrt();
    if !(den > 0.0) {
        return 0.0;
    }
    match_dot(qmz, &qew, smz, &sew, 0.0, tol) / den
}

/// IBN (ibnmarzuk 2026, Apache-2.0, classical library search, no torch):
/// precursor-windowed library + clean (floor 0.01, mz>0.5, prec+2, top-64,
/// sqrt + L2) + modified-cosine (per-peak min direct/shift greedy best-match
/// with used flags) + Li-et-al spectral-entropy similarity on the mixed
/// spectrum + fused 0.55*cos+0.45*ent + RRF k=60 across query spectra per
/// molecule + neutral-mass fill. Deps replaced: numpy/pandas -> Rust only.
/// New channels here are STANDALONE (ranked, NOT fused into z/pure/cascade)
/// so every existing variant stays bit-identical (lossless, additive).
/// L2-normalize copies inside (clean stores sqrt unnormalized; ibn math
/// needs sqrt+L2): cosine identical either way, entropy proportions exact.
fn ibn_l2norm(xs: &[f64]) -> Vec<f64> {
    let n: f64 = xs.iter().map(|x| x * x).sum();
    let d = n.sqrt();
    if !(d > 0.0) {
        return xs.to_vec();
    }
    xs.iter().map(|x| x / d).collect()
}

fn ibn_greedy_dot(
    mz_a: &[f64], int_a: &[f64], mz_b: &[f64], int_b: &[f64], shift: f64, tol: f64,
) -> (f64, f64, f64) {
    if mz_a.is_empty() || mz_b.is_empty() {
        let na: f64 = int_a.iter().map(|x| x * x).sum();
        let nb: f64 = int_b.iter().map(|x| x * x).sum();
        return (0.0, na, nb);
    }
    let mut used = vec![false; mz_b.len()];
    let mut dot = 0.0f64;
    for (i, (&ma, &ia)) in mz_a.iter().zip(int_a.iter()).enumerate() {
        let _ = i;
        let mut best: Option<usize> = None;
        let mut best_d = tol + 1.0;
        for (j, &mb) in mz_b.iter().enumerate() {
            if used[j] {
                continue;
            }
            let d_direct = (ma - mb).abs();
            let d_shift = (ma - mb - shift).abs();
            let d = if d_direct <= d_shift { d_direct } else { d_shift };
            if d <= tol && d < best_d {
                best_d = d;
                best = Some(j);
            }
        }
        if let Some(j) = best {
            used[j] = true;
            dot += ia * int_b[j];
        }
    }
    let na: f64 = int_a.iter().map(|x| x * x).sum();
    let nb: f64 = int_b.iter().map(|x| x * x).sum();
    (dot, na, nb)
}

fn ibn_modified_cosine(
    qmz: &[f64], qw: &[f64], smz: &[f64], sw: &[f64],
    qprec: f64, sprec: f64, tol: f64,
) -> f64 {
    if qmz.is_empty() || smz.is_empty() {
        return 0.0;
    }
    let qa = ibn_l2norm(qw);
    let sa = ibn_l2norm(sw);
    let (dot, na, nb) = ibn_greedy_dot(qmz, &qa, smz, &sa, qprec - sprec, tol);
    let den = (na * nb).sqrt();
    if !(den > 0.0) {
        return 0.0;
    }
    (dot / den).clamp(0.0, 1.0)
}

fn ibn_entropy(ints: &[f64]) -> f64 {
    let s: f64 = ints.iter().sum();
    if !(s > 0.0) {
        return 0.0;
    }
    let mut e = 0.0f64;
    for &x in ints {
        if x > 0.0 {
            let p = x / s;
            e -= p * p.ln();
        }
    }
    e
}

fn ibn_entropy_similarity(
    qmz: &[f64], qw: &[f64], smz: &[f64], sw: &[f64], tol: f64,
) -> f64 {
    if qmz.is_empty() || smz.is_empty() {
        return 0.0;
    }
    let qa: Vec<f64> = ibn_l2norm(qw).iter().map(|x| x.max(0.0)).collect();
    let sa: Vec<f64> = ibn_l2norm(sw).iter().map(|x| x.max(0.0)).collect();
    let mut used = vec![false; smz.len()];
    let mut mixed: Vec<f64> = Vec::with_capacity(qa.len() + sa.len());
    for (i, &ma) in qmz.iter().enumerate() {
        let mut best: Option<usize> = None;
        let mut best_d = tol + 1.0;
        for (j, &mb) in smz.iter().enumerate() {
            if used[j] {
                continue;
            }
            let d = (ma - mb).abs();
            if d <= tol && d < best_d {
                best_d = d;
                best = Some(j);
            }
        }
        if let Some(j) = best {
            used[j] = true;
            mixed.push(qa[i] + sa[j]);
        } else {
            mixed.push(qa[i]);
        }
    }
    for (j, &b) in sa.iter().enumerate() {
        if !used[j] {
            mixed.push(b);
        }
    }
    let ea = ibn_entropy(&qa);
    let eb = ibn_entropy(&sa);
    let em = ibn_entropy(&mixed);
    let den = ea + eb;
    if !(den > 0.0) {
        return 0.0;
    }
    (1.0 - (2.0 * em - ea - eb) / den).clamp(0.0, 1.0)
}

fn ibn_fused_score(
    qmz: &[f64], qw: &[f64], smz: &[f64], sw: &[f64],
    qprec: f64, sprec: f64, tol: f64,
) -> f64 {
    0.55 * ibn_modified_cosine(qmz, qw, smz, sw, qprec, sprec, tol)
        + 0.45 * ibn_entropy_similarity(qmz, qw, smz, sw, tol)
}

/// S2 cleavage score for one candidate: explained-intensity fraction of the
/// query's cleaned peaks by the candidate's ≤2-bond cleavage fragments.
/// tol 0.02 Da (fragment side). No frags / no peaks -> 0.0 (no evidence).
fn cleavage_score(qmz: &[f64], qw: &[f64], smiles: &str) -> f64 {
    cleavage_score_shift(qmz, qw, smiles, None)
}

fn cleavage_score_shift(qmz: &[f64], qw: &[f64], smiles: &str, ashift: Option<f64>) -> f64 {
    let frags = ionized_all(smiles, 0.0, ashift);
    if frags.is_empty() {
        return 0.0;
    }
    explained_frac(qmz, qw, &frags, 0.02)
}

/// P2 tree channel (E178): tree_score over cleavage frags ∪ {prec − known loss}.
/// Single coherent score, no weights. Vacuous -> 0.0. NOT fused anywhere yet
/// (standalone ranked variant, like gate/ent/libce).
fn tree_channel(qmz: &[f64], qw: &[f64], prec: f64, smiles: &str) -> f64 {
    tree_channel_shift(qmz, qw, prec, smiles, None)
}

fn tree_channel_shift(qmz: &[f64], qw: &[f64], prec: f64, smiles: &str, ashift: Option<f64>) -> f64 {
    let all = ionized_all(smiles, prec, ashift);
    if all.is_empty() {
        return 0.0;
    }
    tree_score(qmz, qw, &all, 0.02, 0.3)
}

/// P4 Hungarian assignment (E171): optimal peak<->frag matching condiment.
/// Square min-assignment via Kuhn-Munkres potentials, O(n^3), n<=32.
/// Cost matrix is row-major n*n; dummy dropout columns are padded by the
/// caller at fixed cost so chimeric noise stays unmatched. Pure, no alloc
/// beyond fixed stacks. Returns total minimum cost. NO VARIANTS wiring in
/// this bit (engine fn only, A/B owed later).
pub fn hungarian_total(cost: &[Vec<f64>]) -> f64 {
    let n = cost.len();
    if n == 0 {
        return 0.0;
    }
    debug_assert!(n <= 32, "hungarian: shortlist only");
    for row in cost {
        debug_assert_eq!(row.len(), n);
    }
    let mut u = [0.0f64; 33];
    let mut v = [0.0f64; 33];
    let mut p = [0usize; 33];
    let mut way = [0usize; 33];
    for i in 1..=n {
        p[0] = i;
        let mut j0 = 0usize;
        let mut minv = [f64::INFINITY; 33];
        let mut used = [false; 33];
        loop {
            used[j0] = true;
            let i0 = p[j0];
            let mut delta = f64::INFINITY;
            let mut j1 = 0usize;
            for j in 1..=n {
                if !used[j] {
                    let cur = cost[i0 - 1][j - 1] - u[i0] - v[j];
                    if cur < minv[j] {
                        minv[j] = cur;
                        way[j] = j0;
                    }
                    if minv[j] < delta {
                        delta = minv[j];
                        j1 = j;
                    }
                }
            }
            for j in 0..=n {
                if used[j] {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
            if p[j0] == 0 {
                break;
            }
        }
        loop {
            let j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
            if j0 == 0 {
                break;
            }
        }
    }
    let mut total = 0.0;
    for j in 1..=n {
        let i = p[j];
        if i > 0 {
            total += cost[i - 1][j - 1];
        }
    }
    total
}

/// P4 Hungarian channel (E171 v2, 2026-12-14): optimal peak<->frag assignment,
/// intensity-weighted (closes the v1 intensity-blind gap: 118 demotions).
/// obs top-30 peaks by intensity vs candidate frags (truncated 64); square
/// padded with dropout dummies. Row weight w = qw/max_qw over the top-30
/// (uniform fallback); cost = min(|mz-f|/tol, D) * w, dummy = D * w.
/// score = 1 - total/((sum_w + npad) * D) in [0,1]; vacuous -> 0.
/// Pins preserved (mirror scratch/gen/hungchan-mirror.json): uniform weights
/// reproduce v1 exactly; exact frags 1.0; far-shifted 0.0.
pub fn hungarian_channel(qmz: &[f64], qw: &[f64], frags: &[f64], tol_da: f64) -> f64 {
    const D: f64 = 1.0;
    const TOP: usize = 30;
    const MAXF: usize = 64;
    if qmz.is_empty() || frags.is_empty() {
        return 0.0;
    }
    let mut order: Vec<usize> = (0..qmz.len()).collect();
    order.sort_by(|&a, &b| qw[b].partial_cmp(&qw[a]).unwrap());
    order.truncate(TOP.min(qmz.len()));
    // v2 intensity weights (row weight = qw/max_qw; uniform fallback).
    let mut wmax: f64 = 0.0;
    for &qi in order.iter() {
        let w = qw.get(qi).copied().unwrap_or(0.0);
        if w == w && w > wmax {
            wmax = w;
        }
    }
    let mut wrow = vec![1.0f64; order.len()];
    if wmax > 0.0 {
        for (r, &qi) in order.iter().enumerate() {
            let w = qw.get(qi).copied().unwrap_or(0.0);
            wrow[r] = if w == w && w > 0.0 { w / wmax } else { 0.0 };
        }
    }
    let nf = frags.len().min(MAXF);
    let n = order.len().max(nf);
    let mut cost = vec![vec![D; n]; n];
    for (r, &qi) in order.iter().enumerate() {
        let wr = wrow[r];
        for (c, &f) in frags.iter().take(nf).enumerate() {
            let err = (qmz[qi] - f).abs() / tol_da;
            cost[r][c] = err.min(D) * wr;
        }
        for c in nf..n {
            cost[r][c] = D * wr;
        }
    }
    // Kuhn-Munkres on the padded square (same algorithm as hungarian_total).
    let nn = cost.len();
    let mut u = vec![0.0f64; nn + 1];
    let mut v = vec![0.0f64; nn + 1];
    let mut p = vec![0usize; nn + 1];
    let mut way = vec![0usize; nn + 1];
    for i in 1..=nn {
        p[0] = i;
        let mut j0 = 0usize;
        let mut minv = vec![f64::INFINITY; nn + 1];
        let mut used = vec![false; nn + 1];
        loop {
            used[j0] = true;
            let i0 = p[j0];
            let mut delta = f64::INFINITY;
            let mut j1 = 0usize;
            for j in 1..=nn {
                if !used[j] {
                    let cur = cost[i0 - 1][j - 1] - u[i0] - v[j];
                    if cur < minv[j] {
                        minv[j] = cur;
                        way[j] = j0;
                    }
                    if minv[j] < delta {
                        delta = minv[j];
                        j1 = j;
                    }
                }
            }
            for j in 0..=nn {
                if used[j] {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
            if p[j0] == 0 {
                break;
            }
        }
        loop {
            let j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
            if j0 == 0 {
                break;
            }
        }
    }
    let mut total = 0.0;
    for j in 1..=nn {
        let i = p[j];
        if i > 0 {
            total += cost[i - 1][j - 1];
        }
    }
    let mut denom = (n - order.len()) as f64 * D;
    for &w in wrow.iter() {
        denom += w * D;
    }
    if !(denom > 0.0) {
        return 0.0;
    }
    (1.0 - total / denom).max(0.0).min(1.0)
}

/// P4 hung wire: optimal-assignment score over cleavage frags ∪ {prec − loss}.
/// Same evidence set as tree_channel; different math (assignment vs fraction).
/// Vacuous -> 0.0. Ranked standalone; A/B vs cosine decides the P4 join.
pub fn hung_channel(qmz: &[f64], qw: &[f64], prec: f64, smiles: &str) -> f64 {
    hung_channel_shift(qmz, qw, prec, smiles, None)
}

pub fn hung_channel_shift(qmz: &[f64], qw: &[f64], prec: f64, smiles: &str, ashift: Option<f64>) -> f64 {
    let all = ionized_all(smiles, prec, ashift);
    if all.is_empty() {
        return 0.0;
    }
    hungarian_channel(qmz, qw, &all, 0.02)
}

/// N-CE hungce helpers (CE-conditioned hungarian assignment).
/// CE-band agreement multiplier over the hungarian assignment channel.
/// Unknown CE on either side -> 1.0: never demotes blind (same quarantine
/// rule as fp/lgbm/np channels). Same R2 band -> 1.0; different -> 0.5.
/// R2 bands (ce_band, 25/50 eV cuts) are the engine's existing regime split.

/// First known library CE among a candidate's spectra (stable order).
/// None = candidate has no CE metadata (pool rows, uncut shapes).
fn cand_ce(specs: &[CSpectra]) -> Option<f64> {
    specs.iter().filter_map(|s| s.ce).next()
}

fn ce_agree(qce: Option<f64>, sce: Option<f64>) -> f64 {
    match (qce, sce) {
        (Some(q), Some(s)) => {
            if ce_band(q) == ce_band(s) {
                1.0
            } else {
                0.5
            }
        }
        _ => 1.0,
    }
}

/// CE-conditioned hungarian: hung assignment x band agreement.
/// qce unknown or candidate CE unknown -> identical to hung (multiplier 1.0).
/// Single-variable instrument duel vs hung: same assignment, CE gate only.
fn hungce_channel_shift(
    qmz: &[f64],
    qw: &[f64],
    prec: f64,
    smiles: &str,
    ashift: Option<f64>,
    qce: Option<f64>,
    sce: Option<f64>,
) -> f64 {
    hung_channel_shift(qmz, qw, prec, smiles, ashift) * ce_agree(qce, sce)
}

/// TBM-mini (CPU Protenix-TBM transfer): hung coarse x template-density fine.
/// Candidate-only Morgan density prior, NO query args (stronger than hungce:
/// not even qce/sce). None fp -> 0.0 support (fail-closed, symmetric).
/// Blend 0.35 (JS mirror honest +0.038 @ overlapping). Standalone, never fused.
fn tbm_fp_density(cfp: Option<[u64; 32]>) -> f64 {
    match cfp {
        None => 0.0,
        Some(fp) => {
            let pop: u32 = fp.iter().map(|w| w.count_ones()).sum();
            ((pop as f64) / 256.0).min(1.0)
        }
    }
}

fn tbm_adjust(hung: f64, support: f64) -> f64 {
    hung * (0.65 + 0.35 * support)
}

fn tbm_channel(hung: f64, cfp: Option<[u64; 32]>) -> f64 {
    tbm_adjust(hung, tbm_fp_density(cfp))
}

pub fn r532_discipline(hung: &[f64], tbm: &[f64], lib: &[f64]) -> Vec<f64> {
    const CAP: usize = 15;
    const LIB_GUARD: f64 = 0.825;
    const MARGIN: f64 = 0.02;
    let n = hung.len();
    if n == 0 {
        return Vec::new();
    }
    // coarse order by hung desc (stable)
    let mut ord: Vec<usize> = (0..n).collect();
    ord.sort_by(|&a, &b| {
        hung[b]
            .partial_cmp(&hung[a])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    // LIB_GUARD: confident coarse leader -> keep coarse (fail-closed)
    if lib.get(ord[0]).copied().unwrap_or(0.0) >= LIB_GUARD {
        return hung.to_vec();
    }
    // CAP15: only coarse top-K are adjustable; rest keep hung
    let k = CAP.min(n);
    // margin: adjusted winner must beat runner-up by MARGIN else keep coarse
    let mut top: Vec<usize> = ord[..k].to_vec();
    top.sort_by(|&a, &b| {
        tbm[b]
            .partial_cmp(&tbm[a])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    if top.len() >= 2 && tbm[top[0]] - tbm[top[1]] < MARGIN {
        return hung.to_vec();
    }
    let in_top = |i: usize| ord[..k].contains(&i);
    (0..n)
        .map(|i| if in_top(i) { tbm[i] } else { hung[i] })
        .collect()
}

/// K1S soup demotion (H_POSTK1 sim slice, sim-exact constant 0.5).
/// Standalone post-pass on hung; demote-only (0.5x) candidates whose
/// formula carries >=2 rare heteroatoms (P/S/F/Cl/Br/I). Unknown or
/// unparseable formula => untouched hung (fail-closed: never invents rank).
/// Demoting decoys can only hold-or-improve a CHNO truth's rank (monotonic);
/// hetero-truth impact is what the falsifier measures (paired l>0 shows it).
pub fn nrare_of_map(m: &std::collections::BTreeMap<String, u32>) -> bool {
    let mut n = 0u32;
    for e in ["P", "S", "F", "Cl", "Br", "I"] {
        if m.get(e).copied().unwrap_or(0) > 0 {
            n += 1;
        }
    }
    n >= 2
}

pub fn nrare_ge2(smiles: &str) -> bool {
    match formula_counts(smiles) {
        None => false,
        Some(m) => nrare_of_map(&m),
    }
}

/// Post-pass: vk1s[i] = vhung[i] * 0.5 if flagged else vhung[i].
pub fn k1s_soup(hung: &[f64], flag: &[bool]) -> Vec<f64> {
    hung.iter()
        .enumerate()
        .map(|(i, h)| {
            if *flag.get(i).unwrap_or(&false) {
                h * 0.5
            } else {
                *h
            }
        })
        .collect()
}

#[cfg(test)]
mod k1s_tests {
    use super::*;
    use std::collections::BTreeMap;

    fn close(a: &[f64], b: &[f64]) -> bool {
        a.len() == b.len() && a.iter().zip(b.iter()).all(|(x, y)| (x - y).abs() < 1e-12)
    }

    #[test]
    fn soup_demotes_flagged_only() {
        let out = k1s_soup(&[0.9, 0.8, 0.7], &[true, false, true]);
        assert!(close(&out, &[0.45, 0.8, 0.35]), "got {:?}", out);
    }

    #[test]
    fn soup_identity_when_clear() {
        let hung = vec![0.5; 20];
        let out = k1s_soup(&hung, &[false; 20]);
        assert!(close(&out, &hung), "clear must be byte-identical");
    }

    #[test]
    fn soup_empty_and_single() {
        assert!(k1s_soup(&[], &[]).is_empty());
        assert!(close(&k1s_soup(&[0.9], &[true]), &[0.45]));
        assert!(close(&k1s_soup(&[0.9], &[false]), &[0.9]));
    }

    #[test]
    fn nrare_map_counts_distinct_elements() {
        let mut m = BTreeMap::new();
        m.insert("P".to_string(), 1);
        m.insert("S".to_string(), 2);
        assert!(nrare_of_map(&m));
        let mut m2 = BTreeMap::new();
        m2.insert("Cl".to_string(), 3);
        assert!(!nrare_of_map(&m2), "one distinct rare is not enough");
        assert!(!nrare_of_map(&BTreeMap::new()));
    }

    #[test]
    fn nrare_parse_failclosed() {
        assert!(!nrare_ge2(""), "empty must not demote");
        assert!(!nrare_ge2("CCO"), "CHNO ethanol must not demote");
    }
}



#[cfg(test)]
mod r532c2_tests {
    use super::*;

    fn close(a: &[f64], b: &[f64]) -> bool {
        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-12)
    }

    #[test]
    fn guard_skip_is_byte_identical_to_coarse() {
        let hung = vec![0.9, 0.8, 0.7];
        let out = r532_discipline(&hung, &[0.5, 0.85, 0.6], &[0.9, 0.4, 0.4]);
        assert!(close(&out, &hung));
    }

    #[test]
    fn guard_boundary() {
        let hung = vec![0.9, 0.8, 0.7];
        let tbm = vec![0.5, 0.85, 0.6];
        // 0.825 trips (>=); 0.8249 adjusts
        assert!(close(
            &r532_discipline(&hung, &tbm, &[0.825, 0.4, 0.4]),
            &hung
        ));
        assert!(close(
            &r532_discipline(&hung, &tbm, &[0.8249, 0.4, 0.4]),
            &tbm
        ));
    }

    #[test]
    fn margin_fail_closed_and_boundary() {
        let hung = vec![0.9, 0.89];
        assert!(close(
            &r532_discipline(&hung, &[0.7, 0.7], &[0.5, 0.5]),
            &hung
        ));
        // diff 0.03 passes; 0.0199 keeps coarse
        assert!(close(
            &r532_discipline(&hung, &[0.73, 0.70], &[0.5, 0.5]),
            &[0.73, 0.70]
        ));
        assert!(close(
            &r532_discipline(&hung, &[0.7199, 0.70], &[0.5, 0.5]),
            &hung
        ));
    }

    #[test]
    fn cap15_below_cap_keeps_hung() {
        let hung: Vec<f64> = (0..20).map(|i| 1.0 - 0.05 * (i as f64)).collect();
        let mut tbm: Vec<f64> = (0..20).map(|i| 0.95 - 0.05 * (i as f64)).collect();
        tbm[19] = 0.99; // highest tbm, but below cap
        let out = r532_discipline(&hung, &tbm, &vec![0.5; 20]);
        assert!((out[19] - hung[19]).abs() < 1e-12);
        assert!((out[0] - tbm[0]).abs() < 1e-12);
    }

    #[test]
    fn single_and_empty() {
        assert!(close(&r532_discipline(&[0.9], &[0.65], &[0.5]), &[0.65]));
        assert!(r532_discipline(&[], &[], &[]).is_empty());
    }
}

#[cfg(test)]
mod tbm_mini_tests {
    use super::*;

    #[test]
    fn density_none_and_empty_are_zero() {
        assert_eq!(tbm_fp_density(None), 0.0);
        assert_eq!(tbm_fp_density(Some([0u64; 32])), 0.0);
    }

    #[test]
    fn adjust_blend_endpoints() {
        assert!((tbm_adjust(1.0, 0.0) - 0.65).abs() < 1e-12);
        assert!((tbm_adjust(1.0, 1.0) - 1.0).abs() < 1e-12);
        assert!((tbm_adjust(2.0, 0.5) - 2.0 * 0.825).abs() < 1e-12);
    }

    #[test]
    fn channel_no_fp_scales_hung() {
        assert!((tbm_channel(1.0, None) - 0.65).abs() < 1e-12);
    }

    #[test]
    fn density_deterministic() {
        let fp = [1u64, 2u64, 3u64, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        assert_eq!(tbm_fp_density(Some(fp)), tbm_fp_density(Some(fp)));
    }
}

#[cfg(test)]
mod ce_hungce_tests {
    use super::*;

    #[test]
    fn agree_never_demotes_blind() {
        assert_eq!(ce_agree(None, None), 1.0);
        assert_eq!(ce_agree(Some(30.0), None), 1.0);
        assert_eq!(ce_agree(None, Some(30.0)), 1.0);
    }

    #[test]
    fn agree_band_edges_mirror_ce_band() {
        assert_eq!(ce_agree(Some(20.0), Some(20.0)), 1.0);
        assert_eq!(ce_agree(Some(40.0), Some(45.0)), 1.0);
        assert_eq!(ce_agree(Some(60.0), Some(70.0)), 1.0);
        assert_eq!(ce_agree(Some(20.0), Some(40.0)), 0.5);
        assert_eq!(ce_agree(Some(25.0), Some(25.1)), 0.5);
        assert_eq!(ce_agree(Some(60.0), Some(20.0)), 0.5);
    }

    #[test]
    fn hungce_identity_when_blind() {
        let qmz = [100.0, 200.0];
        let qw = [1.0, 0.5];
        let a = hung_channel_shift(&qmz, &qw, 201.0, "CCO", None);
        let b = hungce_channel_shift(&qmz, &qw, 201.0, "CCO", None, None, None);
        assert!((a - b).abs() < 1e-12);
    }
}

/// P5 motif channel (Bit-4c vocab wired): SIRIUS-lite math over the MOTIF
/// query subset (diag-nominal peaks + loss-gap pairs) vs cleavage frags ∪
/// {prec − known loss}. Same evidence family as tree/hung, different math
/// (query-subset vs full-query/assignment). Vacuous -> 0.0. Standalone
/// ranked variant; A/B vs cosine decides the P5a verdict.
pub fn motif_channel(qmz: &[f64], qw: &[f64], prec: f64, smiles: &str) -> f64 {
    motif_channel_shift(qmz, qw, prec, smiles, None)
}

pub fn motif_channel_shift(qmz: &[f64], qw: &[f64], prec: f64, smiles: &str, ashift: Option<f64>) -> f64 {
    if qmz.is_empty() {
        return 0.0;
    }
    let all = ionized_all(smiles, prec, ashift);
    if all.is_empty() {
        return 0.0;
    }
    let mut sub_mz: Vec<f64> = Vec::new();
    let mut sub_w: Vec<f64> = Vec::new();
    for (i, &m) in qmz.iter().enumerate() {
        let mut is_motif = MOTIF_SINGLES.contains(&(m.round() as i32));
        if !is_motif {
            for (j, &n) in qmz.iter().enumerate() {
                if j == i {
                    continue;
                }
                let d = (m - n).abs();
                for (lname, lm) in KNOWLEDGE_LOSSES {
                    if !MOTIF_LOSS_GAPS.contains(&lname) {
                        continue;
                    }
                    if (d - lm).abs() <= 0.02 {
                        is_motif = true;
                        break;
                    }
                }
                if is_motif {
                    break;
                }
            }
        }
        if is_motif {
            sub_mz.push(m);
            sub_w.push(qw.get(i).copied().unwrap_or(0.0));
        }
    }
    if sub_mz.is_empty() {
        return 0.0;
    }
    tree_score(&sub_mz, &sub_w, &all, 0.02, 0.3)
}

/// Neural-fp-lite score: QUARANTINED 2026-11-24 (Gemini audit, upheld).
/// Predicted bits hash mz/loss/nm/prec STRINGS into 2048 bits; candidate Morgan
/// bits hash 2D atom NEIGHBORHOODS. Same FNV function, different vocabularies:
/// cross-domain Tanimoto is uncalibrated overlap noise, NOT a learned mapping.
/// Kept as a function for reference; scoring path returns 0.0 so it cannot
/// contaminate stumps/router/fusion. Restore only behind a TRAINED
/// spectrum->fingerprint model (user override of WEIGHTS-PARKED required).
#[allow(dead_code)]
fn fp_score(_qmz: &[f64], _qprec: f64, _qnm: Option<f64>, _cand_fp: Option<&[u64; 32]>) -> f64 {
    0.0
}

/// Q6 query entropy (nats) over cleaned sqrt weights + exponent.
/// Sparse spectra (S<3) boost minor peaks; busy stay linear. Computed only.
fn query_entropy_info(qw: &[f64]) -> (f64, f64) {
    spectral_entropy_info(qw)
}

/// Entropy-router: per-query choice of computed evidence.
/// Sparse queries (exp<0.5, i.e. very few dominant peaks) trust neutral-mass
/// + cleavage + assignment (mass + cleav + hung); busy queries trust
/// loss-gate + fp + entropy grade + assignment (gate + fp + entw + hung).
/// Returns fused desc order over candidate idx.
/// Pure computed, no library spectra, no weights.
fn entropy_router_order(
    mass: &[f64],
    gate: &[f64],
    cleav: &[f64],
    hung: &[f64],
    _fp: &[f64],
    entw: &[f64],
    qent_exp: f64,
) -> Vec<usize> {
    let n = mass.len();
    let sparse = qent_exp < 0.5;
    let mut sc = vec![0.0; n];
    if sparse {
        let mz = zscore(mass);
        let cz = zscore(cleav);
        let hz = zscore(hung);
        for i in 0..n {
            let mut s = 0.0;
            if !mz[i].is_nan() {
                s += mz[i];
            }
            if !cz[i].is_nan() {
                s += cz[i];
            }
            if !hz[i].is_nan() {
                s += hz[i];
            }
            sc[i] = s;
        }
    } else {
        let gz = zscore(gate);
        let ez = zscore(entw);
        let hz = zscore(hung);
        for i in 0..n {
            let mut s = 0.0;
            for x in [gz[i], ez[i], hz[i]] {
                if !x.is_nan() {
                    s += x;
                }
            }
            sc[i] = s;
        }
    }
    order_desc(&sc)
}

/// z-score with pandas semantics: sample std (ddof=1), +1e-9 guard.
/// Shared by fuse_rank and the molecule-batch per-spectrum columns so S=1
/// equals the single-query rank exactly.
fn zscore(xs: &[f64]) -> Vec<f64> {
    let mean = xs.iter().sum::<f64>() / xs.len().max(1) as f64;
    let s = sample_std(xs, mean) + 1e-9;
    xs.iter().map(|&x| (x - mean) / s).collect()
}

// E64 cross-bench port (alex-0488 CUSTOM: w_top=0.25, w_mid=0.75, RRF
// offset 3.0): sharp-offset neural RRF consensus. Baseline = weighted RRF-60
// over NRRF members (E64 cons weights + P4 hungarian assignment evidence:
// cleav 4 / analog+hung 2 / mass 1 / gate+entw 0.5 / stein 0.25; engine-side
// only, diverges from Python consensus_list by +hung); neural = fp
// channel order. Final = 1/(3+rb) + w/(3+rn), w = 0.25 for the baseline
// rank-1, 0.75 elsewhere. fp dead (no weights, missing col, or all-zero
// col) degrades to sharp baseline only. Pure. Additive: legacy variants
// and their scores are untouched.
const RRF_SHARP: f64 = 3.0;
const NRRF_W_TOP: f64 = 0.25;
const NRRF_W_MID: f64 = 0.75;
const NRRF_MEMBERS: [(&str, f64); 7] = [
    ("cleav", 4.0),
    ("analog", 2.0),
    ("hung", 2.0),
    ("mass", 1.0),
    ("gate", 0.5),
    ("entw", 0.5),
    ("stein", 0.25),
];

/// SELRANK selection channel: per-candidate best (min) rank across computed
/// members. Rank-space, parameter-free: surfaces each query's best member
/// directly (the oracle wins table). Score = -(best rank) so the shared
/// descending loop ranks rank-1 first; all-missing stays NaN.
fn selrank_scores(members: &[&[f64]], n: usize) -> Vec<f64> {
    let ranks: Vec<Vec<f64>> = members.iter().map(|m| rank_min_desc(m)).collect();
    (0..n)
        .map(|i| {
            let mut best = f64::NAN;
            for r in ranks.iter() {
                let v = r[i];
                if !v.is_nan() && (best.is_nan() || v < best) {
                    best = v;
                }
            }
            if best.is_nan() {
                f64::NAN
            } else {
                -best
            }
        })
        .collect()
}

/// SYS-1 reliability: coverage * (1 - tie fraction). A member that ties
/// most candidates (or is mostly NaN) carries no information and gets ~0.
fn member_reliability(m: &[f64]) -> f64 {
    use std::collections::HashMap;
    let mut n = 0usize;
    let mut counts: HashMap<u64, usize> = HashMap::new();
    for &x in m.iter() {
        if x.is_nan() {
            continue;
        }
        n += 1;
        *counts.entry(x.to_bits()).or_insert(0) += 1;
    }
    if n == 0 {
        return 0.0;
    }
    let cov = n as f64 / m.len().max(1) as f64;
    let top = counts.values().cloned().max().unwrap_or(0) as f64;
    cov * (1.0 - top / n as f64)
}

/// SYS-2 RAIM: index of the member whose top-1 pick has the fewest
/// supporters (supporter = another member with that pick in its top-5).
/// Drops only on mutual agreement elsewhere (a pair that agrees with each
/// other) — no agreement anywhere means no exclusion. None = keep all.
fn raim_drop_idx(members: &[&[f64]], n: usize) -> Option<usize> {
    if members.len() < 3 || n < 2 {
        return None;
    }
    let k = n.min(5);
    let tops: Vec<Vec<usize>> = members.iter().map(|m| order_desc(m)).collect();
    let top1: Vec<Option<usize>> = tops
        .iter()
        .enumerate()
        .map(|(mi, o)| {
            o.iter()
                .find(|&&i| i < members[mi].len() && !members[mi][i].is_nan())
                .cloned()
        })
        .collect();
    let mut sup = vec![0usize; members.len()];
    for i in 0..members.len() {
        let t = match top1[i] {
            Some(t) => t,
            None => continue,
        };
        for j in 0..members.len() {
            if i != j && tops[j].iter().take(k).any(|&x| x == t) {
                sup[i] += 1;
            }
        }
    }
    // mutual pair anywhere?
    let mut pair = false;
    for i in 0..members.len() {
        for j in 0..members.len() {
            if i != j {
                if let (Some(a), Some(b)) = (top1[i], top1[j]) {
                    if tops[j].iter().take(k).any(|&x| x == a)
                        && tops[i].iter().take(k).any(|&x| x == b)
                    {
                        pair = true;
                    }
                }
            }
        }
    }
    if !pair {
        return None;
    }
    let (d, &s) = sup.iter().enumerate().min_by_key(|&(_, &v)| v).unwrap();
    if s < 1 {
        Some(d)
    } else {
        None
    }
}

/// SYS-3 2oo3: keep the fused score only where >= `need` members rank the
/// candidate in their top-`k`; otherwise NaN (demotes, never invents).
fn corroborate(s: &mut [f64], ranks: &[Vec<f64>], k: usize, need: usize) {
    if ranks.is_empty() || k < need {
        return;
    }
    for i in 0..s.len() {
        if s[i].is_nan() {
            continue;
        }
        let mut c = 0usize;
        for r in ranks.iter() {
            if i < r.len() && !r[i].is_nan() && r[i] <= k as f64 {
                c += 1;
            }
        }
        if c < need {
            s[i] = f64::NAN;
        }
    }
}

/// SYS-4 router overlap gate: legacy = lib/bin/binw thresholds; xover =
/// hung threshold instead (alternate crossover variable).
fn router_overlap(lib: &[f64], bin: &[f64], binw: &[f64], hung: &[f64], fw: &EngineParams) -> bool {
    // (local copy of fuse_rank's max_skipnan closure: free fns can't see it.)
    let mx = |xs: &[f64]| -> f64 {
        xs.iter().filter(|&&x| !x.is_nan()).cloned().fold(f64::NAN, f64::max)
    };
    if fw.xover > 0.5 {
        mx(hung) > fw.rout_lib
    } else {
        mx(lib) > fw.rout_lib || mx(bin) > fw.rout_bin || mx(binw) > fw.rout_binw
    }
}

/// SYS-5 CFAR: keep count from the noise floor (lower-half median + 3*MAD),
/// clamped to [lo, hi]. Scores must arrive sorted desc (as `hits` are).
fn cfar_keep(scores_desc: &[f64], lo: usize, hi: usize) -> usize {
    if scores_desc.is_empty() {
        return 0;
    }
    let half = scores_desc.len() / 2;
    let mut noise: Vec<f64> = scores_desc[half..].to_vec();
    noise.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let med = noise[noise.len() / 2];
    let mut dev: Vec<f64> = noise.iter().map(|x| (x - med).abs()).collect();
    dev.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mad = dev[dev.len() / 2];
    let floor = med + 3.0 * mad;
    let n = scores_desc.iter().take_while(|&&s| s > floor).count();
    n.clamp(lo, hi).min(scores_desc.len())
}

/// SELMAX selection channel (selection wall): per-candidate max over
/// standardized computed members. Retrieval channels excluded by design; no
/// truth, no priors, no weights. NaN-safe: missing channels (all-NaN)
/// contribute nothing; partial channels use available values.
fn selmax_scores(members: &[&[f64]], n: usize) -> Vec<f64> {
    selmax_scores_w(members, &vec![1.0; members.len()], n)
}

/// Weighted SELMAX: member z-scores scaled by `w` before the max.
/// w = ones reproduces selmax_scores exactly (legacy path delegates here).
fn selmax_scores_w(members: &[&[f64]], w: &[f64], n: usize) -> Vec<f64> {
    let zs: Vec<Vec<f64>> = members
        .iter()
        .map(|m| {
            let v: Vec<f64> = m.iter().cloned().filter(|x| !x.is_nan()).collect();
            let mean = v.iter().sum::<f64>() / v.len().max(1) as f64;
            let var = v.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>()
                / v.len().max(1).saturating_sub(1).max(1) as f64;
            let s = var.sqrt() + 1e-9;
            m.iter().map(|x| if x.is_nan() { f64::NAN } else { (x - mean) / s }).collect()
        })
        .collect();
    (0..n)
        .map(|i| {
            let mut best = f64::NAN;
            for (mi, z) in zs.iter().enumerate() {
                // Zero weight = member excluded: contributes nothing, not
                // even 0.0 (which would win a max over negatives/NaN).
                let wt = w.get(mi).cloned().unwrap_or(1.0);
                if wt == 0.0 {
                    continue;
                }
                let val = z[i] * wt;
                if !val.is_nan() && (best.is_nan() || val > best) {
                    best = val;
                }
            }
            best
        })
        .collect()
}

fn nrrf_scores(cols: &HashMap<String, Vec<f64>>, n: usize, fp_live: bool, fw: &EngineParams) -> Vec<f64> {
    let nan = vec![f64::NAN; n];
    let col = |c: &str| -> &[f64] { cols.get(c).map(Vec::as_slice).unwrap_or(&nan) };
    // baseline: weighted RRF-60 over member ranks (NaN ranks skip).
    let mut base = vec![0.0; n];
    let mut bhit = vec![false; n];
    // SYS-2 RAIM: exclusion index over the NRRF member order (None = keep).
    let drop = if fw.raim_drop > 0.5 {
        let mcols: Vec<&[f64]> = NRRF_MEMBERS.iter().map(|(m, _)| col(m)).collect();
        raim_drop_idx(&mcols, n)
    } else {
        None
    };
    for (idx, &(m, w)) in NRRF_MEMBERS.iter().enumerate() {
        // SYS-1 inv-var: scale fixed weight by member reliability.
        // SYS-2: excluded member contributes nothing. Both default-off,
        // in which case scale is exactly 1.0 (legacy bit-identical).
        let mut scale = 1.0;
        if fw.inv_var > 0.5 {
            scale = member_reliability(col(m));
        }
        if drop == Some(idx) {
            scale = 0.0;
        }
        if scale == 0.0 {
            continue;
        }
        let r = rank_min_desc(col(m));
        for i in 0..n {
            if !r[i].is_nan() {
                base[i] += scale * w / (RRF_BASE + r[i]);
                bhit[i] = true;
            }
        }
    }
    for i in 0..n {
        if !bhit[i] {
            base[i] = f64::NAN;
        }
    }
    let rb = rank_min_desc(&base);
    // neural ranks; dead fp degrades to baseline-only (documented).
    let fp = col("fp");
    let fp_dead = !fp_live || fp.iter().all(|&x| x == 0.0 || x.is_nan());
    let rn = if fp_dead {
        vec![f64::NAN; n]
    } else {
        rank_min_desc(fp)
    };
    (0..n)
        .map(|i| {
            if rb[i].is_nan() {
                return f64::NAN;
            }
            let mut s = 1.0 / (RRF_SHARP + rb[i]);
            if !rn[i].is_nan() {
                let w = if rb[i] == 1.0 { NRRF_W_TOP } else { NRRF_W_MID };
                s += w / (RRF_SHARP + rn[i]);
            }
            s
        })
        .collect()
}

fn fuse_rank(
    keys: &[String],
    cols: &HashMap<String, Vec<f64>>,
    fw: &EngineParams,
    oracle_truth: Option<&str>,
) -> (HashMap<String, Vec<String>>, Option<HashMap<String, u64>>) {
    // LIB-RESTORED 2026-11-24 (user: money first): spectral-recall channels
    // back as evidence. Validation keeps the STRIP key-exclusion (held truths
    // never enter pools, so lib can't leak there); on the hidden test the
    // overlap share pays through lib, the novel share falls to computed.
    // MONEY GATE: lib cosine >= 0.9 hit-locks cascade+router to lib order
    // (explicit; the old cascade_z path usually agrees). fp stays quarantined
    // (cross-domain Tanimoto noise — see fp_score) and emits empty.
    let n = keys.len();
    // borrow channels in place. Missing channel == all-NaN fallback.
    let nan = vec![f64::NAN; n];
    let col = |c: &str| -> &[f64] { cols.get(c).map(Vec::as_slice).unwrap_or(&nan) };
    let lib = col("lib");
    let analog = col("analog");
    let frag = col("frag");
    let bin = col("bin");
    let binw = col("binw");
    let stein = col("stein"); // standalone (Loop-2 replication): ranked, NOT fused yet
    let mass = col("mass"); // standalone (Loop-3 v8-mass-lite): ranked, NOT fused yet
    let libce = col("libce"); // standalone (R2 CE band): ranked, NOT fused yet
    let ent = col("ent"); // standalone (R2 entropy-weighted cosine): ranked, NOT fused yet
    let gate = col("gate"); // standalone (R2 diagnostic-loss gate): ranked, NOT fused yet
    let cleav = col("cleav"); // S2 MetFrag-lite cleavage, computed
    let ibncos = col("ibncos"); // IBN modified-cosine (greedy shift-min), standalone
    let ibnent = col("ibnent"); // IBN Li-et-al entropy similarity, standalone
    let ibn = col("ibn"); // IBN fused 0.55*cos+0.45*ent, standalone
    let tree = col("tree"); // P2 tree-scorer: standalone ranked variant (Bit-2 cols)
    let hung = col("hung"); // P4 Hungarian assignment: standalone ranked variant
    let jhung = col("jhung"); // N11 union-once S1-equals-hung; multi-spectra differ in mol path
    let np = col("np"); // N2 NP-likeness: mean log-odds over WL-2 bits (0.0 quarantined)
    let hungce = col("hungce"); // N-CE: hung x CE-band agreement (blind-safe 1.0)
    let tbm = col("tbm"); // TBM-mini: hung x fp-density (candidate-only, standalone)
    let k1s = col("k1s"); // K1S soup: hung x rare-heteroatom demotion (candidate-only, standalone)
    let motif = col("motif"); // P5 motif vocab: standalone ranked variant (Bit-4c wiring)
    let entw = col("entw"); // Q6 entropy-weighted gate, computed
    let lgbma = col("lgbma"); // hand-set stumps (NOT LightGBM), fp-free
    let lgbmb = col("lgbmb");
    let lgbmc = col("lgbmc");
    let lgbmr = col("lgbmr"); // trained Phase-2 ranker (observation only)
    let z_of = |xs: &[f64]| -> Vec<f64> {
        let mean = xs.iter().sum::<f64>() / xs.len().max(1) as f64;
        let s = sample_std(xs, mean) + 1e-9;
        xs.iter().map(|&x| (x - mean) / s).collect()
    };
    let libz = z_of(lib);
    let analogz = z_of(analog);
    let hungz = z_of(hung); // V3: cascade fallback consults hung
    let fragz = z_of(frag);
    let steinz = z_of(stein);
    let massz = z_of(mass);
    // pure (pure-algo canary v0): equal-weight z of stein + frag + mass.
    let pure: Vec<f64> = (0..n)
        .map(|i| {
            let mut s = 0.0;
            if !steinz[i].is_nan() {
                s += steinz[i];
            }
            if !fragz[i].is_nan() {
                s += fragz[i];
            }
            if !massz[i].is_nan() {
                s += massz[i];
            }
            s
        })
        .collect();
    let z: Vec<f64> = (0..n)
        .map(|i| {
            [libz[i], analogz[i], fragz[i]]
                .iter()
                .filter(|&&x| !x.is_nan())
                .sum()
        })
        .collect();
    // zw: weighted z (genome wl/wa/wf; neutral 1.0 == z bit-identically)
    let zw: Vec<f64> = (0..n)
        .map(|i| {
            let mut s = 0.0;
            if !libz[i].is_nan() {
                s += fw.wl * libz[i];
            }
            if !analogz[i].is_nan() {
                s += fw.wa * analogz[i];
            }
            if !fragz[i].is_nan() {
                s += fw.wf * fragz[i];
            }
            s
        })
        .collect();
    // ranks computed ONCE per channel and shared by rrf/rrfb/rrfw.
    let rlib = rank_min_desc(lib);
    let rana = rank_min_desc(analog);
    let rfrag = rank_min_desc(frag);
    let rbin = rank_min_desc(bin);
    let rrf_of = |ranks: &[&[f64]], ws: &[f64]| -> Vec<f64> {
        (0..n)
            .map(|i| {
                ranks
                    .iter()
                    .zip(ws.iter())
                    .map(|(r, w)| {
                        if r[i].is_nan() {
                            f64::NAN
                        } else {
                            w / (RRF_BASE + r[i])
                        }
                    })
                    .filter(|x| !x.is_nan())
                    .sum()
            })
            .collect()
    };
    // rrf restored to banked meaning (lib+analog+frag; computed fusion rides
    // cleav/entw/lgbm* standalone + router hit-bypass + single-path entropy).
    let rrf = rrf_of(&[&rlib, &rana, &rfrag], &[1.0, 1.0, 1.0]);
    let rrfb = rrf_of(&[&rlib, &rana, &rfrag, &rbin], &[1.0, 1.0, 1.0, 1.0]);
    // rrfw: weighted RRF (genome rl/ra/rf; neutral 1.0 == rrf bit-identically)
    let rrfw = rrf_of(&[&rlib, &rana, &rfrag], &[fw.rl, fw.ra, fw.rf]);
    let max_skipnan = |xs: &[f64]| -> f64 {
        xs.iter()
            .filter(|&&x| !x.is_nan())
            .cloned()
            .fold(f64::NAN, f64::max)
    };
    // MONEY GATE: lib cosine >= 0.9 hit-locks cascade to lib order.
    let lib_hit = !lib.is_empty() && max_skipnan(lib) >= 0.9;
    let cascade: Vec<f64> = if lib_hit {
        lib.to_vec()
    } else if max_skipnan(&libz) > fw.casc_z {
        libz.clone()
    } else {
        // V3 protection: non-hit cascade takes the stronger standardized
        // evidence per candidate (analogz vs hungz), NaN-safe either side.
        analogz
            .iter()
            .zip(hungz.iter())
            .map(|(&a, &h)| {
                if a.is_nan() {
                    h
                } else if h.is_nan() {
                    a
                } else {
                    a.max(h)
                }
            })
            .collect()
    };
    let overlap = router_overlap(lib, bin, binw, hung, fw);
    let router = if overlap { cascade.clone() } else { analog.to_vec() };
    let mut out = HashMap::new();
    // borrows, not clones: every output here is read-only from here on.
    // nrrf: sharp neural consensus (E64) — computed here from the borrowed
    // channels, ranked by the shared loop below like every other variant.
    let nrrf = nrrf_scores(cols, n, fw.fp_weights.is_some(), fw);
    // SELMAX (selection wall): per-candidate max over standardized computed
    // members (cleav/lgbma/lgbmb/lgbmc/nrrf - P5c pruned entw: pooled .0067,
    // staged med 76 / sign 2-of-10 / never-best 0-of-10, adds max-draws only).
    // Retrieval channels excluded
    // by design; no truth, no priors, no weights. NaN-safe: missing channels
    // (all-NaN) contribute nothing; partial channels use available values.
    // SELMAX call site (fn above; members borrowed, ranked by shared loop).
    // SYS flags (all default-off -> legacy selmax_scores bit-identical):
    // inv-var member weights, RAIM exclusion, 2oo3 corroboration.
    let selmax = if fw.inv_var > 0.5 || fw.raim_drop > 0.5 || fw.corrob2 > 0.5 {
        let members: [&[f64]; 5] = [cleav, lgbma, lgbmb, lgbmc, &nrrf];
        let mut w = [1.0f64; 5];
        if fw.inv_var > 0.5 {
            for (k, &m) in members.iter().enumerate() {
                w[k] = member_reliability(m);
            }
        }
        if fw.raim_drop > 0.5 {
            if let Some(d) = raim_drop_idx(&members, n) {
                w[d] = 0.0;
            }
        }
        let mut s = selmax_scores_w(&members, &w, n);
        if fw.corrob2 > 0.5 {
            let ranks: Vec<Vec<f64>> = members.iter().map(|m| rank_min_desc(m)).collect();
            corroborate(&mut s, &ranks, n.min(5), 2);
        }
        s
    } else {
        selmax_scores(&[cleav, lgbma, lgbmb, lgbmc, &nrrf], n)
    };
    // SELRANK call site (rank-space best-member surfacing).
    let selrank = selrank_scores(&[cleav, entw, lgbma, lgbmb, lgbmc, &nrrf], n);
    let named: Vec<(&str, &[f64])> = vec![
        ("lib", lib),
        ("analog", analog),
        ("frag", frag),
        ("bin", bin),
        ("binw", binw),
        ("stein", stein),
        ("mass", mass),
        ("cleav", cleav),
        ("entw", entw),
        ("lgbma", lgbma),
        ("lgbmb", lgbmb),
        ("lgbmc", lgbmc),
        ("lgbmr", lgbmr),
        ("z", &z),
        ("rrf", &rrf),
        ("rrfb", &rrfb),
        ("cascade", &cascade),
        ("router", &router),
        ("zw", &zw),
        ("rrfw", &rrfw),
        ("pure", &pure),
        ("libce", libce),
        ("ent", ent),
        ("gate", gate),
        ("nrrf", &nrrf),
        ("ibncos", ibncos),
        ("ibnent", ibnent),
        ("ibn", ibn),
        ("tree", tree),
        ("selmax", &selmax),
        ("selrank", &selrank),
        ("hung", hung),
        ("motif", motif),
        ("jhung", jhung),
        ("np", np),
        ("hungce", hungce),
        ("tbm", tbm),
        ("k1s", k1s),
    ];
    // ORACLE: truth index once (scans are O(n); n is ~1500, trivial).
    let oracle_idx: Option<usize> =
        oracle_truth.and_then(|t| keys.iter().position(|k| k == t));
    // Map exists whenever a truth was sent - even an unscored/unknown key
    // yields a zero map (absent everywhere), never a missing map.
    let mut oracle_ranks: Option<HashMap<String, u64>> =
        oracle_truth.map(|_| HashMap::new());
    for (name, vals) in named {
        let full: Vec<usize> = order_desc(vals);
        let kv: Vec<String> = full
            .iter()
            .take(TOP_K_OUT)
            .map(|&i| keys[i].clone())
            .collect();
        // Full-order truth position BEFORE the top-25 cut (0 = absent). The
        // top-25 kv lists are byte-identical with oracle_truth=None.
        if let Some(om) = oracle_ranks.as_mut() {
            let r = oracle_idx
                .and_then(|ti| full.iter().position(|&i| i == ti))
                .map(|p| (p + 1) as u64)
                .unwrap_or(0);
            om.insert(name.to_string(), r);
        }
        out.insert(name.to_string(), kv);
    }
    // fp: fused IFF weights are loaded (trained MLP); otherwise quarantined
    // empty (cross-domain hash noise — see fp_score). No-weights default = safe.
    if fw.fp_weights.is_some() {
        if let Some(fp) = cols.get("fp") {
            let full: Vec<usize> = order_desc(fp);
            let kv: Vec<String> = full
                .iter()
                .take(TOP_K_OUT)
                .map(|&i| keys[i].clone())
                .collect();
            if let Some(om) = oracle_ranks.as_mut() {
                let r = oracle_idx
                    .and_then(|ti| full.iter().position(|&i| i == ti))
                    .map(|p| (p + 1) as u64)
                    .unwrap_or(0);
                om.insert("fp".to_string(), r);
            }
            out.insert("fp".to_string(), kv);
        } else {
            out.insert("fp".to_string(), Vec::new());
        }
    } else {
        out.insert("fp".to_string(), Vec::new());
    }
    (out, oracle_ranks)
}

/// v8 rank-1-by-mass (info only): lib-leader |ppm-CENTER|>LEAD_OFF && lib<TAU.
/// Restored with lib (the swap rule keys off the lib leader).
fn mass_swap_flag(lib: &[f64], _mass: &[f64], qnm: Option<f64>, neutrals: &[Option<f64>]) -> bool {
    if qnm.is_none() {
        return false;
    }
    let q = qnm.unwrap();
    if !(q > 0.0) || lib.is_empty() {
        return false;
    }
    let mut best = 0usize;
    for i in 1..lib.len() {
        let (a, b) = (lib[best], lib[i]);
        if b.is_nan() {
            continue;
        }
        if a.is_nan() || b > a {
            best = i;
        }
    }
    if lib[best].is_nan() || lib[best] >= MASS_LIB_TAU {
        return false;
    }
    match neutrals.get(best).copied().flatten() {
        Some(c) => ((c - q) / q * 1e6 - MASS_CENTER).abs() > MASS_LEAD_OFF,
        None => false,
    }
}

/// v8 rank-1-by-mass replace, engine follow-up (I6): per ranked list, if the
/// rank-1 key's |ppm-CENTER| exceeds LEAD_OFF, move the list's min-|ppm| key
/// to front. Deterministic (first-seen wins ties); a no-op without qnm/ppms
/// or when the leader is already best. Truth-absent lanes are unaffected.
fn apply_mass_replace(ranked: &mut HashMap<String, Vec<String>>, ppm_of: &HashMap<String, f64>) {
    for list in ranked.values_mut() {
        if list.is_empty() {
            continue;
        }
        let lead_d = match ppm_of.get(&list[0]) {
            Some(p) => (*p - MASS_CENTER).abs(),
            None => continue,
        };
        if lead_d <= MASS_LEAD_OFF {
            continue;
        }
        let mut best: Option<(usize, f64)> = None;
        for (i, k) in list.iter().enumerate() {
            if let Some(p) = ppm_of.get(k) {
                let d = (*p - MASS_CENTER).abs();
                match best {
                    Some((_, bd)) if bd <= d => {}
                    _ => best = Some((i, d)),
                }
            }
        }
        if let Some((bi, bd)) = best {
            if bd < lead_d {
                let k = list.remove(bi);
                list.insert(0, k);
            }
        }
    }
}

/// funnel recall probe (I6): first-K keys of the funnel-ordered pool.
/// Pure slice — the engine echoes these so Python can score truth retention.
fn funnel_topk(ordered_keys: &[String], k: usize) -> Vec<String> {
    ordered_keys.iter().take(k).cloned().collect()
}

/// Phase-1 union funnel (FEATURE-STORE v2): Top-L lib ∪ Top-F fp -> ~250.
/// Never a prune: lib-sim alone kills 50/250 class-2 (shiferaxa diag), so the
/// union keeps both. Lib-first order, fp additions after, deduped. Pure.
fn union_funnel(
    keys: &[String],
    lib: &[f64],
    fp: &[f64],
    lib_top: usize,
    fp_top: usize,
) -> Vec<String> {
    let take_ranked = |vals: &[f64], top: usize| -> Vec<usize> {
        order_desc(vals).into_iter().filter(|&i| {
            vals.get(i).map(|v| !v.is_nan()).unwrap_or(false)
        }).take(top).collect()
    };
    let mut seen = std::collections::HashSet::new();
    let mut out = Vec::new();
    for i in take_ranked(lib, lib_top) {
        if let Some(k) = keys.get(i) {
            if seen.insert(k.clone()) { out.push(k.clone()); }
        }
    }
    for i in take_ranked(fp, fp_top) {
        if let Some(k) = keys.get(i) {
            if seen.insert(k.clone()) { out.push(k.clone()); }
        }
    }
    out
}

/// MTH-12: candidate-relative deltas (s - max s). Cross-query comparable for
/// GBDT/LightGBM; raw thresholds break across queries. NaN stays NaN. Pure.
fn smax_normalize(xs: &[f64]) -> Vec<f64> {
    let m = xs.iter().filter(|&&x| !x.is_nan()).cloned().fold(f64::NAN, f64::max);
    xs.iter().map(|&x| if x.is_nan() || m.is_nan() { f64::NAN } else { x - m }).collect()
}

/// MTH-13 guard (1): tau = k-th DISTINCT Key14 (1-indexed). Dup keys in the
/// heap inflate tau and falsely prune the true k-th distinct. Pure.
fn key14_tau_distinct(scores: &[f64], key14s: &[String], k: usize) -> Option<f64> {
    if k == 0 { return None; }
    let mut best: std::collections::HashMap<&str, f64> = std::collections::HashMap::new();
    for (s, k14) in scores.iter().zip(key14s.iter()) {
        if s.is_nan() { continue; }
        best.entry(k14.as_str()).and_modify(|e| *e = e.max(*s)).or_insert(*s);
    }
    let mut v: Vec<f64> = best.into_values().collect();
    if v.len() < k { return None; }
    v.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
    Some(v[k - 1])
}

/// MTH-9: max-over-tautomers collapse (pre-score must take max over variants;
/// cleavage + circular FP are not tautomer-invariant). Returns key14 ->
/// (max_score, representative key). Pure.
fn key14_max_map(
    keys: &[String],
    scores: &[f64],
    key14s: &[String],
) -> std::collections::HashMap<String, (f64, String)> {
    let mut m: std::collections::HashMap<String, (f64, String)> = std::collections::HashMap::new();
    for ((k, s), k14) in keys.iter().zip(scores.iter()).zip(key14s.iter()) {
        if s.is_nan() { continue; }
        m.entry(k14.clone()).and_modify(|e| if *s > e.0 { *e = (*s, k.clone()); })
            .or_insert((*s, k.clone()));
    }
    m
}

/// MTH-13 core: keep iff fast + Bmax >= tau. Fail-open on NaN/missing (never
/// false-prune on missing evidence). Callers must supply DISTINCT tau + hard
/// Bmax (worst-case leaves for GBDT). Pure.
fn wand_keep(fast: f64, bmax: f64, tau: f64) -> bool {
    if fast.is_nan() || bmax.is_nan() || tau.is_nan() { return true; }
    fast + bmax >= tau
}

/// APEX rank-1 lock (LIB_TAU gate): weak lib evidence must never demote an
/// exact hit (-0.50). If max lib >= tau, lib rank-1 stays first, fuzzy fills
/// the rest deduped; else fuzzy order stands. Pure.
fn apex_rank1_lock(
    lib_ranked: &[String],
    fuzzy_ranked: &[String],
    lib_scores: &[f64],
    tau: f64,
) -> Vec<String> {
    let hit = lib_scores.iter().filter(|&&x| !x.is_nan())
        .cloned().fold(f64::NAN, f64::max);
    let hit = !hit.is_nan() && hit >= tau;
    if !hit { return fuzzy_ranked.to_vec(); }
    let top = match lib_ranked.first() { Some(k) => k.clone(), None => return fuzzy_ranked.to_vec() };
    let mut out = vec![top.clone()];
    for k in fuzzy_ranked { if *k != top { out.push(k.clone()); } }
    out
}

/// Bernoulli log-odds (FP channel, principled): sum bit*logit + log(1-p).
/// Stable via softplus: bit=1 -> -softplus(-z), bit=0 -> -softplus(z).
/// Fixes raw-dot bias toward many-bit candidates. Pure.
fn bernoulli_logodds(bits: &[u64], logits: &[f32]) -> f64 {
    let nbits = (bits.len() * 64).min(logits.len());
    let softplus = |z: f64| -> f64 {
        if z > 20.0 { z } else if z < -20.0 { 0.0 } else { (1.0 + z.exp()).ln() }
    };
    let mut s = 0.0;
    for i in 0..nbits {
        let bit = (bits[i / 64] >> (i % 64)) & 1;
        let z = logits[i] as f64;
        s += if bit == 1 { -softplus(-z) } else { -softplus(z) };
    }
    s
}

/// Molecule-batch max fuse (MTH-10: per-mol max, never flat mean): S
/// per-spectrum score columns over the same candidate order -> one fused
/// ranked list per variant via max across spectra (NaN skips). S=1 equals
/// single-query rank. Pure. fp dead-handling mirrors fuse_molecule_rrf.
fn fuse_molecule_max(
    per_spec: &[std::collections::HashMap<String, Vec<f64>>],
    keys: &[String],
    fp_live: bool,
) -> std::collections::HashMap<String, Vec<String>> {
    let mut out = std::collections::HashMap::new();
    if per_spec.is_empty() || keys.is_empty() {
        for v in VARIANTS { out.insert(v.to_string(), Vec::new()); }
        return out;
    }
    let n = keys.len();
    let nan = vec![f64::NAN; n];
    const DEAD: [&str; 1] = ["fp"];
    for v in VARIANTS {
        if !fp_live && DEAD.contains(&v) {
            out.insert(v.to_string(), Vec::new());
            continue;
        }
        let mut fused = vec![f64::NAN; n];
        for i in 0..n {
            let mut m = f64::NAN;
            for cols in per_spec {
                let c: &[f64] = cols.get(v).map(Vec::as_slice).unwrap_or(&nan);
                let x = c.get(i).copied().unwrap_or(f64::NAN);
                if !x.is_nan() && (m.is_nan() || x > m) { m = x; }
            }
            fused[i] = m;
        }
        let kv: Vec<String> = order_desc(&fused).into_iter().take(TOP_K_OUT)
            .map(|i| keys[i].clone()).collect();
        out.insert(v.to_string(), kv);
    }
    out
}

/// Molecule-batch fuse (microsec lane): S per-spectrum score columns over the
/// same candidate order -> one fused ranked list per variant via RRF across
/// spectra. No learning, no weights: rank_s -> 1/(60+rank_s), NaN ranks skip.
/// All-NaN across spectra stays NaN (order_desc puts it last). S=1 equals the
/// single-query rank exactly (one RRF term, monotonic in rank).
fn fuse_molecule_rrf(
    per_spec: &[HashMap<String, Vec<f64>>],
    keys: &[String],
    fp_live: bool,
) -> HashMap<String, Vec<String>> {
    let mut out = HashMap::new();
    if per_spec.is_empty() || keys.is_empty() {
        for v in VARIANTS {
            out.insert(v.to_string(), Vec::new());
        }
        return out;
    }
    let n = keys.len();
    let nan = vec![f64::NAN; n];
    // fp fused IFF weights are loaded (trained MLP); otherwise quarantined
    // empty. Every other variant (lib-family restored + computed) fuses here.
    const DEAD: [&str; 1] = ["fp"];
    for v in VARIANTS {
        if !fp_live && DEAD.contains(&v) {
            out.insert(v.to_string(), Vec::new());
            continue;
        }
        let ranks: Vec<Vec<f64>> = per_spec
            .iter()
            .map(|cols| {
                let c: &[f64] = cols.get(v).map(Vec::as_slice).unwrap_or(&nan);
                rank_min_desc(c)
            })
            .collect();
        let mut fused = vec![f64::NAN; n];
        for i in 0..n {
            let mut s = 0.0;
            let mut hit = false;
            for r in &ranks {
                let rv = r[i];
                if !rv.is_nan() {
                    s += 1.0 / (RRF_BASE + rv);
                    hit = true;
                }
            }
            if hit {
                fused[i] = s;
            }
        }
        let kv: Vec<String> = order_desc(&fused)
            .into_iter()
            .take(TOP_K_OUT)
            .map(|i| keys[i].clone())
            .collect();
        out.insert(v.to_string(), kv);
    }
    out
}

fn sengine(params: EngineParams) {
    let stdin = std::io::stdin();
    let stdout = std::io::stdout();
    let mut h = stdout.lock();
    let lines = stdin.lock().lines();
    let e = std::io::stderr();
    let mut err = e.lock();
    // Preloaded library table (protocol v2): one engine, one copy.
    // Per-query messages carry keys only; entries prepare on first use,
    // so untouched keys cost parse+store only (M209).
    let mut table: HashMap<String, TableEntry> = HashMap::new();
    // E1: engine-owned store. When params.store is set, library + query
    // spectra resolve from slim on demand — preload chunks are unnecessary
    // (Python sends none) and per-query spectra JSON drops to zero.
    let mut slim_store: Option<slim::SlimStore> = None;
    let mut slim_rows: HashMap<String, Vec<usize>> = HashMap::new();
    let mut slim_pos: HashMap<String, usize> = HashMap::new();
    // E2-pool: cached library views, rebuilt when the split changes.
    let mut pool_cache: Option<(String, Vec<usize>, Vec<String>, bool, PoolArrays)> = None;
    if let Some(dir) = params.store.clone() {
        let st = slim::load_slim(std::path::Path::new(&dir));
        let (rows, pos) = build_key_maps(&st);
        eprintln!(
            "sengine: slim store loaded rows={} keys={} ({})",
            st.n,
            st.keys.len(),
            dir
        );
        slim_rows = rows;
        slim_pos = pos;
        slim_store = Some(st);
    }
    // R3: pool mass index for the engine-side select mirror (train-first
    // universe + formula masses). Absent pool files => empty (parity nulls).
    let mut pool_mass_idx: std::collections::HashMap<String, f64> =
        std::collections::HashMap::new();
    if let Some(dir) = params.store.clone() {
        let ps = slim::load_pool_optional(std::path::Path::new(&dir));
        eprintln!("sengine: pool table loaded keys={}", ps.keys.len());
        for (i, k) in ps.keys.iter().enumerate() {
            if let Some(Some(m)) = ps.masses.get(i) {
                pool_mass_idx.entry(k.clone()).or_insert(*m);
            }
        }
    }
    // B1 held-row filter (M1259): built once, params are fixed for the run.
    let held_set: std::collections::HashSet<String> =
        params.held.iter().cloned().collect();
    // WIN-FIRST Phase 1: trained fp MLP. None = quarantined zeros (safe default).
    let fp_model: Option<FpModel> = params.fp_weights.as_ref().and_then(|p| {
        let m = load_fp_model(p);
        eprintln!(
            "sengine: fp model {} ({})",
            if m.is_some() { "loaded" } else { "MISSING-or-corrupt, fp=0" },
            p
        );
        m
    });
    let fp_live = fp_model.is_some();
    // Phase 2: trained LightGBM ranker. None = lgbmr quarantined at 0.0.
    let lgbm_model: Option<LgbmModel> = params.lgbm_model.as_ref().and_then(|p| {
        let m = load_lgbm_model(p);
        eprintln!(
            "sengine: lgbm model {} ({})",
            if m.is_some() { "loaded" } else { "MISSING-or-corrupt, lgbmr=0" },
            p
        );
        m
    });
    // Phase 2b: trainer-emitted feature order. Parsed + width-checked here;
    // per-query cols-membership is checked at the scoring sites.
    let lgbm_file_order: Option<Vec<String>> = params
        .lgbm_features
        .as_ref()
        .and_then(|p| load_lgbm_order(p, lgbm_model.as_ref().map(|m| m.n_features).unwrap_or(0)));
    for line in lines {
        let line = line.expect("sengine: read");
        if line.trim().is_empty() {
            continue;
        }
        let t0 = std::time::Instant::now();
        let ipc_bytes = line.len();
        let m: EngineIn = serde_json::from_str(&line).expect("sengine: parse");
        // preload path: table chunks, then done -> ready.
        if let Some(ch) = m.preload {
            for (((k, sm), n), ss) in ch
                .keys
                .into_iter()
                .zip(ch.smiles.into_iter())
                .zip(ch.neutrals.into_iter())
                .zip(ch.specs.into_iter())
            {
                // M209: store raw; prepare on first use (see ensure_prepared).
                table.insert(k, TableEntry { raw: ss, specs: None, smiles: sm, fp: None, neutral: n, formula: None });
            }
            continue;
        }
        if m.preload_done.unwrap_or(false) {
            writeln!(h, "{}", serde_json::to_string(&Ready { ready: true }).unwrap()).unwrap();
            h.flush().unwrap();
            continue;
        }
        // E2-pool parity: engine rebuilds neutral window + analog pool from
        // its slim store and returns both lists. Python compares against its
        // own select_task output (pool_check flag); selection stays Python's.
        if let Some(pc) = m.pool_check {
            let reply = match slim_store.as_ref() {
                None => PoolCheckReply { pool_check: None },
                Some(st) => {
                    let same = match &pool_cache {
                        Some((km, kq, kh, kpb, _))
                            if *km == pc.mask && *kq == pc.qrows && *kh == pc.held && *kpb == pc.phonebook =>
                        {
                            true
                        }
                        _ => false,
                    };
                    if !same {
                        let arr = build_pool_arrays(
                            st,
                            &slim_pos,
                            &pc.mask,
                            &pc.qrows,
                            &pc.held,
                            pc.phonebook,
                        );
                        pool_cache = Some((
                            pc.mask.clone(),
                            pc.qrows.clone(),
                            pc.held.clone(),
                            pc.phonebook,
                            arr,
                        ));
                    }
                    let arrays = &pool_cache.as_ref().expect("pool cache built").4;
                    // qnm None or empty window mirrors select_task's None.
                    let out = pc.qnm.and_then(|qnm| {
                        let (_, _, ck) = boundary::ppm_window(
                            &arrays.masses,
                            &arrays.skeys,
                            qnm,
                            pc.ppm,
                        );
                        if ck.is_empty() {
                            return None;
                        }
                        let cs: std::collections::HashSet<String> =
                            ck.iter().cloned().collect();
                        let pool = boundary::analog_window(
                            &arrays.precs,
                            &arrays.pkeys,
                            pc.prec_q,
                            &cs,
                            1500,
                        );
                        Some(PoolCheckOut {
                            cand_keys: ck,
                            pool_keys: pool,
                        })
                    });
                    PoolCheckReply { pool_check: out }
                }
            };
            writeln!(h, "{}", serde_json::to_string(&reply).unwrap()).unwrap();
            h.flush().unwrap();
            continue;
        }
        // R3 select parity: engine rebuilds the FULL select_task output
        // (neutral window + FPPM gate over pool tables + analog pool).
        // Python compares key-for-key (r3sel rider); selection stays Python's.
        if let Some(sc) = m.select {
            let reply = match slim_store.as_ref() {
                None => SelectReply { select: None },
                Some(st) => {
                    let same = match &pool_cache {
                        Some((km, kq, kh, kpb, _))
                            if *km == sc.mask && *kq == sc.qrows && *kh == sc.held && *kpb == sc.phonebook =>
                        {
                            true
                        }
                        _ => false,
                    };
                    if !same {
                        let arr = build_pool_arrays(
                            st,
                            &slim_pos,
                            &sc.mask,
                            &sc.qrows,
                            &sc.held,
                            sc.phonebook,
                        );
                        pool_cache = Some((
                            sc.mask.clone(),
                            sc.qrows.clone(),
                            sc.held.clone(),
                            sc.phonebook,
                            arr,
                        ));
                    }
                    let arrays = &pool_cache.as_ref().expect("pool cache built").4;
                    // qnm None or empty window mirrors select_task's None.
                    let out = sc.qnm.and_then(|qnm| {
                        let (_, _, ck) = boundary::ppm_window(
                            &arrays.masses,
                            &arrays.skeys,
                            qnm,
                            sc.ppm,
                        );
                        if ck.is_empty() {
                            return None;
                        }
                        // R3 FPPM gate (mirrors fppm_filter: NaN/missing open,
                        // non-empty-keep, unfed/NaN-q/<=0-q/<=0-ppm no-op).
                        // ORDER mirrors select_task: the analog-pool exclusion
                        // set is built from the PRE-FPPM candidates; the gate
                        // filters cand only (pool keeps excluding cut keys).
                        let mut ck = ck;
                        let cs: std::collections::HashSet<String> =
                            ck.iter().cloned().collect();
                        if sc.fppm_ppm > 0.0
                            && qnm.is_finite()
                            && qnm > 0.0
                            && !pool_mass_idx.is_empty()
                        {
                            let ms: Vec<Option<f64>> = ck
                                .iter()
                                .map(|k| pool_mass_idx.get(k).copied())
                                .collect();
                            let flags = boundary::fppm_mask(qnm, sc.fppm_ppm, &ms);
                            let kept: Vec<String> = ck
                                .iter()
                                .zip(flags.iter())
                                .filter(|(_, keep)| **keep)
                                .map(|(k, _)| k.clone())
                                .collect();
                            if !kept.is_empty() {
                                ck = kept;
                            }
                        }
                        let pool = boundary::analog_window(
                            &arrays.precs,
                            &arrays.pkeys,
                            sc.prec_q,
                            &cs,
                            1500,
                        );
                        Some(SelectOut {
                            cand_keys: ck,
                            pool_keys: pool,
                        })
                    });
                    SelectReply { select: out }
                }
            };
            writeln!(h, "{}", serde_json::to_string(&reply).unwrap()).unwrap();
            h.flush().unwrap();
            continue;
        }
        // Molecule-batch path: S spectra, one round trip, cands/pool prepped
        // once, per-spectrum channels fused by RRF. S=1 equals single path.
        if let Some(qs) = m.qs {
            let t_parse = t0.elapsed();
            let ms = |d: std::time::Duration| d.as_secs_f64() * 1000.0;
            let qnms: Vec<Option<f64>> = m.qnms.unwrap_or_default();
            let qis: Vec<i64> = m.qis.unwrap_or_default();
            let cand_keys = m.cand_keys.unwrap_or_default();
            let mut cands: Vec<CandData> = Vec::with_capacity(cand_keys.len());
            for k in &cand_keys {
                ensure_key(&mut table, slim_store.as_ref(), &slim_rows, &slim_pos, &held_set, k);
                if let Some(e) = table.get_mut(k) {
                    ensure_prepared(e, params.qpeak, params.qloss);
                    cands.push(CandData {
                        key: k.clone(),
                        specs: e.specs.clone().unwrap_or_default(),
                        fp: if e.smiles.is_empty() { None } else { e.fp },
                        neutral: e.neutral,
                        formula: e.formula.clone(),
                    });
                }
            }
            let t_qprep = t0.elapsed();
            let pool_keys = m.pool_keys.unwrap_or_default();
            // Pool entries carry all first-spectra (prec from specs[0]); per-
            // spectrum distance is computed against each qc below.
            let mut pool_first: Vec<(String, CSpectra, [u64; 32])> = Vec::with_capacity(pool_keys.len());
            for k in &pool_keys {
                ensure_key(&mut table, slim_store.as_ref(), &slim_rows, &slim_pos, &held_set, k);
                if let Some(e) = table.get_mut(k) {
                    ensure_prepared(e, params.qpeak, params.qloss);
                    if let Some(s) = e.specs.as_ref().and_then(|v| v.first()) {
                        pool_first.push((k.clone(), s.clone(), e.fp.unwrap_or([0u64; 32])));
                    }
                }
            }
            let t_cands = t0.elapsed();
            // Per-spectrum: qc + funnel + hits + channels (same math as single).
            let mut per_spec: Vec<HashMap<String, Vec<f64>>> = Vec::with_capacity(qs.len());
            // N11 scoring-use: collect cleaned query peaks per spectrum for the
            // post-loop union; first spectrum pins prec/adduct-shift.
            let mut qunion_src: Vec<(Vec<f64>, Vec<f64>)> = Vec::with_capacity(qs.len());
            let mut jprec: f64 = 0.0;
            let mut jshift: Option<f64> = None;
            let mut pool_union: usize = 0;
            let mut mass_swap_any = false;
            let mut neutrals: Vec<Option<f64>> = cands.iter().map(|c| c.neutral).collect();
            let _ = &mut neutrals;
            for (si, q) in qs.iter().enumerate() {
                let qc = prepare(&q.mzs, &q.ints, q.prec, params.qpeak, params.qloss, q.ce, q.adduct.as_deref(), q.inst.as_deref());
                let ashift: Option<f64> = q.adduct.as_deref().and_then(adduct_shift);
                qunion_src.push((qc.mz.clone(), qc.w.clone()));
                if si == 0 {
                    jprec = qc.prec;
                    jshift = ashift;
                }
                let qloss = loss_set(&qc.mz, qc.prec);
                let qn = qloss.len().max(1) as f64;
                let qnm: Option<f64> = qnms.get(si).copied().flatten();
                // WIN-FIRST Phase 1: trained fp prediction for this spectrum.
                // None (no weights) = quarantined zeros.
                let qfp: Option<Vec<u64>> = fp_model.as_ref().map(|m| {
                    fp_forward(m, &bin_feats(&qc.mz, &qc.w, qc.prec, qc.ce, qc.adduct_slot, qc.inst_fam, m.mask))
                });
                let qkeep: &[u32] = fp_model.as_ref().map(|m| m.keep.as_slice()).unwrap_or(&[]);
                let mut pool: Vec<(String, CSpectra, f64, [u64; 32])> = Vec::with_capacity(pool_first.len());
                for (k, s, fp) in &pool_first {
                    pool.push((k.clone(), s.clone(), (s.prec - qc.prec).abs(), *fp));
                }
                let mut pool_idx: Vec<usize> = (0..pool.len()).collect();
                if pool.len() > FUNNEL_MIN && params.funnel_off < 0.5 && qc.bits.iter().any(|&w| w != 0) {
                    let mut scored: Vec<(f64, f64, usize)> = pool
                        .iter()
                        .enumerate()
                        .map(|(i, (_, s, dist, _))| (jaccard(&qc.bits, &s.bits), *dist, i))
                        .collect();
                    scored.sort_by(|a, b| {
                        b.0.partial_cmp(&a.0).unwrap().then(a.1.partial_cmp(&b.1).unwrap())
                    });
                    pool_idx = scored.into_iter().take(FUNNEL_K).map(|(_, _, i)| i).collect();
                }
                if pool_idx.len() > POOL_CAP {
                    pool_idx.truncate(POOL_CAP);
                }
                pool_union = pool_union.max(pool_idx.len());
                let mut hits: Vec<([u64; 32], f64)> = Vec::new();
                for &i in &pool_idx {
                    let (_, s, _, fp) = &pool[i];
                    if fp == &[0u64; 32] {
                        continue;
                    }
                    let msv = modified_row(&qc, s, TOL);
                    if msv > MS_THRESH {
                        hits.push((*fp, msv));
                    }
                }
                hits.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
                // SYS-5 CFAR: adaptive keep from the noise floor (default-off
                // keeps the fixed TOP_N_ANALOG cut bit-identical).
                if params.cfar > 0.5 {
                    let sc: Vec<f64> = hits.iter().map(|h| h.1).collect();
                    let keep = cfar_keep(&sc, TOP_N_ANALOG, 500);
                    hits.truncate(keep);
                } else {
                    hits.truncate(TOP_N_ANALOG);
                }
                let mut vlib = Vec::with_capacity(cands.len());
                let mut vanalog = Vec::with_capacity(cands.len());
                let mut vfrag = Vec::with_capacity(cands.len());
                let mut vbin = Vec::with_capacity(cands.len());
                let mut vbinw = Vec::with_capacity(cands.len());
                let mut vstein = Vec::with_capacity(cands.len());
                let mut vmass = Vec::with_capacity(cands.len());
                let mut vlibce = Vec::with_capacity(cands.len());
                let mut vent = Vec::with_capacity(cands.len());
                let mut vgate = Vec::with_capacity(cands.len());
                let mut vibncos = Vec::with_capacity(cands.len());
                let mut vibnent = Vec::with_capacity(cands.len());
                let mut vibn = Vec::with_capacity(cands.len());
                for c in &cands {
                    let mut lib = 0.0;
                    let mut stein = 0.0;
                    let mut ent = 0.0;
                    let mut ibncos = 0.0;
                    let mut ibnent = 0.0;
                    let mut ibn = 0.0;
                    for s in &c.specs {
                        let v = cosine_row(&qc, s, TOL);
                        if v > lib {
                            lib = v;
                        }
                    }
                    let mut libce = lib;
                    if let Some(qce) = qc.ce {
                        let qb = ce_band(qce);
                        let mut found = false;
                        let mut best = 0.0;
                        for s in &c.specs {
                            if s.ce.map(ce_band) == Some(qb) {
                                found = true;
                                let v = cosine_row(&qc, s, TOL);
                                if v > best {
                                    best = v;
                                }
                            }
                        }
                        if found {
                            libce = best;
                        }
                    }
                    let mut analog = 0.0;
                    if let Some(cfp) = c.fp {
                        for (ofp, msv) in &hits {
                            let v = msv * chem_tanimoto(&cfp, ofp);
                            if v > analog {
                                analog = v;
                            }
                        }
                    }
                    let mut frag = 0.0;
                    for s in c.specs.iter().take(2) {
                        let v = overlap_count(&qloss, &s.floss) as f64 / qn;
                        if v > frag {
                            frag = v;
                        }
                    }
                    let (mut bscore, mut bwscore) = (0.0, 0.0);
                    for s in &c.specs {
                        let j = jaccard(&qc.bits, &s.bits);
                        if j > bscore {
                            bscore = j;
                        }
                        let wj = wjaccard(&qc.wb, &s.wb);
                        if wj > bwscore {
                            bwscore = wj;
                        }
                        let st = stein_row(&qc, s, TOL);
                        if st > stein {
                            stein = st;
                        }
                        let en = ent_row(&qc.mz, &qc.w, &s.mz, &s.w, TOL);
                        if en > ent {
                            ent = en;
                        }
                        let ic = ibn_modified_cosine(&qc.mz, &qc.w, &s.mz, &s.w, qc.prec, s.prec, TOL);
                        if ic > ibncos {
                            ibncos = ic;
                        }
                        let ie = ibn_entropy_similarity(&qc.mz, &qc.w, &s.mz, &s.w, TOL);
                        if ie > ibnent {
                            ibnent = ie;
                        }
                        let ib = ibn_fused_score(&qc.mz, &qc.w, &s.mz, &s.w, qc.prec, s.prec, TOL);
                        if ib > ibn {
                            ibn = ib;
                        }
                    }
                    vlib.push(lib);
                    vanalog.push(analog);
                    vfrag.push(frag);
                    vbin.push(bscore);
                    vbinw.push(bwscore);
                    vstein.push(stein);
                    vmass.push(mass_score(qnm, c.neutral));
                    vlibce.push(libce);
                    vent.push(ent);
                    vgate.push(gate_frac(&qc.mz, qc.prec, c.formula.as_ref()));
                    vibncos.push(ibncos);
                    vibnent.push(ibnent);
                    vibn.push(ibn);
                }
                let mut cols: HashMap<String, Vec<f64>> = HashMap::with_capacity(VARIANTS.len() * 2);
                cols.insert("lib".to_string(), vlib.clone());
                cols.insert("analog".to_string(), vanalog);
                cols.insert("frag".to_string(), vfrag);
                cols.insert("bin".to_string(), vbin);
                cols.insert("binw".to_string(), vbinw);
                cols.insert("stein".to_string(), vstein);
                cols.insert("mass".to_string(), vmass.clone()); // cloned: COMPUTED block below reuses vmass
                cols.insert("libce".to_string(), vlibce);
                cols.insert("ent".to_string(), vent);
                cols.insert("gate".to_string(), vgate.clone()); // cloned: COMPUTED block below reuses vgate
                cols.insert("ibncos".to_string(), vibncos);
                cols.insert("ibnent".to_string(), vibnent);
                cols.insert("ibn".to_string(), vibn);
                // S2 cleavage + Q6 entw + hand-set stumps (computed, additive).
                // fp LIVE when weights are loaded (trained MLP), else zeros.
                let (_qent_s, qent_exp) = query_entropy_info(&qc.w);
                // N2 NP table (data/np_W.bin). None = quarantined zeros.
                let np_w: Option<Vec<f32>> = params.np_weights.as_ref().and_then(|p| np::load_np_weights(p).ok());
                let mut vcleav = Vec::with_capacity(cands.len());
                let mut visco = Vec::with_capacity(cands.len());
                let mut vtree = Vec::with_capacity(cands.len());
                let mut vhung = Vec::with_capacity(cands.len());
                let mut vhungce = Vec::with_capacity(cands.len());
                let mut vtbm_raw = Vec::with_capacity(cands.len());
                let mut vnrare: Vec<bool> = Vec::with_capacity(cands.len());
                let mut vnp = Vec::with_capacity(cands.len());
                let mut vmotif = Vec::with_capacity(cands.len());
                let mut vfp = Vec::with_capacity(cands.len());
                let mut ventw = Vec::with_capacity(cands.len());
                let mut vlgbma = Vec::with_capacity(cands.len());
                let mut vlgbmb = Vec::with_capacity(cands.len());
                let mut vlgbmc = Vec::with_capacity(cands.len());
                for (ci, c) in cands.iter().enumerate() {
                    let smi = table.get(&c.key).map(|e| e.smiles.as_str()).unwrap_or("");
                    let cs = cleavage_score_shift(&qc.mz, &qc.w, smi, ashift);
                    let fs = match (&qfp, c.fp) {
                        (Some(q), Some(cf)) => pruned_tanimoto(q, &cf, qkeep),
                        _ => 0.0,
                    };
                    let es = entropy_grade(vgate[ci], qent_exp);
                    vcleav.push(cs);
                    visco.push(iso_score(&qc.mz, &qc.w, qc.prec, smi));
                    vtree.push(tree_channel_shift(&qc.mz, &qc.w, qc.prec, smi, ashift));
                    vhung.push(hung_channel_shift(&qc.mz, &qc.w, qc.prec, smi, ashift));
                    vnrare.push(nrare_ge2(smi));
                    vhungce.push(hungce_channel_shift(&qc.mz, &qc.w, qc.prec, smi, ashift, qc.ce, cand_ce(&c.specs)));
                    vtbm_raw.push(tbm_channel(vhung.last().copied().unwrap_or(0.0), c.fp));
                    vnp.push(np_score_smi(smi, np_w.as_ref()));
                    vmotif.push(motif_channel_shift(&qc.mz, &qc.w, qc.prec, smi, ashift));
                    vfp.push(fs);
                    ventw.push(es);
                    let (la, lb, lc) = lgbm_scores(vmass[ci], vgate[ci], cs, fs, es);
                    vlgbma.push(la);
                    vlgbmb.push(lb);
                    vlgbmc.push(lc);
                }
                                let vtbm = r532_discipline(&vhung, &vtbm_raw, &vlib);
cols.insert("cleav".to_string(), vcleav);
                cols.insert("iso".to_string(), visco);
                cols.insert("tree".to_string(), vtree);
                let vk1s = k1s_soup(&vhung, &vnrare);
                cols.insert("k1s".to_string(), vk1s);
                cols.insert("hung".to_string(), vhung);
                cols.insert("hungce".to_string(), vhungce);
cols.insert("tbm".to_string(), vtbm);
                cols.insert("np".to_string(), vnp);
                cols.insert("motif".to_string(), vmotif);
                cols.insert("fp".to_string(), vfp);
                cols.insert("entw".to_string(), ventw);
                cols.insert("lgbma".to_string(), vlgbma);
                cols.insert("lgbmb".to_string(), vlgbmb);
                cols.insert("lgbmc".to_string(), vlgbmc);
                // Phase 3 coverage-gate (M2555): regime context, observation-only.
                // Zero extra retrieval math: max/margin/interactions from lib/cleav.
                // Dumped automatically with dump_scores; train twin is coverage_derived.
                {
                    if let (Some(libv), Some(cleavv)) = (cols.get("lib"), cols.get("cleav")) {
                        let (vmax, vmarg, vlxc, vcxnc) = coverage_derived(libv, cleavv);
                        cols.insert("covmax".to_string(), vmax);
                        cols.insert("covmargin".to_string(), vmarg);
                        cols.insert("libxcov".to_string(), vlxc);
                        cols.insert("cleavxnocov".to_string(), vcxnc);
                    }
                }
                // M2559 query-scalar channels: per-query constants as features.
                // Engine-emitted (dump copies them verbatim); qscalar_vals is the single source.
                {
                    let (bpeak, ion, ff, fk, slot) = qscalar_vals(q);
                    let nq = cands.len();
                    cols.insert("qbpeak".to_string(), vec![bpeak; nq]);
                    cols.insert("qion".to_string(), vec![ion; nq]);
                    cols.insert("qinstfam".to_string(), vec![ff; nq]);
                    cols.insert("qinstknown".to_string(), vec![fk; nq]);
                    cols.insert("qadslot".to_string(), vec![slot; nq]);
                }
// LGBMR: trained Phase-2 ranker (observation only, never
                // fused). Quarantined to 0.0 unless the model loaded AND fp
                // is live (the model trained on live-fp features) AND the
                // emitted column set matches the training width.
                let vlgbmr = {
                    let order = if lgbm_model.is_some() && fp_live {
                        lgbm_file_order
                            .as_ref()
                            .filter(|o| o.iter().all(|c| cols.contains_key(c)))
                            .cloned()
                            .or_else(|| lgbm_feature_order(&cols))
                            .filter(|o| {
                            o.len() <= 64
                                && lgbm_model
                                    .as_ref()
                                    .map(|m| m.n_features == o.len())
                                    .unwrap_or(false)
                        })
                    } else {
                        None
                    };
                    let mut v = Vec::with_capacity(cands.len());
                    for ci in 0..cands.len() {
                        let s = match (&lgbm_model, &order) {
                            (Some(m), Some(o)) => {
                                let mut fv = [0.0f64; 64];
                                for (i, name) in o.iter().enumerate() {
                                    fv[i] = cols.get(name.as_str()).map(|c| c[ci]).unwrap_or(f64::NAN);
                                }
                                lgbm_score(m, &fv[..o.len()])
                            }
                            _ => 0.0,
                        };
                        v.push(s);
                    }
                    v
                };
                cols.insert("lgbmr".to_string(), vlgbmr);
                // nrrf (E64): cross-channel sharp neural consensus scores per
                // spectrum; fuse_molecule_rrf fuses them across spectra like
                // every other variant (RRF-60 across spectra is unchanged).
                let vnrrf = nrrf_scores(&cols, cands.len(), fp_live, &params);
                cols.insert("nrrf".to_string(), vnrrf);
                // mass-replace + lossgate + swap are molecule-level (applied
                // after fuse); per-spectrum swap contributes OR.
                let neutrals_s: Vec<Option<f64>> = cands.iter().map(|c| c.neutral).collect();
                if mass_swap_flag(
                    cols.get("lib").map(|v| v.as_slice()).unwrap_or(&[]),
                    cols.get("mass").map(|v| v.as_slice()).unwrap_or(&[]),
                    qnm,
                    &neutrals_s,
                ) {
                    mass_swap_any = true;
                }
                per_spec.push(cols);
                let _ = qis.get(si);
            }
            // N11 scoring-use (jhung: standalone ranked, NOT fused anywhere).
            // Union query peaks scored once per molecule; identical values in
            // every per_spec entry so RRF-across-spectra preserves union order.
            // S=1: union is identity (sorted), matching single-path jhung.
            if !qunion_src.is_empty() {
                let slices: Vec<(&[f64], &[f64])> = qunion_src
                    .iter()
                    .map(|(a, b)| (a.as_slice(), b.as_slice()))
                    .collect();
                let (uqmz, uqw) = joint_union_peaks(&slices);
                let mut vjhung = Vec::with_capacity(cands.len());
                for c in &cands {
                    let smi = table.get(&c.key).map(|e| e.smiles.as_str()).unwrap_or("");
                    vjhung.push(hung_channel_shift(&uqmz, &uqw, jprec, smi, jshift));
                }
                for cols in per_spec.iter_mut() {
                    cols.insert("jhung".to_string(), vjhung.clone());
                }
            }
            // N2 NP-likeness: per-candidate, unconditional (not union-dependent).
            // Identical values in every per_spec entry; None table -> 0.0.
            {
                let np_w: Option<Vec<f32>> = params.np_weights.as_ref().and_then(|p| np::load_np_weights(p).ok());
                let mut vnp = Vec::with_capacity(cands.len());
                for c in &cands {
                    let smi = table.get(&c.key).map(|e| e.smiles.as_str()).unwrap_or("");
                    vnp.push(np_score_smi(smi, np_w.as_ref()));
                }
                for cols in per_spec.iter_mut() {
                    cols.insert("np".to_string(), vnp.clone());
                }
            // N-CE hungce: hung x CE-band agreement, per (spectrum, candidate).
            // Spectrum-dependent (unlike np): values differ per per_spec entry.
            // Reuses the entry's already-computed hung (no rescoring); unknown
            // CE either side -> 1.0 multiplier (entry identical to hung).
            {
                for (si, cols) in per_spec.iter_mut().enumerate() {
                    let qce: Option<f64> = qs.get(si).and_then(|q| q.ce);
                    let vh: Vec<f64> = cols.get("hung").cloned().unwrap_or_default();
                    let mut vhungce = Vec::with_capacity(cands.len());
                    let mut vtbm_raw = Vec::with_capacity(cands.len());
                    for (ci, c) in cands.iter().enumerate() {
                        let h: f64 = vh.get(ci).copied().unwrap_or(0.0);
                        vhungce.push(h * ce_agree(qce, cand_ce(&c.specs)));
                        vtbm_raw.push(tbm_channel(h, c.fp));
                    }
                    cols.insert("hungce".to_string(), vhungce);
                                        let vlib_spec: Vec<f64> = cols.get("lib").cloned().unwrap_or_default();
                    let vtbm = r532_discipline(&vh, &vtbm_raw, &vlib_spec);
                    let vk1s: Vec<f64> = vh.iter().zip(cands.iter()).map(|(h, c)| if nrare_ge2(&c.smiles) { h * 0.5 } else { *h }).collect();
                    cols.insert("k1s".to_string(), vk1s);
cols.insert("tbm".to_string(), vtbm);
                }
            }
            }
            let keys: Vec<String> = cands.iter().map(|c| c.key.clone()).collect();
            let mut ranked = fuse_molecule_rrf(&per_spec, &keys, fp_live);
            if params.mass_replace > 0.5 {
                // molecule qnm = median of available per-spectrum qnms.
                let mut qvs: Vec<f64> = qnms.iter().filter_map(|v| *v).filter(|v| *v > 0.0).collect();
                qvs.sort_by(|a, b| a.partial_cmp(b).unwrap());
                if !qvs.is_empty() {
                    let qmed = qvs[qvs.len() / 2];
                    let ppm_of: HashMap<String, f64> = cands
                        .iter()
                        .filter_map(|c| c.neutral.map(|n| (c.key.clone(), (n - qmed) / qmed * 1e6)))
                        .collect();
                    if !ppm_of.is_empty() {
                        apply_mass_replace(&mut ranked, &ppm_of);
                    }
                }
            }
            if params.lossgate > 0.5 {
                // gate = mean across spectra (pass-first); vacuous-pass preserved.
                let n = keys.len();
                let mut gmean = vec![1.0; n];
                for i in 0..n {
                    let mut s = 0.0;
                    let mut k = 0;
                    for cols in &per_spec {
                        if let Some(g) = cols.get("gate").and_then(|v| v.get(i)).copied() {
                            s += g;
                            k += 1;
                        }
                    }
                    if k > 0 {
                        gmean[i] = s / k as f64;
                    }
                }
                let gate_of: HashMap<String, f64> =
                    keys.iter().enumerate().map(|(i, kk)| (kk.clone(), gmean[i])).collect();
                for list in ranked.values_mut() {
                    partition_by_gate(list, &gate_of);
                }
            }
            // LGBM pairs, mol-path: per-channel MAX + MEDIAN across spectra
            // (MTH-10: flat mean would drag a clean 20eV spectrum down with
            // noisy ones; MAX preserves the best-spectrum signal, MEDIAN adds
            // robustness. train_lgbm consumes "<ch>" (max) + "<ch>_med".)
            let dump_scores = if params.dump_scores > 0.5 {
                let n = keys.len();
                let mut agg: HashMap<String, Vec<f64>> = HashMap::new();
                if let Some(first) = per_spec.first() {
                    // All spectra share the same channel set; iterate sorted
                    // for deterministic serialization.
                    let mut channels: Vec<&String> = first.keys().collect();
                    channels.sort();
                    for ch in channels {
                        let mut maxv = vec![0.0; n];
                        let mut medv = vec![0.0; n];
                        for i in 0..n {
                            let mut col: Vec<f64> = Vec::with_capacity(per_spec.len());
                            for spec_cols in &per_spec {
                                if let Some(v) = spec_cols.get(ch).and_then(|vv| vv.get(i).copied()) {
                                    col.push(v);
                                }
                            }
                            if col.is_empty() {
                                continue;
                            }
                            col.sort_by(|a, b| a.partial_cmp(b).unwrap());
                            medv[i] = col[col.len() / 2];
                            maxv[i] = col[col.len() - 1];
                        }
                        agg.insert(ch.clone(), maxv);
                        agg.insert(format!("{}_med", ch), medv);
                    }
                }
                Some(agg)
            } else {
                None
            };
            let t_fuse = t0.elapsed();
            writeln!(
                h,
                "{}",
                serde_json::to_string(&EngineReply {
                    ranked,
                    pools: pool_union,
                    oracle_rank: None,
                    mass_swap: mass_swap_any,
                    prefilter_topk: None,
                    scores: dump_scores,
                    score_keys: if params.dump_scores > 0.5 { Some(keys.clone()) } else { None },
                    timing: vec![ms(t_parse), ms(t_qprep - t_parse), ms(t_cands - t_qprep), 0.0, 0.0, 0.0, 0.0, ms(t_fuse - t_cands)],
                })
                .unwrap()
            )
            .unwrap();
            h.flush().unwrap();
            let t_ser = t0.elapsed();
            writeln!(err, "sengine mol nspec={} cands={} pool={} ipc={} t_tot={:.1}", qs.len(), keys.len(), pool_union, ipc_bytes, ms(t_ser)).unwrap();
            continue;
        }
        // E1: qrow resolves the query spectrum from the engine-owned store
        // (no query-spectra JSON); q (full RawSpec) stays as the fallback.
        // qrow without params.store is a protocol error — fail loud.
        let q: RawSpec = match m.qrow {
            Some(r) => {
                let st = slim_store
                    .as_ref()
                    .expect("sengine: qrow without params.store");
                let (qm, qii) = slim::row_spec(st, r);
                RawSpec {
                    mzs: qm.to_vec(),
                    ints: qii.to_vec(),
                    prec: st.prec[r],
                    ce: slim::row_ce(st, r),
                    adduct: slim::row_adduct(st, r).map(|x| x.to_string()),
                    inst: slim::row_instrument(st, r).map(|x| x.to_string()),
                }
            }
            None => m.q.expect("sengine: query without q"),
        };
        let t_parse = t0.elapsed();
        let ms = |d: std::time::Duration| d.as_secs_f64() * 1000.0;
        let qc = prepare(&q.mzs, &q.ints, q.prec, params.qpeak, params.qloss, q.ce, q.adduct.as_deref(), q.inst.as_deref());
        let ashift: Option<f64> = q.adduct.as_deref().and_then(adduct_shift);
        let qloss = loss_set(&qc.mz, qc.prec);
        let qn = qloss.len().max(1) as f64;
        let qi: i64 = m.qi.unwrap_or(0);
        let qnm: Option<f64> = m.qnm;
        let oracle_truth: Option<String> = m.oracle_truth.clone();
        // candidates (table lookups only — prepared once at preload)
        let t_qprep = t0.elapsed();
        let cand_keys = m.cand_keys.unwrap_or_default();
        let mut cands: Vec<CandData> = Vec::with_capacity(cand_keys.len());
        for k in &cand_keys {
            ensure_key(&mut table, slim_store.as_ref(), &slim_rows, &slim_pos, &held_set, k);
            if let Some(e) = table.get_mut(k) {
                ensure_prepared(e, params.qpeak, params.qloss);
                cands.push(CandData {
                    key: k.clone(),
                    specs: e.specs.clone().unwrap_or_default(),
                    fp: if e.smiles.is_empty() { None } else { e.fp },
                    neutral: e.neutral,
                    formula: e.formula.clone(),
                });
            }
        }
        // pool (input order = distance order from the launcher; keep it).
        // Pool entry = first spectrum of the key — the same spectra the
        // launcher used to send per query as first-spectrum messages.
        let t_cands = t0.elapsed();
        let pool_keys = m.pool_keys.unwrap_or_default();
        let mut pool: Vec<(String, CSpectra, f64, [u64; 32])> = Vec::with_capacity(pool_keys.len());
        for k in &pool_keys {
            ensure_key(&mut table, slim_store.as_ref(), &slim_rows, &slim_pos, &held_set, k);
            if let Some(e) = table.get_mut(k) {
                ensure_prepared(e, params.qpeak, params.qloss);
                if let Some(s) = e.specs.as_ref().and_then(|v| v.first()) {
                    let d = (s.prec - qc.prec).abs();
                    pool.push((k.clone(), s.clone(), d, e.fp.unwrap_or([0u64; 32])));
                }
            }
        }
        // funnel: jaccard over first-spectrum bits when the pool is big.
        // funnel_off = 1 disables it (I6 A/B: donor-retention question).
        let t_pool = t0.elapsed();
        let mut pool_idx: Vec<usize> = (0..pool.len()).collect();
        if pool.len() > FUNNEL_MIN && params.funnel_off < 0.5 && qc.bits.iter().any(|&w| w != 0) {
            let mut scored: Vec<(f64, f64, usize)> = pool
                .iter()
                .enumerate()
                .map(|(i, (_, s, dist, _))| (jaccard(&qc.bits, &s.bits), *dist, i))
                .collect();
            scored.sort_by(|a, b| {
                b.0.partial_cmp(&a.0)
                    .unwrap()
                    .then(a.1.partial_cmp(&b.1).unwrap())
            });
            pool_idx = scored.into_iter().take(FUNNEL_K).map(|(_, _, i)| i).collect();
        }
        if pool_idx.len() > POOL_CAP {
            pool_idx.truncate(POOL_CAP);
        }
        // I6 funnel recall probe: echo first-K pool keys in funnel order.
        let prefilter_topk: Option<Vec<String>> = if params.recall_topk > 0.0 {
            let ordered: Vec<String> = pool_idx.iter().map(|&i| pool[i].0.clone()).collect();
            Some(funnel_topk(&ordered, params.recall_topk as usize))
        } else {
            None
        };
        // analog hits: first-spectrum mass-shift matches, ms > thresh, top 10
        let t_funnel = t0.elapsed();
        let mut hits: Vec<([u64; 32], f64)> = Vec::new();
        for &i in &pool_idx {
            let (_, s, _, fp) = &pool[i];
            if fp == &[0u64; 32] {
                continue;
            }
            let ms = modified_row(&qc, s, TOL);
            if ms > MS_THRESH {
                hits.push((*fp, ms));
            }
        }
        hits.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        // SYS-5 CFAR: adaptive keep from the noise floor (default-off keeps
        // the fixed TOP_N_ANALOG cut bit-identical).
        if params.cfar > 0.5 {
            let sc: Vec<f64> = hits.iter().map(|h| h.1).collect();
            let keep = cfar_keep(&sc, TOP_N_ANALOG, 500);
            hits.truncate(keep);
        } else {
            hits.truncate(TOP_N_ANALOG);
        }
        // channels per candidate, accumulated in locals then inserted once
        // (was: a HashMap lookup per channel per candidate).
        let t_analog = t0.elapsed();
        let mut vlib: Vec<f64> = Vec::with_capacity(cands.len());
        let mut vanalog: Vec<f64> = Vec::with_capacity(cands.len());
        let mut vfrag: Vec<f64> = Vec::with_capacity(cands.len());
        let mut vbin: Vec<f64> = Vec::with_capacity(cands.len());
        let mut vbinw: Vec<f64> = Vec::with_capacity(cands.len());
        let mut vstein: Vec<f64> = Vec::with_capacity(cands.len());
        let mut vmass: Vec<f64> = Vec::with_capacity(cands.len());
        let mut vlibce: Vec<f64> = Vec::with_capacity(cands.len());
        let mut vent: Vec<f64> = Vec::with_capacity(cands.len());
        let mut vgate: Vec<f64> = Vec::with_capacity(cands.len());
        let mut vibncos: Vec<f64> = Vec::with_capacity(cands.len());
        let mut vibnent: Vec<f64> = Vec::with_capacity(cands.len());
        let mut vibn: Vec<f64> = Vec::with_capacity(cands.len());
        for c in &cands {
            let mut lib = 0.0;
            let mut stein = 0.0;
            let mut ent = 0.0;
            let mut ibncos = 0.0;
            let mut ibnent = 0.0;
            let mut ibn = 0.0;
            for s in &c.specs {
                let v = cosine_row(&qc, s, TOL);
                if v > lib {
                    lib = v;
                }
            }
            // R2 CE band: same-band max; missing CE anywhere falls back to
            // lib, so the variant never scores below lib on missing data.
            let mut libce = lib;
            if let Some(qce) = qc.ce {
                let qb = ce_band(qce);
                let mut found = false;
                let mut best = 0.0;
                for s in &c.specs {
                    if s.ce.map(ce_band) == Some(qb) {
                        found = true;
                        let v = cosine_row(&qc, s, TOL);
                        if v > best {
                            best = v;
                        }
                    }
                }
                if found {
                    libce = best;
                }
            }
            let mut analog = 0.0;
            if let Some(cfp) = c.fp {
                for (ofp, ms) in &hits {
                    let v = ms * chem_tanimoto(&cfp, ofp);
                    if v > analog {
                        analog = v;
                    }
                }
            }
            let mut frag = 0.0;
            for s in c.specs.iter().take(2) {
                let v = overlap_count(&qloss, &s.floss) as f64 / qn;
                if v > frag {
                    frag = v;
                }
            }
            let (mut bscore, mut bwscore) = (0.0, 0.0);
            for s in &c.specs {
                let j = jaccard(&qc.bits, &s.bits);
                if j > bscore {
                    bscore = j;
                }
                let wj = wjaccard(&qc.wb, &s.wb);
                if wj > bwscore {
                    bwscore = wj;
                }
                let st = stein_row(&qc, s, TOL);
                if st > stein {
                    stein = st;
                }
                let en = ent_row(&qc.mz, &qc.w, &s.mz, &s.w, TOL);
                if en > ent {
                    ent = en;
                }
                let ic = ibn_modified_cosine(&qc.mz, &qc.w, &s.mz, &s.w, qc.prec, s.prec, TOL);
                if ic > ibncos {
                    ibncos = ic;
                }
                let ie = ibn_entropy_similarity(&qc.mz, &qc.w, &s.mz, &s.w, TOL);
                if ie > ibnent {
                    ibnent = ie;
                }
                let ib = ibn_fused_score(&qc.mz, &qc.w, &s.mz, &s.w, qc.prec, s.prec, TOL);
                if ib > ibn {
                    ibn = ib;
                }
            }
            vlib.push(lib);
            vanalog.push(analog);
            vfrag.push(frag);
            vbin.push(bscore);
            vbinw.push(bwscore);
            vstein.push(stein);
            vmass.push(mass_score(qnm, c.neutral));
            vlibce.push(libce);
            vent.push(ent);
            vgate.push(gate_frac(&qc.mz, qc.prec, c.formula.as_ref()));
            vibncos.push(ibncos);
            vibnent.push(ibnent);
            vibn.push(ibn);
        }
        let mut cols: HashMap<String, Vec<f64>> = HashMap::with_capacity(VARIANTS.len() * 2);
        cols.insert("lib".to_string(), vlib.clone());
        cols.insert("analog".to_string(), vanalog);
        cols.insert("frag".to_string(), vfrag);
        cols.insert("bin".to_string(), vbin);
        cols.insert("binw".to_string(), vbinw);
        cols.insert("stein".to_string(), vstein);
        cols.insert("mass".to_string(), vmass.clone()); // cloned: COMPUTED block below reuses vmass
        cols.insert("libce".to_string(), vlibce);
        cols.insert("ent".to_string(), vent);
        cols.insert("gate".to_string(), vgate.clone()); // cloned: COMPUTED block below reuses vgate
        cols.insert("ibncos".to_string(), vibncos);
        cols.insert("ibnent".to_string(), vibnent);
        cols.insert("ibn".to_string(), vibn);
        // S2 cleavage + Q6 entw + hand-set stumps (computed, additive).
        // fp LIVE when weights are loaded (trained MLP), else zeros.
        // WIN-FIRST Phase 1: trained fp prediction for this query.
        let qfp: Option<Vec<u64>> = fp_model.as_ref().map(|m| {
            fp_forward(m, &bin_feats(&qc.mz, &qc.w, qc.prec, qc.ce, qc.adduct_slot, qc.inst_fam, m.mask))
        });
        let qkeep: &[u32] = fp_model.as_ref().map(|m| m.keep.as_slice()).unwrap_or(&[]);
        let (_qent_s, qent_exp) = query_entropy_info(&qc.w);
        // N2 NP table (data/np_W.bin). None = quarantined zeros.
        let np_w: Option<Vec<f32>> = params.np_weights.as_ref().and_then(|p| np::load_np_weights(p).ok());
        let mut vcleav = Vec::with_capacity(cands.len());
        let mut visco = Vec::with_capacity(cands.len());
        let mut vtree: Vec<f64> = Vec::with_capacity(cands.len());
        let mut vhung = Vec::with_capacity(cands.len());
        let mut vhungce = Vec::with_capacity(cands.len());
        let mut vtbm_raw = Vec::with_capacity(cands.len());
        let mut vnrare: Vec<bool> = Vec::with_capacity(cands.len());
        let mut vnp = Vec::with_capacity(cands.len());
        let mut vmotif = Vec::with_capacity(cands.len());
        let mut vfp = Vec::with_capacity(cands.len());
        let mut ventw = Vec::with_capacity(cands.len());
        let mut vlgbma = Vec::with_capacity(cands.len());
        let mut vlgbmb = Vec::with_capacity(cands.len());
        let mut vlgbmc = Vec::with_capacity(cands.len());
        for (ci, c) in cands.iter().enumerate() {
            let smi = table.get(&c.key).map(|e| e.smiles.as_str()).unwrap_or("");
            let cs = cleavage_score_shift(&qc.mz, &qc.w, smi, ashift);
            let fs = match (&qfp, c.fp) {
                (Some(q), Some(cf)) => pruned_tanimoto(q, &cf, qkeep),
                _ => 0.0,
            };
            let es = entropy_grade(vgate[ci], qent_exp);
            vcleav.push(cs);
            vtree.push(tree_channel_shift(&qc.mz, &qc.w, qc.prec, smi, ashift));
            vhung.push(hung_channel_shift(&qc.mz, &qc.w, qc.prec, smi, ashift));
            vnrare.push(nrare_ge2(smi));
            vhungce.push(hungce_channel_shift(&qc.mz, &qc.w, qc.prec, smi, ashift, qc.ce, cand_ce(&c.specs)));
            vtbm_raw.push(tbm_channel(vhung.last().copied().unwrap_or(0.0), c.fp));
            vnp.push(np_score_smi(smi, np_w.as_ref()));
            vmotif.push(motif_channel_shift(&qc.mz, &qc.w, qc.prec, smi, ashift));
            vfp.push(fs);
            ventw.push(es);
            let (la, lb, lc) = lgbm_scores(vmass[ci], vgate[ci], cs, fs, es);
            vlgbma.push(la);
            vlgbmb.push(lb);
            vlgbmc.push(lc);
        }
                let vtbm = r532_discipline(&vhung, &vtbm_raw, &vlib);
cols.insert("cleav".to_string(), vcleav);
        cols.insert("iso".to_string(), visco);
        cols.insert("tree".to_string(), vtree);
        cols.insert("jhung".to_string(), vhung.clone());
        let vk1s = k1s_soup(&vhung, &vnrare);
        cols.insert("k1s".to_string(), vk1s);
        cols.insert("hung".to_string(), vhung);
        cols.insert("hungce".to_string(), vhungce);
cols.insert("tbm".to_string(), vtbm);
        cols.insert("np".to_string(), vnp);
        cols.insert("motif".to_string(), vmotif);
        cols.insert("fp".to_string(), vfp);
        cols.insert("entw".to_string(), ventw);
        cols.insert("lgbma".to_string(), vlgbma);
        cols.insert("lgbmb".to_string(), vlgbmb);
        cols.insert("lgbmc".to_string(), vlgbmc);
        // Phase 3 coverage-gate (M2555): regime context, observation-only.
        {
            if let (Some(libv), Some(cleavv)) = (cols.get("lib"), cols.get("cleav")) {
                let (vmax, vmarg, vlxc, vcxnc) = coverage_derived(libv, cleavv);
                cols.insert("covmax".to_string(), vmax);
                cols.insert("covmargin".to_string(), vmarg);
                cols.insert("libxcov".to_string(), vlxc);
                cols.insert("cleavxnocov".to_string(), vcxnc);
            }
        }
                // M2559 query-scalar channels: per-query constants as features.
        // Engine-emitted (dump copies them verbatim); qscalar_vals is the single source.
        {
            let (bpeak, ion, ff, fk, slot) = qscalar_vals(&q);
            let nq = cands.len();
            cols.insert("qbpeak".to_string(), vec![bpeak; nq]);
            cols.insert("qion".to_string(), vec![ion; nq]);
            cols.insert("qinstfam".to_string(), vec![ff; nq]);
            cols.insert("qinstknown".to_string(), vec![fk; nq]);
            cols.insert("qadslot".to_string(), vec![slot; nq]);
        }
// LGBMR: trained Phase-2 ranker (observation only, never
        // fused). Quarantined to 0.0 unless the model loaded AND fp
        // is live (the model trained on live-fp features) AND the
        // emitted column set matches the training width.
        let vlgbmr = {
            let order = if lgbm_model.is_some() && fp_live {
                lgbm_file_order
                    .as_ref()
                    .filter(|o| o.iter().all(|c| cols.contains_key(c)))
                    .cloned()
                    .or_else(|| lgbm_feature_order(&cols))
                    .filter(|o| {
                    o.len() <= 64
                        && lgbm_model
                            .as_ref()
                            .map(|m| m.n_features == o.len())
                            .unwrap_or(false)
                })
            } else {
                None
            };
            let mut v = Vec::with_capacity(cands.len());
            for ci in 0..cands.len() {
                let s = match (&lgbm_model, &order) {
                    (Some(m), Some(o)) => {
                        let mut fv = [0.0f64; 64];
                        for (i, name) in o.iter().enumerate() {
                            fv[i] = cols.get(name.as_str()).map(|c| c[ci]).unwrap_or(f64::NAN);
                        }
                        lgbm_score(m, &fv[..o.len()])
                    }
                    _ => 0.0,
                };
                v.push(s);
            }
            v
        };
        cols.insert("lgbmr".to_string(), vlgbmr);
        let keys: Vec<String> = cands.iter().map(|c| c.key.clone()).collect();
        let t_chan = t0.elapsed();
        let (mut ranked, oracle_rank) = fuse_rank(&keys, &cols, &params, oracle_truth.as_deref());
        // Router: MONEY GATE first — strong library hit (>= 0.9 cosine)
        // locks router to lib order (fuse_rank already routed overlap to
        // cascade==lib on hits); otherwise the entropy choice over computed
        // evidence (sparse: mass+cleav+hung; busy: gate+entw+hung).
        {
            let libmax: f64 = cols
                .get("lib")
                .map(|v| {
                    v.iter()
                        .filter(|&&x| !x.is_nan())
                        .cloned()
                        .fold(f64::NAN, f64::max)
                })
                .unwrap_or(f64::NAN);
            if libmax.is_nan() || libmax < 0.9 {
                let empty_fp: &[f64] = &[];
                let order = entropy_router_order(
                    cols.get("mass").map(Vec::as_slice).unwrap_or(&[]),
                    cols.get("gate").map(Vec::as_slice).unwrap_or(&[]),
                    cols.get("cleav").map(Vec::as_slice).unwrap_or(&[]),
                    cols.get("hung").map(Vec::as_slice).unwrap_or(&[]),
                    empty_fp,
                    cols.get("entw").map(Vec::as_slice).unwrap_or(&[]),
                    qent_exp,
                );
                let kv: Vec<String> = order
                    .into_iter()
                    .take(TOP_K_OUT)
                    .map(|i| keys[i].clone())
                    .collect();
                ranked.insert("router".to_string(), kv);
            }
        }
        // I6 mass-replace (engine follow-up): v8 rank-1-by-mass per ranked list.
        if params.mass_replace > 0.5 {
            if let Some(q) = qnm {
                if q > 0.0 {
                    let ppm_of: HashMap<String, f64> = cands
                        .iter()
                        .filter_map(|c| c.neutral.map(|n| (c.key.clone(), (n - q) / q * 1e6)))
                        .collect();
                    if !ppm_of.is_empty() {
                        apply_mass_replace(&mut ranked, &ppm_of);
                    }
                }
            }
        }
        // R2 loss-gate demotion: stable-partition each ranked list so
        // gate-passing keys keep order ahead of failing ones. Off = untouched.
        if params.lossgate > 0.5 {
            let gcol: &[f64] = cols.get("gate").map(Vec::as_slice).unwrap_or(&[]);
            let gate_of: HashMap<String, f64> = keys
                .iter()
                .enumerate()
                .map(|(i, k)| (k.clone(), gcol.get(i).copied().unwrap_or(1.0)))
                .collect();
            for list in ranked.values_mut() {
                partition_by_gate(list, &gate_of);
            }
        }
        let neutrals: Vec<Option<f64>> = cands.iter().map(|c| c.neutral).collect();
        let mass_swap = mass_swap_flag(
            cols.get("lib").map(|v| v.as_slice()).unwrap_or(&[]),
            cols.get("mass").map(|v| v.as_slice()).unwrap_or(&[]),
            qnm,
            &neutrals,
        );
        let t_fuse = t0.elapsed();
        // LGBM pairs: reuse the already-computed per-cand channel cols.
        let dump_scores = if params.dump_scores > 0.5 { Some(cols.clone()) } else { None };
        writeln!(
            h,
            "{}",
            serde_json::to_string(&EngineReply {
                ranked,
                pools: pool_idx.len(),
                    oracle_rank,
                mass_swap,
                prefilter_topk,
                scores: dump_scores,
                score_keys: if params.dump_scores > 0.5 { Some(cands.iter().map(|c| c.key.clone()).collect()) } else { None },
                // 8 stages, all known before serialization (ser+io stay on the
                // stderr line only). Order: parse,qprep,cands,pool,funnel,
                // analog,chan,fuse.
                timing: vec![
                    ms(t_parse),
                    ms(t_qprep - t_parse),
                    ms(t_cands - t_qprep),
                    ms(t_pool - t_cands),
                    ms(t_funnel - t_pool),
                    ms(t_analog - t_funnel),
                    ms(t_chan - t_analog),
                    ms(t_fuse - t_chan),
                ],
            })
            .unwrap()
        )
        .unwrap();
        h.flush().unwrap();
        let t_ser = t0.elapsed();
        writeln!(err, "sengine q={} cands={} pool={} ipc={} t_parse={:.1} t_qprep={:.1} t_cands={:.1} t_pool={:.1} t_funnel={:.1} t_analog={:.1} t_chan={:.1} t_fuse={:.1} t_ser={:.1} t_tot={:.1}", qi, keys.len(), pool_idx.len(), ipc_bytes, ms(t_parse), ms(t_qprep - t_parse), ms(t_cands - t_qprep), ms(t_pool - t_cands), ms(t_funnel - t_pool), ms(t_analog - t_funnel), ms(t_chan - t_analog), ms(t_fuse - t_chan), ms(t_ser - t_fuse), ms(t_ser))
            .unwrap();
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "structs") {
        structs_main();
        return;
    }
    if args.iter().any(|a| a == "dump-fp") {
        dump_fp_main();
        return;
    }
    if args.iter().any(|a| a == "sengine") {
        let stdin = std::io::stdin();
        let mut buf = String::new();
        stdin
            .read_line(&mut buf)
            .expect("sengine: read params");
        #[derive(Deserialize)]
        struct ParamsIn {
            params: EngineParams,
        }
        let pin: ParamsIn = serde_json::from_str(&buf).expect("sengine: parse params");
        let stdout = std::io::stdout();
        writeln!(
            stdout.lock(),
            "{}",
            serde_json::to_string(&Ready { ready: true }).unwrap()
        )
        .unwrap();
        sengine(pin.params);
        return;
    }
    if let Some(pos) = args.iter().position(|a| a == "build-slim") {
        // Rust slim-store builder (production path; scripts/build_slim.py is
        // the pinned reference + test oracle). Streams row groups; [hb]
        // progress + RSS to stderr.
        let mut train: Option<String> = None;
        let mut out: Option<String> = None;
        let mut it = args.iter().skip(pos + 1);
        while let Some(a) = it.next() {
            if a == "--train" {
                train = it.next().cloned();
            } else if a == "--out" {
                out = it.next().cloned();
            }
        }
        slimbuild::build_slim_main(
            &train.expect("build-slim: missing --train PARQUET"),
            &out.expect("build-slim: missing --out DIR"),
        );
        return;
    }
    if let Some(pos) = args.iter().position(|a| a == "build-pool") {
        // R3 pool-table emission (byte-twin of scripts/pool_build.py).
        // Train keys order comes from slim keys.json (first-seen);
        // train smiles fill from <out>/smiles.json unless --slim-smiles given.
        let mut tsv: Option<String> = None;
        let mut keys: Option<String> = None;
        let mut slim_smiles: Option<String> = None;
        let mut out: Option<String> = None;
        let mut it = args.iter().skip(pos + 1);
        while let Some(a) = it.next() {
            if a == "--tsv" {
                tsv = it.next().cloned();
            } else if a == "--train-keys" {
                keys = it.next().cloned();
            } else if a == "--slim-smiles" {
                slim_smiles = it.next().cloned();
            } else if a == "--out" {
                out = it.next().cloned();
            }
        }
        slimbuild::build_pool_main(
            &tsv.expect("build-pool: missing --tsv TSV[.gz]"),
            &keys.expect("build-pool: missing --train-keys keys.json"),
            slim_smiles.as_deref(),
            &out.expect("build-pool: missing --out DIR"),
        );
        return;
    }
    if let Some(pos) = args.iter().position(|a| a == "train-fp") {
        // Rust Phase-1 trainer (replaces scripts/train_fp.py): spectrum->Morgan
        // MLP, same .bin layout load_fp_model reads. Streams parquet; [hb]
        // progress + RSS to stderr.
        train_fp::train_fp_main(&args[pos + 1..]);
        return;
    }
    if let Some(pos) = args.iter().position(|a| a == "slimcheck") {
        // Equivalence probe for the slim port (test-then-swap): load the
        // store with the Rust loader and print the fingerprint + row bits.
        // `tests/test_slim_rust.py` compares every field against slim.py.
        let mut store: Option<String> = None;
        let mut row: Option<usize> = None;
        let mut it = args.iter().skip(pos + 1);
        while let Some(a) = it.next() {
            if a == "--store" {
                store = it.next().cloned();
            } else if a == "--row" {
                row = it.next().and_then(|v| v.parse().ok());
            }
        }
        let store = store.expect("slimcheck: missing --store DIR");
        let s = slim::load_slim(std::path::Path::new(&store));
        match row {
            Some(i) => println!("{}", slim::row_json(&s, i)),
            None => println!("{}", slim::slimcheck_json(&s)),
        }
        return;
    }
    eprintln!("usage: binvec <structs|sengine|dump-fp|slimcheck --store DIR [--row I]|build-slim --train P --out D|build-pool --tsv T --train-keys K --out D|train-fp --train P --out B --metrics J>");
    std::process::exit(2);
}

#[cfg(test)]
mod engine_tests {
    use super::*;

    fn approx(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-9
    }

    #[test]
    fn clean_cases() {
        let (m, w) = clean(&[100.0, 200.0, 300.0], &[1.0, 0.5, 0.25], 301.0);
        assert_eq!(m, vec![100.0, 200.0, 300.0]);
        assert!(approx(w[1], 0.7071067811865476));
        let (m, _) = clean(&[100.0, 200.0], &[1.0, 0.005], 201.0);
        assert_eq!(m, vec![100.0]);
        let (m, _) = clean(&[100.0, 500.0], &[1.0, 1.0], 201.0);
        assert_eq!(m, vec![100.0]);
        assert!(clean(&[], &[], 100.0).0.is_empty());
        assert!(clean(&[100.0], &[0.0], 101.0).0.is_empty());
        let big: Vec<f64> = (0..200).map(|x| x as f64).collect();
        let ones = vec![1.0; 200];
        assert_eq!(clean(&big, &ones, 500.0).0.len(), 64);
    }

    #[test]
    fn quantize_matches_python() {
        // int(round(mz/0.05)) & 0xFFFFFFFF from the banked reference battery
        assert_eq!(qbin(100.0, 0.05), 2000);
        assert_eq!(qbin(200.5, 0.05), 4010);
        assert_eq!(qbin(350.25, 0.05), 7005);
        assert_eq!(qbin(400.0 - 100.0, 0.01), 30000);
        assert_eq!(qbin(400.0 - 200.5, 0.01), 19950);
        assert_eq!(qbin(400.0 - 350.25, 0.01), 4975);
    }

    #[test]
    fn adduct_table_matches_python() {
        assert!(approx(adduct_shift("[M+H]+").unwrap(), 1.007276));
        assert!(approx(adduct_shift("[M+Na]+").unwrap(), 22.989218));
        assert!(approx(adduct_shift("[M+NH4]+").unwrap(), 18.033823));
        assert!(approx(adduct_shift("[M+K]+").unwrap(), 38.963158));
        assert!(approx(adduct_shift("[M-H]-").unwrap(), -1.007276));
        assert!(approx(adduct_shift("[M+Cl]-").unwrap(), 34.968853));
        assert!(approx(adduct_shift("[M-H2O+H]+").unwrap(), -17.003289));
        assert!(approx(adduct_shift("[M-2H2O+H]+").unwrap(), -35.013854));
        assert!(approx(adduct_shift("[M-H2O-H]-").unwrap(), -19.017841));
        // R2: formate was 43.990901 (double-subtracted proton, ~1 Da off).
        assert!(approx(adduct_shift("[M+CH2O2-H]-").unwrap(), 44.998203));
        // Q1: HCOO alias resolves to the same shift.
        assert!(approx(adduct_shift("[M+HCOO]-").unwrap(), 44.998203));
        assert!(approx(adduct_shift("[M]+").unwrap(), 0.0));
        assert!(approx(500.0 - adduct_shift("[M+H]+").unwrap(), 498.992724));
        assert!(adduct_shift("[NOPE]").is_none());
    }

    #[test]
    fn ce_band_edges() {
        assert_eq!(ce_band(20.0), 0);
        assert_eq!(ce_band(25.0), 0);
        assert_eq!(ce_band(25.1), 1);
        assert_eq!(ce_band(40.0), 1);
        assert_eq!(ce_band(50.0), 1);
        assert_eq!(ce_band(50.1), 2);
        assert_eq!(ce_band(60.0), 2);
    }

    #[test]
    fn entropy_single_peak_quarter_and_self_is_one() {
        // single peak: S = 0 -> exponent 0.25.
        assert!(approx(entropy_exp(&[3.0]), 0.25));
        // empty/zero -> linear fallback.
        assert!(approx(entropy_exp(&[]), 1.0));
        // self-match is exactly 1.0 (same accumulation order both sides).
        let mz = vec![100.0, 200.0, 300.0];
        let w = vec![1.0, 0.5, 0.25];
        assert!(approx(ent_row(&mz, &w, &mz, &w, 0.01), 1.0));
        assert_eq!(ent_row(&[], &[], &mz, &w, 0.01), 0.0);
    }

    #[test]
    fn wl2_determinism_and_spot() {
        // pins the N1 WL-2 bit layout (JS mirror
        // scratch/logs/n1-wl2-jsmirror.json): CCO = exactly these 7 bits.
        let a = wl2_bits_4096("CCO");
        assert_eq!(a, wl2_bits_4096("CCO"));
        for bit in [1040usize, 1610, 1780, 2217, 3146, 3218, 4054].iter() {
            assert!(a[*bit / 64] & (1u64 << (*bit % 64)) != 0, "CCO missing bit {}", bit);
        }
        let mut n = 0u32;
        for w in a.iter() {
            n += w.count_ones();
        }
        assert_eq!(n, 7);
        let z = wl2_bits_4096("");
        assert!(z.iter().all(|w| *w == 0));
        assert_ne!(a, wl2_bits_4096("CCN"));
        let benz = wl2_bits_4096("c1ccccc1");
        let mut nb = 0u32;
        for w in benz.iter() {
            nb += w.count_ones();
        }
        assert_eq!(nb, 6); // benzene chain: R0:C + 2xR1 + 3xR2 = 6 unique
        assert!(benz[1586 / 64] & (1u64 << (1586 % 64)) != 0);
    }

    #[test]
    fn gate_vacuous_passes_and_subset_logic() {
        // no peaks -> vacuous 1.0, even without a formula.
        assert!(approx(gate_frac(&[], 200.0, None), 1.0));
        // hexose loss observed at prec - 162.052823.
        let qmz = vec![37.947177, 150.0];
        assert!(approx(gate_frac(&qmz, 200.0, None), 1.0)); // unknown = no gate
        let mut full = BTreeMap::new();
        full.insert("C".to_string(), 6);
        full.insert("H".to_string(), 12);
        full.insert("O".to_string(), 6);
        assert!(approx(gate_frac(&qmz, 200.0, Some(&full)), 1.0));
        let mut short = BTreeMap::new();
        short.insert("C".to_string(), 6);
        short.insert("H".to_string(), 12);
        short.insert("O".to_string(), 4); // hexose needs O5
        assert!(approx(gate_frac(&qmz, 200.0, Some(&short)), 0.0));
        // formula parser: ethanol counts heavy atoms + implicit H (3+2+1).
        let fc = formula_counts("CCO").unwrap();
        assert_eq!(fc.get("C"), Some(&2));
        assert_eq!(fc.get("O"), Some(&1));
        assert_eq!(fc.get("H"), Some(&6));
        assert_eq!(formula_counts(""), None);
    }

    #[test]
    fn tree_channel_explains_loss_without_frags() {
        // Empty SMILES -> no cleavage frags; the H2O-loss peak must still
        // explain half the intensity (mirror-traced in worker: 0.35 exact).
        let qmz = vec![200.0 - 18.01056468403, 150.0];
        let qw = vec![1.0, 1.0];
        let s = tree_channel(&qmz, &qw, 200.0, "");
        assert!((s - 0.35).abs() < 1e-9);
        assert_eq!(tree_channel(&[], &[], 200.0, ""), 0.0);
    }

    #[test]
    fn hungarian_channel_pinned_properties() {
        // Mirror: scratch/gen/hungchan-mirror.json (exact 1.0, shifted 0.0,
        // vacuous 0.0, reuse-relaxation 0.9 >= hungarian 0.8).
        let q = vec![100.0, 100.02, 150.0];
        let w = vec![1.0, 1.0, 1.0];
        assert!((hungarian_channel(&q, &w, &[100.0, 100.02, 150.0], 0.02) - 1.0).abs() < 1e-9);
        assert_eq!(hungarian_channel(&q, &w, &[100.2, 100.22, 150.2], 0.02), 0.0);
        assert_eq!(hungarian_channel(&[], &[], &[1.0], 0.02), 0.0);
        assert_eq!(hungarian_channel(&q, &w, &[], 0.02), 0.0);
        let h = hungarian_channel(&[100.0, 100.02], &[1.0, 1.0], &[100.01, 100.05], 0.1);
        assert!((h - 0.8).abs() < 1e-9, "trap fixture scores 0.8, got {}", h);
    }

    #[test]
    fn hungarian_classic_275_and_empty_zero() {
        // Classic 4x4 assignment optimum is 275 (mirror-traced in worker);
        // empty matrix is 0.0. Engine fn only, no wiring in this bit.
        let c = vec![
            vec![90.0, 75.0, 75.0, 80.0],
            vec![35.0, 85.0, 55.0, 65.0],
            vec![125.0, 95.0, 90.0, 105.0],
            vec![45.0, 110.0, 95.0, 115.0],
        ];
        assert!((hungarian_total(&c) - 275.0).abs() < 1e-9);
        let e: Vec<Vec<f64>> = vec![];
        assert_eq!(hungarian_total(&e), 0.0);
    }

    #[test]
    fn lossgate_partition_stable_pass_first() {
        let mut list = vec!["b".to_string(), "a".to_string(), "c".to_string()];
        let mut g = HashMap::new();
        g.insert("a".to_string(), 1.0);
        g.insert("b".to_string(), 0.0);
        g.insert("c".to_string(), 1.0);
        partition_by_gate(&mut list, &g);
        assert_eq!(list, vec!["a".to_string(), "c".to_string(), "b".to_string()]);
        // missing key passes vacuously; empty list safe.
        let mut list2 = vec!["z".to_string()];
        partition_by_gate(&mut list2, &HashMap::new());
        assert_eq!(list2, vec!["z".to_string()]);
        let mut empty: Vec<String> = vec![];
        partition_by_gate(&mut empty, &g);
        assert!(empty.is_empty());
    }

    #[test]
    fn median_std_rank_match_pandas() {
        assert!(approx(median(vec![3.0, 1.0, 2.0]).unwrap(), 2.0));
        assert!(approx(median(vec![4.0, 1.0, 3.0, 2.0]).unwrap(), 2.5));
        assert!(median(vec![]).is_none());
        let m = 2.0;
        assert!(approx(sample_std(&[3.0, 2.0, 1.0], m), 1.0));
        assert!(sample_std(&[5.0], 5.0).is_nan());
        assert_eq!(rank_min_desc(&[0.5, 0.9, 0.9, 0.1]), vec![3.0, 1.0, 1.0, 4.0]);
    }

    #[test]
    fn channels_match_python_reference() {
        // banked reference: q=(100,200) vs k1 identical, k2 far, k3 near-miss
        let q = prepare(&[100.0, 200.0], &[1.0, 1.0], 201.0, 0.05, 0.01, None, None, None);
        let k1 = prepare(&[100.0, 200.0], &[1.0, 1.0], 201.0, 0.05, 0.01, None, None, None);
        let k2 = prepare(&[150.0, 250.0], &[1.0, 1.0], 251.0, 0.05, 0.01, None, None, None);
        let k3 = prepare(&[100.05, 300.0], &[0.9, 0.8], 301.0, 0.05, 0.01, None, None, None);
        assert!(approx(cosine_row(&q, &k1, TOL), 1.0));
        assert!(approx(cosine_row(&q, &k2, TOL), 0.0));
        let ql = loss_set(&q.mz, q.prec);
        let f1 = loss_set(&k1.mz, k1.prec);
        let f3 = loss_set(&k3.mz, k3.prec);
        let qn = ql.len().max(1) as f64;
        assert!(approx(overlap_count(&ql, &f1) as f64 / qn, 1.0));
        // frag k3 == 0.5 in the banked reference
        assert!(approx(overlap_count(&ql, &f3) as f64 / qn, 0.5));
        // bin self-channel is exact Jaccard 1.0
        assert!(approx(jaccard(&q.bits, &k1.bits), 1.0));
        assert!(approx(wjaccard(&q.wb, &k1.wb), 1.0));
    }

    #[test]
    fn z_rrf_match_pandas() {
        // banked: lib [0.9,0.5,0.0] etc. pandas rank(ascending=False, method="min"),
        // RRF base 60: 1/(60+rank) summed over 3 channels.
        // a: ranks 1,2,2 -> 1/61+1/62+1/62 = 0.048651507139079855
        // b: ranks 2,1,2 -> same 0.048651507139079855
        // c: ranks 3,3,1 -> 1/63+1/63+1/61 = 0.04813947436898257
        let lib = vec![0.9, 0.5, 0.0];
        let analog = vec![0.2, 0.8, 0.1];
        let frag = vec![0.3, 0.3, 0.9];
        let keys = vec!["a".to_string(), "b".to_string(), "c".to_string()];
        let mut cols = HashMap::new();
        cols.insert("lib".to_string(), lib.clone());
        cols.insert("analog".to_string(), analog.clone());
        cols.insert("frag".to_string(), frag.clone());
        cols.insert("bin".to_string(), vec![0.0, 0.0, 0.0]);
        cols.insert("binw".to_string(), vec![0.0, 0.0, 0.0]);
        cols.insert("stein".to_string(), vec![0.0, 0.0, 0.0]);
        cols.insert("mass".to_string(), vec![1.0, 0.5, 0.0]);
        // exact RRF scores via the same rank helper (locks base + min-rank)
        let rrf_of = |chs: &[Vec<f64>]| -> Vec<f64> {
            let rs: Vec<Vec<f64>> = chs.iter().map(|c| rank_min_desc(c)).collect();
            (0..3)
                .map(|i| {
                    rs.iter()
                        .map(|r| 1.0 / (RRF_BASE + r[i]))
                        .sum()
                })
                .collect()
        };
        let rrf = rrf_of(&[lib, analog, frag]);
        assert!((rrf[0] - 0.048651507139079855).abs() < 1e-12);
        assert!((rrf[1] - 0.048651507139079855).abs() < 1e-12);
        assert!((rrf[2] - 0.04813947436898257).abs() < 1e-12);
        let fw = EngineParams::neutral(0.05, 0.01);
        let ranked = fuse_rank(&keys, &cols, &fw, None).0;
        // neutral genome reproduces legacy fusions bit-identically
        assert_eq!(ranked["zw"], ranked["z"]);
        assert_eq!(ranked["rrfw"], ranked["rrf"]);
        let z = &ranked["z"];
        assert_eq!(z[0], "b"); // banked z: b=0.6412 > a=-0.0566 > c=-0.5846
        // rrf top-25 contains all three, ties keep candidate order
        assert_eq!(ranked["rrf"].len(), 3);
        // rrf order: a,b tie on 0.04865... -> stable candidate order keeps a first
        assert_eq!(ranked["rrf"][0], "a");
        assert_eq!(ranked["rrf"][1], "b");
        assert_eq!(ranked["rrf"][2], "c");
    }

    #[test]
    fn oracle_truth_positions_full_order() {
        // ORACLE: truth rank = 1-indexed position in the FULL fused-score
        // order (0 = absent), per variant; no truth sent -> no map.
        let keys = vec!["a".to_string(), "t".to_string(), "b".to_string()];
        let mut cols = HashMap::new();
        cols.insert("mass".to_string(), vec![0.1, 0.9, 0.3]);
        let fw = EngineParams::neutral(0.05, 0.01);
        let (ranked, oracle) = fuse_rank(&keys, &cols, &fw, Some("t"));
        assert_eq!(ranked["mass"][0], "t");
        let om = oracle.expect("oracle map must be present when truth is sent");
        assert_eq!(om["mass"], 1);
        // missing channels are all-NaN -> NaN-last stable order [a,t,b]
        assert_eq!(om["lib"], 2);
        let (_, oracle_abs) = fuse_rank(&keys, &cols, &fw, Some("zzz"));
        let oa = oracle_abs.expect("oracle map present even for unknown truth");
        assert!(oa.values().all(|&r| r == 0), "unknown truth must rank 0, got {:?}", oa);
        let (_, oracle_none) = fuse_rank(&keys, &cols, &fw, None);
        assert!(oracle_none.is_none());
    }

    #[test]
    fn pure_fusion_sums_channels() {
        // pure = z(stein) + z(frag) + z(mass), equal weights, NaN-skipped.
        // stein [0.9,0.5,0.0] -> z [0.9610,0.0739,-1.0349]
        // frag  [0.3,0.3,0.9] -> z [-0.5774,-0.5774,1.1547]
        // mass  [1.0,0.5,0.0] -> z [1.0,0.0,-1.0]
        // pure = [1.3836,-0.5035,-0.8802] -> order a,b,c.
        let keys = vec!["a".to_string(), "b".to_string(), "c".to_string()];
        let mut cols = HashMap::new();
        cols.insert("lib".to_string(), vec![0.9, 0.5, 0.0]);
        cols.insert("analog".to_string(), vec![0.2, 0.8, 0.1]);
        cols.insert("frag".to_string(), vec![0.3, 0.3, 0.9]);
        cols.insert("bin".to_string(), vec![0.0, 0.0, 0.0]);
        cols.insert("binw".to_string(), vec![0.0, 0.0, 0.0]);
        cols.insert("stein".to_string(), vec![0.9, 0.5, 0.0]);
        cols.insert("mass".to_string(), vec![1.0, 0.5, 0.0]);
        let fw = EngineParams::neutral(0.05, 0.01);
        let ranked = fuse_rank(&keys, &cols, &fw, None).0;
        assert_eq!(ranked["pure"], vec!["a".to_string(), "b".to_string(), "c".to_string()]);
    }

    #[test]
    fn lazy_prep_matches_eager_and_caches() {
        // M209: prepare-on-first-use == eager values bit-for-bit; raw dropped,
        // second call a no-op; empty-smiles fp is zeros (pool skips it).
        let raws = vec![
            RawSpec { mzs: vec![100.0, 200.0], ints: vec![1.0, 0.5], prec: 201.0, ce: None, adduct: None, inst: None },
            RawSpec { mzs: vec![150.0], ints: vec![1.0], prec: 251.0, ce: None, adduct: None, inst: None },
        ];
        let eager: Vec<CSpectra> = raws
            .iter()
            .map(|s| prepare(&s.mzs, &s.ints, s.prec, 0.05, 0.01, None, None, None))
            .collect();
        let mut e = TableEntry {
            raw: raws, specs: None, smiles: "CCO".to_string(), fp: None,
            neutral: Some(200.0), formula: None,
        };
        ensure_prepared(&mut e, 0.05, 0.01);
        assert!(e.raw.is_empty(), "raw dropped after prepare");
        let got = e.specs.clone().unwrap();
        assert_eq!(got.len(), eager.len());
        for (a, b) in got.iter().zip(eager.iter()) {
            assert_eq!(a.mz, b.mz);
            assert_eq!(a.w, b.w);
            assert_eq!(a.prec, b.prec);
            assert_eq!(a.norm, b.norm);
            assert_eq!(a.sw, b.sw);
            assert_eq!(a.snorm, b.snorm);
            assert_eq!(a.bits, b.bits);
            assert_eq!(a.wb, b.wb);
            assert_eq!(a.floss, b.floss);
        }
        assert_eq!(e.fp, Some(morgan_bits_2048("CCO")));
        let fp_before = e.fp;
        ensure_prepared(&mut e, 0.05, 0.01);
        assert_eq!(e.fp, fp_before, "second call is a no-op");
        assert_eq!(e.specs.clone().unwrap().len(), eager.len());
        let mut e2 = TableEntry {
            raw: vec![], specs: None, smiles: String::new(), fp: None,
            neutral: None, formula: None,
        };
        ensure_prepared(&mut e2, 0.05, 0.01);
        assert_eq!(e2.fp, Some([0u64; 32]));
        assert!(e2.specs.unwrap().is_empty());
    }

    #[test]
    fn weighted_genome_moves_rankings() {
        // genome: per-channel z + RRF weights, cascade/router gates (defaults neutral).
        // lib max 0.8 stays below the MONEY GATE (0.9) so the cascade-gate leg
        // flip is exercised; 0.9 would hit-lock cascade to lib on both legs.
        let lib = vec![0.8, 0.5, 0.0];
        let analog = vec![0.2, 0.8, 0.1];
        let frag = vec![0.3, 0.3, 0.9];
        let keys = vec!["a".to_string(), "b".to_string(), "c".to_string()];
        let mut cols = HashMap::new();
        cols.insert("lib".to_string(), lib);
        cols.insert("analog".to_string(), analog);
        cols.insert("frag".to_string(), frag);
        cols.insert("bin".to_string(), vec![0.1, 0.2, 0.3]);
        cols.insert("binw".to_string(), vec![0.0, 0.0, 0.0]);
        cols.insert("stein".to_string(), vec![0.0, 0.0, 0.0]);
        cols.insert("hung".to_string(), vec![0.1, 0.9, 0.2]); // V3: pins fallback max (differs from libz leg)
        cols.insert("mass".to_string(), vec![1.0, 0.5, 0.0]);
        // analog-heavy genome (novel-lane shape): zw top flips from b to a... verify known flip:
        // neutral zw top is b (banked z: b=0.6412 first). lib-heavy genome keeps b.
        let mut fw = EngineParams::neutral(0.05, 0.01);
        assert_eq!(fuse_rank(&keys, &cols, &fw, None).0["zw"][0], "b");
        fw.wl = 3.0;
        fw.wa = 0.1;
        fw.wf = 0.1;
        assert_eq!(fuse_rank(&keys, &cols, &fw, None).0["zw"][0], "a");
        // cascade gate: default 3.0 -> analog leg (max libz ~1.0 < 3); gate 0.0 -> lib leg
        let mut fw2 = EngineParams::neutral(0.05, 0.01);
        let leg_default = fuse_rank(&keys, &cols, &fw2, None).0["cascade"].clone();
        fw2.casc_z = 0.0;
        let leg_zero = fuse_rank(&keys, &cols, &fw2, None).0["cascade"].clone();
        assert_ne!(leg_default, leg_zero);
        // V3 pin: else-branch == per-candidate max(analogz, hungz) (mirror scratch/gen/cascfung-mirror.json)
        assert_eq!(leg_default, vec!["b", "a", "c"]);
        // rrfw neutral == rrf; analog-heavy rrfw flips c (frag-best) down
        let fw3 = EngineParams::neutral(0.05, 0.01);
        assert_eq!(fuse_rank(&keys, &cols, &fw3, None).0["rrfw"], fuse_rank(&keys, &cols, &fw3, None).0["rrf"]);
    }

    #[test]
    fn stein_mass_weighted_self_and_far() {
        // Stein-Scott-lite: self 1.0, far 0.0, and high-mass matches outweigh low-mass.
        let q = prepare(&[100.0, 900.0], &[1.0, 1.0], 901.0, 0.05, 0.01, None, None, None);
        let same = prepare(&[100.0, 900.0], &[1.0, 1.0], 901.0, 0.05, 0.01, None, None, None);
        let far = prepare(&[150.0, 250.0], &[1.0, 1.0], 251.0, 0.05, 0.01, None, None, None);
        assert!((stein_row(&q, &same, TOL) - 1.0).abs() < 1e-9);
        assert_eq!(stein_row(&q, &far, TOL), 0.0);
        // low-only vs high-only match: high-mass partial scores higher than low-mass partial
        let low = prepare(&[100.0, 500.0], &[1.0, 1.0], 501.0, 0.05, 0.01, None, None, None);
        let high = prepare(&[900.0, 500.0], &[1.0, 1.0], 901.0, 0.05, 0.01, None, None, None);
        assert!(stein_row(&q, &high, TOL) > stein_row(&q, &low, TOL));
        // cosine ties single-peak matches (both 0.5); stein separates by mass
        assert!((cosine_row(&q, &high, TOL) - cosine_row(&q, &low, TOL)).abs() < 1e-9);
        assert!(stein_row(&q, &high, TOL) > stein_row(&q, &low, TOL));
    }

    #[test]
    fn mass_grading_v8_numbers() {
        // v8 Version-22: CENTER -1.5, FREE 3.0, FULL 8.0.
        assert_eq!(mass_score(Some(500.0), Some(500.0)), 1.0); // -0.0ppm... within free
        assert_eq!(mass_score(Some(1000.0), Some(1000.0)), 1.0);
        // +8ppm (1000.008) => dev |8-(-1.5)|=9.5 > FULL 8 => 0.0
        assert_eq!(mass_score(Some(1000.0), Some(1000.008)), 0.0);
        // +5ppm (1000.005) => dev 6.5 -> 1-(6.5-3)/5 = 0.3
        assert!((mass_score(Some(1000.0), Some(1000.005)) - 0.3).abs() < 1e-9);
        assert_eq!(mass_score(None, Some(500.0)), 0.0);
        assert_eq!(mass_score(Some(500.0), None), 0.0);
        // swap flag: lib-leader off-mass + weak lib => true; strong lib => false
        assert!(mass_swap_flag(&[0.5], &[0.0], Some(1000.0), &[Some(1020.0)]));
        assert!(!mass_swap_flag(&[0.95], &[0.0], Some(1000.0), &[Some(1020.0)]));
        assert!(!mass_swap_flag(&[0.5], &[1.0], Some(1000.0), &[Some(1000.0)]));
        assert!(!mass_swap_flag(&[0.5], &[0.0], None, &[Some(1020.0)]));
    }

    #[test]
    fn mass_replace_moves_bad_leader() {
        // I6: rank-1 |ppm-CENTER| = |20-(-1.5)| > 5 -> min-|ppm| key fronts.
        let mut ranked: HashMap<String, Vec<String>> = HashMap::new();
        ranked.insert("z".to_string(), vec!["a".to_string(), "b".to_string(), "c".to_string()]);
        let ppm: HashMap<String, f64> =
            [("a".to_string(), 20.0), ("b".to_string(), 1.0), ("c".to_string(), 2.0)]
                .into_iter()
                .collect();
        apply_mass_replace(&mut ranked, &ppm);
        assert_eq!(ranked["z"], vec!["b".to_string(), "a".to_string(), "c".to_string()]);
        // leader already best -> untouched.
        let mut ranked2: HashMap<String, Vec<String>> = HashMap::new();
        ranked2.insert("z".to_string(), vec!["b".to_string(), "a".to_string()]);
        apply_mass_replace(&mut ranked2, &ppm);
        assert_eq!(ranked2["z"], vec!["b".to_string(), "a".to_string()]);
        // no ppms -> no-op, never panics.
        let mut ranked3: HashMap<String, Vec<String>> = HashMap::new();
        ranked3.insert("z".to_string(), vec!["a".to_string()]);
        apply_mass_replace(&mut ranked3, &HashMap::new());
        assert_eq!(ranked3["z"], vec!["a".to_string()]);
    }

    #[test]
    fn funnel_topk_slices_in_order() {
        let keys: Vec<String> = ["a", "b", "c"].iter().map(|s| s.to_string()).collect();
        assert_eq!(funnel_topk(&keys, 2), vec!["a".to_string(), "b".to_string()]);
        assert_eq!(funnel_topk(&keys, 0), Vec::<String>::new());
        assert_eq!(funnel_topk(&keys, 99).len(), 3);
    }

    #[test]
    fn qscalar_vals_match_parity_prototype() {
        // M2559: twins the JS parity-here (9/9): t2/pb/unknown.
        let q = RawSpec { mzs: vec![100.0], ints: vec![0.1, 0.5, 1.0], prec: 500.0, ce: None, adduct: Some("[M+H]+".to_string()), inst: Some("timsTOF".to_string()) };
        assert_eq!(qscalar_vals(&q), (1.0, 1.0, 0.0, 1.0, 0.0));
        let q2 = RawSpec { mzs: vec![], ints: vec![], prec: 0.0, ce: None, adduct: Some("[M-H]-".to_string()), inst: Some("LC-ESI-QTOF".to_string()) };
        assert_eq!(qscalar_vals(&q2), (0.0, -1.0, 0.25, 1.0, 1.0));
        let q3 = RawSpec { mzs: vec![], ints: vec![], prec: 0.0, ce: None, adduct: None, inst: None };
        assert_eq!(qscalar_vals(&q3), (0.0, 0.0, -1.0, 0.0, 17.0));
    }
    #[test]
    fn reply_scores_present_only_when_dumped() {
        // scores=None serializes without the key (normal runs pay nothing);
        // Some round-trips channel -> per-cand floats for OOF training.
        let mut ch: HashMap<String, Vec<f64>> = HashMap::new();
        ch.insert("mass".to_string(), vec![0.9, 0.1]);
        let r = EngineReply { ranked: HashMap::new(), pools: 0, mass_swap: false, prefilter_topk: None, timing: vec![], scores: Some(ch), score_keys: None, oracle_rank: None };
        let s = serde_json::to_string(&r).unwrap();
        assert!(s.contains("\"scores\":{\"mass\":[0.9,0.1]}"), "scores must round-trip, got {}", s);
        let r2 = EngineReply { ranked: HashMap::new(), pools: 0, mass_swap: false, prefilter_topk: None, timing: vec![], scores: None, score_keys: None, oracle_rank: None };
        assert!(!serde_json::to_string(&r2).unwrap().contains("scores"), "scores=None must be skipped");
    }

    #[test]
    fn analog_empty_pool_is_zero() {
        // TRULY far pool (100 Da away): neither direct nor shifted matches.
        // (An earlier revision of this test used prec 251 for `far` and
        // expected modified==0 — wrong: 251 is 50 Da away, i.e. INSIDE the
        // analog pool, and shifting it by (201-251)=-50 aligns it exactly,
        // so modified==1.0 is the CORRECT analog signal, not a false hit.
        // The runner caught the bad expectation; this is the corrected one.)
        let q = prepare(&[100.0, 200.0], &[1.0, 1.0], 201.0, 0.05, 0.01, None, None, None);
        let far = prepare(&[150.0, 250.0], &[1.0, 1.0], 301.0, 0.05, 0.01, None, None, None);
        assert_eq!(modified_row(&q, &far, TOL), 0.0);
        assert_eq!(cosine_row(&q, &far, TOL), 0.0);
        // in-pool shifted matches DO hit — that is the analog signal itself.
        let near = prepare(&[150.0, 250.0], &[1.0, 1.0], 251.0, 0.05, 0.01, None, None, None);
        assert_eq!(modified_row(&q, &near, TOL), 1.0);
        assert_eq!(cosine_row(&q, &near, TOL), 0.0);
    }

    #[test]
    fn molecule_rrf_single_equals_rank_and_fuses() {
        // S=1: RRF over one spectrum is monotonic in rank -> same order as
        // order_desc on the raw scores (NaN last in both).
        let keys = vec!["a".to_string(), "b".to_string(), "c".to_string()];
        let mut cols = HashMap::new();
        cols.insert("lib".to_string(), vec![0.9, 0.5, 0.0]);
        cols.insert("analog".to_string(), vec![0.2, 0.8, 0.1]);
        cols.insert("frag".to_string(), vec![0.3, 0.3, 0.9]);
        cols.insert("bin".to_string(), vec![0.0, 0.0, 0.0]);
        cols.insert("binw".to_string(), vec![0.0, 0.0, 0.0]);
        cols.insert("stein".to_string(), vec![0.0, 0.0, 0.0]);
        cols.insert("mass".to_string(), vec![1.0, 0.5, 0.0]);
        cols.insert("libce".to_string(), vec![0.9, 0.5, 0.0]);
        cols.insert("ent".to_string(), vec![0.9, 0.5, 0.0]);
        cols.insert("gate".to_string(), vec![1.0, 1.0, 1.0]);
        let fused = fuse_molecule_rrf(&[cols], &keys, false);
        // lib single: a(0.9) b(0.5) c(0.0) -> a,b,c.
        assert_eq!(fused["lib"], vec!["a".to_string(), "b".to_string(), "c".to_string()]);
        // S=2 agreeing spectra keep the winner: both rank a first.
        let mut c2 = HashMap::new();
        for v in VARIANTS {
            c2.insert(v.to_string(), vec![0.9, 0.1, 0.0]);
        }
        let mut c3 = HashMap::new();
        for v in VARIANTS {
            c3.insert(v.to_string(), vec![0.8, 0.2, 0.0]);
        }
        let fused2 = fuse_molecule_rrf(&[c2, c3], &keys, false);
        assert_eq!(fused2["lib"][0], "a");
        // fp quarantined: empty, never fused.
        assert!(fused["fp"].is_empty());
        assert!(fused2["fp"].is_empty());
        // All-NaN stays empty-order (NaN last, stable).
        let mut cn = HashMap::new();
        for v in VARIANTS {
            cn.insert(v.to_string(), vec![f64::NAN; 3]);
        }
        let fusedn = fuse_molecule_rrf(&[cn], &keys, false);
        assert_eq!(fusedn["lib"].len(), 3);
    }

    #[test]
    fn nrrf_sharp_neural_concentrates_staged_truth() {
        // E64 port proof: staged truth with a good-but-not-perfect profile
        // (baseline rank 3, fp rank 1) surfaces to nrrf rank 1, while the
        // diffuse RRF-60 over the same members leaves it at rank 3.
        let keys = vec![
            "a".to_string(),
            "b".to_string(),
            "c".to_string(),
            "d".to_string(),
            "e".to_string(),
        ];
        let mut cols = HashMap::new();
        cols.insert("cleav".to_string(), vec![0.9, 0.8, 0.5, 0.2, 0.1]);
        cols.insert("analog".to_string(), vec![0.8, 0.9, 0.5, 0.1, 0.2]);
        cols.insert("mass".to_string(), vec![1.0, 1.0, 0.9, 0.0, 0.0]);
        cols.insert("gate".to_string(), vec![1.0, 1.0, 1.0, 1.0, 1.0]);
        cols.insert("entw".to_string(), vec![0.6, 0.7, 0.5, 0.2, 0.1]);
        cols.insert("stein".to_string(), vec![0.7, 0.6, 0.5, 0.1, 0.2]);
        cols.insert("hung".to_string(), vec![0.10, 0.10, 0.75, 0.20, 0.30]); // V1: P4 member, mirror scratch/gen/nrrfhung-mirror.json
        cols.insert("fp".to_string(), vec![0.1, 0.2, 0.95, 0.0, 0.05]);
        let n = keys.len();
        let sc = nrrf_scores(&cols, n, true, &EngineParams::neutral(0.0, 0.0));
        let ord = order_desc(&sc);
        assert_eq!(keys[ord[0]], "c");
        // diffuse legacy baseline over the same members ranks c third.
        let mut base = vec![0.0; n];
        for &(m, w) in NRRF_MEMBERS.iter() {
            let r = rank_min_desc(cols.get(m).unwrap());
            for i in 0..n {
                base[i] += w / (RRF_BASE + r[i]);
            }
        }
        let bord = order_desc(&base);
        let rb = bord.iter().position(|&i| keys[i] == "c").unwrap();
        assert_eq!(rb, 2);
        assert_eq!(ord.iter().position(|&i| keys[i] == "c").unwrap(), 0);
    }

    #[test]
    fn nrrf_fp_dead_is_sharp_baseline() {
        // No weights (or all-zero fp col): nrrf == sharp 1/(3+rb) baseline.
        let keys = vec!["a".to_string(), "b".to_string(), "c".to_string()];
        let mut cols = HashMap::new();
        cols.insert("cleav".to_string(), vec![0.9, 0.5, 0.1]);
        cols.insert("analog".to_string(), vec![0.2, 0.8, 0.1]);
        cols.insert("mass".to_string(), vec![1.0, 0.5, 0.0]);
        cols.insert("gate".to_string(), vec![1.0, 1.0, 1.0]);
        cols.insert("entw".to_string(), vec![0.6, 0.4, 0.2]);
        cols.insert("stein".to_string(), vec![0.7, 0.3, 0.1]);
        cols.insert("hung".to_string(), vec![0.5, 0.9, 0.1]); // V1: member present, self-consistent loop
        cols.insert("fp".to_string(), vec![0.0, 0.0, 0.0]);
        let n = keys.len();
        let sc = nrrf_scores(&cols, n, false, &EngineParams::neutral(0.0, 0.0));
        // expected baseline ranks from the same members + weights.
        let mut base = vec![0.0; n];
        for &(m, w) in NRRF_MEMBERS.iter() {
            let r = rank_min_desc(cols.get(m).unwrap());
            for i in 0..n {
                base[i] += w / (RRF_BASE + r[i]);
            }
        }
        let rb = rank_min_desc(&base);
        for i in 0..n {
            assert!((sc[i] - 1.0 / (RRF_SHARP + rb[i])).abs() < 1e-12);
        }
        // quarantined-zeros WITH the live flag degrade identically.
        let sc2 = nrrf_scores(&cols, n, true, &EngineParams::neutral(0.0, 0.0));
        for i in 0..n {
            assert!((sc[i] - sc2[i]).abs() < 1e-12);
        }
    }

    #[test]
    fn selmax_mirror_and_nan_skip() {
        // Mirror-traced in worker (scratch/gen/selmax-mirror.json): partial
        // channels contribute where present, all-NaN channels are skipped.
        let cleav = vec![0.9, 0.1, 0.05, 0.2];
        let partial = vec![0.5, f64::NAN, 0.1, 0.3];
        let dead = vec![f64::NAN; 4];
        let nrrf = vec![0.3, 0.4, 0.05, 0.9];
        let s = selmax_scores(&[&cleav, &partial, &dead, &nrrf], 4);
        let exp = [1.481, -0.035, -0.662, 1.366];
        for i in 0..4 {
            assert!((s[i] - exp[i]).abs() < 1e-3, "selmax[{}]={} vs {}", i, s[i], exp[i]);
        }
        let mut ord: Vec<usize> = (0..4).collect();
        ord.sort_by(|&a, &b| s[b].partial_cmp(&s[a]).unwrap());
        assert_eq!(ord, vec![0, 3, 1, 2]);
        // all-missing candidate stays NaN (ranked as missing downstream)
        let allnan = selmax_scores(&[&dead, &dead], 4);
        assert!(allnan.iter().all(|x| x.is_nan()));
    }

    #[test]
    fn selrank_best_member_surfaces() {
        // Mirror-traced (scratch/gen/selrank-mirror.json): every candidate is
        // some member's top pick, so all score -1.0 (best rank 1); the
        // all-missing candidate stays NaN (ranked as missing downstream).
        let cleav = vec![0.9, 0.1, 0.5, f64::NAN];
        let lgbm = vec![0.2, 0.9, 0.5, f64::NAN];
        let nrrf = vec![0.3, 0.4, 0.5, f64::NAN];
        let s = selrank_scores(&[&cleav, &lgbm, &nrrf], 4);
        assert_eq!(s.len(), 4);
        for i in 0..3 {
            assert!((s[i] - -1.0).abs() < 1e-12, "cand{} scores -1, got {}", i, s[i]);
        }
        assert!(s[3].is_nan(), "all-missing stays NaN, got {}", s[3]);
    }

    #[test]
    fn variants_include_nrrf() {
        assert_eq!(VARIANTS.len(), 38);
        assert!(VARIANTS.contains(&"jhung"));
        assert!(VARIANTS.contains(&"np"));
        assert!(VARIANTS.contains(&"hungce"));
        assert!(VARIANTS.contains(&"tbm"));
        assert!(VARIANTS.contains(&"nrrf"));
        assert!(VARIANTS.contains(&"ibn"));
        assert!(VARIANTS.contains(&"tree"));
        assert!(VARIANTS.contains(&"selmax"));
        assert!(VARIANTS.contains(&"selrank"));
        assert!(VARIANTS.contains(&"hung"));
        assert!(VARIANTS.contains(&"motif"));
        assert!(VARIANTS.contains(&"ibncos"));
        assert!(VARIANTS.contains(&"ibnent"));
        assert!(VARIANTS.contains(&"lgbmr"));
    }

    #[test]
    fn motif_channel_pinned_properties() {
        // mirror scratch/gen/motifchan-mirror.json (P5a pins, worker-verified).
        let d = motif_channel(&[91.05, 150.0], &[1.0, 1.0], 109.05, "");
        assert!((d - 1.0).abs() < 1e-9, "diag-self got={} exp=1.0", d);
        let g = motif_channel(&[91.05, 150.0, 131.99], &[1.0, 1.0, 2.0], 109.05, "");
        assert!((g - 0.025000000000000022).abs() < 1e-9, "gap-partial got={} exp=0.025", g);
        assert_eq!(motif_channel(&[], &[], 300.0, "CCO"), 0.0);
        assert_eq!(motif_channel(&[100.0, 200.0], &[1.0, 1.0], 300.0, "CCO"), 0.0);
        assert_eq!(motif_channel(&[77.04], &[1.0], 0.0, ""), 0.0);
    }

    #[test]
    fn ibn_channels_self_and_shift() {
        // ibnmarzuk port: self-match is 1.0 on every ibn channel; the
        // precursor-shifted pair still matches (direct-vs-shift min).
        // failure messages carry first-diff values, never bare asserts.
        let mz = vec![70.0, 100.0, 150.0];
        let w = vec![0.2, 1.0, 0.5];
        let c = ibn_modified_cosine(&mz, &w, &mz, &w, 200.0, 200.0, 0.02);
        assert!((c - 1.0).abs() < 1e-9, "ibncos self got={} exp=1.0", c);
        let e = ibn_entropy_similarity(&mz, &w, &mz, &w, 0.02);
        assert!((e - 1.0).abs() < 1e-9, "ibnent self got={} exp=1.0", e);
        let f = ibn_fused_score(&mz, &w, &mz, &w, 200.0, 200.0, 0.02);
        assert!((f - 1.0).abs() < 1e-9, "ibn fused self got={} exp=1.0", f);
        let mz_b: Vec<f64> = mz.iter().map(|x| x + 17.0).collect();
        let cs = ibn_modified_cosine(&mz, &w, &mz_b, &w, 200.0, 217.0, 0.05);
        assert!(cs > 0.9, "ibncos shifted got={} exp>0.9", cs);
        assert_eq!(ibn_modified_cosine(&[], &[], &mz, &w, 200.0, 200.0, 0.02), 0.0);
        assert_eq!(ibn_entropy_similarity(&mz, &w, &[], &[], 0.02), 0.0);
    }

    #[test]
    fn new_channels_helpers() {
        // cleavage on ethanol non-empty; fp deterministic; entropy sane; lgbm monotone.
        let mz = vec![100.0, 150.0];
        let w = vec![1.0, 1.0];
        assert!(cleavage_score(&mz, &w, "CCO") >= 0.0);
        assert_eq!(cleavage_score(&mz, &w, ""), 0.0);
        let cf = Some(chem::morgan_bits_2048("CCO"));
        assert!(fp_score(&mz, 200.0, Some(199.0), cf.as_ref()) >= 0.0);
        assert_eq!(fp_score(&[], 200.0, None, cf.as_ref()), 0.0);
        let (s, e) = query_entropy_info(&[1.0, 1.0]);
        assert!(s > 0.0 && e > 0.25 && e <= 1.0);
        // router sparse vs busy both return full order
        let mass = vec![1.0, 0.5, 0.0];
        let gate = vec![0.0, 1.0, 0.5];
        let hung = vec![0.2, 0.7, 0.9];
        let ord_s = entropy_router_order(&mass, &gate, &mass, &hung, &gate, &gate, 0.3);
        let ord_b = entropy_router_order(&mass, &gate, &mass, &hung, &gate, &gate, 0.9);
        assert_eq!(ord_s, vec![0, 1, 2]); // mirror scratch/gen/routerhung-mirror.json
        assert_eq!(ord_b, vec![1, 2, 0]);
    }

    #[test]
    fn fp_bins_match_train_features() {
        // bin_feats == train_fp.rs featurize: max cleaned-w per 1Da bin.
        // (clean stores sqrt; both sides apply exactly one sqrt.)
        let x = bin_feats(&[100.0, 100.4, 2000.0], &[1.0, 0.25, 1.0], 1000.0, Some(40.0), 17, 8, F_V2);
        assert_eq!(x.len(), FP_INDIM);
        assert!((x[100] - 1.0).abs() < 1e-6); // max w at mz 100
        assert!(x[0] == 0.0);
        assert!(x[FP_NBIN - 1] == 0.0); // mz 2000 out of range
        assert!((x[FP_NBIN] - 0.5).abs() < 1e-9); // 1000/2000
        assert!((x[FP_NBIN + 1] - 0.4).abs() < 1e-6); // 40/100
        assert!((x[FP_NBIN + 2] - 1.0).abs() < 1e-6); // ce known
        assert!((x[FP_NBIN + 3] - 0.0).abs() < 1e-6); // single-spectrum spread
        assert!((x[FP_NBIN + 4] - 0.08).abs() < 1e-6); // wmean defect
        assert!((x[FP_NBIN + 5] - 0.5).abs() < 1e-6); // 1 of 2 peaks collided
        let u = bin_feats(&[100.0], &[1.0], 500.0, None, 17, 8, F_V2);
        assert!((u[FP_NBIN + 1] + 1.0).abs() < 1e-6); // unknown CE sentinel
        assert!((u[FP_NBIN + 2] - 0.0).abs() < 1e-6);
    }

    #[test]
    fn fp_forward_toy_and_loader_rejects_garbage() {
        // toy: in=FP_INDIM, hid=1, out=2048: h=relu(x0), y=sigmoid(+-h).
        let mut w1 = vec![0f32; FP_INDIM];
        w1[0] = 1.0;
        let mut w2 = vec![0f32; 2048];
        w2[0] = 1.0;
        w2[1] = -1.0;
        let m = FpModel { hid: 1, mask: F_V2, keep: (0..2048u32).collect(), w1, b1: vec![0.0], w2, b2: vec![0f32; 2048] };
        let mut x = vec![0f32; FP_INDIM];
        x[0] = 2.0;
        let out = fp_forward(&m, &x);
        // h=relu(2)=2; y0=sigmoid(2)>0.5 -> bit0 set; y1=sigmoid(-2)<0.5 clear.
        assert_eq!(out[0] & 1, 1);
        assert_eq!((out[0] >> 1) & 1, 0);
        assert!(out[1..].iter().all(|&w| w == 0));
        // loader rejects missing files and bad magic.
        assert!(load_fp_model("/nonexistent/fp_mlp.bin").is_none());
    }

    #[test]
    fn fp_pruned_model_roundtrip_loads_and_forwards() {
        // v3 pruned layout (train writes out=keep.len(), w2 [hid*O], b2 [O]):
        // hid=2, keep=[0,7,2047], h=relu(0)=0 so y=sigmoid(b2).
        let hid = 2usize;
        let keep = vec![0u32, 7, 2047];
        let o = keep.len();
        let mut buf: Vec<u8> = Vec::new();
        for v in [0x314D5046u32, FP_INDIM as u32, hid as u32, o as u32, F_V2] {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        buf.extend_from_slice(&(o as u32).to_le_bytes());
        for &k in keep.iter() {
            buf.extend_from_slice(&k.to_le_bytes());
        }
        let w1 = vec![0f32; FP_INDIM * hid];
        let b1 = vec![0f32; hid];
        let w2 = vec![0f32; hid * o];
        let b2 = vec![10f32, -10.0, 10.0];
        for v in w1.iter().chain(b1.iter()).chain(w2.iter()).chain(b2.iter()) {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        assert_eq!(buf.len(), 24 + o * 4 + (FP_INDIM * hid + hid + hid * o + o) * 4);
        let p = std::env::temp_dir().join("fp_pruned_roundtrip.bin");
        std::fs::write(&p, &buf).unwrap();
        let m = load_fp_model(p.to_str().unwrap());
        std::fs::remove_file(&p).ok();
        let m = m.expect("pruned v3 model must load");
        assert_eq!(m.keep, keep);
        assert_eq!(m.w2.len(), hid * o);
        assert_eq!(m.b2.len(), o);
        let out = fp_forward(&m, &vec![0f32; FP_INDIM]);
        // sigmoid(+10)>0.5 -> bits 0,2 set; sigmoid(-10)<0.5 -> bit 1 clear.
        assert_eq!(out[0] & 0b111, 0b101, "got {:b}", out[0]);
        assert!(out[1..].iter().all(|&w| w == 0));
        // truncated tail must not load (bounds-checked, no panic).
        let mut bad = buf.clone();
        bad.truncate(bad.len() - 8);
        let pb = std::env::temp_dir().join("fp_pruned_trunc.bin");
        std::fs::write(&pb, &bad).unwrap();
        assert!(load_fp_model(pb.to_str().unwrap()).is_none());
        std::fs::remove_file(&pb).ok();
    }

    #[test]
    fn sys_flags_helpers() {
        // SYS-1 reliability: unique values ~0.75, tied ~0.25, all-NaN 0.
        assert!((member_reliability(&[3.0, 1.0, 2.0, 0.5]) - 0.75).abs() < 1e-9);
        assert!((member_reliability(&[1.0, 1.0, 1.0, 2.0]) - 0.25).abs() < 1e-9);
        assert_eq!(member_reliability(&[f64::NAN, f64::NAN]), 0.0);
        // selmax_w with ones == legacy selmax_scores exactly.
        let a = vec![0.9, 0.1, 0.5, f64::NAN];
        let b = vec![0.2, 0.9, 0.5, f64::NAN];
        let s0 = selmax_scores(&[&a, &b], 4);
        let s1 = selmax_scores_w(&[&a, &b], &[1.0, 1.0], 4);
        for i in 0..4 {
            assert!((s0[i] - s1[i]).abs() < 1e-12 || (s0[i].is_nan() && s1[i].is_nan()));
        }
        // Zero weight excludes: max comes only from b (b max at idx1).
        let s2 = selmax_scores_w(&[&a, &b], &[0.0, 1.0], 4);
        assert!(s2[0].is_nan() || s2[0] < s2[1]);
        // SYS-2 RAIM: two agree, outlier drops (idx 2).
        let m1 = vec![0.9, 0.1, 0.05, 0.04, 0.03, 0.02, 0.01, 0.0];
        let m2 = vec![0.85, 0.15, 0.06, 0.045, 0.035, 0.025, 0.015, 0.005];
        let mo = vec![0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.8, 0.9];
        assert_eq!(raim_drop_idx(&[&m1, &m2, &mo], 8), Some(2));
        // No mutual pair -> no exclusion (distinct values, tie-free).
        let d1 = vec![0.9, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07];
        let d2 = vec![0.01, 0.9, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07];
        let d3 = vec![0.01, 0.02, 0.9, 0.03, 0.04, 0.05, 0.06, 0.07];
        assert_eq!(raim_drop_idx(&[&d1, &d2, &d3], 8), None);
        // SYS-3 corroborate with k=2: only idx2 is top-2 in both.
        let mut s3 = vec![1.0, 2.0, 3.0, f64::NAN];
        let ra = rank_min_desc(&a);
        let rb = rank_min_desc(&b);
        corroborate(&mut s3, &[ra, rb], 2, 2);
        assert!(s3[0].is_nan() && s3[1].is_nan() && !s3[2].is_nan() && s3[3].is_nan());
        // SYS-4 router branches.
        let fw0 = EngineParams::neutral(0.0, 0.0);
        let mut fwx = EngineParams::neutral(0.0, 0.0);
        fwx.xover = 1.0;
        let (lib, bin, binw) = (vec![0.99], vec![0.0], vec![0.0]);
        let hung_lo = vec![0.1];
        let hung_hi = vec![0.9];
        assert!(router_overlap(&lib, &bin, &binw, &hung_lo, &fw0));
        assert!(!router_overlap(&lib, &bin, &binw, &hung_lo, &fwx));
        assert!(router_overlap(&lib, &bin, &binw, &hung_hi, &fwx));
        // SYS-5 CFAR: strong outlier kept, clamps respected.
        let sc: Vec<f64> = vec![9.0, 8.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
        let k = cfar_keep(&sc, 2, 500);
        assert!(k >= 2 && k <= 8);
        assert_eq!(cfar_keep(&[], 2, 500), 0);
    }

    #[test]
    fn feature_store_kernels() {
        // union funnel: Top-2 lib {a,b} U Top-2 fp {b,c} -> [a,b,c].
        let keys = vec!["a".to_string(), "b".to_string(), "c".to_string(), "d".to_string()];
        let lib = vec![0.9, 0.5, 0.1, f64::NAN];
        let fp = vec![0.1, 0.8, 0.7, 0.6];
        let u = union_funnel(&keys, &lib, &fp, 2, 2);
        assert_eq!(u, vec!["a".to_string(), "b".to_string(), "c".to_string()]);
        // smax: s - max, NaN stays NaN (NaN != NaN, so compare element-wise).
        let sm = smax_normalize(&[1.0, 0.5, f64::NAN]);
        assert_eq!(sm.len(), 3);
        assert_eq!(sm[0], 0.0);
        assert_eq!(sm[1], -0.5);
        assert!(sm[2].is_nan());
        // distinct tau: dup keys must not inflate (scores a:0.9/a:0.8 dup, b:0.5).
        let sc = vec![0.9, 0.8, 0.5];
        let k14 = vec!["A".to_string(), "A".to_string(), "B".to_string()];
        assert_eq!(key14_tau_distinct(&sc, &k14, 1), Some(0.9));
        assert_eq!(key14_tau_distinct(&sc, &k14, 2), Some(0.5));
        assert_eq!(key14_tau_distinct(&sc, &k14, 3), None);
        // max-over-tautomers: A keeps 0.9 with rep a.
        let m = key14_max_map(&["a".to_string(), "a2".to_string()], &[0.9, 0.8], &["A".to_string(), "A".to_string()]);
        assert_eq!(m["A"].0, 0.9);
        // wand: fail-open on NaN, exact core otherwise.
        assert!(wand_keep(0.5, 0.3, 0.7));
        assert!(!wand_keep(0.5, 0.1, 0.7));
        assert!(wand_keep(f64::NAN, 0.1, 0.7));
        // apex: hit locks rank-1, miss leaves fuzzy.
        let lib_r = vec!["a".to_string(), "b".to_string()];
        let fuzzy = vec!["b".to_string(), "a".to_string()];
        assert_eq!(apex_rank1_lock(&lib_r, &fuzzy, &[0.95, 0.1], 0.9)[0], "a");
        assert_eq!(apex_rank1_lock(&lib_r, &fuzzy, &[0.5, 0.1], 0.9), fuzzy);
        // bernoulli: bit=1 with big logit beats bit=0; empty is 0.
        let b1 = bernoulli_logodds(&[1], &[10.0, -10.0]);
        let b0 = bernoulli_logodds(&[0], &[10.0, -10.0]);
        assert!(b1 > b0);
        assert_eq!(bernoulli_logodds(&[], &[]), 0.0);
        // molecule max: max across spectra, S=1 equals rank.
        let keys3 = vec!["a".to_string(), "b".to_string(), "c".to_string()];
        let mut c1 = HashMap::new();
        for v in VARIANTS { c1.insert(v.to_string(), vec![0.9, 0.1, 0.0]); }
        let mut c2 = HashMap::new();
        for v in VARIANTS { c2.insert(v.to_string(), vec![0.1, 0.9, 0.0]); }
        let fm = fuse_molecule_max(&[c1, c2], &keys3, false);
        assert_eq!(fm["lib"].len(), 3);
        // max keeps both winners visible: a and b both score 0.9 somewhere.
        assert!(fm["lib"].contains(&"a".to_string()));
        assert!(fm["lib"].contains(&"b".to_string()));
    }
}
