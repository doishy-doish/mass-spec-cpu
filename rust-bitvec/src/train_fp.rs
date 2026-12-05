//! train_fp.rs — Rust Phase-1 trainer (spectrum->Morgan MLP).
//!
//! v3 (ablation + next-rung round, M1694): all arms flag-gated in ONE binary
//! (no new workflow inputs — flags ride `inputs.suffix`, M243 pattern).
//! Feature layout (must match `bin_feats` in main.rs EXACTLY, single-defined
//! in `fp_feats.rs`): bins 0..1535 max sqrt-clipped intensity, [1536] prec,
//! [1537..1539] CE med/known/spread, [1540..1541] defect/collide,
//! [1542..1558] adduct one-hot (TOP16+other), [1559..1560] inst fam/known.
//! INDIM=1561. The .bin header carries the feature mask + prune table, so any
//! weights file is self-describing.
//!
//! Arms (each its own train run, same SHA):
//!   --control       v2-exact (mask CE|DEFECT; validates the refactor)
//!   --no-weights    P-Out2 ablation (all weights 1)
//!   --no-ce         P-In1 ablation (CE slots zeroed)
//!   --no-defect     P-In3 ablation (defect/collide zeroed)
//!   --adduct        P-In2: key-majority adduct one-hot
//!   --prune-freq=T  P-Out1: keep bits with train freq >= T (+engine keep table)
//!   --formula-aux   P-Out3: aux element-count head (train-only regularizer)
//!   --inst          P-In4: key-majority instrument family (pre-reg: KILL, flat)
//!   --bce           SYS-BCE: BCE-with-logits output grad (default MSE-on-logits)
//! Labels: in-process `chem::morgan_bits_2048`.
//!
//! Model: INDIM(1561) -> HID(256, relu) -> OUT (linear, per-bit weighted MSE;
//! OUT=2048 or pruned count). Acceptance: holdout mean Tanimoto(pred>0.5,
//! true) minus shuffled baseline > 0.05.
//!
//! Optimizer: Adam (lr 1e-3, b1 .9, b2 .999, eps 1e-8), 3 passes, batch 256.
//! sklearn's effective minibatch is 200 (`batch_size='auto'`); 256 is the
//! same regime with power-of-two alignment. Data-parallel over batch rows
//! via `std::thread::scope`; no third-party ML crates.
//!
//! Born-Again/WISD hook (dormant default-0, legacy-identical):
//!   --teacher-mix 0.5 --teacher-weights data/fp_mlp.bin
//! mixes hard 0/1 targets with teacher sigmoid probs. Off unless asked.
//!
//! Usage:
//!   binvec train-fp --train data/train.parquet --out data/fp_mlp.bin \
//!       --metrics results/train-fp.json [--holdout 5000] [--passes 3]
//!       [--seed 0] [--hid 256] [--batch 256] [--lr 0.001] [--jobs 4]
//!
//! Memory: streams row groups; peak is one Arrow batch plus the final flat
//! feature table (~6KB/key) and packed labels (256B/key) — never the
//! whole-table pylist that killed two runners. `[hb]` heartbeats to stderr.

use std::collections::HashMap;
use std::fs::File;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use arrow_array::{Array, Float32Array, Float64Array, Int32Array, Int64Array, LargeListArray, LargeStringArray, ListArray, StringArray};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

use crate::fp_feats::{
    adduct_slot, aux_index, ce_tail, defect_collide, inst_fam_id, inst_feat,
    F_ADDUCT, F_CE, F_DEFECT, F_INST, F_V2, FEAT_ADDUCT, FEAT_CE_KNOWN,
    FEAT_CE_MED, FEAT_CE_SPREAD, FEAT_COLLIDE, FEAT_DEFECT, FEAT_INST_FAM,
    FEAT_INST_KNOWN, FEAT_PREC, FORMULA_AUX_N, FP_INDIM, FP_NBIN, N_ADDUCT,
};
pub const FP_OUT: usize = 2048;
pub const FP_NWORDS: usize = 32;
const MAGIC: u32 = 0x314D5046;

// ---------- tiny utils ----------

fn rss_mb() -> String {
    if let Ok(s) = std::fs::read_to_string("/proc/self/status") {
        for line in s.lines() {
            if line.starts_with("VmRSS:") {
                let kb: f64 = line.split_whitespace().nth(1).and_then(|v| v.parse().ok()).unwrap_or(-1.0);
                if kb >= 0.0 {
                    return format!("{:8.0}MB", kb / 1024.0);
                }
            }
        }
    }
    "      ?MB".to_string()
}

fn hb(t0: &std::time::Instant, phase: &str, extra: &str) {
    let el = t0.elapsed().as_secs_f64();
    if extra.is_empty() {
        eprintln!("[hb] t={:8.1}s rss={} :: {}", el, rss_mb(), phase);
    } else {
        eprintln!("[hb] t={:8.1}s rss={} :: {} {}", el, rss_mb(), phase, extra);
    }
}

/// splitmix64 — deterministic stream, no rand crate.
struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9E3779B97F4A7C15))
    }
    fn next_u64(&mut self) -> u64 {
        let mut z = self.0.wrapping_add(0x9E3779B97F4A7C15);
        self.0 = z;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }
    fn next_f64(&mut self) -> f64 {
        // 53-bit uniform
        ((self.next_u64() >> 11) as f64) * (1.0 / 9007199254740992.0)
    }
    fn randn(&mut self) -> f64 {
        // Box-Muller
        let mut u1 = self.next_f64();
        let u2 = self.next_f64();
        if u1 < 1e-300 {
            u1 = 1e-300;
        }
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
}

fn median_sorted(mut v: Vec<f32>) -> f32 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        (v[n / 2 - 1] + v[n / 2]) * 0.5
    }
}

// ---------- Arrow cell readers (same contracts as slimbuild) ----------

fn str_at(col: &dyn Array, row: usize, name: &str) -> String {
    if let Some(a) = col.as_any().downcast_ref::<StringArray>() {
        if a.is_null(row) {
            panic!("train-fp: null {} at row {}", name, row);
        }
        return a.value(row).to_string();
    }
    if let Some(a) = col.as_any().downcast_ref::<LargeStringArray>() {
        if a.is_null(row) {
            panic!("train-fp: null {} at row {}", name, row);
        }
        return a.value(row).to_string();
    }
    panic!("train-fp: {} column must be utf8, got {}", name, col.data_type());
}

/// Optional string cell (adduct/instrument columns): null or non-utf8 -> None.
/// Mirrors run.py's str() coercion loosely — unparseable degrades to unknown.
fn str_opt_at(col: &dyn Array, row: usize) -> Option<String> {
    if let Some(a) = col.as_any().downcast_ref::<StringArray>() {
        if a.is_null(row) {
            return None;
        }
        return Some(a.value(row).to_string());
    }
    if let Some(a) = col.as_any().downcast_ref::<LargeStringArray>() {
        if a.is_null(row) {
            return None;
        }
        return Some(a.value(row).to_string());
    }
    None
}

fn list_f64(col: &dyn Array, row: usize) -> Vec<f64> {
    fn f64_from(values: &dyn Array, lo: usize, hi: usize) -> Option<Vec<f64>> {
        if let Some(a) = values.as_any().downcast_ref::<Float64Array>() {
            Some((lo..hi).map(|i| if a.is_null(i) { f64::NAN } else { a.value(i) }).collect())
        } else if let Some(a) = values.as_any().downcast_ref::<Float32Array>() {
            Some((lo..hi).map(|i| if a.is_null(i) { f64::NAN } else { a.value(i) as f64 }).collect())
        } else if let Some(a) = values.as_any().downcast_ref::<Int64Array>() {
            Some((lo..hi).map(|i| if a.is_null(i) { f64::NAN } else { a.value(i) as f64 }).collect())
        } else if let Some(a) = values.as_any().downcast_ref::<Int32Array>() {
            Some((lo..hi).map(|i| if a.is_null(i) { f64::NAN } else { a.value(i) as f64 }).collect())
        } else {
            None
        }
    }
    if let Some(list) = col.as_any().downcast_ref::<ListArray>() {
        if list.is_null(row) {
            return Vec::new();
        }
        let lo = list.value_offsets()[row] as usize;
        let hi = list.value_offsets()[row + 1] as usize;
        f64_from(list.values().as_ref(), lo, hi)
            .unwrap_or_else(|| panic!("train-fp: ms2 list items must be float/int, got {}", list.values().data_type()))
    } else if let Some(list) = col.as_any().downcast_ref::<LargeListArray>() {
        if list.is_null(row) {
            return Vec::new();
        }
        let lo = list.value_offsets()[row] as usize;
        let hi = list.value_offsets()[row + 1] as usize;
        f64_from(list.values().as_ref(), lo, hi)
            .unwrap_or_else(|| panic!("train-fp: ms2 large-list items must be float/int, got {}", list.values().data_type()))
    } else {
        panic!("train-fp: ms2 column must be List/LargeList, got {}", col.data_type());
    }
}

fn prec_at(col: &dyn Array, row: usize) -> Option<f64> {
    if let Some(a) = col.as_any().downcast_ref::<Float64Array>() {
        if a.is_null(row) {
            return None;
        }
        let v = a.value(row);
        return if v.is_finite() { Some(v) } else { None };
    }
    if let Some(a) = col.as_any().downcast_ref::<Float32Array>() {
        if a.is_null(row) {
            return None;
        }
        let v = a.value(row) as f64;
        return if v.is_finite() { Some(v) } else { None };
    }
    if let Some(a) = col.as_any().downcast_ref::<Int64Array>() {
        if a.is_null(row) {
            return None;
        }
        return Some(a.value(row) as f64);
    }
    if let Some(a) = col.as_any().downcast_ref::<Int32Array>() {
        if a.is_null(row) {
            return None;
        }
        return Some(a.value(row) as f64);
    }
    panic!("train-fp: precursor_mz must be float, got {}", col.data_type());
}

/// CE values for one row: `collision_energy_ev` may be a list (merged ramps
/// like [20,40,60]), a scalar, or null; items may be numeric or numeric
/// strings (mirrors run.py `_ce_single` coercion, but keeps ALL finite
/// values — spread across the key is itself a feature).
fn ce_vals_at(col: &dyn Array, row: usize) -> Vec<f64> {
    fn push_num(out: &mut Vec<f64>, a: &dyn Array, i: usize) {
        if a.is_null(i) {
            return;
        }
        if let Some(x) = a.as_any().downcast_ref::<Float64Array>() {
            let v = x.value(i);
            if v.is_finite() {
                out.push(v);
            }
        } else if let Some(x) = a.as_any().downcast_ref::<Float32Array>() {
            let v = x.value(i) as f64;
            if v.is_finite() {
                out.push(v);
            }
        } else if let Some(x) = a.as_any().downcast_ref::<Int64Array>() {
            out.push(x.value(i) as f64);
        } else if let Some(x) = a.as_any().downcast_ref::<Int32Array>() {
            out.push(x.value(i) as f64);
        } else if let Some(x) = a.as_any().downcast_ref::<StringArray>() {
            if let Ok(v) = x.value(i).trim().parse::<f64>() {
                if v.is_finite() {
                    out.push(v);
                }
            }
        } else if let Some(x) = a.as_any().downcast_ref::<LargeStringArray>() {
            if let Ok(v) = x.value(i).trim().parse::<f64>() {
                if v.is_finite() {
                    out.push(v);
                }
            }
        }
    }
    let mut out = Vec::new();
    if let Some(list) = col.as_any().downcast_ref::<ListArray>() {
        if list.is_null(row) {
            return out;
        }
        let lo = list.value_offsets()[row] as usize;
        let hi = list.value_offsets()[row + 1] as usize;
        let vals = list.values().as_ref();
        for i in lo..hi {
            push_num(&mut out, vals, i);
        }
    } else if let Some(list) = col.as_any().downcast_ref::<LargeListArray>() {
        if list.is_null(row) {
            return out;
        }
        let lo = list.value_offsets()[row] as usize;
        let hi = list.value_offsets()[row + 1] as usize;
        let vals = list.values().as_ref();
        for i in lo..hi {
            push_num(&mut out, vals, i);
        }
    } else {
        // scalar column: one value or none.
        push_num(&mut out, col, row);
    }
    out
}

/// Per-bit positive-class loss weight from the TRAIN split only (P-Out2:
/// gradient-starvation fix — 59% of bits fire <1%). Damped inverse frequency,
/// capped; negatives keep weight 1. Neutral at 50/50; unseen or constant
/// bits fall back to 1 (nothing to learn / nothing to fix).
fn pos_weight(pos: usize, n: usize) -> f32 {
    if pos == 0 || pos >= n || n == 0 {
        return 1.0;
    }
    let w = ((n - pos) as f64 / pos as f64).sqrt();
    w.min(8.0) as f32
}

/// SYS-BCE output grad: weighted BCE-with-logits vs legacy weighted
/// MSE-on-logits. Same pos-weight convention (rare positives upweighted);
/// BCE aligns with the sigmoid serve + set-overlap eval (M1708 skew).
fn out_grad(z: f32, y: f32, w: f32, inv: f32, bce: bool) -> f32 {
    if bce {
        w * (sigmoid(z) - y) * inv
    } else {
        2.0 * w * (z - y) * inv
    }
}

/// Tail features for one spectrum's peaks (engine single-spectrum shape;
/// train pools the same slots over the key's rows): [ce_med/100 | -1,
/// ce_known_frac, ce_spread/100, wmean_defect, collide_frac].
/// `ces` = known CE values (empty = unknown). Thin wrapper over fp_feats
/// (single definition); kept as the train-side integration pin.
fn tail_feats(ces: &[f32], known_frac: f32, mz: &[f64], w: &[f64]) -> [f32; 5] {
    let c = ce_tail(ces, known_frac);
    let (d, cc) = defect_collide(mz, w);
    [c[0], c[1], c[2], d, cc]
}

// ---------- model ----------

struct Mlp {
    hid: usize,
    w1: Vec<f32>, // [D*H] row-major in-dim
    b1: Vec<f32>, // [H]
    w2: Vec<f32>, // [H*O] row-major per hidden
    b2: Vec<f32>, // [O]
}

fn load_teacher(path: &str) -> Mlp {
    let b = std::fs::read(path).unwrap_or_else(|e| panic!("train-fp: read teacher {}: {}", path, e));
    assert!(b.len() >= 24, "train-fp: teacher file too small");
    let u = |i: usize| u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]]) as usize;
    assert!(u(0) as u32 == MAGIC && u(4) == FP_INDIM, "train-fp: teacher magic/indim mismatch (need v3 1561-dim)");
    let (hid, out) = (u(8), u(12));
    assert!(out == FP_OUT && hid > 0 && hid <= 4096, "train-fp: teacher must be full-space 2048 (pruned teachers unsupported)");
    let _mask = u32::from_le_bytes([b[16], b[17], b[18], b[19]]);
    let keep_len = u(20);
    assert!(keep_len == FP_OUT, "train-fp: teacher must carry the identity keep table");
    let f = |off: usize, n: usize| -> Vec<f32> {
        b.get(off..off + n * 4)
            .map(|s| s.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
            .expect("train-fp: teacher truncated")
    };
    let mut off = 24 + keep_len * 4;
    let w1 = f(off, FP_INDIM * hid);
    off += FP_INDIM * hid * 4;
    let b1 = f(off, hid);
    off += hid * 4;
    let w2 = f(off, hid * FP_OUT);
    off += hid * FP_OUT * 4;
    let b2 = f(off, FP_OUT);
    Mlp { hid, w1, b1, w2, b2 }
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Teacher forward returning sigmoid probs for one row (used only when mix>0).
fn teacher_probs(t: &Mlp, x: &[f32], out: &mut [f32]) {
    let h = t.hid;
    // small stack-friendly hidden on heap (hid <= 4096)
    let mut hh = vec![0f32; h];
    for j in 0..h {
        let mut s = t.b1[j];
        for i in 0..x.len().min(FP_INDIM) {
            let xi = x[i];
            if xi != 0.0 {
                s += xi * t.w1[i * h + j];
            }
        }
        hh[j] = if s > 0.0 { s } else { 0.0 };
    }
    for k in 0..FP_OUT {
        let mut s = t.b2[k];
        for j in 0..h {
            s += hh[j] * t.w2[j * FP_OUT + k];
        }
        out[k] = sigmoid(s);
    }
}

// ---------- training ----------

struct Cfg {
    train: String,
    out: String,
    metrics: String,
    holdout: usize,
    passes: usize,
    seed: u64,
    hid: usize,
    batch: usize,
    lr: f32,
    jobs: usize,
    teacher_mix: f32,
    teacher_weights: Option<String>,
    // v3 arms (all default = v2 behavior; flags ride inputs.suffix).
    no_weights: bool,  // A1: P-Out2 ablation
    no_ce: bool,       // A2: P-In1 ablation
    no_defect: bool,   // A3: P-In3 ablation
    adduct: bool,      // B1: P-In2 adduct one-hot
    inst: bool,        // B4: P-In4 instrument family
    formula_aux: bool, // B3: P-Out3 aux element-count head
    prune_freq: f32,   // B2: P-Out1 head prune (train freq threshold, 0 = off)
    bce: bool,         // SYS-BCE: BCE-with-logits output grad (default MSE-on-logits)
}

fn parse_args(args: &[String]) -> Cfg {
    // Accept `--flag value` and `--flag=value` (suffix-safe: no spaces).
    let mut flat: Vec<String> = Vec::with_capacity(args.len() * 2);
    for a in args.iter() {
        if let Some((k, v)) = a.split_once('=') {
            if k == "--prune-freq" {
                flat.push(k.to_string());
                flat.push(v.to_string());
                continue;
            }
        }
        flat.push(a.clone());
    }
    let mut train = None;
    let mut out = None;
    let mut metrics = None;
    let mut holdout = 5000usize;
    let mut passes = 3usize;
    let mut seed = 0u64;
    let mut hid = 256usize;
    let mut batch = 256usize;
    let mut lr = 1e-3f32;
    let mut jobs = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(8);
    let mut teacher_mix = 0.0f32;
    let mut teacher_weights: Option<String> = None;
    let mut no_weights = false;
    let mut no_ce = false;
    let mut no_defect = false;
    let mut adduct = false;
    let mut inst = false;
    let mut formula_aux = false;
    let mut prune_freq = 0.0f32;
    let mut bce = false;
    let mut it = flat.iter().peekable();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--train" => train = it.next().cloned(),
            "--out" => out = it.next().cloned(),
            "--metrics" => metrics = it.next().cloned(),
            "--holdout" => holdout = it.next().and_then(|v| v.parse().ok()).expect("train-fp: bad --holdout"),
            "--passes" => passes = it.next().and_then(|v| v.parse().ok()).expect("train-fp: bad --passes"),
            "--seed" => seed = it.next().and_then(|v| v.parse().ok()).expect("train-fp: bad --seed"),
            "--hid" => hid = it.next().and_then(|v| v.parse().ok()).expect("train-fp: bad --hid"),
            "--batch" => batch = it.next().and_then(|v| v.parse().ok()).expect("train-fp: bad --batch"),
            "--lr" => lr = it.next().and_then(|v| v.parse().ok()).expect("train-fp: bad --lr"),
            "--jobs" => jobs = it.next().and_then(|v| v.parse().ok()).expect("train-fp: bad --jobs"),
            "--teacher-mix" => teacher_mix = it.next().and_then(|v| v.parse().ok()).expect("train-fp: bad --teacher-mix"),
            "--teacher-weights" => teacher_weights = it.next().cloned(),
            "--control" => eprintln!("train-fp: control arm (v2-exact, no ablations)"),
            "--no-weights" => no_weights = true,
            "--no-ce" => no_ce = true,
            "--no-defect" => no_defect = true,
            "--adduct" => adduct = true,
            "--inst" => inst = true,
            "--formula-aux" => formula_aux = true,
            "--prune-freq" => prune_freq = it.next().and_then(|v| v.parse().ok()).expect("train-fp: bad --prune-freq"),
            "--bce" => bce = true,
            _ => {}
        }
    }
    assert!((0.0..=1.0).contains(&teacher_mix), "train-fp: --teacher-mix must be 0..1");
    if teacher_mix > 0.0 {
        assert!(teacher_weights.is_some(), "train-fp: --teacher-mix needs --teacher-weights");
    }
    assert!(hid > 0 && hid <= 4096, "train-fp: bad hid");
    assert!(batch > 0 && batch <= 4096, "train-fp: bad batch");
    assert!(prune_freq >= 0.0 && prune_freq < 1.0, "train-fp: bad --prune-freq");
    jobs = jobs.clamp(1, 16);
    Cfg {
        train: train.expect("train-fp: missing --train PARQUET"),
        out: out.expect("train-fp: missing --out BIN"),
        metrics: metrics.expect("train-fp: missing --metrics JSON"),
        holdout,
        passes,
        seed,
        hid,
        batch,
        lr,
        jobs,
        teacher_mix,
        teacher_weights,
        no_weights,
        no_ce,
        no_defect,
        adduct,
        inst,
        formula_aux,
        prune_freq,
        bce,
    }
}

static ROWS_DONE: AtomicU64 = AtomicU64::new(0);

pub fn train_fp_main(raw_args: &[String]) {
    let t0 = std::time::Instant::now();
    let cfg = parse_args(raw_args);
    hb(&t0, "start", &format!("train={} hid={} batch={} passes={} jobs={} mix={}", cfg.train, cfg.hid, cfg.batch, cfg.passes, cfg.jobs, cfg.teacher_mix));

    // ---- Phase 1: stream parquet into per-key accumulators ----
    let file = File::open(&cfg.train).unwrap_or_else(|e| panic!("train-fp: open {}: {}", cfg.train, e));
    let builder = ParquetRecordBatchReaderBuilder::try_new(file).expect("train-fp: parquet open");
    let total = builder.metadata().file_metadata().num_rows() as usize;
    let reader = builder.with_batch_size(65_536).build().expect("train-fp: reader");
    hb(&t0, "parquet_open", &format!("rows={}", total));

    let mut key_index: HashMap<String, usize> = HashMap::new();
    let mut keys: Vec<String> = Vec::new();
    let mut smiles: Vec<String> = Vec::new();
    let mut bins: Vec<f32> = Vec::new(); // [n_keys * 1536]
    let mut precs: Vec<Vec<f32>> = Vec::new();
    // P-In1/P-In3 pools (must match bin_feats tail slots in main.rs).
    let mut ces: Vec<Vec<f32>> = Vec::new();
    let mut ce_known: Vec<u32> = Vec::new();
    let mut key_rows: Vec<u32> = Vec::new();
    let mut def_wsum: Vec<f64> = Vec::new();
    let mut def_wd: Vec<f64> = Vec::new();
    let mut coll_sum: Vec<f64> = Vec::new();
    // B1/B4 pools: per-key majority votes (adduct slots 0..=16, inst fam 0..=8).
    let mut ad_votes: Vec<[u32; N_ADDUCT]> = Vec::new();
    let mut ad_unknown: Vec<u32> = Vec::new();
    let mut inst_votes: Vec<[u32; 9]> = Vec::new();
    let mut stamp = vec![0u32; FP_NBIN];
    let mut stamp_mark: u32 = 1;
    let mut rows_done = 0usize;

    for maybe_batch in reader {
        let rb = maybe_batch.expect("train-fp: read batch");
        let schema = rb.schema();
        let col = |n: &str| schema.index_of(n).unwrap_or_else(|_| panic!("train-fp: missing {}", n));
        let i_key = col("inchikey14");
        let i_smi = col("normalized_smiles");
        let i_mz = col("ms2_mzs");
        let i_int = col("ms2_normalized_intensities");
        let i_prec = col("precursor_mz");
        let i_ce = col("collision_energy_ev");
        let i_ad = col("adduct");
        let i_inst = col("instrument_type");
        let c_key = rb.column(i_key).as_ref();
        let c_smi = rb.column(i_smi).as_ref();
        let c_mz = rb.column(i_mz).as_ref();
        let c_int = rb.column(i_int).as_ref();
        let c_prec = rb.column(i_prec).as_ref();
        let c_ce = rb.column(i_ce).as_ref();
        let c_ad = rb.column(i_ad).as_ref();
        let c_inst = rb.column(i_inst).as_ref();
        for r in 0..rb.num_rows() {
            let k = str_at(c_key, r, "inchikey14");
            if k.is_empty() {
                continue;
            }
            let smi = str_at(c_smi, r, "normalized_smiles");
            let m = list_f64(c_mz, r);
            let v = list_f64(c_int, r);
            assert!(m.len() == v.len(), "train-fp: m/z/int len mismatch");
            let idx = match key_index.get(&k) {
                Some(&j) => j,
                None => {
                    let j = keys.len();
                    key_index.insert(k.clone(), j);
                    keys.push(k);
                    smiles.push(smi.clone());
                    bins.extend(std::iter::repeat(0.0f32).take(FP_NBIN));
                    precs.push(Vec::new());
                    ces.push(Vec::new());
                    ce_known.push(0);
                    key_rows.push(0);
                    def_wsum.push(0.0);
                    def_wd.push(0.0);
                    coll_sum.push(0.0);
                    ad_votes.push([0u32; N_ADDUCT]);
                    ad_unknown.push(0);
                    inst_votes.push([0u32; 9]);
                    j
                }
            };
            // keep first smiles (insertion order, like slim first-appearance)
            let base = idx * FP_NBIN;
            for (&mz, &it) in m.iter().zip(v.iter()) {
                if !(mz >= 0.0) || mz >= FP_NBIN as f64 || !(it > 0.0) {
                    continue;
                }
                let w = (it.max(0.0)).sqrt() as f32;
                let b = mz as usize;
                if w > bins[base + b] {
                    bins[base + b] = w;
                }
            }
            if let Some(p) = prec_at(c_prec, r) {
                if p != 0.0 {
                    precs[idx].push(p as f32);
                }
            }
            // P-In1: pool known CE values across the key's rows.
            key_rows[idx] += 1;
            // B1/B4: per-row adduct + instrument votes (majority wins per key).
            match str_opt_at(c_ad, r) {
                Some(s) => {
                    let slot = adduct_slot(&s);
                    if slot as usize >= N_ADDUCT {
                        ad_unknown[idx] += 1;
                    } else {
                        ad_votes[idx][slot as usize] += 1;
                    }
                }
                None => ad_unknown[idx] += 1,
            }
            match str_opt_at(c_inst, r) {
                Some(s) => {
                    let f = inst_fam_id(&s);
                    inst_votes[idx][f.min(8) as usize] += 1;
                }
                None => inst_votes[idx][8] += 1,
            }
            let cv = ce_vals_at(c_ce, r);
            if !cv.is_empty() {
                ce_known[idx] += 1;
                ces[idx].extend(cv.iter().map(|&q| q as f32));
            }
            // P-In3: defect sums (key-pooled) + per-row collision fraction.
            {
                let mut row_n = 0usize;
                let mut row_c = 0usize;
                for (&mm, &ii) in m.iter().zip(v.iter()) {
                    if !(mm >= 0.0) || mm >= FP_NBIN as f64 || !(ii > 0.0) {
                        continue;
                    }
                    let wgt = (ii.max(0.0)).sqrt();
                    let frac = mm - mm.floor();
                    let dd = frac.min(1.0 - frac);
                    def_wsum[idx] += wgt;
                    def_wd[idx] += wgt * dd;
                    let b = mm as usize;
                    if stamp[b] == stamp_mark {
                        row_c += 1;
                    } else {
                        stamp[b] = stamp_mark;
                    }
                    row_n += 1;
                }
                if row_n > 0 {
                    coll_sum[idx] += row_c as f64 / row_n as f64;
                }
                stamp_mark = stamp_mark.wrapping_add(1);
                if stamp_mark == 0 {
                    stamp.fill(0);
                    stamp_mark = 1;
                }
            }
        }
        rows_done += rb.num_rows();
        ROWS_DONE.store(rows_done as u64, Ordering::Relaxed);
        if rows_done % 262_144 < 65_536 {
            hb(&t0, "grouping", &format!("rows={}/{} keys={}", rows_done, total, keys.len()));
        }
    }
    assert!(!keys.is_empty(), "train-fp: no keys");
    hb(&t0, "grouped", &format!("rows={} keys={}", rows_done, keys.len()));

    // ---- Phase 2: flat features + packed labels ----
    let n = keys.len();
    let d = FP_INDIM;
    let h = cfg.hid;
    let o = FP_OUT;
    // Feature mask written to the .bin header (engine zeroes untrained slots).
    let mut feat_mask: u32 = F_V2;
    if cfg.no_ce {
        feat_mask &= !F_CE;
    }
    if cfg.no_defect {
        feat_mask &= !F_DEFECT;
    }
    if cfg.adduct {
        feat_mask |= F_ADDUCT;
    }
    if cfg.inst {
        feat_mask |= F_INST;
    }
    let mut x: Vec<f32> = vec![0.0; n * d];
    let mut ce_keys = 0usize;
    let mut ad_keys = 0usize;
    let mut inst_keys = 0usize;
    for (j, prec_list) in precs.iter().enumerate() {
        let base_b = j * FP_NBIN;
        let base_x = j * d;
        x[base_x..base_x + FP_NBIN].copy_from_slice(&bins[base_b..base_b + FP_NBIN]);
        x[base_x + FEAT_PREC] = median_sorted(prec_list.clone()) / 2000.0;
        // P-In1: key-pooled CE (median/known-frac/spread over rows).
        let ce_pool = &ces[j];
        if !ce_pool.is_empty() {
            ce_keys += 1;
        }
        let known_frac = if key_rows[j] > 0 {
            ce_known[j] as f32 / key_rows[j] as f32
        } else {
            0.0
        };
        let ct = ce_tail(ce_pool, known_frac);
        x[base_x + FEAT_CE_MED] = if cfg.no_ce { 0.0 } else { ct[0] };
        x[base_x + FEAT_CE_KNOWN] = if cfg.no_ce { 0.0 } else { ct[1] };
        x[base_x + FEAT_CE_SPREAD] = if cfg.no_ce { 0.0 } else { ct[2] };
        // P-In3: pooled defect + mean per-row collision fraction.
        let defect = if def_wsum[j] > 0.0 {
            (def_wd[j] / def_wsum[j]) as f32
        } else {
            0.0
        };
        let collide = if key_rows[j] > 0 {
            (coll_sum[j] / key_rows[j] as f64) as f32
        } else {
            0.0
        };
        x[base_x + FEAT_DEFECT] = if cfg.no_defect { 0.0 } else { defect };
        x[base_x + FEAT_COLLIDE] = if cfg.no_defect { 0.0 } else { collide };
        // B1: key-majority adduct one-hot (zeros when flag off or all unknown).
        if cfg.adduct {
            let mut best = 0usize;
            let mut best_v = 0u32;
            let mut tot = 0u32;
            for (s, &v) in ad_votes[j].iter().enumerate() {
                tot += v;
                if v > best_v {
                    best_v = v;
                    best = s;
                }
            }
            if tot > 0 {
                ad_keys += 1;
                x[base_x + FEAT_ADDUCT + best] = 1.0;
            }
        }
        // B4: key-majority instrument family (sentinel when flag off/unknown).
        if cfg.inst {
            let mut best = 8usize;
            let mut best_v = 0u32;
            let mut tot = 0u32;
            for (f, &v) in inst_votes[j].iter().enumerate() {
                tot += v;
                if v > best_v {
                    best_v = v;
                    best = f;
                }
            }
            if tot > 0 && best < 8 {
                inst_keys += 1;
            }
            let (fam, known) = if tot > 0 && best < 8 {
                inst_feat(best as u8)
            } else {
                (-1.0, 0.0)
            };
            x[base_x + FEAT_INST_FAM] = fam;
            x[base_x + FEAT_INST_KNOWN] = known;
        }
    }
    drop(bins);
    drop(precs);
    drop(ces);
    drop(stamp);
    drop(ad_votes);
    drop(ad_unknown);
    drop(inst_votes);
    hb(&t0, "features", &format!("keys={} dim={} mask={} ce_keys={} ad_keys={} inst_keys={}", n, d, feat_mask, ce_keys, ad_keys, inst_keys));

    // labels in-process (was: dump-fp subprocess; same chem function)
    let mut ybits: Vec<u64> = vec![0; n * FP_NWORDS];
    for (j, smi) in smiles.iter().enumerate() {
        let w = chem::morgan_bits_2048(smi);
        ybits[j * FP_NWORDS..(j + 1) * FP_NWORDS].copy_from_slice(&w);
    }
    hb(&t0, "labels", &format!("keys={}", n));

    // ---- Phase 3: seeded shuffle + split (same shape as the Python gate) ----
    let mut order: Vec<usize> = (0..n).collect();
    let mut rng = Rng::new(cfg.seed);
    for i in (1..n).rev() {
        let j = (rng.next_u64() % (i as u64 + 1)) as usize;
        order.swap(i, j);
    }
    let hold = cfg.holdout.min(n.saturating_sub(1).max(1));
    let (hold_idx, train_idx) = (&order[..hold], &order[hold..]);
    eprintln!("train-fp: keys={} train={} holdout={} seed={}", n, train_idx.len(), hold_idx.len(), cfg.seed);

    // P-Out2: per-bit positive weights from the TRAIN split only.
    // B2: prune keep-list from the same train-split frequencies.
    let mut bit_w = vec![1f32; FP_OUT];
    let (mut wmax, mut wsum, mut nup) = (1.0f32, 0.0f64, 0usize);
    let mut keep: Vec<u32> = (0..FP_OUT as u32).collect();
    {
        let mut pos = vec![0usize; FP_OUT];
        for &ki in train_idx.iter() {
            let yw = &ybits[ki * FP_NWORDS..(ki + 1) * FP_NWORDS];
            for k in 0..FP_OUT {
                if ((yw[k / 64] >> (k % 64)) & 1) == 1 {
                    pos[k] += 1;
                }
            }
        }
        let nt = train_idx.len();
        // Compact census histogram (10 log-spaced bins over train freq).
        let mut hist = [0usize; 10];
        for k in 0..FP_OUT {
            let f = pos[k] as f64 / nt.max(1) as f64;
            let b = if f <= 0.0 {
                0
            } else {
                ((f.log10() + 6.0).floor() as usize).min(9)
            };
            hist[b] += 1;
        }
        eprintln!("train-fp: freq-hist {}", hist.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(","));
        if cfg.no_weights {
            eprintln!("train-fp: --no-weights set, all bit weights 1.0 (A1)");
        } else {
            for k in 0..FP_OUT {
                let w = pos_weight(pos[k], nt);
                bit_w[k] = w;
                if w > wmax {
                    wmax = w;
                }
                wsum += w as f64;
                if w > 1.0 {
                    nup += 1;
                }
            }
            eprintln!("train-fp: pos-weights train={} wmax={:.2} wmean={:.3} upweighted={}/{}", nt, wmax, wsum / FP_OUT as f64, nup, FP_OUT);
        }
        if cfg.bce {
            eprintln!("train-fp: --bce set, BCE-with-logits output grad (SYS-BCE)");
        }
        if cfg.prune_freq > 0.0 {
            keep = (0..FP_OUT as u32)
                .filter(|&k| pos[k as usize] as f32 / nt.max(1) as f32 >= cfg.prune_freq)
                .collect();
            assert!(!keep.is_empty(), "train-fp: prune threshold killed all bits");
            eprintln!("train-fp: --prune-freq={} keep={}/{} (B2)", cfg.prune_freq, keep.len(), FP_OUT);
        }
    }
    // Pruned output dim from here on (o == FP_OUT when no pruning).
    let o = keep.len();
    let ow = o.div_ceil(64);
    // Reorder weights into keep order.
    let bit_w: Vec<f32> = keep.iter().map(|&k| bit_w[k as usize]).collect();

    // B3: aux element-count targets + row mask (train-only regularizer).
    // Targets from SMILES via formula_counts (same source the engine gate uses).
    const AUX_W: f32 = 0.3;
    let aux_on = cfg.formula_aux;
    let mut aux_t = vec![0f32; n * FORMULA_AUX_N];
    let mut aux_m = vec![0f32; n];
    if aux_on {
        for (j, smi) in smiles.iter().enumerate() {
            if let Some(fm) = crate::formula_counts(smi) {
                aux_m[j] = 1.0;
                for (el, &c) in fm.iter() {
                    let a = aux_index(el);
                    aux_t[j * FORMULA_AUX_N + a] += (c.min(50)) as f32 / 50.0;
                }
            }
        }
        let covered = aux_m.iter().fold(0usize, |a, &m| a + (m > 0.5) as usize);
        eprintln!("train-fp: formula-aux coverage={}/{} (B3)", covered, n);
    }

    // ---- Phase 4: init (He) + Adam state ----
    let mut rng = Rng::new(cfg.seed.wrapping_add(0x1234_5678_9ABC_DEF0));
    let s1 = (2.0 / d as f64).sqrt() as f32;
    let s2 = (2.0 / h as f64).sqrt() as f32;
    let mut w1 = vec![0f32; d * h];
    let mut w2 = vec![0f32; h * o];
    for v in w1.iter_mut() {
        *v = rng.randn() as f32 * s1;
    }
    for v in w2.iter_mut() {
        *v = rng.randn() as f32 * s2;
    }
    let mut b1 = vec![0f32; h];
    let mut b2 = vec![0f32; o];
    let mut w3 = if aux_on { vec![0f32; h * FORMULA_AUX_N] } else { Vec::new() };
    let mut b3 = if aux_on { vec![0f32; FORMULA_AUX_N] } else { Vec::new() };
    for v in w3.iter_mut() {
        *v = rng.randn() as f32 * s2;
    }
    let mut m_w1 = vec![0f32; d * h];
    let mut v_w1 = vec![0f32; d * h];
    let mut m_b1 = vec![0f32; h];
    let mut v_b1 = vec![0f32; h];
    let mut m_w2 = vec![0f32; h * o];
    let mut v_w2 = vec![0f32; h * o];
    let mut m_b2 = vec![0f32; o];
    let mut v_b2 = vec![0f32; o];
    let mut m_w3 = if aux_on { vec![0f32; h * FORMULA_AUX_N] } else { Vec::new() };
    let mut v_w3 = if aux_on { vec![0f32; h * FORMULA_AUX_N] } else { Vec::new() };
    let mut m_b3 = if aux_on { vec![0f32; FORMULA_AUX_N] } else { Vec::new() };
    let mut v_b3 = if aux_on { vec![0f32; FORMULA_AUX_N] } else { Vec::new() };
    let teacher = cfg.teacher_weights.as_deref().map(load_teacher);
    if let Some(t) = &teacher {
        assert!(t.hid <= 4096, "train-fp: teacher hid too big");
    }
    hb(&t0, "init", &format!("params={} aux={}", d * h + h + h * o + o, if aux_on { h * FORMULA_AUX_N + FORMULA_AUX_N } else { 0 }));

    // ---- Phase 5: train ----
    let b1_ad = 0.9f32;
    let b2_ad = 0.999f32;
    let eps = 1e-8f32;
    let mut step: f32 = 0.0;
    let t = cfg.jobs;
    let bmax = cfg.batch;
    // reusable batch buffers (max size)
    let mut xb = vec![0f32; bmax * d];
    let mut yb = vec![0f32; bmax * o];
    let mut nzb: Vec<Vec<u16>> = (0..bmax).map(|_| Vec::with_capacity(256)).collect();
    // per-thread partial grads are allocated inside the scope and returned
    // via join (fresh allocs dodge the disjoint-&mut-borrow fight).
    let mut teach_buf = vec![0f32; FP_OUT];

    for pass in 0..cfg.passes {
        // re-shuffle train order per pass (same rng stream, deterministic)
        let mut torder: Vec<usize> = train_idx.to_vec();
        for i in (1..torder.len()).rev() {
            let j = (rng.next_u64() % (i as u64 + 1)) as usize;
            torder.swap(i, j);
        }
        let nb = torder.len().div_ceil(bmax);
        for (bi, chunk) in torder.chunks(bmax).enumerate() {
            let b = chunk.len();
            // gather
            for (s, &ki) in chunk.iter().enumerate() {
                xb[s * d..(s + 1) * d].copy_from_slice(&x[ki * d..(ki + 1) * d]);
                let yb_row = &mut yb[s * o..(s + 1) * o];
                let yw = &ybits[ki * FP_NWORDS..(ki + 1) * FP_NWORDS];
                for (n, &bit) in keep.iter().enumerate() {
                    let b = bit as usize;
                    yb_row[n] = ((yw[b / 64] >> (b % 64)) & 1) as f32;
                }
                // teacher mix (dormant 0.0: skipped entirely; teacher files
                // are always full-space, mapped through keep here)
                if cfg.teacher_mix > 0.0 {
                    let teacher = teacher.as_ref().unwrap();
                    teacher_probs(teacher, &xb[s * d..(s + 1) * d], &mut teach_buf);
                    let m = cfg.teacher_mix;
                    for (n, &bit) in keep.iter().enumerate() {
                        yb_row[n] = (1.0 - m) * yb_row[n] + m * teach_buf[bit as usize];
                    }
                }
                // sparse index for the input layer
                let nz = &mut nzb[s];
                nz.clear();
                let row = &xb[s * d..s * d + FP_NBIN];
                for (i, &val) in row.iter().enumerate() {
                    if val != 0.0 {
                        nz.push(i as u16);
                    }
                }
            }
            step += 1.0;
            // data-parallel over rows: each thread owns freshly-allocated
            // partial grads for its rows (returned via join, reduced below).
            // (Fresh allocs per batch dodge the disjoint-&mut-borrow fight;
            // zeroing ~3.5MB/thread/batch is noise next to the matmuls.)
            let rows_per = b.div_ceil(t);
            let bce_cfg = cfg.bce;
            let partials: Vec<(Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>)> = std::thread::scope(|sc| {
                let xb_r = &xb[..b * d];
                let yb_r = &yb[..b * o];
                let nzb_r = &nzb[..b];
                let w1_r = &w1;
                let b1_r = &b1;
                let w2_r = &w2;
                let b2_r = &b2;
                let bit_w_r = &bit_w;
                let keep_r = &keep;
                let bce_r = bce_cfg;
                let w3_r = &w3;
                let b3_r = &b3;
                let aux_t_r = &aux_t;
                let aux_m_r = &aux_m;
                let ck_r: &[usize] = chunk;
                let mut handles = Vec::new();
                for tt in 0..t {
                    let s0 = tt * rows_per;
                    let s1 = (s0 + rows_per).min(b);
                    if s0 >= s1 {
                        continue;
                    }
                    handles.push(sc.spawn(move || {
                        let mut gw2_t = vec![0f32; h * o];
                        let mut gb2_t = vec![0f32; o];
                        let mut gw1_t = vec![0f32; d * h];
                        let mut gb1_t = vec![0f32; h];
                        let mut gw3_t = vec![0f32; h * FORMULA_AUX_N];
                        let mut gb3_t = vec![0f32; FORMULA_AUX_N];
                        // thread-local temporaries
                        let mut hh = vec![0f32; h];
                        let mut z2 = vec![0f32; o];
                        let mut dz2 = vec![0f32; o];
                        let mut z3 = vec![0f32; FORMULA_AUX_N];
                        let mut dz3 = vec![0f32; FORMULA_AUX_N];
                        let mut dh = vec![0f32; h];
                        let inv: f32 = 1.0 / (b as f32 * o as f32);
                        for s in s0..s1 {
                            let xrow = &xb_r[s * d..(s + 1) * d];
                            let nz = &nzb_r[s];
                            // forward hidden (sparse input)
                            for j in 0..h {
                                let mut acc = b1_r[j];
                                for &iu in nz.iter() {
                                    acc += xrow[iu as usize] * w1_r[iu as usize * h + j];
                                }
                                let pf = xrow[FP_NBIN];
                                if pf != 0.0 {
                                    acc += pf * w1_r[FP_NBIN * h + j];
                                }
                                // dense tail (prec is [1536]; CE/defect/collide [1537..1542])
                                for iu in (FP_NBIN + 1)..FP_INDIM {
                                    let xv = xrow[iu];
                                    if xv != 0.0 {
                                        acc += xv * w1_r[iu * h + j];
                                    }
                                }
                                hh[j] = if acc > 0.0 { acc } else { 0.0 };
                            }
                            // forward output
                            for k in 0..o {
                                z2[k] = b2_r[k];
                            }
                            for j in 0..h {
                                let a = hh[j];
                                if a == 0.0 {
                                    continue;
                                }
                                let wrow = &w2_r[j * o..(j + 1) * o];
                                for k in 0..o {
                                    z2[k] += a * wrow[k];
                                }
                            }
                            // grad output (weighted MSE mean over B*O; P-Out2:
                            // rare positives carry their train-split weight)
                            let yrow = &yb_r[s * o..(s + 1) * o];
                            for k in 0..o {
                                let w = if yrow[k] > 0.5 { bit_w_r[k] } else { 1.0 };
                                dz2[k] = out_grad(z2[k], yrow[k], w, inv, bce_r);
                            }
                            // accumulate w2/b2 grads
                            for j in 0..h {
                                let a = hh[j];
                                let gbase = j * o;
                                for k in 0..o {
                                    gw2_t[gbase + k] += a * dz2[k];
                                }
                            }
                            for k in 0..o {
                                gb2_t[k] += dz2[k];
                            }
                            // B3 aux head (train-only regularizer, never shipped):
                            // forward + masked MSE grads from the same hidden state.
                            if aux_on {
                                let ki = ck_r[s];
                                let m = aux_m_r[ki];
                                if m > 0.5 {
                                    let at = &aux_t_r[ki * FORMULA_AUX_N..(ki + 1) * FORMULA_AUX_N];
                                    for a in 0..FORMULA_AUX_N {
                                        let mut z = b3_r[a];
                                        for j in 0..h {
                                            z += hh[j] * w3_r[j * FORMULA_AUX_N + a];
                                        }
                                        z3[a] = z;
                                        dz3[a] = 2.0 * AUX_W * (z - at[a]) / (b as f32 * FORMULA_AUX_N as f32);
                                    }
                                    for j in 0..h {
                                        let aj = hh[j];
                                        let gb = j * FORMULA_AUX_N;
                                        for a in 0..FORMULA_AUX_N {
                                            gw3_t[gb + a] += aj * dz3[a];
                                        }
                                    }
                                    for a in 0..FORMULA_AUX_N {
                                        gb3_t[a] += dz3[a];
                                    }
                                } else {
                                    for a in 0..FORMULA_AUX_N {
                                        dz3[a] = 0.0;
                                    }
                                }
                            }
                            // backprop to hidden
                            for j in 0..h {
                                let mut acc = 0.0f32;
                                for k in 0..o {
                                    acc += w2_r[j * o + k] * dz2[k];
                                }
                                if aux_on {
                                    for a in 0..FORMULA_AUX_N {
                                        acc += w3_r[j * FORMULA_AUX_N + a] * dz3[a];
                                    }
                                }
                                dh[j] = if hh[j] > 0.0 { acc } else { 0.0 };
                            }
                            // accumulate w1/b1 grads (sparse rows only)
                            for j in 0..h {
                                let g = dh[j];
                                if g == 0.0 {
                                    continue;
                                }
                                gb1_t[j] += g;
                                for &iu in nz.iter() {
                                    gw1_t[iu as usize * h + j] += xrow[iu as usize] * g;
                                }
                                let pf = xrow[FP_NBIN];
                                if pf != 0.0 {
                                    gw1_t[FP_NBIN * h + j] += pf * g;
                                }
                                for iu in (FP_NBIN + 1)..FP_INDIM {
                                    let xv = xrow[iu];
                                    if xv != 0.0 {
                                        gw1_t[iu * h + j] += xv * g;
                                    }
                                }
                            }
                        }
                        (gw2_t, gb2_t, gw1_t, gb1_t, gw3_t, gb3_t)
                    }));
                }
                handles.into_iter().map(|hhh| hhh.join().unwrap()).collect()
            });
            // reduce partials + Adam update (single-thread, cheap vs matmuls)
            let bc1 = 1.0 - b1_ad.powf(step);
            let bc2 = 1.0 - b2_ad.powf(step);
            let lr_t = cfg.lr * (bc2.sqrt() / bc1);
            // w2/b2
            for k in 0..o * h {
                let mut g = 0.0f32;
                for (gw2_t, _, _, _, _, _) in partials.iter() {
                    g += gw2_t[k];
                }
                m_w2[k] = b1_ad * m_w2[k] + (1.0 - b1_ad) * g;
                v_w2[k] = b2_ad * v_w2[k] + (1.0 - b2_ad) * g * g;
                w2[k] -= lr_t * m_w2[k] / (v_w2[k].sqrt() + eps);
            }
            for k in 0..o {
                let mut g = 0.0f32;
                for (_, gb2_t, _, _, _, _) in partials.iter() {
                    g += gb2_t[k];
                }
                m_b2[k] = b1_ad * m_b2[k] + (1.0 - b1_ad) * g;
                v_b2[k] = b2_ad * v_b2[k] + (1.0 - b2_ad) * g * g;
                b2[k] -= lr_t * m_b2[k] / (v_b2[k].sqrt() + eps);
            }
            // w1/b1 (only touched rows have nonzero grad; update all h-bias + touched w rows)
            for k in 0..d * h {
                let mut g = 0.0f32;
                for (_, _, gw1_t, _, _, _) in partials.iter() {
                    g += gw1_t[k];
                }
                if g != 0.0 {
                    m_w1[k] = b1_ad * m_w1[k] + (1.0 - b1_ad) * g;
                    v_w1[k] = b2_ad * v_w1[k] + (1.0 - b2_ad) * g * g;
                    w1[k] -= lr_t * m_w1[k] / (v_w1[k].sqrt() + eps);
                } else {
                    // decay moments toward 0 consistently (matches dense update with g=0)
                    m_w1[k] *= b1_ad;
                    v_w1[k] *= b2_ad;
                }
            }
            for j in 0..h {
                let mut g = 0.0f32;
                for (_, _, _, gb1_t, _, _) in partials.iter() {
                    g += gb1_t[j];
                }
                m_b1[j] = b1_ad * m_b1[j] + (1.0 - b1_ad) * g;
                v_b1[j] = b2_ad * v_b1[j] + (1.0 - b2_ad) * g * g;
                b1[j] -= lr_t * m_b1[j] / (v_b1[j].sqrt() + eps);
            }
            // B3 aux head Adam update (skipped when off: grad bufs are empty).
            if aux_on {
                for k in 0..h * FORMULA_AUX_N {
                    let mut g = 0.0f32;
                    for (_, _, _, _, gw3_t, _) in partials.iter() {
                        g += gw3_t[k];
                    }
                    m_w3[k] = b1_ad * m_w3[k] + (1.0 - b1_ad) * g;
                    v_w3[k] = b2_ad * v_w3[k] + (1.0 - b2_ad) * g * g;
                    w3[k] -= lr_t * m_w3[k] / (v_w3[k].sqrt() + eps);
                }
                for k in 0..FORMULA_AUX_N {
                    let mut g = 0.0f32;
                    for (_, _, _, _, _, gb3_t) in partials.iter() {
                        g += gb3_t[k];
                    }
                    m_b3[k] = b1_ad * m_b3[k] + (1.0 - b1_ad) * g;
                    v_b3[k] = b2_ad * v_b3[k] + (1.0 - b2_ad) * g * g;
                    b3[k] -= lr_t * m_b3[k] / (v_b3[k].sqrt() + eps);
                }
            }
            if bi % 50 == 0 || bi + 1 == nb {
                hb(&t0, "train", &format!("pass={}/{} batch={}/{} rows={}", pass + 1, cfg.passes, bi + 1, nb, (bi + 1) * bmax));
            }
        }
        hb(&t0, "pass_done", &format!("pass={}/{}", pass + 1, cfg.passes));
    }

    // ---- Phase 6: holdout eval (same gate as Python) ----
    let mut hh = vec![0f32; h];
    let mut real_sum = 0.0f64;
    let mut shuf_sum = 0.0f64;
    let hold_n = hold_idx.len();
    // precompute predictions as bitvecs for tanimoto
    let mut preds: Vec<Vec<u64>> = Vec::with_capacity(hold_n);
    let mut trues: Vec<Vec<u64>> = Vec::with_capacity(hold_n);
    for &ki in hold_idx.iter() {
        let xrow = &x[ki * d..(ki + 1) * d];
        for j in 0..h {
            let mut acc = b1[j];
            for i in 0..d {
                let xi = xrow[i];
                if xi != 0.0 {
                    acc += xi * w1[i * h + j];
                }
            }
            hh[j] = if acc > 0.0 { acc } else { 0.0 };
        }
        let mut bits = vec![0u64; ow];
        for k in 0..o {
            let mut s = b2[k];
            for j in 0..h {
                s += hh[j] * w2[j * o + k];
            }
            if s > 0.5 {
                bits[k / 64] |= 1u64 << (k % 64);
            }
        }
        preds.push(bits);
        // Trues mapped through the same keep-list (identity when no pruning).
        let yw = &ybits[ki * FP_NWORDS..(ki + 1) * FP_NWORDS];
        let mut tw = vec![0u64; ow];
        for (n, &bit) in keep.iter().enumerate() {
            let b = bit as usize;
            if ((yw[b / 64] >> (b % 64)) & 1) == 1 {
                tw[n / 64] |= 1u64 << (n % 64);
            }
        }
        trues.push(tw);
    }
    fn tani(a: &[u64], b: &[u64]) -> f64 {
        let (mut inter, mut union) = (0u32, 0u32);
        for i in 0..a.len() {
            inter += (a[i] & b[i]).count_ones();
            union += (a[i] | b[i]).count_ones();
        }
        if union == 0 {
            0.0
        } else {
            inter as f64 / union as f64
        }
    }
    for i in 0..hold_n {
        real_sum += tani(&preds[i], &trues[i]);
        shuf_sum += tani(&preds[i], &trues[(i + 1) % hold_n]);
    }
    let real = real_sum / hold_n as f64;
    let shuf = shuf_sum / hold_n as f64;
    let margin = real - shuf;
    let accept = margin > 0.05;
    eprintln!("train-fp: holdout Tanimoto real={:.4} shuffled={:.4} margin={:.4}", real, shuf, margin);
    eprintln!("{}", if accept { "ACCEPT" } else { "REJECT" });

    if accept {
        let mut buf: Vec<u8> = Vec::with_capacity(24 + keep.len() * 4 + (d * h + h + h * o + o) * 4);
        for v in [MAGIC, d as u32, h as u32, o as u32, feat_mask] {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        buf.extend_from_slice(&(keep.len() as u32).to_le_bytes());
        for &k in keep.iter() {
            buf.extend_from_slice(&k.to_le_bytes());
        }
        for v in w1.iter().chain(b1.iter()).chain(w2.iter()).chain(b2.iter()) {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        if let Some(parent) = Path::new(&cfg.out).parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).expect("train-fp: mkdir out");
            }
        }
        std::fs::write(&cfg.out, &buf).expect("train-fp: write out");
    }
    if let Some(parent) = Path::new(&cfg.metrics).parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).expect("train-fp: mkdir metrics");
        }
    }
    let js = format!(
        "{{\"real\": {:.6}, \"shuffled\": {:.6}, \"margin\": {:.6}, \"accept\": {}, \"keys\": {}, \"seed\": {}, \"backend\": \"rust\", \"indim\": {}, \"mask\": {}, \"out\": {}, \"wmax\": {:.2}, \"wmean\": {:.4}, \"nup\": {}, \"ce_keys\": {}, \"ad_keys\": {}, \"inst_keys\": {}, \"aux\": {}, \"prune\": {:.4}}}",
        real, shuf, margin, if accept { "true" } else { "false" }, n, cfg.seed, FP_INDIM, feat_mask, o, wmax, wsum / FP_OUT as f64, nup, ce_keys, ad_keys, inst_keys, if aux_on { "true" } else { "false" }, cfg.prune_freq
    );
    std::fs::write(&cfg.metrics, js.as_bytes()).expect("train-fp: write metrics");
    hb(&t0, "done", &format!("accept={}", accept));
    if !accept {
        std::process::exit(1);
    }
}

#[cfg(test)]
mod train_fp_tests {
    use super::*;

    #[test]
    fn prec_median_matches_numpy() {
        assert_eq!(median_sorted(vec![]), 0.0);
        assert_eq!(median_sorted(vec![3.0]), 3.0);
        assert!((median_sorted(vec![1.0, 3.0, 2.0]) - 2.0).abs() < 1e-6);
        // numpy median of even count averages the middle two
        assert!((median_sorted(vec![1.0, 2.0, 3.0, 4.0]) - 2.5).abs() < 1e-6);
    }

    #[test]
    fn shuffle_deterministic_same_seed() {
        let mut a: Vec<usize> = (0..100).collect();
        let mut b = a.clone();
        let mut ra = Rng::new(0);
        let mut rb = Rng::new(0);
        for i in (1..a.len()).rev() {
            let j = (ra.next_u64() % (i as u64 + 1)) as usize;
            a.swap(i, j);
        }
        for i in (1..b.len()).rev() {
            let j = (rb.next_u64() % (i as u64 + 1)) as usize;
            b.swap(i, j);
        }
        assert_eq!(a, b);
        // and it actually shuffles
        assert_ne!(a, (0..100).collect::<Vec<_>>());
    }

    #[test]
    fn bin_layout_matches_engine_loader() {
        // engine asserts magic + indim + out + mask + keep table; our header
        // must satisfy the v3 layout exactly.
        let h = 4usize;
        let mut buf: Vec<u8> = Vec::new();
        for v in [MAGIC, FP_INDIM as u32, h as u32, FP_OUT as u32, F_V2] {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        buf.extend_from_slice(&(FP_OUT as u32).to_le_bytes()); // keep_len
        for k in 0..FP_OUT as u32 {
            buf.extend_from_slice(&k.to_le_bytes()); // identity keep
        }
        let u = |i: usize| u32::from_le_bytes([buf[i], buf[i + 1], buf[i + 2], buf[i + 3]]) as usize;
        assert_eq!(u(0) as u32, MAGIC);
        assert_eq!(u(4), FP_INDIM);
        assert_eq!(u(12), FP_OUT);
        assert_eq!(u(16) as u32, F_V2);
        assert_eq!(u(20), FP_OUT);
        assert_eq!(buf.len(), 24 + FP_OUT * 4);
    }

    #[test]
    fn pos_weight_caps_and_neutral() {
        assert!((pos_weight(500, 1000) - 1.0).abs() < 1e-6); // 50/50 neutral
        assert!((pos_weight(10, 1000) - 8.0).abs() < 1e-6); // sqrt(99) capped
        assert!((pos_weight(250, 1000) - 1.7320508).abs() < 1e-4); // sqrt(3)
        assert_eq!(pos_weight(0, 1000), 1.0); // unseen: nothing to learn
        assert_eq!(pos_weight(1000, 1000), 1.0); // constant: nothing to fix
    }

    #[test]
    fn tail_feats_matches_key_pool_math() {
        // mz 100.0 (defect 0) + 100.4 (defect 0.4), w 1.0/0.25:
        // defect = 0.1/1.25 = 0.08; bins 100,100 -> collide 1/2 = 0.5.
        // (2000.5 is out of range, skipped exactly like the bin loop.)
        let t = tail_feats(&[40.0], 1.0, &[100.0, 100.4, 2000.5], &[1.0, 0.25, 1.0]);
        assert!((t[0] - 0.4).abs() < 1e-6); // 40/100
        assert!((t[1] - 1.0).abs() < 1e-6);
        assert!((t[2] - 0.0).abs() < 1e-6); // single CE, no spread
        assert!((t[3] - 0.08).abs() < 1e-6, "defect {}", t[3]);
        assert!((t[4] - 0.5).abs() < 1e-6, "collide {}", t[4]);
        // ramp: median + spread.
        let r = tail_feats(&[20.0, 60.0], 0.5, &[100.0], &[1.0]);
        assert!((r[0] - 0.4).abs() < 1e-6);
        assert!((r[1] - 0.5).abs() < 1e-6);
        assert!((r[2] - 0.4).abs() < 1e-6);
        // unknown CE + empty spectrum: sentinels, no NaN.
        let e = tail_feats(&[], 0.0, &[], &[]);
        assert_eq!(e, [-1.0, 0.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn out_grad_bce_direction_and_mse_parity() {
        // BCE-with-logits points downhill on the true class; legacy MSE
        // branch reproduces the old formula exactly.
        // z=0 (p=0.5), y=1: bce grad = 0.5-1 = -0.5 (times w,inv).
        assert!((out_grad(0.0, 1.0, 2.0, 0.5, true) - (2.0 * (0.5 - 1.0) * 0.5)).abs() < 1e-6);
        // z=0, y=0: bce grad = +0.5*w*inv.
        assert!((out_grad(0.0, 0.0, 1.0, 1.0, true) - 0.5).abs() < 1e-6);
        // Saturated correct: z=+10, y=1 -> ~0 grad (nothing to learn).
        assert!(out_grad(10.0, 1.0, 1.0, 1.0, true).abs() < 1e-3);
        // Legacy branch parity with the inlined formula it replaced.
        let (z, y, w, inv) = (0.7f32, 1.0f32, 3.0f32, 0.25f32);
        assert!((out_grad(z, y, w, inv, false) - (2.0 * w * (z - y) * inv)).abs() < 1e-6);
    }

    #[test]
    fn toy_step_reduces_mse() {
        // 2 samples, tiny net: one Adam step on MSE must lower loss.
        let (d, h, o) = (3usize, 4usize, 2usize);
        let mut rng = Rng::new(42);
        let mut w1 = vec![0f32; d * h];
        let mut w2 = vec![0f32; h * o];
        for v in w1.iter_mut().chain(w2.iter_mut()) {
            *v = rng.randn() as f32 * 0.5;
        }
        let mut b1 = vec![0f32; h];
        let mut b2 = vec![0f32; o];
        let xs = vec![1.0, 0.0, 0.5, 0.0, 1.0, 0.5];
        let ys = vec![1.0, 0.0, 0.0, 1.0];
        let fwd = |w1: &[f32], b1: &[f32], w2: &[f32], b2: &[f32]| -> f32 {
            let mut loss = 0.0f32;
            for s in 0..2 {
                let mut hh = [0f32; 4];
                for j in 0..h {
                    let mut a = b1[j];
                    for i in 0..d {
                        a += xs[s * d + i] * w1[i * h + j];
                    }
                    hh[j] = if a > 0.0 { a } else { 0.0 };
                }
                for k in 0..o {
                    let mut z = b2[k];
                    for j in 0..h {
                        z += hh[j] * w2[j * o + k];
                    }
                    let e = z - ys[s * o + k];
                    loss += e * e;
                }
            }
            loss / 4.0
        };
        let before = fwd(&w1, &b1, &w2, &b2);
        // one full-batch gradient step, lr 0.05
        let mut gw1 = vec![0f32; d * h];
        let mut gw2 = vec![0f32; h * o];
        let mut gb1 = vec![0f32; h];
        let mut gb2 = vec![0f32; o];
        for s in 0..2 {
            let mut hh = [0f32; 4];
            let mut pre = [false; 4];
            for j in 0..h {
                let mut a = b1[j];
                for i in 0..d {
                    a += xs[s * d + i] * w1[i * h + j];
                }
                pre[j] = a > 0.0;
                hh[j] = if pre[j] { a } else { 0.0 };
            }
            for k in 0..o {
                let mut z = b2[k];
                for j in 0..h {
                    z += hh[j] * w2[j * o + k];
                }
                let dz = 2.0 * (z - ys[s * o + k]) / 4.0;
                gb2[k] += dz;
                for j in 0..h {
                    gw2[j * o + k] += hh[j] * dz;
                }
            }
            // hidden grads:
            let mut zrow = [0f32; 2];
            for k in 0..o {
                let mut z = b2[k];
                for j in 0..h {
                    z += hh[j] * w2[j * o + k];
                }
                zrow[k] = z;
            }
            for j in 0..h {
                if !pre[j] {
                    continue;
                }
                let mut acc = 0.0f32;
                for k in 0..o {
                    acc += w2[j * o + k] * (2.0 * (zrow[k] - ys[s * o + k]) / 4.0);
                }
                gb1[j] += acc;
                for i in 0..d {
                    gw1[i * h + j] += xs[s * d + i] * acc;
                }
            }
        }
        for (p, g) in w1.iter_mut().zip(gw1.iter()) {
            *p -= 0.05 * g;
        }
        for (p, g) in w2.iter_mut().zip(gw2.iter()) {
            *p -= 0.05 * g;
        }
        for (p, g) in b1.iter_mut().zip(gb1.iter()) {
            *p -= 0.05 * g;
        }
        for (p, g) in b2.iter_mut().zip(gb2.iter()) {
            *p -= 0.05 * g;
        }
        let after = fwd(&w1, &b1, &w2, &b2);
        assert!(after < before, "loss {} -> {}", before, after);
    }
}
