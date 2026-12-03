//! slimbuild.rs — Rust slim-store builder (production path).
//!
//! `binvec build-slim --train data/train.parquet --out data/slim`
//! Same store as `scripts/build_slim.py` (kept as the pinned
//! reference + test oracle): same row order, same first-appearance keys,
//! same codecs (`slim::` enc twins), byte-identical .json tables +
//! manifest (Python `json.dumps` separators + ensure_ascii, same files
//! order), decode-equal .zst (encoder frames differ by crate, content
//! size pledged so single-shot decompress works on both).
//!
//! Deliberate deviations (documented, never byte-compared):
//! - `manifest.json` "source" (input mtime differs per host by nature;
//!   the files[] sha never covers manifest.json itself, so the store stays
//!   self-consistent regardless).
//! - null ms2 rows become empty spectra (the Python builder crashes on them;
//!   there is no Python behavior to be lossless-against).
//! - null key14/smiles fail loud (the Python builder would emit a corrupt
//!   store with JSON nulls; refusing is the fail-safe direction).
//!
//! Memory: streams row-group batches; peak is one Arrow batch plus the final
//! arrays — never the whole-table pylist bloat that killed two runners.
//! Progress + RSS go to stderr as `[hb]` lines so a dead host leaves a
//! last-known-state line instead of silence.

use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

use arrow_array::{
    Array, Float32Array, Float64Array, Int32Array, Int64Array, LargeListArray, LargeStringArray,
    ListArray, StringArray,
};
use arrow_schema::DataType;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use sha2::{Digest, Sha256};

use crate::slim;
use crate::{adduct_shift, compute_neutrals};

const BATCH: usize = 65_536;
/// Must equal build_slim.CODEC and slim::CODEC.
const CODEC: &str = "f64bitdelta+zstd3+ce1";
const ZSTD_LEVEL: i32 = 3;

fn rss_mb() -> String {
    // VmRSS from /proc/self/status (kB, no page-size assumption). Linux-only
    // path with a graceful fallback — observability never breaks the build.
    if let Ok(s) = std::fs::read_to_string("/proc/self/status") {
        for line in s.lines() {
            if line.starts_with("VmRSS:") {
                let kb: f64 = line
                    .split_whitespace()
                    .nth(1)
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(-1.0);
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

// ---------- Python-compatible JSON emission (json.dumps defaults) ----------

fn json_escape_into(s: &str, out: &mut String) {
    // ensure_ascii: everything outside 0x20..=0x7E becomes \uXXXX (0x7F too:
    // Python's ESCAPE_ASCII regex is ([\\"]|[^\ -~])).
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{0008}' => out.push_str("\\b"),
            '\u{000C}' => out.push_str("\\f"),
            c if (c as u32) >= 0x20 && (c as u32) <= 0x7E => out.push(c),
            c => {
                let n = c as u32;
                if n <= 0xFFFF {
                    out.push_str(&format!("\\u{:04x}", n));
                } else {
                    // surrogate pair, exactly like CPython
                    let v = n - 0x10000;
                    out.push_str(&format!("\\u{:04x}\\u{:04x}", 0xD800 + (v >> 10), 0xDC00 + (v & 0x3FF)));
                }
            }
        }
    }
    out.push('"');
}

fn json_str_list(items: &[String]) -> String {
    let mut out = String::from("[");
    for (i, s) in items.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        json_escape_into(s, &mut out);
    }
    out.push(']');
    out
}

fn json_str_map(pairs: &[(String, String)]) -> String {
    let mut out = String::from("{");
    for (i, (k, v)) in pairs.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        json_escape_into(k, &mut out);
        out.push_str(": ");
        json_escape_into(v, &mut out);
    }
    out.push('}');
    out
}

// ---------- Arrow cell readers (mirror build_arrays dtypes) ----------

/// f64 list column (ms2_mzs / ms2_normalized_intensities): Double/Float/Int64
/// items; null rows become empty (documented deviation, see header).
fn list_f64(col: &dyn Array, row: usize) -> Vec<f64> {
    use arrow_array::types::*;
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
            .unwrap_or_else(|| panic!("slimbuild: ms2 list items must be float/int, got {}", list.values().data_type()))
    } else if let Some(list) = col.as_any().downcast_ref::<LargeListArray>() {
        if list.is_null(row) {
            return Vec::new();
        }
        let lo = list.value_offsets()[row] as usize;
        let hi = list.value_offsets()[row + 1] as usize;
        f64_from(list.values().as_ref(), lo, hi)
            .unwrap_or_else(|| panic!("slimbuild: ms2 large-list items must be float/int, got {}", list.values().data_type()))
    } else {
        panic!("slimbuild: ms2 column must be List/LargeList, got {}", col.data_type());
    }
}

/// One parsed CE item: Double/Float/Int (as f64), Utf8 (float(x) semantics:
/// unparseable skipped), mirroring ce_single's per-item step.
fn ce_item_f64(values: &dyn Array, i: usize) -> Option<f64> {
    if values.is_null(i) {
        return None;
    }
    if let Some(a) = values.as_any().downcast_ref::<Float64Array>() {
        let v = a.value(i);
        return if v == v { Some(v) } else { None };
    }
    if let Some(a) = values.as_any().downcast_ref::<Float32Array>() {
        let v = a.value(i) as f64;
        return if v == v { Some(v) } else { None };
    }
    if let Some(a) = values.as_any().downcast_ref::<Int64Array>() {
        return Some(a.value(i) as f64);
    }
    if let Some(a) = values.as_any().downcast_ref::<Int32Array>() {
        return Some(a.value(i) as f64);
    }
    if let Some(a) = values.as_any().downcast_ref::<StringArray>() {
        return a.value(i).parse::<f64>().ok().filter(|v| *v == *v);
    }
    if let Some(a) = values.as_any().downcast_ref::<LargeStringArray>() {
        return a.value(i).parse::<f64>().ok().filter(|v| *v == *v);
    }
    panic!("slimbuild: CE items must be float/int/utf8, got {}", values.data_type());
}

/// CE column: List (per-item parse, unique, len==1 wins) or scalar
/// (parse-or-None); missing column/null == None. Mirrors ce_single exactly.
fn ce_single_row(col: Option<&dyn Array>, row: usize) -> Option<f64> {
    let col = match col {
        Some(c) => c,
        None => return None,
    };
    if col.as_any().is::<ListArray>() || col.as_any().is::<LargeListArray>() {
        let mut vals: Vec<f64> = Vec::new();
        if col.as_any().is::<ListArray>() {
            let list = col.as_any().downcast_ref::<ListArray>().unwrap();
            if list.is_null(row) {
                return None;
            }
            let lo = list.value_offsets()[row] as usize;
            let hi = list.value_offsets()[row + 1] as usize;
            for i in lo..hi {
                if let Some(v) = ce_item_f64(list.values().as_ref(), i) {
                    vals.push(v);
                }
            }
        } else {
            let list = col.as_any().downcast_ref::<LargeListArray>().unwrap();
            if list.is_null(row) {
                return None;
            }
            let lo = list.value_offsets()[row] as usize;
            let hi = list.value_offsets()[row + 1] as usize;
            for i in lo..hi {
                if let Some(v) = ce_item_f64(list.values().as_ref(), i) {
                    vals.push(v);
                }
            }
        }
        // set semantics: -0.0 and 0.0 are the same element
        for v in vals.iter_mut() {
            if *v == 0.0 {
                *v = 0.0;
            }
        }
        vals.sort_by(|a, b| a.partial_cmp(b).unwrap());
        vals.dedup();
        if vals.len() == 1 {
            Some(vals[0])
        } else {
            None
        }
    } else if col.as_any().is::<Float64Array>() {
        let a = col.as_any().downcast_ref::<Float64Array>().unwrap();
        if a.is_null(row) {
            None
        } else {
            let v = a.value(row);
            if v == v { Some(v) } else { None }
        }
    } else if col.as_any().is::<Float32Array>() {
        let a = col.as_any().downcast_ref::<Float32Array>().unwrap();
        if a.is_null(row) {
            None
        } else {
            let v = a.value(row) as f64;
            if v == v { Some(v) } else { None }
        }
    } else if col.as_any().is::<Int64Array>() {
        let a = col.as_any().downcast_ref::<Int64Array>().unwrap();
        if a.is_null(row) { None } else { Some(a.value(row) as f64) }
    } else if col.as_any().is::<Int32Array>() {
        let a = col.as_any().downcast_ref::<Int32Array>().unwrap();
        if a.is_null(row) { None } else { Some(a.value(row) as f64) }
    } else if col.as_any().is::<StringArray>() {
        let a = col.as_any().downcast_ref::<StringArray>().unwrap();
        if a.is_null(row) {
            None
        } else {
            a.value(row).parse::<f64>().ok().filter(|v| *v == *v)
        }
    } else if col.as_any().is::<LargeStringArray>() {
        let a = col.as_any().downcast_ref::<LargeStringArray>().unwrap();
        if a.is_null(row) {
            None
        } else {
            a.value(row).parse::<f64>().ok().filter(|v| *v == *v)
        }
    } else {
        // all-null column (pyarrow NullType): None for every row.
        assert!(
            matches!(col.data_type(), DataType::Null),
            "slimbuild: CE column must be list/scalar float/int/utf8, got {}",
            col.data_type()
        );
        None
    }
}

fn str_at(col: &dyn Array, row: usize, name: &str, nullable_none: bool) -> String {
    // String/LargeString; null adducts/instruments mirror Python str(None).
    if let Some(a) = col.as_any().downcast_ref::<StringArray>() {
        if a.is_null(row) {
            if nullable_none {
                return "None".to_string();
            }
            panic!("slimbuild: null {} at row {}", name, row);
        }
        return a.value(row).to_string();
    }
    if let Some(a) = col.as_any().downcast_ref::<LargeStringArray>() {
        if a.is_null(row) {
            if nullable_none {
                return "None".to_string();
            }
            panic!("slimbuild: null {} at row {}", name, row);
        }
        return a.value(row).to_string();
    }
    panic!("slimbuild: {} column must be utf8, got {}", name, col.data_type());
}

// ---------- writer (same files, same order as write_slim) ----------

fn zwrite(dir: &Path, files: &mut Vec<(String, String)>, name: &str, raw: &[u8]) {
    use std::io::Write;
    // Pledge the source size so the frame header carries content size —
    // the Python loader/test use single-shot zstd.decompress, which needs it
    // (rust frames without it fail "could not determine content size").
    let mut enc = zstd::Encoder::new(Vec::new(), ZSTD_LEVEL).expect("slimbuild: zstd encoder");
    enc.set_pledged_src_size(Some(raw.len() as u64)).ok();
    enc.write_all(raw).expect("slimbuild: zstd encode failed");
    let enc = enc.finish().expect("slimbuild: zstd finish failed");
    let mut f = File::create(dir.join(name)).unwrap_or_else(|e| panic!("slimbuild: create {}: {}", name, e));
    f.write_all(&enc).unwrap_or_else(|e| panic!("slimbuild: write {}: {}", name, e));
    files.push((name.to_string(), format!("{:x}", Sha256::digest(&enc))));
}

/// Plain (uncompressed) writer — the .json tables ship raw, exactly like
/// write_slim (the loader json.loads them; compressed .json would crash it).
fn write_plain(dir: &Path, files: &mut Vec<(String, String)>, name: &str, raw: &[u8]) {
    std::fs::write(dir.join(name), raw).unwrap_or_else(|e| panic!("slimbuild: write {}: {}", name, e));
    files.push((name.to_string(), format!("{:x}", Sha256::digest(raw))));
}

fn le_bytes_f64(x: &[f64]) -> Vec<u8> {
    let mut b = Vec::with_capacity(x.len() * 8);
    for v in x {
        b.extend_from_slice(&v.to_le_bytes());
    }
    b
}

fn le_bytes_i32(x: &[i32]) -> Vec<u8> {
    let mut b = Vec::with_capacity(x.len() * 4);
    for v in x {
        b.extend_from_slice(&v.to_le_bytes());
    }
    b
}

/// Entry point: `binvec build-slim --train P --out D`.
pub fn build_slim_main(train: &str, out: &str) {
    let t0 = std::time::Instant::now();
    hb(&t0, "start", &format!("train={}", train));
    let meta = std::fs::metadata(train).unwrap_or_else(|e| panic!("slimbuild: stat {}: {}", train, e));
    let file = File::open(train).unwrap_or_else(|e| panic!("slimbuild: open {}: {}", train, e));
    let builder = ParquetRecordBatchReaderBuilder::try_new(file).expect("slimbuild: parquet open");
    let total = builder.metadata().file_metadata().num_rows() as usize;
    hb(&t0, "parquet_open", &format!("rows={}", total));
    let reader = builder.with_batch_size(BATCH).build().expect("slimbuild: reader");

    // Accumulators (same roles as build_arrays locals).
    let mut keys: Vec<String> = Vec::new();
    let mut key_index: HashMap<String, usize> = HashMap::new();
    let mut smile_of: Vec<(String, String)> = Vec::new(); // insertion-ordered pairs
    let mut key_idx: Vec<i32> = Vec::with_capacity(total);
    let mut key_inst_first: Vec<usize> = Vec::new(); // row index per key (instrument resolved later)
    let mut key_first: Vec<i32> = Vec::new();
    let mut prec: Vec<f64> = Vec::with_capacity(total);
    let mut adduct_rows: Vec<String> = Vec::with_capacity(total);
    let mut inst_rows: Vec<String> = Vec::with_capacity(total);
    let mut ce: Vec<f64> = Vec::with_capacity(total);
    let mut mz_off: Vec<i64> = Vec::with_capacity(total + 1);
    mz_off.push(0);
    let mut mz_all: Vec<f64> = Vec::new();
    let mut int_all: Vec<f64> = Vec::new();
    let mut rows_done: usize = 0;

    for maybe_batch in reader {
        let batch = maybe_batch.expect("slimbuild: read batch");
        let schema = batch.schema();
        let col = |name: &str| -> Option<usize> { schema.index_of(name).ok() };
        let i_key = col("inchikey14").expect("slimbuild: missing inchikey14");
        let i_smi = col("normalized_smiles").expect("slimbuild: missing normalized_smiles");
        let i_prec = col("precursor_mz").expect("slimbuild: missing precursor_mz");
        let i_ad = col("adduct").expect("slimbuild: missing adduct");
        let i_inst = col("instrument_type").expect("slimbuild: missing instrument_type");
        let i_mz = col("ms2_mzs").expect("slimbuild: missing ms2_mzs");
        let i_int = col("ms2_normalized_intensities").expect("slimbuild: missing ms2_normalized_intensities");
        let i_ce = col("collision_energy_ev");
        let c_key = batch.column(i_key).as_ref();
        let c_smi = batch.column(i_smi).as_ref();
        let c_ad = batch.column(i_ad).as_ref();
        let c_inst = batch.column(i_inst).as_ref();
        let c_mz = batch.column(i_mz).as_ref();
        let c_int = batch.column(i_int).as_ref();
        let c_ce: Option<&dyn Array> = i_ce.map(|i| batch.column(i).as_ref());
        // precursor column type: Float64 normally; accept Float32/Int64 too.
        let c_prec = batch.column(i_prec).as_ref();

        for r in 0..batch.num_rows() {
            let k = str_at(c_key, r, "inchikey14", false);
            let smi = str_at(c_smi, r, "normalized_smiles", false);
            let prec_v: f64 = if let Some(a) = c_prec.as_any().downcast_ref::<Float64Array>() {
                if a.is_null(r) { f64::NAN } else { a.value(r) }
            } else if let Some(a) = c_prec.as_any().downcast_ref::<Float32Array>() {
                if a.is_null(r) { f64::NAN } else { a.value(r) as f64 }
            } else if let Some(a) = c_prec.as_any().downcast_ref::<Int64Array>() {
                if a.is_null(r) { f64::NAN } else { a.value(r) as f64 }
            } else {
                panic!("slimbuild: precursor_mz must be float, got {}", c_prec.data_type());
            };
            let m = list_f64(c_mz, r);
            let v = list_f64(c_int, r);
            assert!(m.len() == v.len(), "slimbuild: row {}: m/z/int len mismatch", rows_done + r);
            let ce_v = ce_single_row(c_ce, r).unwrap_or(f64::NAN);

            let j: usize = match key_index.get(&k) {
                Some(&j) => j,
                None => {
                    let j = keys.len();
                    key_index.insert(k.clone(), j);
                    keys.push(k.clone());
                    smile_of.push((k.clone(), smi.clone()));
                    key_inst_first.push(rows_done + r);
                    key_first.push((rows_done + r) as i32);
                    j
                }
            };
            key_idx.push(j as i32);
            prec.push(prec_v);
            adduct_rows.push(str_at(c_ad, r, "adduct", true));
            inst_rows.push(str_at(c_inst, r, "instrument_type", true));
            ce.push(ce_v);
            mz_all.extend_from_slice(&m);
            int_all.extend_from_slice(&v);
            mz_off.push(mz_all.len() as i64);
        }
        rows_done += batch.num_rows();
        hb(&t0, "batches", &format!("rows={}/{} keys={} mz_values={}", rows_done, total, keys.len(), mz_all.len()));
    }
    assert!(rows_done == total, "slimbuild: row count {} != footer {}", rows_done, total);
    hb(&t0, "arrays_built", &format!("rows={} keys={} mz_values={}", rows_done, keys.len(), mz_all.len()));

    // Enum tables: sorted(set) exactly like Python.
    let mut adducts = adduct_rows.clone();
    adducts.sort();
    adducts.dedup();
    let mut instruments = inst_rows.clone();
    instruments.sort();
    instruments.dedup();
    let ad_of: HashMap<&str, u8> = adducts.iter().enumerate().map(|(i, a)| (a.as_str(), i as u8)).collect();
    let in_of: HashMap<&str, u8> = instruments.iter().enumerate().map(|(i, a)| (a.as_str(), i as u8)).collect();
    assert!(adducts.len() <= 256 && instruments.len() <= 256, "slimbuild: enum overflow");
    let ad: Vec<u8> = adduct_rows.iter().map(|a| ad_of[a.as_str()]).collect();
    let inst: Vec<u8> = inst_rows.iter().map(|a| in_of[a.as_str()]).collect();
    let key_inst: Vec<i32> = key_inst_first.iter().map(|&r| in_of[inst_rows[r].as_str()] as i32).collect();

    // Neutrals in-process (same structs grouping + median, no JSON round trip).
    let kidx_us: Vec<usize> = key_idx.iter().map(|&v| v as usize).collect();
    let neutrals = compute_neutrals(keys.len(), &kidx_us, &prec, &adduct_rows);
    hb(&t0, "neutrals_done", &format!("keys={}", keys.len()));
    let neutrals_f64: Vec<f64> = neutrals.iter().map(|o| o.unwrap_or(f64::NAN)).collect();

    // Write files in write_slim order.
    let dir = Path::new(out);
    std::fs::create_dir_all(dir).unwrap_or_else(|e| panic!("slimbuild: mkdir {}: {}", out, e));
    let mut files: Vec<(String, String)> = Vec::new();
    zwrite(dir, &mut files, "key_idx.int32.zst", &le_bytes_i32(&key_idx));
    zwrite(dir, &mut files, "prec.f64.zst", &le_bytes_f64(&prec));
    zwrite(dir, &mut files, "adduct.u8.zst", &ad);
    zwrite(dir, &mut files, "inst.u8.zst", &inst);
    {
        let mut b = Vec::with_capacity(mz_off.len() * 8);
        for v in &mz_off {
            b.extend_from_slice(&v.to_le_bytes());
        }
        zwrite(dir, &mut files, "mz_off.int64.zst", &b);
    }
    // enc_deltas_f64 / enc_raw_f64 already return complete zstd frames
    // (twins of build_slim's compressed enc_* outputs, which write_slim
    // stores raw). zwrite would compress a frame into a frame — the latent
    // double-compress the parity debugger caught. Plain-write them.
    write_plain(dir, &mut files, "mz_data.zst", &slim::enc_deltas_f64(&mz_all));
    write_plain(dir, &mut files, "int_data.zst", &slim::enc_raw_f64(&int_all));
    zwrite(dir, &mut files, "ce.f64.zst", &le_bytes_f64(&ce));
    zwrite(dir, &mut files, "key_inst.int32.zst", &le_bytes_i32(&key_inst));
    zwrite(dir, &mut files, "key_first.int32.zst", &le_bytes_i32(&key_first));
    zwrite(dir, &mut files, "neutrals.f64.zst", &le_bytes_f64(&neutrals_f64));
    // .json tables ship PLAIN (loader json.loads them; never zstd).
    write_plain(dir, &mut files, "keys.json", json_str_list(&keys).as_bytes());
    write_plain(dir, &mut files, "smiles.json", json_str_map(&smile_of).as_bytes());
    write_plain(dir, &mut files, "adducts.json", json_str_list(&adducts).as_bytes());
    write_plain(dir, &mut files, "instruments.json", json_str_list(&instruments).as_bytes());

    // Manifest: same key order as write_slim; source.mtime is host-specific
    // (excluded from byte-compare by the gate — see header).
    let mtime_f64: f64 = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_secs_f64())
        .unwrap_or(-1.0);
    let mut man = String::new();
    man.push_str(&format!(
        "{{\"rows\": {}, \"keys\": {}, \"codec\": \"{}\", \"mz_values\": {}, \"files\": {{",
        rows_done,
        keys.len(),
        CODEC,
        mz_all.len()
    ));
    for (i, (name, sha)) in files.iter().enumerate() {
        if i > 0 {
            man.push_str(", ");
        }
        json_escape_into(name, &mut man);
        man.push_str(": ");
        json_escape_into(sha, &mut man);
    }
    man.push_str(&format!(
        "}}, \"source\": {{\"bytes\": {}, \"mtime\": {}}}}}",
        meta.len(),
        mtime_f64
    ));
    std::fs::write(dir.join("manifest.json"), man.as_bytes()).expect("slimbuild: write manifest");
    assert!(CODEC == slim::CODEC, "slimbuild codec drift");
    let total_bytes: u64 = files
        .iter()
        .map(|(n, _)| std::fs::metadata(dir.join(n)).map(|m| m.len()).unwrap_or(0))
        .sum::<u64>()
        + std::fs::metadata(dir.join("manifest.json")).map(|m| m.len()).unwrap_or(0);
    hb(&t0, "slim_written", &format!("out={} bytes={}", out, total_bytes));
    println!(
        "{{\"rows\": {}, \"keys\": {}, \"slim_bytes\": {}, \"source_bytes\": {}}}",
        rows_done,
        keys.len(),
        total_bytes,
        meta.len()
    );
}

// ---------- R3 pool-table emission (byte-twin of scripts/pool_build.py) ----------

/// Monoisotopic element masses (must equal input_plugs.MONO exactly).
const MONO: &[(&str, f64)] = &[
    ("C", 12.0),
    ("H", 1.00782503223),
    ("N", 14.00307400443),
    ("O", 15.99491461957),
    ("S", 31.9720711744),
    ("P", 30.9737619985),
    ("F", 18.99840316273),
    ("Cl", 34.968852682),
    ("Br", 78.9183376),
    ("I", 126.9044719),
    ("Na", 22.9897692809),
    ("K", 38.9637074864),
];

fn mono_lookup(el: &str) -> Option<f64> {
    MONO.iter().find(|(e, _)| *e == el).map(|(_, m)| *m)
}

/// Monoisotopic mass of a formula string; None on empty/unknown (callers map
/// to NaN/open). Tokenizer replicates re.findall(r"([A-Z][a-z]?)(\d*)")
/// scan order; the sum is token-order f64, bit-identical to formula_mass.
fn formula_mass_f64(formula: &str) -> Option<f64> {
    let b = formula.as_bytes();
    let mut total = 0.0;
    let mut n = 0usize;
    let mut i = 0;
    while i < b.len() {
        if !b[i].is_ascii_uppercase() {
            i += 1;
            continue;
        }
        let mut el = String::from(b[i] as char);
        i += 1;
        if i < b.len() && b[i].is_ascii_lowercase() {
            el.push(b[i] as char);
            i += 1;
        }
        let start = i;
        while i < b.len() && b[i].is_ascii_digit() {
            i += 1;
        }
        let count: f64 = if start == i {
            1.0
        } else {
            match std::str::from_utf8(&b[start..i]).unwrap().parse::<f64>() {
                Ok(v) if v.is_finite() => v,
                _ => return None,
            }
        };
        total += mono_lookup(&el)? * count;
        n += 1;
    }
    if n == 0 {
        None
    } else {
        Some(total)
    }
}

/// pool_manifest.json byte-twin of pool_build.write_pool (indent=2 shape).
fn json_pool_manifest(n_keys: usize, files: &[(String, String)]) -> String {
    let mut s = String::from("{\n");
    s.push_str(&format!("  \"keys\": {},\n", n_keys));
    s.push_str("  \"codec\": \"f64le+zstd3\",\n");
    s.push_str("  \"files\": {\n");
    for (i, (name, sha)) in files.iter().enumerate() {
        s.push_str("    ");
        json_escape_into(name, &mut s);
        s.push_str(": ");
        json_escape_into(sha, &mut s);
        if i + 1 < files.len() {
            s.push(',');
        }
        s.push('\n');
    }
    s.push_str("  },\n");
    s.push_str("  \"note\": \"R1 pool table: train-first key universe + first smiles + monoisotopic mass (NaN = unknown). No scoring use (R2).\"\n");
    s.push('}');
    s
}

/// R3: emit pool_keys.json / pool_smiles.json / pool_formula.f64.zst /
/// pool_manifest.json into a slim dir (train store files untouched).
/// train_keys_json: JSON array of key14 (slim keys.json order = first-seen);
/// missing/unreadable => coconut-only (mirrors _train_keys_ordered fallback).
/// tsv: COCONUT pool file, plain or .gz (magic sniffed), 3-col key14/formula/smiles.
/// slim_smiles: optional JSON key->smiles map filling train keys missing from
/// COCONUT (default: <out>/smiles.json when present).
pub fn build_pool_main(
    tsv: &str,
    train_keys_json: &str,
    slim_smiles_json: Option<&str>,
    out: &str,
) {
    use std::io::Read;
    let t0 = std::time::Instant::now();
    hb(&t0, "start", &format!("tsv={}", tsv));
    let raw =
        std::fs::read(tsv).unwrap_or_else(|e| panic!("build-pool: read {}: {}", tsv, e));
    let text: String = if raw.len() >= 2 && raw[0] == 0x1f && raw[1] == 0x8b {
        let mut s = String::new();
        flate2::read::GzDecoder::new(&raw[..])
            .read_to_string(&mut s)
            .expect("build-pool: gunzip");
        s
    } else {
        String::from_utf8(raw).expect("build-pool: tsv not UTF-8")
    };
    // First-wins dedupe on truncated key14 (mirrors parse_pool_lines).
    let mut coconut_keys: Vec<String> = Vec::new();
    let mut coconut_formula: std::collections::HashMap<String, String> =
        std::collections::HashMap::new();
    let mut coconut_smiles: std::collections::HashMap<String, String> =
        std::collections::HashMap::new();
    let mut rows: usize = 0;
    let mut bad: usize = 0;
    for line in text.lines() {
        let parts: Vec<&str> = line.split('\t').collect();
        if parts.len() != 3 || parts[0].is_empty() {
            bad += 1;
            continue;
        }
        let k: String = parts[0].chars().take(14).collect();
        if coconut_formula.contains_key(&k) {
            rows += 1;
            continue;
        }
        coconut_formula.insert(k.clone(), parts[1].to_string());
        coconut_smiles.insert(k.clone(), parts[2].to_string());
        coconut_keys.push(k);
        rows += 1;
    }
    hb(
        &t0,
        "tsv_parsed",
        &format!("rows={} bad={} keys={}", rows, bad, coconut_keys.len()),
    );
    // Train-first order (mirrors order_pool_keys).
    let tkeys: Vec<String> = std::fs::read(train_keys_json)
        .ok()
        .and_then(|b| serde_json::from_slice::<Vec<String>>(&b).ok())
        .unwrap_or_default();
    let mut seen: std::collections::HashSet<String> = std::collections::HashSet::new();
    let mut pool_keys: Vec<String> = Vec::new();
    for k in tkeys.iter().chain(coconut_keys.iter()) {
        if k.is_empty() || seen.contains(k) {
            continue;
        }
        seen.insert(k.clone());
        pool_keys.push(k.clone());
    }
    // Smiles: COCONUT first-wins, slim fills train keys missing from COCONUT.
    let mut sm: std::collections::HashMap<String, String> = coconut_smiles;
    let mut slim_sm: std::collections::HashMap<String, String> =
        std::collections::HashMap::new();
    let default_smiles = std::path::Path::new(out).join("smiles.json");
    let sm_path: Option<std::path::PathBuf> = match slim_smiles_json {
        Some(p) => Some(std::path::PathBuf::from(p)),
        None => {
            if default_smiles.is_file() {
                Some(default_smiles)
            } else {
                None
            }
        }
    };
    if let Some(p) = sm_path {
        if let Ok(b) = std::fs::read(&p) {
            if let Ok(m) =
                serde_json::from_slice::<std::collections::HashMap<String, String>>(&b)
            {
                slim_sm = m;
            }
        }
    }
    for (k, v) in slim_sm {
        sm.entry(k).or_insert(v);
    }
    // Masses: COCONUT-formula-only lookup (train keys unmapped => NaN),
    // one computation per unique formula (mirrors pool_masses).
    let mut uniq: std::collections::HashMap<String, Option<f64>> =
        std::collections::HashMap::new();
    for k in &pool_keys {
        if let Some(f) = coconut_formula.get(k) {
            if !f.is_empty() && !uniq.contains_key(f) {
                uniq.insert(f.clone(), formula_mass_f64(f));
            }
        }
    }
    let masses: Vec<f64> = pool_keys
        .iter()
        .map(|k| match coconut_formula.get(k) {
            Some(f) if !f.is_empty() => uniq.get(f).copied().flatten().unwrap_or(f64::NAN),
            _ => f64::NAN,
        })
        .collect();
    // Write (train store files untouched; JSONs byte-twin, zst decode-equal).
    let dir = Path::new(out);
    std::fs::create_dir_all(dir)
        .unwrap_or_else(|e| panic!("build-pool: mkdir {}: {}", out, e));
    let mut files: Vec<(String, String)> = Vec::new();
    write_plain(
        dir,
        &mut files,
        "pool_keys.json",
        json_str_list(&pool_keys).as_bytes(),
    );
    let sm_pairs: Vec<(String, String)> = pool_keys
        .iter()
        .map(|k| (k.clone(), sm.get(k).cloned().unwrap_or_default()))
        .collect();
    write_plain(
        dir,
        &mut files,
        "pool_smiles.json",
        json_str_map(&sm_pairs).as_bytes(),
    );
    zwrite(dir, &mut files, "pool_formula.f64.zst", &le_bytes_f64(&masses));
    let man = json_pool_manifest(pool_keys.len(), &files);
    std::fs::write(dir.join("pool_manifest.json"), man.as_bytes())
        .unwrap_or_else(|e| panic!("build-pool: write manifest: {}", e));
    let total_bytes: u64 = files
        .iter()
        .map(|(n, _)| std::fs::metadata(dir.join(n)).map(|m| m.len()).unwrap_or(0))
        .sum::<u64>()
        + std::fs::metadata(dir.join("pool_manifest.json"))
            .map(|m| m.len())
            .unwrap_or(0);
    hb(&t0, "pool_written", &format!("out={} bytes={}", out, total_bytes));
    println!(
        "{{\"pool_keys\": {}, \"pool_rows\": {}, \"pool_bad\": {}, \"pool_bytes\": {}}}",
        pool_keys.len(),
        rows,
        bad,
        total_bytes
    );
}

#[cfg(test)]
mod pool_tests {
    use super::*;

    #[test]
    fn mono_glucose_water_bit_exact() {
        // cross-checks vs input_plugs.formula_mass (JS-double reference values).
        let g = formula_mass_f64("C6H12O6").expect("glucose parses");
        assert_eq!(g.to_bits(), 180.06338810418f64.to_bits());
        let w = formula_mass_f64("H2O").expect("water parses");
        assert_eq!(w.to_bits(), 18.01056468403f64.to_bits());
        assert!(formula_mass_f64("XYZ-NOPE").is_none());
        assert!(formula_mass_f64("").is_none());
        assert!(formula_mass_f64("h2o").is_none());
    }

    #[test]
    fn mono_tokenizer_mirrors_findall() {
        // "CCl4" = C + Cl4 (two-letter element wins); "NaCl" = Na + Cl.
        let a = formula_mass_f64("CCl4").expect("parses");
        let b = 12.0 + 34.968852682 * 4.0;
        assert_eq!(a.to_bits(), b.to_bits());
        let c = formula_mass_f64("NaCl").expect("parses");
        let d = 22.9897692809 + 34.968852682;
        assert_eq!(c.to_bits(), d.to_bits());
    }

    #[test]
    fn pool_manifest_byte_shape() {
        let got = json_pool_manifest(
            2,
            &[
                ("pool_keys.json".to_string(), "aa".to_string()),
                ("pool_smiles.json".to_string(), "bb".to_string()),
            ],
        );
        let want = "{\n  \"keys\": 2,\n  \"codec\": \"f64le+zstd3\",\n  \"files\": {\n    \"pool_keys.json\": \"aa\",\n    \"pool_smiles.json\": \"bb\"\n  },\n  \"note\": \"R1 pool table: train-first key universe + first smiles + monoisotopic mass (NaN = unknown). No scoring use (R2).\"\n}";
        assert_eq!(got, want);
    }
}
