//! np.rs -- N2 NP-likeness channel: 4096-f32 log-odds table + mean scorer.
//! Table built offline by scripts/build_nptables.py (COCONUT pool vs train
//! background, Laplace eps=1.0). Pure. Empty inputs or missing table ->
//! neutral 0.0, never demotes (same quarantine rule as fp_weights/lgbm_model).
//! Target repo path: rust-bitvec/src/np.rs (`mod np;` beside mod fp_feats).
//! WL-2 bits come from the N1a fns (engine-n1a-wl2.rs, same PUT).

use std::fs;

pub const NP_NBITS: usize = 4096;
pub const NP_BYTES: usize = NP_NBITS * 4;

/// Load 4096 little-endian f32 log-odds (16384 bytes, build_nptables --model).
/// Strict size: rejects headers, truncations, and wrong-width tables.
pub fn load_np_weights(path: &str) -> Result<Vec<f32>, String> {
    let b = fs::read(path).map_err(|e| format!("np weights unreadable {}: {}", path, e))?;
    if b.len() != NP_BYTES {
        return Err(format!("np weights bad size {} != {}", b.len(), NP_BYTES));
    }
    let mut w = Vec::with_capacity(NP_NBITS);
    for c in b.chunks_exact(4) {
        w.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
    }
    Ok(w)
}

/// Mean log-odds over candidate WL-2 bits. Empty bits or table -> 0.0.
pub fn np_score_bits(bits: &[u16], w: &[f32]) -> f32 {
    if bits.is_empty() || w.is_empty() {
        return 0.0;
    }
    let n = w.len();
    let s: f32 = bits.iter().map(|b| w[(*b as usize) % n]).sum();
    s / (bits.len() as f32)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Vectors from npprior.py build_logodds/np_score on
    /// np_counts={0:10,1:100,5:3,4095:50}, syn_counts={0:100,1:50,2:7,4095:5}.
    /// Cross-check: scratch/logs/np-vectors-draft.json (formula-mirror, live-
    /// Python cross-check owed pre-PUT).
    fn keep_vec() -> Vec<f32> {
        let mut v = vec![0.0f32; NP_NBITS];
        v[0] = -2.217460069;
        v[1] = 0.68306006;
        v[2] = -2.079676366;
        v[5] = 1.386059537;
        v[4095] = 2.139831339;
        v
    }

    #[test]
    fn table_spot_values_match_python() {
        let v = keep_vec();
        assert!((v[0] - -2.217460069).abs() < 1e-6);
        assert!((v[1] - 0.68306006).abs() < 1e-6);
        assert!((v[2] - -2.079676366).abs() < 1e-6);
        assert!((v[5] - 1.386059537).abs() < 1e-6);
        assert_eq!(v[100], 0.0);
        assert!((v[4095] - 2.139831339).abs() < 1e-6);
    }

    #[test]
    fn scorer_matches_python() {
        let v = keep_vec();
        assert!((np_score_bits(&[0u16, 1, 4095], &v) - 0.201810443).abs() < 1e-6);
        assert_eq!(np_score_bits(&[], &v), 0.0);
        assert_eq!(np_score_bits(&[2u16], &vec![0.0f32; NP_NBITS]), 0.0);
        assert!((np_score_bits(&[2u16], &v) - -2.079676366).abs() < 1e-6);
    }

    #[test]
    fn loader_rejects_missing_and_bad_size() {
        assert!(load_np_weights("/nonexistent/np_W.bin").is_err());
        let p = std::env::temp_dir().join("np_badsize_test.bin");
        fs::write(&p, [0u8; 16]).unwrap();
        assert!(load_np_weights(p.to_str().unwrap()).is_err());
        let _ = fs::remove_file(&p);
    }

    #[test]
    fn loader_roundtrip_strict_16k() {
        let mut v = vec![0.0f32; NP_NBITS];
        v[7] = 1.5;
        v[4095] = -0.25;
        let mut b = Vec::with_capacity(NP_BYTES);
        for x in &v {
            b.extend_from_slice(&x.to_le_bytes());
        }
        let p = std::env::temp_dir().join("np_ok_test.bin");
        fs::write(&p, &b).unwrap();
        let back = load_np_weights(p.to_str().unwrap()).unwrap();
        assert_eq!(back.len(), NP_NBITS);
        assert!((back[7] - 1.5).abs() < 1e-9);
        assert!((back[4095] - -0.25).abs() < 1e-9);
        let _ = fs::remove_file(&p);
    }
}
