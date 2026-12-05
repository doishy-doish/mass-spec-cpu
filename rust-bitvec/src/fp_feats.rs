//! fp_feats.rs — shared spectrum->fingerprint feature contract (v3).
//!
//! Single definition of the INDIM=1561 layout, feature-mask bits, adduct /
//! instrument vocabularies, and the per-spectrum tail math, used by BOTH
//! `train_fp.rs` (key-pooled) and the engine `bin_feats` (single spectrum).
//! The .bin header carries the mask + prune table so every weights file is
//! self-describing: the engine zeroes slots the model didn't train with and
//! compares only kept bits.

pub const FP_NBIN: usize = 1536;
pub const FP_INDIM: usize = 1561;

// Tail slots (absolute indices into the feature vector).
pub const FEAT_PREC: usize = 1536;
pub const FEAT_CE_MED: usize = 1537;
pub const FEAT_CE_KNOWN: usize = 1538;
pub const FEAT_CE_SPREAD: usize = 1539;
pub const FEAT_DEFECT: usize = 1540;
pub const FEAT_COLLIDE: usize = 1541;
pub const FEAT_ADDUCT: usize = 1542; // 17 one-hot: TOP16 + other(16)
pub const FEAT_INST_FAM: usize = 1559;
pub const FEAT_INST_KNOWN: usize = 1560;

// Feature-mask bits (stored in the .bin header).
pub const F_CE: u32 = 1;
pub const F_DEFECT: u32 = 2;
pub const F_ADDUCT: u32 = 4;
pub const F_INST: u32 = 8;
pub const F_V2: u32 = F_CE | F_DEFECT;

// P-In2 vocabulary: top-16 train adducts (audit phase1, 97%+ of rows) + other.
pub const ADDUCT_TOP16: [&str; 16] = [
    "[M+H]+",
    "[M-H]-",
    "[2M+Na]+",
    "[M+Na]+",
    "[2M+H]+",
    "[M+CH2O2-H]-",
    "[2M-H]-",
    "[M+NH4]+",
    "[M+Cl]-",
    "[M-H2O+H]+",
    "[M+K]+",
    "[M]+",
    "[M+C2H4O2-H]-",
    "[M-2H2O+H]+",
    "[M+2H]2+",
    "[2M+Na-2H]-",
];
pub const ADDUCT_OTHER: u8 = 16;
pub const ADDUCT_UNKNOWN: u8 = 17;
pub const N_ADDUCT: usize = 17;

/// Adduct string -> one-hot slot (16 = known-but-rare, 17 = missing/unknown).
pub fn adduct_slot(a: &str) -> u8 {
    let t = a.trim();
    if t.is_empty() || t == "None" || t == "null" {
        return ADDUCT_UNKNOWN;
    }
    for (i, &top) in ADDUCT_TOP16.iter().enumerate() {
        if top == t {
            return i as u8;
        }
    }
    ADDUCT_OTHER
}

/// Instrument string -> family id (0..=7) or 8 = unknown. Lowercase-contains
/// match on normalized families (audit: 83 raw strings).
pub fn inst_fam_id(s: &str) -> u8 {
    let t = s.trim().to_lowercase().replace([' ', '-', '_'], "");
    if t.is_empty() || t == "none" || t == "null" {
        return 8;
    }
    if t.contains("timstof") {
        return 0;
    }
    if t.contains("orbitrap") {
        return 1;
    }
    if t.contains("qtof") {
        return 2;
    }
    if t.contains("itft") {
        return 4;
    }
    if t.contains("qft") {
        return 3;
    }
    if t.contains("qq") {
        return 5;
    }
    if t.contains("tof") {
        return 6;
    }
    8
}

/// Family id -> (fam/8 | -1 sentinel, known 1/0) feature pair.
pub fn inst_feat(fam: u8) -> (f32, f32) {
    if fam > 7 {
        (-1.0, 0.0)
    } else {
        (fam as f32 / 8.0, 1.0)
    }
}

/// CE tail from pooled (train) or single (engine) known values:
/// [median/100 | -1, known_frac, spread/100].
pub fn ce_tail(ces: &[f32], known_frac: f32) -> [f32; 3] {
    if ces.is_empty() {
        return [-1.0, known_frac.min(1.0).max(0.0), 0.0];
    }
    let mut s = ces.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let med = if s.len() % 2 == 1 {
        s[s.len() / 2]
    } else {
        (s[s.len() / 2 - 1] + s[s.len() / 2]) * 0.5
    };
    let spread = if s.len() >= 2 {
        s[s.len() - 1] - s[0]
    } else {
        0.0
    };
    [med / 100.0, known_frac.min(1.0).max(0.0), spread / 100.0]
}

/// (wmean |mass defect|, collided-peak fraction) over peaks in range with
/// positive weight. `w` is already sqrt-scaled on both sides (clean stores
/// sqrt; train_fp.rs sqrts raw once) — same formula, same guards as the bins.
pub fn defect_collide(mz: &[f64], w: &[f64]) -> (f32, f32) {
    let mut wsum = 0.0f64;
    let mut wdsum = 0.0f64;
    let mut seen = [0u8; FP_NBIN];
    let mut collided = 0usize;
    let mut total = 0usize;
    for (&m, &ww) in mz.iter().zip(w.iter()) {
        if !(m >= 0.0) || m >= FP_NBIN as f64 || !(ww > 0.0) {
            continue;
        }
        total += 1;
        let frac = m - m.floor();
        let d = frac.min(1.0 - frac);
        wsum += ww;
        wdsum += ww * d;
        let b = m as usize;
        if seen[b] == 1 {
            collided += 1;
        } else {
            seen[b] = 1;
        }
    }
    let defect = if wsum > 0.0 {
        (wdsum / wsum) as f32
    } else {
        0.0
    };
    let collide = if total > 0 {
        collided as f32 / total as f32
    } else {
        0.0
    };
    (defect, collide)
}

// P-Out3 auxiliary target vocabulary: 10 named elements + other bucket.
pub const FORMULA_AUX_N: usize = 11;
pub const FORMULA_AUX_ELEMS: [&str; 10] =
    ["C", "H", "N", "O", "P", "S", "F", "Cl", "Br", "I"];

/// Element symbol -> aux-target index (10 = other/unlisted).
pub fn aux_index(el: &str) -> usize {
    for (i, &e) in FORMULA_AUX_ELEMS.iter().enumerate() {
        if e == el {
            return i;
        }
    }
    10
}

#[cfg(test)]
mod fp_feats_tests {
    use super::*;

    #[test]
    fn layout_consts_cover_full_dim() {
        assert_eq!(FEAT_PREC, 1536);
        assert_eq!(FEAT_ADDUCT, 1542);
        assert_eq!(FEAT_ADDUCT + N_ADDUCT, FEAT_INST_FAM);
        assert_eq!(FEAT_INST_KNOWN + 1, FP_INDIM);
        assert_eq!(F_V2, 3);
    }

    #[test]
    fn adduct_slots_top_other_unknown() {
        assert_eq!(adduct_slot("[M+H]+"), 0);
        assert_eq!(adduct_slot("[M-H]-"), 1);
        assert_eq!(adduct_slot("[M+Na]+"), 3);
        assert_eq!(adduct_slot("[2M+Na-2H]-"), 15);
        assert_eq!(adduct_slot("[M+Cu]+"), ADDUCT_OTHER);
        assert_eq!(adduct_slot(""), ADDUCT_UNKNOWN);
        assert_eq!(adduct_slot("None"), ADDUCT_UNKNOWN);
    }

    #[test]
    fn inst_families_normalize() {
        assert_eq!(inst_fam_id("timsTOF"), 0);
        assert_eq!(inst_fam_id("LC-ESI-QTOF"), 2);
        assert_eq!(inst_fam_id("qTof"), 2);
        assert_eq!(inst_fam_id("Orbitrap"), 1);
        assert_eq!(inst_fam_id("orbitrap"), 1);
        assert_eq!(inst_fam_id("ESI-QFT"), 3);
        assert_eq!(inst_fam_id("LC-ESI-ITFT"), 4);
        assert_eq!(inst_fam_id("QQ"), 5);
        assert_eq!(inst_fam_id("ToF"), 6);
        assert_eq!(inst_fam_id(""), 8);
        assert_eq!(inst_fam_id("null"), 8);
        assert_eq!(inst_fam_id("WhizBang-9000"), 8);
        assert_eq!(inst_feat(0), (0.0, 1.0));
        assert_eq!(inst_feat(8), (-1.0, 0.0));
    }

    #[test]
    fn ce_tail_matches_pool_math() {
        assert_eq!(ce_tail(&[], 0.0), [-1.0, 0.0, 0.0]);
        assert_eq!(ce_tail(&[40.0], 1.0), [0.4, 1.0, 0.0]);
        assert_eq!(ce_tail(&[20.0, 60.0], 0.5), [0.4, 0.5, 0.4]);
    }

    #[test]
    fn defect_collide_matches_key_math() {
        // 100.0 (defect 0) + 100.4 (defect 0.4), w 1.0/0.25:
        // (0 + 0.25*0.4)/1.25 = 0.08; bins 100,100 -> 1/2 collided.
        // 2000.5 out of range, skipped exactly like the bin loop.
        let (d, c) = defect_collide(&[100.0, 100.4, 2000.5], &[1.0, 0.25, 1.0]);
        assert!((d - 0.08).abs() < 1e-6, "defect {}", d);
        assert!((c - 0.5).abs() < 1e-6, "collide {}", c);
        assert_eq!(defect_collide(&[], &[]), (0.0, 0.0));
    }

    #[test]
    fn aux_index_names_and_other() {
        assert_eq!(aux_index("C"), 0);
        assert_eq!(aux_index("Cl"), 7);
        assert_eq!(aux_index("I"), 9);
        assert_eq!(aux_index("Se"), 10);
    }
}
