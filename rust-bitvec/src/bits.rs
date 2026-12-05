//! bits — compression-flavored measurement in Rust (trilogy, concrete).
//!
//! The lesson: rank predictors in bits, same compressor for every
//! comparison, honest model+data accounting. Pure fns, deterministic,
//! std + zstd only (zstd is already a binvec dependency). No Python backup
//! of this math (A3). Bench-gated per A9.

/// Shannon entropy of a byte string, in bits per byte.
pub fn shannon_bpb(data: &[u8]) -> f64 {
    if data.is_empty() {
        return 0.0;
    }
    let mut counts = [0u64; 256];
    for &b in data {
        counts[b as usize] += 1;
    }
    let n = data.len() as f64;
    let mut h = 0.0;
    for &c in counts.iter() {
        if c > 0 {
            let p = c as f64 / n;
            h -= p * p.log2();
        }
    }
    h
}

/// Optimal prefix-free (Huffman) total encoded length in bits for `data`'s
/// own empirical distribution — the Part-1 splitting tree made concrete:
/// common bytes get short codes, rare bytes long ones.
pub fn huffman_total_bits(data: &[u8]) -> u64 {
    if data.is_empty() {
        return 0;
    }
    let mut counts = [0u64; 256];
    for &b in data {
        counts[b as usize] += 1;
    }
    let mut heap = std::collections::BinaryHeap::new();
    for &c in counts.iter() {
        if c > 0 {
            heap.push(std::cmp::Reverse(c));
        }
    }
    if heap.len() == 1 {
        return data.len() as u64; // one symbol: 1 bit each by convention
    }
    let mut total = 0u64;
    while heap.len() > 1 {
        let std::cmp::Reverse(a) = heap.pop().unwrap();
        let std::cmp::Reverse(b) = heap.pop().unwrap();
        let s = a + b;
        total += s;
        heap.push(std::cmp::Reverse(s));
    }
    total
}

fn zstd_len(data: &[u8]) -> usize {
    zstd::encode_all(data, 3).map(|v| v.len()).unwrap_or(usize::MAX)
}

/// zstd-backed size in bytes (the shared-compressor yardstick).
pub fn zstd_bytes(data: &[u8]) -> usize {
    zstd_len(data)
}

/// Bits per char of a string under zstd (same compressor every comparison).
pub fn zstd_bpc(s: &str) -> f64 {
    if s.is_empty() {
        return 0.0;
    }
    8.0 * zstd_len(s.as_bytes()) as f64 / s.len() as f64
}

/// Normalized Compression Distance in [0,1] via zstd.
/// Self-distance sits at the frame floor (short strings), never exact 0:
/// compare orderings, never absolutes.
pub fn ncd_bytes(a: &[u8], b: &[u8]) -> f64 {
    let ca = zstd_len(a) as f64;
    let cb = zstd_len(b) as f64;
    let mut ab = Vec::with_capacity(a.len() + 1 + b.len());
    ab.extend_from_slice(a);
    ab.push(b'\n');
    ab.extend_from_slice(b);
    let cab = zstd_len(&ab) as f64;
    ((cab - ca.min(cb)) / ca.max(cb).max(1.0)).clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn entropy_two_even_symbols_is_one() {
        let h = shannon_bpb(b"aabb");
        assert!((h - 1.0).abs() < 1e-9, "h={}", h);
    }

    #[test]
    fn entropy_empty_is_zero() {
        assert_eq!(shannon_bpb(b""), 0.0);
    }

    #[test]
    fn huffman_single_symbol_costs_one_each() {
        assert_eq!(huffman_total_bits(b"aaaa"), 4);
    }

    #[test]
    fn huffman_two_symbols_cost_one_each() {
        assert_eq!(huffman_total_bits(b"aabb"), 4);
    }

    #[test]
    fn huffman_sandwiches_entropy() {
        let d = b"aaabbcdddddddd";
        let ent = shannon_bpb(d) * d.len() as f64;
        let h = huffman_total_bits(d) as f64;
        assert!(h + 1e-9 >= ent, "h={} ent={}", h, ent);
        assert!(h <= ent + d.len() as f64 + 1e-9, "h={} ent={}", h, ent);
    }

    #[test]
    fn ncd_self_below_cross() {
        let x = "CC(=O)Oc1ccccc1C(=O)O".repeat(12);
        let y = "CN1C=NC2=C1C(=O)N(C(=O)N2C)C".repeat(12);
        let s = ncd_bytes(x.as_bytes(), x.as_bytes());
        let c = ncd_bytes(x.as_bytes(), y.as_bytes());
        assert!(s < c, "self={} cross={}", s, c);
    }

    #[test]
    fn ncd_in_unit_range() {
        let a = "c1ccccc1".repeat(20);
        let b = "CCOCC".repeat(20);
        let n = ncd_bytes(a.as_bytes(), b.as_bytes());
        assert!((0.0..=1.0).contains(&n), "n={}", n);
    }

    #[test]
    fn zstd_len_deterministic() {
        let d = b"CC(=O)O".repeat(30);
        assert_eq!(zstd_len(&d), zstd_len(&d));
    }
}
