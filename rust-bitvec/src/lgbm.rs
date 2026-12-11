//! lgbm.rs — serve the trained Phase-2 LightGBM ranker (lgbmr channel).
//!
//! Parses the LightGBM text model written by scripts/train_lgbm.py on
//! acceptance (data/lgbm_model.txt) and scores per-candidate channel
//! vectors. The feature order replicates the trainer exactly: CORE
//! channels first in fixed order, then the remaining channels
//! byte-sorted, minus the EXCLUDE fusions. A missing/corrupt model or a
//! column-set mismatch quarantines lgbmr to 0.0 for the query — the same
//! fail-quiet discipline as quarantined fp.

use std::collections::HashMap;

pub const LGBM_CORE: [&str; 7] = ["lib", "stein", "mass", "cleav", "fp", "entw", "gate"];
pub const LGBM_EXCLUDE: [&str; 12] = [
    "z", "rrf", "cascade", "router", "zw", "rrfw", "rrfb", "binw", "lgbma", "lgbmb", "lgbmc",
    "nrrf",
];

pub struct LgbmTree {
    split_feature: Vec<usize>,
    threshold: Vec<f64>,
    left: Vec<i64>,
    right: Vec<i64>,
    leaf_value: Vec<f64>,
}

pub struct LgbmModel {
    trees: Vec<LgbmTree>,
    pub n_features: usize,
}

fn parse_usize_list(s: &str) -> Option<Vec<usize>> {
    s.split(' ').map(|t| t.parse::<usize>().ok()).collect()
}

fn parse_i64_list(s: &str) -> Option<Vec<i64>> {
    s.split(' ').map(|t| t.parse::<i64>().ok()).collect()
}

fn parse_f64_list(s: &str) -> Option<Vec<f64>> {
    s.split(' ').map(|t| t.parse::<f64>().ok()).collect()
}

fn flush_tree(
    trees: &mut Vec<LgbmTree>,
    split_feature: Option<Vec<usize>>,
    threshold: Option<Vec<f64>>,
    left: Option<Vec<i64>>,
    right: Option<Vec<i64>>,
    leaf_value: Option<Vec<f64>>,
) -> bool {
    let (sf, th, l, r, lv) = match (split_feature, threshold, left, right, leaf_value) {
        (Some(a), Some(b), Some(c), Some(d), Some(e)) => (a, b, c, d, e),
        _ => return false,
    };
    let n = sf.len();
    if th.len() != n || l.len() != n || r.len() != n || lv.is_empty() {
        return false;
    }
    for i in 0..n {
        if sf[i] > 1_000_000 {
            return false;
        }
        for &ch in &[l[i], r[i]] {
            if ch >= 0 {
                if ch > 1_000_000 {
                    return false;
                }
            } else if ((!ch) as usize) >= lv.len() {
                return false;
            }
        }
    }
    trees.push(LgbmTree {
        split_feature: sf,
        threshold: th,
        left: l,
        right: r,
        leaf_value: lv,
    });
    true
}

pub fn load_lgbm_model(path: &str) -> Option<LgbmModel> {
    let text = std::fs::read_to_string(path).ok()?;
    if text.len() > 100_000_000 {
        return None;
    }
    let mut trees: Vec<LgbmTree> = Vec::new();
    let mut n_features: Option<usize> = None;
    // Current tree's five lists, in fixed slot order.
    let mut cur: Option<(
        Option<Vec<usize>>,
        Option<Vec<f64>>,
        Option<Vec<i64>>,
        Option<Vec<i64>>,
        Option<Vec<f64>>,
    )> = None;
    let mut ok = true;
    for raw in text.lines() {
        let line = raw.trim();
        if line.is_empty() {
            continue;
        }
        let eq = match line.find('=') {
            Some(i) => i,
            None => continue, // e.g. "end of trees"
        };
        let (k, v) = (&line[..eq], &line[eq + 1..]);
        if k == "Tree" {
            if let Some((sf, th, l, r, lv)) = cur.take() {
                ok = flush_tree(&mut trees, sf, th, l, r, lv) && ok;
            }
            cur = Some((None, None, None, None, None));
            continue;
        }
        if k == "max_feature_idx" {
            if let Ok(m) = v.parse::<usize>() {
                n_features = Some(m + 1);
            }
            continue;
        }
        let slot = match cur.as_mut() {
            Some(s) => s,
            None => continue, // header lines before the first Tree=
        };
        match k {
            "split_feature" => slot.0 = parse_usize_list(v),
            "threshold" => slot.1 = parse_f64_list(v),
            "left_child" => slot.2 = parse_i64_list(v),
            "right_child" => slot.3 = parse_i64_list(v),
            "leaf_value" => slot.4 = parse_f64_list(v),
            _ => {}
        }
    }
    if let Some((sf, th, l, r, lv)) = cur.take() {
        ok = flush_tree(&mut trees, sf, th, l, r, lv) && ok;
    }
    let nf = n_features?;
    if !ok || trees.is_empty() || trees.len() > 100_000 {
        return None;
    }
    Some(LgbmModel { trees, n_features: nf })
}

/// Trainer-replica column order for the emitted channel set: CORE first
/// in fixed order, then the rest byte-sorted, minus EXCLUDE fusions.
pub fn lgbm_feature_order(cols: &HashMap<String, Vec<f64>>) -> Option<Vec<String>> {
    let mut rest: Vec<String> = Vec::new();
    for name in cols.keys() {
        if LGBM_EXCLUDE.contains(&name.as_str()) {
            continue;
        }
        if !LGBM_CORE.contains(&name.as_str()) {
            rest.push(name.clone());
        }
    }
    let mut order: Vec<String> = LGBM_CORE
        .iter()
        .filter(|c| cols.contains_key(**c))
        .map(|c| c.to_string())
        .collect();
    rest.sort();
    order.extend(rest);
    if order.is_empty() {
        None
    } else {
        Some(order)
    }
}

/// Trainer-emitted feature order (data/lgbm_features.json): a JSON array of
/// channel names written by scripts/train_lgbm.py on acceptance. Accepted
/// only if non-empty, duplicate-free, every name short, and len == the
/// loaded model width (per-query cols-membership is checked at scoring).
pub fn load_lgbm_order(path: &str, n_features: usize) -> Option<Vec<String>> {
    if n_features == 0 || n_features > 64 {
        return None;
    }
    let text = std::fs::read_to_string(path).ok()?;
    if text.len() > 1_000_000 {
        return None;
    }
    let v: Vec<String> = serde_json::from_str(&text).ok()?;
    if v.len() != n_features || v.is_empty() {
        return None;
    }
    if v.iter().any(|c| c.is_empty() || c.len() > 64) {
        return None;
    }
    let mut seen = std::collections::HashSet::new();
    if v.iter().any(|c| !seen.insert(c.clone())) {
        return None;
    }
    Some(v)
}

/// Phase 3 coverage-gate (M2555): query-level regime context from lib/cleav.
/// covmax = max non-NaN lib else 0; covmargin = max-second else 0;
/// libxcov = lib_or_0 * covmax; cleavxnocov = cleav_or_0 * (1-covmax).
/// Bit-identical twin: scripts/train_lgbm.py coverage_derived + JS parity-here 13/13.
/// NaN-safe: missing lib/cleav map to 0 in interactions, cov itself 0 when no signal.
pub fn coverage_derived(lib: &[f64], cleav: &[f64]) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut filt: Vec<f64> = lib.iter().copied().filter(|x| *x == *x).collect();
    filt.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
    let (covmax, covmargin) = if filt.is_empty() {
        (0.0, 0.0)
    } else if filt.len() == 1 {
        (filt[0], 0.0)
    } else {
        (filt[0], filt[0] - filt[1])
    };
    let n = lib.len();
    let mut vmax = Vec::with_capacity(n);
    let mut vmarg = Vec::with_capacity(n);
    let mut vlxc = Vec::with_capacity(n);
    let mut vcxnc = Vec::with_capacity(n);
    for i in 0..n {
        let l = if lib[i] == lib[i] { lib[i] } else { 0.0 };
        let c = if i < cleav.len() && cleav[i] == cleav[i] { cleav[i] } else { 0.0 };
        vmax.push(covmax);
        vmarg.push(covmargin);
        vlxc.push(l * covmax);
        vcxnc.push(c * (1.0 - covmax));
    }
    (vmax, vmarg, vlxc, vcxnc)
}

pub fn lgbm_score(model: &LgbmModel, feats: &[f64]) -> f64 {
    let mut s = 0.0;
    for t in &model.trees {
        let mut node: usize = 0;
        for _ in 0..10_000 {
            if node >= t.split_feature.len() {
                break;
            }
            // NaN goes right — matches the here-prototype exactly.
            let f = feats.get(t.split_feature[node]).copied().unwrap_or(f64::NAN);
            let child = if f <= t.threshold[node] { t.left[node] } else { t.right[node] };
            if child < 0 {
                let li = (!child) as usize;
                if li < t.leaf_value.len() {
                    s += t.leaf_value[li];
                }
                break;
            }
            node = child as usize;
        }
    }
    s
}
