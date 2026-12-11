//! analy_core — fresh in-house analytical core, Rust port (FRESH-1R).
//! Dependency-free (std only). Bit-parity target with scratch/fresh/analy_core.py:
//! every test below asserts the same vectors as test_analy_core.py.
//! Python is the checked spec; this is the ship target (ALL-RUST LAW).

/// (symbol, monoisotopic mass, max valence). Terminal = H-like for DBE/valence.
const EL: &[(&str, f64, u32, bool)] = &[
    ("C", 12.0, 4, false),
    ("H", 1.007825, 1, true),
    ("N", 14.003074, 3, false),
    ("O", 15.994915, 2, false),
    ("F", 18.998403, 1, true),
    ("P", 30.973762, 5, false),
    ("S", 31.972071, 6, false),
    ("Cl", 34.968853, 1, true),
    ("Br", 78.918338, 1, true),
    ("I", 126.904472, 1, true),
    ("Na", 22.989770, 1, true),
    ("K", 38.963708, 1, true),
];

pub const PROTON: f64 = 1.007276;
pub const ELECTRON: f64 = 0.000549;

fn lookup(el: &str) -> Option<(f64, u32, bool)> {
    EL.iter().find(|(s, _, _, _)| *s == el).map(|(_, m, v, t)| (*m, *v, *t))
}

pub type Comp = Vec<(String, u32)>;

pub fn parse_formula(f: &str) -> Result<Comp, String> {
    let b = f.as_bytes();
    let mut out: Comp = Vec::new();
    let mut i = 0;
    if b.is_empty() {
        return Err("empty formula".to_string());
    }
    while i < b.len() {
        if !b[i].is_ascii_uppercase() {
            return Err(format!("bad char at {i} in {f:?}"));
        }
        let mut el = String::from(b[i] as char);
        i += 1;
        if i < b.len() && b[i].is_ascii_lowercase() {
            el.push(b[i] as char);
            i += 1;
        }
        if lookup(&el).is_none() {
            return Err(format!("unsupported element {el:?} in {f:?}"));
        }
        let j0 = i;
        while i < b.len() && b[i].is_ascii_digit() {
            i += 1;
        }
        let count: u32 = if j0 == i {
            1
        } else {
            f[j0..i].parse::<u32>().map_err(|_| format!("bad count in {f:?}"))?
        };
        if count == 0 {
            return Err(format!("non-positive count in {f:?}"));
        }
        match out.iter_mut().find(|(e, _)| *e == el) {
            Some(slot) => slot.1 += count,
            None => out.push((el, count)),
        }
    }
    Ok(out)
}

fn count(c: &Comp, el: &str) -> u32 {
    c.iter().find(|(e, _)| e == el).map(|(_, n)| *n).unwrap_or(0)
}

pub fn exact_mass(c: &Comp) -> f64 {
    c.iter().map(|(e, n)| lookup(e).unwrap().0 * (*n as f64)).sum()
}

pub fn dbe(c: &Comp) -> f64 {
    let h_like = (count(c, "H") + count(c, "F") + count(c, "Cl") + count(c, "Br")
        + count(c, "I") + count(c, "Na") + count(c, "K")) as f64;
    let n = (count(c, "N") + count(c, "P")) as f64;
    count(c, "C") as f64 - h_like / 2.0 + n / 2.0 + 1.0
}

pub fn valence_ok(c: &Comp) -> bool {
    let mut h_like: u32 = 0;
    let mut max_h: i64 = 2;
    let mut stubs: u64 = 0;
    let mut heavy = false;
    for (e, n) in c.iter() {
        let (_, v, term) = lookup(e).unwrap();
        stubs += v as u64 * *n as u64;
        if term {
            h_like += *n;
        } else {
            heavy = true;
            max_h += (v as i64 - 2) * *n as i64;
        }
    }
    if !heavy || stubs % 2 != 0 {
        return false;
    }
    (h_like as i64) <= max_h
}

pub fn adduct_mz(neutral: f64, adduct: &str) -> Result<f64, String> {
    match adduct {
        "[M+H]+" => Ok(neutral + PROTON),
        "[M+Na]+" => Ok(neutral + 22.989770 - ELECTRON),
        "[M+K]+" => Ok(neutral + 38.963708 - ELECTRON),
        "[M-H]-" => Ok(neutral - PROTON),
        "[M]-" => Ok(neutral + ELECTRON),
        _ => Err(format!("unknown adduct {adduct:?}")),
    }
}

pub fn ppm(obs: f64, theo: f64) -> f64 {
    (obs - theo) / theo * 1e6
}

#[cfg(test)]
mod tests {
    use super::*;

    fn comp(f: &str) -> Comp {
        parse_formula(f).expect("valid fixture")
    }

    #[test]
    fn parse_caffeine() {
        assert_eq!(
            comp("C8H10N4O2"),
            vec![
                ("C".to_string(), 8),
                ("H".to_string(), 10),
                ("N".to_string(), 4),
                ("O".to_string(), 2)
            ]
        );
    }

    #[test]
    fn parse_two_letter() {
        assert_eq!(comp("C6H4Cl2"), vec![("C".to_string(), 6), ("H".to_string(), 4), ("Cl".to_string(), 2)]);
    }

    #[test]
    fn parse_rejects() {
        for f in ["c8h10", "C8H-10", "", "C8X2", "8C", "C0"] {
            assert!(parse_formula(f).is_err(), "must reject {f:?}");
        }
    }

    #[test]
    fn mass_caffeine() {
        let m = exact_mass(&comp("C8H10N4O2"));
        assert!((m - 194.080376).abs() < 1e-3, "mass {m}");
    }

    #[test]
    fn dbe_values() {
        assert_eq!(dbe(&comp("C8H10N4O2")), 6.0);
        assert_eq!(dbe(&comp("C6H6")), 4.0);
        assert_eq!(dbe(&comp("CH4")), 0.0);
        assert_eq!(dbe(&comp("C6H4Cl2")), 4.0);
    }

    #[test]
    fn valence_cases() {
        assert!(valence_ok(&comp("C8H10N4O2")));
        assert!(valence_ok(&comp("CH4")));
        assert!(!valence_ok(&comp("CH5")));
        assert!(!valence_ok(&comp("C2H8")));
    }

    #[test]
    fn adduct_cases() {
        let m = 194.080376;
        assert!((adduct_mz(m, "[M+H]+").unwrap() - (m + 1.007276)).abs() < 1e-6);
        assert!(adduct_mz(m, "[M+XYZ]+").is_err());
    }

    #[test]
    fn ppm_math() {
        assert!((ppm(100.001, 100.0) - 10.0).abs() < 1e-9);
    }
}
