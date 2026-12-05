//! tokens — chemistry-aware SMILES atom-level tokenizer.
//!
//! Trilogy Part-1 input stage made concrete: split the string the way the
//! chemistry splits, so shared prefixes are real (rings, branches, bracket
//! atoms) and disambiguation markers (`@@`, `%NN`, charges) stand apart.
//! Pure, deterministic, std-only. Feeds the bits-per-char bake-off; the
//! token stream is what the prefix code and the NCD yardstick consume.

/// Split SMILES into atom-level tokens: bracket atoms (`[C@@H]`, `[Br-]`)
/// stay whole, two-letter elements (`Br`, `Cl`)
/// stay whole, `@@` stays paired, `%NN` ring closures stay whole, every
/// bond/paren/digit is its own token, aromatic lowercase stays single.
pub fn smiles_atom_tokens(s: &str) -> Vec<String> {
    let chars: Vec<char> = s.chars().collect();
    let mut out: Vec<String> = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if c == '[' {
            let mut j = i + 1;
            while j < chars.len() && chars[j] != ']' {
                j += 1;
            }
            let end = if j < chars.len() { j + 1 } else { chars.len() };
            out.push(chars[i..end].iter().collect());
            i = end;
        } else if c == '%' {
            if chars.get(i + 1).map(|d| d.is_ascii_digit()).unwrap_or(false)
                && chars.get(i + 2).map(|d| d.is_ascii_digit()).unwrap_or(false)
            {
                out.push(chars[i..i + 3].iter().collect());
                i += 3;
            } else {
                out.push(c.to_string());
                i += 1;
            }
        } else if c == '@' && chars.get(i + 1) == Some(&'@') {
            out.push("@@".to_string());
            i += 2;
        } else if c.is_ascii_uppercase()
            && chars.get(i + 1).map(|d| d.is_ascii_lowercase()).unwrap_or(false)
        {
            out.push(chars[i..i + 2].iter().collect());
            i += 2;
        } else {
            out.push(c.to_string());
            i += 1;
        }
    }
    out
}

/// Count tokens without allocating the joined string (bake-off helper).
pub fn smiles_token_count(s: &str) -> usize {
    smiles_atom_tokens(s).len()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn acetic_acid_tokens() {
        assert_eq!(smiles_atom_tokens("CC(=O)O"), vec!["C", "C", "(", "=", "O", ")", "O"]);
    }

    #[test]
    fn benzene_aromatic_stays_single() {
        let t = smiles_atom_tokens("c1ccccc1");
        assert_eq!(t.len(), 8);
        assert_eq!(t[0], "c");
        assert_eq!(t[1], "1");
    }

    #[test]
    fn bracket_bromine_stays_whole() {
        assert_eq!(smiles_atom_tokens("C[Br]"), vec!["C", "[Br]"]);
    }

    #[test]
    fn two_letter_chlorine() {
        assert_eq!(smiles_atom_tokens("ClCCl"), vec!["Cl", "C", "Cl"]);
    }

    #[test]
    fn percent_ring_closure() {
        assert_eq!(smiles_atom_tokens("C%12"), vec!["C", "%12"]);
    }

    #[test]
    fn chiral_bracket_alanine() {
        let t = smiles_atom_tokens("N[C@@H](C)C(=O)O");
        assert_eq!(
            t,
            vec!["N", "[C@@H]", "(", "C", ")", "C", "(", "=", "O", ")", "O"]
        );
        assert_eq!(smiles_token_count("N[C@@H](C)C(=O)O"), 11);
    }

    #[test]
    fn deterministic_repeat() {
        let a = smiles_atom_tokens("c1cc[nH]c1CCO");
        let b = smiles_atom_tokens("c1cc[nH]c1CCO");
        assert_eq!(a, b);
    }
}
