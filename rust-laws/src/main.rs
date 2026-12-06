// n50battery: run the N50-needed pure-algo battery in Rust.
// Usage: n50battery <n50-battery-input.json> <verdict-out.json>
// Reads the Python-pinned bundle (laws, keeps, formula-only sets), runs
// B1 base enumeration, B2 level variants, B3 miss/eps/edge, B4 combo
// universes, B5 fit/LAD + re-rank, B6 design pick. All boundary decisions
// integer (nano-Da, i128) -- deterministic, no float dust.

use rust_laws::*;

// ---------- minimal JSON (bundle-controlled input) ----------
#[derive(Debug, Clone)]
enum V {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<V>),
    Obj(Vec<(String, V)>),
}

impl V {
    fn get(&self, k: &str) -> Option<&V> {
        if let V::Obj(m) = self {
            m.iter().find(|(kk, _)| kk == k).map(|(_, v)| v)
        } else {
            None
        }
    }
    fn as_f(&self) -> Option<f64> {
        if let V::Num(x) = self {
            Some(*x)
        } else {
            None
        }
    }
    fn as_s(&self) -> Option<&str> {
        if let V::Str(s) = self {
            Some(s)
        } else {
            None
        }
    }
    fn as_arr(&self) -> Option<&[V]> {
        if let V::Arr(a) = self {
            Some(a)
        } else {
            None
        }
    }
}

struct P<'a> {
    b: &'a [u8],
    i: usize,
}
impl<'a> P<'a> {
    fn ws(&mut self) {
        while self.i < self.b.len() && (self.b[self.i] as char).is_whitespace() {
            self.i += 1;
        }
    }
    fn val(&mut self) -> Result<V, String> {
        self.ws();
        if self.i >= self.b.len() {
            return Err("eof".to_string());
        }
        match self.b[self.i] {
            b'n' => self.lit("null", V::Null),
            b't' => self.lit("true", V::Bool(true)),
            b'f' => self.lit("false", V::Bool(false)),
            b'"' => Ok(V::Str(self.str_()?)),
            b'[' => {
                self.i += 1;
                let mut a = Vec::new();
                self.ws();
                if self.peek() == b']' {
                    self.i += 1;
                    return Ok(V::Arr(a));
                }
                loop {
                    a.push(self.val()?);
                    self.ws();
                    match self.peek() {
                        b',' => {
                            self.i += 1;
                        }
                        b']' => {
                            self.i += 1;
                            break;
                        }
                        _ => return Err("arr".to_string()),
                    }
                }
                Ok(V::Arr(a))
            }
            b'{' => {
                self.i += 1;
                let mut m = Vec::new();
                self.ws();
                if self.peek() == b'}' {
                    self.i += 1;
                    return Ok(V::Obj(m));
                }
                loop {
                    self.ws();
                    let k = self.str_()?;
                    self.ws();
                    if self.peek() != b':' {
                        return Err("obj".to_string());
                    }
                    self.i += 1;
                    let v = self.val()?;
                    m.push((k, v));
                    self.ws();
                    match self.peek() {
                        b',' => {
                            self.i += 1;
                        }
                        b'}' => {
                            self.i += 1;
                            break;
                        }
                        _ => return Err("obj2".to_string()),
                    }
                }
                Ok(V::Obj(m))
            }
            _ => self.num(),
        }
    }
    fn peek(&self) -> u8 {
        if self.i < self.b.len() {
            self.b[self.i]
        } else {
            0
        }
    }
    fn lit(&mut self, s: &str, v: V) -> Result<V, String> {
        if self.b[self.i..].starts_with(s.as_bytes()) {
            self.i += s.len();
            Ok(v)
        } else {
            Err("lit".to_string())
        }
    }
    fn str_(&mut self) -> Result<String, String> {
        if self.peek() != b'"' {
            return Err("str".to_string());
        }
        self.i += 1;
        let mut s = String::new();
        while self.i < self.b.len() && self.b[self.i] != b'"' {
            if self.b[self.i] == b'\\' {
                self.i += 1;
                match self.b[self.i] {
                    b'"' => s.push('"'),
                    b'\\' => s.push('\\'),
                    b'/' => s.push('/'),
                    b'n' => s.push('\n'),
                    b't' => s.push('\t'),
                    b'r' => s.push('\r'),
                    b'u' => {
                        let h = std::str::from_utf8(&self.b[self.i + 1..self.i + 5]).map_err(|_| "u")?;
                        let cp = u32::from_str_radix(h, 16).map_err(|_| "u2")?;
                        s.push(char::from_u32(cp).ok_or("u3")?);
                        self.i += 4;
                    }
                    _ => return Err("esc".to_string()),
                }
                self.i += 1;
            } else {
                s.push(self.b[self.i] as char);
                self.i += 1;
            }
        }
        if self.peek() != b'"' {
            return Err("strend".to_string());
        }
        self.i += 1;
        Ok(s)
    }
    fn num(&mut self) -> Result<V, String> {
        let st = self.i;
        while self.i < self.b.len() && b"-+0123456789.eE".contains(&self.b[self.i]) {
            self.i += 1;
        }
        let s = std::str::from_utf8(&self.b[st..self.i]).map_err(|_| "num")?;
        s.parse::<f64>().map(V::Num).map_err(|_| "num2".to_string())
    }
}

fn esc(s: &str) -> String {
    let mut o = String::with_capacity(s.len() + 2);
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            c if (c as u32) < 0x20 => o.push_str(&format!("\\u{:04x}", c as u32)),
            c => o.push(c),
        }
    }
    o
}
fn fnum(v: f64) -> String {
    if v.is_infinite() {
        return "1e999".to_string();
    }
    format!("{:?}", v)
}

// pinned law table: (name, keep) -- must match bundle (lossless discipline).
const PINNED: [(&str, f64); 14] = [
    ("mass window 8.5ppm", 40.0 / 96.9),
    ("formula filter", 20.6 / 40.0),
    ("adduct chemistry", 0.5),
    ("isotope M+1/M+2 gate", 0.6),
    ("neutral-loss consistency", 0.7),
    ("fragment-subformula tree", 0.6),
    ("nitrogen-rule + DBE parity", 0.85),
    ("mass-defect / Kendrick class", 0.8),
    ("top-peak Zipf signature", 0.7),
    ("instrument/CE niche prior", 0.9),
    ("CCS / ion-mobility orthogonality", 0.7),
    ("valence/DBE feasibility", 47.0 / 50.0),
    ("closed-shell electron parity", 31.0 / 47.0),
    ("spectral-entropy band", 0.8),
];

struct Q {
    id: String,
    counts: Vec<(String, i64)>,
    mass_f: f64,
    noise: f64,
}

fn qmass(mass_f: f64, noise: f64, shift: f64) -> f64 {
    mass_f * (1.0 + (noise + shift) * 1e-6)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 3 {
        eprintln!("usage: n50battery <in.json> <out.json>");
        std::process::exit(2);
    }
    let raw = std::fs::read(&args[1]).expect("read input");
    let mut p = P { b: &raw, i: 0 };
    let root = p.val().expect("parse input");
    assert_eq!(root.get("K").and_then(|v| v.as_f()), Some(25.0), "K pin");
    let laws = root.get("laws").and_then(|v| v.as_arr()).expect("laws");
    assert_eq!(laws.len(), 14, "14 laws");
    for (i, (nm, kp)) in PINNED.iter().enumerate() {
        let got_n = laws[i].get("name").and_then(|v| v.as_s()).expect("law name");
        let got_k = laws[i].get("keep").and_then(|v| v.as_f()).expect("law keep");
        assert_eq!(got_n, *nm, "law order pin {}", i);
        assert!((got_k - kp).abs() < 1e-12, "keep pin {} {} {}", nm, got_k, kp);
    }
    let keeps: Vec<f64> = laws.iter().map(|l| l.get("keep").and_then(|v| v.as_f()).unwrap()).collect();
    let names: Vec<String> = laws.iter().map(|l| l.get("name").and_then(|v| v.as_s()).unwrap().to_string()).collect();
    let sets = root.get("sets").expect("sets");
    let mut data: Vec<(String, Vec<Q>)> = Vec::new();
    for sid in ["n50v2", "h20v2", "heavy20"] {
        let arr = sets.get(sid).and_then(|v| v.as_arr()).expect("set");
        let mut qs = Vec::new();
        for e in arr {
            let id = e.get("id").and_then(|v| v.as_s()).unwrap().to_string();
            let f = e.get("formula").and_then(|v| v.as_s()).unwrap();
            let noise = e.get("noise_ppm").and_then(|v| v.as_f()).unwrap();
            let counts = parse_formula(f).expect("parse");
            let mass_f = mass_f64(&counts).expect("mass");
            qs.push(Q { id, counts, mass_f, noise });
        }
        data.push((sid.to_string(), qs));
    }

    let uni10: Vec<usize> = (0..10).collect();
    let mut out = String::from("{");

    // B1: base enumeration @8.5ppm noise as-stored.
    out.push_str("\"B1\":[");
    let mut bases: Vec<(String, Vec<(String, i64, i64)>)> = Vec::new();
    for (si, (sid, qs)) in data.iter().enumerate() {
        if si > 0 {
            out.push(',');
        }
        out.push_str(&format!("{{\"set\":\"{}\",\"rows\":[", esc(sid)));
        let mut rows = Vec::new();
        for (qi, q) in qs.iter().enumerate() {
            let r = proposer_rank(qmass(q.mass_f, q.noise, 0.0), &q.counts, 8500);
            if qi > 0 {
                out.push(',');
            }
            out.push_str(&format!("{{\"id\":\"{}\",\"n\":{},\"rank\":{}}}", esc(&q.id), r.n, r.rank));
            rows.push((q.id.clone(), r.n, r.rank));
        }
        out.push_str("]}");
        bases.push((sid.clone(), rows));
    }
    out.push_str("],");

    // B2: level variants on difficulty order (+noise/mass), strikes 1/2/3/5.
    out.push_str("\"B2\":[");
    for (si, (sid, qs)) in data.iter().enumerate() {
        if si > 0 {
            out.push(',');
        }
        out.push_str(&format!("{{\"set\":\"{}\",", esc(sid)));
        let ords: Vec<(&str, Vec<usize>)> = vec![
            ("difficulty", {
                let mut ix: Vec<usize> = (0..qs.len()).collect();
                ix.sort_by(|a, b| {
                    let ka = difficulty_key(qs[*a].mass_f, &qs[*a].counts);
                    let kb = difficulty_key(qs[*b].mass_f, &qs[*b].counts);
                    ka.0.total_cmp(&kb.0).then(ka.1.cmp(&kb.1)).then(ka.2.total_cmp(&kb.2))
                });
                ix
            }),
            ("noise", {
                let mut ix: Vec<usize> = (0..qs.len()).collect();
                ix.sort_by(|a, b| qs[*a].noise.total_cmp(&qs[*b].noise));
                ix
            }),
            ("mass", {
                let mut ix: Vec<usize> = (0..qs.len()).collect();
                ix.sort_by(|a, b| qs[*a].mass_f.total_cmp(&qs[*b].mass_f));
                ix
            }),
        ];
        for (oi, (onm, ix)) in ords.iter().enumerate() {
            if oi > 0 {
                out.push(',');
            }
            out.push_str(&format!("\"{}\":{{", onm));
            for (ti, st) in [1i64, 2, 3, 5].iter().enumerate() {
                if ti > 0 {
                    out.push(',');
                }
                let (nh, stuck, stopped) = walk_levels(qs, ix, *st, 8500);
                out.push_str(&format!("\"s{}\":{{\"nh\":{},\"stuck\":{},\"stopped\":{}}}",
                    st, nh,
                    stuck.map(|s| format!("\"{}\"", esc(&s))).unwrap_or("null".to_string()),
                    stopped));
            }
            out.push('}');
        }
        out.push('}');
    }
    out.push_str("],");

    // B3: miss grid + eps cliff + edge.
    let allq: Vec<&Q> = data.iter().flat_map(|(_, qs)| qs.iter()).collect();
    let miss = |shift: f64, pp: i64| -> usize {
        allq.iter().filter(|q| {
            let r = proposer_rank(qmass(q.mass_f, q.noise, shift), &q.counts, pp);
            r.rank == 0 || r.terr_ppm > pp as f64 / 1000.0
        }).count()
    };
    out.push_str(&format!("\"B3\":{{\"centered_win3\":{},\"shift7_win3\":{},\"shift7_win85\":{},\"shift0_win85\":{},\"eps\":[",
        miss(0.0, 3000), miss(7.0, 3000), miss(7.0, 8500), miss(0.0, 8500)));
    let mut terrs: Vec<f64> = allq.iter().map(|q| {
        proposer_rank(qmass(q.mass_f, q.noise, 0.0), &q.counts, 8500).terr_ppm
    }).collect();
    terrs.sort_by(|a, b| a.total_cmp(b));
    for (ei, e) in [-8.0f64, -7.5, -7.0, -6.0, -5.0, -4.0, -3.0, -2.0, -1.0].iter().enumerate() {
        if ei > 0 {
            out.push(',');
        }
        let pp = (8500.0 + e * 1000.0) as i64;
        let mut lost = 0;
        for q in allq.iter() {
            let r = proposer_rank(qmass(q.mass_f, q.noise, 0.0), &q.counts, pp);
            if r.rank == 0 || r.terr_ppm > pp as f64 / 1000.0 {
                lost += 1;
            }
        }
        out.push_str(&format!("{{\"eps\":{},\"lost\":{}}}", fnum(*e), lost));
    }
    let mut cw = 0;
    let (mut cn, mut cr, mut en_, mut er) = (vec![], vec![], vec![], vec![]);
    for q in allq.iter() {
        let rc = proposer_rank(qmass(q.mass_f, q.noise, 0.0), &q.counts, 8500);
        let re = proposer_rank(qmass(q.mass_f, q.noise, 8.0), &q.counts, 8500);
        cn.push(rc.n);
        cr.push(rc.rank);
        en_.push(re.n);
        er.push(re.rank);
        if re.rank > rc.rank {
            cw += 1;
        }
    }
    cn.sort_unstable();
    cr.sort_unstable();
    en_.sort_unstable();
    er.sort_unstable();
    let md = |mut v: Vec<i64>| -> i64 { v.sort_unstable(); v[v.len() / 2] };
    out.push_str(&format!("],\"edge\":{{\"n\":{},\"center_med_rank\":{},\"edge_med_rank\":{},\"edge_worse\":{}}},",
        allq.len(), md(cr), md(er), cw));
    out.push_str(&format!("\"terr_max\":{}}},", fnum(terrs[terrs.len() - 1])));

    // B4: combo universes on the N50 base.
    let n50: &Vec<(String, i64, i64)> = &bases[0].1;
    let unames = |uni: &[usize], nm: &[String]| -> Vec<String> {
        uni.iter().map(|&i| nm[i].clone()).collect()
    };
    let is_base: Vec<bool> = names.iter().map(|n| {
        n == "mass window 8.5ppm" || n == "valence/DBE feasibility" || n == "closed-shell electron parity"
    }).collect();
    let b4 = score_universe(n50, &uni10, &keeps, &unames(&uni10, &names), &is_base);
    let mut uni11 = uni10.clone();
    uni11.push(10);
    let b4c = score_universe(n50, &uni11, &keeps, &unames(&uni11, &names), &is_base);
    // candidates A/B: temp keeps appended in-memory (same as Python probes).
    let mut keeps_a = keeps.clone();
    keeps_a.push(0.7);
    let mut names_a = unames(&(0..10).collect::<Vec<usize>>(), &names);
    names_a.push("candidate-A reaction-network co-occurrence".to_string());
    let mut is_base_a = is_base[..10].to_vec();
    is_base_a.push(false);
    let b4a = score_universe(n50, &(0..11).collect::<Vec<usize>>(), &keeps_a, &names_a, &is_base_a);
    let mut keeps_b = keeps.clone();
    keeps_b.push(0.75);
    let mut names_b = unames(&(0..10).collect::<Vec<usize>>(), &names);
    names_b.push("candidate-B independent-physics product".to_string());
    let mut is_base_b = is_base[..10].to_vec();
    is_base_b.push(false);
    let b4b = score_universe(n50, &(0..11).collect::<Vec<usize>>(), &keeps_b, &names_b, &is_base_b);
    out.push_str(&format!("\"B4\":{{\"u10\":{},\"u11\":{},\"candA\":{},\"candB\":{}}},", b4, b4c, b4a, b4b));

    // B5: fit LS + LAD on real rows, re-rank check.
    let rows = vec![vec![], vec![0usize], vec![0usize, 1usize]];
    let obs = vec![96.9, 40.0, 20.6];
    let ls = fit_keep_logs(96.9, &rows, &obs, 10);
    let lad = lad_fit_keeps(96.9, &rows, &obs, 10, 50);
    let bad_rows = vec![vec![], vec![0usize], vec![0usize, 1usize], vec![0usize]];
    let bad_obs = vec![96.9, 40.0, 20.6, 4.0];
    let ls_c = fit_keep_logs(96.9, &bad_rows, &bad_obs, 10);
    let lad_c = lad_fit_keeps(96.9, &bad_rows, &bad_obs, 10, 50);
    // re-rank: strength = sum log fitted keep; top3 vs product top3.
    let mut prod_rank: Vec<(f64, Vec<usize>)> = all_masks(10).into_iter().map(|c| {
        let s: f64 = c.iter().map(|&i| keeps[i].ln()).sum();
        (s, c)
    }).collect();
    prod_rank.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut fit_rank: Vec<(f64, Vec<usize>)> = all_masks(10).into_iter().map(|c| {
        let s: f64 = c.iter().map(|&i| ls.keeps[i].ln()).sum();
        (s, c)
    }).collect();
    fit_rank.sort_by(|a, b| a.0.total_cmp(&b.0));
    let jarr = |cs: &[Vec<usize>]| -> String {
        let mut s = String::from("[");
        for (i, c) in cs.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            s.push('[');
            for (k, idx) in c.iter().enumerate() {
                if k > 0 {
                    s.push(',');
                }
                s.push_str(&format!("\"{}\"", esc(&names[*idx])));
            }
            s.push(']');
        }
        s.push(']');
        s
    };
    out.push_str(&format!("\"B5\":{{\"rows\":{},\"resid\":{},\"fitted_mass\":{},\"fitted_formula\":{},\"lad_iters\":{},\"lad_corr_mass\":{},\"ls_corr_mass\":{},\"prod_top3\":{},\"fit_top3\":{}}},",
        ls.n_rows, fnum(ls.max_abs_resid), fnum(ls.keeps[0]), fnum(ls.keeps[1]), lad.iters,
        fnum(lad_c.keeps[0]), fnum(ls_c.keeps[0]),
        jarr(&prod_rank[..3].iter().map(|(_, c)| c.clone()).collect::<Vec<_>>()),
        jarr(&fit_rank[..3].iter().map(|(_, c)| c.clone()).collect::<Vec<_>>())));

    // B6: design pick on 45 pairs.
    let mut pairs: Vec<(usize, usize)> = Vec::new();
    for i in 0..10 {
        for j in (i + 1)..10 {
            pairs.push((i, j));
        }
    }
    let vals: Vec<f64> = pairs.iter().map(|(a, b)| 96.9 - combo_predict(96.9, &[keeps[*a], keeps[*b]])).collect();
    let d = design_next_batch(&vals, &[vec![1.0; vals.len()]], &[4.0]);
    out.push_str(&format!("\"B6\":{{\"status\":\"{}\",\"value\":{},\"pick\":[", esc(&d.status), fnum(d.value)));
    for (i, p) in d.pick.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&format!("[\"{}\",\"{}\"]", esc(&names[pairs[*p].0]), esc(&names[pairs[*p].1])));
    }
    out.push_str("]}}");
    std::fs::write(&args[2], out).expect("write verdict");
    println!("n50battery ok");
}

fn walk_levels(qs: &[Q], ix: &[usize], strikes: i64, pp: i64) -> (usize, Option<String>, bool) {
    let mut handled = 0usize;
    let mut stuck: Option<String> = None;
    let mut miss = 0;
    for &k in ix {
        let q = &qs[k];
        let r = proposer_rank(qmass(q.mass_f, q.noise, 0.0), &q.counts, pp);
        let solved = r.beats || (r.n == 1 && r.rank == 1);
        if solved {
            handled += 1;
            miss = 0;
        } else {
            miss += 1;
            if stuck.is_none() {
                stuck = Some(q.id.clone());
            }
            if miss >= strikes {
                return (handled, stuck, true);
            }
        }
    }
    (handled, stuck, false)
}

fn score_universe(base: &[(String, i64, i64)], uni: &[usize], keeps: &[f64], dnames: &[String], is_base: &[bool]) -> String {
    // Survivor-conditional discipline (R12): laws already enforced by the base
    // proposer (mass window, valence, parity) contribute NO extra keep — same
    // exclusion as Python extra_keep_for_combo over BASE_LAWS_FOR_PROPOSER.
    let ek_of = |combo: &[usize]| -> f64 {
        let kk: Vec<f64> = combo.iter().map(|&i| keeps[i]).collect();
        let bb: Vec<bool> = combo.iter().map(|&i| is_base[i]).collect();
        extra_keep_excl(&kk, &bb)
    };
    let mut best_nh = 0usize;
    let mut best_names: Vec<String> = vec![];
    let mut best_nl = usize::MAX;
    let mut best_ek = f64::INFINITY;
    let mut n_clear = 0usize;
    let mut cheap_names: Vec<String> = vec![];
    let mut cheap_nl = usize::MAX;
    let mut cheap_ek = f64::INFINITY;
    for c in all_masks(uni.len()) {
        let combo: Vec<usize> = c.iter().map(|&k| uni[k]).collect();
        let ek = ek_of(&combo);
        let mut handled = 0usize;
        let mut miss = 0i64;
        for (_, n, r) in base.iter() {
            let w = apply_weights_to_rank(*n, *r, ek);
            let solved = w.beats || (w.wn == 1 && w.wr == 1);
            if solved {
                handled += 1;
                miss = 0;
            } else {
                miss += 1;
                if miss >= 3 {
                    break;
                }
            }
        }
        let nl = combo.len();
        if handled > best_nh || (handled == best_nh && (nl < best_nl || (nl == best_nl && ek < best_ek))) {
            best_nh = handled;
            best_names = c.iter().map(|&k| dnames[k].clone()).collect();
            best_nl = nl;
            best_ek = ek;
        }
        if handled == base.len() {
            n_clear += 1;
            if nl < cheap_nl || (nl == cheap_nl && ek < cheap_ek) {
                cheap_names = c.iter().map(|&k| dnames[k].clone()).collect();
                cheap_nl = nl;
                cheap_ek = ek;
            }
        }
    }
    let j = |cs: &[String]| -> String {
        let mut s = String::from("[");
        for (i, n) in cs.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            s.push('"');
            s.push_str(&esc(n));
            s.push('"');
        }
        s.push(']');
        s
    };
    format!("{{\"n_base\":{},\"best_nh\":{},\"best_nl\":{},\"best_ek\":{},\"n_clear\":{},\"cheapest\":{},\"cheap_nl\":{},\"cheap_ek\":{},\"best\":{}}}",
        base.len(), best_nh, best_nl, fnum(best_ek), n_clear, j(&cheap_names), cheap_nl, fnum(cheap_ek), j(&best_names))
}
