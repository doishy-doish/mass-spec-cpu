import sys
sys.path.insert(0, "src")
from mscpu import metric as M


def test_rr():
    assert M.reciprocal_rank("A", ["A", "B"]) == 1, "rank1"
    assert M.reciprocal_rank("B", ["A", "B"]) == 0.5, "rank2"
    assert M.reciprocal_rank("Q", ["A", "B"]) == 0, "absent must be 0, got %r" % (
        M.reciprocal_rank("Q", ["A", "B"]),)
    assert M.reciprocal_rank("B", ["A", "A", "B"]) == 0.5, "dupes collapse"
    assert M.reciprocal_rank("B", [None, "A", "B"]) == 0.5, "None slots skipped"
    keys = ["K%d" % i for i in range(24)]
    assert M.reciprocal_rank("Z", keys + ["Z"]) == 1 / 25, "rank25 boundary"
    assert M.reciprocal_rank("Z", keys + ["K24", "Z"]) == 0, \
        "past-25 must be 0 (board rule), got %r" % (
            M.reciprocal_rank("Z", keys + ["K24", "Z"]),)


def test_mrr():
    got = M.mrr_at_k({"m1": "A", "m2": "B"}, {"m1": ["A"], "m2": ["C", "B"]})
    assert abs(got - 0.75) < 1e-12, "mrr=%r want 0.75" % (got,)


def test_validate():
    rows = [("m1", "a"), ("m1", "b"), ("m2", ";".join(["x"] * 26))]
    got = M.validate_submission(rows)
    assert len(got) == 3, "violations=%r want 3" % (got,)


def test_validate_hardened():
    # V6: official score() validation + validator-strict extras.
    assert M.validate_submission([]) != [], "empty file must fail"
    assert M.validate_submission([("m1", "")]) != [], "0 guesses must fail"
    assert M.validate_submission([("m1", "CCO;")]) != [], "trailing ';' must fail"
    assert M.validate_submission([("m1", "CCO;;CCC")]) != [], "';;' must fail"
    assert M.validate_submission([("m1", "nan")]) != [], "NA token must fail"
    assert M.validate_submission([("m1", float("nan"))]) != [], "NaN cell must fail"
    assert M.validate_submission([("m1", None)]) != [], "None cell must fail"
    assert M.validate_submission([("m1", "CCO;CCO")]) != [], "dup in-row must fail"
    assert M.validate_submission([("m1", "CCO;CCC")]) == [], "clean row must pass"


def test_official_verbatim():
    # E92 differential matrix: official strips empties only; dups/invalids
    # consume slots; first canon-match wins 1/rank; cap k=25.
    O = M.reciprocal_rank_official
    gate = lambda g: not g.startswith("INVALID")
    assert O("AAA", "AAA;BBB;CCC", gate=gate) == 1.0, "clean truth@1"
    assert O("CCC", "AAA;BBB;CCC", gate=gate) == 1.0 / 3, "truth@3"
    assert O("AAA", ";AAA;BBB", gate=gate) == 1.0, "empty stripped, not consuming"
    assert O("AAA", "BBB;BBB;AAA", gate=gate) == 1.0 / 3, "dup decoy consumes"
    assert O("AAA", "AAA;AAA", gate=gate) == 1.0, "dup of truth, first match wins"
    assert O("AAA", "INVALID_X;AAA", gate=gate) == 0.5, "invalid consumes, gate skips"
    assert O("AAA", ";BBB;BBB;INVALID_X;AAA", gate=gate) == 0.25, "mixed case"
    deep = ";".join(["D"] * 25 + ["AAA"])
    assert O("AAA", deep, gate=gate) == 0.0, "truth past k=25"
    assert O("AAA", "BBB;CCC", gate=gate) == 0.0, "truth absent"
    assert O("AAA", "", gate=gate) == 0.0, "empty cell"
    assert O("", "AAA;BBB", gate=gate) == 0.0, "no truth"
    # legacy and board reference points (documents the half-wrong directions)
    assert M.reciprocal_rank("AAA", ["", "AAA", "BBB"]) == 1.0, "legacy matches official on empties"
    assert M.reciprocal_rank_board("AAA", ["", "AAA", "BBB"]) == 0.5, "board wrong on empties"
    assert M.reciprocal_rank("AAA", ["BBB", "BBB", "AAA"]) == 0.5, "legacy wrong on dups"
    assert M.reciprocal_rank_board("AAA", ["BBB", "BBB", "AAA"]) == 1.0 / 3, "board matches official on dups"


def test_rank_law_n2():
    # M1761: N/2 bars, closed-form no-list fns, tensor-verified (worker 0.285ms).
    # hit@k = min(n,k)/n; median rank (n+1)/2; median MRR = 1/ceil(med) in-k else 0.
    assert abs(M.random_hit_at_k(97, 50) - 50 / 97) < 1e-12, "full hit@50"
    assert abs(M.random_median_rank(97) - 49.0) < 1e-12, "full median rank"
    assert abs(M.score_for_rank(49, 50) - 1 / 49) < 1e-12, "full median MRR@50"
    assert M.random_median_mrr(97, 25) == 0.0, "full median 49 past k=25"
    assert abs(M.random_hit_at_k(40, 20) - 0.5) < 1e-12, "8.5ppm hit@20 exact"
    assert M.random_median_mrr(40, 20) == 0.0, "med 21 past k=20 -> 0, not 0.05"
    assert abs(M.random_median_mrr(40, 25) - 1 / 21) < 1e-12, "8.5ppm median MRR@25"
    assert abs(M.random_hit_at_k(21, 10) - 10 / 21) < 1e-12, "K10 hit@10"
    assert M.random_median_mrr(21, 10) == 0.0, "K10 med 11 past k=10 -> 0"
    assert abs(M.random_median_mrr(21, 25) - 1 / 11) < 1e-12, "K10 median MRR@25"
    # mean MRR closed form == brute tensor sum (EXACT x3 in worker check)
    import math as _m
    for n, k in ((97, 50), (40, 20), (21, 10)):
        top = min(n, k)
        brute = sum(1.0 / r for r in range(1, top + 1)) / n
        assert abs(M.random_mean_mrr(n, k) - brute) < 1e-15, "mean closed==brute n=%d k=%d" % (n, k)
    assert M.score_for_rank(0, 25) == 0.0 and M.score_for_rank(26, 25) == 0.0, "out-of-k is 0"


def test_top25_gate():
    # M1762: top25 only once repeated-run median reaches top25.
    assert M.reaches_top25([49] * 5) is False, "full med49 stays at N/2"
    assert M.reaches_top25([21] * 5) is True, "ppm med21 inside top25"
    assert M.reaches_top25([11] * 5) is True, "K10 med11 inside top25"
    assert M.reaches_top25([30, 28, 26, 24, 22]) is False, "med26 not yet"
    assert M.reaches_top25([24, 22, 20, 18]) is True, "even med21 qualifies"
    assert M.reaches_top25([]) is False and M.reaches_top25(None) is False, "no runs never qualifies"
    assert M.median_of_ranks([3, 1, 2]) == 2.0, "odd median"
    assert M.median_of_ranks([4, 1, 3, 2]) == 2.5, "even median averages"


def test_pool_laws_main_look():
    # M1763: every law that brings N down, median rank as the direct number.
    # Main look: MEDIAN RANK 48.95 -> 20.5 -> 10.8. That is the number to watch.
    chain = M.law_chain()
    assert len(chain) == 3, "three banked pools"
    meds = [c["median_rank"] for c in chain]
    assert abs(meds[0] - 48.95) < 1e-9, "full med %r" % (meds[0],)
    assert abs(meds[1] - 20.5) < 1e-9, "ppm med %r" % (meds[1],)
    assert abs(meds[2] - 10.8) < 1e-9, "K10 med %r" % (meds[2],)
    # each step strictly brings the number down
    assert meds[0] > meds[1] > meds[2], "laws must shrink median rank"
    # shrink factors (measured): ppm ~2.42x, formula ~4.70x vs full, ~1.94x vs ppm
    assert abs(chain[1]["shrink_vs_full"] - 96.9 / 40.0) < 1e-9, "ppm shrink"
    assert abs(chain[2]["shrink_vs_full"] - 96.9 / 20.6) < 1e-9, "formula shrink"
    assert abs(chain[2]["shrink_vs_prev"] - 40.0 / 20.6) < 1e-9, "formula vs ppm"
    # median MRR main-look (@25/All): 0 -> 1/21 -> 1/11
    assert chain[0]["median_mrr"] == 0.0, "full med49 past 25"
    assert abs(chain[1]["median_mrr"] - 1 / 21) < 1e-12, "ppm 1/21"
    assert abs(chain[2]["median_mrr"] - 1 / 11) < 1e-12, "K10 1/11"


def test_floor_is_median():
    # M1764 corrected R12: floor = random MEAN MRR@25 (leaderboard estimand).
    # Median rank stays the gate/main-look; median-proxy is NOT the floor.
    assert M.pool_floor(97) == M.random_mean_mrr(97, M.K), "floor is mean"
    assert abs(M.pool_floor(40) - 0.09539) < 1e-3, "ppm floor %r" % (M.pool_floor(40),)
    assert abs(M.pool_floor(21) - 0.17359) < 1e-3, "K10 floor %r" % (M.pool_floor(21),)
    assert M.pool_floor(97) < M.pool_floor(40) < M.pool_floor(21), "shrinking N raises floor"
    assert M.random_median_mrr(40, 25) != M.pool_floor(40), "median-proxy is not floor (R12)"


def test_inf_rank_bigN():
    # M1768: ranks fall to infinity via formula (no table/list); big-N parallel drives out luck.
    assert M.score_for_rank_inf(1) == 1.0 and abs(M.score_for_rank_inf(10**9) - 1e-9) < 1e-18
    assert M.score_for_rank_inf(0) == 0.0 and M.score_for_rank_inf(-5) == 0.0
    assert M.score_for_rank_inf("x") == 0.0, "non-numeric no rank"
    # large-N laws hold exactly: median (N+1)/2, mean H(min(N,25))/N at N=100k
    for n in (1000, 10000, 100000):
        assert abs(M.random_median_rank(n) - (n + 1.0) / 2.0) < 1e-9, "median n=%d" % n
        top = min(n, M.K)
        brute = sum(1.0 / r for r in range(1, top + 1)) / n
        assert abs(M.random_mean_mrr(n, M.K) - brute) < 1e-15, "mean n=%d" % n
    # every rank gets a score: r = data
    assert abs(sum(M.score_for_rank_inf(r) for r in (1, 2, 4)) - (1 + 0.5 + 0.25)) < 1e-12


def _easy_set():
    return [
        {"id": "a", "formula": "C6H12O6", "mass": 180.06339},
        {"id": "b", "formula": "C12H22O11", "mass": 342.11622},
        {"id": "c", "formula": "C5H5N5", "mass": 135.05450},
        {"id": "d", "formula": "C9H8O4", "mass": 180.04226},
        {"id": "e", "formula": "C2H6O", "mass": 46.04187},
        {"id": "f", "formula": "C7H6O2", "mass": 122.03678},
    ]


def test_singleton_easy_mrr_one():
    # M1773: 1-of-1 easy atoms (no isomers/tautomers): keep all 6, self MRR 1.0.
    easy = _easy_set()
    assert len(M.select_singletons(easy)) == 6, "all 1-of-1 kept"
    r = M.self_rank_mrr(easy)
    assert r["n"] == 6 and abs(r["mrr"] - 1.0) < 1e-12, "easy MRR %r" % (r,)
    # isomer pair (same formula, same mass): singletons drops both, MRR drops.
    full = easy + [{"id": "g1", "formula": "C3H6O2", "mass": 74.03680},
                   {"id": "g2", "formula": "C3H6O2", "mass": 74.03680}]
    assert len(M.select_singletons(full)) == 6, "isomer pair dropped"
    r2 = M.self_rank_mrr(full)
    assert abs(r2["mrr"] - 11 / 12) < 1e-9, "isomer MRR %r" % (r2,)
    assert r2["mrr"] < 1.0, "isomers cost"


def _spectrum_set():
    import sys as _s
    _s.path.insert(0, "src")
    from mscpu import input_plugs as _IP
    spec = [("a", 1.0), ("e", 1.0), ("f", 1.0), ("c", 1.0), ("d", 1.0),
            ("b", 1.0), ("h1", 8.0), ("h2", 8.0), ("h3", 8.0)]
    forms = {"a": "C6H12O6", "e": "C2H6O", "f": "C7H6O2", "c": "C5H5N5",
             "d": "C9H8O4", "b": "C12H22O11",
             "h1": "C12H22O11", "h2": "C12H22O11", "h3": "C12H22O11"}
    return [{"id": i, "formula": forms[i], "mass": _IP.formula_mass(forms[i]),
             "noise_ppm": nz} for i, nz in spec]


def test_spectrum_three_strikes():
    # M1775 (M1784 corrected: b/h1/h2/h3 share one formula_mass — exact ties
    # order by stable-sort input order, not physics; the old exact-reversed
    # expectation was float-fiction, never executable).
    spec = _spectrum_set()
    srt = M.sort_spectrum(spec)
    assert [e["id"] for e in srt] == ["e", "f", "c", "d", "a", "b", "h1", "h2", "h3"]
    assert [e["id"] for e in spec] == ["a", "e", "f", "c", "d", "b", "h1", "h2", "h3"], \
        "sort_spectrum copies: input order untouched"
    keys = [M.difficulty(e) for e in srt]
    assert all(a <= b for a, b in zip(keys, keys[1:])), "keys non-decreasing"
    rev = M.sort_spectrum(list(reversed(spec)))
    assert sorted(e["id"] for e in rev) == sorted(e["id"] for e in srt), "same multiset"
    rkeys = [M.difficulty(e) for e in rev]
    assert all(a <= b for a, b in zip(rkeys, rkeys[1:])), "reversed still sorted"
    r = M.run_levels(srt, strikes=3)
    assert r["handled"] == ["e", "f", "c", "d", "a", "b"], "frontier %r" % (r,)
    assert r["n_handled"] == 6 and r["stopped"] is True and r["stuck_at"] == "h1"
    assert r["ranks"]["h1"] == 5, "hard rank %r" % (r,)


def test_input_ratios():
    # M1767: inputs are the graph; median is the readout; not all equal.
    # Small-batch protocol: measure ratio per input, predict by math, correct.
    assert abs(M.batch_keep(40, 20.6) - 20.6 / 40.0) < 1e-12, "formula ratio"
    assert abs(M.batch_keep(96.9, 40) - 40.0 / 96.9) < 1e-12, "mass ratio"
    assert M.input_keep(None) == 1.0 and M.input_keep("molecule_id") == 1.0, "group cols no cut"
    assert M.input_keep("mass window 8.5ppm") < M.input_keep("nitrogen-rule + DBE parity"), "not all equal"
    r = M.predict_correct(96.9, ["mass window 8.5ppm", "formula filter"], 20.6)
    assert abs(r["predicted_n"] - 20.6) < 0.05, "math predicts %r" % (r["predicted_n"],)
    assert abs(r["correction"]) < 0.05, "correction ~0 when math is right"
    r2 = M.predict_correct(40, ["formula filter"], 22.0)
    assert abs(r2["correction"] - (22.0 - r2["predicted_n"])) < 1e-12, "correction = obs - pred"


def test_combo_strength():
    # M1777: which of the 12 inputs (alone or overlaid) makes the stronger
    # case, which opens the window. Test-small -> pattern -> peak -> apply.
    # 12 rows confirmed: precursor/adduct/CE/instrument/peaks x5/intens x3/id/prov.
    assert len(M.INPUTS) == 12, "twelve inputs %r" % (len(M.INPUTS),)
    # singles: mass cut is the strongest single; Nrule is a weak cut;
    # group/none keep 1.0 = window-openers (no cut).
    singles = M.single_input_table(96.9)
    assert len(singles) == 12, "one row per input"
    assert singles[0]["law"] == "mass window 8.5ppm", "strongest single %r" % (singles[0],)
    assert abs(singles[0]["predicted_n"] - 40.0) < 0.6, "mass N %r" % (singles[0],)
    assert M.input_keep("nitrogen-rule + DBE parity") == 0.85, "weak cut"
    openers = [r for r in singles if r["is_window_opener"]]
    assert len(openers) == 2 and all(o["keep"] == 1.0 for o in openers), "group/none open %r" % (openers,)
    assert M.is_window_opener_keep(1.0) is True and M.is_window_opener_keep(0.5) is False
    # pairs: mass+formula (20.6) beats mass+instrument (much larger N).
    mf = M.combo_predict(96.9, ["mass window 8.5ppm", "formula filter"])
    mi = M.combo_predict(96.9, ["mass window 8.5ppm", "instrument/CE niche prior"])
    assert abs(mf - 20.6) < 0.1, "mass+formula %r" % (mf,)
    assert mi > mf + 10, "instrument pair weaker %r" % (mi,)
    ranked = M.rank_combos(96.9, [["mass window 8.5ppm", "instrument/CE niche prior"],
                                  ["mass window 8.5ppm", "formula filter"]])
    assert ranked[0]["combo"] == ["mass window 8.5ppm", "formula filter"], "peak first %r" % (ranked,)
    assert M.pick_peak(ranked)["combo"] == ["mass window 8.5ppm", "formula filter"], "peak ratio"
    assert M.pick_peak([]) == {}, "no rank no peak"
    # survivor-conditional: mass survivors 40, mass+formula observed 22
    # (vs 20.6 predicted): cond 0.55 vs marginal 0.515, overlap ~1.07 opens
    # the window a lil vs optimistic product -> flag, but still a cut.
    cond = M.conditional_keep(40.0, 22.0)
    assert abs(cond - 0.55) < 1e-12, "cond keep %r" % (cond,)
    ov = M.overlap_factor(cond, M.input_keep("formula filter"))
    assert ov > 1.0, "overlap >1 %r" % (ov,)
    ev = M.combo_eval(96.9, ["mass window 8.5ppm", "formula filter"], 22.0)
    assert abs(ev["correction"] - (22.0 - ev["predicted_n"])) < 1e-12, "correction = obs - pred"
    assert ev["is_window_opener"] is True, "overlap flags opener-a-lil"
    assert ev["floor_obs"] < ev["floor_pred"], "observed floor weaker than optimistic"
    # observed pattern beats prediction: rank by observed N when measured.
    robs = M.rank_combos(96.9, [["mass window 8.5ppm"], ["adduct chemistry"]],
                         {("mass window 8.5ppm",): 40.0, ("adduct chemistry",): 38.0})
    assert robs[0]["combo"] == ["adduct chemistry"], "pattern over predict %r" % (robs,)
    # de novo smarter bets: strongest cut first, group/none last.
    order = M.order_bets_strongest_first(["instrument/CE niche prior",
                                          "mass window 8.5ppm", None, "formula filter"])
    assert order[0] == "mass window 8.5ppm", "strongest first %r" % (order,)
    assert order[-1] is None, "no-cut last %r" % (order,)


def test_weighted_de_novo_spectrum():
    # M1778: apply combo keeps as weights, run the de novo spectrum.
    # Base proposer is already mass-windowed: mass keep is BASE (extra=1
    # when combo is mass-only); formula adds the first real weight.
    assert M.extra_keep_for_combo(["mass window 8.5ppm"]) == 1.0, "mass is base"
    ek = M.extra_keep_for_combo(["mass window 8.5ppm", "formula filter"])
    assert abs(ek - M.input_keep("formula filter")) < 1e-12, "extra is formula keep"
    assert M.extra_keep_for_combo([]) == 1.0 and M.extra_keep_for_combo(None) == 1.0
    # uniform-cut math: rank scales with keep, capped at N, rank1 stays 1.
    w = M.apply_weights_to_rank(14, 12, ek)
    assert w["weighted_n"] == 7 and w["weighted_rank"] == 7, "h1 weighted %r" % (w,)
    assert w["beats_random"] is False, "still stuck at formula weight alone"
    w1 = M.apply_weights_to_rank(3, 1, ek)
    assert w1["weighted_rank"] == 1 and w1["beats_random"] is True, "rank1 stays"
    assert M.apply_weights_to_rank(0, 0, ek)["weighted_n"] == 0, "no pool no rank"
    # empty combo = unweighted run (same ranks, same frontier).
    import sys as _s
    _s.path.insert(0, "src")
    spec = _spectrum_set()
    srt = M.sort_spectrum(spec)
    base = M.run_levels(srt)
    wempty = M.run_weighted_levels(srt, [])
    assert wempty["ranks"] == base["ranks"], "empty weights change nothing"
    assert wempty["handled"] == base["handled"] and wempty["stuck_at"] == base["stuck_at"]
    assert wempty["extra_keep"] == 1.0
    # measured peak (mass+formula): easy 6 still handled, h1 still stuck.
    wpeak = M.run_weighted_levels(srt, ["mass window 8.5ppm", "formula filter"])
    assert wpeak["handled"] == base["handled"], "peak keeps easy %r" % (wpeak,)
    assert wpeak["stuck_at"] == "h1" and wpeak["weighted_ns"]["h1"] == 3
    assert wpeak["weighted_ranks"]["h1"] == 3, "h1 6/5->3 %r" % (wpeak,)
    # full-stack PREDICTED peak: extra cuts drive h1 to sole survivor
    # (truth-survives assumption; real batch must confirm or kill it).
    full = [L["name"] for L in M.NICHE_LAWS]
    wfull = M.run_weighted_levels(srt, full)
    assert wfull["weighted_ns"]["h1"] == 1 and wfull["weighted_ranks"]["h1"] == 1
    assert wfull["n_handled"] > base["n_handled"], "weights push frontier PREDICTED"
    assert wfull["stopped"] is False, "full-stack clears the 9 %r" % (wfull,)


TEN_LAWS = [L for L in M.NICHE_LAWS if L["name"] not in (
    "CCS / ion-mobility orthogonality", "valence/DBE feasibility",
    "closed-shell electron parity", "spectral-entropy band")]


def test_exhaustive_combos():
    # M1779: all 12 inputs -> 10 distinct laws -> 2^10 = 1024 combos.
    # Pinned to the 10-law universe (G3 adds CCS as 11th; covered separately).
    ranked = M.all_combos_ranked(96.9, laws=TEN_LAWS)
    assert len(ranked) == 1024, "exhaustive %r" % (len(ranked),)
    assert ranked[-1]["combo"] == [] and abs(ranked[-1]["predicted_n"] - 96.9) < 1e-9
    peak = M.pick_peak(ranked)
    assert len(peak["combo"]) == 10 and peak["predicted_n"] < 1.2, "full-stack peak %r" % (peak,)
    assert M.law_status("mass window 8.5ppm") == "MEASURED"
    assert M.law_status("adduct chemistry") == "PREDICTED" and M.law_status(None) == ""
    # measured-only peak: mass+formula (the safe peak banked so far).
    bmeas = M.best_measured_combo(ranked)
    assert sorted(bmeas["combo"]) == sorted(["mass window 8.5ppm", "formula filter"])
    assert abs(bmeas["predicted_n"] - 20.6) < 0.1, "measured peak %r" % (bmeas,)
    assert M.best_measured_combo([]) == {}, "no rank no peak"
    # cheapest flips for h1 (14,12): no single flips, full-stack does;
    # minimal list is sorted fewest-laws first and non-empty.
    flips = M.minimal_flip_combos(14, 12, ranked)
    assert flips, "something must flip h1 PREDICTED"
    assert all(f["weighted_n"] >= 1 and f["weighted_rank"] >= 1 for f in flips)
    assert flips == sorted(flips, key=lambda d: (d["n_laws"], d["extra_keep"])), "cheapest first"
    singles_flip = [f for f in flips if f["n_laws"] <= 1]
    assert singles_flip == [], "no single flips h1 %r" % (singles_flip,)
    assert M.minimal_flip_combos(3, 1, ranked) == [], "rank1 needs no flip"
    assert M.minimal_flip_combos(0, 0, ranked) == [], "no pool no flip"


def test_parallel_cheapest():
    # M1780: parallel lane — one base, all combos scored, no re-enumeration.
    # Synthetic spectrum mirroring the real shape: six rank1 + three 14/12.
    base = [{"id": i, "n": 3, "rank": 1} for i in ("e", "f", "c", "d", "a", "b")]
    base += [{"id": i, "n": 14, "rank": 12} for i in ("h1", "h2", "h3")]
    ranked = M.all_combos_ranked(96.9, laws=TEN_LAWS)
    scored = M.score_combos_on_base(base, ranked)
    assert len(scored) == 1024, "all combos scored %r" % (len(scored),)
    # best-first: most handled, then cheapest.
    assert scored[0]["n_handled"] == 9, "best clears %r" % (scored[0],)
    assert scored[0]["n_laws"] == 4, "cheapest flip is 4-law %r" % (scored[0],)
    assert scored[0]["stopped"] is False and scored[0]["stuck_at"] is None
    # empty combo holds the base frontier (6, stuck h1).
    empty = [r for r in scored if r["combo"] == []][0]
    assert empty["n_handled"] == 6 and empty["stuck_at"] == "h1" and empty["stopped"] is True
    # every row keeps the strikes contract: stopped iff 3rd miss ends it.
    clearing = [r for r in scored if r["n_handled"] == 9]
    assert len(clearing) == 266, "same 266 flips as minimal list %r" % (len(clearing),)
    assert M.score_combos_on_base([], ranked) == [], "no base no scores"
    assert M.score_combos_on_base(base, []) == [], "no combos no scores"


def test_matrix_lane():
    # M1781: few small combos -> matrix prices each law (stays/goes, by how much).
    names = [L["name"] for L in M.NICHE_LAWS]
    cheapest4 = ["formula filter", "adduct chemistry",
                 "isotope M+1/M+2 gate", "fragment-subformula tree"]
    cover = M.swap_cover(cheapest4, names)
    assert cover[0] == cheapest4 and len(cover) == 1 + (len(names) - len(cheapest4)), \
        "base + unseen swaps %r" % (cover,)
    assert M.swap_cover([], ["a", "b"]) == [[], ["a"], ["b"]], "empty base"
    # one swap prices one law: swap fragtree (0.6) for neutloss -> 0.7.
    base_obs = M.combo_predict(96.9, cheapest4)
    swap_nl = cheapest4[:-1] + ["neutral-loss consistency"]
    swap_obs = M.combo_predict(96.9, swap_nl)
    assert abs(M.price_swapped_law(base_obs, swap_obs, 0.6) - 0.7) < 1e-9, "swap prices"
    assert M.price_swapped_law(0, swap_obs, 0.6) == 0.0 and M.price_swapped_law(base_obs, swap_obs, 0) == 0.0
    # full-rank design (empty + 10 singles, 11 small runs) recovers every
    # keep exactly on product data: resid ~0, optimum = exhaustive peak.
    design = [[]] + [[n] for n in names]
    obs_exact = [{"combo": c, "observed_n": M.combo_predict(96.9, c)} for c in design]
    fit = M.fit_keep_logs(96.9, obs_exact, names)
    assert fit["n_rows"] == len(design) and fit["max_abs_resid"] < 1e-6, "exact fit %r" % (fit,)
    for n in names:
        assert abs(fit["keeps"][n] - M.input_keep(n)) < 1e-6, "recovers %s %r" % (n, fit["keeps"][n])
    # overlap observation: mass+formula observed 22 not 20.6 -> fitted
    # formula keep lands on the CONDITIONAL 0.55, not marginal 0.515.
    obs_ov = [{"combo": ["mass window 8.5ppm"], "observed_n": 40.0},
              {"combo": ["mass window 8.5ppm", "formula filter"], "observed_n": 22.0}]
    fit2 = M.fit_keep_logs(96.9, obs_ov, ["mass window 8.5ppm", "formula filter"])
    assert abs(fit2["keeps"]["formula filter"] - 0.55) < 1e-9, "conditional %r" % (fit2,)
    assert fit2["max_abs_resid"] < 1e-9, "two rows two unknowns exact"
    assert M.fit_keep_logs(0, obs_exact, names)["n_rows"] == 0, "no base no fit"
    assert M.fit_keep_logs(96.9, [], names)["n_rows"] == 0, "no rows no fit"


def test_niche_overlay():
    # M1765: niches = more axioms. Overlay measured laws first, then hypotheses.
    laws = list(M.NICHE_LAWS)
    assert all(0.0 < float(l["keep"]) <= 1.0 for l in laws), "keeps are fractions"
    # measured overlay reproduces K10: 96.9 * ppm * formula ~= 20.6
    n_meas = M.overlay_n(96.9, laws[:2])
    assert abs(n_meas - 20.6) < 0.05, "measured overlay %r" % (n_meas,)
    # more laws never grow N; floors never drop while N>=1 (M1788: past N<1 the
    # pool model is exhausted — "0.48 molecules" is fiction, the batch decides).
    ns, floors = [], []
    for i in range(1, len(laws) + 1):
        r = M.overlay_floor(96.9, laws[:i])
        ns.append(r["n"])
        floors.append(r["floor"])
    assert all(b <= a + 1e-12 for a, b in zip(ns, ns[1:])), "N shrinks monotonically"
    big = [(n, f) for n, f in zip(ns, floors) if int(round(n)) >= 1]
    assert all(b + 1e-12 >= a for (_, a), (_, b) in zip(big, big[1:])), \
        "floor rises monotonically (N>=1) %r" % (floors,)
    assert ns[-1] < 1.0, "full-stack below one molecule: model exhausted %r" % (ns[-1],)
    # full-hypothesis overlay is PREDICTED direction: median -> ~1 (optimistic)
    full = M.overlay_floor(96.9, laws)
    assert full["median_rank"] < 2.0, "stacked laws drive median to ~1, PREDICTED %r" % (full,)
    assert big[-1][1] > floors[1], "deepest N>=1 stack must beat measured floor to keep"

def test_n50_cheapest4_rounding():
    # M1783 N50 batch (JS mirror, exact keeps): uniform-cut rounding can
    # HURT a borderline query - the weight is a falsifier, not a free win.
    c4 = ["formula filter", "adduct chemistry",
          "isotope M+1/M+2 gate", "fragment-subformula tree"]
    assert abs(M.extra_keep_for_combo(c4) - 0.0927) < 1e-9, "cheapest-4 ek"
    # base (n=5, rank=2) beats random (2 < 3.0); cut ek=0.6 -> wn=3, wr=2,
    # median 2.0, 2 < 2.0 false -> miss. Same strikes, opposite verdict.
    w = M.apply_weights_to_rank(5, 2, 0.6)
    assert (w["weighted_n"], w["weighted_rank"]) == (3, 2), "rounding %r" % (w,)
    assert w["beats_random"] is False, "weight hurts here"
    assert 2 < (5 + 1.0) / 2.0, "base beats random"

def test_ccs_law():
    # G3: 11th law from sidecar (IsoMobil: ion mobility semiorthogonal to MS).
    # PREDICTED 0.7 until a batch measures it; apparatus now spans 2^11=2048.
    laws = list(M.NICHE_LAWS)
    assert len(laws) == 14, "ten + CCS + valence + parity + entropy %r" % (len(laws),)
    ccs = [L for L in laws if L["name"] == "CCS / ion-mobility orthogonality"][0]
    assert ccs["keep"] == 0.7 and ccs["status"] == "PREDICTED", "hypothesis %r" % (ccs,)
    assert M.input_keep(ccs["name"]) == 0.7, "wired into keeps"
    assert M.law_status(ccs["name"]) == "PREDICTED", "status surfaced"
    ranked = M.all_combos_ranked(96.9)
    assert len(ranked) == 2 ** len(laws), "2^laws combos %r" % (len(ranked),)
    assert ranked[0]["predicted_n"] < 1.0, "full-11 peak below 1 %r" % (ranked[0],)
    assert ranked[-1]["combo"] == [] and ranked[-1]["predicted_n"] == 96.9, "tail still empty"
    # overlay stays monotonic with the 11th law included.
    ns = [M.overlay_n(96.9, laws[:i]) for i in range(1, len(laws) + 1)]
    assert all(b <= a + 1e-12 for a, b in zip(ns, ns[1:])), "N shrinks monotonically"
    assert M.extra_keep_for_combo(["formula filter", ccs["name"]]) == (20.6 / 40.0) * 0.7

def test_it_laws():
    # M1787 IT lane: lossless valence (MEASURED) + entropy band (PREDICTED).
    # Lossless proof is analytic (DBE>=0 => H<=2C+N+2<=cap) and executable below.
    import re as _re
    for f in ("C6H12O6", "C12H22O11", "C2H6O", "C5H5N5", "C9H8O4", "C3H7NO2"):
        counts = {}
        for el, num in _re.findall(r"([A-Z][a-z]?)(\d*)", f):
            counts[el] = counts.get(el, 0) + (int(num) if num else 1)
        c, h, nn = counts.get("C", 0), counts.get("H", 0), counts.get("N", 0)
        assert c - h / 2 + nn / 2 + 1 >= 0, "DBE>=0 %s" % (f,)
        assert h <= 2 * c + 2 + nn + 2, "cap holds %s" % (f,)
    v = [L for L in M.NICHE_LAWS if L["name"] == "valence/DBE feasibility"][0]
    assert v["status"] == "MEASURED" and abs(v["keep"] - 47.0 / 50.0) < 1e-9, "measured %r" % (v,)
    p = [L for L in M.NICHE_LAWS if L["name"] == "closed-shell electron parity"][0]
    assert p["status"] == "MEASURED" and abs(p["keep"] - 31.0 / 47.0) < 1e-9, "measured %r" % (p,)
    assert M.input_keep("closed-shell electron parity") == p["keep"]
    assert M.law_status("closed-shell electron parity") == "MEASURED"
    e = [L for L in M.NICHE_LAWS if L["name"] == "spectral-entropy band"][0]
    assert e["status"] == "PREDICTED" and e["keep"] == 0.8, "hypothesis %r" % (e,)
    assert M.input_keep("valence/DBE feasibility") == v["keep"]
    assert M.input_keep("spectral-entropy band") == 0.8
    # base component: excluded from extra like the mass window (no double count).
    assert M.extra_keep_for_combo(["mass window 8.5ppm", "valence/DBE feasibility",
                                   "closed-shell electron parity"]) == 1.0
    assert M.law_status("spectral-entropy band") == "PREDICTED"


def test_simplex_lp():
    # M1787 solved-math: max 3x+5y s.t. x+y<=4, x<=2, y<=3 -> 18 at (1,3).
    r = M._simplex_max([3.0, 5.0], [[1.0, 1.0], [1.0, 0.0], [0.0, 1.0]], [4.0, 2.0, 3.0])
    assert r["status"] == "ok" and abs(r["optimum"] - 18.0) < 1e-9, "%r" % (r,)
    assert abs(r["x"][0] - 1.0) < 1e-9 and abs(r["x"][1] - 3.0) < 1e-9, "%r" % (r,)
    u = M._simplex_max([1.0], [[-1.0]], [1.0])
    assert u["status"] == "unbounded", "max x s.t. x>=-1 %r" % (u,)
    assert M._simplex_max([1.0], [[1.0]], [-1.0])["status"] == "bad-input", "needs b>=0"
    assert M._simplex_max([], [], [])["status"] == "bad-input", "no vars no LP"
    assert M.design_next_batch([1.0], [[-1.0]], [1.0])["status"] == "bad-input", "costs>=0"


def test_design_batch():
    # M1787: two budgets; LP respects both and beats-or-ties greedy-by-ratio.
    values = [10.0, 10.0, 15.0, 7.0]
    costs = [[9.0, 1.0, 5.0, 4.0], [1.0, 9.0, 5.0, 4.0]]
    budgets = [10.0, 10.0]
    r = M.design_next_batch(values, costs, budgets)
    assert r["status"] == "ok", "%r" % (r,)
    assert all(-1e-9 <= w <= 1.0 + 1e-9 for w in r["weights"]), "box %r" % (r,)
    for k in range(2):
        used = sum(costs[k][i] * r["weights"][i] for i in range(4))
        assert used <= budgets[k] + 1e-6, "budget %d %r" % (k, r)
    order = sorted(range(4), key=lambda i: -values[i] / max(costs[0][i], 1e-9))
    gw = [0.0] * 4
    u1 = u2 = 0.0
    for i in order:
        if u1 + costs[0][i] <= 10.0 + 1e-9 and u2 + costs[1][i] <= 10.0 + 1e-9:
            gw[i] = 1.0
            u1 += costs[0][i]
            u2 += costs[1][i]
    gval = sum(values[i] * gw[i] for i in range(4))
    assert r["value"] >= gval - 1e-6, "LP>=greedy %r vs %r" % (r["value"], gval)


def test_lad_robust():
    # M1787: one corrupted observation pulls LS off truth; LAD holds.
    names = ["adduct chemistry", "isotope M+1/M+2 gate"]
    true = {"adduct chemistry": 0.5, "isotope M+1/M+2 gate": 0.6}
    clean = [{"combo": ["adduct chemistry"], "observed_n": 96.9 * 0.5},
             {"combo": ["isotope M+1/M+2 gate"], "observed_n": 96.9 * 0.6},
             {"combo": ["adduct chemistry", "isotope M+1/M+2 gate"],
              "observed_n": 96.9 * 0.5 * 0.6}]
    lad = M.lad_fit_keeps(96.9, clean, names)
    assert lad["n_rows"] == 3 and lad["max_abs_resid"] < 1e-6, "clean exact %r" % (lad,)
    bad = clean + [{"combo": ["adduct chemistry"], "observed_n": 96.9 * 0.5 * 3.0}]
    ls2 = M.fit_keep_logs(96.9, bad, names)
    lad2 = M.lad_fit_keeps(96.9, bad, names)
    def err(f):
        return sum(abs(f["keeps"][k] - true[k]) for k in names)
    assert err(lad2) < err(ls2), "LAD more robust %r vs %r" % (lad2["keeps"], ls2["keeps"])
    assert err(lad2) < 0.05, "LAD holds truth %r" % (lad2["keeps"],)
