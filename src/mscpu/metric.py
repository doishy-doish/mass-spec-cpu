"""Competition metric: MRR@25 on InChIKey14 (stereo-free).

Clean-room implementation of the published rule. Truth keys come from the
data's inchikey14 column; the retrieval engine (Rust) returns ranked key
lists, and these helpers score them. Kept in Python as the competition-spec
layer (data plumbing + rule definition, not compute). No RDKit dependency.
"""
from __future__ import annotations

K = 25


def reciprocal_rank(truth_key: str | None, candidate_keys: list, k: int = K) -> float:
    if not truth_key:
        return 0.0
    seen: set = set()
    rank = 0
    for c in candidate_keys:
        if not c or c in seen:
            continue  # unparsable and duplicate keys do not consume a rank slot
        seen.add(c)
        rank += 1
        if rank > k:
            break
        if c == truth_key:
            return 1.0 / rank
    return 0.0


def mrr_at_k(truth: dict, preds: dict, k: int = K) -> float:
    if not truth:
        return 0.0
    return sum(reciprocal_rank(t, preds.get(m, []), k) for m, t in truth.items()) / len(truth)

def reciprocal_rank_board(truth_board_key, board_keys, k=K) -> float:
    """Board-exact MRR@25 (Evaluation page, verbatim rule).

    rank_u = position (1-based, RAW list positions — dups/empties/invalids
    consume slots) of the first guess whose board-key (RDKit tautomer canon
    -> InChIKey14) equals the truth board-key. 0 if none within k.
    SUPERSEDED by reciprocal_rank_official (E92): the official code strips
    empties BEFORE ranking, so empties do NOT consume slots. Kept for
    historical sub-arm receipts only; new grading uses the official fn.
    Callers map cell SMILES through the boardkey exception map first
    (absent => identity); filed pipelines sanitize, so filed rows score
    identically under legacy and board semantics.
    """
    if not truth_board_key:
        return 0.0
    for i, c in enumerate(board_keys or []):
        if i >= k:
            break
        if c and c == truth_board_key:
            return 1.0 / (i + 1)
    return 0.0


def reciprocal_rank_official(truth_key, cell, k=K, gate=None, canon=None):
    """Verbatim port of metric/casmi-mean-reciprocal-rank (E92).

    cell: raw ';'-joined submission cell. Empties are stripped BEFORE
    ranking; every surviving entry consumes a rank slot whether it is a
    duplicate, unparsable, or fails the formula gate. First canon-match
    wins 1.0/rank. gate(g)->bool (default: always True);
    canon(g)->key (default: identity; production passes the RDKit
    tautomer-canon boardkey map).
    """
    if not truth_key:
        return 0.0
    if not isinstance(cell, str):
        return 0.0
    parsed = [c.strip() for c in cell.split(";")]
    parsed = [c for c in parsed if c]
    g = gate or (lambda _: True)
    c14 = canon or (lambda s: s)
    for rank, guess in enumerate(parsed, start=1):
        if rank > k:
            break
        if not g(guess):
            continue
        if c14(guess) == truth_key:
            return 1.0 / rank
    return 0.0


def parse_cell(cell: str) -> list:
    if not isinstance(cell, str) or not cell.strip():
        return []
    return [s.strip() for s in cell.split(";") if s.strip()]


def validate_submission(rows: list) -> list:
    """rows: list of (molecule_id, smiles_cell). Returns violation strings.

    V6-hardened (2026-12-14): mirrors official metric/casmi-mean-reciprocal-rank
    score() validation (missing columns, empty file, NaN in required cols, dup
    molecule_id, 0 guesses, >25 guesses) plus validator-strict extras (empty
    tokens from trailing ';'/';;', dup candidates in-row, pandas-NA-like tokens
    as writer hygiene). Clean writer output returns [] as before; anything the
    scorer or validator would reject returns non-empty. Sodium rule: emit
    '[Na+]', never bare 'Na' (bare 'Na' is flagged NA-like by design, matching
    the T11 JS gate).
    """
    NA_TOKENS = {"nan", "na", "n/a", "null", "none", "nat", "inf", "-inf"}
    errs, seen = [], set()
    if not rows:
        return ["file: empty (Submission is empty)"]
    for i, (mid, cell) in enumerate(rows):
        if mid is None or (isinstance(mid, str) and mid.strip() == ""):
            errs.append(f"row{i}: missing column")
            continue
        if not isinstance(mid, str):
            errs.append(f"row{i}: NaN in required columns")
            continue
        if isinstance(mid, str) and mid.strip().lower() in NA_TOKENS:
            errs.append(f"row{i}: NaN in required columns")
            continue
        if mid in seen:
            errs.append(f"row{i}: repeated {mid}")
        seen.add(mid)
        if cell is None or isinstance(cell, float) or not isinstance(cell, str):
            errs.append(f"row{i}: NaN in required columns")
            continue
        raw_toks = cell.split(";")
        toks = [c.strip() for c in raw_toks]
        n_empty = sum(1 for c in toks if c == "")
        if n_empty:
            errs.append(f"row{i}: {n_empty} empty tokens")
        non_empty = [c for c in toks if c != ""]
        if not non_empty:
            errs.append(f"row{i}: No guesses for {mid}")
            continue
        if len(non_empty) > 25:
            errs.append(f"row{i}: >25 guesses ({len(non_empty)})")
        for c in non_empty:
            if c.lower() in NA_TOKENS:
                errs.append(f"row{i}: pandas-NA-like token {c!r}")
                break
        if len(set(non_empty)) != len(non_empty):
            errs.append(f"row{i}: duplicate candidates in-row")
    return errs


def val2x_fuse_rrf(lists) -> list:
    """Per-molecule RRF fusion over per-spectrum ranked key lists (full order).

    Same 1/(60+rank) rule as the per-attempt fuse; dedups within each list;
    empties and falsy keys skipped. Measure-only, stdlib-only (pyodide-safe).
    """
    sc = {}
    for lst in lists or []:
        seen = set()
        for i, k in enumerate(lst or []):
            if not k or k in seen:
                continue
            seen.add(k)
            sc[k] = sc.get(k, 0.0) + 1.0 / (60.0 + (i + 1))
    return sorted(sc, key=lambda k: -sc[k])


def val2x_grade_molecule(truth_key, fused_full, key_to_smi, bkmap) -> dict:
    """Board-proxy grading for one molecule (stdlib-only, pyodide-safe).

    rr_all: accepting uncapped 1/rank of first truth-key hit in fused_full.
    cell: top-25 non-empty SMILES ';'-joined (board submission shape).
    rr25: official MRR25 of the cell (canon=identity here; production passes
    the RDKit tautomer-canon boardkey map -- 1.82pct gap documented in E92).
    violations: validate_submission on the single row (empty = clean).
    """
    out = {"rr_all": 0.0, "cell": "", "rr25": 0.0, "violations": []}
    if not truth_key or not fused_full:
        return out
    for rank, k in enumerate(fused_full, start=1):
        if k and k == truth_key:
            out["rr_all"] = 1.0 / rank
            break
    smis = [str((key_to_smi or {}).get(str(k), "")) for k in (fused_full or [])]
    smis = [s for s in smis if s]
    cell = ";".join(smis[:25])
    out["cell"] = cell
    # canon models the boardkey map (SMILES -> boardkey): invert key->SMILES
    # first-occurrence-wins, mirroring the key2smi convention. Production
    # passes the RDKit tautomer-canon map here instead of this inversion.
    _inv = {}
    for _k, _s in (key_to_smi or {}).items():
        _ss = str(_s)
        if _ss and _ss not in _inv:
            _inv[_ss] = str(_k)
    _canon = lambda s: _inv.get(str(s), str(s))
    out["rr25"] = reciprocal_rank_official(truth_key, cell, canon=_canon) if cell else 0.0
    try:
        out["violations"] = validate_submission([(truth_key, cell)])
    except Exception as e:
        out["violations"] = ["grade-error: " + str(e)[:120]]
    return out
