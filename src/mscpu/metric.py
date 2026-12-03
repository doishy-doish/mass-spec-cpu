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
    """rows: list of (molecule_id, smiles_cell). Returns violation strings."""
    errs, seen = [], set()
    for i, (mid, cell) in enumerate(rows):
        if not mid or cell is None:
            errs.append(f"row{i}: missing column")
            continue
        if mid in seen:
            errs.append(f"row{i}: repeated {mid}")
        seen.add(mid)
        if len(cell.split(";")) > 25:
            errs.append(f"row{i}: >25 guesses")
    return errs
