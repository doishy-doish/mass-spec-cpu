# LEGALITY CHECKLIST — CASMI26 (Enveda Molecule ID, ends Dec-14)

Sources: competition Overview "Code Requirements" + Official Rules §§6, B(7), C(6)
(banked: scratch/casmi-overview.md, scratch/casmi-rules.txt, scratch/stack-rules-all.json).
Re-check against the live competition page before final submission — organizers
may update the timeline/rules.

## Submission mechanics (hard gates — the Submit button enforces these)
- [ ] Notebook-only submission, committed (Submit active only after commit).
- [ ] `submission.csv` exact filename; header `molecule_id,smiles`; ≤25 `;`-joined
      SMILES per molecule_id, best-guess-first; every test molecule_id exactly once.
- [ ] Runtime ≤ 9h CPU (≤ 9h GPU if GPU kernel). Extrapolate from n≥200 before boarding.
- [ ] Internet access DISABLED in the kernel. Anything needing network fails dead.

## Pace / eligibility
- [ ] Entered before Dec-7 entry deadline (done — already entered).
- [ ] ≤ 5 submissions/day. Final deadline Dec-14 11:59 PM UTC.
- [ ] Team ≤ 5; team mergers only before Dec-7; one account (multi-account = ban).

## External data & tools (§6: public + free + equally accessible, or reasonableness test)
- [ ] ALLOWED, verified: COCONUT (open), MassBank/GNPS public splits, pip/crates
      packages (pyarrow, zstd, sklearn, lightgbm, parquet/arrow — all OSS, free).
- [ ] RDKit: offline use only (no network fetch inside kernel).
- [ ] DEFAULT-NO until license pinned: NIST packs, commercial libs, geo-restricted
      datasets, paid APIs/LLMs (reasonableness standard: license cost near prize
      money fails). N8 47.7M tier still owes its pin+license check.
- [ ] Our own code in any language (incl. Rust ports, new deps built CI-side) is
      always fine — it is not external data.

## Winner obligations (§B(7), §C(6) — bind on prize, prepare from day one)
- [ ] Code + submission licensable Apache-2.0 or CC-BY-4.0 (no proprietary blobs
      in the submission path; incompatible-licensed pretrained models excluded).
- [ ] Reproducible: methodology write-up + code repo + environment description +
      training AND inference code delivered.

## Kernel walls (derived from internet-off + 9h — these are where lanes die)
- [ ] Kernel NEVER apt/pip/cargo-installs from network. All artifacts prebuilt
      and bundled: `binvec` binary, `data/slim` store, `fp_mlp`/`lgbm` weights.
- [ ] No slim rebuild inside the kernel (needs crates.io + ~1h — CI-only step).
- [ ] No full-pool scans without a timed n≥200 extrapolation first.
- [ ] Kernel source parity: verify `andralemisquitta/mass-spec-infer-v1` bundles
      the CURRENT committed binary+store before every scored submission
      (stale-artifact submits are the classic silent zero). [OWNER: submission boarding]

## Python bare minimum (A3 single-engine law — ENGINE-SWAP 2026-11-22, user order)
- [ ] Rust owns ALL compute: clean/quantize/encode/Morgan/channels/funnel/fusion/
      rank/neutrals/structs (rust-bitvec sengine/structs + rust-chem).
- [ ] Python keeps ONLY: parquet load, mask splits, pool shortlists (numpy bisect),
      snake-draft sharding, output assembly, heartbeats, submission-spec (metric.py).
- [ ] No RDKit anywhere. No Python backup of any channel math. Deleted modules
      (`spectra`, `binary`, `chem`, `fingerprints`, `rust_score`) stay deleted.
- [ ] Guard: `tests/test_single_engine.py` runs in gates — red means the change is
      wrong, never the test. Standard: `tools/ENGINE_STANDARD.md`.
- [ ] Reference/oracle scripts (e.g. `scripts/build_slim.py`, `scripts/heartbeat.py`)
      are NOT compute — builders, test oracles, and heartbeat logging are allowed
      and explicitly listed above. Production compute still ships in Rust.

## Change verdicts (append-only; newest first)
- 2026-12-02 `binvec build-slim` (Rust port of scripts/build_slim.py):
  LEGAL. Own code; new deps (parquet/arrow crates) are Apache/MIT, free,
  public. Runs CI-side only (network OK); kernel consumes the prebuilt store,
  never builds. No rescoring/reboarding needed beyond the normal gates→slimbuild
  chain. Verifier: gates task (build + builder-equivalence test).
