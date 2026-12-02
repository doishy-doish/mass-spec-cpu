# LEDGER — version history of this repo (public writeups; files are free, runs cost)

> **Next-session agent: read this first.** Newest at bottom. Each entry: what
> was tested, why it is better than the last (or why it lost), the receipt.
> Deep dives live in `scratch/` (private working notes, not in this repo).
> Rules that govern every send: `scratch/mass-spec/tools/PRE_SEND.md`
> (GATE 0/0b/0c/0d/1/2/3). Docs-only pushes carry `[skip ci]` and skip gates.

## Lineage (earliest -> current)

### v0 — data staged (2026-11-21)
Kaggle `train.parquet` 3,033,286,496 B / 2,539,608 rows + `test.parquet` pulled
byte-exact. Census matches docs (2,539,608 rows / 275,810 key14). Everything
after this is measured against this file. Receipt: byte counts in session notes.

### v1 — hybrid engine (2026-11-22)
Python quantizes, Rust crate `rust-bitvec/binvec` mixes + Jaccards
(`--engine {python|rust}`). Why better: first Rust foothold, zero logic
duplication (serde_json only dep). Superseded by v3.

### v2 — binary-4096 + loss motifs (2026-11-22)
4096-bit Knuth-hash bitsets + salted neutral-loss motifs, Jaccard via
bit_count, RDKit-free. Leave-one-out (1213 rows): cosine MRR 0.776 @1427ms vs
binary-4096+loss 0.7498 @277ms (5x). Matched exam (n=297): 0.8662 vs 0.9094
(7x). Verdict: keeps ~95% of cosine at 5-7x speed — **WINNER on
speed/accuracy tradeoff**, becomes the `bin` channel family. Alternatives
beaten: cosine (accurate, too slow), binary-2048 (faster, -0.019).

### v3 — ENGINE-SWAP / one code (2026-11-22/23)
Rust owns ALL compute (clean/channels/fusion/rank/neutrals); Python keeps
load/splits/shortlists/assembly only. `test_single_engine.py` guards it
(forbidden files + snippets + no-rdkit). Why better: one implementation, no
Python/Rust drift, kernel-safe. Standing rule since.

### v4 — MEMDIET (2026-11-22)
Lazy bit layers + frame m/z/int drop with qspec stash + gc. Exact (same
encode on same inputs, parity-proven). Why better: 10GB+ RSS spike cut at no
accuracy cost.

### v5 — slim store (2026-11-23/24)
`scripts/build_slim.py` -> `rust-bitvec/slimbuild.rs`: 2.7GB prebuilt store,
cached in CI. Loader parity bit-exact (float BITS, 1-ulp fails); `slimcheck`
both sides; tamper/manifest loud. Why better: kernel never loads 3GB parquet
(train/CI-only after knob 9); converts once, reads forever.

### v6 — E1 erun (2026-11-24+)
Engine-owned store, keys-only queries (`_SE`/slim_ukeys, E1-guard family:
EMPTY-SKEYS, probe GREEN). First E1 canary RED (ukeys emptied masses ->
union 0) -> fixed same day (`slim_ukeys`, bit-identical SET+ORDER to parquet
path, proven by `-erun2` GREEN 275810/275810). Why better: per-query payload
-> row refs; preload 7.1GB -> 881MB post-trim; engine self 4MB.

### v7 — B1 held-row filter (2026-12-02)
`ensure_key` skip in Rust + `with_metadata_keys` for t2/sub + held send.
Own-key strip makes blind-honest-0 (was: lib=1.0 leak). Why better: first
honest numbers; kills the own-key fill no green path relied on.

### v8 — E2 pool mirror (2026-12-02) — DOCUMENTED LOSER, stays OUT
Engine mirror recomputes pool; parent-vs-mirror parity 36/50, 14 misses all
pool-side. Hypothesis: mirror misses parent CE/adduct/instrument filters.
Per green-only rule: not merged. Re-entry condition: pool-diff on one
mismatched qi first (queued, no blind fix).

### v9 — honesty strip + sub arm (2026-12-02)
Own-key filter (blind only) + `--arm sub` (board-exact per-molecule MRR@25,
submission-identical, violations fail-loud). `-subslim2` GREEN full-honest-0
(n=898, all channels 0.0000) on slim; `-sub1-noslim3` GREEN on parquet after
the noslim-data fix. Why better: the loop finally measures the board game,
not legacy key-MRR. Probe gap owed: verdict must RED on E2-refusal (currently
says INFRA).

### v10 — bundle recut (2026-12-02)
`task=bundle` on green main -> `kernel-bundle-46943109541`... (artifact
`kernel-bundle-46920263844`, 2,904,981,955 B). Packs: binvec + slim store +
py + wheels + weights + MANIFEST. Why better: one download, zero kernel
installs, first recut since `ea8c4a0`.

### v11 — numpy/pyarrow cut, knobs 1-9 (2026-12-02, in progress)
`src/mscpu/nh.py` stdlib shim (searchsorted/argsort-NaN-last/unique/bounds/
frombuffer/cumsum-view/char) + `tests/test_nh_parity.py` numpy-oracle
bit-exact proofs. Rewired so far: select_task + engine-query (k2),
skeys/grouping (k3), T-consumption (k4), loader lists (k5), splits (k6),
predict (k7), slim decode (k8), pyarrow out of run image (k9). Every knob:
gates GREEN + small-probe parity canary GREEN-zeros. Lesson: NaN-blind `==`
(a 500k-list dump wrote a 53MB log; compares are NaN-aware since). Remaining:
reductions under tolerance rule (k10), RNG-last in-house PCG64 + pip-drop
(k11). Import whale still alive: numpy +11.8MB, pyarrow +51.6MB (train-only).
Census: code ~305KB py (58%) vs ~219KB rs (42%).

### v12 — debugger apparatus (2026-12-02)
Phase witnesses + crash hook (CRASH-PHASE+RSS) + LEAKAUDIT + `conftest.py`
innermost-locals + PRE_SEND GATE 0c (lossless law) + 0d (debuggers everywhere:
no bare asserts, first-diff context, evidence-before-raise) + SLIM-LOAD-START/
DONE walls around the 2.7GB store read. Why better: a dead run's last lines
name the exact site + cause (used twice already: 422 saga, host-kill proof).
Current HEAD: `40dd215` (gates SUCCESS 46945594437).

### v13 — kernel/offline stage REJECTED (2026-12-02, M1317, user vision)
No bundle recut, no kernel boarding, no offline/9h sandbox, no
notebook/submission.csv stage (M1249 queue cancelled outright).
`pack_kernel.py` + `task=bundle` stay merged-but-inert — never fire. Neither
bundle (`...644` @`edeaed3`, `...677` @`ea8c4a0`) is boardable: both predate
knobs 1-9, the lossless law, and the load debugger. The lab runner (sub game,
`mrr_sub_board`, violations fail-loud) is THE loop. Revisit only on explicit
user order. Same protected class as YOINK-paused.

### v14 — knob8/knob9 landed, dummy stress, sick-host correction (2026-12-02)
- k8 (slim decode -> lists, loader numpy-free): gates GREEN after test-pin fix
  `db32b56`; oracle bit-exact. But: NO live-path parity canary — `-nhcut8/8b`
  both died INFRA (host shutdown pre-compute, twice, suffixes burned). k8 is
  gates+oracle proven only; live coverage pending via a sub-game probe.
- k9 (pyarrow out of the run image, train-only): gates 46941237357 SUCCESS on
  `0efcae1`. 422 saga root-caused: atob-string upload double-encoded UTF-8
  prose — pushes go byte-path only since (PRE_SEND BANNED).
- `tests/test_stress_dummy.py`: 5 synthetic part-stress tests (decode,
  grouping, select, fusion + RSS tripwire); gates 46962292203 SUCCESS on
  `bc793d9` (dummy file aboard).
- CORRECTION (M1331): `-load202` was a SICK HOST (~20x degraded, then lost
  comm), not a heavy path — the noslim3 rate (~0.73s/q) stands on healthy
  iron. The "linear model dead" note below is superseded.
- `-sub10` (validate/sub-game/n10, fresh suffix) CANCELLED at the run-mask
  step (run 46962297558, externally cancelled, never ran — no verdict, 404).
  Re-fire owed under fresh suffix `-sub11` (suffixes never reused).
  Sequencing fault owned: validate fired in parallel with gates instead of
  after observed gates GREEN — now a BANNED send (PRE_SEND).

## Alternatives bench (queued / tested / winner / dead)

| alternative | status | note |
|---|---|---|
| E2 pool substitution | TESTED, OUT | 36/50; re-entry needs qi-level pool diff |
| tower MLP + FP ranker | STAGED, untrained | data/fp_mlp.bin 3.6MB committed, no consumer |
| N-STUBS (8/8 local GREEN) | STAGED, unpushed | — |
| YOINK no-sort select | PAUSED (user) | local-only |
| I6 plugs (instrument/adduct/mass) | default-OFF | formula/mass-turn LIT-validated, unbuilt |
| de-novo tail decoder | QUEUED | rung: Casanovo-style transformer, timsTOF-specific (Dammann 2026 preprint) |
| FDR / decoy estimation | QUEUED (new, from lit) | pros all use decoy FDR; we have none — highest-value honesty upgrade |
| fragmentation-tree scoring | QUEUED (new, from lit) | SIRIUS-style; behind FP ranker |
| COCONUT synthetic pretrain | QUEUED | bench-gated, not started |
| DIA deconvolution | REJECTED | DDA data; deconvolution cost not justified |
| kernel/offline/9h + notebook stage | REJECTED (user vision M1317) | lab runner is the loop; bundle/task inert, never fire |
| Lean port | DORMANT | — |

## Professional-methods verdict (lit, 2026-12-02; full notes in session)

Surveyed: paleoproteomics review (Warinner/Richter/Collins 2022 Chem Rev),
ZooMS reference library (RSOS 2026), dino peptides (Schweitzer 2011, Asara
mammoth MS/MS), de-novo sequencing (Casanovo/PEAKS/EncNovo/timsTOF-specific
2026 preprint), SIRIUS/CSI:FingerID (small-molecule gold standard).
Our task is small-molecule MS/MS ID (CASMI-style), not ancient proteins —
different analytes, but the methods rhyme:
- ZooMS ~= our philosophy: cheap fingerprint + reference library of
  diagnostic markers + sequence-level validation of markers. Ours:
  channels ~= markers, slim store ~= library, bit-exact parity ~= validation.
- Pros SUPERIOR: (a) decoy/FDR control everywhere — we have none (queued
  above); (b) fragmentation-tree modeling (SIRIUS) vs our hand channels;
  (c) curated libraries at scale (GNPS, ZooMS taxon libraries).
- WE are superior: (a) speed/cost — 4-min validates, offline kernel, no
  instrument; (b) engineering discipline (parity gates, pre-send checklist,
  debuggers) most academic pipelines lack; (c) honesty apparatus — our
  blind-honest=0 is more honest than leak-inflated literature numbers.
- Adopted from this: FDR rung + fragmentation-tree rung (bench above);
  timsTOF-specific de-novo reading queued for the tail decoder.

## Test-results log (receipts, newest last)

- gates 46941237357 SUCCESS on `0efcae1` (knob-9 yml fix).
- gates 46943109541 SUCCESS on `224f700` (16-file debugger batch, test-only).
- gates 46945594437 SUCCESS on `40dd215` (load debugger, test-only).
- gates 46962292203 SUCCESS on `bc793d9` (dummy part-stress aboard — 5 synthetic tests green inside gates).
- -nhcut8/8b INFRA (host shutdown pre-compute, twice; suffixes burned, never reused). k8 live canary still owed.
- -sub10 NO VERDICT: run 46962297558 (#376) cancelled at run-mask step (externally; setup ran clean 2m45s, mask never started, nothing committed). cpu.yml has NO concurrency group, so not platform auto-cancel — cancelled by hand or outside actor. Re-fire owed as `-sub11`.
- canaries -nhcut2..7 GREEN-zeros (parity proofs, ~3min each).
- -load200/-load201 INFRA (host shutdown 34s into run mask, log-proven, no verdict).
- -load202 INFRA-DEAD 2026-12-02: run 46947250630 FAILURE after 46m07s (mask 45m10s, no verdict): hosted runner lost communication. CORRECTED (M1331, v14): sick host (~20x degraded), not heavy path — noslim3 rate stands. Owed: stage metadata-only erun or keep paying bulk walls + host risk.
