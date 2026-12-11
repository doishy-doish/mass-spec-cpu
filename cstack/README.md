# cstack — unified in-house C stack (COMPLETE 2026-12-11)

One file: `stack.c` (831880 bytes, sha256 472efddf431d8983fc377c4ddc9397f3d8369648b96c34eca9dbbf04d5faec95) — the entire
dependency-free C11 translation: analytical core + numpy-shim + stubs +
Tanimoto lens + tower + input plugs + metric + validation RNG + splits +
slim codecs + predict/run pure lane + engine query lane + zstd decompress +
zstd raw-block encoder + slim build_arrays + GroupKFold/mrr + mini-GBDT +
parquet-minimal reader. No libc math, no heap (caller-provided buffers).

Provenance: every section asserts oracle vectors minted by running the REAL
Python (Pyodide: numpy/zstandard/sklearn) or the REAL dependency source
(sklearn-1.4.2 GroupKFold, numpy-1.26.4 introsort, parquet.thrift field IDs,
RFC 8878). JS prototypes debugged HERE first, then mechanical C11
transliteration, then single Wandbox sends (gcc-head-c -Wall -Wextra).

Receipt: sequential 850/850, 0 failures (final: wandbox-l14.json; full chain
l1..l14 in this directory). Repro: splice*.js + sec*_block.c + *-proto.js.

Push: exact bytes are scratch/cstack/stack.c in the workspace; single push at
GATE1. rdkit = BOUNDARY (documented, no port). NO train in workspace.
