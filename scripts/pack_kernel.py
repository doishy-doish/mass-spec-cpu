"""pack_kernel.py — assemble the offline kernel bundle (stdlib only).

ONE push, ONE download: everything the internet-off kernel needs arrives in a
single zip. Nothing in the kernel installs anything (LEGALITY kernel walls):
  binvec            prebuilt Rust engine binary (built CI-side, bundled as-is)
  slim/             preconverted train store (built CI-side, sha re-verified)
  weights/          fp_mlp / lgbm weights when they exist (absent = warn + mark)
  py/mscpu/*.py    run path only (guard-pinned by tests/test_kernel_bundle.py)
  py/kernel_bootstrap.py  sys.path shim + BIN/SLIM_DIR paths (no pip, no net)
  wheels/           unzipped zstandard wheel (only wheel the image may lack;
                    numpy/pyarrow ride the Kaggle base image, not our bundle)

Usage:
  python scripts/pack_kernel.py --bin rust-bitvec/target/release/binvec \\
      --slim data/slim --py src/mscpu --wheel /tmp/kwheels/zstandard-*.whl \\
      --weights data/fp_mlp.bin,data/lgbm_model.txt \\
      --out kernel-bundle.zip --git-sha <sha>

Fails loud on: missing binary, missing/invalid store (every manifest sha
re-checked — a corrupt store must never board), missing py files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
import zipfile

PY_FILES = ["run.py", "slim.py", "validation.py", "metric.py", "predict.py",
            "quality.py", "tower.py", "input_plugs.py", "kernel_bootstrap.py"]

POOL_FILES = ["pool_keys.json", "pool_smiles.json", "pool_formula.f64.zst",
              "pool_manifest.json"]


def sha_file(p: str) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def fail(msg: str) -> None:
    print(f"BUNDLE-RED {msg}", flush=True)
    raise SystemExit(1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--slim", required=True)
    ap.add_argument("--py", required=True)
    ap.add_argument("--wheel", default=None,
                    help="zstandard wheel file (unpacked into wheels/)")
    ap.add_argument("--weights", default="",
                    help="comma-separated weight files (missing = warn + mark)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--git-sha", default="unknown")
    a = ap.parse_args()

    if not (os.path.isfile(a.bin) and os.access(a.bin, os.X_OK)):
        fail(f"binary missing/not-executable: {a.bin}")
    man_path = os.path.join(a.slim, "manifest.json")
    if not os.path.isfile(man_path):
        fail(f"slim store has no manifest: {man_path}")
    man = json.load(open(man_path))
    # Re-verify every store file sha — a corrupt store must never board.
    for name, digest in man.get("files", {}).items():
        p = os.path.join(a.slim, name)
        if not os.path.isfile(p):
            fail(f"store file missing: {name}")
        got = sha_file(p)
        if got != digest:
            fail(f"store file {name} sha mismatch (delete + rebuild)")
    print(f"BUNDLE store ok rows={man.get('rows')} keys={man.get('keys')} "
          f"codec={man.get('codec')} files={len(man.get('files', {}))}",
          flush=True)

    for fn in PY_FILES:
        if not os.path.isfile(os.path.join(a.py, fn)):
            fail(f"run-path py missing: {fn}")

    tmp = tempfile.mkdtemp(prefix="kbundle-")
    root = os.path.join(tmp, "kernel-bundle")
    try:
        os.makedirs(os.path.join(root, "py", "mscpu"))
        os.makedirs(os.path.join(root, "slim"))
        os.makedirs(os.path.join(root, "weights"))
        os.makedirs(os.path.join(root, "wheels"))

        shutil.copy2(a.bin, os.path.join(root, "binvec"))
        os.chmod(os.path.join(root, "binvec"), 0o755)
        for name in list(man["files"]) + ["manifest.json"]:
            shutil.copy2(os.path.join(a.slim, name),
                         os.path.join(root, "slim", name))
        pool_present: dict = {}
        for name in POOL_FILES:
            p = os.path.join(a.slim, name)
            if os.path.isfile(p):
                shutil.copy2(p, os.path.join(root, "slim", name))
                pool_present[name] = True
                print(f"BUNDLE pool {name} bytes={os.path.getsize(p)}",
                      flush=True)
            else:
                pool_present[name] = False
        if not any(pool_present.values()):
            print("BUNDLE pool absent (R1 not yet run; kernel boards without it)",
                  flush=True)
        for fn in PY_FILES:
            shutil.copy2(os.path.join(a.py, fn),
                         os.path.join(root, "py", "mscpu", fn) if fn != "kernel_bootstrap.py"
                         else os.path.join(root, "py", "kernel_bootstrap.py"))
        with open(os.path.join(root, "py", "mscpu", "__init__.py"), "w") as f:
            f.write("")
        weights_present = {}
        for w in [x for x in a.weights.split(",") if x.strip()]:
            w = w.strip()
            if os.path.isfile(w):
                shutil.copy2(w, os.path.join(root, "weights",
                                             os.path.basename(w)))
                weights_present[os.path.basename(w)] = True
                print(f"BUNDLE weight {w}", flush=True)
            else:
                weights_present[os.path.basename(w)] = False
                print(f"BUNDLE-WARN weight absent (marked, not fatal): {w}",
                      flush=True)
        if a.wheel and os.path.isfile(a.wheel):
            with zipfile.ZipFile(a.wheel) as z:
                z.extractall(os.path.join(root, "wheels"))
            print(f"BUNDLE wheel {os.path.basename(a.wheel)}", flush=True)
        else:
            print("BUNDLE-WARN no zstandard wheel (kernel image must provide "
                  "it, else add --wheel)", flush=True)

        manifest = {"git_sha": a.git_sha, "codec": man.get("codec"),
                    "rows": man.get("rows"), "keys": man.get("keys"),
                    "weights": weights_present, "pool": pool_present,
                    "files": {}}
        for dp, _, fns in os.walk(root):
            for fn in sorted(fns):
                p = os.path.join(dp, fn)
                rel = os.path.relpath(p, root)
                manifest["files"][rel] = {"sha256": sha_file(p),
                                          "bytes": os.path.getsize(p)}
        with open(os.path.join(root, "MANIFEST.json"), "w") as f:
            json.dump(manifest, f, indent=1)
        for rel in sorted(manifest["files"]):
            e = manifest["files"][rel]
            print(f"BUNDLE-FILE {rel} bytes={e['bytes']} "
                  f"sha={e['sha256'][:12]}", flush=True)

        if os.path.exists(a.out):
            os.remove(a.out)
        with zipfile.ZipFile(a.out, "w", zipfile.ZIP_STORED) as z:
            for dp, _, fns in os.walk(root):
                for fn in sorted(fns):
                    p = os.path.join(dp, fn)
                    z.write(p, os.path.join("kernel-bundle",
                                            os.path.relpath(p, root)))
        print(f"BUNDLE-READY {a.out} "
              f"bytes={os.path.getsize(a.out)} "
              f"files={len(manifest['files'])}", flush=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
