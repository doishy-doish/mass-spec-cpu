#!/usr/bin/env python3
"""FRIGID weight download + CPU-load verification (runs on GitHub Actions / user infra, NOT in-browser).
Verifies: Zenodo download completes, byte size + md5 match record, DLM.ckpt
unpacks from the bundle, torch.load(map_location='cpu') works for every ckpt
with param counts. Reports missing unpickle deps by name instead of wiping.
No training. No push. Emits small JSON log -> attach to scratch (never commit weights).
"""
import hashlib, json, os, sys, urllib.request

RECORDS = {
    23543494: {"expect": {"frigid_pretrained_checkpoints.tar.gz": (2614091122, "5a663a3000664ded0cc62fc5a4ca39e0")}},
    23303289: {"expect": {
        "mist_msg_aug.ckpt": (289222437, "3e92179240e3043733627d720f4b7b86"),
        "mist_canopus_aug.ckpt": (289222801, "7ae9eebf590c52dbee7df4c7f151c470"),
    }},
}
BASE = "https://zenodo.org/records/{rid}/files/{name}"
OUT = os.environ.get("VERIFY_OUT", "frigid-verify-log.json")

def md5_of(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()

def download(rid, name, dest):
    url = BASE.format(rid=rid, name=name)
    print(f"[dl] {url} -> {dest}", flush=True)
    urllib.request.urlretrieve(url, dest)
    return dest

def main():
    only = sys.argv[1:] or ["mist_msg_aug.ckpt", "mist_canopus_aug.ckpt"]  # bare run = MIST-only (safe); pass names explicitly for full bundle
    log = {"files": {}, "torch": {}}
    os.makedirs("checkpoints", exist_ok=True)
    for rid, spec in RECORDS.items():
        for name, (exp_size, exp_md5) in spec["expect"].items():
            if only and name not in only:
                continue
            dest = os.path.join("checkpoints", name)
            if not os.path.exists(dest):
                download(rid, name, dest)
            else:
                print(f"[skip-dl] exists {dest}", flush=True)
            size = os.path.getsize(dest)
            digest = md5_of(dest)
            ok = (size == exp_size) and (digest == exp_md5)
            log["files"][name] = {"size": size, "expect_size": exp_size,
                                  "md5": digest, "expect_md5": exp_md5, "ok": ok}
            print(f"[check] {name}: size={size} (expect {exp_size}) md5={digest} ok={ok}", flush=True)
            if not ok:
                print(f"FATAL: {name} mismatch", flush=True)
                sys.exit(2)
    # Unpack DLM.ckpt from the FRIGID bundle (single member) so the torch
    # probe below loads the actual generative model, not just the tarball.
    # Cache-hot path first: if the known member is already extracted, never
    # even open the tarball (opening it costs a full gzip pass by itself).
    import tarfile
    KNOWN_DLM = "frigid_pretrained_checkpoints/DLM.ckpt"
    for name in list(log["files"]):
        if name.endswith(".tar.gz") and log["files"][name]["ok"]:
            dest0 = os.path.join("checkpoints", KNOWN_DLM)
            if os.path.exists(dest0) and os.path.getsize(dest0) > 0:
                print(f"[untar] {KNOWN_DLM} already extracted, tarball untouched", flush=True)
                log["files"][KNOWN_DLM] = {"size": os.path.getsize(dest0),
                                           "from": name, "ok": True}
                continue
            p = os.path.join("checkpoints", name)
            print(f"[untar] extracting DLM.ckpt from {p} (single streaming pass) ...", flush=True)
            with tarfile.open(p, "r:gz") as tf:
                found = None
                for m in tf:
                    if m.name.endswith("DLM.ckpt"):
                        tf.extract(m, path="checkpoints")
                        found = m
                        break
                if found is None:
                    print(f"FATAL: no DLM.ckpt in {name}", flush=True)
                    sys.exit(2)
                print(f"[untar] extracted {found.name}", flush=True)
                sz = os.path.getsize(os.path.join("checkpoints", found.name))
                print(f"[untar] {found.name}: {sz} bytes", flush=True)
                log["files"][found.name] = {"size": sz,
                                            "from": name, "ok": True}
    # CPU torch.load probe (no CUDA, no train)
    try:
        import torch
    except ImportError as e:
        print(f"[torch] FATAL: torch itself missing: {e}", flush=True)
        log["torch"] = {"fatal": f"torch missing: {e}"}
        torch = None
    if torch is not None:
        for name in list(log["files"]):
            if not name.endswith(".ckpt"):
                continue
            p = os.path.join("checkpoints", name)
            print(f"[torch] loading {p} map_location=cpu ...", flush=True)
            try:
                # weights_only=False: trusted first-party research ckpts, same bytes the
                # guide itself loads (Lightning ckpts carry callbacks/optim states that
                # weights_only=True refuses to unpickle). CPU map, no exec of model code.
                obj = torch.load(p, map_location="cpu", weights_only=False)
            except (ImportError, ModuleNotFoundError) as e:
                # names the missing dep (e.g. omegaconf) instead of wiping the log
                print(f"[torch] {name}: LOAD-NEEDS-DEP {type(e).__name__}: {e}", flush=True)
                log["torch"][name] = {"load_needs_dep": f"{type(e).__name__}: {e}"[:300]}
                continue
            except Exception as e:
                # corrupt bytes etc: loud per-file report, other files still load
                print(f"[torch] {name}: LOAD-FAILED {type(e).__name__}: {e}", flush=True)
                log["torch"][name] = {"load_failed": f"{type(e).__name__}: {e}"[:300]}
                continue
            sd = obj.get("state_dict", obj) if isinstance(obj, dict) else obj
            top_keys = list(obj.keys())[:10] if isinstance(obj, dict) else [type(obj).__name__]
            # recurse: Lightning ckpts nest tensors under state_dict / callbacks / optim states
            params, n_tensors = 0, 0
            stack = [sd]
            while stack:
                cur = stack.pop()
                if isinstance(cur, dict):
                    stack.extend(cur.values())
                elif hasattr(cur, "numel"):
                    try:
                        params += cur.numel()
                        n_tensors += 1
                    except Exception:
                        pass
            log["torch"][name] = {"tensors": n_tensors, "params": params,
                                  "top_keys": top_keys,
                                  "state_dict_len": len(sd) if isinstance(sd, dict) else None}
            print(f"[torch] {name}: tensors={n_tensors} params={params}", flush=True)
    with open(OUT, "w") as f:
        json.dump(log, f, indent=2)
    print(f"[done] wrote {OUT} ({os.path.getsize(OUT)} bytes). Attach this file back to scratch; do NOT commit checkpoints/.", flush=True)

if __name__ == "__main__":
    main()
