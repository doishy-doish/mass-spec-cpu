"""c-preload parity: C vs Python build_preload_chunks_slim (first N sorted keys).
Lossless in VALUE (bitwise f64), not byte-identical JSON.
Compares parsed structures: keys, smiles, neutrals (NaN==NaN), specs (mzs/ints/prec/ce).
Usage: python3 c-preload/parity.py --slim-dir data/slim --cbin ./cpreload --n 200
Exit 0 PASS, 1 FAIL with first divergence.
"""
import argparse, json, struct, subprocess, sys, os
sys.path.insert(0, "src")
from mscpu import slim as SL
from mscpu import run as R

def f64bits(v):
    return struct.pack("<d", v)

def eq_f64(a, b):
    if a is None and b is None: return True
    if a is None or b is None: return False
    # both finite (NaN already mapped to None)
    return f64bits(float(a)) == f64bits(float(b))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--slim-dir", default="data/slim")
    ap.add_argument("--cbin", default="c-preload/cpreload")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--per", type=int, default=500)
    a=ap.parse_args()
    S=SL.load_slim(a.slim_dir)
    # replicate grouping like predict.py (full lib, then first N sorted keys)
    T=SL.as_table(S)
    from mscpu import nh
    ukeys=sorted(set(str(k) for k in nh.aslist(T["key14"])))
    # lib_by_key (row order)
    codes, inv=nh.unique_with_inverse(nh.aslist(T["key14"]))
    import array
    lib_arr=list(range(len(nh.aslist(T["key14"]))))
    srt=nh.argsort_stable(inv)
    # build groups in row order for parity subset
    key_list=sorted(ukeys)[:a.n]
    keyset=set(key_list)
    # build lib_by_key subset (only needed keys, row order)
    lib_by_key={}
    for idx, k in enumerate(nh.aslist(T["key14"])):
        ks=str(k)
        if ks in keyset:
            lib_by_key.setdefault(ks, []).append(idx)
    # key2smi / key2neutral like predict.py slim path
    key2smi={str(k):str(v) for k,v in S["smiles"].items() if str(k) in keyset}
    key2neutral={}
    for k in key_list:
        v=S["neutrals"].get(k)
        key2neutral[k]=None if (v is None or v!=v) else float(v)
    # expected chunks via Python (same per as C)
    exp=list(R.build_preload_chunks_slim(lib_by_key, S, key2smi, key2neutral, per=a.per))
    exp_parsed=[json.loads(s)["preload"] for s in exp]
    # run C (max_keys=N, per)
    p=subprocess.run([a.cbin, a.slim_dir, str(a.n), str(a.per)], capture_output=True, text=True, timeout=600)
    if p.returncode!=0:
        print("C-FAIL rc=%d stderr=%s"%(p.returncode, p.stderr[-2000:]))
        return 1
    got_lines=[l for l in p.stdout.splitlines() if l.strip()]
    got_parsed=[json.loads(s)["preload"] for s in got_lines]
    if len(got_parsed)!=len(exp_parsed):
        print("CHUNK-COUNT-RED c=%d py=%d"%(len(got_parsed), len(exp_parsed)))
        return 1
    for ci,(e,g) in enumerate(zip(exp_parsed, got_parsed)):
        if e["keys"]!=g["keys"]:
            print("KEYS-RED chunk %d"%ci); return 1
        if e["smiles"]!=g["smiles"]:
            print("SMILES-RED chunk %d"%ci); return 1
        if len(e["neutrals"])!=len(g["neutrals"]):
            print("NEU-LEN-RED %d"%ci); return 1
        for i,(a_,b_) in enumerate(zip(e["neutrals"], g["neutrals"])):
            if not eq_f64(a_,b_):
                print("NEUT-RED chunk %d idx %d %r vs %r"%(ci,i,a_,b_)); return 1
        if len(e["specs"])!=len(g["specs"]):
            print("SPECS-LEN-RED %d"%ci); return 1
        for ki,(es,gs) in enumerate(zip(e["specs"], g["specs"])):
            if len(es)!=len(gs):
                print("SPEC-N-RED chunk %d key %d"%(ci,ki)); return 1
            for si,(er,gr) in enumerate(zip(es,gs)):
                for f in ("mzs","ints"):
                    ea,ga=er[f],gr[f]
                    if len(ea)!=len(ga):
                        print("%s-LEN-RED c%d k%d s%d"%(f.upper(),ci,ki,si)); return 1
                    for vi,(va,vb) in enumerate(zip(ea,ga)):
                        if f64bits(float(va))!=f64bits(float(vb)):
                            print("%s-VAL-RED c%d k%d s%d v%d"%(f.upper(),ci,ki,si,vi)); return 1
                if f64bits(float(er["prec"]))!=f64bits(float(gr["prec"])):
                    print("PREC-RED c%d k%d s%d"%(ci,ki,si)); return 1
                if not eq_f64(er["ce"], gr["ce"]):
                    print("CE-RED c%d k%d s%d %r vs %r"%(ci,ki,si,er["ce"],gr["ce"])); return 1
    print("PARITY-PASS n=%d chunks=%d"%(a.n, len(got_parsed)))
    return 0

if __name__=="__main__":
    sys.exit(main())
