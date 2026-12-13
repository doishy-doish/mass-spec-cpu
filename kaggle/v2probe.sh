#!/bin/bash
# V2 workaround probe: executes the EXACT committed notebook cells on git env
# (ubuntu-latest; less RAM than Kaggle — the one env difference under test).
# Cells are env-aware: Kaggle defaults apply when env is absent, lane paths
# below override. Any cell failure stops the probe loud (CELL-RED).
set -euo pipefail

KB="${KB:-/tmp/v2kb}"
TEST_PQ="${TEST_PQ:-data/test.parquet}"
TRAIN_PQ="${TRAIN_PQ:-data/train.parquet}"
SLIM_DIR="${SLIM_DIR:-data/slim}"
RUST_BIN="${RUST_BIN:-rust-bitvec/target/release/binvec}"
SUBMISSION_CSV="${SUBMISSION_CSV:-$PWD/results/submission-v2probe.csv}"
export KB TEST_PQ TRAIN_PQ SLIM_DIR RUST_BIN SUBMISSION_CSV

mkdir -p "$KB" results

# Workaround branch: fetch the exact CI bundle artifact when reachable, so the
# zip-extract path (the Kaggle path) is exercised too. Falls back to direct
# SLIM_DIR+RUST_BIN (also a supported notebook path) without failing.
if [ -z "${BUNDLE_ZIP:-}" ] && command -v gh >/dev/null 2>&1; then
  if gh run download 49155096696 -n kernel-bundle-49155096696 -D /tmp/v2art >/dev/null 2>&1; then
    ZIP1=$(ls /tmp/v2art/*.zip 2>/dev/null | head -1 || true)
    if [ -n "${ZIP1:-}" ]; then
      BUNDLE_ZIP="$ZIP1"; export BUNDLE_ZIP
      echo "BUNDLE-ZIP-ARTIFACT: $BUNDLE_ZIP"
    fi
  else
    echo "no bundle artifact reachable; using direct SLIM_DIR+RUST_BIN"
  fi
fi

python3 - <<'EOF'
import json
nb = json.load(open('kaggle/notebook-v2.ipynb'))
n = 0
for c in nb['cells']:
    if c['cell_type'] != 'code':
        continue
    src = ''.join(c['source']) if isinstance(c['source'], list) else c['source']
    open('/tmp/v2cell%d.py' % n, 'w').write(src)
    n += 1
print('extracted %d cells' % n)
EOF

i=0
while [ -f "/tmp/v2cell$i.py" ]; do
  echo "===== cell $i ====="
  python3 "/tmp/v2cell$i.py" >"/tmp/v2cell$i.log" 2>&1
  rc=$?
  tail -30 "/tmp/v2cell$i.log"
  if [ $rc -ne 0 ]; then
    echo "CELL-RED $i exit=$rc (full log /tmp/v2cell$i.log, also uploaded)"
    cp "/tmp/v2cell$i.log" "results/v2cell$i.log" || true
    exit $rc
  fi
  cp "/tmp/v2cell$i.log" "results/v2cell$i.log" || true
  i=$((i + 1))
done
echo "V2PROBE-GREEN"
