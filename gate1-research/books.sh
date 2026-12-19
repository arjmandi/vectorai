#!/bin/bash
set -euo pipefail
source_root=$(cd "$(dirname "$0")"/.. && pwd)
if [[ ! -f "$source_root/gate1/spectral.py" ]]; then source_root="$source_root/../vectorai-impl"; fi
export BASE="${BASE:-$source_root}"
export OUT="$(cd "$(dirname "$0")" && pwd)"
export PATH="$BASE/zoom/.venv/bin:$PATH" PYTHONPATH="$BASE/gate1" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
cd "$BASE/gate1"
git diff --exit-code 5635d3a82f9884e3e1d0cd82e4748966badc9842 -- .
python - <<'PY'
import csv,shutil
from lexical_data import inputs
from common import verify
from particles_data import asset,LIFT,HEAD
from frame_score import OTHERS,record
from pathlib import Path
assert shutil.disk_usage('.').free>1024**3
with open('results/lexical-inputs.csv') as f: hashes={r['name']:r['sha256'] for r in csv.DictReader(f)}
for file in inputs(): verify(file,hashes[file.name])
for file in [LIFT,HEAD]: asset(file)
for title in ['alice','oz']:
    for method in OTHERS:
        if title=='oz' and method in ['particle_scheduled','particle_frozen']:continue
        record(title,method)
print('Verified lexical inputs, public assets and existing records')
PY
work="$OUT/tmp/books"
mkdir -p "$work"/{results,tmp/{records,history,scores/full}}
if [ ! -e "$OUT/tmp/bookfield" ]; then ln -s "$BASE/bookfield" "$OUT/tmp/bookfield"; fi
if [ ! -e "$work/tmp/lexical" ]; then ln -s "$BASE/gate1/tmp/lexical" "$work/tmp/lexical"; fi
cp -n results/{frame-shared,lexical-shared,particle-public}.json "$work/results/" || true
for dir in records history; do
  for f in tmp/$dir/whole-*; do if [ ! -e "$work/$f" ]; then cp "$f" "$work/$f"; fi; done
done
cd "$work"
python "$BASE/gate1/particles_fit.py" --panels words --only whole-oz --kinds scheduled frozen
for b in alice oz; do
  python "$BASE/gate1/frame_score.py" --books "$b" --audit
done
python "$BASE/gate1/frame_score.py" --report
