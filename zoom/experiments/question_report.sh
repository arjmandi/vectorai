#!/bin/bash
# Called after "question_field <mode> fit tune check", from zoom/ with its main venv activated.
set -euo pipefail
case "$1" in
    flow|once|local) tag="q$1" ;;
    *) echo "Choose flow, once or local" >&2 ; exit 2 ;;
esac
test -s "tmp/aperture/check_posterior_$tag.npz"
python -m experiments.pointer_eval tune check --tag "$tag"
python -m experiments.reorder select tune check --tag "$tag"
python -m experiments.challenge select tune check --tag "$tag"
python -m experiments.challenge_frontier check --tag "$tag"
shasum -a 256 experiments/{question_field,pointer_eval,reorder,challenge,challenge_frontier}.py \
    "output/aperture-$tag.safetensors" "output/reorder_$tag.json" \
    "output/pointer_$tag.json" "output/competition_$tag.json" > "QUESTION_${tag}_SELECTION.sha256"
tmp/verify-env/bin/python -m experiments.question_field "$1" test adv --threads 2
python -m experiments.pointer_eval test adv --tag "$tag"
python -m experiments.reorder test --tag "$tag"
python -c 'from experiments.reorder import assess;import sys;assess("adv",sys.argv[1])' "$tag"
python -m experiments.challenge test adv --tag "$tag"
python -m experiments.challenge_frontier test adv --tag "$tag"
