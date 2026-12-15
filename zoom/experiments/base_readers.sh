#!/bin/sh
# Produce exhaustive counterfactual predictions. The passage IDs are selected without gold labels.
set -eu
python -m experiments.candidates tune reader --n 3072
python -m experiments.candidates check reader --n 3072
python -m experiments.candidates test reader --methods prior hybrid bm bge
python -m experiments.candidates tune ettin --n 2048
python -m experiments.candidates test ettin
python -m experiments.candidates test msmarco --n 2048
python -m experiments.candidates tune roberta --n 1536 --batch 12
python -m experiments.candidates test roberta --batch 12
