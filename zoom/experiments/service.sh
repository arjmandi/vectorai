#!/bin/sh
# Run while other GPU work is idle. No saved logits consumed by this script.
set -eu
python -m experiments.live --n 512 --block 64 --batch 32 --name pilot
python -m experiments.live --n 96 --block 1 --batch 32 --name online --methods fixed1 fixed4 fixed8 balanced two-1.7 dual-1.5 gap-2.5 protect
python -m experiments.live --n 10000 --block 128 --batch 32 --name live --methods fixed1 fixed3 fixed4 fixed8 balanced two-1.5 two-1.7 dual-1.5 dual-1.7 gap-2.5 protect
