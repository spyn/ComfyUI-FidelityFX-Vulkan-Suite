#!/bin/sh
# All cases x methods, one process each, then the tables and side-by-side videos (needs ffmpeg and Pillow).
# Stop other GPU work first. See the header of benchmark_afmf.py for the environment variables.
set -eu
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
mkdir -p results/bench
for c in syn2x syn4x real2x_holdout real2x real4x hd2x; do
    for m in rife film afmf; do
        "$PY" benchmark_afmf.py --method "$m" --case "$c" --out "$PWD/results/bench/${c}_$m.json"
    done
done
"$PY" benchmark_afmf.py --report "$PWD/results/bench"
